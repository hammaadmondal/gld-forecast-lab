"""Python model engine for the Django app: the horserace runs and the Model lab fits.

    python app/engine.py forecast '<json config>' --out results.json   # full horserace
    python app/engine.py fit '<json request>'                          # one model, one sample

It imports the project's `forecasting` package, so every number in the app is produced by the
same code as run_forecasts.py. The Django app imports run_fit and data_hash directly; on the
command line, progress is written to stdout as one JSON object per line:
    {"type": "progress", "stage": "...", "done": k, "total": n}
and the last line is {"type": "result", ...} or {"type": "error", "message": "..."}.

The horserace keeps model selection strictly inside the estimation window: the OLS
specification, the ARIMA order and the GARCH variant are chosen by AIC on rows [0, T0) only,
and each out-of-sample forecast at origin t uses data up to row t only.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting.data import OLS_SPECS, design_matrix, information_set, load_dataset  # noqa: E402
from forecasting.evaluation import pairwise_dm, scoreboard  # noqa: E402
from forecasting.models import (GARCH_CANDIDATES, ForecastConfig, ols_training_pairs,  # noqa: E402
                                rolling_forecasts, select_arima, select_garch, select_ols)

ENGINE_VERSION = "1"
MEAN_MODELS = ["Naive", "HistMean", "OLS", "ARIMA", "ARIMA_alt"]
VAR_MODELS = ["Naive", "RW22", "GARCH"]
MIN_EVAL, MIN_EST = 250, 500


def emit(obj: dict) -> None:
    print(json.dumps(obj, default=_json_default), flush=True)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _clean(x):
    """Recursively replace NaN and inf by None so the output is valid JSON."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def records(df: pd.DataFrame) -> list[dict]:
    return _clean(json.loads(df.to_json(orient="records", date_format="iso", double_precision=15)))


# --------------------------------------------------------------------------------------
# Horserace
# --------------------------------------------------------------------------------------

def normalise_config(cfg: dict, n_obs: int) -> dict:
    out = dict(
        target=cfg.get("target", "r_gld"),
        n_eval=int(cfg.get("n_eval", round(n_obs * 0.2))),
        scheme=cfg.get("scheme", "rolling"),
        window=cfg.get("window"),
        refit_every=int(cfg.get("refit_every", 1)),
        horizons=sorted({int(h) for h in cfg.get("horizons", [1, 5])}),
    )
    if out["target"] not in ("r_gld", "r_gold_fut"):
        raise ValueError("target must be r_gld or r_gold_fut")
    if out["scheme"] not in ("rolling", "expanding"):
        raise ValueError("scheme must be rolling or expanding")
    if not 1 <= out["refit_every"] <= 66:
        raise ValueError("refit_every must be between 1 and 66")
    if not out["horizons"] or any(h < 1 or h > 22 for h in out["horizons"]):
        raise ValueError("horizons must be between 1 and 22")
    t0 = n_obs - out["n_eval"]
    if out["n_eval"] < MIN_EVAL:
        raise ValueError(f"the evaluation window needs at least {MIN_EVAL} days")
    if t0 < MIN_EST:
        raise ValueError(f"the estimation window needs at least {MIN_EST} days "
                         f"(at most {n_obs - MIN_EST} evaluation days)")
    if out["window"] is not None:
        out["window"] = int(out["window"])
        if out["window"] < MIN_EST:
            raise ValueError(f"the rolling window needs at least {MIN_EST} days")
    if out["scheme"] == "expanding":
        out["window"] = None
    return out


def _forecast_chunk(args):
    """Worker: forecasts for one slice of origins. Runs in its own process."""
    target, cfg_kwargs, sl, queue = args
    warnings.simplefilter("ignore")
    df = load_dataset(target=target)
    info = information_set(df, timing=target)
    cfg = ForecastConfig(**cfg_kwargs, origin_slice=sl)
    last = [0]

    def cb(done, total):
        if done - last[0] >= 5 or done == total:
            queue.put(done - last[0])
            last[0] = done

    mean_fc, var_fc = rolling_forecasts(df, info, cfg, progress=cb)
    return sl, mean_fc, var_fc, cfg.notes


def run_forecast(raw_cfg: dict, out_path: Path, workers: int | None = None) -> dict:
    t_start = time.time()
    df = load_dataset(target=raw_cfg.get("target", "r_gld"))
    cfg = normalise_config(raw_cfg, len(df))
    info = information_set(df, timing=cfg["target"])
    y = df["y"].to_numpy()
    n = len(df)
    t0 = n - cfg["n_eval"]
    y_est = y[:t0]
    split = dict(n_obs=n, t0=t0, n_estimation=t0, n_evaluation=n - t0,
                 estimation_start=str(df.date[0].date()), estimation_end=str(df.date[t0 - 1].date()),
                 evaluation_start=str(df.date[t0].date()), evaluation_end=str(df.date.iloc[-1].date()),
                 window=cfg["window"] or t0 if cfg["scheme"] == "rolling" else None)

    # ---- Model selection on the estimation window only
    emit(dict(type="progress", stage="Selecting OLS specification (AIC, estimation window)", done=0, total=3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel_ols = select_ols(info, y, t0, "aic")
        emit(dict(type="progress", stage="Selecting ARIMA order (16 candidates)", done=1, total=3))
        sel_arima = select_arima(y_est, criterion="aic")
        emit(dict(type="progress", stage="Selecting GARCH variant (4 candidates)", done=2, total=3))
        sel_garch = select_garch(y_est, criterion="aic")
    ols_spec = sel_ols.loc[0, "spec"]
    arima_order = (int(sel_arima.loc[0, "p"]), 0, int(sel_arima.loc[0, "q"]))
    alt = sel_arima[(sel_arima.p + sel_arima.q) >= 1].iloc[0]
    arima_alt_order = (int(alt.p), 0, int(alt.q))
    garch_name = sel_garch.loc[0, "model"]
    chosen = dict(ols_spec=ols_spec, ols_regressors=OLS_SPECS[ols_spec], arima_order=list(arima_order),
                  arima_alt_order=list(arima_alt_order), garch_model=garch_name)
    emit(dict(type="progress", stage="Models selected", done=3, total=3, chosen=chosen))

    # ---- Out-of-sample forecasts, the origins split across processes
    cfg_kwargs = dict(t0=t0, ols_spec=OLS_SPECS[ols_spec],
                      arima_orders={"ARIMA": arima_order, "ARIMA_alt": arima_alt_order},
                      garch_spec=GARCH_CANDIDATES[garch_name], horizons=tuple(cfg["horizons"]),
                      scheme=cfg["scheme"], window=cfg["window"], refit_every=cfg["refit_every"])
    n_origins = n - t0
    workers = workers or max(1, min(int(os.environ.get("ENGINE_WORKERS", 0)) or (os.cpu_count() or 2) - 2, 12))
    workers = max(1, min(workers, n_origins // 50 or 1))
    step = int(math.ceil(n_origins / workers / cfg["refit_every"])) * cfg["refit_every"]
    slices = [(a, min(a + step, n_origins)) for a in range(0, n_origins, step)]
    emit(dict(type="progress", stage=f"Rolling forecasts ({len(slices)} processes)", done=0, total=n_origins))

    from multiprocessing import Manager
    done = 0
    parts = []
    with Manager() as mgr:
        queue = mgr.Queue()
        with ProcessPoolExecutor(max_workers=len(slices)) as pool:
            futures = [pool.submit(_forecast_chunk, (cfg["target"], cfg_kwargs, sl, queue)) for sl in slices]
            pending = set(futures)
            last_emit = 0.0
            while pending:
                while not queue.empty():
                    done += queue.get()
                now = time.time()
                if now - last_emit > 0.4:
                    emit(dict(type="progress", stage="Rolling forecasts", done=min(done, n_origins),
                              total=n_origins))
                    last_emit = now
                finished = {f for f in pending if f.done()}
                for f in finished:
                    parts.append(f.result())  # re-raises a worker error
                pending -= finished
                time.sleep(0.1)
    parts.sort(key=lambda p: p[0][0])
    notes = [nt for p in parts for nt in p[3]]

    mean_fc = {h: pd.concat([p[1][h] for p in parts], ignore_index=True) for h in cfg["horizons"]}
    var_fc = {h: pd.concat([p[2][h] for p in parts], ignore_index=True) for h in cfg["horizons"]}

    # ---- Evaluation in Python, stored in the run (check_app.py compares the app against it)
    boards, dms = [], []
    for h in cfg["horizons"]:
        boards.append(scoreboard(mean_fc[h], MEAN_MODELS, "mean", h))
        boards.append(scoreboard(var_fc[h], VAR_MODELS, "var", h))
        dms.append(pairwise_dm(mean_fc[h], "OLS", "ARIMA", "mean", h))
        dms.append(pairwise_dm(var_fc[h], "GARCH", "RW22", "var", h))

    def series(fc: pd.DataFrame, cols):
        return dict(origin_date=[str(pd.Timestamp(d).date()) for d in fc["origin_date"]],
                    target_date=[str(pd.Timestamp(d).date()) for d in fc["target_date"]],
                    actual=fc["actual"].tolist(),
                    **{c: fc[c].tolist() for c in cols})

    result = _clean(dict(
        engine_version=ENGINE_VERSION, config=cfg, split=split, chosen=chosen,
        selection=dict(ols=records(sel_ols), arima=records(sel_arima), garch=records(sel_garch)),
        forecasts={str(h): dict(mean=series(mean_fc[h], MEAN_MODELS),
                                var=series(var_fc[h], ["proxy"] + VAR_MODELS))
                   for h in cfg["horizons"]},
        python_scoreboard=records(pd.concat(boards, ignore_index=True)),
        python_dm_pairwise=records(pd.concat(dms, ignore_index=True)),
        notes=notes, workers=len(slices), runtime_seconds=round(time.time() - t_start, 1),
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
    ))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out_path)
    return result


# --------------------------------------------------------------------------------------
# Compact run files for the app (app/runs/)
# --------------------------------------------------------------------------------------

COMPACT_FORMAT = 2
SIG_DIGITS = 8  # forecasts are stored to 8 significant digits; losses change by < 1e-7 relative


def data_hash() -> str:
    """sha1 of the dataset with LF line endings (the same on Windows and Linux checkouts)."""
    import hashlib
    raw = (ROOT / "data" / "processed" / "gold_dataset.csv").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(raw).hexdigest()[:10]


def run_key(cfg: dict, n_obs: int) -> str:
    w = cfg.get("window")
    wpart = f"-w{w}" if cfg["scheme"] == "rolling" and w and w != n_obs - cfg["n_eval"] else ""
    hs = "-".join(str(h) for h in cfg.get("horizons", [1, 5]))
    return f"gld-e{cfg['n_eval']}-{cfg['scheme']}{wpart}-r{cfg['refit_every']}-h{hs}-d{data_hash()}-v{ENGINE_VERSION}"


def compact(result: dict) -> dict:
    """Shrink a run for the app (app/runs/). Dates, the realised return and the squared-return proxy
    are rebuilt by dashboard/results.py from the dataset (rows are consecutive), the zero Naive mean forecast is
    implied, and ARIMA_alt is null when it equals ARIMA. Every dropped field is checked first."""
    df = load_dataset(target=result["config"]["target"])
    dates = [str(d.date()) for d in df["date"]]
    y = df["y"].to_numpy()

    def rnd(a):
        return [None if x is None else float(f"{x:.{SIG_DIGITS}g}") for x in a]

    out = {}
    for h, races in result["forecasts"].items():
        hh = int(h)
        m, v = races["mean"], races["var"]
        i0 = dates.index(m["origin_date"][0])
        n = len(m["origin_date"])
        for race in (m, v):
            assert race["origin_date"] == dates[i0:i0 + n], "origins are not consecutive rows"
            assert race["target_date"] == dates[i0 + hh:i0 + hh + n], "targets are not origin + h"
            assert np.allclose(race["actual"], y[i0 + hh:i0 + hh + n], rtol=0, atol=1e-12)
        assert np.allclose(v["proxy"], y[i0 + hh:i0 + hh + n] ** 2, rtol=1e-12, atol=0)
        assert all(x == 0 for x in m["Naive"]), "the Naive mean forecast is not zero"
        mean = {c: rnd(m[c]) for c in ("HistMean", "OLS", "ARIMA", "ARIMA_alt")}
        if mean["ARIMA_alt"] == mean["ARIMA"]:
            mean["ARIMA_alt"] = None
        out[h] = dict(first_origin=dates[i0], n=n, mean=mean, var={c: rnd(v[c]) for c in ("Naive", "RW22", "GARCH")})
    keep = ("engine_version", "config", "split", "chosen", "selection", "python_scoreboard",
            "python_dm_pairwise", "runtime_seconds", "created")
    return dict(format=COMPACT_FORMAT, **{k: result[k] for k in keep}, n_notes=len(result.get("notes", [])),
                forecasts=out)


def write_compact(result: dict, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(compact(result), separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    return len(text)


# --------------------------------------------------------------------------------------
# Model lab: fit one model on any sample and return its estimates
# --------------------------------------------------------------------------------------

def _sample(df: pd.DataFrame, start: str | None, end: str | None) -> tuple[int, int]:
    lo = 0 if not start else int(np.searchsorted(df["date"].to_numpy(), np.datetime64(start)))
    hi = len(df) if not end else int(np.searchsorted(df["date"].to_numpy(), np.datetime64(end), side="right"))
    if hi - lo < 250:
        raise ValueError("the sample needs at least 250 days")
    return lo, hi


def _param_table(names, coef, se, tstat, p):
    return [dict(name=str(nm), coef=float(c), se=float(s), t=float(t), p=float(pp))
            for nm, c, s, t, pp in zip(names, coef, se, tstat, p)]


def run_fit(req: dict) -> dict:
    from arch import arch_model
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import acf
    import statsmodels.api as sm

    warnings.simplefilter("ignore")
    t_start = time.time()
    df = load_dataset(target=req.get("target", "r_gld"))
    info = information_set(df, timing=req.get("target", "r_gld"))
    y = df["y"].to_numpy()
    lo, hi = _sample(df, req.get("start"), req.get("end"))
    dates = [str(d.date()) for d in df["date"]]
    model = req.get("model")
    out: dict = dict(model=model, start=dates[lo], end=dates[hi - 1])

    def lb(x, df_=0):
        r = acorr_ljungbox(x, lags=[10, 20], model_df=df_)
        return dict(Q10=float(r.lb_stat.iloc[0]), p10=float(r.lb_pvalue.iloc[0]),
                    Q20=float(r.lb_stat.iloc[1]), p20=float(r.lb_pvalue.iloc[1]))

    if model == "ols":
        spec_name = req.get("spec", "market+nominal")
        spec = OLS_SPECS[spec_name]
        h = int(req.get("h", 1))
        s = np.arange(lo, hi - h)
        x = design_matrix(info, spec)
        ok = ~np.isnan(x[s]).any(axis=1)
        s = s[ok]
        xs, ys = x[s], y[s + h]
        lags = max(h - 1, int(np.floor(4 * (len(ys) / 100) ** (2 / 9))))
        res = sm.OLS(ys, xs).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        names = ["const"] + spec
        out.update(spec=spec_name, h=h, nobs=int(res.nobs), r2=res.rsquared, adj_r2=res.rsquared_adj,
                   aic=res.aic, bic=res.bic, hac_lags=lags, f_pvalue=float(res.f_pvalue),
                   params=_param_table(names, res.params, res.bse, res.tvalues, res.pvalues),
                   ljung_box=lb(res.resid), arch_lm_p=float(het_arch(res.resid, nlags=10)[1]),
                   series=dict(date=[dates[i + h] for i in s], actual=ys.tolist(),
                               fitted=res.fittedvalues.tolist()),
                   acf=acf(res.resid, nlags=20).tolist())
    elif model == "arima":
        p, q = int(req.get("p", 0)), int(req.get("q", 0))
        if not (0 <= p <= 5 and 0 <= q <= 5):
            raise ValueError("p and q must be between 0 and 5")
        res = ARIMA(y[lo:hi], order=(p, 0, q), trend="c").fit()
        names = res.param_names
        out.update(order=[p, 0, q], nobs=int(res.nobs), aic=res.aic, bic=res.bic, loglik=res.llf,
                   params=_param_table(names, res.params, res.bse, res.tvalues, res.pvalues),
                   ljung_box=lb(res.resid, p + q), arch_lm_p=float(het_arch(res.resid, nlags=10)[1]),
                   series=dict(date=dates[lo:hi], actual=y[lo:hi].tolist(),
                               fitted=(y[lo:hi] - res.resid).tolist()),
                   acf=acf(res.resid, nlags=20).tolist(),
                   forecast=dict(h=list(range(1, 23)), mean=np.asarray(res.forecast(22)).tolist()))
    elif model == "garch":
        name = req.get("variant", "GJR-GARCH(1,1)-t")
        if name not in GARCH_CANDIDATES:
            raise ValueError(f"unknown GARCH variant {name}")
        res = arch_model(y[lo:hi], mean="Constant", **GARCH_CANDIDATES[name]).fit(disp="off")
        prm = res.params
        omega, alpha = prm["omega"], prm["alpha[1]"]
        beta, gamma = prm["beta[1]"], prm.get("gamma[1]", 0.0)
        pers = alpha + beta + 0.5 * gamma
        uncond = omega / (1 - pers) if pers < 1 else float("nan")
        eps = np.linspace(-5, 5, 101)
        s2bar = uncond if np.isfinite(uncond) else float(np.var(y[lo:hi]))
        nic = omega + (alpha + gamma * (eps < 0)) * eps ** 2 + beta * s2bar
        fc = res.forecast(horizon=22, reindex=False).variance.to_numpy()[-1]
        z = res.std_resid
        out.update(variant=name, nobs=int(res.nobs), aic=res.aic, bic=res.bic, loglik=res.loglikelihood,
                   converged=res.convergence_flag == 0, persistence=pers,
                   unconditional_var=uncond, half_life=(math.log(0.5) / math.log(pers)) if 0 < pers < 1 else None,
                   params=_param_table(prm.index, prm.values, res.std_err.values, res.tvalues.values,
                                       res.pvalues.values),
                   ljung_box=lb(z), ljung_box_sq=lb(z ** 2),
                   series=dict(date=dates[lo:hi], abs_return=np.abs(y[lo:hi]).tolist(),
                               sigma=res.conditional_volatility.tolist()),
                   news_impact=dict(eps=eps.tolist(), sigma2=nic.tolist()),
                   forecast=dict(h=list(range(1, 23)), variance=fc.tolist()))
    else:
        raise ValueError("model must be ols, arima or garch")
    out["runtime_seconds"] = round(time.time() - t_start, 2)
    return _clean(out)


def main(argv: list[str]) -> int:
    try:
        if len(argv) < 3:
            raise ValueError("usage: engine.py forecast|fit '<json>' [--out path]")
        cmd, payload = argv[1], json.loads(argv[2])
        if cmd == "forecast":
            out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else ROOT / "app" / "cache" / "last.json"
            res = run_forecast(payload, out)
            emit(dict(type="result", path=str(out), runtime_seconds=res["runtime_seconds"]))
        elif cmd == "fit":
            emit(dict(type="result", data=run_fit(payload)))
        else:
            raise ValueError(f"unknown command {cmd}")
        return 0
    except Exception as exc:  # reported on stdout as JSON
        emit(dict(type="error", message=str(exc), trace=traceback.format_exc(limit=3)))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
