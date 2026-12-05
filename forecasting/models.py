"""Model selection on the estimation window, and rolling or expanding out-of-sample forecasts.

Units: returns are in percent (100 * log return), variances in percent squared.

Mean race:  Naive (zero return, the random-walk price forecast; the benchmark),
            HistMean (window average return; a second simple reference),
            OLS (direct h-step regression on lagged regressors), ARIMA(p, 0, q) chosen by
            the criterion, and ARIMA_alt (best order with p + q >= 1, a sensitivity check).
Variance race: Naive (window sample variance, the constant-variance model; the benchmark),
            RW22 (variance of the last 22 trading days; a second simple reference),
            GARCH family model chosen on the estimation window.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA

from .data import OLS_SPECS, design_matrix

GARCH_CANDIDATES: dict[str, dict] = {
    "GARCH(1,1)-normal": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "GARCH(1,1)-t": dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "GJR-GARCH(1,1)-normal": dict(vol="GARCH", p=1, o=1, q=1, dist="normal"),
    "GJR-GARCH(1,1)-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
}
RW_VAR_WINDOW = 22  # one trading month, a convention, not tuned


# --------------------------------------------------------------------------------------
# Model selection (estimation window only)
# --------------------------------------------------------------------------------------

def ols_training_pairs(x: np.ndarray, y: np.ndarray, lo: int, hi: int, h: int):
    """Pairs (x_s, y_{s+h}) with lo <= s and s + h <= hi, dropping rows with missing x."""
    s = np.arange(lo, hi - h + 1)
    xs, ys = x[s], y[s + h]
    ok = ~np.isnan(xs).any(axis=1)
    return xs[ok], ys[ok]


def select_ols(info: pd.DataFrame, y: np.ndarray, t0: int, criterion: str = "aic") -> pd.DataFrame:
    """Compare the candidate OLS specs for h = 1 on rows [0, t0) by AIC and BIC.

    Every candidate is estimated on the same observations (rows where all candidate regressors
    are observed), because information criteria are only comparable on a common sample. The
    yield lags cost one or two extra rows at the start, so without this the smaller specs would
    be scored on more observations than the larger ones.
    """
    all_vars = list(dict.fromkeys(v for spec in OLS_SPECS.values() for v in spec))
    s = np.arange(0, t0 - 1)                     # pairs (x_s, y_{s+1}) inside rows [0, t0)
    common = ~np.isnan(design_matrix(info, all_vars)[s]).any(axis=1)
    rows = []
    for name, spec in OLS_SPECS.items():
        xs, ys = design_matrix(info, spec)[s][common], y[s + 1][common]
        res = sm.OLS(ys, xs).fit()
        rows.append(dict(spec=name, regressors=", ".join(spec), nobs=int(res.nobs),
                         aic=res.aic, bic=res.bic, r2=res.rsquared, adj_r2=res.rsquared_adj))
    out = pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)
    out["selected"] = out.index == 0
    return out


def fit_ols_hac(info: pd.DataFrame, y: np.ndarray, t0: int, spec: list[str], h: int = 1):
    """OLS of y_{s+h} on the regressors at s, on the estimation window, with HAC standard errors."""
    x = info[spec]
    xs, ys = ols_training_pairs(design_matrix(info, spec), y, 0, t0 - 1, h)
    xs = pd.DataFrame(xs, columns=["const"] + list(x.columns))
    lags = max(h - 1, int(np.floor(4 * (len(ys) / 100) ** (2 / 9))))
    return sm.OLS(ys, xs).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def select_arima(y_est: np.ndarray, max_p: int = 3, max_q: int = 3,
                 criterion: str = "aic") -> pd.DataFrame:
    """Grid search over ARMA(p, q) with a constant (d = 0, returns are stationary)."""
    rows = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = ARIMA(y_est, order=(p, 0, q), trend="c").fit()
                    rows.append(dict(p=p, q=q, aic=res.aic, bic=res.bic,
                                     converged=bool(res.mle_retvals.get("converged", True))))
                except Exception as exc:  # pragma: no cover - reported, not hidden
                    rows.append(dict(p=p, q=q, aic=np.nan, bic=np.nan, converged=False,
                                     error=str(exc)))
    out = pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)
    out["selected"] = out.index == 0
    return out


def select_garch(y_est: np.ndarray, criterion: str = "aic") -> pd.DataFrame:
    """Compare the GARCH candidates (constant mean) on the estimation window."""
    rows = []
    for name, spec in GARCH_CANDIDATES.items():
        res = arch_model(y_est, mean="Constant", **spec).fit(disp="off")
        rows.append(dict(model=name, aic=res.aic, bic=res.bic, loglik=res.loglikelihood,
                         converged=res.convergence_flag == 0))
    out = pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)
    out["selected"] = out.index == 0
    return out


# --------------------------------------------------------------------------------------
# Out-of-sample forecasts
# --------------------------------------------------------------------------------------

@dataclass
class ForecastConfig:
    t0: int                                 # first row of the evaluation window
    ols_spec: list[str]
    arima_orders: dict[str, tuple[int, int, int]]   # model name -> (p, 0, q), e.g. {"ARIMA": (0, 0, 0)}
    garch_spec: dict
    horizons: tuple[int, ...] = (1, 5)
    scheme: str = "rolling"                 # "rolling" (fixed length) or "expanding"
    window: int | None = None               # rolling length; default t0 (the estimation size)
    refit_every: int = 1                    # re-estimate every k origins, update data in between
    # Optional slice of the origins (positions k in 0..n_origins), so the app can split the
    # loop across processes. Each origin still uses only data up to t; only optimiser starting
    # values differ at the start of a slice.
    origin_slice: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)


def rolling_forecasts(df: pd.DataFrame, info: pd.DataFrame, cfg: ForecastConfig,
                      progress=True) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    """Produce out-of-sample forecasts for every origin t in the evaluation window.

    At origin t every model is estimated on rows [lo, t] only (lo = t - W + 1 for a rolling
    window, 0 for an expanding one) and forecasts y_{t+h}. Origins run from t0 - 1, so the first
    1-step target is row t0, to the last row for which y_{t+h} exists.
    Returns two dicts keyed by horizon: mean forecasts and variance forecasts.
    `progress` is True (print every 100 origins), False, or a callable f(done, total).
    """
    y = df["y"].to_numpy(dtype=float)
    dates = df["date"].to_numpy()
    n = len(y)
    hmax = max(cfg.horizons)
    w = cfg.window or cfg.t0
    x_ols = design_matrix(info, cfg.ols_spec)

    mean_rows = {h: [] for h in cfg.horizons}
    var_rows = {h: [] for h in cfg.horizons}
    arima_res: dict = {name: None for name in cfg.arima_orders}
    garch_res = None
    betas: dict[int, np.ndarray] = {}
    garch_mod_kwargs = dict(mean="Constant", **cfg.garch_spec)
    n_fail = {"ARIMA": 0, "GARCH": 0}

    origins = range(cfg.t0 - 1, n - 1)
    if cfg.origin_slice is not None:
        origins = origins[cfg.origin_slice[0]:cfg.origin_slice[1]]
    for k, t in enumerate(origins):
        lo = 0 if cfg.scheme == "expanding" else max(0, t - w + 1)
        y_win = y[lo:t + 1]
        refit = (k % cfg.refit_every == 0) or garch_res is None

        # --- OLS: direct regression of y_{s+h} on x_s within the window, for each h
        for h in cfg.horizons:
            if refit or h not in betas:
                xs, ys = ols_training_pairs(x_ols, y, lo, t, h)
                betas[h] = np.linalg.lstsq(xs, ys, rcond=None)[0]

        # --- ARIMA (one or more orders)
        arima_fc = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, order in cfg.arima_orders.items():
                prev = arima_res[name]
                if refit:
                    start = prev.params if prev is not None else None
                    try:
                        res = ARIMA(y_win, order=order, trend="c").fit(start_params=start)
                    except Exception:
                        n_fail["ARIMA"] += 1
                        res = ARIMA(y_win, order=order, trend="c").fit()
                else:
                    res = prev.apply(y_win)
                arima_res[name] = res
                arima_fc[name] = np.asarray(res.forecast(hmax))

        # --- GARCH
        am = arch_model(y_win, **garch_mod_kwargs)
        if refit:
            start = garch_res.params.to_numpy() if garch_res is not None else None
            garch_res = am.fit(disp="off", starting_values=start)
            if garch_res.convergence_flag != 0:
                n_fail["GARCH"] += 1
                garch_res = am.fit(disp="off")
        else:
            garch_res = am.fix(garch_res.params)
        garch_var = garch_res.forecast(horizon=hmax, reindex=False).variance.to_numpy()[-1]

        # --- Benchmarks
        hist_mean = y_win.mean()
        hist_var = y_win.var(ddof=1)
        rw_var = y[max(lo, t - RW_VAR_WINDOW + 1):t + 1].var(ddof=1)

        for h in cfg.horizons:
            if t + h > n - 1:
                continue
            base = dict(origin_date=dates[t], target_date=dates[t + h], actual=y[t + h])
            mean_rows[h].append(dict(base, Naive=0.0, HistMean=hist_mean, OLS=float(x_ols[t] @ betas[h]),
                                     **{name: float(fc[h - 1]) for name, fc in arima_fc.items()}))
            var_rows[h].append(dict(base, proxy=y[t + h] ** 2, Naive=hist_var, RW22=rw_var,
                                    GARCH=float(garch_var[h - 1])))

        if callable(progress):
            progress(k + 1, len(origins))
        elif progress and k % 100 == 0:
            print(f"  origin {k + 1}/{len(origins)}  {pd.Timestamp(dates[t]).date()}", flush=True)

    cfg.notes.append(f"refit failures (fallback used): {n_fail}")
    to_df = lambda rows: {h: pd.DataFrame(r) for h, r in rows.items()}
    return to_df(mean_rows), to_df(var_rows)
