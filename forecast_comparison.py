"""Formal forecast comparison of the mean race for GLD and COMEX gold futures (GC=F), h = 1 and 5.

    python forecast_comparison.py              # GLD, GC=F and the strict-timing GLD check, in parallel
    python forecast_comparison.py --only r_gld

For each target: the split, model selection (AIC, estimation window only) and rolling forecasts of
run_forecasts.py (last 20% evaluated, rolling window, re-estimated at every origin), then
  - RMSE and MAE, and their ratios to the Naive (zero return) benchmark,
  - Diebold-Mariano tests of every model against Naive, and OLS against ARIMA
    (Newey-West variance, Harvey-Leybourne-Newbold correction; forecasting/evaluation.py),
  - directional accuracy: hit rate, a binomial test against 50% and the Pesaran-Timmermann test,
  - Mincer-Zarnowitz regressions of the realised return on each forecast (a = 0, b = 1 test).
Each target uses its own information set (forecasting/data.py, LAG_RULES), so every regressor is
known at the forecast origin. Results go to results/comparison/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from forecasting.data import OLS_SPECS, information_set, load_dataset, split_index
from forecasting.evaluation import MEAN_BENCH, mincer_zarnowitz, pairwise_dm, scoreboard
from forecasting.models import (GARCH_CANDIDATES, ForecastConfig, rolling_forecasts, select_arima,
                                select_garch, select_ols)

ROOT = Path(__file__).resolve().parent
MEAN_MODELS = ["Naive", "HistMean", "OLS", "ARIMA", "ARIMA_alt"]
# run name -> (target column, timing rules in forecasting/data.py::LAG_RULES)
RUNS = {
    "gld": ("r_gld", "r_gld"),
    "gold_fut": ("r_gold_fut", "r_gold_fut"),
    "gld_strict": ("r_gld", "r_gld_strict"),
    # GC=F with the GLD information set: day-t DXY, VIX and Brent are measured after the 13:30
    # gold settle, so this run contains look-ahead. Kept only to show what the timing fix changes.
    "gold_fut_gld_timing": ("r_gold_fut", "r_gld"),
}
LABELS = {"gld": "GLD", "gold_fut": "GC=F", "gld_strict": "GLD, strict 16:00 timing",
          "gold_fut_gld_timing": "GC=F, GLD timing (look-ahead check)"}


def pesaran_timmermann(f: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann (1992) test of no directional predictability. One-sided p-value.

    Undefined (NaN) when the forecast never changes sign: then it cannot time direction at all.
    """
    n = len(y)
    up_f, up_y = f > 0, y > 0
    p_hat = np.mean(up_f == up_y)
    py, px = up_y.mean(), up_f.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if px in (0.0, 1.0) or v_p - v_star <= 0:
        return np.nan, np.nan
    stat = (p_hat - p_star) / np.sqrt(v_p - v_star)
    return float(stat), float(stats.norm.sf(stat))


def directional(fc: pd.DataFrame, h: int) -> pd.DataFrame:
    """Hit rates on days with a non-zero realised return. Naive (0) has no sign and is skipped."""
    rows = []
    ok = fc["actual"] != 0
    y = fc.loc[ok, "actual"].to_numpy()
    n = len(y)
    share_up = float(np.mean(y > 0))
    rows.append(dict(h=h, model="AlwaysUp", n=n, hit_rate=share_up, share_forecast_up=1.0,
                     share_actual_up=share_up,
                     binom_p_vs_50=stats.binomtest(int(np.sum(y > 0)), n, 0.5).pvalue,
                     PT_stat=np.nan, PT_p=np.nan))
    for m in MEAN_MODELS:
        if m == MEAN_BENCH:
            continue
        f = fc.loc[ok, m].to_numpy()
        hits = int(np.sum(np.sign(f) == np.sign(y)))
        pt, ptp = pesaran_timmermann(f, y)
        rows.append(dict(h=h, model=m, n=n, hit_rate=hits / n, share_forecast_up=float(np.mean(f > 0)),
                         share_actual_up=share_up, binom_p_vs_50=stats.binomtest(hits, n, 0.5).pvalue,
                         PT_stat=pt, PT_p=ptp))
    return pd.DataFrame(rows)


def run_one(name: str, eval_frac: float, horizons: tuple[int, ...]) -> dict:
    warnings.simplefilter("ignore")
    target, timing = RUNS[name]
    t_start = time.time()
    df = load_dataset(target=target)
    info = information_set(df, timing=timing)
    y = df["y"].to_numpy()
    t0 = split_index(len(df), eval_frac)
    sel_ols = select_ols(info, y, t0, "aic")
    sel_arima = select_arima(y[:t0], criterion="aic")
    sel_garch = select_garch(y[:t0], criterion="aic")
    ols_spec = sel_ols.loc[0, "spec"]
    arima = (int(sel_arima.loc[0, "p"]), 0, int(sel_arima.loc[0, "q"]))
    alt = sel_arima[(sel_arima.p + sel_arima.q) >= 1].iloc[0]
    arima_alt = (int(alt.p), 0, int(alt.q))
    garch = sel_garch.loc[0, "model"]
    cfg = ForecastConfig(t0=t0, ols_spec=OLS_SPECS[ols_spec],
                         arima_orders={"ARIMA": arima, "ARIMA_alt": arima_alt},
                         garch_spec=GARCH_CANDIDATES[garch], horizons=horizons, scheme="rolling")
    mean_fc, _ = rolling_forecasts(df, info, cfg, progress=False)
    meta = dict(run=name, label=LABELS[name], target=target, timing=timing, n_obs=len(df),
                n_estimation=t0, n_evaluation=len(df) - t0,
                estimation=f"{df.date[0].date()} to {df.date[t0 - 1].date()}",
                evaluation=f"{df.date[t0].date()} to {df.date.iloc[-1].date()}",
                ols_spec=ols_spec, ols_regressors=OLS_SPECS[ols_spec], arima=list(arima),
                arima_alt=list(arima_alt), garch=garch, notes=cfg.notes,
                runtime_seconds=round(time.time() - t_start, 1))
    return dict(meta=meta, fc=mean_fc, sel_ols=sel_ols)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=list(RUNS), nargs="+", default=list(RUNS))
    p.add_argument("--eval-frac", type=float, default=0.2)
    p.add_argument("--out", default=str(ROOT / "results" / "comparison"))
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    horizons = (1, 5)

    with ProcessPoolExecutor(max_workers=len(args.only)) as ex:
        res = dict(zip(args.only, ex.map(run_one, args.only, [args.eval_frac] * len(args.only),
                                          [horizons] * len(args.only))))

    boards, dms, dirs, mzs, metas = [], [], [], [], []
    for name, r in res.items():
        tag = dict(run=name, series=LABELS[name])
        for h in horizons:
            fc = r["fc"][h]
            fc.to_csv(out / f"forecasts_{name}_h{h}.csv", index=False)
            b = scoreboard(fc, MEAN_MODELS, "mean", h).drop(columns="race")
            boards.append(b.assign(**tag))
            dms.append(pairwise_dm(fc, "OLS", "ARIMA", "mean", h).drop(columns="race").assign(**tag))
            dirs.append(directional(fc, h).assign(**tag))
            for m in MEAN_MODELS:
                if m != MEAN_BENCH:
                    mzs.append(dict(**tag, h=h, model=m, **mincer_zarnowitz(fc["actual"], fc[m], h)))
        r["sel_ols"].to_csv(out / f"selection_ols_{name}.csv", index=False)
        metas.append(r["meta"])

    first = lambda d: d[["run", "series"] + [c for c in d.columns if c not in ("run", "series")]]
    board = first(pd.concat(boards, ignore_index=True))
    board.to_csv(out / "scoreboard_rmse_mae.csv", index=False)
    dm_bench = board[board.model != MEAN_BENCH][["run", "series", "h", "model", "n",
                                                "DM_RMSE", "p_RMSE", "DM_MAE", "p_MAE"]]
    dm_bench = dm_bench.rename(columns={"DM_RMSE": "DM_SE", "p_RMSE": "p_SE", "DM_MAE": "DM_AE", "p_MAE": "p_AE"})
    dm_bench.to_csv(out / "dm_vs_naive.csv", index=False)
    first(pd.concat(dms, ignore_index=True)).to_csv(out / "dm_ols_vs_arima.csv", index=False)
    first(pd.concat(dirs, ignore_index=True)).to_csv(out / "directional_accuracy.csv", index=False)
    pd.DataFrame(mzs).to_csv(out / "mincer_zarnowitz.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220, "display.float_format", "{:.4f}".format)
    print(board.to_string(index=False))
    print(first(pd.concat(dirs, ignore_index=True)).to_string(index=False))
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
