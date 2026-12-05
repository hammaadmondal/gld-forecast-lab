"""Steps 1-4 of the horserace: split, select and fit models, out-of-sample forecasts, evaluation.

    python run_forecasts.py                       # defaults: last 20% evaluated, rolling window
    python run_forecasts.py --eval-frac 0.25 --scheme expanding --horizons 1 5

Everything is written to results/ (CSVs, text diagnostics) and results/figures/ (PNGs).
Model selection uses the estimation window only; the evaluation window is touched only by the
out-of-sample loop, where each forecast uses data up to its origin.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from forecasting.data import OLS_SPECS, information_set, load_dataset, split_index
from forecasting.evaluation import cumulative_loss_diff, pairwise_dm, scoreboard
from forecasting.models import (GARCH_CANDIDATES, ForecastConfig, fit_ols_hac, rolling_forecasts,
                                select_arima, select_garch, select_ols)

ROOT = Path(__file__).resolve().parent
MEAN_MODELS = ["Naive", "HistMean", "OLS", "ARIMA", "ARIMA_alt"]
VAR_MODELS = ["Naive", "RW22", "GARCH"]
# Fixed colour per model (categorical order; the benchmark is neutral grey).
COLORS = {"Naive": "#8a8a8a", "OLS": "#257de0", "ARIMA": "#f47230", "HistMean": "#00b894",
          "ARIMA_alt": "#f2a600", "GARCH": "#257de0", "RW22": "#f47230"}
CRITERION = "aic"  # chosen before looking at any results: AIC targets forecast accuracy


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="r_gld", help="return column to forecast (r_gld or r_gold_fut)")
    p.add_argument("--eval-frac", type=float, default=0.2, help="share of observations evaluated")
    p.add_argument("--scheme", choices=["rolling", "expanding"], default="rolling")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 5])
    p.add_argument("--refit-every", type=int, default=1, help="re-estimate every k origins")
    p.add_argument("--out", default=str(ROOT / "results"))
    return p.parse_args()


def diagnostics_text(df, info, t0, y_est, ols_spec, arima_order, garch_name) -> str:
    """In-sample diagnostics of the chosen specifications, on the estimation window only."""
    lines = []
    w = lambda s="": lines.append(s)
    w(f"Estimation window: rows 0-{t0 - 1}, {df.date[0].date()} to {df.date[t0 - 1].date()} ({t0} obs)")
    w()
    w("== Stationarity (ADF, constant, lag order by AIC) ==")
    for name, series in [("log GLD price", np.log(df["gld"].iloc[:t0])), ("GLD return y (%)", y_est)]:
        stat, p, lags, *_ = adfuller(series, autolag="AIC")
        w(f"  {name:20s} ADF = {stat:8.3f}  p = {p:.4f}  lags = {lags}")
    w()
    w("== Return distribution (estimation window) ==")
    jb, jbp, skew, kurt = jarque_bera(y_est)
    w(f"  mean {y_est.mean():.4f}%  sd {y_est.std(ddof=1):.4f}%  skew {skew:.3f}  kurtosis {kurt:.3f}")
    w(f"  Jarque-Bera = {jb:.1f}  p = {jbp:.2e}")
    lm, lmp, *_ = het_arch(y_est - y_est.mean(), nlags=10)
    w(f"  ARCH-LM(10) on demeaned returns = {lm:.1f}  p = {lmp:.2e}")
    w()
    w(f"== OLS (h = 1), spec: {ols_spec}, HAC (Newey-West) standard errors ==")
    ols = fit_ols_hac(info, df["y"].to_numpy(), t0, OLS_SPECS[ols_spec], h=1)
    w(ols.summary().as_text())
    lb = acorr_ljungbox(ols.resid, lags=[10, 20])
    w(f"  Ljung-Box on residuals: Q(10) p = {lb.lb_pvalue.iloc[0]:.4f}, Q(20) p = {lb.lb_pvalue.iloc[1]:.4f}")
    lm, lmp, *_ = het_arch(ols.resid, nlags=10)
    w(f"  ARCH-LM(10) on residuals = {lm:.1f}  p = {lmp:.2e}")
    w()
    w(f"== ARIMA{arima_order} with constant ==")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ar = ARIMA(y_est, order=arima_order, trend="c").fit()
    w(ar.summary().as_text())
    lb = acorr_ljungbox(ar.resid, lags=[10, 20], model_df=arima_order[0] + arima_order[2])
    w(f"  Ljung-Box on residuals: Q(10) p = {lb.lb_pvalue.iloc[0]:.4f}, Q(20) p = {lb.lb_pvalue.iloc[1]:.4f}")
    lm, lmp, *_ = het_arch(ar.resid, nlags=10)
    w(f"  ARCH-LM(10) on residuals = {lm:.1f}  p = {lmp:.2e}  (motivates the GARCH race)")
    w()
    w(f"== {garch_name}, constant mean ==")
    g = arch_model(y_est, mean="Constant", **GARCH_CANDIDATES[garch_name]).fit(disp="off")
    w(g.summary().as_text())
    z = g.std_resid
    lb1 = acorr_ljungbox(z, lags=[10, 20])
    lb2 = acorr_ljungbox(z ** 2, lags=[10, 20])
    w(f"  Ljung-Box std. residuals:         Q(10) p = {lb1.lb_pvalue.iloc[0]:.4f}, Q(20) p = {lb1.lb_pvalue.iloc[1]:.4f}")
    w(f"  Ljung-Box squared std. residuals: Q(10) p = {lb2.lb_pvalue.iloc[0]:.4f}, Q(20) p = {lb2.lb_pvalue.iloc[1]:.4f}")
    p = g.params
    pers = p.get("alpha[1]", 0) + p.get("beta[1]", 0) + 0.5 * p.get("gamma[1]", 0)
    w(f"  persistence alpha + beta + gamma/2 = {pers:.4f}")
    return "\n".join(lines)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    loc = mdates.AutoDateLocator(maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=4)


def make_plots(mean_fc, var_fc, figdir: Path):
    figdir.mkdir(parents=True, exist_ok=True)
    for h, fc in mean_fc.items():
        x = pd.to_datetime(fc["target_date"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, fc["actual"], color="#cfcfcf", linewidth=0.8, label="Realised return")
        for m in ["OLS", "ARIMA", "ARIMA_alt", "HistMean"]:
            ax.plot(x, fc[m], color=COLORS[m], linewidth=1.5, label=m)
        ax.axhline(0, color=COLORS["Naive"], linewidth=1, linestyle="--", label="Naive (0)")
        style(ax, f"GLD daily return and its {h}-day-ahead mean forecasts", "Return (%)")
        fig.tight_layout(); fig.savefig(figdir / f"mean_forecasts_h{h}.png", dpi=150); plt.close(fig)

        # Same forecasts, zoomed in (the realised series dwarfs them)
        fig, ax = plt.subplots(figsize=(10, 3.5))
        for m in ["OLS", "ARIMA", "ARIMA_alt", "HistMean"]:
            ax.plot(x, fc[m], color=COLORS[m], linewidth=1.5, label=m,
                    linestyle=(0, (4, 3)) if m == "ARIMA" else "-", zorder=3 if m == "ARIMA" else 2)
        ax.axhline(0, color=COLORS["Naive"], linewidth=1, linestyle="--", label="Naive (0)")
        style(ax, f"Mean forecasts only, h = {h} (zoomed)", "Forecast return (%)")
        fig.tight_layout(); fig.savefig(figdir / f"mean_forecasts_zoom_h{h}.png", dpi=150); plt.close(fig)

    for h, fc in var_fc.items():
        x = pd.to_datetime(fc["target_date"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x, fc["actual"].abs(), color="#cfcfcf", linewidth=0.8, label="|Realised return|")
        for m in ["GARCH", "RW22", "Naive"]:
            ax.plot(x, np.sqrt(fc[m]), color=COLORS[m], linewidth=1.5, label=f"{m} sigma")
        style(ax, f"GLD volatility forecasts (sigma = sqrt of variance), h = {h}", "Daily volatility (%)")
        fig.tight_layout(); fig.savefig(figdir / f"vol_forecasts_h{h}.png", dpi=150); plt.close(fig)

    for race, fcs, models, losses in [("mean", mean_fc, MEAN_MODELS, ["SE", "AE"]),
                                      ("var", var_fc, VAR_MODELS, ["QLIKE", "SE_var"])]:
        for h, fc in fcs.items():
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, loss in zip(axes, losses):
                cl = cumulative_loss_diff(fc, models, race, loss)
                for m in cl.columns:
                    ax.plot(cl.index, cl[m], color=COLORS[m], linewidth=1.5, label=m)
                ax.axhline(0, color="#8a8a8a", linewidth=1)
                style(ax, f"Cumulative {loss}(Naive) - {loss}(model), h = {h}",
                      "Above 0 = model ahead of Naive")
            fig.tight_layout(); fig.savefig(figdir / f"cum_loss_{race}_h{h}.png", dpi=150); plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---- Step 1: data and split
    df = load_dataset(target=args.target)
    info = information_set(df, timing=args.target)
    y = df["y"].to_numpy()
    t0 = split_index(len(df), args.eval_frac)
    y_est = y[:t0]
    split = dict(target=args.target, n_obs=len(df), eval_frac=args.eval_frac, scheme=args.scheme,
                 horizons=args.horizons, refit_every=args.refit_every, criterion=CRITERION,
                 estimation_start=str(df.date[0].date()), estimation_end=str(df.date[t0 - 1].date()),
                 n_estimation=t0, evaluation_start=str(df.date[t0].date()),
                 evaluation_end=str(df.date.iloc[-1].date()), n_evaluation=len(df) - t0)
    print(json.dumps(split, indent=2))

    # ---- Step 2: specification choices on the estimation window only
    print("Selecting models on the estimation window ...")
    sel_ols = select_ols(info, y, t0, CRITERION)
    sel_arima = select_arima(y_est, criterion=CRITERION)
    sel_garch = select_garch(y_est, criterion=CRITERION)
    sel_ols.to_csv(out / "selection_ols.csv", index=False)
    sel_arima.to_csv(out / "selection_arima.csv", index=False)
    sel_garch.to_csv(out / "selection_garch.csv", index=False)
    ols_spec = sel_ols.loc[0, "spec"]
    arima_order = (int(sel_arima.loc[0, "p"]), 0, int(sel_arima.loc[0, "q"]))
    # Sensitivity model fixed by a rule set in advance: the best order with p + q >= 1, so the
    # race always has a dynamic ARMA even when the criterion picks white noise (0, 0, 0).
    alt = sel_arima[(sel_arima.p + sel_arima.q) >= 1].iloc[0]
    arima_alt_order = (int(alt.p), 0, int(alt.q))
    garch_name = sel_garch.loc[0, "model"]
    split.update(ols_spec=ols_spec, arima_order=list(arima_order),
                 arima_alt_order=list(arima_alt_order), garch_model=garch_name)
    print(f"  OLS: {ols_spec} | ARIMA{arima_order} | ARIMA_alt{arima_alt_order} | {garch_name}")
    (out / "diagnostics_estimation.txt").write_text(
        diagnostics_text(df, info, t0, y_est, ols_spec, arima_order, garch_name), encoding="utf-8")

    # ---- Step 3: out-of-sample forecasts
    print("Out-of-sample forecasts ...")
    cfg = ForecastConfig(t0=t0, ols_spec=OLS_SPECS[ols_spec],
                         arima_orders={"ARIMA": arima_order, "ARIMA_alt": arima_alt_order},
                         garch_spec=GARCH_CANDIDATES[garch_name], horizons=tuple(args.horizons),
                         scheme=args.scheme, refit_every=args.refit_every)
    mean_fc, var_fc = rolling_forecasts(df, info, cfg)
    split["notes"] = cfg.notes
    for h in args.horizons:
        mean_fc[h].to_csv(out / f"forecasts_mean_h{h}.csv", index=False)
        var_fc[h].to_csv(out / f"forecasts_var_h{h}.csv", index=False)

    # ---- Step 4: evaluation
    boards, dms = [], []
    for h in args.horizons:
        boards.append(scoreboard(mean_fc[h], MEAN_MODELS, "mean", h))
        boards.append(scoreboard(var_fc[h], VAR_MODELS, "var", h))
        dms.append(pairwise_dm(mean_fc[h], "OLS", "ARIMA", "mean", h))
        dms.append(pairwise_dm(var_fc[h], "GARCH", "RW22", "var", h))
    board = pd.concat(boards, ignore_index=True)
    board[board.race == "mean"].dropna(axis=1, how="all").to_csv(out / "scoreboard_mean.csv", index=False)
    board[board.race == "var"].dropna(axis=1, how="all").to_csv(out / "scoreboard_var.csv", index=False)
    pd.concat(dms, ignore_index=True).to_csv(out / "dm_pairwise.csv", index=False)
    make_plots(mean_fc, var_fc, out / "figures")

    split["runtime_seconds"] = round(time.time() - t_start, 1)
    (out / "run_config.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
    print("\nMEAN RACE (returns in %)")
    print(board[board.race == "mean"].dropna(axis=1, how="all").drop(columns="race").to_string(index=False))
    print("\nVARIANCE RACE (variance in %^2)")
    print(board[board.race == "var"].dropna(axis=1, how="all").drop(columns="race").to_string(index=False))
    print("\nPAIRWISE DM (negative = first model better)")
    print(pd.concat(dms).to_string(index=False))
    print(f"\nDone in {split['runtime_seconds']} s. Results in {out}")


if __name__ == "__main__":
    main()
