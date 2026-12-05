"""Every number quoted in Sections 2 and 3 of the report that is not in a scoreboard, plus Figures 1-2.

    python report_stats.py

Reads data/processed/gold_dataset.csv, the raw FRED file for the real yield, results/selection_*.csv
and results/forecasts_var_h1.csv (written by run_forecasts.py, so run that first). Writes
  results/report_stats.txt        every figure, labelled, as quoted in the report
  results/report_stats.json       the same numbers, machine readable
  results/descriptive_stats.csv   Table 2 (full sample, returns in %, yield changes in pp)
  results/adf_full_sample.csv     Table 3 (ADF with a constant, lag order by AIC)
  report/fig/data_series.png      Figure 1 (price, return, 22-day volatility)
  report/fig/data_acf_qq.png      Figure 2 (ACF of returns and squared returns, QQ plot)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import acf, adfuller

from forecasting.data import load_dataset, split_index
from forecasting.evaluation import dm_test, var_losses
from forecasting.models import GARCH_CANDIDATES

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "report" / "fig"
SERIES = [("GLD return", "r_gld", 100), ("Dollar index return", "r_dxy", 100), ("VIX return", "r_vix", 100),
          ("Brent return", "r_brent", 100), ("Delta real yield", "d_real10y", 1),
          ("Delta nominal yield", "d_nom10y", 1), ("Delta breakeven", "d_breakeven10y", 1)]
LEVELS = [("GLD", "gld", True, "r_gld", 100), ("Dollar index", "dxy", True, "r_dxy", 100),
          ("VIX", "vix", True, "r_vix", 100), ("Brent", "brent", True, "r_brent", 100),
          ("Real yield", "real10y", False, "d_real10y", 1), ("Nominal yield", "nom10y", False, "d_nom10y", 1),
          ("Breakeven", "breakeven10y", False, "d_breakeven10y", 1)]


def main() -> None:
    warnings.simplefilter("ignore")
    out: dict = {}
    df = load_dataset(target="r_gld")
    y = df["y"].to_numpy()
    n = len(df)
    t0 = split_index(n)
    out["sample"] = dict(n_obs=n, first=str(df.date[0].date()), last=str(df.date.iloc[-1].date()),
                         n_estimation=t0, n_evaluation=n - t0,
                         estimation_end=str(df.date[t0 - 1].date()), evaluation_start=str(df.date[t0].date()))
    dropped = ROOT / "data" / "processed" / "dropped_gld_dates.csv"
    if dropped.exists():
        out["sample"]["dropped_gld_dates"] = int(len(pd.read_csv(dropped)))

    # ---- Table 2: descriptive statistics, full sample
    rows = []
    for label, col, scale in SERIES:
        x = df[col].to_numpy() * scale
        rows.append(dict(series=label, mean=x.mean(), sd=x.std(ddof=1), min=x.min(), max=x.max(),
                         skew=pd.Series(x).skew(), excess_kurtosis=pd.Series(x).kurt()))
    desc = pd.DataFrame(rows)
    desc.to_csv(RES / "descriptive_stats.csv", index=False)

    # ---- Section 2.3 text figures
    est, ev = y[:t0], y[t0:]
    largest = int(np.argmin(y))
    out["section_2"] = dict(
        annualised_vol_pct=float(y.std(ddof=1) * np.sqrt(252)),
        mean_return_estimation_pct=float(est.mean()), mean_return_evaluation_pct=float(ev.mean()),
        share_up_days_evaluation=float(np.mean(ev > 0)),
        share_up_days_evaluation_nonzero=float(np.mean(ev[ev != 0] > 0)),
        corr_gld_dxy=float(np.corrcoef(df.r_gld, df.r_dxy)[0, 1]),
        corr_gld_real_yield=float(np.corrcoef(df.r_gld, df.d_real10y)[0, 1]),
        largest_fall_pct=float(y[largest]), largest_fall_date=str(df.date[largest].date()),
        price_end_estimation=float(df.gld[t0 - 1]), price_end_estimation_date=str(df.date[t0 - 1].date()),
        price_first_evaluation=float(df.gld[t0]), price_first_evaluation_date=str(df.date[t0].date()),
        price_peak=float(df.gld.max()), price_peak_date=str(df.date[df.gld.idxmax()].date()),
        price_last=float(df.gld.iloc[-1]), price_last_date=str(df.date.iloc[-1].date()),
        real_yield_nonpositive_days_aligned=int((df.real10y <= 0).sum()),
    )
    raw_real = ROOT / "data" / "raw" / "real10y_fred.csv"
    if raw_real.exists():
        r = pd.read_csv(raw_real).iloc[:, 1]
        r = pd.to_numeric(r, errors="coerce").dropna()
        out["section_2"]["real_yield_nonpositive_days_raw_fred"] = int((r <= 0).sum())

    jb, jbp, *_ = jarque_bera(est)
    lm, lmp, *_ = het_arch(est - est.mean(), nlags=10)
    lb_r = acorr_ljungbox(y, lags=[10])
    lb_r2 = acorr_ljungbox(y ** 2, lags=[10])
    acf_r, acf_r2 = acf(y, nlags=20), acf(y ** 2, nlags=20)
    out["stylised_facts"] = dict(
        jarque_bera_estimation=float(jb), jarque_bera_p=float(jbp),
        arch_lm10_estimation=float(lm), arch_lm10_p=float(lmp),
        ljung_box_q10_returns_full=float(lb_r.lb_stat.iloc[0]), ljung_box_q10_returns_p=float(lb_r.lb_pvalue.iloc[0]),
        acf1_returns=float(acf_r[1]),
        ljung_box_q10_squared_full=float(lb_r2.lb_stat.iloc[0]), ljung_box_q10_squared_p=float(lb_r2.lb_pvalue.iloc[0]),
        acf1_squared=float(acf_r2[1]), acf2_squared=float(acf_r2[2]))

    # ---- Table 3: ADF, full sample
    adf_rows = []
    for label, lvl, logged, chg, scale in LEVELS:
        lv = np.log(df[lvl]) if logged else df[lvl]
        s1, p1, *_ = adfuller(lv, autolag="AIC")
        s2, p2, *_ = adfuller(df[chg] * scale, autolag="AIC")
        adf_rows.append(dict(series=label, adf_level=s1, p_level=p1, adf_change=s2, p_change=p2))
    pd.DataFrame(adf_rows).to_csv(RES / "adf_full_sample.csv", index=False)

    # ---- Section 3: AIC differences and GARCH implied quantities
    sel_g = pd.read_csv(RES / "selection_garch.csv").set_index("model")["aic"]
    out["garch_selection"] = dict(
        t_gain_gjr=float(sel_g["GJR-GARCH(1,1)-normal"] - sel_g["GJR-GARCH(1,1)-t"]),
        t_gain_garch=float(sel_g["GARCH(1,1)-normal"] - sel_g["GARCH(1,1)-t"]),
        asymmetry_gain_t=float(sel_g["GARCH(1,1)-t"] - sel_g["GJR-GARCH(1,1)-t"]))
    chosen = pd.read_csv(RES / "selection_garch.csv").loc[0, "model"]
    g = arch_model(est, mean="Constant", **GARCH_CANDIDATES[chosen]).fit(disp="off")
    p = g.params
    pers = p["alpha[1]"] + p["beta[1]"] + 0.5 * p.get("gamma[1]", 0.0)
    uncond = p["omega"] / (1 - pers)
    out["garch_estimates"] = dict(model=chosen, persistence=float(pers),
                                  half_life_days=float(np.log(0.5) / np.log(pers)),
                                  unconditional_vol_daily_pct=float(np.sqrt(uncond)),
                                  unconditional_vol_annual_pct=float(np.sqrt(uncond * 252)))
    sel_o = pd.read_csv(RES / "selection_ols.csv")
    out["ols_selection"] = dict(chosen=sel_o.loc[0, "spec"], nobs=int(sel_o.nobs.iloc[0]),
                                aic_range=float(sel_o.aic.max() - sel_o.aic.min()))

    # ---- Section 5: how much of the variance result comes from 2026 and from one day
    fc = pd.read_csv(RES / "forecasts_var_h1.csv", parse_dates=["target_date"])
    vl = var_losses(fc, ["Naive", "GARCH"])
    gain = vl["QLIKE"]["Naive"] - vl["QLIKE"]["GARCH"]
    in2026 = fc.target_date.dt.year == 2026
    keep = fc.target_date != pd.Timestamp("2026-01-30")
    d_se = vl["SE_var"]["GARCH"] - vl["SE_var"]["Naive"]
    d_q = vl["QLIKE"]["GARCH"] - vl["QLIKE"]["Naive"]
    out["variance_sensitivity_h1"] = dict(
        qlike_gain_share_2026=float(gain[in2026].sum() / gain.sum()),
        se_var_p_all=float(dm_test(d_se.to_numpy(), 1)["p_value"]),
        se_var_p_without_2026_01_30=float(dm_test(d_se[keep].to_numpy(), 1)["p_value"]),
        qlike_p_all=float(dm_test(d_q.to_numpy(), 1)["p_value"]),
        qlike_p_without_2026_01_30=float(dm_test(d_q[keep].to_numpy(), 1)["p_value"]))
    T = len(fc)
    out["hln_factor"] = {f"h{h}": float(np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)) for h in (1, 5)}

    make_figures(df, y, t0)
    (RES / "report_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = []
    for sec, vals in out.items():
        lines.append(f"== {sec}")
        lines += [f"  {k:45s} {v:.4f}" if isinstance(v, float) else f"  {k:45s} {v}" for k, v in vals.items()]
    pd.set_option("display.width", 160, "display.float_format", "{:.3f}".format)
    lines += ["== Table 2: descriptive statistics (full sample)", desc.to_string(index=False),
              "== Table 3: ADF tests (full sample)", pd.DataFrame(adf_rows).to_string(index=False)]
    text = "\n".join(lines)
    (RES / "report_stats.txt").write_text(text, encoding="utf-8")
    print(text)


def make_figures(df: pd.DataFrame, y: np.ndarray, t0: int) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    split = df.date[t0]
    vol = pd.Series(y).rolling(22).std() * np.sqrt(252)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), sharex=True)
    for ax, s, lab, lw in [(axes[0], df.gld, "GLD (USD)", 0.8), (axes[1], y, "Daily return (%)", 0.4),
                           (axes[2], vol, "22-day vol (% p.a.)", 0.8)]:
        ax.plot(df.date, s, color="black", linewidth=lw)
        ax.axvline(split, color="#d62728", linestyle="--", linewidth=0.8)
        ax.set_ylabel(lab)
        ax.grid(color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "data_series.png", dpi=200)
    plt.close(fig)

    band = 1.96 / np.sqrt(len(y))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, a, title in [(axes[0], acf(y, nlags=20)[1:], "ACF of returns"),
                         (axes[1], acf(y ** 2, nlags=20)[1:], "ACF of squared returns")]:
        ax.bar(range(1, 21), a, color="black")
        for b in (band, -band):
            ax.axhline(b, color="#d62728", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Lag")
    z = np.sort((y - y.mean()) / y.std(ddof=1))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    axes[2].scatter(q, z, s=2, color="black")
    axes[2].plot([-4, 4], [-4, 4], color="#d62728")
    axes[2].set_title("Normal QQ plot")
    axes[2].set_xlabel("Normal quantile")
    axes[2].set_ylabel("Standardised return")
    fig.tight_layout()
    fig.savefig(FIG / "data_acf_qq.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
