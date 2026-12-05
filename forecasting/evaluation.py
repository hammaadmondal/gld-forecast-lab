"""Loss functions, scoreboards and the Diebold-Mariano test (written out, not from a library).

Mean losses for a forecast f of the realised return y:
    squared error  (y - f)^2   -> RMSE = sqrt(mean),   absolute error |y - f| -> MAE
Variance losses for a variance forecast s2, with the squared return r^2 as the proxy:
    squared error on the variance (r^2 - s2)^2  -> RMSE on the variance
    QLIKE  ln(s2) + r^2 / s2   (Patton 2011 form; differences between models are the same as in
                                r^2/s2 - ln(r^2/s2) - 1, but it stays finite when r = 0)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MEAN_BENCH = "Naive"
VAR_BENCH = "Naive"


def mean_losses(fc: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    err = fc[models].rsub(fc["actual"], axis=0)
    return {"SE": err ** 2, "AE": err.abs()}


def var_losses(fc: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    s2 = fc[models]
    r2 = fc["proxy"]
    return {"SE_var": s2.rsub(r2, axis=0) ** 2,
            "QLIKE": np.log(s2) + s2.rdiv(r2, axis=0)}


def dm_test(d: np.ndarray, h: int, max_lag: int | None = None) -> dict:
    """Diebold-Mariano test of equal predictive accuracy on the loss differential d_t.

    d_t = L(model)_t - L(benchmark)_t, so a negative mean favours the model.
    DM = dbar / sqrt(LRV / T), where LRV is the Newey-West (Bartlett kernel) long-run variance
        LRV = gamma_0 + 2 * sum_{j=1}^{L} (1 - j / (L + 1)) * gamma_j.
    L defaults to max(h - 1, floor(4 (T/100)^(2/9))): h - 1 is the minimum for h-step forecasts,
    the second term guards against further autocorrelation in the losses.
    The Harvey-Leybourne-Newbold (1997) small-sample factor is applied and the p-value is
    two-sided from a t distribution with T - 1 degrees of freedom.
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    t = len(d)
    if max_lag is None:
        max_lag = max(h - 1, int(np.floor(4 * (t / 100) ** (2 / 9))))
    dbar = d.mean()
    u = d - dbar
    lrv = u @ u / t
    for j in range(1, max_lag + 1):
        lrv += 2 * (1 - j / (max_lag + 1)) * (u[j:] @ u[:-j]) / t
    dm = dbar / np.sqrt(lrv / t)
    hln = np.sqrt((t + 1 - 2 * h + h * (h - 1) / t) / t)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=t - 1)
    return dict(mean_diff=dbar, dm_stat=stat, p_value=p, n=t, hac_lags=max_lag)


def scoreboard(fc: pd.DataFrame, models: list[str], race: str, h: int) -> pd.DataFrame:
    """One row per model: losses, ratio to the benchmark, DM test against the benchmark."""
    if race == "mean":
        losses, bench = mean_losses(fc, models), MEAN_BENCH
        summary = {"RMSE": lambda l: np.sqrt(l["SE"].mean()), "MAE": lambda l: l["AE"].mean()}
        dm_loss = {"RMSE": "SE", "MAE": "AE"}
    else:
        losses, bench = var_losses(fc, models), VAR_BENCH
        summary = {"RMSE_var": lambda l: np.sqrt(l["SE_var"].mean()), "QLIKE": lambda l: l["QLIKE"].mean()}
        dm_loss = {"RMSE_var": "SE_var", "QLIKE": "QLIKE"}
    rows = []
    for m in models:
        row = dict(race=race, h=h, model=m, n=len(fc))
        for name, fn in summary.items():
            val = fn(losses)[m]
            ref = fn(losses)[bench]
            row[name] = val
            row[f"{name}_ratio"] = val / ref
            if m != bench:
                key = dm_loss[name]
                res = dm_test(losses[key][m] - losses[key][bench], h)
                row[f"DM_{name}"] = res["dm_stat"]
                row[f"p_{name}"] = res["p_value"]
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_dm(fc: pd.DataFrame, a: str, b: str, race: str, h: int) -> pd.DataFrame:
    """DM tests of model a against model b on every loss of the race (negative favours a)."""
    losses = mean_losses(fc, [a, b]) if race == "mean" else var_losses(fc, [a, b])
    rows = []
    for name, l in losses.items():
        res = dm_test(l[a] - l[b], h)
        rows.append(dict(race=race, h=h, model=a, versus=b, loss=name, **res))
    return pd.DataFrame(rows)


def cumulative_loss_diff(fc: pd.DataFrame, models: list[str], race: str, loss: str) -> pd.DataFrame:
    """Running sum of L(benchmark) - L(model): rising means the model is pulling ahead."""
    losses = mean_losses(fc, models) if race == "mean" else var_losses(fc, models)
    bench = MEAN_BENCH if race == "mean" else VAR_BENCH
    l = losses[loss]
    out = (l.rsub(l[bench], axis=0)).drop(columns=bench).cumsum()
    out.index = pd.to_datetime(fc["target_date"])
    return out

def mincer_zarnowitz(actual, forecast, h: int) -> dict:
    """Mincer-Zarnowitz regression  y_{t+h} = a + b * f_{t+h|t} + u,  and a Wald test of a = 0, b = 1.

    An efficient (unbiased) forecast has a = 0 and b = 1. Standard errors are Newey-West with the
    same lag rule as the DM test. Undefined when the forecast is constant (for example Naive = 0).
    """
    import statsmodels.api as sm

    y = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if np.allclose(f, f[0]):
        return dict(a=np.nan, b=np.nan, se_a=np.nan, se_b=np.nan, wald=np.nan, p_wald=np.nan, r2=np.nan)
    lags = max(h - 1, int(np.floor(4 * (len(y) / 100) ** (2 / 9))))
    res = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    dev = np.asarray(res.params) - np.array([0.0, 1.0])
    wald = float(dev @ np.linalg.solve(np.asarray(res.cov_params()), dev))   # chi-squared(2) under H0
    return dict(a=float(res.params[0]), b=float(res.params[1]), se_a=float(res.bse[0]),
                se_b=float(res.bse[1]), wald=wald, p_wald=float(stats.chi2.sf(wald, 2)),
                r2=float(res.rsquared))
