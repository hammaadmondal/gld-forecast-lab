"""Loading the processed dataset, building lagged regressors and splitting the sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "gold_dataset.csv"

# Regressors observed at the close of day t (Yahoo market data, available at the forecast origin).
MARKET_VARS = ["r_dxy", "r_vix", "r_brent"]
# FRED yields are published about one business day late, so at the close of day t only the
# change up to day t-1 is known. These are lagged one extra day.
YIELD_VARS = ["d_real10y", "d_nom10y", "d_breakeven10y"]

# How many rows each regressor is lagged, per target, so that row t holds only what is known at
# the forecast origin. A target return y_{t+1} runs from the target's price at day t to day t+1.
#   r_gld (default, used by the app): origin = evening of day t (New York), after GLD's 16:00
#       close, VIX's 16:15 close, the DXY close and the H.15 / FRED posting (about 16:15) of the
#       yields for day t-1. Day-t market data are known; yields only up to t-1.
#   r_gold_fut: COMEX gold settles at about 13:30 New York time, so y_{t+1} starts at 13:30 on
#       day t. DXY, VIX and Brent (settles 14:30) for day t, and the FRED yields for day t-1
#       (posted about 16:15 on day t), are all measured after that, i.e. inside the target
#       interval. They are lagged one more day: market data t-1, yields t-2.
#   r_gld_strict: a sensitivity check for GLD with the origin exactly at the 16:00 close:
#       Brent (14:30) is known, VIX (16:15) and DXY are not, nor are yesterday's FRED yields.
LAG_RULES: dict[str, dict[str, int]] = {
    "r_gld": {**{v: 0 for v in MARKET_VARS}, **{v: 1 for v in YIELD_VARS}},
    "r_gold_fut": {**{v: 1 for v in MARKET_VARS}, **{v: 2 for v in YIELD_VARS}},
    "r_gld_strict": {"r_dxy": 1, "r_vix": 1, "r_brent": 0, **{v: 2 for v in YIELD_VARS}},
}

# Candidate OLS specifications. Every spec includes the own lag of the target and the three
# market variables. Nominal yield, real yield and breakeven are never all included together,
# because nom10y is approximately real10y + breakeven10y.
OLS_SPECS: dict[str, list[str]] = {
    "market": ["own_lag"] + MARKET_VARS,
    "market+real": ["own_lag"] + MARKET_VARS + ["d_real10y"],
    "market+real+breakeven": ["own_lag"] + MARKET_VARS + ["d_real10y", "d_breakeven10y"],
    "market+nominal": ["own_lag"] + MARKET_VARS + ["d_nom10y"],
}


def load_dataset(path: Path | str = DATA_PATH, target: str = "r_gld") -> pd.DataFrame:
    """Load the processed dataset and add `y`, the target return in percent (100 * log return)."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=[target]).reset_index(drop=True)
    df["y"] = 100.0 * df[target]
    return df


def information_set(df: pd.DataFrame, timing: str = "r_gld") -> pd.DataFrame:
    """Return the variables known at the forecast origin of each day t (row t), in percent units.

    Row t holds own_lag = y_t and each regressor lagged by LAG_RULES[timing] rows (for r_gld:
    market returns on day t, yield changes on day t-1). A forecast made at origin t uses row t
    only, so no future information enters. `timing` defaults to the r_gld rules; pass the target
    name (or "r_gld_strict") to use that target's rules.
    """
    if timing not in LAG_RULES:
        raise ValueError(f"unknown timing {timing!r}; choose one of {sorted(LAG_RULES)}")
    lags = LAG_RULES[timing]
    info = pd.DataFrame(index=df.index)
    info["own_lag"] = df["y"]
    for v in MARKET_VARS:
        info[v] = (100.0 * df[v]).shift(lags[v])   # log returns in percent
    for v in YIELD_VARS:
        info[v] = df[v].shift(lags[v])             # percentage points
    return info


def split_index(n_obs: int, eval_frac: float = 0.2, min_eval: int = 250, min_est: int = 500) -> int:
    """First row of the evaluation window, T0. Rows [0, T0) form the estimation window.

    Raises a ValueError if the requested split leaves fewer than `min_eval` forecasts or fewer
    than `min_est` estimation observations (the brief asks for at least 250 daily forecasts).
    """
    if not 0.0 < eval_frac < 1.0:
        raise ValueError("eval_frac must be between 0 and 1")
    t0 = int(round(n_obs * (1.0 - eval_frac)))
    if n_obs - t0 < min_eval:
        raise ValueError(f"evaluation window has {n_obs - t0} obs, fewer than {min_eval}")
    if t0 < min_est:
        raise ValueError(f"estimation window has {t0} obs, fewer than {min_est}")
    return t0


def design_matrix(info: pd.DataFrame, spec: list[str]) -> np.ndarray:
    """Regressor matrix with a constant in the first column (rows with NaN stay NaN)."""
    x = info[spec].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(x)), x])
