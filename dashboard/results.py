"""Everything the dashboard shows, computed by the project's own Python modules.

The forecasts come from app/runs/ (written by app/precompute_grid.py, which runs app/engine.py and
so forecasting/models.py). Every loss, ratio, Diebold-Mariano test and cumulative loss is computed
here by forecasting/evaluation.py, the module run_forecasts.py and reproduce.py use, so the numbers
match the report and results/ by construction. The Model lab fits with app/engine.py::run_fit
(statsmodels and arch). The browser only draws what these functions return.
"""
from __future__ import annotations

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings

ROOT: Path = settings.PROJECT_ROOT
for p in (ROOT, ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from engine import ENGINE_VERSION, data_hash, run_fit  # noqa: E402
from forecasting.data import DATA_PATH, OLS_SPECS, load_dataset  # noqa: E402
from forecasting.evaluation import cumulative_loss_diff, pairwise_dm, scoreboard  # noqa: E402
from forecasting.models import GARCH_CANDIDATES  # noqa: E402

RUNS_DIR = ROOT / "app" / "runs"
MEAN_MODELS = ["Naive", "HistMean", "OLS", "ARIMA", "ARIMA_alt"]
VAR_MODELS = ["Naive", "RW22", "GARCH"]
HORIZONS = (1, 5)
MIN_SCORED = 30            # a scored sub-period needs at least this many forecasts
MIN_LAB = 250              # the Model lab needs at least this many days
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SERIES = {  # Data tab: level column -> (change column, label, kind)
    "gld": ("r_gld", "GLD (SPDR Gold Shares), USD", "return"),
    "gold_fut": ("r_gold_fut", "Gold futures GC=F, USD/oz", "return"),
    "dxy": ("r_dxy", "US Dollar Index (DXY)", "return"),
    "vix": ("r_vix", "VIX", "return"),
    "brent": ("r_brent", "Brent front-month, USD/bbl", "return"),
    "real10y": ("d_real10y", "10y TIPS real yield, %", "diff"),
    "nom10y": ("d_nom10y", "10y Treasury yield, %", "diff"),
    "breakeven10y": ("d_breakeven10y", "10y breakeven inflation, %", "diff"),
}


class InputError(ValueError):
    """A request the app cannot answer; the message is shown on the page."""


# ------------------------------------------------------------------ JSON helpers

def clean(x):
    """Plain JSON types; NaN and infinity become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(x).date())
    return x


def records(df: pd.DataFrame) -> list[dict]:
    return clean(df.to_dict("records"))


# ------------------------------------------------------------------ data and runs

@lru_cache(maxsize=1)
def dataset() -> pd.DataFrame:
    """The modelling sample (GLD returns in %, as forecasting/data.py prepares it)."""
    return load_dataset(target="r_gld")


@lru_cache(maxsize=1)
def raw_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


@lru_cache(maxsize=1)
def runs_index() -> list[dict]:
    """Every precomputed run for the current dataset and engine version, sorted like the site."""
    out = []
    for p in sorted(RUNS_DIR.glob(f"gld-*-d{data_hash()}-v{ENGINE_VERSION}.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out.append(dict(key=p.stem, config=r["config"], split=r["split"], chosen=r["chosen"],
                        runtime_seconds=r.get("runtime_seconds")))
    out.sort(key=lambda r: (r["config"]["n_eval"], r["config"]["scheme"], r["config"]["refit_every"]))
    return out


def run_keys() -> set[str]:
    return {r["key"] for r in runs_index()}


@lru_cache(maxsize=24)
def load_run(key: str) -> dict:
    if key not in run_keys():
        raise InputError("Unknown run. Pick one of the precomputed settings.")
    return json.loads((RUNS_DIR / f"{key}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=48)
def forecasts(key: str, h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and variance forecast tables for horizon h, rebuilt from a compact run file."""
    if h not in HORIZONS:
        raise InputError("The horizon must be 1 or 5 days.")
    run = load_run(key)
    df = dataset()
    dates = df["date"].to_numpy()
    y = df["y"].to_numpy()
    f = run["forecasts"][str(h)]
    i0 = int(np.searchsorted(dates, np.datetime64(f["first_origin"])))
    n = f["n"]
    if i0 + h + n > len(df):
        raise InputError("This run does not match the dataset.")
    base = pd.DataFrame(dict(origin_date=dates[i0:i0 + n], target_date=dates[i0 + h:i0 + h + n],
                             actual=y[i0 + h:i0 + h + n]))
    m = f["mean"]
    mean = base.assign(Naive=0.0, HistMean=m["HistMean"], OLS=m["OLS"], ARIMA=m["ARIMA"],
                       ARIMA_alt=m["ARIMA_alt"] if m["ARIMA_alt"] is not None else m["ARIMA"])
    var = base.assign(proxy=base["actual"] ** 2, **{k: v for k, v in f["var"].items()})
    return mean, var


def _columns(df: pd.DataFrame) -> dict:
    out = {}
    for c in df.columns:
        if c.endswith("_date"):
            out[c] = [str(d)[:10] for d in df[c].to_numpy()]
        else:
            out[c] = df[c].to_numpy()
    return out


def meta() -> dict:
    df = dataset()
    raw = raw_data()
    runs = runs_index()
    if not runs:
        raise InputError("No precomputed runs match the dataset. Run python app/precompute_grid.py.")
    return clean(dict(start=str(raw["date"].iloc[0].date()), end=str(raw["date"].iloc[-1].date()),
                      n_obs=len(df), dates=[str(d.date()) for d in df["date"]], data_hash=data_hash(),
                      runs=runs, ols_specs=OLS_SPECS, garch_variants=list(GARCH_CANDIDATES)))


def run_payload(key: str) -> dict:
    run = load_run(key)
    out = {k: v for k, v in run.items() if k != "forecasts"}
    out["key"] = key
    out["forecasts"] = {}
    for h in HORIZONS:
        mean, var = forecasts(key, h)
        out["forecasts"][str(h)] = {"mean": _columns(mean), "var": _columns(var)}
    return clean(out)


# ------------------------------------------------------------------ scoring

def _iso(s: str | None, what: str) -> str | None:
    if s in (None, ""):
        return None
    if not ISO.match(s):
        raise InputError(f"{what} must be a date written YYYY-MM-DD.")
    return s


def scored_range(target_dates: np.ndarray, frm: str | None, to: str | None) -> tuple[int, int, bool]:
    """Rows [i0, i1) whose target date lies in [frm, to]; the whole window if no range is given or
    the range holds fewer than MIN_SCORED forecasts (then the flag is True)."""
    n = len(target_dates)
    if not frm or not to:
        return 0, n, False
    d = pd.to_datetime(target_dates)
    i0 = int(np.searchsorted(d, pd.Timestamp(frm), side="left"))
    i1 = int(np.searchsorted(d, pd.Timestamp(to), side="right"))
    if i1 - i0 < MIN_SCORED:
        return 0, n, True
    return i0, i1, False


def score(key: str, h: int, frm: str | None = None, to: str | None = None) -> dict:
    frm, to = _iso(frm, "The start of the scored period"), _iso(to, "The end of the scored period")
    mean, var = forecasts(key, h)
    i0, i1, too_short = scored_range(mean["target_date"].to_numpy(), frm, to)
    m = mean.iloc[i0:i1].reset_index(drop=True)
    v = var.iloc[i0:i1].reset_index(drop=True)
    cum = {"x": [str(d)[:10] for d in m["target_date"].to_numpy()], "mean": {}, "var": {}}
    for loss in ("SE", "AE"):
        c = cumulative_loss_diff(m, MEAN_MODELS, "mean", loss)
        cum["mean"][loss] = {k: c[k].to_numpy() for k in c.columns}
    for loss in ("QLIKE", "SE_var"):
        c = cumulative_loss_diff(v, VAR_MODELS, "var", loss)
        cum["var"][loss] = {k: c[k].to_numpy() for k in c.columns}
    return clean(dict(key=key, h=h, i0=i0, i1=i1, n=i1 - i0, too_short=too_short,
                      ranged=bool(frm and to and not too_short),
                      period=[cum["x"][0], cum["x"][-1]],
                      mean=records(scoreboard(m, MEAN_MODELS, "mean", h)),
                      var=records(scoreboard(v, VAR_MODELS, "var", h)), cum=cum))


def dm(key: str, h: int, race: str, a: str, b: str, frm: str | None = None, to: str | None = None) -> list[dict]:
    models = MEAN_MODELS if race == "mean" else VAR_MODELS if race == "var" else None
    if models is None:
        raise InputError("The race must be mean or var.")
    if a not in models or b not in models:
        raise InputError(f"Models must be among {', '.join(models)}.")
    if a == b:
        raise InputError("Pick two different models.")
    frm, to = _iso(frm, "The start of the scored period"), _iso(to, "The end of the scored period")
    mean, var = forecasts(key, h)
    fc = mean if race == "mean" else var
    i0, i1, _ = scored_range(fc["target_date"].to_numpy(), frm, to)
    return records(pairwise_dm(fc.iloc[i0:i1].reset_index(drop=True), a, b, race, h))


# ------------------------------------------------------------------ data tab

def series(name: str) -> dict:
    if name not in SERIES:
        raise InputError("Unknown series.")
    ret, label, kind = SERIES[name]
    raw = raw_data()
    scale = 100.0 if kind == "return" else 1.0
    ch = raw[ret] * scale
    x = ch.dropna()
    n, m, sd = len(x), x.mean(), x.std(ddof=1)
    z = (x - m) / sd
    vol = (raw["r_gld"] * 100).rolling(22).std(ddof=1) * math.sqrt(252)
    return clean(dict(name=name, label=label, kind=kind, date=[str(d.date()) for d in raw["date"]],
                      level=raw[name].to_numpy(), change=ch.to_numpy(), vol=vol.to_numpy(),
                      stats=dict(n=n, mean=m, sd=sd, skew=float((z ** 3).mean()), kurt=float((z ** 4).mean()),
                                 min=float(x.min()), max=float(x.max()))))


# ------------------------------------------------------------------ model lab

def lab_request(q) -> dict:
    model = q.get("model", "ols")
    meta_ = meta()
    start = _iso(q.get("start") or meta_["start"], "The start date")
    end = _iso(q.get("end") or meta_["end"], "The end date")
    if start >= end:
        raise InputError("The start date must be before the end date.")
    if start > meta_["end"] or end < meta_["start"]:
        raise InputError(f"The data run from {meta_['start']} to {meta_['end']}.")
    d = dataset()["date"]
    nobs = int(((d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))).sum())
    if nobs < MIN_LAB:
        raise InputError(f"That sample has {nobs} trading days; the lab needs at least {MIN_LAB}.")
    req = dict(model=model, start=start, end=end)
    if model == "ols":
        spec, h = q.get("spec", "market"), q.get("h", "1")
        if spec not in OLS_SPECS:
            raise InputError("Unknown regressor set.")
        if h not in ("1", "5"):
            raise InputError("The horizon must be 1 or 5.")
        req.update(spec=spec, h=int(h))
    elif model == "arima":
        try:
            p, qq = int(q.get("p", "1")), int(q.get("q", "1"))
        except ValueError:
            raise InputError("p and q must be whole numbers from 0 to 3.") from None
        if not (0 <= p <= 3 and 0 <= qq <= 3):
            raise InputError("p and q must be whole numbers from 0 to 3.")
        req.update(p=p, q=qq)
    elif model == "garch":
        variant = q.get("variant", "GJR-GARCH(1,1)-t")
        if variant not in GARCH_CANDIDATES:
            raise InputError("Unknown GARCH variant.")
        req.update(variant=variant)
    else:
        raise InputError("The model must be OLS, ARIMA or GARCH.")
    return req


@lru_cache(maxsize=64)
def _lab_cached(frozen: tuple) -> dict:
    return clean(run_fit(dict(frozen)))


def lab(req: dict) -> dict:
    return _lab_cached(tuple(sorted(req.items())))
