"""Refresh the OLS part of the precomputed app runs after a change to the OLS selection rule.

    python app/refresh_ols_runs.py

The OLS specification is chosen by AIC on the estimation window. When that rule changed (all
candidates are now compared on a common sample, forecasting/models.py::select_ols), only the OLS
selection, the OLS forecasts and the scoreboards that use them change: the ARIMA, GARCH and
benchmark forecasts do not depend on the OLS choice. This script re-selects the OLS spec for each
run in app/cache/, recomputes the OLS forecasts exactly as forecasting/models.py::rolling_forecasts
does (same windows, same re-estimation points), recomputes the Python scoreboards and DM tests,
and rewrites app/cache/ and the compact app/runs/. A fresh `python app/precompute_grid.py` with an
empty app/cache/ gives the same OLS forecasts; it only takes 1 to 2 hours instead of a minute.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
from engine import (MEAN_MODELS, OLS_SPECS, VAR_MODELS, design_matrix, information_set,  # noqa: E402
                    load_dataset, ols_training_pairs, pairwise_dm, records, scoreboard, select_ols)


def ols_forecasts(df, info, spec, t0, scheme, window, refit_every, horizons):
    y = df["y"].to_numpy(dtype=float)
    n = len(y)
    w = window or t0
    x = design_matrix(info, OLS_SPECS[spec])
    out = {h: [] for h in horizons}
    betas = {}
    for k, t in enumerate(range(t0 - 1, n - 1)):
        lo = 0 if scheme == "expanding" else max(0, t - w + 1)
        for h in horizons:
            if k % refit_every == 0 or h not in betas:
                xs, ys = ols_training_pairs(x, y, lo, t, h)
                betas[h] = np.linalg.lstsq(xs, ys, rcond=None)[0]
            if t + h <= n - 1:
                out[h].append(float(x[t] @ betas[h]))
    return out


def refresh(path: Path) -> str:
    res = json.loads(path.read_text(encoding="utf-8"))
    cfg = res["config"]
    df = load_dataset(target=cfg["target"])
    info = information_set(df, timing=cfg["target"])
    y = df["y"].to_numpy()
    t0 = res["split"]["t0"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sel = select_ols(info, y, t0, "aic")
    spec = sel.loc[0, "spec"]
    old = res["chosen"]["ols_spec"]
    fc = ols_forecasts(df, info, spec, t0, cfg["scheme"], cfg["window"], cfg["refit_every"], cfg["horizons"])
    res["selection"]["ols"] = records(sel)
    res["chosen"].update(ols_spec=spec, ols_regressors=OLS_SPECS[spec])
    boards, dms = [], []
    for h in cfg["horizons"]:
        f = res["forecasts"][str(h)]
        assert len(f["mean"]["OLS"]) == len(fc[h])
        f["mean"]["OLS"] = fc[h]
        mean = pd.DataFrame(f["mean"])
        var = pd.DataFrame(f["var"])
        boards.append(scoreboard(mean, MEAN_MODELS, "mean", h))
        boards.append(scoreboard(var, VAR_MODELS, "var", h))
        dms.append(pairwise_dm(mean, "OLS", "ARIMA", "mean", h))
        dms.append(pairwise_dm(var, "GARCH", "RW22", "var", h))
    res["python_scoreboard"] = records(pd.concat(boards, ignore_index=True))
    res["python_dm_pairwise"] = records(pd.concat(dms, ignore_index=True))
    res.setdefault("notes", []).append("OLS selection and forecasts refreshed (common-sample AIC)")
    res = engine._clean(res)
    path.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    engine.write_compact(res, engine.ROOT / "app" / "runs" / path.name)
    return f"{path.stem}: OLS {old} -> {spec}"


def main() -> int:
    files = sorted((engine.ROOT / "app" / "cache").glob("gld-*.json"))
    for p in files:
        print(refresh(p), flush=True)
    print(f"{len(files)} runs refreshed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
