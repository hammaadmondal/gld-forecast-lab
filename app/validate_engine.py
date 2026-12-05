"""Check that an app engine run reproduces the saved run_forecasts.py outputs in results/.

    python app/validate_engine.py app/cache/<file>.json

Compares every forecast column and the Python scoreboard, and prints the largest differences.
The engine splits the origins across processes, so optimiser starting values differ at the
start of each slice. Closed-form models (Naive, HistMean, OLS, RW22) must match to 1e-8.
Numerically optimised models (ARIMA, GARCH) differ only by optimiser tolerance: the check
allows 1% at any single date, measured against the return standard deviation for mean
forecasts and against the forecast itself for variances (in practice below 0.1%).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
res = json.loads(Path(sys.argv[1]).read_text())
worst = {"exact": 0.0, "mle": 0.0}
for h, fc in res["forecasts"].items():
    for race in ("mean", "var"):
        ref = pd.read_csv(ROOT / "results" / f"forecasts_{race}_h{h}.csv")
        got = fc[race]
        assert list(ref["target_date"]) == got["target_date"], f"dates differ h={h} {race}"
        for col in ref.columns[2:]:
            d = np.nanmax(np.abs(ref[col].to_numpy() - np.array(got[col], dtype=float)))
            rel = d / max(1e-12, np.nanmean(np.abs(ref[col])))
            kind = "mle" if col in ("ARIMA", "ARIMA_alt", "GARCH") else "exact"
            if kind == "exact":
                worst[kind] = max(worst[kind], d)
            else:  # mean forecasts relative to the return sd, variances relative to their level
                scale = ref["actual"].std() if race == "mean" else np.abs(ref[col].to_numpy())
                worst[kind] = max(worst[kind], np.nanmax(np.abs(ref[col].to_numpy()
                                                         - np.array(got[col], dtype=float)) / scale))
board = pd.DataFrame(res["python_scoreboard"])
for race, metrics in (("mean", ["RMSE", "MAE", "p_RMSE", "p_MAE"]), ("var", ["RMSE_var", "QLIKE", "p_RMSE_var", "p_QLIKE"])):
    ref = pd.read_csv(ROOT / "results" / f"scoreboard_{race}.csv")
    got = board[board.race == race].reset_index(drop=True)
    for m in metrics:
        d = np.nanmax(np.abs(ref[m].to_numpy() - got[m].to_numpy()))
        print(f"scoreboard {race:4s} {m:10s} max abs diff {d:.2e}")
ok = worst["exact"] < 1e-8 and worst["mle"] < 1e-2
print("OK" if ok else "LARGE DIFFERENCES",
      f"(closed-form models max abs diff {worst['exact']:.1e}, ARIMA/GARCH max relative diff {worst['mle']:.1e})")
sys.exit(0 if ok else 1)
