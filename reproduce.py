"""Reproduce every number in the project with one command.

    python reproduce.py              # rebuild data from the saved raw CSVs, run the horserace, the
                                     # report statistics and the robustness comparison, precompute the
                                     # app's 72 runs, check it all agrees, print the default scoreboards
    python reproduce.py --quick      # skip the slow steps (2, 4 and the 72 runs); checks and printout only
    python reproduce.py --refresh    # download the raw data again first (Yahoo/FRED can revise history)

Steps:
  1. data_collection.py        raw CSVs -> data/processed/gold_dataset.csv
  2. run_forecasts.py          model selection, rolling forecasts, scoreboards -> results/
  3. report_stats.py           every Section 2-3 number, Tables 2-3, Figures 1-2 -> results/, report/fig/
  4. forecast_comparison.py    GLD, GC=F and timing checks, direction and Mincer-Zarnowitz tests
                               -> results/comparison/ (Section 5.3, Tables 11-12)
  5. app/precompute_grid.py    the app's 72 runs -> app/cache/ (full) and app/runs/ (compact);
                               runs already in app/cache/ are reused, a fresh start takes 1-2 hours
  6. app/validate_engine.py    the app's default run reproduces results/ (step 2)
  7. check_app.py              the Django app, through its URLs, against the Python numbers
                               stored in every run, plus the Model lab, Data tab and bad input
Finally it prints the default scoreboards, the same numbers the app shows on its first page.
Then start the app with `python manage.py runserver` and open http://127.0.0.1:8000.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list[str], what: str) -> None:
    print(f"\n=== {what}\n$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        sys.exit(f"FAILED: {what} (exit code {res.returncode})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="skip run_forecasts.py and the 72 site runs")
    p.add_argument("--refresh", action="store_true", help="download the raw data again")
    args = p.parse_args()

    run([PY, "data_collection.py"] + (["--refresh"] if args.refresh else []), "1. Build the dataset")
    if not args.quick:
        run([PY, "run_forecasts.py"], "2. Forecasting horserace (writes results/)")
    run([PY, "report_stats.py"], "3. Report statistics, Tables 2-3 and Figures 1-2")
    if not args.quick:
        run([PY, "forecast_comparison.py"], "4. GLD and futures comparison (writes results/comparison/)")

    raw = (ROOT / "data/processed/gold_dataset.csv").read_bytes().replace(b"\r\n", b"\n")
    data_hash = hashlib.sha1(raw).hexdigest()[:10]  # same rule as app/engine.py::data_hash
    n_obs = sum(1 for _ in open(ROOT / "data/processed/gold_dataset.csv")) - 1
    n_eval = round(n_obs * 0.2)
    key = f"gld-e{n_eval}-rolling-r1-h1-5-d{data_hash}-v1"
    out = ROOT / "app" / "cache" / f"{key}.json"
    if not args.quick:
        run([PY, "app/precompute_grid.py"], "5. Precompute the app's 72 runs")
    if out.exists() and (ROOT / "results" / "run_config.json").exists():
        run([PY, "app/validate_engine.py", str(out)], "6. Default app run against results/")
    run([PY, "check_app.py"] + (["--quick"] if args.quick else []),
        "7. The Django app against the stored Python results")
    print_scoreboards()
    print("\nAll steps finished. Start the app with:  python manage.py runserver   (then open http://127.0.0.1:8000)")


def print_scoreboards() -> None:
    """The default scoreboards (last 20% evaluated, rolling window, h = 1 and 5), as the app shows them."""
    import pandas as pd

    pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
    for race, name in [("mean", "MEAN RACE (returns in %)"), ("var", "VARIANCE RACE (variance in %^2)")]:
        board = pd.read_csv(ROOT / "results" / f"scoreboard_{race}.csv")
        print(f"\n=== {name}, default setting")
        print(board.drop(columns="race").to_string(index=False))


if __name__ == "__main__":
    main()
