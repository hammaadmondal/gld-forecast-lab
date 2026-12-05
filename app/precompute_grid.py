"""Precomputes every horserace setting the Django app offers, so a page view only loads results
and never estimates the horserace itself (each run re-estimates three models at every origin).

    python app/precompute_grid.py            # runs what is missing, then writes app/runs/
    python app/precompute_grid.py --list     # prints the grid and stops
    python app/precompute_grid.py --reverse  # a second copy can run at the same time, from the
                                             # other end of the grid; lock files keep them apart

Full engine output goes to app/cache/ (not in git); the compact files the app serves go to
app/runs/ (in git). Each run uses the validated pipeline in app/engine.py (statsmodels, arch),
with the forecast origins split across processes.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

# Evaluation window lengths in days: round numbers plus 10%, 20%, ..., 50% of the sample.
N_EVAL = [250, 419, 500, 838, 1000, 1256, 1500, 1675, 2094, 2500, 3000, 3500]
SCHEMES = ["rolling", "expanding"]
REFIT = [22, 5, 1]  # cheapest first
CACHE = engine.ROOT / "app" / "cache"
RUNS = engine.ROOT / "app" / "runs"


def grid():
    return [dict(n_eval=n, scheme=s, window=None, refit_every=r, horizons=[1, 5])
            for r in REFIT for s in SCHEMES for n in N_EVAL]


def main() -> int:
    n_obs = len(engine.load_dataset())
    todo = grid()
    if "--list" in sys.argv:
        for c in todo:
            print(engine.run_key(c, n_obs))
        print(f"{len(todo)} runs")
        return 0
    log = open(CACHE / "precompute.log", "a", encoding="utf-8")
    t_all = time.time()
    order = list(enumerate(todo, 1))
    if "--reverse" in sys.argv:
        order.reverse()
    for i, cfg in order:
        key = engine.run_key(cfg, n_obs)
        full, small = CACHE / f"{key}.json", RUNS / f"{key}.json"
        lock = CACHE / f"{key}.lock"
        t = time.time()
        if full.exists():
            result = json.loads(full.read_text(encoding="utf-8"))
            how = "cached"
        else:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # another copy has it
            except FileExistsError:
                continue
            os.close(fd)
            try:
                with redirect_stdout(log):
                    result = engine.run_forecast(cfg, full)
            finally:
                lock.unlink(missing_ok=True)
            how = f"estimated in {time.time() - t:.0f} s"
        size = engine.write_compact(result, small)
        print(f"[{i}/{len(todo)}] {key}: {how}, {size / 1e3:.0f} kB "
              f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
