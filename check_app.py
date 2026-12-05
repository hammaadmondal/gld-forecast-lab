"""Check the Django app end to end, through the same URLs the browser uses.

    python check_app.py            (also run by reproduce.py, make_submission_zip.py and CI)
    python check_app.py --quick    (12 of the 72 runs instead of all of them)

It fails (exit status 1) unless:
  1. Django's system checks pass and the page and its static files (Plotly, KaTeX, the app's own
     JavaScript and CSS) are served,
  2. /api/meta offers every precomputed run in app/runs/ for the current dataset,
  3. for every run and horizon, the scoreboards and head-to-head DM tests from /api/score and
     /api/dm equal the Python numbers stored in the run when it was estimated (losses and ratios
     to 1e-6, DM statistics and p-values to 1e-4),
  4. a scored sub-period, a too-short sub-period, every Data tab series and a fit of each Model lab
     model work, and bad input gives a 400 with a message rather than an error page.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOL_BOARD, TOL_DM = 1e-6, 1e-4


def fail(msg: str) -> None:
    print(f"FAILED: {msg}")
    sys.exit(1)


def close(a, b, tol: float) -> bool:
    a_nan = a is None or (isinstance(a, float) and math.isnan(a))
    b_nan = b is None or (isinstance(b, float) and math.isnan(b))
    if a_nan or b_nan:
        return a_nan and b_nan
    return abs(a - b) / max(1.0, abs(b)) <= tol


def main(quick: bool = False) -> None:
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "horserace_site.settings")
    import django
    django.setup()
    from django.conf import settings
    from django.contrib.staticfiles import finders
    from django.core.management import call_command
    from django.test import Client
    from django.test.utils import setup_test_environment

    settings.ALLOWED_HOSTS = list(settings.ALLOWED_HOSTS) + ["testserver"]
    setup_test_environment()
    c = Client()

    def get(url, status=200):
        r = c.get(url)
        if r.status_code != status:
            fail(f"{url} gave {r.status_code}, expected {status}: {r.content[:200]!r}")
        return r.json() if r["Content-Type"].startswith("application/json") else r

    print("1. Django checks, page and static files")
    call_command("check", verbosity=0)
    page = get("/").content.decode()
    for asset in ("dashboard/js/main.js", "dashboard/js/theme.js", "dashboard/css/style.css",
                  "dashboard/vendor/plotly.min.js", "dashboard/vendor/katex/katex.min.js",
                  "dashboard/vendor/katex/contrib/auto-render.min.js"):
        if not finders.find(asset):
            fail(f"static file {asset} is missing")
        if f"/static/{asset}" not in page:
            fail(f"the page does not load {asset}")
    print("  ok")

    print("2. Every precomputed run is offered")
    from engine import ENGINE_VERSION, data_hash
    meta = get("/api/meta")
    files = {p.stem for p in (ROOT / "app" / "runs").glob(f"gld-*-d{data_hash()}-v{ENGINE_VERSION}.json")}
    offered = {r["key"] for r in meta["runs"]}
    if not files:
        fail("no run in app/runs/ matches the dataset; run python app/precompute_grid.py")
    if offered != files:
        fail(f"/api/meta offers {len(offered)} runs, app/runs/ holds {len(files)}")
    print(f"  ok: {len(offered)} runs, dataset {meta['data_hash']}, {meta['n_obs']:,} observations")

    print("3. App numbers against the Python numbers stored in each run")
    runs = sorted(meta["runs"], key=lambda r: r["key"])
    if quick:
        runs = runs[::6]
    checks = 0
    for r in runs:
        stored = json.loads((ROOT / "app" / "runs" / f"{r['key']}.json").read_text(encoding="utf-8"))
        for h in r["config"]["horizons"]:
            sc = get(f"/api/score?key={r['key']}&h={h}")
            ref = {(x["race"], x["model"]): x for x in stored["python_scoreboard"] if x["h"] == h}
            for race in ("mean", "var"):
                for row in sc[race]:
                    want = ref[(race, row["model"])]
                    for col, val in row.items():
                        if col in ("race", "model", "h") or col not in want:
                            continue
                        checks += 1
                        if not close(val, want[col], TOL_BOARD):
                            fail(f"{r['key']} h={h} {race} {row['model']} {col}: app {val}, stored {want[col]}")
            for x in stored["python_dm_pairwise"]:
                if x["h"] != h:
                    continue
                rows = get(f"/api/dm?key={r['key']}&h={h}&race={x['race']}&a={x['model']}&b={x['versus']}")
                row = next(y for y in rows if y["loss"] == x["loss"])
                for col in ("mean_diff", "dm_stat", "p_value"):
                    checks += 1
                    if not close(row[col], x[col], TOL_DM):
                        fail(f"{r['key']} h={h} DM {x['race']} {x['loss']} {col}: app {row[col]}, stored {x[col]}")
    print(f"  ok: {len(runs)} runs, {checks:,} numbers compared")

    print("4. Sub-periods, Data tab, Model lab and bad input")
    key = runs[0]["key"]
    sub = get(f"/api/score?key={key}&h=1&from=2025-01-01&to=2025-12-31")
    if sub["too_short"] or sub["n"] >= get(f"/api/score?key={key}&h=1")["n"]:
        fail("a sub-period was not scored on its own")
    if not get(f"/api/score?key={key}&h=1&from=2025-01-01&to=2025-01-10")["too_short"]:
        fail("a sub-period of fewer than 30 forecasts was not flagged")
    for name in ("gld", "gold_fut", "dxy", "vix", "brent", "real10y", "nom10y", "breakeven10y"):
        if get(f"/api/series?name={name}")["stats"]["n"] < 1000:
            fail(f"series {name} is too short")
    for q in ("model=ols&spec=market&h=1", "model=ols&spec=market%2Bnominal&h=5", "model=arima&p=1&q=1",
              "model=garch&variant=GJR-GARCH(1,1)-t&start=2015-01-01&end=2020-12-31"):
        fit = get(f"/api/lab?{q}")
        if not fit.get("params") or not all(p["se"] is not None for p in fit["params"]):
            fail(f"Model lab {q} returned no estimates")
    for url in ("/api/score?key=nope&h=1", f"/api/score?key={key}&h=3", f"/api/score?key={key}&h=1&from=2025-13-01&to=x",
                "/api/lab?model=ols&spec=bad", "/api/lab?model=arima&p=9&q=0",
                "/api/lab?model=ols&start=2026-11-01&end=2026-11-30", "/api/series?name=nope",
                f"/api/dm?key={key}&h=1&race=mean&a=OLS&b=OLS"):
        if "error" not in get(url, status=400):
            fail(f"{url} gave no message")
    print("  ok")
    print("ALL CHECKS PASSED: the app serves the project's Python results.")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
