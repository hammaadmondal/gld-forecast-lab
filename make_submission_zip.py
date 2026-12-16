"""Build the submission ZIP: code, data, results and report, without caches or large files.

    python make_submission_zip.py                      # submission/FIN41660_gld_horserace.zip
    python make_submission_zip.py --name Surname1_Surname2_Surname3
    python make_submission_zip.py --no-runs            # leave out app/runs/ (about 16 MB)
    python make_submission_zip.py --skip-check         # zip without running check_sync.py first

Before zipping it runs check_app.py, so a zip whose app does not reproduce the results is not made.

Left out: app/cache/ (full engine output, about 56 MB), staticfiles/ (collected static files), .git/,
__pycache__/, node_modules/, the course brief (Group_Assignment.pdf), presentation/ and any video,
which is uploaded separately. Without app/runs/ and app/cache/, `python reproduce.py` rebuilds the
72 application runs, which takes 1 to 2 hours.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE = ["README.md", "requirements.txt", "reproduce.py", "data_collection.py", "run_forecasts.py",
           "forecast_comparison.py", "report_stats.py", "make_submission_zip.py", "check_app.py", "manage.py",
           "requirements-reproduce.txt", ".python-version", "forecasting", "horserace_site", "dashboard", "app", "data/raw", "data/processed", "results",
           "report/report.docx", ".github", "vercel.json"]
SKIP_DIRS = {"__pycache__", ".git", "staticfiles", "cache"}
SKIP_SUFFIXES = {".pyc", ".mp4", ".mov", ".tmp", ".lock"}


def files(no_runs: bool):
    for item in INCLUDE:
        p = ROOT / item
        if not p.exists():
            print(f"  missing, skipped: {item}")
            continue
        for f in [p] if p.is_file() else sorted(p.rglob("*")):
            rel = f.relative_to(ROOT)
            if not f.is_file() or SKIP_DIRS & set(rel.parts) or f.suffix.lower() in SKIP_SUFFIXES:
                continue
            if no_runs and rel.parts[:2] == ("app", "runs"):
                continue
            yield f, rel


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="FIN41660_gld_horserace")
    p.add_argument("--no-runs", action="store_true", help="leave out app/runs/")
    p.add_argument("--skip-check", action="store_true", help="do not run check_app.py first")
    args = p.parse_args()
    if not args.skip_check:
        if subprocess.run([sys.executable, "check_app.py", "--quick"], cwd=ROOT).returncode != 0:
            sys.exit("Not zipped: the app check failed (see above).")
    out = ROOT / "submission" / f"{args.name}.zip"
    out.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, rel in files(args.no_runs):
            z.write(f, Path(args.name) / rel)
            n += 1
    print(f"{n} files, {out.stat().st_size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
