# GLD forecasting horserace

FIN41660 Financial Econometrics group project. Can lagged macro-financial variables forecast daily
gold returns better than naive benchmarks, out of sample? The project runs a mean race (OLS, ARIMA
and a historical mean against a zero-return forecast) and a variance race (GJR-GARCH(1,1)-t and a
22-day variance against the constant-variance forecast), scored by RMSE, MAE and QLIKE with
Diebold-Mariano tests.

## Quick start

    pip install -r requirements.txt   # the app's runtime (what Vercel installs)
    python manage.py runserver        # the application, at http://127.0.0.1:8000

To rebuild every number in the report as well:

    pip install -r requirements-reproduce.txt    # adds matplotlib and the data download
    python reproduce.py               # every number in the report, the app check, the scoreboards

`python reproduce.py --quick` skips the slow steps and only rebuilds the data, the report statistics
and the checks. The full run takes about 10 minutes when `app/cache/` or `app/runs/` is present.
Without them, `app/precompute_grid.py` has to rebuild the 72 application runs, which takes 1 to 2
hours on four cores.

## The application (Python, Django)

The whole project is Python. The application is a Django app (`horserace_site/` settings,
`dashboard/` views, template and static files) with no database; it stores nothing. It runs the
same way on your computer and on Vercel. Five tabs:

- **Horserace:** evaluation-window length (12 lengths from 250 to 3,500 days), estimation scheme
  (rolling or expanding), re-estimation frequency (every 1, 5 or 22 days) and horizon (1 or 5 days).
  It shows a verdict per race, both scoreboards (losses, ratios to the benchmark, DM tests), a
  head-to-head DM test of any two models, forecasts against realised values, volatility forecasts,
  cumulative loss differences and the AIC selection tables. Dragging across a time chart scores
  just that sub-period. Forecasts and scoreboards download as CSV.
- **Compare:** any two of the 72 runs side by side.
- **Model lab:** fits OLS, ARIMA(p, 0, q) or a GARCH variant on any sample, with robust standard
  errors and residual diagnostics.
- **Data** and **Method:** the series and the formulas.
- The share button copies a link that reopens the same run, horizon, scored period and tab.

How it computes. Re-estimating three models at hundreds of origins takes minutes, so the forecasts
for the 72 settings are made in advance by `app/precompute_grid.py`, which runs `app/engine.py`
and therefore `forecasting/models.py`. The app loads them from `app/runs/` and computes every loss,
ratio, DM test and cumulative loss on the server with `forecasting/evaluation.py`, the module
`run_forecasts.py` uses, so its numbers match `results/` and the report by construction. The Model
lab fits on the server with statsmodels and arch (`app/engine.py::run_fit`). The browser only draws
the results with Plotly; Plotly and KaTeX are served from `dashboard/static/dashboard/vendor/`, so
the page loads nothing from other sites. Bad input (a window that is too short or not precomputed,
a sample under 250 days, an unknown model) gives a message instead of an error page.

`python check_app.py` checks the app through its own URLs: every scoreboard and DM test of all 72
runs against the Python numbers stored when each run was estimated, plus sub-periods, the Data tab,
the Model lab and bad input. `reproduce.py`, `make_submission_zip.py` and the GitHub workflow
(`.github/workflows/check.yml`) run it.

`app/refresh_ols_runs.py` updates the OLS part of the 72 runs after a change to the OLS selection
rule (used once on 5 December 2026, when AIC was moved to a common sample). It gives the same OLS
forecasts as a fresh `app/precompute_grid.py`, in a minute instead of hours.

### Online version (Vercel)

The same Django app is deployed on Vercel: <https://gld-forecast-lab.vercel.app/>. Vercel finds `manage.py`, installs
`requirements.txt`, runs `collectstatic` and serves the app as one Python function
(`vercel.json` sets its time limit to 60 s and leaves the report, results and raw data out of it).
It redeploys on every push to `main`, so the online app always matches the repository. Settings
come from environment variables (`DJANGO_SECRET_KEY`, optional `DJANGO_ALLOWED_HOSTS`;
`DJANGO_DEBUG` stays unset). The first request after a quiet spell takes a few seconds while the
function starts.

## Repository layout

    data_collection.py        downloads and aligns the data (data/raw -> data/processed)
    forecasting/              data.py, models.py, evaluation.py: the models and the evaluation
    run_forecasts.py          the full horserace, writes results/ and results/figures/
    report_stats.py           every Section 2-3 number of the report, Tables 2-3, Figures 1-2
    forecast_comparison.py    GLD and futures comparison, direction and Mincer-Zarnowitz tests
    reproduce.py              one command for all of the above plus the checks
    manage.py                 starts the Django app
    horserace_site/           Django settings, URLs and the WSGI entry point
    dashboard/                the app: results.py (all numbers), views.py, template, static files
    app/engine.py             one horserace run and the Model lab fits (imports forecasting/)
    app/precompute_grid.py    the 72 application runs -> app/cache/ (full), app/runs/ (compact)
    app/refresh_ols_runs.py   re-select OLS in existing runs after a selection-rule change
    app/validate_engine.py    the app's default run against results/
    check_app.py              the app, through its URLs, against the stored Python results
    vercel.json, .python-version   Vercel settings
    make_submission_zip.py    builds the submission ZIP without caches and large files

## Submission ZIP

    python make_submission_zip.py

writes `submission/<name>.zip` with the code, both requirements files, `README.md`, `reproduce.py`,
the Word report (`report/report.docx`), `data/raw/`, `data/processed/`, `results/` and `app/runs/` (about 16 MB, so the app
works without the 1 to 2 hour precomputation). It leaves out `app/cache/`, `staticfiles/`, `.git/`,
`__pycache__/`, the course brief and the video. Use `--no-runs` to leave out `app/runs/` too. It
runs `check_app.py --quick` first and stops if the check fails (`--skip-check` to zip anyway).

## Data

Raw data downloaded 3 December 2026 (exact times in `data/raw/download_info.json`).
Sample: 4 January 2010 to 30 November 2026, daily.

### Target (decided 3 December 2026)

The target is **GLD** (SPDR Gold Shares ETF), column `r_gld`. GC=F gold futures (`r_gold_fut`) is
kept as an alternative. GLD closes at 16:00 New York time, close to when most regressors are
measured, whereas COMEX gold settles around 13:30. GLD also has no futures contract rolls.
GLD is a fund share price, not the spot price per ounce, and its price reflects the fund's fee.

### Run

    pip install -r requirements-reproduce.txt
    python data_collection.py             # rebuilds data/processed from the saved raw CSVs
    python data_collection.py --refresh   # downloads again (providers can revise history)

### Series

| Column | Source and code | What it is | Economic rationale | Transform |
|---|---|---|---|---|
| gld | Yahoo `GLD` (unadjusted close) | SPDR Gold Shares ETF, USD/share | **primary target** | log return |
| gold_fut | Yahoo `GC=F` | COMEX gold futures, front month, USD/oz | alternative target | log return |
| dxy | Yahoo `DX-Y.NYB` | ICE US Dollar Index | gold is priced in USD | log return |
| vix | Yahoo `^VIX` | S&P 500 implied volatility | safe-haven demand | log return |
| brent | Yahoo `BZ=F` | Brent front-month futures | inflation and commodity channel | log return |
| real10y | FRED `DFII10` | 10y TIPS real yield, % | opportunity cost of holding gold | first difference |
| nom10y | FRED `DGS10` | 10y Treasury yield, % | rates alternative | first difference |
| breakeven10y | FRED `T10YIE` | 10y breakeven inflation, % | inflation-hedge demand | first difference |

Log returns are r_t = ln(P_t / P_{t-1}). Yields use first differences in percentage points,
because the real yield is zero or negative on many days, so its log is undefined.
Brent is used instead of WTI because WTI settled below zero in April 2020.
`nom10y` is close to `real10y + breakeven10y`, so do not put all three in one regression.

### Files

- `data/raw/`: one untouched CSV per series.
- `data/processed/gold_dataset.csv`: **the file to model with**. Aligned levels, `r_*` returns,
  `d_*` yield changes, `days_since_prev`. No missing values except in the futures columns
  (`gold_fut` on 29 January 2018, so `r_gold_fut` is blank that day and the next).
- `data/processed/levels_all_dates.csv`: every date from any series, blanks left blank.
- `data/processed/dropped_gld_dates.csv`: GLD trading dates removed, and why.
- `data/processed/raw_series_checks.csv`, `summary_stats.csv`, `largest_moves.csv`,
  `gold_vs_gld_large_differences.csv`: sanity checks.

### Missing values and non-trading days

A date is kept only if GLD, DXY, VIX, Brent and the three yields are all observed. Futures do not
decide which dates are kept. Nothing is forward-filled or interpolated. Returns are computed
between consecutive kept dates, so every variable covers the same interval. 64 of 4,253 GLD dates
are dropped (mostly US bond-market holidays, and days missing from Yahoo's Brent history), leaving
4,188 rows of returns. After a dropped date, a "daily" return spans two or more trading days.

### Caveats

1. **Lag the regressors.** The dataset is contemporaneous. The brief does not allow same-day
   regressors in a real forecast. FRED yields are also published about one business day late,
   which matters for what is known at the forecast origin.
2. **Closing times still differ a little.** Check the timing of each regressor against GLD's 16:00
   New York close when writing up. Brent settles earlier in the day than GLD closes. For the
   alternative futures target (about 13:30) the mismatch is much larger, and lagged regressors can
   look more predictive of it than they are.
3. **`GC=F` (alternative only) is a stitched front-month series.** It is not roll-adjusted, and many
   days have very low volume in Yahoo's data (about 1,160 days under 100 contracts, which suggests
   a thin expiring contract). Its return correlation with GLD is 0.90, with 20 days differing by
   more than 2 percentage points.
4. **Brent is also an unadjusted futures series**, so roll days carry price jumps. It differs from
   FRED's Brent spot price (`DCOILBRENTEU`), as expected for futures against spot.
5. **Extreme values** (for example GLD -10.8% on 30 January 2026, futures -11.4%) are kept.
   They have not each been checked against news. VIX matches FRED's `VIXCLS`.
6. Yahoo Finance is unofficial and can revise or drop history, so submit the raw CSVs with the code.

## Forecasting horserace (steps 1 to 4 of the brief)

    python run_forecasts.py                       # about 3 minutes; writes results/
    python run_forecasts.py --eval-frac 0.25 --scheme expanding --horizons 1 5

Code: `forecasting/data.py` (lagged information set, sample split), `forecasting/models.py`
(model selection, rolling forecasts), `forecasting/evaluation.py` (losses, Diebold-Mariano),
`run_forecasts.py` (runs everything). `reproduce.py` and the app import the same package.

- **Software:** results reproduced with Python 3.13 and the versions pinned in `requirements.txt` and
  `requirements-reproduce.txt`.
- **Split:** first 80% (3,350 days, 5 Jan 2010 to 19 Jul 2023) for estimation, last 20%
  (838 days, 20 Jul 2023 to 30 Nov 2026) for evaluation. Orders and specifications are chosen by
  AIC on the estimation window only (AIC fixed before any results were seen).
- **Forecasts:** rolling window of 3,350 days, every model re-estimated at every origin,
  horizons h = 1 and h = 5 (the return on day t+5, not the 5-day cumulative return).
  Units: returns in %, variances in %².
- **OLS selection:** the four candidate specifications are compared by AIC on a common sample
  (the rows where every candidate regressor exists), because AIC is only comparable on the same
  observations. AIC picks the market variables without a yield (5 December 2026; before the
  common-sample fix the larger specs were scored on one observation fewer and the nominal yield won).
- **Information set at origin t:** GLD, DXY, VIX and Brent returns of day t; yield changes of
  day t-1 (FRED publishes with about a one-day lag). OLS is a direct h-step regression.
  The lags are set per target in `LAG_RULES` (`forecasting/data.py`). For GC=F, which settles at
  about 13:30 New York time, DXY, VIX and Brent are lagged to day t-1 and the yields to t-2, because
  their day-t values are measured after the settle, inside the return being forecast.
- **Mean race:** Naive = zero return (benchmark), HistMean = window mean, OLS, ARIMA (AIC picks
  (0,0,0), so it equals HistMean), ARIMA_alt = best order with p+q >= 1, a sensitivity check.
- **Variance race:** Naive = window sample variance (benchmark), RW22 = last-22-day variance,
  GARCH = GJR-GARCH(1,1) with Student-t errors (AIC choice). Proxy for the variance: r².
- **Outputs (results/):** `selection_*.csv`, `diagnostics_estimation.txt`, `forecasts_*_h*.csv`,
  `scoreboard_mean.csv`, `scoreboard_var.csv`, `dm_pairwise.csv`, `run_config.json`, `figures/`.

## Formal forecast comparison (GLD and GC=F, h = 1 and 5)

    python forecast_comparison.py         # about 6 minutes; writes results/comparison/

RMSE and MAE with ratios to the Naive forecast, Diebold-Mariano tests against Naive and of OLS
against ARIMA, directional accuracy (hit rate, binomial and Pesaran-Timmermann tests) and
Mincer-Zarnowitz regressions, for GLD, GC=F, a strict-timing GLD check and GC=F with the GLD timing
(a look-ahead check). Summary: `results/comparison/SUMMARY.md`.

## Report statistics

    python report_stats.py                # seconds; needs results/ from run_forecasts.py

Writes `results/report_stats.txt` (and `.json`) with every number quoted in Sections 2 and 3 of the
report that is not in a scoreboard: annualised volatility, window means, share of up days,
correlations, prices, real-yield day counts, Jarque-Bera, ARCH-LM, full-sample Ljung-Box and
autocorrelations, the GARCH AIC gaps, persistence, half-life and unconditional volatility, the
share of the QLIKE gain earned in 2026 and the effect of dropping 30 January 2026. Also writes
`results/descriptive_stats.csv` (Table 2), `results/adf_full_sample.csv` (Table 3) and Figures 1 and
2 (`report/fig/data_series.png`, `report/fig/data_acf_qq.png`).
