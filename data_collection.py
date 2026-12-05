"""Data collection and cleaning for the FIN41660 forecasting project (target: GLD, the SPDR Gold Shares ETF).

    python data_collection.py             # rebuild processed files from data/raw (downloads if missing)
    python data_collection.py --refresh   # download everything again from Yahoo Finance and FRED

No modelling is done here. See README.md for sources and caveats.
"""
import argparse
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

START = "2010-01-01"
END = "2026-11-30"  # inclusive; fixed so that reruns cover the same sample

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

YAHOO = {  # column name -> ticker
    "gld": "GLD",        # SPDR Gold Shares ETF (primary target)
    "gold_fut": "GC=F",  # COMEX gold futures, front month (alternative target)
    "dxy": "DX-Y.NYB",   # ICE US Dollar Index
    "vix": "^VIX",       # CBOE volatility index
    "brent": "BZ=F",     # ICE Brent crude futures, front month
}
FRED = {  # column name -> series id (all in percent per annum)
    "real10y": "DFII10",     # 10y TIPS constant-maturity real yield
    "nom10y": "DGS10",       # 10y Treasury constant-maturity yield
    "breakeven10y": "T10YIE",  # 10y breakeven inflation
}
PRICES = ["gld", "gold_fut", "dxy", "vix", "brent"]   # -> log returns
RATES = list(FRED)                         # -> first differences
# A date is kept only if all of these are observed. gold_fut is an alternative column
# and does not decide which dates are kept.
REQUIRED = ["gld", "dxy", "vix", "brent"] + RATES



def write_dataset(data: pd.DataFrame, path: Path) -> None:
    """Write gold_dataset.csv, but keep the existing file when only floating-point noise differs.

    The apps key their precomputed runs by a hash of this file. log() can differ in the last digit
    across machines and numpy builds, which would change the hash and orphan every run in app/runs/
    although the data is the same. Real changes (new dates, revised prices) are still written.
    """
    if path.exists():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        if (list(old.columns) == list(data.columns) and old.index.equals(data.index)
                and np.allclose(old.to_numpy(float), data.to_numpy(float), rtol=1e-12, atol=1e-15,
                                equal_nan=True)):
            print(f"  {path.name}: unchanged apart from rounding noise, kept as is")
            return
    data.to_csv(path)

def download_yahoo(ticker):
    df = yf.download(ticker, start=START,
                     end=(pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                     auto_adjust=False, progress=False, multi_level_index=False)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    df.index.name = "date"
    return df


def download_fred(series_id):
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                     params={"id": series_id, "cosd": START, "coed": END}, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["observation_date"])
    return df.rename(columns={"observation_date": "date"}).set_index("date")


def get_raw(refresh):
    RAW.mkdir(parents=True, exist_ok=True)
    meta_file = RAW / "download_info.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    series = {}
    sources = [(n, t, "yahoo") for n, t in YAHOO.items()] + [(n, s, "fred") for n, s in FRED.items()]
    for name, code, source in sources:
        path = RAW / f"{name}_{source}.csv"
        if refresh or not path.exists():
            df = download_yahoo(code) if source == "yahoo" else download_fred(code)
            df.to_csv(path)
            meta[name] = {"source": source, "code": code, "rows": len(df),
                          "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        series[name] = df["Close" if source == "yahoo" else code].rename(name)
    meta_file.write_text(json.dumps(meta, indent=2))
    return series


def check_series(name, s):
    """Quality checks on one raw series, before any alignment."""
    obs = s.dropna()
    gaps = obs.index.to_series().diff().dt.days
    return {
        "series": name,
        "first": obs.index.min().date(),
        "last": obs.index.max().date(),
        "observations": len(obs),
        "blank_values": int(s.isna().sum()),
        "duplicate_dates": int(s.index.duplicated().sum()),
        "weekend_dates": int((obs.index.dayofweek >= 5).sum()),
        "non_positive": int((obs <= 0).sum()),
        "unchanged_from_prior_day": int((obs.diff() == 0).sum()),
        "longest_gap_calendar_days": int(gaps.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download raw data again")
    args = ap.parse_args()

    series = get_raw(args.refresh)
    OUT.mkdir(parents=True, exist_ok=True)

    checks = pd.DataFrame([check_series(n, s) for n, s in series.items()]).set_index("series")
    checks.to_csv(OUT / "raw_series_checks.csv")

    # All dates seen in any series, with blanks left blank (nothing is filled).
    wide = pd.concat(series.values(), axis=1, sort=True)
    wide.index.name = "date"
    wide.to_csv(OUT / "levels_all_dates.csv")

    # Dates dropped although GLD traded, and which series caused it.
    gold_days = wide[wide["gld"].notna()]
    dropped = gold_days[gold_days[REQUIRED].isna().any(axis=1)]
    pd.DataFrame({"missing_series": dropped[REQUIRED].isna().apply(
        lambda row: ", ".join(row.index[row]), axis=1)}).to_csv(OUT / "dropped_gld_dates.csv")

    # Aligned sample: common dates only, no forward filling.
    data = wide.dropna(subset=REQUIRED).copy()
    assert data.index.is_monotonic_increasing and data.index.is_unique
    assert not (data[PRICES] <= 0).any().any(), "log returns need positive prices"

    # r_t = ln(P_t / P_{t-1}) between consecutive common dates, so all series span the same interval.
    for c in PRICES:
        data[f"r_{c}"] = np.log(data[c] / data[c].shift(1))
    for c in RATES:
        data[f"d_{c}"] = data[c].diff()  # percentage points
    data["days_since_prev"] = data.index.to_series().diff().dt.days
    data = data.iloc[1:]
    write_dataset(data, OUT / "gold_dataset.csv")

    transformed = [f"r_{c}" for c in PRICES] + [f"d_{c}" for c in RATES]
    summary = data[transformed].describe().T
    summary["skew"] = data[transformed].skew()
    summary["excess_kurtosis"] = data[transformed].kurt()
    summary.to_csv(OUT / "summary_stats.csv")

    # Largest moves, for eyeballing bad prints.
    big = []
    for c in transformed:
        z = (data[c] - data[c].mean()) / data[c].std()
        big += [{"date": d.date(), "variable": c, "value": data.at[d, c], "z_score": z[d]}
                for d in z.abs().nlargest(5).index]
    pd.DataFrame(big).to_csv(OUT / "largest_moves.csv", index=False)

    # Futures against the ETF (the ETF has no contract rolls).
    both = wide[["gold_fut", "gld"]].dropna()
    r = np.log(both / both.shift(1)).dropna()
    diff = r["gold_fut"] - r["gld"]
    r.assign(difference=diff).loc[diff.abs() > 0.02].to_csv(OUT / "gold_vs_gld_large_differences.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("RAW SERIES CHECKS\n", checks.T)
    print(f"\nGLD dates: {len(gold_days)}  dropped for a missing series: {len(dropped)}")
    print(f"Final dataset: {len(data)} rows, {data.index.min().date()} to {data.index.max().date()}")
    print("Missing values after cleaning (excl. none expected):", int(data.isna().sum().sum()))
    print("Gap between rows (calendar days):\n", data["days_since_prev"].value_counts().sort_index())
    print("\nSUMMARY\n", summary.round(5))
    print("\nLARGEST MOVES\n", pd.DataFrame(big).round(4).to_string(index=False))
    print(f"\nGC=F vs GLD return correlation: {r['gold_fut'].corr(r['gld']):.4f}; "
          f"days differing by more than 2 pp: {int((diff.abs() > 0.02).sum())}")
    print("Rows per year:\n", data.groupby(data.index.year).size())


if __name__ == "__main__":
    main()
