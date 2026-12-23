#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Collect domestic daily route stats for regional airports over a date range
and write a single Excel file covering only that range.

Target airports (regional small airports):
  - RKJY: 여수공항
  - RKJJ: 광주공항
  - RKJK: 군산공항
  - RKPU: 울산공항
  - RKPS: 사천공항
  - RKTH: 포항경주공항
  - RKNW: 원주공항

Usage (example):
  python airportal_collect_range.py 2017-01-01 2024-12-31 [output_dir] [airport_codes...]
  python airportal_collect_range.py 2017-01-01 2024-12-31                       # all airports -> ./
  python airportal_collect_range.py 2017-01-01 2024-12-31 data/                 # all airports -> data/
  python airportal_collect_range.py 2017-01-01 2024-12-31 data/ RKJY RKJJ       # specific airports

Output:
  - Separate CSV files per airport: {airport_code}_{start}_to_{end}.csv
"""

import sys
import os
import time
import random
import datetime as dt
from typing import Iterator, Tuple, List

import pandas as pd

# Reuse the validated API-based daily API function
from airportal_jan2022_crawler import fetch_via_api

# Target regional small airports
AIRPORTS = {
    "RKJY": "여수",
    "RKJJ": "광주",
    "RKJK": "군산",
    "RKPU": "울산",
    "RKPS": "사천",
    "RKTH": "포항",
    "RKNW": "원주",
}


def day_iter(start: dt.date, end: dt.date) -> Iterator[dt.date]:
    """Yield each day in [start, end] inclusive."""
    cur = start
    while cur <= end:
        yield cur
        cur += dt.timedelta(days=1)


def save_csv(df: pd.DataFrame, airport_code: str, start: dt.date, end: dt.date, output_dir: str = ".") -> str:
    """Save airport data to CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{airport_code}_{start:%Y-%m-%d}_to_{end:%Y-%m-%d}.csv"
    filepath = os.path.join(output_dir, filename)
    # Ensure order by date
    try:
        if "날짜" in df.columns:
            df = df.sort_values(["날짜"])
    except Exception:
        pass
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return filepath


def main():
    if len(sys.argv) < 3:
        print("Usage: python airportal_collect_range.py YYYY-MM-DD YYYY-MM-DD [output_dir] [airport_codes...]", file=sys.stderr)
        print("Example: python airportal_collect_range.py 2017-01-01 2024-12-31", file=sys.stderr)
        print("Example: python airportal_collect_range.py 2017-01-01 2024-12-31 data/ RKJY RKJJ", file=sys.stderr)
        print(f"Available airports: {', '.join(f'{k}({v})' for k, v in AIRPORTS.items())}", file=sys.stderr)
        sys.exit(2)

    try:
        start = dt.datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
        end = dt.datetime.strptime(sys.argv[2], "%Y-%m-%d").date()
    except Exception:
        print("Invalid date format. Use YYYY-MM-DD.", file=sys.stderr)
        sys.exit(2)

    if end < start:
        start, end = end, start

    output_dir = sys.argv[3] if len(sys.argv) >= 4 else "."

    # Determine which airports to collect
    if len(sys.argv) >= 5:
        # Specific airports provided
        target_airports = [code.upper() for code in sys.argv[4:]]
        invalid = [code for code in target_airports if code not in AIRPORTS]
        if invalid:
            print(f"Invalid airport codes: {invalid}", file=sys.stderr)
            print(f"Available: {', '.join(AIRPORTS.keys())}", file=sys.stderr)
            sys.exit(2)
    else:
        # All airports
        target_airports = list(AIRPORTS.keys())

    print(f"[INFO] Collecting from {start} to {end}")
    print(f"[INFO] Target airports: {', '.join(f'{k}({AIRPORTS[k]})' for k in target_airports)}")
    print(f"[INFO] Output directory: {output_dir}")

    total_days = (end - start).days + 1
    total_rows = 0

    for airport_code in target_airports:
        airport_name = AIRPORTS[airport_code]
        print(f"\n[AIRPORT] {airport_code} ({airport_name})")

        airport_parts: List[pd.DataFrame] = []

        for i, day in enumerate(day_iter(start, end), 1):
            try:
                df = fetch_via_api(day, airport=airport_code, airline_type="D")
                if df is None or df.empty:
                    print(f"  [{i}/{total_days}] {day} - NO DATA")
                    continue
                # Insert date column (first)
                df.insert(0, "날짜", day.strftime("%Y-%m-%d"))
                airport_parts.append(df)
                print(f"  [{i}/{total_days}] {day} - {len(df)} rows")
            except Exception as e:
                print(f"  [{i}/{total_days}] {day} - ERROR: {type(e).__name__}: {e}", file=sys.stderr)
            # Gentle pacing
            time.sleep(0.1 + random.random() * 0.2)

        if not airport_parts:
            print(f"  [SKIP] No data for {airport_code}")
            continue

        # Combine and clean data for this airport
        combined = pd.concat(airport_parts, ignore_index=True)
        for c in combined.columns:
            if combined[c].dtype == object:
                combined[c] = combined[c].map(lambda x: (x or "").replace("\u200b", "").strip() if isinstance(x, str) else x)
        # Numeric columns start after 날짜 and route columns
        for c in combined.columns[4:]:
            try:
                combined[c] = pd.to_numeric(combined[c].astype(str).str.replace(",", ""))
            except Exception:
                pass

        csv_path = save_csv(combined, airport_code, start, end, output_dir)
        print(f"  [CSV] Saved: {csv_path} ({len(combined)} rows)")
        total_rows += len(combined)

    print(f"\n[DONE] Total rows across all airports: {total_rows}")


if __name__ == "__main__":
    main()
