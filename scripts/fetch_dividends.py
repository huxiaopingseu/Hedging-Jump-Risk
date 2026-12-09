#!/usr/bin/env python3
"""Fetch US equity per-share cash dividends (ex-date + amount) from Yahoo Finance
for the eight names in the hedging-jump-risk sample, over ~2016--2026.

Uses the Yahoo chart API with events=div, routed through the Clash proxy
(HTTPS_PROXY must be set to http://<gateway>:7897 before running, or use --gateway).

Writes data/<T>_dividends.csv  (date, amount)   and data/all_dividends.csv (ticker,date,amount).
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone

import requests

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "JPM", "JNJ"]

BASE = "https://query1.finance.yahoo.com/v8/finance/chart"
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}

# 2016-01-01 00:00:00 UTC -> now  (covers the paper's 2016--2026 window + margin)
PERIOD1 = 1451606400


def fetch_divs(sym, retries=6):
    params = {"events": "div", "interval": "1d", "period1": PERIOD1,
              "period2": int(time.time()), "includeAdjustedClose": "false"}
    for a in range(retries):
        try:
            r = requests.get(f"{BASE}/{sym}", params=params, headers=H, timeout=30)
            if r.status_code != 200:
                print(f"    retry {a+1}: HTTP {r.status_code}", file=sys.stderr)
                time.sleep(1.5 * (a + 1))
                continue
            j = r.json()
            res = j["chart"]["result"][0]
            divs = res.get("events", {}).get("dividends", {})
            rows = []
            for ts in sorted(divs.keys()):
                d = divs[ts]
                dt = datetime.fromtimestamp(int(d["date"]), tz=timezone.utc).date().isoformat()
                rows.append((dt, float(d["amount"])))
            return rows
        except Exception as e:  # noqa: BLE001
            print(f"    retry {a+1}: {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(1.5 * (a + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default=None, help="proxy gateway IP (default: auto from route)")
    args = ap.parse_args()

    if args.gateway:
        gw = args.gateway
    else:
        gw = os.popen("ip route | awk '/default/ {print $3; exit}'").read().strip() or "127.0.0.1"
    os.environ["HTTPS_PROXY"] = f"http://{gw}:7897"
    os.environ["HTTP_PROXY"] = f"http://{gw}:7897"

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(out, exist_ok=True)

    all_rows = []
    for sym in TICKERS:
        rows = fetch_divs(sym)
        if rows is None:
            print(f"[FAIL] {sym}", file=sys.stderr)
            continue
        path = os.path.join(out, f"{sym}_dividends.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "amount"])
            w.writerows(rows)
        for dt, amt in rows:
            all_rows.append((sym, dt, amt))
        print(f"[OK] {sym}: {len(rows)} dividends  {rows[0][0] if rows else '-'} .. "
              f"{rows[-1][0] if rows else '-'}  -> {os.path.basename(path)}")
        time.sleep(1.0)

    all_path = os.path.join(out, "all_dividends.csv")
    with open(all_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "date", "amount"])
        w.writerows(all_rows)
    print(f"[OK] combined -> {all_path} ({len(all_rows)} obs)")


if __name__ == "__main__":
    main()
