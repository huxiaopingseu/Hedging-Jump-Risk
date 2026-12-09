#!/usr/bin/env python3
"""Estimate each stock's continuous dividend yield q from its discrete dividend
record (data/<T>_dividends.csv) and UNADJUSTED closing prices fetched from Yahoo.

Rationale: the saved daily CSVs are forward-adjusted (fqt=1), so their price LEVEL
is scaled by an accumulated adjustment factor and would bias the dividend yield.
Yahoo's chart API `close` field is the raw (unadjusted) price, which is the correct
denominator for  dividend / price.

Method: for each trading day, compute the trailing 12-month dividend sum D12(t), the
yield y(t) = D12(t)/S(t), and report the sample mean.  This is the standard
"dividend yield" and is the q used in the r-q drift of the pricing model.

Outputs:
  data/<T>_unadj.csv           date, close   (unadjusted price, 2016--2026)
  data/dividend_yields.csv      ticker, q_ann, q_daily, n_div, first_div, last_div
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
PERIOD1 = 1451606400  # 2016-01-01 UTC


def fetch_closes(sym, retries=6):
    params = {"interval": "1d", "period1": PERIOD1, "period2": int(time.time()),
              "events": "div"}
    for a in range(retries):
        try:
            r = requests.get(f"{BASE}/{sym}", params=params, headers=H, timeout=30)
            if r.status_code != 200:
                time.sleep(1.5 * (a + 1)); continue
            res = r["json"] if False else r.json()["chart"]["result"][0]
            ts = res["timestamp"]
            closes = res["indicators"]["quote"][0]["close"]
            rows = []
            for t, c in zip(ts, closes):
                if c is None:
                    continue
                d = datetime.fromtimestamp(int(t), tz=timezone.utc).date().isoformat()
                rows.append((d, float(c)))
            return rows
        except Exception as e:  # noqa: BLE001
            print(f"    retry {a+1}: {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(1.5 * (a + 1))
    return None


def trailing_12m(divs, date):
    # sum of dividends with ex-date within (date-365, date]
    from datetime import timedelta
    lo = date - timedelta(days=365)
    return sum(amt for d, amt in divs if lo < d <= date)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default=None)
    args = ap.parse_args()
    gw = args.gateway or os.popen("ip route | awk '/default/ {print $3; exit}'").read().strip() or "127.0.0.1"
    os.environ["HTTPS_PROXY"] = f"http://{gw}:7897"
    os.environ["HTTP_PROXY"] = f"http://{gw}:7897"

    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    out_rows = []
    for sym in TICKERS:
        div_path = os.path.join(data, f"{sym}_dividends.csv")
        divs = []
        with open(div_path) as f:
            r = csv.reader(f); next(r)
            for row in r:
                divs.append((datetime.strptime(row[0], "%Y-%m-%d").date(), float(row[1])))
        closes = fetch_closes(sym)
        if closes is None:
            print(f"[FAIL] {sym} (no prices)", file=sys.stderr)
            continue
        # save unadjusted closes
        with open(os.path.join(data, f"{sym}_unadj.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "close"]); w.writerows(closes)
        # dividend yield: trailing-12m dividends / price, averaged
        ys = []
        for d, s in closes:
            d12 = trailing_12m(divs, datetime.strptime(d, "%Y-%m-%d").date())
            if s > 0:
                ys.append(d12 / s)
        q_ann = sum(ys) / len(ys) if ys else 0.0
        q_daily = q_ann / 252.0
        first = divs[0][0].isoformat() if divs else ""
        last = divs[-1][0].isoformat() if divs else ""
        out_rows.append((sym, round(q_ann, 6), round(q_daily, 9), len(divs), first, last))
        print(f"[OK] {sym}: q_ann={q_ann:.5f} ({100*q_ann:.3f}%)  q_daily={q_daily:.8f}  "
              f"n_div={len(divs)}  [{first} .. {last}]")
        time.sleep(1.0)

    with open(os.path.join(data, "dividend_yields.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "q_ann", "q_daily", "n_div", "first_div", "last_div"])
        w.writerows(out_rows)
    print(f"[OK] wrote {os.path.join(data, 'dividend_yields.csv')}")


if __name__ == "__main__":
    main()
