#!/usr/bin/env python3
"""Re-fetch US equity daily prices with BACKWARD adjustment (fqt=2, 后复权), which is
stable (positive prices) under long histories with many splits/dividends.  Forward
adjustment (fqt=1) yields negative early prices for AAPL and corrupts log-returns.

Writes data/<T>_daily.csv and a combined data/logreturns.csv with sanity filtering
(drop |logret| > 0.5, i.e. residual corporate-action artifacts).
"""
import csv, math, os, sys, time
import requests

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT, exist_ok=True)

# (symbol, secid)  — 105 = NASDAQ, 106 = NYSE
TICKERS = [
    ("AAPL", "105.AAPL"), ("MSFT", "105.MSFT"), ("NVDA", "105.NVDA"),
    ("AMZN", "105.AMZN"), ("META", "105.META"), ("GOOGL", "105.GOOGL"),
    ("JPM", "106.JPM"), ("JNJ", "106.JNJ"),
]

BASE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch(secid, retries=8):
    params = {
        "secid": secid, "klt": "101", "fqt": "2", "end": "20500101", "lmt": "5000",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }
    for a in range(retries):
        try:
            r = requests.get(BASE, params=params, headers=H, timeout=30)
            j = r.json()
            if j.get("rc") == 0 and j.get("data") and j["data"].get("klines"):
                return j["data"]["klines"]
        except Exception as e:
            print(f"    retry {a+1}: {type(e).__name__}", file=sys.stderr)
        time.sleep(2.0 * (a + 1))
    return None


def main():
    all_rows = []
    for sym, secid in TICKERS:
        kl = fetch(secid)
        if not kl:
            print(f"[FAIL] {sym}", file=sys.stderr)
            continue
        path = os.path.join(OUT, f"{sym}_daily.csv")
        rows = []  # (date, close)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "open", "close", "high", "low", "volume", "amount"])
            for line in kl:
                p = line.split(",")
                w.writerow(p[:7])
                rows.append((p[0], float(p[2])))
        nneg = sum(1 for _, c in rows if c <= 0)
        nret = 0
        ndrop = 0
        for i in range(1, len(rows)):
            c0, c1 = rows[i - 1][1], rows[i][1]
            if c0 <= 0 or c1 <= 0:
                ndrop += 1
                continue
            lr = math.log(c1 / c0)
            if abs(lr) > 0.5:          # residual split/corporate-action artifact
                ndrop += 1
                continue
            all_rows.append((sym, rows[i][0], round(lr, 10)))
            nret += 1
        print(f"[OK] {sym}: {len(rows)} rows, {nneg} non-positive, {nret} returns kept "
              f"({ndrop} dropped)")
        time.sleep(1.5)

    all_path = os.path.join(OUT, "logreturns.csv")
    with open(all_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "date", "logret"])
        w.writerows(all_rows)
    print(f"[OK] combined -> {all_path} ({len(all_rows)} obs)")


if __name__ == "__main__":
    main()
