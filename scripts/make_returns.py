#!/usr/bin/env python3
"""Regenerate clean log-returns from the SAVED fqt=1 daily CSVs.

Forward-adjustment (fqt=1) yields negative early prices once cumulative dividends
exceed price (an Eastmoney artifact).  We therefore use a COMMON window from
START_DATE onward, where every ticker's adjusted close is strictly positive, and
compute log-returns there.  This preserves a consistent sample period across names
and includes the 2020 COVID crash and the 2022 tightening cycle.
"""
import csv, math, os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
START_DATE = "2016-06-01"
END_DATE = "2026-12-31"
TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "JPM", "JNJ"]


def main():
    all_rows = []
    stats = {}
    for sym in TICKERS:
        path = os.path.join(DATA, f"{sym}_daily.csv")
        closes = []  # (date, close)
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                d = row[0]
                if not (START_DATE <= d <= END_DATE):
                    continue
                closes.append((d, float(row[2])))
        # contiguous positive-price segment
        kept = []
        for i in range(1, len(closes)):
            c0, c1 = closes[i - 1][1], closes[i][1]
            if c0 > 0 and c1 > 0:
                lr = math.log(c1 / c0)
                if abs(lr) < 0.5:
                    kept.append((sym, closes[i][0], round(lr, 10)))
        all_rows.extend(kept)
        stats[sym] = (len(closes), len(kept), closes[0][0] if closes else None,
                      closes[-1][0] if closes else None)
        print(f"{sym}: {len(closes)} days in window, {len(kept)} returns "
              f"[{closes[0][0]} .. {closes[-1][0]}]")

    out = os.path.join(DATA, "logreturns.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "date", "logret"])
        w.writerows(all_rows)
    print(f"[OK] wrote {out} ({len(all_rows)} obs)")


if __name__ == "__main__":
    main()
