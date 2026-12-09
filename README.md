# Hedging Jump Risk Beyond Tangent Delta

Data and code for the manuscript

> **Hedging Jump Risk Beyond Tangent Delta: Joint P–Q Calibration and Local Risk Minimization with American Options**

Xiaoping Hu, School of Economics and Management, Southeast University, Nanjing, China (hxpnj@seu.edu.cn).

## Overview

Tangent (Black–Scholes-type) delta hedges protect only against infinitesimal moves and leave
unhedged the finite, skewed jumps that dominate short-horizon equity risk. This repository
implements the model and empirical exercises that replace the tangent delta with a
jump-averaged *secant* (local risk-minimizing) hedge ratio under a Normal Inverse Gaussian
(NIG) log-return model. The physical measure P and the pricing measure Q are linked through a
truncated minimal martingale measure (MMM) and the Esscher transform, and the hedge ratio is
computed in closed form from a Fourier-cosine (COS) representation of the American value
function.

## Repository structure

```
src/        Julia engine: NIG model, measure transforms, COS American pricing, LRM hedge ratio,
            calibration, and backtesting
scripts/    Julia replication scripts (calibration, hedging horse race, hedge-ratio analysis)
            and Python data-fetching / analysis scripts
data/       Daily returns, discrete dividend records, and dividend yields for eight US equities
results/    Empirical outputs backing Tables 2–6 of the paper
figures/    Figures 1–6 of the paper (PNG and PDF)
```

## Requirements

- Julia 1.11 with the dependencies listed in `Project.toml` / `Manifest.toml`
  (`julia --project=. -e 'using Pkg; Pkg.instantiate()'`).
- Python 3 with `requests`, `pandas`, `matplotlib` for the data-fetching and figure scripts.

## Reproducing the results

The pipeline runs top-to-bottom:

```bash
# 1. Data (already provided in data/; re-run only to refresh)
python3 scripts/fetch_stock_data.py      # daily prices, Eastmoney K-line API (fqt=2)
python3 scripts/fetch_dividends.py       # discrete dividends, Yahoo Finance chart API
python3 scripts/make_returns.py          # log-returns -> data/logreturns.csv
python3 scripts/make_dividend_yields.py  # continuous dividend yields -> data/dividend_yields.csv

# 2. Calibration and hedging (Julia)
julia --project=. scripts/empirical_calibration.jl        # NIG MLE + rolling -> results/calibration_table.csv, rolling_params.csv
julia --project=. scripts/empirical_backtest_extended.jl  # daily/weekly/crash horse race -> backtest_*.csv, dm_tests.csv
julia --project=. scripts/rerun_crash_deam.jl             # 250-day crash subsample + de-Americanization
julia --project=. scripts/hedge_ratio_analysis.jl         # one-step tangent-vs-secant risk -> one_step_risk.csv

# 3. Figures
python3 scripts/make_figures.py
```

The `scripts/validate_*.jl`, `scripts/check_mmm.jl`, and `scripts/diag_xi.jl` files are
internal validation and diagnostic scripts.

## Data

Eight large-capitalization US equities (AAPL, MSFT, NVDA, AMZN, META, GOOGL, JPM, JNJ) over
June 2016 through December 2026:

- `data/<T>_daily.csv` — daily OHLCV, backward-adjusted (dividend- and split-adjusted), from the
  Eastmoney historical K-line API.
- `data/<T>_dividends.csv` — ex-dates and cash amounts, from the Yahoo Finance chart API
  (`events=div`).
- `data/<T>_unadj.csv` — unadjusted daily closes (the dividend-yield denominator).
- `data/logreturns.csv` — daily log-returns (`ticker,date,logret`).
- `data/dividend_yields.csv` — per-ticker continuous dividend yield (`q_ann`, `q_daily`).

The physical measure is estimated on the adjusted (total-return) prices to keep the ex-dividend
drop out of the jump measure; the continuous dividend yield `q` enters the pricing measure
through the risk-neutral drift `r − q`, with the ex-dividend drift recovered as `μ − q`.

## Citation

If you use this code or data, please cite the manuscript (see the journal version). The
manuscript itself is not included in this repository.
