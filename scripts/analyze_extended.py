#!/usr/bin/env python3
"""Summarize the extended backtest outputs into the exact numbers the paper tables need."""
import pandas as pd

ORDER = ["BS tangent", "NIG tangent (Q)", "NIG LRM (Q)", "NIG LRM (P-Q Esscher)", "NIG LRM (P-Q MMM)"]

def agg(path):
    df = pd.read_csv(path)
    # mean over tickers per model x moneyness
    return df

print("=" * 70)
print("DAILY (backtest_metrics.csv) — mean over 8 tickers")
d = pd.read_csv("results/backtest_metrics.csv")
piv = d.pivot_table(index="model", columns="moneyness",
                    values=["rmse", "mae", "var95", "var99", "es95", "es99", "turnover", "jump_rmse"])
for m in ORDER:
    row = piv.loc[m]
    print(f"{m:22s} ATM rmse={row['rmse']['ATM']:.4f}  OTM rmse={row['rmse']['OTM']:.4f}  "
          f"OTM es99={row['es99']['OTM']:.4f}  OTM jump_rmse={row['jump_rmse']['OTM']:.4f}  "
          f"ATM turnover={row['turnover']['ATM']:.4f}  OTM var95={row['var95']['OTM']:.4f}")

print()
print("RMSE reduction M4 vs M2 (%):", end=" ")
m4 = d[d.model == "NIG LRM (P-Q Esscher)"].groupby("moneyness").rmse.mean()
m2 = d[d.model == "NIG tangent (Q)"].groupby("moneyness").rmse.mean()
for mm in ["ATM", "OTM"]:
    print(f"{mm}: {(1 - m4[mm]/m2[mm])*100:.2f}%", end="  ")
print()
print("ES99 reduction M4 vs M2 OTM (%):", end=" ")
e4 = d[(d.model == "NIG LRM (P-Q Esscher)") & (d.moneyness == "OTM")].es99.mean()
e2 = d[(d.model == "NIG tangent (Q)") & (d.moneyness == "OTM")].es99.mean()
print(f"{(1 - e4/e2)*100:.2f}%")

print()
print("=" * 70)
print("DM tests (npath=300) — M4-Esscher vs M2-NIGtan, per ticker")
dm = pd.read_csv("results/dm_tests.csv")
for mm in ["ATM", "OTM"]:
    sub = dm[(dm.pair == "M4-Esscher vs M2-NIGtan") & (dm.moneyness == mm)]
    sig = (sub.pval < 0.05).sum()
    print(f"  {mm}: n_sig(0.05)={sig}/8, t-stat range [{sub.tstat.min():.2f}, {sub.tstat.max():.2f}], "
          f"p range [{sub.pval.min():.3f}, {sub.pval.max():.3f}]")

print()
print("=" * 70)
print("WEEKLY (backtest_weekly.csv) — mean over 8 tickers")
w = pd.read_csv("results/backtest_weekly.csv")
wp = w.pivot_table(index="model", columns="moneyness", values=["rmse", "es99", "turnover", "jump_rmse"])
for m in ORDER:
    row = wp.loc[m]
    print(f"{m:22s} ATM rmse={row['rmse']['ATM']:.4f}  OTM rmse={row['rmse']['OTM']:.4f}  "
          f"OTM es99={row['es99']['OTM']:.4f}  OTM jump={row['jump_rmse']['OTM']:.4f}  "
          f"ATM turnover={row['turnover']['ATM']:.4f}")
w4 = w[w.model == "NIG LRM (P-Q Esscher)"].groupby("moneyness").rmse.mean()
w2 = w[w.model == "NIG tangent (Q)"].groupby("moneyness").rmse.mean()
print("weekly RMSE reduction M4 vs M2 (%):", {mm: round((1 - w4[mm]/w2[mm])*100, 2) for mm in ["ATM", "OTM"]})

print()
print("=" * 70)
print("TRANSACTION COSTS (backtest_costs.csv) — OTM net RMSE, mean over tickers")
c = pd.read_csv("results/backtest_costs.csv")
for k in [0.0005, 0.001, 0.002]:
    sub = c[(c.kappa == k) & (c.moneyness == "OTM")]
    print(f"  kappa={k*10000:.0f}bp: ", end="")
    for m in ORDER:
        print(f"{m[:4]}={sub[sub.model == m].rmse.mean():.4f}  ", end="")
    print()

print()
print("=" * 70)
print("CRASH SUBSAMPLE (backtest_crash.csv) — mean over tickers")
cr = pd.read_csv("results/backtest_crash.csv")
cc = pd.read_csv("results/crash_calibration.csv")
print("  crash sigma_ann mean:", round(cc.sigma_ann.mean(), 2), " (full-sample means ~0.24-0.58)")
cp = cr.pivot_table(index="model", columns="moneyness", values=["rmse", "es99", "jump_rmse"])
for m in ORDER:
    row = cp.loc[m]
    print(f"{m:22s} ATM rmse={row['rmse']['ATM']:.4f}  OTM rmse={row['rmse']['OTM']:.4f}  OTM es99={row['es99']['OTM']:.4f}")
c4 = cr[cr.model == "NIG LRM (P-Q Esscher)"].groupby("moneyness").rmse.mean()
c2 = cr[cr.model == "NIG tangent (Q)"].groupby("moneyness").rmse.mean()
print("crash RMSE reduction M4 vs M2 (%):", {mm: round((1 - c4[mm]/c2[mm])*100, 2) for mm in ["ATM", "OTM"]})

print()
print("=" * 70)
print("DE-AMERICANIZATION (american_vs_european.csv)")
da = pd.read_csv("results/american_vs_european.csv")
print(da.round(4).to_string(index=False))
