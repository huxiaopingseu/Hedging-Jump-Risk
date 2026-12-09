#!/usr/bin/env python3
"""Generate all paper figures from the Julia results + raw return data."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import norm, norminvgauss

RES = "results"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "serif", "mathtext.fontset": "stix",
})

calib = pd.read_csv(f"{RES}/calibration_table.csv")

# ---------------------------------------------------------------- Figure 1: NIG fat tails
def fig1():
    row = calib[calib.ticker == "AAPL"].iloc[0]
    a, b, d, mu = row.alpha, row.beta, row.delta_d, row.mu_d
    x = np.linspace(-0.10, 0.10, 2000)
    nig = norminvgauss.pdf(x, a, b, loc=mu, scale=d)
    g = norm.pdf(x, loc=mu, scale=row.std_d)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(x, nig, color="tab:blue", lw=1.4, label="NIG")
    ax.plot(x, g, color="tab:red", lw=1.4, ls="--", label="Gaussian")
    ax.set_xlabel("daily log-return")
    ax.set_ylabel("density")
    ax.set_ylim(0, 22)
    ax.set_title("AAPL return distribution (2016-2026)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_nig_density.png", bbox_inches="tight")
    plt.close(fig)
    print("fig1 ok")


# ---------------------------------------------------------------- Figure 2: MMM non-negativity
def fig2():
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    z = np.linspace(-0.2, 1.0, 1000)
    for _, r in calib.iterrows():
        lam = r["lambda"]
        g = 1.0 - lam * (np.exp(z) - 1.0)
        ax.plot(z, g, lw=1.0, label=r.ticker, alpha=0.9)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("log jump size  $z = \\ln(S_{t}/S_{t-})$")
    ax.set_ylabel("MMM density tilt  $1-\\lambda^*(e^{z}-1)$")
    ax.set_ylim(-3.0, 1.5)
    ax.set_title("Minimal-martingale-measure density tilt")
    # mark truncation region
    ax.axvspan(0.28, 1.0, color="gray", alpha=0.12)
    ax.text(0.55, -2.5, "negative density\n(truncated)", ha="center", fontsize=7, color="dimgray")
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_mmm_nonneg.png", bbox_inches="tight")
    plt.close(fig)
    print("fig2 ok")


# ---------------------------------------------------------------- Figure 3: hedge ratio vs moneyness
def fig3():
    df = pd.read_csv(f"{RES}/one_step_risk.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for ax, t in zip(axes, ["NVDA", "JPM"]):
        sub = df[df.ticker == t]
        ax.plot(sub.moneyness, sub.delta, "o-", lw=1.2, ms=3.5, label="tangent $\\Delta$")
        ax.plot(sub.moneyness, sub.xiP, "s--", lw=1.2, ms=3.5, label="LRM $\\xi$ ($\\nu^P$)")
        ax.plot(sub.moneyness, sub.xiQ, "^-", lw=1.2, ms=3.5, label="LRM $\\xi$ ($\\nu^Q$)")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("moneyness $S/K$")
        ax.set_ylabel("hedge ratio")
        ax.set_title(t)
        ax.set_ylim(-1.05, 0.05)
        if t == "NVDA":
            ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_hedge_ratio.png", bbox_inches="tight")
    plt.close(fig)
    print("fig3 ok")


# ---------------------------------------------------------------- Figure 4: rolling jump-risk dynamics
def fig4():
    ret = pd.read_csv("data/logreturns.csv")
    aapl = ret[ret.ticker == "AAPL"].sort_values("date").reset_index(drop=True)
    W = 250
    roll = aapl.logret.rolling(W)
    vol = roll.std() * np.sqrt(252)
    kurt = roll.kurt()
    dates = pd.to_datetime(aapl.date)
    fig, ax1 = plt.subplots(figsize=(6.8, 2.6))
    ax1.plot(dates, vol, color="tab:blue", lw=0.9, label="annualized vol (left)")
    ax1.set_ylabel("annualized volatility")
    ax1.set_ylim(0, 0.9)
    ax2 = ax1.twinx()
    ax2.plot(dates, kurt, color="tab:red", lw=0.9, alpha=0.85, label="excess kurtosis (right)")
    ax2.set_ylabel("excess kurtosis")
    ax2.set_ylim(0, 40)
    # mark COVID
    ax1.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"), color="orange", alpha=0.18)
    ax1.text(pd.Timestamp("2020-03-20"), 0.62, "COVID", ha="center", fontsize=7, color="darkorange")
    ax1.set_title("AAPL: rolling 250-day volatility and excess kurtosis")
    ax1.legend(loc="upper left", frameon=False)
    ax2.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_rolling.png", bbox_inches="tight")
    plt.close(fig)
    print("fig4 ok")


# ---------------------------------------------------------------- Figure 5: backtest RMSE + ES99
def fig5():
    df = pd.read_csv(f"{RES}/backtest_metrics.csv")
    order = ["BS tangent", "NIG tangent (Q)", "NIG LRM (Q)", "NIG LRM (P-Q Esscher)", "NIG LRM (P-Q MMM)"]
    short = {"BS tangent": "BS-tan", "NIG tangent (Q)": "NIG-tan", "NIG LRM (Q)": "LRM-Q",
             "NIG LRM (P-Q Esscher)": "LRM-PQ(E)", "NIG LRM (P-Q MMM)": "LRM-PQ(M)"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for ax, m in zip(axes, ["ATM", "OTM"]):
        sub = df[df.moneyness == m]
        means = sub.groupby("model")[["rmse", "es99"]].mean().reindex(order)
        x = np.arange(len(order))
        w = 0.38
        ax.bar(x - w / 2, means.rmse, w, color="tab:blue", alpha=0.85, label="RMSE")
        ax.bar(x + w / 2, means.es99, w, color="tab:red", alpha=0.85, label="99% ES")
        ax.set_xticks(x)
        ax.set_xticklabels([short[o] for o in order], rotation=40, ha="right")
        ax.set_title(f"{m} put, 21-day")
        ax.set_ylabel("hedging error")
        if m == "ATM":
            ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_backtest.png", bbox_inches="tight")
    plt.close(fig)
    print("fig5 ok")


# ---------------------------------------------------------------- Figure 6: rolling jump-risk premium
def fig6():
    ret = pd.read_csv("data/logreturns.csv")
    roll = pd.read_csv(f"{RES}/rolling_params.csv")
    # map end_idx -> calendar date per ticker via the return file
    dmap = {t: ret[ret.ticker == t].sort_values("date").reset_index(drop=True).date.tolist()
            for t in ret.ticker.unique()}
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    for t in roll.ticker.unique():
        sub = roll[roll.ticker == t].copy()
        dates = [dmap[t][int(i) - 1] if 0 < int(i) <= len(dmap[t]) else None for i in sub.end_idx]
        sub["date"] = pd.to_datetime(dates)
        sub = sub.sort_values("date")
        ax.plot(sub.date, sub["lambda"], lw=0.8, alpha=0.85, label=t)
    ax.axhline(0, color="k", lw=0.7)
    ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"), color="orange", alpha=0.15)
    ax.text(pd.Timestamp("2020-03-20"), 11.5, "COVID", ha="center", fontsize=7, color="darkorange")
    ax.set_ylabel(r"$\lambda^*_t$ (MMM price of jump risk)")
    ax.set_xlabel("date")
    ax.set_ylim(-4, 14)
    ax.set_title("Rolling 250-day market price of jump risk (positive $\\Rightarrow$ MMM tilt turns negative)")
    ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig6_rolling_premium.png", bbox_inches="tight")
    plt.close(fig)
    print("fig6 ok")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print("all figures written to", FIG)
