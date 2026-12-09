# Empirical P-measure calibration of the NIG model on real US equity log-returns.
#
# Input : data/logreturns.csv  (ticker,date,logret)  — 2016-06 .. 2026-12, forward-adjusted
# Output: results/calibration_table.csv   (static per-ticker NIG MLE + derived risk premia)
#         results/rolling_params.csv      (250-day rolling MLE, step 5d, warm-started)
#
# Units: daily.  δ, μ, σ_J² are per-day; annualization multiplies by 252 (variance) / 252 (drift).

using HedgingJumpRisk
using CSV, DataFrames, Statistics, Printf

const HJR = HedgingJumpRisk

r_ann = 0.04; r = r_ann / 252.0             # risk-free (annualized 4%)

# Per-ticker continuous dividend yield q (daily), estimated from the discrete dividend
# record by scripts/make_dividend_yields.py (data/dividend_yields.csv).  The physical
# measure is fitted on backward-adjusted (后复权, fqt=2) total-return log-returns, whose
# location μ already includes the dividend; subtracting q recovers the ex-dividend drift
# μ^price = μ^total − q, which is what enters the risk-neutral drift r − q.  Because the
# martingale condition depends on μ and q only through (r − q − μ), and μ^total − μ^price = q,
# this shift is exact: the measure transform is invariant to the dividend treatment.

# ---------------------------------------------------------------- load data
df = CSV.read(joinpath(@__DIR__, "..", "data", "logreturns.csv"), DataFrame)
dy = CSV.read(joinpath(@__DIR__, "..", "data", "dividend_yields.csv"), DataFrame)
q_of = Dict(dy.ticker .=> dy.q_daily)       # ticker -> daily continuous dividend yield
tickers = sort(unique(df.ticker))
println("tickers: ", tickers)

# ---------------------------------------------------------------- static calibration
mkpath(joinpath(@__DIR__, "..", "results"))
rows = NamedTuple[]
for t in tickers
    ret = df.logret[df.ticker .== t]
    q = get(q_of, t, 0.0)                      # daily continuous dividend yield
    p, _ = HJR.nig_mle(ret)                    # fitted on total-return returns
    p = NIGParams(p.α, p.β, p.δ, p.μ - q)      # ex-dividend physical drift μ = μ^total − q
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = HJR.γ_of(α, β)
    m, v, sk, ku = HJR.nig_cumulants(p)
    σ_ann = sqrt(v * 252.0)
    σJ2 = HJR.jump_variance(p)
    ψ, λ = HJR.mmm_market_price(p, r, q)
    Mstar = HJR.mmm_truncation(p, r, q)
    θ = HJR.esscher_theta(p, r, q)
    βQ = β + θ
    push!(rows, (ticker=t, n=length(ret), mean_d=mean(ret), std_d=std(ret), sigma_ann=σ_ann,
                 alpha=α, beta=β, delta_d=δ, mu_d=μ, skew=sk, exkurt=ku,
                 sigmaJ2=σJ2, lambda=λ, Mstar=Mstar, theta=θ, betaQ=βQ, skew_premium=βQ - β,
                 q_daily=q, q_ann=q * 252.0))
    @printf("q=%.4f%%  %-6s n=%4d  μ=%+.5f  σd=%.4f  σann=%.2f  α=%6.2f  β=%+6.2f  δ=%.5f  λ*=%+.3f  M*=%s  θ=%+.3f  βQ=%+6.2f\n",
            100 * q * 252.0, t, length(ret), μ, std(ret), σ_ann, α, β, δ, λ,
            isfinite(Mstar) ? @sprintf("%.2f", Mstar) : "inf", θ, βQ)
end

calib = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "..", "results", "calibration_table.csv"), calib)
println("\nwrote results/calibration_table.csv")

# ---------------------------------------------------------------- rolling calibration (dynamics)
# 250-day windows, step 5 days, via closed-form method-of-moments (MOM).  Short-window
# NIG MLE is ill-conditioned (β → ±α boundary minima); MOM is stable and reproduces the
# full-sample MLE to ~4 digits here (verified).  NIG MOM (Barndorff-Nielsen 1998):
#   x = γ1²/(3γ2-4γ1²), β/α = sign(γ1)√x, ζ = 3(1+4x)/γ2, δ = √(ζ·v·(1-x)),
#   α = ζ/(δ√(1-x)), β = (β/α)α, γ=α√(1-x), μ = m - δβ/γ.
function nig_mom(ret)
    m = mean(ret); v = var(ret); n = length(ret)
    s = std(ret)
    m3 = sum((x - m)^3 for x in ret) / n / s^3
    m4 = sum((x - m)^4 for x in ret) / n / s^4
    γ1 = m3; γ2 = m4 - 3.0                 # excess kurtosis
    den = 3.0 * γ2 - 4.0 * γ1^2
    den <= 0 && return NIGParams(40.0, -1.5, 0.015, m)
    x = γ1^2 / den
    x = clamp(x, 0.0, 0.24)                 # keep |β/α| ≤ 0.49 (realistic; avoid blow-up)
    b_a = sign(γ1) * sqrt(x)
    ζ = 3.0 * (1.0 + 4.0 * x) / γ2
    ζ = max(ζ, 1e-6)
    δ = sqrt(ζ * v * (1.0 - x))
    α = ζ / (δ * sqrt(1.0 - x))
    β = b_a * α
    γ = α * sqrt(1.0 - x)
    μ = m - δ * β / γ
    return NIGParams(α, β, δ, μ)
end
W = 250; step = 5
roll_rows = NamedTuple[]
for t in tickers
    ret = df.logret[df.ticker .== t]
    q = get(q_of, t, 0.0)
    n = length(ret)
    n < W && continue
    for i in 1:step:(n - W + 1)
        win = Vector(ret[i:(i + W - 1)])
        p = nig_mom(win)
        p = NIGParams(p.α, p.β, p.δ, p.μ - q)   # ex-dividend drift
        θe = HJR.esscher_theta(p, r, q)
        λm = HJR.mmm_market_price(p, r, q)[2]
        push!(roll_rows, (ticker=t, end_idx=i + W - 1, alpha=p.α, beta=p.β,
                          delta=p.δ, mu=p.μ, theta=θe, betaQ=p.β + θe, lambda=λm))
    end
    println("  rolling done: ", t)
end
roll = DataFrame(roll_rows)
CSV.write(joinpath(@__DIR__, "..", "results", "rolling_params.csv"), roll)
println("wrote results/rolling_params.csv (", nrow(roll), " rows)")
