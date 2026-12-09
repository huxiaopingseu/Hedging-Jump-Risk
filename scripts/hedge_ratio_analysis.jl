# Deterministic one-step analysis: tangent delta vs LRM secant hedge.
#
# For each moneyness S/K, compute (i) the tangent delta, (ii) the closed-form LRM
# ratio under ν^P and ν^Q, and (iii) the one-step conditional quadratic risk
#   R(ξ) = E^P[ (V(S e^Z) - V(S) - ξ S (e^Z - 1))^2 ]
# evaluated by Monte Carlo over the jump measure (1e6 samples, no backward induction
# needed: V(S e^z) is the cosine series evaluated at y+z).  This isolates the exact
# jump-averaged advantage of the secant over the tangent, free of rebalancing noise.
#
# Output: results/one_step_risk.csv

using HedgingJumpRisk
using CSV, DataFrames, Statistics, Printf, Random

const HJR = HedgingJumpRisk
r = 0.04 / 252.0
N = 256
DOMAIN = 6.0
T = 21.0                       # 21-day (short-dated) ATM-adjacent put

calib = CSV.read(joinpath(@__DIR__, "..", "results", "calibration_table.csv"), DataFrame)

function one_step(pP, S0, K, T, nsim, q)
    cp = false
    qtrue = HJR.esscher_q_params(pP, r, q)
    ψtrue(u) = HJR.nig_ce(u, qtrue)
    grid = HJR.COSGrid(N, -DOMAIN, DOMAIN, 1.0, cp)
    cache = HJR.COSCache(N)
    levels = [8, 16, 32]
    _, V = HJR.american_price(ψtrue, r, q, T, 1.0, S0, cp, grid, cache, levels)
    y0 = log(S0 / K)
    V0 = K * HJR.eval_cos(V, grid, y0)
    δ = HJR.tangent_delta(V, grid, y0, S0, K)
    ξP = HJR.lrm_ratio(V, grid, pP, y0, S0, K)
    ξQ = HJR.lrm_ratio(V, grid, qtrue, y0, S0, K)

    # Monte Carlo one-step projection under ν^P
    rng = MersenneTwister(1234)
    z = zeros(nsim)
    HJR.nig_rand!(rng, z, pP)
    dV = zeros(nsim); dS = zeros(nsim)
    @inbounds for i in 1:nsim
        Vz = K * HJR.eval_cos(V, grid, y0 + z[i])
        dV[i] = Vz - V0
        dS[i] = S0 * (exp(z[i]) - 1.0)
    end
    EdV2 = mean(dV .^ 2)
    EdS2 = mean(dS .^ 2)
    EdVdS = mean(dV .* dS)
    # projection coefficient = EdVdS/EdS2 should match ξP
    ξMC = EdVdS / EdS2
    R(ξ) = EdV2 - 2ξ * EdVdS + ξ^2 * EdS2
    Rd = R(δ); Rp = R(ξP)
    return (y0=y0, delta=δ, xiP=ξP, xiQ=ξQ, xiMC=ξMC,
            Rdelta=Rd, Rlrm=Rp, excess=(Rd - Rp) / Rp)
end

# representative tickers: fattest tails (NVDA, META) and a typical name (AAPL, JPM)
names = ["NVDA", "META", "AAPL", "JPM"]
moneys = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
nsim = 1_000_000
rows = NamedTuple[]
for t in names
    row = calib[calib.ticker .== t, :][1, :]
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d)
    q = row.q_daily
    S0 = 100.0
    for mny in moneys
        K = S0 * mny
        res = one_step(pP, S0, K, T, nsim, q)
        push!(rows, (ticker=t, moneyness=mny, delta=res.delta, xiP=res.xiP, xiQ=res.xiQ,
                     xiMC=res.xiMC, Rdelta=res.Rdelta, Rlrm=res.Rlrm, excess=res.excess))
    end
    println("one-step done: ", t, "   (excess at ATM = ", 
            round(100 * last(rows[rows .|> x -> x.ticker == t && x.moneyness == 1.00]).excess, digits=3), "%)")
end
CSV.write(joinpath(@__DIR__, "..", "results", "one_step_risk.csv"), DataFrame(rows))
println("wrote results/one_step_risk.csv")
