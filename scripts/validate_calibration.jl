# Calibration pipeline validation: parameter recovery + timing on synthetic data.
using HedgingJumpRisk
using Random
using Statistics
using Printf
using LinearAlgebra

const HJR = HedgingJumpRisk

function check(name, ok)
    println(rpad(name, 52), ok ? "PASS" : "FAIL")
    ok
end

rng = MersenneTwister(42)

# ---------------- synthetic data (daily units) ----------------
p_true = NIGParams(25.0, -3.0, 0.01, 0.002)   # daily P-measure
r = 0.0001; q = 0.0
S0 = 100.0

# 1) daily returns from P
nret = 2500
ret = zeros(nret)
HJR.nig_rand!(rng, ret, p_true)

# 2) MLE recovery of P
p_mle, θ_mle = HJR.nig_mle(ret)
println("  P_true  = (α=", p_true.α, ", β=", p_true.β, ", δ=", p_true.δ, ", μ=", p_true.μ, ")")
println("  P_mle   = (α=", round(p_mle.α, digits=2), ", β=", round(p_mle.β, digits=2),
        ", δ=", round(p_mle.δ, digits=4), ", μ=", round(p_mle.μ, digits=5), ")")

# 3) synthetic option panel under Esscher Q (from P_true), with bid-ask noise
Ts = [30.0, 60.0, 126.0, 252.0]
Ks = collect(85.0:5.0:115.0)
quotes = HJR.OptionQuote[]
for T in Ts, K in Ks, cp in [false, true]
    qp = HJR.esscher_q_params(p_true, r, q)
    ψQ(u) = HJR.nig_ce(u, qp)
    κ2, κ4 = HJR.nig_cumulants(qp)
    D = HJR.domain_halfwidth(T*κ2, T*κ4, 10.0)
    grid = HJR.COSGrid(256, -D, D, 1.0, cp)
    cache = HJR.COSCache(256)
    price, _ = HJR.american_price(ψQ, r, q, T, 1.0, S0, cp, grid, cache, [8,16,32,64])
    price_K = K * HJR.eval_cos(HJR.american_price(ψQ, r, q, T, 1.0, S0, cp, grid, cache, [8,16,32,64])[2], grid, log(S0/K))
    # add relative noise to simulate bid-ask
    noise = 1.0 + 0.01 * (rand(rng) - 0.5)
    mid = price_K * noise
    vega = HJR.bs_vega(S0, K, T/252, r*252, q, 0.30)   # annualized vol 0.30 for weights
    push!(quotes, HJR.OptionQuote(T, K, cp, mid, vega))
end
println("  option panel: ", length(quotes), " quotes")

# 4) Q-only calibration (Model 2/3)
dsig = std(ret)   # realized daily vol, fixed domain reference
t0 = time()
p_qonly, _, rmse_q = HJR.calibrate_q_only(quotes, r, q; S0=S0, domain_sigma=dsig)
t_qonly = time() - t0
qp_true = HJR.esscher_q_params(p_true, r, q)
println("  Q_true  = (α=", round(qp_true.α, digits=2), ", β=", round(qp_true.β, digits=2),
        ", δ=", round(qp_true.δ, digits=4), ")")
println("  Q_fit   = (α=", round(p_qonly.α, digits=2), ", β=", round(p_qonly.β, digits=2),
        ", δ=", round(p_qonly.δ, digits=4), ")   rmse=", round(rmse_q, digits=4),
        "   time=", round(t_qonly, digits=1), "s")

# 5) joint calibration (Esscher)
t0 = time()
p_joint, _, nll_j, rmse_j = HJR.calibrate_joint(ret, quotes, r, q, 5.0, HJR.EsscherMeasure(); S0=S0, domain_sigma=dsig)
t_joint = time() - t0
println("  P_joint = (α=", round(p_joint.α, digits=2), ", β=", round(p_joint.β, digits=2),
        ", δ=", round(p_joint.δ, digits=4), ", μ=", round(p_joint.μ, digits=5),
        ")   rmse=", round(rmse_j, digits=4), "   time=", round(t_joint, digits=1), "s")

# 6) timing of a single cross-section pricing
t0 = time()
HJR.price_cross_section(p_true, quotes, r, q, HJR.EsscherMeasure(); S0=S0)
t_price = time() - t0
println("  price_cross_section (", length(quotes), " quotes) = ", round(t_price*1000, digits=2), " ms")

println("\nparameter recovery checks:")
check("MLE recovers β", abs(p_mle.β - p_true.β) < 0.5)
check("MLE recovers δ", abs(p_mle.δ - p_true.δ) < 0.002)
check("Q-only fits options (rmse<0.01)", rmse_q < 0.01)
check("joint fits options (rmse<0.01)", rmse_j < 0.01)
check("joint recovers P β", abs(p_joint.β - p_true.β) < 0.6)
check("joint recovers P δ", abs(p_joint.δ - p_true.δ) < 0.003)

# 7) joint calibration under the truncated MMM (the headline model)
t0 = time()
p_mmm, _, nll_mmm, rmse_mmm = HJR.calibrate_joint(ret, quotes, r, q, 5.0, HJR.MMMMeasure(); S0=S0, domain_sigma=dsig)
t_mmm = time() - t0
println("  P_mmm   = (α=", round(p_mmm.α, digits=2), ", β=", round(p_mmm.β, digits=2),
        ", δ=", round(p_mmm.δ, digits=4), ", μ=", round(p_mmm.μ, digits=5),
        ")   rmse=", round(rmse_mmm, digits=4), "   time=", round(t_mmm, digits=1), "s")
check("MMM joint fits options", rmse_mmm < 0.05)
check("MMM joint recovers P β", abs(p_mmm.β - p_true.β) < 0.8)
