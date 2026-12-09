# Verify truncated-MMM characteristic exponent (convergence + martingale) and time a calibration.
using HedgingJumpRisk
using Random, Statistics, Printf

const HJR = HedgingJumpRisk

p = NIGParams(25.0, -3.0, 0.01, 0.002)
r = 0.0001; q = 0.0
tm256 = HJR.build_trunc_mmm(p, r, q; nquad=256)
tm1024 = HJR.build_trunc_mmm(p, r, q; nquad=1024)
ψ, λ = HJR.mmm_market_price(p, r, q)
Mstar = HJR.mmm_truncation(p, r, q)
println("λ* = ", round(λ, digits=4), "   M* = ", round(Mstar, digits=4))

# 1) martingale condition
println("κ^Q(1)-r+q = ", HJR.trunc_mmm_ce(tm256, -im, r, q) - (r-q))

# 2) tail-integral convergence (256 vs 1024 nodes)
us = [0.5, 2.0, 8.0, 20.0, 40.0, 80.0]
maxerr = maximum([abs(HJR.trunc_mmm_ce(tm256, u, r, q) - HJR.trunc_mmm_ce(tm1024, u, r, q)) for u in us])
println("trunc MMM CE 256 vs 1024 nodes max err = ", maxerr)

# 3) truncated vs untruncated MMM: a put price should be close (truncation removes far upside)
function eu_price(psi, T, K, S0, cp)
    grid = HJR.COSGrid(256, -8.0, 8.0, 1.0, cp); cache = HJR.COSCache(256)
    _, V = HJR.american_price(psi, r, q, T, 1.0, S0, cp, grid, cache, [8,16,32,64])
    return K * HJR.eval_cos(V, grid, log(S0/K))
end
ptrue = NIGParams(25,-3,0.01,0.002)
ψMMM(u) = HJR.mmm_ce_untrunc(u, ptrue, r, q)
ψtrunc(u) = HJR.trunc_mmm_ce(tm256, u, r, q)
p_mmm = eu_price(ψMMM, 126.0, 100.0, 100.0, false)
p_trunc = eu_price(ψtrunc, 126.0, 100.0, 100.0, false)
println("ATM put: untrunc MMM = ", round(p_mmm,digits=4), "  trunc MMM = ", round(p_trunc,digits=4),
        "  diff = ", round(p_mmm-p_trunc,digits=5))

# 4) timing
rng = MersenneTwister(42)
ret = zeros(2500); HJR.nig_rand!(rng, ret, ptrue)
Ts = [60.0, 126.0, 252.0]; Ks = collect(90.0:5.0:110.0)
quotes = HJR.OptionQuote[]
for T in Ts, K in Ks, cp in [false,true]
    qp = HJR.esscher_q_params(ptrue, r, q)
    ψQ(u) = HJR.nig_ce(u, qp)
    grid = HJR.COSGrid(256, -6.0, 6.0, 1.0, cp); cache = HJR.COSCache(256)
    _, V = HJR.american_price(ψQ, r, q, T, 1.0, 100.0, cp, grid, cache, [8,16,32,64])
    mid = K * HJR.eval_cos(V, grid, log(100.0/K))
    push!(quotes, HJR.OptionQuote(T, K, cp, mid, HJR.bs_vega(100.0,K,T/252,r*252,q,0.30)))
end
t0 = time()
HJR.price_cross_section(ptrue, quotes, r, q, HJR.MMMMeasure(); S0=100.0, domain_sigma=std(ret))
println("MMM cross-section (", length(quotes), " quotes) = ", round((time()-t0)*1000, digits=1), " ms")

t0 = time()
p_mmmfit, _, _, rmse_mmm = HJR.calibrate_joint(ret, quotes, r, q, 5.0, HJR.MMMMeasure(); S0=100.0, domain_sigma=std(ret))
println("MMM joint calib = ", round(time()-t0, digits=1), "s, rmse=", round(rmse_mmm, digits=4))
println("P_mmm = (α=", round(p_mmmfit.α,digits=2), ", β=", round(p_mmmfit.β,digits=2), ", δ=", round(p_mmmfit.δ,digits=4), ", μ=", round(p_mmmfit.μ,digits=5), ")")
