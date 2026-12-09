# Mirror validate_core.jl COS-vs-LSM block, but sweep q to isolate the
# discount-factor effect. p/r/T identical to validate_core (known to pass at q=0).
using HedgingJumpRisk
using Printf

const HJR = HedgingJumpRisk

p = NIGParams(12.0, -4.5, 0.25, 0.20)   # same as validate_core.jl
r = 0.02
S0 = 100.0; K = 100.0; T = 0.5
is_call = false

for q in [0.0, 0.02, 0.05, 0.10]
    qp = HJR.esscher_q_params(p, r, q)
    psiQ(uu) = HJR.nig_ce(uu, qp)
    k2, k4 = HJR.nig_cumulants(qp)
    D = HJR.domain_halfwidth(T*k2, T*k4, 10.0)
    N = 256
    grid = HJR.COSGrid(N, -D, D, K, is_call)
    cache = HJR.COSCache(N)
    levels = [8, 16, 32, 64]
    pc, _ = HJR.american_price(psiQ, r, q, T, K, S0, is_call, grid, cache, levels)
    pl = HJR.lsm_american(p=qp, r=r, q=q, T=T, K=K, S0=S0, is_call=is_call,
                          npath=200_000, nstep=100, seed=7)
    @printf("q=%.2f  COS=%.5f  LSM=%.5f  diff=%.5f (%.3f%%)\n",
            q, pc, pl, pc-pl, 100*(pc-pl)/pl)
end
