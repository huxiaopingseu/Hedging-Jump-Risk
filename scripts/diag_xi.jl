# Diagnostic: compare hedge ratios across models at several states.
using HedgingJumpRisk
using Printf

pP = NIGParams(25.0, -3.0, 0.01, 0.002)
r = 0.0001; q = 0.0
qtrue = esscher_q_params(pP, r, q)
σ_ann = sqrt(nig_var(pP) * 252)
σ_daily = σ_ann / sqrt(252.0)
println("β^P=", pP.β, "  β^Q=", qtrue.β, "  θ=", qtrue.β - pP.β)

models = HedgeModel[
    BSModel(σ_daily), NIGPureQModel(qtrue), NIGLRMQModel(qtrue), NIGPQModel(pP, EsscherMeasure(), r, q)
]
names = ["BS", "NIG-tan", "NIG-LRM-Q", "NIG-LRM-PQ"]

cp = false; K = 100.0; τ = 126.0
grid = COSGrid(256, -6.0, 6.0, 1.0, cp); cache = COSCache(256)
for S in [90.0, 95.0, 100.0, 105.0, 110.0]
    print("S=", rpad(S, 6))
    for (i, m) in enumerate(models)
        ξ, V = hedge_ratio(m, S, τ, K, cp, r, q, grid, cache, [8,16,32,64])
        print(rpad(names[i], 12), round(ξ, digits=4), "  ")
    end
    println()
end
