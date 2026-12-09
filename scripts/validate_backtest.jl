# Backtest validation: LRM (Model 4) should beat tangent delta (Model 2) under jumps.
using HedgingJumpRisk
using Random, Statistics, Printf

const HJR = HedgingJumpRisk

pP = NIGParams(25.0, -3.0, 0.01, 0.002)     # daily P-measure (positive skew risk premium)
r = 0.0001; q = 0.0
S0 = 100.0; K = 100.0; cp = false; τ0 = 126.0
qtrue = HJR.esscher_q_params(pP, r, q)
ψtrue(u) = HJR.nig_ce(u, qtrue)

σ_ann = sqrt(HJR.nig_var(pP) * 252)
σ_daily = σ_ann / sqrt(252.0)          # backtest grid is in DAYS; BS needs per-day vol
println("annualized vol = ", round(σ_ann, digits=4))

models = HedgeModel[
    BSModel(σ_daily),
    NIGPureQModel(qtrue),
    NIGLRMQModel(qtrue),
    NIGPQModel(pP, HJR.EsscherMeasure(), r, q),
]

metrics, he_all = HJR.run_backtest(models, pP, ψtrue, S0, K, cp, τ0, r, q;
                                   ndays=126, npath=200, seed=7, rebal=1, domain_sigma=0.02)

names = ["BS tangent", "NIG tangent", "NIG LRM (Q)", "NIG LRM (P-Q)"]
println("\nModel                RMSE      MAE      ES95")
for (i, nm) in enumerate(names)
    m = metrics[i]
    println(rpad(nm, 20), round(m.rmse, digits=4), "   ", round(m.mae, digits=4), "   ", round(m.es95, digits=4))
end

# DM test: Model 4 vs Model 2
tstat, pval = HJR.dm_test(he_all[4], he_all[2])
println("\nDM test M4 vs M2: t = ", round(tstat, digits=3), ", p = ", round(pval, digits=4))
println("RMSE reduction M4 vs M2: ", round(100*(1 - metrics[4].rmse/metrics[2].rmse), digits=1), "%")
println("RMSE reduction M4 vs M1 (BS): ", round(100*(1 - metrics[4].rmse/metrics[1].rmse), digits=1), "%")
