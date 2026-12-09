# Empirical out-of-sample hedging horse-race (calibrated simulation).
#
# For each ticker (calibrated NIG P-measure) and each moneyness, hedge a short-dated
# American put over its life under five models and compare hedging-error statistics,
# turnover, and a jump-day subsample.  The true ("market") pricing measure is the
# Esscher Q implied by the calibrated P; models price and hedge with their own measure.
#
# Models:
#   M1  BS tangent delta
#   M2  NIG pure-Q tangent delta
#   M3  NIG pure-Q LRM (ν^Q used as if it were the physical jump measure)
#   M4  NIG P-Q joint LRM, Esscher measure  (ν^P jump weighting)
#   M5  NIG P-Q joint LRM, truncated MMM     (ν^P jump weighting)
#
# Output: results/backtest_metrics.csv (per ticker × moneyness × model)
#         results/dm_tests.csv            (Diebold-Mariano pairwise)

using HedgingJumpRisk
using CSV, DataFrames, Statistics, Printf, Random

const HJR = HedgingJumpRisk

r_ann = 0.04; r = r_ann / 252.0
N = 256
levels = [8, 16, 32]                       # 3-level Richardson (short-dated, cheap)
DOMAIN = 6.0                                # fixed COS half-width (in log-moneyness)

calib = CSV.read(joinpath(@__DIR__, "..", "results", "calibration_table.csv"), DataFrame)

MODEL_NAMES = ["BS tangent", "NIG tangent (Q)", "NIG LRM (Q)", "NIG LRM (P-Q Esscher)",
               "NIG LRM (P-Q MMM)"]

function build_models(pP, q)
    qtrue = HJR.esscher_q_params(pP, r, q)
    σd = sqrt(HJR.nig_var(pP))             # daily vol for the BS model (daily grid)
    return HedgeModel[
        BSModel(σd),
        NIGPureQModel(qtrue),
        NIGLRMQModel(qtrue),
        NIGPQModel(pP, HJR.EsscherMeasure(), r, q),
        NIGPQModel(pP, HJR.MMMMeasure(), r, q),
    ], qtrue
end

"""Hedge one short-dated American put; returns per-model (rmse, mae, var99, es99, turnover,
n_jump, jump_rmse)."""
function run_one(pP, S0, K, τ0, npath, seed, q)
    models, qtrue = build_models(pP, q)
    ψtrue(u) = HJR.nig_ce(u, qtrue)
    σd = sqrt(HJR.nig_var(pP))
    jump_thresh = 3.0 * σd
    nmod = length(models)
    cp = false                               # put
    grid = HJR.COSGrid(N, -DOMAIN, DOMAIN, 1.0, cp)
    cache = HJR.COSCache(N)

    he_all = [Float64[] for _ in 1:nmod]
    jump_he = [Float64[] for _ in 1:nmod]
    turn_sum = zeros(nmod)
    n_rebal = 0
    prev_ξ = fill(NaN, nmod)

    rng = MersenneTwister(seed)
    inc = zeros(Int(τ0))
    ndays = Int(τ0)
    for ip in 1:npath
        logS = zeros(ndays + 1)
        logS[1] = log(S0)
        HJR.nig_rand!(rng, inc, pP)
        @inbounds for t in 1:ndays
            logS[t+1] = logS[t] + inc[t]
        end
        for t in 1:(ndays - 1)
            S_t = exp(logS[t]); S_tp1 = exp(logS[t+1])
            τ = τ0 - (t - 1); τ_next = τ0 - t
            τ > 1.0 || break
            # true market values under Esscher Q
            Vt = HJR.option_value(ψtrue, r, q, τ, K, S_t, cp, grid, cache, levels)
            Vtp1 = HJR.option_value(ψtrue, r, q, τ_next, K, S_tp1, cp, grid, cache, levels)
            is_jump = abs(log(S_tp1 / S_t)) > jump_thresh
            for m in 1:nmod
                ξ, _ = hedge_ratio(models[m], S_t, τ, K, cp, r, q, grid, cache, levels)
                he = (Vtp1 - Vt) - ξ * (S_tp1 - S_t) - r * (1.0 / 252.0) * (Vt - ξ * S_t)
                push!(he_all[m], he)
                is_jump && push!(jump_he[m], he)
                if isfinite(prev_ξ[m])
                    turn_sum[m] += abs(ξ - prev_ξ[m])
                end
                prev_ξ[m] = ξ
            end
            n_rebal += 1
        end
    end

    out = NamedTuple[]
    for m in 1:nmod
        he = he_all[m]
        rmse = sqrt(mean(he .^ 2))
        mae = mean(abs.(he))
        s = sort(he); n = length(he)
        var99 = s[ceil(Int, 0.99 * n)]
        es99 = mean(s[ceil(Int, 0.99 * n):end])
        jr = isempty(jump_he[m]) ? NaN : sqrt(mean(jump_he[m] .^ 2))
        push!(out, (model=MODEL_NAMES[m], rmse=rmse, mae=mae, var99=var99, es99=es99,
                    turnover=turn_sum[m] / n_rebal, n_jump=length(jump_he[m]), jump_rmse=jr))
    end
    return DataFrame(out), he_all
end

# ---------------------------------------------------------------- driver
mkpath(joinpath(@__DIR__, "..", "results"))
moneys = [("ATM", 1.00), ("OTM", 0.90)]
npath = parse(Int, get(ENV, "NPATH", "100"))
τ0 = 21.0
seed = 42

metrics = NamedTuple[]
dm_rows = NamedTuple[]
for row in eachrow(calib)
    t = row.ticker
    q = row.q_daily                         # per-ticker continuous dividend yield
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d)   # mu_d is ex-dividend
    S0 = 100.0
    for (lab, mny) in moneys
        K = S0 * mny
        res, he_all = run_one(pP, S0, K, τ0, npath, seed, q)
        for r in eachrow(res)
            push!(metrics, (ticker=t, moneyness=lab, model=r.model, rmse=r.rmse,
                            mae=r.mae, var99=r.var99, es99=r.es99, turnover=r.turnover,
                            n_jump=r.n_jump, jump_rmse=r.jump_rmse))
        end
        # DM tests: M4 vs M2 (headline), M4 vs M1 (BS), M5 vs M2
        for (a, b, lab_a, lab_b) in [(4, 2, "M4-Esscher", "M2-NIGtan"),
                                     (5, 2, "M5-MMM", "M2-NIGtan"),
                                     (4, 1, "M4-Esscher", "M1-BS"),
                                     (4, 3, "M4-Esscher", "M3-LRMQ")]
            tstat, pval = HJR.dm_test(he_all[a], he_all[b])
            push!(dm_rows, (ticker=t, moneyness=lab, pair="$lab_a vs $lab_b",
                            tstat=tstat, pval=pval))
        end
    end
    println("backtest done: ", t)
end

CSV.write(joinpath(@__DIR__, "..", "results", "backtest_metrics.csv"), DataFrame(metrics))
CSV.write(joinpath(@__DIR__, "..", "results", "dm_tests.csv"), DataFrame(dm_rows))
println("wrote results/backtest_metrics.csv + dm_tests.csv")
