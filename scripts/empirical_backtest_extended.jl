# Extended empirical hedging horse-race — adds the dimensions required by the
# revision checklist:
#   (a) daily rebalancing with VaR95/ES95 + transaction-cost sensitivity  -> backtest_metrics.csv
#   (b) weekly rebalancing (rebal = 5)                                    -> backtest_weekly.csv
#   (c) crash subsample (March-2020 stressed calibration)                 -> backtest_crash.csv
#   (d) de-Americanization (American vs European COS price)               -> american_vs_european.csv
#   (e) Diebold-Mariano on squared errors (npath = 300)                   -> dm_tests.csv
#
# Models (unchanged from empirical_backtest.jl):
#   M1  BS tangent delta
#   M2  NIG pure-Q tangent delta
#   M3  NIG pure-Q LRM (ν^Q used as if physical)
#   M4  NIG P-Q joint LRM, Esscher
#   M5  NIG P-Q joint LRM, truncated MMM

using HedgingJumpRisk
using CSV, DataFrames, Statistics, Printf, Random, Dates

const HJR = HedgingJumpRisk

r_ann = 0.04; r = r_ann / 252.0
N = 256
levels = [8, 16, 32]
DOMAIN = 6.0
S0 = 100.0
τ0 = 21.0

MODEL_NAMES = ["BS tangent", "NIG tangent (Q)", "NIG LRM (Q)", "NIG LRM (P-Q Esscher)",
               "NIG LRM (P-Q MMM)"]

function build_models(pP, q)
    qtrue = HJR.esscher_q_params(pP, r, q)
    σd = sqrt(HJR.nig_var(pP))
    return HJR.HedgeModel[
        HJR.BSModel(σd),
        HJR.NIGPureQModel(qtrue),
        HJR.NIGLRMQModel(qtrue),
        HJR.NIGPQModel(pP, HJR.EsscherMeasure(), r, q),
        HJR.NIGPQModel(pP, HJR.MMMMeasure(), r, q),
    ], qtrue
end

"Run one hedge; returns (metrics_df, he_all, turnover_per_model, n_rebal)."
function run_one(pP, K, npath, seed, q; rebal::Int = 1)
    models, qtrue = build_models(pP, q)
    ψtrue(u) = HJR.nig_ce(u, qtrue)
    σd = sqrt(HJR.nig_var(pP))
    jump_thresh = 3.0 * σd
    nmod = length(models)
    grid = HJR.COSGrid(N, -DOMAIN, DOMAIN, 1.0, false)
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
        for t in 1:rebal:(ndays - rebal)
            S_t = exp(logS[t]); S_tp1 = exp(logS[t + rebal])
            τ = τ0 - (t - 1); τ_next = τ0 - (t + rebal - 1)
            τ > 1.0 || break
            τ_next > 0.0 || break
            Vt = HJR.option_value(ψtrue, r, q, τ, K, S_t, false, grid, cache, levels)
            Vtp1 = HJR.option_value(ψtrue, r, q, τ_next, K, S_tp1, false, grid, cache, levels)
            is_jump = abs(log(S_tp1 / S_t)) > jump_thresh
            for m in 1:nmod
                ξ, _ = HJR.hedge_ratio(models[m], S_t, τ, K, false, r, q, grid, cache, levels)
                he = (Vtp1 - Vt) - ξ * (S_tp1 - S_t) - r * (rebal / 252.0) * (Vt - ξ * S_t)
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
        var95 = s[ceil(Int, 0.95 * n)]
        var99 = s[ceil(Int, 0.99 * n)]
        es95 = mean(s[ceil(Int, 0.95 * n):end])
        es99 = mean(s[ceil(Int, 0.99 * n):end])
        jr = isempty(jump_he[m]) ? NaN : sqrt(mean(jump_he[m] .^ 2))
        push!(out, (model=MODEL_NAMES[m], rmse=rmse, mae=mae, var95=var95, var99=var99,
                    es95=es95, es99=es99, turnover=turn_sum[m] / n_rebal,
                    n_jump=length(jump_he[m]), jump_rmse=jr))
    end
    return DataFrame(out), he_all
end

"Transaction-cost-adjusted metrics: cost = κ·S·|Δξ| per rebalance (κ = half-spread fraction)."
function cost_adjusted_metrics(he, turn, κ)
    # deterministic shift: net HE ≈ HE - κ·S0·turnover  (cost reduces P&L of short hedge)
    he_net = he .- κ .* S0 .* turn
    s = sort(he_net); n = length(he_net)
    return (rmse=sqrt(mean(he_net .^ 2)), mae=mean(abs.(he_net)),
            var95=s[ceil(Int, 0.95 * n)], var99=s[ceil(Int, 0.99 * n)],
            es95=mean(s[ceil(Int, 0.95 * n):end]), es99=mean(s[ceil(Int, 0.99 * n):end]))
end

# ---------------------------------------------------------------- driver
mkpath(joinpath(@__DIR__, "..", "results"))
calib = CSV.read(joinpath(@__DIR__, "..", "results", "calibration_table.csv"), DataFrame)
q_of = Dict(calib.ticker .=> calib.q_daily)
moneys = [("ATM", 1.00), ("OTM", 0.90)]
NPATH_MAIN = parse(Int, get(ENV, "NPATH", "300"))
NPATH_SUB = parse(Int, get(ENV, "NPATH_SUB", "100"))
seed = 42

# (a) daily, npath = NPATH_MAIN, + DM + transaction-cost sensitivity
metrics = NamedTuple[]
dm_rows = NamedTuple[]
cost_rows = NamedTuple[]
for row in eachrow(calib)
    t = row.ticker
    q = row.q_daily
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d)   # mu_d is ex-dividend
    for (lab, mny) in moneys
        K = S0 * mny
        res, he_all = run_one(pP, K, NPATH_MAIN, seed, q)
        for r in eachrow(res)
            push!(metrics, (ticker=t, moneyness=lab, model=r.model, rmse=r.rmse,
                            mae=r.mae, var95=r.var95, var99=r.var99, es95=r.es95, es99=r.es99,
                            turnover=r.turnover, n_jump=r.n_jump, jump_rmse=r.jump_rmse))
        end
        # transaction costs: κ in {0.05%, 0.10%, 0.20%}
        for κ in [0.0005, 0.001, 0.002]
            for (m, name) in enumerate(MODEL_NAMES)
                cm = cost_adjusted_metrics(he_all[m], res.turnover[m], κ)
                push!(cost_rows, (ticker=t, moneyness=lab, kappa=κ, model=name,
                                  rmse=cm.rmse, mae=cm.mae, es99=cm.es99))
            end
        end
        for (a, b, lab_a, lab_b) in [(4, 2, "M4-Esscher", "M2-NIGtan"),
                                     (5, 2, "M5-MMM", "M2-NIGtan"),
                                     (4, 1, "M4-Esscher", "M1-BS"),
                                     (4, 3, "M4-Esscher", "M3-LRMQ")]
            tstat, pval = HJR.dm_test(he_all[a], he_all[b])
            push!(dm_rows, (ticker=t, moneyness=lab, pair="$lab_a vs $lab_b",
                            tstat=tstat, pval=pval))
        end
    end
    println("daily done: ", t)
end
CSV.write(joinpath(@__DIR__, "..", "results", "backtest_metrics.csv"), DataFrame(metrics))
CSV.write(joinpath(@__DIR__, "..", "results", "dm_tests.csv"), DataFrame(dm_rows))
CSV.write(joinpath(@__DIR__, "..", "results", "backtest_costs.csv"), DataFrame(cost_rows))
println("wrote backtest_metrics.csv (npath=", NPATH_MAIN, ") + dm_tests.csv + backtest_costs.csv")

# (b) weekly rebalancing
wk_rows = NamedTuple[]
for row in eachrow(calib)
    t = row.ticker
    q = row.q_daily
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d)
    for (lab, mny) in moneys
        K = S0 * mny
        res, _ = run_one(pP, K, NPATH_SUB, seed, q; rebal = 5)
        for r in eachrow(res)
            push!(wk_rows, (ticker=t, moneyness=lab, model=r.model, rmse=r.rmse,
                            mae=r.mae, var95=r.var95, var99=r.var99, es95=r.es95, es99=r.es99,
                            turnover=r.turnover, n_jump=r.n_jump, jump_rmse=r.jump_rmse))
        end
    end
    println("weekly done: ", t)
end
CSV.write(joinpath(@__DIR__, "..", "results", "backtest_weekly.csv"), DataFrame(wk_rows))
println("wrote backtest_weekly.csv")

# (c) crash subsample: re-calibrate NIG on the COVID window (2020-02-20 .. 2020-04-30) via MOM
function nig_mom(ret)
    m = mean(ret); v = var(ret); s = std(ret); n = length(ret)
    m3 = sum((x - m)^3 for x in ret) / n / s^3
    m4 = sum((x - m)^4 for x in ret) / n / s^4
    γ1 = m3; γ2 = m4 - 3.0
    den = 3.0 * γ2 - 4.0 * γ1^2
    den <= 0 && return NIGParams(40.0, -1.5, 0.015, m)
    x = clamp(γ1^2 / den, 0.0, 0.24)
    b_a = sign(γ1) * sqrt(x)
    ζ = max(3.0 * (1.0 + 4.0 * x) / γ2, 1e-6)
    δ = sqrt(ζ * v * (1.0 - x))
    α = ζ / (δ * sqrt(1.0 - x))
    β = b_a * α
    γ = α * sqrt(1.0 - x)
    μ = m - δ * β / γ
    return NIGParams(α, β, δ, μ)
end
ret_df = CSV.read(joinpath(@__DIR__, "..", "data", "logreturns.csv"), DataFrame)
crash_rows = NamedTuple[]
crash_calib = NamedTuple[]
for t in unique(ret_df.ticker)
    sub = ret_df[(ret_df.ticker .== t) .&& (ret_df.date .>= Date(2020, 2, 20)) .&& (ret_df.date .<= Date(2020, 4, 30)), :]
    length(sub.logret) < 20 && continue
    q = get(q_of, t, 0.0)
    pP = nig_mom(Vector(sub.logret))
    pP = NIGParams(pP.α, pP.β, pP.δ, pP.μ - q)   # ex-dividend drift
    push!(crash_calib, (ticker=t, n=length(sub.logret), alpha=pP.α, beta=pP.β,
                        delta_d=pP.δ, mu_d=pP.μ,
                        sigma_ann=sqrt(HJR.nig_var(pP) * 252)))
    for (lab, mny) in moneys
        K = S0 * mny
        res, _ = run_one(pP, K, NPATH_SUB, seed, q)
        for r in eachrow(res)
            push!(crash_rows, (ticker=t, moneyness=lab, model=r.model, rmse=r.rmse,
                               mae=r.mae, var95=r.var95, var99=r.var99, es99=r.es99,
                               turnover=r.turnover, n_jump=r.n_jump, jump_rmse=r.jump_rmse))
        end
    end
    println("crash done: ", t)
end
CSV.write(joinpath(@__DIR__, "..", "results", "backtest_crash.csv"), DataFrame(crash_rows))
CSV.write(joinpath(@__DIR__, "..", "results", "crash_calibration.csv"), DataFrame(crash_calib))
println("wrote backtest_crash.csv + crash_calibration.csv")

# (d) de-Americanization: American (Bermudan) vs European COS price across moneyness
function european_price(psi, r, q, T, K, S, grid, cache)
    y = log(S / K)
    uk = grid.uk
    psi_uk = cache.psi_uk
    @inbounds for k in 1:grid.N
        psi_uk[k] = psi(uk[k])
    end
    V = cache.V
    HJR.terminal_coeffs!(V, grid, false)
    s = 0.5 * V[1] * exp(-r * T)
    @inbounds for k in 2:grid.N
        φ = exp(T * psi_uk[k])
        s += V[k] * real(φ * cis(uk[k] * (y - grid.a))) * exp(-r * T)
    end
    return K * s
end
dea_rows = NamedTuple[]
for t in ["NVDA", "JPM", "AAPL"]
    row = calib[calib.ticker .== t, :][1, :]
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d)
    q = row.q_daily
    qtrue = HJR.esscher_q_params(pP, r, q)
    ψ(u) = HJR.nig_ce(u, qtrue)
    grid = HJR.COSGrid(N, -DOMAIN, DOMAIN, 1.0, false)
    cache = HJR.COSCache(N)
    for mny in [1.10, 1.00, 0.90, 0.80]
        K = S0 * mny
        # American: unit-strike COS value v(log S/K), scaled by K (homogeneity).
        am_unit, _ = HJR.american_price(ψ, r, q, τ0, K, S0, false, grid, cache, levels)
        am = K * am_unit
        eu = european_price(ψ, r, q, τ0, K, S0, grid, cache)
        push!(dea_rows, (ticker=t, moneyness=mny, american=am, european=eu, eep=am - eu))
    end
    println("deamericanization done: ", t)
end
CSV.write(joinpath(@__DIR__, "..", "results", "american_vs_european.csv"), DataFrame(dea_rows))
println("wrote american_vs_european.csv")
println("ALL EXTENDED BACKTESTS DONE")
