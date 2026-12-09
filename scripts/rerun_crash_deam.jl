# Fixed crash (250-day COVID-peak params) + de-Americanization (correct day units).

using HedgingJumpRisk
using CSV, DataFrames, Statistics, Printf, Random

const HJR = HedgingJumpRisk
r_ann = 0.04; r = r_ann / 252.0
dy = CSV.read(joinpath(@__DIR__, "..", "data", "dividend_yields.csv"), DataFrame)
q_of = Dict(dy.ticker .=> dy.q_daily)   # ticker -> daily continuous dividend yield
N = 256; levels = [8, 16, 32]; DOMAIN = 6.0
S0 = 100.0; τ0 = 21.0
MODEL_NAMES = ["BS tangent", "NIG tangent (Q)", "NIG LRM (Q)", "NIG LRM (P-Q Esscher)",
               "NIG LRM (P-Q MMM)"]

function build_models(pP, q)
    qtrue = HJR.esscher_q_params(pP, r, q)
    σd = sqrt(HJR.nig_var(pP))
    return HJR.HedgeModel[
        HJR.BSModel(σd), HJR.NIGPureQModel(qtrue), HJR.NIGLRMQModel(qtrue),
        HJR.NIGPQModel(pP, HJR.EsscherMeasure(), r, q),
        HJR.NIGPQModel(pP, HJR.MMMMeasure(), r, q)], qtrue
end

function run_one(pP, K, npath, seed, q)
    models, qtrue = build_models(pP, q)
    ψtrue(u) = HJR.nig_ce(u, qtrue)
    σd = sqrt(HJR.nig_var(pP)); jump_thresh = 3.0 * σd
    nmod = length(models)
    grid = HJR.COSGrid(N, -DOMAIN, DOMAIN, 1.0, false)
    cache = HJR.COSCache(N)
    he_all = [Float64[] for _ in 1:nmod]; jump_he = [Float64[] for _ in 1:nmod]
    turn_sum = zeros(nmod); n_rebal = 0; prev_ξ = fill(NaN, nmod)
    rng = MersenneTwister(seed); inc = zeros(Int(τ0)); ndays = Int(τ0)
    for ip in 1:npath
        logS = zeros(ndays + 1); logS[1] = log(S0)
        HJR.nig_rand!(rng, inc, pP)
        @inbounds for t in 1:ndays; logS[t+1] = logS[t] + inc[t]; end
        for t in 1:(ndays - 1)
            S_t = exp(logS[t]); S_tp1 = exp(logS[t+1])
            τ = τ0 - (t - 1); τ_next = τ0 - t
            τ > 1.0 || break
            Vt = HJR.option_value(ψtrue, r, q, τ, K, S_t, false, grid, cache, levels)
            Vtp1 = HJR.option_value(ψtrue, r, q, τ_next, K, S_tp1, false, grid, cache, levels)
            is_jump = abs(log(S_tp1 / S_t)) > jump_thresh
            for m in 1:nmod
                ξ, _ = HJR.hedge_ratio(models[m], S_t, τ, K, false, r, q, grid, cache, levels)
                he = (Vtp1 - Vt) - ξ * (S_tp1 - S_t) - r * (1.0 / 252.0) * (Vt - ξ * S_t)
                push!(he_all[m], he); is_jump && push!(jump_he[m], he)
                isfinite(prev_ξ[m]) && (turn_sum[m] += abs(ξ - prev_ξ[m]))
                prev_ξ[m] = ξ
            end
            n_rebal += 1
        end
    end
    out = NamedTuple[]
    for m in 1:nmod
        he = he_all[m]; rmse = sqrt(mean(he .^ 2)); mae = mean(abs.(he))
        s = sort(he); n = length(he)
        var95 = s[ceil(Int, 0.95 * n)]; var99 = s[ceil(Int, 0.99 * n)]
        es95 = mean(s[ceil(Int, 0.95 * n):end]); es99 = mean(s[ceil(Int, 0.99 * n):end])
        jr = isempty(jump_he[m]) ? NaN : sqrt(mean(jump_he[m] .^ 2))
        push!(out, (model=MODEL_NAMES[m], rmse=rmse, mae=mae, var95=var95, var99=var99,
                    es95=es95, es99=es99, turnover=turn_sum[m] / n_rebal,
                    n_jump=length(jump_he[m]), jump_rmse=jr))
    end
    return DataFrame(out), he_all
end

function european_price(psi, r, q, T, K, S, grid, cache)
    y = log(S / K); uk = grid.uk; psi_uk = cache.psi_uk
    @inbounds for k in 1:grid.N; psi_uk[k] = psi(uk[k]); end
    V = cache.V; HJR.terminal_coeffs!(V, grid, false)
    s = 0.5 * V[1] * exp(-r * T)
    @inbounds for k in 2:grid.N
        φ = exp(T * psi_uk[k])
        s += V[k] * real(φ * cis(uk[k] * (y - grid.a))) * exp(-r * T)
    end
    return K * s
end

mkpath(joinpath(@__DIR__, "..", "results"))
moneys = [("ATM", 1.00), ("OTM", 0.90)]
NPATH_SUB = parse(Int, get(ENV, "NPATH_SUB", "100"))
seed = 42

# (c) crash subsample with 250-day COVID-peak parameters
crash_params = CSV.read(joinpath(@__DIR__, "..", "results", "crash_params_250d.csv"), DataFrame)
crash_rows = NamedTuple[]
for row in eachrow(crash_params)
    t = row.ticker
    q = get(q_of, t, 0.0)
    pP = NIGParams(row.alpha, row.beta, row.delta_d, row.mu_d - q)   # ex-dividend drift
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
println("wrote backtest_crash.csv")

# (d) de-Americanization: T in DAYS (matches backtest convention)
calib = CSV.read(joinpath(@__DIR__, "..", "results", "calibration_table.csv"), DataFrame)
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
        am = HJR.option_value(ψ, r, q, τ0, K, S0, false, grid, cache, levels)
        eu = european_price(ψ, r, q, τ0, K, S0, grid, cache)
        push!(dea_rows, (ticker=t, moneyness=mny, american=am, european=eu, eep=am - eu))
    end
    println("deamericanization done: ", t)
end
CSV.write(joinpath(@__DIR__, "..", "results", "american_vs_european.csv"), DataFrame(dea_rows))
println("wrote american_vs_european.csv")
println("FIXED CRASH + DE-AM DONE")
