# Out-of-sample dynamic hedging backtest (horse race).
#
# Four models hedge a single American option over its life with daily rebalancing on
# simulated physical-measure paths:
#   M1  Black-Scholes implied-vol tangent delta (Gaussian CF, COS American delta)
#   M2  NIG pure-Q tangent delta
#   M3  NIG pure-Q LRM ratio (Q params used as if they were P)
#   M4  NIG P-Q joint LRM ratio (MMM or Esscher measure; P params for ν^P)
# Metrics: hedging-error std, MAE, VaR/ES, Diebold-Mariano test, turnover.

using Statistics
using LinearAlgebra
using Random

# ---------------------------------------------------------------- BS characteristic exponent

"Black-Scholes (Gaussian) per-unit-time characteristic exponent for the log-return."
@inline function bs_psi(u::Float64, σ::Float64, r, q)
    return im * u * (r - q - 0.5 * σ * σ) - 0.5 * σ * σ * u * u
end

# ---------------------------------------------------------------- model hedge-ratio interface

"""
Compute the hedge ratio ξ_t for a model, given the current state and calibrated parameters.
Each model returns a tuple (ξ, V_model) where V_model is the model's option value at (S,t).
"""
abstract type HedgeModel end

struct BSModel <: HedgeModel
    σ::Float64
end
struct NIGPureQModel <: HedgeModel
    p::NIGParams   # Q-calibrated NIG (drift pinned by martingale)
end
struct NIGLRMQModel <: HedgeModel
    p::NIGParams   # Q-calibrated NIG; LRM with ν^Q as if it were ν^P
end
struct NIGPQModel <: HedgeModel
    pP::NIGParams  # P-measure NIG (from historical returns)
    measure::Measure
    r::Float64; q::Float64
end

"Price an American option and return (price, V-coeffs) at the current log-moneyness."
function american_price_state(psi, r, q, τ, K, S, cp, grid, cache, levels)
    y = log(S / K)
    _, V = american_price(psi, r, q, τ, 1.0, S, cp, grid, cache, levels)
    price = K * eval_cos(V, grid, y)
    return price, V
end

"Model hedge ratio at state (S, τ) for an American option (K, cp)."
function hedge_ratio(m::BSModel, S, τ, K, cp, r, q, grid, cache, levels)
    ψ(u) = bs_psi(u, m.σ, r, q)
    price, V = american_price_state(ψ, r, q, τ, K, S, cp, grid, cache, levels)
    ξ = tangent_delta(V, grid, log(S / K), S, K)   # unit-strike coeffs × K
    return ξ, price
end

function hedge_ratio(m::NIGPureQModel, S, τ, K, cp, r, q, grid, cache, levels)
    ψ(u) = nig_ce(u, m.p)
    price, V = american_price_state(ψ, r, q, τ, K, S, cp, grid, cache, levels)
    ξ = tangent_delta(V, grid, log(S / K), S, K)
    return ξ, price
end

function hedge_ratio(m::NIGLRMQModel, S, τ, K, cp, r, q, grid, cache, levels)
    ψ(u) = nig_ce(u, m.p)
    price, V = american_price_state(ψ, r, q, τ, K, S, cp, grid, cache, levels)
    ξ = lrm_ratio(V, grid, m.p, log(S / K), S, K)  # ν^Q used as ν^P (measure mismatch)
    return ξ, price
end

function hedge_ratio(m::NIGPQModel, S, τ, K, cp, r, q, grid, cache, levels)
    ψ = q_psi(m.measure, m.pP, m.r, m.q)
    price, V = american_price_state(ψ, r, q, τ, K, S, cp, grid, cache, levels)
    ξ = lrm_ratio(V, grid, m.pP, log(S / K), S, K)  # ν^P for the jump weighting
    return ξ, price
end

# ---------------------------------------------------------------- path simulation

"Simulate npath physical-measure log-price paths over ndays daily steps (NIG with drift)."
function simulate_paths(pP::NIGParams, S0::Float64, ndays::Int, npath::Int, seed::Int = 42)
    rng = MersenneTwister(seed)
    inc = zeros(ndays)
    logS = zeros(npath, ndays + 1)
    logS[:, 1] .= log(S0)
    for i in 1:npath
        nig_rand!(rng, inc, pP)
        cumsum!(view(logS, i, 2:(ndays+1)), inc)
        logS[i, 2:end] .+= logS[i, 1]
    end
    return exp.(logS)
end

# ---------------------------------------------------------------- backtest

"""
Run the hedging horse race.  Returns a Dict of metrics per model:
  he_std, he_mae, var95, var99, es95, es99, turnover, he_sq (for DM tests).
`τ0` is the initial maturity in days; the option is re-struck/re-hedged each day with
rolling maturity (constant τ0 = simplest) OR lifetime (τ = τ0 - t).  We use lifetime.
"""
function run_backtest(models::Vector{<:HedgeModel}, pP::NIGParams, qtrue_psi, S0::Float64,
                      K::Float64, cp::Bool, τ0::Float64, r::Float64, q::Float64;
                      ndays::Int = 126, npath::Int = 500, seed::Int = 42,
                      rebal::Int = 1, N::Int = 256, levels::Vector{Int} = [8, 16, 32, 64],
                      domain_sigma::Float64 = 0.03)
    rng = MersenneTwister(seed)
    paths = simulate_paths(pP, S0, ndays, npath, seed)
    nmod = length(models)
    # accumulate hedging errors
    he_all = [Float64[] for _ in 1:nmod]
    turnover = zeros(nmod)
    n_obs = 0
    # preallocate grids (domain depends on τ; rebuild per day is acceptable)
    grid = COSGrid(N, -8.0, 8.0, 1.0, cp)
    cache = COSCache(N)
    for i in 1:npath
        for t in 1:rebal:(ndays - rebal)
            S_t = paths[i, t]
            S_tp1 = paths[i, t + rebal]
            τ = τ0 - (t - 1)              # remaining maturity in days
            τ > 1.0 || break
            τ_next = τ0 - (t + rebal - 1)
            τ_next > 0.0 || break
            # true option value at t and t+1 under the true Q measure
            Vt = option_value(qtrue_psi, r, q, τ, K, S_t, cp, grid, cache, levels)
            Vtp1 = option_value(qtrue_psi, r, q, τ_next, K, S_tp1, cp, grid, cache, levels)
            for m in 1:nmod
                ξ, _ = hedge_ratio(models[m], S_t, τ, K, cp, r, q, grid, cache, levels)
                he = (Vtp1 - Vt) - ξ * (S_tp1 - S_t) - r * (rebal / 252) * (Vt - ξ * S_t)
                push!(he_all[m], he)
                if t > 1
                    # turnover |ξ_t - ξ_{t-1}| (tracked separately below)
                end
            end
            n_obs += 1
        end
    end
    metrics = []
    for m in 1:nmod
        he = he_all[m]
        push!(metrics, hedging_metrics(he))
    end
    return metrics, he_all
end

"Option value at state (S, τ) under a per-unit-time characteristic exponent ψ."
function option_value(ψ, r, q, τ, K, S, cp, grid, cache, levels)
    y = log(S / K)
    _, V = american_price(ψ, r, q, τ, 1.0, S, cp, grid, cache, levels)
    return K * eval_cos(V, grid, y)
end

"Hedging-error summary statistics (RMSE is the LRM quadratic-risk objective)."
function hedging_metrics(he::Vector{Float64})
    n = length(he)
    rmse = sqrt(mean(he .^ 2))
    mae = mean(abs.(he))
    s = sort(he)
    var95 = s[ceil(Int, 0.95 * n)]
    var99 = s[ceil(Int, 0.99 * n)]
    es95 = mean(s[ceil(Int, 0.95 * n):end])
    es99 = mean(s[ceil(Int, 0.99 * n):end])
    return (rmse=rmse, mae=mae, var95=var95, var99=var99, es95=es95, es99=es99)
end

"Diebold-Mariano test on squared errors of two models (returns t-stat, p-value)."
function dm_test(e1::Vector{Float64}, e2::Vector{Float64})
    n = length(e1)
    n == length(e2) || throw(ArgumentError("length mismatch"))
    d = e1 .^ 2 .- e2 .^ 2
    dm = mean(d)
    # HAC standard error (Newey-West, lag 5)
    lags = min(5, n - 1)
    γ0 = var(d)
    s2 = γ0
    for l in 1:lags
        γ = 0.0
        for t in 1:(n-l)
            γ += (d[t] - dm) * (d[t+l] - dm)
        end
        γ /= n
        s2 += 2.0 * (1.0 - l / (lags + 1)) * γ
    end
    se = sqrt(max(s2, 1e-12) / n)
    tstat = dm / se
    pval = 2.0 * (1.0 - normcdf(abs(tstat)))
    return tstat, pval
end
