# Rolling P-Q joint calibration.
#
# P-measure: maximum likelihood of NIG on historical log-returns.
# Q-measure: Vega-weighted nonlinear least squares on the American option cross-section,
#            with Q linked to P either by the truncated MMM or by the Esscher transform.
# Soft reparameterization (α=e^a, β=α tanh b, δ=e^d) keeps the optimizer unconstrained.

using Optim
using Statistics
using LinearAlgebra

# ---------------------------------------------------------------- Black-Scholes helpers (for Vega weights)

@inline normcdf(x) = 0.5 * erfc(-x / sqrt(2.0))
@inline normpdf(x) = exp(-0.5 * x * x) / sqrt(2.0 * π)

function bs_price(S, K, T, r, q, σ, is_call)
    T <= 0 && return is_call ? max(S - K, 0.0) : max(K - S, 0.0)
    d1 = (log(S / K) + (r - q + 0.5 * σ * σ) * T) / (σ * sqrt(T))
    d2 = d1 - σ * sqrt(T)
    return is_call ? S * exp(-q * T) * normcdf(d1) - K * exp(-r * T) * normcdf(d2) :
                     K * exp(-r * T) * normcdf(-d2) - S * exp(-q * T) * normcdf(-d1)
end

function bs_vega(S, K, T, r, q, σ)
    T <= 0 && return 0.0
    d1 = (log(S / K) + (r - q + 0.5 * σ * σ) * T) / (σ * sqrt(T))
    return S * exp(-q * T) * normpdf(d1) * sqrt(T)
end

function bs_implied_vol(price, S, K, T, r, q, is_call)
    lo, hi = 1e-4, 5.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, q, mid, is_call) > price
            hi = mid
        else
            lo = mid
        end
    end
    return 0.5 * (lo + hi)
end

# ---------------------------------------------------------------- option quote

struct OptionQuote
    T::Float64
    K::Float64
    is_call::Bool
    mid::Float64
    vega::Float64
end

# ---------------------------------------------------------------- sample moments

function sample_skew_kurt(x)
    m = mean(x); s = std(x); n = length(x)
    m3 = 0.0; m4 = 0.0
    for v in x
        m3 += (v - m)^3; m4 += (v - m)^4
    end
    return m3 / n / s^3, m4 / n / s^4
end

# ---------------------------------------------------------------- NIG MLE (physical measure)

nig_theta_to_params(θ) = begin
    α = exp(θ[1]); β = α * tanh(θ[2]); δ = exp(θ[3]); μ = θ[4]
    NIGParams(α, β, δ, μ)
end

function nig_nll(θ, returns)
    α = exp(θ[1]); β = α * tanh(θ[2]); δ = exp(θ[3]); μ = θ[4]
    # soft guard: during finite-difference gradient exploration the optimizer can push
    # θ[1] → -∞ (α underflows to 0.0) or produce non-finite densities; penalize instead
    # of throwing so L-BFGS stays on the manifold.
    (isfinite(α) && α > 0 && isfinite(δ) && δ > 0 && abs(β) < α) || return 1e30
    p = NIGParams(α, β, δ, μ)
    s = 0.0
    @inbounds for x in returns
        lp = nig_logpdf(x, p)
        isfinite(lp) || return 1e30
        s -= lp
    end
    return s
end

function nig_mle_init(returns)
    m = mean(returns); v = var(returns)
    sk, ku = sample_skew_kurt(returns)
    δ0 = clamp(sqrt(v) * 0.6, 1e-5, 1.0)
    α0 = clamp(2.0 / sqrt(v), 2.0, 1e4)
    β0 = clamp(α0 * sk / 6.0, -0.9 * α0, 0.9 * α0)
    μ0 = m - δ0 * β0 / sqrt(α0^2 - β0^2)
    return [log(α0), atanh(clamp(β0 / α0, -0.999, 0.999)), log(δ0), μ0]
end

"Maximum-likelihood estimate of NIG(α, β, δ, μ) from log-returns."
function nig_mle(returns; init::Union{Nothing,Vector{Float64}} = nothing)
    θ0 = isa(init, Vector) ? init : nig_mle_init(returns)
    res = optimize(θ -> nig_nll(θ, returns), θ0, LBFGS(), Optim.Options(iterations=600, g_tol=1e-8, x_tol=1e-10))
    return nig_theta_to_params(Optim.minimizer(res)), Optim.minimizer(res)
end

# ---------------------------------------------------------------- Q-measure characteristic function

abstract type Measure end
struct EsscherMeasure <: Measure end
struct MMMMeasure <: Measure end

function q_psi(measure::EsscherMeasure, p::NIGParams, r, q)
    qp = esscher_q_params(p, r, q)
    return u -> nig_ce(u, qp)
end

function q_psi(measure::MMMMeasure, p::NIGParams, r, q)
    tm = build_trunc_mmm(p, r, q)
    return u -> trunc_mmm_ce(tm, u, r, q)
end

# ---------------------------------------------------------------- cross-sectional pricing

"""
Price a cross-section of American options.  The option value is homogeneous of degree one
in (S, K), so a single backward induction at unit strike yields every strike of a given
(maturity, cp) group via  price_K = K · v(ln(S0/K)).  This is the expiration-grouping
vectorization: one induction per maturity, O(N log N) work per strike.
"""
function price_cross_section(p::NIGParams, quotes, r, q, measure::Measure; S0::Float64 = 100.0,
                             N::Int = 256, levels::Vector{Int} = [8, 16, 32, 64], L::Float64 = 10.0,
                             domain_sigma::Union{Nothing,Float64} = nothing)
    ψ = q_psi(measure, p, r, q)
    nprices = zeros(length(quotes))
    Ts = sort(unique([qt.T for qt in quotes]))
    for T in Ts
        # truncation domain: param-independent (fixed reference vol) when calibrating, so the
        # objective is smooth; otherwise derived from the current Q cumulants.
        D = if domain_sigma === nothing
            κ2, κ4 = cumulants_from_psi(ψ, T)
            domain_halfwidth(κ2, κ4, L)
        else
            L * domain_sigma * sqrt(T)
        end
        for cp in [false, true]
            idx = [i for i in eachindex(quotes) if quotes[i].T == T && quotes[i].is_call == cp]
            isempty(idx) && continue
            Ks = [quotes[i].K for i in idx]
            ymin = minimum([log(S0 / K) for K in Ks])
            ymax = maximum([log(S0 / K) for K in Ks])
            a = min(-D, ymin - 0.5); b = max(D, ymax + 0.5)
            grid = COSGrid(N, a, b, 1.0, cp)      # unit strike
            cache = COSCache(N)
            _, V1 = american_price(ψ, r, q, T, 1.0, S0, cp, grid, cache, levels)
            for (n, i) in enumerate(idx)
                K = Ks[n]
                nprices[i] = K * eval_cos(V1, grid, log(S0 / K))
            end
        end
    end
    return nprices
end

"Vega-weighted RMSE of the model against the market cross-section."
function vega_rmse(p::NIGParams, quotes, r, q, measure::Measure; kw...)
    model = price_cross_section(p, quotes, r, q, measure; kw...)
    s = 0.0
    for i in eachindex(quotes)
        err = (quotes[i].mid - model[i]) / quotes[i].vega
        s += err * err
    end
    return sqrt(s / length(quotes))
end

"Guarded vega-RMSE: returns Inf when the measure transform is undefined (e.g. no Esscher root)."
function safe_vega_rmse(p::NIGParams, quotes, r, q, measure::Measure; kw...)
    try
        return vega_rmse(p, quotes, r, q, measure; kw...)
    catch
        return Inf
    end
end

# ---------------------------------------------------------------- joint objective

function joint_objective(θ, returns, quotes, r, q, w, measure::Measure; kw...)
    p = nig_theta_to_params(θ)
    nll = nig_nll(θ, returns) / length(returns)
    rmse = safe_vega_rmse(p, quotes, r, q, measure; kw...)
    return nll + w * rmse
end

"Joint P-Q calibration with warm start. Returns (p_P, θ, nll, vega_rmse_val)."
function calibrate_joint(returns, quotes, r, q, w, measure::Measure;
                         init::Union{Nothing,Vector{Float64}} = nothing, kw...)
    _, θmle = nig_mle(returns)
    θ0 = isa(init, Vector) ? init : θmle
    res = optimize(θ -> joint_objective(θ, returns, quotes, r, q, w, measure; kw...),
                   θ0, LBFGS(), Optim.Options(iterations=400, g_tol=1e-7, x_tol=1e-9))
    θ = Optim.minimizer(res)
    p = nig_theta_to_params(θ)
    nll = nig_nll(θ, returns) / length(returns)
    rmse = safe_vega_rmse(p, quotes, r, q, measure; kw...)
    return p, θ, nll, rmse
end

"Q-only calibration (Model 2/3): fit (α, β^Q, δ) to options; μ^Q pinned by martingale.
β^Q is parameterized as (α-1)tanh(b) so the martingale condition |β^Q+1| < α always holds."
function calibrate_q_only(quotes, r, q; init::Union{Nothing,Vector{Float64}} = nothing, kw...)
    function obj(θ)
        α = exp(θ[1]); δ = exp(θ[3])
        β = (α - 1.0) * tanh(θ[2])
        (α <= 1.0 || δ <= 0.0) && return 1e6
        μ = (r - q) - δ * (sqrt(α^2 - β^2) - sqrt(α^2 - (β + 1)^2))
        return safe_vega_rmse(NIGParams(α, β, δ, μ), quotes, r, q, EsscherMeasure(); kw...)
    end
    θ0 = isa(init, Vector) ? init : [log(20.0), atanh(-0.2), log(0.02)]
    res = optimize(obj, θ0, LBFGS(), Optim.Options(iterations=400, g_tol=1e-7, x_tol=1e-9))
    θ = Optim.minimizer(res)
    α = exp(θ[1]); δ = exp(θ[3]); β = (α - 1.0) * tanh(θ[2])
    μ = (r - q) - δ * (sqrt(α^2 - β^2) - sqrt(α^2 - (β + 1)^2))
    p = NIGParams(α, β, δ, μ)
    rmse = safe_vega_rmse(p, quotes, r, q, EsscherMeasure(); kw...)
    return p, θ, rmse
end
