# COS (Fourier-cosine) American option pricing + local-risk-minimization hedge ratio.
#
# State variable y = ln(S/K).  The log-price is a Lévy process with per-unit-time
# characteristic exponent ψ (under the *pricing* measure Q) and physical Lévy measure
# ν^P (under P, for the hedge ratio).  Bermudan backward induction with a grid
# max-projection (Fang-Oosterlee 2009); Richardson extrapolation in the number of
# monitoring steps removes the discrete-monitoring bias.

using FFTW
using LinearAlgebra
using Statistics
using Random

# ---------------------------------------------------------------- truncation domain

"Fourth cumulant κ4 of the NIG increment (per unit time)."
@inline function nig_c4(p::NIGParams)
    α, β, δ = p.α, p.β, p.δ
    γ = γ_of(α, β)
    return 3.0 * δ * α * α * (α * α + 4.0 * β * β) / γ^7
end

"Second and fourth cumulants (per unit time) of a measure given by ψ, by finite differences."
function cumulants_from_psi(psi, T)
    h = 1e-3
    d2 = (psi(h) + psi(-h) - 2.0 * psi(0.0)) / (h * h)
    d4 = (psi(2h) + psi(-2h) - 4.0 * (psi(h) + psi(-h)) + 6.0 * psi(0.0)) / (h^4)
    κ2 = -real(d2) * T
    κ4 = real(d4) * T
    return κ2, κ4
end

"Truncation domain half-width for the COS grid."
domain_halfwidth(κ2, κ4, L::Float64 = 10.0) = L * sqrt(κ2 + sqrt(max(κ4, 0.0)))

# ---------------------------------------------------------------- COS grid

struct COSGrid
    N::Int
    a::Float64
    b::Float64
    x::Vector{Float64}          # grid midpoints x_j = a + (j+1/2)Δx
    g::Vector{Float64}          # intrinsic value on grid
    uk::Vector{Float64}         # u_k = kπ/(b-a)
    cosB::Matrix{Float64}       # cos(u_k (x_j - a)), N×N  (model-independent)
    sinB::Matrix{Float64}       # sin(u_k (x_j - a)), N×N  (model-independent)
    K::Float64
end

function COSGrid(N::Int, a::Float64, b::Float64, K::Float64, is_call::Bool)
    dx = (b - a) / N
    x = [a + (j + 0.5) * dx for j in 0:(N-1)]
    g = is_call ? [K * max(exp(xj) - 1.0, 0.0) for xj in x] :
                  [K * max(1.0 - exp(xj), 0.0) for xj in x]
    uk = [k * π / (b - a) for k in 0:(N-1)]
    cosB = zeros(N, N); sinB = zeros(N, N)
    for j in 1:N, k in 1:N
        th = uk[k] * (x[j] - a)
        cosB[j, k] = cos(th); sinB[j, k] = sin(th)
    end
    return COSGrid(N, a, b, x, g, uk, cosB, sinB, K)
end

# ---------------------------------------------------------------- terminal payoff coefficients

"ψ_k(c,d) = ∫_c^d cos(kπ(y-a)/(b-a)) dy."
@inline function psi_ck(k::Int, c::Float64, d::Float64, a::Float64, b::Float64)
    k == 0 && return d - c
    u = k * π / (b - a)
    return (sin(u * (d - a)) - sin(u * (c - a))) / u
end

"χ_k(c,d) = ∫_c^d e^y cos(kπ(y-a)/(b-a)) dy."
@inline function chi_ck(k::Int, c::Float64, d::Float64, a::Float64, b::Float64)
    u = k * π / (b - a)
    inv = 1.0 / (1.0 + u * u)
    return inv * (cos(u * (d - a)) * exp(d) - cos(u * (c - a)) * exp(c) +
                  u * sin(u * (d - a)) * exp(d) - u * sin(u * (c - a)) * exp(c))
end

"Terminal cosine coefficients V_k(T) of the intrinsic payoff, filled in place."
function terminal_coeffs!(V::Vector{Float64}, grid::COSGrid, is_call::Bool)
    N, a, b, K = grid.N, grid.a, grid.b, grid.K
    fac = 2.0 / (b - a)
    @inbounds for k in 0:(N-1)
        if is_call
            V[k+1] = fac * K * (chi_ck(k, 0.0, b, a, b) - psi_ck(k, 0.0, b, a, b))
        else
            V[k+1] = fac * K * (psi_ck(k, a, 0.0, a, b) - chi_ck(k, a, 0.0, a, b))
        end
    end
    return V
end

# ---------------------------------------------------------------- backward induction

mutable struct COSCache
    A::Matrix{Float64}
    c::Vector{Float64}
    v::Vector{Float64}
    V::Vector{Float64}
    plan::Any
    bufdct::Vector{Float64}
    phi_re::Vector{Float64}
    phi_im::Vector{Float64}
    psi_uk::Vector{ComplexF64}
end

COSCache(N::Int) = COSCache(zeros(N, N), zeros(N), zeros(N), zeros(N), nothing, zeros(N),
                            zeros(N), zeros(N), zeros(ComplexF64, N))

"""
Bermudan backward induction for M monitoring dates; returns the cosine coefficients at t=0.
`psi_uk` is the per-unit-time characteristic exponent Ψ(u_k) precomputed for all frequencies.
Zero heap allocation in the loop after the DCT plan is created on the first call.
"""
function bermudan_coeffs!(cache::COSCache, grid::COSGrid, psi, r::Float64, q::Float64,
                          T::Float64, M::Int, is_call::Bool)
    N = grid.N
    uk = grid.uk
    psi_uk = cache.psi_uk
    @inbounds for k in 1:N
        psi_uk[k] = psi(uk[k])
    end
    return _bermudan_psiuk!(cache, grid, r, q, T, M, is_call)
end

"""
Backward induction using a precomputed per-unit-time exponent vector (cache.psi_uk),
so that multi-level Richardson extrapolation evaluates the model only once per frequency.
"""
function _bermudan_psiuk!(cache::COSCache, grid::COSGrid, r::Float64, q::Float64,
                          T::Float64, M::Int, is_call::Bool)
    N = grid.N
    Δt = T / M
    # Discount at the risk-free rate r.  The dividend yield q is already embedded in
    # the characteristic exponent ψ (the measure transform sets κ^Q(1) = r - q), so
    # discounting by exp(-(r-q)Δt) here would double-count q and over-price by ~exp(qT).
    disc = exp(-r * Δt)
    psi_uk = cache.psi_uk
    φ_re = cache.phi_re; φ_im = cache.phi_im
    @inbounds for k in 1:N
        e = exp(Δt * psi_uk[k])
        φ_re[k] = real(e); φ_im[k] = imag(e)
    end
    A = cache.A; cosB = grid.cosB; sinB = grid.sinB
    @inbounds for k in 1:N
        rk = disc * φ_re[k]; ik = disc * φ_im[k]
        @simd for j in 1:N
            A[j, k] = rk * cosB[j, k] - ik * sinB[j, k]
        end
    end
    @inbounds for j in 1:N
        A[j, 1] *= 0.5
    end
    V = cache.V
    terminal_coeffs!(V, grid, is_call)
    c = cache.c; v = cache.v; bufdct = cache.bufdct; g = grid.g
    for _ in 1:M
        mul!(c, A, V)
        @inbounds @simd for j in 1:N
            v[j] = max(c[j], g[j])
        end
        cache.plan === nothing && (cache.plan = FFTW.plan_r2r(v, FFTW.REDFT10))
        mul!(bufdct, cache.plan, v)
        invN = 1.0 / N
        @inbounds @simd for k in 1:N
            V[k] = bufdct[k] * invN
        end
    end
    return V
end

# ---------------------------------------------------------------- evaluation / Greeks / hedge ratio

"Evaluate the cosine series at state y."
@inline function eval_cos(V::Vector{Float64}, grid::COSGrid, y::Float64)
    s = 0.5 * V[1]
    @inbounds for k in 2:length(V)
        s += V[k] * cos(grid.uk[k] * (y - grid.a))
    end
    return s
end

"Tangent delta ∂V/∂S of the American option at state y (unit-strike coefficients scaled by K)."
@inline function tangent_delta(V::Vector{Float64}, grid::COSGrid, y::Float64, S::Float64,
                               K::Float64 = grid.K)
    s = 0.0
    @inbounds for k in 2:length(V)
        s += V[k] * (-grid.uk[k]) * sin(grid.uk[k] * (y - grid.a))
    end
    return K * s / S
end

"""
LRM optimal hedge ratio ξ^LRM at state y under the physical Lévy measure ν^P:
    ξ = (1/(S σ_J²)) Σ_{k≥1} V_k [ I_k^cos cos(u_k(y-a)) - I_k^sin sin(u_k(y-a)) ],
I_k^cos = Re{ψ^P(u_k-i)-ψ^P(u_k)-ψ^P(-i)}, I_k^sin = Im{·}, σ_J² = κ^P(2)-2κ^P(1).
All quantities closed-form from the NIG characteristic exponent (no quadrature).
"""
function lrm_ratio(V::Vector{Float64}, grid::COSGrid, p::NIGParams, y::Float64, S::Float64,
                   K::Float64 = grid.K)
    σJ2 = jump_variance(p)
    s = 0.0
    @inbounds for k in 2:length(V)
        u = grid.uk[k]
        J = nig_ce(u - im, p) - nig_ce(u, p) - nig_ce(-im, p)   # ∫(e^{iuz}-1)(e^z-1)ν^P
        th = u * (y - grid.a)
        s += V[k] * (real(J) * cos(th) - imag(J) * sin(th))
    end
    return K * s / (S * σJ2)
end

# ---------------------------------------------------------------- Richardson-extrapolated American price

"""
Richardson extrapolation of a sequence converging in powers of 1/M (geometric ×2).
"""
function richardson(prices::Vector{Float64})
    n = length(prices)
    v = copy(prices)
    ρ = 2.0
    for k in 1:(n-1)
        denom = ρ^k - 1.0
        for i in n:-1:(k+1)
            v[i] = v[i] + (v[i] - v[i-1]) / denom
        end
    end
    return v[end]
end

"""
American option price (Richardson-extrapolated) plus the t=0 cosine coefficients for the
hedge ratio.  Returns (price, Vfine).
"""
function american_price(psi, r::Float64, q::Float64, T::Float64, K::Float64, S0::Float64,
                        is_call::Bool, grid::COSGrid, cache::COSCache, levels::Vector{Int})
    y0 = log(S0 / K)
    # evaluate the per-unit-time characteristic exponent once, share across levels
    uk = grid.uk
    psi_uk = cache.psi_uk
    @inbounds for k in 1:grid.N
        psi_uk[k] = psi(uk[k])
    end
    prices = zeros(length(levels))
    Vfine = cache.V
    for (i, M) in enumerate(levels)
        Vfine = _bermudan_psiuk!(cache, grid, r, q, T, M, is_call)
        prices[i] = eval_cos(Vfine, grid, y0)
    end
    return richardson(prices), Vfine
end

# ---------------------------------------------------------------- Monte Carlo reference (Longstaff-Schwartz)

"""
Least-squares Monte Carlo American price under an exponential-Lévy NIG model (independent
benchmark).  Simulates under Q by shifting the NIG drift so that κ_Q(1) = (r-q)Δt.
Uses the Longstaff-Schwartz cash-flow recursion.
"""
function lsm_american(; p::NIGParams, r::Float64, q::Float64, T::Float64, K::Float64,
                      S0::Float64, is_call::Bool, npath::Int = 200_000, nstep::Int = 200,
                      deg::Int = 4, seed::Int = 42)
    rng = MersenneTwister(seed)
    Δt = T / nstep
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    # increment location enforcing the martingale condition E[e^X] = e^{(r-q)Δt}:
    # κ_Δt(1) = μ_inc + δΔt(γ - √(α²-(β+1)²)) = (r-q)Δt
    μ_inc = (r - q) * Δt - δ * Δt * (γ - sqrt(α^2 - (β + 1)^2))
    n = nstep + 1
    logS = zeros(npath, n)
    logS[:, 1] .= log(S0)
    Z = Vector{Float64}(undef, npath)
    for t in 1:nstep
        # V ~ IG(δΔt, γ) in Barndorff-Nielsen notation: mean = δΔt/γ, shape λ = (δΔt)²
        _ig_vec!(rng, Z, δ * Δt / γ, (δ * Δt)^2)
        W = randn(rng, npath)
        @inbounds @simd for i in 1:npath
            X = μ_inc + β * Z[i] + sqrt(Z[i]) * W[i]
            logS[i, t+1] = logS[i, t] + X
        end
    end
    S = exp.(logS)
    # cash-flow Longstaff-Schwartz: cashflow[i] = payoff realized at ex_time[i]
    cashflow = is_call ? max.(S[:, n] .- K, 0.0) : max.(K .- S[:, n], 0.0)
    ex_time = fill(n, npath)   # exercise at terminal step index n by default
    for t in (n-1):-1:2
        St = view(S, :, t)
        itm = is_call ? (St .> K) : (St .< K)
        idx = findall(itm)
        if length(idx) > 10
            Xv = S[idx, t]
            Yv = [cashflow[i] * exp(-r * (ex_time[i] - t) * Δt) for i in idx]
            B = [ones(length(Xv)) Xv Xv.^2 Xv.^3 Xv.^4]
            coeff = B \ Yv
            for ii in 1:length(idx)
                s = Xv[ii]
                cont = coeff[1] + coeff[2] * s + coeff[3] * s^2 + coeff[4] * s^3 + coeff[5] * s^4
                imm = is_call ? (s - K) : (K - s)
                if imm > cont
                    cashflow[idx[ii]] = imm
                    ex_time[idx[ii]] = t
                end
            end
        end
    end
    # discount each path's cash flow from its exercise time to t = 0
    disc = [cashflow[i] * exp(-r * (ex_time[i] - 1) * Δt) for i in 1:npath]
    return mean(disc)
end

function _ig_vec!(rng::MersenneTwister, out::Vector{Float64}, μ::Float64, λ::Float64)
    n = length(out)
    for i in 1:n
        ν = randn(rng)
        y = ν * ν
        x = μ + (μ^2 * y) / (2λ) - (μ / (2λ)) * sqrt(4 * μ * λ * y + μ^2 * y^2)
        out[i] = rand(rng) <= μ / (μ + x) ? x : μ^2 / x
    end
    return out
end
