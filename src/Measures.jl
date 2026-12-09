# Measure transforms linking the physical measure P (historical returns) to the
# pricing measure Q (option-implied), for the pure-jump NIG model.
#
# Two constructions:
#   (1) Minimal Martingale Measure (MMM), the exact dual of local risk minimization
#       (Föllmer-Schweizer).  Its jump density is the LINEAR tilt
#           ν^Q(dz) = (1 + ψ (e^z - 1)) ν^P(dz),
#       which becomes NEGATIVE for upward jumps whenever the equity risk premium is
#       positive (ψ < 0).  We therefore use the *truncated* MMM, cutting the density
#       to zero beyond M* = ln(1 + 1/λ*), λ* = -ψ, and re-anchoring the drift so that
#       κ^Q(1) = r - q.  This guarantees a non-negative measure.
#   (2) Esscher transform, the exponential tilt that preserves the NIG family exactly
#       (β^Q = β^P + θ) with a closed-form θ*.

# ---------------------------------------------------------------- shared quantities

"Jump variance rate σ_J² = ∫ (e^z-1)² ν^P(dz) = κ(2) - 2κ(1)."
@inline function jump_variance(p::NIGParams)
    κ1 = nig_cgf(1.0, p)
    κ2 = nig_cgf(2.0, p)
    return κ2 - 2.0 * κ1
end

# ---------------------------------------------------------------- Minimal martingale measure

"""
Market price of risk of the minimal martingale measure.
ψ = (r - q - κ^P(1)) / σ_J².   λ* = -ψ = (κ^P(1) - (r-q)) / σ_J² ≥ 0 under a positive
equity premium (the empirically relevant case), in which the untruncated MMM density
1 - λ*(e^z-1) turns negative for z > M* = ln(1 + 1/λ*).
"""
@inline function mmm_market_price(p::NIGParams, r, q)
    κ1 = nig_cgf(1.0, p)
    σJ2 = jump_variance(p)
    ψ = (r - q - κ1) / σJ2
    λ = -ψ
    return ψ, λ
end

"Truncation threshold M* for the upside jumps (returns +Inf if no truncation is needed)."
@inline function mmm_truncation(p::NIGParams, r, q)
    ψ, λ = mmm_market_price(p, r, q)
    if λ <= 0.0
        return Inf                       # density non-negative on the whole line (ψ ∈ [0,1])
    end
    return log(1.0 + 1.0 / λ)
end

"""
Untruncated MMM characteristic exponent (closed form, used as the analytical backbone):
    Ψ^Q(u) = Ψ^P(u) + ψ [ Ψ^P(u-i) - Ψ^P(u) - Ψ^P(-i) ].
"""
@inline function mmm_ce_untrunc(u::Number, p::NIGParams, r, q)
    ψ, _ = mmm_market_price(p, r, q)
    return nig_ce(u, p) + ψ * (nig_ce(u - im, p) - nig_ce(u, p) - nig_ce(-im, p))
end

# ---------------------------------------------------------------- truncated MMM characteristic exponent

"""
Precomputed quadrature for the *truncated* MMM characteristic exponent.

    Ψ^Q_trunc(u) = Ψ^Q_MMM(u) − ∫_{M*}^{∞} [e^{iuz}−1−iu(e^z−1)] (1−λ(e^z−1)) ν^P(dz)

The untruncated MMM exponent Ψ^Q_MMM is closed-form (mmm_ce_untrunc); the correction is a
smooth, exponentially decaying tail over (M*, ∞) with no singularity at z = 0, so plain
Gauss-Legendre on [M*, Zmax] is accurate.  The subtraction also preserves κ^Q(1) = r−q
(the correction vanishes at u = −i).
"""
struct TruncMMM
    p::NIGParams
    ψ::Float64
    λ::Float64
    Mstar::Float64
    z::Vector{Float64}
    w::Vector{Float64}
    fac::Vector{Float64}      # (1 − λ(e^z−1)) ν^P(z) at nodes
    expz::Vector{Float64}
end

function build_trunc_mmm(p::NIGParams, r, q; nquad::Int = 256)
    ψ, λ = mmm_market_price(p, r, q)
    Mstar = mmm_truncation(p, r, q)
    if !isfinite(Mstar)
        return TruncMMM(p, ψ, λ, Inf, Float64[], Float64[], Float64[], Float64[])
    end
    η = max(p.α - p.β - 2.0, 1.0)     # decay rate of the tail integrand
    Zmax = Mstar + 25.0 / η
    nodes, wts = gausslegendre_nodes_weights(nquad)
    z = Mstar .+ (Zmax - Mstar) .* ((nodes .+ 1.0) ./ 2.0)
    w = wts .* ((Zmax - Mstar) ./ 2.0)
    expz = exp.(z)
    levy = [nig_levy_density(zi, p) for zi in z]
    fac = (1.0 .- λ .* (expz .- 1.0)) .* levy
    return TruncMMM(p, ψ, λ, Mstar, z, w, fac, expz)
end

"Characteristic exponent of the truncated MMM at (possibly complex) frequency u."
@inline function trunc_mmm_ce(tm::TruncMMM, u::Number, r, q)
    s = mmm_ce_untrunc(u, tm.p, r, q)
    isempty(tm.z) && return s
    corr = 0.0 + 0.0im
    @inbounds for i in eachindex(tm.z)
        b = cis(u * tm.z[i]) - 1.0 - im * u * (tm.expz[i] - 1.0)
        corr += tm.w[i] * b * tm.fac[i]
    end
    return s - corr
end

"Characteristic function φ^Q(u) of the truncated-MMM increment over horizon Δt."
@inline function trunc_mmm_cf(tm::TruncMMM, u::Float64, r, q, Δt)
    return exp(Δt * trunc_mmm_ce(tm, u, r, q))
end

# Gauss-Legendre nodes/weights on [-1,1] (fixed order, cached at compile level for reuse).
function gausslegendre_nodes_weights(n::Int)
    # Use FastGaussQuadrature if available; fall back to a static table-free Newton routine.
    return _gausslegendre(n)
end

function _gausslegendre(n::Int)
    # Golub-Welsch via the Jacobi matrix (symmtridiagonal), eigenvalues = nodes,
    # weights from the first component of eigenvectors.  O(n²), n ≤ a few hundred is fine.
    beta = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(n-1)]
    J = SymTridiagonal(zeros(n), beta)
    E = eigen(J)
    x = E.values
    w = 2.0 .* E.vectors[1, :] .^ 2
    # sort ascending
    p = sortperm(x)
    return x[p], w[p]
end

# ---------------------------------------------------------------- Esscher transform

"""
Closed-form Esscher tilt parameter θ* solving the martingale equation
κ^P(θ*+1) - κ^P(θ*) = r - q.  With C = (r-q-μ^P)/δ,
    θ* = -β^P - 1/2 + (C/2) √(4α²/(1+C²) - 1).
Returns θ*; the risk-neutral skewness is β^Q = β^P + θ*.
"""
@inline function esscher_theta(p::NIGParams, r, q)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    C = (r - q - μ) / δ
    disc = 4.0 * α * α / (1.0 + C * C) - 1.0
    disc > 0 || throw(DomainError(disc, "Esscher martingale equation has no real root"))
    y = (C / 2.0) * sqrt(disc)
    θ = -β - 0.5 + y
    return θ
end

"Risk-neutral NIG parameters under the Esscher measure (α, δ, μ unchanged; β → β+θ)."
@inline function esscher_q_params(p::NIGParams, r, q)
    θ = esscher_theta(p, r, q)
    return NIGParams(p.α, p.β + θ, p.δ, p.μ)
end
