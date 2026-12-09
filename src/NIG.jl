# NIG (Normal Inverse Gaussian) model.
#
# Log-price increment X ~ NIG(α, β, δ, μ) with the parameterization
# (Barndorff-Nielsen 1998):
#
#   ψ(u)   = i u μ + δ( γ - sqrt(α² - (β + i u)²) ),   γ = sqrt(α² - β²)   (char. exponent)
#   κ(u)   =     u μ + δ( γ - sqrt(α² - (β + u)²) )                          (cumulant gen.)
#   ν(dx)  = (δ α / π) e^{β x} K₁(α |x|) / |x| dx                            (Lévy measure)
#   f(x)   = (α δ / π) e^{δ γ + β(x-μ)} K₁(α √(δ²+(x-μ)²)) / √(δ²+(x-μ)²)   (density)
#
# The process is a time-changed Brownian motion: X_t = μ t + β σ²_t + σ W_{σ²_t},
# where σ²_t ~ IG(δ t, γ) is an inverse-Gaussian subordinator.  α steers the tail
# heaviness, β the skewness, δ the scale, μ the location.

struct NIGParams
    α::Float64   # tail heaviness        (α > 0)
    β::Float64   # skewness              (|β| < α)
    δ::Float64   # scale                 (δ > 0)
    μ::Float64   # location / drift
    function NIGParams(α, β, δ, μ)
        validate_params(α, β, δ, μ)
        new(α, β, δ, μ)
    end
end

@inline function validate_params(α, β, δ, μ)
    α > 0 || throw(ArgumentError("α must be positive, got α = $α"))
    abs(β) < α || throw(ArgumentError("need |β| < α, got β = $β, α = $α"))
    δ > 0 || throw(ArgumentError("δ must be positive, got δ = $δ"))
    nothing
end

@inline γ_of(α, β) = sqrt(α * α - β * β)

# ---------------------------------------------------------------- characteristic / cumulant

"""
Characteristic exponent ψ(u) = i u μ + δ(γ - √(α² - (β + i u)²)) of the NIG increment
with unit time.  Accepts real or complex u (principal square root); ψ(0) = 0, and
ψ(-i) = κ(1), ψ(u - i) = κ(1 + i u).
"""
@inline function nig_ce(u::Number, p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    s = sqrt(α * α - (β + im * u)^2)        # principal branch, Re ≥ 0
    return im * u * μ + δ * (γ - s)
end

"""
Cumulant generating function κ(u) = log E[e^{u X}], u real.  Valid for |β + u| < α.
"""
@inline function nig_cgf(u::Float64, p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    a = α * α - (β + u) * (β + u)
    a > 0 || throw(DomainError(u, "NIG MGF undefined: |β+u| ≥ α"))
    return μ * u + δ * (γ - sqrt(a))
end

"Characteristic function φ(u) = E[e^{i u X}] = exp(ψ(u))."
@inline function nig_cf(u::Float64, p::NIGParams)
    return exp(nig_ce(u, p))
end

"Moment generating function M(u) = E[e^{u X}] = exp(κ(u))."
@inline function nig_mgf(u::Float64, p::NIGParams)
    return exp(nig_cgf(u, p))
end

# ---------------------------------------------------------------- Lévy measure

"Lévy (jump) density ν(x) of the NIG process per unit time."
@inline function nig_levy_density(x::Float64, p::NIGParams)
    α, β, δ = p.α, p.β, p.δ
    x == 0.0 && return 0.0
    ax = abs(x)
    return (δ * α / π) * exp(β * x) * besselk(1, α * ax) / ax
end

# ---------------------------------------------------------------- density / log-density

"NIG density f(x) (per unit time: δ, μ are per unit time)."
@inline function nig_density(x::Float64, p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    d = x - μ
    r = sqrt(δ * δ + d * d)
    return (α * δ / π) * exp(δ * γ + β * d) * besselk(1, α * r) / r
end

"Log-density, stable in the tails (used for MLE)."
@inline function nig_logpdf(x::Float64, p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    d = x - μ
    r = sqrt(δ * δ + d * d)
    return log(α * δ / π) + δ * γ + β * d + log_besselk1(α * r) - log(r)
end

"Stable log of the modified Bessel function K₁(x), using the asymptotic form for large x."
@inline function log_besselk1(x::Float64)
    if x < 20.0
        return log(besselk(1, x))
    else
        # K₁(x) ~ √(π/(2x)) e^{-x} (1 + 3/(8x) + ...)
        return -x + 0.5 * log(π / (2.0 * x)) + log1p(3.0 / (8.0 * x))
    end
end

# ---------------------------------------------------------------- moments

"First four cumulants (mean, variance, skewness, excess kurtosis) per unit time."
@inline function nig_cumulants(p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    m = μ + δ * β / γ
    v = δ * α * α / (γ * γ * γ)
    s = 3.0 * β / (α * sqrt(δ * γ))
    k = 3.0 * (1.0 + 4.0 * β * β / (α * α)) / (δ * γ)
    return m, v, s, k
end

@inline nig_mean(p::NIGParams) = p.μ + p.δ * p.β / γ_of(p.α, p.β)
@inline nig_var(p::NIGParams) = p.δ * p.α^2 / γ_of(p.α, p.β)^3

# ---------------------------------------------------------------- random sampling

"Inverse-Gaussian IG(μ, λ) (mean μ, shape λ) via the Michael-Schucany-Haas algorithm."
function ig_rand!(rng::AbstractRNG, out::AbstractVector{Float64}, μ::Float64, λ::Float64)
    @inbounds for i in eachindex(out)
        ν = randn(rng)
        y = ν * ν
        x = μ + (μ * μ * y) / (2λ) - (μ / (2λ)) * sqrt(4 * μ * λ * y + μ * μ * y * y)
        out[i] = rand(rng) <= μ / (μ + x) ? x : μ * μ / x
    end
    return out
end

"Sample n increments from NIG(α, β, δ, μ): X = μ + β V + √V W, V ~ IG_Bn(δ, γ)."
function nig_rand!(rng::AbstractRNG, out::AbstractVector{Float64}, p::NIGParams)
    α, β, δ, μ = p.α, p.β, p.δ, p.μ
    γ = γ_of(α, β)
    @inbounds for i in eachindex(out)
        # IG_Bn(δ, γ) = IG(mean = δ/γ, shape = δ²)
        ν = randn(rng); y = ν * ν
        μig = δ / γ; λ = δ * δ
        x = μig + (μig * μig * y) / (2λ) - (μig / (2λ)) * sqrt(4 * μig * λ * y + μig * μig * y * y)
        z = rand(rng) <= μig / (μig + x) ? x : μig * μig / x
        out[i] = μ + β * z + sqrt(z) * randn(rng)
    end
    return out
end
