# Core numerical validation for the Hedging Jump Risk engine.
using HedgingJumpRisk
using Printf
using LinearAlgebra
using QuadGK

const HJR = HedgingJumpRisk

allok = Ref(true)
function check(name, ok)
    println(rpad(name, 52), ok ? "PASS" : "FAIL")
    allok[] &= ok
end

# ---------------- NIG parameterization ----------------
p = NIGParams(12.0, -4.5, 0.25, 0.20)   # μ large enough for a positive equity premium

check("nig_ce(0)=0", abs(HJR.nig_ce(0.0, p)) < 1e-12)
check("κ(1)=ψ(-i)", abs(HJR.nig_ce(-im, p) - HJR.nig_cgf(1.0, p)) < 1e-12)
m, v, s, k = HJR.nig_cumulants(p)
check("cumulant mean", abs(m - HJR.nig_mean(p)) < 1e-12)
check("cumulant var", abs(v - HJR.nig_var(p)) < 1e-12)

# density cross-check against Distributions.NormalInverseGaussian (μ, α, β, δ)
using Distributions
dnig = Distributions.NormalInverseGaussian(0.20, 12.0, -4.5, 0.25)
xs = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.3]
maxerr = maximum(abs.(HJR.nig_density.(xs, Ref(p)) .- pdf.(dnig, xs)))
check("density matches Distributions", maxerr < 1e-10)

# density integrates to 1 (adaptive quadrature)
dens_int = quadgk(x -> HJR.nig_density(x, p), -60.0, 60.0, rtol=1e-10)[1]
println("  density integral = ", dens_int)
check("density integrates to 1", abs(dens_int - 1.0) < 1e-8)

# ---------------- Esscher closed form vs martingale condition ----------------
r = 0.02; q = 0.0
θ = HJR.esscher_theta(p, r, q)
check("Esscher martingale", abs(HJR.nig_cgf(θ+1, p) - HJR.nig_cgf(θ, p) - (r-q)) < 1e-10)
βQ = p.β + θ
check("βQ feasible", βQ > -p.α && βQ < p.α - 1.0)

# ---------------- MMM ----------------
ψ, λ = HJR.mmm_market_price(p, r, q)
σJ2 = HJR.jump_variance(p)
check("σJ² formula", abs(σJ2 - (HJR.nig_cgf(2.0,p) - 2*HJR.nig_cgf(1.0,p))) < 1e-12)
κQ1 = HJR.mmm_ce_untrunc(-im, p, r, q)
check("MMM martingale ΨQ(-i)=r-q", abs(κQ1 - (r-q)) < 1e-9)
Mstar = HJR.mmm_truncation(p, r, q)
check("M* finite", isfinite(Mstar))
check("1-λ(e^{M*}-1)=0", abs(1 - λ*(exp(Mstar)-1)) < 1e-12)
check("density>0 below M*", 1 - λ*(exp(Mstar - 0.5) - 1) > 0)

tm = HJR.build_trunc_mmm(p, r, q)
κQ1t = HJR.trunc_mmm_ce(tm, -im, r, q)
check("truncated MMM martingale", abs(κQ1t - (r-q)) < 1e-7)

# ---------------- LRM weights vs direct adaptive quadrature ----------------
u = 3.0
J = HJR.nig_ce(u - im, p) - HJR.nig_ce(u, p) - HJR.nig_ce(-im, p)
Ic_ref = quadgk(z -> (cos(u*z)-1)*(exp(z)-1)*HJR.nig_levy_density(z, p), -40.0, 40.0, rtol=1e-9)[1]
Is_ref = quadgk(z -> sin(u*z)*(exp(z)-1)*HJR.nig_levy_density(z, p), -40.0, 40.0, rtol=1e-9)[1]
check("I_k^cos closed form", abs(real(J) - Ic_ref) < 1e-6)
check("I_k^sin closed form", abs(imag(J) - Is_ref) < 1e-6)

# ---------------- COS American vs LSM ----------------
S0 = 100.0; K = 100.0; T = 0.5
is_call = false
qparams = HJR.esscher_q_params(p, r, q)
psiQ(uu) = HJR.nig_ce(uu, qparams)
κ2, κ4 = HJR.nig_cumulants(qparams)
D = HJR.domain_halfwidth(T*κ2, T*κ4, 10.0)
N = 256
grid = HJR.COSGrid(N, -D, D, K, is_call)
cache = HJR.COSCache(N)
levels = [8, 16, 32, 64]
price_cos, Vf = HJR.american_price(psiQ, r, q, T, K, S0, is_call, grid, cache, levels)
println("  COS American put price = ", round(price_cos, digits=4))

price_lsm = HJR.lsm_american(p=qparams, r=r, q=q, T=T, K=K, S0=S0, is_call=is_call,
                             npath=100_000, nstep=100, seed=7)
println("  LSM American put price = ", round(price_lsm, digits=4))
check("COS vs LSM < 0.15", abs(price_cos - price_lsm) < 0.15)

# ---------------- hedge ratios sanity ----------------
# grid is built at the actual strike (grid.K = K = 100), so the coefficients are
# already dollar-denominated; pass K=1 so the hedge-ratio routines do not re-apply it.
y0 = log(S0/K)
Δ = HJR.tangent_delta(Vf, grid, y0, S0, 1.0)
ξ = HJR.lrm_ratio(Vf, grid, p, y0, S0, 1.0)
println("  tangent delta = ", round(Δ, digits=4), "   LRM ratio = ", round(ξ, digits=4))
check("put delta in [-1,0]", Δ <= 0.0 && Δ >= -1.0)
check("LRM ratio in [-1.2, 0]", ξ <= 0.0 && ξ >= -1.2)

# ---------------- zero-allocation check ----------------
grid2 = HJR.COSGrid(N, -D, D, K, is_call)
cache2 = HJR.COSCache(N)
HJR.bermudan_coeffs!(cache2, grid2, psiQ, r, q, T, 64, is_call)
alloc = @allocated HJR.bermudan_coeffs!(cache2, grid2, psiQ, r, q, T, 64, is_call)
println("  bermudan_coeffs! allocated bytes = ", alloc)
check("zero allocation", alloc == 0)

println("\n=== ALL CHECKS ", allok[] ? "PASSED" : "HAD FAILURES", " ===")
