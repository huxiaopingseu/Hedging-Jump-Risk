module HedgingJumpRisk

using SpecialFunctions: besselk, erfc, erf
using LinearAlgebra
using Statistics
using Printf
using Random

export NIGParams, nig_ce, nig_cgf, nig_cf, nig_mgf, nig_levy_density,
       nig_logpdf, nig_density, nig_cumulants, nig_mean, nig_var, γ_of, nig_c4,
       nig_rand!, ig_rand!, log_besselk1, validate_params,
       jump_variance, mmm_market_price, mmm_truncation, mmm_ce_untrunc,
       build_trunc_mmm, trunc_mmm_ce, esscher_theta, esscher_q_params,
       gausslegendre_nodes_weights, Measure, EsscherMeasure, MMMMeasure, q_psi, TruncMMM,
       COSGrid, COSCache, terminal_coeffs!, bermudan_coeffs!, eval_cos, tangent_delta,
       lrm_ratio, richardson, american_price, lsm_american, cumulants_from_psi,
       domain_halfwidth,
       OptionQuote, bs_price, bs_vega, bs_implied_vol, nig_mle, nig_theta_to_params,
       nig_nll, price_cross_section, vega_rmse, safe_vega_rmse, calibrate_joint,
       calibrate_q_only,
       bs_psi, HedgeModel, BSModel, NIGPureQModel, NIGLRMQModel, NIGPQModel,
       hedge_ratio, simulate_paths, run_backtest, hedging_metrics, dm_test

include("NIG.jl")
include("Measures.jl")
include("COS.jl")
include("Calibration.jl")
include("Backtest.jl")

end # module
