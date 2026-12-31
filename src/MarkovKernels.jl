"""
    MarkovKernels

Markov kernels on top of Distributions.jl: a kernel returns the conditional law of
the next state as a distribution, and `ForwardLaw` samples states and trajectories.
"""
module MarkovKernels

using Distributions
using Distributions: @check_args, cdf_int, ccdf_int, logcdf_int, logccdf_int
using LinearAlgebra: Symmetric, cholesky, issuccess, dot, I, diagind
using Logging: NullLogger, with_logger
using Printf: @sprintf
using Random: AbstractRNG, default_rng
using StatsBase: CoefTable

# every function we add methods to is imported here, once
import Base: ==, isequal, hash, minimum, maximum, rand, show
import Distributions: _rand!, sampler, params, partype, rate,
    pdf, logpdf, cdf, ccdf, logcdf, logccdf,
    quantile, cquantile, invlogcdf, invlogccdf,
    mean, var, skewness, kurtosis, entropy, mode, modes, mgf, cgf, cf,
    fit, fit_mle, loglikelihood
import StatsAPI: aic, aicc, bic, coef, coefnames, coeftable, confint, dof, nobs,
    stderror, vcov

export AbstractMarkovKernel, AbstractExactMarkovKernel,
    transition, transition_pdf, transition_logpdf,
    ForwardLaw,
    # estimation (`fit_mle` needs `using Optim`)
    fit, fit_mle, loglikelihood, profile_interval,
    # inference on a fitted model
    fit_summary, FitSummary, coef, coefnames, coeftable, confint, stderror, vcov,
    aic, aicc, bic, dof, nobs,
    # model comparison
    compare_models, ModelComparison,
    # model checking
    pit, pit_test, PITTest, mean_reversion_test,
    # models
    BrownianMotion, GeometricBrownianMotion, OrnsteinUhlenbeck, CIR,
    ThreeHalves, RadialOrnsteinUhlenbeck,
    PoissonCountingProcess, FiniteStateMarkovChain, ContinuousTimeMarkovChain,
    transition_matrix, nstates, transition_probabilities, generator,
    # distributions used as transition laws
    ShiftedPoisson, ScaledNoncentralChisq, InverseScaledNoncentralChisq,
    ScaledNoncentralChi

include("utils.jl")
include("common.jl")
include("transition.jl")
include("forwardlaw.jl")
include("estimation.jl")
include("diagnostics.jl")

include("distributions/shiftedpoisson.jl")
include("distributions/noncentralchisq.jl")
include("distributions/scalednoncentralchisq.jl")
include("distributions/inversescalednoncentralchisq.jl")
include("distributions/scalednoncentralchi.jl")

include("models/diffusion/geometric_brownian_motion.jl")
include("models/diffusion/ornstein_uhlenbeck.jl")
include("models/diffusion/brownian_motion.jl")
include("models/diffusion/cir.jl")
include("models/diffusion/three_halves.jl")
include("models/diffusion/radial_ornstein_uhlenbeck.jl")
include("models/discrete/poisson_counting_process.jl")
include("models/discrete/finite_state_markov_chain.jl")
include("models/discrete/continuous_time_markov_chain.jl")
include("models/discrete/chains.jl")     # shared by the two finite-state chains
include("models/checks.jl")

include("inference.jl")      # after the models: methods specific to the chains
include("comparison.jl")
include("show.jl")

end # module
