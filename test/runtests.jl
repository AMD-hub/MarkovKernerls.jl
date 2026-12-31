using MarkovKernels
using Distributions
using LinearAlgebra
using Optim
using Random
using Test

import MarkovKernels: transition

include("testutils.jl")

const tests = [
    "aqua",
    "transition",
    "forwardlaw",
    "distributions/shiftedpoisson",
    "distributions/noncentralchisq",
    "distributions/scalednoncentralchisq",
    "distributions/inversescalednoncentralchisq",
    "distributions/scalednoncentralchi",
    "models/brownian_motion",
    "models/geometric_brownian_motion",
    "models/ornstein_uhlenbeck",
    "models/cir",
    "models/three_halves",
    "models/radial_ornstein_uhlenbeck",
    "models/poisson_counting_process",
    "models/finite_state_markov_chain",
    "models/continuous_time_markov_chain",
    "models/chains",
    "equality",
    "estimation",
    "closedform",
    "diagnostics",
    "inference",
    "gaps",
    "checks",
    "comparison",
    "show",
]

@testset "MarkovKernels" begin
    for t in tests
        include("$t.jl")
    end
end
