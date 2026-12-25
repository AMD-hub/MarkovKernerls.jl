# kernels that only exist for the tests
struct TestMvBM <: AbstractExactMarkovKernel{Multivariate,Continuous}
    d::Int
end
transition(k::TestMvBM, t::Integer, x, s::Integer) =
    MvNormal(x, Diagonal(fill(float(s), k.d)))

struct StepOnlyBM <: AbstractMarkovKernel{Univariate,Continuous} end
transition(::StepOnlyBM, t::Integer, x) = Normal(x, 1.0)

# Monte Carlo check: the sample mean is within 5 standard errors of the law's mean
function sample_matches(d; n=100_000)
    y = rand(MersenneTwister(1), d, n)
    return abs(mean(y) - mean(d)) <= 5 * std(d) / sqrt(n)
end
