# The distribution of `offset + Poisson(rate)`, following
# src/univariate/discrete/poisson.jl of Distributions.jl.

"""
    ShiftedPoisson(offset, rate)

A *shifted Poisson distribution* is the distribution of `offset + Y`, where `Y` is
`Poisson` with the given `rate`. It describes the destination count, rather than
only the increment.

```math
P(X = k) = \\frac{\\lambda^{k - m}}{(k - m)!} e^{-\\lambda}, \\quad \\text{ for } k = m, m+1, m+2, \\ldots,
```

where ``m`` is the `offset` and ``\\lambda`` the `rate`.

```julia
ShiftedPoisson(m, λ)    # shifted Poisson distribution with offset m and rate λ

params(d)               # Get the parameters, i.e. (m, λ)
rate(d)                 # Get the rate λ
minimum(d)              # Get the offset m
mean(d)                 # Get the mean, i.e. m + λ
var(d)                  # Get the variance, i.e. λ
```

The offset must be a nonnegative integer and the rate finite and nonnegative. With
`rate == 0` the distribution is a point mass at `offset`.

See also `offset + Poisson(rate)`, which builds the equivalent (generic) `AffineDistribution`.
"""
struct ShiftedPoisson{T<:Real} <: DiscreteUnivariateDistribution
    offset::Int          # concrete type: the compiler knows the layout
    rate::T

    ShiftedPoisson{T}(offset::Integer, rate::Real) where {T<:Real} = new{T}(offset, rate)
end

function ShiftedPoisson(offset::Integer, rate::Real; check_args::Bool=true)
    if check_args
        offset >= 0 ||
            throw(DomainError(offset, "ShiftedPoisson: the condition offset >= 0 is not satisfied."))
        (isfinite(rate) && rate >= zero(rate)) ||
            throw(DomainError(rate, "ShiftedPoisson: the condition isfinite(rate) && rate >= zero(rate) is not satisfied."))
    end
    return ShiftedPoisson{typeof(rate)}(offset, rate)
end

ShiftedPoisson(offset::Integer, rate::Integer; check_args::Bool=true) =
    ShiftedPoisson(offset, float(rate); check_args=check_args)

# The distribution of the increment `Y`; every numerical routine is delegated to it.
_poisson(d::ShiftedPoisson) = Poisson(d.rate; check_args=false)

### Support
minimum(d::ShiftedPoisson) = d.offset
maximum(d::ShiftedPoisson) = iszero(d.rate) ? d.offset : Inf

#### Conversions
Base.convert(::Type{ShiftedPoisson{T}}, d::ShiftedPoisson) where {T<:Real} =
    ShiftedPoisson{T}(d.offset, T(d.rate))
Base.convert(::Type{ShiftedPoisson{T}}, d::ShiftedPoisson{T}) where {T<:Real} = d

### Parameters
@static if isdefined(Distributions, :namedparams)
    Distributions.namedparams(d::ShiftedPoisson) = (; d.offset, d.rate)
else
    Distributions.params(d::ShiftedPoisson) = (d.offset, d.rate)
end
partype(::ShiftedPoisson{T}) where {T} = T

rate(d::ShiftedPoisson) = d.rate

### Statistics

mean(d::ShiftedPoisson) = d.offset + d.rate
var(d::ShiftedPoisson) = d.rate

# skewness, (excess) kurtosis and entropy are invariant under a shift
skewness(d::ShiftedPoisson) = skewness(_poisson(d))
kurtosis(d::ShiftedPoisson) = kurtosis(_poisson(d))
entropy(d::ShiftedPoisson) = entropy(_poisson(d))
mode(d::ShiftedPoisson) = d.offset + mode(_poisson(d))

function modes(d::ShiftedPoisson)
    # a point mass has a single mode
    iszero(d.rate) && return [d.offset]
    return d.offset .+ modes(_poisson(d))
end

### Evaluation
pdf(d::ShiftedPoisson, x::Real) =
    insupport(d, x) ? pdf(_poisson(d), x - d.offset) : zero(partype(d))

logpdf(d::ShiftedPoisson, x::Real) =
    insupport(d, x) ? logpdf(_poisson(d), x - d.offset) : log(zero(partype(d)))

# Discrete distributions implement the cdf-family on `Int`; the generic `*_int` helpers
# then take care of non-integer arguments, `NaN` and `±Inf`.
function cdf(d::ShiftedPoisson, x::Int)
    x < d.offset && return zero(partype(d))
    return cdf(_poisson(d), x - d.offset)
end
cdf(d::ShiftedPoisson, x::Real) = cdf_int(d, x)

function ccdf(d::ShiftedPoisson, x::Int)
    x < d.offset && return one(partype(d))
    return ccdf(_poisson(d), x - d.offset)
end
ccdf(d::ShiftedPoisson, x::Real) = ccdf_int(d, x)

function logcdf(d::ShiftedPoisson, x::Int)
    x < d.offset && return log(zero(partype(d)))
    return logcdf(_poisson(d), x - d.offset)
end
logcdf(d::ShiftedPoisson, x::Real) = logcdf_int(d, x)

function logccdf(d::ShiftedPoisson, x::Int)
    x < d.offset && return zero(partype(d))
    return logccdf(_poisson(d), x - d.offset)
end
logccdf(d::ShiftedPoisson, x::Real) = logccdf_int(d, x)

quantile(d::ShiftedPoisson, q::Real) = d.offset + quantile(_poisson(d), q)
cquantile(d::ShiftedPoisson, q::Real) = d.offset + cquantile(_poisson(d), q)
invlogcdf(d::ShiftedPoisson, lq::Real) = d.offset + invlogcdf(_poisson(d), lq)
invlogccdf(d::ShiftedPoisson, lq::Real) = d.offset + invlogccdf(_poisson(d), lq)

mgf(d::ShiftedPoisson, t::Real) = exp(d.offset * t) * mgf(_poisson(d), t)
cgf(d::ShiftedPoisson, t) = d.offset * t + cgf(_poisson(d), t)
cf(d::ShiftedPoisson, t::Real) = cis(d.offset * t) * cf(_poisson(d), t)

## samplers

# Wraps the sampler of the underlying Poisson (which depends on the rate and may
# precompute tables), so that batch sampling builds it only once.
struct ShiftedPoissonSampler{S<:Sampleable{Univariate,Discrete}} <: Sampleable{Univariate,Discrete}
    offset::Int
    base::S
end

rand(rng::AbstractRNG, s::ShiftedPoissonSampler) = s.offset + rand(rng, s.base)

sampler(d::ShiftedPoisson) = ShiftedPoissonSampler(d.offset, sampler(_poisson(d)))

rand(rng::AbstractRNG, d::ShiftedPoisson) = rand(rng, sampler(d))
