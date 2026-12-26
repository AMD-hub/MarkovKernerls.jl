# The distribution of `scale * NoncentralChisq(dof, noncentrality)`.

"""
    ScaledNoncentralChisq(scale, dof, noncentrality)

Distribution of ``X = cY``, where `Y` follows a noncentral chi-squared
distribution with `dof` degrees of freedom and noncentrality parameter
`noncentrality`, and `c = scale > 0`.

This distribution is used as the exact transition law of the CIR process.

```julia
ScaledNoncentralChisq(c, ν, λ)
```

The parameters must satisfy `scale > 0`, `dof > 0`, and
`noncentrality ≥ 0`.
"""
struct ScaledNoncentralChisq{T<:Real} <: ContinuousUnivariateDistribution
    scale::T
    dof::T
    noncentrality::T

    ScaledNoncentralChisq{T}(scale::T, dof::T, noncentrality::T) where {T<:Real} =
        new{T}(scale, dof, noncentrality)
end

function ScaledNoncentralChisq(
    scale::T,
    dof::T,
    noncentrality::T;
    check_args::Bool=true,
) where {T<:Real}
    @check_args(
        ScaledNoncentralChisq,
        (scale, isfinite(scale) && scale > zero(scale)),
        (dof, isfinite(dof) && dof > zero(dof)),
        (
            noncentrality,
            isfinite(noncentrality) && noncentrality >= zero(noncentrality),
        ),
    )
    return ScaledNoncentralChisq{T}(scale, dof, noncentrality)
end

ScaledNoncentralChisq(
    scale::Real,
    dof::Real,
    noncentrality::Real;
    check_args::Bool=true,
) = ScaledNoncentralChisq(
    promote(scale, dof, noncentrality)...;
    check_args=check_args,
)

ScaledNoncentralChisq(
    scale::Integer,
    dof::Integer,
    noncentrality::Integer;
    check_args::Bool=true,
) = ScaledNoncentralChisq(
    float(scale),
    float(dof),
    float(noncentrality);
    check_args=check_args,
)

Distributions.@distr_support ScaledNoncentralChisq 0.0 Inf

#### Conversions

function Base.convert(
    ::Type{ScaledNoncentralChisq{T}},
    scale::S,
    dof::S,
    noncentrality::S,
) where {T<:Real,S<:Real}
    return ScaledNoncentralChisq(T(scale), T(dof), T(noncentrality))
end

function Base.convert(
    ::Type{ScaledNoncentralChisq{T}},
    d::ScaledNoncentralChisq,
) where {T<:Real}
    return ScaledNoncentralChisq{T}(T(d.scale), T(d.dof), T(d.noncentrality))
end

Base.convert(
    ::Type{ScaledNoncentralChisq{T}},
    d::ScaledNoncentralChisq{T},
) where {T<:Real} = d

#### Parameters

@static if isdefined(Distributions, :namedparams)
    Distributions.namedparams(d::ScaledNoncentralChisq) =
        (; d.scale, d.dof, d.noncentrality)
else
    params(d::ScaledNoncentralChisq) = (d.scale, d.dof, d.noncentrality)
end

@inline partype(::ScaledNoncentralChisq{T}) where {T<:Real} = T

#### Statistics

mean(d::ScaledNoncentralChisq) = d.scale * (d.dof + d.noncentrality)

var(d::ScaledNoncentralChisq) =
    2 * d.scale^2 * (d.dof + 2 * d.noncentrality)

function skewness(d::ScaledNoncentralChisq)
    return skewness(_base_distribution(d))
end

function kurtosis(d::ScaledNoncentralChisq)
    return kurtosis(_base_distribution(d))
end

function mgf(d::ScaledNoncentralChisq, t::Real)
    return mgf(_base_distribution(d), d.scale * t)
end

function cgf(d::ScaledNoncentralChisq, t)
    return cgf(_base_distribution(d), d.scale * t)
end

function cf(d::ScaledNoncentralChisq, t::Real)
    return cf(_base_distribution(d), d.scale * t)
end

#### Evaluation

@inline function _base_distribution(d::ScaledNoncentralChisq)
    return NoncentralChisq(d.dof, d.noncentrality; check_args=false)
end

function pdf(d::ScaledNoncentralChisq, x::Real)
    insupport(d, x) || return zero(partype(d))
    return pdf(_base_distribution(d), x / d.scale) / d.scale
end

function logpdf(d::ScaledNoncentralChisq, x::Real)
    insupport(d, x) || return log(zero(partype(d)))
    return logpdf(_base_distribution(d), x / d.scale) - log(d.scale)
end

cdf(d::ScaledNoncentralChisq, x::Real) =
    _ncx2cdf(_base_distribution(d), x / d.scale)

ccdf(d::ScaledNoncentralChisq, x::Real) =
    _ncx2ccdf(_base_distribution(d), x / d.scale)

logcdf(d::ScaledNoncentralChisq, x::Real) =
    _ncx2logcdf(_base_distribution(d), x / d.scale)

logccdf(d::ScaledNoncentralChisq, x::Real) =
    _ncx2logccdf(_base_distribution(d), x / d.scale)

quantile(d::ScaledNoncentralChisq, q::Real) =
    d.scale * _ncx2quantile(_base_distribution(d), q)

cquantile(d::ScaledNoncentralChisq, q::Real) =
    d.scale * _ncx2cquantile(_base_distribution(d), q)

invlogcdf(d::ScaledNoncentralChisq, lq::Real) =
    d.scale * _ncx2invlogcdf(_base_distribution(d), lq)

invlogccdf(d::ScaledNoncentralChisq, lq::Real) =
    d.scale * _ncx2invlogccdf(_base_distribution(d), lq)

#### Sampling

function rand(rng::AbstractRNG, d::ScaledNoncentralChisq)
    return d.scale * rand(rng, _base_distribution(d))
end
