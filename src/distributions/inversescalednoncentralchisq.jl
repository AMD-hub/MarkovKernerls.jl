# The distribution of `1 / (scale * NoncentralChisq(dof, noncentrality))`.

@doc raw"""
    InverseScaledNoncentralChisq(scale, dof, noncentrality)

Distribution of ``X = 1 / (cY)``, where `Y` follows a noncentral chi-squared
distribution with `dof` degrees of freedom and noncentrality parameter
`noncentrality`, and `c = scale > 0`. It is the exact transition law of the
[`ThreeHalves`](@ref) model.

The parameters must satisfy `scale > 0`, `dof > 0` and `noncentrality >= 0`.
The mean is finite if `dof > 2` and the variance if `dof > 4`.
"""
struct InverseScaledNoncentralChisq{T<:Real} <: ContinuousUnivariateDistribution
    scale::T
    dof::T
    noncentrality::T

    InverseScaledNoncentralChisq{T}(scale::T, dof::T, noncentrality::T) where {T<:Real} =
        new{T}(scale, dof, noncentrality)
end

function InverseScaledNoncentralChisq(scale::Real, dof::Real, noncentrality::Real;
                                      check_args::Bool=true)
    @check_args(InverseScaledNoncentralChisq,
        (scale, isfinite(scale) && scale > 0),
        (dof, isfinite(dof) && dof > 0),
        (noncentrality, isfinite(noncentrality) && noncentrality >= 0),
    )
    p = promote(float(scale), float(dof), float(noncentrality))
    return InverseScaledNoncentralChisq{eltype(p)}(p...)
end

Distributions.@distr_support InverseScaledNoncentralChisq 0.0 Inf

params(d::InverseScaledNoncentralChisq) = (d.scale, d.dof, d.noncentrality)
partype(::InverseScaledNoncentralChisq{T}) where {T<:Real} = T

# Y = 1 / (scale * X)
_base_distribution(d::InverseScaledNoncentralChisq) =
    NoncentralChisq(d.dof, d.noncentrality; check_args=false)
_tobase(d::InverseScaledNoncentralChisq, x) = inv(d.scale * x)

#### Statistics
# Y is a Poisson(λ/2) mixture of chi-squared laws with m = dof + 2k degrees of freedom,
# for which E[1/Y] = 1/(m - 2) and Var[1/Y] = 2 / ((m - 2)^2 (m - 4))

function mean(d::InverseScaledNoncentralChisq)
    d.dof > 2 || return oftype(d.scale, Inf)
    return _poissonmean(k -> inv(d.dof + 2k - 2), d.noncentrality / 2) / d.scale
end

function var(d::InverseScaledNoncentralChisq)
    d.dof > 4 || return oftype(d.scale, d.dof > 2 ? Inf : NaN)
    μ = d.noncentrality / 2
    m(k) = d.dof + 2k
    center = _poissonmean(k -> inv(m(k) - 2), μ)
    spread = _poissonmean(μ) do k
        2 / ((m(k) - 2)^2 * (m(k) - 4)) + abs2(inv(m(k) - 2) - center)
    end
    return spread / d.scale^2
end

#### Evaluation

function logpdf(d::InverseScaledNoncentralChisq, x::Real)
    (x > 0 && isfinite(x)) || return isnan(x) ? float(x) : -Inf
    return logpdf(_base_distribution(d), _tobase(d, x)) - log(d.scale) - 2 * log(x)
end
pdf(d::InverseScaledNoncentralChisq, x::Real) = exp(logpdf(d, x))

# X = 1/(cY) is decreasing in Y, so the two tails swap
cdf(d::InverseScaledNoncentralChisq, x::Real) =
    x <= 0 ? zero(d.scale) : _ncx2ccdf(_base_distribution(d), _tobase(d, x))
ccdf(d::InverseScaledNoncentralChisq, x::Real) =
    x <= 0 ? one(d.scale) : _ncx2cdf(_base_distribution(d), _tobase(d, x))
logcdf(d::InverseScaledNoncentralChisq, x::Real) =
    x <= 0 ? oftype(d.scale, -Inf) : _ncx2logccdf(_base_distribution(d), _tobase(d, x))
logccdf(d::InverseScaledNoncentralChisq, x::Real) =
    x <= 0 ? zero(d.scale) : _ncx2logcdf(_base_distribution(d), _tobase(d, x))

quantile(d::InverseScaledNoncentralChisq, q::Real) =
    inv(d.scale * _ncx2cquantile(_base_distribution(d), q))
cquantile(d::InverseScaledNoncentralChisq, q::Real) =
    inv(d.scale * _ncx2quantile(_base_distribution(d), q))
invlogcdf(d::InverseScaledNoncentralChisq, lq::Real) =
    inv(d.scale * _ncx2invlogccdf(_base_distribution(d), lq))
invlogccdf(d::InverseScaledNoncentralChisq, lq::Real) =
    inv(d.scale * _ncx2invlogcdf(_base_distribution(d), lq))

#### Sampling

rand(rng::AbstractRNG, d::InverseScaledNoncentralChisq) =
    inv(d.scale * rand(rng, _base_distribution(d)))
