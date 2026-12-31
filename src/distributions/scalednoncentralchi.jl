# The distribution of `scale * sqrt(NoncentralChisq(dof, noncentrality))`.

@doc raw"""
    ScaledNoncentralChi(scale, dof, noncentrality)

Distribution of ``X = c\sqrt{Y}``, where `Y` follows a noncentral chi-squared
distribution with `dof` degrees of freedom and noncentrality parameter
`noncentrality`, and `c = scale > 0`. It is the exact transition law of the
[`RadialOrnsteinUhlenbeck`](@ref) model.

The parameters must satisfy `scale > 0`, `dof > 0` and `noncentrality >= 0`.
"""
struct ScaledNoncentralChi{T<:Real} <: ContinuousUnivariateDistribution
    scale::T
    dof::T
    noncentrality::T

    ScaledNoncentralChi{T}(scale::T, dof::T, noncentrality::T) where {T<:Real} =
        new{T}(scale, dof, noncentrality)
end

function ScaledNoncentralChi(scale::Real, dof::Real, noncentrality::Real;
                             check_args::Bool=true)
    @check_args(ScaledNoncentralChi,
        (scale, isfinite(scale) && scale > 0),
        (dof, isfinite(dof) && dof > 0),
        (noncentrality, isfinite(noncentrality) && noncentrality >= 0),
    )
    p = promote(float(scale), float(dof), float(noncentrality))
    return ScaledNoncentralChi{eltype(p)}(p...)
end

Distributions.@distr_support ScaledNoncentralChi 0.0 Inf

params(d::ScaledNoncentralChi) = (d.scale, d.dof, d.noncentrality)
partype(::ScaledNoncentralChi{T}) where {T<:Real} = T

# Y = (X / scale)^2
_base_distribution(d::ScaledNoncentralChi) =
    NoncentralChisq(d.dof, d.noncentrality; check_args=false)
_tobase(d::ScaledNoncentralChi, x) = abs2(x / d.scale)

#### Statistics
# sqrt(Y) is a Poisson(λ/2) mixture of chi laws with m = dof + 2k degrees of freedom. The
# variance is summed over the mixture: `E[Y] - E[sqrt(Y)]^2` loses all its digits when the
# noncentrality is large.

# mean and variance of a chi law, by their expansions in 1/m when m is large
_chimean(m) = m < 200 ? mean(Chi(m; check_args=false)) :
    sqrt(m) * evalpoly(inv(m), (1, -1/4, 1/32, 5/128, -21/2048))
_chivar(m) = m < 200 ? m - abs2(_chimean(m)) : evalpoly(inv(m), (1/2, -1/8, -1/16, 5/128))

mean(d::ScaledNoncentralChi) =
    d.scale * _poissonmean(k -> _chimean(d.dof + 2k), d.noncentrality / 2)

function var(d::ScaledNoncentralChi)
    μ = d.noncentrality / 2
    center = _poissonmean(k -> _chimean(d.dof + 2k), μ)
    return d.scale^2 * _poissonmean(μ) do k
        m = d.dof + 2k
        _chivar(m) + abs2(_chimean(m) - center)
    end
end

#### Evaluation

function logpdf(d::ScaledNoncentralChi, x::Real)
    (x >= 0 && isfinite(x)) || return isnan(x) ? float(x) : -Inf
    if iszero(x)      # the density at 0 depends on the number of degrees of freedom
        d.dof > 1 && return oftype(d.scale, -Inf)
        d.dof < 1 && return oftype(d.scale, Inf)
        return log(2 / π) / 2 - d.noncentrality / 2 - log(d.scale)
    end
    return logpdf(_base_distribution(d), _tobase(d, x)) + log(2 * x) - 2 * log(d.scale)
end
pdf(d::ScaledNoncentralChi, x::Real) = exp(logpdf(d, x))

cdf(d::ScaledNoncentralChi, x::Real) =
    x <= 0 ? zero(d.scale) : _ncx2cdf(_base_distribution(d), _tobase(d, x))
ccdf(d::ScaledNoncentralChi, x::Real) =
    x <= 0 ? one(d.scale) : _ncx2ccdf(_base_distribution(d), _tobase(d, x))
logcdf(d::ScaledNoncentralChi, x::Real) =
    x <= 0 ? oftype(d.scale, -Inf) : _ncx2logcdf(_base_distribution(d), _tobase(d, x))
logccdf(d::ScaledNoncentralChi, x::Real) =
    x <= 0 ? zero(d.scale) : _ncx2logccdf(_base_distribution(d), _tobase(d, x))

quantile(d::ScaledNoncentralChi, q::Real) =
    d.scale * sqrt(_ncx2quantile(_base_distribution(d), q))
cquantile(d::ScaledNoncentralChi, q::Real) =
    d.scale * sqrt(_ncx2cquantile(_base_distribution(d), q))
invlogcdf(d::ScaledNoncentralChi, lq::Real) =
    d.scale * sqrt(_ncx2invlogcdf(_base_distribution(d), lq))
invlogccdf(d::ScaledNoncentralChi, lq::Real) =
    d.scale * sqrt(_ncx2invlogccdf(_base_distribution(d), lq))

#### Sampling

rand(rng::AbstractRNG, d::ScaledNoncentralChi) =
    d.scale * sqrt(rand(rng, _base_distribution(d)))
