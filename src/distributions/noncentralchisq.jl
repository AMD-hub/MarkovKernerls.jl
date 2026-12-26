# Distribution and quantile functions of the noncentral chi-squared law, shared by the
# distributions that are transformations of it.
#
# Rmath evaluates them by series expansions that stop converging when the noncentrality is
# large: its quantile search warns from about 3e4 on and returns wrong values from about
# 2e5 on, and its cdf is wrong from about 2e6 on. Above `_SANKARAN_ABOVE` we use Sankaran's
# approximation, under which `(x / s)^h` is close to normal. Its error decreases as the
# noncentrality grows. At the threshold, the relative error of a tail probability is below
# 1e-5 four standard deviations out, and below 2e-5 six standard deviations out.
# Densities are accurate for any noncentrality and keep using Rmath.

const _SANKARAN_ABOVE = 2.0e4

# `(x / s)^h` is approximately Normal(c, d^2)
function _sankaran(d::NoncentralChisq)
    ν, λ = d.ν, d.λ
    s = ν + λ
    t = ν + 2λ
    h = 1 - 2 * s * (ν + 3λ) / (3 * t^2)
    p = t / s^2
    m = (h - 1) * (1 - 3h)
    c = 1 + h * p * (h - 1 - (2 - h) * m * p / 2)
    sd = h * sqrt(2p) * (1 + m * p / 2)
    return (; s, h, c, d=sd)
end

# the standard normal value that corresponds to `x`, and back
function _sankaran_z(d::NoncentralChisq, x::Real)
    (; s, h, c, d) = _sankaran(d)
    return ((x / s)^h - c) / d
end

function _sankaran_x(dist::NoncentralChisq, z::Real)
    (; s, h, c, d) = _sankaran(dist)
    return s * max(c + d * z, 0)^(1 / h)
end

_approximate(d::NoncentralChisq) = d.λ > _SANKARAN_ABOVE

# standard normal quantiles; `NaN` for an impossible probability, as with Rmath
_normquantile(q) = 0 <= q <= 1 ? quantile(Normal(), q) : NaN
_normcquantile(q) = 0 <= q <= 1 ? cquantile(Normal(), q) : NaN
_norminvlogcdf(lq) = lq <= 0 ? invlogcdf(Normal(), lq) : NaN
_norminvlogccdf(lq) = lq <= 0 ? invlogccdf(Normal(), lq) : NaN

function _ncx2cdf(d::NoncentralChisq, x::Real)
    _approximate(d) || return cdf(d, x)
    return x <= 0 ? 0.0 : cdf(Normal(), _sankaran_z(d, x))
end

function _ncx2ccdf(d::NoncentralChisq, x::Real)
    _approximate(d) || return ccdf(d, x)
    return x <= 0 ? 1.0 : ccdf(Normal(), _sankaran_z(d, x))
end

function _ncx2logcdf(d::NoncentralChisq, x::Real)
    _approximate(d) || return logcdf(d, x)
    return x <= 0 ? -Inf : logcdf(Normal(), _sankaran_z(d, x))
end

function _ncx2logccdf(d::NoncentralChisq, x::Real)
    _approximate(d) || return logccdf(d, x)
    return x <= 0 ? 0.0 : logccdf(Normal(), _sankaran_z(d, x))
end

_ncx2quantile(d::NoncentralChisq, q::Real) =
    _approximate(d) ? _sankaran_x(d, _normquantile(q)) : quantile(d, q)

_ncx2cquantile(d::NoncentralChisq, q::Real) =
    _approximate(d) ? _sankaran_x(d, _normcquantile(q)) : cquantile(d, q)

_ncx2invlogcdf(d::NoncentralChisq, lq::Real) =
    _approximate(d) ? _sankaran_x(d, _norminvlogcdf(lq)) : invlogcdf(d, lq)

_ncx2invlogccdf(d::NoncentralChisq, lq::Real) =
    _approximate(d) ? _sankaran_x(d, _norminvlogccdf(lq)) : invlogccdf(d, lq)
