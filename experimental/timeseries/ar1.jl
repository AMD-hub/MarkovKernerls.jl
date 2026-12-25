"""
    AR1(phi, sigma; c=0.0)

First-order autoregression with Gaussian innovations:

    X[t+1] = c + phi * X[t] + e[t+1],      e ~ Normal(0, sigma).

The exact `s`-step law is Normal with

    mean = phi^s * x + c * (1 + phi + ... + phi^(s-1))
    var  = sigma^2 * (1 + phi^2 + ... + phi^(2(s-1))).

`|phi| >= 1` is allowed (`phi = 1` is a random walk); only `stationary` needs `|phi| < 1`.
"""
struct AR1{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    phi::T
    sigma::T
    c::T

    AR1{T}(phi, sigma, c) where {T<:Real} = new{T}(phi, sigma, c)
end

function AR1(phi::Real, sigma::Real; c::Real=0.0, check_args::Bool=true)
    @check_args(AR1,
        (phi, isfinite(phi)),
        (sigma, isfinite(sigma) && sigma > 0),
        (c, isfinite(c)),
    )
    p = promote(float(phi), float(sigma), float(c))
    return AR1{eltype(p)}(p...)
end

params(k::AR1) = (k.phi, k.sigma, k.c)
partype(::AR1{T}) where {T} = T

# 1 + r + ... + r^(s-1)
_geomsum(r, s) = isone(r) ? s * r : (1 - r^s) / (1 - r)

function transition(k::AR1, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    m = k.phi^s * x + k.c * _geomsum(k.phi, s)
    v = k.sigma^2 * _geomsum(k.phi^2, s)
    return Normal(m, sqrt(v))
end

isstationary(k::AR1) = abs(k.phi) < UNIT_ROOT

"""The stationary (long-run) law of an `AR1`."""
function stationary(k::AR1)
    isstationary(k) || throw(ArgumentError("no stationary law when |phi| ≥ 1"))
    return Normal(k.c / (1 - k.phi), k.sigma / sqrt(1 - k.phi^2))
end
