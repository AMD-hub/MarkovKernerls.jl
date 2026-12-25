@doc raw"""
    GeometricBrownianMotion(; mu=0.0, sigma=1.0, dt=1.0)
    GeometricBrownianMotion(mu, sigma; dt=1.0)

Geometric Brownian motion `dS = mu*S*dt + sigma*S*dW`, observed every `dt`.
For `S[t] = x > 0` and `h = s*dt`, the exact `s`-step law is

```math
S_{t+s} \mid S_t = x \sim \mathrm{LogNormal}\left(\log x + \left(\mu - \frac{\sigma^2}{2}\right) h,\ \sigma^2 h\right)
```
"""
struct GeometricBrownianMotion{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    mu::T
    sigma::T
    dt::T

    GeometricBrownianMotion{T}(mu, sigma, dt) where {T<:Real} = new{T}(mu, sigma, dt)
end

function GeometricBrownianMotion(mu::Real, sigma::Real; dt::Real=1.0, check_args::Bool=true)
    @check_args(GeometricBrownianMotion,
        (mu, isfinite(mu)),
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(mu), float(sigma), float(dt))
    return GeometricBrownianMotion{eltype(p)}(p...)
end

GeometricBrownianMotion(; mu::Real=0.0, sigma::Real=1.0, kwargs...) =
    GeometricBrownianMotion(mu, sigma; kwargs...)

params(k::GeometricBrownianMotion) = (k.mu, k.sigma, k.dt)
partype(::GeometricBrownianMotion{T}) where {T} = T

function transition(k::GeometricBrownianMotion, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    x > 0 || throw(DomainError(x, "GeometricBrownianMotion: the state must be positive."))
    h = s * k.dt
    return LogNormal(log(x) + (k.mu - k.sigma^2 / 2) * h, k.sigma * sqrt(h))
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:GeometricBrownianMotion}) = (mu=:real, sigma=:positive)
rebuild(k::GeometricBrownianMotion, p) = GeometricBrownianMotion(p.mu, p.sigma; dt=k.dt)

function initial_model(::Type{<:GeometricBrownianMotion}, paths; dt::Real=1.0)
    returns = log.(_following(paths)) .- log.(_previous(paths))
    sigma = max(sqrt(mean(abs2, returns .- mean(returns)) / dt), 1e-8)
    return GeometricBrownianMotion(mean(returns) / dt + sigma^2 / 2, sigma; dt)
end
