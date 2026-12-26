@doc raw"""
    BrownianMotion(; sigma=1.0, dt=1.0)
    BrownianMotion(sigma; dt=1.0)

Scaled Brownian motion observed at times `t_n = n * dt`. The exact `s`-step law is

```math
X_{t+s} \mid X_t = x \sim \mathcal{N}\left(x,\ \sigma^2 s \Delta t\right)
```
"""
struct BrownianMotion{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    sigma::T
    dt::T

    BrownianMotion{T}(sigma, dt) where {T<:Real} = new{T}(sigma, dt)
end

function BrownianMotion(sigma::Real; dt::Real=1.0, check_args::Bool=true)
    @check_args(BrownianMotion,
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(sigma), float(dt))
    return BrownianMotion{eltype(p)}(p...)
end

BrownianMotion(; sigma::Real=1.0, kwargs...) = BrownianMotion(sigma; kwargs...)

params(k::BrownianMotion) = (k.sigma, k.dt)
partype(::BrownianMotion{T}) where {T} = T

function transition(k::BrownianMotion, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    return Normal(x, k.sigma * sqrt(s * k.dt))
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:BrownianMotion}) = (sigma=:positive,)
rebuild(k::BrownianMotion, p) = BrownianMotion(p.sigma; dt=k.dt)

function initial_model(::Type{<:BrownianMotion}, paths; dt::Real=1.0)
    steps = _following(paths) .- _previous(paths)
    return BrownianMotion(max(sqrt(mean(abs2, steps) / dt), 1e-8); dt)
end

# the mean squared increment per unit of time
function _closedform(k::BrownianMotion, data, fixed)
    isempty(fixed) || return nothing
    x, y, s = _observed(data)
    v = mean(abs2.(y .- x) ./ (s .* k.dt))
    return _positive(v) ? BrownianMotion(sqrt(v); dt=k.dt) : nothing
end
