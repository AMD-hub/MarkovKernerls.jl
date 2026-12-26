@doc raw"""
    PoissonCountingProcess(; rate=1.0, dt=1.0)
    PoissonCountingProcess(rate; dt=1.0)

Poisson counting process with intensity `rate`, observed every `dt`. Increments are
independent and stationary, so the exact `s`-step law is

```math
N_{t+s} \mid N_t = n \sim n + \mathrm{Poisson}(\lambda s \Delta t)
```

returned as `ShiftedPoisson(n, rate * dt * s)`.
"""
struct PoissonCountingProcess{T<:Real} <: AbstractExactMarkovKernel{Univariate,Discrete}
    rate::T
    dt::T

    PoissonCountingProcess{T}(rate, dt) where {T<:Real} = new{T}(rate, dt)
end

function PoissonCountingProcess(rate::Real; dt::Real=1.0, check_args::Bool=true)
    @check_args(PoissonCountingProcess,
        (rate, isfinite(rate) && rate >= 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(rate), float(dt))
    return PoissonCountingProcess{eltype(p)}(p...)
end

PoissonCountingProcess(; rate::Real=1.0, kwargs...) =
    PoissonCountingProcess(rate; kwargs...)

params(k::PoissonCountingProcess) = (k.rate, k.dt)
partype(::PoissonCountingProcess{T}) where {T} = T

# a negative state is rejected by `ShiftedPoisson` itself (DomainError)
function transition(k::PoissonCountingProcess, t::Integer, x::Integer, s::Integer)
    _checkhorizon(s)
    return ShiftedPoisson(x, k.rate * k.dt * s)
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:PoissonCountingProcess}) = (rate=:positive,)
rebuild(k::PoissonCountingProcess, p) = PoissonCountingProcess(p.rate; dt=k.dt)

function initial_model(::Type{<:PoissonCountingProcess}, paths; dt::Real=1.0)
    jumps = _following(paths) .- _previous(paths)
    return PoissonCountingProcess(max(sum(jumps), 0.5) / (length(jumps) * dt); dt)
end

# the number of events per unit of time
function _closedform(k::PoissonCountingProcess, data, fixed)
    isempty(fixed) || return nothing
    x, y, s = _observed(data)
    all(>=(0), x) && all(>=(0), y .- x) || return nothing
    rate = sum(y .- x) / (sum(s) * k.dt)
    # with no event at all the estimate is 0, the edge of the domain
    return _positive(rate) ? PoissonCountingProcess(rate; dt=k.dt) : nothing
end
