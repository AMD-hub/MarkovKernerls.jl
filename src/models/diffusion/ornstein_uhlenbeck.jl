@doc raw"""
    OrnsteinUhlenbeck(; kappa=1.0, theta=0.0, sigma=1.0, dt=1.0)
    OrnsteinUhlenbeck(kappa, theta, sigma; dt=1.0)

Mean-reverting diffusion `dX = kappa*(theta - X)*dt + sigma*dW`, observed every `dt`.
For `h = s*dt`, the exact `s`-step law is Normal with

```math
\begin{aligned}
\mathbb{E}[X_{t+s} \mid X_t = x] &= \theta + (x - \theta) e^{-\kappa h}, \\
\mathrm{Var}[X_{t+s} \mid X_t = x] &= \frac{\sigma^2 \left(1 - e^{-2\kappa h}\right)}{2\kappa}.
\end{aligned}
```

`kappa == 0` is allowed and gives Brownian motion (`var = sigma^2 * h`).
"""
struct OrnsteinUhlenbeck{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    kappa::T
    theta::T
    sigma::T
    dt::T

    OrnsteinUhlenbeck{T}(kappa, theta, sigma, dt) where {T<:Real} =
        new{T}(kappa, theta, sigma, dt)
end

function OrnsteinUhlenbeck(kappa::Real, theta::Real, sigma::Real;
                           dt::Real=1.0, check_args::Bool=true)
    @check_args(OrnsteinUhlenbeck,
        (kappa, isfinite(kappa) && kappa >= 0),
        (theta, isfinite(theta)),
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(kappa), float(theta), float(sigma), float(dt))
    return OrnsteinUhlenbeck{eltype(p)}(p...)
end

OrnsteinUhlenbeck(; kappa::Real=1.0, theta::Real=0.0, sigma::Real=1.0, kwargs...) =
    OrnsteinUhlenbeck(kappa, theta, sigma; kwargs...)

params(k::OrnsteinUhlenbeck) = (k.kappa, k.theta, k.sigma, k.dt)
partype(::OrnsteinUhlenbeck{T}) where {T} = T

function transition(k::OrnsteinUhlenbeck, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    h = s * k.dt
    m = k.theta + (x - k.theta) * exp(-k.kappa * h)
    v = iszero(k.kappa) ? k.sigma^2 * h :
        k.sigma^2 * -expm1(-2 * k.kappa * h) / (2 * k.kappa)
    return Normal(m, sqrt(v))
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:OrnsteinUhlenbeck}) = (kappa=:positive, theta=:real, sigma=:positive)
rebuild(k::OrnsteinUhlenbeck, p) = OrnsteinUhlenbeck(p.kappa, p.theta, p.sigma; dt=k.dt)

# least squares on the AR(1) form  x' = a + b*x + noise
function initial_model(::Type{<:OrnsteinUhlenbeck}, paths; dt::Real=1.0)
    x, y = _previous(paths), _following(paths)
    a, b = [ones(length(x)) x] \ y
    sigma = max(sqrt(mean(abs2, y .- a .- b .* x) / dt), 1e-8)
    theta = b < 0.999 ? a / (1 - b) : mean(x)
    return OrnsteinUhlenbeck(-log(clamp(b, 0.01, 0.999)) / dt, theta, sigma; dt)
end

# With one time `h` between all observations this is the linear regression
# x' = theta + b (x - theta) + noise, where b = exp(-kappa h).
function _closedform(k::OrnsteinUhlenbeck, data, fixed)
    x, y, s = _observed(data)
    !isempty(s) && allequal(s) || return nothing        # unequal gaps: no formula
    h = first(s) * k.dt
    # with sigma held, the noise variance depends on kappa: no formula
    haskey(fixed, :sigma) && !haskey(fixed, :kappa) && return nothing

    if haskey(fixed, :kappa)
        b = exp(-fixed.kappa * h)
        b < 1 || return nothing
        theta = haskey(fixed, :theta) ? fixed.theta : mean(y .- b .* x) / (1 - b)
    elseif haskey(fixed, :theta)
        theta = fixed.theta
        u = x .- theta
        b = dot(u, y .- theta) / sum(abs2, u)
    else
        u = x .- mean(x)
        b = dot(u, y .- mean(y)) / sum(abs2, u)
        theta = (mean(y) - b * mean(x)) / (1 - b)
    end
    0 < b < 1 || return nothing                         # the data show no mean reversion

    kappa = haskey(fixed, :kappa) ? fixed.kappa : -log(b) / h
    sigma = if haskey(fixed, :sigma)
        fixed.sigma
    else
        residual = mean(abs2.(y .- theta .- b .* (x .- theta)))
        sqrt(residual * 2 * kappa / -expm1(-2 * kappa * h))
    end
    _positive(kappa) && isfinite(theta) && _positive(sigma) || return nothing
    return OrnsteinUhlenbeck(kappa, theta, sigma; dt=k.dt)
end
