@doc raw"""
    CIR(; kappa=1.0, theta=1.0, sigma=1.0, dt=1.0)
    CIR(kappa, theta, sigma; dt=1.0)

Cox-Ingersoll-Ross diffusion `dr = kappa*(theta - r)*dt + sigma*sqrt(r)*dW`,
observed every `dt`. For `h = s*dt`, the exact `s`-step law is `c * Y`, where

```math
c = \frac{\sigma^2 \left(1 - e^{-\kappa h}\right)}{4\kappa}
```

and `Y` is noncentral chi-squared with `4*kappa*theta/sigma^2` degrees of freedom
and noncentrality `x * exp(-kappa*h) / c`.

Requires `kappa, theta, sigma > 0` and a nonnegative state. The Feller condition
`2*kappa*theta >= sigma^2` is not required for this law.
"""
struct CIR{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    kappa::T
    theta::T
    sigma::T
    dt::T

    CIR{T}(kappa, theta, sigma, dt) where {T<:Real} = new{T}(kappa, theta, sigma, dt)
end

function CIR(kappa::Real, theta::Real, sigma::Real; dt::Real=1.0, check_args::Bool=true)
    @check_args(CIR,
        (kappa, isfinite(kappa) && kappa > 0),
        (theta, isfinite(theta) && theta > 0),
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(kappa), float(theta), float(sigma), float(dt))
    return CIR{eltype(p)}(p...)
end

CIR(; kappa::Real=1.0, theta::Real=1.0, sigma::Real=1.0, kwargs...) =
    CIR(kappa, theta, sigma; kwargs...)

params(k::CIR) = (k.kappa, k.theta, k.sigma, k.dt)
partype(::CIR{T}) where {T} = T

function transition(k::CIR, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    (isfinite(x) && x >= 0) ||
        throw(DomainError(x, "CIR: the state must be finite and nonnegative."))
    h = s * k.dt
    c = k.sigma^2 * -expm1(-k.kappa * h) / (4 * k.kappa)
    dof = 4 * k.kappa * k.theta / k.sigma^2
    return ScaledNoncentralChisq(c, dof, x * exp(-k.kappa * h) / c)
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:CIR}) = (kappa=:positive, theta=:positive, sigma=:positive)
rebuild(k::CIR, p) = CIR(p.kappa, p.theta, p.sigma; dt=k.dt)

# least squares on the Euler scheme divided by sqrt(r)
function initial_model(::Type{<:CIR}, paths; dt::Real=1.0)
    r, rnext = _previous(paths), _following(paths)
    level = max(mean(r), 1e-8)
    s = sqrt.(max.(r, 1e-4 * level))
    y = (rnext .- r) ./ s
    X = [dt ./ s  (-dt .* r ./ s)]
    a, b = X \ y                                 # a = kappa*theta, b = kappa
    sigma = max(sqrt(mean(abs2, y .- X * [a, b]) / dt), 1e-8)
    kappa = max(b, 0.5)
    theta = a > 0 ? a / kappa : level
    return CIR(kappa, theta, sigma; dt)
end
