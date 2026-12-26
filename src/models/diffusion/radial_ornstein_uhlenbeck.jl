@doc raw"""
    RadialOrnsteinUhlenbeck(; kappa=1.0, theta=1.0, sigma=1.0, dt=1.0)
    RadialOrnsteinUhlenbeck(kappa, theta, sigma; dt=1.0)

Radial Ornstein-Uhlenbeck diffusion on the positive half-line, observed every `dt`:

```math
dS = \left(\frac{\theta}{S} - \kappa S\right) dt + \sigma\,dW
```

By Itô's formula, `S^2` is a [`CIR`](@ref) process:

```math
S^2 \sim \mathrm{CIR}\left(2\kappa,\ \frac{2\theta + \sigma^2}{2\kappa},\ 2\sigma\right)
```

so the exact `s`-step law is a [`ScaledNoncentralChi`](@ref). The textbook form of the
model has `kappa = 1`; hold it there with `fixed=(kappa=1.0,)` when fitting.

Requires `kappa, theta, sigma > 0` and a nonnegative state. The paths stay away from 0
if `theta >= sigma^2/2`; below that they can touch 0 and are reflected.
"""
struct RadialOrnsteinUhlenbeck{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    kappa::T
    theta::T
    sigma::T
    dt::T

    RadialOrnsteinUhlenbeck{T}(kappa, theta, sigma, dt) where {T<:Real} =
        new{T}(kappa, theta, sigma, dt)
end

function RadialOrnsteinUhlenbeck(kappa::Real, theta::Real, sigma::Real;
                                 dt::Real=1.0, check_args::Bool=true)
    @check_args(RadialOrnsteinUhlenbeck,
        (kappa, isfinite(kappa) && kappa > 0),
        (theta, isfinite(theta) && theta > 0),
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(kappa), float(theta), float(sigma), float(dt))
    return RadialOrnsteinUhlenbeck{eltype(p)}(p...)
end

RadialOrnsteinUhlenbeck(; kappa::Real=1.0, theta::Real=1.0, sigma::Real=1.0, kwargs...) =
    RadialOrnsteinUhlenbeck(kappa, theta, sigma; kwargs...)

params(k::RadialOrnsteinUhlenbeck) = (k.kappa, k.theta, k.sigma, k.dt)
partype(::RadialOrnsteinUhlenbeck{T}) where {T} = T

# the CIR process followed by S^2
_cir(k::RadialOrnsteinUhlenbeck) =
    CIR(2 * k.kappa, (2 * k.theta + k.sigma^2) / (2 * k.kappa), 2 * k.sigma;
        dt=k.dt, check_args=false)

function transition(k::RadialOrnsteinUhlenbeck, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    (isfinite(x) && x >= 0) || throw(DomainError(x,
        "RadialOrnsteinUhlenbeck: the state must be finite and nonnegative."))
    law = transition(_cir(k), t, abs2(x), s)
    return ScaledNoncentralChi(sqrt(law.scale), law.dof, law.noncentrality)
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:RadialOrnsteinUhlenbeck}) =
    (kappa=:positive, theta=:positive, sigma=:positive)
rebuild(k::RadialOrnsteinUhlenbeck, p) =
    RadialOrnsteinUhlenbeck(p.kappa, p.theta, p.sigma; dt=k.dt)

# the CIR starting point of S^2, mapped back
function initial_model(::Type{<:RadialOrnsteinUhlenbeck}, paths; dt::Real=1.0)
    cir = initial_model(CIR, abs2.(paths); dt)
    kappa, sigma = cir.kappa / 2, cir.sigma / 2
    theta = max(kappa * cir.theta - sigma^2 / 2, 0.1 * sigma^2)
    return RadialOrnsteinUhlenbeck(kappa, theta, sigma; dt)
end
