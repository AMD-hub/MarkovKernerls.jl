@doc raw"""
    ThreeHalves(; kappa=1.0, theta=1.0, sigma=1.0, dt=1.0)
    ThreeHalves(kappa, theta, sigma; dt=1.0)

The 3/2 diffusion, observed every `dt`:

```math
dS = \kappa S (\theta - S)\,dt + \sigma S^{3/2}\,dW
```

By Itô's formula, `1/S` is a [`CIR`](@ref) process:

```math
\frac{1}{S} \sim \mathrm{CIR}\left(\kappa\theta,\ \frac{\kappa + \sigma^2}{\kappa\theta},\ \sigma\right)
```

so the exact `s`-step law is an [`InverseScaledNoncentralChisq`](@ref).

Requires `kappa, theta, sigma > 0` and a positive state.
"""
struct ThreeHalves{T<:Real} <: AbstractExactMarkovKernel{Univariate,Continuous}
    kappa::T
    theta::T
    sigma::T
    dt::T

    ThreeHalves{T}(kappa, theta, sigma, dt) where {T<:Real} =
        new{T}(kappa, theta, sigma, dt)
end

function ThreeHalves(kappa::Real, theta::Real, sigma::Real;
                     dt::Real=1.0, check_args::Bool=true)
    @check_args(ThreeHalves,
        (kappa, isfinite(kappa) && kappa > 0),
        (theta, isfinite(theta) && theta > 0),
        (sigma, isfinite(sigma) && sigma > 0),
        (dt, isfinite(dt) && dt > 0),
    )
    p = promote(float(kappa), float(theta), float(sigma), float(dt))
    return ThreeHalves{eltype(p)}(p...)
end

ThreeHalves(; kappa::Real=1.0, theta::Real=1.0, sigma::Real=1.0, kwargs...) =
    ThreeHalves(kappa, theta, sigma; kwargs...)

params(k::ThreeHalves) = (k.kappa, k.theta, k.sigma, k.dt)
partype(::ThreeHalves{T}) where {T} = T

# the CIR process followed by 1/S
function _cir(k::ThreeHalves)
    speed = k.kappa * k.theta
    return CIR(speed, (k.kappa + k.sigma^2) / speed, k.sigma; dt=k.dt, check_args=false)
end

function transition(k::ThreeHalves, t::Integer, x::Real, s::Integer)
    _checkhorizon(s)
    (isfinite(x) && x > 0) ||
        throw(DomainError(x, "ThreeHalves: the state must be finite and positive."))
    law = transition(_cir(k), t, inv(x), s)
    return InverseScaledNoncentralChisq(law.scale, law.dof, law.noncentrality)
end

# ---- estimation ---------------------------------------------------------------
paramspec(::Type{<:ThreeHalves}) = (kappa=:positive, theta=:positive, sigma=:positive)
rebuild(k::ThreeHalves, p) = ThreeHalves(p.kappa, p.theta, p.sigma; dt=k.dt)

# the CIR starting point of 1/S, mapped back
function initial_model(::Type{<:ThreeHalves}, paths; dt::Real=1.0)
    cir = initial_model(CIR, inv.(paths); dt)
    product = cir.kappa * cir.theta                  # = kappa + sigma^2
    kappa = max(product - cir.sigma^2, 0.1 * product)
    return ThreeHalves(kappa, cir.kappa / kappa, cir.sigma; dt)
end
