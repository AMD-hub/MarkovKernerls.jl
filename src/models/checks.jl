# Clear errors for data that a model of this package cannot take.

# ---- integer states ----------------------------------------------------------------
_integerstates() = throw(ArgumentError(
    "the states of this model must be integers: convert them with `Int.(path)`"))

transition(::Union{_FiniteChain,PoissonCountingProcess}, ::Integer, ::Real, ::Integer) =
    _integerstates()
initial_model(::Type{<:_FiniteChain}, paths::AbstractVecOrMat{<:Real}; kwargs...) =
    _integerstates()

# ---- constant paths ----------------------------------------------------------------
const _Diffusion = Union{BrownianMotion,GeometricBrownianMotion,OrnsteinUhlenbeck,CIR,
                         ThreeHalves,RadialOrnsteinUhlenbeck}

# the likelihood of a path that never moves increases without bound as sigma goes to 0
function _checkvariation(::_Diffusion, data, fixed)
    haskey(fixed, :sigma) && return nothing
    x, y, _ = _observed(data)
    x == y && throw(ArgumentError(
        "the observations never change: `sigma` cannot be estimated from them"))
    return nothing
end
