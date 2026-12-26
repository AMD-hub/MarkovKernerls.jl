# horizons of `transition(kernel, t, x, s)`
_checkhorizon(s::Integer) =
    s >= 1 || throw(ArgumentError("horizon `s` must be ≥ 1, got $s"))

# E[f(K)] for K ~ Poisson(μ), summed where the probability mass is
function _poissonmean(f, μ::Real)
    iszero(μ) && return float(f(0))
    half = 12 * sqrt(μ) + 30
    law = Poisson(μ; check_args=false)
    total = mass = 0.0
    for k in floor(Int, max(μ - half, 0)):ceil(Int, μ + half)
        w = pdf(law, k)
        total += w * f(k)
        mass += w
    end
    return total / mass
end
