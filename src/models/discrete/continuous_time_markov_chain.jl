@doc raw"""
    ContinuousTimeMarkovChain(Q; dt=1.0)

Time-homogeneous Markov chain in continuous time on the states `1:m`, observed every `dt`.
`Q` is its `m × m` generator: `Q[i,j] >= 0` is the rate of jumps from `i` to `j ≠ i`, and
each row sums to zero, so that `-Q[i,i]` is the rate of leaving `i`. The exact `s`-step law
is row `x` of the matrix exponential, returned as a `Categorical`:

```math
\Pr(X_{t+s} = j \mid X_t = x) = \left[e^{Q s\, dt}\right]_{xj}
```

Rates are per unit of time, in the unit of `dt`.

```julia
chain = ContinuousTimeMarkovChain([-0.5 0.5; 2.0 -2.0]; dt=0.1)
path = rand(ForwardLaw(chain, 0, 1, 1:1000))
```

[`fit_mle`](@ref) estimates the rates from states observed at discrete times, so the jumps
between two observations are not needed. It takes `dt` and `nstates` (default: the largest
observed state). The rates out of a state that the data never leave from are not determined:
they keep their starting values, and [`fit_summary`](@ref) gives them no standard error.
If `dt` is long compared with the holding times `-1 / Q[i,i]`, the data
say little about the rates and the estimates can be far from the truth.
"""
struct ContinuousTimeMarkovChain <: AbstractExactMarkovKernel{Univariate,Discrete}
    Q::Matrix{Float64}
    dt::Float64
    P::Matrix{Float64}      # the one-step matrix exp(Q dt), computed once

    function ContinuousTimeMarkovChain(Q::AbstractMatrix{<:Real}; dt::Real=1.0,
                                       check_args::Bool=true)
        @check_args(ContinuousTimeMarkovChain,
            (Q, !isempty(Q) && size(Q, 1) == size(Q, 2), "Q must be a non-empty square matrix."),
            (Q, all(isfinite, Q) && all(I -> I[1] == I[2] || Q[I] >= -1e-12, CartesianIndices(Q)),
             "the off-diagonal entries of Q must be nonnegative."),
            (Q, all(r -> abs(sum(r)) <= 1e-8 * max(1, maximum(abs, r)), eachrow(Q)),
             "each row of Q must sum to zero."),
            (dt, isfinite(dt) && dt > 0),
        )
        # remove round-off noise: the diagonal is exactly minus the sum of the other rates
        R = max.(Matrix{Float64}(Q), 0.0)
        R[diagind(R)] .= 0.0
        R[diagind(R)] .= .-vec(sum(R; dims=2))
        return new(R, Float64(dt), _expgenerator(R, Float64(dt)))
    end
end

# exp(Q h) for a generator Q, by uniformisation and repeated squaring. With
# B = I + Q / λ a transition matrix, exp(Q τ) = exp(-λτ) Σ (λτ B)^k / k!. Every term is
# nonnegative, so small probabilities are not lost to cancellation.
function _expgenerator(Q::Matrix{Float64}, h::Float64)
    m = size(Q, 1)
    identity = Matrix{Float64}(I, m, m)
    λ = maximum(i -> -Q[i, i], 1:m)
    λ > 0 || return identity
    squarings = max(0, ceil(Int, log2(λ) + log2(h)))
    λτ = ldexp(λ * h, -squarings)                   # at most 1
    B = identity .+ Q ./ λ
    term, series = identity, copy(identity)
    for k in 1:m+17                                 # at least m - 1 jumps reach any state
        term = (term * B) .* (λτ / k)
        series .+= term
    end
    P = series ./ sum(series; dims=2)
    for _ in 1:squarings
        P = P * P
        P ./= sum(P; dims=2)
    end
    return P
end

params(chain::ContinuousTimeMarkovChain) = (chain.Q, chain.dt)
partype(::ContinuousTimeMarkovChain) = Float64

# the `s`-step transition matrix (not a copy when `s == 1`)
_stepmatrix(chain::ContinuousTimeMarkovChain, s::Integer) =
    s == 1 ? chain.P : _expgenerator(chain.Q, s * chain.dt)

function transition(chain::ContinuousTimeMarkovChain, t::Integer, x::Integer, s::Integer)
    _checkhorizon(s)
    return Categorical(_stepmatrix(chain, s)[x, :]; check_args=false)
end

"""Return a copy of the chain's generator `Q`, the matrix of jump rates."""
generator(chain::ContinuousTimeMarkovChain) = copy(chain.Q)

transition_matrix(chain::ContinuousTimeMarkovChain) = copy(chain.P)

nstates(chain::ContinuousTimeMarkovChain) = size(chain.Q, 1)

transition_probabilities(chain::ContinuousTimeMarkovChain, x::Integer, s::Integer=1) =
    probs(transition(chain, 0, x, s))

# ---- estimation ---------------------------------------------------------------
# The parameters are the off-diagonal rates, row by row. The optimiser works on the
# logarithm of the rate per time step, which does not depend on the unit of time.
paramspec(::Type{ContinuousTimeMarkovChain}) = (;)

_offdiagonal(m) = [(i, j) for i in 1:m for j in 1:m if i != j]

to_unconstrained(chain::ContinuousTimeMarkovChain) =
    Float64[log(max(chain.Q[i, j] * chain.dt, 1e-8)) for (i, j) in _offdiagonal(nstates(chain))]

function from_unconstrained(chain::ContinuousTimeMarkovChain, q::AbstractVector)
    m = nstates(chain)
    Q = zeros(m, m)
    for (k, (i, j)) in enumerate(_offdiagonal(m))
        Q[i, j] = exp(q[k]) / chain.dt
        Q[i, i] -= Q[i, j]
    end
    return ContinuousTimeMarkovChain(Q; dt=chain.dt, check_args=false)
end

_isvalid(::ContinuousTimeMarkovChain, q) = all(x -> isfinite(x) && abs(x) <= 30, q)

loglikelihood(chain::ContinuousTimeMarkovChain, paths::AbstractVecOrMat{<:Integer}) =
    _chainloglikelihood(chain.P, paths)

# one matrix exponential for each distinct gap, not one for each observation
function loglikelihood(chain::ContinuousTimeMarkovChain, times::AbstractVector{<:Integer},
                       paths::AbstractVecOrMat{<:Integer})
    _checktimes(times, paths)
    matrices = Dict{Int,Matrix{Float64}}()
    ℓ = 0.0
    for x in _columns(paths), i in 1:length(x)-1
        s = Int(times[begin+i] - times[begin+i-1])
        P = get!(() -> _stepmatrix(chain, s), matrices, s)
        ℓ += log(P[x[begin+i-1], x[begin+i]])
    end
    return ℓ
end

# a rough start: the observed changes of state divided by the time spent in each state
function initial_model(::Type{ContinuousTimeMarkovChain}, paths::AbstractVecOrMat{<:Integer};
                       dt::Real=1.0, nstates::Integer=maximum(paths))
    all(x -> 1 <= x <= nstates, paths) ||
        throw(ArgumentError("states must be in 1:$nstates"))
    jumps, time = zeros(nstates, nstates), zeros(nstates)
    for x in _columns(paths), i in 1:length(x)-1
        from, to = x[begin+i-1], x[begin+i]
        time[from] += dt
        from == to || (jumps[from, to] += 1)
    end
    # no rate starts at zero, where the optimiser could not move it
    Q = (jumps .+ 0.5 / nstates) ./ (time .+ dt)
    Q[diagind(Q)] .= 0.0
    Q[diagind(Q)] .= .-vec(sum(Q; dims=2))
    return ContinuousTimeMarkovChain(Q; dt)
end

# with gaps, the time between two observations is the average gap
function _gappedstart(::Type{ContinuousTimeMarkovChain}, data::_Gapped; dt::Real=1.0, kwargs...)
    gap = (last(data.times) - first(data.times)) / (length(data.times) - 1)
    rough = initial_model(ContinuousTimeMarkovChain, data.paths; kwargs..., dt=gap * dt)
    return ContinuousTimeMarkovChain(rough.Q; dt)
end
