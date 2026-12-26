@doc raw"""
    FiniteStateMarkovChain(P)

Time-homogeneous Markov chain on the states `1:m`, where `P` is the `m × m`
transition matrix:

```math
P_{ij} = \Pr(X_{t+1} = j \mid X_t = i)
```

The exact `s`-step law is row `x` of `P^s`, returned as a `Categorical`.
"""
struct FiniteStateMarkovChain <: AbstractExactMarkovKernel{Univariate,Discrete}
    P::Matrix{Float64}

    function FiniteStateMarkovChain(P::AbstractMatrix{<:Real}; check_args::Bool=true)
        @check_args(FiniteStateMarkovChain,
            (P, !isempty(P) && size(P, 1) == size(P, 2), "P must be a non-empty square matrix."),
            (P, all(p -> isfinite(p) && p >= -1e-12, P), "the entries of P must be nonnegative."),
            (P, all(r -> isapprox(r, 1; atol=1e-10), sum(P; dims=2)), "each row of P must sum to one."),
        )
        # remove round-off noise: tiny negative entries, row sums not exactly 1
        Q = max.(Matrix{Float64}(P), 0.0)
        Q ./= sum(Q; dims=2)
        return new(Q)
    end
end

params(chain::FiniteStateMarkovChain) = (chain.P,)
partype(::FiniteStateMarkovChain) = Float64

function transition(chain::FiniteStateMarkovChain, t::Integer, x::Integer, s::Integer)
    _checkhorizon(s)
    p = s == 1 ? chain.P[x, :] : (chain.P^s)[x, :]
    # rows were validated at construction, so `Categorical` need not check again
    return Categorical(p; check_args=false)
end

"""Return a copy of the chain's one-step transition matrix."""
transition_matrix(chain::FiniteStateMarkovChain) = copy(chain.P)

"""Return the number `m` of states; their labels are `1:m`."""
nstates(chain::FiniteStateMarkovChain) = size(chain.P, 1)

"""Return the `s`-step transition probabilities from state `x`."""
transition_probabilities(chain::FiniteStateMarkovChain, x::Integer, s::Integer=1) =
    probs(transition(chain, 0, x, s))

# ---- estimation ---------------------------------------------------------------
# The parameters are the whole matrix: no scalar names, so `fixed` and `profile_interval`
# do not apply. Each row is written as log-ratios to its last entry (inverse: softmax).
paramspec(::Type{FiniteStateMarkovChain}) = (;)

function to_unconstrained(chain::FiniteStateMarkovChain)
    P = max.(chain.P, 1e-8)
    m = nstates(chain)
    return Float64[log(P[i, j] / P[i, m]) for i in 1:m for j in 1:m-1]
end

function from_unconstrained(chain::FiniteStateMarkovChain, q::AbstractVector)
    m = nstates(chain)
    P = zeros(m, m)
    for i in 1:m
        z = [q[(i-1)*(m-1)+1:i*(m-1)]; 0.0]
        w = exp.(z .- maximum(z))
        P[i, :] = w ./ sum(w)
    end
    return FiniteStateMarkovChain(P; check_args=false)
end

_isvalid(::FiniteStateMarkovChain, q) = all(isfinite, q)

# same value as the generic method, read directly from `P` (no allocation per step)
loglikelihood(chain::FiniteStateMarkovChain, paths::AbstractVecOrMat{<:Integer}) =
    _chainloglikelihood(chain.P, paths)

function _chainloglikelihood(P::Matrix{Float64}, paths)
    size(paths, 1) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    ℓ = 0.0
    for x in _columns(paths), i in 1:length(x)-1
        ℓ += log(P[x[begin+i-1], x[begin+i]])
    end
    return ℓ
end

function initial_model(::Type{FiniteStateMarkovChain}, paths::AbstractVecOrMat{<:Integer};
                       nstates::Integer=maximum(paths))
    all(x -> 1 <= x <= nstates, paths) ||
        throw(ArgumentError("states must be in 1:$nstates"))
    return FiniteStateMarkovChain(fill(1 / nstates, nstates, nstates))
end

# each row of P is the observed proportions of the moves out of that state
function _closedform(chain::FiniteStateMarkovChain, data, fixed)
    x, y, s = _observed(data)
    m = nstates(chain)
    # with gaps, P enters through its powers: no formula
    all(==(1), s) && eltype(x) <: Integer && all(in(1:m), x) && all(in(1:m), y) || return nothing
    counts = zeros(m, m)
    for i in eachindex(x, y)
        counts[x[i], y[i]] += 1
    end
    P = copy(chain.P)                                   # a state never left keeps its row
    for i in 1:m
        n = sum(@view counts[i, :])
        n > 0 && (P[i, :] = counts[i, :] ./ n)
    end
    return FiniteStateMarkovChain(P; check_args=false)
end
