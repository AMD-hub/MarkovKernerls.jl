# What the two finite-state chains share. Both have an `s`-step matrix, `_stepmatrix(chain, s)`,
# which is costly for `s > 1`: it is computed once for each distinct gap.

const _FiniteChain = Union{FiniteStateMarkovChain,ContinuousTimeMarkovChain}

# `s -> _stepmatrix(chain, s)`, remembering the matrices already computed
function _stepmatrices(chain::_FiniteChain)
    matrices = Dict{Int,Matrix{Float64}}()
    return s -> get!(() -> _stepmatrix(chain, s), matrices, Int(s))
end

# ---- sampling: the same draws as the generic method -------------------------------
function _walk!(f, rng::AbstractRNG, chain::_FiniteChain,
                t::Integer, x, offsets::AbstractVector{<:Integer})
    x isa Integer || _integerstates()
    f(1, x)
    matrix = _stepmatrices(chain)
    prev, state = 0, x
    for (i, s) in enumerate(offsets)
        state = rand(rng, Categorical(matrix(s - prev)[state, :]; check_args=false))
        f(i + 1, state)
        prev = s
    end
    return nothing
end

# ---- likelihood: the same values as the generic methods ---------------------------
function loglikelihood(chain::_FiniteChain, paths::AbstractVecOrMat{<:Integer})
    size(paths, 1) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    ℓ = 0.0
    for x in _columns(paths), i in 1:length(x)-1
        ℓ += log(chain.P[x[begin+i-1], x[begin+i]])
    end
    return ℓ
end

function loglikelihood(chain::_FiniteChain, times::AbstractVector{<:Integer},
                       paths::AbstractVecOrMat{<:Integer})
    _checktimes(times, paths)
    matrix = _stepmatrices(chain)
    ℓ = 0.0
    for x in _columns(paths), i in 1:length(x)-1
        P = matrix(times[begin+i] - times[begin+i-1])
        ℓ += log(P[x[begin+i-1], x[begin+i]])
    end
    return ℓ
end
