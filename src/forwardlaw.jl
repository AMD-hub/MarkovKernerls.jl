# ---- format: the kernel declares the format of one state -----------------------
# a trajectory adds a time axis: scalar -> vector, vector -> matrix
_pathform(::Type{Univariate})   = Multivariate
_pathform(::Type{Multivariate}) = Matrixvariate

# the starting state must have the format the kernel declares
_checkstate(::Type{Univariate},   ::Number)         = nothing
_checkstate(::Type{Multivariate}, ::AbstractVector) = nothing

# size of one outcome; a trajectory has one extra slot for xₜ
_vsize(::Number,         ::Integer)           = ()
_vsize(x::AbstractVector, ::Integer)          = (length(x),)
_vsize(::Number,         o::AbstractVector)   = (length(o) + 1,)
_vsize(x::AbstractVector, o::AbstractVector)  = (length(o) + 1, length(x))   # (time, variable)


# ============================================================
# Sampling and Simulation
# ============================================================
#
# Distributions.jl's recipe, applied to kernels:
#
#   1. The *conditioning* (kernel, t, xₜ, horizon) is bound into a `Sampleable`.
#      Then `rand(rng, obj, dims...)` means "dims = sample axes", exactly as in
#      `rand(Normal(), 100)`. (A method `rand(kernel, t, x, s, n)` risks being
#      ambiguous for integer states with Random's generic
#      `rand(rng, X, d::Integer, dims::Integer...)`; check with
#      `Test.detect_ambiguities`.)
#   2. The type carries the variate form, so the output shape is a function of
#      *types*, never of runtime values:   size(output) = (size(obj)..., dims...)
#   3. We implement ONE draw (`rand(rng, obj)` for scalars, `_rand!(rng, obj, x)`
#      for arrays). `rand(obj, n)`, `rand(obj, dims...)`, `rand!(obj, A)` and the
#      default-RNG methods all come from Distributions.jl for free.

# ---- one jump of length Δ ≥ 1 --------------------------------------------------
# any other kernel: compose Δ one-step draws (exact by Chapman–Kolmogorov)
function _jump(rng::AbstractRNG, kernel::AbstractMarkovKernel, t::Integer, x, Δ::Integer)
    Δ == 0 && return x
    for k in 0:Δ-1
        x = rand(rng, transition(kernel, t + k, x))
    end
    return x
end
_jump(rng::AbstractRNG, kernel::AbstractExactMarkovKernel, t::Integer, x, Δ::Integer) =
    Δ == 0 ? x : rand(rng, transition(kernel, t, x, Δ))
    
# call `f(1, xₜ)`, then `f(i+1, X_{t+sᵢ})` for the horizons s₁ < s₂ < …
function _walk!(f, rng::AbstractRNG, kernel::AbstractMarkovKernel,
                t::Integer, x, offsets::AbstractVector{<:Integer})
    f(1, x)                      # the trajectory starts at xₜ itself
    τ, prev, state = t, 0, x
    for (i, s) in enumerate(offsets)
        Δ = s - prev
        state = _jump(rng, kernel, τ, state, Δ)
        f(i + 1, state)          # shifted by one: slot 1 holds xₜ
        τ += Δ
        prev = s
    end
    return nothing
end

# Array variates: write ONE draw into `out` (size already checked by `rand!`)
function _fill!(out::AbstractVector, rng, kernel, t, x::AbstractVector, s::Integer)
    out .= _jump(rng, kernel, t, x, s)                     # X_{t+s}, vector state
    return out
end

function _fill!(out::AbstractVector, rng, kernel, t, x::Number, offsets::AbstractVector)
    _walk!(rng, kernel, t, x, offsets) do i, state         # path, scalar state
        out[i] = state
    end
    return out
end

function _fill!(out::AbstractMatrix, rng, kernel, t, x::AbstractVector, offsets::AbstractVector)
    _walk!(rng, kernel, t, x, offsets) do i, state         # path, vector state
        out[i, :] = state
    end
    return out
end

# ---- the Sampleable --------------------------------------------------------------
"""
    ForwardLaw(kernel, t, xₜ, s::Integer)
    ForwardLaw(kernel, t, xₜ, s::AbstractVector{<:Integer})

The law of the chain's future, given `X_t = xₜ`:

- `s::Integer`: the state `X_{t+s}`;
- `s::AbstractVector`: the trajectory `(xₜ, X_{t+s₁}, …, X_{t+s_k})`, with
  `1 ≤ s₁ < … < s_k`. `xₜ` is added for you, so do not put `0` in `s`.

It is a `Distributions.Sampleable`, so all of `rand(p)`, `rand(p, n)`,
`rand(rng, p, dims...)` and `rand!(p, A)` work with Distributions.jl's shape rules:
the variate axes come first, the sample axes last.

The format and value support come from the kernel's type, not from `xₜ`.

| kernel format  | `s`        | format of `p`   | `size(p)`  | `rand(p, n)`             |
|:---------------|:-----------|:----------------|:-----------|:-------------------------|
| `Univariate`   | `Integer`  | `Univariate`    | `()`       | `Vector`, length `n`     |
| `Multivariate` | `Integer`  | `Multivariate`  | `(d,)`     | `Matrix` `(d, n)`        |
| `Univariate`   | k horizons | `Multivariate`  | `(k+1,)`   | `Matrix` `(k+1, n)`      |
| `Multivariate` | k horizons | `Matrixvariate` | `(k+1, d)` | `Vector` of `n` matrices |

For the last row, `rand!(rng, p, Array{Float64}(undef, size(p)..., n))` fills an
array indexed `[time, variable, scenario]` without allocating per path.
"""
struct ForwardLaw{F<:ArrayLikeVariate,V<:ValueSupport,K<:AbstractMarkovKernel,X,O} <: Sampleable{F,V}
    kernel::K
    t::Int
    x::X
    offsets::O          # Int (single horizon) or Vector{Int} (increasing horizons)
end

# F and V are read from the kernel's type
function ForwardLaw(kernel::AbstractMarkovKernel{F,V}, t::Integer, x, s::Integer) where {F,V}
    s ≥ 1 || throw(ArgumentError("horizon `s` must be ≥ 1, got $s"))
    _checkstate(F, x)
    return ForwardLaw{F, V, typeof(kernel), typeof(x), Int}(kernel, Int(t), x, Int(s))
end

function ForwardLaw(kernel::AbstractMarkovKernel{F,V}, t::Integer, x,
                    s::AbstractVector{<:Integer}) where {F,V}
    isempty(s) && throw(ArgumentError("`s` must be non-empty"))
    (first(s) ≥ 1 && all(>(0), diff(s))) ||
        throw(ArgumentError("horizons must be ≥ 1 and strictly increasing, got $s"))
    _checkstate(F, x)
    offsets = collect(Int, s)
    return ForwardLaw{_pathform(F), V, typeof(kernel), typeof(x), Vector{Int}}(
        kernel, Int(t), x, offsets)
end

# batch sampling of a scalar state: build the s-step law once, not once per draw
# (matters for `FiniteStateMarkovChain`, where each law needs `P^s`)
sampler(p::ForwardLaw{Univariate,<:ValueSupport,<:AbstractExactMarkovKernel}) =
    sampler(transition(p.kernel, p.t, p.x, p.offsets))

# size of ONE variate (Univariate: `size(s) == ()` comes from Distributions.jl)
Base.length(p::ForwardLaw{Multivariate}) = first(_vsize(p.x, p.offsets))
Base.size(p::ForwardLaw{Matrixvariate})  = _vsize(p.x, p.offsets)

# ---- the single-draw primitives (everything else is generic) ----------------------
# scalar outcome: two methods on purpose. One method with the support left free is
# ambiguous with Distributions' `rand(rng, ::Sampleable{<:ArrayLikeVariate,Continuous})`.
rand(rng::AbstractRNG, p::ForwardLaw{Univariate,Discrete}) =
    _jump(rng, p.kernel, p.t, p.x, p.offsets)
rand(rng::AbstractRNG, p::ForwardLaw{Univariate,Continuous}) =
    _jump(rng, p.kernel, p.t, p.x, p.offsets)

_rand!(rng::AbstractRNG, p::ForwardLaw{Multivariate}, out::AbstractVector{<:Real}) =
    _fill!(out, rng, p.kernel, p.t, p.x, p.offsets)
_rand!(rng::AbstractRNG, p::ForwardLaw{Matrixvariate}, out::AbstractMatrix{<:Real}) =
    _fill!(out, rng, p.kernel, p.t, p.x, p.offsets)


# ============================================================
# Densities of a ForwardLaw
# ============================================================

"""
    logpdf(p::ForwardLaw, y)
    pdf(p::ForwardLaw, y)

Log-density (or log-probability) of one outcome `y` of `p`, laid out like `rand(p)`:

- single horizon: `y` is the state `X_{t+s}`;
- trajectory: `y[i]` (scalar state) or `y[i, :]` (vector state) is the i-th point,
  and the first point is `xₜ`.

By the Markov property, a trajectory's density is the product of its transition
densities. It is `-Inf` if the trajectory does not start at `xₜ`.
"""
logpdf(p::ForwardLaw, y) = _logdensity(p, p.offsets, y)
pdf(p::ForwardLaw, y) = exp(logpdf(p, y))

# single horizon
_logdensity(p::ForwardLaw, s::Integer, y) = logpdf(_law(p.kernel, p.t, p.x, s), y)

# the state at time slot i of a trajectory
_state(path::AbstractVector, i) = path[i]
_state(path::AbstractMatrix, i) = path[i, :]

# trajectory: the same loop as `_walk!`, adding log-densities instead of drawing
function _logdensity(p::ForwardLaw, offsets::AbstractVector, path)
    size(path) == size(p) ||
        throw(DimensionMismatch("trajectory must have size $(size(p)), got $(size(path))"))
    x = _state(path, 1)
    x == p.x || return -Inf
    prev, ℓ = 0, 0.0
    for (i, s) in enumerate(offsets)
        y = _state(path, i + 1)
        ℓ += logpdf(_law(p.kernel, p.t + prev, x, s - prev), y)
        ℓ == -Inf && return ℓ        # impossible step: do not use `y` as a state
        prev, x = s, y
    end
    return ℓ
end
