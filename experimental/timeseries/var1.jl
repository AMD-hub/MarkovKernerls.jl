"""
    VAR1(A, Sigma; c=zeros(d))

First-order vector autoregression in dimension `d`:

    X[t+1] = c + A * X[t] + e[t+1],      e ~ MvNormal(0, Sigma).

The exact `s`-step law is `MvNormal(m_s, V_s)`, obtained by iterating

    m ← c + A * m,        V ← A * V * A' + Sigma,

from `m = x`, `V = 0`.
"""
struct VAR1{T<:Real} <: AbstractExactMarkovKernel{Multivariate,Continuous}
    c::Vector{T}
    A::Matrix{T}
    Sigma::Matrix{T}

    VAR1{T}(c, A, Sigma) where {T<:Real} = new{T}(c, A, Sigma)
end

function VAR1(A::AbstractMatrix{<:Real}, Sigma::AbstractMatrix{<:Real};
              c::AbstractVector{<:Real}=zeros(size(A, 1)), check_args::Bool=true)
    d = size(A, 1)
    @check_args(VAR1,
        (A, size(A) == (d, d), "A must be square."),
        (Sigma, size(Sigma) == (d, d) && isposdef(Sigma), "Sigma must be d×d symmetric positive definite."),
        (c, length(c) == d, "c must have length d."),
    )
    T = float(promote_type(eltype(A), eltype(Sigma), eltype(c)))
    return VAR1{T}(Vector{T}(c), Matrix{T}(A), Matrix{T}(Sigma))
end

params(k::VAR1) = (k.A, k.Sigma, k.c)
partype(::VAR1{T}) where {T} = T

function transition(k::VAR1, t::Integer, x::AbstractVector{<:Real}, s::Integer)
    _checkhorizon(s)
    m = k.c .+ k.A * x
    V = k.Sigma
    for _ in 2:s
        m = k.c .+ k.A * m
        V = k.A * V * k.A' .+ k.Sigma
    end
    return MvNormal(m, Symmetric(V))   # `Symmetric` removes round-off asymmetry
end

isstationary(k::VAR1) = maximum(abs, eigvals(k.A)) < UNIT_ROOT

"""The stationary law of a `VAR1`: solves `V = A V A' + Sigma`."""
function stationary(k::VAR1)
    isstationary(k) || throw(ArgumentError("no stationary law: A has a root ≥ 1 in modulus"))
    d = length(k.c)
    m = (I - k.A) \ k.c
    V = reshape((I - kron(k.A, k.A)) \ vec(k.Sigma), d, d)
    return MvNormal(m, Symmetric(V))
end
