"""
    ARMA(; phi=Float64[], theta=Float64[], sigma=1.0, c=0.0)

ARMA(p, q) with Gaussian innovations:

    X[t+1] = c + phi[1]*X[t] + ... + phi[p]*X[t+1-p]
               + e[t+1] + theta[1]*e[t] + ... + theta[q]*e[t+1-q].

It is a Markov kernel on the augmented state (newest first)

    z[t] = (X[t], ..., X[t-p+1], e[t], ..., e[t-q+1]),

which follows `z[t+1] = c*e1 + A*z[t] + b*e[t+1]`. The observed series is `z[1]`.
When `p = 0`, one slot is still kept for `X[t]`.

The law of the whole state is degenerate, so this kernel has no density on `z`:
use `forecast` for the law of `X[t+s]` and `filter_series` for the log-likelihood.
"""
struct ARMA{T<:Real} <: AbstractMarkovKernel{Multivariate,Continuous}
    phi::Vector{T}
    theta::Vector{T}
    sigma::T
    c::T
    A::Matrix{T}     # companion matrix
    b::Vector{T}     # the slots that receive the new innovation
end

function ARMA(; phi::AbstractVector{<:Real}=Float64[], theta::AbstractVector{<:Real}=Float64[],
              sigma::Real=1.0, c::Real=0.0, check_args::Bool=true)
    @check_args(ARMA,
        (sigma, isfinite(sigma) && sigma > 0),
        (c, isfinite(c)),
        (phi, all(isfinite, phi), "phi must be finite."),
        (theta, all(isfinite, theta), "theta must be finite."),
    )
    T = float(promote_type(eltype(phi), eltype(theta), typeof(sigma), typeof(c)))
    p = max(length(phi), 1)              # slot 1 always holds X[t]
    q = length(theta)

    A = zeros(T, p + q, p + q)
    A[1, 1:length(phi)] = phi            # first row: the ARMA equation
    A[1, p+1:p+q] = theta
    for i in 2:p
        A[i, i-1] = 1                    # past values move down one slot
    end
    for i in p+2:p+q
        A[i, i-1] = 1                    # past innovations move down one slot
    end

    b = zeros(T, p + q)
    b[1] = 1                             # e[t+1] enters X[t+1] ...
    q > 0 && (b[p+1] = 1)                # ... and is remembered for the MA part

    return ARMA{T}(Vector{T}(phi), Vector{T}(theta), T(sigma), T(c), A, b)
end

"""
    ARIMA(; phi=Float64[], d=1, theta=Float64[], sigma=1.0, c=0.0)

ARIMA(p, d, q). It is the (non-stationary) ARMA(p+d, q) whose AR polynomial is
`phi(B) * (1 - B)^d`, so it returns an `ARMA`: the state holds the last `p+d`
levels and the last `q` innovations.
"""
function ARIMA(; phi::AbstractVector{<:Real}=Float64[], d::Integer=1,
               theta::AbstractVector{<:Real}=Float64[], sigma::Real=1.0, c::Real=0.0,
               check_args::Bool=true)
    d >= 0 || throw(ArgumentError("d must be ≥ 0, got $d"))
    a = [1; -phi]                        # coefficients of phi(B) = 1 - phi1*B - ...
    for _ in 1:d
        a = [a; 0] .- [0; a]             # multiply by (1 - B)
    end
    return ARMA(; phi=-a[2:end], theta, sigma, c, check_args)
end

params(k::ARMA) = (k.phi, k.theta, k.sigma, k.c)
partype(::ARMA{T}) where {T} = T

# the state equation
function _next(k::ARMA, z, ε)
    z_next = k.A * z .+ k.b .* ε
    z_next[1] += k.c
    return z_next
end

transition(k::ARMA, t::Integer, z::AbstractVector{<:Real}) =
    PushForward(Normal(0, k.sigma), ε -> _next(k, z, ε))

"""
    forecast(k::ARMA, z, s)

The exact law of the observed value `X[t+s]` given the state `z[t] = z`.
"""
function forecast(k::ARMA, z::AbstractVector{<:Real}, s::Integer)
    _checkhorizon(s)
    m = z
    V = zero(k.A)
    for _ in 1:s
        m = _next(k, m, 0)                               # mean of the state
        V = k.A * V * k.A' .+ k.sigma^2 .* (k.b * k.b')  # covariance of the state
    end
    return Normal(m[1], sqrt(V[1, 1]))
end

"""
    filter_series(k::ARMA, x) -> (state = z, loglik = ℓ)

Run an observed series through the model. Returns the augmented state at the last
observation (ready for `forecast` or `ForwardLaw`) and the conditional Gaussian
log-likelihood: it conditions on the first `p` values and starts the past
innovations at zero.
"""
function filter_series(k::ARMA, x::AbstractVector{<:Real})
    p = length(k.phi)
    length(x) >= p || throw(ArgumentError("need at least $p observations, got $(length(x))"))
    z = zeros(eltype(k.b), length(k.b))
    z[1:p] = x[p:-1:1]
    ℓ = zero(eltype(k.b))
    for y in x[p+1:end]
        m = _next(k, z, 0)[1]            # one-step forecast
        ℓ += logpdf(Normal(m, k.sigma), y)
        z = _next(k, z, y - m)           # y - m is the innovation
    end
    return (state=z, loglik=ℓ)
end

isstationary(k::ARMA) = maximum(abs, eigvals(k.A)) < UNIT_ROOT
