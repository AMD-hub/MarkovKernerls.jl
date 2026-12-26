# Model checking with the probability integral transform (Rosenblatt, 1952;
# Diebold, Gunther and Tay, 1998): if the model is right, F(X[t] | X[t-1]) are
# independent Uniform(0, 1) variables.

"""
    pit(kernel, path; rng=Random.default_rng())
    pit(kernel, paths; rng=Random.default_rng())

Probability integral transform of observations taken one time step apart: the position
`u = F(x[i+1] | x[i])` of each observation in the law the kernel predicted for it.
A vector is one path and a matrix holds one path per column, `(time, scenario)`; the
result has one row less.

If the model is right, the values are independent `Uniform(0, 1)`. For discrete states
(integer support) the jumps of the CDF are randomised with `rng`:
`u = F(y - 1) + V * P(y)`, with `V` uniform on `(0, 1)`.

```julia
u = pit(model, path)
[count(v -> b-1 <= 10v < b, u) for b in 1:10]     # histogram, 10 bins
```
"""
function pit(kernel::AbstractMarkovKernel{Univariate}, paths::AbstractVecOrMat{<:Real};
             rng::AbstractRNG=default_rng())
    size(paths, 1) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    u = zeros(size(paths, 1) - 1, size(paths)[2:end]...)
    for (ucol, x) in zip(_columns(u), _columns(paths))
        for i in 1:length(x)-1
            law = _law(kernel, i - 1, x[begin+i-1], 1)
            ucol[i] = _pit(law, x[begin+i], rng)
        end
    end
    return u
end

_pit(law::UnivariateDistribution{Continuous}, y, rng) = cdf(law, y)
_pit(law::UnivariateDistribution{Discrete}, y, rng) = cdf(law, y - 1) + rand(rng) * pdf(law, y)

# ---- test statistics ---------------------------------------------------------------
# Kolmogorov-Smirnov distance to Uniform(0, 1)
function _ksuniform(u)
    v = sort(vec(u))
    n = length(v)
    return maximum(max(i / n - v[i], v[i] - (i - 1) / n) for i in 1:n)
end

# Ljung-Box statistic; lags never run across two paths
function _ljungbox(z, lags)
    n = length(z)
    center = sum(z) / n
    total = sum(abs2, z .- center)
    q = 0.0
    for k in 1:lags
        cross = sum(sum((c[i] - center) * (c[i-k] - center) for i in k+1:length(c))
                    for c in _columns(z))
        q += abs2(cross / total) / (n - k)
    end
    return n * (n + 2) * q
end

function _pitstatistics(u, lags)
    scores = quantile.(Normal(), clamp.(u, eps(), 1 - eps()))
    return [_ksuniform(u), _ljungbox(scores, lags), _ljungbox(abs.(u .- 0.5), lags)]
end

# paths simulated from `kernel` with the shape and starting values of `paths`
function _simulate_like(kernel, paths, rng)
    steps = size(paths, 1) - 1
    columns = [rand(rng, ForwardLaw(kernel, 0, x[begin], 1:steps)) for x in _columns(paths)]
    return paths isa AbstractVector ? only(columns) : reduce(hcat, columns)
end

"""
    PITTest

Result of [`pit_test`](@ref): the tests `uniformity`, `dependence` and `clustering`, each a
`(statistic, pvalue)` pair, with the `lags` and `nboot` used. Like a `NamedTuple` of the
three tests, it can be indexed, iterated and read with `pairs`.
"""
struct PITTest
    uniformity::@NamedTuple{statistic::Float64, pvalue::Float64}
    dependence::@NamedTuple{statistic::Float64, pvalue::Float64}
    clustering::@NamedTuple{statistic::Float64, pvalue::Float64}
    lags::Int
    nboot::Int
end

# the three tests behave as a collection; `lags` and `nboot` are settings
Base.keys(::PITTest) = (:uniformity, :dependence, :clustering)
Base.length(::PITTest) = 3
Base.getindex(r::PITTest, i::Symbol) = i in keys(r) ? getfield(r, i) : throw(KeyError(i))
Base.getindex(r::PITTest, i::Integer) = getfield(r, keys(r)[i])
Base.iterate(r::PITTest, i::Int=1) = i > 3 ? nothing : (r[i], i + 1)

"""
    pit_test(model, paths; lags=10, nboot=199, refit=true, fixed=(;),
             optimizer=nothing, rng=Random.default_rng())

Test whether `model` describes `paths`, using the [`pit`](@ref) values `u`. Returns a
[`PITTest`](@ref) with three tests, each with a `statistic` and a `pvalue`:

- `uniformity`: Kolmogorov-Smirnov distance of `u` to `Uniform(0, 1)`;
- `dependence`: Ljung-Box statistic of the normal scores of `u` (missed dynamics in the
  direction of the moves);
- `clustering`: Ljung-Box statistic of `abs(u - 0.5)` (changing volatility).

A small p-value is evidence against the model. A large one does not prove it right.

P-values come from a parametric bootstrap: `nboot` data sets are simulated from `model`
and tested in the same way. The smallest possible p-value is `1 / (nboot + 1)`.

- `refit=true`: `model` was estimated on `paths` with [`fit_mle`](@ref), so it is
  estimated again on each simulated data set (needs `using Optim`). Pass the same
  `fixed` as in the original fit.
- `refit=false`: the parameters of `model` did not come from `paths`.

```julia
model = fit_mle(CIR, path; dt=1/252)
pit_test(model, path)
```
"""
function pit_test(model::AbstractMarkovKernel{Univariate}, paths::AbstractVecOrMat{<:Real};
                  lags::Integer=10, nboot::Integer=199, refit::Bool=true,
                  fixed::NamedTuple=(;), optimizer=nothing,
                  rng::AbstractRNG=default_rng())
    1 <= lags < size(paths, 1) - 1 || throw(ArgumentError(
        "`lags` must be between 1 and the number of steps minus 1"))
    nboot >= 1 || throw(ArgumentError("`nboot` must be at least 1"))

    # a degenerate fit (e.g. CIR with theta = 0) simulates data it cannot be fitted to
    degenerate = ArgumentError(
        "cannot bootstrap: a fitted parameter is at the edge of its domain. Hold it " *
        "`fixed`, use more data, or pass `refit=false` (p-values then ignore estimation)")
    if refit
        q = to_unconstrained(model)
        any(i -> _atedge(model, q, i), _free(model, q, fixed)) && throw(degenerate)
    end

    observed = _pitstatistics(pit(model, paths; rng), lags)
    exceed = zeros(Int, 3)
    for _ in 1:nboot
        simulated = _simulate_like(model, paths, rng)
        refit && !isfinite(loglikelihood(model, simulated)) && throw(degenerate)
        estimate = refit ? fit_mle(model, simulated; fixed, optimizer) : model
        exceed .+= _pitstatistics(pit(estimate, simulated; rng), lags) .>= observed
    end

    result(i) = (statistic=observed[i], pvalue=(1 + exceed[i]) / (1 + nboot))
    return PITTest(result(1), result(2), result(3), lags, nboot)
end

# ---- mean reversion --------------------------------------------------------------------
# t statistic of (b - 1) in the regression  x[t+1] = a + b*x[t] + noise
function _dickeyfuller(X::AbstractMatrix)
    n = (size(X, 1) - 1) * size(X, 2)
    mx = my = 0.0
    for j in axes(X, 2), i in 1:size(X, 1)-1
        mx += X[i, j]
        my += X[i+1, j]
    end
    mx /= n
    my /= n
    sxx = sxy = syy = 0.0
    for j in axes(X, 2), i in 1:size(X, 1)-1
        dx, dy = X[i, j] - mx, X[i+1, j] - my
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
    end
    b = sxy / sxx
    rss = max(syy - b * sxy, 0.0)
    return (b - 1) / sqrt(rss / (n - 2) / sxx)
end

"""
    mean_reversion_test(paths; nboot=9999, rng=default_rng())

Test of the null hypothesis "no mean reversion" (`kappa = 0`, a driftless random walk)
against mean reversion, for observations at a constant time step. Returns
`(statistic, pvalue)`: a small p-value is evidence of mean reversion.

The statistic is the Dickey-Fuller t value. It does not follow a normal or Student law
under the null, so its p-value is obtained by simulating `nboot` random walks.

It assumes Gaussian increments with constant volatility, as in
[`OrnsteinUhlenbeck`](@ref). Do not use it on data whose volatility depends on the level,
such as [`CIR`](@ref) data: in simulations without mean reversion it then raised a false
alarm far more often than announced (39 % instead of 5 % over 10 years of daily data).

A large p-value is weak evidence: with `kappa = 2` and five years of daily data the test
detects the mean reversion only about one time in four.
"""
function mean_reversion_test(paths::AbstractVecOrMat{<:Real}; nboot::Integer=9999,
                             rng::AbstractRNG=default_rng())
    X = reshape(float.(paths), size(paths, 1), size(paths, 2))
    size(X, 1) >= 4 || throw(ArgumentError("a path needs at least 4 observations"))
    nboot >= 1 || throw(ArgumentError("`nboot` must be positive"))
    statistic = _dickeyfuller(X)
    isfinite(statistic) || throw(ArgumentError("the paths are constant or deterministic"))

    σ = sqrt(sum(abs2, diff(X; dims=1)) / ((size(X, 1) - 1) * size(X, 2)))
    Y = similar(X)
    lower = 0
    for _ in 1:nboot
        for j in axes(Y, 2)
            Y[1, j] = X[1, j]
            for i in 2:size(Y, 1)
                Y[i, j] = Y[i-1, j] + σ * randn(rng)
            end
        end
        lower += _dickeyfuller(Y) <= statistic
    end
    return (statistic=statistic, pvalue=(1 + lower) / (1 + nboot))
end
