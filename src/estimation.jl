# Maximum likelihood estimation, generic over kernels.
#
# A kernel with scalar parameters becomes fittable by declaring, in its own file:
#   1. `paramspec(::Type{K})`: the estimated parameters and their domain;
#   2. `rebuild(kernel, p)`:   the kernel with the parameters in `p` (same `dt`);
#   3. `initial_model(K, paths; kwargs...)`: a starting point for the optimiser.

"""
    MarkovKernels.paramspec(::Type{K})

The estimated parameters of kernel type `K`, as a `NamedTuple` mapping each name to
its domain, `:positive` or `:real`. The names must be the first entries of `params(kernel)`,
in the same order.
"""
function paramspec end

"""
    MarkovKernels.rebuild(kernel, p::NamedTuple)

A kernel like `kernel` (same time step) with the estimated parameters `p`.
"""
function rebuild end

"""
    MarkovKernels.initial_model(K, paths; kwargs...)

A kernel of type `K` used as the starting point of `fit_mle(K, paths; kwargs...)`.
"""
function initial_model end

# ---- parameters <-> unconstrained vector the optimiser works on ----------------
_link(domain::Symbol, v)    = domain === :positive ? log(v) : float(v)
_invlink(domain::Symbol, v) = domain === :positive ? exp(v) : v

_paramnames(kernel::AbstractMarkovKernel) = keys(paramspec(typeof(kernel)))

function to_unconstrained(kernel::AbstractMarkovKernel)
    spec = paramspec(typeof(kernel))
    values = params(kernel)
    return Float64[_link(spec[i], values[i]) for i in 1:length(spec)]
end

function from_unconstrained(kernel::AbstractMarkovKernel, q::AbstractVector)
    spec = paramspec(typeof(kernel))
    values = ntuple(i -> _invlink(spec[i], q[i]), length(spec))
    return rebuild(kernel, NamedTuple{keys(spec)}(values))
end

# keeps the optimiser away from parameters that over- or underflow
function _isvalid(kernel::AbstractMarkovKernel, q)
    spec = paramspec(typeof(kernel))
    return all(isfinite, q) &&
           all(i -> spec[i] !== :positive || abs(q[i]) <= 30, 1:length(spec))
end

# a positive parameter below about 3e-7 or above 3e6: the optimiser has probably run
# into a flat region of the likelihood
function _atedge(kernel::AbstractMarkovKernel, q, i)
    spec = paramspec(typeof(kernel))
    return i <= length(spec) && spec[i] === :positive && abs(q[i]) > 15
end

# `initial_model` for the type of `kernel`, or `nothing` if there is none
function _datastart(kernel::AbstractMarkovKernel, paths)
    T = typeof(kernel)
    hasproperty(kernel, :dt) && hasmethod(initial_model, Tuple{Type{T},typeof(paths)}) || return nothing
    return initial_model(T, paths; dt=kernel.dt)
end

# ---- data: one path (vector) or several (matrix, (time, scenario)) --------------
_columns(x::AbstractVector) = (x,)
_columns(X::AbstractMatrix) = eachcol(X)

# all the (state, next state) pairs
_previous(paths) = reduce(vcat, [c[begin:end-1] for c in _columns(paths)])
_following(paths) = reduce(vcat, [c[begin+1:end] for c in _columns(paths)])

"""
    loglikelihood(kernel, path)
    loglikelihood(kernel, paths)

Log-likelihood of observations taken one time step apart, conditional on the first one:
a vector is one path, a matrix holds one path per column, `(time, scenario)`.
"""
function loglikelihood(kernel::AbstractMarkovKernel{Univariate}, paths::AbstractVecOrMat{<:Real})
    size(paths, 1) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    ℓ = 0.0
    for x in _columns(paths)
        for i in 1:length(x)-1
            ℓ += transition_logpdf(kernel, i - 1, x[begin+i-1], x[begin+i])
            ℓ == -Inf && return ℓ
        end
    end
    return ℓ
end

# ---- observations with gaps -------------------------------------------------------
"""
    loglikelihood(kernel, times, path)
    loglikelihood(kernel, times, paths)

Log-likelihood of observations taken at the time steps `times`, conditional on the first
one: `path[i]` is the state at step `times[i]`. The steps are strictly increasing integers,
in units of the model's `dt`, and they may skip values: a gap of `s` steps uses the exact
`s`-step law. For a matrix `(time, scenario)`, all paths are observed at the same `times`.

A kernel without an exact `s`-step law only accepts consecutive steps.

```julia
times = [0, 1, 2, 5, 6]                  # nothing observed at steps 3 and 4
loglikelihood(CIR(1.5, 0.04, 0.3; dt=1/252), times, [0.05, 0.051, 0.049, 0.046, 0.047])
```
"""
function loglikelihood(kernel::AbstractMarkovKernel{Univariate},
                       times::AbstractVector{<:Integer}, paths::AbstractVecOrMat{<:Real})
    _checktimes(times, paths)
    ℓ = 0.0
    for x in _columns(paths)
        for i in 1:length(x)-1
            t, s = times[begin+i-1], times[begin+i] - times[begin+i-1]
            ℓ += transition_logpdf(kernel, t, x[begin+i-1], x[begin+i], s)
            ℓ == -Inf && return ℓ
        end
    end
    return ℓ
end

function _checktimes(times, paths)
    length(times) == size(paths, 1) || throw(DimensionMismatch(
        "$(length(times)) times for $(size(paths, 1)) observations"))
    length(times) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    all(i -> times[i] > times[i-1], firstindex(times)+1:lastindex(times)) ||
        throw(ArgumentError("`times` must be strictly increasing"))
    return nothing
end

# observations and their time steps as one object, for the code that optimises
struct _Gapped{T<:AbstractVector{<:Integer},P<:AbstractVecOrMat{<:Real}}
    times::T
    paths::P
    function _Gapped(times, paths)
        _checktimes(times, paths)
        return new{typeof(times),typeof(paths)}(times, paths)
    end
end

loglikelihood(kernel::AbstractMarkovKernel{Univariate}, data::_Gapped) =
    loglikelihood(kernel, data.times, data.paths)

# `initial_model` assumes one step between observations: it is given the average gap
# as time step, and the parameters found are put on the model's own time step
function _gappedstart(::Type{K}, data::_Gapped; kwargs...) where {K}
    model = initial_model(K, data.paths; kwargs...)
    gap = (last(data.times) - first(data.times)) / (length(data.times) - 1)
    (gap > 1 && hasproperty(model, :dt)) || return model
    coarse = initial_model(K, data.paths; kwargs..., dt=gap * model.dt)
    names = _paramnames(model)
    return _with(model, NamedTuple{names}(params(coarse)[1:length(names)]))
end

function _datastart(kernel::AbstractMarkovKernel, data::_Gapped)
    T = typeof(kernel)
    hasproperty(kernel, :dt) &&
        hasmethod(initial_model, Tuple{Type{T},typeof(data.paths)}) || return nothing
    return _gappedstart(T, data; dt=kernel.dt)
end

# ---- closed-form estimates -------------------------------------------------------
# A model whose maximum likelihood estimator has a formula adds a method of
# `_closedform(kernel, data, fixed)`, in its own file. It returns the estimate, or
# `nothing` when the formula does not cover the case: the optimiser then takes over.
_closedform(kernel::AbstractMarkovKernel, data, fixed) = nothing

# the observed transitions: from `x[i]` to `y[i]` in `s[i]` time steps
_observed(paths) = (_previous(paths), _following(paths),
                    ones(Int, max(size(paths, 1) - 1, 0) * size(paths, 2)))
_observed(data::_Gapped) = (_previous(data.paths), _following(data.paths),
                            repeat(Int.(diff(data.times)), size(data.paths, 2)))

_positive(v) = isfinite(v) && v > 0

# ---- checks before a fit ----------------------------------------------------------
function _checkpaths(paths)
    size(paths, 1) >= 2 || throw(ArgumentError("a path needs at least 2 observations"))
    size(paths, 2) >= 1 || throw(ArgumentError("there is no path"))
    all(isfinite, paths) || throw(ArgumentError(
        "the observations contain NaN or Inf. For missing observations, remove them and " *
        "pass the time steps of the others: `fit_mle(K, times, path)`"))
    return nothing
end

# data for which the likelihood of `kernel` has no maximum: see src/models/checks.jl
_checkvariation(kernel::AbstractMarkovKernel, data, fixed) = nothing

# ---- optimisation ----------------------------------------------------------------
# the real method lives in ext/MarkovKernelsOptimExt.jl
_minimize(f, q0, optimizer) =
    error("fitting needs Optim.jl: add it to your environment and run `using Optim`")

# maximise the log-likelihood over the entries `free` of `q`, the others stay as given
function _maximise(kernel, paths, q, free, optimizer)
    full = copy(q)
    function nll(v)
        full[free] = v
        _isvalid(kernel, full) || return Inf
        ℓ = loglikelihood(from_unconstrained(kernel, full), paths)
        return isnan(ℓ) ? Inf : -ℓ
    end
    if isempty(free)
        return (q=full, loglik=-nll(Float64[]), converged=true)
    end
    v, value, converged = _minimize(nll, q[free], optimizer)
    full[free] = v
    return (q=full, loglik=-value, converged=converged)
end

# indices of the entries of the unconstrained vector that are estimated
function _free(kernel, q, fixed)
    isempty(fixed) && return collect(eachindex(q))
    names = _paramnames(kernel)
    all(in(names), keys(fixed)) || throw(ArgumentError(
        "unknown parameter in `fixed = $fixed`; $(nameof(typeof(kernel))) has $names"))
    return [i for i in eachindex(q) if !(names[i] in keys(fixed))]
end

# `kernel` with the values in `fixed`
function _with(kernel, fixed)
    isempty(fixed) && return kernel
    _free(kernel, to_unconstrained(kernel), fixed)          # checks the names
    names = _paramnames(kernel)
    current = NamedTuple{names}(params(kernel)[1:length(names)])
    return rebuild(kernel, merge(current, fixed))
end

"""
    fit_mle(K, paths; dt=1.0, fixed=(;), optimizer=nothing)
    fit_mle(initial_kernel, paths; fixed=(;), optimizer=nothing)

Maximum likelihood fit of a Markov kernel, conditional on the first observation of each
path. Returns the fitted kernel.

`BrownianMotion`, `GeometricBrownianMotion`, `OrnsteinUhlenbeck`,
`PoissonCountingProcess` and `FiniteStateMarkovChain` are estimated by their closed-form
formulas. Everything else is optimised numerically and requires `using Optim`.

- `K`: a kernel type such as `CIR`. The starting point is chosen from the data.
  Pass a kernel instead to choose the starting point yourself.
- `paths`: one path (vector) or several (matrix, `(time, scenario)`), observed every `dt`.
- `fixed`: parameters that are not estimated, e.g. `(kappa=1.5,)`.
- `optimizer`: any `Optim` optimizer. Giving one asks for a numerical fit even where there
  is a formula. The default of a numerical fit is `NelderMead()` up to 4 free parameters
  and `BFGS()` above.

If a fit started from a given kernel runs a parameter to the edge of its domain, the
data-based start is tried as well, and a warning is issued if the parameter stays there.

`FiniteStateMarkovChain` takes `nstates` (default: the largest observed state) instead of
`dt`, and `ContinuousTimeMarkovChain` takes both.

```julia
using Optim
model = fit_mle(CIR, path; dt=1/252)
params(model)        # (kappa, theta, sigma, dt)
```
"""
function fit_mle(init::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real};
                 fixed::NamedTuple=(;), optimizer=nothing)
    _checkpaths(paths)
    return _fit_mle(init, paths; fixed, optimizer)
end

# `data` is anything `loglikelihood(kernel, data)` accepts
function _fit_mle(init::AbstractMarkovKernel, data; fixed::NamedTuple, optimizer)
    start = _with(init, fixed)                               # checks the names in `fixed`
    _checkvariation(start, data, fixed)
    if optimizer === nothing
        exact = _closedform(start, data, fixed)
        exact !== nothing && isfinite(loglikelihood(exact, data)) && return exact
    end
    isfinite(loglikelihood(start, data)) ||
        throw(ArgumentError("the log-likelihood is not finite under the starting model: an " *
                            "observation is impossible, or has infinite density (CIR at 0)"))
    q = to_unconstrained(start)
    free = _free(start, q, fixed)
    best = _maximise(start, data, q, free, optimizer)

    # a poor start can drive a parameter to the edge of its domain, where the likelihood
    # is flat: then also fit from the data-based start and keep the better of the two
    atedge(q) = any(i -> _atedge(start, q, i), free)
    if atedge(best.q)
        other = _datastart(start, data)
        if other !== nothing
            retry = _maximise(start, data, to_unconstrained(_with(other, fixed)), free, optimizer)
            retry.loglik > best.loglik && (best = retry)
        end
        atedge(best.q) && @warn(
            "fit_mle: a parameter is at the edge of its domain; the data may not " *
            "determine it, or try another starting point")
    end
    best.converged || @warn "fit_mle: the optimiser did not converge"
    return from_unconstrained(start, best.q)
end

function fit_mle(::Type{K}, paths::AbstractVecOrMat{<:Real};
                 fixed::NamedTuple=(;), optimizer=nothing,
                 kwargs...) where {K<:AbstractMarkovKernel}
    _checkpaths(paths)
    return fit_mle(initial_model(K, paths; kwargs...), paths; fixed, optimizer)
end

"""
    fit_mle(K, times, paths; dt=1.0, fixed=(;), optimizer=nothing)
    fit_mle(initial_kernel, times, paths; fixed=(;), optimizer=nothing)

Maximum likelihood fit to observations with gaps: `paths[i]` is the state at step
`times[i]`, counted in units of `dt`. See [`loglikelihood`](@ref) with `times`.

```julia
# daily data with missing days: step = number of days since the first observation
times = Dates.value.(dates .- first(dates))
model = fit_mle(CIR, times, rates; dt=1/365)
```
"""
function fit_mle(init::AbstractMarkovKernel, times::AbstractVector{<:Integer},
                 paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;), optimizer=nothing)
    _checkpaths(paths)
    return _fit_mle(init, _Gapped(times, paths); fixed, optimizer)
end

function fit_mle(::Type{K}, times::AbstractVector{<:Integer}, paths::AbstractVecOrMat{<:Real};
                 fixed::NamedTuple=(;), optimizer=nothing,
                 kwargs...) where {K<:AbstractMarkovKernel}
    _checkpaths(paths)
    data = _Gapped(times, paths)
    return _fit_mle(_gappedstart(K, data; kwargs...), data; fixed, optimizer)
end

"""
    fit(K, paths; kwargs...)

Fit a kernel of type `K` to `paths`. Currently the same as [`fit_mle`](@ref).
"""
fit(::Type{K}, paths::AbstractVecOrMat{<:Real}; kwargs...) where {K<:AbstractMarkovKernel} =
    fit_mle(K, paths; kwargs...)
fit(::Type{K}, times::AbstractVector{<:Integer}, paths::AbstractVecOrMat{<:Real};
    kwargs...) where {K<:AbstractMarkovKernel} = fit_mle(K, times, paths; kwargs...)

# ---- profile likelihood ------------------------------------------------------------
"""
    profile_interval(model, paths, name; level=0.95, fixed=(;), optimizer=nothing)

Likelihood-ratio confidence interval `(lower, upper)` for the parameter `name` of a
fitted `model`: the values whose profile log-likelihood (the other parameters being
re-estimated) is within `quantile(Chisq(1), level) / 2` of the maximum.

A limit equal to the edge of the domain (`0.0`, `-Inf` or `Inf`) means that the data
do not bound the parameter on that side. Requires `using Optim`.

```julia
model = fit_mle(CIR, path; dt=1/252)
profile_interval(model, path, :kappa)
```
"""
function profile_interval(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real},
                          name::Symbol; level::Real=0.95, fixed::NamedTuple=(;),
                          optimizer=nothing)
    0 < level < 1 || throw(ArgumentError("`level` must be in (0, 1)"))
    names = _paramnames(model)
    i = findfirst(==(name), names)
    (i === nothing || name in keys(fixed)) && throw(ArgumentError(
        "`$name` is not an estimated parameter of $(nameof(typeof(model)))"))
    positive = paramspec(typeof(model))[i] === :positive

    q̂ = to_unconstrained(model)
    others = filter(!=(i), _free(model, q̂, fixed))
    threshold = loglikelihood(model, paths) - quantile(Chisq(1), level) / 2

    # the best parameters with entry `i` held at `v`, starting from `q`
    function profile(v, q)
        start = copy(q)
        start[i] = v
        return _maximise(model, paths, start, others, optimizer)
    end

    function limit(side)
        inside, q = q̂[i], q̂
        step = positive ? 0.25 : 0.25 * max(abs(q̂[i]), 1.0)
        for _ in 1:20
            v = inside + side * step
            positive && abs(v) > 30 && break
            res = profile(v, q)
            if res.loglik < threshold                       # crossed: bisect
                outside = v
                for _ in 1:14
                    mid = (inside + outside) / 2
                    r = profile(mid, q)
                    if r.loglik < threshold
                        outside = mid
                    else
                        inside, q = mid, r.q
                    end
                end
                return positive ? exp(inside) : inside
            end
            inside, q = v, res.q
            step *= 2
        end
        return side < 0 ? (positive ? 0.0 : -Inf) : Inf     # not bounded by the data
    end

    return (limit(-1), limit(1))
end
