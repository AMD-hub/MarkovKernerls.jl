# Fitted models side by side: log-likelihood, AIC and BIC on the same data.

"""
    ModelComparison

Result of [`compare_models`](@ref). The models are in `models`, best first. Query it with
`loglikelihood`, `dof`, `aic`, `bic` (one value per model, in that order), `nobs` and
`coeftable`.
"""
struct ModelComparison
    models::Vector{AbstractMarkovKernel}
    loglik::Vector{Float64}
    dof::Vector{Int}
    nobs::Int
    by::Symbol
end

# a model, or `model => fixed` for a model fitted with parameters held fixed
_modelfixed(model::AbstractMarkovKernel) = (model, (;))
_modelfixed(pair::Pair{<:AbstractMarkovKernel,<:NamedTuple}) = (pair.first, pair.second)
_modelfixed(x) = throw(ArgumentError(
    "expected a fitted model or `model => fixed`, got $(repr(x))"))

_support(::AbstractMarkovKernel{F,V}) where {F,V} = V

function _compare(entries, data, nobs, by)
    by in (:aic, :bic) || throw(ArgumentError("`by` must be :aic or :bic, got :$by"))
    pairs = [_modelfixed(e) for e in entries]
    isempty(pairs) && throw(ArgumentError("no model to compare"))
    models = AbstractMarkovKernel[first(p) for p in pairs]
    # a density and a probability are not on the same scale
    allequal(map(_support, models)) || throw(ArgumentError(
        "cannot compare models of discrete and of continuous states"))
    steps = [m.dt for m in models if hasproperty(m, :dt)]
    isempty(steps) || all(≈(first(steps)), steps) || throw(ArgumentError(
        "the models have different time steps `dt`"))

    loglik = Float64[loglikelihood(m, data...) for m in models]
    k = Int[_dof(m, fixed) for (m, fixed) in pairs]
    criterion = by === :aic ? 2 .* k .- 2 .* loglik : k .* log(nobs) .- 2 .* loglik
    order = sortperm(criterion)
    return ModelComparison(models[order], loglik[order], k[order], nobs, by)
end

"""
    compare_models(models, paths; by=:aic)
    compare_models(models, times, paths; by=:aic)

Table of the log-likelihood, AIC and BIC of fitted models on the same data, best first
according to `by` (`:aic` or `:bic`); smaller is better. `models` is a vector or tuple of
kernels, each fitted to these data with [`fit_mle`](@ref). Write `model => fixed` for a
model fitted with `fixed`, so that the held parameters are not counted. `times` is for
observations with gaps, see [`loglikelihood`](@ref).

The criteria rank the models given; they do not say that the best one describes the data
well. Check it with [`pit_test`](@ref).

```julia
models = [fit_mle(K, path; dt=1/252) for K in (OrnsteinUhlenbeck, CIR, ThreeHalves)]
compare_models(models, path)
```
"""
compare_models(models::Union{AbstractVector,Tuple}, paths::AbstractVecOrMat{<:Real};
               by::Symbol=:aic) =
    _compare(models, (paths,), (size(paths, 1) - 1) * size(paths, 2), by)

compare_models(models::Union{AbstractVector,Tuple}, times::AbstractVector{<:Integer},
               paths::AbstractVecOrMat{<:Real}; by::Symbol=:aic) =
    _compare(models, (times, paths), (size(paths, 1) - 1) * size(paths, 2), by)

# ---- StatsAPI ------------------------------------------------------------------------
loglikelihood(c::ModelComparison) = copy(c.loglik)
dof(c::ModelComparison) = copy(c.dof)
nobs(c::ModelComparison) = c.nobs
aic(c::ModelComparison) = 2 .* c.dof .- 2 .* c.loglik
bic(c::ModelComparison) = c.dof .* log(c.nobs) .- 2 .* c.loglik

# the difference with the smallest value: 0 for the best model
_delta(v) = v .- minimum(v)

function coeftable(c::ModelComparison)
    a, b = aic(c), bic(c)
    names = [string(nameof(typeof(m))) for m in c.models]
    return CoefTable(Any[c.dof, c.loglik, a, _delta(a), b, _delta(b)],
                     ["df", "Log-likelihood", "AIC", "ΔAIC", "BIC", "ΔBIC"], names)
end
