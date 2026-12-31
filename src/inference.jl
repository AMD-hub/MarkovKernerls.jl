# Standard errors, p-values and information criteria for a fitted kernel.
#
# Standard errors come from the observed information (minus the Hessian of the
# log-likelihood at the maximum), computed by finite differences in the unconstrained
# coordinates and mapped back to the parameters by the delta method.

# ---- numerical derivatives -------------------------------------------------------
# gradient and Hessian of `f` at `q`; each step is about 1/20 of a standard error
function _derivatives(f, q::Vector{Float64})
    n = length(q)
    center = f(q)
    shifted(i, a, j=i, b=0.0) = (v = copy(q); v[i] += a; v[j] += b; f(v))
    h = [1e-3 * max(1.0, abs(x)) for x in q]
    for i in 1:n, _ in 1:2
        c = -(shifted(i, h[i]) - 2center + shifted(i, -h[i])) / h[i]^2
        isfinite(c) && c > 0 && (h[i] = clamp(0.05 / sqrt(c), 1e-7, 0.5))
    end
    g, H = zeros(n), zeros(n, n)
    for i in 1:n
        up, down = shifted(i, h[i]), shifted(i, -h[i])
        g[i] = (up - down) / 2h[i]
        H[i, i] = (up - 2center + down) / h[i]^2
        for j in 1:i-1
            H[i, j] = H[j, i] = (shifted(i, h[i], j, h[j]) - shifted(i, h[i], j, -h[j]) -
                                 shifted(i, -h[i], j, h[j]) + shifted(i, -h[i], j, -h[j])) /
                                (4h[i] * h[j])
        end
    end
    return g, H
end

_warnedge() = @warn(
    "a parameter is at the edge of its domain: it gets no standard error, and the " *
    "other standard errors treat it as known")

# fill the block `inner` of `V` with the covariance of the estimates, from the observed
# information in the entries `inner` of the unconstrained vector `q`. `J` holds the
# derivative of each of these parameters with respect to its entry (delta method)
function _observedvcov!(V, model, paths, q, inner, J)
    isempty(inner) && return V
    full = copy(q)
    ℓ(v) = (full[inner] = v; loglikelihood(from_unconstrained(model, full), paths))
    g, H = _derivatives(ℓ, q[inner])
    C = cholesky(Symmetric(-H); check=false)
    if all(isfinite, H) && issuccess(C)
        Vq = inv(C)
        # distance to the maximum, measured in standard errors
        distance = sqrt(max(dot(g, Vq * g), 0.0))
        distance > 0.2 && @warn(
            "the model is not at the maximum of the likelihood for these data: " *
            "standard errors and p-values assume a maximum likelihood fit " *
            "(with the same `fixed`)", distance)
        V[inner, inner] = J .* Vq .* J'
    else
        @warn "the log-likelihood is not curved downwards here: no standard errors " *
              "(not a maximum, or the data do not identify the parameters)"
    end
    return V
end

# ---- what each kernel contributes --------------------------------------------------
# names, estimates and domains of the parameters, which of them are fixed, their
# covariance matrix (NaN where it is not available) and the number of estimated ones
function _inference(model::AbstractMarkovKernel, paths; fixed::NamedTuple=(;))
    names = collect(_paramnames(model))
    domains = collect(Symbol, values(paramspec(typeof(model))))
    estimate = Float64[params(model)[i] for i in eachindex(names)]
    q = to_unconstrained(model)
    free = _free(model, q, fixed)
    for (name, v) in pairs(fixed)
        estimate[findfirst(==(name), names)] ≈ v || throw(ArgumentError(
            "`fixed` says $name = $v, but the model has another value"))
    end

    V = fill(NaN, length(names), length(names))
    inner = [i for i in free if !_atedge(model, q, i)]
    length(inner) < length(free) && _warnedge()
    _observedvcov!(V, model, paths, q, inner,
                   [domains[i] === :positive ? estimate[i] : 1.0 for i in inner])
    isfixed = [!(i in free) for i in eachindex(names)]
    return (names=string.(names), estimate=estimate, domains=domains, isfixed=isfixed,
            vcov=V, dof=length(free))
end

# the chain has closed forms: each row of P is a multinomial proportion
function _inference(chain::FiniteStateMarkovChain, paths; fixed::NamedTuple=(;))
    isempty(fixed) || throw(ArgumentError("`fixed` is not available for a FiniteStateMarkovChain"))
    m = nstates(chain)
    counts = zeros(Int, m, m)
    for x in _columns(paths), i in 1:length(x)-1
        counts[x[begin+i-1], x[begin+i]] += 1
    end
    P = chain.P
    V = fill(NaN, m^2, m^2)
    index(i, j) = (i - 1) * m + j
    off = false
    for i in 1:m
        n = sum(@view counts[i, :])
        n == 0 && continue
        inner = [j for j in 1:m if 0 < counts[i, j] < n]
        for j in inner
            off |= abs(P[i, j] - counts[i, j] / n) > 0.2 * sqrt(P[i, j] * (1 - P[i, j]) / n)
            for k in inner
                V[index(i, j), index(i, k)] = ((j == k) * P[i, j] - P[i, j] * P[i, k]) / n
            end
        end
    end
    off && @warn "the transition matrix is not the maximum likelihood estimate for these data"
    return (names=["P[$i,$j]" for i in 1:m for j in 1:m],
            estimate=[P[i, j] for i in 1:m for j in 1:m],
            domains=fill(:probability, m^2), isfixed=fill(false, m^2), vcov=V,
            dof=m * (m - 1))
end

# the generator has no closed form: numerical information in the off-diagonal rates
function _inference(chain::ContinuousTimeMarkovChain, paths; fixed::NamedTuple=(;))
    isempty(fixed) || throw(ArgumentError("`fixed` is not available for a ContinuousTimeMarkovChain"))
    m = nstates(chain)
    rates = _offdiagonal(m)
    estimate = Float64[chain.Q[i, j] for (i, j) in rates]
    visits = zeros(Int, m)
    for x in _columns(paths), i in 1:length(x)-1
        visits[x[begin+i-1]] += 1
    end
    # a rate that would give almost no jump over the whole data is at zero
    inner = [k for (k, (i, _)) in enumerate(rates) if estimate[k] * chain.dt * visits[i] > 0.01]
    length(inner) < length(rates) && _warnedge()
    V = fill(NaN, length(rates), length(rates))
    _observedvcov!(V, chain, paths, to_unconstrained(chain), inner, estimate[inner])
    return (names=["Q[$i,$j]" for (i, j) in rates], estimate=estimate,
            domains=fill(:positive, length(rates)), isfixed=fill(false, length(rates)),
            vcov=V, dof=length(rates))
end

# ---- the summary ---------------------------------------------------------------------
"""
    FitSummary

Result of [`fit_summary`](@ref): estimates, standard errors, tests, confidence intervals
and information criteria. Query it with `coef`, `coefnames`, `stderror`, `vcov`,
`confint`, `coeftable`, `loglikelihood`, `aic`, `aicc`, `bic`, `nobs` and `dof`.
The p-values are in its field `pvalue`.
"""
struct FitSummary{K<:AbstractMarkovKernel}
    model::K
    names::Vector{String}
    domains::Vector{Symbol}
    isfixed::Vector{Bool}
    estimate::Vector{Float64}
    stderr::Vector{Float64}
    nullvalue::Vector{Float64}
    z::Vector{Float64}
    pvalue::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    vcov::Matrix{Float64}
    level::Float64
    loglik::Float64
    nobs::Int
    dof::Int
    nboot::Int
end

# hypothesised values: 0 for a parameter that can take any sign, none otherwise
function _nullvalues(names, domains, null::NamedTuple)
    values = [d === :real ? 0.0 : NaN for d in domains]
    for (name, v) in pairs(null)
        i = findfirst(==(string(name)), names)
        i === nothing && throw(ArgumentError("unknown parameter `$name` in `null`"))
        inside = domains[i] === :real || (domains[i] === :positive && v > 0)
        inside || throw(ArgumentError(
            "cannot test $name = $v: it is on the edge of the domain or outside it, where " *
            "the normal approximation behind this p-value does not hold. To test for " *
            "mean reversion (kappa = 0) in Ornstein-Uhlenbeck data, use `mean_reversion_test`"))
        values[i] = v
    end
    return values
end

# confidence interval on the scale where the normal approximation respects the domain
function _interval(domain, estimate, se, z)
    domain === :real && return (estimate - z * se, estimate + z * se)
    domain === :positive && return (estimate * exp(-z * se / estimate),
                                    estimate * exp(z * se / estimate))
    logit = log(estimate / (1 - estimate))
    half = z * se / (estimate * (1 - estimate))
    return (inv(1 + exp(half - logit)), inv(1 + exp(-half - logit)))
end

# ---- parametric bootstrap --------------------------------------------------------------
# the scale on which a parameter is closest to normal
_scaled(domain, x) = domain === :positive ? log(x) : x
_scaledse(domain, estimate, se) = domain === :positive ? se / estimate : se

# t statistics, around `center`, of refits to data simulated from `generator`
# (a row of NaN marks a simulated set that could not be fitted)
function _bootstrap_t(generator, paths, center, domains; nboot, fixed, optimizer, rng)
    T = fill(NaN, nboot, length(domains))
    for b in 1:nboot
        simulated = _simulate_like(generator, paths, rng)
        isfinite(loglikelihood(generator, simulated)) || continue
        info = with_logger(NullLogger()) do
            refit = fit_mle(generator, simulated; fixed, optimizer)
            _inference(refit, simulated; fixed)
        end
        for i in eachindex(domains)
            se = _scaledse(domains[i], info.estimate[i], sqrt(info.vcov[i, i]))
            T[b, i] = (_scaled(domains[i], info.estimate[i]) - _scaled(domains[i], center[i])) / se
        end
    end
    return T
end

# replace the large-sample p-values and intervals by bootstrap-t ones
function _bootstrap!(pvalue, bounds, model, paths, info, se, nullvalue;
                     level, nboot, fixed, optimizer, rng)
    estimated = [i for i in eachindex(se) if !isnan(se[i])]
    isempty(estimated) && return nothing
    options = (; nboot, optimizer, rng)

    T = _bootstrap_t(model, paths, info.estimate, info.domains; fixed, options...)
    α = 1 - level
    for i in estimated
        d, v = info.domains[i], info.estimate[i]
        t = filter(!isnan, T[:, i])
        if length(t) < (1 - α / 2) * nboot
            @warn "$(info.names[i]): many simulated data sets could not be fitted, " *
                  "no bootstrap interval"
            bounds[i] = (NaN, NaN)
            continue
        end
        low, high = quantile(t, [α / 2, 1 - α / 2])
        center, scale = _scaled(d, v), _scaledse(d, v, se[i])
        limits = (center - high * scale, center - low * scale)
        bounds[i] = d === :positive ? exp.(limits) : limits
    end

    # p-values: simulate from the best model satisfying each null hypothesis
    names = _paramnames(model)
    for i in estimated
        isnan(nullvalue[i]) && continue
        restricted = merge(fixed, NamedTuple{(names[i],)}((nullvalue[i],)))
        generator = with_logger(NullLogger()) do
            fit_mle(model, paths; fixed=restricted, optimizer)
        end
        T0 = _bootstrap_t(generator, paths, [j == i ? nullvalue[i] : info.estimate[j]
                                             for j in eachindex(se)], info.domains;
                          fixed, options...)
        d, v = info.domains[i], info.estimate[i]
        observed = (_scaled(d, v) - _scaled(d, nullvalue[i])) / _scaledse(d, v, se[i])
        extreme = count(t -> isnan(t) || abs(t) >= abs(observed), @view T0[:, i])
        pvalue[i] = (1 + extreme) / (1 + nboot)
    end
    return nothing
end

"""
    fit_summary(model, paths; level=0.95, fixed=(;), null=(;),
                nboot=0, optimizer=nothing, rng=default_rng())

Summary of a model fitted by maximum likelihood, in the style of R's `summary`: for each
parameter the estimate, standard error, z value, p-value and confidence interval, then the
log-likelihood, AIC and BIC.

- `model`: the result of [`fit_mle`](@ref) on the same `paths`.
- `fixed`: the same as in `fit_mle`.
- `null`: hypothesised values, e.g. `(theta=0.03,)`. By default a parameter that can take
  any sign is tested against 0. A positive parameter has no default test, because 0 is the
  edge of its domain. Its interval is computed on the logarithm, to stay
  positive, and its z value is not: near the 5 % level the two can disagree.

- `nboot`: with 0, p-values and intervals are large-sample (Wald) approximations. With a
  positive number, such as 199, they come from a parametric bootstrap (bootstrap-t),
  which is slower and more reliable. `optimizer` and `rng` are used only then.

The Wald approximation is poor for the parameters of mean-reverting models on histories
of a few years: the test of the long-run mean `theta` rejects a true value far more often
than announced. Use `nboot` there. See also [`profile_interval`](@ref).

```julia
model = fit_mle(OrnsteinUhlenbeck, path; dt=1/252)
s = fit_summary(model, path)
s.pvalue
aic(s), bic(s)
```
"""
function fit_summary(model::AbstractMarkovKernel{Univariate}, paths::AbstractVecOrMat{<:Real};
                     level::Real=0.95, fixed::NamedTuple=(;), null::NamedTuple=(;),
                     nboot::Integer=0, optimizer=nothing, rng::AbstractRNG=default_rng())
    0 < level < 1 || throw(ArgumentError("`level` must be in (0, 1)"))
    nboot == 0 || nboot >= 19 || throw(ArgumentError("`nboot` must be 0 or at least 19"))
    nboot == 0 || !(model isa Union{FiniteStateMarkovChain,ContinuousTimeMarkovChain}) ||
        throw(ArgumentError("`nboot` is not available for a $(nameof(typeof(model)))"))
    loglik = loglikelihood(model, paths)
    isfinite(loglik) || throw(ArgumentError("the log-likelihood is not finite for these data"))
    info = _inference(model, paths; fixed)
    nullvalue = _nullvalues(info.names, info.domains, null)
    se = [sqrt(info.vcov[i, i]) for i in eachindex(info.names)]
    # not on the logarithm, unlike the intervals of positive parameters: in simulations that
    # rejects a true `kappa` two to four times as often (docs/src/inference.md)
    z = (info.estimate .- nullvalue) ./ se
    pvalue = [isnan(v) ? NaN : 2 * ccdf(Normal(), abs(v)) for v in z]
    zlevel = quantile(Normal(), (1 + level) / 2)
    bounds = [isnan(se[i]) ? (NaN, NaN) :
              _interval(info.domains[i], info.estimate[i], se[i], zlevel)
              for i in eachindex(se)]
    nboot > 0 && _bootstrap!(pvalue, bounds, model, paths, info, se, nullvalue;
                             level, nboot, fixed, optimizer, rng)
    return FitSummary(model, info.names, info.domains, info.isfixed, info.estimate, se,
                      nullvalue, z, pvalue, first.(bounds), last.(bounds), info.vcov,
                      Float64(level), loglik, (size(paths, 1) - 1) * size(paths, 2), info.dof, nboot)
end

# ---- StatsAPI ------------------------------------------------------------------------
coef(s::FitSummary) = copy(s.estimate)
coefnames(s::FitSummary) = copy(s.names)
stderror(s::FitSummary) = copy(s.stderr)
vcov(s::FitSummary) = copy(s.vcov)
confint(s::FitSummary) = hcat(s.lower, s.upper)
loglikelihood(s::FitSummary) = s.loglik
nobs(s::FitSummary) = s.nobs
dof(s::FitSummary) = s.dof
aic(s::FitSummary) = 2 * s.dof - 2 * s.loglik
aicc(s::FitSummary) = aic(s) + 2 * s.dof * (s.dof + 1) / (s.nobs - s.dof - 1)
bic(s::FitSummary) = s.dof * log(s.nobs) - 2 * s.loglik

_percent(level) = isinteger(round(100level; digits=8)) ? string(round(Int, 100level)) :
                  string(100level)

function coeftable(s::FitSummary)
    l = _percent(s.level)
    return CoefTable(Any[s.estimate, s.stderr, s.z, s.pvalue, s.lower, s.upper],
                     ["Estimate", "Std. Error", "z value", "Pr(>|z|)",
                      "Lower $l%", "Upper $l%"],
                     s.names, 4, 3)
end

"""
    stderror(model, paths; fixed=(;))
    vcov(model, paths; fixed=(;))
    confint(model, paths; level=0.95, fixed=(;))
    coeftable(model, paths; level=0.95, fixed=(;), null=(;))

The parts of [`fit_summary`](@ref), with the usual StatsAPI names. `confint` returns a
matrix with one row `(lower, upper)` per parameter.
"""
vcov(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;)) =
    vcov(fit_summary(model, paths; fixed))
stderror(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;)) =
    stderror(fit_summary(model, paths; fixed))
confint(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real};
        level::Real=0.95, fixed::NamedTuple=(;)) = confint(fit_summary(model, paths; level, fixed))
coeftable(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real};
          level::Real=0.95, fixed::NamedTuple=(;), null::NamedTuple=(;)) =
    coeftable(fit_summary(model, paths; level, fixed, null))

"""
    aic(model, paths; fixed=(;))
    aicc(model, paths; fixed=(;))
    bic(model, paths; fixed=(;))

Information criteria of a fitted model: smaller is better. Compare models only on the same
data.
"""
function aic(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;))
    return 2 * _dof(model, fixed) - 2 * loglikelihood(model, paths)
end
function aicc(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;))
    k, n = _dof(model, fixed), (size(paths, 1) - 1) * size(paths, 2)
    return aic(model, paths; fixed) + 2k * (k + 1) / (n - k - 1)
end
function bic(model::AbstractMarkovKernel, paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;))
    n = (size(paths, 1) - 1) * size(paths, 2)
    return _dof(model, fixed) * log(n) - 2 * loglikelihood(model, paths)
end

"""
    aic(model, times, paths; fixed=(;))
    aicc(model, times, paths; fixed=(;))
    bic(model, times, paths; fixed=(;))

The information criteria for observations with gaps, see [`loglikelihood`](@ref).
"""
aic(model::AbstractMarkovKernel, times::AbstractVector{<:Integer},
    paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;)) =
    2 * _dof(model, fixed) - 2 * loglikelihood(model, times, paths)
function aicc(model::AbstractMarkovKernel, times::AbstractVector{<:Integer},
              paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;))
    k, n = _dof(model, fixed), (size(paths, 1) - 1) * size(paths, 2)
    return aic(model, times, paths; fixed) + 2k * (k + 1) / (n - k - 1)
end
function bic(model::AbstractMarkovKernel, times::AbstractVector{<:Integer},
             paths::AbstractVecOrMat{<:Real}; fixed::NamedTuple=(;))
    n = (size(paths, 1) - 1) * size(paths, 2)
    return _dof(model, fixed) * log(n) - 2 * loglikelihood(model, times, paths)
end

# number of estimated parameters
_dof(model::AbstractMarkovKernel, fixed) =
    length(_free(model, to_unconstrained(model), fixed))
_dof(chain::FiniteStateMarkovChain, fixed) = nstates(chain) * (nstates(chain) - 1)

# ---- printing ------------------------------------------------------------------------
_number(x) = isnan(x) ? "-" : @sprintf("%.5g", x)
_pstring(p) = isnan(p) ? "-" : p < 2e-16 ? "<2e-16" : @sprintf("%.3g", p)
_stars(p) = isnan(p) ? "" : p < 0.001 ? "***" : p < 0.01 ? "**" : p < 0.05 ? "*" :
            p < 0.1 ? "." : ""

function Base.show(io::IO, ::MIME"text/plain", s::FitSummary)
    name = nameof(typeof(s.model))
    l = _percent(s.level)
    println(io, name, " fitted by maximum likelihood, ", s.nobs, " transitions\n")
    header = ["", "Estimate", "Std. Error", "z value", "Pr(>|z|)", "", "Lower $l%", "Upper $l%"]
    rows = [[s.names[i], _number(s.estimate[i]),
             s.isfixed[i] ? "fixed" : _number(s.stderr[i]), _number(s.z[i]),
             _pstring(s.pvalue[i]), _stars(s.pvalue[i]),
             _number(s.lower[i]), _number(s.upper[i])] for i in eachindex(s.names)]
    width = [maximum(length, [header[c]; [r[c] for r in rows]]) for c in eachindex(header)]
    for row in [[header]; rows]
        cells = [c in (1, 6) ? rpad(row[c], width[c]) : lpad(row[c], width[c])
                 for c in eachindex(row)]
        println(io, rstrip(join(cells, "  ")))
    end
    any(!isnan, s.pvalue) &&
        println(io, "---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")
    tested = findall(!isnan, s.nullvalue)
    isempty(tested) || println(io, "Tested: ",
        join(["$(s.names[i]) = $(_number(s.nullvalue[i]))" for i in tested], ", "))
    any(i -> s.domains[i] === :positive && isnan(s.nullvalue[i]) && !s.isfixed[i],
        eachindex(s.names)) &&
        println(io, "No p-value for positive parameters: 0 is the edge of their domain.")
    s.nboot > 0 &&
        println(io, "p-values and intervals from a parametric bootstrap, nboot = ", s.nboot, ".")
    s.nboot == 0 && "theta" in s.names &&
        println(io, "The p-value and interval of theta are optimistic: use nboot=199.")
    s.model isa OrnsteinUhlenbeck &&
        println(io, "To test for mean reversion (kappa = 0): mean_reversion_test(paths).")
    println(io, "\nLog-likelihood: ", @sprintf("%.2f", s.loglik), " on ", s.dof,
            " estimated parameters")
    print(io, "AIC: ", @sprintf("%.2f", aic(s)), "   BIC: ", @sprintf("%.2f", bic(s)))
end
