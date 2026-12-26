# Display, following Distributions.jl:
# - `show(io, x)` is the single line used inside containers and strings; for kernels and
#   forward laws it reads as the constructor call;
# - `show(io, MIME"text/plain"(), x)` is the report the REPL displays.

# ---- shared helpers ----------------------------------------------------------------
# "\n  name = value" lines, with the `=` signs aligned
function _showfields(io::IO, nt::NamedTuple)
    names = map(string, keys(nt))
    width = maximum(textwidth, names; init=0)
    for (name, value) in zip(names, values(nt))
        print(io, "\n  ", rpad(name, width), " = ")
        show(IOContext(io, :limit => true), value)
    end
    return nothing
end

# comma-separated values, as in a call
function _showargs(io::IO, args)
    for (i, arg) in enumerate(args)
        i > 1 && print(io, ", ")
        show(io, arg)
    end
    return nothing
end

# ---- kernels -----------------------------------------------------------------------
# the parameters of a model: every field except the time step
function _modelparams(kernel::AbstractMarkovKernel)
    names = filter(!=(:dt), fieldnames(typeof(kernel)))
    return NamedTuple{names}(map(name -> getfield(kernel, name), names))
end

# the stored one-step matrix is not a parameter
_modelparams(chain::ContinuousTimeMarkovChain) = (; Q=chain.Q)

function show(io::IO, kernel::AbstractMarkovKernel)
    print(io, nameof(typeof(kernel)), '(')
    _showargs(io, values(_modelparams(kernel)))
    if hasfield(typeof(kernel), :dt)
        print(io, "; dt=")
        show(io, kernel.dt)
    end
    print(io, ')')
end

function show(io::IO, ::MIME"text/plain", kernel::AbstractMarkovKernel)
    print(io, nameof(typeof(kernel)), " kernel")
    parameters = _modelparams(kernel)
    if !isempty(parameters)
        print(io, "\nParameters:")
        _showfields(io, parameters)
    end
    if hasfield(typeof(kernel), :dt)
        print(io, "\nTime step:")
        _showfields(io, (; dt=kernel.dt))
    end
    return nothing
end

# the chain's parameter is a matrix: print it as one, truncated when it is large
function show(io::IO, ::MIME"text/plain", chain::FiniteStateMarkovChain)
    print(io, "FiniteStateMarkovChain kernel\nStates: 1:", nstates(chain),
          "\nTransition matrix P:\n")
    Base.print_matrix(IOContext(io, :limit => true, :compact => true), chain.P, "  ")
end

function show(io::IO, ::MIME"text/plain", chain::ContinuousTimeMarkovChain)
    print(io, "ContinuousTimeMarkovChain kernel\nStates: 1:", nstates(chain),
          "\nGenerator Q:\n")
    Base.print_matrix(IOContext(io, :limit => true, :compact => true), chain.Q, "  ")
    print(io, "\nTime step:")
    _showfields(io, (; dt=chain.dt))
end

# ---- forward law -------------------------------------------------------------------
# evenly spaced horizons are written as a range
function _horizons(offsets::AbstractVector)
    length(offsets) > 2 && allequal(diff(offsets)) || return offsets
    step = offsets[2] - offsets[1]
    return step == 1 ? (first(offsets):last(offsets)) : (first(offsets):step:last(offsets))
end
_horizons(s::Integer) = s

function show(io::IO, p::ForwardLaw)
    print(io, "ForwardLaw(")
    _showargs(IOContext(io, :limit => true), (p.kernel, p.t, p.x, _horizons(p.offsets)))
    print(io, ')')
end

function show(io::IO, ::MIME"text/plain", p::ForwardLaw)
    single = p.offsets isa Integer
    print(io, "ForwardLaw of ", single ? "one future state" : "a trajectory")
    horizon = single ? (; horizon=p.offsets) : (; horizons=_horizons(p.offsets))
    _showfields(io, merge((; kernel=p.kernel, t=p.t, x=p.x), horizon, (; size=size(p))))
end

# ---- fit summary (the full table is in inference.jl) -------------------------------
function show(io::IO, s::FitSummary)
    print(io, "FitSummary(", nameof(typeof(s.model)))
    if length(s.names) <= 4
        for (name, value) in zip(s.names, s.estimate)
            print(io, ", ", name, "=", _number(value))
        end
    else
        print(io, ", ", length(s.names), " parameters")
    end
    print(io, ", loglik=", @sprintf("%.2f", s.loglik), ')')
end

# ---- PIT test ----------------------------------------------------------------------
function show(io::IO, r::PITTest)
    print(io, "PITTest(")
    join(io, ("$name p=$(_pstring(test.pvalue))" for (name, test) in pairs(r)), ", ")
    print(io, ')')
end

function show(io::IO, ::MIME"text/plain", r::PITTest)
    println(io, "PIT test, ", r.nboot, " bootstrap samples, ", r.lags, " lags\n")
    header = ["", "Statistic", "p-value", ""]
    rows = [[string(name), _number(test.statistic), _pstring(test.pvalue), _stars(test.pvalue)]
            for (name, test) in pairs(r)]
    width = [maximum(length, [header[c]; [row[c] for row in rows]]) for c in eachindex(header)]
    for row in [[header]; rows]
        cells = [c in (1, 4) ? rpad(row[c], width[c]) : lpad(row[c], width[c])
                 for c in eachindex(row)]
        println(io, rstrip(join(cells, "  ")))
    end
    println(io, "---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1")
    print(io, "A small p-value is evidence against the model.")
end

# ---- model comparison --------------------------------------------------------------
function show(io::IO, c::ModelComparison)
    print(io, "ModelComparison(")
    join(io, (nameof(typeof(m)) for m in c.models), ", ")
    print(io, "; by=:", c.by, ')')
end

function show(io::IO, ::MIME"text/plain", c::ModelComparison)
    n = length(c.models)
    println(io, "Comparison of ", n, n == 1 ? " model, " : " models, ", c.nobs,
            " transitions, sorted by ", uppercase(string(c.by)), "\n")
    a, b = aic(c), bic(c)
    fixed2(x) = @sprintf("%.2f", x)
    header = ["Model", "df", "Log-likelihood", "AIC", "ΔAIC", "BIC", "ΔBIC"]
    rows = [[string(nameof(typeof(c.models[i]))), string(c.dof[i]), fixed2(c.loglik[i]),
             fixed2(a[i]), fixed2(_delta(a)[i]), fixed2(b[i]), fixed2(_delta(b)[i])]
            for i in 1:n]
    width = [maximum(textwidth, [header[j]; [r[j] for r in rows]]) for j in eachindex(header)]
    for (k, row) in enumerate([[header]; rows])
        cells = [j == 1 ? rpad(row[j], width[j]) : lpad(row[j], width[j])
                 for j in eachindex(row)]
        k > 1 && print(io, '\n')
        print(io, rstrip(join(cells, "  ")))
    end
end
