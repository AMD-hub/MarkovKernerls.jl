# ============================================================
# Transition Interface
# ============================================================

"""
    transition(kernel, t, xₜ)
    transition(kernel, t, xₜ, s)

`transition(kernel, t, xₜ)` returns the one-step conditional law of the state at
time `t+1`, given the current time `t` and current state `xₜ`.

`transition(kernel, t, xₜ, s)` returns the exact s-step conditional law of the
state at time `t+s` (`s ≥ 1`).

To add a model:
- subtype of `AbstractExactMarkovKernel`: implement only the 4-argument method;
- subtype of `AbstractMarkovKernel`: implement only the 3-argument method.
"""
function transition end

# an exact kernel only implements the s-step law: one step is s = 1
transition(kernel::AbstractExactMarkovKernel, t::Integer, xₜ) = transition(kernel, t, xₜ, 1)


# ============================================================
# Transition Density / Mass
# ============================================================

# the s-step law: exact kernels have it for any s, the others only for s = 1
_law(kernel::AbstractExactMarkovKernel, t, x, s) = transition(kernel, t, x, s)
function _law(kernel::AbstractMarkovKernel, t, x, s)
    s == 1 || throw(ArgumentError("$(typeof(kernel)) has no exact $s-step law"))
    return transition(kernel, t, x)
end

"""
    transition_pdf(kernel, t, xₜ, y, s::Integer=1)

Evaluate the density or probability mass at destination state `y`
of the transition law from (t, xₜ) to (t+s, y).
"""
transition_pdf(kernel::AbstractMarkovKernel, t::Integer, xₜ, y, s::Integer=1) =
    pdf(_law(kernel, t, xₜ, s), y)

"""
    transition_logpdf(kernel, t, xₜ, y, s::Integer=1)

Evaluate the log-density or log-probability mass at destination state `y`
of the transition law from (t, xₜ) to (t+s, y).
"""
transition_logpdf(kernel::AbstractMarkovKernel, t::Integer, xₜ, y, s::Integer=1) =
    logpdf(_law(kernel, t, xₜ, s), y)
