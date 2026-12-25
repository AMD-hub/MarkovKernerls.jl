"""
    AbstractMarkovKernel{F,V}

A Markov kernel, declared with the format and value support of ONE state,
the same two parameters as `Distribution{F,V}`:

- `F`: `Univariate` (scalar state) or `Multivariate` (vector state);
- `V`: `Discrete` (sampled as `Int`) or `Continuous` (sampled as `Float64`).

This is not a subtype of `Distributions.Distribution`.
"""
abstract type AbstractMarkovKernel{F<:ArrayLikeVariate,V<:ValueSupport} end

"""
    AbstractExactMarkovKernel{F,V} <: AbstractMarkovKernel{F,V}

A kernel whose exact s-step transition law is available as a
Distributions.Distribution through `transition(kernel, t, xₜ, s)`.
"""
abstract type AbstractExactMarkovKernel{F<:ArrayLikeVariate,V<:ValueSupport} <:
              AbstractMarkovKernel{F,V} end
