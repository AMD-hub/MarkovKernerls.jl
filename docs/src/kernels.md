# Kernels

```@docs
AbstractMarkovKernel
AbstractExactMarkovKernel
transition
transition_pdf
transition_logpdf
```

## Adding a model

1. Define a struct that subtypes [`AbstractExactMarkovKernel`](@ref), with a constructor
   that checks its parameters.
2. Implement `MarkovKernels.transition(k, t, x, s)` so that it returns a distribution.

If only the one-step law is known, subtype [`AbstractMarkovKernel`](@ref) and implement
`MarkovKernels.transition(k, t, x)`.

## Module

```@docs
MarkovKernels.MarkovKernels
```
