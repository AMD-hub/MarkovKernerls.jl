# Sampling and densities

By the Markov property, the log-density of a trajectory observed at horizons
``0 = s_0 < s_1 < \dots < s_k`` is

```math
\log p(x_0, \dots, x_k) = \sum_{i=1}^{k} \log p\left(x_i \mid x_{i-1};\ t + s_{i-1},\ s_i - s_{i-1}\right).
```

```@docs
ForwardLaw
Distributions.logpdf(::ForwardLaw, ::Any)
```

## Limits

- Automatic differentiation of the log-likelihood should work for the Normal and
  LogNormal models, but not for `CIR`, whose density is computed by the Rmath C library.
- A trajectory with gaps larger than 1 in `FiniteStateMarkovChain` recomputes `P^s`
  at every gap, and in `ContinuousTimeMarkovChain` the matrix exponential.
