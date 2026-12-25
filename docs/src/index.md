# MarkovKernels.jl

Markov kernels on top of [Distributions.jl](https://github.com/JuliaStats/Distributions.jl).
A kernel returns the conditional law of a future state as a distribution,

```math
K_s(t, x, \cdot) = \mathcal{L}\left(X_{t+s} \mid X_t = x\right),
```

and [`ForwardLaw`](@ref) turns it into something you can sample and evaluate.

## Quick start

```julia
using Distributions, MarkovKernels

cir = CIR(1.5, 0.04, 0.3; dt=1/252)

d = transition(cir, 0, 0.09, 252)          # law of the state one year ahead
mean(d), std(d), quantile(d, 0.99)

paths = rand(ForwardLaw(cir, 0, 0.09, 1:252), 1_000)   # (time, scenario)

obs = paths[:, 1]                                      # log-likelihood of a path
logpdf(ForwardLaw(cir, 0, obs[1], 1:252), obs)
```
