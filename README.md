# MarkovKernels.jl

[![CI](https://github.com/AMD-hub/MarkovKernels.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/AMD-hub/MarkovKernels.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://AMD-hub.github.io/MarkovKernels.jl/dev/)

Markov kernels on top of [Distributions.jl](https://github.com/JuliaStats/Distributions.jl):
a kernel returns the conditional law of a future state as a distribution, and
`ForwardLaw` samples states and trajectories and evaluates their densities.

## Installation

The package is not registered yet.

```julia
using Pkg
Pkg.add(url="https://github.com/AMD-hub/MarkovKernels.jl")
```

## Example

```julia
using Distributions, MarkovKernels

cir = CIR(1.5, 0.04, 0.3; dt=1/252)

# the law of X[t+s] given X[t] = x is an ordinary distribution
d = transition(cir, 0, 0.09, 252)          # one year ahead
mean(d), std(d), quantile(d, 0.99)

# samples
p = ForwardLaw(cir, 0, 0.09, 252)
rand(p, 10_000)                            # 10_000 values of X[252]

paths = rand(ForwardLaw(cir, 0, 0.09, 1:252), 1_000)   # (time, scenario), 253 rows

# log-likelihood of an observed path (the first value is the starting state)
obs = paths[:, 1]
logpdf(ForwardLaw(cir, 0, obs[1], 1:252), obs)
```

## Fitting

`fit_mle` fits any of the models by maximum likelihood. `BrownianMotion`,
`GeometricBrownianMotion`, `OrnsteinUhlenbeck`, `PoissonCountingProcess` and
`FiniteStateMarkovChain` use closed-form formulas; the other models need Optim.jl
(`Pkg.add("Optim")`).

```julia
using Optim

model = fit_mle(CIR, obs; dt=1/252)
params(model)                               # (kappa, theta, sigma, dt)
profile_interval(model, obs, :kappa)        # 95 % likelihood interval
fit_mle(CIR, obs; dt=1/252, fixed=(kappa=1.5,))
```

Pass a matrix `(time, scenario)` to pool several paths. See `examples/fit_cir.jl`, and
the documentation for how precise these estimates are.

Observations with gaps, such as missing days, take the time step of each observation:

```julia
times = [t for t in 0:252 if t % 10 != 3]   # in units of dt; one step in ten is missing
x = obs[times .+ 1]
loglikelihood(model, times, x)
fit_mle(CIR, times, x; dt=1/252)
```

A continuous-time chain is observed at discrete times, and `fit_mle` estimates its jump
rates:

```julia
chain = ContinuousTimeMarkovChain([-0.5 0.5; 2.0 -2.0]; dt=0.1)
states = rand(ForwardLaw(chain, 0, 1, 1:5_000))
generator(fit_mle(ContinuousTimeMarkovChain, states; dt=0.1))
```

## Comparing models

```julia
models = [fit_mle(K, obs; dt=1/252) for K in (OrnsteinUhlenbeck, CIR, ThreeHalves)]
compare_models(models, obs)                 # log-likelihood, AIC and BIC, best first
```

## Standard errors and p-values

`fit_summary` prints estimates, standard errors, p-values, confidence intervals, AIC and
BIC, in the style of R's `summary`.

```julia
model = fit_mle(OrnsteinUhlenbeck, obs; dt=1/252)
fit_summary(model, obs)                # large-sample approximation
fit_summary(model, obs; nboot=199)     # parametric bootstrap, slower and more reliable
aic(model, obs)
mean_reversion_test(obs)               # H0: no mean reversion
```

Positive parameters such as `sigma` have no default p-value, because 0 is the edge of
their domain. See `examples/fit_summary.jl`.

## Model checking

`pit` gives the position of each observation in the law the model predicted for it.
If the model is right these values are independent and uniform on (0, 1).

```julia
model = fit_mle(CIR, obs; dt=1/252)
u = pit(model, obs)
pit_test(model, obs)      # p-values by parametric bootstrap
```

See `examples/check_model.jl`.

## Models

| Model | State | Transition law |
|:--|:--|:--|
| `BrownianMotion` | real | Normal |
| `GeometricBrownianMotion` | positive | LogNormal |
| `OrnsteinUhlenbeck` | real | Normal |
| `CIR` | nonnegative | scaled noncentral chi-squared |
| `ThreeHalves` | positive | inverse scaled noncentral chi-squared |
| `RadialOrnsteinUhlenbeck` | nonnegative | scaled noncentral chi |
| `PoissonCountingProcess` | count | shifted Poisson |
| `FiniteStateMarkovChain` | `1:m` | Categorical |
| `ContinuousTimeMarkovChain` | `1:m` | Categorical, from `exp(Q * dt)` |

## Development

    julia --project=. -e "using Pkg; Pkg.instantiate(); Pkg.test()"

Build the documentation:

    julia --project=docs -e "using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()"
    julia --project=docs docs/make.jl

## License

MIT
