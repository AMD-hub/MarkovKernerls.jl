# Standard errors and p-values

`fit_summary` describes a fitted model the way R's `summary` describes a regression.

```julia
using Distributions, MarkovKernels, Optim

path = rand(ForwardLaw(OrnsteinUhlenbeck(2.0, 0.03, 0.01; dt=1/252), 0, 0.03, 1:2520))
model = fit_mle(OrnsteinUhlenbeck, path; dt=1/252)

s = fit_summary(model, path)                 # large-sample p-values, immediate
s = fit_summary(model, path; nboot=199)      # bootstrap p-values, slower
s.pvalue
aic(s), bic(s)
```

## What is computed

The covariance of the estimates is the inverse of the observed information,

```math
\widehat{\operatorname{Var}}(\hat\theta)
  = \left[-\nabla^2 \ell(\hat\theta)\right]^{-1},
```

where ``\ell`` is the log-likelihood. The z value and p-value of the hypothesis
``\theta_j = \theta_j^0`` are

```math
z_j = \frac{\hat\theta_j - \theta_j^0}{\operatorname{se}(\hat\theta_j)},
\qquad
p_j = 2\,\Phi(-|z_j|).
```

The information criteria, with ``k`` estimated parameters and ``n`` transitions, are

```math
\mathrm{AIC} = 2k - 2\ell(\hat\theta), \qquad \mathrm{BIC} = k \log n - 2\ell(\hat\theta).
```

For `ContinuousTimeMarkovChain` the parameters are the jump rates `Q[i,j]`, `j ≠ i`. A
rate estimated at zero is at the edge of its domain and gets no standard error. `fixed`
and `nboot` are not available for the two finite-state chains.

## Which hypotheses have a p-value

A parameter that can take any sign (`mu`, `theta` of Ornstein-Uhlenbeck) is tested
against 0 by default, and `null=(theta=0.03,)` tests another value. A positive parameter
such as `sigma` or `kappa` has no default test: 0 is the edge of its domain, where the
normal approximation does not hold. A positive value can still be tested, for example
`null=(sigma=0.2,)`.

## How far to trust them

Proportion of rejections of a true value at the 5 % level, on simulated daily data:

| Hypothesis | History | Large-sample | `nboot=99` |
|---|---|---|---|
| GBM `mu` | 2 years | 6 % | |
| OU `sigma` | 2 years | 6 % | |
| OU `kappa` | 10 years | 7 % | |
| OU `theta` | 10 years | 11 % | 1 % |
| OU `theta` | 2 years | 27–32 % | 9 % |
| CIR `theta` | 10 years | 18 % | |

The long-run mean is the hard case: its precision depends on `kappa`, which is itself
poorly estimated and biased upwards. Use `nboot` for it. Even then, the confidence
interval of `theta` is too narrow on short histories: on 2 years of data, the bootstrap
"95 %" interval contained the true value in only 76 % of the simulations.

## Testing for mean reversion

To test `kappa = 0` in data with constant volatility, use
[`mean_reversion_test`](@ref), a Dickey-Fuller test.

## Comparing models

[`compare_models`](@ref) puts the log-likelihood, AIC and BIC of fitted models side by
side, with their differences to the best one.

```julia
models = [fit_mle(K, path; dt=1/252) for K in (OrnsteinUhlenbeck, CIR, ThreeHalves)]
compare_models(models, path)
compare_models(models, path; by=:bic)
```

## API

```@autodocs
Modules = [MarkovKernels]
Pages = ["inference.jl", "comparison.jl"]
```
