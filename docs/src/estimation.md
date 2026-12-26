# Estimation

`fit_mle` maximises the likelihood of observations taken every `dt`, conditional on the
first one,

```math
\hat\theta = \arg\max_{\theta} \sum_{i=1}^{n} \log p_\theta\left(x_i \mid x_{i-1};\ \Delta t\right).
```

Some models have a formula for the maximum. For the others the optimisation is numerical
and needs Optim.jl:

```julia
using Distributions, MarkovKernels, Optim

path = rand(ForwardLaw(CIR(1.5, 0.04, 0.3; dt=1/252), 0, 0.05, 1:2520))

model = fit_mle(CIR, path; dt=1/252)
params(model)                                   # (kappa, theta, sigma, dt)
profile_interval(model, path, :kappa)           # 95 % interval
fit_mle(CIR, path; dt=1/252, fixed=(kappa=1.5,))
```

## Closed-form estimates

These models need neither Optim.jl nor a starting point:

| Model | Estimate | With unequal gaps |
|:--|:--|:--|
| `BrownianMotion` | mean squared increment per unit of time | formula |
| `GeometricBrownianMotion` | mean and variance of the log returns | formula |
| `PoissonCountingProcess` | events per unit of time | formula |
| `OrnsteinUhlenbeck` | linear regression of ``x_{t+1}`` on ``x_t`` | numerical |
| `FiniteStateMarkovChain` | proportions of the observed moves | numerical |

For Ornstein-Uhlenbeck with time ``h`` between observations, the regression
``x_{t+1} = a + b x_t + \varepsilon``, with mean squared residual ``s^2``, gives

```math
\hat\kappa = -\frac{\log b}{h}, \qquad
\hat\theta = \frac{a}{1 - b}, \qquad
\hat\sigma^2 = \frac{2 \hat\kappa s^2}{1 - b^2}.
```

The fit is numerical, and then needs Optim.jl, when the formula does not apply: the slope
``b`` is outside ``(0, 1)`` because the data show no mean reversion, `sigma` is held
`fixed` without `kappa`, or an estimate falls on the edge of its domain, such as a Poisson
process without any event. Passing `optimizer` always gives a numerical fit. The refits made by a bootstrap can
meet these cases even when the first fit did not, so load Optim.jl before `pit_test` or
`fit_summary` with `nboot`.

A move that was never observed gets probability exactly 0 in a fitted
`FiniteStateMarkovChain`: data containing it then have log-likelihood `-Inf`.

## Observations with gaps

When some steps are missing, give the step of each observation. A gap of ``s`` steps uses
the exact ``s``-step law, so the log-likelihood is

```math
\ell(\theta) = \sum_{i=1}^{n} \log p_\theta\left(x_i \mid x_{i-1};\ (t_i - t_{i-1})\,\Delta t\right).
```

```julia
times = sort(rand(0:2520, 1800) |> unique)      # integers, strictly increasing
model = fit_mle(CIR, times, x; dt=1/252)        # x[i] is the state at step times[i]
aic(model, times, x), bic(model, times, x)
```

`fit_summary`, `profile_interval`, `pit` and `pit_test` still need consecutive steps.

## Reading the results

The speed of mean reversion (`kappa`) is estimated much less precisely than the
volatility. Its precision depends on the length of the history in years, not on the number
of observations, and its estimate is biased upwards. On short histories the likelihood
interval is also too narrow: check it before relying on the estimate.

## Fitting your own kernel

Define `params`, then `MarkovKernels.paramspec` and `MarkovKernels.rebuild`, and call
`fit_mle(initial_kernel, path)`. Also define `MarkovKernels.initial_model` to allow
`fit_mle(MyKernel, path)`.

## API

```@autodocs
Modules = [MarkovKernels]
Pages = ["estimation.jl"]
```
