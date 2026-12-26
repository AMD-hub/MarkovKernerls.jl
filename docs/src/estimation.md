# Estimation

`fit_mle` maximises the likelihood of observations taken every `dt`, conditional on the
first one,

```math
\hat\theta = \arg\max_{\theta} \sum_{i=1}^{n} \log p_\theta\left(x_i \mid x_{i-1};\ \Delta t\right).
```

The optimisation is numerical for every model and needs Optim.jl:

```julia
using Distributions, MarkovKernels, Optim

path = rand(ForwardLaw(CIR(1.5, 0.04, 0.3; dt=1/252), 0, 0.05, 1:2520))

model = fit_mle(CIR, path; dt=1/252)
params(model)                                   # (kappa, theta, sigma, dt)
profile_interval(model, path, :kappa)           # 95 % interval
fit_mle(CIR, path; dt=1/252, fixed=(kappa=1.5,))
```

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
