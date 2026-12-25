# Model checking

Fitting returns parameters even when the model is wrong. To check the model, look at
where each observation fell in the law predicted for it,

```math
U_t = F_\theta\left(X_t \mid X_{t-1}\right).
```

If the model is right, ``U_1, \dots, U_n`` are independent ``\mathcal{U}(0, 1)``.

```julia
using Distributions, MarkovKernels, Optim

model = fit_mle(CIR, path; dt=1/252)
u = pit(model, path)
pit_test(model, path)
```

| Histogram of `u` | Likely reading |
|:--|:--|
| flat | consistent with the model |
| hump in the middle | volatility overstated |
| U-shaped | volatility understated |
| hump in the middle and peaks at both ends | tails too thin, or volatility that changes |
| shifted to one side | wrong drift |

## Cost and limits

The bootstrap refits the model `nboot` times. For `CIR` on ten years of daily data, the
default `nboot=199` takes about two minutes; use `nboot=99` for a quicker look.

On short histories a fit can put a parameter at the edge of its domain (`theta` near 0 for
`CIR`). `pit_test` then refuses to bootstrap: hold that parameter with `fixed`, for example
`fit_mle(CIR, path; dt, fixed=(theta=mean(path),))`, and pass the same `fixed` to
`pit_test`.

## API

```@autodocs
Modules = [MarkovKernels]
Pages = ["diagnostics.jl"]
```
