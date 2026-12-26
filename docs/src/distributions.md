# Distributions

Transition laws that Distributions.jl does not provide.

```@docs
ShiftedPoisson
ScaledNoncentralChisq
InverseScaledNoncentralChisq
ScaledNoncentralChi
```

## Large noncentrality

The last three laws are transformations of a noncentral chi-squared law, whose
noncentrality is large when the time step or the volatility of the model is small. Above
a noncentrality of `2e4`, their `cdf`, `quantile` and related functions use Sankaran's
approximation, because the series used below it stop converging. The relative error of
a tail probability is then below `1e-5` four standard deviations out. Densities, and so
likelihoods and fits, are not approximated.
