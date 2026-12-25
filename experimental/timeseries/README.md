# Time series (under review)

`AR1`, `VAR1`, `ARMA`/`ARIMA` and `Augmented` are not part of the package yet.
From the package root, after `Pkg.instantiate()`:

    julia --project=. experimental/timeseries/runtests.jl

To add them to the package: move the files under `src/models/timeseries/`, add the
`include`s and exports in `src/MarkovKernels.jl`, add `LinearAlgebra` to `[deps]`,
and move the tests under `test/models/`.
