# horizons of `transition(kernel, t, x, s)`
_checkhorizon(s::Integer) =
    s >= 1 || throw(ArgumentError("horizon `s` must be ≥ 1, got $s"))
