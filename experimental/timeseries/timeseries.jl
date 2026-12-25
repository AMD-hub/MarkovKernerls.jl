# Time series models on top of MarkovKernels, kept OUTSIDE the package for review.
# See README.md in this folder.
using Distributions
using Distributions: @check_args
using LinearAlgebra
using Random: AbstractRNG

using MarkovKernels
import MarkovKernels: transition, _checkhorizon
import Distributions: params, partype

# a root this close to the unit circle is treated as a unit root
const UNIT_ROOT = 1 - 1e-6

include("ar1.jl")
include("var1.jl")
include("augmented.jl")
include("arma.jl")          # needs `PushForward` from augmented.jl
