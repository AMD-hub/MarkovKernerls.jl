using Distributions
using LinearAlgebra
using Random
using MarkovKernels
import MarkovKernels: transition


bm = BrownianMotion(;dt=0.01)
bm_00 = ForwardLaw(bm,0,0,1:100)
rand(bm_00,10)