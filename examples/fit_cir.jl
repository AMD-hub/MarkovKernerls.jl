# Simulate ten years of daily CIR rates, then fit the model by maximum likelihood.
using Distributions, MarkovKernels, Optim, Random

dt = 1 / 252
truth = CIR(1.5, 0.04, 0.3; dt)
path = rand(Xoshiro(1), ForwardLaw(truth, 0, 0.05, 1:2520))   # replace with your data

model = fit_mle(CIR, path; dt)
println("(kappa, theta, sigma, dt) = ", params(model))
for name in (:kappa, :theta, :sigma)
    println("95% interval for ", name, ": ", profile_interval(model, path, name))
end
