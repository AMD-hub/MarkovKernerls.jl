# Fit two models to the same data, read their parameters and compare them.
# Run from the workspace folder:  julia --project=. MarkovKernels/examples/fit_summary.jl
using Distributions, MarkovKernels, Optim, Random

rng = MersenneTwister(1)
dt = 1 / 252
rates = rand(rng, ForwardLaw(OrnsteinUhlenbeck(2.0, 0.03, 0.01; dt), 0, 0.03, 1:2520))

ou = fit_mle(OrnsteinUhlenbeck, rates; dt)
bm = fit_mle(BrownianMotion, rates; dt)

for model in (ou, bm)
    display(fit_summary(model, rates))
    println("\n")
end

println("Smaller AIC is better:  OU ", round(aic(ou, rates); digits=1),
        "   BrownianMotion ", round(aic(bm, rates); digits=1))
println("Mean reversion test: ", mean_reversion_test(rates; rng))

println("\nBootstrap p-values (slower, about half a minute):")
display(fit_summary(ou, rates; nboot=199, rng))
println()
