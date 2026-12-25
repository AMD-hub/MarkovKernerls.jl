# Check a CIR model on correct data, then on data whose volatility changes halfway.
# Takes a few minutes. A correct model still gets a p-value below 0.05 one time in twenty.
using Distributions, MarkovKernels, Optim, Random

dt = 1 / 252
rng = Xoshiro(1)

function check(name, path)
    model = fit_mle(CIR, path; dt)
    u = pit(model, path)
    println("\n", name)
    println("  histogram: ", [count(v -> b - 1 <= 10v < b, u) for b in 1:10])
    for (test, r) in pairs(pit_test(model, path; rng, nboot=99))
        println("  ", rpad(test, 11), " p-value = ", r.pvalue)
    end
end

calm = rand(rng, ForwardLaw(CIR(1.5, 0.04, 0.2; dt), 0, 0.05, 1:1260))
wild = rand(rng, ForwardLaw(CIR(1.5, 0.04, 0.5; dt), 0, calm[end], 1:1260))

check("Constant volatility", rand(rng, ForwardLaw(CIR(1.5, 0.04, 0.3; dt), 0, 0.05, 1:2520)))
check("Volatility changes halfway", [calm; wild[2:end]])
