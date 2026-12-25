@testset "diagnostics" begin
    dt = 1 / 252
    cir = CIR(1.5, 0.04, 0.3; dt)

    @testset "pit" begin
        x = simulate(cir, 0.05, 20)
        u = pit(cir, x)
        @test u ≈ [cdf(transition(cir, i - 1, x[i], 1), x[i+1]) for i in 1:20]
        @test pit(cir, [x x]) == [u u]

        # discrete states: randomised inside the jump of the CDF, reproducible
        counting = PoissonCountingProcess(3.0)
        n = simulate(counting, 0, 30)
        v = pit(counting, n; rng=MersenneTwister(1))
        @test v == pit(counting, n; rng=MersenneTwister(1))
        for i in 1:30
            law = transition(counting, i - 1, n[i], 1)
            @test cdf(law, n[i+1] - 1) <= v[i] <= cdf(law, n[i+1])
        end

        @test_throws ArgumentError pit(cir, [0.05])
    end

    @testset "uniform under the true model, $(nameof(typeof(model)))" for (model, x0) in (
            (BrownianMotion(0.7; dt), 0.0),
            (GeometricBrownianMotion(0.08, 0.2; dt), 100.0),
            (OrnsteinUhlenbeck(2.0, 1.0, 0.5; dt), 1.0),
            (cir, 0.05),
            (PoissonCountingProcess(3.0), 0),
            (FiniteStateMarkovChain([0.8 0.15 0.05; 0.1 0.8 0.1; 0.05 0.25 0.7]), 1))
        n = 4000
        u = pit(model, simulate(model, x0, n; seed=5); rng=MersenneTwister(6))
        @test MarkovKernels._ksuniform(u) < 2.0 / sqrt(n)
        @test mean(u) ≈ 0.5 atol = 0.02
    end

    @testset "pit_test on a degenerate fit" begin
        x = simulate(cir, 0.05, 50)
        flat = CIR(0.5, 1e-10, 0.3; dt)
        @test_throws ArgumentError pit_test(flat, x; nboot=9)
        @test pit_test(flat, x; nboot=9, refit=false).uniformity.pvalue <= 1
        # holding the parameter removes the problem
        @test pit_test(CIR(1.5, 0.04, 0.3; dt), x; nboot=9, fixed=(theta=0.04,),
                       rng=MersenneTwister(1)).uniformity.pvalue > 0
    end

    @testset "pit_test" begin
        # correct model, parameters estimated on the data
        x = simulate(BrownianMotion(1.0), 0.0, 500)
        good = pit_test(fit_mle(BrownianMotion, x), x; nboot=99, rng=MersenneTwister(1))
        @test keys(good) == (:uniformity, :dependence, :clustering)
        @test all(t -> t.pvalue > 0.01, good)

        # volatility changes halfway: a constant-volatility model is rejected
        rng = MersenneTwister(2)
        y = cumsum([0.0; 0.2 .* randn(rng, 500); 1.0 .* randn(rng, 500)])
        bad = pit_test(fit_mle(BrownianMotion, y), y; nboot=99, rng)
        @test bad.uniformity.pvalue == 0.01
        @test bad.clustering.pvalue == 0.01

        # parameters known beforehand, several paths, discrete states
        chain = FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])
        X = rand(MersenneTwister(3), ForwardLaw(chain, 0, 1, 1:200), 3)
        res = pit_test(chain, X; refit=false, nboot=99, rng=MersenneTwister(4))
        @test all(t -> t.pvalue > 0.01, res)

        @test_throws ArgumentError pit_test(chain, X; lags=0)
        @test_throws ArgumentError pit_test(chain, X; nboot=0)
    end
end
