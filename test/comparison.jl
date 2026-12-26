@testset "compare_models" begin
    dt = 1 / 252
    x = rand(MersenneTwister(1), ForwardLaw(CIR(1.5, 0.04, 0.3; dt), 0, 0.05, 1:2520))
    models = [fit_mle(K, x; dt) for K in (OrnsteinUhlenbeck, CIR)]
    c = compare_models(models, x)

    @test nobs(c) == 2520
    @test c.models[1] isa CIR                       # the model the data come from
    @test dof(c) == [3, 3]
    @test loglikelihood(c) ≈ [loglikelihood(m, x) for m in c.models]
    @test aic(c) ≈ [aic(m, x) for m in c.models]
    @test bic(c) ≈ [bic(m, x) for m in c.models]
    @test issorted(aic(c))
    @test coeftable(c).rownms == ["CIR", "OrnsteinUhlenbeck"]
    @test compare_models(Tuple(models), x).loglik == c.loglik

    # held parameters are not counted
    held = fit_mle(CIR, x; dt, fixed=(kappa=1.5,))
    h = compare_models([held => (kappa=1.5,)], x)
    @test dof(h) == [2]
    @test aic(h) ≈ [aic(held, x; fixed=(kappa=1.5,))]

    # with gaps
    times = 0:2:2520
    g = compare_models(models, times, x[1:2:end])
    @test nobs(g) == 1260
    @test aic(g) ≈ [aic(m, times, x[1:2:end]) for m in g.models]

    @test repr(c) == "ModelComparison(CIR, OrnsteinUhlenbeck; by=:aic)"
    @test repr(compare_models(models, x; by=:bic)) ==
          "ModelComparison(CIR, OrnsteinUhlenbeck; by=:bic)"
    text = repr(MIME"text/plain"(), c)
    @test startswith(text, "Comparison of 2 models, 2520 transitions, sorted by AIC")
    @test occursin("Log-likelihood", text) && occursin("ΔBIC", text)

    @test_throws ArgumentError compare_models([], x)
    @test_throws ArgumentError compare_models(models, x; by=:loglik)
    @test_throws ArgumentError compare_models([CIR], x)
    @test_throws ArgumentError compare_models([CIR(; dt), CIR(; dt=2dt)], x)
    @test_throws ArgumentError compare_models(
        [BrownianMotion(), PoissonCountingProcess()], [0, 1, 2])
end
