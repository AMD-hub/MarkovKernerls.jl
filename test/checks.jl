@testset "data a model cannot take" begin
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    diffusions = (BrownianMotion, GeometricBrownianMotion, OrnsteinUhlenbeck, CIR,
                  ThreeHalves, RadialOrnsteinUhlenbeck)

    for K in diffusions
        @test occursin("NaN", message(() -> fit_mle(K, [1.0, NaN, 2.0])))
        @test occursin("NaN", message(() -> fit_mle(K(), [1.0, Inf, 2.0])))
        @test occursin("NaN", message(() -> fit_mle(K, [0, 1, 3], [1.0, NaN, 2.0])))
        @test occursin("at least 2", message(() -> fit_mle(K, Float64[])))
        @test occursin("at least 2", message(() -> fit_mle(K, [1.0])))
        @test occursin("never change", message(() -> fit_mle(K, ones(5))))
        @test occursin("never change", message(() -> fit_mle(K(), [0, 2, 3], ones(3))))
    end
    # with sigma held there is something to estimate
    @test fit_mle(GeometricBrownianMotion, ones(5); fixed=(sigma=0.2,)).mu ≈ 0.02

    for K in (FiniteStateMarkovChain, ContinuousTimeMarkovChain, PoissonCountingProcess)
        @test occursin("integers", message(() -> fit_mle(K, [1.0, 2.0, 3.0])))
    end
    chain = FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])
    @test occursin("integers", message(() -> loglikelihood(chain, [1.0, 2.0])))
    @test occursin("integers", message(() -> rand(ForwardLaw(chain, 0, 1.0, 1:3))))
end
