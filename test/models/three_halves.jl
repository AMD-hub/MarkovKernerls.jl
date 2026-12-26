@testset "ThreeHalves" begin
    dt = 1 / 252
    k = ThreeHalves(2.0, 1.0, 0.5; dt)
    cir = CIR(2.0, 1.125, 0.5; dt)          # the process followed by 1/S

    d = transition(k, 0, 1.5, 126)
    @test d isa InverseScaledNoncentralChisq
    @test cdf(d, 1.2) ≈ ccdf(transition(cir, 0, 1 / 1.5, 126), 1 / 1.2)
    @test sample_matches(d)
    @test_throws DomainError transition(k, 0, 0.0)

    # the likelihood is the CIR likelihood of 1/S plus the Jacobian
    x = rand(MersenneTwister(1), ForwardLaw(k, 0, 1.5, 1:2520))
    jacobian = -2 * sum(log, x[2:end])
    @test loglikelihood(k, x) ≈ loglikelihood(cir, inv.(x)) + jacobian

    # so both fits have the same maximum
    fitted = fit_mle(ThreeHalves, x; dt)
    ofinverse = fit_mle(CIR, inv.(x); dt)
    @test loglikelihood(fitted, x) ≈ loglikelihood(ofinverse, inv.(x)) + jacobian atol = 1e-4
    @test fitted.sigma ≈ 0.5 rtol = 0.05
end
