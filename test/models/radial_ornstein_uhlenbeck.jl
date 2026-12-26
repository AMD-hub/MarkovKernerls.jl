@testset "RadialOrnsteinUhlenbeck" begin
    dt = 1 / 252
    k = RadialOrnsteinUhlenbeck(1.0, 1.0, 0.5; dt)
    cir = CIR(2.0, 1.125, 1.0; dt)          # the process followed by S^2

    d = transition(k, 0, 1.2, 126)
    @test d isa ScaledNoncentralChi
    @test cdf(d, 0.9) ≈ cdf(transition(cir, 0, 1.44, 126), 0.81)
    @test sample_matches(d)
    @test transition(k, 0, 0.0) isa ScaledNoncentralChi
    @test_throws DomainError transition(k, 0, -0.1)

    # the likelihood is the CIR likelihood of S^2 plus the Jacobian
    x = rand(MersenneTwister(1), ForwardLaw(k, 0, 1.0, 1:2520))
    jacobian = sum(v -> log(2v), x[2:end])
    @test loglikelihood(k, x) ≈ loglikelihood(cir, abs2.(x)) + jacobian

    # so both fits have the same maximum
    fitted = fit_mle(RadialOrnsteinUhlenbeck, x; dt)
    ofsquare = fit_mle(CIR, abs2.(x); dt)
    @test loglikelihood(fitted, x) ≈ loglikelihood(ofsquare, abs2.(x)) + jacobian atol = 1e-4
    @test fitted.sigma ≈ 0.5 rtol = 0.05

    held = fit_mle(RadialOrnsteinUhlenbeck, x; dt, fixed=(kappa=1.0,))
    @test held.kappa ≈ 1.0
end
