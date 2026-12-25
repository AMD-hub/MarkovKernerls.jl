@testset "OrnsteinUhlenbeck" begin
    ou = OrnsteinUhlenbeck(0.7, 1.0, 0.3)
    d = transition(ou, 0, 3.0, 2)
    @test mean(d) ≈ 1 + 2 * exp(-1.4)
    @test var(d) ≈ 0.09 * (1 - exp(-2.8)) / 1.4
    # kappa = 0 is Brownian motion
    @test transition(OrnsteinUhlenbeck(0, 0, 1), 0, 2.0, 4) == Normal(2.0, 2.0)
    @test_throws DomainError OrnsteinUhlenbeck(-1.0, 0.0, 1.0)
end
