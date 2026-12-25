@testset "CIR" begin
    cir = CIR(1.5, 0.04, 0.3)
    d = transition(cir, 0, 0.09, 2)
    @test mean(d) ≈ 0.04 + (0.09 - 0.04) * exp(-3.0)
    @test sample_matches(d)
    @test cdf(d, quantile(d, 0.3)) ≈ 0.3
    @test_throws DomainError transition(cir, 0, -0.1)
end
