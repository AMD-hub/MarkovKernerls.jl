@testset "GeometricBrownianMotion" begin
    gbm = GeometricBrownianMotion(0.05, 0.2)
    d = transition(gbm, 0, 100.0, 3)
    @test mean(d) ≈ 100 * exp(0.05 * 3)
    @test sample_matches(d)
    @test_throws DomainError transition(gbm, 0, 0.0)
end
