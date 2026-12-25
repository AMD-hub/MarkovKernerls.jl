@testset "BrownianMotion" begin
    bm = BrownianMotion(2; dt=0.5)
    @test params(bm) == (2.0, 0.5)
    @test partype(bm) == Float64
    @test transition(bm, 0, 1.0) == Normal(1.0, 2 * sqrt(0.5))
    @test transition(bm, 0, 1.0, 8) == Normal(1.0, 4.0)
    @test BrownianMotion() == BrownianMotion(sigma=1.0, dt=1.0)
    @test_throws DomainError BrownianMotion(-1.0)
    @test_throws ArgumentError transition(bm, 0, 0.0, 0)
end
