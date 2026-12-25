@testset "PoissonCountingProcess" begin
    pc = PoissonCountingProcess(2.0; dt=0.5)
    d = transition(pc, 0, 3, 4)
    @test d == ShiftedPoisson(3, 4.0)
    @test mean(d) == 7.0
    @test pdf(d, 2) == 0.0
    @test pdf(d, 5) ≈ pdf(Poisson(4.0), 2)
    @test sample_matches(d)
    @test issorted(rand(ForwardLaw(pc, 0, 0, 1:50)))
    @test_throws DomainError transition(pc, 0, -1)
end
