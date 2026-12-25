@testset "densities" begin
    bm = BrownianMotion()
    @test transition_pdf(bm, 0, 0, 1, 4) ≈ pdf(Normal(0, 2), 1)
    @test transition_pdf(StepOnlyBM(), 0, 0.0, 1.0) ≈ pdf(Normal(), 1.0)
    @test_throws ArgumentError transition_pdf(StepOnlyBM(), 0, 0.0, 1.0, 2)

    g = ForwardLaw(bm, 0, 0.0, [1, 5])
    @test logpdf(g, [0.0, 1.0, 3.0]) ≈
          logpdf(Normal(0, 1), 1.0) + logpdf(Normal(1, 2), 3.0)

    r = ForwardLaw(FiniteStateMarkovChain([0.9 0.1; 0.2 0.8]), 0, 1, [1, 2])
    @test pdf(r, [1, 1, 2]) ≈ 0.9 * 0.1
    @test pdf(r, [2, 1, 2]) == 0.0                       # does not start at x₀
    @test sum(pdf(r, [1, i, j]) for i in 1:2, j in 1:2) ≈ 1
end
