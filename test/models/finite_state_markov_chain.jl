@testset "FiniteStateMarkovChain" begin
    P = [0.9 0.1; 0.2 0.8]
    mc = FiniteStateMarkovChain(P)
    @test nstates(mc) == 2
    @test transition_matrix(mc) == P
    @test transition_probabilities(mc, 1, 3) ≈ (P^3)[1, :]
    @test_throws DomainError FiniteStateMarkovChain([0.5 0.4; 0.2 0.8])
    @test_throws DomainError FiniteStateMarkovChain([0.5 0.5])

    # frequencies of X₃ given X₀ = 1
    y = rand(MersenneTwister(1), ForwardLaw(mc, 0, 1, 3), 100_000)
    @test eltype(y) == Int
    @test count(==(1), y) / length(y) ≈ (P^3)[1, 1] atol = 0.01
end
