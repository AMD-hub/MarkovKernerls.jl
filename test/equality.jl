@testset "equality of kernels" begin
    P, Q = [0.9 0.1; 0.2 0.8], [-1.0 1.0; 2.0 -2.0]
    for make in (() -> FiniteStateMarkovChain(copy(P)),
                 () -> ContinuousTimeMarkovChain(copy(Q); dt=0.5),
                 () -> CIR(1.5, 0.04, 0.3; dt=0.1))
        @test make() == make() && isequal(make(), make())
        @test hash(make()) == hash(make())
        @test length(Set([make(), make()])) == 1
    end
    @test FiniteStateMarkovChain(P) != FiniteStateMarkovChain([0.8 0.2; 0.2 0.8])
    @test ContinuousTimeMarkovChain(Q) != ContinuousTimeMarkovChain(Q; dt=0.5)
    @test CIR(1, 2, 3) != ThreeHalves(1, 2, 3)
end
