@testset "finite-state chains with gaps" begin
    offsets = [2, 3, 5, 9, 11, 12, 20]
    for chain in (FiniteStateMarkovChain([0.7 0.2 0.1; 0.1 0.8 0.1; 0.3 0.3 0.4]),
                  ContinuousTimeMarkovChain([-1.0 0.8 0.2; 0.5 -1.0 0.5; 0.3 1.2 -1.5]; dt=0.2))
        path = rand(MersenneTwister(1), ForwardLaw(chain, 0, 2, offsets))

        # the same draws as one `transition` at a time
        rng, state, expected = MersenneTwister(1), 2, [2]
        for s in diff([0; offsets])
            state = rand(rng, transition(chain, 0, state, s))
            push!(expected, state)
        end
        @test path == expected

        times = [0; offsets]
        direct = sum(transition_logpdf(chain, 0, path[i], path[i+1], times[i+1] - times[i])
                     for i in 1:length(offsets))
        @test loglikelihood(chain, times, path) ≈ direct
    end
end
