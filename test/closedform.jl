# Each formula is compared with the numerical maximum of the same likelihood, which is
# what passing `optimizer` asks for.
function agrees(init, data...; fixed=(;), rtol=1e-4)
    exact = fit_mle(init, data...; fixed)
    numerical = fit_mle(init, data...; fixed, optimizer=NelderMead())
    n = length(MarkovKernels.paramspec(typeof(init)))
    @test collect(params(exact)[1:n]) ≈ collect(params(numerical)[1:n]) rtol = rtol
    @test loglikelihood(exact, data...) >= loglikelihood(numerical, data...) - 1e-8
    for (name, value) in pairs(fixed)
        @test getfield(exact, name) == value
    end
    return exact
end

# whether a formula was used
used(init, paths; fixed=(;)) = MarkovKernels._closedform(init, paths, fixed) !== nothing

@testset "closed-form estimates" begin
    dt = 1 / 252
    draw(kernel, x0, n) = rand(MersenneTwister(5), ForwardLaw(kernel, 0, x0, 1:n))
    uneven = [t for t in 0:1000 if t % 7 != 3 && t % 11 != 5]
    every3 = collect(0:3:999)

    @testset "BrownianMotion" begin
        kernel = BrownianMotion(0.7; dt)
        x = draw(kernel, 0.0, 1000)
        @test used(kernel, x)
        agrees(kernel, x)
        agrees(kernel, uneven, x[uneven .+ 1])
        agrees(kernel, [x[1:200] x[201:400]])
    end

    @testset "GeometricBrownianMotion" begin
        kernel = GeometricBrownianMotion(0.3, 0.2; dt)
        x = draw(kernel, 100.0, 1000)
        for fixed in ((;), (mu=0.1,), (sigma=0.25,))
            @test used(kernel, x; fixed)
            agrees(kernel, x; fixed)
            agrees(kernel, uneven, x[uneven .+ 1]; fixed)
        end
        # a drift far from the data, where the variance formula is not the sample variance
        agrees(kernel, x; fixed=(mu=20.0,))
        @test_throws DomainError fit_mle(GeometricBrownianMotion, [1.0, -1.0, 2.0])
    end

    @testset "PoissonCountingProcess" begin
        kernel = PoissonCountingProcess(12.0; dt=1/12)
        x = draw(kernel, 0, 1000)
        @test used(kernel, x)
        agrees(kernel, x)
        agrees(kernel, uneven, x[uneven .+ 1])
        @test !used(kernel, zeros(Int, 20))
        @test_throws ArgumentError fit_mle(kernel, [3, 2, 1])
    end

    @testset "OrnsteinUhlenbeck" begin
        kernel = OrnsteinUhlenbeck(5.0, 1.0, 0.5; dt)
        x = draw(kernel, 1.0, 2000)
        for fixed in ((;), (kappa=3.0,), (theta=1.2,), (kappa=3.0, theta=1.2),
                      (kappa=3.0, sigma=0.4))
            @test used(kernel, x; fixed)
            agrees(kernel, x; fixed, rtol=1e-3)
        end
        agrees(kernel, every3, x[every3 .+ 1]; rtol=1e-3)
        agrees(kernel, [x[1:500] x[501:1000]]; rtol=1e-3)

        # no formula: these go to the optimiser and still give a fit
        for fixed in ((sigma=0.5,), (theta=1.2, sigma=0.5))
            @test !used(kernel, x; fixed)
            @test fit_mle(kernel, x; fixed).sigma == 0.5
        end
        times = uneven[1:500]
        gapped = fit_mle(OrnsteinUhlenbeck, times, x[times .+ 1]; dt)
        @test loglikelihood(gapped, times, x[times .+ 1]) >= loglikelihood(kernel, times, x[times .+ 1])
        explosive = [1.01^t for t in 0:100] .+ 0.01 .* randn(MersenneTwister(1), 101)
        @test !used(kernel, explosive)
        @test fit_mle(OrnsteinUhlenbeck, explosive; dt).kappa < 1e-3

        # the starting point does not matter to a formula
        @test fit_mle(OrnsteinUhlenbeck(500.0, -40.0, 0.001; dt), x) == fit_mle(OrnsteinUhlenbeck, x; dt)
    end

    @testset "FiniteStateMarkovChain" begin
        x = [1, 2, 1, 1, 2, 2, 1, 2]
        fitted = fit_mle(FiniteStateMarkovChain, x)
        @test transition_matrix(fitted) == [0.25 0.75; 2/3 1/3]
        # a move never observed has probability exactly 0, a state never left a uniform row
        fitted = fit_mle(FiniteStateMarkovChain, [1, 2, 1, 2, 3]; nstates=3)
        @test transition_matrix(fitted)[1:2, :] == [0 1 0; 0.5 0 0.5]
        @test transition_matrix(fitted)[3, :] ≈ fill(1/3, 3)
        @test !used(fitted, [1, 4])
    end
end
