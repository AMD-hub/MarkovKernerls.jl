@testset "observations with gaps" begin
    dt = 1 / 252
    cir = CIR(1.5, 0.04, 0.3; dt)
    full = rand(MersenneTwister(1), ForwardLaw(cir, 0, 0.05, 1:2520))
    times = sort(randsubseq(MersenneTwister(2), 0:2520, 0.7))
    x = full[times .+ 1]

    @testset "loglikelihood" begin
        @test loglikelihood(cir, 0:2520, full) ≈ loglikelihood(cir, full)
        @test loglikelihood(cir, times, x) ≈
              logpdf(ForwardLaw(cir, times[1], x[1], times[2:end] .- times[1]), x)
        @test loglikelihood(cir, times, [x x]) ≈ 2 * loglikelihood(cir, times, x)

        chain = FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])
        @test loglikelihood(chain, [0, 2], [1, 2]) ≈ log((chain.P^2)[1, 2])

        @test loglikelihood(StepOnlyBM(), 0:2, [0.0, 1.0, 2.0]) ≈
              loglikelihood(StepOnlyBM(), [0.0, 1.0, 2.0])
        @test_throws ArgumentError loglikelihood(StepOnlyBM(), [0, 2], [0.0, 1.0])
        @test_throws DimensionMismatch loglikelihood(cir, [0, 1, 2], [0.05, 0.05])
        @test_throws ArgumentError loglikelihood(cir, [0, 0], [0.05, 0.05])
        @test_throws ArgumentError loglikelihood(cir, [0], [0.05])
    end

    @testset "fit_mle" begin
        # Brownian motion has a closed form with unequal gaps
        bm = rand(MersenneTwister(3), ForwardLaw(BrownianMotion(0.7; dt), 0, 0.0, 1:2000))
        steps = sort(randsubseq(MersenneTwister(4), 0:2000, 0.5))
        y = bm[steps .+ 1]
        fitted = fit_mle(BrownianMotion, steps, y; dt)
        @test fitted.sigma ≈ sqrt(mean(abs2.(diff(y)) ./ (diff(steps) .* dt))) rtol = 1e-4
        @test fitted.dt == dt
        @test fit(BrownianMotion, steps, y; dt) == fitted

        # every 5th observation is a regular sample with a 5 times longer step
        thinned = full[1:5:end]
        gapped = fit_mle(CIR, 0:5:2520, thinned; dt)
        regular = fit_mle(CIR, thinned; dt=5dt)
        @test collect(params(gapped)[1:3]) ≈ collect(params(regular)[1:3]) rtol = 1e-3

        model = fit_mle(CIR, times, x; dt)
        @test loglikelihood(model, times, x) >= loglikelihood(cir, times, x)
        @test model.sigma ≈ 0.3 rtol = 0.05
        far = fit_mle(CIR(20.0, 0.2, 1.0; dt), times, x)
        @test loglikelihood(far, times, x) ≈ loglikelihood(model, times, x) atol = 1e-4
        held = fit_mle(CIR, times, x; dt, fixed=(kappa=1.5,))
        @test held.kappa ≈ 1.5

        @test aic(model, times, x) ≈ 6 - 2 * loglikelihood(model, times, x)
        @test bic(model, times, x) ≈
              3 * log(length(x) - 1) - 2 * loglikelihood(model, times, x)
        @test aicc(model, times, x) > aic(model, times, x)
        @test aic(held, times, x; fixed=(kappa=1.5,)) ≈ 4 - 2 * loglikelihood(held, times, x)
    end

    @testset "finite-state chain" begin
        truth = FiniteStateMarkovChain([0.8 0.2; 0.3 0.7])
        states = rand(MersenneTwister(5), ForwardLaw(truth, 0, 1, 1:4000))
        steps = sort(randsubseq(MersenneTwister(6), 0:4000, 0.7))
        fitted = fit_mle(FiniteStateMarkovChain, steps, states[steps .+ 1])
        @test transition_matrix(fitted) ≈ truth.P atol = 0.05
    end
end
