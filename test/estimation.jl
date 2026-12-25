# a kernel written by a user: random walk with drift `mu`
struct TestDrift <: AbstractExactMarkovKernel{Univariate,Continuous}
    mu::Float64
end
transition(k::TestDrift, t::Integer, x, s::Integer) = Normal(x + k.mu * s, sqrt(s))
Distributions.params(k::TestDrift) = (k.mu,)
MarkovKernels.paramspec(::Type{TestDrift}) = (mu=:real,)
MarkovKernels.rebuild(::TestDrift, p) = TestDrift(p.mu)

simulate(kernel, x0, n; seed=1) = rand(MersenneTwister(seed), ForwardLaw(kernel, 0, x0, 1:n))

# numerical results are compared with the closed-form estimators, known independently
@testset "estimation" begin
    dt = 1 / 252

    @testset "loglikelihood" begin
        cir = CIR(1.5, 0.04, 0.3; dt)
        x = simulate(cir, 0.05, 50)
        @test loglikelihood(cir, x) ≈ logpdf(ForwardLaw(cir, 0, x[1], 1:50), x)
        @test loglikelihood(cir, [x x]) ≈ 2 * loglikelihood(cir, x)

        chain = FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])
        @test loglikelihood(chain, [1, 1, 2, 2]) ≈ log(0.9 * 0.1 * 0.8)
        @test loglikelihood(FiniteStateMarkovChain([1.0 0.0; 0.0 1.0]), [1, 2]) == -Inf
        @test_throws ArgumentError loglikelihood(cir, [0.05])
    end

    @testset "BrownianMotion" begin
        x = simulate(BrownianMotion(0.7; dt), 0.0, 1000)
        fitted = fit_mle(BrownianMotion, x; dt)
        @test fitted.sigma ≈ sqrt(mean(abs2, diff(x)) / dt) rtol = 1e-4
        @test fitted.dt == dt

        # the limits are where the log-likelihood has dropped by the chi-square threshold
        lower, upper = profile_interval(fitted, x, :sigma; level=0.9)
        @test lower < fitted.sigma < upper
        for s in (lower, upper)
            @test loglikelihood(fitted, x) - loglikelihood(BrownianMotion(s; dt), x) ≈
                  quantile(Chisq(1), 0.9) / 2 atol = 1e-2
        end
    end

    @testset "GeometricBrownianMotion" begin
        x = simulate(GeometricBrownianMotion(0.08, 0.2; dt), 100.0, 2520)
        r = diff(log.(x))
        fitted = fit_mle(GeometricBrownianMotion, x; dt)
        sigma = sqrt(mean(abs2, r .- mean(r)) / dt)
        @test fitted.sigma ≈ sigma rtol = 1e-4
        @test fitted.mu ≈ mean(r) / dt + sigma^2 / 2 rtol = 1e-3
    end

    @testset "OrnsteinUhlenbeck" begin
        x = simulate(OrnsteinUhlenbeck(2.0, 100.0, 5.0; dt), 100.0, 2520)
        prev, next = x[1:end-1], x[2:end]
        a, b = [ones(length(prev)) prev] \ next
        kappa = -log(b) / dt
        sigma = sqrt(mean(abs2, next .- a .- b .* prev) * 2 * kappa / (1 - b^2))
        fitted = fit_mle(OrnsteinUhlenbeck, x; dt)
        @test fitted.kappa ≈ kappa rtol = 1e-3
        @test fitted.theta ≈ a / (1 - b) rtol = 1e-4
        @test fitted.sigma ≈ sigma rtol = 1e-3
    end

    @testset "CIR" begin
        cir = CIR(1.5, 0.04, 0.3; dt)
        x = simulate(cir, 0.05, 2520)
        fitted = fit_mle(CIR, x; dt)
        @test loglikelihood(fitted, x) >= loglikelihood(cir, x)
        @test fitted.sigma ≈ 0.3 rtol = 0.05
        @test fit(CIR, x; dt) == fitted

        # same optimum from a far starting point
        far = fit_mle(CIR(20.0, 0.2, 1.0; dt), x)
        @test loglikelihood(far, x) ≈ loglikelihood(fitted, x) atol = 1e-4

        lower, upper = profile_interval(fitted, x, :kappa)
        @test lower < fitted.kappa < upper

        held = fit_mle(CIR, x; dt, fixed=(kappa=1.5,))
        @test held.kappa ≈ 1.5
        @test loglikelihood(held, x) <= loglikelihood(fitted, x)

        # several paths, (time, scenario)
        X = rand(MersenneTwister(2), ForwardLaw(cir, 0, 0.05, 1:100), 10)
        pooled = fit_mle(CIR, X; dt)
        @test loglikelihood(pooled, X) >= loglikelihood(cir, X)

        @test_throws ArgumentError fit_mle(CIR, x; dt, fixed=(mu=1.0,))
        @test_throws ArgumentError profile_interval(fitted, x, :mu)
        @test_throws ArgumentError profile_interval(fitted, x, :kappa; fixed=(kappa=1.5,))
    end

    @testset "PoissonCountingProcess" begin
        x = simulate(PoissonCountingProcess(12.0; dt=1/12), 0, 500)
        fitted = fit_mle(PoissonCountingProcess, x; dt=1/12)
        @test fitted.rate ≈ (x[end] - x[1]) / (500 / 12) rtol = 1e-4

        # no event at all: the rate has no lower limit
        none = zeros(Int, 50)
        silent = @test_logs (:warn, r"edge of its domain") match_mode=:any fit_mle(
            PoissonCountingProcess, none)
        @test silent.rate < 1e-6
        @test profile_interval(silent, none, :rate)[1] == 0.0

        @test_throws ArgumentError fit_mle(PoissonCountingProcess(1.0), [3, 2, 1])
    end

    @testset "FiniteStateMarkovChain, $m states" for m in (2, 3, 8)
        rng = MersenneTwister(m)
        P = rand(rng, m, m) .+ 0.05
        P ./= sum(P; dims=2)
        x = rand(rng, ForwardLaw(FiniteStateMarkovChain(P), 0, 1, 1:4000))
        counts = zeros(m, m)
        for i in 1:length(x)-1
            counts[x[i], x[i+1]] += 1
        end
        fitted = fit_mle(FiniteStateMarkovChain, x)
        @test transition_matrix(fitted) ≈ counts ./ sum(counts; dims=2) atol = 1e-4
        @test_throws ArgumentError fit_mle(FiniteStateMarkovChain, x; nstates=m - 1)
    end

    @testset "user-defined kernel" begin
        x = simulate(TestDrift(0.3), 0.0, 400)
        @test fit_mle(TestDrift(0.0), x).mu ≈ (x[end] - x[1]) / 400 atol = 1e-4
    end
end
