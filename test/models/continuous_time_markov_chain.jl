@testset "ContinuousTimeMarkovChain" begin
    a, b, dt = 0.7, 1.9, 0.25
    Q = [-a a; b -b]
    chain = ContinuousTimeMarkovChain(Q; dt)
    @test nstates(chain) == 2
    @test generator(chain) == Q
    @test params(chain) == (Q, dt)

    # two states: the law is known in closed form
    for s in (1, 3, 40)
        e = exp(-(a + b) * s * dt)
        exact = [b + a*e a - a*e; b - b*e a + b*e] ./ (a + b)
        @test transition_probabilities(chain, 1, s) ≈ exact[1, :]
        @test transition_probabilities(chain, 2, s) ≈ exact[2, :]
    end
    @test transition_matrix(chain) ≈ exp(Q * dt)

    # agrees with the general matrix exponential, over short and long steps
    R = [-3.0 2.0 1.0; 0.5 -0.5 0.0; 0.0 4.0 -4.0]
    for h in (1e-6, 0.3, 5.0, 200.0)
        P = transition_matrix(ContinuousTimeMarkovChain(R; dt=h))
        @test P ≈ exp(R * h)
        @test all(>=(0), P) && all(≈(1), sum(P; dims=2))
    end

    # a state many jumps away keeps a small positive probability
    m = 30
    birth = zeros(m, m)
    for i in 1:m-1
        birth[i, i], birth[i, i+1] = -1.0, 1.0
    end
    p = transition_probabilities(ContinuousTimeMarkovChain(birth; dt=0.1), 1)
    @test p[m] > 0
    @test p[m] ≈ ccdf(Poisson(0.1), m - 2) rtol = 1e-10

    # no jumps at all
    still = ContinuousTimeMarkovChain(zeros(2, 2))
    @test transition_matrix(still) == [1 0; 0 1]

    @test_throws DomainError ContinuousTimeMarkovChain([-1.0 0.5; 2.0 -2.0])
    @test_throws DomainError ContinuousTimeMarkovChain([1.0 -1.0; 2.0 -2.0])
    @test_throws DomainError ContinuousTimeMarkovChain([-1.0 1.0])
    @test_throws DomainError ContinuousTimeMarkovChain(Q; dt=0.0)
    @test_throws ArgumentError transition(chain, 0, 1, 0)

    # frequencies of X₃ given X₀ = 1
    y = rand(MersenneTwister(1), ForwardLaw(chain, 0, 1, 3), 100_000)
    @test eltype(y) == Int
    @test count(==(1), y) / length(y) ≈ transition_probabilities(chain, 1, 3)[1] atol = 0.01
end

@testset "ContinuousTimeMarkovChain estimation" begin
    Q = [-1.0 0.8 0.2; 0.5 -1.0 0.5; 0.3 1.2 -1.5]
    truth = ContinuousTimeMarkovChain(Q; dt=0.2)
    path = rand(MersenneTwister(2), ForwardLaw(truth, 0, 1, 1:20_000))

    fitted = fit_mle(ContinuousTimeMarkovChain, path; dt=0.2)
    @test generator(fitted) ≈ Q rtol = 0.1
    @test loglikelihood(fitted, path) >= loglikelihood(truth, path)

    # the fitted rates do not depend on the unit of time
    hours = fit_mle(ContinuousTimeMarkovChain, path; dt=0.2 * 24)
    @test generator(hours) .* 24 ≈ generator(fitted) rtol = 1e-4

    # the likelihood agrees with the sum over transitions
    direct = sum(transition_logpdf(truth, i - 1, path[i], path[i+1]) for i in 1:200)
    @test loglikelihood(truth, path[1:201]) ≈ direct

    s = fit_summary(fitted, path)
    @test coefnames(s) == ["Q[1,2]", "Q[1,3]", "Q[2,1]", "Q[2,3]", "Q[3,1]", "Q[3,2]"]
    @test coef(s) == [generator(fitted)[i, j] for i in 1:3 for j in 1:3 if i != j]
    @test dof(s) == 6
    @test all(isfinite, stderror(s)) && all(>(0), stderror(s))
    # the true rates are within 4 standard errors
    true_rates = [Q[i, j] for i in 1:3 for j in 1:3 if i != j]
    @test all(abs.(coef(s) .- true_rates) .< 4 .* stderror(s))
    @test aic(fitted, path) ≈ aic(s) && bic(fitted, path) ≈ bic(s)
    @test_throws ArgumentError fit_summary(fitted, path; nboot=19)
    @test_throws ArgumentError fit_summary(fitted, path; fixed=(a=1.0,))

    # the discrete-time chain contains this one, so it fits at least as well
    free = fit_mle(FiniteStateMarkovChain, path)
    @test loglikelihood(free, path) >= loglikelihood(fitted, path) - 1e-6
    table = compare_models([fitted, free], path)
    @test dof(table) == [6, 6]

    # observations with gaps
    times = [t for t in 0:20_000 if t % 3 != 1]
    seen = path[times .+ 1]
    @test loglikelihood(truth, times, seen) ≈
          invoke(loglikelihood, Tuple{AbstractMarkovKernel{Univariate},AbstractVector{<:Integer},
                                      AbstractVecOrMat{<:Real}}, truth, times, seen)
    gapped = fit_mle(ContinuousTimeMarkovChain, times, seen; dt=0.2)
    @test generator(gapped) ≈ Q rtol = 0.15

    # model check on data from the model
    check = pit_test(fitted, path[1:500]; refit=false, nboot=19, rng=MersenneTwister(3))
    @test check.uniformity.pvalue > 0.01

    # several paths, and a state that is never observed
    paths = reshape(path[1:2000], 500, 4)
    @test nstates(fit_mle(ContinuousTimeMarkovChain, paths; dt=0.2)) == 3
    four = fit_mle(ContinuousTimeMarkovChain, path[1:500]; dt=0.2, nstates=4)
    @test nstates(four) == 4
    # the data say nothing about the rates out of the fourth state: no standard errors
    s4 = @test_logs (:warn,) match_mode = :any fit_summary(four, path[1:500])
    out = [startswith(name, "Q[4,") for name in coefnames(s4)]
    @test all(isnan, stderror(s4)[out])
end

@testset "ContinuousTimeMarkovChain with an absorbing state" begin
    truth = ContinuousTimeMarkovChain([-0.5 0.5; 0.0 0.0]; dt=0.1)
    path = rand(MersenneTwister(4), ForwardLaw(truth, 0, 1, 1:300))
    # the rate out of the absorbing state is zero, at the edge of its domain: no warning
    fitted = @test_logs fit_mle(ContinuousTimeMarkovChain, path; dt=0.1)
    @test generator(fitted)[2, 1] < 1e-6
    s = @test_logs (:warn,) match_mode = :any fit_summary(fitted, path)
    @test isfinite(stderror(s)[1]) && isnan(stderror(s)[2])
end

@testset "ContinuousTimeMarkovChain display" begin
    chain = ContinuousTimeMarkovChain([-1.0 1.0; 2.0 -2.0]; dt=0.5)
    @test repr(chain) == "ContinuousTimeMarkovChain([-1.0 1.0; 2.0 -2.0]; dt=0.5)"
    again = eval(Meta.parse(repr(chain)))
    @test params(again) == params(chain)
    text = repr(MIME"text/plain"(), chain)
    @test occursin("Generator Q:", text) && occursin("dt = 0.5", text)
end
