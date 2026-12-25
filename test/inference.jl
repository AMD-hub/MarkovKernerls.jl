using Logging: NullLogger, with_logger

# standard errors are compared with the closed forms of the Fisher information
@testset "inference" begin
    dt = 1 / 252
    n = 2000

    @testset "closed-form standard errors" begin
        x = simulate(BrownianMotion(0.7; dt), 0.0, n)
        fitted = fit_mle(BrownianMotion, x; dt)
        @test only(stderror(fitted, x)) ≈ fitted.sigma / sqrt(2n) rtol = 1e-3

        x = simulate(GeometricBrownianMotion(0.08, 0.2; dt), 100.0, n)
        fitted = fit_mle(GeometricBrownianMotion, x; dt)
        @test stderror(fitted, x) ≈
              [fitted.sigma / sqrt(n * dt), fitted.sigma / sqrt(2n)] rtol = 1e-2

        x = simulate(PoissonCountingProcess(20; dt), 0, n)
        fitted = fit_mle(PoissonCountingProcess, x; dt)
        @test only(stderror(fitted, x)) ≈ sqrt(fitted.rate / (n * dt)) rtol = 1e-3
    end

    @testset "summary" begin
        x = simulate(GeometricBrownianMotion(0.08, 0.2; dt), 100.0, n)
        fitted = fit_mle(GeometricBrownianMotion, x; dt)
        s = fit_summary(fitted, x)
        se = stderror(s)

        @test coefnames(s) == ["mu", "sigma"]
        @test coef(s) == [fitted.mu, fitted.sigma]
        @test s.z[1] ≈ fitted.mu / se[1]
        @test s.pvalue[1] ≈ 2 * ccdf(Normal(), abs(s.z[1]))
        @test isnan(s.pvalue[2])                       # no default test of sigma = 0
        @test confint(s)[1, :] ≈ fitted.mu .+ [-1, 1] .* quantile(Normal(), 0.975) .* se[1]
        @test all(confint(s)[2, :] .> 0)
        @test vcov(s) ≈ vcov(s)'
        @test sqrt.(diag(vcov(fitted, x))) ≈ se
        @test confint(fitted, x; level=0.5)[1, 1] > confint(s)[1, 1]

        ℓ = loglikelihood(fitted, x)
        @test loglikelihood(s) == ℓ
        @test nobs(s) == n && dof(s) == 2
        @test aic(s) ≈ 4 - 2ℓ && aic(fitted, x) ≈ aic(s)
        @test bic(s) ≈ 2 * log(n) - 2ℓ && bic(fitted, x) ≈ bic(s)
        @test aicc(s) ≈ aic(s) + 12 / (n - 3) && aicc(fitted, x) ≈ aicc(s)

        at_estimate = fit_summary(fitted, x; null=(sigma=fitted.sigma,))
        @test at_estimate.pvalue[2] ≈ 1
        @test_throws ArgumentError fit_summary(fitted, x; null=(sigma=0.0,))
        @test_throws ArgumentError fit_summary(fitted, x; null=(kappa=1.0,))
        @test_throws ArgumentError fit_summary(fitted, x; level=1.2)
        @test_throws ArgumentError fit_summary(fitted, x; nboot=5)

        text = sprint(show, MIME"text/plain"(), s)
        @test all(w -> occursin(w, text), ("Std. Error", "Pr(>|z|)", "Signif. codes", "AIC", "sigma"))
        @test coeftable(s).rownms == ["mu", "sigma"]

        # parameters that are not a maximum likelihood fit are reported as such
        @test_logs (:warn, r"not at the maximum") match_mode = :any fit_summary(
            GeometricBrownianMotion(1.0, fitted.sigma; dt), x)
    end

    @testset "fixed parameters" begin
        x = simulate(OrnsteinUhlenbeck(2.0, 0.03, 0.01; dt), 0.03, n)
        fitted = fit_mle(OrnsteinUhlenbeck, x; dt, fixed=(kappa=2.0,))
        s = fit_summary(fitted, x; fixed=(kappa=2.0,))
        @test s.isfixed == [true, false, false]
        @test isnan(s.stderr[1]) && all(isfinite, s.stderr[2:3])
        @test dof(s) == 2 && aic(fitted, x; fixed=(kappa=2.0,)) ≈ aic(s)
        @test_throws ArgumentError fit_summary(fitted, x; fixed=(kappa=1.0,))
    end

    @testset "finite-state chain" begin
        x = simulate(FiniteStateMarkovChain([0.9 0.1; 0.3 0.7]), 1, n)
        fitted = fit_mle(FiniteStateMarkovChain, x)
        s = fit_summary(fitted, x)
        visits = [count(==(i), x[1:end-1]) for i in 1:2]
        P = fitted.P
        @test coefnames(s) == ["P[1,1]", "P[1,2]", "P[2,1]", "P[2,2]"]
        @test stderror(s) ≈ [sqrt(P[i, j] * (1 - P[i, j]) / visits[i]) for i in 1:2 for j in 1:2]
        @test all(0 .< s.lower .< s.estimate .< s.upper .< 1)
        @test dof(s) == 2
        @test_throws ArgumentError fit_summary(fitted, x; nboot=99)
        # a transition never observed has no standard error
        never = fit_summary(FiniteStateMarkovChain([0.5 0.5; 1.0 0.0]), [1, 1, 2, 1, 1, 2, 1])
        @test all(isnan, never.stderr[3:4])
    end

    @testset "bootstrap" begin
        x = simulate(GeometricBrownianMotion(0.08, 0.2; dt), 100.0, 505)
        fitted = fit_mle(GeometricBrownianMotion, x; dt)
        wald = fit_summary(fitted, x)
        s = fit_summary(fitted, x; nboot=399, rng=MersenneTwister(2))
        @test s.nboot == 399
        @test s.stderr == wald.stderr
        # increments are Gaussian: the bootstrap agrees with the large-sample theory
        @test s.pvalue[1] ≈ wald.pvalue[1] atol = 0.15
        @test all(abs.(confint(s) .- confint(wald)) .< 0.5 .* wald.stderr)
        @test occursin("bootstrap", sprint(show, MIME"text/plain"(), s))
    end

    @testset "mean_reversion_test" begin
        reverting = simulate(OrnsteinUhlenbeck(20.0, 0.03, 0.01; dt), 0.03, n)
        walk = simulate(BrownianMotion(0.01; dt), 0.03, n)
        @test mean_reversion_test(reverting; nboot=199, rng=MersenneTwister(1)).pvalue == 1 / 200
        result = mean_reversion_test(walk; nboot=199, rng=MersenneTwister(1))
        @test 0.005 < result.pvalue <= 1
        # the statistic is the t value of (b - 1) in the regression of the next value
        x, y = walk[1:end-1], walk[2:end]
        X = [ones(length(x)) x]
        β = X \ y
        s² = sum(abs2, y - X * β) / (length(y) - 2)
        @test result.statistic ≈ (β[2] - 1) / sqrt(s² * inv(X'X)[2, 2])
        # units and origin do not matter
        @test mean_reversion_test(100 .* walk .+ 5; nboot=19).statistic ≈ result.statistic
        @test mean_reversion_test([walk reverting]; nboot=19).statistic < 0
        @test_throws ArgumentError mean_reversion_test(fill(1.0, 10))
        @test_throws ArgumentError mean_reversion_test([1.0, 2.0])
    end
end
