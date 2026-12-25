using Test
using Distributions
using LinearAlgebra
using Random
using MarkovKernels

include("timeseries.jl")

@testset "time series" begin

    @testset "AR(1)" begin
        k = AR1(0.8, 0.5; c=1.0)
        d1 = transition(k, 0, 2.0)
        @test mean(d1) ≈ 2.6 && std(d1) ≈ 0.5
        d3 = transition(k, 0, 2.0, 3)
        @test mean(d3) ≈ 3.464 && var(d3) ≈ 0.5124
        @test mean(stationary(k)) ≈ 5.0
        @test var(stationary(k)) ≈ 0.25 / 0.36
        @test transition(AR1(1.0, 1.0; c=0.5), 0, 0.0, 4) == Normal(2.0, 2.0)  # random walk
        @test_throws ArgumentError stationary(AR1(1.0, 1.0))
        @test size(rand(ForwardLaw(k, 0, 2.0, 1:10), 4)) == (11, 4)            # (time, scenario)
    end

    @testset "VAR(1)" begin
        A = [0.5 0.1; 0.0 0.3]
        Σ = [1.0 0.3; 0.3 0.5]
        c = [1.0, 0.0]
        k = VAR1(A, Σ; c)
        x = [2.0, -1.0]
        d2 = transition(k, 0, x, 2)
        @test mean(d2) ≈ c + A * (c + A * x)
        @test cov(d2) ≈ A * Σ * A' + Σ
        S = cov(stationary(k))
        @test S ≈ A * S * A' + Σ
        y = rand(MersenneTwister(1), ForwardLaw(k, 0, x, 2), 100_000)          # (variable, scenario)
        @test vec(mean(y; dims=2)) ≈ mean(d2) atol = 0.02
        @test size(rand(ForwardLaw(k, 0, x, 1:10))) == (11, 2)                 # (time, variable)
        @test_throws DomainError VAR1(A, [1.0 2.0; 2.0 1.0])
    end

    @testset "ARMA" begin
        # ARMA(1,0) must agree with AR1
        f = forecast(ARMA(phi=[0.8], sigma=0.5, c=1.0), [2.0], 3)
        @test mean(f) ≈ 3.464 && var(f) ≈ 0.5124

        # ARMA(1,1), state = (X, e)
        k = ARMA(phi=[0.7], theta=[0.4])
        z = [2.0, 0.5]
        @test mean(forecast(k, z, 1)) ≈ 1.6 && var(forecast(k, z, 1)) ≈ 1.0
        @test mean(forecast(k, z, 2)) ≈ 1.12 && var(forecast(k, z, 2)) ≈ 1 + 1.1^2
        @test isstationary(k)

        # simulation agrees with the closed form
        f5 = forecast(k, z, 5)
        y = rand(MersenneTwister(1), ForwardLaw(k, 0, z, 5), 100_000)[1, :]
        @test mean(y) ≈ mean(f5) atol = 0.03
        @test std(y) ≈ std(f5) atol = 0.02

        # pure MA(1): beyond one step the past innovation is forgotten
        ma = ARMA(theta=[0.5])
        @test mean(forecast(ma, [0.0, 2.0], 1)) ≈ 1.0
        @test mean(forecast(ma, [0.0, 2.0], 2)) ≈ 0.0 atol = 1e-12
    end

    @testset "ARIMA" begin
        rw = ARIMA(d=1, sigma=2.0, c=0.5)                 # random walk with drift
        @test forecast(rw, [10.0], 4) == Normal(12.0, 4.0)
        @test !isstationary(rw)

        @test ARIMA(phi=[0.5], d=1).phi ≈ [1.5, -0.5]
        @test ARIMA(d=2).phi ≈ [2.0, -1.0]

        ima = ARIMA(theta=[-0.4])                         # ARIMA(0,1,1)
        f = forecast(ima, [3.0, 1.0], 5)
        @test mean(f) ≈ 3.0 - 0.4
        @test var(f) ≈ 1 + 4 * 0.6^2
    end

    @testset "filtering" begin
        k = ARMA(phi=[0.7], theta=[0.4])
        path = rand(MersenneTwister(1), ForwardLaw(k, 0, [0.0, 0.0], 1:200))
        out = filter_series(k, path[:, 1])                # only the observed series
        @test out.state ≈ path[end, :]                    # the innovations are recovered
        @test out.loglik ≈ sum(logpdf.(Normal(), path[2:end, 2]))
    end

    @testset "Augmented" begin
        garch = Augmented(Normal()) do t, z, η            # z = (return, variance)
            h = 0.1 + 0.1 * z[1]^2 + 0.8 * z[2]
            [sqrt(h) * η, h]
        end
        path = rand(ForwardLaw(garch, 0, [0.0, 1.0], 1:50))
        @test size(path) == (51, 2)
        @test path[2, 2] ≈ 0.9
        @test all(>(0), path[:, 2])

        # VAR(2), state = (X[t], X[t-1]), each of dimension 2
        A1, A2 = [0.5 0.1; 0.0 0.3], [0.2 0.0; 0.0 0.1]
        var2 = Augmented(MvNormal(zeros(2), [1.0 0.3; 0.3 0.5])) do t, z, ε
            [A1 * z[1:2] + A2 * z[3:4] + ε; z[1:2]]
        end
        path = rand(ForwardLaw(var2, 0, [1.0, 2.0, 0.0, 0.0], 1:5))
        @test path[2, 3:4] == [1.0, 2.0]                  # yesterday's value moved down
    end
end
