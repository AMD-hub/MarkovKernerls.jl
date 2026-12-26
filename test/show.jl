# the text the REPL prints
report(x) = repr(MIME"text/plain"(), x)

@testset "show" begin
    @testset "default parameters" begin
        @test params(BrownianMotion()) == (1.0, 1.0)
        @test params(GeometricBrownianMotion()) == (0.0, 1.0, 1.0)
        @test params(OrnsteinUhlenbeck()) == (1.0, 0.0, 1.0, 1.0)
        @test params(CIR()) == (1.0, 1.0, 1.0, 1.0)
        @test params(ThreeHalves()) == (1.0, 1.0, 1.0, 1.0)
        @test params(RadialOrnsteinUhlenbeck()) == (1.0, 1.0, 1.0, 1.0)
        @test params(PoissonCountingProcess()) == (1.0, 1.0)
        @test params(CIR(; theta=0.04, dt=0.25)) == (1.0, 0.04, 1.0, 0.25)
    end

    @testset "kernels" begin
        k = CIR(2.0, 0.04, 0.3; dt=0.25)
        @test report(k) == """
            CIR kernel
            Parameters:
              kappa = 2.0
              theta = 0.04
              sigma = 0.3
            Time step:
              dt = 0.25"""
        @test repr(k) == "CIR(2.0, 0.04, 0.3; dt=0.25)"
        @test string([BrownianMotion()]) ==
              "BrownianMotion{Float64}[BrownianMotion(1.0; dt=1.0)]"

        # the single line is the constructor call
        for kernel in (BrownianMotion(), GeometricBrownianMotion(0.1, 0.2; dt=0.5),
                       OrnsteinUhlenbeck(), k, PoissonCountingProcess(3.0),
                       ThreeHalves(), RadialOrnsteinUhlenbeck(1.0, 0.5, 0.2; dt=0.5))
            @test eval(Meta.parse(repr(kernel))) === kernel
        end
    end

    @testset "finite-state chain" begin
        chain = FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])
        @test repr(chain) == "FiniteStateMarkovChain([0.9 0.1; 0.2 0.8])"
        @test report(chain) == """
            FiniteStateMarkovChain kernel
            States: 1:2
            Transition matrix P:
              0.9  0.1
              0.2  0.8"""
    end

    @testset "ForwardLaw" begin
        k = BrownianMotion()
        @test repr(ForwardLaw(k, 0, 0.5, 5)) ==
              "ForwardLaw(BrownianMotion(1.0; dt=1.0), 0, 0.5, 5)"
        @test repr(ForwardLaw(k, 0, 0.5, 1:252)) ==
              "ForwardLaw(BrownianMotion(1.0; dt=1.0), 0, 0.5, 1:252)"
        @test report(ForwardLaw(k, 0, 0.5, 5)) == """
            ForwardLaw of one future state
              kernel  = BrownianMotion(1.0; dt=1.0)
              t       = 0
              x       = 0.5
              horizon = 5
              size    = ()"""
        @test report(ForwardLaw(k, 2, 0.5, [1, 5, 9])) == """
            ForwardLaw of a trajectory
              kernel   = BrownianMotion(1.0; dt=1.0)
              t        = 2
              x        = 0.5
              horizons = 1:4:9
              size     = (4,)"""
        @test occursin("horizons = [1, 2, 7]", report(ForwardLaw(k, 0, 0.5, [1, 2, 7])))
    end

    @testset "FitSummary" begin
        path = rand(MersenneTwister(1), ForwardLaw(BrownianMotion(), 0, 0.0, 1:50))
        s = fit_summary(fit_mle(BrownianMotion, path), path)
        @test startswith(repr(s), "FitSummary(BrownianMotion, sigma=")
        @test !occursin('\n', repr(s))
        @test startswith(report(s), "BrownianMotion fitted by maximum likelihood")
    end

    @testset "PITTest" begin
        r = PITTest((statistic=0.1, pvalue=0.5), (statistic=8.0, pvalue=0.03),
                    (statistic=25.0, pvalue=0.005), 10, 199)
        @test repr(r) == "PITTest(uniformity p=0.5, dependence p=0.03, clustering p=0.005)"
        @test report(r) == """
            PIT test, 199 bootstrap samples, 10 lags

                        Statistic  p-value
            uniformity        0.1      0.5
            dependence          8     0.03  *
            clustering         25    0.005  **
            ---
            Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
            A small p-value is evidence against the model."""
        @test first.(collect(pairs(r))) == [:uniformity, :dependence, :clustering]
        @test r[:dependence] === r.dependence === r[2]
    end
end
