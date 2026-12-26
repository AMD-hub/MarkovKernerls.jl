# Exact reference: a noncentral chi-squared law is a Poisson(λ/2) mixture of gamma laws
function mixture(f, ν, λ)
    μ = λ / 2
    width = 12 * sqrt(μ) + 30
    ks = max(0, floor(Int, μ - width)):ceil(Int, μ + width)
    w = [pdf(Poisson(μ), k) for k in ks]
    return sum(w[i] * f(Gamma(ν / 2 + k, 2)) for (i, k) in enumerate(ks)) / sum(w)
end

@testset "Large noncentrality" begin
    ν = 4.0
    for λ in (2.5e4, 1.0e6, 1.0e7), z in (-4.0, 0.0, 3.0)
        d = ScaledNoncentralChisq(1.0, ν, λ)
        x = ν + λ + z * sqrt(2ν + 4λ)
        F, S = mixture(g -> cdf(g, x), ν, λ), mixture(g -> ccdf(g, x), ν, λ)
        @test cdf(d, x) ≈ F rtol = 1e-5
        @test ccdf(d, x) ≈ S rtol = 1e-5
        @test logcdf(d, x) ≈ log(F) atol = 1e-5
        @test logccdf(d, x) ≈ log(S) atol = 1e-5
        @test quantile(d, F) ≈ x rtol = 1e-8
        @test cquantile(d, S) ≈ x rtol = 1e-8
        @test invlogcdf(d, log(F)) ≈ x rtol = 1e-8
        @test invlogccdf(d, log(S)) ≈ x rtol = 1e-8
    end

    # the two methods agree where they meet
    lo, hi = ScaledNoncentralChisq(1.0, ν, 1.999e4), ScaledNoncentralChisq(1.0, ν, 2.001e4)
    for p in (0.001, 0.5, 0.999)
        @test cdf(lo, quantile(lo, p)) ≈ p rtol = 1e-7
        @test cdf(hi, quantile(lo, p) + 20) ≈ p rtol = 2e-2
    end

    d = ScaledNoncentralChisq(2.0, ν, 1.0e6)
    @test cdf(d, -1.0) == 0 && cdf(d, 0.0) == 0 && ccdf(d, 0.0) == 1
    @test cdf(d, Inf) == 1 && isnan(cdf(d, NaN))
    @test quantile(d, 0) == 0 && quantile(d, 1) == Inf
    @test isnan(quantile(d, 1.5)) && isnan(cquantile(d, -0.5))
    @test isnan(invlogcdf(d, 0.5)) && isnan(invlogccdf(d, 0.5))

    # the transformed laws use the same functions
    for d in (InverseScaledNoncentralChisq(2.0, ν, 1.0e6), ScaledNoncentralChi(2.0, ν, 1.0e6))
        for p in (0.01, 0.5, 0.99)
            x = quantile(d, p)
            @test cdf(d, x) ≈ p rtol = 1e-8
            @test ccdf(d, cquantile(d, p)) ≈ p rtol = 1e-8
            @test quantile(d, p) ≈ invlogcdf(d, log(p))
            @test cquantile(d, p) ≈ invlogccdf(d, log(p))
        end
    end

    # a CIR transition over a very short step
    law = transition(CIR(2.0, 0.05, 0.02; dt=1.0e-4), 1, 0.05)
    @test cdf(law, mean(law)) ≈ 0.5 atol = 1e-2
    @test quantile(law, 0.5) ≈ mean(law) rtol = 1e-4
end
