@testset "ShiftedPoisson" begin
    d, base = ShiftedPoisson(3, 2.5), Poisson(2.5)
    @test params(d) == (3, 2.5)
    @test (minimum(d), maximum(d)) == (3, Inf)
    @test mean(d) == 5.5 && var(d) == 2.5
    for f in (skewness, kurtosis, entropy)
        @test f(d) ≈ f(base)
    end
    for k in 0:12
        @test pdf(d, k + 3) ≈ pdf(base, k)
        @test logpdf(d, k + 3) ≈ logpdf(base, k)
        @test cdf(d, k + 3.5) ≈ cdf(base, k)
        @test ccdf(d, k + 3) ≈ ccdf(base, k)
    end
    @test pdf(d, 3.5) == 0 && logpdf(d, 2) == -Inf && cdf(d, 2) == 0
    @test quantile.(d, (0.1, 0.5, 0.9)) == 3 .+ quantile.(base, (0.1, 0.5, 0.9))
    @test sample_matches(d)

    point = ShiftedPoisson(4, 0.0)                     # rate 0: point mass
    @test pdf(point, 4) == 1 && all(==(4), rand(point, 10))
    @test_throws DomainError ShiftedPoisson(-1, 1.0)
    @test_throws DomainError ShiftedPoisson(0, -1.0)
end
