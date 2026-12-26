@testset "InverseScaledNoncentralChisq" begin
    d, base = InverseScaledNoncentralChisq(0.5, 9.0, 2.0), NoncentralChisq(9.0, 2.0)
    @test params(d) == (0.5, 9.0, 2.0)
    @test pdf(d, 0.2) ≈ pdf(base, 10.0) / (0.5 * 0.2^2)
    @test logpdf(d, 0.2) ≈ log(pdf(d, 0.2))
    @test cdf(d, 0.2) ≈ ccdf(base, 10.0)
    @test ccdf(d, 0.2) ≈ cdf(base, 10.0)
    @test logcdf(d, 0.2) ≈ log(cdf(d, 0.2)) && logccdf(d, 0.2) ≈ log(ccdf(d, 0.2))
    @test cdf(d, quantile(d, 0.9)) ≈ 0.9 && ccdf(d, cquantile(d, 0.9)) ≈ 0.9
    @test pdf(d, -1.0) == 0 && logpdf(d, 0.0) == -Inf && cdf(d, 0.0) == 0
    @test sample_matches(d)

    # closed forms of the moments without noncentrality
    central = InverseScaledNoncentralChisq(0.5, 9.0, 0.0)
    @test mean(central) ≈ 1 / (0.5 * 7)
    @test var(central) ≈ 2 / (0.5^2 * 7^2 * 5)
    y = rand(MersenneTwister(1), d, 200_000)
    @test var(y) ≈ var(d) rtol = 0.05
    @test mean(InverseScaledNoncentralChisq(1.0, 1.5, 1.0)) == Inf
    @test var(InverseScaledNoncentralChisq(1.0, 3.0, 1.0)) == Inf
    @test_throws DomainError InverseScaledNoncentralChisq(0.0, 3.0, 2.0)
end
