@testset "ScaledNoncentralChi" begin
    d, base = ScaledNoncentralChi(0.5, 3.0, 2.0), NoncentralChisq(3.0, 2.0)
    @test params(d) == (0.5, 3.0, 2.0)
    @test pdf(d, 1.2) ≈ pdf(base, 2.4^2) * 2 * 1.2 / 0.5^2
    @test logpdf(d, 1.2) ≈ log(pdf(d, 1.2))
    @test cdf(d, 1.2) ≈ cdf(base, 2.4^2)
    @test cdf(d, quantile(d, 0.9)) ≈ 0.9 && ccdf(d, cquantile(d, 0.9)) ≈ 0.9
    @test pdf(d, -1.0) == 0 && pdf(d, 0.0) == 0 && cdf(d, 0.0) == 0
    @test sample_matches(d)
    y = rand(MersenneTwister(1), d, 200_000)
    @test var(y) ≈ var(d) rtol = 0.05

    # without noncentrality it is a scaled chi distribution
    @test mean(ScaledNoncentralChi(2.0, 5.0, 0.0)) ≈ 2 * mean(Chi(5.0))
    # one degree of freedom is the absolute value of a normal variable
    folded = ScaledNoncentralChi(2.0, 1.0, 4.0)
    @test pdf(folded, 0.0) ≈ pdf(Normal(4.0, 2.0), 0.0) * 2
    @test_throws DomainError ScaledNoncentralChi(1.0, 0.0, 2.0)
end
