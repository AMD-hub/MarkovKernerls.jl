@testset "ScaledNoncentralChisq" begin
    d, base = ScaledNoncentralChisq(0.5, 3.0, 2.0), NoncentralChisq(3.0, 2.0)
    @test params(d) == (0.5, 3.0, 2.0)
    @test mean(d) ≈ 0.5 * mean(base) && var(d) ≈ 0.25 * var(base)
    @test pdf(d, 1.2) ≈ 2 * pdf(base, 2.4)
    @test logpdf(d, 1.2) ≈ log(pdf(d, 1.2))
    @test cdf(d, 1.2) ≈ cdf(base, 2.4)
    @test quantile(d, 0.9) ≈ 0.5 * quantile(base, 0.9)
    @test pdf(d, -1.0) == 0 && logpdf(d, -1.0) == -Inf
    @test sample_matches(d)
    @test_throws DomainError ScaledNoncentralChisq(0.0, 3.0, 2.0)
end
