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

    # large noncentrality λ: E = sqrt(λ) (1 + (ν-1)/2λ - ...), Var = 1 - (ν-1)/2λ + O(1/λ²)
    for λ in (1.0e6, 1.0e8, 1.0e10)
        big = ScaledNoncentralChi(1.0, 4.0, λ)
        @test var(big) ≈ 1 - 3 / 2λ rtol = 1e-8
        @test mean(big) ≈ sqrt(λ) * (1 + 3 / 2λ) rtol = 1e-12
    end
    # the direct formula is accurate when the noncentrality is moderate, whatever `dof`
    for ν in (0.5, 4.0, 150.0, 5000.0), λ in (0.0, 3.0, 300.0)
        d = ScaledNoncentralChi(2.0, ν, λ)
        @test var(d) ≈ 4 * (ν + λ) - mean(d)^2 rtol = 1e-7
    end
end
