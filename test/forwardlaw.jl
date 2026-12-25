@testset "ForwardLaw shapes" begin
    bm = BrownianMotion()
    p = ForwardLaw(bm, 0, 0.0, 5)                        # scalar state
    q = ForwardLaw(TestMvBM(2), 0, [0.0, 0.0], 5)        # vector state
    @test rand(p) isa Float64
    @test size(rand(p, 3)) == (3,)
    @test size(rand(p, 3, 4)) == (3, 4)
    @test size(rand(q, 3)) == (2, 3)                     # (variable, scenario)

    f1 = ForwardLaw(bm, 0, 0.0, 1:100)
    f2 = ForwardLaw(TestMvBM(2), 0, [0.0, 0.0], 1:100)
    x1, x2 = rand(f1), rand(f2)
    @test size(x1) == (101,) && x1[1] == 0.0             # starts at xₜ
    @test size(x2) == (101, 2) && x2[1, :] == [0.0, 0.0] # (time, variable)
    @test size(rand(f1, 3)) == (101, 3)                  # (time, scenario)
    A = Array{Float64}(undef, size(f2)..., 3)            # (time, variable, scenario)
    rand!(f2, A)
    @test all(A[1, :, :] .== 0.0)
    @test logpdf(f2, x2) > -Inf
end
