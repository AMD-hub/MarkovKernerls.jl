module MarkovKernelsOptimExt

using MarkovKernels
using Optim

function MarkovKernels._minimize(f, q0::Vector{Float64},
                                 optimizer::Union{Nothing,Optim.AbstractOptimizer})
    # Nelder-Mead is robust but degrades as the dimension grows
    method = optimizer !== nothing ? optimizer :
             length(q0) <= 4 ? NelderMead() : BFGS()
    # `g_tol` is the simplex spread for Nelder-Mead, the gradient norm otherwise
    options = Optim.Options(iterations=20_000, g_tol=method isa NelderMead ? 1e-10 : 1e-4)
    result = optimize(f, q0, method, options)

    # a Nelder-Mead simplex can collapse before the optimum: restart while it improves
    if method isa NelderMead
        for _ in 1:10
            again = optimize(f, Optim.minimizer(result), method, options)
            gain = Optim.minimum(result) - Optim.minimum(again)
            gain >= 0 && (result = again)
            gain > 1e-8 || break
        end
    end

    return Optim.minimizer(result), Optim.minimum(result), Optim.converged(result)
end

end # module
