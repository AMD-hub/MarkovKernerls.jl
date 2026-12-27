using Documenter
import Distributions
using MarkovKernels

DocMeta.setdocmeta!(MarkovKernels, :DocTestSetup, :(using MarkovKernels); recursive=true)

makedocs(;
    sitename="MarkovKernels.jl",
    modules=[MarkovKernels],
    authors="Ahmed EL YOUSEFI",
    repo=Documenter.Remotes.GitHub("AMD-hub", "MarkovKernerls.jl"),
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        edit_link="main",
        canonical="https://AMD-hub.github.io/MarkovKernerls.jl",
    ),
    pages=[
        "Home" => "index.md",
        "Kernels" => "kernels.md",
        "Sampling and densities" => "forwardlaw.md",
        "Estimation" => "estimation.md",
        "Standard errors and p-values" => "inference.md",
        "Model checking" => "diagnostics.md",
        "Models" => "models.md",
        "Distributions" => "distributions.md",
    ],
    checkdocs=:exports,
)

deploydocs(; repo="github.com/AMD-hub/MarkovKernerls.jl", devbranch="main")
