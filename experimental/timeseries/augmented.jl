# State augmentation: a process with memory becomes Markov once the state holds
# everything the next value depends on. The next state is then a DETERMINISTIC
# function of the current state and ONE new innovation.

"""
    PushForward(noise, map)

The law of `map(ε)` with `ε ~ noise`. This is the one-step law of an augmented
state: most of its components are copies of the past, so it has no density on
the state space, but it can always be sampled.
"""
struct PushForward{D,F}
    noise::D
    map::F
end

Base.rand(rng::AbstractRNG, d::PushForward) = d.map(rand(rng, d.noise))

"""
    Augmented(update, noise)

A generic kernel on an augmented state `z`, for any process of the form

    z[t+1] = update(t, z[t], ε[t+1]),      ε ~ noise.

`update` must return a new vector of the same length as `z`. Use a `do` block:

    garch = Augmented(Normal()) do t, z, η          # z = (return, variance)
        h = 0.1 + 0.1 * z[1]^2 + 0.8 * z[2]
        [sqrt(h) * η, h]
    end

Sampling only (`rand`, paths through `ForwardLaw`); no densities.
"""
struct Augmented{F,D} <: AbstractMarkovKernel{Multivariate,Continuous}
    update::F
    noise::D
end

transition(k::Augmented, t::Integer, z::AbstractVector{<:Real}) =
    PushForward(k.noise, ε -> k.update(t, z, ε))
