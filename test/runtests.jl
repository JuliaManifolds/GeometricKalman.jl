using Test, Random
Random.seed!(42)
using GeometricKalman

using Manifolds, LieGroups

include("test_processes.jl")

include("basic_filtering.jl")
include("jacobians.jl")

include("llpf_comparison.jl")
include("parameter_fitting.jl")

Random.seed!(42)
include("test_rotating_earth.jl")
