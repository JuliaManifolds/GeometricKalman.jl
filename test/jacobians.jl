using Test, LinearAlgebra, Manifolds, LieGroups, RecursiveArrayTools
using FiniteDifferences: central_fdm, FiniteDifferences
using ForwardDiff: ForwardDiff
using GeometricKalman: default_discretization, default_jacobian_p_discrete,
    default_jacobian_w_discrete, car_f, car_h, car_sphere_f, car_sphere_h

# Use the dependencies' ordinary retractions on real arguments as an independent
# reference for both AD charts, including the small-angle SE(n) branches.
function check_jacobians(M, N, f, p, u, w)
    B = DefaultOrthonormalBasis()
    t = 0.3
    y = f(p, u, w, t)
    coords(z) = get_coordinates(N, y, inverse_retract(N, y, z), B)
    state(c) = coords(f(retract(M, p, get_vector(M, p, c, B)), u, w, t))
    noise(v) = coords(f(p, u, v, t))
    fdm = central_fdm(5, 1)
    Jp = default_jacobian_p_discrete(M, N, f)(p, u, w, t)
    Jw = default_jacobian_w_discrete(N, f)(p, u, w, t)
    Jp_ref = only(FiniteDifferences.jacobian(fdm, state, zeros(manifold_dimension(M))))
    Jw_ref = only(FiniteDifferences.jacobian(fdm, noise, w))
    @test Jp ≈ Jp_ref atol = 1.0e-8
    @test Jw ≈ Jw_ref atol = 1.0e-8
    return Jp, Jw
end

@testset "State and noise derivatives" begin
    M = SpecialEuclideanGroup(2)
    p = ArrayPartition([0.6 -0.8; 0.8 0.6], [1.2, -0.4])
    dt = 0.2
    f = default_discretization(M, car_f; dt = dt)
    @test f(p, 0.0, zeros(3), 0.0).x[2] ≈ p.x[2] + dt * 0.2 * p.x[1][:, 1]
    for u in (0.0, 1.0e-8, -0.8)
        F, L = check_jacobians(M, M, f, p, u, zeros(3))
        if iszero(u)
            @test F ≈ [1 0 0; 0 1 0; dt * 0.2 / sqrt(2) 0 1]
            @test L ≈ [sqrt(2) * dt 0 0; 0 dt 0; dt^2 * 0.2 / 2 0 dt]
        end
    end
    H, W = check_jacobians(M, Euclidean(2), car_h, p, 0.0, zeros(2))
    @test H ≈ hcat(zeros(2), p.x[1])
    @test W ≈ I

    M3 = SpecialEuclideanGroup(3)
    p3 = identity_element(M3, ArrayPartition)
    p3.x[2] .= [0.2, -0.1, 0.4]
    f3 = default_discretization(
        M3, (p, u, w, t) -> get_vector(M3, p, u + w, DefaultOrthonormalBasis()); dt = dt,
    )
    check_jacobians(M3, M3, f3, p3, [0.0, 0.0, 0.0, 0.1, 0.2, -0.1], zeros(6))

    S = Sphere(2)
    TS = TangentBundle(S)
    ps = ArrayPartition([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    fs = default_discretization(TS, car_sphere_f; dt = dt)
    check_jacobians(TS, TS, fs, ps, 0.4, zeros(4))
    check_jacobians(TS, S, car_sphere_h, ps, 0.4, zeros(2))
end

@testset "Differentiating a covariance reset on the sphere" begin
    M = Sphere(2)
    B = DefaultOrthonormalBasis()
    p = normalize([1.0, 0.3, -0.5])
    function transported(c)
        P = eltype(c).([0.3 0.1; 0.1 0.8])
        kf = discrete_kalman_filter_manifold(M, M, eltype(c).(p), identity, identity, P, P, P)
        q = exp(M, p, get_vector(M, p, c, B))
        GeometricKalman.move_covariance!(kf, q, P)
        return vec(kf.P_n)
    end
    c = [0.2, 0.4]
    J = ForwardDiff.jacobian(transported, c)
    J_ref = only(FiniteDifferences.jacobian(central_fdm(5, 1), transported, c))
    @test norm(J_ref) > 0.01
    @test J ≈ J_ref atol = 1.0e-8
end

@testset "Rotation and homogeneous matrix coordinates" begin
    for M in (SpecialOrthogonalGroup(3), Manifolds.Rotations(3), SpecialEuclideanGroup(2))
        p = Matrix{Float64}(I, 3, 3)
        f(p, q, w, t) = p
        J = default_jacobian_p_discrete(M, M, f)(p, nothing, zeros(3), 0.0)
        @test J ≈ I
    end
end
