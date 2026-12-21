using GeometricKalman, Test, LinearAlgebra, Distributions
using Manifolds, Manopt
using LieGroups
using RecursiveArrayTools

using GeometricKalman: gen_car_data, default_discretization, car_h, car_f, car_control

using GeometricKalman: make_kalman_parameter_fitting_objective

using Random
using FiniteDifferences: central_fdm, FiniteDifferences

Random.seed!(10)

@testset "Parameter fitting" begin
    dt = 0.01
    vt = 5
    times, samples, controls, measurements = gen_car_data(;
        vt = vt,
        N = 200,
        noise_f_distr = MvNormal([0.0, 0.0, 0.0], 1.0e3 * diagm([0.001, 1.0e-10, 1.0])),
        noise_h_distr = MvNormal([0.0, 0.0], diagm([0.001, 0.001])),
    )
    M = SpecialEuclideanGroup(2)
    M_obs = Euclidean(2)
    p0 = ArrayPartition([1.0 0.0; 0.0 1.0], [0.0, 0.0])
    P0 = diagm([0.1, 0.1, 0.1])
    Q = diagm([0.5, 0.5, 2])
    R = diagm([0.001, 0.001])
    car_f_adapted(p, q, noise, t::Real) = car_f(p, q, noise, t::Real; vt = vt)
    f_tilde = default_discretization(M, car_f_adapted; dt = dt)

    M_obj = Euclidean(2)
    MLC = MetricManifold(SymmetricPositiveDefinite(3), Manifolds.LogCholeskyMetric())
    M_fit = ProductManifold(M, MLC)
    ref_samples = [s.x[2] for s in samples]

    sp = WanMerweSigmaPoints(; α = 1.0)
    params = [
        (
            "EKF",
            (; propagator = EKFPropagator(M, f_tilde), updater = EKFUpdater(M, M_obs, car_h)),
        ),
        (
            "UKF",
            (;
                propagator = UnscentedPropagator(M; sigma_points = sp),
                updater = UnscentedUpdater(; sigma_points = sp),
            ),
        ),
        (
            "EKF adaptive α=0.99",
            (;
                propagator = EKFPropagator(M, f_tilde),
                updater = EKFUpdater(M, M_obs, car_h),
                measurement_covariance_adapter = CovarianceMatchingMeasurementCovarianceAdapter(
                    0.99,
                ),
                process_covariance_adapter = CovarianceMatchingProcessCovarianceAdapter(0.99),
            ),
        ),
    ]

    for (name, filter_kwargs) in params
        param = InitialConditionKFOParametrization(Q, R)
        pfo = make_kalman_parameter_fitting_objective(
            M,
            M_obs,
            M_obj,
            M_fit,
            f_tilde,
            car_h,
            filter_kwargs,
            param,
            kf -> kf.p_n.x[2],
            ref_samples,
            controls,
            measurements,
        )
        p_obj_0 = ArrayPartition(p0, P0)
        p0_fit = ArrayPartition(
            (
                ArrayPartition(
                    (
                        [
                            0.9557783729864522 -0.294087914969946
                            0.294087914969946 0.9557783729864522
                        ],
                        [-0.8130014698819994, 0.3488192469303957],
                    )
                ),
                [
                    1.7876311836310539 -0.037296495926160356 -0.011256525508958892
                    -0.037296495926160356 1.703958045682071 0.13081016832413883
                    -0.011256525508958892 0.13081016832413883 1.8699978699525148
                ],
            )
        )
        nlso = ManifoldNonlinearLeastSquaresObjective(pfo)
        r = GeometricKalman.residuals(pfo, p0_fit)
        @test Manopt.get_cost(M_fit, nlso, p0_fit) ≈ GeometricKalman.objective(pfo, p0_fit)

        # Differentiate the entire trajectory, including both levels of AD,
        # covariance updates and the log-Cholesky coordinates of P0.
        B = pfo.jacobian_basis_arg
        point(c) = exp(M_fit, p0_fit, get_vector(M_fit, p0_fit, c, B))
        fdm = central_fdm(5, 1)
        c0 = zeros(manifold_dimension(M_fit))
        J_ref = only(FiniteDifferences.jacobian(fdm, c -> GeometricKalman.residuals(pfo, point(c)), c0))
        g_ref = only(FiniteDifferences.grad(fdm, c -> GeometricKalman.objective(pfo, point(c)), c0))
        J = GeometricKalman.jacobian(pfo, p0_fit)
        @test J ≈ J_ref atol = 1.0e-7
        @test GeometricKalman.jacobian!(pfo, similar(J), p0_fit) ≈ J_ref atol = 1.0e-7
        @test J' * r ≈ g_ref atol = 1.0e-7
        g = Manopt.get_gradient(M_fit, nlso, p0_fit; jacobian_cache = [J])
        @test get_coordinates(M_fit, p0_fit, g, B) ≈ g_ref atol = 1.0e-7

        if name in ["EKF", "UKF"]
            lm_fit = LevenbergMarquardt(
                M_fit,
                nlso,
                p0_fit;
                use_unified_basis = true,
                stopping_criterion = StopAfterIteration(50) | StopWhenGradientNormLess(1.0e-4),
            )
            @test is_point(M_fit, lm_fit)
            @test GeometricKalman.objective(pfo, lm_fit) < GeometricKalman.objective(pfo, p0_fit)
            @test GeometricKalman.objective(pfo, lm_fit) <=
                2 * GeometricKalman.objective(pfo, p_obj_0)
        end
    end
end
