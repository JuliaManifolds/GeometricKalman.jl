# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] unreleased

### Added

* Added `Manopt.ManifoldNonlinearLeastSquaresObjective(pfo)` for filter parameter fitting.

### Changed

* Updated the filter and examples for LieGroups 0.1, Manifolds 0.11, Manopt 1 and RecursiveArrayTools 4.
* Restored ForwardDiff Jacobians for the EKF and parameter fitting. Covariance transport is now differentiated as part of the update.

### Fixed

* The default retractions now give correct derivatives at zero and small rotations on SO(3), SE(2) and SE(3).
* Corrected the unscented filter's sigma points for correlated covariances and the pairing of state and observation deviations in the update.
* Fixed the car and rotating-Earth examples for the new tangent conventions. The planar car uses body-frame velocities and stores the rotation before the position.
* Aligned parameter-fitting residuals with the reference trajectory. The first residual compares the initial state with the first reference sample. Subsequent residuals use the measurement at the same sample as the reference.

## [0.1.0] 2025-07-21

* Initial release. Contains:
  * `discrete_kalman_filter_manifold` for constructing Kalman filters whose state is represented by `KalmanState` with basic `predict!` and `update!` operations defined on it.
  * A set of propagation and update rules: `EKFPropagator`, `EKFUpdater`, `UnscentedPropagator` and `UnscentedUpdater`.
  * Basic covariance estimation algorithms: `CovarianceMatchingMeasurementCovarianceAdapter`, `CovarianceMatchingProcessCovarianceAdapter`.
  * Two examples (`gen_car_data`, `gen_car_sphere_data`).
