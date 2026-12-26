//! Closed forms, invariances and refusals of the fixed-energy geodesic.
//!
//! Bounds written as `1e-8`, `1e-9`, `2e-6`, `3e-6` and `0.002` are the checks
//! in the C++ tests of the same algorithms. The integrals `4/15` and
//! `2 sqrt(2) / 3` are the Jacobi lengths of the cubic and quartic wells.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array, s};
use rginstanton::geodesic::{
    ZeroEnergyOptions, evaluate_zero_energy_geodesic, jacobi_arc_to_turning_contour,
    optimize_zero_energy_geodesic, project_sphere_energy, regrid_geodesic_path,
};
use rginstanton::{
    HarmonicTurningTail, LinearPotentialAction, PathSurface, PointSurface, PotentialEvaluation,
    ReferenceDiscretization, RingAction, RingClosure, SaddleError, StationaryPoint,
    ThermalStartOptions, thermal_instanton_start,
};

struct RotatedCubic {
    rotation: Array2<f64>,
}

impl RotatedCubic {
    fn value(&self, point: ArrayView1<f64>) -> PotentialEvaluation {
        let x = self.rotation.t().dot(&point);
        let gradient = self.rotation.dot(&array![
            x[0] - 1.5 * x[0] * x[0],
            4.0 * x[1] + 0.3 * x[1] * x[1]
        ]);
        PotentialEvaluation {
            energy: 0.5 * x[0] * x[0] * (1.0 - x[0]) + 2.0 * x[1] * x[1] + 0.1 * x[1].powi(3),
            gradient,
        }
    }
}

impl PointSurface for RotatedCubic {
    fn eval(&self, point: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let value = self.value(point);
        Ok((value.energy, value.gradient))
    }
}

impl PathSurface for RotatedCubic {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(points
            .rows()
            .into_iter()
            .map(|point| {
                let x = self.rotation.t().dot(&point);
                let hessian = array![[1.0 - 3.0 * x[0], 0.0], [0.0, 4.0 + 0.6 * x[1]]];
                self.rotation.dot(&hessian).dot(&self.rotation.t())
            })
            .collect())
    }
}

fn rotation(angle: f64) -> Array2<f64> {
    array![[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]]
}

fn cubic_seed(n: usize, rotation: &Array2<f64>) -> Vec<Array1<f64>> {
    (0..n)
        .map(|j| {
            let s = j as f64 / (n - 1) as f64;
            let x = array![0.01 + s, 0.0002 + 0.012 * (std::f64::consts::PI * s).sin()];
            rotation.dot(&x)
        })
        .collect()
}

#[test]
fn rotated_cubic_geodesic_has_the_known_action() {
    let rotation = rotation(0.37);
    let mut diagonal = Array2::zeros((2, 2));
    diagonal[(0, 0)] = 1.0;
    diagonal[(1, 1)] = 2.0;
    let omega = rotation.dot(&diagonal).dot(&rotation.t());
    let surface = RotatedCubic {
        rotation: rotation.clone(),
    };
    let options = ZeroEnergyOptions::default()
        .with_force_tolerance(1e-8)
        .with_momentum_tolerance(1e-10)
        .with_radius_tolerance(1e-11)
        .with_mesh_tolerance(1e-11)
        .with_energy_tolerance(1e-11);
    for n in [17, 33] {
        let seed = cubic_seed(n, &rotation);
        let found = optimize_zero_energy_geodesic(
            omega.view(),
            0.01,
            &seed,
            &surface,
            &options,
            |_| Ok(None),
            |_| {},
        )
        .unwrap();
        assert!(found.converged, "{}", found.failure);
        assert!(found.evaluation.tail_points_outward && found.evaluation.turning_points_inward);
        assert!((norm(&found.path[0]) - 0.01).abs() < options.radius_tolerance);
        for point in &found.path {
            assert!(rotation.t().dot(point)[1].abs() < 1e-8);
        }
        let end = rotation.t().dot(found.path.last().unwrap());
        assert!((end[0] - 1.0).abs() < 1e-9);
        let mut native = found.native.clone();
        native.last_mut().unwrap().energy = 0.0;
        let arc = jacobi(&found.path, &native);
        let action = 2.0 * arc.action + found.path[0].dot(&omega.dot(&found.path[0]));
        assert!((action - 8.0 / 15.0).abs() < 0.002, "{action}");
    }
}

#[test]
fn block_jacobian_matches_a_central_difference() {
    let rotation = rotation(0.37);
    let mut diagonal = Array2::zeros((2, 2));
    diagonal[(0, 0)] = 1.0;
    diagonal[(1, 1)] = 2.0;
    let omega = rotation.dot(&diagonal).dot(&rotation.t());
    let surface = RotatedCubic { rotation };
    let path = cubic_seed(5, &surface.rotation);
    let native: Vec<_> = path
        .iter()
        .map(|point| surface.value(point.view()))
        .collect();
    let hessians = surface.search_hessians(stack(&path).view()).unwrap();
    let base =
        evaluate_zero_energy_geodesic(omega.view(), 0.01, &path, &native, 1.0, &hessians, &[])
            .unwrap();
    let step = 1e-7;
    for node in 0..path.len() {
        for axis in 0..2 {
            let mut plus = path.clone();
            let mut minus = path.clone();
            plus[node][axis] += step;
            minus[node][axis] -= step;
            let a = evaluate_zero_energy_geodesic(
                omega.view(),
                0.01,
                &plus,
                &values(&surface, &plus),
                1.0,
                &[],
                &[],
            )
            .unwrap();
            let b = evaluate_zero_energy_geodesic(
                omega.view(),
                0.01,
                &minus,
                &values(&surface, &minus),
                1.0,
                &[],
                &[],
            )
            .unwrap();
            for row in 0..path.len() {
                let mut expected = Array1::zeros(2);
                if row == node {
                    expected = base.diagonal[row].column(axis).to_owned();
                }
                if row + 1 == node {
                    expected = base.upper[row].column(axis).to_owned();
                }
                if row == node + 1 {
                    expected = base.lower[row].column(axis).to_owned();
                }
                let measured = (&a.residual[row] - &b.residual[row]) / (2.0 * step);
                assert!(norm(&(&measured - &expected)) < 2e-6);
            }
        }
    }
}

#[test]
fn graded_curvature_is_invariant_to_the_weight_scale() {
    let omega = Array2::<f64>::eye(2);
    let (hm, hp, curve) = (0.2, 0.5, 0.4);
    let path: Vec<Array1<f64>> = [-hm, 0.0, hp]
        .into_iter()
        .map(|t| array![2.0 + t, 1.0 + curve * t * t])
        .collect();
    let centre = path[1].clone();
    let gradient = array![0.3, 8.0 * curve];
    let values = |path: &[Array1<f64>]| {
        path.iter()
            .map(|point| PotentialEvaluation {
                energy: 2.0 + gradient.dot(&(point - &centre)),
                gradient: gradient.clone(),
            })
            .collect::<Vec<_>>()
    };
    let hessian = vec![Array2::zeros((2, 2)); 3];
    let weights = [hm, hp];
    let state = evaluate_zero_energy_geodesic(
        omega.view(),
        0.1,
        &path,
        &values(&path),
        1.0,
        &hessian,
        &weights,
    )
    .unwrap();
    assert!(state.residual[1][1].abs() < 1e-12);
    let equal =
        evaluate_zero_energy_geodesic(omega.view(), 0.1, &path, &values(&path), 1.0, &[], &[])
            .unwrap();
    assert!(equal.residual[1][1].abs() > 1e-3);
    let scaled = evaluate_zero_energy_geodesic(
        omega.view(),
        0.1,
        &path,
        &values(&path),
        1.0,
        &hessian,
        &[7.0 * hm, 7.0 * hp],
    )
    .unwrap();
    for row in 0..path.len() {
        assert!(norm(&(&scaled.residual[row] - &state.residual[row])) < 1e-12);
        assert!(matrix_norm(&(&scaled.lower[row] - &state.lower[row])) < 1e-11);
        assert!(matrix_norm(&(&scaled.diagonal[row] - &state.diagonal[row])) < 1e-11);
        assert!(matrix_norm(&(&scaled.upper[row] - &state.upper[row])) < 1e-11);
    }
    let step = 1e-6;
    for node in 0..path.len() {
        for axis in 0..2 {
            let mut plus = path.clone();
            let mut minus = path.clone();
            plus[node][axis] += step;
            minus[node][axis] -= step;
            let a = evaluate_zero_energy_geodesic(
                omega.view(),
                0.1,
                &plus,
                &values(&plus),
                1.0,
                &[],
                &weights,
            )
            .unwrap();
            let b = evaluate_zero_energy_geodesic(
                omega.view(),
                0.1,
                &minus,
                &values(&minus),
                1.0,
                &[],
                &weights,
            )
            .unwrap();
            for row in 0..path.len() {
                let mut expected = Array1::zeros(2);
                if row == node {
                    expected = state.diagonal[row].column(axis).to_owned();
                }
                if row + 1 == node {
                    expected = state.upper[row].column(axis).to_owned();
                }
                if row == node + 1 {
                    expected = state.lower[row].column(axis).to_owned();
                }
                let measured = (&a.residual[row] - &b.residual[row]) / (2.0 * step);
                assert!(norm(&(&measured - &expected)) < 3e-6);
            }
        }
    }
}

#[test]
fn jacobi_lengths_of_the_cubic_and_quartic_approach_the_integrals() {
    let cubic: Vec<f64> = [17, 65, 257]
        .into_iter()
        .map(|n| (polyline_action(n, |q| 0.5 * q * q * (1.0 - q), 0.0, 1.0) - 4.0 / 15.0).abs())
        .collect();
    // sqrt(V) has an infinite slope at each turning point, so a mesh that is
    // four times finer need not cut the error by four. The error still falls,
    // and 256 links are more than twenty times closer than 16.
    println!("cubic Jacobi errors {cubic:?}");
    assert!(cubic[2] < cubic[1] && cubic[1] < cubic[0], "{cubic:?}");
    assert!(cubic[2] < cubic[0] / 20.0, "{cubic:?}");
    let exact = 2.0 * 2.0_f64.sqrt() / 3.0;
    let quartic: Vec<f64> = [17, 65, 257]
        .into_iter()
        .map(|n| (polyline_action(n, |q| 0.25 * (q * q - 1.0).powi(2), -1.0, 1.0) - exact).abs())
        .collect();
    println!("quartic Jacobi errors {quartic:?}");
    assert!(
        quartic[2] < quartic[1] && quartic[1] < quartic[0],
        "{quartic:?}"
    );
    assert!(quartic[2] < quartic[0] / 20.0, "{quartic:?}");
    let left = 0.25_f64;
    let closed = 2.0 * (1.0 - left).sqrt().atanh();
    let times: Vec<f64> = [17, 65, 257]
        .into_iter()
        .map(|n| (polyline_time(n, |q| 0.5 * q * q * (1.0 - q), left, 1.0) - closed).abs())
        .collect();
    println!("cubic arc time errors {times:?} closed {closed}");
    assert!(times[2] < times[1] && times[1] < times[0], "{times:?}");
    assert!(times[2] < times[0] / 20.0, "{times:?}");
}

#[test]
fn harmonic_tail_duration_is_the_inverse_hyperbolic_cosine() {
    let tail = HarmonicTurningTail::new(array![[1.0]].view()).unwrap();
    let amplitude = 0.2;
    let time = 1.5_f64;
    let energy = 0.5 * amplitude * amplitude / time.cosh().powi(2);
    let half = tail
        .half_duration_for_log_energy(array![amplitude].view(), energy.ln(), 1.0)
        .unwrap();
    let expected = (amplitude / (2.0 * energy).sqrt()).acosh();
    assert!((half - expected).abs() < 1e-9, "{half} {expected}");
}

#[test]
fn a_permutation_and_a_rotation_leave_the_residual() {
    let omega = array![[1.0, 0.0], [0.0, 2.0]];
    let path = vec![array![0.3, 0.1], array![0.5, 0.2], array![0.8, 0.05]];
    let native = harmonic_values(&omega, &path);
    let base =
        evaluate_zero_energy_geodesic(omega.view(), 0.3, &path, &native, 1.0, &[], &[]).unwrap();
    let swapped_omega = array![[2.0, 0.0], [0.0, 1.0]];
    let swapped_path: Vec<_> = path
        .iter()
        .map(|point| array![point[1], point[0]])
        .collect();
    let swapped = evaluate_zero_energy_geodesic(
        swapped_omega.view(),
        0.3,
        &swapped_path,
        &harmonic_values(&swapped_omega, &swapped_path),
        1.0,
        &[],
        &[],
    )
    .unwrap();
    for row in 0..path.len() {
        assert!((swapped.residual[row][0] - base.residual[row][1]).abs() < 1e-12);
        assert!((swapped.residual[row][1] - base.residual[row][0]).abs() < 1e-12);
    }
    let turn = rotation(0.4);
    let turned_omega = turn.dot(&omega).dot(&turn.t());
    let turned_path: Vec<_> = path.iter().map(|point| turn.dot(point)).collect();
    let turned = evaluate_zero_energy_geodesic(
        turned_omega.view(),
        0.3,
        &turned_path,
        &harmonic_values(&turned_omega, &turned_path),
        1.0,
        &[],
        &[],
    )
    .unwrap();
    for row in 0..path.len() {
        let back = turn.t().dot(&turned.residual[row]);
        assert!(norm(&(&back - &base.residual[row])) < 1e-12);
    }
}

#[test]
fn translating_the_sphere_translates_the_projected_point() {
    let shift = array![3.0, -2.0];
    let project = |center: Array1<f64>| {
        let point = &center + &array![1.0, 0.2];
        let value = sphere_value(point.view(), center.view());
        project_sphere_energy(center.view(), point.view(), &value, 0.3, 1e-12, |trial| {
            Ok(sphere_value(trial, center.view()))
        })
        .unwrap()
    };
    let origin = project(array![0.0, 0.0]);
    let moved = project(shift.clone());
    assert!(origin.converged && moved.converged);
    assert!(norm(&(&moved.point - &origin.point - &shift)) < 1e-12);
}

#[test]
fn the_start_is_unchanged_by_a_translation_of_the_chart() {
    let period = 10.0 * std::f64::consts::PI;
    let plain = thermal_instanton_start(
        &cubic_minimum(0.0),
        &cubic_saddle(0.0),
        period,
        1.0,
        &ShiftedCubic { origin: 0.0 },
        &ThermalStartOptions::default(),
    )
    .unwrap();
    let origin = 4.0;
    let shifted = thermal_instanton_start(
        &cubic_minimum(origin),
        &cubic_saddle(origin),
        period,
        1.0,
        &ShiftedCubic { origin },
        &ThermalStartOptions::default(),
    )
    .unwrap();
    assert_eq!(plain.nodes.len(), shifted.nodes.len());
    for (left, right) in plain.nodes.iter().zip(&shifted.nodes) {
        assert!((left[0] - (right[0] - origin)).abs() < 1e-8);
    }
}

#[test]
fn geodesics_refuse_a_bad_shell_and_a_short_period() {
    let repeated = vec![array![0.2], array![0.2], array![0.4]];
    assert!(regrid_geodesic_path(&repeated, &[]).is_err());
    let path = vec![array![0.2], array![0.5], array![0.8]];
    let mut native = vec![
        PotentialEvaluation {
            energy: 0.0,
            gradient: array![0.2],
        },
        PotentialEvaluation {
            energy: 0.1,
            gradient: array![0.4],
        },
        PotentialEvaluation {
            energy: 0.2,
            gradient: array![-0.1],
        },
    ];
    let omega = array![[1.0]];
    assert!(
        evaluate_zero_energy_geodesic(omega.view(), 0.2, &path, &native, 1.0, &[], &[]).is_err()
    );
    native[0].energy = 0.2;
    native[1].energy = 0.05;
    native[2].energy = 0.1;
    assert!(jacobi_arc_to_turning_contour(&path, &native, 0.2).is_err());
    let period = 2.0 * std::f64::consts::PI;
    let refused = thermal_instanton_start(
        &cubic_minimum(0.0),
        &cubic_saddle(0.0),
        period,
        1.0,
        &ShiftedCubic { origin: 0.0 },
        &ThermalStartOptions::default(),
    );
    assert!(refused.is_err());
    let same = thermal_instanton_start(
        &cubic_minimum(0.0),
        &cubic_minimum(0.0),
        10.0 * period,
        1.0,
        &ShiftedCubic { origin: 0.0 },
        &ThermalStartOptions::default(),
    );
    assert!(same.is_err());
}

struct ShiftedCubic {
    origin: f64,
}

impl PointSurface for ShiftedCubic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let x = q[0] - self.origin;
        Ok((0.5 * x * x * (1.0 - x), array![x * (1.0 - 1.5 * x)]))
    }
}

impl PathSurface for ShiftedCubic {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.column(0)
            .iter()
            .map(|value| array![[1.0 - 3.0 * (value - self.origin)]])
            .collect())
    }
}

fn cubic_minimum(origin: f64) -> StationaryPoint {
    StationaryPoint {
        position: array![origin],
        energy: 0.0,
        hessian: array![[1.0]],
    }
}

fn cubic_saddle(origin: f64) -> StationaryPoint {
    StationaryPoint {
        position: array![origin + 2.0 / 3.0],
        energy: 2.0 / 27.0,
        hessian: array![[-1.0]],
    }
}

fn harmonic_values(omega: &Array2<f64>, path: &[Array1<f64>]) -> Vec<PotentialEvaluation> {
    let curvature = omega.dot(omega);
    path.iter()
        .map(|point| PotentialEvaluation {
            energy: 0.5 * point.dot(&curvature.dot(point)),
            gradient: curvature.dot(point),
        })
        .collect()
}

fn sphere_value(point: ArrayView1<f64>, center: ArrayView1<f64>) -> PotentialEvaluation {
    let relative = &point.to_owned() - &center.to_owned();
    PotentialEvaluation {
        energy: relative[0],
        gradient: array![1.0, 0.0],
    }
}

fn values(surface: &RotatedCubic, path: &[Array1<f64>]) -> Vec<PotentialEvaluation> {
    path.iter()
        .map(|point| surface.value(point.view()))
        .collect()
}

fn jacobi(path: &[Array1<f64>], native: &[PotentialEvaluation]) -> LinearPotentialAction {
    let positions = stack(path);
    let energies = Array1::from_iter(native.iter().map(|value| value.energy));
    let mut gradients = Array2::zeros(positions.dim());
    for (row, value) in native.iter().enumerate() {
        gradients.row_mut(row).assign(&value.gradient);
    }
    rginstanton::linear_potential_action(
        positions.view(),
        energies.view(),
        gradients.view(),
        Array1::ones(path[0].len()).view(),
        0.0,
        1.0,
    )
    .unwrap()
}

fn polyline_action(n: usize, potential: impl Fn(f64) -> f64, left: f64, right: f64) -> f64 {
    integrate(n, potential, left, right).action
}

fn polyline_time(n: usize, potential: impl Fn(f64) -> f64, left: f64, right: f64) -> f64 {
    integrate(n, potential, left, right).traversal_time
}

fn integrate(
    n: usize,
    potential: impl Fn(f64) -> f64,
    left: f64,
    right: f64,
) -> LinearPotentialAction {
    let mut positions = Array2::zeros((n, 1));
    let mut energies = Array1::zeros(n);
    let mut gradients = Array2::zeros((n, 1));
    for i in 0..n {
        let q = left + (right - left) * i as f64 / (n - 1) as f64;
        positions[(i, 0)] = q;
        energies[i] = potential(q);
        let step = 1e-6;
        gradients[(i, 0)] = (potential(q + step) - potential(q - step)) / (2.0 * step);
    }
    rginstanton::linear_potential_action(
        positions.view(),
        energies.view(),
        gradients.view(),
        array![1.0].view(),
        0.0,
        1.0,
    )
    .unwrap()
}

fn stack(path: &[Array1<f64>]) -> Array2<f64> {
    let mut positions = Array2::zeros((path.len(), path[0].len()));
    for (row, point) in path.iter().enumerate() {
        positions.slice_mut(s![row, ..]).assign(point);
    }
    positions
}

fn norm(value: &Array1<f64>) -> f64 {
    value.dot(value).sqrt()
}

fn matrix_norm(value: &Array2<f64>) -> f64 {
    value.iter().map(|entry| entry * entry).sum::<f64>().sqrt()
}

#[test]
fn reflected_ring_from_the_start_uses_the_crate_closure() {
    let start = thermal_instanton_start(
        &cubic_minimum(0.0),
        &cubic_saddle(0.0),
        10.0 * std::f64::consts::PI,
        1.0,
        &ShiftedCubic { origin: 0.0 },
        &ThermalStartOptions::default().with_ring_nodes(32),
    )
    .unwrap();
    assert_eq!(start.closure, RingClosure::Reflected);
    let ring = RingAction::new(
        array![[0.0]].view(),
        ReferenceDiscretization::default(),
        start.period,
        start.nodes.len(),
        start.closure,
    );
    assert!(ring.is_ok());
}
