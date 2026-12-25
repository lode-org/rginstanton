//! Geodesic mesh, sphere, zero-energy search, thermal period and seed.
use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::geodesic::{
    GeodesicProposal, ThermalGeodesicSeed, ZeroEnergyOptions, evaluate_zero_energy_geodesic,
    geodesic_mesh_constraints, match_thermal_jacobi_period, optimize_zero_energy_geodesic,
    project_sphere_energy, regrid_geodesic_path, retract_geodesic_mesh,
};
use rginstanton::{PathSurface, PointSurface, PotentialEvaluation, SaddleError};
use rgmin::vecops::nrm2;

use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("geodesics.txt"))
}

fn flat(path: &[Array1<f64>]) -> Vec<f64> {
    path.iter().flat_map(|row| row.iter().copied()).collect()
}

fn rotation(angle: f64) -> Array2<f64> {
    array![[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]]
}

fn cubic_value(rotation: &Array2<f64>, point: ArrayView1<f64>) -> PotentialEvaluation {
    let x = rotation.t().dot(&point);
    let mut gradient = Array1::zeros(2);
    gradient[0] = x[0] - 1.5 * x[0] * x[0];
    gradient[1] = 4.0 * x[1] + 0.3 * x[1] * x[1];
    PotentialEvaluation {
        energy: 0.5 * x[0] * x[0] * (1.0 - x[0]) + 2.0 * x[1] * x[1] + 0.1 * x[1].powi(3),
        gradient: rotation.dot(&gradient),
    }
}

fn cubic_hessian(rotation: &Array2<f64>, point: ArrayView1<f64>) -> Array2<f64> {
    let x = rotation.t().dot(&point);
    let mut hessian = Array2::zeros((2, 2));
    hessian[(0, 0)] = 1.0 - 3.0 * x[0];
    hessian[(1, 1)] = 4.0 + 0.6 * x[1];
    rotation.dot(&hessian).dot(&rotation.t())
}

struct RotatedCubic(Array2<f64>);

impl PointSurface for RotatedCubic {
    fn eval(&self, point: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let value = cubic_value(&self.0, point);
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
            .map(|point| cubic_hessian(&self.0, point))
            .collect())
    }
}

struct PlanarCubic;

impl PointSurface for PlanarCubic {
    fn eval(&self, node: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((
            0.5 * node[0] * node[0] * (1.0 - node[0]) + node[1] * node[1],
            array![node[0] - 1.5 * node[0] * node[0], 2.0 * node[1]],
        ))
    }
}

impl PathSurface for PlanarCubic {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(points
            .rows()
            .into_iter()
            .map(|node| array![[1.0 - 3.0 * node[0], 0.0], [0.0, 2.0]])
            .collect())
    }
}

#[test]
fn mesh_retraction_matches() {
    let values = values();
    let mut unit = Unit::new("geodesic mesh", &values, 1e-12);
    let mut seed = Vec::new();
    for j in 0..7 {
        let x = j as f64 / 6.0;
        seed.push(array![
            x,
            0.25 * (PI * x).sin(),
            0.06 * (2.0 * PI * x).sin()
        ]);
    }
    let weights = [1.0, 0.8, 1.2, 0.9, 1.1, 1.0];
    let projected = retract_geodesic_mesh(&seed, &weights, 1e-13, None).unwrap();
    unit.check("mesh.projected", &flat(&projected));
    let constraint = geodesic_mesh_constraints(&projected, &weights).unwrap();
    // Both constraints are rounding error. The comparison is absolute.
    unit.within("mesh.constraint", &constraint, 1.0);
    let scaled: Vec<f64> = weights.iter().map(|weight| weight * 1e120).collect();
    let scaled = retract_geodesic_mesh(&seed, &scaled, 1e-13, None).unwrap();
    unit.check("mesh.weight_scaled", &flat(&scaled));
    let target = &geodesic_mesh_constraints(&seed, &weights).unwrap() * 0.4;
    let mut halfway = Vec::new();
    for (point, projected) in seed.iter().zip(&projected) {
        halfway.push(projected * 0.6 + point * 0.4);
    }
    let continued = retract_geodesic_mesh(&halfway, &weights, 1e-13, Some(target.view())).unwrap();
    unit.check("mesh.continued", &flat(&continued));
    unit.check("mesh.target", &target);
}

#[test]
fn regrid_matches() {
    let values = values();
    let mut unit = Unit::new("geodesic regrid", &values, 1e-12);
    let chart = [
        array![0.0, 0.0],
        array![0.2, 0.1],
        array![1.0, -0.2],
        array![1.4, 0.3],
    ];
    unit.check(
        "regrid.uniform",
        &flat(&regrid_geodesic_path(&chart, &[]).unwrap()),
    );
    unit.check(
        "regrid.graded",
        &flat(&regrid_geodesic_path(&chart, &[1.0, 3.0, 1.0]).unwrap()),
    );
}

#[test]
fn sphere_projection_matches() {
    let values = values();
    let mut unit = Unit::new("sphere energy", &values, 1e-12);
    let center = array![0.3, -0.2, 0.1];
    let mut axis = array![1.0, 2.0, 3.0];
    axis /= nrm2(axis.view());
    let column = axis.clone().insert_axis(ndarray::Axis(1));
    let row = axis.insert_axis(ndarray::Axis(0));
    let householder = &Array2::<f64>::eye(3) - &(column.dot(&row) * 2.0);
    let initial = array![0.25_f64.cos(), 0.25_f64.sin(), 0.0];
    let point = &center + &householder.dot(&initial);
    let value_at = |q: ArrayView1<f64>| {
        let x = householder.dot(&(&q.to_owned() - &center));
        let mut gradient = Array1::zeros(3);
        gradient[0] = 0.2 * x[0];
        gradient[1] = 1.0;
        PotentialEvaluation {
            energy: x[1] + 0.1 * x[0] * x[0] - 0.05,
            gradient: householder.dot(&gradient),
        }
    };
    let value = value_at(point.view());
    let projected =
        project_sphere_energy(center.view(), point.view(), &value, 0.0, 1e-12, |trial| {
            Ok(value_at(trial))
        })
        .unwrap();
    unit.check("sphere.point", &projected.point);
    // The recorded energy is the contour defect, which both sides drive under 1e-12.
    unit.within("sphere.energy", &[projected.value.energy], 1.0);
    unit.check("sphere.gradient", &projected.value.gradient);
    unit.number("sphere.evaluations", projected.evaluations as f64);
    unit.number(
        "sphere.converged",
        if projected.converged { 1.0 } else { 0.0 },
    );
}

#[test]
fn zero_energy_residual_and_step_match() {
    let values = values();
    let mut unit = Unit::new("zero-energy geodesic", &values, 1e-12);
    let angle = 0.37;
    let rotation = rotation(angle);
    let mut diagonal = Array2::zeros((2, 2));
    diagonal[(0, 0)] = 1.0;
    diagonal[(1, 1)] = 2.0;
    let omega = rotation.dot(&diagonal).dot(&rotation.t());
    let mut path = Vec::new();
    for j in 0..5 {
        let x = array![
            0.01 + j as f64 / 4.0,
            0.001 + 0.01 * (PI * j as f64 / 4.0).sin()
        ];
        path.push(rotation.dot(&x));
    }
    let native: Vec<_> = path
        .iter()
        .map(|point| cubic_value(&rotation, point.view()))
        .collect();
    let hessians: Vec<_> = path
        .iter()
        .map(|point| cubic_hessian(&rotation, point.view()))
        .collect();
    let evaluated =
        evaluate_zero_energy_geodesic(omega.view(), 0.01, &path, &native, 1.0, &hessians, &[])
            .unwrap();
    unit.check("evaluate.path", &flat(&path));
    unit.check("evaluate.omega", omega.iter());
    for row in 0..path.len() {
        unit.check(
            &format!("evaluate.residual.{row}"),
            &evaluated.residual[row],
        );
        unit.check(
            &format!("evaluate.lower.{row}"),
            evaluated.lower[row].iter(),
        );
        unit.check(
            &format!("evaluate.diagonal.{row}"),
            evaluated.diagonal[row].iter(),
        );
        unit.check(
            &format!("evaluate.upper.{row}"),
            evaluated.upper[row].iter(),
        );
    }
    unit.number("evaluate.force", evaluated.force_residual);
    unit.number("evaluate.momentum", evaluated.momentum_residual);
    unit.number("evaluate.radius", evaluated.radius_residual);
    unit.number("evaluate.mesh", evaluated.mesh_residual);
    unit.number("evaluate.turning_energy", evaluated.turning_energy_residual);
    unit.number(
        "evaluate.tail_out",
        if evaluated.tail_points_outward {
            1.0
        } else {
            0.0
        },
    );
    unit.number(
        "evaluate.turning_in",
        if evaluated.turning_points_inward {
            1.0
        } else {
            0.0
        },
    );
    let step = rginstanton::geodesic::solve_zero_energy_geodesic_step(&evaluated).unwrap();
    unit.check("evaluate.step", &flat(&step));

    let hm = 0.2;
    let hp = 0.5;
    let curve = 0.4;
    let graded_path = [-hm, 0.0, hp].map(|t| array![2.0 + t, 1.0 + curve * t * t]);
    let gradient = array![0.3, 8.0 * curve];
    let graded_values: Vec<_> = graded_path
        .iter()
        .map(|point| PotentialEvaluation {
            energy: 2.0 + gradient.dot(&(point - &graded_path[1])),
            gradient: gradient.clone(),
        })
        .collect();
    let graded = evaluate_zero_energy_geodesic(
        Array2::eye(2).view(),
        0.1,
        &graded_path,
        &graded_values,
        1.0,
        &vec![Array2::zeros((2, 2)); 3],
        &[hm, hp],
    )
    .unwrap();
    unit.check("graded.residual", &flat(&graded.residual));
    unit.number("graded.mesh", graded.mesh_residual);
    for row in 0..3 {
        unit.check(&format!("graded.lower.{row}"), graded.lower[row].iter());
        unit.check(
            &format!("graded.diagonal.{row}"),
            graded.diagonal[row].iter(),
        );
        unit.check(&format!("graded.upper.{row}"), graded.upper[row].iter());
    }
}

#[test]
fn zero_energy_search_matches() {
    let values = values();
    let mut unit = Unit::new("zero-energy search", &values, 1e-12);
    let rotation = rotation(0.37);
    let mut diagonal = Array2::zeros((2, 2));
    diagonal[(0, 0)] = 1.0;
    diagonal[(1, 1)] = 2.0;
    let omega = rotation.dot(&diagonal).dot(&rotation.t());
    let mut seed = Vec::new();
    for j in 0..9 {
        let s = j as f64 / 8.0;
        seed.push(rotation.dot(&array![0.01 + s, 0.0002 + 0.012 * (PI * s).sin()]));
    }
    let options = ZeroEnergyOptions::default()
        .with_force_tolerance(1e-8)
        .with_momentum_tolerance(1e-10)
        .with_radius_tolerance(1e-11)
        .with_mesh_tolerance(1e-11)
        .with_energy_tolerance(1e-11);
    let found = optimize_zero_energy_geodesic(
        omega.view(),
        0.01,
        &seed,
        &RotatedCubic(rotation),
        &options,
        |_| Ok(None),
        |_| {},
    )
    .unwrap();
    unit.check("optimize.path", &flat(&found.path));
    // Residuals sit at rounding. The path and the counts are the parity.
    unit.within("optimize.force", &[found.evaluation.force_residual], 1.0);
    unit.within(
        "optimize.momentum",
        &[found.evaluation.momentum_residual],
        1.0,
    );
    unit.within("optimize.radius", &[found.evaluation.radius_residual], 1.0);
    unit.within("optimize.mesh", &[found.evaluation.mesh_residual], 1.0);
    unit.within(
        "optimize.turning_energy",
        &[found.evaluation.turning_energy_residual],
        1.0,
    );
    unit.number("optimize.evaluations", found.evaluations as f64);
    unit.number("optimize.batches", found.batches as f64);
    unit.number("optimize.hessians", found.search_hessians as f64);
    unit.number("optimize.steps", found.accepted_steps as f64);
    unit.number(
        "optimize.converged",
        if found.converged { 1.0 } else { 0.0 },
    );
}

/// The recorded bisection ends at a residual of this fraction of the period.
const REFERENCE_STOP: f64 = 2e-13;

/// The energy at the end of a tail against its recorded value.
///
/// The recorded tail is off by half of `residual`. The softest mode has the
/// frequency one, so the energy falls as `exp(-2 t)` and its logarithm is off by
/// `residual`. Twice that also holds the residual of the value under test.
fn same_tail_energy(values: &Reference, key: &str, energy: f64, log_energy: f64, residual: f64) {
    let recorded = values.number(&format!("{key}.log_energy"));
    assert!(
        (log_energy - recorded).abs() <= 2.0 * residual,
        "{key}: {log_energy} against {recorded}"
    );
    let recorded = values.number(&format!("{key}.energy"));
    assert!(
        (energy - recorded).abs() <= 2.0 * residual * recorded,
        "{key}: {energy} against {recorded}"
    );
}

#[test]
fn thermal_period_and_seed_match() {
    let values = values();
    let mut unit = Unit::new("thermal geodesic", &values, 1e-12);
    let hbar = 0.06465415129579072;
    let well = array![[1.0]];
    let arc = [array![0.1], array![0.2], array![0.4]];
    let native = [
        PotentialEvaluation {
            energy: 0.005,
            gradient: array![0.15],
        },
        PotentialEvaluation {
            energy: 0.02,
            gradient: array![0.0],
        },
        PotentialEvaluation {
            energy: -0.01,
            gradient: array![-0.15],
        },
    ];
    for period in [20.0, 2000.0] {
        let matched =
            match_thermal_jacobi_period(well.view(), &arc, &native, period, hbar).unwrap();
        let key = if period == 20.0 {
            "period.20"
        } else {
            "period.2000"
        };
        unit.number(&format!("{key}.tail"), matched.tail_half_duration);
        unit.number(&format!("{key}.arc_time"), matched.one_way_arc_time);
        unit.number(&format!("{key}.period"), matched.period);
        assert!(matched.period_residual.abs() <= REFERENCE_STOP * period);
        same_tail_energy(
            &values,
            key,
            matched.energy,
            matched.log_energy,
            values.number(&format!("{key}.residual")).abs(),
        );
        unit.number(&format!("{key}.abbreviated"), matched.abbreviated_action);
        unit.number(&format!("{key}.canonical"), matched.canonical_action);
        unit.number(
            &format!("{key}.outer_energy"),
            matched.outer_contour_energy_error,
        );
        unit.number(
            &format!("{key}.matching_energy"),
            matched.matching_energy_error,
        );
        unit.check(&format!("{key}.momentum"), &matched.tail_momentum);
        unit.check(&format!("{key}.turning"), &matched.outer_turning_point);
        unit.number(
            &format!("{key}.momentum_residual"),
            matched.cut_momentum_residual,
        );
        unit.number(
            &format!("{key}.turning_shift"),
            matched.outer_turning_displacement,
        );
    }

    let mut bounce = Vec::new();
    let mut bounce_values = Vec::new();
    for j in 0..33 {
        let x = 0.01 + 0.99 * j as f64 / 32.0;
        let mut point = Array1::zeros(2);
        let mut gradient = Array1::zeros(2);
        point[0] = x;
        gradient[0] = x - 1.5 * x * x;
        bounce.push(point);
        bounce_values.push(PotentialEvaluation {
            energy: 0.5 * x * x * (1.0 - x),
            gradient,
        });
    }
    let mut bounce_well = Array2::eye(2);
    bounce_well[(1, 1)] = 4.0;
    let seed =
        ThermalGeodesicSeed::new(bounce_well.view(), &bounce, &bounce_values, 150.0, hbar).unwrap();
    same_tail_energy(
        &values,
        "seed",
        seed.matching().energy,
        seed.matching().log_energy,
        REFERENCE_STOP * 150.0,
    );
    unit.number("seed.tail", seed.matching().tail_half_duration);
    unit.number("seed.arc_time", seed.matching().one_way_arc_time);
    unit.number("seed.canonical", seed.matching().canonical_action);
    unit.check("seed.ring", &flat(&seed.ring(8).unwrap()));
    unit.check(
        "seed.at_tail",
        &seed.at(seed.matching().tail_half_duration).unwrap(),
    );
    unit.check("seed.at_half", &seed.at(75.0).unwrap());
}

#[test]
fn proposal_trust_matches() {
    let values = values();
    let mut unit = Unit::new("geodesic proposal", &values, 1e-12);
    let mut seed = Vec::new();
    for j in 0..9 {
        let t = j as f64 / 8.0;
        seed.push(array![0.01 + 0.99 * t, 0.01 * (PI * t).sin()]);
    }
    let bounded = GeodesicProposal::restrict(PlanarCubic, seed.clone(), 0.005).unwrap();
    let mut omega = Array2::zeros((2, 2));
    omega[(0, 0)] = 1.0;
    omega[(1, 1)] = 2.0_f64.sqrt();
    let options = ZeroEnergyOptions::default()
        .with_maximum_step(0.02)
        .with_force_tolerance(1e-8)
        .with_maximum_backtracks(24);
    let found = optimize_zero_energy_geodesic(
        omega.view(),
        0.01,
        &seed,
        &bounded,
        &options,
        |_| Ok(None),
        |_| {},
    )
    .unwrap();
    unit.check("trust.path", &flat(&found.path));
    unit.number("trust.force", found.evaluation.force_residual);
    unit.number("trust.steps", found.accepted_steps as f64);
    unit.number("trust.evaluations", found.evaluations as f64);
    unit.number("trust.converged", if found.converged { 1.0 } else { 0.0 });
    let mut farthest = 0.0_f64;
    for (node, center) in found.path.iter().zip(&seed) {
        farthest = farthest.max(nrm2((node - center).view()));
    }
    unit.number("trust.farthest", farthest);
}
