//! Stationary rings on surfaces with Hessians.
//!
//! Every test file that includes this module uses a part of it.
#![allow(dead_code)]

use std::slice::from_ref;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, concatenate};
use rginstanton::{
    PathConstraints, PathSurface, PointSurface, RigidMotion, RingAction, RingClosure,
    RingSearchOptions, RingState, SaddleError, StationaryPoint, optimize_ring,
};

pub const HBAR: f64 = 0.05;
pub const PERIOD: f64 = 30.0;

/// `q^2 (1 - q) / 2`, whose bounce is `sech^2(t / 2)`.
pub struct Cubic;

impl PointSurface for Cubic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let q = q[0];
        Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
    }
}

impl PathSurface for Cubic {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.column(0)
            .iter()
            .map(|q| array![[1.0 - 3.0 * q]])
            .collect())
    }
}

pub fn bounce(t: f64) -> f64 {
    (0.5 * t).cosh().powi(-2)
}

/// Times of the stored nodes, with the top of the bounce at zero.
pub fn times(ring: &RingAction) -> Vec<f64> {
    let middle = match ring.closure() {
        RingClosure::Reflected => 0.0,
        _ => 0.5 * ring.nodes() as f64,
    };
    (0..ring.nodes())
        .map(|j| ring.step() * (j as f64 + 0.5 - middle))
        .collect()
}

pub fn flat(path: &[Array1<f64>]) -> Array1<f64> {
    path.iter().flatten().copied().collect()
}

/// The planes through `path` that hold its place under the rigid motions
/// `motion` and, when it is a `whole` ring, its phase.
pub fn planes(motion: &RigidMotion, path: &[Array1<f64>], whole: bool) -> Option<PathConstraints> {
    let mut normals = motion.orbit(path).unwrap().directions;
    if whole {
        let n = path.len();
        let along: Vec<_> = (0..n)
            .map(|j| &path[(j + 1) % n] - &path[(j + n - 1) % n])
            .collect();
        let mut along = flat(&along);
        for _ in 0..2 {
            along -= &normals.dot(&normals.t().dot(&along));
        }
        along /= along.dot(&along).sqrt();
        normals = concatenate![Axis(1), normals, along.insert_axis(Axis(1))];
    }
    let target = normals.t().dot(&flat(path));
    (normals.ncols() > 0).then(|| PathConstraints::new(normals, target).unwrap())
}

pub fn relaxed(
    ring: &RingAction,
    start: &[Array1<f64>],
    planes: Option<&PathConstraints>,
    surface: &impl PathSurface,
) -> RingState {
    relaxed_within(ring, start, planes, surface, 1e-11)
}

/// The stationary ring next to `start`, up to forces of `bound`, on the nodes
/// of `ring`.
pub fn relaxed_within(
    ring: &RingAction,
    start: &[Array1<f64>],
    planes: Option<&PathConstraints>,
    surface: &impl PathSurface,
    bound: f64,
) -> RingState {
    let options = RingSearchOptions::default()
        .with_force_tolerance(bound)
        .with_maximum_nodes(0);
    let found = optimize_ring(ring, start, planes, surface, &options, |_| ()).unwrap();
    let residuals = &found.state.residuals;
    assert!(found.converged(), "{:?} {residuals:?}", found.status);
    found.state
}

pub fn hessians(points: &[Array1<f64>], surface: &impl PathSurface) -> Vec<Array2<f64>> {
    let rows: Vec<_> = points.iter().map(|q| q.view()).collect();
    let points = ndarray::stack(Axis(0), &rows).unwrap();
    surface.search_hessians(points.view()).unwrap()
}

pub fn stationary(position: Array1<f64>, surface: &impl PathSurface) -> StationaryPoint {
    stationary_within(position, surface, 1e-13)
}

/// The point `position`, where no element of the gradient reaches `bound`.
pub fn stationary_within(
    position: Array1<f64>,
    surface: &impl PathSurface,
    bound: f64,
) -> StationaryPoint {
    let (energy, gradient) = surface.eval(position.view()).unwrap();
    assert!(gradient.iter().all(|g| g.abs() < bound), "{gradient}");
    let hessian = hessians(from_ref(&position), surface).remove(0);
    StationaryPoint {
        position,
        energy,
        hessian,
    }
}
