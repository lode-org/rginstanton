//! Rates of arcs in a well with a soft bend, from forces with noise.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    ArcQuadrature, ArcRate, ArcSearch, ArcSearchOptions, ArcTailAction, LearnedPathOptions,
    LearnedSurface, ModelledSurface, PathConstraints, PathSurface, PointSurface, SaddleError,
    optimize_arc, optimize_learned_arc,
};

const PERIOD: f64 = 16.0;
const DURATION: f64 = 12.0;
const LINKS: usize = 64;

/// A cubic barrier along `x`. Across it lies a double well whose minima are
/// `2 angle` apart, and `y` counts from one of them.
struct Bend {
    stiffness: f64,
    angle: f64,
    noise: f64,
    calls: AtomicU64,
}

impl Bend {
    fn new(stiffness: f64, angle: f64, noise: f64, seed: u64) -> Self {
        Self {
            stiffness,
            angle,
            noise,
            calls: AtomicU64::new(seed << 32),
        }
    }

    fn exact(&self, q: ArrayView1<'_, f64>) -> (f64, Array1<f64>, Array2<f64>) {
        let (x, r, a) = (q[0], self.angle + q[1], self.angle);
        let (stiff, slope) = (self.stiffness * (1.0 + 0.5 * x), 0.5 * self.stiffness);
        let wide = r * r - a * a;
        let well = [
            wide * wide / (8.0 * a * a),
            wide * r / (2.0 * a * a),
            (3.0 * r * r - a * a) / (2.0 * a * a),
        ];
        let cross = slope * well[1];
        (
            0.5 * x * x * (1.0 - x) + stiff * well[0],
            array![x - 1.5 * x * x + slope * well[0], stiff * well[1]],
            array![[1.0 - 3.0 * x, cross], [cross, stiff * well[2]]],
        )
    }
}

/// Close to a normal deviate, from the call and the component.
fn deviate(call: u64, component: u64) -> f64 {
    let mut z = (call ^ (component << 24)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut sum = -6.0;
    for _ in 0..12 {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        sum += (z >> 11) as f64 / (1_u64 << 53) as f64;
    }
    sum
}

impl PointSurface for Bend {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, mut gradient, _) = self.exact(q);
        let call = self.calls.fetch_add(1, Relaxed);
        for (component, value) in gradient.iter_mut().enumerate() {
            *value += self.noise * deviate(call, component as u64);
        }
        Ok((energy, gradient))
    }
}

impl PathSurface for Bend {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.outer_iter().map(|q| self.exact(q).2).collect())
    }
}

impl LearnedSurface for Bend {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

fn action(surface: &Bend) -> ArcTailAction {
    let well = surface.exact(array![0.0, 0.0].view()).2;
    ArcTailAction::new(well.view(), PERIOD, 0.05, vec![1.0 / LINKS as f64; LINKS]).unwrap()
}

/// The bounce of the barrier, `off` beside the bottom of the bend, and the plane
/// that holds its phase.
fn start(action: &ArcTailAction, off: f64) -> (Vec<Array1<f64>>, PathConstraints) {
    let path: Vec<_> = (0..=LINKS)
        .map(|j| {
            let t = DURATION * (j as f64 / LINKS as f64 - 0.5);
            array![(0.5 * t).cosh().powi(-2), off]
        })
        .collect();
    let velocity = action
        .nodal_velocity(ArcQuadrature::Positive, &path, DURATION)
        .unwrap();
    let normal = &velocity / velocity.dot(&velocity).sqrt();
    let flat: Array1<f64> = path.iter().flatten().copied().collect();
    let at = array![flat.dot(&normal)];
    let plane = PathConstraints::new(normal.insert_axis(Axis(1)), at).unwrap();
    (path, plane)
}

fn options(tolerance: f64) -> ArcSearchOptions {
    ArcSearchOptions::fixed_duration().with_force_tolerance(tolerance)
}

fn found(surface: &Bend, off: f64, options: &ArcSearchOptions) -> ArcSearch {
    let action = action(surface);
    let (path, plane) = start(&action, off);
    let found = optimize_arc(&action, &path, DURATION, &plane, surface, options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    found
}

/// The same with a model whose bend is too stiff, and that learns nothing.
fn learned(surface: &Bend, off: f64, options: &ArcSearchOptions) -> ArcSearch {
    let action = action(surface);
    let (path, plane) = start(&action, off);
    let model = Bend::new(1.05 * surface.stiffness, surface.angle, 0.0, 0);
    let both = ModelledSurface::new(surface, &model);
    let options = LearnedPathOptions::new(*options);
    let watch = |_: &_| ();
    let found =
        optimize_learned_arc(&action, &path, DURATION, &plane, &both, &options, watch).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    found
}

fn rate(surface: &Bend, found: &ArcSearch) -> ArcRate {
    let path = &found.state.path;
    let hessians: Vec<_> = path.iter().map(|q| surface.exact(q.view()).2).collect();
    let rate = found.state.rate(&action(surface), &hessians, None, None);
    rate.unwrap()
}

/// A path that meets the tolerance can have its soft bend off the minimum.
#[test]
fn an_arc_within_the_tolerance_still_finds_the_bottom_of_its_bend() {
    let surface = Bend::new(0.2, 0.02, 0.0, 0);
    let expected = rate(&surface, &found(&surface, 0.0, &options(1e-10))).log_rate;
    let limits = options(6e-3);
    for (search, step) in [
        (found as fn(&Bend, f64, &_) -> _, 0.1),
        (found, 2e-4),
        (learned, 0.1),
    ] {
        let end = search(&surface, 0.002, &limits.with_maximum_step(step));
        let off = end.state.path.iter().map(|q| q[1].abs());
        let off = off.fold(0.0, f64::max);
        assert!(off < 2e-5, "{step}: {off} {:?}", end.state.counts);
        let shift = rate(&surface, &end).log_rate - expected;
        assert!(shift.abs() < 1e-3, "{step}: {shift}");
    }
}

/// The error of a rate holds three deviations of what the noise of the forces
/// does to it.
#[test]
fn noisy_forces_move_the_rate_of_an_arc_by_no_more_than_its_error() {
    const SEEDS: u64 = 16;
    for search in [found as fn(&Bend, f64, &_) -> _, learned] {
        let mut missed = Vec::new();
        for (stiffness, angle) in [(0.05, 0.01), (0.2, 0.01), (0.5, 0.02), (0.5, 0.4)] {
            let still = Bend::new(stiffness, angle, 0.0, 0);
            let expected = rate(&still, &found(&still, 0.0, &options(1e-10)));
            let (mut shift, mut error) = (0.0, 0.0);
            for seed in 1..=SEEDS {
                let noise = 1e-4;
                let surface = Bend::new(stiffness, angle, noise, seed);
                let off = 0.003 * (seed as f64).sin();
                let noisy = rate(&surface, &search(&surface, off, &options(20.0 * noise)));
                let own = noisy.log_rate - expected.log_rate;
                if own.abs() > noisy.log_rate_error {
                    missed.push((stiffness, angle, seed, own, noisy.log_rate_error));
                }
                shift += own / SEEDS as f64;
                error += noisy.log_rate_error / SEEDS as f64;
            }
            assert!(
                shift.abs() < error / 3.0,
                "{stiffness} {angle}: {shift} {error}"
            );
            // A stiff bend has the error of the links alone.
            if angle > 0.1 {
                assert!(error < 1.1 * expected.log_rate_error, "{error}");
            }
        }
        assert!(missed.len() as u64 <= 4 * SEEDS / 20, "{missed:?}");
    }
}

/// Exact forces cost no more and give the error of the links.
#[test]
fn a_tight_tolerance_needs_no_further_step() {
    let surface = Bend::new(0.2, 0.02, 0.0, 0);
    let [loose, tight] = [1e-7, 1e-10].map(|t| found(&surface, 0.0, &options(t)));
    let [a, b] = [&loose, &tight].map(|found| rate(&surface, found));
    assert!((a.log_rate - b.log_rate).abs() < 1e-6);
    assert!((a.log_rate_error / b.log_rate_error - 1.0).abs() < 1e-3);
    assert!(loose.state.counts.evaluations <= tight.state.counts.evaluations);
}
