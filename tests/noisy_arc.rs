//! Rates of arcs and rings in a well with a soft bend, from forces with noise.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    ArcQuadrature, ArcRate, ArcSearch, ArcSearchOptions, ArcTailAction, LearnedPathOptions,
    LearnedSurface, MassMetric, MetastableWell, ModelledSurface, PathConstraints, PathSurface,
    PointSurface, PotentialEvaluation, ReferenceDiscretization, RigidMotion, RingAction,
    RingClosure, RingRate, RingSearch, RingSearchOptions, SaddleError, StationaryPoint,
    optimize_arc, optimize_learned_arc, optimize_ring,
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

/// The ring that a search finds from `off` beside the bottom of the bend.
fn ring(surface: &Bend, off: f64, tolerance: f64) -> RingSearch {
    let free = Array2::zeros((2, 2));
    let kind = ReferenceDiscretization::default();
    let action = RingAction::new(free.view(), kind, PERIOD, 44, RingClosure::Reflected).unwrap();
    let path: Vec<_> = (0..44)
        .map(|j| {
            array![
                (0.5 * action.step() * (j as f64 + 0.5)).cosh().powi(-2),
                off
            ]
        })
        .collect();
    let options = RingSearchOptions::default().with_force_tolerance(tolerance);
    let found = optimize_ring(&action, &path, None, surface, &options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    found
}

/// The rate through a ring, without and with the Hessians beside it.
fn ring_rates(surface: &Bend, found: &RingSearch) -> [RingRate; 2] {
    let position = array![0.0, 0.0];
    let hessian = surface.exact(position.view()).2;
    let minimum = StationaryPoint {
        position,
        energy: 0.0,
        hessian,
    };
    let well = MetastableWell::new(minimum, RigidMotion::Held, 0.05).unwrap();
    let (ring, path, native) = (&found.ring, &found.state.path, &found.state.native);
    let hessians: Vec<_> = path.iter().map(|q| surface.exact(q.view()).2).collect();
    let plain = well.ring_rate(ring, path, native, &hessians).unwrap();
    let beside = |q: ArrayView2<'_, f64>| surface.search_hessians(q);
    let wide = well.ring_rate_with_beside(ring, path, native, &hessians, beside);
    [plain, wide.unwrap()]
}

/// The Hessians beside a ring tell what the noise does to a soft bend, and
/// change the error of the rate alone.
#[test]
fn the_error_of_a_ring_rate_holds_a_soft_bend_that_is_held_in_place() {
    const SEEDS: u64 = 16;
    let noise = 1e-4;
    let (mut before, mut after, mut marked) = (0, 0, 0);
    for (case, (stiffness, angle)) in [(0.05, 0.01), (0.2, 0.01), (0.5, 0.02)].iter().enumerate() {
        let still = Bend::new(*stiffness, *angle, 0.0, 0);
        let [expected, _] = ring_rates(&still, &ring(&still, 0.0, 1e-9));
        for seed in 1..=SEEDS {
            let surface = Bend::new(*stiffness, *angle, noise, seed + SEEDS * case as u64);
            let found = ring(&surface, 0.003 * (seed as f64).sin(), 20.0 * noise);
            let [plain, wide] = ring_rates(&surface, &found);
            let off = (plain.log_rate - expected.log_rate).abs();
            let missed = off > plain.log_rate_error;
            before += usize::from(missed);
            marked += usize::from(missed && plain.error_is_lower_limit);
            after += usize::from(off > wide.log_rate_error);
            assert!(wide.log_rate_error >= plain.log_rate_error);
            assert!(!wide.error_is_lower_limit);
            let mut same = wide;
            same.log_rate_error = plain.log_rate_error;
            same.error_is_lower_limit = plain.error_is_lower_limit;
            assert_eq!(same, plain);
        }
    }
    assert!(before > 24, "{before}");
    assert!(after <= 2, "{after}");
    assert!(marked + 1 >= before, "{marked} of {before}");
}

/// A vibration that stays as it is, and a ring without noise, need no mark.
#[test]
fn the_error_of_a_ring_rate_is_no_lower_limit_without_need() {
    for (angle, noise, seeds) in [(50.0, 1e-4, 8), (50.0, 3e-4, 8), (0.05, 0.0, 1)] {
        for stiffness in [0.05, 0.2, 2.0] {
            for seed in 1..=seeds {
                let surface = Bend::new(stiffness, angle, noise, seed);
                let found = ring(&surface, 0.0, f64::max(20.0 * noise, 1e-9));
                let [plain, _] = ring_rates(&surface, &found);
                assert!(!plain.error_is_lower_limit, "{stiffness} {angle} {plain:?}");
            }
        }
    }
}

/// Two free atoms whose distance vector feels the surface of a held system, and
/// a spring across the plane, have its mark and its error, wherever they are.
#[test]
fn free_atoms_have_the_error_and_the_mark_of_a_held_system() {
    let apart = |r: ArrayView1<'_, f64>, centre: f64| {
        let r = [r[0], r[1], 0.0].map(|r| r / 2.0_f64.sqrt());
        Array1::from_shape_fn(6, |i| centre + if i < 3 { -r[i] } else { r[i - 3] })
    };
    let stiff = |own: Array2<f64>| {
        Array2::from_shape_fn((6, 6), |(i, j)| {
            let sign = if (i < 3) == (j < 3) { 0.5 } else { -0.5 };
            sign * match (i % 3, j % 3) {
                (2, 2) => 1.0,
                (2, _) | (_, 2) => 0.0,
                (i, j) => own[[i, j]],
            }
        })
    };
    let metric = MassMetric::atoms(array![1.0, 1.0].view(), 6).unwrap();
    for (angle, marked) in [(0.01, true), (50.0, false)] {
        for seed in 1..=6 {
            let surface = Bend::new(0.2, angle, 1e-4, seed);
            let found = ring(&surface, 0.0, 2e-3);
            let [held, wide] = ring_rates(&surface, &found);
            let still = array![0.0, 0.0];
            let minimum = StationaryPoint {
                position: apart(still.view(), 0.0),
                energy: 0.0,
                hessian: stiff(surface.exact(still.view()).2),
            };
            let motion = RigidMotion::Translation(metric.clone());
            let well = MetastableWell::new(minimum, motion, 0.05).unwrap();
            let free = Array2::zeros((6, 6));
            let kind = ReferenceDiscretization::default();
            let action =
                RingAction::new(free.view(), kind, PERIOD, 44, RingClosure::Reflected).unwrap();
            let state = &found.state;
            let path: Vec<_> = state.path.iter().map(|q| apart(q.view(), 0.7)).collect();
            let native: Vec<_> = state
                .native
                .iter()
                .map(|at| PotentialEvaluation {
                    energy: at.energy,
                    gradient: apart(at.gradient.view(), 0.0),
                })
                .collect();
            let hessians = state.path.iter().map(|q| stiff(surface.exact(q.view()).2));
            let hessians: Vec<_> = hessians.collect();
            let rate = well.ring_rate(&action, &path, &native, &hessians).unwrap();
            assert_eq!(held.error_is_lower_limit, marked, "{seed}");
            assert_eq!(rate.error_is_lower_limit, marked, "{seed}");
            let beside = |q: ArrayView2<'_, f64>| {
                let r = |q: ArrayView1<'_, f64>| array![q[3] - q[0], q[4] - q[1]] / 2.0_f64.sqrt();
                Ok(q.outer_iter()
                    .map(|q| stiff(surface.exact(r(q).view()).2))
                    .collect())
            };
            let own = well.ring_rate_with_beside(&action, &path, &native, &hessians, beside);
            // The same noise is smaller in each of six coordinates than in two.
            let ratio = own.unwrap().log_rate_error / wide.log_rate_error;
            assert!((0.5..1.1).contains(&ratio), "{seed} {ratio}");
        }
    }
}

/// A set of Hessians that does not fit the ring is an error and no panic.
#[test]
fn hessians_beside_a_ring_have_to_fit_it() {
    let surface = Bend::new(0.2, 0.01, 1e-4, 1);
    let found = ring(&surface, 0.0, 2e-3);
    let position = array![0.0, 0.0];
    let hessian = surface.exact(position.view()).2;
    let minimum = StationaryPoint {
        position,
        energy: 0.0,
        hessian,
    };
    let well = MetastableWell::new(minimum, RigidMotion::Held, 0.05).unwrap();
    let state = &found.state;
    let hessians: Vec<_> = state
        .path
        .iter()
        .map(|q| surface.exact(q.view()).2)
        .collect();
    for wrong in [vec![], vec![Array2::zeros((3, 3)); 44]] {
        let beside = |_: ArrayView2<'_, f64>| Ok(wrong);
        let rate =
            well.ring_rate_with_beside(&found.ring, &state.path, &state.native, &hessians, beside);
        assert!(matches!(rate, Err(SaddleError::Shape(_))), "{rate:?}");
    }
}
