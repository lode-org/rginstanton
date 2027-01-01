//! Rates through ring polymers and over barriers against closed forms.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, s};
use rginstanton::{
    ArcQuadrature, ArcRate, ArcSearchOptions, ArcState, ArcTailAction, LearnedPathOptions,
    LearnedSurface, MassMetric, MetastableWell, ModelledSurface, PathConstraints, PathSearchStatus,
    PathSurface, PointSurface, PotentialEvaluation, ReferenceDiscretization, RigidMotion,
    RingAction, RingClosure, RingRate, RingSearch, RingSearchOptions, RingState, SaddleError,
    StationaryPoint, WeightedSurface, optimize_arc, optimize_learned_ring, optimize_ring,
    reflect_outgoing,
};

#[path = "common/molecule.rs"]
mod molecule;
#[path = "common/rings.rs"]
mod rings;
#[path = "common/saddle.rs"]
mod saddle;
use molecule::{Molecule, moved};
use rings::{
    Cubic, HBAR, PERIOD, bounce, flat, hessians, planes, relaxed, relaxed_within, stationary, times,
};
use saddle::Saddle;

/// The rate of [`Cubic`] at low temperature, `4 exp(-S / hbar) / sqrt(pi
/// hbar)` with the action `S = 8 / 15` of the bounce.
fn cubic_rate() -> f64 {
    4.0_f64.ln() - 0.5 * (PI * HBAR).ln() - 8.0 / (15.0 * HBAR)
}

fn rate(
    well: &MetastableWell,
    ring: &RingAction,
    state: &RingState,
    surface: &impl PathSurface,
) -> RingRate {
    let points = ring.points(&state.path).unwrap();
    let hessians = hessians(&points, surface);
    well.ring_rate(ring, &state.path, &state.native, &hessians)
        .unwrap()
}

/// The rate of the cubic well on a ring of `links` links, with a harmonic
/// coordinate across the path that changes no rate.
fn cubic_ring(links: usize, kind: Option<ReferenceDiscretization>, whole: bool) -> RingRate {
    let saddle = Saddle::with_well(0.0);
    let metric = MassMetric::coordinates(saddle.masses.view(), 2).unwrap();
    let surface = WeightedSurface::new(&saddle, &metric, Array1::zeros(2).view(), 0.0).unwrap();
    let reference = match kind {
        Some(_) => saddle.well().0,
        None => Array2::zeros((2, 2)),
    };
    let (nodes, closure) = match whole {
        true => (links, RingClosure::Periodic),
        false => (links / 2, RingClosure::Reflected),
    };
    let kind = kind.unwrap_or_default();
    let ring = RingAction::new(reference.view(), kind, PERIOD, nodes, closure).unwrap();
    let soft = saddle.well().1;
    let start: Vec<_> = times(&ring).iter().map(|t| &soft * bounce(*t)).collect();
    let phase = planes(&RigidMotion::Held, &start, whole);
    let state = relaxed(&ring, &start, phase.as_ref(), &surface);
    let minimum = stationary(Array1::zeros(2), &surface);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    rate(&well, &ring, &state, &surface)
}

#[test]
fn the_rate_of_the_cubic_well_has_an_error_of_the_square_of_the_step() {
    for kind in [
        None,
        Some(ReferenceDiscretization::SymmetricResidual),
        Some(ReferenceDiscretization::FrequencyFittedKinetic),
    ] {
        let found = [150, 300, 600].map(|links| cubic_ring(links, kind, false));
        for rate in &found {
            assert_eq!((rate.inertia.negative, rate.inertia.zero), (1, 0));
            assert_eq!(rate.rigid_residual, 0.0);
        }
        let residuals = found.each_ref().map(|rate| rate.phase_residual);
        assert!((residuals[1] / residuals[2] - 4.0).abs() < 0.01);
        let errors = found
            .each_ref()
            .map(|rate| rate.mesh_log_rate - cubic_rate());
        assert!((errors[1] / errors[2] - 4.0).abs() < 0.1, "{errors:?}");
        // Without the leading term the fourth power of the step is left.
        let limits = [
            (4.0 * errors[1] - errors[0]) / 3.0,
            (4.0 * errors[2] - errors[1]) / 3.0,
        ];
        assert!((limits[0] / limits[1] - 16.0).abs() < 0.5, "{limits:?}");
        assert!(limits[1].abs() < 5e-5, "{limits:?}");
        // Without the error of the mesh little of either is left.
        for (rate, bound) in found.iter().zip([4e-5, 2e-6, 1e-6]) {
            let error = (rate.log_rate - cubic_rate()).abs();
            assert!(error < bound && error < rate.log_rate_error, "{error:e}");
            assert!(rate.log_rate_error < 0.01);
        }
    }
}

/// [`Cubic`] with this many units of time in one of its own.
struct Timed(f64);

impl PointSurface for Timed {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = Cubic.eval(q)?;
        Ok((energy / self.0.powi(2), gradient / self.0.powi(2)))
    }
}

impl PathSurface for Timed {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessians = Cubic.search_hessians(q)?;
        Ok(hessians.into_iter().map(|h| h / self.0.powi(2)).collect())
    }
}

/// A vibration takes about 1e-14 seconds.
#[test]
fn the_rate_of_a_ring_does_not_depend_on_the_unit_of_time() {
    let log_rate = |unit: f64| {
        let surface = Timed(unit);
        let ring = RingAction::new(
            array![[0.0]].view(),
            ReferenceDiscretization::default(),
            PERIOD * unit,
            75,
            RingClosure::Reflected,
        )
        .unwrap();
        let start: Vec<_> = times(&ring)
            .iter()
            .map(|t| array![bounce(t / unit)])
            .collect();
        let state = relaxed_within(&ring, &start, None, &surface, 1e-11 / unit.powi(2));
        let minimum = stationary(array![0.0], &surface);
        let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR / unit).unwrap();
        rate(&well, &ring, &state, &surface).log_rate + unit.ln()
    };
    let expected = log_rate(1.0);
    assert!((expected - cubic_rate()).abs() < 1e-3);
    for unit in [1e-16, 1e-14, 1e-9, 1e9, 1e14] {
        let found = log_rate(unit);
        assert!((found - expected).abs() < 1e-9, "{unit:e}: {found}");
    }
}

/// Free-duration arc search and rate stay invariant under rescaling time.
#[test]
fn the_rate_of_a_free_arc_does_not_depend_on_the_unit_of_time() {
    let run = |unit: f64| {
        let surface = Timed(unit);
        let minimum = stationary(array![0.0], &surface);
        let shares = vec![1.0 / 64.0; 64];
        let action =
            ArcTailAction::new(minimum.hessian.view(), PERIOD * unit, HBAR / unit, shares).unwrap();
        let initial = 9.0 * unit;
        let start: Vec<_> = (0..65)
            .map(|j| array![bounce(12.0 * (f64::from(j) / 64.0 - 0.5))])
            .collect();
        let mut normals = Array2::zeros((65, 2));
        normals[(0, 0)] = 1.0;
        normals[(64, 1)] = 1.0;
        let cuts = PathConstraints::new(normals, array![0.01, 0.01]).unwrap();
        let options = ArcSearchOptions::free_duration()
            .with_full_stationarity(false)
            .with_force_tolerance(1e-8 / unit.powi(2))
            .with_energy_tolerance(1e-10 / unit.powi(2));
        let found =
            optimize_arc(&action, &start, initial, &cuts, &surface, &options, |_| ()).unwrap();
        assert!(found.converged(), "{unit:e}: {:?}", found.status);
        let bent = hessians(&found.state.path, &surface);
        // For `Cubic`, V'''(q) = -3 / unit^2, so dH/dq * gradient = (-3 / unit^2) * gradient.
        let third: Vec<_> = found
            .state
            .path
            .iter()
            .map(|q| {
                let (_, g) = surface.eval(q.view()).unwrap();
                array![[-3.0 / unit.powi(2) * g[0]]]
            })
            .collect();
        let log_rate = found
            .state
            .rate(&action, &bent, Some(&third), None)
            .unwrap()
            .log_rate
            + unit.ln();
        (
            found.state.arc_duration / unit,
            found.state.evaluation.action * unit,
            log_rate,
        )
    };
    let expected = run(1.0);
    for unit in [1e-16, 1e-14, 1e-9, 1e9, 1e14] {
        let found = run(unit);
        assert!(
            (found.0 - expected.0).abs() < 1e-7
                && (found.1 - expected.1).abs() < 1e-9
                && (found.2 - expected.2).abs() < 1e-7,
            "{unit:e}: {found:?} vs {expected:?}"
        );
    }
}

#[test]
fn half_a_ring_and_the_whole_one_have_one_rate() {
    for kind in [None, Some(ReferenceDiscretization::SymmetricResidual)] {
        // The whole ring begins in the well, where the phase does not move it.
        let [half, whole] = [false, true].map(|whole| cubic_ring(200, kind, whole));
        assert!((half.mesh_log_rate - whole.mesh_log_rate).abs() < 1e-12);
        assert!((half.log_rate - whole.log_rate).abs() < 1e-11);
        assert!((half.phase_speed / whole.phase_speed - 1.0).abs() < 1e-13);
        assert!((half.energy_spread / whole.energy_spread - 1.0).abs() < 1e-9);
    }
}

/// A mirrored ring stores half of its nodes, and noise in their forces counts as
/// in the whole ring.
#[test]
fn half_a_ring_and_the_whole_one_have_one_error_by_noise() {
    let links = 200;
    let [half, whole] = [
        (links / 2, RingClosure::Reflected),
        (links, RingClosure::Periodic),
    ]
    .map(|(nodes, closure)| {
        let free = Array2::zeros((1, 1));
        let kind = ReferenceDiscretization::default();
        RingAction::new(free.view(), kind, PERIOD, nodes, closure).unwrap()
    });
    let start: Vec<_> = times(&half).iter().map(|t| array![bounce(*t)]).collect();
    let state = relaxed(&half, &start, None, &Cubic);
    let minimum = stationary(Array1::zeros(1), &Cubic);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    let hessians = hessians(&state.path, &Cubic);
    let there: Vec<_> = (0..links / 2).chain((0..links / 2).rev()).collect();
    for noise in [0.0, 1e-4, 1e-2] {
        let mut native = state.native.clone();
        for (j, at) in native.iter_mut().enumerate() {
            at.gradient[0] += noise * (2.0 * (j * j) as f64).sin();
        }
        let own = well.ring_rate(&half, &state.path, &native, &hessians);
        let path: Vec<_> = there.iter().map(|j| state.path[*j].clone()).collect();
        let native: Vec<_> = there.iter().map(|j| native[*j].clone()).collect();
        let hessians: Vec<_> = there.iter().map(|j| hessians[*j].clone()).collect();
        let other = well.ring_rate(&whole, &path, &native, &hessians);
        let ratio = own.unwrap().log_rate_error / other.unwrap().log_rate_error;
        assert!((ratio - 1.0).abs() < 1e-8, "{noise}: {ratio}");
    }
}

/// The energy of [`Cubic`] along the floor `y = x^2` of a valley and a spring
/// of the constant 4 across it. The floor gets steeper on the way out, and
/// with it the direction across stiffer than the constant tells.
struct Valley;

impl PointSurface for Valley {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, off) = (q[0], q[1] - q[0] * q[0]);
        let energy = 0.5 * x * x * (1.0 - x) + 2.0 * off * off;
        Ok((energy, array![x - 1.5 * x * x - 8.0 * x * off, 4.0 * off]))
    }
}

impl PathSurface for Valley {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessian = |q: ArrayView1<'_, f64>| {
            let (x, off) = (q[0], q[1] - q[0] * q[0]);
            array![
                [1.0 - 3.0 * x + 16.0 * x * x - 8.0 * off, -8.0 * x],
                [-8.0 * x, 4.0]
            ]
        };
        Ok(q.rows().into_iter().map(hessian).collect())
    }
}

fn valley_start(times: impl Iterator<Item = f64>) -> Vec<Array1<f64>> {
    times.map(bounce).map(|x| array![x, x * x]).collect()
}

fn valley_ring(links: usize) -> Result<RingRate, SaddleError> {
    let kind = ReferenceDiscretization::default();
    let (free, closure) = (Array2::zeros((2, 2)), RingClosure::Reflected);
    let ring = RingAction::new(free.view(), kind, PERIOD, links / 2, closure).unwrap();
    let start = valley_start(times(&ring).into_iter());
    let state = relaxed_within(&ring, &start, None, &Valley, 1e-9);
    let minimum = stationary(Array1::zeros(2), &Valley);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    well.ring_rate(
        &ring,
        &state.path,
        &state.native,
        &hessians(&state.path, &Valley),
    )
}

/// The change of the Hessian along `r = grad W` at every node. The Hessian of
/// [`Valley`] has the second power of the position at most, so the central
/// difference is exact.
fn valley_turns(state: &ArcState, well: &Array2<f64>) -> Vec<Array2<f64>> {
    let turn = |(q, at): (&Array1<f64>, &PotentialEvaluation)| {
        let pull = &at.gradient - &well.dot(q);
        let ends = hessians(&[q + &pull, q - &pull], &Valley);
        (&ends[0] - &ends[1]) * 0.5
    };
    state.path.iter().zip(&state.native).map(turn).collect()
}

/// The same loop as an arc.
fn valley_arc(
    links: usize,
    duration: f64,
    options: ArcSearchOptions,
) -> Result<ArcRate, SaddleError> {
    let time = |j: usize| duration * (j as f64 / links as f64 - 0.5);
    let well = stationary(Array1::zeros(2), &Valley).hessian;
    let shares = vec![1.0 / links as f64; links];
    let action = ArcTailAction::new(well.view(), PERIOD, HBAR, shares).unwrap();
    let mut start = valley_start((0..=links).map(time));
    reflect_outgoing(&mut start).unwrap();
    let velocity = action
        .nodal_velocity(options.quadrature, &start, duration)
        .unwrap();
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let phase = PathConstraints::new(normal, array![0.0]).unwrap();
    let options = options.with_force_tolerance(1e-9);
    let found = optimize_arc(&action, &start, duration, &phase, &Valley, &options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let state = found.state;
    let third = options.force_gradient.then(|| valley_turns(&state, &well));
    let bent = hessians(&state.path, &Valley);
    state.rate(&action, &bent, third.as_deref(), None)
}

/// The number of links in the error of a refused rate.
fn advised<T: std::fmt::Debug>(rate: Result<T, SaddleError>) -> usize {
    let error = rate.unwrap_err().to_string();
    let (_, advice) = error.split_once("use about ").expect(&error);
    advice.split(' ').next().unwrap().parse().unwrap()
}

/// Up to the 40 links of a ring and the 20 of an arc, the action and the
/// determinant of the links alone give a rate that is too high by a factor of
/// 7 to 60.
#[test]
fn a_bent_valley_has_its_rate_or_the_number_of_links_that_give_it() {
    // The mesh error falls with the square of the step.
    let [coarse, fine] = [600, 1200].map(|links| valley_ring(links).unwrap().mesh_log_rate);
    let exact = (4.0 * fine - coarse) / 3.0;
    let enough = advised(valley_ring(16));
    assert!((17..=32).contains(&enough), "{enough}");
    for links in [enough.next_multiple_of(2), 40, 80] {
        let rate = valley_ring(links).unwrap();
        let error = (rate.log_rate - exact).abs();
        assert!(error < 0.03 && error < rate.log_rate_error, "{rate:?}");
        assert!(rate.mesh_log_rate - exact > 0.7, "{rate:?}");
    }
    let options = ArcSearchOptions::fixed_duration();
    let enough = advised(valley_arc(8, 16.0, options));
    assert!((9..=16).contains(&enough), "{enough}");
    for links in [enough.next_multiple_of(2), 20, 40] {
        let rate = valley_arc(links, 16.0, options).unwrap();
        let error = (rate.log_rate - exact).abs();
        assert!(error < 0.03 && error < rate.log_rate_error, "{rate:?}");
        assert!(rate.mesh_log_rate - exact > 0.7, "{rate:?}");
    }
}

/// `(q^2 - 1)^2 / 4 - (q^3 / 3 - q + 2 / 3) / 20` with the well at
/// `x = 1 - q = 0` and a deeper one near `x = 2`.
/// The force-gradient correction holds the nodes beside the orbit, in part
/// across the valley. The neighbours do not tell how the Hessian changes there,
/// and the rate had an error of the second order that its own error left out.
#[test]
fn a_corrected_arc_in_a_bent_valley_goes_back_to_the_orbit() {
    let [coarse, fine] = [600, 1200].map(|links| valley_ring(links).unwrap().mesh_log_rate);
    let exact = (4.0 * fine - coarse) / 3.0;
    let options = ArcSearchOptions::fixed_duration().with_force_gradient(true);
    for (links, bound) in [(48, 5e-3), (64, 5e-4)] {
        let rate = valley_arc(links, 16.0, options).unwrap();
        let error = (rate.log_rate - exact).abs();
        assert!(error < bound && error < rate.log_rate_error, "{rate:?}");
    }
}

/// Where the closing link sets in, the fluctuations across this valley still
/// follow its bend. The width of the well took their place, and an arc of 9
/// missed the rate by 0.41 with an error of 0.30.
#[test]
fn a_short_arc_in_a_bent_valley_holds_its_error() {
    let [coarse, fine] = [600, 1200].map(|links| valley_ring(links).unwrap().mesh_log_rate);
    let exact = (4.0 * fine - coarse) / 3.0;
    let options = ArcSearchOptions::fixed_duration();
    let error = valley_arc(32, 9.0, options).unwrap_err().to_string();
    assert!(error.contains("use a longer arc"), "{error}");
    for duration in [10.0, 11.0, 12.0] {
        let rate = valley_arc(32, duration, options).unwrap();
        let error = (rate.log_rate - exact).abs();
        assert!(error < 5e-3 && error < rate.log_rate_error, "{rate:?}");
    }
}

struct Tilted;

impl PointSurface for Tilted {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let q = 1.0 - x[0];
        let a = q * q - 1.0;
        let energy = 0.25 * a * a - 0.05 * (q * q * q / 3.0 - q + 2.0 / 3.0);
        Ok((energy, array![-(q - 0.05) * a]))
    }
}

impl PathSurface for Tilted {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let curvature = |q: f64| array![[3.0 * q * q - 1.0 - 0.1 * q]];
        Ok(x.iter().map(|x| curvature(1.0 - x)).collect())
    }
}

/// 2 pi over the frequency at the barrier top, `1 - 0.05^2`, over 0.05.
fn cold() -> f64 {
    2.0 * PI / (1.0 - 0.05_f64.powi(2)).sqrt() / 0.05
}

fn pulse(t: f64, [height, width]: [f64; 2]) -> Array1<f64> {
    array![height * (-0.5 * (t / width).powi(2)).exp()]
}

/// The stationary ring next to a pulse, its action and what its rate is.
fn tilted_ring(nodes: usize, shape: [f64; 2]) -> (f64, Result<RingRate, SaddleError>) {
    let kind = ReferenceDiscretization::default();
    let closure = RingClosure::Reflected;
    let ring = RingAction::new(array![[0.0]].view(), kind, cold(), nodes, closure).unwrap();
    let start: Vec<_> = times(&ring).iter().map(|t| pulse(*t, shape)).collect();
    let state = relaxed(&ring, &start, None, &Tilted);
    let well = stationary(array![0.0], &Tilted);
    let well = MetastableWell::new(well, RigidMotion::Held, HBAR).unwrap();
    let bent = hessians(&state.path, &Tilted);
    let rate = well.ring_rate(&ring, &state.path, &state.native, &bent);
    let check = well.require_orbit(&ring, &state.path, &state.native);
    assert_eq!(
        check.ok(),
        rate.as_ref().ok().map(|rate| rate.energy_spread)
    );
    (state.evaluation.action, rate)
}

/// At 0.05 of the crossover temperature a link of 64 lasts as long as the way
/// through the barrier. The action of the orbit is 1.584 and its rate
/// `exp(-26.897)`, from the elliptic integrals of the well.
#[test]
fn a_ring_that_its_mesh_holds_has_no_rate() {
    let starts = [
        ([1.8, 4.0], 1.238),
        ([0.7, 2.0], 1.381),
        ([1.6, 3.0], 1.492),
    ];
    for (shape, expected) in starts {
        let (action, rate) = tilted_ring(32, shape);
        assert!((action - expected).abs() < 1e-3, "{action}");
        let error = rate.unwrap_err().to_string();
        assert!(error.ends_with("use more links"), "{error}");
    }
    let found = [128, 256].map(|nodes| tilted_ring(nodes, [0.7, 1.2]).1.unwrap());
    let errors = found.each_ref().map(|rate| rate.mesh_log_rate + 26.897_11);
    assert!(
        (errors[0] - 0.0418).abs() < 1e-3 && errors[1].abs() < 0.01,
        "{errors:?}"
    );
    for (rate, bound) in found.iter().zip([5e-3, 5e-4]) {
        let error = (rate.log_rate + 26.897_11).abs();
        assert!(error < bound && error < rate.log_rate_error, "{rate:?}");
    }
    let spreads = found.each_ref().map(|rate| rate.energy_spread);
    assert!(spreads[1] < 0.02 && (spreads[0] / spreads[1] - 4.0).abs() < 0.3);
}

/// A search with the default options up to small forces, its rate and the node
/// numbers of its tries.
fn searched(
    ring: &RingAction,
    start: &[Array1<f64>],
    surface: &impl PathSurface,
) -> (RingSearch, Result<RingRate, SaddleError>, Vec<usize>) {
    let mut tries = Vec::new();
    let options = RingSearchOptions::default().with_force_tolerance(1e-11);
    let found = optimize_ring(ring, start, None, surface, &options, |state| {
        tries.push(state.path.len());
    })
    .unwrap();
    tries.dedup();
    let well = stationary(Array1::zeros(ring.dimension()), surface);
    let well = MetastableWell::new(well, RigidMotion::Held, HBAR).unwrap();
    let state = &found.state;
    let bent = hessians(&state.path, surface);
    let rate = well.ring_rate(&found.ring, &state.path, &state.native, &bent);
    (found, rate, tries)
}

/// The rings of [`a_ring_that_its_mesh_holds_has_no_rate`], when the search may
/// choose the nodes.
#[test]
fn a_ring_that_its_mesh_holds_gets_more_nodes() {
    let free = array![[0.0]];
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, cold(), 32, RingClosure::Reflected).unwrap();
    for shape in [[1.8, 4.0], [0.7, 2.0], [1.6, 3.0]] {
        let start: Vec<_> = times(&ring).iter().map(|t| pulse(*t, shape)).collect();
        let (found, rate, tries) = searched(&ring, &start, &Tilted);
        assert!(found.converged(), "{:?}", found.status);
        assert!(tries.len() == 2 && tries[1] > 100, "{tries:?}");
        assert_eq!(found.ring.nodes(), tries[1]);
        let rate = rate.unwrap();
        let error = (rate.log_rate + 26.897_11).abs();
        assert!(error < 0.02 && error < rate.log_rate_error, "{rate:?}");
    }
}

/// `2 q^2 (1 - q)^2 - tilt q^2 (3 - 2 q)`: a well at 0 and one at 1 that is
/// deeper by `tilt`, with a barrier of about 1 / 8 between them.
struct Uneven(f64);

impl PointSurface for Uneven {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let q = x[0];
        let across = q * (1.0 - q);
        let energy = 2.0 * across * across - self.0 * q * q * (3.0 - 2.0 * q);
        let slope = 4.0 * across * (1.0 - 2.0 * q) - 6.0 * self.0 * across;
        Ok((energy, array![slope]))
    }
}

impl PathSurface for Uneven {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let curvature = |q: f64| {
            let across = q * (1.0 - q);
            4.0 * (1.0 - 2.0 * q).powi(2) - 8.0 * across - 6.0 * self.0 * (1.0 - 2.0 * q)
        };
        Ok(x.iter().map(|x| array![[curvature(*x)]]).collect())
    }
}

/// A model of [`Uneven`] that learns nothing.
impl LearnedSurface for Uneven {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

/// The curvature of the well moves the ring off the orbit where that dwells
/// beyond the barrier, and the rate then misses its own error by up to twice.
/// The values are those of 512 nodes without a reference.
#[test]
fn a_search_around_the_curvature_of_the_well_ends_on_the_orbit() {
    let kind = ReferenceDiscretization::default();
    for (tilt, converged) in [(0.003, -26.320_90), (0.006, -26.105_22), (0.01, -25.682_22)] {
        let surface = Uneven(tilt);
        let well = stationary(array![0.0], &surface);
        let curvature = well.hessian.view();
        let ring = RingAction::new(curvature, kind, 10.0, 64, RingClosure::Reflected).unwrap();
        let start: Vec<_> = times(&ring).iter().map(|t| pulse(*t, [0.9, 1.8])).collect();
        let rate = |ring: &RingAction, state: &RingState| {
            let bent = hessians(&state.path, &surface);
            MetastableWell::new(well.clone(), RigidMotion::Held, 0.02)
                .and_then(|well| well.ring_rate(ring, &state.path, &state.native, &bent))
                .unwrap()
        };
        let kept = rate(&ring, &relaxed(&ring, &start, None, &surface));
        assert!((kept.log_rate - converged).abs() > kept.log_rate_error);
        let options = RingSearchOptions::default().with_force_tolerance(1e-11);
        let found = optimize_ring(&ring, &start, None, &surface, &options, |_| ()).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        assert_eq!(found.ring.nodes(), 64);
        let left = rate(&found.ring, &found.state);
        let error = (left.log_rate - converged).abs();
        assert!(error < 5e-4 && error < left.log_rate_error, "{left:?}");
        assert!(left.log_rate_error < 0.01, "{left:?}");

        let whole = RingAction::new(curvature, kind, 10.0, 128, RingClosure::Periodic).unwrap();
        let start: Vec<_> = times(&whole)
            .iter()
            .map(|t| pulse(*t, [0.9, 1.8]))
            .collect();
        let phase = planes(&RigidMotion::Held, &start, true);
        let options = options.with_force_tolerance(1e-9);
        let held = optimize_ring(&whole, &start, phase.as_ref(), &surface, &options, |_| ());
        let options = LearnedPathOptions::new(options);
        let learned = |tilt: f64| -> Result<RingSearch, SaddleError> {
            let model = Uneven(tilt);
            let modelled = ModelledSurface::new(&surface, &model);
            let search = || {
                let before = (modelled.evaluations(), modelled.batches());
                let watch = |state: &RingState| {
                    let counts = (state.counts.evaluations, state.counts.batches);
                    assert_eq!(modelled.evaluations(), before.0 + counts.0);
                    assert_eq!(modelled.batches(), before.1 + counts.1);
                };
                optimize_learned_ring(&ring, &start[64..], None, &modelled, &options, watch)
            };
            let found = search();
            // All of its points are known by now.
            assert_eq!(search()?.state.counts.evaluations, 0);
            found
        };
        let mut found = vec![held.unwrap(), learned(1.2 * tilt).unwrap()];
        if tilt == 0.01 {
            // The values of this model lead nowhere once the reference is gone.
            found.push(learned(-0.1).unwrap());
        }
        for found in found {
            assert!(found.converged(), "{:?}", found.status);
            let same = rate(&found.ring, &found.state).log_rate;
            assert!((same - left.log_rate).abs() < 1e-6, "{same} {left:?}");
        }
    }
}

/// The rate of an arc of [`Uneven`] at fixed times.
fn uneven_rate(
    tilt: f64,
    period: f64,
    arc: f64,
    links: u32,
    options: ArcSearchOptions,
    start: impl Fn(f64) -> Array1<f64>,
) -> Result<ArcRate, SaddleError> {
    let surface = Uneven(tilt);
    let well = stationary(array![0.0], &surface).hessian;
    let shares = vec![1.0 / f64::from(links); links as usize];
    let action = ArcTailAction::new(well.view(), period, 0.02, shares).unwrap();
    let start: Vec<_> = (0..=links)
        .map(|j| start(arc * (f64::from(j) / f64::from(links) - 0.5)))
        .collect();
    let velocity = action
        .nodal_velocity(options.quadrature, &start, arc)
        .unwrap();
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let phase = PathConstraints::new(normal, array![0.0]).unwrap();
    let options = options.with_force_tolerance(1e-9);
    let found = optimize_arc(&action, &start, arc, &phase, &surface, &options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let bent = hessians(&found.state.path, &surface);
    found.state.rate(&action, &bent, None, None)
}

/// The curvature of the well in every link moves an arc off the orbit too. No
/// link has it by default.
#[test]
fn an_arc_at_fixed_times_ends_on_the_orbit() {
    for (tilt, converged) in [(0.003, -26.320_90), (0.006, -26.105_22), (0.01, -25.682_22)] {
        let rate =
            |options| uneven_rate(tilt, 10.0, 8.0, 64, options, |t| pulse(t, [0.9, 1.8])).unwrap();
        let options = ArcSearchOptions::fixed_duration();
        let free = rate(options);
        let error = (free.log_rate - converged).abs();
        assert!(error < 5e-4 && error < free.log_rate_error, "{free:?}");
        let held = rate(options.with_quadrature(ArcQuadrature::Residual));
        assert!((held.log_rate - converged).abs() > held.log_rate_error);
    }
}

/// The other well is hardly higher here, and the path dwells beyond the
/// barrier with one very soft fluctuation. The Newton step onto the orbit is
/// then a rough answer. It was 0.50 off with an error of 0.46 before a second
/// step was compared with it.
#[test]
fn an_arc_with_a_soft_fluctuation_holds_its_error() {
    let options = ArcSearchOptions::fixed_duration();
    let start = |t: f64| array![0.5 * ((t + 3.0).tanh() - (t - 3.0).tanh())];
    let rate = uneven_rate(-3.675_756e-4, 10.907, 9.816, 96, options, start).unwrap();
    let error = (rate.log_rate + 26.131_71).abs();
    assert!(error > 0.4 && error < rate.log_rate_error, "{rate:?}");
}

/// [`Uneven`] with 0.8 of its energy, as a model that learns nothing.
struct Softer(Uneven);

impl PointSurface for Softer {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, slope) = self.0.eval(x)?;
        Ok((0.8 * energy, 0.8 * slope))
    }
}

impl PathSurface for Softer {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessians = self.0.search_hessians(x)?;
        Ok(hessians.into_iter().map(|hessian| 0.8 * hessian).collect())
    }
}

impl LearnedSurface for Softer {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

/// Neither the values nor the curvature of this model lead from the ring around
/// the curvature of the well to the orbit. The search kept that ring, whose rate
/// misses the values of 512 nodes without a reference by two to four times its
/// error.
#[test]
fn a_search_with_a_poor_model_takes_the_reference_out_in_parts() {
    let kind = ReferenceDiscretization::default();
    for (tilt, converged) in [(0.003, -26.320_90), (0.006, -26.105_22), (0.01, -25.682_22)] {
        let surface = Uneven(tilt);
        let well = stationary(array![0.0], &surface);
        let curvature = well.hessian.view();
        let ring = RingAction::new(curvature, kind, 10.0, 32, RingClosure::Reflected).unwrap();
        let start: Vec<_> = times(&ring).iter().map(|t| pulse(*t, [0.9, 1.8])).collect();
        let model = Softer(Uneven(tilt));
        let modelled = ModelledSurface::new(&surface, &model);
        let options = RingSearchOptions::default().with_force_tolerance(1e-9);
        let options = LearnedPathOptions::new(options);
        let watch = |state: &RingState| {
            assert_eq!(modelled.evaluations(), state.counts.evaluations);
            assert_eq!(modelled.batches(), state.counts.batches);
        };
        let found = optimize_learned_ring(&ring, &start, None, &modelled, &options, watch).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        assert_eq!(found.state.counts.evaluations, modelled.evaluations());
        assert!(found.ring != ring, "{tilt}");
        let bent = hessians(&found.state.path, &surface);
        let rate = MetastableWell::new(well.clone(), RigidMotion::Held, 0.02)
            .and_then(|well| {
                well.ring_rate(&found.ring, &found.state.path, &found.state.native, &bent)
            })
            .unwrap();
        let error = (rate.log_rate - converged).abs();
        assert!(error < 3e-3 && error < rate.log_rate_error, "{rate:?}");
        assert!(rate.log_rate_error < 0.1, "{rate:?}");
    }
}

/// The linear equations of a refined step have no accurate solution here. The
/// search returned their error alone, without the path it had reached.
#[test]
fn a_refined_step_without_a_solution_ends_the_search_with_its_last_state() {
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(array![[0.0]].view(), kind, 20.0, 16, RingClosure::Reflected);
    let ring = ring.unwrap();
    let start: Vec<_> = times(&ring).iter().map(|t| pulse(*t, [0.7, 0.9])).collect();
    let options = RingSearchOptions::default()
        .with_force_tolerance(1e-9)
        .with_refine_above(0.0)
        .with_maximum_nodes(0);
    let mut last = Vec::new();
    let watch = |state: &RingState| last = state.path.clone();
    let found = optimize_ring(&ring, &start, None, &Uneven(0.003), &options, watch).unwrap();
    assert!(
        matches!(&found.status, PathSearchStatus::Unresolved(reason) if reason.contains("singular")),
        "{:?}",
        found.status
    );
    assert_eq!(found.state.path, last);
}

/// Forces 27.2 times too large make no orbit on any ring. The search tries once
/// more, and the error then names the forces.
#[test]
fn a_ring_that_more_nodes_do_not_cure_has_one_second_try() {
    let free = array![[0.0]];
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, PERIOD, 40, RingClosure::Reflected).unwrap();
    let factor = 27.2_f64;
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| array![bounce(factor.sqrt() * t)])
        .collect();
    let (found, rate, tries) = searched(&ring, &start, &Scaled(factor));
    assert!(found.converged(), "{:?}", found.status);
    assert!(tries.len() == 2 && tries[1] > 200, "{tries:?}");
    let error = rate.unwrap_err().to_string();
    assert!(error.contains("forces do not match"), "{error}");
}

/// A ring at rest in the well or on the barrier rests there on any mesh.
#[test]
fn a_ring_at_rest_has_one_try() {
    let free = array![[0.0]];
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, 6.0, 4, RingClosure::Reflected).unwrap();
    for (centre, end) in [(0.05, 0.0), (0.6, 2.0 / 3.0)] {
        let start: Vec<_> = times(&ring)
            .iter()
            .map(|t| array![centre + 0.02 * (PI * t / 3.0).cos()])
            .collect();
        let (found, _, tries) = searched(&ring, &start, &Cubic);
        assert!(found.converged() && found.state.counts.steps > 0);
        assert!((found.state.path[0][0] - end).abs() < 1e-9);
        assert_eq!(tries, [4]);
    }
}

/// [`Cubic`] with its forces and Hessians in another unit than its energies.
struct Scaled(f64);

impl PointSurface for Scaled {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = Cubic.eval(q)?;
        Ok((energy, gradient * self.0))
    }
}

impl PathSurface for Scaled {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessians = Cubic.search_hessians(q)?;
        Ok(hessians.into_iter().map(|h| h * self.0).collect())
    }
}

/// The rates through the ring and through the arc of the cubic well.
fn scaled_rates(factor: f64) -> [Result<f64, String>; 2] {
    let surface = Scaled(factor);
    let bounce = |t: f64| array![bounce(factor.sqrt() * t)];
    let minimum = stationary(array![0.0], &surface);

    let (free, kind) = (array![[0.0]], ReferenceDiscretization::default());
    let ring = RingAction::new(free.view(), kind, PERIOD, 150, RingClosure::Reflected).unwrap();
    let start: Vec<_> = times(&ring).into_iter().map(bounce).collect();
    let state = relaxed(&ring, &start, None, &surface);
    let bent = hessians(&state.path, &surface);
    let through_ring = MetastableWell::new(minimum.clone(), RigidMotion::Held, HBAR)
        .unwrap()
        .ring_rate(&ring, &state.path, &state.native, &bent)
        .map(|rate| rate.log_rate);

    let shares = vec![1.0 / 128.0; 128];
    let action = ArcTailAction::new(minimum.hessian.view(), PERIOD, HBAR, shares).unwrap();
    let mut start: Vec<_> = (0..129)
        .map(|j| bounce(24.0 * (f64::from(j) / 128.0 - 0.5)))
        .collect();
    reflect_outgoing(&mut start).unwrap();
    let quadrature = ArcQuadrature::Positive;
    let velocity = action.nodal_velocity(quadrature, &start, 24.0).unwrap();
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let phase = PathConstraints::new(normal, array![0.0]).unwrap();
    let options = ArcSearchOptions::fixed_duration()
        .with_quadrature(quadrature)
        .with_force_tolerance(1e-9);
    let found = optimize_arc(&action, &start, 24.0, &phase, &surface, &options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let bent = hessians(&found.state.path, &surface);
    let through_arc = found.state.rate(&action, &bent, None, None);
    [through_ring, through_arc.map(|rate| rate.log_rate)]
        .map(|rate| rate.map_err(|refused| refused.to_string()))
}

/// A factor of 1.25 on a ring of 24 nodes. The two fits of the work differ, and
/// that used to be taken for the error of the links, so the rate was
/// `exp(-10.08)` where the exact one is [`cubic_rate`]. A factor of 1.15 is
/// inside the limit.
#[test]
fn a_modest_force_factor_on_a_coarse_ring_has_no_rate() {
    let rate_of = |factor: f64| {
        let surface = Scaled(factor);
        let free = array![[0.0]];
        let ring = RingAction::new(
            free.view(),
            ReferenceDiscretization::default(),
            PERIOD,
            24,
            RingClosure::Reflected,
        )
        .unwrap();
        let start: Vec<_> = times(&ring)
            .into_iter()
            .map(|t| array![bounce(t)])
            .collect();
        let state = relaxed(&ring, &start, None, &surface);
        let bent = hessians(&state.path, &surface);
        let minimum = stationary(array![0.0], &surface);
        MetastableWell::new(minimum, RigidMotion::Held, HBAR)
            .unwrap()
            .ring_rate(&ring, &state.path, &state.native, &bent)
            .map(|rate| rate.log_rate)
            .map_err(|error| error.to_string())
    };
    assert!((rate_of(1.0).unwrap() - cubic_rate()).abs() < 0.01);
    assert!(rate_of(1.15).is_ok());
    let error = rate_of(1.25).unwrap_err();
    assert!(error.contains("do not match the energies"), "{error}");
}

/// The same factor on an arc of 25 nodes, put on after the search. Every
/// second link fits the work badly, and that used to hide the scale.
#[test]
fn a_modest_force_factor_on_a_coarse_arc_has_no_rate() {
    let links = 24;
    let shares = vec![1.0 / links as f64; links];
    let minimum = stationary(array![0.0], &Cubic);
    let action = ArcTailAction::new(minimum.hessian.view(), PERIOD, HBAR, shares).unwrap();
    let mut start: Vec<_> = (0..=links)
        .map(|j| array![bounce(24.0 * (j as f64 / links as f64 - 0.5))])
        .collect();
    reflect_outgoing(&mut start).unwrap();
    let quadrature = ArcQuadrature::Positive;
    let velocity = action.nodal_velocity(quadrature, &start, 24.0).unwrap();
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let phase = PathConstraints::new(normal, array![0.0]).unwrap();
    let options = ArcSearchOptions::fixed_duration()
        .with_quadrature(quadrature)
        .with_force_tolerance(1e-9);
    let found = optimize_arc(&action, &start, 24.0, &phase, &Cubic, &options, |_| ()).unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let mut state = found.state;
    let bent = hessians(&state.path, &Cubic);
    let right = state.rate(&action, &bent, None, None).unwrap();
    assert!(
        (right.log_rate - cubic_rate()).abs() < 0.05,
        "{}",
        right.log_rate
    );
    for at in &mut state.native {
        at.gradient *= 1.25;
    }
    let error = state
        .rate(&action, &bent, None, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("do not match the energies"), "{error}");
}

/// The right forces on a ring of 12 nodes. The fit over the links is 1.32 and
/// that over every second link 6.95: both track the energy and are outside the
/// limit, but the links are too long to tell the scale. The rate is right.
#[test]
fn right_forces_on_a_coarse_ring_are_not_a_wrong_unit() {
    let free = array![[0.0]];
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, PERIOD, 12, RingClosure::Reflected).unwrap();
    let start: Vec<_> = times(&ring)
        .into_iter()
        .map(|t| array![bounce(t)])
        .collect();
    let state = relaxed_within(&ring, &start, None, &Cubic, 1e-9);
    let minimum = stationary(array![0.0], &Cubic);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    let bent = hessians(&state.path, &Cubic);
    let rate = well
        .ring_rate(&ring, &state.path, &state.native, &bent)
        .unwrap();
    let error = (rate.log_rate - cubic_rate()).abs();
    assert!(error < rate.log_rate_error, "{rate:?}");
}

/// A short wave whose gradient is the derivative of the energy. On 32 nodes of
/// the bounce the fit of the work does not track the barrier, and that used to
/// be reported as a wrong unit.
#[test]
fn a_short_wave_in_a_correct_force_is_not_a_wrong_unit() {
    let minimum = StationaryPoint {
        position: array![0.0],
        energy: 0.0,
        hessian: array![[1.0]],
    };
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    let free = array![[0.0]];
    let ring = RingAction::new(
        free.view(),
        ReferenceDiscretization::default(),
        PERIOD,
        32,
        RingClosure::Reflected,
    )
    .unwrap();
    let path: Vec<_> = times(&ring)
        .into_iter()
        .map(|t| array![bounce(t)])
        .collect();
    let native: Vec<_> = path
        .iter()
        .map(|q| {
            let x = q[0];
            PotentialEvaluation {
                energy: 0.5 * x * x * (1.0 - x) + 0.002 * (200.0 * x).sin(),
                gradient: array![x - 1.5 * x * x + 0.4 * (200.0 * x).cos()],
            }
        })
        .collect();
    let spread = well.require_orbit(&ring, &path, &native).unwrap();
    assert!(spread < 0.6, "{spread}");
}

/// A gradient per bohr with positions in angstrom changes the energy along the
/// ring by 0.47 of its height, less than long links do. The rate was 2.8 times
/// too small. A larger factor was refused, with the advice to use more links.
#[test]
fn a_loop_with_forces_in_another_unit_has_no_rate() {
    for rate in scaled_rates(1.0) {
        assert!((rate.unwrap() - cubic_rate()).abs() < 1e-3);
    }
    for factor in [0.529_177, 1.889_726, 27.2114] {
        for rate in scaled_rates(factor) {
            let error = rate.unwrap_err();
            assert!(
                error.contains("do not match the energies"),
                "{factor}: {error}"
            );
        }
    }
}

/// The same for an arc of 17 nodes, whose links last 1.5.
#[test]
fn an_arc_that_its_mesh_holds_has_no_rate() {
    let rate = |nodes: usize, shape| {
        let links = nodes - 1;
        let time = |j: usize| 24.0 * (j as f64 / links as f64 - 0.5);
        let shares = vec![1.0 / links as f64; links];
        let well = stationary(array![0.0], &Tilted).hessian;
        let action = ArcTailAction::new(well.view(), cold(), HBAR, shares).unwrap();
        let mut start: Vec<_> = (0..nodes).map(|j| pulse(time(j), shape)).collect();
        reflect_outgoing(&mut start).unwrap();
        let velocity = action
            .nodal_velocity(ArcQuadrature::Positive, &start, 24.0)
            .unwrap();
        let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
        let phase = PathConstraints::new(normal, array![0.0]).unwrap();
        let options = ArcSearchOptions::fixed_duration()
            .with_quadrature(ArcQuadrature::Positive)
            .with_force_tolerance(1e-10);
        let found = optimize_arc(&action, &start, 24.0, &phase, &Tilted, &options, |_| ()).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        let state = found.state;
        state.rate(&action, &hessians(&state.path, &Tilted), None, None)
    };
    for shape in [[1.6, 3.0], [1.8, 4.0]] {
        let error = rate(17, shape).unwrap_err().to_string();
        assert!(error.ends_with("use more links"), "{error}");
    }
    let found = rate(129, [0.7, 1.2]).unwrap();
    assert!((found.log_rate + 26.897_11).abs() < 0.01);
    assert!(found.energy_spread < 0.01);
}

/// Length of the bond of [`Diatomic`] in the well.
const BOND: f64 = 3.0;

/// Two atoms of the masses 1.5 and 3 with the energy of [`Cubic`] in the
/// stretch of their bond. Their reduced mass is one.
struct Diatomic;

impl Diatomic {
    fn metric() -> MassMetric {
        MassMetric::atoms(array![1.5, 3.0].view(), 6).unwrap()
    }

    /// Mass-weighted coordinates of a bond with the stretch `q` along
    /// `direction`, around a common centre at rest.
    fn place(q: f64, direction: &Array1<f64>, centre: &Array1<f64>) -> Array1<f64> {
        let bond = direction * (BOND + q);
        let mut x = Array1::zeros(6);
        x.slice_mut(s![..3]).assign(&(centre - &(&bond / 1.5)));
        x.slice_mut(s![3..]).assign(&(centre + &(&bond / 3.0)));
        x * &Self::metric().sqrt_vector()
    }

    fn all(q: ArrayView1<'_, f64>) -> (f64, Array1<f64>, Array2<f64>) {
        let roots = Self::metric().sqrt_vector();
        let x = &q / &roots;
        let bond = &x.slice(s![3..]) - &x.slice(s![..3]);
        let length = bond.dot(&bond).sqrt();
        let along = &bond / length;
        let stretch = length - BOND;
        let (slope, bent) = (stretch - 1.5 * stretch * stretch, 1.0 - 3.0 * stretch);
        let gradient = Array1::from_shape_fn(6, |i| {
            let sign = if i < 3 { -1.0 } else { 1.0 };
            sign * slope * along[i % 3] / roots[i]
        });
        let hessian = Array2::from_shape_fn((6, 6), |(i, j)| {
            let sign = if (i < 3) == (j < 3) { 1.0 } else { -1.0 };
            let both = along[i % 3] * along[j % 3];
            let across = f64::from(i % 3 == j % 3) - both;
            sign * (bent * both + slope / length * across) / (roots[i] * roots[j])
        });
        (0.5 * stretch * stretch * (1.0 - stretch), gradient, hessian)
    }
}

impl PointSurface for Diatomic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient, _) = Self::all(q);
        Ok((energy, gradient))
    }
}

impl PathSurface for Diatomic {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows().into_iter().map(|q| Self::all(q).2).collect())
    }
}

/// A bond that breaks and turns freely, against the same bond on a line.
///
/// Across the bond the fluctuations of a stationary ring with the lengths
/// `r_j` are `diag(1 / r) L diag(1 / r)` with the Laplacian `L` of a closed
/// chain of springs `r_j r_(j+1) / h`. By the matrix-tree theorem their
/// determinant across the rotation is `h^(1-n) sum r^2 sum 1 / (r_j r_(j+1))`,
/// so that with the moment of inertia `sum r^2` of the ring the rate is that
/// on the line times `n / (r_well^2 sum 1 / (r_j r_(j+1)))`, on any mesh.
#[test]
fn a_bond_that_turns_has_the_rate_of_its_mean_inverse_inertia() {
    let free = |d| Array2::zeros((d, d));
    let kind = ReferenceDiscretization::default();
    let (direction, centre) = (array![1.0, 2.0, -2.0] / 3.0, array![4.0, -1.0, 0.5]);
    let line = stationary(array![0.0], &Cubic);
    let line = MetastableWell::new(line, RigidMotion::Held, HBAR).unwrap();
    let minimum = stationary(Diatomic::place(0.0, &direction, &centre), &Diatomic);
    let motion = RigidMotion::Molecule(Diatomic::metric());
    let space = MetastableWell::new(minimum, motion, HBAR).unwrap();
    let mut turning = vec![];
    for nodes in [20, 60] {
        let ring = |d: usize| {
            RingAction::new(free(d).view(), kind, 12.0, nodes, RingClosure::Reflected).unwrap()
        };
        let (one, six) = (ring(1), ring(6));
        let start: Vec<_> = times(&one).iter().map(|t| array![bounce(*t)]).collect();
        let state = relaxed(&one, &start, None, &Cubic);
        let path: Vec<_> = state
            .path
            .iter()
            .map(|q| Diatomic::place(q[0], &direction, &centre))
            .collect();
        let native: Vec<_> = path
            .iter()
            .map(|q| {
                let (energy, gradient) = Diatomic.eval(q.view()).unwrap();
                PotentialEvaluation { energy, gradient }
            })
            .collect();
        let force = flat(&six.evaluate(&path, &native).unwrap().gradient);
        assert!(force.iter().all(|f| f.abs() < 1e-10));
        let found = space
            .ring_rate(&six, &path, &native, &hessians(&path, &Diatomic))
            .unwrap();
        let on_line = rate(&line, &one, &state, &Cubic);
        let lengths: Vec<f64> = one
            .ring(&state.path)
            .unwrap()
            .iter()
            .map(|q| BOND + q[0])
            .collect();
        let n = lengths.len();
        let inverse: f64 = (0..n)
            .map(|j| 1.0 / (lengths[j] * lengths[(j + 1) % n]))
            .sum();
        let expected = (n as f64 / (BOND * BOND * inverse)).ln();
        let error = found.mesh_log_rate - on_line.mesh_log_rate - expected;
        assert!(expected > 0.1 && error.abs() < 1e-10, "{error:e}");
        turning.push([expected, found.log_rate - on_line.log_rate]);

        assert!((found.phase_speed / on_line.phase_speed - 1.0).abs() < 1e-13);
        assert!(found.rigid_residual < 1e-12);
        // At the top of the barrier the bond is longer by two thirds.
        let top = stationary(Diatomic::place(2.0 / 3.0, &direction, &centre), &Diatomic);
        let over = space.log_transition_state_rate(&top, 12.0).unwrap();
        let flat_top = stationary(array![2.0 / 3.0], &Cubic);
        let on_line = line.log_transition_state_rate(&flat_top, 12.0).unwrap();
        let moment = 2.0 * ((BOND + 2.0 / 3.0) / BOND).ln();
        assert!((over - on_line - moment).abs() < 1e-12);
    }
    // The sum falls to its integral with the square of the step.
    let limit = (9.0 * turning[1][0] - turning[0][0]) / 8.0;
    for ([_, found], bound) in turning.iter().zip([1e-3, 1e-5]) {
        assert!((found - limit).abs() < bound, "{found} {limit}");
    }
}

#[test]
fn over_a_barrier_the_rate_is_that_of_harmonic_transition_state_theory() {
    let minimum = stationary(array![0.0], &Cubic);
    let top = stationary(array![2.0 / 3.0], &Cubic);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    for duration in [0.3_f64, 6.0, 200.0] {
        // `2 sinh(T / 2) exp(-T V / hbar) / 2 pi T` with the height
        // `V = 2 / 27` and the frequency one of the well.
        let vibration = 0.5 * duration + (-(-duration).exp()).ln_1p();
        let expected = vibration - (2.0 * PI * duration).ln() - duration * 2.0 / (27.0 * HBAR);
        let found = well.log_transition_state_rate(&top, duration).unwrap();
        assert!((found - expected).abs() < 1e-13 * expected.abs().max(1.0));
        let three = well.clone().with_equivalent(3.0).unwrap();
        let found = three.log_transition_state_rate(&top, duration).unwrap();
        assert!((found - expected - 3.0_f64.ln()).abs() < 1e-13 * expected.abs().max(1.0));
    }
}

/// The ring of the molecule, its well and the surface, at one place in space.
fn molecule_rate(angles: [f64; 3], shift: [f64; 3], nodes: usize) -> (RingRate, f64) {
    let metric = MassMetric::atoms(Molecule::masses().view(), 9).unwrap();
    let molecule = Molecule { mixed: 0.0 };
    let surface = WeightedSurface::new(&molecule, &metric, Array1::zeros(9).view(), 0.0).unwrap();
    let place = |r| surface.coordinates(moved(Molecule::place(r).view(), angles, shift).view());
    let motion = RigidMotion::Molecule(metric.clone());
    let free = Array2::zeros((9, 9));
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, 8.0, nodes, RingClosure::Reflected).unwrap();
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| place(Molecule::at(bounce(2.3 * t))))
        .collect();
    let held = planes(&motion, &start, false);
    let state = relaxed(&ring, &start, held.as_ref(), &surface);
    let minimum = stationary(place(Molecule::WELL), &surface);
    let top = stationary(place(Molecule::SADDLE), &surface);
    let well = MetastableWell::new(minimum, motion, HBAR).unwrap();
    let over = well.log_transition_state_rate(&top, 8.0).unwrap();
    (rate(&well, &ring, &state, &surface), over)
}

#[test]
fn the_rate_of_a_molecule_does_not_depend_on_its_place() {
    let (here, over_here) = molecule_rate([0.0; 3], [0.0; 3], 40);
    assert_eq!((here.inertia.negative, here.inertia.zero), (1, 0));
    assert_eq!(here.inertia.positive, 80 * 9 - 8);
    assert!(here.rigid_residual < 1e-9);
    // The light atom tunnels far below its crossover temperature.
    assert!(here.log_rate > over_here + 1.0);
    let (there, over_there) = molecule_rate([0.4, -1.1, 2.3], [2.0, -3.0, 1.0], 40);
    assert!((there.log_rate - here.log_rate).abs() < 1e-10);
    assert!((over_there - over_here).abs() < 1e-12);
}

#[test]
fn unusable_rates_are_refused() {
    let (minimum, top) = (
        stationary(array![0.0], &Cubic),
        stationary(array![2.0 / 3.0], &Cubic),
    );
    let new = |point: &StationaryPoint, motion| MetastableWell::new(point.clone(), motion, HBAR);
    let well = new(&minimum, RigidMotion::Held).unwrap();
    // A saddle is no well, and a well no saddle.
    assert!(new(&top, RigidMotion::Held).is_err());
    assert!(well.log_transition_state_rate(&minimum, 1.0).is_err());
    let soft = StationaryPoint {
        hessian: array![[0.0]],
        ..minimum.clone()
    };
    assert!(new(&soft, RigidMotion::Held).is_err());
    let lost = StationaryPoint {
        energy: f64::NAN,
        ..minimum.clone()
    };
    assert!(new(&lost, RigidMotion::Held).is_err());
    let wide = StationaryPoint {
        hessian: Array2::eye(2),
        ..minimum.clone()
    };
    assert!(new(&wide, RigidMotion::Held).is_err());
    assert!(MetastableWell::new(minimum.clone(), RigidMotion::Held, 0.0).is_err());
    // One atom has no coordinates across its translations.
    let atom = StationaryPoint {
        position: Array1::zeros(3),
        energy: 0.0,
        hessian: Array2::zeros((3, 3)),
    };
    let metric = MassMetric::atoms(array![1.0].view(), 3).unwrap();
    assert!(new(&atom, RigidMotion::Translation(metric)).is_err());
    for equivalent in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(well.clone().with_equivalent(equivalent).is_err());
    }
    for duration in [0.0, f64::NAN] {
        assert!(well.log_transition_state_rate(&top, duration).is_err());
    }
    let ring = |closure, duration| {
        let kind = ReferenceDiscretization::default();
        RingAction::new(array![[0.0]].view(), kind, duration, 40, closure).unwrap()
    };
    let try_rate = |ring: &RingAction, path: &[Array1<f64>]| {
        let points = ring.points(path).unwrap();
        let native: Vec<_> = points
            .iter()
            .map(|q| {
                let (energy, gradient) = Cubic.eval(q.view()).unwrap();
                PotentialEvaluation { energy, gradient }
            })
            .collect();
        well.ring_rate(ring, path, &native, &hessians(&points, &Cubic))
    };
    let half = ring(RingClosure::Reflected, PERIOD);
    let path: Vec<_> = times(&half).iter().map(|t| array![bounce(*t)]).collect();
    assert!(try_rate(&half, &path).is_ok());
    // A ring at rest has no phase. One on the slope has no unstable
    // direction, and one that lies on the barrier has several.
    assert!(try_rate(&half, &vec![array![0.0]; 40]).is_err());
    let low: Vec<_> = path.iter().map(|q| q * 0.1).collect();
    assert!(try_rate(&half, &low).is_err());
    let high: Vec<_> = path.iter().map(|q| q * 0.1 + 0.7).collect();
    assert!(try_rate(&half, &high).is_err());
    let closure = RingClosure::Image {
        twist: array![[1.0]],
        offset: array![0.0],
    };
    let image = ring(closure, PERIOD);
    assert!(try_rate(&image, &path).is_err());
    assert!(well.require_orbit(&image, &path, &[]).is_err());
    assert!(well.require_orbit(&half, &path, &[]).is_err());
    assert!(
        well.ring_rate(&half, &path, &[], &hessians(&path, &Cubic))
            .is_err()
    );
}
