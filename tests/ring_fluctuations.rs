//! Fluctuations, moves and widths of stationary rings, against closed forms
//! and against the spectrum of the whole operator.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, concatenate, s};
use rginstanton::{
    CyclicChain, MassMetric, PathConstraints, PathSurface, PointSurface, ReferenceDiscretization,
    RigidMotion, RingAction, RingClosure, RingFluctuations, RingState, SaddleError,
    WeightedSurface, exact_eigh,
};

#[path = "common/molecule.rs"]
mod molecule;
#[path = "common/rings.rs"]
mod rings;
use molecule::{Molecule, moved};
use rings::{Cubic, HBAR, PERIOD, bounce, flat, hessians, relaxed, times};

/// The cubic well with a harmonic coordinate of the frequency 2 across it.
struct Channel;

impl PointSurface for Channel {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, slope) = Cubic.eval(q.slice(s![..1]))?;
        Ok((energy + 2.0 * q[1] * q[1], array![slope[0], 4.0 * q[1]]))
    }
}

impl PathSurface for Channel {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.column(0)
            .iter()
            .map(|q| array![[1.0 - 3.0 * q, 0.0], [0.0, 4.0]])
            .collect())
    }
}

/// A ring at rest on the channel, and the fluctuations about it.
fn channel(links: usize) -> (RingAction, RingState, RingFluctuations) {
    let free = Array2::zeros((2, 2));
    let kind = ReferenceDiscretization::default();
    let closure = RingClosure::Reflected;
    let ring = RingAction::new(free.view(), kind, PERIOD, links / 2, closure).unwrap();
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| array![bounce(*t), 0.0])
        .collect();
    let state = relaxed(&ring, &start, None, &Channel);
    let hessians = hessians(&state.path, &Channel);
    let about = RingFluctuations::new(&ring, &state.path, &hessians, &RigidMotion::Held).unwrap();
    (ring, state, about)
}

/// The errors on three meshes fall with the square of the step. The value
/// without that term, which has an error of the fourth power, comes back.
fn without_step(errors: [f64; 3]) -> f64 {
    let ratio = (errors[0] - errors[1]) / (errors[1] - errors[2]);
    assert!((ratio - 4.0).abs() < 0.1, "{errors:?}");
    (4.0 * errors[2] - errors[1]) / 3.0
}

/// The bounce `sech^2(t / 2)` of the duration `T` has the mean `4 / T` and
/// the mean square `8 / 3 T`.
///
/// Its fluctuations have the bound states `-5 / 4`, `0` and `3 / 4`, and with
/// `mu = 2 sqrt(1 + s)` the determinant of `K + s` is that of the oscillator
/// times `(mu - k) / (mu + k)` for `k = 1, 2, 3`. The derivative of its
/// logarithm at zero is the trace of the inverse. Without the terms of the
/// first two states it leaves `T coth(T / 2) / 2 - 7 / 30`.
#[test]
fn the_widths_of_a_bounce_have_their_closed_form() {
    let spreads = [300, 600, 1200].map(|links| channel(links).2.spread(HBAR).unwrap());
    let own = 0.5 / (0.5 * PERIOD).tanh() - 7.0 / (30.0 * PERIOD);
    let mean = 4.0 / PERIOD;
    let exact = [
        mean,
        (8.0 / (3.0 * PERIOD) - mean * mean).sqrt(),
        (HBAR * own).sqrt(),
    ];
    let error = |value: usize| {
        spreads.each_ref().map(|spread| {
            [&spread.centroid, &spread.orbit, &spread.thermal][value][0] - exact[value]
        })
    };
    for value in 0..3 {
        let left = without_step(error(value));
        assert!(left.abs() < 1e-7, "{value}: {left:e}");
    }
    for (spread, links) in spreads.iter().zip([300.0, 600.0, 1200.0]) {
        // Across the channel is an oscillator on free links.
        assert_eq!((spread.centroid[1], spread.orbit[1]), (0.0, 0.0));
        let h = PERIOD / links;
        let phase = links * h.asinh();
        let width = HBAR / (2.0 * 2.0 * h.hypot(1.0) * (0.5 * phase).tanh());
        assert!((spread.thermal[1] / width.sqrt() - 1.0).abs() < 1e-12);
        let total = spread.total();
        assert_eq!(total[0], spread.orbit[0].hypot(spread.thermal[0]));
        assert_eq!(total[1], spread.thermal[1]);
    }
}

/// The well `q^2 (1 - k q) / 2` has the bounce `sech^2(t / 2) / k` and its
/// action `8 / 15 k^2`. The energy at rest is linear in `k`, so all of the
/// second order `8 (k - 1)^2 / 5` comes from the move, which is mostly along
/// the unstable direction.
#[test]
fn a_force_moves_a_bounce_as_the_changed_well_does() {
    let mut actions = Vec::new();
    let mut tops = Vec::new();
    for links in [300, 600, 1200] {
        let (ring, state, about) = channel(links);
        let force: Vec<_> = state
            .path
            .iter()
            .map(|q| array![-1.5 * q[0] * q[0], 0.0])
            .collect();
        let shift = about.shift(&force).unwrap();
        actions.push(shift.action - 1.6);
        tops.push(shift.path[0][0] + bounce(times(&ring)[0]));
        for (moved, t) in shift.path.iter().zip(times(&ring)) {
            assert!((moved[0] + bounce(t)).abs() < 5e-3, "{t}: {moved}");
            assert_eq!(moved[1], 0.0);
        }
    }
    let left = without_step([actions[0], actions[1], actions[2]]);
    assert!(left.abs() < 1e-6, "{left:e}");
    let left = without_step([tops[0], tops[1], tops[2]]);
    assert!(left.abs() < 1e-6, "{left:e}");
}

const TIME: f64 = 8.0;

/// A ring of the molecule at rest on the surface with `mixed` of its change,
/// on the planes that hold its place.
struct Turning {
    ring: RingAction,
    motion: RigidMotion,
    planes: PathConstraints,
    state: RingState,
}

fn with_surface<T>(mixed: f64, task: impl FnOnce(&WeightedSurface<'_, Molecule>) -> T) -> T {
    let metric = MassMetric::atoms(Molecule::masses().view(), 9).unwrap();
    let molecule = Molecule { mixed };
    task(&WeightedSurface::new(&molecule, &metric, Array1::zeros(9).view(), 0.0).unwrap())
}

impl Turning {
    fn new(nodes: usize) -> Self {
        let metric = MassMetric::atoms(Molecule::masses().view(), 9).unwrap();
        let motion = RigidMotion::Molecule(metric);
        let free = Array2::zeros((9, 9));
        let kind = ReferenceDiscretization::default();
        let ring = RingAction::new(free.view(), kind, TIME, nodes, RingClosure::Reflected).unwrap();
        let state = with_surface(0.0, |surface| {
            let start: Vec<_> = times(&ring)
                .iter()
                .map(|t| Molecule::place(Molecule::at(bounce(2.3 * t))))
                .map(|x| moved(x.view(), [0.4, -1.1, 2.3], [2.0, -3.0, 1.0]))
                .map(|x| surface.coordinates(x.view()))
                .collect();
            relaxed(&ring, &start, Some(&held(&motion, &start)), surface)
        });
        let planes = held(&motion, &state.path);
        Self {
            ring,
            motion,
            planes,
            state,
        }
    }

    fn about(&self) -> RingFluctuations {
        let hessians = with_surface(0.0, |surface| hessians(&self.state.path, surface));
        RingFluctuations::new(&self.ring, &self.state.path, &hessians, &self.motion).unwrap()
    }

    /// The gradients of [`Molecule::change`] on the ring.
    fn forces(&self) -> Vec<Array1<f64>> {
        let at = |mixed| {
            with_surface(mixed, |surface| {
                self.state
                    .path
                    .iter()
                    .map(|q| surface.eval(q.view()).unwrap().1)
                    .collect::<Vec<_>>()
            })
        };
        at(1.0).iter().zip(at(0.0)).map(|(a, b)| a - &b).collect()
    }

    /// The operator of the ring with its planes at the top of the spectrum,
    /// and the number of the planes.
    fn spectrum(&self) -> (Array1<f64>, Array2<f64>, usize) {
        let nodes = self.ring.ring(&self.state.path).unwrap();
        let n = nodes.len();
        let hessians = with_surface(0.0, |surface| hessians(&self.state.path, surface));
        let links = self.ring.fluctuation_links(&hessians).unwrap();
        let chain = CyclicChain::new(&links, None, None).unwrap();
        let operator = chain.apply(Array2::eye(9 * n).view()).unwrap();
        let rigid = self.motion.orbit(&nodes).unwrap().directions;
        let along: Vec<_> = (0..n)
            .map(|j| &nodes[(j + 1) % n] - &nodes[(j + n - 1) % n])
            .collect();
        let mut along = flat(&along);
        for _ in 0..2 {
            along -= &rigid.dot(&rigid.t().dot(&along));
        }
        along /= along.dot(&along).sqrt();
        let planes = concatenate![Axis(1), rigid, along.insert_axis(Axis(1))];
        let projector = planes.dot(&planes.t());
        let across = Array2::eye(9 * n) - &projector;
        let top = 1e3 / self.ring.step();
        let held = across.dot(&operator).dot(&across) + projector * top;
        let (values, vectors) = exact_eigh(held.view()).unwrap();
        (values, vectors, planes.ncols())
    }
}

/// Planes that hold the place of a stored path of the molecule.
fn held(motion: &RigidMotion, path: &[Array1<f64>]) -> PathConstraints {
    let normals = motion.orbit(path).unwrap().directions;
    let target = normals.t().dot(&flat(path));
    PathConstraints::new(normals, target).unwrap()
}

#[test]
fn all_answers_are_those_of_the_spectrum() {
    let turning = Turning::new(12);
    let about = turning.about();
    let (values, vectors, planes) = turning.spectrum();
    let (total, h) = (values.len(), turning.ring.step());
    let free = total - planes;
    assert!(values[0] < 0.0 && values[1] > 0.0 && values[free] > 2.0 * values[free - 1]);

    let unstable = about.unstable_mode().unwrap();
    assert!((unstable.curvature * h / values[0] - 1.0).abs() < 1e-10);
    let overlap = vectors.column(0).dot(&unstable.direction).abs();
    assert!((overlap - 1.0).abs() < 1e-12, "{overlap}");
    let length = unstable.direction.dot(&unstable.direction);
    assert!((length - 1.0).abs() < 1e-12);

    let forces = turning.forces();
    let whole = flat(&turning.ring.ring(&forces).unwrap());
    let mut expected = Array1::<f64>::zeros(total);
    for k in 0..free {
        let mode = vectors.column(k);
        expected.scaled_add(-h * mode.dot(&whole) / values[k], &mode);
    }
    let shift = about.shift(&forces).unwrap();
    let found = flat(&shift.path);
    let error = &found - &expected.slice(s![..found.len()]);
    let size = found.dot(&found).sqrt();
    assert!(error.dot(&error).sqrt() < 1e-9 * size, "{size}");
    let action = 0.5 * h * whole.dot(&expected);
    assert!((shift.action / action - 1.0).abs() < 1e-9);

    let spread = about.spread(HBAR).unwrap();
    let nodes = turning.ring.links() as f64;
    let mut expected = Array1::<f64>::zeros(9);
    for k in 1..free {
        for (i, v) in vectors.column(k).iter().enumerate() {
            expected[i % 9] += HBAR * v * v / values[k] / nodes;
        }
    }
    let error = &spread.thermal - &expected.mapv(f64::sqrt);
    assert!(error.iter().all(|v| v.abs() < 1e-10), "{error}");
}

/// The ring at rest on the changed surface, against the first step to it.
#[test]
fn a_changed_surface_moves_a_molecule_by_its_shift() {
    let turning = Turning::new(20);
    let shift = turning.about().shift(&turning.forces()).unwrap();
    let base = &turning.state.path;
    let at = |mixed: f64| {
        with_surface(mixed, |surface| {
            let state = relaxed(&turning.ring, base, Some(&turning.planes), surface);
            let points = turning.ring.points(base).unwrap();
            let native: Vec<_> = points
                .iter()
                .map(|q| surface.eval(q.view()).unwrap())
                .map(|(energy, gradient)| rginstanton::PotentialEvaluation { energy, gradient })
                .collect();
            let before = turning.ring.evaluate(base, &native).unwrap().action;
            (flat(&state.path), state.evaluation.action - before)
        })
    };
    let step = 1e-3;
    let [far_up, up, down, far_down] = [2.0, 1.0, -1.0, -2.0].map(|width| at(width * step));
    let slope = ((&up.0 - &down.0) * 8.0 - (&far_up.0 - &far_down.0)) / (12.0 * step);
    let found = flat(&shift.path);
    let error = &found - &slope;
    let size = found.dot(&found).sqrt();
    assert!(error.dot(&error).sqrt() < 1e-7 * size, "{error}");
    let near = (up.1 + down.1) / (2.0 * step * step);
    let far = (far_up.1 + far_down.1) / (8.0 * step * step);
    let second = (4.0 * near - far) / 3.0;
    assert!((shift.action / second - 1.0).abs() < 1e-6, "{second}");
}

/// A surface with the error `a f + b g`, where `a` and `b` are independent
/// and of the variance one, moves the ring by the sum of the squares.
#[test]
fn the_width_of_the_shift_is_that_of_random_forces() {
    let turning = Turning::new(12);
    let about = turning.about();
    let first = turning.forces();
    let second: Vec<_> = (0..12)
        .map(|j| Array1::from_shape_fn(9, |c| (1.3 * j as f64 + 0.7 * c as f64).sin()))
        .collect();
    let mut errors = Array2::<f64>::zeros((12 * 10, 2));
    let mut squares = Array1::<f64>::zeros(9);
    for (k, forces) in [&first, &second].into_iter().enumerate() {
        for (j, force) in forces.iter().enumerate() {
            // The energies come first. They move nothing.
            errors[(j, k)] = 3.0 + j as f64;
            for c in 0..9 {
                errors[(12 * (1 + c) + j, k)] = force[c];
            }
        }
        for moved in about.shift(forces).unwrap().path {
            squares += &(&moved * &moved / 12.0);
        }
    }
    let covariance = errors.dot(&errors.t());
    let width = about.shift_width(covariance.view()).unwrap();
    let error = &width - &squares.mapv(f64::sqrt);
    assert!(error.iter().all(|v| v.abs() < 1e-12), "{error}");
}

#[test]
fn unusable_rings_and_errors_are_refused() {
    let (ring, state, about) = channel(20);
    let hessians = hessians(&state.path, &Channel);
    let new = |ring: &RingAction, path: &[Array1<f64>], hessians: &[Array2<f64>]| {
        RingFluctuations::new(ring, path, hessians, &RigidMotion::Held)
    };
    assert!(new(&ring, &state.path, &hessians[1..]).is_err());
    assert!(new(&ring, &state.path[1..], &hessians).is_err());
    // At rest in the well there is no phase.
    let well = vec![Array1::zeros(2); 10];
    assert!(new(&ring, &well, &hessians).is_err());
    let closure = RingClosure::Image {
        twist: Array2::eye(2),
        offset: array![1.0, 0.0],
    };
    let kind = ReferenceDiscretization::default();
    let open = RingAction::new(Array2::zeros((2, 2)).view(), kind, 1.0, 10, closure).unwrap();
    let points = [hessians.clone(), vec![Array2::eye(2)]].concat();
    assert!(new(&open, &state.path, &points).is_err());

    let forces = vec![Array1::zeros(2); 10];
    assert!(about.shift(&forces[1..]).is_err());
    assert!(about.shift(&vec![Array1::zeros(3); 10]).is_err());
    assert!(about.shift(&vec![array![f64::NAN, 0.0]; 10]).is_err());
    assert_eq!(about.shift(&forces).unwrap().action, 0.0);
    assert!(about.spread(0.0).is_err());
    let covariance = Array2::<f64>::eye(30);
    assert!(about.shift_width(covariance.view()).is_ok());
    assert!(about.shift_width(covariance.slice(s![1.., 1..])).is_err());
    assert!(about.shift_width((-&covariance).view()).is_err());
    assert!(about.shift_width((&covariance * f64::NAN).view()).is_err());

    // In a well the ring has no direction in which it falls.
    let stiff = vec![Array2::eye(2); 10];
    let bound = new(&ring, &state.path, &stiff).unwrap();
    assert!(bound.unstable_mode().is_err() && bound.spread(HBAR).is_err());
}
