//! Rates through ring polymers and over barriers against closed forms.

use std::f64::consts::PI;
use std::slice::from_ref;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, s};
use rginstanton::{
    MassMetric, MetastableWell, PathConstraints, PathSurface, PointSurface, PotentialEvaluation,
    ReferenceDiscretization, RigidMotion, RingAction, RingClosure, RingRate, RingSearchOptions,
    RingState, SaddleError, StationaryPoint, WeightedSurface, optimize_ring,
};

#[path = "common/molecule.rs"]
mod molecule;
#[path = "common/saddle.rs"]
mod saddle;
use molecule::{Molecule, moved};
use saddle::Saddle;

const HBAR: f64 = 0.05;
const PERIOD: f64 = 30.0;

/// `q^2 (1 - q) / 2`, whose bounce is `sech^2(t / 2)`.
struct Cubic;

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

/// Its rate at low temperature, `4 exp(-S / hbar) / sqrt(pi hbar)` with the
/// action `S = 8 / 15` of the bounce.
fn cubic_rate() -> f64 {
    4.0_f64.ln() - 0.5 * (PI * HBAR).ln() - 8.0 / (15.0 * HBAR)
}

fn bounce(t: f64) -> f64 {
    (0.5 * t).cosh().powi(-2)
}

/// Times of the stored nodes, with the top of the bounce at zero.
fn times(ring: &RingAction) -> Vec<f64> {
    let middle = match ring.closure() {
        RingClosure::Reflected => 0.0,
        _ => 0.5 * ring.nodes() as f64,
    };
    (0..ring.nodes())
        .map(|j| ring.step() * (j as f64 + 0.5 - middle))
        .collect()
}

fn flat(path: &[Array1<f64>]) -> Array1<f64> {
    path.iter().flatten().copied().collect()
}

/// The plane through `path` across its motion.
fn phase(path: &[Array1<f64>]) -> PathConstraints {
    let n = path.len();
    let velocity: Vec<_> = (0..n)
        .map(|j| &path[(j + 1) % n] - &path[(j + n - 1) % n])
        .collect();
    let velocity = flat(&velocity);
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let target = normal.t().dot(&flat(path));
    PathConstraints::new(normal, target).unwrap()
}

fn relaxed(
    ring: &RingAction,
    start: &[Array1<f64>],
    planes: Option<&PathConstraints>,
    surface: &impl PathSurface,
) -> RingState {
    let options = RingSearchOptions::default().with_force_tolerance(1e-11);
    let found = optimize_ring(ring, start, planes, surface, &options, |_| ()).unwrap();
    let residuals = &found.state.residuals;
    assert!(found.converged(), "{:?} {residuals:?}", found.status);
    found.state
}

fn hessians(points: &[Array1<f64>], surface: &impl PathSurface) -> Vec<Array2<f64>> {
    let rows: Vec<_> = points.iter().map(|q| q.view()).collect();
    let points = ndarray::stack(Axis(0), &rows).unwrap();
    surface.search_hessians(points.view()).unwrap()
}

fn stationary(position: Array1<f64>, surface: &impl PathSurface) -> StationaryPoint {
    let (energy, gradient) = surface.eval(position.view()).unwrap();
    assert!(gradient.iter().all(|g| g.abs() < 1e-13), "{gradient}");
    let hessian = hessians(from_ref(&position), surface).remove(0);
    StationaryPoint {
        position,
        energy,
        hessian,
    }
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
    let plane = whole.then(|| phase(&start));
    let state = relaxed(&ring, &start, plane.as_ref(), &surface);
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
        let errors = found.each_ref().map(|rate| rate.log_rate - cubic_rate());
        assert!((errors[1] / errors[2] - 4.0).abs() < 0.1, "{errors:?}");
        // Without the leading term the fourth power of the step is left.
        let limits = [
            (4.0 * errors[1] - errors[0]) / 3.0,
            (4.0 * errors[2] - errors[1]) / 3.0,
        ];
        assert!((limits[0] / limits[1] - 16.0).abs() < 0.5, "{limits:?}");
        assert!(limits[1].abs() < 5e-5, "{limits:?}");
    }
}

#[test]
fn half_a_ring_and_the_whole_one_have_one_rate() {
    for kind in [None, Some(ReferenceDiscretization::SymmetricResidual)] {
        // The whole ring begins in the well, where the phase does not move it.
        let [half, whole] = [false, true].map(|whole| cubic_ring(200, kind, whole));
        assert!((half.log_rate - whole.log_rate).abs() < 1e-12);
        assert!((half.phase_speed / whole.phase_speed - 1.0).abs() < 1e-13);
    }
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
        let error = found.log_rate - on_line.log_rate - expected;
        assert!(expected > 0.1 && error.abs() < 1e-10, "{error:e}");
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
    let normals = motion.orbit(&start).unwrap().directions;
    let target = normals.t().dot(&flat(&start));
    let planes = PathConstraints::new(normals, target).unwrap();
    let state = relaxed(&ring, &start, Some(&planes), &surface);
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
    assert!(try_rate(&ring(closure, PERIOD), &path).is_err());
    assert!(
        well.ring_rate(&half, &path, &[], &hessians(&path, &Cubic))
            .is_err()
    );
}
