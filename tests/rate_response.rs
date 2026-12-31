//! Response of the rate through a ring to its surface, against the rates on
//! changed surfaces.

use std::slice::from_ref;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array, s};
use rginstanton::{
    LearnedSurface, MassMetric, MetastableWell, PathSurface, PointSurface, PotentialEvaluation,
    RateResponse, ReferenceDiscretization, RigidMotion, RingAction, RingClosure, RingState,
    SaddleError, StationaryPoint, WeightedSurface, curvature_trace_gradients, exact_eigh,
};

#[path = "common/gaussian_process.rs"]
mod gaussian_process;
#[path = "common/molecule.rs"]
mod molecule;
#[path = "common/rings.rs"]
mod rings;
use gaussian_process::GaussianProcess;
use molecule::Molecule;
use rings::{
    Cubic, HBAR, PERIOD, bounce, hessians, planes, relaxed, relaxed_within, stationary,
    stationary_within, times,
};

/// A well that is left through a bent channel.
struct Channel {
    /// How much of [`Self::change`] is in the energy. It moves the minimum.
    mixed: f64,
}

/// An energy with its first two derivatives.
type Jet = (f64, Array1<f64>, Array2<f64>);

impl Channel {
    /// `x^2 (1 - x) / 2 + 2 y^2 + 0.3 x^2 y`.
    fn own(x: f64, y: f64) -> Jet {
        (
            0.5 * x * x * (1.0 - x) + 2.0 * y * y + 0.3 * x * x * y,
            array![x - 1.5 * x * x + 0.6 * x * y, 4.0 * y + 0.3 * x * x],
            array![[1.0 - 3.0 * x + 0.6 * y, 0.6 * x], [0.6 * x, 4.0]],
        )
    }

    /// `sin(1.3 x + 0.5 y) + 0.4 x y`.
    fn change(x: f64, y: f64) -> Jet {
        let (sin, cos) = (1.3 * x + 0.5 * y).sin_cos();
        (
            sin + 0.4 * x * y,
            array![1.3 * cos + 0.4 * y, 0.5 * cos + 0.4 * x],
            array![
                [-1.69 * sin, 0.4 - 0.65 * sin],
                [0.4 - 0.65 * sin, -0.25 * sin]
            ],
        )
    }

    fn all(&self, q: ArrayView1<'_, f64>) -> Jet {
        let (own, other) = (Self::own(q[0], q[1]), Self::change(q[0], q[1]));
        (
            own.0 + self.mixed * other.0,
            own.1 + other.1 * self.mixed,
            own.2 + other.2 * self.mixed,
        )
    }
}

impl PointSurface for Channel {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient, _) = self.all(q);
        Ok((energy, gradient))
    }
}

impl PathSurface for Channel {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows().into_iter().map(|q| self.all(q).2).collect())
    }
}

/// The minimum of the surface next to `q`, up to a gradient of `bound`.
fn minimum(mut q: Array1<f64>, surface: &impl PathSurface, bound: f64) -> StationaryPoint {
    for _ in 0..30 {
        let gradient = surface.eval(q.view()).unwrap().1;
        let hessian = hessians(from_ref(&q), surface).remove(0);
        let (values, vectors) = exact_eigh(hessian.view()).unwrap();
        q -= &vectors.dot(&(vectors.t().dot(&gradient) / values));
    }
    stationary_within(q, surface, bound)
}

fn log_rate(
    well: &MetastableWell,
    ring: &RingAction,
    state: &RingState,
    surface: &impl PathSurface,
) -> f64 {
    let hessians = hessians(&ring.points(&state.path).unwrap(), surface);
    let found = well.ring_rate(ring, &state.path, &state.native, &hessians);
    found.unwrap().mesh_log_rate
}

/// The gradients of `tr(W H)` without the error of the square of the step.
fn traces(
    surface: &impl PointSurface,
    points: ArrayView2<'_, f64>,
    weights: &[Array2<f64>],
) -> Result<Array2<f64>, SaddleError> {
    let at = |step| curvature_trace_gradients(surface, points, weights, step);
    Ok((at(2e-3)? * 4.0 - at(4e-3)?) / 3.0)
}

fn response(
    well: &MetastableWell,
    ring: &RingAction,
    state: &RingState,
    surface: &impl PathSurface,
) -> RateResponse {
    let hessians = hessians(&ring.points(&state.path).unwrap(), surface);
    well.ring_response(ring, &state.path, &hessians, |points, weights| {
        traces(surface, points, weights)
    })
    .unwrap()
}

/// What the surface `to` has at `points` more than the surface `from`.
fn difference(
    points: &Array2<f64>,
    from: &impl PathSurface,
    to: &impl PathSurface,
) -> (Vec<PotentialEvaluation>, Vec<Array2<f64>>) {
    let values = points.rows().into_iter().map(|q| {
        let (before, after) = (from.eval(q).unwrap(), to.eval(q).unwrap());
        PotentialEvaluation {
            energy: after.0 - before.0,
            gradient: after.1 - before.1,
        }
    });
    let [before, after] = [
        from.search_hessians(points.view()).unwrap(),
        to.search_hessians(points.view()).unwrap(),
    ];
    let bent = after.iter().zip(&before).map(|(a, b)| a - b);
    (values.collect(), bent.collect())
}

/// `values` in the order of a covariance.
fn channels(values: &[PotentialEvaluation]) -> Array1<f64> {
    let energies = values.iter().map(|value| value.energy);
    let coordinates = values[0].gradient.len();
    let slopes = (0..coordinates).flat_map(|c| values.iter().map(move |value| value.gradient[c]));
    energies.chain(slopes).collect()
}

/// The derivative of `f` at zero, with an error of the fourth power of `step`.
fn slope(f: impl Fn(f64) -> f64, step: f64) -> f64 {
    let across = |width: f64| f(width * step) - f(-width * step);
    (8.0 * across(1.0) - across(2.0)) / (12.0 * step)
}

/// The ring in the well `q^2 (1 - k q) / 2` is that of `k = 1` over `k`, on any
/// mesh. So the action of the ring goes as `k^-2` and the speed as `1 / k`,
/// and the determinants stay. The logarithm of the rate has the derivative
/// `2 S / hbar - 1`, of which the energies on the ring give the first term.
#[test]
fn a_scaled_well_has_the_response_of_its_action_and_its_speed() {
    let (minimum, free) = (stationary(array![0.0], &Cubic), array![[0.0]]);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    for (nodes, closure) in [(20, RingClosure::Reflected), (40, RingClosure::Periodic)] {
        let whole = closure == RingClosure::Periodic;
        let kind = ReferenceDiscretization::default();
        let ring = RingAction::new(free.view(), kind, 12.0, nodes, closure).unwrap();
        let start: Vec<_> = times(&ring).iter().map(|t| array![bounce(*t)]).collect();
        let phase = planes(&RigidMotion::Held, &start, whole);
        let state = relaxed(&ring, &start, phase.as_ref(), &Cubic);
        let found = response(&well, &ring, &state, &Cubic);
        assert_eq!(found.points.dim(), (nodes + 1, 1));
        let points = found.points.column(0);
        let still = PotentialEvaluation {
            energy: 0.0,
            gradient: array![0.0],
        };
        let change: Vec<_> = points
            .iter()
            .map(|q| PotentialEvaluation {
                energy: -0.5 * q.powi(3),
                gradient: array![-1.5 * q * q],
            })
            .collect();
        let level: Vec<_> = change
            .iter()
            .map(|value| PotentialEvaluation {
                energy: value.energy,
                ..still.clone()
            })
            .collect();
        let bent: Vec<_> = points.iter().map(|q| array![[-3.0 * q]]).collect();
        let action = 2.0 * state.evaluation.action / HBAR;
        let energies = found.change(&level, None).unwrap();
        let all = found.change(&change, Some(&bent)).unwrap();
        assert!((energies - action).abs() < 1e-12 * action);
        assert!((all - (action - 1.0)).abs() < 1e-10);
    }
}

#[test]
fn the_rate_on_a_changed_surface_follows_the_response() {
    let (free, bound) = (Array2::zeros((2, 2)), array![[1.0, 0.0], [0.0, 4.0]]);
    let base = 0.02;
    for (reference, kind) in [
        (&free, ReferenceDiscretization::SymmetricResidual),
        (&bound, ReferenceDiscretization::SymmetricResidual),
        (&bound, ReferenceDiscretization::FrequencyFittedKinetic),
    ] {
        for (nodes, closure) in [(50, RingClosure::Reflected), (100, RingClosure::Periodic)] {
            let whole = closure == RingClosure::Periodic;
            let ring = RingAction::new(reference.view(), kind, PERIOD, nodes, closure).unwrap();
            let start: Vec<_> = times(&ring)
                .iter()
                .map(|t| array![bounce(*t), 0.0])
                .collect();
            let at = |mixed: f64, start: &[Array1<f64>]| {
                let surface = Channel { mixed };
                let phase = planes(&RigidMotion::Held, start, whole);
                let state = relaxed(&ring, start, phase.as_ref(), &surface);
                let minimum = minimum(Array1::zeros(2), &surface, 1e-13);
                let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
                (surface, state, well)
            };
            let (surface, state, well) = at(base, &start);
            let found = response(&well, &ring, &state, &surface);
            let (values, bent) =
                difference(&found.points, &surface, &Channel { mixed: base + 1.0 });
            // The variance of a change along `values` alone.
            let along = channels(&values).insert_axis(Axis(1));
            let variance = found.variance(along.dot(&along.t()).view()).unwrap();
            let level = found.change(&values, None).unwrap();
            assert!((variance / level.powi(2) - 1.0).abs() < 1e-13);
            let found = found.change(&values, Some(&bent)).unwrap();
            let expected = slope(
                |step| {
                    let (surface, state, well) = at(base + step, &state.path);
                    log_rate(&well, &ring, &state, &surface)
                },
                5e-4,
            );
            assert!((found - expected).abs() < 1e-8, "{found} {expected}");
        }
    }
}

/// The ring moves, turns its phase and changes its moment of inertia; the
/// minimum moves and changes that of the well.
#[test]
fn the_rate_of_a_molecule_follows_the_response() {
    let metric = MassMetric::atoms(Molecule::masses().view(), 9).unwrap();
    let motion = RigidMotion::Molecule(metric.clone());
    let origin = Array1::zeros(9);
    let free = Array2::zeros((9, 9));
    let kind = ReferenceDiscretization::default();
    let base = 0.01;
    for (nodes, closure) in [(20, RingClosure::Reflected), (40, RingClosure::Periodic)] {
        let whole = closure == RingClosure::Periodic;
        let ring = RingAction::new(free.view(), kind, 8.0, nodes, closure).unwrap();
        let start: Vec<_> = times(&ring)
            .iter()
            .map(|t| Molecule::place(Molecule::at(bounce(2.3 * t))) * &metric.sqrt_vector())
            .collect();
        let at = |mixed: f64, start: &[Array1<f64>]| {
            let molecule = Molecule { mixed };
            let surface = WeightedSurface::new(&molecule, &metric, origin.view(), 0.0).unwrap();
            let kept = planes(&motion, start, whole);
            let state = relaxed(&ring, start, kept.as_ref(), &surface);
            let bottom = molecule.stationary(Molecule::WELL);
            let bottom = stationary(surface.coordinates(bottom.view()), &surface);
            let well = MetastableWell::new(bottom, motion.clone(), HBAR).unwrap();
            let rate = log_rate(&well, &ring, &state, &surface);
            (state, well, rate)
        };
        let (state, well, _) = at(base, &start);
        let [own, changed] = [base, base + 1.0].map(|mixed| Molecule { mixed });
        let own = WeightedSurface::new(&own, &metric, origin.view(), 0.0).unwrap();
        let changed = WeightedSurface::new(&changed, &metric, origin.view(), 0.0).unwrap();
        let found = response(&well, &ring, &state, &own);
        let (values, bent) = difference(&found.points, &own, &changed);
        let found = found.change(&values, Some(&bent)).unwrap();
        let expected = slope(|step| at(base + step, &state.path).2, 5e-4);
        assert!((found - expected).abs() < 1e-8, "{found} {expected}");
    }
}

/// A model that has learned `truth` at `count` points on both sides of the
/// channel.
fn learned(truth: &Channel, count: usize) -> GaussianProcess {
    let model = GaussianProcess::new(0.0, 1.0, 1.8, 1e-10);
    let points = Array2::from_shape_fn((count, 2), |(i, c)| {
        let x = -0.2 + 1.4 * i as f64 / (count - 1) as f64;
        let side = if i % 2 == 0 { 0.1 } else { -0.1 };
        [x, side - 0.075 * x * x][c]
    });
    let values = truth.eval_batch(points.view()).unwrap();
    model.learn(points.view(), &values, points.view()).unwrap();
    model
}

/// The values of the surface at the points of a ring on a model correct the
/// rate on the model. Its covariance tells the part of its energies and
/// gradients.
#[test]
fn a_rate_on_a_model_is_corrected_to_first_order() {
    let truth = Channel { mixed: 0.02 };
    let metric = MassMetric::coordinates(array![2.0, 0.5].view(), 2).unwrap();
    let origin = array![0.1, -0.2];
    let free = Array2::zeros((2, 2));
    let kind = ReferenceDiscretization::default();
    let ring = RingAction::new(free.view(), kind, 40.0, 60, RingClosure::Reflected).unwrap();
    let exact = WeightedSurface::new(&truth, &metric, origin.view(), 0.0).unwrap();
    let place = |q: [f64; 2]| exact.coordinates(array![q[0], q[1]].view());
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| place([bounce(t / 2.0_f64.sqrt()), 0.0]))
        .collect();
    let state = relaxed(&ring, &start, None, &exact);
    let bottom = minimum(place([0.0, 0.0]), &exact, 1e-13);
    let well = MetastableWell::new(bottom, RigidMotion::Held, HBAR).unwrap();
    let goal = log_rate(&well, &ring, &state, &exact);
    for count in 5..12 {
        let model = learned(&truth, count);
        let surface = WeightedSurface::new(&model, &metric, origin.view(), 0.0).unwrap();
        // The model is a sum over its data, and rounds as one.
        let state = relaxed_within(&ring, &state.path, None, &surface, 1e-8);
        let bottom = minimum(place([0.0, 0.0]), &surface, 1e-10);
        let well = MetastableWell::new(bottom, RigidMotion::Held, HBAR).unwrap();
        let error = goal - log_rate(&well, &ring, &state, &surface);
        let found = response(&well, &ring, &state, &surface);
        let (values, bent) = difference(&found.points, &surface, &exact);
        let level = found.change(&values, None).unwrap();
        let curved = found.change(&values, Some(&bent)).unwrap() - level;
        let left = error - level - curved;
        // With this amplitude of the model its data are most likely.
        let amplitude = model.misfit() / ((3 * count) as f64).sqrt();
        let covariance = surface.covariance(found.points.view()).unwrap().unwrap();
        let deviation = amplitude * found.variance(covariance.view()).unwrap().sqrt();
        assert!(left.abs() < 0.05 * (level.abs() + curved.abs()));
        assert!(level.abs() < 3.0 * deviation);
    }
}

/// The rows of the gradients are the derivatives of those of the energies, in
/// the coordinates of the surface.
#[test]
fn the_covariance_of_a_model_differentiates_in_weighted_coordinates() {
    let model = learned(&Channel { mixed: 0.0 }, 5);
    let metric = MassMetric::coordinates(array![2.0, 0.5].view(), 2).unwrap();
    let surface = WeightedSurface::new(&model, &metric, array![0.1, -0.2].view(), 0.3).unwrap();
    let step = 1e-3;
    let place = [[0.3, 0.5], [1.4, 0.2]];
    let mut points = place.to_vec();
    for c in 0..2 {
        for width in [step, -step, 2.0 * step, -2.0 * step] {
            let mut moved = place[0];
            moved[c] += width;
            points.push(moved);
        }
    }
    let n = points.len();
    let points = Array2::from_shape_fn((n, 2), |(p, c)| points[p][c]);
    let covariance = surface.covariance(points.view()).unwrap().unwrap();
    let variance = surface.variances(points.view()).unwrap().unwrap();
    for p in 0..n {
        assert!((covariance[(p, p)] - variance.energies[p]).abs() < 1e-15);
        for c in 0..2 {
            let own = covariance[((1 + c) * n + p, (1 + c) * n + p)];
            assert!((own - variance.gradients[(p, c)]).abs() < 1e-15);
        }
    }
    for other in (0..3).map(|datum| datum * n + 1) {
        for c in 0..2 {
            let near = |k: usize| covariance[(2 + 4 * c + k, other)];
            let slope = (8.0 * (near(0) - near(1)) - (near(2) - near(3))) / (12.0 * step);
            let exact = covariance[((1 + c) * n, other)];
            assert!((slope - exact).abs() < 1e-11);
        }
    }
}

/// `(a . q)^4 / 24`, whose Hessian is `(a . q)^2 a a^T / 2`.
struct Quartic(Array1<f64>);

impl PointSurface for Quartic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let along = self.0.dot(&q);
        Ok((along.powi(4) / 24.0, &self.0 * (along.powi(3) / 6.0)))
    }

    fn eval_batch(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        // Two points, and the two sides of five directions with a weight.
        assert_eq!(points.nrows(), 2 + 2 * 5);
        points.rows().into_iter().map(|q| self.eval(q)).collect()
    }
}

#[test]
fn a_trace_of_a_quartic_has_its_closed_gradient() {
    let quartic = Quartic(array![0.7, -1.1, 0.4]);
    let points = array![[0.3, 0.2, -0.5], [-0.6, 0.9, 0.1]];
    let weights = [
        array![[2.0, 0.3, 0.0], [0.3, -1.0, 0.2], [0.0, 0.2, 0.5]],
        array![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -2.0]],
    ];
    for step in [1e-1, 1e-2] {
        let found = curvature_trace_gradients(&quartic, points.view(), &weights, step).unwrap();
        for (p, weight) in weights.iter().enumerate() {
            let a = &quartic.0;
            let exact = a * (a.dot(&weight.dot(a)) * a.dot(&points.row(p)));
            let error = &found.row(p) - &exact;
            assert!(error.iter().all(|v| v.abs() < 1e-11), "{error}");
        }
    }
    let ask = |weights: &[Array2<f64>], step| {
        curvature_trace_gradients(&quartic, points.view(), weights, step)
    };
    assert!(ask(&weights[..1], 1e-2).is_err());
    assert!(ask(&[Array2::eye(3), Array2::eye(2)], 1e-2).is_err());
    let skew = array![[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(ask(&[Array2::eye(3), skew], 1e-2).is_err());
    for step in [0.0, -1e-3, 1e-7, 1e-17, f64::NAN, f64::INFINITY] {
        assert!(ask(&weights, step).is_err());
    }
}

#[test]
fn unusable_changes_of_a_rate_are_refused() {
    let minimum = stationary(array![0.0], &Cubic);
    let well = MetastableWell::new(minimum, RigidMotion::Held, HBAR).unwrap();
    let kind = ReferenceDiscretization::default();
    let free = array![[0.0]];
    let ring = RingAction::new(free.view(), kind, 12.0, 10, RingClosure::Reflected).unwrap();
    let start: Vec<_> = times(&ring).iter().map(|t| array![bounce(*t)]).collect();
    let state = relaxed(&ring, &start, None, &Cubic);
    let found = response(&well, &ring, &state, &Cubic);
    let value = |energy: f64, coordinates| PotentialEvaluation {
        energy,
        gradient: Array1::zeros(coordinates),
    };
    let values = vec![value(1.0, 1); 11];
    // A constant changes nothing.
    assert!(found.change(&values, None).unwrap().abs() < 1e-10);
    assert!(found.change(&values[1..], None).is_err());
    assert!(found.change(&vec![value(1.0, 2); 11], None).is_err());
    assert!(found.change(&vec![value(f64::NAN, 1); 11], None).is_err());
    let bent = vec![Array2::zeros((1, 1)); 11];
    assert!(found.change(&values, Some(&bent)).is_ok());
    assert!(found.change(&values, Some(&bent[1..])).is_err());
    let wide = vec![Array2::zeros((2, 2)); 11];
    assert!(found.change(&values, Some(&wide)).is_err());

    let channels = found.channels();
    assert_eq!(channels.slice(s![..11]), found.energies);
    assert_eq!(channels.slice(s![11..]), found.gradients.column(0));
    let covariance = Array2::<f64>::eye(22);
    let variance = found.variance(covariance.view()).unwrap();
    assert!((variance / channels.dot(&channels) - 1.0).abs() < 1e-14);
    assert!(found.variance(covariance.slice(s![1.., 1..])).is_err());
    assert!(found.variance((-&covariance).view()).is_err());
    assert!(found.variance((&covariance * f64::NAN).view()).is_err());

    let hessians = hessians(&state.path, &Cubic);
    let respond = |hessians: &[Array2<f64>], traces: Result<Array2<f64>, SaddleError>| {
        well.ring_response(&ring, &state.path, hessians, |_, _| traces)
    };
    let zeros = Array2::zeros((11, 1));
    assert!(respond(&hessians, Ok(zeros.clone())).is_ok());
    assert!(respond(&hessians, Ok(Array2::zeros((10, 1)))).is_err());
    assert!(respond(&hessians, Ok(&zeros * f64::NAN)).is_err());
    let failed = Err(SaddleError::Surface("lost".into()));
    assert!(matches!(
        respond(&hessians, failed),
        Err(SaddleError::Surface(_))
    ));
    // Without an unstable direction there is no rate to respond.
    let stiff = vec![Array2::eye(1); 10];
    assert!(respond(&stiff, Ok(zeros)).is_err());
}
