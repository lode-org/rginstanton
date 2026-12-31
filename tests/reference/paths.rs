//! Closed paths on equal time steps: the Newton equations on constraint planes,
//! actions, searches and the amplitude of a small orbit.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rginstanton::{
    CalibratedModel, CyclicChain, GaussianSegment, LearnedSurface, MassMetric, ModelledSurface,
    PathConstraints, PathSurface, PointSurface, PotentialEvaluation, ReferenceDiscretization,
    RingAction, RingAmplitudeOptions, RingClosure, RingEvaluation, RingSearchOptions, RingState,
    SaddleError, WeightedSurface, optimize_ring, optimize_ring_amplitude,
};

use crate::gaussian_process::GaussianProcess;
use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("paths.txt"))
}

/// Wells of depth 1 at `x = -1` and `x = 1`, a stiff mode `y` that follows
/// `x / 4` and a third coordinate without forces:
/// `V = x^4 - 2 x^2 + 2 (y - x / 4)^2`.
struct Valley {
    /// Whether the steps know only the curvature of the saddle point.
    fixed: bool,
}

impl PointSurface for Valley {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let x = q[0];
        let mut energy = x * x * (x * x - 2.0);
        let mut gradient = Array1::zeros(q.len());
        gradient[0] = 4.0 * x * (x * x - 1.0);
        if q.len() > 1 {
            let y = q[1] - 0.25 * x;
            energy += 2.0 * y * y;
            gradient[0] -= y;
            gradient[1] = 4.0 * y;
        }
        Ok((energy, gradient))
    }
}

impl PathSurface for Valley {
    fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let d = q.ncols();
        let hessian = |x: f64| {
            let mut out = Array2::zeros((d, d));
            out[(0, 0)] = 12.0 * x * x - 4.0;
            if d > 1 {
                out[(0, 0)] += 0.25;
                out[(0, 1)] = -1.0;
                out[(1, 0)] = -1.0;
                out[(1, 1)] = 4.0;
            }
            out
        };
        let across = q.column(0);
        Ok(across
            .iter()
            .map(|&x| hessian(if self.fixed { 0.0 } else { x }))
            .collect())
    }
}

fn ring(values: &Reference, key: &str, nodes: usize, d: usize, closure: RingClosure) -> RingAction {
    let free = Array2::zeros((d, d));
    let duration = values.number(&format!("{key}.duration"));
    RingAction::new(
        free.view(),
        ReferenceDiscretization::default(),
        duration,
        nodes,
        closure,
    )
    .unwrap()
}

fn planes(values: &Reference, key: &str) -> PathConstraints {
    let normals = values.matrix(&format!("{key}.normals"));
    PathConstraints::new(normals, values.vector(&format!("{key}.target"))).unwrap()
}

/// The action of any path and the surface at its points.
fn evaluate(
    ring: &RingAction,
    path: &[Array1<f64>],
    surface: &impl PointSurface,
) -> (RingEvaluation, Vec<PotentialEvaluation>) {
    let points = ring.points(path).unwrap();
    let native: Vec<_> = points
        .iter()
        .map(|q| surface.eval(q.view()).unwrap())
        .map(|(energy, gradient)| PotentialEvaluation { energy, gradient })
        .collect();
    (ring.evaluate(path, &native).unwrap(), native)
}

fn per_time(ring: &RingAction, gradient: &[Array1<f64>]) -> Vec<f64> {
    let entries = gradient.iter().flatten();
    entries.map(|g| g / ring.step()).collect()
}

#[test]
fn newton_equations_on_constraint_planes() {
    let values = values();
    let mut unit = Unit::new("TwistedConstraintNewton", &values, 1e-12);
    let twist = values.matrix("constraints.twist");
    for name in ["one", "two", "six", "free"] {
        let value = |what: &str| values.matrix(&format!("constraints.{name}.{what}"));
        let coupling = match name {
            "free" => Array2::eye(3) * 2.3,
            _ => values.matrix("constraints.coupling"),
        };
        let links: Vec<_> = value("diagonal")
            .axis_chunks_iter(Axis(0), 3)
            .map(|own| GaussianSegment {
                a: own.to_owned(),
                l: coupling.clone(),
                log_det_l: 0.0,
                duration: 1.0,
                minimum_caustic_distance: f64::INFINITY,
                right_a: Some(Array2::zeros((3, 3))),
            })
            .collect();
        let normals = value("normals");
        let chain = CyclicChain::new(&links, Some(twist.view()), Some(normals.view())).unwrap();
        // Move to the planes first, and then along them.
        let shift = normals.dot(&value("correction"));
        let gradient: Array1<f64> = value("gradient").into_iter().collect();
        let sources = -gradient.insert_axis(Axis(1)) - chain.apply(shift.view()).unwrap();
        let step = chain.solve(sources.view()).unwrap();
        unit.check(
            &format!("constraints.{name}.displacement"),
            &(step.values + shift),
        );
        unit.check(
            &format!("constraints.{name}.multipliers"),
            &step.multipliers,
        );
    }
}

#[test]
fn ring_actions() {
    let values = values();
    let mut unit = Unit::new("PotentialPath, actions and links", &values, 1e-13);
    let metric = MassMetric::coordinates(values.vector("action.masses").view(), 2).unwrap();
    let origin = values.vector("action.origin");
    let closure = RingClosure::image(
        &metric,
        origin.view(),
        values.matrix("action.linear").view(),
        values.vector("action.translation").view(),
    )
    .unwrap();
    let RingClosure::Image { twist, offset } = &closure else {
        panic!("an image was asked for")
    };
    unit.check("action.twist", twist);
    unit.check("action.offset", offset);
    let valley = Valley { fixed: false };
    let surface = WeightedSurface::new(&valley, &metric, origin.view(), 0.0).unwrap();
    let path = values.rows("action.path");
    for (name, kind) in [
        ("free", ReferenceDiscretization::SymmetricResidual),
        ("stable", ReferenceDiscretization::SymmetricResidual),
        ("fitted", ReferenceDiscretization::FrequencyFittedKinetic),
    ] {
        let key = format!("action.{name}");
        let curvature = match name {
            "free" => Array2::zeros((2, 2)),
            _ => values.matrix(&format!("{key}.curvature")),
        };
        let duration = values.number("action.duration");
        let ring = RingAction::new(curvature.view(), kind, duration, 3, closure.clone())
            .and_then(|ring| ring.with_energy_shift(values.number("action.energy_shift")))
            .unwrap();
        let (found, native) = evaluate(&ring, &path, &surface);
        unit.number(&format!("{key}.action"), found.action);
        unit.check(
            &format!("{key}.gradient"),
            &per_time(&ring, &found.gradient),
        );
        let energies: Vec<_> = native.iter().map(|value| value.energy).collect();
        unit.check(&format!("{key}.energies"), &energies);
        let points = ring.points(&path).unwrap();
        let points = Array2::from_shape_fn((4, 2), |(j, a)| points[j][a]);
        let hessians = surface.search_hessians(points.view()).unwrap();
        for (j, link) in ring
            .fluctuation_links(&hessians)
            .unwrap()
            .iter()
            .enumerate()
        {
            let at = format!("{key}.link.{j}");
            unit.check(&format!("{at}.a"), &link.a);
            unit.check(&format!("{at}.right_a"), link.right_endpoint());
            unit.check(&format!("{at}.l"), &link.l);
            unit.logarithm(&format!("{at}.log_det_l"), link.log_det_l);
        }
    }
}

/// Search with this crate and compare the path that both searches end on.
fn check_search(
    unit: &mut Unit<'_>,
    key: &str,
    ring: &RingAction,
    planes: Option<&PathConstraints>,
    surface: &impl PathSurface,
    options: RingSearchOptions,
) -> RingState {
    let start = unit.values().rows(&format!("{key}.start"));
    let options = options.with_force_tolerance(1e-11).with_maximum_nodes(0);
    let found = optimize_ring(ring, &start, planes, surface, &options, |_| ()).unwrap();
    assert!(found.converged(), "{key}: {:?}", found.status);
    assert!(unit.values().number(&format!("{key}.force")) <= 1e-11);
    unit.check(&format!("{key}.path"), found.state.path.iter().flatten());
    unit.number(&format!("{key}.action"), found.state.evaluation.action);
    found.state
}

/// The ring of a path from one well to the other, which closes on its mirror
/// image.
fn mirrored(values: &Reference, key: &str) -> RingAction {
    let closure = RingClosure::Image {
        twist: -Array2::<f64>::eye(2),
        offset: Array1::zeros(2),
    };
    let ring = ring(values, key, 24, 2, closure);
    ring.with_energy_shift(-1.0).unwrap()
}

#[test]
fn path_from_well_to_well() {
    let values = values();
    let mut unit = Unit::new("PotentialPath, search", &values, 1e-10);
    let ring = mirrored(&values, "kink");
    let options = RingSearchOptions::default().with_maximum_step(0.3);
    let planes = planes(&values, "kink");
    let valley = Valley { fixed: false };
    check_search(&mut unit, "kink", &ring, Some(&planes), &valley, options);
}

/// Forces of the valley, and the curvature of a process that learns them.
#[test]
fn a_path_with_the_curvature_of_a_model() {
    let values = values();
    let mut unit = Unit::new("NativeGPPath, search", &values, 1e-9);
    let metric = MassMetric::coordinates(values.vector("learned.masses").view(), 2).unwrap();
    let valley = Valley { fixed: false };
    let origin = Array1::zeros(2);
    let weighted = WeightedSurface::new(&valley, &metric, origin.view(), 0.0).unwrap();
    let controls = values.vector("process.controls");
    let process = GaussianProcess::new(0.0, controls[0], controls[1], controls[2]);
    let surface = ModelledSurface::new(&weighted, &process);
    let ring = mirrored(&values, "learned");
    let options = RingSearchOptions::default().with_maximum_step(0.3);
    let planes = planes(&values, "learned");
    let state = check_search(
        &mut unit,
        "learned",
        &ring,
        Some(&planes),
        &surface,
        options,
    );
    let theirs = values.vector("learned.counts")[0];
    let ours = state.counts.evaluations;
    println!("learned: {ours} evaluations, GPRidge {theirs}");
}

/// A process that knows six points of the valley, with the Hessian of its
/// saddle point.
#[test]
fn a_model_calibrated_at_the_saddle_point() {
    let values = values();
    let mut unit = Unit::new("NativeGPPath, calibrated model", &values, 1e-9);
    let metric = MassMetric::coordinates(values.vector("learned.masses").view(), 2).unwrap();
    let origin = values.vector("calibrated.origin");
    let valley = Valley { fixed: false };
    let surface = WeightedSurface::new(&valley, &metric, origin.view(), 0.0).unwrap();
    let weighted = |key: &str| {
        let points = values.rows(key);
        let points: Vec<_> = points
            .iter()
            .map(|x| surface.coordinates(x.view()))
            .collect();
        Array2::from_shape_fn((points.len(), 2), |(j, a)| points[j][a])
    };
    let controls = values.vector("process.controls");
    let noise = values.number("calibrated.noise");
    let process = GaussianProcess::new(0.0, controls[0], controls[1], noise);
    let known = weighted("calibrated.known");
    let lessons = surface.eval_batch(known.view()).unwrap();
    process.learn(known.view(), &lessons, known.view()).unwrap();
    let saddle = surface.coordinates(Array1::zeros(2).view());
    let hessian = surface
        .search_hessians(saddle.view().insert_axis(Axis(0)))
        .unwrap()
        .remove(0);
    let value = surface.eval(saddle.view()).unwrap();
    let model = CalibratedModel::new(&process, saddle, value, hessian).unwrap();
    let asked = weighted("calibrated.asked");
    let found = model.eval_batch(asked.view()).unwrap();
    let energies: Vec<_> = found.iter().map(|value| value.0).collect();
    unit.check("calibrated.energies", &energies);
    // Back to Cartesian coordinates.
    let roots = metric.sqrt_vector();
    let gradients: Vec<_> = found.iter().flat_map(|value| &value.1 * &roots).collect();
    unit.check("calibrated.gradients", &gradients);
    let hessians = model.search_hessians(asked.view()).unwrap();
    let hessians: Vec<_> = hessians
        .iter()
        .flat_map(|h| h * &roots * roots.view().insert_axis(Axis(1)))
        .collect();
    unit.check("calibrated.hessians", &hessians);
}

#[test]
fn reflected_paths() {
    let values = values();
    let mut unit = Unit::new("ReflectedPotentialPath, search", &values, 1e-10);
    let plain = RingSearchOptions::default().with_maximum_step(0.2);
    for (name, nodes, d, options) in [
        ("eight", 8, 1, plain),
        ("sixteen", 16, 1, plain),
        ("held", 8, 3, plain),
        ("refined", 8, 3, plain.with_refine_above(0.1)),
    ] {
        let key = format!("reflected.{name}");
        let ring = ring(&values, "reflected", nodes, d, RingClosure::Reflected);
        let planes = (d == 3).then(|| planes(&values, &key));
        let valley = Valley {
            fixed: options.refine_above.is_some(),
        };
        check_search(&mut unit, &key, &ring, planes.as_ref(), &valley, options);
    }
}

#[test]
fn reflected_actions() {
    let values = values();
    let mut unit = Unit::new("ReflectedPotentialPath, action", &values, 1e-13);
    let metric = MassMetric::coordinates(values.vector("assessed.masses").view(), 2).unwrap();
    let origin = values.vector("assessed.origin");
    let valley = Valley { fixed: false };
    let surface = WeightedSurface::new(&valley, &metric, origin.view(), 0.0).unwrap();
    let ring = ring(&values, "assessed", 3, 2, RingClosure::Reflected)
        .with_energy_shift(values.number("assessed.energy_shift"))
        .unwrap();
    let (found, _) = evaluate(&ring, &values.rows("assessed.path"), &surface);
    unit.number("assessed.action", found.action);
    unit.check("assessed.gradient", &per_time(&ring, &found.gradient));
}

/// Both searches visit the same planes, and each path on them is stationary to
/// `1e-11` per unit of the time of a node.
#[test]
fn amplitudes_of_small_orbits() {
    let values = values();
    let mut unit = Unit::new("AmplitudeContinuation", &values, 1e-9);
    let search = RingSearchOptions::default()
        .with_force_tolerance(1e-11)
        .with_maximum_iterations(200)
        .with_maximum_step(0.15)
        // The values are those of the ring with its reference.
        .with_maximum_nodes(0);
    let options = RingAmplitudeOptions::default().with_search(search);
    let duration = values.number("amplitude.duration");
    for (name, nodes, d, phase) in [
        ("line.8", 8, 1, None),
        ("line.24", 24, 1, None),
        ("phase", 4, 1, Some(0)),
        ("plane.8", 8, 2, None),
        ("plane.24", 24, 2, None),
    ] {
        let key = format!("amplitude.{name}");
        let curvature = match d {
            1 => Array2::zeros((1, 1)),
            _ => values.matrix("amplitude.reference"),
        };
        let kind = ReferenceDiscretization::default();
        let closure = RingClosure::Periodic;
        let ring = RingAction::new(curvature.view(), kind, duration, nodes, closure).unwrap();
        let found = optimize_ring_amplitude(
            &ring,
            &values.rows(&format!("{key}.start")),
            &planes(&values, &key),
            &Valley { fixed: true },
            &options.with_phase(phase),
            |_| (),
        )
        .unwrap();
        assert!(found.converged(), "{key}: {:?}", found.status);
        assert_eq!(values.number(&format!("{key}.converged")), 1.0);
        let samples = &found.samples;
        let amplitudes: Vec<_> = samples.iter().map(|s| s.amplitude).collect();
        unit.check(&format!("{key}.amplitudes"), &amplitudes);
        let forces: Vec<_> = samples.iter().map(|s| s.force_ratio).collect();
        unit.check(&format!("{key}.force_ratios"), &forces);
        let state = found.solution();
        unit.check(&format!("{key}.path"), state.path.iter().flatten());
        unit.number(&format!("{key}.action"), state.evaluation.action);
    }
}
