//! Arcs closed by one harmonic link: their actions, searches and rates.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    ArcDuration, ArcForceGradient, ArcQuadrature, ArcSearch, ArcSearchOptions, ArcTailAction,
    ArcTailEvaluation, GaussianSegment, HarmonicLoop, HarmonicPathCorrection, HarmonicTurningTail,
    HessianDifferences, LearnedPathOptions, LearnedSurface, ModelledSurface, PathConstraints,
    PathSurface, PointCurvature, PointSurface, PotentialEvaluation, SaddleError, arc_newton_step,
    average_reflection, index_one_kernel, linear_potential_action, optimize_arc,
    optimize_learned_arc, reference_force_gradient_quadratic, reflect_outgoing,
};

use crate::gaussian_process::GaussianProcess;
use crate::read::{Reference, Unit, check_inertia};

fn values() -> Reference {
    Reference::parse(include_str!("arcs.txt"))
}

fn well(d: usize) -> Array2<f64> {
    if d == 1 {
        array![[1.0]]
    } else {
        array![[1.0, 0.2], [0.2, 4.0]]
    }
}

/// A cubic decay channel `x`, alone or with a stiff mode `y` coupled to it:
/// `V = p W p / 2 - x^3 / 2 + x^2 y^2 / 100`.
fn potential(p: &Array1<f64>) -> PotentialEvaluation {
    let x = p[0];
    if p.len() == 1 {
        return PotentialEvaluation {
            energy: 0.5 * x * x * (1.0 - x),
            gradient: array![x - 1.5 * x * x],
        };
    }
    let y = p[1];
    let linear = well(2).dot(p);
    PotentialEvaluation {
        energy: 0.5 * p.dot(&linear) - 0.5 * x * x * x + 0.01 * x * x * y * y,
        gradient: linear + array![-1.5 * x * x + 0.02 * x * y * y, 0.02 * x * x * y],
    }
}

fn curvature(p: &Array1<f64>) -> Array2<f64> {
    let x = p[0];
    if p.len() == 1 {
        return array![[1.0 - 3.0 * x]];
    }
    let y = p[1];
    let coupled = 0.04 * x * y;
    well(2) + array![[-3.0 * x + 0.02 * y * y, coupled], [coupled, 0.02 * x * x]]
}

/// The potential as the searches see it, with or without Hessian-vector
/// products.
struct Surface {
    products: bool,
}

impl PointSurface for Surface {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let value = potential(&q.to_owned());
        Ok((value.energy, value.gradient))
    }

    fn hessian_vector(
        &self,
        q: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(self.products.then(|| curvature(&q.to_owned()).dot(&v)))
    }
}

impl PathSurface for Surface {
    fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let rows = q.rows().into_iter();
        Ok(rows.map(|q| curvature(&q.to_owned())).collect())
    }
}

/// The potential as its own model.
impl LearnedSurface for Surface {
    fn learn(
        &self,
        _: ArrayView2<f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

/// The arc of the evaluation tests with its potential along the path.
struct Arc {
    action: ArcTailAction,
    duration: f64,
    path: Vec<Array1<f64>>,
    native: Vec<PotentialEvaluation>,
    hessians: Vec<Array2<f64>>,
}

fn arc(values: &Reference) -> Arc {
    let path = values.rows("arc.path");
    let action = ArcTailAction::new(
        well(2).view(),
        values.number("arc.period"),
        values.number("hbar"),
        values.vector("arc.shares").to_vec(),
    );
    Arc {
        action: action.unwrap(),
        duration: values.number("arc.duration"),
        native: path.iter().map(potential).collect(),
        hessians: path.iter().map(curvature).collect(),
        path,
    }
}

fn check_evaluation(unit: &mut Unit<'_>, key: &str, found: &ArcTailEvaluation) {
    unit.number(&format!("{key}.action"), found.action);
    unit.number(&format!("{key}.duration_gradient"), found.duration_gradient);
    unit.number(&format!("{key}.duration_hessian"), found.duration_hessian);
    unit.logarithm(
        &format!("{key}.log_normalization"),
        found.log_kernel_normalization,
    );
    unit.check(&format!("{key}.gradient"), found.gradient.iter().flatten());
    unit.check(
        &format!("{key}.duration_cross_gradient"),
        found.duration_cross_gradient.iter().flatten(),
    );
    for (j, link) in found.fluctuation_segments.iter().enumerate() {
        unit.check(&format!("{key}.link.{j}.a"), &link.a);
        unit.check(&format!("{key}.link.{j}.right_a"), link.right_endpoint());
        unit.check(&format!("{key}.link.{j}.l"), &link.l);
    }
}

#[test]
fn arc_actions() {
    let values = values();
    let arc = arc(&values);
    for (name, key, quadrature) in [
        ("ArcTailAction", "arc.residual", ArcQuadrature::Residual),
        ("PositiveArcAction", "arc.positive", ArcQuadrature::Positive),
    ] {
        let mut unit = Unit::new(name, &values, 1e-13);
        let found = arc.action.evaluate_with(
            quadrature,
            &arc.path,
            &arc.native,
            arc.duration,
            Some(&arc.hessians),
        );
        check_evaluation(&mut unit, key, &found.unwrap());
    }
}

#[test]
fn newton_steps() {
    let values = values();
    let arc = arc(&values);
    let mut unit = Unit::new("ArcTailNewton", &values, 1e-12);
    let mut normals = Array2::zeros((10, 2));
    normals[(0, 0)] = 1.0;
    normals[(8, 1)] = 1.0;
    let correction = values.vector("arc.correction");
    for (key, quadrature) in [
        ("arc.residual", ArcQuadrature::Residual),
        ("arc.positive", ArcQuadrature::Positive),
    ] {
        let state = arc.action.evaluate_with(
            quadrature,
            &arc.path,
            &arc.native,
            arc.duration,
            Some(&arc.hessians),
        );
        let state = state.unwrap();
        for (step, duration) in [
            ("newton", ArcDuration::Free),
            ("fixed_newton", ArcDuration::Fixed),
        ] {
            let key = |what: &str| format!("{key}.{step}.{what}");
            let found =
                arc_newton_step(&state, normals.view(), correction.view(), duration).unwrap();
            unit.check(&key("displacement"), found.displacement.iter().flatten());
            unit.check(&key("multipliers"), &found.multipliers);
            unit.number(&key("duration"), found.duration);
            unit.number(&key("schur"), found.duration_schur.unwrap_or(0.0));
        }
        let change = state.quadratic_change(&values.rows("arc.displacement"));
        unit.number(&format!("{key}.quadratic_change"), change.unwrap());
    }
}

#[test]
fn force_gradient_corrections() {
    let values = values();
    let arc = arc(&values);
    let options = HessianDifferences::default();
    let measure = |products| {
        ArcForceGradient::measure(
            &arc.action,
            &arc.path,
            &arc.native,
            arc.duration,
            &Surface { products },
            &options,
        )
        .unwrap()
    };
    let check = |unit: &mut Unit<'_>, name: &str, found: &ArcForceGradient| {
        let key = |what: &str| format!("arc.force_gradient.{name}.{what}");
        unit.check(
            &key("residual_gradients"),
            found.residual_gradients.iter().flatten(),
        );
        unit.check(
            &key("residual_responses"),
            found.residual_responses.iter().flatten(),
        );
        unit.number(&key("requests"), found.hessian_actions as f64);
    };
    let exact = measure(true);
    let mut unit = Unit::new("ArcTailForceGradient", &values, 1e-13);
    check(&mut unit, "exact", &exact);
    let third = |(p, r): (&Array1<f64>, &Array1<f64>)| {
        let (x, y) = (p[0], p[1]);
        array![[-3.0, 0.04 * y], [0.04 * y, 0.04 * x]] * r[0]
            + array![[0.04 * y, 0.04 * x], [0.04 * x, 0.0]] * r[1]
    };
    let contractions: Vec<_> = arc
        .path
        .iter()
        .zip(&exact.residual_gradients)
        .map(third)
        .collect();
    let found = arc.action.evaluate_force_gradient(
        &arc.path,
        &arc.native,
        arc.duration,
        &exact,
        Some(&arc.hessians),
        Some(&contractions),
    );
    check_evaluation(&mut unit, "arc.force_gradient.value", &found.unwrap());
    drop(unit);
    let mut unit = Unit::new("referenceForceGradientQuadratic", &values, 1e-14);
    let link =
        reference_force_gradient_quadratic(curvature(&arc.path[2]).view(), well(2).view(), 0.4);
    let link = link.unwrap();
    unit.check("arc.force_gradient.quadratic.a", &link.a);
    unit.check("arc.force_gradient.quadratic.l", &link.l);
    drop(unit);
    // A difference over 5e-5 magnifies the rounding of the gradients, 1e-16,
    // to 4e-12.
    let mut unit = Unit::new("ArcTailForceGradient, differences", &values, 1e-11);
    check(&mut unit, "differences", &measure(false));
}

#[test]
fn index_one_shifts() {
    let values = values();
    let mut unit = Unit::new("IndexTargetedArc", &values, 1e-15);
    let normal = values.matrix("index_one.normal");
    for name in ["unstable", "stable"] {
        let links: Vec<_> = (0..3)
            .map(|j| {
                let part = |what: &str| values.matrix(&format!("index_one.{name}.link.{j}.{what}"));
                GaussianSegment {
                    a: part("a"),
                    l: part("l"),
                    log_det_l: 2.0 * 0.01_f64.ln(),
                    duration: 1.0,
                    minimum_caustic_distance: f64::INFINITY,
                    right_a: Some(part("right_a")),
                }
            })
            .collect();
        let found = index_one_kernel(&links, normal.view()).unwrap();
        unit.number(&format!("index_one.{name}.shift"), found.shift);
        unit.number(
            &format!("index_one.{name}.factorizations"),
            found.factorizations as f64,
        );
    }
}

/// Everything a search returns. Its residuals are rounding errors in part,
/// so they are compared in units of `force`, the tolerance of the search.
fn check_search(unit: &mut Unit<'_>, key: &str, found: &ArcSearch, force: f64) {
    let key = |what: &str| format!("{key}.{what}");
    let state = &found.state;
    unit.check(&key("path"), state.path.iter().flatten());
    unit.number(&key("duration"), state.arc_duration);
    unit.number(&key("action"), state.evaluation.action);
    unit.logarithm(
        &key("log_normalization"),
        state.evaluation.log_kernel_normalization,
    );
    let counts = &state.counts;
    let counts = [
        counts.evaluations,
        counts.batches,
        counts.search_hessians,
        counts.hessian_actions,
        counts.steps,
    ];
    unit.check(&key("counts"), &counts.map(|v| v as f64));
    unit.number(&key("converged"), f64::from(u8::from(found.converged())));
    let residuals = &state.residuals;
    let residuals = [
        residuals.force,
        residuals.constrained_force,
        residuals.energy,
        residuals.constraint,
    ];
    let expected = unit.values().vector(&key("residuals"));
    for (found, expected) in residuals.iter().zip(&expected) {
        assert!((found - expected).abs() <= force, "{found:e} {expected:e}");
    }
}

/// The loop of `d` coordinates with ends that stay close to the well.
fn free_loop(values: &Reference, d: usize) -> (ArcTailAction, PathConstraints) {
    let n = values.rows(&format!("free.{d}.seed")).len();
    let mut cuts = Array2::zeros((n * d, 2));
    cuts[(0, 0)] = 1.0;
    cuts[((n - 1) * d, 1)] = 1.0;
    let target = Array1::from_elem(2, values.number("free.radius"));
    let action = ArcTailAction::new(
        well(d).view(),
        values.number("free.period"),
        values.number("hbar"),
        vec![1.0 / (n - 1) as f64; n - 1],
    );
    let cuts = PathConstraints::new(cuts, target);
    (action.unwrap(), cuts.unwrap())
}

/// The stored arcs are those of residual links.
fn residual_options() -> ArcSearchOptions {
    ArcSearchOptions::fixed_duration()
        .with_quadrature(ArcQuadrature::Residual)
        .with_force_tolerance(1e-10)
}

fn free_options() -> ArcSearchOptions {
    ArcSearchOptions::free_duration()
        .with_full_stationarity(false)
        .with_force_tolerance(2e-9)
        .with_energy_tolerance(2e-11)
        .with_maximum_step(0.2)
}

#[test]
fn searches_with_a_free_duration() {
    let values = values();
    let mut unit = Unit::new("ArcTailOptimizer", &values, 1e-10);
    for d in [1, 2] {
        let key = format!("free.{d}");
        let (action, cuts) = free_loop(&values, d);
        let found = optimize_arc(
            &action,
            &values.rows(&format!("{key}.seed")),
            values.number("free.duration"),
            &cuts,
            &Surface { products: d == 2 },
            &free_options(),
            |_| (),
        );
        check_search(&mut unit, &key, &found.unwrap(), 2e-9);
    }
}

/// The loop of `d` coordinates at fixed times.
fn fixed_loop(values: &Reference, d: usize) -> (ArcTailAction, PathConstraints) {
    let links = values.rows(&format!("fixed.{d}.seed")).len() - 1;
    let normal = values.matrix(&format!("fixed.{d}.normal"));
    let action = ArcTailAction::new(
        well(d).view(),
        values.number("fixed.period"),
        values.number("fixed.hbar"),
        vec![1.0 / links as f64; links],
    );
    let phase = PathConstraints::new(normal, array![0.0]);
    (action.unwrap(), phase.unwrap())
}

/// A search for that loop from a path of the reference values.
fn fixed_search(
    values: &Reference,
    d: usize,
    path: &str,
    options: &ArcSearchOptions,
) -> (ArcTailAction, ArcSearch) {
    let (action, phase) = fixed_loop(values, d);
    let found = optimize_arc(
        &action,
        &values.rows(&format!("fixed.{d}.{path}")),
        values.number("fixed.duration"),
        &phase,
        &Surface { products: true },
        options,
        |_| (),
    );
    (action, found.unwrap())
}

#[test]
fn searches_at_fixed_times() {
    let values = values();
    let mut unit = Unit::new("FixedTimeArc", &values, 1e-10);
    let options = residual_options();
    let positive = options.with_quadrature(ArcQuadrature::Positive);
    for d in [1, 2] {
        let (start, broad) = ("seed", "broad_seed");
        for (name, path, options) in [
            ("residual", start, options),
            ("positive", start, positive),
            ("contracted", broad, options),
            ("trust", broad, options.with_maximum_displacement(0.05)),
            ("index_one", broad, options.with_index_one(true)),
            ("reflected", start, positive.with_reflection_even(true)),
            ("force_gradient", start, options.with_force_gradient(true)),
        ] {
            let (_, found) = fixed_search(&values, d, path, &options);
            check_search(&mut unit, &format!("fixed.{d}.{name}"), &found, 1e-10);
        }
    }
}

/// Find a loop with a model of the channel and compare it with the values
/// `key` of a search by GPRidge.
fn check_learned(
    unit: &mut Unit<'_>,
    key: &str,
    (action, planes): (&ArcTailAction, &PathConstraints),
    (start, duration): (&str, &str),
    model: &(impl LearnedSurface + PathSurface),
    options: ArcSearchOptions,
) {
    let values = unit.values();
    let channel = Surface { products: true };
    let surface = ModelledSurface::new(&channel, model);
    let found = optimize_learned_arc(
        action,
        &values.rows(start),
        values.number(duration),
        planes,
        &surface,
        &LearnedPathOptions::new(options),
        |_| (),
    )
    .unwrap();
    assert!(found.converged(), "{key}: {:?}", found.status);
    assert_eq!(values.number(&format!("{key}.converged")), 1.0);
    let state = &found.state;
    unit.check(&format!("{key}.path"), state.path.iter().flatten());
    unit.number(&format!("{key}.duration"), state.arc_duration);
    unit.number(&format!("{key}.action"), state.evaluation.action);
    let theirs = values.vector(&format!("{key}.counts"))[0];
    let ours = state.counts.evaluations;
    println!("{key}: {ours} evaluations, GPRidge {theirs}");
}

#[test]
fn searches_on_the_channel_as_its_own_model() {
    let values = values();
    let mut unit = Unit::new("GPArcTailOptimizer, exact model", &values, 1e-9);
    let model = Surface { products: true };
    let (action, cuts) = free_loop(&values, 2);
    check_learned(
        &mut unit,
        "free.2.itself",
        (&action, &cuts),
        ("free.2.seed", "free.duration"),
        &model,
        free_options(),
    );
    let (action, phase) = fixed_loop(&values, 2);
    check_learned(
        &mut unit,
        "fixed.2.itself",
        (&action, &phase),
        ("fixed.2.seed", "fixed.duration"),
        &model,
        residual_options(),
    );
}

/// GPRidge has no step for forces below the noise of its process, so its
/// search was asked for `1e-6` only. This crate goes on to the loop of the
/// channel itself.
#[test]
fn searches_on_a_gaussian_process() {
    let values = values();
    let controls = values.vector("process.controls");
    let model = || GaussianProcess::new(0.0, controls[0], controls[1], controls[2]);
    let (action, phase) = fixed_loop(&values, 2);
    let options = residual_options();
    let mut unit = Unit::new("GPArcTailOptimizer, Gaussian process", &values, 1e-5);
    check_learned(
        &mut unit,
        "fixed.2.learned",
        (&action, &phase),
        ("fixed.2.broad_seed", "fixed.duration"),
        &model(),
        options.with_index_one(true),
    );
    // Here GPRidge refuses the path that it contracted on the model.
    assert_eq!(values.number("fixed.2.refused.converged"), 0.0);
    let mut unit = Unit::new(
        "GPArcTailOptimizer, start that GPRidge gives up",
        &values,
        1e-9,
    );
    check_learned(
        &mut unit,
        "fixed.2.itself",
        (&action, &phase),
        ("fixed.2.seed", "fixed.duration"),
        &model(),
        options,
    );
}

/// The C++ program takes the mean momentum of a node for its velocity, also
/// with the force-gradient correction.
#[test]
fn rates_of_a_bounce() {
    let values = values();
    let mut unit = Unit::new("rate of a FixedTimeArc", &values, 1e-10);
    let options = residual_options();
    let normal = values.vector("fixed.1.normal");
    for (name, options) in [
        ("residual", options),
        ("positive", options.with_quadrature(ArcQuadrature::Positive)),
        ("force_gradient", options.with_force_gradient(true)),
    ] {
        let (action, found) = fixed_search(&values, 1, "seed", &options);
        let state = found.state;
        let hessians: Vec<_> = state.path.iter().map(curvature).collect();
        // The Hessian falls by 3 r along r = -3 q^2 / 2.
        let third = state.path.iter().map(|q| array![[4.5 * q[0] * q[0]]]);
        let third: Vec<_> = third.collect();
        let third = state.force_gradient.is_some().then_some(third.as_slice());
        let rate = state.rate(&action, &hessians, third, Some(normal.view()));
        let rate = rate.unwrap();
        let key = |what: &str| format!("fixed.1.{name}.{what}");
        unit.logarithm(&key("log_ratio"), rate.log_determinant_ratio);
        check_inertia(&values, &format!("fixed.1.{name}"), rate.inertia);
        let velocity = action.nodal_velocity(options.quadrature, &state.path, state.arc_duration);
        let velocity = velocity.unwrap();
        unit.check(&key("velocity"), &velocity);
        let mean = normal.dot(&velocity).abs();
        let log_rate = rate.mesh_log_rate + (mean / rate.phase_speed).ln();
        unit.logarithm(&key("log_rate"), log_rate);
    }
}

#[test]
fn path_corrections() {
    let values = values();
    let mut unit = Unit::new("HarmonicPathCorrection", &values, 1e-12);
    let modes = values.matrix("correction.modes");
    let squares = values.vector("correction.frequencies").mapv(|w| w * w);
    let well = (&modes * &squares).dot(&modes.t());
    let reference = HarmonicLoop::new(
        well.view(),
        values.number("correction.period"),
        values.vector("correction.times").to_vec(),
    );
    let reference = reference.unwrap();
    let normal = values.matrix("correction.normal");
    for name in ["stable", "saddle"] {
        for (planes, normals) in [("free", None), ("constrained", Some(normal.view()))] {
            let at = format!("correction.{name}.{planes}");
            let key = |what: &str| format!("{at}.{what}");
            let mut changes: Vec<_> = values
                .rows("correction.updates")
                .iter()
                .map(|row| PointCurvature {
                    node: row[0] as usize,
                    direction: array![row[1], row[2]],
                    strength: row[3],
                })
                .collect();
            changes[1].strength = values.number(&key("strength"));
            let found = HarmonicPathCorrection::new(&reference, &changes, normals).unwrap();
            unit.logarithm(
                &key("log_ratio"),
                found.log_abs_determinant_ratio().unwrap(),
            );
            check_inertia(&values, &at, found.inertia());
            for node in [0, 2] {
                unit.check(
                    &key(&format!("response.{node}")),
                    &found.inverse_diagonal_block(node).unwrap(),
                );
            }
            if values.has(&key("section")) {
                let section = found.stable_section_normal().unwrap();
                unit.direction(&key("section"), &section);
            } else {
                let covariance = found.covariance(2, values.number("hbar")).unwrap();
                unit.check(&key("covariance"), &covariance);
            }
        }
    }
}

#[test]
fn reflected_paths() {
    let values = values();
    let mut unit = Unit::new("ReflectionEvenBand", &values, 1e-15);
    let mut path = values.rows("reflection.path");
    let moved = reflect_outgoing(&mut path).unwrap();
    unit.number("reflection.outgoing.correction", moved);
    unit.check("reflection.outgoing.path", path.iter().flatten());
    let mut path = values.rows("reflection.path");
    let moved = average_reflection(&mut path).unwrap();
    unit.number("reflection.averaged.correction", moved);
    unit.check("reflection.averaged.path", path.iter().flatten());
}

#[test]
fn modal_green_matrices() {
    let values = values();
    let arc = arc(&values);
    let mut unit = Unit::new("referenceModalGreen", &values, 1e-13);
    let green = arc.action.reference_modal_green(arc.duration).unwrap();
    for (mode, green) in green.iter().enumerate() {
        unit.check(&format!("arc.positive.green.{mode}"), green);
    }
}

#[test]
fn fixed_energy_actions() {
    let values = values();
    let mut unit = Unit::new("JacobiAction", &values, 1e-13);
    let path = values.matrix("jacobi.path");
    let native: Vec<_> = values.rows("jacobi.path").iter().map(potential).collect();
    let mut gradients = Array2::zeros(path.dim());
    for (mut row, value) in gradients.rows_mut().into_iter().zip(&native) {
        row.assign(&value.gradient);
    }
    let found = linear_potential_action(
        path.view(),
        native
            .iter()
            .map(|v| v.energy)
            .collect::<Array1<_>>()
            .view(),
        gradients.view(),
        array![1.0, 1.0].view(),
        values.number("jacobi.energy"),
        1.0,
    )
    .unwrap();
    unit.number("jacobi.action", found.action);
    unit.number("jacobi.traversal_time", found.traversal_time);
    unit.check("jacobi.gradient", &found.gradient);
}

#[test]
fn turning_tails() {
    let values = values();
    let hbar = values.number("hbar");
    let mut unit = Unit::new("HarmonicTurningTail", &values, 1e-12);
    let tail = HarmonicTurningTail::new(well(2).view()).unwrap();
    let point = values.vector("tail.point");
    for name in ["short", "middle", "long"] {
        let key = |what: &str| format!("tail.{name}.{what}");
        let found = tail
            .evaluate(point.view(), values.number(&key("half_duration")), hbar)
            .unwrap();
        unit.number(&key("action"), found.action);
        unit.number(&key("abbreviated_action"), found.abbreviated_action);
        unit.logarithm(&key("log_energy"), found.log_energy);
        unit.number(&key("log_energy_derivative"), found.log_energy_derivative);
        unit.logarithm(&key("log_diagonal_kernel"), found.log_diagonal_kernel);
        unit.check(&key("momentum"), &found.momentum);
        unit.check(&key("turning_point"), &found.turning_point);
    }
    let half =
        tail.half_duration_for_log_energy(point.view(), values.number("tail.log_energy"), hbar);
    unit.number("tail.half_duration", half.unwrap());
}
