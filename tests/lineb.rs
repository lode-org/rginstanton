//! Eckart closed forms, a constant-Hessian head-to-head of the two rate
//! evaluators, and rigid energy shifts.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1};
#[cfg(feature = "lineb-interpolated-hessian")]
use rginstanton::{
    HqtstRate, LinebPath, LinebRateOrbit, RingRelaxation, cartesian_image_hessian,
    hqtst_rate_from_image_hessians, hqtst_rate_interpolated_hessian,
    hqtst_rate_interpolated_hessian_observed, hqtst_rate_interpolated_hessian_with_step,
    hqtst_rate_relaxed, hqtst_rate_relaxed_from_support_hessians,
    hqtst_rate_relaxed_interpolated_hessian,
};
use rginstanton::{
    LinebConfig, LinebSession, LinebStatus, Masses, PointSurface, SaddleError, hqtst_rate,
    hqtst_rate_with_step,
};

struct Eckart;

impl PointSurface for Eckart {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let s = 1.0 / x[0].cosh();
        Ok((s * s, Array1::from_elem(1, -2.0 * s * s * x[0].tanh())))
    }
}

/// Inverted parabola `V = 1 − x²/2`. The Hessian is constant, so the
/// cubic interpolation of it is exact and a central Hessian-vector
/// product is exact.
struct Parabola;

impl PointSurface for Parabola {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((1.0 - 0.5 * x[0] * x[0], Array1::from_elem(1, -x[0])))
    }
}

/// An endpoint `δ` short of its turning point shortens the half period
/// by `√(2δ/|∇V|)` and feels the force `endpoint_scale * δ`. This
/// tolerance keeps both ends inside the quadrature slack of the closed
/// form test, `√(spacing / panels⁴ / |∇V|)`.
fn eckart_force_tolerance() -> (f64, LinebConfig) {
    let turning = (1.0 / 0.25_f64).sqrt().acosh();
    let spacing = turning * 2.0 / 8.0;
    let draft = LinebConfig::new(spacing, spacing);
    let panels = (2 * draft.quadrature_pairs) as f64;
    let tol = draft.endpoint_scale * spacing / (8.0 * panels.powi(4));
    (tol, draft.with_opt_tol(tol).with_perp_tol(tol))
}

#[test]
fn endpoint_convergence_allows_nonuniform_interior_spacing() {
    let turning = 2.0_f64.acosh();
    let seed = ndarray::array![[-turning], [0.25 * turning], [turning]];
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let energy = Eckart.eval(seed.row(0)).unwrap().0;
    let tolerance = 1e-8;
    for (endpoint_only, expected) in [
        (false, LinebStatus::Running),
        (true, LinebStatus::Converged),
    ] {
        let cfg = LinebConfig::new(tolerance, tolerance).with_endpoint_convergence(endpoint_only);
        let mut session = LinebSession::new(cfg, masses.clone(), seed.clone(), energy).unwrap();
        let step = session.step(&Eckart).unwrap();
        assert!(step.endpoint_max < tolerance && step.perp_max < tolerance);
        assert!(step.opt_max > tolerance);
        assert_eq!(step.status, expected);
    }
}

#[test]
fn level_observer_includes_each_seed_in_its_own_path() {
    let surface = FailingEckart {
        calls: AtomicUsize::new(0),
        fail_at: usize::MAX,
    };
    let mep = ndarray::array![[-2.], [-1.], [0.], [1.], [2.]];
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let mut observed = Vec::new();
    let mut previous = 0;
    let paths = rginstanton::continue_from_mep_with_observer(
        &surface,
        mep.view(),
        &masses,
        &LinebConfig::new(1e-5, 1e-5).with_endpoint_convergence(true),
        &rginstanton::Continuation::new(0.25, 5, 2).with_linear_seed(true),
        |level, path| {
            assert_eq!(level, observed.len());
            let current = surface.calls.load(Ordering::Relaxed);
            assert_eq!(current - previous, path.calls.total_with_seed());
            previous = current;
            observed.push(path.energy);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(observed, vec![0.75, 0.5]);
    assert_eq!(paths.len(), observed.len());
    assert_eq!(previous, surface.calls.load(Ordering::Relaxed));
}

fn eckart_path() -> rginstanton::LinebPath {
    let turning = (1.0 / 0.25_f64).sqrt().acosh();
    let images = Array2::from_shape_fn((9, 1), |(i, _)| {
        let end = 0.5 * turning;
        -end + 2.0 * end * i as f64 / 8.0
    });
    let (_, config) = eckart_force_tolerance();
    let mut session = LinebSession::new(
        config,
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        images,
        0.25,
    )
    .unwrap();
    let report = session.run(&Eckart, 500).unwrap();
    assert_eq!(report.status, LinebStatus::Converged);
    session.path(&Eckart).unwrap()
}

/// Eckart that fails on its `fail_at`-th evaluation.
struct FailingEckart {
    calls: AtomicUsize,
    fail_at: usize,
}

impl PointSurface for FailingEckart {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.fail_at {
            return Err(SaddleError::Surface("injected".into()));
        }
        Eckart.eval(x)
    }
}

/// Only an image below `E + w` is retried. A surface error inside the
/// objective ends the step at the failing call.
#[test]
fn a_surface_error_inside_a_step_is_returned() {
    let turning = (1.0 / 0.25_f64).sqrt().acosh();
    let images = Array2::from_shape_fn((9, 1), |(i, _)| {
        let end = 0.5 * turning;
        -end + 2.0 * end * i as f64 / 8.0
    });
    let (_, config) = eckart_force_tolerance();
    let mut session = LinebSession::new(
        config,
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        images,
        0.25,
    )
    .unwrap();
    // Nine calls fix the turning width; the failure lands in the first
    // assembly of the objective.
    let surface = FailingEckart {
        calls: AtomicUsize::new(0),
        fail_at: 12,
    };
    let err = session.step(&surface).unwrap_err();
    assert!(matches!(err, SaddleError::Surface(_)), "{err}");
    assert_eq!(surface.calls.load(Ordering::Relaxed), 12);
}

/// The first drift from rest is one half of dt² times the endpoint force.
#[test]
fn projected_verlet_uses_half_kicks_and_reaches_the_turning_points() {
    let dt = 0.2;
    let tolerance = 1e-5;
    let config = LinebConfig::new(tolerance, tolerance)
        .with_endpoint_kappa(1.0)
        .with_time_step(dt)
        .with_projected_verlet(true);
    let mut session = LinebSession::new(
        config,
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        ndarray::array![[-0.5], [0.0], [0.5]],
        0.5,
    )
    .unwrap();
    session.step(&Parabola).unwrap();
    let force = (1.0 - 0.5 * 0.5_f64.powi(2)) - 0.5;
    assert!((session.cartesian().unwrap()[[2, 0]] - (0.5 + dt * dt * force / 2.0)).abs() < 1e-14);
    let report = session.run(&Parabola, 500).unwrap();
    assert_eq!(report.status, LinebStatus::Converged);
    assert!((session.cartesian().unwrap()[[2, 0]] - 1.0).abs() < 2.0 * tolerance);
}

#[test]
fn eckart_action_period_and_temperature_match_the_closed_form() {
    let energy = 0.25_f64;
    let path = eckart_path();
    let exact_action = std::f64::consts::PI * (2.0_f64.sqrt() - (2.0 * energy).sqrt());
    let exact_half = std::f64::consts::PI / (2.0 * energy).sqrt();
    let slope = (2.0 * energy) * (1.0 - energy).sqrt();
    let panels = (2 * path_pairs()) as f64;
    let length = path.cartesian[(path.cartesian.nrows() - 1, 0)] - path.cartesian[(0, 0)];
    let spacing = length / (path.cartesian.nrows() - 1) as f64;
    let slack = (spacing / panels.powi(4) / slope).sqrt();
    assert!(
        (path.action - exact_action).abs() <= slack,
        "action {} vs {exact_action}, slack {slack}",
        path.action
    );
    assert!(
        (path.half_period - exact_half).abs() <= slack,
        "half {} vs {exact_half}",
        path.half_period
    );
    assert!(
        (path.half_period - path.half_period_dynamics).abs() <= slack,
        "quadrature {} vs dynamics {}",
        path.half_period,
        path.half_period_dynamics
    );
    let period = 2.0 * path.half_period;
    assert!((path.temperature - 1.0 / period).abs() <= slack / (period * period));
    let line = (2.0 * path.action + energy * period) / 1.0;
    let rate = hqtst_rate(&Eckart, &path, 8).unwrap();
    assert!((rate.line_action - line).abs() <= slack);
    assert_eq!(rate.modes, 8 - 1);
    assert!(rate.temperature > 0.0);
}

fn path_pairs() -> usize {
    eckart_force_tolerance().1.quadrature_pairs
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn constant_hessian_log_dets_agree() {
    // The Hessian is constant on the whole line, so the images only have
    // to stay where the spline is above the tunneling energy. A straight
    // chain inside the barrier makes the cubic the identity interpolant.
    let images = Array2::from_shape_fn((9, 1), |(i, _)| -0.3 + 0.6 * i as f64 / 8.0);
    let curvature = 1.0;
    let spacing = 0.6 / 8.0;
    let tol = curvature * spacing * f64::EPSILON.sqrt();
    let session = LinebSession::new(
        LinebConfig::new(tol, tol),
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        images,
        0.5,
    )
    .unwrap();
    let path = session.path(&Parabola).unwrap();
    let beads = 10;
    let direct = hqtst_rate(&Parabola, &path, beads).unwrap();
    let oracle = hqtst_rate_interpolated_hessian(&Parabola, &path, beads).unwrap();
    assert_eq!(direct.modes, beads - 1);
    assert_eq!(oracle.modes, direct.modes);
    // Both routes difference the gradient with ε^{1/3} times the path
    // length as the step. The absolute noise of one Hessian entry is
    // ε · |∇V| / step, at most √ε here, where |∇V| is the coordinate and
    // the curvature is 1. Each kept mode can move the log-determinant by
    // that much. The bound is absolute.
    let entry_noise = f64::EPSILON.sqrt();
    let roundoff = entry_noise * direct.modes as f64;
    let blocks = vec![Array2::from_elem((1, 1), -curvature); path.cartesian.nrows()];
    let analytic = hqtst_rate_from_image_hessians(&Parabola, &path, beads, &blocks).unwrap();
    let quadrature = session.quadrature_path(&Parabola).unwrap();
    let independent =
        hqtst_rate_from_image_hessians(&Parabola, &quadrature, beads, &blocks).unwrap();
    assert_eq!(quadrature.calls.dynamics, 0);
    assert_eq!(quadrature.temperature, path.temperature);
    assert_eq!(
        independent.log_rate_over_reactant,
        analytic.log_rate_over_reactant
    );
    assert_eq!(analytic.evaluations, beads);
    assert_eq!(analytic.negative_modes, oracle.negative_modes);
    assert!(
        (analytic.log_rate_over_reactant - oracle.log_rate_over_reactant).abs() <= 0.5 * roundoff
    );
    assert!(
        (direct.log_abs_det - oracle.log_abs_det).abs() <= roundoff,
        "matrix-free {} vs interpolated {}, bound {roundoff}",
        direct.log_abs_det,
        oracle.log_abs_det
    );
    // The rate's logarithm carries half the log-determinant, with a minus.
    assert!(
        (direct.log_rate_over_reactant - oracle.log_rate_over_reactant).abs() <= 0.5 * roundoff
    );
}

/// The unoptimized nine-image chain on `[−end, end]`, measured at
/// `energy`.
fn straight_path<S: PointSurface>(surface: &S, end: f64, energy: f64) -> rginstanton::LinebPath {
    let images = Array2::from_shape_fn((9, 1), |(i, _)| -end + 2.0 * end * i as f64 / 8.0);
    let tol = 2.0 * end / 8.0 * f64::EPSILON.sqrt();
    LinebSession::new(
        LinebConfig::new(tol, tol),
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        images,
        energy,
    )
    .unwrap()
    .path(surface)
    .unwrap()
}

/// A barrier of height 1 on a line, with `top` added to its energies.
struct Barrier {
    value: fn(f64) -> (f64, f64),
    top: f64,
}

impl PointSurface for Barrier {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (value, slope) = (self.value)(x[0]);
        Ok((self.top + value, ndarray::array![slope]))
    }
}

/// The anharmonic weight of an Eckart barrier is 1 and that of a parabola 0.
/// A Gaussian barrier has 3/4 at its top.
#[test]
fn the_goswami_weight_of_a_path_keeps_its_limit_at_the_barrier_top() {
    let eckart = |x: f64| {
        let t = x.tanh();
        (-t * t, -2.0 * t * (1.0 - t * t))
    };
    let parabola = |x: f64| (-x * x, -2.0 * x);
    let gaussian = |x: f64| ((-x * x).exp_m1(), -2.0 * x * (-x * x).exp());
    let weight = |value: fn(f64) -> (f64, f64), end: f64, top: f64, depth: f64| {
        straight_path(&Barrier { value, top }, end, top - depth)
            .goswami_factor(top, top - 1.0)
            .unwrap()
            .anharmonic_weight
    };
    let gaussian_turn = |depth: f64| (-(-depth).ln_1p()).sqrt();
    for depth in [1e-4_f64, 1e-6, 1e-8, 1e-10] {
        let end = depth.sqrt();
        for (found, limit) in [
            (weight(eckart, end.atanh(), 0.0, depth), 1.0),
            (weight(parabola, end, 0.0, depth), 0.0),
            (weight(gaussian, gaussian_turn(depth), 0.0, depth), 0.75),
        ] {
            assert!(
                (found - limit).abs() < 1e-4,
                "depth {depth:e}: {found}, limit {limit}"
            );
        }
    }
    // A band can end a little above its energy. A parabola has no weight then
    // either, and the weight of the others moves with the gap, not in a step.
    let (depth, high) = (1e-5, 1e-5 * (1.0 - 1e-6));
    let found = weight(gaussian, gaussian_turn(high), 0.0, depth);
    assert!((found - 0.75).abs() < 1e-4, "{found}");
    let found = weight(parabola, (0.99 * depth).sqrt(), 0.0, depth);
    assert!(found < 1e-6, "{found}");
    // Counted from the reactant, the energies round at 1e-16. That leaves the
    // weight at a depth of 1e-6 and exceeds what it is made of at 1e-9.
    let resolved = weight(gaussian, gaussian_turn(1e-6), 1.0, 1e-6);
    assert!((resolved - 0.75).abs() < 0.01, "{resolved}");
    assert_eq!(weight(gaussian, gaussian_turn(1e-9), 1.0, 1e-9), 0.0);
}

/// Both end knots sit exactly on the turning points `x = ±1` of the
/// parabola at `E = 1/2`. The half period of the inverted harmonic well
/// is `π` at every energy.
#[test]
fn turning_knots_at_both_ends_give_the_harmonic_half_period() {
    let path = straight_path(&Parabola, 1.0, 0.5);
    let panels = (2 * path_pairs()) as f64;
    let slack = (2.0 / 8.0 / panels.powi(4)).sqrt();
    assert!(
        (path.half_period - std::f64::consts::PI).abs() <= slack,
        "{}",
        path.half_period
    );
}

/// Force-converged ends can sit a few `10⁻⁷` above and below `E`. The
/// end below makes end-chord samples with `u > 0` see `σ = 0`. Refining
/// those near-turning ends onto `V = E` along the full surface gradient
/// before measure recovers the period; a band whose ends are far below
/// `E` still fails as before.
#[test]
fn near_turning_endpoints_are_refined_onto_v_equals_e_before_measure() {
    let energy = 0.5;
    // Residuals matching the modified Müller–Brown direct-ring failure:
    // one end below `E`, one above, both inside a `10⁻⁵` force tolerance.
    let left = -(1.0 - 1.14e-6);
    let right = 1.0 + 2.4e-7;
    let images = Array2::from_shape_fn((9, 1), |(i, _)| left + (right - left) * i as f64 / 8.0);
    let (v_left, _) = Parabola.eval(images.row(0)).unwrap();
    let (v_right, _) = Parabola.eval(images.row(8)).unwrap();
    assert!(v_left - energy > 0.0, "{}", v_left - energy);
    assert!(v_right - energy < 0.0, "{}", v_right - energy);
    let session = LinebSession::new(
        LinebConfig::new(1e-5, 1e-5),
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        images,
        energy,
    )
    .unwrap();
    let path = session.path(&Parabola).unwrap();
    let (v0, _) = Parabola.eval(path.cartesian.row(0)).unwrap();
    let (vn, _) = Parabola
        .eval(path.cartesian.row(path.cartesian.nrows() - 1))
        .unwrap();
    assert_eq!(v0, energy);
    assert_eq!(vn, energy);
    let panels = (2 * path_pairs()) as f64;
    let slack = (2.0 / 8.0 / panels.powi(4)).sqrt();
    assert!(
        (path.half_period - std::f64::consts::PI).abs() <= slack,
        "{}",
        path.half_period
    );

    let deep = Array2::from_shape_fn((9, 1), |(i, _)| -1.1 + 2.2 * i as f64 / 8.0);
    let invalid = LinebSession::new(
        LinebConfig::new(1e-5, 1e-5),
        Masses::coordinates(Array1::ones(1).view()).unwrap(),
        deep,
        energy,
    )
    .unwrap();
    let err = invalid.path(&Parabola).unwrap_err();
    assert!(
        matches!(&err, SaddleError::Invalid(message) if message.contains("vanishes")),
        "{err}"
    );
}

/// The inverted parabola lowered by `SHIFT`, a total energy far below
/// zero.
struct LoweredParabola;

const SHIFT: f64 = -2000.0;

impl PointSurface for LoweredParabola {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = Parabola.eval(x)?;
        Ok((energy + SHIFT, gradient))
    }
}

/// Knots `GAP` above the turning points of the lowered parabola, where
/// `V − E` rounds at `ε |SHIFT|`, the size of `GAP`. The half period is
/// still `π`, and the clock costs no more than at the parabola's own
/// energy zero.
#[test]
fn turning_knots_on_a_lowered_surface_keep_the_clock_cheap() {
    const GAP: f64 = 1e-12;
    let raised = straight_path(&Parabola, 1.0, 0.5 - GAP);
    let lowered = straight_path(&LoweredParabola, 1.0, 0.5 + SHIFT - GAP);
    let panels = (2 * path_pairs()) as f64;
    let slack = (2.0 / 8.0 / panels.powi(4)).sqrt();
    assert!(
        (lowered.half_period - std::f64::consts::PI).abs() <= slack,
        "{}",
        lowered.half_period
    );
    assert!(
        lowered.calls.measure <= raised.calls.measure,
        "lowered {} vs raised {}",
        lowered.calls.measure,
        raised.calls.measure
    );
}

/// Lowering every energy by a constant moves `ln(k Z_r)` by `−τ SHIFT / ℏ`
/// and nothing else, even where `k Z_r` itself overflows.
#[test]
fn an_energy_offset_moves_only_the_log_rate() {
    let raised = straight_path(&Parabola, 0.3, 0.5);
    let lowered = straight_path(&LoweredParabola, 0.3, 0.5 + SHIFT);
    let beads = 10;
    let reference = hqtst_rate(&Parabola, &raised, beads).unwrap();
    let rate = hqtst_rate(&LoweredParabola, &lowered, beads).unwrap();
    assert_eq!(rate.rate_over_reactant, f64::INFINITY);
    assert!(rate.log_rate_over_reactant.is_finite());
    let expected = -rate.period * SHIFT;
    let moved = rate.log_rate_over_reactant - reference.log_rate_over_reactant;
    // Each bead energy rounds at `ε |SHIFT|`, and the period and the
    // replicas at the relative `ε |SHIFT| / (V − E)` of the gap.
    let relative = 64.0 * f64::EPSILON * SHIFT.abs();
    assert!(
        (moved - expected).abs() <= relative * expected.abs(),
        "moved {moved}, expected {expected}"
    );
    assert!(
        (rate.log_abs_det - reference.log_abs_det).abs() <= relative * reference.log_abs_det.abs(),
        "{} vs {}",
        rate.log_abs_det,
        reference.log_abs_det
    );
}

#[test]
fn interpolated_image_force_clock_recovers_harmonic_period_and_beads() {
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let images = ndarray::array![[-1.0], [-0.33], [0.21], [0.64], [1.0]];
    let path_at = |pairs| {
        let config = LinebConfig::new(1e-6, 1e-6)
            .with_quadrature_pairs(pairs)
            .with_interpolated_force_clock(true);
        LinebSession::new(config, masses.clone(), images.clone(), 0.5)
            .unwrap()
            .path(&Parabola)
            .unwrap()
    };
    let mut error = f64::INFINITY;
    for pairs in [1, 2, 4] {
        let path = path_at(pairs);
        let diff = (path.half_period - std::f64::consts::PI).abs();
        assert!(diff < error * 0.35 && diff < 1e-4, "{diff} {error}");
        error = diff;
        assert_eq!(path.half_period, path.half_period_dynamics);
        assert_eq!(path.calls.dynamics, images.nrows() + 1);
        let turning = path.turning.unwrap();
        assert!(turning.max_cartesian_displacement < 1e-7);
        assert!(turning.energy_residual.abs() < 1e-7);
        let beads = path.cartesian_replicas(17).unwrap();
        for (j, bead) in beads.column(0).iter().enumerate() {
            let angle = std::f64::consts::TAU * j as f64 / 17.;
            assert!((bead + angle.cos()).abs() < 2e-5);
        }
    }
}

#[test]
fn asymmetric_image_force_reports_the_measured_short_turn_in_either_orientation() {
    struct Asymmetric;
    impl PointSurface for Asymmetric {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let q = x[0];
            let energy = (1. - q * q) * (1. + 0.6 * q.powi(3));
            Ok((
                energy,
                ndarray::array![-2. * q + 1.8 * q * q - 3. * q.powi(4)],
            ))
        }
    }
    for direction in [-1., 1.] {
        let images = ndarray::array![[-1.], [-1. / 3.], [1. / 3.], [1.]] * direction;
        let masses = Masses::coordinates(ndarray::array![1.].view()).unwrap();
        let config = LinebConfig::new(1e-6, 1e-6).with_interpolated_force_clock(true);
        let path = LinebSession::new(config, masses, images.clone(), 0.)
            .unwrap()
            .quadrature_path(&Asymmetric)
            .unwrap();
        let t = path.turning.unwrap();
        assert_eq!(t.launch_image, if direction > 0. { 0 } else { 3 });
        let ring = path.cartesian_replicas(24).unwrap();
        let turn = ring.row(if t.launch_image == 0 { 12 } else { 0 });
        let measured = Asymmetric.eval(turn).unwrap().0;
        let missed = (1. - turn[0]).abs();
        assert!(missed > 0.02 && measured > 0.05);
        assert!((t.max_cartesian_displacement - missed).abs() < 1e-12);
        assert!((t.energy_residual - measured).abs() < 1e-12);
        assert!((t.endpoint_energy_difference - measured).abs() < 1e-12);
        assert_eq!(path.calls.dynamics, images.nrows() + 1);
    }
}

#[test]
fn continuation_from_turning_images_preserves_and_lowers_energy() {
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let images = ndarray::array![[-1.0], [-0.5], [0.0], [0.5], [1.0]];
    let config = LinebConfig::new(1e-5, 1e-5).with_interpolated_force_clock(true);
    let ladder = rginstanton::Continuation::new(0.02, 9, 2);
    let paths = rginstanton::continue_from_path_with_observer(
        &Parabola,
        images.view(),
        0.5,
        0.5,
        &masses,
        &config,
        &ladder,
        |_, _| Ok(()),
    )
    .unwrap();
    for (i, path) in paths.iter().enumerate() {
        assert_eq!(path.cartesian.nrows(), 9);
        assert!((path.energy - (0.5 - i as f64 * 0.02)).abs() < 1e-12);
        assert!((path.half_period - std::f64::consts::PI).abs() < 1e-4);
        assert!(path.turning.unwrap().energy_residual.abs() < 1e-7);
    }
    let resumed = rginstanton::continue_from_path_with_observer(
        &Parabola,
        paths[0].cartesian.view(),
        paths[0].energy,
        paths[1].energy,
        &masses,
        &config,
        &rginstanton::Continuation::new(0.02, 9, 1),
        |_, _| Ok(()),
    )
    .unwrap();
    assert_eq!(resumed[0].cartesian, paths[1].cartesian);
    assert_eq!(
        resumed[0].calls.total_with_seed(),
        paths[1].calls.total_with_seed()
    );
}

/// A narrow potential well excludes the full FIRE trial, while its half step
/// stays above the turning energy.
#[test]
fn fire_retains_a_feasible_shortened_trial() {
    struct NotchedBarrier {
        center: f64,
        width: f64,
        evaluations: std::sync::Mutex<Vec<f64>>,
    }
    impl PointSurface for NotchedBarrier {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evaluations.lock().unwrap().push(x[0]);
            let (energy, mut gradient) = Eckart.eval(x)?;
            let offset = (x[0] - self.center) / self.width;
            let well = (-offset * offset).exp();
            gradient[0] += 2.0 * offset * well / self.width;
            Ok((energy - well, gradient))
        }
    }
    let turning = 2.0_f64.acosh();
    let seed = ndarray::array![[-turning], [0.25 * turning], [turning]];
    let start = seed[[1, 0]];
    let make_session = || {
        LinebSession::new(
            LinebConfig::new(1e-8, 1e-8),
            Masses::coordinates(Array1::ones(1).view()).unwrap(),
            seed.clone(),
            0.25,
        )
        .unwrap()
    };
    let mut control = make_session();
    control.step(&Eckart).unwrap();
    let full = control.cartesian().unwrap()[[1, 0]];
    let displacement = (full - start).abs();
    assert!(displacement > 1e-10);
    let surface = NotchedBarrier {
        center: full,
        width: displacement / 50.0,
        evaluations: Default::default(),
    };
    let mut session = make_session();
    session.step(&surface).unwrap();
    let accepted = session.cartesian().unwrap()[[1, 0]];
    let calls = surface.evaluations.lock().unwrap();
    let rejected = calls
        .iter()
        .position(|&x| (x - full).abs() < surface.width)
        .unwrap();
    assert!(calls[rejected + 1..].contains(&accepted));
    assert!(
        calls[rejected + 1..].iter().all(|&x| x != start),
        "FIRE revisited the seed after shortening a trial: {calls:?}"
    );
    assert!((accepted - start).abs() > 0.0 && (accepted - start).abs() < displacement);
}

/// Three-atom collinear hydrogen transfer (bond-vector potential, SO(3)-invariant).
struct CollinearTransfer {
    k_stretch: f64,
    k_bend: f64,
    /// By how much the outer atoms rest closer than on one line.
    bow: f64,
}

impl PointSurface for CollinearTransfer {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let p = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let a0 = p(0);
        let a1 = p(1);
        let a2 = p(2);
        let u = sub(a1, a0);
        let v = sub(a2, a1);
        let w = sub(a2, a0);
        let r_u = dot(u, u).sqrt();
        let r_v = dot(v, v).sqrt();
        let r_w = dot(w, w).sqrt();

        let s = 0.5 * (r_u - r_v);
        let d_sum = r_u + r_v - 4.0;
        let d_bend = r_u + r_v - r_w - self.bow;

        let sech = 1.0 / s.cosh();
        let e = sech * sech
            + 0.5 * self.k_stretch * d_sum * d_sum
            + 0.5 * self.k_bend * d_bend * d_bend;

        let de_ds = -2.0 * sech * sech * s.tanh();
        let de_dru = 0.5 * de_ds + self.k_stretch * d_sum + self.k_bend * d_bend;
        let de_drv = -0.5 * de_ds + self.k_stretch * d_sum + self.k_bend * d_bend;
        let de_drw = -self.k_bend * d_bend;

        let mut g = Array1::zeros(9);
        for c in 0..3 {
            let gu = de_dru * u[c] / r_u;
            let gv = de_drv * v[c] / r_v;
            let gw = de_drw * w[c] / r_w;
            g[c] = -gu - gw;
            g[3 + c] = gu - gv;
            g[6 + c] = gv + gw;
        }
        Ok((e, g))
    }
}

fn rotate_band(band: &Array2<f64>, rot: [[f64; 3]; 3]) -> Array2<f64> {
    let mut out = Array2::zeros(band.raw_dim());
    let atoms = band.ncols() / 3;
    for i in 0..band.nrows() {
        for a in 0..atoms {
            let p = [band[(i, 3 * a)], band[(i, 3 * a + 1)], band[(i, 3 * a + 2)]];
            for r in 0..3 {
                out[(i, 3 * a + r)] = rot[r][0] * p[0] + rot[r][1] * p[1] + rot[r][2] * p[2];
            }
        }
    }
    out
}

/// Off-axis collinear molecules have 5 rigid modes plus 1 velocity mode (not 7),
/// and both rate evaluators stay SO(3)-invariant across orientations.
#[test]
fn linear_molecule_gauge_modes_and_rates_are_so3_invariant() {
    let surf = CollinearTransfer {
        k_stretch: 3.0,
        k_bend: 2.0,
        bow: 0.0,
    };
    let masses = Masses::molecule(&[1.0, 2.0, 1.0]).unwrap();
    let e_level = 0.35_f64;
    let s_turn = (1.0 / e_level).sqrt().acosh();
    let n_img = 9;
    let mut seed = Array2::zeros((n_img, 9));
    for i in 0..n_img {
        let frac = i as f64 / (n_img - 1) as f64;
        let s = -s_turn + 2.0 * s_turn * frac;
        seed[(i, 0)] = -2.0;
        seed[(i, 3)] = s;
        seed[(i, 6)] = 2.0;
    }

    // Arbitrary SO(3) rotation taking the x-axis off every coordinate axis.
    let e1 = [
        1.0 / 14.0_f64.sqrt(),
        2.0 / 14.0_f64.sqrt(),
        3.0 / 14.0_f64.sqrt(),
    ];
    let e2 = [-2.0 / 5.0_f64.sqrt(), 1.0 / 5.0_f64.sqrt(), 0.0];
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let rot = [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ];

    let mut rates = Vec::new();
    #[cfg(feature = "lineb-interpolated-hessian")]
    let mut interp_rates = Vec::new();
    for init in [seed.clone(), rotate_band(&seed, rot)] {
        let mut cfg = LinebConfig::new(1e-6, 1e-6);
        cfg.spring = 0.2;
        cfg.time_step = 0.05;
        let mut session = LinebSession::new(cfg, masses.clone(), init, e_level).unwrap();
        let mut status = LinebStatus::Running;
        for _ in 0..500 {
            let report = session.step(&surf).unwrap();
            status = report.status;
            if status == LinebStatus::Converged {
                break;
            }
        }
        assert_eq!(status, LinebStatus::Converged);
        let path = session.path(&surf).unwrap();
        let beads = 8;
        let r_dir = hqtst_rate(&surf, &path, beads).unwrap();
        // 3 atoms × 3 × 8 beads = 72 DOF; 5 rigid + 1 velocity = 6 gauge modes => 66 physical modes.
        assert_eq!(r_dir.modes, 9 * beads - 6);
        assert_eq!(r_dir.negative_modes, 1);
        // The error of the default step depends on the axes.
        let short = hqtst_rate_with_step(&surf, &path, beads, 1e-5, false);
        let short = short.unwrap().0.log_rate_over_reactant;
        let off = (r_dir.log_rate_over_reactant - short).abs();
        assert!(off < 1e-3 && off < r_dir.log_rate_hessian_error.unwrap());
        rates.push(short);
        #[cfg(feature = "lineb-interpolated-hessian")]
        {
            let r_int =
                hqtst_rate_interpolated_hessian_with_step(&surf, &path, beads, 1e-5).unwrap();
            assert_eq!(r_int.modes, 9 * beads - 6);
            assert_eq!(r_int.negative_modes, 1);
            interp_rates.push(r_int.log_rate_over_reactant);
        }
    }
    assert!(
        (rates[0] - rates[1]).abs() < 1e-5,
        "direct rate drifted under SO(3): {:?} vs {:?}",
        rates[0],
        rates[1]
    );
    #[cfg(feature = "lineb-interpolated-hessian")]
    assert!(
        (interp_rates[0] - interp_rates[1]).abs() < 1e-5,
        "interpolated rate drifted under SO(3): {:?} vs {:?}",
        interp_rates[0],
        interp_rates[1]
    );
}

/// Three-atom bent asymmetric molecule (principal axes rotate along the path).
struct BentAsymmetricTransfer;

impl PointSurface for BentAsymmetricTransfer {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let p = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let a0 = p(0);
        let a1 = p(1);
        let a2 = p(2);
        let u = sub(a1, a0);
        let v = sub(a2, a1);
        let w = sub(a2, a0);
        let r_u = dot(u, u).sqrt();
        let r_v = dot(v, v).sqrt();
        let r_w = dot(w, w).sqrt();

        let s = 0.5 * (r_u - r_v);
        let d_sum = r_u + r_v - 4.0;
        let d_w = r_w - 3.2;
        let sech = 1.0 / s.cosh();
        let e = sech * sech + 1.5 * d_sum * d_sum + 1.0 * d_w * d_w;

        let de_ds = -2.0 * sech * sech * s.tanh();
        let de_dru = 0.5 * de_ds + 3.0 * d_sum;
        let de_drv = -0.5 * de_ds + 3.0 * d_sum;
        let de_drw = 2.0 * d_w;

        let mut g = Array1::zeros(9);
        for c in 0..3 {
            let gu = de_dru * u[c] / r_u;
            let gv = de_drv * v[c] / r_v;
            let gw = de_drw * w[c] / r_w;
            g[c] = -gu - gw;
            g[3 + c] = gu - gv;
            g[6 + c] = gv + gw;
        }
        Ok((e, g))
    }
}

/// Both molecular alignments must converge cleanly on nonlinear asymmetric molecules without stalling on rigid torques.
#[test]
fn both_molecular_alignments_converge_on_nonlinear_asymmetric_molecule() {
    let e_level = 0.4_f64;
    let s_turn = (1.0 / e_level).sqrt().acosh();
    let n_img = 9;
    let mut seed = Array2::zeros((n_img, 9));
    for i in 0..n_img {
        let frac = i as f64 / (n_img - 1) as f64;
        let s = -s_turn + 2.0 * s_turn * frac;
        let r_u = 2.0 + s;
        let r_v = 2.0 - s;
        let r_w = 3.2;
        let x_m = (r_u * r_u + r_w * r_w - r_v * r_v) / (2.0 * r_w);
        let y_m = (r_u * r_u - x_m * x_m).max(0.01_f64).sqrt();
        seed[(i, 0)] = -0.5 * r_w;
        seed[(i, 3)] = -0.5 * r_w + x_m;
        seed[(i, 4)] = y_m;
        seed[(i, 6)] = 0.5 * r_w;
    }

    let base_masses = Masses::molecule(&[1.0, 16.0, 2.0]).unwrap();
    let mut actions = Vec::new();
    for adjacent in [false, true] {
        let masses = base_masses.clone().with_adjacent_alignment(adjacent);
        let mut cfg = LinebConfig::new(1e-4, 1e-4);
        cfg.spring = 0.2;
        cfg.time_step = 0.05;
        let mut session = LinebSession::new(cfg, masses, seed.clone(), e_level).unwrap();
        let mut last_report = None;
        for _ in 0..1000 {
            let report = session.step(&BentAsymmetricTransfer).unwrap();
            let done = report.status == LinebStatus::Converged;
            last_report = Some(report);
            if done {
                break;
            }
        }
        let report = last_report.unwrap();
        assert_eq!(
            report.status,
            LinebStatus::Converged,
            "adjacent_alignment={adjacent} stalled at perp={:e}, opt={:e}",
            report.perp_max,
            report.opt_max
        );
        let path = session.path(&BentAsymmetricTransfer).unwrap();
        actions.push(path.action);
    }
    // Global alignment to image 0 leaves residual rigid rotation between
    // adjacent images along a curved path, so its chord length (and action)
    // is slightly larger than the pairwise Kabsch quotient geodesic.
    assert!(
        actions[0] >= actions[1] && (actions[0] - actions[1]) / actions[1] < 0.01,
        "unexpected action gap between default and adjacent alignment: {:?} vs {:?}",
        actions[0],
        actions[1]
    );
}

/// What acts on [`BentAsymmetricTransfer`] from outside.
#[derive(Clone, Copy, Debug)]
enum Outside {
    Nothing,
    /// A soft trap for the centre of mass, where the molecule rests and feels no
    /// force. It can turn.
    Trap,
    /// A uniform field on three charges with the sum zero. It can move.
    Field,
    /// A wall that attracts from afar and repels nearby.
    Wall,
    /// A spring on each atom, with another stiffness along each axis.
    Springs,
}

struct Placed(Outside);

const PLACED_MASSES: [f64; 3] = [1.0, 16.0, 2.0];

impl PointSurface for Placed {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (mut energy, mut g) = BentAsymmetricTransfer.eval(x)?;
        match self.0 {
            Outside::Nothing => {}
            Outside::Trap => {
                let share = PLACED_MASSES.map(|m| m / PLACED_MASSES.iter().sum::<f64>());
                for k in 0..3 {
                    let com: f64 = (0..3).map(|a| share[a] * x[3 * a + k]).sum();
                    energy += 0.01 * com * com;
                    for a in 0..3 {
                        g[3 * a + k] += 0.02 * share[a] * com;
                    }
                }
            }
            Outside::Field => {
                for (a, charge) in [0.05, -0.1, 0.05].into_iter().enumerate() {
                    energy += charge * x[3 * a + 1];
                    g[3 * a + 1] += charge;
                }
            }
            Outside::Wall => {
                for a in 0..3 {
                    let near = (-(x[3 * a + 2] + 1.0)).exp();
                    energy += 0.1 * near * (near - 2.0 * (-1.0_f64).exp());
                    g[3 * a + 2] -= 0.2 * near * (near - (-1.0_f64).exp());
                }
            }
            Outside::Springs => {
                for i in 0..9 {
                    let stiffness = 0.05 * (1 + i % 3) as f64;
                    energy += 0.5 * stiffness * x[i] * x[i];
                    g[i] += stiffness * x[i];
                }
            }
        }
        Ok((energy, g))
    }
}

/// The path of [`Placed`] from a seed whose centre of mass is at the origin.
fn placed_path(outside: Outside, masses: Masses) -> rginstanton::LinebPath {
    let level = 0.4_f64;
    let turn = (1.0 / level).sqrt().acosh();
    let seed = Array2::from_shape_fn((9, 9), |(i, k)| {
        let s = 0.7 * turn * (i as f64 / 4.0 - 1.0);
        let (u, v, w) = (2.0 + s, 2.0 - s, 3.2);
        let along = (u * u + w * w - v * v) / (2.0 * w);
        let x = [
            0.0,
            0.0,
            0.0,
            along,
            (u * u - along * along).sqrt(),
            0.0,
            w,
            0.0,
            0.0,
        ];
        let com = (0..3)
            .map(|a| PLACED_MASSES[a] * x[3 * a + k % 3])
            .sum::<f64>()
            / PLACED_MASSES.iter().sum::<f64>();
        x[k] - com
    });
    let config = LinebConfig::new(1e-3, 1e-3)
        .with_spring(0.2)
        .with_time_step(0.05);
    let mut session = LinebSession::new(config, masses, seed, level).unwrap();
    let report = session.run(&Placed(outside), 5000).unwrap();
    assert_eq!(report.status, LinebStatus::Converged, "{outside:?}");
    session.path(&Placed(outside)).unwrap()
}

/// [`Placed`] with an error of up to `noise` in the forces, which changes from
/// point to point, and without values farther than `edge` from the plane of the
/// path.
struct Measured {
    outside: Outside,
    noise: f64,
    edge: f64,
    calls: AtomicUsize,
}

impl Measured {
    fn new(outside: Outside, noise: f64) -> Self {
        Self {
            outside,
            noise,
            edge: f64::INFINITY,
            calls: AtomicUsize::new(0),
        }
    }
}

impl PointSurface for Measured {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if x.iter().skip(2).step_by(3).any(|z| z.abs() > self.edge) {
            return Err(SaddleError::Invalid("outside of the table".into()));
        }
        let (energy, mut g) = Placed(self.outside).eval(x)?;
        let place: f64 = x.iter().zip(1..).map(|(x, i)| x * f64::from(i)).sum();
        for (i, g) in g.iter_mut().enumerate() {
            *g += self.noise * (1e9 * place + (i * i) as f64).sin();
        }
        Ok((energy, g))
    }
}

fn placed_coordinates() -> Masses {
    let each = Array1::from_shape_fn(9, |i| PLACED_MASSES[i / 3]);
    Masses::coordinates(each.view()).unwrap()
}

/// How an error names these free motions.
fn told_free(shifts: &[[f64; 3]], turns: &[[f64; 3]]) -> String {
    let names = |verb: &str, rows: &[[f64; 3]]| match rows.len() {
        0 => None,
        3 => Some(format!("{verb} any axis")),
        _ => {
            let rows = rows
                .iter()
                .map(|[x, y, z]| format!("({x:.2}, {y:.2}, {z:.2})"));
            Some(format!("{verb} {}", rows.collect::<Vec<_>>().join(" and ")))
        }
    };
    let free: Vec<_> = [names("moves along", shifts), names("turns about", turns)]
        .into_iter()
        .flatten()
        .collect();
    match shifts.len() + turns.len() {
        6 => "when the molecule moves or turns, so".into(),
        _ => format!("when the molecule {}, so", free.join(" and ")),
    }
}

/// Without [`Masses::molecule`] the rigid motions that nothing holds count as
/// vibrations without a frequency. The rate names them, or the error of one with
/// more than one direction down does, also with noise in the forces. It asks the surface only about a molecule without alignment.
#[test]
fn the_rate_names_the_free_motions_of_a_molecule_without_alignment() {
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let coordinates = placed_coordinates();
    let molecule = Masses::molecule(&PLACED_MASSES).unwrap();
    for (outside, masses, shifts, turns) in [
        (Outside::Nothing, &coordinates, vec![x, y, z], vec![x, y, z]),
        (Outside::Nothing, &molecule, vec![], vec![]),
        (Outside::Trap, &coordinates, vec![], vec![x, y, z]),
        (Outside::Field, &coordinates, vec![x, y, z], vec![y]),
        (Outside::Wall, &coordinates, vec![x, y], vec![z]),
        (Outside::Springs, &coordinates, vec![], vec![]),
    ] {
        let path = placed_path(outside, masses.clone());
        let all = shifts.len() + turns.len() == 6;
        for (beads, noise) in [(32, 0.0), (33, 0.0), (32, 1e-6), (32, 1e-5)] {
            let case = format!("{outside:?}, {beads} beads, noise {noise}");
            let surface = Measured::new(outside, noise);
            let mut rates = vec![(hqtst_rate(&surface, &path, beads), surface)];
            #[cfg(feature = "lineb-interpolated-hessian")]
            {
                let surface = Measured::new(outside, noise);
                let rate = hqtst_rate_interpolated_hessian(&surface, &path, beads);
                rates.push((rate, surface));
            }
            for (rate, surface) in rates {
                let rate = match rate {
                    Ok(rate) => rate,
                    Err(error) => {
                        let error = error.to_string();
                        assert!(
                            shifts.len() + turns.len() > 0
                                && error.contains(&told_free(&shifts, &turns)),
                            "{case}: {error}"
                        );
                        continue;
                    }
                };
                assert_eq!(rate.evaluations, surface.calls.into_inner(), "{case}");
                let (free, asked) = (&rate.free_motions, rate.motion_evaluations);
                assert_eq!(rate.free_molecule, all, "{case}: {free:?}");
                assert_eq!(free.count, shifts.len() + turns.len(), "{case}: {free:?}");
                for (found, right) in [(&free.shifts, &shifts), (&free.turns, &turns)] {
                    assert_eq!(found.len(), right.len(), "{case}: {free:?}");
                    for (a, b) in found.iter().flatten().zip(right.iter().flatten()) {
                        assert!((a - b).abs() < 0.02, "{case}: {free:?}");
                    }
                }
                let most = if std::ptr::eq(masses, &molecule) {
                    0
                } else {
                    12
                };
                assert!(asked <= most, "{case}: {asked}");
                assert!(!all || asked == 6, "{case}: {asked}");
            }
        }
    }
}

/// The copies of the molecule may lie where a surface has no values. The rate
/// does not need them, and its error names a free molecule as one cause of many.
#[test]
fn a_rate_does_not_fail_with_a_moved_copy() {
    let path = placed_path(Outside::Nothing, placed_coordinates());
    let whole = Measured::new(Outside::Nothing, 0.0);
    let mut table = Measured::new(Outside::Nothing, 0.0);
    table.edge = 0.1;
    let stops = |surface: &Measured| hqtst_rate(surface, &path, 16).unwrap_err().to_string();
    let (whole, table) = (stops(&whole), stops(&table));
    assert!(
        whole.contains("when the molecule moves or turns"),
        "{whole}"
    );
    assert!(
        table.contains("as in a molecule without molecular=True"),
        "{table}"
    );
    let modes = |text: &str| text.split(". ").next().unwrap().to_owned();
    assert_eq!(modes(&whole), modes(&table));
}

/// A linear molecule has no turn about its axis.
#[test]
fn a_linear_molecule_has_five_free_motions() {
    struct Pair {
        wall: f64,
    }
    impl PointSurface for Pair {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let d = [0, 1, 2].map(|k| x[3 + k] - x[k]);
            let bond = d.iter().map(|d| d * d).sum::<f64>().sqrt();
            let (height, slope) = (1.0 / (bond - 2.0).cosh().powi(2), (bond - 2.0).tanh());
            let mut g = Array1::zeros(6);
            let mut energy = height;
            for k in 0..3 {
                g[3 + k] = -2.0 * height * slope * d[k] / bond;
                g[k] = -g[3 + k];
            }
            for i in [2, 5] {
                energy += 0.5 * self.wall * x[i] * x[i];
                g[i] += self.wall * x[i];
            }
            Ok((energy, g))
        }
    }
    let end = 0.9 * 2.0_f64.acosh();
    let seed = Array2::from_shape_fn((9, 6), |(i, k)| match k {
        3 => 2.0 + end * (i as f64 / 4.0 - 1.0),
        _ => 0.0,
    });
    let masses = Masses::coordinates(ndarray::array![4.0, 4.0, 4.0, 1.0, 1.0, 1.0].view()).unwrap();
    for (wall, count, text) in [
        (
            0.0,
            5,
            "moves along any axis and turns about (0.00, 1.00, 0.00) and (0.00, 0.00, 1.00)",
        ),
        (
            0.1,
            3,
            "moves along (1.00, 0.00, 0.00) and (0.00, 1.00, 0.00) and turns about (0.00, 0.00, 1.00)",
        ),
    ] {
        let config = LinebConfig::new(1e-2, 1e-2).with_endpoint_convergence(true);
        let mut session = LinebSession::new(config, masses.clone(), seed.clone(), 0.25).unwrap();
        let report = session.run(&Pair { wall }, 5000).unwrap();
        assert_eq!(report.status, LinebStatus::Converged);
        let path = session.path(&Pair { wall }).unwrap();
        let rate = match hqtst_rate(&Pair { wall }, &path, 8) {
            Ok(rate) => rate,
            Err(error) => {
                let named = if count == 5 { "moves or turns" } else { text };
                assert!(error.to_string().contains(named), "{error}");
                continue;
            }
        };
        assert_eq!(rate.free_motions.count, count);
        let told = rate.log_rate_path_error.is_some();
        assert_eq!(rate.path_error_is_lower_limit, told, "{rate:?}");
        assert_eq!(rate.free_molecule, count == 5);
        assert_eq!(rate.free_motions.to_string(), text);
    }
}

/// Measuring a path whose unrefined endpoints still sit strictly above `E`
/// must not trigger a bisection storm at `u = 0`.
#[test]
fn unrefined_endpoints_above_energy_do_not_stall_end_clock() {
    struct CountingEckart(AtomicUsize);
    impl PointSurface for CountingEckart {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Eckart.eval(x)
        }
    }
    let e_level = 0.25;
    // Endpoints at x = ±0.8 have V(±0.8) ≈ 0.560 > E = 0.25 (strictly above E).
    let band = ndarray::array![[-0.8], [-0.4], [0.0], [0.4], [0.8]];
    let masses = Masses::coordinates(ndarray::array![1.0].view()).unwrap();
    let session = LinebSession::new(LinebConfig::new(1e-8, 1e-8), masses, band, e_level).unwrap();
    let surf = CountingEckart(AtomicUsize::new(0));
    let path = session.path(&surf).unwrap();
    let calls = surf.0.load(Ordering::Relaxed);
    assert!(path.action.is_finite() && path.half_period.is_finite());
    assert!(
        calls < 260,
        "end_clock bisected discontinuity at u=0: {calls} evaluations"
    );
}

#[test]
fn all_force_driven_rgmin_methods_and_options_converge_on_eckart() {
    let e_level = 0.25;
    let seed = ndarray::array![[-1.6], [-0.8], [0.0], [0.8], [1.6]];
    let masses = Masses::coordinates(ndarray::array![1.0].view()).unwrap();
    let cases = [
        ("fire2", LinebConfig::new(1e-5, 1e-5)),
        (
            "fire2_guenole2020",
            LinebConfig::new(1e-5, 1e-5).with_fire_variant(rgmin::FireVariant::Guenole2020),
        ),
        (
            "fire1",
            LinebConfig::new(1e-5, 1e-5).with_method(rgmin::Method::fire(rgmin::FireKind::V1)),
        ),
        (
            "lbfgs",
            LinebConfig::new(1e-5, 1e-5).with_method(rgmin::Method::lbfgs_with_memory(8)),
        ),
        (
            "lbfgs_h0",
            LinebConfig::new(1e-5, 1e-5)
                .with_method(rgmin::Method::lbfgs_with_memory(8))
                .with_lbfgs_h0(0.2),
        ),
        (
            "bb",
            LinebConfig::new(1e-5, 1e-5).with_method(rgmin::Method::Bb),
        ),
        (
            "quickmin",
            LinebConfig::new(1e-5, 1e-5)
                .with_method(rgmin::Method::QuickMin)
                .with_quickmin_adapt(false),
        ),
        (
            "ode12r",
            LinebConfig::new(1e-5, 1e-5).with_method(rgmin::Method::Ode12r),
        ),
    ];
    let mut reference_action = None;
    for (name, cfg) in cases {
        let mut session = LinebSession::new(cfg, masses.clone(), seed.clone(), e_level).unwrap();
        let report = session.run(&Eckart, 600).unwrap();
        assert_eq!(
            report.status,
            LinebStatus::Converged,
            "rgmin method {name} did not converge: opt={:e} perp={:e}",
            report.opt_max,
            report.perp_max
        );
        let path = session.path(&Eckart).unwrap();
        match reference_action {
            None => reference_action = Some(path.action),
            Some(ref_w) => assert!(
                (path.action - ref_w).abs() < 1e-4,
                "{name} action {} differs from reference {ref_w}",
                path.action
            ),
        }
    }

    // Method-specific option mismatch checks.
    assert!(
        LinebSession::new(
            LinebConfig::new(1e-5, 1e-5).with_lbfgs_h0(0.2),
            masses.clone(),
            seed.clone(),
            e_level,
        )
        .is_err()
    );
    assert!(
        LinebSession::new(
            LinebConfig::new(1e-5, 1e-5)
                .with_method(rgmin::Method::lbfgs())
                .with_fire_variant(rgmin::FireVariant::Guenole2020),
            masses.clone(),
            seed.clone(),
            e_level,
        )
        .is_err()
    );
    assert!(
        LinebSession::new(
            LinebConfig::new(1e-5, 1e-5).with_quickmin_adapt(true),
            masses,
            seed,
            e_level,
        )
        .is_err()
    );
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn support_subset_hessians_match_full_interpolated_rate_with_fewer_stencils() {
    use rginstanton::{
        hqtst_rate_from_support_hessians, hqtst_rate_interpolated_hessian_observed,
        hqtst_rate_interpolated_hessian_supports,
    };

    let e_level = 0.25;
    let seed = ndarray::Array2::from_shape_fn((9, 1), |(i, _)| -1.5 + 3.0 * (i as f64) / 8.0);
    let masses = Masses::coordinates(ndarray::array![1.0].view()).unwrap();
    let cfg = LinebConfig::new(1e-5, 1e-5).with_fire_variant(rgmin::FireVariant::Guenole2020);
    let mut session = LinebSession::new(cfg, masses, seed, e_level).unwrap();
    let report = session.run(&Eckart, 600).unwrap();
    assert_eq!(report.status, LinebStatus::Converged);
    let path = session.path(&Eckart).unwrap();

    let (full_rate, _) =
        hqtst_rate_interpolated_hessian_observed(&Eckart, &path, 32, Some(1e-4), false).unwrap();
    let supports = [0usize, 2, 4, 6, 8];
    let (sub_rate, _) =
        hqtst_rate_interpolated_hessian_supports(&Eckart, &path, 32, &supports, Some(1e-4), false)
            .unwrap();
    assert_eq!(sub_rate.negative_modes, 1);
    assert_eq!(sub_rate.curvature_evaluations, 5 * 2);
    assert_eq!(full_rate.curvature_evaluations, 9 * 2);
    assert!(
        (sub_rate.log_rate_over_reactant - full_rate.log_rate_over_reactant).abs() < 1e-2,
        "5-support subset rate {} vs full rate {}",
        sub_rate.log_rate_over_reactant,
        full_rate.log_rate_over_reactant
    );
    let finer_supports = [0usize, 1, 2, 4, 6, 7, 8];
    let (finer_rate, _) = hqtst_rate_interpolated_hessian_supports(
        &Eckart,
        &path,
        32,
        &finer_supports,
        Some(1e-4),
        false,
    )
    .unwrap();
    assert_eq!(finer_rate.curvature_evaluations, 7 * 2);
    assert!(
        (finer_rate.log_rate_over_reactant - full_rate.log_rate_over_reactant).abs()
            < (sub_rate.log_rate_over_reactant - full_rate.log_rate_over_reactant).abs(),
        "7-support rate {} should tighten over 5-support rate {} toward full {}",
        finer_rate.log_rate_over_reactant,
        sub_rate.log_rate_over_reactant,
        full_rate.log_rate_over_reactant
    );

    // Analytic Eckart second derivatives supplied directly at the 5 supports.
    let analytic: Vec<ndarray::Array2<f64>> = supports
        .iter()
        .map(|&idx| {
            let x = path.cartesian[(idx, 0)];
            let s = 1.0 / x.cosh();
            let t = x.tanh();
            let h = 2.0 * s * s * (3.0 * t * t - 1.0);
            ndarray::array![[h]]
        })
        .collect();
    let supplied =
        hqtst_rate_from_support_hessians(&Eckart, &path, 32, &supports, &analytic).unwrap();
    assert_eq!(supplied.negative_modes, 1);
    assert_eq!(supplied.curvature_evaluations, 0);
    assert!((supplied.log_rate_over_reactant - sub_rate.log_rate_over_reactant).abs() < 1e-6);

    // Invalid support lists are rejected.
    assert!(
        hqtst_rate_from_support_hessians(&Eckart, &path, 32, &[1, 4, 8], &analytic[..3]).is_err()
    );
    assert!(
        hqtst_rate_from_support_hessians(&Eckart, &path, 32, &[0, 4, 7], &analytic[..3]).is_err()
    );
    assert!(
        hqtst_rate_from_support_hessians(&Eckart, &path, 32, &[0, 4, 4, 8], &analytic[..4])
            .is_err()
    );
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn ward_support_hessians_match_full_interpolated_rate_on_molecular_surface() {
    use rginstanton::{
        WardStencil, hqtst_rate_interpolated_hessian_supports,
        hqtst_rate_ward_interpolated_hessian_supports,
    };

    /// Smooth SE(3)-invariant 3-atom nonlinear H-transfer surface.
    struct BentTriatomic;

    impl PointSurface for BentTriatomic {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let d02 = [x[0] - x[6], x[1] - x[7], x[2] - x[8]];
            let d01 = [x[0] - x[3], x[1] - x[4], x[2] - x[5]];
            let d12 = [x[3] - x[6], x[4] - x[7], x[5] - x[8]];
            let r02_sq = d02[0] * d02[0] + d02[1] * d02[1] + d02[2] * d02[2];
            let r01_sq = d01[0] * d01[0] + d01[1] * d01[1] + d01[2] * d01[2];
            let r12_sq = d12[0] * d12[0] + d12[1] * d12[1] + d12[2] * d12[2];

            let c02 = r02_sq - 5.76;
            let csum = (r01_sq + r12_sq) - 4.4;
            let q = (r01_sq - r12_sq) / 2.4;
            let s = 1.0 / q.cosh();
            let e_bar = s * s;
            let de_dq = -2.0 * e_bar * q.tanh();

            let energy = 4.0 * c02 * c02 + 2.0 * csum * csum + e_bar;
            let w02 = 16.0 * c02;
            let w01 = 8.0 * csum + 2.0 * de_dq / 2.4;
            let w12 = 8.0 * csum - 2.0 * de_dq / 2.4;

            let mut g = Array1::zeros(9);
            for p in 0..3 {
                g[p] = w02 * d02[p] + w01 * d01[p];
                g[3 + p] = -w01 * d01[p] + w12 * d12[p];
                g[6 + p] = -w02 * d02[p] - w12 * d12[p];
            }
            Ok((energy, g))
        }
    }

    let n_images = 9usize;
    let mut seed = Array2::zeros((n_images, 9));
    for i in 0..n_images {
        let u = -0.66 + 1.32 * (i as f64) / ((n_images - 1) as f64);
        let y = (0.76 - u * u).sqrt();
        // Atom 0 at (-1.2, 0, 0), Atom 1 (H) at (u, y, 0), Atom 2 at (1.2, 0, 0)
        seed[(i, 0)] = -1.2;
        seed[(i, 3)] = u;
        seed[(i, 4)] = y;
        seed[(i, 6)] = 1.2;
    }
    let masses = Masses::molecule(&[12.0, 1.0, 12.0]).unwrap();
    let cfg = LinebConfig::new(1e-4, 1e-4).with_fire_variant(rgmin::FireVariant::Guenole2020);
    let mut session = LinebSession::new(cfg, masses, seed, 0.25).unwrap();
    let report = session.run(&BentTriatomic, 1500).unwrap();
    assert_eq!(report.status, LinebStatus::Converged);
    let path = session.path(&BentTriatomic).unwrap();

    let supports = [0usize, 2, 4, 6, 8];
    let step = Some(1e-4);
    let (full_rate, _) =
        hqtst_rate_interpolated_hessian_supports(&BentTriatomic, &path, 32, &supports, step, false)
            .unwrap();
    let (ward_rate, _) = hqtst_rate_ward_interpolated_hessian_supports(
        &BentTriatomic,
        &path,
        32,
        &supports,
        None,
        step,
        WardStencil::Central,
        false,
    )
    .unwrap();

    // Full central difference: 5 supports * 2 * 9 = 90 curvature calls.
    // Ward central difference (fetching 5 base gradients): 5 + 5 * 2 * 3 = 35 calls.
    assert_eq!(full_rate.curvature_evaluations, 5 * 18);
    assert_eq!(ward_rate.curvature_evaluations, 5 + 5 * 6);
    assert_eq!(ward_rate.negative_modes, full_rate.negative_modes);
    assert!(
        (ward_rate.log_rate_over_reactant - full_rate.log_rate_over_reactant).abs() < 1e-6,
        "ward log_rate {} vs full log_rate {}",
        ward_rate.log_rate_over_reactant,
        full_rate.log_rate_over_reactant
    );

    // Reusing base gradients eliminates the 5 base evaluations (30 curvature calls).
    let cached_grads: Vec<Array1<f64>> = supports
        .iter()
        .map(|&idx| BentTriatomic.eval(path.cartesian.row(idx)).unwrap().1)
        .collect();
    let (ward_reused, _) = hqtst_rate_ward_interpolated_hessian_supports(
        &BentTriatomic,
        &path,
        32,
        &supports,
        Some(&cached_grads),
        step,
        WardStencil::FivePointD5,
        false,
    )
    .unwrap();
    assert_eq!(ward_reused.curvature_evaluations, 5 * 12); // 5 * 3 internal * 4
    assert_eq!(ward_reused.negative_modes, full_rate.negative_modes);
    assert!(
        (ward_reused.log_rate_over_reactant - full_rate.log_rate_over_reactant).abs() < 1e-6,
        "ward D5 log_rate {} vs full log_rate {}",
        ward_reused.log_rate_over_reactant,
        full_rate.log_rate_over_reactant
    );
}

#[cfg(feature = "gpridge")]
#[test]
fn multipass_gpridge_oie_active_learning_and_curvature_work_against_libgpridge() {
    use rginstanton::gpridge::{Model, SearchDiagnostics, SearchSettings};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RadialEckart(AtomicUsize);
    impl PointSurface for RadialEckart {
        fn eval(
            &self,
            x: ndarray::ArrayView1<f64>,
        ) -> Result<(f64, ndarray::Array1<f64>), SaddleError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let s = r - 3.0;
            let e = 1.0 / (s.cosh() * s.cosh());
            let c = -2.0 * e * s.tanh() / r;
            Ok((e, ndarray::array![c * x[0], c * x[1], c * x[2]]))
        }
    }

    let n_images = 7;
    let seed = ndarray::Array2::from_shape_fn((n_images, 3), |(i, j)| {
        if j == 0 {
            2.2 + 1.7 * (i as f64) / ((n_images - 1) as f64)
        } else {
            0.0
        }
    });
    let masses = Masses::coordinates(ndarray::array![1.0, 1.0, 1.0].view()).unwrap();
    let cfg = LinebConfig::new(1e-3, 1e-3).with_fire_variant(rgmin::FireVariant::Guenole2020);

    let direct_surf = RadialEckart(AtomicUsize::new(0));
    let mut direct_session =
        LinebSession::new(cfg.clone(), masses.clone(), seed.clone(), 0.25).unwrap();
    let direct_rep = direct_session.run(&direct_surf, 2000).unwrap();
    assert_eq!(direct_rep.status, LinebStatus::Converged);
    let direct_calls = direct_surf.0.load(Ordering::Relaxed);

    let gp_surf = RadialEckart(AtomicUsize::new(0));
    let mut gp_session = LinebSession::new(cfg, masses, seed.clone(), 0.25).unwrap();
    let mut diag = SearchDiagnostics::default();
    let settings = SearchSettings {
        max_iterations: Some(40),
        max_inner_iterations: Some(120),
        max_outer_iterations: Some(8),
        acquisition_batch: Some(2),
        local_window: Some(28),
        judged_append_sigmas: Some(3.0),
        ..Default::default()
    };
    gp_session
        .propose_gpridge(
            &gp_surf,
            &[1],
            &[1],
            &[0.0, 0.0, 0.0],
            &settings,
            400,
            &mut diag,
        )
        .unwrap();
    let gp_rep = gp_session.run(&gp_surf, 2000).unwrap();
    assert_eq!(gp_rep.status, LinebStatus::Converged);
    let gp_calls = gp_surf.0.load(Ordering::Relaxed);
    assert!(diag.model_fits >= 1 && diag.model_predictions > 0 && diag.accepted_proposals >= 1);
    assert!(
        gp_calls < direct_calls,
        "expected multi-pass gpridge ({gp_calls} calls) to beat direct ({direct_calls} calls)"
    );

    // Verify mean_hessian_batch and hessian_trace_variance via TheochemUI/gpridge ABI 1.26.
    let samples: Vec<_> = seed
        .rows()
        .into_iter()
        .map(|row| direct_surf.eval(row).unwrap())
        .collect();
    let model = Model::fit(
        &[1],
        &[1],
        &[0.0, 0.0, 0.0],
        seed.view(),
        &samples,
        &settings,
    )
    .unwrap();
    let hessians = model.mean_hessian_batch(seed.view()).unwrap();
    assert_eq!(hessians.len(), n_images);
    for h in &hessians {
        assert_eq!(h.dim(), (3, 3));
        assert!(h.iter().all(|v| v.is_finite()));
    }
    let eyes: Vec<ndarray::Array2<f64>> = (0..n_images).map(|_| ndarray::Array2::eye(3)).collect();
    let trace_vars = model.hessian_trace_variance(seed.view(), &eyes).unwrap();
    assert_eq!(trace_vars.len(), n_images);
    assert!(trace_vars.iter().all(|&v| v.is_finite() && v >= 0.0));
}

/// `sech^2(x)` with a constant error in its force.
struct Tilted(f64);

impl PointSurface for Tilted {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let height = x[0].cosh().powi(-2);
        let slope = -2.0 * height * x[0].tanh();
        Ok((height, Array1::from_elem(1, slope + self.0)))
    }
}

/// The dynamics follows the forces alone. With an error of one sign it turns
/// before the end of the path, with one of the other sign it arrives too fast.
#[test]
fn errors_of_the_forces_do_not_stop_the_half_period_dynamics() {
    let turn = 2.0_f64.acosh();
    let path = |error, stretch: f64| {
        let images =
            Array2::from_shape_fn((17, 1), |(i, _)| stretch * turn * (i as f64 / 8.0 - 1.0));
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(LinebConfig::new(1e-6, 1e-6), masses, images, 0.25)
            .unwrap()
            .path(&Tilted(error))
    };
    let exact = path(0.0, 1.0).unwrap();
    for error in [1e-6, 1e-4, 1e-2] {
        for sign in [1.0, -1.0] {
            let found = path(sign * error, 1.0).unwrap();
            assert!((found.action - exact.action).abs() < 1e-6);
            let change = found.half_period_dynamics - exact.half_period;
            assert!(change.abs() < 1e-3 + 20.0 * error, "{error}: {change}");
        }
    }
    // Images that begin above the turning point enter with a velocity.
    for (error, stretch) in [(0.3, 1.0), (-0.3, 1.0), (0.9, 0.99), (-0.9, 0.99)] {
        let refused = path(error, stretch).unwrap_err().to_string();
        assert!(
            refused.contains("not the gradient") || refused.contains("into the barrier"),
            "{error}: {refused}"
        );
    }
}

/// `sech^2` with a width of 1 on the left and 8 on the right.
struct SteepSide;

impl PointSurface for SteepSide {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let width = if x[0] < 0.0 { 1.0 } else { 8.0 };
        let height = (x[0] / width).cosh().powi(-2);
        let slope = -2.0 * height * (x[0] / width).tanh() / width;
        Ok((height, Array1::from_elem(1, slope)))
    }
}

/// The images are much further apart than the steep side is wide. A step from
/// their distance jumped over that side: the time was 4.3 times the half period
/// with one Simpson pair per chord, or the motion turned back.
#[test]
fn the_half_period_dynamics_resolves_a_steep_side_between_images() {
    for energy in [0.003, 0.01, 0.03_f64] {
        let turn = energy.recip().sqrt().acosh();
        let exact = 4.5 * std::f64::consts::PI / (2.0 * energy).sqrt();
        for images in [7, 9, 13] {
            for pairs in [1, 2, 4] {
                let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
                    turn * (9.0 * i as f64 / (images - 1) as f64 - 1.0)
                });
                let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
                let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(pairs);
                let case = format!("{energy}, {images} images, {pairs} pairs");
                let path = LinebSession::new(config, masses, seed, energy)
                    .unwrap()
                    .path(&SteepSide)
                    .unwrap_or_else(|refused| panic!("{case}: {refused}"));
                let error = path.half_period_dynamics / exact - 1.0;
                assert!(error.abs() < 0.015, "{case}: off by {error}");
            }
        }
    }
}

/// `sech^2` whose force has an error of up to 1 % of the barrier per length. It
/// is constant over a millionth of the length and random from one to the next.
struct RoughForce(u64);

impl PointSurface for RoughForce {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut bits = (x[0] * 1e6).floor() as i64 as u64 ^ self.0;
        for factor in [0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb] {
            bits = (bits ^ (bits >> 30)).wrapping_mul(factor);
        }
        let error = 0.02 * ((bits >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
        let height = x[0].cosh().powi(-2);
        Ok((
            height,
            Array1::from_elem(1, error - 2.0 * height * x[0].tanh()),
        ))
    }
}

/// Shorter steps resolve the noise and not the barrier, and their number has no
/// bound: some of these paths took between 10^5 and 10^7 evaluations.
#[test]
fn noise_in_the_forces_does_not_multiply_the_half_period_dynamics() {
    let energy = 0.01_f64;
    let turn = energy.recip().sqrt().acosh();
    for seed in 0..12 {
        let images = Array2::from_shape_fn((17, 1), |(i, _)| turn * (i as f64 / 8.0 - 1.0));
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        let path = LinebSession::new(LinebConfig::new(1e-6, 1e-6), masses, images, energy)
            .unwrap()
            .path(&RoughForce(seed))
            .unwrap_or_else(|refused| panic!("{seed}: {refused}"));
        let error = path.half_period_dynamics / path.half_period - 1.0;
        assert!(error.abs() < 0.3, "{seed}: off by {error}");
        let calls = path.calls.dynamics;
        assert!(calls < 20_000, "{seed}: {calls} evaluations");
    }
}

/// Smooth asymmetric barrier `(w + 1)^2 / (w e^-x + e^(x / w))^2`, of height 1
/// at `x = 0`, width 1 on the left and `w` on the right.
struct SmoothSteepSide(f64);

impl PointSurface for SmoothSteepSide {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let w = self.0;
        let left = (-x[0]).exp();
        let right = (x[0] / w).exp();
        let denom = w * left + right;
        let height = (w + 1.0).powi(2) / (denom * denom);
        let slope = -2.0 * height * (-w * left + right / w) / denom;
        Ok((height, Array1::from_elem(1, slope)))
    }
}

/// A coarse motion that turns back on a steep side after a few trials has no
/// finite half period yet and must not cap the refinement that resolves it.
#[test]
fn a_smooth_steep_barrier_that_turns_back_coarsely_is_not_cut_off() {
    let turning = |surface: &SmoothSteepSide, energy: f64, mut lo: f64, mut hi: f64| {
        let v = |x: f64| surface.eval(Array1::from_elem(1, x).view()).unwrap().0 - energy;
        let sign = v(lo) > 0.0;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if (v(mid) > 0.0) == sign {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    for (width, energy, images, pairs) in [(8.0, 0.01, 9, 2), (15.0, 0.03, 7, 2), (40.0, 0.1, 7, 2)]
    {
        let surface = SmoothSteepSide(width);
        let left = turning(&surface, energy, -30.0, 0.0);
        let right = turning(&surface, energy, 0.0, 30.0 * width);
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            left + (right - left) * i as f64 / (images - 1) as f64
        });
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(pairs);
        let path = LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&surface)
            .unwrap_or_else(|refused| panic!("w={width}, E={energy}, p={pairs}: {refused}"));
        let error = path.half_period_dynamics / path.half_period - 1.0;
        assert!(error.abs() < 0.015, "w={width}, E={energy}: off by {error}");
    }
}

/// A surface that stalls during a finer half-period motion must return that
/// stall rather than fall back to the coarser time.
#[test]
fn a_stalled_surface_during_refinement_is_not_swallowed() {
    struct StallingTilted {
        calls: AtomicUsize,
        stall_at: usize,
    }

    impl PointSurface for StallingTilted {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            if self.calls.fetch_add(1, Ordering::Relaxed) >= self.stall_at {
                return Err(SaddleError::Stalled("surface stalled".into()));
            }
            Tilted(0.02).eval(x)
        }
    }

    let turn = 2.0_f64.acosh();
    let images = Array2::from_shape_fn((17, 1), |(i, _)| turn * (i as f64 / 8.0 - 1.0));
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let full = LinebSession::new(
        LinebConfig::new(1e-6, 1e-6),
        masses.clone(),
        images.clone(),
        0.25,
    )
    .unwrap()
    .path(&Tilted(0.02))
    .unwrap();
    let stall = StallingTilted {
        calls: AtomicUsize::new(0),
        stall_at: full.calls.quadrature() + full.calls.dynamics / 2,
    };
    let error = LinebSession::new(LinebConfig::new(1e-6, 1e-6), masses, images, 0.25)
        .unwrap()
        .path(&stall)
        .unwrap_err();
    assert!(
        matches!(error, SaddleError::Stalled(ref message) if message == "surface stalled"),
        "expected surface stall, got {error:?}"
    );
}

/// Two humps of `sech^2(2 (x ± 1))` of the height 0.75, with a constant error
/// in their force. At `E = 0.05` the dip between them is 0.056 above `E`.
struct Humps(f64);

impl PointSurface for Humps {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let hump = |centre: f64| (2.0 * (x[0] - centre)).cosh().powi(-2);
        let slope = |centre: f64| -4.0 * hump(centre) * (2.0 * (x[0] - centre)).tanh();
        let energy = 0.75 * (hump(-1.0) + hump(1.0));
        Ok((
            energy,
            Array1::from_elem(1, 0.75 * (slope(-1.0) + slope(1.0)) + self.0),
        ))
    }
}

/// A motion that turns back at the dip has crossed half the path, and its time
/// is half the half period.
#[test]
fn a_half_period_dynamics_that_turns_back_inside_the_path_is_an_error() {
    let path = |error| {
        let images = Array2::from_shape_fn((33, 1), |(i, _)| 4.0 * i as f64 / 32.0 - 2.0);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(LinebConfig::new(1e-6, 1e-6), masses, images, 0.05)
            .unwrap()
            .path(&Humps(error))
    };
    let exact = path(0.0).unwrap();
    assert!((exact.half_period_dynamics / exact.half_period - 1.0).abs() < 1e-3);
    let refused = path(-0.05).unwrap_err().to_string();
    assert!(refused.contains("turns back"), "{refused}");
}

/// `sech^2(θ)` of the angle `θ = atan2(x, y)`, with `error` added to `dV/dθ`.
struct Bent(f64);

impl PointSurface for Bent {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let angle = q[0].atan2(q[1]);
        let height = angle.cosh().powi(-2);
        let along = -2.0 * height * angle.tanh() + self.0;
        let radius = q[0] * q[0] + q[1] * q[1];
        let gradient = Array1::from_vec(vec![along * q[1] / radius, -along * q[0] / radius]);
        Ok((height, gradient))
    }
}

/// On three images of a circle the spline moves at 0.79 of its parameter at the
/// top of the barrier. Measured in that parameter the barrier looked 1.6 times
/// as high, and a work of the forces off by 0.66 on a barrier of 1.09 passed.
#[test]
fn the_force_drift_of_the_half_period_dynamics_is_measured_in_energy() {
    let path = |error| {
        let turn = 2.0_f64.acosh();
        let images = ndarray::array![
            [-turn.sin(), turn.cos()],
            [0.0, 1.0],
            [turn.sin(), turn.cos()]
        ];
        let masses = Masses::coordinates(Array1::ones(2).view()).unwrap();
        let config = LinebConfig::new(1e-6, 1e-6);
        LinebSession::new(config, masses, images, 0.25)
            .unwrap()
            .path(&Bent(error))
    };
    let exact = path(0.0).unwrap();
    assert!((exact.half_period_dynamics / exact.half_period - 1.0).abs() < 1e-3);
    let refused = path(0.25).unwrap_err().to_string();
    assert!(refused.contains("not the gradient"), "{refused}");
}

/// Images that end 0.6 above `E` enter and leave with a velocity, so forces
/// that do too little work arrive with too little energy instead of turning.
#[test]
fn forces_that_do_too_little_work_are_an_error_of_the_half_period_dynamics() {
    let path = |error| {
        let images = Array2::from_shape_fn((17, 1), |(i, _)| 0.4135 * (i as f64 / 8.0 - 1.0));
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(LinebConfig::new(1e-6, 1e-6), masses, images, 0.25)
            .unwrap()
            .path(&Tilted(error))
    };
    assert!(path(-0.2).is_ok());
    for error in [-0.5, -0.7] {
        let refused = path(error).unwrap_err().to_string();
        assert!(refused.contains("not the gradient"), "{error}: {refused}");
    }
}

/// An Eckart barrier across two harmonic modes, for lengths, masses and
/// energies in units of its own.
#[cfg(feature = "lineb-interpolated-hessian")]
struct Channel;

#[cfg(feature = "lineb-interpolated-hessian")]
impl PointSurface for Channel {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let s = 1.0 / x[0].cosh();
        let gradient = vec![-2.0 * s * s * x[0].tanh(), 2.0 * x[1], 4.0 * x[2]];
        Ok((s * s + x[1] * x[1] + 2.0 * x[2] * x[2], gradient.into()))
    }
}

/// A unit of time enters through the mass and `hbar` alone. The rate per that
/// unit changes by it, and nothing else does.
#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn rates_do_not_depend_on_the_unit_of_time() {
    let turn = 2.0_f64.acosh();
    let rates = |unit: f64| {
        let masses = Masses::coordinates(Array1::from_elem(3, unit * unit).view()).unwrap();
        let mut seed = Array2::zeros((9, 3));
        for i in 0..9 {
            seed[(i, 0)] = turn * (i as f64 / 8.0 - 0.5);
        }
        let config = LinebConfig::new(1e-7, 1e-7)
            .with_spring(0.1 / unit)
            .with_endpoint_scale(0.2 / unit)
            .with_time_step(0.1 * unit.sqrt())
            .with_max_move(0.2 * unit)
            .with_hbar(unit);
        let mut session = LinebSession::from_seed(&Channel, config, masses, seed, 0.25).unwrap();
        let report = session.run(&Channel, 5000).unwrap();
        assert_eq!(report.status, LinebStatus::Converged);
        let path = session.path(&Channel).unwrap();
        [
            hqtst_rate(&Channel, &path, 32).unwrap(),
            hqtst_rate_interpolated_hessian(&Channel, &path, 32).unwrap(),
        ]
        .map(|rate| (rate.log_rate_over_reactant + unit.ln(), rate.negative_modes))
    };
    let expected = rates(1.0);
    for unit in [1e-15, 1e-7, 1e7] {
        for (rate, expected) in rates(unit).into_iter().zip(expected) {
            assert_eq!(rate.1, 1, "unit {unit}");
            let error = (rate.0 - expected.0).abs();
            assert!(error < 1e-6, "unit {unit}: {} {}", rate.0, expected.0);
        }
    }
}

/// `sech^2(x)` with its forces multiplied by a factor and off by a constant.
struct Scaled(f64, f64);

impl PointSurface for Scaled {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let height = x[0].cosh().powi(-2);
        let slope = -2.0 * height * x[0].tanh();
        Ok((height, Array1::from_elem(1, self.0 * slope + self.1)))
    }
}

/// The factors are the wrong sign and the units eV/angstrom, eV/bohr,
/// hartree/angstrom and the reverse of the last two. None of them moves the
/// action much, and all of them give a wrong rate.
#[test]
fn forces_in_wrong_units_are_an_error() {
    let turn = 2.0_f64.acosh();
    let path = |clock, images: usize, factor, offset| {
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            turn * (2.0 * i as f64 / (images - 1) as f64 - 1.0)
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_interpolated_force_clock(clock);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, 0.25)
            .unwrap()
            .path(&Scaled(factor, offset))
    };
    for clock in [false, true] {
        for factor in [-1.0, 51.422, 27.211, 1.8897, 0.52918, 0.036749] {
            for images in [5, 17] {
                let refused = path(clock, images, factor, 0.0).unwrap_err().to_string();
                assert!(
                    refused.contains("do not match the energies"),
                    "{factor}: {refused}"
                );
            }
        }
        for images in [3, 4, 5, 17] {
            assert!(path(clock, images, 1.0, 0.0).is_ok(), "{images} images");
        }
        assert!(path(clock, 17, 0.9, 0.0).is_ok());
    }
    // A constant error does work, but it is no factor.
    assert!(path(true, 17, 1.0, 0.1).is_ok());
}

/// `sech^2` with widths `left` and `right`, and its forces multiplied by a factor.
struct Lopsided {
    factor: f64,
    left: f64,
    right: f64,
}

impl PointSurface for Lopsided {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let width = if x[0] < 0.0 { self.left } else { self.right };
        let height = (x[0] / width).cosh().powi(-2);
        let slope = -2.0 * height * (x[0] / width).tanh() / width;
        Ok((height, Array1::from_elem(1, self.factor * slope)))
    }
}

/// Few images do not resolve the steep side of such a barrier. The check of the
/// forces has to tell that from forces in a wrong unit.
#[test]
fn a_coarse_band_does_not_make_right_forces_wrong() {
    let path = |factor, images: usize, pairs, energy: f64| {
        let turn = energy.recip().sqrt().acosh();
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            turn * (16.0 * i as f64 / (images - 1) as f64 - 1.0)
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(pairs);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&Lopsided {
                factor,
                left: 1.0,
                right: 15.0,
            })
            .map_err(|refused| refused.to_string())
    };
    let blames = |refused: &str| refused.contains("do not match the energies");
    for energy in [0.003, 0.01, 0.03, 0.1, 0.25] {
        for images in 3..=9 {
            for pairs in [1, 2, 4] {
                let case = format!("{energy}, {images} images, {pairs} pairs");
                if let Err(refused) = path(1.0, images, pairs, energy) {
                    assert!(!blames(&refused), "{case}: {refused}");
                }
                assert!(
                    path(27.211, images, pairs, energy).is_err_and(|e| blames(&e)),
                    "{case}"
                );
            }
            assert!(path(1.0, images, 4, energy).is_ok());
            for factor in [0.52918, 1.8897] {
                assert!(path(factor, images, 4, energy).is_err_and(|e| blames(&e)));
            }
        }
    }
}

/// Widths 0.15 and 8. The steep side sits inside one chord. Two coarse
/// estimates of the scale agree far from 1 there, and the check has to keep
/// sampling.
#[test]
fn a_steep_chord_does_not_settle_before_the_panels_reach_it() {
    let energy = 0.01_f64;
    let turn = energy.recip().sqrt().acosh();
    let path = |factor, images: usize, pairs| {
        let (left, right) = (-0.15 * turn, 8.0 * turn);
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            left + (right - left) * i as f64 / (images - 1) as f64
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(pairs);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&Lopsided {
                factor,
                left: 0.15,
                right: 8.0,
            })
            .map(|path| path.action)
            .map_err(|refused| refused.to_string())
    };
    let blames = |refused: &str| refused.contains("do not match the energies");
    for images in [3, 4] {
        for pairs in [1, 4] {
            let case = format!("{images} images, {pairs} pairs");
            let right = path(1.0, images, pairs);
            assert!(right.is_ok(), "{case}: {right:?}");
            for factor in [-1.0, 27.211] {
                assert!(
                    path(factor, images, pairs).is_err_and(|e| blames(&e)),
                    "{case}, {factor}"
                );
            }
        }
    }
}

/// [`Lopsided`] with an error of up to 0.01 in its forces that changes from
/// point to point.
struct Rough(Lopsided);

impl PointSurface for Rough {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let Lopsided {
            factor,
            left,
            right,
        } = self.0;
        let width = if x[0] < 0.0 { left } else { right };
        let height = (x[0] / width).cosh().powi(-2);
        let slope = -2.0 * height * (x[0] / width).tanh() / width;
        let mut bits = x[0].to_bits().wrapping_add(0x9e37_79b9_7f4a_7c15);
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let error = 0.02 * ((bits ^ (bits >> 31)) as f64 / u64::MAX as f64 - 0.5);
        Ok((height, Array1::from_elem(1, factor * (slope + error))))
    }
}

/// An error of the forces can make the steps of the scale shrink by chance
/// while the panels still miss the steep side. Neither right forces nor forces
/// in a wrong unit may be judged from there.
#[test]
fn noisy_forces_on_a_steep_chord_are_judged_once_the_panels_reach_it() {
    let energy = 0.01_f64;
    let turn = energy.recip().sqrt().acosh();
    let path = |factor, images: usize, pairs| {
        let (left, right) = (-0.2 * turn, 15.0 * turn);
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            left + (right - left) * i as f64 / (images - 1) as f64
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(pairs);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&Rough(Lopsided {
                factor,
                left: 0.2,
                right: 15.0,
            }))
            .map(|path| path.action)
            .map_err(|refused| refused.to_string())
    };
    let blames = |refused: &str| refused.contains("do not match the energies");
    for images in [3, 5, 9] {
        for pairs in [1, 4] {
            let case = format!("{images} images, {pairs} pairs");
            if let Err(refused) = path(1.0, images, pairs) {
                assert!(!blames(&refused), "{case}: {refused}");
            }
            for factor in [0.52918, 1.8897, 27.211] {
                assert!(
                    path(factor, images, pairs).is_err_and(|e| blames(&e)),
                    "{case}, {factor}"
                );
            }
        }
    }
}

/// Forces 18 percent away from the gradient are inside the limit. A factor of
/// 1.25 on the same coarse band is not.
#[test]
fn a_force_error_inside_the_limit_stays_inside_on_a_coarse_band() {
    let path = |factor| {
        let energy = 0.003_f64;
        let images = 3;
        let turn = energy.recip().sqrt().acosh();
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            turn * (16.0 * i as f64 / (images - 1) as f64 - 1.0)
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(1);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&Lopsided {
                factor,
                left: 1.0,
                right: 15.0,
            })
            .map(|path| path.action)
            .map_err(|refused| refused.to_string())
    };
    for factor in [1.0, 1.18] {
        assert!(path(factor).is_ok(), "{factor}: {:?}", path(factor));
    }
    let refused = path(1.25).expect_err("a factor of 1.25 is outside the limit");
    assert!(
        refused.contains("do not match the energies") && refused.contains("1.2500"),
        "{refused}"
    );
}

/// A spike narrower than the finest panel is not a measured scale. Right forces
/// stay right when the panels cannot resolve it.
#[test]
fn an_unresolved_spike_does_not_make_right_forces_wrong() {
    let energy = 0.01_f64;
    let turn = energy.recip().sqrt().acosh();
    let seed = Array2::from_shape_fn((3, 1), |(i, _)| match i {
        0 => -0.05 * turn,
        1 => 20.0 * turn,
        _ => 40.0 * turn,
    });
    let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(1);
    let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
    let result = LinebSession::new(config, masses, seed, energy)
        .unwrap()
        .path(&Lopsided {
            factor: 1.0,
            left: 0.05,
            right: 40.0,
        })
        .map(|path| path.action)
        .map_err(|refused| refused.to_string());
    if let Err(refused) = result {
        assert!(!refused.contains("do not match the energies"), "{refused}");
    }
}

/// Until the panels reach a side this steep, each halving moves the scale the
/// same way, and that creep can end far from 1 after 512 panels. One case
/// reaches the peak one halving before the end, and the last three have an
/// error in their forces.
#[test]
fn a_creeping_scale_does_not_make_right_forces_wrong() {
    let cases = [
        (0.003, 0.01, 15.0, 3, false),
        (0.01, 0.01, 15.0, 3, false),
        (0.1, 0.01, 15.0, 4, false),
        (0.005, 0.02, 10.0, 3, false),
        (0.003, 0.005, 8.0, 3, true),
        (0.01, 0.01, 15.0, 3, true),
        (0.005, 0.005, 15.0, 4, true),
    ];
    for (energy, left, right, images, rough) in cases {
        let turn = f64::acosh(1.0 / f64::sqrt(energy));
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            -left * turn + (left + right) * turn * i as f64 / (images - 1) as f64
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(1);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        let session = LinebSession::new(config, masses, seed, energy).unwrap();
        let surface = Lopsided {
            factor: 1.0,
            left,
            right,
        };
        let result = if rough {
            session.path(&Rough(surface)).map(|_| ())
        } else {
            session.path(&surface).map(|_| ())
        };
        if let Err(refused) = result {
            let refused = refused.to_string();
            assert!(
                !refused.contains("do not match the energies"),
                "{energy}, {left} and {right}, {images} images, {rough}: {refused}"
            );
        }
    }
}

/// One Simpson pair for each chord is enough to see a wrong unit of length.
#[test]
fn one_quadrature_pair_shows_forces_in_wrong_units() {
    let turn = 2.0_f64.acosh();
    for factor in [0.52918, 1.8897] {
        for images in [5, 9, 17] {
            let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
                turn * (2.0 * i as f64 / (images - 1) as f64 - 1.0)
            });
            let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(1);
            let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
            let refused = LinebSession::new(config, masses, seed, 0.25)
                .unwrap()
                .path(&Scaled(factor, 0.0))
                .map(|path| path.action)
                .map_err(|refused| refused.to_string());
            assert!(
                refused
                    .as_ref()
                    .is_err_and(|e| e.contains("do not match the energies")),
                "{factor}, {images} images: {refused:?}"
            );
        }
    }
}

fn reported_force_scale(message: &str) -> f64 {
    message
        .split("is ")
        .nth(1)
        .and_then(|tail| tail.split(" times").next())
        .unwrap_or(message)
        .parse()
        .unwrap_or_else(|_| panic!("no force scale in {message}"))
}

/// Widths 0.2 and 15. While the steep side is still missed, each halving
/// changes the scale by about half, and that half-step sits inside the
/// tolerance once the estimate is far from 1. Right forces must not be
/// refused from that crawl, and a unit error must come back near the factor.
#[test]
fn a_half_resolved_steep_side_does_not_settle_on_the_wrong_scale() {
    let energy = 0.01_f64;
    let turn = energy.recip().sqrt().acosh();
    let left = 0.2;
    let right = 15.0;
    let path = |factor, images: usize| {
        let seed = Array2::from_shape_fn((images, 1), |(i, _)| {
            -left * turn + (left + right) * turn * i as f64 / (images - 1) as f64
        });
        let config = LinebConfig::new(1e-6, 1e-6).with_quadrature_pairs(4);
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        LinebSession::new(config, masses, seed, energy)
            .unwrap()
            .path(&Lopsided {
                factor,
                left,
                right,
            })
            .map(|_| ())
            .map_err(|refused| refused.to_string())
    };
    let blames = |refused: &str| refused.contains("do not match the energies");
    for images in [3, 5, 9] {
        if let Err(refused) = path(1.0, images) {
            assert!(!blames(&refused), "{images} images: {refused}");
        }
        for factor in [0.52918, 27.211] {
            let refused = path(factor, images).expect_err(&format!("{factor}, {images} images"));
            assert!(blames(&refused), "{factor}, {images} images: {refused}");
            let scale = reported_force_scale(&refused);
            assert!(
                (scale - factor).abs() <= 0.02 * factor.abs(),
                "{factor}, {images} images reported {scale}"
            );
        }
    }
    let refused = path(1.8897, 5).expect_err("1.8897, 5 images");
    let scale = reported_force_scale(&refused);
    assert!(
        (scale - 1.8897).abs() <= 0.02 * 1.8897,
        "1.8897, 5 images reported {scale}"
    );
}

/// A difference of gradients over a step that the coordinates cannot resolve
/// is zero, or noise.
#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_hessian_step_lost_in_rounding_is_an_error() {
    use rginstanton::{
        WardStencil, cartesian_image_hessian, hqtst_rate_interpolated_hessian_supports,
        hqtst_rate_interpolated_hessian_with_step, hqtst_rate_ward_interpolated_hessian_supports,
        ward_cartesian_hessian_with_symmetry,
    };

    /// An Eckart barrier across two harmonic modes, 4 from the origin.
    struct Away;
    impl PointSurface for Away {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let s = 1.0 / (x[0] - 4.0).cosh();
            let gradient = vec![-2.0 * s * s * (x[0] - 4.0).tanh(), 2.0 * x[1], 4.0 * x[2]];
            Ok((s * s + x[1] * x[1] + 2.0 * x[2] * x[2], gradient.into()))
        }
    }

    let turn = 2.0_f64.acosh();
    let masses = Masses::coordinates(Array1::from_elem(3, 1.0).view()).unwrap();
    let mut seed = Array2::zeros((9, 3));
    for i in 0..9 {
        seed[(i, 0)] = 4.0 + turn * (i as f64 / 8.0 - 0.5);
    }
    let config = LinebConfig::new(1e-7, 1e-7);
    let mut session = LinebSession::from_seed(&Away, config, masses.clone(), seed, 0.25).unwrap();
    session.run(&Away, 5000).unwrap();
    let path = session.path(&Away).unwrap();

    let image = path.cartesian.row(0);
    let all: Vec<_> = (0..9).collect();
    let rates = |step| {
        [
            hqtst_rate_interpolated_hessian_with_step(&Away, &path, 32, step),
            hqtst_rate_interpolated_hessian_supports(&Away, &path, 32, &all, Some(step), false)
                .map(|(rate, _)| rate),
            hqtst_rate_ward_interpolated_hessian_supports(
                &Away,
                &path,
                32,
                &all,
                None,
                Some(step),
                WardStencil::Central,
                false,
            )
            .map(|(rate, _)| rate),
        ]
    };
    let expected = rates(1e-4)[0].as_ref().unwrap().log_rate_over_reactant;
    for rate in rates(6e-11) {
        assert!((rate.unwrap().log_rate_over_reactant - expected).abs() < 1e-3);
    }
    for step in [1e-11, 1e-15, 1e-17, 1e-300] {
        let ward = ward_cartesian_hessian_with_symmetry(
            &Away,
            &masses,
            image,
            None,
            step,
            WardStencil::FivePointD5,
            false,
        );
        let errors = rates(step)
            .into_iter()
            .map(|rate| rate.unwrap_err())
            .chain([cartesian_image_hessian(&Away, image, step).unwrap_err()])
            .chain([ward.unwrap_err()]);
        for error in errors {
            let text = error.to_string();
            assert!(
                text.contains(&format!("the step {step:e} of a Hessian")),
                "{text}"
            );
        }
    }
}

/// Two atoms at a distance of 2 whose bond stretches by `s`, the coordinate of
/// a barrier. `field` holds the first atom at the origin of a fixed surface.
struct Stretch {
    field: f64,
    noise: f64,
    calls: std::sync::atomic::AtomicU64,
}

impl Stretch {
    fn new(field: f64, noise: f64) -> Self {
        Self {
            field,
            noise,
            calls: Default::default(),
        }
    }

    fn seed() -> Array2<f64> {
        let turn = 2.0_f64.acosh();
        Array2::from_shape_fn((9, 6), |(i, k)| match k {
            3 => 2.0 + 0.9 * turn * (i as f64 / 4.0 - 1.0),
            _ => 0.0,
        })
    }
}

impl PointSurface for Stretch {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let d: Vec<f64> = (0..3).map(|k| x[3 + k] - x[k]).collect();
        let bond = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        let height = 1.0 / (bond - 2.0).cosh();
        let slope = -2.0 * height * height * (bond - 2.0).tanh();
        let held: f64 = (0..3).map(|k| x[k] * x[k]).sum();
        let call = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let gradient = Array1::from_shape_fn(6, |i| {
            let pair = slope * d[i % 3] / bond;
            let error = self.noise * ((7 * call + 1) as f64 * (i + 1) as f64).sin();
            error
                + if i < 3 {
                    self.field * x[i] - pair
                } else {
                    pair
                }
        });
        Ok((height * height + 0.5 * self.field * held, gradient))
    }
}

/// The alignment of a molecule drops the net force and torque, which are real
/// on a surface that is fixed in space, also when they vanish on the seed.
#[test]
fn a_molecule_on_a_fixed_surface_is_refused() {
    let config = || LinebConfig::new(1e-2, 1e-2).with_endpoint_convergence(true);
    let free = Masses::molecule(&[4.0, 1.0]).unwrap();
    for masses in [free.clone(), free.with_adjacent_alignment(false)] {
        let session =
            |masses: Masses| LinebSession::new(config(), masses, Stretch::seed(), 0.25).unwrap();
        for field in [0.1, 1.0] {
            let surface = Stretch::new(field, 0.0);
            for error in [
                session(masses.clone()).step(&surface).unwrap_err(),
                session(masses.clone()).path(&surface).unwrap_err(),
            ] {
                let text = error.to_string();
                assert!(text.contains("molecular=False"), "{text}");
            }
        }
        let run = |noise| {
            let surface = Stretch::new(0.0, noise);
            let mut session = session(masses.clone());
            let report = session.run(&surface, 2000).unwrap();
            assert_eq!(report.status, LinebStatus::Converged);
            report.action
        };
        // The net forces are errors here, a hundredth of the largest force.
        assert!((run(0.005) - run(0.0)).abs() < 0.02);
        // Coordinates without alignment take the fixed surface.
        let coordinates =
            Masses::coordinates(Array1::from(vec![4.0, 4.0, 4.0, 1.0, 1.0, 1.0]).view()).unwrap();
        assert!(session(coordinates).step(&Stretch::new(1.0, 0.0)).is_ok());
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn too_many_beads_are_refused_before_a_surface_call() {
    use rginstanton::{
        MAX_BEADS, WardStencil, hqtst_rate_from_support_hessians,
        hqtst_rate_interpolated_hessian_supports, hqtst_rate_ward_interpolated_hessian_supports,
    };
    struct Counting(AtomicUsize);
    impl PointSurface for Counting {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Eckart.eval(x)
        }
    }
    let path = eckart_path();
    let surface = Counting(AtomicUsize::new(0));
    let beads = MAX_BEADS + 1;
    let ends = [0, path.cartesian.nrows() - 1];
    let blocks = vec![Array2::zeros((1, 1)); 2];
    let refusals = [
        hqtst_rate(&surface, &path, beads).unwrap_err(),
        hqtst_rate_interpolated_hessian(&surface, &path, beads).unwrap_err(),
        hqtst_rate_from_support_hessians(&surface, &path, beads, &ends, &blocks).unwrap_err(),
        hqtst_rate_interpolated_hessian_supports(&surface, &path, beads, &ends, None, false)
            .unwrap_err(),
        hqtst_rate_ward_interpolated_hessian_supports(
            &surface,
            &path,
            beads,
            &ends,
            None,
            None,
            WardStencil::Central,
            false,
        )
        .unwrap_err(),
    ];
    for refused in refusals {
        assert!(refused.to_string().contains("65536 beads"), "{refused}");
    }
    assert_eq!(surface.0.load(Ordering::Relaxed), 0);
}

/// [`Eckart`] with normal noise in its energies, drawn anew in each cell of
/// `cell` or, at zero, at each point.
struct NoisyEckart {
    deviation: f64,
    cell: f64,
    draw: u64,
    calls: AtomicUsize,
}

impl NoisyEckart {
    fn new(deviation: f64, cell: f64, draw: u64) -> Self {
        Self {
            deviation,
            cell,
            draw,
            calls: AtomicUsize::new(0),
        }
    }

    fn noise(&self, x: f64) -> f64 {
        let place = if self.cell > 0.0 {
            (x / self.cell).round()
        } else {
            x
        };
        let mut state = place.to_bits() ^ self.draw.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        };
        let sum: f64 = (0..12).map(|_| uniform()).sum();
        self.deviation * (sum - 6.0)
    }

    /// The path at `E = 1/4` with an `opt_tol` of `tolerance`.
    fn path(&self, tolerance: f64) -> Result<rginstanton::LinebPath, SaddleError> {
        let end = 0.5 * 2.0_f64.acosh();
        let images = Array2::from_shape_fn((9, 1), |(i, _)| end * (i as f64 / 4.0 - 1.0));
        let masses = Masses::coordinates(Array1::ones(1).view())?;
        let config = LinebConfig::new(tolerance, tolerance);
        let mut session = LinebSession::new(config, masses, images, 0.25)?;
        let report = session.run(self, 20_000)?;
        assert_eq!(report.status, LinebStatus::Converged);
        session.path(self)
    }
}

impl PointSurface for NoisyEckart {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let (energy, gradient) = Eckart.eval(x)?;
        Ok((energy + self.noise(x[0]), gradient))
    }
}

/// Next to a turning point the noise is all of `V − E`, and a clock that asks
/// for the usual accuracy there halves its step without end.
#[test]
fn noise_in_the_energies_leaves_the_action_and_the_period() {
    let exact = NoisyEckart::new(0.0, 0.0, 0).path(1e-5).unwrap();
    assert_eq!(exact.energy_noise, None);
    for cell in [0.0, 1e-6, 1e-3] {
        for deviation in [1e-13, 1e-10, 1e-7] {
            let mut found = 0;
            for draw in 0..30 {
                let case = format!("deviation {deviation}, cell {cell}, draw {draw}");
                let surface = NoisyEckart::new(deviation, cell, draw);
                let path = surface.path(1e-5).unwrap_or_else(|e| panic!("{case}: {e}"));
                let off = |a: f64, b: f64| (a / b - 1.0).abs();
                assert!(off(path.action, exact.action) < 1e-5, "{case}");
                assert!(off(path.half_period, exact.half_period) < 1e-2, "{case}");
                let calls = path.calls.measure;
                assert!(calls < 3_000, "{case}: {calls} calls");
                if let Some(noise) = path.energy_noise {
                    found += 1;
                    assert!(noise < 20.0 * deviation, "{case}: {noise}");
                    assert!(cell > 0.0 || noise > 0.1 * deviation, "{case}: {noise}");
                }
            }
            if cell == 0.0 && deviation == 1e-7 {
                assert_eq!(found, 30);
            }
        }
    }
}

#[test]
fn a_tolerance_below_the_noise_of_the_energies_is_refused_early() {
    for draw in 0..10 {
        let surface = NoisyEckart::new(1e-5, 0.0, draw);
        let refused = surface.path(1e-8).unwrap_err().to_string();
        assert!(
            refused.contains("the energies carry noise of about"),
            "{refused}"
        );
        assert!(refused.contains("tolerance"), "{refused}");
        let calls = surface.calls.load(Ordering::Relaxed);
        assert!(calls < 9 * 2_000, "{calls} calls");
    }
}

#[test]
fn noise_that_hides_the_end_of_the_path_is_named() {
    let turning = 2.0_f64.acosh();
    for draw in 0..10 {
        let surface = NoisyEckart::new(5e-3, 0.0, draw);
        let images = Array2::from_shape_fn((9, 1), |(i, _)| turning * (i as f64 / 4.0 - 1.0));
        let masses = Masses::coordinates(Array1::ones(1).view()).unwrap();
        let config = LinebConfig::new(0.5, 0.5);
        let session = LinebSession::new(config, masses, images, 0.25).unwrap();
        let refused = session.path(&surface).unwrap_err().to_string();
        assert!(
            refused.contains("the energies carry noise of about"),
            "{refused}"
        );
        let calls = surface.calls.load(Ordering::Relaxed);
        assert!(calls < 3_000, "{calls} calls");
    }
}

/// A barrier along a curved valley.
#[cfg(feature = "lineb-interpolated-hessian")]
struct Valley;

#[cfg(feature = "lineb-interpolated-hessian")]
impl PointSurface for Valley {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (height, side) = (x[0].cosh().powi(-2), 4.0);
        let off = x[1] - 0.6 * height;
        let slope = -2.0 * height * x[0].tanh();
        Ok((
            height + 0.5 * side * off * off,
            Array1::from(vec![slope * (1.0 - 0.6 * side * off), side * off]),
        ))
    }
}

/// The right rate of an unconverged band is the one of the converged bands at
/// its temperature.
#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_rate_tells_how_far_an_unconverged_band_puts_it_off() {
    let band = |energy: f64, side: f64, steps| {
        let turn = 1.02 * energy.powf(-0.5).acosh();
        let seed = Array2::from_shape_fn((21, 2), |(i, k)| {
            let x = turn * (0.1 * i as f64 - 1.0);
            if k == 0 { x } else { side * x.cosh().powi(-2) }
        });
        let mut config = LinebConfig::new(1e-6, 1e-6);
        config.hbar = 0.1;
        let masses = Masses::coordinates(Array1::ones(2).view()).unwrap();
        let mut session = LinebSession::new(config, masses, seed, energy).unwrap();
        let ran = session.run(&Valley, steps).unwrap();
        (session.path(&Valley).unwrap(), ran.status)
    };
    let mut converged = Vec::new();
    for energy in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55] {
        let (path, status) = band(energy, 0.48, 5000);
        assert_eq!(status, LinebStatus::Converged);
        let rate = hqtst_rate_interpolated_hessian(&Valley, &path, 128).unwrap();
        assert!(rate.log_rate_path_error.unwrap() < 0.02, "{rate:?}");
        converged.push((1.0 / rate.temperature, rate.log_rate_over_reactant));
    }
    let right = |x: f64| -> f64 {
        let weight = |a: f64| -> f64 {
            let others = converged.iter().map(|point| point.0).filter(|b| *b != a);
            others.map(|b| (x - b) / (a - b)).product()
        };
        converged.iter().map(|(a, rate)| weight(*a) * rate).sum()
    };
    for steps in [1, 5] {
        let (path, status) = band(0.4, 0.36, steps);
        assert_eq!(status, LinebStatus::Running);
        for rate in [
            hqtst_rate_interpolated_hessian(&Valley, &path, 128).unwrap(),
            hqtst_rate(&Valley, &path, 128).unwrap(),
        ] {
            let off = right(1.0 / rate.temperature) - rate.log_rate_over_reactant;
            let told = rate.log_rate_path_error.unwrap();
            assert!(
                off > 1.0 && (0.8..1.2).contains(&(told / off)),
                "{steps} steps: off by {off}, told {told}"
            );
        }
    }
}

/// A barrier with a soft bend beside it that rests at `REST`.
#[cfg(feature = "lineb-interpolated-hessian")]
struct SoftBend {
    beside: bool,
}

#[cfg(feature = "lineb-interpolated-hessian")]
impl SoftBend {
    const REST: f64 = 0.3;
    const HBAR: f64 = 0.1;
}

#[cfg(feature = "lineb-interpolated-hessian")]
impl PointSurface for SoftBend {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if !self.beside && x[1] < 0.42 {
            return Err(SaddleError::Surface("no forces beside the path".into()));
        }
        let height = x[0].cosh().powi(-2);
        let (stiffness, rest) = (0.02, Self::REST);
        let bent = x[1] * x[1] - rest * rest;
        Ok((
            height + stiffness * bent * bent / (8.0 * rest * rest),
            Array1::from(vec![
                -2.0 * height * x[0].tanh(),
                stiffness * bent * x[1] / (2.0 * rest * rest),
            ]),
        ))
    }
}

/// A band that starts bent by `bend` and has converged to a loose tolerance.
#[cfg(feature = "lineb-interpolated-hessian")]
fn bent_band(bend: f64) -> LinebPath<impl Sized> {
    let energy = 0.4_f64;
    let turn = energy.powf(-0.5).acosh();
    let seed = Array2::from_shape_fn((21, 2), |(i, k)| {
        if k == 0 {
            turn * (0.1 * i as f64 - 1.0)
        } else {
            bend
        }
    });
    let mut config = LinebConfig::new(2.5e-3, 2.5e-3);
    config.hbar = SoftBend::HBAR;
    let masses = Masses::coordinates(Array1::ones(2).view()).unwrap();
    let surface = SoftBend { beside: true };
    let mut session = LinebSession::new(config, masses, seed, energy).unwrap();
    assert_eq!(
        session.run(&surface, 5000).unwrap().status,
        LinebStatus::Converged
    );
    session.path(&surface).unwrap()
}

/// `ln k` without the change of the action with the period.
#[cfg(feature = "lineb-interpolated-hessian")]
fn at_one_period(rate: &HqtstRate) -> f64 {
    rate.log_rate_over_reactant + 0.4 * rate.period / SoftBend::HBAR
}

/// The force of the bend is below 2e-3 and its curvature twice that at rest.
#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_rate_tells_how_far_a_soft_bend_puts_its_prefactor_off() {
    let beside = SoftBend { beside: true };
    let (right, loose) = (bent_band(SoftBend::REST), bent_band(0.45));
    for rate in [hqtst_rate::<SoftBend>, hqtst_rate_interpolated_hessian] {
        let exact = rate(&beside, &right, 32).unwrap();
        let finer = rate(&beside, &right, 256).unwrap();
        let off = (at_one_period(&finer) - at_one_period(&exact)).abs();
        let told = exact.log_rate_path_error.unwrap();
        assert!(
            off > 0.05 && (1.0..1.1).contains(&(told / off)),
            "{off}, {told}"
        );
        assert!(finer.log_rate_path_error.unwrap() < 0.002, "{finer:?}");
        assert!(exact.log_rate_replica_error.unwrap() <= told);
        let odd = rate(&beside, &right, 33).unwrap();
        assert!(odd.path_error_is_lower_limit && odd.log_rate_replica_error.unwrap() > 0.0);
        let rate_there = rate(&beside, &loose, 32).unwrap();
        let off = (at_one_period(&rate_there) - at_one_period(&exact)).abs();
        let told = rate_there.log_rate_path_error.unwrap();
        assert!(
            off > 0.3 && (0.6..1.6).contains(&(told / off)),
            "off by {off}, told {told}"
        );
        assert!(rate_there.path_error_evaluations > 0);
        let alone = rate(&SoftBend { beside: false }, &loose, 32).unwrap();
        assert_eq!(
            alone.log_rate_over_reactant,
            rate_there.log_rate_over_reactant
        );
        assert!(alone.log_rate_path_error.unwrap() < 0.2 * told, "{alone:?}");
        assert!(alone.path_error_is_lower_limit);
        assert!(!rate_there.path_error_is_lower_limit && !exact.path_error_is_lower_limit);
        assert_eq!(
            rate_there.evaluations,
            rate_there.curvature_evaluations
                + rate_there.bead_evaluations
                + rate_there.motion_evaluations
                + rate_there.path_error_evaluations
        );
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_band_far_from_its_ring_has_no_finite_error() {
    let surface = SoftBend { beside: true };
    let exact = hqtst_rate(&surface, &bent_band(SoftBend::REST), 32).unwrap();
    for (plain, relaxed, _) in relaxed_rates(&surface, &bent_band(0.18), 32) {
        let off = |rate: &HqtstRate| (at_one_period(rate) - at_one_period(&exact)).abs();
        assert_eq!(plain.log_rate_path_error, Some(f64::INFINITY));
        assert!(!plain.path_error_is_lower_limit);
        assert!(off(&plain) > 0.3, "{plain:?}");
        assert!(off(&relaxed) < 0.02, "{relaxed:?}");
        assert!(relaxed.log_rate_path_error.unwrap() < 0.1, "{relaxed:?}");
    }
}

/// A soft bend whose forces have noise and end at `edge`.
#[cfg(feature = "lineb-interpolated-hessian")]
struct NoisyBend {
    noise: f64,
    edge: f64,
    calls: AtomicUsize,
}

#[cfg(feature = "lineb-interpolated-hessian")]
impl NoisyBend {
    fn new(noise: f64, edge: f64, draw: usize) -> Self {
        let calls = AtomicUsize::new(draw << 32);
        Self { noise, edge, calls }
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
impl PointSurface for NoisyBend {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x[1] > self.edge {
            return Err(SaddleError::Surface("no forces that far away".into()));
        }
        let (energy, mut gradient) = SoftBend { beside: true }.eval(x)?;
        let mut state = (self.calls.fetch_add(1, Ordering::Relaxed) as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            | 1;
        for value in &mut gradient {
            let mut sum = -6.0;
            for _ in 0..12 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                sum += (state >> 11) as f64 / (1_u64 << 53) as f64;
            }
            *value += self.noise * sum;
        }
        Ok((energy, gradient))
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_rate_tells_what_a_long_step_of_its_hessians_does_to_it() {
    let band = bent_band(SoftBend::REST);
    let quiet = NoisyBend::new(0.0, f64::INFINITY, 1);
    let rate = |surface: &NoisyBend, step: Option<f64>| {
        match step {
            Some(step) => hqtst_rate_interpolated_hessian_with_step(surface, &band, 32, step),
            None => hqtst_rate_interpolated_hessian(surface, &band, 32),
        }
        .unwrap()
    };
    let exact = rate(&quiet, None);
    assert!(exact.log_rate_hessian_error.unwrap() < 1e-4, "{exact:?}");
    let short = rate(&quiet, Some(1e-5));
    assert_eq!(short.path_error_evaluations, exact.path_error_evaluations);
    for step in [0.1, 0.2] {
        let long = rate(&quiet, Some(step));
        let off = (long.log_rate_over_reactant - exact.log_rate_over_reactant).abs();
        let told = long.log_rate_hessian_error.unwrap();
        assert!(
            off > 0.015 && (0.9..1.6).contains(&(told / off)),
            "step {step}: off by {off}, told {told}"
        );
        assert!(long.log_rate_path_error.unwrap() >= told);
        assert!(!long.path_error_is_lower_limit);
        assert!(long.path_error_evaluations >= 4, "{long:?}");
        let blind = rate(&NoisyBend::new(0.0, 0.31 + 1.5 * step, 1), Some(step));
        assert_eq!(blind.log_rate_over_reactant, long.log_rate_over_reactant);
        assert!(blind.log_rate_hessian_error.unwrap() < 0.5 * told);
        assert!(blind.path_error_is_lower_limit);
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_rate_tells_what_noise_in_its_hessians_does_to_it() {
    let band = bent_band(SoftBend::REST);
    let quiet = NoisyBend::new(0.0, f64::INFINITY, 1);
    let (direct, images) = (
        hqtst_rate(&quiet, &band, 32).unwrap(),
        hqtst_rate_interpolated_hessian(&quiet, &band, 32).unwrap(),
    );
    let (mut within, mut square, mut told) = ([0; 2], [0.0; 2], [0.0; 2]);
    let draws = 40;
    for draw in 1..=draws {
        let noisy = NoisyBend::new(2e-5, f64::INFINITY, draw);
        let rates = [
            (hqtst_rate(&noisy, &band, 32).unwrap(), &direct),
            (
                hqtst_rate_interpolated_hessian(&noisy, &band, 32).unwrap(),
                &images,
            ),
        ];
        for (i, (rate, exact)) in rates.iter().enumerate() {
            let off = rate.log_rate_over_reactant - exact.log_rate_over_reactant;
            let error = rate.log_rate_hessian_error.unwrap();
            assert!(rate.log_rate_path_error.unwrap() >= error);
            within[i] += usize::from(off.abs() <= error);
            square[i] += off * off / draws as f64;
            told[i] += error / draws as f64;
        }
    }
    for i in 0..2 {
        let spread = f64::sqrt(square[i]);
        assert!(
            spread > 0.02 && within[i] >= 35 && told[i] < 3.5 * spread,
            "{} of {draws} within {}, spread {spread}",
            within[i],
            told[i]
        );
    }

    let noisy = NoisyBend::new(1e-7, f64::INFINITY, 1);
    let raw: Vec<_> = band
        .cartesian
        .outer_iter()
        .map(|x| cartesian_image_hessian(&noisy, x, 1e-5).unwrap())
        .collect();
    let even: Vec<_> = raw.iter().map(|h| (h + &h.t()) * 0.5).collect();
    let given = |hessians: &[Array2<f64>]| {
        hqtst_rate_from_image_hessians(&quiet, &band, 32, hessians).unwrap()
    };
    let (raw, even) = (given(&raw), given(&even));
    // Only the raw ones show the noise, which then is taken out on average.
    let shift = raw.log_rate_noise_shift;
    let whole = raw.log_rate_over_reactant + shift;
    assert!((whole - even.log_rate_over_reactant).abs() < 1e-12 * whole.abs());
    assert!(shift >= 0.0 && shift < raw.log_rate_hessian_error.unwrap());
    assert_eq!(even.log_rate_noise_shift, 0.0);
    assert!(raw.log_rate_hessian_error.unwrap() > 0.01, "{raw:?}");
    assert_eq!(even.log_rate_hessian_error, Some(0.0));
}

/// A bend that gives its own products.
#[cfg(feature = "lineb-interpolated-hessian")]
struct OwnProducts(SoftBend);

#[cfg(feature = "lineb-interpolated-hessian")]
impl PointSurface for OwnProducts {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.0.eval(x)
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let gradient = |step: f64| self.0.eval((&x + &(&v * step)).view());
        let (up, down) = (gradient(1e-5)?.1, gradient(-1e-5)?.1);
        Ok(Some((up - down) / 2e-5))
    }
}

/// Noise in the forces is divided by the step, and the error of a longer one is
/// taken out.
#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn the_default_step_of_the_hessians_stands_noise_in_the_forces() {
    let band = bent_band(SoftBend::REST);
    let rate = |surface: &NoisyBend, images: bool, step: Option<f64>| -> Result<_, SaddleError> {
        if images {
            let rate = hqtst_rate_interpolated_hessian_observed(surface, &band, 32, step, false)?;
            return Ok(rate.0);
        }
        match step {
            Some(step) => hqtst_rate_with_step(surface, &band, 32, step, false).map(|rate| rate.0),
            None => hqtst_rate(surface, &band, 32),
        }
    };
    let coordinates = band.cartesian.ncols();
    let length: f64 = (1..band.cartesian.nrows())
        .map(|j| &band.cartesian.row(j) - &band.cartesian.row(j - 1))
        .map(|link| link.dot(&link).sqrt())
        .sum();
    let quiet = NoisyBend::new(0.0, f64::INFINITY, 1);
    for (images, places) in [(true, band.cartesian.nrows()), (false, 17)] {
        let exact = rate(&quiet, images, Some(1e-5)).unwrap();
        let ours = rate(&quiet, images, None).unwrap();
        let given = rate(&quiet, images, Some(3e-3 * length)).unwrap();
        let off =
            |rate: &HqtstRate| (rate.log_rate_over_reactant - exact.log_rate_over_reactant).abs();
        assert!(off(&ours) < 0.4 * off(&given), "{ours:?}");
        assert!(ours.log_rate_hessian_error.unwrap() > off(&ours));
        assert_eq!(given.curvature_evaluations, 2 * coordinates * places);
        assert_eq!(ours.curvature_evaluations, 2 * coordinates * (places + 1));
        assert_eq!(exact.path_error_evaluations, ours.path_error_evaluations);

        let draws = 20;
        let (mut long, mut short, mut stopped) = (0.0_f64, 0.0_f64, 0);
        for draw in 1..=draws {
            let noisy = NoisyBend::new(1e-6, f64::INFINITY, draw);
            long = long.max(off(&rate(&noisy, images, None).unwrap()));
            match rate(&noisy, images, Some(1e-5)) {
                Ok(rate) => short += off(&rate) / draws as f64,
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains("Noise in the forces is large"), "{error}");
                    stopped += 1;
                }
            }
        }
        assert!(
            long < 0.01 && short > 0.1 && stopped < draws,
            "{long}, {short} and {stopped} without a rate"
        );

        // The forces end between the first and the second step.
        let highest = band
            .cartesian
            .column(1)
            .iter()
            .fold(f64::MIN, |a, b| a.max(*b));
        let blind = rate(
            &NoisyBend::new(0.0, highest + 4.5e-3 * length, 1),
            images,
            None,
        )
        .unwrap();
        assert_eq!(blind.log_rate_over_reactant, given.log_rate_over_reactant);
        assert!(blind.path_error_is_lower_limit && !ours.path_error_is_lower_limit);
    }
    assert!(hqtst_rate_with_step(&quiet, &band, 32, 1e-13, false).is_err());
    assert!(hqtst_rate_with_step(&quiet, &band, 32, -1e-3, false).is_err());

    let own = OwnProducts(SoftBend { beside: true });
    let ours = hqtst_rate(&own, &band, 32).unwrap();
    let (given, orbit) = hqtst_rate_with_step(&own, &band, 32, 0.1, true).unwrap();
    assert_eq!(ours.log_rate_over_reactant, given.log_rate_over_reactant);
    assert_eq!(ours.curvature_evaluations, given.curvature_evaluations);
    assert_eq!(ours.log_rate_hessian_error, given.log_rate_hessian_error);
    assert_eq!(orbit.unwrap().positions.nrows(), 32);

    let loose = bent_band(0.45);
    let noisy = NoisyBend::new(1e-6, f64::INFINITY, 3);
    let relaxed = |surface: &NoisyBend, step: Option<f64>| {
        hqtst_rate_relaxed_interpolated_hessian(surface, &loose, 32, step)
            .unwrap()
            .0
    };
    let (exact, ours) = (relaxed(&quiet, Some(1e-5)), relaxed(&noisy, None));
    let relaxation =
        |rate: &HqtstRate| matches!(rate.relaxation, Some(RingRelaxation::Relaxed { .. }));
    assert!(relaxation(&exact) && relaxation(&ours), "{ours:?}");
    let off = (ours.log_rate_over_reactant - exact.log_rate_over_reactant).abs();
    assert!(off < 0.01 && off < ours.log_rate_hessian_error.unwrap());

    // Noise makes the rates of the band and of the ring uncertain alike, so it is no
    // reason to keep that of the band.
    let ours = relaxed(&NoisyBend::new(1e-6, f64::INFINITY, 35), Some(3e-5));
    assert!(relaxation(&ours), "{ours:?}");
    assert!(ours.log_rate_hessian_error.unwrap() > 0.3);
    let off = (ours.log_rate_over_reactant - exact.log_rate_over_reactant).abs();
    assert!(off < 0.05, "{off}");
}

/// The three rates that relax their ring, each beside the one that does not.
#[cfg(feature = "lineb-interpolated-hessian")]
fn relaxed_rates(
    surface: &SoftBend,
    path: &LinebPath<impl Sized>,
    beads: usize,
) -> Vec<(HqtstRate, HqtstRate, LinebRateOrbit)> {
    let given: Vec<_> = path
        .cartesian
        .outer_iter()
        .map(|x| cartesian_image_hessian(&SoftBend { beside: true }, x, 1e-5).unwrap())
        .collect();
    let every: Vec<_> = (0..given.len()).collect();
    let plain = [
        hqtst_rate(surface, path, beads),
        hqtst_rate_interpolated_hessian(surface, path, beads),
        hqtst_rate_from_image_hessians(surface, path, beads, &given),
    ];
    let relaxed = [
        hqtst_rate_relaxed(surface, path, beads),
        hqtst_rate_relaxed_interpolated_hessian(surface, path, beads, None),
        hqtst_rate_relaxed_from_support_hessians(surface, path, beads, &every, &given, None),
    ];
    let both = plain.into_iter().zip(relaxed);
    both.map(|(plain, relaxed)| {
        let (relaxed, orbit) = relaxed.unwrap();
        (plain.unwrap(), relaxed, orbit)
    })
    .collect()
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_relaxed_ring_puts_a_soft_bend_in_its_place() {
    let surface = SoftBend { beside: true };
    let exact = hqtst_rate(&surface, &bent_band(SoftBend::REST), 32).unwrap();
    let loose = bent_band(0.45);
    for (plain, relaxed, orbit) in relaxed_rates(&surface, &loose, 32) {
        let off = |rate: &HqtstRate| (at_one_period(rate) - at_one_period(&exact)).abs();
        assert!(off(&plain) > 0.3, "{plain:?}");
        assert!(
            off(&relaxed) < 0.02,
            "off by {}: {relaxed:?}",
            off(&relaxed)
        );
        let more = relaxed.log_rate_path_error.unwrap() - exact.log_rate_path_error.unwrap();
        assert!(more.abs() < 0.01, "{relaxed:?}");
        assert_eq!(
            relaxed.relaxation,
            Some(RingRelaxation::Relaxed {
                band_log_rate: plain.log_rate_over_reactant,
                band_path_error: plain.log_rate_path_error,
            })
        );
        assert_eq!(plain.relaxation, None);
        assert_eq!(relaxed.period, plain.period);
        assert!(relaxed.relaxation_evaluations > 0);
        assert_eq!(
            relaxed.evaluations,
            plain.evaluations + relaxed.relaxation_evaluations
        );
        for bend in orbit.positions.column(1) {
            assert!((bend - SoftBend::REST).abs() < 1e-3, "bent by {bend}");
        }
        assert!(orbit.max_abs_residual < 1e-4, "{}", orbit.max_abs_residual);
    }
}

#[cfg(feature = "lineb-interpolated-hessian")]
#[test]
fn a_ring_that_does_not_relax_keeps_the_rate_of_its_band() {
    let loose = bent_band(0.45);
    for (plain, mut kept, _) in relaxed_rates(&SoftBend { beside: false }, &loose, 32) {
        let Some(RingRelaxation::Kept(reason)) = kept.relaxation.take() else {
            panic!("{kept:?}");
        };
        assert!(reason.contains("no forces beside the path"), "{reason}");
        assert_eq!(
            kept.evaluations,
            plain.evaluations + kept.relaxation_evaluations
        );
        (kept.evaluations, kept.relaxation_evaluations) = (plain.evaluations, 0);
        assert_eq!(format!("{kept:?}"), format!("{plain:?}"));
    }
}

/// Forces with evenly drawn noise up to `size`, the same at the same place.
struct Shaken {
    surface: CollinearTransfer,
    size: f64,
    draw: u64,
}

impl PointSurface for Shaken {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, mut gradient) = self.surface.eval(x)?;
        let mut seed = self.draw;
        let mut next = |bits: u64| {
            seed = (seed ^ bits).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            seed ^= seed >> 29;
            seed
        };
        for value in x {
            next(value.to_bits());
        }
        for value in &mut gradient {
            *value += self.size * ((next(1) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0);
        }
        Ok((energy, gradient))
    }
}

/// Exact forces, and Hessians that are symmetric and have evenly drawn noise up to
/// `size`, the same at the same place.
struct ShakenHessians {
    surface: CollinearTransfer,
    size: f64,
    draw: u64,
}

impl PointSurface for ShakenHessians {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.surface.eval(x)
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let gradient = |step: f64| self.surface.eval((&x + &(&v * step)).view());
        let mut product = (gradient(1e-5)?.1 - gradient(-1e-5)?.1) / 2e-5;
        let of_place = x.iter().fold(self.draw, |seed, value| {
            (seed ^ value.to_bits())
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(29)
        });
        for i in 0..x.len() {
            for k in 0..x.len() {
                let mut seed = of_place ^ (i.min(k) * x.len() + i.max(k)) as u64;
                for _ in 0..2 {
                    seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    seed ^= seed >> 29;
                }
                product[i] += self.size * ((seed >> 11) as f64 / (1_u64 << 52) as f64 - 1.0) * v[k];
            }
        }
        Ok(Some(product))
    }
}

/// The molecule of the band rests bent. The atom that moves between the two
/// others pulls its ring onto a line.
#[test]
fn a_ring_at_rest_on_a_line_has_two_rotations() {
    let surface = || CollinearTransfer {
        k_stretch: 3.0,
        k_bend: 3.0,
        bow: 0.03,
    };
    let (energy, hbar, beads) = (0.5_f64, 0.1, 32);
    let turn = energy.powf(-0.5).acosh();
    let band = |beside: f64| {
        let seed = Array2::from_shape_fn((15, 9), |(i, k)| match k {
            0 => -2.0,
            3 => turn * (i as f64 / 7.0 - 1.0),
            4 => beside,
            6 => 2.0,
            _ => 0.0,
        });
        let mut config = LinebConfig::new(1e-3, 1e-3);
        config.hbar = hbar;
        let masses = Masses::molecule(&[12.0, 1.0, 14.0]).unwrap();
        let mut session = LinebSession::new(config, masses, seed, energy).unwrap();
        let status = session.run(&surface(), 5000).unwrap().status;
        assert_eq!(status, LinebStatus::Converged);
        session.path(&surface()).unwrap()
    };
    let value = |rate: &HqtstRate| rate.log_rate_over_reactant + energy * rate.period / hbar;
    let line = hqtst_rate_relaxed(&surface(), &band(0.0), beads).unwrap().0;
    let bent = band(0.36);
    let plain = hqtst_rate(&surface(), &bent, beads).unwrap();
    assert_eq!((line.modes, plain.modes), (9 * beads - 6, 9 * beads - 7));
    let relaxed = hqtst_rate_relaxed(&surface(), &bent, beads).unwrap().0;
    assert_eq!(relaxed.modes, line.modes);
    let off = value(&relaxed) - value(&line);
    assert!(off.abs() < 0.1, "off by {off}: {relaxed:?}");

    let (mut right, mut open) = (0, 0);
    for draw in 1..=24 {
        let noisy = Shaken {
            surface: surface(),
            size: 1.5e-4,
            draw,
        };
        // The noise can hide this on the band already.
        let Ok(plain) = hqtst_rate(&noisy, &bent, beads) else {
            continue;
        };
        let rate = hqtst_rate_relaxed(&noisy, &bent, beads).unwrap().0;
        match rate.relaxation.as_ref().unwrap() {
            RingRelaxation::Kept(reason) => {
                assert_eq!(rate.log_rate_over_reactant, plain.log_rate_over_reactant);
                assert_eq!(rate.log_rate_path_error, plain.log_rate_path_error);
                open += usize::from(reason.contains("the relaxed ring is linear"));
            }
            _ => {
                let off = (value(&rate) - value(&line)).abs();
                // The error is about twice the standard deviation of the noise.
                let told = 2.0 * rate.log_rate_path_error.unwrap();
                assert!(off < 0.1 + told, "off by {off}: {rate:?}");
                right += 1;
            }
        }
    }
    assert!(right > 0 && open > 0, "{right} relaxed, {open} open");

    let mut named = 0;
    for draw in 1..=12 {
        let noisy = ShakenHessians {
            surface: surface(),
            size: 0.03,
            draw,
        };
        let Ok((rate, _)) = hqtst_rate_relaxed(&noisy, &bent, beads) else {
            continue;
        };
        if let Some(RingRelaxation::Kept(reason)) = &rate.relaxation {
            assert!(!reason.contains("it is open"), "{reason}");
            named += usize::from(reason.contains("noise in the forces hides"));
        }
    }
    assert!(named > 0);
}
