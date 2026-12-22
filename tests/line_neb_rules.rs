//! The rules, quadratures and safeguards of a fixed-energy band, against
//! closed forms and finite differences.

use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    BandSurface, InteriorBelowEnergy, InteriorRestoration, LineNebAction, LineNebConfig,
    LineNebReport, LineNebRule, LineNebSession, LineNebStatus, MeasuredBand, SaddleError,
    SmoothedForces, fixed_energy_action,
};

/// A potential of one image, evaluated row by row.
struct Surface<F>(F);

impl<F> BandSurface for Surface<F>
where
    F: Fn(ArrayView1<'_, f64>) -> (f64, Array1<f64>) + Sync,
{
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.rows().into_iter().enumerate() {
            let (energy, gradient) = (self.0)(row);
            energies[i] = energy;
            gradients.row_mut(i).assign(&gradient);
        }
        Ok(())
    }
}

/// A complex number as its two parts.
type Complex = [f64; 2];

fn times(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn conjugate(a: Complex) -> Complex {
    [a[0], -a[1]]
}

/// A saddle whose tunnelling path at zero energy is known in closed form.
///
/// With `w = u + iv = f(z)` and `f(z) = z + i b z^2 / 2` the potential is
/// `V(z) = |f'(z)|^2 U(w)`, `U = 1 - u^2 / 2 + 2 v^2`. The map is conformal, so
/// `sqrt(2 V) |dz| = sqrt(2 U) |dw|`: the path is the preimage of the straight
/// line from `w = -sqrt(2)` to `sqrt(2)`, and its abbreviated action is `pi`
/// for every `b`. The axes of `z` are turned by 0.37 against those of the
/// mass-scaled coordinates.
struct Saddle {
    bend: f64,
    masses: Array1<f64>,
}

impl Saddle {
    fn new(bend: f64) -> Self {
        Self {
            bend,
            masses: array![2.0, 0.5],
        }
    }

    fn turn() -> Complex {
        [0.37_f64.cos(), 0.37_f64.sin()]
    }

    fn map(&self, z: Complex) -> Complex {
        let square = times(z, z);
        [
            z[0] - 0.5 * self.bend * square[1],
            z[1] + 0.5 * self.bend * square[0],
        ]
    }

    /// `f'(z)`.
    fn stretch(&self, z: Complex) -> Complex {
        [1.0 - self.bend * z[1], self.bend * z[0]]
    }

    /// `2 w / (1 + f')` with `f' = sqrt(1 + 2 i b w)`.
    fn inverse(&self, w: Complex) -> Complex {
        let square = [1.0 - 2.0 * self.bend * w[1], 2.0 * self.bend * w[0]];
        let real = (0.5 * (square[0].hypot(square[1]) + square[0])).sqrt();
        let below = [1.0 + real, 0.5 * square[1] / real];
        let size = below[0] * below[0] + below[1] * below[1];
        times(w, conjugate(below)).map(|part| 2.0 * part / size)
    }

    /// `f(z)` at an image.
    fn read(&self, position: ArrayView1<'_, f64>) -> Complex {
        self.map(self.chart(position))
    }

    fn chart(&self, position: ArrayView1<'_, f64>) -> Complex {
        let q = [0, 1].map(|c| position[c] * self.masses[c].sqrt());
        times(q, conjugate(Self::turn()))
    }

    /// Images at the points `w(s)` for equal steps of `s` from 0 to 1.
    fn band(&self, images: usize, w: impl Fn(f64) -> Complex) -> Array2<f64> {
        let points: Vec<Complex> = (0..images)
            .map(|i| {
                let z = self.inverse(w(i as f64 / (images - 1) as f64));
                times(z, Self::turn())
            })
            .collect();
        Array2::from_shape_fn((images, 2), |(i, c)| points[i][c] / self.masses[c].sqrt())
    }

    /// A band next to the path, with its ends inside the barrier.
    fn seed(&self, images: usize) -> Array2<f64> {
        self.band(images, |s| {
            [-1.2 + 2.4 * s, 0.04 * (1.0 + 0.2 * (PI * s).sin())]
        })
    }

    /// Integral of `f(u) |dz| / sqrt(2 V)` along the path. With
    /// `u = sqrt(2) sin(t)` it is that of `f / |f'|^2` over `t`, smooth and
    /// periodic, for which equal steps are the best rule.
    fn along(&self, f: impl Fn(f64) -> f64) -> f64 {
        let nodes = 200;
        let step = PI / nodes as f64;
        let sum: f64 = (0..nodes)
            .map(|i| {
                let u = SQRT_2 * (step * (i as f64 + 0.5) - FRAC_PI_2).sin();
                f(u) / self.square_stretch(u)
            })
            .sum();
        step * sum
    }

    /// `|f'|^2 = |1 + 2 i b u|` on the path.
    fn square_stretch(&self, u: f64) -> f64 {
        (1.0 + (2.0 * self.bend * u).powi(2)).sqrt()
    }

    /// First and second derivative of `V` with respect to the length along
    /// the path, from `d/ds = |f'| d/du`.
    fn slopes(&self, u: f64) -> [f64; 2] {
        let m = self.square_stretch(u);
        let height = 1.0 - 0.5 * u * u;
        let c = 4.0 * self.bend * self.bend;
        let (dm, ddm) = (c * u / m, c / m - (c * u).powi(2) / m.powi(3));
        let first = dm * height - m * u;
        let second = ddm * height - 2.0 * dm * u - m;
        [m.sqrt() * first, 0.5 * dm * first + m * second]
    }

    /// Length of the path in the mass-scaled chart.
    fn length(&self) -> f64 {
        self.along(|u| (2.0 * self.square_stretch(u) * (1.0 - 0.5 * u * u)).sqrt())
    }
}

impl BandSurface for Saddle {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.rows().into_iter().enumerate() {
            let z = self.chart(row);
            let (w, stretch) = (self.map(z), self.stretch(z));
            let size = stretch[0] * stretch[0] + stretch[1] * stretch[1];
            let height = 1.0 - 0.5 * w[0] * w[0] + 2.0 * w[1] * w[1];
            energies[i] = size * height;
            // `dV/dx + i dV/dy`: the change of `|f'|^2` and that of `U`.
            let widening = times(stretch, [0.0, -2.0 * height * self.bend]);
            let climb = times(conjugate(stretch), [-size * w[0], 4.0 * size * w[1]]);
            let gradient = times(
                [widening[0] + climb[0], widening[1] + climb[1]],
                Self::turn(),
            );
            for c in 0..2 {
                gradients[(i, c)] = gradient[c] * self.masses[c].sqrt();
            }
        }
        Ok(())
    }
}

fn config(saddle: &Saddle) -> LineNebConfig {
    LineNebConfig::default()
        .with_masses(saddle.masses.clone())
        .with_force_tol(1e-9)
        .with_endpoint_kappa(2.0)
        .with_time_step(0.05)
}

/// The session after its last step, with the report of every step.
fn run(
    config: &LineNebConfig,
    seed: Array2<f64>,
    surface: &impl BandSurface,
) -> Result<(LineNebSession, Vec<LineNebReport>), (LineNebSession, SaddleError)> {
    let mut session = LineNebSession::new(config.clone(), seed).unwrap();
    let mut reports = Vec::new();
    loop {
        let report = match session.step(surface) {
            Ok(report) => report,
            Err(error) => return Err((session, error)),
        };
        assert!(report.iteration < 200_000, "{report:?}");
        let converged = report.status == LineNebStatus::Converged;
        reports.push(report);
        if converged {
            return Ok((session, reports));
        }
    }
}

fn converged_band(
    config: &LineNebConfig,
    seed: Array2<f64>,
    surface: &impl BandSurface,
) -> MeasuredBand {
    let Ok((session, _)) = run(config, seed, surface) else {
        panic!("the search stopped");
    };
    MeasuredBand::measure(surface, session.positions()).unwrap()
}

#[test]
fn the_saddle_is_the_one_described() {
    let saddle = Saddle::new(0.3);
    let w = |s: f64| [-1.6 + 3.1 * s, 0.4 - 0.9 * s];
    let positions = saddle.band(7, w);
    let band = MeasuredBand::measure(&saddle, positions.clone()).unwrap();
    let energy = |i: usize, c: usize, step: f64| {
        let mut moved = positions.clone();
        moved[(i, c)] += step;
        MeasuredBand::measure(&saddle, moved).unwrap().energies[i]
    };
    for i in 0..7 {
        let expected = w(i as f64 / 6.0);
        let found = saddle.read(positions.row(i));
        assert!((0..2).all(|c| (found[c] - expected[c]).abs() < 1e-14));
        for c in 0..2 {
            let slope = (energy(i, c, 1e-5) - energy(i, c, -1e-5)) / 2e-5;
            assert!((slope - band.gradients[(i, c)]).abs() < 1e-9, "{i} {c}");
        }
    }
    // Derivatives along the path, whose length changes by du / |f'|.
    let step = 1e-4;
    let speed = saddle.square_stretch(0.7).sqrt() / (2.0 * step);
    let ends = saddle.band(3, |s| [0.7 + step * (2.0 * s - 1.0), 0.0]);
    let ends = MeasuredBand::measure(&saddle, ends).unwrap().energies;
    let [first, second] = saddle.slopes(0.7);
    assert!((speed * (ends[2] - ends[0]) - first).abs() < 1e-7);
    let change = saddle.slopes(0.7 + step)[0] - saddle.slopes(0.7 - step)[0];
    assert!((speed * change - second).abs() < 1e-7);
    let straight = Saddle::new(0.0);
    assert!((straight.along(|_| 1.0) - PI).abs() < 1e-14);
    assert!((straight.length() - 2.0 * SQRT_2).abs() < 1e-4);
}

#[test]
fn every_rule_finds_the_tunnelling_path() {
    // The trapezoid over sqrt(2 g s) from a turning point with slope g misses
    // the integral by zeta(-1/2) sqrt(2 g) h^(3/2), with h the link length.
    // On linear links the potential is too high by (s - a) (b - s) V'' / 2,
    // which changes the action by h^2 V'' / 12 per unit of time inside and the
    // time by the same zeta function at the ends.
    const ZETA: f64 = -0.207_886_224_977_354_6;
    let smoothed = LineNebRule::Smoothed(
        SmoothedForces::default()
            .with_endpoint_energy_tol(1e-9)
            .with_endpoint_force_tol(1e-9)
            .with_transverse_sum_tol(1e-8),
    );
    for bend in [0.0, 0.3] {
        let saddle = Saddle::new(bend);
        let half_period = saddle.along(|_| 1.0);
        let [slope, curvature] = saddle.slopes(-SQRT_2);
        for (rule, action) in [
            (LineNebRule::Nudged, LineNebAction::MomentumTrapezoid),
            (LineNebRule::Nudged, LineNebAction::LinearPotential),
            (LineNebRule::EqualArc, LineNebAction::MomentumTrapezoid),
            (LineNebRule::EqualArc, LineNebAction::LinearPotential),
            (smoothed, LineNebAction::MomentumTrapezoid),
        ] {
            let config = config(&saddle).with_rule(rule).with_action(action);
            let mut distances = Vec::new();
            for images in [10, 18, 34] {
                let case = format!("bend {bend}, {images} images, {config:?}");
                let band = converged_band(&config, saddle.seed(images), &saddle);
                let found = config.evaluate(&band).unwrap();
                assert!(found.enters_barrier, "{case}");
                let orbit = config.orbit(&band, 16, 1.0, 1e-8).unwrap();

                let h = saddle.length() / (images - 1) as f64;
                let trapezoid = 2.0 * ZETA * (2.0 * slope).sqrt() * h.powf(1.5);
                let linear = h * h / 12.0 * saddle.along(|u| saddle.slopes(u)[1]);
                let time = 4.0 * ZETA * curvature * h.powf(1.5) / (slope * (2.0 * slope).sqrt());
                let missed = 0.5 * orbit.action - PI;
                // The next term of the error is smaller by sqrt(h).
                assert!((missed / linear - 1.0).abs() < 0.25 * h.sqrt(), "{case}");
                // The path itself is off by as much as the time of its ends.
                let missed = 0.5 * orbit.period - half_period;
                assert!((missed / time - 1.0).abs() < 0.06, "{case}");
                match action {
                    LineNebAction::MomentumTrapezoid => {
                        let missed = found.action - PI;
                        assert!((missed / trapezoid - 1.0).abs() < 0.01, "{case}");
                    }
                    LineNebAction::LinearPotential => {
                        assert!((found.action - 0.5 * orbit.action).abs() < 1e-14, "{case}");
                    }
                }

                let distance = band
                    .positions
                    .rows()
                    .into_iter()
                    .map(|row| saddle.read(row)[1].abs())
                    .fold(0.0, f64::max);
                if bend == 0.0 {
                    // The surface alone holds an image with 4 h / sqrt(2 V),
                    // and V is at most 1.
                    let held = 4.0 * h / SQRT_2;
                    assert!(distance < SQRT_2 * config.force_tol / held, "{case}");
                }
                distances.push(distance);
            }
            if bend > 0.0 {
                // A bent path converges at least as fast as its ends.
                let finer = (9.0_f64 / 33.0).powf(1.5);
                assert!(distances[2] < 1.1 * finer * distances[0], "{distances:?}");
            }
        }
    }
}

#[test]
fn the_action_force_is_the_slope_of_the_action() {
    let saddle = Saddle::new(0.3);
    let positions = saddle.seed(8);
    let hbar = 1.7;
    for action in [
        LineNebAction::MomentumTrapezoid,
        LineNebAction::LinearPotential,
    ] {
        let config = config(&saddle)
            .with_energy(0.2)
            .with_reduced_planck(hbar)
            .with_action(action);
        let evaluate = |positions: Array2<f64>| {
            config
                .evaluate(&MeasuredBand::measure(&saddle, positions).unwrap())
                .unwrap()
        };
        let found = evaluate(positions.clone());
        for ((i, c), &force) in found.action_force.indexed_iter() {
            let moved = |step: f64| {
                let mut positions = positions.clone();
                positions[(i, c)] += step;
                evaluate(positions).action
            };
            let slope = (moved(1e-5) - moved(-1e-5)) / (2e-5 * saddle.masses[c].sqrt());
            let expected = if i == 0 || i == 7 { 0.0 } else { -slope };
            assert!((force - expected).abs() < 1e-9, "{action:?} {i} {c}");
        }
    }
}

#[test]
fn a_string_ends_evenly_spaced() {
    let saddle = Saddle::new(0.3);
    let images = 10;
    let rows = |rule: LineNebRule| {
        let config = config(&saddle).with_rule(rule);
        let Ok((session, reports)) = run(&config, saddle.seed(images), &saddle) else {
            panic!("the search stopped");
        };
        let rows: Vec<usize> = reports.iter().map(|report| report.surface_rows).collect();
        (session.positions(), rows)
    };
    let (_, nudged) = rows(LineNebRule::Nudged);
    assert_eq!(nudged[0], 2 * images);
    assert!(nudged[1..].iter().all(|&rows| rows == images));

    // A string whose forces are within the tolerance is spaced once more and
    // measured there. That can bring a force back above the tolerance, so more
    // than the last step may pass a second band.
    let (positions, string) = rows(LineNebRule::EqualArc);
    let (last, before) = string[1..].split_last().unwrap();
    assert_eq!([string[0], *last], [2 * images; 2]);
    assert!(
        before
            .iter()
            .all(|&rows| rows == images || rows == 2 * images)
    );
    let spaced_again = before.iter().filter(|&&rows| rows > images).count();
    assert!(20 * spaced_again < before.len(), "{spaced_again}");
    let q = &positions * &saddle.masses.mapv(f64::sqrt);
    let links: Vec<f64> = (1..images)
        .map(|i| {
            let link = &q.row(i) - &q.row(i - 1);
            link.dot(&link).sqrt()
        })
        .collect();
    let mean = links.iter().sum::<f64>() / links.len() as f64;
    // Every image is placed to 64 roundings of its distance from the origin,
    // which is below two here.
    assert!(
        links
            .iter()
            .all(|link| (link - mean).abs() < 256.0 * f64::EPSILON)
    );
}

#[test]
fn scaled_forces_vanish_on_the_same_band() {
    let saddle = Saddle::new(0.3);
    let plain = config(&saddle);
    let scaled = plain.clone().with_geometric_scaling(true);
    let bands = [&plain, &scaled].map(|config| converged_band(config, saddle.seed(10), &saddle));
    // The softest motion slides the images along the path against springs of
    // unit strength, whose lowest frequency squared is 2 - 2 cos(pi / 9).
    let softest = 2.0 - 2.0 * (PI / 9.0).cos();
    let bound = 2.0 * plain.force_tol * 20.0_f64.sqrt() / softest;
    let difference = &bands[0].positions - &bands[1].positions;
    assert!(difference.iter().all(|v| v.abs() < bound), "{difference}");

    // The scaled normal force does not depend on hbar.
    let band = MeasuredBand::measure(&saddle, saddle.seed(10)).unwrap();
    let one = scaled.evaluate(&band).unwrap();
    let other = scaled.with_reduced_planck(0.065).evaluate(&band).unwrap();
    for i in 1..9 {
        for c in 0..2 {
            let (one, other) = (one.search_force[(i, c)], other.search_force[(i, c)]);
            assert!((one - other).abs() < 1e-13, "{one} {other}");
        }
    }
}

#[test]
fn restoration_keeps_an_image_in_the_barrier() {
    let saddle = Saddle::new(0.3);
    // Both ends lie on the contour, far up the valley's side. The images next
    // to them move faster than they do and are left outside.
    let seed = saddle.band(9, |s| [6.0_f64.sqrt() * (2.0 * s - 1.0), 1.0]);
    let refusing = config(&saddle).with_endpoint_kappa(1.0);
    let Err((stopped, error)) = run(&refusing, seed.clone(), &saddle) else {
        panic!("no image left the barrier");
    };
    assert!(error.to_string().contains("interior image 1"), "{error}");
    // The session keeps the last band whose images all lie in the barrier.
    let kept = MeasuredBand::measure(&saddle, stopped.positions()).unwrap();
    assert!(refusing.evaluate(&kept).is_ok());

    let restoring = refusing
        .clone()
        .with_interior_below_energy(InteriorBelowEnergy::Restore(InteriorRestoration::default()));
    let Ok((session, reports)) = run(&restoring, seed, &saddle) else {
        panic!("an image was not brought back");
    };
    // The first step measures two bands. Every other step with more than one
    // band's rows has moved an image back.
    let restored = reports[1..].iter().filter(|report| report.surface_rows > 9);
    assert!(restored.count() > 0);
    // Same band as from a seed that never leaves the barrier, to the bound of
    // the softest motion, the images sliding along the path against springs of
    // unit strength.
    let direct = converged_band(&refusing, saddle.seed(9), &saddle).positions;
    let softest = 2.0 - 2.0 * (PI / 8.0).cos();
    let bound = 2.0 * refusing.force_tol * 18.0_f64.sqrt() / softest;
    let difference = &session.positions() - &direct;
    assert!(difference.iter().all(|v| v.abs() < bound), "{difference}");
}

#[test]
fn a_path_that_leaves_the_barrier_at_its_ends_is_no_orbit() {
    // V = -5 x^3 + 7.5 x^2 - x - 0.5 + 0.5 y^2 vanishes at (0, -1) and (0, 1)
    // and is 1 at (1, 0). The middle image is balanced, but V falls from both
    // ends towards it.
    let surface = Surface(|q: ArrayView1<'_, f64>| {
        let (x, y) = (q[0], q[1]);
        let energy = ((-5.0 * x + 7.5) * x - 1.0) * x - 0.5 + 0.5 * y * y;
        (energy, array![(-15.0 * x + 15.0) * x - 1.0, y])
    });
    let folded = array![[0.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
    for action in [
        LineNebAction::MomentumTrapezoid,
        LineNebAction::LinearPotential,
    ] {
        let config = LineNebConfig::default().with_action(action);
        let mut session = LineNebSession::new(config.clone(), folded.clone()).unwrap();
        let report = session.step(&surface).unwrap();
        assert_eq!(report.status, LineNebStatus::Converged);
        assert!(!report.enters_barrier);
        let band = MeasuredBand::measure(&surface, session.positions()).unwrap();
        let refused = config.orbit(&band, 16, 1.0, 1e-8).unwrap_err();
        assert!(
            refused.to_string().contains("no turning point"),
            "{refused}"
        );

        // Over the top of 1 - x^2 in two links the time is 4 sqrt(2).
        let hill = Surface(|q: ArrayView1<'_, f64>| (1.0 - q[0] * q[0], array![-2.0 * q[0]]));
        let band = MeasuredBand::measure(&hill, array![[-1.0], [0.0], [1.0]]).unwrap();
        assert!(config.evaluate(&band).unwrap().enters_barrier);
        let orbit = config.orbit(&band, 16, 1.0, 1e-8).unwrap();
        assert!((orbit.period - 4.0 * SQRT_2).abs() < 1e-14);
    }
}

#[test]
fn smoothed_forces_admit_an_image_below_the_energy() {
    let saddle = Saddle::new(0.3);
    let mut positions = saddle.seed(8);
    let outside = saddle.band(3, |_| [-1.5, 0.0]);
    positions.row_mut(1).assign(&outside.row(1));
    let band = MeasuredBand::measure(&saddle, positions).unwrap();
    assert!(band.energies[1] < 0.0);
    let nudged = config(&saddle);
    assert!(nudged.evaluate(&band).is_err());
    let smoothed = nudged.with_rule(LineNebRule::Smoothed(SmoothedForces::default()));
    let found = smoothed.evaluate(&band).unwrap();
    // The image has no weight, so its links are those of a band whose image
    // lies just above the energy.
    let mut lifted = band.energies.clone();
    lifted[1] = 1e-30;
    let action = fixed_energy_action(
        band.positions.view(),
        lifted.view(),
        saddle.masses.view(),
        0.0,
        1.0,
    )
    .unwrap();
    assert!((found.action - action).abs() < 1e-14);

    let linear = smoothed.with_action(LineNebAction::LinearPotential);
    assert!(linear.evaluate(&band).is_err());
}

#[test]
fn the_schedule_matches_springs_and_restraints_to_the_forces() {
    let saddle = Saddle::new(0.3);
    let band = MeasuredBand::measure(&saddle, saddle.seed(8)).unwrap();
    let plain = config(&saddle);
    let unchanged = plain.scheduled(&band).unwrap();
    assert_eq!(unchanged.spring_k, plain.spring_k);
    assert_eq!(unchanged.endpoint_kappa_last, None);

    let controls = SmoothedForces::default();
    let config = plain.with_rule(LineNebRule::Smoothed(controls));
    let scheduled = config.scheduled(&band).unwrap();
    let force = config.evaluate(&band).unwrap().action_force;
    let mean = (1..7)
        .map(|j| force.row(j).dot(&force.row(j)).sqrt())
        .sum::<f64>()
        / 6.0;
    // Links that differ by a tenth of L / n are pushed as hard as the images.
    let q = &band.positions * &saddle.masses.mapv(f64::sqrt);
    let length: f64 = (1..8)
        .map(|i| {
            let link = &q.row(i) - &q.row(i - 1);
            link.dot(&link).sqrt()
        })
        .sum();
    assert!((scheduled.spring_k * 0.1 * length / 8.0 / mean - 1.0).abs() < 1e-14);
    // One step under a restraint removes at most a fifth of the energy error
    // along each coordinate.
    let kappas = [
        scheduled.endpoint_kappa,
        scheduled.endpoint_kappa_last.unwrap(),
    ];
    for (end, kappa) in [0, 7].into_iter().zip(kappas) {
        let slope = (0..2)
            .map(|c| (band.gradients[(end, c)] / saddle.masses[c].sqrt()).abs())
            .fold(0.0, f64::max);
        let removed = kappa * config.time_step.powi(2) * slope;
        assert!((removed - 0.2).abs() < 1e-14, "{removed}");
    }
    // An end image on the contour is held no tighter than its tolerances ask.
    let on_contour = saddle.band(8, |s| [SQRT_2 * (2.0 * s - 1.0), 0.0]);
    let band = MeasuredBand::measure(&saddle, on_contour).unwrap();
    let scheduled = config.scheduled(&band).unwrap();
    let cap = 0.2 * controls.endpoint_force_tol / controls.endpoint_energy_tol;
    assert_eq!(scheduled.endpoint_kappa, cap);
    assert_eq!(scheduled.endpoint_kappa_last, Some(cap));
}
