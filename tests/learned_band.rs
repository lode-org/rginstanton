//! A fixed-energy band that moves on a model of its surface, against the band
//! that a session on the surface itself finds.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    BandMeasurement, BandSurface, LearnedBand, LearnedBandOptions, LearnedBandStatus,
    LearnedSurface, LineNebConfig, LineNebRule, LineNebStatus, MeasuredBand, PointSurface,
    SaddleError, SmoothedForces, SurfaceVariance, optimize_learned_line_neb,
};

#[path = "common/gaussian_process.rs"]
mod gaussian_process;
#[path = "common/saddle.rs"]
mod saddle;
use gaussian_process::GaussianProcess;
use saddle::{OtherUnit, Saddle, config, converged_band, run};

const IMAGES: usize = 10;

/// A surface that counts what is asked of it.
struct Counted<'a> {
    surface: &'a Saddle,
    calls: AtomicUsize,
    rows: AtomicUsize,
}

impl<'a> Counted<'a> {
    fn new(surface: &'a Saddle) -> Self {
        Self {
            surface,
            calls: AtomicUsize::new(0),
            rows: AtomicUsize::new(0),
        }
    }
}

impl BandSurface for Counted<'_> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.calls.fetch_add(1, Relaxed);
        self.rows.fetch_add(positions.nrows(), Relaxed);
        BandSurface::eval(self.surface, positions, energies, gradients)
    }
}

/// A model that never learns. It has the shape of another saddle and is sure
/// of itself.
struct Stubborn(Saddle);

impl PointSurface for Stubborn {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        PointSurface::eval(&self.0, x)
    }
}

impl LearnedSurface for Stubborn {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }

    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        Ok(Some(SurfaceVariance {
            energies: Array1::zeros(points.nrows()),
            gradients: Array2::zeros(points.raw_dim()),
        }))
    }
}

/// A model that knows its surface from the start.
impl LearnedSurface for OtherUnit<'_> {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

#[test]
fn forces_in_another_unit_than_the_energies_end_the_search() {
    let saddle = &Saddle::new(0.3);
    let config = config(saddle).with_force_tol(1e-5);
    let search = |factor: f64| {
        let surface = OtherUnit { saddle, factor };
        let start = MeasuredBand::measure(&surface, saddle.seed(IMAGES)).unwrap();
        let options = LearnedBandOptions::default();
        optimize_learned_line_neb(&config, start, &surface, &surface, &options, |_| ())
    };
    assert!(search(1.0).unwrap().converged());
    for factor in [0.53, 1.89] {
        let refused = search(factor).unwrap_err().to_string();
        assert!(refused.contains("do not match the energies"), "{refused}");
        assert!(!refused.contains("needs more images"), "{refused}");
    }
}

/// Also where the model leads nowhere and the steps are taken on the surface.
#[test]
fn a_search_without_its_model_names_forces_in_another_unit() {
    let saddle = &Saddle::new(0.3);
    let config = config(saddle).with_force_tol(1e-5);
    let model = Stubborn(Saddle::new(-0.5));
    for steps in [8, 64] {
        let options = LearnedBandOptions::default().with_recovery_steps(steps);
        let search = |factor: f64| {
            let surface = OtherUnit { saddle, factor };
            let start = MeasuredBand::measure(&surface, saddle.seed(IMAGES)).unwrap();
            optimize_learned_line_neb(&config, start, &surface, &model, &options, |_| ())
        };
        assert!(search(1.0).unwrap().converged());
        for factor in [0.53, 1.89] {
            let refused = search(factor).unwrap_err().to_string();
            assert!(refused.contains("do not match the energies"), "{refused}");
        }
    }
}

fn process() -> GaussianProcess {
    GaussianProcess::new(0.0, 3.0, 1.2, 1e-12)
}

/// Bound on the distance between the images of two bands whose forces are
/// within `tolerance` of zero. The softest motion slides the images along the
/// path against springs of unit strength, whose lowest frequency squared is
/// `2 - 2 cos(pi / links)`.
fn bound(tolerance: f64) -> f64 {
    let softest = 2.0 - 2.0 * (PI / (IMAGES - 1) as f64).cos();
    2.0 * tolerance * (2.0 * IMAGES as f64).sqrt() / softest
}

/// The band of a search on `model`, checked against the surface and the
/// counters.
fn search(
    config: &LineNebConfig,
    seed: Array2<f64>,
    surface: &Saddle,
    model: &impl LearnedSurface,
    options: &LearnedBandOptions,
) -> LearnedBand {
    let start = MeasuredBand::measure(surface, seed).unwrap();
    let counted = Counted::new(surface);
    let found = optimize_learned_line_neb(config, start, &counted, model, options, |_| ()).unwrap();
    let band = &found.state.band;
    let measured = MeasuredBand::measure(surface, band.positions.clone()).unwrap();
    assert_eq!(band.energies, measured.energies);
    assert_eq!(band.gradients, measured.gradients);
    let counts = found.state.counts;
    assert_eq!(counts.surface_calls, counted.calls.load(Relaxed));
    assert_eq!(counts.surface_rows, counted.rows.load(Relaxed));
    assert!(counts.rounds <= options.max_rounds);
    found
}

#[test]
fn the_model_is_a_gaussian_process() {
    let surface = Saddle::new(0.3);
    let points = surface.seed(6);
    let values: Vec<_> = points
        .rows()
        .into_iter()
        .map(|x| PointSurface::eval(&surface, x).unwrap())
        .collect();
    let model = process();
    // Two halves, with a point that comes twice.
    let halves = [(0, 4), (3, 6)];
    for (from, to) in halves {
        let rows = points.slice(ndarray::s![from..to, ..]);
        model.learn(rows, &values[from..to], rows).unwrap();
    }
    assert_eq!(model.points(), 6);
    let known = model.variances(points.view()).unwrap().unwrap();
    let noise = model.noise();
    // The rounding of the kernel sums comes on top.
    let [energies, gradients] = noise.map(|v| v.sqrt() * model.misfit() + 1e-9);
    for (x, (energy, gradient)) in points.rows().into_iter().zip(&values) {
        let found = model.eval(x).unwrap();
        assert!((found.0 - energy).abs() < energies, "{} {energy}", found.0);
        assert!((&found.1 - gradient).iter().all(|v| v.abs() < gradients));
    }
    // The variance that is left at a datum is at most that of its noise.
    let rounding = 1e-13;
    assert!(known.energies.iter().all(|v| *v < noise[0] + rounding));
    assert!(known.gradients.iter().all(|v| *v < noise[1] + rounding));

    // The gradient of the model is the slope of its energy, away from data too.
    // The weights of the data grow as the noise falls, and with them the
    // rounding of the difference, so this model has more noise.
    let (x, step) = (array![0.31, -0.42], 1e-4);
    let smooth = GaussianProcess::new(0.0, 3.0, 1.2, 1e-6);
    smooth.learn(points.view(), &values, points.view()).unwrap();
    let gradient = smooth.eval(x.view()).unwrap().1;
    for c in 0..2 {
        let energy = |step: f64| {
            let mut moved = x.clone();
            moved[c] += step;
            smooth.eval(moved.view()).unwrap().0
        };
        let slope = (energy(step) - energy(-step)) / (2.0 * step);
        assert!((slope - gradient[c]).abs() < 1e-7, "{slope} {gradient}");
    }
    // Far away it knows nothing.
    let far = array![[40.0, 0.0]];
    let (energy, gradient) = model.eval(far.row(0)).unwrap();
    assert!(energy.abs() < 1e-200 && gradient.iter().all(|v| v.abs() < 1e-200));
    let unknown = model.variances(far.view()).unwrap().unwrap();
    assert_eq!(unknown.energies, array![9.0]);
    assert!(
        (&unknown.gradients - 9.0 / 1.44)
            .iter()
            .all(|v| v.abs() < 1e-14)
    );
    let distance = model.distances(far.view()).unwrap().unwrap()[0];
    assert!(distance > 30.0 && distance.is_finite());
}

/// All images at once, one at a time, and three at a time.
const WAYS: [BandMeasurement; 3] = [
    BandMeasurement::AllImages,
    BandMeasurement::LeastKnown(1),
    BandMeasurement::LeastKnown(3),
];

/// Rows that a session on the surface itself needs.
fn direct_rows(config: &LineNebConfig, surface: &Saddle) -> usize {
    let (_, reports) = run(config, surface.seed(IMAGES), surface);
    let reports = reports.unwrap();
    assert_eq!(reports.last().unwrap().status, LineNebStatus::Converged);
    reports.iter().map(|report| report.surface_rows).sum()
}

fn assert_close(found: &LearnedBand, expected: &MeasuredBand, tolerance: f64, case: &str) {
    assert!(found.converged(), "{case} {:?}", found.status);
    let apart = &found.state.band.positions - &expected.positions;
    assert!(
        apart.iter().all(|v| v.abs() < bound(tolerance)),
        "{case} {apart}"
    );
}

#[test]
fn both_measurements_find_the_band_of_the_surface() {
    let surface = Saddle::new(0.3);
    let smoothed = LineNebRule::Smoothed(
        SmoothedForces::default()
            .with_endpoint_energy_tol(1e-6)
            .with_endpoint_force_tol(1e-4)
            .with_transverse_sum_tol(1e-3),
    );
    for rule in [LineNebRule::Nudged, LineNebRule::EqualArc, smoothed] {
        let plain = config(&surface).with_rule(rule);
        let expected = converged_band(&plain, surface.seed(IMAGES), &surface);
        let config = plain.with_force_tol(1e-4);
        let direct = direct_rows(&config, &surface);
        for measurement in WAYS {
            let options = LearnedBandOptions::default().with_measurement(measurement);
            let model = process();
            let seed = surface.seed(IMAGES);
            let found = search(&config, seed, &surface, &model, &options);
            let case = format!("{rule:?} {measurement:?} {:?}", found.state.counts);
            println!("{case}, {direct} rows on the surface alone");
            assert_close(&found, &expected, config.force_tol, &case);
            assert!(found.state.counts.surface_rows * 10 < direct, "{case}");
        }
    }
}

#[test]
fn a_noisy_model_is_followed_only_as_far_as_it_leads() {
    // With this noise the forces of the model are uncertain by 2.5e-4, and the
    // steps on the surface itself have to do the rest.
    let surface = Saddle::new(0.3);
    let plain = config(&surface);
    let expected = converged_band(&plain, surface.seed(IMAGES), &surface);
    let config = plain.with_force_tol(1e-5);
    let direct = direct_rows(&config, &surface);
    for measurement in WAYS {
        let options = LearnedBandOptions::default().with_measurement(measurement);
        let model = GaussianProcess::new(0.0, 3.0, 1.2, 1e-8);
        assert!(model.noise()[1].sqrt() > 20.0 * config.force_tol);
        let seed = surface.seed(IMAGES);
        let found = search(&config, seed, &surface, &model, &options);
        let case = format!("{measurement:?} {:?}", found.state.counts);
        println!("{case}, {direct} rows on the surface alone");
        assert_close(&found, &expected, config.force_tol, &case);
        assert!(found.state.counts.surface_rows * 2 < direct, "{case}");
    }
}

#[test]
fn a_wrong_model_does_not_end_the_search() {
    let surface = Saddle::new(0.3);
    let plain = config(&surface);
    let expected = converged_band(&plain, surface.seed(IMAGES), &surface);
    let config = plain.with_force_tol(1e-5);
    // The first model bends the other way. The second one is close enough to
    // give better bands, until the forces are as small as its error.
    for bend in [-0.3, 0.29] {
        for measurement in [BandMeasurement::AllImages, BandMeasurement::LeastKnown(1)] {
            let options = LearnedBandOptions::default()
                .with_measurement(measurement)
                .with_recovery_steps(50);
            let model = Stubborn(Saddle::new(bend));
            let seed = surface.seed(IMAGES);
            let found = search(&config, seed, &surface, &model, &options);
            let case = format!("{bend} {measurement:?} {:?}", found.state.counts);
            println!("{case}");
            assert_close(&found, &expected, config.force_tol, &case);
        }
    }
}

#[test]
fn without_proposals_the_search_is_a_session() {
    let surface = Saddle::new(0.3);
    let plain = config(&surface);
    let expected = converged_band(&plain, surface.seed(IMAGES), &surface);
    let config = plain.with_force_tol(1e-5);
    let options = LearnedBandOptions::default()
        .with_max_attempts(0)
        .with_recovery_steps(50)
        .with_max_rounds(400);
    let model = process();
    let found = search(&config, surface.seed(IMAGES), &surface, &model, &options);
    assert_close(&found, &expected, config.force_tol, "session");
    assert_eq!((found.state.counts.fits, model.points()), (0, 0));
}

#[test]
fn every_better_band_is_seen_and_no_image_jumps() {
    let surface = Saddle::new(0.3);
    let config = config(&surface).with_force_tol(1e-5);
    let start = MeasuredBand::measure(&surface, surface.seed(IMAGES)).unwrap();
    let options = LearnedBandOptions::default()
        .with_max_displacement(0.05)
        .with_max_distance(0.3);
    let model = process();
    let mut bands = Vec::new();
    let found = optimize_learned_line_neb(&config, start, &surface, &model, &options, |state| {
        let largest = state
            .evaluation
            .force
            .rows()
            .into_iter()
            .map(|f| f.dot(&f).sqrt())
            .fold(0.0, f64::max);
        bands.push((state.band.positions.clone(), largest));
    })
    .unwrap();
    assert!(found.converged());
    assert_eq!(bands.last().unwrap().0, found.state.band.positions);
    let roots = surface.masses.mapv(f64::sqrt);
    for pair in bands.windows(2) {
        assert!(pair[1].1 < pair[0].1);
        let moves = (&pair[1].0 - &pair[0].0) * &roots;
        for (j, step) in moves
            .rows()
            .into_iter()
            .enumerate()
            .skip(1)
            .take(IMAGES - 2)
        {
            assert!(step.dot(&step).sqrt() < 0.05 * (1.0 + 1e-12), "{j} {step}");
        }
    }
}

/// A band whose ends lie on the contour, up the side of the valley.
fn up_the_side(surface: &Saddle, images: usize, height: f64) -> Array2<f64> {
    let half = (2.0 + 4.0 * height * height).sqrt();
    surface.band(images, |s| [half * (2.0 * s - 1.0), height])
}

#[test]
fn the_search_goes_on_where_a_session_leaves_the_barrier() {
    let surface = Saddle::new(0.3);
    let plain = config(&surface).with_endpoint_kappa(1.0);
    let expected = converged_band(&plain, surface.seed(IMAGES), &surface);
    let seed = up_the_side(&surface, IMAGES, 0.7);
    let config = plain.with_force_tol(1e-4);
    let (_, reports) = run(&config, seed.clone(), &surface);
    let error = reports.unwrap_err().to_string();
    assert!(error.contains("must lie above the fixed energy"), "{error}");
    for measurement in WAYS {
        let options = LearnedBandOptions::default().with_measurement(measurement);
        let found = search(&config, seed.clone(), &surface, &process(), &options);
        let case = format!("{measurement:?} {:?}", found.state.counts);
        println!("{case}");
        assert_close(&found, &expected, config.force_tol, &case);
    }
}

#[test]
fn a_band_that_no_step_leads_on_from_ends_the_search() {
    // The model is of no use, and the session leaves the barrier.
    let surface = Saddle::new(0.3);
    let model = Stubborn(Saddle::new(-0.3));
    let config = config(&surface).with_endpoint_kappa(1.0);
    for measurement in [BandMeasurement::AllImages, BandMeasurement::LeastKnown(1)] {
        let options = LearnedBandOptions::default().with_measurement(measurement);
        let seed = up_the_side(&surface, 9, 1.0);
        let found = search(&config, seed, &surface, &model, &options);
        println!("{measurement:?} {:?}", found.state.counts);
        let LearnedBandStatus::Stuck(why) = &found.status else {
            panic!("{:?}", found.status);
        };
        assert!(why.contains("must lie above the fixed energy"), "{why}");
        assert!(config.evaluate(&found.state.band).is_ok());
    }
}

/// A model without variances and distances.
struct Plain(Stubborn);

impl PointSurface for Plain {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.0.eval(x)
    }
}

impl LearnedSurface for Plain {
    fn learn(
        &self,
        points: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
        focus: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        self.0.learn(points, values, focus)
    }
}

#[test]
fn options_that_ask_for_nothing_are_refused() {
    let surface = Saddle::new(0.3);
    let config = config(&surface);
    let model = Plain(Stubborn(Saddle::new(0.3)));
    let ask = |options: LearnedBandOptions| {
        let start = MeasuredBand::measure(&surface, surface.seed(IMAGES)).unwrap();
        optimize_learned_line_neb(&config, start, &surface, &model, &options, |_| ())
            .map(|found| found.converged())
    };
    let options = LearnedBandOptions::default();
    assert!(ask(options.clone()).unwrap());
    for refused in [
        options.clone().with_max_displacement(0.0),
        options.clone().with_max_displacement(f64::NAN),
        options.clone().with_endpoint_energy_tol(0.0),
        options.clone().with_max_distance(-1.0),
        options
            .clone()
            .with_measurement(BandMeasurement::LeastKnown(0)),
        // What the model cannot tell.
        options
            .clone()
            .with_measurement(BandMeasurement::LeastKnown(1)),
        options.with_max_distance(1.0),
    ] {
        let error = ask(refused.clone()).unwrap_err();
        assert!(
            matches!(error, SaddleError::Invalid(_)),
            "{refused:?} {error}"
        );
    }
}

struct ScaledWell {
    length: f64,
    energy: f64,
}

impl PointSurface for ScaledWell {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y) = (x[0] / self.length, x[1] / self.length);
        let well = x * x - 1.0;
        Ok((
            self.energy * (well * well + y * y),
            array![
                self.energy / self.length * 4.0 * x * well,
                self.energy / self.length * 2.0 * y,
            ],
        ))
    }
}

impl BandSurface for ScaledWell {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, x) in positions.rows().into_iter().enumerate() {
            let (energy, gradient) = PointSurface::eval(self, x)?;
            energies[i] = energy;
            gradients.row_mut(i).assign(&gradient);
        }
        Ok(())
    }
}

impl LearnedSurface for ScaledWell {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }

    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        Ok(Some(SurfaceVariance {
            energies: Array1::zeros(points.nrows()),
            gradients: Array2::zeros(points.raw_dim()),
        }))
    }
}

struct Units {
    length: f64,
    mass: f64,
    energy: f64,
}

const BOHR_METERS: f64 = 5.29177210903e-11;
const ELECTRON_MASS_KILOGRAMS: f64 = 9.1093837015e-31;
const HARTREE_JOULES: f64 = 4.3597447222071e-18;

impl Units {
    fn atomic() -> Self {
        Self {
            length: 1.0,
            mass: 1.0,
            energy: 1.0,
        }
    }

    fn si() -> Self {
        Self {
            length: BOHR_METERS,
            mass: ELECTRON_MASS_KILOGRAMS,
            energy: HARTREE_JOULES,
        }
    }

    fn scale(&self) -> f64 {
        self.length * self.mass.sqrt()
    }
}

fn same_well(units: &Units, measurement: BandMeasurement) -> LearnedBand {
    let scale = units.scale();
    let config = LineNebConfig::default()
        .with_energy(0.25 * units.energy)
        .with_force_tol(1e-4 / scale)
        .with_spring_k(1.0 / (scale * scale))
        .with_endpoint_kappa(1.0 / (scale * units.energy))
        .with_time_step(0.1 * scale)
        .with_reduced_planck(scale * units.energy.sqrt())
        .with_masses(Array1::from_elem(2, units.mass));
    let options = LearnedBandOptions::default()
        .with_measurement(measurement)
        .with_max_displacement(scale)
        .with_endpoint_energy_tol(1e-6 * units.energy)
        .with_recovery_steps(0);
    let seed = Array2::from_shape_fn((9, 2), |(j, c)| {
        let s = j as f64 / 4.0 - 1.0;
        units.length * [0.6 * s, 0.2 * (1.0 - s * s)][c]
    });
    let surface = ScaledWell {
        length: units.length,
        energy: units.energy,
    };
    let start = MeasuredBand::measure(&surface, seed).unwrap();
    optimize_learned_line_neb(&config, start, &surface, &surface, &options, |_| ()).unwrap()
}

#[test]
fn the_same_band_is_found_in_si_units() {
    for measurement in [BandMeasurement::AllImages, BandMeasurement::LeastKnown(1)] {
        let atomic = same_well(&Units::atomic(), measurement);
        let si = same_well(&Units::si(), measurement);
        assert!(atomic.converged(), "{measurement:?}: {:?}", atomic.status);
        assert!(si.converged(), "{measurement:?}: {:?}", si.status);
        let turn = 0.5_f64.sqrt();
        let end = |found: &LearnedBand, length: f64| found.state.band.positions[(8, 0)] / length;
        assert!(
            (end(&atomic, 1.0) - turn).abs() < 1e-4,
            "{measurement:?}: {}",
            end(&atomic, 1.0)
        );
        assert!(
            (end(&si, Units::si().length) - turn).abs() < 1e-4,
            "{measurement:?}: {}",
            end(&si, Units::si().length)
        );
        let reduced = &si.state.band.positions / Units::si().length - &atomic.state.band.positions;
        assert!(
            reduced.iter().all(|value| value.abs() < 1e-3),
            "{measurement:?}: {reduced}"
        );
    }
}

#[test]
fn the_same_band_is_found_when_mass_or_length_changes_unit() {
    let atomic = same_well(&Units::atomic(), BandMeasurement::AllImages);
    assert!(atomic.converged(), "{:?}", atomic.status);
    let turn = 0.5_f64.sqrt();
    for (name, length, mass) in [
        ("kilogram mass", 1.0, ELECTRON_MASS_KILOGRAMS),
        ("metre length", BOHR_METERS, 1.0),
        ("dyadic short length", 2.0_f64.powi(-80), 1.0),
        ("dyadic light mass", 1.0, 2.0_f64.powi(-80)),
        ("dyadic long length", 2.0_f64.powi(40), 1.0),
    ] {
        let units = Units {
            length,
            mass,
            energy: 1.0,
        };
        let found = same_well(&units, BandMeasurement::AllImages);
        assert!(found.converged(), "{name}: {:?}", found.status);
        let end = found.state.band.positions[(8, 0)] / units.length;
        assert!((end - turn).abs() < 1e-4, "{name}: {end}");
        let reduced = &found.state.band.positions / units.length - &atomic.state.band.positions;
        assert!(
            reduced.iter().all(|value| value.abs() < 1e-3),
            "{name}: {reduced}"
        );
    }
}

#[test]
fn a_degenerate_band_is_refused() {
    let units = Units::si();
    let scale = units.scale();
    let config = LineNebConfig::default()
        .with_energy(0.25 * units.energy)
        .with_force_tol(1e-4 / scale)
        .with_masses(Array1::from_elem(2, units.mass));
    let surface = ScaledWell {
        length: units.length,
        energy: units.energy,
    };
    let options = LearnedBandOptions::default().with_max_displacement(scale);
    let refuse = |seed: Array2<f64>| {
        let start = MeasuredBand::measure(&surface, seed).unwrap();
        let error = optimize_learned_line_neb(&config, start, &surface, &surface, &options, |_| ())
            .unwrap_err();
        assert!(matches!(error, SaddleError::Invalid(_)), "{error}");
        error.to_string()
    };
    let stacked = refuse(Array2::from_elem((9, 2), 0.6 * units.length));
    assert!(
        stacked.contains("segment 0 must have positive finite length"),
        "{stacked}"
    );
    let mut seed = Array2::from_shape_fn((9, 2), |(j, c)| {
        let s = j as f64 / 4.0 - 1.0;
        units.length * [0.6 * s, 0.2 * (1.0 - s * s)][c]
    });
    let image = seed.row(3).to_owned();
    seed.row_mut(4).assign(&image);
    let repeated = refuse(seed);
    assert!(
        repeated.contains("segment 3 must have positive finite length"),
        "{repeated}"
    );
}
