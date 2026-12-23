//! Paths that move on the Gaussian process of GPRidge, against those that a
//! search on the surface itself finds.
#![cfg(feature = "gpridge")]

use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::gpridge::{Model, SearchSettings};
use rginstanton::{
    BandMeasurement, BandSurface, LearnedBandOptions, LearnedPathOptions, LineNebConfig,
    LineNebSession, LineNebStatus, MeasuredBand, ModelledSurface, PathSurface, PointSurface,
    ReferenceDiscretization, RingAction, RingClosure, RingSearchOptions, SaddleError,
    optimize_learned_line_neb, optimize_learned_ring, optimize_ring,
};

/// Four fixed atoms around a gap, one of them out of the plane of the others,
/// so that the way through the gap bends.
const GATE: [[f64; 3]; 4] = [
    [0.0, 1.5, 0.0],
    [0.3, -1.6, 0.1],
    [-0.1, 0.0, 1.5],
    [0.2, 0.1, -1.4],
];

/// `sum exp(-r^2 / (2 s^2))` with `s = 0.9` over the fixed atoms.
#[derive(Default)]
struct Gate {
    rows: AtomicUsize,
}

impl BandSurface for Gate {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.rows.fetch_add(positions.nrows(), Relaxed);
        for (i, x) in positions.rows().into_iter().enumerate() {
            let (energy, gradient) = gate(x);
            energies[i] = energy;
            gradients.row_mut(i).assign(&gradient);
        }
        Ok(())
    }
}

impl PointSurface for Gate {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.rows.fetch_add(1, Relaxed);
        Ok(gate(x))
    }
}

impl PathSurface for Gate {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessian = |x: ArrayView1<'_, f64>| {
            let mut sum = Array2::zeros((3, 3));
            for place in GATE {
                let r = &x - &ArrayView1::from(&place);
                let value = (-0.5 * r.dot(&r) / 0.81).exp() / 0.81;
                for ((i, j), entry) in sum.indexed_iter_mut() {
                    *entry += value * (r[i] * r[j] / 0.81 - f64::from(i == j));
                }
            }
            sum
        };
        Ok(points.rows().into_iter().map(hessian).collect())
    }
}

fn gate(x: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
    let (mut energy, mut gradient) = (0.0, Array1::zeros(3));
    for place in GATE {
        let r = &x - &ArrayView1::from(&place);
        let value = (-0.5 * r.dot(&r) / 0.81).exp();
        energy += value;
        gradient.scaled_add(-value / 0.81, &r);
    }
    (energy, gradient)
}

fn config() -> LineNebConfig {
    LineNebConfig::default()
        .with_energy(0.5)
        .with_spring_k(0.5)
        .with_endpoint_kappa(2.0)
        .with_force_tol(1e-5)
        .with_time_step(0.1)
}

fn seed() -> Array2<f64> {
    Array2::from_shape_fn((9, 3), |(i, k)| [-0.8 + 0.2 * i as f64, 0.05, -0.05][k])
}

/// A process that knows the values at `points`.
fn model(points: ArrayView2<'_, f64>, values: &[(f64, Array1<f64>)]) -> Model {
    let settings = SearchSettings {
        covariance_noise_variance: Some(1e-12),
        jitter_variance: Some(1e-12),
        ..Default::default()
    };
    Model::fit(&[1], &[6; 4], &GATE.concat(), points, values, &settings).unwrap()
}

fn largest_distance<'a>(
    a: impl IntoIterator<Item = ArrayView1<'a, f64>>,
    b: impl IntoIterator<Item = ArrayView1<'a, f64>>,
) -> f64 {
    let apart = |(a, b): (ArrayView1<'_, f64>, ArrayView1<'_, f64>)| {
        let r = &a - &b;
        r.dot(&r).sqrt()
    };
    a.into_iter().zip(b).map(apart).fold(0.0, f64::max)
}

#[test]
fn a_band_moves_on_a_gaussian_process() {
    let direct = Gate::default();
    let mut session = LineNebSession::new(config(), seed()).unwrap();
    let last = loop {
        let report = session.step(&direct).unwrap();
        if report.status != LineNebStatus::Running {
            break report;
        }
    };
    assert_eq!(last.status, LineNebStatus::Converged);
    let expected = session.positions();
    let direct_rows = direct.rows.load(Relaxed);

    for (measurement, distance) in [
        (BandMeasurement::AllImages, None),
        (BandMeasurement::AllImages, Some(0.5)),
        (BandMeasurement::LeastKnown(1), None),
        (BandMeasurement::LeastKnown(3), Some(0.5)),
    ] {
        let surface = Gate::default();
        let initial = MeasuredBand::measure(&surface, seed()).unwrap();
        let model = model(initial.positions.view(), &initial.samples());
        let mut options = LearnedBandOptions::default()
            .with_measurement(measurement)
            .with_endpoint_energy_tol(1e-8);
        options.max_distance = distance;
        let found =
            optimize_learned_line_neb(&config(), initial, &surface, &model, &options, |_| ())
                .unwrap();
        let rows = surface.rows.load(Relaxed);
        println!(
            "{measurement:?} {distance:?}: {:?}, {rows} rows for {direct_rows}, {} fits, {} rounds",
            found.status, found.state.counts.fits, found.state.counts.rounds
        );
        assert!(found.converged());
        let apart = largest_distance(found.state.band.positions.rows(), expected.rows());
        println!("largest distance {apart:e}");
        assert!(apart < 1e-3);
        assert!(4 * rows < direct_rows);
    }
}

/// Half of the instanton in the imaginary time 8. In less than 5.7 the
/// particle rests on the barrier.
#[test]
fn a_ring_moves_on_a_gaussian_process() {
    let (free, kind) = (Array2::zeros((3, 3)), ReferenceDiscretization::default());
    let ring = RingAction::new(free.view(), kind, 8.0, 16, RingClosure::Reflected).unwrap();
    let start: Vec<_> = (0..16)
        .map(|j| array![0.8 * (PI * (j as f64 + 0.5) / 16.0).cos(), 0.05, -0.05])
        .collect();
    let options = RingSearchOptions::default();
    let direct = Gate::default();
    let expected = optimize_ring(&ring, &start, None, &direct, &options, |_| ()).unwrap();
    assert!(expected.converged());

    let gate = Gate::default();
    let points = Array2::from_shape_fn((16, 3), |(j, c)| start[j][c]);
    let values = gate.eval_batch(points.view()).unwrap();
    let model = model(points.view(), &values);
    let surface = ModelledSurface::new(&gate, &model);
    surface.remember(points.view(), &values).unwrap();
    let options = LearnedPathOptions::new(options);
    let found = optimize_learned_ring(&ring, &start, None, &surface, &options, |_| ()).unwrap();
    let (path, exact) = (&found.state.path, &expected.state.path);
    let apart = largest_distance(
        path.iter().map(|q| q.view()),
        exact.iter().map(|q| q.view()),
    );
    println!(
        "{:?}, {} rows for {} and {} Hessians, {} fits, largest distance {apart:e}",
        found.status,
        gate.rows.load(Relaxed),
        direct.rows.load(Relaxed),
        expected.state.counts.search_hessians,
        surface.fits(),
    );
    assert!(found.converged());
    assert!(apart < 1e-6);
    let error = found.state.evaluation.action - expected.state.evaluation.action;
    assert!(error.abs() < 1e-12, "{error:e}");
}
