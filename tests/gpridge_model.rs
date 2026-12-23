//! A fixed-energy band that moves on the Gaussian process of GPRidge, against
//! the band that a session on the surface itself finds.
#![cfg(feature = "gpridge")]

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rginstanton::gpridge::{Model, SearchSettings};
use rginstanton::{
    BandMeasurement, BandSurface, LearnedBandOptions, LineNebConfig, LineNebSession, LineNebStatus,
    MeasuredBand, SaddleError, optimize_learned_line_neb,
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
        let settings = SearchSettings {
            covariance_noise_variance: Some(1e-12),
            jitter_variance: Some(1e-12),
            ..Default::default()
        };
        let places = GATE.concat();
        let model = Model::fit(
            &[1],
            &[6; 4],
            &places,
            initial.positions.view(),
            &initial.samples(),
            &settings,
        )
        .unwrap();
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
        let apart = (&found.state.band.positions - &expected)
            .rows()
            .into_iter()
            .map(|r| r.dot(&r).sqrt())
            .fold(0.0, f64::max);
        println!("largest distance {apart:e}");
        assert!(apart < 1e-3);
        assert!(4 * rows < direct_rows);
    }
}
