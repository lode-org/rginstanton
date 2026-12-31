//! A start near the crossover temperature: a small oscillation about the
//! saddle.
//!
//! Just below the crossover the orbit is a cosine along the unstable mode of
//! the saddle, and its amplitude grows from zero (Grabert and Weiss, Phys.
//! Rev. Lett. 53, 1787 (1984), doi:10.1103/PhysRevLett.53.1787). It never
//! comes near the minimum, so no motion along a geodesic of zero energy has
//! its period. Here it is a cosine series in time. The third and fourth
//! derivatives of the surface along the mode give the first amplitude and the
//! drift of the centre, and a secant method on the coefficients follows the
//! orbit to the period asked for, with the forces of the surface at a few
//! times.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView2, s};

use super::numeric::{dot, norm};
use crate::error::SaddleError;
use crate::path_search::{PathSurface, evaluate_points};

/// Terms of the cosine series, the mean included, and the times in half a
/// period at which the forces are read.
const TERMS: usize = 6;
const TIMES: usize = 12;
/// Longest period, in crossover periods. A longer one needs more terms.
pub(super) const LONGEST: f64 = 3.0;
/// Ratio of two periods on the way to the one asked for.
const STAGE: f64 = 1.25;
/// Steps for one of these periods.
const STEPS: usize = 25;
/// Distance from the saddle at which the derivatives are first measured, and
/// the largest first amplitude, in distances of the saddle from the minimum.
const PROBE: f64 = 0.1;
const FIRST_AMPLITUDE: f64 = 0.5;
/// Largest amplitude, in the same distances.
const LARGEST_AMPLITUDE: f64 = 2.0;
/// Longest step, in amplitudes.
const LONGEST_STEP: f64 = 0.4;
/// Force that is left at a period on the way and at the last, over the one
/// that drives an amplitude away from the saddle.
const ON_THE_WAY: f64 = 0.2;
const SETTLED: f64 = 0.05;
/// Largest change of the energy along the oscillation, over the range of the
/// potential on it. Forces that do not belong to the energies change it more.
const LARGEST_CHANGE: f64 = 0.3;

/// The saddle in its normal modes, with the unstable one first and pointing
/// away from the minimum, which is the origin.
pub(super) struct Saddle {
    position: Array1<f64>,
    /// Curvature of each mode; that of the first is negative.
    curvatures: Array1<f64>,
    modes: Array2<f64>,
    /// Distance from the minimum.
    distance: f64,
}

/// A closed motion as a cosine series in time.
pub(super) struct Oscillation {
    /// The place about which the points are given.
    position: Array1<f64>,
    /// Coefficients of the point, one row for each term.
    points: Array2<f64>,
    /// Coefficients of the energy.
    energies: Array1<f64>,
    period: f64,
}

/// Energies and forces at [`TIMES`], and what is left of the equation of
/// motion in each term.
struct Balance {
    energies: Array1<f64>,
    force: Array2<f64>,
}

/// The coefficients of an orbit, and the energies at [`TIMES`].
type Settled = (Array2<f64>, Array1<f64>);

impl Saddle {
    pub(super) fn new(
        position: Array1<f64>,
        curvatures: Array1<f64>,
        mut modes: Array2<f64>,
    ) -> Self {
        if dot(modes.column(0), position.view()) < 0.0 {
            modes.column_mut(0).mapv_inplace(|x| -x);
        }
        Self {
            distance: norm(position.view()),
            position,
            curvatures,
            modes,
        }
    }

    /// The orbit of this period, or none when it does not grow out of the
    /// saddle.
    pub(super) fn oscillation<S: PathSurface + ?Sized>(
        &self,
        period: f64,
        surface: &S,
    ) -> Result<Option<Oscillation>, SaddleError> {
        let unstable = (-self.curvatures[0]).sqrt();
        let ratio = period * unstable / (2.0 * PI);
        if !(ratio > 1.0 && ratio <= LONGEST) {
            return Ok(None);
        }
        let stages = (rgsafemath_core::ln_certified(ratio) / rgsafemath_core::ln_certified(STAGE))
            .ceil()
            .max(1.0);
        let frequency =
            |stage: f64| unstable / rgsafemath_core::pow_certified(ratio, stage / stages);
        let mut last = frequency(1.0);
        let mut series = self.first(last, surface)?;
        let mut energies = Array1::zeros(TIMES);
        for stage in 1..=stages as usize {
            let now = frequency(stage as f64);
            let growth = (self.drive(now) / self.drive(last)).sqrt();
            for (term, mut row) in series.rows_mut().into_iter().enumerate() {
                row *= if term == 1 { growth } else { growth * growth };
            }
            let end = stage as f64 >= stages;
            let settled = if end { SETTLED } else { ON_THE_WAY };
            match self.settle(series, now, settled, surface)? {
                Some(found) => (series, energies) = found,
                None => return Ok(None),
            }
            last = now;
        }
        let found = Oscillation {
            position: self.position.clone(),
            points: series.dot(&self.modes.t()),
            energies: cosines(energies.view().insert_axis(ndarray::Axis(1)))
                .column(0)
                .to_owned(),
            period,
        };
        Ok((found.change(&energies) <= LARGEST_CHANGE).then_some(found))
    }

    /// What pulls an oscillation of this frequency away from the saddle, per
    /// amplitude.
    fn drive(&self, frequency: f64) -> f64 {
        -self.curvatures[0] - frequency * frequency
    }

    /// The oscillation of the third and fourth derivatives along the unstable
    /// mode. They are measured at a fixed distance and then at the amplitude.
    fn first<S: PathSurface + ?Sized>(
        &self,
        frequency: f64,
        surface: &S,
    ) -> Result<Array2<f64>, SaddleError> {
        let largest = FIRST_AMPLITUDE * self.distance;
        let mode = self.modes.column(0);
        let mut amplitude = PROBE * self.distance;
        let mut series = Array2::zeros((TERMS, self.position.len()));
        for _ in 0..2 {
            let points = [amplitude, -amplitude].map(|x| &self.position + &(&mode * x));
            let found = evaluate_points(surface, &points)?;
            let (ahead, behind) = (&found[0].gradient, &found[1].gradient);
            let square = amplitude * amplitude;
            let third = self.modes.t().dot(&(ahead + behind)) / square;
            let slope = dot((ahead - behind).view(), mode) / (2.0 * amplitude);
            let fourth = 6.0 * (slope - self.curvatures[0]) / square;
            let answer = |term: usize| {
                Array1::from_shape_fn(third.len(), |mode| {
                    -third[mode] / (4.0 * self.stiffness(term, mode, frequency))
                })
            };
            let (mean, double) = (answer(0), answer(2));
            let hold = third.dot(&mean) + 0.5 * third.dot(&double) + fourth / 8.0;
            let square = self.drive(frequency) / hold;
            amplitude = if square > 0.0 && square < largest * largest {
                square.sqrt()
            } else {
                // The orbit does not grow out of the saddle, or not slowly.
                largest
            };
            series.row_mut(0).assign(&(mean * (amplitude * amplitude)));
            series.row_mut(1)[0] = amplitude;
            series
                .row_mut(2)
                .assign(&(double * (amplitude * amplitude)));
        }
        Ok(series)
    }

    /// Change of the force in a term of the series with its coefficient.
    fn stiffness(&self, term: usize, mode: usize, frequency: f64) -> f64 {
        let inertia = (term as f64 * frequency).powi(2);
        match (term, mode) {
            // The amplitude `a` has the force `(b a^2 - drive) a`.
            (1, 0) => 2.0 * self.drive(frequency),
            // Along the orbit the barrier is flatter than at its top.
            (2.., 0) => (inertia + self.curvatures[0]).max(0.5 * inertia),
            _ => inertia + self.curvatures[mode],
        }
    }

    /// The series near `series` that solves the equation of motion, by the
    /// good Broyden method, and the energies on it.
    fn settle<S: PathSurface + ?Sized>(
        &self,
        mut series: Array2<f64>,
        frequency: f64,
        settled: f64,
        surface: &S,
    ) -> Result<Option<Settled>, SaddleError> {
        let shape = series.raw_dim();
        let stiffness =
            Array2::from_shape_fn(shape, |(term, mode)| self.stiffness(term, mode, frequency));
        let mut updates: Vec<(Array2<f64>, Array2<f64>)> = Vec::new();
        let mut balance = self.balance(&series, frequency, surface)?;
        for _ in 0..STEPS {
            let amplitude = series[[1, 0]];
            let force = size(&balance.force);
            if !(amplitude > 0.0 && amplitude < LARGEST_AMPLITUDE * self.distance) {
                return Ok(None);
            }
            if force <= settled * self.drive(frequency) * amplitude {
                return Ok(Some((series, balance.energies)));
            }
            let answer = |force: &Array2<f64>| {
                updates
                    .iter()
                    .fold(force / &stiffness, |sum, (left, right)| {
                        sum + left * (right * force).sum()
                    })
            };
            let mut step = -answer(&balance.force);
            let longest = LONGEST_STEP * amplitude;
            let length = size(&step);
            if length > longest {
                step *= longest / length;
            }
            series += &step;
            let next = self.balance(&series, frequency, surface)?;
            let moved = answer(&(&next.force - &balance.force));
            let along = (&step * &moved).sum();
            if along.abs() > 1e-12 * step.mapv(|x| x * x).sum() {
                // The row `step^T H` of the inverse `H` so far.
                let row = updates
                    .iter()
                    .fold(&step / &stiffness, |sum, (left, right)| {
                        sum + right * (left * &step).sum()
                    });
                updates.push(((&step - &moved) / along, row));
            }
            balance = next;
        }
        Ok(None)
    }

    fn balance<S: PathSurface + ?Sized>(
        &self,
        series: &Array2<f64>,
        frequency: f64,
        surface: &S,
    ) -> Result<Balance, SaddleError> {
        let shifts = series.dot(&self.modes.t());
        let points: Vec<_> = (0..TIMES)
            .map(|j| &self.position + &sum(shifts.view(), phase(j)))
            .collect();
        let found = evaluate_points(surface, &points)?;
        let mut forces = Array2::zeros((TIMES, self.position.len()));
        for (mut row, value) in forces.rows_mut().into_iter().zip(&found) {
            row.assign(&value.gradient);
        }
        let mut force = cosines(forces.dot(&self.modes).view())
            .slice(s![..TERMS, ..])
            .to_owned();
        for (term, mut row) in force.rows_mut().into_iter().enumerate() {
            row.scaled_add((term as f64 * frequency).powi(2), &series.row(term));
        }
        Ok(Balance {
            energies: found.iter().map(|value| value.energy).collect(),
            force,
        })
    }
}

impl Oscillation {
    /// The point and the energy at this time after the outer turning point.
    pub(super) fn at(&self, time: f64) -> (Array1<f64>, f64) {
        let phase = 2.0 * PI * time / self.period;
        let energy = sum(self.energies.view().insert_axis(ndarray::Axis(1)), phase);
        (&self.position + &sum(self.points.view(), phase), energy[0])
    }

    /// The largest change of `V - p^2 / 2`, over the range of `V`.
    fn change(&self, potential: &Array1<f64>) -> f64 {
        let frequency = 2.0 * PI / self.period;
        let range = |values: &mut dyn Iterator<Item = f64>| {
            let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
                (low.min(x), high.max(x))
            });
            high - low
        };
        let total = range(&mut potential.iter().enumerate().map(|(j, energy)| {
            let momentum = self.points.rows().into_iter().enumerate().fold(
                Array1::<f64>::zeros(self.position.len()),
                |sum, (term, row)| {
                    let rate = term as f64 * frequency;
                    sum - &(&row * (rate * rgsafemath_core::sin_certified(term as f64 * phase(j))))
                },
            );
            energy - 0.5 * dot(momentum.view(), momentum.view())
        }));
        total / range(&mut potential.iter().copied())
    }
}

/// Phase of one of the [`TIMES`].
fn phase(j: usize) -> f64 {
    PI * (j as f64 + 0.5) / TIMES as f64
}

/// The coefficients of the cosine series through values at the [`TIMES`], one
/// column for each quantity.
fn cosines(values: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((TIMES, TIMES), |(term, j)| {
        let weight = if term == 0 { 1.0 } else { 2.0 } / TIMES as f64;
        weight * rgsafemath_core::cos_certified(term as f64 * phase(j))
    })
    .dot(&values)
}

/// A cosine series at one phase.
fn sum(coefficients: ArrayView2<'_, f64>, phase: f64) -> Array1<f64> {
    Array1::from_shape_fn(coefficients.nrows(), |term| {
        rgsafemath_core::cos_certified(term as f64 * phase)
    })
    .dot(&coefficients)
}

fn size(values: &Array2<f64>) -> f64 {
    values.mapv(|x| x * x).sum().sqrt()
}
