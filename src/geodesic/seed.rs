//! A periodic path formed by a harmonic dwell and a measured Jacobi arc.
//!
//! The position at time `t` in the dwell is the cut scaled by
//! `cosh(omega t) / cosh(omega t_tail)` in each mode. That factor is evaluated
//! as a difference of logarithms so a long dwell, whose hyperbolic cosine
//! overflows, still has a finite ratio. Points on the arc follow the time of a
//! potential that is linear on each link. They are a start for a search and
//! not a stationary path.

use ndarray::{Array1, ArrayView2};
use rgsafemath_core::exp_certified;

use super::numeric::norm;
use super::period::{ThermalJacobiPeriod, match_thermal_jacobi_period};
use crate::error::SaddleError;
use crate::gaussian_segment::NormalModes;
use crate::harmonic_reference::PotentialEvaluation;
use crate::harmonic_tail::log_sech;

/// Harmonic dwell joined to one measured spatial arc, over one period.
#[derive(Debug, Clone)]
pub struct ThermalGeodesicSeed {
    modes: NormalModes,
    modal_cut: Array1<f64>,
    path: Vec<Array1<f64>>,
    energies: Vec<f64>,
    times: Vec<f64>,
    matched: ThermalJacobiPeriod,
    period: f64,
}

impl ThermalGeodesicSeed {
    /// `well` is the mass-weighted curvature at the minimum. `path` runs from
    /// the harmonic cut to beyond the outer turning point, and `values` are
    /// the surface there. `period` is `hbar / (k_B T)`.
    pub fn new(
        well: ArrayView2<'_, f64>,
        path: &[Array1<f64>],
        values: &[PotentialEvaluation],
        period: f64,
        hbar: f64,
    ) -> Result<Self, SaddleError> {
        let matched = match_thermal_jacobi_period(well, path, values, period, hbar)?;
        let modes = NormalModes::new(well, "thermal seed well")?;
        let modal_cut = modes.vectors.t().dot(&path[0]);
        let mut stored = path.to_vec();
        let last = stored.len() - 1;
        stored[last] = matched.outer_turning_point.clone();
        let mut energies: Vec<f64> = values.iter().map(|value| value.energy).collect();
        let last_energy = energies.len() - 1;
        energies[last_energy] = matched.energy;
        let mut times = Vec::with_capacity(stored.len() - 1);
        let mut duration = 0.0;
        for j in 0..stored.len() - 1 {
            let above = energies[j] - matched.energy;
            let below = energies[j + 1] - matched.energy;
            let length = norm((&stored[j + 1] - &stored[j]).view());
            if !(above > 0.0 && below >= 0.0 && length > 0.0 && length.is_finite()) {
                return Err(SaddleError::Invalid(
                    "Resolved thermal seed arc required".into(),
                ));
            }
            let time = std::f64::consts::SQRT_2 * length / (above.sqrt() + below.sqrt());
            if !(time > 0.0 && time.is_finite()) {
                return Err(SaddleError::Invalid(
                    "Finite thermal seed traversal time required".into(),
                ));
            }
            times.push(time);
            duration += time;
        }
        if (2.0 * (matched.tail_half_duration + duration) - period).abs() > 1e-10 * period.max(1.0)
        {
            return Err(SaddleError::Solver(
                "Thermal seed traversal does not match its period".into(),
            ));
        }
        Ok(Self {
            modes,
            modal_cut,
            path: stored,
            energies,
            times,
            matched,
            period,
        })
    }

    /// The energy and durations this seed was built from.
    pub fn matching(&self) -> &ThermalJacobiPeriod {
        &self.matched
    }

    /// Position at `time` in `[0, period]`. The return half repeats the outward half.
    pub fn at(&self, mut time: f64) -> Result<Array1<f64>, SaddleError> {
        if !time.is_finite() || time < 0.0 || time > self.period {
            return Err(SaddleError::Invalid(
                "Thermal seed time must lie in one period".into(),
            ));
        }
        time = time.min(self.period - time);
        if time >= 0.5 * self.period {
            return Ok(self.path[self.path.len() - 1].clone());
        }
        if time <= self.matched.tail_half_duration {
            let mut modal = Array1::zeros(self.modal_cut.len());
            for j in 0..modal.len() {
                let frequency = self.modes.frequencies[j];
                modal[j] = self.modal_cut[j]
                    * exp_certified(
                        log_sech(frequency * self.matched.tail_half_duration)
                            - log_sech(frequency * time),
                    );
            }
            return Ok(self.modes.vectors.dot(&modal));
        }
        time -= self.matched.tail_half_duration;
        for j in 0..self.times.len() {
            if time > self.times[j] && j + 1 < self.times.len() {
                time -= self.times[j];
                continue;
            }
            let chord = &self.path[j + 1] - &self.path[j];
            let length = norm(chord.view());
            let scaled = time.clamp(0.0, self.times[j]) / length;
            let fraction = scaled
                * ((2.0 * (self.energies[j] - self.matched.energy)).sqrt()
                    + 0.5 * (self.energies[j + 1] - self.energies[j]) * scaled);
            if !(-1e-12..=1.0 + 1e-12).contains(&fraction) {
                return Err(SaddleError::Solver(
                    "Thermal seed interpolation leaves its link".into(),
                ));
            }
            return Ok(&self.path[j] + &(&chord * fraction.clamp(0.0, 1.0)));
        }
        Err(SaddleError::Solver(
            "Thermal seed arc has no containing link".into(),
        ))
    }

    /// `beads` samples of one period, with the second half the reverse of the first.
    ///
    /// Bead `k` is at time `k * period / beads`. A reflected ring of this crate
    /// stores one half and places stored node `j` at `step * (j + 0.5)`, with
    /// `step = period / (2 * nodes)` and the outer turning point at time zero.
    /// That node is [`Self::at`] at `period / 2 - step * (j + 0.5)`, because
    /// [`Self::at`] measures time from the well. This method is the full ring.
    pub fn ring(&self, beads: usize) -> Result<Vec<Array1<f64>>, SaddleError> {
        if beads < 4 {
            return Err(SaddleError::Invalid(
                "At least four thermal seed beads required".into(),
            ));
        }
        let mut result = vec![self.at(0.0)?; beads];
        for j in 1..=beads / 2 {
            result[j] = self.at(self.period * (j as f64 / beads as f64))?;
            result[beads - j] = result[j].clone();
        }
        Ok(result)
    }
}
