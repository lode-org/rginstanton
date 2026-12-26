//! The periodic orbit along a stationary band.

use ndarray::Array2;

use super::{LineNebConfig, MeasuredBand, evaluate, linear_link, segments};
use crate::SaddleError;
use crate::orbit_check::refuse_wrong_band_forces;

/// The orbit that runs along a band and back at its fixed energy.
///
/// The potential is taken linear on each link, for which the action, the
/// imaginary time and the position at a given time are elementary functions
/// that stay regular at a turning point. Actions are divided by `hbar`, as
/// everywhere in this module.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LineNebOrbit {
    /// Abbreviated action of the closed orbit, twice that of the band.
    pub action: f64,
    /// Imaginary time of the closed orbit.
    pub period: f64,
    /// Temperature at which the orbit is an instanton, `hbar / (k_B period)`.
    pub temperature: f64,
    /// Euclidean action, `action + E period / hbar`.
    pub euclidean_action: f64,
    /// Positions at equal steps of the imaginary time, one bead per row,
    /// starting at the first image. The bead after half of them is the last
    /// image, and the rest retrace the first half.
    pub ring: Array2<f64>,
}

impl LineNebConfig {
    /// The orbit along `band`, sampled at `beads` equal steps of its period.
    ///
    /// `band` should be stationary: the orbit is a classical one only then.
    /// Each end image must lie within `energy_tol` of [`Self::energy`] with its
    /// link entering the barrier, and counts as a turning point.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::evaluate`]. [`SaddleError::Invalid`] when an end
    /// image is no turning point, when the forces along the band do not match
    /// its energies, for an odd number of beads or fewer than four, and when
    /// `boltzmann` or `energy_tol` is not positive. When the fitted force scale
    /// is positive and only one to three images sit in the upper half of its
    /// barrier, the force-mismatch error also says that the band needs more
    /// images.
    pub fn orbit(
        &self,
        band: &MeasuredBand,
        beads: usize,
        boltzmann: f64,
        energy_tol: f64,
    ) -> Result<LineNebOrbit, SaddleError> {
        super::require_positive("Boltzmann constant", boltzmann)?;
        super::require_positive("turning energy tolerance", energy_tol)?;
        if beads < 4 || !beads.is_multiple_of(2) {
            return Err(SaddleError::Invalid(
                "LI-NEB orbit needs an even number of at least four beads".into(),
            ));
        }
        let (metric, q) = self.chart_of(band)?;
        let evaluation = evaluate(self, &metric, q.view(), band, 0)?;
        if evaluation.endpoint_energy_error > energy_tol {
            return Err(SaddleError::Invalid(format!(
                "LI-NEB end image is {} away from the fixed energy",
                evaluation.endpoint_energy_error
            )));
        }
        refuse_wrong_band_forces(band)?;
        if !evaluation.enters_barrier {
            return Err(SaddleError::Invalid(
                "LI-NEB energy falls from an end image towards its neighbour, so that end is no \
                 turning point"
                    .into(),
            ));
        }
        let (_, lengths) = segments(q.view())?;
        let links = lengths.len();
        let mut height = &band.energies - self.energy;
        height[0] = 0.0;
        height[links] = 0.0;
        let mut action = 0.0;
        let mut times = vec![0.0];
        for (i, length) in lengths.iter().enumerate() {
            let link = linear_link(i, height[i], height[i + 1])?;
            action += length * link.momentum;
            times.push(times[i] + length * link.slowness);
        }
        let half = times[links];
        let period = 2.0 * half;
        let mut ring = Array2::zeros((beads, band.positions.ncols()));
        for (bead, mut position) in ring.rows_mut().into_iter().enumerate() {
            let time = period * bead.min(beads - bead) as f64 / beads as f64;
            let i = times[1..links].partition_point(|end| *end <= time);
            let part = ((time - times[i]) / (times[i + 1] - times[i])).clamp(0.0, 1.0);
            // The momentum, and so the root of the height, is linear in time.
            let (a, b) = (height[i].sqrt(), height[i + 1].sqrt());
            let along = part * (2.0 * a + (b - a) * part) / (a + b);
            let (left, right) = (band.positions.row(i), band.positions.row(i + 1));
            position.assign(&((1.0 - along) * &left + along * &right));
        }
        let action = 2.0 * action / self.reduced_planck;
        let orbit = LineNebOrbit {
            action,
            period,
            temperature: self.reduced_planck / (boltzmann * period),
            euclidean_action: action + self.energy * period / self.reduced_planck,
            ring,
        };
        let numbers = [orbit.action, orbit.temperature, orbit.euclidean_action];
        if !numbers.iter().chain(&orbit.ring).all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("LI-NEB orbit"));
        }
        Ok(orbit)
    }
}
