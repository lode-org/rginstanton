//! Interior images that a step carries out of the barrier.

use ndarray::{Array1, Array2, ArrayView1};

use super::MeasuredBand;
use super::rule::norm;
use crate::mass_metric::{MassMetric, MetricCovector, MetricPoint};
use crate::{BandSurface, SaddleError};

/// What a session does with a trial band that has an interior image at or
/// below the fixed energy.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum InteriorBelowEnergy {
    /// Evaluate the forces there. Every rule but
    /// [`super::LineNebRule::Smoothed`] refuses such an image, which ends the
    /// step with [`SaddleError::Invalid`] and leaves the band where it was.
    #[default]
    Refuse,
    /// Move the image back into the barrier first.
    Restore(InteriorRestoration),
}

/// Newton steps that bring images back above a fixed energy.
///
/// Each image at or below the energy `E` moves along its gradient to where a
/// linear potential reaches `E` plus a margin: a tenth of the height above
/// `E` that the image had before the trial, at least four times
/// [`Self::energy_tol`]. Only the moved images are evaluated again.
///
/// Start from [`Self::default`] and chain the `with_*` setters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct InteriorRestoration {
    /// Longest move of one image in one correction, in the mass-scaled chart.
    pub max_step: f64,
    /// Corrections before the trial is given up.
    pub max_corrections: usize,
    /// Resolution of the energy.
    pub energy_tol: f64,
}

impl Default for InteriorRestoration {
    /// Four corrections of at most 0.05 with energies resolved to 1e-9. The
    /// step and the energy are values in units where `hbar = 1`.
    fn default() -> Self {
        Self {
            max_step: 0.05,
            max_corrections: 4,
            energy_tol: 1.0e-9,
        }
    }
}

with_setters!(InteriorRestoration {
    with_max_step => max_step: val f64,
    with_max_corrections => max_corrections: val usize,
    with_energy_tol => energy_tol: val f64,
});

/// Outcome of [`InteriorRestoration::restore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RestoredInterior {
    /// Whether every interior image now lies above the energy.
    pub feasible: bool,
    /// Surface calls.
    pub calls: usize,
    /// Image rows passed to the surface.
    pub rows: usize,
}

impl InteriorRestoration {
    pub(super) fn check(&self) -> Result<(), SaddleError> {
        super::require_positive("restoration step", self.max_step)?;
        super::require_positive("restoration energy tolerance", self.energy_tol)
    }

    /// Move the interior images of `band` that lie at or below `energy` back
    /// above it.
    ///
    /// `source_energies` are the energies of the band the trial started from,
    /// one per image. `band` keeps the last corrected images also when the
    /// result is not feasible: after [`Self::max_corrections`], or when an
    /// image has no gradient to follow.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the energies do not match the band,
    /// [`SaddleError::Invalid`] for a step or tolerance that is not positive,
    /// and the errors of [`MeasuredBand::measure`].
    pub fn restore(
        &self,
        surface: &impl BandSurface,
        metric: &MassMetric,
        energy: f64,
        source_energies: ArrayView1<'_, f64>,
        band: &mut MeasuredBand,
    ) -> Result<RestoredInterior, SaddleError> {
        self.check()?;
        band.require_gradients()?;
        let images = band.positions.nrows();
        if images < 3 || band.energies.len() != images || source_energies.len() != images {
            return Err(SaddleError::Shape(
                "LI-NEB restoration needs a band of at least three images and the energies it \
                 started from"
                    .into(),
            ));
        }
        let mut restored = RestoredInterior::default();
        loop {
            let crossed: Vec<usize> = (1..images - 1)
                .filter(|&j| band.energies[j] <= energy)
                .collect();
            restored.feasible = crossed.is_empty();
            if restored.feasible || restored.calls == self.max_corrections {
                return Ok(restored);
            }
            let mut probes = Array2::zeros((crossed.len(), band.positions.ncols()));
            for (mut probe, &j) in probes.rows_mut().into_iter().zip(&crossed) {
                let margin = (4.0 * self.energy_tol).max(0.1 * (source_energies[j] - energy));
                let rise = energy + margin - band.energies[j];
                match linear_rise(metric, band, j, rise, self.max_step)? {
                    Some(point) => probe.assign(&point),
                    None => return Ok(restored),
                }
            }
            let moved = MeasuredBand::measure(surface, probes)?;
            restored.calls += 1;
            restored.rows += crossed.len();
            band.replace(&crossed, &moved);
        }
    }
}

/// Where a potential linear around image `j` has changed by `rise`, but no
/// farther than `max_step` in the mass-scaled chart. `None` when the image has
/// no gradient to follow.
pub(super) fn linear_rise(
    metric: &MassMetric,
    band: &MeasuredBand,
    j: usize,
    rise: f64,
    max_step: f64,
) -> Result<Option<Array1<f64>>, SaddleError> {
    let slope = metric.weight_covector(MetricCovector::new(band.gradients.row(j)))?;
    let mut step = &slope * (rise / slope.dot(&slope));
    let length = norm(step.view());
    if !length.is_finite() {
        return Ok(None);
    }
    if length > max_step {
        step *= max_step / length;
    }
    let moved = metric.weight_point(MetricPoint::new(band.positions.row(j)))? + step;
    metric
        .unweight_point(MetricPoint::new(moved.view()))
        .map(Some)
}
