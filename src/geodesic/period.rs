//! Thermal period of a harmonic dwell joined to a Jacobi arc.
//!
//! The round trip is `2 t_tail + 2 t_arc(E)`. The tail duration is the unknown,
//! and the energy follows from it, including after the energy itself has
//! underflowed. Moving the outer endpoint onto `V = E` is required for the
//! period to be the derivative of the abbreviated action: an endpoint held
//! fixed differentiates only the integrand. Affleck (Phys. Rev. Lett. 46, 388
//! (1981), doi:10.1103/PhysRevLett.46.388) gives the thermal instanton and the
//! crossover; the derivative identity itself is the Maupertuis relation for
//! the Jacobi action, with the sign that follows because that action falls as
//! the energy rises.

use ndarray::{Array1, Array2, ArrayView2};
use rgmin::root::{RootError, brent};

use super::numeric::{dot, mv, norm};
use crate::error::SaddleError;
use crate::harmonic_reference::PotentialEvaluation;
use crate::harmonic_tail::HarmonicTurningTail;
use crate::line_neb::linear_potential_action;

/// One energy at which a harmonic tail and a Jacobi arc share a period.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ThermalJacobiPeriod {
    pub energy: f64,
    pub log_energy: f64,
    pub tail_half_duration: f64,
    pub one_way_arc_time: f64,
    pub abbreviated_action: f64,
    pub canonical_action: f64,
    pub period: f64,
    pub period_residual: f64,
    pub outer_contour_energy_error: f64,
    pub matching_energy_error: f64,
    pub outer_turning_displacement: f64,
    pub cut_momentum_residual: f64,
    pub tail_momentum: Array1<f64>,
    /// Where the motion turns beside the minimum.
    pub inner_turning_point: Array1<f64>,
    pub outer_turning_point: Array1<f64>,
}

/// Straight last chord moved onto `V = energy`, and the Jacobi integral there.
pub fn jacobi_arc_to_turning_contour(
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    energy: f64,
) -> Result<(f64, f64, Array1<f64>), SaddleError> {
    if path.len() < 3 || native.len() != path.len() {
        return Err(SaddleError::Invalid(
            "Matching spatial arc nodes and energies required".into(),
        ));
    }
    let last = path.len() - 1;
    let slope = native[last - 1].energy - native[last].energy;
    if !(slope > 0.0 && native[last - 1].energy > energy && slope.is_finite()) {
        return Err(SaddleError::Invalid(
            "A descending native outer turning chord is required".into(),
        ));
    }
    let fraction = (native[last - 1].energy - energy) / slope;
    let turning = &path[last - 1] + &(&(&path[last] - &path[last - 1]) * fraction);
    let dimension = path[0].len();
    let mut positions = Array2::zeros((path.len(), dimension));
    let mut gradients = Array2::zeros((path.len(), dimension));
    let mut energies = Array1::zeros(path.len());
    for (j, point) in path.iter().enumerate() {
        positions.row_mut(j).assign(point);
        gradients.row_mut(j).assign(&native[j].gradient);
        energies[j] = native[j].energy;
    }
    positions.row_mut(last).assign(&turning);
    energies[last] = energy;
    let masses = Array1::ones(dimension);
    // The factor `1 / hbar` is one here, so the action is the Jacobi integral.
    let integral = linear_potential_action(
        positions.view(),
        energies.view(),
        gradients.view(),
        masses.view(),
        energy,
        1.0,
    )?;
    Ok((integral.action, integral.traversal_time, turning))
}

/// Solve `2 t_tail + 2 t_arc(E) = period` on the low-energy branch.
///
/// At half the period the tail alone fills the round trip, and the residual is
/// twice the time on the arc. The bracket walks from there in 128 equal steps
/// down to the tail that has half the lowest positive energy on the arc, and the
/// first change of sign is the low-energy branch. Brent's method finds the root
/// in it. A residual above `2e-13` times the period is an error.
pub fn match_thermal_jacobi_period(
    well: ArrayView2<'_, f64>,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    thermal_period: f64,
    hbar: f64,
) -> Result<ThermalJacobiPeriod, SaddleError> {
    if path.len() < 3
        || native.len() != path.len()
        || !(thermal_period > 0.0 && thermal_period.is_finite())
        || !(hbar > 0.0 && hbar.is_finite())
    {
        return Err(SaddleError::Invalid(
            "Finite positive thermal scales and a matching spatial arc required".into(),
        ));
    }
    let tail = HarmonicTurningTail::new(well)?;
    let cut = path[0].view();
    if cut.len() != well.nrows() || cut.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::Invalid(
            "Harmonic cut and spatial metric differ".into(),
        ));
    }
    let cut_energy = 0.5 * dot(cut, mv(well, cut).view());
    let mut bound = cut_energy;
    for value in native.iter().take(native.len() - 1) {
        if !(value.energy > 0.0 && value.energy.is_finite()) {
            return Err(SaddleError::Invalid(
                "The measured spatial arc must enter the forbidden region".into(),
            ));
        }
        bound = bound.min(value.energy);
    }
    if !(bound > 0.0 && bound.is_finite()) {
        return Err(SaddleError::Invalid(
            "A positive harmonic matching energy is required".into(),
        ));
    }
    let minimum_time = tail.half_duration_for_log_energy(
        cut,
        rgsafemath_core::ln_certified(bound) - std::f64::consts::LN_2,
        hbar,
    )?;
    let maximum_time = 0.5 * thermal_period;
    if !(minimum_time.is_finite() && maximum_time.is_finite() && minimum_time < maximum_time) {
        return Err(SaddleError::Invalid(
            "Thermal period is too short for this harmonic-cut branch".into(),
        ));
    }
    let evaluate = |duration: f64| -> Result<ThermalJacobiPeriod, SaddleError> {
        period_at(
            &tail,
            path,
            native,
            cut_energy,
            thermal_period,
            hbar,
            duration,
        )
    };
    let mut right = maximum_time;
    let mut left = minimum_time;
    let mut bracketed = false;
    for j in 1..=128 {
        let candidate = maximum_time - (maximum_time - minimum_time) * (j as f64 / 128.0);
        let lower = evaluate(candidate)?;
        if lower.period_residual <= 0.0 {
            left = candidate;
            bracketed = true;
            break;
        }
        right = candidate;
    }
    if !bracketed {
        return Err(SaddleError::Invalid(
            "No tail-dominated thermal period bracket on this spatial arc".into(),
        ));
    }
    let unmatched =
        || SaddleError::Solver("Thermal spatial period matching does not converge".into());
    let duration = brent(
        |duration| Ok(evaluate(duration)?.period_residual),
        left,
        right,
        0.0,
        2e-14 * thermal_period,
        100,
    )
    .map_err(|error| match error {
        RootError::Evaluator(error) => error,
        _ => unmatched(),
    })?;
    let state = evaluate(duration)?;
    if state.period_residual.abs() <= 2e-13 * thermal_period {
        Ok(state)
    } else {
        Err(unmatched())
    }
}

#[allow(clippy::too_many_arguments)]
fn period_at(
    tail: &HarmonicTurningTail,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    cut_energy: f64,
    thermal_period: f64,
    hbar: f64,
    duration: f64,
) -> Result<ThermalJacobiPeriod, SaddleError> {
    let harmonic = tail.evaluate(path[0].view(), duration, hbar)?;
    let (action, arc_time, turning) = jacobi_arc_to_turning_contour(path, native, harmonic.energy)?;
    let tangent = &(&path[1] - &path[0]) / norm((&path[1] - &path[0]).view());
    let momentum_scale = (2.0 * (native[0].energy - harmonic.energy)).sqrt();
    let momentum_gap = &harmonic.momentum - &(&tangent * momentum_scale);
    Ok(ThermalJacobiPeriod {
        energy: harmonic.energy,
        log_energy: harmonic.log_energy,
        tail_half_duration: duration,
        one_way_arc_time: arc_time,
        period: 2.0 * (duration + arc_time),
        period_residual: 2.0 * (duration + arc_time) - thermal_period,
        abbreviated_action: 2.0 * action + harmonic.abbreviated_action,
        canonical_action: 2.0 * action
            + harmonic.abbreviated_action
            + thermal_period * harmonic.energy,
        outer_contour_energy_error: (native[native.len() - 1].energy - harmonic.energy).abs(),
        matching_energy_error: (native[0].energy - cut_energy).abs(),
        tail_momentum: harmonic.momentum,
        inner_turning_point: harmonic.turning_point,
        outer_turning_point: turning.clone(),
        cut_momentum_residual: norm(momentum_gap.view()),
        outer_turning_displacement: norm((&turning - &path[path.len() - 1]).view()),
    })
}
