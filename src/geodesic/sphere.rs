//! Move the last node of a geodesic onto one energy without changing the
//! length of its link.
//!
//! The step runs against the part `n` of the gradient that is orthogonal to the
//! link and has the length `(V - E) / ||n||`. Because `g . n = ||n||^2`, the
//! linear model of the energy changes by `-(V - E)` over it, which is Newton's
//! step for the contour. A gradient along the link has no tangential part, and
//! the projection then returns the point it has, still short of the contour.

use ndarray::{Array1, ArrayView1};

use super::numeric::{dot, norm};
use crate::error::SaddleError;
use crate::harmonic_reference::PotentialEvaluation;

/// A point on a sphere about `center` and the value of the surface there.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SphereEnergyProjection {
    pub point: Array1<f64>,
    /// Energy and gradient at [`Self::point`].
    pub value: PotentialEvaluation,
    /// Values computed while the point was moving, apart from the one supplied.
    pub evaluations: usize,
    /// Whether `|V - E|` is within the tolerance.
    pub converged: bool,
}

/// Project `point` onto `V = energy` along the sphere of fixed radius about `center`.
///
/// `value` is the surface at `point`. `evaluate` is called at each trial. A
/// [`SaddleError::Invalid`] from it skips that trial; any other error is returned.
/// The search stops, without an error, when the tangential gradient vanishes or
/// no shorter energy defect is found. It takes at most eight steps and twelve
/// halvings of each step.
pub fn project_sphere_energy(
    center: ArrayView1<'_, f64>,
    point: ArrayView1<'_, f64>,
    value: &PotentialEvaluation,
    energy: f64,
    tolerance: f64,
    mut evaluate: impl FnMut(ArrayView1<'_, f64>) -> Result<PotentialEvaluation, SaddleError>,
) -> Result<SphereEnergyProjection, SaddleError> {
    let dimension = point.len();
    let valid = |value: &PotentialEvaluation| {
        value.energy.is_finite()
            && value.gradient.len() == dimension
            && value.gradient.iter().all(|v| v.is_finite())
    };
    if dimension == 0
        || center.len() != dimension
        || point.iter().any(|v| !v.is_finite())
        || center.iter().any(|v| !v.is_finite())
        || !valid(value)
        || !energy.is_finite()
        || !(tolerance > 0.0 && tolerance.is_finite())
    {
        return Err(SaddleError::Invalid(
            "Finite sphere coordinates, native gradient and positive energy tolerance required"
                .into(),
        ));
    }
    let radius = &point.to_owned() - &center.to_owned();
    let length = norm(radius.view());
    if !(length > 0.0 && length.is_finite()) {
        return Err(SaddleError::Invalid(
            "A resolved final geodesic link is required".into(),
        ));
    }
    let mut result = SphereEnergyProjection {
        point: point.to_owned(),
        value: value.clone(),
        evaluations: 0,
        converged: (value.energy - energy).abs() <= tolerance,
    };
    for _ in 0..8 {
        if result.converged {
            break;
        }
        let radius = &result.point - &center.to_owned();
        let tangent = &radius / norm(radius.view());
        let normal = &result.value.gradient
            - &(&tangent * dot(tangent.view(), result.value.gradient.view()));
        let squared = dot(normal.view(), normal.view());
        let gradient_squared = dot(result.value.gradient.view(), result.value.gradient.view());
        let epsilon = f64::EPSILON;
        if !(squared.is_finite() && squared > epsilon * epsilon * gradient_squared) {
            return Ok(result);
        }
        let step = &normal * (-(result.value.energy - energy) / squared);
        if step.iter().any(|v| !v.is_finite()) {
            return Ok(result);
        }
        if !improve(
            &mut result,
            center,
            length,
            energy,
            tolerance,
            &step,
            &mut evaluate,
        )? {
            return Ok(result);
        }
    }
    Ok(result)
}

fn improve(
    result: &mut SphereEnergyProjection,
    center: ArrayView1<'_, f64>,
    length: f64,
    energy: f64,
    tolerance: f64,
    step: &Array1<f64>,
    evaluate: &mut impl FnMut(ArrayView1<'_, f64>) -> Result<PotentialEvaluation, SaddleError>,
) -> Result<bool, SaddleError> {
    let dimension = result.point.len();
    let mut scale = 1.0;
    for _ in 0..12 {
        let radius = &result.point - &center.to_owned();
        let raw = &radius + &(step * scale);
        let raw_norm = norm(raw.view());
        if raw_norm > 0.0 && raw.iter().all(|v| v.is_finite()) {
            let trial = &center.to_owned() + &(&raw * (length / raw_norm));
            if trial.iter().zip(&result.point).any(|(a, b)| a != b) {
                result.evaluations += 1;
                match evaluate(trial.view()) {
                    Ok(measured) => {
                        let valid = measured.energy.is_finite()
                            && measured.gradient.len() == dimension
                            && measured.gradient.iter().all(|v| v.is_finite());
                        if !valid {
                            return Err(SaddleError::Surface(
                                "Sphere projection received invalid native values".into(),
                            ));
                        }
                        if (measured.energy - energy).abs() < (result.value.energy - energy).abs() {
                            result.converged = (measured.energy - energy).abs() <= tolerance;
                            result.point = trial;
                            result.value = measured;
                            return Ok(true);
                        }
                    }
                    Err(SaddleError::Invalid(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        scale *= 0.5;
    }
    Ok(false)
}
