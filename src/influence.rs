//! Gaussian influence of a harmonic bath on a reference response.
//!
//! For a positive reference `G`, a bath curvature `C` and a source `f`,
//!
//! ```text
//! Q = (G^{-1} + C)^{-1},
//! mean = -Q f,
//! action = -f^T Q f / 2 + (hbar / 2) log det(I + C G).
//! ```
//!
//! `det(I + C G) = det(G) det(G^{-1} + C)`, so the logarithm is the sum of
//! the two Cholesky logarithms. The coordinate derivatives keep `G` and
//! `hbar` fixed and differentiate `C` and `f`. The influence functional of a
//! harmonic bath is Caldeira and Leggett, Ann. Phys. 149, 374 (1983),
//! doi:10.1016/0003-4916(83)90202-6.

use ndarray::{Array1, Array2, Axis};

use crate::bath_response::{BathFactor, finite_matrix, finite_vector, invalid, shape};
use crate::error::SaddleError;
use crate::gaussian_segment::require_symmetric;
use rgmin::vecops::{dot, gemm, gemv};

/// Action, mean and response after the bath curvature is included.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GaussianInfluence {
    /// Influence action, including the fluctuation logarithm.
    pub action: f64,
    /// Mean displacement of the reference coordinates.
    pub mean: Array1<f64>,
    /// `Q` itself. The covariance of those coordinates is `hbar * Q`.
    pub response: Array2<f64>,
}

fn symmetric_operator(matrix: &Array2<f64>) -> Result<(), SaddleError> {
    match require_symmetric(matrix.view(), "influence operator") {
        Err(SaddleError::Invalid(_)) => Err(invalid("symmetric influence operators are required")),
        other => other,
    }
}

fn positive_factor(matrix: &Array2<f64>, what: &'static str) -> Result<BathFactor, SaddleError> {
    BathFactor::new(matrix.view(), 0.0).map_err(|error| match error {
        SaddleError::Singular(_) => invalid(what),
        other => other,
    })
}

/// Evaluates the influence on a positive reference response `G`.
pub fn influence(
    reference: Array2<f64>,
    curvature: Array2<f64>,
    source: Array1<f64>,
    hbar: f64,
) -> Result<GaussianInfluence, SaddleError> {
    let n = reference.nrows();
    if n == 0 || reference.ncols() != n || curvature.dim() != (n, n) || source.len() != n {
        return Err(shape("finite matching influence data are required"));
    }
    if !hbar.is_finite() || hbar <= 0.0 {
        return Err(invalid("a positive hbar is required"));
    }
    finite_matrix("influence reference", &reference)?;
    finite_matrix("influence curvature", &curvature)?;
    finite_vector("influence source", &source)?;
    symmetric_operator(&reference)?;
    symmetric_operator(&curvature)?;
    let reference_factor = positive_factor(&reference, "nonpositive reference")?;
    let reference_inverse = reference_factor.inverse()?;
    let shifted = &reference_inverse + &curvature;
    let shifted_factor = positive_factor(&shifted, "nonpositive influence")?;
    let response = shifted_factor.inverse()?;
    let mean_vector = gemv(response.view(), source.view());
    let quadratic = dot(source.view(), mean_vector.view());
    let log_reference = reference_factor.log_det();
    let log_shifted = shifted_factor.log_det();
    let action = -0.5 * quadratic + 0.5 * hbar * (log_reference + log_shifted);
    if !action.is_finite() {
        return Err(SaddleError::NonFinite("influence action"));
    }
    Ok(GaussianInfluence {
        action,
        mean: -mean_vector,
        response,
    })
}

fn moment(result: &GaussianInfluence, hbar: f64) -> Array2<f64> {
    let mean = result.mean.view();
    gemm(mean.insert_axis(Axis(1)), mean.insert_axis(Axis(0))) + hbar * &result.response
}

fn contraction(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    let left_entries: Vec<f64> = left.iter().copied().collect();
    let right_entries: Vec<f64> = right.t().iter().copied().collect();
    rgmin::vecops::dot_slice(&left_entries, &right_entries)
}

/// Derivative of the action in one coordinate of `C` and `f`.
pub fn coordinate_gradient(
    result: &GaussianInfluence,
    curvature_derivative: Array2<f64>,
    source_derivative: Array1<f64>,
    hbar: f64,
) -> Result<f64, SaddleError> {
    prepare_derivative(result, &curvature_derivative, &source_derivative, hbar)?;
    let second = moment(result, hbar);
    let gradient = dot(result.mean.view(), source_derivative.view())
        + 0.5 * contraction(&second, &curvature_derivative);
    if gradient.is_finite() {
        Ok(gradient)
    } else {
        Err(SaddleError::NonFinite("influence gradient"))
    }
}

/// Mixed second derivative in two coordinates of `C` and `f`.
#[allow(clippy::too_many_arguments)]
pub fn coordinate_hessian(
    result: &GaussianInfluence,
    curvature_i: Array2<f64>,
    source_i: Array1<f64>,
    curvature_j: Array2<f64>,
    source_j: Array1<f64>,
    curvature_ij: Array2<f64>,
    source_ij: Array1<f64>,
    hbar: f64,
) -> Result<f64, SaddleError> {
    prepare_derivative(result, &curvature_i, &source_i, hbar)?;
    prepare_derivative(result, &curvature_j, &source_j, hbar)?;
    prepare_derivative(result, &curvature_ij, &source_ij, hbar)?;
    let second = moment(result, hbar);
    let force_i = &source_i + &gemv(curvature_i.view(), result.mean.view());
    let force_j = &source_j + &gemv(curvature_j.view(), result.mean.view());
    let response_j = gemv(result.response.view(), force_j.view());
    let left = gemm(result.response.view(), curvature_i.view());
    let right = gemm(result.response.view(), curvature_j.view());
    let trace = contraction(&left, &right);
    let hessian = dot(result.mean.view(), source_ij.view())
        + 0.5 * contraction(&second, &curvature_ij)
        - dot(force_i.view(), response_j.view())
        - 0.5 * hbar * trace;
    if hessian.is_finite() {
        Ok(hessian)
    } else {
        Err(SaddleError::NonFinite("influence Hessian"))
    }
}

fn prepare_derivative(
    result: &GaussianInfluence,
    curvature: &Array2<f64>,
    source: &Array1<f64>,
    hbar: f64,
) -> Result<(), SaddleError> {
    let n = result.response.nrows();
    if curvature.dim() != (n, n) || source.len() != n || result.mean.len() != n {
        return Err(shape("an influence derivative must match the response"));
    }
    if !hbar.is_finite() || hbar <= 0.0 {
        return Err(invalid("a positive hbar is required"));
    }
    finite_matrix("influence curvature derivative", curvature)?;
    finite_vector("influence source derivative", source)?;
    Ok(())
}
