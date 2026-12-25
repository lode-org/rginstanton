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
//! the two spectral logarithms. The coordinate derivatives keep `G` and
//! `hbar` fixed and differentiate `C` and `f`. This is the elimination used
//! by the C++ unit. The influence functional of a harmonic bath is Caldeira
//! and Leggett, Ann. Phys. 149, 374 (1983),
//! doi:10.1016/0003-4916(83)90202-6.

use ndarray::{Array1, Array2};

use crate::bath_linalg::{
    checked_dot, checked_gemm, checked_gemv, eigh, finite_matrix, finite_vector, frobenius,
    invalid, outer, shape, symmetrize,
};
use crate::error::SaddleError;
use rgsafemath_core::sum2;

/// Action, mean and response after the bath curvature is included.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GaussianInfluence {
    /// Influence action, including the fluctuation logarithm.
    pub action: f64,
    /// Mean displacement of the reference coordinates.
    pub mean: Array1<f64>,
    /// Covariance of those coordinates, divided by `hbar` is not applied:
    /// this is `Q` itself. The physical covariance is `hbar * Q`.
    pub response: Array2<f64>,
}

fn symmetric_enough(matrix: &Array2<f64>) -> bool {
    let skew = matrix - &matrix.t();
    frobenius(&skew) <= 1e-12 * frobenius(matrix).max(1.0)
}

fn inverse_from_spectrum(
    values: &[f64],
    vectors: &Array2<f64>,
) -> Result<Array2<f64>, SaddleError> {
    if values
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid("nonpositive influence operator"));
    }
    let n = values.len();
    let mut inverse = Array2::zeros((n, n));
    for mode in 0..n {
        let scale = 1.0 / values[mode];
        for row in 0..n {
            for column in 0..n {
                inverse[(row, column)] += vectors[(row, mode)] * scale * vectors[(column, mode)];
            }
        }
    }
    Ok(inverse)
}

fn log_det(values: &[f64]) -> Result<f64, SaddleError> {
    let logs: Vec<f64> = values.iter().map(|value| value.ln()).collect();
    let total = sum2(&logs);
    if total.is_finite() {
        Ok(total)
    } else {
        Err(SaddleError::NonFinite("influence determinant"))
    }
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
    if !symmetric_enough(&reference) || !symmetric_enough(&curvature) {
        return Err(invalid("symmetric influence operators are required"));
    }
    let reference = symmetrize(&reference);
    let curvature = symmetrize(&curvature);
    let (reference_values, reference_vectors) = eigh(&reference)?;
    if reference_values
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid("nonpositive reference"));
    }
    let reference_inverse = inverse_from_spectrum(&reference_values, &reference_vectors)?;
    let shifted = &reference_inverse + &curvature;
    let (shifted_values, shifted_vectors) = eigh(&shifted)?;
    if shifted_values
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid("nonpositive influence"));
    }
    let response = inverse_from_spectrum(&shifted_values, &shifted_vectors)?;
    let mean_vector = checked_gemv(response.view(), source.view())?;
    let quadratic = checked_dot(source.view(), mean_vector.view())?;
    let action =
        -0.5 * quadratic + 0.5 * hbar * (log_det(&reference_values)? + log_det(&shifted_values)?);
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
    outer(result.mean.view(), result.mean.view()) + hbar * &result.response
}

fn contraction(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    let mut total = 0.0;
    for row in 0..left.nrows() {
        for column in 0..left.ncols() {
            total += left[(row, column)] * right[(column, row)];
        }
    }
    total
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
    let gradient = checked_dot(result.mean.view(), source_derivative.view())?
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
    let force_i = &source_i + &checked_gemv(curvature_i.view(), result.mean.view())?;
    let force_j = &source_j + &checked_gemv(curvature_j.view(), result.mean.view())?;
    let response_j = checked_gemv(result.response.view(), force_j.view())?;
    let left = checked_gemm(result.response.view(), curvature_i.view())?;
    let right = checked_gemm(result.response.view(), curvature_j.view())?;
    let trace = contraction(&left, &right);
    let hessian = checked_dot(result.mean.view(), source_ij.view())?
        + 0.5 * contraction(&second, &curvature_ij)
        - checked_dot(force_i.view(), response_j.view())?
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
