//! Exact Gaussian bridge of a quadratic potential over one time segment.
//!
//! For a mass-weighted Hessian `H` held constant over an imaginary-time
//! segment of duration `h`, the classical action between fixed ends `x` and
//! `y` is the quadratic form
//!
//! ```text
//! S(x, y) = x^T A x / 2 + y^T A y / 2 - x^T L y
//! ```
//!
//! with, for a mode of curvature `lambda` and `omega = sqrt(|lambda|)`,
//!
//! - `lambda > 0`: `A = omega coth(omega h)`, `L = omega / sinh(omega h)`,
//! - `lambda < 0`: `A = omega cot(omega h)`, `L = omega / sin(omega h)`,
//! - `lambda = 0`: `A = L = 1 / h`.
//!
//! A negative mode is accepted only before its first Dirichlet caustic,
//! `omega h < pi`. `log det L` is carried separately because it normalises
//! the fixed-end kernel.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{SaddleError, exact_segment};
//!
//! let segment = exact_segment(array![[4.0]].view(), 0.5)?;
//! let x: f64 = 2.0 * 0.5;
//! assert!((segment.a[(0, 0)] - 2.0 / x.tanh()).abs() < 1e-14);
//! assert!((segment.l[(0, 0)] - 2.0 / x.sinh()).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView2};
use rgsafemath_core::{
    blue_norm2, cos_certified, exp_certified, expm1_certified, ln_certified, sin_certified,
};

use crate::error::SaddleError;
use crate::exact_eigh;

/// Endpoint blocks of a quadratic link action.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianSegment {
    /// Endpoint block at the left end.
    pub a: Array2<f64>,
    /// Coupling block between the two ends.
    pub l: Array2<f64>,
    /// Logarithm of the determinant of [`Self::l`].
    pub log_det_l: f64,
    /// Duration of the segment.
    pub duration: f64,
    /// Smallest `pi - omega h` over the negative modes; infinity when there
    /// is none.
    pub minimum_caustic_distance: f64,
    /// Endpoint block at the right end when it differs from [`Self::a`].
    pub right_a: Option<Array2<f64>>,
}

impl GaussianSegment {
    /// The endpoint block at the right end.
    pub fn right_endpoint(&self) -> &Array2<f64> {
        self.right_a.as_ref().unwrap_or(&self.a)
    }
}

/// Whether `value` is above `bound`; a NaN is.
pub(crate) fn exceeds(value: f64, bound: f64) -> bool {
    value.is_nan() || value > bound
}

pub(crate) fn frobenius(matrix: ArrayView2<'_, f64>) -> f64 {
    match matrix.as_slice_memory_order() {
        Some(entries) => blue_norm2(entries),
        None => blue_norm2(&matrix.iter().copied().collect::<Vec<_>>()),
    }
}

pub(crate) fn symmetrized(matrix: ArrayView2<'_, f64>) -> Array2<f64> {
    (&matrix + &matrix.t()) * 0.5
}

/// Whether `matrix` is square, finite and symmetric to `1e-12` of its norm.
pub(crate) fn require_symmetric(
    matrix: ArrayView2<'_, f64>,
    what: &'static str,
) -> Result<(), SaddleError> {
    require_symmetric_to(matrix, 1e-12, what)
}

/// The symmetric part of the Hessian of a model. A model adds its Hessian up
/// from terms that can be far larger than the sum, and their rounding errors
/// are not symmetric. A skew part above `1e-6` of the norm is refused.
pub(crate) fn symmetric_part(
    matrix: ArrayView2<'_, f64>,
    what: &'static str,
) -> Result<Array2<f64>, SaddleError> {
    require_symmetric_to(matrix, 1e-6, what)?;
    Ok(symmetrized(matrix))
}

fn require_symmetric_to(
    matrix: ArrayView2<'_, f64>,
    tolerance: f64,
    what: &'static str,
) -> Result<(), SaddleError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SaddleError::Shape(format!(
            "{what} is {} by {}",
            matrix.nrows(),
            matrix.ncols()
        )));
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite(what));
    }
    let skew = frobenius((&matrix - &matrix.t()).view());
    if skew > tolerance * frobenius(matrix).max(1.0) {
        return Err(SaddleError::Invalid(format!("{what} is not symmetric")));
    }
    Ok(())
}

/// Normal modes of a positive harmonic well.
#[derive(Debug, Clone)]
pub(crate) struct NormalModes {
    /// One orthonormal mode in each column, by increasing frequency.
    pub(crate) vectors: Array2<f64>,
    pub(crate) frequencies: Array1<f64>,
}

impl NormalModes {
    /// The modes of `curvature`, which must be finite, symmetric and
    /// positive definite. `what` names it in an error.
    pub(crate) fn new(
        curvature: ArrayView2<'_, f64>,
        what: &'static str,
    ) -> Result<Self, SaddleError> {
        require_symmetric(curvature, what)?;
        let (values, vectors) = exact_eigh(curvature)?;
        if values.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(SaddleError::Invalid(format!(
                "{what} is not positive definite"
            )));
        }
        Ok(Self {
            vectors,
            frequencies: values.mapv(f64::sqrt),
        })
    }
}

/// `vectors diag(values) vectors^T`.
pub(crate) fn from_modes(vectors: &Array2<f64>, values: &Array1<f64>) -> Array2<f64> {
    let scaled = vectors * &values.view().insert_axis(ndarray::Axis(0));
    scaled.dot(&vectors.t())
}

/// The exact bridge of the constant mass-weighted Hessian `hessian` over
/// `duration`.
pub fn exact_segment(
    hessian: ArrayView2<'_, f64>,
    duration: f64,
) -> Result<GaussianSegment, SaddleError> {
    require_symmetric(hessian, "segment Hessian")?;
    if !(duration > 0.0 && duration.is_finite()) {
        return Err(SaddleError::Invalid(
            "segment duration must be positive and finite".into(),
        ));
    }
    let n = hessian.nrows();
    let symmetric = (&hessian + &hessian.t()) * 0.5;
    let (values, vectors) = exact_eigh(symmetric.view())?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("segment Hessian spectrum"));
    }
    let pi = std::f64::consts::PI;
    let mut a = Array1::<f64>::zeros(n);
    let mut l = Array1::<f64>::zeros(n);
    let mut log_det_l = 0.0;
    let mut minimum_caustic_distance = f64::INFINITY;
    for i in 0..n {
        let lambda = values[i];
        let frequency = lambda.abs().sqrt();
        let x = duration * frequency;
        if !x.is_finite() {
            return Err(SaddleError::NonFinite("segment frequency-duration product"));
        }
        if lambda < 0.0 {
            let distance = pi - x;
            minimum_caustic_distance = minimum_caustic_distance.min(distance);
            if distance.is_nan() || distance <= 32.0 * f64::EPSILON * pi {
                return Err(SaddleError::Invalid(
                    "segment reaches or cannot resolve its first Dirichlet caustic".into(),
                ));
            }
        }
        let log_l = if x < 1e-3 {
            let z = (x * x).copysign(lambda);
            a[i] = (1.0 + z / 3.0 - z * z / 45.0 + 2.0 * z * z * z / 945.0) / duration;
            -ln_certified(duration) - z / 6.0 + z * z / 180.0 - z * z * z / 2835.0
        } else if lambda > 0.0 {
            let denominator = -expm1_certified(-2.0 * x);
            a[i] = frequency * (1.0 + exp_certified(-2.0 * x)) / denominator;
            ln_certified(2.0 * frequency) - x - ln_certified(denominator)
        } else {
            let sin_x = sin_certified(x);
            a[i] = frequency * cos_certified(x) / sin_x;
            ln_certified(frequency) - ln_certified(sin_x)
        };
        l[i] = exp_certified(log_l);
        if !(a[i].is_finite() && log_l.is_finite() && l[i].is_finite()) {
            return Err(SaddleError::NonFinite("exact segment coefficient"));
        }
        log_det_l += log_l;
    }
    let a = from_modes(&vectors, &a);
    let l = from_modes(&vectors, &l);
    if a.iter().chain(l.iter()).any(|v| !v.is_finite()) || !log_det_l.is_finite() {
        return Err(SaddleError::NonFinite("exact segment matrix"));
    }
    Ok(GaussianSegment {
        a,
        l,
        log_det_l,
        duration,
        minimum_caustic_distance,
        right_a: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn scalar(lambda: f64, h: f64) -> (f64, f64, f64) {
        let segment = exact_segment(array![[lambda]].view(), h).unwrap();
        (segment.a[(0, 0)], segment.l[(0, 0)], segment.log_det_l)
    }

    #[test]
    fn a_positive_mode_is_the_hyperbolic_bridge() {
        let (omega, h) = (1.7_f64, 0.9_f64);
        let (a, l, log_l) = scalar(omega * omega, h);
        let x = omega * h;
        assert!(close(a, omega / x.tanh(), 1e-14));
        assert!(close(l, omega / x.sinh(), 1e-14));
        assert!(close(log_l, (omega / x.sinh()).ln(), 1e-13));
        let segment = exact_segment(array![[omega * omega]].view(), h).unwrap();
        assert_eq!(segment.minimum_caustic_distance, f64::INFINITY);
        assert_eq!(segment.right_endpoint(), &segment.a);
    }

    #[test]
    fn a_negative_mode_is_the_trigonometric_bridge_before_its_caustic() {
        let (omega, h) = (1.3_f64, 1.1_f64);
        let segment = exact_segment(array![[-omega * omega]].view(), h).unwrap();
        let x = omega * h;
        assert!(close(segment.a[(0, 0)], omega / x.tan(), 1e-13));
        assert!(close(segment.l[(0, 0)], omega / x.sin(), 1e-13));
        assert!(close(
            segment.minimum_caustic_distance,
            std::f64::consts::PI - x,
            1e-14
        ));
        let at = std::f64::consts::PI / omega;
        assert!(exact_segment(array![[-omega * omega]].view(), at).is_err());
        assert!(exact_segment(array![[-omega * omega]].view(), 1.5 * at).is_err());
    }

    #[test]
    fn the_small_argument_series_joins_both_branches_and_the_free_particle() {
        let h = 0.5;
        let (a, l, log_l) = scalar(0.0, h);
        assert_eq!(a, 1.0 / h);
        assert!(close(l, 1.0 / h, 1e-14));
        assert!(close(log_l, -(h.ln()), 1e-14));
        for sign in [1.0_f64, -1.0] {
            for x in [0.999e-3_f64, 1.001e-3] {
                let omega = x / h;
                let (a, l, _) = scalar(sign * omega * omega, h);
                let (a_exact, l_exact) = if sign > 0.0 {
                    (omega / x.tanh(), omega / x.sinh())
                } else {
                    (omega / x.tan(), omega / x.sin())
                };
                assert!(close(a, a_exact, 1e-12), "a {a} {a_exact}");
                assert!(close(l, l_exact, 1e-12), "l {l} {l_exact}");
            }
        }
    }

    #[test]
    fn two_segments_compose_into_the_segment_of_their_total_duration() {
        // Eliminating the shared midpoint of two bridges of the same Hessian
        // must give the bridge over the summed duration.
        for lambda in [2.3_f64, 0.0, -0.8] {
            let (h1, h2) = (0.4, 0.7);
            let (a1, l1, log1) = scalar(lambda, h1);
            let (a2, l2, log2) = scalar(lambda, h2);
            let (a, l, log) = scalar(lambda, h1 + h2);
            let pivot = a1 + a2;
            assert!(close(a1 - l1 * l1 / pivot, a, 1e-12), "left block {lambda}");
            assert!(
                close(a2 - l2 * l2 / pivot, a, 1e-12),
                "right block {lambda}"
            );
            assert!(close(l1 * l2 / pivot, l, 1e-12), "coupling {lambda}");
            assert!(
                close(log1 + log2 - pivot.ln(), log, 1e-12),
                "normalisation {lambda}"
            );
        }
    }

    #[test]
    fn a_rotated_hessian_gives_rotated_blocks() {
        let (c, s) = (0.6_f64, 0.8_f64);
        let (k1, k2) = (3.0_f64, -0.5_f64);
        let hessian = array![
            [c * c * k1 + s * s * k2, c * s * (k1 - k2)],
            [c * s * (k1 - k2), s * s * k1 + c * c * k2]
        ];
        let h = 0.6;
        let segment = exact_segment(hessian.view(), h).unwrap();
        let (a1, l1, log1) = scalar(k1, h);
        let (a2, l2, log2) = scalar(k2, h);
        let rotated = |p: f64, q: f64| {
            array![
                [c * c * p + s * s * q, c * s * (p - q)],
                [c * s * (p - q), s * s * p + c * c * q]
            ]
        };
        assert!(
            (&segment.a - &rotated(a1, a2))
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        assert!(
            (&segment.l - &rotated(l1, l2))
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        assert!(close(segment.log_det_l, log1 + log2, 1e-12));
        assert!((segment.a[(0, 1)] - segment.a[(1, 0)]).abs() < 1e-14);
    }

    #[test]
    fn bad_hessians_and_durations_are_refused() {
        assert!(exact_segment(array![[1.0, 0.5], [0.0, 1.0]].view(), 1.0).is_err());
        assert!(exact_segment(array![[f64::INFINITY]].view(), 1.0).is_err());
        assert!(exact_segment(array![[1.0]].view(), 0.0).is_err());
        assert!(exact_segment(array![[1.0]].view(), f64::NAN).is_err());
        assert!(exact_segment(array![[1.0, 2.0]].view(), 1.0).is_err());
    }
}
