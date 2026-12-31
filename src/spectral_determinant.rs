//! Determinants without their zero modes, and the soft mode that replaces one.
//!
//! A fluctuation operator `H` with eigenvalues `lambda_i` at or near zero has
//! no useful determinant until those are taken out and integrated on their
//! own. When the direction of a zero mode is known, [`CyclicChain`] removes it
//! exactly through a constraint. [`shifted_log_det_plus`] is for the case in
//! which only the eigenvalues are known: it factors `H + alpha` at several
//! small shifts and extrapolates
//!
//! ```text
//! f(alpha) = log det(H + alpha) - sum_i log(lambda_i + alpha)
//! ```
//!
//! to `alpha = 0`, where it is the logarithm of the determinant over the
//! remaining eigenvalues. `f` is analytic there, which is what makes a shift
//! preferable to dropping the smallest pivots of a singular factorization. A
//! regulator that is removed again is the method of McKane and Tarlie
//! (J. Phys. A 28, 6931 (1995), doi:10.1088/0305-4470/28/23/032); they
//! perturb the boundary condition, here the operator is shifted because a
//! factorization of `H + alpha` is what a sparse solver offers.
//!
//! [`soft_mode_partition`] is the classical configurational integral of the
//! mode itself when it is periodic, like a lattice translation or a hindered
//! rotation. For an operator known only through its products, the
//! determinant is the stochastic Lanczos quadrature of `rgmin::slq`.
//!
//! [`CyclicChain`]: crate::CyclicChain
//!
//! # Examples
//!
//! ```
//! use rginstanton::{SaddleError, shifted_log_det_plus, soft_mode_partition};
//!
//! // Eigenvalues 0, 2 and 5: the determinant without the zero is 10.
//! let log_det = |alpha: f64| Ok((alpha * (2.0 + alpha) * (5.0 + alpha)).ln());
//! let plus = shifted_log_det_plus(log_det, &[0.0], 1e-4, 1e-2, 8)?;
//! assert!((plus.value - 10.0_f64.ln()).abs() < plus.error);
//!
//! // A flat periodic mode fills its volume, a stiff one is harmonic.
//! assert_eq!(soft_mode_partition(0.0, 2.5, 0.02)?.partition, 2.5);
//! assert!((soft_mode_partition(400.0, 2.5, 0.02)?.ratio - 1.0).abs() < 1e-4);
//! # Ok::<(), SaddleError>(())
//! ```

use std::f64::consts::PI;

use crate::error::SaddleError;

/// `exp(-z) I_0(z)`, the modified Bessel function without its growth, finite
/// for every `z >= 0`.
///
/// Below 20 it is the power series, whose terms are all positive. Above, it
/// is the asymptotic series (NIST DLMF 10.40.1), whose smallest term at 20
/// is `exp(-40)`.
pub fn scaled_bessel_i0(z: f64) -> Result<f64, SaddleError> {
    if z.is_nan() || z < 0.0 {
        return Err(SaddleError::Invalid(
            "the scaled Bessel function needs a nonnegative argument".into(),
        ));
    }
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut order = 1.0;
    if z < 20.0 {
        while term > f64::EPSILON * 1e-2 * sum {
            term *= (0.5 * z / order).powi(2);
            sum += term;
            order += 1.0;
        }
        return Ok(rgsafemath_core::exp_certified(-z) * sum);
    }
    while term > f64::EPSILON * 1e-2 * sum {
        let odd = 2.0 * order - 1.0;
        let next = term * odd * odd / (8.0 * z * order);
        if next >= term {
            break;
        }
        term = next;
        sum += term;
        order += 1.0;
    }
    Ok(sum / (2.0 * PI * z).sqrt())
}

/// Classical configurational integral of one periodic mode.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SoftModePartition {
    /// The integral over one period.
    pub partition: f64,
    /// The integral of the mode's own parabola over the whole line; infinite
    /// for a flat mode.
    pub harmonic: f64,
    /// `partition / harmonic`; zero for a flat mode.
    pub ratio: f64,
    /// Whether the width of the parabola fits the period,
    /// `k T < a^2 lambda / (2 pi)`.
    pub harmonic_regime: bool,
}

/// The integral of `exp(-V / k T)` over one period `a = volume` of
///
/// ```text
/// V(x) = lambda (a / 2 pi)^2 (1 - cos(2 pi x / a)),
/// ```
///
/// a mode of mass-weighted `curvature` `lambda` that returns to itself after
/// `a`. With `kappa = a^2 / (4 pi^2 k T)` it is
/// `a exp(-kappa lambda) I_0(kappa lambda)`: the period itself when the mode
/// is flat, and `sqrt(2 pi k T / lambda)` when it is stiff. This is the
/// classical factor of a hindered rotation (Pitzer and Gwinn, J. Chem. Phys.
/// 10, 428 (1942), doi:10.1063/1.1723744). A mode with `hbar omega` above
/// `k T` is quantum, and harmonic whatever this ratio says.
pub fn soft_mode_partition(
    curvature: f64,
    volume: f64,
    thermal_energy: f64,
) -> Result<SoftModePartition, SaddleError> {
    let positive = |value: f64| value > 0.0 && value.is_finite();
    if !((curvature == 0.0 || positive(curvature)) && positive(volume) && positive(thermal_energy))
    {
        return Err(SaddleError::Invalid(
            "a soft mode needs a nonnegative curvature and a positive volume and temperature"
                .into(),
        ));
    }
    let stiffness = volume * volume * curvature;
    let partition = volume * scaled_bessel_i0(stiffness / (4.0 * PI * PI * thermal_energy))?;
    let harmonic = (2.0 * PI * thermal_energy / curvature).sqrt();
    Ok(SoftModePartition {
        partition,
        harmonic,
        ratio: partition / harmonic,
        harmonic_regime: thermal_energy < stiffness / (2.0 * PI),
    })
}

/// An extrapolated logarithm of a determinant.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LogDetPlus {
    /// The value at zero shift of the quadratic fit.
    pub value: f64,
    /// The larger change of that value when the fit is linear or cubic.
    pub error: f64,
}

/// The logarithm of the determinant of `H` over all eigenvalues but the
/// `excluded` ones.
///
/// `log_det(alpha)` returns `log det(H + alpha)` and must fail when that is
/// not positive definite. It is called at `count` shifts, at least four, in
/// geometric progression from `smallest` to `largest`. The largest should
/// stay well below the lowest eigenvalue that is kept, and the smallest well
/// above the error of the `excluded` eigenvalues, which come from a partial
/// diagonalization.
pub fn shifted_log_det_plus(
    mut log_det: impl FnMut(f64) -> Result<f64, SaddleError>,
    excluded: &[f64],
    smallest: f64,
    largest: f64,
    count: usize,
) -> Result<LogDetPlus, SaddleError> {
    if !(smallest > 0.0 && largest > smallest && largest.is_finite()) || count < 4 {
        return Err(SaddleError::Invalid(
            "a shifted determinant needs at least four increasing positive shifts".into(),
        ));
    }
    let growth = rgsafemath_core::ln_certified(largest / smallest) / (count - 1) as f64;
    let mut shifts = Vec::with_capacity(count);
    let mut values = Vec::with_capacity(count);
    for k in 0..count {
        let alpha = smallest * rgsafemath_core::exp_certified(growth * k as f64);
        let mut value = log_det(alpha)?;
        for lambda in excluded {
            let shifted = lambda + alpha;
            if shifted.is_nan() || shifted <= 0.0 {
                return Err(SaddleError::Invalid(format!(
                    "the excluded eigenvalue {lambda} is not above the shift -{alpha}"
                )));
            }
            value -= rgsafemath_core::ln_certified(shifted);
        }
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("shifted determinant"));
        }
        shifts.push(alpha / largest);
        values.push(value);
    }
    let [_, linear, quadratic, cubic] = intercepts(&shifts, values);
    Ok(LogDetPlus {
        value: quadratic,
        error: (quadratic - linear).abs().max((cubic - quadratic).abs()),
    })
}

/// The values at `x = 0` of the least-squares polynomials of degree 0 to 3
/// through `(x, f)`.
///
/// The polynomials orthogonal over the points themselves come from their
/// three-term recurrence (Forsythe, J. Soc. Ind. Appl. Math. 5, 74 (1957),
/// doi:10.1137/0105007), so no fit solves the ill-conditioned normal
/// equations of the monomials.
fn intercepts(x: &[f64], mut f: Vec<f64>) -> [f64; 4] {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut out = [0.0; 4];
    let mut previous = vec![0.0; x.len()];
    let mut current = vec![1.0; x.len()];
    let (mut previous_at_zero, mut current_at_zero) = (0.0, 1.0);
    let mut previous_norm = f64::INFINITY;
    let mut total = 0.0;
    for value in &mut out {
        let norm = dot(&current, &current);
        let coefficient = dot(&f, &current) / norm;
        for (f, p) in f.iter_mut().zip(&current) {
            *f -= coefficient * p;
        }
        total += coefficient * current_at_zero;
        *value = total;
        let weighted: Vec<f64> = x.iter().zip(&current).map(|(x, p)| x * p).collect();
        let centre = dot(&weighted, &current) / norm;
        let carried = norm / previous_norm;
        for ((p, q), x) in previous.iter_mut().zip(&current).zip(x) {
            *p = (x - centre) * q - carried * *p;
        }
        std::mem::swap(&mut previous, &mut current);
        let next = -centre * current_at_zero - carried * previous_at_zero;
        (previous_at_zero, current_at_zero) = (current_at_zero, next);
        previous_norm = norm;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CyclicChain, GaussianSegment};
    use ndarray::array;

    #[test]
    fn the_scaled_bessel_function_is_the_average_over_a_circle() {
        // exp(-z) I_0(z) is the mean of exp(z (cos t - 1)). The trapezoid of a
        // periodic function misses only I_n(z) and higher for n points.
        let points = 512;
        for z in [0.0, 1e-3, 0.7, 5.0, 19.9, 20.0, 20.1, 60.0, 300.0] {
            let mean = (0..points)
                .map(|k| (-2.0 * z * (PI * k as f64 / points as f64).sin().powi(2)).exp())
                .sum::<f64>()
                / points as f64;
            let found = scaled_bessel_i0(z).unwrap();
            assert!((found - mean).abs() < 4e-15 * mean, "{z}: {found} {mean}");
        }
        assert!(scaled_bessel_i0(-1.0).is_err());
        assert!(scaled_bessel_i0(f64::NAN).is_err());
        assert_eq!(scaled_bessel_i0(f64::INFINITY).unwrap(), 0.0);
    }

    #[test]
    fn the_soft_mode_integral_is_the_quadrature_of_its_boltzmann_factor() {
        let (volume, thermal_energy) = (2.5, 0.02);
        for curvature in [0.0, 0.01, 0.4, 3.0] {
            let found = soft_mode_partition(curvature, volume, thermal_energy).unwrap();
            let height = curvature * (volume / (2.0 * PI)).powi(2);
            let points = 256;
            let step = volume / points as f64;
            let integral = (0..points)
                .map(|k| {
                    let phase = 2.0 * PI * k as f64 / points as f64;
                    (-height * (1.0 - phase.cos()) / thermal_energy).exp()
                })
                .sum::<f64>()
                * step;
            assert!((found.partition - integral).abs() < 1e-14 * integral);
        }
        // The first correction to the harmonic limit is 1 / (8 kappa lambda).
        let stiff = soft_mode_partition(300.0, volume, thermal_energy).unwrap();
        let argument = 300.0 * volume * volume / (4.0 * PI * PI * thermal_energy);
        assert!((stiff.ratio - 1.0 - 0.125 / argument).abs() < argument.powi(-2));
        assert!(stiff.harmonic_regime);
        let flat = soft_mode_partition(0.0, volume, thermal_energy).unwrap();
        assert_eq!((flat.partition, flat.ratio), (volume, 0.0));
        assert!(flat.harmonic.is_infinite() && !flat.harmonic_regime);
        assert!(soft_mode_partition(-1.0, volume, thermal_energy).is_err());
        assert!(soft_mode_partition(1.0, 0.0, thermal_energy).is_err());
        assert!(soft_mode_partition(1.0, volume, 0.0).is_err());
    }

    #[test]
    fn the_shifted_loop_extrapolates_to_the_loop_without_its_centre() {
        // A free loop of N links has the nonzero eigenvalues of the cycle
        // Laplacian, whose product is N^2.
        let count = 24;
        let log_det = |alpha: f64| {
            let one = array![[1.0]];
            let link = GaussianSegment {
                a: &one + alpha,
                l: one.clone(),
                log_det_l: 0.0,
                duration: 1.0,
                minimum_caustic_distance: f64::INFINITY,
                right_a: Some(one),
            };
            let links = vec![link; count];
            let chain = CyclicChain::new(&links, None, None)?;
            Ok(chain.determinant().log_abs_det.unwrap())
        };
        let exact = 2.0 * (count as f64).ln();
        let plus = shifted_log_det_plus(log_det, &[0.0], 1e-4, 1e-2, 8).unwrap();
        assert!((plus.value - exact).abs() < plus.error);
        assert!(plus.error < 2e-3);
        // Shifts further below the first kept eigenvalue leave less to fit.
        let closer = shifted_log_det_plus(log_det, &[0.0], 1e-5, 1e-3, 8).unwrap();
        assert!((closer.value - exact).abs() < 1e-2 * (plus.value - exact).abs());
        assert!(closer.error < 0.05 * plus.error);
    }

    #[test]
    fn each_fit_reproduces_the_polynomials_of_its_degree() {
        let x = [0.01, 0.05, 0.2, 0.45, 0.8, 1.0];
        let cubic = |x: &f64| 3.0 - 2.0 * x + 0.5 * x * x - 0.25 * x * x * x;
        let found = intercepts(&x, x.iter().map(cubic).collect());
        assert!((found[3] - 3.0).abs() < 1e-14);
        let quadratic = |x: &f64| 3.0 - 2.0 * x + 0.5 * x * x;
        let found = intercepts(&x, x.iter().map(quadratic).collect());
        assert!((found[2] - 3.0).abs() < 1e-14 && (found[3] - 3.0).abs() < 1e-14);
        assert!((found[1] - 3.0).abs() > 1e-3);
        let mean = x.iter().map(quadratic).sum::<f64>() / 6.0;
        assert!((found[0] - mean).abs() < 1e-15);
    }

    #[test]
    fn unusable_shifts_are_refused() {
        let flat = |_: f64| Ok(0.0);
        assert!(shifted_log_det_plus(flat, &[], 0.0, 1.0, 8).is_err());
        assert!(shifted_log_det_plus(flat, &[], 1.0, 1.0, 8).is_err());
        assert!(shifted_log_det_plus(flat, &[], 0.1, 1.0, 3).is_err());
        assert!(shifted_log_det_plus(flat, &[-0.5], 0.1, 1.0, 4).is_err());
        assert!(shifted_log_det_plus(|_| Ok(f64::NAN), &[], 0.1, 1.0, 4).is_err());
        let indefinite = |_: f64| Err(SaddleError::Solver("not positive".into()));
        assert!(shifted_log_det_plus(indefinite, &[], 0.1, 1.0, 4).is_err());
    }
}
