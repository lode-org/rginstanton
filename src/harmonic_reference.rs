//! One time link measured against a harmonic reference.
//!
//! A link of duration `h` joins two points `x` and `y` in mass-weighted
//! coordinates relative to the centre of a reference curvature `K`. It takes
//! the motion in `K` out of its error, as the discretized path integrals of
//! Friesner and Levy do (J. Chem. Phys. 80, 4488 (1984),
//! doi:10.1063/1.447232), so that stiff vibrations do not dictate `h`. Two
//! constructions are offered:
//!
//! - [`ReferenceDiscretization::SymmetricResidual`] takes the exact bridge of
//!   a positive semidefinite `K` ([`exact_segment`]) and adds the trapezoid
//!   of what the potential has beyond the reference, `V(q) - q^T K q / 2`.
//!   When the potential is the reference the link action is exact for any
//!   `h`.
//! - [`ReferenceDiscretization::FrequencyFittedKinetic`] keeps the trapezoid
//!   of the whole potential and replaces the kinetic coupling `1 / h` by
//!   `(x / sinh x)^2 / h`, `x = h sqrt(lambda) / 2`, per mode of `K` (with
//!   `sin` for an unstable mode, which must satisfy `h sqrt(-lambda) < pi`).
//!
//! Gradients are derivatives of the potential, not forces.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{HarmonicReference, PotentialEvaluation, SaddleError};
//!
//! // A quadratic potential that is its own reference: the link is exact.
//! let reference = HarmonicReference::new(array![[4.0]].view(), 0.5)?;
//! let at = |q: f64| PotentialEvaluation {
//!     energy: 2.0 * q * q,
//!     gradient: array![4.0 * q],
//! };
//! let link = reference.evaluate(array![0.3].view(), array![-0.1].view(), &at(0.3), &at(-0.1), 0.0)?;
//! let x: f64 = 2.0 * 0.5;
//! let exact = 2.0 / x.tanh() * (0.09 + 0.01) / 2.0 + 2.0 / x.sinh() * 0.03;
//! assert!((link.action - exact).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{
    exp_certified, expm1_certified, ln_certified, sin_certified, sinh_certified,
};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{
    GaussianSegment, exact_segment, from_modes, require_symmetric, symmetrized,
};

/// A potential value and its gradient at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct PotentialEvaluation {
    pub energy: f64,
    /// Derivative of the energy, in the coordinates of the point.
    pub gradient: Array1<f64>,
}

/// How a link splits the action between the reference and the potential.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReferenceDiscretization {
    /// Exact bridge of a positive semidefinite reference plus the trapezoid
    /// of the residual potential.
    #[default]
    SymmetricResidual,
    /// Trapezoid of the whole potential with a kinetic coupling fitted to
    /// the reference frequencies.
    FrequencyFittedKinetic,
}

/// Action of one link and its derivatives with respect to the two ends.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HarmonicLinkEvaluation {
    pub action: f64,
    pub left_gradient: Array1<f64>,
    pub right_gradient: Array1<f64>,
}

/// Kinetic coupling fitted to one curvature: a link with `A = L` and no
/// potential term. Adding `h V / 2` at each end keeps every constant
/// stationary point, and the harmonic trace is exact when the Hessian equals
/// `curvature`. An unstable mode must satisfy `h sqrt(-lambda) < pi`.
///
/// This is the difference formula of Gautschi for a known frequency (Numer.
/// Math. 3, 381 (1961), doi:10.1007/BF01386037) in imaginary time. For a mode
/// `lambda` the coupling is `h lambda / (4 sinh^2 x)`, `x = h sqrt(lambda) / 2`,
/// and with it the equation of motion of a node,
/// `L (2 q_j - q_(j-1) - q_(j+1)) + h lambda q_j = 0`, holds on the exact paths
/// `exp(+-sqrt(lambda) t)` of the harmonic potential.
pub fn frequency_fitted_kinetic(
    curvature: ArrayView2<'_, f64>,
    duration: f64,
) -> Result<GaussianSegment, SaddleError> {
    require_symmetric(curvature, "fitting curvature")?;
    if !(duration > 0.0 && duration.is_finite()) {
        return Err(SaddleError::Invalid(
            "fitted link duration must be positive and finite".into(),
        ));
    }
    let n = curvature.nrows();
    let symmetric = (&curvature + &curvature.t()) * 0.5;
    let (values, vectors) = exact_eigh(symmetric.view())?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("fitting curvature spectrum"));
    }
    let half_pi = std::f64::consts::FRAC_PI_2;
    let mut coupling = Array1::<f64>::zeros(n);
    let mut logarithm = 0.0;
    let mut caustic = f64::INFINITY;
    for i in 0..n {
        let lambda = values[i];
        let x = 0.5 * duration * lambda.abs().sqrt();
        if !x.is_finite() {
            return Err(SaddleError::NonFinite("fitted phase"));
        }
        let mut ratio = 1.0;
        if lambda < 0.0 {
            if x >= half_pi {
                return Err(SaddleError::Invalid(
                    "fitted unstable link reaches its reference caustic".into(),
                ));
            }
            if x > 0.0 {
                ratio = x / sin_certified(x);
            }
            caustic = caustic.min(std::f64::consts::PI - 2.0 * x);
        } else if x > 0.0 {
            ratio = if x < 20.0 {
                x / sinh_certified(x)
            } else {
                2.0 * x * exp_certified(-x) / -expm1_certified(-2.0 * x)
            };
        }
        coupling[i] = ratio * ratio / duration;
        if !(coupling[i] > 0.0 && coupling[i].is_finite()) {
            return Err(SaddleError::NonFinite("fitted kinetic coupling"));
        }
        logarithm += ln_certified(coupling[i]);
    }
    let l = from_modes(&vectors, &coupling);
    let l = (&l + &l.t()) * 0.5;
    if l.iter().any(|v| !v.is_finite()) || !logarithm.is_finite() {
        return Err(SaddleError::NonFinite("fitted kinetic link"));
    }
    Ok(GaussianSegment {
        a: l.clone(),
        l,
        log_det_l: logarithm,
        duration,
        minimum_caustic_distance: caustic,
        right_a: None,
    })
}

/// A fixed link construction over one duration.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicReference {
    curvature: Array2<f64>,
    kernel: GaussianSegment,
    fitted: bool,
}

impl HarmonicReference {
    /// The symmetric-residual link of a positive semidefinite `curvature`.
    pub fn new(curvature: ArrayView2<'_, f64>, duration: f64) -> Result<Self, SaddleError> {
        Self::with_discretization(
            curvature,
            duration,
            ReferenceDiscretization::SymmetricResidual,
        )
    }

    /// A link of the named construction. The symmetric residual refuses a
    /// curvature with an eigenvalue below `-128 eps n |K|` and clips smaller
    /// negative ones to zero.
    pub fn with_discretization(
        curvature: ArrayView2<'_, f64>,
        duration: f64,
        discretization: ReferenceDiscretization,
    ) -> Result<Self, SaddleError> {
        require_symmetric(curvature, "reference curvature")?;
        if discretization == ReferenceDiscretization::FrequencyFittedKinetic {
            return Ok(Self {
                curvature: curvature.to_owned(),
                kernel: frequency_fitted_kinetic(curvature, duration)?,
                fitted: true,
            });
        }
        let n = curvature.nrows();
        let norm = curvature.iter().map(|v| v * v).sum::<f64>().sqrt();
        let tolerance = 128.0 * f64::EPSILON * n as f64 * norm;
        let (values, vectors) = exact_eigh(curvature)?;
        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        if lowest.is_nan() || lowest < -tolerance {
            return Err(SaddleError::Invalid(
                "harmonic reference must be positive semidefinite".into(),
            ));
        }
        let curvature = if lowest < 0.0 {
            from_modes(&vectors, &values.mapv(|v| v.max(0.0)))
        } else {
            curvature.to_owned()
        };
        let kernel = exact_segment(curvature.view(), duration)?;
        Ok(Self {
            curvature,
            kernel,
            fitted: false,
        })
    }

    /// The reference blocks of the link.
    pub fn kernel(&self) -> &GaussianSegment {
        &self.kernel
    }

    /// The construction of the link.
    pub(crate) fn discretization(&self) -> ReferenceDiscretization {
        if self.fitted {
            ReferenceDiscretization::FrequencyFittedKinetic
        } else {
            ReferenceDiscretization::SymmetricResidual
        }
    }

    /// The reference curvature, after any clipping.
    pub fn curvature(&self) -> &Array2<f64> {
        &self.curvature
    }

    /// Action of the link between `left` and `right` and its derivatives
    /// with respect to both. `energy_shift` is subtracted from both
    /// potential values.
    pub fn evaluate(
        &self,
        left: ArrayView1<'_, f64>,
        right: ArrayView1<'_, f64>,
        left_potential: &PotentialEvaluation,
        right_potential: &PotentialEvaluation,
        energy_shift: f64,
    ) -> Result<HarmonicLinkEvaluation, SaddleError> {
        let n = self.curvature.nrows();
        if left.len() != n
            || right.len() != n
            || left_potential.gradient.len() != n
            || right_potential.gradient.len() != n
        {
            return Err(SaddleError::Shape(format!(
                "harmonic link values do not have {n} coordinates"
            )));
        }
        if left
            .iter()
            .chain(right.iter())
            .chain(left_potential.gradient.iter())
            .chain(right_potential.gradient.iter())
            .chain([left_potential.energy, right_potential.energy, energy_shift].iter())
            .any(|v| !v.is_finite())
        {
            return Err(SaddleError::NonFinite("harmonic link values"));
        }
        let h = self.kernel.duration;
        let difference = &left - &right;
        let (action, left_gradient, right_gradient) = if self.fitted {
            let pull = self.kernel.l.dot(&difference);
            (
                0.5 * difference.dot(&pull)
                    + 0.5
                        * h
                        * ((left_potential.energy - energy_shift)
                            + (right_potential.energy - energy_shift)),
                &pull + &(&left_potential.gradient * (0.5 * h)),
                &(&right_potential.gradient * (0.5 * h)) - &pull,
            )
        } else {
            let sum = &left + &right;
            let slow = (&self.kernel.a - &self.kernel.l).dot(&sum);
            let fast = (&self.kernel.a + &self.kernel.l).dot(&difference);
            let k_left = self.curvature.dot(&left);
            let k_right = self.curvature.dot(&right);
            (
                0.25 * sum.dot(&slow)
                    + 0.25 * difference.dot(&fast)
                    + 0.5
                        * h
                        * ((left_potential.energy - energy_shift) - 0.5 * left.dot(&k_left)
                            + (right_potential.energy - energy_shift)
                            - 0.5 * right.dot(&k_right)),
                (&slow + &fast) * 0.5 + (&left_potential.gradient - &k_left) * (0.5 * h),
                (&slow - &fast) * 0.5 + (&right_potential.gradient - &k_right) * (0.5 * h),
            )
        };
        if !action.is_finite()
            || left_gradient
                .iter()
                .chain(right_gradient.iter())
                .any(|v| !v.is_finite())
        {
            return Err(SaddleError::NonFinite("harmonic link action"));
        }
        Ok(HarmonicLinkEvaluation {
            action,
            left_gradient,
            right_gradient,
        })
    }

    /// The link's own quadratic for fluctuations, from the symmetric parts of
    /// the Hessians of the potential at its two ends.
    pub fn quadratic(
        &self,
        left_hessian: ArrayView2<'_, f64>,
        right_hessian: ArrayView2<'_, f64>,
    ) -> Result<GaussianSegment, SaddleError> {
        let n = self.curvature.nrows();
        require_symmetric(left_hessian, "left link Hessian")?;
        require_symmetric(right_hessian, "right link Hessian")?;
        if left_hessian.nrows() != n || right_hessian.nrows() != n {
            return Err(SaddleError::Shape(format!(
                "link Hessians do not have {n} coordinates"
            )));
        }
        let half = 0.5 * self.kernel.duration;
        // The elimination of a chain takes a skew part for an error of its own.
        let end = |hessian: ArrayView2<'_, f64>| {
            let own = if self.fitted {
                symmetrized(hessian)
            } else {
                symmetrized((&hessian - &self.curvature).view())
            };
            &self.kernel.a + &(own * half)
        };
        let (a, right_a) = (end(left_hessian), end(right_hessian));
        if a.iter().chain(&right_a).any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("harmonic link Hessian"));
        }
        Ok(GaussianSegment {
            a,
            right_a: Some(right_a),
            ..self.kernel.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SegmentChain;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn curvature() -> Array2<f64> {
        array![[2.0, 0.3], [0.3, 5.0]]
    }

    /// The reference quadratic plus a quartic, relative to the centre.
    fn quartic(q: ArrayView1<'_, f64>, strength: f64) -> PotentialEvaluation {
        let k = curvature();
        let kq = k.dot(&q);
        PotentialEvaluation {
            energy: 0.5 * q.dot(&kq) + strength * q.iter().map(|v| v.powi(4)).sum::<f64>(),
            gradient: &kq + &q.mapv(|v| 4.0 * strength * v.powi(3)),
        }
    }

    #[test]
    fn the_reference_potential_gives_the_exact_bridge_action() {
        let k = curvature();
        let h = 0.8;
        let reference = HarmonicReference::new(k.view(), h).unwrap();
        let (x, y) = (array![0.3, -0.2], array![-0.1, 0.4]);
        let link = reference
            .evaluate(
                x.view(),
                y.view(),
                &quartic(x.view(), 0.0),
                &quartic(y.view(), 0.0),
                0.0,
            )
            .unwrap();
        let segment = exact_segment(k.view(), h).unwrap();
        let exact = 0.5 * x.dot(&segment.a.dot(&x)) + 0.5 * y.dot(&segment.a.dot(&y))
            - x.dot(&segment.l.dot(&y));
        assert!(close(link.action, exact, 1e-13));
        let left = segment.a.dot(&x) - segment.l.dot(&y);
        assert!(
            (&link.left_gradient - &left)
                .iter()
                .all(|v| v.abs() < 1e-13)
        );
    }

    #[test]
    fn both_constructions_differentiate_their_own_action() {
        let k = curvature();
        let h = 0.6;
        let (x, y) = (array![0.3, -0.2], array![-0.1, 0.4]);
        for discretization in [
            ReferenceDiscretization::SymmetricResidual,
            ReferenceDiscretization::FrequencyFittedKinetic,
        ] {
            let reference =
                HarmonicReference::with_discretization(k.view(), h, discretization).unwrap();
            let action = |x: &Array1<f64>, y: &Array1<f64>| {
                reference
                    .evaluate(
                        x.view(),
                        y.view(),
                        &quartic(x.view(), 0.7),
                        &quartic(y.view(), 0.7),
                        0.0,
                    )
                    .unwrap()
                    .action
            };
            let link = reference
                .evaluate(
                    x.view(),
                    y.view(),
                    &quartic(x.view(), 0.7),
                    &quartic(y.view(), 0.7),
                    0.0,
                )
                .unwrap();
            let step = 1e-6;
            for c in 0..2 {
                let (mut up, mut down) = (x.clone(), x.clone());
                up[c] += step;
                down[c] -= step;
                let slope = (action(&up, &y) - action(&down, &y)) / (2.0 * step);
                assert!(
                    close(link.left_gradient[c], slope, 1e-7),
                    "{discretization:?} left {c}"
                );
                let (mut up, mut down) = (y.clone(), y.clone());
                up[c] += step;
                down[c] -= step;
                let slope = (action(&x, &up) - action(&x, &down)) / (2.0 * step);
                assert!(
                    close(link.right_gradient[c], slope, 1e-7),
                    "{discretization:?} right {c}"
                );
            }
            let shifted = reference
                .evaluate(
                    x.view(),
                    y.view(),
                    &quartic(x.view(), 0.7),
                    &quartic(y.view(), 0.7),
                    0.25,
                )
                .unwrap();
            assert!(close(link.action - shifted.action, h * 0.25, 1e-12));
        }
    }

    #[test]
    fn the_fitted_coupling_is_the_squared_sinc_ratio() {
        let h = 0.9;
        let stable = frequency_fitted_kinetic(array![[4.0]].view(), h).unwrap();
        let x: f64 = 0.5 * h * 2.0;
        assert!(close(stable.l[(0, 0)], (x / x.sinh()).powi(2) / h, 1e-14));
        assert_eq!(stable.a, stable.l);
        let free = frequency_fitted_kinetic(array![[0.0]].view(), h).unwrap();
        assert!(close(free.l[(0, 0)], 1.0 / h, 1e-15));
        let unstable = frequency_fitted_kinetic(array![[-4.0]].view(), h).unwrap();
        assert!(close(unstable.l[(0, 0)], (x / x.sin()).powi(2) / h, 1e-14));
        assert!(close(
            unstable.minimum_caustic_distance,
            std::f64::consts::PI - 2.0 * x,
            1e-14
        ));
        assert!(frequency_fitted_kinetic(array![[-4.0]].view(), 1.6).is_err());
        let large = frequency_fitted_kinetic(array![[1.0e4]].view(), 1.0).unwrap();
        let x: f64 = 50.0;
        assert!(close(large.l[(0, 0)], (x / x.sinh()).powi(2), 1e-12));
    }

    #[test]
    fn a_constant_path_at_a_stationary_point_has_no_fitted_gradient() {
        let k = curvature();
        let reference = HarmonicReference::with_discretization(
            k.view(),
            0.5,
            ReferenceDiscretization::FrequencyFittedKinetic,
        )
        .unwrap();
        let q = array![0.0, 0.0];
        let link = reference
            .evaluate(
                q.view(),
                q.view(),
                &quartic(q.view(), 0.7),
                &quartic(q.view(), 0.7),
                0.0,
            )
            .unwrap();
        assert_eq!(link.action, 0.0);
        assert!(
            link.left_gradient
                .iter()
                .chain(link.right_gradient.iter())
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn the_fluctuation_quadratic_adds_the_residual_hessians() {
        let k = curvature();
        let h = 0.4;
        let reference = HarmonicReference::new(k.view(), h).unwrap();
        let same = reference.quadratic(k.view(), k.view()).unwrap();
        assert!(
            (&same.a - &reference.kernel().a)
                .iter()
                .all(|v| v.abs() < 1e-15)
        );
        assert!(
            (same.right_endpoint() - &reference.kernel().a)
                .iter()
                .all(|v| v.abs() < 1e-15)
        );
        let stiffer = array![[3.0, 0.3], [0.3, 5.0]];
        let link = reference.quadratic(stiffer.view(), k.view()).unwrap();
        assert!(close(
            link.a[(0, 0)] - reference.kernel().a[(0, 0)],
            0.5 * h,
            1e-12
        ));
        assert_eq!(link.l, reference.kernel().l);
        let fitted = HarmonicReference::with_discretization(
            k.view(),
            h,
            ReferenceDiscretization::FrequencyFittedKinetic,
        )
        .unwrap();
        let link = fitted.quadratic(stiffer.view(), k.view()).unwrap();
        assert!(close(
            link.a[(0, 0)] - fitted.kernel().a[(0, 0)],
            0.5 * h * 3.0,
            1e-12
        ));
        assert!(reference.quadratic(array![[1.0]].view(), k.view()).is_err());
    }

    #[test]
    fn a_link_has_the_symmetric_parts_of_its_hessians() {
        let k = curvature();
        let skew = array![[0.0, 1e-12], [-1e-12, 0.0]];
        for kind in [
            ReferenceDiscretization::SymmetricResidual,
            ReferenceDiscretization::FrequencyFittedKinetic,
        ] {
            let reference = HarmonicReference::with_discretization(k.view(), 0.4, kind).unwrap();
            let even = reference.quadratic(k.view(), k.view()).unwrap();
            let (left, right) = (&k + &skew, &k - &skew);
            let link = reference.quadratic(left.view(), right.view()).unwrap();
            for (own, expected) in [
                (&link.a, &even.a),
                (link.right_endpoint(), even.right_endpoint()),
            ] {
                assert!((own - expected).iter().all(|v| v.abs() < 1e-15));
            }
            assert!(SegmentChain::new(&vec![link; 3]).is_ok());
            let uneven = &k + &(&skew * 1e2);
            assert!(reference.quadratic(uneven.view(), k.view()).is_err());
        }
    }

    #[test]
    fn an_unstable_reference_is_refused_for_the_symmetric_residual() {
        assert!(HarmonicReference::new(array![[1.0, 0.0], [0.0, -1.0]].view(), 0.5).is_err());
        let nearly = array![[1.0, 0.0], [0.0, -1e-15]];
        let reference = HarmonicReference::new(nearly.view(), 0.5).unwrap();
        assert!(reference.curvature()[(1, 1)].abs() < 1e-14);
        assert!(reference.curvature()[(1, 1)] >= 0.0);
        let reference = HarmonicReference::new(curvature().view(), 0.5).unwrap();
        let q = array![0.1, 0.2];
        let p = quartic(q.view(), 0.0);
        assert!(
            reference
                .evaluate(array![0.1].view(), q.view(), &p, &p, 0.0)
                .is_err()
        );
        assert!(
            reference
                .evaluate(q.view(), q.view(), &p, &p, f64::NAN)
                .is_err()
        );
    }
}
