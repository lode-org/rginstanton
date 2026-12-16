//! Closed-form imaginary-time tail in a harmonic well.
//!
//! Near a stationary well with mass-weighted curvature `K`, the imaginary-time
//! trajectory that leaves a matching point `q`, turns after a time `t` and
//! returns after `2 t` is known in closed form mode by mode. With
//! `x = omega t` for a mode of frequency `omega` and modal displacement `a`:
//!
//! - momentum at the matching point `omega tanh(x) a`,
//! - turning point `sech(x) a`,
//! - round-trip action `omega tanh(x) a^2`,
//! - energy below the well top `omega^2 sech(x)^2 a^2 / 2`,
//! - abbreviated action `omega a^2 (tanh(x) - x sech(x)^2)`.
//!
//! The energy is carried as a logarithm so a long tail whose energy is
//! subnormal can still be matched.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{HarmonicTurningTail, SaddleError};
//!
//! let tail = HarmonicTurningTail::new(array![[4.0]].view())?;
//! let state = tail.evaluate(array![0.5].view(), 0.3, 1.0)?;
//! let x: f64 = 2.0 * 0.3;
//! assert!((state.action - 2.0 * x.tanh() * 0.25).abs() < 1e-14);
//! assert!((state.turning_point[0] - 0.5 / x.cosh()).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::SaddleError;
use crate::exact_eigh;

/// One round-trip tail from a matching point.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicTail {
    /// Round-trip action, the matching displacement dotted with the momentum.
    pub action: f64,
    /// Round-trip action less the energy times the duration.
    pub abbreviated_action: f64,
    /// Potential at the turning point, measured from the well.
    pub energy: f64,
    /// Logarithm of [`Self::energy`]; negative infinity for a zero
    /// displacement.
    pub log_energy: f64,
    /// Logarithm of the diagonal imaginary-time kernel over the round trip.
    pub log_diagonal_kernel: f64,
    /// Derivative of [`Self::log_energy`] with respect to the half duration.
    pub log_energy_derivative: f64,
    /// Momentum at the matching point.
    pub momentum: Array1<f64>,
    /// Displacement of the turning point from the well.
    pub turning_point: Array1<f64>,
}

/// The modes of a positive harmonic well.
#[derive(Debug, Clone)]
pub struct HarmonicTurningTail {
    modes: Array2<f64>,
    frequencies: Array1<f64>,
}

impl HarmonicTurningTail {
    /// A well from its mass-weighted curvature, which must be finite,
    /// symmetric and positive definite.
    pub fn new(curvature: ArrayView2<'_, f64>) -> Result<Self, SaddleError> {
        let n = curvature.nrows();
        if n == 0 || curvature.ncols() != n {
            return Err(SaddleError::Shape(format!(
                "harmonic well curvature is {} by {}",
                curvature.nrows(),
                curvature.ncols()
            )));
        }
        if curvature.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("harmonic well curvature"));
        }
        let norm = curvature.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut skew = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                skew += (curvature[(i, j)] - curvature[(j, i)]).powi(2);
            }
        }
        if skew.sqrt() > 1e-12 * norm.max(1.0) {
            return Err(SaddleError::Invalid(
                "harmonic well curvature is not symmetric".into(),
            ));
        }
        let (values, modes) = exact_eigh(curvature)?;
        if values.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(SaddleError::Invalid(
                "the harmonic turning tail requires a positive well".into(),
            ));
        }
        Ok(Self {
            modes,
            frequencies: values.mapv(f64::sqrt),
        })
    }

    /// Number of coordinates.
    pub fn dimension(&self) -> usize {
        self.frequencies.len()
    }

    /// The tail from the mass-weighted matching displacement `q` that turns
    /// after `half_duration` and returns after twice that.
    pub fn evaluate(
        &self,
        q: ArrayView1<'_, f64>,
        half_duration: f64,
        reduced_planck: f64,
    ) -> Result<HarmonicTail, SaddleError> {
        let n = self.dimension();
        if q.len() != n {
            return Err(SaddleError::Shape(format!(
                "harmonic tail displacement has {} coordinates, the well has {n}",
                q.len()
            )));
        }
        if q.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("harmonic tail displacement"));
        }
        if !(half_duration > 0.0 && half_duration.is_finite()) {
            return Err(SaddleError::Invalid(
                "harmonic tail half duration must be positive and finite".into(),
            ));
        }
        if !(reduced_planck > 0.0 && reduced_planck.is_finite()) {
            return Err(SaddleError::Invalid(
                "harmonic tail reduced Planck constant must be positive and finite".into(),
            ));
        }
        let log_two = std::f64::consts::LN_2;
        let modal = self.modes.t().dot(&q);
        let mut momentum = Array1::<f64>::zeros(n);
        let mut turn = Array1::<f64>::zeros(n);
        let mut log_terms = vec![f64::NEG_INFINITY; n];
        let mut slopes = vec![0.0_f64; n];
        let mut action = 0.0;
        let mut abbreviated_action = 0.0;
        let mut log_diagonal_kernel = 0.0;
        let mut log_energy = f64::NEG_INFINITY;
        for i in 0..n {
            let omega = self.frequencies[i];
            let x = omega * half_duration;
            if x.is_nan() || x <= 0.0 || !(2.0 * x).is_finite() {
                return Err(SaddleError::Invalid(
                    "unresolved harmonic tail duration".into(),
                ));
            }
            let tangent = x.tanh();
            let log_sech = log_two - x - (-2.0 * x).exp().ln_1p();
            momentum[i] = omega * tangent * modal[i];
            turn[i] = log_sech.exp() * modal[i];
            action += modal[i] * momentum[i];
            let abbreviated = if x < 0.01 {
                let s = x * x;
                x * s
                    * (2.0 / 3.0
                        + s * (-8.0 / 15.0
                            + s * (34.0 / 105.0 + s * (-496.0 / 2835.0 + s * 2764.0 / 31185.0))))
            } else {
                tangent - (x.ln() + 2.0 * log_sech).exp()
            };
            abbreviated_action += omega * modal[i] * modal[i] * abbreviated;
            let log_sinh = 2.0 * x + (-(-4.0 * x).exp_m1()).ln() - log_two;
            log_diagonal_kernel += 0.5
                * (omega.ln()
                    - log_two
                    - std::f64::consts::PI.ln()
                    - reduced_planck.ln()
                    - log_sinh);
            if modal[i] != 0.0 {
                log_terms[i] =
                    -log_two + 2.0 * omega.ln() + 2.0 * modal[i].abs().ln() + 2.0 * log_sech;
            }
            slopes[i] = -2.0 * omega * tangent;
            log_energy = log_energy.max(log_terms[i]);
        }
        let mut energy = 0.0;
        let mut log_energy_derivative = 0.0;
        if log_energy.is_finite() {
            let mut sum = 0.0;
            let mut derivative = 0.0;
            for i in 0..n {
                let weight = (log_terms[i] - log_energy).exp();
                sum += weight;
                derivative += weight * slopes[i];
            }
            log_energy += sum.ln();
            log_energy_derivative = derivative / sum;
            energy = log_energy.exp();
        }
        log_diagonal_kernel -= action / reduced_planck;
        let momentum = self.modes.dot(&momentum);
        let turning_point = self.modes.dot(&turn);
        if !(action.is_finite()
            && abbreviated_action.is_finite()
            && energy.is_finite()
            && log_diagonal_kernel.is_finite())
            || momentum
                .iter()
                .chain(turning_point.iter())
                .any(|v| !v.is_finite())
        {
            return Err(SaddleError::NonFinite("harmonic tail result"));
        }
        Ok(HarmonicTail {
            action,
            abbreviated_action,
            energy,
            log_energy,
            log_diagonal_kernel,
            log_energy_derivative,
            momentum,
            turning_point,
        })
    }

    /// The half duration at which the tail from `q` has the logarithm of its
    /// turning energy equal to `log_energy`. The energy falls monotonically
    /// with the duration, so the root is unique; it is found by a Newton
    /// iteration safeguarded by bisection.
    pub fn half_duration_for_log_energy(
        &self,
        q: ArrayView1<'_, f64>,
        log_energy: f64,
        reduced_planck: f64,
    ) -> Result<f64, SaddleError> {
        let n = self.dimension();
        if q.len() != n {
            return Err(SaddleError::Shape(format!(
                "harmonic tail displacement has {} coordinates, the well has {n}",
                q.len()
            )));
        }
        if !log_energy.is_finite() || q.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite(
                "harmonic tail energy or displacement",
            ));
        }
        if q.iter().all(|&v| v == 0.0) {
            return Err(SaddleError::Invalid(
                "a nonzero matching point is required".into(),
            ));
        }
        let modal = self.modes.t().dot(&q);
        let mut largest = f64::NEG_INFINITY;
        let terms: Vec<f64> = (0..n)
            .map(|i| {
                if modal[i] == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -std::f64::consts::LN_2
                        + 2.0 * self.frequencies[i].ln()
                        + 2.0 * modal[i].abs().ln()
                }
            })
            .inspect(|&term| largest = largest.max(term))
            .collect();
        let sum: f64 = terms.iter().map(|term| (term - largest).exp()).sum();
        let initial_log = largest + sum.ln();
        if !initial_log.is_finite() || log_energy >= initial_log {
            return Err(SaddleError::Invalid(
                "tail energy must lie below the matching potential".into(),
            ));
        }
        let slowest = self
            .frequencies
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut left = 0.0;
        let mut right = 1.0 / slowest;
        let mut doublings = 0;
        while self.evaluate(q, right, reduced_planck)?.log_energy > log_energy {
            if doublings >= 1024 || !(2.0 * right).is_finite() {
                return Err(SaddleError::Solver(
                    "cannot bracket harmonic tail energy".into(),
                ));
            }
            right *= 2.0;
            doublings += 1;
        }
        let mut t = 0.5 * right;
        for _ in 0..100 {
            let state = self.evaluate(q, t, reduced_planck)?;
            let residual = state.log_energy - log_energy;
            if residual.abs() <= 2e-13 * log_energy.abs().max(1.0) {
                return Ok(t);
            }
            if residual > 0.0 {
                left = t;
            } else {
                right = t;
            }
            let proposed = t - residual / state.log_energy_derivative;
            t = if proposed.is_finite() && proposed > left && proposed < right {
                proposed
            } else {
                0.5 * (left + right)
            };
        }
        Err(SaddleError::Solver(
            "harmonic tail energy inversion did not converge".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    #[test]
    fn one_mode_matches_the_closed_forms() {
        let (omega, a, t, hbar) = (2.0_f64, 0.7_f64, 0.3_f64, 0.5_f64);
        let tail = HarmonicTurningTail::new(array![[omega * omega]].view()).unwrap();
        let state = tail.evaluate(array![a].view(), t, hbar).unwrap();
        let x = omega * t;
        let energy = 0.5 * omega * omega * a * a / x.cosh().powi(2);
        let action = omega * x.tanh() * a * a;
        assert!(close(state.action, action, 1e-14));
        assert!(close(state.energy, energy, 1e-14));
        assert!(close(state.log_energy, energy.ln(), 1e-13));
        assert!(close(
            state.abbreviated_action,
            action - 2.0 * t * energy,
            1e-13
        ));
        assert!(close(state.momentum[0], omega * x.tanh() * a, 1e-14));
        assert!(close(state.turning_point[0], a / x.cosh(), 1e-14));
        let kernel = 0.5 * (omega / (2.0 * std::f64::consts::PI * hbar * (2.0 * x).sinh())).ln()
            - action / hbar;
        assert!(close(state.log_diagonal_kernel, kernel, 1e-13));
        assert!(close(
            state.log_energy_derivative,
            -2.0 * omega * x.tanh(),
            1e-14
        ));
    }

    #[test]
    fn the_short_time_series_joins_the_closed_form() {
        let tail = HarmonicTurningTail::new(array![[1.0]].view()).unwrap();
        let below = tail.evaluate(array![1.0].view(), 0.0099, 1.0).unwrap();
        let above = tail.evaluate(array![1.0].view(), 0.0101, 1.0).unwrap();
        let exact = |x: f64| x.tanh() - x / x.cosh().powi(2);
        assert!(close(below.abbreviated_action, exact(0.0099), 1e-8));
        assert!(close(above.abbreviated_action, exact(0.0101), 1e-8));
        let leading = |x: f64| 2.0 * x.powi(3) / 3.0;
        assert!(close(below.abbreviated_action, leading(0.0099), 1e-3));
    }

    #[test]
    fn a_rotated_well_gives_the_sum_over_its_modes() {
        let (c, s) = (0.6_f64, 0.8_f64);
        let (k1, k2) = (1.0_f64, 9.0_f64);
        let curvature = array![
            [c * c * k1 + s * s * k2, c * s * (k1 - k2)],
            [c * s * (k1 - k2), s * s * k1 + c * c * k2]
        ];
        let (a1, a2) = (0.4_f64, -0.25_f64);
        let q = array![c * a1 - s * a2, s * a1 + c * a2];
        let t = 0.45;
        let tail = HarmonicTurningTail::new(curvature.view()).unwrap();
        let state = tail.evaluate(q.view(), t, 1.0).unwrap();
        let one = |k: f64, a: f64| {
            HarmonicTurningTail::new(array![[k]].view())
                .unwrap()
                .evaluate(array![a].view(), t, 1.0)
                .unwrap()
        };
        let (first, second) = (one(k1, a1), one(k2, a2));
        assert!(close(state.action, first.action + second.action, 1e-12));
        assert!(close(state.energy, first.energy + second.energy, 1e-12));
        assert!(close(
            state.abbreviated_action,
            first.abbreviated_action + second.abbreviated_action,
            1e-12
        ));
        assert!(close(state.action, q.dot(&state.momentum), 1e-12));
        let turn = array![
            c * first.turning_point[0] - s * second.turning_point[0],
            s * first.turning_point[0] + c * second.turning_point[0]
        ];
        assert!(
            (&state.turning_point - &turn)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }

    #[test]
    fn the_duration_is_recovered_from_the_log_energy() {
        let curvature = array![[2.0, 0.3], [0.3, 5.0]];
        let tail = HarmonicTurningTail::new(curvature.view()).unwrap();
        let q = array![0.3, -0.2];
        for t in [0.05, 0.2, 3.0, 40.0, 400.0] {
            let state = tail.evaluate(q.view(), t, 1.0).unwrap();
            let found = tail
                .half_duration_for_log_energy(q.view(), state.log_energy, 1.0)
                .unwrap();
            assert!(close(found, t, 1e-8), "t {t} found {found}");
        }
        let long = tail.evaluate(q.view(), 400.0, 1.0).unwrap();
        assert_eq!(long.energy, 0.0);
        assert!(long.log_energy.is_finite());
    }

    #[test]
    fn the_log_energy_slope_is_its_time_derivative() {
        let tail = HarmonicTurningTail::new(array![[2.0, 0.3], [0.3, 5.0]].view()).unwrap();
        let q = array![0.3, -0.2];
        let (t, h) = (0.7, 1e-5);
        let centre = tail.evaluate(q.view(), t, 1.0).unwrap();
        let up = tail.evaluate(q.view(), t + h, 1.0).unwrap();
        let down = tail.evaluate(q.view(), t - h, 1.0).unwrap();
        let slope = (up.log_energy - down.log_energy) / (2.0 * h);
        assert!(close(centre.log_energy_derivative, slope, 1e-8));
    }

    #[test]
    fn wells_and_energies_outside_the_domain_are_refused() {
        assert!(HarmonicTurningTail::new(array![[1.0, 0.0], [0.0, -1.0]].view()).is_err());
        assert!(HarmonicTurningTail::new(array![[1.0, 0.5], [0.0, 1.0]].view()).is_err());
        assert!(HarmonicTurningTail::new(array![[f64::NAN]].view()).is_err());
        let tail = HarmonicTurningTail::new(array![[4.0]].view()).unwrap();
        assert!(tail.evaluate(array![1.0, 2.0].view(), 1.0, 1.0).is_err());
        assert!(tail.evaluate(array![1.0].view(), 0.0, 1.0).is_err());
        assert!(tail.evaluate(array![1.0].view(), 1.0, 0.0).is_err());
        let top = (0.5_f64 * 4.0).ln();
        assert!(
            tail.half_duration_for_log_energy(array![1.0].view(), top, 1.0)
                .is_err()
        );
        assert!(
            tail.half_duration_for_log_energy(array![0.0].view(), -1.0, 1.0)
                .is_err()
        );
        let zero = tail.evaluate(array![0.0].view(), 1.0, 1.0).unwrap();
        assert_eq!(zero.energy, 0.0);
        assert_eq!(zero.log_energy, f64::NEG_INFINITY);
    }
}
