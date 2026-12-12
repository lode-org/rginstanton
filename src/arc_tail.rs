//! Closed imaginary-time loop made of a resolved arc and one harmonic tail.
//!
//! A thermal loop of period `beta hbar` that leaves a well, makes an
//! anharmonic excursion and returns spends most of its time near the well
//! centre. The excursion is resolved by `n` nodes joined by `n - 1` links
//! that share an arc duration `T` in fixed proportions; the dwell is one
//! exact bridge of the well's own curvature over the remaining
//! `period - T`, which costs no force evaluation however long it is.
//!
//! Coordinates are mass-weighted and relative to the well centre, and
//! energies are relative to the well bottom. Each arc link is a
//! [`HarmonicReference`] symmetric-residual link against the well curvature.
//! The evaluation returns the action with its derivatives in the nodes and
//! in `T`, so the nodes and the arc duration can be optimised together.

use ndarray::{Array1, Array2, ArrayView2};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{GaussianSegment, require_symmetric};
use crate::harmonic_reference::{HarmonicReference, PotentialEvaluation};

/// Action of an arc-and-tail loop and its derivatives.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcTailEvaluation {
    pub action: f64,
    /// Derivative of the action with respect to the arc duration.
    pub duration_gradient: f64,
    /// Second derivative of the action with respect to the arc duration.
    pub duration_hessian: f64,
    /// Sum over links of `(log det L - d log(2 pi hbar)) / 2`.
    pub log_kernel_normalization: f64,
    /// Derivative of the action with respect to each node.
    pub gradient: Vec<Array1<f64>>,
    /// Mixed derivative with respect to each node and the arc duration.
    pub duration_cross_gradient: Vec<Array1<f64>>,
    /// The quadratic of every link, tail last; empty without Hessians.
    pub fluctuation_segments: Vec<GaussianSegment>,
    /// Whether Hessians of the potential were supplied.
    pub fluctuation_hessian_physical: bool,
}

/// A loop of fixed period around a positive well.
#[derive(Debug, Clone)]
pub struct ArcTailAction {
    well: Array2<f64>,
    period: f64,
    reduced_planck: f64,
    weights: Vec<f64>,
}

impl ArcTailAction {
    /// `well` is the positive definite mass-weighted curvature of the well,
    /// `period` the duration of the whole loop, and `arc_weights` the share
    /// of the arc duration each link takes: positive and summing to one.
    pub fn new(
        well: ArrayView2<'_, f64>,
        period: f64,
        reduced_planck: f64,
        arc_weights: Vec<f64>,
    ) -> Result<Self, SaddleError> {
        if !(period > 0.0
            && period.is_finite()
            && reduced_planck > 0.0
            && reduced_planck.is_finite())
        {
            return Err(SaddleError::Invalid(
                "arc-tail period and reduced Planck constant must be positive and finite".into(),
            ));
        }
        if arc_weights.is_empty() {
            return Err(SaddleError::Invalid(
                "an anharmonic arc needs at least one link".into(),
            ));
        }
        if arc_weights.iter().any(|w| !(*w > 0.0 && w.is_finite())) {
            return Err(SaddleError::Invalid(
                "arc time weights must be positive and finite".into(),
            ));
        }
        if (arc_weights.iter().sum::<f64>() - 1.0).abs() > 1e-12 {
            return Err(SaddleError::Invalid(
                "arc time weights must sum to one".into(),
            ));
        }
        require_symmetric(well, "well curvature")?;
        let (values, _) = exact_eigh(well)?;
        if values.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(SaddleError::Invalid(
                "positive well curvature required".into(),
            ));
        }
        Ok(Self {
            well: well.to_owned(),
            period,
            reduced_planck,
            weights: arc_weights,
        })
    }

    pub fn period(&self) -> f64 {
        self.period
    }

    pub fn well_curvature(&self) -> &Array2<f64> {
        &self.well
    }

    pub fn arc_weights(&self) -> &[f64] {
        &self.weights
    }

    /// The loop through the nodes `q` with the potential values `native` at
    /// them, the arc taking `arc_duration` of the period. `native_hessians`,
    /// when given, are the Hessians of the potential at the nodes and define
    /// the fluctuation quadratic of every arc link.
    pub fn evaluate(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        native_hessians: Option<&[Array2<f64>]>,
    ) -> Result<ArcTailEvaluation, SaddleError> {
        let n = self.weights.len() + 1;
        let d = self.well.nrows();
        if q.len() != n || native.len() != n || native_hessians.is_some_and(|h| h.len() != n) {
            return Err(SaddleError::Shape(format!(
                "arc-tail node counts differ from {n}"
            )));
        }
        if !(arc_duration > 0.0 && arc_duration < self.period && arc_duration.is_finite()) {
            return Err(SaddleError::Invalid(
                "arc duration must lie inside the thermal period".into(),
            ));
        }
        for (point, value) in q.iter().zip(native) {
            if point.len() != d || value.gradient.len() != d {
                return Err(SaddleError::Shape(format!(
                    "an arc point does not have {d} coordinates"
                )));
            }
            if point
                .iter()
                .chain(value.gradient.iter())
                .any(|v| !v.is_finite())
                || !value.energy.is_finite()
            {
                return Err(SaddleError::NonFinite("native arc point"));
            }
        }
        let mut out = ArcTailEvaluation {
            action: 0.0,
            duration_gradient: 0.0,
            duration_hessian: 0.0,
            log_kernel_normalization: 0.0,
            gradient: vec![Array1::zeros(d); n],
            duration_cross_gradient: vec![Array1::zeros(d); n],
            fluctuation_segments: Vec::new(),
            fluctuation_hessian_physical: native_hessians.is_some(),
        };
        let log_scale = (2.0 * std::f64::consts::PI * self.reduced_planck).ln();
        let harmonic = |point: &Array1<f64>| -> PotentialEvaluation {
            let gradient = self.well.dot(point);
            PotentialEvaluation {
                energy: 0.5 * point.dot(&gradient),
                gradient,
            }
        };
        let mut add = |a: usize, b: usize, duration: f64, slope: f64, tail: bool| {
            let reference = HarmonicReference::new(self.well.view(), duration)?;
            let kernel = reference.kernel();
            let (well_a, well_b) = (harmonic(&q[a]), harmonic(&q[b]));
            let (left, right) = if tail {
                (&well_a, &well_b)
            } else {
                (&native[a], &native[b])
            };
            let link = reference.evaluate(q[a].view(), q[b].view(), left, right, 0.0)?;
            out.action += link.action;
            out.gradient[a] += &link.left_gradient;
            out.gradient[b] += &link.right_gradient;
            out.log_kernel_normalization += 0.5 * (kernel.log_det_l - d as f64 * log_scale);
            // dA/dh = -L^2 and dL/dh = -A L for the exact bridge.
            let l2 = kernel.l.dot(&kernel.l);
            let al = kernel.a.dot(&kernel.l);
            let a_dot = -&l2;
            let l_dot = -&al;
            let a_ddot = al.dot(&kernel.l) * 2.0;
            let l_ddot = (&l2 + &kernel.a.dot(&kernel.a)).dot(&kernel.l);
            let residual = if tail {
                0.0
            } else {
                0.5 * (left.energy - well_a.energy + right.energy - well_b.energy)
            };
            let energy = 0.5 * q[a].dot(&a_dot.dot(&q[a])) + 0.5 * q[b].dot(&a_dot.dot(&q[b]))
                - q[a].dot(&l_dot.dot(&q[b]))
                + residual;
            out.duration_gradient += slope * energy;
            out.duration_hessian += slope
                * slope
                * (0.5 * q[a].dot(&a_ddot.dot(&q[a])) + 0.5 * q[b].dot(&a_ddot.dot(&q[b]))
                    - q[a].dot(&l_ddot.dot(&q[b])));
            let mut cross_a = a_dot.dot(&q[a]) - l_dot.dot(&q[b]);
            let mut cross_b = a_dot.dot(&q[b]) - l_dot.dot(&q[a]);
            if !tail {
                cross_a += &((&left.gradient - &well_a.gradient) * 0.5);
                cross_b += &((&right.gradient - &well_b.gradient) * 0.5);
            }
            out.duration_cross_gradient[a] += &(cross_a * slope);
            out.duration_cross_gradient[b] += &(cross_b * slope);
            if let Some(hessians) = native_hessians {
                out.fluctuation_segments.push(if tail {
                    kernel.clone()
                } else {
                    reference.quadratic(hessians[a].view(), hessians[b].view())?
                });
            }
            Ok::<(), SaddleError>(())
        };
        for j in 0..n - 1 {
            add(
                j,
                j + 1,
                self.weights[j] * arc_duration,
                self.weights[j],
                false,
            )?;
        }
        add(n - 1, 0, self.period - arc_duration, -1.0, true)?;
        if !(out.action.is_finite()
            && out.duration_gradient.is_finite()
            && out.duration_hessian.is_finite()
            && out.log_kernel_normalization.is_finite())
            || out
                .gradient
                .iter()
                .chain(&out.duration_cross_gradient)
                .any(|g| g.iter().any(|v| !v.is_finite()))
        {
            return Err(SaddleError::NonFinite("arc-tail action"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_segment::exact_segment;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn well() -> Array2<f64> {
        array![[2.0, 0.3], [0.3, 5.0]]
    }

    /// The well plus a quartic of the given strength.
    fn potential(q: &Array1<f64>, strength: f64) -> PotentialEvaluation {
        let kq = well().dot(q);
        PotentialEvaluation {
            energy: 0.5 * q.dot(&kq) + strength * q.iter().map(|v| v.powi(4)).sum::<f64>(),
            gradient: &kq + &q.mapv(|v| 4.0 * strength * v.powi(3)),
        }
    }

    fn nodes() -> Vec<Array1<f64>> {
        vec![
            array![0.2, -0.1],
            array![0.5, 0.1],
            array![0.4, 0.3],
            array![0.1, 0.2],
        ]
    }

    fn loop_action() -> ArcTailAction {
        ArcTailAction::new(well().view(), 6.0, 0.5, vec![0.25, 0.5, 0.25]).unwrap()
    }

    fn evaluate(q: &[Array1<f64>], arc: f64, strength: f64) -> ArcTailEvaluation {
        let native: Vec<_> = q.iter().map(|point| potential(point, strength)).collect();
        loop_action().evaluate(q, &native, arc, None).unwrap()
    }

    #[test]
    fn a_harmonic_potential_gives_the_sum_of_exact_bridges() {
        let q = nodes();
        let arc = 1.5;
        let out = evaluate(&q, arc, 0.0);
        let durations = [0.25 * arc, 0.5 * arc, 0.25 * arc, 6.0 - arc];
        let mut exact = 0.0;
        let mut normalization = 0.0;
        for (j, &h) in durations.iter().enumerate() {
            let segment = exact_segment(well().view(), h).unwrap();
            let (x, y) = (&q[j], &q[(j + 1) % 4]);
            exact += 0.5 * x.dot(&segment.a.dot(x)) + 0.5 * y.dot(&segment.a.dot(y))
                - x.dot(&segment.l.dot(y));
            normalization +=
                0.5 * (segment.log_det_l - 2.0 * (2.0 * std::f64::consts::PI * 0.5).ln());
        }
        assert!(close(out.action, exact, 1e-13));
        assert!(close(out.log_kernel_normalization, normalization, 1e-13));
        assert!(out.fluctuation_segments.is_empty());
        assert!(!out.fluctuation_hessian_physical);
    }

    #[test]
    fn the_node_gradient_is_the_derivative_of_the_action() {
        let q = nodes();
        let (arc, strength, step) = (1.5, 0.7, 1e-6);
        let out = evaluate(&q, arc, strength);
        for j in 0..4 {
            for c in 0..2 {
                let (mut up, mut down) = (q.clone(), q.clone());
                up[j][c] += step;
                down[j][c] -= step;
                let slope = (evaluate(&up, arc, strength).action
                    - evaluate(&down, arc, strength).action)
                    / (2.0 * step);
                assert!(close(out.gradient[j][c], slope, 1e-7), "node {j} {c}");
            }
        }
    }

    #[test]
    fn the_duration_derivatives_are_those_of_the_action_and_its_gradient() {
        let q = nodes();
        let (arc, strength, step) = (1.5, 0.7, 1e-4);
        let out = evaluate(&q, arc, strength);
        let (up, down) = (
            evaluate(&q, arc + step, strength),
            evaluate(&q, arc - step, strength),
        );
        let slope = (up.action - down.action) / (2.0 * step);
        assert!(close(out.duration_gradient, slope, 1e-6));
        let curvature = (up.duration_gradient - down.duration_gradient) / (2.0 * step);
        assert!(close(out.duration_hessian, curvature, 1e-6));
        for j in 0..4 {
            for c in 0..2 {
                let cross = (up.gradient[j][c] - down.gradient[j][c]) / (2.0 * step);
                assert!(
                    close(out.duration_cross_gradient[j][c], cross, 1e-6),
                    "node {j} {c}: {} against {cross}",
                    out.duration_cross_gradient[j][c]
                );
            }
        }
    }

    #[test]
    fn hessians_give_one_fluctuation_segment_per_link_with_the_bare_tail_last() {
        let q = nodes();
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.0)).collect();
        let hessians = vec![well(); 4];
        let action = loop_action();
        let out = action
            .evaluate(&q, &native, 1.5, Some(hessians.as_slice()))
            .unwrap();
        assert!(out.fluctuation_hessian_physical);
        assert_eq!(out.fluctuation_segments.len(), 4);
        let tail = exact_segment(well().view(), 6.0 - 1.5).unwrap();
        assert_eq!(out.fluctuation_segments[3], tail);
        let first = exact_segment(well().view(), 0.25 * 1.5).unwrap();
        let link = &out.fluctuation_segments[0];
        assert!((&link.a - &first.a).iter().all(|v| v.abs() < 1e-14));
        assert!(
            (link.right_endpoint() - &first.a)
                .iter()
                .all(|v| v.abs() < 1e-14)
        );
    }

    #[test]
    fn inputs_outside_the_domain_are_refused() {
        let k = well();
        assert!(ArcTailAction::new(k.view(), 0.0, 1.0, vec![1.0]).is_err());
        assert!(ArcTailAction::new(k.view(), 1.0, 1.0, vec![]).is_err());
        assert!(ArcTailAction::new(k.view(), 1.0, 1.0, vec![0.6, 0.6]).is_err());
        assert!(ArcTailAction::new(k.view(), 1.0, 1.0, vec![1.5, -0.5]).is_err());
        assert!(
            ArcTailAction::new(array![[1.0, 0.0], [0.0, -1.0]].view(), 1.0, 1.0, vec![1.0])
                .is_err()
        );
        let action = loop_action();
        let q = nodes();
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.0)).collect();
        assert!(action.evaluate(&q, &native, 6.0, None).is_err());
        assert!(action.evaluate(&q, &native, 0.0, None).is_err());
        assert!(action.evaluate(&q[..3], &native[..3], 1.0, None).is_err());
        assert!(
            action
                .evaluate(&q, &native, 1.0, Some(&[well()][..]))
                .is_err()
        );
        assert_eq!(action.period(), 6.0);
        assert_eq!(action.arc_weights(), &[0.25, 0.5, 0.25]);
        assert_eq!(action.well_curvature(), &k);
    }
}
