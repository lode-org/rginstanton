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
//!
//! [`ArcTailAction::evaluate_positive`] is the primitive alternative for the
//! arc: free-particle kinetic links and trapezoid weights on the potential
//! itself, with nothing subtracted. Every term of its arc is positive when
//! the potential is, which the residual form does not guarantee far from the
//! well. The tail is the same exact bridge.
//!
//! # Why one link is enough for the dwell
//!
//! The action of a loop is the sum of the actions of its parts. Near the
//! minimum the potential is `q^T K q / 2` with the curvature `K` of the well,
//! up to a rest `R(q)` of third order in `q`. Without this rest the integral
//! over all paths from the end `a` of the arc to its start `b` in the time
//! `t = period - T` is Gaussian, and it is the propagator of the harmonic
//! oscillator,
//!
//! ```text
//! det(L / 2 pi hbar)^(1/2) exp(-S / hbar),   S = (a^T A a + b^T A b) / 2 - a^T L b
//! A = w coth(w t),   L = w / sinh(w t),   w = sqrt(K)
//! ```
//!
//! which is the bridge of [`exact_segment`]. It contains the stationary path
//! of the dwell with every fluctuation about it.
//!
//! The rest `R` is what the loop leaves out. The path of the dwell falls from
//! both ends toward the minimum as `exp(-w tau)`, so to first order the action
//! misses the integral of `R` along it, a term of the third order in `a` and
//! `b` that does not grow with `t`. The curvatures of `R` are of the first
//! order, and so is what the fluctuations and with them the logarithm of a
//! rate miss. For the well `q^2 (1 - q) / 2` and an arc that ends at a small
//! `q` on both sides the action misses `-q^3 / 3`.
//!
//! The derivative of the action in `T` is the difference between the energies
//! `V - |dq/dt|^2 / 2` of the arc and of the tail.
//!
//! A ring of equal links has most of its nodes near the minimum when the
//! temperature is low. Time grids that adapt to the path are the other way
//! out (Rommel and Kästner, J. Chem. Phys. 134, 184107 (2011),
//! doi:10.1063/1.3587240).

use ndarray::{Array1, Array2, ArrayView2};

use crate::cyclic_chain::CyclicChain;
use crate::error::SaddleError;
use crate::gaussian_segment::{
    GaussianSegment, NormalModes, exact_segment, symmetric_part, symmetrized,
};
use crate::harmonic_reference::{HarmonicReference, PotentialEvaluation};

/// How the potential enters the links of the arc.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArcQuadrature {
    /// Exact bridges of the well plus the trapezoid of what the potential
    /// has beyond it: [`ArcTailAction::evaluate`]. Without the force-gradient
    /// correction a path with this quadrature can lie off its orbit where it
    /// dwells beyond the barrier, by more than the error of its rate.
    #[default]
    Residual,
    /// Free kinetic links plus the trapezoid of the potential itself:
    /// [`ArcTailAction::evaluate_positive`].
    Positive,
}

/// Action of an arc-and-tail loop and its derivatives.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArcTailEvaluation {
    /// How the potential entered the arc.
    pub quadrature: ArcQuadrature,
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

/// A free link of duration `h` with the curvature `left` on its left node.
fn primitive_link(h: f64, left: Array2<f64>) -> GaussianSegment {
    let d = left.nrows();
    let free = Array2::<f64>::eye(d) / h;
    GaussianSegment {
        a: &free + &left,
        l: free.clone(),
        log_det_l: -(d as f64) * rgsafemath_core::ln_certified(h),
        duration: h,
        minimum_caustic_distance: f64::INFINITY,
        right_a: Some(free),
    }
}

/// The closing bridge `kernel` with the curvature `left` on its left node.
fn primitive_tail(kernel: GaussianSegment, left: Array2<f64>) -> GaussianSegment {
    GaussianSegment {
        a: &kernel.a + &left,
        right_a: Some(kernel.a),
        ..kernel
    }
}

/// A loop of fixed period around a positive well.
#[derive(Debug, Clone)]
pub struct ArcTailAction {
    well: Array2<f64>,
    period: f64,
    reduced_planck: f64,
    weights: Vec<f64>,
    modes: NormalModes,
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
        Ok(Self {
            well: well.to_owned(),
            period,
            reduced_planck,
            weights: arc_weights,
            modes: NormalModes::new(well, "well curvature")?,
        })
    }

    pub fn period(&self) -> f64 {
        self.period
    }

    pub fn reduced_planck(&self) -> f64 {
        self.reduced_planck
    }

    pub fn well_curvature(&self) -> &Array2<f64> {
        &self.well
    }

    pub fn arc_weights(&self) -> &[f64] {
        &self.weights
    }

    pub(crate) fn modes(&self) -> &NormalModes {
        &self.modes
    }

    pub(crate) fn require_arc(&self, arc_duration: f64) -> Result<(), SaddleError> {
        if arc_duration > 0.0 && arc_duration < self.period && arc_duration.is_finite() {
            Ok(())
        } else {
            Err(SaddleError::Invalid(
                "arc duration must lie inside the thermal period".into(),
            ))
        }
    }

    /// Whether the nodes, their potential values and the arc duration fit
    /// this loop.
    pub(crate) fn require_points(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        hessians: Option<&[Array2<f64>]>,
    ) -> Result<(), SaddleError> {
        let n = self.weights.len() + 1;
        let d = self.well.nrows();
        if q.len() != n || native.len() != n || hessians.is_some_and(|h| h.len() != n) {
            return Err(SaddleError::Shape(format!(
                "arc-tail node counts differ from {n}"
            )));
        }
        self.require_arc(arc_duration)?;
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
        Ok(())
    }

    /// The symmetric parts of `hessians`, which `what` names in an error.
    /// Those of a model are symmetric to its rounding only.
    pub(crate) fn symmetric_hessians(
        &self,
        hessians: &[Array2<f64>],
        what: &'static str,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let d = self.well.nrows();
        hessians
            .iter()
            .map(|hessian| {
                if hessian.dim() != (d, d) {
                    return Err(SaddleError::Shape(format!("{what} is not {d} by {d}")));
                }
                symmetric_part(hessian.view(), what)
            })
            .collect()
    }

    /// The loop with the arc of the named quadrature.
    pub fn evaluate_with(
        &self,
        quadrature: ArcQuadrature,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        hessians: Option<&[Array2<f64>]>,
    ) -> Result<ArcTailEvaluation, SaddleError> {
        match quadrature {
            ArcQuadrature::Residual => self.evaluate(q, native, arc_duration, hessians),
            ArcQuadrature::Positive => self.evaluate_positive(q, native, arc_duration, hessians),
        }
    }

    /// The loop through the nodes `q` with the potential values `native` at
    /// them, the arc taking `arc_duration` of the period. `native_hessians`,
    /// when given, are the Hessians of the potential at the nodes, and their
    /// symmetric parts define the fluctuation quadratic of every arc link.
    pub fn evaluate(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        native_hessians: Option<&[Array2<f64>]>,
    ) -> Result<ArcTailEvaluation, SaddleError> {
        self.require_points(q, native, arc_duration, native_hessians)?;
        let native_hessians = native_hessians
            .map(|hessians| self.symmetric_hessians(hessians, "arc Hessian"))
            .transpose()?;
        let n = self.weights.len() + 1;
        let d = self.well.nrows();
        let mut out = ArcTailEvaluation {
            quadrature: ArcQuadrature::Residual,
            action: 0.0,
            duration_gradient: 0.0,
            duration_hessian: 0.0,
            log_kernel_normalization: 0.0,
            gradient: vec![Array1::zeros(d); n],
            duration_cross_gradient: vec![Array1::zeros(d); n],
            fluctuation_segments: Vec::new(),
            fluctuation_hessian_physical: native_hessians.is_some(),
        };
        let log_scale =
            rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * self.reduced_planck);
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
            if let Some(hessians) = &native_hessians {
                out.fluctuation_segments.push(if tail {
                    kernel.clone()
                } else {
                    reference.quadratic(hessians[a].view(), hessians[b].view())?
                });
            }
            Ok::<(), SaddleError>(())
        };
        for (j, &weight) in self.weights.iter().enumerate().take(n - 1) {
            add(j, j + 1, weight * arc_duration, weight, false)?;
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

    /// Trapezoid weight of each node for an arc of `arc_duration`.
    pub fn nodal_weights(&self, arc_duration: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.weights.len() + 1];
        for (j, weight) in self.weights.iter().enumerate() {
            let half = 0.5 * arc_duration * weight;
            out[j] += half;
            out[j + 1] += half;
        }
        out
    }

    /// The loop with a primitive arc: kinetic links `|dq|^2 / (2 h)` and the
    /// trapezoid of the potential itself, closed by the exact tail. With
    /// `hessians`, each arc link's quadratic carries the nodal weight times
    /// the symmetric part of the Hessian at its left node, and the tail
    /// carries the last node's.
    pub fn evaluate_positive(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        hessians: Option<&[Array2<f64>]>,
    ) -> Result<ArcTailEvaluation, SaddleError> {
        self.require_points(q, native, arc_duration, hessians)?;
        let hessians = hessians
            .map(|hessians| self.symmetric_hessians(hessians, "arc Hessian"))
            .transpose()?;
        let n = self.weights.len() + 1;
        let d = self.well.nrows();
        let weights = self.nodal_weights(arc_duration);
        let log_scale =
            rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * self.reduced_planck);
        let mut out = ArcTailEvaluation {
            quadrature: ArcQuadrature::Positive,
            action: 0.0,
            duration_gradient: 0.0,
            duration_hessian: 0.0,
            log_kernel_normalization: 0.0,
            gradient: vec![Array1::zeros(d); n],
            duration_cross_gradient: vec![Array1::zeros(d); n],
            fluctuation_segments: Vec::new(),
            fluctuation_hessian_physical: hessians.is_some(),
        };
        for j in 0..n - 1 {
            let h = arc_duration * self.weights[j];
            let delta = &q[j + 1] - &q[j];
            let kinetic = 0.5 * delta.dot(&delta) / h;
            let pull = &delta / h;
            out.action += kinetic;
            out.gradient[j] -= &pull;
            out.gradient[j + 1] += &pull;
            out.duration_gradient -= kinetic / arc_duration;
            out.duration_hessian += 2.0 * kinetic / (arc_duration * arc_duration);
            let cross = &pull / arc_duration;
            out.duration_cross_gradient[j] += &cross;
            out.duration_cross_gradient[j + 1] -= &cross;
            out.log_kernel_normalization +=
                0.5 * d as f64 * (-rgsafemath_core::ln_certified(h) - log_scale);
            if let Some(hessians) = &hessians {
                out.fluctuation_segments
                    .push(primitive_link(h, &hessians[j] * weights[j]));
            }
        }
        for j in 0..n {
            out.action += weights[j] * native[j].energy;
            out.gradient[j] += &(&native[j].gradient * weights[j]);
            out.duration_gradient += weights[j] * native[j].energy / arc_duration;
            out.duration_cross_gradient[j] += &(&native[j].gradient * (weights[j] / arc_duration));
        }
        let tail = self.period - arc_duration;
        let kernel = exact_segment(self.well.view(), tail)?;
        let modes = &self.modes.vectors;
        let difference = modes.t().dot(&(&q[n - 1] - &q[0]));
        let sum = modes.t().dot(&(&q[n - 1] + &q[0]));
        let mut left = Array1::<f64>::zeros(d);
        let mut right = Array1::<f64>::zeros(d);
        let mut left_time = Array1::<f64>::zeros(d);
        let mut right_time = Array1::<f64>::zeros(d);
        for k in 0..d {
            let w = self.modes.frequencies[k];
            let x = w * tail;
            let e = rgsafemath_core::exp_certified(-x);
            let one = -rgsafemath_core::expm1_certified(-x);
            // Half-argument hyperbolics of the tail phase.
            let th = one / (1.0 + e);
            let ct = (1.0 + e) / one;
            let sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e));
            let csch2 = 4.0 * e / (one * one);
            let (a, b) = (difference[k], sum[k]);
            out.action += 0.25 * w * (ct * a * a + th * b * b);
            left[k] = 0.5 * w * (ct * a + th * b);
            right[k] = 0.5 * w * (-ct * a + th * b);
            out.duration_gradient -= w * w / 8.0 * (-csch2 * a * a + sech2 * b * b);
            out.duration_hessian += w * w * w / 8.0 * (csch2 * ct * a * a - sech2 * th * b * b);
            left_time[k] = -0.25 * w * w * (-csch2 * a + sech2 * b);
            right_time[k] = -0.25 * w * w * (csch2 * a + sech2 * b);
        }
        out.gradient[n - 1] += &modes.dot(&left);
        out.gradient[0] += &modes.dot(&right);
        out.duration_cross_gradient[n - 1] += &modes.dot(&left_time);
        out.duration_cross_gradient[0] += &modes.dot(&right_time);
        out.log_kernel_normalization += 0.5 * (kernel.log_det_l - d as f64 * log_scale);
        if let Some(hessians) = &hessians {
            out.fluctuation_segments
                .push(primitive_tail(kernel, &hessians[n - 1] * weights[n - 1]));
        }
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
            return Err(SaddleError::NonFinite("positive arc action"));
        }
        Ok(out)
    }

    /// Covariance between the nodes of the harmonic loop in units of
    /// `hbar`, one matrix for each normal mode of the well in increasing
    /// frequency.
    ///
    /// These are the inverses of the operator of [`Self::evaluate_positive`]
    /// when the potential is the well itself. A determinant of a positive arc
    /// relative to its harmonic loop needs them instead of the propagator of
    /// the oscillator, which belongs to exact links.
    pub fn reference_modal_green(
        &self,
        arc_duration: f64,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.require_arc(arc_duration)?;
        let n = self.weights.len() + 1;
        let weights = self.nodal_weights(arc_duration);
        let green = |frequency: &f64| {
            let curvature = frequency * frequency;
            let at = |j: usize| Array2::from_elem((1, 1), weights[j] * curvature);
            let mut links: Vec<_> = (0..n - 1)
                .map(|j| primitive_link(arc_duration * self.weights[j], at(j)))
                .collect();
            let well = Array2::from_elem((1, 1), curvature);
            let tail = exact_segment(well.view(), self.period - arc_duration)?;
            links.push(primitive_tail(tail, at(n - 1)));
            let chain = CyclicChain::new(&links, None, None)?;
            if !chain.determinant().inertia.is_positive() {
                return Err(SaddleError::Solver(
                    "the harmonic loop of a positive arc is not resolved as positive".into(),
                ));
            }
            let inverse = chain.solve(Array2::eye(n).view())?.values;
            Ok(symmetrized(inverse.view()))
        };
        self.modes.frequencies.iter().map(green).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    fn evaluate_positive(q: &[Array1<f64>], arc: f64, strength: f64) -> ArcTailEvaluation {
        let native: Vec<_> = q.iter().map(|point| potential(point, strength)).collect();
        loop_action()
            .evaluate_positive(q, &native, arc, None)
            .unwrap()
    }

    #[test]
    fn the_positive_arc_is_kinetic_links_plus_the_trapezoid_plus_the_exact_tail() {
        let q = nodes();
        let (arc, strength) = (1.5, 0.7);
        let out = evaluate_positive(&q, arc, strength);
        let action = loop_action();
        let weights = action.nodal_weights(arc);
        assert_eq!(weights, vec![0.1875, 0.5625, 0.5625, 0.1875]);
        let mut expected = 0.0;
        for (j, share) in [0.25, 0.5, 0.25].iter().enumerate() {
            let delta = &q[j + 1] - &q[j];
            expected += 0.5 * delta.dot(&delta) / (share * arc);
        }
        for (point, weight) in q.iter().zip(&weights) {
            expected += weight * potential(point, strength).energy;
        }
        let tail = exact_segment(well().view(), 6.0 - arc).unwrap();
        let (x, y) = (&q[3], &q[0]);
        expected +=
            0.5 * x.dot(&tail.a.dot(x)) + 0.5 * y.dot(&tail.a.dot(y)) - x.dot(&tail.l.dot(y));
        assert!(close(out.action, expected, 1e-13));
    }

    #[test]
    fn the_positive_arc_derivatives_are_those_of_its_action() {
        let q = nodes();
        let (arc, strength) = (1.5, 0.7);
        let out = evaluate_positive(&q, arc, strength);
        let step = 1e-6;
        for j in 0..4 {
            for c in 0..2 {
                let (mut up, mut down) = (q.clone(), q.clone());
                up[j][c] += step;
                down[j][c] -= step;
                let slope = (evaluate_positive(&up, arc, strength).action
                    - evaluate_positive(&down, arc, strength).action)
                    / (2.0 * step);
                assert!(close(out.gradient[j][c], slope, 1e-7), "node {j} {c}");
            }
        }
        let step = 1e-4;
        let (up, down) = (
            evaluate_positive(&q, arc + step, strength),
            evaluate_positive(&q, arc - step, strength),
        );
        assert!(close(
            out.duration_gradient,
            (up.action - down.action) / (2.0 * step),
            1e-6
        ));
        assert!(close(
            out.duration_hessian,
            (up.duration_gradient - down.duration_gradient) / (2.0 * step),
            1e-6
        ));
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
    fn the_positive_arc_segments_carry_the_nodal_weights() {
        let q = nodes();
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.0)).collect();
        let hessians = vec![well(); 4];
        let action = loop_action();
        let out = action
            .evaluate_positive(&q, &native, 1.5, Some(hessians.as_slice()))
            .unwrap();
        assert_eq!(out.fluctuation_segments.len(), 4);
        let h = 0.25 * 1.5;
        let first = &out.fluctuation_segments[0];
        assert!(close(first.l[(0, 0)], 1.0 / h, 1e-15));
        assert!(close(first.a[(0, 0)], 1.0 / h + 0.1875 * 2.0, 1e-15));
        assert!(close(first.right_endpoint()[(0, 0)], 1.0 / h, 1e-15));
        assert!(close(first.log_det_l, -2.0 * h.ln(), 1e-15));
        let tail = exact_segment(well().view(), 4.5).unwrap();
        let last = &out.fluctuation_segments[3];
        assert!(close(last.a[(0, 0)], tail.a[(0, 0)] + 0.1875 * 2.0, 1e-14));
        assert_eq!(last.right_endpoint(), &tail.a);
        assert!(action.evaluate_positive(&q, &native, 6.0, None).is_err());
        assert!(
            action
                .evaluate_positive(&q, &native, 1.0, Some(&[well()][..]))
                .is_err()
        );
    }

    /// A model adds its Hessian up from terms that are larger than the sum.
    #[test]
    fn an_arc_has_the_links_of_its_symmetric_hessians() {
        let (q, action) = (nodes(), loop_action());
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.7)).collect();
        let bent = |point: &Array1<f64>| well() + Array2::from_diag(&point.mapv(|v| 8.4 * v * v));
        for quadrature in [ArcQuadrature::Residual, ArcQuadrature::Positive] {
            let links = |skew: f64| {
                let skew = array![[0.0, skew], [-skew, 0.0]];
                let hessians: Vec<_> = q.iter().map(|point| bent(point) + &skew).collect();
                action
                    .evaluate_with(quadrature, &q, &native, 1.5, Some(&hessians))
                    .map(|out| out.fluctuation_segments)
            };
            let even = links(0.0).unwrap();
            for skew in [1e-12, 1e-8] {
                let own = links(skew).unwrap();
                for (own, even) in own.iter().zip(&even) {
                    for (own, even) in [
                        (&own.a, &even.a),
                        (own.right_endpoint(), even.right_endpoint()),
                    ] {
                        assert!((own - even).iter().all(|v| v.abs() < 1e-15));
                    }
                }
                assert!(CyclicChain::new(&own, None, None).is_ok(), "{skew:e}");
            }
            assert!(matches!(links(1e-3), Err(SaddleError::Invalid(_))));
        }
    }

    #[test]
    fn the_modal_green_inverts_the_positive_loop_of_the_well() {
        let action = loop_action();
        let q = nodes();
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.0)).collect();
        let hessians = vec![well(); 4];
        let arc = 1.5;
        let loop_links = action
            .evaluate_positive(&q, &native, arc, Some(hessians.as_slice()))
            .unwrap()
            .fluctuation_segments;
        let chain = CyclicChain::new(&loop_links, None, None).unwrap();
        let modes = &action.modes.vectors;
        let green = action.reference_modal_green(arc).unwrap();
        assert_eq!(green.len(), 2);
        for (k, green) in green.iter().enumerate() {
            // The mode spread over the nodes, one column per node.
            let mut columns = Array2::<f64>::zeros((8, 4));
            for j in 0..4 {
                for c in 0..2 {
                    columns[(2 * j + c, j)] = modes[(c, k)];
                }
            }
            let applied = columns.t().dot(&chain.apply(columns.view()).unwrap());
            let product = applied.dot(green) - Array2::<f64>::eye(4);
            assert!(product.iter().all(|v| v.abs() < 1e-12), "mode {k}");
        }
        assert!(action.reference_modal_green(6.0).is_err());
    }

    #[test]
    fn the_quadrature_selects_the_arc() {
        let action = loop_action();
        let q = nodes();
        let native: Vec<_> = q.iter().map(|point| potential(point, 0.7)).collect();
        for (quadrature, direct) in [
            (
                ArcQuadrature::Residual,
                action.evaluate(&q, &native, 1.5, None),
            ),
            (
                ArcQuadrature::Positive,
                action.evaluate_positive(&q, &native, 1.5, None),
            ),
        ] {
            let selected = action.evaluate_with(quadrature, &q, &native, 1.5, None);
            assert_eq!(selected.unwrap(), direct.unwrap());
        }
        // Far from a soft well a stiff reference makes the residual negative;
        // the primitive arc of a nonnegative potential stays nonnegative.
        let stiff = ArcTailAction::new(array![[36.0]].view(), 150.0, 0.5, vec![0.0625; 16]);
        let mut path = vec![array![1.0]; 17];
        path[0] = array![0.0];
        path[16] = array![0.0];
        let flat = vec![
            PotentialEvaluation {
                energy: 0.0,
                gradient: array![0.0],
            };
            17
        ];
        let stiff = stiff.unwrap();
        let action = |quadrature| {
            stiff
                .evaluate_with(quadrature, &path, &flat, 8.0, None)
                .unwrap()
                .action
        };
        assert!(action(ArcQuadrature::Residual) < 0.0);
        assert!(action(ArcQuadrature::Positive) >= 0.0);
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
