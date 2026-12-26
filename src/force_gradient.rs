//! Force-gradient correction of the residual quadrature.
//!
//! A symmetric-residual link ([`HarmonicReference`]) is exact in the
//! reference curvature `K` and takes the trapezoid of the rest of the
//! potential, `W = V - q^T K q / 2`. The leading error of a closed loop of
//! such links is removed by adding
//!
//! ```text
//! h^2 |grad W|^2 / 24
//! ```
//!
//! to the potential at every node, in mass-weighted coordinates. Takahashi
//! and Imada (J. Phys. Soc. Jpn. 53, 3765 (1984), doi:10.1143/JPSJ.53.3765)
//! derive the term for the free particle and the whole potential, from the
//! double commutator of the potential with the kinetic energy. It is the same
//! here because `K` commutes with `W`. The error of the loop then falls with
//! the fourth power of the step instead of the second. That holds for the
//! trace alone: a single corrected link is no fourth-order propagator, and the
//! nodes of a stationary corrected loop lie at `-h^2 grad W / 12` from the
//! stationary path of the potential, which is reached with the second power.
//!
//! Its gradient, `h^2 (H - K) grad W / 12` for the Hessian `H` of the
//! potential, takes one Hessian-vector product per node.
//! [`ArcForceGradient::measure`] asks the surface for it and otherwise takes
//! differences of the gradient along `grad W`, which it resolves to a stated
//! force error.
//!
//! [`HarmonicReference`]: crate::HarmonicReference

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::PointSurface;
use crate::arc_tail::{ArcTailAction, ArcTailEvaluation};
use crate::error::SaddleError;
use crate::gaussian_segment::{GaussianSegment, exact_segment, require_symmetric, symmetrized};
use crate::harmonic_reference::PotentialEvaluation;
use crate::path_search::{check_difference, evaluate_points};

/// What the correction adds to the potential at one node.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ReferenceForceGradient {
    /// `h^2 |r|^2 / 24`.
    pub potential: f64,
    /// `h^2 (H - K) r / 12`.
    pub gradient: Array1<f64>,
}

/// The correction for the residual gradient `r = grad V - K q` of a node,
/// `residual_response = (H - K) r` and the link duration `step`.
pub fn reference_force_gradient(
    residual_gradient: ArrayView1<'_, f64>,
    residual_response: ArrayView1<'_, f64>,
    step: f64,
) -> Result<ReferenceForceGradient, SaddleError> {
    if residual_gradient.is_empty() || residual_response.len() != residual_gradient.len() {
        return Err(SaddleError::Shape(format!(
            "a residual gradient of {} coordinates has a response of {}",
            residual_gradient.len(),
            residual_response.len()
        )));
    }
    if !(step > 0.0 && step.is_finite()) {
        return Err(SaddleError::Invalid(
            "a force-gradient correction needs a positive step".into(),
        ));
    }
    let square = step * step;
    let out = ReferenceForceGradient {
        potential: square * residual_gradient.dot(&residual_gradient) / 24.0,
        gradient: &residual_response * (square / 12.0),
    };
    if !out.potential.is_finite() || out.gradient.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force-gradient correction"));
    }
    Ok(out)
}

/// The corrected link of a quadratic potential with the Hessian `native`:
/// the exact bridge of `reference` with
/// `h (H - K) / 2 + h^3 (H - K)^2 / 24` on both ends.
pub fn reference_force_gradient_quadratic(
    native: ArrayView2<'_, f64>,
    reference: ArrayView2<'_, f64>,
    step: f64,
) -> Result<GaussianSegment, SaddleError> {
    require_symmetric(native, "Hessian of the potential")?;
    let mut link = exact_segment(reference, step)?;
    if native.dim() != reference.dim() {
        return Err(SaddleError::Shape(format!(
            "the potential has {} coordinates, its reference {}",
            native.nrows(),
            reference.nrows()
        )));
    }
    let residual = &native - &reference;
    let added = &residual * (0.5 * step) + residual.dot(&residual) * (step.powi(3) / 24.0);
    link.a += &symmetrized(added.view());
    if link.a.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("corrected link"));
    }
    Ok(link)
}

/// How [`ArcForceGradient::measure`] differentiates a gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HessianDifferences {
    /// First displacement along the residual gradient, in mass-weighted
    /// length. Every refinement halves it.
    pub step: f64,
    /// Refinements after which an unresolved product is an error.
    pub refinements: usize,
    /// Largest error of a corrected force, estimated from two consecutive
    /// steps, that is accepted.
    pub force_tolerance: f64,
}

impl Default for HessianDifferences {
    fn default() -> Self {
        Self {
            step: 1e-4,
            refinements: 4,
            force_tolerance: 1e-8,
        }
    }
}

with_setters!(HessianDifferences {
    with_step => step: val f64,
    with_refinements => refinements: val usize,
    with_force_tolerance => force_tolerance: val f64,
});

/// The residual gradients of an arc and the response of the potential to
/// them, which is all that the correction needs from the surface.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArcForceGradient {
    /// `r = grad V - K q` at each node.
    pub residual_gradients: Vec<Array1<f64>>,
    /// `(H - K) r` at each node.
    pub residual_responses: Vec<Array1<f64>>,
    /// Hessian-vector products of the potential, analytic or not.
    pub hessian_actions: usize,
    /// Points evaluated for differences of the gradient.
    pub evaluations: usize,
    /// Batches in which they were evaluated.
    pub batches: usize,
    /// Estimated error of the largest corrected force; zero for the products
    /// of the surface itself.
    pub force_error: f64,
}

impl ArcForceGradient {
    /// Ask `surface` for the responses at the nodes `q`, where its values are
    /// `native`. The coordinates are those of `action`.
    pub fn measure<S: PointSurface + ?Sized>(
        action: &ArcTailAction,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        surface: &S,
        differences: &HessianDifferences,
    ) -> Result<Self, SaddleError> {
        action.require_points(q, native, arc_duration, None)?;
        let residual_gradients = action.residual_gradients(q, native);
        let mut out = Self {
            residual_responses: vec![Array1::zeros(action.dimension()); q.len()],
            hessian_actions: 0,
            evaluations: 0,
            batches: 0,
            force_error: 0.0,
            residual_gradients,
        };
        let products = q
            .iter()
            .zip(&out.residual_gradients)
            .map(|(point, residual)| surface.hessian_vector(point.view(), residual.view()))
            .collect::<Result<Option<Vec<_>>, _>>()?;
        if let Some(products) = products {
            for (j, product) in products.iter().enumerate() {
                if product.len() != action.dimension() {
                    return Err(SaddleError::Shape(format!(
                        "a Hessian-vector product has {} coordinates",
                        product.len()
                    )));
                }
                out.respond(action, j, product)?;
            }
            out.hessian_actions = q.len();
            return Ok(out);
        }
        out.difference(action, q, arc_duration, surface, differences)?;
        Ok(out)
    }

    /// Take `(H - K) r` of node `j` from the product `H r`.
    fn respond(
        &mut self,
        action: &ArcTailAction,
        j: usize,
        product: &Array1<f64>,
    ) -> Result<(), SaddleError> {
        let response = product - &action.well_curvature().dot(&self.residual_gradients[j]);
        if response.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("residual Hessian action"));
        }
        self.residual_responses[j] = response;
        Ok(())
    }

    /// Central differences along each residual gradient, halved until two
    /// steps agree and extrapolated from those two.
    fn difference<S: PointSurface + ?Sized>(
        &mut self,
        action: &ArcTailAction,
        q: &[Array1<f64>],
        arc_duration: f64,
        surface: &S,
        differences: &HessianDifferences,
    ) -> Result<(), SaddleError> {
        let HessianDifferences {
            mut step,
            refinements,
            force_tolerance,
        } = *differences;
        if !(step > 0.0 && step.is_finite() && force_tolerance > 0.0 && force_tolerance.is_finite())
            || refinements == 0
        {
            return Err(SaddleError::Invalid(
                "differences of the gradient need a positive step, tolerance and refinement count"
                    .into(),
            ));
        }
        let norms: Vec<f64> = self
            .residual_gradients
            .iter()
            .map(|r| r.dot(r).sqrt())
            .collect();
        let active: Vec<usize> = (0..q.len()).filter(|&j| norms[j] > 0.0).collect();
        if active.is_empty() {
            return Ok(());
        }
        let steps = action.correction_steps(arc_duration);
        let mut coarse: Option<Vec<Array1<f64>>> = None;
        for _ in 0..=refinements {
            check_difference(active.iter().flat_map(|&j| &q[j]), step, 1)?;
            let probes: Vec<_> = active
                .iter()
                .flat_map(|&j| {
                    let shift = &self.residual_gradients[j] * (step / norms[j]);
                    [&q[j] + &shift, &q[j] - &shift]
                })
                .collect();
            let measured = evaluate_points(surface, &probes)?;
            self.evaluations += probes.len();
            self.batches += 1;
            self.hessian_actions += active.len();
            let fine: Vec<Array1<f64>> = active
                .iter()
                .zip(measured.as_chunks().0)
                .map(|(&j, [ahead, behind])| {
                    (&ahead.gradient - &behind.gradient) * (norms[j] / (2.0 * step))
                })
                .collect();
            if let Some(coarse) = &coarse {
                self.force_error = 0.0;
                for ((&j, fine), coarse) in active.iter().zip(&fine).zip(coarse) {
                    // The error of a central difference is quadratic in the
                    // step, so a third of the change is what is left.
                    let rest = (fine - coarse) / 3.0;
                    let force = steps[j] * steps[j] * rest.dot(&rest).sqrt() / 12.0;
                    self.force_error = self.force_error.max(force);
                    self.respond(action, j, &(fine + &rest))?;
                }
                if self.force_error <= force_tolerance {
                    return Ok(());
                }
            }
            coarse = Some(fine);
            step *= 0.5;
        }
        Err(SaddleError::Solver(format!(
            "differences of the gradient leave a force error of {:e} along the arc, above {force_tolerance:e}",
            self.force_error
        )))
    }
}

impl ArcTailAction {
    pub(crate) fn dimension(&self) -> usize {
        self.well_curvature().nrows()
    }

    fn residual_gradients(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
    ) -> Vec<Array1<f64>> {
        q.iter()
            .zip(native)
            .map(|(point, value)| &value.gradient - &self.well_curvature().dot(point))
            .collect()
    }

    /// The step `h` of each node with which `h^2 |r|^2 / 24` times the nodal
    /// weight is the sum of the corrections of its two links.
    fn correction_steps(&self, arc_duration: f64) -> Vec<f64> {
        let shares = self.arc_weights();
        (0..=shares.len())
            .map(|j| {
                let left = if j > 0 { shares[j - 1] } else { 0.0 };
                let right = shares.get(j).copied().unwrap_or(0.0);
                arc_duration * ((left.powi(3) + right.powi(3)) / (left + right)).sqrt()
            })
            .collect()
    }

    /// The loop of [`Self::evaluate`] with the force-gradient `correction` of
    /// its nodes.
    ///
    /// `hessians` are those of the potential, and `third` their derivatives
    /// along the residual gradients, `sum_k r_k dH / dq_k`, both one per
    /// node; their symmetric parts are taken. The fluctuation links are the
    /// second derivative of the corrected action only when both are given;
    /// without `third` they are its Gauss-Newton part, which is enough to
    /// steer a search.
    ///
    /// The loop is closed by the harmonic tail, which has nothing to correct:
    /// the fourth order applies to the mesh of the arc, not to the place
    /// where it is cut.
    pub fn evaluate_force_gradient(
        &self,
        q: &[Array1<f64>],
        native: &[PotentialEvaluation],
        arc_duration: f64,
        correction: &ArcForceGradient,
        hessians: Option<&[Array2<f64>]>,
        third: Option<&[Array2<f64>]>,
    ) -> Result<ArcTailEvaluation, SaddleError> {
        self.require_points(q, native, arc_duration, hessians)?;
        let n = q.len();
        if third.is_some_and(|t| t.len() != n) || (third.is_some() && hessians.is_none()) {
            return Err(SaddleError::Shape(format!(
                "derivatives of the Hessian need one Hessian and one contraction for each of {n} nodes"
            )));
        }
        if correction.residual_responses.len() != n
            || correction.residual_gradients != self.residual_gradients(q, native)
        {
            return Err(SaddleError::Invalid(
                "the force-gradient correction belongs to another arc".into(),
            ));
        }
        let steps = self.correction_steps(arc_duration);
        let weights = self.nodal_weights(arc_duration);
        let mut dressed = native.to_vec();
        let mut added = 0.0;
        let mut added_gradient = Vec::with_capacity(n);
        for (j, value) in dressed.iter_mut().enumerate() {
            let node = reference_force_gradient(
                correction.residual_gradients[j].view(),
                correction.residual_responses[j].view(),
                steps[j],
            )?;
            value.energy += node.potential;
            value.gradient += &node.gradient;
            added += weights[j] * node.potential;
            added_gradient.push(node.gradient * weights[j]);
        }
        let symmetric = |matrices: Option<&[Array2<f64>]>, what| {
            matrices
                .map(|matrices| self.symmetric_hessians(matrices, what))
                .transpose()
        };
        let mut curvature = symmetric(hessians, "arc Hessian")?;
        let third = symmetric(third, "derivative of an arc Hessian")?;
        for (j, hessian) in curvature.iter_mut().flatten().enumerate() {
            let scale = steps[j] * steps[j] / 12.0;
            let residual = &*hessian - self.well_curvature();
            *hessian += &(residual.dot(&residual) * scale);
            if let Some(third) = &third {
                hessian.scaled_add(scale, &third[j]);
            }
        }
        let mut out = self.evaluate(q, &dressed, arc_duration, curvature.as_deref())?;
        // The correction of the action grows with the cube of the duration;
        // the evaluation above counted it as linear.
        out.duration_gradient += 2.0 * added / arc_duration;
        out.duration_hessian += 6.0 * added / (arc_duration * arc_duration);
        for (cross, gradient) in out.duration_cross_gradient.iter_mut().zip(&added_gradient) {
            cross.scaled_add(2.0 / arc_duration, gradient);
        }
        out.fluctuation_hessian_physical = third.is_some();
        if !(out.duration_gradient.is_finite() && out.duration_hessian.is_finite())
            || out
                .duration_cross_gradient
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(SaddleError::NonFinite("corrected arc-tail action"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CyclicChain;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn well() -> Array2<f64> {
        array![[2.0, 0.3], [0.3, 5.0]]
    }

    /// `q K q / 2 + s (x^4 + y^4) + c x^2 y`, with or without its Hessian.
    struct Surface {
        products: bool,
        noise: f64,
    }

    const QUARTIC: f64 = 0.7;
    const CUBIC: f64 = -0.4;

    impl PointSurface for Surface {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y) = (q[0], q[1]);
            let linear = well().dot(&q);
            let energy =
                0.5 * q.dot(&linear) + QUARTIC * (x.powi(4) + y.powi(4)) + CUBIC * x * x * y;
            let rough = self.noise * (1e9 * (x + y)).sin();
            Ok((
                energy,
                linear
                    + array![
                        4.0 * QUARTIC * x.powi(3) + 2.0 * CUBIC * x * y + rough,
                        4.0 * QUARTIC * y.powi(3) + CUBIC * x * x
                    ],
            ))
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(self.products.then(|| hessian(&x.to_owned()).dot(&v)))
        }
    }

    const ANALYTIC: Surface = Surface {
        products: true,
        noise: 0.0,
    };

    fn hessian(q: &Array1<f64>) -> Array2<f64> {
        let (x, y) = (q[0], q[1]);
        well()
            + array![
                [12.0 * QUARTIC * x * x + 2.0 * CUBIC * y, 2.0 * CUBIC * x],
                [2.0 * CUBIC * x, 12.0 * QUARTIC * y * y]
            ]
    }

    /// The derivative of the Hessian along `r`.
    fn third(q: &Array1<f64>, r: &Array1<f64>) -> Array2<f64> {
        let coupling = 2.0 * CUBIC * r[0];
        array![
            [24.0 * QUARTIC * q[0] * r[0] + 2.0 * CUBIC * r[1], coupling],
            [coupling, 24.0 * QUARTIC * q[1] * r[1]]
        ]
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
        ArcTailAction::new(well().view(), 6.0, 0.5, vec![0.25, 0.45, 0.3]).unwrap()
    }

    fn corrected(q: &[Array1<f64>], arc: f64, curvature: bool) -> ArcTailEvaluation {
        let action = loop_action();
        let native = evaluate_points(&ANALYTIC, q).unwrap();
        let options = HessianDifferences::default();
        let data = ArcForceGradient::measure(&action, q, &native, arc, &ANALYTIC, &options);
        let data = data.unwrap();
        let hessians: Vec<_> = q.iter().map(hessian).collect();
        let contractions: Vec<_> = q
            .iter()
            .zip(&data.residual_gradients)
            .map(|(q, r)| third(q, r))
            .collect();
        action
            .evaluate_force_gradient(
                q,
                &native,
                arc,
                &data,
                curvature.then_some(hessians.as_slice()),
                curvature.then_some(contractions.as_slice()),
            )
            .unwrap()
    }

    /// The mesh error of the loop of an oscillator of frequency 1.7 measured
    /// against a reference of frequency 1.1, for `count` links over 4.
    fn trace_error(count: usize, corrected: bool) -> f64 {
        let (native, reference) = (array![[1.7 * 1.7]], array![[1.1 * 1.1]]);
        let step = 4.0 / count as f64;
        let link = if corrected {
            reference_force_gradient_quadratic(native.view(), reference.view(), step).unwrap()
        } else {
            let mut link = exact_segment(reference.view(), step).unwrap();
            link.a += &((&native - &reference) * (0.5 * step));
            link
        };
        let links = vec![link; count];
        let chain = CyclicChain::new(&links, None, None).unwrap();
        let exact = -(2.0 * (0.5_f64 * 1.7 * 4.0).sinh()).ln();
        chain.determinant().log_density(1.0).unwrap() - exact
    }

    #[test]
    fn a_corrected_link_has_the_symmetric_part_of_its_hessian() {
        let skew = array![[0.0, 1e-12], [-1e-12, 0.0]];
        let native = well() * 1.5 + skew;
        let link = reference_force_gradient_quadratic(native.view(), well().view(), 0.7).unwrap();
        assert!((&link.a - &link.a.t()).iter().all(|v| v.abs() < 1e-15));
    }

    #[test]
    fn the_correction_raises_the_order_of_the_trace_from_two_to_four() {
        for (corrected, order) in [(false, 2.0), (true, 4.0)] {
            let ratio = trace_error(16, corrected) / trace_error(32, corrected);
            assert!((ratio.log2() - order).abs() < 0.05, "{ratio}");
        }
        assert!(trace_error(16, true).abs() < 0.02 * trace_error(16, false).abs());
    }

    #[test]
    fn the_corrected_action_adds_the_trapezoid_of_the_squared_residual_gradient() {
        let (q, arc) = (nodes(), 1.5);
        let native = evaluate_points(&ANALYTIC, &q).unwrap();
        let plain = loop_action().evaluate(&q, &native, arc, None).unwrap();
        let mut expected = 0.0;
        for (j, share) in loop_action().arc_weights().iter().enumerate() {
            let h: f64 = share * arc;
            for (point, value) in q.iter().zip(&native).skip(j).take(2) {
                let r = &value.gradient - &well().dot(point);
                expected += h.powi(3) * r.dot(&r) / 48.0;
            }
        }
        let found = corrected(&q, arc, false);
        assert!(close(found.action - plain.action, expected, 1e-12));
        assert!(found.fluctuation_segments.is_empty());
    }

    #[test]
    fn the_corrected_derivatives_are_those_of_the_corrected_action() {
        let (q, arc) = (nodes(), 1.5);
        let out = corrected(&q, arc, true);
        assert!(out.fluctuation_hessian_physical);
        let step = 1e-5;
        let moved = |j: usize, c: usize, by: f64| {
            let mut q = q.clone();
            q[j][c] += by;
            corrected(&q, arc, false)
        };
        let chain = CyclicChain::new(&out.fluctuation_segments, None, None).unwrap();
        let kernel = chain.apply(Array2::eye(8).view()).unwrap();
        for j in 0..4 {
            for c in 0..2 {
                let (up, down) = (moved(j, c, step), moved(j, c, -step));
                let slope = (up.action - down.action) / (2.0 * step);
                assert!(close(out.gradient[j][c], slope, 1e-8), "node {j} {c}");
                for i in 0..4 {
                    for b in 0..2 {
                        let entry = (up.gradient[i][b] - down.gradient[i][b]) / (2.0 * step);
                        let found = kernel[(2 * i + b, 2 * j + c)];
                        assert!((found - entry).abs() < 1e-7, "{i} {b} {j} {c}");
                    }
                }
            }
        }
        let step = 1e-4;
        let (up, down) = (
            corrected(&q, arc + step, false),
            corrected(&q, arc - step, false),
        );
        let slope = (up.action - down.action) / (2.0 * step);
        assert!(close(out.duration_gradient, slope, 1e-6));
        let curvature = (up.duration_gradient - down.duration_gradient) / (2.0 * step);
        assert!(close(out.duration_hessian, curvature, 1e-6));
        for j in 0..4 {
            for c in 0..2 {
                let cross = (up.gradient[j][c] - down.gradient[j][c]) / (2.0 * step);
                assert!(close(out.duration_cross_gradient[j][c], cross, 1e-6));
            }
        }
    }

    /// A model adds its derivatives up from terms that are larger than the sum.
    #[test]
    fn a_corrected_arc_has_the_links_of_its_symmetric_derivatives() {
        let (q, arc, action) = (nodes(), 1.5, loop_action());
        let native = evaluate_points(&ANALYTIC, &q).unwrap();
        let options = HessianDifferences::default();
        let data = ArcForceGradient::measure(&action, &q, &native, arc, &ANALYTIC, &options);
        let data = data.unwrap();
        let skew = array![[0.0, 1.0], [-1.0, 0.0]];
        let links = |second: f64, higher: f64| {
            let hessians: Vec<_> = q.iter().map(|q| hessian(q) + &skew * second).collect();
            let along = q.iter().zip(&data.residual_gradients);
            let third: Vec<_> = along.map(|(q, r)| third(q, r) + &skew * higher).collect();
            action
                .evaluate_force_gradient(&q, &native, arc, &data, Some(&hessians), Some(&third))
                .map(|out| out.fluctuation_segments)
        };
        let even = links(0.0, 0.0).unwrap();
        for size in [1e-12, 1e-8] {
            let own = links(size, -size).unwrap();
            for (own, even) in own.iter().zip(&even) {
                assert!((&own.a - &even.a).iter().all(|v| v.abs() < 1e-15));
            }
            assert!(CyclicChain::new(&own, None, None).is_ok(), "{size:e}");
        }
        assert!(matches!(links(1e-3, 0.0), Err(SaddleError::Invalid(_))));
        assert!(matches!(links(0.0, 1e-3), Err(SaddleError::Invalid(_))));
    }

    #[test]
    fn differences_of_the_gradient_replace_missing_products() {
        let (q, arc, action) = (nodes(), 1.5, loop_action());
        let native = evaluate_points(&ANALYTIC, &q).unwrap();
        let options = HessianDifferences::default();
        let measure = |surface: &Surface, options: &HessianDifferences| {
            ArcForceGradient::measure(&action, &q, &native, arc, surface, options)
        };
        let exact = measure(&ANALYTIC, &options).unwrap();
        assert_eq!((exact.hessian_actions, exact.evaluations), (4, 0));
        assert_eq!((exact.batches, exact.force_error), (0, 0.0));
        let smooth = Surface {
            products: false,
            noise: 0.0,
        };
        let found = measure(&smooth, &options).unwrap();
        assert_eq!(found.residual_gradients, exact.residual_gradients);
        assert_eq!((found.hessian_actions, found.evaluations), (8, 16));
        assert_eq!(found.batches, 2);
        assert!(found.force_error <= options.force_tolerance);
        for (found, exact) in found
            .residual_responses
            .iter()
            .zip(&exact.residual_responses)
        {
            assert!((found - exact).iter().all(|v| v.abs() < 1e-8));
        }
        // Noise in the gradient grows as the step shrinks.
        let noisy = Surface {
            products: false,
            noise: 1e-7,
        };
        assert!(measure(&noisy, &options).is_err());
        assert!(measure(&noisy, &options.with_force_tolerance(1e-2)).is_ok());
        for bad in [
            options.with_step(0.0),
            options.with_step(1e-17),
            options.with_refinements(0),
            options.with_force_tolerance(f64::NAN),
        ] {
            assert!(measure(&smooth, &bad).is_err());
            assert!(measure(&ANALYTIC, &bad).is_ok());
        }
    }

    #[test]
    fn a_potential_equal_to_its_reference_has_nothing_to_correct() {
        struct Well;
        impl PointSurface for Well {
            fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                let linear = well().dot(&q);
                Ok((0.5 * q.dot(&linear), linear))
            }
        }
        let (q, action) = (nodes(), loop_action());
        let native = evaluate_points(&Well, &q).unwrap();
        let options = HessianDifferences::default();
        let data = ArcForceGradient::measure(&action, &q, &native, 1.5, &Well, &options).unwrap();
        assert_eq!((data.hessian_actions, data.evaluations), (0, 0));
        assert_eq!(
            action
                .evaluate_force_gradient(&q, &native, 1.5, &data, None, None)
                .unwrap(),
            action.evaluate(&q, &native, 1.5, None).unwrap()
        );
    }

    #[test]
    fn a_correction_is_used_with_its_own_arc_only() {
        let (q, action) = (nodes(), loop_action());
        let native = evaluate_points(&ANALYTIC, &q).unwrap();
        let options = HessianDifferences::default();
        let data = ArcForceGradient::measure(&action, &q, &native, 1.5, &ANALYTIC, &options);
        let data = data.unwrap();
        let evaluate = |q: &[Array1<f64>], native: &[PotentialEvaluation]| {
            action.evaluate_force_gradient(q, native, 1.5, &data, None, None)
        };
        assert!(evaluate(&q, &native).is_ok());
        let mut moved = q.clone();
        moved[1][0] += 1e-9;
        assert!(evaluate(&moved, &native).is_err());
        let mut other = native.clone();
        other[2].gradient[0] += 1e-9;
        assert!(evaluate(&q, &other).is_err());
        let contractions = vec![well(); 4];
        let without_hessians =
            action.evaluate_force_gradient(&q, &native, 1.5, &data, None, Some(&contractions));
        assert!(without_hessians.is_err());
        assert!(reference_force_gradient(array![1.0].view(), array![1.0].view(), 0.0).is_err());
        assert!(
            reference_force_gradient(array![1.0].view(), array![1.0, 0.0].view(), 1.0).is_err()
        );
        assert!(
            reference_force_gradient_quadratic(array![[1.0]].view(), well().view(), 1.0).is_err()
        );
    }
}
