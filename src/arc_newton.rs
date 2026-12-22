//! Newton step of an arc-and-tail loop on its constraint planes.
//!
//! The nodes of a loop, and its arc duration when that is free, are moved
//! together. The fluctuation links of an [`ArcTailEvaluation`] make a cyclic
//! block-tridiagonal matrix, which [`CyclicChain`] solves on the constraint
//! planes in time linear in the number of nodes; the duration is one more row
//! and column, eliminated by its Schur complement.
//!
//! A step of Newton goes to whatever stationary point is near. An instanton
//! has exactly one negative direction on the section transverse to its time
//! translation (Coleman, Phys. Rev. D 15, 2929 (1977),
//! doi:10.1103/PhysRevD.15.2929), and [`index_one_kernel`] shifts a search
//! matrix that has another number until it has that one.
//!
//! [`CyclicChain`]: crate::CyclicChain

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use crate::arc_tail::ArcTailEvaluation;
use crate::cyclic_chain::CyclicChain;
use crate::error::SaddleError;
use crate::gaussian_segment::{GaussianSegment, exceeds, frobenius};

/// Linear conditions `N^T q = target` on the nodes of a loop.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcConstraints {
    normals: Array2<f64>,
    target: Array1<f64>,
}

impl ArcConstraints {
    /// `normals` has one column per condition over all coordinates, node by
    /// node, orthonormal to `1e-10`.
    pub fn new(normals: Array2<f64>, target: Array1<f64>) -> Result<Self, SaddleError> {
        let count = normals.ncols();
        if count == 0 || count > normals.nrows() || target.len() != count {
            return Err(SaddleError::Shape(format!(
                "{} targets for {count} constraints on {} coordinates",
                target.len(),
                normals.nrows()
            )));
        }
        if normals.iter().chain(&target).any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("arc constraints"));
        }
        let defect = normals.t().dot(&normals) - Array2::<f64>::eye(count);
        if exceeds(frobenius(defect.view()), 1e-10) {
            return Err(SaddleError::Invalid(
                "arc constraints must be jointly orthonormal".into(),
            ));
        }
        Ok(Self { normals, target })
    }

    pub fn normals(&self) -> &Array2<f64> {
        &self.normals
    }

    pub fn target(&self) -> &Array1<f64> {
        &self.target
    }

    /// `target - N^T q`: what a step still has to correct.
    pub fn defect(&self, q: &[Array1<f64>]) -> Array1<f64> {
        &self.target - &self.normals.t().dot(&flat(q))
    }

    /// Move `q` onto the planes along their normals.
    pub fn enforce(&self, q: &mut [Array1<f64>]) {
        let shifts = blocks(&self.normals.dot(&self.defect(q)), q.len());
        for (point, shift) in q.iter_mut().zip(&shifts) {
            *point += shift;
        }
    }

    /// The point of the planes closest to the origin, node by node.
    pub(crate) fn origin(&self, nodes: usize) -> Vec<Array1<f64>> {
        blocks(&self.normals.dot(&self.target), nodes)
    }

    /// `v` without its components along the normals.
    pub(crate) fn tangent(&self, v: &[Array1<f64>]) -> Vec<Array1<f64>> {
        let v_flat = flat(v);
        let along = self.normals.dot(&self.normals.t().dot(&v_flat));
        blocks(&(v_flat - along), v.len())
    }
}

/// The coordinates of all nodes in one vector.
pub(crate) fn flat(q: &[Array1<f64>]) -> Array1<f64> {
    q.iter().flatten().copied().collect()
}

/// The inverse of [`flat`].
pub(crate) fn blocks(q: &Array1<f64>, nodes: usize) -> Vec<Array1<f64>> {
    let d = q.len() / nodes;
    (0..nodes)
        .map(|j| q.slice(s![j * d..(j + 1) * d]).to_owned())
        .collect()
}

/// Whether the arc duration is solved for together with the nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ArcDuration {
    /// The duration is stationary too: the energy of the arc matches that of
    /// the tail.
    #[default]
    Free,
    /// The times of the nodes are a fixed quadrature.
    Fixed,
}

/// A joint step of the nodes and the arc duration.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcNewtonStep {
    pub displacement: Vec<Array1<f64>>,
    /// The forces of the constraints at the predicted stationary point.
    pub multipliers: Array1<f64>,
    /// Change of the arc duration; zero when it is fixed.
    pub duration: f64,
    /// Second derivative of the action in the duration with the nodes
    /// relaxed; absent when the duration is fixed.
    pub duration_schur: Option<f64>,
}

/// The step to the stationary point of the quadratic model of `state` on the
/// planes `N^T dq = correction`. `state` needs its fluctuation links.
pub fn arc_newton_step(
    state: &ArcTailEvaluation,
    normals: ArrayView2<'_, f64>,
    correction: ArrayView1<'_, f64>,
    duration: ArcDuration,
) -> Result<ArcNewtonStep, SaddleError> {
    let chain = CyclicChain::new(&state.fluctuation_segments, None, Some(normals))?;
    constrained_step(&chain, state, normals, correction, duration)
}

/// [`arc_newton_step`] with the factored links of `state`, or with those of
/// a shifted search matrix.
pub(crate) fn constrained_step(
    chain: &CyclicChain<'_>,
    state: &ArcTailEvaluation,
    normals: ArrayView2<'_, f64>,
    correction: ArrayView1<'_, f64>,
    duration: ArcDuration,
) -> Result<ArcNewtonStep, SaddleError> {
    let gradient = flat(&state.gradient);
    let cross = flat(&state.duration_cross_gradient);
    let total = normals.nrows();
    if gradient.len() != total || cross.len() != total || correction.len() != normals.ncols() {
        return Err(SaddleError::Shape(format!(
            "arc gradients of {} and {} coordinates and {} corrections for {} constraints on {total}",
            gradient.len(),
            cross.len(),
            correction.len(),
            normals.ncols()
        )));
    }
    let column = |v: &Array1<f64>| v.clone().insert_axis(Axis(1));
    let apply = |v: &Array1<f64>| {
        let product = chain.apply(column(v).view())?;
        Ok::<_, SaddleError>(product.index_axis_move(Axis(1), 0))
    };
    let particular = normals.dot(&correction);
    let source = -&gradient - &apply(&particular)?;
    let free = duration == ArcDuration::Free;
    let mut sources = Array2::zeros((total, 1 + usize::from(free)));
    sources.column_mut(0).assign(&source);
    if free {
        sources.column_mut(1).assign(&cross);
    }
    let solved = chain.solve(sources.view())?;
    let mut step = &particular + &solved.values.column(0);
    let mut multipliers = solved.multipliers.column(0).to_owned();
    let mut change = 0.0;
    let mut duration_schur = None;
    if free {
        let contraction = cross.dot(&solved.values.column(1));
        let schur = state.duration_hessian - contraction;
        let roundoff = 128.0 * f64::EPSILON * (state.duration_hessian.abs() + contraction.abs());
        if !schur.is_finite() || schur.abs() <= roundoff {
            return Err(SaddleError::Solver(
                "the arc duration has no resolved curvature once the nodes relax".into(),
            ));
        }
        change = (-state.duration_gradient - cross.dot(&step)) / schur;
        step.scaled_add(-change, &solved.values.column(1));
        multipliers.scaled_add(-change, &solved.multipliers.column(1));
        duration_schur = Some(schur);
    }
    let along_nodes = apply(&step)? + &cross * change + normals.dot(&multipliers) + &gradient;
    let mut size = gradient.dot(&gradient);
    let mut residual = along_nodes.dot(&along_nodes);
    if free {
        let along_duration =
            cross.dot(&step) + state.duration_hessian * change + state.duration_gradient;
        size += state.duration_gradient.powi(2);
        residual += along_duration.powi(2);
    }
    let equation = residual.sqrt() / size.sqrt().max(1.0);
    let defect = normals.t().dot(&step) - correction;
    let defect = defect.dot(&defect).sqrt();
    if exceeds(equation, 1e-8) || exceeds(defect, 1e-10) {
        return Err(SaddleError::Solver(format!(
            "the arc step misses its equations by {equation:e} and its constraints by {defect:e}"
        )));
    }
    Ok(ArcNewtonStep {
        displacement: blocks(&step, state.gradient.len()),
        multipliers,
        duration: change,
        duration_schur,
    })
}

/// Links whose loop has one negative direction on the constraint planes.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexOneKernel {
    pub segments: Vec<GaussianSegment>,
    /// Multiple of the identity that was added to the loop.
    pub shift: f64,
    /// Factorizations the search for the shift took.
    pub factorizations: usize,
}

/// Shift the loop of `segments` by a multiple of the identity until it has
/// exactly one negative direction on the planes with `normals`.
///
/// The number of negative directions falls as the shift grows, so the shift
/// is bracketed and bisected on that number alone. When the two lowest
/// eigenvalues agree there is no such shift and the result is an error.
pub fn index_one_kernel(
    segments: &[GaussianSegment],
    normals: ArrayView2<'_, f64>,
) -> Result<IndexOneKernel, SaddleError> {
    let largest = |m: &Array2<f64>| m.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let mut scale = segments
        .iter()
        .map(|link| largest(&link.a) + largest(link.right_endpoint()) + 2.0 * largest(&link.l))
        .fold(1.0_f64, f64::max);
    let mut factorizations = 0;
    // The index at a shift, or the kernel when the index is one.
    let mut assess = |shift: f64| -> Result<Result<IndexOneKernel, usize>, SaddleError> {
        let shifted: Vec<_> = segments
            .iter()
            .map(|link| {
                let mut out = link.clone();
                out.right_a = Some(link.right_endpoint().clone());
                out.a.diag_mut().mapv_inplace(|v| v + shift);
                out
            })
            .collect();
        factorizations += 1;
        let inertia = CyclicChain::new(&shifted, None, Some(normals))?
            .determinant()
            .inertia;
        if inertia.zero > 0 {
            return Err(SaddleError::Solver(
                "an eigenvalue of the shifted arc is not resolved from zero".into(),
            ));
        }
        Ok(if inertia.negative == 1 {
            Ok(IndexOneKernel {
                segments: shifted,
                shift,
                factorizations,
            })
        } else {
            Err(inertia.negative)
        })
    };
    let original = match assess(0.0)? {
        Ok(kernel) => return Ok(kernel),
        Err(negative) => negative,
    };
    let rising = original > 1;
    let mut bracket = None;
    for _ in 0..48 {
        let trial = if rising { scale } else { -scale };
        match assess(trial)? {
            Ok(kernel) => return Ok(kernel),
            Err(0) if rising => bracket = Some((0.0, trial)),
            Err(negative) if !rising && negative > 1 => bracket = Some((trial, 0.0)),
            Err(_) => {
                scale *= 2.0;
                continue;
            }
        }
        break;
    }
    let Some((mut low, mut high)) = bracket else {
        return Err(SaddleError::Solver(
            "no shift of the arc brackets one negative direction".into(),
        ));
    };
    for _ in 0..80 {
        let mut middle = low + 0.5 * (high - low);
        if middle == low || middle == high {
            break;
        }
        let found = match assess(middle) {
            Err(error) => {
                // The shift met an eigenvalue: look just above it.
                let offset = 256.0 * f64::EPSILON * scale.max(middle.abs());
                middle += offset;
                if middle >= high {
                    return Err(error);
                }
                assess(middle)?
            }
            Ok(found) => found,
        };
        match found {
            Ok(kernel) => return Ok(kernel),
            Err(0) => high = middle,
            Err(_) => low = middle,
        }
    }
    Err(SaddleError::Solver(
        "the two lowest directions of the arc are not resolved from each other".into(),
    ))
}

impl ArcTailEvaluation {
    /// Change of the action for a `displacement` of the nodes at fixed
    /// duration, to second order. Needs the fluctuation links.
    pub fn quadratic_change(&self, displacement: &[Array1<f64>]) -> Result<f64, SaddleError> {
        let n = displacement.len();
        if self.fluctuation_segments.len() != n
            || self.gradient.len() != n
            || displacement
                .iter()
                .zip(&self.gradient)
                .any(|(a, b)| a.len() != b.len())
        {
            return Err(SaddleError::Shape(format!(
                "a displacement of {n} nodes for {} links",
                self.fluctuation_segments.len()
            )));
        }
        let mut change = 0.0;
        for (j, link) in self.fluctuation_segments.iter().enumerate() {
            let (left, right) = (&displacement[j], &displacement[(j + 1) % n]);
            change += self.gradient[j].dot(left)
                + 0.5 * left.dot(&link.a.dot(left))
                + 0.5 * right.dot(&link.right_endpoint().dot(right))
                - left.dot(&link.l.dot(right));
        }
        Ok(change)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arc_tail::ArcTailAction;
    use crate::exact_eigh;
    use crate::harmonic_reference::PotentialEvaluation;
    use ndarray::array;

    fn well() -> Array2<f64> {
        array![[2.0, 0.3], [0.3, 5.0]]
    }

    fn hessian(q: &Array1<f64>) -> Array2<f64> {
        well() + Array2::from_diag(&q.mapv(|v| -9.0 * v * v))
    }

    /// A loop with its quadratic in the well minus `3 (x^4 + y^4) / 4`.
    fn state() -> (Vec<Array1<f64>>, ArcTailEvaluation) {
        let q = vec![
            array![0.2, -0.1],
            array![0.5, 0.1],
            array![0.9, 0.3],
            array![0.1, 0.2],
        ];
        let native: Vec<_> = q
            .iter()
            .map(|q| {
                let linear = well().dot(q);
                PotentialEvaluation {
                    energy: 0.5 * q.dot(&linear) - 0.75 * q.mapv(|v| v.powi(4)).sum(),
                    gradient: linear - q.mapv(|v| 3.0 * v.powi(3)),
                }
            })
            .collect();
        let hessians: Vec<_> = q.iter().map(hessian).collect();
        let action = ArcTailAction::new(well().view(), 6.0, 0.5, vec![0.25, 0.45, 0.3]).unwrap();
        let state = action.evaluate(&q, &native, 1.5, Some(&hessians)).unwrap();
        (q, state)
    }

    /// Two orthonormal conditions, the first on the end nodes.
    fn constraints(target: Array1<f64>) -> ArcConstraints {
        let mut normals = Array2::zeros((8, 2));
        normals[(0, 0)] = 0.6;
        normals[(6, 0)] = 0.8;
        normals[(3, 1)] = 1.0;
        ArcConstraints::new(normals, target).unwrap()
    }

    /// The bordered matrix of the step, written out: nodes, then the
    /// duration when it is free, then the constraints.
    fn dense(state: &ArcTailEvaluation, normals: &Array2<f64>, free: bool) -> Array2<f64> {
        let chain = CyclicChain::new(&state.fluctuation_segments, None, None).unwrap();
        let kernel = chain.apply(Array2::eye(8).view()).unwrap();
        let first = 8 + usize::from(free);
        let mut out = Array2::zeros((first + 2, first + 2));
        out.slice_mut(s![..8, ..8]).assign(&kernel);
        out.slice_mut(s![..8, first..]).assign(normals);
        out.slice_mut(s![first.., ..8]).assign(&normals.t());
        if free {
            let cross = flat(&state.duration_cross_gradient);
            out.slice_mut(s![..8, 8]).assign(&cross);
            out.slice_mut(s![8, ..8]).assign(&cross);
            out[(8, 8)] = state.duration_hessian;
        }
        out
    }

    #[test]
    fn a_step_solves_the_bordered_equations_written_out() {
        let (q, state) = state();
        let planes = constraints(array![0.1, 0.15]);
        let correction = planes.defect(&q);
        for (free, duration) in [(true, ArcDuration::Free), (false, ArcDuration::Fixed)] {
            let normals = planes.normals();
            let step =
                arc_newton_step(&state, normals.view(), correction.view(), duration).unwrap();
            let mut solution = flat(&step.displacement).to_vec();
            let mut right = (-flat(&state.gradient)).to_vec();
            if free {
                solution.push(step.duration);
                right.push(-state.duration_gradient);
            } else {
                assert_eq!((step.duration, step.duration_schur), (0.0, None));
            }
            solution.extend(&step.multipliers);
            right.extend(&correction);
            let matrix = dense(&state, normals, free);
            let left = matrix.dot(&Array1::from(solution));
            for (a, b) in left.iter().zip(&right) {
                assert!((a - b).abs() < 1e-12, "{a} {b}");
            }
            if let Some(schur) = step.duration_schur {
                // det(with duration) / det(without) is the Schur complement.
                let log_det = |free| {
                    let (values, _) = exact_eigh(dense(&state, normals, free).view()).unwrap();
                    let sign = values.iter().map(|v| v.signum()).product::<f64>();
                    (sign, values.iter().map(|v| v.abs().ln()).sum::<f64>())
                };
                let ((with, log_with), (without, log_without)) = (log_det(true), log_det(false));
                let ratio = with * without * (log_with - log_without).exp();
                assert!((schur / ratio - 1.0).abs() < 1e-11, "{schur} {ratio}");
            }
        }
    }

    #[test]
    fn the_constraint_planes_are_met_and_split_off() {
        let (mut q, state) = state();
        let planes = constraints(array![0.1, 0.15]);
        planes.enforce(&mut q);
        assert!(planes.defect(&q).iter().all(|v| v.abs() < 1e-15));
        let origin = planes.origin(4);
        assert!(planes.defect(&origin).iter().all(|v| v.abs() < 1e-15));
        assert!((flat(&origin).dot(&flat(&origin)) - 0.01 - 0.0225).abs() < 1e-15);
        let tangent = flat(&planes.tangent(&state.gradient));
        assert!(
            planes
                .normals()
                .t()
                .dot(&tangent)
                .iter()
                .all(|v| v.abs() < 1e-14)
        );
        assert!((tangent.dot(&(flat(&state.gradient) - &tangent))).abs() < 1e-13);
        for (normals, target) in [
            (Array2::zeros((8, 0)), array![]),
            (Array2::zeros((8, 1)), array![0.0]),
            (Array2::eye(8), array![0.0]),
            (Array2::from_elem((1, 1), f64::NAN), array![0.0]),
        ] {
            assert!(ArcConstraints::new(normals, target).is_err());
        }
    }

    #[test]
    fn the_quadratic_change_is_the_second_order_of_the_action() {
        let (_, state) = state();
        let displacement: Vec<_> = (0..4)
            .map(|j| array![0.01 * f64::from(j), -0.02 + 0.01 * f64::from(j * j)])
            .collect();
        let chain = CyclicChain::new(&state.fluctuation_segments, None, None).unwrap();
        let x = flat(&displacement);
        let kx = chain.apply(x.view().insert_axis(Axis(1))).unwrap();
        let expected = flat(&state.gradient).dot(&x) + 0.5 * x.dot(&kx.column(0));
        let found = state.quadratic_change(&displacement).unwrap();
        assert!((found - expected).abs() < 1e-15);
        assert!(state.quadratic_change(&displacement[..3]).is_err());
    }

    /// Diagonal loop of one coordinate per node with the given eigenvalues.
    fn uncoupled(values: &[f64]) -> Vec<GaussianSegment> {
        let link = |&a: &f64| GaussianSegment {
            a: array![[a]],
            l: array![[1e-9]],
            log_det_l: 1e-9_f64.ln(),
            duration: 1.0,
            minimum_caustic_distance: f64::INFINITY,
            right_a: Some(array![[0.0]]),
        };
        values.iter().map(link).collect()
    }

    #[test]
    fn a_shift_leaves_one_negative_direction() {
        // The last node is held, so its eigenvalue does not count.
        let mut normal = Array2::zeros((5, 1));
        normal[(4, 0)] = 1.0;
        let kernel = |values: &[f64]| index_one_kernel(&uncoupled(values), normal.view());
        let already = kernel(&[-1.0, 2.0, 3.0, 4.0, -9.0]).unwrap();
        assert_eq!((already.shift, already.factorizations), (0.0, 1));
        for values in [
            [-3.0, -1.0, -0.5, 2.0, -9.0],
            [5.0, 0.7, 2.0, 1.0, -9.0],
            [-3.0, -2.999, 4.0, 5.0, 1.0],
        ] {
            let found = kernel(&values).unwrap();
            let mut free = values[..4].to_vec();
            free.sort_by(f64::total_cmp);
            assert!(found.shift > -free[1] - 1e-8 && found.shift < -free[0] + 1e-8);
            let chain = CyclicChain::new(&found.segments, None, Some(normal.view())).unwrap();
            assert_eq!(chain.determinant().inertia.negative, 1);
            for (link, value) in found.segments.iter().zip(&values) {
                assert_eq!(link.a[(0, 0)], value + found.shift);
                assert_eq!(link.right_endpoint()[(0, 0)], 0.0);
            }
        }
        // Two lowest directions that agree to every digit: their nodes couple
        // through a third one only, by 1e-18 / 4.
        assert!(kernel(&[-3.0, 1.0, -3.0, 2.0, 1.0]).is_err());
    }
}
