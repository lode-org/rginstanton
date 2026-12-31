//! Gaussian fluctuations of a loop as a low-rank change of a harmonic loop.
//!
//! Where the potential differs from its well only at some nodes and along
//! some directions, the fluctuation operator of a thermal loop is
//!
//! ```text
//! K = K_0 + sum_j s_j u_j u_j^T
//! ```
//!
//! with `K_0` the operator of the same links when the potential is the well
//! itself. The inverse of `K_0` is known for each normal mode of the well,
//! so `det K / det K_0`, the signs of the spectrum and the inverse of `K` all
//! follow from one symmetric matrix with a row for every change and every
//! constraint. For the determinant and the inverse of such a change see
//! Hager (SIAM Rev. 31, 221 (1989), doi:10.1137/1031049), for the signs
//! Haynsworth (Linear Algebra Appl. 1, 73 (1968),
//! doi:10.1016/0024-3795(68)90050-5). Normal modes that no change touches
//! never enter a factorization, however many there are.
//!
//! [`CyclicChain`](crate::CyclicChain) factors the same operator from its
//! links. That is linear in the nodes and cubic in the coordinates of one
//! node, and the better choice when every node has a full Hessian; the cost
//! here is cubic in the number of changes and constraints.
//!
//! # Examples
//!
//! One change of strength `s` on an oscillator of frequency `w`:
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{HarmonicLoop, HarmonicPathCorrection, PointCurvature, SaddleError};
//!
//! let (w, period, s) = (2.0_f64, 3.0, 0.7);
//! let well = HarmonicLoop::new(array![[w * w]].view(), period, vec![0.0])?;
//! let change = PointCurvature { node: 0, direction: array![1.0], strength: s };
//! let loops = HarmonicPathCorrection::new(&well, &[change], None)?;
//! let covariance = 0.5 / (w * (0.5 * w * period).tanh());
//! let ratio = loops.log_abs_determinant_ratio().unwrap();
//! assert!((ratio - (1.0 + s * covariance).ln()).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rgsafemath_core::exact_sum_f64;
use rgsafemath_core::ndarray_ext::gemm_dot2_nd;

use crate::arc_tail::{ArcQuadrature, ArcTailAction};
use crate::cyclic_chain::require_normals;
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{NormalModes, frobenius, symmetrized};
use crate::segment_chain::{Inertia, Pivot, require_reduced_planck};

/// An eigenvalue of the scaled response below this share of the largest one
/// is unresolved. Its rows are scaled to order one, so rounding leaves an
/// error of about its size times the machine epsilon.
const UNRESOLVED: f64 = 1e-12;

/// A change `strength * direction direction^T` of the operator at one node.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCurvature {
    pub node: usize,
    /// Mass-weighted, in the coordinates of the well curvature.
    pub direction: Array1<f64>,
    /// Curvature times the imaginary time the node stands for.
    pub strength: f64,
}

/// Covariance between the nodes of a harmonic loop.
#[derive(Debug, Clone)]
enum LoopCovariance {
    /// The propagator of each oscillator between the times of the nodes.
    Exact { period: f64, times: Vec<f64> },
    /// One matrix over the nodes for each normal mode.
    Nodal(Vec<Array2<f64>>),
}

/// The loop of a well alone, by its covariance in units of `hbar`.
#[derive(Debug, Clone)]
pub struct HarmonicLoop {
    well: NormalModes,
    nodes: usize,
    covariance: LoopCovariance,
}

impl HarmonicLoop {
    /// The loop of duration `period` through nodes at `times`, increasing
    /// and in `[0, period)`, joined by exact bridges of the positive
    /// mass-weighted curvature `well`.
    pub fn new(
        well: ArrayView2<'_, f64>,
        period: f64,
        times: Vec<f64>,
    ) -> Result<Self, SaddleError> {
        let well = NormalModes::new(well, "well curvature")?;
        if !(period > 0.0 && period.is_finite()) {
            return Err(SaddleError::Invalid(
                "the period of a harmonic loop must be positive and finite".into(),
            ));
        }
        if times.is_empty()
            || times.iter().any(|t| !(0.0..period).contains(t))
            || times.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(SaddleError::Invalid(
                "the nodes of a harmonic loop need increasing times inside one period".into(),
            ));
        }
        Ok(Self {
            well,
            nodes: times.len(),
            covariance: LoopCovariance::Exact { period, times },
        })
    }

    /// Covariance of normal mode `k` between the nodes `i` and `j`.
    fn between(&self, k: usize, i: usize, j: usize) -> f64 {
        match &self.covariance {
            LoopCovariance::Nodal(modes) => modes[k][(i, j)],
            LoopCovariance::Exact { period, times } => {
                let w = self.well.frequencies[k];
                let apart = (times[i] - times[j]).abs();
                0.5 / w
                    * (rgsafemath_core::exp_certified(-w * apart)
                        + rgsafemath_core::exp_certified(-w * (period - apart)))
                    / -rgsafemath_core::expm1_certified(-w * period)
            }
        }
    }

    /// `K_0^{-1}` on columns over the nodes in the normal modes of the well.
    fn respond(&self, columns: ArrayView2<'_, f64>) -> Array2<f64> {
        let d = self.well.frequencies.len();
        let mut out = Array2::<f64>::zeros(columns.dim());
        if out.is_empty() {
            return out;
        }
        for k in 0..d {
            for i in 0..self.nodes {
                let mut row = out.row_mut(i * d + k);
                for j in 0..self.nodes {
                    row.scaled_add(self.between(k, i, j), &columns.row(j * d + k));
                }
            }
        }
        out
    }
}

impl ArcTailAction {
    /// The loop of this arc and its tail when the potential is the well
    /// itself: the reference of [`HarmonicPathCorrection`] for an arc of
    /// `quadrature` that takes `arc_duration`.
    pub fn harmonic_loop(
        &self,
        quadrature: ArcQuadrature,
        arc_duration: f64,
    ) -> Result<HarmonicLoop, SaddleError> {
        self.require_arc(arc_duration)?;
        let covariance = match quadrature {
            ArcQuadrature::Positive => {
                LoopCovariance::Nodal(self.reference_modal_green(arc_duration)?)
            }
            ArcQuadrature::Residual => {
                let mut times = vec![0.0];
                for weight in self.arc_weights() {
                    times.push(times[times.len() - 1] + weight * arc_duration);
                }
                LoopCovariance::Exact {
                    period: self.period(),
                    times,
                }
            }
        };
        Ok(HarmonicLoop {
            well: self.modes().clone(),
            nodes: self.arc_weights().len() + 1,
            covariance,
        })
    }

    /// What the Hessians of the potential at the nodes add to the well: the
    /// eigenpairs of `w_j (H_j - K)` with `w_j` the trapezoid weight of node
    /// `j` and `H_j` the symmetric part of its Hessian. An eigenvalue inside
    /// the rounding error of that subtraction is left out.
    pub fn curvature_changes(
        &self,
        arc_duration: f64,
        hessians: &[Array2<f64>],
    ) -> Result<Vec<PointCurvature>, SaddleError> {
        self.require_arc(arc_duration)?;
        let weights = self.nodal_weights(arc_duration);
        let well = self.well_curvature();
        if hessians.len() != weights.len() {
            return Err(SaddleError::Shape(format!(
                "{} Hessians for an arc of {} nodes",
                hessians.len(),
                weights.len()
            )));
        }
        let hessians = self.symmetric_hessians(hessians, "arc Hessian")?;
        let mut changes = Vec::new();
        for (node, (hessian, &weight)) in hessians.iter().zip(&weights).enumerate() {
            let difference = symmetrized((hessian - well).view()) * weight;
            let terms = (hessian.mapv(f64::abs) + well.mapv(f64::abs)) * weight;
            let size = well.nrows() as f64 * frobenius(difference.view());
            let (values, vectors) = exact_eigh(difference.view())?;
            for (&strength, direction) in values.iter().zip(vectors.columns()) {
                let reach = direction.mapv(f64::abs);
                let rounding = 32.0 * f64::EPSILON * (reach.dot(&terms.dot(&reach)) + size);
                if strength.abs() > rounding {
                    changes.push(PointCurvature {
                        node,
                        direction: direction.to_owned(),
                        strength,
                    });
                }
            }
        }
        Ok(changes)
    }
}

/// The fluctuations of a harmonic loop after changes of its curvature.
#[derive(Debug, Clone)]
pub struct HarmonicPathCorrection<'a> {
    reference: &'a HarmonicLoop,
    nodes: Vec<usize>,
    signs: Array1<f64>,
    /// `sqrt|s_j| u_j` in the normal modes, one change per column.
    directions: Array2<f64>,
    /// The constraints in the normal modes, and `K_0^{-1}` on them.
    normals: Array2<f64>,
    carried: Array2<f64>,
    /// `K_0^{-1}` between the changes, between changes and constraints, and
    /// between the constraints.
    gram: Array2<f64>,
    cross: Array2<f64>,
    constraint: Array2<f64>,
    /// `P = [[gram + signs, cross], [cross^T, constraint]]` as
    /// `P^{-1} = vectors diag(values)^{-1} vectors^T`.
    vectors: Array2<f64>,
    values: Array1<f64>,
    log_ratio: Option<f64>,
    inertia: Inertia,
}

impl<'a> HarmonicPathCorrection<'a> {
    /// The loop `reference` with `changes` of its curvature, on the planes
    /// orthogonal to `normals`: one constraint per column over all nodes,
    /// jointly orthonormal to `1e-10`.
    pub fn new(
        reference: &'a HarmonicLoop,
        changes: &[PointCurvature],
        normals: Option<ArrayView2<'_, f64>>,
    ) -> Result<Self, SaddleError> {
        let modes = &reference.well.vectors;
        let d = modes.nrows();
        let total = reference.nodes * d;
        let mut normals = require_normals(normals, total)?;
        let c = normals.ncols();
        let (mut nodes, mut signs, mut columns) = (Vec::new(), Vec::new(), Vec::new());
        for change in changes {
            if change.node >= reference.nodes || change.direction.len() != d {
                return Err(SaddleError::Shape(format!(
                    "a curvature of {} coordinates at node {} does not fit {} nodes of {d}",
                    change.direction.len(),
                    change.node,
                    reference.nodes
                )));
            }
            if !change.strength.is_finite() || change.direction.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("point curvature"));
            }
            if change.strength == 0.0 {
                continue;
            }
            if change.direction.iter().all(|&v| v == 0.0) {
                return Err(SaddleError::Invalid(
                    "a change of the curvature needs a direction".into(),
                ));
            }
            nodes.push(change.node);
            signs.push(change.strength.signum());
            columns.push(modes.t().dot(&change.direction) * change.strength.abs().sqrt());
        }
        let r = nodes.len();
        let directions = Array2::from_shape_fn((d, r), |(k, j)| columns[j][k]);
        if c > 0 {
            for node in 0..reference.nodes {
                let mut block = normals.slice_mut(s![node * d..(node + 1) * d, ..]);
                let turned = gemm_dot2_nd(modes.t(), block.view());
                block.assign(&turned);
            }
        }
        let carried = reference.respond(normals.view());
        let gram = Array2::from_shape_fn((r, r), |(i, j)| {
            (0..d)
                .map(|k| {
                    directions[(k, i)]
                        * directions[(k, j)]
                        * reference.between(k, nodes[i], nodes[j])
                })
                .sum::<f64>()
        });
        let cross = Array2::from_shape_fn((r, c), |(i, j)| {
            (0..d)
                .map(|k| directions[(k, i)] * carried[(nodes[i] * d + k, j)])
                .sum::<f64>()
        });
        let constraint = if c == 0 {
            Array2::zeros((0, 0))
        } else {
            symmetrized(gemm_dot2_nd(normals.t(), carried.view()).view())
        };
        let size = r + c;
        let mut response = Array2::<f64>::zeros((size, size));
        response.slice_mut(s![..r, ..r]).assign(&gram);
        response.slice_mut(s![..r, r..]).assign(&cross);
        response.slice_mut(s![r.., ..r]).assign(&cross.t());
        response.slice_mut(s![r.., r..]).assign(&constraint);
        // A row is measured by the sizes of its terms: a change that almost
        // cancels its reference has a small diagonal, and must look small.
        let mut rows = response.diag().to_owned();
        for (j, sign) in signs.iter().enumerate() {
            rows[j] += 1.0;
            response[(j, j)] += sign;
        }
        if rows.iter().any(|v| !(*v > 0.0 && v.is_finite()))
            || response.iter().any(|v| !v.is_finite())
        {
            return Err(SaddleError::NonFinite("response of the harmonic loop"));
        }
        let mut logarithms: Vec<f64> = rows
            .iter()
            .map(|v| rgsafemath_core::ln_certified(*v))
            .collect();
        let scales = rows.mapv(|v| v.sqrt().recip());
        for ((i, j), value) in response.indexed_iter_mut() {
            *value *= scales[i] * scales[j];
        }
        let (values, mut vectors) = if size == 0 {
            (Array1::zeros(0), Array2::zeros((0, 0)))
        } else {
            exact_eigh(response.view())?
        };
        for (mut row, scale) in vectors.rows_mut().into_iter().zip(&scales) {
            row *= *scale;
        }
        let largest = values.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
        let (mut below, mut unresolved) = (0, 0);
        for &value in &values {
            if !value.is_finite() {
                return Err(SaddleError::NonFinite("spectrum of the changed loop"));
            }
            if value.abs() <= UNRESOLVED * largest {
                unresolved += 1;
                continue;
            }
            below += usize::from(value < 0.0);
            logarithms.push(rgsafemath_core::ln_certified(value.abs()));
        }
        // Each lowering change brings one negative direction to the response
        // that the loop does not have; what is missing went to the loop.
        let lowering = signs.iter().filter(|&&s| s < 0.0).count();
        let negative = lowering.checked_sub(below + unresolved);
        let positive = negative.and_then(|n| (total - c).checked_sub(n + unresolved));
        let (Some(negative), Some(positive)) = (negative, positive) else {
            return Err(SaddleError::Solver(
                "the response of the changed loop has more directions than the loop".into(),
            ));
        };
        Ok(Self {
            reference,
            nodes,
            signs: Array1::from(signs),
            directions,
            normals,
            carried,
            gram,
            cross,
            constraint,
            vectors,
            values,
            log_ratio: (unresolved == 0).then(|| exact_sum_f64(&logarithms)),
            inertia: Inertia {
                positive,
                negative,
                zero: unresolved,
            },
        })
    }

    /// Signs of the spectrum on the constraint planes. `zero` counts
    /// directions lost in the rounding of a cancellation.
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// `log |det K|` on the constraint planes less `log det K_0` without
    /// constraints; absent when a direction is unresolved.
    pub fn log_abs_determinant_ratio(&self) -> Option<f64> {
        self.log_ratio
    }

    fn require_resolved(&self) -> Result<(), SaddleError> {
        if self.inertia.zero == 0 {
            Ok(())
        } else {
            Err(SaddleError::Solver(
                "the changed loop is singular or unresolved".into(),
            ))
        }
    }

    /// The diagonal block of `K^{-1}` at `node` on the constraint planes. An
    /// indefinite loop keeps its signs: the block is a response, not a
    /// covariance.
    pub fn inverse_diagonal_block(&self, node: usize) -> Result<Array2<f64>, SaddleError> {
        let modes = &self.reference.well.vectors;
        let d = modes.nrows();
        if node >= self.reference.nodes {
            return Err(SaddleError::Shape(format!(
                "node {node} is outside a loop of {}",
                self.reference.nodes
            )));
        }
        self.require_resolved()?;
        let own = Array1::from_shape_fn(d, |k| self.reference.between(k, node, node));
        let mut block = Array2::from_diag(&own);
        let (r, c) = self.cross.dim();
        if r + c > 0 {
            let mut reach = Array2::<f64>::zeros((d, r + c));
            for ((k, j), value) in reach.slice_mut(s![.., ..r]).indexed_iter_mut() {
                *value = self.directions[(k, j)] * self.reference.between(k, node, self.nodes[j]);
            }
            reach
                .slice_mut(s![.., r..])
                .assign(&self.carried.slice(s![node * d..(node + 1) * d, ..]));
            let projected = gemm_dot2_nd(reach.view(), self.vectors.view());
            let weighted = &projected / &self.values;
            block -= &gemm_dot2_nd(weighted.view(), projected.t());
        }
        let turned = gemm_dot2_nd(modes.view(), block.view());
        Ok(symmetrized(gemm_dot2_nd(turned.view(), modes.t()).view()))
    }

    /// Covariance of the coordinates of `node` under the Gaussian of a
    /// positive loop, `hbar` times [`Self::inverse_diagonal_block`].
    pub fn covariance(&self, node: usize, reduced_planck: f64) -> Result<Array2<f64>, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        if !self.inertia.is_positive() {
            return Err(SaddleError::Invalid(
                "a covariance needs a loop without unstable or unresolved directions".into(),
            ));
        }
        Ok(self.inverse_diagonal_block(node)? * reduced_planck)
    }

    /// Unit normal of the plane that removes the one unstable direction of
    /// a saddle.
    ///
    /// For an unstable direction `v` of the constrained loop this is `K v`
    /// within the constraint planes. The loops with `(K v)^T dq = 0` hold
    /// every direction conjugate to `v`, so `K` is positive on them. It is a
    /// dividing surface through the saddle, which is not the plane orthogonal
    /// to the lowest eigenvector.
    pub fn stable_section_normal(&self) -> Result<Array1<f64>, SaddleError> {
        self.require_resolved()?;
        if self.inertia.negative != 1 {
            return Err(SaddleError::Invalid(format!(
                "a dividing section needs one unstable direction, the loop has {}",
                self.inertia.negative
            )));
        }
        let (r, c) = self.cross.dim();
        // The unstable direction lies in K_0^{-1} U a on the planes, where
        // the quadratic form of K is a^T (R + R S R) a with R the Gram matrix
        // left by the constraints.
        let mut restricted = self.gram.clone();
        let mut terms = frobenius(self.gram.view());
        if c > 0 {
            let (eigenvalues, eigenvectors) = exact_eigh(self.constraint.view())?;
            if eigenvalues.iter().any(|&v| v <= 0.0) {
                return Err(SaddleError::Solver(
                    "the harmonic loop does not resolve its constraints".into(),
                ));
            }
            let pivot = Pivot {
                eigenvectors,
                eigenvalues,
            };
            let solved = pivot.solve(&self.cross.t().to_owned());
            let projected = gemm_dot2_nd(self.cross.view(), solved.view());
            terms += frobenius(projected.view());
            restricted -= &projected;
        }
        let restricted = symmetrized(restricted.view());
        let (values, vectors) = exact_eigh(restricted.view())?;
        let rounding = 64.0 * f64::EPSILON * terms;
        if values.iter().any(|&v| v < -rounding) {
            return Err(SaddleError::Solver(
                "the harmonic loop is not positive on its constraint planes".into(),
            ));
        }
        let kept: Vec<usize> = (0..r).filter(|&j| values[j] > rounding).collect();
        let basis = vectors.select(Axis(1), &kept);
        let roots = values.select(Axis(0), &kept).mapv(f64::sqrt);
        let signed = &basis * &self.signs.view().insert_axis(Axis(1));
        let mut reduced = gemm_dot2_nd(basis.t(), signed.view());
        for ((i, j), value) in reduced.indexed_iter_mut() {
            *value *= roots[i] * roots[j];
            *value += f64::from(i == j);
        }
        let (slopes, shapes) = exact_eigh(symmetrized(reduced.view()).view())?;
        if slopes.iter().filter(|&&v| v < 0.0).count() != 1 {
            return Err(SaddleError::Solver(
                "the unstable direction of the changed loop is unresolved".into(),
            ));
        }
        let along = basis.dot(&(&shapes.column(0) / &roots));
        let force = &along + &(&self.signs * &restricted.dot(&along));
        let modes = &self.reference.well.vectors;
        let d = modes.nrows();
        let mut normal = Array1::<f64>::zeros(self.normals.nrows());
        for (j, &node) in self.nodes.iter().enumerate() {
            normal
                .slice_mut(s![node * d..(node + 1) * d])
                .scaled_add(force[j], &self.directions.column(j));
        }
        if c > 0 {
            normal -= &self.normals.dot(&self.normals.t().dot(&normal));
        }
        let norm = normal.dot(&normal).sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(SaddleError::Solver(
                "the dividing section of the changed loop is unresolved".into(),
            ));
        }
        for node in 0..self.reference.nodes {
            let mut block = normal.slice_mut(s![node * d..(node + 1) * d]);
            let turned = modes.dot(&block) / norm;
            block.assign(&turned);
        }
        Ok(normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_segment::{GaussianSegment, exact_segment, from_modes};
    use crate::{CyclicChain, PotentialEvaluation};
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
    }

    fn change(node: usize, direction: [f64; 3], strength: f64) -> PointCurvature {
        PointCurvature {
            node,
            direction: Array1::from(direction.to_vec()),
            strength,
        }
    }

    /// A well of three rotated modes.
    fn well() -> Array2<f64> {
        let (a, b) = (0.4_f64, -0.9_f64);
        let first = array![
            [a.cos(), -a.sin(), 0.0],
            [a.sin(), a.cos(), 0.0],
            [0.0, 0.0, 1.0]
        ];
        let second = array![
            [1.0, 0.0, 0.0],
            [0.0, b.cos(), -b.sin()],
            [0.0, b.sin(), b.cos()]
        ];
        let turned = from_modes(&first.dot(&second), &array![0.49, 1.96, 4.84]);
        symmetrized(turned.view())
    }

    const TIMES: [f64; 4] = [0.0, 0.2, 0.9, 1.7];

    /// The links of the loop with the changes on their left nodes.
    fn links(period: f64, changes: &[PointCurvature]) -> Vec<GaussianSegment> {
        (0..4)
            .map(|j| {
                let end = if j == 3 { period } else { TIMES[j + 1] };
                let bridge = exact_segment(well().view(), end - TIMES[j]).unwrap();
                let mut left = bridge.a.clone();
                for change in changes.iter().filter(|change| change.node == j) {
                    let u = change.direction.view();
                    let outer = u.insert_axis(Axis(1)).dot(&u.insert_axis(Axis(0)));
                    left.scaled_add(change.strength, &outer);
                }
                GaussianSegment {
                    a: left,
                    right_a: Some(bridge.a.clone()),
                    ..bridge
                }
            })
            .collect()
    }

    fn normals(count: usize) -> Array2<f64> {
        let mut raw =
            Array2::from_shape_fn((12, count), |(i, j)| (1.3 * i as f64 + j as f64).cos());
        for j in 0..count {
            for i in 0..j {
                let overlap = raw.column(i).dot(&raw.column(j));
                let previous = raw.column(i).to_owned();
                raw.column_mut(j).scaled_add(-overlap, &previous);
            }
            let norm = raw.column(j).dot(&raw.column(j)).sqrt();
            raw.column_mut(j).mapv_inplace(|v| v / norm);
        }
        raw
    }

    #[test]
    fn one_change_of_one_oscillator_has_its_closed_determinant() {
        let (w, period) = (1.7_f64, 2.3);
        let reference = HarmonicLoop::new(array![[w * w]].view(), period, vec![0.4]).unwrap();
        let green = 0.5 / (w * (0.5 * w * period).tanh());
        let correct = |strength: f64| {
            let change = PointCurvature {
                node: 0,
                direction: array![1.0],
                strength,
            };
            let loops = HarmonicPathCorrection::new(&reference, &[change], None).unwrap();
            (loops.inertia(), loops.log_abs_determinant_ratio(), loops)
        };
        for strength in [2.5, 1e-9, -0.3, -20.0] {
            let factor = 1.0 + strength * green;
            let (inertia, ratio, loops) = correct(strength);
            assert_eq!(inertia.negative, usize::from(factor < 0.0));
            assert_eq!(inertia.positive, usize::from(factor > 0.0));
            assert!(close(ratio.unwrap(), factor.abs().ln(), 1e-14));
            let block = loops.inverse_diagonal_block(0).unwrap();
            assert!(close(block[(0, 0)], green / factor, 1e-13), "{strength}");
        }
        let (inertia, ratio, loops) = correct(-1.0 / green);
        assert_eq!((inertia.zero, ratio), (1, None));
        assert!(loops.inverse_diagonal_block(0).is_err());
        assert!(loops.stable_section_normal().is_err());
        // With its only coordinate held, the loop leaves the inverse of the
        // covariance as the density of that coordinate.
        for stiff in [w, 1e12] {
            let reference =
                HarmonicLoop::new(array![[stiff * stiff]].view(), period, vec![0.0]).unwrap();
            let held =
                HarmonicPathCorrection::new(&reference, &[], Some(array![[1.0]].view())).unwrap();
            let green = 0.5 / (stiff * (0.5 * stiff * period).tanh());
            assert_eq!(held.inertia(), Inertia::default());
            assert!(close(
                held.log_abs_determinant_ratio().unwrap(),
                green.ln(),
                1e-14
            ));
        }
    }

    #[test]
    fn it_agrees_with_the_factored_chain_of_links() {
        let (a, b) = ([0.3, 0.4, -0.2], [1.0, -0.3, 0.2]);
        let stable = vec![change(1, a, -0.03), change(2, b, 0.12), change(2, a, 0.01)];
        let mut saddle = stable.clone();
        saddle[0].strength = -9.0;
        for period in [2.0, 8.0, 150.0] {
            let reference = HarmonicLoop::new(well().view(), period, TIMES.to_vec()).unwrap();
            let plain = links(period, &[]);
            let base = CyclicChain::new(&plain, None, None).unwrap();
            for (changes, unstable) in [(&stable, 0), (&saddle, 1)] {
                let changed = links(period, changes);
                for count in 0..3 {
                    let planes = normals(count);
                    let planes = (count > 0).then(|| planes.view());
                    let chain = CyclicChain::new(&changed, None, planes).unwrap();
                    let loops = HarmonicPathCorrection::new(&reference, changes, planes).unwrap();
                    assert_eq!(loops.inertia(), chain.determinant().inertia);
                    assert_eq!(loops.inertia().negative, unstable, "{period} {count}");
                    let ratio = chain.determinant().log_abs_det.unwrap()
                        - base.determinant().log_abs_det.unwrap();
                    let own = loops.log_abs_determinant_ratio().unwrap();
                    assert!(
                        (own - ratio).abs() < 1e-11,
                        "{period} {count} {own} {ratio}"
                    );
                    let blocks = chain.inverse_diagonal_blocks().unwrap();
                    for (node, block) in blocks.iter().enumerate() {
                        let own = loops.inverse_diagonal_block(node).unwrap();
                        let error = frobenius((&own - block).view());
                        assert!(error < 1e-11 * frobenius(block.view()), "{error:e}");
                    }
                    assert_eq!(loops.covariance(2, 0.3).is_ok(), unstable == 0);
                }
            }
        }
    }

    #[test]
    fn modes_without_a_change_do_not_enter() {
        // A block of spectator modes beside the three that change.
        let spectators = 120;
        let mut large = Array2::<f64>::eye(3 + spectators) * 1.3;
        large.slice_mut(s![..3, ..3]).assign(&well());
        for j in 0..spectators {
            large[(3 + j, 3 + j)] = 0.2 + j as f64;
        }
        let changes = [
            change(1, [0.3, 0.4, -0.2], -0.03),
            change(3, [1.0, 0.0, 0.5], 0.8),
        ];
        let padded: Vec<_> = changes
            .iter()
            .map(|change| {
                let mut direction = Array1::<f64>::zeros(3 + spectators);
                direction.slice_mut(s![..3]).assign(&change.direction);
                PointCurvature {
                    direction,
                    ..change.clone()
                }
            })
            .collect();
        let small = HarmonicLoop::new(well().view(), 8.0, TIMES.to_vec()).unwrap();
        let wide = HarmonicLoop::new(large.view(), 8.0, TIMES.to_vec()).unwrap();
        let small = HarmonicPathCorrection::new(&small, &changes, None).unwrap();
        let wide = HarmonicPathCorrection::new(&wide, &padded, None).unwrap();
        assert!(close(
            small.log_abs_determinant_ratio().unwrap(),
            wide.log_abs_determinant_ratio().unwrap(),
            1e-12
        ));
        let block = wide.inverse_diagonal_block(1).unwrap();
        let error = &block.slice(s![..3, ..3]) - &small.inverse_diagonal_block(1).unwrap();
        assert!(frobenius(error.view()) < 1e-12);
        let own = 0.5 / (0.2_f64.sqrt() * (0.5 * 0.2_f64.sqrt() * 8.0).tanh());
        assert!(close(block[(3, 3)], own, 1e-13));
    }

    #[test]
    fn the_section_removes_the_unstable_direction() {
        let changes = [
            change(1, [0.3, 0.4, -0.2], -9.0),
            change(2, [1.0, -0.3, 0.2], 0.12),
        ];
        let reference = HarmonicLoop::new(well().view(), 8.0, TIMES.to_vec()).unwrap();
        let changed = links(8.0, &changes);
        for count in [0, 1, 2] {
            let planes = normals(count);
            let view = (count > 0).then(|| planes.view());
            let loops = HarmonicPathCorrection::new(&reference, &changes, view).unwrap();
            let section = loops.stable_section_normal().unwrap();
            assert!(close(section.dot(&section), 1.0, 1e-14));
            assert!(planes.t().dot(&section).iter().all(|v| v.abs() < 1e-14));
            let mut held = Array2::<f64>::zeros((12, count + 1));
            held.slice_mut(s![.., ..count]).assign(&planes);
            held.column_mut(count).assign(&section);
            let divided =
                HarmonicPathCorrection::new(&reference, &changes, Some(held.view())).unwrap();
            assert!(divided.inertia().is_positive());
            assert_eq!(divided.inertia().positive, 12 - count - 1);
            // K v for the unstable direction v is the source whose response
            // has a negative energy.
            let chain = CyclicChain::new(&changed, None, view).unwrap();
            let energy = chain
                .inverse_projection(section.view().insert_axis(Axis(1)))
                .unwrap();
            assert!(energy[(0, 0)] < 0.0);
        }
    }

    #[test]
    fn hessians_of_an_arc_become_changes_of_its_loop() {
        let action = ArcTailAction::new(well().view(), 6.0, 0.5, vec![0.25, 0.4, 0.35]).unwrap();
        let q: Vec<Array1<f64>> = (0..4)
            .map(|j| Array1::from_shape_fn(3, |k| (0.7 * j as f64 + k as f64).sin()))
            .collect();
        let native: Vec<_> = q
            .iter()
            .map(|point| {
                let gradient = well().dot(point);
                PotentialEvaluation {
                    energy: 0.5 * point.dot(&gradient),
                    gradient,
                }
            })
            .collect();
        let bent = |j: usize| {
            let slope = array![1.0, 0.3 * j as f64, -0.2];
            let outer = slope
                .view()
                .insert_axis(Axis(1))
                .dot(&slope.view().insert_axis(Axis(0)));
            let mut hessian = well() + &(outer * (0.4 * j as f64 - 0.5));
            hessian[(2, 2)] += 0.3;
            symmetrized(hessian.view())
        };
        let hessians: Vec<_> = (0..4).map(bent).collect();
        let arc = 2.5;
        let changes = action.curvature_changes(arc, &hessians).unwrap();
        assert_eq!(changes.len(), 8, "two directions differ at each node");
        let alike = vec![well(); 4];
        assert!(action.curvature_changes(arc, &alike).unwrap().is_empty());
        for quadrature in [ArcQuadrature::Residual, ArcQuadrature::Positive] {
            let chain = |hessians: &[Array2<f64>]| {
                let links = action
                    .evaluate_with(quadrature, &q, &native, arc, Some(hessians))
                    .unwrap()
                    .fluctuation_segments;
                let chain = CyclicChain::new(&links, None, None).unwrap();
                (
                    chain.determinant().log_abs_det.unwrap(),
                    chain.determinant().inertia,
                )
            };
            let reference = action.harmonic_loop(quadrature, arc).unwrap();
            let loops = HarmonicPathCorrection::new(&reference, &changes, None).unwrap();
            let (changed, inertia) = chain(&hessians);
            assert_eq!(loops.inertia(), inertia);
            let ratio = loops.log_abs_determinant_ratio().unwrap();
            assert!((ratio - (changed - chain(&alike).0)).abs() < 1e-11);
        }
    }

    /// A model adds its Hessian up from terms that are larger than the sum.
    #[test]
    fn the_changes_of_an_arc_are_those_of_its_symmetric_hessians() {
        let action = ArcTailAction::new(well().view(), 6.0, 0.5, vec![0.4, 0.6]).unwrap();
        let changes = |skew: f64| {
            let mut hessian = well() * 1.3;
            hessian[(0, 1)] += skew;
            hessian[(1, 0)] -= skew;
            action.curvature_changes(2.5, &vec![hessian; 3])
        };
        let (own, even) = (changes(1e-8).unwrap(), changes(0.0).unwrap());
        assert_eq!((own.len(), even.len()), (9, 9));
        for (own, even) in own.iter().zip(&even) {
            assert_eq!(own.node, even.node);
            assert!((own.strength - even.strength).abs() < 1e-14);
        }
        assert!(matches!(changes(1e-3), Err(SaddleError::Invalid(_))));
    }

    #[test]
    fn unusable_loops_and_changes_are_refused() {
        let curvature = well();
        for times in [
            vec![],
            vec![0.2, 0.2],
            vec![0.5, 0.1],
            vec![-0.1, 0.3],
            vec![0.0, 2.0],
            vec![f64::NAN],
        ] {
            assert!(HarmonicLoop::new(curvature.view(), 2.0, times).is_err());
        }
        assert!(HarmonicLoop::new(curvature.view(), 0.0, vec![0.0]).is_err());
        assert!(HarmonicLoop::new((-&curvature).view(), 2.0, vec![0.0]).is_err());
        let reference = HarmonicLoop::new(curvature.view(), 2.0, TIMES.to_vec()).unwrap();
        let refused = |change: PointCurvature| {
            HarmonicPathCorrection::new(&reference, &[change], None).is_err()
        };
        assert!(refused(change(4, [1.0, 0.0, 0.0], 1.0)));
        assert!(refused(change(0, [0.0; 3], 1.0)));
        assert!(refused(change(0, [1.0, 0.0, 0.0], f64::NAN)));
        assert!(refused(PointCurvature {
            node: 0,
            direction: array![1.0],
            strength: 1.0
        }));
        let unscaled = normals(1) * 2.0;
        assert!(HarmonicPathCorrection::new(&reference, &[], Some(unscaled.view())).is_err());
        let still = HarmonicPathCorrection::new(&reference, &[], None).unwrap();
        assert_eq!(still.log_abs_determinant_ratio(), Some(0.0));
        assert!(still.stable_section_normal().is_err());
        assert!(still.inverse_diagonal_block(4).is_err());
        assert!(still.covariance(0, 0.0).is_err());
    }
}
