//! Fluctuation operator of a chain of Gaussian segments.
//!
//! A path of `N` links with fixed ends has `N - 1` interior nodes, and the
//! second variation of its action is block tridiagonal: the diagonal block at
//! node `i` is the right endpoint block of link `i` plus the left endpoint
//! block of link `i + 1`, and the coupling to node `i + 1` is `-L` of link
//! `i + 1`. [`SegmentChain`] factors that operator by block elimination
//! without pivoting, keeping for each Schur block its eigenvalues, so the
//! signed determinant and the inertia come out together.
//!
//! With `K` the operator and `L_i` the couplings,
//! `log |D| = log |det K| - sum_i log det L_i` is the logarithm of the
//! determinant ratio of Van Vleck (Proc. Natl. Acad. Sci. USA 14, 178 (1928),
//! doi:10.1073/pnas.14.2.178) for the whole path: for links that are exact
//! bridges of one Hessian it equals minus `log det L` of the single bridge
//! over the total duration, whatever the mesh. The number of negative Schur
//! eigenvalues is the Morse index of the fixed-end path.
//!
//! An indefinite operator has a signed determinant and an inertia, but no
//! real Gaussian integral: [`SegmentChain::log_fixed_endpoint_kernel`]
//! refuses it.

use std::borrow::Cow;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rgsafemath_core::ndarray_ext::gemm_dot2_nd;
use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{GaussianSegment, require_symmetric};

/// Signs of the eigenvalues of the factored operator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Inertia {
    pub positive: usize,
    pub negative: usize,
    pub zero: usize,
}

impl Inertia {
    /// Whether no direction is negative or unresolved.
    pub fn is_positive(&self) -> bool {
        self.negative == 0 && self.zero == 0
    }
}

pub(crate) fn require_reduced_planck(reduced_planck: f64) -> Result<(), SaddleError> {
    if reduced_planck > 0.0 && reduced_planck.is_finite() {
        Ok(())
    } else {
        Err(SaddleError::Invalid(
            "reduced Planck constant must be positive and finite".into(),
        ))
    }
}

/// The operator restricted to the complement of one unit nodal direction.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RestrictedDeterminant {
    /// `log |D|` of the restricted operator.
    pub log_abs_d: f64,
    /// Sign of its determinant.
    pub sign: i32,
    pub inertia: Inertia,
    /// `n^T K^{-1} n` for the removed direction `n`.
    pub inverse_quadratic: f64,
    pub physical_dimension: usize,
    pub duration: f64,
    pub segments: usize,
}

impl RestrictedDeterminant {
    /// Logarithm of the Gaussian density on the removed plane relative to the
    /// fixed-end kernel of `reference`,
    ///
    /// ```text
    /// (log |D_ref| - log |D|) / 2 - log(2 pi hbar) / 2 - action / hbar
    /// ```
    ///
    /// where `action` is what the path costs above the reference path. Both
    /// operators must be positive and span the same total duration.
    pub fn log_density_ratio(
        &self,
        reference: &SegmentChain,
        action: f64,
        reduced_planck: f64,
    ) -> Result<f64, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        if !(action.is_finite() && self.log_abs_d.is_finite()) {
            return Err(SaddleError::NonFinite("restricted density input"));
        }
        // Each duration is a rounded sum over its own links.
        let slack = 128.0
            * f64::EPSILON
            * (self.segments + reference.segments) as f64
            * self.duration.max(reference.duration);
        if self.physical_dimension != reference.dimension
            || !(self.duration > 0.0 && self.duration.is_finite())
            || (self.duration - reference.duration).abs() > slack
        {
            return Err(SaddleError::Invalid(
                "restricted and reference chains need one node dimension and one duration".into(),
            ));
        }
        if !reference.inertia.is_positive() || !self.inertia.is_positive() || self.sign != 1 {
            return Err(SaddleError::Invalid(
                "a real Gaussian density needs positive restricted and reference operators".into(),
            ));
        }
        let ratio = 0.5 * (reference.log_abs_d() - self.log_abs_d)
            - 0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * reduced_planck)
            - action / reduced_planck;
        if !ratio.is_finite() {
            return Err(SaddleError::NonFinite("restricted density ratio"));
        }
        Ok(ratio)
    }
}

/// A symmetric block by its eigenvalues.
#[derive(Debug, Clone)]
pub(crate) struct Pivot {
    pub(crate) eigenvectors: Array2<f64>,
    pub(crate) eigenvalues: Array1<f64>,
}

impl Pivot {
    pub(crate) fn solve(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let mut modal = gemm_dot2_nd(self.eigenvectors.t(), rhs.view());
        for (mut row, value) in modal.rows_mut().into_iter().zip(self.eigenvalues.iter()) {
            row /= *value;
        }
        gemm_dot2_nd(self.eigenvectors.view(), modal.view())
    }
}

pub(crate) fn magnitude(matrix: &Array2<f64>) -> f64 {
    matrix.iter().fold(0.0_f64, |a, v| a.max(v.abs()))
}

/// Links that can form a chain, and the dimension of their nodes.
pub(crate) fn require_links(segments: &[GaussianSegment]) -> Result<usize, SaddleError> {
    let Some(first) = segments.first() else {
        return Err(SaddleError::Invalid(
            "at least one segment is required".into(),
        ));
    };
    let dimension = first.a.nrows();
    for segment in segments {
        require_symmetric(segment.a.view(), "segment endpoint block")?;
        require_symmetric(
            segment.right_endpoint().view(),
            "segment right endpoint block",
        )?;
        require_symmetric(segment.l.view(), "segment coupling block")?;
        if segment.a.nrows() != dimension
            || segment.right_endpoint().nrows() != dimension
            || segment.l.nrows() != dimension
        {
            return Err(SaddleError::Shape(format!(
                "segment blocks do not all have dimension {dimension}"
            )));
        }
        if !(segment.log_det_l.is_finite()
            && segment.duration > 0.0
            && segment.duration.is_finite())
        {
            return Err(SaddleError::Invalid(
                "segment normalization or duration is not usable".into(),
            ));
        }
    }
    Ok(dimension)
}

/// The factored fluctuation operator of a chain of links.
#[derive(Debug, Clone)]
pub struct SegmentChain {
    pivots: Vec<Pivot>,
    /// Size of the terms each pivot was assembled from.
    scales: Vec<f64>,
    off_diagonal: Vec<Array2<f64>>,
    dimension: usize,
    log_det_l: f64,
    log_abs_det_k: f64,
    inertia: Inertia,
    duration: f64,
    segments: usize,
}

impl SegmentChain {
    /// Factor the operator of `segments` in path order. A Schur block with
    /// an eigenvalue inside `64 eps d` of the block's arithmetic scale is
    /// refused as unresolved; that is a statement about this elimination
    /// order, not a count of zero modes.
    pub fn new(segments: &[GaussianSegment]) -> Result<Self, SaddleError> {
        let dimension = require_links(segments)?;
        let log_det_l_terms: Vec<_> = segments.iter().map(|link| link.log_det_l).collect();
        let duration_terms: Vec<_> = segments.iter().map(|link| link.duration).collect();
        let log_det_l = exact_sum_f64(&log_det_l_terms);
        let duration = exact_sum_f64(&duration_terms);
        let mut pivots: Vec<Pivot> = Vec::with_capacity(segments.len().saturating_sub(1));
        let mut scales = Vec::with_capacity(segments.len().saturating_sub(1));
        let mut off_diagonal = Vec::new();
        let mut inertia = Inertia::default();
        let mut log_abs_det_k_terms =
            Vec::with_capacity(dimension * segments.len().saturating_sub(1));
        for i in 0..segments.len() - 1 {
            let mut pivot = segments[i].right_endpoint() + &segments[i + 1].a;
            let mut scale = magnitude(segments[i].right_endpoint())
                + magnitude(&segments[i + 1].a)
                + magnitude(&segments[i].l)
                + magnitude(&segments[i + 1].l);
            if let Some(previous) = pivots.last() {
                let solved = previous.solve(&segments[i].l);
                let correction = gemm_dot2_nd(segments[i].l.t(), solved.view());
                scale += magnitude(&correction);
                pivot -= &correction;
            }
            let tolerance = 64.0 * f64::EPSILON * dimension as f64 * scale;
            let skew = &pivot - &pivot.t();
            if pivot.iter().any(|v| !v.is_finite()) || magnitude(&skew) > tolerance {
                return Err(SaddleError::Solver(
                    "Schur block asymmetry exceeds arithmetic roundoff".into(),
                ));
            }
            let symmetric = (&pivot + &pivot.t()) * 0.5;
            let (eigenvalues, eigenvectors) = exact_eigh(symmetric.view())?;
            for &value in eigenvalues.iter() {
                if !value.is_finite() {
                    return Err(SaddleError::NonFinite("Schur block spectrum"));
                }
                if value.abs() <= tolerance {
                    return Err(SaddleError::Solver(format!(
                        "singular or unresolved unpivoted Schur block {i} (tolerance {tolerance:e})"
                    )));
                }
                if value < 0.0 {
                    inertia.negative += 1;
                } else {
                    inertia.positive += 1;
                }
                log_abs_det_k_terms.push(rgsafemath_core::ln_certified(value.abs()));
            }
            pivots.push(Pivot {
                eigenvectors,
                eigenvalues,
            });
            scales.push(scale);
            if i + 2 < segments.len() {
                off_diagonal.push(-&segments[i + 1].l);
            }
        }
        let log_abs_det_k = exact_sum_f64(&log_abs_det_k_terms);
        if !(duration.is_finite() && log_det_l.is_finite() && log_abs_det_k.is_finite()) {
            return Err(SaddleError::NonFinite("composed determinant"));
        }
        Ok(Self {
            pivots,
            scales,
            off_diagonal,
            dimension,
            log_det_l,
            log_abs_det_k,
            inertia,
            duration,
            segments: segments.len(),
        })
    }

    /// Dimension of one node.
    pub fn block_dimension(&self) -> usize {
        self.dimension
    }

    /// Dimension of the operator: one block per interior node.
    pub fn interior_dimension(&self) -> usize {
        self.dimension * self.pivots.len()
    }

    /// The pivot closest to zero, as a share of the terms it was assembled from.
    pub(crate) fn smallest_pivot(&self) -> f64 {
        self.pivots
            .iter()
            .zip(&self.scales)
            .flat_map(|(pivot, scale)| pivot.eigenvalues.iter().map(move |v| v.abs() / scale))
            .fold(f64::INFINITY, f64::min)
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    pub fn segment_count(&self) -> usize {
        self.segments
    }

    pub fn log_abs_det_k(&self) -> f64 {
        self.log_abs_det_k
    }

    /// `log |det K| - sum log det L`.
    pub fn log_abs_d(&self) -> f64 {
        self.log_abs_det_k - self.log_det_l
    }

    pub fn determinant_sign(&self) -> i32 {
        if self.inertia.negative % 2 == 1 {
            -1
        } else {
            1
        }
    }

    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// `K^{-1} rhs` for one vector over the interior nodes.
    pub fn solve(&self, rhs: ArrayView1<'_, f64>) -> Result<Array1<f64>, SaddleError> {
        let solved = self.solve_columns(rhs.insert_axis(Axis(1)))?;
        Ok(solved.index_axis_move(Axis(1), 0))
    }

    /// `K^{-1} rhs` for several right-hand sides, one in each column.
    pub fn solve_columns(&self, rhs: ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        let d = self.dimension;
        if rhs.nrows() != self.interior_dimension() {
            return Err(SaddleError::Shape(format!(
                "nodal right-hand side has {} rows, the operator {}",
                rhs.nrows(),
                self.interior_dimension()
            )));
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("nodal right-hand side"));
        }
        let mut result = rhs.to_owned();
        if result.is_empty() {
            return Ok(result);
        }
        for i in 1..self.pivots.len() {
            let previous = result.slice(s![(i - 1) * d..i * d, ..]).to_owned();
            let solved = self.pivots[i - 1].solve(&previous);
            let update = gemm_dot2_nd(self.off_diagonal[i - 1].t(), solved.view());
            let mut block = result.slice_mut(s![i * d..(i + 1) * d, ..]);
            block -= &update;
        }
        for i in (0..self.pivots.len()).rev() {
            let mut block = result.slice(s![i * d..(i + 1) * d, ..]).to_owned();
            if i + 1 < self.pivots.len() {
                block -= &gemm_dot2_nd(
                    self.off_diagonal[i].view(),
                    result.slice(s![(i + 1) * d..(i + 2) * d, ..]),
                );
            }
            let solved = self.pivots[i].solve(&block);
            result.slice_mut(s![i * d..(i + 1) * d, ..]).assign(&solved);
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("Schur solve"));
        }
        Ok(result)
    }

    /// Bound on `x^T E x` for each column `x` of `solutions`, with `E` the
    /// rounding of this elimination.
    ///
    /// What the elimination computes belongs to the operator `K + E`. The
    /// block of `E` at a node is within `64 eps d` of the arithmetic scale of
    /// its pivot, growth included. With `x = K^{-1} c` the form is the error
    /// of `c^T K^{-1} c` to first order.
    pub(crate) fn elimination_error(&self, solutions: ArrayView2<'_, f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(solutions.ncols());
        let blocks = solutions.axis_chunks_iter(Axis(0), self.dimension);
        for (scale, block) in self.scales.iter().zip(blocks) {
            for (sum, column) in out.iter_mut().zip(block.columns()) {
                *sum += scale * column.dot(&column);
            }
        }
        out * (64.0 * f64::EPSILON * self.dimension as f64)
    }

    /// The diagonal blocks of `K^{-1}`: the fluctuation covariance of each
    /// interior node in units of `hbar`.
    ///
    /// They follow from the factors alone, from the last node back to the
    /// first (Erisman and Tinney, Commun. ACM 18, 177 (1975),
    /// doi:10.1145/360680.360704), in a time linear in the number of nodes.
    pub fn inverse_diagonal_blocks(&self) -> Vec<Array2<f64>> {
        let Some(last) = self.pivots.last() else {
            return Vec::new();
        };
        let identity = Array2::<f64>::eye(self.dimension);
        let mut diagonal = vec![Array2::<f64>::zeros((0, 0)); self.pivots.len()];
        let count = self.pivots.len();
        diagonal[count - 1] = last.solve(&identity);
        for i in (0..count - 1).rev() {
            let inverse_pivot = self.pivots[i].solve(&identity);
            let response = gemm_dot2_nd(inverse_pivot.view(), self.off_diagonal[i].view());
            let propagated = gemm_dot2_nd(response.view(), diagonal[i + 1].view());
            let coupled = gemm_dot2_nd(propagated.view(), response.t());
            let block = &inverse_pivot + &coupled;
            diagonal[i] = (&block + &block.t()) * 0.5;
        }
        diagonal
    }

    /// The operator on the complement of the unit nodal vector `normal`.
    pub fn restrict_unit_normal(
        &self,
        normal: ArrayView1<'_, f64>,
    ) -> Result<RestrictedDeterminant, SaddleError> {
        let n = normal.len();
        if n == 0 || n != self.interior_dimension() {
            return Err(SaddleError::Shape(
                "restriction needs a normal over the interior nodes".into(),
            ));
        }
        let normal_buf: Cow<'_, [f64]> = match normal.as_slice() {
            Some(slice) => Cow::Borrowed(slice),
            None => Cow::Owned(normal.iter().copied().collect()),
        };
        if normal_buf.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::Invalid(
                "restriction requires a Euclidean-unit nodal normal".into(),
            ));
        }
        let norm = blue_norm2(&normal_buf);
        if !norm.is_finite() || (norm - 1.0).abs() > 128.0 * f64::EPSILON * n as f64 {
            return Err(SaddleError::Invalid(
                "restriction requires a Euclidean-unit nodal normal".into(),
            ));
        }
        let inverse = self.solve(normal)?;
        let inverse_buf: Cow<'_, [f64]> = match inverse.as_slice() {
            Some(slice) => Cow::Borrowed(slice),
            None => Cow::Owned(inverse.iter().copied().collect()),
        };
        let quadratic = exact_dot_f64(&normal_buf, &inverse_buf);
        let abs_terms: Vec<f64> = normal_buf
            .iter()
            .zip(inverse_buf.iter())
            .map(|(&a, &b)| (a * b).abs())
            .collect();
        let absolute = exact_sum_f64(&abs_terms);
        if !quadratic.is_finite() {
            return Err(SaddleError::NonFinite("restriction quadratic"));
        }
        if quadratic.abs() <= 128.0 * f64::EPSILON * n as f64 * absolute {
            return Err(SaddleError::Solver(
                "restricted cofactor quadratic is singular or unresolved".into(),
            ));
        }
        let mut inertia = self.inertia;
        let slot = if quadratic > 0.0 {
            &mut inertia.positive
        } else {
            &mut inertia.negative
        };
        if *slot == 0 {
            return Err(SaddleError::Solver(
                "restriction is inconsistent with the inertia".into(),
            ));
        }
        *slot -= 1;
        Ok(RestrictedDeterminant {
            log_abs_d: self.log_abs_d() + rgsafemath_core::ln_certified(quadratic.abs()),
            sign: self.determinant_sign() * if quadratic < 0.0 { -1 } else { 1 },
            inertia,
            inverse_quadratic: quadratic,
            physical_dimension: self.dimension,
            duration: self.duration,
            segments: self.segments,
        })
    }

    /// Logarithm of the fixed-end kernel prefactor,
    /// `-(d / 2) log(2 pi hbar) - log |D| / 2`, for a positive operator.
    pub fn log_fixed_endpoint_kernel(&self, reduced_planck: f64) -> Result<f64, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        if !self.inertia.is_positive() {
            return Err(SaddleError::Invalid(
                "an indefinite fixed-end Gaussian requires a contour prescription".into(),
            ));
        }
        Ok(-0.5
            * self.dimension as f64
            * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * reduced_planck)
            - 0.5 * self.log_abs_d())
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

    fn chain(hessian: &Array2<f64>, durations: &[f64]) -> (Vec<GaussianSegment>, SegmentChain) {
        let segments: Vec<_> = durations
            .iter()
            .map(|&h| exact_segment(hessian.view(), h).unwrap())
            .collect();
        let factored = SegmentChain::new(&segments).unwrap();
        (segments, factored)
    }

    /// The dense operator over the interior nodes.
    fn dense(segments: &[GaussianSegment]) -> Array2<f64> {
        let d = segments[0].a.nrows();
        let nodes = segments.len() - 1;
        let mut k = Array2::<f64>::zeros((nodes * d, nodes * d));
        for i in 0..nodes {
            let block = segments[i].right_endpoint() + &segments[i + 1].a;
            k.slice_mut(s![i * d..(i + 1) * d, i * d..(i + 1) * d])
                .assign(&block);
            if i + 1 < nodes {
                let coupling = -&segments[i + 1].l;
                k.slice_mut(s![i * d..(i + 1) * d, (i + 1) * d..(i + 2) * d])
                    .assign(&coupling);
                k.slice_mut(s![(i + 1) * d..(i + 2) * d, i * d..(i + 1) * d])
                    .assign(&coupling.t());
            }
        }
        k
    }

    #[test]
    fn the_determinant_ratio_does_not_depend_on_the_mesh() {
        let hessian = array![[2.0, 0.3], [0.3, -0.4]];
        let durations = [0.3, 0.5, 0.2, 0.4, 0.1];
        let (_, factored) = chain(&hessian, &durations);
        let whole = exact_segment(hessian.view(), 1.5).unwrap();
        assert!(close(factored.log_abs_d(), -whole.log_det_l, 1e-12));
        assert_eq!(
            factored.inertia(),
            Inertia {
                positive: 8,
                negative: 0,
                zero: 0
            }
        );
        assert_eq!(factored.determinant_sign(), 1);
        assert_eq!(factored.interior_dimension(), 8);
        assert_eq!(factored.segment_count(), 5);
        assert!(close(factored.duration(), 1.5, 1e-15));
        let kernel = factored.log_fixed_endpoint_kernel(0.5).unwrap();
        let expected = -(2.0 * std::f64::consts::PI * 0.5).ln() + 0.5 * whole.log_det_l;
        assert!(close(kernel, expected, 1e-12));
    }

    #[test]
    fn the_negative_pivots_count_the_conjugate_points_passed() {
        // An unstable mode of unit frequency has conjugate points at every
        // multiple of pi; unit links stay below the first one.
        let hessian = array![[-1.0]];
        for (links, index) in [(3, 0), (4, 1), (6, 1), (7, 2), (10, 3)] {
            let (_, factored) = chain(&hessian, &vec![1.0; links]);
            assert_eq!(factored.inertia().negative, index, "{links} links");
            assert_eq!(
                factored.determinant_sign(),
                if index % 2 == 1 { -1 } else { 1 }
            );
            // |sin(T)| is the magnitude of the determinant ratio.
            let total = links as f64;
            assert!(close(factored.log_abs_d(), total.sin().abs().ln(), 1e-10));
            assert_eq!(factored.log_fixed_endpoint_kernel(1.0).is_err(), index > 0);
        }
    }

    #[test]
    fn the_solve_inverts_the_dense_operator() {
        let hessian = array![[2.0, 0.3], [0.3, 5.0]];
        let (segments, factored) = chain(&hessian, &[0.3, 0.5, 0.2, 0.4]);
        let k = dense(&segments);
        let rhs = array![0.3, -0.2, 0.7, 0.1, -0.5, 0.4];
        let x = factored.solve(rhs.view()).unwrap();
        assert!((&k.dot(&x) - &rhs).iter().all(|v| v.abs() < 1e-12));
        let blocks = factored.inverse_diagonal_blocks();
        assert_eq!(blocks.len(), 3);
        for (i, block) in blocks.iter().enumerate() {
            for c in 0..2 {
                let mut unit = Array1::<f64>::zeros(6);
                unit[2 * i + c] = 1.0;
                let column = factored.solve(unit.view()).unwrap();
                for r in 0..2 {
                    assert!((block[(r, c)] - column[2 * i + r]).abs() < 1e-12);
                }
            }
        }
        assert!(factored.solve(array![1.0].view()).is_err());
    }

    #[test]
    fn several_right_hand_sides_are_solved_as_each_one_alone() {
        let hessian = array![[2.0, 0.3], [0.3, -0.4]];
        let (segments, factored) = chain(&hessian, &[0.3, 0.5, 0.2, 0.4]);
        let rhs = Array2::from_shape_fn((6, 4), |(i, j)| ((3 * i + j) as f64).sin());
        let x = factored.solve_columns(rhs.view()).unwrap();
        assert!(
            (&dense(&segments).dot(&x) - &rhs)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        for (column, alone) in x.columns().into_iter().zip(rhs.columns()) {
            assert_eq!(column, factored.solve(alone).unwrap());
        }
        assert!(factored.solve_columns(rhs.slice(s![..4, ..])).is_err());
        let single = SegmentChain::new(&segments[..1]).unwrap();
        assert_eq!(
            single.solve_columns(Array2::zeros((0, 3)).view()).unwrap(),
            Array2::<f64>::zeros((0, 3))
        );
    }

    #[test]
    fn the_density_of_a_bridge_at_its_midpoint_is_a_normal_density() {
        // The bridge of one Hessian from 0 to 0 passes a node between links
        // h1 and h2 with precision (A1 + A2) / hbar.
        let hessian = array![[2.3]];
        let (h1, h2, hbar) = (0.4, 0.7, 0.3);
        let (segments, factored) = chain(&hessian, &[h1, h2]);
        let restricted = factored.restrict_unit_normal(array![1.0].view()).unwrap();
        let (_, whole) = chain(&hessian, &[h1 + h2]);
        let action = 0.05;
        let ratio = restricted.log_density_ratio(&whole, action, hbar).unwrap();
        let precision = (segments[0].a[(0, 0)] + segments[1].a[(0, 0)]) / hbar;
        let expected = 0.5 * (precision / (2.0 * std::f64::consts::PI)).ln() - action / hbar;
        assert!(close(ratio, expected, 1e-13));
        let (_, shorter) = chain(&hessian, &[h1]);
        assert!(
            restricted
                .log_density_ratio(&shorter, action, hbar)
                .is_err()
        );
        assert!(
            restricted
                .log_density_ratio(&whole, f64::NAN, hbar)
                .is_err()
        );
        assert!(restricted.log_density_ratio(&whole, action, 0.0).is_err());
        // Four unit links of an unstable mode pass its conjugate point.
        let (_, indefinite) = chain(&array![[-1.0]], &[1.0; 4]);
        let plane = indefinite
            .restrict_unit_normal(array![0.0, 1.0, 0.0].view())
            .unwrap();
        assert_eq!(plane.inertia.negative, 0);
        assert!(plane.log_density_ratio(&indefinite, 0.0, hbar).is_err());
    }

    #[test]
    fn a_restriction_multiplies_the_determinant_by_the_inverse_quadratic() {
        let hessian = array![[2.0, 0.3], [0.3, 5.0]];
        let (_, factored) = chain(&hessian, &[0.3, 0.5, 0.2]);
        let mut normal: Array1<f64> = array![0.5, -0.5, 0.5, 0.5];
        normal /= normal.dot(&normal).sqrt();
        let restricted = factored.restrict_unit_normal(normal.view()).unwrap();
        let inverse = factored.solve(normal.view()).unwrap();
        let quadratic = normal.dot(&inverse);
        assert!(close(restricted.inverse_quadratic, quadratic, 1e-14));
        assert!(close(
            restricted.log_abs_d,
            factored.log_abs_d() + quadratic.ln(),
            1e-13
        ));
        assert_eq!(restricted.sign, 1);
        assert_eq!(restricted.inertia.positive, 3);
        assert!(
            factored
                .restrict_unit_normal(array![1.0, 1.0, 0.0, 0.0].view())
                .is_err()
        );
    }

    #[test]
    fn unusable_chains_are_refused() {
        assert!(SegmentChain::new(&[]).is_err());
        let one = exact_segment(array![[1.0]].view(), 0.5).unwrap();
        let two = exact_segment(array![[1.0, 0.0], [0.0, 1.0]].view(), 0.5).unwrap();
        assert!(SegmentChain::new(&[one.clone(), two]).is_err());
        let single = SegmentChain::new(std::slice::from_ref(&one)).unwrap();
        assert_eq!(single.interior_dimension(), 0);
        assert!(close(single.log_abs_d(), -one.log_det_l, 1e-15));
        assert!(single.inverse_diagonal_blocks().is_empty());
        // Two links of an unstable mode that meet exactly at its conjugate
        // point leave a zero Schur block.
        let half = std::f64::consts::FRAC_PI_2;
        let unstable = exact_segment(array![[-1.0]].view(), half).unwrap();
        assert!(SegmentChain::new(&[unstable.clone(), unstable]).is_err());
    }
}
