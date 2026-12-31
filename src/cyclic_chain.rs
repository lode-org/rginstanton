//! Fluctuation operator of a closed chain of Gaussian segments.
//!
//! A loop of `N` links has `N` nodes: the last link ends on the first node
//! again, up to an orthogonal `twist`, `q_N = T q_0`. Its second variation is
//! block tridiagonal plus corner blocks. [`CyclicChain`] opens the loop at one
//! node, eliminates the others as the open chain of [`SegmentChain`] and keeps
//! what is left on that node, together with any linear constraints on the
//! nodes, as one small symmetric border. The cost is linear in `N`, as in the
//! block elimination of a ring polymer by Winter and Richardson (J. Chem.
//! Theory Comput. 15, 2816 (2019), doi:10.1021/acs.jctc.8b01267); the border
//! adds the constraints and the signs of the spectrum.
//!
//! Constraints usually hold what costs nothing, like the phase of a path. The
//! open chain does not know them and is held at the node of the border alone,
//! so this is the node that such a direction moves most. An instanton that is
//! opened in its well instead has a pivot as small as the tail of its velocity
//! there, and the border loses as many digits. The bounce passes its fastest place
//! on both sides of its turn, and the chain that opens behind the turn comes
//! back to it with a pivot as small. The loop is then opened on the other side.
//!
//! By Haynsworth's additivity (Linear Algebra Appl. 1, 73 (1968),
//! doi:10.1016/0024-3795(68)90050-5) the inertia of the loop is that of the
//! open chain plus that of the border. Every constraint contributes one
//! positive and one negative direction to the border, and
//! [`CyclicDeterminant::inertia`] has them removed.
//!
//! # Examples
//!
//! The loop of one oscillator is its partition function, whatever the mesh:
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{CyclicChain, SaddleError, exact_segment};
//!
//! let links = [0.3, 0.9, 0.5]
//!     .iter()
//!     .map(|&h| exact_segment(array![[4.0]].view(), h))
//!     .collect::<Result<Vec<_>, _>>()?;
//! let chain = CyclicChain::new(&links, None, None)?;
//! let trace = chain.determinant().log_density(1.0)?;
//! let half_phase: f64 = 0.5 * 2.0 * 1.7;
//! assert!((trace + (2.0 * half_phase.sinh()).ln()).abs() < 1e-13);
//! # Ok::<(), SaddleError>(())
//! ```

use std::borrow::Cow;

use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};
use rgsafemath_core::ndarray_ext::gemm_dot2_nd;
use rgsafemath_core::{exact_sum_f64, ln_certified, log2_certified, pow_certified};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{GaussianSegment, exceeds, frobenius, symmetrized};
use crate::segment_chain::{
    Inertia, Pivot, SegmentChain, magnitude, require_links, require_reduced_planck,
};

/// Determinant of a closed chain on the complement of its constraints.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CyclicDeterminant {
    /// `log |det K| - sum_i log det L_i`; absent when an eigenvalue of the
    /// border is zero within its arithmetic error.
    pub log_abs_det: Option<f64>,
    /// Signs of the restricted spectrum. `zero` counts unresolved border
    /// eigenvalues, which need not be physical zero modes.
    pub inertia: Inertia,
    /// Dimension of the restricted operator.
    pub dimension: usize,
    /// Number of constraints.
    pub codimension: usize,
    pub duration: f64,
}

impl CyclicDeterminant {
    /// Logarithm of the Gaussian integral over the loop, per unit volume of
    /// the constrained coordinates:
    /// `-log |det| / 2 - k log(2 pi hbar) / 2` for `k` constraints. Without
    /// constraints this is the trace of the propagator.
    pub fn log_density(&self, reduced_planck: f64) -> Result<f64, SaddleError> {
        self.log_gaussian(reduced_planck, 0)
    }

    /// As [`Self::log_density`] with the magnitude of the determinant, for a
    /// loop with exactly `unstable` negative directions.
    pub(crate) fn log_gaussian(
        &self,
        reduced_planck: f64,
        unstable: usize,
    ) -> Result<f64, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        let signs = self.inertia;
        match self.log_abs_det {
            Some(log_abs_det) if signs.zero == 0 && signs.negative == unstable => {
                let planes = self.codimension as f64
                    * ln_certified(2.0 * std::f64::consts::PI * reduced_planck);
                Ok(-0.5 * log_abs_det - 0.5 * planes)
            }
            _ => Err(SaddleError::Invalid(format!(
                "the closed Gaussian needs {unstable} negative directions and has {}, with {} unresolved",
                signs.negative, signs.zero
            ))),
        }
    }
}

/// Response of a constrained loop to nodal sources.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CyclicSolution {
    /// `X` with `K X + N Lambda = F` and `N^T X = 0`, one column per source.
    pub values: Array2<f64>,
    /// `Lambda`, one row per constraint.
    pub multipliers: Array2<f64>,
}

/// The factored fluctuation operator of a closed chain of links.
#[derive(Debug, Clone)]
pub struct CyclicChain<'a> {
    segments: &'a [GaussianSegment],
    /// Node of the border. The open chain begins after it and ends before its
    /// image, so it meets the nodes `0 .. first` as their images.
    first: usize,
    open: SegmentChain,
    twist: Option<Array2<f64>>,
    normals: Array2<f64>,
    /// Factor of the constraints in the border and in the coupling.
    scale: f64,
    /// Coupling of the open chain to its border and to the constraints.
    coupling: Array2<f64>,
    /// The open chain's response to that coupling.
    response: Array2<f64>,
    border: Pivot,
    determinant: CyclicDeterminant,
}

/// `m^T m - 1`, and the largest entry of `m^T m`.
fn orthogonality(matrix: ArrayView2<'_, f64>) -> (Array2<f64>, f64) {
    let gram = gemm_dot2_nd(matrix.t(), matrix);
    let size = magnitude(&gram);
    (gram - Array2::<f64>::eye(matrix.ncols()), size)
}

/// A twist is orthogonal in the metric of the nodes, to roundoff.
pub(crate) fn require_twist(twist: ArrayView2<'_, f64>, d: usize) -> Result<(), SaddleError> {
    if twist.dim() != (d, d) {
        return Err(SaddleError::Shape(format!("twist is not {d} by {d}")));
    }
    let (defect, size) = orthogonality(twist);
    if exceeds(
        magnitude(&defect),
        64.0 * f64::EPSILON * d as f64 * size.max(1.0),
    ) {
        return Err(SaddleError::Invalid(
            "twist must be orthogonal in the mass metric".into(),
        ));
    }
    Ok(())
}

/// `K x` for the loop of `segments`, one column of `x` at a time.
pub(crate) fn apply_links(
    segments: &[GaussianSegment],
    twist: Option<&Array2<f64>>,
    x: ArrayView2<'_, f64>,
) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros(x.dim());
    if out.is_empty() {
        return out;
    }
    let d = x.nrows() / segments.len();
    for (j, link) in segments.iter().enumerate() {
        let closes = j + 1 == segments.len();
        let next = if closes { 0 } else { j + 1 };
        let left = x.slice(s![j * d..(j + 1) * d, ..]);
        let right = x.slice(s![next * d..(next + 1) * d, ..]);
        let right = match twist {
            Some(t) if closes => gemm_dot2_nd(t.view(), right),
            _ => right.to_owned(),
        };
        let at_left = gemm_dot2_nd(link.a.view(), left) - gemm_dot2_nd(link.l.view(), right.view());
        let mut at_right = gemm_dot2_nd(link.right_endpoint().view(), right.view())
            - gemm_dot2_nd(link.l.t(), left);
        if let (Some(t), true) = (twist, closes) {
            at_right = gemm_dot2_nd(t.t(), at_right.view());
        }
        let mut block = out.slice_mut(s![j * d..(j + 1) * d, ..]);
        block += &at_left;
        let mut block = out.slice_mut(s![next * d..(next + 1) * d, ..]);
        block += &at_right;
    }
    out
}

/// The constraint columns over `total` nodal coordinates, jointly
/// orthonormal to `1e-10`; no columns without `normals`.
pub(crate) fn require_normals(
    normals: Option<ArrayView2<'_, f64>>,
    total: usize,
) -> Result<Array2<f64>, SaddleError> {
    let Some(normals) = normals else {
        return Ok(Array2::zeros((total, 0)));
    };
    let (rows, k) = normals.dim();
    if rows != total || k == 0 || k > total {
        return Err(SaddleError::Shape(format!(
            "constraints are {rows} by {k} on {total} nodal coordinates"
        )));
    }
    if exceeds(frobenius(orthogonality(normals).0.view()), 1e-10) {
        return Err(SaddleError::Invalid(
            "constraints must be jointly orthonormal over the nodes".into(),
        ));
    }
    Ok(normals.to_owned())
}

/// Pivot of an open chain, as a share of its terms, that costs the border no
/// more than half of its digits.
const CLEAR_PIVOT: f64 = 1e-6;

/// The nodes at which a loop with these constraints can be opened, the better
/// one first.
///
/// The first is the one where the shortest part of a constrained direction, over
/// all their combinations, is longest. A single node of `d` coordinates holds no
/// more than `d` directions, and the first node stays unless another one gains
/// a factor of two in the square. The second is the longest one beyond the hill
/// that the first is on. A flat top belongs to that hill.
fn openings(normals: ArrayView2<'_, f64>, d: usize) -> Result<Vec<usize>, SaddleError> {
    let k = normals.ncols();
    if k == 0 {
        return Ok(vec![0]);
    }
    let mut held = Vec::with_capacity(normals.nrows() / d);
    for block in normals.axis_chunks_iter(Axis(0), d) {
        held.push(exact_eigh(block.t().dot(&block).view())?.0[k.saturating_sub(d)]);
    }
    let (mut first, mut hold) = (0, 2.0 * held[0] + 64.0 * f64::EPSILON);
    for (j, &own) in held.iter().enumerate().skip(1) {
        if own > hold {
            (first, hold) = (j, own);
        }
    }
    let nodes = held.len();
    let mut top = first;
    while let Some(next) = [(top + 1) % nodes, (top + nodes - 1) % nodes]
        .into_iter()
        .find(|&next| held[next] > held[top])
    {
        top = next;
    }
    let at = |step: usize| (top + step) % nodes;
    let falling = |step: &usize| held[at(*step)] <= held[at(*step - 1)];
    let rising = |step: &usize| held[at(*step)] <= held[at(*step + 1)];
    let after = (1..nodes).take_while(falling).count();
    let before = (1..nodes).rev().take_while(rising).count();
    let second = (after + 1..nodes - before)
        .map(at)
        .max_by(|&i, &j| held[i].total_cmp(&held[j]));
    Ok(std::iter::once(first).chain(second).collect())
}

/// The links of a loop from the node `first` to its image.
fn links_from<'a>(
    segments: &'a [GaussianSegment],
    first: usize,
    twist: Option<&Array2<f64>>,
) -> Cow<'a, [GaussianSegment]> {
    if first == 0 {
        return Cow::Borrowed(segments);
    }
    let image = |link: &GaussianSegment| {
        let Some(t) = twist else {
            return link.clone();
        };
        let turned = |block: &Array2<f64>| symmetrized(t.dot(block).dot(&t.t()).view());
        GaussianSegment {
            a: turned(&link.a),
            l: turned(&link.l),
            right_a: link.right_a.as_ref().map(turned),
            ..*link
        }
    };
    let (before, after) = segments.split_at(first);
    after
        .iter()
        .cloned()
        .chain(before.iter().map(image))
        .collect()
}

/// The first of `nodes` whose open chain has no pivot close to zero, or the one
/// with the largest smallest pivot, and that chain.
fn opened(
    segments: &[GaussianSegment],
    twist: Option<&Array2<f64>>,
    nodes: &[usize],
) -> Result<(usize, SegmentChain), SaddleError> {
    let mut best: Option<(usize, SegmentChain)> = None;
    let mut refused = None;
    for &first in nodes {
        match SegmentChain::new(&links_from(segments, first, twist)) {
            Ok(open) => {
                let clear = open.smallest_pivot() > CLEAR_PIVOT;
                if best
                    .as_ref()
                    .is_none_or(|(_, other)| open.smallest_pivot() > other.smallest_pivot())
                {
                    best = Some((first, open));
                }
                if clear {
                    break;
                }
            }
            Err(error) => refused = refused.or(Some(error)),
        }
    }
    best.ok_or_else(|| {
        refused.unwrap_or_else(|| SaddleError::Invalid("a loop needs a node to open it".into()))
    })
}

/// `turn` on the rows of every node.
fn turned_nodes(x: ArrayView2<'_, f64>, turn: Option<ArrayView2<'_, f64>>) -> Array2<f64> {
    if x.is_empty() {
        return Array2::zeros(x.raw_dim());
    }
    let mut out = x.to_owned();
    if let Some(turn) = turn {
        for mut node in out.axis_chunks_iter_mut(Axis(0), turn.nrows()) {
            let image = gemm_dot2_nd(turn, node.view());
            node.assign(&image);
        }
    }
    out
}

/// The nodal rows `x` from the row `start` on. The rows before it follow as
/// those of the images of their nodes.
fn rows_from(x: ArrayView2<'_, f64>, start: usize, twist: Option<&Array2<f64>>) -> Array2<f64> {
    if x.is_empty() {
        return Array2::zeros(x.raw_dim());
    }
    if start == 0 {
        return x.to_owned();
    }
    let (before, after) = x.split_at(Axis(0), start);
    let images = turned_nodes(before, twist.map(|t| t.view()));
    concatenate![Axis(0), after, images]
}

/// The inverse of [`rows_from`].
fn rows_in_order(x: ArrayView2<'_, f64>, start: usize, twist: Option<&Array2<f64>>) -> Array2<f64> {
    if x.is_empty() {
        return Array2::zeros(x.raw_dim());
    }
    if start == 0 {
        return x.to_owned();
    }
    let (after, images) = x.split_at(Axis(0), x.nrows() - start);
    let before = turned_nodes(images, twist.map(|t| t.t()));
    concatenate![Axis(0), before, after]
}

/// What a solution leaves of its equations and constraints.
struct LeftOver {
    /// `K X + N Lambda - F`.
    residual: Array2<f64>,
    residual_norm: f64,
    /// Norm of `N^T X`.
    defect: f64,
    value_norm: f64,
    /// The residual relative to the sources.
    equation: f64,
    /// The defect relative to the solution.
    constraint: f64,
}

impl LeftOver {
    fn misses(&self) -> bool {
        exceeds(self.equation, 1e-8) || exceeds(self.constraint, 1e-10)
    }
}

impl<'a> CyclicChain<'a> {
    /// Factor the loop of `segments` in path order. `twist` is orthogonal in
    /// the metric of the nodes; without one the loop is periodic. `normals`
    /// holds one constraint per column over all nodes, jointly orthonormal
    /// to `1e-10`.
    pub fn new(
        segments: &'a [GaussianSegment],
        twist: Option<ArrayView2<'_, f64>>,
        normals: Option<ArrayView2<'_, f64>>,
    ) -> Result<Self, SaddleError> {
        let d = require_links(segments)?;
        let total = segments.len() * d;
        let twist = twist
            .map(|t| require_twist(t, d).map(|()| t.to_owned()))
            .transpose()?;
        let normals = require_normals(normals, total)?;
        let k = normals.ncols();
        let (first, open) = opened(segments, twist.as_ref(), &openings(normals.view(), d)?)?;
        let links = links_from(segments, first, twist.as_ref());
        let held = rows_from(normals.view(), first * d, twist.as_ref());
        let interior = open.interior_dimension();
        let turned = |block: &Array2<f64>| match &twist {
            Some(t) => gemm_dot2_nd(block.view(), t.view()),
            None => block.clone(),
        };
        let (leaving, arriving) = (&links[0], &links[links.len() - 1]);
        let mut closing = turned(arriving.right_endpoint());
        if let Some(t) = &twist {
            closing = gemm_dot2_nd(t.t(), closing.view());
        }
        closing += &leaving.a;
        let mut coupling = Array2::<f64>::zeros((interior, d + k));
        let mut response = coupling.clone();
        let outgoing = turned(&arriving.l);
        let mut correction = if interior == 0 {
            // Both ends of the only link are one node.
            let mut own = Array2::<f64>::zeros((d + k, d + k));
            own.slice_mut(s![..d, ..d])
                .assign(&(&outgoing + &outgoing.t()));
            own
        } else {
            let mut head = coupling.slice_mut(s![..d, ..d]);
            head -= &leaving.l.t();
            let mut foot = coupling.slice_mut(s![interior - d.., ..d]);
            foot -= &outgoing;
            coupling
                .slice_mut(s![.., d..])
                .assign(&held.slice(s![d.., ..]));
            response = open.solve_columns(coupling.view())?;
            gemm_dot2_nd(coupling.t(), response.view())
        };
        // The links have the unit of an inverse time and the constraints have
        // none, so the constraints take a power-of-two factor that balances the
        // border against the interior chain's response to them.
        let end = |link: &GaussianSegment| {
            magnitude(&link.a)
                .max(magnitude(&link.l))
                .max(magnitude(link.right_endpoint()))
        };
        let cap = magnitude(&closing).max(end(leaving)).max(end(arriving));
        let residual = magnitude(&(&closing - &correction.slice(s![..d, ..d])));
        let largest = |view: ArrayView2<'_, f64>| view.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let interior_response = if k == 0 {
            0.0
        } else {
            largest(correction.slice(s![d.., d..])).max(largest(response.slice(s![.., d..])))
        };
        let mut raw_scale = if interior_response > 0.0 {
            let anchor = residual.max((1.0 / interior_response).min(cap)).min(cap);
            (anchor.sqrt() / interior_response.sqrt()).min(cap)
        } else if residual > 0.0 {
            residual.min(cap)
        } else {
            cap
        };
        if k > 0 {
            let cross = largest(correction.slice(s![..d, d..]))
                .max(largest(correction.slice(s![d.., ..d])));
            if cross > 1.0 {
                raw_scale = raw_scale.min(cap / cross);
            }
        }
        let scale = pow_certified(2.0, log2_certified(raw_scale).round());
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SaddleError::Invalid(
                "closed-chain links must be finite and not zero".into(),
            ));
        }
        let held = held * scale;
        if k > 0 {
            coupling.slice_mut(s![.., d..]).mapv_inplace(|v| v * scale);
            response.slice_mut(s![.., d..]).mapv_inplace(|v| v * scale);
            correction
                .slice_mut(s![..d, d..])
                .mapv_inplace(|v| v * scale);
            correction
                .slice_mut(s![d.., ..d])
                .mapv_inplace(|v| v * scale);
            correction
                .slice_mut(s![d.., d..])
                .mapv_inplace(|v| (v * scale) * scale);
        }
        let mut border = Array2::<f64>::zeros((d + k, d + k));
        border.slice_mut(s![..d, ..d]).assign(&closing);
        border
            .slice_mut(s![..d, d..])
            .assign(&held.slice(s![..d, ..]));
        border
            .slice_mut(s![d.., ..d])
            .assign(&held.slice(s![..d, ..]).t());
        let unit = 64.0 * f64::EPSILON;
        let reduced = if k == 0 { d } else { total + k };
        let size = magnitude(&border);
        let rounding = unit * reduced as f64 * (size + magnitude(&correction));
        border -= &correction;
        // Each column of the response was found with errors of its own.
        let carried = open
            .elimination_error(response.view())
            .fold(0.0, |a: f64, v| a.max(*v));
        let asymmetry = magnitude(&(&border - &border.t()));
        if exceeds(asymmetry, rounding + carried) {
            return Err(SaddleError::Solver(format!(
                "closed-chain border asymmetry {asymmetry:e} exceeds its roundoff {:e}",
                rounding + carried
            )));
        }
        let (eigenvalues, eigenvectors) = exact_eigh(symmetrized(border.view()).view())?;
        let rounding = rounding + (d + k) as f64 * asymmetry;
        let size = (d + k) as f64 * size;
        let modes = gemm_dot2_nd(response.view(), eigenvectors.view());
        let errors = open.elimination_error(modes.view());
        let mut inertia = open.inertia();
        let mut logarithms = vec![open.log_abs_d(), -2.0 * k as f64 * ln_certified(scale)];
        for (&value, &error) in eigenvalues.iter().zip(&errors) {
            if !value.is_finite() {
                return Err(SaddleError::NonFinite("closed-chain border spectrum"));
            }
            // An eigenvalue `w^2 / m` far above the entries of the border
            // stands for an eigenvalue `m` of the interior chain close to
            // zero. The two change sign together and leave the loop as it
            // is. To become zero itself it needs a change of `m` larger than
            // `m` by the ratio of the sizes.
            let distance = value.abs() * (value.abs() / size - 1.0).max(1.0);
            if distance <= rounding + error {
                inertia.zero += 1;
                continue;
            }
            if value > 0.0 {
                inertia.positive += 1;
            } else {
                inertia.negative += 1;
            }
            logarithms.push(ln_certified(value.abs()));
        }
        if inertia.positive < k || inertia.negative < k {
            return Err(SaddleError::Solver(
                "the closed-chain border does not resolve its constraints".into(),
            ));
        }
        inertia.positive -= k;
        inertia.negative -= k;
        let determinant = CyclicDeterminant {
            log_abs_det: (inertia.zero == 0).then(|| exact_sum_f64(&logarithms)),
            inertia,
            dimension: total - k,
            codimension: k,
            duration: open.duration(),
        };
        Ok(Self {
            segments,
            first,
            open,
            twist,
            normals,
            scale,
            coupling,
            response,
            border: Pivot {
                eigenvectors,
                eigenvalues,
            },
            determinant,
        })
    }

    pub fn determinant(&self) -> &CyclicDeterminant {
        &self.determinant
    }

    /// `K x` over all nodes, without the constraints.
    pub fn apply(&self, x: ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        let total = self.normals.nrows();
        if x.nrows() != total {
            return Err(SaddleError::Shape(format!(
                "nodal block has {} rows, the loop {total}",
                x.nrows()
            )));
        }
        Ok(apply_links(self.segments, self.twist.as_ref(), x))
    }

    /// The response to `sources`, one per column, on the constraint planes.
    /// The equation and the constraints are checked against the links before
    /// the result is returned.
    pub fn solve(&self, sources: ArrayView2<'_, f64>) -> Result<CyclicSolution, SaddleError> {
        self.respond(sources).map(|(solution, _)| solution)
    }

    /// The solution `X`, and how far rounding may leave `sources^T X` from
    /// symmetric.
    fn respond(&self, sources: ArrayView2<'_, f64>) -> Result<(CyclicSolution, f64), SaddleError> {
        let d = self.open.block_dimension();
        let total = self.normals.nrows();
        if sources.nrows() != total || sources.ncols() == 0 {
            return Err(SaddleError::Shape(format!(
                "nodal sources are {} by {}, the loop has {total} coordinates",
                sources.nrows(),
                sources.ncols()
            )));
        }
        if sources.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("nodal sources"));
        }
        if self.determinant.inertia.zero > 0 {
            return Err(SaddleError::Solver(
                "the restricted closed chain is singular or unresolved".into(),
            ));
        }
        let source_size = frobenius(sources);
        let (mut solution, size) = self.eliminate(sources)?;
        let mut left = self.left_over(&solution, sources)?;
        // The rounding of `x` alone leaves this much of `K x`.
        let stiffest = self
            .segments
            .iter()
            .flat_map(|link| [&link.a, &link.l, link.right_endpoint()])
            .map(magnitude)
            .fold(0.0, f64::max);
        let rounding = 64.0 * f64::EPSILON * d as f64 * stiffest;
        let rounded = |left: &LeftOver| left.residual_norm <= rounding * left.value_norm;
        if left.misses() && !rounded(&left) {
            // A small pivot has cost digits. The solution for what is left
            // brings them back.
            let (more, _) = self.eliminate(left.residual.view())?;
            solution.values -= &more.values;
            solution.multipliers -= &more.multipliers;
            left = self.left_over(&solution, sources)?;
        }
        if left.misses() {
            let LeftOver {
                equation,
                constraint,
                ..
            } = left;
            return Err(SaddleError::Solver(
                if rounded(&left) && !exceeds(constraint, 1e-10) {
                    format!(
                        "the closed chain is almost singular: the curvature along one direction is {:.0e} of the largest, and rounding leaves {equation:.1e} of the source",
                        source_size / (left.value_norm * stiffest)
                    )
                } else {
                    format!(
                        "closed-chain response misses its equations by {equation:e} and its constraints by {constraint:e}"
                    )
                },
            ));
        }
        // With `R` the residual of the equations, `F^T X` is off from its
        // transpose by `X^T R - R^T X + Lambda^T (N^T X) - (N^T X)^T Lambda`
        // and by the rounding of its terms.
        let asymmetry = 64.0 * f64::EPSILON * total as f64 * source_size * size
            + 2.0
                * (left.value_norm * left.residual_norm
                    + frobenius(solution.multipliers.view()) * left.defect);
        Ok((solution, asymmetry))
    }

    /// The solution by one pass of block elimination, and the size of its
    /// terms.
    fn eliminate(
        &self,
        sources: ArrayView2<'_, f64>,
    ) -> Result<(CyclicSolution, f64), SaddleError> {
        let d = self.open.block_dimension();
        let k = self.normals.ncols();
        let start = self.first * d;
        let given = rows_from(sources, start, self.twist.as_ref());
        let mut right = Array2::<f64>::zeros((d + k, sources.ncols()));
        right
            .slice_mut(s![..d, ..])
            .assign(&given.slice(s![..d, ..]));
        let mut interior = self.open.solve_columns(given.slice(s![d.., ..]))?;
        let mut size = frobenius(interior.view());
        if !interior.is_empty() {
            right -= &gemm_dot2_nd(self.coupling.t(), interior.view());
        }
        let solved = self.border.solve(&right);
        size += frobenius(solved.view()) * (1.0 + frobenius(self.response.view()));
        if !interior.is_empty() {
            interior -= &gemm_dot2_nd(self.response.view(), solved.view());
        }
        let mut values = Array2::<f64>::zeros(sources.dim());
        values
            .slice_mut(s![..d, ..])
            .assign(&solved.slice(s![..d, ..]));
        values.slice_mut(s![d.., ..]).assign(&interior);
        let values = rows_in_order(values.view(), start, self.twist.as_ref());
        size += frobenius(values.view());
        let multipliers = if k == 0 {
            Array2::zeros((0, sources.ncols()))
        } else {
            solved.slice(s![d.., ..]).to_owned() * self.scale
        };
        Ok((
            CyclicSolution {
                values,
                multipliers,
            },
            size,
        ))
    }

    fn left_over(
        &self,
        solution: &CyclicSolution,
        sources: ArrayView2<'_, f64>,
    ) -> Result<LeftOver, SaddleError> {
        let values = solution.values.view();
        let mut residual = self.apply(values)? - sources;
        let mut defect = 0.0;
        if self.normals.ncols() > 0 {
            residual += &gemm_dot2_nd(self.normals.view(), solution.multipliers.view());
            defect = frobenius(gemm_dot2_nd(self.normals.t(), values).view());
        }
        let share = |part: f64, whole: f64| if whole > 0.0 { part / whole } else { part };
        let residual_norm = frobenius(residual.view());
        let source_size = frobenius(sources);
        let value_norm = frobenius(values);
        Ok(LeftOver {
            residual,
            residual_norm,
            defect,
            value_norm,
            equation: share(residual_norm, source_size),
            constraint: share(defect, value_norm.max(source_size / self.scale)),
        })
    }

    /// `F^T K^{-1} F` on the constraint planes for linear observables `F`,
    /// one per column. An indefinite loop keeps its signs: the result is the
    /// response of the determinant, not a covariance.
    pub fn inverse_projection(
        &self,
        features: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, SaddleError> {
        let (solution, tolerance) = self.respond(features)?;
        let projected = gemm_dot2_nd(features.t(), solution.values.view());
        let asymmetry = frobenius((&projected - &projected.t()).view());
        if exceeds(asymmetry, tolerance) {
            return Err(SaddleError::Solver(format!(
                "closed-chain response asymmetry {asymmetry:e} exceeds its roundoff {tolerance:e}"
            )));
        }
        Ok(symmetrized(projected.view()))
    }

    /// Covariance of the linear observables `features` under the Gaussian of
    /// a positive loop, `hbar F^T K^{-1} F`.
    pub fn covariance(
        &self,
        features: ArrayView2<'_, f64>,
        reduced_planck: f64,
    ) -> Result<Array2<f64>, SaddleError> {
        self.determinant.log_density(reduced_planck)?;
        Ok(self.inverse_projection(features)? * reduced_planck)
    }

    /// The diagonal blocks of `K^{-1}` on the constraint planes, one per
    /// node.
    ///
    /// Those of the open chain come from its factors by the recursion of
    /// Erisman and Tinney (Commun. ACM 18, 177 (1975),
    /// doi:10.1145/360680.360704), and the border adds its part to each. The
    /// time is linear in the number of nodes.
    pub fn inverse_diagonal_blocks(&self) -> Result<Vec<Array2<f64>>, SaddleError> {
        if self.determinant.inertia.zero > 0 {
            return Err(SaddleError::Solver(
                "the restricted closed chain is singular or unresolved".into(),
            ));
        }
        let d = self.open.block_dimension();
        let size = self.border.eigenvalues.len();
        let inverse = self.border.solve(&Array2::eye(size));
        let mut blocks = vec![symmetrized(inverse.slice(s![..d, ..d]))];
        for (j, own) in self.open.inverse_diagonal_blocks().iter().enumerate() {
            let local = self.response.slice(s![j * d..(j + 1) * d, ..]);
            let carried = gemm_dot2_nd(local, inverse.view());
            let block = own + &gemm_dot2_nd(carried.view(), local.t());
            blocks.push(symmetrized(block.view()));
        }
        let images = blocks.len() - self.first;
        if let Some(t) = &self.twist {
            for block in &mut blocks[images..] {
                *block = symmetrized(t.t().dot(&*block).dot(t).view());
            }
        }
        blocks.rotate_right(self.first);
        Ok(blocks)
    }
}

/// How a Gaussian rate responds to the Hessian of one node.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CurvatureInfluence {
    /// Derivative of the logarithm of the rate in each Hessian entry.
    pub gradient: Array2<f64>,
    /// The same on the complement of the measured directions.
    pub unmeasured: Array2<f64>,
    /// Unit direction whose rank-one curvature changes the rate most; zero
    /// when the measured directions leave nothing.
    pub direction: Array1<f64>,
    /// Largest eigenvalue of [`Self::unmeasured`] by magnitude.
    pub largest: f64,
    /// Frobenius norm of [`Self::unmeasured`].
    pub frobenius: f64,
}

/// Which curvature of a node is worth measuring next.
///
/// The Hessian `H` of a node enters the operator as `weight * H`, so a rate
/// proportional to `|det K|^(-1/2)` changes by
/// `d log k = -tr(G weight dH) / 2` with `G` the node's diagonal block of the
/// inverse ([`CyclicChain::inverse_diagonal_blocks`]). `measured` holds the
/// directions whose curvature is known, one orthonormal column each. The
/// result ranks directions; it bounds nothing about the unknown curvature.
pub fn nodal_curvature_influence(
    inverse: ArrayView2<'_, f64>,
    weight: f64,
    measured: ArrayView2<'_, f64>,
) -> Result<CurvatureInfluence, SaddleError> {
    let d = inverse.nrows();
    if d == 0 || inverse.ncols() != d {
        return Err(SaddleError::Shape(format!(
            "nodal inverse is {d} by {}",
            inverse.ncols()
        )));
    }
    let skew = frobenius((&inverse - &inverse.t()).view());
    if exceeds(skew, 1e-10 * frobenius(inverse)) {
        return Err(SaddleError::Invalid(
            "nodal inverse is not finite and symmetric".into(),
        ));
    }
    if !(weight > 0.0 && weight.is_finite()) {
        return Err(SaddleError::Invalid(
            "nodal time weight must be positive and finite".into(),
        ));
    }
    let known = measured.ncols();
    if measured.nrows() != d || known > d {
        return Err(SaddleError::Shape(format!(
            "measured directions are {} by {known} in dimension {d}",
            measured.nrows()
        )));
    }
    let gradient = symmetrized(inverse) * (-0.5 * weight);
    let mut projector = Array2::<f64>::eye(d);
    if known > 0 {
        if exceeds(frobenius(orthogonality(measured).0.view()), 1e-10) {
            return Err(SaddleError::Invalid(
                "measured directions must be orthonormal".into(),
            ));
        }
        projector -= &gemm_dot2_nd(measured, measured.t());
    }
    let mut out = CurvatureInfluence {
        gradient,
        unmeasured: Array2::zeros((d, d)),
        direction: Array1::zeros(d),
        largest: 0.0,
        frobenius: 0.0,
    };
    if known == d {
        return Ok(out);
    }
    let half = gemm_dot2_nd(projector.view(), out.gradient.view());
    out.unmeasured = symmetrized(gemm_dot2_nd(half.view(), projector.view()).view());
    out.frobenius = frobenius(out.unmeasured.view());
    let (values, vectors) = exact_eigh(out.unmeasured.view())?;
    let mut selected = 0;
    for (j, value) in values.iter().enumerate() {
        if value.abs() > out.largest {
            out.largest = value.abs();
            selected = j;
        }
    }
    if out.largest > 0.0 {
        let direction = projector.dot(&vectors.column(selected));
        let norm = direction.dot(&direction).sqrt();
        if norm == 0.0 {
            return Err(SaddleError::Solver(
                "the unmeasured direction is unresolved".into(),
            ));
        }
        out.direction = direction / norm;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_segment::exact_segment;
    use ndarray::array;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    fn links(hessians: &[Array2<f64>], durations: &[f64]) -> Vec<GaussianSegment> {
        hessians
            .iter()
            .zip(durations)
            .map(|(h, &t)| exact_segment(h.view(), t).unwrap())
            .collect()
    }

    fn uneven() -> Vec<GaussianSegment> {
        links(
            &[
                array![[2.0, 0.3], [0.3, 5.0]],
                array![[1.0, -0.2], [-0.2, 4.0]],
                array![[-0.6, 0.1], [0.1, 6.0]],
                array![[1.5, 0.4], [0.4, 3.0]],
            ],
            &[0.3, 0.5, 0.2, 0.4],
        )
    }

    fn rotation(angle: f64) -> Array2<f64> {
        let (s, c) = angle.sin_cos();
        array![[c, -s], [s, c]]
    }

    /// Two orthonormal constraints over the eight coordinates of `uneven`.
    fn planes() -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((8, 2));
        for i in 0..8 {
            out[(i, 0)] = 1.0 / 8.0_f64.sqrt();
            out[(i, 1)] = if i < 4 { 1.0 } else { -1.0 } / 8.0_f64.sqrt();
        }
        out
    }

    /// Two orthonormal constraints that move the third node most.
    fn leaning() -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((8, 2));
        for (i, value) in [0.1, 0.2, 0.0, -0.3, 0.9, 0.0, 0.2, 0.1]
            .into_iter()
            .enumerate()
        {
            out[(i, 0)] = value;
            // The next coordinate of the same node, and its opposite.
            out[(i ^ 1, 1)] = if i % 2 == 0 { value } else { -value };
        }
        out
    }

    #[test]
    fn an_almost_singular_loop_is_told_from_a_wrong_response() {
        let source = Array2::from_shape_fn((8, 1), |(i, _)| [1.0, 0.3, -0.2, 0.7][i % 4]);
        let respond = |curvature: f64, spoiled: f64| {
            let segments = links(&vec![array![[curvature]]; 8], &[0.7; 8]);
            let mut chain = CyclicChain::new(&segments, None, None).unwrap();
            chain.border.eigenvalues *= spoiled;
            chain
                .solve(source.view())
                .map_err(|error| error.to_string())
        };
        assert!(respond(1.0, 1.0).is_ok());
        // One more pass mends an elimination that is off by a millionth.
        let mended = respond(1.0, 1.0 + 1e-6).unwrap().values - respond(1.0, 1.0).unwrap().values;
        assert!(frobenius(mended.view()) < 1e-10);
        let wrong = respond(1.0, 1.1).unwrap_err();
        assert!(wrong.contains("misses its equations"), "{wrong}");
        let soft = respond(1e-10, 1.0).unwrap_err();
        assert!(soft.contains("almost singular"), "{soft}");
    }

    /// The operator as a dense matrix, from its action on the unit vectors.
    fn dense(chain: &CyclicChain<'_>) -> Array2<f64> {
        chain
            .apply(Array2::eye(chain.normals.nrows()).view())
            .unwrap()
    }

    /// `[[K, N], [N^T, 0]]`.
    fn bordered(k: &Array2<f64>, n: &Array2<f64>) -> Array2<f64> {
        let (total, count) = n.dim();
        let mut out = Array2::<f64>::zeros((total + count, total + count));
        out.slice_mut(s![..total, ..total]).assign(k);
        out.slice_mut(s![..total, total..]).assign(n);
        out.slice_mut(s![total.., ..total]).assign(&n.t());
        out
    }

    #[test]
    fn a_loop_of_exact_links_is_the_partition_function_on_any_mesh() {
        // Tr exp(-T H) = 1 / (2 sinh(w T / 2)) per mode, and an unstable mode
        // gives 4 sin^2(w T / 2) with one more negative direction at every
        // full period it passes.
        let hessian = array![[2.0, 0.3], [0.3, 5.0]];
        let durations = [0.3, 0.5, 0.2, 0.4, 0.1];
        let segments = links(&vec![hessian.clone(); 5], &durations);
        let chain = CyclicChain::new(&segments, None, None).unwrap();
        let (values, _) = exact_eigh(hessian.view()).unwrap();
        let expected: f64 = values
            .iter()
            .map(|v| 2.0 * (2.0 * (0.5 * 1.5 * v.sqrt()).sinh()).ln())
            .sum();
        let found = chain.determinant();
        assert!(close(found.log_abs_det.unwrap(), expected, 1e-13));
        assert_eq!(found.inertia.positive, 10);
        assert!(close(
            found.log_density(0.7).unwrap(),
            -0.5 * expected,
            1e-13
        ));
        for (count, negative) in [(6, 1), (7, 3), (12, 3), (13, 5)] {
            let segments = links(&vec![array![[-1.0]]; count], &vec![1.0; count]);
            let chain = CyclicChain::new(&segments, None, None).unwrap();
            let found = chain.determinant();
            let half = 0.5 * count as f64;
            assert!(close(
                found.log_abs_det.unwrap(),
                2.0 * (2.0 * half.sin().abs()).ln(),
                1e-10
            ));
            assert_eq!(found.inertia.negative, negative, "{count} links");
            assert!(found.log_density(1.0).is_err());
        }
    }

    #[test]
    fn a_rotated_closure_is_the_trace_with_a_rotation() {
        // Tr R(a) exp(-T H) = 1 / (2 cosh(w T) - 2 cos(a)) for an isotropic
        // oscillator in the plane.
        let (w, t, angle) = (1.3_f64, 1.5, 0.9_f64);
        let hessian = Array2::<f64>::eye(2) * (w * w);
        for durations in [vec![1.5], vec![0.6, 0.9], vec![0.3, 0.5, 0.2, 0.5]] {
            let segments = links(&vec![hessian.clone(); durations.len()], &durations);
            let chain = CyclicChain::new(&segments, Some(rotation(angle).view()), None).unwrap();
            let expected = -(2.0 * (w * t).cosh() - 2.0 * angle.cos()).ln();
            assert!(close(
                chain.determinant().log_density(1.0).unwrap(),
                expected,
                1e-13
            ));
        }
    }

    #[test]
    fn a_constrained_loop_does_not_depend_on_the_unit_of_time() {
        let (features, normals) = (Array2::<f64>::eye(8), planes());
        let solved = |segments: &[GaussianSegment]| {
            let chain = CyclicChain::new(segments, None, Some(normals.view())).unwrap();
            let response = chain.solve(features.view()).unwrap();
            let determinant = chain.determinant().clone();
            (determinant, response.values, response.multipliers)
        };
        let (determinant, values, multipliers) = solved(&uneven());
        for unit in [1e-16, 1e-8, 1e8, 1e16] {
            let segments: Vec<_> = uneven()
                .into_iter()
                .map(|link| GaussianSegment {
                    a: link.a / unit,
                    l: link.l / unit,
                    log_det_l: link.log_det_l - 2.0 * f64::ln(unit),
                    duration: link.duration * unit,
                    right_a: link.right_a.map(|a| a / unit),
                    ..link
                })
                .collect();
            let (found, moved, held) = solved(&segments);
            assert_eq!(found.inertia, determinant.inertia);
            // Six eigenvalues against the determinants of four links of two
            // coordinates.
            let shift = found.log_abs_det.unwrap() - determinant.log_abs_det.unwrap();
            assert!(close(shift, 2.0 * f64::ln(unit), 1e-12));
            assert!(magnitude(&(&moved / unit - &values)) < 1e-13);
            assert!(magnitude(&(&held - &multipliers)) < 1e-12);
        }
    }

    /// The chain opens on the first node. A link there that is far shorter
    /// than the one that arrives has much larger blocks, and the constraint
    /// scale has to balance the border against the interior response.
    #[test]
    fn a_short_opening_link_keeps_its_determinant() {
        let hessian = array![[1.5]];
        let mut normals = Array2::<f64>::zeros((4, 1));
        for i in 0..4 {
            normals[(i, 0)] = if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        for durations in [
            [1e-8, 0.4, 0.3, 0.5],
            [0.4, 0.3, 0.5, 1e-8],
            [0.4, 1e-8, 0.3, 0.5],
        ] {
            let segments = links(&vec![hessian.clone(); 4], &durations);
            let chain = CyclicChain::new(&segments, None, Some(normals.view())).unwrap();
            let (values, _) = exact_eigh(bordered(&dense(&chain), &normals).view()).unwrap();
            let expected = values.iter().map(|v| v.abs().ln()).sum::<f64>()
                - segments.iter().map(|link| link.log_det_l).sum::<f64>();
            let found = chain.determinant();
            assert_eq!(found.inertia.zero, 0);
            assert!(close(found.log_abs_det.unwrap(), expected, 1e-8));
        }
    }

    /// A soft link at one end beside stiff interior links keeps both its
    /// determinant and its bordered solves, across units of time.
    #[test]
    fn a_soft_end_beside_a_stiff_interior_keeps_its_constraints_and_solve() {
        let mut alt = Array2::zeros((4, 1));
        for i in 0..4 {
            alt[(i, 0)] = if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        let ones = Array2::from_elem((4, 1), 0.5);
        for (h, durations, normals, check_solve, tol) in [
            (1e-8, [1e-4, 1e-4, 1e-4, 1e4], &alt, false, 1e-5),
            (0.0, [1e8, 0.4, 0.3, 0.5], &ones, true, 1e-11),
            (0.0, [0.4, 0.3, 0.5, 1e8], &ones, true, 1e-11),
            (0.0, [1e-4, 1e4, 1e-4, 1e-4], &ones, true, 1e-11),
            (1.5, [1e-6, 0.4, 0.3, 0.5], &alt, true, 1e-7),
            (1.5, [1e-8, 0.4, 0.3, 0.5], &alt, false, 1e-6),
        ] {
            let mut reference = None;
            for unit in [1.0, 1e-16, 1e16] {
                let scaled_h = vec![array![[h / (unit * unit)]]; 4];
                let scaled_dt = durations.map(|d| d * unit);
                let segments = links(&scaled_h, &scaled_dt);
                let chain = CyclicChain::new(&segments, None, Some(normals.view())).unwrap();
                let found = chain.determinant();
                assert_eq!(found.inertia.zero, 0);
                let log_det = found.log_abs_det.unwrap() - unit.ln();
                if unit == 1.0 {
                    let (values, _) = exact_eigh(bordered(&dense(&chain), normals).view()).unwrap();
                    let expected = values.iter().map(|v| v.abs().ln()).sum::<f64>()
                        - segments.iter().map(|link| link.log_det_l).sum::<f64>();
                    assert!(
                        close(log_det, expected, tol),
                        "{durations:?}: {log_det} {expected}"
                    );
                    reference = Some(log_det);
                } else {
                    assert!(
                        close(log_det, reference.unwrap(), tol),
                        "{durations:?} at {unit:e}: {log_det} {:?}",
                        reference
                    );
                }
                if check_solve {
                    let rhs = Array2::eye(4) / unit;
                    let solution = chain.solve(rhs.view()).unwrap();
                    assert!(solution.values.iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    /// Two nodes share the top of the hill. The other opening lies past that
    /// level stretch, on every rotation of the heights.
    #[test]
    fn a_level_top_opens_beyond_its_hill() {
        let heights = [0.1, 5.0, 5.0, 1.0, 0.01, 3.0, 4.0, 2.0];
        let nodes = heights.len();
        for shift in 0..nodes {
            let mut normals = Array2::zeros((nodes, 1));
            let mut level = Vec::new();
            for j in 0..nodes {
                let height = heights[(j + shift) % nodes];
                normals[(j, 0)] = height;
                if height == 5.0 {
                    level.push(j);
                }
            }
            let found = openings(normals.view(), 1).unwrap();
            assert_eq!(found.len(), 2, "shift {shift}: {found:?}");
            assert_ne!(found[0], found[1], "shift {shift}");
            let both = level.contains(&found[0]) && level.contains(&found[1]);
            assert!(
                !both,
                "shift {shift}: {found:?} are both nodes of the level top {level:?}"
            );
        }
    }

    /// A bounce passes its fastest place twice, once on each side of the turn. A
    /// chain that opens behind the turn comes back to it with the velocity as its
    /// solution, and that is zero there.
    #[test]
    fn a_long_bounce_opens_on_either_side_of_its_turn() {
        let (count, step) = (216, 0.2);
        let rest = count / 2;
        // The velocity of the cubic well's bounce, `j` nodes after its turn, less
        // that of the next bounce.
        let velocity = |j: usize| {
            let speed = |j: usize| {
                let half = 0.5 * step * j as f64;
                half.sinh() * half.cosh().powi(-3)
            };
            if j == 0 {
                0.0
            } else {
                speed(j) - speed(count - j)
            }
        };
        // The curvature for which that velocity is a zero mode of the loop.
        let diagonal = |j: usize| match j {
            0 => (2.0 - 2.0 * step * step) / step,
            _ if j == rest => (2.0 + step * step) / step,
            _ => (velocity(j - 1) + velocity((j + 1) % count)) / (velocity(j) * step),
        };
        let mut found = Vec::new();
        for start in 0..count {
            let node = |j: usize| (j + start) % count;
            let segments: Vec<_> = (0..count)
                .map(|j| GaussianSegment {
                    a: array![[0.5 * diagonal(node(j))]],
                    l: array![[1.0 / step]],
                    log_det_l: -step.ln(),
                    duration: step,
                    minimum_caustic_distance: f64::INFINITY,
                    right_a: Some(array![[0.5 * diagonal(node(j + 1))]]),
                })
                .collect();
            let phase = Array2::from_shape_fn((count, 1), |(j, _)| velocity(node(j)));
            let phase = &phase / frobenius(phase.view());
            let chain = CyclicChain::new(&segments, None, Some(phase.view())).unwrap();
            assert!(chain.open.smallest_pivot() > CLEAR_PIVOT, "{start}");
            let determinant = chain.determinant();
            assert_eq!(determinant.inertia.negative, 1, "{start}");
            found.push(determinant.log_abs_det.unwrap());
        }
        assert!(
            found.iter().all(|&v| close(v, found[0], 1e-10)),
            "{found:?}"
        );
    }

    /// A quarter of the period of an unstable link leaves no diagonal block.
    #[test]
    fn a_link_of_a_quarter_period_keeps_its_constraints() {
        let segments = links(
            &vec![array![[-1.0]]; 3],
            &[0.5 * std::f64::consts::PI, 0.3, 0.4],
        );
        let normals = array![[0.6], [0.0], [0.8]];
        let chain = CyclicChain::new(&segments, None, Some(normals.view())).unwrap();
        let basis = array![[0.8, 0.0], [0.0, 1.0], [-0.6, 0.0]];
        let (values, _) = exact_eigh(basis.t().dot(&dense(&chain)).dot(&basis).view()).unwrap();
        let expected: f64 = values.iter().map(|v| v.abs().ln()).sum::<f64>()
            - segments.iter().map(|link| link.log_det_l).sum::<f64>();
        assert!(close(
            chain.determinant().log_abs_det.unwrap(),
            expected,
            1e-12
        ));
    }

    #[test]
    fn a_free_loop_is_resolved_once_its_centre_is_fixed() {
        // The cycle Laplacian over h has nonzero eigenvalues whose product is
        // N^2 / h^(N-1), so the normalised restricted determinant is N T.
        let (count, h) = (7usize, 0.2);
        let segments = links(&vec![array![[0.0]]; count], &vec![h; count]);
        let open = CyclicChain::new(&segments, None, None).unwrap();
        assert_eq!(open.determinant().inertia.zero, 1);
        assert_eq!(open.determinant().log_abs_det, None);
        assert!(open.solve(Array2::ones((count, 1)).view()).is_err());
        assert!(open.inverse_diagonal_blocks().is_err());
        let centre = Array2::from_elem((count, 1), 1.0 / (count as f64).sqrt());
        let fixed = CyclicChain::new(&segments, None, Some(centre.view())).unwrap();
        let found = fixed.determinant();
        let total = count as f64 * h;
        assert!(close(
            found.log_abs_det.unwrap(),
            (count as f64 * total).ln(),
            1e-13
        ));
        assert_eq!(found.inertia.positive, count - 1);
        assert_eq!((found.dimension, found.codimension), (count - 1, 1));
        // The centre takes its Gaussian width out of the density.
        let scale = 2.0 * std::f64::consts::PI * 0.4;
        assert!(close(
            found.log_density(0.4).unwrap(),
            -0.5 * (count as f64 * total * scale).ln(),
            1e-13
        ));
    }

    #[test]
    fn constraints_and_twist_agree_with_the_dense_bordered_matrix() {
        let segments = uneven();
        for (twist, (n, first)) in [None, Some(rotation(0.7))]
            .into_iter()
            .flat_map(|twist| [(planes(), 0), (leaning(), 2)].map(|n| (twist.clone(), n)))
        {
            let view = twist.as_ref().map(|t| t.view());
            let chain = CyclicChain::new(&segments, view, Some(n.view())).unwrap();
            assert_eq!(chain.first, first);
            let k = dense(&chain);
            assert!((&k - &k.t()).iter().all(|v| v.abs() < 1e-13));
            let (values, vectors) = exact_eigh(bordered(&k, &n).view()).unwrap();
            let found = chain.determinant();
            let log_det_l: f64 = segments.iter().map(|link| link.log_det_l).sum();
            let expected: f64 = values.iter().map(|v| v.abs().ln()).sum::<f64>() - log_det_l;
            assert!(close(found.log_abs_det.unwrap(), expected, 1e-12));
            assert_eq!(
                found.inertia.negative + 2,
                values.iter().filter(|v| **v < 0.0).count()
            );
            assert_eq!(
                found.inertia.positive + 2,
                values.iter().filter(|v| **v > 0.0).count()
            );
            let scaled = &vectors / &values.view().insert_axis(ndarray::Axis(0));
            let inverse = scaled.dot(&vectors.t());
            let sources = Array2::from_shape_fn((8, 3), |(i, j)| ((i + 2 * j) as f64).sin());
            let solution = chain.solve(sources.view()).unwrap();
            let whole = inverse.slice(s![.., ..8]).dot(&sources);
            assert!(
                (&solution.values - &whole.slice(s![..8, ..]))
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
            assert!(
                (&solution.multipliers - &whole.slice(s![8.., ..]))
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
            let projected = chain.inverse_projection(sources.view()).unwrap();
            assert!(
                (&projected - &sources.t().dot(&whole.slice(s![..8, ..])))
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
            for (j, block) in chain.inverse_diagonal_blocks().unwrap().iter().enumerate() {
                let exact = inverse.slice(s![2 * j..2 * j + 2, 2 * j..2 * j + 2]);
                assert!((block - &exact).iter().all(|v| v.abs() < 1e-12));
            }
        }
    }

    /// A loop of springs whose zero mode is the velocity of the bounce
    /// `sech^2(t / 2)`, on the plane across it. The velocity moves the well by
    /// `exp(-15)` only: opened there, the loop has a pivot of its square.
    #[test]
    fn an_instanton_has_one_determinant_wherever_it_begins() {
        let (count, step) = (200, 0.15_f64);
        for start in [0, 91, 100] {
            let velocity = |j: usize| -> f64 {
                let place = ((j + start) % count) as f64 + 0.5 - 0.5 * count as f64;
                let half = [-1.0, 0.0, 1.0].map(|k| 0.5 * step * (place + k * count as f64));
                half.map(|t| t.tanh() * t.cosh().powi(-2)).iter().sum()
            };
            let end = |j: usize| {
                let beside = velocity(j + count - 1) + velocity(j + 1);
                array![[0.5 * beside / velocity(j) / step]]
            };
            let segments: Vec<_> = (0..count)
                .map(|j| GaussianSegment {
                    a: end(j),
                    l: array![[1.0 / step]],
                    log_det_l: -step.ln(),
                    duration: step,
                    minimum_caustic_distance: f64::INFINITY,
                    right_a: Some(end(j + 1)),
                })
                .collect();
            let normal = Array2::from_shape_fn((count, 1), |(j, _)| velocity(j));
            let normal = &normal / frobenius(normal.view());
            let chain = CyclicChain::new(&segments, None, Some(normal.view())).unwrap();
            assert!(
                chain
                    .apply(normal.view())
                    .unwrap()
                    .iter()
                    .all(|v| v.abs() < 1e-14)
            );
            let (values, _) = exact_eigh(bordered(&dense(&chain), &normal).view()).unwrap();
            // The border adds the values one and minus one.
            let expected: f64 = values.iter().map(|v| v.abs().ln()).sum();
            let expected = expected + count as f64 * step.ln();
            let found = chain.determinant();
            assert!(close(found.log_abs_det.unwrap(), expected, 1e-12));
            assert_eq!((found.inertia.negative, found.inertia.zero), (1, 0));
        }
    }

    #[test]
    fn a_loop_opened_at_a_conjugate_point_keeps_its_determinant() {
        // Held at one node, the unstable mode of unit frequency is singular
        // at a total duration of pi. The closed loop has the determinant
        // 4 sin^2(T / 2) there and nothing special.
        let count = 64;
        for offset in [1e-12, -1e-12] {
            let step = (std::f64::consts::PI + offset) / count as f64;
            let segments = links(&vec![array![[-1.0]]; count], &vec![step; count]);
            let chain = CyclicChain::new(&segments, None, None).unwrap();
            let found = chain.determinant();
            assert_eq!(found.inertia.negative, 1, "{offset:e}");
            assert!(close(found.log_abs_det.unwrap(), 4.0_f64.ln(), 1e-10));
        }
    }

    #[test]
    fn a_zero_mode_beside_a_small_pivot_stays_unresolved() {
        // With a time t in the unstable and s in the stable mode of unit
        // frequency the loop has the determinant 2 cosh(s) cos(t) - 2. Its
        // zero mode leaves the border with the rounding of a pivot of 1e6,
        // far above that of the entries of the border.
        let s: f64 = 0.7;
        let t = 2.0 * std::f64::consts::PI - (1.0 / s.cosh()).acos();
        let quarter = std::f64::consts::FRAC_PI_2;
        let rest = 0.5 * (t - 2.0 * quarter + 1e-6);
        let segments = links(
            &[-1.0, -1.0, -1.0, -1.0, 1.0].map(|h| array![[h]]),
            &[quarter, quarter - 1e-6, rest, rest, s],
        );
        let open = CyclicChain::new(&segments, None, None).unwrap();
        assert_eq!(open.determinant().inertia.zero, 1);
        assert_eq!(open.determinant().log_abs_det, None);
        let centre = Array2::from_elem((5, 1), 1.0 / 5.0_f64.sqrt());
        let fixed = CyclicChain::new(&segments, None, Some(centre.view())).unwrap();
        assert_eq!(fixed.determinant().inertia.zero, 0);
        let (values, _) = exact_eigh(bordered(&dense(&fixed), &centre).view()).unwrap();
        let log_det_l: f64 = segments.iter().map(|link| link.log_det_l).sum();
        let expected: f64 = values.iter().map(|v| v.abs().ln()).sum::<f64>() - log_det_l;
        assert!((fixed.determinant().log_abs_det.unwrap() - expected).abs() < 1e-9);
    }

    #[test]
    fn a_small_pivot_inside_the_loop_costs_digits_and_not_the_loop() {
        // Two links that meet just before a conjugate point leave a pivot of
        // 1e-6 and make the next one 1e6. The elimination keeps ten digits
        // of the loop, and its products are symmetric to ten digits.
        let turn = rotation(0.4);
        let soft = turn.dot(&array![[-1.0, 0.0], [0.0, 2.0]]).dot(&turn.t());
        let quarter = std::f64::consts::FRAC_PI_2;
        let segments = links(
            &[
                soft.clone(),
                soft,
                array![[1.0, -0.2], [-0.2, 4.0]],
                array![[-0.6, 0.1], [0.1, 6.0]],
            ],
            &[quarter, quarter - 1e-6, 0.5, 0.2],
        );
        let log_det_l: f64 = segments.iter().map(|link| link.log_det_l).sum();
        let sources = Array2::from_shape_fn((8, 3), |(i, j)| ((i + 2 * j) as f64).sin());
        for normals in [Array2::<f64>::zeros((8, 0)), planes()] {
            let view = (normals.ncols() > 0).then(|| normals.view());
            let chain = CyclicChain::new(&segments, None, view).unwrap();
            let (values, vectors) = exact_eigh(bordered(&dense(&chain), &normals).view()).unwrap();
            let expected: f64 = values.iter().map(|v| v.abs().ln()).sum::<f64>() - log_det_l;
            let found = chain.determinant();
            assert!((found.log_abs_det.unwrap() - expected).abs() < 1e-9);
            assert_eq!(
                found.inertia.negative + normals.ncols(),
                values.iter().filter(|v| **v < 0.0).count()
            );
            let scaled = &vectors / &values.view().insert_axis(ndarray::Axis(0));
            let inverse = scaled.dot(&vectors.t());
            let whole = inverse.slice(s![..8, ..8]).dot(&sources);
            let solution = chain.solve(sources.view()).unwrap();
            assert!((&solution.values - &whole).iter().all(|v| v.abs() < 1e-9));
            let projected = chain.inverse_projection(sources.view()).unwrap();
            assert!(
                (&projected - &sources.t().dot(&whole))
                    .iter()
                    .all(|v| v.abs() < 1e-9)
            );
        }
    }

    #[test]
    fn the_influence_is_the_derivative_of_the_logarithm_of_the_rate() {
        let segments = uneven();
        let n = planes();
        let chain = CyclicChain::new(&segments, None, Some(n.view())).unwrap();
        let blocks = chain.inverse_diagonal_blocks().unwrap();
        let measured = array![[0.6], [0.8]];
        let (node, weight, step) = (2, 0.3, 1e-5);
        let found =
            nodal_curvature_influence(blocks[node].view(), weight, measured.view()).unwrap();
        let log_rate = |row: usize, column: usize, change: f64| {
            let mut changed = segments.clone();
            changed[node].right_a = Some(changed[node].right_endpoint().clone());
            changed[node].a[(row, column)] += 0.5 * weight * change;
            changed[node].a[(column, row)] += 0.5 * weight * change;
            let chain = CyclicChain::new(&changed, None, Some(n.view())).unwrap();
            -0.5 * chain.determinant().log_abs_det.unwrap()
        };
        for (row, column) in [(0, 0), (0, 1), (1, 1)] {
            let slope = (log_rate(row, column, step) - log_rate(row, column, -step)) / (2.0 * step);
            assert!(close(found.gradient[(row, column)], slope, 1e-8));
        }
        // One direction is left, so it carries the whole response.
        assert!(found.direction.dot(&measured.column(0)).abs() < 1e-15);
        let along = found.direction.dot(&found.gradient.dot(&found.direction));
        assert!(close(found.largest, along.abs(), 1e-13));
        assert!(close(found.frobenius, found.largest, 1e-13));
        let nothing =
            nodal_curvature_influence(blocks[node].view(), weight, Array2::eye(2).view()).unwrap();
        assert_eq!(nothing.largest, 0.0);
        assert!(nothing.direction.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn unusable_closures_are_refused() {
        let segments = uneven();
        assert!(CyclicChain::new(&[], None, None).is_err());
        let sheared = array![[1.0, 0.1], [0.0, 1.0]];
        assert!(CyclicChain::new(&segments, Some(sheared.view()), None).is_err());
        assert!(CyclicChain::new(&segments, Some(Array2::eye(3).view()), None).is_err());
        let mut uneven_planes = planes();
        uneven_planes[(0, 0)] += 1e-3;
        assert!(CyclicChain::new(&segments, None, Some(uneven_planes.view())).is_err());
        assert!(CyclicChain::new(&segments, None, Some(Array2::eye(3).view())).is_err());
        let chain = CyclicChain::new(&segments, None, Some(planes().view())).unwrap();
        assert!(chain.solve(Array2::zeros((3, 1)).view()).is_err());
        assert!(chain.apply(Array2::zeros((3, 1)).view()).is_err());
        let skewed = array![[1.0, 0.1], [0.0, 1.0]];
        let none = Array2::<f64>::zeros((2, 0));
        assert!(nodal_curvature_influence(skewed.view(), 1.0, none.view()).is_err());
        assert!(nodal_curvature_influence(Array2::eye(2).view(), 0.0, none.view()).is_err());
    }
}
