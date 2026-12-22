//! What a search for a stationary path needs besides its action.
//!
//! A search moves the nodes of a path on the planes of its
//! [`PathConstraints`] until the forces of a [`PathSurface`] vanish along it.
//! [`optimize_arc`](crate::optimize_arc) and
//! [`optimize_ring`](crate::optimize_ring) are such searches.

use ndarray::{Array1, Array2, ArrayView2, s};

use crate::PointSurface;
use crate::error::SaddleError;
use crate::gaussian_segment::{exceeds, frobenius, require_symmetric};
use crate::harmonic_reference::PotentialEvaluation;

/// A surface that has a Hessian for every point of a path.
///
/// The searches take it in the coordinates of their action: mass-weighted and
/// relative to the centre of the well, with energies above its bottom.
/// [`WeightedSurface`](crate::WeightedSurface) brings a surface of Cartesian
/// points there.
pub trait PathSurface: PointSurface {
    /// A Hessian for each row of `points`, used to propose steps. It may be
    /// that of a model; the search converges on the values of the surface
    /// whatever it is.
    fn search_hessians(&self, points: ArrayView2<'_, f64>)
    -> Result<Vec<Array2<f64>>, SaddleError>;
}

/// Linear conditions `N^T q = target` on the nodes of a path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathConstraints {
    normals: Array2<f64>,
    target: Array1<f64>,
}

impl PathConstraints {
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
            return Err(SaddleError::NonFinite("path constraints"));
        }
        let defect = normals.t().dot(&normals) - Array2::<f64>::eye(count);
        if exceeds(frobenius(defect.view()), 1e-10) {
            return Err(SaddleError::Invalid(
                "path constraints must be jointly orthonormal".into(),
            ));
        }
        Ok(Self { normals, target })
    }

    /// No condition on `total` coordinates.
    pub(crate) fn none(total: usize) -> Self {
        Self {
            normals: Array2::zeros((total, 0)),
            target: Array1::zeros(0),
        }
    }

    pub fn normals(&self) -> &Array2<f64> {
        &self.normals
    }

    /// The normals when there is a condition.
    pub(crate) fn planes(&self) -> Option<ArrayView2<'_, f64>> {
        (self.normals.ncols() > 0).then(|| self.normals.view())
    }

    /// The condition `column` alone.
    pub(crate) fn only(&self, column: usize) -> Self {
        Self {
            normals: self.normals.slice(s![.., column..=column]).to_owned(),
            target: self.target.slice(s![column..=column]).to_owned(),
        }
    }

    pub(crate) fn set_target(&mut self, column: usize, target: f64) {
        self.target[column] = target;
    }

    pub fn target(&self) -> &Array1<f64> {
        &self.target
    }

    /// `N^T v`: the components of nodal vectors along the normals. For the
    /// gradient of an action these are the forces that hold the path on its
    /// planes.
    pub fn components(&self, v: &[Array1<f64>]) -> Array1<f64> {
        self.normals.t().dot(&flat(v))
    }

    /// `target - N^T q`: what a step still has to correct.
    pub fn defect(&self, q: &[Array1<f64>]) -> Array1<f64> {
        &self.target - &self.components(q)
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
        let along = self.normals.dot(&self.components(v));
        blocks(&(flat(v) - along), v.len())
    }
}

/// Work done by a search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PathSearchCounts {
    /// Points at which the surface was evaluated.
    pub evaluations: usize,
    /// Batches in which they were evaluated.
    pub batches: usize,
    pub search_hessians: usize,
    /// Hessian-vector products of the surface, analytic or not.
    pub hessian_actions: usize,
    /// Accepted steps.
    pub steps: usize,
}

/// Why a search ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathSearchStatus {
    Converged,
    IterationLimit,
    /// The path is stationary on the planes of its constraints, and they hold
    /// it against a force above the tolerance.
    Held,
    /// No fraction of the last step lowered the residuals.
    NoDescent,
    /// The path reached the largest displacement it was allowed.
    TrustBoundary,
    /// The equations of a step could not be solved.
    Unresolved(String),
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

pub(crate) fn norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

pub(crate) fn largest_norm<'a>(points: impl IntoIterator<Item = &'a Array1<f64>>) -> f64 {
    points.into_iter().map(norm).fold(0.0, f64::max)
}

/// One point per row.
pub(crate) fn stacked(points: &[Array1<f64>]) -> Array2<f64> {
    let columns = points.first().map_or(0, Array1::len);
    let mut out = Array2::zeros((points.len(), columns));
    for (mut row, point) in out.rows_mut().into_iter().zip(points) {
        row.assign(point);
    }
    out
}

/// The surface at every point, with the dimensions checked.
pub(crate) fn evaluate_points<S: PointSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
) -> Result<Vec<PotentialEvaluation>, SaddleError> {
    let values = surface.eval_batch(stacked(points).view())?;
    if values.len() != points.len()
        || values
            .iter()
            .zip(points)
            .any(|((_, gradient), point)| gradient.len() != point.len())
    {
        return Err(SaddleError::Shape(format!(
            "the surface does not return one gradient for each of {} points",
            points.len()
        )));
    }
    if values
        .iter()
        .any(|(energy, gradient)| !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()))
    {
        return Err(SaddleError::NonFinite("surface along a path"));
    }
    Ok(values
        .into_iter()
        .map(|(energy, gradient)| PotentialEvaluation { energy, gradient })
        .collect())
}

/// `H(q_j) v_j` of the surface itself at every point: its own products when
/// it has them, else central differences of its gradients in one batch, with
/// the longest displacement `step`.
pub(crate) fn hessian_products<S: PointSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
    directions: &[Array1<f64>],
    step: f64,
    counts: &mut PathSearchCounts,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    counts.hessian_actions += points.len();
    let own = points
        .iter()
        .zip(directions)
        .map(|(q, v)| surface.hessian_vector(q.view(), v.view()))
        .collect::<Result<Option<Vec<_>>, _>>()?;
    let products = match own {
        Some(products) => products,
        None => {
            let longest = largest_norm(directions);
            if longest == 0.0 {
                return Ok(directions.to_vec());
            }
            let scale = step / longest;
            let probes: Vec<_> = points
                .iter()
                .zip(directions)
                .flat_map(|(q, v)| [q + &(v * scale), q - &(v * scale)])
                .collect();
            let measured = evaluate_points(surface, &probes)?;
            counts.evaluations += probes.len();
            counts.batches += 1;
            measured
                .chunks_exact(2)
                .map(|pair| (&pair[0].gradient - &pair[1].gradient) / (2.0 * scale))
                .collect()
        }
    };
    if products
        .iter()
        .zip(directions)
        .any(|(product, v)| product.len() != v.len())
    {
        return Err(SaddleError::Shape(
            "a Hessian-vector product has another dimension than its vector".into(),
        ));
    }
    if products.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Hessian-vector products of a path"));
    }
    Ok(products)
}

/// The search Hessian at every point, checked.
pub(crate) fn hessians_at<S: PathSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
) -> Result<Vec<Array2<f64>>, SaddleError> {
    let hessians = surface.search_hessians(stacked(points).view())?;
    if hessians.len() != points.len() {
        return Err(SaddleError::Shape(format!(
            "{} search Hessians for {} points",
            hessians.len(),
            points.len()
        )));
    }
    for hessian in &hessians {
        require_symmetric(hessian.view(), "search Hessian")?;
    }
    Ok(hessians)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn the_constraint_planes_are_met_and_split_off() {
        // Two orthonormal conditions on four nodes, the first on the ends.
        let mut normals = Array2::zeros((8, 2));
        normals[(0, 0)] = 0.6;
        normals[(6, 0)] = 0.8;
        normals[(3, 1)] = 1.0;
        let planes = PathConstraints::new(normals, array![0.1, 0.15]).unwrap();
        let mut q = vec![
            array![0.2, -0.1],
            array![0.5, 0.1],
            array![0.9, 0.3],
            array![0.1, 0.2],
        ];
        planes.enforce(&mut q);
        assert!(planes.defect(&q).iter().all(|v| v.abs() < 1e-15));
        let origin = planes.origin(4);
        assert!(planes.defect(&origin).iter().all(|v| v.abs() < 1e-15));
        assert!((flat(&origin).dot(&flat(&origin)) - 0.01 - 0.0225).abs() < 1e-15);
        let force = vec![
            array![1.0, -2.0],
            array![0.3, 0.7],
            array![-1.1, 0.4],
            array![2.0, 0.6],
        ];
        let tangent = flat(&planes.tangent(&force));
        let along = planes.normals().t().dot(&tangent);
        assert!(along.iter().all(|v| v.abs() < 1e-14));
        assert!((tangent.dot(&(flat(&force) - &tangent))).abs() < 1e-14);
        for (normals, target) in [
            (Array2::zeros((8, 0)), array![]),
            (Array2::zeros((8, 1)), array![0.0]),
            (Array2::eye(8), array![0.0]),
            (Array2::from_elem((1, 1), f64::NAN), array![0.0]),
        ] {
            assert!(PathConstraints::new(normals, target).is_err());
        }
    }
}
