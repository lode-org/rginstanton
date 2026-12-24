//! Models of a surface that learn from what a search measures.
//!
//! A search on a [`LearnedSurface`] moves its path on the model, measures the
//! surface itself at the points it chooses, and hands the values back to the
//! model. The model proposes; whether a path is stationary is decided on the
//! surface alone. [`optimize_learned_line_neb`](crate::optimize_learned_line_neb)
//! is such a search.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::SaddleError;
use crate::{BandSurface, PointSurface};

/// A model of a surface that takes in measurements of it.
///
/// All methods take `&self`, as those of [`PointSurface`] do: a model keeps
/// its data behind a lock.
pub trait LearnedSurface: PointSurface {
    /// Take in the energies and gradients measured at the rows of `points`.
    ///
    /// The model keeps what it was given before; a point may come twice. The
    /// rows of `focus` are the points a search asks for next. A model that
    /// cannot keep everything keeps what was measured closest to them. There
    /// may be no new point, only another focus.
    fn learn(
        &self,
        points: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
        focus: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError>;

    /// How uncertain the model is about its values at `points`, `None` when it
    /// cannot tell.
    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        let _ = points;
        Ok(None)
    }

    /// Covariance of the errors of the model at `points`, `None` when it cannot
    /// tell.
    ///
    /// With `n` points of `d` coordinates the matrix has `n (1 + d)` rows: the
    /// energies of all points come first, then component 0 of all gradients,
    /// and so on. So the energy of point `p` is row `p`, and component `c` of
    /// its gradient is row `(1 + c) n + p`.
    fn covariance(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        let _ = points;
        Ok(None)
    }

    /// Distance from each of `points` to the closest measured one, in lengths
    /// over which the surface of the model changes, `None` when it has no such
    /// length.
    fn distances(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        let _ = points;
        Ok(None)
    }
}

/// `covariance` is one of the energies and gradients at `points` points of `d`
/// coordinates, in the order of [`LearnedSurface::covariance`].
pub(crate) fn require_covariance(
    covariance: ArrayView2<'_, f64>,
    points: usize,
    d: usize,
) -> Result<(), SaddleError> {
    let order = points * (1 + d);
    if covariance.dim() != (order, order) {
        return Err(SaddleError::Shape(format!(
            "a covariance of {} by {} for the energies and gradients of {points} points in {d} coordinates",
            covariance.nrows(),
            covariance.ncols()
        )));
    }
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("covariance of a surface"));
    }
    Ok(())
}

/// Variances of a model, one row per point.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceVariance {
    /// Variance of the energy.
    pub energies: Array1<f64>,
    /// Variance of every component of the gradient.
    pub gradients: Array2<f64>,
}

/// A node of a path and its part in the uncertainty of the path's forces.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct NodeUncertainty {
    /// Row of the node.
    pub node: usize,
    /// Variance that a measurement at the node would remove.
    pub variance: f64,
}

/// The nodes of a path at which a measurement tells most about its forces.
///
/// The potential part of the gradient of a path action is `w_j g(q_j)` on node
/// `j`, with `g` the gradient of the surface. Its variance summed over the
/// path is `sum_j w_j^2 tr cov g(q_j)`, whatever the correlation between the
/// nodes, so every node contributes `weights[j]^2 variances[j]`. Nodes at the
/// same point, as on a path that returns along itself, are one measurement and
/// add up. A node at one of the `measured` points contributes nothing.
///
/// At most `count` nodes come back, the largest contribution first and the
/// first node of each point for all of them.
///
/// # Errors
///
/// [`SaddleError::Shape`] when the numbers of rows or columns differ,
/// [`SaddleError::NonFinite`] for a coordinate that is not finite, and
/// [`SaddleError::Invalid`] for a weight or a variance that is negative or not
/// finite.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rginstanton::most_uncertain_nodes;
/// // The third node returns to the first one; the last one is measured.
/// let path = array![[0.0], [1.0], [0.0], [2.0]];
/// let nodes = most_uncertain_nodes(
///     path.view(),
///     array![0.3, 0.5, 0.3, 9.0].view(),
///     array![1.0, 1.0, 1.0, 1.0].view(),
///     array![[2.0]].view(),
///     2,
/// )?;
/// assert_eq!(nodes.iter().map(|n| n.node).collect::<Vec<_>>(), [0, 1]);
/// assert_eq!(nodes[0].variance, 0.6);
/// # Ok::<(), rginstanton::SaddleError>(())
/// ```
pub fn most_uncertain_nodes(
    points: ArrayView2<'_, f64>,
    variances: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    measured: ArrayView2<'_, f64>,
    count: usize,
) -> Result<Vec<NodeUncertainty>, SaddleError> {
    let nodes = points.nrows();
    if variances.len() != nodes
        || weights.len() != nodes
        || (measured.nrows() > 0 && measured.ncols() != points.ncols())
    {
        return Err(SaddleError::Shape(format!(
            "{nodes} nodes of {} coordinates with {} variances, {} weights and measured points of \
             {} coordinates",
            points.ncols(),
            variances.len(),
            weights.len(),
            measured.ncols()
        )));
    }
    if points.iter().chain(&measured).any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("nodes of an uncertain path"));
    }
    let mut found: Vec<NodeUncertainty> = Vec::new();
    for (node, point) in points.rows().into_iter().enumerate() {
        let variance = weights[node] * weights[node] * variances[node];
        if !(variance.is_finite() && variances[node] >= 0.0 && weights[node] >= 0.0) {
            return Err(SaddleError::Invalid(format!(
                "node {node} has the weight {} and the variance {}",
                weights[node], variances[node]
            )));
        }
        if measured
            .rows()
            .into_iter()
            .any(|other| same_point(other, point))
        {
            continue;
        }
        match found
            .iter_mut()
            .find(|other| same_point(points.row(other.node), point))
        {
            Some(other) => other.variance += variance,
            None => found.push(NodeUncertainty { node, variance }),
        }
    }
    found.retain(|node| node.variance > 0.0);
    // Stable, so that of two equal nodes the first one comes first.
    found.sort_by(|a, b| b.variance.total_cmp(&a.variance));
    found.truncate(count);
    Ok(found)
}

/// Tolerance of the forces on a model in units of that on the surface. A path
/// that rests on the model just within the tolerance would leave no room for
/// the error of the model. Koistinen et al. (J. Chem. Phys. 147, 152720
/// (2017), doi:10.1063/1.4986787) take a tenth too.
pub(crate) const MODEL_TOLERANCE: f64 = 0.1;

/// Whether two points agree to the rounding error of a transformation of
/// coordinates.
pub(crate) fn same_point(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> bool {
    let largest = |v: ArrayView1<'_, f64>| v.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
    let bound = 128.0 * f64::EPSILON * largest(a).max(largest(b));
    a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= bound)
}

/// The points of a [`PointSurface`] as rows of a band.
pub(crate) struct PointRows<'a, S: ?Sized> {
    surface: &'a S,
    rows: AtomicUsize,
}

impl<'a, S: ?Sized> PointRows<'a, S> {
    pub(crate) fn new(surface: &'a S) -> Self {
        Self {
            surface,
            rows: AtomicUsize::new(0),
        }
    }

    /// Rows evaluated so far.
    pub(crate) fn rows(&self) -> usize {
        self.rows.load(Ordering::Relaxed)
    }
}

impl<S: PointSurface + ?Sized> BandSurface for PointRows<'_, S> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let values = self.surface.eval_batch(positions)?;
        self.rows.fetch_add(positions.nrows(), Ordering::Relaxed);
        if values.len() != positions.nrows()
            || values.iter().any(|(_, g)| g.len() != positions.ncols())
        {
            return Err(SaddleError::Shape(format!(
                "a model returns {} values for {} points of {} coordinates",
                values.len(),
                positions.nrows(),
                positions.ncols()
            )));
        }
        for (row, (energy, gradient)) in values.into_iter().enumerate() {
            energies[row] = energy;
            gradients.row_mut(row).assign(&gradient);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn returning_nodes_are_one_measurement() {
        let there = [0.1 + 0.2, 1.0, 2.0];
        let back = [2.0, 1.0, 0.3];
        let path = Array2::from_shape_fn((6, 1), |(j, _)| [there, back].concat()[j]);
        // Every node has variance 1; the weights make 1/4, 1 and 4 of them.
        let weights = array![0.5, 1.0, 2.0, 2.0, 1.0, 0.5];
        let ones = Array1::ones(6);
        let none = Array2::zeros((0, 1));
        let nodes =
            most_uncertain_nodes(path.view(), ones.view(), weights.view(), none.view(), 9).unwrap();
        let expected = [(2, 8.0), (1, 2.0), (0, 0.5)];
        assert_eq!(nodes.len(), 3);
        for (node, (index, variance)) in nodes.iter().zip(expected) {
            assert_eq!((node.node, node.variance), (index, variance));
        }
        // What is measured is known, and a node without weight asks nothing.
        let nodes = most_uncertain_nodes(
            path.view(),
            ones.view(),
            array![0.0, 1.0, 2.0, 2.0, 1.0, 0.0].view(),
            array![[2.0]].view(),
            9,
        )
        .unwrap();
        assert_eq!(
            nodes,
            [NodeUncertainty {
                node: 1,
                variance: 2.0
            }]
        );
    }

    #[test]
    fn a_variance_that_is_none_is_refused() {
        let path = array![[0.0], [1.0]];
        let none = Array2::zeros((0, 1));
        let ask = |variances: &Array1<f64>, weights: &Array1<f64>, measured: &Array2<f64>| {
            most_uncertain_nodes(
                path.view(),
                variances.view(),
                weights.view(),
                measured.view(),
                1,
            )
        };
        let ones = array![1.0, 1.0];
        assert!(ask(&ones, &ones, &none).is_ok());
        assert!(ask(&array![1.0, -1.0], &ones, &none).is_err());
        assert!(ask(&ones, &array![1.0, f64::NAN], &none).is_err());
        assert!(ask(&array![1.0], &ones, &none).is_err());
        assert!(ask(&ones, &ones, &array![[0.0, 1.0]]).is_err());
        assert!(ask(&ones, &ones, &array![[f64::NAN]]).is_err());
    }
}
