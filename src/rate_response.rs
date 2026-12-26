//! First-order response of the rate through a ring to its surface.
//!
//! A rate through a stationary ring ([`MetastableWell::ring_rate`]) depends on
//! the surface at the points of the ring and at the minimum of the well. When
//! the surface changes by a small `v`, its logarithm changes by
//!
//! ```text
//! d ln k = sum_p (e_p v(q_p) + g_p . v'(q_p) + tr(C_p v''(q_p)))
//! ```
//!
//! - The action of a stationary ring has no first order in its path. It
//!   changes by the energies on the ring, each over the time that the ring
//!   spends there: `e_p` is minus that time over `hbar`.
//! - A gradient moves the ring and the minimum, each by its inverse Hessian
//!   (Maliyov, Grigorev and Swinburne, npj Comput. Mater. 11, 22 (2025),
//!   doi:10.1038/s41524-024-01506-0), and with them the speed of the ring, its
//!   orbit and the curvatures that both feel. The inverse is symmetric, so it
//!   can act on the derivative of the rate in place of `v'`: one solution of
//!   the chain gives this part for all points, whatever `v` is.
//! - A Hessian changes the determinants directly.
//!
//! With the values of a better surface at the same points,
//! [`RateResponse::change`] corrects the rate without another search, as the
//! dual-level instantons of Meisner and Kästner do with the energies (J. Chem.
//! Theory Comput. 14, 1865 (2018), doi:10.1021/acs.jctc.8b00068). With the
//! covariance of a model that learned the surface, [`RateResponse::variance`]
//! tells how far the errors of its energies and gradients reach. The errors
//! of its Hessians come on top and can be larger.
//!
//! # Examples
//!
//! The well `q^2 (1 - k q) / 2` has the rate
//! `4 exp(-8 / 15 k^2 hbar) / k sqrt(pi hbar)`, so that at `k = 1` its
//! logarithm has the derivative `16 / 15 hbar - 1` in `k`:
//!
//! ```
//! use ndarray::{Array1, ArrayView1, array};
//! use rginstanton::{
//!     MetastableWell, PointSurface, PotentialEvaluation, ReferenceDiscretization, RigidMotion,
//!     RingAction, RingClosure, SaddleError, StationaryPoint, curvature_trace_gradients,
//! };
//!
//! struct Cubic;
//! impl PointSurface for Cubic {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let q = q[0];
//!         Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
//!     }
//! }
//!
//! let hbar = 0.05;
//! let minimum = StationaryPoint { position: array![0.0], energy: 0.0, hessian: array![[1.0]] };
//! let well = MetastableWell::new(minimum, RigidMotion::Held, hbar)?;
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, 30.0, 300, RingClosure::Reflected)?;
//! let path: Vec<_> = (0..300)
//!     .map(|j| array![(0.5 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let hessians: Vec<_> = path.iter().map(|q| array![[1.0 - 3.0 * q[0]]]).collect();
//! let response = well.ring_response(&ring, &path, &hessians, |points, weights| {
//!     curvature_trace_gradients(&Cubic, points, weights, 1e-3)
//! })?;
//!
//! let points = response.points.column(0);
//! let change: Vec<_> = points
//!     .iter()
//!     .map(|q| PotentialEvaluation { energy: -0.5 * q.powi(3), gradient: array![-1.5 * q * q] })
//!     .collect();
//! let bent: Vec<_> = points.iter().map(|q| array![[-3.0 * q]]).collect();
//! let found = response.change(&change, Some(&bent))?;
//! assert!((found - (16.0 / (15.0 * hbar) - 1.0)).abs() < 0.01);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use crate::PointSurface;
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::symmetric_part;
use crate::harmonic_reference::PotentialEvaluation;
use crate::learned_surface::require_covariance;
use crate::path_search::{blocks, flat, stacked};
use crate::ring::RingAction;
use crate::ring_fluctuations::{RingFluctuations, require_variance};
use crate::ring_rate::{MetastableWell, phase_speed_slopes};

/// The derivative of the logarithm of a rate in the surface at the points on
/// which it depends.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RateResponse {
    /// The points, one per row: those of the ring
    /// ([`RingAction::points`](crate::RingAction::points)) and the minimum of
    /// the well as the last one.
    pub points: Array2<f64>,
    /// Derivative in the energy at every point.
    pub energies: Array1<f64>,
    /// Derivative in the gradient at every point, one row per point.
    pub gradients: Array2<f64>,
    /// Derivative in the Hessian at every point.
    pub curvatures: Vec<Array2<f64>>,
}

impl RateResponse {
    fn require_points(&self, values: usize) -> Result<(), SaddleError> {
        let points = self.points.nrows();
        if values != points {
            return Err(SaddleError::Shape(format!(
                "{values} values of a surface for the {points} points of a rate"
            )));
        }
        Ok(())
    }

    /// The first-order change of the logarithm of the rate when the energies
    /// and gradients at [`Self::points`] change by `values` and the Hessians
    /// by `hessians`. Without these their part is left out.
    pub fn change(
        &self,
        values: &[PotentialEvaluation],
        hessians: Option<&[Array2<f64>]>,
    ) -> Result<f64, SaddleError> {
        let d = self.points.ncols();
        self.require_points(values.len())?;
        let mut change = 0.0;
        for (p, value) in values.iter().enumerate() {
            if value.gradient.len() != d {
                return Err(SaddleError::Shape(format!(
                    "a gradient of {} coordinates for a rate in {d}",
                    value.gradient.len()
                )));
            }
            change += self.energies[p] * value.energy + self.gradients.row(p).dot(&value.gradient);
        }
        if let Some(hessians) = hessians {
            self.require_points(hessians.len())?;
            for (weight, hessian) in self.curvatures.iter().zip(hessians) {
                if hessian.dim() != (d, d) {
                    return Err(SaddleError::Shape(format!(
                        "a Hessian of {:?} for a rate in {d} coordinates",
                        hessian.dim()
                    )));
                }
                change += (weight * hessian).sum();
            }
        }
        if !change.is_finite() {
            return Err(SaddleError::NonFinite("change of a rate"));
        }
        Ok(change)
    }

    /// The derivatives in the energies and gradients as one vector, in the
    /// order of [`LearnedSurface::covariance`](crate::LearnedSurface::covariance).
    pub fn channels(&self) -> Array1<f64> {
        let by_component = self.gradients.t();
        self.energies.iter().chain(&by_component).copied().collect()
    }

    /// Variance of the logarithm of the rate when the energies and gradients
    /// at [`Self::points`] have the covariance `covariance`, in the order of
    /// [`LearnedSurface::covariance`](crate::LearnedSurface::covariance).
    ///
    /// The errors of the Hessians have no part in it. Where they are the
    /// larger ones, as for a model with few data beside the path, this is not
    /// the error of the rate.
    pub fn variance(&self, covariance: ArrayView2<'_, f64>) -> Result<f64, SaddleError> {
        let (points, d) = self.points.dim();
        require_covariance(covariance, points, d)?;
        let weights = self.channels();
        let parts = &covariance.dot(&weights) * &weights;
        require_variance(parts.sum(), parts.iter().map(|v| v.abs()).sum())
    }
}

/// The gradients of `tr(W H(q))` at the rows of `points`, with the Hessian
/// `H` of the surface and the symmetric matrix `W = weights[p]` of point `p`.
///
/// For the eigenvectors `u` of `W` with the eigenvalues `w` this is the sum of
/// `w` times the second derivative of the gradient along `u`. It is taken from
/// the gradients at `q`, `q + step u` and `q - step u`: its error falls with
/// the square of `step`, and that of rounding grows with the inverse square.
pub fn curvature_trace_gradients<S: PointSurface + ?Sized>(
    surface: &S,
    points: ArrayView2<'_, f64>,
    weights: &[Array2<f64>],
    step: f64,
) -> Result<Array2<f64>, SaddleError> {
    let (count, d) = points.dim();
    if weights.len() != count || weights.iter().any(|w| w.dim() != (d, d)) {
        return Err(SaddleError::Shape(format!(
            "{count} points of {d} coordinates need as many weights of their Hessians"
        )));
    }
    if !(step > 0.0 && step.is_finite()) {
        return Err(SaddleError::Invalid(
            "the step of a curvature derivative must be positive and finite".into(),
        ));
    }
    // The points themselves come first, then two for every direction.
    let mut asked: Vec<_> = points.rows().into_iter().map(|q| q.to_owned()).collect();
    let mut shares = Vec::new();
    for (p, weight) in weights.iter().enumerate() {
        let weight = symmetric_part(weight.view(), "weight of a Hessian")?;
        let (values, vectors) = exact_eigh(weight.view())?;
        for (&value, along) in values.iter().zip(vectors.columns()) {
            if value == 0.0 {
                continue;
            }
            for sign in [1.0, -1.0] {
                asked.push(&points.row(p) + &(&along * (sign * step)));
            }
            shares.push((p, value / (step * step)));
        }
    }
    let values = surface.eval_batch(stacked(&asked).view())?;
    if values.len() != asked.len() || values.iter().any(|(_, g)| g.len() != d) {
        return Err(SaddleError::Shape(format!(
            "a surface returns {} values for {} points of {d} coordinates",
            values.len(),
            asked.len()
        )));
    }
    let mut out = Array2::zeros((count, d));
    let (own, around) = values.split_at(count);
    for ((p, share), [(_, ahead), (_, behind)]) in shares.into_iter().zip(around.as_chunks().0) {
        let bent = (ahead - &own[p].1) + (behind - &own[p].1);
        out.row_mut(p).scaled_add(share, &bent);
    }
    Ok(out)
}

impl MetastableWell {
    /// How [`Self::ring_rate`] answers a change of the surface.
    ///
    /// `hessians` are those of the surface at
    /// [`RingAction::points`](crate::RingAction::points).
    /// `trace_gradients(points, weights)` returns the gradients of
    /// `tr(weights[p] H(q))` at the rows of `points`, which is where the third
    /// derivatives of the surface enter: [`curvature_trace_gradients`] takes
    /// them from its gradients.
    ///
    /// The ring must be stationary with one unstable direction, and must not
    /// turn on the whole, as for the rate itself. This gets no energies and
    /// cannot tell whether the ring is an orbit: take its rate first, or call
    /// [`MetastableWell::require_orbit`].
    pub fn ring_response<F>(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        hessians: &[Array2<f64>],
        trace_gradients: F,
    ) -> Result<RateResponse, SaddleError>
    where
        F: FnOnce(ArrayView2<'_, f64>, &[Array2<f64>]) -> Result<Array2<f64>, SaddleError>,
    {
        let about = RingFluctuations::new(ring, path, hessians, &self.motion)?;
        let resting = self.resting(ring)?;
        let (chain, still) = (about.held.chain()?, resting.chain()?);
        let signs = chain.determinant().inertia;
        if signs.negative != 1 || signs.zero != 0 || !still.determinant().inertia.is_positive() {
            return Err(SaddleError::Invalid(format!(
                "a rate needs a ring with one unstable direction, not {}, with {} unresolved, and a well with none",
                signs.negative, signs.zero
            )));
        }
        let (n, d, h) = (ring.nodes(), ring.dimension(), ring.step());
        let (links, hbar) = (ring.links(), self.reduced_planck);
        let copies = (links / n) as f64;

        // The logarithms of both determinants change by `tr(W dH)` with the
        // sums `W` of the diagonal blocks of the inverse over the nodes of a
        // point, times the step.
        let mut widths = vec![Array2::<f64>::zeros((d, d)); n + 1];
        for (j, block) in chain.inverse_diagonal_blocks()?.iter().enumerate() {
            widths[ring.point_of(j)].scaled_add(h, block);
        }
        for block in still.inverse_diagonal_blocks()? {
            widths[n].scaled_add(h, &block);
        }
        let mut points = path.to_vec();
        points.push(self.minimum.position.clone());
        let points = stacked(&points);
        let bent = trace_gradients(points.view(), &widths)?;
        if bent.dim() != points.dim() {
            return Err(SaddleError::Shape(format!(
                "the derivatives of the Hessians at {:?} points are {:?}",
                points.dim(),
                bent.dim()
            )));
        }
        if bent.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("derivatives of the Hessians"));
        }

        // The derivative of the logarithm of the rate in the nodes, at a fixed
        // surface. The plane of the phase turns with them; its part is that of
        // `X K n` with the inverse `X` across the planes.
        let normal = about.held.planes.slice(s![.., -1..]);
        let turned = chain.solve(chain.apply(normal)?.view())?.values;
        let turned = blocks(&turned.index_axis_move(Axis(1), 0), links);
        let mut pull = phase_speed_slopes(ring, &about.nodes);
        let orbit = blocks(&about.held.orbit.log_volume_gradient, links);
        for (j, pull) in pull.iter_mut().enumerate() {
            let (before, after) = (&turned[(j + links - 1) % links], &turned[(j + 1) % links]);
            *pull += &orbit[j];
            *pull += &((before - after) / about.along);
            pull.scaled_add(-0.5 / copies, &bent.row(ring.point_of(j)));
        }
        let moved = chain
            .solve(flat(&pull).view().insert_axis(Axis(1)))?
            .values
            .index_axis_move(Axis(1), 0);
        let mut gradients = Array2::zeros((n + 1, d));
        for (j, moved) in blocks(&moved, links).iter().enumerate() {
            gradients.row_mut(ring.point_of(j)).scaled_add(-h, moved);
        }

        // The well: all nodes move together, by what its gradient asks.
        let mut pull = &bent.row(n) * 0.5;
        for slope in self.collapsed(ring)?.gradient {
            pull.scaled_add(copies / hbar, &slope);
        }
        for slope in blocks(&resting.orbit.log_volume_gradient, links) {
            pull -= &slope;
        }
        gradients
            .row_mut(n)
            .assign(&self.moved_minimum(pull.view())?);

        let mut energies = Array1::from_elem(n + 1, -h * copies / hbar);
        energies[n] = ring.duration() / hbar;
        let mut curvatures: Vec<_> = widths.into_iter().map(|width| width * -0.5).collect();
        curvatures[n] *= -1.0;
        Ok(RateResponse {
            points,
            energies,
            gradients,
            curvatures,
        })
    }

    /// How far the minimum moves when the gradient there changes by `force`.
    fn moved_minimum(&self, force: ArrayView1<'_, f64>) -> Result<Array1<f64>, SaddleError> {
        let (basis, inner, _) = self.minimum.inner(&self.motion)?;
        let (values, vectors) = exact_eigh(inner.view())?;
        let modes = basis.dot(&vectors);
        Ok(-modes.dot(&(modes.t().dot(&force) / values)))
    }
}
