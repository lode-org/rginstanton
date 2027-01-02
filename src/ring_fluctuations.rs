//! Fluctuations of a stationary ring, its width and its move under a force.
//!
//! About a stationary ring the action of a ring polymer ([`RingAction`]) is
//! quadratic. Its second variation `K` costs nothing along the phase of the
//! ring and along the rigid motions of its system, so these directions are
//! held on planes, as the collective coordinates of Gervais and Sakita (Phys.
//! Rev. D 11, 2943 (1975), doi:10.1103/PhysRevD.11.2943). Across them `K` is
//! negative in one direction, in which the ring falls into the well or over
//! the barrier, and positive in all others (Callan and Coleman, Phys. Rev. D
//! 16, 1762 (1977), doi:10.1103/PhysRevD.16.1762). [`RingFluctuations`] holds
//! this operator. With its inverse `X` across the planes
//!
//! - a force `f` on the nodes moves the ring by `X f`
//!   ([`RingFluctuations::shift`]), as a changed potential moves its minimum
//!   (Maliyov, Grigorev and Swinburne, npj Comput. Mater. 11, 22 (2025),
//!   doi:10.1038/s41524-024-01506-0), and forces with the covariance `G` move
//!   it by the covariance `X G X` ([`RingFluctuations::shift_width`]);
//! - the nodes fluctuate by the covariance `hbar X` in the positive directions
//!   ([`RingFluctuations::spread`]).
//!
//! The rate through the ring is
//! [`MetastableWell::ring_rate`](crate::MetastableWell::ring_rate).
//!
//! # Examples
//!
//! The bounce `sech^2(t / 2)` of the cubic well `q^2 (1 - q) / 2` is unstable
//! along `sech^3(t / 2)`, with the curvature `-5 / 4`:
//!
//! ```
//! use ndarray::{Array1, array};
//! use rginstanton::{
//!     ReferenceDiscretization, RigidMotion, RingAction, RingClosure, RingFluctuations,
//!     SaddleError,
//! };
//!
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, 30.0, 300, RingClosure::Reflected)?;
//! let path: Vec<_> = (0..300)
//!     .map(|j| array![(0.5 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let hessians: Vec<_> = path.iter().map(|q| array![[1.0 - 3.0 * q[0]]]).collect();
//! let about = RingFluctuations::new(&ring, &path, &hessians, &RigidMotion::Held)?;
//! let unstable = about.unstable_mode()?;
//! assert!((unstable.curvature + 1.25).abs() < 1e-2);
//! let exact: Array1<f64> = ring.ring(&path)?.iter().map(|q| q[0].powf(1.5)).collect();
//! let overlap = exact.dot(&unstable.direction) / exact.dot(&exact).sqrt();
//! assert!(overlap.abs() > 0.9999);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};
use rgmin::{TryApplyHessian, try_lowest_eigenpairs};

use crate::cyclic_chain::CyclicChain;
use crate::error::SaddleError;
use crate::gaussian_segment::{GaussianSegment, exceeds};
use crate::learned_surface::require_covariance;
use crate::path_search::{blocks, flat, norm};
use crate::rigid_motion::{Holder, RigidMotion, RigidOrbit, Shape};
use crate::ring::{RingAction, RingClosure};
use crate::segment_chain::{magnitude, require_reduced_planck};

/// A loop with the planes that hold its kept directions.
#[derive(Debug, Clone)]
pub(crate) struct HeldLoop {
    pub(crate) links: Vec<GaussianSegment>,
    pub(crate) orbit: RigidOrbit,
    pub(crate) shape: Shape,
    /// The rigid directions, and the phase of a ring as the last column.
    pub(crate) planes: Array2<f64>,
}

impl HeldLoop {
    pub(crate) fn chain(&self) -> Result<CyclicChain<'_>, SaddleError> {
        let planes = (self.planes.ncols() > 0).then(|| self.planes.view());
        CyclicChain::new(&self.links, None, planes)
    }
}

/// The quadratic action about a stationary ring, across its phase and the
/// rigid motions of its system.
#[derive(Debug, Clone)]
pub struct RingFluctuations {
    ring: RingAction,
    /// The nodes of the whole ring.
    pub(crate) nodes: Vec<Array1<f64>>,
    pub(crate) held: HeldLoop,
    /// Length of `q_(j+1) - q_(j-1)` over all nodes across the rigid motions,
    /// of which the plane of the phase has the direction.
    pub(crate) along: f64,
}

/// The direction in which a stationary ring is unstable.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct UnstableMode {
    /// Its negative curvature, the second derivative of the action over the
    /// duration of a link. Like that of a saddle point it is minus the square
    /// of a frequency.
    pub curvature: f64,
    /// Unit vector over the coordinates of all nodes of the whole ring, one
    /// node after the other. Its sign is arbitrary.
    pub direction: Array1<f64>,
}

/// How a stationary ring answers extra forces.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingShift {
    /// Displacement of every stored node, to first order in the forces.
    pub path: Vec<Array1<f64>>,
    /// Change of the stationary action by the move, which is of second order.
    /// The action falls, unless the ring moves mostly along its unstable
    /// direction.
    pub action: f64,
}

/// Where a ring is and how wide, for each coordinate of its system.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingSpread {
    /// Mean of all nodes.
    pub centroid: Array1<f64>,
    /// Root mean square distance of the nodes from the centroid, the extent
    /// of the path itself.
    pub orbit: Array1<f64>,
    /// Root mean square fluctuation of the nodes about the path, in the
    /// directions in which it is stable.
    pub thermal: Array1<f64>,
}

impl RingSpread {
    /// `sqrt(orbit^2 + thermal^2)`: how far the nodes are from the centroid
    /// with their fluctuations.
    pub fn total(&self) -> Array1<f64> {
        self.orbit
            .iter()
            .zip(&self.thermal)
            .map(|(orbit, thermal)| rgsafemath_core::hypot_certified(*orbit, *thermal))
            .collect()
    }
}

/// `X v / size` with the inverse `X` of a chain across its planes.
struct ScaledInverse<'a> {
    chain: &'a CyclicChain<'a>,
    size: f64,
}

impl TryApplyHessian for ScaledInverse<'_> {
    type Error = SaddleError;

    fn try_apply_hessian(
        &self,
        _x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Array1<f64>, SaddleError> {
        let moved = self.chain.solve(v.insert_axis(Axis(1)))?.values;
        Ok(moved.index_axis_move(Axis(1), 0) / self.size)
    }
}

/// The second derivatives of the action of a closed chain, applied to `v`.
fn stiffness(links: &[GaussianSegment], v: &Array1<f64>) -> Array1<f64> {
    let d = v.len() / links.len();
    let node = |j: usize| v.slice(s![j * d..(j + 1) * d]);
    let mut out = Array1::zeros(v.len());
    for (j, link) in links.iter().enumerate() {
        let next = (j + 1) % links.len();
        let mut own = out.slice_mut(s![j * d..(j + 1) * d]);
        own += &(link.a.dot(&node(j)) - link.l.dot(&node(next)));
        let mut after = out.slice_mut(s![next * d..(next + 1) * d]);
        after += &(link.right_endpoint().dot(&node(next)) - link.l.t().dot(&node(j)));
    }
    out
}

/// The variance `value`, a sum of terms of the size `terms`. One that is zero
/// can be negative by rounding.
pub(crate) fn require_variance(value: f64, terms: f64) -> Result<f64, SaddleError> {
    if value < -1e-10 * terms {
        return Err(SaddleError::Invalid(
            "the covariance of a surface has a negative direction".into(),
        ));
    }
    Ok(value.max(0.0))
}

impl RingFluctuations {
    /// The fluctuations about the stationary path `path` of `ring`, for a
    /// system with the rigid motions `motion`. `hessians` are those of the
    /// surface at [`RingAction::points`].
    pub fn new(
        ring: &RingAction,
        path: &[Array1<f64>],
        hessians: &[Array2<f64>],
        motion: &RigidMotion,
    ) -> Result<Self, SaddleError> {
        if matches!(ring.closure(), RingClosure::Image { .. }) {
            return Err(SaddleError::Invalid(
                "a path that ends on an image of its start does not decay".into(),
            ));
        }
        let nodes = ring.ring(path)?;
        let count = nodes.len();
        let links = ring.fluctuation_links(hessians)?;
        let shape = motion.shape(&nodes, |v| stiffness(&links, v), |_| 0.0, Holder::Ring)?;
        let orbit = motion.orbit_as(&nodes, shape)?;
        let rigid = &orbit.directions;
        let across: Vec<_> = (0..count)
            .map(|j| &nodes[(j + 1) % count] - &nodes[(j + count - 1) % count])
            .collect();
        let mut along = flat(&across);
        let size = norm(&flat(&nodes)).max(norm(&along));
        for _ in 0..2 {
            along -= &rigid.dot(&rigid.t().dot(&along));
        }
        let length = norm(&along);
        if !exceeds(length, 128.0 * f64::EPSILON * count as f64 * size) {
            return Err(SaddleError::Invalid(
                "a ring that is collapsed to a point has no phase".into(),
            ));
        }
        let planes = with_plane(rigid.view(), &(along / length))?;
        Ok(Self {
            ring: ring.clone(),
            nodes,
            held: HeldLoop {
                links,
                orbit,
                shape,
                planes,
            },
            along: length,
        })
    }

    /// The one direction across the planes in which the action falls.
    ///
    /// It belongs to the only negative eigenvalue of `X`, which the locally
    /// optimal conjugate gradients of `rgmin` (Knyazev, SIAM J. Sci. Comput.
    /// 23, 517 (2001), doi:10.1137/S1064827500366124) find with one solution
    /// of the chain per step.
    pub fn unstable_mode(&self) -> Result<UnstableMode, SaddleError> {
        let chain = self.held.chain()?;
        let signs = chain.determinant().inertia;
        if signs.negative != 1 || signs.zero != 0 {
            return Err(SaddleError::Invalid(format!(
                "a ring with a rate has one unstable direction, not {}, with {} unresolved",
                signs.negative, signs.zero
            )));
        }
        let size = chain
            .inverse_diagonal_blocks()?
            .iter()
            .map(magnitude)
            .fold(0.0, f64::max);
        let total = self.held.planes.nrows();
        // No symmetry of a ring puts this vector across the direction.
        let seed = Array2::from_shape_fn((total, 1), |(i, _)| {
            rgsafemath_core::sin_certified(1.0 + 2.4 * i as f64)
        });
        let inverse = ScaledInverse {
            chain: &chain,
            size,
        };
        let origin = Array1::zeros(total);
        let found = try_lowest_eigenpairs(&inverse, origin.view(), seed.view(), 1e-10, 500)
            .map_err(|error| {
                SaddleError::Solver(format!("unstable direction of a ring: {error}"))
            })?;
        let lowest = &found.pairs[0];
        if !lowest.converged || lowest.value >= 0.0 {
            return Err(SaddleError::Solver(format!(
                "the unstable direction of a ring is found only to {:e}",
                lowest.residual
            )));
        }
        Ok(UnstableMode {
            curvature: 1.0 / (lowest.value * size * self.ring.step()),
            direction: lowest.vector.clone(),
        })
    }

    /// Where the ring goes when the gradient of the surface changes by
    /// `gradients` at [`RingAction::points`].
    ///
    /// The phase and the place of the ring stay. This is the first step of
    /// Newton's method on the changed surface.
    pub fn shift(&self, gradients: &[Array1<f64>]) -> Result<RingShift, SaddleError> {
        let (n, d, h) = (self.ring.nodes(), self.ring.dimension(), self.ring.step());
        if gradients.len() != n || gradients.iter().any(|g| g.len() != d) {
            return Err(SaddleError::Shape(format!(
                "a ring needs a gradient of {d} coordinates at each of its {n} points"
            )));
        }
        let force = flat(&self.ring.ring(gradients)?) * -h;
        let sources = force.view().insert_axis(Axis(1));
        let moved = self.held.chain()?.solve(sources)?.values;
        let moved = moved.index_axis_move(Axis(1), 0);
        let action = -0.5 * force.dot(&moved);
        let mut path = blocks(&moved, self.nodes.len());
        path.truncate(n);
        Ok(RingShift { path, action })
    }

    /// Centroid and widths of the ring, in the coordinates of its nodes. The
    /// widths of positions are these over the square roots of the masses.
    ///
    /// The unstable direction, the phase and the rigid motions have no part
    /// in the fluctuations: along them they are not Gaussian.
    pub fn spread(&self, reduced_planck: f64) -> Result<RingSpread, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        // Holding the ring on one more plane leaves the positive directions.
        let unstable = self.unstable_mode()?.direction;
        let planes = with_plane(self.held.planes.view(), &unstable)?;
        let chain = CyclicChain::new(&self.held.links, None, Some(planes.view()))?;
        if !chain.determinant().inertia.is_positive() {
            return Err(SaddleError::Solver(
                "the fluctuations of a ring across its unstable direction are not positive".into(),
            ));
        }
        let (count, d) = (self.nodes.len() as f64, self.ring.dimension());
        let mut centroid = Array1::zeros(d);
        for q in &self.nodes {
            centroid.scaled_add(1.0 / count, q);
        }
        let mut orbit = Array1::<f64>::zeros(d);
        for q in &self.nodes {
            orbit += &(q - &centroid).mapv(|v| v * v);
        }
        let mut thermal = Array1::<f64>::zeros(d);
        for block in chain.inverse_diagonal_blocks()? {
            thermal.scaled_add(reduced_planck, &block.diag());
        }
        Ok(RingSpread {
            centroid,
            orbit: orbit.mapv(|v| (v / count).sqrt()),
            thermal: thermal.mapv(|v| (v / count).sqrt()),
        })
    }

    /// Root mean square displacement of the nodes, for each coordinate, when
    /// the surface has errors of the covariance `covariance`.
    ///
    /// `covariance` is that of its energies and gradients at
    /// [`RingAction::points`] in the order of
    /// [`LearnedSurface::covariance`](crate::LearnedSurface::covariance). The
    /// energies move nothing.
    pub fn shift_width(&self, covariance: ArrayView2<'_, f64>) -> Result<Array1<f64>, SaddleError> {
        let (n, d, h) = (self.ring.nodes(), self.ring.dimension(), self.ring.step());
        require_covariance(covariance, n, d)?;
        // One column for each gradient component of each point.
        let mut sources = Array2::<f64>::zeros((self.nodes.len() * d, n * d));
        for j in 0..self.nodes.len() {
            for c in 0..d {
                sources[(j * d + c, c * n + self.ring.point_of(j))] = h;
            }
        }
        let moved = self.held.chain()?.solve(sources.view())?.values;
        let carried = moved.dot(&covariance.slice(s![n.., n..]));
        let mut squares = Array1::<f64>::zeros(d);
        let mut terms = Array1::<f64>::zeros(d);
        for (i, (own, other)) in moved.rows().into_iter().zip(carried.rows()).enumerate() {
            for (a, b) in own.iter().zip(&other) {
                squares[i % d] += a * b;
                terms[i % d] += (a * b).abs();
            }
        }
        squares
            .iter()
            .zip(&terms)
            .map(|(square, terms)| {
                let variance = require_variance(*square, *terms)?;
                Ok((variance / self.nodes.len() as f64).sqrt())
            })
            .collect()
    }
}

/// `planes` with the unit vector `normal` as the last one.
fn with_plane(
    planes: ArrayView2<'_, f64>,
    normal: &Array1<f64>,
) -> Result<Array2<f64>, SaddleError> {
    concatenate(Axis(1), &[planes, normal.view().insert_axis(Axis(1))])
        .map_err(|error| SaddleError::Shape(error.to_string()))
}
