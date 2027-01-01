//! Decay rate of a well through a ring polymer and over its barrier.
//!
//! Below the crossover temperature of a barrier a stationary ring
//! ([`RingAction`]) leads from a metastable well under the barrier and back.
//! [`MetastableWell::ring_rate`] is the rate through it. The ring is one loop
//! of the family in [`log_family_rate`]: its phase, the place on the ring at
//! which it starts, and the rigid motions of a molecule are kept, and its
//! other directions are Gaussian. With `m` kept directions and the volume `O`
//! of the orbit of the rigid motions ([`RigidMotion`]), a loop of the action
//! `S` and the determinant `D` ([`CyclicDeterminant`](crate::CyclicDeterminant))
//! has the weight
//!
//! ```text
//! W = O (2 pi hbar)^(-m/2) |D|^(-1/2) exp(-S / hbar)
//! ```
//!
//! and the rate is `s v W / W_well`. The well is the same ring collapsed to a
//! point, so that the errors of the time step in the stiff directions cancel,
//! `s` counts the equivalent ways out of the well, and `v` is the speed of the
//! ring in the space of all its nodes. For links without a reference that is
//! `sqrt(B) / h` with the sum `B` of the squared lengths of the links, and the
//! rate is that of Richardson and Althorpe (J. Chem. Phys. 131, 214106 (2009),
//! doi:10.1063/1.3267318); see Richardson, Int. Rev. Phys. Chem. 37, 171
//! (2018), doi:10.1080/0144235X.2018.1472353.
//!
//! [`MetastableWell::log_transition_state_rate`] is the rate over a saddle in
//! harmonic transition-state theory (Eyring, J. Chem. Phys. 3, 107 (1935),
//! doi:10.1063/1.1749604), with quantum partition functions of the vibrations
//! and classical ones of the rigid motions. The ratio of the two rates is the
//! tunnelling correction.
//!
//! In a valley that is bent or gets narrower along the path, the links of a
//! ring resolve the stiff fluctuations badly while they follow the motion
//! well, and this rate can be wrong by a factor of a hundred on a ring that
//! looks fine. [`RingRate::log_rate`] therefore has the leading error of the
//! mesh taken out, from the energies, gradients and Hessians at the nodes and
//! without another evaluation. [`RingRate::log_rate_error`] tells what may be
//! left of it, and what noise in the forces adds. [`RingRate::mesh_log_rate`]
//! is the rate of the links alone.
//!
//! # Examples
//!
//! The bounce `sech^2(t / 2)` of the cubic well `q^2 (1 - q) / 2` has the rate
//! `4 exp(-8 / 15 hbar) / sqrt(pi hbar)`:
//!
//! ```
//! use ndarray::{Array1, array};
//! use rginstanton::{
//!     MetastableWell, PotentialEvaluation, ReferenceDiscretization, RigidMotion, RingAction,
//!     RingClosure, SaddleError, StationaryPoint,
//! };
//!
//! let minimum = StationaryPoint { position: array![0.0], energy: 0.0, hessian: array![[1.0]] };
//! let hbar = 0.05;
//! let well = MetastableWell::new(minimum, RigidMotion::Held, hbar)?;
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, 30.0, 300, RingClosure::Reflected)?;
//! let path: Vec<_> = (0..300)
//!     .map(|j| array![(0.5 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let native: Vec<_> = path
//!     .iter()
//!     .map(|q| PotentialEvaluation {
//!         energy: 0.5 * q[0] * q[0] * (1.0 - q[0]),
//!         gradient: q - &(q * q * 1.5),
//!     })
//!     .collect();
//! let hessians: Vec<_> = path.iter().map(|q| array![[1.0 - 3.0 * q[0]]]).collect();
//! let found = well.ring_rate(&ring, &path, &native, &hessians)?;
//! let exact = 4.0 * (-8.0 / (15.0 * hbar)).exp() / (std::f64::consts::PI * hbar).sqrt();
//! assert!((found.log_rate - exact.ln()).abs() < found.log_rate_error);
//! assert!(found.log_rate_error < 1e-3);
//! # Ok::<(), SaddleError>(())
//! ```

use std::f64::consts::PI;
use std::slice::from_ref;

use ndarray::{Array1, Array2, ArrayView2, s};
use rgsafemath_core::log_sinh_positive;

use crate::continuous_rate::{ContinuousLoop, LoopNode};
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{from_modes, symmetric_part, symmetrized};
use crate::harmonic_reference::PotentialEvaluation;
use crate::loop_rate::{FamilyLoop, log_family_rate};
use crate::orbit_check::{refuse_wrong_forces, require_orbit};
use crate::path_search::{Bend, SETTLED, extent, largest_norm, norm, root_mean_square, stacked};
use crate::rigid_motion::{RigidMotion, RigidOrbit, Shape};
use crate::ring::{RingAction, RingClosure, RingEvaluation};
use crate::ring_fluctuations::{HeldLoop, RingFluctuations};
use crate::segment_chain::{Inertia, require_reduced_planck};

/// The force that the Hessian of a well implies counts above so many times its
/// own error.
const FORCED: f64 = 3.0;

/// Standard deviations by the noise of the forces in the error of a rate.
pub(crate) const DEVIATIONS: f64 = 3.0;

/// Longest way from a ring to the Hessians beside it, over the extent of the
/// ring.
const BESIDE: f64 = 0.1;

/// The differences of exact gradients look like a noise that moves a ring by up
/// to about this share of its extent.
const UNCLEAR: f64 = 2e-5;

/// A point of the surface without a force, in mass-weighted coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct StationaryPoint {
    pub position: Array1<f64>,
    pub energy: f64,
    pub hessian: Array2<f64>,
}

impl StationaryPoint {
    fn shape(&self, motion: &RigidMotion, hessian: &Array2<f64>) -> Result<Shape, SaddleError> {
        let path = from_ref(&self.position);
        motion.shape(
            path,
            |v| hessian.dot(v),
            |_| 0.0,
            crate::rigid_motion::Holder::Point,
        )
    }

    /// Orthonormal directions across the rigid motions, one per column, the
    /// Hessian in them, and the orbit of these motions.
    pub(crate) fn inner(
        &self,
        motion: &RigidMotion,
    ) -> Result<(Array2<f64>, Array2<f64>, RigidOrbit), SaddleError> {
        let d = self.position.len();
        if self.hessian.dim() != (d, d) {
            return Err(SaddleError::Shape(format!(
                "a stationary point of {d} coordinates needs their Hessian"
            )));
        }
        if !(self.energy.is_finite() && self.position.iter().all(|v| v.is_finite())) {
            return Err(SaddleError::NonFinite("stationary point"));
        }
        let hessian = symmetric_part(self.hessian.view(), "Hessian of a stationary point")?;
        let shape = self.shape(motion, &hessian)?;
        let orbit = motion.orbit_as(from_ref(&self.position), shape)?;
        let rigid = &orbit.directions;
        if rigid.ncols() == d {
            return Err(SaddleError::Shape(
                "a system without inner coordinates has no wells".into(),
            ));
        }
        // The projector on the rigid motions has the eigenvalue zero across
        // them, and one along them.
        let (_, basis) = exact_eigh(rigid.dot(&rigid.t()).view())?;
        let basis = basis.slice(s![.., ..d - rigid.ncols()]).to_owned();
        let inner = symmetrized(basis.t().dot(&hessian).dot(&basis).view());
        Ok((basis, inner, orbit))
    }

    /// Standard deviation of [`Self::log_partition`] by the forces that are left
    /// here. The Hessian of a molecule tells how large they are. Where it does
    /// not, they are taken for the noise `noise` of the forces.
    ///
    /// A force moves the point along its soft vibrations, and the Hessian that
    /// is known is that of the wrong place.
    fn error_of_noise(
        &self,
        motion: &RigidMotion,
        duration: f64,
        noise: f64,
    ) -> Result<f64, SaddleError> {
        let hessian = symmetric_part(self.hessian.view(), "Hessian of a stationary point")?;
        let force = match motion.implied_gradient(&self.position, &hessian)? {
            Some((implied, error)) => {
                let force = root_mean_square(&implied);
                if force > FORCED * error {
                    force
                } else {
                    noise.min(FORCED * error)
                }
            }
            None => noise,
        };
        let shape = self.shape(motion, &hessian)?;
        let (basis, inner, _) = self.inner(motion)?;
        let (values, vectors) = exact_eigh(inner.view())?;
        let modes = basis.dot(&vectors);
        // The logarithm changes by `tr(W dH)`.
        let own = |v: &f64| {
            -0.25 * duration
                / (v.sqrt() * rgsafemath_core::tanh_certified(0.5 * duration * v.sqrt()))
        };
        let width = from_modes(&modes, &values.iter().map(own).collect());
        let bending = motion.bending(shape, &self.position, &hessian)?;
        let mut square = 0.0;
        for (mode, value) in modes.columns().into_iter().zip(&values) {
            let known = Array2::zeros(hessian.dim());
            let turn = bending.along(&mode.to_owned(), &hessian, known);
            square += ((&width * &turn).sum() / value).powi(2);
        }
        Ok(force * square.sqrt())
    }

    /// Logarithm of the partition function over the imaginary time
    /// `duration`, with energies measured from this point: harmonic
    /// vibrations, but for `unstable` negative curvatures, and classical
    /// rigid motions in a box of unit volume.
    fn log_partition(
        &self,
        motion: &RigidMotion,
        reduced_planck: f64,
        duration: f64,
        unstable: usize,
    ) -> Result<f64, SaddleError> {
        let (_, inner, orbit) = self.inner(motion)?;
        let curvatures = exact_eigh(inner.view())?.0;
        let largest = curvatures.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
        let rounding = 64.0 * f64::EPSILON * self.position.len() as f64 * largest;
        let negative = curvatures.iter().filter(|v| **v < 0.0).count();
        if negative != unstable || curvatures.iter().any(|v| v.abs() <= rounding) {
            return Err(SaddleError::Invalid(format!(
                "a stationary point has {negative} negative curvatures instead of {unstable}, or one that is zero"
            )));
        }
        let vibrations: f64 = curvatures
            .iter()
            .filter(|v| **v > 0.0)
            .map(|v| std::f64::consts::LN_2 + log_sinh_positive(0.5 * duration * v.sqrt()))
            .sum();
        let free = orbit.directions.ncols() as f64
            * rgsafemath_core::ln_certified(2.0 * PI * reduced_planck * duration);
        Ok(orbit.log_volume - 0.5 * free - vibrations)
    }
}

/// The rate through one stationary ring.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingRate {
    /// Logarithm of the rate, in the inverse units of the duration, without
    /// the leading error of the mesh.
    pub log_rate: f64,
    /// How far [`Self::log_rate`] may be off by the length of the links and by
    /// noise in the forces.
    ///
    /// The part of the links falls with the square of the time step where it is
    /// small, and what is really left mostly with the fourth power. The part of
    /// the noise is three standard deviations. The gradients along the ring
    /// tell how large the noise is, and the Hessians how far it moves the ring
    /// and the well. With exact forces it is nearly nothing. How a bend changes
    /// along itself is not known from one path, so for a bent molecule this
    /// part has the right size only. For a system that is held in place it
    /// leaves that change out, and is too small where a very soft vibration
    /// decides the rate. [`Self::error_is_lower_limit`] tells where, and
    /// [`MetastableWell::ring_rate_with_beside`] measures it.
    ///
    /// It can be too small on a ring around a reference with a curvature along
    /// the motion, whose path lies far off the orbit. In a double well whose
    /// other well is hardly deeper the rate is off by twice as much. No rate on
    /// a ring without a reference missed it, among 4000 on model wells.
    /// [`optimize_ring`](crate::optimize_ring) leaves such a reference by
    /// itself.
    pub log_rate_error: f64,
    /// Whether [`Self::log_rate_error`] is only a lower limit, because noise
    /// moves the ring along a soft vibration and [`MetastableWell::ring_rate`]
    /// leaves out how this changes along itself.
    ///
    /// The nodes near the minimum tell how large that change is. It is a mark
    /// where the change is larger than the error, or where no node comes near
    /// enough to tell. [`MetastableWell::ring_rate_with_beside`] measures the
    /// change and sets no mark, and neither has an isolated molecule one.
    pub error_is_lower_limit: bool,
    /// The same rate from the action and the determinant of the links alone.
    /// Its error falls with the square of the time step. The fields below
    /// belong to it.
    pub mesh_log_rate: f64,
    /// Speed of the ring in the space of all its nodes.
    pub phase_speed: f64,
    /// `log |D|` of the ring less that of the well, each across its own kept
    /// directions.
    pub log_determinant_ratio: f64,
    /// Signs of the fluctuations of the ring across its kept directions.
    pub inertia: Inertia,
    /// The change of the energy `V - p^2 / 2` along the ring over the height
    /// that it climbs, which an orbit keeps at zero. It vanishes with the
    /// square of the time step.
    pub energy_spread: f64,
    /// Length of the second variation along the phase, as a curvature. It
    /// vanishes with the square of the time step.
    pub phase_residual: f64,
    /// The largest such length along a rigid motion. It vanishes with the
    /// forces on the ring. When it does not, the surface or the reference of
    /// the links hold the molecule, or the coordinates are displacements.
    pub rigid_residual: f64,
}

/// How the Hessians change from `path` along `way`, which has every node of the
/// whole ring.
fn bend_beside(
    ring: &RingAction,
    path: &[Array1<f64>],
    orbit: &ContinuousLoop<'_>,
    mut way: Vec<Array1<f64>>,
    beside: impl FnOnce(ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError>,
) -> Result<Bend, SaddleError> {
    let share = (BESIDE * extent(path) / largest_norm(&way)).min(1.0);
    way.iter_mut().for_each(|way| *way *= share);
    let points: Vec<_> = path.iter().zip(&way).map(|(q, way)| q + way).collect();
    let found = beside(stacked(&points).view())?;
    let d = path[0].len();
    if found.len() != points.len() || found.iter().any(|hessian| hessian.dim() != (d, d)) {
        return Err(SaddleError::Shape(format!(
            "{} points beside a ring need a Hessian of {d} coordinates each",
            points.len()
        )));
    }
    let found: Vec<_> = found
        .iter()
        .map(|hessian| symmetric_part(hessian.view(), "Hessian beside a ring"))
        .collect::<Result<_, _>>()?;
    let turns = orbit.nodes.iter().enumerate();
    let turns = turns.map(|(i, at)| &found[ring.point_of(i)] - &at.hessian);
    Ok(Bend {
        turns: turns.collect(),
        way,
    })
}

/// A minimum of the surface that a system leaves by tunnelling or over a
/// barrier.
#[derive(Debug, Clone)]
pub struct MetastableWell {
    pub(crate) minimum: StationaryPoint,
    pub(crate) motion: RigidMotion,
    pub(crate) reduced_planck: f64,
    equivalent: f64,
}

impl MetastableWell {
    /// The well around `minimum`, for a system with the rigid motions
    /// `motion`. Its rates are in the inverse units of
    /// `reduced_planck / energy`.
    pub fn new(
        minimum: StationaryPoint,
        motion: RigidMotion,
        reduced_planck: f64,
    ) -> Result<Self, SaddleError> {
        require_reduced_planck(reduced_planck)?;
        minimum.log_partition(&motion, reduced_planck, 1.0, 0)?;
        Ok(Self {
            minimum,
            motion,
            reduced_planck,
            equivalent: 1.0,
        })
    }

    /// Count `equivalent` ways out of the well that symmetry makes equal. For
    /// a molecule this is the ratio of the symmetry numbers for rotation of
    /// the well and of the saddle, times that of their mirror images.
    pub fn with_equivalent(mut self, equivalent: f64) -> Result<Self, SaddleError> {
        if !(equivalent > 0.0 && equivalent.is_finite()) {
            return Err(SaddleError::Invalid(
                "a well needs a positive number of ways out".into(),
            ));
        }
        self.equivalent = equivalent;
        Ok(self)
    }

    /// Logarithm of the rate over `saddle` at the imaginary time `duration`,
    /// `beta hbar`, in its inverse units.
    pub fn log_transition_state_rate(
        &self,
        saddle: &StationaryPoint,
        duration: f64,
    ) -> Result<f64, SaddleError> {
        if saddle.position.len() != self.minimum.position.len() {
            return Err(SaddleError::Shape(
                "a well and its saddle need the same coordinates".into(),
            ));
        }
        if !(duration > 0.0 && duration.is_finite()) {
            return Err(SaddleError::Invalid(
                "the imaginary time of a rate must be positive and finite".into(),
            ));
        }
        let partition = |point: &StationaryPoint, unstable| {
            point.log_partition(&self.motion, self.reduced_planck, duration, unstable)
        };
        let barrier = saddle.energy - self.minimum.energy;
        Ok(rgsafemath_core::ln_certified(self.equivalent)
            - rgsafemath_core::ln_certified(2.0 * PI * duration)
            + (partition(saddle, 1)? - partition(&self.minimum, 0)?)
            - duration * barrier / self.reduced_planck)
    }

    /// The rate through the stationary path `path` of `ring`. `native` and
    /// `hessians` have the surface at [`RingAction::points`].
    ///
    /// The ring must have one unstable direction and be an orbit of the surface
    /// ([`Self::require_orbit`]): with too few links a search converges on paths
    /// that are no orbit and have no rate. A rate that the length of the links
    /// would leave uncertain by more than 1 is refused as well, with the number
    /// of links that it needs. More links do not help against noise, so that
    /// part of [`RingRate::log_rate_error`] can be larger. The rate assumes that
    /// the ring is stationary, which
    /// [`RingState::residuals`](crate::RingState) tells, and
    /// that it does not turn on the whole.
    pub fn ring_rate(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        hessians: &[Array2<f64>],
    ) -> Result<RingRate, SaddleError> {
        type Nothing = fn(ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError>;
        self.rate_of(ring, path, native, hessians, None::<Nothing>)
    }

    /// [`Self::ring_rate`] with an error that knows how the soft vibrations
    /// change along themselves.
    ///
    /// Noise in the forces moves the ring along its softest vibration, and the
    /// Hessians on the ring do not tell how these change there. `beside` gives
    /// the Hessians for each row of points next to the ring, one for each stored
    /// node, from the same source as `hessians`: another one would add its own
    /// error. It is called at most once, and not at all when the noise hardly
    /// moves the ring. Only [`RingRate::log_rate_error`] and its mark
    /// [`RingRate::error_is_lower_limit`] differ from those of
    /// [`Self::ring_rate`].
    pub fn ring_rate_with_beside(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        hessians: &[Array2<f64>],
        beside: impl FnOnce(ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError>,
    ) -> Result<RingRate, SaddleError> {
        self.rate_of(ring, path, native, hessians, Some(beside))
    }

    fn rate_of(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        hessians: &[Array2<f64>],
        beside: Option<impl FnOnce(ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError>>,
    ) -> Result<RingRate, SaddleError> {
        let about = RingFluctuations::new(ring, path, hessians, &self.motion)?;
        let moving = &about.held;
        let action = ring.evaluate(path, native)?.action;
        let momenta = momenta(ring, &about.nodes);
        let energy_spread = self.orbit_spread(ring, path, native, Some(hessians), &momenta)?;
        let phase_speed = phase_speed(&momenta);
        let resting = self.resting(ring)?;
        let chain = moving.chain()?;
        let still = resting.chain()?;
        let (own, rest) = (chain.determinant(), still.determinant());
        let (Some(moves), Some(rests)) = (own.log_abs_det, rest.log_abs_det) else {
            return Err(SaddleError::Solver(
                "the fluctuations of the ring or of its well are singular or unresolved".into(),
            ));
        };
        let well = FamilyLoop {
            action: self.collapsed(ring)?.action,
            weight: 1.0,
            log_jacobian: resting.orbit.log_volume,
            fluctuations: rest.clone(),
        };
        let family = [FamilyLoop {
            action,
            weight: own.duration,
            log_jacobian: rgsafemath_core::ln_certified(phase_speed) + moving.orbit.log_volume,
            fluctuations: own.clone(),
        }];
        let residuals = chain.apply(moving.planes.view())?;
        let residual = |column: usize| norm(&residuals.column(column).to_owned()) / ring.step();
        let rigid = moving.planes.ncols() - 1;
        let mesh_log_rate = log_family_rate(&well, &family, self.reduced_planck, self.equivalent)?;
        let orbit = self.continuous(ring, &about, native, hessians)?;
        let (weight, partition) = (orbit.weight()?, self.log_partition(ring.duration())?);
        let noise = orbit.noise()?;
        let mut moved = orbit.error_of_noise(&chain, noise, None)?;
        // An isolated molecule has its bend from the Hessians on the ring.
        let known = matches!(self.motion, RigidMotion::Molecule(_));
        let (mut way, mut share) = (Vec::new(), 0.0);
        if beside.is_some() || !known {
            way = orbit.way_of_noise(&chain, noise, &means(&momenta, about.nodes.len()))?;
            share = largest_norm(&way) / extent(path);
        }
        let mut unseen = None;
        if share > SETTLED {
            if let Some(beside) = beside {
                let bend = bend_beside(ring, path, &orbit, way, beside)?;
                // One way tells nothing about the others, so it takes nothing away.
                moved = moved.max(orbit.error_of_noise(&chain, noise, Some(&bend))?);
            } else {
                let (well, rest) = (&self.minimum.position, &self.minimum.hessian);
                let change = orbit.change_along(&chain, &way, well, rest)?;
                let unclear = if share > UNCLEAR { f64::INFINITY } else { 0.0 };
                unseen = Some(change.unwrap_or(unclear));
            }
        }
        let rested = self
            .minimum
            .error_of_noise(&self.motion, ring.duration(), noise)?;
        let log_rate_error = rgsafemath_core::hypot_certified(
            weight.error,
            DEVIATIONS * rgsafemath_core::hypot_certified(moved, rested),
        );
        Ok(RingRate {
            log_rate: weight.logarithm - partition + rgsafemath_core::ln_certified(self.equivalent),
            log_rate_error,
            error_is_lower_limit: unseen.is_some_and(|change| change > log_rate_error),
            mesh_log_rate,
            phase_speed,
            log_determinant_ratio: moves - rests,
            inertia: own.inertia,
            energy_spread,
            phase_residual: residual(rigid),
            rigid_residual: (0..rigid).map(residual).fold(0.0, f64::max),
        })
    }

    /// The whole ring with the surface at its nodes.
    fn continuous(
        &self,
        ring: &RingAction,
        about: &RingFluctuations,
        native: &[PotentialEvaluation],
        hessians: &[Array2<f64>],
    ) -> Result<ContinuousLoop<'_>, SaddleError> {
        let nodes = &about.nodes;
        let hessians: Vec<_> = hessians
            .iter()
            .map(|hessian| symmetric_part(hessian.view(), "ring Hessian"))
            .collect::<Result<_, _>>()?;
        let node = |(i, position): (usize, &Array1<f64>)| {
            let point = ring.point_of(i);
            LoopNode {
                position: position.clone(),
                // From the well, so that a large total energy does not round.
                energy: native[point].energy - self.minimum.energy,
                gradient: native[point].gradient.clone(),
                hessian: hessians[point].clone(),
            }
        };
        Ok(ContinuousLoop {
            nodes: nodes.iter().enumerate().map(node).collect(),
            steps: vec![ring.step(); nodes.len()],
            resting: None,
            mirrored: matches!(ring.closure(), RingClosure::Reflected),
            motion: &self.motion,
            shape: about.held.shape,
            reduced_planck: self.reduced_planck,
        })
    }

    /// Logarithm of the partition function of the well over `duration`, from
    /// its own energy.
    fn log_partition(&self, duration: f64) -> Result<f64, SaddleError> {
        self.minimum
            .log_partition(&self.motion, self.reduced_planck, duration, 0)
    }

    /// Refuse a path of `ring` that is no orbit of the surface, because its
    /// links are too long for the motion ([`orbit_check`](crate::orbit_check)),
    /// or because the gradients in `native` do not match its energies.
    /// `native` has the surface at [`RingAction::points`]. The result is
    /// [`RingRate::energy_spread`].
    ///
    /// [`Self::ring_rate`] does this itself, and with the Hessians it compares
    /// the gradients more closely. Without them exact gradients on long links
    /// can be taken for wrong ones, so where the Hessians are known its answer
    /// counts. [`Self::ring_response`] and [`RingFluctuations`] get no energies
    /// and cannot check.
    pub fn require_orbit(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
    ) -> Result<f64, SaddleError> {
        if matches!(ring.closure(), RingClosure::Image { .. }) {
            return Err(SaddleError::Invalid(
                "a path that ends on an image of its start does not return to its well".into(),
            ));
        }
        ring.evaluate(path, native)?;
        self.orbit_spread(ring, path, native, None, &momenta(ring, &ring.ring(path)?))
    }

    /// The check for the momenta of [`momenta`].
    fn orbit_spread(
        &self,
        ring: &RingAction,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        hessians: Option<&[Array2<f64>]>,
        momenta: &[[Array1<f64>; 2]],
    ) -> Result<f64, SaddleError> {
        let native = &native[..ring.nodes()];
        let potential: Vec<_> = native.iter().map(|at| at.energy).collect();
        let momenta = means(momenta, ring.nodes());
        let orbit = require_orbit(&potential, &momenta, self.minimum.energy);
        refuse_wrong_forces(orbit, path, native, hessians)
    }

    /// The action of the ring collapsed to the minimum.
    pub(crate) fn collapsed(&self, ring: &RingAction) -> Result<RingEvaluation, SaddleError> {
        let at_minimum = PotentialEvaluation {
            energy: self.minimum.energy,
            gradient: Array1::zeros(self.minimum.position.len()),
        };
        ring.evaluate(
            &vec![self.minimum.position.clone(); ring.nodes()],
            &vec![at_minimum; ring.nodes()],
        )
    }

    /// The ring collapsed to the minimum, on the planes of its rigid motions.
    pub(crate) fn resting(&self, ring: &RingAction) -> Result<HeldLoop, SaddleError> {
        let minimum = &self.minimum;
        if ring.dimension() != minimum.position.len() {
            return Err(SaddleError::Shape(format!(
                "a ring in {} coordinates does not leave a well in {}",
                ring.dimension(),
                minimum.position.len()
            )));
        }
        let hessian = symmetric_part(minimum.hessian.view(), "Hessian of a well")?;
        let link = ring.reference().quadratic(hessian.view(), hessian.view())?;
        let shape = minimum.shape(&self.motion, &hessian)?;
        let orbit = self
            .motion
            .orbit_as(&vec![minimum.position.clone(); ring.links()], shape)?;
        Ok(HeldLoop {
            links: vec![link; ring.links()],
            planes: orbit.directions.clone(),
            orbit,
            shape,
        })
    }
}

/// The momenta with which every link leaves its first node and arrives at its
/// second one.
fn momenta(ring: &RingAction, nodes: &[Array1<f64>]) -> Vec<[Array1<f64>; 2]> {
    let kernel = ring.reference().kernel();
    nodes
        .iter()
        .enumerate()
        .map(|(j, q)| {
            let next = &nodes[(j + 1) % nodes.len()];
            [
                kernel.l.dot(next) - kernel.a.dot(q),
                kernel.right_endpoint().dot(next) - kernel.l.t().dot(q),
            ]
        })
        .collect()
}

/// The mean of the momenta with which the links arrive at the first `nodes`
/// nodes and leave them.
fn means(momenta: &[[Array1<f64>; 2]], nodes: usize) -> Vec<Array1<f64>> {
    let links = momenta.len();
    (0..nodes)
        .map(|j| (&momenta[j][0] + &momenta[(j + links - 1) % links][1]) * 0.5)
        .collect()
}

/// The momentum at every stored node of `path`.
pub(crate) fn node_momenta(
    ring: &RingAction,
    path: &[Array1<f64>],
) -> Result<Vec<Array1<f64>>, SaddleError> {
    Ok(means(&momenta(ring, &ring.ring(path)?), ring.nodes()))
}

/// Length of the velocity of all nodes: the mean square of the momenta at the
/// two ends of every link.
fn phase_speed(momenta: &[[Array1<f64>; 2]]) -> f64 {
    let squares: f64 = momenta.iter().flatten().map(|p| p.dot(p)).sum();
    (0.5 * squares).sqrt()
}

/// The derivative of the logarithm of the phase speed in every node.
pub(crate) fn phase_speed_slopes(ring: &RingAction, nodes: &[Array1<f64>]) -> Vec<Array1<f64>> {
    let kernel = ring.reference().kernel();
    let momenta = momenta(ring, nodes);
    let share = 0.5 / phase_speed(&momenta).powi(2);
    let mut slopes = vec![Array1::zeros(ring.dimension()); nodes.len()];
    for (j, [leaving, arriving]) in momenta.iter().enumerate() {
        slopes[j].scaled_add(-share, &(kernel.a.dot(leaving) + kernel.l.dot(arriving)));
        let next = kernel.l.t().dot(leaving) + kernel.right_endpoint().dot(arriving);
        slopes[(j + 1) % nodes.len()].scaled_add(share, &next);
    }
    slopes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonic_reference::ReferenceDiscretization;
    use crate::mass_metric::MassMetric;
    use ndarray::{Axis, array};

    /// Atoms at `x` with a spring of the stiffness `4 + pair` between every
    /// two of them, all at rest.
    fn sprung(x: &Array1<f64>, masses: &Array1<f64>) -> (StationaryPoint, RigidMotion) {
        let d = x.len();
        let metric = MassMetric::atoms(masses.view(), d).unwrap();
        let roots = metric.sqrt_vector();
        let mut hessian = Array2::<f64>::zeros((d, d));
        let atoms = d / 3;
        let pairs = (0..atoms).flat_map(|a| (a + 1..atoms).map(move |b| (a, b)));
        for (pair, (a, b)) in pairs.enumerate() {
            let apart = &x.slice(s![3 * a..3 * a + 3]) - &x.slice(s![3 * b..3 * b + 3]);
            let length = apart.dot(&apart).sqrt();
            let mut along = Array1::<f64>::zeros(d);
            along.slice_mut(s![3 * a..3 * a + 3]).assign(&apart);
            along
                .slice_mut(s![3 * b..3 * b + 3])
                .scaled_add(-1.0, &apart);
            let along = (along / length / &roots).insert_axis(Axis(1));
            hessian += &(along.dot(&along.t()) * (4.0 + pair as f64));
        }
        let point = StationaryPoint {
            position: x * &roots,
            energy: -0.3,
            hessian,
        };
        (point, RigidMotion::Molecule(metric))
    }

    /// A vibration of the frequency `w` on `n` free links of the duration `h`
    /// has the partition function `1 / 2 sinh(n asinh(w h / 2))`, and the free
    /// motions have the classical one on any mesh.
    #[test]
    fn a_ring_at_rest_has_the_partition_function_of_its_links() {
        let (hbar, duration) = (0.7, 2.1);
        for (x, masses, rigid) in [
            (array![0.3, 0.1, -0.2, 1.0, 0.7, 0.4], array![1.5, 4.0], 5),
            (
                array![0.0, 0.0, 0.1, 1.0, 0.2, 0.0, 1.8, 1.1, -0.2],
                array![1.0, 16.0, 2.5],
                6,
            ),
        ] {
            let (point, motion) = sprung(&x, &masses);
            let d = x.len();
            let (_, inner, orbit) = point.inner(&motion).unwrap();
            assert_eq!(orbit.directions.ncols(), rigid);
            let frequencies = exact_eigh(inner.view()).unwrap().0.mapv(f64::sqrt);
            assert_eq!(frequencies.len(), d - rigid);
            let free = orbit.log_volume - 0.5 * rigid as f64 * (2.0 * PI * hbar * duration).ln();
            let well = MetastableWell::new(point.clone(), motion.clone(), hbar).unwrap();
            for (closure, nodes) in [
                (RingClosure::Periodic, 1),
                (RingClosure::Periodic, 7),
                (RingClosure::Reflected, 4),
            ] {
                let reference = Array2::zeros((d, d));
                let kind = ReferenceDiscretization::default();
                let ring = RingAction::new(reference.view(), kind, duration, nodes, closure);
                let ring = ring.unwrap();
                let (n, h) = (ring.links() as f64, ring.step());
                let vibrations: f64 = frequencies
                    .iter()
                    .map(|w| (2.0 * (n * (0.5 * w * h).asinh()).sinh()).ln())
                    .sum();
                let rest = well.resting(&ring).unwrap();
                let chain = rest.chain().unwrap();
                let gaussian = chain.determinant().log_gaussian(hbar, 0).unwrap();
                let found = gaussian + rest.orbit.log_volume;
                assert!((found - (free - vibrations)).abs() < 1e-11, "{n} links");
            }
            // The limit of many links.
            let exact: f64 = frequencies
                .iter()
                .map(|w| (2.0 * (0.5 * w * duration).sinh()).ln())
                .sum();
            let found = point.log_partition(&motion, hbar, duration, 0).unwrap();
            assert!((found - (free - exact)).abs() < 1e-12);
        }
    }
}
