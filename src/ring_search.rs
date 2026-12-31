//! Search for the stationary path of a ring.
//!
//! [`optimize_ring`] moves the nodes of a [`RingAction`] on given constraint
//! planes until the forces vanish around the ring. Every step solves the
//! Newton equations of the ring by block elimination along its links, in time
//! linear in their number (Winter and Richardson, J. Chem. Theory Comput. 15,
//! 2816 (2019), doi:10.1021/acs.jctc.8b01267). An instanton is a saddle of the
//! action. Newton's method converges to it as to any other stationary point;
//! Rommel, Goumans and Kästner (J. Chem. Theory Comput. 7, 690 (2011),
//! doi:10.1021/ct100658y) compare it with searches that follow a mode.
//!
//! The Hessians of [`PathSurface::search_hessians`] may come from a model. They
//! only propose steps, and a step is kept when the forces of the surface
//! decrease. Where the model is too poor for that,
//! [`RingSearchOptions::refine_above`] solves the equations again for the
//! curvature of the surface itself, which enters through products with vectors
//! alone: flexible GMRES (Saad, SIAM J. Sci. Comput. 14, 461 (1993),
//! doi:10.1137/0914028) with the ring of the model as preconditioner. The
//! equations are solved to a tenth of the force. An inexact Newton iteration of
//! this kind converges (Dembo, Eisenstat and Steihaug, SIAM J. Numer. Anal. 19,
//! 400 (1982), doi:10.1137/0719025), and each of its steps starts downhill in
//! the norm of the force.
//!
//! # Examples
//!
//! At the period 30 the cubic well `q^2 (1 - q) / 2` has a periodic orbit with
//! the action of its bounce, `8 / 15`, to twelve digits. Half of the ring is
//! enough to find it:
//!
//! ```
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
//! use rginstanton::{
//!     PathSurface, PointSurface, ReferenceDiscretization, RingAction, RingClosure,
//!     RingSearchOptions, SaddleError, optimize_ring,
//! };
//!
//! struct Cubic;
//! impl PointSurface for Cubic {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let q = q[0];
//!         Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
//!     }
//! }
//! impl PathSurface for Cubic {
//!     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
//!         Ok(q.iter().map(|q| array![[1.0 - 3.0 * q]]).collect())
//!     }
//! }
//!
//! let (nodes, period) = (100, 30.0);
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, period, nodes, RingClosure::Reflected)?;
//! let start: Vec<_> = (0..nodes)
//!     .map(|j| array![(0.5 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let options = RingSearchOptions::default();
//! let found = optimize_ring(&ring, &start, None, &Cubic, &options, |_| ())?;
//! assert!(found.converged());
//! // The error of the time step is `-h^2 / 63`.
//! let error = found.state.evaluation.action - 8.0 / 15.0;
//! assert!((error / (found.ring.step().powi(2) / 63.0) + 1.0).abs() < 0.01);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, Axis};
use rgmin::krylov::{Fgmres, fgmres};
#[cfg(test)]
use std::f64::consts::PI;

use crate::arc_newton::constrained_step;
use crate::cyclic_chain::{CyclicChain, apply_links};
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::GaussianSegment;
use crate::harmonic_reference::PotentialEvaluation;
use crate::orbit_check::is_no_orbit;
use crate::path_search::{
    ActionError, PathConstraints, PathSearchCounts, PathSearchStatus, PathSurface, Stepper,
    TrustRegion, blocks, evaluate_points, flat, hessian_products, hessians_at, largest_norm, norm,
};
use crate::ring::{RingAction, RingClosure, RingEvaluation};
use crate::ring_rate::node_momenta;

/// Hessian-vector products a refined step may take.
const REFINEMENT_PRODUCTS: usize = 24;

/// Longest link, in units of `1 / omega` of the fastest vibration along the
/// path, that is not blamed for a search that stalls.
const LONGEST_LINK: f64 = 1.0;

/// Length of the links of a second try in the same units. This length, 0.3,
/// is shorter than both 0.45 and 0.5. Of 128 model wells whose first links
/// were too long, all led to a rate with links of 0.45 and 123 with links
/// of 0.5.
const FINER_LINK: f64 = 0.3;

/// Shares of the reference that a search keeps, one after the other, when it
/// cannot leave all of it at once.
const FADING: [f64; 3] = [0.5, 0.25, 0.0];

/// Steps on the ring of each share.
const FADING_STEPS: usize = 20;

/// [`RingSearchOptions::refine_above`] of these steps. The search Hessians may
/// be those of a model and the reason why the search has stopped.
const FADING_REFINEMENT: f64 = 0.5;

/// A converged search goes on as long as a step leaves less than this part of
/// the force or of the step after it. Noise in the forces ends that. A step cut
/// to [`RingSearchOptions::maximum_step`] has to gain its share of the rest.
const SETTLING: f64 = 0.9;

/// Most of these steps, without those that were cut.
const SETTLING_STEPS: usize = 8;

/// Longest such step that is left out, over the extent of the path.
const SETTLED: f64 = 1e-6;

/// Extent of a path that has come to rest in one point, over that of the first
/// path. More nodes rest there as well.
const AT_REST: f64 = 1e-3;

/// Tolerances, step limits and variants of [`optimize_ring`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RingSearchOptions {
    /// Largest accepted norm of the action gradient of a node per unit of its
    /// time.
    pub force_tolerance: f64,
    pub constraint_tolerance: f64,
    /// Longest displacement of a node in one step.
    pub maximum_step: f64,
    /// Radius around the first path, node by node, that the search does not
    /// leave: the trust region of a search on a model.
    pub maximum_displacement: f64,
    pub maximum_iterations: usize,
    /// Halvings of one step before the search gives up.
    pub maximum_backtracks: usize,
    /// Whether the forces of the constraints must vanish as well. Turn it off
    /// for a path that the constraints hold away from a stationary one.
    pub full_stationarity: bool,
    /// Solve for the curvature of the surface itself when the step of the
    /// search Hessians leaves more than this fraction of the force. With zero
    /// every step is solved that way, and the step of the search Hessians is
    /// not tried; with none no step is.
    pub refine_above: Option<f64>,
    /// Longest displacement of a node in the differences that stand in for
    /// Hessian-vector products of a surface without them.
    pub hessian_step: f64,
    /// Most stored nodes of a second try, which a reflected ring without
    /// constraints gets when its links are too long for an orbit; see
    /// [`optimize_ring`]. With zero the search keeps the given ring: there is
    /// no second try, and the reference stays.
    pub maximum_nodes: usize,
}

impl Default for RingSearchOptions {
    fn default() -> Self {
        Self {
            force_tolerance: 1e-7,
            constraint_tolerance: 1e-10,
            maximum_step: 0.1,
            maximum_displacement: f64::INFINITY,
            maximum_iterations: 64,
            maximum_backtracks: 24,
            full_stationarity: true,
            refine_above: None,
            hessian_step: 5e-5,
            maximum_nodes: 1024,
        }
    }
}

with_setters!(RingSearchOptions {
    with_force_tolerance => force_tolerance: val f64,
    with_constraint_tolerance => constraint_tolerance: val f64,
    with_maximum_step => maximum_step: val f64,
    with_maximum_displacement => maximum_displacement: val f64,
    with_maximum_iterations => maximum_iterations: val usize,
    with_maximum_backtracks => maximum_backtracks: val usize,
    with_full_stationarity => full_stationarity: val bool,
    with_refine_above => refine_above: opt f64,
    with_hessian_step => hessian_step: val f64,
    with_maximum_nodes => maximum_nodes: val usize,
});

impl RingSearchOptions {
    pub(crate) fn require(&self) -> Result<(), SaddleError> {
        let positive = |v: f64| v > 0.0 && v.is_finite();
        let refuse = |what: &str| Err(SaddleError::Invalid(what.into()));
        if ![
            self.force_tolerance,
            self.constraint_tolerance,
            self.maximum_step,
            self.hessian_step,
        ]
        .into_iter()
        .all(positive)
            || self.maximum_backtracks == 0
            || self.maximum_displacement.is_nan()
            || self.maximum_displacement <= 0.0
        {
            return refuse("a ring search needs positive tolerances and step limits");
        }
        if self
            .refine_above
            .is_some_and(|fraction| !(0.0..1.0).contains(&fraction))
        {
            return refuse("the fraction of the force that a step may leave is below one");
        }
        Ok(())
    }

    /// Whether the search has ended with these residuals, and how.
    fn judge(&self, residuals: &RingResiduals) -> Option<PathSearchStatus> {
        if residuals.constraint > self.constraint_tolerance {
            return None;
        }
        let tolerance = self.force_tolerance;
        if residuals.constrained_force <= tolerance
            && (!self.full_stationarity || residuals.force <= tolerance)
        {
            return Some(PathSearchStatus::Converged);
        }
        // What is left is the force of the constraints, and steps on their
        // planes change it no further.
        (residuals.constrained_force <= 0.1 * tolerance).then_some(PathSearchStatus::Held)
    }
}

/// How far a ring is from stationary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RingResiduals {
    /// Largest norm of a node's action gradient per unit of its time.
    pub force: f64,
    /// The same without the components along the constraint normals.
    pub constrained_force: f64,
    /// Distance from the constraint planes.
    pub constraint: f64,
}

/// One accepted path of a search.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingState {
    /// The stored nodes.
    pub path: Vec<Array1<f64>>,
    /// The surface at [`RingAction::points`].
    pub native: Vec<PotentialEvaluation>,
    pub evaluation: RingEvaluation,
    pub residuals: RingResiduals,
    /// Work until this state was found.
    pub counts: PathSearchCounts,
}

/// The last accepted path of a search and the reason it is the last.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingSearch {
    /// The ring of `state`. It has more nodes than the given one when a second
    /// try has converged, and no reference when the search has left it out.
    pub ring: RingAction,
    pub state: RingState,
    pub status: PathSearchStatus,
}

impl RingSearch {
    pub fn converged(&self) -> bool {
        self.status == PathSearchStatus::Converged
    }
}

/// The steps of one search, on the surface or on a model of it.
pub(crate) struct Search<'a, S: ?Sized> {
    pub(crate) action: &'a RingAction,
    constraints: &'a PathConstraints,
    surface: &'a S,
    pub(crate) options: RingSearchOptions,
    /// The links without a potential, when steps are refined.
    free: Vec<GaussianSegment>,
    /// Around the first path on the constraint planes.
    region: TrustRegion,
    /// Of the surface of this search, when it is a model.
    error: Option<ActionError>,
    /// Fractions of one step that are tried.
    pub(crate) trials: usize,
    pub(crate) counts: PathSearchCounts,
    /// The search Hessians at the points of the last step.
    hessians: Vec<Array2<f64>>,
    /// Whether the next step takes these Hessians, which an earlier search has
    /// left next to the first path.
    inherited: bool,
    /// Whether the last step had no solution.
    unsolved: bool,
}

/// Why a second try stopped, in the words of its status. A try that
/// converged has nothing to add.
fn second_try_stopped(status: &PathSearchStatus) -> &str {
    match status {
        PathSearchStatus::IterationLimit => "It used its steps.",
        PathSearchStatus::Held => "The constraints hold the path.",
        PathSearchStatus::NoDescent => "No shorter step lowered the force.",
        PathSearchStatus::TrustBoundary => "It reached the displacement it was allowed.",
        PathSearchStatus::Unresolved(text) => text,
        PathSearchStatus::Converged => "",
    }
}

/// Find a stationary path of `action` near `initial`.
///
/// `constraints` act on the stored nodes. Without the surface's own symmetries
/// a periodic ring needs one, for where on the ring the path starts, and a
/// reflected ring none. `observe` sees the first state and every accepted one,
/// for a checkpoint or a log. A search that ends early returns its last state
/// with the reason; an error is one of the surface or of the input.
///
/// A reflected ring without constraints whose links are too long is tried once
/// more, from the first path on as many nodes as the fastest vibration along
/// the path needs, up to [`RingSearchOptions::maximum_nodes`]. That happens
/// when the links are too long for this vibration and the search stops at a
/// singular step or at its limit of iterations, and when it converges on a path
/// that is no orbit ([`orbit_check`](crate::orbit_check)) and has no rate.
/// The check needs no evaluation. When the second try converges,
/// [`RingSearch::ring`] is the ring with more nodes. Otherwise the outcome is
/// that of the first try.
///
/// A reference with a curvature along the motion moves the stationary path off
/// the orbit, and the rate of such a path can miss its own error. The search
/// therefore goes on from the path it has found on the ring without a reference,
/// which [`RingSearch::ring`] then is. That takes three or four more steps as a
/// rule, and none on a ring whose reference is a zero matrix. A search that
/// stops on the way halves the reference twice before it takes the rest out,
/// with [`RingSearchOptions::refine_above`] of 0.5 where none is given and up to
/// 20 steps for each part. When it finds no orbit the outcome stays. So it does
/// for a path that constraints hold away from a stationary one, and on a ring
/// that ends on an image of its start: these have no rate.
///
/// A force within the tolerance can leave a soft vibration, such as the bend of
/// a nearly straight molecule, far from its minimum. A search that has converged
/// therefore goes on while the next step is longer than a millionth of the
/// extent of the path, until only the noise of the forces is left, in at most
/// eight steps and those that [`RingSearchOptions::maximum_step`] cuts short. At
/// a tolerance that suits exact forces, such as the default, it seldom needs any. A first path that has already converged costs one set of
/// Hessians for this.
///
/// The rate takes [`RingSearch::ring`] and not `action`. The counts are those of
/// all tries, `observe` sees the states of all, and
/// [`RingSearchOptions::maximum_iterations`] holds for each.
pub fn optimize_ring<S: PathSurface + ?Sized>(
    action: &RingAction,
    initial: &[Array1<f64>],
    constraints: Option<&PathConstraints>,
    surface: &S,
    options: &RingSearchOptions,
    mut observe: impl FnMut(&RingState),
) -> Result<RingSearch, SaddleError> {
    let none = PathConstraints::none(action.nodes() * action.dimension());
    let constraints = constraints.unwrap_or(&none);
    let (mut search, first) = Search::begin(action, constraints, surface, *options, initial)?;
    let (mut state, mut status) = search.run(first, options.maximum_iterations, &mut observe)?;
    state.counts = search.counts;
    let alone = action.closure() == &RingClosure::Reflected && constraints.planes().is_none();
    let more = if alone && options.maximum_nodes > action.nodes() {
        search.finer(initial, &state, &status)?
    } else {
        None
    };
    let (mut ring, mut hessians) = (action.clone(), search.hessians);
    if let Some(nodes) = more.filter(|nodes| *nodes <= options.maximum_nodes) {
        let finer = action.with_nodes(nodes)?;
        let path = reflected_path_on(initial, nodes);
        let none = PathConstraints::none(nodes * finer.dimension());
        let (mut second, mut first) = Search::begin(&finer, &none, surface, *options, &path)?;
        second.counts.add(&state.counts);
        first.counts = second.counts;
        let (mut found, end) = second.run(first, options.maximum_iterations, &mut observe)?;
        let counts = second.counts;
        if end == PathSearchStatus::Converged {
            found.counts = counts;
            hessians = second.hessians;
            (state, status, ring) = (found, end, finer);
        } else {
            state.counts = counts;
            if let PathSearchStatus::Unresolved(reason) = &mut status {
                reason.push_str(&format!(
                    ". A second try with {nodes} nodes did not converge: {}",
                    second_try_stopped(&end)
                ));
            }
        }
    }
    let mut found = RingSearch {
        ring,
        state,
        status,
    };
    if found.may_leave_reference(initial, options) {
        let free = PathConstraints::none(found.ring.nodes() * found.ring.dimension());
        let planes = if alone { &free } else { constraints };
        let options = &options.with_full_stationarity(true);
        hessians = found.leave_reference(planes, hessians, surface, options, &mut observe)?;
    }
    if found.converged() {
        found.settle(constraints, hessians, surface, options, observe)?;
    }
    Ok(found)
}

impl RingSearch {
    /// Whether the search from `initial` goes on without the reference.
    pub(crate) fn may_leave_reference(
        &self,
        initial: &[Array1<f64>],
        options: &RingSearchOptions,
    ) -> bool {
        options.maximum_nodes > 0
            && self.converged()
            && self.state.residuals.force <= options.force_tolerance
            && has_reference_to_leave(&self.ring)
            && extent(&self.state.path) > AT_REST * extent(initial)
    }

    /// Go on without the reference, from the converged path and the `hessians`
    /// of the last step to it. A search that stops on the way there takes the
    /// reference out in parts, with the curvature of the surface itself.
    pub(crate) fn leave_reference<S: PathSurface + ?Sized>(
        &mut self,
        constraints: &PathConstraints,
        hessians: Vec<Array2<f64>>,
        surface: &S,
        options: &RingSearchOptions,
        mut observe: impl FnMut(&RingState),
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let kept = hessians.clone();
        let ring = self.ring.without_reference()?;
        let (end, better, found) =
            self.follow(ring, constraints, hessians, surface, options, &mut observe)?;
        self.state.counts = end.state.counts;
        if better {
            *self = end;
            return Ok(found);
        }
        if end.converged() {
            return Ok(kept);
        }
        let options = RingSearchOptions {
            refine_above: options.refine_above.or(Some(FADING_REFINEMENT)),
            maximum_iterations: options.maximum_iterations.min(FADING_STEPS),
            ..*options
        };
        let (mut last, mut hessians) = (self.clone(), Vec::new());
        for share in FADING {
            let ring = self.ring.with_reference_share(share)?;
            let (end, better, found) = last.follow(
                ring,
                constraints,
                Vec::new(),
                surface,
                &options,
                &mut observe,
            )?;
            self.state.counts = end.state.counts;
            if !better {
                return Ok(kept);
            }
            (last, hessians) = (end, found);
        }
        *self = last;
        Ok(hessians)
    }

    /// Go on from the converged path until only the noise of the forces is
    /// left. `hessians` are those of the last step to it, and none when the first
    /// path had converged.
    ///
    /// A force that the tolerance accepts leaves a soft vibration, such as the
    /// bend of a nearly straight molecule, far from its minimum, and the rate
    /// takes the Hessian there. The length of the next step tells that, and the
    /// force does not.
    fn settle<S: PathSurface + ?Sized>(
        &mut self,
        constraints: &PathConstraints,
        hessians: Vec<Array2<f64>>,
        surface: &S,
        options: &RingSearchOptions,
        mut observe: impl FnMut(&RingState),
    ) -> Result<(), SaddleError> {
        let none = PathConstraints::none(self.ring.nodes() * self.ring.dimension());
        let constraints = if constraints.planes().is_none() {
            &none
        } else {
            constraints
        };
        let ring = self.ring.clone();
        let (mut search, mut state) = Search::resume(&ring, constraints, surface, *options, self)?;
        let least = SETTLED * extent(&state.path);
        let far = |step: &Vec<Array1<f64>>| largest_norm(step) > least;
        if !hessians.is_empty() {
            search.hessians = hessians;
            if !search.step_from(&state)?.as_ref().is_some_and(far) {
                return Ok(());
            }
        }
        search.look_along(&mut state)?;
        let mut step = search.step_from(&state)?;
        let mut whole = 0;
        for _ in 0..options.maximum_iterations.max(SETTLING_STEPS) {
            let Some(own) = step.filter(far) else { break };
            let share = search.admitted(&own);
            let mut next = search.trial(&state, &own, share)?;
            search.look_along(&mut next)?;
            let Some(further) = search.step_from(&next)? else {
                break;
            };
            let left = [
                norm(&flat(&further)) / norm(&flat(&own)),
                search.merit(&next) / search.merit(&state),
            ];
            let left = left[0].min(left[1]);
            if !(left < 1.0 && search.outcome(&next) == Some(PathSearchStatus::Converged)) {
                break;
            }
            state = search.accept(next);
            observe(&state);
            self.state = state.clone();
            whole += usize::from(share == 1.0);
            if left > 1.0 - (1.0 - SETTLING) * share || whole == SETTLING_STEPS {
                break;
            }
            step = Some(further);
        }
        self.state.counts = search.counts;
        Ok(())
    }

    /// Where the search on `ring` from this path ends, and whether that can take
    /// the place of this path.
    fn follow<S: PathSurface + ?Sized>(
        &self,
        ring: RingAction,
        constraints: &PathConstraints,
        hessians: Vec<Array2<f64>>,
        surface: &S,
        options: &RingSearchOptions,
        observe: impl FnMut(&RingState),
    ) -> Result<(Self, bool, Vec<Array2<f64>>), SaddleError> {
        let (mut search, first) = Search::resume(&ring, constraints, surface, *options, self)?;
        search.inherited = !hessians.is_empty();
        search.hessians = hessians;
        let (mut state, status) = search.run(first, options.maximum_iterations, observe)?;
        state.counts = search.counts;
        let better = search.improves(self, &state, &status)?;
        let hessians = std::mem::take(&mut search.hessians);
        let end = Self {
            ring,
            state,
            status,
        };
        Ok((end, better, hessians))
    }
}

/// Whether the ring has a rate that a curvature of its reference can spoil.
pub(crate) fn has_reference_to_leave(ring: &RingAction) -> bool {
    !matches!(ring.closure(), RingClosure::Image { .. })
        && ring.reference().curvature().iter().any(|k| *k != 0.0)
}

/// Longest distance of a node from the first one.
fn extent(path: &[Array1<f64>]) -> f64 {
    path.iter()
        .map(|node| norm(&(node - &path[0])))
        .fold(0.0, f64::max)
}

/// The path of a reflected ring on another number of nodes. Such a path is
/// even about both of its ends, so it is a sum of cosines.
fn reflected_path_on(path: &[Array1<f64>], nodes: usize) -> Vec<Array1<f64>> {
    let given = path.len();
    let wave = |k: usize, j: usize, n: usize| {
        rgsafemath_core::cospi_certified(k as f64 * (j as f64 + 0.5) / n as f64)
    };
    let amplitudes: Vec<_> = (0..given)
        .map(|k| {
            let share = if k == 0 { 1.0 } else { 2.0 } / given as f64;
            let mut sum = Array1::zeros(path[0].len());
            for (j, point) in path.iter().enumerate() {
                sum.scaled_add(share * wave(k, j, given), point);
            }
            sum
        })
        .collect();
    (0..nodes)
        .map(|j| {
            let mut point = Array1::zeros(path[0].len());
            for (k, amplitude) in amplitudes.iter().enumerate() {
                point.scaled_add(wave(k, j, nodes), amplitude);
            }
            point
        })
        .collect()
}

impl<'a, S: PathSurface + ?Sized> Search<'a, S> {
    /// A search from the stored nodes `initial`, and its first state.
    pub(crate) fn begin(
        action: &'a RingAction,
        constraints: &'a PathConstraints,
        surface: &'a S,
        options: RingSearchOptions,
        initial: &[Array1<f64>],
    ) -> Result<(Self, RingState), SaddleError> {
        let mut search = Self::new(action, constraints, surface, options, initial)?;
        let state = search.measure(search.region.centre.clone())?;
        Ok((search, state))
    }

    /// A search on `action` from the path of `found`, and its first state.
    pub(crate) fn resume(
        action: &'a RingAction,
        constraints: &'a PathConstraints,
        surface: &'a S,
        options: RingSearchOptions,
        found: &RingSearch,
    ) -> Result<(Self, RingState), SaddleError> {
        let RingState { path, native, .. } = &found.state;
        let mut search = Self::new(action, constraints, surface, options, path)?;
        search.counts = found.state.counts;
        let state = search.state(path.clone(), native.clone())?;
        Ok((search, state))
    }

    /// Take the search Hessians along the path of `state`.
    pub(crate) fn look_along(&mut self, state: &mut RingState) -> Result<(), SaddleError> {
        let points = self.action.points(&state.path)?;
        self.hessians = hessians_at(self.surface, &points)?;
        self.counts.search_hessians += points.len();
        state.counts = self.counts;
        Ok(())
    }

    /// The step from `state` to the zero of the gradient for the search Hessians
    /// at hand, or none where the ring has a free direction.
    fn step_from(&self, state: &RingState) -> Result<Option<Vec<Array1<f64>>>, SaddleError> {
        let links = self.action.stored_links(&self.hessians)?;
        let planes = self.constraints.planes();
        let Ok(chain) = CyclicChain::new(&links, self.action.twist(), planes) else {
            return Ok(None);
        };
        let step = constrained_step(
            &chain,
            &state.evaluation.gradient,
            None,
            self.constraints.normals().view(),
            self.constraints.defect(&state.path).view(),
        );
        Ok(step.ok().map(|step| step.displacement))
    }

    /// Whether `state`, where this search has ended, is an orbit that can take
    /// the place of `found`.
    pub(crate) fn improves(
        &self,
        found: &RingSearch,
        state: &RingState,
        status: &PathSearchStatus,
    ) -> Result<bool, SaddleError> {
        Ok(*status == PathSearchStatus::Converged
            && extent(&state.path) > AT_REST * extent(&found.state.path)
            && (self.hessians.is_empty() || !self.misses_orbit(state)?))
    }

    fn new(
        action: &'a RingAction,
        constraints: &'a PathConstraints,
        surface: &'a S,
        options: RingSearchOptions,
        initial: &[Array1<f64>],
    ) -> Result<Self, SaddleError> {
        options.require()?;
        let total = action.nodes() * action.dimension();
        if constraints.normals().nrows() != total {
            return Err(SaddleError::Shape(format!(
                "constraints on {} coordinates of a ring with {total}",
                constraints.normals().nrows()
            )));
        }
        let points = action.points(initial)?.len();
        let free = match options.refine_above {
            Some(_) => {
                let d = action.dimension();
                action.stored_links(&vec![Array2::zeros((d, d)); points])?
            }
            None => Vec::new(),
        };
        let mut path = initial.to_vec();
        constraints.enforce(&mut path);
        Ok(Self {
            action,
            constraints,
            surface,
            options,
            free,
            region: TrustRegion {
                centre: path,
                radius: options.maximum_displacement,
            },
            error: None,
            trials: options.maximum_backtracks,
            counts: PathSearchCounts::default(),
            hessians: Vec::new(),
            inherited: false,
            unsolved: false,
        })
    }

    /// The same search from `measured` on a model of the surface, and its first
    /// state: action and gradient are those of `measured`.
    pub(crate) fn on_model<'b, M: PathSurface + ?Sized>(
        &self,
        model: &'b M,
        measured: &RingState,
        options: RingSearchOptions,
    ) -> Result<(Search<'b, M>, RingState), SaddleError>
    where
        'a: 'b,
    {
        let (mut search, mut state) = Search::begin(
            self.action,
            self.constraints,
            model,
            options,
            &measured.path,
        )?;
        let (exact, own) = (&measured.evaluation, &mut state.evaluation);
        search.error = Some(ActionError::between(
            &state.path,
            (exact.action, &exact.gradient),
            (own.action, &own.gradient),
        ));
        search.correct(&state.path, own);
        state.residuals = search.residuals(&state.path, &state.evaluation);
        Ok((search, state))
    }

    /// Add what the action of a model leaves out.
    fn correct(&self, path: &[Array1<f64>], evaluation: &mut RingEvaluation) {
        if let Some(error) = &self.error {
            let copies = (self.action.links() / self.action.nodes()) as f64;
            let values = (&mut evaluation.action, evaluation.gradient.as_mut_slice());
            error.correct(path, copies, values);
        }
    }

    fn residuals(&self, path: &[Array1<f64>], evaluation: &RingEvaluation) -> RingResiduals {
        let largest = |gradient: &[Array1<f64>]| largest_norm(gradient) / self.action.step();
        RingResiduals {
            force: largest(&evaluation.gradient),
            constrained_force: largest(&self.constraints.tangent(&evaluation.gradient)),
            constraint: norm(&self.constraints.defect(path)),
        }
    }

    pub(crate) fn measure(&mut self, path: Vec<Array1<f64>>) -> Result<RingState, SaddleError> {
        let points = self.action.points(&path)?;
        let native = evaluate_points(self.surface, &points)?;
        self.counts.evaluations += points.len();
        self.counts.batches += 1;
        self.state(path, native)
    }

    /// The state of `path` with the surface at its points.
    fn state(
        &self,
        path: Vec<Array1<f64>>,
        native: Vec<PotentialEvaluation>,
    ) -> Result<RingState, SaddleError> {
        let mut evaluation = self.action.evaluate(&path, &native)?;
        self.correct(&path, &mut evaluation);
        Ok(RingState {
            residuals: self.residuals(&path, &evaluation),
            path,
            native,
            evaluation,
            counts: self.counts,
        })
    }

    /// Norm of the gradient on the constraint planes over all nodes. A Newton
    /// step on the planes starts downhill in it, which it need not do in the
    /// largest force of a node or in the force of the constraints.
    pub(crate) fn merit(&self, state: &RingState) -> f64 {
        norm(&flat(&self.constraints.tangent(&state.evaluation.gradient)))
    }

    /// The state after `scale` times a step.
    fn trial(
        &mut self,
        state: &RingState,
        step: &[Array1<f64>],
        scale: f64,
    ) -> Result<RingState, SaddleError> {
        let mut path: Vec<_> = state
            .path
            .iter()
            .zip(step)
            .map(|(point, displacement)| point + &(displacement * scale))
            .collect();
        self.constraints.enforce(&mut path);
        let path = self.region.admit(path);
        self.measure(path)
    }

    /// The fraction of a step that keeps every node within its limit.
    fn admitted(&self, step: &[Array1<f64>]) -> f64 {
        (self.options.maximum_step / largest_norm(step)).min(1.0)
    }

    fn accept(&mut self, mut state: RingState) -> RingState {
        self.counts.steps += 1;
        state.counts = self.counts;
        state
    }

    /// Length of a link in units of `1 / omega` of the fastest vibration along
    /// the path of the last step, zero before the first one.
    fn link_length(&self) -> Result<f64, SaddleError> {
        let mut stiffest = 0.0_f64;
        for hessian in &self.hessians {
            stiffest = stiffest.max(exact_eigh(hessian.view())?.0.fold(0.0, |a, v| a.max(*v)));
        }
        Ok(self.action.step() * stiffest.sqrt())
    }

    /// Nodes with links of [`FINER_LINK`] where the ring has them of `length`.
    fn enough_nodes(&self, length: f64) -> usize {
        (self.action.nodes() as f64 * length / FINER_LINK).ceil() as usize
    }

    /// Nodes for a second try, when long links are why the search from `initial`
    /// ended at `state` without an orbit.
    fn finer(
        &self,
        initial: &[Array1<f64>],
        state: &RingState,
        status: &PathSearchStatus,
    ) -> Result<Option<usize>, SaddleError> {
        let longest = match status {
            PathSearchStatus::Unresolved(_) if self.unsolved => LONGEST_LINK,
            PathSearchStatus::IterationLimit => LONGEST_LINK,
            PathSearchStatus::Converged
                if !self.hessians.is_empty()
                    && extent(&state.path) > AT_REST * extent(initial)
                    && self.misses_orbit(state)? =>
            {
                FINER_LINK
            }
            _ => return Ok(None),
        };
        let length = self.link_length()?;
        let nodes = self.enough_nodes(length);
        Ok((length > longest && nodes > self.action.nodes()).then_some(nodes))
    }

    /// Whether the energy changes too much along the stationary path of `state`
    /// for an orbit.
    fn misses_orbit(&self, state: &RingState) -> Result<bool, SaddleError> {
        let momenta = node_momenta(self.action, &state.path)?;
        let nodes = self.action.nodes();
        let (native, hessians) = (&state.native[..nodes], &self.hessians[..nodes]);
        is_no_orbit(&state.path, native, hessians, &momenta)
    }

    /// Why the search ends at `state`, where the step has the `error` of a ring
    /// with an almost free direction. The path can move along it and keep its
    /// force, as it does when its turn has left the end of half a ring.
    fn stall(&mut self, state: &RingState, error: &SaddleError) -> Result<String, SaddleError> {
        self.unsolved = true;
        let nodes = self.action.nodes();
        let length = self.link_length()?;
        let cause = if length > LONGEST_LINK {
            let enough = self.enough_nodes(length);
            format!(
                "The links are too long for the motion: each lasts {length:.1} times 1/omega of the fastest vibration along the path; use about {enough} nodes instead of {nodes}"
            )
        } else if let Some(turn) = self.inner_turn(&state.path) {
            format!(
                "The path turns back at node {turn} of {nodes}, and a reflected ring turns at its ends only; start from a path that turns there"
            )
        } else {
            "Start from a path closer to the orbit, or hold this direction with a constraint".into()
        };
        Ok(format!(
            "{error}. The search stopped with a force of {:.1e}. {cause}",
            state.residuals.force
        ))
    }

    /// The node between the ends of a reflected ring at which its path turns
    /// back.
    fn inner_turn(&self, path: &[Array1<f64>]) -> Option<usize> {
        if self.action.closure() != &RingClosure::Reflected {
            return None;
        }
        let links: Vec<_> = path.windows(2).map(|ends| &ends[1] - &ends[0]).collect();
        // Nodes at rest in the well turn back by rounding, and a turn halfway
        // between two nodes leaves a link without a length.
        let still = 1e-3 * largest_norm(&links);
        let moving: Vec<_> = links
            .iter()
            .enumerate()
            .filter(|(_, link)| norm(link) > still)
            .collect();
        moving
            .windows(2)
            .map(|pair| (pair[1].0, pair[0].1.dot(pair[1].1)))
            .filter(|(_, along)| *along < 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(node, _)| node)
    }

    /// The step to the zero of the gradient for the Hessians of the surface,
    /// to a tenth of the gradient or until the products are used up. `chain`
    /// holds the search Hessians.
    fn refined_step(
        &mut self,
        state: &RingState,
        points: &[Array1<f64>],
        chain: &CyclicChain<'_>,
    ) -> Result<Vec<Array1<f64>>, Failure> {
        let (action, constraints, surface) = (self.action, self.constraints, self.surface);
        let (nodes, difference) = (action.nodes(), self.options.hessian_step);
        let twist = action.twist().map(|twist| twist.to_owned());
        let (free, counts) = (&self.free, &mut self.counts);
        let apply = |v: ArrayView1<'_, f64>| -> Result<Array1<f64>, Failure> {
            let moved = action.point_displacements(&blocks(&v.to_owned(), nodes));
            let products = hessian_products(surface, points, &moved, difference, counts)?;
            let kinetic = apply_links(free, twist.as_ref(), v.insert_axis(Axis(1)));
            let mut response = blocks(&kinetic.column(0).to_owned(), nodes);
            for (own, part) in response.iter_mut().zip(action.potential_response(products)) {
                *own += &part;
            }
            Ok(flat(&constraints.tangent(&response)))
        };
        let precondition = |v: ArrayView1<'_, f64>| -> Result<Array1<f64>, Failure> {
            let solved = chain.solve(v.insert_axis(Axis(1)));
            let solved = solved.map_err(Failure::Solver)?;
            Ok(solved.values.column(0).to_owned())
        };
        let right = -flat(&constraints.tangent(&state.evaluation.gradient));
        let limits = Fgmres::default()
            .with_rtol(0.1)
            .with_max_products(REFINEMENT_PRODUCTS);
        let report = fgmres(apply, precondition, right.view(), None, &limits, |_| ())?;
        Ok(blocks(&report.x, nodes))
    }
}

impl<S: PathSurface + ?Sized> Stepper for Search<'_, S> {
    type State = RingState;

    fn outcome(&self, state: &RingState) -> Option<PathSearchStatus> {
        self.options.judge(&state.residuals)
    }

    fn advance(
        &mut self,
        state: &RingState,
    ) -> Result<Result<RingState, PathSearchStatus>, SaddleError> {
        let options = self.options;
        if self.region.bounds(&state.path) {
            return Ok(Err(PathSearchStatus::TrustBoundary));
        }
        let points = self.action.points(&state.path)?;
        if !std::mem::take(&mut self.inherited) {
            self.counts.search_hessians += points.len();
            self.hessians = hessians_at(self.surface, &points)?;
        }
        let links = self.action.stored_links(&self.hessians)?;
        let planes = self.constraints.planes();
        let chain = match CyclicChain::new(&links, self.action.twist(), planes) {
            Ok(chain) => chain,
            Err(error) => return Ok(Err(PathSearchStatus::Unresolved(error.to_string()))),
        };
        let mut step = match constrained_step(
            &chain,
            &state.evaluation.gradient,
            None,
            self.constraints.normals().view(),
            self.constraints.defect(&state.path).view(),
        ) {
            Ok(step) => step.displacement,
            Err(error) => {
                let reason = self.stall(state, &error)?;
                return Ok(Err(PathSearchStatus::Unresolved(reason)));
            }
        };
        let current = self.merit(state);
        if let Some(fraction) = options.refine_above {
            if fraction > 0.0 {
                let next = self.trial(state, &step, self.admitted(&step))?;
                if self.merit(&next) <= fraction * current {
                    return Ok(Ok(self.accept(next)));
                }
            }
            step = match self.refined_step(state, &points, &chain) {
                Ok(step) => step,
                Err(Failure::Surface(error)) => return Err(error),
                Err(Failure::Solver(error)) => {
                    let reason = self.stall(state, &error)?;
                    return Ok(Err(PathSearchStatus::Unresolved(reason)));
                }
            };
        }
        let mut scale = self.admitted(&step);
        for _ in 0..self.trials {
            let next = self.trial(state, &step, scale)?;
            if self.merit(&next) < current {
                return Ok(Ok(self.accept(next)));
            }
            scale *= 0.5;
        }
        Ok(Err(PathSearchStatus::NoDescent))
    }
}

/// What can end the solution of the refined equations.
enum Failure {
    Surface(SaddleError),
    Solver(SaddleError),
}

impl From<SaddleError> for Failure {
    fn from(error: SaddleError) -> Self {
        Self::Surface(error)
    }
}

impl From<rgmin::Error> for Failure {
    fn from(error: rgmin::Error) -> Self {
        Self::Solver(SaddleError::Solver(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointSurface;
    use crate::harmonic_reference::ReferenceDiscretization;
    use crate::path_search::separation;
    use crate::ring::RingClosure;
    use ndarray::{ArrayView2, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// What the search Hessians are.
    #[derive(Clone, Copy)]
    enum Model {
        Scaled(f64),
        /// The curvature at the origin, wherever the path is.
        Constant,
    }

    /// A curve with its first two derivatives.
    type Curve = fn(f64) -> [f64; 3];

    /// A curve along the first coordinate and a coupled harmonic mode.
    struct Valley {
        curve: Curve,
        model: Model,
        products: bool,
        evaluations: AtomicUsize,
    }

    const STIFF: f64 = 4.0;

    impl Valley {
        fn new(curve: Curve) -> Self {
            Self {
                curve,
                model: Model::Scaled(1.0),
                products: true,
                evaluations: AtomicUsize::new(0),
            }
        }

        fn hessian(&self, q: ArrayView1<f64>) -> Array2<f64> {
            Array2::from_diag(&array![(self.curve)(q[0])[2], STIFF])
        }
    }

    impl PointSurface for Valley {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            let [energy, slope, _] = (self.curve)(q[0]);
            Ok((
                energy + 0.5 * STIFF * q[1] * q[1],
                array![slope, STIFF * q[1]],
            ))
        }

        fn hessian_vector(
            &self,
            q: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(self.products.then(|| self.hessian(q).dot(&v)))
        }
    }

    impl PathSurface for Valley {
        fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            let origin = Array1::zeros(2);
            Ok(q.rows()
                .into_iter()
                .map(|q| match self.model {
                    Model::Scaled(factor) => self.hessian(q) * factor,
                    Model::Constant => self.hessian(origin.view()),
                })
                .collect())
        }
    }

    /// `q^2 (1 - q) / 2`: the bounce `sech^2(t / 2)` with the action `8 / 15`.
    fn cubic(q: f64) -> [f64; 3] {
        [0.5 * q * q * (1.0 - q), q - 1.5 * q * q, 1.0 - 3.0 * q]
    }

    /// `1 - cos q`: the kink `4 atan(e^t)` with the action `8`.
    fn pendulum(q: f64) -> [f64; 3] {
        [1.0 - q.cos(), q.sin(), q.cos()]
    }

    const PERIOD: f64 = 30.0;
    const BOUNCE: f64 = 8.0 / 15.0;

    fn tight() -> RingSearchOptions {
        RingSearchOptions::default().with_force_tolerance(1e-10)
    }

    /// A ring around the reference `diag(k, STIFF)`, or without a reference.
    fn ring(
        reference: Option<ReferenceDiscretization>,
        nodes: usize,
        closure: RingClosure,
    ) -> RingAction {
        let (curvature, kind) = match reference {
            Some(kind) => (Array2::from_diag(&array![1.0, STIFF]), kind),
            None => (Array2::zeros((2, 2)), ReferenceDiscretization::default()),
        };
        RingAction::new(curvature.view(), kind, PERIOD, nodes, closure).unwrap()
    }

    /// The bounce around the middle of the ring, or down from its top when
    /// only half of it is stored. `width` stretches it in time.
    fn bounce(action: &RingAction, width: f64) -> Vec<Array1<f64>> {
        let start = match action.closure() {
            RingClosure::Reflected => 0.0,
            _ => -0.5 * PERIOD,
        };
        (0..action.nodes())
            .map(|j| {
                let t = start + (j as f64 + 0.5) * action.step();
                let q = (0.5 * t / width).cosh().powi(-2);
                array![q, 0.05 * q]
            })
            .collect()
    }

    /// Unit normal along the velocity of the bounce, which fixes its phase.
    fn phase(action: &RingAction) -> PathConstraints {
        let path = bounce(action, 1.0);
        let n = path.len();
        let velocity: Vec<_> = (0..n)
            .map(|j| array![path[(j + 1) % n][0] - path[(j + n - 1) % n][0], 0.0])
            .collect();
        let velocity = flat(&velocity);
        let normal = &velocity / norm(&velocity);
        PathConstraints::new(normal.insert_axis(Axis(1)), array![0.0]).unwrap()
    }

    /// The mesh error of the action is `-h^2 / 24` times the time integral of
    /// the squared gradient of what the trapezoid sees. That is the whole
    /// potential for free links, `integral q''^2 dt = 8 / 21`, and the cubic
    /// term around the harmonic reference, `integral (3 q^2 / 2)^2 dt =
    /// 144 / 35`. The fitted coupling is `1 - w^2 h^2 / 12` of the free one, which
    /// adds `w^2 integral q'^2 dt = 8 / 15` to the first.
    #[test]
    fn the_action_of_the_bounce_has_the_error_of_its_links() {
        let surface = Valley::new(cubic);
        let given = tight().with_maximum_nodes(0);
        for (reference, coefficient) in [
            (None, -1.0 / 63.0),
            (
                Some(ReferenceDiscretization::SymmetricResidual),
                -6.0 / 35.0,
            ),
            (
                Some(ReferenceDiscretization::FrequencyFittedKinetic),
                -1.0 / 63.0 - 1.0 / 45.0,
            ),
        ] {
            for nodes in [100, 200] {
                let action = ring(reference, nodes, RingClosure::Reflected);
                let start = bounce(&action, 1.3);
                let found = optimize_ring(&action, &start, None, &surface, &given, |_| ()).unwrap();
                assert!(found.converged(), "{:?}", found.status);
                assert_eq!(found.ring, action);
                assert!(found.state.residuals.force <= 1e-10);
                let square = action.step().powi(2);
                let error = found.state.evaluation.action - BOUNCE;
                let ratio = error / (coefficient * square);
                assert!((ratio - 1.0).abs() < square, "{ratio} at {nodes}");
                assert!(found.state.path.iter().all(|q| q[1].abs() < 1e-9));
            }
        }
    }

    #[test]
    fn half_a_ring_and_a_ring_with_a_fixed_phase_give_the_same_path() {
        let surface = Valley::new(cubic);
        let half = ring(None, 60, RingClosure::Reflected);
        let whole = ring(None, 120, RingClosure::Periodic);
        let stored = optimize_ring(&half, &bounce(&half, 1.0), None, &surface, &tight(), |_| ());
        let phase = phase(&whole);
        let start = bounce(&whole, 1.0);
        let full = optimize_ring(&whole, &start, Some(&phase), &surface, &tight(), |_| ());
        let (stored, full) = (stored.unwrap(), full.unwrap());
        assert!(stored.converged() && full.converged(), "{:?}", full.status);
        let (a, b) = (&stored.state, &full.state);
        assert!((a.evaluation.action - b.evaluation.action).abs() < 1e-13);
        // The whole ring has its top in the middle, the half at its start.
        for (j, q) in a.path.iter().enumerate() {
            assert!(norm(&(q - &b.path[60 + j])) < 1e-9);
            assert!(norm(&(q - &b.path[59 - j])) < 1e-9);
        }
    }

    /// From one minimum to the next: the kink costs `8`, the ring of finite
    /// period `32 exp(-T)` less, and `integral sin^2 q dt = 8 / 3` sets
    /// the mesh error `-h^2 / 9`.
    #[test]
    fn a_ring_that_ends_in_the_next_cell_is_the_kink() {
        let surface = Valley::new(pendulum);
        let closure = || RingClosure::Image {
            twist: Array2::eye(2),
            offset: array![2.0 * PI, 0.0],
        };
        for nodes in [150, 300] {
            let action = ring(None, nodes, closure());
            let time = |j: usize| action.step() * (j as f64 - 0.5 * nodes as f64);
            let start: Vec<_> = (0..nodes)
                .map(|j| array![4.0 * time(j).exp().atan(), 0.02 * time(j).cos()])
                .collect();
            let velocity: Vec<_> = (0..nodes)
                .map(|j| array![time(j).cosh().recip(), 0.0])
                .collect();
            let velocity = flat(&velocity);
            let normal = (&velocity / norm(&velocity)).insert_axis(Axis(1));
            let target = normal.t().dot(&flat(&start));
            let phase = PathConstraints::new(normal, target).unwrap();
            let found = optimize_ring(&action, &start, Some(&phase), &surface, &tight(), |_| ());
            let found = found.unwrap();
            assert!(
                found.converged(),
                "{:?} {:?}",
                found.status,
                found.state.residuals
            );
            // One value more than there are nodes: the image of the first.
            assert_eq!(found.state.native.len(), nodes + 1);
            let square = action.step().powi(2);
            let ratio = (found.state.evaluation.action - 8.0) / (-square / 9.0);
            assert!((ratio - 1.0).abs() < square, "{ratio}");
        }
    }

    #[test]
    fn products_of_the_surface_make_up_for_a_poor_model() {
        let action = ring(None, 40, RingClosure::Reflected);
        let start = bounce(&action, 1.1);
        let run = |model, products, options: &RingSearchOptions| {
            let surface = Valley {
                model,
                products,
                ..Valley::new(cubic)
            };
            let found = optimize_ring(&action, &start, None, &surface, options, |_| ()).unwrap();
            let used = surface.evaluations.load(Ordering::Relaxed);
            assert_eq!(found.state.counts.evaluations, used);
            found
        };
        let exact = run(Model::Scaled(1.0), true, &tight());
        assert!(exact.converged());
        assert_eq!(exact.state.counts.hessian_actions, 0);
        let same = |found: &RingSearch| {
            assert!(found.converged(), "{:?}", found.status);
            let change = found.state.evaluation.action - exact.state.evaluation.action;
            assert!(change.abs() < 1e-13);
        };
        // A model that is 15 per cent off costs steps, and the products of the
        // surface save them again.
        let slow = run(Model::Scaled(1.15), true, &tight());
        same(&slow);
        let always = run(Model::Scaled(1.15), true, &tight().with_refine_above(0.0));
        same(&always);
        assert!(always.state.counts.steps < slow.state.counts.steps);
        assert!(always.state.counts.hessian_actions > 0);
        // Steps of the model that leave less than half of the force are kept.
        let mixed = run(Model::Scaled(1.15), true, &tight().with_refine_above(0.5));
        same(&mixed);
        assert!(mixed.state.counts.hessian_actions < always.state.counts.hessian_actions);
        // The curvature of the well has no negative direction at all, so its
        // steps do not lead to a saddle.
        assert!(!run(Model::Constant, true, &tight()).converged());
        for products in [true, false] {
            same(&run(
                Model::Constant,
                products,
                &tight().with_refine_above(0.0),
            ));
        }
        let plain = Valley {
            products: false,
            ..Valley::new(cubic)
        };
        let lost = tight().with_refine_above(0.0).with_hessian_step(1e-17);
        let error = optimize_ring(&action, &start, None, &plain, &lost, |_| ()).unwrap_err();
        assert!(error.to_string().contains("the step 1e-17"), "{error}");
    }

    /// Hold the mean of the ring away from that of the bounce.
    #[test]
    fn a_path_that_its_constraint_holds_is_stationary_on_the_plane_only() {
        let surface = Valley::new(cubic);
        let action = ring(None, 60, RingClosure::Reflected);
        let start = bounce(&action, 1.0);
        let mut normal = Array1::<f64>::zeros(120);
        normal.iter_mut().step_by(2).for_each(|v| *v = 1.0);
        let normal = (&normal / norm(&normal)).insert_axis(Axis(1));
        let target = normal.t().dot(&flat(&start)) * 1.1;
        let mean = PathConstraints::new(normal, target).unwrap();
        let run = |options: RingSearchOptions| {
            optimize_ring(&action, &start, Some(&mean), &surface, &options, |_| ()).unwrap()
        };
        let held = run(tight());
        assert_eq!(held.status, PathSearchStatus::Held);
        let free = run(tight().with_full_stationarity(false));
        assert!(free.converged());
        for found in [&held, &free] {
            let residuals = &found.state.residuals;
            assert!(residuals.constrained_force <= 1e-10 && residuals.force > 1e-4);
            // One constraint: its force is the whole gradient.
            let gradient = &found.state.evaluation.gradient;
            let along = mean.components(gradient)[0].abs();
            assert!((along - norm(&flat(gradient))).abs() < 1e-10);
        }
    }

    #[test]
    fn a_search_reports_every_state_and_why_it_ended() {
        let surface = Valley::new(cubic);
        let action = ring(None, 40, RingClosure::Reflected);
        let start = bounce(&action, 1.3);
        let mut seen = Vec::new();
        let found = optimize_ring(&action, &start, None, &surface, &tight(), |state| {
            seen.push((state.residuals, state.counts));
        })
        .unwrap();
        assert!(found.converged());
        assert_eq!(seen.len(), found.state.counts.steps + 1);
        assert_eq!(seen[0].1.steps, 0);
        assert_eq!(seen.last().unwrap().0, found.state.residuals);
        let short = tight().with_maximum_iterations(1);
        let ended = optimize_ring(&action, &start, None, &surface, &short, |_| ()).unwrap();
        assert_eq!(ended.status, PathSearchStatus::IterationLimit);
        assert_eq!(ended.state.counts.steps, 1);
        let radius = 0.05;
        let near = tight().with_maximum_displacement(radius);
        let held = optimize_ring(&action, &start, None, &surface, &near, |_| ()).unwrap();
        assert_eq!(held.status, PathSearchStatus::TrustBoundary);
        let distance = separation(&held.state.path, &start);
        assert!((distance - radius).abs() < 1e-12, "{distance}");
        // Already stationary: the constant path in the well.
        let rest = vec![array![0.0, 0.0]; 40];
        let still = optimize_ring(&action, &rest, None, &surface, &tight(), |_| ()).unwrap();
        assert!(still.converged());
        assert_eq!(still.state.counts.steps, 0);
        assert_eq!(still.state.evaluation.action, 0.0);
    }

    /// Half a ring and a bounce on it around `centre`, of the height at which
    /// one direction gets free.
    fn free_bounce(nodes: usize, centre: f64) -> (RingAction, Vec<Array1<f64>>) {
        let surface = Valley::new(cubic);
        let action = ring(
            Some(ReferenceDiscretization::default()),
            nodes,
            RingClosure::Reflected,
        );
        let path = |height: f64| -> Vec<_> {
            (0..nodes)
                .map(|j| (j as f64 + 0.5) * action.step() - centre)
                .map(|t| array![height * (0.5 * t).cosh().powi(-2), 0.0])
                .collect()
        };
        let unstable = |height: f64| {
            let hessians = hessians_at(&surface, &path(height)).unwrap();
            let links = action.stored_links(&hessians).unwrap();
            let chain = CyclicChain::new(&links, None, None).unwrap();
            chain.determinant().inertia.negative > 0
        };
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            *(if unstable(middle) {
                &mut high
            } else {
                &mut low
            }) = middle;
        }
        let start = path(high);
        (action, start)
    }

    /// Why a single try from [`free_bounce`] ends.
    fn reason(nodes: usize, centre: f64) -> String {
        let (action, start) = free_bounce(nodes, centre);
        let once = tight().with_maximum_nodes(0);
        let surface = Valley::new(cubic);
        let found = optimize_ring(&action, &start, None, &surface, &once, |_| ()).unwrap();
        assert_eq!(found.state.counts.steps, 0);
        assert_eq!(found.ring, action);
        match found.status {
            PathSearchStatus::Unresolved(reason) => reason,
            status => panic!("{status:?}"),
        }
    }

    #[test]
    fn a_ring_with_a_free_direction_names_the_cause() {
        let long = reason(20, 0.0);
        assert!(long.contains("each lasts 1.5 times 1/omega"), "{long}");
        assert!(long.contains("use about 100 nodes instead of 20"), "{long}");
        let turned = reason(60, 0.25 * PERIOD);
        assert!(turned.contains("turns back at node 30 of 60"), "{turned}");
        let far = reason(60, 0.0);
        assert!(far.contains("Start from a path closer"), "{far}");
    }

    #[test]
    fn links_that_are_too_long_get_a_second_try() {
        let (action, start) = free_bounce(20, 0.0);
        let run = |options: RingSearchOptions, constraints: Option<&PathConstraints>| {
            let surface = Valley::new(cubic);
            let mut seen = Vec::new();
            let watch = |state: &RingState| seen.push((state.path.len(), state.counts));
            let found = optimize_ring(&action, &start, constraints, &surface, &options, watch);
            let found = found.unwrap();
            let used = surface.evaluations.load(Ordering::Relaxed);
            assert_eq!(found.state.counts.evaluations, used);
            assert_eq!(found.ring.nodes(), found.state.path.len());
            (found, seen)
        };
        let (found, seen) = run(tight(), None);
        assert!(found.converged(), "{:?}", found.status);
        let ring = &found.ring;
        assert_eq!((ring.nodes(), ring.duration()), (100, PERIOD));
        // The path has come to rest, where the reference moves nothing.
        assert!(extent(&found.state.path) < 1e-6);
        assert_eq!(ring.reference().curvature(), action.reference().curvature());
        assert_eq!((seen[0].0, seen[1].0), (20, 100));
        assert_eq!(seen[1].1.evaluations, 120);
        assert_eq!(seen.last().unwrap().1, found.state.counts);

        // Not when it takes too many nodes, and not on constraint planes.
        let mut normal = Array2::zeros((40, 1));
        normal[(39, 0)] = 1.0;
        let plane = PathConstraints::new(normal, array![0.0]).unwrap();
        for (options, constraints) in [
            (tight().with_maximum_nodes(99), None),
            (tight(), Some(&plane)),
        ] {
            let (once, seen) = run(options, constraints);
            assert!(!once.converged());
            assert_eq!((once.ring.nodes(), seen.len()), (20, 1));
        }

        // A second try that fails leaves the outcome of the first and names why.
        let (failed, seen) = run(tight().with_maximum_iterations(1), None);
        assert_eq!((failed.ring.nodes(), seen.len()), (20, 3));
        match &failed.status {
            PathSearchStatus::Unresolved(reason) => {
                assert!(reason.contains("instead of 20"), "{reason}");
                assert!(reason.contains("with 100 nodes did not"), "{reason}");
                assert!(reason.contains("It used its steps."), "{reason}");
            }
            status => panic!("{status:?}"),
        }
    }

    #[test]
    fn a_second_try_names_why_it_stopped() {
        let unresolved = PathSearchStatus::Unresolved("the links are too long".into());
        let cases = [
            (PathSearchStatus::IterationLimit, "It used its steps."),
            (PathSearchStatus::Held, "The constraints hold the path."),
            (
                PathSearchStatus::NoDescent,
                "No shorter step lowered the force.",
            ),
            (
                PathSearchStatus::TrustBoundary,
                "It reached the displacement it was allowed.",
            ),
            (unresolved, "the links are too long"),
            (PathSearchStatus::Converged, ""),
        ];
        for (status, words) in cases {
            assert_eq!(second_try_stopped(&status), words);
        }
    }

    #[test]
    fn a_search_goes_on_without_the_reference() {
        let run = |action: &RingAction, options: &RingSearchOptions| {
            let surface = Valley::new(cubic);
            let start = bounce(action, 1.3);
            let mut seen = Vec::new();
            let watch = |state: &RingState| seen.push(state.counts);
            let found = optimize_ring(action, &start, None, &surface, options, watch).unwrap();
            assert!(found.converged(), "{:?}", found.status);
            let used = surface.evaluations.load(Ordering::Relaxed);
            assert_eq!(found.state.counts.evaluations, used);
            assert_eq!(seen.last(), Some(&found.state.counts));
            (found, seen)
        };
        let plain = ring(None, 60, RingClosure::Reflected);
        let (free, alone) = run(&plain, &tight());
        assert_eq!(alone.len(), free.state.counts.steps + 1);
        for kind in [
            ReferenceDiscretization::SymmetricResidual,
            ReferenceDiscretization::FrequencyFittedKinetic,
        ] {
            let action = ring(Some(kind), 60, RingClosure::Reflected);
            let (kept, first) = run(&action, &tight().with_maximum_nodes(0));
            assert_eq!(kept.ring, action);
            let (found, seen) = run(&action, &tight());
            assert_eq!(
                found.ring.reference().curvature(),
                Array2::<f64>::zeros((2, 2))
            );
            assert!(separation(&found.state.path, &free.state.path) < 1e-9);
            assert!(separation(&kept.state.path, &free.state.path) > 1e-3);
            // It goes on with the values and the Hessians of the first part.
            assert_eq!(seen[..first.len()], first);
            assert_eq!(seen[first.len()], kept.state.counts);
            let (before, after) = (kept.state.counts, found.state.counts);
            let steps = after.steps - before.steps;
            assert!((1..5).contains(&steps), "{steps}");
            let hessians = after.search_hessians - before.search_hessians;
            assert_eq!(hessians, 60 * (steps - 1));
            // One step does not lead to the orbit, and neither does one more with
            // half of the reference. The first part stands.
            let surface = Valley::new(cubic);
            let once = tight().with_maximum_iterations(1);
            let path = &kept.state.path;
            let held = optimize_ring(&action, path, None, &surface, &once, |_| ()).unwrap();
            assert!(held.converged() && held.ring == action);
            assert_eq!((&held.state.path, held.state.counts.steps), (path, 2));
        }
    }

    /// A path that its plane holds against a force is not stationary, and a
    /// ring that ends on an image has no rate.
    #[test]
    fn a_path_without_a_rate_keeps_the_reference() {
        let surface = Valley::new(cubic);
        let kind = ReferenceDiscretization::default();
        let action = ring(Some(kind), 60, RingClosure::Reflected);
        let start = bounce(&action, 1.0);
        let mut normal = Array2::zeros((120, 1));
        normal[(0, 0)] = 1.0;
        let plane = PathConstraints::new(normal, array![0.8]).unwrap();
        let options = tight().with_full_stationarity(false);
        let held = optimize_ring(&action, &start, Some(&plane), &surface, &options, |_| ());
        let held = held.unwrap();
        assert!(held.converged(), "{:?}", held.status);
        assert!(held.state.residuals.force > 1e-3);
        assert_eq!(held.ring, action);

        let closure = RingClosure::Image {
            twist: Array2::eye(2),
            offset: array![2.0 * PI, 0.0],
        };
        assert!(!has_reference_to_leave(&ring(Some(kind), 60, closure)));
        assert!(has_reference_to_leave(&action));
    }

    /// No part of the search takes a step. One set of Hessians tells that no
    /// soft vibration is off its minimum.
    #[test]
    fn a_path_at_rest_on_both_rings_stays() {
        let surface = Valley::new(cubic);
        let plain = ring(None, 60, RingClosure::Reflected);
        let start = bounce(&plain, 1.3);
        let orbit = optimize_ring(&plain, &start, None, &surface, &tight(), |_| ()).unwrap();
        let action = RingAction::new(
            array![[1e-9, 0.0], [0.0, 1e-9]].view(),
            ReferenceDiscretization::default(),
            PERIOD,
            60,
            RingClosure::Reflected,
        )
        .unwrap();
        let loose = tight().with_force_tolerance(1e-6);
        let path = &orbit.state.path;
        let found = optimize_ring(&action, path, None, &surface, &loose, |_| ()).unwrap();
        assert!(found.converged() && found.ring == plain);
        assert_eq!(&found.state.path, path);
        let counts = found.state.counts;
        assert_eq!((counts.steps, counts.search_hessians), (0, 60));
    }

    /// The new nodes lie on the same curve, and the same nodes come back.
    #[test]
    fn a_reflected_path_keeps_its_curve_on_more_nodes() {
        let curve = |t: f64| array![1.0 + 0.5 * t.cos() - 0.2 * (3.0 * t).cos(), (2.0 * t).cos()];
        let on = |n: usize| -> Vec<_> {
            (0..n)
                .map(|j| curve(PI * (j as f64 + 0.5) / n as f64))
                .collect()
        };
        for nodes in [8, 9, 50] {
            let moved = reflected_path_on(&on(8), nodes);
            assert!(separation(&moved, &on(nodes)) < 1e-14);
        }
    }

    #[test]
    fn unusable_searches_are_refused() {
        let surface = Valley::new(cubic);
        let action = ring(None, 4, RingClosure::Reflected);
        let start = bounce(&action, 1.0);
        let run = |start: &[Array1<f64>], constraints: Option<&PathConstraints>, options| {
            optimize_ring(&action, start, constraints, &surface, &options, |_| ())
        };
        for options in [
            tight().with_force_tolerance(0.0),
            tight().with_constraint_tolerance(f64::NAN),
            tight().with_maximum_step(-1.0),
            tight().with_maximum_displacement(0.0),
            tight().with_maximum_displacement(f64::NAN),
            tight().with_hessian_step(f64::INFINITY),
            tight().with_maximum_backtracks(0),
            tight().with_refine_above(1.0),
            tight().with_refine_above(-0.1),
            tight().with_refine_above(f64::NAN),
        ] {
            assert!(run(&start, None, options).is_err(), "{options:?}");
        }
        assert!(run(&start[..3], None, tight()).is_err());
        assert!(run(&vec![array![f64::NAN, 0.0]; 4], None, tight()).is_err());
        let short = PathConstraints::new(array![[1.0], [0.0]], array![0.0]).unwrap();
        assert!(run(&start, Some(&short), tight()).is_err());
    }
}
