//! Search for a stationary path with a model of its surface.
//!
//! [`optimize_learned_arc`] and [`optimize_learned_ring`] find the paths of
//! [`optimize_arc`](crate::optimize_arc) and
//! [`optimize_ring`](crate::optimize_ring) from fewer evaluations. They look
//! for the whole path on the model of a [`ModelledSurface`], no farther than a
//! trust radius from the last measured path, and measure the surface along
//! what they find. The model learns the values, and the next round begins.
//!
//! The surface alone decides whether a path is stationary and whether it is
//! better than the last one: its residuals must be smaller. To the action on
//! the model belongs a correction of first order in the path, so that its
//! value and gradient at the last measured path are those of the surface.
//! Models with this consistency lead to the stationary point of the surface
//! itself (Alexandrov, Dennis, Lewis and Torczon, Struct. Optim. 15, 16
//! (1998), doi:10.1007/BF01197433): the errors of a model cost rounds and not
//! accuracy. The trust radius follows the ratio of the measured to the
//! foretold change (Nocedal and Wright, Numerical Optimization (2006),
//! algorithm 4.1, doi:10.1007/978-0-387-40065-5).
//!
//! At fixed times the steps on the model lead to a saddle with one negative
//! direction, as with [`ArcSearchOptions::index_one`]. A direct search may
//! contract a loop with more of them toward the well. The number that a model
//! has is no reason for that: with the values along one path it knows little
//! across it, finds directions that the surface does not have, and the search
//! would end in the well. Such a model is better with the curvature of the
//! well, which the action needs anyway;
//! [`CalibratedModel`](crate::CalibratedModel) puts it in.
//!
//! The forces of a model have noise, and close to the solution they do not
//! tell a better path from a worse one. The search then takes the step of
//! [`optimize_arc`](crate::optimize_arc) or
//! [`optimize_ring`](crate::optimize_ring): from the forces of the surface with
//! the curvature of the model. It can meet a tolerance below that noise.
//!
//! In the searches of Laude, Calderini, Tew and Richardson (Faraday Discuss.
//! 212, 237 (2018), doi:10.1039/c8fd00085a) the path is the stationary one of a
//! Gaussian process, and the search ends when a new fit moves it by less than
//! a hundredth of an angstrom. There the error of the fit is part of the
//! result.
//!
//! # Examples
//!
//! The model may be a cheaper surface that learns nothing. Here it has a
//! barrier that is 17 per cent too low, and the path is that of the surface
//! all the same:
//!
//! ```
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
//! use rginstanton::{
//!     LearnedPathOptions, LearnedSurface, ModelledSurface, PathSurface, PointSurface,
//!     ReferenceDiscretization, RingAction, RingClosure, RingSearchOptions, SaddleError,
//!     optimize_learned_ring,
//! };
//!
//! /// `q^2 (1 - c q) / 2`, with a barrier of `2 / (27 c^2)`.
//! struct Cubic(f64);
//! impl PointSurface for Cubic {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let (q, c) = (q[0], self.0);
//!         Ok((0.5 * q * q * (1.0 - c * q), array![q - 1.5 * c * q * q]))
//!     }
//! }
//! impl PathSurface for Cubic {
//!     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
//!         Ok(q.iter().map(|q| array![[1.0 - 3.0 * self.0 * q]]).collect())
//!     }
//! }
//! impl LearnedSurface for Cubic {
//!     fn learn(
//!         &self,
//!         _: ArrayView2<f64>,
//!         _: &[(f64, Array1<f64>)],
//!         _: ArrayView2<f64>,
//!     ) -> Result<(), SaddleError> {
//!         Ok(())
//!     }
//! }
//!
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, 30.0, 100, RingClosure::Reflected)?;
//! let start: Vec<_> = (0..100)
//!     .map(|j| array![(0.6 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let (exact, cheap) = (Cubic(1.0), Cubic(1.1));
//! let surface = ModelledSurface::new(&exact, &cheap);
//! let options = LearnedPathOptions::new(RingSearchOptions::default());
//! let found = optimize_learned_ring(&ring, &start, None, &surface, &options, |_| ())?;
//! assert!(found.converged());
//! let error = found.state.evaluation.action - 8.0 / 15.0;
//! assert!((error / (found.ring.step().powi(2) / 63.0) + 1.0).abs() < 0.01);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::Array1;
use rgmin::trust::{reduction_ratio, update_radius};

use crate::PointSurface;
use crate::arc_newton::ArcDuration;
use crate::arc_search::{self, ArcSearch, ArcSearchOptions, ArcState};
use crate::arc_tail::ArcTailAction;
use crate::checked;
use crate::error::SaddleError;
use crate::learned_surface::{LearnedSurface, MODEL_TOLERANCE, most_uncertain_nodes};
use crate::modelled_surface::ModelledSurface;
use crate::path_search::{
    PathConstraints, PathSearchCounts, PathSearchStatus, PathSurface, Settles, Stepper,
    evaluate_points, separation, stacked,
};
use crate::ring::{RingAction, RingClosure};
use crate::ring_search::{self, RingSearch, RingSearchOptions, RingState};

/// How a search uses its model.
///
/// Start from [`Self::new`] and chain the `with_*` setters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LearnedPathOptions<T> {
    /// The search. Its tolerances hold for the forces of the surface, and its
    /// steps are the measured paths it went on from. The same search runs on
    /// the model, to a tenth of the tolerances. At fixed times
    /// [`ArcSearchOptions::index_one`] is always on.
    pub search: T,
    /// The first trust radius: how far a node may move on the model before
    /// the path is measured. It doubles when the model foretold the change
    /// well, and falls to a quarter when it did not.
    pub radius: f64,
    /// Steps on the model for one proposal.
    pub model_iterations: usize,
    /// Paths that are measured in vain after a step before the search gives
    /// up.
    pub proposals: usize,
    /// Batches that a round may spend on the least known nodes of its
    /// proposals. The model learns each and proposes again, before a whole
    /// path is measured. They need a model with [`LearnedSurface::variances`]
    /// and pay when the number of evaluations counts rather than the wait for
    /// a batch.
    pub learning_batches: usize,
    /// Nodes in one of them.
    pub learning_batch: usize,
}

impl<T> LearnedPathOptions<T> {
    /// A radius of 0.1, 64 steps on the model, 8 proposals and no batches of
    /// single nodes.
    pub fn new(search: T) -> Self {
        Self {
            search,
            radius: 0.1,
            model_iterations: 64,
            proposals: 8,
            learning_batches: 0,
            learning_batch: 1,
        }
    }

    fn require(&self, maximum_displacement: f64) -> Result<(), SaddleError> {
        let refuse = |what: &str| Err(SaddleError::Invalid(what.into()));
        if !(self.radius > 0.0 && self.radius.is_finite()) {
            return refuse("a search on a model needs a trust radius");
        }
        if self.model_iterations == 0 || self.proposals == 0 || self.learning_batch == 0 {
            return refuse("a search on a model needs a step, a proposal and a node to measure");
        }
        if maximum_displacement != f64::INFINITY {
            return refuse("a search on a model has its own trust region and takes no other");
        }
        Ok(())
    }
}

with_setters!(LearnedPathOptions<T> {
    with_search => search: val T,
    with_radius => radius: val f64,
    with_model_iterations => model_iterations: val usize,
    with_proposals => proposals: val usize,
    with_learning_batches => learning_batches: val usize,
    with_learning_batch => learning_batch: val usize,
});

/// Find the stationary loop of [`optimize_arc`](crate::optimize_arc) with the
/// model of `surface`.
///
/// `observe` sees the first state and every measured one that the search went
/// on from. The counts of a state are those of the surface, except for the
/// search Hessians, which are those of the model. Values that `surface`
/// remembers are not measured again, so that a search can be taken up where
/// another one ended.
///
/// A search that has converged goes on until only the noise of the forces is
/// left, with the curvature of the model and the forces of the surface.
///
/// # Errors
///
/// Those of the surface, of the model and of the input. A search that
/// measures [`LearnedPathOptions::proposals`] paths in vain after a step
/// returns its last state with [`PathSearchStatus::NoDescent`].
pub fn optimize_learned_arc<S, M>(
    action: &ArcTailAction,
    initial: &[Array1<f64>],
    arc_duration: f64,
    constraints: &PathConstraints,
    surface: &ModelledSurface<'_, S, M>,
    options: &LearnedPathOptions<ArcSearchOptions>,
    mut observe: impl FnMut(&ArcState),
) -> Result<ArcSearch, SaddleError>
where
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    options.require(options.search.maximum_displacement)?;
    let before = [surface.evaluations(), surface.batches()];
    let mut limits = options.search;
    limits.index_one |= limits.duration == ArcDuration::Fixed;
    let start = (initial, arc_duration);
    let (mut search, first) =
        arc_search::Search::begin(action, constraints, surface, limits, start)?;
    search.strict = true;
    let mut learner = Learner::new(search, surface, options, before);
    let limit = options.search.maximum_iterations;
    let (mut state, status) = learner.finish(first, limit, &mut observe)?;
    if status == PathSearchStatus::Converged {
        state = learner
            .search
            .settle_and_look(state, false, limit, |state| {
                let mut state = state.clone();
                state.counts.evaluations = surface.evaluations() - before[0];
                state.counts.batches = surface.batches() - before[1];
                observe(&state);
            })?;
        learner.count(&mut state, 0);
    }
    Ok(ArcSearch { state, status })
}

/// Find the stationary path of [`optimize_ring`](crate::optimize_ring) with
/// the model of `surface`; see [`optimize_learned_arc`].
///
/// [`RingSearchOptions::refine_above`] belongs to a search without proposals
/// and is refused. There is no second try with more nodes when the links are too
/// long. The search leaves a reference as that one does, and the rate takes
/// [`RingSearch::ring`]. Where the model leads nowhere without the reference,
/// this part goes on with the curvature of the model alone, and then with that
/// of the surface, from differences of its gradients.
pub fn optimize_learned_ring<S, M>(
    action: &RingAction,
    initial: &[Array1<f64>],
    constraints: Option<&PathConstraints>,
    surface: &ModelledSurface<'_, S, M>,
    options: &LearnedPathOptions<RingSearchOptions>,
    mut observe: impl FnMut(&RingState),
) -> Result<RingSearch, SaddleError>
where
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    options.require(options.search.maximum_displacement)?;
    if options.search.refine_above.is_some() {
        return Err(SaddleError::Invalid(
            "a search on a model does not refine its steps with products of the surface".into(),
        ));
    }
    let none = PathConstraints::none(action.nodes() * action.dimension());
    let constraints = constraints.unwrap_or(&none);
    let before = [surface.evaluations(), surface.batches()];
    let mut found = learned_ring(
        action,
        initial,
        constraints,
        surface,
        options,
        before,
        &mut observe,
    )?;
    if found.converged() {
        let watch = |state: &RingState| observe(&counted(state, surface, before));
        found.settle(constraints, Vec::new(), surface, &options.search, watch)?;
    }
    found.state = counted(&found.state, surface, before);
    Ok(found)
}

/// `state` with the work of `surface` since `before` in its counts.
fn counted<S, M>(
    state: &RingState,
    surface: &ModelledSurface<'_, S, M>,
    before: [usize; 2],
) -> RingState
where
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    let mut state = state.clone();
    state.counts.evaluations = surface.evaluations() - before[0];
    state.counts.batches = surface.batches() - before[1];
    state
}

/// The search of [`optimize_learned_ring`] to its tolerance.
fn learned_ring<S, M>(
    action: &RingAction,
    initial: &[Array1<f64>],
    constraints: &PathConstraints,
    surface: &ModelledSurface<'_, S, M>,
    options: &LearnedPathOptions<RingSearchOptions>,
    before: [usize; 2],
    observe: &mut impl FnMut(&RingState),
) -> Result<RingSearch, SaddleError>
where
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    let (search, first) =
        ring_search::Search::begin(action, constraints, surface, options.search, initial)?;
    let limit = options.search.maximum_iterations;
    let (state, status) =
        Learner::new(search, surface, options, before).finish(first, limit, &mut *observe)?;
    let mut found = RingSearch {
        ring: action.clone(),
        state,
        status,
    };
    if !found.may_leave_reference(initial, &options.search) {
        return Ok(found);
    }
    let ring = action.without_reference()?;
    let limits = options.search.with_full_stationarity(true);
    let (search, first) = ring_search::Search::resume(&ring, constraints, surface, limits, &found)?;
    let mut learner = Learner::new(search, surface, options, before);
    let (mut state, status) = learner.finish(first, limit, &mut *observe)?;
    if status == PathSearchStatus::Converged {
        learner.search.look_along(&mut state)?;
    }
    if learner.search.improves(&found, &state, &status)? {
        return Ok(RingSearch {
            ring,
            state,
            status,
        });
    }
    found.state.counts = state.counts;
    // The curvature of the model may lead there where its values do not.
    let watch = |state: &RingState| {
        observe(&counted(state, surface, before));
    };
    found.leave_reference(constraints, Vec::new(), surface, &limits, watch)?;
    Ok(found)
}

/// Where a search on the model ended.
struct Proposal<T> {
    state: T,
    /// Steps on the model.
    steps: usize,
}

/// A search on a surface that can go ahead on a model of it.
trait OnModel: Stepper {
    /// Take up to `steps` steps on `model` from `now`, no farther than
    /// `radius`.
    fn propose<M: PathSurface + ?Sized>(
        &mut self,
        model: &M,
        now: &Self::State,
        radius: f64,
        steps: usize,
    ) -> Result<Proposal<Self::State>, SaddleError>;

    /// The step of the search itself from `now`: with the curvature of the
    /// model, and judged on the surface. It tries up to `trials` fractions.
    fn step(
        &mut self,
        now: &Self::State,
        trials: usize,
    ) -> Result<Result<Self::State, PathSearchStatus>, SaddleError>;

    /// The proposed path on the surface.
    fn measured(&mut self, proposed: &Self::State) -> Result<Self::State, SaddleError>;

    /// The residuals of `state` in one number, on the scale of `now`.
    fn merit(&self, state: &Self::State, now: &Self::State) -> f64;

    /// How far `next` is from `now`, as the trust radius counts it.
    fn distance(&self, now: &Self::State, next: &Self::State) -> f64;

    /// Where the surface is evaluated, and the time that every point stands
    /// for.
    fn points(&self, state: &Self::State) -> Result<(Vec<Array1<f64>>, Array1<f64>), SaddleError>;

    fn force_tolerance(&self) -> f64;

    /// Enter work into the counts of the search and those of `state`.
    fn count(&mut self, state: &mut Self::State, work: impl FnOnce(&mut PathSearchCounts));
}

impl<S: PathSurface + ?Sized> OnModel for arc_search::Search<'_, S> {
    fn propose<M: PathSurface + ?Sized>(
        &mut self,
        model: &M,
        now: &ArcState,
        radius: f64,
        steps: usize,
    ) -> Result<Proposal<ArcState>, SaddleError> {
        let limits = self.options;
        let options = limits
            .with_force_tolerance(MODEL_TOLERANCE * limits.force_tolerance)
            .with_energy_tolerance(MODEL_TOLERANCE * limits.energy_tolerance)
            .with_maximum_step(limits.maximum_step.min(radius))
            .with_maximum_displacement(radius);
        let (mut search, first) = self.on_model(model, now, options)?;
        search.duration_radius = radius * self.duration_per_length(now.arc_duration);
        let (state, _) = search.run(first, steps, |_| ())?;
        self.counts.search_hessians += search.counts.search_hessians;
        Ok(Proposal {
            state,
            steps: search.counts.steps,
        })
    }

    fn step(
        &mut self,
        now: &ArcState,
        trials: usize,
    ) -> Result<Result<ArcState, PathSearchStatus>, SaddleError> {
        self.trials = trials;
        self.advance(now)
    }

    fn measured(&mut self, proposed: &ArcState) -> Result<ArcState, SaddleError> {
        self.measure(proposed.path.clone(), proposed.arc_duration)
    }

    fn merit(&self, state: &ArcState, now: &ArcState) -> f64 {
        self.merit(state, now.arc_duration)
    }

    fn distance(&self, now: &ArcState, next: &ArcState) -> f64 {
        let longer = (next.arc_duration - now.arc_duration).abs();
        separation(&now.path, &next.path).max(longer / self.duration_per_length(now.arc_duration))
    }

    fn points(&self, state: &ArcState) -> Result<(Vec<Array1<f64>>, Array1<f64>), SaddleError> {
        let times = self.action.nodal_weights(state.arc_duration);
        Ok((state.path.clone(), times.into()))
    }

    fn force_tolerance(&self) -> f64 {
        self.options.force_tolerance
    }

    fn count(&mut self, state: &mut ArcState, work: impl FnOnce(&mut PathSearchCounts)) {
        work(&mut self.counts);
        state.counts = self.counts;
    }
}

impl<S: PathSurface + ?Sized> OnModel for ring_search::Search<'_, S> {
    fn propose<M: PathSurface + ?Sized>(
        &mut self,
        model: &M,
        now: &RingState,
        radius: f64,
        steps: usize,
    ) -> Result<Proposal<RingState>, SaddleError> {
        let limits = self.options;
        let options = limits
            .with_force_tolerance(MODEL_TOLERANCE * limits.force_tolerance)
            .with_maximum_step(limits.maximum_step.min(radius))
            .with_maximum_displacement(radius);
        let (mut search, first) = self.on_model(model, now, options)?;
        let (state, _) = search.run(first, steps, |_| ())?;
        self.counts.search_hessians += search.counts.search_hessians;
        Ok(Proposal {
            state,
            steps: search.counts.steps,
        })
    }

    fn step(
        &mut self,
        now: &RingState,
        trials: usize,
    ) -> Result<Result<RingState, PathSearchStatus>, SaddleError> {
        self.trials = trials;
        self.advance(now)
    }

    fn measured(&mut self, proposed: &RingState) -> Result<RingState, SaddleError> {
        self.measure(proposed.path.clone())
    }

    fn merit(&self, state: &RingState, _: &RingState) -> f64 {
        self.merit(state)
    }

    fn distance(&self, now: &RingState, next: &RingState) -> f64 {
        separation(&now.path, &next.path)
    }

    fn points(&self, state: &RingState) -> Result<(Vec<Array1<f64>>, Array1<f64>), SaddleError> {
        let points = self.action.points(&state.path)?;
        let mut times = Array1::from_elem(points.len(), self.action.step());
        if let RingClosure::Image { .. } = self.action.closure() {
            // The first node and its image share one time step.
            times[0] *= 0.5;
            times[points.len() - 1] *= 0.5;
        }
        Ok((points, times))
    }

    fn force_tolerance(&self) -> f64 {
        self.options.force_tolerance
    }

    fn count(&mut self, state: &mut RingState, work: impl FnOnce(&mut PathSearchCounts)) {
        work(&mut self.counts);
        state.counts = self.counts;
    }
}

/// The rounds of a search on a model: propose, measure, learn.
struct Learner<'a, T, O, S: ?Sized, M: ?Sized> {
    /// The search on the surface.
    search: T,
    surface: &'a ModelledSurface<'a, S, M>,
    options: &'a LearnedPathOptions<O>,
    radius: f64,
    /// Points measured in vain since the last step: the last refused path, and
    /// single nodes of a proposal. The model has to be good there too.
    aside: Vec<Array1<f64>>,
    /// Evaluations and batches of the surface before the search.
    before: [usize; 2],
}

impl<'a, T, O, S, M> Learner<'a, T, O, S, M>
where
    T: OnModel,
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    fn new(
        search: T,
        surface: &'a ModelledSurface<'a, S, M>,
        options: &'a LearnedPathOptions<O>,
        before: [usize; 2],
    ) -> Self {
        Self {
            search,
            surface,
            options,
            radius: options.radius,
            aside: Vec::new(),
            before,
        }
    }

    fn finish(
        &mut self,
        mut first: T::State,
        limit: usize,
        observe: impl FnMut(&T::State),
    ) -> Result<(T::State, PathSearchStatus), SaddleError> {
        self.count(&mut first, 0);
        let (mut state, status) = self.run(first, limit, observe)?;
        self.count(&mut state, 0);
        Ok((state, status))
    }

    /// Enter `steps` and what the surface was asked into the counts.
    fn count(&mut self, state: &mut T::State, steps: usize) {
        let [evaluations, batches] = self.before;
        let (evaluations, batches) = (
            self.surface.evaluations() - evaluations,
            self.surface.batches() - batches,
        );
        self.search.count(state, |counts| {
            counts.evaluations = evaluations;
            counts.batches = batches;
            counts.steps += steps;
        });
    }

    /// Measure the points of a proposal at which the model knows least about
    /// the forces, if it is unsure of any. A deviation within the tolerance of
    /// the forces is none.
    fn ask(&mut self, points: &[Array1<f64>], times: &Array1<f64>) -> Result<bool, SaddleError> {
        let rows = stacked(points);
        let Some(variances) = checked::variances(self.surface.model(), rows.view())? else {
            return Err(SaddleError::Invalid(
                "the model of a surface does not tell which nodes it knows least".into(),
            ));
        };
        let certain = self.search.force_tolerance().powi(2);
        let traces: Array1<f64> = variances
            .gradients
            .rows()
            .into_iter()
            .map(|row| Some(row.sum()).filter(|v| *v > certain).unwrap_or(0.0))
            .collect();
        let nodes = most_uncertain_nodes(
            rows.view(),
            traces.view(),
            times.view(),
            self.surface.measured().0.view(),
            self.options.learning_batch,
        )?;
        if nodes.is_empty() {
            return Ok(false);
        }
        let asked: Vec<_> = nodes.iter().map(|n| points[n.node].clone()).collect();
        evaluate_points(self.surface, &asked)?;
        self.aside.extend(asked);
        Ok(true)
    }

    /// Whether to go on from `next`: its residuals must be the smaller ones.
    /// Sets the radius of the next proposal.
    ///
    /// The action is no such measure. It falls all the way to the well, and
    /// every model with the measured gradient foretells a short step of it.
    fn judge(&mut self, now: &T::State, proposal: &Proposal<T::State>, next: &T::State) -> bool {
        let current = self.search.merit(now, now);
        let reduction = |state: &T::State| 1.0 - (self.search.merit(state, now) / current).powi(2);
        let (found, foretold) = (reduction(next), reduction(&proposal.state));
        let better = found > 0.0;
        let ratio = if better {
            reduction_ratio(found, foretold)
        } else {
            -1.0
        };
        let moved = self.search.distance(now, next);
        // The next path must be shorter than a refused one, not only than the
        // way that was open to it.
        let radius = if ratio < 0.25 {
            self.radius.min(moved)
        } else {
            self.radius
        };
        self.radius = update_radius(radius, ratio, moved, f64::INFINITY);
        better
    }
}

impl<T, O, S, M> Stepper for Learner<'_, T, O, S, M>
where
    T: OnModel,
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    type State = T::State;

    fn outcome(&self, state: &T::State) -> Option<PathSearchStatus> {
        self.search.outcome(state)
    }

    fn advance(
        &mut self,
        now: &T::State,
    ) -> Result<Result<T::State, PathSearchStatus>, SaddleError> {
        let options = self.options;
        let (here, _) = self.search.points(now)?;
        let (mut refused, mut batches) = (0, 0);
        while refused < options.proposals {
            let focus: Vec<_> = here.iter().chain(&self.aside).cloned().collect();
            self.surface.teach(stacked(&focus).view())?;
            let proposal = self.search.propose(
                self.surface.model(),
                now,
                self.radius,
                options.model_iterations,
            )?;
            if proposal.steps == 0 {
                // The values of the model show no better path. Close to the
                // solution that is their noise, and the curvature is good.
                let step = self.search.step(now, options.proposals - refused)?;
                return Ok(step.map(|mut next| {
                    self.aside.clear();
                    self.count(&mut next, 0);
                    next
                }));
            }
            let (points, times) = self.search.points(&proposal.state)?;
            if batches < options.learning_batches && self.ask(&points, &times)? {
                batches += 1;
                continue;
            }
            let mut next = self.search.measured(&proposal.state)?;
            if self.judge(now, &proposal, &next) {
                self.aside.clear();
                self.count(&mut next, 1);
                return Ok(Ok(next));
            }
            self.aside = points;
            refused += 1;
        }
        Ok(Err(PathSearchStatus::NoDescent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SaddleError;
    use crate::harmonic_reference::ReferenceDiscretization;
    use ndarray::{Array2, ArrayView1, ArrayView2, array};

    struct Harmonic;

    impl PointSurface for Harmonic {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.5 * q.dot(&q), q.to_owned()))
        }
    }

    impl PathSurface for Harmonic {
        fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(vec![Array2::eye(1); q.nrows()])
        }
    }

    #[test]
    fn the_points_of_a_path_share_its_time() {
        let kind = ReferenceDiscretization::default();
        let path: Vec<_> = (0..6).map(|j| array![0.1 * j as f64]).collect();
        let none = PathConstraints::none(6);
        for (closure, points) in [
            (RingClosure::Periodic, 6),
            (RingClosure::Reflected, 6),
            (
                RingClosure::Image {
                    twist: Array2::eye(1),
                    offset: array![0.6],
                },
                7,
            ),
        ] {
            let free = Array2::zeros((1, 1));
            let ring = RingAction::new(free.view(), kind, 3.0, 6, closure).unwrap();
            let options = RingSearchOptions::default();
            let (search, state) =
                ring_search::Search::begin(&ring, &none, &Harmonic, options, &path).unwrap();
            let (asked, times) = search.points(&state).unwrap();
            assert_eq!((asked.len(), times.len()), (points, points));
            assert_eq!(asked.len(), state.native.len());
            let stored = ring.step() * ring.nodes() as f64;
            assert!((times.sum() - stored).abs() < 1e-14, "{times}");
            // A node and its image have the same share.
            assert_eq!(times[0], times[points - 1]);
        }
        let shares = vec![0.1, 0.2, 0.4, 0.2, 0.1];
        let arc = ArcTailAction::new(array![[1.0]].view(), 20.0, 0.05, shares).unwrap();
        let options = ArcSearchOptions::fixed_duration();
        let (search, state) =
            arc_search::Search::begin(&arc, &none, &Harmonic, options, (&path, 5.0)).unwrap();
        let (asked, times) = search.points(&state).unwrap();
        assert_eq!(asked, path);
        assert!((times.sum() - 5.0).abs() < 1e-14);
        assert!((times[2] - 1.5).abs() < 1e-14);
    }
}
