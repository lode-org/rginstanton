//! Search for the stationary loop of an arc and its harmonic tail.
//!
//! [`optimize_arc`] moves the nodes of an [`ArcTailAction`] on given
//! constraint planes until the forces of the surface vanish along the loop.
//! With [`ArcDuration::Free`] the arc duration moves too, until the arc and
//! the tail have the same energy; the constraints then usually hold the two
//! ends of the arc near the well. With [`ArcDuration::Fixed`] the nodes keep
//! their times and one constraint holds the phase, that is the translation of
//! the loop in time; its force vanishes at the solution.
//!
//! Every accepted state is made of values of the surface alone. The Hessians
//! of [`PathSurface::search_hessians`] may come from a model, because they only
//! propose steps: a step is kept when the forces of the surface decrease. The
//! force-gradient correction ([`ArcForceGradient`]) needs Hessian-vector
//! products of the surface itself and never takes them from the search
//! Hessians.
//!
//! # Examples
//!
//! The cubic well `q^2 (1 - q) / 2` has the bounce `sech^2(t / 2)` with the
//! action `8 / 15`:
//!
//! ```
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
//! use rginstanton::{
//!     ArcSearchOptions, ArcTailAction, PathConstraints, PathSurface, PointSurface, SaddleError,
//!     optimize_arc,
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
//! let (nodes, arc) = (65, 24.0);
//! let time = |j: usize| arc * (j as f64 / (nodes - 1) as f64 - 0.5);
//! let start: Vec<_> = (0..nodes)
//!     .map(|j| array![(0.5 * time(j)).cosh().powi(-2)])
//!     .collect();
//! // The velocity of the seed fixes the phase of the loop.
//! let velocity = Array1::from_shape_fn(nodes, |j| -start[j][0] * (0.5 * time(j)).tanh());
//! let phase = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(ndarray::Axis(1));
//! let shares = vec![1.0 / (nodes - 1) as f64; nodes - 1];
//! let action = ArcTailAction::new(array![[1.0]].view(), 150.0, 0.05, shares)?;
//! let options = ArcSearchOptions::fixed_duration().with_force_gradient(true);
//! let phase = PathConstraints::new(phase, array![0.0])?;
//! let found = optimize_arc(&action, &start, arc, &phase, &Cubic, &options, |_| ())?;
//! assert!(found.converged());
//! assert!((found.state.evaluation.action - 8.0 / 15.0).abs() < 1e-3);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2};

use crate::arc_newton::{ArcDuration, ArcNewtonStep, constrained_step, index_one_kernel};
use crate::arc_tail::{ArcQuadrature, ArcTailAction, ArcTailEvaluation};
use crate::cyclic_chain::CyclicChain;
use crate::error::SaddleError;
use crate::force_gradient::{ArcForceGradient, HessianDifferences};
use crate::gaussian_segment::symmetrized;
use crate::harmonic_reference::PotentialEvaluation;
use crate::path_search::{
    ActionError, Bend, PathConstraints, PathSearchCounts, PathSearchStatus, PathSurface, SETTLED,
    Settles, Stepper, TrustRegion, agrees, check_difference, contracted, evaluate_points, extent,
    hessians_at, largest_norm, norm, separation,
};

/// Tolerances, step limits and variants of [`optimize_arc`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ArcSearchOptions {
    /// Whether the arc duration is optimized with the nodes.
    pub duration: ArcDuration,
    pub quadrature: ArcQuadrature,
    /// Largest accepted norm of the action gradient of a node divided by the
    /// node's share of the time.
    pub force_tolerance: f64,
    /// Largest accepted difference between the energies of arc and tail; not
    /// used at a fixed duration.
    pub energy_tolerance: f64,
    pub constraint_tolerance: f64,
    /// Longest displacement of a node in one step.
    pub maximum_step: f64,
    /// Largest change of the arc duration in one step, as a fraction of the
    /// shorter of arc and tail.
    pub maximum_duration_fraction: f64,
    /// Radius around the first path, node by node, that the search does not
    /// leave: the trust region of a search on a model.
    pub maximum_displacement: f64,
    pub maximum_iterations: usize,
    /// Halvings of one step before the search gives up.
    pub maximum_backtracks: usize,
    /// Whether the forces of the constraints must vanish as well. Turn it off
    /// for constraints that hold the ends of the arc.
    pub full_stationarity: bool,
    /// Add the force-gradient correction to an arc of
    /// [`ArcQuadrature::Residual`], the only one that has it.
    /// [`Self::with_force_gradient`] sets both.
    pub force_gradient: bool,
    /// First step of the differences for the correction.
    pub hessian_step: f64,
    /// Halvings of that step before its error is refused.
    pub hessian_refinements: usize,
    /// Shift the search matrix to one negative direction at every step. At a
    /// fixed duration only. Without it, a path with more negative directions
    /// is contracted toward the well first.
    pub index_one: bool,
    /// Average the outgoing and the returning leg at every step. The first
    /// path, the time shares and the constraints must have that symmetry.
    pub reflection_even: bool,
}

impl ArcSearchOptions {
    /// Nodes and arc duration, with the force-gradient correction.
    ///
    /// When the arc is cut close to the well, the energies of arc and tail
    /// tell two durations apart by less than the mesh error of the plain
    /// quadrature, and a search without the correction need not end.
    pub fn free_duration() -> Self {
        Self {
            duration: ArcDuration::Free,
            quadrature: ArcQuadrature::Residual,
            force_tolerance: 1e-7,
            energy_tolerance: 1e-9,
            constraint_tolerance: 1e-10,
            maximum_step: 0.1,
            maximum_duration_fraction: 0.25,
            maximum_displacement: f64::INFINITY,
            maximum_iterations: 64,
            maximum_backtracks: 12,
            full_stationarity: true,
            force_gradient: true,
            hessian_step: 1e-4,
            hessian_refinements: 4,
            index_one: false,
            reflection_even: false,
        }
    }

    /// Nodes at fixed times on free links, without the correction.
    ///
    /// [`ArcQuadrature::Residual`] has the curvature of the well in every link.
    /// Without the correction that moves the path off its orbit, and the rate
    /// can miss its own [`ArcRate::log_rate_error`](crate::ArcRate::log_rate_error).
    pub fn fixed_duration() -> Self {
        Self {
            duration: ArcDuration::Fixed,
            quadrature: ArcQuadrature::Positive,
            force_gradient: false,
            ..Self::free_duration()
        }
    }

    /// Set [`Self::force_gradient`]. The correction also takes
    /// [`ArcQuadrature::Residual`].
    #[must_use]
    pub fn with_force_gradient(mut self, force_gradient: bool) -> Self {
        self.force_gradient = force_gradient;
        if force_gradient {
            self.quadrature = ArcQuadrature::Residual;
        }
        self
    }

    fn require(&self) -> Result<(), SaddleError> {
        let positive = |v: f64| v > 0.0 && v.is_finite();
        let refuse = |what: &str| Err(SaddleError::Invalid(what.into()));
        if ![
            self.force_tolerance,
            self.energy_tolerance,
            self.constraint_tolerance,
            self.maximum_step,
            self.maximum_duration_fraction,
            self.hessian_step,
        ]
        .into_iter()
        .all(positive)
            || self.maximum_duration_fraction >= 1.0
            || self.maximum_backtracks == 0
            || self.maximum_displacement.is_nan()
            || self.maximum_displacement <= 0.0
        {
            return refuse("an arc search needs positive tolerances and step limits");
        }
        if self.force_gradient && self.quadrature == ArcQuadrature::Positive {
            return refuse(
                "the force-gradient correction belongs to the residual quadrature, which with_force_gradient(true) also sets",
            );
        }
        if self.index_one && self.duration == ArcDuration::Free {
            return refuse("the index of an arc search is defined at a fixed duration");
        }
        Ok(())
    }

    fn accepts(&self, residuals: &ArcResiduals) -> bool {
        residuals.constrained_force <= self.force_tolerance
            && (!self.full_stationarity || residuals.force <= self.force_tolerance)
            && (self.duration == ArcDuration::Fixed || residuals.energy <= self.energy_tolerance)
            && residuals.constraint <= self.constraint_tolerance
    }
}

impl Default for ArcSearchOptions {
    fn default() -> Self {
        Self::free_duration()
    }
}

with_setters!(ArcSearchOptions {
    with_duration => duration: val ArcDuration,
    with_quadrature => quadrature: val ArcQuadrature,
    with_force_tolerance => force_tolerance: val f64,
    with_energy_tolerance => energy_tolerance: val f64,
    with_constraint_tolerance => constraint_tolerance: val f64,
    with_maximum_step => maximum_step: val f64,
    with_maximum_duration_fraction => maximum_duration_fraction: val f64,
    with_maximum_displacement => maximum_displacement: val f64,
    with_maximum_iterations => maximum_iterations: val usize,
    with_maximum_backtracks => maximum_backtracks: val usize,
    with_full_stationarity => full_stationarity: val bool,
    with_hessian_step => hessian_step: val f64,
    with_hessian_refinements => hessian_refinements: val usize,
    with_index_one => index_one: val bool,
    with_reflection_even => reflection_even: val bool,
});

/// How far a loop is from stationary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ArcResiduals {
    /// Largest norm of a node's action gradient per unit of its time.
    pub force: f64,
    /// The same without the components along the constraint normals.
    pub constrained_force: f64,
    /// Difference between the energies of arc and tail.
    pub energy: f64,
    /// Distance from the constraint planes.
    pub constraint: f64,
}

/// One accepted loop of a search.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArcState {
    pub path: Vec<Array1<f64>>,
    /// The surface at the nodes.
    pub native: Vec<PotentialEvaluation>,
    pub arc_duration: f64,
    /// The action and its derivatives, without fluctuation links.
    pub evaluation: ArcTailEvaluation,
    pub force_gradient: Option<ArcForceGradient>,
    pub residuals: ArcResiduals,
    /// Work until this state was found.
    pub counts: PathSearchCounts,
    /// The change of the Hessians beside a path that the noise of the forces may
    /// have moved.
    pub(crate) bend: Option<Bend>,
}

/// The last accepted loop of a search and the reason it is the last.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArcSearch {
    pub state: ArcState,
    pub status: PathSearchStatus,
}

impl ArcSearch {
    pub fn converged(&self) -> bool {
        self.status == PathSearchStatus::Converged
    }
}

fn require_legs(path: &[Array1<f64>]) -> Result<(), SaddleError> {
    let n = path.len();
    if n < 3 || n.is_multiple_of(2) {
        return Err(SaddleError::Shape(format!(
            "a loop of {n} nodes has no middle node to reflect about"
        )));
    }
    if path
        .iter()
        .any(|q| q.is_empty() || q.len() != path[0].len())
    {
        return Err(SaddleError::Shape(
            "the nodes of a loop have different dimensions".into(),
        ));
    }
    if path.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("loop to reflect"));
    }
    Ok(())
}

/// Replace the returning leg of a loop of odd length by the outgoing one and
/// return the largest displacement that took.
pub fn reflect_outgoing(path: &mut [Array1<f64>]) -> Result<f64, SaddleError> {
    require_legs(path)?;
    let mut moved = 0.0_f64;
    for j in 0..path.len() / 2 {
        let k = path.len() - 1 - j;
        moved = moved.max(norm(&(&path[k] - &path[j])));
        path[k] = path[j].clone();
    }
    Ok(moved)
}

/// Replace both legs of a loop of odd length by their average and return the
/// largest displacement that took.
pub fn average_reflection(path: &mut [Array1<f64>]) -> Result<f64, SaddleError> {
    require_legs(path)?;
    let mut moved = 0.0_f64;
    for j in 0..path.len() / 2 {
        let k = path.len() - 1 - j;
        let average = &path[j] * 0.5 + &path[k] * 0.5;
        moved = moved
            .max(norm(&(&average - &path[j])))
            .max(norm(&(&average - &path[k])));
        path[j] = average.clone();
        path[k] = average;
    }
    Ok(moved)
}

/// What the action of a model leaves out around one loop.
struct ModelError {
    action: ActionError,
    arc_duration: f64,
    duration_gradient: f64,
}

/// The steps of one search, on the surface or on a model of it.
pub(crate) struct Search<'a, S: ?Sized> {
    pub(crate) action: &'a ArcTailAction,
    constraints: &'a PathConstraints,
    surface: &'a S,
    pub(crate) options: ArcSearchOptions,
    /// Around the first path on the constraint planes.
    region: TrustRegion,
    first_duration: f64,
    /// Largest change of the arc duration from the first one.
    pub(crate) duration_radius: f64,
    /// Of the surface of this search, when it is a model.
    error: Option<ModelError>,
    /// Whether the residuals have to fall in every step. Else a step toward a
    /// saddle may raise them when it changes the action as foretold.
    pub(crate) strict: bool,
    /// Fractions of one step that are tried.
    pub(crate) trials: usize,
    pub(crate) counts: PathSearchCounts,
    /// The search Hessians of the last step and their changes along the residual
    /// gradients, which only the force-gradient correction needs.
    hessians: Vec<Array2<f64>>,
    third: Option<Vec<Array2<f64>>>,
    /// Those before the last look, for a loop that is refused.
    before: (Vec<Array2<f64>>, Option<Vec<Array2<f64>>>),
}

/// Find a stationary loop near `initial`, which has one node more than
/// `action` has arc links, and whose arc takes `arc_duration`.
///
/// A search that has converged goes on until only the noise of the forces is
/// left, as [`optimize_ring`](crate::optimize_ring) does. It then takes the
/// search Hessians once more, beside the path where that noise moves it most,
/// and [`ArcState::rate`] takes their change for its error. With exact forces and
/// a tolerance such as the default it seldom needs any of this.
///
/// `observe` sees the first state and every accepted one, for a checkpoint
/// or a log. A search that ends early returns its last state with the
/// reason; an error is one of the surface or of the input.
pub fn optimize_arc<S: PathSurface + ?Sized>(
    action: &ArcTailAction,
    initial: &[Array1<f64>],
    arc_duration: f64,
    constraints: &PathConstraints,
    surface: &S,
    options: &ArcSearchOptions,
    mut observe: impl FnMut(&ArcState),
) -> Result<ArcSearch, SaddleError> {
    let start = (initial, arc_duration);
    let (mut search, first) = Search::begin(action, constraints, surface, *options, start)?;
    let (mut state, status) = search.run(first, options.maximum_iterations, &mut observe)?;
    if status == PathSearchStatus::Converged {
        let known = !search.hessians.is_empty();
        state = search.settle_and_look(state, known, options.maximum_iterations, &mut observe)?;
    }
    state.counts = search.counts;
    Ok(ArcSearch { state, status })
}

impl<'a, S: PathSurface + ?Sized> Search<'a, S> {
    /// A search from the nodes and the arc duration `initial`, and its first
    /// state.
    pub(crate) fn begin(
        action: &'a ArcTailAction,
        constraints: &'a PathConstraints,
        surface: &'a S,
        options: ArcSearchOptions,
        (initial, arc_duration): (&[Array1<f64>], f64),
    ) -> Result<(Self, ArcState), SaddleError> {
        options.require()?;
        let (nodes, d) = (action.arc_weights().len() + 1, action.dimension());
        if initial.len() != nodes
            || initial.iter().any(|q| q.len() != d)
            || constraints.normals().nrows() != nodes * d
        {
            return Err(SaddleError::Shape(format!(
                "an arc search needs {nodes} nodes of {d} coordinates and constraints on all of \
                 them"
            )));
        }
        if initial.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("initial arc"));
        }
        action.require_arc(arc_duration)?;
        let mut search = Self {
            action,
            constraints,
            surface,
            options,
            region: TrustRegion {
                centre: initial.to_vec(),
                radius: options.maximum_displacement,
            },
            first_duration: arc_duration,
            duration_radius: f64::INFINITY,
            error: None,
            strict: !options.index_one,
            trials: options.maximum_backtracks,
            counts: PathSearchCounts::default(),
            hessians: Vec::new(),
            third: None,
            before: Default::default(),
        };
        if options.reflection_even {
            search.require_reflection()?;
        }
        let mut path = initial.to_vec();
        search.enforce(&mut path)?;
        search.region.centre.clone_from(&path);
        let state = search.measure(path, arc_duration)?;
        Ok((search, state))
    }

    /// The same search from `measured` on a model of the surface, and its first
    /// state: action and derivatives are those of `measured`.
    pub(crate) fn on_model<'b, M: PathSurface + ?Sized>(
        &self,
        model: &'b M,
        measured: &ArcState,
        options: ArcSearchOptions,
    ) -> Result<(Search<'b, M>, ArcState), SaddleError>
    where
        'a: 'b,
    {
        let start = (measured.path.as_slice(), measured.arc_duration);
        let (mut search, mut state) =
            Search::begin(self.action, self.constraints, model, options, start)?;
        let (exact, own) = (&measured.evaluation, &mut state.evaluation);
        search.error = Some(ModelError {
            action: ActionError::between(
                &state.path,
                (exact.action, &exact.gradient),
                (own.action, &own.gradient),
            ),
            arc_duration: state.arc_duration,
            duration_gradient: exact.duration_gradient - own.duration_gradient,
        });
        search.correct(&state.path, state.arc_duration, own);
        state.residuals = search.residuals(&state.path, state.arc_duration, &state.evaluation);
        Ok((search, state))
    }

    /// Add what the action of a model leaves out.
    fn correct(&self, path: &[Array1<f64>], arc_duration: f64, evaluation: &mut ArcTailEvaluation) {
        let Some(error) = &self.error else {
            return;
        };
        let values = (&mut evaluation.action, evaluation.gradient.as_mut_slice());
        error.action.correct(path, 1.0, values);
        evaluation.action += error.duration_gradient * (arc_duration - error.arc_duration);
        evaluation.duration_gradient += error.duration_gradient;
    }

    fn residuals(
        &self,
        path: &[Array1<f64>],
        arc_duration: f64,
        evaluation: &ArcTailEvaluation,
    ) -> ArcResiduals {
        let weights = self.action.nodal_weights(arc_duration);
        let largest = |gradient: &[Array1<f64>]| {
            gradient
                .iter()
                .zip(&weights)
                .map(|(g, weight)| norm(g) / weight)
                .fold(0.0, f64::max)
        };
        ArcResiduals {
            force: largest(&evaluation.gradient),
            constrained_force: largest(&self.constraints.tangent(&evaluation.gradient)),
            energy: evaluation.duration_gradient.abs(),
            constraint: norm(&self.constraints.defect(path)),
        }
    }

    /// Whether the first path, the shares and the constraints change into
    /// themselves when the loop is run backwards.
    fn require_reflection(&self) -> Result<(), SaddleError> {
        let path = &self.region.centre;
        require_legs(path)?;
        let roundoff = 128.0 * f64::EPSILON;
        let last = path.len() - 1;
        let shares = self.action.arc_weights();
        let normals = self.constraints.normals();
        let d = self.action.dimension();
        let differs = |a: f64, b: f64, sizes: [f64; 2]| {
            (a - b).abs() > roundoff * sizes[0].max(sizes[1]).max(1.0)
        };
        let even = (0..=last).all(|j| {
            let sizes = [norm(&path[j]), norm(&path[last - j])];
            (0..d).all(|c| !differs(path[j][c], path[last - j][c], sizes))
        });
        let steady = (0..last).all(|j| !differs(shares[j], shares[last - 1 - j], [1.0; 2]));
        let odd = (0..=last).all(|j| {
            (0..d).all(|c| {
                normals
                    .row(j * d + c)
                    .iter()
                    .zip(normals.row((last - j) * d + c))
                    .all(|(a, b)| !differs(*a, -b, [1.0; 2]))
            })
        });
        let centred = norm(self.constraints.target()) <= self.options.constraint_tolerance;
        if even && steady && odd && centred {
            Ok(())
        } else {
            Err(SaddleError::Invalid(
                "a reflected search needs an even first path and shares, and odd constraints at zero"
                    .into(),
            ))
        }
    }

    fn enforce(&self, path: &mut [Array1<f64>]) -> Result<(), SaddleError> {
        self.constraints.enforce(path);
        if self.options.reflection_even {
            average_reflection(path)?;
        }
        Ok(())
    }

    /// Bring a proposed path back to the planes and into the trust radius.
    fn admit(&self, mut path: Vec<Array1<f64>>) -> Result<Vec<Array1<f64>>, SaddleError> {
        self.enforce(&mut path)?;
        Ok(self.region.admit(path))
    }

    pub(crate) fn measure(
        &mut self,
        path: Vec<Array1<f64>>,
        arc_duration: f64,
    ) -> Result<ArcState, SaddleError> {
        let options = &self.options;
        let native = evaluate_points(self.surface, &path)?;
        self.counts.evaluations += path.len();
        self.counts.batches += 1;
        let mut force_gradient = None;
        let mut evaluation = if options.force_gradient {
            let differences = HessianDifferences {
                step: options.hessian_step,
                refinements: options.hessian_refinements,
                force_tolerance: 0.1 * options.force_tolerance,
            };
            let correction = ArcForceGradient::measure(
                self.action,
                &path,
                &native,
                arc_duration,
                self.surface,
                &differences,
            )?;
            self.counts.evaluations += correction.evaluations;
            self.counts.batches += correction.batches;
            self.counts.hessian_actions += correction.hessian_actions;
            let evaluation = self.action.evaluate_force_gradient(
                &path,
                &native,
                arc_duration,
                &correction,
                None,
                None,
            )?;
            force_gradient = Some(correction);
            evaluation
        } else {
            self.action
                .evaluate_with(options.quadrature, &path, &native, arc_duration, None)?
        };
        self.correct(&path, arc_duration, &mut evaluation);
        Ok(ArcState {
            residuals: self.residuals(&path, arc_duration, &evaluation),
            path,
            native,
            arc_duration,
            evaluation,
            force_gradient,
            counts: self.counts,
            bend: None,
        })
    }

    fn search_hessians(&mut self, points: &[Array1<f64>]) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.counts.search_hessians += points.len();
        hessians_at(self.surface, points)
    }

    /// Take the search Hessians along the path of `state`.
    fn look(&mut self, state: &ArcState) -> Result<(), SaddleError> {
        self.hessians = self.search_hessians(&state.path)?;
        self.third = match &state.force_gradient {
            Some(correction) => Some(self.third_derivatives(&state.path, correction)?),
            None => None,
        };
        Ok(())
    }

    /// Go on from the converged `state` until only the noise of the forces is
    /// left, and look at the Hessians beside the path that has it.
    pub(crate) fn settle_and_look(
        &mut self,
        state: ArcState,
        known: bool,
        limit: usize,
        mut observe: impl FnMut(&ArcState),
    ) -> Result<ArcState, SaddleError> {
        let (mut state, looked) = self.settle(state, known, limit, &mut observe)?;
        if looked {
            state.bend = self.look_beside(&state)?;
        }
        Ok(state)
    }

    /// How the Hessians change where the noise of the forces moves the loop most.
    fn look_beside(&mut self, state: &ArcState) -> Result<Option<Bend>, SaddleError> {
        let links = self.quadratic(state)?.fluctuation_segments;
        let hessians = &self.hessians;
        let way = state.way_of_noise(self.action, &links, hessians, self.third.as_deref())?;
        let longest = largest_norm(&way);
        if longest <= SETTLED * extent(&state.path) {
            return Ok(None);
        }
        let share = (self.options.maximum_step / longest).min(1.0);
        let way: Vec<_> = way.iter().map(|way| way * share).collect();
        let path: Vec<_> = state
            .path
            .iter()
            .zip(&way)
            .map(|(q, way)| q + way)
            .collect();
        let beside = self.search_hessians(&path)?;
        let turns = beside.iter().zip(&self.hessians).map(|(a, b)| a - b);
        Ok(Some(Bend {
            turns: turns.collect(),
            way,
        }))
    }

    /// The loop of `state` with the links of the search Hessians at hand.
    fn quadratic(&self, state: &ArcState) -> Result<ArcTailEvaluation, SaddleError> {
        let (path, native, arc_duration) = (&state.path, &state.native, state.arc_duration);
        let mut evaluation = match &state.force_gradient {
            None => self.action.evaluate_with(
                self.options.quadrature,
                path,
                native,
                arc_duration,
                Some(&self.hessians),
            )?,
            Some(correction) => self.action.evaluate_force_gradient(
                path,
                native,
                arc_duration,
                correction,
                Some(&self.hessians),
                self.third.as_deref(),
            )?,
        };
        self.correct(path, arc_duration, &mut evaluation);
        Ok(evaluation)
    }

    /// The change of the search Hessian along the gradient of the residual at
    /// every node, from central differences.
    fn third_derivatives(
        &mut self,
        path: &[Array1<f64>],
        correction: &ArcForceGradient,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let step = self.options.hessian_step;
        let norms: Vec<f64> = correction.residual_gradients.iter().map(norm).collect();
        let active: Vec<usize> = (0..norms.len()).filter(|&j| norms[j] > 0.0).collect();
        check_difference(active.iter().flat_map(|&j| &path[j]), step, 1)?;
        let probes: Vec<_> = active
            .iter()
            .flat_map(|&j| {
                let shift = &correction.residual_gradients[j] * (step / norms[j]);
                [&path[j] + &shift, &path[j] - &shift]
            })
            .collect();
        let d = self.action.dimension();
        let mut third = vec![Array2::zeros((d, d)); norms.len()];
        if !probes.is_empty() {
            let measured = self.search_hessians(&probes)?;
            for (&j, [ahead, behind]) in active.iter().zip(measured.as_chunks().0) {
                let slope = (ahead - behind) * (norms[j] / (2.0 * step));
                third[j] = symmetrized(slope.view());
            }
        }
        Ok(third)
    }

    /// The residuals of `state` in units of their tolerances. Forces are
    /// compared as action gradients of a loop of `reference_duration`, so a
    /// longer arc does not look better for its weights alone.
    pub(crate) fn merit(&self, state: &ArcState, reference_duration: f64) -> f64 {
        let (options, residuals) = (&self.options, &state.residuals);
        let force = if options.full_stationarity {
            residuals.force
        } else {
            residuals.constrained_force
        };
        let force = force * state.arc_duration / (reference_duration * options.force_tolerance);
        let energy = match options.duration {
            ArcDuration::Free => residuals.energy / options.energy_tolerance,
            ArcDuration::Fixed => 0.0,
        };
        rgsafemath_core::hypot_certified(
            rgsafemath_core::hypot_certified(force, energy),
            residuals.constraint / options.constraint_tolerance,
        )
    }

    /// Whether the action changed as the quadratic model of `state` said. A
    /// step toward a saddle may raise the residuals first.
    fn follows_model(
        state: &ArcState,
        quadratic: &ArcTailEvaluation,
        next: &ArcState,
    ) -> Result<bool, SaddleError> {
        let displacement: Vec<_> = next
            .path
            .iter()
            .zip(&state.path)
            .map(|(next, now)| next - now)
            .collect();
        let before = state.evaluation.action;
        Ok(agrees(
            next.evaluation.action - before,
            quadratic.quadratic_change(&displacement)?,
            before,
        ))
    }

    /// The step from `state` with the links of `quadratic`, or none where the loop
    /// has too many negative directions for one.
    fn newton(
        &self,
        state: &ArcState,
        quadratic: &ArcTailEvaluation,
    ) -> Result<Option<ArcNewtonStep>, SaddleError> {
        let options = self.options;
        let links = &quadratic.fluctuation_segments;
        let normals = self.constraints.normals().view();
        let correction = self.constraints.defect(&state.path);
        let solve = |chain: &CyclicChain<'_>| {
            constrained_step(
                chain,
                &quadratic.gradient,
                options.duration.row(quadratic),
                normals,
                correction.view(),
            )
        };
        CyclicChain::new(links, None, Some(normals)).and_then(|chain| {
            let negative = chain.determinant().inertia.negative;
            match options.duration {
                ArcDuration::Fixed if options.index_one && negative != 1 => {
                    let kernel = index_one_kernel(links, normals)?;
                    solve(&CyclicChain::new(&kernel.segments, None, Some(normals))?).map(Some)
                }
                ArcDuration::Fixed if negative > 1 && !options.index_one => Ok(None),
                _ => solve(&chain).map(Some),
            }
        })
    }

    /// Longest change of the arc duration in one step.
    fn duration_step(&self, arc_duration: f64) -> f64 {
        let shorter = arc_duration.min(self.action.period() - arc_duration);
        self.options.maximum_duration_fraction * shorter
    }

    /// The change of the arc duration that counts as a unit displacement of a
    /// node: a step may be as long as `maximum_step` and `duration_step`.
    pub(crate) fn duration_per_length(&self, arc_duration: f64) -> f64 {
        self.duration_step(arc_duration) / self.options.maximum_step
    }

    fn admit_duration(&self, arc_duration: f64) -> f64 {
        let (first, radius) = (self.first_duration, self.duration_radius);
        arc_duration.clamp(first - radius, first + radius)
    }

    fn bounds_duration(&self, arc_duration: f64) -> bool {
        let roundoff = 64.0 * f64::EPSILON;
        (arc_duration - self.first_duration).abs() >= self.duration_radius * (1.0 - roundoff)
    }
}

impl<S: PathSurface + ?Sized> Settles for Search<'_, S> {
    type Step = ArcNewtonStep;

    fn path(state: &ArcState) -> &[Array1<f64>] {
        &state.path
    }

    fn displacement(step: &ArcNewtonStep) -> &[Array1<f64>] {
        &step.displacement
    }

    fn residual(&self, state: &ArcState, reference: &ArcState) -> f64 {
        self.merit(state, reference.arc_duration)
    }

    fn look_along(&mut self, state: &mut ArcState) -> Result<(), SaddleError> {
        self.before = (std::mem::take(&mut self.hessians), self.third.take());
        self.look(state)?;
        state.counts = self.counts;
        Ok(())
    }

    fn look_back(&mut self) {
        (self.hessians, self.third) = std::mem::take(&mut self.before);
    }

    fn step_from(&self, state: &ArcState) -> Result<Option<ArcNewtonStep>, SaddleError> {
        let quadratic = self.quadratic(state)?;
        Ok(self.newton(state, &quadratic).ok().flatten())
    }

    fn admitted(&self, state: &ArcState, step: &ArcNewtonStep) -> f64 {
        let longest = largest_norm(&step.displacement);
        let mut scale = if longest > self.options.maximum_step {
            self.options.maximum_step / longest
        } else {
            1.0
        };
        if step.duration != 0.0 {
            scale = scale.min(self.duration_step(state.arc_duration) / step.duration.abs());
        }
        scale
    }

    fn trial(
        &mut self,
        state: &ArcState,
        step: &ArcNewtonStep,
        scale: f64,
    ) -> Result<ArcState, SaddleError> {
        let path = state
            .path
            .iter()
            .zip(&step.displacement)
            .map(|(point, displacement)| point + &(displacement * scale))
            .collect();
        let path = self.admit(path)?;
        let arc_duration = self.admit_duration(state.arc_duration + scale * step.duration);
        self.measure(path, arc_duration)
    }

    fn accept(&mut self, mut state: ArcState) -> ArcState {
        self.counts.steps += 1;
        state.counts = self.counts;
        state
    }
}

impl<S: PathSurface + ?Sized> Stepper for Search<'_, S> {
    type State = ArcState;

    fn outcome(&self, state: &ArcState) -> Option<PathSearchStatus> {
        self.options
            .accepts(&state.residuals)
            .then_some(PathSearchStatus::Converged)
    }

    fn advance(
        &mut self,
        state: &ArcState,
    ) -> Result<Result<ArcState, PathSearchStatus>, SaddleError> {
        let options = self.options;
        if self.region.bounds(&state.path) || self.bounds_duration(state.arc_duration) {
            return Ok(Err(PathSearchStatus::TrustBoundary));
        }
        self.look(state)?;
        let quadratic = self.quadratic(state)?;
        let step = self.newton(state, &quadratic);
        let step = match step {
            Ok(Some(step)) => step,
            Ok(None) => {
                // Too many negative directions: every point of the loop is
                // pulled toward the well, where the operator is positive.
                let origin = self.constraints.origin(state.path.len());
                let radius = separation(&state.path, &origin);
                let fraction = (1.0 - options.maximum_step / radius).max(0.5);
                let path = self.admit(contracted(&origin, &state.path, fraction))?;
                let next = self.measure(path, state.arc_duration)?;
                return Ok(Ok(self.accept(next)));
            }
            Err(error) => return Ok(Err(PathSearchStatus::Unresolved(error.to_string()))),
        };
        let mut scale = self.admitted(state, &step);
        let current = self.merit(state, state.arc_duration);
        for _ in 0..self.trials {
            let next = self.trial(state, &step, scale)?;
            if self.merit(&next, state.arc_duration) < current
                || (!self.strict && Self::follows_model(state, &quadratic, &next)?)
            {
                return Ok(Ok(self.accept(next)));
            }
            scale *= 0.5;
        }
        Ok(Err(PathSearchStatus::NoDescent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointSurface;
    use crate::path_search::{blocks, flat, stacked};
    use ndarray::{ArrayView1, ArrayView2, Axis, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `q^2 (1 - q) / 2`, alone or with a stiff harmonic mode. The search
    /// Hessians are scaled, as a poor model would have them.
    struct Cubic {
        stiff: Option<f64>,
        products: bool,
        model: f64,
        evaluations: AtomicUsize,
    }

    impl Cubic {
        fn new(stiff: Option<f64>) -> Self {
            Self {
                stiff,
                products: true,
                model: 1.0,
                evaluations: AtomicUsize::new(0),
            }
        }

        fn hessian(&self, q: ArrayView1<f64>) -> Array2<f64> {
            let curvature = 1.0 - 3.0 * q[0];
            match self.stiff {
                None => array![[curvature]],
                Some(stiff) => array![[curvature, 0.0], [0.0, stiff]],
            }
        }

        fn well(&self) -> Array2<f64> {
            self.hessian(Array1::zeros(1 + usize::from(self.stiff.is_some())).view())
        }
    }

    impl PointSurface for Cubic {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            let x = q[0];
            let (energy, slope) = (0.5 * x * x * (1.0 - x), x - 1.5 * x * x);
            Ok(match self.stiff {
                None => (energy, array![slope]),
                Some(stiff) => (
                    energy + 0.5 * stiff * q[1] * q[1],
                    array![slope, stiff * q[1]],
                ),
            })
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(self.products.then(|| self.hessian(x).dot(&v)))
        }
    }

    impl PathSurface for Cubic {
        fn search_hessians(
            &self,
            points: ArrayView2<'_, f64>,
        ) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(points
                .rows()
                .into_iter()
                .map(|q| self.hessian(q) * self.model)
                .collect())
        }
    }

    const PERIOD: f64 = 150.0;
    const ARC: f64 = 24.0;
    const ACTION: f64 = 8.0 / 15.0;

    /// `sech^2(t / 2 w)` on `nodes` equal steps, with an even part of the
    /// second mode when there is one.
    fn seed(nodes: usize, d: usize, width: f64) -> Vec<Array1<f64>> {
        let mut path: Vec<_> = (0..nodes)
            .map(|j| {
                let t = ARC * (j as f64 / (nodes - 1) as f64 - 0.5);
                let q = (0.5 * t / width).cosh().powi(-2);
                array![q, -0.05 * q].slice_move(ndarray::s![..d])
            })
            .collect();
        reflect_outgoing(&mut path).unwrap();
        path
    }

    /// The phase of the loop: orthogonal to the velocity of the bounce.
    fn phase(nodes: usize, d: usize) -> PathConstraints {
        let mut normal = Array1::<f64>::zeros(nodes * d);
        for j in 0..nodes / 2 {
            let t = ARC * (j as f64 / (nodes - 1) as f64 - 0.5);
            let value = -(0.5 * t).cosh().powi(-2) * (0.5 * t).tanh();
            normal[j * d] = value;
            normal[(nodes - 1 - j) * d] = -value;
        }
        let normal = &normal / normal.dot(&normal).sqrt();
        PathConstraints::new(normal.insert_axis(Axis(1)), array![0.0]).unwrap()
    }

    fn action(surface: &Cubic, nodes: usize) -> ArcTailAction {
        let shares = vec![1.0 / (nodes - 1) as f64; nodes - 1];
        ArcTailAction::new(surface.well().view(), PERIOD, 0.05, shares).unwrap()
    }

    fn run(surface: &Cubic, nodes: usize, width: f64, options: &ArcSearchOptions) -> ArcSearch {
        let d = surface.well().nrows();
        optimize_arc(
            &action(surface, nodes),
            &seed(nodes, d, width),
            ARC,
            &phase(nodes, d),
            surface,
            options,
            |_| (),
        )
        .unwrap()
    }

    fn tight() -> ArcSearchOptions {
        ArcSearchOptions::fixed_duration()
            .with_quadrature(ArcQuadrature::Residual)
            .with_force_tolerance(1e-10)
    }

    /// The mesh error of the action for the step `h` is `-h^2 / 24` times the
    /// time integral of `|grad W|^2` along the bounce `q = sech^2(t / 2)`.
    /// The residual quadrature leaves `W = -q^3 / 2` to the trapezoid, which
    /// gives `-6 h^2 / 35`; the positive one leaves the whole potential, which
    /// gives `-h^2 / 63`. The correction is that term with the other sign.
    #[test]
    fn the_action_of_a_cubic_bounce_has_the_error_of_its_quadrature() {
        let surface = Cubic::new(None);
        let error = |nodes: usize, options: &ArcSearchOptions| {
            let found = run(&surface, nodes, 1.0, options);
            assert!(found.converged(), "{:?}", found.status);
            assert!(found.state.residuals.force <= 1e-10);
            let step = ARC / (nodes - 1) as f64;
            (found.state.evaluation.action - ACTION, step * step)
        };
        for (options, coefficient) in [
            (tight(), -6.0 / 35.0),
            (
                tight().with_quadrature(ArcQuadrature::Positive),
                -1.0 / 63.0,
            ),
        ] {
            for nodes in [129, 257] {
                let (error, square) = error(nodes, &options);
                let ratio = error / (coefficient * square);
                assert!((ratio - 1.0).abs() < square, "{ratio} at {nodes}");
            }
        }
        let corrected = tight().with_force_gradient(true);
        let ((coarse, _), (fine, square)) = (error(129, &corrected), error(257, &corrected));
        assert!(
            ((coarse / fine).log2() - 4.0).abs() < 0.1,
            "{coarse} {fine}"
        );
        assert!(fine.abs() < 6.0 / 35.0 * square * square, "{fine}");
    }

    /// The nodes of a corrected loop are displaced by `-h^2 grad W / 12`, here
    /// `h^2 q^2 / 8`; without that they follow the bounce to fourth order.
    #[test]
    fn the_converged_path_is_the_bounce() {
        let surface = Cubic::new(Some(4.0));
        let deviation = |nodes: usize| {
            let found = run(&surface, nodes, 1.5, &tight().with_force_gradient(true));
            assert!(found.converged());
            let square = (ARC / (nodes - 1) as f64).powi(2);
            let mut largest = 0.0_f64;
            for (point, exact) in found.state.path.iter().zip(seed(nodes, 1, 1.0)) {
                let shift = square * point[0] * point[0] / 8.0;
                largest = largest.max((point[0] - shift - exact[0]).abs());
                assert!(point[1].abs() < 1e-10);
            }
            (largest, square)
        };
        let ((coarse, _), (fine, square)) = (deviation(129), deviation(257));
        assert!(
            ((coarse / fine).log2() - 4.0).abs() < 0.1,
            "{coarse} {fine}"
        );
        assert!(fine < square * square, "{fine}");
    }

    #[test]
    fn a_broad_seed_reaches_the_bounce_by_contraction_and_by_shifts() {
        let surface = Cubic::new(None);
        let near = run(&surface, 65, 1.0, &tight());
        // The operator of the wide seed has more than one negative direction.
        let action = action(&surface, 65);
        let path = seed(65, 1, 3.0);
        let native = evaluate_points(&surface, &path).unwrap();
        let hessians = surface.search_hessians(stacked(&path).view()).unwrap();
        let state = action.evaluate(&path, &native, ARC, Some(&hessians));
        let state = state.unwrap();
        let planes = phase(65, 1);
        let normals = planes.normals().view();
        let chain = CyclicChain::new(&state.fluctuation_segments, None, Some(normals));
        assert!(chain.unwrap().determinant().inertia.negative > 1);
        for options in [tight(), tight().with_index_one(true)] {
            let found = run(&surface, 65, 3.0, &options);
            assert!(found.converged(), "{:?}", found.status);
            let difference = found.state.evaluation.action - near.state.evaluation.action;
            assert!(difference.abs() < 1e-12);
        }
    }

    #[test]
    fn a_wrong_model_costs_steps_and_not_the_result() {
        let exact = Cubic::new(None);
        let poor = Cubic {
            model: 1.15,
            ..Cubic::new(None)
        };
        let options = tight().with_force_tolerance(1e-8);
        let (good, slow) = (
            run(&exact, 65, 1.0, &options),
            run(&poor, 65, 1.0, &options),
        );
        assert!(good.converged() && slow.converged(), "{:?}", slow.status);
        assert!(slow.state.counts.steps > good.state.counts.steps);
        let difference = slow.state.evaluation.action - good.state.evaluation.action;
        assert!(difference.abs() < 1e-12);
    }

    /// Both ends of the arc held at `q = radius`, the duration free.
    fn cut(surface: &Cubic, nodes: usize, radius: f64, options: &ArcSearchOptions) -> ArcSearch {
        let mut normals = Array2::zeros((nodes, 2));
        normals[(0, 0)] = 1.0;
        normals[(nodes - 1, 1)] = 1.0;
        let cuts = PathConstraints::new(normals, array![radius, radius]).unwrap();
        optimize_arc(
            &action(surface, nodes),
            &seed(nodes, 1, 1.0),
            9.0,
            &cuts,
            surface,
            options,
            |_| (),
        )
        .unwrap()
    }

    #[test]
    fn a_free_duration_matches_the_energies_of_arc_and_tail() {
        let options = ArcSearchOptions::free_duration()
            .with_full_stationarity(false)
            .with_force_tolerance(1e-9)
            .with_energy_tolerance(1e-11);
        let radius: f64 = 0.01;
        let surface = Cubic::new(None);
        // The bounce passes q at the times -t and t with sech^2(t / 2) = q.
        // The tail has none of the cubic term, which is q^3 / 3 of the action
        // beyond the cut.
        let exact = 4.0 * radius.recip().sqrt().acosh();
        let missing = radius.powi(3) / 3.0;
        let run = |nodes: usize| {
            let found = cut(&surface, nodes, radius, &options);
            assert!(found.converged(), "{:?}", found.status);
            assert!(found.state.residuals.energy <= 1e-11);
            // The cut costs a force at the ends.
            assert!(found.state.residuals.force > found.state.residuals.constrained_force);
            let step = exact / (nodes - 1) as f64;
            let error = found.state.evaluation.action - ACTION - missing;
            assert!(error.abs() < step.powi(4), "{error}");
            found
        };
        let (coarse, found) = (run(129), run(257));
        let errors = [&coarse, &found].map(|found| found.state.arc_duration - exact);
        let order = (errors[0] / errors[1]).log2();
        assert!((order - 4.0).abs() < 0.1, "{errors:?}");
        // Without products of the surface, its gradient differences serve.
        let differences = Cubic {
            products: false,
            ..Cubic::new(None)
        };
        let other = cut(&differences, 257, radius, &options);
        assert!(other.converged());
        assert!((other.state.evaluation.action - found.state.evaluation.action).abs() < 1e-12);
        let counts = other.state.counts;
        assert_eq!(
            counts.evaluations,
            differences.evaluations.load(Ordering::Relaxed)
        );
        assert!(counts.evaluations > found.state.counts.evaluations);
    }

    #[test]
    fn a_reflected_search_keeps_both_legs_equal() {
        let surface = Cubic::new(Some(4.0));
        let options = tight().with_reflection_even(true);
        for options in [options, options.with_force_gradient(true)] {
            let found = run(&surface, 65, 1.0, &options);
            assert!(found.converged());
            let mut path = found.state.path.clone();
            assert_eq!(average_reflection(&mut path).unwrap(), 0.0);
            let free = run(&surface, 65, 1.0, &options.with_reflection_even(false));
            let difference = found.state.evaluation.action - free.state.evaluation.action;
            assert!(difference.abs() < 1e-13);
        }
        let nodes = 65;
        let attempt = |path: &[Array1<f64>], constraints: &PathConstraints| {
            optimize_arc(
                &action(&surface, nodes),
                path,
                ARC,
                constraints,
                &surface,
                &options,
                |_| (),
            )
        };
        let mut skewed = seed(nodes, 2, 1.0);
        skewed[3][0] += 1e-6;
        assert!(attempt(&skewed, &phase(nodes, 2)).is_err());
        let even = flat(&seed(nodes, 2, 1.0));
        let even = (&even / even.dot(&even).sqrt()).insert_axis(Axis(1));
        let even = PathConstraints::new(even, array![0.0]).unwrap();
        assert!(attempt(&seed(nodes, 2, 1.0), &even).is_err());
        let off = PathConstraints::new(phase(nodes, 2).normals().clone(), array![0.1]).unwrap();
        assert!(attempt(&seed(nodes, 2, 1.0), &off).is_err());
    }

    #[test]
    fn legs_are_copied_or_averaged() {
        let path = vec![array![1.0, 0.0], array![2.0, 5.0], array![3.0, 0.0]];
        let mut copied = path.clone();
        assert_eq!(reflect_outgoing(&mut copied).unwrap(), 2.0);
        assert_eq!(copied, [&path[0], &path[1], &path[0]].map(Clone::clone));
        let mut averaged = path.clone();
        assert_eq!(average_reflection(&mut averaged).unwrap(), 1.0);
        let mean = array![2.0, 0.0];
        assert_eq!(averaged, [&mean, &path[1], &mean].map(Clone::clone));
        assert!(reflect_outgoing(&mut path[..2].to_vec()).is_err());
        assert!(average_reflection(&mut [array![1.0], array![1.0], array![f64::NAN]]).is_err());
    }

    #[test]
    fn a_search_says_why_it_stopped() {
        let surface = Cubic::new(None);
        let limited = run(&surface, 65, 1.5, &tight().with_maximum_iterations(1));
        assert_eq!(limited.status, PathSearchStatus::IterationLimit);
        assert_eq!(limited.state.counts.steps, 1);
        let radius = 0.05;
        let held = run(
            &surface,
            65,
            1.5,
            &tight().with_maximum_displacement(radius),
        );
        assert_eq!(held.status, PathSearchStatus::TrustBoundary);
        let start = seed(65, 1, 1.5);
        let distance = separation(&held.state.path, &start);
        assert!((distance - radius).abs() < 1e-12, "{distance}");
        // A tolerance below the rounding of the forces cannot be met.
        let strict = run(&surface, 65, 1.0, &tight().with_force_tolerance(1e-18));
        assert_eq!(strict.status, PathSearchStatus::NoDescent);
        let done = run(&surface, 65, 1.0, &tight());
        let mut seen = Vec::new();
        let again = optimize_arc(
            &action(&surface, 65),
            &done.state.path,
            ARC,
            &phase(65, 1),
            &surface,
            &tight(),
            |state| seen.push(state.counts.steps),
        );
        assert!(again.unwrap().converged());
        assert_eq!(seen, [0]);
    }

    #[test]
    fn unusable_searches_are_refused() {
        let surface = Cubic::new(None);
        let attempt = |options: &ArcSearchOptions, nodes: usize, arc: f64| {
            optimize_arc(
                &action(&surface, 65),
                &seed(nodes, 1, 1.0),
                arc,
                &phase(nodes, 1),
                &surface,
                options,
                |_| (),
            )
            .is_err()
        };
        let free = ArcSearchOptions::free_duration();
        assert_eq!(free, ArcSearchOptions::default());
        for options in [
            tight().with_force_tolerance(0.0),
            tight().with_maximum_step(f64::NAN),
            tight().with_maximum_backtracks(0),
            tight().with_maximum_displacement(0.0),
            tight().with_maximum_duration_fraction(1.0),
            free.with_quadrature(ArcQuadrature::Positive),
            free.with_index_one(true),
        ] {
            assert!(attempt(&options, 65, ARC), "{options:?}");
        }
        assert!(attempt(&tight(), 63, ARC));
        assert!(attempt(&tight(), 65, PERIOD));
        assert!(!attempt(&tight(), 65, ARC));
        assert_eq!(blocks(&flat(&seed(5, 2, 1.0)), 5), seed(5, 2, 1.0));
    }
}
