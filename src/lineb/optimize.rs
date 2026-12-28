//! Fixed-energy LI-NEB.
//!
//! One rgmin step on the nudged action gradient. The host owns the loop;
//! [`LinebSession::run`] repeats `step`. FIRE, L-BFGS (accepted on the
//! step, because the nudged force is not the gradient of the action),
//! Barzilai–Borwein, quick-min and ODE12r are the force-driven methods.
//! [`LinebConfig::with_projected_verlet`] opts into a fixed-time-step
//! projected velocity Verlet that uses [`rgmin::quickmin_project`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::{Accept, Control, FireVariant, Method, Oracle, Solver, quickmin_project};

use super::action;
use super::align;
use super::force_scale;
use super::mass::Masses;
use super::path;
use crate::band::check_force_driven;
use crate::checked;
use crate::error::SaddleError;
use crate::minmode::PointSurface;

/// Largest [`LinebConfig::quadrature_pairs`]. The error of the period goes as
/// the fourth power of the panel width and reaches rounding long before that.
pub const MAX_QUADRATURE_PAIRS: usize = 1 << 12;

/// Each time this many steps bring no smaller nudged force, [`LinebSession::run`]
/// asks whether the noise of the energies keeps it above the tolerance.
const STEPS_WITHOUT_GAIN: usize = 100;

/// Force that the noise leaves on an end image, in tolerances, from which on
/// the search is stopped. Below it, chance brings both ends under the tolerance
/// within about a thousand steps.
const HOPELESS: f64 = 30.0;

/// Tested force, in forces that the noise leaves, above which something else
/// keeps the search from its tolerance.
const NOT_NOISE: f64 = 10.0;

/// Controls for a fixed-energy optimal tunneling path.
///
/// The spring `k` and the endpoint scale are the values of appendix A
/// of Zhang, Nimmrich, Johnson, Schenter, Khalil, and Govind, J. Chem.
/// Theory Comput. 21, 7517 (2025), doi:10.1021/acs.jctc.5c00673,
/// "Accelerating Instanton Theory with the Line Integral Nudged Elastic
/// Band Method and Gaussian Process Regression", which states them as
/// the products `k Δt² = 0.1` and `κ |∇V| Δt² = 0.2` at a unit time
/// step. The endpoint force is `κ (V − E) f̂` with
/// `κ = endpoint_scale / |f|`.
///
/// `opt_tol` and `perp_tol` are required. They are a force scale of the
/// surface being searched (its gradient, its curvature, or the noise in
/// an evaluation), and this method does not substitute one.
///
/// Non-exhaustive: start from [`LinebConfig::new`] and chain setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LinebConfig {
    /// Spring constant `k` in the parallel spacing force.
    pub spring: f64,
    /// `κ |f|` for the endpoint equipotential force.
    pub endpoint_scale: f64,
    /// Fixed coefficient κ of (V − E) along the unit surface force.
    /// When set, this replaces the gradient-normalized endpoint scale.
    pub endpoint_kappa: Option<f64>,
    /// Apply opt_tol only to the endpoints, and perp_tol to interior images.
    pub endpoint_convergence: bool,
    /// Stop when every nudged force's norm is at most this.
    pub opt_tol: f64,
    /// Stop when every interior perpendicular action gradient's norm is
    /// at most this.
    pub perp_tol: f64,
    /// Initial FIRE / quick-min time step (rgmin `Control::istep`).
    ///
    /// A FIRE step moves an image by about `time_step² |F|` from rest,
    /// with `F` the nudged force in mass-weighted units, and FIRE grows
    /// the step from here. The default 0.1 converges the Müller-Brown
    /// continuation (barrier of order 100 energy units, coordinates of
    /// order one, unit masses) with every other setting at its default;
    /// 0.2 and above bend the band until the action gradient itself
    /// points out of the feasible set. A surface with a stiffer action
    /// (larger force over a smaller `√(V − E)`) needs a smaller step.
    pub time_step: f64,
    /// Largest step. With atomic masses it is the largest displacement
    /// of one atom of one image; otherwise it is the Euclidean length of
    /// the whole band step. Mass-weighted units. Zero leaves the step
    /// uncapped.
    pub max_move: f64,
    /// Regularization width `w` of the momentum near the turning
    /// surface, as a fraction of the height of the highest starting
    /// image above `E`. Interior images stay at `V ≥ E + w`.
    pub turning_width: f64,
    /// `ℏ` in the temperature `ℏ / (k_B τ)`. It does not move the path.
    pub hbar: f64,
    /// Boltzmann constant in the same temperature.
    pub boltzmann: f64,
    /// Force-driven stepper. FIRE 2.0 by default.
    pub method: Method,
    /// Fixed initial inverse-Hessian scale `h0` for [`Method::Lbfgs`].
    /// `None` uses the Nocedal-Wright secant scaling.
    pub lbfgs_h0: Option<f64>,
    /// FIRE schedule variant (`Rgmin` default or `Guenole2020`).
    pub fire_variant: FireVariant,
    /// Optional FIRE time-step adaptation toggle for [`Method::QuickMin`].
    pub quickmin_adapt: Option<bool>,
    /// Use piecewise-linear chord coordinates between imaginary-time samples.
    /// This permits comparison with sampled linear clocks. The default Hermite
    /// clock uses the physical velocities and stops at each turning point.
    pub linear_replica_clock: bool,
    /// Propagate the signed inverted-potential force interpolated from the images.
    pub interpolated_force_clock: bool,
    /// Simpson pairs on each chord when the period is integrated, from 1 to
    /// [`MAX_QUADRATURE_PAIRS`].
    pub quadrature_pairs: usize,
    /// Fixed-time-step projected velocity Verlet instead of [`Self::method`].
    ///
    /// Off by default. When set, each step is velocity Verlet at
    /// [`Self::time_step`] with the velocity replaced by
    /// [`rgmin::quickmin_project`] after the kick. Feasible-set retries,
    /// force caching, and surface-error returns match the default path.
    pub projected_verlet: bool,
    /// Use unit mass-weighted surface-gradient directions as the endpoint
    /// tangents of the measured path spline.
    pub gradient_end_tangents: bool,
}

with_setters!(LinebConfig {
    with_spring => spring: val f64,
    with_endpoint_convergence => endpoint_convergence: val bool,
    with_endpoint_scale => endpoint_scale: val f64,
    with_opt_tol => opt_tol: val f64,
    with_perp_tol => perp_tol: val f64,
    with_time_step => time_step: val f64,
    with_max_move => max_move: val f64,
    with_turning_width => turning_width: val f64,
    with_hbar => hbar: val f64,
    with_boltzmann => boltzmann: val f64,
    with_method => method: val Method,
    with_fire_variant => fire_variant: val FireVariant,
    with_interpolated_force_clock => interpolated_force_clock: val bool,
    with_linear_replica_clock => linear_replica_clock: val bool,
    with_quadrature_pairs => quadrature_pairs: val usize,
    with_projected_verlet => projected_verlet: val bool,
    with_gradient_end_tangents => gradient_end_tangents: val bool,
});

impl LinebConfig {
    /// Use a constant endpoint coefficient as in Eqs. (19) and (21).
    pub fn with_endpoint_kappa(mut self, kappa: f64) -> Self {
        self.endpoint_kappa = Some(kappa);
        self
    }

    /// Set a fixed initial inverse-Hessian scale `h0` for [`Method::Lbfgs`].
    pub fn with_lbfgs_h0(mut self, h0: f64) -> Self {
        self.lbfgs_h0 = Some(h0);
        self
    }

    /// Enable or disable adaptive time-step control for [`Method::QuickMin`].
    pub fn with_quickmin_adapt(mut self, adapt: bool) -> Self {
        self.quickmin_adapt = Some(adapt);
        self
    }

    /// The force that `opt_tol` stops: the one of the ends with
    /// `endpoint_convergence`, and that of the whole band without.
    fn tested(&self, whole: f64, ends: f64) -> f64 {
        if self.endpoint_convergence {
            ends
        } else {
            whole
        }
    }

    fn endpoint_restraint(&self) -> action::EndpointRestraint {
        match self.endpoint_kappa {
            Some(kappa) => action::EndpointRestraint::Fixed(kappa),
            None => action::EndpointRestraint::Normalized(self.endpoint_scale),
        }
    }

    /// Gradient-normalized endpoint force, time step 0.1, unit `ℏ` and
    /// `k_B`, FIRE 2.0.
    ///
    /// `opt_tol` stops the nudged force and `perp_tol` stops the
    /// perpendicular action gradient. Both are absolute force norms in
    /// the mass-weighted coordinates.
    pub fn new(opt_tol: f64, perp_tol: f64) -> Self {
        Self {
            spring: 0.1,
            endpoint_scale: 0.2,
            endpoint_kappa: None,
            endpoint_convergence: false,
            opt_tol,
            perp_tol,
            time_step: 0.1,
            max_move: 0.2,
            turning_width: 1e-3,
            hbar: 1.0,
            boltzmann: 1.0,
            method: Method::fire(rgmin::FireKind::V2),
            lbfgs_h0: None,
            fire_variant: FireVariant::Rgmin,
            quickmin_adapt: None,
            quadrature_pairs: 4,
            linear_replica_clock: false,
            interpolated_force_clock: false,
            projected_verlet: false,
            gradient_end_tangents: false,
        }
    }
}

impl LinebConfig {
    fn check(&self) -> Result<(), SaddleError> {
        if !(self.spring.is_finite() && self.spring > 0.0) {
            return Err(SaddleError::Invalid(
                "the tunneling spring must be finite and positive".into(),
            ));
        }
        if !self.endpoint_restraint().is_valid() {
            return Err(SaddleError::Invalid(
                "the endpoint scale must be finite and positive".into(),
            ));
        }
        if !(self.opt_tol.is_finite()
            && self.opt_tol >= 0.0
            && self.perp_tol.is_finite()
            && self.perp_tol >= 0.0)
        {
            return Err(SaddleError::Invalid(
                "tunneling force tolerances must be finite and non-negative".into(),
            ));
        }
        if !(self.time_step.is_finite() && self.time_step > 0.0) {
            return Err(SaddleError::Invalid(
                "the tunneling time step must be finite and positive".into(),
            ));
        }
        if !(self.max_move.is_finite() && self.max_move >= 0.0) {
            return Err(SaddleError::Invalid(
                "the tunneling step cap must be finite and non-negative".into(),
            ));
        }
        if !(self.turning_width > 0.0 && self.turning_width < 1.0) {
            return Err(SaddleError::Invalid(
                "the turning width must be a fraction strictly between 0 and 1".into(),
            ));
        }
        if !(self.hbar.is_finite()
            && self.hbar > 0.0
            && self.boltzmann.is_finite()
            && self.boltzmann > 0.0)
        {
            return Err(SaddleError::Invalid(
                "hbar and the Boltzmann constant must be finite and positive".into(),
            ));
        }
        if !(1..=MAX_QUADRATURE_PAIRS).contains(&self.quadrature_pairs) {
            return Err(SaddleError::Invalid(format!(
                "the period quadrature needs from 1 to {MAX_QUADRATURE_PAIRS} Simpson pairs per chord, received {}",
                self.quadrature_pairs
            )));
        }
        check_force_driven(&self.method)?;
        if matches!(self.method, Method::Lbfgs { memory: 0, .. }) {
            return Err(SaddleError::Invalid(
                "L-BFGS memory must be at least one".into(),
            ));
        }
        if let Some(h0) = self.lbfgs_h0 {
            if !(h0.is_finite() && h0 > 0.0) {
                return Err(SaddleError::Invalid(
                    "L-BFGS initial inverse-Hessian scale h0 must be finite and positive".into(),
                ));
            }
            if !matches!(self.method, Method::Lbfgs { .. }) || self.projected_verlet {
                return Err(SaddleError::Invalid(
                    "lbfgs_h0 requires Method::Lbfgs without projected_verlet".into(),
                ));
            }
        }
        if self.fire_variant != FireVariant::Rgmin
            && (!matches!(self.method, Method::Fire { .. }) || self.projected_verlet)
        {
            return Err(SaddleError::Invalid(
                "fire_variant requires Method::Fire without projected_verlet".into(),
            ));
        }
        if self.quickmin_adapt.is_some()
            && (!matches!(self.method, Method::QuickMin) || self.projected_verlet)
        {
            return Err(SaddleError::Invalid(
                "quickmin_adapt requires Method::QuickMin without projected_verlet".into(),
            ));
        }
        Ok(())
    }
}

/// Whether a fixed-energy path has met its force tolerances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinebStatus {
    /// The perpendicular action gradient and the nudged force are within
    /// their tolerances.
    Converged,
    /// Another step is available.
    Running,
}

/// One step of a fixed-energy search.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LinebReport {
    /// The status.
    pub status: LinebStatus,
    /// Discrete abbreviated action `Σ (σ_j + σ_{j+1}) |Δq| / 2`.
    pub action: f64,
    /// Largest norm of an interior perpendicular action gradient.
    pub perp_max: f64,
    /// Largest norm of a nudged force, endpoints included.
    pub opt_max: f64,
    /// Largest nudged force norm at either endpoint.
    pub endpoint_max: f64,
    /// Steps completed, counting this one.
    pub iteration: usize,
    /// Surface evaluations inside optimizer steps so far.
    pub evaluations: usize,
}

/// Surface evaluations behind one [`LinebPath`], by phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LinebCalls {
    /// Evaluations preparing the seed at this energy.
    pub seed: usize,
    seed_in_optimizer: usize,
    /// Measurement evaluations preparing or refining the turning-point path.
    pub preparation: usize,
    /// Session evaluations including seed clipping by [`LinebSession::from_seed`].
    pub optimizer: usize,
    /// In [`LinebSession::path`]: the action and period quadrature, the
    /// imaginary-time table, and the force assembly when no step has
    /// left one at the current images.
    pub measure: usize,
    /// In [`LinebSession::path`]: the Runge–Kutta constrained dynamics.
    pub dynamics: usize,
}

impl LinebCalls {
    /// Optimizer evaluations after seed preparation.
    pub fn steps(&self) -> usize {
        self.optimizer - self.seed_in_optimizer
    }

    /// Action quadrature and imaginary-time table evaluations after path preparation.
    pub fn quadrature(&self) -> usize {
        self.measure - self.preparation
    }

    /// All path evaluations, including external continuation seeds.
    pub fn total_with_seed(&self) -> usize {
        self.seed + self.steps() + self.measure + self.dynamics
    }

    /// Session and measurement evaluations, excluding external continuation seeds.
    pub fn total(&self) -> usize {
        self.optimizer + self.measure + self.dynamics
    }
}

/// Measured agreement between the force-interpolated return turn and the
/// optimized turning image on the opposite end of the path.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct LinebTurning {
    /// Index of the image from which the trajectory starts at rest.
    pub launch_image: usize,
    /// Mass-weighted arc length of the prepared coordinate spline.
    pub path_arc_length: f64,
    /// Physical return arc coordinate measured from the first image.
    pub return_arc: f64,
    /// Maximum absolute Cartesian coordinate difference from the opposite image.
    pub max_cartesian_displacement: f64,
    /// Measured potential at the return turn minus the requested tunneling energy.
    pub energy_residual: f64,
    /// Measured potential at the return turn minus that at the opposite image.
    pub endpoint_energy_difference: f64,
}

/// A converged (or inspected) optimal tunneling path and both periods.
#[derive(Clone, Debug)]
pub struct LinebPath<D = f64> {
    /// Cartesian images of the aligned mass-weighted path.
    pub cartesian: Array2<f64>,
    /// Tunneling energy.
    pub energy: f64,
    /// Discrete action the optimizer minimized.
    pub discrete_action: f64,
    /// Spline action `∫ √(2(V−E)) ds`.
    pub action: f64,
    /// Turning-to-turning time of the selected replica clock.
    pub half_period: f64,
    /// Return-turn measurement when using the interpolated image force.
    pub turning: Option<LinebTurning>,
    /// Half-period constrained dynamics along the same spline.
    pub half_period_dynamics: D,
    /// `ℏ / (k_B τ)` from [`Self::half_period`].
    pub temperature: f64,
    /// `ℏ / (k_B τ)` from [`Self::half_period_dynamics`].
    pub temperature_dynamics: D,
    /// Standard deviation of the noise in the energies, where it decided how
    /// finely the half period could be measured near an end of the path. `None`
    /// where the energies were smooth enough for the usual tolerance.
    pub energy_noise: Option<f64>,
    /// Surface evaluations by phase.
    pub calls: LinebCalls,
    pub(crate) weighted: Array2<f64>,
    /// `(λ, t)` imaginary time along the spline, for the replicas.
    pub(crate) time_table: path::TimeTable,
    /// The barrier against a parabola, for the Goswami factor. `None` when
    /// the samples show no top.
    pub(crate) shape: Option<path::Shape>,
    pub(crate) masses: Masses,
    #[cfg(test)]
    pub(crate) quadrature_pairs: usize,
    pub(crate) hbar: f64,
    pub(crate) boltzmann: f64,
}

impl<D> LinebPath<D> {
    /// Place a full ring of replicas at equal intervals of imaginary time.
    /// Each row contains one Cartesian geometry, with the first turning
    /// point at row zero. The return leg retraces the outbound spline.
    pub fn cartesian_replicas(&self, beads: usize) -> Result<Array2<f64>, SaddleError> {
        let mut ring = path::replicas(self.weighted.view(), &self.time_table, beads)?.weighted;
        for mut row in ring.rows_mut() {
            let cartesian = self.masses.to_cartesian(row.view())?;
            row.assign(&cartesian);
        }
        Ok(ring)
    }
}

/// Fixed-energy line-integral nudged elastic band.
///
/// Images are stored in mass-weighted coordinates. Every image moves,
/// including the endpoints, which are held on `V = E`.
pub struct LinebSession {
    config: LinebConfig,
    masses: Masses,
    energy: f64,
    weighted: Array2<f64>,
    solver: Solver,
    /// Cap installed at construction, restored after a retried trial.
    cap: StepCap,
    /// A retried trial tightened the step length. The next step
    /// releases that length.
    cap_held: bool,
    /// Absolute regularization width `w`, fixed on the first step.
    width: Option<f64>,
    /// Assembly at [`Self::weighted`], when the last step ended on a
    /// point it had evaluated.
    held: Option<action::Assembly>,
    /// The force scale of the band after the first step.
    first_force_scale: Option<f64>,
    /// Velocity for [`LinebConfig::projected_verlet`]. Unused otherwise.
    velocity: Array1<f64>,
    evaluations: AtomicUsize,
    seed_evaluations: usize,
    iteration: usize,
}

impl LinebSession {
    /// Number of completed optimizer iterations, including the last stalled step.
    pub fn iteration(&self) -> usize {
        self.iteration
    }

    /// Prepare a single energy from a full reaction path or a turning-point seed.
    /// If both endpoints lie below the requested energy, trim the seed to the
    /// two crossings around its highest image and retain its image count.
    /// Endpoints on or above the target retain an already prepared band.
    /// When one endpoint is above and the other below, both must lie
    /// within the energy roundoff tolerance to form a saved turning pair.
    /// A seed spanning just one side of the barrier is invalid.
    pub fn from_seed<S: PointSurface>(
        surface: &S,
        config: LinebConfig,
        masses: Masses,
        cartesian: Array2<f64>,
        energy: f64,
    ) -> Result<Self, SaddleError> {
        Self::from_seed_with_interpolation(surface, config, masses, cartesian, energy, false)
    }

    /// As in [`Self::from_seed`], with straight interpolation between the
    /// turning surfaces when `linear_seed` is true and the seed spans both minima.
    pub fn from_seed_with_interpolation<S: PointSurface>(
        surface: &S,
        config: LinebConfig,
        masses: Masses,
        cartesian: Array2<f64>,
        energy: f64,
        linear_seed: bool,
    ) -> Result<Self, SaddleError> {
        let mut session = Self::new(config, masses, cartesian.clone(), energy)?;
        let counted = super::Counted {
            surface,
            calls: &session.evaluations,
        };
        if let Some(seed) = super::continue_energy::clip_seed(
            &counted,
            &session.masses,
            cartesian.view(),
            energy,
            linear_seed,
        )? {
            for (mut weighted, row) in session.weighted.rows_mut().into_iter().zip(seed.rows()) {
                weighted.assign(&session.masses.to_weighted(row)?);
            }
        }
        session.seed_evaluations = session.evaluations.load(Ordering::Relaxed);
        Ok(session)
    }

    /// `cartesian` has one image per row, in the same coordinates the
    /// surface evaluates. Every image must lie strictly above `energy`.
    pub fn new(
        config: LinebConfig,
        masses: Masses,
        cartesian: Array2<f64>,
        energy: f64,
    ) -> Result<Self, SaddleError> {
        config.check()?;
        if !(energy.is_finite()) {
            return Err(SaddleError::Invalid(
                "the tunneling energy must be finite".into(),
            ));
        }
        if cartesian.nrows() < 3 || cartesian.ncols() != masses.dof() {
            return Err(SaddleError::Shape(
                "LI-NEB needs at least three images and one mass per coordinate".into(),
            ));
        }
        if cartesian.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("initial tunneling path"));
        }
        let mut weighted = Array2::zeros(cartesian.dim());
        for i in 0..cartesian.nrows() {
            weighted
                .row_mut(i)
                .assign(&masses.to_weighted(cartesian.row(i))?);
        }
        let dof = cartesian.nrows() * cartesian.ncols();
        let control = Control::default()
            .with_maxiter(usize::MAX)
            .with_gtol(0.0)
            .with_istep(config.time_step)
            .with_maxmove(None);
        let mut solver = Solver::new(config.method.clone(), control, dof);
        if matches!(config.method, Method::Fire { .. }) && config.fire_variant != FireVariant::Rgmin
        {
            solver.set_fire_variant(config.fire_variant);
        }
        if matches!(config.method, Method::Lbfgs { .. }) {
            solver.set_accept(Accept::Step);
            solver.set_lbfgs_neb_guards(true);
            if let Some(h0) = config.lbfgs_h0 {
                solver
                    .set_fixed_h0(h0)
                    .map_err(|err| SaddleError::Invalid(err.to_string()))?;
            }
        }
        if let Some(adapt) = config.quickmin_adapt {
            solver.set_quickmin_adapt(adapt);
        }
        let cap = if config.max_move <= 0.0 {
            StepCap::None
        } else if masses.atoms.is_some() {
            StepCap::Atom(config.max_move)
        } else {
            StepCap::Band(config.max_move)
        };
        cap.install(&mut solver);
        let velocity = Array1::zeros(if config.projected_verlet { dof } else { 0 });
        Ok(Self {
            config,
            masses,
            energy,
            weighted,
            solver,
            cap,
            cap_held: false,
            width: None,
            held: None,
            first_force_scale: None,
            velocity,
            evaluations: AtomicUsize::new(0),
            seed_evaluations: 0,
            iteration: 0,
        })
    }

    /// Mass-weighted images the solver holds.
    pub fn weighted(&self) -> ArrayView2<'_, f64> {
        self.weighted.view()
    }

    /// Cartesian images corresponding to [`Self::weighted`].
    pub fn cartesian(&self) -> Result<Array2<f64>, SaddleError> {
        let mut out = Array2::zeros(self.weighted.dim());
        for i in 0..self.weighted.nrows() {
            out.row_mut(i)
                .assign(&self.masses.to_cartesian(self.weighted.row(i))?);
        }
        Ok(out)
    }

    /// `w` from [`LinebConfig::turning_width`] and the highest image's
    /// height above the energy. Every interior image must be at
    /// `V ≥ E + w`. For a molecule this is also where a surface that is fixed
    /// in space is refused, before the first alignment.
    fn turning_width<S: PointSurface>(&self, surface: &S) -> Result<f64, SaddleError> {
        let n = self.weighted.nrows();
        let (mut top, mut highest) = (f64::NEG_INFINITY, 0);
        let mut lowest_interior = f64::INFINITY;
        for (i, row) in self.weighted.rows().into_iter().enumerate() {
            let x = self.masses.to_cartesian(row)?;
            let (potential, _) = checked::eval(surface, x.view())?;
            if !potential.is_finite() {
                return Err(SaddleError::NonFinite("tunneling image"));
            }
            if potential > top {
                (top, highest) = (potential, i);
            }
            if i > 0 && i + 1 < n {
                lowest_interior = lowest_interior.min(potential);
            }
        }
        let width = self.config.turning_width * (top - self.energy);
        if width <= 0.0 || width.is_nan() || lowest_interior - self.energy < width {
            return Err(SaddleError::Invalid(format!(
                "every interior tunneling image must start at V >= E + {width}"
            )));
        }
        align::refuse_fixed_surface(
            surface,
            &self.masses,
            self.weighted.row(highest),
            top,
            top - self.energy,
        )?;
        Ok(width)
    }

    /// One optimizer step.
    ///
    /// A trial that carries an interior image below `E + w` is outside
    /// the feasible set. That trial alone is retried, at half the length
    /// that left the set, until it lands inside or no shorter step moves.
    /// Any other error from the surface or the assembly is returned.
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<LinebReport, SaddleError> {
        let width = match self.width {
            Some(width) => width,
            None => {
                let width = self.turning_width(&crate::lineb::Counted {
                    surface,
                    calls: &self.evaluations,
                })?;
                self.width = Some(width);
                width
            }
        };
        if self.config.projected_verlet {
            self.step_projected_verlet(surface, width)
        } else {
            self.step_solver(surface, width)
        }
    }

    fn step_solver<S: PointSurface>(
        &mut self,
        surface: &S,
        width: f64,
    ) -> Result<LinebReport, SaddleError> {
        let n = self.weighted.nrows();
        let dof = self.weighted.ncols();
        let flat_dof = n * dof;
        let calls = &self.evaluations;
        let counted = crate::lineb::Counted { surface, calls };
        if self.cap_held {
            self.solver.set_maxmove(f64::INFINITY);
            self.cap.install(&mut self.solver);
            self.cap_held = false;
        }
        let config = self.config.clone();
        let masses = self.masses.clone();
        let energy = self.energy;
        let mut x = action::pack(self.weighted.view());
        let before = x.clone();
        // `f64::INFINITY` marks "the stepper's own length", not a bound.
        let mut cap = f64::INFINITY;
        let assembly = loop {
            // The last two feasible points and their assemblies. The
            // solver accepts its last evaluation or, after a rejection,
            // the one before it.
            let evaluated: Mutex<Vec<(Array1<f64>, action::Assembly)>> = Mutex::new(Vec::new());
            let outcome = Mutex::new(Trial::Inside);
            let oracle = Oracle::unbounded(flat_dof, |trial: ArrayView1<f64>| {
                let images = action::unpack(trial, n, dof);
                let assembled = action::assemble(
                    &counted,
                    &masses,
                    images.view(),
                    energy,
                    config.spring,
                    config.endpoint_restraint(),
                    width,
                );
                let mut state = outcome.lock().unwrap_or_else(|e| e.into_inner());
                match assembled {
                    Ok(Some(assembly)) => {
                        let mut force = action::pack(assembly.drive.view());
                        force *= -1.0;
                        let value = assembly.action;
                        let mut slots = evaluated.lock().unwrap_or_else(|e| e.into_inner());
                        if slots.len() == 2 {
                            slots.remove(0);
                        }
                        slots.push((trial.to_owned(), assembly));
                        (value, force)
                    }
                    Ok(None) => {
                        if !matches!(*state, Trial::Failed(_)) {
                            *state = Trial::Outside(self.cap.length((&trial - &before).view()));
                        }
                        (f64::INFINITY, Array1::zeros(flat_dof))
                    }
                    Err(err) => {
                        *state = Trial::Failed(err);
                        (f64::INFINITY, Array1::zeros(flat_dof))
                    }
                }
            });
            let stepped = self.solver.step(&oracle, &mut x);
            drop(oracle);
            let mut slots = evaluated.into_inner().unwrap_or_else(|e| e.into_inner());
            let accepted_slot = slots.iter().rposition(|(at, _)| *at == x);
            let accepted_trial = stepped.is_ok() && x != before && accepted_slot.is_some();
            match outcome.into_inner().unwrap_or_else(|e| e.into_inner()) {
                Trial::Failed(err) => {
                    // The solver cached the failed point's infinite value
                    // and zero force; the next step must evaluate again.
                    self.solver.forget_evaluation();
                    return Err(err);
                }
                Trial::Outside(attempted) if !accepted_trial => {
                    // The optimizer has advanced its velocity or curvature history
                    // to the rejected trial. Restart it at the accepted coordinates.
                    self.solver.forget();
                    x.assign(&before);
                    let shorter = 0.5 * cap.min(attempted);
                    if shorter <= 0.0 || shorter.is_nan() {
                        return Err(SaddleError::Stalled(format!(
                            "no shorter step keeps the interior images at V >= E + {width}"
                        )));
                    }
                    cap = shorter;
                    self.solver.set_maxmove(cap);
                    if matches!(self.cap, StepCap::Atom(_)) {
                        self.solver.set_atom_maxmove(cap);
                    }
                    self.cap_held = true;
                }
                Trial::Inside | Trial::Outside(_) => {
                    // FIRE can accept a feasible shorter trial within the same step.
                    stepped.map_err(|err| SaddleError::Solver(err.to_string()))?;
                    let cached = match accepted_slot {
                        Some(index) => Some(slots.swap_remove(index).1),
                        None if x == before => self.held.take(),
                        None => None,
                    };
                    break match cached {
                        Some(assembly) => assembly,
                        None => action::assemble(
                            &counted,
                            &masses,
                            action::unpack(x.view(), n, dof).view(),
                            energy,
                            config.spring,
                            config.endpoint_restraint(),
                            width,
                        )?
                        .ok_or_else(|| {
                            SaddleError::Solver(
                                "the solver accepted a point outside the feasible set".into(),
                            )
                        })?,
                    };
                }
            }
        };
        self.finish_step(before.view(), x.view(), assembly)
    }

    /// Fixed-`Δt` projected velocity Verlet on the nudged force.
    ///
    /// Half-kick, drift under the configured displacement bounds with the
    /// mid-step velocity rescaled to the step that was taken, evaluate,
    /// complete the kick, then [`quickmin_project`]. An interior image
    /// below `E + w` zeros the velocity and retries at half the attempted
    /// length; a surface error is returned without treating the trial as
    /// a feasibility failure.
    fn step_projected_verlet<S: PointSurface>(
        &mut self,
        surface: &S,
        width: f64,
    ) -> Result<LinebReport, SaddleError> {
        let before = action::pack(self.weighted.view());
        let config = &self.config;
        let dt = config.time_step;
        let counted = crate::lineb::Counted {
            surface,
            calls: &self.evaluations,
        };
        let assemble = |images: ArrayView2<'_, f64>| {
            action::assemble(
                &counted,
                &self.masses,
                images,
                self.energy,
                config.spring,
                config.endpoint_restraint(),
                width,
            )
        };
        let old = match &self.held {
            Some(assembly) => action::pack(assembly.drive.view()),
            None => action::pack(
                assemble(self.weighted.view())?
                    .ok_or_else(|| {
                        SaddleError::Invalid("the starting band is outside the feasible set".into())
                    })?
                    .drive
                    .view(),
            ),
        };
        let half_kick = &old * (0.5 * dt);
        let mut drift = (&self.velocity + &half_kick) * dt;
        self.cap.apply(&mut drift);
        loop {
            let trial = &before + &drift;
            let images = action::unpack(trial.view(), self.weighted.nrows(), self.weighted.ncols());
            if let Some(assembly) = assemble(images.view())? {
                let new_force = action::pack(assembly.drive.view());
                let velocity = drift / dt + &new_force * (0.5 * dt);
                self.velocity = quickmin_project(&velocity, &new_force);
                return self.finish_step(before.view(), trial.view(), assembly);
            }
            // Restart from rest at the accepted band and halve the infeasible move.
            let limit = 0.5 * action::l2(drift.view());
            if trial == before || limit <= 0.0 {
                return Err(SaddleError::Stalled(format!(
                    "no shorter step keeps the interior images at V >= E + {width}"
                )));
            }
            drift = &half_kick * dt;
            self.cap.apply(&mut drift);
            StepCap::Band(limit).apply(&mut drift);
        }
    }

    fn finish_step(
        &mut self,
        before: ArrayView1<'_, f64>,
        x: ArrayView1<'_, f64>,
        assembly: action::Assembly,
    ) -> Result<LinebReport, SaddleError> {
        let n = self.weighted.nrows();
        let dof = self.weighted.ncols();
        let config = &self.config;
        let displacement = action::l2((&x - &before).view());
        self.weighted = action::unpack(x, n, dof);
        self.iteration += 1;
        self.held = Some(assembly.clone());
        self.first_force_scale = self.first_force_scale.or(assembly.force_scale);
        let tested_force = config.tested(assembly.opt_max, assembly.endpoint_max);
        let converged = assembly.perp_max <= config.perp_tol && tested_force <= config.opt_tol;
        if (displacement <= 0.0 || displacement.is_nan()) && !converged {
            return Err(SaddleError::Stalled(format!(
                "tunneling path unchanged at energy {} on iteration {}: tested nudged force {} (tolerance {}), perpendicular force {} (tolerance {})",
                self.energy,
                self.iteration,
                tested_force,
                config.opt_tol,
                assembly.perp_max,
                config.perp_tol
            )));
        }
        Ok(LinebReport {
            status: if converged {
                LinebStatus::Converged
            } else {
                LinebStatus::Running
            },
            action: assembly.action,
            perp_max: assembly.perp_max,
            opt_max: assembly.opt_max,
            endpoint_max: assembly.endpoint_max,
            iteration: self.iteration,
            evaluations: self.evaluations.load(Ordering::Relaxed),
        })
    }

    /// Step until the tolerances are met or `max_steps` steps have been
    /// taken. The report of the last step is returned either way. A search
    /// that noise in the energies keeps far above the tolerance is an error.
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<LinebReport, SaddleError> {
        if let Some(assembly) = &self.held {
            let tested_force = self.config.tested(assembly.opt_max, assembly.endpoint_max);
            if assembly.perp_max <= self.config.perp_tol && tested_force <= self.config.opt_tol {
                return Ok(LinebReport {
                    status: LinebStatus::Converged,
                    action: assembly.action,
                    perp_max: assembly.perp_max,
                    opt_max: assembly.opt_max,
                    endpoint_max: assembly.endpoint_max,
                    iteration: self.iteration,
                    evaluations: self.evaluations.load(Ordering::Relaxed),
                });
            }
        }
        let (mut least, mut since) = (f64::INFINITY, 0_usize);
        loop {
            match self.step(surface) {
                Ok(report)
                    if report.status == LinebStatus::Converged || self.iteration >= max_steps =>
                {
                    return Ok(report);
                }
                Ok(report) => {
                    let force = self.config.tested(report.opt_max, report.endpoint_max);
                    since += 1;
                    if force < least {
                        (least, since) = (force, 0);
                    } else if since.is_multiple_of(STEPS_WITHOUT_GAIN)
                        && let Some(noise) = self.noise_above_tolerance(surface, force, HOPELESS)?
                    {
                        return Err(SaddleError::Stalled(format!(
                            "the tunneling path at energy {} stopped after {} iterations with the tested nudged force at {least} or above{noise}",
                            self.energy, self.iteration
                        )));
                    }
                }
                Err(SaddleError::Stalled(reason)) => {
                    return Err(SaddleError::Stalled(reason + &self.failure_hint(surface)));
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// What the noise of the energies does to the ends of the band, when the
    /// force that it leaves there exceeds the tolerance `times` over and can be
    /// the `tested` one.
    fn noise_above_tolerance<S: PointSurface>(
        &self,
        surface: &S,
        tested: f64,
        times: f64,
    ) -> Result<Option<String>, SaddleError> {
        let counted = crate::lineb::Counted {
            surface,
            calls: &self.evaluations,
        };
        let ends = path::end_noise(&counted, &self.masses, self.weighted.view(), self.energy)?;
        let restraint = self.config.endpoint_restraint();
        let (force, noise) = ends
            .iter()
            .map(|end| (restraint.coefficient(end.force) * end.energy, end.energy))
            .fold((0.0, 0.0), |a: (f64, f64), b| if b.0 > a.0 { b } else { a });
        let decides = force > times * self.config.opt_tol && tested <= NOT_NOISE * force;
        Ok(decides.then(|| {
            format!(
                "; the energies carry noise of about {noise:.1e}, which alone leaves a force of about {force:.1e} on an end image. Converge the energies more tightly, or set the tolerance of the nudged force ({:e}) above that",
                self.config.opt_tol
            )
        }))
    }

    /// What to add to the message of a search that failed: forces that do not
    /// match the energies along its last band, noise of the energies above the
    /// tolerance, or nothing. The images alone measure the forces roughly, so
    /// the surface is asked between them only when the first band looked wrong.
    pub(crate) fn failure_hint<S: PointSurface>(&self, surface: &S) -> String {
        if self.first_force_scale.is_some_and(force_scale::is_wrong) {
            let scale =
                path::Curve::with_end_tangents(self.weighted.view(), None).and_then(|curve| {
                    path::force_scale_along(surface, &self.masses, &curve, self.energy)
                });
            if let Ok(Some(scale)) = scale
                && force_scale::is_wrong(scale)
            {
                return format!("; {}", force_scale::mismatch(scale, "the last band"));
            }
        }
        let tested = self.held.as_ref().map_or(0.0, |held| {
            self.config.tested(held.opt_max, held.endpoint_max)
        });
        match self.noise_above_tolerance(surface, tested, 1.0) {
            Ok(Some(noise)) => noise,
            _ => String::new(),
        }
    }

    /// Cartesian image centers with both near-turning endpoints refined to the
    /// requested energy. These are the centers used by the interpolated rate.
    pub fn refined_cartesian_images<S: PointSurface>(
        &self,
        surface: &S,
    ) -> Result<Array2<f64>, SaddleError> {
        let (weighted, _) = self.prepared_images(surface)?;
        self.cartesian_images(&weighted)
    }

    /// Turn Cartesian Hessians of the stored images `support_indices` onto the
    /// axes of the same rows of [`LinebPath::cartesian`]. The alignment of a
    /// molecule rotates every image by itself.
    #[cfg(feature = "capi")]
    pub(crate) fn turn_hessians_onto_path(
        &self,
        support_indices: &[usize],
        hessians: &mut [Array2<f64>],
    ) -> Result<(), SaddleError> {
        super::rate::validate_support_indices(support_indices, self.weighted.nrows())?;
        let Some(atoms) = self.masses.atoms else {
            return Ok(());
        };
        let (_, placements) = super::align::align_images(
            self.weighted.view(),
            self.masses.metric(),
            atoms,
            self.masses.adjacent,
        )?;
        for (&image, hessian) in support_indices.iter().zip(hessians) {
            *hessian = super::align::rotate_hessian(hessian, &placements[image]);
        }
        Ok(())
    }

    fn prepared_images<S: PointSurface>(
        &self,
        surface: &S,
    ) -> Result<(Array2<f64>, f64), SaddleError> {
        let assembly = match &self.held {
            Some(assembly) => assembly.clone(),
            None => {
                let width = match self.width {
                    Some(width) => width,
                    None => self.turning_width(surface)?,
                };
                action::assemble(
                    surface,
                    &self.masses,
                    self.weighted.view(),
                    self.energy,
                    self.config.spring,
                    self.config.endpoint_restraint(),
                    width,
                )?
                .ok_or_else(|| {
                    SaddleError::Invalid(
                        "an interior tunneling image is below the feasible energy".into(),
                    )
                })?
            }
        };
        let weighted = path::refine_near_turning_endpoints(
            surface,
            &self.masses,
            assembly.aligned,
            self.energy,
            self.config.endpoint_restraint(),
            self.config.opt_tol,
        )?;
        Ok((weighted, assembly.action))
    }

    fn cartesian_images(&self, weighted: &Array2<f64>) -> Result<Array2<f64>, SaddleError> {
        let mut cartesian = Array2::zeros(weighted.dim());
        for (mut row, q) in cartesian.outer_iter_mut().zip(weighted.rows()) {
            row.assign(&self.masses.to_cartesian(q)?);
        }
        Ok(cartesian)
    }

    /// Spline action, both half periods and both temperatures of the
    /// current images.
    pub fn path<S: PointSurface>(&self, surface: &S) -> Result<LinebPath, SaddleError> {
        self.measured_path(surface, |counted, curve, half_period, from_forces| {
            let period = if from_forces {
                half_period
            } else {
                path::dynamics(
                    counted,
                    &self.masses,
                    curve,
                    self.energy,
                    self.config.quadrature_pairs,
                    half_period,
                )?
            };
            Ok((
                period,
                path::temperature(period, self.config.hbar, self.config.boltzmann)?,
            ))
        })
    }

    /// Spline action, quadrature temperature, and the imaginary-time ring at
    /// the current images. The independent constrained-dynamics observables
    /// carry the unit type. This path supports the same rate evaluators.
    pub fn quadrature_path<S: PointSurface>(
        &self,
        surface: &S,
    ) -> Result<LinebPath<()>, SaddleError> {
        self.measured_path(surface, |_, _, _, _| Ok(((), ())))
    }

    /// Unit mass-weighted gradient directions at the two end images,
    /// oriented along increasing path parameter.
    fn gradient_tangents<S: PointSurface>(
        &self,
        surface: &S,
        weighted: &Array2<f64>,
    ) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
        let last = weighted.nrows() - 1;
        let tangent = |end: usize, neighbour: usize| -> Result<Vec<f64>, SaddleError> {
            let x = self.masses.to_cartesian(weighted.row(end))?;
            let (_, gradient) = checked::eval(surface, x.view())?;
            let force = self.masses.weighted_force(gradient.view())?;
            let norm = action::l2(force.view());
            if !(norm.is_finite() && norm > 0.0) {
                return Err(SaddleError::Invalid(
                    "a turning point needs a finite nonzero gradient".into(),
                ));
            }
            // The path parameter runs from image 0 to the last image.
            let mut along = 0.0;
            for k in 0..force.len() {
                along += force[k] * (weighted[(neighbour, k)] - weighted[(end, k)]);
            }
            let toward_neighbour = if along >= 0.0 { 1.0 } else { -1.0 };
            let sign = if end == 0 {
                toward_neighbour
            } else {
                -toward_neighbour
            };
            Ok(force.iter().map(|f| sign * f / norm).collect())
        };
        Ok((tangent(0, 1)?, tangent(last, last - 1)?))
    }

    fn measured_path<S: PointSurface, D>(
        &self,
        surface: &S,
        dynamics_clock: impl FnOnce(
            &crate::lineb::Counted<'_, S>,
            &path::Curve,
            f64,
            bool,
        ) -> Result<(D, D), SaddleError>,
    ) -> Result<LinebPath<D>, SaddleError> {
        let measure_calls = AtomicUsize::new(0);
        let dynamics_calls = AtomicUsize::new(0);
        let measured = crate::lineb::Counted {
            surface,
            calls: &measure_calls,
        };
        let dynamics = crate::lineb::Counted {
            surface,
            calls: &dynamics_calls,
        };
        let (weighted, discrete_action) = self.prepared_images(&measured)?;
        let preparation = measure_calls.load(Ordering::Relaxed);
        let end_tangents = if self.config.gradient_end_tangents {
            Some(self.gradient_tangents(&measured, &weighted)?)
        } else {
            None
        };
        let curve = path::Curve::with_end_tangents(weighted.view(), end_tangents.as_ref())?;
        let pairs = self.config.quadrature_pairs;
        let (action, half_period, time_table, turning, shape, energy_noise) =
            if self.config.interpolated_force_clock {
                let (action, shape) =
                    path::action_only(&measured, &self.masses, &curve, self.energy, pairs)?;
                let (half, table, turning) =
                    path::force_clock(&dynamics, &self.masses, &curve, self.energy, pairs)?;
                (action, half, table, Some(turning), shape, None)
            } else {
                let mut found =
                    path::quadrature(&measured, &self.masses, &curve, self.energy, pairs)?;
                found.time_table.linear = self.config.linear_replica_clock;
                (
                    found.action,
                    found.half_period,
                    found.time_table,
                    None,
                    found.shape,
                    found.energy_noise,
                )
            };
        let mut time_table = time_table;
        time_table.end_tangents = end_tangents;
        let (half_period_dynamics, temperature_dynamics) =
            dynamics_clock(&dynamics, &curve, half_period, turning.is_some())?;
        Ok(LinebPath {
            cartesian: self.cartesian_images(&weighted)?,
            energy: self.energy,
            discrete_action,
            action,
            half_period,
            half_period_dynamics,
            turning,
            temperature: path::temperature(half_period, self.config.hbar, self.config.boltzmann)?,
            temperature_dynamics,
            energy_noise,
            calls: LinebCalls {
                seed: self.seed_evaluations,
                seed_in_optimizer: self.seed_evaluations,
                preparation,
                optimizer: self.evaluations.load(Ordering::Relaxed),
                measure: measure_calls.load(Ordering::Relaxed),
                dynamics: dynamics_calls.load(Ordering::Relaxed),
            },
            weighted,
            time_table,
            shape,
            masses: self.masses.clone(),
            #[cfg(test)]
            quadrature_pairs: self.config.quadrature_pairs,
            hbar: self.config.hbar,
            boltzmann: self.config.boltzmann,
        })
    }
}

/// The step cap a session restores after a retried trial.
#[derive(Clone, Copy, Debug)]
enum StepCap {
    None,
    /// Per-atom displacement.
    Atom(f64),
    /// Euclidean length of the whole band step.
    Band(f64),
}

impl StepCap {
    fn length(self, drift: ArrayView1<f64>) -> f64 {
        match self {
            Self::Atom(_) => drift
                .exact_chunks(3)
                .into_iter()
                .map(action::l2)
                .fold(0.0, f64::max),
            Self::Band(_) | Self::None => action::l2(drift),
        }
    }

    fn scale(self, drift: ArrayView1<f64>) -> f64 {
        let limit = match self {
            Self::None => return 1.0,
            Self::Atom(limit) | Self::Band(limit) => limit,
        };
        let length = self.length(drift);
        if length > limit { limit / length } else { 1.0 }
    }

    /// Test the accumulated GP move with the same relative rounding allowance
    /// as rgmin uses when checking a trial against its displacement cap.
    #[cfg(feature = "gpridge")]
    fn admits(self, drift: ArrayView1<f64>) -> bool {
        match self {
            Self::None => true,
            Self::Atom(limit) | Self::Band(limit) => self.length(drift) <= limit * (1.0 + 1e-12),
        }
    }

    fn apply(self, drift: &mut Array1<f64>) {
        let scale = self.scale(drift.view());
        if scale < 1.0 {
            *drift *= scale;
        }
    }

    fn install(self, solver: &mut Solver) {
        match self {
            StepCap::None => {}
            StepCap::Atom(cap) => solver.set_atom_maxmove(cap),
            StepCap::Band(cap) => solver.set_maxmove(cap),
        }
    }
}

/// What the objective saw during one solver step.
enum Trial {
    Inside,
    /// An interior image fell below `E + w` at this step length.
    Outside(f64),
    Failed(SaddleError),
}

#[cfg(feature = "gpridge")]
impl LinebSession {
    /// Propose a band on an atomic `TheochemUI/gpridge` GP (single-pass or
    /// multi-pass OIE/AIE active learning) and accept proposals only when the
    /// measured normalized LI force residual decreases on the physical surface.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_gpridge<S: PointSurface>(
        &mut self,
        surface: &S,
        numbers: &[i32],
        fixed: &[i32],
        fixed_positions: &[f64],
        settings: &crate::gpridge::SearchSettings,
        max_steps: usize,
        counts: &mut crate::gpridge::SearchDiagnostics,
    ) -> Result<(), SaddleError> {
        self.propose_gpridge_with_prior(
            surface,
            numbers,
            fixed,
            fixed_positions,
            settings,
            max_steps,
            counts,
            None,
        )
    }

    /// Active-learning `TheochemUI/gpridge` band optimization with an optional
    /// quadratic residual prior `(x_ref, e_ref, g_ref, H_ref)`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_gpridge_with_prior<S: PointSurface>(
        &mut self,
        surface: &S,
        numbers: &[i32],
        fixed: &[i32],
        fixed_positions: &[f64],
        settings: &crate::gpridge::SearchSettings,
        max_steps: usize,
        counts: &mut crate::gpridge::SearchDiagnostics,
        prior: Option<crate::gpridge::QuadraticPrior>,
    ) -> Result<(), SaddleError> {
        if self.iteration != 0 {
            return Err(SaddleError::Invalid(
                "a GP proposal requires an unstepped LI session".into(),
            ));
        }
        let inner_steps = settings
            .max_inner_iterations
            .map_or(max_steps, |n| max_steps.min(n as usize));
        if inner_steps == 0 {
            return Ok(());
        }
        let max_outer = settings.max_outer_iterations.unwrap_or(1).max(1) as usize;
        let oie_batch = settings.acquisition_batch.filter(|&k| k > 0);
        let start = self.cartesian()?;
        let n_images = start.nrows();
        let dof = start.ncols();

        let mut cache: std::collections::HashMap<Vec<u64>, (f64, Array1<f64>)> =
            std::collections::HashMap::new();
        let row_key =
            |row: ArrayView1<f64>| -> Vec<u64> { row.iter().map(|v| v.to_bits()).collect() };

        // Single-pass legacy mode calls `surface.eval(row)` per row to preserve
        // exact per-row completion counts on mid-band callback errors (checked
        // by tests/c/search_errors.c). Multi-pass active learning submits
        // uncached rows in one batch so parallel/Slurm callbacks run concurrently.
        let use_batch = max_outer > 1;
        let acquire_batch =
            |cache: &mut std::collections::HashMap<Vec<u64>, (f64, Array1<f64>)>,
             points: &Array2<f64>,
             completed: &mut i64|
             -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
                let mut missing_idx = Vec::new();
                let mut missing_keys = Vec::new();
                let mut seen_missing = std::collections::HashSet::new();
                for i in 0..points.nrows() {
                    let key = row_key(points.row(i));
                    if !cache.contains_key(&key) && seen_missing.insert(key.clone()) {
                        missing_idx.push(i);
                        missing_keys.push(key);
                    }
                }
                if !missing_idx.is_empty() {
                    if use_batch {
                        let mut batch = Array2::zeros((missing_idx.len(), dof));
                        for (dst, &src) in missing_idx.iter().enumerate() {
                            batch.row_mut(dst).assign(&points.row(src));
                        }
                        let obs = checked::eval_batch(surface, batch.view())?;
                        self.evaluations
                            .fetch_add(missing_idx.len(), Ordering::Relaxed);
                        *completed += missing_idx.len() as i64;
                        for (key, val) in missing_keys.into_iter().zip(obs) {
                            cache.insert(key, val);
                        }
                    } else {
                        for (src, key) in missing_idx.into_iter().zip(missing_keys) {
                            self.evaluations.fetch_add(1, Ordering::Relaxed);
                            let val = checked::eval(surface, points.row(src))?;
                            *completed += 1;
                            cache.insert(key, val);
                        }
                    }
                }
                let mut out = Vec::with_capacity(points.nrows());
                for i in 0..points.nrows() {
                    let key = row_key(points.row(i));
                    out.push(cache[&key].clone());
                }
                Ok(out)
            };

        let measured = acquire_batch(&mut cache, &start, &mut counts.training_evaluations)?;
        let (highest, top) = measured.iter().map(|v| v.0).enumerate().fold(
            (0, f64::NEG_INFINITY),
            |best, (i, v)| {
                if v > best.1 { (i, v) } else { best }
            },
        );
        let width = self.config.turning_width * (top - self.energy);
        align::refuse_fixed_surface(
            &crate::lineb::Counted {
                surface,
                calls: &self.evaluations,
            },
            &self.masses,
            self.weighted.row(highest),
            top,
            top - self.energy,
        )?;
        let assess = |weighted: &Array2<f64>,
                      samples|
         -> Result<Option<(f64, action::Assembly)>, SaddleError> {
            let band = action::assemble_measured(
                &self.masses,
                weighted.view(),
                self.energy,
                self.config.spring,
                self.config.endpoint_restraint(),
                width,
                samples,
            )?;
            Ok(band.map(|b| {
                let opt = if self.config.endpoint_convergence {
                    b.endpoint_max
                } else {
                    b.opt_max
                };
                let ratio = (opt / self.config.opt_tol).max(b.perp_max / self.config.perp_tol);
                (ratio, b)
            }))
        };
        let (mut best_ratio, best_assembly) = assess(&self.weighted, measured.clone())?
            .ok_or_else(|| {
                SaddleError::Invalid("physical GP training band is infeasible".into())
            })?;
        self.width = Some(width);
        self.held = Some(best_assembly);
        if best_ratio <= 1.0 {
            return Ok(());
        }

        let model = crate::gpridge::Model::fit_with_prior(
            numbers,
            fixed,
            fixed_positions,
            start.view(),
            &measured,
            settings,
            prior,
        )?;
        counts.model_fits += 1;
        counts.training_rows += model.archive_len() as i64;

        let mut trust_scale = 1.0_f64;
        let max_image_move = |a: &Array2<f64>, b: &Array2<f64>| -> f64 {
            let mut worst = 0.0_f64;
            for (ra, rb) in a.rows().into_iter().zip(b.rows()) {
                let mut sq = 0.0;
                for (&va, &vb) in ra.iter().zip(rb.iter()) {
                    let d = va - vb;
                    sq += d * d;
                }
                worst = worst.max(sq.sqrt());
            }
            worst
        };
        for outer in 0..max_outer {
            let anchor_cart = self.cartesian()?;
            let mut trial = Self::new(
                self.config.clone(),
                self.masses.clone(),
                anchor_cart.clone(),
                self.energy,
            )?;
            trial.width = Some(width);
            let mut candidate = None;
            let mut surrogate_settled = false;
            // Single-pass legacy mode keeps exact self.cap band check; multi-pass
            // active learning bounds each image's mass-weighted displacement so
            // the band can reach the stationary path across the barrier.
            let per_image_trust = settings
                .trust_radius
                .unwrap_or(0.5)
                .mul_add(trust_scale, 0.0)
                .max(1e-3);
            for _ in 0..inner_steps {
                let result = trial.step(&model);
                counts.model_predictions = model.predictions.load(Ordering::Relaxed);
                let report = result.map_err(|err| {
                    SaddleError::Surface(format!("GPRidge band proposal failed: {err}"))
                })?;
                counts.proposal_iterations += 1;
                let delta = &trial.weighted - &self.weighted;
                let admitted = if max_outer == 1 && settings.trust_radius.is_none() {
                    let flat = delta.as_standard_layout();
                    let slice: std::borrow::Cow<'_, [f64]> = match flat.as_slice() {
                        Some(slice) => std::borrow::Cow::Borrowed(slice),
                        None => std::borrow::Cow::Owned(flat.iter().copied().collect()),
                    };
                    self.cap.admits(ArrayView1::from(slice.as_ref()))
                } else {
                    max_image_move(&trial.weighted, &self.weighted) <= per_image_trust
                };
                if !admitted {
                    break;
                }
                if delta.iter().any(|&d| d != 0.0) {
                    candidate = Some((trial.weighted.clone(), trial.cartesian()?));
                }
                if report.status == LinebStatus::Converged {
                    surrogate_settled = true;
                    break;
                }
                if report.status != LinebStatus::Running {
                    break;
                }
            }
            let Some((cand_weighted, cand_cart)) = candidate else {
                break;
            };

            // Selective OIE acquisition when requested, surrogate has not yet
            // settled to tolerance, and more outer passes remain.
            let oie_select =
                oie_batch.filter(|&k| k < n_images && !surrogate_settled && outer + 1 < max_outer);

            if let Some(k) = oie_select {
                let k = k.min(n_images);
                let (var_e, var_g) = model.predict_variance_batch(cand_cart.view())?;
                let mut scores: Vec<(f64, usize)> = (0..n_images)
                    .filter(|&i| !cache.contains_key(&row_key(cand_cart.row(i))))
                    .map(|i| {
                        let vg_max = var_g.row(i).iter().copied().fold(0.0_f64, f64::max);
                        (var_e[i].max(vg_max), i)
                    })
                    .collect();
                scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let chosen: Vec<usize> = scores.into_iter().take(k).map(|(_, i)| i).collect();
                if chosen.is_empty() {
                    // Every candidate geometry is already measured; run full audit.
                    let obs = acquire_batch(&mut cache, &cand_cart, &mut counts.audit_evaluations)?;
                    if let Some((ratio, assembly)) = assess(&cand_weighted, obs)?
                        && ratio < best_ratio
                    {
                        self.weighted = cand_weighted;
                        self.held = Some(assembly);
                        best_ratio = ratio;
                        counts.accepted_proposals += 1;
                    }
                    if best_ratio <= 1.0 {
                        break;
                    }
                    continue;
                }
                let mut sel = Array2::zeros((chosen.len(), dof));
                for (dst, &src) in chosen.iter().enumerate() {
                    sel.row_mut(dst).assign(&cand_cart.row(src));
                }
                let obs = acquire_batch(&mut cache, &sel, &mut counts.training_evaluations)?;
                let (added, refit) =
                    model.update_observations(sel.view(), &obs, Some(cand_cart.view()))?;
                counts.training_rows += added as i64;
                if refit {
                    counts.model_fits += 1;
                }
                continue;
            }

            // Mandatory full-band physical audit before accepting or declaring convergence.
            let observations =
                acquire_batch(&mut cache, &cand_cart, &mut counts.audit_evaluations)?;
            let assessed = assess(&cand_weighted, observations.clone())?;
            if let Some((ratio, assembly)) = assessed
                && ratio < best_ratio
            {
                self.weighted = cand_weighted;
                self.held = Some(assembly);
                best_ratio = ratio;
                counts.accepted_proposals += 1;
                trust_scale = (trust_scale * 1.5).min(4.0);
                if best_ratio <= 1.0 {
                    break;
                }
            } else {
                trust_scale = (trust_scale * 0.5).max(0.0625);
            }
            if outer + 1 < max_outer {
                let focus = self.cartesian()?;
                let (added, refit) = model.update_observations(
                    cand_cart.view(),
                    &observations,
                    Some(focus.view()),
                )?;
                counts.training_rows += added as i64;
                if refit {
                    counts.model_fits += 1;
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "gpridge"))]
mod proposal_cap_tests {
    use super::*;

    #[test]
    fn audit_accepts_roundoff_at_the_cap_and_rejects_larger_moves() {
        let limit = 0.2_f64;
        for cap in [StepCap::Atom(limit), StepCap::Band(limit)] {
            let rounded = [limit.next_up(), 0.0, 0.0];
            assert!(cap.admits(ArrayView1::from(&rounded)));
            let outside = [limit * (1.0 + 1e-10), 0.0, 0.0];
            assert!(!cap.admits(ArrayView1::from(&outside)));
        }
    }
}
