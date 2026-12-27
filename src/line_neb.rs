//! Fixed-energy line-integral NEB (LI-NEB).
//!
//! The band is the nudged elastic band as practised in Goswami,
//! MethodsX 16, 103899 (2026), doi:10.1016/j.mex.2026.103899, and
//! Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
//! doi:10.3389/fchem.2026.1807063, with the improved tangent of
//! Henkelman and Jónsson, J. Chem. Phys. 113, 9978 (2000),
//! doi:10.1063/1.1323224. Its objective is the line-integral extension
//! of Ásgeirsson, Arnaldsson, and Jónsson, J. Chem. Phys. 148, 102334
//! (2018), doi:10.1063/1.5007180: the optimal JWKB tunnelling path at a
//! fixed energy, which minimizes the abbreviated action between two
//! turning points. The optimizer is the global quick-min of eOn,
//! Goswami et al., eOn v2.9.0.1 (2026), doi:10.5281/zenodo.18529496.
//!
//! Coordinates are converted to `q_i = sqrt(m_i) x_i`; the abbreviated
//! action and all projections are evaluated in that Euclidean,
//! mass-scaled chart. [`fixed_energy_action`] is the trapezoidal
//! action over every image. The interior images move under the
//! transverse action force and a tangential spring; each endpoint moves
//! under the spring perpendicular to its force and a restraint that
//! pulls its energy to `E`. [`LineNebStatus::Converged`] needs all three
//! within the force tolerance. [`LineNebRule`] replaces the springs by an
//! equal spacing of the images, or takes the smoothed forces of a later
//! search. [`LineNebConfig::evaluate`] gives the forces of a band without
//! moving it, for a host that has its own optimizer.
//!
//! [`fixed_energy_mep_seed`] builds a starting band from an index-one
//! saddle and its unstable mode, for instance from a climbing-image band
//! on an IDPP path (Smidstrup, Pedersen, Stokbro, and Jónsson,
//! J. Chem. Phys. 140, 214106 (2014), doi:10.1063/1.4878664). [`crate::FixedEnergyTrajectory`]
//! integrates the motion along a converged path, the dynamics
//! Ásgeirsson, Arnaldsson, and Jónsson use to find the temperature at
//! which the path is an instanton. [`LineNebConfig::orbit`] gives the same
//! orbit in closed form for a potential that is linear on each link.
//!
//! Units are deliberately not prescribed. Positions, potential
//! energies, masses, the reduced Planck constant, spring constant,
//! endpoint restraint, and time step must form one consistent unit
//! system. In particular, `reduced_planck` has units of
//! `energy * time`, `spring_k` maps a mass-scaled displacement to an
//! action-gradient force, and `endpoint_kappa * energy` has those same
//! force units.
//!
//! A session performs one host-visible step at a time. It has no run
//! loop and no force budget; the host decides when to stop calling
//! [`LineNebSession::step`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Zip};
use rgmin::root::{RootError, brent};
use rgmin::{Control, Method, Oracle, Solver};

use crate::checked;
use crate::mass_metric::{MassMetric, MetricCovector, MetricPoint, MetricTangent};
use crate::orbit_check::refuse_wrong_band_forces;
use crate::reparam::{Reparametrization, reparametrize};
use crate::{BandSurface, SaddleError};

mod interior;
mod learned;
mod orbit;
mod rule;
pub use interior::{InteriorBelowEnergy, InteriorRestoration, RestoredInterior};
pub use learned::{
    BandMeasurement, LearnedBand, LearnedBandCounts, LearnedBandOptions, LearnedBandState,
    LearnedBandStatus, optimize_learned_line_neb,
};
pub use orbit::LineNebOrbit;
pub use rule::{LineNebRule, SmoothedForces, nonoscillatory_tangents};
use rule::{average_sizes, norm};

/// Policy for an LI-NEB session endpoint below the fixed energy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum EndpointBelowEnergy {
    /// Give the endpoint zero action weight while the endpoint restraint
    /// returns it to the fixed energy, as in the published LI-NEB scheme.
    #[default]
    Restrained,
    /// Stop the session with [`SaddleError::Invalid`].
    ///
    /// [`LineNebEndpointViolation`] carries the endpoint, `V - E`, and the
    /// one-based step. [`SaddleError`] gains no variant.
    Strict,
}

/// A strict LI-NEB session found an endpoint below the fixed energy.
///
/// [`LineNebSession::step`] returns this as [`SaddleError::Invalid`]. The
/// message names the endpoint (`first` or `last`), the signed difference
/// `V - E`, and the one-based step. [`LineNebSession::endpoint_violation`]
/// and [`Self::from_error`] read the same record. [`SaddleError`] is
/// unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LineNebEndpointViolation {
    /// Endpoint name, either `first` or `last`.
    pub endpoint: &'static str,
    /// Endpoint potential energy minus the fixed energy, `V - E`.
    pub energy_difference: f64,
    /// One-based session step that detected the endpoint.
    pub step: usize,
}

impl LineNebEndpointViolation {
    /// The [`SaddleError::Invalid`] value a strict session returns.
    #[must_use]
    pub fn to_error(self) -> SaddleError {
        SaddleError::Invalid(self.message())
    }

    /// The violation when `err` is the strict-endpoint invalid parameter.
    #[must_use]
    pub fn from_error(err: &SaddleError) -> Option<Self> {
        let SaddleError::Invalid(message) = err else {
            return None;
        };
        parse_endpoint_violation(message)
    }

    fn message(self) -> String {
        format!(
            "LI-NEB {} endpoint lies below the fixed energy at step {}: V - E = {}",
            self.endpoint, self.step, self.energy_difference
        )
    }
}

fn parse_endpoint_violation(message: &str) -> Option<LineNebEndpointViolation> {
    let rest = message.strip_prefix("LI-NEB ")?;
    let (endpoint, rest) = if let Some(rest) =
        rest.strip_prefix("first endpoint lies below the fixed energy at step ")
    {
        ("first", rest)
    } else {
        (
            "last",
            rest.strip_prefix("last endpoint lies below the fixed energy at step ")?,
        )
    };
    let (step_text, difference_text) = rest.split_once(": V - E = ")?;
    let step: usize = step_text.parse().ok()?;
    if step_text != step.to_string() {
        return None;
    }
    let energy_difference: f64 = difference_text.parse().ok()?;
    if !energy_difference.is_finite() || difference_text != format!("{energy_difference}") {
        return None;
    }
    Some(LineNebEndpointViolation {
        endpoint,
        energy_difference,
        step,
    })
}

/// Quadrature of the fixed-energy action along each link of the band.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LineNebAction {
    /// Trapezoid of the momentum `sqrt(2 (V - E))` over the two ends of a
    /// link, as in [`fixed_energy_action`].
    #[default]
    MomentumTrapezoid,
    /// Exact integral for a potential that is linear on each link, as in
    /// [`linear_potential_action`]. The two end images are held at the
    /// fixed energy by the restraint, and the action takes them as turning
    /// points.
    LinearPotential,
}

/// All dimensional controls for a fixed-energy LI-NEB session.
///
/// Start from [`LineNebConfig::default`] and chain the `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LineNebConfig {
    /// Uniform spring constant in the mass-scaled chart.
    pub spring_k: f64,
    /// Coefficient of the endpoint energy restraint.
    pub endpoint_kappa: f64,
    /// Coefficient of the restraint of the last image when its slope calls
    /// for another one. `None` repeats [`Self::endpoint_kappa`].
    pub endpoint_kappa_last: Option<f64>,
    /// Convergence tolerance applied to force components.
    pub force_tol: f64,
    /// Fixed tunnelling energy `E`.
    pub energy: f64,
    /// One positive mass per physical coordinate (a 3N host repeats
    /// each atomic mass three times). `None` is unit mass on every
    /// coordinate.
    pub masses: Option<Array1<f64>>,
    /// Fixed time step of the eOn global quick-min variant.
    pub time_step: f64,
    /// Reduced Planck constant in the host's unit system.
    pub reduced_planck: f64,
    /// Behaviour when a running session carries an endpoint below `energy`.
    pub endpoint_below_energy: EndpointBelowEnergy,
    /// Behaviour when a step carries an interior image to or below `energy`.
    pub interior_below_energy: InteriorBelowEnergy,
    /// Quadrature of the fixed-energy action along each link.
    pub action: LineNebAction,
    /// Tangents, springs and spacing of the band.
    pub rule: LineNebRule,
    /// Multiply the normal force on an interior image by
    /// `hbar sqrt(2 (V - E)) / l`, with `l` the mean length of its links,
    /// before a step.
    ///
    /// The scaled force is the bare force normal to the path plus twice the
    /// height above `energy` times the curvature of the path. It does not
    /// depend on `reduced_planck` and stays finite where the action force grows
    /// as `1 / sqrt(V - E)`, at an image close to a turning point. Its
    /// stiffness grows with the square of the number of images, that of the
    /// action force with the number, so a fine band needs a smaller
    /// `time_step` with it. A stationary band and the report stay as they are.
    pub geometric_scaling: bool,
}

impl Default for LineNebConfig {
    /// Unit spring constant and endpoint restraint, force tolerance
    /// 1e-3, fixed energy 0, unit masses, time step 0.1, unit reduced
    /// Planck constant, and the first variant of every choice. These
    /// are values in units where `hbar = 1`; a host in other units sets
    /// every field it relies on.
    fn default() -> Self {
        Self {
            spring_k: 1.0,
            endpoint_kappa: 1.0,
            endpoint_kappa_last: None,
            force_tol: 1.0e-3,
            energy: 0.0,
            masses: None,
            time_step: 0.1,
            reduced_planck: 1.0,
            endpoint_below_energy: EndpointBelowEnergy::default(),
            interior_below_energy: InteriorBelowEnergy::default(),
            action: LineNebAction::default(),
            rule: LineNebRule::default(),
            geometric_scaling: false,
        }
    }
}

with_setters!(LineNebConfig {
    with_spring_k => spring_k: val f64,
    with_endpoint_kappa => endpoint_kappa: val f64,
    with_endpoint_kappa_last => endpoint_kappa_last: opt f64,
    with_force_tol => force_tol: val f64,
    with_energy => energy: val f64,
    with_masses => masses: opt Array1<f64>,
    with_time_step => time_step: val f64,
    with_reduced_planck => reduced_planck: val f64,
    with_endpoint_below_energy => endpoint_below_energy: val EndpointBelowEnergy,
    with_interior_below_energy => interior_below_energy: val InteriorBelowEnergy,
    with_action => action: val LineNebAction,
    with_rule => rule: val LineNebRule,
    with_geometric_scaling => geometric_scaling: val bool,
});

fn require_positive(name: &str, value: f64) -> Result<(), SaddleError> {
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(SaddleError::Invalid(format!(
        "LI-NEB {name} must be positive and finite"
    )))
}

impl LineNebConfig {
    fn check(&self) -> Result<(), SaddleError> {
        for (name, value) in [
            ("spring constant", self.spring_k),
            ("endpoint restraint", self.endpoint_kappa),
            (
                "last endpoint restraint",
                self.endpoint_kappa_last.unwrap_or(self.endpoint_kappa),
            ),
            ("force tolerance", self.force_tol),
            ("time step", self.time_step),
        ] {
            require_positive(name, value)?;
        }
        if let InteriorBelowEnergy::Restore(controls) = &self.interior_below_energy {
            controls.check()?;
        }
        if let Some(controls) = self.rule.smoothed() {
            controls.check()?;
            if self.action != LineNebAction::MomentumTrapezoid {
                return Err(SaddleError::Invalid(
                    "smoothed LI-NEB forces need the momentum trapezoid".into(),
                ));
            }
        }
        Ok(())
    }

    /// The checked mass-scaled images of a band.
    fn chart(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: ArrayView1<'_, f64>,
    ) -> Result<(MassMetric, Array2<f64>), SaddleError> {
        let masses = match &self.masses {
            Some(masses) => masses.clone(),
            None => Array1::ones(positions.ncols()),
        };
        validate_inputs(
            positions,
            energies,
            masses.view(),
            self.energy,
            self.reduced_planck,
        )?;
        self.check()?;
        let metric = match &self.masses {
            Some(masses) => MassMetric::coordinates(masses.view(), masses.len())?,
            None => MassMetric::unit(positions.ncols())?,
        };
        let q = mass_scaled(&metric, positions)?;
        segments(q.view())?;
        Ok((metric, q))
    }

    fn chart_of(&self, band: &MeasuredBand) -> Result<(MassMetric, Array2<f64>), SaddleError> {
        band.require_gradients()?;
        self.chart(band.positions.view(), band.energies.view())
    }

    /// Forces on a band whose surface values are known.
    ///
    /// A session follows the same forces. A host with its own optimizer calls
    /// this instead, and [`Self::scheduled`] for the constants of
    /// [`LineNebRule::Smoothed`].
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] and [`SaddleError::NonFinite`] for inconsistent
    /// or non-finite input. [`SaddleError::Invalid`] for controls that are not
    /// positive, coincident neighbours, an end image without a gradient, an
    /// interior image at or below [`Self::energy`] unless the rule admits it,
    /// and, with step 0 in its message, an end image that
    /// [`EndpointBelowEnergy::Strict`] refuses.
    pub fn evaluate(&self, band: &MeasuredBand) -> Result<LineNebEvaluation, SaddleError> {
        let (metric, q) = self.chart_of(band)?;
        evaluate(self, &metric, q.view(), band, 0)
    }

    /// Whether every test of a stationary band passes.
    fn accepts(&self, forces: &LineNebEvaluation) -> bool {
        forces.max_interior_perpendicular <= self.force_tol
            && forces.max_interior_spring <= self.force_tol
            && forces.max_endpoint_optimized <= self.force_tol
            && self
                .rule
                .smoothed()
                .is_none_or(|controls| forces.transverse_force_sum <= controls.transverse_sum_tol)
    }
}

/// State of a host-stepped LI-NEB optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineNebStatus {
    /// The force tolerance has not been met.
    Running,
    /// The interior perpendicular action force, the interior spring
    /// force, and the endpoint force are all within `force_tol`. Under
    /// [`LineNebRule::EqualArc`] the images are evenly spaced as well, and
    /// under [`LineNebRule::Smoothed`] the transverse force sum is within
    /// [`SmoothedForces::transverse_sum_tol`].
    ///
    /// The forces do not tell on which side of its contour an end image lies.
    /// The band is a tunnelling path only if
    /// [`LineNebReport::enters_barrier`] holds too.
    Converged,
}

/// Diagnostics from the configuration evaluated after one step.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LineNebReport {
    /// Whether this step met the force tolerance.
    pub status: LineNebStatus,
    /// Largest absolute component of the transverse action force over
    /// the interior images.
    pub max_interior_perpendicular: f64,
    /// Largest absolute component of the tangential spring force over
    /// the interior images. With one coordinate per image the
    /// transverse force vanishes identically and this is the whole
    /// interior force.
    pub max_interior_spring: f64,
    /// Largest absolute component of the complete optimized endpoint
    /// force (projected spring plus energy restraint).
    pub max_endpoint_optimized: f64,
    /// Abbreviated action of the configuration after the step. This is
    /// [`fixed_energy_action`] when both endpoints are at or above the
    /// fixed energy. Under [`EndpointBelowEnergy::Restrained`], an
    /// endpoint the optimization has carried below it has zero weight,
    /// as at a turning point, until the restraint brings it back.
    pub action: f64,
    /// Sum over the interior images of the norm of the transverse action
    /// force.
    pub transverse_force_sum: f64,
    /// Largest distance of an end image from the fixed energy, `|V - E|`.
    pub endpoint_energy_error: f64,
    /// Whether the energy rises from each end image towards its neighbour,
    /// so that the end is a turning point of the motion between them. A band
    /// that starts on the far side of a well crosses the allowed region first,
    /// and its action is that of no orbit.
    pub enters_barrier: bool,
    /// Steps completed, counting this one.
    pub iteration: usize,
    /// Number of image rows passed to [`BandSurface::eval`] this step.
    pub surface_rows: usize,
}

/// A band with its surface values, in physical coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredBand {
    /// One image per row.
    pub positions: Array2<f64>,
    /// Potential energy of each image.
    pub energies: Array1<f64>,
    /// Gradient of the potential energy, one row per image.
    pub gradients: Array2<f64>,
}

impl MeasuredBand {
    /// Evaluate `surface` at `positions`.
    ///
    /// # Errors
    ///
    /// The errors of [`BandSurface::eval`], [`SaddleError::Shape`] when it
    /// leaves another number of energies or gradients than there are images, or
    /// gradients of another length, and [`SaddleError::NonFinite`] when it
    /// returns a value that is not finite.
    pub fn measure(
        surface: &impl BandSurface,
        positions: Array2<f64>,
    ) -> Result<Self, SaddleError> {
        let mut energies = Array1::zeros(positions.nrows());
        let mut gradients = Array2::zeros(positions.raw_dim());
        checked::eval_band(surface, positions.view(), &mut energies, &mut gradients)?;
        if !energies.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("LI-NEB surface energies"));
        }
        if !gradients.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("LI-NEB surface gradients"));
        }
        Ok(Self {
            positions,
            energies,
            gradients,
        })
    }

    /// The energy and the gradient of each image.
    pub fn samples(&self) -> Vec<(f64, Array1<f64>)> {
        self.energies
            .iter()
            .zip(self.gradients.rows())
            .map(|(energy, gradient)| (*energy, gradient.to_owned()))
            .collect()
    }

    /// Put the rows of `moved` in place of the given images.
    fn replace(&mut self, images: &[usize], moved: &Self) {
        for (row, &j) in images.iter().enumerate() {
            self.positions.row_mut(j).assign(&moved.positions.row(row));
            self.energies[j] = moved.energies[row];
            self.gradients.row_mut(j).assign(&moved.gradients.row(row));
        }
    }

    fn require_gradients(&self) -> Result<(), SaddleError> {
        if self.gradients.raw_dim() != self.positions.raw_dim() {
            return Err(SaddleError::Shape(
                "LI-NEB gradient shape must match positions".into(),
            ));
        }
        if !self.gradients.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("LI-NEB gradients"));
        }
        Ok(())
    }
}

/// Action and forces of a band from [`LineNebConfig::evaluate`].
///
/// Forces have one row per image and act on the mass-scaled coordinates
/// `q = sqrt(m) x`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LineNebEvaluation {
    /// Abbreviated action over `hbar`, as in [`LineNebReport::action`].
    pub action: f64,
    /// Negative gradient of [`Self::action`] on the interior images, with the
    /// end images held. The rows of the end images are zero.
    pub action_force: Array2<f64>,
    /// Force of the rule. It vanishes on a stationary band.
    pub force: Array2<f64>,
    /// Force a search follows: [`Self::force`], with the scaling of
    /// [`LineNebConfig::geometric_scaling`] when that is set.
    pub search_force: Array2<f64>,
    /// See [`LineNebReport::max_interior_perpendicular`].
    pub max_interior_perpendicular: f64,
    /// See [`LineNebReport::max_interior_spring`].
    pub max_interior_spring: f64,
    /// See [`LineNebReport::max_endpoint_optimized`].
    pub max_endpoint_optimized: f64,
    /// See [`LineNebReport::transverse_force_sum`].
    pub transverse_force_sum: f64,
    /// See [`LineNebReport::endpoint_energy_error`].
    pub endpoint_energy_error: f64,
    /// See [`LineNebReport::enters_barrier`].
    pub enters_barrier: bool,
}

fn validate_inputs(
    positions: ArrayView2<'_, f64>,
    energies: ArrayView1<'_, f64>,
    masses: ArrayView1<'_, f64>,
    energy: f64,
    reduced_planck: f64,
) -> Result<(), SaddleError> {
    if positions.nrows() < 3 || positions.ncols() == 0 {
        return Err(SaddleError::Shape(format!(
            "LI-NEB needs at least three nonempty images; got {} x {}",
            positions.nrows(),
            positions.ncols()
        )));
    }
    if energies.len() != positions.nrows() {
        return Err(SaddleError::Shape(
            "LI-NEB energies must have one value per image".into(),
        ));
    }
    if masses.len() != positions.ncols() {
        return Err(SaddleError::Shape(
            "LI-NEB masses must have one value per coordinate".into(),
        ));
    }
    if !positions.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB positions"));
    }
    if !energies.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB energies"));
    }
    if !masses.iter().all(|m| m.is_finite() && *m > 0.0) {
        return Err(SaddleError::Invalid(
            "LI-NEB masses must be positive and finite".into(),
        ));
    }
    if !energy.is_finite() {
        return Err(SaddleError::NonFinite("LI-NEB target energy"));
    }
    if !(reduced_planck.is_finite() && reduced_planck > 0.0) {
        return Err(SaddleError::Invalid(
            "LI-NEB reduced Planck constant must be positive and finite".into(),
        ));
    }
    Ok(())
}

fn mass_scaled(
    metric: &MassMetric,
    positions: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, SaddleError> {
    metric.weight_point_rows(positions)
}

/// How an endpoint below the fixed energy enters the action weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BelowEndpoint {
    /// Refuse it: the action is defined between turning points.
    Refuse,
    /// Give it zero weight, as at a turning point. A session uses this
    /// while the restraint is still pulling an endpoint back to `E`.
    Restrained,
    /// Stop a strict session and identify where the violation occurred.
    Strict { step: usize },
}

/// `xi_i = sqrt(2 (E_i - E)) / hbar` on every image, endpoints included.
///
/// With `interior_crosses` an interior image below `E` has zero weight;
/// otherwise it is refused, and so is one at `E`.
fn action_weights(
    energies: ArrayView1<'_, f64>,
    energy: f64,
    reduced_planck: f64,
    below: BelowEndpoint,
    interior_crosses: bool,
) -> Result<Array1<f64>, SaddleError> {
    let last = energies.len() - 1;
    let mut xi = Array1::zeros(energies.len());
    for i in 0..=last {
        let excess = energies[i] - energy;
        if i == 0 || i == last {
            if excess < 0.0 {
                match below {
                    BelowEndpoint::Refuse => {
                        return Err(SaddleError::Invalid(format!(
                            "LI-NEB endpoint {i} lies below the fixed energy"
                        )));
                    }
                    BelowEndpoint::Restrained => continue,
                    BelowEndpoint::Strict { step } => {
                        return Err(LineNebEndpointViolation {
                            endpoint: if i == 0 { "first" } else { "last" },
                            energy_difference: excess,
                            step,
                        }
                        .to_error());
                    }
                }
            }
        } else if !interior_crosses && excess.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return Err(SaddleError::Invalid(format!(
                "LI-NEB interior image {i} must lie above the fixed energy"
            )));
        }
        xi[i] = (2.0 * excess.max(0.0)).sqrt() / reduced_planck;
    }
    Ok(xi)
}

/// The links between neighbouring images: their directions, one unit vector
/// per row, and their lengths.
fn segments(q: ArrayView2<'_, f64>) -> Result<(Array2<f64>, Array1<f64>), SaddleError> {
    let mut unit = Array2::zeros((q.nrows() - 1, q.ncols()));
    let mut lengths = Array1::zeros(q.nrows() - 1);
    for (i, mut link) in unit.rows_mut().into_iter().enumerate() {
        difference(q.row(i + 1), q.row(i), link.view_mut());
        let length = norm(link.view());
        if !(length.is_finite() && length > 0.0) {
            return Err(SaddleError::Invalid(format!(
                "LI-NEB segment {i} must have positive finite length"
            )));
        }
        link /= length;
        lengths[i] = length;
    }
    Ok((unit, lengths))
}

/// `out = to - from`.
fn difference(to: ArrayView1<'_, f64>, from: ArrayView1<'_, f64>, out: ArrayViewMut1<'_, f64>) {
    Zip::from(out)
        .and(to)
        .and(from)
        .for_each(|out, &to, &from| *out = to - from);
}

/// Writes the part of `vector` that is normal to the unit vector `direction`.
fn normal_part(
    vector: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    out: ArrayViewMut1<'_, f64>,
) {
    let along = vector.dot(&direction);
    Zip::from(out)
        .and(vector)
        .and(direction)
        .for_each(|out, &v, &d| *out = v - along * d);
}

/// Trapezoidal discretization of the fixed-energy abbreviated action.
///
/// With `q_i = sqrt(m) x_i` and `xi_i = sqrt(2 (E_i - E)) / hbar` on
/// every image, both endpoints included, the action is
/// `sum_i (xi_i + xi_{i+1}) |q_{i+1} - q_i| / 2`.
///
/// `positions` are physical coordinates and `masses` has one entry per
/// coordinate. An endpoint energy may equal `energy`, where it is a
/// classical turning point with zero weight, or lie above it. Every
/// interior energy must be strictly larger.
///
/// # Errors
///
/// [`SaddleError::Invalid`] when an endpoint lies below `energy`, when
/// an interior image does not lie above it, when a segment has no
/// length, or when a mass or `reduced_planck` is not positive.
/// [`SaddleError::Shape`] and [`SaddleError::NonFinite`] for
/// inconsistent or non-finite input.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rginstanton::fixed_energy_action;
/// let positions = array![[0.0], [1.0], [2.0]];
/// let masses = array![1.0];
/// let action = fixed_energy_action(
///     positions.view(),
///     array![4.0, 2.0, 4.0].view(),
///     masses.view(),
///     1.0,
///     1.0,
/// )
/// .expect("every image is at or above the fixed energy");
/// assert_eq!(action, 6.0_f64.sqrt() + 2.0_f64.sqrt());
/// ```
pub fn fixed_energy_action(
    positions: ArrayView2<'_, f64>,
    energies: ArrayView1<'_, f64>,
    masses: ArrayView1<'_, f64>,
    energy: f64,
    reduced_planck: f64,
) -> Result<f64, SaddleError> {
    validate_inputs(positions, energies, masses, energy, reduced_planck)?;
    let metric = MassMetric::coordinates(masses, masses.len())?;
    let xi = action_weights(
        energies,
        energy,
        reduced_planck,
        BelowEndpoint::Refuse,
        false,
    )?;
    trapezoid_action(positions, &metric, &xi)
}

/// Fixed-energy action of a path whose potential is linear on each link.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearPotentialAction {
    /// Abbreviated action over `hbar`, on the scale of
    /// [`fixed_energy_action`].
    pub action: f64,
    /// Imaginary time the path takes at the fixed energy,
    /// `sum over links of the integral of ds / sqrt(2 (V - E))` in the
    /// mass-scaled chart.
    pub traversal_time: f64,
    /// Gradient of `action` with respect to the physical coordinates, one
    /// row per image, endpoints included.
    pub gradient: Array2<f64>,
}

/// Exact fixed-energy action for a potential that is linear on each link.
///
/// With `a = E_i - E` and `b = E_{i+1} - E` on a link of mass-scaled length
/// `L`, the integral of `sqrt(2 (V - E))` along the link is
/// `L (2 sqrt(2) / 3) (a + sqrt(a b) + b) / (sqrt(a) + sqrt(b))`. The
/// trapezoid of [`fixed_energy_action`] replaces this by
/// `L (sqrt(2 a) + sqrt(2 b)) / 2`, which loses accuracy on a link that ends
/// at a turning point, where the integrand has a square-root zero. The form
/// here stays finite and differentiable when one end of a link has zero
/// weight.
///
/// Every energy, endpoints included, must lie at or above `energy`, and no
/// link may have both ends at `energy`.
///
/// # Errors
///
/// [`SaddleError::Invalid`] when an image lies below `energy`, when a link
/// has both ends at `energy`, when a segment has no length, or when a mass
/// or `reduced_planck` is not positive. [`SaddleError::Shape`] and
/// [`SaddleError::NonFinite`] for inconsistent or non-finite input.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rginstanton::linear_potential_action;
/// // V = 2 x from the turning point at x = 0 to x = 3, in two links.
/// let positions = array![[0.0], [1.0], [3.0]];
/// let gradients = array![[2.0], [2.0], [2.0]];
/// let masses = array![1.0];
/// let exact = linear_potential_action(
///     positions.view(),
///     array![0.0, 2.0, 6.0].view(),
///     gradients.view(),
///     masses.view(),
///     0.0,
///     1.0,
/// )
/// .expect("every image is at or above the fixed energy");
/// // Integral of sqrt(4 x) over [0, 3].
/// assert!((exact.action - 4.0 * 3.0_f64.sqrt()).abs() < 1e-14);
/// ```
pub fn linear_potential_action(
    positions: ArrayView2<'_, f64>,
    energies: ArrayView1<'_, f64>,
    gradients: ArrayView2<'_, f64>,
    masses: ArrayView1<'_, f64>,
    energy: f64,
    reduced_planck: f64,
) -> Result<LinearPotentialAction, SaddleError> {
    validate_inputs(positions, energies, masses, energy, reduced_planck)?;
    if gradients.raw_dim() != positions.raw_dim() {
        return Err(SaddleError::Shape(
            "LI-NEB gradient shape must match positions".into(),
        ));
    }
    if !gradients.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB gradients"));
    }
    let metric = MassMetric::coordinates(masses, masses.len())?;
    let q = mass_scaled(&metric, positions)?;
    let root_mass = (0..masses.len())
        .map(|a| metric.square_root(a))
        .collect::<Result<Vec<_>, _>>()?;
    let mut gradient_q = gradients.to_owned();
    for mut row in gradient_q.rows_mut() {
        for c in 0..root_mass.len() {
            row[c] /= root_mass[c];
        }
    }
    let (action, traversal_time, mut gradient) =
        linear_potential_q(&segments(q.view())?, energies, gradient_q.view(), energy)?;
    for mut row in gradient.rows_mut() {
        for c in 0..root_mass.len() {
            row[c] *= root_mass[c] / reduced_planck;
        }
    }
    Ok(LinearPotentialAction {
        action: action / reduced_planck,
        traversal_time,
        gradient,
    })
}

/// Integrals over a link of unit length on which the potential is linear.
struct LinearLink {
    /// Integral of `sqrt(2 (V - E))`.
    momentum: f64,
    /// Integral of `1 / sqrt(2 (V - E))`.
    slowness: f64,
    /// Derivatives of `momentum` with respect to `V - E` at the two ends.
    slopes: [f64; 2],
}

/// The integrals of link `i`, whose ends lie `a` and `b` above the fixed
/// energy.
fn linear_link(i: usize, a: f64, b: f64) -> Result<LinearLink, SaddleError> {
    let third = std::f64::consts::SQRT_2 / 3.0;
    if a < 0.0 || b < 0.0 {
        return Err(SaddleError::Invalid(format!(
            "LI-NEB link {i} leaves the classically forbidden region"
        )));
    }
    let (p, r) = (a.sqrt(), b.sqrt());
    let scale = p.max(r);
    if scale.is_nan() || scale <= 0.0 {
        return Err(SaddleError::Invalid(format!(
            "LI-NEB link {i} has both ends at the fixed energy"
        )));
    }
    // Scaled by the larger root so neither the sum nor its square
    // underflows when one end is a turning point.
    let (x, y) = (p / scale, r / scale);
    let sum = x + y;
    Ok(LinearLink {
        momentum: 2.0 * third * scale * (x * x + x * y + y * y) / sum,
        slowness: std::f64::consts::SQRT_2 / (scale * sum),
        slopes: [
            third * (x + 2.0 * y) / (scale * sum * sum),
            third * (2.0 * x + y) / (scale * sum * sum),
        ],
    })
}

/// Action, traversal time and action gradient of a potential linear on each
/// of the `links`, all in the mass-scaled chart and without the factor
/// `1 / hbar`.
fn linear_potential_q(
    (unit, lengths): &(Array2<f64>, Array1<f64>),
    energies: ArrayView1<'_, f64>,
    gradient_q: ArrayView2<'_, f64>,
    energy: f64,
) -> Result<(f64, f64, Array2<f64>), SaddleError> {
    let mut action = 0.0;
    let mut traversal_time = 0.0;
    let mut gradient = Array2::<f64>::zeros(gradient_q.raw_dim());
    for i in 0..lengths.len() {
        let link = linear_link(i, energies[i] - energy, energies[i + 1] - energy)?;
        let length = lengths[i];
        action += length * link.momentum;
        traversal_time += length * link.slowness;
        for c in 0..unit.ncols() {
            let along = link.momentum * unit[[i, c]];
            gradient[[i, c]] += -along + length * link.slopes[0] * gradient_q[[i, c]];
            gradient[[i + 1, c]] += along + length * link.slopes[1] * gradient_q[[i + 1, c]];
        }
    }
    if !(action.is_finite() && traversal_time.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB linear-potential action"));
    }
    if !gradient.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite(
            "LI-NEB linear-potential action gradient",
        ));
    }
    Ok((action, traversal_time, gradient))
}

fn trapezoid_action(
    positions: ArrayView2<'_, f64>,
    metric: &MassMetric,
    xi: &Array1<f64>,
) -> Result<f64, SaddleError> {
    let q = mass_scaled(metric, positions)?;
    let (_, lengths) = segments(q.view())?;
    let mut action = 0.0;
    for i in 0..lengths.len() {
        action += 0.5 * (xi[i] + xi[i + 1]) * lengths[i];
    }
    if !action.is_finite() {
        return Err(SaddleError::NonFinite("LI-NEB abbreviated action"));
    }
    Ok(action)
}

/// Negative gradient of the trapezoidal action over the links, one row per
/// image, with zeros in those of the two end images.
fn action_force_q(
    (unit, lengths): &(Array2<f64>, Array1<f64>),
    xi: &Array1<f64>,
    force_q: ArrayView2<'_, f64>,
    reduced_planck: f64,
) -> Result<Array2<f64>, SaddleError> {
    if force_q.dim() != (unit.nrows() + 1, unit.ncols()) {
        return Err(SaddleError::Shape(
            "LI-NEB force shape must match positions".into(),
        ));
    }
    if !force_q.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB physical force"));
    }
    let mut force = Array2::zeros(force_q.raw_dim());
    for j in 1..unit.nrows() {
        // A row without weight has no potential term: its image lies below
        // the fixed energy.
        let response = if xi[j] > 0.0 {
            (lengths[j - 1] + lengths[j]) / (xi[j] * reduced_planck * reduced_planck)
        } else {
            0.0
        };
        let (ahead, behind) = (xi[j + 1] + xi[j], xi[j] + xi[j - 1]);
        Zip::from(force.row_mut(j))
            .and(force_q.row(j))
            .and(unit.row(j))
            .and(unit.row(j - 1))
            .for_each(|force, &physical, &next, &previous| {
                *force = 0.5 * (physical * response + (next * ahead - previous * behind));
            });
    }
    if !force.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB action force"));
    }
    Ok(force)
}

/// Negative gradient of [`fixed_energy_action`] with respect to the
/// physical coordinates.
///
/// The endpoint rows are zero because LI-NEB replaces their action
/// gradient by the endpoint spring and iso-energy restraint. The
/// endpoint weights still enter the interior rows through the two end
/// segments.
///
/// # Errors
///
/// The errors of [`fixed_energy_action`], and [`SaddleError::Shape`] or
/// [`SaddleError::NonFinite`] when `gradients` does not match.
pub fn fixed_energy_action_force(
    positions: ArrayView2<'_, f64>,
    energies: ArrayView1<'_, f64>,
    gradients: ArrayView2<'_, f64>,
    masses: ArrayView1<'_, f64>,
    energy: f64,
    reduced_planck: f64,
) -> Result<Array2<f64>, SaddleError> {
    validate_inputs(positions, energies, masses, energy, reduced_planck)?;
    if gradients.raw_dim() != positions.raw_dim() {
        return Err(SaddleError::Shape(
            "LI-NEB gradient shape must match positions".into(),
        ));
    }
    if !gradients.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB gradients"));
    }
    let metric = MassMetric::coordinates(masses, masses.len())?;
    let q = metric.weight_point_rows(positions)?;
    let force_q = metric.weight_force_rows(gradients)?;
    let xi = action_weights(
        energies,
        energy,
        reduced_planck,
        BelowEndpoint::Refuse,
        false,
    )?;
    let links = segments(q.view())?;
    let force = action_force_q(&links, &xi, force_q.view(), reduced_planck)?;
    metric.unweight_covector_rows(force.view())
}

/// Largest magnitude of `values`; NaN if any element is NaN.
///
/// `f64::max` drops a NaN operand, so a plain fold would hide a bad force.
fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0_f64, |maximum, value| {
        if maximum.is_nan() || value.is_nan() {
            f64::NAN
        } else {
            maximum.max(value.abs())
        }
    })
}

/// Unit tangent of Henkelman and Jónsson at an interior image.
///
/// When the neighbour energies are equal the weighted tangent points
/// along `forward + backward`, the secant from the previous image to the
/// next, scaled by the larger energy difference. On a plateau of three
/// equal energies that scale is zero, so the secant is used unscaled.
fn improved_tangent(
    previous: ArrayView1<'_, f64>,
    current: ArrayView1<'_, f64>,
    next: ArrayView1<'_, f64>,
    previous_energy: f64,
    current_energy: f64,
    next_energy: f64,
) -> Result<Array1<f64>, SaddleError> {
    let [backward, forward] = upwind_weights(previous_energy, current_energy, next_energy);
    let mut tangent = Array1::zeros(current.len());
    Zip::from(&mut tangent)
        .and(previous)
        .and(current)
        .and(next)
        .for_each(|tangent, &previous, &current, &next| {
            *tangent = (current - previous) * backward + (next - current) * forward;
        });
    normalize_tangent(tangent.view_mut())?;
    Ok(tangent)
}

/// Weights of the directions to the previous and to the next image in a
/// tangent. The one towards higher energy counts alone on a slope, both by the
/// energy differences at an extremum, and both alike between neighbours of the
/// same energy.
fn upwind_weights(previous: f64, current: f64, next: f64) -> [f64; 2] {
    use std::cmp::Ordering::{Greater, Less};
    if next > current && current > previous {
        return [0.0, 1.0];
    }
    if next < current && current < previous {
        return [1.0, 0.0];
    }
    let (behind, ahead) = ((previous - current).abs(), (next - current).abs());
    let (small, large) = (behind.min(ahead), behind.max(ahead));
    match next.partial_cmp(&previous) {
        Some(Greater) => [small, large],
        Some(Less) => [large, small],
        _ => [1.0, 1.0],
    }
}

/// Scales `tangent` to unit length.
fn normalize_tangent(mut tangent: ArrayViewMut1<'_, f64>) -> Result<(), SaddleError> {
    let length = norm(tangent.view());
    if !(length.is_finite() && length > 0.0) {
        return Err(SaddleError::Invalid(
            "LI-NEB tangent has no direction: the neighbouring images coincide".into(),
        ));
    }
    tangent /= length;
    Ok(())
}

/// Forces of `config` on the images `q` with the surface values of `band`.
fn evaluate(
    config: &LineNebConfig,
    metric: &MassMetric,
    q: ArrayView2<'_, f64>,
    band: &MeasuredBand,
    step: usize,
) -> Result<LineNebEvaluation, SaddleError> {
    let last = q.nrows() - 1;
    let energies = band.energies.view();
    let smoothed = config.rule.smoothed();
    let below = match config.endpoint_below_energy {
        EndpointBelowEnergy::Restrained => BelowEndpoint::Restrained,
        EndpointBelowEnergy::Strict => BelowEndpoint::Strict { step },
    };
    let xi = action_weights(
        energies,
        config.energy,
        config.reduced_planck,
        below,
        smoothed.is_some(),
    )?;
    let force_q = metric.weight_force_rows(band.gradients.view())?;
    let links = segments(q)?;
    let (action, action_force) = match config.action {
        LineNebAction::MomentumTrapezoid => {
            let mut driving = force_q.clone();
            if let Some(controls) = smoothed {
                for j in (1..last).filter(|&j| energies[j] - config.energy < controls.gap_cutoff) {
                    driving.row_mut(j).fill(0.0);
                }
            }
            (
                trapezoid_action(band.positions.view(), metric, &xi)?,
                action_force_q(&links, &xi, driving.view(), config.reduced_planck)?,
            )
        }
        LineNebAction::LinearPotential => {
            // The restraint holds the two end images at the fixed energy;
            // the action reads them as the turning points they converge to.
            let mut contour = band.energies.clone();
            contour[0] = config.energy;
            contour[last] = config.energy;
            let gradient_q = force_q.mapv(|v: f64| -v);
            let (action, _, gradient) =
                linear_potential_q(&links, contour.view(), gradient_q.view(), config.energy)?;
            let mut action_force = gradient.mapv(|v: f64| -v / config.reduced_planck);
            action_force.row_mut(0).fill(0.0);
            action_force.row_mut(last).fill(0.0);
            (action / config.reduced_planck, action_force)
        }
    };
    let (unit, lengths) = links;
    let tangents = config.rule.tangents(q, energies, unit.view())?;
    let averaged = smoothed.map(|_| average_sizes(&action_force));
    let spring_k = match config.rule {
        LineNebRule::EqualArc => 0.0,
        LineNebRule::Nudged | LineNebRule::Smoothed(_) => config.spring_k,
    };
    let mut force = Array2::zeros(q.raw_dim());
    let mut search_force = Array2::zeros(q.raw_dim());
    let mut max_interior_perpendicular = 0.0_f64;
    let mut max_interior_spring = 0.0_f64;
    let mut transverse_force_sum = 0.0;
    let mut driven = Array1::zeros(q.ncols());

    for j in 1..last {
        let tangent = tangents.row(j);
        normal_part(action_force.row(j), tangent, driven.view_mut());
        max_interior_perpendicular =
            max_abs(driven.iter().copied().chain([max_interior_perpendicular]));
        transverse_force_sum += norm(driven.view());
        if let Some(averaged) = &averaged {
            normal_part(averaged.row(j), tangent, driven.view_mut());
        }
        let stretch = spring_k * (lengths[j] - lengths[j - 1]);
        max_interior_spring = max_abs(
            tangent
                .iter()
                .map(|t| stretch * t)
                .chain([max_interior_spring]),
        );
        let scale = if config.geometric_scaling {
            if xi[j] <= 0.0 {
                return Err(SaddleError::Invalid(format!(
                    "LI-NEB geometric scaling needs interior image {j} above the fixed energy"
                )));
            }
            config.reduced_planck.powi(2) * xi[j] / (0.5 * (lengths[j - 1] + lengths[j]))
        } else {
            1.0
        };
        Zip::from(search_force.row_mut(j))
            .and(force.row_mut(j))
            .and(&driven)
            .and(tangent)
            .for_each(|search, force, &driven, &tangent| {
                let spring = stretch * tangent;
                *search = scale * driven + spring;
                *force = driven + spring;
            });
    }

    let last_kappa = config.endpoint_kappa_last.unwrap_or(config.endpoint_kappa);
    let mut endpoint_energy_error = 0.0_f64;
    let mut enters_barrier = true;
    for (endpoint, neighbour, kappa) in
        [(0, 1, config.endpoint_kappa), (last, last - 1, last_kappa)]
    {
        let mut force_hat = force_q.row(endpoint).to_owned();
        let force_norm = norm(force_hat.view());
        if !(force_norm.is_finite() && force_norm > 0.0) {
            return Err(SaddleError::Invalid(format!(
                "LI-NEB endpoint {endpoint} needs a nonzero physical force"
            )));
        }
        force_hat /= force_norm;
        let mut pull = &q.row(neighbour) - &q.row(endpoint);
        enters_barrier &= pull.dot(&force_hat) < 0.0;
        let strength = match &averaged {
            Some(averaged) => norm(averaged.row(neighbour)) / norm(pull.view()),
            None => config.spring_k,
        };
        pull *= strength;
        let excess = energies[endpoint] - config.energy;
        endpoint_energy_error = endpoint_energy_error.max(excess.abs());
        let mut row = force.row_mut(endpoint);
        normal_part(pull.view(), force_hat.view(), row.view_mut());
        row.scaled_add(kappa * excess, &force_hat);
        search_force.row_mut(endpoint).assign(&row);
    }

    if !force.iter().chain(&search_force).all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB optimization force"));
    }
    let max_endpoint_optimized =
        max_abs(force.row(0).iter().chain(force.row(last).iter()).copied());
    Ok(LineNebEvaluation {
        action,
        action_force,
        force,
        search_force,
        max_interior_perpendicular,
        max_interior_spring,
        max_endpoint_optimized,
        transverse_force_sum,
        endpoint_energy_error,
        enters_barrier,
    })
}

/// Whether two neighbouring links differ by more than a tenth of the mean
/// link.
fn uneven(q: ArrayView2<'_, f64>) -> Result<bool, SaddleError> {
    let (_, lengths) = segments(q)?;
    let bound = 0.1 * lengths.sum() / lengths.len() as f64;
    Ok((1..lengths.len()).any(|i| (lengths[i] - lengths[i - 1]).abs() > bound))
}

/// Places the images at equal lengths of the polyline through them. Returns
/// whether one of them moved by more than rounding error.
///
/// A pass cuts the corners of the polyline, which leaves the new links uneven
/// by a small part of what the pass corrected, so it is repeated until nothing
/// moves.
fn space_evenly(q: &mut Array2<f64>) -> Result<bool, SaddleError> {
    // The correction halves with each pass where the path turns by a right
    // angle and falls faster on any smoother one.
    const PASSES: usize = 1000;
    let largest = |rows: &Array2<f64>| max_abs(rows.rows().into_iter().map(norm));
    for pass in 0..PASSES {
        let before = q.clone();
        reparametrize(q, None, None, Reparametrization::Linear);
        let resolution = 64.0 * f64::EPSILON * largest(&before);
        if largest(&(&*q - &before)) <= resolution {
            return Ok(pass > 0);
        }
    }
    Err(SaddleError::Stalled(
        "LI-NEB string folds back on itself and cannot be spaced evenly".into(),
    ))
}

fn one_surface(
    surface: &impl BandSurface,
    position: ArrayView1<'_, f64>,
) -> Result<(f64, Array1<f64>), SaddleError> {
    let positions = position.insert_axis(ndarray::Axis(0));
    let mut energies = Array1::zeros(1);
    let mut gradients = Array2::zeros((1, position.len()));
    checked::eval_band(surface, positions, &mut energies, &mut gradients)?;
    if !energies[0].is_finite() || !gradients.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("MEP seed surface"));
    }
    Ok((energies[0], gradients.row(0).to_owned()))
}

/// Opening step as a fraction of a path length.
///
/// The fraction is `sqrt(f64::EPSILON)`, which is dimensionless, so the
/// step has the unit of `length_scale`. A uniform change of length unit
/// scales the step with the coordinates. The value is fixed for a given
/// length scale. The length scale is a distance along the path, never a
/// coordinate, so a translation of the path leaves the step unchanged.
fn opening_step(length_scale: f64) -> Result<f64, SaddleError> {
    if !(length_scale.is_finite() && length_scale > 0.0) {
        return Err(SaddleError::Invalid(
            "MEP opening step needs a positive finite length scale".into(),
        ));
    }
    let step = length_scale * f64::EPSILON.sqrt();
    if !(step.is_finite() && step > 0.0) {
        return Err(SaddleError::NonFinite("MEP opening step"));
    }
    Ok(step)
}

fn charge(budget: &mut usize) -> Result<(), SaddleError> {
    if *budget == 0 {
        return Err(SaddleError::Invalid(
            "work budget exhausted: MEP energy slice used its surface-call budget".into(),
        ));
    }
    *budget -= 1;
    Ok(())
}

/// Fraction of the first energy drop that sets the length scale of a branch.
const SCALE_DROP_FRACTION: f64 = 0.1;

/// Distance along `direction` from `start_q` at which the energy has fallen
/// to `level`, or at which it rises again when that comes first.
///
/// The distance is the length scale of a branch: it is measured on the
/// surface, so it has the unit of the coordinates and does not depend on
/// where the path sits. The search brackets it from a trial of 1 by doubling
/// or halving, then bisects to a relative width of `sqrt(f64::EPSILON)`. The
/// level is a small fraction of the first energy drop, so the crossing lies
/// close to the saddle. In a valley that bends away from the mode the line
/// can turn up before it reaches the level.
fn level_distance(
    surface: &impl BandSurface,
    start_q: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    metric: &MassMetric,
    level: f64,
    budget: &mut usize,
) -> Result<f64, SaddleError> {
    let mut reached = |distance: f64| -> Result<bool, SaddleError> {
        let trial_q = start_q.to_owned() + distance * &direction;
        let (energy, force) = energy_and_force(surface, trial_q.view(), metric, budget)?;
        Ok(energy <= level || force.dot(&direction) < 0.0)
    };
    let mut lower;
    let mut upper = 1.0;
    if reached(upper)? {
        loop {
            let trial = 0.5 * upper;
            if trial < f64::MIN_POSITIVE {
                return Err(SaddleError::Invalid(
                    "MEP length scale found no energy above the first level at the saddle, \
                     or none that falls along the mode"
                        .into(),
                ));
            }
            if !reached(trial)? {
                lower = trial;
                break;
            }
            upper = trial;
        }
    } else {
        loop {
            lower = upper;
            upper += upper;
            if !upper.is_finite() {
                return Err(SaddleError::Invalid(
                    "MEP length scale did not reach the first energy level".into(),
                ));
            }
            if reached(upper)? {
                break;
            }
        }
    }
    while upper - lower > f64::EPSILON.sqrt() * upper {
        let middle = lower + 0.5 * (upper - lower);
        if reached(middle)? {
            upper = middle;
        } else {
            lower = middle;
        }
    }
    Ok(upper)
}

/// Energy and mass-scaled force at `q`, charged as one surface call.
fn energy_and_force(
    surface: &impl BandSurface,
    q: ArrayView1<'_, f64>,
    metric: &MassMetric,
    budget: &mut usize,
) -> Result<(f64, Array1<f64>), SaddleError> {
    let position = metric.unweight_point(MetricPoint::new(q))?;
    charge(budget)?;
    let (energy, gradient) = one_surface(surface, position.view())?;
    let force = metric.weight_covector(MetricCovector::new((-gradient).view()))?;
    Ok((energy, force))
}

/// Evaluations [`brent`] may use for one crossing. The bracket is no wider
/// than twice the image spacing, and a smooth surface needs about ten.
const CROSSING_LIMIT: usize = 100;

/// Descend from `q` along the mass-scaled force to the energy `target`.
///
/// Each line starts along the force at its first point. Its first step is the
/// one a straight slope needs to reach the target, and at most `spacing`, the
/// distance of the last two images. The step doubles until the energy is at the
/// target or rises again. In a curved valley the lowest point of a line can lie
/// above the target. The descent then goes on along the force at a point before
/// the rise, so no step runs out of the valley. The crossing is the root
/// [`brent`] finds to rounding error, and the last point whose energy is not below
/// the target is returned. A start below the target is an error.
fn energy_slice(
    surface: &impl BandSurface,
    q: ArrayView1<'_, f64>,
    metric: &MassMetric,
    target: f64,
    spacing: f64,
    budget: &mut usize,
) -> Result<Array1<f64>, SaddleError> {
    let mut at = |q: ArrayView1<'_, f64>| energy_and_force(surface, q, metric, budget);
    let stationary = || {
        SaddleError::Invalid("MEP energy slice reached a stationary point above its target".into())
    };
    let shortest = opening_step(spacing)?;
    let mut start = q.to_owned();
    let (mut energy, mut force) = at(start.view())?;
    if energy < target {
        return Err(SaddleError::Invalid(
            "MEP energy slice starts below its target energy".into(),
        ));
    }
    while energy > target {
        let slope = norm(force.view());
        if slope <= 0.0 || slope.is_nan() {
            return Err(stationary());
        }
        let direction = &force / slope;
        let mut falling = 0.0;
        let mut rising = f64::INFINITY;
        let mut step = ((energy - target) / slope).clamp(shortest, spacing);
        let crossed = loop {
            let (trial_energy, trial_force) = at((&start + step * &direction).view())?;
            if trial_energy <= target {
                break Some((step, trial_energy));
            }
            if trial_force.dot(&direction) < 0.0 || trial_energy > energy {
                rising = step;
                step *= 0.5;
                if falling > 0.0 {
                    break None;
                }
                if step < shortest {
                    return Err(stationary());
                }
                continue;
            }
            (energy, force) = (trial_energy, trial_force);
            falling = step;
            step += step;
            if step >= rising {
                break None;
            }
            if !step.is_finite() {
                return Err(SaddleError::Invalid(
                    "MEP energy slice did not cross its target energy".into(),
                ));
            }
        };
        let Some((past, energy_past)) = crossed else {
            start = start + falling * direction;
            continue;
        };
        let ends = [(falling, energy), (past, energy_past)];
        let mut above = falling;
        let crossing = brent(
            |step| {
                let energy = match ends.iter().find(|end| end.0 == step) {
                    Some(end) => end.1,
                    None => at((&start + step * &direction).view())?.0,
                };
                if energy >= target {
                    above = step;
                }
                Ok(energy - target)
            },
            falling,
            past,
            4.0 * f64::EPSILON,
            0.0,
            CROSSING_LIMIT,
        );
        return match crossing {
            Ok(_) => Ok(start + above * direction),
            Err(RootError::Evaluator(error)) => Err(error),
            Err(error) => Err(SaddleError::Invalid(format!("MEP energy slice: {error}"))),
        };
    }
    Ok(start)
}

/// Scalar controls for [`fixed_energy_mep_seed`].
///
/// Start from [`FixedEnergySeed::default`] and set both energies with
/// [`FixedEnergySeed::with_saddle_energy`] and
/// [`FixedEnergySeed::with_target_energy`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FixedEnergySeed {
    /// Energy at the index-one saddle.
    pub saddle_energy: f64,
    /// Energy both branches descend to.
    pub target_energy: f64,
    /// Images on the joined path, including both ends. At least 3.
    pub images: usize,
    /// Surface calls available to every slice on both branches.
    pub max_evaluations: usize,
}

impl Default for FixedEnergySeed {
    /// Nine images and a budget of 10,000 surface calls. Both energies
    /// are 0, which [`fixed_energy_mep_seed`] refuses: the target must lie
    /// below the saddle, and the caller sets both.
    fn default() -> Self {
        Self {
            saddle_energy: 0.0,
            target_energy: 0.0,
            images: 9,
            max_evaluations: 10_000,
        }
    }
}

with_setters!(FixedEnergySeed {
    with_saddle_energy => saddle_energy: val f64,
    with_target_energy => target_energy: val f64,
    with_images => images: val usize,
    with_max_evaluations => max_evaluations: val usize,
});

/// Energy-sliced steepest-descent seed from an index-one saddle.
///
/// Each branch follows the mass-scaled force from the unstable mode and
/// locates equal energy drops by bracketing. When the energy along a line
/// rises again above the next level, the branch turns to the force at the
/// last point before the rise, so it stays in a valley that bends. Both
/// branches are then resampled to [`FixedEnergySeed::images`] equal
/// arc-length positions. The requested image count sets the energy
/// resolution. [`FixedEnergySeed::max_evaluations`] is the surface-call
/// budget for every slice on both branches.
///
/// The opening displacement off the saddle is `sqrt(f64::EPSILON)` times the
/// distance from the saddle, along the mode of that branch, at which the
/// energy has fallen by a tenth of the first energy drop or rises again. The
/// first step of a slice is the one a straight slope needs to reach its level,
/// and at most the distance between the last two images already placed on its
/// branch. Both are measured on the surface in mass-scaled coordinates, so a
/// translation of the saddle and the surface together leaves the seed
/// unchanged, and a uniform change of length unit scales the steps with the
/// coordinates. The seed is fixed for a given saddle, mode, masses, and
/// [`FixedEnergySeed`].
///
/// # Errors
///
/// [`SaddleError::Invalid`] when the input is inconsistent, when the energy
/// does not fall along the mode, when a slice meets a stationary point or
/// never crosses its level, and, with a message that starts `work budget
/// exhausted`, when the budget is used up. [`SaddleError::NonFinite`] when
/// the surface returns a non-finite value, and the errors of
/// [`BandSurface::eval`].
pub fn fixed_energy_mep_seed(
    surface: &impl BandSurface,
    saddle: ArrayView1<'_, f64>,
    mode: ArrayView1<'_, f64>,
    masses: ArrayView1<'_, f64>,
    seed: FixedEnergySeed,
) -> Result<Array2<f64>, SaddleError> {
    if seed.images < 3
        || saddle.len() != mode.len()
        || saddle.len() != masses.len()
        || !masses.iter().all(|mass| mass.is_finite() && *mass > 0.0)
        || !(seed.saddle_energy.is_finite()
            && seed.target_energy.is_finite()
            && seed.target_energy < seed.saddle_energy)
    {
        return Err(SaddleError::Invalid(
            "fixed-energy MEP seed input is inconsistent".into(),
        ));
    }
    let metric = MassMetric::coordinates(masses, masses.len())?;
    let saddle_q = metric.weight_point(MetricPoint::new(saddle))?;
    let mode_q = metric.weight_tangent(MetricTangent::new(mode))?;
    let mode_norm = norm(mode_q.view());
    if mode_norm <= 0.0 || mode_norm.is_nan() {
        return Err(SaddleError::Invalid(
            "fixed-energy MEP seed mode must be nonzero".into(),
        ));
    }
    let direction = mode_q / mode_norm;
    if !saddle_q.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("MEP coordinate"));
    }
    let first_drop = (seed.saddle_energy - seed.target_energy) / (seed.images - 1) as f64;
    let scale_level = seed.saddle_energy - SCALE_DROP_FRACTION * first_drop;
    let mut budget = seed.max_evaluations;
    let mut branches = Vec::with_capacity(2);
    for sign in [-1.0, 1.0] {
        let branch_direction = sign * &direction;
        let scale = level_distance(
            surface,
            saddle_q.view(),
            branch_direction.view(),
            &metric,
            scale_level,
            &mut budget,
        )?;
        let mut spacing = scale;
        let mut branch = Vec::with_capacity(seed.images);
        branch.push(saddle_q.clone());
        let mut q = &saddle_q + opening_step(scale)? * &branch_direction;
        for slice in 1..seed.images {
            let fraction = slice as f64 / (seed.images - 1) as f64;
            let level = seed.saddle_energy + fraction * (seed.target_energy - seed.saddle_energy);
            let next = energy_slice(surface, q.view(), &metric, level, spacing, &mut budget)?;
            let step = &next - &branch[slice - 1];
            let moved = norm(step.view());
            if moved > 0.0 {
                spacing = moved;
            }
            q = next;
            branch.push(q.clone());
        }
        branches.push(branch);
    }
    branches[0].reverse();
    let mut joined = branches.remove(0);
    joined.extend(branches.remove(0).into_iter().skip(1));
    let mut arc = vec![0.0; joined.len()];
    for i in 1..joined.len() {
        let segment = &joined[i] - &joined[i - 1];
        arc[i] = arc[i - 1] + norm(segment.view());
    }
    let total = *arc
        .last()
        .ok_or_else(|| SaddleError::Shape("empty MEP seed".into()))?;
    if !(total > 0.0 && total.is_finite()) {
        return Err(SaddleError::Invalid(
            "fixed-energy MEP seed has zero arc length".into(),
        ));
    }
    let mut result_q = Array2::zeros((seed.images, saddle.len()));
    for image in 0..seed.images {
        let wanted = total * image as f64 / (seed.images - 1) as f64;
        let right = arc
            .partition_point(|value| *value < wanted)
            .min(arc.len() - 1);
        if right == 0 {
            result_q.row_mut(image).assign(&joined[0]);
        } else {
            let left = right - 1;
            let fraction = (wanted - arc[left]) / (arc[right] - arc[left]);
            result_q
                .row_mut(image)
                .assign(&(&joined[left] + fraction * (&joined[right] - &joined[left])));
        }
    }
    metric.unweight_point_rows(result_q.view())
}

/// Fixed-image-count LI-NEB session using rgmin's global eOn
/// quick-min velocity projection with a fixed time step.
pub struct LineNebSession {
    config: LineNebConfig,
    /// `config` with the constants its schedule has set last.
    active: LineNebConfig,
    metric: MassMetric,
    q: Array2<f64>,
    /// Surface values at `q` from the step that placed it.
    held: Option<MeasuredBand>,
    solver: Solver,
    iteration: usize,
    endpoint_violation: Option<LineNebEndpointViolation>,
}

/// A band on which a step may end.
struct Placed {
    q: Array2<f64>,
    band: MeasuredBand,
    evaluation: LineNebEvaluation,
    /// Whether the images are not where the solver put them.
    moved: bool,
}

impl LineNebSession {
    /// Build a session on `positions` in physical coordinates.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] or [`SaddleError::Invalid`] when the images,
    /// masses, or controls are not a fixed-energy band.
    /// [`SaddleError::NonFinite`] when a position or mass is not finite.
    pub fn new(config: LineNebConfig, positions: Array2<f64>) -> Result<Self, SaddleError> {
        let energies = Array1::zeros(positions.nrows());
        let (metric, q) = config.chart(positions.view(), energies.view())?;
        let dim = q.len();
        let mut solver = Solver::new(
            Method::QuickMin,
            Control::default()
                .with_maxiter(usize::MAX)
                .with_gtol(0.0)
                .with_istep(config.time_step)
                .with_maxmove(None),
            dim,
        );
        solver.set_quickmin_options(rgmin::QuickMinOptions::eon());
        solver.set_atom_maxmove(0.0);
        Ok(Self {
            active: config.clone(),
            config,
            metric,
            q,
            held: None,
            solver,
            iteration: 0,
            endpoint_violation: None,
        })
    }

    /// Put the images of `band` in place of those of the last step and keep
    /// the velocity. The values of `band` are those of the surface.
    fn resume(&mut self, band: &MeasuredBand) -> Result<(), SaddleError> {
        self.q = self.metric.weight_point_rows(band.positions.view())?;
        self.held = Some(band.clone());
        self.solver.forget_evaluation();
        Ok(())
    }

    /// Current physical positions, including the movable endpoints.
    pub fn positions(&self) -> Array2<f64> {
        self.metric
            .unweight_point_rows(self.q.view())
            .unwrap_or_else(|_| self.q.clone())
    }

    /// Controls this session was built with. Unset masses stay `None`;
    /// the session uses unit masses for them.
    pub fn config(&self) -> &LineNebConfig {
        &self.config
    }

    /// Steps completed so far.
    pub fn iteration(&self) -> usize {
        self.iteration
    }

    /// Strict-endpoint record from the latest [`Self::step`], when that
    /// step stopped because an endpoint was below the fixed energy.
    #[must_use]
    pub fn endpoint_violation(&self) -> Option<LineNebEndpointViolation> {
        self.endpoint_violation
    }

    /// Evaluate through [`BandSurface`] and take one global projected
    /// quick-min step. The host owns every call and its force budget.
    ///
    /// A string that has become uneven is spaced again before it is
    /// evaluated, and [`InteriorRestoration`] may then move interior images.
    /// Either restarts the quick-min velocity. The surface receives any number
    /// of rows up to the number of images.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when [`EndpointBelowEnergy::Strict`] finds
    /// an endpoint below the fixed energy. The message names that endpoint
    /// (`first` or `last`), `V - E`, and this one-based step.
    /// [`Self::endpoint_violation`] returns the same record, and the
    /// session iteration does not advance. A retry starts at the stored band
    /// with the quick-min velocity reset. [`SaddleError::Invalid`] too when
    /// an interior image leaves the barrier and stays outside, and when the
    /// band meets the force tolerance but its forces do not match its
    /// energies, for example because their units differ. When the fitted force
    /// scale is positive and only one to three images sit in the upper half of
    /// its barrier, the error also says that the band needs more images. Also
    /// [`SaddleError::Shape`], [`SaddleError::NonFinite`],
    /// [`SaddleError::Solver`], and the errors of [`BandSurface::eval`].
    pub fn step<S: BandSurface>(&mut self, surface: &S) -> Result<LineNebReport, SaddleError> {
        self.checked_step(surface, refuse_wrong_band_forces)
    }

    /// [`Self::step`] with `check` in place of the comparison of the forces
    /// with the energies of a converged band.
    fn checked_step<S: BandSurface>(
        &mut self,
        surface: &S,
        check: fn(&MeasuredBand) -> Result<(), SaddleError>,
    ) -> Result<LineNebReport, SaddleError> {
        self.endpoint_violation = None;
        let step = self
            .iteration
            .checked_add(1)
            .ok_or_else(|| SaddleError::Solver("LI-NEB iteration counter overflow".into()))?;
        let result = self.advance(surface, step, check);
        if let Err(error) = &result {
            self.solver.forget();
            self.held = None;
            self.endpoint_violation = LineNebEndpointViolation::from_error(error);
        }
        result
    }

    fn advance<S: BandSurface>(
        &mut self,
        surface: &S,
        step: usize,
        check: fn(&MeasuredBand) -> Result<(), SaddleError>,
    ) -> Result<LineNebReport, SaddleError> {
        let rows = AtomicUsize::new(0);
        let measure = |q: ArrayView2<'_, f64>| -> Result<MeasuredBand, SaddleError> {
            rows.fetch_add(q.nrows(), Ordering::Relaxed);
            MeasuredBand::measure(surface, self.metric.unweight_point_rows(q)?)
        };
        let held = match self.held.take() {
            Some(band) => band,
            None => measure(self.q.view())?,
        };
        if self.config.rule.updates_constants(self.iteration) {
            self.active = self
                .config
                .with_schedule(&self.metric, self.q.view(), &held, step)?;
            self.solver.forget_evaluation();
        }
        let (active, metric, start) = (&self.active, &self.metric, &self.q);
        let string = active.rule == LineNebRule::EqualArc;
        let settle = |mut q: Array2<f64>, mut moved: bool| -> Result<Placed, SaddleError> {
            let mut band = measure(q.view())?;
            if let InteriorBelowEnergy::Restore(controls) = &active.interior_below_energy {
                let energies = held.energies.view();
                let restored =
                    controls.restore(surface, metric, active.energy, energies, &mut band)?;
                if restored.calls > 0 {
                    rows.fetch_add(restored.rows, Ordering::Relaxed);
                    q = metric.weight_point_rows(band.positions.view())?;
                    moved = true;
                }
            }
            let evaluation = evaluate(active, metric, q.view(), &band, step)?;
            Ok(Placed {
                q,
                band,
                evaluation,
                moved,
            })
        };
        let place = |flat: ArrayView1<'_, f64>| -> Result<Placed, SaddleError> {
            let mut q = flat
                .to_owned()
                .into_shape_with_order(start.raw_dim())
                .map_err(|err| SaddleError::Shape(err.to_string()))?;
            if q == *start {
                let evaluation = evaluate(active, metric, q.view(), &held, step)?;
                return Ok(Placed {
                    q,
                    band: held.clone(),
                    evaluation,
                    moved: false,
                });
            }
            if !q.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("LI-NEB step"));
            }
            let moved = string && uneven(q.view())? && space_evenly(&mut q)?;
            settle(q, moved)
        };
        /// Images the solver asked for, and the band that answered.
        type Answered = (Array1<f64>, Placed);
        // The latest answer, or the first failure.
        let latest: Mutex<Result<Option<Answered>, SaddleError>> = Mutex::new(Ok(None));
        let oracle = Oracle::unbounded(start.len(), |flat: ArrayView1<'_, f64>| {
            let placed = place(flat);
            let answer = match &placed {
                Ok(placed) => {
                    let force = &placed.evaluation.search_force;
                    (
                        placed.evaluation.action,
                        -Array1::from_iter(force.iter().copied()),
                    )
                }
                Err(_) => (f64::INFINITY, Array1::zeros(flat.len())),
            };
            let mut latest = latest.lock().unwrap_or_else(PoisonError::into_inner);
            if latest.is_ok() {
                *latest = placed.map(|placed| Some((flat.to_owned(), placed)));
            }
            answer
        });
        let mut flat = Array1::from_iter(start.iter().copied());
        let stepped = self.solver.step(&oracle, &mut flat);
        drop(oracle);
        let latest = latest
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)?;
        stepped.map_err(|err| SaddleError::Solver(err.to_string()))?;
        let mut placed = match latest {
            Some((asked, placed)) if asked == flat => placed,
            _ => place(flat.view())?,
        };
        let mut converged = active.accepts(&placed.evaluation);
        if converged && string {
            let mut q = placed.q.clone();
            if space_evenly(&mut q)? {
                placed = settle(q, true)?;
                converged = active.accepts(&placed.evaluation);
            }
        }
        if converged {
            check(&placed.band)?;
        }
        if placed.moved {
            self.solver.forget();
        }
        self.q = placed.q;
        self.held = Some(placed.band);
        self.iteration = step;
        let forces = placed.evaluation;
        Ok(LineNebReport {
            status: if converged {
                LineNebStatus::Converged
            } else {
                LineNebStatus::Running
            },
            max_interior_perpendicular: forces.max_interior_perpendicular,
            max_interior_spring: forces.max_interior_spring,
            max_endpoint_optimized: forces.max_endpoint_optimized,
            action: forces.action,
            transverse_force_sum: forces.transverse_force_sum,
            endpoint_energy_error: forces.endpoint_energy_error,
            enters_barrier: forces.enters_barrier,
            iteration: self.iteration,
            surface_rows: rows.load(Ordering::Relaxed),
        })
    }
}

#[cfg(test)]
mod endpoint_violation_tests {
    use super::LineNebEndpointViolation;
    use crate::SaddleError;

    #[test]
    fn the_message_round_trips_the_signed_difference() {
        for (endpoint, energy_difference, step) in [
            ("first", -0.05640000000000003_f64, 1_usize),
            ("last", -1.0e-20, 2),
            ("first", (1.2_f64 * 1.2 - 1.0).powi(2) - 0.25, 7),
        ] {
            let violation = LineNebEndpointViolation {
                endpoint,
                energy_difference,
                step,
            };
            let err = violation.to_error();
            let SaddleError::Invalid(message) = &err else {
                panic!("strict endpoint is an invalid parameter: {err:?}");
            };
            assert!(message.starts_with(&format!(
                "LI-NEB {endpoint} endpoint lies below the fixed energy at step {step}:"
            )));
            let recovered = LineNebEndpointViolation::from_error(&err).expect("message parses");
            assert_eq!(recovered.endpoint, endpoint);
            assert_eq!(recovered.step, step);
            assert_eq!(
                recovered.energy_difference.to_bits(),
                energy_difference.to_bits()
            );
        }
        let refused = SaddleError::Invalid("LI-NEB endpoint 0 lies below the fixed energy".into());
        assert!(LineNebEndpointViolation::from_error(&refused).is_none());
    }
}

#[cfg(test)]
mod string_tests {
    use super::space_evenly;
    use ndarray::array;

    #[test]
    fn the_spacing_does_not_depend_on_the_unit_of_length() {
        let band = array![[0.0, 0.0], [0.7, 0.4], [1.0, 1.3], [2.0, 1.5], [3.0, 1.0]];
        let mut spaced = band.clone();
        assert!(space_evenly(&mut spaced).unwrap());
        for unit in [2.0_f64.powi(-80), 2.0_f64.powi(80)] {
            let mut scaled = &band * unit;
            assert!(space_evenly(&mut scaled).unwrap(), "{unit:e}");
            assert_eq!(scaled, &spaced * unit, "{unit:e}");
        }
    }
}

#[cfg(test)]
mod max_abs_tests {
    use super::max_abs;

    #[test]
    fn max_abs_takes_the_largest_magnitude() {
        assert_eq!(max_abs([1.0, -3.0, 2.0].into_iter()), 3.0);
        assert_eq!(max_abs(std::iter::empty()), 0.0);
    }

    #[test]
    fn max_abs_propagates_nan_from_any_position() {
        assert!(max_abs([f64::NAN, 1.0].into_iter()).is_nan());
        assert!(max_abs([1.0, f64::NAN, 2.0].into_iter()).is_nan());
        assert!(max_abs([1.0, 2.0, f64::NAN].into_iter()).is_nan());
    }
}

#[cfg(test)]
mod tangent_tests {
    use ndarray::array;

    use super::improved_tangent;

    #[test]
    fn a_plateau_takes_the_normalized_secant() {
        let previous = array![0.0, 0.0];
        let current = array![1.0, 3.0];
        let next = array![3.0, 4.0];
        let tangent =
            improved_tangent(previous.view(), current.view(), next.view(), 2.5, 2.5, 2.5).unwrap();
        assert_eq!(tangent, array![0.6, 0.8]);
    }

    #[test]
    fn equal_neighbours_point_along_the_secant() {
        let previous = array![0.0, 0.0];
        let current = array![1.0, 3.0];
        let next = array![3.0, 4.0];
        let tangent =
            improved_tangent(previous.view(), current.view(), next.view(), 1.0, 2.5, 1.0).unwrap();
        assert_eq!(tangent, array![0.6, 0.8]);
    }

    #[test]
    fn coincident_neighbours_have_no_tangent() {
        let previous = array![0.0, 0.0];
        let current = array![1.0, 3.0];
        let tangent = improved_tangent(
            previous.view(),
            current.view(),
            previous.view(),
            2.5,
            2.5,
            2.5,
        );
        assert!(tangent.is_err());
    }
}

#[cfg(test)]
mod opening_step_tests {
    use super::opening_step;

    #[test]
    fn the_opening_step_scales_linearly_with_length() {
        let unit = opening_step(1.0).unwrap();
        let scaled = opening_step(8.0).unwrap();
        assert_eq!(unit, f64::EPSILON.sqrt());
        assert_eq!(scaled, unit * 8.0);
        assert!(opening_step(0.0).is_err());
        assert!(opening_step(f64::NAN).is_err());
        assert!(opening_step(f64::INFINITY).is_err());
    }
}

#[cfg(test)]
mod level_distance_tests {
    use super::level_distance;
    use crate::MassMetric;
    use crate::{BandSurface, SaddleError};
    use ndarray::{Array1, Array2, ArrayView2, array};

    struct Cup {
        offset: f64,
        width: f64,
    }

    impl BandSurface for Cup {
        fn eval(
            &self,
            positions: ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                let x = (row[0] - self.offset) / self.width;
                energies[i] = 1.0 - x * x;
                gradients[(i, 0)] = -2.0 * x / self.width;
            }
            Ok(())
        }
    }

    fn distance(offset: f64, width: f64, level: f64) -> f64 {
        let mut budget = 10_000;
        level_distance(
            &Cup { offset, width },
            array![offset].view(),
            array![1.0].view(),
            &MassMetric::unit(1).unwrap(),
            level,
            &mut budget,
        )
        .unwrap()
    }

    #[test]
    fn the_level_distance_ignores_translation_and_follows_length() {
        let exact = 0.5_f64.sqrt();
        let tolerance = 4.0 * f64::EPSILON.sqrt();
        for width in [1.0e-6, 1.0, 1.0e6] {
            let reference = distance(0.0, width, 0.5);
            assert!((reference / width - exact).abs() <= tolerance * exact);
            for offset in [-3.0e3, 17.0, 5.0e4] {
                let shifted = distance(offset, width, 0.5);
                assert!(
                    (shifted - reference).abs() <= 1.0e-6 * reference + 1.0e-12 * offset.abs(),
                    "width {width} offset {offset}: {shifted} against {reference}"
                );
            }
        }
    }

    struct Hill;

    impl BandSurface for Hill {
        fn eval(
            &self,
            positions: ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                let x = row[0];
                energies[i] = 1.0 / (1.0 + x * x);
                gradients[(i, 0)] = -2.0 * (x / (1.0 + x * x)) / (1.0 + x * x);
            }
            Ok(())
        }
    }

    #[test]
    fn the_level_distance_refuses_a_level_the_energy_never_reaches() {
        let mut budget = 10_000;
        let below = level_distance(
            &Hill,
            array![0.0].view(),
            array![1.0].view(),
            &MassMetric::unit(1).unwrap(),
            -1.0,
            &mut budget,
        );
        assert!(matches!(
            below,
            Err(SaddleError::Invalid(message)) if message.contains("did not reach")
        ));
        let mut budget = 10_000;
        let above = level_distance(
            &Hill,
            array![0.0].view(),
            array![1.0].view(),
            &MassMetric::unit(1).unwrap(),
            2.0,
            &mut budget,
        );
        assert!(matches!(
            above,
            Err(SaddleError::Invalid(message)) if message.contains("no energy above")
        ));
    }

    #[test]
    fn the_level_distance_spends_the_budget() {
        let mut budget = 3;
        let err = level_distance(
            &Cup {
                offset: 0.0,
                width: 1.0,
            },
            array![0.0].view(),
            array![1.0].view(),
            &MassMetric::unit(1).unwrap(),
            0.5,
            &mut budget,
        );
        assert!(matches!(
            err,
            Err(SaddleError::Invalid(message)) if message.starts_with("work budget exhausted")
        ));
    }
}

#[cfg(test)]
mod energy_slice_tests {
    use super::energy_slice;
    use crate::{BandSurface, MassMetric, SaddleError};
    use ndarray::{Array1, Array2, ArrayView2, array};

    /// `V(x) = -slope x`.
    struct Slope(f64);

    impl BandSurface for Slope {
        fn eval(
            &self,
            positions: ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                energies[i] = -self.0 * row[0];
                gradients[(i, 0)] = -self.0;
            }
            Ok(())
        }
    }

    /// The first step of a straight slope ends on the level, and that point
    /// is the image.
    #[test]
    fn a_straight_slope_is_left_at_its_level() {
        for (slope, level) in [(1.0, -0.5), (2.0, -0.25), (0.25, -0.125)] {
            let mut budget = 2;
            let end = energy_slice(
                &Slope(slope),
                array![0.0].view(),
                &MassMetric::unit(1).unwrap(),
                level,
                1.0,
                &mut budget,
            )
            .unwrap();
            assert_eq!(end, array![-level / slope]);
            assert_eq!(budget, 0);
        }
    }

    #[test]
    fn a_start_on_the_level_stays_and_one_below_it_is_refused() {
        let slice = |level| {
            energy_slice(
                &Slope(1.0),
                array![0.5].view(),
                &MassMetric::unit(1).unwrap(),
                level,
                1.0,
                &mut 1,
            )
        };
        assert_eq!(slice(-0.5).unwrap(), array![0.5]);
        for level in [-0.5 + f64::EPSILON, 1.0] {
            let refused = slice(level).unwrap_err();
            assert!(refused.to_string().contains("starts below"), "{refused}");
        }
    }
}

#[cfg(test)]
mod linear_potential_action_tests {
    use ndarray::{Array1, Array2, array};

    use super::{fixed_energy_action, linear_potential_action};
    use crate::SaddleError;

    /// V = x0^2 + 0.5 x1^2 + 0.3 x0 x1 + 1.
    fn surface(x: &[f64]) -> (f64, [f64; 2]) {
        let energy = x[0] * x[0] + 0.5 * x[1] * x[1] + 0.3 * x[0] * x[1] + 1.0;
        (energy, [2.0 * x[0] + 0.3 * x[1], x[1] + 0.3 * x[0]])
    }

    fn evaluate(
        positions: &Array2<f64>,
        masses: &Array1<f64>,
        energy: f64,
    ) -> super::LinearPotentialAction {
        let mut energies = Array1::zeros(positions.nrows());
        let mut gradients = Array2::zeros(positions.raw_dim());
        for i in 0..positions.nrows() {
            let (e, g) = surface(&[positions[[i, 0]], positions[[i, 1]]]);
            energies[i] = e;
            gradients[[i, 0]] = g[0];
            gradients[[i, 1]] = g[1];
        }
        linear_potential_action(
            positions.view(),
            energies.view(),
            gradients.view(),
            masses.view(),
            energy,
            0.7,
        )
        .expect("the path lies above the fixed energy")
    }

    #[test]
    fn a_linear_potential_from_a_turning_point_is_integrated_exactly() {
        // V = g x with mass m: q = sqrt(m) x, action = integral of
        // sqrt(2 g x) sqrt(m) dx = (2/3) sqrt(2 g m) X^(3/2), and the
        // time is integral of sqrt(m) dx / sqrt(2 g x) = sqrt(2 m X / g).
        let (g, m, end, hbar) = (1.7_f64, 2.5_f64, 3.0_f64, 0.4_f64);
        let positions = array![[0.0], [0.2], [1.1], [end]];
        let energies = positions.column(0).mapv(|x| g * x);
        let gradients = Array2::from_elem((4, 1), g);
        let masses = array![m];
        let got = linear_potential_action(
            positions.view(),
            energies.view(),
            gradients.view(),
            masses.view(),
            0.0,
            hbar,
        )
        .expect("a turning point may end a link");
        let action = (2.0 / 3.0) * (2.0 * g * m).sqrt() * end.powf(1.5) / hbar;
        let time = (2.0 * m * end / g).sqrt();
        assert!((got.action - action).abs() <= 16.0 * f64::EPSILON * action);
        assert!((got.traversal_time - time).abs() <= 16.0 * f64::EPSILON * time);
        // Moving an interior node along a linear potential changes nothing.
        assert!(got.gradient[[1, 0]].abs() <= 1e-14 * action);
        assert!(got.gradient[[2, 0]].abs() <= 1e-14 * action);
    }

    #[test]
    fn equal_link_energies_reduce_to_the_trapezoid() {
        let positions = array![[0.0, 0.0], [1.0, 0.5], [1.5, 2.0]];
        let energies = array![3.0, 3.0, 3.0];
        let gradients = Array2::zeros((3, 2));
        let masses = array![1.0, 4.0];
        let exact = linear_potential_action(
            positions.view(),
            energies.view(),
            gradients.view(),
            masses.view(),
            1.0,
            0.5,
        )
        .expect("the path lies above the fixed energy");
        let trapezoid =
            fixed_energy_action(positions.view(), energies.view(), masses.view(), 1.0, 0.5)
                .expect("the path lies above the fixed energy");
        assert!((exact.action - trapezoid).abs() <= 4.0 * f64::EPSILON * trapezoid);
    }

    #[test]
    fn the_gradient_matches_central_differences_on_every_image() {
        let positions = array![[0.1, -0.2], [0.6, 0.3], [1.0, 0.9], [1.7, 1.1]];
        let masses = array![1.0, 3.0];
        let energy = 0.9;
        let base = evaluate(&positions, &masses, energy);
        let step = 1e-5;
        for i in 0..positions.nrows() {
            for c in 0..positions.ncols() {
                let mut up = positions.clone();
                up[[i, c]] += step;
                let mut down = positions.clone();
                down[[i, c]] -= step;
                let slope = (evaluate(&up, &masses, energy).action
                    - evaluate(&down, &masses, energy).action)
                    / (2.0 * step);
                assert!(
                    (base.gradient[[i, c]] - slope).abs() <= 1e-8 * (1.0 + slope.abs()),
                    "image {i} coordinate {c}: {} against {slope}",
                    base.gradient[[i, c]]
                );
            }
        }
    }

    #[test]
    fn an_image_below_the_fixed_energy_is_refused() {
        let positions = array![[0.0], [1.0], [2.0]];
        let gradients = Array2::zeros((3, 1));
        let masses = array![1.0];
        let refused = linear_potential_action(
            positions.view(),
            array![2.0, 0.5, 2.0].view(),
            gradients.view(),
            masses.view(),
            1.0,
            1.0,
        );
        assert!(matches!(refused, Err(SaddleError::Invalid(_))));
        let degenerate = linear_potential_action(
            positions.view(),
            array![1.0, 1.0, 2.0].view(),
            gradients.view(),
            masses.view(),
            1.0,
            1.0,
        );
        assert!(matches!(degenerate, Err(SaddleError::Invalid(_))));
    }
}
