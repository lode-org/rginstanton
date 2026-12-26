//! A reflected ring that a thermal search can start from.
//!
//! The path is built in the chart the searches use: the minimum at the origin,
//! energies above its bottom. A fixed-energy path is lowered from the saddle
//! to a harmonic entrance and shortened as a zero-energy geodesic. A motion of
//! the requested period along it is timed on the surface, and the ring takes
//! its positions at the times of its stored nodes. The outer turning point is
//! next to the first node, as in the ring examples. The geodesic itself stays
//! in the shifted chart, where the entrance sphere is centred on the minimum.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::clock::Clock;
use super::numeric::{dot, norm};
use super::optimize::{ZeroEnergyOptions, ZeroEnergyState, optimize_zero_energy_geodesic};
use super::period::ThermalJacobiPeriod;
use super::regrid_geodesic_path;
use super::relax::relax_geodesic;
use super::trust::GeodesicProposal;
use crate::checked;
use crate::error::SaddleError;
use crate::gaussian_segment::{NormalModes, from_modes, require_symmetric};
use crate::learned_surface::PointRows;
use crate::line_neb::{FixedEnergySeed, fixed_energy_mep_seed};
use crate::path_search::PathSurface;
use crate::ring::RingClosure;
use crate::ring_rate::StationaryPoint;
use crate::{PointSurface, exact_eigh};

/// Where the harmonic entrance sits, and how many nodes the start carries.
///
/// The entrance radius is the sphere on which the quadratic energy of the
/// softest well mode is [`Self::harmonic_fraction`] of the barrier, unless
/// [`Self::radius`] sets the sphere. One hundredth keeps that cut inside the
/// quadratic well and on the low-energy branch of the period. A temperature
/// close to the crossover asks for a shorter period than that branch has, and
/// the start then refuses rather than switching to another curve.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ThermalStartOptions {
    /// Images of the fixed-energy path before it is cut to the entrance.
    pub mep_images: usize,
    /// Images of the zero-energy geodesic, including both ends. The start
    /// doubles the links where the path turns by more than half a radian
    /// between two of them, or where they are too long to time a motion on.
    pub spatial_images: usize,
    /// Stored nodes of the reflected ring. The full ring has twice as many
    /// links. Zero, the default, takes 32, and more below a fifth of the
    /// crossover temperature, so that a link never lasts longer than 0.49 in
    /// units of the inverse unstable frequency.
    pub ring_nodes: usize,
    /// Quadratic entrance energy, as a fraction of the barrier. Ignored when
    /// [`Self::radius`] is set.
    pub harmonic_fraction: f64,
    /// Entrance radius. `None` uses [`Self::harmonic_fraction`].
    pub radius: Option<f64>,
    /// Ball about the initial geodesic in which a trial must stay. `None`
    /// leaves the trials unrestricted.
    pub proposal_radius: Option<f64>,
    /// Surface calls shared by both branches of the fixed-energy path.
    pub max_evaluations: usize,
    /// Tolerances of the zero-energy search.
    pub geodesic: ZeroEnergyOptions,
}

impl Default for ThermalStartOptions {
    fn default() -> Self {
        Self {
            mep_images: 9,
            spatial_images: 17,
            ring_nodes: 0,
            harmonic_fraction: 0.01,
            radius: None,
            proposal_radius: None,
            max_evaluations: 10_000,
            geodesic: ZeroEnergyOptions::default(),
        }
    }
}

with_setters!(ThermalStartOptions {
    with_mep_images => mep_images: val usize,
    with_spatial_images => spatial_images: val usize,
    with_ring_nodes => ring_nodes: val usize,
    with_harmonic_fraction => harmonic_fraction: val f64,
    with_radius => radius: opt f64,
    with_proposal_radius => proposal_radius: opt f64,
    with_max_evaluations => max_evaluations: val usize,
    with_geodesic => geodesic: val ZeroEnergyOptions,
});

impl ThermalStartOptions {
    fn require(&self) -> Result<(), SaddleError> {
        if self.mep_images < 3 || self.spatial_images < 3 || self.ring_nodes == 1 {
            return Err(SaddleError::Invalid(
                "A thermal start needs a path of three images and a ring of two nodes".into(),
            ));
        }
        if self.max_evaluations == 0
            || !(self.harmonic_fraction > 0.0 && self.harmonic_fraction < 1.0)
        {
            return Err(SaddleError::Invalid(
                "The harmonic entrance must lie strictly below the barrier".into(),
            ));
        }
        if self
            .radius
            .is_some_and(|radius| !(radius > 0.0 && radius.is_finite()))
            || self
                .proposal_radius
                .is_some_and(|radius| !(radius > 0.0 && radius.is_finite()))
        {
            return Err(SaddleError::Invalid(
                "A thermal entrance radius must be finite and positive".into(),
            ));
        }
        Ok(())
    }
}

/// Nodes a reflected-ring search can start from, and the geodesic they came from.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ThermalInstantonStart {
    /// Stored nodes in the coordinates of the stationary points.
    pub nodes: Vec<Array1<f64>>,
    pub period: f64,
    pub reduced_planck: f64,
    pub closure: RingClosure,
    /// Distance from the minimum to the harmonic entrance.
    pub radius: f64,
    /// The motion of this period along the geodesic, in the chart with the
    /// minimum at the origin.
    pub matching: ThermalJacobiPeriod,
    /// Zero-energy path in that same chart.
    pub geodesic: ZeroEnergyState,
}

/// Build a reflected-ring start from a minimum, a saddle and a period.
///
/// `period` is `hbar / (k_B T)`. The temperature must lie below the crossover,
/// so the period is longer than the `2 pi / |omega|` of the unstable mode.
/// `surface` is read in the coordinates of the two stationary points. The
/// returned nodes are placed at the times a reflected ring uses,
/// `step * (j + 1/2)` measured from the outer turning point, with
/// `step = period / (2 * nodes)`.
///
/// The time comes from the energies of the surface along the geodesic, read
/// between its nodes until it settles to `1e-5` of the period. Both turning
/// points lie on the recorded energy. In more than one coordinate the geodesic
/// of zero energy stands for the orbit, and the recorded energy is that of the
/// true orbit of a period up to a few thousandths away.
///
/// # Errors
///
/// A temperature at or above the crossover, a period too short for a motion
/// that comes close to the minimum, coinciding stationary points, and a
/// geodesic that is not found or cannot be timed are errors. The surface's own
/// errors are returned unchanged.
///
/// # Examples
///
/// ```
/// use ndarray::{array, Array1, Array2, ArrayView1, ArrayView2};
/// use rginstanton::{
///     thermal_instanton_start, PathSurface, PointSurface, SaddleError, StationaryPoint,
///     ThermalStartOptions,
/// };
///
/// struct Cubic;
///
/// impl PointSurface for Cubic {
///     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let x = q[0];
///         Ok((0.5 * x * x * (1.0 - x), array![x * (1.0 - 1.5 * x)]))
///     }
/// }
///
/// impl PathSurface for Cubic {
///     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
///         Ok(q.column(0).iter().map(|x| array![[1.0 - 3.0 * x]]).collect())
///     }
/// }
///
/// let minimum = StationaryPoint {
///     position: array![0.0],
///     energy: 0.0,
///     hessian: array![[1.0]],
/// };
/// let saddle = StationaryPoint {
///     position: array![2.0 / 3.0],
///     energy: 2.0 / 27.0,
///     hessian: array![[-1.0]],
/// };
/// let period = 10.0 * std::f64::consts::PI;
/// let start = thermal_instanton_start(
///     &minimum,
///     &saddle,
///     period,
///     1.0,
///     &Cubic,
///     &ThermalStartOptions::default(),
/// )?;
/// assert!(start.nodes[0][0] > 0.5);
/// assert!(start.nodes.last().unwrap()[0] < 0.2);
/// # Ok::<(), SaddleError>(())
/// ```
pub fn thermal_instanton_start<S: PathSurface + ?Sized>(
    minimum: &StationaryPoint,
    saddle: &StationaryPoint,
    period: f64,
    reduced_planck: f64,
    surface: &S,
    options: &ThermalStartOptions,
) -> Result<ThermalInstantonStart, SaddleError> {
    options.require()?;
    let chart = Chart::prepare(minimum, saddle, period, reduced_planck, options)?;
    let mut geodesic = chart.geodesic(surface, options)?;
    for _ in 0..REFINEMENTS {
        if sharpest_turn(&geodesic.path) <= SHARPEST_TURN {
            match chart.sample(&geodesic, surface, options) {
                Err(SaddleError::Solver(_)) => {}
                done => return done,
            }
        }
        geodesic = chart.refined(&geodesic, surface, options)?;
    }
    chart.sample(&geodesic, surface, options)
}

/// Doublings of the nodes of a geodesic whose links are too long to time a
/// motion on.
const REFINEMENTS: usize = 3;
/// Largest angle between two links, in radians. The error of the period goes
/// with its square, and is a few thousandths here.
const SHARPEST_TURN: f64 = 0.5;
/// The step past the saddle in search of the other side, and the furthest
/// point looked at, in distances of the saddle from the minimum.
const LINE_STEP: f64 = 0.25;
const LINE_STEPS: usize = 12;
/// Stored nodes of a ring by default: the fewest, and those for each multiple
/// of the crossover period.
const FEWEST_NODES: usize = 32;
const NODES_PER_RATIO: f64 = 6.4;

struct Chart {
    origin: Array1<f64>,
    root: Array2<f64>,
    well: Array2<f64>,
    mode: Array1<f64>,
    saddle: Array1<f64>,
    saddle_energy: f64,
    target_energy: f64,
    floor: f64,
    radius: f64,
    period: f64,
    crossover: f64,
    reduced_planck: f64,
}

impl Chart {
    fn prepare(
        minimum: &StationaryPoint,
        saddle: &StationaryPoint,
        period: f64,
        reduced_planck: f64,
        options: &ThermalStartOptions,
    ) -> Result<Self, SaddleError> {
        let dimension = minimum.position.len();
        if saddle.position.len() != dimension
            || minimum.hessian.dim() != (dimension, dimension)
            || saddle.hessian.dim() != (dimension, dimension)
        {
            return Err(SaddleError::Shape(
                "The minimum and the saddle do not share a coordinate dimension".into(),
            ));
        }
        let finite = period > 0.0
            && period.is_finite()
            && reduced_planck > 0.0
            && reduced_planck.is_finite()
            && minimum.energy.is_finite()
            && saddle.energy.is_finite()
            && minimum.position.iter().all(|value| value.is_finite())
            && saddle.position.iter().all(|value| value.is_finite());
        if !finite {
            return Err(SaddleError::NonFinite("thermal start"));
        }
        let barrier = saddle.energy - minimum.energy;
        if !(barrier.is_finite() && barrier > 0.0) {
            return Err(SaddleError::Invalid(
                "The saddle energy must lie above the minimum".into(),
            ));
        }
        let modes = NormalModes::new(minimum.hessian.view(), "thermal well")?;
        let root = from_modes(&modes.vectors, &modes.frequencies);
        let softest = modes.frequencies[0] * modes.frequencies[0];
        let (mode, unstable) = unstable_mode(saddle.hessian.view())?;
        let crossover = 2.0 * std::f64::consts::PI / unstable;
        if period <= crossover {
            return Err(SaddleError::Invalid(
                "The temperature is not below the crossover".into(),
            ));
        }
        let separation = norm((&saddle.position - &minimum.position).view());
        if !(separation.is_finite() && separation > 0.0) {
            return Err(SaddleError::Invalid(
                "The minimum and the saddle are the same point".into(),
            ));
        }
        let mut radius = match options.radius {
            Some(radius) => radius,
            None => (2.0 * options.harmonic_fraction * barrier / softest).sqrt(),
        };
        if options.radius.is_none() {
            radius = radius.min(0.5 * separation);
        }
        if !(radius > 0.0 && radius < separation && radius.is_finite()) {
            return Err(SaddleError::Invalid(
                "The harmonic entrance must lie between the minimum and the saddle".into(),
            ));
        }
        let target_energy = minimum.energy + 0.5 * softest * radius * radius;
        if !(target_energy.is_finite() && target_energy < saddle.energy) {
            return Err(SaddleError::Invalid(
                "The harmonic entrance energy is not below the barrier".into(),
            ));
        }
        Ok(Self {
            origin: minimum.position.clone(),
            root,
            well: minimum.hessian.clone(),
            mode,
            saddle: saddle.position.clone(),
            saddle_energy: saddle.energy,
            target_energy,
            floor: minimum.energy,
            radius,
            period,
            crossover,
            reduced_planck,
        })
    }

    fn shifted<'a, S: ?Sized>(&self, surface: &'a S) -> Shifted<'a, S> {
        Shifted {
            surface,
            origin: self.origin.clone(),
            floor: self.floor,
        }
    }

    fn default_nodes(&self) -> usize {
        let nodes = (NODES_PER_RATIO * self.period / self.crossover).ceil();
        FEWEST_NODES.max(nodes as usize)
    }

    /// Rounding error of an energy above the minimum.
    fn rounding(&self) -> f64 {
        64.0 * f64::EPSILON * self.floor.abs().max(self.saddle_energy.abs())
    }

    /// The geodesic from the fixed-energy path through the saddle. Where that
    /// path or the Newton search from it fails, straight lines through the
    /// saddle and the fixed-energy path are relaxed to one.
    fn geodesic<S: PathSurface + ?Sized>(
        &self,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let seed = self.fixed_energy_path(surface, options);
        let first = match seed
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|path| self.shorten(path, surface, options))
        {
            Err(error @ (SaddleError::Invalid(_) | SaddleError::Solver(_)))
                if options.proposal_radius.is_none() =>
            {
                error
            }
            done => return done,
        };
        let along = &self.saddle - &self.origin;
        let mode = if dot(self.mode.view(), along.view()) < 0.0 {
            -&self.mode
        } else {
            self.mode.clone()
        };
        let lines = [&along, &mode].map(|direction| self.line(direction, surface, options));
        for path in lines.into_iter().chain([seed]) {
            match path.and_then(|path| self.relaxed(path, surface, options)) {
                Err(SaddleError::Invalid(_) | SaddleError::Solver(_)) => {}
                done => return done,
            }
        }
        Err(first)
    }

    fn relaxed<S: PathSurface + ?Sized>(
        &self,
        path: Vec<Array1<f64>>,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let shifted = self.shifted(surface);
        let path = relax_geodesic(
            self.root.view(),
            self.radius,
            path,
            &shifted,
            &options.geodesic,
        )?;
        self.shorten(&path, surface, options)
    }

    /// The same geodesic with twice as many links.
    fn refined<S: PathSurface + ?Sized>(
        &self,
        geodesic: &ZeroEnergyState,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let coarse = &options.geodesic.mesh_weights;
        let mut options = options.clone();
        options.geodesic.mesh_weights = coarse.iter().flat_map(|&weight| [weight; 2]).collect();
        let weights = vec![1.0; 2 * (geodesic.path.len() - 1)];
        let path = regrid_geodesic_path(&geodesic.path, &weights)?;
        match self.shorten(&path, surface, &options) {
            Err(SaddleError::Invalid(_) | SaddleError::Solver(_))
                if options.proposal_radius.is_none() =>
            {
                self.relaxed(path, surface, &options)
            }
            done => done,
        }
    }

    /// A path straight from the entrance to the saddle and on along
    /// `direction`, down to the energy of the entrance.
    fn line<S: PointSurface + ?Sized>(
        &self,
        direction: &Array1<f64>,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let shifted = self.shifted(surface);
        let saddle = &self.saddle - &self.origin;
        let separation = norm(saddle.view());
        let step = direction * (LINE_STEP * separation / norm(direction.view()));
        let level = self.target_energy - self.floor;
        let mut path = vec![&saddle * (self.radius / separation), saddle.clone()];
        for j in 1..=LINE_STEPS {
            let point = &saddle + &(&step * j as f64);
            let (energy, _) = shifted.eval(point.view())?;
            path.push(point);
            if energy <= level {
                let weights = vec![1.0; options.spatial_images - 1];
                return regrid_geodesic_path(&path, &weights);
            }
        }
        Err(SaddleError::Invalid(
            "No line through the saddle comes down on the other side".into(),
        ))
    }

    fn fixed_energy_path<S: PointSurface + ?Sized>(
        &self,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let masses = Array1::ones(self.origin.len());
        let mep = fixed_energy_mep_seed(
            &PointRows::new(surface),
            self.saddle.view(),
            self.mode.view(),
            masses.view(),
            FixedEnergySeed::default()
                .with_saddle_energy(self.saddle_energy)
                .with_target_energy(self.target_energy)
                .with_images(options.mep_images)
                .with_max_evaluations(options.max_evaluations),
        )?;
        let mut path: Vec<Array1<f64>> = mep
            .rows()
            .into_iter()
            .map(|row| row.to_owned() - &self.origin)
            .collect();
        if norm(path[0].view()) > norm(path[path.len() - 1].view()) {
            path.reverse();
        }
        let path = entrance_on_sphere(&path, self.radius, options.geodesic.maximum_step)?;
        let weights = vec![1.0; options.spatial_images - 1];
        regrid_geodesic_path(&path, &weights)
    }

    fn shorten<S: PathSurface + ?Sized>(
        &self,
        path: &[Array1<f64>],
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let shifted = self.shifted(surface);
        let state = if let Some(limit) = options.proposal_radius {
            let bounded = GeodesicProposal::restrict(shifted, path.to_vec(), limit)?;
            native_geodesic(&self.root, self.radius, path, &bounded, &options.geodesic)?
        } else {
            native_geodesic(&self.root, self.radius, path, &shifted, &options.geodesic)?
        };
        if state.converged {
            Ok(state)
        } else {
            Err(SaddleError::Solver(state.failure))
        }
    }

    fn sample<S: PathSurface + ?Sized>(
        &self,
        geodesic: &ZeroEnergyState,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ThermalInstantonStart, SaddleError> {
        let shifted = self.shifted(surface);
        let clock = Clock::new(
            &shifted,
            self.well.view(),
            &geodesic.path,
            &geodesic.native,
            self.period,
            self.rounding(),
        )?;
        let count = match options.ring_nodes {
            0 => self.default_nodes(),
            nodes => nodes,
        };
        let step = self.period / (2.0 * count as f64);
        let mut nodes = Vec::with_capacity(count);
        for j in 0..count {
            let from_turning = step * (j as f64 + 0.5);
            nodes.push(&clock.at(from_turning)? + &self.origin);
        }
        let matching = clock.record(&shifted, &geodesic.path, &geodesic.native, self.rounding())?;
        Ok(ThermalInstantonStart {
            nodes,
            period: self.period,
            reduced_planck: self.reduced_planck,
            closure: RingClosure::Reflected,
            radius: self.radius,
            matching,
            geodesic: geodesic.clone(),
        })
    }
}

fn sharpest_turn(path: &[Array1<f64>]) -> f64 {
    path.windows(3)
        .map(|nodes| {
            let (left, right) = (&nodes[1] - &nodes[0], &nodes[2] - &nodes[1]);
            let cosine = dot(left.view(), right.view()) / (norm(left.view()) * norm(right.view()));
            cosine.clamp(-1.0, 1.0).acos()
        })
        .fold(0.0, f64::max)
}

fn unstable_mode(hessian: ArrayView2<'_, f64>) -> Result<(Array1<f64>, f64), SaddleError> {
    require_symmetric(hessian, "thermal saddle")?;
    let (values, modes) = exact_eigh(hessian)?;
    let negatives = values.iter().filter(|&&value| value < 0.0).count();
    if negatives != 1
        || values
            .iter()
            .any(|&value| !value.is_finite() || value == 0.0)
    {
        return Err(SaddleError::Invalid(
            "The thermal saddle must have one negative mode".into(),
        ));
    }
    Ok((modes.column(0).to_owned(), (-values[0]).sqrt()))
}

fn entrance_on_sphere(
    path: &[Array1<f64>],
    radius: f64,
    maximum_step: f64,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let on_sphere = |distance: f64| (distance - radius).abs() <= radius * 1e-12;
    let first = norm(path[0].view());
    if on_sphere(first) {
        return Ok(path.to_vec());
    }
    if first > radius {
        if first - radius > maximum_step {
            return Err(SaddleError::Invalid(
                "The fixed-energy seed does not reach the harmonic entrance".into(),
            ));
        }
        let mut out = path.to_vec();
        out[0] = &out[0] * (radius / first);
        return Ok(out);
    }
    let mut cross = 1;
    while cross < path.len() && norm(path[cross].view()) < radius {
        cross += 1;
    }
    if cross == path.len() {
        return Err(SaddleError::Invalid(
            "The harmonic entrance lies beyond the fixed-energy seed".into(),
        ));
    }
    // An image on the sphere is the entrance. A second one at the same place
    // would leave a link without length.
    if on_sphere(norm(path[cross].view())) {
        return at_least_three(path[cross..].to_vec());
    }
    // The link starts inside the sphere and ends outside, so
    // `|left + t step| = radius` has one root in the unit interval. Either form
    // of it adds two terms of one sign.
    let left = &path[cross - 1];
    let step = &path[cross] - left;
    let along = dot(left.view(), step.view());
    let squared = dot(step.view(), step.view());
    let missing = radius * radius - dot(left.view(), left.view());
    let root = (along * along + squared * missing).sqrt();
    let fraction = if along > 0.0 {
        missing / (along + root)
    } else {
        (root - along) / squared
    };
    if !(fraction > 0.0 && fraction.is_finite()) {
        return Err(SaddleError::Invalid(
            "The harmonic entrance does not meet the fixed-energy seed".into(),
        ));
    }
    let hit = left + fraction.min(1.0) * &step;
    let mut out = Vec::with_capacity(path.len() - cross + 1);
    out.push(hit);
    out.extend(path[cross..].iter().cloned());
    at_least_three(out)
}

fn at_least_three(path: Vec<Array1<f64>>) -> Result<Vec<Array1<f64>>, SaddleError> {
    if path.len() < 3 {
        return Err(SaddleError::Invalid(
            "The harmonic entrance leaves fewer than three geodesic nodes".into(),
        ));
    }
    Ok(path)
}

fn native_geodesic<S: PathSurface + ?Sized>(
    root: &Array2<f64>,
    radius: f64,
    path: &[Array1<f64>],
    surface: &S,
    options: &ZeroEnergyOptions,
) -> Result<ZeroEnergyState, SaddleError> {
    optimize_zero_energy_geodesic(
        root.view(),
        radius,
        path,
        surface,
        options,
        native_step,
        |_| {},
    )
}

fn native_step(_: &ZeroEnergyState) -> Result<Option<Vec<Array1<f64>>>, SaddleError> {
    Ok(None)
}

struct Shifted<'a, S: ?Sized> {
    surface: &'a S,
    origin: Array1<f64>,
    floor: f64,
}

impl<S: PointSurface + ?Sized> PointSurface for Shifted<'_, S> {
    fn eval(&self, point: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let shifted = &point.to_owned() + &self.origin;
        let (energy, gradient) = checked::eval(self.surface, shifted.view())?;
        Ok((energy - self.floor, gradient))
    }

    fn eval_batch(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        let mut shifted = points.to_owned();
        for mut row in shifted.rows_mut() {
            row += &self.origin;
        }
        Ok(checked::eval_batch(self.surface, shifted.view())?
            .into_iter()
            .map(|(energy, gradient)| (energy - self.floor, gradient))
            .collect())
    }
}

impl<S: PathSurface + ?Sized> PathSurface for Shifted<'_, S> {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let mut shifted = points.to_owned();
        for mut row in shifted.rows_mut() {
            row += &self.origin;
        }
        checked::search_hessians(self.surface, shifted.view())
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::{entrance_on_sphere, regrid_geodesic_path};

    #[test]
    fn an_image_on_the_entrance_sphere_is_the_first_image() {
        let path = [array![0.1], array![0.3], array![0.5], array![0.7]];
        for radius in [0.3, 0.3 * (1.0 - f64::EPSILON)] {
            let cut = entrance_on_sphere(&path, radius, 1.0).unwrap();
            assert_eq!(cut, path[1..], "{radius}");
            regrid_geodesic_path(&cut, &[1.0; 4]).unwrap();
        }
        let refused = entrance_on_sphere(&path, 0.5, 1.0).unwrap_err();
        assert!(
            refused.to_string().contains("fewer than three"),
            "{refused}"
        );
    }
}
