//! A reflected ring that a thermal search can start from.
//!
//! The path is built in the chart the searches use: the minimum at the origin,
//! energies above its bottom. A walk goes from the saddle down the valley to
//! the energy of a harmonic entrance, and the path is shortened as a
//! zero-energy geodesic. A motion of the requested period along it is timed on
//! the surface, and the ring takes its positions at the times of its stored
//! nodes. The outer turning point is next to the first node, as in the ring
//! examples. The geodesic itself stays in the shifted chart, where the entrance
//! sphere is centred on the minimum. Coordinates too slow to move within the
//! period stay at one place, see [`super::held`]. Near the crossover the orbit
//! stays far above the minimum, and the ring takes its positions from a small
//! oscillation about the saddle, see [`super::oscillation`].

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::acos_certified;

use super::clock::Clock;
use super::held::{held_start, slow_modes};
use super::numeric::{dot, eye, norm, projector};
use super::optimize::{ZeroEnergyOptions, ZeroEnergyState, optimize_zero_energy_geodesic};
use super::oscillation::{LONGEST, Saddle};
use super::period::ThermalJacobiPeriod;
use super::regrid_geodesic_path;
use super::relax::{Curvatures, quadratic_step, relax_geodesic, secant};
use super::trust::GeodesicProposal;
use crate::checked;
use crate::error::SaddleError;
use crate::gaussian_segment::{NormalModes, from_modes, require_symmetric};
use crate::learned_surface::PointRows;
use crate::line_neb::{FixedEnergySeed, fixed_energy_mep_seed};
use crate::orbit_check::{LARGEST_SPREAD, energy_spread};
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
/// close to the crossover asks for a shorter period than that branch has. The
/// start is then an oscillation about the saddle.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ThermalStartOptions {
    /// Images of the fixed-energy path before it is cut to the entrance. The
    /// start takes that path when the walks down the valley give none.
    pub mep_images: usize,
    /// Images of the zero-energy geodesic, including both ends. The start
    /// doubles the links where the path turns by more than half a radian
    /// between two of them, where one cuts across a wall of the valley, or
    /// where they are too long to time a motion on.
    pub spatial_images: usize,
    /// Stored nodes of the reflected ring. The full ring has twice as many
    /// links. Zero, the default, takes 32, and more below a fifth of the
    /// crossover temperature, so that a link never lasts longer than 0.49 in
    /// units of the inverse unstable frequency. It takes more in a valley that
    /// bends toward a heavy coordinate, where most nodes would rest in the
    /// well, and doubles them where the energy along the ring would change by
    /// more than a fifth of the height. [`ThermalInstantonStart::enough_nodes`]
    /// has the number.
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
    /// How many nodes follow the motion, which is what the default takes. A
    /// search from a ring with fewer of them may find no orbit. The rate of
    /// the orbit can take more, which
    /// [`MetastableWell::ring_rate`](crate::MetastableWell::ring_rate) tells.
    /// None where up to 16 times the usual number do not follow the motion.
    pub enough_nodes: Option<usize>,
    /// The largest change of the energy along the motion of [`Self::nodes`],
    /// over the height that they climb. A start with more than 0.6 is an
    /// error, because its links are too long. Where slow coordinates are held,
    /// it is that of the motion in [`Self::basis`], before the held ones are
    /// moved to where their mean force vanishes and given their small motion
    /// about that place.
    pub energy_spread: f64,
    pub period: f64,
    pub reduced_planck: f64,
    pub closure: RingClosure,
    /// Distance from the minimum to the harmonic entrance.
    pub radius: f64,
    /// The motion of this period along the geodesic, in the chart of the
    /// geodesic and with energies above that of its origin. None where the
    /// nodes are those of an oscillation about the saddle.
    pub matching: Option<ThermalJacobiPeriod>,
    /// Zero-energy path in a chart with the minimum at the origin. The point
    /// `x` of the chart is `origin + basis . x`. None where the nodes are those
    /// of an oscillation about the saddle.
    pub geodesic: Option<ZeroEnergyState>,
    /// The minimum. Where slow coordinates are held, the minimum over the
    /// others.
    pub origin: Array1<f64>,
    /// The unit matrix. Where slow coordinates are held, one orthonormal
    /// column for each of the others.
    pub basis: Array2<f64>,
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
/// A mode of the well whose frequency times the period is below `2 pi` can't
/// leave the minimum and come back within the period. The start holds such
/// coordinates where the mean force on them over the period vanishes, and
/// builds the geodesic in the others.
///
/// Near the crossover the orbit does not come close to the minimum, and no
/// motion along the geodesic has its period. Down to a third of the crossover
/// temperature, a geodesic that gives no start is replaced by an oscillation
/// about the saddle, unless [`ThermalStartOptions::proposal_radius`] is set. A
/// surface can have a second orbit of the same period, with a lower action and
/// farther from the saddle. This start does not find it.
///
/// # Errors
///
/// A temperature at or above the crossover, coinciding stationary points, a
/// geodesic that is not found or cannot be timed where no oscillation about the
/// saddle has the period either, and a [`ThermalStartOptions::ring_nodes`] too
/// small for the motion are errors. The last one names the number it takes. The
/// surface's own errors are returned unchanged.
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
    let modes = NormalModes::new(minimum.hessian.view(), "thermal well")?;
    let slow = slow_modes(&modes, period);
    if slow > 0 {
        let problem = Barrier {
            minimum,
            saddle,
            period,
            reduced_planck,
        };
        match held_start(&problem, &modes, slow, surface, options) {
            Err(SaddleError::Invalid(_) | SaddleError::Solver(_) | SaddleError::Singular(_)) => {}
            done => return done?.followed(),
        }
    }
    match chart.start(surface, options) {
        Err(
            error @ (SaddleError::Invalid(_) | SaddleError::Solver(_) | SaddleError::Singular(_)),
        ) if options.proposal_radius.is_none() => chart
            .about_saddle(surface, options)?
            .ok_or_else(|| chart.neither(error)),
        start => start,
    }?
    .followed()
}

impl ThermalInstantonStart {
    /// This start, unless its links are too long for the motion.
    fn followed(self) -> Result<Self, SaddleError> {
        if self.energy_spread <= LARGEST_SPREAD {
            return Ok(self);
        }
        let takes = self
            .enough_nodes
            .map_or(String::new(), |count| format!(". It takes {count} nodes"));
        Err(SaddleError::Invalid(format!(
            "a ring of {} nodes does not follow the motion through this barrier: its links are too long where the motion is fast{takes}",
            self.nodes.len()
        )))
    }
}

/// Doublings of the nodes of a geodesic whose links are too long to time a
/// motion on.
const REFINEMENTS: usize = 3;
/// Largest angle between two links, in radians. The error of the period goes
/// with its square, and is a few thousandths here.
const SHARPEST_TURN: f64 = 0.5;
/// Images of a second geodesic where the first and its finer ones fail, and the
/// doublings of its links. Long links pass over the ridges on which a path of
/// many short ones stops.
const COARSE: usize = 5;
const COARSE_REFINEMENTS: usize = 5;
/// Links whose middle is looked at, and the largest height of a wall there, as
/// a fraction of the barrier.
const CHECKED_LINKS: usize = 3;
const WALL: f64 = 0.03;
/// Longest step of a walk down the valley, in distances of the saddle from the
/// minimum, and the number of steps.
const WALK_STEP: f64 = 0.25;
const WALK_STEPS: usize = 100;
/// Stored nodes of a ring by default: the fewest, and those for each multiple
/// of the crossover period.
const FEWEST_NODES: usize = 32;
const NODES_PER_RATIO: f64 = 6.4;
/// Longest link of a ring by default, times the lowest frequency of the well.
/// With longer ones most nodes rest in the well.
const LONGEST_LINK: f64 = 1.0;
/// Largest change of the energy along a ring by default, over the height that
/// it climbs. A search from a ring with less finds the orbit, and one from a
/// ring with more than [`LARGEST_SPREAD`] does not.
const DEFAULT_SPREAD: f64 = 0.2;
/// Doublings of the nodes in search of a ring that follows the motion.
const NODE_DOUBLINGS: usize = 4;

/// The side of the minimum in the first path of a geodesic.
#[derive(Clone, Copy)]
enum Inner {
    /// A straight line to the saddle.
    Straight,
    /// The floor of the valley.
    Valley,
}

/// The nodes of a ring and the change of their energy, over the height that
/// they climb.
type Ring = (Vec<Array1<f64>>, f64);

/// The point of a motion in the chart, and the energy there, at a time after
/// the outer turning point.
type Motion<'a> = &'a dyn Fn(f64) -> Result<(Array1<f64>, f64), SaddleError>;

/// The two stationary points and the period of a start.
pub(super) struct Barrier<'a> {
    pub minimum: &'a StationaryPoint,
    pub saddle: &'a StationaryPoint,
    pub period: f64,
    pub reduced_planck: f64,
}

pub(super) struct Chart {
    origin: Array1<f64>,
    root: Array2<f64>,
    well: Array2<f64>,
    mode: Array1<f64>,
    saddle: Array1<f64>,
    saddle_hessian: Array2<f64>,
    saddle_energy: f64,
    target_energy: f64,
    floor: f64,
    radius: f64,
    period: f64,
    crossover: f64,
    /// The lowest frequency of the well.
    slowest: f64,
    reduced_planck: f64,
}

impl Chart {
    pub(super) fn prepare(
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
            saddle_hessian: saddle.hessian.clone(),
            saddle_energy: saddle.energy,
            target_energy,
            floor: minimum.energy,
            radius,
            period,
            crossover,
            slowest: modes.frequencies[0],
            reduced_planck,
        })
    }

    /// The ring from the geodesic through the saddle, with twice the links
    /// where a motion can't be timed on it.
    pub(super) fn start<S: PathSurface + ?Sized>(
        &self,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ThermalInstantonStart, SaddleError> {
        let geodesic = self.geodesic(surface, options)?;
        let first = self.on_images(geodesic, REFINEMENTS, surface, options);
        let again = options.spatial_images > COARSE
            && options.geodesic.mesh_weights.is_empty()
            && options.proposal_radius.is_none();
        match first {
            Err(SaddleError::Solver(_)) if again => {}
            done => return done,
        }
        let coarse = options.clone().with_spatial_images(COARSE);
        let geodesic = self.geodesic(surface, &coarse)?;
        self.on_images(geodesic, COARSE_REFINEMENTS, surface, options)
    }

    fn on_images<S: PathSurface + ?Sized>(
        &self,
        mut geodesic: ZeroEnergyState,
        refinements: usize,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ThermalInstantonStart, SaddleError> {
        let mut options = options.clone();
        for _ in 0..refinements {
            if geodesic.path.len() >= options.spatial_images
                && sharpest_turn(&geodesic.path) <= SHARPEST_TURN
                && self.along_valley(&mut geodesic, surface)?
            {
                match self.sample(&geodesic, surface, &options) {
                    Err(SaddleError::Solver(_)) => {}
                    done => return done,
                }
            }
            let coarse = &options.geodesic.mesh_weights;
            options.geodesic.mesh_weights = coarse.iter().flat_map(|&weight| [weight; 2]).collect();
            geodesic = self.refined(&geodesic, surface, &options)?;
        }
        if !self.along_valley(&mut geodesic, surface)? {
            return Err(SaddleError::Solver(format!(
                "the valley through this barrier is too narrow where it bends: links of a geodesic with {} images cut across its walls",
                geodesic.path.len()
            )));
        }
        self.sample(&geodesic, surface, &options)
    }

    /// Whether the links stay between the walls of the valley. The energy at
    /// the middle of the [`CHECKED_LINKS`] that bend most is compared with the
    /// cubic through the ends.
    fn along_valley<S: PointSurface + ?Sized>(
        &self,
        geodesic: &mut ZeroEnergyState,
        surface: &S,
    ) -> Result<bool, SaddleError> {
        let path = &geodesic.path;
        let bends: Vec<_> = path.windows(3).map(turn).collect();
        let mut links: Vec<_> = (0..path.len() - 1)
            .map(|j| {
                let link = &path[j + 1] - &path[j];
                let near = &bends[j.saturating_sub(1)..(j + 1).min(bends.len())];
                (norm(link.view()) * near.iter().sum::<f64>(), j, link)
            })
            .filter(|(sagitta, ..)| *sagitta > 0.0)
            .collect();
        links.sort_by(|a, b| b.0.total_cmp(&a.0));
        links.truncate(CHECKED_LINKS);
        if links.is_empty() {
            return Ok(true);
        }
        let mut middles = Array2::zeros((links.len(), self.origin.len()));
        for (mut row, (_, j, link)) in middles.rows_mut().into_iter().zip(&links) {
            row.assign(&(&path[*j] + &(link * 0.5)));
        }
        let found = self.shifted(surface).eval_batch(middles.view())?;
        let wall = WALL * (self.saddle_energy - self.floor);
        let within = found.iter().zip(&links).all(|((energy, _), (_, j, link))| {
            let (left, right) = (&geodesic.native[*j], &geodesic.native[j + 1]);
            let fall = (&left.gradient - &right.gradient).dot(link);
            energy - 0.5 * (left.energy + right.energy) - 0.125 * fall <= wall
        });
        geodesic.evaluations += found.len();
        geodesic.batches += 1;
        Ok(within)
    }

    fn shifted<'a, S: ?Sized>(&self, surface: &'a S) -> Shifted<'a, S> {
        Shifted {
            surface,
            origin: self.origin.clone(),
            floor: self.floor,
        }
    }

    /// Rounding error of an energy above the minimum.
    fn rounding(&self) -> f64 {
        64.0 * f64::EPSILON * self.floor.abs().max(self.saddle_energy.abs())
    }

    /// The geodesic from a path down the valley beyond the saddle, straight
    /// on the side of the minimum at first. Where that fails, or the trials are
    /// bounded, the fixed-energy path through the saddle comes in its place.
    fn geodesic<S: PathSurface + ?Sized>(
        &self,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        if options.proposal_radius.is_none() {
            for inner in [Inner::Straight, Inner::Valley] {
                match self
                    .valley(inner, surface, options)
                    .and_then(|path| self.relaxed(path, surface, options))
                {
                    Err(SaddleError::Invalid(_) | SaddleError::Solver(_)) => {}
                    done => return done,
                }
            }
        }
        let path = self.fixed_energy_path(surface, options)?;
        match self.shorten(&path, surface, options) {
            Err(SaddleError::Invalid(_) | SaddleError::Solver(_))
                if options.proposal_radius.is_none() =>
            {
                self.relaxed(path, surface, options)
            }
            done => done,
        }
    }

    fn relaxed<S: PathSurface + ?Sized>(
        &self,
        path: Vec<Array1<f64>>,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let shifted = self.shifted(surface);
        relax_geodesic(
            self.root.view(),
            self.radius,
            path,
            &shifted,
            &options.geodesic,
            &Curvatures {
                well: self.well.view(),
                saddle: self.saddle_hessian.view(),
                position: (&self.saddle - &self.origin).view(),
            },
        )
    }

    /// The same geodesic with twice as many links. The mesh weights of
    /// `options` are those of the new links.
    fn refined<S: PathSurface + ?Sized>(
        &self,
        geodesic: &ZeroEnergyState,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<ZeroEnergyState, SaddleError> {
        let weights = vec![1.0; 2 * (geodesic.path.len() - 1)];
        let path = regrid_geodesic_path(&geodesic.path, &weights)?;
        if options.proposal_radius.is_none() {
            self.relaxed(path, surface, options)
        } else {
            self.shorten(&path, surface, options)
        }
    }

    /// A path through the saddle and down the valley beyond it, to the energy
    /// of the entrance.
    fn valley<S: PointSurface + ?Sized>(
        &self,
        inner: Inner,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let shifted = self.shifted(surface);
        let saddle = &self.saddle - &self.origin;
        let separation = norm(saddle.view());
        let outwards = if dot(self.mode.view(), saddle.view()) < 0.0 {
            -&self.mode
        } else {
            self.mode.clone()
        };
        let level = self.target_energy - self.floor;
        let mut path = match inner {
            Inner::Straight => vec![&saddle * (self.radius / separation), saddle],
            Inner::Valley => {
                let mut down = self.descend(-&outwards, &shifted, |point, energy| {
                    let distance = norm(point);
                    distance <= self.radius || energy <= level && distance < 0.5 * separation
                })?;
                down.push(Array1::zeros(saddle.len()));
                down.reverse();
                down.push(saddle);
                entrance_on_sphere(&down, self.radius, options.geodesic.maximum_step)?
            }
        };
        path.extend(self.descend(outwards, &shifted, |_, energy| energy <= level)?);
        let weights = vec![1.0; options.spatial_images - 1];
        regrid_geodesic_path(&path, &weights)
    }

    /// The points of a walk from the saddle along `tangent` and on down the
    /// valley, until one is `done`. Each takes one call of the surface, and the
    /// curvature follows from the gradients.
    fn descend<S: PointSurface + ?Sized>(
        &self,
        mut tangent: Array1<f64>,
        surface: &S,
        done: impl Fn(ArrayView1<'_, f64>, f64) -> bool,
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let dimension = self.origin.len();
        let mut at = &self.saddle - &self.origin;
        let longest = WALK_STEP * norm(at.view());
        let mut step = longest;
        let mut height = self.saddle_energy - self.floor;
        let mut hessian = self.saddle_hessian.clone();
        let mut gradient = Array1::<f64>::zeros(dimension);
        let mut path = Vec::new();
        let mut rose = false;
        for _ in 0..WALK_STEPS {
            // A step ahead and to the lowest point across it on the quadratic
            // model. Where that went up, a step to the lowest point all around.
            let (ahead, plane) = if rose && !path.is_empty() {
                (Array1::zeros(dimension), eye(dimension))
            } else {
                (&tangent * step, projector(tangent.view()))
            };
            let slope = plane.dot(&(&gradient + &hessian.dot(&ahead)));
            let down = quadratic_step(plane.dot(&hessian).dot(&plane).view(), &slope, 0, step)?;
            let next = &(&at + &ahead) + &plane.dot(&down);
            let (energy, slope) = checked::eval(surface, next.view())?;
            let moved = &next - &at;
            secant(&mut hessian, &moved, &(&slope - &gradient));
            let after_a_rise = std::mem::replace(&mut rose, energy > height);
            if rose {
                step *= 0.5;
                continue;
            }
            if !after_a_rise {
                step = (2.0 * step).min(longest);
            }
            height = energy;
            tangent = &moved / norm(moved.view());
            gradient = slope;
            at = next;
            path.push(at.clone());
            if done(at.view(), energy) {
                return Ok(path);
            }
        }
        Err(SaddleError::Invalid(
            "The valley through the saddle does not come down to the energy of the minimum".into(),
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

    /// The ring that follows `motion`, or none when
    /// [`NODE_DOUBLINGS`] do not reach it.
    fn following(&self, motion: Motion<'_>) -> Result<Option<Ring>, SaddleError> {
        let per_ratio = NODES_PER_RATIO * self.period / self.crossover;
        let per_radian = 0.5 * self.period * self.slowest / LONGEST_LINK;
        let mut count = FEWEST_NODES.max(per_ratio.max(per_radian).ceil() as usize);
        let (mut nodes, mut spread) = self.ring(motion, count)?;
        for _ in 0..=NODE_DOUBLINGS {
            // Few nodes can step over the place where the energy changes.
            count *= 2;
            let (finer, next) = self.ring(motion, count)?;
            if spread.max(next) <= DEFAULT_SPREAD {
                return Ok(Some((nodes, spread)));
            }
            (nodes, spread) = (finer, next);
        }
        Ok(None)
    }

    /// A reflected ring of `count` nodes on `motion`.
    fn ring(&self, motion: Motion<'_>, count: usize) -> Result<Ring, SaddleError> {
        let step = self.period / (2.0 * count as f64);
        let mut nodes = Vec::with_capacity(count);
        let mut energies = Vec::with_capacity(count);
        for j in 0..count {
            let (point, energy) = motion(step * (j as f64 + 0.5))?;
            nodes.push(&point + &self.origin);
            energies.push(energy);
        }
        let momenta: Vec<_> = (0..count)
            .map(|j| (&nodes[(j + 1).min(count - 1)] - &nodes[j.saturating_sub(1)]) / (2.0 * step))
            .collect();
        let spread = energy_spread(&energies, &momenta, 0.0)?;
        Ok((nodes, spread))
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
        let motion = |time| clock.at(time);
        let start = self.on_motion(&motion, self.following(&motion)?, options)?;
        let matching = clock.record(&shifted, &geodesic.path, &geodesic.native, self.rounding())?;
        Ok(ThermalInstantonStart {
            matching: Some(matching),
            geodesic: Some(geodesic.clone()),
            ..start
        })
    }

    /// The start on a small oscillation about the saddle, or none when no such
    /// orbit has the period.
    fn about_saddle<S: PathSurface + ?Sized>(
        &self,
        surface: &S,
        options: &ThermalStartOptions,
    ) -> Result<Option<ThermalInstantonStart>, SaddleError> {
        let (curvatures, modes) = exact_eigh(self.saddle_hessian.view())?;
        let saddle = Saddle::new(&self.saddle - &self.origin, curvatures, modes);
        let Some(motion) = saddle.oscillation(self.period, &self.shifted(surface))? else {
            return Ok(None);
        };
        let motion = |time| Ok(motion.at(time));
        match self.following(&motion)? {
            Some(ring) => self.on_motion(&motion, Some(ring), options).map(Some),
            None => Ok(None),
        }
    }

    /// The error of a geodesic without a start, where an oscillation about the
    /// saddle was tried as well.
    fn neither(&self, error: SaddleError) -> SaddleError {
        let ratio = self.period / self.crossover;
        if ratio > LONGEST {
            return error;
        }
        let also = |text| {
            format!(
                "{text}. At {ratio:.3} times the crossover period, no small oscillation about the saddle gives a start either"
            )
        };
        match error {
            SaddleError::Invalid(text) => SaddleError::Invalid(also(text)),
            SaddleError::Solver(text) => SaddleError::Solver(also(text)),
            error => error,
        }
    }

    /// The start with its nodes on `motion`, where `following` is the ring of
    /// [`Self::following`] on it.
    fn on_motion(
        &self,
        motion: Motion<'_>,
        following: Option<Ring>,
        options: &ThermalStartOptions,
    ) -> Result<ThermalInstantonStart, SaddleError> {
        let enough_nodes = following.as_ref().map(|(nodes, _)| nodes.len());
        let (nodes, energy_spread) = match (options.ring_nodes, following) {
            (0, Some(ring)) => ring,
            (0, None) => {
                return Err(SaddleError::Invalid(format!(
                    "a ring with {} times the usual number of nodes does not follow the motion through this barrier: its links are too long where the motion is fast",
                    1 << NODE_DOUBLINGS
                )));
            }
            (asked, _) => self.ring(motion, asked)?,
        };
        Ok(ThermalInstantonStart {
            nodes,
            enough_nodes,
            energy_spread,
            period: self.period,
            reduced_planck: self.reduced_planck,
            closure: RingClosure::Reflected,
            radius: self.radius,
            matching: None,
            geodesic: None,
            origin: self.origin.clone(),
            basis: eye(self.origin.len()),
        })
    }
}

fn sharpest_turn(path: &[Array1<f64>]) -> f64 {
    path.windows(3).map(turn).fold(0.0, f64::max)
}

/// The angle between the two links of three nodes.
fn turn(nodes: &[Array1<f64>]) -> f64 {
    let (left, right) = (&nodes[1] - &nodes[0], &nodes[2] - &nodes[1]);
    let cosine = dot(left.view(), right.view()) / (norm(left.view()) * norm(right.view()));
    acos_certified(cosine.clamp(-1.0, 1.0))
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
