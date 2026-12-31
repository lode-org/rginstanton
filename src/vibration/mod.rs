//! Energy levels of anharmonic vibrations in one to three coordinates.
//!
//! A [`Vibration`] has the Hamiltonian
//!
//! ```text
//! H = sum_a -hbar^2 / (2 m_a) d^2/dq_a^2 + V(q_1, q_2, q_3)
//! ```
//!
//! on the product of its [`Coordinate`]s, each with its own mass: a line, a period
//! such as the angle of a turn, or the distance from the origin of a plane. The
//! levels of a diatomic molecule need one line, and a bend with a stretch at a
//! saddle a plane and a line.
//!
//! [`Vibration::lowest`] and [`Vibration::below`] give the levels, and
//! [`Vibration::log_partition`] gives `ln Q` of their sum at a temperature. Each
//! result has an error.
//!
//! # Method
//!
//! The waves are band-limited: a [`VibrationGrid`] of points that carries the kinetic energy
//! `K` holds all plane waves up to it. A line has the sinc functions of its equal
//! steps \[1\], a period has Fourier functions, and a plane has for each angular
//! momentum `l` the functions
//!
//! ```text
//! u^(l/2) (1 - u) p_k(u),   u = (r/R)^2,
//! ```
//!
//! with Jacobi polynomials `p_k`, whose kinetic energy the Gauss-Legendre points in
//! `u` integrate exactly. The potential is diagonal at the points. Points with an
//! energy above `2 K` are left out. Next to a plane, and in smaller sets of functions,
//! they stay with the energy `2 K`.
//!
//! `K` starts at 2.5 times the energy that is asked for and grows by half until the
//! levels stay. The number of levels that a potential can have at an energy comes
//! from its classical phase space.
//!
//! # Error
//!
//! The error of a level has two parts and the rounding error of its matrix. Each part is
//! twice what the last changes still add when they go on as a geometric series:
//!
//! - the last three growths of `K`, with the largest part of all levels below, and
//! - the ends of the range, which come inwards by [`VibrationOptions::end_width`] of the
//!   range once and twice. Smaller steps at each end follow where this error is too large.
//!
//! A potential with a jump or a kink changes a level at random from grid to grid. What it
//! does between the points shrinks slower there than that of a smooth potential, and its
//! mean over the wave is the error then. Such levels get about three digits at most.
//!
//! Energies at given points say nothing of the potential between them. Smaller sets of
//! functions on the same points give the error there, and it holds for a potential that is
//! smooth between the points. Where a wave comes to points with an infinite energy, the
//! error also has what the place of this wall between the points can change.
//!
//! The error of `ln Q` is the mean of these errors over the levels at the temperature,
//! with the part of `Q` from levels at an end and that of all levels above the last one.
//! The latter comes from the classical phase space. A result keeps its true error when
//! [`VibrationOptions::max_points`] ends the growth before the tolerance is reached.
//!
//! A wave that comes to an end of the range has a level that depends on this end. It is
//! refused with the name of the end when the ends change it by more than
//! [`VibrationOptions::end_error`]. The options of the ends decide which levels are
//! refused, and change no level that is given.
//!
//! # Equal levels
//!
//! Levels that are equal come out as often as they are there. In a plane the
//! momenta `l` and `-l` are one [`VibrationLevel`] with the degeneracy two. Several wells
//! need nothing else: all levels of the range come out, also when the splitting of
//! two of them is below the rounding error.
//!
//! # Example
//!
//! ```
//! use ndarray::ArrayView2;
//! use rginstanton::{Coordinate, VibrationPotential, Vibration};
//!
//! # fn main() -> Result<(), rginstanton::SaddleError> {
//! let stretch = Vibration::new(&[Coordinate::line(-8.0, 8.0, 1.0)], 1.0)?;
//! let mut spring = |q: ArrayView2<f64>| Ok(q.column(0).mapv(|x| 0.5 * x * x));
//! let found = stretch.lowest(VibrationPotential::Function(&mut spring), 3)?;
//! for (n, level) in found.levels.iter().enumerate() {
//!     assert!((level.energy - (n as f64 + 0.5)).abs() <= level.error);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! \[1\] Colbert and Miller, J. Chem. Phys. 96, 1982 (1992),
//! <https://doi.org/10.1063/1.462100>.

mod classical;
mod grid;
mod solve;
mod states;

use std::f64::consts::LN_10;

use ndarray::{Array1, Array2, ArrayView2, s};
use rgsaddle::faer_eigh;
use rgsafemath_core::{exp_certified, ln_certified, sum2};

use crate::SaddleError;
use classical::Classical;
use grid::{Functions, check_coordinates};
use solve::{Along, Operator, Wanted, solve};

pub use grid::{Coordinate, VibrationGrid};
pub use states::VibrationStates;

/// `K` over the energy that is asked for, on the first grid.
const FIRST: f64 = 2.5;
/// Growth of `K` from one grid to the next.
const GROWTH: f64 = 1.5;
/// Grids after which the growth ends. The last one has 11 times the points of the first
/// one along each coordinate.
const MOST_GRIDS: usize = 13;
/// Part of `K` that the smaller sets of functions keep on points that are given.
const FEWER: f64 = 1.0 / GROWTH;
/// Part of what a short range changes below which the changes by the points do not count.
const LITTLE: f64 = 0.1;
/// Steps that have to shrink before the changes count as a geometric series.
const REGULAR: usize = 3;
/// Largest factor for the rest of a series whose changes hardly get smaller.
const SLOWEST: f64 = 20.0;
/// Parts of [`VibrationOptions::end_width`] that come off at one end after the other where
/// the full width says too little.
const SMALLER: [f64; 2] = [0.25, 0.0625];
/// How much of the last change by the points can be in a change by the ends. A single
/// change can be small by chance.
const NOISE: f64 = 5.0;
/// Most that the smallest part of a range makes of a change that the points hide.
const HIDDEN: f64 = NOISE * SLOWEST / SMALLER[1];
/// Grids that follow only to know better what the ends change.
const MORE: usize = 2;
/// Places of the survey along each of one, two and three coordinates.
const SURVEY: [usize; 3] = [1024, 96, 32];

/// The potential of a [`Vibration`].
#[non_exhaustive]
pub enum VibrationPotential<'a> {
    /// The energies at places, with a place in each row and a coordinate in each
    /// column. An energy can be infinite, which is a wall. In a plane a level whose wave
    /// comes to a wall or a jump is refused, because the points move with the end of the
    /// range, and what they change there cannot be told from what the end changes.
    ///
    /// The places are chosen here, and the grid grows until the levels stay.
    #[allow(clippy::type_complexity)]
    Function(&'a mut dyn FnMut(ArrayView2<f64>) -> Result<Array1<f64>, SaddleError>),
    /// The energies at the points of a [`VibrationGrid`] with these coordinates and `counts`,
    /// in the order of [`VibrationGrid::points`].
    ///
    /// The grid cannot grow, so the error comes from smaller sets of functions on it. An
    /// infinite energy is a wall, also in a plane, and the error is large where a wave
    /// comes to it.
    Values {
        /// Number of points of each coordinate.
        counts: &'a [usize],
        /// Energy at each point.
        energies: &'a [f64],
    },
}

/// How levels are found and when they are refused.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct VibrationOptions {
    /// Largest error at which the grid stops growing, in energy for levels and in
    /// `ln Q` for a partition function.
    ///
    /// Without a value it is `1e-9` of the height of each level above the lowest
    /// energy, and `1e-6` for `ln Q`.
    pub tolerance: Option<f64>,
    /// Part of a range that is taken off at each end, once and twice, to see what the
    /// ends change. Where this says too little, a quarter and a sixteenth of it come off
    /// at one end after the other. The default is 0.05.
    pub end_width: f64,
    /// Largest part of the height of a level above the lowest energy that the ends may
    /// change. A level that they change more is refused. The default is `1e-4`.
    pub end_error: f64,
    /// Largest part of `Q` from levels that the ends change more than
    /// [`Self::end_error`]. This part is in the error of `ln Q`. The default is 0.01.
    pub end_weight: f64,
    /// Most points of a product grid. The default is 65536.
    pub max_points: usize,
    /// Most levels below the energy of a request. The default is 5000.
    pub max_levels: usize,
    /// Largest grid whose whole matrix is diagonalized. A larger one has its levels
    /// from Lanczos vectors. The default is 800.
    ///
    /// Up to eight times this size the matrix is also taken when more than an eighth
    /// of its levels are asked for.
    pub dense_points: usize,
    /// Whether the waves of the levels, or the density of a partition function, are
    /// kept. The default is no.
    pub states: bool,
}

impl Default for VibrationOptions {
    fn default() -> Self {
        Self {
            tolerance: None,
            end_width: 0.05,
            end_error: 1e-4,
            end_weight: 0.01,
            max_points: 65_536,
            max_levels: 5_000,
            dense_points: 800,
            states: false,
        }
    }
}

with_setters!(VibrationOptions {
    with_tolerance => tolerance: opt f64,
    with_end_width => end_width: val f64,
    with_end_error => end_error: val f64,
    with_end_weight => end_weight: val f64,
    with_max_points => max_points: val usize,
    with_max_levels => max_levels: val usize,
    with_dense_points => dense_points: val usize,
    with_states => states: val bool,
});

impl VibrationOptions {
    fn check(&self) -> Result<(), SaddleError> {
        let invalid = |what: &str| Err(SaddleError::Invalid(what.into()));
        if !self
            .tolerance
            .is_none_or(|own| own.is_finite() && own > 0.0)
        {
            return invalid("the tolerance of a level has to be finite and positive");
        }
        if !(self.end_width > 0.0 && self.end_width < 0.25) {
            return invalid("end_width has to be between 0 and 0.25");
        }
        if !(self.end_error > 0.0 && self.end_error < 1.0) {
            return invalid("end_error has to be between 0 and 1");
        }
        if !(self.end_weight > 0.0 && self.end_weight < 1.0) {
            return invalid("end_weight has to be between 0 and 1");
        }
        Ok(())
    }
}

/// One energy level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VibrationLevel {
    /// Energy on the scale of the potential.
    pub energy: f64,
    /// Estimated error of the energy.
    pub error: f64,
    /// Part of the error from the ends of the range.
    pub range_error: f64,
    /// Angular momentum in the plane, or zero without a plane.
    pub momentum: usize,
    /// Number of states: two for a momentum above zero, and one otherwise.
    pub degeneracy: usize,
}

/// Levels in ascending order.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct VibrationLevels {
    /// The levels.
    pub levels: Vec<VibrationLevel>,
    /// Their waves, when [`VibrationOptions::states`] asks for them.
    pub states: Option<VibrationStates>,
    /// Number of points of each coordinate of the last grid.
    pub counts: Vec<usize>,
    /// Places where the potential was taken.
    pub evaluations: usize,
}

/// The partition function `Q = sum_n exp(-E_n / (k_B T))` of a [`Vibration`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LogPartition {
    /// `ln Q`, with the energies on the scale of the potential.
    pub value: f64,
    /// Estimated error of `ln Q`.
    pub error: f64,
    /// Lowest level.
    pub ground: VibrationLevel,
    /// Number of states in the sum.
    pub states: usize,
    /// Part of `Q` from levels at an end of a range. The error has it.
    pub end_weight: f64,
    /// Probability of each point of [`Self::grid`] over its weight, when
    /// [`VibrationOptions::states`] asks for it.
    ///
    /// The mean of a function at the temperature is the sum of its values times the
    /// density times [`VibrationGrid::weights`].
    pub density: Option<Array1<f64>>,
    /// The last grid.
    pub grid: VibrationGrid,
    /// Places where the potential was taken.
    pub evaluations: usize,
}

/// A vibration in one to three coordinates, each with its own mass.
#[derive(Clone, Debug, PartialEq)]
pub struct Vibration {
    coordinates: Vec<Coordinate>,
    hbar: f64,
    options: VibrationOptions,
}

/// What a request asks for.
#[derive(Clone, Copy)]
struct Request {
    /// All levels below this energy.
    below: f64,
    /// And at least this number of states.
    count: usize,
}

/// A level of one grid.
#[derive(Clone, Debug)]
struct Found {
    momentum: usize,
    energy: f64,
    residual: f64,
    /// Probability at the lower and the upper end of each coordinate.
    ends: Vec<[f64; 2]>,
    /// Mean of what the potential does between the points.
    between: f64,
    /// The same for a step at the points with an infinite energy.
    wall: f64,
    /// At all points, times the roots of their weights.
    amplitudes: Option<Vec<f64>>,
}

impl Found {
    fn degeneracy(&self) -> usize {
        if self.momentum == 0 { 1 } else { 2 }
    }
}

/// What a grid is asked for, with what is known from the grids before.
struct Asked {
    request: Request,
    /// Energy up to which the levels are expected.
    expected: f64,
    /// Expected number of levels.
    number: usize,
    /// Least number of levels of each momentum, so that each level has its partner on
    /// another grid.
    by_momentum: Vec<usize>,
}

/// Solves the grid with these points of these coordinates that carries a kinetic energy.
type Solve<'a> =
    dyn FnMut(&[Coordinate], &[usize], f64, &Asked, bool) -> Result<Solved, SaddleError> + 'a;

/// The changes of a level from grid to grid, with the latest first.
#[derive(Default)]
struct Series {
    changes: Vec<f64>,
    /// What a jump of the potential between two points can still change. It is zero for a
    /// smooth potential.
    jump: f64,
    /// What the place of a wall between two given points can still change.
    wall: f64,
}

impl Series {
    fn is_missing(&self) -> bool {
        self.changes.first().is_none_or(|last| !last.is_finite())
    }

    /// What finer grids still change. Changes up to `noise` are rounding errors.
    ///
    /// Changes that shrink by [`GROWTH`] or more at each step go on as a geometric series.
    /// A single one can be small by chance, so the last counts at least as much as the two
    /// before it let expect. Where they do not shrink yet, the largest of all changes
    /// decides, made smaller by the root of the growth at each step.
    fn rest(&self, noise: f64) -> f64 {
        self.rest_by_changes(noise).max(self.wall)
    }

    fn rest_by_changes(&self, noise: f64) -> f64 {
        if self.is_missing() {
            return f64::INFINITY;
        }
        let last = self.changes[0];
        if self.jump > noise {
            return last.max(self.jump);
        }
        if self.changes.iter().take(2).all(|own| *own <= noise) {
            return last;
        }
        let mut ratio = f64::INFINITY;
        for pair in self.changes.windows(2).take(REGULAR) {
            ratio = ratio.min(pair[1] / pair[0]);
        }
        if ratio.is_finite() && ratio >= GROWTH {
            let expected = match self.changes[..] {
                [_, before, first, ..] => before * before / first,
                _ => 0.0,
            };
            return last.max(expected) * (1.0 / (ratio - 1.0)).max(1.0);
        }
        let slow = GROWTH.sqrt();
        let largest =
            (self.changes.iter().rev()).fold(0.0_f64, |largest, own| own.max(largest / slow));
        largest / (slow - 1.0)
    }
}

/// The levels of one grid in ascending order.
struct Solved {
    found: Vec<Found>,
    grid: VibrationGrid,
    /// Lowest energy at a point.
    lowest: f64,
    rounding: f64,
}

impl Solved {
    /// How many levels each momentum has.
    fn by_momentum(&self) -> Vec<usize> {
        let most = self.found.iter().map(|own| own.momentum + 1).max();
        let mut counts = vec![0; most.unwrap_or(0)];
        for own in &self.found {
            counts[own.momentum] += 1;
        }
        counts
    }

    /// For each level the place of the one with its momentum and number in `other`.
    fn partners(&self, other: &Self) -> Vec<Option<usize>> {
        let mut seen = vec![0; self.by_momentum().len()];
        (self.found.iter())
            .map(|own| {
                let number = seen[own.momentum];
                seen[own.momentum] += 1;
                (other.found.iter().enumerate())
                    .filter(|(_, level)| level.momentum == own.momentum)
                    .nth(number)
                    .map(|(place, _)| place)
            })
            .collect()
    }

    /// Change of each level from its partner in `other`.
    fn changes(&self, other: &Self) -> Vec<f64> {
        (self.found.iter().zip(self.partners(other)))
            .map(|(own, partner)| {
                partner.map_or(f64::INFINITY, |place| {
                    (own.energy - other.found[place].energy).abs()
                })
            })
            .collect()
    }

    /// The changes of each level up to that from `other`, whose levels had the changes
    /// `before`.
    ///
    /// What the potential does between the points gets smaller with the fourth power of
    /// their spacing where it is smooth, with the first power at a jump, and with the
    /// second at a kink. A jump changes a level at random from grid to grid, so its size
    /// comes from the potential and not from the changes.
    fn series(&self, other: &Self, before: &[Series]) -> Vec<Series> {
        let finer = (self.grid.counts().iter().zip(other.grid.counts()))
            .map(|(own, other)| *own as f64 / other as f64)
            .fold(1.0, f64::max);
        let smooth = finer.powi(3);
        (self.found.iter().zip(self.changes(other)))
            .zip(self.partners(other))
            .map(|((own, change), partner)| {
                let earlier = partner.and_then(|place| before.get(place));
                let earlier = earlier.map_or(&[][..], |own| &own.changes[..]);
                let is_rough = finer > 1.0
                    && partner
                        .is_some_and(|place| other.found[place].between < smooth * own.between);
                Series {
                    changes: [&[change], earlier].concat(),
                    jump: if is_rough { own.between } else { 0.0 },
                    wall: 0.0,
                }
            })
            .collect()
    }

    /// What finer grids still change of each level. A change far below what a short range
    /// adds is left to it: the ends of a grid lie within one spacing of those of the range,
    /// and move with it.
    fn rests(&self, series: &[Series], ranges: &[f64]) -> Vec<f64> {
        (series.iter().enumerate())
            .map(|(at, own)| {
                let range = ranges.get(at).copied().unwrap_or_default();
                own.rest(self.rounding.max(LITTLE * range))
            })
            .collect()
    }

    /// What the range beyond the ends still changes, from the levels without one and
    /// without two parts of it.
    ///
    /// The two changes are a geometric series. A change up to the last one in `series` can
    /// come from the points, and counts as it is for the full width. Else the series is
    /// taken as slow as [`NOISE`] times this last change allows.
    fn ranges(&self, shorter: &Self, shortest: &Self, series: &[Series], part: f64) -> Vec<f64> {
        let before = shorter.changes(shortest);
        let changes = self.changes(shorter).into_iter();
        (changes.zip(self.partners(shorter)).zip(series))
            .map(|((change, partner), series)| {
                let Some(place) = partner else {
                    return f64::INFINITY;
                };
                let hidden = series.changes[0].max(self.rounding);
                if change <= hidden && part == 1.0 {
                    return change;
                }
                let change = change + NOISE * hidden;
                let less = (before[place] - NOISE * hidden) / change - 1.0;
                change * (1.0 / less.max(part / SLOWEST)).max(1.0)
            })
            .collect()
    }

    /// The error of each level: twice the largest of the `rests` of it and of all below
    /// it, with its residual and the rounding error.
    fn errors(&self, rests: &[f64]) -> Vec<f64> {
        let mut largest = 0.0_f64;
        (self.found.iter().zip(rests))
            .map(|(own, rest)| {
                largest = largest.max(*rest);
                2.0 * largest + own.residual + self.rounding
            })
            .collect()
    }
}

/// Energy of the state number `count`.
fn top_of(found: &[Found], count: usize) -> Option<f64> {
    let mut states = 0;
    found.iter().find_map(|own| {
        states += own.degeneracy();
        (states >= count).then_some(own.energy)
    })
}

/// Whether a place belongs to the lower or the upper end of a coordinate.
///
/// An end without a width has no places.
fn at_ends(own: &Coordinate, x: f64, widths: [f64; 2]) -> [bool; 2] {
    let [from, to] = own.range();
    let is_at = [
        widths[0] > 0.0 && x <= from + widths[0] * (to - from),
        widths[1] > 0.0 && x >= to - widths[1] * (to - from),
    ];
    match own {
        Coordinate::Line { .. } => is_at,
        Coordinate::Periodic { .. } => [false; 2],
        Coordinate::Plane { .. } => [false, is_at[1]],
    }
}

/// Distance of the potential at each point from the cubic through two neighbours on each
/// side, summed over the coordinates. A period goes on at its start, and the two points at
/// another end have none.
fn misfit(grid: &VibrationGrid, potential: &[f64]) -> Vec<f64> {
    let counts = grid.counts();
    let mut misfit = vec![0.0; potential.len()];
    for (axis, own) in grid.coordinates().iter().enumerate() {
        let count = counts[axis];
        if count < 5 {
            continue;
        }
        let behind: usize = counts[axis + 1..].iter().product();
        let places = grid.places(axis);
        let length = own.length();
        let is_period = matches!(own, Coordinate::Periodic { .. });
        // The neighbours of each point, with their shares in the cubic.
        let cubics: Vec<Option<[(usize, f64); 4]>> = (0..count)
            .map(|at| {
                if !is_period && !(2..count - 2).contains(&at) {
                    return None;
                }
                let around = [count - 2, count - 1, 1, 2].map(|by| (at + by) % count);
                let away = around.map(|own| {
                    let away = places[own] - places[at];
                    if is_period {
                        away - length * (away / length).round()
                    } else {
                        away
                    }
                });
                Some(std::array::from_fn(|i| {
                    let share = (0..4).filter(|other| *other != i);
                    let share = share.map(|other| away[other] / (away[other] - away[i]));
                    (around[i], share.product())
                }))
            })
            .collect();
        for (point, misfit) in misfit.iter_mut().enumerate() {
            let at = point / behind % count;
            let Some(cubic) = &cubics[at] else {
                continue;
            };
            let first = point - at * behind;
            let cubic: f64 = (cubic.iter())
                .map(|(own, share)| share * potential[first + own * behind])
                .sum();
            *misfit += (potential[point] - cubic).abs();
        }
    }
    misfit
}

/// The waves of a kinetic energy up to `most`.
fn up_to_energy(kinetic: Array2<f64>, most: f64) -> Result<Functions, SaddleError> {
    let (energies, waves) = faer_eigh(&kinetic)?;
    let kept = energies
        .iter()
        .take_while(|own| **own <= most)
        .count()
        .max(1);
    Ok(Functions {
        values: waves.slice(s![.., ..kept]).to_owned(),
        kinetic: energies.slice(s![..kept]).to_owned(),
    })
}

/// The potential, with what is asked of it.
struct Source<'a> {
    potential: VibrationPotential<'a>,
    evaluations: usize,
}

impl<'a> Source<'a> {
    fn new(potential: VibrationPotential<'a>) -> Self {
        Self {
            potential,
            evaluations: 0,
        }
    }

    fn energies(&mut self, grid: &VibrationGrid) -> Result<Array1<f64>, SaddleError> {
        let energies = match &mut self.potential {
            VibrationPotential::Values { energies, .. } => {
                self.evaluations = grid.len();
                Array1::from(energies.to_vec())
            }
            VibrationPotential::Function(of) => {
                self.evaluations += grid.len();
                of(grid.points().view())?
            }
        };
        if energies.len() != grid.len() {
            return Err(SaddleError::Shape(format!(
                "{} places have {} energies",
                grid.len(),
                energies.len()
            )));
        }
        if energies
            .iter()
            .any(|own| own.is_nan() || *own == f64::NEG_INFINITY)
        {
            return Err(SaddleError::NonFinite("the potential of a vibration"));
        }
        Ok(energies)
    }
}

/// Levels with their errors.
struct Settled {
    solved: Solved,
    errors: Vec<f64>,
    /// Part of the errors from the ends of the range.
    ranges: Vec<f64>,
    /// What points that are given can hide of a change by the ends. It is zero for a grid
    /// that grows.
    hidden: Vec<f64>,
}

impl Settled {
    fn new(solved: Solved, series: &[Series], ranges: Vec<f64>) -> Self {
        let rests = &solved.rests(series, &ranges);
        Self {
            hidden: vec![0.0; series.len()],
            errors: solved.errors(rests),
            ranges: ranges.iter().map(|own| 2.0 * own).collect(),
            solved,
        }
    }

    /// The level at `place`.
    fn level(&self, place: usize) -> VibrationLevel {
        let own = &self.solved.found[place];
        VibrationLevel {
            energy: own.energy,
            error: self.errors[place] + self.ranges[place],
            range_error: self.ranges[place],
            momentum: own.momentum,
            degeneracy: own.degeneracy(),
        }
    }

    /// Without the levels that were there only as partners.
    fn only(mut self, request: Request) -> Self {
        let mut states = 0;
        let kept = (self.solved.found.iter())
            .take_while(|own| {
                let asked_for = own.energy < request.below || states < request.count;
                states += own.degeneracy();
                asked_for
            })
            .count();
        self.solved.found.truncate(kept);
        self.errors.truncate(kept);
        self.ranges.truncate(kept);
        self.hidden.truncate(kept);
        self
    }
}

/// What one grid is solved with.
struct Mesh<'a> {
    grid: VibrationGrid,
    energies: &'a [f64],
    /// Kinetic energy that the points of each coordinate carry.
    carried: Vec<f64>,
    /// Kinetic energy up to which the functions of each coordinate go, where they are
    /// fewer than the points.
    up_to: Option<Vec<f64>>,
    /// Energy of a wall.
    wall: f64,
    keep_waves: bool,
}

impl Vibration {
    /// A vibration in these coordinates.
    ///
    /// # Errors
    ///
    /// Without one to three coordinates that have a finite range and a positive mass,
    /// with more than one plane, or without a positive `hbar`.
    pub fn new(coordinates: &[Coordinate], hbar: f64) -> Result<Self, SaddleError> {
        check_coordinates(coordinates)?;
        if !(hbar.is_finite() && hbar > 0.0) {
            return Err(SaddleError::Invalid(format!(
                "hbar has to be finite and positive, not {hbar}"
            )));
        }
        Ok(Self {
            coordinates: coordinates.to_vec(),
            hbar,
            options: VibrationOptions::default(),
        })
    }

    /// The same vibration with other options.
    #[must_use]
    pub fn with_options(mut self, options: VibrationOptions) -> Self {
        self.options = options;
        self
    }

    /// The coordinates.
    #[must_use]
    pub fn coordinates(&self) -> &[Coordinate] {
        &self.coordinates
    }

    /// The levels of the lowest `count` states.
    ///
    /// The two momenta of a level in a plane are two states, and both are there when
    /// one of them is among the lowest.
    ///
    /// # Errors
    ///
    /// When a level comes to an end of the range, when the points cannot hold the
    /// levels, or when the potential fails, is NaN or is minus infinity.
    pub fn lowest(
        &self,
        potential: VibrationPotential<'_>,
        count: usize,
    ) -> Result<VibrationLevels, SaddleError> {
        if count == 0 {
            return Err(SaddleError::Invalid(
                "at least one level has to be asked for".into(),
            ));
        }
        self.levels(
            potential,
            Request {
                below: f64::NEG_INFINITY,
                count,
            },
        )
    }

    /// All levels below `energy`, which can be none.
    ///
    /// # Errors
    ///
    /// As for [`Self::lowest`], and when there are more than
    /// [`VibrationOptions::max_levels`].
    pub fn below(
        &self,
        potential: VibrationPotential<'_>,
        energy: f64,
    ) -> Result<VibrationLevels, SaddleError> {
        if !energy.is_finite() {
            return Err(SaddleError::NonFinite("the energy below which levels are"));
        }
        self.levels(
            potential,
            Request {
                below: energy,
                count: 0,
            },
        )
    }

    fn levels(
        &self,
        potential: VibrationPotential<'_>,
        request: Request,
    ) -> Result<VibrationLevels, SaddleError> {
        self.options.check()?;
        let mut source = Source::new(potential);
        let goal = |solved: &Solved, errors: &[f64]| {
            (solved.found.iter().zip(errors)).all(|(own, error)| {
                let tolerance = (self.options.tolerance)
                    .unwrap_or_else(|| 1e-9 * (own.energy - solved.lowest).abs());
                *error <= tolerance.max(2.0 * solved.rounding)
            })
        };
        let classical = self.survey(&mut source)?;
        let settled = self.settle(&mut source, &classical, request, &goal, self.options.states)?;
        self.check_ends(&settled)?;
        let levels = (0..settled.errors.len())
            .map(|place| settled.level(place))
            .collect();
        let mut solved = settled.solved;
        let states = self
            .options
            .states
            .then(|| VibrationStates::new(&solved.grid, &mut solved.found));
        Ok(VibrationLevels {
            levels,
            states,
            counts: solved.grid.counts(),
            evaluations: source.evaluations,
        })
    }

    /// `ln Q` at a temperature.
    ///
    /// The sum has all levels up to where the classical part of those above is within
    /// the tolerance.
    ///
    /// # Errors
    ///
    /// As for [`Self::lowest`], when more than [`VibrationOptions::end_weight`] of `Q`
    /// comes from levels at an end of the range, and when more than
    /// [`VibrationOptions::max_levels`] take part.
    pub fn log_partition(
        &self,
        potential: VibrationPotential<'_>,
        temperature: f64,
        boltzmann: f64,
    ) -> Result<LogPartition, SaddleError> {
        self.options.check()?;
        let beta = 1.0 / (boltzmann * temperature);
        if !(boltzmann > 0.0 && temperature > 0.0 && beta.is_finite() && beta > 0.0) {
            return Err(SaddleError::Invalid(format!(
                "a partition function needs a positive temperature and a positive Boltzmann \
                 constant, not {temperature} and {boltzmann}"
            )));
        }
        let tolerance = self.options.tolerance.unwrap_or(1e-6);
        let mut source = Source::new(potential);
        let classical = self.survey(&mut source)?;
        let one = Request {
            below: f64::NEG_INFINITY,
            count: 1,
        };
        let near = |solved: &Solved, errors: &[f64]| {
            (solved.found.iter().zip(errors))
                .all(|(own, error)| *error <= 1e-3 * (own.energy - solved.lowest))
        };
        let ground = self.settle(&mut source, &classical, one, &near, false)?;
        self.check_ends(&ground)?;
        let ground = ground.solved.found[0].energy;

        // The first level left out has a hundredth of the tolerance before its number.
        let mut height = ln_certified(100.0 / tolerance.min(1.0));
        let above = |height: f64| {
            exp_certified(beta * (ground - classical.lowest))
                * classical.above(ground + height / beta, beta)
        };
        while above(height) > 0.1 * tolerance && height < 700.0 {
            height += LN_10;
        }
        let mut top = ground + height / beta;
        if let Some(most) = self.carried(&source) {
            top = top.min(classical.lowest + most);
            height = beta * (top - ground);
        }
        let request = Request {
            below: top,
            count: 1,
        };
        let sum = |solved: &Solved| {
            let first = solved.found[0].energy;
            let weights: Vec<f64> = (solved.found.iter())
                .map(|own| own.degeneracy() as f64 * exp_certified(-beta * (own.energy - first)))
                .collect();
            let all = sum2(&weights);
            (weights, all)
        };
        let mean = |(weights, all): &(Vec<f64>, f64), errors: &[f64]| {
            let parts: Vec<f64> = (weights.iter().zip(errors))
                .map(|(weight, error)| weight / all * beta * error)
                .collect();
            sum2(&parts)
        };
        let goal = |solved: &Solved, errors: &[f64]| {
            mean(&sum(solved), errors) <= (0.5 * tolerance).max(2.0 * beta * solved.rounding)
        };
        let settled = self.settle(&mut source, &classical, request, &goal, self.options.states)?;
        let sums = sum(&settled.solved);
        let at_end: Vec<bool> = (0..settled.errors.len())
            .map(|place| self.is_at_end(&settled, place))
            .collect();
        // A level at an end can be missing in the true sum, so its whole weight is an error.
        let ranges: Vec<f64> = (settled.ranges.iter().zip(&at_end))
            .map(|(own, at_end)| if *at_end { 0.0 } else { *own })
            .collect();
        let of_levels = mean(&sums, &settled.errors) + mean(&sums, &ranges);
        let (weights, all) = sums;
        let end_weight = (weights.iter().zip(&at_end))
            .filter(|(_, at_end)| **at_end)
            .map(|(weight, _)| weight / all)
            .sum::<f64>();
        let found = &settled.solved.found;
        if end_weight > self.options.end_weight {
            let first = at_end.iter().position(|own| *own).unwrap_or(0);
            return Err(SaddleError::Invalid(format!(
                "{:.2} % of the partition function comes from levels at an end of the range, \
                 where {:.2} % are allowed. {}",
                100.0 * end_weight,
                100.0 * self.options.end_weight,
                self.at_end(&settled, first)
            )));
        }
        // The first level that is left out can be at the end of the sum, with as many equal
        // ones as there are states within `k_B T` below it, and one more.
        let last = found[found.len() - 1].energy - 1.0 / beta;
        let next: usize = (found.iter().rev())
            .take_while(|own| own.energy >= last)
            .map(Found::degeneracy)
            .sum();
        let left_out = (above(height) + (next + 1) as f64 * exp_certified(-height)) / all;
        let density = self.options.states.then(|| {
            let mut density = Array1::zeros(settled.solved.grid.len());
            for (own, weight) in found.iter().zip(&weights) {
                if let Some(amplitudes) = &own.amplitudes {
                    for (sum, own) in density.iter_mut().zip(amplitudes) {
                        *sum += weight / all * own * own;
                    }
                }
            }
            density / settled.solved.grid.weights()
        });
        Ok(LogPartition {
            value: ln_certified(all) - beta * found[0].energy,
            error: of_levels + end_weight + left_out + f64::EPSILON * weights.len() as f64,
            ground: settled.level(0),
            states: found.iter().map(Found::degeneracy).sum(),
            end_weight,
            density,
            grid: settled.solved.grid,
            evaluations: source.evaluations,
        })
    }

    /// Kinetic energy that points which are given carry along each coordinate.
    fn carried(&self, source: &Source<'_>) -> Option<f64> {
        let VibrationPotential::Values { counts, .. } = source.potential else {
            return None;
        };
        (self.coordinates.iter().zip(counts))
            .map(|(own, count)| own.carried(*count, self.hbar))
            .reduce(f64::min)
    }

    fn has_plane(&self) -> bool {
        self.coordinates.iter().any(Coordinate::is_plane)
    }

    fn has_ends(&self) -> bool {
        !(self.coordinates.iter()).all(|own| matches!(own, Coordinate::Periodic { .. }))
    }

    /// Whether the ends of the range change the level at `place` too much.
    fn is_at_end(&self, settled: &Settled, place: usize) -> bool {
        let height = settled.solved.found[place].energy - settled.solved.lowest;
        let least = 2.0 * settled.solved.rounding;
        settled.ranges[place] > (self.options.end_error * height).max(least)
    }

    fn check_ends(&self, settled: &Settled) -> Result<(), SaddleError> {
        match (0..settled.errors.len()).find(|place| self.is_at_end(settled, *place)) {
            None => Ok(()),
            Some(place) => Err(SaddleError::Invalid(self.at_end(settled, place))),
        }
    }

    /// Which end a level comes to.
    fn at_end(&self, settled: &Settled, place: usize) -> String {
        let own = &settled.solved.found[place];
        let (coordinate, end, _) = (own.ends.iter().enumerate())
            .flat_map(|(i, ends)| [(i, 0, ends[0]), (i, 1, ends[1])])
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap_or_default();
        format!(
            "The range is not enough: its ends change the level at {:.6e} by about {:.1e}, where \
             {:.1e} of its height above the lowest energy is allowed. Its wave is largest at the \
             {} end {} of coordinate {coordinate}. {}",
            own.energy,
            settled.ranges[place],
            self.options.end_error,
            ["lower", "upper"][end],
            self.coordinates[coordinate].range()[end],
            if settled.ranges[place] < settled.hidden[place] {
                "More points can tell this better. Else move this end outwards, or ask for lower levels"
            } else {
                "Move this end outwards, or ask for lower levels"
            }
        )
    }

    fn survey(&self, source: &mut Source<'_>) -> Result<Classical, SaddleError> {
        let grid = match &source.potential {
            VibrationPotential::Values { counts, energies } => {
                let grid = VibrationGrid::new(&self.coordinates, counts)?;
                if energies.len() != grid.len() {
                    return Err(SaddleError::Shape(format!(
                        "a grid of {} points has {} energies",
                        grid.len(),
                        energies.len()
                    )));
                }
                grid
            }
            VibrationPotential::Function(_) => {
                let own = SURVEY[self.coordinates.len() - 1];
                Classical::places(&self.coordinates, &vec![own; self.coordinates.len()])?
            }
        };
        let energies = source.energies(&grid)?;
        Classical::new(
            &self.coordinates,
            energies.view(),
            grid.weights().view(),
            self.hbar,
        )
    }

    /// The levels of a request with their errors, on a grid that grows until `goal` is
    /// reached.
    fn settle(
        &self,
        source: &mut Source<'_>,
        classical: &Classical,
        request: Request,
        goal: &dyn Fn(&Solved, &[f64]) -> bool,
        keep_waves: bool,
    ) -> Result<Settled, SaddleError> {
        let number = classical.count(request.below).max(request.count as f64);
        if number > self.options.max_levels as f64 {
            return Err(SaddleError::Invalid(format!(
                "about {number:.0} levels are asked for, and max_levels is {}",
                self.options.max_levels
            )));
        }
        let expected = classical.energy(number.max(1.0))?.max(request.below);
        let asked = Asked {
            request,
            expected,
            number: number as usize + 1,
            by_momentum: Vec::new(),
        };
        let settled = match source.potential {
            VibrationPotential::Values { .. } => {
                self.settle_values(source, classical.lowest, asked, goal, keep_waves)?
            }
            VibrationPotential::Function(_) => {
                self.settle_function(source, classical.lowest, asked, goal, keep_waves)?
            }
        };
        let settled = settled.only(request);
        // The classical number is an estimate, and equal wells can have more levels.
        let states: usize = settled.solved.found.iter().map(Found::degeneracy).sum();
        if request.below.is_finite() && states > self.options.max_levels {
            return Err(SaddleError::Invalid(format!(
                "{states} levels are below {:.6e}, and max_levels is {}",
                request.below, self.options.max_levels
            )));
        }
        Ok(settled)
    }

    fn settle_function(
        &self,
        source: &mut Source<'_>,
        lowest: f64,
        mut asked: Asked,
        goal: &dyn Fn(&Solved, &[f64]) -> bool,
        keep_waves: bool,
    ) -> Result<Settled, SaddleError> {
        let counts = |kinetic: f64| -> Vec<usize> {
            (self.coordinates.iter())
                .map(|own| own.count(kinetic, self.hbar))
                .collect()
        };
        let fits = |counts: &[usize]| {
            (counts.iter())
                .try_fold(1_usize, |all, own| all.checked_mul(*own))
                .is_some_and(|all| all <= self.options.max_points)
        };
        let mut solve = |coordinates: &[Coordinate],
                         points: &[usize],
                         kinetic: f64,
                         asked: &Asked,
                         waves: bool| {
            let grid = VibrationGrid::new(coordinates, points)?;
            let energies = source.energies(&grid)?;
            let bottom = energies.fold(lowest, |low, own| low.min(*own));
            let energies = energies.to_vec();
            let mesh = Mesh {
                carried: vec![kinetic; coordinates.len()],
                up_to: None,
                wall: bottom + 2.0 * kinetic,
                energies: &energies,
                grid,
                keep_waves: waves,
            };
            self.solve(mesh, asked)
        };
        let too_many = |kinetic: f64, energy: f64| {
            SaddleError::Invalid(format!(
                "the levels up to {energy:.6e} need a grid of {:?} points, and max_points is {}",
                counts(kinetic),
                self.options.max_points
            ))
        };
        let shortened = |solve: &mut Solve<'_>,
                         solved: &Solved,
                         kinetic: f64,
                         asked: &Asked,
                         series: &[Series]| {
            let points = solved.grid.counts();
            self.by_ends(solved, series, goal, &SMALLER, |times, widths| {
                let (short, points): (Vec<Coordinate>, Vec<usize>) =
                    (self.coordinates.iter().zip(&points).zip(widths))
                        .map(|((own, count), widths)| own.inwards(times, *widths, *count))
                        .unzip();
                solve(&short, &points, kinetic, asked, false)
            })
        };
        let mut kinetic = FIRST * (asked.expected - lowest);
        if !fits(&counts(kinetic)) {
            return Err(too_many(kinetic, asked.expected));
        }
        let mut solved = solve(
            &self.coordinates,
            &counts(kinetic),
            kinetic,
            &asked,
            keep_waves,
        )?;
        let mut series: Vec<Series> = Vec::new();
        let mut by_range: Vec<f64> = Vec::new();
        let mut range_known_at = 0.0;
        let mut more = MORE;
        for _ in 1..MOST_GRIDS {
            // A level above the energy that its number let expect needs a finer grid.
            if let Some(top) = top_of(&solved.found, asked.request.count.max(1)) {
                asked.expected = asked.expected.max(top);
            }
            asked.by_momentum = solved.by_momentum();
            let least = FIRST * (asked.expected - lowest.min(solved.lowest));
            let is_too_coarse = kinetic < 0.99 * least;
            let next = (GROWTH * kinetic).max(least);
            if !fits(&counts(next)) {
                if is_too_coarse {
                    return Err(too_many(least, asked.expected));
                }
                break;
            }
            let finer = solve(&self.coordinates, &counts(next), next, &asked, keep_waves)?;
            series = finer.series(&solved, &series);
            solved = finer;
            kinetic = next;
            if series.iter().any(|own| own.changes.len() < 3) {
                continue;
            }
            if self.has_ends() && by_range.len() != series.len() {
                by_range = shortened(&mut solve, &solved, kinetic, &asked, &series)?;
                range_known_at = kinetic;
            }
            let rests = solved.rests(&series, &by_range);
            // A finer grid adds nothing below the rounding error, and does not halve the
            // error where a short range changes more than the points.
            let is_less = |(at, rest): (usize, &f64)| {
                let range = by_range.get(at).copied().unwrap_or_default();
                rest.is_finite() && *rest <= solved.rounding.max(range)
            };
            if !goal(&solved, &solved.errors(&rests)) && !rests.iter().enumerate().all(is_less) {
                continue;
            }
            if !self.has_ends() {
                break;
            }
            if range_known_at < kinetic {
                by_range = shortened(&mut solve, &solved, kinetic, &asked, &series)?;
                range_known_at = kinetic;
            }
            // What the ends change is known no better than the points allow.
            let is_blurred = (by_range.iter().zip(&series)).any(|(range, series)| {
                let last = series.changes[0];
                last > solved.rounding && *range > last && *range < HIDDEN * last
            });
            let errors: Vec<f64> = by_range.iter().map(|own| 2.0 * own).collect();
            if !is_blurred || goal(&solved, &errors) || more == 0 {
                break;
            }
            more -= 1;
        }
        asked.by_momentum = solved.by_momentum();
        if series.is_empty() {
            let coarse = kinetic / GROWTH;
            let points = counts(coarse);
            let coarser = solve(&self.coordinates, &points, coarse, &asked, false)?;
            series = solved.series(&coarser, &[]);
        }
        if let Some(place) = series.iter().position(Series::is_missing) {
            return Err(SaddleError::Invalid(format!(
                "the level at {:.6e} is missing on a smaller grid, so it has no error, and \
                 max_points is {}",
                solved.found[place].energy, self.options.max_points
            )));
        }
        let is_known = range_known_at == kinetic && by_range.len() == series.len();
        let ranges = if is_known {
            by_range
        } else if self.has_ends() {
            shortened(&mut solve, &solved, kinetic, &asked, &series)?
        } else {
            vec![0.0; solved.found.len()]
        };
        Ok(Settled::new(solved, &series, ranges))
    }

    fn settle_values(
        &self,
        source: &mut Source<'_>,
        lowest: f64,
        mut asked: Asked,
        goal: &dyn Fn(&Solved, &[f64]) -> bool,
        keep_waves: bool,
    ) -> Result<Settled, SaddleError> {
        let VibrationPotential::Values { counts, .. } = source.potential else {
            return Err(SaddleError::Solver("a grid without its energies".into()));
        };
        let grid = VibrationGrid::new(&self.coordinates, counts)?;
        let carried: Vec<f64> = (self.coordinates.iter().zip(counts))
            .map(|(own, count)| own.carried(*count, self.hbar))
            .collect();
        let energies = source.energies(&grid)?.to_vec();
        let wall = lowest + 2.0 * carried.iter().sum::<f64>();
        let without_ends = |times: usize, widths: &[[f64; 2]]| -> Vec<f64> {
            let is_outer: Vec<Vec<bool>> = (self.coordinates.iter().zip(widths).enumerate())
                .map(|(axis, (own, widths))| {
                    let widths = widths.map(|own| times as f64 * own);
                    let places = grid.places(axis);
                    let mut is_outer: Vec<bool> = (places.iter())
                        .map(|x| at_ends(own, *x, widths).contains(&true))
                        .collect();
                    // The functions of a plane go on to its end, so that one point less is
                    // a weak wall.
                    let inner = is_outer.iter().filter(|own| !**own).count();
                    if own.is_plane() && inner > 1 && widths[1] > 0.0 {
                        is_outer[inner - 1] = true;
                    }
                    is_outer
                })
                .collect();
            let counts = grid.counts();
            (energies.iter().enumerate())
                .map(|(point, energy)| {
                    let mut rest = point;
                    let is_outer = (counts.iter().zip(&is_outer).rev()).any(|(count, is_outer)| {
                        let at = rest % count;
                        rest /= count;
                        is_outer[at]
                    });
                    if is_outer { f64::INFINITY } else { *energy }
                })
                .collect()
        };
        let solve = |energies: &[f64], share: f64, keep_waves: bool, asked: &Asked| {
            let mesh = Mesh {
                grid: grid.clone(),
                energies,
                carried: carried.clone(),
                up_to: (share < 1.0).then(|| carried.iter().map(|own| share * own).collect()),
                wall,
                keep_waves,
            };
            self.solve(mesh, asked)
        };
        let solved = solve(&energies, 1.0, keep_waves, &asked)?;
        let top = solved.found.last().map_or(lowest, |own| own.energy);
        let bottom = lowest - self.between(&grid, &energies);
        let too_few = || {
            let needed: Vec<usize> = (self.coordinates.iter())
                .map(|own| own.count(FIRST * (top.max(asked.expected) - bottom), self.hbar))
                .collect();
            SaddleError::Invalid(format!(
                "the points do not hold the levels up to {top:.6e}: the grid has {counts:?} \
                 points, and about {needed:?} are needed"
            ))
        };
        let missing =
            top_of(&solved.found, asked.request.count).is_none() && asked.request.count > 0;
        if missing || carried.iter().any(|own| *own < FIRST * (top - bottom)) {
            return Err(too_few());
        }
        asked.by_momentum = solved.by_momentum();
        let mut coarser = solve(&energies, FEWER.powi(3), false, &asked)?;
        let mut series = Vec::new();
        for power in [2, 1] {
            let finer = solve(&energies, FEWER.powi(power), false, &asked)?;
            series = finer.series(&coarser, &series);
            coarser = finer;
        }
        let mut series = solved.series(&coarser, &series);
        // All sets of functions have the wall at the same points.
        for (series, own) in series.iter_mut().zip(&solved.found) {
            series.wall = own.wall;
        }
        if series.iter().any(Series::is_missing) {
            return Err(too_few());
        }
        let ranges = if self.has_ends() {
            // The points of a plane lie too close to its end for a small part.
            let parts = if self.has_plane() { &[][..] } else { &SMALLER };
            self.by_ends(&solved, &series, goal, parts, |times, widths| {
                solve(&without_ends(times, widths), 1.0, false, &asked)
            })?
        } else {
            vec![0.0; solved.found.len()]
        };
        let hidden = (series.iter())
            .map(|own| 2.0 * HIDDEN * own.changes[0])
            .collect();
        Ok(Settled {
            hidden,
            ..Settled::new(solved, &series, ranges)
        })
    }

    /// How far the potential falls between the points below the lowest one, from a parabola
    /// through it and its two neighbours along each coordinate. A wall has no parabola.
    fn between(&self, grid: &VibrationGrid, energies: &[f64]) -> f64 {
        let lowest = (0..energies.len()).min_by(|a, b| energies[*a].total_cmp(&energies[*b]));
        let Some(lowest) = lowest else { return 0.0 };
        let counts = grid.counts();
        let mut fall = 0.0;
        for (axis, own) in self.coordinates.iter().enumerate() {
            let behind: usize = counts[axis + 1..].iter().product();
            let at = lowest / behind % counts[axis];
            let places = grid.places(axis);
            let energy = |to: usize| energies[lowest + to * behind - at * behind];
            let before = match at.checked_sub(1) {
                Some(at) => (places[at], energy(at)),
                // A plane goes on behind its origin.
                None if own.is_plane() => (-places[at], energy(at)),
                None => continue,
            };
            if at + 1 == counts[axis] {
                continue;
            }
            let (here, after) = (energy(at), (places[at + 1], energy(at + 1)));
            let (left, right) = (places[at] - before.0, after.0 - places[at]);
            let rises = [(before.1 - here) / left, (after.1 - here) / right];
            let curvature = (rises[0] + rises[1]) / (left + right);
            let slope = curvature * left - rises[0];
            if curvature > 0.0 && curvature.is_finite() {
                fall += slope * slope / (4.0 * curvature);
            }
        }
        fall
    }

    /// What the range beyond the ends still changes of each level. `shorter` has the levels
    /// without a number of these widths at the lower and the upper end of each coordinate.
    ///
    /// A part of a long range at both ends can reach into the well at one of them. When the
    /// `goal` is not met, smaller parts at one end after the other tell more.
    fn by_ends(
        &self,
        solved: &Solved,
        series: &[Series],
        goal: &dyn Fn(&Solved, &[f64]) -> bool,
        parts: &[f64],
        mut shorter: impl FnMut(usize, &[[f64; 2]]) -> Result<Solved, SaddleError>,
    ) -> Result<Vec<f64>, SaddleError> {
        let mut changes = |widths: &[[f64; 2]], part: f64| {
            let (one, two) = (shorter(1, widths)?, shorter(2, widths)?);
            Ok::<_, SaddleError>(solved.ranges(&one, &two, series, part))
        };
        let width = self.options.end_width;
        let mut least = changes(&vec![[width; 2]; self.coordinates.len()], 1.0)?;
        for &part in parts {
            let errors: Vec<f64> = least.iter().map(|own| 2.0 * own).collect();
            if goal(solved, &errors) {
                break;
            }
            let mut all = vec![0.0; least.len()];
            for (axis, own) in self.coordinates.iter().enumerate() {
                let ends: &[usize] = match own {
                    Coordinate::Line { .. } => &[0, 1],
                    Coordinate::Periodic { .. } => &[],
                    Coordinate::Plane { .. } => &[1],
                };
                for end in ends {
                    let mut widths = vec![[0.0; 2]; self.coordinates.len()];
                    widths[axis][*end] = part * width;
                    for (sum, own) in all.iter_mut().zip(changes(&widths, part)?) {
                        *sum += own;
                    }
                }
            }
            for (least, own) in least.iter_mut().zip(all) {
                *least = least.min(own);
            }
        }
        Ok(least)
    }

    /// The levels of one grid.
    fn solve(&self, mesh: Mesh<'_>, asked: &Asked) -> Result<Solved, SaddleError> {
        let Mesh {
            grid,
            energies,
            carried,
            up_to,
            wall,
            keep_waves,
        } = mesh;
        let lowest = energies.iter().fold(f64::INFINITY, |a, b| b.min(a));
        if !lowest.is_finite() {
            return Err(SaddleError::Invalid(
                "the potential is a wall in the whole range".into(),
            ));
        }
        let with_functions = up_to.is_some() || self.has_plane();
        let potential: Vec<f64> = energies.iter().map(|own| own.min(wall) - lowest).collect();
        let kept: Vec<usize> = (0..energies.len())
            .filter(|point| energies[*point] <= wall)
            .collect();
        let kinetic: f64 = carried.iter().sum();
        let highest = kinetic + potential.iter().fold(0.0, |a: f64, b| b.max(a));
        let absolute = lowest.abs();
        let rounding = 4.0 * f64::EPSILON * (highest * (grid.len() as f64).sqrt() + absolute);

        let between = misfit(&grid, &potential);
        let step: Vec<f64> = (energies.iter())
            .map(|own| if own.is_finite() { 0.0 } else { wall - lowest })
            .collect();
        let at_walls = misfit(&grid, &step);
        let mean = |amplitudes: &[f64], of: &[f64]| {
            let parts = amplitudes.iter().zip(of).map(|(own, of)| own * own * of);
            sum2(&parts.collect::<Vec<f64>>())
        };

        let mut found: Vec<Found> = Vec::new();
        let mut limit = asked.request.below - lowest;
        for momentum in 0.. {
            let mut along = Vec::new();
            let mut has_functions = true;
            for (axis, own) in self.coordinates.iter().enumerate() {
                let most = up_to.as_ref().map_or(carried[axis], |own| own[axis]);
                along.push(if own.is_plane() {
                    if grid.counts()[axis] * 2 <= momentum + 2 {
                        has_functions = false;
                        break;
                    }
                    Along::Functions(grid.plane_functions(axis, momentum, self.hbar, most)?)
                } else {
                    let matrix = grid.kinetic(axis, 0, self.hbar)?;
                    match up_to {
                        None => Along::Points(matrix),
                        Some(_) => Along::Functions(up_to_energy(matrix, most)?),
                    }
                });
            }
            if !has_functions {
                break;
            }
            let operator = Operator {
                along,
                potential: &potential,
                kept: (!with_functions && kept.len() < potential.len()).then_some(&kept[..]),
                highest,
            };
            let known = asked.by_momentum.get(momentum).copied().unwrap_or(0);
            let first = if momentum == 0 {
                asked.request.count
            } else {
                0
            };
            let wanted = Wanted {
                count: known.max(first),
                below: limit,
                expected: asked.expected - lowest,
                number: if asked.by_momentum.is_empty() {
                    asked.number
                } else {
                    known + 1
                },
                tolerance: rounding.max(1e-13 * highest),
                dense: self.options.dense_points,
            };
            let pairs = solve(&operator, &wanted)?;
            if pairs.energies.is_empty() && momentum >= asked.by_momentum.len() {
                break;
            }
            for (k, energy) in pairs.energies.iter().enumerate() {
                let amplitudes = operator.values(pairs.vectors.column(k));
                found.push(Found {
                    momentum,
                    energy: energy + lowest,
                    residual: pairs.residuals[k],
                    ends: self.ends(&grid, &amplitudes),
                    between: mean(&amplitudes, &between),
                    wall: mean(&amplitudes, &at_walls),
                    amplitudes: keep_waves.then_some(amplitudes),
                });
            }
            if !self.has_plane() {
                break;
            }
            found.sort_by(|a, b| a.energy.total_cmp(&b.energy));
            // Higher momenta count only below the states that are already there. A level
            // that is equal to the last one belongs to them.
            if let Some(top) = top_of(&found, asked.request.count) {
                let equal = 1e-9 * (top - lowest) + 2.0 * rounding;
                limit = (asked.request.below - lowest).max(top - lowest + equal);
            }
        }
        found.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        let mut states = 0;
        let mut seen: Vec<usize> = Vec::new();
        found.retain(|own| {
            seen.resize(seen.len().max(own.momentum + 1), 0);
            seen[own.momentum] += 1;
            let known = asked.by_momentum.get(own.momentum).copied().unwrap_or(0);
            let asked_for = own.energy < asked.request.below
                || states < asked.request.count
                || seen[own.momentum] <= known;
            states += own.degeneracy();
            asked_for
        });
        Ok(Solved {
            found,
            grid,
            lowest,
            rounding,
        })
    }

    /// Probability at both ends of each coordinate.
    fn ends(&self, grid: &VibrationGrid, amplitudes: &[f64]) -> Vec<[f64; 2]> {
        let counts = grid.counts();
        (self.coordinates.iter().enumerate())
            .map(|(axis, own)| {
                let behind: usize = counts[axis + 1..].iter().product();
                let places = grid.places(axis);
                let is_at: Vec<[bool; 2]> = (places.iter())
                    .map(|x| at_ends(own, *x, [self.options.end_width; 2]))
                    .collect();
                let mut ends = [0.0; 2];
                for (i, own) in amplitudes.iter().enumerate() {
                    let is_at = is_at[i / behind % counts[axis]];
                    for (sum, is_at) in ends.iter_mut().zip(is_at) {
                        if is_at {
                            *sum += own * own;
                        }
                    }
                }
                ends
            })
            .collect()
    }
}
