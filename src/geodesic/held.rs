//! A start whose slow coordinates stay where they are.
//!
//! A mode of the well whose frequency times the period is below `2 pi` can't
//! leave the minimum and come back within the period, and no geodesic from the
//! minimum has the time for it. In the orbit such a coordinate hardly moves.
//! It rests, near the minimum, where the mean force on it over a period
//! vanishes, and only the other coordinates cross the barrier. The start here
//! follows them on the slice of the surface through that place.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};

use super::numeric::norm;
use super::relax::{quadratic_step, secant};
use super::start::{Barrier, Chart, ThermalInstantonStart, ThermalStartOptions};
use crate::checked;
use crate::error::SaddleError;
use crate::gaussian_segment::NormalModes;
use crate::path_search::{PathSurface, evaluate_points, hessians_at};
use crate::ring_rate::StationaryPoint;
use crate::{PointSurface, exact_eigh};

/// A mode is slow when its frequency times the period is below this.
const SLOW_ANGLE: f64 = 2.0 * std::f64::consts::PI;
/// The first place of the slow coordinates, as a fraction of the way to the
/// saddle, and the number of places.
const FIRST_PLACE: f64 = 0.2;
const PLACES: usize = 8;
/// The longest step in a search for a place or a stationary point, and the
/// move between two places that ends the search, in distances of the saddle
/// from the minimum.
const LONGEST_MOVE: f64 = 0.25;
const CLOSE: f64 = 0.02;
/// Steps to a stationary point of the slice.
const STEPS: usize = 30;
/// The shortest part of a move in which the saddle of the slice is followed.
const SHORTEST_SHARE: f64 = 0.05;

/// The surface over the coordinates that are not held.
struct Slice<'a, S: ?Sized> {
    surface: &'a S,
    origin: Array1<f64>,
    basis: ArrayView2<'a, f64>,
}

impl<S: ?Sized> Slice<'_, S> {
    fn lift(&self, point: ArrayView1<'_, f64>) -> Array1<f64> {
        &self.origin + &self.basis.dot(&point)
    }

    fn lift_rows(&self, points: ArrayView2<'_, f64>) -> Array2<f64> {
        points.dot(&self.basis.t()) + &self.origin
    }
}

impl<S: PointSurface + ?Sized> PointSurface for Slice<'_, S> {
    fn eval(&self, point: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = checked::eval(self.surface, self.lift(point).view())?;
        Ok((energy, self.basis.t().dot(&gradient)))
    }

    fn eval_batch(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        Ok(
            checked::eval_batch(self.surface, self.lift_rows(points).view())?
                .into_iter()
                .map(|(energy, gradient)| (energy, self.basis.t().dot(&gradient)))
                .collect(),
        )
    }
}

impl<S: PathSurface + ?Sized> PathSurface for Slice<'_, S> {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(
            checked::search_hessians(self.surface, self.lift_rows(points).view())?
                .iter()
                .map(|hessian| self.basis.t().dot(hessian).dot(&self.basis))
                .collect(),
        )
    }
}

impl<S: PathSurface + ?Sized> Slice<'_, S> {
    /// Move `point` to the stationary point near it that is a maximum along its
    /// `rising` lowest modes. The Hessian follows from the gradients on the way.
    fn settle(
        &self,
        point: &mut StationaryPoint,
        rising: usize,
        tolerance: f64,
        longest: f64,
    ) -> Result<(), SaddleError> {
        let mut last: Option<(Array1<f64>, Array1<f64>)> = None;
        for _ in 0..STEPS {
            let (energy, gradient) = self.eval(point.position.view())?;
            if let Some((step, before)) = last {
                secant(&mut point.hessian, &step, &(&gradient - &before));
            }
            point.energy = energy;
            if norm(gradient.view()) <= tolerance {
                return Ok(());
            }
            let step = quadratic_step(point.hessian.view(), &gradient, rising, longest)?;
            point.position += &step;
            last = Some((step, gradient));
        }
        Err(SaddleError::Solver(
            "A slice of the surface has no stationary point near that of the surface".into(),
        ))
    }
}

/// How many modes of the well are slow. Zero when all of them are.
pub(super) fn slow_modes(modes: &NormalModes, period: f64) -> usize {
    let slow = modes
        .frequencies
        .iter()
        .filter(|&&frequency| frequency * period < SLOW_ANGLE)
        .count();
    if slow < modes.frequencies.len() {
        slow
    } else {
        0
    }
}

/// The start with the first `slow` of `modes` held.
pub(super) fn held_start<S: PathSurface + ?Sized>(
    barrier: &Barrier<'_>,
    modes: &NormalModes,
    slow: usize,
    surface: &S,
    options: &ThermalStartOptions,
) -> Result<ThermalInstantonStart, SaddleError> {
    let (minimum, saddle) = (barrier.minimum, barrier.saddle);
    let held = modes.vectors.slice(s![.., ..slow]);
    let free = modes.vectors.slice(s![.., slow..]);
    let far = held.t().dot(&(&saddle.position - &minimum.position));
    let slice = |place: &Array1<f64>| Slice {
        surface,
        origin: &minimum.position + &held.dot(place),
        basis: free,
    };
    let mut low = StationaryPoint {
        position: Array1::zeros(free.ncols()),
        energy: minimum.energy,
        hessian: free.t().dot(&minimum.hessian).dot(&free),
    };
    let mut crest = Crest::new(minimum, saddle, held, free);
    let mut place = &far * FIRST_PLACE;
    // The mean force on the slow coordinates, per displacement.
    let mut response = Array2::from_diag(&modes.frequencies.slice(s![..slow]).mapv(|w| w * w));
    let mut last: Option<(Array1<f64>, Array1<f64>)> = None;
    for _ in 0..PLACES {
        let here = slice(&place);
        here.settle(
            &mut low,
            0,
            1e-6 * crest.steepness,
            LONGEST_MOVE * crest.distance,
        )?;
        low.hessian = hessians_at(&here, std::slice::from_ref(&low.position))?.remove(0);
        crest.follow(&place, low.energy, slice)?;
        let mut start = Chart::prepare(
            &low,
            &crest.point,
            barrier.period,
            barrier.reduced_planck,
            options,
        )?
        .start(&here, options)?;
        let nodes: Vec<_> = start
            .nodes
            .iter()
            .map(|node| here.lift(node.view()))
            .collect();
        let forces: Vec<_> = evaluate_points(surface, &nodes)?
            .iter()
            .map(|value| held.t().dot(&value.gradient))
            .collect();
        let force = mean(&forces);
        if let Some((step, before)) = &last {
            secant(&mut response, step, &(&force - before));
        }
        let step = quadratic_step(response.view(), &force, 0, LONGEST_MOVE * crest.distance)?;
        if norm(step.view()) <= CLOSE * crest.distance {
            let time = barrier.period / (2 * nodes.len()) as f64;
            start.nodes = sway(&forces, &force, time)
                .iter()
                .zip(&nodes)
                .map(|(sway, node)| node + &held.dot(&(sway + &step)))
                .collect();
            start.origin = here.lift(start.origin.view());
            start.basis = free.to_owned();
            return Ok(start);
        }
        place += &step;
        last = Some((step, force));
    }
    Err(SaddleError::Solver(
        "The slow coordinates have no place without a mean force".into(),
    ))
}

/// The saddle of the slice, followed from the saddle of the surface.
struct Crest {
    place: Array1<f64>,
    point: StationaryPoint,
    /// Change of the force in the slice with the place, at the saddle.
    mixed: Array2<f64>,
    /// From the minimum to the saddle of the surface, and the energy between
    /// them over it.
    distance: f64,
    steepness: f64,
}

impl Crest {
    fn new(
        minimum: &StationaryPoint,
        saddle: &StationaryPoint,
        held: ArrayView2<'_, f64>,
        free: ArrayView2<'_, f64>,
    ) -> Self {
        let way = &saddle.position - &minimum.position;
        let distance = norm(way.view());
        let curvature = free.t().dot(&saddle.hessian);
        Self {
            place: held.t().dot(&way),
            point: StationaryPoint {
                position: free.t().dot(&way),
                energy: saddle.energy,
                hessian: curvature.dot(&free),
            },
            mixed: curvature.dot(&held),
            steepness: (saddle.energy - minimum.energy) / distance,
            distance,
        }
    }

    /// Follow the saddle to the slice at `place`, whose minimum has the energy
    /// `floor`, in shorter moves where a long one loses it.
    fn follow<'a, S: PathSurface + ?Sized + 'a>(
        &mut self,
        place: &Array1<f64>,
        floor: f64,
        slice: impl Fn(&Array1<f64>) -> Slice<'a, S>,
    ) -> Result<(), SaddleError> {
        let longest = LONGEST_MOVE * self.distance;
        let mut share = 1.0;
        while share >= SHORTEST_SHARE {
            let whole = share >= 1.0;
            let step = (place - &self.place) * share;
            let next = if whole {
                place.clone()
            } else {
                &self.place + &step
            };
            let mut point = self.point.clone();
            point.position +=
                &quadratic_step(point.hessian.view(), &self.mixed.dot(&step), 1, longest)?;
            let settled = slice(&next).settle(&mut point, 1, 1e-2 * self.steepness, longest);
            let found = match settled {
                Ok(()) => falling(&point)? == 1 && point.energy > floor,
                Err(SaddleError::Solver(_)) => false,
                Err(error) => return Err(error),
            };
            if !found {
                share *= 0.5;
                continue;
            }
            (self.place, self.point) = (next, point);
            if whole {
                return Ok(());
            }
            share = f64::min(1.0, 2.0 * share);
        }
        Err(SaddleError::Solver(
            "The slow coordinates have no barrier across them where they are held".into(),
        ))
    }
}

/// The number of falling directions at a stationary point.
fn falling(point: &StationaryPoint) -> Result<usize, SaddleError> {
    let (values, _) = exact_eigh(point.hessian.view())?;
    Ok(values.iter().filter(|&&value| value < 0.0).count())
}

fn mean(rows: &[Array1<f64>]) -> Array1<f64> {
    let sum = rows
        .iter()
        .fold(Array1::<f64>::zeros(rows[0].len()), |sum, row| sum + row);
    sum / rows.len() as f64
}

/// The motion under `forces` about its mean, on a reflected ring with links of
/// the length `time`.
fn sway(forces: &[Array1<f64>], force: &Array1<f64>, time: f64) -> Vec<Array1<f64>> {
    let mut at = Array1::<f64>::zeros(force.len());
    let mut step = at.clone();
    let mut motion = Vec::with_capacity(forces.len());
    for here in forces {
        motion.push(at.clone());
        step += &((here - force) * (time * time));
        at += &step;
    }
    let middle = mean(&motion);
    motion.iter().map(|at| at - &middle).collect()
}
