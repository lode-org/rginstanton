//! The stationary ring next to the replicas of a band.
//!
//! A band within its tolerance can leave a soft vibration, such as the turn of a
//! methyl group, far from its place, and a rate takes its Hessians there. The
//! steps here take the replicas to the stationary ring of the same temperature.
//!
//! That ring is a saddle of the action with one direction down. A step climbs
//! along the lowest mode and descends along all others, in modes of a Hessian
//! that every gradient corrects (Powell's symmetric Broyden update; Rommel,
//! Goumans and Kästner, J. Chem. Theory Comput. 7, 690 (2011),
//! doi:10.1021/ct100658y). A replica `j` and its twin `P - j` move together, so
//! half of the ring is evaluated.

use ndarray::{Array1, Array2, ArrayView1, s};

use super::mass::Masses;
use super::rate::check_memory;
use crate::checked;
use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::minmode::PointSurface;

/// Longest move of a replica in the first step and in any step, over the length
/// of the path.
const FIRST_REACH: f64 = 0.1;
const REACH: f64 = 0.4;

/// Steps in total, and rounds of steps, each of which ends with new Hessians.
const STEPS: usize = 60;
const ROUNDS: usize = 2;

/// The action over `hbar` that the next step would change, when the ring is at
/// rest. It is half the square of the step over the width of the ring.
const AT_REST: f64 = 1e-7;

/// The same for a ring that noise in the forces keeps from there, or that got no
/// further in all its steps, and the steps without a gain that show the noise. The
/// error of the rate holds what is left.
const NEAR_REST: f64 = 1e-3;
const IDLE: usize = 4;

/// Half of a ring in mass-weighted coordinates, one distinct replica a row.
#[derive(Clone)]
pub(super) struct HalfRing {
    pub(super) places: Array2<f64>,
    pub(super) energies: Vec<f64>,
    /// Mass-weighted gradients over the spring constant.
    pub(super) gradients: Array2<f64>,
    /// Mass-weighted Hessians over the spring constant.
    pub(super) hessians: Vec<Array2<f64>>,
}

/// The ring and its surface.
pub(super) struct Relaxing<'a, S, G, H> {
    pub(super) surface: &'a S,
    pub(super) masses: &'a Masses,
    /// Replicas of the whole ring.
    pub(super) beads: usize,
    pub(super) kappa: f64,
    /// `β_N κ`.
    pub(super) stiffness: f64,
    /// The directions in which a whole ring moves rigidly.
    pub(super) rigid: G,
    /// The Hessians at the distinct replicas, in the units of [`HalfRing`].
    pub(super) measure: H,
}

struct Step {
    moved: Array2<f64>,
    /// The action over `hbar` that it changes.
    worth: f64,
}

/// Every replica of the ring from the distinct ones.
pub(super) fn whole(half: &Array2<f64>, beads: usize) -> Array2<f64> {
    Array2::from_shape_fn((beads, half.ncols()), |(j, k)| half[(j.min(beads - j), k)])
}

fn largest_row(rows: &Array2<f64>) -> f64 {
    let each = rows.outer_iter().map(|row| row.dot(&row).sqrt());
    each.fold(0.0_f64, f64::max)
}

impl<S, G, H> Relaxing<'_, S, G, H>
where
    S: PointSurface,
    G: Fn(&Array2<f64>) -> Result<Vec<Array1<f64>>, SaddleError>,
    H: Fn(&Array2<f64>) -> Result<Vec<Array2<f64>>, SaddleError>,
{
    /// The stationary ring next to `start`, or why it is not found.
    pub(super) fn run(&self, start: HalfRing) -> Result<Result<HalfRing, String>, SaddleError> {
        let (count, dof) = start.places.dim();
        check_memory(self.beads, 3 * count * dof, count * dof)?;
        let links = |places: &Array2<f64>| -> f64 {
            let link = |j: usize| &places.row(j) - &places.row(j - 1);
            (1..count).map(|j| length(link(j).view())).sum()
        };
        let extent = links(&start.places);
        let mut reach = FIRST_REACH * extent;
        let mut ring = start;
        let mut taken = 0;
        for _ in 0..ROUNDS {
            let mut best = f64::INFINITY;
            let mut idle = 0;
            let mut near = false;
            loop {
                let step = self.step(&ring)?;
                if step.worth < AT_REST {
                    break;
                }
                // A cut step is still on its way.
                if step.worth < 0.8 * best || largest_row(&step.moved) > reach {
                    (best, idle) = (best.min(step.worth), 0);
                } else {
                    idle += 1;
                }
                near = step.worth < NEAR_REST && (idle >= IDLE || taken == STEPS);
                if near {
                    break;
                }
                if taken == STEPS {
                    return Ok(Err(format!(
                        "it was still {:.1e} hbar of action from rest after {STEPS} steps",
                        step.worth
                    )));
                }
                taken += 1;
                self.advance(&mut ring, step, &mut reach, REACH * extent)?;
                if links(&ring.places) < 0.1 * extent {
                    return Ok(Err("it shrank to a point".into()));
                }
            }
            ring.hessians = (self.measure)(&ring.places)?;
            let left = self.step(&ring)?.worth;
            if left < 10.0 * AT_REST || (near && left < NEAR_REST) {
                return Ok(Ok(ring));
            }
        }
        Ok(Err(format!(
            "its Hessians still moved it after {ROUNDS} rounds"
        )))
    }

    /// Take `step`, or a part of it, when the forces are near what the Hessians
    /// foretell, and correct the Hessians.
    fn advance(
        &self,
        ring: &mut HalfRing,
        mut step: Step,
        reach: &mut f64,
        longest: f64,
    ) -> Result<(), SaddleError> {
        let far = largest_row(&step.moved);
        if far > *reach {
            step.moved *= *reach / far;
        }
        let places = &ring.places + &step.moved;
        let (energies, gradients) = self.evaluate(&places)?;
        let mut missed = &gradients - &ring.gradients;
        for (j, mut row) in missed.outer_iter_mut().enumerate() {
            row -= &ring.hessians[j].dot(&step.moved.row(j));
        }
        let before = self.pull(&ring.places, &ring.gradients);
        let miss = self.size(&missed) / self.size(&before);
        for ((hessian, missed), moved) in ring
            .hessians
            .iter_mut()
            .zip(missed.outer_iter())
            .zip(step.moved.outer_iter())
        {
            correct(hessian, missed, moved);
        }
        *reach = if miss < 0.25 {
            (*reach * 2.0).min(longest)
        } else if miss > 1.0 {
            0.5 * far.min(*reach)
        } else {
            *reach
        };
        if miss <= 4.0 {
            ring.places = places;
            ring.energies = energies;
            ring.gradients = gradients;
        }
        Ok(())
    }

    fn evaluate(&self, places: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), SaddleError> {
        let mut cartesian = Array2::zeros(places.dim());
        for (mut row, place) in cartesian.outer_iter_mut().zip(places.outer_iter()) {
            row.assign(&self.masses.to_cartesian(place)?);
        }
        let measured = checked::eval_batch(self.surface, cartesian.view())?;
        let mut energies = Vec::with_capacity(measured.len());
        let mut gradients = Array2::zeros(places.dim());
        for ((energy, gradient), mut row) in measured.into_iter().zip(gradients.outer_iter_mut()) {
            if !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("ring-polymer replica"));
            }
            let force = self.masses.weighted_force(gradient.view())?;
            row.assign(&(-force / self.kappa));
            energies.push(energy);
        }
        Ok((energies, gradients))
    }

    /// The distinct replica that stands for `bead`.
    fn own(&self, bead: usize) -> usize {
        let bead = bead % self.beads;
        bead.min(self.beads - bead)
    }

    /// How many replicas of the ring a distinct one stands for.
    fn copies(&self, j: usize) -> f64 {
        if j == 0 || 2 * j == self.beads {
            1.0
        } else {
            2.0
        }
    }

    /// Norm over the whole ring.
    fn size(&self, rows: &Array2<f64>) -> f64 {
        let each = rows.outer_iter().enumerate();
        each.map(|(j, row)| self.copies(j) * row.dot(&row))
            .sum::<f64>()
            .sqrt()
    }

    /// The gradient of the action at every distinct replica over the spring.
    fn pull(&self, places: &Array2<f64>, gradients: &Array2<f64>) -> Array2<f64> {
        let mut pull = gradients.clone();
        for (j, mut row) in pull.outer_iter_mut().enumerate() {
            let near = [self.own(j + self.beads - 1), self.own(j + 1)];
            for near in near {
                row += &(&places.row(j) - &places.row(near));
            }
        }
        pull
    }

    /// The step to the saddle of the action in the modes of its Hessian.
    ///
    /// The coordinates of a distinct replica are scaled with the root of its
    /// copies, in which the Hessian of the half ring is symmetric. The phase of
    /// the ring moves twins apart and is no direction of this space.
    fn step(&self, ring: &HalfRing) -> Result<Step, SaddleError> {
        let (count, dof) = ring.places.dim();
        let roots: Vec<f64> = (0..count).map(|j| self.copies(j).sqrt()).collect();
        let mut matrix = Array2::<f64>::zeros((count * dof, count * dof));
        for j in 0..count {
            let at = s![j * dof..(j + 1) * dof, j * dof..(j + 1) * dof];
            matrix.slice_mut(at).assign(&ring.hessians[j]);
        }
        for bead in 0..self.beads {
            let (j, k) = (self.own(bead), self.own(bead + 1));
            let shared = 1.0 / (roots[j] * roots[k]);
            for d in 0..dof {
                let (row, column) = (j * dof + d, k * dof + d);
                matrix[(row, row)] += roots[j].powi(-2);
                matrix[(column, column)] += roots[k].powi(-2);
                matrix[(row, column)] -= shared;
                matrix[(column, row)] -= shared;
            }
        }
        let mut pull = self.pull(&ring.places, &ring.gradients);
        for (j, mut row) in pull.outer_iter_mut().enumerate() {
            row *= roots[j];
        }
        let mut pull = Array1::from_iter(pull);
        let rigid = self.rigid_half(&ring.places, &roots)?;
        for gauge in &rigid {
            let along = gauge.dot(&pull);
            pull.scaled_add(-along, gauge);
            // A stiff direction, which the pull has no part of.
            let turned = matrix.dot(gauge);
            let own = gauge.dot(&turned);
            for (row, (g, t)) in gauge.iter().zip(&turned).enumerate() {
                for (column, (h, u)) in gauge.iter().zip(&turned).enumerate() {
                    matrix[(row, column)] += (own + 1.0) * g * h - g * u - t * h;
                }
            }
        }
        let (values, modes) = exact_eigh(matrix.view())?;
        let along = modes.t().dot(&pull);
        let mut moved = Array1::<f64>::zeros(count * dof);
        let mut worth = 0.0;
        for (k, (value, along)) in values.iter().zip(&along).enumerate() {
            let size = value.abs().max(f64::EPSILON);
            let down = if k == 0 { 1.0 } else { -1.0 };
            moved.scaled_add(down * along / size, &modes.column(k));
            worth += 0.5 * self.stiffness * along * along / size;
        }
        let moved = Array2::from_shape_fn((count, dof), |(j, d)| moved[j * dof + d] / roots[j]);
        if !worth.is_finite() || moved.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("step of the ring"));
        }
        Ok(Step { moved, worth })
    }

    /// The rigid motions as moves of the half ring, orthonormal.
    fn rigid_half(
        &self,
        places: &Array2<f64>,
        roots: &[f64],
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let (count, dof) = places.dim();
        let mut kept: Vec<Array1<f64>> = Vec::new();
        for gauge in (self.rigid)(&whole(places, self.beads))? {
            let mut half = Array1::<f64>::zeros(count * dof);
            for bead in 0..self.beads {
                let j = self.own(bead);
                let own = gauge.slice(s![bead * dof..(bead + 1) * dof]);
                half.slice_mut(s![j * dof..(j + 1) * dof])
                    .scaled_add(1.0 / roots[j], &own);
            }
            for _ in 0..2 {
                for known in &kept {
                    let along = known.dot(&half);
                    half.scaled_add(-along, known);
                }
            }
            let size = length(half.view());
            if size > 1e-6 {
                kept.push(half / size);
            }
        }
        Ok(kept)
    }
}

fn length(v: ArrayView1<'_, f64>) -> f64 {
    v.dot(&v).sqrt()
}

/// Powell's symmetric Broyden update: the smallest symmetric change of
/// `hessian` that adds `missed` to its product with `moved`.
fn correct(hessian: &mut Array2<f64>, missed: ArrayView1<'_, f64>, moved: ArrayView1<'_, f64>) {
    let square = moved.dot(&moved);
    if square <= 0.0 {
        return;
    }
    let along = missed.dot(&moved) / square;
    for ((r, c), value) in hessian.indexed_iter_mut() {
        *value +=
            (missed[r] * moved[c] + moved[r] * missed[c] - along * moved[r] * moved[c]) / square;
    }
}
