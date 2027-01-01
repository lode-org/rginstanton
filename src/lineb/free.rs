//! Motions of a whole molecule that leave its energy as it is.
//!
//! Along a free motion every replica has no net force or torque, up to the
//! noise of the forces. A motion that is held can look like that too, because
//! the net force of a molecule is small against the forces inside it. Copies of
//! the highest replica, moved and turned along all motions in question, tell
//! the two apart: neither the energy nor the net force may change.

use std::fmt;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};

use super::action::l2;
use super::align::FREE_ENERGY_CHANGE;
use super::mass::Masses;
use crate::checked;
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::minmode::PointSurface;

/// Largest net force along a motion that may be free, over the force on an
/// atom. Both are root mean squares over the replicas.
const FREE_FORCE: f64 = 1e-2;

/// Largest force along the free motions, over the smallest one along the
/// others, at which the directions are right to within about 5 %.
const CLEAR_DIRECTIONS: f64 = 0.1;

/// Mean square displacement of the atoms, over that of a shift, below which a
/// motion moves none. It is the turn of a linear molecule about its axis.
const NO_DISPLACEMENT: f64 = 1e-6;

type Axes = Vec<[f64; 3]>;

/// Motions of the whole molecule that do not change the energy, although the
/// masses are those of [`Masses::coordinates`].
///
/// The energy stays as it is along any mixture of them. Motions that are free
/// only one at a time are not all counted.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FreeMotions {
    /// How many of the six motions are free, five for a linear molecule. More
    /// can be free where noise in the forces hides the directions.
    pub count: usize,
    /// Unit vectors along which the molecule moves freely.
    pub shifts: Vec<[f64; 3]>,
    /// Unit vectors along the axes about which it turns freely. Empty, as
    /// `shifts` is, where noise in the forces hides the directions.
    pub turns: Vec<[f64; 3]>,
}

impl FreeMotions {
    /// The free motions in the columns of `motions`, named where they are
    /// `clear`.
    fn along(motions: ArrayView2<'_, f64>, clear: bool) -> Result<Self, SaddleError> {
        let (shifts, turns) = match clear {
            true => directions(motions)?,
            false => Default::default(),
        };
        Ok(Self {
            count: motions.ncols(),
            shifts,
            turns,
        })
    }
}

impl fmt::Display for FreeMotions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = |verb: &str, rows: &[[f64; 3]]| match rows.len() {
            0 => None,
            3 => Some(format!("{verb} any axis")),
            _ => {
                let rows: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        // Adding zero takes the sign from a rounded zero.
                        let [x, y, z] = row.map(|c| (100.0 * c).round() / 100.0 + 0.0);
                        format!("({x:.2}, {y:.2}, {z:.2})")
                    })
                    .collect();
                Some(format!("{verb} {}", rows.join(" and ")))
            }
        };
        let parts: Vec<_> = [
            names("moves along", &self.shifts),
            names("turns about", &self.turns),
        ]
        .into_iter()
        .flatten()
        .collect();
        f.write_str(&parts.join(" and "))
    }
}

/// The replicas of one half of the ring on the surface.
pub(super) struct Replicas<'a> {
    pub positions: ArrayView2<'a, f64>,
    pub gradients: ArrayView2<'a, f64>,
    pub energies: &'a [f64],
    /// The tunneling energy.
    pub level: f64,
}

/// The free motions of a molecule whose masses do not say that it is one, and
/// whether these are all it has. The surface is evaluated only when the forces
/// leave a motion in question: once for each motion, and where one is held
/// again for each that is still in question. A copy that it cannot evaluate
/// leaves the motions undecided, and then none is reported.
pub(super) fn free_motions<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    replicas: &Replicas<'_>,
) -> Result<(FreeMotions, bool), SaddleError> {
    let none = Ok((FreeMotions::default(), false));
    if masses.atoms.is_some() || !are_atoms(masses) {
        return none;
    }
    let top = (0..replicas.energies.len())
        .max_by(|&i, &j| replicas.energies[i].total_cmp(&replicas.energies[j]));
    let Some(top) = top else { return none };
    let height = replicas.energies[top] - replicas.level;
    let force = l2(replicas
        .gradients
        .iter()
        .copied()
        .collect::<Array1<_>>()
        .view());
    if !(height > 0.0 && force > 0.0) {
        return none;
    }
    let frame = Frame::around(replicas.positions);
    let motions = frame.motions(replicas.positions)?;
    let limit = FREE_FORCE * force / ((replicas.positions.len() / 3) as f64).sqrt();
    let image = replicas.positions.row(top);
    let mut work = frame
        .work(replicas.positions, replicas.gradients)
        .dot(&motions);
    let (forces, _) = principal_forces(&work)?;
    if forces[0] > limit {
        return none;
    }
    // Noise can hide the free motions in the forces, but not in the energies.
    let still = FREE_ENERGY_CHANGE * height;
    let level = replicas.energies[top];
    let copies = frame.copies(image, motions.view());
    let Some((gradients, change)) = moved(surface, &copies, level) else {
        return none;
    };
    if change <= still {
        return Ok((FreeMotions::along(motions.view(), true)?, true));
    }
    work = concatenate![
        Axis(0),
        work,
        frame.work(copies.view(), gradients.view()).dot(&motions)
    ];
    let mut before = None;
    loop {
        let (forces, vectors) = principal_forces(&work)?;
        let count = forces.iter().filter(|f| **f <= limit).count();
        // All cannot be free, and noise or a weak hold makes them look so.
        if count == 0 || count == motions.ncols() {
            return none;
        }
        let found = motions.dot(&vectors.slice(s![.., ..count]));
        match before {
            Some((last, change)) if last == count => {
                // Something holds the molecule and its forces do not say where.
                if change > still {
                    return none;
                }
                let clear = forces[count - 1] <= CLEAR_DIRECTIONS * forces[count];
                return Ok((FreeMotions::along(found.view(), clear)?, false));
            }
            _ => {}
        }
        let copies = frame.copies(image, found.view());
        let Some((gradients, change)) = moved(surface, &copies, level) else {
            return none;
        };
        before = Some((count, change));
        let more = frame.work(copies.view(), gradients.view()).dot(&motions);
        work = concatenate![Axis(0), work, more];
    }
}

/// The gradients at `copies` and the largest distance of their energies from
/// `level`. None where the surface fails at a copy.
fn moved<S: PointSurface>(
    surface: &S,
    copies: &Array2<f64>,
    level: f64,
) -> Option<(Array2<f64>, f64)> {
    let moved = checked::eval_batch(surface, copies.view()).ok()?;
    let mut gradients = Array2::zeros(copies.dim());
    let mut change = 0.0_f64;
    for (mut row, (energy, gradient)) in gradients.outer_iter_mut().zip(&moved) {
        if !energy.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
            return None;
        }
        change = change.max((energy - level).abs());
        row.assign(gradient);
    }
    Some((gradients, change))
}

/// Whether the coordinates can be those of two atoms or more.
fn are_atoms(masses: &Masses) -> bool {
    let atoms = masses.dof() / 3;
    let same = |atom: usize| {
        let mass = masses.sqrt_at(3 * atom);
        (1..3).all(|k| (masses.sqrt_at(3 * atom + k) / mass - 1.0).abs() < 1e-12)
    };
    atoms > 1 && masses.dof() == 3 * atoms && (0..atoms).all(same)
}

/// Length of `work` along its principal directions, from the smallest, and these
/// directions as columns.
fn principal_forces(work: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), SaddleError> {
    let (values, vectors) = exact_eigh(work.t().dot(work).view())?;
    Ok((values.iter().map(|v| v.max(0.0).sqrt()).collect(), vectors))
}

/// Where the motions of the molecule are measured. A motion is a shift `v` and
/// a turn `w`, six numbers that move an atom at `x` by `v + w x (x - centre) /
/// length`.
struct Frame {
    centre: [f64; 3],
    length: f64,
}

impl Frame {
    /// The mean position of all atoms and their root-mean-square distance.
    fn around(positions: ArrayView2<'_, f64>) -> Self {
        let mean = |k: usize| positions.slice(s![.., k..;3]).mean().unwrap_or_default();
        let centre = [0, 1, 2].map(mean);
        let square: f64 = positions
            .indexed_iter()
            .map(|((_, i), x)| (x - centre[i % 3]).powi(2))
            .sum();
        Self {
            centre,
            length: (square / (positions.len() / 3) as f64).sqrt(),
        }
    }

    fn arm(&self, row: ArrayView1<'_, f64>, atom: usize) -> [f64; 3] {
        [0, 1, 2].map(|k| (row[3 * atom + k] - self.centre[k]) / self.length)
    }

    /// The motions that move an atom, as columns.
    fn motions(&self, positions: ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        let atoms = positions.ncols() / 3;
        let mut square = Array2::<f64>::zeros((6, 6));
        for row in positions.rows() {
            for atom in 0..atoms {
                let arm = self.arm(row, atom);
                let moved = Array2::from_shape_fn((3, 6), |(k, i)| match i {
                    0..3 => f64::from(u8::from(k == i)),
                    _ => cross(unit(i - 3), arm)[k],
                });
                square += &moved.t().dot(&moved);
            }
        }
        square /= (positions.nrows() * atoms) as f64;
        let (values, vectors) = exact_eigh(square.view())?;
        let still = values.iter().filter(|v| **v < NO_DISPLACEMENT).count();
        Ok(vectors.slice(s![.., still..]).to_owned())
    }

    /// Net force and torque of each row, on the scale of the force on an atom.
    /// The squares of a column add up to its mean square over the rows.
    fn work(&self, positions: ArrayView2<'_, f64>, gradients: ArrayView2<'_, f64>) -> Array2<f64> {
        let atoms = positions.ncols() / 3;
        let mut work = Array2::zeros((positions.nrows(), 6));
        for ((mut out, x), g) in work
            .outer_iter_mut()
            .zip(positions.rows())
            .zip(gradients.rows())
        {
            for atom in 0..atoms {
                let force = [0, 1, 2].map(|k| g[3 * atom + k]);
                let torque = cross(self.arm(x, atom), force);
                for k in 0..3 {
                    out[k] += force[k];
                    out[3 + k] += torque[k];
                }
            }
        }
        work / ((positions.nrows() * atoms) as f64).sqrt()
    }

    /// Copies of `image` as many as `motions` has columns, moved along
    /// orthogonal mixtures of them, so that none can escape all copies. No
    /// mixture lacks one of the motions. A turn is at most one radian, and the
    /// middle of the molecule moves by at most its size. Atoms near one point, as
    /// displacements can be at the barrier, move by the length of the frame, because
    /// a copy next to the image has its energy whether something holds it or not.
    fn copies(&self, image: ArrayView1<'_, f64>, motions: ArrayView2<'_, f64>) -> Array2<f64> {
        let count = motions.ncols();
        let mixture = Array2::from_shape_fn((count, count), |(i, j)| {
            let phase = (i as f64 + 0.5) * (j as f64 + 0.5) / count as f64;
            (2.0 / count as f64).sqrt() * rgsafemath_core::cospi_certified(phase)
        });
        let mixed = motions.dot(&mixture);
        let atoms = image.len() / 3;
        let arms: Vec<_> = (0..atoms).map(|atom| self.arm(image, atom)).collect();
        let middle = [0, 1, 2].map(|k| arms.iter().map(|a| a[k]).sum::<f64>() / atoms as f64);
        let size = arms
            .iter()
            .map(|a| length([0, 1, 2].map(|k| a[k] - middle[k])))
            .fold(1.0, f64::max);
        let mut copies = Array2::zeros((count, image.len()));
        for (mut copy, motion) in copies.outer_iter_mut().zip(mixed.columns()) {
            let (v, w) = ([0, 1, 2].map(|k| motion[k]), [3, 4, 5].map(|k| motion[k]));
            let along = cross(w, middle);
            let shift = length([0, 1, 2].map(|k| v[k] + along[k]));
            let far = (1.0 / length(w)).min(size / shift);
            for (atom, arm) in arms.iter().enumerate() {
                let moved = screw(v.map(|c| c * far), w.map(|c| c * far), *arm);
                for k in 0..3 {
                    copy[3 * atom + k] = self.centre[k] + self.length * moved[k];
                }
            }
        }
        copies
    }
}

/// `x` after the steady motion `dx/dt = v + w x x` for a unit of time.
fn screw(v: [f64; 3], w: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let angle = length(w);
    let (sine, versine, rest) = if angle > 1e-4 {
        let sin_angle = rgsafemath_core::sin_certified(angle);
        (
            sin_angle / angle,
            2.0 * (rgsafemath_core::sin_certified(0.5 * angle) / angle).powi(2),
            (angle - sin_angle) / angle.powi(3),
        )
    } else {
        (1.0 - angle * angle / 6.0, 0.5, 1.0 / 6.0)
    };
    let (wx, wv) = (cross(w, x), cross(w, v));
    let (wwx, wwv) = (cross(w, wx), cross(w, wv));
    [0, 1, 2]
        .map(|k| x[k] + sine * wx[k] + versine * wwx[k] + v[k] + versine * wv[k] + rest * wwv[k])
}

/// The shifts and the axes of the turns in the span of the columns of
/// `motions`. A turn about an axis far from the molecule counts as a shift.
fn directions(motions: ArrayView2<'_, f64>) -> Result<(Axes, Axes), SaddleError> {
    let turning = motions.slice(s![3.., ..]);
    let (values, vectors) = exact_eigh(turning.t().dot(&turning).view())?;
    let shifts = values.iter().filter(|v| **v < 1e-2).count();
    let (free, axial) = vectors.view().split_at(Axis(1), shifts);
    Ok((
        axes(motions.slice(s![..3, ..]).dot(&free))?,
        axes(turning.dot(&axial))?,
    ))
}

/// Orthogonal unit vectors in the span of the columns of `span`, each as close
/// to an axis of the coordinates as the ones before it leave.
fn axes(span: Array2<f64>) -> Result<Axes, SaddleError> {
    let count = span.ncols().min(3);
    let (_, vectors) = exact_eigh(span.dot(&span.t()).view())?;
    let largest = vectors.slice(s![.., 3 - count..]);
    let mut projector = largest.dot(&largest.t());
    let mut found = Vec::with_capacity(count);
    for _ in 0..count {
        // Rounding must not choose between equal shares.
        let nearest = (1..3).fold(0, |best, k| {
            let better = projector[(k, k)] > projector[(best, best)] + 1e-6;
            if better { k } else { best }
        });
        let share = projector[(nearest, nearest)].sqrt();
        let axis = [0, 1, 2].map(|k| projector[(k, nearest)] / share);
        for ((i, k), value) in projector.indexed_iter_mut() {
            *value -= axis[i] * axis[k];
        }
        found.push(axis);
    }
    Ok(found)
}

fn unit(axis: usize) -> [f64; 3] {
    [0, 1, 2].map(|k| f64::from(u8::from(k == axis)))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        a[i] * b[j] - a[j] * b[i]
    })
}

fn length(a: [f64; 3]) -> f64 {
    l2(ArrayView1::from(&a))
}
