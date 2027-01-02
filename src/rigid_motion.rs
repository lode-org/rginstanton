//! Rigid motions of an isolated system.
//!
//! The action of a path in empty space does not change when all of its nodes
//! move by one vector or turn by one rotation. These directions are not
//! Gaussian: they are held on planes, and the integral over them is the
//! volume of the orbit that they sweep. [`RigidMotion`] names the motions
//! that a system has, and [`RigidMotion::orbit`] gives the planes and the
//! volume for one path.
//!
//! In mass-weighted coordinates a generator is as long as the square root of
//! its inertia. With the mass `M` of all nodes together and their tensor of
//! inertia `I` about the common centre of mass, the volume of the orbit is
//!
//! ```text
//! M^(3/2) V                       of the translations in a box of volume V
//! 8 pi^2 det(I)^(1/2)             of the orientations of a bent body
//! 4 pi I                          of those of a body on one line
//! ```
//!
//! The box is the same for every state of a system and is left out.
//! Orientations are counted as if no two atoms were equal, so symmetry
//! numbers are left to the caller.
//!
//! No search puts the atoms of a linear molecule exactly on a line, and a third
//! rotation would then take the place of one of its bends. The rates tell the
//! two from their Hessians: a turn about the axis is as stiff as a bend in a
//! linear molecule and costs nothing in a bent one.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use rginstanton::{MassMetric, RigidMotion, SaddleError};
//!
//! // Two atoms of the mass 4, one length unit apart: `q = sqrt(m) x`.
//! let metric = MassMetric::atoms(array![4.0, 4.0].view(), 6)?;
//! let molecule = [array![1.0, 0.0, 0.0, 3.0, 0.0, 0.0]];
//! let orbit = RigidMotion::Molecule(metric).orbit(&molecule)?;
//! // Turning about the line of the atoms is no motion.
//! assert_eq!(orbit.directions.dim(), (6, 5));
//! let volume = 8.0_f64.powf(1.5) * 4.0 * std::f64::consts::PI * 2.0;
//! assert!((orbit.log_volume - volume.ln()).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, Axis, s, stack};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::symmetrized;
use crate::loop_rate::orthonormalized;
use crate::mass_metric::MassMetric;

/// A generator that is shorter than this part of the size of a body is the
/// rotation of a line about itself.
const ROTATION_TOLERANCE: f64 = 1e-10;

/// The largest stiffness against a turn, in units of that against the bend, of
/// a body that is bent. It is a third where the line stops being stable.
const TURNS: f64 = 0.2;

/// The smallest one of a body that is a line. Its inverse is the largest.
const BENDS: f64 = 0.7;

/// Part of the stiffness of the single atoms that a bend has at least. The
/// atoms of a bent saddle can cancel each other.
const STIFFNESS: f64 = 0.1;

/// Stiffness along the line, over the largest one, below which an atom does not
/// count as held there.
const SOFTEST: f64 = 0.01;

/// What a molecule belongs to whose [`Shape`] is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Holder {
    Point,
    Ring,
    Band,
    /// A ring that came to rest from a band.
    RelaxedRing,
}

impl std::fmt::Display for Holder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Point => "a stationary point",
            Self::Ring => "a ring",
            Self::Band => "the band",
            Self::RelaxedRing => "the relaxed ring",
        })
    }
}

/// How the atoms of all nodes of a path lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// On one line, up to the forces that are left. It turns about two axes.
    Line,
    /// It turns about three axes, unless it is a line up to rounding.
    Bent,
}

/// Motions of a system that change none of its energies.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum RigidMotion {
    /// None: the surface holds the system in its place.
    #[default]
    Held,
    /// All atoms move by one vector, as in a periodic cell without fixed
    /// atoms. The metric has three coordinates of one mass for each atom.
    Translation(MassMetric),
    /// An isolated molecule moves and turns. Its coordinates are positions
    /// that are measured from one point in space, not displacements.
    Molecule(MassMetric),
}

/// The orbit of a path under the rigid motions of its system.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RigidOrbit {
    /// Orthonormal directions of the orbit, one per column, over the
    /// coordinates of all nodes.
    pub directions: Array2<f64>,
    /// Logarithm of the volume of the orbit in mass-weighted coordinates, in
    /// a box of unit volume.
    pub log_volume: f64,
    /// Its derivative in the coordinates of all nodes. A line and a bent body
    /// have orbits of different dimensions, so at a line this is the
    /// derivative among lines.
    pub log_volume_gradient: Array1<f64>,
}

impl RigidMotion {
    /// The orbit of a path with the mass-weighted nodes `path`. A single
    /// geometry is a path of one node.
    ///
    /// A molecule turns about three axes here as soon as an atom is off the
    /// common line by more than rounding. A linear molecule from a search is,
    /// by the forces that are left on it. The rates therefore ask its Hessians
    /// whether it is linear.
    pub fn orbit(&self, path: &[Array1<f64>]) -> Result<RigidOrbit, SaddleError> {
        self.orbit_as(path, Shape::Bent)
    }

    /// The orbit of a path with the shape from [`Self::shape`].
    pub(crate) fn orbit_as(
        &self,
        path: &[Array1<f64>],
        shape: Shape,
    ) -> Result<RigidOrbit, SaddleError> {
        let (metric, turns) = match self {
            Self::Held => {
                let coordinates = path.iter().map(|q| q.len()).sum();
                return Ok(RigidOrbit {
                    directions: Array2::zeros((coordinates, 0)),
                    log_volume: 0.0,
                    log_volume_gradient: Array1::zeros(coordinates),
                });
            }
            Self::Translation(metric) => (metric, false),
            Self::Molecule(metric) => (metric, true),
        };
        let Body {
            repeated,
            metric,
            coordinates: body,
        } = Body::new(metric, path)?;
        let mut generators: Vec<Array1<f64>> = (0..3)
            .map(|axis| {
                Array1::from_shape_fn(
                    body.len(),
                    |i| {
                        if i % 3 == axis { repeated[i] } else { 0.0 }
                    },
                )
            })
            .collect();
        let mut log_volume = 0.0;
        let mut log_volume_gradient = Array1::zeros(body.len());
        if turns {
            let (centred, rounding) = centred_nodes(&body, &metric)?;
            let mut rotations = rotations(&centred, rounding)?;
            if shape == Shape::Line && rotations.len() == 3 {
                // The first one has the smallest moment of inertia.
                rotations.remove(0);
            }
            // The orientations of a body are the rotations, those of a line
            // the points of a sphere.
            log_volume += match rotations.len() {
                0 => 0.0,
                2 => rgsafemath_core::ln_certified(4.0 * PI),
                _ => rgsafemath_core::ln_certified(8.0 * PI * PI),
            };
            // The rest is `sum_a ln |t_a|` with `t_a = e_a x q`, about the
            // principal axes `e_a`, whose own turn has no first order.
            for [axis, turned] in rotations {
                let square = turned.dot(&turned);
                log_volume_gradient.scaled_add(-1.0 / square, &about(axis.view(), &turned));
                generators.push(turned);
            }
        }
        let columns: Vec<_> = generators.iter().map(|g| g.view()).collect();
        let columns = stack(Axis(1), &columns)
            .map_err(|_| SaddleError::Shape("rigid generators differ in length".into()))?;
        let (directions, spanned) = orthonormalized(columns.view())?;
        Ok(RigidOrbit {
            directions,
            log_volume: log_volume + spanned,
            log_volume_gradient,
        })
    }

    /// The change `turn` of the Hessian of one node that moves from `position`
    /// by `shift`, made such that the surface stays free of the rotations.
    ///
    /// A surface that does not change when `q` turns has the Hessian
    /// `H (a x q) = a x g`. Its change `T` over a shift `d` therefore obeys
    /// `T (a x (q + d)) = a x (H d + T d / 2) - H (a x d)`, whatever its third
    /// derivatives are. The smallest symmetric change of `turn` achieves that
    /// in the first order of the shift.
    pub(crate) fn turned(
        &self,
        shape: Shape,
        [position, shift]: [&Array1<f64>; 2],
        hessian: &Array2<f64>,
        turn: Array2<f64>,
    ) -> Result<Array2<f64>, SaddleError> {
        let pull = hessian.dot(shift) + turn.dot(shift) * 0.5;
        let rotations = self.turns(shape, &(position + shift))?;
        Ok(free_of_turns(&rotations, [shift, &pull], hessian, turn))
    }

    /// How fast the Hessian of one node may change along the bend, to judge
    /// what an unknown move does.
    pub(crate) fn bending(
        &self,
        shape: Shape,
        position: &Array1<f64>,
        hessian: &Array2<f64>,
    ) -> Result<Bending, SaddleError> {
        let rotations = self.turns(shape, position)?;
        let mut found = Bending {
            offsets: Array1::zeros(position.len()),
            change: Array2::zeros(hessian.dim()),
            rotations: Vec::new(),
        };
        if let [[axis, about_line], [across, largest], [normal, _]] = rotations.as_slice() {
            let (small, large) = (about_line.dot(about_line), largest.dot(largest));
            let share = (large - small) / (large + small);
            found.offsets = -about(axis.view(), about_line) * (share / small);
            let stiffness = yielding(hessian, axis, across)? - yielding(hessian, axis, normal)?;
            for ((a, b), stiffness) in stiffness.indexed_iter() {
                for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
                    found.change[(3 * a + i, 3 * b + j)] =
                        stiffness * (3.0 * across[i] * across[j] + normal[i] * normal[j]);
                }
            }
        }
        found.rotations = rotations;
        Ok(found)
    }

    /// The principal axes of a molecule with their generators.
    fn turns(
        &self,
        shape: Shape,
        position: &Array1<f64>,
    ) -> Result<Vec<[Array1<f64>; 2]>, SaddleError> {
        let Self::Molecule(metric) = self else {
            return Ok(Vec::new());
        };
        let (body, rounding) = centred(position, metric, position.len() / 3)?;
        let mut rotations = rotations(&body, rounding)?;
        if shape == Shape::Line && rotations.len() == 3 {
            rotations.remove(0);
        }
        Ok(rotations)
    }

    /// The gradient `g` at `position` that the Hessian there implies by
    /// `H (a x q) = a x g`, and the root mean square of its errors, from how
    /// badly the three axes agree. Only a molecule has it.
    pub(crate) fn implied_gradient(
        &self,
        position: &Array1<f64>,
        hessian: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, f64)>, SaddleError> {
        let Self::Molecule(metric) = self else {
            return Ok(None);
        };
        let (body, _) = centred(position, metric, position.len() / 3)?;
        let axes = Array2::<f64>::eye(3);
        let pulls: Vec<_> = axes
            .rows()
            .into_iter()
            .map(|axis| hessian.dot(&about(axis, &body)))
            .collect();
        let mut gradient = Array1::<f64>::zeros(position.len());
        for (axis, pull) in axes.rows().into_iter().zip(&pulls) {
            gradient.scaled_add(-0.5, &about(axis, pull));
        }
        let left: f64 = axes
            .rows()
            .into_iter()
            .zip(&pulls)
            .map(|(axis, pull)| {
                let left = pull - &about(axis, &gradient);
                left.dot(&left)
            })
            .sum();
        // Of three values for each coordinate one is fitted, and two add to it.
        let error = (left / (4.0 * position.len() as f64)).sqrt();
        Ok(Some((gradient, error)))
    }

    /// Whether the atoms of all nodes of `path` lie on one line, up to the
    /// forces that are left on them. `stiffness` applies the second derivatives
    /// of the energy or of the action, in any unit, and `what` names the path.
    ///
    /// About its own line a molecule turns by a small move of its atoms across
    /// the line. That costs nothing at a bent minimum, and in a linear molecule
    /// as much as to move them by the same in the plane of the bend. With the
    /// energy `a r^2 / 2 + b r^4 / 4` of the distance `r` from the line the two
    /// have the curvatures `a + b r^2` and `a + 3 b r^2`. Their ratio does not
    /// depend on how far the forces left have moved the atoms, so noise in the
    /// forces does not change the answer.
    ///
    /// Noise in the second derivatives themselves can. `noise` is the standard
    /// deviation that it gives the stiffness against a direction, and an answer
    /// that twice of it could turn into the other one is an error. A relaxed ring
    /// has its band to fall back on, so it is an error there too when noise could
    /// have made a bent molecule of one that leaves the answer open.
    pub(crate) fn shape(
        &self,
        path: &[Array1<f64>],
        stiffness: impl Fn(&Array1<f64>) -> Array1<f64>,
        noise: impl Fn(&Array1<f64>) -> f64,
        holder: Holder,
    ) -> Result<Shape, SaddleError> {
        let Self::Molecule(metric) = self else {
            return Ok(Shape::Bent);
        };
        let body = Body::new(metric, path)?;
        let (centred, rounding) = centred_nodes(&body.coordinates, &body.metric)?;
        let rotations = rotations(&centred, rounding)?;
        let [[axis, turn], _, _] = rotations.as_slice() else {
            return Ok(Shape::Line);
        };
        // A quarter turn about the axis takes the offsets from the line to
        // minus these.
        let bend = -about(axis.view(), turn);
        let turned = turn.dot(&stiffness(turn));
        // By the atoms of the molecule, over all nodes: the springs between
        // the nodes then add to each of them.
        let mut bends = vec![0.0; metric.len() / 3];
        let pull = stiffness(&bend);
        for (i, (v, pull)) in bend.iter().zip(&pull).enumerate() {
            bends[i % metric.len() / 3] += v * pull;
        }
        let single: f64 = bends.iter().map(|v| v.abs()).sum();
        let bent = bends.iter().sum::<f64>().max(STIFFNESS * single);
        let ratio = turned / bent;
        let is_bent = turned.abs() <= TURNS * bent;
        let is_line = (BENDS..=BENDS.recip()).contains(&ratio);
        let [turn_noise, bend_noise] = [turn, &bend].map(|v| 2.0 * noise(v));
        let could_be_bent = turned.abs() - turn_noise <= TURNS * (bent + bend_noise);
        let could_be_line = turned + turn_noise >= BENDS * (bent - bend_noise)
            && turned - turn_noise <= BENDS.recip() * (bent + bend_noise);
        let could_be_open = holder == Holder::RelaxedRing
            && turned.abs() + turn_noise > TURNS * (bent - bend_noise);
        let by_noise = turn_noise + bend_noise > 0.0
            && ((could_be_bent && !is_bent)
                || (could_be_line && !is_line)
                || (could_be_open && is_bent));
        if by_noise {
            return Err(SaddleError::Invalid(format!(
                "noise in the forces hides in the Hessians whether the molecule of {holder} is linear, and so how many rotations it has. Take the Hessians over a longer step, or from forces with less noise"
            )));
        }
        if is_bent {
            return Ok(Shape::Bent);
        }
        if is_line {
            return Ok(Shape::Line);
        }
        Err(SaddleError::Invalid(format!(
            "it is open whether the molecule of {holder} is linear, and so how many rotations it has: a turn about its axis is {ratio:.2} times as stiff as its bend, where a linear molecule has 1 and a bent one 0. Relax it further, or put its atoms on one line if it is linear"
        )))
    }
}

/// All nodes of a path as one body.
struct Body {
    /// Square roots of one node, repeated once for every node.
    ///
    /// The translation generators read this vector.
    repeated: Array1<f64>,
    /// Masses of one node. Later nodes read the same masses.
    metric: MassMetric,
    coordinates: Array1<f64>,
}

impl Body {
    fn new(metric: &MassMetric, path: &[Array1<f64>]) -> Result<Self, SaddleError> {
        let d = metric.len();
        if !d.is_multiple_of(3) || path.is_empty() || path.iter().any(|q| q.len() != d) {
            return Err(SaddleError::Shape(format!(
                "a body of {d} masses needs three coordinates per atom in every node"
            )));
        }
        if path.iter().flatten().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("nodes of a rigid body"));
        }
        let roots = metric.sqrt_vector();
        let repeated: Array1<f64> = path.iter().flat_map(|_| roots.iter().copied()).collect();
        check_atom_masses(metric, d / 3)?;
        Ok(Self {
            repeated,
            metric: metric.clone(),
            coordinates: path.iter().flatten().copied().collect(),
        })
    }
}

/// A body about its centre of mass, and how much that rounds it, by its
/// distance from the origin.
fn centred(
    body: &Array1<f64>,
    metric: &MassMetric,
    atoms: usize,
) -> Result<(Array1<f64>, f64), SaddleError> {
    let centre = centre_of_mass(body.view(), metric, atoms)?;
    let rounding = 64.0 * f64::EPSILON * body.dot(body).sqrt();
    Ok((center(body.view(), metric, centre), rounding))
}

/// The same centring as [`centred`], walking one node of `metric` at a time.
fn centred_nodes(
    coordinates: &Array1<f64>,
    metric: &MassMetric,
) -> Result<(Array1<f64>, f64), SaddleError> {
    let centre = centre_of_nodes(coordinates.view(), metric)?;
    let rounding = 64.0 * f64::EPSILON * coordinates.dot(coordinates).sqrt();
    Ok((
        center_of_nodes(coordinates.view(), metric, centre),
        rounding,
    ))
}

/// `axis x p` for the three coordinates `p` of every atom. With `q = sqrt(m) x`
/// this is how a small rotation moves the atoms.
fn about(axis: ArrayView1<'_, f64>, body: &Array1<f64>) -> Array1<f64> {
    let mut turned = Array1::zeros(body.len());
    for (mut out, p) in turned
        .exact_chunks_mut(3)
        .into_iter()
        .zip(body.exact_chunks(3))
    {
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            out[i] = axis[j] * p[k] - axis[k] * p[j];
        }
    }
    turned
}

/// The principal axes of a body about which a rotation moves it by more than
/// its `rounding`, each with its generator. The generators about other axes
/// are not orthogonal, and for a line it takes three of them to span the two
/// that it has.
fn rotations(centred: &Array1<f64>, rounding: f64) -> Result<Vec<[Array1<f64>; 2]>, SaddleError> {
    let mut inertia = Array2::<f64>::eye(3) * centred.dot(centred);
    for p in centred.exact_chunks(3) {
        for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
            inertia[(i, j)] -= p[i] * p[j];
        }
    }
    let (_, axes) = exact_eigh(inertia.view())?;
    let least = rounding.max(ROTATION_TOLERANCE * centred.dot(centred).sqrt());
    Ok(axes
        .columns()
        .into_iter()
        .map(|axis| [axis.to_owned(), about(axis, centred)])
        .filter(|[_, turned]| turned.dot(turned).sqrt() > least)
        .collect())
}

/// How the Hessian of a molecule may change along its bend.
///
/// Nothing at one place tells how a bend changes along itself. This takes the
/// potential `a r^2 / 2 + b r^4 / 4` of the distance `r` from the line, whose
/// curvatures at `r` are `a + 3 b r^2` in the plane of the bend and `a + b r^2`
/// across it. That has the right size and not the right value.
pub(crate) struct Bending {
    /// Its product with a move is the relative change of `r`.
    offsets: Array1<f64>,
    /// The change of the Hessian when `r` doubles.
    change: Array2<f64>,
    rotations: Vec<[Array1<f64>; 2]>,
}

impl Bending {
    /// The change of `hessian` per unit of the move `shift`, on top of its known
    /// part `turn`.
    pub(crate) fn along(
        &self,
        shift: &Array1<f64>,
        hessian: &Array2<f64>,
        mut turn: Array2<f64>,
    ) -> Array2<f64> {
        turn.scaled_add(self.offsets.dot(shift), &self.change);
        let pull = hessian.dot(shift);
        free_of_turns(&self.rotations, [shift, &pull], hessian, turn)
    }
}

/// The stiffness between the atoms along `across` where they give way along
/// `axis`, so that the bonds of a bent molecule add nothing to its bend.
fn yielding(
    hessian: &Array2<f64>,
    axis: &Array1<f64>,
    across: &Array1<f64>,
) -> Result<Array2<f64>, SaddleError> {
    let atoms = hessian.nrows() / 3;
    let between = |v: &Array1<f64>, w: &Array1<f64>| {
        Array2::from_shape_fn((atoms, atoms), |(a, b)| {
            let block = hessian.slice(s![3 * a..3 * a + 3, 3 * b..3 * b + 3]);
            v.dot(&block.dot(w))
        })
    };
    let (values, vectors) = exact_eigh(symmetrized(between(axis, axis).view()).view())?;
    let coupled = between(across, axis).dot(&vectors);
    let least = SOFTEST * values.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
    // Free motions and the way over a barrier have no stiffness to divide by.
    let inverse = values.mapv(|v| v / (v * v + least * least));
    Ok(between(across, across) - (&coupled * &inverse).dot(&coupled.t()))
}

/// The smallest symmetric change of `turn` with which a Hessian that goes along
/// `shift`, where the gradient changes by `pull`, keeps the `rotations` free.
fn free_of_turns(
    rotations: &[[Array1<f64>; 2]],
    [shift, pull]: [&Array1<f64>; 2],
    hessian: &Array2<f64>,
    mut turn: Array2<f64>,
) -> Array2<f64> {
    // The generators about the principal axes are orthogonal.
    for [axis, turned] in rotations {
        let length = turned.dot(turned).sqrt();
        let along = turned / length;
        let wanted = about(axis.view(), pull) - hessian.dot(&about(axis.view(), shift));
        let mut missing = wanted / length - turn.dot(&along);
        let own = along.dot(&missing);
        missing.scaled_add(-0.5 * own, &along);
        for (i, a) in along.iter().enumerate() {
            for (j, m) in missing.iter().enumerate() {
                turn[(i, j)] += a * m;
                turn[(j, i)] += a * m;
            }
        }
    }
    turn
}

pub(crate) fn check_atom_masses(metric: &MassMetric, atoms: usize) -> Result<(), SaddleError> {
    for atom in 0..atoms {
        let m = metric.sqrt_at(3 * atom);
        if !(m.is_finite() && m > 0.0) {
            return Err(SaddleError::Invalid(
                "atomic masses must be finite and positive".into(),
            ));
        }
        for axis in 1..3 {
            let other = metric.sqrt_at(3 * atom + axis);
            if (other - m).abs() > 0.0 {
                return Err(SaddleError::Invalid(
                    "the three coordinate masses of an atom are one atomic mass".into(),
                ));
            }
        }
    }
    Ok(())
}

/// `sum (root * q) / sum (root * root)`, one atom at a time, in the given order.
fn centre_from_roots(
    atoms: impl IntoIterator<Item = (f64, [f64; 3])>,
) -> Result<[f64; 3], SaddleError> {
    let mut mass = 0.0;
    let mut moment = [0.0; 3];
    for (root, place) in atoms {
        let weight = root * root;
        mass += weight;
        for axis in 0..3 {
            moment[axis] += root * place[axis];
        }
    }
    if mass <= 0.0 || mass.is_nan() {
        return Err(SaddleError::Invalid(
            "a molecule needs a positive total mass".into(),
        ));
    }
    Ok([moment[0] / mass, moment[1] / mass, moment[2] / mass])
}

fn place_at(q: ArrayView1<f64>, atom: usize) -> [f64; 3] {
    [q[3 * atom], q[3 * atom + 1], q[3 * atom + 2]]
}

/// `q - root * com`, one coordinate at a time.
fn center_by_roots(
    q: ArrayView1<f64>,
    roots: impl IntoIterator<Item = f64>,
    com: [f64; 3],
) -> Array1<f64> {
    let mut out = q.to_owned();
    for (index, root) in roots.into_iter().enumerate() {
        out[index] -= root * com[index % 3];
    }
    out
}

pub(crate) fn centre_of_mass(
    q: ArrayView1<f64>,
    metric: &MassMetric,
    atoms: usize,
) -> Result<[f64; 3], SaddleError> {
    centre_from_roots((0..atoms).map(|atom| (metric.sqrt_at(3 * atom), place_at(q, atom))))
}

/// Centre of every node, reading `sqrt_at(i)` inside the metric of one node.
fn centre_of_nodes(
    coordinates: ArrayView1<f64>,
    metric: &MassMetric,
) -> Result<[f64; 3], SaddleError> {
    let width = metric.len();
    let mut atoms = Vec::new();
    for node in coordinates.exact_chunks(width) {
        for atom in 0..width / 3 {
            atoms.push((metric.sqrt_at(3 * atom), place_at(node, atom)));
        }
    }
    centre_from_roots(atoms)
}

/// `sqrt(m) (x - com)`, which is `q - sqrt(m) com`.
pub(crate) fn center(q: ArrayView1<f64>, metric: &MassMetric, com: [f64; 3]) -> Array1<f64> {
    center_by_roots(q, (0..q.len()).map(|index| metric.sqrt_at(index)), com)
}

fn center_of_nodes(
    coordinates: ArrayView1<f64>,
    metric: &MassMetric,
    com: [f64; 3],
) -> Array1<f64> {
    let width = metric.len();
    let mut roots = Vec::with_capacity(coordinates.len());
    for _node in coordinates.exact_chunks(width) {
        for index in 0..width {
            roots.push(metric.sqrt_at(index));
        }
    }
    center_by_roots(coordinates, roots, com)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mass_metric::{MetricCovector, MetricPoint, MetricTangent};
    use ndarray::array;

    const MASSES: [f64; 3] = [1.0, 16.0, 2.5];

    fn metric() -> MassMetric {
        MassMetric::atoms(Array1::from(MASSES.to_vec()).view(), 9).unwrap()
    }

    /// Mass-weighted positions of three atoms.
    fn weighted(x: &Array1<f64>) -> Array1<f64> {
        x * &metric().sqrt_vector()
    }

    fn turned(x: &Array1<f64>, angles: [f64; 3], shift: [f64; 3]) -> Array1<f64> {
        let mut out = x.clone();
        for (axis, angle) in angles.into_iter().enumerate() {
            let (s, c) = angle.sin_cos();
            let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
            for mut p in out.exact_chunks_mut(3) {
                (p[i], p[j]) = (c * p[i] - s * p[j], s * p[i] + c * p[j]);
            }
        }
        for mut p in out.exact_chunks_mut(3) {
            p += &Array1::from(shift.to_vec());
        }
        out
    }

    fn bent() -> Vec<Array1<f64>> {
        vec![
            array![0.1, 0.0, 0.3, 1.0, 0.2, 0.0, 1.8, 1.1, -0.2],
            array![0.0, 0.2, 0.2, 1.1, 0.1, 0.1, 1.5, 1.3, 0.0],
        ]
    }

    /// Two nodes with their atoms on one line through `direction`.
    fn straight(direction: [f64; 3]) -> Vec<Array1<f64>> {
        [[-1.2, 0.3, 1.4], [-1.1, 0.1, 1.7]]
            .map(|along| {
                Array1::from_shape_fn(9, |i| {
                    along[i / 3] * direction[i % 3] + 0.4 * (i % 3) as f64
                })
            })
            .to_vec()
    }

    /// Mass and tensor of inertia of all atoms of all nodes, from their
    /// textbook sums.
    fn inertia(path: &[Array1<f64>]) -> (f64, Array2<f64>) {
        let atoms = || {
            path.iter()
                .flat_map(|x| (0..3).map(|a| (MASSES[a], [x[3 * a], x[3 * a + 1], x[3 * a + 2]])))
        };
        let mass: f64 = atoms().map(|(m, _)| m).sum();
        let centre: Vec<f64> = (0..3)
            .map(|i| atoms().map(|(m, x)| m * x[i]).sum::<f64>() / mass)
            .collect();
        let tensor = Array2::from_shape_fn((3, 3), |(i, j)| {
            atoms()
                .map(|(m, x)| {
                    let p = [x[0] - centre[0], x[1] - centre[1], x[2] - centre[2]];
                    let square = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                    m * (if i == j { square } else { 0.0 } - p[i] * p[j])
                })
                .sum()
        });
        (mass, tensor)
    }

    fn determinant(a: &Array2<f64>) -> f64 {
        a[(0, 0)] * (a[(1, 1)] * a[(2, 2)] - a[(1, 2)] * a[(2, 1)])
            - a[(0, 1)] * (a[(1, 0)] * a[(2, 2)] - a[(1, 2)] * a[(2, 0)])
            + a[(0, 2)] * (a[(1, 0)] * a[(2, 1)] - a[(1, 1)] * a[(2, 0)])
    }

    fn orbit(motion: &RigidMotion, path: &[Array1<f64>]) -> RigidOrbit {
        let path: Vec<_> = path.iter().map(weighted).collect();
        motion.orbit(&path).unwrap()
    }

    fn assert_orthonormal(directions: &Array2<f64>) {
        let gram = directions.t().dot(directions) - Array2::<f64>::eye(directions.ncols());
        assert!(gram.iter().all(|v| v.abs() < 1e-14), "{gram}");
    }

    #[test]
    fn the_volume_of_a_bent_body_is_that_of_its_mass_and_inertia() {
        let path = bent();
        let (mass, tensor) = inertia(&path);
        let found = orbit(&RigidMotion::Molecule(metric()), &path);
        assert_eq!(found.directions.dim(), (18, 6));
        assert_orthonormal(&found.directions);
        let expected = 1.5 * mass.ln() + 0.5 * determinant(&tensor).ln() + (8.0 * PI * PI).ln();
        assert!((found.log_volume - expected).abs() < 1e-14);
        let moved = orbit(&RigidMotion::Translation(metric()), &path);
        assert_eq!(moved.directions.dim(), (18, 3));
        assert!((moved.log_volume - 1.5 * mass.ln()).abs() < 1e-14);
    }

    #[test]
    fn a_line_turns_about_two_axes_in_every_orientation() {
        let root = 14.0_f64.sqrt();
        for direction in [
            [1.0, 0.0, 0.0],
            [0.0, 0.6, 0.8],
            [1.0 / root, 2.0 / root, 3.0 / root],
        ] {
            let path = straight(direction);
            let (mass, tensor) = inertia(&path);
            // The two moments across a line are equal, and half of the trace.
            let moment = 0.5 * tensor.diag().sum();
            let found = orbit(&RigidMotion::Molecule(metric()), &path);
            assert_eq!(found.directions.ncols(), 5, "{direction:?}");
            assert_orthonormal(&found.directions);
            let expected = 1.5 * mass.ln() + moment.ln() + (4.0 * PI).ln();
            assert!((found.log_volume - expected).abs() < 1e-14);
        }
    }

    /// The turn about the axis is a twentieth as stiff as the bend.
    #[test]
    fn a_relaxed_ring_is_bent_only_where_noise_leaves_it_no_choice() {
        let mut path = straight([1.0, 0.0, 0.0]);
        for node in &mut path {
            node[4] += 1e-3;
            *node = weighted(node);
        }
        let stiffness = |v: &Array1<f64>| {
            let each = [1.0, 1.0, 0.05];
            Array1::from_shape_fn(v.len(), |i| each[i % 3] * v[i])
        };
        let motion = RigidMotion::Molecule(metric());
        let shape = |noise: f64, holder| {
            let found = motion.shape(&path, stiffness, |v| noise * v.dot(v), holder);
            found.map_err(|error| error.to_string())
        };
        assert_eq!(shape(0.08, Holder::Band), Ok(Shape::Bent));
        assert_eq!(shape(0.05, Holder::RelaxedRing), Ok(Shape::Bent));
        let open = shape(0.08, Holder::RelaxedRing).unwrap_err();
        assert!(open.contains("the relaxed ring is linear"), "{open}");
    }

    /// Bent by a small angle, a molecule has a short third rotation, whose
    /// direction must not lose its right angle with the other two.
    #[test]
    fn an_almost_straight_body_keeps_its_directions_orthonormal() {
        for bend in [1e-3, 1e-6, 1e-9] {
            let mut path = straight([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]);
            path[0][4] += bend;
            let found = orbit(&RigidMotion::Molecule(metric()), &path);
            assert_eq!(found.directions.ncols(), 6, "{bend}");
            assert_orthonormal(&found.directions);
        }
    }

    #[test]
    fn placing_the_molecule_elsewhere_changes_no_volume() {
        for path in [bent(), straight([0.0, 0.0, 1.0])] {
            let motion = RigidMotion::Molecule(metric());
            let here = orbit(&motion, &path).log_volume;
            let there: Vec<_> = path
                .iter()
                .map(|x| turned(x, [0.4, -1.1, 2.3], [5.0, -7.0, 3.0]))
                .collect();
            assert!((orbit(&motion, &there).log_volume - here).abs() < 1e-13);
        }
    }

    /// Along any direction for a bent body, and along the line for a line.
    #[test]
    fn the_volume_changes_as_its_gradient_says() {
        let motion = RigidMotion::Molecule(metric());
        let wave = |i: usize| (1.7 * i as f64 + 0.3).sin();
        let line = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let any = Array1::from_shape_fn(18, wave);
        let stretch = Array1::from_shape_fn(18, |i| wave(i / 3) * line[i % 3]);
        for (path, change) in [(bent(), any), (straight(line), stretch)] {
            let found = orbit(&motion, &path);
            let at = |step: f64| {
                let moved: Vec<_> = path
                    .iter()
                    .zip(change.exact_chunks(9))
                    .map(|(x, along)| x + &(&along * step))
                    .collect();
                orbit(&motion, &moved).log_volume
            };
            // The central difference of fourth order.
            let step = 3e-4;
            let across = |width: f64| at(width * step) - at(-width * step);
            let slope = (8.0 * across(1.0) - across(2.0)) / (12.0 * step);
            let weighted: Array1<f64> = change
                .exact_chunks(9)
                .into_iter()
                .flat_map(|along| &along * &metric().sqrt_vector())
                .collect();
            let along = found.log_volume_gradient.dot(&weighted);
            assert!((along - slope).abs() < 1e-10, "{along} {slope}");
            // Moving and turning the body as a whole changes nothing.
            let rigid = found.directions.t().dot(&found.log_volume_gradient);
            assert!(rigid.iter().all(|v| v.abs() < 1e-14), "{rigid}");
        }
    }

    /// The directions are those in which a function of the distances is flat,
    /// at a node that is not stationary for it.
    #[test]
    fn distances_do_not_change_along_the_orbit() {
        let path = bent();
        let found = orbit(&RigidMotion::Molecule(metric()), &path);
        let roots = metric().sqrt_vector();
        for direction in found.directions.columns() {
            for (node, x) in path.iter().enumerate() {
                let step = direction.slice(s![9 * node..9 * node + 9]);
                let velocity = &step / &roots;
                for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                    let rate: f64 = (0..3)
                        .map(|i| {
                            (x[3 * a + i] - x[3 * b + i])
                                * (velocity[3 * a + i] - velocity[3 * b + i])
                        })
                        .sum();
                    assert!(rate.abs() < 1e-15);
                }
            }
        }
    }

    /// Springs of the length 1 between all atoms, which pull at `q`.
    fn sprung(q: &Array1<f64>) -> (Array1<f64>, Array2<f64>) {
        let roots = metric().sqrt_vector();
        let x = q / &roots;
        let (mut gradient, mut hessian) = (Array1::zeros(9), Array2::zeros((9, 9)));
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            let apart = Array1::from_shape_fn(3, |i| x[3 * a + i] - x[3 * b + i]);
            let length = apart.dot(&apart).sqrt();
            for i in 0..3 {
                let pull = (1.0 - 1.0 / length) * apart[i];
                gradient[3 * a + i] += pull;
                gradient[3 * b + i] -= pull;
                for j in 0..3 {
                    let own = if i == j { 1.0 - 1.0 / length } else { 0.0 };
                    let block = own + apart[i] * apart[j] / length.powi(3);
                    for (c, d, sign) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                        hessian[(3 * c + i, 3 * d + j)] += sign * block;
                    }
                }
            }
        }
        for ((i, j), h) in hessian.indexed_iter_mut() {
            *h /= roots[i] * roots[j];
        }
        (gradient / &roots, hessian)
    }

    #[test]
    fn the_hessian_of_a_molecule_tells_its_gradient() {
        let q = weighted(&bent()[0]);
        let (gradient, hessian) = sprung(&q);
        let motion = RigidMotion::Molecule(metric());
        let (found, error) = motion.implied_gradient(&q, &hessian).unwrap().unwrap();
        assert!((&found - &gradient).iter().all(|v| v.abs() < 1e-14));
        assert!(error < 1e-14 && gradient.dot(&gradient) > 0.1);
        // A field that holds the molecule leaves the axes at odds.
        let field = Array2::from_diag(&Array1::linspace(0.1, 0.9, 9));
        let held = motion.implied_gradient(&q, &(hessian + field)).unwrap();
        assert!(held.unwrap().1 > 0.01);
        let other = RigidMotion::Translation(metric());
        assert!(
            other
                .implied_gradient(&q, &Array2::eye(9))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_moved_hessian_keeps_the_rotations_free() {
        let q = weighted(&bent()[0]);
        let (_, hessian) = sprung(&q);
        let motion = RigidMotion::Molecule(metric());
        let way = Array1::from_shape_fn(9, |i| (1.3 * i as f64 + 0.4).sin());
        // What is left on a rotation, with and without the change.
        let left = |step: f64| {
            let shift = &way * step;
            let moved = &q + &shift;
            let exact = sprung(&moved).1 - &hessian;
            let none = Array2::zeros((9, 9));
            let found = motion
                .turned(Shape::Bent, [&q, &shift], &hessian, none)
                .unwrap();
            assert!((&found - &found.t()).iter().all(|v| v.abs() < 1e-14));
            let (centred, rounding) = centred(&moved, &metric(), 3).unwrap();
            let turns = rotations(&centred, rounding).unwrap();
            assert_eq!(turns.len(), 3);
            let size = |change: &Array2<f64>| -> f64 {
                let parts = turns.iter().map(|[_, turn]| change.dot(turn));
                parts.map(|v| v.dot(&v)).sum::<f64>().sqrt()
            };
            [size(&(&exact - &found)), size(&exact)]
        };
        let ([long, whole], [short, _]) = (left(2e-2), left(1e-2));
        assert!(long < 0.02 * whole, "{long} {whole}");
        assert!((3.5..4.5).contains(&(long / short)), "{long} {short}");
    }

    #[test]
    fn a_held_system_has_no_orbit() {
        let found = orbit(&RigidMotion::Held, &bent());
        assert_eq!(found.directions.dim(), (18, 0));
        assert_eq!(found.log_volume, 0.0);
        assert_eq!(found.log_volume_gradient, Array1::<f64>::zeros(18));
    }

    #[test]
    fn a_point_moves_but_does_not_turn() {
        let one = MassMetric::atoms(array![2.0].view(), 3).unwrap();
        let motion = RigidMotion::Molecule(one);
        let found = motion.orbit(&[array![0.3, 0.1, -2.0]]).unwrap();
        assert_eq!(found.directions.dim(), (3, 3));
        assert!((found.log_volume - 1.5 * 2.0_f64.ln()).abs() < 1e-15);
        assert_eq!(found.log_volume_gradient, Array1::<f64>::zeros(3));
    }

    #[test]
    fn unusable_bodies_are_refused() {
        let motion = RigidMotion::Molecule(metric());
        assert!(motion.orbit(&[]).is_err());
        assert!(motion.orbit(&[array![0.0, 1.0, 2.0]]).is_err());
        let mut broken = bent();
        broken[1][3] = f64::NAN;
        assert!(motion.orbit(&broken).is_err());
        // One mass per atom, three coordinates each.
        let uneven = MassMetric::coordinates(array![1.0, 1.0, 2.0].view(), 3).unwrap();
        let motion = RigidMotion::Translation(uneven);
        assert!(motion.orbit(&[array![0.0, 1.0, 2.0]]).is_err());
        let flat = MassMetric::unit(2).unwrap();
        let motion = RigidMotion::Molecule(flat);
        assert!(motion.orbit(&[array![0.0, 1.0]]).is_err());
    }

    #[test]
    fn the_mass_metric_types_are_rgsaddles() {
        assert_eq!(
            std::any::TypeId::of::<MassMetric>(),
            std::any::TypeId::of::<rgsaddle::MassMetric>()
        );
        let components = array![1.0, 2.0, 3.0];
        let point = MetricPoint::new(components.view());
        let _: rgsaddle::MetricPoint<'_> = point;
        let tangent = MetricTangent::new(components.view());
        let _: rgsaddle::MetricTangent<'_> = tangent;
        let covector = MetricCovector::new(components.view());
        let _: rgsaddle::MetricCovector<'_> = covector;
    }

    /// An index past a unit metric is refused.
    #[test]
    fn a_unit_metric_refuses_an_index_past_its_length() {
        let metric = MassMetric::unit(3).unwrap();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| metric.sqrt_at(3)));
        let Err(payload) = caught else {
            panic!("sqrt_at past a unit metric returned 1");
        };
        let text = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(text.contains("mass metric index out of range"), "{text}");
    }

    /// Two nodes, masses 1 and 4, at a hand-computed centre.
    #[test]
    fn several_nodes_of_unequal_mass_share_one_metric() {
        let metric = MassMetric::atoms(array![1.0, 4.0].view(), 6).unwrap();
        let masses: [f64; 4] = [1.0, 4.0, 1.0, 4.0];
        let places = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let mut q = Array1::zeros(12);
        for (atom, (mass, place)) in masses.iter().zip(places).enumerate() {
            let root = mass.sqrt();
            for axis in 0..3 {
                q[3 * atom + axis] = root * place[axis];
            }
        }
        let mut moment = [0.0; 3];
        for (mass, place) in masses.iter().zip(places) {
            for axis in 0..3 {
                moment[axis] += mass * place[axis];
            }
        }
        let total: f64 = masses.iter().sum();
        let expected = [moment[0] / total, moment[1] / total, moment[2] / total];
        let (centred, _) = centred_nodes(&q, &metric).unwrap();
        for (atom, (mass, place)) in masses.iter().zip(places).enumerate() {
            let root = mass.sqrt();
            for axis in 0..3 {
                assert_eq!(
                    centred[3 * atom + axis],
                    root * (place[axis] - expected[axis]),
                    "atom {atom} axis {axis}"
                );
            }
        }
        let path = [
            Array1::from_shape_fn(6, |index| q[index]),
            Array1::from_shape_fn(6, |index| q[6 + index]),
        ];
        let translated = RigidMotion::Translation(metric.clone())
            .orbit(&path)
            .unwrap();
        assert_eq!(translated.directions.dim(), (12, 3));
        let length = total.sqrt();
        assert!((translated.log_volume - 1.5 * total.ln()).abs() < 1e-15);
        for (atom, mass) in masses.iter().enumerate() {
            assert_eq!(translated.directions[(3 * atom, 0)], mass.sqrt() / length);
        }
        let turned = RigidMotion::Molecule(metric).orbit(&path).unwrap();
        assert_eq!(turned.directions.dim(), (12, 6));
    }

    /// A unit metric of one bent node covers both nodes.
    #[test]
    fn several_nodes_of_unit_mass_share_one_metric() {
        let metric = MassMetric::unit(9).unwrap();
        assert!(metric.is_identity());
        let path = bent();
        let q: Array1<f64> = path.iter().flat_map(|node| node.iter().copied()).collect();
        let atoms = q.len() / 3;
        let mut moment = [0.0; 3];
        for (index, value) in q.iter().enumerate() {
            moment[index % 3] += value;
        }
        let expected = [
            moment[0] / atoms as f64,
            moment[1] / atoms as f64,
            moment[2] / atoms as f64,
        ];
        let (centred, _) = centred_nodes(&q, &metric).unwrap();
        for (index, value) in q.iter().enumerate() {
            assert_eq!(centred[index], value - expected[index % 3]);
        }
        let translated = RigidMotion::Translation(metric.clone())
            .orbit(&path)
            .unwrap();
        assert_eq!(translated.directions.dim(), (q.len(), 3));
        let per_axis = atoms as f64;
        assert!((translated.log_volume - 1.5 * per_axis.ln()).abs() < 1e-15);
        let turned = RigidMotion::Molecule(metric).orbit(&path).unwrap();
        assert_eq!(turned.directions.ncols(), 6);
    }
}
