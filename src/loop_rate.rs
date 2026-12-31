//! Thermal decay rates and constrained weights from closed loops.
//!
//! A closed path that leaves a metastable well and returns to it is a saddle
//! of the thermal action with one unstable direction. The Gaussian over that
//! direction makes the partition function complex, and the rate is its
//! imaginary part relative to the partition function of the well,
//!
//! ```text
//! rate = (2 / T) |Im Z| / Z_well,   T = beta hbar
//! ```
//!
//! (Langer, Ann. Phys. 41, 108 (1967), doi:10.1016/0003-4916(67)90200-X;
//! Miller, J. Chem. Phys. 62, 1899 (1975), doi:10.1063/1.430676; Callan and
//! Coleman, Phys. Rev. D 16, 1762 (1977), doi:10.1103/PhysRevD.16.1762; for
//! a finite temperature Affleck, Phys. Rev. Lett. 46, 388 (1981),
//! doi:10.1103/PhysRevLett.46.388).
//!
//! The loop can start at any imaginary time, so its saddles form a line, and
//! a surface when other coordinates are soft as well. Such coordinates are
//! not Gaussian and are kept. For each of their values `theta` the loop is
//! held on the planes `N(theta)^T q = c(theta)`, its other directions are
//! integrated as a Gaussian, and what is left is
//!
//! ```text
//! rate = s / (T Z_well) (2 pi hbar)^(-m/2)
//!        integral dtheta J(theta) exp(-S(theta) / hbar) |det K(theta)|^(-1/2)
//! ```
//!
//! with `m` planes, their Jacobian `J` ([`log_plane_jacobian`]), and `s` the
//! number of equivalent families; the half of the Gaussian over the unstable
//! direction has cancelled the factor two. This is the method of collective
//! coordinates of Gervais and Sakita (Phys. Rev. D 11, 2943 (1975),
//! doi:10.1103/PhysRevD.11.2943). [`log_family_rate`] adds up a supplied
//! family, and [`ArcState::rate`] is the rate of one stationary arc, whose
//! only soft coordinate is the time at which it starts.
//!
//! [`log_constrained_weight`] is the same sum for loops that are positive on
//! their planes: the thermal density of an observable, with no rate in it.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rgsafemath_core::blue_norm2;
use rgsafemath_core::{log_sinh_positive, log_sum_exp_certified};

use crate::arc_search::ArcState;
use crate::arc_tail::{ArcQuadrature, ArcTailAction};
use crate::continuous_rate::{ContinuousLoop, LoopNode};
use crate::cyclic_chain::{CyclicChain, CyclicDeterminant, require_normals};
use crate::error::SaddleError;
use crate::gaussian_segment::{
    GaussianSegment, NormalModes, exact_segment, exceeds, frobenius, symmetrized,
};
use crate::harmonic_reference::PotentialEvaluation;
use crate::orbit_check::{refuse_wrong_forces, require_corrected_orbit, require_orbit};
use crate::path_search::{blocks, norm};
use crate::rigid_motion::{RigidMotion, Shape};
use crate::ring_rate::DEVIATIONS;
use crate::segment_chain::Inertia;

/// One loop of a family, at one value of the coordinates that are kept.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyLoop {
    pub action: f64,
    /// Quadrature weight in the kept coordinates.
    pub weight: f64,
    /// Logarithm of the Jacobian of the planes.
    pub log_jacobian: f64,
    /// Fluctuations on the planes.
    pub fluctuations: CyclicDeterminant,
}

/// An orthonormal basis of the columns of `matrix`, and the logarithm of the
/// volume that they span, which is `log |det|` when it is square. The columns
/// may have any units: a column counts as dependent by its angle to the ones
/// before it.
pub(crate) fn orthonormalized(
    matrix: ArrayView2<'_, f64>,
) -> Result<(Array2<f64>, f64), SaddleError> {
    let (rows, columns) = matrix.dim();
    if columns == 0 || rows < columns {
        return Err(SaddleError::Shape(format!(
            "{rows} coordinates cannot hold {columns} independent directions"
        )));
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("constraint directions"));
    }
    let mut basis = Array2::<f64>::zeros((rows, columns));
    let mut log_volume = 0.0;
    for (j, column) in matrix.columns().into_iter().enumerate() {
        let length = blue_norm2(&column.to_vec());
        let mut unit = column.mapv(|v| v / length);
        let previous = basis.slice(s![.., ..j]);
        // The second pass removes what rounding left of the first.
        for _ in 0..2 {
            unit -= &previous.dot(&previous.t().dot(&unit));
        }
        let height = unit.dot(&unit).sqrt();
        // A zero column has no direction: its height is not a number.
        if height.is_nan() || height <= 128.0 * f64::EPSILON * columns as f64 {
            return Err(SaddleError::Singular(j));
        }
        log_volume += rgsafemath_core::ln_certified(length) + rgsafemath_core::ln_certified(height);
        basis.column_mut(j).assign(&(unit / height));
    }
    Ok((basis, log_volume))
}

/// Logarithm of the Jacobian of the planes `N(theta)^T q = c(theta)` at the
/// loop `point`, `log |det (dc/dtheta_b - (dN/dtheta_b)^T q)|`.
///
/// `normals` holds one plane per column, jointly orthonormal, and
/// `normal_derivatives` one matrix per coordinate `theta_b` that keeps it so.
/// Column `b` of `target_derivatives` is `dc / dtheta_b`. The coordinates may
/// have any units. A chart that is singular at `point` is refused: its
/// Gaussian has no density there.
pub fn log_plane_jacobian(
    normals: ArrayView2<'_, f64>,
    normal_derivatives: &[Array2<f64>],
    target_derivatives: ArrayView2<'_, f64>,
    point: ArrayView1<'_, f64>,
) -> Result<f64, SaddleError> {
    let normals = require_normals(Some(normals), point.len())?;
    let m = normals.ncols();
    if normal_derivatives.len() != m
        || target_derivatives.dim() != (m, m)
        || normal_derivatives.iter().any(|v| v.dim() != normals.dim())
    {
        return Err(SaddleError::Shape(format!(
            "{m} planes need as many coordinates and their derivatives in each"
        )));
    }
    let mut jacobian = target_derivatives.to_owned();
    for (b, derivative) in normal_derivatives.iter().enumerate() {
        let turn = normals.t().dot(derivative);
        let size = frobenius(derivative.view());
        if exceeds(frobenius((&turn + &turn.t()).view()), 1e-12 * size) {
            return Err(SaddleError::Invalid(
                "the planes of a family must stay orthonormal along its coordinates".into(),
            ));
        }
        let mut column = jacobian.column_mut(b);
        column -= &derivative.t().dot(&point);
    }
    Ok(orthonormalized(jacobian.view())?.1)
}

/// Logarithm of the Jacobian for the density of the observables `C^T q`,
/// `-log det(C^T C) / 2`, on the orthonormal planes that hold them. Column
/// `a` of `gradients` is the gradient of observable `a` in every nodal
/// coordinate.
pub fn log_observable_jacobian(gradients: ArrayView2<'_, f64>) -> Result<f64, SaddleError> {
    Ok(-orthonormalized(gradients)?.1)
}

impl FamilyLoop {
    /// Logarithm of the weight of this loop in its partition function, with
    /// its action counted from `origin`, when it has `unstable` negative
    /// directions.
    fn log_weight(
        &self,
        origin: f64,
        reduced_planck: f64,
        unstable: usize,
    ) -> Result<f64, SaddleError> {
        if !(self.weight > 0.0 && self.weight.is_finite()) {
            return Err(SaddleError::Invalid(
                "a loop of a family needs a positive weight".into(),
            ));
        }
        let logarithm = rgsafemath_core::ln_certified(self.weight) + self.log_jacobian
            - (self.action - origin) / reduced_planck
            + self.fluctuations.log_gaussian(reduced_planck, unstable)?;
        if !logarithm.is_finite() {
            return Err(SaddleError::NonFinite("weight of a loop in its family"));
        }
        Ok(logarithm)
    }
}

/// The sum over the loops of a family, with actions counted from `origin`,
/// when each has `unstable` negative directions.
fn log_family_sum(
    family: &[FamilyLoop],
    origin: f64,
    reduced_planck: f64,
    unstable: usize,
) -> Result<f64, SaddleError> {
    let Some(first) = family.first().map(|member| &member.fluctuations) else {
        return Err(SaddleError::Invalid(
            "a family needs at least one loop".into(),
        ));
    };
    let mut logarithms = Vec::with_capacity(family.len());
    for member in family {
        let own = &member.fluctuations;
        if own.codimension == 0
            || own.codimension != first.codimension
            || own.dimension != first.dimension
            || !same_duration(own, first)
        {
            return Err(SaddleError::Invalid(
                "the loops of a family need the same nodes, planes and duration".into(),
            ));
        }
        logarithms.push(member.log_weight(origin, reduced_planck, unstable)?);
    }
    Ok(log_sum_exp_certified(&logarithms))
}

/// Durations are sums of rounded link durations.
fn same_duration(a: &CyclicDeterminant, b: &CyclicDeterminant) -> bool {
    (a.duration - b.duration).abs() <= 128.0 * f64::EPSILON * a.duration.max(b.duration)
}

/// Logarithm of the thermal weight of loops that are held on planes and
/// positive on them.
///
/// For one loop per value of an observable, with
/// [`log_observable_jacobian`], this is the unnormalized density of the
/// observable, and `-k T` times it is its free energy. A density of fewer
/// observables than planes needs the other planes integrated by the weights
/// of the family.
pub fn log_constrained_weight(
    family: &[FamilyLoop],
    reduced_planck: f64,
) -> Result<f64, SaddleError> {
    log_family_sum(family, 0.0, reduced_planck, 0)
}

/// Logarithm of the decay rate through a family of saddle loops, in the
/// inverse units of their duration.
///
/// `well` is the loop that rests in the well, on the same nodes. A well that
/// the surface holds in place has no planes, a unit weight and no Jacobian;
/// the free motions of a molecule are held and weighted as those of the
/// saddles are. The weights of `family` integrate over the kept coordinates,
/// the starting time included. Each loop must have exactly one negative
/// direction on its planes, and the well none. `equivalent` counts the
/// families that symmetry makes equal to this one.
///
/// Whether the loops are stationary on their planes, whether they are orbits
/// ([`require_orbit`]) and whether the family is complete cannot be seen from
/// these numbers.
pub fn log_family_rate(
    well: &FamilyLoop,
    family: &[FamilyLoop],
    reduced_planck: f64,
    equivalent: f64,
) -> Result<f64, SaddleError> {
    if !(equivalent > 0.0 && equivalent.is_finite() && well.action.is_finite()) {
        return Err(SaddleError::Invalid(
            "a rate needs a finite well action and a positive number of families".into(),
        ));
    }
    let rest = &well.fluctuations;
    if family.iter().any(|member| {
        let own = &member.fluctuations;
        own.dimension + own.codimension != rest.dimension + rest.codimension
            || !same_duration(own, rest)
    }) {
        return Err(SaddleError::Invalid(
            "the family and its well need the same nodes and duration".into(),
        ));
    }
    let total = log_family_sum(family, well.action, reduced_planck, 1)?;
    let resting = well.log_weight(well.action, reduced_planck, 0)?;
    Ok(total - resting + rgsafemath_core::ln_certified(equivalent)
        - rgsafemath_core::ln_certified(rest.duration))
}

/// Decay rate of a well through one stationary loop.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArcRate {
    /// Logarithm of the rate, in the inverse units of the period, without
    /// the leading error of the mesh.
    pub log_rate: f64,
    /// How far [`Self::log_rate`] may be off by the length of the links, by the
    /// harmonic closing link and by noise in the forces.
    ///
    /// The first part falls with the square of the time step where it is small.
    /// The part of the noise is three standard deviations. The gradients along
    /// the arc tell how large the noise is, and the Hessians how far it moves the
    /// path. How a soft vibration changes along itself comes from the search,
    /// which looks beside a path that noise may have moved. The minimum is taken
    /// to be exact, and noise in the Hessians is not covered.
    pub log_rate_error: f64,
    /// The same rate from the action and the determinant of the links alone,
    /// with the mesh error of the quadrature. The fields below belong to it.
    pub mesh_log_rate: f64,
    /// Component of the nodal velocity along the normal of the phase plane.
    pub phase_speed: f64,
    /// `log |det K|` on the phase plane less that of the loop at rest in the
    /// well.
    pub log_determinant_ratio: f64,
    /// Signs of the fluctuations on the phase plane.
    pub inertia: Inertia,
    /// The change of the energy `V - v^2 / 2` over the nodes, over the height
    /// that the loop climbs. It vanishes with the square of the time step.
    pub energy_spread: f64,
}

impl ArcTailAction {
    /// Velocity of the loop at its nodes, one after the other: the mean of
    /// the momenta with which its two links leave the node.
    pub fn nodal_velocity(
        &self,
        quadrature: ArcQuadrature,
        q: &[Array1<f64>],
        arc_duration: f64,
    ) -> Result<Array1<f64>, SaddleError> {
        self.require_arc(arc_duration)?;
        let (n, d) = (self.arc_weights().len() + 1, self.dimension());
        if q.len() != n || q.iter().any(|point| point.len() != d) {
            return Err(SaddleError::Shape(format!(
                "the loop needs {n} nodes of {d} coordinates"
            )));
        }
        let mut velocity = Array1::<f64>::zeros(n * d);
        for (j, point) in q.iter().enumerate() {
            let next = (j + 1) % n;
            let (leaving, arriving) = match self.arc_weights().get(j) {
                Some(share) if quadrature == ArcQuadrature::Positive => {
                    let speed = (&q[next] - point) / (share * arc_duration);
                    (speed.clone(), speed)
                }
                share => {
                    let duration = match share {
                        Some(share) => share * arc_duration,
                        None => self.period() - arc_duration,
                    };
                    let bridge = exact_segment(self.well_curvature().view(), duration)?;
                    (
                        bridge.l.dot(&q[next]) - bridge.a.dot(point),
                        bridge.a.dot(&q[next]) - bridge.l.dot(point),
                    )
                }
            };
            for (node, momentum) in [(j, leaving), (next, arriving)] {
                velocity
                    .slice_mut(s![node * d..(node + 1) * d])
                    .scaled_add(0.5, &momentum);
            }
        }
        Ok(velocity)
    }

    /// Take the leading mesh error out of the velocity of a loop.
    ///
    /// The potential acts at the nodes alone, so the momenta on the two sides
    /// of a node with the velocity `v` and the residual gradient `r` are
    /// `v +- h r / 2 + h^2 (dr/dt) / 6`, and their mean exceeds `v` by
    /// `h^2 (H - K) v / 6`. The closing link leaves nothing out and counts as
    /// `h = 0`.
    fn correct_velocity(
        &self,
        velocity: &mut Array1<f64>,
        hessians: &[Array2<f64>],
        arc_duration: f64,
    ) {
        let d = self.dimension();
        let square = |link: Option<&f64>| link.map_or(0.0, |share| (share * arc_duration).powi(2));
        let shares = self.arc_weights();
        for (j, hessian) in hessians.iter().enumerate() {
            let before = square(j.checked_sub(1).and_then(|i| shares.get(i)));
            let mean = 0.5 * (before + square(shares.get(j)));
            let mut own = velocity.slice_mut(s![j * d..(j + 1) * d]);
            let excess = (hessian - self.well_curvature()).dot(&own) * (mean / 6.0);
            own -= &excess;
        }
    }

    /// The loop that rests in the well, on the links of an arc of
    /// `quadrature`.
    fn resting_loop(
        &self,
        quadrature: ArcQuadrature,
        arc_duration: f64,
    ) -> Result<FamilyLoop, SaddleError> {
        let (n, d) = (self.arc_weights().len() + 1, self.dimension());
        let still = PotentialEvaluation {
            energy: 0.0,
            gradient: Array1::zeros(d),
        };
        let resting = self.evaluate_with(
            quadrature,
            &vec![Array1::zeros(d); n],
            &vec![still; n],
            arc_duration,
            Some(&vec![self.well_curvature().clone(); n]),
        )?;
        let chain = CyclicChain::new(&resting.fluctuation_segments, None, None)?;
        Ok(FamilyLoop {
            action: 0.0,
            weight: 1.0,
            log_jacobian: 0.0,
            fluctuations: chain.determinant().clone(),
        })
    }
}

impl ArcState {
    /// The decay rate of the well through this loop, which must be
    /// stationary: [`ArcState::residuals`] tells how closely it is. A loop
    /// that is no orbit, because its links are too long for the motion, is
    /// refused ([`require_orbit`]), and so is one whose gradients do not match
    /// its energies.
    ///
    /// `hessians` are those of the surface at the nodes, not those that a
    /// search took from a model. Their symmetric parts are used, because a
    /// surface that is a model itself has Hessians symmetric to its rounding
    /// only. A loop with the force-gradient correction also needs `third`,
    /// their derivatives along the residual gradients, as in
    /// [`ArcTailAction::evaluate_force_gradient`]. The phase of the loop is
    /// held on the plane orthogonal to the unit vector `phase` over all nodes,
    /// by default the direction of its velocity.
    ///
    /// [`ArcRate::log_rate`] is the rate of the orbit without the leading error
    /// of the mesh, from the same energies, gradients and Hessians, with an
    /// estimate of what is left. When that estimate is above 1 the rate is
    /// refused, and the error tells the number of links that it needs, or asks
    /// for a longer arc.
    ///
    /// [`ArcRate::mesh_log_rate`] is that of the links alone. Its error falls
    /// with the square of the time step, and with the fourth power under the
    /// force-gradient correction. The closing link is harmonic, and this rate
    /// misses the rest of the curvature there in the first power of the
    /// distance between the ends of the arc and the well. The action misses
    /// only the third power.
    pub fn rate(
        &self,
        action: &ArcTailAction,
        hessians: &[Array2<f64>],
        third: Option<&[Array2<f64>]>,
        phase: Option<ArrayView1<'_, f64>>,
    ) -> Result<ArcRate, SaddleError> {
        let hessians = action.symmetric_hessians(hessians, "arc Hessian")?;
        let quadrature = self.evaluation.quadrature;
        let evaluation = match (&self.force_gradient, third) {
            (None, None) => action.evaluate_with(
                quadrature,
                &self.path,
                &self.native,
                self.arc_duration,
                Some(&hessians),
            )?,
            (Some(correction), Some(_)) => action.evaluate_force_gradient(
                &self.path,
                &self.native,
                self.arc_duration,
                correction,
                Some(&hessians),
                third,
            )?,
            _ => {
                return Err(SaddleError::Invalid(
                    "derivatives of the Hessians belong to a loop with the force-gradient correction, and to no other"
                        .into(),
                ));
            }
        };
        let mut velocity = action.nodal_velocity(quadrature, &self.path, self.arc_duration)?;
        if self.force_gradient.is_some() {
            action.correct_velocity(&mut velocity, &hessians, self.arc_duration);
        }
        let potential: Vec<_> = self.native.iter().map(|at| at.energy).collect();
        let momenta = blocks(&velocity, self.path.len());
        let orbit = match &self.force_gradient {
            None => require_orbit(&potential, &momenta, 0.0),
            Some(_) => require_corrected_orbit(&potential, &momenta),
        };
        let energy_spread = refuse_wrong_forces(orbit, &self.path, &self.native, Some(&hessians))?;
        let normal = match phase {
            Some(phase) => phase.to_owned(),
            None => &velocity / velocity.dot(&velocity).sqrt(),
        };
        let normal = normal.insert_axis(Axis(1));
        let chain = CyclicChain::new(&evaluation.fluctuation_segments, None, Some(normal.view()))?;
        let fluctuations = chain.determinant().clone();
        let phase_speed = normal.column(0).dot(&velocity).abs();
        let well = action.resting_loop(quadrature, self.arc_duration)?;
        let rest = &well.fluctuations;
        let (Some(own), Some(resting)) = (fluctuations.log_abs_det, rest.log_abs_det) else {
            return Err(SaddleError::Solver(
                "the fluctuations of the loop are singular or unresolved".into(),
            ));
        };
        let inertia = fluctuations.inertia;
        let family = [FamilyLoop {
            action: evaluation.action,
            weight: rest.duration,
            log_jacobian: rgsafemath_core::ln_certified(phase_speed),
            fluctuations,
        }];
        let mesh_log_rate = log_family_rate(&well, &family, action.reduced_planck(), 1.0)?;
        let orbit = self.continuous(action, &hessians, third);
        let weight = orbit.weight()?;
        let moved = orbit.error_of_noise(&chain, orbit.noise()?, self.bend.as_ref())?;
        let well = NormalModes::new(action.well_curvature().view(), "curvature of the well")?;
        let partition =
            |w: &f64| -(std::f64::consts::LN_2 + log_sinh_positive(0.5 * action.period() * w));
        let partition: f64 = well.frequencies.iter().map(partition).sum();
        Ok(ArcRate {
            log_rate: weight.logarithm - partition,
            log_rate_error: rgsafemath_core::hypot_certified(weight.error, DEVIATIONS * moved),
            mesh_log_rate,
            phase_speed,
            log_determinant_ratio: own - resting,
            inertia,
            energy_spread,
        })
    }

    /// Where the noise of the forces moves this loop most, with the links `links`
    /// of `hessians`.
    pub(crate) fn way_of_noise(
        &self,
        action: &ArcTailAction,
        links: &[GaussianSegment],
        hessians: &[Array2<f64>],
        third: Option<&[Array2<f64>]>,
    ) -> Result<Vec<Array1<f64>>, SaddleError> {
        let mut velocity =
            action.nodal_velocity(self.evaluation.quadrature, &self.path, self.arc_duration)?;
        if self.force_gradient.is_some() {
            action.correct_velocity(&mut velocity, hessians, self.arc_duration);
        }
        let normal = (&velocity / norm(&velocity)).insert_axis(Axis(1));
        let chain = CyclicChain::new(links, None, Some(normal.view()))?;
        let orbit = self.continuous(action, hessians, third);
        orbit.way_of_noise(&chain, orbit.noise()?, &blocks(&velocity, self.path.len()))
    }

    /// The loop of the arc and of the link that closes it in the well.
    ///
    /// The force-gradient correction holds every node at `-h^2 grad W / 12` from
    /// the path of the surface, also across it, where the neighbours do not tell
    /// how the Hessian changes. `third` has that change, and the nodes go back.
    fn continuous<'a>(
        &self,
        action: &'a ArcTailAction,
        hessians: &[Array2<f64>],
        third: Option<&[Array2<f64>]>,
    ) -> ContinuousLoop<'a> {
        let node =
            |((position, at), hessian): ((&Array1<f64>, &PotentialEvaluation), _)| LoopNode {
                position: position.clone(),
                energy: at.energy,
                gradient: at.gradient.clone(),
                hessian: Array2::clone(hessian),
            };
        let shares = action.arc_weights().iter();
        let mut steps: Vec<_> = shares.map(|share| share * self.arc_duration).collect();
        steps.push(action.period() - self.arc_duration);
        let nodes: Vec<_> = self
            .path
            .iter()
            .zip(&self.native)
            .zip(hessians)
            .map(node)
            .collect();
        let nodes = match (&self.force_gradient, third) {
            (Some(correction), Some(third)) => action
                .correction_steps(self.arc_duration)
                .iter()
                .zip(nodes.iter().zip(&correction.residual_gradients).zip(third))
                .map(|(step, ((node, pull), turn))| {
                    let scale = step * step / 12.0;
                    let turn = symmetrized(turn.view()) * scale;
                    node.displaced(&(pull * scale), &turn)
                })
                .collect(),
            _ => nodes,
        };
        ContinuousLoop {
            nodes,
            steps,
            resting: Some(action.well_curvature().view()),
            mirrored: false,
            motion: &RigidMotion::Held,
            shape: Shape::Bent,
            reduced_planck: action.reduced_planck(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointSurface;
    use crate::arc_search::{ArcSearchOptions, optimize_arc, reflect_outgoing};
    use crate::gaussian_segment::GaussianSegment;
    use crate::path_search::{PathConstraints, PathSurface, flat};
    use ndarray::array;
    use rgsafemath_core::erfc_certified;
    use std::f64::consts::PI;
    use std::slice::from_ref;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
    }

    const DURATION: f64 = 1.7;
    const HBAR: f64 = 0.3;
    const WELL_ACTION: f64 = 0.4;
    const SADDLE_ACTION: f64 = 2.3;

    /// A loop of one link whose quadratic is `k`, with `det L = 1000`.
    fn one_link(k: &Array2<f64>) -> [GaussianSegment; 1] {
        let l = Array2::<f64>::eye(3) * 10.0;
        [GaussianSegment {
            a: &l + &(k * 0.5),
            l,
            log_det_l: 3.0 * 10.0_f64.ln(),
            duration: DURATION,
            minimum_caustic_distance: f64::INFINITY,
            right_a: None,
        }]
    }

    fn fluctuations(k: &Array2<f64>, normals: Option<ArrayView2<'_, f64>>) -> CyclicDeterminant {
        let links = one_link(k);
        let chain = CyclicChain::new(&links, None, normals).unwrap();
        chain.determinant().clone()
    }

    fn well() -> FamilyLoop {
        FamilyLoop {
            action: WELL_ACTION,
            weight: 1.0,
            log_jacobian: 0.0,
            fluctuations: fluctuations(&Array2::from_diag(&array![3.0, 4.0, 5.0]), None),
        }
    }

    fn rate(family: &[FamilyLoop], equivalent: f64) -> Result<f64, SaddleError> {
        log_family_rate(&well(), family, HBAR, equivalent)
    }

    /// Saddles on a circle in the plane of the first two coordinates, stiff
    /// across it with curvature `2 STIFF r^2` and unstable along the third
    /// coordinate with `-FALL`.
    const STIFF: f64 = 0.8;
    const FALL: f64 = 0.9;

    /// The saddle at angle `theta`, held on the plane across the circle or on
    /// one that fixes the first coordinate.
    fn on_circle(radius: f64, theta: f64, weight: f64, cartesian: bool) -> FamilyLoop {
        let (s, c) = theta.sin_cos();
        let q = array![radius * c, radius * s, 0.0];
        let column = q.clone().insert_axis(Axis(1));
        let mut k = column.dot(&column.t()) * (2.0 * STIFF);
        k[(2, 2)] -= FALL;
        let (normal, turn, target) = if cartesian {
            (array![1.0, 0.0, 0.0], Array1::zeros(3), -radius * s)
        } else {
            (array![-s, c, 0.0], array![-c, -s, 0.0], 0.0)
        };
        let normal = normal.insert_axis(Axis(1));
        FamilyLoop {
            action: SADDLE_ACTION,
            weight,
            log_jacobian: log_plane_jacobian(
                normal.view(),
                &[turn.insert_axis(Axis(1))],
                array![[target]].view(),
                q.view(),
            )
            .unwrap(),
            fluctuations: fluctuations(&k, Some(normal.view())),
        }
    }

    /// Length of the circle over the duration, times the Gaussian across it.
    fn circle_rate(radius: f64) -> f64 {
        (2.0 * PI * radius / DURATION).ln() - 0.5 * (2.0 * PI * HBAR).ln()
            + 0.5 * (60.0 / (2.0 * STIFF * radius * radius * FALL)).ln()
            + (WELL_ACTION - SADDLE_ACTION) / HBAR
    }

    #[test]
    fn a_circle_of_saddles_has_the_same_rate_on_every_choice_of_planes() {
        for radius in [0.2, 1.3, 3.0] {
            for count in [1, 3, 8] {
                let cell = PI / f64::from(count);
                let across: Vec<_> = (0..count)
                    .map(|i| {
                        let theta = 2.0 * cell * (f64::from(i) + 0.31);
                        on_circle(radius, theta, 2.0 * cell, false)
                    })
                    .collect();
                let fixed: Vec<_> = (0..count)
                    .flat_map(|i| {
                        let theta = cell * (f64::from(i) + 0.5);
                        [theta, -theta].map(|theta| on_circle(radius, theta, cell, true))
                    })
                    .collect();
                for family in [across, fixed] {
                    let found = rate(&family, 1.0).unwrap();
                    assert!((found - circle_rate(radius)).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn equivalent_cells_count_and_small_rates_stay_finite() {
        let cell = [on_circle(1.3, 0.2, 2.0 * PI / 8.0, false)];
        let one = rate(&cell, 1.0).unwrap();
        assert!((one - circle_rate(1.3) + 8.0_f64.ln()).abs() < 1e-12);
        assert!((rate(&cell, 8.0).unwrap() - circle_rate(1.3)).abs() < 1e-12);
        let mut far = on_circle(1.3, 0.2, 1.0, false);
        far.action = WELL_ACTION + 1e4;
        let mut farther = far.clone();
        farther.action = WELL_ACTION + 2e4;
        let alone = rate(&[far.clone()], 1.0).unwrap();
        assert!(alone.is_finite() && alone < -30_000.0);
        assert_eq!(rate(&[far, farther], 1.0).unwrap(), alone);
    }

    /// With the action `a r^2 + b r^4` in two coordinates the kept integral is
    /// `2 pi R`, `R = sqrt(pi hbar / b) / 4 exp(a^2 / 4 b hbar)
    /// erfc(a / 2 sqrt(b hbar))`, on both sides of the crossover at `a = 0`.
    #[test]
    fn two_soft_coordinates_are_integrated_through_a_crossover() {
        let quartic = 0.8;
        let across = fluctuations(
            &Array2::from_diag(&array![1.0, 1.0, -FALL]),
            Some(Array2::eye(3).slice(s![.., ..2])),
        );
        let count = 2048;
        for a in [-2.0, 0.0, 2.0] {
            for logarithmic in [false, true] {
                let (low, high) = if logarithmic {
                    (-16.0, 4.0_f64.ln())
                } else {
                    (0.0, 4.0)
                };
                let step = (high - low) / f64::from(count);
                // The radius zero has no weight and no logarithm.
                let family: Vec<_> = (i32::from(!logarithmic)..=count)
                    .map(|i| {
                        let x = low + f64::from(i) * step;
                        let (r, power) = if logarithmic {
                            (x.exp(), 2.0)
                        } else {
                            (x, 1.0)
                        };
                        let simpson = match i {
                            0 => 1.0,
                            i if i == count => 1.0,
                            i if i % 2 == 1 => 4.0,
                            _ => 2.0,
                        };
                        FamilyLoop {
                            action: SADDLE_ACTION + a * r * r + quartic * r.powi(4),
                            weight: 2.0 * PI * step / 3.0 * simpson,
                            log_jacobian: power * r.ln(),
                            fluctuations: across.clone(),
                        }
                    })
                    .collect();
                let radial = (PI * HBAR / quartic).sqrt() / 4.0
                    * (a * a / (4.0 * quartic * HBAR)).exp()
                    * erfc_certified(a / (2.0 * (quartic * HBAR).sqrt()));
                let expected = (2.0 * PI * radial / DURATION).ln() - (2.0 * PI * HBAR).ln()
                    + 0.5 * (60.0 / FALL).ln()
                    + (WELL_ACTION - SADDLE_ACTION) / HBAR;
                let found = rate(&family, 1.0).unwrap();
                assert!((found - expected).abs() < 2e-9, "{a} {logarithmic}");
            }
        }
    }

    #[test]
    fn planes_that_follow_polar_coordinates_have_the_radius_as_jacobian() {
        for theta in [-0.7, 0.0, 1.3_f64] {
            for r in [1e-3, 1.0, 100.0] {
                let (s, c) = theta.sin_cos();
                let normals = array![[-s, c], [c, s], [0.0, 0.0]];
                let turn = array![[-c, -s], [-s, c], [0.0, 0.0]];
                let point = array![r * c, r * s, 0.0];
                for unit in [1.0, 1e200] {
                    let found = log_plane_jacobian(
                        normals.view(),
                        &[Array2::zeros((3, 2)), &turn * unit],
                        array![[0.0, 0.0], [1.0 / unit, 0.0]].view(),
                        point.view(),
                    );
                    assert!((found.unwrap() - r.ln()).abs() < 1e-12);
                }
            }
        }
        let normals = Array2::<f64>::eye(3).slice(s![.., ..2]).to_owned();
        let still = [Array2::<f64>::zeros((3, 2)), Array2::zeros((3, 2))];
        let origin = Array1::<f64>::zeros(3);
        let one = Array2::<f64>::eye(2);
        let refused = |n: &Array2<f64>, turn: &[Array2<f64>], c: &Array2<f64>| {
            log_plane_jacobian(n.view(), turn, c.view(), origin.view()).is_err()
        };
        assert!(!refused(&normals, &still, &one));
        assert!(refused(&normals, &still, &Array2::zeros((2, 2))));
        assert!(refused(&normals, &still, &array![[1.0, 2.0], [1.0, 2.0]]));
        assert!(refused(
            &normals,
            &[normals.clone(), still[0].clone()],
            &one
        ));
        assert!(refused(&(&normals * 2.0), &still, &one));
        assert!(refused(&normals, &still[..1], &one));
    }

    /// Exact links of a coupled oscillator, and its thermal covariance
    /// `hbar / (2 w tanh(w T / 2))` per mode.
    fn oscillator(beads: usize) -> (Vec<GaussianSegment>, f64, Array2<f64>) {
        let curvature = array![[1.69, 0.21], [0.21, 0.64]];
        let duration = 2.3 * 0.8;
        let link = exact_segment(curvature.view(), duration / beads as f64).unwrap();
        let (values, vectors) = crate::exact_eigh(curvature.view()).unwrap();
        let frequencies = Array1::from(values).mapv(f64::sqrt);
        let log_trace = frequencies
            .iter()
            .map(|w| -(2.0 * (0.5 * duration * w).sinh()).ln())
            .sum();
        let widths = frequencies.mapv(|w| 0.8 / (2.0 * w * (0.5 * duration * w).tanh()));
        let covariance = (&vectors * &widths.insert_axis(Axis(0))).dot(&vectors.t());
        (vec![link; beads], log_trace, covariance)
    }

    /// The loop of least action with `gradients^T q = targets`.
    fn held(
        links: &[GaussianSegment],
        gradients: &Array2<f64>,
        targets: &Array1<f64>,
    ) -> FamilyLoop {
        let free = CyclicChain::new(links, None, None).unwrap();
        let response = free.inverse_projection(gradients.view()).unwrap();
        let (values, vectors) = crate::exact_eigh(response.view()).unwrap();
        let along = vectors.t().dot(targets);
        let action = 0.5
            * along
                .iter()
                .zip(&values)
                .map(|(t, v)| t * t / v)
                .sum::<f64>();
        // The gradients of these tests are orthogonal.
        let normals = gradients / &gradients.map_axis(Axis(0), |g| g.dot(&g).sqrt());
        let chain = CyclicChain::new(links, None, Some(normals.view())).unwrap();
        FamilyLoop {
            action,
            weight: 1.0,
            log_jacobian: log_observable_jacobian(gradients.view()).unwrap(),
            fluctuations: chain.determinant().clone(),
        }
    }

    #[test]
    fn the_density_at_one_bead_is_the_thermal_density_of_the_oscillator() {
        let direction = array![1.2, -0.4];
        let target = 0.37;
        for beads in [4, 7, 12] {
            let (links, log_trace, covariance) = oscillator(beads);
            for scale in [1.0, -3.2, 4.7] {
                let mut gradient = Array2::<f64>::zeros((2 * beads, 1));
                for c in 0..2 {
                    gradient[(2 + c, 0)] = scale * direction[c];
                }
                let family = [held(&links, &gradient, &array![scale * target])];
                let found = log_constrained_weight(&family, 0.8).unwrap();
                let variance = direction.dot(&covariance.dot(&direction));
                let expected = log_trace
                    - 0.5 * (2.0 * PI * variance).ln()
                    - f64::abs(scale).ln()
                    - target * target / (2.0 * variance);
                assert!((found - expected).abs() < 1e-12, "{beads} {scale}");
            }
        }
    }

    /// The trapezoid over the second coordinate of a bead turns the density of
    /// both into the density of the first.
    #[test]
    fn integrating_one_plane_leaves_the_density_of_the_other() {
        let (links, _, covariance) = oscillator(7);
        let mut both = Array2::<f64>::zeros((14, 2));
        both[(0, 0)] = 1.0;
        both[(1, 1)] = 1.0;
        let first = both.slice(s![.., ..1]).to_owned();
        let kept = 0.23;
        let mean = covariance[(1, 0)] / covariance[(0, 0)] * kept;
        let width = (covariance[(1, 1)] - covariance[(1, 0)].powi(2) / covariance[(0, 0)]).sqrt();
        let family: Vec<_> = (-20..=20)
            .map(|i| {
                let other = mean + 0.5 * width * f64::from(i);
                let mut member = held(&links, &both, &array![kept, other]);
                member.weight = 0.5 * width;
                member
            })
            .collect();
        let alone = [held(&links, &first, &array![kept])];
        let found = log_constrained_weight(&family, 0.8).unwrap();
        let expected = log_constrained_weight(&alone, 0.8).unwrap();
        assert!((found - expected).abs() < 1e-12);
    }

    /// The centroid of a ring of primitive links has the classical variance
    /// `1 / (beta w^2)` for any number of beads, and the ring the trace
    /// `1 / (2 sinh(N asinh(h w / 2)))`.
    #[test]
    fn the_centroid_of_a_primitive_ring_has_the_classical_density() {
        let (beta, w, value) = (1.9, 1.3, 0.4);
        for hbar in [0.6, 1.7] {
            for beads in [4, 9, 18] {
                let count = f64::from(beads);
                let h = beta * hbar / count;
                let link = GaussianSegment {
                    a: array![[1.0 / h + 0.5 * h * w * w]],
                    l: array![[1.0 / h]],
                    log_det_l: -h.ln(),
                    duration: h,
                    minimum_caustic_distance: f64::INFINITY,
                    right_a: None,
                };
                let links = vec![link; beads as usize];
                let centroid = Array2::from_elem((beads as usize, 1), 1.0 / count);
                let family = [held(&links, &centroid, &array![value])];
                assert!(close(
                    family[0].action,
                    0.5 * beta * hbar * w * w * value * value,
                    1e-13
                ));
                assert!((family[0].log_jacobian - 0.5 * count.ln()).abs() < 1e-14);
                let found = log_constrained_weight(&family, hbar).unwrap();
                let expected = -(2.0 * (count * (0.5 * h * w).asinh()).sinh()).ln()
                    + 0.5 * (beta * w * w / (2.0 * PI)).ln()
                    - 0.5 * beta * w * w * value * value;
                assert!((found - expected).abs() < 1e-12, "{hbar} {beads}");
            }
        }
    }

    /// `q^2 (1 - q) / 2` beside a well: `q = sech^2(t / 2)` is its bounce,
    /// with the action `8 / 15` and the rate `4 exp(-8 / 15 hbar) / sqrt(pi
    /// hbar)`.
    struct Cubic;

    impl PointSurface for Cubic {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let q = q[0];
            Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
        }

        fn hessian_vector(
            &self,
            q: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(&v * (1.0 - 3.0 * q[0])))
        }
    }

    impl PathSurface for Cubic {
        fn search_hessians(
            &self,
            points: ArrayView2<'_, f64>,
        ) -> Result<Vec<Array2<f64>>, SaddleError> {
            let hessian = |q: ArrayView1<f64>| array![[1.0 - 3.0 * q[0]]];
            Ok(points.rows().into_iter().map(hessian).collect())
        }
    }

    /// `along` on the axis `(0.6, 0.8)` and `across` on the other one.
    fn turned(along: f64, across: f64) -> Array2<f64> {
        let coupling = 0.48 * (along - across);
        array![
            [0.36 * along + 0.64 * across, coupling],
            [coupling, 0.64 * along + 0.36 * across]
        ]
    }

    /// [`Cubic`] along `(0.6, 0.8)` and an oscillator across it.
    struct Turned;

    impl Turned {
        fn hessian(q: ArrayView1<'_, f64>) -> Array2<f64> {
            turned(1.0 - 3.0 * (0.6 * q[0] + 0.8 * q[1]), 2.5)
        }
    }

    impl PointSurface for Turned {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (along, across) = (0.6 * q[0] + 0.8 * q[1], 0.6 * q[1] - 0.8 * q[0]);
            let (energy, slope) = Cubic.eval(array![along].view())?;
            let pull = 2.5 * across;
            let gradient = array![0.6 * slope[0] - 0.8 * pull, 0.8 * slope[0] + 0.6 * pull];
            Ok((energy + 0.5 * pull * across, gradient))
        }

        fn hessian_vector(
            &self,
            q: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(Self::hessian(q).dot(&v)))
        }
    }

    impl PathSurface for Turned {
        fn search_hessians(
            &self,
            points: ArrayView2<'_, f64>,
        ) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(points.rows().into_iter().map(Self::hessian).collect())
        }
    }

    const COUPLING: f64 = 0.05;

    /// The stationary loop with `nodes` equally spaced nodes on an arc of
    /// duration `arc`.
    fn bounce(nodes: usize, arc: f64, options: &ArcSearchOptions) -> (ArcTailAction, ArcState) {
        bounce_along(&array![1.0], array![[1.0]], &Cubic, (nodes, arc), options)
    }

    /// The same on a `surface` that is [`Cubic`] along the unit vector `along`.
    fn bounce_along(
        along: &Array1<f64>,
        well: Array2<f64>,
        surface: &impl PathSurface,
        (nodes, arc): (usize, f64),
        options: &ArcSearchOptions,
    ) -> (ArcTailAction, ArcState) {
        let shares = vec![1.0 / (nodes - 1) as f64; nodes - 1];
        let action = ArcTailAction::new(well.view(), 150.0, COUPLING, shares).unwrap();
        let half = |j: usize| 0.5 * arc * (j as f64 / (nodes - 1) as f64 - 0.5);
        let height = |j: usize| half(j).cosh().powi(-2);
        let mut path: Vec<_> = (0..nodes).map(|j| along * height(j)).collect();
        reflect_outgoing(&mut path).unwrap();
        let slope: Vec<_> = (0..nodes)
            .map(|j| along * (-height(j) * half(j).tanh()))
            .collect();
        let slope = flat(&slope);
        let normal = &slope / slope.dot(&slope).sqrt();
        let phase = PathConstraints::new(normal.insert_axis(Axis(1)), array![0.0]).unwrap();
        let options = options.with_force_tolerance(1e-10);
        let found = optimize_arc(&action, &path, arc, &phase, surface, &options, |_| ()).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        (action, found.state)
    }

    /// Logarithm of the exact rate of [`Cubic`].
    fn cubic_rate() -> f64 {
        (4.0 / (PI * COUPLING).sqrt()).ln() - 8.0 / (15.0 * COUPLING)
    }

    /// The rate of a bounce on the plane across `phase`.
    fn bounce_rate(
        action: &ArcTailAction,
        state: &ArcState,
        phase: Option<ArrayView1<'_, f64>>,
    ) -> ArcRate {
        let hessians: Vec<_> = state
            .path
            .iter()
            .map(|q| array![[1.0 - 3.0 * q[0]]])
            .collect();
        // The derivative -3 r of the Hessian along r = -3 q^2 / 2.
        let third: Vec<_> = state
            .path
            .iter()
            .map(|q| array![[4.5 * q[0] * q[0]]])
            .collect();
        let third = state.force_gradient.is_some().then_some(third.as_slice());
        let found = state.rate(action, &hessians, third, phase).unwrap();
        let signs = found.inertia;
        assert_eq!((signs.negative, signs.zero), (1, 0));
        found
    }

    fn mesh_error(rate: &ArcRate) -> f64 {
        rate.mesh_log_rate - cubic_rate()
    }

    /// Beyond an arc of duration `T` the bounce is `q = 4 exp(-|t|)`, and the
    /// closing link leaves the curvature `-3 q` there out. The width of the
    /// harmonic loop is `hbar / 2`, so its `log det` is too large by
    /// `(3 / 2)` times the time integral of `q` over both ends.
    fn missing_curvature(arc: f64) -> f64 {
        -6.0 * (-0.5 * arc).exp()
    }

    #[test]
    fn the_rate_of_a_cubic_bounce_has_the_order_of_its_quadrature() {
        let plain = ArcSearchOptions::fixed_duration();
        let corrected = plain.with_force_gradient(true);
        for (options, nodes, order) in [
            (plain, 129, 2),
            (plain.with_quadrature(ArcQuadrature::Positive), 129, 2),
            (corrected, 65, 4),
        ] {
            let error = |nodes: usize| {
                let (action, state) = bounce(nodes, 24.0, &options);
                mesh_error(&bounce_rate(&action, &state, None)) - missing_curvature(24.0)
            };
            let ratio = error(nodes) / error(2 * nodes - 1);
            assert!((ratio.log2() - f64::from(order)).abs() < 0.1, "{ratio}");
        }
        let (action, state) = bounce(257, 24.0, &corrected);
        assert!(mesh_error(&bounce_rate(&action, &state, None)).abs() < 1e-4);
    }

    #[test]
    fn the_rate_without_the_error_of_the_mesh_is_that_of_the_bounce() {
        let plain = ArcSearchOptions::fixed_duration();
        for options in [
            plain,
            plain.with_quadrature(ArcQuadrature::Positive),
            plain.with_force_gradient(true),
        ] {
            for (nodes, bound) in [(65, 2e-3), (129, 1e-4)] {
                let (action, state) = bounce(nodes, 24.0, &options);
                let rate = bounce_rate(&action, &state, None);
                let error = (rate.log_rate - cubic_rate()).abs();
                assert!(error < bound && error < rate.log_rate_error, "{rate:?}");
            }
        }
    }

    #[test]
    fn a_short_arc_misses_the_curvature_beyond_its_ends() {
        let options = ArcSearchOptions::fixed_duration().with_force_gradient(true);
        let (action, state) = bounce(257, 16.0, &options);
        let rate = bounce_rate(&action, &state, None);
        let found = mesh_error(&rate);
        assert!(close(found, missing_curvature(16.0), 0.02), "{found}");
        let found = rate.log_rate - cubic_rate();
        assert!(found.abs() < 1e-5 && rate.log_rate_error < 0.01, "{rate:?}");
    }

    #[test]
    fn the_plane_that_holds_the_phase_does_not_matter() {
        let options = ArcSearchOptions::fixed_duration().with_force_gradient(true);
        let (action, state) = bounce(257, 24.0, &options);
        let velocity = action
            .nodal_velocity(ArcQuadrature::Residual, &state.path, 24.0)
            .unwrap();
        let width = velocity.dot(&velocity).sqrt();
        let across = bounce_rate(&action, &state, None).mesh_log_rate;
        for lean in [0.3, -1.0, 2.0] {
            let tilted =
                Array1::from_shape_fn(257, |j| velocity[j] / width + lean * state.path[j][0]);
            let normal = &tilted / tilted.dot(&tilted).sqrt();
            let found = bounce_rate(&action, &state, Some(normal.view())).mesh_log_rate;
            assert!((found - across).abs() < 1e-8, "{lean}: {found} {across}");
        }
    }

    /// A model adds its Hessian up from terms that are larger than the sum. An
    /// oscillator across the path has no part in the rate.
    #[test]
    fn a_rate_takes_the_symmetric_parts_of_the_hessians() {
        let plain = ArcSearchOptions::fixed_duration();
        for options in [
            plain,
            plain.with_quadrature(ArcQuadrature::Positive),
            plain.with_force_gradient(true),
        ] {
            let (action, state) = bounce(65, 24.0, &options);
            let alone = bounce_rate(&action, &state, None).log_rate;
            let (along, well) = (array![0.6, 0.8], turned(1.0, 2.5));
            let (action, state) = bounce_along(&along, well, &Turned, (65, 24.0), &options);
            let rate = |skew: f64| {
                let skew = array![[0.0, skew], [-skew, 0.0]];
                let hessian = |q: &Array1<f64>| Turned::hessian(q.view()) + &skew;
                let third = |q: &Array1<f64>| turned(4.5 * along.dot(q).powi(2), 0.0) - &skew;
                let hessians: Vec<_> = state.path.iter().map(hessian).collect();
                let third: Vec<_> = state.path.iter().map(third).collect();
                let third = options.force_gradient.then_some(third.as_slice());
                state.rate(&action, &hessians, third, None)
            };
            let even = rate(0.0).unwrap().log_rate;
            assert!((even - alone).abs() < 1e-8);
            for skew in [1e-12, 1e-8] {
                let own = rate(skew).unwrap().log_rate;
                assert!((own - even).abs() < 1e-12, "{skew:e}: {own} {even}");
            }
            assert!(matches!(rate(1e-3), Err(SaddleError::Invalid(_))));
        }
    }

    #[test]
    fn a_rate_needs_the_derivatives_of_its_own_quadrature() {
        let plain = ArcSearchOptions::fixed_duration();
        let rate = |options: &ArcSearchOptions, third: bool, nodes: usize| {
            let (action, state) = bounce(33, 24.0, options);
            let ones = vec![array![[1.0]]; 33];
            let phase = Array1::from_elem(nodes, 1.0 / (nodes as f64).sqrt());
            let third = third.then_some(ones.as_slice());
            state.rate(&action, &ones, third, Some(phase.view()))
        };
        assert!(matches!(
            rate(&plain, true, 33),
            Err(SaddleError::Invalid(_))
        ));
        let corrected = plain.with_force_gradient(true);
        assert!(matches!(
            rate(&corrected, false, 33),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            rate(&plain, false, 32),
            Err(SaddleError::Shape(_))
        ));
        // With the curvature of the well everywhere no direction is unstable.
        assert!(rate(&plain, false, 33).is_err());
    }

    #[test]
    fn families_without_a_rate_are_refused() {
        let good = on_circle(1.3, 0.2, 1.0, false);
        assert!(rate(from_ref(&good), 1.0).is_ok());
        assert!(rate(&[], 1.0).is_err());
        for equivalent in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(rate(from_ref(&good), equivalent).is_err());
        }
        let changed = |change: &dyn Fn(&mut FamilyLoop)| {
            let mut bad = good.clone();
            change(&mut bad);
            rate(&[good.clone(), bad], 1.0).is_err()
        };
        assert!(changed(&|v| v.fluctuations.inertia.negative = 0));
        assert!(changed(&|v| v.fluctuations.inertia.negative = 2));
        assert!(changed(&|v| v.fluctuations.inertia.zero = 1));
        assert!(changed(&|v| v.fluctuations.log_abs_det = None));
        assert!(changed(&|v| v.fluctuations.codimension = 2));
        assert!(changed(&|v| v.fluctuations.duration *= 2.0));
        assert!(changed(&|v| v.log_jacobian = f64::NEG_INFINITY));
        assert!(changed(&|v| v.weight = -1.0));
        assert!(changed(&|v| v.action = f64::NAN));
        // A loop with a negative direction has no thermal density, and one
        // without has no rate.
        assert!(log_constrained_weight(from_ref(&good), HBAR).is_err());
        assert!(log_family_rate(&good, from_ref(&good), HBAR, 1.0).is_err());
    }
}
