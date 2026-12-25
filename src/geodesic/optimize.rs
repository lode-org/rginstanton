//! Newton search for a zero-energy geodesic.
//!
//! Each step solves the block Jacobian, then retracts the nodes onto the mesh
//! and the entrance onto its sphere. A parallel-transport correction removes
//! `K r` from the Cartesian derivative, where `K = dt t^T - t dt^T`, so the
//! equation that is solved decreases the physical residual and the mesh
//! residual separately. The line search is not an Armijo search: the trial is
//! retracted before it is measured, and a step that reverses the entrance or
//! the turning orientation is refused. `rgmin::linesearch` compares
//! `phi(x + alpha d)` and cannot apply that retraction.

use ndarray::{Array1, Array2, ArrayView2};

use super::evaluate::{
    ZeroEnergyEvaluation, evaluate_zero_energy_geodesic, mesh_frame,
    solve_zero_energy_geodesic_step,
};
use super::mesh::{geodesic_mesh_constraints, retract_geodesic_mesh};
use super::numeric::{dot, mv, norm, outer, projector, stable_norm};
use super::sphere::project_sphere_energy;
use crate::error::SaddleError;
use crate::harmonic_reference::PotentialEvaluation;
use crate::path_search::{PathSurface, evaluate_points};

/// Scales and limits of one zero-energy search.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ZeroEnergyOptions {
    pub force_tolerance: f64,
    pub momentum_tolerance: f64,
    pub radius_tolerance: f64,
    pub mesh_tolerance: f64,
    pub energy_tolerance: f64,
    /// Longest displacement of a node that a trial may make.
    pub maximum_step: f64,
    /// Weight of the mesh defect in the residual.
    pub mesh_stiffness: f64,
    pub maximum_iterations: usize,
    /// Halvings of one step.
    pub maximum_backtracks: usize,
    /// One positive weight per link, or empty for equal links.
    pub mesh_weights: Vec<f64>,
    /// Project the outer node onto `V = 0` when that lowers the merit and the
    /// transverse residual has already fallen.
    pub restore_turning_energy: bool,
}

impl Default for ZeroEnergyOptions {
    fn default() -> Self {
        Self {
            force_tolerance: 1e-6,
            momentum_tolerance: 1e-8,
            radius_tolerance: 1e-10,
            mesh_tolerance: 1e-9,
            energy_tolerance: 1e-9,
            maximum_step: 0.1,
            mesh_stiffness: 1.0,
            maximum_iterations: 64,
            maximum_backtracks: 12,
            mesh_weights: Vec::new(),
            restore_turning_energy: false,
        }
    }
}

with_setters!(ZeroEnergyOptions {
    with_force_tolerance => force_tolerance: val f64,
    with_momentum_tolerance => momentum_tolerance: val f64,
    with_radius_tolerance => radius_tolerance: val f64,
    with_mesh_tolerance => mesh_tolerance: val f64,
    with_energy_tolerance => energy_tolerance: val f64,
    with_maximum_step => maximum_step: val f64,
    with_mesh_stiffness => mesh_stiffness: val f64,
    with_maximum_iterations => maximum_iterations: val usize,
    with_maximum_backtracks => maximum_backtracks: val usize,
    with_mesh_weights => mesh_weights: val Vec<f64>,
    with_restore_turning_energy => restore_turning_energy: val bool,
});

/// One measured zero-energy path.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ZeroEnergyState {
    pub path: Vec<Array1<f64>>,
    pub native: Vec<PotentialEvaluation>,
    pub evaluation: ZeroEnergyEvaluation,
    pub evaluations: usize,
    pub batches: usize,
    pub search_hessians: usize,
    pub accepted_steps: usize,
    pub model_proposals: usize,
    pub rejected_proposals: usize,
    pub converged: bool,
    /// Empty when the search converged or has not stopped. A refusal of the
    /// input is an error instead of a message here.
    pub failure: String,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    evaluations: usize,
    batches: usize,
    hessians: usize,
    proposals: usize,
    rejected: usize,
}

/// Move `initial` onto a zero-energy geodesic.
///
/// `positive_well_root` and `radius` are the harmonic entrance.
/// `propose` returns a replacement path, or `None` to request the Newton step
/// of the surface. The closure may be `|_| Ok(None)`. `observe` sees the first
/// path and every path that is kept.
pub fn optimize_zero_energy_geodesic<S: PathSurface + ?Sized>(
    positive_well_root: ArrayView2<'_, f64>,
    radius: f64,
    initial: &[Array1<f64>],
    surface: &S,
    options: &ZeroEnergyOptions,
    mut propose: impl FnMut(&ZeroEnergyState) -> Result<Option<Vec<Array1<f64>>>, SaddleError>,
    mut observe: impl FnMut(&ZeroEnergyState),
) -> Result<ZeroEnergyState, SaddleError> {
    require_options(options)?;
    let initial_norm = if initial.is_empty() {
        0.0
    } else {
        norm(initial[0].view())
    };
    if initial.len() < 3
        || initial[0].is_empty()
        || initial[0].iter().any(|value| !value.is_finite())
        || !(radius > 0.0 && radius.is_finite())
        || !(initial_norm.is_finite() && initial_norm > 0.0)
    {
        return Err(SaddleError::Invalid(
            "A finite nonzero initial matching cut is required".into(),
        ));
    }
    let mut path = initial.to_vec();
    let initial_radius = norm(path[0].view());
    if (initial_radius - radius).abs() > options.maximum_step * (1.0 + 1e-12) {
        return Err(SaddleError::Invalid(
            "Initial matching-radius restoration exceeds the native displacement bound".into(),
        ));
    }
    path[0] = &path[0] * (radius / initial_radius);
    let mut counts = Counts::default();
    let mut state = measure(
        surface,
        positive_well_root,
        radius,
        options,
        &path,
        &mut counts,
        0,
    )?;
    observe(&state);
    for _ in 0..options.maximum_iterations {
        if state.converged {
            break;
        }
        let initial_frame = frame_norm(&state, options, true)?;
        let initial_mesh = geodesic_mesh_constraints(&state.path, &options.mesh_weights)?;
        let mut trial_limit = options.maximum_step;
        let mut accepted = false;
        for _ in 0..2 {
            if accepted {
                break;
            }
            stamp(&mut state, &counts);
            let Some(proposed) = propose(&state)? else {
                break;
            };
            if proposed.is_empty() {
                break;
            }
            if proposed.len() != state.path.len() {
                return Err(SaddleError::Invalid(
                    "Geodesic model proposal image count differs".into(),
                ));
            }
            let proposal = proposal_step(&state.path, &proposed)?;
            let Some(NodeStep {
                displacement,
                longest,
            }) = proposal
            else {
                counts.proposals += 1;
                counts.rejected += 1;
                continue;
            };
            if longest == 0.0 {
                break;
            }
            counts.proposals += 1;
            let mesh_change = match proposal_mesh(&proposed, radius, &initial_mesh, options) {
                Ok(change) => change,
                Err(SaddleError::Invalid(_)) => {
                    counts.rejected += 1;
                    trial_limit = 0.5 * trial_limit.min(longest);
                    continue;
                }
                Err(error) => return Err(error),
            };
            match attempt(
                &state,
                surface,
                positive_well_root,
                radius,
                options,
                &mut counts,
                &displacement,
                &mesh_change,
                &initial_mesh,
                initial_frame,
                trial_limit,
                options.maximum_backtracks,
                true,
            )? {
                Some(next) => {
                    state = next;
                    observe(&state);
                    accepted = true;
                }
                None => {
                    counts.rejected += 1;
                    trial_limit = 0.5 * trial_limit.min(longest);
                }
            }
        }
        if !accepted {
            trial_limit = options.maximum_step;
            match newton_direction(
                &state,
                surface,
                positive_well_root,
                radius,
                options,
                &mut counts,
            ) {
                Ok(step) => {
                    let mesh_change = &initial_mesh * -1.0;
                    if let Some(next) = attempt(
                        &state,
                        surface,
                        positive_well_root,
                        radius,
                        options,
                        &mut counts,
                        &step,
                        &mesh_change,
                        &initial_mesh,
                        initial_frame,
                        trial_limit,
                        options.maximum_backtracks,
                        false,
                    )? {
                        state = next;
                        observe(&state);
                        accepted = true;
                    }
                }
                Err(SaddleError::Solver(message)) => {
                    state.failure = message;
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        if !accepted {
            state.failure =
                "Native geodesic residual does not decrease along the search step".into();
            break;
        }
    }
    if !state.converged && state.failure.is_empty() {
        state.failure = "Maximum native geodesic iterations reached".into();
    }
    stamp(&mut state, &counts);
    Ok(state)
}

fn require_options(options: &ZeroEnergyOptions) -> Result<(), SaddleError> {
    let scales = [
        options.force_tolerance,
        options.momentum_tolerance,
        options.radius_tolerance,
        options.mesh_tolerance,
        options.energy_tolerance,
        options.maximum_step,
        options.mesh_stiffness,
    ];
    if scales
        .iter()
        .any(|value| !(value.is_finite() && *value > 0.0))
    {
        return Err(SaddleError::Invalid(
            "Positive finite geodesic search scales required".into(),
        ));
    }
    if options.maximum_backtracks == 0 {
        return Err(SaddleError::Invalid(
            "Geodesic line search needs at least one trial".into(),
        ));
    }
    Ok(())
}

fn stamp(state: &mut ZeroEnergyState, counts: &Counts) {
    state.evaluations = counts.evaluations;
    state.batches = counts.batches;
    state.search_hessians = counts.hessians;
    state.model_proposals = counts.proposals;
    state.rejected_proposals = counts.rejected;
}

fn measure<S: PathSurface + ?Sized>(
    surface: &S,
    well: ArrayView2<'_, f64>,
    radius: f64,
    options: &ZeroEnergyOptions,
    path: &[Array1<f64>],
    counts: &mut Counts,
    accepted_steps: usize,
) -> Result<ZeroEnergyState, SaddleError> {
    let native = evaluate_points(surface, path)?;
    counts.evaluations += path.len();
    counts.batches += 1;
    let evaluation = evaluate_zero_energy_geodesic(
        well,
        radius,
        path,
        &native,
        options.mesh_stiffness,
        &[],
        &options.mesh_weights,
    )?;
    let converged = evaluation.tail_points_outward
        && evaluation.turning_points_inward
        && evaluation.force_residual <= options.force_tolerance
        && evaluation.momentum_residual <= options.momentum_tolerance
        && evaluation.radius_residual <= options.radius_tolerance
        && evaluation.mesh_residual <= options.mesh_tolerance
        && evaluation.turning_energy_residual <= options.energy_tolerance;
    let mut state = ZeroEnergyState {
        path: path.to_vec(),
        native,
        evaluation,
        evaluations: 0,
        batches: 0,
        search_hessians: 0,
        accepted_steps,
        model_proposals: 0,
        rejected_proposals: 0,
        converged,
        failure: String::new(),
    };
    stamp(&mut state, counts);
    Ok(state)
}

fn frame_norm(
    state: &ZeroEnergyState,
    options: &ZeroEnergyOptions,
    include_turning_energy: bool,
) -> Result<f64, SaddleError> {
    let path = &state.path;
    let residual = &state.evaluation.residual;
    let mut merit = hypot(
        state.evaluation.momentum_residual / options.momentum_tolerance,
        state.evaluation.radius_residual / options.radius_tolerance,
    );
    for j in 1..path.len() - 1 {
        let left = normalize(&(&path[j] - &path[j - 1]))?;
        let right = normalize(&(&path[j + 1] - &path[j]))?;
        let tangent = if options.mesh_weights.is_empty() {
            normalize(&(&left + &right))?
        } else {
            mesh_frame(
                path[j - 1].view(),
                path[j].view(),
                path[j + 1].view(),
                options.mesh_weights[j - 1],
                options.mesh_weights[j],
            )?
            .tangent
        };
        let along = dot(residual[j].view(), tangent.view());
        let transverse = &residual[j] - &(&tangent * along);
        merit = hypot(
            merit,
            stable_norm(transverse.view()) / options.force_tolerance,
        );
        merit = hypot(
            merit,
            along / (options.mesh_stiffness * options.mesh_tolerance),
        );
    }
    let chord = &path[path.len() - 1] - &path[path.len() - 2];
    let tangent = normalize(&chord)?;
    let along = dot(residual[path.len() - 1].view(), tangent.view());
    let transverse = &residual[path.len() - 1] - &(&tangent * along);
    merit = hypot(
        merit,
        stable_norm(transverse.view()) / options.force_tolerance,
    );
    if include_turning_energy {
        merit = hypot(merit, along * norm(chord.view()) / options.energy_tolerance);
    }
    Ok(merit)
}

fn hypot(left: f64, right: f64) -> f64 {
    left.hypot(right)
}

fn normalize(vector: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
    let length = norm(vector.view());
    if !(length > 0.0 && length.is_finite()) {
        return Err(SaddleError::Invalid(
            "Resolved geodesic mesh tangent required".into(),
        ));
    }
    Ok(vector / length)
}

struct NodeStep {
    displacement: Vec<Array1<f64>>,
    longest: f64,
}

/// `None` when a component is not finite.
fn proposal_step(
    path: &[Array1<f64>],
    proposed: &[Array1<f64>],
) -> Result<Option<NodeStep>, SaddleError> {
    let mut displacement = Vec::with_capacity(path.len());
    let mut longest = 0.0_f64;
    for (node, proposed) in path.iter().zip(proposed) {
        if proposed.len() != node.len() {
            return Err(SaddleError::Invalid(
                "Invalid geodesic model proposal metric or coordinate".into(),
            ));
        }
        let delta = proposed - node;
        let length = norm(delta.view());
        if proposed.iter().any(|value| !value.is_finite()) || !length.is_finite() {
            return Ok(None);
        }
        longest = longest.max(length);
        displacement.push(delta);
    }
    Ok(Some(NodeStep {
        displacement,
        longest,
    }))
}

fn proposal_mesh(
    proposed: &[Array1<f64>],
    radius: f64,
    initial_mesh: &Array1<f64>,
    options: &ZeroEnergyOptions,
) -> Result<Array1<f64>, SaddleError> {
    let mut endpoint = proposed.to_vec();
    let endpoint_radius = norm(endpoint[0].view());
    if !(endpoint_radius > 0.0 && endpoint_radius.is_finite()) {
        return Err(SaddleError::Invalid(
            "Finite model matching cut required".into(),
        ));
    }
    endpoint[0] = &endpoint[0] * (radius / endpoint_radius);
    Ok(&geodesic_mesh_constraints(&endpoint, &options.mesh_weights)? - initial_mesh)
}

#[allow(clippy::too_many_arguments)]
fn attempt<S: PathSurface + ?Sized>(
    state: &ZeroEnergyState,
    surface: &S,
    well: ArrayView2<'_, f64>,
    radius: f64,
    options: &ZeroEnergyOptions,
    counts: &mut Counts,
    step: &[Array1<f64>],
    mesh_change: &Array1<f64>,
    initial_mesh: &Array1<f64>,
    initial_frame: f64,
    trial_limit: f64,
    maximum_backtracks: usize,
    return_after_observation: bool,
) -> Result<Option<ZeroEnergyState>, SaddleError> {
    let mut maximum = 0.0_f64;
    for value in step {
        let length = norm(value.view());
        if !length.is_finite() {
            return Ok(None);
        }
        maximum = maximum.max(length);
    }
    let mut scale = if maximum > trial_limit {
        trial_limit / maximum
    } else {
        1.0
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Ok(None);
    }
    for _ in 0..maximum_backtracks {
        if !(scale.is_finite() && scale > 0.0) {
            break;
        }
        let mut path = state.path.clone();
        for (node, displacement) in path.iter_mut().zip(step) {
            *node = &*node + &(displacement * scale);
        }
        let raw_radius = norm(path[0].view());
        if !(raw_radius > 0.0 && raw_radius.is_finite()) {
            scale *= 0.5;
            continue;
        }
        path[0] = &path[0] * (radius / raw_radius);
        let target = initial_mesh + &(mesh_change * scale);
        let projected = match retract_geodesic_mesh(
            &path,
            &options.mesh_weights,
            options.mesh_tolerance / 16.0,
            Some(target.view()),
        ) {
            Ok(projected) => projected,
            Err(SaddleError::Invalid(_)) => {
                scale *= 0.5;
                continue;
            }
            Err(error) => return Err(error),
        };
        let mut displacement = 0.0_f64;
        for (node, previous) in projected.iter().zip(&state.path) {
            displacement = displacement.max(norm((node - previous).view()));
        }
        if displacement > options.maximum_step * (1.0 + 1e-12) {
            scale *= 0.5;
            continue;
        }
        let next = match measure(
            surface,
            well,
            radius,
            options,
            &projected,
            counts,
            state.accepted_steps,
        ) {
            Ok(next) => next,
            Err(SaddleError::Invalid(_)) | Err(SaddleError::NonFinite(_)) => {
                if return_after_observation {
                    return Ok(None);
                }
                scale *= 0.5;
                continue;
            }
            Err(error) => return Err(error),
        };
        let next = restore_turning(
            state,
            surface,
            well,
            radius,
            options,
            counts,
            next,
            initial_frame,
        )?;
        if (state.evaluation.tail_points_outward && !next.evaluation.tail_points_outward)
            || (state.evaluation.turning_points_inward && !next.evaluation.turning_points_inward)
        {
            if return_after_observation {
                return Ok(None);
            }
            scale *= 0.5;
            continue;
        }
        if next.converged || frame_norm(&next, options, true)? < initial_frame {
            let mut next = next;
            next.accepted_steps = state.accepted_steps + 1;
            return Ok(Some(next));
        }
        if return_after_observation {
            return Ok(None);
        }
        scale *= 0.5;
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn restore_turning<S: PathSurface + ?Sized>(
    state: &ZeroEnergyState,
    surface: &S,
    well: ArrayView2<'_, f64>,
    radius: f64,
    options: &ZeroEnergyOptions,
    counts: &mut Counts,
    mut next: ZeroEnergyState,
    initial_frame: f64,
) -> Result<ZeroEnergyState, SaddleError> {
    if !(options.restore_turning_energy
        && next.evaluation.turning_energy_residual > options.energy_tolerance
        && frame_norm(&next, options, false)? < initial_frame)
    {
        return Ok(next);
    }
    let mut contours = Vec::new();
    let last = next.path.len() - 1;
    let center = next.path[last - 1].clone();
    let point = next.path[last].clone();
    let value = next.native[last].clone();
    project_sphere_energy(
        center.view(),
        point.view(),
        &value,
        0.0,
        options.energy_tolerance,
        |trial| {
            if norm((&trial.to_owned() - &state.path[last]).view())
                > options.maximum_step * (1.0 + 1e-12)
            {
                return Err(SaddleError::Invalid(
                    "Native contour restoration exceeds the displacement bound".into(),
                ));
            }
            let mut restored = next.path.clone();
            restored[last] = trial.to_owned();
            let contour = measure(
                surface,
                well,
                radius,
                options,
                &restored,
                counts,
                next.accepted_steps,
            )?;
            let energy = contour.native[last].clone();
            contours.push(contour);
            Ok(energy)
        },
    )?;
    for contour in contours {
        let reversed = (state.evaluation.tail_points_outward
            && !contour.evaluation.tail_points_outward)
            || (state.evaluation.turning_points_inward
                && !contour.evaluation.turning_points_inward);
        if reversed {
            continue;
        }
        if frame_norm(&contour, options, true)? < frame_norm(&next, options, true)? {
            next = contour;
        }
    }
    Ok(next)
}

fn newton_direction<S: PathSurface + ?Sized>(
    state: &ZeroEnergyState,
    surface: &S,
    well: ArrayView2<'_, f64>,
    radius: f64,
    options: &ZeroEnergyOptions,
    counts: &mut Counts,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let hessians = surface.search_hessians(crate::path_search::stacked(&state.path).view())?;
    counts.hessians += state.path.len();
    if hessians.len() != state.path.len() {
        return Err(SaddleError::Shape(format!(
            "{} search Hessians for {} geodesic nodes",
            hessians.len(),
            state.path.len()
        )));
    }
    let mut quadratic = evaluate_zero_energy_geodesic(
        well,
        radius,
        &state.path,
        &state.native,
        options.mesh_stiffness,
        &hessians,
        &options.mesh_weights,
    )?;
    transport_blocks(&mut quadratic, &state.path, &options.mesh_weights)?;
    solve_zero_energy_geodesic_step(&quadratic)
}

fn transport_blocks(
    quadratic: &mut ZeroEnergyEvaluation,
    path: &[Array1<f64>],
    weights: &[f64],
) -> Result<(), SaddleError> {
    let radial = normalize(&path[0])?;
    let entrance = &projector(radial.view()) / norm(path[0].view());
    let residual = quadratic.residual[0].clone();
    transport(&mut quadratic.diagonal[0], &radial, &residual, &entrance);
    for j in 1..path.len() - 1 {
        let previous = &path[j] - &path[j - 1];
        let next = &path[j + 1] - &path[j];
        let a = norm(previous.view());
        let b = norm(next.view());
        let u = &previous / a;
        let v = &next / b;
        let both = &u + &v;
        let mut tangent = normalize(&both)?;
        let mut graded_speed = None;
        let mut graded_left = 1.0;
        let mut graded_right = 1.0;
        if !weights.is_empty() {
            let frame = mesh_frame(
                path[j - 1].view(),
                path[j].view(),
                path[j + 1].view(),
                weights[j - 1],
                weights[j],
            )?;
            tangent = frame.tangent;
            graded_speed = Some(frame.speed);
            graded_left = frame.left;
            graded_right = frame.right;
        }
        let normal = projector(tangent.view());
        let residual = quadratic.residual[j].clone();
        for side in -1..=1 {
            let before = if side == -1 { 1.0 } else { 0.0 };
            let here = if side == 0 { 1.0 } else { 0.0 };
            let after = if side == 1 { 1.0 } else { 0.0 };
            let dt = if let Some(speed) = graded_speed {
                let coefficient = (graded_right / graded_left * (here - before)
                    + graded_left / graded_right * (after - here))
                    / (graded_left + graded_right);
                &normal * (coefficient / speed)
            } else {
                let derivative = &projector(u.view()) * ((here - before) / a)
                    + &projector(v.view()) * ((after - here) / b);
                let along = mv(derivative.t(), tangent.view());
                (&derivative - &outer(tangent.view(), along.view())) / norm(both.view())
            };
            let block = match side {
                -1 => &mut quadratic.lower[j],
                0 => &mut quadratic.diagonal[j],
                _ => &mut quadratic.upper[j],
            };
            transport(block, &tangent, &residual, &dt);
        }
    }
    let chord = &path[path.len() - 1] - &path[path.len() - 2];
    let tangent = normalize(&chord)?;
    let turn = projector(tangent.view());
    let length = norm(chord.view());
    let residual = quadratic.residual[path.len() - 1].clone();
    let lower = &turn * (-1.0 / length);
    let diagonal = &turn / length;
    let last = path.len() - 1;
    transport(&mut quadratic.lower[last], &tangent, &residual, &lower);
    transport(
        &mut quadratic.diagonal[last],
        &tangent,
        &residual,
        &diagonal,
    );
    Ok(())
}

fn transport(
    block: &mut Array2<f64>,
    tangent: &Array1<f64>,
    residual: &Array1<f64>,
    dt: &Array2<f64>,
) {
    let along = dot(residual.view(), tangent.view());
    let transverse = residual - &(tangent * along);
    let mapped = mv(dt.t(), transverse.view());
    *block = &*block + &outer(tangent.view(), mapped.view()) - &(dt * along);
}
