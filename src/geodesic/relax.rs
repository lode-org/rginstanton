//! Relaxation of a rough path to a zero-energy geodesic.
//!
//! The Newton search of [`optimize_zero_energy_geodesic`] accepts a step when
//! the residual falls. Between a light and a heavy coordinate the residual has
//! to rise first, and the search stops. The step here is an implicit one of
//! the flow that shortens the path in the Jacobi metric, whose rest points are
//! the geodesics. A long time step is the Newton step, a short one follows the
//! flow, and the time step grows as the residual falls (Kelley and Keyes, SIAM
//! J. Numer. Anal. 35, 508 (1998), doi:10.1137/S0036142996304796). The flow can
//! carry the path across the contour of zero energy before its end. The path
//! then ends there.
//!
//! The curvature along the path is an estimate: between the Hessians at the
//! minimum and at the saddle at first, and changed by the gradients of each
//! step and of neighboring nodes. The surface gives Hessians only where many
//! steps on the estimate did not settle.
//!
//! [`optimize_zero_energy_geodesic`]: super::optimize_zero_energy_geodesic

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::evaluate::{
    evaluate_zero_energy_geodesic, regrid_geodesic_path, solve_zero_energy_geodesic_step,
};
use super::mesh::retract_geodesic_mesh;
use super::numeric::{dot, norm, outer, stacked_norm};
use super::optimize::{ZeroEnergyOptions, ZeroEnergyState};
use crate::error::SaddleError;
use crate::exact_eigh;
use crate::harmonic_reference::PotentialEvaluation;
use crate::path_search::{PathSurface, evaluate_points, hessians_at};

/// Longest move of a node, as a fraction of the first path.
const LONGEST_MOVE: f64 = 0.1;
/// Steps of the flow, trials of one step, and the step before which the
/// surface is asked for its Hessians.
const STEPS: usize = 60;
const TRIALS: usize = 30;
const HESSIAN_STEP: usize = 40;

/// Energy at which a path has come to a second minimum, as a fraction of that
/// at the entrance.
const FLAT_END: f64 = 1e-3;

/// What is known of the curvature before the path is read.
pub(super) struct Curvatures<'a> {
    pub well: ArrayView2<'a, f64>,
    pub saddle: ArrayView2<'a, f64>,
    /// The saddle, seen from the minimum.
    pub position: ArrayView1<'a, f64>,
}

impl Curvatures<'_> {
    fn along(&self, path: &[Array1<f64>], native: &[PotentialEvaluation]) -> Vec<Array2<f64>> {
        let far = dot(self.position, self.position);
        let change = &self.saddle - &self.well;
        let mut hessians: Vec<_> = path
            .iter()
            .map(|point| {
                let share = (dot(point.view(), self.position) / far).clamp(0.0, 1.5);
                &self.well + &(&change * share)
            })
            .collect();
        chords(&mut hessians, path, native);
        hessians
    }
}

/// The smallest symmetric change of `hessian` that turns `step` into `change`.
pub(super) fn secant(hessian: &mut Array2<f64>, step: &Array1<f64>, change: &Array1<f64>) {
    let square = dot(step.view(), step.view());
    if square <= 0.0 {
        return;
    }
    let missing = change - &hessian.dot(step);
    let along = dot(missing.view(), step.view()) / square;
    let half = &(&missing - &(step * (0.5 * along))) / square;
    *hessian += &(&outer(half.view(), step.view()) + &outer(step.view(), half.view()));
}

/// The step to the stationary point of the quadratic model that is a maximum
/// along its `rising` lowest modes, no longer than `longest`.
pub(super) fn quadratic_step(
    hessian: ArrayView2<'_, f64>,
    gradient: &Array1<f64>,
    rising: usize,
    longest: f64,
) -> Result<Array1<f64>, SaddleError> {
    let (values, modes) = exact_eigh(hessian)?;
    let largest = values
        .iter()
        .fold(f64::MIN_POSITIVE, |largest, value| largest.max(value.abs()));
    let mut modal = modes.t().dot(gradient);
    for (j, (part, value)) in modal.iter_mut().zip(&values).enumerate() {
        let size = value.abs().max(1e-6 * largest);
        *part /= if j < rising { size } else { -size };
    }
    let step = modes.dot(&modal);
    let length = norm(step.view());
    Ok(if length > longest {
        step * (longest / length)
    } else {
        step
    })
}

fn chords(hessians: &mut [Array2<f64>], path: &[Array1<f64>], native: &[PotentialEvaluation]) {
    let last = path.len() - 1;
    for (j, hessian) in hessians.iter_mut().enumerate() {
        let (from, to) = (j.saturating_sub(1), (j + 1).min(last));
        secant(
            hessian,
            &(&path[to] - &path[from]),
            &(&native[to].gradient - &native[from].gradient),
        );
    }
}

/// Move `initial` until its residuals are those `options` asks for. `well` is
/// the root of the curvature at the minimum.
pub(super) fn relax_geodesic<S: PathSurface + ?Sized>(
    well: ArrayView2<'_, f64>,
    radius: f64,
    initial: Vec<Array1<f64>>,
    surface: &S,
    options: &ZeroEnergyOptions,
    known: &Curvatures<'_>,
) -> Result<ZeroEnergyState, SaddleError> {
    let length: f64 = initial
        .windows(2)
        .map(|pair| norm((&pair[1] - &pair[0]).view()))
        .sum();
    let longest = LONGEST_MOVE * length;
    let weights = if options.mesh_weights.is_empty() {
        vec![1.0; initial.len() - 1]
    } else {
        options.mesh_weights.clone()
    };
    let mut calls = Calls::default();
    let (mut path, mut native) = forbidden(initial, surface, &weights, &mut calls)?;
    // The stiffest well mode sets the first time step.
    let mut rate = well.iter().map(|value| value * value).sum::<f64>();
    let mut previous = f64::INFINITY;
    let mut hessians = known.along(&path, &native);
    for step in 0..STEPS {
        if step == HESSIAN_STEP {
            hessians = hessians_at(surface, &path)?;
            calls.hessians += path.len();
        }
        let state = evaluate_zero_energy_geodesic(
            well,
            radius,
            &path,
            &native,
            options.mesh_stiffness,
            &hessians,
            &options.mesh_weights,
        )?;
        if state.force_residual <= options.force_tolerance
            && state.momentum_residual <= options.momentum_tolerance
            && state.radius_residual <= options.radius_tolerance
            && state.mesh_residual <= options.mesh_tolerance
            && (state.turning_energy_residual <= options.energy_tolerance
                || at_minimum(&path, &native)
                    && state.turning_energy_residual <= FLAT_END * native[0].energy)
        {
            return finished(well, radius, path, native, options, step, calls);
        }
        let residual = stacked_norm(&state.residual);
        let growth = if residual <= previous { 0.5 } else { 2.0 };
        if previous.is_finite() {
            rate *= (residual / previous).clamp(0.1, growth);
        }
        previous = residual;
        let mut moved = None;
        for _ in 0..TRIALS {
            let mut damped = state.clone();
            damp(&mut damped.diagonal, &path, rate);
            let Ok(step) = solve_zero_energy_geodesic_step(&damped) else {
                rate *= 4.0;
                continue;
            };
            let largest = step
                .iter()
                .map(|move_| norm(move_.view()))
                .fold(0.0, f64::max);
            if largest > longest {
                rate *= (largest / longest).clamp(2.0, 10.0);
                continue;
            }
            let mut trial: Vec<_> = path.iter().zip(&step).map(|(a, b)| a + b).collect();
            let reach = norm(trial[0].view());
            trial[0] = &trial[0] * (radius / reach);
            let next = retract_geodesic_mesh(
                &trial,
                &options.mesh_weights,
                options.mesh_tolerance / 16.0,
                None,
            )
            .and_then(|trial| forbidden(trial, surface, &weights, &mut calls));
            match next {
                Ok(next) => {
                    moved = Some(next);
                    break;
                }
                Err(SaddleError::Invalid(_)) => rate *= 4.0,
                Err(error) => return Err(error),
            }
        }
        let Some(next) = moved else { break };
        for (j, hessian) in hessians.iter_mut().enumerate() {
            secant(
                hessian,
                &(&next.0[j] - &path[j]),
                &(&next.1[j].gradient - &native[j].gradient),
            );
        }
        chords(&mut hessians, &next.0, &next.1);
        (path, native) = next;
    }
    Err(SaddleError::Solver(
        "The flow to a zero-energy geodesic does not settle".into(),
    ))
}

#[derive(Default)]
struct Calls {
    evaluations: usize,
    batches: usize,
    hessians: usize,
}

/// The path ends beside a second minimum, where the slope has no direction and
/// the energy no crossing with zero.
fn at_minimum(path: &[Array1<f64>], native: &[PotentialEvaluation]) -> bool {
    let last = path.len() - 1;
    let link = norm((&path[last] - &path[last - 1]).view());
    norm(native[last].gradient.view()) * link <= 0.5 * native[last - 1].energy
}

fn finished(
    well: ArrayView2<'_, f64>,
    radius: f64,
    path: Vec<Array1<f64>>,
    native: Vec<PotentialEvaluation>,
    options: &ZeroEnergyOptions,
    steps: usize,
    calls: Calls,
) -> Result<ZeroEnergyState, SaddleError> {
    let evaluation = evaluate_zero_energy_geodesic(
        well,
        radius,
        &path,
        &native,
        options.mesh_stiffness,
        &[],
        &options.mesh_weights,
    )?;
    if !(evaluation.tail_points_outward
        && (evaluation.turning_points_inward || at_minimum(&path, &native)))
    {
        return Err(SaddleError::Solver(
            "The flow to a zero-energy geodesic ends on a path that turns back".into(),
        ));
    }
    Ok(ZeroEnergyState {
        evaluations: calls.evaluations,
        batches: calls.batches,
        search_hessians: calls.hessians,
        accepted_steps: steps,
        model_proposals: 0,
        rejected_proposals: 0,
        converged: true,
        failure: String::new(),
        path,
        native,
        evaluation,
    })
}

/// Add the inverse of a time step to the blocks on the diagonal. Along the
/// path the end node moves towards the contour, against the sign of its
/// residual.
fn damp(diagonal: &mut [Array2<f64>], path: &[Array1<f64>], rate: f64) {
    for block in diagonal.iter_mut() {
        for i in 0..block.nrows() {
            block[(i, i)] += rate;
        }
    }
    let last = path.len() - 1;
    let chord = &path[last] - &path[last - 1];
    let tangent = &chord / norm(chord.view());
    let block = &mut diagonal[last];
    *block -= &(outer(tangent.view(), tangent.view()) * (2.0 * rate));
}

/// The path up to the first node that is not above zero energy, with as many
/// nodes as before.
fn forbidden<S: PathSurface + ?Sized>(
    mut path: Vec<Array1<f64>>,
    surface: &S,
    weights: &[f64],
    calls: &mut Calls,
) -> Result<(Vec<Array1<f64>>, Vec<PotentialEvaluation>), SaddleError> {
    for _ in 0..8 {
        let native = evaluate_points(surface, &path)?;
        calls.evaluations += path.len();
        calls.batches += 1;
        let last = path.len() - 1;
        match native[..last].iter().position(|value| value.energy <= 0.0) {
            None => return Ok((path, native)),
            Some(end) if end >= 2 => {
                path = regrid_geodesic_path(&path[..=end], weights)?;
            }
            Some(_) => break,
        }
    }
    Err(SaddleError::Invalid(
        "The path to the minimum leaves the forbidden region".into(),
    ))
}
