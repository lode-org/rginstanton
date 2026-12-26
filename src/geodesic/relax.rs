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
//! [`optimize_zero_energy_geodesic`]: super::optimize_zero_energy_geodesic

use ndarray::{Array1, Array2, ArrayView2};

use super::evaluate::{
    evaluate_zero_energy_geodesic, regrid_geodesic_path, solve_zero_energy_geodesic_step,
};
use super::mesh::retract_geodesic_mesh;
use super::numeric::{norm, outer, stacked_norm};
use super::optimize::ZeroEnergyOptions;
use crate::error::SaddleError;
use crate::harmonic_reference::PotentialEvaluation;
use crate::path_search::{PathSurface, evaluate_points, hessians_at};

/// Longest move of a node, as a fraction of the first path.
const LONGEST_MOVE: f64 = 0.1;
/// Steps of the flow, and trials of one step.
const STEPS: usize = 200;
const TRIALS: usize = 30;

/// Move `initial` until its residuals are those `options` asks for. `well` is
/// the root of the curvature at the minimum.
pub(super) fn relax_geodesic<S: PathSurface + ?Sized>(
    well: ArrayView2<'_, f64>,
    radius: f64,
    initial: Vec<Array1<f64>>,
    surface: &S,
    options: &ZeroEnergyOptions,
) -> Result<Vec<Array1<f64>>, SaddleError> {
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
    let (mut path, mut native) = forbidden(initial, surface, &weights)?;
    // The stiffest well mode sets the first time step.
    let mut rate = well.iter().map(|value| value * value).sum::<f64>();
    let mut previous = f64::INFINITY;
    for _ in 0..STEPS {
        let hessians = hessians_at(surface, &path)?;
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
            && state.turning_energy_residual <= options.energy_tolerance
        {
            return Ok(path);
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
            .and_then(|trial| forbidden(trial, surface, &weights));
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
        (path, native) = next;
    }
    Err(SaddleError::Solver(
        "The flow to a zero-energy geodesic does not settle".into(),
    ))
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
) -> Result<(Vec<Array1<f64>>, Vec<PotentialEvaluation>), SaddleError> {
    for _ in 0..8 {
        let native = evaluate_points(surface, &path)?;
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
