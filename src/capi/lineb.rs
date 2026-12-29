//! One-shot C ABI for fixed-energy LI-NEB and harmonic quantum TST rates.

use std::ffi::c_void;
use std::slice;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::stencil::{clear_last_error, fail, set_energy_noise, set_last_error, set_rate_checks};
use super::{
    CSurface, RGINSTANTON_ABI_MISMATCH, RGINSTANTON_INVALID_PARAMETER, RGINSTANTON_NULL_REPORT,
    RGINSTANTON_NULL_SURFACE, RGINSTANTON_OK, RGINSTANTON_SHAPE, RGINSTANTON_STALLED,
    RginstantonSurfaceFn,
};
use crate::error::SaddleError;
use crate::lineb::{
    LinebConfig, LinebSession, LinebStatus, Masses, check_interpolated_ring, check_ring,
    hqtst_rate, hqtst_rate_with_orbit,
};
use crate::lineb::{
    hqtst_rate_interpolated_hessian_observed, hqtst_rate_relaxed,
    hqtst_rate_relaxed_from_support_hessians, hqtst_rate_relaxed_interpolated_hessian,
};
use crate::{BandSurface, PointSurface};

struct LinebSurface {
    callback: CSurface,
    batch: bool,
}

impl PointSurface for LinebSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        PointSurface::eval(&self.callback, x)
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        if !self.batch || points.nrows() < 2 {
            return self.callback.eval_batch(points);
        }
        let mut energies = Array1::zeros(points.nrows());
        let mut gradients = Array2::zeros(points.raw_dim());
        BandSurface::eval(&self.callback, points, &mut energies, &mut gradients)?;
        Ok(energies
            .into_iter()
            .zip(gradients.rows().into_iter().map(|row| row.to_owned()))
            .collect())
    }
}

/// Fixed-energy LI-NEB controls for [`rginstanton_lineb_solve`] (ABI 1.0).
///
/// Field order matches `rginstanton_lineb_config_t` in `include/rginstanton.h`.
/// Start from [`rginstanton_lineb_config_default`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonLinebConfig {
    /// Stop when every nudged force's norm is at most this.
    pub opt_tol: f64,
    /// Stop when every interior perpendicular action gradient's norm is
    /// at most this.
    pub perp_tol: f64,
    /// Spring constant `k` in the parallel spacing force.
    pub spring: f64,
    /// `κ |f|` for the endpoint equipotential force.
    pub endpoint_scale: f64,
    /// Initial FIRE / quick-min time step.
    pub time_step: f64,
    /// Largest step; zero leaves the step uncapped.
    pub max_move: f64,
    /// Turning-surface regularization width as a fraction of the highest
    /// starting image above `E`.
    pub turning_width: f64,
    /// `ℏ` in the temperature `ℏ / (k_B τ)`.
    pub hbar: f64,
    /// Boltzmann constant in the same temperature.
    pub boltzmann: f64,
    /// Simpson pairs on each chord when the period is integrated.
    pub quadrature_pairs: i64,
}

/// Path, temperature and rate summary from [`rginstanton_lineb_solve`]
/// (ABI 1.0).
///
/// Field order matches `rginstanton_lineb_result_t` in `include/rginstanton.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonLinebResult {
    /// Spline action `W`.
    pub action: f64,
    /// Half period from the action's energy derivative.
    pub half_period: f64,
    /// Half period from constrained dynamics along the path.
    pub half_period_dynamics: f64,
    /// Instanton temperature from the quadrature half period.
    pub temperature: f64,
    /// Instanton temperature from the dynamics half period.
    pub temperature_dynamics: f64,
    /// Projected log flux, or NaN when `beads == 0`.
    pub log_rate_over_reactant: f64,
    /// Optimizer steps completed.
    pub iterations: i64,
    /// Surface evaluations inside optimizer steps, and in the message of a
    /// search that stalled.
    pub optimizer_calls: i64,
    /// Surface evaluations in the path quadrature and time table.
    pub measure_calls: i64,
    /// Surface evaluations in the half-period dynamics.
    pub dynamics_calls: i64,
    /// Surface evaluations in the rate, or 0 when `beads == 0`.
    pub rate_calls: i64,
}

fn reject(status: i32, reason: &str) -> i32 {
    set_last_error(reason);
    status
}

fn config_from_c(cfg: &RginstantonLinebConfig) -> Result<LinebConfig, i32> {
    if cfg.quadrature_pairs < 1 {
        return Err(reject(
            RGINSTANTON_INVALID_PARAMETER,
            "quadrature_pairs must be positive and fit in usize",
        ));
    }
    let Some(pairs) = usize::try_from(cfg.quadrature_pairs).ok() else {
        return Err(reject(
            RGINSTANTON_INVALID_PARAMETER,
            "quadrature_pairs must be positive and fit in usize",
        ));
    };
    Ok(LinebConfig::new(cfg.opt_tol, cfg.perp_tol)
        .with_spring(cfg.spring)
        .with_endpoint_scale(cfg.endpoint_scale)
        .with_time_step(cfg.time_step)
        .with_max_move(cfg.max_move)
        .with_turning_width(cfg.turning_width)
        .with_hbar(cfg.hbar)
        .with_boltzmann(cfg.boltzmann)
        .with_quadrature_pairs(pairs))
}

fn masses_from_c(atom_masses: &[f64], molecular: i32) -> Result<Masses, i32> {
    match molecular {
        0 => {
            let mut expanded = Array1::zeros(3 * atom_masses.len());
            for (atom, &mass) in atom_masses.iter().enumerate() {
                for axis in 0..3 {
                    expanded[3 * atom + axis] = mass;
                }
            }
            Masses::coordinates(expanded.view()).map_err(|err| fail(&err))
        }
        1 | 2 => Masses::molecule(atom_masses)
            .map(|masses| masses.with_adjacent_alignment(molecular == 2))
            .map_err(|err| fail(&err)),
        _ => Err(reject(
            RGINSTANTON_INVALID_PARAMETER,
            "unknown molecular mass convention",
        )),
    }
}

fn as_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Fill `out` with the solver defaults for the given force tolerances
/// (ABI 1.0).
///
/// # Safety
/// `out` must be a valid writable pointer or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_config_default(
    opt_tol: f64,
    perp_tol: f64,
    out: *mut RginstantonLinebConfig,
) -> i32 {
    if out.is_null() {
        return RGINSTANTON_INVALID_PARAMETER;
    }
    let cfg = LinebConfig::new(opt_tol, perp_tol);
    // SAFETY: non-null writable config.
    unsafe {
        *out = RginstantonLinebConfig {
            opt_tol: cfg.opt_tol,
            perp_tol: cfg.perp_tol,
            spring: cfg.spring,
            endpoint_scale: cfg.endpoint_scale,
            time_step: cfg.time_step,
            max_move: cfg.max_move,
            turning_width: cfg.turning_width,
            hbar: cfg.hbar,
            boltzmann: cfg.boltzmann,
            quadrature_pairs: as_i64(cfg.quadrature_pairs),
        };
    }
    RGINSTANTON_OK
}

/// Optimize a fixed-energy tunneling path and optionally its HQ-TST rate
/// (ABI 1.0).
///
/// Positions are contiguous image, atom, xyz (`n_images * n_atoms * 3`).
/// `atom_masses` holds `n_atoms` positive masses: when `molecular` is 0
/// each mass expands to the three Cartesian coordinates with no rigid
/// alignment; when `molecular` is 1, quaternion alignment is used.
/// `beads == 0` returns the path only and writes NaN into
/// `log_rate_over_reactant`. An unconverged path returns the existing
/// non-success status (`RGINSTANTON_STALLED`) after writing the last
/// images into `optimized_positions`.
///
/// # Safety
/// `cfg`, `positions`, `atom_masses`, `optimized_positions` and `out`
/// must be valid for the stated sizes when non-null. `surface` is
/// called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
) -> i32 {
    // SAFETY: buffers and callback satisfy this entry's contract.
    unsafe {
        rginstanton_lineb_solve_with_kappa(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            std::ptr::null(),
        )
    }
}

/// Solve with a fixed endpoint coefficient. A null coefficient selects
/// the gradient-normalized restraint in the supplied configuration.
///
/// # Safety
/// The buffer and callback contract matches [`rginstanton_lineb_solve`].
/// A non-null `endpoint_kappa` must point to a readable double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_with_kappa(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
) -> i32 {
    // SAFETY: the buffers and coefficient follow the same contract.
    unsafe {
        rginstanton_lineb_solve_options(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            0,
        )
    }
}

/// Solve with configurable seed geometry, convergence, and integrator
/// (ABI 1.0).
///
/// # Safety
/// Pointer lifetimes and sizes follow [`rginstanton_lineb_solve_with_kappa`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_options(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
) -> i32 {
    unsafe {
        rginstanton_lineb_solve_counted(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            std::ptr::null_mut(),
        )
    }
}

/// Disjoint potential surface evaluation counts for a successful solve.
#[repr(C)]
#[derive(Default)]
pub struct RginstantonLinebCounts {
    /// Rows used to bracket, clip, or extend the input seed.
    pub seed: i64,
    /// Rows evaluated by path optimization steps.
    pub optimizer: i64,
    /// Rows used to assemble and refine the path before integration.
    pub preparation: i64,
    /// Rows used in action and imaginary-time quadrature.
    pub quadrature: i64,
    /// Rows used to construct or advance the trajectory.
    pub dynamics: i64,
    /// Rows used to evaluate the fluctuation prefactor.
    pub rate: i64,
}

/// Solve with optional per-phase evaluation counts.
///
/// # Safety
/// Follows [`rginstanton_lineb_solve_options`]. A non-null counts pointer must
/// refer to distinct writable storage. Counts describe a successful solve.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_counted(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
) -> i32 {
    unsafe {
        rginstanton_lineb_solve_counted_diagnostics(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    }
}

/// Solve with per-phase counts and the inertia of the retained fluctuation operator.
/// A path-only solve or an error writes -1 to each requested mode count.
///
/// # Safety
/// Follows [`rginstanton_lineb_solve_counted`]. Each non-null diagnostic pointer must
/// refer to distinct writable storage for one signed 64-bit integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_counted_diagnostics(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
) -> i32 {
    unsafe {
        rginstanton_lineb_solve_counted_orbit(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            std::ptr::null_mut(),
        )
    }
}

/// Caller-owned Cartesian output buffers and discrete force residuals.
#[repr(C)]
pub struct RginstantonLinebOrbit {
    /// Number of writable doubles in each supplied buffer.
    pub capacity: usize,
    /// Optional row-major bead positions.
    pub positions: *mut f64,
    /// Optional row-major bead gradient observations.
    pub gradients: *mut f64,
    /// Maximum absolute force residual in energy per length.
    pub max_abs_residual: f64,
    /// RMS force residual in energy per length.
    pub rms_residual: f64,
    /// Bead of the maximum residual, or -1 without a rate.
    pub max_bead: i64,
    /// Active Cartesian component of the maximum, or -1 without a rate.
    pub max_coordinate: i64,
}

/// Counted solve with optional observations from the rate's surface calls.
///
/// # Safety
/// The arguments obey the counted solve contract. A non-null orbit points to
/// distinct writable storage. Its optional buffers each hold capacity doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_counted_orbit(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
) -> i32 {
    unsafe {
        rginstanton_lineb_solve_counted_turning(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            std::ptr::null_mut(),
        )
    }
}

/// Endpoint agreement of the active force-interpolated orbit.
#[repr(C)]
pub struct RginstantonLinebTurning {
    /// ABI version used to produce this result.
    pub version: super::RginstantonVersion,
    /// Reserved flags, zero.
    pub flags: u64,
    /// Index of the launch image, or -1 without a measured return turn.
    pub launch_image: i64,
    /// Mass-weighted arc length of the path.
    pub path_arc_length: f64,
    /// Return position in the same arc coordinate.
    pub return_arc: f64,
    /// Largest absolute Cartesian difference from the opposite image.
    pub max_cartesian_displacement: f64,
    /// Measured return potential minus the target energy.
    pub energy_residual: f64,
    /// Measured return potential minus that of the opposite image.
    pub endpoint_energy_difference: f64,
}

/// Solve with optional measurements of the force-interpolated return turn.
///
/// # Safety
/// Follows [`rginstanton_lineb_solve_counted_orbit`]. A non-null turning pointer
/// must address one distinct writable result structure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_counted_turning(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
) -> i32 {
    unsafe {
        rginstanton_lineb_solve_counted_rate(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            turning,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    }
}

/// Surface work and applied displacement of the selected harmonic rate.
#[repr(C)]
pub struct RginstantonLinebRateDiagnostics {
    /// ABI version used to produce this result.
    pub version: super::RginstantonVersion,
    /// Reserved flags, zero.
    pub flags: u64,
    /// Geometries evaluated to form Hessian blocks.
    pub curvature_evaluations: i64,
    /// Replica geometries queried for energies and gradients.
    pub bead_evaluations: i64,
    /// Actual Cartesian image-Hessian step, or NaN if no image Hessians were taken.
    pub image_hessian_step: f64,
}

/// Optimizer method constants for [`RginstantonLinebOptimizer`].
pub const RGINSTANTON_LINEB_METHOD_FIRE2: i32 = 0;
/// FIRE 1.0 optimizer.
pub const RGINSTANTON_LINEB_METHOD_FIRE: i32 = 1;
/// Limited-memory BFGS optimizer with NEB guards.
pub const RGINSTANTON_LINEB_METHOD_LBFGS: i32 = 2;
/// Barzilai-Borwein spectral steepest descent.
pub const RGINSTANTON_LINEB_METHOD_BB: i32 = 3;
/// Quick-min inertial optimizer.
pub const RGINSTANTON_LINEB_METHOD_QUICKMIN: i32 = 4;
/// ODE12r adaptive NEB integrator.
pub const RGINSTANTON_LINEB_METHOD_ODE12R: i32 = 5;
/// Fixed-step projected velocity Verlet.
pub const RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET: i32 = 6;

/// Default rgmin FIRE schedule.
pub const RGINSTANTON_LINEB_FIRE_VARIANT_RGMIN: i32 = 0;
/// Guénolé 2020 Table 1 FIRE 2.0 schedule.
pub const RGINSTANTON_LINEB_FIRE_VARIANT_GUENOLE2020: i32 = 1;

/// Force-driven rgmin optimizer selection and method-specific parameters (ABI 1.0).
///
/// Field order matches `rginstanton_lineb_optimizer_t` in `include/rginstanton.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RginstantonLinebOptimizer {
    /// ABI version this struct was initialized for.
    pub version: super::RginstantonVersion,
    /// Reserved flags, must be zero.
    pub flags: u64,
    /// One of `RGINSTANTON_LINEB_METHOD_*`.
    pub method: i32,
    /// One of `RGINSTANTON_LINEB_FIRE_VARIANT_*`.
    pub fire_variant: i32,
    /// Correction pairs kept by L-BFGS (`>= 1`).
    pub lbfgs_memory: i64,
    /// Fixed initial inverse-Hessian scale `h0` for L-BFGS, or NaN for Nocedal-Wright scaling.
    pub lbfgs_h0: f64,
    /// `-1` for default, `0` to disable, `1` to enable QuickMin adaptive time step.
    pub quickmin_adapt: i32,
    /// Reserved padding, must be zero.
    pub reserved: i32,
}

/// Fill `out` with default FIRE 2.0 optimizer settings (ABI 1.0).
///
/// # Safety
/// `out` must be a valid writable pointer or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_optimizer_default(
    out: *mut RginstantonLinebOptimizer,
) -> i32 {
    if out.is_null() {
        return RGINSTANTON_INVALID_PARAMETER;
    }
    unsafe {
        *out = RginstantonLinebOptimizer {
            version: super::RginstantonVersion {
                major: super::RGINSTANTON_ABI_MAJOR,
                minor: super::RGINSTANTON_ABI_MINOR,
            },
            flags: 0,
            method: RGINSTANTON_LINEB_METHOD_FIRE2,
            fire_variant: RGINSTANTON_LINEB_FIRE_VARIANT_RGMIN,
            lbfgs_memory: 10,
            lbfgs_h0: f64::NAN,
            quickmin_adapt: -1,
            reserved: 0,
        };
    }
    RGINSTANTON_OK
}

fn apply_optimizer_from_c(
    mut config: LinebConfig,
    opt: Option<&RginstantonLinebOptimizer>,
    projected_verlet_flag: bool,
) -> Result<LinebConfig, i32> {
    let Some(opt) = opt else {
        return Ok(config.with_projected_verlet(projected_verlet_flag));
    };
    if opt.version.major != super::RGINSTANTON_ABI_MAJOR {
        return Err(reject(
            RGINSTANTON_ABI_MISMATCH,
            "unsupported RginstantonLinebOptimizer ABI major version",
        ));
    }
    if opt.flags != 0 || opt.reserved != 0 {
        return Err(reject(
            RGINSTANTON_INVALID_PARAMETER,
            "RginstantonLinebOptimizer flags and reserved fields must be zero",
        ));
    }
    if projected_verlet_flag
        && !matches!(
            opt.method,
            RGINSTANTON_LINEB_METHOD_FIRE2 | RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET
        )
    {
        return Err(reject(
            RGINSTANTON_INVALID_PARAMETER,
            "projected_verlet cannot be combined with a different optimizer method",
        ));
    }
    let projected_verlet =
        projected_verlet_flag || opt.method == RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET;
    let method = match opt.method {
        RGINSTANTON_LINEB_METHOD_FIRE2 | RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET => {
            rgmin::Method::fire(rgmin::FireKind::V2)
        }
        RGINSTANTON_LINEB_METHOD_FIRE => rgmin::Method::fire(rgmin::FireKind::V1),
        RGINSTANTON_LINEB_METHOD_LBFGS => {
            let Ok(memory) = usize::try_from(opt.lbfgs_memory) else {
                return Err(reject(
                    RGINSTANTON_INVALID_PARAMETER,
                    "lbfgs_memory must be positive and fit in usize",
                ));
            };
            if memory < 1 {
                return Err(reject(
                    RGINSTANTON_INVALID_PARAMETER,
                    "lbfgs_memory must be at least one",
                ));
            }
            rgmin::Method::lbfgs_with_memory(memory)
        }
        RGINSTANTON_LINEB_METHOD_BB => rgmin::Method::Bb,
        RGINSTANTON_LINEB_METHOD_QUICKMIN => rgmin::Method::QuickMin,
        RGINSTANTON_LINEB_METHOD_ODE12R => rgmin::Method::Ode12r,
        _ => {
            return Err(reject(
                RGINSTANTON_INVALID_PARAMETER,
                "unknown LI-NEB optimizer method",
            ));
        }
    };
    let fire_variant = match opt.fire_variant {
        RGINSTANTON_LINEB_FIRE_VARIANT_RGMIN => rgmin::FireVariant::Rgmin,
        RGINSTANTON_LINEB_FIRE_VARIANT_GUENOLE2020 => rgmin::FireVariant::Guenole2020,
        _ => {
            return Err(reject(
                RGINSTANTON_INVALID_PARAMETER,
                "unknown LI-NEB FIRE variant",
            ));
        }
    };
    config = config
        .with_method(method)
        .with_projected_verlet(projected_verlet)
        .with_fire_variant(fire_variant);
    if !opt.lbfgs_h0.is_nan() {
        if !(opt.lbfgs_h0.is_finite() && opt.lbfgs_h0 > 0.0) {
            return Err(reject(
                RGINSTANTON_INVALID_PARAMETER,
                "lbfgs_h0 must be finite and positive (or NaN when unset)",
            ));
        }
        config = config.with_lbfgs_h0(opt.lbfgs_h0);
    }
    match opt.quickmin_adapt {
        -1 => {}
        0 => config = config.with_quickmin_adapt(false),
        1 => config = config.with_quickmin_adapt(true),
        _ => {
            return Err(reject(
                RGINSTANTON_INVALID_PARAMETER,
                "quickmin_adapt must be -1 (default), 0 (false), or 1 (true)",
            ));
        }
    }
    Ok(config)
}

/// Solve with explicit force-driven `rgmin` optimizer selection (ABI 1.0).
///
/// # Safety
/// Follows [`rginstanton_lineb_solve_counted_rate`]. A non-null `optimizer`
/// must point to a readable [`RginstantonLinebOptimizer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_optimizer(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
    image_hessian_step: *const f64,
    rate_diagnostics: *mut RginstantonLinebRateDiagnostics,
    optimizer: *const RginstantonLinebOptimizer,
) -> i32 {
    unsafe {
        solve_inner(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            turning,
            image_hessian_step,
            rate_diagnostics,
            optimizer,
            None,
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    }
}

/// Solve with bead or interpolated image Hessians and optional rate diagnostics.
///
/// # Safety
/// Follows [`rginstanton_lineb_solve_counted_turning`]. Non-null step and diagnostics
/// pointers must address one readable double and one distinct writable structure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_counted_rate(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
    image_hessian_step: *const f64,
    rate_diagnostics: *mut RginstantonLinebRateDiagnostics,
) -> i32 {
    unsafe {
        solve_inner(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            turning,
            image_hessian_step,
            rate_diagnostics,
            std::ptr::null(),
            None,
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    }
}

/// LI solve with physical-surface validation of a GPRidge band proposal.
///
/// # Safety
/// Same buffers as the counted rate solve. The JSON must be NUL-terminated
/// and atomic numbers must contain one entry per atom for a GPRidge search.
#[cfg(feature = "gpridge")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_configured(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
    image_hessian_step: *const f64,
    rate_diagnostics: *mut RginstantonLinebRateDiagnostics,
    resolved_fields_json: *const std::ffi::c_char,
    atomic_numbers: *const i32,
    n_frozen: i64,
    frozen_atomic_numbers: *const i32,
    frozen_positions: *const f64,
    diagnostics: *mut crate::gpridge::SearchDiagnostics,
) -> i32 {
    unsafe {
        solve_inner(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            turning,
            image_hessian_step,
            rate_diagnostics,
            std::ptr::null(),
            Some(resolved_fields_json),
            atomic_numbers,
            n_frozen,
            frozen_atomic_numbers,
            frozen_positions,
            diagnostics.cast(),
        )
    }
}

/// Configured GPRidge solve with explicit force-driven `rgmin` optimizer selection.
///
/// # Safety
/// Same contract as [`rginstanton_lineb_solve_configured`] plus a readable
/// or null `optimizer` pointer.
#[cfg(feature = "gpridge")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rginstanton_lineb_solve_configured_optimizer(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
    image_hessian_step: *const f64,
    rate_diagnostics: *mut RginstantonLinebRateDiagnostics,
    optimizer: *const RginstantonLinebOptimizer,
    resolved_fields_json: *const std::ffi::c_char,
    atomic_numbers: *const i32,
    n_frozen: i64,
    frozen_atomic_numbers: *const i32,
    frozen_positions: *const f64,
    diagnostics: *mut crate::gpridge::SearchDiagnostics,
) -> i32 {
    unsafe {
        solve_inner(
            cfg,
            n_images,
            n_atoms,
            positions,
            atom_masses,
            molecular,
            energy,
            max_steps,
            beads,
            surface,
            user,
            optimized_positions,
            out,
            endpoint_kappa,
            options,
            counts,
            negative_modes,
            modes,
            orbit,
            turning,
            image_hessian_step,
            rate_diagnostics,
            optimizer,
            Some(resolved_fields_json),
            atomic_numbers,
            n_frozen,
            frozen_atomic_numbers,
            frozen_positions,
            diagnostics.cast(),
        )
    }
}

/// The bit of `options` that asks for the rate of the relaxed ring.
const RELAX_RING: u32 = 64;

#[allow(clippy::too_many_arguments)]
unsafe fn solve_inner(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    max_steps: i64,
    beads: i64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    optimized_positions: *mut f64,
    out: *mut RginstantonLinebResult,
    endpoint_kappa: *const f64,
    options: u32,
    counts: *mut RginstantonLinebCounts,
    negative_modes: *mut i64,
    modes: *mut i64,
    orbit: *mut RginstantonLinebOrbit,
    turning: *mut RginstantonLinebTurning,
    image_hessian_step: *const f64,
    rate_diagnostics: *mut RginstantonLinebRateDiagnostics,
    optimizer: *const RginstantonLinebOptimizer,
    fields: Option<*const std::ffi::c_char>,
    atomic_numbers: *const i32,
    n_frozen: i64,
    frozen_atomic_numbers: *const i32,
    frozen_positions: *const f64,
    search: *mut c_void,
) -> i32 {
    #[cfg(not(feature = "gpridge"))]
    let _ = (
        fields,
        atomic_numbers,
        n_frozen,
        frozen_atomic_numbers,
        frozen_positions,
        search,
    );
    let mut rate_diagnostics = unsafe { rate_diagnostics.as_mut() };
    let image_hessian_step = unsafe { image_hessian_step.as_ref() }.copied();
    if let Some(d) = rate_diagnostics.as_deref_mut() {
        *d = RginstantonLinebRateDiagnostics {
            version: super::RginstantonVersion {
                major: super::RGINSTANTON_ABI_MAJOR,
                minor: super::RGINSTANTON_ABI_MINOR,
            },
            flags: 0,
            curvature_evaluations: 0,
            bead_evaluations: 0,
            image_hessian_step: f64::NAN,
        };
    }
    let mut turning = unsafe { turning.as_mut() };
    if let Some(t) = turning.as_deref_mut() {
        *t = RginstantonLinebTurning {
            version: super::RginstantonVersion {
                major: super::RGINSTANTON_ABI_MAJOR,
                minor: super::RGINSTANTON_ABI_MINOR,
            },
            flags: 0,
            launch_image: -1,
            path_arc_length: f64::NAN,
            return_arc: f64::NAN,
            max_cartesian_displacement: f64::NAN,
            energy_residual: f64::NAN,
            endpoint_energy_difference: f64::NAN,
        };
    }
    let mut orbit = unsafe { orbit.as_mut() };
    if let Some(o) = orbit.as_deref_mut() {
        o.max_abs_residual = f64::NAN;
        o.rms_residual = f64::NAN;
        o.max_bead = -1;
        o.max_coordinate = -1;
    }
    let mut negative_modes = unsafe { negative_modes.as_mut() };
    let mut modes = unsafe { modes.as_mut() };
    if let Some(value) = negative_modes.as_deref_mut() {
        *value = -1;
    }
    if let Some(value) = modes.as_deref_mut() {
        *value = -1;
    }
    let counts = unsafe { counts.as_mut() };
    let mut discarded = RginstantonLinebCounts::default();
    let counts = counts.unwrap_or(&mut discarded);
    *counts = RginstantonLinebCounts::default();
    clear_last_error();
    set_energy_noise(None);
    set_rate_checks(None);
    #[cfg(feature = "gpridge")]
    let mut unused_diagnostics = crate::gpridge::SearchDiagnostics::default();
    #[cfg(feature = "gpridge")]
    let search = unsafe { search.cast::<crate::gpridge::SearchDiagnostics>().as_mut() }
        .unwrap_or(&mut unused_diagnostics);
    #[cfg(feature = "gpridge")]
    {
        *search = Default::default();
    }
    #[cfg(feature = "gpridge")]
    let settings = if let Some(fields) = fields {
        if fields.is_null() {
            return reject(
                RGINSTANTON_INVALID_PARAMETER,
                "configured search needs resolved fields",
            );
        }
        let Ok(json) = unsafe { std::ffi::CStr::from_ptr(fields) }.to_str() else {
            set_last_error("resolved fields must contain UTF-8 JSON");
            return RGINSTANTON_INVALID_PARAMETER;
        };
        match crate::gpridge::SearchSettings::from_fields(json) {
            Ok(s) => s,
            Err(e) => return fail(&e),
        }
    } else {
        None
    };
    const LINEAR_SEED: u32 = 1;
    const ENDPOINT_CONVERGENCE: u32 = 2;
    const PROJECTED_VERLET: u32 = 4;
    const INTERPOLATED_FORCE_CLOCK: u32 = 8;
    const INTERPOLATED_HESSIAN: u32 = 16;
    const BATCH_SURFACE: u32 = 32;
    let interpolate = options & INTERPOLATED_HESSIAN != 0;
    if image_hessian_step.is_some_and(|v| !interpolate || !v.is_finite() || v <= 0.) {
        set_last_error(
            "image Hessian step requires interpolated Hessians and a positive finite displacement",
        );
        return RGINSTANTON_INVALID_PARAMETER;
    }
    if options
        & !(LINEAR_SEED
            | ENDPOINT_CONVERGENCE
            | PROJECTED_VERLET
            | INTERPOLATED_FORCE_CLOCK
            | INTERPOLATED_HESSIAN
            | BATCH_SURFACE
            | RELAX_RING)
        != 0
    {
        set_last_error("unknown LI-NEB solver option");
        return RGINSTANTON_INVALID_PARAMETER;
    }
    let endpoint_convergence = options & ENDPOINT_CONVERGENCE != 0;
    let projected_verlet = options & PROJECTED_VERLET != 0;
    if cfg.is_null()
        || positions.is_null()
        || atom_masses.is_null()
        || optimized_positions.is_null()
    {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "required LI configuration, position, mass or output position pointer is null",
        );
    }
    if out.is_null() {
        return reject(RGINSTANTON_NULL_REPORT, "LI result pointer is null");
    }
    let Some(f) = surface else {
        return reject(RGINSTANTON_NULL_SURFACE, "LI surface callback is null");
    };
    if n_images < 3 || n_atoms < 1 {
        return reject(
            RGINSTANTON_SHAPE,
            "LI needs at least three images and one atom",
        );
    }
    if max_steps < 1 || beads < 0 || beads == 1 {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "positive maximum steps and either zero or at least two beads are required",
        );
    }
    let Ok(n_images_usize) = usize::try_from(n_images) else {
        return reject(RGINSTANTON_SHAPE, "image count exceeds addressable memory");
    };
    let Ok(n_atoms_usize) = usize::try_from(n_atoms) else {
        return reject(RGINSTANTON_SHAPE, "atom count exceeds addressable memory");
    };
    let Ok(max_steps_usize) = usize::try_from(max_steps) else {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "optimizer step limit exceeds addressable memory",
        );
    };
    let Ok(beads_usize) = usize::try_from(beads) else {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "bead count exceeds addressable memory",
        );
    };
    let dof = match n_atoms_usize.checked_mul(3) {
        Some(dof) => dof,
        None => {
            return reject(
                RGINSTANTON_SHAPE,
                "Cartesian coordinate count exceeds addressable memory",
            );
        }
    };
    if beads_usize > 0 {
        let ring = if interpolate {
            check_interpolated_ring(beads_usize, dof)
        } else {
            check_ring(beads_usize, dof)
        };
        if let Err(err) = ring {
            return fail(&err);
        }
    }
    if let Some(o) = orbit.as_deref() {
        let Some(n) = beads_usize.checked_mul(dof) else {
            return reject(
                RGINSTANTON_SHAPE,
                "orbit coordinates exceed addressable memory",
            );
        };
        if std::alloc::Layout::array::<f64>(n).is_err()
            || ((!o.positions.is_null() || !o.gradients.is_null()) && o.capacity < n)
        {
            set_last_error("LI orbit buffer cannot hold all bead coordinates");
            return RGINSTANTON_SHAPE;
        }
    }
    let n_values = match n_images_usize.checked_mul(dof) {
        Some(n) if std::alloc::Layout::array::<f64>(n).is_ok() => n,
        _ => {
            return reject(
                RGINSTANTON_SHAPE,
                "input band coordinates exceed addressable memory",
            );
        }
    };

    // SAFETY: pointers non-null; lengths checked above.
    let cfg = unsafe { &*cfg };
    let positions = unsafe { slice::from_raw_parts(positions, n_values) };
    let atom_masses = unsafe { slice::from_raw_parts(atom_masses, n_atoms_usize) };
    let out = unsafe { &mut *out };

    *out = RginstantonLinebResult {
        action: f64::NAN,
        half_period: f64::NAN,
        half_period_dynamics: f64::NAN,
        temperature: f64::NAN,
        temperature_dynamics: f64::NAN,
        log_rate_over_reactant: f64::NAN,
        iterations: 0,
        optimizer_calls: 0,
        measure_calls: 0,
        dynamics_calls: 0,
        rate_calls: 0,
    };

    let config = match config_from_c(cfg) {
        Ok(config) => config,
        Err(status) => return status,
    };
    // SAFETY: the caller provides a readable coefficient or a null pointer.
    let config = match unsafe { endpoint_kappa.as_ref() } {
        Some(&kappa) if kappa.is_finite() && kappa > 0.0 => config.with_endpoint_kappa(kappa),
        Some(_) => {
            set_last_error("endpoint kappa must be finite and positive");
            return RGINSTANTON_INVALID_PARAMETER;
        }
        None => config,
    };
    let masses = match masses_from_c(atom_masses, molecular) {
        Ok(masses) => masses,
        Err(status) => return status,
    };
    let cartesian = match Array2::from_shape_vec((n_images_usize, dof), positions.to_vec()) {
        Ok(cartesian) => cartesian,
        Err(_) => return RGINSTANTON_SHAPE,
    };
    let cs = LinebSurface {
        callback: CSurface {
            f,
            user,
            n_atoms,
            n_images,
            per_image: false,
            climbing_request: false,
            rows: Default::default(),
        },
        batch: options & BATCH_SURFACE != 0,
    };
    #[cfg(feature = "gpridge")]
    let environment = if settings.is_some() {
        if atomic_numbers.is_null() {
            return reject(
                RGINSTANTON_INVALID_PARAMETER,
                "GPRidge search needs atomic numbers",
            );
        }
        let Ok(nf) = usize::try_from(n_frozen) else {
            return reject(RGINSTANTON_SHAPE, "negative frozen atom count");
        };
        let Some(values) = nf.checked_mul(3) else {
            return reject(
                RGINSTANTON_SHAPE,
                "frozen coordinates exceed addressable memory",
            );
        };
        if nf
            .checked_add(n_atoms_usize)
            .is_none_or(|n| n > i32::MAX as usize)
            || std::alloc::Layout::array::<f64>(values).is_err()
            || (nf > 0 && (frozen_atomic_numbers.is_null() || frozen_positions.is_null()))
        {
            return reject(RGINSTANTON_SHAPE, "invalid frozen environment");
        }
        let numbers = unsafe { slice::from_raw_parts(atomic_numbers, n_atoms_usize) };
        let (fixed, fixed_x) = if nf == 0 {
            (&[][..], &[][..])
        } else {
            unsafe {
                (
                    slice::from_raw_parts(frozen_atomic_numbers, nf),
                    slice::from_raw_parts(frozen_positions, values),
                )
            }
        };
        if numbers.iter().chain(fixed).any(|z| !(1..=118).contains(z))
            || fixed_x.iter().any(|x| !x.is_finite())
        {
            return reject(
                RGINSTANTON_INVALID_PARAMETER,
                "atomic numbers must lie in 1..=118 and frozen positions must be finite",
            );
        }
        Some((numbers, fixed, fixed_x))
    } else {
        None
    };
    let optimizer_ref = unsafe { optimizer.as_ref() };
    let config = match apply_optimizer_from_c(config, optimizer_ref, projected_verlet) {
        Ok(config) => config,
        Err(status) => return status,
    };
    let config = config
        .with_endpoint_convergence(endpoint_convergence)
        .with_interpolated_force_clock(options & INTERPOLATED_FORCE_CLOCK != 0);
    let mut session = match LinebSession::from_seed_with_interpolation(
        &cs,
        config,
        masses,
        cartesian,
        energy,
        options & LINEAR_SEED != 0,
    ) {
        Ok(session) => session,
        Err(err) => return fail(&err),
    };
    #[cfg(feature = "gpridge")]
    if let Some(settings) = settings {
        let Some((numbers, fixed, fixed_x)) = environment else {
            return fail(&SaddleError::Invalid("missing GPRidge environment".into()));
        };
        let seed_requests = cs.callback.rows.load(std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = session.propose_gpridge(
            &cs,
            numbers,
            fixed,
            fixed_x,
            &settings,
            max_steps_usize,
            search,
        ) {
            let requests = cs.callback.rows.load(std::sync::atomic::Ordering::Relaxed);
            counts.seed = as_i64(seed_requests);
            counts.optimizer = as_i64(requests - seed_requests);
            out.optimizer_calls = as_i64(requests);
            return fail(&e);
        }
    }
    let outcome = session.run(&cs, max_steps_usize);
    out.iterations = as_i64(session.iteration());
    out.optimizer_calls = as_i64(cs.callback.rows.load(std::sync::atomic::Ordering::Relaxed));
    let cartesian = match session.cartesian() {
        Ok(cartesian) => cartesian,
        Err(err) => return fail(&err),
    };
    // The session owns its input by this point. An in-place caller can
    // therefore use its seed buffer for the optimized coordinates.
    let optimized = unsafe { slice::from_raw_parts_mut(optimized_positions, n_values) };
    for (dst, src) in optimized.iter_mut().zip(cartesian.iter()) {
        *dst = *src;
    }
    let report = match outcome {
        Ok(report) => report,
        Err(err) => return fail(&err),
    };
    if report.status != LinebStatus::Converged {
        let hint = session.failure_hint(&cs);
        out.optimizer_calls = as_i64(cs.callback.rows.load(std::sync::atomic::Ordering::Relaxed));
        set_last_error(&format!(
            "LI-NEB exhausted {} iterations: nudged force {} (tolerance {}), perpendicular force {} (tolerance {}){}",
            report.iteration,
            if endpoint_convergence {
                report.endpoint_max
            } else {
                report.opt_max
            },
            cfg.opt_tol,
            report.perp_max,
            cfg.perp_tol,
            hint
        ));
        return RGINSTANTON_STALLED;
    }
    let path = match session.path(&cs) {
        Ok(path) => path,
        Err(err) => return fail(&err),
    };
    for (dst, src) in optimized.iter_mut().zip(path.cartesian.iter()) {
        *dst = *src;
    }
    if let (Some(t), Some(measured)) = (turning, path.turning) {
        t.launch_image = as_i64(measured.launch_image);
        t.path_arc_length = measured.path_arc_length;
        t.return_arc = measured.return_arc;
        t.max_cartesian_displacement = measured.max_cartesian_displacement;
        t.energy_residual = measured.energy_residual;
        t.endpoint_energy_difference = measured.endpoint_energy_difference;
    }
    counts.seed = as_i64(path.calls.seed);
    counts.optimizer = as_i64(path.calls.steps());
    counts.preparation = as_i64(path.calls.preparation);
    counts.quadrature = as_i64(path.calls.quadrature());
    counts.dynamics = as_i64(path.calls.dynamics);
    set_energy_noise(path.energy_noise);
    out.action = path.action;
    out.half_period = path.half_period;
    out.half_period_dynamics = path.half_period_dynamics;
    out.temperature = path.temperature;
    out.temperature_dynamics = path.temperature_dynamics;
    out.optimizer_calls = as_i64(path.calls.optimizer);
    out.measure_calls = as_i64(path.calls.measure);
    out.dynamics_calls = as_i64(path.calls.dynamics);
    if beads_usize == 0 {
        out.log_rate_over_reactant = f64::NAN;
        out.rate_calls = 0;
        return RGINSTANTON_OK;
    }
    let relax = options & RELAX_RING != 0;
    let rate = if relax && interpolate {
        hqtst_rate_relaxed_interpolated_hessian(&cs, &path, beads_usize, image_hessian_step)
            .map(|(rate, observed)| (rate, Some(observed)))
    } else if relax {
        hqtst_rate_relaxed(&cs, &path, beads_usize).map(|(rate, observed)| (rate, Some(observed)))
    } else if interpolate {
        hqtst_rate_interpolated_hessian_observed(
            &cs,
            &path,
            beads_usize,
            image_hessian_step,
            orbit.is_some(),
        )
    } else if orbit.is_some() {
        hqtst_rate_with_orbit(&cs, &path, beads_usize)
            .map(|(rate, observed)| (rate, Some(observed)))
    } else {
        hqtst_rate(&cs, &path, beads_usize).map(|rate| (rate, None))
    };
    match rate {
        Ok((rate, observed)) => {
            if let (Some(o), Some(observed)) = (orbit, observed) {
                for (dst, values) in [
                    (o.positions, &observed.positions),
                    (o.gradients, &observed.gradients),
                ] {
                    if !dst.is_null() {
                        unsafe {
                            std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len())
                        };
                    }
                }
                o.max_abs_residual = observed.max_abs_residual;
                o.rms_residual = observed.rms_residual;
                o.max_bead = as_i64(observed.max_bead);
                o.max_coordinate = as_i64(observed.max_coordinate);
            }
            if let Some(d) = rate_diagnostics {
                d.curvature_evaluations = as_i64(rate.curvature_evaluations);
                d.bead_evaluations = as_i64(rate.bead_evaluations);
                d.image_hessian_step = rate.image_hessian_displacement.unwrap_or(f64::NAN);
            }
            set_rate_checks(Some(&rate));
            out.log_rate_over_reactant = rate.log_rate_over_reactant;
            out.rate_calls = as_i64(rate.evaluations);
            counts.rate = out.rate_calls;
            if let Some(value) = negative_modes {
                *value = as_i64(rate.negative_modes);
            }
            if let Some(value) = modes {
                *value = as_i64(rate.modes);
            }
            RGINSTANTON_OK
        }
        Err(err) => fail(&err),
    }
}

/// Evaluate the harmonic quantum TST rate on a converged band using externally
/// supplied Cartesian Hessians at `support_indices` (containing `0` and
/// `n_images - 1`). Each Hessian has the axes of its row in `positions`.
///
/// # Safety
/// All non-null pointers (`cfg`, `positions`, `atom_masses`, `support_indices`,
/// `hessians`, `out`, and optionally `negative_modes`/`modes`) must be valid
/// for reads/writes of their documented lengths for the duration of the call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rginstanton_lineb_rate_from_hessians(
    cfg: *const RginstantonLinebConfig,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atom_masses: *const f64,
    molecular: i32,
    energy: f64,
    beads: i64,
    n_supports: i64,
    support_indices: *const i64,
    hessians: *const f64,
    surface: Option<RginstantonSurfaceFn>,
    user: *mut c_void,
    options: u32,
    out: *mut RginstantonLinebResult,
    negative_modes: *mut i64,
    modes: *mut i64,
) -> i32 {
    clear_last_error();
    set_energy_noise(None);
    set_rate_checks(None);
    let mut neg_out = unsafe { negative_modes.as_mut() };
    let mut modes_out = unsafe { modes.as_mut() };
    if let Some(v) = neg_out.as_deref_mut() {
        *v = -1;
    }
    if let Some(v) = modes_out.as_deref_mut() {
        *v = -1;
    }
    if cfg.is_null()
        || positions.is_null()
        || atom_masses.is_null()
        || support_indices.is_null()
        || hessians.is_null()
    {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "required rate configuration, position, mass, support index or Hessian pointer is null",
        );
    }
    if out.is_null() {
        return reject(RGINSTANTON_NULL_REPORT, "LI result pointer is null");
    }
    let Some(f) = surface else {
        return reject(RGINSTANTON_NULL_SURFACE, "LI surface callback is null");
    };
    if n_images < 3 || n_atoms < 1 || beads < 2 || n_supports < 2 {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "rate from Hessians needs at least 3 images, 1 atom, 2 beads, and 2 supports",
        );
    }
    const INTERPOLATED_FORCE_CLOCK: u32 = 8;
    const BATCH_SURFACE: u32 = 32;
    if options & !(INTERPOLATED_FORCE_CLOCK | BATCH_SURFACE | RELAX_RING) != 0 {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "unsupported option flag for rginstanton_lineb_rate_from_hessians",
        );
    }
    let (Ok(n_img), Ok(n_at), Ok(n_beads), Ok(n_sup)) = (
        usize::try_from(n_images),
        usize::try_from(n_atoms),
        usize::try_from(beads),
        usize::try_from(n_supports),
    ) else {
        return reject(RGINSTANTON_SHAPE, "dimension exceeds addressable memory");
    };
    if n_sup > n_img {
        return reject(
            RGINSTANTON_INVALID_PARAMETER,
            "there cannot be more support indices than images",
        );
    }
    let Some(dof) = n_at.checked_mul(3) else {
        return reject(RGINSTANTON_SHAPE, "dof overflow");
    };
    if let Err(err) = check_interpolated_ring(n_beads, dof) {
        return fail(&err);
    }
    let Some(n_pos) = n_img.checked_mul(dof) else {
        return reject(RGINSTANTON_SHAPE, "positions overflow");
    };
    let Some(h_stride) = dof.checked_mul(dof) else {
        return reject(RGINSTANTON_SHAPE, "Hessian block overflow");
    };
    let Some(n_h) = n_sup.checked_mul(h_stride) else {
        return reject(RGINSTANTON_SHAPE, "Hessian buffer overflow");
    };
    if std::alloc::Layout::array::<f64>(n_pos.max(n_h)).is_err() {
        return reject(
            RGINSTANTON_SHAPE,
            "positions or Hessians exceed addressable memory",
        );
    }

    let cfg = unsafe { &*cfg };
    let pos_slice = unsafe { slice::from_raw_parts(positions, n_pos) };
    let mass_slice = unsafe { slice::from_raw_parts(atom_masses, n_at) };
    let sup_raw = unsafe { slice::from_raw_parts(support_indices, n_sup) };
    let h_slice = unsafe { slice::from_raw_parts(hessians, n_h) };
    let out = unsafe { &mut *out };
    *out = RginstantonLinebResult {
        action: f64::NAN,
        half_period: f64::NAN,
        half_period_dynamics: f64::NAN,
        temperature: f64::NAN,
        temperature_dynamics: f64::NAN,
        log_rate_over_reactant: f64::NAN,
        iterations: 0,
        optimizer_calls: 0,
        measure_calls: 0,
        dynamics_calls: 0,
        rate_calls: 0,
    };

    let mut sup_idx = Vec::with_capacity(n_sup);
    for &idx in sup_raw {
        let Ok(u) = usize::try_from(idx) else {
            return reject(
                RGINSTANTON_INVALID_PARAMETER,
                "support_indices must be non-negative",
            );
        };
        sup_idx.push(u);
    }
    let config = match config_from_c(cfg) {
        Ok(c) => c.with_interpolated_force_clock(options & INTERPOLATED_FORCE_CLOCK != 0),
        Err(status) => return status,
    };
    let masses = match masses_from_c(mass_slice, molecular) {
        Ok(m) => m,
        Err(status) => return status,
    };
    let cartesian = match Array2::from_shape_vec((n_img, dof), pos_slice.to_vec()) {
        Ok(a) => a,
        Err(_) => return RGINSTANTON_SHAPE,
    };
    let mut blocks = Vec::with_capacity(n_sup);
    for s in 0..n_sup {
        match Array2::from_shape_vec(
            (dof, dof),
            h_slice[s * h_stride..(s + 1) * h_stride].to_vec(),
        ) {
            Ok(b) => blocks.push(b),
            Err(_) => return RGINSTANTON_SHAPE,
        }
    }
    let cs = LinebSurface {
        callback: CSurface {
            f,
            user,
            n_atoms,
            n_images,
            per_image: false,
            climbing_request: false,
            rows: Default::default(),
        },
        batch: options & BATCH_SURFACE != 0,
    };
    let session = match LinebSession::new(config, masses, cartesian, energy) {
        Ok(s) => s,
        Err(err) => return fail(&err),
    };
    if let Err(err) = session.turn_hessians_onto_path(&sup_idx, &mut blocks) {
        return fail(&err);
    }
    let path = match session.path(&cs) {
        Ok(p) => p,
        Err(err) => return fail(&err),
    };
    set_energy_noise(path.energy_noise);
    out.action = path.action;
    out.half_period = path.half_period;
    out.half_period_dynamics = path.half_period_dynamics;
    out.temperature = path.temperature;
    out.temperature_dynamics = path.temperature_dynamics;
    out.measure_calls = as_i64(path.calls.measure);
    out.dynamics_calls = as_i64(path.calls.dynamics);

    let rate = if options & RELAX_RING != 0 {
        hqtst_rate_relaxed_from_support_hessians(&cs, &path, n_beads, &sup_idx, &blocks, None)
            .map(|(rate, _)| rate)
    } else {
        crate::lineb::hqtst_rate_from_support_hessians(&cs, &path, n_beads, &sup_idx, &blocks)
    };
    match rate {
        Ok(rate) => {
            set_rate_checks(Some(&rate));
            out.log_rate_over_reactant = rate.log_rate_over_reactant;
            out.rate_calls = as_i64(rate.evaluations);
            if let Some(v) = neg_out {
                *v = as_i64(rate.negative_modes);
            }
            if let Some(v) = modes_out {
                *v = as_i64(rate.modes);
            }
            RGINSTANTON_OK
        }
        Err(err) => fail(&err),
    }
}
