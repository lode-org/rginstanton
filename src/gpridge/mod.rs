//! Fit and update the `TheochemUI/gpridge` atomic energy/gradient model for
//! active-learning LI-NEB bands and curvature queries.
use crate::{PointSurface, SaddleError};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{
    Mutex,
    atomic::{AtomicI64, Ordering},
};

/// Native GPRidge hyperparameter and active-learning settings.
/// Missing values use library defaults.
#[derive(Debug, Default, Clone)]
pub struct SearchSettings {
    pub covariance_noise_variance: Option<f64>,
    pub jitter_variance: Option<f64>,
    pub prior_mean: Option<f64>,
    pub function_tolerance: Option<f64>,
    pub solution_tolerance: Option<f64>,
    pub max_iterations: Option<i32>,
    /// Upper bound on GP optimizer steps per outer pass, distinct from training iterations.
    pub max_inner_iterations: Option<u32>,
    /// Number of outer active-learning GP passes. `None` or `Some(1)` keeps the
    /// legacy single-pass warm-start proposal for backward compatibility.
    pub max_outer_iterations: Option<u32>,
    /// Selective OIE acquisition batch size per outer pass. `None` or `Some(0)`
    /// acquires the full band (AIE); `Some(k)` acquires only the `k` highest-
    /// uncertainty unverified images until the surrogate settles, then audits
    /// the full band on the physical surface.
    pub acquisition_batch: Option<usize>,
    /// Maximum number of nearest training geometries retained per refit
    /// (`None` or `Some(0)` keeps all observations).
    pub local_window: Option<usize>,
    /// When set to a positive threshold `z`, new rows whose energy and gradient
    /// residuals lie within `z` posterior standard deviations are appended at
    /// fixed hyperparameters via Cholesky block update (`gpr_model_append_fixed_checked`)
    /// before falling back to a cold hyperparameter refit.
    pub judged_append_sigmas: Option<f64>,
    /// Optional per-outer-pass band trust radius in mass-weighted coordinates.
    pub trust_radius: Option<f64>,
    /// Radius within which frozen reference atoms enter the `gpridge` pair kernel
    /// (`gpr_atoms_config_t::actdist_fro`). `None` uses the library default.
    pub active_frozen_radius: Option<f64>,
}

/// Optional quadratic prior `(x_ref, e_ref, g_ref, H_ref)` subtracted from
/// physical energies and gradients before GP training and restored on prediction.
#[derive(Debug, Clone)]
pub struct QuadraticPrior {
    pub reference: Array1<f64>,
    pub energy: f64,
    pub gradient: Array1<f64>,
    pub hessian: Array2<f64>,
}

impl QuadraticPrior {
    pub fn new(
        reference: Array1<f64>,
        energy: f64,
        gradient: Array1<f64>,
        hessian: Array2<f64>,
    ) -> Result<Self, SaddleError> {
        let dof = reference.len();
        if dof == 0
            || gradient.len() != dof
            || hessian.dim() != (dof, dof)
            || !energy.is_finite()
            || !reference.iter().all(|v| v.is_finite())
            || !gradient.iter().all(|v| v.is_finite())
            || !hessian.iter().all(|v| v.is_finite())
        {
            return Err(SaddleError::Invalid(
                "invalid quadratic prior dimensions or nonfinite values".into(),
            ));
        }
        let mut sym = Array2::zeros((dof, dof));
        for i in 0..dof {
            for j in 0..dof {
                sym[(i, j)] = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            }
        }
        Ok(Self {
            reference,
            energy,
            gradient,
            hessian: sym,
        })
    }

    pub fn eval(&self, x: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
        let dx = &x - &self.reference;
        let hdx = self.hessian.dot(&dx);
        let e = self.energy + self.gradient.dot(&dx) + 0.5 * dx.dot(&hdx);
        let g = &self.gradient + &hdx;
        (e, g)
    }
}

/// Geometry rows requested during a surrogate proposal, and band-level outcomes.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct SearchDiagnostics {
    pub training_evaluations: i64,
    pub training_rows: i64,
    pub audit_evaluations: i64,
    pub model_fits: i64,
    pub model_predictions: i64,
    pub proposal_iterations: i64,
    pub accepted_proposals: i64,
}

const GPR_ERR_UNSUPPORTED: i32 = -10;

unsafe extern "C" {
    fn rginstanton_gp_create(
        n: i32,
        numbers: *const i32,
        types: *const i32,
        frozen: *const i32,
        positions: *const f64,
        settings: *const f64,
        iterations: i32,
        prefer_cholesky: i32,
        active_frozen_radius: f64,
    ) -> *mut c_void;
    fn gpr_model_destroy(model: *mut c_void);
    fn gpr_model_train_checked(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        e: *const f64,
        ne: usize,
        g: *const f64,
        ng: usize,
        rows: i32,
        dof: i32,
    ) -> i32;
    fn gpr_model_predict_checked(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        e: *mut f64,
        g: *mut f64,
        ng: usize,
        dof: i32,
    ) -> i32;
    fn rginstanton_gp_append_fixed(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        e: *const f64,
        ne: usize,
        g: *const f64,
        ng: usize,
        n_new: i32,
        dof: i32,
    ) -> i32;
    fn rginstanton_gp_predict_batch(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        e: *mut f64,
        ne: usize,
        g: *mut f64,
        ng: usize,
        var_e: *mut f64,
        nve: usize,
        var_g: *mut f64,
        nvg: usize,
        n_queries: i32,
        dof: i32,
    ) -> i32;
    fn rginstanton_gp_posterior_variance_batch(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        var_e: *mut f64,
        nve: usize,
        var_g: *mut f64,
        nvg: usize,
        n_queries: i32,
        dof: i32,
    ) -> i32;
    fn rginstanton_gp_mean_hessian_batch(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        h: *mut f64,
        nh: usize,
        n_points: i32,
        dof: i32,
    ) -> i32;
    fn rginstanton_gp_hessian_trace_variance(
        model: *mut c_void,
        x: *const f64,
        nx: usize,
        a: *const f64,
        na: usize,
        var_out: *mut f64,
        n_var: usize,
        n_points: i32,
        dof: i32,
    ) -> i32;
    fn gpr_last_error() -> *const c_char;
}

fn native_error(operation: &str) -> SaddleError {
    let ptr = unsafe { gpr_last_error() };
    let detail = if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    };
    SaddleError::Surface(format!("GPRidge {operation} failed: {detail}"))
}

struct Handle(*mut c_void);
// The model is exclusively owned and all predictions/refits hold its mutex.
unsafe impl Send for Handle {}
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { gpr_model_destroy(self.0) };
    }
}

struct Archive {
    x: Vec<f64>,
    e: Vec<f64>,
    g: Vec<f64>,
    seen: HashSet<Vec<u64>>,
    held_rows: usize,
}

impl Archive {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            e: Vec::new(),
            g: Vec::new(),
            seen: HashSet::new(),
            held_rows: 0,
        }
    }

    fn len(&self) -> usize {
        self.e.len()
    }

    fn push_unique(&mut self, row: &[f64], energy: f64, grad: &[f64]) -> bool {
        let key: Vec<u64> = row.iter().map(|v| v.to_bits()).collect();
        if !self.seen.insert(key) {
            return false;
        }
        self.x.extend_from_slice(row);
        self.e.push(energy);
        self.g.extend_from_slice(grad);
        true
    }
}

/// Persistent `TheochemUI/gpridge` model supporting batched prediction,
/// posterior variance, fixed-hyperparameter Cholesky appends, bounded local
/// windows, and analytical mean Hessians / trace curvature variance.
pub struct Model {
    handle: Mutex<Handle>,
    archive: Mutex<Archive>,
    pub predictions: AtomicI64,
    dof: i32,
    prior: Option<QuadraticPrior>,
    local_window: Option<usize>,
    judged_append_sigmas: Option<f64>,
}

impl Model {
    pub fn fit(
        z: &[i32],
        fixed: &[i32],
        fixed_positions: &[f64],
        coords: ArrayView2<f64>,
        samples: &[(f64, Array1<f64>)],
        settings: &SearchSettings,
    ) -> Result<Self, SaddleError> {
        Self::fit_with_prior(z, fixed, fixed_positions, coords, samples, settings, None)
    }

    pub fn fit_with_prior(
        z: &[i32],
        fixed: &[i32],
        fixed_positions: &[f64],
        coords: ArrayView2<f64>,
        samples: &[(f64, Array1<f64>)],
        settings: &SearchSettings,
        prior: Option<QuadraticPrior>,
    ) -> Result<Self, SaddleError> {
        let (rows, dof) = coords.dim();
        let (n, d) = (
            i32::try_from(z.len().saturating_add(fixed.len())),
            i32::try_from(dof),
        );
        let (Ok(n), Ok(d)) = (n, d) else {
            return Err(SaddleError::Shape(
                "GPRidge band exceeds integer dimensions".into(),
            ));
        };
        if z.is_empty()
            || z.len().checked_mul(3) != Some(dof)
            || fixed.len().checked_mul(3) != Some(fixed_positions.len())
            || !fixed_positions.iter().all(|v| v.is_finite())
            || z.iter().chain(fixed.iter()).any(|i| !(1..=118).contains(i))
            || samples.len() != rows
            || rows == 0
            || samples
                .iter()
                .any(|(e, g)| !e.is_finite() || g.len() != dof || !g.iter().all(|f| f.is_finite()))
        {
            return Err(SaddleError::Invalid(
                "invalid GPRidge atomic data or gradient observations".into(),
            ));
        }
        if let Some(ref qp) = prior
            && qp.reference.len() != dof
        {
            return Err(SaddleError::Shape(
                "quadratic prior dimension does not match mobile coordinates".into(),
            ));
        }
        let numbers = [z, fixed].concat();
        let flags: Vec<i32> = (0..numbers.len())
            .map(|i| i32::from(i >= z.len()))
            .collect();
        let mut species = numbers.clone();
        species.sort();
        species.dedup();
        let types = numbers
            .iter()
            .map(|a| species.binary_search(a).expect("atom species is present") as i32)
            .collect::<Vec<_>>();
        let p = [
            settings.covariance_noise_variance,
            settings.jitter_variance,
            settings.prior_mean,
            settings.function_tolerance,
            settings.solution_tolerance,
        ]
        .map(|v| v.unwrap_or(f64::NAN));
        let x_std = coords.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous band");
        let reference = [&x_slice[..dof], fixed_positions].concat();
        let prefer_cholesky = i32::from(
            settings.judged_append_sigmas.is_some()
                || settings.max_outer_iterations.unwrap_or(1) > 1,
        );
        let ptr = unsafe {
            rginstanton_gp_create(
                n,
                numbers.as_ptr(),
                types.as_ptr(),
                flags.as_ptr(),
                reference.as_ptr(),
                p.as_ptr(),
                settings.max_iterations.unwrap_or(0),
                prefer_cholesky,
                settings.active_frozen_radius.unwrap_or(0.0),
            )
        };
        if ptr.is_null() {
            return Err(native_error("initialization"));
        }
        let handle = Handle(ptr);
        let mut archive = Archive::new();
        for (row, (energy, grad)) in coords.rows().into_iter().zip(samples.iter()) {
            let row_std = row.as_standard_layout();
            let r_slice = row_std.as_slice().expect("contiguous geometry");
            let (e_target, g_target) = match &prior {
                Some(qp) => {
                    let (eq, gq) = qp.eval(row);
                    (energy - eq, grad - &gq)
                }
                None => (*energy, grad.clone()),
            };
            let g_std = g_target.as_standard_layout();
            archive.push_unique(
                r_slice,
                e_target,
                g_std.as_slice().expect("contiguous grad"),
            );
        }
        let k = i32::try_from(archive.len())
            .map_err(|_| SaddleError::Shape("GPRidge row count exceeds i32".into()))?;
        if unsafe {
            gpr_model_train_checked(
                handle.0,
                archive.x.as_ptr(),
                archive.x.len(),
                archive.e.as_ptr(),
                archive.e.len(),
                archive.g.as_ptr(),
                archive.g.len(),
                k,
                d,
            )
        } != 0
        {
            return Err(native_error("training"));
        }
        archive.held_rows = archive.len();
        Ok(Self {
            handle: Mutex::new(handle),
            archive: Mutex::new(archive),
            predictions: AtomicI64::new(0),
            dof: d,
            prior,
            local_window: settings.local_window.filter(|&w| w > 0),
            judged_append_sigmas: settings
                .judged_append_sigmas
                .filter(|&s| s.is_finite() && s > 0.0),
        })
    }

    /// Number of unique training observations retained in this model's archive.
    pub fn archive_len(&self) -> usize {
        self.archive.lock().map(|a| a.len()).unwrap_or(0)
    }

    /// Add new physical observations and update the GP posterior.
    ///
    /// Returns `(added_rows, used_cold_refit)`. When `judged_append_sigmas` is
    /// configured and the archive fits inside `local_window`, rows whose
    /// residuals lie within `sigmas * std` of the live posterior are appended
    /// in place via `gpr_model_append_fixed_checked` (Cholesky block update);
    /// contradicted rows or windowed refits retrain cleanly on the selected
    /// rows nearest to `focus_band`.
    pub fn update_observations(
        &self,
        coords: ArrayView2<f64>,
        samples: &[(f64, Array1<f64>)],
        focus_band: Option<ArrayView2<f64>>,
    ) -> Result<(usize, bool), SaddleError> {
        let dof = self.dof as usize;
        if coords.ncols() != dof || coords.nrows() != samples.len() {
            return Err(SaddleError::Shape(
                "GPRidge update coordinate or sample dimension mismatch".into(),
            ));
        }
        let mut archive = self
            .archive
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge archive lock poisoned".into()))?;
        let before = archive.len();
        for (row, (energy, grad)) in coords.rows().into_iter().zip(samples.iter()) {
            if !energy.is_finite()
                || grad.len() != dof
                || !grad.iter().all(|v| v.is_finite())
                || !row.iter().all(|v| v.is_finite())
            {
                return Err(SaddleError::Invalid(
                    "GPRidge update received nonfinite observation".into(),
                ));
            }
            let row_std = row.as_standard_layout();
            let r_slice = row_std.as_slice().expect("contiguous geometry");
            let (e_target, g_target) = match &self.prior {
                Some(qp) => {
                    let (eq, gq) = qp.eval(row);
                    (energy - eq, grad - &gq)
                }
                None => (*energy, grad.clone()),
            };
            let g_std = g_target.as_standard_layout();
            archive.push_unique(
                r_slice,
                e_target,
                g_std.as_slice().expect("contiguous grad"),
            );
        }
        let added = archive.len() - before;
        if added == 0 {
            return Ok((0, false));
        }

        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;

        // Fast judged Cholesky append when archive fits in local_window and
        // the live posterior holds the prefix `0..before`.
        let within_window = self.local_window.is_none_or(|limit| archive.len() <= limit);
        if within_window
            && archive.held_rows == before
            && let Some(sigmas) = self.judged_append_sigmas
        {
            let x_new = &archive.x[before * dof..];
            let e_new = &archive.e[before..];
            let g_new = &archive.g[before * dof..];
            let n_new_i32 = i32::try_from(added)
                .map_err(|_| SaddleError::Shape("GPRidge append count exceeds i32".into()))?;
            let mut pred_e = vec![0.0; added];
            let mut pred_g = vec![0.0; added * dof];
            let mut var_e = vec![0.0; added];
            let mut var_g = vec![0.0; added * dof];
            let rc_judge = unsafe {
                rginstanton_gp_predict_batch(
                    handle.0,
                    x_new.as_ptr(),
                    x_new.len(),
                    pred_e.as_mut_ptr(),
                    pred_e.len(),
                    pred_g.as_mut_ptr(),
                    pred_g.len(),
                    var_e.as_mut_ptr(),
                    var_e.len(),
                    var_g.as_mut_ptr(),
                    var_g.len(),
                    n_new_i32,
                    self.dof,
                )
            };
            let explained = rc_judge == 0
                && (0..added).all(|i| {
                    let ve = var_e[i];
                    let ok_e = ve.is_finite()
                        && ve >= 0.0
                        && (e_new[i] - pred_e[i]).abs() <= sigmas * ve.sqrt();
                    let ok_g = (0..dof).all(|c| {
                        let vg = var_g[i * dof + c];
                        vg.is_finite()
                            && vg >= 0.0
                            && (g_new[i * dof + c] - pred_g[i * dof + c]).abs()
                                <= sigmas * vg.sqrt()
                    });
                    ok_e && ok_g
                });
            if explained {
                let rc_app = unsafe {
                    rginstanton_gp_append_fixed(
                        handle.0,
                        x_new.as_ptr(),
                        x_new.len(),
                        e_new.as_ptr(),
                        e_new.len(),
                        g_new.as_ptr(),
                        g_new.len(),
                        n_new_i32,
                        self.dof,
                    )
                };
                if rc_app == 0 {
                    archive.held_rows = archive.len();
                    return Ok((added, false));
                }
                if rc_app != GPR_ERR_UNSUPPORTED {
                    return Err(native_error("fixed append"));
                }
            }
        }

        // Cold refit: either on all rows or the `local_window` rows nearest to `focus_band`.
        let selected: Vec<usize> = match (self.local_window, focus_band) {
            (Some(limit), Some(focus)) if archive.len() > limit => {
                let mut dists: Vec<(f64, usize)> = (0..archive.len())
                    .map(|r| {
                        let xr = &archive.x[r * dof..(r + 1) * dof];
                        let mut best = f64::INFINITY;
                        for frow in focus.rows() {
                            let mut d2 = 0.0;
                            for (a, b) in xr.iter().zip(frow.iter()) {
                                let diff = a - b;
                                d2 += diff * diff;
                            }
                            best = best.min(d2);
                        }
                        (best, r)
                    })
                    .collect();
                dists.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                let mut idx: Vec<usize> = dists.into_iter().take(limit).map(|(_, r)| r).collect();
                idx.sort_unstable();
                idx
            }
            (Some(limit), None) if archive.len() > limit => {
                ((archive.len() - limit)..archive.len()).collect()
            }
            _ => (0..archive.len()).collect(),
        };

        let mut x_fit = Vec::with_capacity(selected.len() * dof);
        let mut e_fit = Vec::with_capacity(selected.len());
        let mut g_fit = Vec::with_capacity(selected.len() * dof);
        for &r in &selected {
            x_fit.extend_from_slice(&archive.x[r * dof..(r + 1) * dof]);
            e_fit.push(archive.e[r]);
            g_fit.extend_from_slice(&archive.g[r * dof..(r + 1) * dof]);
        }
        let k = i32::try_from(selected.len())
            .map_err(|_| SaddleError::Shape("GPRidge training rows exceed i32".into()))?;
        if unsafe {
            gpr_model_train_checked(
                handle.0,
                x_fit.as_ptr(),
                x_fit.len(),
                e_fit.as_ptr(),
                e_fit.len(),
                g_fit.as_ptr(),
                g_fit.len(),
                k,
                self.dof,
            )
        } != 0
        {
            archive.held_rows = 0;
            return Err(native_error("training"));
        }
        archive.held_rows = if selected.len() == archive.len() {
            archive.len()
        } else {
            0
        };
        Ok((added, true))
    }

    /// Posterior energy and gradient variances across `points` (`(n_queries, dof)`).
    pub fn predict_variance_batch(
        &self,
        points: ArrayView2<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
        let (n, dof) = points.dim();
        if dof != self.dof as usize {
            return Err(SaddleError::Shape(
                "GPRidge variance query dimension mismatch".into(),
            ));
        }
        if n == 0 {
            return Ok((Array1::zeros(0), Array2::zeros((0, dof))));
        }
        let n_i32 = i32::try_from(n)
            .map_err(|_| SaddleError::Shape("GPRidge variance query count exceeds i32".into()))?;
        let x_std = points.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous query matrix");
        let mut var_e = vec![0.0; n];
        let mut var_g = vec![0.0; n * dof];
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        let rc = unsafe {
            rginstanton_gp_posterior_variance_batch(
                handle.0,
                x_slice.as_ptr(),
                x_slice.len(),
                var_e.as_mut_ptr(),
                var_e.len(),
                var_g.as_mut_ptr(),
                var_g.len(),
                n_i32,
                self.dof,
            )
        };
        if rc != 0 {
            return Err(native_error("variance prediction"));
        }
        if !var_e.iter().all(|v| v.is_finite() && *v >= 0.0)
            || !var_g.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(SaddleError::NonFinite("GPRidge posterior variance"));
        }
        let vg = Array2::from_shape_vec((n, dof), var_g)
            .map_err(|_| SaddleError::Shape("GPRidge gradient variance shape".into()))?;
        Ok((Array1::from_vec(var_e), vg))
    }

    /// Batched posterior-mean Cartesian Hessians (plus optional quadratic prior).
    pub fn mean_hessian_batch(
        &self,
        points: ArrayView2<f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let (n, dof) = points.dim();
        if dof != self.dof as usize {
            return Err(SaddleError::Shape(
                "GPRidge Hessian query dimension mismatch".into(),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_i32 = i32::try_from(n)
            .map_err(|_| SaddleError::Shape("GPRidge Hessian point count exceeds i32".into()))?;
        let x_std = points.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous query matrix");
        let stride = dof * dof;
        let mut raw = vec![0.0; n * stride];
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        let rc = unsafe {
            rginstanton_gp_mean_hessian_batch(
                handle.0,
                x_slice.as_ptr(),
                x_slice.len(),
                raw.as_mut_ptr(),
                raw.len(),
                n_i32,
                self.dof,
            )
        };
        if rc != 0 {
            return Err(native_error("mean Hessian batch"));
        }
        if !raw.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("GPRidge mean Hessian"));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut block =
                Array2::from_shape_vec((dof, dof), raw[i * stride..(i + 1) * stride].to_vec())
                    .map_err(|_| SaddleError::Shape("GPRidge Hessian block shape".into()))?;
            if let Some(ref qp) = self.prior {
                block += &qp.hessian;
            }
            out.push(block);
        }
        Ok(out)
    }

    /// Analytical posterior variance `Var[tr(A_i dH(x_i))]` (ABI 1.20+).
    pub fn hessian_trace_variance(
        &self,
        points: ArrayView2<f64>,
        weights: &[Array2<f64>],
    ) -> Result<Array1<f64>, SaddleError> {
        let (n, dof) = points.dim();
        if dof != self.dof as usize || weights.len() != n {
            return Err(SaddleError::Shape(
                "GPRidge trace variance dimension mismatch".into(),
            ));
        }
        if n == 0 {
            return Ok(Array1::zeros(0));
        }
        let n_i32 = i32::try_from(n)
            .map_err(|_| SaddleError::Shape("GPRidge trace variance count exceeds i32".into()))?;
        let mut a_flat = Vec::with_capacity(n * dof * dof);
        for w in weights {
            if w.dim() != (dof, dof) || !w.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::Invalid(
                    "GPRidge trace variance weight matrix invalid".into(),
                ));
            }
            let w_std = w.as_standard_layout();
            a_flat.extend_from_slice(w_std.as_slice().expect("contiguous weight matrix"));
        }
        let x_std = points.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous query matrix");
        let mut out = vec![0.0; n];
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        let rc = unsafe {
            rginstanton_gp_hessian_trace_variance(
                handle.0,
                x_slice.as_ptr(),
                x_slice.len(),
                a_flat.as_ptr(),
                a_flat.len(),
                out.as_mut_ptr(),
                out.len(),
                n_i32,
                self.dof,
            )
        };
        if rc != 0 {
            return Err(native_error("Hessian trace variance"));
        }
        if !out.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(SaddleError::NonFinite("GPRidge Hessian trace variance"));
        }
        Ok(Array1::from_vec(out))
    }
}

impl PointSurface for Model {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x.len() != self.dof as usize {
            return Err(SaddleError::Shape(
                "GPRidge prediction dimension mismatch".into(),
            ));
        }
        let x_std = x.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous geometry");
        let mut e = 0.0;
        let mut g = Array1::zeros(x_slice.len());
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        self.predictions.fetch_add(1, Ordering::Relaxed);
        let status = unsafe {
            gpr_model_predict_checked(
                handle.0,
                x_slice.as_ptr(),
                x_slice.len(),
                &mut e,
                g.as_mut_ptr(),
                g.len(),
                self.dof,
            )
        };
        if status != 0 {
            return Err(native_error("prediction"));
        }
        if let Some(ref qp) = self.prior {
            let (eq, gq) = qp.eval(x);
            e += eq;
            g += &gq;
        }
        if !e.is_finite() || !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("GPRidge prediction"));
        }
        Ok((e, g))
    }

    fn eval_batch(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        let (n, dof) = points.dim();
        if dof != self.dof as usize {
            return Err(SaddleError::Shape(
                "GPRidge batch prediction dimension mismatch".into(),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_i32 = i32::try_from(n)
            .map_err(|_| SaddleError::Shape("GPRidge batch prediction count exceeds i32".into()))?;
        let x_std = points.as_standard_layout();
        let x_slice = x_std.as_slice().expect("contiguous batch matrix");
        let mut e_out = vec![0.0; n];
        let mut g_out = vec![0.0; n * dof];
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        self.predictions.fetch_add(n as i64, Ordering::Relaxed);
        let status = unsafe {
            rginstanton_gp_predict_batch(
                handle.0,
                x_slice.as_ptr(),
                x_slice.len(),
                e_out.as_mut_ptr(),
                e_out.len(),
                g_out.as_mut_ptr(),
                g_out.len(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                0,
                n_i32,
                self.dof,
            )
        };
        if status != 0 {
            return Err(native_error("batch prediction"));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut e = e_out[i];
            let mut g = Array1::from_vec(g_out[i * dof..(i + 1) * dof].to_vec());
            if let Some(ref qp) = self.prior {
                let (eq, gq) = qp.eval(points.row(i));
                e += eq;
                g += &gq;
            }
            if !e.is_finite() || !g.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("GPRidge batch prediction"));
            }
            out.push((e, g));
        }
        Ok(out)
    }
}

impl SearchSettings {
    pub(crate) fn from_fields(text: &str) -> Result<Option<Self>, SaddleError> {
        let fields: serde_json::Map<String, serde_json::Value> = serde_json::from_str(text)
            .map_err(|err| {
                SaddleError::Invalid(format!("invalid resolved configuration: {err}"))
            })?;
        match fields.get("lineb.searchModel") {
            None => return Ok(None),
            Some(value) if value.as_str() == Some("direct") => return Ok(None),
            Some(value) if value.as_str() == Some("gpridge") => (),
            Some(value) => {
                return Err(SaddleError::Invalid(format!(
                    "invalid lineb.searchModel {value}"
                )));
            }
        }
        let max_inner_iterations = match fields.get("gpridge.bandExtensions.maxInnerIterations") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) if value.as_str() == Some("conditionDriven") => None,
            Some(value) => Some(value.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
                SaddleError::Invalid(
                    "gpridge.bandExtensions.maxInnerIterations requires an unsigned count or conditionDriven"
                        .into(),
                )
            })?),
        };
        let max_outer_iterations = match fields.get("gpridge.bandExtensions.maxOuterIterations") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| {
                        SaddleError::Invalid(
                            "gpridge.bandExtensions.maxOuterIterations requires a positive integer"
                                .into(),
                        )
                    })?,
            ),
        };
        let acquisition_batch = match fields.get("gpridge.bandExtensions.acquisitionBatch") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        SaddleError::Invalid(
                            "gpridge.bandExtensions.acquisitionBatch requires an unsigned count"
                                .into(),
                        )
                    })?,
            ),
        };
        let local_window = match fields.get("gpridge.bandExtensions.localWindow") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        SaddleError::Invalid(
                            "gpridge.bandExtensions.localWindow requires an unsigned count".into(),
                        )
                    })?,
            ),
        };
        let opt_pos_f64 = |key: &str| -> Result<Option<f64>, SaddleError> {
            fields
                .get(key)
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_f64()
                        .filter(|x| x.is_finite() && *x > 0.0)
                        .ok_or_else(|| {
                            SaddleError::Invalid(format!(
                                "expected a positive finite number for {key}"
                            ))
                        })
                })
                .transpose()
        };
        let number = |name: &str| -> Result<Option<f64>, SaddleError> {
            let key = format!("surrogateGp.{name}");
            fields
                .get(&key)
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| SaddleError::Invalid(format!("expected a number for {key}")))
                })
                .transpose()
        };
        let max_iterations = fields
            .get("surrogateGp.maxIterations")
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_i64()
                    .and_then(|i| i32::try_from(i).ok())
                    .filter(|i| *i > 0)
                    .ok_or_else(|| SaddleError::Invalid("invalid surrogateGp.maxIterations".into()))
            })
            .transpose()?;
        Ok(Some(Self {
            covariance_noise_variance: number("covarianceNoiseVariance")?,
            jitter_variance: number("jitterVariance")?,
            prior_mean: number("priorMean")?,
            function_tolerance: number("functionTolerance")?,
            solution_tolerance: number("solutionTolerance")?,
            max_iterations,
            max_inner_iterations,
            max_outer_iterations,
            acquisition_batch,
            local_window,
            judged_append_sigmas: opt_pos_f64("gpridge.bandExtensions.judgedAppendSigmas")?,
            trust_radius: opt_pos_f64("gpridge.bandExtensions.trustRadius")?,
            active_frozen_radius: opt_pos_f64("gpridge.bandExtensions.activeFrozenRadius")?,
        }))
    }
}
