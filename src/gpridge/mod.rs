//! Fit the GPRidge atomic energy/gradient model for a proposed LI-NEB band.
use crate::{PointSurface, SaddleError};
use ndarray::{Array1, ArrayView1, ArrayView2};
use std::ffi::{CStr, c_char, c_void};
use std::sync::{
    Mutex,
    atomic::{AtomicI64, Ordering},
};

/// Native GPRidge hyperparameter settings. Missing values use library defaults.
#[derive(Debug, Default, Clone)]
pub struct SearchSettings {
    pub covariance_noise_variance: Option<f64>,
    pub jitter_variance: Option<f64>,
    pub prior_mean: Option<f64>,
    pub function_tolerance: Option<f64>,
    pub solution_tolerance: Option<f64>,
    pub max_iterations: Option<i32>,
    /// Upper bound on GP optimizer steps, distinct from training iterations.
    pub max_inner_iterations: Option<u32>,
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

unsafe extern "C" {
    fn rginstanton_gp_create(
        n: i32,
        numbers: *const i32,
        types: *const i32,
        frozen: *const i32,
        positions: *const f64,
        settings: *const f64,
        iterations: i32,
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
// The model is exclusively owned and all predictions hold its mutex.
unsafe impl Send for Handle {}
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { gpr_model_destroy(self.0) };
    }
}
pub(crate) struct Model {
    handle: Mutex<Handle>,
    pub predictions: AtomicI64,
    dof: i32,
}
impl Model {
    pub(crate) fn fit(
        z: &[i32],
        fixed: &[i32],
        fixed_positions: &[f64],
        coords: ArrayView2<f64>,
        samples: &[(f64, Array1<f64>)],
        settings: &SearchSettings,
    ) -> Result<Self, SaddleError> {
        let (rows, dof) = coords.dim();
        let (n, k, d) = (
            i32::try_from(z.len().saturating_add(fixed.len())),
            i32::try_from(rows),
            i32::try_from(dof),
        );
        let (Ok(n), Ok(k), Ok(d)) = (n, k, d) else {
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
        let x = coords.as_standard_layout();
        let x = x.as_slice().expect("contiguous band");
        let reference = [&x[..dof], fixed_positions].concat();
        let ptr = unsafe {
            rginstanton_gp_create(
                n,
                numbers.as_ptr(),
                types.as_ptr(),
                flags.as_ptr(),
                reference.as_ptr(),
                p.as_ptr(),
                settings.max_iterations.unwrap_or(0),
            )
        };
        if ptr.is_null() {
            return Err(native_error("initialization"));
        }
        let handle = Handle(ptr);
        let energies: Vec<_> = samples.iter().map(|(e, _)| *e).collect();
        let grads: Vec<_> = samples
            .iter()
            .flat_map(|(_, g)| g.iter().copied())
            .collect();
        if unsafe {
            gpr_model_train_checked(
                handle.0,
                x.as_ptr(),
                x.len(),
                energies.as_ptr(),
                rows,
                grads.as_ptr(),
                grads.len(),
                k,
                d,
            )
        } != 0
        {
            return Err(native_error("training"));
        }
        Ok(Self {
            handle: Mutex::new(handle),
            predictions: AtomicI64::new(0),
            dof: d,
        })
    }
}
impl PointSurface for Model {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x.len() != self.dof as usize {
            return Err(SaddleError::Shape(
                "GPRidge prediction dimension mismatch".into(),
            ));
        }
        let x = x.as_standard_layout();
        let x = x.as_slice().expect("contiguous geometry");
        let mut e = 0.;
        let mut g = Array1::zeros(x.len());
        let handle = self
            .handle
            .lock()
            .map_err(|_| SaddleError::Surface("GPRidge model lock poisoned".into()))?;
        self.predictions.fetch_add(1, Ordering::Relaxed);
        let status = unsafe {
            gpr_model_predict_checked(
                handle.0,
                x.as_ptr(),
                x.len(),
                &mut e,
                g.as_mut_ptr(),
                g.len(),
                self.dof,
            )
        };
        if status != 0 {
            return Err(native_error("prediction"));
        }
        if !e.is_finite() || !g.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("GPRidge prediction"));
        }
        Ok((e, g))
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
            Some(value) => Some(value.as_u64().and_then(|n|u32::try_from(n).ok()).ok_or_else(||SaddleError::Invalid("gpridge.bandExtensions.maxInnerIterations requires an unsigned count or conditionDriven".into()))?),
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
        }))
    }
}
