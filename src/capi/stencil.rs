use super::status_of;
use crate::SaddleError;
use crate::lineb::{HqtstRate, RingRelaxation};
use std::cell::{Cell, RefCell};
use std::ffi::{CString, c_char};
thread_local! {
    static ENERGY_NOISE: Cell<f64> = const { Cell::new(f64::NAN) };
    static FREE_MOLECULE: Cell<bool> = const { Cell::new(false) };
    static PATH_ERROR_IS_LOWER_LIMIT: Cell<bool> = const { Cell::new(false) };
    static FREE_MOTIONS: Cell<i32> = const { Cell::new(0) };
    static LOG_RATE_PATH_ERROR: Cell<f64> = const { Cell::new(f64::NAN) };
    static LOG_RATE_HESSIAN_ERROR: Cell<f64> = const { Cell::new(f64::NAN) };
    static LOG_RATE_REPLICA_ERROR: Cell<f64> = const { Cell::new(f64::NAN) };
    static LOG_RATE_NOISE_SHIFT: Cell<f64> = const { Cell::new(f64::NAN) };
    static RING_RELAXED: Cell<i32> = const { Cell::new(0) };
    static RING_KEPT: RefCell<CString> = RefCell::new(c_string(""));
    static FREE_MOTION_NAMES: RefCell<CString> = RefCell::new(c_string(""));
    static LAST_ERROR: RefCell<CString> = RefCell::new(c_string(""));
}

fn c_string(text: &str) -> CString {
    let bytes: Vec<u8> = text.bytes().filter(|byte| *byte != 0).collect();
    // The filter removed every interior nul.
    unsafe { CString::from_vec_unchecked(bytes) }
}

pub(super) fn set_last_error(text: &str) {
    let owned = c_string(text);
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = owned;
    });
}

pub(super) fn clear_last_error() {
    set_last_error("");
}

pub(super) fn fail(err: &SaddleError) -> i32 {
    set_last_error(&err.to_string());
    status_of(err)
}

pub(super) fn set_energy_noise(noise: Option<f64>) {
    ENERGY_NOISE.set(noise.unwrap_or(f64::NAN));
}

pub(super) fn set_rate_checks(rate: Option<&HqtstRate>) {
    let path_error = rate.and_then(|rate| rate.log_rate_path_error);
    LOG_RATE_PATH_ERROR.set(path_error.unwrap_or(f64::NAN));
    let hessian_error = rate.and_then(|rate| rate.log_rate_hessian_error);
    LOG_RATE_HESSIAN_ERROR.set(hessian_error.unwrap_or(f64::NAN));
    let replica_error = rate.and_then(|rate| rate.log_rate_replica_error);
    LOG_RATE_REPLICA_ERROR.set(replica_error.unwrap_or(f64::NAN));
    LOG_RATE_NOISE_SHIFT.set(rate.map_or(f64::NAN, |rate| rate.log_rate_noise_shift));
    PATH_ERROR_IS_LOWER_LIMIT.set(rate.is_some_and(|rate| rate.path_error_is_lower_limit));
    let (relaxed, kept) = match rate.and_then(|rate| rate.relaxation.as_ref()) {
        None => (0, ""),
        Some(RingRelaxation::Relaxed { .. }) => (1, ""),
        Some(RingRelaxation::Kept(reason)) => (-1, reason.as_str()),
    };
    RING_RELAXED.set(relaxed);
    RING_KEPT.set(c_string(kept));
    FREE_MOLECULE.set(rate.is_some_and(|rate| rate.free_molecule));
    // Six at most.
    FREE_MOTIONS.set(rate.map_or(0, |rate| rate.free_motions.count as i32));
    let names = rate.map(|rate| rate.free_motions.to_string());
    FREE_MOTION_NAMES.set(c_string(&names.unwrap_or_default()));
}

/// 1 when the last LI-NEB call of this thread gave the rate of a free molecule
/// with `molecular` 0, which is wrong, and 0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_free_molecule() -> i32 {
    i32::from(FREE_MOLECULE.get())
}

/// How many motions of the whole molecule, of six, left the energy as it was in
/// the last LI-NEB call of this thread that gave a rate with `molecular` 0.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_free_motions() -> i32 {
    FREE_MOTIONS.get()
}

/// These motions in words. Empty when there are none or when noise in the
/// forces hides their directions. Valid until the next LI-NEB call of this
/// thread.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_free_motion_names() -> *const c_char {
    FREE_MOTION_NAMES.with(|slot| slot.borrow().as_ptr())
}

/// Estimate of how far the log rate of the last LI-NEB call of this thread is
/// off because its band is not the orbit of its temperature or its Hessians have
/// an error. Infinite where the band is too far from it to tell, NaN without one.
/// A small value does not prove the rate right: see [`crate::HqtstRate::log_rate_path_error`].
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_log_rate_path_error() -> f64 {
    LOG_RATE_PATH_ERROR.get()
}

/// The part of that estimate that comes from the Hessians. NaN without one: see
/// [`crate::HqtstRate::log_rate_hessian_error`].
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_log_rate_hessian_error() -> f64 {
    LOG_RATE_HESSIAN_ERROR.get()
}

/// The part of that estimate that comes from the number of replicas. NaN without
/// one: see [`crate::HqtstRate::log_rate_replica_error`].
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_log_rate_replica_error() -> f64 {
    LOG_RATE_REPLICA_ERROR.get()
}

/// What the log rate of the last LI-NEB call of this thread lost because noise in
/// the Hessians raises it on average. NaN without a rate: see
/// [`crate::HqtstRate::log_rate_noise_shift`].
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_log_rate_noise_shift() -> f64 {
    LOG_RATE_NOISE_SHIFT.get()
}

/// 1 when that estimate leaves something out, because the change of the prefactor
/// or the error of a long step of the Hessians could not be told, and 0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_path_error_is_lower_limit() -> i32 {
    i32::from(PATH_ERROR_IS_LOWER_LIMIT.get())
}

/// What the option `RGINSTANTON_LINEB_RELAX_RING` did in the last LI-NEB call of
/// this thread: 1 when its rate is that of the relaxed ring, -1 when the ring did
/// not relax and the rate is that of the band, and 0 without the option or a rate.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_ring_relaxed() -> i32 {
    RING_RELAXED.get()
}

/// Why the ring did not relax, or an empty text. Valid until the next LI-NEB call
/// of this thread.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_ring_kept_reason() -> *const c_char {
    RING_KEPT.with(|slot| slot.borrow().as_ptr())
}

/// Standard deviation of the noise in the energies that decided how finely the
/// last LI-NEB call of this thread measured its half period, or NaN when that
/// call met none or did not measure a path.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_energy_noise() -> f64 {
    ENERGY_NOISE.get()
}

#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}
