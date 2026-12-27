use super::status_of;
use crate::SaddleError;
use std::cell::{Cell, RefCell};
use std::ffi::{CString, c_char};
thread_local! {
    static ENERGY_NOISE: Cell<f64> = const { Cell::new(f64::NAN) };
    static FREE_MOLECULE: Cell<bool> = const { Cell::new(false) };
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

pub(super) fn set_free_molecule(free: bool) {
    FREE_MOLECULE.set(free);
}

/// 1 when the last LI-NEB call of this thread gave the rate of a free molecule
/// with `molecular` 0, which is wrong, and 0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_lineb_free_molecule() -> i32 {
    i32::from(FREE_MOLECULE.get())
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
