use super::status_of;
use crate::SaddleError;
use std::cell::RefCell;
use std::ffi::{CString, c_char};
thread_local! {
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

#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}
