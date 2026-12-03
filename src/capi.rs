//! Native callback and fixed-energy solver ABI.
use std::ffi::{c_char,c_void};
use ndarray::{Array1,Array2,ArrayView2};
use crate::{BandSurface, PointSurface, SaddleError};
mod stencil;
pub mod lineb;
pub use lineb::*;
pub const RGINSTANTON_ABI_MAJOR: u32 = 1;
pub const RGINSTANTON_ABI_MINOR: u32 = 0;
pub const RGINSTANTON_REQ_ONE_IMAGE: u64 = 1;
pub const RGINSTANTON_REQ_CLIMBING_IMAGE: u64 = 2;
pub const RGINSTANTON_OK: i32 = 0;
/// A required non-band session pointer was null.
pub const RGINSTANTON_NULL_SESSION: i32 = -1;
/// A required band session pointer was null.
pub const RGINSTANTON_NULL_BAND: i32 = -2;
/// A required surface callback was null.
pub const RGINSTANTON_NULL_SURFACE: i32 = -3;
/// A required report output pointer was null.
pub const RGINSTANTON_NULL_REPORT: i32 = -4;
/// Array dimensions or geometry sizes are incompatible.
pub const RGINSTANTON_SHAPE: i32 = -5;
/// The host surface callback failed or returned an invalid result.
pub const RGINSTANTON_SURFACE_FAILED: i32 = -6;
/// An input or computed quantity was NaN or infinite.
pub const RGINSTANTON_NON_FINITE: i32 = -7;
/// The optimizer could not produce a valid step.
pub const RGINSTANTON_SOLVER: i32 = -8;
/// A wire struct's ABI major is not supported by this library.
pub const RGINSTANTON_ABI_MISMATCH: i32 = -9;
/// Memory allocation failed.
pub const RGINSTANTON_ALLOC: i32 = -10;
/// A pointer, enum ordinal, or scalar parameter is invalid.
pub const RGINSTANTON_INVALID_PARAMETER: i32 = -11;
/// No cached band evaluation exists at the current positions.
pub const RGINSTANTON_NO_EVALUATION: i32 = -12;
/// A solver left the state unchanged above the force tolerance.
pub const RGINSTANTON_STALLED: i32 = -13;
/// The constrained-ensemble tail still drifts after equilibration.
pub const RGINSTANTON_NOT_EQUILIBRATED: i32 = -14;
/// The constrained-ensemble tail has too few effective samples.
pub const RGINSTANTON_INSUFFICIENT_EFFECTIVE_SAMPLES: i32 = -15;
/// A geodesic interpolation used all of its sweeps with an image still moving.
pub const RGINSTANTON_NOT_CONVERGED: i32 = -16;
/// A solution-landscape search met `max_nodes` or `max_evaluations`.
/// The report carries the counts; the pathway is not returned.
pub const RGINSTANTON_LANDSCAPE_BOUND: i32 = -17;

#[repr(C)]
#[derive(Clone, Copy)]
/// The RginstantonVersion.
pub struct RginstantonVersion {
    /// The major.
    pub major: u32,
    /// The minor.
    pub minor: u32,
}

#[repr(C)]
/// Borrowed input and output buffers for one host surface callback.
///
/// Every pointer is valid only for the duration of the callback. The host
/// reads `positions` and fills every entry of `energies` and `gradients`.
pub struct RginstantonSurfaceRequest {
    /// ABI version this value was built against.
    pub version: RginstantonVersion,
    /// [`RGINSTANTON_REQ_ONE_IMAGE`] and
    /// [`RGINSTANTON_REQ_CLIMBING_IMAGE`], or zero.
    pub flags: u64,
    /// Number of images, endpoints included.
    pub n_images: i64,
    /// Number of atoms in one image.
    pub n_atoms: i64,
    /// Borrowed positions, `n_images` rows of `3 * n_atoms`, row-major.
    pub positions: *const f64,
    /// Borrowed output of `n_images` energies, written by the host.
    pub energies: *mut f64,
    /// Borrowed output of `n_images * 3 * n_atoms` energy-gradient
    /// entries, in the same row-major order as `positions`.
    pub gradients: *mut f64,
    /// Band index of a one-image request, or -1 for a batched request.
    ///
    /// A batched climbing-image request from ABI minor 23 is the exception:
    /// it has `n_images == 1` and carries the climbing image's band index.
    pub image: i64,
}

/// The RginstantonSurfaceFn.
pub type RginstantonSurfaceFn = extern "C" fn(*mut c_void, *mut RginstantonSurfaceRequest) -> i32;
struct CSurface {
    f: RginstantonSurfaceFn,
    user: *mut c_void,
    n_atoms: i64,
    /// Length of the band (1 for a min-mode session). Maps the rows of
    /// an interior-only evaluation back to band image indices.
    n_images: i64,
    per_image: bool,
    /// Mark the refinement's requests with `RGINSTANTON_REQ_CLIMBING_IMAGE`.
    climbing_request: bool,
    rows: std::sync::atomic::AtomicUsize,
}

// The C host is responsible for its own thread safety; the sessions
// call the surface only from the thread that called step.
unsafe impl Sync for CSurface {}
unsafe impl Send for CSurface {}
impl CSurface {
    fn evaluation_rows_checked(&self) -> Option<i32> {
        i32::try_from(self.rows.load(std::sync::atomic::Ordering::Relaxed)).ok()
    }

    /// One geometry, with no per-image or climbing request flags.
    fn point(f: RginstantonSurfaceFn, user: *mut c_void, n_atoms: i64) -> Self {
        Self {
            f,
            user,
            n_atoms,
            n_images: 1,
            per_image: false,
            climbing_request: false,
            rows: Default::default(),
        }
    }

    fn evaluation_rows(&self) -> i32 {
        i32::try_from(self.rows.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(i32::MAX)
    }

    fn call(
        &self,
        n_images: i64,
        image: i64,
        positions: &[f64],
        energies: &mut [f64],
        gradients: &mut [f64],
    ) -> Result<(), SaddleError> {
        let flags = if image >= 0 {
            RGINSTANTON_REQ_ONE_IMAGE
        } else {
            0
        };
        self.request(flags, n_images, image, positions, energies, gradients)
    }

    fn request(
        &self,
        flags: u64,
        n_images: i64,
        image: i64,
        positions: &[f64],
        energies: &mut [f64],
        gradients: &mut [f64],
    ) -> Result<(), SaddleError> {
        let mut req = RginstantonSurfaceRequest {
            version: RginstantonVersion {
                major: RGINSTANTON_ABI_MAJOR,
                minor: RGINSTANTON_ABI_MINOR,
            },
            flags,
            n_images,
            n_atoms: self.n_atoms,
            positions: positions.as_ptr(),
            energies: energies.as_mut_ptr(),
            gradients: gradients.as_mut_ptr(),
            image,
        };
        self.rows
            .fetch_add(energies.len(), std::sync::atomic::Ordering::Relaxed);
        let rc = (self.f)(self.user, &mut req);
        if rc != 0 {
            return Err(SaddleError::Surface(format!("host callback rc={rc}")));
        }
        Ok(())
    }
}

impl BandSurface for CSurface {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_rows = positions.nrows() as i64;
        let dof = gradients.ncols();
        // Row r is band image r on a whole-band evaluation and image
        // r + 1 on an interior-only one (see BandSurface).
        let first_image: i64 = if n_rows == self.n_images { 0 } else { 1 };
        if self.per_image {
            for i in 0..positions.nrows() {
                let flat: Vec<f64> = positions.row(i).iter().copied().collect();
                let mut e = [0.0];
                let mut g = vec![0.0; dof];
                self.call(self.n_images, first_image + i as i64, &flat, &mut e, &mut g)?;
                energies[i] = e[0];
                for c in 0..dof {
                    gradients[(i, c)] = g[c];
                }
            }
            return Ok(());
        }
        // Batched: n_images in the request counts the rows carried.
        let flat: Vec<f64> = positions.iter().copied().collect();
        let mut e = vec![0.0; energies.len()];
        let mut g = vec![0.0; gradients.len()];
        self.call(n_rows, -1, &flat, &mut e, &mut g)?;
        for (i, v) in e.iter().enumerate() {
            energies[i] = *v;
        }
        let dof = gradients.ncols();
        for i in 0..gradients.nrows() {
            for c in 0..dof {
                gradients[(i, c)] = g[i * dof + c];
            }
        }
        Ok(())
    }

    fn eval_image(
        &self,
        image: usize,
        position: ndarray::ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        let flat: Vec<f64> = position.iter().copied().collect();
        let mut e = [0.0];
        let mut g = vec![0.0; flat.len()];
        let image = image as i64;
        match (self.per_image, self.climbing_request) {
            (true, false) => self.call(self.n_images, image, &flat, &mut e, &mut g)?,
            (false, false) => self.call(1, -1, &flat, &mut e, &mut g)?,
            (true, true) => self.request(
                RGINSTANTON_REQ_ONE_IMAGE | RGINSTANTON_REQ_CLIMBING_IMAGE,
                self.n_images,
                image,
                &flat,
                &mut e,
                &mut g,
            )?,
            (false, true) => {
                self.request(RGINSTANTON_REQ_CLIMBING_IMAGE, 1, image, &flat, &mut e, &mut g)?
            }
        }
        Ok((e[0], Array1::from(g)))
    }

    fn eval_indexed(
        &self,
        image: usize,
        position: ndarray::ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        let flat: Vec<f64> = position.iter().copied().collect();
        let mut e = [0.0];
        let mut g = vec![0.0; flat.len()];
        let image = image as i64;
        // One interior image, named by its band index. Not the
        // climbing-image request: a dynamic step refreshes whichever
        // image the spring pulled back over the threshold. n_images
        // stays the band length, as RGINSTANTON_REQ_ONE_IMAGE requires;
        // the buffers hold the one image.
        self.request(
            RGINSTANTON_REQ_ONE_IMAGE,
            self.n_images,
            image,
            &flat,
            &mut e,
            &mut g,
        )?;
        Ok((e[0], Array1::from(g)))
    }
}

impl PointSurface for CSurface {
    fn eval(&self, x: ndarray::ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let flat: Vec<f64> = x.iter().copied().collect();
        let mut e = vec![0.0; 1];
        let mut g = vec![0.0; flat.len()];
        self.call(1, -1, &flat, &mut e, &mut g)?;
        Ok((e[0], Array1::from(g)))
    }
}

/// The RginstantonBand.
pub struct RginstantonBand {
    session: BandSession,
    n_images: i64,
    n_atoms: i64,
    per_image: bool,
    climbing_request: bool,
pub(crate) fn status_of(err: &SaddleError) -> i32 {
    match err {
        SaddleError::Shape(_) => RGINSTANTON_SHAPE,
        SaddleError::Surface(_) => RGINSTANTON_SURFACE_FAILED,
        SaddleError::NonFinite(_) => RGINSTANTON_NON_FINITE,
        SaddleError::Solver(_) | SaddleError::Singular(_) => RGINSTANTON_SOLVER,
        SaddleError::Invalid(_) => RGINSTANTON_INVALID_PARAMETER,
        SaddleError::ArtIndexOneLost { .. } => RGINSTANTON_SOLVER,
        SaddleError::Stalled(_) => RGINSTANTON_STALLED,
        SaddleError::NotEquilibrated { .. } => RGINSTANTON_NOT_EQUILIBRATED,
        SaddleError::InsufficientEffectiveSamples { .. } => RGINSTANTON_INSUFFICIENT_EFFECTIVE_SAMPLES,
        SaddleError::LandscapeBound { .. } => RGINSTANTON_LANDSCAPE_BOUND,
    }
}


#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_abi_version() -> i32 {
    ((RGINSTANTON_ABI_MAJOR << 16) | RGINSTANTON_ABI_MINOR) as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn rginstanton_status_name(status: i32) -> *const c_char {
    let s: &'static str = match status {
        RGINSTANTON_OK => "OK\0",
        RGINSTANTON_NULL_SESSION => "NULL_SESSION\0",
        RGINSTANTON_NULL_BAND => "NULL_BAND\0",
        RGINSTANTON_NULL_SURFACE => "NULL_SURFACE\0",
        RGINSTANTON_NULL_REPORT => "NULL_REPORT\0",
        RGINSTANTON_SHAPE => "SHAPE\0",
        RGINSTANTON_SURFACE_FAILED => "SURFACE_FAILED\0",
        RGINSTANTON_NON_FINITE => "NON_FINITE\0",
        RGINSTANTON_SOLVER => "SOLVER\0",
        RGINSTANTON_ABI_MISMATCH => "ABI_MISMATCH\0",
        RGINSTANTON_ALLOC => "ALLOC\0",
        RGINSTANTON_INVALID_PARAMETER => "INVALID_PARAMETER\0",
        RGINSTANTON_NO_EVALUATION => "NO_EVALUATION\0",
        RGINSTANTON_STALLED => "STALLED\0",
        RGINSTANTON_NOT_EQUILIBRATED => "NOT_EQUILIBRATED\0",
        RGINSTANTON_INSUFFICIENT_EFFECTIVE_SAMPLES => "INSUFFICIENT_EFFECTIVE_SAMPLES\0",
        RGINSTANTON_NOT_CONVERGED => "NOT_CONVERGED\0",
        RGINSTANTON_LANDSCAPE_BOUND => "LANDSCAPE_BOUND\0",
        _ => "UNKNOWN\0",
    };
    s.as_ptr() as *const c_char
}
