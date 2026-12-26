//! Hessians that a caller hands to the C interface.

#[path = "common/molecule.rs"]
mod molecule;

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::null_mut;
use std::slice;

use molecule::{Molecule, moved};
use ndarray::{Array1, Array2, ArrayView1};
use rginstanton::capi::{
    RGINSTANTON_OK, RginstantonSurfaceRequest, rginstanton_lineb_config_default,
    rginstanton_lineb_rate_from_hessians,
};
use rginstanton::{LinebConfig, LinebSession, LinebStatus, Masses, PathSurface, PointSurface};

const SURFACE: Molecule = Molecule { mixed: 0.0 };
const ENERGY: f64 = 0.02;

extern "C" fn surface(_: *mut c_void, request: *mut RginstantonSurfaceRequest) -> i32 {
    let request = unsafe { &mut *request };
    for image in 0..request.n_images as usize {
        let x = unsafe { slice::from_raw_parts(request.positions.add(9 * image), 9) };
        let (energy, gradient) = SURFACE.eval(ArrayView1::from(x)).unwrap();
        unsafe {
            *request.energies.add(image) = energy;
            slice::from_raw_parts_mut(request.gradients.add(9 * image), 9)
                .copy_from_slice(gradient.as_slice().unwrap());
        }
    }
    0
}

/// The logarithm of the rate and the number of negative modes, with the exact
/// Hessians at the images of `band`.
fn rate(band: &Array2<f64>, molecular: i32) -> (f64, i64) {
    let masses = Molecule::masses();
    let supports: Vec<i64> = (0..band.nrows() as i64).collect();
    let hessians: Vec<f64> = SURFACE
        .search_hessians(band.view())
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
    let mut config = MaybeUninit::uninit();
    let mut out = MaybeUninit::uninit();
    let mut negative = -1;
    unsafe {
        let status = rginstanton_lineb_config_default(1e-4, 1e-4, config.as_mut_ptr());
        assert_eq!(status, RGINSTANTON_OK);
        let status = rginstanton_lineb_rate_from_hessians(
            config.as_ptr(),
            supports.len() as i64,
            3,
            band.as_ptr(),
            masses.as_ptr(),
            molecular,
            ENERGY,
            32,
            supports.len() as i64,
            supports.as_ptr(),
            hessians.as_ptr(),
            Some(surface),
            null_mut(),
            0,
            out.as_mut_ptr(),
            &mut negative,
            null_mut(),
        );
        assert_eq!(status, RGINSTANTON_OK);
        (out.assume_init().log_rate_over_reactant, negative)
    }
}

/// Every image of a molecule may have its own place and orientation, and the
/// Hessian of an image has the axes of that image.
#[test]
fn a_rate_does_not_depend_on_the_orientation_of_each_image() {
    let images = 9;
    let seed: Array1<f64> = (0..images)
        .flat_map(|i| Molecule::place(Molecule::at(0.1 + 0.11 * i as f64)))
        .collect();
    let seed = seed.into_shape_with_order((images, 9)).unwrap();
    for (molecular, adjacent) in [(1, false), (2, true)] {
        let masses = Masses::molecule(Molecule::masses().as_slice().unwrap())
            .unwrap()
            .with_adjacent_alignment(adjacent);
        let config = LinebConfig::new(1e-4, 1e-4);
        let mut session =
            LinebSession::from_seed(&SURFACE, config, masses, seed.clone(), ENERGY).unwrap();
        let report = session.run(&SURFACE, 20_000).unwrap();
        assert_eq!(report.status, LinebStatus::Converged);
        let band = session.path(&SURFACE).unwrap().cartesian;

        let mut turned = band.clone();
        for (i, mut image) in turned.rows_mut().into_iter().enumerate() {
            let t = i as f64;
            let place = moved(
                image.view(),
                [0.3 * t, 1.0 - 0.4 * t, 0.2 * t],
                [t, -t, 2.0],
            );
            image.assign(&place);
        }

        let (expected, negative) = rate(&band, molecular);
        let (found, turned_negative) = rate(&turned, molecular);
        assert_eq!((negative, turned_negative), (1, 1));
        assert!((found - expected).abs() < 1e-8, "{found} {expected}");
    }
}
