//! Molecules that turn far along the band. The expected actions minimize the
//! action without rotation over the internal coordinates of the molecule.

use ndarray::{Array1, Array2, ArrayView1, array, s};
use rginstanton::{
    LinebConfig, LinebPath, LinebSession, LinebStatus, Masses, PointSurface, SaddleError,
};

const DALTON: f64 = 1822.888;

/// An atom of mass 1 swings from one end of a diatomic to the other over a
/// barrier in the angle.
struct Swing;

impl Swing {
    const BARRIER: f64 = 0.05;
    const ENERGY: f64 = 0.2 * Self::BARRIER;
    const ATOMS: [f64; 3] = [12.0 * DALTON, 14.0 * DALTON, 1.008 * DALTON];
    /// The least action at `ENERGY`.
    const ACTION: f64 = 45.38555;

    fn seed(images: usize) -> Array2<f64> {
        let mut seed = Array2::zeros((images, 9));
        for (i, mut row) in seed.rows_mut().into_iter().enumerate() {
            let t = 0.1 + (std::f64::consts::PI - 0.2) * i as f64 / (images - 1) as f64;
            row.assign(&array![
                -1.1,
                0.,
                0.,
                1.1,
                0.,
                0.,
                2.6 * t.cos(),
                2.6 * t.sin(),
                0.
            ]);
        }
        seed
    }
}

impl PointSurface for Swing {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (a, b) = (12.0 / 26.0, 14.0 / 26.0);
        let bond = &x.slice(s![3..6]) - &x.slice(s![..3]);
        let arm = &x.slice(s![6..9]) - &(a * &x.slice(s![..3])) - b * &x.slice(s![3..6]);
        let (r, q) = (bond.dot(&bond).sqrt(), arm.dot(&arm).sqrt());
        let c = bond.dot(&arm) / (r * q);
        let energy =
            0.5 * (r - 2.2).powi(2) + 0.2 * (q - 2.6).powi(2) + Self::BARRIER * (1.0 - c * c);
        let turn = -2.0 * Self::BARRIER * c;
        let along_bond = &bond * ((r - 2.2) / r - turn * c / (r * r)) + &arm * (turn / (r * q));
        let along_arm =
            &arm * (0.4 * (q - 2.6) / q - turn * c / (q * q)) + &bond * (turn / (r * q));
        let mut gradient = Array1::zeros(9);
        gradient
            .slice_mut(s![..3])
            .assign(&(-&along_bond - a * &along_arm));
        gradient
            .slice_mut(s![3..6])
            .assign(&(&along_bond - b * &along_arm));
        gradient.slice_mut(s![6..9]).assign(&along_arm);
        Ok((energy, gradient))
    }
}

/// Two rotors on one axis. The band turns one of them once around relative to
/// the other, from a minimum to the same minimum.
struct Rotors([f64; 4]);

impl Rotors {
    const BARRIER: f64 = 0.02;
    const ENERGY: f64 = 0.3 * Self::BARRIER;

    fn seed(&self, images: usize) -> Array2<f64> {
        let [a, b, c, d] = self.0;
        let mut seed = Array2::zeros((images, 12));
        for (i, mut row) in seed.rows_mut().into_iter().enumerate() {
            let t = 0.1 + (std::f64::consts::TAU - 0.2) * i as f64 / (images - 1) as f64;
            let (x, y) = (2.0 * t.cos(), 2.0 * t.sin());
            row.assign(&array![
                -2.0 * b / (a + b),
                0.,
                0.,
                2.0 * a / (a + b),
                0.,
                0.,
                -x * d / (c + d),
                -y * d / (c + d),
                3.,
                x * c / (c + d),
                y * c / (c + d),
                3.
            ]);
        }
        seed
    }
}

impl PointSurface for Rotors {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let k = 0.3;
        let [a, b, c, d] = self.0;
        let atom = |i: usize| x.slice(s![3 * i..3 * i + 3]);
        let u = &atom(1) - &atom(0);
        let v = &atom(3) - &atom(2);
        let axis =
            (c * &atom(2) + d * &atom(3)) / (c + d) - (a * &atom(0) + b * &atom(1)) / (a + b);
        let (ru, rv, h) = (u.dot(&u).sqrt(), v.dot(&v).sqrt(), axis.dot(&axis).sqrt());
        let cos = u.dot(&v) / (ru * rv);
        let (pu, pv) = (u.dot(&axis), v.dot(&axis));
        let energy = 0.5 * Self::BARRIER * (1.0 - cos)
            + 0.5 * k * ((ru - 2.0).powi(2) + (rv - 2.0).powi(2) + (h - 3.0).powi(2))
            + 0.05 * (pu * pu + pv * pv);
        let turn = -0.5 * Self::BARRIER;
        let gu = &u * (k * (ru - 2.0) / ru - turn * cos / (ru * ru))
            + &v * (turn / (ru * rv))
            + &axis * (0.1 * pu);
        let gv = &v * (k * (rv - 2.0) / rv - turn * cos / (rv * rv))
            + &u * (turn / (ru * rv))
            + &axis * (0.1 * pv);
        let gh = &axis * (k * (h - 3.0) / h) + &u * (0.1 * pu) + &v * (0.1 * pv);
        let mut gradient = Array1::zeros(12);
        for (i, part) in [
            -&gu - &gh * (a / (a + b)),
            &gu - &gh * (b / (a + b)),
            -&gv + &gh * (c / (c + d)),
            &gv + &gh * (d / (c + d)),
        ]
        .iter()
        .enumerate()
        {
            gradient.slice_mut(s![3 * i..3 * i + 3]).assign(part);
        }
        Ok((energy, gradient))
    }
}

fn converge<S: PointSurface>(
    surface: &S,
    masses: Masses,
    seed: Array2<f64>,
    energy: f64,
) -> Result<LinebPath, SaddleError> {
    let width = DALTON.sqrt() * 5.0;
    let root = energy.sqrt();
    let config = LinebConfig::new(1e-5 * root, 1e-5 * root)
        .with_endpoint_convergence(true)
        .with_spring(0.3 * root / width)
        .with_endpoint_scale(0.3 * root / width)
        .with_time_step(0.1 * (width / root).sqrt())
        .with_max_move(0.05 * width);
    let mut session = LinebSession::from_seed(surface, config, masses, seed, energy)?;
    let report = session.run(surface, 60_000)?;
    assert_eq!(report.status, LinebStatus::Converged);
    session.path(surface)
}

#[test]
fn a_swinging_atom_takes_the_path_of_least_action() {
    let masses = Masses::molecule(&Swing::ATOMS).unwrap();
    let path = converge(&Swing, masses.clone(), Swing::seed(17), Swing::ENERGY).unwrap();
    let error = path.action - Swing::ACTION;
    assert!(
        error.abs() < 1e-3,
        "action {} off by {error:e}",
        path.action
    );

    let first = masses.with_adjacent_alignment(false);
    let path = converge(&Swing, first, Swing::seed(17), Swing::ENERGY).unwrap();
    let excess = path.action - Swing::ACTION;
    assert!((1.5..1.6).contains(&excess), "excess {excess}");
}

#[test]
fn rotors_that_turn_once_around_take_the_path_of_least_action() {
    for (atoms, action) in [
        ([12.0, 1.008, 12.0, 1.008], 28.716028),
        ([12.0, 14.0, 1.008, 2.014], 32.757065),
    ] {
        let atoms = atoms.map(|mass| mass * DALTON);
        let surface = Rotors(atoms);
        let masses = Masses::molecule(&atoms).unwrap();
        let path = converge(&surface, masses, surface.seed(17), Rotors::ENERGY).unwrap();
        let error = path.action - action;
        assert!(
            error.abs() < 1e-3,
            "action {} off by {error:e}",
            path.action
        );
    }
}

#[cfg(feature = "capi")]
mod c_interface {
    use super::*;
    use std::ffi::c_void;
    use std::mem::MaybeUninit;
    use std::ptr::null_mut;
    use std::slice;

    use rginstanton::capi::{
        RGINSTANTON_OK, RginstantonSurfaceRequest, rginstanton_lineb_config_default,
        rginstanton_lineb_solve,
    };

    extern "C" fn surface(_: *mut c_void, request: *mut RginstantonSurfaceRequest) -> i32 {
        let request = unsafe { &mut *request };
        for image in 0..request.n_images as usize {
            let x = unsafe { slice::from_raw_parts(request.positions.add(9 * image), 9) };
            let (energy, gradient) = Swing.eval(ArrayView1::from(x)).unwrap();
            unsafe {
                *request.energies.add(image) = energy;
                slice::from_raw_parts_mut(request.gradients.add(9 * image), 9)
                    .copy_from_slice(gradient.as_slice().unwrap());
            }
        }
        0
    }

    fn action(molecular: i32) -> f64 {
        let seed = Swing::seed(17);
        let mut optimized = vec![0.0; seed.len()];
        let mut out = MaybeUninit::uninit();
        let width = DALTON.sqrt() * 5.0;
        let root = Swing::ENERGY.sqrt();
        unsafe {
            let mut config = MaybeUninit::uninit();
            let status =
                rginstanton_lineb_config_default(1e-5 * root, 1e-5 * root, config.as_mut_ptr());
            assert_eq!(status, RGINSTANTON_OK);
            let mut config = config.assume_init();
            config.spring = 0.3 * root / width;
            config.endpoint_scale = 0.3 * root / width;
            config.time_step = 0.1 * (width / root).sqrt();
            config.max_move = 0.05 * width;
            let status = rginstanton_lineb_solve(
                &config,
                17,
                3,
                seed.as_ptr(),
                Swing::ATOMS.as_ptr(),
                molecular,
                Swing::ENERGY,
                60_000,
                0,
                Some(surface),
                null_mut(),
                optimized.as_mut_ptr(),
                out.as_mut_ptr(),
            );
            assert_eq!(status, RGINSTANTON_OK);
            out.assume_init().action
        }
    }

    #[test]
    fn the_values_of_molecular_keep_their_meaning() {
        let to_the_first = action(1) - Swing::ACTION;
        assert!((1.5..1.6).contains(&to_the_first), "excess {to_the_first}");
        let to_the_previous = action(2) - Swing::ACTION;
        assert!(to_the_previous.abs() < 1e-3, "error {to_the_previous:e}");
    }
}
