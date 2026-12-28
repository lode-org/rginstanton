//! Rates of a linear molecule that a search leaves a little bent, and of a
//! molecule that is bent, with noise in the forces.

#[path = "common/rings.rs"]
mod rings;

use std::f64::consts::PI;
use std::slice::from_ref;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rginstanton::{
    HqtstRate, LinebConfig, LinebSession, LinebStatus, MassMetric, Masses, MetastableWell,
    PathSurface, PointSurface, ReferenceDiscretization, RigidMotion, RingAction, RingClosure,
    RingRate, RingSearchOptions, SaddleError, StationaryPoint, WeightedSurface, exact_eigh,
    hqtst_rate, hqtst_rate_from_image_hessians, optimize_ring,
};
use rings::{HBAR, bounce, hessians, planes, times};

const MASSES: [f64; 3] = [3.0, 0.5, 5.0];
const BEND: f64 = 6.0;
const DURATION: f64 = 8.0;
const SADDLE: f64 = 2.0 / 3.0;
const ALONG: [f64; 3] = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];

/// A light atom between two heavy ones, with the energy `d^2 (1 - d) / 2` of
/// the difference `d` of its bonds, `4 (s - 2.6)^2` of their sum, and
/// `bend (1 - cos)` of the angle between them. At rest with the angle `angle`
/// it has `bend (cos - cos(angle))^2 / 2 (1 - cos(angle))` instead. The forces
/// have noise.
#[derive(Clone, Copy)]
struct Transfer {
    bend: f64,
    angle: f64,
    noise: f64,
    seed: u64,
}

impl Transfer {
    fn linear(noise: f64) -> Self {
        Self {
            bend: BEND,
            angle: 0.0,
            noise,
            seed: 0,
        }
    }
}

type Vector = [f64; 3];

fn dot(a: Vector, b: Vector) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn atom(x: ArrayView1<'_, f64>, i: usize) -> Vector {
    std::array::from_fn(|k| x[3 * i + k])
}

fn between(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|k| b[k] - a[k])
}

impl PointSurface for Transfer {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (u, v) = (
            between(atom(x, 0), atom(x, 1)),
            between(atom(x, 1), atom(x, 2)),
        );
        let (a, b) = (dot(u, u).sqrt(), dot(v, v).sqrt());
        let (sum, d) = (a + b - 2.6, a - b);
        let cosine = dot(u, v) / (a * b);
        let sine = cross(u, v);
        // `1 - cos` keeps its digits at small angles.
        let bent = dot(sine, sine) / (a * b).powi(2) / (1.0 + cosine);
        let rest = 1.0 - self.angle.cos();
        let (bending, bend) = if rest == 0.0 {
            (self.bend * bent, self.bend)
        } else {
            let off = (bent - rest) / rest;
            (0.5 * self.bend * rest * off * off, self.bend * off)
        };
        let energy = 4.0 * sum * sum + 0.5 * d * d * (1.0 - d) + bending;
        let slope = d - 1.5 * d * d;
        let mut gradient = Array1::zeros(9);
        for k in 0..3 {
            let first =
                (8.0 * sum + slope) * u[k] / a - bend * (v[k] / (a * b) - cosine * u[k] / (a * a));
            let second =
                (8.0 * sum - slope) * v[k] / b - bend * (u[k] / (a * b) - cosine * v[k] / (b * b));
            gradient[k] = -first;
            gradient[3 + k] = first - second;
            gradient[6 + k] = second;
        }
        let start = 0x9E37_79B9_7F4A_7C15_u64 ^ self.seed.wrapping_mul(0xD134_2543_DE82_EF95);
        let mut state = x.iter().fold(start, |state, v| {
            (state ^ v.to_bits())
                .wrapping_mul(0x100_0000_01B3)
                .rotate_left(23)
        }) | 1;
        for g in &mut gradient {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *g += self.noise * ((state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0);
        }
        Ok((energy, gradient))
    }
}

impl PathSurface for Transfer {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let exact = Transfer {
            noise: 0.0,
            ..*self
        };
        let hessian = |x: ArrayView1<'_, f64>| {
            let mut hessian = Array2::zeros((9, 9));
            for (i, mut row) in hessian.outer_iter_mut().enumerate() {
                let slope = |step: f64| {
                    let at = |step: f64| {
                        let mut x = x.to_owned();
                        x[i] += step;
                        exact.eval(x.view()).unwrap().1
                    };
                    (at(step) - at(-step)) / (2.0 * step)
                };
                row.assign(&((slope(1e-3) * 4.0 - slope(2e-3)) / 3.0));
            }
            (&hessian + &hessian.t()) / 2.0
        };
        Ok(x.outer_iter().map(hessian).collect())
    }
}

/// The molecule with the difference `d` of the bonds, along a skew line and
/// with the light atom off it by `bow`.
fn place(d: f64, bow: f64) -> Array1<f64> {
    let across = [2.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0];
    let (at, off) = ([0.0, 1.3 + 0.5 * d, 2.6], [0.0, bow, 0.0]);
    Array1::from_shape_fn(9, |i| {
        at[i / 3] * ALONG[i % 3] + off[i / 3] * across[i % 3] + 0.4
    })
}

/// Harmonic transition state theory from the Wilson G matrix.
fn closed_form() -> f64 {
    let [m, light, n] = MASSES;
    let part = |d: f64| {
        let (a, b) = (1.3 + 0.5 * d, 1.3 - 0.5 * d);
        let bond = 1.0 - 3.0 * d;
        let f = [[8.0 + bond, 8.0 - bond], [8.0 - bond, 8.0 + bond]];
        let g = [
            [1.0 / m + 1.0 / light, -1.0 / light],
            [-1.0 / light, 1.0 / light + 1.0 / n],
        ];
        let gf = |i: usize, j: usize| g[i][0] * f[0][j] + g[i][1] * f[1][j];
        let half = 0.5 * (gf(0, 0) + gf(1, 1));
        let root = (half * half - gf(0, 0) * gf(1, 1) + gf(0, 1) * gf(1, 0)).sqrt();
        let turn = (1.0 / a + 1.0 / b).powi(2) / light;
        let bend = BEND * (1.0 / (m * a * a) + 1.0 / (n * b * b) + turn);
        let centre = (light * a + n * (a + b)) / (m + light + n);
        let inertia =
            m * centre * centre + light * (a - centre).powi(2) + n * (a + b - centre).powi(2);
        let vibrations: f64 = [half + root, half - root, bend, bend]
            .into_iter()
            .filter(|v| *v > 0.0)
            .map(|v| (2.0 * (0.5 * DURATION * v.sqrt()).sinh()).ln())
            .sum();
        inertia.ln() - vibrations
    };
    part(SADDLE) - part(0.0) - (2.0 * PI * DURATION).ln() - DURATION * 2.0 / 27.0 / HBAR
}

struct Case<'a> {
    motion: RigidMotion,
    surface: WeightedSurface<'a, Transfer>,
}

impl<'a> Case<'a> {
    fn new(on: &'a Transfer) -> Self {
        let metric = MassMetric::atoms(Array1::from(MASSES.to_vec()).view(), 9).unwrap();
        let surface = WeightedSurface::new(on, &metric, Array1::zeros(9).view(), 0.0).unwrap();
        Self {
            motion: RigidMotion::Molecule(metric),
            surface,
        }
    }

    fn at(&self, d: f64, bow: f64) -> Array1<f64> {
        self.surface.coordinates(place(d, bow).view())
    }

    /// The stationary point that short steps from a bent start reach, until no
    /// force is above `bound`. Steps of the inverse of the largest curvature,
    /// here that of the bend, would put the atoms exactly on the line.
    fn relaxed(&self, d: f64, bow: f64, bound: f64) -> StationaryPoint {
        let mut position = self.at(d, bow);
        for _ in 0..100_000 {
            let (energy, gradient) = self.surface.eval(position.view()).unwrap();
            let hessian = hessians(from_ref(&position), &self.surface).remove(0);
            if gradient.iter().all(|g| g.abs() < bound) {
                return StationaryPoint {
                    position,
                    energy,
                    hessian,
                };
            }
            let (curvatures, modes) = exact_eigh(hessian.view()).unwrap();
            let largest = curvatures.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
            for (curvature, mode) in curvatures.iter().zip(modes.columns()) {
                let sign = if *curvature < -1e-2 { 1.0 } else { -1.0 };
                position.scaled_add(0.5 * sign * mode.dot(&gradient) / largest, &mode);
            }
        }
        panic!("no stationary point");
    }
}

#[test]
fn transition_state_theory_keeps_the_bends_of_a_linear_molecule() {
    let on = Transfer::linear(0.0);
    let case = Case::new(&on);
    let expected = closed_form();
    for bound in [1e-4, 1e-6] {
        for (well, saddle) in [(0.0, 0.0), (0.05, 0.05), (0.05, 0.0), (0.0, 0.05)] {
            let minimum = case.relaxed(0.0, well, bound);
            let top = case.relaxed(SADDLE, saddle, bound);
            let well = MetastableWell::new(minimum, case.motion.clone(), HBAR).unwrap();
            let found = well.log_transition_state_rate(&top, DURATION).unwrap();
            assert!((found - expected).abs() < 1e-3, "{found} {expected}");
        }
    }
}

/// The rate of the ring that a search finds with the noise `noise` in the
/// forces. `straight` puts its nodes on the line before the rate.
fn ring_rate(noise: f64, bow: f64, straight: bool) -> RingRate {
    let on = Transfer::linear(noise);
    let case = Case::new(&on);
    let ring = RingAction::new(
        Array2::zeros((9, 9)).view(),
        ReferenceDiscretization::default(),
        DURATION,
        40,
        RingClosure::Reflected,
    )
    .unwrap();
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| case.at(bounce(2.9 * t), bow))
        .collect();
    let held = planes(&case.motion, &start, false);
    let options = RingSearchOptions::default().with_force_tolerance((20.0 * noise).max(1e-10));
    let found = optimize_ring(
        &ring,
        &start,
        held.as_ref(),
        &case.surface,
        &options,
        |_| (),
    )
    .unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let mut path = found.state.path;
    let mut native = found.state.native;
    if straight {
        for (q, native) in path.iter_mut().zip(&mut native) {
            for (i, mut atom) in q.exact_chunks_mut(3).into_iter().enumerate() {
                let origin = 0.4 * MASSES[i].sqrt();
                let along: f64 = (0..3).map(|k| (atom[k] - origin) * ALONG[k]).sum();
                for k in 0..3 {
                    atom[k] = origin + along * ALONG[k];
                }
            }
            (native.energy, native.gradient) = case.surface.eval(q.view()).unwrap();
        }
    }
    let points = found.ring.points(&path).unwrap();
    let hessians = hessians(&points, &case.surface);
    let minimum = case.relaxed(0.0, bow, (20.0 * noise).max(1e-10));
    MetastableWell::new(minimum, case.motion.clone(), HBAR)
        .unwrap()
        .ring_rate(&found.ring, &path, &native, &hessians)
        .unwrap()
}

#[test]
fn noisy_forces_give_the_ring_of_a_linear_molecule_no_third_rotation() {
    let expected = ring_rate(0.0, 0.0, false);
    for noise in [1e-8, 1e-6, 1e-4] {
        for found in [ring_rate(noise, 0.003, false), ring_rate(noise, 0.0, true)] {
            let off = (found.log_rate - expected.log_rate).abs();
            assert!(off < found.log_rate_error, "{noise}: {found:?}");
        }
    }
}

/// The rate through a ring of the molecule `on`, from a start beside it.
fn bent_rate(on: Transfer) -> RingRate {
    let case = Case::new(&on);
    let ring = RingAction::new(
        Array2::zeros((9, 9)).view(),
        ReferenceDiscretization::default(),
        DURATION,
        40,
        RingClosure::Reflected,
    )
    .unwrap();
    // The light atom is off the line through the heavy ones by this much.
    let bow = 1.3 * (0.5 * on.angle).tan();
    let off = |i: usize| 0.002 * ((7 * i) as f64 + on.seed as f64).sin();
    let start: Vec<_> = times(&ring)
        .iter()
        .map(|t| case.at(bounce(2.9 * t), bow) + Array1::from_shape_fn(9, off))
        .collect();
    let held = planes(&case.motion, &start, false);
    let tolerance = (20.0 * on.noise).max(1e-10);
    let options = RingSearchOptions::default().with_force_tolerance(tolerance);
    let found = optimize_ring(
        &ring,
        &start,
        held.as_ref(),
        &case.surface,
        &options,
        |_| (),
    )
    .unwrap();
    assert!(found.converged(), "{:?}", found.status);
    let points = found.ring.points(&found.state.path).unwrap();
    let still = Transfer { noise: 0.0, ..on };
    let minimum = Case::new(&still).relaxed(0.0, bow, 1e-10);
    MetastableWell::new(minimum, case.motion.clone(), HBAR)
        .unwrap()
        .ring_rate(
            &found.ring,
            &found.state.path,
            &found.state.native,
            &hessians(&points, &case.surface),
        )
        .unwrap()
}

/// A path that meets the tolerance from the start has its soft bend off the
/// minimum as well, and the way there can take many steps of the largest length.
#[test]
fn a_path_within_the_tolerance_still_finds_the_bottom_of_its_bend() {
    let on = Transfer {
        bend: 0.2,
        angle: 0.02,
        noise: 0.0,
        seed: 0,
    };
    let case = Case::new(&on);
    let kind = ReferenceDiscretization::default();
    let free = Array2::zeros((9, 9));
    let ring = RingAction::new(free.view(), kind, DURATION, 40, RingClosure::Reflected).unwrap();
    let bow = 1.3 * (0.5 * on.angle).tan();
    let bent = |by: f64| -> Vec<_> {
        let at = times(&ring).into_iter().map(|t| bounce(2.9 * t));
        at.map(|q| case.at(q, bow + by)).collect()
    };
    let held = planes(&case.motion, &bent(0.0), false);
    let search = |start: &[Array1<f64>], tolerance: f64, step: f64| {
        let options = RingSearchOptions::default()
            .with_force_tolerance(tolerance)
            .with_maximum_step(step);
        let surface = &case.surface;
        let found = optimize_ring(&ring, start, held.as_ref(), surface, &options, |_| ()).unwrap();
        assert!(found.converged(), "{:?}", found.status);
        found.state
    };
    let orbit = search(&bent(0.0), 1e-10, 0.1).path;
    let off = |path: &[Array1<f64>]| {
        let apart = path.iter().zip(&orbit).map(|(q, at)| {
            let apart = q - at;
            apart.dot(&apart).sqrt()
        });
        apart.fold(0.0, f64::max)
    };
    let shifted: Vec<_> = orbit
        .iter()
        .zip(bent(0.002).iter().zip(&bent(0.0)))
        .map(|(q, (to, from))| q + to - from)
        .collect();
    assert!(off(&shifted) > 1e-3);
    for step in [0.1, 8e-4, 5e-5] {
        let found = search(&shifted, 1e-2, step);
        let left = off(&found.path);
        assert!(left < 1e-5, "{step}: {left} {:?}", found.counts);
    }
}

/// A search that ends at its tolerance leaves the soft bend off its minimum,
/// which moves the rate to one side.
#[test]
fn noisy_forces_do_not_shift_the_rate_of_a_bent_molecule() {
    for (bend, angle) in [(0.2, 0.02), (0.2, 0.4)] {
        let on = Transfer {
            bend,
            angle,
            noise: 0.0,
            seed: 0,
        };
        let expected = bent_rate(on).log_rate;
        let (mut shift, mut error) = (0.0, 0.0);
        for seed in 1..=6 {
            let noisy = Transfer {
                noise: 1e-4,
                seed,
                ..on
            };
            let found = bent_rate(noisy);
            let off = found.log_rate - expected;
            assert!(off.abs() < found.log_rate_error, "{angle} {off} {found:?}");
            shift += off / 6.0;
            error += found.log_rate_error / 6.0;
        }
        assert!(3.0 * shift.abs() < error, "{angle}: {shift} {error}");
        assert!(error < 0.5, "{angle}: {error}");
    }
}

fn band_rates(bow: f64, tolerance: f64) -> [HqtstRate; 2] {
    let on = Transfer::linear(0.0);
    let energy = 0.045;
    let crossing = |mut below: f64, mut above: f64| {
        for _ in 0..60 {
            let middle = 0.5 * (below + above);
            if 0.5 * middle * middle * (1.0 - middle) < energy {
                below = middle;
            } else {
                above = middle;
            }
        }
        above
    };
    let (left, right) = (crossing(0.0, SADDLE), crossing(1.2, SADDLE));
    let images = 15;
    let mut seed = Array2::zeros((images, 9));
    for (i, mut row) in seed.outer_iter_mut().enumerate() {
        let part = i as f64 / (images - 1) as f64;
        let d = left + (right - left) * part;
        row.assign(&place(d, bow * (PI * part).sin()));
    }
    let mut config = LinebConfig::new(tolerance, tolerance);
    config.hbar = HBAR;
    config.time_step = 0.05;
    let masses = Masses::molecule(&MASSES).unwrap();
    let mut session = LinebSession::new(config, masses, seed, energy).unwrap();
    let report = session.run(&on, 6000).unwrap();
    assert_eq!(report.status, LinebStatus::Converged);
    let path = session.path(&on).unwrap();
    let hessians = on.search_hessians(path.cartesian.view()).unwrap();
    [
        hqtst_rate(&on, &path, 32).unwrap(),
        hqtst_rate_from_image_hessians(&on, &path, 32, &hessians).unwrap(),
    ]
}

#[test]
fn a_band_from_a_bent_start_has_the_rate_of_the_band_on_the_line() {
    let straight = band_rates(0.0, 1e-6);
    for tolerance in [1e-5, 1e-6] {
        for (found, expected) in band_rates(0.05, tolerance).iter().zip(&straight) {
            assert_eq!(found.modes, 32 * 9 - 6);
            let off = found.log_rate_over_reactant - expected.log_rate_over_reactant;
            assert!(off.abs() < 0.01, "{off}");
        }
    }
}

/// A turn of the molecule about its axis is `stiff` times as stiff as its bend.
#[test]
fn a_molecule_between_a_line_and_a_bent_one_is_refused() {
    let on = Transfer::linear(0.0);
    let case = Case::new(&on);
    let well = |stiff: f64| {
        let position = case.at(0.0, 1e-4);
        let mut hessian = hessians(from_ref(&position), &case.surface).remove(0);
        // The directions are three translations and the rotations, that about
        // the axis first.
        let orbit = case.motion.orbit(from_ref(&position)).unwrap();
        let turn = orbit.directions.column(3);
        let less = (1.0 - stiff) * turn.dot(&hessian.dot(&turn));
        for ((i, j), h) in hessian.indexed_iter_mut() {
            *h -= less * turn[i] * turn[j];
        }
        let point = StationaryPoint {
            position,
            energy: 0.0,
            hessian,
        };
        MetastableWell::new(point, case.motion.clone(), HBAR)
    };
    assert!(well(1.0).is_ok());
    assert!(well(0.0).is_ok());
    for stiff in [0.45, -0.5, 2.0] {
        let refused = well(stiff).unwrap_err().to_string();
        assert!(
            refused.contains(&format!("{stiff:.2} times as stiff")),
            "{refused}"
        );
    }
}
