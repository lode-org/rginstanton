//! Levels of vibrations against levels that are known exactly.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rginstanton::{
    Coordinate, SaddleError, Vibration, VibrationGrid, VibrationLevels, VibrationOptions,
    VibrationPotential, exact_eigh,
};

type Energies = Result<Array1<f64>, SaddleError>;
/// Coordinates, the potential and the number of levels.
type Case = (Vec<Coordinate>, Box<dyn Fn(&[f64]) -> f64>, usize);

/// The energy of each place from its coordinates.
fn at(of: impl Fn(&[f64]) -> f64) -> impl FnMut(ArrayView2<f64>) -> Energies {
    move |places: ArrayView2<f64>| {
        Ok((places.rows().into_iter())
            .map(|place| of(&place.to_vec()))
            .collect())
    }
}

fn states() -> VibrationOptions {
    VibrationOptions::default().with_states(true)
}

/// Each level is within its error of the exact one, and no error is above `most`.
fn check(found: &VibrationLevels, exact: &[f64], most: f64) {
    assert_eq!(found.levels.len(), exact.len(), "{:?}", found.levels);
    for (level, exact) in found.levels.iter().zip(exact) {
        let off = (level.energy - exact).abs();
        assert!(off <= level.error, "{level:?} is {off:e} off {exact}");
        assert!(level.error <= most, "{level:?} has a large error");
    }
}

const DEPTH: f64 = 10.0;
const RANGE: f64 = 1.0;
const MASS: f64 = 6.0;

fn morse(x: f64) -> f64 {
    DEPTH * (1.0 - (-RANGE * x).exp()).powi(2)
}

/// `hbar w (n + 1/2) - (hbar w (n + 1/2))^2 / 4D`.
fn morse_level(n: usize) -> f64 {
    let quantum = RANGE * (2.0 * DEPTH / MASS).sqrt() * (n as f64 + 0.5);
    quantum - quantum * quantum / (4.0 * DEPTH)
}

fn diatomic() -> Vibration {
    Vibration::new(&[Coordinate::line(-2.0, 12.0, MASS)], 1.0).unwrap()
}

#[test]
fn a_morse_oscillator_has_its_exact_levels() {
    let mut energy = at(|q| morse(q[0]));
    let found = diatomic()
        .lowest(VibrationPotential::Function(&mut energy), 8)
        .unwrap();
    let exact: Vec<f64> = (0..8).map(morse_level).collect();
    check(&found, &exact, 1e-8);
    // All below an energy are the same levels.
    let limit = 0.5 * (exact[7] + morse_level(8));
    let all = diatomic()
        .below(VibrationPotential::Function(&mut energy), limit)
        .unwrap();
    check(&all, &exact, 1e-7);
}

#[test]
fn units_of_length_mass_and_energy_do_not_matter() {
    // The stretch of H2 in SI units: energies near 1e-19 J and a mass of 8e-28 kg.
    let (depth, range, mass, hbar) = (7.6e-19, 1.94e10, 8.37e-28, 1.054_571_817e-34);
    let stretch = Vibration::new(&[Coordinate::line(-1e-10, 5e-10, mass)], hbar).unwrap();
    let mut energy = at(|q| depth * (1.0 - (-range * q[0]).exp()).powi(2));
    let found = stretch
        .lowest(VibrationPotential::Function(&mut energy), 4)
        .unwrap();
    let exact: Vec<f64> = (0..4)
        .map(|n| {
            let quantum = hbar * range * (2.0 * depth / mass).sqrt() * (f64::from(n) + 0.5);
            quantum - quantum * quantum / (4.0 * depth)
        })
        .collect();
    check(&found, &exact, 1e-26);
}

#[test]
fn a_free_turn_has_each_level_twice() {
    let turn = Vibration::new(&[Coordinate::periodic(0.0, 2.0 * PI, 1.0)], 1.0).unwrap();
    let found = turn
        .lowest(VibrationPotential::Function(&mut at(|_| 3.0)), 7)
        .unwrap();
    check(&found, &[3.0, 3.5, 3.5, 5.0, 5.0, 7.5, 7.5], 1e-8);
}

/// `V = V3 (1 - cos 3 phi) / 2` has the levels of a matrix with three diagonals in
/// `exp(i m phi)`.
#[test]
fn a_hindered_turn_has_the_levels_of_its_fourier_matrix() {
    let (height, size) = (40.0, 81_usize);
    let quanta = |i: usize| i as f64 - 40.0;
    let matrix = Array2::from_shape_fn((size, size), |(i, j)| match i.abs_diff(j) {
        0 => 0.5 * quanta(i).powi(2) + 0.5 * height,
        3 => -0.25 * height,
        _ => 0.0,
    });
    let exact = exact_eigh(matrix.view()).unwrap().0;
    let turn = Vibration::new(&[Coordinate::periodic(-PI, PI, 1.0)], 1.0).unwrap();
    let mut energy = at(|q| 0.5 * height * (1.0 - (3.0 * q[0]).cos()));
    let found = turn
        .lowest(VibrationPotential::Function(&mut energy), 9)
        .unwrap();
    check(&found, &exact.to_vec()[..9], 1e-7);
}

#[test]
fn a_plane_has_both_directions_of_each_turn() {
    let (omega, mass) = (0.7, 3.0);
    let bend = Vibration::new(&[Coordinate::plane(5.0, mass)], 1.0).unwrap();
    let mut energy = at(|q| 0.5 * mass * omega * omega * q[0] * q[0]);
    let found = bend
        .lowest(VibrationPotential::Function(&mut energy), 15)
        .unwrap();
    // The level of n quanta has n + 1 states, with the momenta n, n - 2, ...
    let exact: Vec<f64> = [1, 2, 3, 3, 4, 4, 5, 5, 5]
        .map(|n| omega * f64::from(n))
        .into();
    check(&found, &exact, 2e-8);
    let states: usize = found.levels.iter().map(|level| level.degeneracy).sum();
    assert_eq!(states, 15);
    let mut momenta: Vec<usize> = found.levels.iter().map(|level| level.momentum).collect();
    momenta[2..4].sort_unstable();
    momenta[4..6].sort_unstable();
    momenta[6..].sort_unstable();
    assert_eq!(momenta, [0, 1, 0, 2, 1, 3, 0, 2, 4]);
}

/// The same plane from two lines, which find the two states of a turn on their own.
#[test]
fn a_plane_and_two_lines_have_the_same_levels() {
    let fourth = |square: f64| -2.0 * square + 0.5 * square * square;
    let bend = Vibration::new(&[Coordinate::plane(4.2, 1.0)], 1.0).unwrap();
    let plane = bend
        .lowest(
            VibrationPotential::Function(&mut at(|q| fourth(q[0] * q[0]))),
            12,
        )
        .unwrap();
    let line = Coordinate::line(-4.2, 4.2, 1.0);
    for dense in [1200, 0] {
        let lines = Vibration::new(&[line, line], 1.0)
            .unwrap()
            .with_options(VibrationOptions::default().with_dense_points(dense));
        let mut energy = at(|q| fourth(q[0] * q[0] + q[1] * q[1]));
        let mut each = Vec::new();
        for level in &plane.levels {
            each.extend(vec![*level; level.degeneracy]);
        }
        let lines = lines
            .lowest(VibrationPotential::Function(&mut energy), each.len())
            .unwrap();
        assert_eq!(lines.levels.len(), each.len());
        for (a, b) in lines.levels.iter().zip(&each) {
            assert!(
                (a.energy - b.energy).abs() <= a.error + b.error,
                "{a:?} {b:?}"
            );
            assert!(a.error < 1e-7, "{a:?}");
        }
    }
}

/// A pair of vibrations whose potential depends on the direction, `r^2/2 + b r^3 cos 3 phi`
/// with a wall of `r^4`: it needs two lines, and its pairs stay equal.
#[test]
fn a_pair_with_three_equal_directions_keeps_its_equal_levels() {
    let line = Coordinate::line(-5.0, 5.0, 1.0);
    let pair = Vibration::new(&[line, line], 1.0).unwrap();
    let mut energy = at(|q| {
        let (x, y) = (q[0], q[1]);
        let square = x * x + y * y;
        0.5 * square + 0.1 * (x * x * x - 3.0 * x * y * y) + 0.05 * square * square
    });
    let levels = pair
        .lowest(VibrationPotential::Function(&mut energy), 5)
        .unwrap()
        .levels;
    assert!((levels[1].energy - levels[2].energy).abs() < 1e-9);
    assert!((levels[3].energy - levels[2].energy).abs() > 0.1);
}

/// Two equal wells so far apart that no level splits by more than the rounding error.
#[test]
fn two_equal_wells_have_each_level_twice() {
    let wells = |q: &[f64]| 0.5 * (q[0].abs() - 9.0).powi(2);
    let line = Coordinate::line(-17.0, 17.0, 1.0);
    let exact = [0.5, 0.5, 1.5, 1.5, 2.5, 2.5];
    for dense in [1200, 0] {
        let options = VibrationOptions::default().with_dense_points(dense);
        let one = Vibration::new(&[line], 1.0)
            .unwrap()
            .with_options(options.clone());
        let found = one
            .lowest(VibrationPotential::Function(&mut at(wells)), 6)
            .unwrap();
        check(&found, &exact, 1e-7);
        let split = found.levels[1].energy - found.levels[0].energy;
        assert!(split.abs() < 1e-12, "the splitting is {split:e}");
        // An odd number asks for one of two equal levels.
        let half = one
            .lowest(VibrationPotential::Function(&mut at(wells)), 3)
            .unwrap();
        check(&half, &exact[..3], 1e-7);
        // Four equal levels in two coordinates.
        let two = Vibration::new(&[line, line], 1.0)
            .unwrap()
            .with_options(options.with_tolerance(1e-6));
        let found = two
            .lowest(
                VibrationPotential::Function(&mut at(|q| wells(&q[..1]) + wells(&q[1..]))),
                12,
            )
            .unwrap();
        let exact: Vec<f64> = [vec![1.0; 4], vec![2.0; 8]].concat();
        check(&found, &exact, 1e-5);
    }
}

/// A bend in a plane with a stretch across, as at a saddle.
#[test]
fn a_bend_and_a_stretch_have_the_sums_of_their_levels() {
    let saddle = Vibration::new(
        &[
            Coordinate::plane(7.5, 1.0),
            Coordinate::line(-2.0, 12.0, MASS),
        ],
        1.0,
    )
    .unwrap();
    let omega = 0.8;
    let mut energy = at(|q| 0.5 * (omega * q[0]).powi(2) + morse(q[1]));
    let mut exact = Vec::new();
    for bend in 0..12 {
        for stretch in 0..6 {
            // One level for each |l| of the bend.
            let sum = omega * f64::from(bend + 1) + morse_level(stretch);
            exact.extend(vec![sum; bend as usize / 2 + 1]);
        }
    }
    exact.sort_by(f64::total_cmp);
    let limit = 4.7;
    exact.retain(|level| *level < limit);
    let found = saddle
        .below(VibrationPotential::Function(&mut energy), limit)
        .unwrap();
    check(&found, &exact, 1e-6);
}

/// Three oscillators that are coupled have the levels of their normal vibrations.
#[test]
fn three_coupled_coordinates_have_the_levels_of_their_normal_vibrations() {
    let masses = [1.0, 2.0, 0.5];
    let force = ndarray::arr2(&[[1.0, 0.3, 0.1], [0.3, 3.0, -0.2], [0.1, -0.2, 0.9]]);
    let weighted = Array2::from_shape_fn((3, 3), |(i, j)| {
        force[[i, j]] / f64::sqrt(masses[i] * masses[j])
    });
    let omega = exact_eigh(weighted.view()).unwrap().0.mapv(f64::sqrt);
    let mut exact = Vec::new();
    for n in 0..512_u32 {
        let quanta = [n % 8, n / 8 % 8, n / 64];
        exact.push(
            (0..3)
                .map(|i| omega[i] * (f64::from(quanta[i]) + 0.5))
                .sum(),
        );
    }
    exact.sort_by(f64::total_cmp);
    let coordinates = [
        Coordinate::line(-6.5, 6.5, masses[0]),
        Coordinate::line(-4.0, 4.0, masses[1]),
        Coordinate::line(-7.5, 7.5, masses[2]),
    ];
    let three = Vibration::new(&coordinates, 1.0)
        .unwrap()
        .with_options(VibrationOptions::default().with_tolerance(1e-6));
    let mut energy = at(|q| {
        let q = Array1::from(q.to_vec());
        0.5 * q.dot(&force.dot(&q))
    });
    let found = three
        .lowest(VibrationPotential::Function(&mut energy), 10)
        .unwrap();
    check(&found, &exact[..10], 1e-5);
}

#[test]
fn a_partition_function_has_the_sum_over_all_levels() {
    let harmonic = |beta: f64, omega: f64| -(2.0 * (0.5 * beta * omega).sinh()).ln();
    let line = Vibration::new(&[Coordinate::line(-20.0, 20.0, 1.0)], 1.0).unwrap();
    let plane = Vibration::new(&[Coordinate::plane(20.0, 1.0)], 1.0).unwrap();
    let mut energy = at(|q| 0.5 * q[0] * q[0]);
    for temperature in [0.02, 0.3, 1.0, 4.0] {
        for (vibration, times) in [(&line, 1.0), (&plane, 2.0)] {
            let found = vibration
                .log_partition(VibrationPotential::Function(&mut energy), temperature, 1.0)
                .unwrap();
            let off = (found.value - times * harmonic(1.0 / temperature, 1.0)).abs();
            assert!(off <= found.error, "{off:e} above {:e}", found.error);
            assert!(found.error < 1e-5, "{temperature}: {:e}", found.error);
        }
    }
}

#[test]
fn a_density_gives_means_at_a_temperature() {
    let temperature = 0.7;
    let coth = 1.0 / (0.5_f64 / temperature).tanh();
    for (coordinate, square) in [
        (Coordinate::line(-9.0, 9.0, 1.0), 0.5 * coth),
        (Coordinate::plane(9.0, 1.0), coth),
    ] {
        let found = Vibration::new(&[coordinate], 1.0)
            .unwrap()
            .with_options(states())
            .log_partition(
                VibrationPotential::Function(&mut at(|q| 0.5 * q[0] * q[0])),
                temperature,
                1.0,
            )
            .unwrap();
        let share = found.density.unwrap() * found.grid.weights();
        let squares = found.grid.points().column(0).mapv(|x| x * x);
        assert!((share.sum() - 1.0).abs() < 1e-12);
        assert!((share.dot(&squares) - square).abs() < 1e-5);
    }
}

fn refusal<T>(found: Result<T, SaddleError>) -> String {
    match found {
        Err(SaddleError::Invalid(reason)) => reason,
        Err(other) => panic!("another error: {other}"),
        Ok(_) => panic!("a result that has to be refused"),
    }
}

#[test]
fn a_range_that_is_too_small_is_refused_by_name() {
    let mut energy = at(|q| morse(q[0]));
    let short = Vibration::new(&[Coordinate::line(-2.0, 1.6, MASS)], 1.0).unwrap();
    let reason = refusal(short.lowest(VibrationPotential::Function(&mut energy), 6));
    assert!(
        reason.contains("the upper end 1.6 of coordinate 0"),
        "{reason}"
    );
    // The lowest level is still inside.
    let ground = short
        .lowest(VibrationPotential::Function(&mut energy), 1)
        .unwrap();
    check(&ground, &[morse_level(0)], 1e-5);
    let reason = refusal(short.log_partition(VibrationPotential::Function(&mut energy), 5.0, 1.0));
    assert!(reason.contains("of the partition function"), "{reason}");

    let bend = Vibration::new(
        &[
            Coordinate::line(-7.0, 7.0, 1.0),
            Coordinate::plane(1.0, 1.0),
        ],
        1.0,
    )
    .unwrap();
    let mut energy = at(|q| 0.5 * (q[0] * q[0] + q[1] * q[1]));
    let reason = refusal(bend.lowest(VibrationPotential::Function(&mut energy), 1));
    assert!(
        reason.contains("the upper end 1 of coordinate 1"),
        "{reason}"
    );
}

/// The options that say what counts as an end change no level by more than its error.
#[test]
fn the_options_of_the_ends_change_no_level_beyond_its_error() {
    let default = VibrationOptions::default();
    let times = [0.5, 2.0];
    let mut others = Vec::new();
    for factor in times {
        others.push(default.clone().with_end_width(factor * default.end_width));
        others.push(default.clone().with_end_error(factor * default.end_error));
        others.push(default.clone().with_end_weight(factor * default.end_weight));
    }
    // The upper end is close behind the highest level that is not refused.
    let cases: Vec<Case> = vec![
        (
            vec![Coordinate::line(-2.0, 3.0, MASS)],
            Box::new(|q| morse(q[0])),
            4,
        ),
        (
            vec![Coordinate::plane(5.0, 1.0)],
            Box::new(|q| 0.5 * q[0] * q[0]),
            10,
        ),
        (
            vec![
                Coordinate::line(-4.6, 4.6, 1.0),
                Coordinate::plane(4.6, 1.0),
            ],
            Box::new(|q| 0.5 * (q[0] * q[0] + q[1] * q[1]) + 0.1 * (q[0] * q[1]).powi(2)),
            4,
        ),
        (
            vec![Coordinate::periodic(-PI, PI, 1.0)],
            Box::new(|q| 5.0 * (1.0 - q[0].cos())),
            6,
        ),
    ];
    for (coordinates, energy, count) in &cases {
        let vibration = Vibration::new(coordinates, 1.0).unwrap();
        let mut energy = at(energy);
        let levels = vibration
            .lowest(VibrationPotential::Function(&mut energy), *count)
            .unwrap()
            .levels;
        let sum = vibration
            .log_partition(VibrationPotential::Function(&mut energy), 0.15, 1.0)
            .unwrap();
        for options in &others {
            let other = vibration.clone().with_options(options.clone());
            let found = other
                .lowest(VibrationPotential::Function(&mut energy), *count)
                .unwrap()
                .levels;
            assert_eq!(found.len(), levels.len());
            for (own, level) in found.iter().zip(&levels) {
                let off = (own.energy - level.energy).abs();
                assert!(off < own.error.min(level.error), "{own:?} {level:?}");
            }
            let found = other
                .log_partition(VibrationPotential::Function(&mut energy), 0.15, 1.0)
                .unwrap();
            assert!((found.value - sum.value).abs() < found.error.min(sum.error));
        }
    }
}

/// A level that is given although its range is short has an error that holds what the
/// range changes.
#[test]
fn the_error_holds_what_a_short_range_changes() {
    let mut energy = at(|q| 0.5 * q[0] * q[0]);
    let mut given = 0;
    for tenths in 20..60 {
        let end = 0.1 * f64::from(tenths);
        for coordinate in [
            Coordinate::line(-end, end, 1.0),
            Coordinate::plane(end, 1.0),
        ] {
            let first = if matches!(coordinate, Coordinate::Plane { .. }) {
                1.0
            } else {
                0.5
            };
            let found = Vibration::new(&[coordinate], 1.0)
                .unwrap()
                .with_options(VibrationOptions::default().with_end_error(0.02))
                .lowest(VibrationPotential::Function(&mut energy), 1);
            let Ok(found) = found else { continue };
            given += 1;
            let level = found.levels[0];
            let off = (level.energy - first).abs();
            assert!(off <= level.error, "{coordinate:?}: {off:e}, {level:?}");
        }
    }
    assert!(given > 50, "only {given} levels are given");
}

#[test]
fn levels_from_values_on_a_grid_have_an_error_that_holds_the_difference() {
    let line = Coordinate::line(-2.0, 6.0, MASS);
    for count in [40, 60, 90] {
        let grid = VibrationGrid::new(&[line], &[count]).unwrap();
        let energies = grid.points().column(0).mapv(morse).to_vec();
        let found = Vibration::new(&[line], 1.0)
            .unwrap()
            .lowest(
                VibrationPotential::Values {
                    counts: &[count],
                    energies: &energies,
                },
                4,
            )
            .unwrap();
        let exact: Vec<f64> = (0..4).map(morse_level).collect();
        let most = if count == 90 { 1e-7 } else { 0.1 };
        check(&found, &exact, most);
        assert_eq!(found.evaluations, count);
    }
    let coordinates = [
        Coordinate::plane(6.0, 1.0),
        Coordinate::periodic(0.0, 2.0 * PI, 1.0),
    ];
    let counts = [24, 12];
    let grid = VibrationGrid::new(&coordinates, &counts).unwrap();
    let energies: Vec<f64> = (grid.points().rows().into_iter())
        .map(|q| 0.5 * q[0] * q[0])
        .collect();
    let found = Vibration::new(&coordinates, 1.0)
        .unwrap()
        .lowest(
            VibrationPotential::Values {
                counts: &counts,
                energies: &energies,
            },
            7,
        )
        .unwrap();
    // The last two are pairs in the plane, so these are seven states.
    check(&found, &[1.0, 1.5, 1.5, 2.0, 2.5], 1e-3);

    let few = [8];
    let grid = VibrationGrid::new(&[line], &few).unwrap();
    let energies = grid.points().column(0).mapv(morse).to_vec();
    let reason = refusal(Vibration::new(&[line], 1.0).unwrap().lowest(
        VibrationPotential::Values {
            counts: &few,
            energies: &energies,
        },
        6,
    ));
    assert!(reason.contains("are needed"), "{reason}");
}

/// `k tan(k a) = q` and `-k cot(k a) = q` have the levels of a well with the half width `a`.
/// Its jumps lie anywhere between two points, so the levels come slowly and not evenly.
#[test]
fn a_potential_with_jumps_has_an_error_that_holds_the_difference() {
    let level = |depth: f64, half: f64, number: usize| {
        let phase = |energy: f64| {
            let (k, q) = ((2.0 * energy).sqrt(), (2.0 * (depth - energy)).sqrt());
            k * half - (q / k).atan() - 0.5 * PI * number as f64
        };
        let (mut low, mut high) = (1e-9, depth * (1.0 - 1e-9));
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            *if phase(middle) < 0.0 {
                &mut low
            } else {
                &mut high
            } = middle;
        }
        0.5 * (low + high)
    };
    // Three changes in a row can get smaller by chance, so many wells are needed.
    for step in 0..120 {
        let half = 0.6 + 0.0117 * f64::from(step);
        let depth = 6.0 + 0.27 * f64::from(step);
        let line = Coordinate::line(-half - 6.0, half + 5.3, 1.0);
        let mut energy = at(|q| if q[0].abs() < half { 0.0 } else { depth });
        let found = Vibration::new(&[line], 1.0)
            .unwrap()
            .lowest(VibrationPotential::Function(&mut energy), 1)
            .unwrap();
        check(&found, &[level(depth, half, 0)], 3.0);
    }
}

/// Few points on a wide range, where smaller sets of functions change little by chance.
#[test]
fn few_values_have_an_error_that_holds_the_difference_or_are_refused() {
    let mut given = 0;
    for count in 20..100 {
        let line = Coordinate::line(-1.5, 3.0 + 0.1 * count as f64, MASS);
        let energies = VibrationGrid::new(&[line], &[count])
            .unwrap()
            .points()
            .column(0)
            .mapv(morse)
            .to_vec();
        let values = VibrationPotential::Values {
            counts: &[count],
            energies: &energies,
        };
        match Vibration::new(&[line], 1.0).unwrap().lowest(values, 3) {
            Ok(found) => {
                given += 1;
                let exact: Vec<f64> = (0..3).map(morse_level).collect();
                check(&found, &exact, DEPTH);
            }
            Err(SaddleError::Invalid(reason)) => assert!(
                reason.contains("are needed") || reason.contains("range is not enough"),
                "{reason}"
            ),
            Err(other) => panic!("{other}"),
        }
    }
    assert!(given > 20, "{given} grids are given");
}

/// The overlaps of two displaced oscillators are known, and so is the element of the
/// coordinate between their levels.
#[test]
fn states_of_two_potentials_on_one_grid_have_their_elements() {
    let shift = 1.3_f64;
    let line = Coordinate::line(-8.0, 9.0, 1.0);
    let counts = [64];
    let grid = VibrationGrid::new(&[line], &counts).unwrap();
    let vibration = Vibration::new(&[line], 1.0).unwrap().with_options(states());
    let solve = |center: f64| {
        let energies: Vec<f64> = (grid.points().column(0).iter())
            .map(|x| 0.5 * (x - center).powi(2))
            .collect();
        vibration
            .lowest(
                VibrationPotential::Values {
                    counts: &counts,
                    energies: &energies,
                },
                4,
            )
            .unwrap()
            .states
            .unwrap()
    };
    let (own, other) = (solve(0.0), solve(shift));
    let overlaps = own.elements(&other, None).unwrap();
    let half = 0.5 * shift * shift;
    let mut poisson = (-half).exp();
    for n in 0..4 {
        assert!((overlaps[[0, n]].powi(2) - poisson).abs() < 1e-9);
        poisson *= half / (n as f64 + 1.0);
    }
    let points = grid.points();
    let x = own
        .elements(&own, Some(points.column(0)))
        .unwrap()
        .mapv(f64::abs);
    for n in 0..3 {
        assert!((x[[n, n + 1]] - (0.5 * (n as f64 + 1.0)).sqrt()).abs() < 1e-9);
        assert!(x[[n, n]] < 1e-9);
    }
    // The momentum takes a level to its neighbours too.
    let slopes = grid.derivative(0).unwrap().dot(&own.waves());
    let step = grid.weights()[0];
    let momentum = own.waves().t().dot(&slopes) * step;
    assert!((momentum[[0, 1]].abs() - 0.5_f64.sqrt()).abs() < 1e-9);

    let short = Vibration::new(&[Coordinate::line(-8.0, 8.0, 1.0)], 1.0)
        .unwrap()
        .with_options(states())
        .lowest(
            VibrationPotential::Function(&mut at(|q| 0.5 * q[0] * q[0])),
            1,
        )
        .unwrap();
    assert!(own.elements(&short.states.unwrap(), None).is_err());
}

/// The waves between the points, and the symmetry of a level from its wave at the
/// mirrored places.
#[test]
fn waves_are_known_at_every_place() {
    let ground = |x: f64| PI.powf(-0.25) * (-0.5 * x * x).exp();
    let coordinates = [
        Coordinate::line(-7.0, 7.0, 1.0),
        Coordinate::plane(7.0, 1.0),
    ];
    let found = Vibration::new(&coordinates, 1.0)
        .unwrap()
        .with_options(states())
        .lowest(
            VibrationPotential::Function(&mut at(|q| {
                0.5 * (q[0] * q[0] + 1.3 * 1.3 * q[1] * q[1])
            })),
            4,
        )
        .unwrap();
    let waves = found.states.unwrap();
    assert_eq!(waves.momenta(), [0, 0, 1]);
    let places = ndarray::arr2(&[[0.3, 0.0], [-0.4, 0.21], [1.1, 1.7], [9.0, 0.1]]);
    let there = waves.at(places.view()).unwrap();
    let in_plane = |r: f64| 2.6_f64.sqrt() * (-0.65 * r * r).exp();
    for (place, row) in places.rows().into_iter().zip(there.rows()) {
        let exact = match place[0] > 7.0 {
            true => 0.0,
            false => ground(place[0]) * in_plane(place[1]),
        };
        assert!((row[0] - exact).abs() < 1e-6, "{} {exact}", row[0]);
        // The turn has the factor r and none on the axis.
        let exact = exact * 1.3_f64.sqrt() * place[1];
        assert!((row[2].abs() - exact).abs() < 1e-6, "{} {exact}", row[2]);
    }
    let mut mirrored = waves.grid().points();
    mirrored.column_mut(0).mapv_inplace(|x| -x);
    let weights = waves.grid().weights();
    let image = waves.at(mirrored.view()).unwrap();
    let parity = (&waves.waves() * &image * weights.insert_axis(Axis(1))).sum_axis(Axis(0));
    for (own, exact) in parity.iter().zip([1.0, -1.0, 1.0]) {
        assert!((own - exact).abs() < 1e-8, "{parity}");
    }

    let turn = Vibration::new(&[Coordinate::periodic(0.0, 2.0 * PI, 1.0)], 1.0)
        .unwrap()
        .with_options(states())
        .lowest(
            VibrationPotential::Function(&mut at(|q| 3.0 * (1.0 - q[0].cos()))),
            3,
        )
        .unwrap()
        .states
        .unwrap();
    let place = turn.grid().points()[[2, 0]];
    let there = turn
        .at(ndarray::arr2(&[[place + 1e-13], [place + 4.0 * PI]]).view())
        .unwrap();
    for level in 0..3 {
        for row in 0..2 {
            assert!((there[[row, level]] - turn.waves()[[2, level]]).abs() < 1e-9);
        }
    }
}

#[test]
fn a_kinetic_matrix_and_a_slope_are_exact_for_the_waves_of_their_grid() {
    for count in [9, 10] {
        let turn = Coordinate::periodic(0.0, 2.0 * PI, 0.5);
        let grid = VibrationGrid::new(&[turn], &[count]).unwrap();
        let wave = grid.points().column(0).mapv(|x| (3.0 * x).sin());
        let slope = grid.points().column(0).mapv(|x| 3.0 * (3.0 * x).cos());
        let kinetic = grid.kinetic(0, 0, 1.0).unwrap().dot(&wave);
        assert!(
            (&kinetic - &(9.0 * &wave))
                .iter()
                .all(|own| own.abs() < 1e-11)
        );
        let found = grid.derivative(0).unwrap().dot(&wave);
        assert!((&found - &slope).iter().all(|own| own.abs() < 1e-11));
    }
}

#[test]
fn a_kinetic_matrix_of_a_plane_adds_no_level_below_those_of_its_momentum() {
    let grid = VibrationGrid::new(&[Coordinate::plane(8.0, 1.0)], &[40]).unwrap();
    for momentum in 0..6 {
        let mut matrix = grid.kinetic(0, momentum, 1.0).unwrap();
        for (i, r) in grid.along(0).unwrap().iter().enumerate() {
            matrix[[i, i]] += 0.5 * r * r;
        }
        let (levels, _) = rgsaddle::faer_eigh(&matrix).unwrap();
        for step in 0..4 {
            let exact = (momentum + 1 + 2 * step) as f64;
            let own = levels[step];
            assert!((own - exact).abs() < 1e-9, "{momentum}: {own} for {exact}");
        }
    }
}

#[test]
fn a_wall_and_values_that_are_none_are_told_apart() {
    let line = Vibration::new(&[Coordinate::line(-3.0, 5.0, 1.0)], 1.0).unwrap();
    // A wall at zero leaves the odd levels of the oscillator. The error is large, as the
    // waves of the grid have no edge, and it holds the difference.
    let mut half = at(|q| {
        if q[0] < 0.0 {
            f64::INFINITY
        } else {
            0.5 * q[0] * q[0]
        }
    });
    let level = line
        .lowest(VibrationPotential::Function(&mut half), 1)
        .unwrap()
        .levels[0];
    assert!((level.energy - 1.5).abs() <= level.error, "{level:?}");
    for bad in [f64::NAN, f64::NEG_INFINITY] {
        let found = line.lowest(VibrationPotential::Function(&mut at(|_| bad)), 1);
        assert!(matches!(found, Err(SaddleError::NonFinite(_))));
    }
    let walls = line.lowest(VibrationPotential::Function(&mut at(|_| f64::INFINITY)), 1);
    assert!(refusal(walls).contains("a wall in the whole range"));
}

/// Energies at the points of a grid of one coordinate.
fn sampled(coordinate: Coordinate, count: usize, of: impl Fn(f64) -> f64) -> Vec<f64> {
    let grid = VibrationGrid::new(&[coordinate], &[count]).unwrap();
    grid.points().column(0).iter().map(|x| of(*x)).collect()
}

#[test]
fn a_wall_between_given_points_is_in_the_error() {
    // The zeros of the Bessel functions J0, J1 and J2 give the levels of a disc.
    let zeros = [
        2.404_825_557_695_773,
        3.831_705_970_207_512,
        5.135_622_301_840_683,
    ];
    for step in 0..40 {
        let wall = 2.0 + 0.05 * f64::from(step);
        let within = |x: f64| {
            if (0.0..wall).contains(&x) {
                0.0
            } else {
                f64::INFINITY
            }
        };
        let box_levels = [1.0, 2.0, 3.0].map(|n| 0.5 * (n * PI / wall).powi(2));
        let disc_levels = zeros.map(|zero| 0.5 * (zero / wall).powi(2));
        for (coordinate, states, exact) in [
            (Coordinate::line(-1.3, 5.0, 1.0), 3, box_levels),
            (Coordinate::plane(5.0, 1.0), 5, disc_levels),
        ] {
            for count in [60, 200] {
                let energies = sampled(coordinate, count, within);
                let values = VibrationPotential::Values {
                    counts: &[count],
                    energies: &energies,
                };
                let vibration = Vibration::new(&[coordinate], 1.0).unwrap();
                let found = vibration.lowest(values, states).unwrap();
                check(&found, &exact, f64::INFINITY);
            }
        }
    }
}

#[test]
fn a_wall_at_the_seam_of_a_period_is_in_the_error() {
    // A slope that starts at a wall has levels at the zeros of the Airy function. Its wave
    // comes to this wall only, and the wall before it is 0.6 wide.
    let zeros = [
        2.338_107_410_459_767,
        4.087_949_444_130_97,
        5.520_559_828_095_551,
    ];
    let force = 30.0_f64;
    let exact = zeros.map(|zero| zero * (0.5 * force * force).cbrt());
    let turn = Coordinate::periodic(0.0, 2.0 * PI, 1.0);
    let vibration = Vibration::new(&[turn], 1.0).unwrap();
    for step in -10..=10 {
        let wall = 0.01 * f64::from(step);
        let slope = |x: f64| {
            let away = (x - wall).rem_euclid(2.0 * PI);
            if away < 2.0 * PI - 0.6 {
                force * away
            } else {
                f64::INFINITY
            }
        };
        for count in [61, 201] {
            let energies = sampled(turn, count, slope);
            let values = VibrationPotential::Values {
                counts: &[count],
                energies: &energies,
            };
            check(&vibration.lowest(values, 3).unwrap(), &exact, f64::INFINITY);
        }
        let mut function = at(|q| slope(q[0]));
        let function = VibrationPotential::Function(&mut function);
        check(
            &vibration.lowest(function, 3).unwrap(),
            &exact,
            f64::INFINITY,
        );
    }
}

#[test]
fn a_wall_that_no_wave_reaches_adds_no_error() {
    let capped = |x: f64| {
        let spring = 0.5 * x * x;
        if spring > 40.0 { f64::INFINITY } else { spring }
    };
    for (coordinate, states, exact) in [
        (Coordinate::line(-10.0, 10.0, 1.0), 4, [0.5, 1.5, 2.5, 3.5]),
        // The third energy has the momenta zero and two.
        (Coordinate::plane(10.0, 1.0), 6, [1.0, 2.0, 3.0, 3.0]),
    ] {
        let energies = sampled(coordinate, 90, capped);
        let values = VibrationPotential::Values {
            counts: &[90],
            energies: &energies,
        };
        let vibration = Vibration::new(&[coordinate], 1.0).unwrap();
        check(&vibration.lowest(values, states).unwrap(), &exact, 1e-9);
    }
}

#[test]
fn a_function_with_a_wall_in_a_plane_is_refused() {
    let disc = Vibration::new(&[Coordinate::plane(5.0, 1.0)], 1.0).unwrap();
    for beyond in [40.0, f64::INFINITY] {
        let mut well = at(|q| if q[0] < 3.1 { 0.0 } else { beyond });
        let reason = refusal(disc.lowest(VibrationPotential::Function(&mut well), 1));
        assert!(reason.contains("The range is not enough"), "{reason}");
    }
}

#[test]
fn more_levels_than_the_classical_number_are_refused() {
    let turn = Vibration::new(&[Coordinate::periodic(0.0, 2.0 * PI, 1.0)], 1.0).unwrap();
    let mut wells = at(|q| 40.0 * (1.0 - (3.0 * q[0]).cos()));
    let lowest = turn
        .lowest(VibrationPotential::Function(&mut wells), 3)
        .unwrap();
    let above = lowest.levels[2].energy + 1e-3;
    for (most, is_enough) in [(2, false), (3, true)] {
        let limited =
            (turn.clone()).with_options(VibrationOptions::default().with_max_levels(most));
        let found = limited.below(VibrationPotential::Function(&mut wells), above);
        if is_enough {
            assert_eq!(found.unwrap().levels.len(), 3);
        } else {
            let reason = refusal(found);
            assert!(reason.contains("3 levels are below"), "{reason}");
        }
    }
}

#[test]
fn limits_of_a_grid_are_named() {
    let line = Coordinate::line(-6.0, 6.0, 1.0);
    let mut energy = at(|q| 0.5 * q.iter().map(|x| x * x).sum::<f64>());
    let few = VibrationOptions::default().with_max_points(100);
    let two = Vibration::new(&[line, line], 1.0).unwrap();
    let reason = refusal(
        two.clone()
            .with_options(few)
            .lowest(VibrationPotential::Function(&mut energy), 20),
    );
    assert!(reason.contains("max_points is 100"), "{reason}");
    // Where the points end the growth, the error says how good the levels are.
    let some = VibrationOptions::default().with_max_points(150);
    let found = two
        .with_options(some)
        .lowest(VibrationPotential::Function(&mut energy), 1)
        .unwrap();
    let level = found.levels[0];
    assert!(level.error > 1e-7);
    assert!((level.energy - 1.0).abs() <= level.error, "{level:?}");
    let one = Vibration::new(&[line], 1.0)
        .unwrap()
        .with_options(VibrationOptions::default().with_max_levels(3));
    assert!(
        refusal(one.below(VibrationPotential::Function(&mut energy), 9.0))
            .contains("max_levels is 3")
    );
    assert!(
        one.below(VibrationPotential::Function(&mut energy), 0.2)
            .unwrap()
            .levels
            .is_empty()
    );
    for coordinates in [
        vec![],
        vec![Coordinate::line(1.0, 1.0, 1.0)],
        vec![Coordinate::line(0.0, 1.0, 0.0)],
        vec![Coordinate::plane(1.0, 1.0); 2],
        vec![line; 4],
    ] {
        assert!(Vibration::new(&coordinates, 1.0).is_err());
    }
}

#[test]
fn a_long_range_does_not_refuse_a_level_near_one_end() {
    // One twentieth of this range reaches from the lower end into the well.
    let line = Coordinate::line(-1.5, 14.0, MASS);
    let mut energy = at(|q| morse(q[0]));
    let found = Vibration::new(&[line], 1.0)
        .unwrap()
        .lowest(VibrationPotential::Function(&mut energy), 5)
        .unwrap();
    let exact: Vec<f64> = (0..5).map(morse_level).collect();
    check(&found, &exact, 1e-8);
}

#[test]
fn a_plane_keeps_its_digits_on_many_points() {
    let plane = Coordinate::plane(7.8, 1.0);
    let vibration = Vibration::new(&[plane], 1.0).unwrap();
    for count in [40, 300] {
        let energies = VibrationGrid::new(&[plane], &[count])
            .unwrap()
            .points()
            .column(0)
            .mapv(|r| 0.5 * r * r)
            .to_vec();
        let values = VibrationPotential::Values {
            counts: &[count],
            energies: &energies,
        };
        let found = vibration.lowest(values, 6).unwrap();
        for (level, exact) in found.levels.iter().zip([1.0, 2.0, 3.0, 3.0]) {
            let off = (level.energy - exact).abs();
            assert!(off <= level.error.min(3e-11), "{count} points: {off:.1e}");
        }
    }
}
