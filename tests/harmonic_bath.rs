//! Closed forms, refusals and the discretized bath, beside the subspace bounds.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    BathKernel, BathModel, BathPotential, CyclicChain, DiscreteOscillators, HarmonicReference,
    MemoryFriction, MetastableWell, ParabolicBarrier, PathSurface, PointSurface, RateWeights,
    ReferenceDiscretization, RigidMotion, RingAction, RingClosure, RingSample, SaddleError,
    bound_kernel, bound_response, coordinate_gradient, coordinate_hessian, crossover_temperature,
    discretize_drude, explicit_relaxed_kernel, harmonic_well_ratio, influence, log_escape_rate,
    log_escape_rate_with_kernel, log_rate_sensitivity, matsubara_shifts, mode_weight,
    oscillator_kernel, project_ring, require_orbit, ring_matrix, wolynes_factor,
};
use rgmin::small_eigen::symmetric_eigh;

#[path = "common/rings.rs"]
mod rings;

fn barrier() -> ParabolicBarrier {
    ParabolicBarrier::new(1.0, 1.0, 2.0).unwrap()
}

fn relative(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0)
}

fn min_eigenvalue(matrix: &Array2<f64>) -> f64 {
    let n = matrix.nrows();
    let symmetric: Vec<f64> = (0..n)
        .flat_map(|row| {
            (0..n).map(move |column| 0.5 * (matrix[(row, column)] + matrix[(column, row)]))
        })
        .collect();
    symmetric_eigh(&symmetric, n).unwrap().values[0]
}

fn dense_bath() -> (Array2<f64>, Array2<f64>) {
    let n = 6;
    let r = 2;
    let mut factor = Array2::zeros((n, n));
    let mut coupling = Array2::zeros((n, r));
    for row in 0..n {
        factor[(row, row)] = 0.4 + 0.04 * row as f64;
        if row > 0 {
            factor[(row, row - 1)] = 0.17;
        }
        for column in 0..r {
            coupling[(row, column)] = (0.19 * (row + 1) as f64 * (column + 1) as f64).sin()
                + 0.1 * (0.31 * (row + column + 1) as f64).cos();
        }
    }
    let stiffness = factor.dot(&factor.t()) + 0.3 * Array2::eye(n);
    (stiffness, coupling)
}

#[test]
fn an_undamped_wolynes_factor_is_the_sinh_ratio() {
    let memory = MemoryFriction::Ohmic { friction: 0.0 };
    let temperature = 0.4;
    let factor = wolynes_factor(memory, barrier(), temperature, 1.0, 1.0).unwrap();
    let beta = 1.0 / temperature;
    let expected = (beta / 2.0).sinh() / (beta / 2.0).sin();
    assert!(
        relative(factor, expected) < 1e-12,
        "{factor} versus {expected}"
    );
}

#[test]
fn an_ohmic_wolynes_factor_matches_the_real_gamma_ratio() {
    // python3 -c "import math; w0=wb=1; g=3; T=0.2; nu=2*math.pi*T; a=g/nu; bw=(w0/nu)**2; bb=-(wb/nu)**2
    // def roots(b):
    //     s=math.sqrt(a*a-4*b); return (a+s)/2,(a-s)/2
    // rw,rb=roots(bw),roots(bb)
    // print(math.lgamma(1+rb[0])+math.lgamma(1+rb[1])-math.lgamma(1+rw[0])-math.lgamma(1+rw[1]))"
    // printed 0.8761013136894442
    let memory = MemoryFriction::Ohmic { friction: 3.0 };
    let factor = wolynes_factor(memory, barrier(), 0.2, 1.0, 1.0).unwrap();
    let expected = 0.8761013136894442_f64.exp();
    assert!(
        relative(factor, expected) < 1e-12,
        "{factor} versus {expected}"
    );
}

#[test]
fn an_ohmic_rate_matches_the_gamma_ratio_above_crossover() {
    // Logarithms of Gamma(1+beta)/Gamma(1+alpha) for the ohmic roots, from
    // python3 with mpmath.loggamma at 50 decimals. The same call at friction
    // 3 and temperature 0.2 reprints 0.87610131368944425, the value above.
    // Temperatures are 2, 3, 4, 5 and 8 times 1/(2 pi), then 100 times for
    // the classical comparison. Frictions are 0, 0.5, 2 and 10.
    let logs: [(f64, f64, f64); 20] = [
        (0.0, 2.0, 0.833_473_703_663_013_5),
        (0.0, 3.0, 0.36647809971597456),
        (0.0, 4.0, 0.205_782_724_453_494_7),
        (0.0, 5.0, 0.131_638_173_032_779_9),
        (0.0, 8.0, 0.051_406_777_199_169_43),
        (0.5, 2.0, 0.705_118_191_099_162_5),
        (0.5, 3.0, 0.327_375_851_822_750_5),
        (0.5, 4.0, 0.18883989542635082),
        (0.5, 5.0, 0.12280130392000436),
        (0.5, 8.0, 0.049_183_248_276_999_3),
        (2.0, 2.0, 0.501_370_684_445_790_6),
        (2.0, 3.0, 0.25319873296024936),
        (2.0, 4.0, 0.15347616887913643),
        (2.0, 5.0, 0.103_182_218_148_677_5),
        (2.0, 8.0, 0.043721600043507496),
        (10.0, 2.0, 0.22838654339940254),
        (10.0, 3.0, 0.12826241039048136),
        (10.0, 4.0, 0.084_022_686_449_196_04),
        (10.0, 5.0, 0.060_001_681_224_821_67),
        (10.0, 8.0, 0.028744287463620496),
    ];
    let mut worst_factor = 0.0_f64;
    let mut worst_rate = 0.0_f64;
    for (friction, multiple, log_xi) in logs {
        let memory = MemoryFriction::Ohmic { friction };
        let temperature = multiple / (2.0 * std::f64::consts::PI);
        let factor = wolynes_factor(memory, barrier(), temperature, 1.0, 1.0).unwrap();
        worst_factor = worst_factor.max(relative(factor, log_xi.exp()));
        let reactive = -0.5 * friction + (0.25 * friction * friction + 1.0).sqrt();
        let classical =
            (1.0 / (2.0 * std::f64::consts::PI)).ln() + reactive.ln() - 2.0 / temperature;
        let rate = log_escape_rate(memory, barrier(), temperature, 1.0, 1.0).unwrap();
        worst_rate = worst_rate.max(relative(rate.exp(), (classical + log_xi).exp()));
    }
    let classical_logs: [(f64, f64); 4] = [
        (0.0, 0.000328986814047874),
        (0.5, 0.000_327_790_142_954_246),
        (2.0, 0.000_324_263_545_092_980_1),
        (10.0, 0.00030692144949183095),
    ];
    let mut worst_classical = 0.0_f64;
    for (friction, log_xi) in classical_logs {
        let memory = MemoryFriction::Ohmic { friction };
        let temperature = 100.0 / (2.0 * std::f64::consts::PI);
        let factor = wolynes_factor(memory, barrier(), temperature, 1.0, 1.0).unwrap();
        let rate = log_escape_rate(memory, barrier(), temperature, 1.0, 1.0).unwrap();
        let reactive = -0.5 * friction + (0.25 * friction * friction + 1.0).sqrt();
        let classical =
            (1.0 / (2.0 * std::f64::consts::PI)).ln() + reactive.ln() - 2.0 / temperature;
        worst_factor = worst_factor.max(relative(factor, log_xi.exp()));
        worst_classical = worst_classical.max((rate - classical - log_xi).abs());
    }
    eprintln!(
        "ohmic gamma: worst factor {worst_factor:.16e} worst rate {worst_rate:.16e} worst classical gap {worst_classical:.16e}"
    );
    assert!(worst_factor <= 1e-12, "{worst_factor}");
    assert!(worst_rate <= 1e-12, "{worst_rate}");
    assert!(worst_classical <= 1e-12, "{worst_classical}");
}

#[test]
fn a_strong_friction_or_a_large_cutoff_keeps_every_digit_of_the_product() {
    // Sums of mpmath.loggamma over the roots of the factors, at 40 decimals.
    // The friction, or the cutoff, lies far above the factors that are
    // multiplied, so the integral over the rest carries the answer.
    let ohmic = |friction| MemoryFriction::Ohmic { friction };
    let drude = |friction, cutoff| MemoryFriction::Drude { friction, cutoff };
    for (memory, temperature, expected) in [
        (ohmic(100.0), 0.003, 9.853768344639569),
        (ohmic(1e4), 3e-5, 19.6262588275259),
        (drude(100.0, 1e4), 0.003, 9.86403493221672),
        (drude(1.0, 1e6), 0.2, 1.4000393899257484),
    ] {
        let rate = log_escape_rate(memory, barrier(), temperature, 1.0, 1.0).unwrap();
        let reactive =
            2.0 * std::f64::consts::PI * crossover_temperature(memory, 1.0, 1.0, 1.0).unwrap();
        let classical = (reactive / (2.0 * std::f64::consts::PI)).ln() - 2.0 / temperature;
        // The Boltzmann exponent is the large term here, and it is rounded.
        let room = 4.0 * f64::EPSILON * (expected + 2.0 / temperature);
        assert!(
            (rate - classical - expected).abs() <= room,
            "{memory:?}: {} against {expected}",
            rate - classical
        );
    }
    for (cutoff, expected) in [(10.0, -1.6766449532150838), (1e6, -10.625251908730478)] {
        let ratio = harmonic_well_ratio(drude(1.0, cutoff), 1.0, 0.2, 1.0, 1.0).unwrap();
        assert!(
            (ratio.ln() - expected).abs() <= 1e-14,
            "cutoff {cutoff}: {} against {expected}",
            ratio.ln()
        );
    }
}

#[test]
fn the_rate_is_refused_at_and_below_the_crossover() {
    for friction in [0.0, 0.5, 2.0, 10.0] {
        let memory = MemoryFriction::Ohmic { friction };
        let crossover = crossover_temperature(memory, 1.0, 1.0, 1.0).unwrap();
        assert!(log_escape_rate(memory, barrier(), crossover, 1.0, 1.0).is_err());
        assert!(wolynes_factor(memory, barrier(), crossover, 1.0, 1.0).is_err());
        assert!(log_escape_rate(memory, barrier(), crossover * 0.5, 1.0, 1.0).is_err());
        assert!(wolynes_factor(memory, barrier(), crossover * 0.5, 1.0, 1.0).is_err());
    }
}

#[test]
fn the_ohmic_crossover_is_the_positive_quadratic_root() {
    let friction = 0.7;
    let frequency = 1.3;
    let temperature =
        crossover_temperature(MemoryFriction::Ohmic { friction }, frequency, 1.0, 1.0).unwrap();
    let mu = -0.5 * friction + (0.25 * friction * friction + frequency * frequency).sqrt();
    assert!(relative(temperature, mu / (2.0 * std::f64::consts::PI)) < 1e-14);
}

#[test]
fn the_drude_crossover_solves_the_cubic() {
    let memory = MemoryFriction::Drude {
        friction: 0.8,
        cutoff: 4.0,
    };
    let temperature = crossover_temperature(memory, 1.0, 1.0, 1.0).unwrap();
    let mu = temperature * 2.0 * std::f64::consts::PI;
    let gamma = memory.laplace(mu).unwrap();
    assert!((mu * mu + mu * gamma - 1.0).abs() < 1e-12);
    // The same root from a bisection in python3, printed as 0.71675119990388003.
    assert!(relative(mu, 0.716_751_199_903_88) < 1e-12);
}

#[test]
fn a_non_normalizable_or_illegal_bath_is_refused() {
    let ohmic = MemoryFriction::Ohmic { friction: 1.0 };
    assert!(ohmic.kernel(1.0).is_err());
    assert!(discretize_drude(1.0, 1.0, 4).is_ok());
    assert!(
        MemoryFriction::Ohmic { friction: -0.1 }
            .laplace(1.0)
            .is_err()
    );
    assert!(
        MemoryFriction::Drude {
            friction: 0.2,
            cutoff: 0.0
        }
        .laplace(1.0)
        .is_err()
    );
    assert!(
        MemoryFriction::Drude {
            friction: 0.2,
            cutoff: 1.0
        }
        .laplace(0.0)
        .is_err()
    );
    assert!(DiscreteOscillators::new(vec![0.0, 1.0], vec![1.0, 1.0]).is_err());
    assert!(DiscreteOscillators::new(vec![1.0], vec![-0.2]).is_err());
    assert!(wolynes_factor(ohmic, barrier(), 0.01, 1.0, 1.0).is_err());
}

#[test]
fn a_drude_kernel_is_positive_at_every_matsubara_frequency() {
    let memory = MemoryFriction::Drude {
        friction: 0.4,
        cutoff: 2.5,
    };
    let shifts = matsubara_shifts(12, 0.2, 1.0).unwrap();
    assert_eq!(shifts[0], 0.0);
    assert_eq!(memory.kernel(0.0).unwrap(), 0.0);
    for shift in shifts.iter().skip(1) {
        let kernel = memory.kernel(shift.sqrt()).unwrap();
        assert!(kernel > 0.0, "{kernel}");
    }
}

#[test]
fn without_coupling_the_rate_is_the_undamped_rate() {
    let quiet = MemoryFriction::Drude {
        friction: 0.0,
        cutoff: 3.0,
    };
    let bare = MemoryFriction::Ohmic { friction: 0.0 };
    let temperature = 0.5;
    let with_cutoff = log_escape_rate(quiet, barrier(), temperature, 1.0, 1.0).unwrap();
    let without = log_escape_rate(bare, barrier(), temperature, 1.0, 1.0).unwrap();
    assert!(relative(with_cutoff, without) < 1e-12);
    let beta = 1.0 / temperature;
    let xi = (beta / 2.0).sinh() / (beta / 2.0).sin();
    let expected = (1.0 / (2.0 * std::f64::consts::PI)).ln() + xi.ln() - beta * 2.0;
    assert!(
        relative(without, expected) < 1e-12,
        "{without} versus {expected}"
    );
}

#[test]
fn a_frictionless_well_ratio_is_one_and_friction_lowers_it() {
    let quiet = MemoryFriction::Drude {
        friction: 0.0,
        cutoff: 2.0,
    };
    let ratio = harmonic_well_ratio(quiet, 1.2, 0.4, 1.0, 1.0).unwrap();
    assert!((ratio - 1.0).abs() < 1e-12);
    let damped = MemoryFriction::Drude {
        friction: 0.6,
        cutoff: 2.0,
    };
    let lowered = harmonic_well_ratio(damped, 1.2, 0.4, 1.0, 1.0).unwrap();
    assert!(lowered < 1.0);
    assert!(lowered > 0.0);
}

#[test]
fn eight_to_sixty_four_modes_approach_the_integrated_rate() {
    let friction = 0.8;
    let cutoff = 2.0;
    let memory = MemoryFriction::Drude { friction, cutoff };
    let temperature = 0.35;
    let closed = log_escape_rate(memory, barrier(), temperature, 1.0, 1.0).unwrap();
    let mut errors = Vec::new();
    for modes in [8_usize, 16, 32, 64] {
        let bath = discretize_drude(friction, cutoff, modes).unwrap();
        let discrete = log_escape_rate_with_kernel(
            |shift| oscillator_kernel(&bath, shift),
            barrier(),
            temperature,
            1.0,
            1.0,
        )
        .unwrap();
        let gap = (discrete - closed).abs();
        let sample = 1.7_f64;
        let summed = oscillator_kernel(&bath, sample).unwrap();
        let couplings: Vec<f64> = bath
            .coupling_squared
            .iter()
            .map(|value| value.sqrt())
            .collect();
        let eliminated =
            explicit_relaxed_kernel(&bath.frequencies, &couplings, sample * sample).unwrap();
        assert!(
            (eliminated - summed).abs() <= 1e-11 * summed.abs().max(1.0),
            "modes {modes}: schur {eliminated} sum {summed}"
        );
        errors.push(gap);
    }
    eprintln!("discretization |ln k| gaps at 8, 16, 32, 64 modes: {errors:?}");
    assert!(errors[0] < 1e-5);
    assert!(errors[1] < 1e-10);
    // From 32 modes on, what is left is the rounding of the two logarithms.
    assert!(errors[2] < 1e-14);
    assert!(errors[3] < 1e-14);
}

#[test]
fn a_complete_basis_reproduces_the_response_and_the_embedding() {
    let (stiffness, coupling) = dense_bath();
    let model = BathModel::new(stiffness.clone(), coupling.clone()).unwrap();
    let shift = 0.8;
    let response = model.response(shift).unwrap();
    let transfer = model.hamiltonian_transfer(shift).unwrap();
    let scale = response
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    let gap = (&transfer - &response)
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    assert!(gap <= 2e-10 * scale.max(1.0), "{gap}");
    let bounds = bound_response(
        coupling,
        Array2::eye(stiffness.nrows()),
        stiffness,
        0.3,
        shift,
    )
    .unwrap();
    let lower_gap = (&bounds.lower - &response)
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    let upper_gap = (&bounds.upper - &response)
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    assert!(lower_gap <= 1e-11 * scale.max(1.0));
    assert!(upper_gap <= 1e-11 * scale.max(1.0));
}

#[test]
fn subspace_bounds_stay_ordered_and_respect_coupling_units() {
    let (stiffness, coupling) = dense_bath();
    let n = stiffness.nrows();
    let m = 3;
    let mut basis = Array2::zeros((n, m));
    for row in 0..m {
        basis[(row, row)] = 1.0;
    }
    // The coupling of dense_bath is not inside this coordinate subspace, so
    // rebuild it there. The action is still the full stiffness on the basis.
    let reduced = coupling.slice(ndarray::s![..m, ..]).to_owned();
    let mut embedded = Array2::zeros((n, reduced.ncols()));
    for row in 0..m {
        for column in 0..reduced.ncols() {
            embedded[(row, column)] = reduced[(row, column)];
        }
    }
    let action = stiffness.dot(&basis);
    let shift = 0.5;
    let alpha = 0.3;
    let bounds = bound_response(
        embedded.clone(),
        basis.clone(),
        action.clone(),
        alpha,
        shift,
    )
    .unwrap();
    let model = BathModel::new(stiffness, embedded.clone()).unwrap();
    let exact = model.response(shift).unwrap();
    assert!(min_eigenvalue(&(&exact - &bounds.lower)) >= -1e-9);
    assert!(min_eigenvalue(&(&bounds.upper - &exact)) >= -1e-9);
    let mut units = Array2::eye(embedded.ncols());
    units[(0, 0)] = 1e-3;
    let scaled_coupling = embedded.dot(&units);
    let scaled = bound_response(scaled_coupling, basis, action, alpha, shift).unwrap();
    let undo = Array2::from_diag(&units.diag().mapv(|value| 1.0 / value));
    let restored = undo.dot(&scaled.lower).dot(&undo);
    let width = bounds
        .lower
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()))
        .max(1.0);
    let change = (&restored - &bounds.lower)
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    assert!(change <= 1e-10 * width, "{change}");
}

#[test]
fn a_stiff_relaxed_oscillator_matches_the_closed_form() {
    // One oscillator, A = 1e8, s = 1e-6, C = 1. The closed form is
    // s / (A (A + s)). The relative error is measured against that value.
    let stiffness = 1.0e8;
    let shift = 1.0e-6;
    let coupling = Array2::from_elem((1, 1), 1.0);
    let shifts = Array1::from_vec(vec![0.0, shift]);
    let kernel = bound_kernel(
        BathPotential::Relaxed,
        coupling,
        Array2::eye(1),
        Array2::from_elem((1, 1), stiffness),
        stiffness,
        &shifts,
    )
    .unwrap();
    let closed = shift / (stiffness * (stiffness + shift));
    let found = kernel.lower[1][(0, 0)];
    let error = (found - closed).abs() / closed.abs();
    eprintln!(
        "stiff relaxed oscillator: found {found:.16e} closed {closed:.16e} relative {error:.16e}"
    );
    // SpdFactor bounds one solve by 8 u. The product uses one solve with A and
    // one with A + s, so the relative room is 16 u.
    assert!(
        error <= 16.0 * f64::EPSILON,
        "relative error {error} against {closed}"
    );
}

#[test]
fn a_relaxed_kernel_vanishes_on_the_centroid_and_the_ring_map_is_an_adjoint() {
    let (stiffness, coupling) = dense_bath();
    let beads = 6;
    let shifts = matsubara_shifts(beads, 0.35, 1.0).unwrap();
    let kernel = bound_kernel(
        BathPotential::Relaxed,
        coupling,
        Array2::eye(stiffness.nrows()),
        stiffness,
        0.3,
        &shifts,
    )
    .unwrap();
    assert!(kernel.lower[0].iter().all(|value| *value == 0.0));
    assert!(min_eigenvalue(&kernel.lower[1]) > 0.0);
    let blocks = kernel.midpoint();
    let matrix = ring_matrix(&blocks, beads).unwrap();
    let mut weight = Array2::zeros(matrix.dim());
    for row in 0..weight.nrows() {
        weight[(row, row)] = 0.2 + 0.01 * row as f64;
        if row + 1 < weight.nrows() {
            weight[(row, row + 1)] = 0.03;
            weight[(row + 1, row)] = 0.03;
        }
    }
    let projected = project_ring(&weight, beads, blocks[0].nrows()).unwrap();
    let direct = (weight.clone() * matrix).sum();
    let mut adjoint = 0.0;
    for (block, mode) in blocks.iter().zip(projected.iter()) {
        adjoint += (mode * block).sum();
    }
    assert!((direct - adjoint).abs() <= 1e-11 * direct.abs().max(1.0));
    let _ = mode_weight(1, 2, beads).unwrap();
}

#[test]
fn the_influence_matches_the_joint_gaussian() {
    let mut reference = Array2::zeros((5, 5));
    for row in 0..5 {
        for column in 0..5 {
            reference[(row, column)] = if row == column {
                2.0 + 0.1 * row as f64
            } else {
                0.01 / (1.0 + (row as isize - column as isize).unsigned_abs() as f64)
            };
        }
    }
    let mut projection = Array2::zeros((5, 3));
    for row in 0..5 {
        for column in 0..3 {
            projection[(row, column)] = if row == column { 1.0 } else { 0.0 }
                + 0.1 * (column + 1) as f64 / (row + 1) as f64;
        }
    }
    let mut curvature = Array2::zeros((3, 3));
    for row in 0..3 {
        for column in 0..3 {
            curvature[(row, column)] = if row == column {
                if row == 1 { 0.4 } else { -0.15 }
            } else {
                0.02 / (1.0 + (row as isize - column as isize).unsigned_abs() as f64)
            };
        }
    }
    let source = Array1::from(vec![0.1, 0.2, 0.3]);
    let hbar = 0.73;
    let solved = rginstanton::BathModel::new(reference.clone(), projection.clone())
        .unwrap()
        .response(0.0)
        .unwrap();
    let result = influence(solved, curvature.clone(), source.clone(), hbar).unwrap();
    let full = &reference + &projection.dot(&curvature).dot(&projection.t());
    let force = projection.dot(&source);
    let n = full.nrows();
    let spectrum = symmetric_eigh(&full.iter().copied().collect::<Vec<_>>(), n).unwrap();
    let reference_spectrum = symmetric_eigh(
        &reference.iter().copied().collect::<Vec<_>>(),
        reference.nrows(),
    )
    .unwrap();
    let log_det: f64 = spectrum.values.iter().map(|value| value.ln()).sum::<f64>()
        - reference_spectrum
            .values
            .iter()
            .map(|value| value.ln())
            .sum::<f64>();
    let inverse = {
        let mut matrix = Array2::zeros((n, n));
        for mode in 0..n {
            let scale = 1.0 / spectrum.values[mode];
            for row in 0..n {
                for column in 0..n {
                    matrix[(row, column)] += spectrum.vectors[row * n + mode]
                        * scale
                        * spectrum.vectors[column * n + mode];
                }
            }
        }
        matrix
    };
    let expected_action = -0.5 * force.dot(&inverse).dot(&force) + 0.5 * hbar * log_det;
    assert!(relative(result.action, expected_action) < 2e-12);
    let expected_mean = -projection.t().dot(&inverse).dot(&force);
    let mean_gap = (&result.mean - &expected_mean)
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    assert!(mean_gap < 2e-12);
    let identity = Array2::eye(3);
    let derivative: Array2<f64> = 0.2 * &identity + 0.1 * &curvature;
    let slope = coordinate_gradient(&result, derivative.clone(), 0.3 * &source, hbar).unwrap();
    assert!(slope.is_finite());
    let mixed = coordinate_hessian(
        &result,
        derivative.clone(),
        0.3 * &source,
        derivative.clone(),
        0.3 * &source,
        Array2::zeros((3, 3)),
        Array1::zeros(3),
        hbar,
    )
    .unwrap();
    assert!(mixed < 0.0);
}

#[test]
fn a_singular_embedding_reports_the_pivot_column() {
    // The pencil at shift 1 is [[1, -1], [-1, 1]]. Its first pivot is 1 and
    // the Schur complement is 0, which is at the relative-zero tolerance.
    let model = BathModel::new(array![[-1.0]], array![[1.0]]).unwrap();
    let error = model.hamiltonian_transfer(1.0).unwrap_err();
    eprintln!("singular embedding: {error:?}");
    assert!(
        matches!(error, rginstanton::SaddleError::Singular(1)),
        "caller sees {error:?}"
    );
}

#[test]
fn an_unresolved_residual_direction_stays_inside_the_bound() {
    // The two residual columns share one large direction and differ by `small`.
    // `large` is 2^26, so the Gram entries are 2^52 and one ulp there is 1.
    // The split `small^2` is below that ulp and does not survive the spectrum.
    // Gershgorin puts every disk of `stiffness` at or above 1 after the diagonal
    // shift `2 * large + 1`, which is the declared spectral bound.
    let large = 1.0 / f64::EPSILON.sqrt();
    let small = 0.25;
    let shift_to_bound = 2.0 * large + 1.0;
    let mut stiffness = Array2::zeros((4, 4));
    stiffness[(0, 0)] = 1.0 + shift_to_bound;
    stiffness[(1, 1)] = 1.0 + shift_to_bound;
    stiffness[(2, 2)] = shift_to_bound;
    stiffness[(3, 3)] = shift_to_bound;
    stiffness[(0, 2)] = large;
    stiffness[(2, 0)] = large;
    stiffness[(1, 2)] = large;
    stiffness[(2, 1)] = large;
    stiffness[(1, 3)] = small;
    stiffness[(3, 1)] = small;
    let mut coupling = Array2::zeros((4, 1));
    coupling[(1, 0)] = 1.0;
    let mut basis = Array2::zeros((4, 2));
    basis[(0, 0)] = 1.0;
    basis[(1, 1)] = 1.0;
    let action = stiffness.dot(&basis);
    let shift = 1.0;
    let bounds = bound_response(coupling.clone(), basis, action, 1.0, shift).unwrap();
    let once = exact_solve(&exact_lower(&stiffness, shift), &coupling);
    let mut exact = 0.0;
    for row in 0..4 {
        exact += coupling[(row, 0)] * once[(row, 0)];
    }
    let scale = exact.abs().max(1.0);
    let room = rgsaddle::relative_zero_tolerance(scale, 1);
    let norm = bounds
        .residual_singular_values
        .iter()
        .fold(0.0_f64, |best, value| best.max(*value));
    eprintln!(
        "unresolved residual: singular {:?} norm {norm:.16e} exact {exact:.16e} lower {:.16e} upper {:.16e} room {room:.16e}",
        bounds.residual_singular_values,
        bounds.lower[(0, 0)],
        bounds.upper[(0, 0)]
    );
    assert!(
        bounds
            .residual_singular_values
            .iter()
            .any(|value| *value <= f64::EPSILON.sqrt() * norm),
        "every residual direction was resolved"
    );
    assert!(exact - bounds.lower[(0, 0)] >= -room);
    assert!(bounds.upper[(0, 0)] - exact >= -room);
}

/// Unit interval coordinate of the Weyl sequence with the golden-ratio step.
fn weyl(index: u64) -> f64 {
    let step = (5.0_f64.sqrt() - 1.0) / 2.0;
    (index as f64 * step).fract()
}

fn exact_lower(matrix: &Array2<f64>, shift: f64) -> Vec<f64> {
    let n = matrix.nrows();
    let mut lower = vec![0.0; n * n];
    for column in 0..n {
        for row in column..n {
            let mut left = vec![0.0; column];
            let mut right = vec![0.0; column];
            for k in 0..column {
                left[k] = lower[row * n + k];
                right[k] = lower[column * n + k];
            }
            let product = if column == 0 {
                0.0
            } else {
                rgsafemath_core::exact_dot_f64(&left, &right)
            };
            let mut value = 0.5 * (matrix[(row, column)] + matrix[(column, row)]) - product;
            if row == column {
                value += shift;
                lower[column * n + column] = value.sqrt();
            } else {
                lower[row * n + column] = value / lower[column * n + column];
            }
        }
    }
    lower
}

fn exact_solve(lower: &[f64], rhs: &Array2<f64>) -> Array2<f64> {
    let n = rhs.nrows();
    let mut solved = rhs.clone();
    for column in 0..rhs.ncols() {
        for row in 0..n {
            let mut left = vec![0.0; row];
            let mut right = vec![0.0; row];
            for k in 0..row {
                left[k] = lower[row * n + k];
                right[k] = solved[(k, column)];
            }
            let product = if row == 0 {
                0.0
            } else {
                rgsafemath_core::exact_dot_f64(&left, &right)
            };
            solved[(row, column)] = (solved[(row, column)] - product) / lower[row * n + row];
        }
        for row in (0..n).rev() {
            let length = n - row - 1;
            let mut left = vec![0.0; length];
            let mut right = vec![0.0; length];
            for (offset, k) in (row + 1..n).enumerate() {
                left[offset] = lower[k * n + row];
                right[offset] = solved[(k, column)];
            }
            let product = if length == 0 {
                0.0
            } else {
                rgsafemath_core::exact_dot_f64(&left, &right)
            };
            solved[(row, column)] = (solved[(row, column)] - product) / lower[row * n + row];
        }
    }
    solved
}

fn exact_relaxed(stiffness: &Array2<f64>, coupling: &Array2<f64>, shift: f64) -> Array2<f64> {
    let once = exact_solve(&exact_lower(stiffness, shift), coupling);
    let twice = exact_solve(&exact_lower(stiffness, 0.0), &once);
    let mut product = Array2::zeros((coupling.ncols(), coupling.ncols()));
    for row in 0..coupling.ncols() {
        for column in 0..coupling.ncols() {
            let left: Vec<f64> = coupling.column(row).iter().copied().collect();
            let right: Vec<f64> = twice.column(column).iter().copied().collect();
            product[(row, column)] = shift * rgsafemath_core::exact_dot_f64(&left, &right);
        }
    }
    0.5 * (&product + &product.t())
}

fn loewner_gap(matrix: &Array2<f64>) -> f64 {
    let n = matrix.nrows();
    let symmetric: Vec<f64> = (0..n)
        .flat_map(|row| {
            (0..n).map(move |column| 0.5 * (matrix[(row, column)] + matrix[(column, row)]))
        })
        .collect();
    symmetric_eigh(&symmetric, n).unwrap().values[0]
}

fn matrix_norm(matrix: &Array2<f64>) -> f64 {
    rgsafemath_core::blue_norm2(&matrix.iter().copied().collect::<Vec<_>>())
}

fn adopt(columns: &[Array1<f64>], candidate: Array1<f64>) -> Option<Array1<f64>> {
    let mut vector = candidate;
    for _ in 0..2 {
        for previous in columns {
            let coefficient = rgmin::vecops::dot(vector.view(), previous.view());
            vector = &vector - coefficient * previous;
        }
    }
    let norm = rgsafemath_core::blue_norm2(vector.as_slice().unwrap());
    let scale = columns.iter().fold(0.0_f64, |best, column| {
        best.max(rgsafemath_core::blue_norm2(column.as_slice().unwrap()))
    });
    // A new Krylov vector below the rounding of one inner product against the
    // basis is already in the span. Dividing it out would invent a direction.
    if norm <= rgsaddle::relative_zero_tolerance(scale.max(1.0), vector.len()) {
        None
    } else {
        Some(vector / norm)
    }
}

fn krylov_basis(stiffness: &Array2<f64>, coupling: &Array2<f64>, width: usize) -> Array2<f64> {
    let mut columns = Vec::new();
    for index in 0..coupling.ncols() {
        if let Some(vector) = adopt(&columns, coupling.column(index).to_owned()) {
            columns.push(vector);
        }
    }
    let mut source = 0;
    while columns.len() < width && source < columns.len() {
        let image = stiffness.dot(&columns[source]);
        source += 1;
        if let Some(vector) = adopt(&columns, image) {
            columns.push(vector);
        }
    }
    assert!(!columns.is_empty(), "the coupling produced no direction");
    let mut basis = Array2::zeros((stiffness.nrows(), columns.len()));
    for (index, column) in columns.iter().enumerate() {
        basis.column_mut(index).assign(column);
    }
    basis
}

#[test]
fn partial_kernel_bounds_hold_on_two_hundred_baths() {
    let mut bases = 0_u32;
    for bath in 0..200 {
        let n = 6 + (bath % 35);
        let couplings = 1 + (bath % 3);
        let mut factor = Array2::zeros((n, n));
        for row in 0..n {
            for column in 0..=row {
                factor[(row, column)] =
                    0.25 + weyl(((bath as u64) << 20) | ((row as u64) << 10) | column as u64);
            }
        }
        let mut stiffness: Array2<f64> = Array2::eye(n) + factor.dot(&factor.t());
        // Rounding of `F F^T` can put an eigenvalue under 1. Lifting the
        // diagonal until every Gershgorin disk starts at 1 makes 1 a lower
        // bound of the matrix that is actually stored.
        let lift = (0..n)
            .map(|row| {
                let radius: f64 = (0..n)
                    .filter(|&column| column != row)
                    .map(|column| stiffness[(row, column)].abs())
                    .sum();
                1.0 + radius - stiffness[(row, row)]
            })
            .fold(0.0_f64, f64::max);
        for row in 0..n {
            stiffness[(row, row)] += lift;
        }
        let mut coupling = Array2::zeros((n, couplings));
        for column in 0..couplings {
            for row in 0..n {
                coupling[(row, column)] = if row == column {
                    1.0
                } else {
                    0.1 * weyl((((bath + 1) as u64) << 20) | ((row as u64) << 10) | column as u64)
                };
            }
        }
        let shift = 10.0_f64.powi(-3 - (bath % 5) as i32);
        let shifts = Array1::from(vec![0.0, shift]);
        let relaxed = exact_relaxed(&stiffness, &coupling, shift);
        let once = exact_solve(&exact_lower(&stiffness, shift), &coupling);
        let frozen = -coupling.t().dot(&once);
        let mut widths = vec![couplings, n];
        if 2 * couplings < n {
            widths.push(2 * couplings);
        }
        widths.sort_unstable();
        widths.dedup();
        for width in widths {
            let basis = krylov_basis(&stiffness, &coupling, width);
            let action = stiffness.dot(&basis);
            for (potential, reference) in [
                (BathPotential::Relaxed, &relaxed),
                (BathPotential::Frozen, &frozen),
            ] {
                let kernel = bound_kernel(
                    potential,
                    coupling.clone(),
                    basis.clone(),
                    action.clone(),
                    1.0,
                    &shifts,
                )
                .unwrap();
                // The spectrum starts at 1, so the norm of the stiffness bounds
                // its condition number. A solve moves by that many roundings,
                // and there are two solves on each side.
                let room = 4.0
                    * matrix_norm(&stiffness)
                    * rgsaddle::relative_zero_tolerance(matrix_norm(reference), n);
                let gap = loewner_gap(&(reference - &kernel.lower[1]))
                    .min(loewner_gap(&(&kernel.upper[1] - reference)));
                assert!(
                    gap >= -room,
                    "bath {bath} width {width} {potential:?}: {gap:e} past {room:e}"
                );
            }
            bases += 1;
        }
    }
    assert_eq!(bases, 598);
}

#[test]
fn a_stiff_bath_keeps_the_digits_of_a_partial_basis() {
    // The basis spans three eigenvectors of the stiffness, so both bounds meet
    // at the kernel. It is about `s / scale^2`, a factor `scale` below each of
    // the two responses whose difference it is.
    let n = 8;
    for scale in [1.0, 1e4, 1e8] {
        // A Householder reflection carries the eigenvectors.
        let mirror = Array1::from_shape_fn(n, |row| 0.3 + weyl(row as u64 + 1));
        let norm = mirror.dot(&mirror);
        let modes = Array2::from_shape_fn((n, n), |(row, column)| {
            f64::from(u8::from(row == column)) - 2.0 * mirror[row] * mirror[column] / norm
        });
        let spectrum = Array1::from_shape_fn(n, |mode| scale * (1.0 + 0.4 * mode as f64));
        let stiffness = (&modes * &spectrum).dot(&modes.t());
        let basis = modes.slice(ndarray::s![.., ..3]).to_owned();
        let amplitudes = array![0.3, 1.1, 0.7];
        let coupling = basis.dot(&amplitudes).insert_axis(ndarray::Axis(1));
        let shifts = matsubara_shifts(8, 0.5, 1.0).unwrap();
        let kernel = bound_kernel(
            BathPotential::Relaxed,
            coupling,
            basis.clone(),
            stiffness.dot(&basis),
            0.9 * scale,
            &shifts,
        )
        .unwrap();
        for (index, &shift) in shifts.iter().enumerate().skip(1) {
            let expected: f64 = amplitudes
                .iter()
                .zip(&spectrum)
                .map(|(c, value)| c * c * shift / (value * (value + shift)))
                .sum();
            for bound in [&kernel.lower[index], &kernel.upper[index]] {
                assert!(
                    (bound[(0, 0)] - expected).abs() <= 1e-13 * expected,
                    "scale {scale}: {} against {expected}",
                    bound[(0, 0)]
                );
            }
        }
    }
}

#[test]
fn a_basis_from_one_gram_schmidt_pass_is_accepted() {
    let (stiffness, _) = dense_bath();
    let n = stiffness.nrows();
    let mut accepted = 0;
    for seed in 0..20_u64 {
        let coupling =
            Array2::from_shape_fn((n, 1), |(row, _)| weyl(97 * seed + row as u64 + 1) - 0.5);
        let mut columns: Vec<Array1<f64>> = Vec::new();
        let mut next = coupling.column(0).to_owned();
        for _ in 0..4 {
            for previous in &columns {
                next = &next - next.dot(previous) * previous;
            }
            next = &next / next.dot(&next).sqrt();
            columns.push(next.clone());
            next = stiffness.dot(&next);
        }
        let basis = Array2::from_shape_fn((n, 4), |(row, column)| columns[column][row]);
        let action = stiffness.dot(&basis);
        bound_response(coupling, basis.clone(), action.clone(), 0.3, 0.5).unwrap();
        accepted += 1;
        // An error a thousand times larger is still refused.
        let mut tilted = basis;
        let slope = 1e-9 * &tilted.column(0);
        tilted.column_mut(1).scaled_add(1.0, &slope);
        let error = bound_response(
            tilted.column(0).to_owned().insert_axis(ndarray::Axis(1)),
            tilted,
            action,
            0.3,
            0.5,
        )
        .unwrap_err();
        assert!(error.to_string().contains("orthonormal"), "{error}");
    }
    assert_eq!(accepted, 20);
}

#[test]
fn the_kernel_frequencies_are_those_of_the_free_ring() {
    // The kinetic links of a ring are a circulant whose symbol is
    // `4 sin(pi k / N)^2 / h^2`, with `h = beta_N hbar`. The kernel is
    // evaluated at that number, so both see one set of frequencies.
    let (beads, beta_n, hbar) = (8_usize, 0.5, 0.8);
    let step = beta_n * hbar;
    let shifts = matsubara_shifts(beads, beta_n, hbar).unwrap();
    let free = Array2::zeros((1, 1));
    let link = HarmonicReference::new(free.view(), step)
        .unwrap()
        .quadratic(free.view(), free.view())
        .unwrap();
    let links = vec![link; beads];
    let chain = CyclicChain::new(&links, None, None).unwrap();
    for (harmonic, &shift) in shifts.iter().enumerate() {
        let mode = Array2::from_shape_fn((beads, 1), |(bead, _)| {
            rgsafemath_core::cospi_certified(2.0 * (harmonic * bead) as f64 / beads as f64)
        });
        let image = chain.apply(mode.view()).unwrap();
        let symbol = (&mode * &image).sum() / (&mode * &mode).sum() / step;
        assert!(
            (symbol - shift).abs() <= 16.0 * f64::EPSILON * shifts[beads / 2],
            "harmonic {harmonic}: {symbol} against {shift}"
        );
    }
}

/// A level surface far above the well, on which any ring keeps its energy.
const LEVEL: [f64; 1] = [1e9];

/// `ln det` of a positive matrix.
fn log_det(matrix: &Array2<f64>) -> f64 {
    let n = matrix.nrows();
    let entries: Vec<f64> = matrix.iter().copied().collect();
    let spectrum = symmetric_eigh(&entries, n).unwrap();
    spectrum.values.iter().map(|value| value.ln()).sum()
}

#[test]
fn the_sensitivity_is_the_derivative_of_the_logarithm_it_stands_for() {
    // ln k = -beta_N x^T K x / 2 + g^T K x - ln det(H + K) / 2
    //        [ + ln det(H_r + K) / 2 with x measured from the reactant ].
    let (beads, dimension) = (6_usize, 2_usize);
    let width = beads * dimension;
    let beta_n = 0.35;
    let positive = |seed: u64| {
        let factor = Array2::from_shape_fn((width, width), |(row, column)| {
            weyl(seed + (row * width + column) as u64) - 0.5
        });
        factor.dot(&factor.t()) + 2.0 * Array2::<f64>::eye(width)
    };
    let hessian = positive(3);
    let reactant_hessian = positive(1009);
    let reactant = array![0.4, -0.7];
    let positions: Vec<Array1<f64>> = (0..beads)
        .map(|bead| array![(bead as f64).sin(), 0.2 + 0.1 * bead as f64])
        .collect();
    let blocks: Vec<Array2<f64>> = (0..=beads / 2)
        .map(|k| {
            let k = k as f64;
            array![[1.0 + 0.3 * k, 0.2 - 0.1 * k], [0.2 - 0.1 * k, 0.7 + k]]
        })
        .collect();
    let direction = ring_matrix(&blocks, beads).unwrap();
    let spectrum = symmetric_eigh(&hessian.iter().copied().collect::<Vec<_>>(), width).unwrap();
    let vectors = Array2::from_shape_vec((width, width), spectrum.vectors.clone()).unwrap();
    let inverse = (&vectors / &Array1::from(spectrum.values.clone())).dot(&vectors.t());
    for with_reactant in [false, true] {
        let sites = beads + usize::from(with_reactant);
        let mut channels = Array1::zeros(sites * (dimension + 1));
        let gradient = Array1::from_shape_fn(width, |index| weyl(index as u64 + 5) - 0.5);
        for bead in 0..beads {
            for coordinate in 0..dimension {
                channels[sites * (coordinate + 1) + bead] = gradient[bead * dimension + coordinate];
            }
        }
        let mut sample =
            RingSample::new(positions.clone(), LEVEL.repeat(beads), 0.0, beta_n, 1.0).unwrap();
        let mut potential = BathPotential::Relaxed;
        let mut origin = Array1::zeros(dimension);
        if with_reactant {
            sample.reactant = Some(reactant.clone());
            sample.reactant_hessian = Some(reactant_hessian.clone());
            potential = BathPotential::Frozen;
            origin = reactant.clone();
        }
        let moved = Array1::from_shape_fn(width, |index| {
            positions[index / dimension][index % dimension] - origin[index % dimension]
        });
        let log_rate = |amount: f64| {
            let kernel = amount * &direction;
            let image = kernel.dot(&moved);
            let mut value = -0.5 * beta_n * moved.dot(&image) + gradient.dot(&image)
                - 0.5 * log_det(&(&hessian + &kernel));
            if with_reactant {
                value += 0.5 * log_det(&(&reactant_hessian + &kernel));
            }
            value
        };
        let step = 1e-4;
        let slope = (log_rate(step) - log_rate(-step)) / (2.0 * step);
        let weights = RateWeights::new(channels, inverse.clone()).unwrap();
        let zero: Vec<_> = blocks.iter().map(|block| 0.0 * block).collect();
        let kernel = BathKernel::new(potential, zero, blocks.clone()).unwrap();
        let found = log_rate_sensitivity(&sample, &weights, &kernel).unwrap();
        let ring: f64 = (&found.ring_weight * &direction).sum();
        let modes: f64 = found
            .mode_weights
            .iter()
            .zip(&blocks)
            .map(|(weight, block)| (weight * block).sum())
            .sum();
        assert!(
            (ring - slope).abs() <= 1e-7 * slope.abs().max(1.0),
            "{ring} {slope}"
        );
        assert!((modes - ring).abs() <= 1e-12 * ring.abs().max(1.0));
        assert_eq!(found.action_lower, 0.0);
        let action = 0.5 * moved.dot(&direction.dot(&moved));
        assert!(relative(found.action_upper, action) <= 1e-13);
        // The upper kernel is half the box away from its middle.
        assert!(found.half_width >= 0.5 * ring.abs());
    }
}

#[test]
fn a_reactant_needs_its_position_and_its_hessian() {
    let beads = 4;
    let blocks = vec![array![[1.0]]; beads / 2 + 1];
    let weights = RateWeights::new(Array1::zeros(2 * beads), Array2::eye(beads)).unwrap();
    let sample =
        RingSample::new(vec![array![0.5]; beads], LEVEL.repeat(beads), 0.0, 0.2, 1.0).unwrap();
    let frozen = BathKernel::new(BathPotential::Frozen, blocks.clone(), blocks.clone()).unwrap();
    let relaxed = BathKernel::new(BathPotential::Relaxed, blocks.clone(), blocks).unwrap();
    assert!(log_rate_sensitivity(&sample, &weights, &relaxed).is_ok());
    assert!(log_rate_sensitivity(&sample, &weights, &frozen).is_err());
    let mut position_only = sample.clone();
    position_only.reactant = Some(array![0.0]);
    assert!(log_rate_sensitivity(&position_only, &weights, &relaxed).is_err());
    let mut hessian_only = sample;
    hessian_only.reactant_hessian = Some(Array2::eye(beads));
    assert!(log_rate_sensitivity(&hessian_only, &weights, &relaxed).is_err());
}

/// A tilted double well with its well at `x = 0`, and the oscillators of a
/// Drude bath as coordinates `y`. The potential of the well is the one with the
/// oscillators relaxed at `x`.
struct Damped {
    frequencies: Vec<f64>,
    couplings: Vec<f64>,
}

impl Damped {
    fn new() -> Self {
        let bath = discretize_drude(1.0, 3.0, 4).unwrap();
        let couplings = bath.coupling_squared.iter().map(|v| v.sqrt()).collect();
        Self {
            frequencies: bath.frequencies,
            couplings,
        }
    }

    /// Energy, slope and curvature of the well alone.
    fn alone(x: f64) -> [f64; 3] {
        let q = 1.0 - x;
        let a = q * q - 1.0;
        [
            0.25 * a * a - 0.05 * (q * q * q / 3.0 - q + 2.0 / 3.0),
            -(q - 0.05) * a,
            3.0 * q * q - 1.0 - 0.1 * q,
        ]
    }

    /// Frequencies and the pull of `x` on each oscillator.
    fn modes(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.frequencies
            .iter()
            .zip(&self.couplings)
            .map(|(w, c)| (*w, c / w))
    }
}

impl PointSurface for Damped {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let [mut energy, slope, _] = Self::alone(x[0]);
        let mut gradient = Array1::zeros(x.len());
        gradient[0] = slope;
        for (index, (frequency, pull)) in self.modes().enumerate() {
            let stretch = frequency * x[index + 1] + pull * x[0];
            energy += 0.5 * stretch * stretch;
            gradient[0] += pull * stretch;
            gradient[index + 1] = frequency * stretch;
        }
        Ok((energy, gradient))
    }
}

impl PathSurface for Damped {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessian = |x: f64| {
            let width = self.frequencies.len() + 1;
            let mut hessian = Array2::zeros((width, width));
            hessian[(0, 0)] = Self::alone(x)[2];
            for (index, (frequency, pull)) in self.modes().enumerate() {
                hessian[(0, 0)] += pull * pull;
                hessian[(0, index + 1)] = pull * frequency;
                hessian[(index + 1, 0)] = pull * frequency;
                hessian[(index + 1, index + 1)] = frequency * frequency;
            }
            hessian
        };
        Ok(x.column(0).iter().map(|x| hessian(*x)).collect())
    }
}

/// The stationary ring next to a pulse `height exp(-t^2 / 2 width^2)`: what the
/// check says when every oscillator is a coordinate, when the bath is the
/// kernel of `potential`, and when its energy is left out.
fn damped_spreads(
    nodes: usize,
    duration: f64,
    [height, width]: [f64; 2],
    potential: BathPotential,
) -> [Result<f64, SaddleError>; 3] {
    let surface = Damped::new();
    let count = surface.frequencies.len();
    let free = Array2::zeros((count + 1, count + 1));
    let kind = ReferenceDiscretization::default();
    let closure = RingClosure::Reflected;
    let ring = RingAction::new(free.view(), kind, duration, nodes, closure).unwrap();
    let start: Vec<_> = rings::times(&ring)
        .iter()
        .map(|t| {
            let x = height * (-0.5 * (t / width).powi(2)).exp();
            let mut node = Array1::zeros(count + 1);
            node[0] = x;
            for (index, (frequency, pull)) in surface.modes().enumerate() {
                let slowed = frequency * frequency + 0.5 / (width * width);
                node[index + 1] = -pull * frequency / slowed * x;
            }
            node
        })
        .collect();
    let state = rings::relaxed(&ring, &start, None, &surface);
    let minimum = rings::stationary(Array1::zeros(count + 1), &surface);
    let well = MetastableWell::new(minimum, RigidMotion::Held, rings::HBAR).unwrap();
    let explicit = well.require_orbit(&ring, &state.path, &state.native);

    // The same ring in `x` alone.
    let whole = ring.ring(&state.path).unwrap();
    let x: Vec<f64> = whole.iter().map(|node| node[0]).collect();
    let beads = x.len();
    let beta_n = ring.step() / rings::HBAR;
    let squares: Array1<f64> = surface.frequencies.iter().map(|w| w * w).collect();
    let stiffness = Array2::from_diag(&squares);
    let coupling = Array2::from_shape_vec((count, 1), surface.couplings.clone()).unwrap();
    let kernel = bound_kernel(
        potential,
        coupling,
        Array2::eye(count),
        stiffness,
        0.9 * surface.frequencies[0].powi(2),
        &matsubara_shifts(beads, beta_n, rings::HBAR).unwrap(),
    )
    .unwrap();
    // Oscillators that stay at the reactant are stretched at every other `x`.
    let stretch: f64 = match potential {
        BathPotential::Frozen => surface.modes().map(|(_, pull)| pull * pull).sum(),
        _ => 0.0,
    };
    let energies: Vec<f64> = x
        .iter()
        .map(|x| Damped::alone(*x)[0] + 0.5 * stretch * x * x)
        .collect();
    let bottom = Damped::alone(0.0)[0];
    let positions = x.iter().map(|x| array![*x]).collect();
    let mut sample =
        RingSample::new(positions, energies.clone(), bottom, beta_n, rings::HBAR).unwrap();
    let mut sites = beads;
    if potential == BathPotential::Frozen {
        sample.reactant = Some(array![0.0]);
        sample.reactant_hessian = Some(Array2::eye(beads));
        sites += 1;
    }
    let spread = sample.require_orbit(&kernel);
    let weights = RateWeights::new(Array1::zeros(2 * sites), Array2::eye(beads)).unwrap();
    let found = log_rate_sensitivity(&sample, &weights, &kernel);
    assert_eq!(
        spread.as_ref().ok(),
        found.as_ref().ok().map(|found| &found.energy_spread)
    );
    let momenta: Vec<_> = (0..beads)
        .map(|j| array![(x[(j + 1) % beads] - x[(j + beads - 1) % beads]) / (2.0 * ring.step())])
        .collect();
    let without = require_orbit(&energies, &momenta, bottom);
    [explicit, spread, without]
}

#[test]
fn a_ring_in_a_bath_is_an_orbit_with_the_energy_of_the_bath() {
    for potential in [BathPotential::Relaxed, BathPotential::Frozen] {
        let mut last = f64::INFINITY;
        for nodes in [32, 64] {
            let [explicit, spread, without] = damped_spreads(nodes, 24.0, [1.8, 3.0], potential);
            let (explicit, spread) = (explicit.unwrap(), spread.unwrap());
            assert!((spread / explicit - 1.0).abs() < 0.2, "{spread} {explicit}");
            assert!(spread < 0.02 && last / spread > 3.0, "{spread}");
            // The energy of `x` alone changes by most of the height.
            let error = without.unwrap_err().to_string();
            assert!(error.contains("no orbit"), "{potential:?}: {error}");
            last = spread;
        }
    }
}

#[test]
fn a_ring_in_a_bath_that_its_mesh_holds_is_refused() {
    for potential in [BathPotential::Relaxed, BathPotential::Frozen] {
        let [explicit, spread, _] = damped_spreads(16, 190.0, [1.4, 3.0], potential);
        for found in [explicit, spread] {
            let error = found.unwrap_err().to_string();
            assert!(error.contains("use more links"), "{potential:?}: {error}");
        }
    }
}
