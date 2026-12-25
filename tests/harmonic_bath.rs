//! Closed forms, refusals and the discretized bath, beside the subspace bounds.
use ndarray::{Array1, Array2};
use rginstanton::{
    BathModel, BathPotential, DiscreteOscillators, MemoryFriction, ParabolicBarrier, bound_kernel,
    bound_response, coordinate_gradient, coordinate_hessian, crossover_temperature,
    discretize_drude, explicit_relaxed_kernel, harmonic_well_ratio, influence, log_escape_rate,
    log_escape_rate_with_kernel, matsubara_shifts, mode_weight, oscillator_kernel, project_ring,
    ring_matrix, wolynes_factor,
};
use rgmin::small_eigen::symmetric_eigh;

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
    assert!(errors[3] < errors[2]);
    assert!(errors[2] < errors[1]);
    assert!(errors[1] < errors[0]);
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
