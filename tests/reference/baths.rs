//! Harmonic bath response, ring kernel and Gaussian influence.
use ndarray::{Array1, Array2};
use rginstanton::{
    BathKernel, BathModel, BathPotential, KernelSensitivity, RateWeights, RingSample, bound_kernel,
    bound_response, coordinate_gradient, coordinate_hessian, influence, log_rate_sensitivity,
    matsubara_shifts, mode_weight, ring_matrix,
};

use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("baths.txt"))
}

fn sorted(values: &Array1<f64>) -> Vec<f64> {
    let mut copy: Vec<f64> = values.iter().copied().collect();
    copy.sort_by(|left, right| left.partial_cmp(right).unwrap());
    copy
}

#[test]
fn harmonic_bath_response() {
    let values = values();
    let mut unit = Unit::new("HarmonicBathResponse", &values, 1e-11);
    let stiffness = values.matrix("response.stiffness");
    let coupling = values.matrix("response.coupling");
    let shift = values.number("response.shift");
    let model = BathModel::new(stiffness.clone(), coupling.clone()).unwrap();
    unit.check("response.value", &model.response(shift).unwrap());
    unit.check(
        "response.transfer",
        &model.hamiltonian_transfer(shift).unwrap(),
    );
    let full = bound_response(
        coupling.clone(),
        Array2::eye(stiffness.nrows()),
        stiffness.clone(),
        0.3,
        shift,
    )
    .unwrap();
    unit.check("response.full.lower", &full.lower);
    unit.check("response.full.upper", &full.upper);
    let partial = bound_response(
        values.matrix("bound.coupling"),
        values.matrix("bound.basis"),
        values.matrix("bound.action"),
        values.number("bound.alpha"),
        values.number("bound.shift"),
    )
    .unwrap();
    unit.check("bound.lower", &partial.lower);
    unit.check("bound.upper", &partial.upper);
    // Singular vectors are defined up to signs and order. The values are not.
    let found = sorted(&partial.residual_singular_values);
    let expected = sorted(&values.vector("bound.singular"));
    let scale = expected
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()))
        .max(1.0);
    for (left, right) in found.iter().zip(expected.iter()) {
        assert!(
            (left - right).abs() <= 1e-11 * scale,
            "{found:?} versus {expected:?}"
        );
    }
}

#[test]
fn ring_bath_kernel() {
    let values = values();
    let mut unit = Unit::new("RingBathKernel", &values, 1e-11);
    let shifts = matsubara_shifts(6, 0.35, 1.0).unwrap();
    unit.check("kernel.shifts", &shifts);
    let kernel = bound_kernel(
        BathPotential::Relaxed,
        values.matrix("response.coupling"),
        Array2::eye(6),
        values.matrix("response.stiffness"),
        0.3,
        &shifts,
    )
    .unwrap();
    for index in 0..kernel.lower.len() {
        unit.check(&format!("kernel.lower.{index}"), &kernel.lower[index]);
        unit.check(&format!("kernel.upper.{index}"), &kernel.upper[index]);
    }
    unit.check("kernel.ring", &ring_matrix(&kernel.midpoint(), 6).unwrap());
    unit.number("kernel.weight0", mode_weight(0, 2, 6).unwrap());
    unit.number("kernel.weight1", mode_weight(1, 2, 6).unwrap());

    let beads = values.matrix("sensitivity.beads");
    let sample = RingSample::new(
        beads
            .column(0)
            .into_iter()
            .map(|&value| Array1::from_vec(vec![value]))
            .collect(),
        // The reference has no energies. On a level surface far above the well
        // the check for an orbit passes any ring.
        vec![1e9; beads.nrows()],
        0.0,
        values.number("sensitivity.beta"),
        1.0,
    )
    .unwrap();
    let weights = RateWeights::new(
        values.vector("sensitivity.channels"),
        values.matrix("sensitivity.pseudoinverse"),
    )
    .unwrap();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for index in 0..3 {
        lower.push(values.matrix(&format!("sensitivity.lower.{index}")));
        upper.push(values.matrix(&format!("sensitivity.upper.{index}")));
    }
    let sensitivity = log_rate_sensitivity(
        &sample,
        &weights,
        &BathKernel::new(BathPotential::Relaxed, lower, upper).unwrap(),
    )
    .unwrap();
    check_sensitivity(&mut unit, &sensitivity);
}

fn check_sensitivity(unit: &mut Unit<'_>, sensitivity: &KernelSensitivity) {
    unit.number("sensitivity.half", sensitivity.half_width);
    unit.number("sensitivity.action.lower", sensitivity.action_lower);
    unit.number("sensitivity.action.upper", sensitivity.action_upper);
    unit.check("sensitivity.weight", &sensitivity.ring_weight);
}

#[test]
fn gaussian_influence() {
    let values = values();
    let mut unit = Unit::new("GaussianInfluenceFunctional", &values, 1e-11);
    let result = influence(
        values.matrix("influence.reference"),
        values.matrix("influence.curvature"),
        values.vector("influence.source"),
        values.number("influence.hbar"),
    )
    .unwrap();
    unit.number("influence.action", result.action);
    unit.check("influence.mean", &result.mean);
    unit.check("influence.response", &result.response);
    let curvature = values.matrix("influence.curvature");
    let source = values.vector("influence.source");
    let derivative = 0.2 * Array2::<f64>::eye(3) + 0.1 * &curvature;
    unit.number(
        "influence.gradient",
        coordinate_gradient(&result, derivative.clone(), 0.3 * &source, 0.73).unwrap(),
    );
    unit.number(
        "influence.hessian",
        coordinate_hessian(
            &result,
            derivative.clone(),
            0.3 * &source,
            derivative,
            0.3 * &source,
            Array2::zeros((3, 3)),
            Array1::zeros(3),
            0.73,
        )
        .unwrap(),
    );
}
