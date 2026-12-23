//! Soft modes and determinants without their zero modes.
use rginstanton::{scaled_bessel_i0, shifted_log_det_plus, soft_mode_partition};
use rgmin::slq::{SlqConfig, SlqDeflation, slq_logdet_deflated};

use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("determinants.txt"))
}

#[test]
fn soft_modes() {
    let values = values();
    let mut unit = Unit::new("scaledBesselI0", &values, 1e-14);
    let found = values
        .vector("bessel.argument")
        .mapv(|z| scaled_bessel_i0(z).unwrap());
    unit.each("bessel.value", &found);
    drop(unit);

    let mut unit = Unit::new("softModePartition", &values, 1e-14);
    let volume = values.number("soft_mode.volume");
    let temperature = values.number("soft_mode.temperature");
    let found: Vec<f64> = values
        .vector("soft_mode.curvature")
        .iter()
        .flat_map(|&curvature| {
            let mode = soft_mode_partition(curvature, volume, temperature).unwrap();
            [
                mode.partition,
                mode.ratio,
                f64::from(u8::from(mode.harmonic_regime)),
            ]
        })
        .collect();
    unit.each("soft_mode.partition_ratio_harmonic", &found);
}

#[test]
fn a_loop_without_its_zero_mode() {
    let values = values();
    let mut unit = Unit::new("shiftedLogDetPlus", &values, 1e-11);
    let nodes = values.number("chain.nodes");
    // det(L + alpha) of a closed chain of N unit links is
    // 4 sinh^2(N asinh(sqrt(alpha) / 2)).
    let log_det = |alpha: f64| {
        let angle = (0.5 * alpha.sqrt()).asinh();
        Ok(2.0 * (2.0 * (nodes * angle).sinh()).ln())
    };
    let found = shifted_log_det_plus(log_det, &[0.0], 1e-4, 1e-2, 8).unwrap();
    unit.logarithm("chain.log_det_plus", found.value);
    unit.within("chain.log_det_plus.error", &[found.error], found.value);
}

/// The stochastic determinant is not repeated in this crate: the quadrature
/// of rgmin gives the same number.
#[test]
fn a_determinant_from_products_alone() {
    let values = values();
    let mut unit = Unit::new("stochasticLogDet", &values, 1e-13);
    let diagonal = values.vector("stochastic.diagonal");
    let mut apply = |v: &[f64], out: &mut [f64]| {
        for ((out, v), d) in out.iter_mut().zip(v).zip(&diagonal) {
            *out = d * v;
        }
        Ok(())
    };
    let config = SlqConfig::default()
        .with_max_samples(4)
        .with_max_lanczos_steps(6);
    let found = slq_logdet_deflated(6, &mut apply, SlqDeflation::default(), config).unwrap();
    unit.logarithm("stochastic.log_det", found.logabs_det);
    unit.within("stochastic.standard_error", &[found.stochastic_se], 1.0);
}
