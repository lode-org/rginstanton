//! Thermal Goswami flux factor combining desingularized turning-point
//! quadrature, conformal/drift Padé-[1/1] `W_2^dyn(E)`, and adaptive
//! Laplace / Split-Laplace / PSIS / Slice+Bridge integration via
//! `rgmin::laplace_quad`.
//!
//! Run with:
//! `cargo run --release --example goswami_dynamic`

use core::f64::consts::PI;
use rginstanton::{
    LaplaceQuadOptions, desingularized_turning_quadrature, effective_w2_dynamic,
    goswami_thermal_factor,
};

fn h_integral_turning(
    s_left: f64,
    s_right: f64,
    e: f64,
    v: impl Fn(f64) -> f64,
    v2: impl Fn(f64) -> f64,
    n: usize,
) -> f64 {
    let mid = 0.5 * (s_left + s_right);
    let half = 0.5 * (s_right - s_left);
    let dtheta = PI / n as f64;
    let mut sum = 0.0;
    for j in 0..n {
        let th = (j as f64 + 0.5) * dtheta;
        let s = mid - half * th.cos();
        let ds = half * th.sin() * dtheta;
        let gap = (v(s) - e).max(1.0e-15);
        sum += v2(s) * ds / (2.0 * gap).sqrt();
    }
    2.0 * sum
}

fn main() {
    let opts = LaplaceQuadOptions::default();
    println!("barrier\talpha\trho\tln_flux_kemble\tln_flux_static\tln_flux_dyn\tk_hat\trrmse\ttier");

    // 1. Symmetric Eckart barrier V(s) = sech²(s), opacity alpha = 12
    //    (exact constant W_2(E) = W_{2,‡} = -π² / (8 α); dynamic == static identically)
    let alpha_e = 12.0_f64;
    let beta_c_e = 2.0 * alpha_e;
    let w2_top_e = -PI * PI / (8.0 * alpha_e);
    for &rho in &[0.6, 1.0, 1.5, 2.0, 3.0] {
        let beta = rho * beta_c_e;
        let res = goswami_thermal_factor(
            beta,
            1.0e-6,
            4.0,
            1.0,
            w2_top_e,
            |e| {
                if e <= 1.0 {
                    2.0 * alpha_e * (1.0 - e.max(0.0).sqrt())
                } else {
                    -alpha_e * (e - 1.0)
                }
            },
            |_| w2_top_e,
            &opts,
        )
        .expect("Eckart thermal goswami");
        println!(
            "eckart_sym\t{:.1}\t{:.2}\t{:.8}\t{:.8}\t{:.8}\t{:.4}\t{:.5}\t{}",
            alpha_e,
            rho,
            res.log_flux_kemble,
            res.log_flux_static,
            res.log_flux_dynamic,
            res.dynamic.psis_k_hat,
            res.dynamic.bridge_rrmse,
            res.dynamic.tier.as_str()
        );
    }

    // 2. Gaussian barriers V(s) = exp(-s²) at opacity alpha = 12 and shallow alpha = 6
    //    W_0(E) and W_2(E) = (ħ/24) dH/dE evaluated from desingularized turning quadrature
    for &alpha in &[12.0_f64, 6.0_f64] {
        let hbar = (2.0_f64).sqrt() * PI / alpha;
        let beta_c = (2.0_f64).sqrt() * PI / hbar; // = alpha (since ω_b = √2, β_c = 2π / (ω_b ħ))
        let v = |s: f64| (-s * s).exp();
        let v2 = |s: f64| (4.0 * s * s - 2.0) * (-s * s).exp();
        let w2_of = |e: f64| -> f64 {
            if e >= 0.995 {
                // Barrier-top Gaussian analytical limit: V_4 / (8 V_2^2) -> W_{2,‡} = -π/(16 √2) * ħ?
                // Evaluate numerically just below the top for consistency
                let e0 = 0.99_f64;
                let de = 2.0e-3_f64;
                let s_p = (-(e0 + de).ln()).sqrt();
                let s_m = (-(e0 - de).ln()).sqrt();
                let hp = h_integral_turning(-s_p, s_p, e0 + de, v, v2, 64);
                let hm = h_integral_turning(-s_m, s_m, e0 - de, v, v2, 64);
                return (hbar / 24.0) * (hp - hm) / (2.0 * de);
            }
            let ee = e.clamp(2.0e-3, 0.992);
            let de = (1.0e-3 * ee).min(0.4 * (1.0 - ee));
            let s_p = (-(ee + de).ln()).sqrt();
            let s_m = (-(ee - de).ln()).sqrt();
            let hp = h_integral_turning(-s_p, s_p, ee + de, v, v2, 64);
            let hm = h_integral_turning(-s_m, s_m, ee - de, v, v2, 64);
            (hbar / 24.0) * (hp - hm) / (2.0 * de)
        };
        let w2_top = w2_of(0.995);
        let w0_of = |e: f64| -> f64 {
            if e >= 1.0 {
                -beta_c * (e - 1.0)
            } else {
                let ee = e.max(1.0e-4);
                let s_t = (-ee.ln()).sqrt();
                let q = desingularized_turning_quadrature(-s_t, s_t, ee, 64, v)
                    .expect("gaussian turning quad");
                q.bounce_action / hbar
            }
        };
        for &rho in &[0.6, 1.0, 1.5, 2.0, 3.0] {
            let beta = rho * beta_c;
            let res = goswami_thermal_factor(
                beta, 1.0e-3, 3.5, 1.0, w2_top, w0_of, w2_of, &opts,
            )
            .expect("Gaussian thermal goswami");
            assert!(effective_w2_dynamic(w2_of(0.2), w2_top).is_finite());
            println!(
                "gaussian\t{:.1}\t{:.2}\t{:.8}\t{:.8}\t{:.8}\t{:.4}\t{:.5}\t{}",
                alpha,
                rho,
                res.log_flux_kemble,
                res.log_flux_static,
                res.log_flux_dynamic,
                res.dynamic.psis_k_hat,
                res.dynamic.bridge_rrmse,
                res.dynamic.tier.as_str()
            );
        }
    }
}
