//! Non-parametric Goswami anharmonic transmission factor `G(E)` and
//! desingularized turning-point Abel–WKB moment quadrature.
//!
//! Given a fixed-energy path (such as a [`LinebPath`](crate::LinebPath) or
//! turning-point bracket) with measured one-way abbreviated action
//! `W(E) = ∫ √(2(V − E)) ds`, half period `τ_half(E) = −∂W/∂E`, and optional
//! second-order Abel–WKB moment `I_3(E) = ∫ [2(V − E)]^{3/2} ds`, the Goswami
//! factor `G(E) = exp(ln G(E))` upgrades primitive WKB transmission
//! `exp(−2 W(E)/ℏ)` to a uniform Kemble–Dunham anharmonic transmission
//! probability `P(E) = 1 / (1 + exp(σ_eff(E)))` at zero additional electronic
//! structure evaluations.

use crate::error::SaddleError;
use crate::lineb::LinebPath;

/// Semiclassical orbit family classified from the dimensionless shape and
/// action invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitFamily {
    /// Near the barrier top (`ΔE_‡ ≤ 0.1 ΔV_‡` or `σ_eff ≤ 1.5`).
    NearTopThreshold,
    /// Intermediate curved tunnelling regime.
    ShallowCurvedTunnelling,
    /// Deep tunnelling near the reactant asymptote (`ΔE_R ≤ 0.15 ΔV_‡` or `σ_eff ≥ 12`).
    DeepTunnelling,
}

/// Desingularized turning-point quadrature result (`W(E)`, `τ_half(E)`,
/// `I_3(E)`, `I_5(E)`).
#[derive(Clone, Copy, Debug)]
pub struct TurningQuadrature {
    /// One-way abbreviated action `W(E) = ∫_{s_L}^{s_R} √(2(V(s) − E)) ds`.
    pub one_way_action: f64,
    /// Round-trip bounce action `S_0(E) = 2 W(E)`.
    pub bounce_action: f64,
    /// Half period `τ_half(E) = −∂W/∂E = ∫_{s_L}^{s_R} ds / √(2(V(s) − E))`.
    pub half_period: f64,
    /// Second-order Abel–WKB action moment `I_3(E) = ∫_{s_L}^{s_R} [2(V(s) − E)]^{3/2} ds`,
    /// satisfying the exact differential hierarchy `dI_3/dE = −3 W(E)`.
    pub moment_i3: f64,
    /// Third-order Abel–WKB action moment `I_5(E) = ∫_{s_L}^{s_R} [2(V(s) − E)]^{5/2} ds`,
    /// satisfying `dI_5/dE = −5 I_3(E)`.
    pub moment_i5: f64,
}

/// Evaluate `W(E)`, `τ_half(E)`, `I_3(E)`, and `I_5(E)` across a turning bracket `[s_left, s_right]`
/// (`V(s_left) = V(s_right) = E`) using the midpoint trigonometric substitution
/// `s(ϑ) = ½(s_L + s_R) − ½(s_R − s_L) cos ϑ`, `ds = ½(s_R − s_L) sin ϑ dϑ`,
/// which analytically cancels the `1/√(V − E) ∝ 1/sin ϑ` turning-point singularity
/// and yields geometric (`O(e^{−2ρ M})`) midpoint-rule convergence for all moments
/// at zero extra potential evaluations.
pub fn desingularized_turning_quadrature(
    s_left: f64,
    s_right: f64,
    energy: f64,
    samples: usize,
    potential: impl Fn(f64) -> f64,
) -> Result<TurningQuadrature, SaddleError> {
    if !(s_left.is_finite() && s_right.is_finite() && s_right > s_left && energy.is_finite()) {
        return Err(SaddleError::Invalid(
            "desingularized_turning_quadrature requires finite s_right > s_left and energy".into(),
        ));
    }
    if samples < 4 {
        return Err(SaddleError::Invalid(
            "desingularized_turning_quadrature requires at least 4 quadrature nodes".into(),
        ));
    }
    let mid = 0.5 * (s_left + s_right);
    let half_span = 0.5 * (s_right - s_left);
    let dtheta = std::f64::consts::PI / samples as f64;
    let mut w_sum = 0.0;
    let mut tau_sum = 0.0;
    let mut i3_sum = 0.0;
    let mut i5_sum = 0.0;
    for j in 0..samples {
        let theta = (j as f64 + 0.5) * dtheta;
        let s = mid - half_span * theta.cos();
        let ds_dtheta = half_span * theta.sin();
        let v = potential(s);
        if !v.is_finite() {
            return Err(SaddleError::NonFinite("turning quadrature potential"));
        }
        let gap = v - energy;
        if gap <= 0.0 {
            return Err(SaddleError::Invalid(
                "potential fell at or below E inside the open turning bracket".into(),
            ));
        }
        let sigma2 = 2.0 * gap;
        let sigma = sigma2.sqrt();
        let ds = ds_dtheta * dtheta;
        let w_j = sigma * ds;
        let i3_j = w_j * sigma2;
        w_sum += w_j;
        tau_sum += ds / sigma;
        i3_sum += i3_j;
        i5_sum += i3_j * sigma2;
    }
    Ok(TurningQuadrature {
        one_way_action: w_sum,
        bounce_action: 2.0 * w_sum,
        half_period: tau_sum,
        moment_i3: i3_sum,
        moment_i5: i5_sum,
    })
}

/// Analytical regularized action and half-period tail `(ΔW_tail, Δτ_half_tail)`
/// for an endpoint that terminates at `V_end > E` (e.g. near a deep-tunnelling
/// well bottom or finite-tolerance endpoint).
pub fn deep_tunnelling_endpoint_tail(
    end_energy_gap: f64,
    parallel_force: f64,
    well_curvature: f64,
    floor_gradient: f64,
) -> Result<(f64, f64), SaddleError> {
    if !(end_energy_gap.is_finite()
        && parallel_force.is_finite()
        && well_curvature.is_finite()
        && floor_gradient.is_finite()
        && floor_gradient >= 0.0)
    {
        return Err(SaddleError::Invalid(
            "endpoint tail parameters must be finite with non-negative floor_gradient".into(),
        ));
    }
    if end_energy_gap <= 0.0 {
        return Ok((0.0, 0.0));
    }
    let curv_term = (4.0 / 9.0) * well_curvature.max(0.0) * end_energy_gap;
    let g_eff = (parallel_force * parallel_force + curv_term + floor_gradient * floor_gradient)
        .sqrt();
    if !(g_eff.is_finite() && g_eff > 0.0) {
        return Err(SaddleError::Invalid(
            "effective endpoint slope vanishes without a positive floor or curvature".into(),
        ));
    }
    let dw_tail = (2.0_f64.sqrt() / 3.0) * end_energy_gap.powf(1.5) / g_eff;
    let dtau_tail = (2.0 * end_energy_gap).sqrt() / g_eff;
    Ok((dw_tail, dtau_tail))
}

/// Inputs to [`goswami_factor`].
#[derive(Clone, Copy, Debug)]
pub struct GoswamiInput {
    /// Tunnelling energy `E`.
    pub energy: f64,
    /// Barrier top (saddle) energy `V_‡`.
    pub barrier_energy: f64,
    /// Reactant well minimum energy `V_R`.
    pub reactant_energy: f64,
    /// Measured one-way abbreviated action `W_raw(E) = ∫ √(2(V − E)) ds`.
    pub one_way_action: f64,
    /// Measured half period `τ_half_raw(E) = −∂W/∂E`.
    pub half_period: f64,
    /// Optional second-order Abel–WKB action moment `I_3(E) = ∫ [2(V(s) − E)]^{3/2} ds`.
    pub moment_i3: Option<f64>,
    /// Reduced Planck constant `ℏ`.
    pub hbar: f64,
    /// Optional endpoint energy gaps `δV_end = max(V_end − E, 0)` at the two ends.
    pub endpoint_gaps: [f64; 2],
    /// Parallel gradient magnitudes `|g_∥|` at the two ends.
    pub endpoint_parallel_forces: [f64; 2],
    /// Local well curvatures `κ_well` at the two ends.
    pub endpoint_curvatures: [f64; 2],
    /// Deep-tunnelling gradient floor `g_floor = 0.1 |f_neighbour|`.
    pub floor_gradient: f64,
}

impl GoswamiInput {
    pub fn new(
        energy: f64,
        barrier_energy: f64,
        reactant_energy: f64,
        one_way_action: f64,
        half_period: f64,
        hbar: f64,
    ) -> Self {
        Self {
            energy,
            barrier_energy,
            reactant_energy,
            one_way_action,
            half_period,
            moment_i3: None,
            hbar,
            endpoint_gaps: [0.0; 2],
            endpoint_parallel_forces: [1.0; 2],
            endpoint_curvatures: [0.0; 2],
            floor_gradient: 0.0,
        }
    }

    /// Construct a [`GoswamiInput`] directly from a [`TurningQuadrature`], including
    /// the higher-order Abel–WKB moment `I_3(E)` for two-moment Dunham reconstruction.
    pub fn from_turning_quadrature(
        energy: f64,
        barrier_energy: f64,
        reactant_energy: f64,
        quad: &TurningQuadrature,
        hbar: f64,
    ) -> Self {
        Self::new(
            energy,
            barrier_energy,
            reactant_energy,
            quad.one_way_action,
            quad.half_period,
            hbar,
        )
        .with_moment_i3(quad.moment_i3)
    }

    /// Attach the second-order Abel–WKB moment `I_3(E) = ∫ [2(V − E)]^{3/2} ds`.
    pub fn with_moment_i3(mut self, moment_i3: f64) -> Self {
        self.moment_i3 = Some(moment_i3);
        self
    }

    pub fn with_endpoint_tails(
        mut self,
        endpoint_gaps: [f64; 2],
        endpoint_parallel_forces: [f64; 2],
        endpoint_curvatures: [f64; 2],
        floor_gradient: f64,
    ) -> Self {
        self.endpoint_gaps = endpoint_gaps;
        self.endpoint_parallel_forces = endpoint_parallel_forces;
        self.endpoint_curvatures = endpoint_curvatures;
        self.floor_gradient = floor_gradient;
        self
    }
}

/// Non-parametric Goswami factor `G(E) = exp(ln G(E))` and associated invariants.
#[derive(Clone, Copy, Debug)]
pub struct GoswamiFactor {
    /// Dimensionless log correction `ln G(E) = S_0^raw / ℏ − ln(1 + exp(σ_eff))`.
    pub log_g: f64,
    /// Multiplicative Goswami factor `G(E) = exp(ln G(E))`.
    pub g: f64,
    /// Uniform anharmonic transmission probability `P_Goswami(E) = 1 / (1 + exp(σ_eff))`.
    pub transmission: f64,
    /// Primitive WKB transmission `exp(−S_0^raw / ℏ)`.
    pub primitive_wkb: f64,
    /// Raw round-trip bounce action `S_0^raw = 2 W_raw`.
    pub bounce_action_raw: f64,
    /// Endpoint-tail-corrected round-trip bounce action `S_0^corr = 2 (W_raw + ΔW_tail)`.
    pub bounce_action_corrected: f64,
    /// Endpoint-tail-corrected half period `τ_half^corr = τ_half_raw + Δτ_tail`.
    pub half_period_corrected: f64,
    /// Dimensionless shape invariant `η_shape = S_0^corr / (2 ΔE_‡ τ_half^corr)`
    /// (`1/2` for a parabolic top, `< 1/2` for softening barriers such as Eckart/Gaussian).
    pub eta_shape: f64,
    /// Optional second-order dimensionless Abel–WKB shape invariant
    /// `η_2 = I_3 / (3 ΔE_‡ W)` (`1/2` on a parabola, `(2r + 1)/(3(r + 1))` on Eckart).
    pub eta2_shape: Option<f64>,
    /// Eckart-null two-moment residual `d_1 − 3 d_2 = ((17 a_4² + 20 a_6)/128) ε² + O(ε³)`,
    /// which vanishes identically to all orders in `ε` on both Parabolic and Eckart barriers.
    pub eckart_null_residual: f64,
    /// Effective barrier shape exponent `p_eff = 2 η_shape / (1 − η_shape)`.
    pub effective_exponent: f64,
    /// Derivative-free anharmonicity weight `w_anh` (`0` on a parabola,
    /// `1` on an Eckart barrier, `3/4` on a Gaussian barrier near the top).
    pub anharmonic_weight: f64,
    /// Dunham / Eckart exponent shift `Δσ_Dunham(E)`.
    pub delta_sigma_dunham: f64,
    /// Effective reduced barrier action `σ_eff(E) = S_0^corr / ℏ + Δσ_Dunham(E)`.
    pub sigma_eff: f64,
    /// Classified semiclassical orbit family.
    pub orbit_family: OrbitFamily,
    /// Whether `action_consistency` passed all Legendre and convexity bounds.
    pub action_consistency: bool,
}

/// Compute the Goswami factor `G(E) = exp(ln G(E))` and verify `action_consistency`.
pub fn goswami_factor(input: &GoswamiInput) -> Result<GoswamiFactor, SaddleError> {
    if !(input.energy.is_finite()
        && input.barrier_energy.is_finite()
        && input.reactant_energy.is_finite()
        && input.one_way_action.is_finite()
        && input.half_period.is_finite()
        && input.hbar.is_finite()
        && input.hbar > 0.0)
    {
        return Err(SaddleError::Invalid(
            "goswami_factor requires finite energies, action, half_period, and positive hbar"
                .into(),
        ));
    }
    let delta_v_barrier = input.barrier_energy - input.reactant_energy;
    if !(delta_v_barrier > 0.0) {
        return Err(SaddleError::Invalid(
            "goswami_factor requires barrier_energy > reactant_energy".into(),
        ));
    }
    if input.one_way_action < 0.0 || input.half_period <= 0.0 {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: negative action or non-positive half_period".into(),
        ));
    }
    if input.energy <= input.reactant_energy {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: energy lies at or below reactant_energy".into(),
        ));
    }
    if input.energy >= input.barrier_energy {
        return Err(SaddleError::Invalid(
            "goswami action_consistency failed: sub-barrier path requires energy < barrier_energy"
                .into(),
        ));
    }

    let mut dw_tail_total = 0.0;
    let mut dtau_tail_total = 0.0;
    for end in 0..2 {
        if input.endpoint_gaps[end] > 0.0 {
            let (dw, dt) = deep_tunnelling_endpoint_tail(
                input.endpoint_gaps[end],
                input.endpoint_parallel_forces[end],
                input.endpoint_curvatures[end],
                input.floor_gradient,
            )?;
            dw_tail_total += dw;
            dtau_tail_total += dt;
        }
    }

    let one_way_action_corr = input.one_way_action + dw_tail_total;
    let bounce_action_raw = 2.0 * input.one_way_action;
    let bounce_action_corrected = 2.0 * one_way_action_corr;
    let half_period_corrected = input.half_period + dtau_tail_total;
    let delta_e_top = input.barrier_energy - input.energy;
    let delta_e_reactant = input.energy - input.reactant_energy;
    let eps = (delta_e_top / delta_v_barrier).clamp(1e-15, 1.0);

    let eta_shape =
        bounce_action_corrected / (4.0 * delta_e_top * half_period_corrected);
    if !(eta_shape.is_finite() && eta_shape > 0.05 && eta_shape < 0.98) {
        return Err(SaddleError::Invalid(format!(
            "goswami action_consistency failed: shape invariant eta_shape = {eta_shape:.4} is outside the physical convexity window (0.05, 0.98)"
        )));
    }
    let effective_exponent = 2.0 * eta_shape / (1.0 - eta_shape);

    let r = (delta_e_reactant / delta_v_barrier).clamp(0.0, 1.0).sqrt();
    let alpha_e = 2.0 * delta_e_reactant * half_period_corrected / input.hbar;
    let b0 = 0.5 * bounce_action_corrected / input.hbar + alpha_e;
    let d1 = 1.0 - 2.0 * eta_shape;
    let zeta = if 1.0 + r > 1e-12 {
        (1.0 - r) / (1.0 + r)
    } else {
        1.0
    };

    let (eta2_shape, eckart_null_residual, anharmonic_weight) = if let Some(i3) = input.moment_i3 {
        if !(i3.is_finite() && i3 > 0.0 && one_way_action_corr > 0.0) {
            return Err(SaddleError::Invalid(
                "goswami_factor requires finite positive moment_i3 and action".into(),
            ));
        }
        let eta2 = i3 / (3.0 * delta_e_top * one_way_action_corr);
        if !(eta2.is_finite() && eta2 > 0.05 && eta2 < 0.98) {
            return Err(SaddleError::Invalid(format!(
                "goswami action_consistency failed: second shape invariant eta2_shape = {eta2:.4} is outside (0.05, 0.98)"
            )));
        }
        let d2 = 1.0 - 2.0 * eta2;
        let eckart_null = d1 - 3.0 * d2;
        if zeta > 1e-12 {
            let q1 = 3.0 * (4.0 * d2 - d1);
            let x_inv = ((1.0 + 8.0 * q1).max(0.0).sqrt() - 1.0) / 4.0;
            let z0_inv = ((1.0 + 8.0 * zeta).max(0.0).sqrt() - 1.0) / 4.0;
            let w_2mom = if z0_inv > 1e-15 {
                (x_inv / z0_inv) + 40.0 * (eckart_null / eps)
            } else {
                0.0
            };
            (Some(eta2), eckart_null, w_2mom.clamp(0.0, 4.0))
        } else {
            (Some(eta2), eckart_null, 0.0)
        }
    } else {
        let w_1mom = if 1.0 - r > 1e-9 {
            (d1 / zeta).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (None, 0.0, w_1mom)
    };

    let delta_sigma_dunham = if alpha_e > 1e-12 && anharmonic_weight > 0.0 {
        let d_eff = (4.0 * b0 * b0 - std::f64::consts::PI * std::f64::consts::PI)
            .max(0.0)
            .sqrt();
        let one_minus_exp = 1.0 - (-2.0 * alpha_e).exp();
        if one_minus_exp > 0.0 {
            let cosh_tail = 2.0 * (-d_eff).exp().ln_1p();
            anharmonic_weight * (d_eff - 2.0 * b0 + cosh_tail - 2.0 * one_minus_exp.ln())
        } else {
            0.0
        }
    } else {
        0.0
    };

    let s0_raw_over_hbar = bounce_action_raw / input.hbar;
    let s0_corr_over_hbar = bounce_action_corrected / input.hbar;
    let sigma_eff = s0_corr_over_hbar + delta_sigma_dunham;

    let log_one_plus_exp = if sigma_eff > 40.0 {
        sigma_eff + (-sigma_eff).exp()
    } else if sigma_eff < -40.0 {
        sigma_eff.exp()
    } else {
        sigma_eff.exp().ln_1p()
    };

    let log_g = s0_raw_over_hbar - log_one_plus_exp;
    let g = log_g.exp();
    let transmission = (-log_one_plus_exp).exp();
    let primitive_wkb = (-s0_raw_over_hbar).exp();

    let orbit_family = if delta_e_top <= 0.1 * delta_v_barrier || sigma_eff <= 1.5 {
        OrbitFamily::NearTopThreshold
    } else if delta_e_reactant <= 0.15 * delta_v_barrier
        || dw_tail_total > 0.0
        || sigma_eff >= 12.0
    {
        OrbitFamily::DeepTunnelling
    } else {
        OrbitFamily::ShallowCurvedTunnelling
    };

    Ok(GoswamiFactor {
        log_g,
        g,
        transmission,
        primitive_wkb,
        bounce_action_raw,
        bounce_action_corrected,
        half_period_corrected,
        eta_shape,
        eta2_shape,
        eckart_null_residual,
        effective_exponent,
        anharmonic_weight,
        delta_sigma_dunham,
        sigma_eff,
        orbit_family,
        action_consistency: true,
    })
}

/// Evaluate the two-moment Abel–Dunham Goswami factor directly from a
/// [`TurningQuadrature`] that includes `W(E)`, `τ_half(E)`, and `I_3(E)`.
pub fn goswami_factor_two_moment(
    energy: f64,
    barrier_energy: f64,
    reactant_energy: f64,
    quad: &TurningQuadrature,
    hbar: f64,
) -> Result<GoswamiFactor, SaddleError> {
    let input = GoswamiInput::from_turning_quadrature(
        energy,
        barrier_energy,
        reactant_energy,
        quad,
        hbar,
    );
    goswami_factor(&input)
}

/// Descriptive alias for [`GoswamiInput`].
pub type ConformalAbelDunhamInput = GoswamiInput;

/// Descriptive alias for [`GoswamiFactor`].
pub type ConformalAbelDunhamFactor = GoswamiFactor;

/// Descriptive alias for [`goswami_factor`].
pub fn conformal_abel_dunham_factor(
    input: &ConformalAbelDunhamInput,
) -> Result<ConformalAbelDunhamFactor, SaddleError> {
    goswami_factor(input)
}

/// Descriptive alias for [`goswami_factor_two_moment`].
pub fn conformal_abel_dunham_factor_two_moment(
    energy: f64,
    barrier_energy: f64,
    reactant_energy: f64,
    quad: &TurningQuadrature,
    hbar: f64,
) -> Result<ConformalAbelDunhamFactor, SaddleError> {
    goswami_factor_two_moment(energy, barrier_energy, reactant_energy, quad, hbar)
}

impl<D> LinebPath<D> {
    /// Evaluate the non-parametric Goswami anharmonic transmission factor
    /// `G(E) = exp(ln G(E))` directly from this path's measured spline
    /// abbreviated action `W(E)` and half-period `τ_half(E)` at zero extra
    /// surface evaluations.
    pub fn goswami_factor(
        &self,
        barrier_energy: f64,
        reactant_energy: f64,
    ) -> Result<GoswamiFactor, SaddleError> {
        let input = GoswamiInput::new(
            self.energy,
            barrier_energy,
            reactant_energy,
            self.action,
            self.half_period,
            self.hbar,
        );
        goswami_factor(&input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goswami_factor_recovers_exact_eckart_and_parabolic_limits() {
        // Parabolic barrier V(s) = 1 - ½ ω_b² s² with ω_b = 2, V_‡ = 1, V_R = 0:
        // At E = 0.6 (ΔE_‡ = 0.4), s_turn = √(2 ΔE_‡)/ω_b:
        let v_top = 1.0_f64;
        let v_react = 0.0_f64;
        let omega_b = 2.0_f64;
        let e = 0.6_f64;
        let s_turn = (2.0 * (v_top - e)).sqrt() / omega_b;
        let quad_para = desingularized_turning_quadrature(-s_turn, s_turn, e, 64, |s| {
            v_top - 0.5 * omega_b * omega_b * s * s
        })
        .expect("parabolic quadrature");
        let gf_para = goswami_factor_two_moment(e, v_top, v_react, &quad_para, 1.0)
            .expect("parabolic goswami factor");
        assert!((gf_para.eta_shape - 0.5).abs() < 1e-12);
        assert!(gf_para.eckart_null_residual.abs() < 1e-12);
        assert!(gf_para.delta_sigma_dunham.abs() < 1e-10);

        // Symmetric Eckart barrier V(s) = V_‡ sech²(s / a) with V_‡ = 1, a = 1.5:
        let a = 1.5_f64;
        let s_e = a * ((v_top / e).sqrt()).acosh();
        let quad_eck = desingularized_turning_quadrature(-s_e, s_e, e, 96, |s| {
            v_top / (s / a).cosh().powi(2)
        })
        .expect("eckart quadrature");
        let gf_eck = goswami_factor_two_moment(e, v_top, v_react, &quad_eck, 0.25)
            .expect("eckart goswami factor");
        assert!(
            gf_eck.eckart_null_residual.abs() < 1e-11,
            "Eckart null residual should vanish identically, got {:e}",
            gf_eck.eckart_null_residual
        );
        assert!((gf_eck.anharmonic_weight - 1.0).abs() < 1e-6);
        assert!(gf_eck.action_consistency);
    }
}
