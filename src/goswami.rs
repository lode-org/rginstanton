//! Non-parametric Goswami anharmonic transmission factor `G(E)` and
//! desingularized turning-point Abel–WKB moment quadrature.
//!
//! Given a fixed-energy path (such as a [`LinebPath`] or
//! turning-point bracket) with measured one-way abbreviated action
//! `W(E) = ∫ √(2(V − E)) ds`, half period `τ_half(E) = −∂W/∂E`, and optional
//! second-order Abel–WKB moment `I_3(E) = ∫ [2(V − E)]^{3/2} ds`, the Goswami
//! factor `G(E) = exp(ln G(E))` upgrades primitive WKB transmission
//! `exp(−2 W(E)/ℏ)` to a uniform Kemble–Dunham anharmonic transmission
//! probability `P(E) = 1 / (1 + exp(σ_eff(E)))` at zero additional electronic
//! structure evaluations.

use crate::error::SaddleError;
use crate::lineb::LinebPath;
use rgsafemath_core::{exact_sum_f64, log_sinh_positive, log1mexp};

/// Exact two-moment Abel–Dunham sextic perturbation ratio canceling `(17 a_4² + 20 a_6)`:
/// `W_2(ε) / W_{2,Eckart} = (3/2) a_4 + (5/16)(17 a_4² + 20 a_6) ε + O(ε²)` while
/// `d_1 − 3 d_2 = (1/128)(17 a_4² + 20 a_6) ε² + O(ε³)`, giving `(5/16)/(1/128) = 40`.
const TWO_MOMENT_SEXTIC_RATIO: f64 = (5.0 / 16.0) / (1.0 / 128.0);
/// Physical single-peaked barrier convexity window for dimensionless shape invariants `η, η_2 ∈ (0, 1)`.
const SHAPE_CONVEXITY_MIN: f64 = 0.05;
const SHAPE_CONVEXITY_MAX: f64 = 0.98;
/// Upper stability cap on the reconstructed two-moment anharmonicity weight.
const ANHARMONIC_WEIGHT_MAX: f64 = 4.0;
/// Orbit-family classification boundaries (`ΔE_‡/ΔV_‡`, `ΔE_R/ΔV_‡`, and `σ_eff`).
const NEAR_TOP_ENERGY_FRAC: f64 = 0.10;
const NEAR_TOP_SIGMA_MAX: f64 = 1.5;
const DEEP_TUNNELLING_ENERGY_FRAC: f64 = 0.15;
const DEEP_TUNNELLING_SIGMA_MIN: f64 = 12.0;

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

/// Quadrature rule for desingularized turning-point Abel–WKB moment integration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TurningQuadratureRule {
    /// Midpoint trigonometric substitution `s(ϑ) = ½(s_L + s_R) − ½(s_R − s_L) cos ϑ`
    /// (equivalently Chebyshev–Jacobi `α = β = −½` with exact `π / N` weights).
    #[default]
    TrigonometricMidpoint,
    /// Desingularized Gauss–Legendre rule (`α = β = 0`) on `ϑ ∈ [0, π]`.
    /// Uses `gauss_jacobi_quad::gauss_jacobi` (`libgjp_cinterp`) under
    /// `--features gjp-native` and Newton-refined pure-Rust Gauss–Legendre
    /// nodes and weights otherwise.
    GaussLegendre,
    /// Gauss–Jacobi rule with `α = β = −½` on `u ∈ (-1, 1)`, matching the
    /// `(1 − u²)^{-1/2}` turning-point singularity analytically.
    /// Uses `gauss_jacobi_quad::gauss_jacobi` under `--features gjp-native`
    /// and exact closed-form Chebyshev–Jacobi nodes and weights otherwise.
    GaussJacobi,
}

#[cfg(not(feature = "gjp-native"))]
fn legendre_p_and_deriv(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        return (x, 1.0);
    }
    let mut p_prev = 1.0_f64;
    let mut p_curr = x;
    for k in 2..=n {
        let kf = k as f64;
        let p_next = ((2.0 * kf - 1.0) * x * p_curr - (kf - 1.0) * p_prev) / kf;
        p_prev = p_curr;
        p_curr = p_next;
    }
    let nf = n as f64;
    let one_m_x2 = (1.0 - x) * (1.0 + x);
    let deriv = if one_m_x2.abs() < 1e-14 {
        let sign = if x < 0.0 && n.is_multiple_of(2) {
            -1.0
        } else {
            1.0
        };
        0.5 * nf * (nf + 1.0) * sign
    } else {
        nf * (p_prev - x * p_curr) / one_m_x2
    };
    (p_curr, deriv)
}

#[cfg(feature = "gjp-native")]
pub(crate) fn gauss_legendre_nodes_weights(n: usize) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let (nodes, weights) =
        gauss_jacobi_quad::gauss_jacobi(n, 0.0, 0.0, gauss_jacobi_quad::Method::Auto).map_err(
            |err| SaddleError::Solver(format!("gauss-jacobi-quad Gauss-Legendre failed: {err}")),
        )?;
    let w_sum = exact_sum_f64(&weights);
    if !w_sum.is_finite() || (w_sum - 2.0).abs() > 1e-12 {
        return Err(SaddleError::Solver(format!(
            "Gauss-Legendre weight sum mismatch: got {w_sum:.16e}, expected 2.0"
        )));
    }
    Ok((nodes, weights))
}

#[cfg(not(feature = "gjp-native"))]
pub(crate) fn gauss_legendre_nodes_weights(n: usize) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);
    let nf = n as f64;
    for i in 0..m {
        let theta = std::f64::consts::PI * (i as f64 + 0.75) / (nf + 0.5);
        let sin_t = theta.sin();
        let mut x = -(1.0
            - (nf - 1.0) / (8.0 * nf * nf * nf)
            - (39.0 - 28.0 / (sin_t * sin_t)) / (384.0 * nf.powi(4)))
            * theta.cos();
        if i == m - 1 && n % 2 == 1 {
            x = 0.0;
        }
        for _ in 0..16 {
            let (p, dp) = legendre_p_and_deriv(n, x);
            let dx = p / dp;
            x -= dx;
            if dx.abs() <= 4.0 * f64::EPSILON * (1.0 + x.abs()) {
                break;
            }
        }
        let (_, dp) = legendre_p_and_deriv(n, x);
        let w = 2.0 / ((1.0 - x) * (1.0 + x) * dp * dp);
        nodes[i] = x;
        weights[i] = w;
        nodes[n - 1 - i] = -x;
        weights[n - 1 - i] = w;
    }
    if n % 2 == 1 {
        nodes[m - 1] = 0.0;
    }
    let w_sum = exact_sum_f64(&weights);
    if !w_sum.is_finite() || (w_sum - 2.0).abs() > 1e-12 {
        return Err(SaddleError::Solver(format!(
            "Gauss-Legendre weight sum mismatch: got {w_sum:.16e}, expected 2.0"
        )));
    }
    Ok((nodes, weights))
}

#[cfg(feature = "gjp-native")]
fn gauss_jacobi_chebyshev_nodes_weights(n: usize) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let (nodes, weights) =
        gauss_jacobi_quad::gauss_jacobi(n, -0.5, -0.5, gauss_jacobi_quad::Method::Auto).map_err(
            |err| SaddleError::Solver(format!("gauss-jacobi-quad Gauss-Jacobi failed: {err}")),
        )?;
    let w_sum = exact_sum_f64(&weights);
    if !w_sum.is_finite() || (w_sum - std::f64::consts::PI).abs() > 1e-12 {
        return Err(SaddleError::Solver(format!(
            "Gauss-Jacobi weight sum mismatch: got {w_sum:.16e}, expected pi"
        )));
    }
    Ok((nodes, weights))
}

#[cfg(not(feature = "gjp-native"))]
fn gauss_jacobi_chebyshev_nodes_weights(n: usize) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let dtheta = std::f64::consts::PI / n as f64;
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for j in 0..n {
        let theta = (j as f64 + 0.5) * dtheta;
        nodes.push(-theta.cos());
        weights.push(dtheta);
    }
    Ok((nodes, weights))
}

/// Evaluate `W(E)`, `τ_half(E)`, `I_3(E)`, and `I_5(E)` across a turning bracket `[s_left, s_right]`
/// (`V(s_left) = V(s_right) = E`) using the midpoint trigonometric substitution
/// `s(ϑ) = ½(s_L + s_R) − ½(s_R − s_L) cos ϑ`, `ds = ½(s_R − s_L) sin ϑ dϑ`,
/// which analytically cancels the `1/√(V − E) ∝ 1/sin ϑ` turning-point singularity
/// and yields geometric (`O(e^{−2ρ M})`) convergence for all moments at zero extra
/// potential evaluations, with exact IEEE-754 summation via [`rgsafemath_core::exact_sum_f64`].
pub fn desingularized_turning_quadrature(
    s_left: f64,
    s_right: f64,
    energy: f64,
    samples: usize,
    potential: impl Fn(f64) -> f64,
) -> Result<TurningQuadrature, SaddleError> {
    desingularized_turning_quadrature_with_rule(
        s_left,
        s_right,
        energy,
        samples,
        TurningQuadratureRule::TrigonometricMidpoint,
        potential,
    )
}

/// Evaluate `W(E)`, `τ_half(E)`, `I_3(E)`, and `I_5(E)` across a turning bracket
/// `[s_left, s_right]` with an explicit [`TurningQuadratureRule`], accumulating
/// all four Abel–WKB moments with [`rgsafemath_core::exact_sum_f64`].
pub fn desingularized_turning_quadrature_with_rule(
    s_left: f64,
    s_right: f64,
    energy: f64,
    samples: usize,
    rule: TurningQuadratureRule,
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
    let mut w_terms = Vec::with_capacity(samples);
    let mut tau_terms = Vec::with_capacity(samples);
    let mut i3_terms = Vec::with_capacity(samples);
    let mut i5_terms = Vec::with_capacity(samples);

    let mut push_sample = |s: f64, ds: f64| -> Result<(), SaddleError> {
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
        let w_j = sigma * ds;
        let i3_j = w_j * sigma2;
        w_terms.push(w_j);
        tau_terms.push(ds / sigma);
        i3_terms.push(i3_j);
        i5_terms.push(i3_j * sigma2);
        Ok(())
    };

    match rule {
        TurningQuadratureRule::TrigonometricMidpoint => {
            let dtheta = std::f64::consts::PI / samples as f64;
            for j in 0..samples {
                let theta = (j as f64 + 0.5) * dtheta;
                let s = mid - half_span * theta.cos();
                let ds = half_span * theta.sin() * dtheta;
                push_sample(s, ds)?;
            }
        }
        TurningQuadratureRule::GaussLegendre => {
            // Composite Gauss–Legendre on ϑ ∈ [0, π] with panel degree capped at 16:
            // a single high-order panel clusters endpoints as 1 - |ξ| = O(n⁻²), which
            // composes with 1 - cos(ϑ) = O(ϑ²) into O(n⁻⁴) turning-point clustering and
            // amplifies 1-ULP turning-point rounding by O(n² ε_mach) in ds/√(V - E).
            const MAX_GL_PANEL_ORDER: usize = 16;
            let n_panels = samples.div_ceil(MAX_GL_PANEL_ORDER);
            let deg = samples.div_ceil(n_panels).max(4);
            let (nodes, weights) = gauss_legendre_nodes_weights(deg)?;
            let dtheta = std::f64::consts::PI / n_panels as f64;
            let th_half = 0.5 * dtheta;
            for panel in 0..n_panels {
                let th_mid = (panel as f64 + 0.5) * dtheta;
                for (&xi, &w) in nodes.iter().zip(weights.iter()) {
                    if !(xi.is_finite() && w.is_finite() && xi > -1.0 && xi < 1.0 && w > 0.0) {
                        return Err(SaddleError::Solver(
                            "invalid Gauss-Legendre node or weight inside (-1, 1)".into(),
                        ));
                    }
                    let theta = th_mid + th_half * xi;
                    let s = if theta <= std::f64::consts::FRAC_PI_2 {
                        let sh = (0.5 * theta).sin();
                        s_left + 2.0 * half_span * sh * sh
                    } else {
                        let sh = (0.5 * (std::f64::consts::PI - theta)).sin();
                        s_right - 2.0 * half_span * sh * sh
                    };
                    let ds = half_span * theta.sin() * (th_half * w);
                    push_sample(s, ds)?;
                }
            }
        }
        TurningQuadratureRule::GaussJacobi => {
            let (nodes, weights) = gauss_jacobi_chebyshev_nodes_weights(samples)?;
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                if !(x.is_finite() && w.is_finite() && x > -1.0 && x < 1.0 && w > 0.0) {
                    return Err(SaddleError::Solver(
                        "invalid Gauss-Jacobi node or weight inside (-1, 1)".into(),
                    ));
                }
                let s = mid + half_span * x;
                let sin_theta = ((1.0 - x) * (1.0 + x)).sqrt();
                let ds = half_span * sin_theta * w;
                push_sample(s, ds)?;
            }
        }
    }

    let w_sum = exact_sum_f64(&w_terms);
    let tau_sum = exact_sum_f64(&tau_terms);
    let i3_sum = exact_sum_f64(&i3_terms);
    let i5_sum = exact_sum_f64(&i5_terms);
    Ok(TurningQuadrature {
        one_way_action: w_sum,
        bounce_action: 2.0 * w_sum,
        half_period: tau_sum,
        moment_i3: i3_sum,
        moment_i5: i5_sum,
    })
}

/// Exact analytical regularized action, half-period, and third-moment tail
/// `(ΔW_tail, Δτ_half_tail, ΔI_3_tail)` for a local quadratic well model
/// `V(r) = (E + δV) − g_end r + ½ κ r²` (`κ = max(well_curvature, 0)`),
/// preserving the exact Legendre hierarchy `∂(ΔW)/∂(δV) = Δτ_half` and
/// `∂(ΔI_3)/∂(δV) = 3 ΔW`.
fn deep_tunnelling_endpoint_tail_moments(
    end_energy_gap: f64,
    parallel_force: f64,
    well_curvature: f64,
    floor_gradient: f64,
) -> Result<(f64, f64, f64), SaddleError> {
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
        return Ok((0.0, 0.0, 0.0));
    }
    let kappa = well_curvature.max(0.0);
    let two_kappa_dv = 2.0 * kappa * end_energy_gap;
    let g_end_sq = parallel_force * parallel_force;
    let g_floor_sq = floor_gradient * floor_gradient;
    let g0_sq = (g_end_sq - two_kappa_dv).max(0.0) + g_floor_sq;
    let g1_sq = g0_sq + two_kappa_dv;
    if !(g0_sq.is_finite() && g0_sq > 0.0 && g1_sq.is_finite() && g1_sq > 0.0) {
        return Err(SaddleError::Invalid(
            "effective turning-point slope vanishes without a positive floor_gradient".into(),
        ));
    }
    let g1 = g1_sq.sqrt();
    let x = two_kappa_dv / g1_sq;
    let (f_tau, f_w, f_i3) = if x < 0.25 {
        let mut tau_terms = Vec::with_capacity(32);
        let mut w_terms = Vec::with_capacity(32);
        let mut i3_terms = Vec::with_capacity(32);
        let mut xk = 1.0;
        for k in 0..32 {
            let m1 = (2 * k + 1) as f64;
            let m3 = (2 * k + 3) as f64;
            let m5 = (2 * k + 5) as f64;
            tau_terms.push(xk / m1);
            w_terms.push(2.0 * xk / (m1 * m3));
            i3_terms.push(6.0 * xk / (m1 * m3 * m5));
            xk *= x;
            if xk < 1e-18 {
                break;
            }
        }
        (
            exact_sum_f64(&tau_terms),
            exact_sum_f64(&w_terms),
            exact_sum_f64(&i3_terms),
        )
    } else {
        let sx = x.sqrt();
        let omx = g0_sq / g1_sq;
        let f_tau = (sx / omx.sqrt()).asinh() / sx;
        let f_w = (1.0 - omx * f_tau) / x;
        let f_i3 = (2.0 - 3.0 * omx * f_w) / (4.0 * x);
        (f_tau, f_w, f_i3)
    };
    let sqrt_2 = std::f64::consts::SQRT_2;
    let dtau_tail = (2.0 * end_energy_gap).sqrt() / g1 * f_tau;
    let dw_tail = sqrt_2 * end_energy_gap.powf(1.5) / g1 * f_w;
    let di3_tail = 2.0 * sqrt_2 * end_energy_gap.powf(2.5) / g1 * f_i3;
    if !(dw_tail.is_finite() && dtau_tail.is_finite() && di3_tail.is_finite()) {
        return Err(SaddleError::NonFinite("endpoint tail"));
    }
    Ok((dw_tail, dtau_tail, di3_tail))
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
    let (dw_tail, dtau_tail, _) = deep_tunnelling_endpoint_tail_moments(
        end_energy_gap,
        parallel_force,
        well_curvature,
        floor_gradient,
    )?;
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
    /// Dimensionless shape invariant `η_shape = S_0^corr / (4 ΔE_‡ τ_half^corr)`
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
///
/// Without the moment `I_3`, the anharmonic weight is a ratio of two numbers
/// that both vanish at the barrier top. With `ε` the depth below the top as a
/// fraction of the barrier, a relative error `δ` in the action or the half
/// period changes the weight by about `4 δ / ε`. The weight is 0 for `ε` below
/// about 7e-12, where the rounding of exact inputs would reach 1e-3 of it.
/// [`LinebPath::goswami_factor`] measures the weight without this loss.
pub fn goswami_factor(input: &GoswamiInput) -> Result<GoswamiFactor, SaddleError> {
    factor(input, None)
}

/// The departure of a barrier from a parabola, measured along its path.
struct PathDefect {
    /// `1 − W / (ΔE_‡ τ_half)`.
    value: f64,
    /// Its error from the rounding of the potential.
    rounding: f64,
}

fn factor(input: &GoswamiInput, path: Option<PathDefect>) -> Result<GoswamiFactor, SaddleError> {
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
    if !delta_v_barrier.is_finite() || delta_v_barrier <= 0.0 {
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

    let mut dw_tails = [0.0; 2];
    let mut dtau_tails = [0.0; 2];
    let mut di3_tails = [0.0; 2];
    for end in 0..2 {
        if input.endpoint_gaps[end] > 0.0 {
            let (dw, dt, di3) = deep_tunnelling_endpoint_tail_moments(
                input.endpoint_gaps[end],
                input.endpoint_parallel_forces[end],
                input.endpoint_curvatures[end],
                input.floor_gradient,
            )?;
            dw_tails[end] = dw;
            dtau_tails[end] = dt;
            di3_tails[end] = di3;
        }
    }

    let dw_tail_total = exact_sum_f64(&dw_tails);
    let one_way_action_corr = exact_sum_f64(&[input.one_way_action, dw_tails[0], dw_tails[1]]);
    let bounce_action_raw = 2.0 * input.one_way_action;
    let bounce_action_corrected = 2.0 * one_way_action_corr;
    let half_period_corrected = exact_sum_f64(&[input.half_period, dtau_tails[0], dtau_tails[1]]);
    let delta_e_top = input.barrier_energy - input.energy;
    let delta_e_reactant = input.energy - input.reactant_energy;
    let eps = (delta_e_top / delta_v_barrier).clamp(f64::EPSILON, 1.0);

    let eta_shape = bounce_action_corrected / (4.0 * delta_e_top * half_period_corrected);
    if !(eta_shape.is_finite()
        && eta_shape > SHAPE_CONVEXITY_MIN
        && eta_shape < SHAPE_CONVEXITY_MAX)
    {
        return Err(SaddleError::Invalid(format!(
            "goswami action_consistency failed: shape invariant eta_shape = {eta_shape:.4} is outside the physical convexity window ({SHAPE_CONVEXITY_MIN}, {SHAPE_CONVEXITY_MAX})"
        )));
    }
    let effective_exponent = 2.0 * eta_shape / (1.0 - eta_shape);

    let r = (delta_e_reactant / delta_v_barrier).clamp(0.0, 1.0).sqrt();
    let alpha_e = 2.0 * delta_e_reactant * half_period_corrected / input.hbar;
    let s0_raw_over_hbar = bounce_action_raw / input.hbar;
    let s0_corr_over_hbar = bounce_action_corrected / input.hbar;
    let b0 = 0.5 * s0_corr_over_hbar + alpha_e;
    let d1 = 1.0 - 2.0 * eta_shape;
    let zero_tol = f64::EPSILON.powf(0.75);
    // (1 − r)/(1 + r) without the cancellation of 1 − r at the top.
    let zeta = delta_e_top / delta_v_barrier / ((1.0 + r) * (1.0 + r));

    let (eta2_shape, eckart_null_residual, anharmonic_weight) = if let Some(i3) = input.moment_i3 {
        if !(i3.is_finite() && i3 > 0.0 && one_way_action_corr > 0.0) {
            return Err(SaddleError::Invalid(
                "goswami_factor requires finite positive moment_i3 and action".into(),
            ));
        }
        let i3_corr = exact_sum_f64(&[i3, di3_tails[0], di3_tails[1]]);
        let eta2 = i3_corr / (3.0 * delta_e_top * one_way_action_corr);
        if !(eta2.is_finite() && eta2 > SHAPE_CONVEXITY_MIN && eta2 < SHAPE_CONVEXITY_MAX) {
            return Err(SaddleError::Invalid(format!(
                "goswami action_consistency failed: second shape invariant eta2_shape = {eta2:.4} is outside ({SHAPE_CONVEXITY_MIN}, {SHAPE_CONVEXITY_MAX})"
            )));
        }
        let d2 = 1.0 - 2.0 * eta2;
        let eckart_null = d1 - 3.0 * d2;
        if zeta > zero_tol {
            let q1 = 3.0 * (4.0 * d2 - d1);
            let x_inv = ((1.0 + 8.0 * q1).max(0.0).sqrt() - 1.0) / 4.0;
            let z0_inv = ((1.0 + 8.0 * zeta).max(0.0).sqrt() - 1.0) / 4.0;
            let w_2mom = if z0_inv > f64::EPSILON {
                (x_inv / z0_inv) + TWO_MOMENT_SEXTIC_RATIO * (eckart_null / eps)
            } else {
                0.0
            };
            (
                Some(eta2),
                eckart_null,
                w_2mom.clamp(0.0, ANHARMONIC_WEIGHT_MAX),
            )
        } else {
            (Some(eta2), eckart_null, 0.0)
        }
    } else {
        let (defect, rounding) = path.map_or((d1, 0.0), |path| (path.value, path.rounding));
        let w_1mom = if zeta > zero_tol.max(rounding) {
            (defect / zeta).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (None, 0.0, w_1mom)
    };

    let delta_sigma_dunham = if alpha_e > 0.0 && anharmonic_weight > 0.0 {
        let log_sinh_alpha = log_sinh_positive(alpha_e);
        if log_sinh_alpha.is_finite() {
            let disc = 4.0 * b0 * b0 - std::f64::consts::PI * std::f64::consts::PI;
            let eckart_shift = if disc >= 0.0 {
                let d_eff = disc.sqrt();
                let d_minus_2b0 =
                    -(std::f64::consts::PI * std::f64::consts::PI) / (d_eff + 2.0 * b0);
                let cosh_tail = 2.0 * (-d_eff).exp().ln_1p();
                let sinh_tail = if alpha_e <= 16.0 {
                    exact_sum_f64(&[
                        2.0 * alpha_e,
                        -2.0 * log_sinh_alpha,
                        -2.0 * std::f64::consts::LN_2,
                    ])
                } else {
                    -2.0 * log1mexp(2.0 * alpha_e)
                };
                exact_sum_f64(&[d_minus_2b0, cosh_tail, sinh_tail])
            } else {
                // Thin-barrier analytic continuation: cosh(½ √(4 b_0² − π²))
                // becomes cos(½ √(π² − 4 b_0²)) when 4 b_0² < π². The sine of the
                // complement keeps its digits as b_0 → 0, where the cosine cancels.
                let c = (2.0 * b0 * b0 / (std::f64::consts::PI + (-disc).sqrt())).sin();
                if c <= 0.0 {
                    return Err(SaddleError::Invalid(
                        "thin-barrier Eckart continuation encountered non-positive cosine".into(),
                    ));
                }
                exact_sum_f64(&[2.0 * c.ln(), -2.0 * log_sinh_alpha, -s0_corr_over_hbar])
            };
            anharmonic_weight * eckart_shift
        } else {
            0.0
        }
    } else {
        0.0
    };

    let sigma_eff = exact_sum_f64(&[s0_corr_over_hbar, delta_sigma_dunham]);
    let tail_over_hbar = (2.0 * dw_tail_total) / input.hbar;

    let (log_one_plus_exp, log_g) = if sigma_eff >= 0.0 {
        let tail = (-sigma_eff).exp().ln_1p();
        (
            exact_sum_f64(&[sigma_eff, tail]),
            exact_sum_f64(&[-tail_over_hbar, -delta_sigma_dunham, -tail]),
        )
    } else {
        let lp = sigma_eff.exp().ln_1p();
        (lp, exact_sum_f64(&[s0_raw_over_hbar, -lp]))
    };
    let g = log_g.exp();
    let transmission = (-log_one_plus_exp).exp();
    let primitive_wkb = (-s0_raw_over_hbar).exp();

    let orbit_family = if delta_e_top <= NEAR_TOP_ENERGY_FRAC * delta_v_barrier
        || sigma_eff <= NEAR_TOP_SIGMA_MAX
    {
        OrbitFamily::NearTopThreshold
    } else if delta_e_reactant <= DEEP_TUNNELLING_ENERGY_FRAC * delta_v_barrier
        || dw_tail_total > 0.0
        || sigma_eff >= DEEP_TUNNELLING_SIGMA_MIN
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
    let input =
        GoswamiInput::from_turning_quadrature(energy, barrier_energy, reactant_energy, quad, hbar);
    goswami_factor(&input)
}

/// Zero-parameter conformal/drift Padé-[1/1] second quantum period
/// `W_2^dyn(E) = W_2(E) / [1 + max(0, W_{2,‡} - W_2(E))]`.
///
/// Properties:
/// - Agrees with `W_2(E)` identically through `O(ħ²)`, modifying only `O(ħ³)`
///   when `W_2(E)` drifts below its barrier-top value `W_{2,‡}`.
/// - Identical to `W_2(E)` on both parabolic (`W_2 ≡ 0`) and Eckart
///   (`W_2(E) ≡ W_{2,‡}`) barriers at every energy.
/// - Strictly monotone in `W_2(E)` and eliminates the `+½ W_2²` cumulant
///   overshoot of deep tunnelling on rapidly decaying Gaussian barriers.
#[inline]
pub fn effective_w2_dynamic(w2: f64, w2_top: f64) -> f64 {
    let drift = (w2_top - w2).max(0.0);
    w2 / (1.0 + drift)
}

/// Thermal Boltzmann-weighted Goswami flux evaluated by delegating the energy
/// integral to [`rgmin::laplace_quad::integrate_laplace_1d`].
#[derive(Clone, Debug)]
pub struct ThermalGoswamiResult {
    /// Inverse temperature `β = 1 / (k_B T)`.
    pub beta: f64,
    /// Uniform Kemble flux `ln(β ∫ e^{-β(E - V_‡)} [1 + exp(W_0)]^{-1} dE)`.
    pub log_flux_kemble: f64,
    /// Static Dunham–Kemble flux using raw `W_2(E)`.
    pub log_flux_static: f64,
    /// Dynamic conformal/drift Padé-[1/1] flux using [`effective_w2_dynamic`].
    pub log_flux_dynamic: f64,
    /// Full three-tier Laplace / Split-Laplace / PSIS / Slice+Bridge diagnostics
    /// from [`rgmin::laplace_quad::LaplaceQuadEstimate`].
    pub dynamic: rgmin::laplace_quad::LaplaceQuadEstimate,
}

#[inline]
fn log_kemble_transmission(sigma: f64) -> f64 {
    if sigma > 0.0 {
        -sigma - (-sigma).exp().ln_1p()
    } else {
        -sigma.exp().ln_1p()
    }
}

/// Integrate the thermal Goswami tunnelling flux
/// `ln(β ∫_{e_min}^{e_max} exp(-β (E - barrier_energy)) / (1 + exp(W_0(E) + W_2^dyn(E))) dE)`
/// using [`rgmin::laplace_quad::integrate_laplace_1d`], automatically placing
/// an interior Split-Laplace seam at `barrier_energy` when inside `(e_min, e_max)`.
#[allow(clippy::too_many_arguments)]
pub fn goswami_thermal_factor<FW0, FW2>(
    beta: f64,
    e_min: f64,
    e_max: f64,
    barrier_energy: f64,
    w2_top: f64,
    w0_of_e: FW0,
    w2_of_e: FW2,
    opts: &rgmin::laplace_quad::LaplaceQuadOptions,
) -> Result<ThermalGoswamiResult, SaddleError>
where
    FW0: Fn(f64) -> f64,
    FW2: Fn(f64) -> f64,
{
    if !(beta.is_finite() && beta > 0.0 && e_min.is_finite() && e_max.is_finite() && e_max > e_min)
    {
        return Err(SaddleError::Invalid(
            "goswami_thermal_factor requires positive finite beta and e_max > e_min".into(),
        ));
    }
    let mut local_opts = opts.clone();
    if barrier_energy > e_min && barrier_energy < e_max {
        local_opts.breakpoints_1d.push(barrier_energy);
    }
    let seed = barrier_energy.clamp(
        e_min + 0.05 * (e_max - e_min),
        e_max - 0.05 * (e_max - e_min),
    );
    let log_beta = beta.ln();

    let est_kemble = rgmin::laplace_quad::integrate_laplace_1d(
        |e| -beta * (e - barrier_energy) + log_kemble_transmission(w0_of_e(e)),
        e_min,
        e_max,
        seed,
        &local_opts,
    )
    .map_err(|err| SaddleError::Invalid(format!("rgmin::laplace_quad (kemble): {err}")))?;

    let est_static = rgmin::laplace_quad::integrate_laplace_1d(
        |e| -beta * (e - barrier_energy) + log_kemble_transmission(w0_of_e(e) + w2_of_e(e)),
        e_min,
        e_max,
        seed,
        &local_opts,
    )
    .map_err(|err| SaddleError::Invalid(format!("rgmin::laplace_quad (static): {err}")))?;

    let est_dyn = rgmin::laplace_quad::integrate_laplace_1d(
        |e| {
            let w2d = effective_w2_dynamic(w2_of_e(e), w2_top);
            -beta * (e - barrier_energy) + log_kemble_transmission(w0_of_e(e) + w2d)
        },
        e_min,
        e_max,
        seed,
        &local_opts,
    )
    .map_err(|err| SaddleError::Invalid(format!("rgmin::laplace_quad (dynamic): {err}")))?;

    Ok(ThermalGoswamiResult {
        beta,
        log_flux_kemble: log_beta + est_kemble.log_z_dynamic,
        log_flux_static: log_beta + est_static.log_z_dynamic,
        log_flux_dynamic: log_beta + est_dyn.log_z_dynamic,
        dynamic: est_dyn,
    })
}

impl<D> LinebPath<D> {
    /// Evaluate the non-parametric Goswami anharmonic transmission factor
    /// `G(E) = exp(ln G(E))` directly from this path's measured spline
    /// abbreviated action `W(E)` and half-period `τ_half(E)` at zero extra
    /// surface evaluations.
    ///
    /// The anharmonic weight comes from one integral along the path that
    /// vanishes on a parabola, so the errors of `W` and `τ_half` do not enter
    /// it. What is left near the top is the rounding of the potential. The
    /// weight is 0 once that rounding exceeds what the weight is made of. With
    /// `ε` the depth below the top as a fraction of the barrier, this happens
    /// for `ε` below about 3e-8 when energies are counted from the reactant,
    /// and below about 7e-12 when they are counted from the barrier top.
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
        let delta_e_top = barrier_energy - self.energy;
        let largest = self.energy.abs().max(barrier_energy.abs());
        let defect = self.shape.map(|shape| PathDefect {
            value: shape.defect(delta_e_top),
            rounding: f64::EPSILON * largest / delta_e_top,
        });
        factor(&input, defect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weight_without_i3_keeps_its_limit_at_the_barrier_top() {
        type Barrier = (fn(f64) -> f64, f64);
        let barriers: [Barrier; 3] = [
            (|s| -s.tanh().powi(2), 1.0),
            (|s| -s * s, 0.0),
            (|s| (-s * s).exp_m1(), 0.75),
        ];
        for depth in [1e-6_f64, 1e-8, 1e-10] {
            let turns = [
                depth.sqrt().atanh(),
                depth.sqrt(),
                (-(-depth).ln_1p()).sqrt(),
            ];
            for ((v, limit), turn) in barriers.into_iter().zip(turns) {
                let quad = desingularized_turning_quadrature(-turn, turn, -depth, 64, v).unwrap();
                let input = GoswamiInput::new(
                    -depth,
                    0.0,
                    -1.0,
                    quad.one_way_action,
                    quad.half_period,
                    1.0,
                );
                let weight = goswami_factor(&input).unwrap().anharmonic_weight;
                // The weight multiplies the rounding of the action and the
                // half period, a few dozen ulps here, by 4 / depth.
                let allowed = depth + 128.0 * f64::EPSILON / depth;
                assert!(
                    (weight - limit).abs() <= allowed,
                    "depth {depth:e}: {weight}, limit {limit}"
                );
            }
        }
    }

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
        let quad_eck =
            desingularized_turning_quadrature(-s_e, s_e, e, 96, |s| v_top / (s / a).cosh().powi(2))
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

    #[test]
    fn deep_tunnelling_endpoint_tail_matches_linear_and_harmonic_exact_integrals() {
        // Exact linear ramp V(r) = (E + dV) - g * r:
        // Δτ = √(2 dV) / g, ΔW = (2 √2 / 3) dV^{3/2} / g, ΔI_3 = (4 √2 / 5) dV^{5/2} / g.
        let dv = 0.25_f64;
        let g = 1.8_f64;
        let (dw_lin, dtau_lin, di3_lin) =
            deep_tunnelling_endpoint_tail_moments(dv, g, 0.0, 0.0).unwrap();
        let expected_tau = (2.0 * dv).sqrt() / g;
        let expected_w = (2.0 * std::f64::consts::SQRT_2 / 3.0) * dv.powf(1.5) / g;
        let expected_i3 = (4.0 * std::f64::consts::SQRT_2 / 5.0) * dv.powf(2.5) / g;
        assert!((dtau_lin - expected_tau).abs() < 1e-14);
        assert!((dw_lin - expected_w).abs() < 1e-14);
        assert!((di3_lin - expected_i3).abs() < 1e-14);

        // Exact harmonic well V(r) = ½ κ r² truncated at V_end = E + dV across regimes of x = 2 κ dV / g².
        for &x_target in &[1e-5_f64, 0.04, 0.06, 0.5, 0.95] {
            let kappa = x_target * g * g / (2.0 * dv);
            let (dw, dtau, di3) = deep_tunnelling_endpoint_tail_moments(dv, g, kappa, 0.0).unwrap();
            // Upward well curvature slows the approach to the turning point, increasing all tails.
            assert!(dtau > expected_tau);
            assert!(dw > expected_w);
            assert!(di3 > expected_i3);
            // Exact Legendre hierarchy: ∂(ΔW)/∂(δV) = Δτ and ∂(ΔI_3)/∂(δV) = 3 ΔW.
            let h = 1e-7;
            let (dw_p, _, di3_p) =
                deep_tunnelling_endpoint_tail_moments(dv + h, g, kappa, 0.0).unwrap();
            let (dw_m, _, di3_m) =
                deep_tunnelling_endpoint_tail_moments(dv - h, g, kappa, 0.0).unwrap();
            assert!(((dw_p - dw_m) / (2.0 * h) - dtau).abs() / dtau < 1e-8);
            assert!(((di3_p - di3_m) / (2.0 * h) - 3.0 * dw).abs() / (3.0 * dw) < 1e-8);
        }

        // Well-bottom limit E -> V_min+ (g² = 2 κ dV) regularized by floor_gradient -> ΔW -> dV / √κ.
        let kappa = 2.0_f64;
        let g_well = (2.0 * kappa * dv).sqrt();
        let (dw_bot, dtau_bot) = deep_tunnelling_endpoint_tail(dv, g_well, kappa, 1e-6).unwrap();
        assert!((dw_bot - dv / kappa.sqrt()).abs() / (dv / kappa.sqrt()) < 1e-5);
        assert!(dtau_bot.is_finite() && dtau_bot > expected_tau);
    }

    #[test]
    fn goswami_factor_matches_exact_thin_eckart_and_deep_tunnelling_limits() {
        // Thin symmetric Eckart barrier (4 b_0² < π²) where cosh(½ √(4 b_0² − π²))
        // analytically continues to cos(½ √(π² − 4 b_0²)).
        let v_top = 1.0_f64;
        let v_react = 0.0_f64;
        let a = 1.5_f64;
        let hbar = 5.0_f64;
        let b0_exact = std::f64::consts::PI * a * (2.0 * v_top).sqrt() / hbar;
        assert!(4.0 * b0_exact * b0_exact < std::f64::consts::PI * std::f64::consts::PI);

        for &e in &[0.05_f64, 0.25, 0.70] {
            let s_e = a * (v_top / e).sqrt().acosh();
            let quad = desingularized_turning_quadrature(-s_e, s_e, e, 128, |s| {
                v_top / (s / a).cosh().powi(2)
            })
            .unwrap();
            let gf = goswami_factor_two_moment(e, v_top, v_react, &quad, hbar).unwrap();
            let alpha = std::f64::consts::PI * a * (2.0 * e).sqrt() / hbar;
            let c = (0.5
                * (std::f64::consts::PI * std::f64::consts::PI - 4.0 * b0_exact * b0_exact).sqrt())
            .cos();
            let p_exact = alpha.sinh().powi(2) / (alpha.sinh().powi(2) + c * c);
            assert!(
                (gf.transmission - p_exact).abs() / p_exact < 1e-9,
                "thin Eckart E={e}: got {}, expected {}",
                gf.transmission,
                p_exact
            );
        }

        // Deep tunnelling (σ_eff >> 40): verify log_g stays accurate without catastrophic cancellation.
        let e = 0.1_f64;
        let s_e = a * (v_top / e).sqrt().acosh();
        let quad = desingularized_turning_quadrature(-s_e, s_e, e, 128, |s| {
            v_top / (s / a).cosh().powi(2)
        })
        .unwrap();
        let gf_deep = goswami_factor_two_moment(e, v_top, v_react, &quad, 0.005).unwrap();
        assert!(gf_deep.sigma_eff > 500.0);
        assert!((gf_deep.log_g + gf_deep.delta_sigma_dunham).abs() < 1e-12);
    }

    #[test]
    fn goswami_factor_keeps_the_dunham_shift_near_the_reactant_energy() {
        // V(s) = cos² s with the closed W = 2√2 [E(k) − ε K(k)] and τ = √2 K(k)
        // at k² = 1 − ε, and the shift from mpmath at 60 digits.
        for (energy, action, half_period, shift) in [
            (
                1e-8,
                2.828_426_967_816_076_5,
                14.985_904_588_987_497,
                22.492_669_376_023_44,
            ),
            (
                1e-10,
                2.828_427_122_851_254,
                18.242_251_622_509_265,
                30.872_712_022_204_844,
            ),
            (
                1e-14,
                2.828_427_124_745_935_4,
                24.754_945_756_149_21,
                48.137_672_534_088_38,
            ),
        ] {
            let input = GoswamiInput::new(energy, 1.0, 0.0, action, half_period, 1.0);
            let got = goswami_factor(&input).unwrap().delta_sigma_dunham;
            assert!((got - shift).abs() < 3e-14, "{energy:e}: {got} vs {shift}");
        }
    }

    #[test]
    fn goswami_factor_keeps_its_digits_on_a_very_thin_barrier() {
        // Shifts from mpmath at 80 digits. b_0 goes from 0.4 to 4e-8.
        for (hbar, shift) in [
            (1.0, 29.246_054_842_095_177),
            (1e3, 18.806_920_067_693_217),
            (1e7, 4.070_720_661_920_594_6),
        ] {
            let input = GoswamiInput::new(1e-10, 1.0, 0.0, 0.4, 2.0, hbar);
            let got = goswami_factor(&input).unwrap().delta_sigma_dunham;
            assert!((got - shift).abs() < 3e-14, "{hbar:e}: {got} vs {shift}");
        }
    }

    #[test]
    fn effective_w2_dynamic_preserves_parabolic_and_eckart_and_damps_drift() {
        assert_eq!(effective_w2_dynamic(0.0, 0.0), 0.0);
        let w2_eck = -std::f64::consts::PI / (24.0 * 12.0);
        assert!((effective_w2_dynamic(w2_eck, w2_eck) - w2_eck).abs() < 1e-15);
        // Negative drift below w2_top is damped smoothly without changing sign
        let w2_deep = -0.8;
        let w2_top = -0.05;
        let damped = effective_w2_dynamic(w2_deep, w2_top);
        assert!(damped < 0.0 && damped > w2_deep);
    }

    #[test]
    fn goswami_thermal_factor_delegates_to_rgmin_laplace_quad_on_eckart() {
        // Symmetric Eckart V(s) = sech²(s) with opacity alpha = 12 (hbar = 1/alpha * sqrt(2) * pi -> beta_c = pi * sqrt(2))
        // In reduced units V_0 = 1, a = 1, m = 1, hbar = sqrt(2)*pi / 12:
        let alpha = 12.0_f64;
        let beta_c = 2.0 * alpha;
        let w2_top = -std::f64::consts::PI * std::f64::consts::PI / (8.0 * alpha);
        // Exact symmetric Eckart W_0(E) = 2 * alpha * (1 - sqrt(E)) for E in (0, 1], continued linearly above 1
        let w0 = |e: f64| -> f64 {
            if e <= 1.0 {
                2.0 * alpha * (1.0 - e.max(0.0).sqrt())
            } else {
                -alpha * (e - 1.0)
            }
        };
        let res = goswami_thermal_factor(
            1.5 * beta_c,
            1e-6,
            4.0,
            1.0,
            w2_top,
            w0,
            |_| w2_top,
            &rgmin::laplace_quad::LaplaceQuadOptions::default(),
        )
        .expect("thermal goswami on Eckart");
        assert!((res.log_flux_dynamic - res.log_flux_static).abs() < 1e-12);
        assert!(res.log_flux_dynamic > res.log_flux_kemble);
        assert!(res.dynamic.psis_k_hat < 0.7);
    }

    #[test]
    fn turning_quadrature_rules_agree_on_parabolic_and_eckart_moments() {
        let v_top = 1.0_f64;
        let v_react = 0.0_f64;
        let omega_b = 2.0_f64;
        let e_para = 0.6_f64;
        let delta_e = v_top - e_para;
        let s_turn = (2.0 * delta_e).sqrt() / omega_b;
        let exact_tau = std::f64::consts::PI / omega_b;
        let exact_w = std::f64::consts::PI * delta_e / omega_b;
        let exact_i3 = 1.5 * std::f64::consts::PI * delta_e * delta_e / omega_b;
        let exact_i5 = 2.5 * std::f64::consts::PI * delta_e.powi(3) / omega_b;

        for &samples in &[33usize, 64] {
            for rule in [
                TurningQuadratureRule::TrigonometricMidpoint,
                TurningQuadratureRule::GaussLegendre,
                TurningQuadratureRule::GaussJacobi,
            ] {
                let q = desingularized_turning_quadrature_with_rule(
                    -s_turn,
                    s_turn,
                    e_para,
                    samples,
                    rule,
                    |s| v_top - 0.5 * omega_b * omega_b * s * s,
                )
                .expect("parabolic quadrature");
                assert!((q.half_period - exact_tau).abs() < 1e-13);
                assert!((q.one_way_action - exact_w).abs() < 1e-13);
                assert!((q.bounce_action - 2.0 * exact_w).abs() < 1e-13);
                assert!((q.moment_i3 - exact_i3).abs() < 1e-13);
                assert!((q.moment_i5 - exact_i5).abs() < 1e-13);
            }
        }

        // Symmetric Eckart barrier cross-check across all three rules.
        let a = 1.5_f64;
        let e_eck = 0.35_f64;
        let s_e = a * (v_top / e_eck).sqrt().acosh();
        let ref_q = desingularized_turning_quadrature_with_rule(
            -s_e,
            s_e,
            e_eck,
            96,
            TurningQuadratureRule::TrigonometricMidpoint,
            |s| v_top / (s / a).cosh().powi(2),
        )
        .expect("reference eckart quadrature");

        for rule in [
            TurningQuadratureRule::GaussLegendre,
            TurningQuadratureRule::GaussJacobi,
        ] {
            let q = desingularized_turning_quadrature_with_rule(-s_e, s_e, e_eck, 96, rule, |s| {
                v_top / (s / a).cosh().powi(2)
            })
            .expect("eckart rule quadrature");
            assert!((q.one_way_action - ref_q.one_way_action).abs() / ref_q.one_way_action < 1e-12);
            assert!((q.half_period - ref_q.half_period).abs() / ref_q.half_period < 1e-12);
            assert!((q.moment_i3 - ref_q.moment_i3).abs() / ref_q.moment_i3 < 1e-12);
            assert!((q.moment_i5 - ref_q.moment_i5).abs() / ref_q.moment_i5 < 1e-12);
            let gf = goswami_factor_two_moment(e_eck, v_top, v_react, &q, 0.25)
                .expect("eckart goswami factor");
            assert!(gf.eckart_null_residual.abs() < 1e-11);
            assert!((gf.anharmonic_weight - 1.0).abs() < 1e-6);
        }
    }
}
