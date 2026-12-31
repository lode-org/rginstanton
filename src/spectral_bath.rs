//! Escape rate of a parabolic barrier coupled to a harmonic bath.
//!
//! The memory kernel of a spectral density `J` is
//!
//! ```text
//! Gamma(nu) = (2/pi) integral_0^infinity J(omega)/omega * nu^2 / (omega^2 + nu^2) d omega.
//! ```
//!
//! Ohmic friction `J(omega) = eta omega` makes that integral diverge, so the
//! kernel and a discretization are refused. Its value at one finite frequency
//! is still `eta |nu|`, which is what the crossover and the Wolynes product
//! use. Drude friction `J(omega) = eta omega omega_c^2 / (omega^2 + omega_c^2)`
//! is normalizable and gives `Gamma(nu) = eta omega_c |nu| / (omega_c + |nu|)`.
//!
//! Above the crossover the rate is
//!
//! ```text
//! k = (omega_0 / 2 pi) (mu / omega_b) Xi exp(-beta V),
//! Xi = product_{n=1}^infinity
//!     (nu_n^2 + omega_0^2 + nu_n gamma(nu_n))
//!     / (nu_n^2 - omega_b^2 + nu_n gamma(nu_n)),
//! nu_n = 2 pi n k_B T / hbar.
//! ```
//!
//! `mu` solves `mu^2 + mu gamma(mu) - omega_b^2 = 0`. The eigenvalues and
//! this crossover are (5.1)-(5.3) of Hänggi, Z. Phys. B 68, 181 (1987),
//! doi:10.1007/BF01304224, and (3.20)-(3.27) of Hänggi, Talkner and Borkovec,
//! Rev. Mod. Phys. 62, 251 (1990), doi:10.1103/RevModPhys.62.251. The product
//! is the one Wolynes evaluates for an ohmic bath, Phys. Rev. Lett. 47, 968
//! (1981), doi:10.1103/PhysRevLett.47.968. The same rate with `Gamma` replaced
//! by a sum over discrete oscillators is the bath before it is integrated out.
//!
//! The first factors are multiplied and the logarithm of the rest is one
//! integral from `N + 1/2`, by the Euler-Maclaurin formula. That integral is
//! taken over panels that double in length, so a friction or a cutoff far above
//! the last factor of the direct part is still resolved.

use ndarray::Array2;

use crate::bath_response::{BathModel, invalid};
use crate::error::SaddleError;
use gauss_jacobi_quad::rules::gauss_legendre;
use rgsafemath_core::{ln1p_certified, sum2};

/// Factors that are multiplied before the integral takes over. The first
/// Euler-Maclaurin term left out is `7/5760` times a third derivative there.
const PRODUCT_TERMS: usize = 2048;
/// The integrand has its singularities on the negative real axis or on the
/// imaginary axis, so `n` points on `[x, 2x]` leave a relative error of order
/// `(3 + sqrt(8))^(-2n)`.
const PANEL_POINTS: usize = 16;
/// A panel of an integrand that falls as `1/x^2` is half the one before it.
const PANEL_LIMIT: usize = 512;

/// Laplace transform of a memory friction.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum MemoryFriction {
    /// `gamma(z) = eta`. The reorganization integral diverges.
    Ohmic {
        /// Friction coefficient `eta`.
        friction: f64,
    },
    /// `gamma(z) = eta omega_c / (omega_c + z)`.
    Drude {
        /// Friction coefficient `eta`.
        friction: f64,
        /// Cutoff `omega_c`.
        cutoff: f64,
    },
}

/// Well and barrier of a parabolic model, both as positive frequencies.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ParabolicBarrier {
    /// Positive curvature at the bottom of the well, as an angular frequency.
    pub well_frequency: f64,
    /// Positive curvature at the barrier top, as an angular frequency.
    pub barrier_frequency: f64,
    /// Barrier height above the bottom of the well.
    pub barrier_height: f64,
}

impl ParabolicBarrier {
    /// A barrier with positive frequencies and a nonnegative height.
    pub fn new(
        well_frequency: f64,
        barrier_frequency: f64,
        barrier_height: f64,
    ) -> Result<Self, SaddleError> {
        let barrier = Self {
            well_frequency,
            barrier_frequency,
            barrier_height,
        };
        barrier_ok(barrier)?;
        Ok(barrier)
    }
}

/// Oscillators that discretize a Drude bath, with the counterterm absorbed
/// into `coupling_squared / frequency^2`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DiscreteOscillators {
    /// Angular frequencies, all positive.
    pub frequencies: Vec<f64>,
    /// `C_j^2`, so the relaxed kernel is `sum C_j^2 nu^2 / (omega_j^2 (omega_j^2 + nu^2))`.
    pub coupling_squared: Vec<f64>,
}

impl DiscreteOscillators {
    /// Oscillators with positive frequencies and nonnegative couplings.
    pub fn new(frequencies: Vec<f64>, coupling_squared: Vec<f64>) -> Result<Self, SaddleError> {
        if frequencies.len() != coupling_squared.len() || frequencies.is_empty() {
            return Err(invalid(
                "oscillator frequencies and couplings must have one common length",
            ));
        }
        if frequencies
            .iter()
            .any(|frequency| !frequency.is_finite() || *frequency <= 0.0)
        {
            return Err(invalid("a bath frequency of zero is refused"));
        }
        if coupling_squared
            .iter()
            .any(|coupling| !coupling.is_finite() || *coupling < 0.0)
        {
            return Err(invalid("a negative spectral density is refused"));
        }
        Ok(Self {
            frequencies,
            coupling_squared,
        })
    }
}

impl MemoryFriction {
    fn check(self) -> Result<(), SaddleError> {
        match self {
            Self::Ohmic { friction } => {
                if !friction.is_finite() || friction < 0.0 {
                    return Err(invalid(
                        "a friction coefficient must be finite and nonnegative",
                    ));
                }
            }
            Self::Drude { friction, cutoff } => {
                if !friction.is_finite() || friction < 0.0 {
                    return Err(invalid(
                        "a friction coefficient must be finite and nonnegative",
                    ));
                }
                if !cutoff.is_finite() || cutoff <= 0.0 {
                    return Err(invalid("a Drude cutoff must be finite and positive"));
                }
            }
        }
        Ok(())
    }

    /// `gamma(z)` at a positive frequency. Ohmic friction is finite here.
    pub fn laplace(self, frequency: f64) -> Result<f64, SaddleError> {
        self.check()?;
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(invalid("a memory frequency must be finite and positive"));
        }
        Ok(match self {
            Self::Ohmic { friction } => friction,
            Self::Drude { friction, cutoff } => friction * cutoff / (cutoff + frequency),
        })
    }

    /// Relaxed kernel `Gamma(nu) = |nu| gamma(|nu|)`.
    ///
    /// Strict ohmic friction is refused: `integral J(omega) / omega d omega`
    /// diverges, so the bath is not normalizable. The crossover and the
    /// Wolynes product remain available, because they evaluate `gamma` at
    /// finite Matsubara frequencies.
    pub fn kernel(self, shift: f64) -> Result<f64, SaddleError> {
        self.check()?;
        if !shift.is_finite() {
            return Err(SaddleError::NonFinite("memory kernel shift"));
        }
        if matches!(self, Self::Ohmic { .. }) {
            return Err(invalid(
                "an ohmic bath is not normalizable: the reorganization integral diverges",
            ));
        }
        let magnitude = shift.abs();
        if magnitude == 0.0 {
            return Ok(0.0);
        }
        Ok(magnitude * self.laplace(magnitude)?)
    }
}

fn barrier_ok(barrier: ParabolicBarrier) -> Result<(), SaddleError> {
    if !barrier.well_frequency.is_finite()
        || barrier.well_frequency <= 0.0
        || !barrier.barrier_frequency.is_finite()
        || barrier.barrier_frequency <= 0.0
        || !barrier.barrier_height.is_finite()
        || barrier.barrier_height < 0.0
    {
        return Err(invalid(
            "well and barrier frequencies must be positive and the height finite and nonnegative",
        ));
    }
    Ok(())
}

fn thermal_ok(temperature: f64, hbar: f64, boltzmann: f64) -> Result<(), SaddleError> {
    if !temperature.is_finite()
        || temperature <= 0.0
        || !hbar.is_finite()
        || hbar <= 0.0
        || !boltzmann.is_finite()
        || boltzmann <= 0.0
    {
        return Err(invalid(
            "temperature, hbar and Boltzmann's constant must be positive",
        ));
    }
    Ok(())
}

/// Largest temperature at which a barrier eigenvalue vanishes.
///
/// Returns `hbar * mu / (2 pi k_B)`, with `mu` the positive root of
/// `mu^2 + mu gamma(mu) - omega_b^2 = 0`.
pub fn crossover_temperature(
    memory: MemoryFriction,
    barrier_frequency: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError> {
    memory.check()?;
    if !barrier_frequency.is_finite() || barrier_frequency <= 0.0 {
        return Err(invalid("a barrier frequency must be finite and positive"));
    }
    if !hbar.is_finite() || hbar <= 0.0 || !boltzmann.is_finite() || boltzmann <= 0.0 {
        return Err(invalid("hbar and Boltzmann's constant must be positive"));
    }
    let reactive = reactive_frequency(&memory_of(memory), barrier_frequency)?;
    Ok(crossover_of(reactive, hbar, boltzmann))
}

fn crossover_of(reactive: f64, hbar: f64, boltzmann: f64) -> f64 {
    hbar * reactive / (2.0 * std::f64::consts::PI * boltzmann)
}

/// Positive root of `mu^2 + Gamma(mu) - omega_b^2`.
fn reactive_frequency<F>(kernel: &F, barrier_frequency: f64) -> Result<f64, SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    rgmin::root::bisect(
        |frequency| -> Result<f64, SaddleError> {
            Ok(frequency * frequency + kernel(frequency)? - barrier_frequency * barrier_frequency)
        },
        f64::MIN_POSITIVE,
        barrier_frequency,
    )
    .map_err(|error| SaddleError::Solver(format!("reactive frequency failed: {error}")))
}

/// `sum_{n >= 1} term(n nu_1)` for a smooth term that falls as `1/nu^2`.
fn matsubara_sum<F>(fundamental: f64, term: F) -> Result<f64, SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    let at = |index: f64| term(index * fundamental);
    let mut parts = Vec::with_capacity(PRODUCT_TERMS + 64);
    for index in 1..=PRODUCT_TERMS {
        parts.push(at(index as f64)?);
    }
    let slope = at(PRODUCT_TERMS as f64 + 1.0)? - parts[PRODUCT_TERMS - 1];
    parts.push(slope / 24.0);
    let rule = gauss_legendre(PANEL_POINTS)
        .map_err(|error| SaddleError::Solver(format!("Gauss-Legendre rule failed: {error}")))?;
    let mut start = PRODUCT_TERMS as f64 + 0.5;
    for _ in 0..PANEL_LIMIT {
        let mut panel = 0.0;
        for (above, weight) in rule.one_plus_x.iter().zip(&rule.weights) {
            panel += 0.5 * start * weight * at(start * (1.0 + 0.5 * above))?;
        }
        parts.push(panel);
        let total = sum2(&parts);
        if !total.is_finite() {
            return Err(SaddleError::NonFinite("Matsubara sum"));
        }
        // The panels left out add up to about this one.
        if panel.abs() <= 0.5 * f64::EPSILON * total.abs() {
            return Ok(total);
        }
        start *= 2.0;
    }
    Err(SaddleError::Solver(
        "the Matsubara sum does not converge: the terms must fall as 1/nu^2".into(),
    ))
}

fn fundamental_frequency(temperature: f64, hbar: f64, boltzmann: f64) -> f64 {
    2.0 * std::f64::consts::PI * boltzmann * temperature / hbar
}

fn memory_of(memory: MemoryFriction) -> impl Fn(f64) -> Result<f64, SaddleError> {
    move |frequency| Ok(frequency * memory.laplace(frequency)?)
}

/// Reactive frequency and `ln Xi`, both above the crossover only.
fn reactive_and_log_factor<F>(
    kernel: &F,
    barrier: ParabolicBarrier,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<(f64, f64), SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    barrier_ok(barrier)?;
    thermal_ok(temperature, hbar, boltzmann)?;
    let reactive = reactive_frequency(kernel, barrier.barrier_frequency)?;
    // The same expression as `crossover_temperature`, so that value is refused.
    if temperature <= crossover_of(reactive, hbar, boltzmann) {
        return Err(invalid(
            "the rate formula is defined only above the crossover temperature",
        ));
    }
    let well = barrier.well_frequency * barrier.well_frequency;
    let top = barrier.barrier_frequency * barrier.barrier_frequency;
    let fundamental = fundamental_frequency(temperature, hbar, boltzmann);
    let logarithm = matsubara_sum(fundamental, |frequency| {
        let memory = kernel(frequency)?;
        if !memory.is_finite() || memory < 0.0 {
            return Err(invalid("a memory kernel must be finite and nonnegative"));
        }
        let factor = frequency * frequency - top + memory;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(invalid(
                "the Wolynes product is defined only above the crossover, where every factor is positive",
            ));
        }
        Ok(ln1p_certified((well + top) / factor))
    })?;
    Ok((reactive, logarithm))
}

/// Wolynes factor `Xi` above the crossover. It tends to 1 at high temperature.
///
/// `Xi` overflows for a friction far above both frequencies, where
/// [`log_escape_rate`] still holds its logarithm. That is an error here.
pub fn wolynes_factor(
    memory: MemoryFriction,
    barrier: ParabolicBarrier,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError> {
    memory.check()?;
    let (_, logarithm) =
        reactive_and_log_factor(&memory_of(memory), barrier, temperature, hbar, boltzmann)?;
    let factor = rgsafemath_core::exp_certified(logarithm);
    if factor.is_finite() {
        Ok(factor)
    } else {
        Err(SaddleError::NonFinite("Wolynes product"))
    }
}

/// `ln k` for the parabolic barrier with the bath integrated out.
pub fn log_escape_rate(
    memory: MemoryFriction,
    barrier: ParabolicBarrier,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError> {
    memory.check()?;
    log_escape_rate_with_kernel(memory_of(memory), barrier, temperature, hbar, boltzmann)
}

/// The same rate when `kernel(nu)` supplies `Gamma(nu)` itself.
///
/// The reactive frequency solves `mu^2 - omega_b^2 + Gamma(mu) = 0`, so a
/// discretized bath and the closed kernel share one definition of the rate.
/// `kernel` is called at every positive `nu`, not at the Matsubara frequencies
/// alone, and must be smooth there.
pub fn log_escape_rate_with_kernel<F>(
    kernel: F,
    barrier: ParabolicBarrier,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    let (reactive, logarithm) =
        reactive_and_log_factor(&kernel, barrier, temperature, hbar, boltzmann)?;
    let beta = 1.0 / (boltzmann * temperature);
    let rate = rgsafemath_core::ln_certified(barrier.well_frequency / (2.0 * std::f64::consts::PI))
        + rgsafemath_core::ln_certified(reactive / barrier.barrier_frequency)
        + logarithm
        - beta * barrier.barrier_height;
    if rate.is_finite() {
        Ok(rate)
    } else {
        Err(SaddleError::NonFinite("escape rate"))
    }
}

/// Ratio of the harmonic-well partition with friction to the one without it.
///
/// The centroid factor cancels. The result is the product over `n >= 1` of
/// `(nu_n^2 + omega^2) / (nu_n^2 + omega^2 + Gamma(nu_n))`.
pub fn harmonic_well_ratio(
    memory: MemoryFriction,
    frequency: f64,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError> {
    memory.check()?;
    thermal_ok(temperature, hbar, boltzmann)?;
    if !frequency.is_finite() || frequency <= 0.0 {
        return Err(invalid("a well frequency must be finite and positive"));
    }
    if matches!(memory, MemoryFriction::Ohmic { .. }) {
        return Err(invalid(
            "an ohmic bath is not normalizable: the reorganization integral diverges",
        ));
    }
    let stiffness = frequency * frequency;
    let logarithm = matsubara_sum(fundamental_frequency(temperature, hbar, boltzmann), |nu| {
        Ok(-ln1p_certified(memory.kernel(nu)? / (nu * nu + stiffness)))
    })?;
    Ok(rgsafemath_core::exp_certified(logarithm))
}

/// Gauss-Legendre discretization of a Drude bath on the half line.
///
/// The map is `omega = omega_c (1 + x) / (1 - x)` for `x` in `(-1, 1)`.
/// Each weight is `(2/pi) (J(omega)/omega) (d omega / d x) w(x)`, which is
/// `(2/pi) eta omega_c w(x) / (1 + x^2)`, and
/// `coupling_squared = weight * omega^2`, so the oscillator sum equals the
/// quadrature of the kernel.
pub fn discretize_drude(
    friction: f64,
    cutoff: f64,
    modes: usize,
) -> Result<DiscreteOscillators, SaddleError> {
    let memory = MemoryFriction::Drude { friction, cutoff };
    memory.check()?;
    if modes == 0 {
        return Err(invalid("at least one bath mode is required"));
    }
    let rule = gauss_legendre(modes)
        .map_err(|error| SaddleError::Solver(format!("Gauss-Legendre rule failed: {error}")))?;
    let mass = 2.0 * friction * cutoff / std::f64::consts::PI;
    let mut frequencies = Vec::with_capacity(modes);
    let mut coupling_squared = Vec::with_capacity(modes);
    for index in 0..modes {
        let node = rule.nodes[index];
        let frequency = cutoff * rule.one_plus_x[index] / rule.one_minus_x[index];
        let weight = mass * rule.weights[index] / (1.0 + node * node);
        frequencies.push(frequency);
        coupling_squared.push(weight * frequency * frequency);
    }
    DiscreteOscillators::new(frequencies, coupling_squared)
}

/// Relaxed kernel of discrete oscillators. A nonpositive frequency is refused.
pub fn oscillator_kernel(bath: &DiscreteOscillators, shift: f64) -> Result<f64, SaddleError> {
    if bath.frequencies.len() != bath.coupling_squared.len() || bath.frequencies.is_empty() {
        return Err(invalid(
            "oscillator frequencies and couplings must have one common length",
        ));
    }
    if !shift.is_finite() {
        return Err(SaddleError::NonFinite("oscillator kernel shift"));
    }
    let mut terms = Vec::with_capacity(bath.frequencies.len());
    for (&frequency, &coupling) in bath.frequencies.iter().zip(bath.coupling_squared.iter()) {
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(invalid("a bath frequency of zero is refused"));
        }
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(invalid("a negative spectral density is refused"));
        }
        let omega2 = frequency * frequency;
        terms.push(coupling * shift * shift / (omega2 * (omega2 + shift * shift)));
    }
    let total = sum2(&terms);
    if total.is_finite() {
        Ok(total)
    } else {
        Err(SaddleError::NonFinite("oscillator kernel"))
    }
}

/// Schur complement of an explicit diagonal bath, per Matsubara shift.
///
/// `stiffness` is `diag(omega_j^2)` and `coupling` is the column `C_j`.
/// The relaxed complement is `shift_squared * C^T A^{-1} (A + shift_squared I)^{-1} C`,
/// with `shift_squared = nu^2`.
pub fn explicit_relaxed_kernel(
    frequencies: &[f64],
    coupling: &[f64],
    shift_squared: f64,
) -> Result<f64, SaddleError> {
    if frequencies.len() != coupling.len() || frequencies.is_empty() {
        return Err(invalid("an explicit bath needs one coupling per frequency"));
    }
    if !shift_squared.is_finite() || shift_squared < 0.0 {
        return Err(invalid("a Matsubara shift must be finite and nonnegative"));
    }
    let n = frequencies.len();
    let mut stiffness = Array2::zeros((n, n));
    let mut column = Array2::zeros((n, 1));
    for (index, frequency) in frequencies.iter().enumerate() {
        if !frequency.is_finite() || *frequency <= 0.0 || !coupling[index].is_finite() {
            return Err(invalid("a bath frequency of zero is refused"));
        }
        stiffness[(index, index)] = frequency * frequency;
        column[(index, 0)] = coupling[index];
    }
    let value = BathModel::new(stiffness, column)?.relaxed_response(shift_squared)?[(0, 0)];
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SaddleError::NonFinite("explicit bath kernel"))
    }
}
