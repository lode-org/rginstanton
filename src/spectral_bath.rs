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
//! The product is summed directly and the tail `sum_{n>N} c / n^2` is the
//! integral from `N + 1/2`. No logarithm of the gamma function is used: the
//! safe-math crate does not export one.

use ndarray::Array2;

use crate::bath_linalg::{checked_gemm, eye, invalid, spd_solve};
use crate::error::SaddleError;
use crate::goswami::gauss_legendre_nodes_weights;
use rgsafemath_core::sum2;

const PRODUCT_TERMS: usize = 20_000;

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
    if !temperature.is_finite() || !hbar.is_finite() || !boltzmann.is_finite() {
        return Err(SaddleError::NonFinite("thermal scale"));
    }
    Ok(())
}

fn gap(memory: MemoryFriction, frequency: f64, barrier_frequency: f64) -> Result<f64, SaddleError> {
    let friction = memory.laplace(frequency)?;
    Ok(frequency * frequency + frequency * friction - barrier_frequency * barrier_frequency)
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
    let root = rgmin::root::bisect(
        |frequency| gap(memory, frequency, barrier_frequency),
        f64::MIN_POSITIVE,
        barrier_frequency,
    )
    .map_err(|error| SaddleError::Solver(format!("crossover root failed: {error}")))?;
    Ok(hbar * root / (2.0 * std::f64::consts::PI * boltzmann))
}

fn reactive_from_kernel<F>(kernel: &F, barrier_frequency: f64) -> Result<f64, SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    rgmin::root::bisect(
        |frequency| -> Result<f64, SaddleError> {
            let memory = kernel(frequency)?;
            Ok(frequency * frequency + memory - barrier_frequency * barrier_frequency)
        },
        f64::MIN_POSITIVE,
        barrier_frequency,
    )
    .map_err(|error| SaddleError::Solver(format!("reactive frequency failed: {error}")))
}

struct ModeKernel<F> {
    well: f64,
    barrier: f64,
    kernel: F,
}

fn log_product<F>(
    modes: ModeKernel<F>,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError>
where
    F: Fn(f64) -> Result<f64, SaddleError>,
{
    let fundamental = 2.0 * std::f64::consts::PI * boltzmann * temperature / hbar;
    let mut terms = Vec::with_capacity(PRODUCT_TERMS);
    for index in 1..=PRODUCT_TERMS {
        let frequency = index as f64 * fundamental;
        let memory = (modes.kernel)(frequency)?;
        if !memory.is_finite() || memory < 0.0 {
            return Err(invalid("a memory kernel must be finite and nonnegative"));
        }
        let well = frequency * frequency + modes.well * modes.well + memory;
        let barrier = frequency * frequency - modes.barrier * modes.barrier + memory;
        if !well.is_finite() || well <= 0.0 || !barrier.is_finite() || barrier <= 0.0 {
            return Err(invalid(
                "the Wolynes product is defined only above the crossover, where every factor is positive",
            ));
        }
        terms.push((well / barrier).ln());
    }
    let summed = sum2(&terms);
    let last = PRODUCT_TERMS as f64 * fundamental;
    let memory_last = (modes.kernel)(last)?;
    let scaled =
        (modes.well * modes.well + modes.barrier * modes.barrier) / (fundamental * fundamental);
    // `a` is gamma(nu_N) / nu_1. The second term is the 1/n^3 piece of the expansion.
    let a = (memory_last / last) / fundamental;
    let denominator = PRODUCT_TERMS as f64 + 0.5;
    let tail = scaled / denominator - scaled * a / (2.0 * denominator * denominator);
    let total = summed + tail;
    if total.is_finite() {
        Ok(total)
    } else {
        Err(SaddleError::NonFinite("Wolynes product"))
    }
}

fn memory_of(memory: MemoryFriction) -> impl Fn(f64) -> Result<f64, SaddleError> {
    move |frequency| Ok(frequency * memory.laplace(frequency)?)
}

/// Wolynes factor `Xi` above the crossover. It tends to 1 at high temperature.
pub fn wolynes_factor(
    memory: MemoryFriction,
    barrier: ParabolicBarrier,
    temperature: f64,
    hbar: f64,
    boltzmann: f64,
) -> Result<f64, SaddleError> {
    memory.check()?;
    barrier_ok(barrier)?;
    thermal_ok(temperature, hbar, boltzmann)?;
    let crossover = crossover_temperature(memory, barrier.barrier_frequency, hbar, boltzmann)?;
    if !temperature.is_finite() || temperature <= crossover {
        return Err(invalid(
            "the Wolynes product is defined only above the crossover temperature",
        ));
    }
    let logarithm = log_product(
        ModeKernel {
            well: barrier.well_frequency,
            barrier: barrier.barrier_frequency,
            kernel: memory_of(memory),
        },
        temperature,
        hbar,
        boltzmann,
    )?;
    Ok(logarithm.exp())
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
    barrier_ok(barrier)?;
    thermal_ok(temperature, hbar, boltzmann)?;
    let reactive = reactive_from_kernel(&kernel, barrier.barrier_frequency)?;
    let crossover = hbar * reactive / (2.0 * std::f64::consts::PI * boltzmann);
    if !temperature.is_finite() || temperature <= crossover {
        return Err(invalid(
            "the rate formula is defined only above the crossover temperature",
        ));
    }
    let logarithm = log_product(
        ModeKernel {
            well: barrier.well_frequency,
            barrier: barrier.barrier_frequency,
            kernel,
        },
        temperature,
        hbar,
        boltzmann,
    )?;
    let beta = 1.0 / (boltzmann * temperature);
    let rate = (barrier.well_frequency / (2.0 * std::f64::consts::PI)).ln()
        + (reactive / barrier.barrier_frequency).ln()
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
    let fundamental = 2.0 * std::f64::consts::PI * boltzmann * temperature / hbar;
    let mut terms = Vec::with_capacity(PRODUCT_TERMS);
    for index in 1..=PRODUCT_TERMS {
        let nu = index as f64 * fundamental;
        let added = memory.kernel(nu)?;
        let bare = nu * nu + frequency * frequency;
        terms.push((bare / (bare + added)).ln());
    }
    let summed = sum2(&terms);
    // At large n the Drude kernel tends to eta * omega_c, and the logarithm is -that / nu^2.
    let scale = match memory {
        MemoryFriction::Drude { friction, cutoff } => friction * cutoff,
        MemoryFriction::Ohmic { .. } => 0.0,
    };
    let tail = -scale / (fundamental * fundamental * (PRODUCT_TERMS as f64 + 0.5));
    let total = summed + tail;
    if total.is_finite() {
        Ok(total.exp())
    } else {
        Err(SaddleError::NonFinite("harmonic well ratio"))
    }
}

/// Gauss-Legendre discretization of a Drude bath on the half line.
///
/// The map is `omega = omega_c (1 + x) / (1 - x)` for `x` in `(-1, 1)`.
/// Each weight is `(2/pi) (J(omega)/omega) (d omega / d x) w(x)`, and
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
    let (nodes, weights) = gauss_legendre_nodes_weights(modes)?;
    let mut frequencies = Vec::with_capacity(modes);
    let mut coupling_squared = Vec::with_capacity(modes);
    for (node, weight) in nodes.iter().zip(weights.iter()) {
        let denominator = 1.0 - node;
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(SaddleError::Solver(
                "a Gauss-Legendre node reached the Drude pole".into(),
            ));
        }
        let frequency = cutoff * (1.0 + node) / denominator;
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(invalid("a bath frequency must be finite and positive"));
        }
        let jacobian = 2.0 * cutoff / (denominator * denominator);
        let spectral = friction * cutoff * cutoff / (frequency * frequency + cutoff * cutoff);
        let alpha = (2.0 / std::f64::consts::PI) * spectral * jacobian * weight;
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(invalid("a negative spectral density is refused"));
        }
        frequencies.push(frequency);
        coupling_squared.push(alpha * frequency * frequency);
    }
    Ok(DiscreteOscillators {
        frequencies,
        coupling_squared,
    })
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
/// The relaxed complement is `C^T (A^{-1} - (A + shift^2 I)^{-1}) C` when
/// `shift` is the frequency, here passed as `shift_squared = nu^2`.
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
    let static_solve = spd_solve(&stiffness, &column)?;
    let dynamic = &stiffness + shift_squared * eye(n);
    let dynamic_solve = spd_solve(&dynamic, &column)?;
    let difference = &static_solve - &dynamic_solve;
    let value = checked_gemm(column.t(), difference.view())?[(0, 0)];
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SaddleError::NonFinite("explicit bath kernel"))
    }
}
