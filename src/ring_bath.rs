//! Harmonic bath removed from a ring of beads.
//!
//! With the environment `x` coupled to one bead `q` by blocks `[[H, C^T], [C, A]]`,
//! the Gaussian integral over each ring mode leaves
//!
//! ```text
//! U_env = (1/2) sum_k qhat_k^T Gamma_k qhat_k,
//! nu_k^2 = (2 / (beta_N hbar))^2 sin^2(pi k / N).
//! ```
//!
//! `Gamma_k = -C^T (A + nu_k^2)^{-1} C` when the potential holds the
//! environment frozen, and `Gamma_k = C^T [A^{-1} - (A + nu_k^2)^{-1}] C`
//! when the potential is the relaxed one. The relaxed kernel is zero on the
//! centroid. Both are exact at every bead count. Their bounds are the
//! Loewner bounds of [`bound_response`](crate::bound_response).
//!
//! The eigenvalues of a constant barrier, `n^2 v^2 - omega_b^2 + |n| v gamma(|n| v)`
//! with `v = 2 pi / (hbar beta)`, and the crossover `v^2 - omega_b^2 + v gamma(v) = 0`,
//! are (5.1)-(5.3) of Hänggi, Z. Phys. B 68, 181 (1987),
//! doi:10.1007/BF01304224. That paper cites Grabert, Weiss and Hänggi,
//! Phys. Rev. Lett. 52, 2193 (1984), doi:10.1103/PhysRevLett.52.2193.
//! The header calls the infinite-bead kernel the Caldeira-Leggett friction
//! at the Matsubara frequencies. Caldeira and Leggett, Ann. Phys. 149, 374
//! (1983), doi:10.1016/0003-4916(83)90202-6, introduce the influence
//! functional of the bath; the Matsubara eigenvalues are the later formulas.
//!
//! `log_rate_sensitivity` consumes the posterior channels and the
//! pseudoinverse of a ring that was already converged. It does not build
//! those weights again.

use ndarray::{Array1, Array2};

use crate::bath_linalg::{
    checked_dot, checked_gemm, checked_gemv, eigh, eye, finite_matrix, finite_vector, invalid,
    outer, shape, spd_solve, symmetrize,
};
use crate::bath_response::bound_response;
use crate::error::SaddleError;
use rgsafemath_core::{cospi_certified, sinpi_certified, sum2};

/// Which potential the eliminated bath corrects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BathPotential {
    /// The environment coordinates stay at the reference.
    Frozen,
    /// The environment has been minimized at each system coordinate.
    Relaxed,
}

/// One kernel block per distinct Matsubara frequency `k = 0..=N/2`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BathKernel {
    /// Frozen or relaxed elimination.
    pub potential: BathPotential,
    /// Lower bounds of `Gamma_k`.
    pub lower: Vec<Array2<f64>>,
    /// Upper bounds of `Gamma_k`.
    pub upper: Vec<Array2<f64>>,
}

impl BathKernel {
    /// Kernel bounds with one block per frequency `k = 0..=N/2`.
    pub fn new(
        potential: BathPotential,
        lower: Vec<Array2<f64>>,
        upper: Vec<Array2<f64>>,
    ) -> Result<Self, SaddleError> {
        if lower.len() != upper.len() || lower.len() < 2 {
            return Err(invalid(
                "one kernel block per Matsubara frequency k = 0..=N/2 is required",
            ));
        }
        let dimension = lower[0].nrows();
        for (lower_block, upper_block) in lower.iter().zip(upper.iter()) {
            if lower_block.dim() != (dimension, dimension)
                || upper_block.dim() != (dimension, dimension)
            {
                return Err(invalid(
                    "finite square kernel blocks of one size are required",
                ));
            }
            finite_matrix("kernel lower bound", lower_block)?;
            finite_matrix("kernel upper bound", upper_block)?;
        }
        Ok(Self {
            potential,
            lower,
            upper,
        })
    }

    /// The midpoint of the two bounds, the kernel a search can use.
    pub fn midpoint(&self) -> Vec<Array2<f64>> {
        self.lower
            .iter()
            .zip(self.upper.iter())
            .map(|(lower, upper)| (lower + upper) * 0.5)
            .collect()
    }
}

/// Bead positions of one ring, and the reactant when the kernel needs it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RingSample {
    /// Bead coordinates, one vector per bead.
    pub beads: Vec<Array1<f64>>,
    /// `beta_N = beta hbar / N`.
    pub beta_n: f64,
    /// Reactant coordinate. Required for a frozen kernel.
    pub reactant: Option<Array1<f64>>,
    /// Positive Hessian of the reactant ring, bead-major.
    pub reactant_hessian: Option<Array2<f64>>,
}

impl RingSample {
    /// A ring with no reactant reference.
    pub fn new(beads: Vec<Array1<f64>>, beta_n: f64) -> Result<Self, SaddleError> {
        if beads.len() < 4 || !beta_n.is_finite() || beta_n <= 0.0 {
            return Err(invalid(
                "at least four beads and a positive beta_N are required",
            ));
        }
        let dimension = beads[0].len();
        if dimension == 0 {
            return Err(shape("a bead must have a dimension"));
        }
        for bead in &beads {
            if bead.len() != dimension {
                return Err(shape("every bead must have one dimension"));
            }
            finite_vector("bead", bead)?;
        }
        Ok(Self {
            beads,
            beta_n,
            reactant: None,
            reactant_hessian: None,
        })
    }
}

/// Channels and pseudoinverse already computed for the converged ring.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RateWeights {
    /// Energy channel, then one block of bead gradients per coordinate.
    pub channels: Array1<f64>,
    /// Pseudoinverse of the ring Hessian with the phase mode removed.
    pub pseudoinverse: Array2<f64>,
}

impl RateWeights {
    /// Channels and pseudoinverse already computed for a converged ring.
    pub fn new(channels: Array1<f64>, pseudoinverse: Array2<f64>) -> Result<Self, SaddleError> {
        finite_vector("rate channels", &channels)?;
        finite_matrix("pseudoinverse", &pseudoinverse)?;
        if pseudoinverse.nrows() != pseudoinverse.ncols() || pseudoinverse.nrows() == 0 {
            return Err(shape("the pseudoinverse must be a nonempty square matrix"));
        }
        Ok(Self {
            channels,
            pseudoinverse,
        })
    }
}

/// First-order change of `ln k` when the kernel moves inside its bounds.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct KernelSensitivity {
    /// `d ln k = tr(W dK)` for a change of the real-space kernel.
    pub ring_weight: Array2<f64>,
    /// The same weight in the Matsubara blocks.
    pub mode_weights: Vec<Array2<f64>>,
    /// Largest `|d ln k|` inside the Loewner box of the kernel.
    pub half_width: f64,
    /// Environment action on the lower kernel.
    pub action_lower: f64,
    /// Environment action on the upper kernel.
    pub action_upper: f64,
}

/// `nu_k^2` for `k = 0..=beads/2`. Modes `k` and `beads - k` share one entry.
pub fn matsubara_shifts(beads: usize, beta_n: f64, hbar: f64) -> Result<Array1<f64>, SaddleError> {
    if beads < 2 || !beta_n.is_finite() || beta_n <= 0.0 || !hbar.is_finite() || hbar <= 0.0 {
        return Err(invalid(
            "at least two beads and positive beta_N and hbar are required",
        ));
    }
    let count = beads / 2 + 1;
    let mut shifts = Array1::zeros(count);
    let beads_f = beads as f64;
    for k in 0..count {
        let sine = sinpi_certified(k as f64 / beads_f);
        let frequency = 2.0 * sine / (beta_n * hbar);
        shifts[k] = frequency * frequency;
    }
    Ok(shifts)
}

/// Weight of block `k` in the bead pair separated by `separation` steps.
pub fn mode_weight(frequency: usize, separation: usize, beads: usize) -> Result<f64, SaddleError> {
    if beads < 2 || frequency > beads / 2 || separation >= beads {
        return Err(invalid(
            "a mode weight needs a frequency k = 0..=N/2 and a separation below N",
        ));
    }
    let cosine = cospi_certified(2.0 * frequency as f64 * separation as f64 / beads as f64);
    let copies = if frequency == 0 || 2 * frequency == beads {
        1.0
    } else {
        2.0
    };
    Ok(copies * cosine / beads as f64)
}

fn require_blocks(blocks: &[Array2<f64>], beads: usize) -> Result<usize, SaddleError> {
    if beads < 2 || blocks.len() != beads / 2 + 1 {
        return Err(invalid(
            "one kernel block per Matsubara frequency k = 0..=N/2 is required",
        ));
    }
    let dimension = blocks[0].nrows();
    if dimension == 0 {
        return Err(invalid(
            "finite square kernel blocks of one size are required",
        ));
    }
    for block in blocks {
        if block.dim() != (dimension, dimension) {
            return Err(invalid(
                "finite square kernel blocks of one size are required",
            ));
        }
        finite_matrix("kernel block", block)?;
    }
    Ok(dimension)
}

/// Block-circulant kernel matrix. The quadratic form is `x^T K x / 2`.
pub fn ring_matrix(blocks: &[Array2<f64>], beads: usize) -> Result<Array2<f64>, SaddleError> {
    let dimension = require_blocks(blocks, beads)?;
    let symmetric: Vec<Array2<f64>> = blocks.iter().map(symmetrize).collect();
    let width = beads * dimension;
    let mut kernel = Array2::zeros((width, width));
    for bead in 0..beads {
        for other in 0..beads {
            let separation = (bead + beads - other) % beads;
            for (frequency, block) in symmetric.iter().enumerate() {
                let weight = mode_weight(frequency, separation, beads)?;
                for row in 0..dimension {
                    for column in 0..dimension {
                        kernel[(bead * dimension + row, other * dimension + column)] +=
                            weight * block[(row, column)];
                    }
                }
            }
        }
    }
    Ok(kernel)
}

/// Adjoint of [`ring_matrix`]: `tr(W K(blocks)) = sum_k tr(projected_k blocks_k)`.
pub fn project_ring(
    weight: &Array2<f64>,
    beads: usize,
    dimension: usize,
) -> Result<Vec<Array2<f64>>, SaddleError> {
    if beads < 2 || dimension == 0 || weight.dim() != (beads * dimension, beads * dimension) {
        return Err(shape("a ring weight must match the stacked beads"));
    }
    finite_matrix("ring weight", weight)?;
    let mut projected = vec![Array2::zeros((dimension, dimension)); beads / 2 + 1];
    for bead in 0..beads {
        for other in 0..beads {
            let separation = (bead + beads - other) % beads;
            for (frequency, block) in projected.iter_mut().enumerate() {
                let mode = mode_weight(frequency, separation, beads)?;
                for row in 0..dimension {
                    for column in 0..dimension {
                        block[(row, column)] +=
                            mode * weight[(other * dimension + row, bead * dimension + column)];
                    }
                }
            }
        }
    }
    Ok(projected.iter().map(symmetrize).collect())
}

/// Kernel bounds from native products `A Q` on a basis that contains `C`.
pub fn bound_kernel(
    potential: BathPotential,
    coupling: Array2<f64>,
    basis: Array2<f64>,
    action: Array2<f64>,
    alpha: f64,
    shifts: &Array1<f64>,
) -> Result<BathKernel, SaddleError> {
    if shifts.len() < 2
        || shifts
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        || shifts[0] != 0.0
    {
        return Err(invalid(
            "Matsubara shifts from matsubara_shifts are required",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(invalid(
            "a positive environment spectral bound is required at the centroid shift",
        ));
    }
    let response = coupling.ncols();
    let zero = bound_response(coupling.clone(), basis.clone(), action.clone(), alpha, 0.0)?;
    let mut lower = Vec::with_capacity(shifts.len());
    let mut upper = Vec::with_capacity(shifts.len());
    for (index, shift) in shifts.iter().enumerate() {
        let shifted = if index == 0 {
            zero.clone()
        } else {
            bound_response(
                coupling.clone(),
                basis.clone(),
                action.clone(),
                alpha,
                *shift,
            )?
        };
        if potential == BathPotential::Frozen {
            lower.push(-shifted.upper);
            upper.push(-shifted.lower);
        } else if index == 0 {
            lower.push(Array2::zeros((response, response)));
            upper.push(Array2::zeros((response, response)));
        } else {
            lower.push(&zero.lower - &shifted.upper);
            upper.push(&zero.upper - &shifted.lower);
        }
    }
    Ok(BathKernel {
        potential,
        lower,
        upper,
    })
}

fn positive_root(width: &Array2<f64>) -> Result<Array2<f64>, SaddleError> {
    let (values, vectors) = eigh(width)?;
    let largest = values
        .iter()
        .fold(0.0_f64, |best, value| best.max(value.abs()));
    // The C++ unit refuses a negative eigenvalue below this rounding floor.
    let tolerance = 1e-12 * largest.max(1.0);
    if values[0] < -tolerance {
        return Err(invalid("kernel bounds are not ordered"));
    }
    let mut root = Array2::zeros(vectors.dim());
    for mode in 0..values.len() {
        let scale = values[mode].max(0.0).sqrt();
        for row in 0..values.len() {
            for column in 0..values.len() {
                root[(row, column)] += vectors[(row, mode)] * scale * vectors[(column, mode)];
            }
        }
    }
    Ok(root)
}

fn nuclear_norm(matrix: &Array2<f64>) -> Result<f64, SaddleError> {
    let (values, _) = eigh(matrix)?;
    let absolute: Vec<f64> = values.iter().map(|value| value.abs()).collect();
    Ok(sum2(&absolute))
}

fn stack_beads(
    sample: &RingSample,
    dimension: usize,
) -> Result<(Array1<f64>, Array1<f64>, bool), SaddleError> {
    let beads = sample.beads.len();
    if beads < 4 || !sample.beta_n.is_finite() || sample.beta_n <= 0.0 {
        return Err(invalid(
            "at least four beads and a positive beta_N are required",
        ));
    }
    let has_reactant = sample.reactant_hessian.is_some();
    let reference = if has_reactant {
        sample
            .reactant
            .as_ref()
            .ok_or_else(|| invalid("a reactant position is required with its ring Hessian"))?
            .clone()
    } else {
        Array1::zeros(dimension)
    };
    if reference.len() != dimension {
        return Err(shape("the reactant dimension must match the kernel"));
    }
    finite_vector("reactant", &reference)?;
    let mut displacement = Array1::zeros(beads * dimension);
    for (bead, position) in sample.beads.iter().enumerate() {
        if position.len() != dimension {
            return Err(shape("every bead must have the kernel dimension"));
        }
        finite_vector("bead", position)?;
        for coordinate in 0..dimension {
            displacement[bead * dimension + coordinate] =
                position[coordinate] - reference[coordinate];
        }
    }
    Ok((displacement, reference, has_reactant))
}

/// First-order sensitivity of `ln k` to a kernel error inside the bounds.
pub fn log_rate_sensitivity(
    sample: &RingSample,
    weights: &RateWeights,
    kernel: &BathKernel,
) -> Result<KernelSensitivity, SaddleError> {
    let beads = sample.beads.len();
    let dimension = require_blocks(&kernel.lower, beads)?;
    require_blocks(&kernel.upper, beads)?;
    let (displacement, _, has_reactant) = stack_beads(sample, dimension)?;
    if kernel.potential == BathPotential::Frozen && !has_reactant {
        return Err(invalid(
            "a frozen environment kernel needs the reactant as its reference",
        ));
    }
    let sites = if has_reactant { beads + 1 } else { beads };
    if weights.pseudoinverse.dim() != (beads * dimension, beads * dimension) {
        return Err(shape("the pseudoinverse must match the stacked beads"));
    }
    if weights.channels.len() != sites * (dimension + 1) {
        return Err(invalid("the weights do not match the ring"));
    }
    finite_matrix("pseudoinverse", &weights.pseudoinverse)?;
    finite_vector("rate channels", &weights.channels)?;
    let mut gradient = Array1::zeros(beads * dimension);
    for bead in 0..beads {
        for coordinate in 0..dimension {
            let channel = sites * (coordinate + 1) + bead;
            gradient[bead * dimension + coordinate] = weights.channels[channel];
        }
    }
    let mut weight = outer(displacement.view(), displacement.view()) * (-0.5 * sample.beta_n);
    weight += &(outer(gradient.view(), displacement.view()) * 0.5);
    weight += &(outer(displacement.view(), gradient.view()) * 0.5);
    weight -= &(0.5 * &weights.pseudoinverse);
    if has_reactant {
        let reactant = sample.reactant_hessian.as_ref().unwrap();
        if reactant.dim() != (beads * dimension, beads * dimension) {
            return Err(shape(
                "the reactant ring Hessian must match the stacked beads",
            ));
        }
        let inverse =
            spd_solve(reactant, &eye(beads * dimension)).map_err(|error| match error {
                SaddleError::Invalid(_) | SaddleError::Singular(_) => {
                    invalid("a positive reactant ring is required")
                }
                other => other,
            })?;
        weight += &(0.5 * inverse);
    }
    let ring_weight = symmetrize(&weight);
    let mode_weights = project_ring(&ring_weight, beads, dimension)?;
    let mut half_width = 0.0;
    for (lower, (upper, mode)) in kernel
        .lower
        .iter()
        .zip(kernel.upper.iter().zip(mode_weights.iter()))
    {
        let root = positive_root(&(upper - lower))?;
        let mixed = checked_gemm(root.view(), mode.view())?;
        let formed = checked_gemm(mixed.view(), root.view())?;
        half_width += 0.5 * nuclear_norm(&formed)?;
    }
    let lower_matrix = ring_matrix(&kernel.lower, beads)?;
    let upper_matrix = ring_matrix(&kernel.upper, beads)?;
    let action_lower = 0.5
        * checked_dot(
            displacement.view(),
            checked_gemv(lower_matrix.view(), displacement.view())?.view(),
        )?;
    let action_upper = 0.5
        * checked_dot(
            displacement.view(),
            checked_gemv(upper_matrix.view(), displacement.view())?.view(),
        )?;
    if !half_width.is_finite() {
        return Err(SaddleError::NonFinite("kernel half width"));
    }
    Ok(KernelSensitivity {
        ring_weight,
        mode_weights,
        half_width,
        action_lower,
        action_upper,
    })
}
