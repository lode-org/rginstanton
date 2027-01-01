//! Harmonic quantum transition-state theory on a line-integral path.
//!
//! Replicas sit at `t_j = j τ / P`. The ring-polymer Hessian in
//! mass-weighted coordinates is
//!
//! `(Hv)_i = κ (2 v_i − v_{i−1} − v_{i+1}) + ∇²V(q_i) v_i`,
//!
//! `κ = 1/(β_N² ℏ²)`, `β_N = τ / (ℏ P)`. The primed product uses the eigenvalues
//! λ_k of this Hessian after projecting out the permutation mode and,
//! for a molecule, the rigid motions.
//!
//! [`hqtst_rate`] reads the surface through Hessian-vector products at
//! the replicas: the surface's own product when it has one, otherwise a
//! central gradient difference. Replicas `j` and `P − j` sit at the same
//! point of the retraced spline, so `⌊P/2⌋ + 1` replicas are evaluated,
//! each with one gradient and `dof` products for its mass-weighted
//! Hessian block. The ring operator is applied from those blocks and its
//! spectrum on the complement of the gauge modes comes from the shared
//! full-reorthogonalization Lanczos. Surface cost is linear in `P`.
//!
//! With the `lineb-interpolated-hessian` feature, image Hessians are interpolated onto
//! the ring. A bordered block elimination computes the projected log
//! absolute determinant and negative-mode count. An ill-conditioned
//! bead pivot selects the dense orthogonal projection.
//!
//! The projected flux uses Richardson's
//! ring-polymer instanton expression (Int. Rev. Phys. Chem. 37, 171
//! (2018), doi:10.1080/0144235X.2018.1472353, eq. 52), which is the
//! harmonic quantum TST prefactor:
//!
//! `F = Λ_N^{−1} (β_N ℏ)^{−1} √B_N  Π' (β_N ℏ √|λ_k|)^{−1}  exp(−β_N U)`.
//!
//! With only the permutation mode projected out, `F = k Z_r`. For a free
//! nonlinear molecule the primed product also excludes rigid motions.
//! Recovering an absolute rate requires the rigid-body factors and the
//! reactant normalization described in the LI-NEB guide.

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayBase, ArrayView1, ArrayView2, Axis, Data, Ix1, s};

use super::action::l2;
use super::free::{FreeMotions, Replicas, free_motions};
use super::mass::Masses;
use super::optimize::LinebPath;
use super::path;
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
use super::path::Curve;
use super::prefactor::{Ring, Way, columns, links};
use super::relax::{HalfRing, Relaxing, whole};
use crate::checked;
use crate::cyclic_chain::CyclicChain;
#[cfg(all(
    any(test, feature = "lineb-interpolated-hessian"),
    not(feature = "faer")
))]
use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::gaussian_segment::GaussianSegment;
use crate::linalg::numerical_hvp;
use crate::minmode::PointSurface;
use crate::path_search::check_difference;
use crate::rigid_motion::{Holder, RigidMotion, Shape};
use crate::sparse_hessian::lanczos_spectrum;
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
use crate::spline::Spline;

/// Largest number of replicas in a rate. The error of `ln k` goes as `1/P²`, so
/// a larger ring gains nothing.
pub const MAX_BEADS: usize = 1 << 16;

/// Refuse a ring that has no replicas to tell apart, or too many.
pub(crate) fn check_beads(beads: usize) -> Result<(), SaddleError> {
    if (2..=MAX_BEADS).contains(&beads) {
        return Ok(());
    }
    Err(SaddleError::Invalid(format!(
        "a rate needs from 2 to {MAX_BEADS} beads, received {beads}"
    )))
}

/// Refuse a ring of `dof` coordinates per bead whose Lanczos basis, `(P dof)²`
/// numbers, cannot be held.
pub(crate) fn check_ring(beads: usize, dof: usize) -> Result<(), SaddleError> {
    check_beads(beads)?;
    let order = beads.saturating_mul(dof);
    check_memory(beads, order, order)
}

/// Refuse a ring of `dof` coordinates per bead whose interpolated blocks and
/// their copy in units of the spring, `2 P dof²` numbers, cannot be held.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub(crate) fn check_interpolated_ring(beads: usize, dof: usize) -> Result<(), SaddleError> {
    check_beads(beads)?;
    check_memory(beads, beads.saturating_mul(dof).saturating_mul(2), dof)
}

/// Ask the allocator for `rows * columns` numbers and give them back. A failed
/// allocation inside a solver ends the process.
pub(super) fn check_memory(beads: usize, rows: usize, columns: usize) -> Result<(), SaddleError> {
    let fits = rows.checked_mul(columns).is_some_and(|count| {
        let mut room = Vec::<f64>::new();
        let reserved = room.try_reserve_exact(count).is_ok();
        // Without a use of it the compiler may leave the allocation out.
        std::hint::black_box(&room);
        reserved
    });
    if fits {
        return Ok(());
    }
    Err(SaddleError::Invalid(format!(
        "the fluctuations of {beads} beads need {:.0} GB of memory, more than there is. Use fewer beads",
        rows as f64 * columns as f64 * 8e-9
    )))
}

/// Ring-polymer instanton rate at the temperature of a tunneling path.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct HqtstRate {
    /// `ℏ / (k_B τ)` of the replica period.
    pub temperature: f64,
    /// Full imaginary-time period `τ`.
    pub period: f64,
    /// Euclidean action over `ℏ` from the line integral, `(2W + E τ) / ℏ`.
    pub line_action: f64,
    /// `β_N U_N` of the replicas.
    pub bead_action: f64,
    /// `Σ ln|λ|` over the kept eigenvalues of the ring-polymer Hessian.
    pub log_abs_det: f64,
    /// Number of strictly negative eigenvalues on the gauge-deflated space. It is
    /// one, because a rate with another number is an error.
    pub negative_modes: usize,
    /// Cartesian displacement of the image-Hessian central difference, in the input length units.
    /// `None` for Hessians at the replicas and for those that the caller gives.
    pub image_hessian_displacement: Option<f64>,
    /// How many eigenvalues that sum keeps.
    pub modes: usize,
    /// True when the energy does not change as the molecule moves or turns, and
    /// the masses are those of [`Masses::coordinates`]. The rigid motions are
    /// then counted as vibrations without a frequency, and the rate is wrong.
    /// Use [`Masses::molecule`].
    pub free_molecule: bool,
    /// The motions of the whole molecule that do not change the energy, with
    /// the masses of [`Masses::coordinates`]. The rate counts each of them as a
    /// vibration without a frequency. Some are free on a smooth wall or in a
    /// uniform field, and [`Masses::molecule`] is not for these surfaces.
    pub free_motions: FreeMotions,
    /// Estimate of how far [`Self::log_rate_over_reactant`] is off because the
    /// path is not the orbit of its temperature, as a band that has not
    /// converged. It is the change of the action, over `ℏ`, and that of the
    /// prefactor when the ring takes two Newton steps to the orbit, and more where
    /// the second changes more than half of what the first does, with
    /// [`Self::log_rate_replica_error`]. Above about 0.5 the band needs more steps,
    /// or more replicas if it has converged. `None` where the fluctuations do not
    /// resolve it.
    ///
    /// Infinite where the steps are too long to tell where the orbit is, or the
    /// second changes as much as the first. The rates that relax the ring, as
    /// [`hqtst_rate_relaxed`], take it from the orbit itself.
    ///
    /// The change of the prefactor needs the curvature beside the path, which
    /// takes [`Self::path_error_evaluations`] geometries. Where soft vibrations
    /// are far from their place it is by far the larger part. Where the surface
    /// has no forces there, or the molecule has [`Self::free_motions`], only the
    /// action counts, and [`Self::path_error_is_lower_limit`] says so.
    ///
    /// It holds [`Self::log_rate_hessian_error`] as well.
    ///
    /// A small value does not prove the rate right: two steps may not reach the
    /// orbit.
    pub log_rate_path_error: Option<f64>,
    /// Whether [`Self::log_rate_path_error`] is there but leaves something out,
    /// because the change of the prefactor, the error of an odd number of replicas
    /// or that of a long step of the Hessians could not be told, or noise hides how
    /// stiff a direction of the ring is.
    pub path_error_is_lower_limit: bool,
    /// The part of [`Self::log_rate_path_error`] that comes from the Hessians, by
    /// noise in the forces and by a step that is too long. More steps of the band
    /// don't help against it.
    ///
    /// The noise is twice its standard deviation. A Hessian is symmetric, so what
    /// is not in the measured one tells it. Each of the softest directions of the ring
    /// counts with the logarithm of its stiffness at two standard deviations. Where
    /// three could turn it down it counts at least 1.3, and
    /// [`Self::path_error_is_lower_limit`] is true.
    ///
    /// The default step is 3e-3 of the length of the path. The Hessian of the
    /// middle image or replica is measured once more over twice the step, and the
    /// error that this shows is taken out of every Hessian. The size of this change
    /// of `ln k` still counts here where it is above the noise, because the error
    /// differs from place to place. A step that the caller gives stays as it is.
    /// Above 1e-4 of the path its whole error counts here, from the same second
    /// Hessian.
    ///
    /// Noise also raises `ln k` on average, and the size of this counts here too. See
    /// [`Self::log_rate_noise_shift`].
    ///
    /// Of Hessians that the caller gives, only the noise can be told, and from
    /// symmetric ones only for a molecule that moves and turns freely. `None` where
    /// the fluctuations do not resolve it or the molecule has [`Self::free_motions`].
    pub log_rate_hessian_error: Option<f64>,
    /// The part of [`Self::log_rate_path_error`] that comes from the number of
    /// replicas. It is what this number changes for the vibrations at each replica,
    /// and a third of what half of the replicas change beyond that. For an odd number
    /// it is the first alone, and [`Self::path_error_is_lower_limit`] is true. `None`
    /// where the fluctuations do not resolve it or the molecule has
    /// [`Self::free_motions`].
    ///
    /// A partition function of the reactant with the same number of replicas has
    /// nearly the same error from the stiff vibrations that both share, so this part
    /// leaves `ln k` with it.
    pub log_rate_replica_error: Option<f64>,
    /// What [`Self::log_rate_over_reactant`] lost because noise in the Hessians
    /// raises it on average. A soft vibration that the noise makes softer raises
    /// `ln k` by more than one that it makes stiffer lowers it. This is of the second
    /// order in the noise, which the Hessians show by what is not symmetric in them.
    ///
    /// Its size also counts in [`Self::log_rate_hessian_error`]. It is zero below
    /// 1e-4, and where it is above 0.25 and above twice the standard deviation of
    /// `ln k` by the noise. The noise is then too large to tell it, and only the
    /// error holds it.
    pub log_rate_noise_shift: f64,
    /// Log flux with the chosen gauge directions projected out. Free molecules
    /// require rigid-body factors and reactant normalization for an absolute rate.
    pub log_rate_over_reactant: f64,
    /// The exponential of the log flux. It carries `exp(−β_N U)` on
    /// the surface's own energy zero, so on a total energy far from zero
    /// it overflows to infinity or underflows to zero; the log is finite
    /// whenever this is returned.
    pub rate_over_reactant: f64,
    /// Surface geometries evaluated to form curvature blocks, with those of the
    /// second Hessian that corrects the default step.
    pub curvature_evaluations: usize,
    /// Geometries evaluated for the replica energies and gradients.
    pub bead_evaluations: usize,
    /// Geometries evaluated to tell which motions of the molecule are free.
    pub motion_evaluations: usize,
    /// Geometries evaluated beside the path for [`Self::log_rate_path_error`].
    /// None where the known Hessians show that the prefactor hardly changes and
    /// their step is short.
    pub path_error_evaluations: usize,
    /// Geometries evaluated to relax the ring and for its new Hessians, zero
    /// when nothing asked for that.
    pub relaxation_evaluations: usize,
    /// What came of relaxing the ring, as in [`hqtst_rate_relaxed`]. `None` for
    /// the other rates.
    pub relaxation: Option<RingRelaxation>,
    /// Surface evaluations used to build the factor.
    pub evaluations: usize,
}

/// Whether the ring of a rate was relaxed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RingRelaxation {
    /// The rate is that of the stationary ring next to the band.
    Relaxed {
        /// [`HqtstRate::log_rate_over_reactant`] on the band.
        band_log_rate: f64,
        /// [`HqtstRate::log_rate_path_error`] on the band.
        band_path_error: Option<f64>,
    },
    /// No such ring was found for the reason given, and the rate and its error
    /// are those of the band.
    Kept(String),
}

/// The rate through the stationary ring next to the band, at the temperature
/// of the band, with Hessians at the replicas as [`hqtst_rate`].
///
/// A band that has converged to its tolerance can still leave a soft vibration
/// far from its place, and [`HqtstRate::log_rate_path_error`] is large then.
/// Here the replicas of the band move on until they are at rest, in steps of
/// one gradient for each replica of half the ring, and their Hessians are
/// measured again. The temperature and the line integrals stay those of the
/// band. All together takes two to three times the evaluations of the rate
/// alone.
///
/// A molecule that is bent on the band can come to rest on a line, and the rate
/// then has two rotations of it in place of three.
///
/// When the ring does not come to rest as a saddle with one direction down, when
/// its Hessians leave open whether the molecule is linear, or when the surface
/// fails on the way, the rate and its error are those of the band
/// and [`HqtstRate::relaxation`] tells why. The orbit is the ring that the rate
/// belongs to.
pub fn hqtst_rate_relaxed<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
) -> Result<(HqtstRate, LinebRateOrbit), SaddleError> {
    with_orbit(rate_at_replicas(surface, path, beads, None, true, true)?)
}

/// The same with Hessians at the images, as
/// [`hqtst_rate_interpolated_hessian_observed`]. The relaxed ring gets as many
/// new ones as the band has images, or one for each distinct replica when these
/// are fewer.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_relaxed_interpolated_hessian<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: Option<f64>,
) -> Result<(HqtstRate, LinebRateOrbit), SaddleError> {
    with_orbit(interpolated_from_images(
        surface, path, beads, step, true, true,
    )?)
}

/// The same with the given Hessians of the band, as
/// [`hqtst_rate_from_support_hessians`]. Those of the relaxed ring are
/// differences of gradients of `surface` over `step`, or over the default one of
/// [`hqtst_rate`]. `surface` should be the one that the given Hessians belong to.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_relaxed_from_support_hessians<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    support_indices: &[usize],
    cartesian_hessians: &[Array2<f64>],
    step: Option<f64>,
) -> Result<(HqtstRate, LinebRateOrbit), SaddleError> {
    with_orbit(interpolated_from_given(
        surface,
        path,
        beads,
        support_indices,
        cartesian_hessians,
        true,
        Some(step),
    )?)
}

fn with_orbit(
    (rate, orbit): (HqtstRate, Option<LinebRateOrbit>),
) -> Result<(HqtstRate, LinebRateOrbit), SaddleError> {
    let orbit = orbit.ok_or_else(|| SaddleError::Invalid("the rate has no ring".into()))?;
    Ok((rate, orbit))
}

/// Harmonic quantum TST rate from Hessian-vector products at the
/// replicas. `beads` is `P` in `t_j = j τ / P`.
///
/// Without products of the surface they are differences of its gradients over
/// 3e-3 of the length of the path. The Hessian of the middle replica over twice
/// this step tells the error of the step, which is taken out of all of them.
pub fn hqtst_rate<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
) -> Result<HqtstRate, SaddleError> {
    Ok(rate_at_replicas(surface, path, beads, None, false, false)?.0)
}

/// The same with differences over the Cartesian displacement `step` and nothing
/// taken out. Products of the surface itself need no step. With `return_orbit` the
/// orbit of the rate comes along.
pub fn hqtst_rate_with_step<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: f64,
    return_orbit: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    rate_at_replicas(surface, path, beads, Some(step), return_orbit, false)
}

/// [`hqtst_rate`] over the default step or a given one, with the orbit of the rate
/// or on the relaxed ring where asked.
pub(crate) fn rate_at_replicas<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: Option<f64>,
    return_orbit: bool,
    relax: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    let mut measured = Vec::new();
    let (rate, ring) = hqtst_rate_observed(surface, path, beads, step, relax, |x, g| {
        if return_orbit {
            measured.push((x.to_owned(), g.to_owned()));
        }
    })?;
    if ring.is_some() || !return_orbit {
        return Ok((rate, ring));
    }
    let orbit = distinct_orbit(path, rate.period, beads, path.masses.dof(), &measured)?;
    Ok((rate, Some(orbit)))
}

/// Equal-time Cartesian configurations and energy gradients sampled for the rate.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LinebRateOrbit {
    /// Rows cover one full period at the coordinates used by the rate evaluator.
    pub positions: Array2<f64>,
    /// Cartesian gradients in energy per length, in the same order as the positions.
    pub gradients: Array2<f64>,
    /// Largest absolute Cartesian component of the discrete equation of motion.
    pub max_abs_residual: f64,
    /// RMS residual over all Cartesian components of the ring.
    pub rms_residual: f64,
    /// Zero-based bead index of the maximum.
    pub max_bead: usize,
    /// Zero-based Cartesian component of the maximum.
    pub max_coordinate: usize,
}

/// Evaluate the harmonic rate and retain the bead observations used in it.
/// This performs the same surface calls as [`hqtst_rate`].
pub fn hqtst_rate_with_orbit<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
) -> Result<(HqtstRate, LinebRateOrbit), SaddleError> {
    with_orbit(rate_at_replicas(surface, path, beads, None, true, false)?)
}

/// The whole ring from position and gradient of every distinct replica.
fn distinct_orbit(
    path: &LinebPath<impl Sized>,
    period: f64,
    beads: usize,
    dof: usize,
    measured: &[(Array1<f64>, Array1<f64>)],
) -> Result<LinebRateOrbit, SaddleError> {
    let mut positions = Array2::zeros((beads, dof));
    let mut gradients = Array2::zeros((beads, dof));
    for j in 0..beads {
        let (x, g) = &measured[j.min(beads - j)];
        positions.row_mut(j).assign(x);
        gradients.row_mut(j).assign(g);
    }
    orbit_residual(path, period, positions, gradients)
}

fn orbit_residual(
    path: &LinebPath<impl Sized>,
    period: f64,
    positions: Array2<f64>,
    gradients: Array2<f64>,
) -> Result<LinebRateOrbit, SaddleError> {
    let (beads, dof) = positions.dim();
    let spring = (beads as f64 / period).powi(2);
    let mut residuals = Vec::with_capacity(positions.len());
    let mut maximum = (0.0, 0, 0);
    for j in 0..beads {
        let prev = (j + beads - 1) % beads;
        let next = (j + 1) % beads;
        for k in 0..dof {
            let x = positions[(j, k)];
            let curvature = (x - positions[(prev, k)]) + (x - positions[(next, k)]);
            let residual = gradients[(j, k)] + path.masses.sqrt_at(k).powi(2) * spring * curvature;
            if !residual.is_finite() {
                return Err(SaddleError::NonFinite("replica force residual"));
            }
            residuals.push(residual);
            if residual.abs() > maximum.0 {
                maximum = (residual.abs(), j, k);
            }
        }
    }
    let rms_norm = rgsafemath_core::blue_norm2(&residuals);
    let rms_residual = rms_norm / (positions.len() as f64).sqrt();
    Ok(LinebRateOrbit {
        positions,
        gradients,
        max_abs_residual: maximum.0,
        rms_residual,
        max_bead: maximum.1,
        max_coordinate: maximum.2,
    })
}

fn hqtst_rate_observed<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: Option<f64>,
    relax: bool,
    mut observe: impl FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>),
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    check_ring(beads, path.weighted.ncols())?;
    let calls = AtomicUsize::new(0);
    let counted = crate::lineb::Counted {
        surface,
        calls: &calls,
    };
    let replicas = path::replicas(path.weighted.view(), &path.time_table, beads)?;
    let kappa = spring_constant(replicas.period, path.hbar, beads)?;
    let step = Step::of(path, step)?;
    let dof = replicas.weighted.ncols();
    let distinct = beads / 2 + 1;
    let mut energies = vec![0.0; beads];
    let mut raw = Vec::with_capacity(distinct);
    let mut positions = Array2::zeros((distinct, dof));
    let mut gradients = Array2::zeros((distinct, dof));
    for bead in 0..distinct {
        let cartesian = path.masses.to_cartesian(replicas.weighted.row(bead))?;
        let (energy, gradient) = counted.eval(cartesian.view())?;
        if !energy.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
            return Err(SaddleError::NonFinite("ring-polymer replica"));
        }
        observe(cartesian.view(), gradient.view());
        energies[bead] = energy;
        energies[(beads - bead) % beads] = energy;
        raw.push(weighted_products(
            &counted,
            &path.masses,
            cartesian.view(),
            step.length,
        )?);
        positions.row_mut(bead).assign(&cartesian);
        gradients.row_mut(bead).assign(&gradient);
    }
    let differences = raw.iter().any(|products| products.differences);
    let middle = middle_of(replicas.weighted.slice(s![..distinct, ..]));
    let wide = |surface: &crate::lineb::Counted<'_, S>| {
        let at = positions.row(middle);
        let products = weighted_products(surface, &path.masses, at, 2.0 * step.length)?;
        Ok(halves(products.block))
    };
    let mut measured = Measured::at_each(raw.into_iter().map(|products| products.block));
    if step.ours && differences {
        measured.correct(middle, 2, wide(&counted));
    }
    measured.look_for_noise(&path.masses);
    let blocks = &measured.hessians;
    let block =
        |bead: usize, v: &ArrayView1<f64>| blocks[bead.min(beads - bead)].dot(v) + 2.0 * kappa * v;
    let noise = &measured.uneven;
    let (gauges, shape) = gauge_modes(
        &replicas.weighted,
        &path.masses,
        kappa,
        block,
        noise,
        Holder::Band,
    )?;
    let spectrum = deflated_log_abs_det(beads * dof, &gauges, kappa, |vector| {
        let mut out = Array1::zeros(vector.len());
        for bead in 0..beads {
            let previous = if bead == 0 { beads - 1 } else { bead - 1 };
            let next = if bead + 1 == beads { 0 } else { bead + 1 };
            let block = vector.slice(s![bead * dof..(bead + 1) * dof]);
            let mut row = blocks[bead.min(beads - bead)].dot(&block);
            row.scaled_add(2.0 * kappa, &block);
            row.scaled_add(
                -kappa,
                &vector.slice(s![previous * dof..(previous + 1) * dof]),
            );
            row.scaled_add(-kappa, &vector.slice(s![next * dof..(next + 1) * dof]));
            out.slice_mut(s![bead * dof..(bead + 1) * dof]).assign(&row);
        }
        out
    })?;
    let force = replica_force(path, &replicas, kappa, |bead| {
        gradients.row(bead.min(beads - bead))
    })?;
    let block = |bead: usize| {
        let mut block = &blocks[bead.min(beads - bead)] / kappa;
        block.diag_mut().mapv_inplace(|value| value + 2.0);
        block
    };
    let response = held_response(block, &gauges, &force);
    let modes = beads * dof - gauges.len();
    let curvature = calls.load(Ordering::Relaxed) - distinct;
    let free = Replicas {
        positions: positions.view(),
        gradients: gradients.view(),
        energies: &energies[..distinct],
        level: path.energy,
    };
    let free = free_motions(&counted, &path.masses, &free)?;
    let motions = calls.load(Ordering::Relaxed) - distinct - curvature;
    let ring = Ring {
        surface: &counted,
        masses: &path.masses,
        beads: &replicas.weighted,
        kappa,
        stiffness: beads as f64 / (replicas.period * path.hbar),
        hessians: (0..beads)
            .map(|bead| &blocks[bead.min(beads - bead)] / kappa)
            .collect(),
        gauges: &gauges,
        force: &force,
    };
    let own = (blocks[middle].clone(), noise.matrices[middle].clone());
    let (mut uneven, found) = (measured.uneven, measured.step);
    uneven.scale(1.0 / kappa);
    let long = !step.ours && differences && step.is_long(path);
    let check = |surface: &crate::lineb::Counted<'_, S>| match &found {
        StepCheck::NotNeeded if long => StepCheck::left_in(&own, wide(surface), 2, kappa),
        found => found.over(kappa),
    };
    let second = SecondStep::new(&check);
    let left = ring_left(
        (path, &energies, replicas.period),
        response,
        &ring,
        shape,
        &free.0,
        (&uneven, &second),
    )?;
    let wrong = no_saddle(&spectrum, left.as_ref(), &free, &path.masses);
    let rate = finish(
        path,
        &replicas,
        &energies,
        (spectrum, left, modes),
        None,
        free,
        RateWork {
            curvature,
            beads: distinct,
            motions,
            beside: calls.load(Ordering::Relaxed) - distinct - curvature - motions,
        },
    )?;
    if !relax {
        return with_one_down((rate, None), wrong);
    }
    let start = Start {
        places: &replicas.weighted,
        energies: &energies,
        gradients: gradients.view(),
        hessians: ring.hessians,
        kappa,
        shape,
    };
    let found = relax_rate(surface, path, start, (rate, &second), |surface, places| {
        let at = |bead: usize, step: f64| {
            let cartesian = path.masses.to_cartesian(places.row(bead))?;
            weighted_products(surface, &path.masses, cartesian.view(), step)
        };
        let raw = (0..places.nrows())
            .map(|bead| at(bead, step.length))
            .collect::<Result<Vec<_>, _>>()?;
        let differences = raw.iter().any(|products| products.differences);
        let mut measured = Measured::at_each(raw.into_iter().map(|products| products.block));
        if step.ours && differences {
            let middle = middle_of(places.view());
            let wide = at(middle, 2.0 * step.length).map(|products| halves(products.block));
            measured.correct(middle, 2, wide);
        }
        measured.look_for_noise(&path.masses);
        Ok(measured)
    })?;
    with_one_down(found, wrong)
}

/// The ring that [`relax_rate`] starts from.
struct Start<'a> {
    places: &'a Array2<f64>,
    energies: &'a [f64],
    /// Cartesian, for the distinct replicas at least.
    gradients: ArrayView2<'a, f64>,
    /// Mass-weighted ones of all replicas, over the spring constant.
    hessians: Vec<Array2<f64>>,
    kappa: f64,
    shape: Shape,
}

/// The rate of the stationary ring next to that of `band`, or `band` with the
/// reason why there is none. `measure` gives the mass-weighted Hessians at the
/// distinct replicas, with their noise looked for where they were measured.
fn relax_rate<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    start: Start<'_>,
    (mut band, second): (HqtstRate, &SecondStep<'_, S>),
    measure: impl Fn(&crate::lineb::Counted<'_, S>, &Array2<f64>) -> Result<Measured, SaddleError>,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    let calls = AtomicUsize::new(0);
    let counted = crate::lineb::Counted {
        surface,
        calls: &calls,
    };
    let found = if band.free_motions.count > 0 {
        Err("the molecule moves freely, and its masses don't say so".into())
    } else {
        relaxed(&counted, path, start, (&band, second), measure)
            .unwrap_or_else(|error| Err(error.to_string()))
    };
    let taken = calls.load(Ordering::Relaxed);
    let (mut rate, orbit) = match found {
        Ok((rate, orbit)) => (rate, Some(orbit)),
        Err(reason) => {
            band.relaxation = Some(RingRelaxation::Kept(reason));
            (band.clone(), None)
        }
    };
    rate.relaxation_evaluations = taken;
    rate.curvature_evaluations = band.curvature_evaluations;
    rate.bead_evaluations = band.bead_evaluations;
    rate.motion_evaluations = band.motion_evaluations;
    rate.path_error_evaluations = band.path_error_evaluations;
    rate.evaluations = band.evaluations + taken;
    Ok((rate, orbit))
}

/// The error of a relaxed rate that is accepted beside any error of the band.
const SMALL_ERROR: f64 = 0.1;

/// The step of the differences of forces that make a Hessian.
#[derive(Clone, Copy)]
struct Step {
    length: f64,
    /// Whether it is the default. Its error is taken out, and that of a given step
    /// is only told.
    ours: bool,
}

impl Step {
    fn of(path: &LinebPath<impl Sized>, given: Option<f64>) -> Result<Self, SaddleError> {
        let length = match given {
            Some(step) => step,
            None => default_step(path)?,
        };
        if !length.is_finite() || length <= 0.0 {
            return Err(SaddleError::Invalid(
                "the image Hessian displacement must be finite and positive".into(),
            ));
        }
        let ours = given.is_none();
        Ok(Self { length, ours })
    }

    fn is_long(&self, path: &LinebPath<impl Sized>) -> bool {
        self.length > LONG_STEP * cartesian_length(path)
    }
}

/// Symmetric mass-weighted Hessians from differences of forces, with their noise
/// and what is known of the error of their step.
struct Measured {
    hessians: Vec<Array2<f64>>,
    uneven: Uneven,
    step: StepCheck,
}

/// Half of what each measured Hessian differs from its transpose. A Hessian is
/// symmetric, so this is the noise that the forces left in it.
struct Uneven {
    matrices: Vec<Array2<f64>>,
    /// The matrices that make the Hessian of a replica, each with its part. One
    /// list for each replica or for each distinct one.
    parts: Vec<Vec<(usize, f64)>>,
    /// The same of the Hessian over twice the step that corrects all of them.
    wide: Option<Wide>,
    /// `matrices`, or as large ones where a Hessian was made symmetric and its
    /// noise shows in a shift of the whole molecule alone.
    seen: Vec<Array2<f64>>,
}

struct Wide {
    uneven: Array2<f64>,
    /// The one of `matrices` at the same place.
    middle: usize,
    /// The part of the difference of these two that every Hessian loses.
    part: f64,
}

/// A symmetric Hessian and what is not symmetric in the measured one.
type Halves = (Array2<f64>, Array2<f64>);

fn halves(raw: Array2<f64>) -> Halves {
    ((&raw + &raw.t()) * 0.5, (&raw - &raw.t()) * 0.5)
}

/// The part of the change by twice the step that is the error over the step
/// itself, where this error grows with the power `order` of the step.
fn part_of_the_step(order: i32) -> f64 {
    1.0 / (2.0_f64.powi(order) - 1.0)
}

/// The place nearest to half the way along `places`.
fn middle_of(places: ArrayView2<f64>) -> usize {
    let mut along = vec![0.0; places.nrows()];
    for j in 1..places.nrows() {
        let link = &places.row(j) - &places.row(j - 1);
        along[j] = along[j - 1] + l2(link.view());
    }
    let half = along.last().map_or(0.0, |whole| 0.5 * whole);
    let far = |j: &usize| (along[*j] - half).abs();
    let nearest = |a: &usize, b: &usize| far(a).total_cmp(&far(b));
    (0..along.len()).min_by(nearest).unwrap_or(0)
}

impl Measured {
    fn at_each(raw: impl IntoIterator<Item = Array2<f64>>) -> Self {
        Self::of(raw.into_iter().map(halves))
    }

    fn of(halves: impl IntoIterator<Item = Halves>) -> Self {
        let (hessians, uneven) = halves.into_iter().unzip();
        Self {
            hessians,
            uneven: Uneven::at_each(uneven),
            step: StepCheck::NotNeeded,
        }
    }

    /// Takes the error of the step out of all of them, as the Hessian at `middle`
    /// over twice the step shows it. Without that one they stay as they are, with
    /// an unknown error.
    fn correct(&mut self, middle: usize, order: i32, wide: Result<Halves, SaddleError>) {
        let Ok((wide, uneven)) = wide else {
            self.step = StepCheck::Unknown;
            return;
        };
        let part = part_of_the_step(order);
        let excess = (wide - &self.hessians[middle]) * part;
        let long = grows(&uneven, &self.uneven.matrices[middle]);
        self.hessians.iter_mut().for_each(|h| *h -= &excess);
        self.uneven.wide = Some(Wide {
            uneven,
            middle,
            part,
        });
        self.step = StepCheck::TakenOut(excess, long);
    }

    /// Finds the noise of Hessians that were made symmetric. A free molecule feels no
    /// force when all of its atoms move by one vector, so the force that a Hessian
    /// gives then is noise.
    fn look_for_noise(&mut self, masses: &Masses) {
        let Some(atoms) = masses.atoms else {
            return;
        };
        let roots = masses.metric().sqrt_vector();
        for (hessian, seen) in self.hessians.iter().zip(&mut self.uneven.seen) {
            let mut square = 0.0;
            for axis in 0..3 {
                let along = |i: usize| if i % 3 == axis { roots[i] } else { 0.0 };
                let shift = Array1::from_shape_fn(roots.len(), along);
                square += (hessian.dot(&shift) * &roots).pow2().sum();
            }
            let each = (square / (3 * atoms * roots.len()) as f64).sqrt();
            see(seen, each, &roots);
        }
    }

    /// The same with the turns of the molecule, for Hessians that the caller took the
    /// noise of a shift out of. `ends` has the images at which the gradient is known,
    /// each with its Cartesian position and gradient. When the molecule turns, its
    /// force turns with it, and what else a Hessian gives is noise.
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    fn look_for_noise_in_turns(
        &mut self,
        masses: &Masses,
        ends: &[(usize, ArrayView1<'_, f64>, ArrayView1<'_, f64>)],
    ) {
        if masses.atoms.is_none() {
            return;
        }
        let roots = masses.metric().sqrt_vector();
        let (mut square, mut count) = (0.0, 0.0);
        let (mut torques, mut full) = (0.0, 0.0);
        for &(image, position, gradient) in ends {
            let atoms = position.len() / 3;
            let middle = [0, 1, 2].map(|k| position.slice(s![k..;3]).sum() / atoms as f64);
            let arm = Array1::from_shape_fn(position.len(), |i| position[i] - middle[i % 3]);
            let turned = [0, 1, 2].map(|axis| (turned(&arm, axis), turned(&gradient, axis)));
            torques += turned
                .iter()
                .map(|(by, _)| by.dot(&gradient).powi(2))
                .sum::<f64>();
            full += arm.dot(&arm) * gradient.dot(&gradient);
            for (by, force) in &turned {
                let given = self.hessians[image].dot(&(by * &roots)) * &roots;
                square += (given - force).pow2().sum();
                count += by.dot(by) * by.len() as f64;
            }
        }
        // Something outside turns a molecule whose forces have a torque. Where the force
        // itself is small, noise has one too, so the ends count together.
        let free = torques.sqrt() <= TORQUE * full.sqrt();
        if free && count > 0.0 {
            let each = (square / count).sqrt();
            for seen in &mut self.uneven.seen {
                see(seen, each, &roots);
            }
        }
    }
}

/// The net torque of a molecule that turns freely, over the product of its size and
/// its force.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
const TORQUE: f64 = 1e-2;

/// Each atom's vector in `of` turned about `axis` by a small angle, over that angle.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn turned(of: &ArrayBase<impl Data<Elem = f64>, Ix1>, axis: usize) -> Array1<f64> {
    let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
    Array1::from_shape_fn(of.len(), |i| {
        let atom = i - i % 3;
        if i % 3 == next {
            -of[atom + last]
        } else if i % 3 == last {
            of[atom + next]
        } else {
            0.0
        }
    })
}

/// Takes noise of the size `each` in the Cartesian entries for that of a Hessian,
/// where it is clearly more than what is not symmetric in it. Noise that both show
/// has about one size in the two.
fn see(seen: &mut Array2<f64>, each: f64, roots: &Array1<f64>) {
    let shown = Array2::from_shape_fn(seen.dim(), |(i, j)| {
        let sign = f64::from(u8::from(i > j)) - f64::from(u8::from(i < j));
        sign * each / (roots[i] * roots[j])
    });
    if shown.pow2().sum() > 4.0 * seen.pow2().sum() {
        *seen = shown;
    }
}

impl Uneven {
    fn at_each(matrices: Vec<Array2<f64>>) -> Self {
        Self {
            parts: (0..matrices.len()).map(|own| vec![(own, 1.0)]).collect(),
            seen: matrices.clone(),
            matrices,
            wide: None,
        }
    }

    /// For places at `parameters`, where the Hessians are splines through those at
    /// `knots`.
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    fn along(self, knots: &[f64], parameters: &[f64]) -> Self {
        let mut parts = vec![Vec::with_capacity(knots.len()); parameters.len()];
        for own in 0..knots.len() {
            let mut values = vec![0.0; knots.len()];
            values[own] = 1.0;
            let spline = Spline::new(knots, &values);
            for (parts, at) in parts.iter_mut().zip(parameters) {
                parts.push((own, spline.value(*at)));
            }
        }
        Self { parts, ..self }
    }

    fn scale(&mut self, by: f64) {
        let wide = self.wide.iter_mut().map(|wide| &mut wide.uneven);
        let all = self.matrices.iter_mut().chain(&mut self.seen).chain(wide);
        all.for_each(|matrix| *matrix *= by);
    }

    /// The measured Hessians in that of a replica, each with its part. The one over
    /// twice the step comes after `matrices`.
    fn parts_of(&self, bead: usize, count: usize) -> impl Iterator<Item = (usize, f64)> {
        let own = if self.parts.len() == count {
            bead
        } else {
            bead.min(count - bead)
        };
        let own = self.parts.get(own).into_iter().flatten().copied();
        let wide = self.wide.as_ref();
        own.chain(wide.into_iter().flat_map(|wide| {
            let last = self.matrices.len();
            [(wide.middle, wide.part), (last, -wide.part)]
        }))
    }

    /// Half the variance of each entry of the measured Hessians.
    fn powers(&self, matrices: &[Array2<f64>]) -> Vec<Array2<f64>> {
        let wide = self.wide.iter().map(|wide| &wide.uneven);
        let power = |uneven: &Array2<f64>| {
            // The even part of the noise is as large as the uneven one, and the
            // diagonal, which has none, twice that in the square.
            let mut power = uneven * uneven;
            let others = (uneven.nrows().max(2) - 1) as f64;
            let diagonal = power.sum_axis(Axis(1)) / others;
            power.diag_mut().assign(&diagonal);
            power
        };
        matrices.iter().chain(wide).map(power).collect()
    }

    /// Standard deviation of `ln k` by the noise in the Hessians. `widths` are the
    /// diagonal blocks of the inverse operator of all replicas.
    fn noise(&self, widths: &[Array2<f64>]) -> f64 {
        self.noise_of(&self.matrices, widths)
    }

    /// The same with the noise that a shift of the whole molecule shows.
    fn noise_seen(&self, widths: &[Array2<f64>]) -> f64 {
        self.noise_of(&self.seen, widths)
    }

    /// Standard deviation of the stiffness against `v`, a direction of all replicas.
    fn noise_along(&self, v: &Array1<f64>, count: usize) -> f64 {
        let dof = v.len() / count;
        let square = |own: ArrayView1<f64>| {
            let column = own.insert_axis(Axis(1));
            column.dot(&column.t())
        };
        let own = v.exact_chunks(dof).into_iter().map(square);
        2.0 * self.noise_seen(&own.collect::<Vec<_>>())
    }

    fn noise_of(&self, matrices: &[Array2<f64>], widths: &[Array2<f64>]) -> f64 {
        let powers = self.powers(matrices);
        let mut carried: Vec<_> = powers.iter().map(|p| Array2::zeros(p.dim())).collect();
        for (bead, width) in widths.iter().enumerate() {
            for (source, part) in self.parts_of(bead, widths.len()) {
                carried[source].scaled_add(part, width);
            }
        }
        let square = |(power, width): (&Array2<f64>, &Array2<f64>)| (power * width * width).sum();
        let whole: f64 = powers.iter().zip(&carried).map(square).sum();
        (0.5 * whole).sqrt()
    }

    /// The mean of the change of `ln k` by the noise in the Hessians, to the second
    /// order.
    ///
    /// Noise `E` with the mean zero turns `−½ ln|det A|` into this plus
    /// `¼ ⟨tr(A⁻¹ E A⁻¹ E)⟩` on average. A soft vibration gains more where noise
    /// softens it than it loses where noise makes it stiffer. The independent
    /// entries of each measured Hessian leave a sum over the pairs of replicas that
    /// share it. It comes with what noise does to the softest directions, which the
    /// second order does not hold. `None` where the fluctuations are not resolved.
    fn shift(&self, chain: &CyclicChain<'_>, widths: &[Array2<f64>]) -> Option<(f64, Vec<Soft>)> {
        let (count, dof) = (widths.len(), widths.first()?.nrows());
        let powers = self.powers(&self.matrices);
        let sum = |of: &[Array2<f64>]| -> f64 {
            let each = powers.iter().zip(of).map(|(power, of)| (power * of).sum());
            each.sum()
        };
        // No block between two replicas is larger than those at the two.
        let mut most: Vec<_> = powers.iter().map(|p| Array2::zeros(p.dim())).collect();
        for (bead, width) in widths.iter().enumerate() {
            let root = width.diag().mapv(|own: f64| own.abs().sqrt());
            let own = Array2::from_shape_fn((dof, dof), |(i, j)| root[i] * root[j]);
            for (source, part) in self.parts_of(bead, count) {
                most[source].scaled_add(part.abs(), &own);
            }
        }
        most.iter_mut()
            .for_each(|most| most.mapv_inplace(|m: f64| m * m));
        if 0.5 * sum(&most) < SMALL_SHIFT {
            return Some((0.0, Vec::new()));
        }
        let (stiffnesses, directions) = softest(chain, count, dof)?;
        let mut coupled = vec![0.0; stiffnesses.len()];
        let mut pairs: Vec<_> = powers.iter().map(|p| Array2::zeros(p.dim())).collect();
        let asked = (0..count).step_by(count.div_ceil(shift_solves(dof)));
        let each = count as f64 / asked.len() as f64;
        for there in asked {
            let mut source = Array2::zeros((count * dof, dof));
            source
                .slice_mut(s![there * dof..(there + 1) * dof, ..])
                .diag_mut()
                .fill(1.0);
            let column = chain.solve(source.view()).ok()?.values;
            for (here, block) in column.axis_chunks_iter(Axis(0), dof).enumerate() {
                let mut shared = self.parts_of(here, count).flat_map(|(own, part)| {
                    let both = self
                        .parts_of(there, count)
                        .filter(move |(other, _)| *other == own);
                    both.map(move |(_, other)| (own, part * other))
                });
                let Some(first) = shared.next() else {
                    continue;
                };
                let square = Array2::from_shape_fn((dof, dof), |(i, j)| {
                    block[(i, i)] * block[(j, j)] + block[(i, j)] * block[(j, i)]
                });
                for (source, part) in std::iter::once(first).chain(shared) {
                    pairs[source].scaled_add(part * each, &square);
                    let power = &powers[source];
                    for (coupled, along) in coupled.iter_mut().zip(directions.columns()) {
                        let at = |bead: usize| along.slice(s![bead * dof..(bead + 1) * dof]);
                        let (own, other) = (at(here), at(there));
                        let alike = power.dot(&(&own * &other)).dot(&block.diag());
                        let across = (power * &block).dot(&own).dot(&other);
                        *coupled += part * each * (alike + across);
                    }
                }
            }
        }
        let between = |one: usize, other: usize| {
            let (along, across) = (directions.column(one), directions.column(other));
            let size = self.noise_between(&powers, along, across).powi(2);
            size / (stiffnesses[one] * stiffnesses[other])
        };
        let soft = (0..stiffnesses.len()).map(|own| Soft {
            noise: between(own, own).sqrt(),
            // What two soft directions share counts once, in the softer one.
            coupling: coupled[own] / stiffnesses[own]
                - (0..=own).map(|other| between(own, other)).sum::<f64>(),
        });
        let shift = 0.25 * sum(&pairs);
        shift.is_finite().then(|| (shift, soft.collect()))
    }

    /// Standard deviation of the stiffness of the ring between two unit vectors.
    fn noise_between(
        &self,
        powers: &[Array2<f64>],
        along: ArrayView1<'_, f64>,
        across: ArrayView1<'_, f64>,
    ) -> f64 {
        let dof = powers[0].nrows();
        let count = along.len() / dof;
        let mut weights: Vec<_> = powers.iter().map(|p| Array2::zeros(p.dim())).collect();
        for bead in 0..count {
            let at = |i: usize, j: usize| along[bead * dof + i] * across[bead * dof + j];
            let square = Array2::from_shape_fn((dof, dof), |(i, j)| at(i, j));
            for (source, part) in self.parts_of(bead, count) {
                weights[source].scaled_add(part, &square);
            }
        }
        let whole: f64 = powers
            .iter()
            .zip(&weights)
            .map(|(power, weight)| (power * weight * &(weight + &weight.t())).sum())
            .sum();
        whole.max(0.0).sqrt()
    }
}

/// A direction of the ring with little stiffness, and what noise in the Hessians
/// does to it.
struct Soft {
    /// Standard deviation of its stiffness over the size of it.
    noise: f64,
    /// What its coupling to all other directions takes from its stiffness on average,
    /// over its stiffness.
    coupling: f64,
}

impl Soft {
    /// The change of `ln k` by the coupling, to the second order and as it is.
    fn coupled(&self) -> (f64, f64) {
        let share = 1.0 + self.coupling;
        let whole = if share > 0.0 {
            0.5 * rgsafemath_core::ln_certified(share)
        } else {
            -SOFTEST
        };
        (0.5 * self.coupling, whole.max(-SOFTEST))
    }

    /// The noise over the stiffness without the coupling.
    fn bare_noise(&self) -> f64 {
        let (_, whole) = self.coupled();
        self.noise / rgsafemath_core::exp_certified(2.0 * whole)
    }

    /// Whether the noise can turn the direction down, at three standard deviations.
    /// The direction can then have any stiffness above zero.
    fn is_hidden(&self) -> bool {
        self.bare_noise() > TURNING_NOISE
    }

    /// What the stiffness can change `ln k` by at two standard deviations. Noise that
    /// makes a soft direction stiffer also makes it look better known, so this grows
    /// faster than the noise.
    fn error(&self) -> f64 {
        let noise = self.bare_noise();
        let change = |by: f64| 0.5 * rgsafemath_core::ln_certified(1.0 + by).abs();
        let up = if self.is_hidden() {
            SOFTEST
        } else {
            change(-2.0 * noise)
        };
        up.max(change(2.0 * noise))
    }

    /// The mean change of `ln k` by the noise along the direction alone. Where noise
    /// can turn the direction down, the rates in which it does are missing from the
    /// mean, and the rest has next to none.
    fn own(&self) -> f64 {
        if self.is_hidden() {
            0.0
        } else {
            0.25 * self.bare_noise().powi(2)
        }
    }
}

/// What noise in the Hessians does to `ln k`, from its standard deviation to the
/// first order, its shift to the second one and the softest directions: twice the
/// standard deviation, and the shift.
fn with_soft(deviation: f64, shift: f64, soft: &[Soft]) -> (f64, f64) {
    let (mut square, mut mean) = ((2.0 * deviation).powi(2), shift);
    for soft in soft {
        let (linear, whole) = soft.coupled();
        square -= soft.noise.powi(2);
        mean += whole - linear + soft.own() - 0.25 * soft.noise.powi(2);
    }
    let soft: f64 = soft.iter().map(|soft| soft.error().powi(2)).sum();
    ((square.max(0.0) + soft).sqrt(), mean)
}

/// Directions of the ring that count as [`Soft`]. Each soft vibration has one.
const SOFT_DIRECTIONS: usize = 8;

/// The stiffnesses of the softest directions of the ring, up or down, and the unit
/// vectors along them. `None` where the fluctuations are not resolved.
fn softest(chain: &CyclicChain<'_>, count: usize, dof: usize) -> Option<(Vec<f64>, Array2<f64>)> {
    // A soft vibration moves all replicas alike.
    let mut directions = Array2::zeros((count * dof, dof));
    for ((row, column), value) in directions.indexed_iter_mut() {
        if row % dof == column {
            *value = 1.0 / (count as f64).sqrt();
        }
    }
    let mut found = None;
    for _ in 0..SOFT_ROUNDS {
        let moved = chain.solve(directions.view()).ok()?.values;
        let widths = directions.t().dot(&moved);
        let (widths, mixed) = crate::exact_eigh((&(&widths + &widths.t()) / 2.0).view()).ok()?;
        let mut order: Vec<_> = (0..widths.len()).filter(|i| widths[*i] != 0.0).collect();
        order.sort_by(|a, b| widths[*b].abs().total_cmp(&widths[*a].abs()));
        order.truncate(SOFT_DIRECTIONS);
        let mixed = mixed.select(Axis(1), &order);
        found = Some((
            order.iter().map(|i| 1.0 / widths[*i]).collect(),
            directions.dot(&mixed),
        ));
        let moved = moved.dot(&mixed);
        let (squares, axes) = crate::exact_eigh(moved.t().dot(&moved).view()).ok()?;
        let most = squares.iter().copied().fold(0.0, f64::max);
        let kept: Vec<_> = (0..squares.len())
            .filter(|i| squares[*i] > 1e-20 * most)
            .collect();
        let mut axes = axes.select(Axis(1), &kept);
        for (mut axis, i) in axes.columns_mut().into_iter().zip(&kept) {
            axis /= squares[*i].sqrt();
        }
        directions = moved.dot(&axes);
    }
    found
}

/// Inverse iterations for the softest directions.
const SOFT_ROUNDS: usize = 8;

/// What a direction which noise could turn down changes `ln k` by. A rate has one
/// direction down, so this one is stiffer than nothing. Of all stiffnesses above zero
/// that noise can take to the measured one, 98 in 100 are then above `exp(-2 * 1.3)`
/// of it, whatever the noise. So this is no upper limit.
const SOFTEST: f64 = 1.3;

/// A shift of `ln k` by noise that is not worth its solutions.
const SMALL_SHIFT: f64 = 1e-4;

/// A shift of `ln k` by noise that the second order has right. It is a quarter of
/// the sum of the squares by which noise changes the stiffness of each direction,
/// so none of them changes its sign here. In a large molecule many small ones add
/// up to more than the scatter.
const SURE_SHIFT: f64 = 0.25;

/// Replicas at which the shift of `ln k` by noise takes a column of the inverse
/// operator. It changes slowly along the ring, so more would not tell more. Large
/// molecules have more entries that tell the noise, and each column costs more.
fn shift_solves(dof: usize) -> usize {
    (3072 / dof).clamp(16, 64)
}

/// The default step of the Hessians over the Cartesian length of the path. Noise
/// in the forces is divided by it, and the error that grows with its square is
/// taken out.
const OUR_STEP: f64 = 3e-3;

/// A given step above this share of the path is checked. The error of the
/// difference grows with its square and is far below any other one here.
const LONG_STEP: f64 = 1e-4;

/// Whether the step leaves a Hessian uneven and not noise in the forces, which
/// twice the step halves.
fn grows(wide: &Array2<f64>, own: &Array2<f64>) -> bool {
    wide.pow2().sum() > own.pow2().sum()
}

/// What a second Hessian says about the step of all of them, and whether it is so
/// long that they are less symmetric over twice of it.
enum StepCheck {
    /// It is short, there are no differences, or the caller gave the Hessians.
    NotNeeded,
    /// How much too large it makes a Hessian.
    Excess(Array2<f64>, bool),
    /// How much too large it made them before this was taken out.
    TakenOut(Array2<f64>, bool),
    /// The surface has no forces that far away.
    Unknown,
}

impl StepCheck {
    /// For Hessians that keep the error of their step, in units of `kappa`. The first
    /// is the one over the step at the place of `wide`.
    fn left_in(
        (own, uneven): &Halves,
        wide: Result<Halves, SaddleError>,
        order: i32,
        kappa: f64,
    ) -> Self {
        match wide {
            Ok((wide, over_twice)) => Self::Excess(
                (wide - own) * (part_of_the_step(order) / kappa),
                grows(&over_twice, uneven),
            ),
            Err(_) => Self::Unknown,
        }
    }

    fn over(&self, kappa: f64) -> Self {
        match self {
            Self::NotNeeded => Self::NotNeeded,
            Self::Excess(excess, long) => Self::Excess(excess / kappa, *long),
            Self::TakenOut(excess, long) => Self::TakenOut(excess / kappa, *long),
            Self::Unknown => Self::Unknown,
        }
    }
}

/// Measured once, when the first estimate asks for it.
struct SecondStep<'a, S> {
    measure: &'a dyn Fn(&crate::lineb::Counted<'_, S>) -> StepCheck,
    found: OnceCell<StepCheck>,
}

impl<'a, S> SecondStep<'a, S> {
    fn new(measure: &'a dyn Fn(&crate::lineb::Counted<'_, S>) -> StepCheck) -> Self {
        let found = OnceCell::new();
        Self { measure, found }
    }

    fn known(check: StepCheck) -> Self {
        Self {
            measure: &|_| StepCheck::NotNeeded,
            found: OnceCell::from(check),
        }
    }

    fn on(&self, surface: &crate::lineb::Counted<'_, S>) -> &StepCheck {
        self.found.get_or_init(|| (self.measure)(surface))
    }
}

type Relaxation = Result<(HqtstRate, LinebRateOrbit), String>;

/// Whether a relaxed ring is less certain than its band. Each has its whole error and
/// the part of it that comes from the number of replicas. Both have as many of them,
/// so a ring that is worse by this part alone is none the less the better one.
fn is_less_certain((whole, replicas): (f64, f64), band: Option<(f64, f64)>) -> bool {
    let (whole_band, replicas_band) = band.unwrap_or((f64::INFINITY, 0.0));
    whole > whole_band && whole - replicas > (whole_band - replicas_band).max(SMALL_ERROR)
}

fn relaxed<S: PointSurface>(
    counted: &crate::lineb::Counted<'_, S>,
    path: &LinebPath<impl Sized>,
    start: Start<'_>,
    (band, second): (&HqtstRate, &SecondStep<'_, S>),
    measure: impl Fn(&crate::lineb::Counted<'_, S>, &Array2<f64>) -> Result<Measured, SaddleError>,
) -> Result<Relaxation, SaddleError> {
    let (masses, kappa, shape) = (&path.masses, start.kappa, start.shape);
    let (beads, dof) = start.places.dim();
    let distinct = beads / 2 + 1;
    let mut gradients = Array2::zeros((distinct, dof));
    for (mut row, gradient) in gradients.outer_iter_mut().zip(start.gradients.outer_iter()) {
        row.assign(&(-masses.weighted_force(gradient)? / kappa));
    }
    let mut hessians = start.hessians;
    hessians.truncate(distinct);
    let half = HalfRing {
        places: start.places.slice(s![..distinct, ..]).to_owned(),
        energies: start.energies[..distinct].to_vec(),
        gradients,
        hessians,
    };
    let stiffness = beads as f64 / (band.period * path.hbar);
    let last = RefCell::new(None);
    let relaxing = Relaxing {
        surface: counted,
        masses,
        beads,
        kappa,
        stiffness,
        rigid: |ring: &Array2<f64>| rigid_directions(ring, masses, shape),
        measure: |places: &Array2<f64>| {
            let mut found = measure(counted, places)?;
            found.hessians.iter_mut().for_each(|h| *h /= kappa);
            found.uneven.scale(1.0 / kappa);
            last.replace(Some((found.uneven, found.step.over(kappa))));
            Ok(found.hessians)
        },
    };
    let half = match relaxing.run(half)? {
        Ok(half) => half,
        Err(reason) => return Ok(Err(reason)),
    };
    let own = |bead: usize| bead.min(beads - bead);
    let places = whole(&half.places, beads);
    let hessians: Vec<_> = (0..beads)
        .map(|bead| half.hessians[own(bead)].clone())
        .collect();
    let energies: Vec<_> = (0..beads).map(|bead| half.energies[own(bead)]).collect();
    let unknown = || (Uneven::at_each(Vec::new()), StepCheck::NotNeeded);
    let (uneven, check) = last.take().unwrap_or_else(unknown);
    let block = |bead: usize| {
        let mut block = hessians[bead].clone();
        block.diag_mut().mapv_inplace(|value| value + 2.0);
        block
    };
    // A bent molecule can come to rest on a line, which has one rotation less.
    let known = gauge_modes(
        &places,
        masses,
        1.0,
        |bead, v| block(bead).dot(v),
        &uneven,
        Holder::RelaxedRing,
    );
    let (gauges, shape) = match known {
        Ok(known) => known,
        Err(SaddleError::Invalid(reason)) => return Ok(Err(reason)),
        Err(error) => return Err(error),
    };
    let links = links(&hessians);
    let chain = CyclicChain::new(&links, None, columns(&gauges).as_ref().map(|g| g.view()))?;
    let determinant = chain.determinant();
    let Some(log_abs_det) = determinant.log_abs_det else {
        return Ok(Err("its fluctuations are not resolved".into()));
    };
    let negative_modes = determinant.inertia.negative;
    if negative_modes != 1 {
        return Ok(Err(format!(
            "it came to rest with {negative_modes} directions down in place of one, as a ring of \
             another kind or one with too much noise in its Hessians"
        )));
    }
    let modes = beads * dof - gauges.len();
    let spectrum = FluctuationSpectrum {
        log_abs_det: log_abs_det + modes as f64 * rgsafemath_core::ln_certified(kappa),
        negative_modes,
    };
    let mut force = whole(&half.gradients, beads);
    for (bead, mut row) in force.outer_iter_mut().enumerate() {
        for near in [(bead + beads - 1) % beads, (bead + 1) % beads] {
            row += &(&places.row(bead) - &places.row(near));
        }
    }
    let response = held_response(block, &gauges, &force);
    let ring = Ring {
        surface: counted,
        masses,
        beads: &places,
        kappa,
        stiffness,
        hessians: hessians.clone(),
        gauges: &gauges,
        force: &force,
    };
    // A given step is as wrong on the band as here.
    let known = SecondStep::known(check);
    let second = match known.on(counted) {
        StepCheck::NotNeeded => second,
        _ => &known,
    };
    let left = ring_left(
        (path, &energies, band.period),
        response,
        &ring,
        shape,
        &band.free_motions,
        (&uneven, second),
    )?;
    let Some(left) = left else {
        return Ok(Err("the error of its rate is not resolved".into()));
    };
    if left.way.is_none() {
        return Ok(Err("the surface does not tell the error of its rate".into()));
    }
    let noise = left.noise.unwrap_or(0.0) + left.shift.unwrap_or(0.0).abs();
    let replicas = path::Replicas {
        weighted: places,
        #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
        parameter: Vec::new(),
        period: band.period,
    };
    let mut rate = finish(
        path,
        &replicas,
        &energies,
        (spectrum, Some(left), modes),
        band.image_hessian_displacement,
        (band.free_motions.clone(), band.free_molecule),
        RateWork {
            curvature: 0,
            beads: 0,
            beside: 0,
            motions: 0,
        },
    )?;
    let errors = |rate: &HqtstRate| {
        let whole = rate.log_rate_path_error?;
        Some((whole, rate.log_rate_replica_error.unwrap_or(0.0)))
    };
    // With another number of rotations the rate of the band is off by far more than
    // its error.
    let before = match band.negative_modes {
        1 if shape == start.shape => errors(band),
        _ => None,
    };
    match errors(&rate) {
        None => return Ok(Err("the error of its rate is not resolved".into())),
        Some((f64::INFINITY, _)) => {
            return Ok(Err(
                "it is still too far from rest to tell the error of its rate".into(),
            ));
        }
        Some(there) if is_less_certain(there, before) => {
            return Ok(Err(format!(
                "ln k would be uncertain by {:.2} there, {noise:.2} of it from the noise in its \
                 Hessians",
                there.0
            )));
        }
        Some(_) => {}
    }
    rate.relaxation = Some(RingRelaxation::Relaxed {
        band_log_rate: band.log_rate_over_reactant,
        band_path_error: band.log_rate_path_error,
    });
    let mut positions = Array2::zeros((beads, dof));
    let mut cartesian = Array2::zeros((beads, dof));
    for bead in 0..beads {
        let place = replicas.weighted.row(bead);
        positions.row_mut(bead).assign(&masses.to_cartesian(place)?);
        for k in 0..dof {
            cartesian[(bead, k)] = half.gradients[(own(bead), k)] * kappa * masses.sqrt_at(k);
        }
    }
    let orbit = orbit_residual(path, band.period, positions, cartesian)?;
    Ok(Ok((rate, orbit)))
}

/// The mass-weighted Hessians at the distinct replicas `places` from
/// differences over `step` at no more than `most` of them.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn hessians_along<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    places: &Array2<f64>,
    step: Step,
    most: usize,
) -> Result<Measured, SaddleError> {
    let measure = |places: ArrayView2<f64>| -> Result<Measured, SaddleError> {
        let at = |i: usize, step: f64| {
            let cartesian = masses.to_cartesian(places.row(i))?;
            weighted_halves(
                &cartesian_image_hessian(surface, cartesian.view(), step)?,
                masses,
            )
        };
        let each = (0..places.nrows()).map(|i| at(i, step.length));
        let mut measured = Measured::of(each.collect::<Result<Vec<_>, _>>()?);
        if step.ours {
            let middle = middle_of(places);
            measured.correct(middle, 2, at(middle, 2.0 * step.length));
        }
        // Between these places the Hessians are interpolated, and so is their noise.
        measured.look_for_noise(masses);
        Ok(measured)
    };
    if places.nrows() <= most.max(4) {
        return measure(places.view());
    }
    let mut parameters = vec![0.0; places.nrows()];
    for j in 1..places.nrows() {
        let link = &places.row(j) - &places.row(j - 1);
        parameters[j] = parameters[j - 1] + l2(link.view());
    }
    // The replicas nearest to even distances on the path. Both ends are among
    // them.
    let last = places.nrows() - 1;
    let mut asked: Vec<usize> = (0..most.max(4))
        .map(|i| {
            let at = parameters[last] * i as f64 / (most.max(4) - 1) as f64;
            let after = parameters.partition_point(|p| *p < at).min(last);
            let before = after.saturating_sub(1);
            if at - parameters[before] < parameters[after] - at {
                before
            } else {
                after
            }
        })
        .collect();
    asked.dedup();
    let found = measure(places.select(Axis(0), &asked).view())?;
    let knots: Vec<_> = asked.iter().map(|j| parameters[*j]).collect();
    Ok(Measured {
        hessians: interpolated_blocks(&found.hessians, &knots, &parameters, places.ncols(), 0.0)?,
        uneven: found.uneven.along(&knots, &parameters),
        step: found.step,
    })
}

/// The paper's finite-difference Hessians at the LI-NEB images, cubically
/// interpolated onto the replicas, then the same harmonic rate. The step of the
/// differences is 3e-3 of the length of the path, and its error is taken out as in
/// [`hqtst_rate`].
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_interpolated_hessian<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
) -> Result<HqtstRate, SaddleError> {
    Ok(hqtst_rate_interpolated_hessian_observed(surface, path, beads, None, false)?.0)
}

/// Interpolate image Hessians obtained using a prescribed positive Cartesian
/// displacement. The two gradients for each column are separated by twice
/// this displacement, independent of the displaced atom's mass. Nothing is taken
/// out of these Hessians.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_interpolated_hessian_with_step<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: f64,
) -> Result<HqtstRate, SaddleError> {
    Ok(hqtst_rate_interpolated_hessian_observed(surface, path, beads, Some(step), false)?.0)
}

/// Evaluate the image-interpolated rate. The optional orbit retains the actual
/// gradients from the full ring energy batch, including the return leg.
/// A supplied positive step is a central-difference Cartesian displacement.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_interpolated_hessian_observed<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: Option<f64>,
    return_orbit: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    interpolated_from_images(surface, path, beads, step, return_orbit, false)
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub(crate) fn interpolated_from_images<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    step: Option<f64>,
    return_orbit: bool,
    relax: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    check_interpolated_ring(beads, path.weighted.ncols())?;
    let step = Step::of(path, step)?;
    let support_indices: Vec<usize> = (0..path.weighted.nrows()).collect();
    let measure = |surface: &crate::lineb::Counted<'_, S>, slot: usize, step: f64| {
        let cartesian = path.masses.to_cartesian(path.weighted.row(slot))?;
        let block = cartesian_image_hessian(surface, cartesian.view(), step)?;
        weighted_halves(&block, &path.masses)
    };
    let supports = Supports {
        indices: &support_indices,
        step,
        order: 2,
        spent: 0,
    };
    interpolated_rate(
        surface,
        path,
        beads,
        &supports,
        &measure,
        return_orbit,
        relax,
    )
}

/// Interpolate independently measured Cartesian energy Hessians at the ordered
/// LI-NEB images. Each block uses the atom order and Cartesian axes of its
/// corresponding row in `path.cartesian`, in energy per squared input length. The rate's
/// evaluation count includes replica energies and excludes creation of the
/// supplied Hessians.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_from_image_hessians<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    cartesian_hessians: &[Array2<f64>],
) -> Result<HqtstRate, SaddleError> {
    let support_indices: Vec<usize> = (0..path.weighted.nrows()).collect();
    hqtst_rate_from_support_hessians(surface, path, beads, &support_indices, cartesian_hessians)
}

/// Interpolate independently measured Cartesian energy Hessians evaluated at a
/// strictly increasing subset `support_indices` of the ordered LI-NEB images
/// (containing both endpoints `0` and `n_images - 1`) onto all ring beads.
/// Each block has the axes of its row in `path.cartesian`.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_from_support_hessians<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    support_indices: &[usize],
    cartesian_hessians: &[Array2<f64>],
) -> Result<HqtstRate, SaddleError> {
    let (hessians, relax) = (cartesian_hessians, None);
    let given = interpolated_from_given(
        surface,
        path,
        beads,
        support_indices,
        hessians,
        false,
        relax,
    );
    Ok(given?.0)
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub(crate) fn interpolated_from_given<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    support_indices: &[usize],
    cartesian_hessians: &[Array2<f64>],
    return_orbit: bool,
    relax: Option<Option<f64>>,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    check_interpolated_ring(beads, path.weighted.ncols())?;
    validate_support_indices(support_indices, path.weighted.nrows())?;
    if cartesian_hessians.len() != support_indices.len() {
        return Err(SaddleError::Shape(
            "one Cartesian Hessian per curvature support index is required".into(),
        ));
    }
    let halves = cartesian_hessians
        .iter()
        .map(|h| weighted_halves(h, &path.masses))
        .collect::<Result<Vec<_>, _>>()?;
    let given = Images {
        indices: support_indices,
        measured: Measured::of(halves),
        step: None,
        evaluations: 0,
        second: &|_, _| StepCheck::NotNeeded,
    };
    interpolated_rate_on_supports(surface, path, beads, given, return_orbit, relax)
}

/// Evaluate finite-difference Hessians ONLY at `support_indices` (containing
/// `0` and `n_images - 1`), cubically interpolate them in chord parameter onto
/// all ring beads, and compute the harmonic quantum TST rate.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn hqtst_rate_interpolated_hessian_supports<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    support_indices: &[usize],
    step: Option<f64>,
    return_orbit: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    check_interpolated_ring(beads, path.weighted.ncols())?;
    validate_support_indices(support_indices, path.weighted.nrows())?;
    let step = Step::of(path, step)?;
    let measure = |surface: &crate::lineb::Counted<'_, S>, slot: usize, step: f64| {
        let cartesian = path
            .masses
            .to_cartesian(path.weighted.row(support_indices[slot]))?;
        let block = cartesian_image_hessian(surface, cartesian.view(), step)?;
        weighted_halves(&block, &path.masses)
    };
    let supports = Supports {
        indices: support_indices,
        step,
        order: 2,
        spent: 0,
    };
    interpolated_rate(
        surface,
        path,
        beads,
        &supports,
        &measure,
        return_orbit,
        false,
    )
}

/// Evaluate Ward-completed finite-difference Hessians at `support_indices`
/// (containing `0` and `n_images - 1`), cubically interpolate them in chord
/// parameter onto all ring beads, and compute the harmonic quantum TST rate.
///
/// For molecular paths (`Masses::molecule`), each non-degenerate support
/// evaluates only the `3N - r` internal directions (`r = 6` nonlinear,
/// `r = 5` linear) and completes the rigid columns from the support gradient
/// via the off-stationary molecular Ward identity `W U = B Z Σ⁻¹`. Reuses
/// `support_gradients` when supplied; otherwise evaluates the support
/// gradients in one batch. Non-molecular paths or rank-deficient geometries
/// fall back to the full Cartesian stencil.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
#[allow(clippy::too_many_arguments)]
pub fn hqtst_rate_ward_interpolated_hessian_supports<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    support_indices: &[usize],
    support_gradients: Option<&[Array1<f64>]>,
    step: Option<f64>,
    stencil: super::ward::WardStencil,
    return_orbit: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    check_interpolated_ring(beads, path.weighted.ncols())?;
    validate_support_indices(support_indices, path.weighted.nrows())?;
    let step = Step::of(path, step)?;
    let dof = path.weighted.ncols();
    if let Some(grads) = support_gradients
        && (grads.len() != support_indices.len() || grads.iter().any(|g| g.len() != dof))
    {
        return Err(SaddleError::Shape(
            "support_gradients must provide one gradient per support index".into(),
        ));
    }

    let calls = std::sync::atomic::AtomicUsize::new(0);
    let counted = crate::lineb::Counted {
        surface,
        calls: &calls,
    };

    let mut support_coords = Array2::<f64>::zeros((support_indices.len(), dof));
    for (slot, &idx) in support_indices.iter().enumerate() {
        let cartesian = path.masses.to_cartesian(path.weighted.row(idx))?;
        support_coords.row_mut(slot).assign(&cartesian);
    }

    let use_ward_molecule = path.masses.atoms.is_some() && dof >= 6;
    let fetched_grads: Option<Vec<Array1<f64>>> =
        if use_ward_molecule && support_gradients.is_none() {
            let samples = counted.eval_batch(support_coords.view())?;
            Some(samples.into_iter().map(|(_, g)| g).collect())
        } else {
            None
        };

    let measure = |surface: &crate::lineb::Counted<'_, S>, slot: usize, step: f64| {
        let cartesian = support_coords.row(slot);
        if use_ward_molecule {
            let grad = match support_gradients {
                Some(grads) => grads[slot].view(),
                None => fetched_grads
                    .as_ref()
                    .and_then(|grads| grads.get(slot))
                    .ok_or_else(|| {
                        SaddleError::Invalid(
                            "missing fetched gradient for Ward support geometry".into(),
                        )
                    })?
                    .view(),
            };
            match super::ward::ward_rigid_frame(cartesian, grad, &path.masses, true) {
                Ok(_) => {
                    let wh = super::ward::ward_cartesian_hessian(
                        surface,
                        &path.masses,
                        cartesian,
                        Some(grad),
                        step,
                        stencil,
                    )?;
                    return Ok((wh.weighted, wh.uneven));
                }
                Err(SaddleError::Invalid(_)) => {
                    // Rank-deficient or coincident molecular geometry: fall back
                    // to the full Cartesian stencil rather than guessing a rank.
                }
                Err(other) => return Err(other),
            }
        }
        let block = super::ward::full_stencil_cartesian_hessian(surface, cartesian, step, stencil)?;
        weighted_halves(&block, &path.masses)
    };
    let supports = Supports {
        indices: support_indices,
        step,
        order: stencil.order(),
        spent: calls.load(Ordering::Relaxed),
    };
    interpolated_rate(
        surface,
        path,
        beads,
        &supports,
        &measure,
        return_orbit,
        false,
    )
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub(crate) fn validate_support_indices(
    support_indices: &[usize],
    n_images: usize,
) -> Result<(), SaddleError> {
    if support_indices.len() < 2
        || support_indices[0] != 0
        || support_indices
            .last()
            .is_none_or(|&last| last + 1 != n_images)
        || support_indices.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(SaddleError::Invalid(
            "curvature support_indices must be strictly increasing from 0 to n_images - 1".into(),
        ));
    }
    Ok(())
}

/// Where and how the Hessians of the images are measured.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
struct Supports<'a> {
    indices: &'a [usize],
    step: Step,
    /// The power of the step in the error of the difference.
    order: i32,
    /// Evaluations before the first of these Hessians.
    spent: usize,
}

/// A mass-weighted Hessian and what is not symmetric in it, from forces at a
/// distance around one of the [`Supports`].
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
type MeasureAt<'a, S> =
    &'a dyn Fn(&crate::lineb::Counted<'_, S>, usize, f64) -> Result<Halves, SaddleError>;

/// Mass-weighted Hessians of images.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
struct Images<'a, S> {
    indices: &'a [usize],
    measured: Measured,
    /// `None` for those that the caller gives.
    step: Option<Step>,
    evaluations: usize,
    /// What says how wrong a given step is, for the spring constant.
    second: &'a dyn Fn(&crate::lineb::Counted<'_, S>, f64) -> StepCheck,
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn interpolated_rate<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    supports: &Supports<'_>,
    measure: MeasureAt<'_, S>,
    return_orbit: bool,
    relax: bool,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    let calls = AtomicUsize::new(0);
    let counted = crate::lineb::Counted {
        surface,
        calls: &calls,
    };
    let &Supports { step, order, .. } = supports;
    let halves = (0..supports.indices.len())
        .map(|slot| measure(&counted, slot, step.length))
        .collect::<Result<Vec<_>, _>>()?;
    let mut measured = Measured::of(halves);
    let middle = supports.indices.len() / 2;
    let own = (
        measured.hessians[middle].clone(),
        measured.uneven.matrices[middle].clone(),
    );
    let wide = |surface: &crate::lineb::Counted<'_, S>| measure(surface, middle, 2.0 * step.length);
    if step.ours {
        measured.correct(middle, order, wide(&counted));
    }
    let long = !step.ours && step.is_long(path);
    let second = |surface: &crate::lineb::Counted<'_, S>, kappa: f64| {
        if long {
            StepCheck::left_in(&own, wide(surface), order, kappa)
        } else {
            StepCheck::NotNeeded
        }
    };
    let images = Images {
        indices: supports.indices,
        measured,
        step: Some(step),
        evaluations: supports.spent + calls.load(Ordering::Relaxed),
        second: &second,
    };
    let relax = relax.then_some(None);
    interpolated_rate_on_supports(surface, path, beads, images, return_orbit, relax)
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn interpolated_rate_on_supports<S: PointSurface>(
    surface: &S,
    path: &LinebPath<impl Sized>,
    beads: usize,
    images: Images<'_, S>,
    return_orbit: bool,
    relax: Option<Option<f64>>,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    let replicas = path::replicas(path.weighted.view(), &path.time_table, beads)?;
    let kappa = spring_constant(replicas.period, path.hbar, beads)?;
    let dof = replicas.weighted.ncols();
    let curve =
        Curve::with_end_tangents(path.weighted.view(), path.time_table.end_tangents.as_ref())?;
    let support_knots: Vec<f64> = images
        .indices
        .iter()
        .map(|&idx| curve.knots()[idx])
        .collect();
    let mut coordinates = Array2::zeros(replicas.weighted.dim());
    for (mut point, row) in coordinates.outer_iter_mut().zip(replicas.weighted.rows()) {
        point.assign(&path.masses.to_cartesian(row)?);
    }
    let observations = checked::eval_batch(surface, coordinates.view())?;
    let mut energies = Vec::with_capacity(beads);
    let mut gradients = Array2::zeros(coordinates.dim());
    for (i, (energy, gradient)) in observations.into_iter().enumerate() {
        if !energy.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
            return Err(SaddleError::NonFinite("ring-polymer replica"));
        }
        gradients.row_mut(i).assign(&gradient);
        energies.push(energy);
    }
    let mut measured = images.measured;
    measured.look_for_noise(&path.masses);
    if images.step.is_none() {
        let near = 1e-9 * curve.knots().last().copied().unwrap_or(0.0);
        let ends = (0..=beads / 2).filter_map(|bead| {
            let at = replicas.parameter[bead];
            let image = support_knots
                .iter()
                .position(|knot| (knot - at).abs() < near)?;
            Some((image, coordinates.row(bead), gradients.row(bead)))
        });
        measured.look_for_noise_in_turns(&path.masses, &ends.collect::<Vec<_>>());
        // The caller may have made them symmetric.
        measured.uneven.matrices = measured.uneven.seen.clone();
    }
    let Measured {
        hessians,
        uneven,
        step: found,
    } = measured;
    let mut uneven = uneven.along(&support_knots, &replicas.parameter);
    let blocks = interpolated_blocks(&hessians, &support_knots, &replicas.parameter, dof, kappa)?;
    let block = |bead: usize, v: &ArrayView1<f64>| blocks[bead].dot(v);
    let (gauges, shape) = gauge_modes(
        &replicas.weighted,
        &path.masses,
        kappa,
        block,
        &uneven,
        Holder::Band,
    )?;
    let modes = beads * dof - gauges.len();
    let force = replica_force(path, &replicas, kappa, |bead| gradients.row(bead))?;
    let (spectrum, response) = ring_spectrum(&blocks, kappa, gauges.clone(), &force)?;
    let calls = AtomicUsize::new(0);
    let counted = crate::lineb::Counted {
        surface,
        calls: &calls,
    };
    let distinct = beads / 2 + 1;
    let free = Replicas {
        positions: coordinates.slice(s![..distinct, ..]),
        gradients: gradients.slice(s![..distinct, ..]),
        energies: &energies[..distinct],
        level: path.energy,
    };
    let free = free_motions(&counted, &path.masses, &free)?;
    let motions = calls.load(Ordering::Relaxed);
    let ring = Ring {
        surface: &counted,
        masses: &path.masses,
        beads: &replicas.weighted,
        kappa,
        stiffness: beads as f64 / (replicas.period * path.hbar),
        hessians: blocks
            .iter()
            .map(|block| {
                let mut hessian = block / kappa;
                hessian.diag_mut().mapv_inplace(|value| value - 2.0);
                hessian
            })
            .collect(),
        gauges: &gauges,
        force: &force,
    };
    uneven.scale(1.0 / kappa);
    let check = |surface: &crate::lineb::Counted<'_, S>| match &found {
        StepCheck::NotNeeded => (images.second)(surface, kappa),
        found => found.over(kappa),
    };
    let second = SecondStep::new(&check);
    let left = ring_left(
        (path, &energies, replicas.period),
        response,
        &ring,
        shape,
        &free.0,
        (&uneven, &second),
    )?;
    let wrong = no_saddle(&spectrum, left.as_ref(), &free, &path.masses);
    let mut rate = finish(
        path,
        &replicas,
        &energies,
        (spectrum, left, modes),
        images.step.map(|step| step.length),
        free,
        RateWork {
            curvature: images.evaluations,
            beads,
            motions,
            beside: calls.load(Ordering::Relaxed) - motions,
        },
    )?;
    if let Some(asked) = relax {
        let start = Start {
            places: &replicas.weighted,
            energies: &energies,
            gradients: gradients.view(),
            hessians: ring.hessians,
            kappa,
            shape,
        };
        let step = match images.step {
            Some(step) => step,
            None => Step::of(path, asked)?,
        };
        let found = relax_rate(surface, path, start, (rate, &second), |surface, places| {
            hessians_along(surface, &path.masses, places, step, support_knots.len())
        })?;
        let found = with_one_down(found, wrong)?;
        if found.1.is_some() {
            return Ok(found);
        }
        rate = found.0;
    } else {
        rate = with_one_down((rate, None), wrong)?.0;
    }
    let orbit = return_orbit
        .then(|| orbit_residual(path, rate.period, coordinates, gradients))
        .transpose()?;
    Ok((rate, orbit))
}

/// The force that is left on the replicas, in units of the spring.
fn replica_force<'a>(
    path: &LinebPath<impl Sized>,
    replicas: &path::Replicas,
    kappa: f64,
    gradient: impl Fn(usize) -> ArrayView1<'a, f64>,
) -> Result<Array2<f64>, SaddleError> {
    let beads = &replicas.weighted;
    let count = beads.nrows();
    let mut force = Array2::zeros(beads.dim());
    for (bead, mut row) in force.outer_iter_mut().enumerate() {
        let here = beads.row(bead);
        let before = &here - &beads.row((bead + count - 1) % count);
        let after = &here - &beads.row((bead + 1) % count);
        let pull = path.masses.weighted_force(gradient(bead))?;
        row.assign(&(before + after - pull / kappa));
    }
    Ok(force)
}

/// `f · x` of the displacement `x` that takes the force `f` away and holds the
/// gauges. `block` is the diagonal block of a replica, in units of the spring.
/// `None` where the fluctuations do not resolve `x`.
fn held_response(
    block: impl Fn(usize) -> Array2<f64>,
    gauges: &[Array1<f64>],
    force: &Array2<f64>,
) -> Option<f64> {
    let (count, dof) = force.dim();
    let ends: Vec<_> = (0..count).map(|bead| block(bead) / 2.0).collect();
    let links: Vec<_> = (0..count)
        .map(|bead| GaussianSegment {
            a: ends[bead].clone(),
            l: Array2::eye(dof),
            log_det_l: 0.0,
            duration: 1.0,
            minimum_caustic_distance: f64::INFINITY,
            right_a: Some(ends[(bead + 1) % count].clone()),
        })
        .collect();
    let gauges: Vec<_> = gauges.iter().map(|gauge| gauge.view()).collect();
    let gauges = ndarray::stack(Axis(1), &gauges).ok()?;
    let force = force.to_shape((count * dof, 1)).ok()?;
    let chain = CyclicChain::new(&links, None, Some(gauges.view())).ok()?;
    let moved = chain.solve(force.view()).ok()?.values;
    Some((&moved * &force).sum())
}

/// What the force that is left on the replicas and the errors of the Hessians do
/// to the rate.
struct Left {
    /// `f · x` of [`held_response`].
    response: f64,
    /// What the way to the orbit changes `ln k` by, where it can be told.
    way: Option<Way>,
    /// The error of the number of replicas, where it can be told.
    replicas: Option<f64>,
    /// Whether that leaves out all but the vibrations.
    vibrations_alone: bool,
    /// Twice the standard deviation of `ln k` by the noise in the Hessians.
    noise: Option<f64>,
    /// The same with noise that only a shift of the molecule shows.
    noise_seen: Option<f64>,
    /// How much the same noise raises `ln k` on average, where it can be told.
    shift: Option<f64>,
    /// Whether the noise hides the stiffness of a direction.
    hidden: bool,
    /// What the error of their step can still change `ln k` by, where it can be told.
    step: Option<f64>,
    /// Whether the Hessians are uneven by their step and not by noise.
    long_step: bool,
}

impl Left {
    fn hessians(&self) -> Option<f64> {
        let rest = self.shift.unwrap_or(0.0).abs() + self.step.unwrap_or(0.0);
        self.noise.map(|noise| noise + rest)
    }

    /// The part of the shift that the rate loses. A large shift above the scatter
    /// comes from a direction whose stiffness the noise hides, and the second order
    /// says little about that.
    fn taken(&self) -> f64 {
        let small = |shift: &f64| {
            self.noise
                .is_some_and(|noise| shift.abs() <= noise.max(SURE_SHIFT))
        };
        self.shift.filter(small).unwrap_or(0.0)
    }

    fn is_whole(&self) -> bool {
        let parts = [self.replicas, self.noise, self.shift, self.step];
        self.way.is_some()
            && parts.iter().all(Option::is_some)
            && !self.hidden
            && !self.vibrations_alone
    }

    /// The error of `ln k`, infinite for a band that is too far from the orbit to
    /// tell. `action` is what the action changes in the first step.
    ///
    /// The steps to the orbit go on like a series with the ratio `r` of the first two,
    /// so `second · r / (1 − r)` is left behind the second. Below a half this is less
    /// than the second itself, which then stands for it. From one on they do not end.
    /// A second step that is smaller than all other parts of the error does not tell
    /// the ratio.
    fn error(&self, action: f64) -> Option<f64> {
        let rest = action.abs() + self.replicas.unwrap_or(0.0) + self.hessians().unwrap_or(0.0);
        let error = match self.way {
            None => rest,
            Some(Way::Far) => return Some(f64::INFINITY),
            Some(Way::Near {
                first,
                second,
                action,
                ..
            }) => {
                let rest = rest + action;
                let left = if second <= rest {
                    second
                } else if second < first {
                    second.max(second * second / (first - second))
                } else {
                    return Some(f64::INFINITY);
                };
                first + left + rest
            }
        };
        Some(error).filter(|error| error.is_finite())
    }
}

/// How much the replicas `own` raise `ln k` by because they are not enough for the
/// vibrations at each of them. `softer` is the spring of all replicas over theirs.
///
/// A ring of `P` replicas counts a vibration of frequency `ω` as
/// `P asinh(βℏω / 2P)` in place of `βℏω / 2`.
fn short_of_replicas(stiffness: &[Vec<f64>], own: impl Iterator<Item = usize>, softer: f64) -> f64 {
    own.flat_map(|bead| &stiffness[bead])
        .filter(|value| **value > 0.0)
        .map(|value| {
            let half = 0.5 * (value * softer).sqrt();
            half - rgsafemath_core::asinh_certified(half)
        })
        .sum()
}

/// The error of `ln k` by the number of replicas, and whether it is that of the
/// vibrations alone. It falls with the square of this number only where a replica is
/// short against every vibration, and a third of what half of the replicas change is
/// too little for stiff ones. What the vibrations at each replica are short of is
/// known, so only the rest counts like that, with the factor by which a third is too
/// little for the vibrations.
fn replica_error(
    hessians: &[Array2<f64>],
    fewer: Option<f64>,
    noise: f64,
) -> Result<(f64, bool), SaddleError> {
    let count = hessians.len();
    let distinct = (0..=count / 2)
        .map(|bead| {
            Ok(crate::eigensolve::exact_eigh(hessians[bead].view())?
                .0
                .to_vec())
        })
        .collect::<Result<Vec<_>, SaddleError>>()?;
    let at = |bead: usize| bead.min(count - bead);
    let all = short_of_replicas(&distinct, (0..count).map(at), 1.0);
    let Some(fewer) = fewer else {
        return Ok((all, true));
    };
    let halved = short_of_replicas(&distinct, (0..count).step_by(2).map(at), 4.0) - all;
    let factor = if halved > 0.0 {
        (3.0 * all / halved).max(1.0)
    } else {
        1.0
    };
    // Noise in the Hessians puts both sums off and is in the error already.
    let rest = ((fewer + halved).abs() - noise).max(0.0);
    Ok((all + factor * rest / 3.0, false))
}

/// How much `ln k` changes when the sums over the ring take every second replica. Every rigid
/// motion is that of a free ring, whose factor of one over the number of replicas is
/// left out. `None` where the fluctuations do not resolve it.
fn fewer_replicas<S: PointSurface>(
    path: &LinebPath<impl Sized>,
    ring: &Ring<'_, S>,
    energies: &[f64],
    period: f64,
    shape: Shape,
) -> Option<f64> {
    let with_every = |step: usize| {
        let own: Vec<usize> = (0..ring.beads.nrows()).step_by(step).collect();
        let softer = (step * step) as f64;
        let beads = ring.beads.select(Axis(0), &own);
        let energies: Vec<f64> = own.iter().map(|bead| energies[*bead]).collect();
        let hessians: Vec<_> = own.iter().map(|b| &ring.hessians[*b] * softer).collect();
        let gauges = flat_directions(&beads, ring.masses, shape).ok()?;
        let links = links(&hessians);
        let normals = columns(&gauges);
        let chain = CyclicChain::new(&links, None, normals.as_ref().map(|g| g.view())).ok()?;
        let found = chain.determinant();
        let modes = beads.len() - gauges.len();
        let spring = rgsafemath_core::ln_certified(ring.kappa / softer);
        let log_abs_det = found.log_abs_det? + modes as f64 * spring;
        let action = bead_action(&beads, &energies, period, path.hbar).ok()?;
        let rate = log_rate(&beads, period, path.hbar, log_abs_det, modes, action).ok()?;
        let rigid = (gauges.len() - 1) as f64;
        let count = rgsafemath_core::ln_certified(own.len() as f64);
        (found.inertia.negative == 1).then_some(rate + rigid * count)
    };
    if ring.beads.nrows() % 2 != 0 {
        return None;
    }
    Some(with_every(1)? - with_every(2)?)
}

/// `energies` are those of the replicas of a ring that takes `period`.
fn ring_left<S: PointSurface>(
    (path, energies, period): (&LinebPath<impl Sized>, &[f64], f64),
    response: Option<f64>,
    ring: &Ring<'_, crate::lineb::Counted<'_, S>>,
    shape: Shape,
    free: &FreeMotions,
    (uneven, second): (&Uneven, &SecondStep<'_, S>),
) -> Result<Option<Left>, SaddleError> {
    let Some(response) = response else {
        return Ok(None);
    };
    let mut left = Left {
        response,
        way: None,
        replicas: None,
        vibrations_alone: false,
        noise: None,
        noise_seen: None,
        shift: None,
        step: None,
        long_step: false,
        hidden: false,
    };
    // Vibrations without a frequency take the ring anywhere.
    if free.count > 0 {
        return Ok(Some(left));
    }
    let own = links(&ring.hessians);
    let Some((chain, widths)) = ring.inverse(&own) else {
        return Ok(Some(left));
    };
    let gauges_at = |beads: &Array2<f64>| flat_directions(beads, ring.masses, shape);
    let noise = uneven.noise(&widths);
    left.way = ring.way((&chain, &widths), noise, gauges_at)?;
    left.noise = Some(2.0 * noise).filter(|noise| noise.is_finite());
    left.noise_seen = Some(2.0 * uneven.noise_seen(&widths)).filter(|noise| noise.is_finite());
    if let Some((shift, soft)) = uneven.shift(&chain, &widths) {
        let (noise, shift) = with_soft(noise, shift, &soft);
        left.hidden = soft.iter().any(Soft::is_hidden);
        left.noise = Some(noise).filter(|noise| noise.is_finite());
        left.shift = Some(shift).filter(|shift| shift.is_finite());
    }
    let fewer = fewer_replicas(path, ring, energies, period, shape);
    let (replicas, alone) = replica_error(&ring.hessians, fewer, left.noise.unwrap_or(0.0))?;
    (left.replicas, left.vibrations_alone) = (Some(replicas), alone);
    left.step = match second.on(ring.surface) {
        StepCheck::NotNeeded => Some(0.0),
        StepCheck::Excess(excess, long) => {
            left.long_step = *long;
            ring.without(&chain, excess)
        }
        StepCheck::TakenOut(excess, long) => {
            left.long_step = *long;
            // The middle speaks for all other places, so what it changes counts
            // as unknown. The noise has its part in that already.
            let taken = ring.without(&chain, &-excess);
            taken.map(|change| (change - left.noise.unwrap_or(0.0)).max(0.0))
        }
        StepCheck::Unknown => None,
    };
    Ok(Some(left))
}

/// Noise in the Hessians that gives `ln k` this error, as in [`Left::noise`], can
/// turn a direction down that is not. Its stiffness is then at most three standard
/// deviations away from zero, and one is worth half of their ratio in `ln k`.
const TURNING_NOISE: f64 = 1.0 / 3.0;

/// What is wrong with a ring that has no saddle with one direction down.
fn no_saddle(
    spectrum: &FluctuationSpectrum,
    left: Option<&Left>,
    (free, free_molecule): &(FreeMotions, bool),
    masses: &Masses,
) -> Option<String> {
    let has = match spectrum.negative_modes {
        1 => return None,
        0 => "no negative mode".to_owned(),
        count => format!("{count} negative modes"),
    };
    let has = format!("the orbit has {has}, and a rate needs exactly one");
    let noise = left.and_then(|left| left.noise_seen);
    Some(if *free_molecule {
        format!(
            "{has}. The energy doesn't change when the molecule moves or turns, so these motions count as vibrations: set molecular=True (molecular 2 in C, Masses::molecule in Rust)"
        )
    } else if free.count > 0 {
        let motions = match free.to_string() {
            names if names.is_empty() => format!(
                "along at least {} of the 6 motions of the whole molecule",
                free.count
            ),
            names => format!("when the molecule {names}"),
        };
        format!(
            "{has}. The energy doesn't change {motions}, so these motions count as vibrations. The surface holds other motions, so molecular=True is no way out"
        )
    } else {
        // The surface may not tell whether a motion is free.
        let free =
            "nothing holds the atoms in some direction, as in a molecule without molecular=True";
        let free = match masses.atoms {
            Some(_) => String::new(),
            None => format!(". It can also be that {free}"),
        };
        let uneven = noise.is_some_and(|noise| noise > TURNING_NOISE);
        let far = left.and_then(|left| left.step);
        let long = if uneven {
            left.is_some_and(|left| left.long_step)
        } else {
            far.is_some_and(|step| step > TURNING_NOISE)
        };
        let cause = if long {
            "The step of the Hessians is long enough to put them off by that: take a shorter one"
        } else if uneven {
            "Noise in the forces is large enough in the Hessians for that: take them over a longer step, or from forces with less noise"
        } else {
            "The path has not converged, crosses a saddle of a higher order, has too few Hessians or replicas, or has Hessians over too long a step"
        };
        format!("{has}. {cause}{free}")
    })
}

/// `found`, or an error where it is a ring with the fault `wrong`. A ring that
/// relaxed has one direction down.
fn with_one_down(
    found: (HqtstRate, Option<LinebRateOrbit>),
    wrong: Option<String>,
) -> Result<(HqtstRate, Option<LinebRateOrbit>), SaddleError> {
    match (wrong, &found.0.relaxation) {
        (None, _) | (_, Some(RingRelaxation::Relaxed { .. })) => Ok(found),
        (Some(wrong), None) => Err(SaddleError::Invalid(wrong)),
        (Some(wrong), Some(RingRelaxation::Kept(reason))) => Err(SaddleError::Invalid(format!(
            "{wrong}. The ring did not relax, because {reason}"
        ))),
    }
}

struct RateWork {
    curvature: usize,
    beads: usize,
    beside: usize,
    motions: usize,
}

fn finish(
    path: &LinebPath<impl Sized>,
    replicas: &path::Replicas,
    energies: &[f64],
    (spectrum, left, modes): (FluctuationSpectrum, Option<Left>, usize),
    image_hessian_displacement: Option<f64>,
    (free_motions, free_molecule): (FreeMotions, bool),
    work: RateWork,
) -> Result<HqtstRate, SaddleError> {
    let (beads, period) = (&replicas.weighted, replicas.period);
    let FluctuationSpectrum {
        log_abs_det,
        negative_modes,
    } = spectrum;
    let bead_action = bead_action(beads, energies, period, path.hbar)?;
    let line_action = (2.0 * path.action + path.energy * period) / path.hbar;
    let shift = left.as_ref().map_or(0.0, Left::taken);
    let log_rate = log_rate(beads, period, path.hbar, log_abs_det, modes, bead_action)? - shift;
    let beta_n = period / (path.hbar * beads.nrows() as f64);
    let spring = spring_constant(period, path.hbar, beads.nrows())?;
    let from_hessians = left.as_ref().and_then(Left::hessians);
    let left = left.as_ref();
    let log_rate_path_error =
        left.and_then(|left| left.error(0.5 * beta_n * spring * left.response));
    let lower_limit = log_rate_path_error
        .zip(left)
        .is_some_and(|(error, left)| error.is_finite() && !left.is_whole());
    Ok(HqtstRate {
        temperature: path::temperature(0.5 * period, path.hbar, path.boltzmann)?,
        period,
        line_action,
        bead_action,
        log_abs_det,
        negative_modes,
        image_hessian_displacement,
        modes,
        free_molecule,
        free_motions,
        log_rate_path_error,
        path_error_is_lower_limit: lower_limit,
        log_rate_hessian_error: from_hessians.filter(|_| log_rate_path_error.is_some()),
        log_rate_replica_error: left
            .and_then(|left| left.replicas)
            .filter(|_| log_rate_path_error.is_some()),
        log_rate_noise_shift: shift,
        log_rate_over_reactant: log_rate,
        rate_over_reactant: if log_rate > rgsafemath_core::ln_certified(f64::MAX) {
            f64::INFINITY
        } else {
            rgsafemath_core::exp_certified(log_rate)
        },
        evaluations: work.curvature + work.beads + work.beside + work.motions,
        motion_evaluations: work.motions,
        path_error_evaluations: work.beside,
        relaxation_evaluations: 0,
        relaxation: None,
        bead_evaluations: work.beads,
        curvature_evaluations: work.curvature,
    })
}

fn spring_constant(period: f64, hbar: f64, beads: usize) -> Result<f64, SaddleError> {
    if !(period > 0.0 && hbar > 0.0) || beads < 2 {
        return Err(SaddleError::Invalid(
            "the ring polymer needs a positive period and hbar and at least two replicas".into(),
        ));
    }
    let beta_n = period / (hbar * beads as f64);
    let kappa = 1.0 / (beta_n * beta_n * hbar * hbar);
    if !kappa.is_finite() {
        return Err(SaddleError::NonFinite("ring-polymer spring"));
    }
    Ok(kappa)
}

fn bead_action(
    beads: &Array2<f64>,
    energies: &[f64],
    period: f64,
    hbar: f64,
) -> Result<f64, SaddleError> {
    let count = beads.nrows();
    let beta_n = period / (hbar * count as f64);
    let mut kinetic = 0.0;
    for bead in 0..count {
        let previous = if bead == 0 { count - 1 } else { bead - 1 };
        let mut length_sq = 0.0;
        for coordinate in 0..beads.ncols() {
            let delta = beads[(bead, coordinate)] - beads[(previous, coordinate)];
            length_sq += delta * delta;
        }
        kinetic += length_sq;
    }
    let potential: f64 = energies.iter().sum();
    let action = kinetic / (2.0 * beta_n * hbar * hbar) + beta_n * potential;
    if !action.is_finite() {
        return Err(SaddleError::NonFinite("ring-polymer action"));
    }
    Ok(action)
}

fn log_rate(
    beads: &Array2<f64>,
    period: f64,
    hbar: f64,
    log_abs_det: f64,
    modes: usize,
    bead_action: f64,
) -> Result<f64, SaddleError> {
    let count = beads.nrows();
    let beta_n = period / (hbar * count as f64);
    let mut length_sq = 0.0;
    for bead in 0..count {
        let previous = if bead == 0 { count - 1 } else { bead - 1 };
        for coordinate in 0..beads.ncols() {
            let delta = beads[(bead, coordinate)] - beads[(previous, coordinate)];
            length_sq += delta * delta;
        }
    }
    if length_sq <= 0.0 || length_sq.is_nan() {
        return Err(SaddleError::Invalid(
            "the replicas do not separate, so B_N vanishes".into(),
        ));
    }
    let beta_hbar = beta_n * hbar;
    let log_beta_hbar = rgsafemath_core::ln_certified(beta_hbar);
    let log_rate = -0.5
        * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * beta_n * hbar * hbar)
        - log_beta_hbar
        + 0.5 * rgsafemath_core::ln_certified(length_sq)
        - 0.5 * log_abs_det
        - modes as f64 * log_beta_hbar
        - bead_action;
    if !log_rate.is_finite() {
        return Err(SaddleError::NonFinite("instanton rate"));
    }
    Ok(log_rate)
}

struct Products {
    /// As they come and not yet symmetric.
    block: Array2<f64>,
    /// Whether they are differences of forces and not those of the surface.
    differences: bool,
}

/// Mass-weighted Hessian block `M^{−½} H M^{−½}` at one replica from
/// `dof` Hessian-vector products.
fn weighted_products<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    cartesian: ArrayView1<f64>,
    step: f64,
) -> Result<Products, SaddleError> {
    let dof = cartesian.len();
    let mut block = Array2::zeros((dof, dof));
    let mut differences = false;
    // A central difference does not use it.
    let gradient = Array1::zeros(dof);
    for column in 0..dof {
        let mut direction = Array1::zeros(dof);
        direction[column] = masses.inv_sqrt_at(column)?;
        let product = match checked::hessian_vector(surface, cartesian, direction.view())? {
            Some(product) => product,
            None => {
                differences = true;
                check_difference(cartesian.iter(), step, 1)?;
                numerical_hvp(
                    surface,
                    cartesian,
                    gradient.view(),
                    direction.view(),
                    step,
                    true,
                )?
            }
        };
        if product.iter().any(|component| !component.is_finite()) {
            return Err(SaddleError::NonFinite("Hessian-vector product"));
        }
        for row in 0..dof {
            block[(row, column)] = product[row] / masses.sqrt_at(row);
        }
    }
    Ok(Products { block, differences })
}

fn default_step(path: &LinebPath<impl Sized>) -> Result<f64, SaddleError> {
    let length = cartesian_length(path);
    if length <= 0.0 || !length.is_finite() {
        return Err(SaddleError::Invalid(
            "the tunneling path has no Cartesian length, so a Hessian difference has no step"
                .into(),
        ));
    }
    Ok(length * OUR_STEP)
}

fn cartesian_length(path: &LinebPath<impl Sized>) -> f64 {
    let mut length = 0.0;
    for j in 1..path.cartesian.nrows() {
        let chord = &path.cartesian.row(j) - &path.cartesian.row(j - 1);
        length += l2(chord.view());
    }
    length
}

/// The directions in which the action of the ring is flat. `block` applies the
/// second derivatives by one replica, with those of its two springs.
fn gauge_modes(
    beads: &Array2<f64>,
    masses: &Masses,
    kappa: f64,
    block: impl Fn(usize, &ArrayView1<f64>) -> Array1<f64>,
    noise: &Uneven,
    holder: Holder,
) -> Result<(Vec<Array1<f64>>, Shape), SaddleError> {
    let mut shape = Shape::Bent;
    if masses.atoms.is_some() {
        let ring: Vec<_> = beads.rows().into_iter().map(|q| q.to_owned()).collect();
        let (count, dof) = beads.dim();
        let stiffness = |v: &Array1<f64>| {
            let node = |bead: usize| v.slice(s![bead * dof..(bead + 1) * dof]);
            let mut out = Array1::zeros(v.len());
            for bead in 0..count {
                let near = &node((bead + count - 1) % count) + &node((bead + 1) % count);
                out.slice_mut(s![bead * dof..(bead + 1) * dof])
                    .assign(&(block(bead, &node(bead)) - near * kappa));
            }
            out
        };
        let motion = RigidMotion::Molecule(masses.metric().clone());
        let noise = |v: &Array1<f64>| noise.noise_along(v, count);
        shape = motion.shape(&ring, stiffness, noise, holder)?;
    }
    Ok((flat_directions(beads, masses, shape)?, shape))
}

/// The same for a ring whose atoms lie as `shape` says.
fn flat_directions(
    beads: &Array2<f64>,
    masses: &Masses,
    shape: Shape,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let mut modes = vec![velocity_mode(beads)?];
    modes.extend(rigid_directions(beads, masses, shape)?);
    Ok(orthonormalize(modes))
}

/// The directions in which the whole ring moves rigidly.
fn rigid_directions(
    beads: &Array2<f64>,
    masses: &Masses,
    shape: Shape,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    if masses.atoms.is_none() {
        return Ok(Vec::new());
    }
    let ring: Vec<_> = beads.rows().into_iter().map(|q| q.to_owned()).collect();
    let motion = RigidMotion::Molecule(masses.metric().clone());
    let orbit = motion.orbit_as(&ring, shape)?;
    let directions = orbit.directions.columns().into_iter();
    Ok(directions.map(|q| q.to_owned()).collect())
}

fn velocity_mode(beads: &Array2<f64>) -> Result<Array1<f64>, SaddleError> {
    let count = beads.nrows();
    let dof = beads.ncols();
    let mut mode = Array1::zeros(count * dof);
    for bead in 0..count {
        let previous = if bead == 0 { count - 1 } else { bead - 1 };
        for coordinate in 0..dof {
            mode[bead * dof + coordinate] =
                beads[(bead, coordinate)] - beads[(previous, coordinate)];
        }
    }
    let norm = l2(mode.view());
    if norm <= 0.0 || norm.is_nan() {
        return Err(SaddleError::Invalid(
            "the replicas do not move, so the permutation mode is undefined".into(),
        ));
    }
    mode /= norm;
    Ok(mode)
}

const GAUGE_RANK_TOL: f64 = 1e-10;

fn orthonormalize(modes: Vec<Array1<f64>>) -> Vec<Array1<f64>> {
    let mut kept: Vec<Array1<f64>> = Vec::new();
    for mut mode in modes {
        let initial = l2(mode.view());
        if !(initial > 0.0 && initial.is_finite()) {
            continue;
        }
        for _ in 0..2 {
            for earlier in &kept {
                let coeff = earlier.dot(&mode);
                mode.scaled_add(-coeff, earlier);
            }
        }
        let norm = l2(mode.view());
        if norm > GAUGE_RANK_TOL * initial && norm.is_finite() {
            mode /= norm;
            kept.push(mode);
        }
    }
    kept
}

fn project(vector: &mut Array1<f64>, directions: &[Array1<f64>]) {
    for direction in directions {
        let coeff = direction.dot(vector);
        vector.scaled_add(-coeff, direction);
    }
}

struct FluctuationSpectrum {
    log_abs_det: f64,
    negative_modes: usize,
}

fn summarize_spectrum<'a>(
    values: impl Iterator<Item = &'a f64>,
) -> Result<FluctuationSpectrum, SaddleError> {
    let mut log_abs_det = 0.0;
    let mut negative_modes = 0;
    for &value in values {
        if value == 0.0 || !value.is_finite() {
            return Err(SaddleError::Invalid(
                "a kept ring-polymer eigenvalue vanishes or is nonfinite".into(),
            ));
        }
        log_abs_det += rgsafemath_core::ln_certified(value.abs());
        negative_modes += usize::from(value < 0.);
    }
    if !log_abs_det.is_finite() {
        return Err(SaddleError::NonFinite("fluctuation determinant"));
    }
    Ok(FluctuationSpectrum {
        log_abs_det,
        negative_modes,
    })
}

/// `Σ ln|λ|` of `apply` on the complement of the orthonormal `gauges`.
///
/// The spectrum is that of `Π A Π + G Gᵀ`, `Π = I − G Gᵀ`: the operator
/// on the complement, plus a unit eigenvalue on each gauge mode, which
/// adds nothing to the sum. `A` is measured in units of `scale`, so that this
/// one is neither lost next to its eigenvalues nor hides them.
fn deflated_log_abs_det(
    length: usize,
    gauges: &[Array1<f64>],
    scale: f64,
    apply: impl Fn(ArrayView1<f64>) -> Array1<f64>,
) -> Result<FluctuationSpectrum, SaddleError> {
    if gauges.len() >= length {
        return Err(SaddleError::Invalid(
            "the fluctuation space is empty".into(),
        ));
    }
    let values = lanczos_spectrum(
        |vector: ArrayView1<f64>| {
            let mut kept = vector.to_owned();
            project(&mut kept, gauges);
            let mut out = apply(kept.view()) / scale;
            project(&mut out, gauges);
            for gauge in gauges {
                out.scaled_add(gauge.dot(&vector), gauge);
            }
            out
        },
        length,
    )?;
    let mut spectrum = summarize_spectrum(values.iter())?;
    spectrum.log_abs_det += (length - gauges.len()) as f64 * rgsafemath_core::ln_certified(scale);
    Ok(spectrum)
}

/// Cartesian energy Hessian from central gradient differences at one image.
/// Each column uses two gradients in an ordered batch, separated by twice
/// `step` in the surface's length units. The returned matrix precedes mass
/// weighting and symmetrization.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub fn cartesian_image_hessian<S: PointSurface>(
    surface: &S,
    cartesian: ArrayView1<f64>,
    step: f64,
) -> Result<Array2<f64>, SaddleError> {
    if cartesian.is_empty() {
        return Err(SaddleError::Invalid("a nonempty image is required".into()));
    }
    check_difference(cartesian.iter(), step, 1)?;
    let dof = cartesian.len();
    let mut displacements = Array2::from_shape_fn((2 * dof, dof), |(_, j)| cartesian[j]);
    for column in 0..dof {
        displacements[(2 * column, column)] += step;
        displacements[(2 * column + 1, column)] -= step;
    }
    let samples = checked::eval_batch(surface, displacements.view())?;
    let mut hessian = Array2::zeros((dof, dof));
    for (column, pair) in samples.as_chunks::<2>().0.iter().enumerate() {
        for row in 0..dof {
            hessian[(row, column)] = (pair[0].1[row] - pair[1].1[row]) / (2.0 * step);
        }
    }
    if hessian.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Cartesian image Hessian"));
    }
    Ok(hessian)
}

/// The mass-weighted Hessian and what is not symmetric in it.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn weighted_halves(hessian: &Array2<f64>, masses: &Masses) -> Result<Halves, SaddleError> {
    let dof = masses.dof();
    if hessian.dim() != (dof, dof) {
        return Err(SaddleError::Shape(
            "Cartesian Hessian dimensions must match the geometry".into(),
        ));
    }
    if hessian.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Cartesian image Hessian"));
    }
    let mut weighted_hessian = Array2::zeros((dof, dof));
    let mut uneven = Array2::zeros((dof, dof));
    for row in 0..dof {
        for column in 0..dof {
            let symmetric = 0.5 * (hessian[(row, column)] + hessian[(column, row)]);
            let skew = 0.5 * (hessian[(row, column)] - hessian[(column, row)]);
            let mass = masses.sqrt_at(row) * masses.sqrt_at(column);
            weighted_hessian[(row, column)] = symmetric / mass;
            uneven[(row, column)] = skew / mass;
        }
    }
    Ok((weighted_hessian, uneven))
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn interpolated_blocks(
    hessians: &[Array2<f64>],
    knots: &[f64],
    parameters: &[f64],
    dof: usize,
    kappa: f64,
) -> Result<Vec<Array2<f64>>, SaddleError> {
    let mut elements = Vec::with_capacity(dof * dof);
    for row in 0..dof {
        for column in 0..dof {
            let values: Vec<f64> = hessians
                .iter()
                .map(|hessian| hessian[(row, column)])
                .collect();
            elements.push(Spline::new(knots, &values));
        }
    }
    Ok(parameters
        .iter()
        .map(|&lambda| {
            let mut block =
                Array2::from_shape_fn((dof, dof), |(r, c)| elements[r * dof + c].value(lambda));
            block.diag_mut().mapv_inplace(|value| value + 2. * kappa);
            block
        })
        .collect())
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn dense_ring(blocks: &[Array2<f64>], kappa: f64) -> Array2<f64> {
    let count = blocks.len();
    let dof = blocks[0].nrows();
    let mut ring = Array2::zeros((count * dof, count * dof));
    for (i, block) in blocks.iter().enumerate() {
        let start = i * dof;
        ring.slice_mut(s![start..start + dof, start..start + dof])
            .assign(block);
        for neighbour in [(i + 1) % count, (i + count - 1) % count] {
            for r in 0..dof {
                ring[(start + r, neighbour * dof + r)] -= kappa;
            }
        }
    }
    ring
}

#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn ring_spectrum(
    blocks: &[Array2<f64>],
    kappa: f64,
    gauges: Vec<Array1<f64>>,
    force: &Array2<f64>,
) -> Result<(FluctuationSpectrum, Option<f64>), SaddleError> {
    // In units of the spring, the unit vectors of the gauges and the blocks
    // have the same size for every unit of time.
    let kept = blocks.len() * blocks[0].nrows() - gauges.len();
    let blocks: Vec<_> = blocks.iter().map(|block| block / kappa).collect();
    let (mut spectrum, response) = match bordered_ring(&blocks, 1.0, &gauges, force)? {
        Some((spectrum, response)) => (spectrum, Some(response)),
        None => {
            let order = blocks.len() * blocks[0].nrows();
            check_memory(blocks.len(), 2 * order, order)?;
            let response = held_response(|bead| blocks[bead].clone(), &gauges, force);
            let spectrum = projected_log_abs_det(dense_ring(&blocks, 1.0), gauges)?;
            (spectrum, response)
        }
    };
    spectrum.log_abs_det += kept as f64 * rgsafemath_core::ln_certified(kappa);
    Ok((spectrum, response))
}

/// For orthonormal gauge columns G, the bordered Hessian [A G; Gᵀ 0]
/// has the projected log absolute determinant and one extra positive and
/// negative eigenvalue per gauge. Eliminate each bead except the last one;
/// keeping that bead and the gauges in the border closes the periodic chain.
/// A poorly conditioned block requests the full symmetric projection.
///
/// The second result is `f · x` of [`held_response`], from the same elimination.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn bordered_ring(
    blocks: &[Array2<f64>],
    kappa: f64,
    gauges: &[Array1<f64>],
    force: &Array2<f64>,
) -> Result<Option<(FluctuationSpectrum, f64)>, SaddleError> {
    let last = blocks.len() - 1;
    let dof = blocks[0].nrows();
    let width = dof + gauges.len();
    let mut border = Array2::zeros((width, width));
    border.slice_mut(s![..dof, ..dof]).assign(&blocks[last]);
    for (g, gauge) in gauges.iter().enumerate() {
        for i in 0..dof {
            let value = gauge[last * dof + i];
            border[(i, dof + g)] = value;
            border[(dof + g, i)] = value;
        }
    }
    let mut update = Array2::<f64>::zeros((dof, dof));
    let mut coupling = Array2::<f64>::zeros((dof, width));
    let mut carried = Array1::<f64>::zeros(dof);
    let mut held = Array1::<f64>::zeros(width);
    held.slice_mut(s![..dof]).assign(&force.row(last));
    let mut response = 0.0;
    let mut result = FluctuationSpectrum {
        log_abs_det: 0.,
        negative_modes: 0,
    };
    for (i, block) in blocks[..last].iter().enumerate() {
        let pivot = block - &update;
        for (g, gauge) in gauges.iter().enumerate() {
            for r in 0..dof {
                coupling[(r, dof + g)] += gauge[i * dof + r];
            }
        }
        // The two spring links both reach the anchor when there are two beads.
        for linked in [i == 0, i + 1 == last] {
            if linked {
                for r in 0..dof {
                    coupling[(r, r)] -= kappa;
                }
            }
        }
        let (values, vectors) = crate::eigensolve::exact_eigh(pivot.view())?;
        let scale = values
            .iter()
            .chain(coupling.iter())
            .fold(kappa, |a, &b| a.max(b.abs()));
        if values
            .iter()
            .any(|&value| value.abs() <= f64::EPSILON.sqrt() * scale)
        {
            return Ok(None);
        }
        let contribution = summarize_spectrum(values.iter())?;
        result.log_abs_det += contribution.log_abs_det;
        result.negative_modes += contribution.negative_modes;
        let mut scaled = vectors.clone();
        for (mut column, &value) in scaled.columns_mut().into_iter().zip(&values) {
            column /= value;
        }
        let inverse = scaled.dot(&vectors.t());
        let solved = inverse.dot(&coupling);
        border -= &coupling.t().dot(&solved);
        let source = &force.row(i) + &carried;
        let moved = inverse.dot(&source);
        response += source.dot(&moved);
        held -= &coupling.t().dot(&moved);
        carried = moved * kappa;
        coupling = solved * kappa;
        update = inverse * (kappa * kappa);
    }
    let (values, vectors) = crate::eigensolve::exact_eigh(border.view())?;
    let largest = values.iter().fold(0.0_f64, |scale, &x| scale.max(x.abs()));
    if values
        .iter()
        .any(|&x| x.abs() <= f64::EPSILON * (width as f64) * largest)
    {
        return Ok(None);
    }
    let along = vectors.t().dot(&held);
    response += along
        .iter()
        .zip(&values)
        .map(|(a, value)| a * a / value)
        .sum::<f64>();
    let tail = summarize_spectrum(values.iter())?;
    result.log_abs_det += tail.log_abs_det;
    let Some(negative) = (result.negative_modes + tail.negative_modes).checked_sub(gauges.len())
    else {
        return Ok(None);
    };
    result.negative_modes = negative;
    // The bordered determinant also contains det(GᵀG). Its correction makes
    // the result invariant to the scale and mutual overlap of the gauge columns.
    if !gauges.is_empty() {
        let gram = Array2::from_shape_fn((gauges.len(), gauges.len()), |(i, j)| {
            gauges[i].dot(&gauges[j])
        });
        let (metric, _) = crate::eigensolve::exact_eigh(gram.view())?;
        let largest = metric.iter().copied().fold(0.0_f64, f64::max);
        if metric
            .iter()
            .any(|&value| value <= f64::EPSILON.sqrt() * largest)
        {
            return Ok(None);
        }
        result.log_abs_det -= metric
            .iter()
            .map(|v| rgsafemath_core::ln_certified(*v))
            .sum::<f64>();
    }
    Ok(Some((result, response)))
}

/// Log absolute determinant of the symmetric ring Hessian restricted to
/// the orthogonal complement of the gauge modes. Each Householder similarity
/// moves one gauge onto a coordinate axis. The trailing principal block is
/// the Hessian on the retained space, including any unstable directions.
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
fn projected_log_abs_det(
    mut ring: Array2<f64>,
    mut gauges: Vec<Array1<f64>>,
) -> Result<FluctuationSpectrum, SaddleError> {
    let removed = gauges.len();
    if removed >= ring.nrows() {
        return Err(SaddleError::Invalid(
            "the fluctuation space is empty".into(),
        ));
    }
    for axis in 0..removed {
        let mut reflector = gauges[axis].slice(s![axis..]).to_owned();
        let norm = l2(reflector.view());
        if !(norm.is_finite() && norm > 0.) {
            return Err(SaddleError::Invalid(
                "dependent fluctuation gauge modes".into(),
            ));
        }
        reflector[0] += norm.copysign(reflector[0]);
        reflector /= l2(reflector.view());

        for gauge in &mut gauges[axis + 1..] {
            let mut tail = gauge.slice_mut(s![axis..]);
            let projection = reflector.dot(&tail);
            tail.scaled_add(-2. * projection, &reflector);
        }
        // For H = I - 2vvᵀ, HAH = A - vwᵀ - wvᵀ,
        // where w = 2(Av - (vᵀAv)v).
        let mut block = ring.slice_mut(s![axis.., axis..]);
        let mut w = block.dot(&reflector);
        let along = reflector.dot(&w);
        w.scaled_add(-along, &reflector);
        w *= 2.;
        for (i, mut row) in block.outer_iter_mut().enumerate() {
            row.scaled_add(-reflector[i], &w);
            row.scaled_add(-w[i], &reflector);
        }
    }
    let kept = ring.slice(s![removed.., removed..]);
    #[cfg(feature = "faer")]
    let values = {
        let n = kept.nrows();
        let matrix = faer::Mat::from_fn(n, n, |i, j| 0.5 * (kept[(i, j)] + kept[(j, i)]));
        matrix
            .self_adjoint_eigenvalues(faer::Side::Lower)
            .map_err(|_| SaddleError::Solver("ring Hessian eigensolver did not converge".into()))?
    };
    #[cfg(not(feature = "faer"))]
    let values = exact_eigh(kept)?.0;
    summarize_spectrum(values.iter())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replicas_short_of_a_stiff_vibration_miss_what_a_harmonic_ring_does() {
        // `ln 2 sinh(P asinh(x / P))` against `ln 2 sinh(x)`, far from a turn down.
        let (half, missing) = (40.0_f64, |count: f64| 40.0 - count * (40.0 / count).asinh());
        for count in [16, 17] {
            let value = (2.0 * half / count as f64).powi(2);
            let hessians = vec![ndarray::array![[value, 0.0], [0.0, -0.1]]; count];
            let right = missing(count as f64);
            let fewer = (count % 2 == 0).then(|| right - missing(count as f64 / 2.0));
            let (told, alone) = replica_error(&hessians, fewer, 0.0).unwrap();
            assert!((told - right).abs() < 1e-9, "{told} {right}");
            assert_eq!(alone, count % 2 == 1);
            let third = fewer.map_or(0.0, |change| change.abs() / 3.0);
            assert!(third < 0.9 * right);
        }
    }

    #[test]
    fn a_relaxed_ring_is_less_certain_only_beyond_its_replicas() {
        let band = Some((1.9, 0.3));
        assert!(is_less_certain((2.1, 0.3), band));
        // Worse by the replicas alone, and better as a whole.
        assert!(!is_less_certain((2.1, 0.6), band));
        assert!(!is_less_certain((1.7, 0.05), band));
        // Small errors, and a band whose own error does not hold.
        assert!(!is_less_certain((1.09, 1.0), Some((1.01, 1.0))));
        assert!(!is_less_certain((2.1, 0.3), None));
    }

    #[test]
    fn the_shift_by_noise_is_the_second_order_of_the_determinant() {
        let (count, dof) = (6, 3);
        let kappa = 1.0;
        let hessian = |bead: usize| {
            let at = bead.min(count - bead) as f64;
            ndarray::array![
                [-0.3, 0.1, 0.0],
                [0.1, 0.1 + 0.02 * at, -0.1],
                [0.0, -0.1, 1.9]
            ]
        };
        let hessians: Vec<_> = (0..count).map(hessian).collect();
        let uneven = |i: usize| {
            let at = 0.02 * (i as f64 + 1.0);
            ndarray::array![[0.0, at, -0.03], [-at, 0.0, 0.05], [0.03, -0.05, 0.0]]
        };
        let own = Uneven::at_each((0..=count / 2).map(uneven).collect());
        let knots = [0.0, 1.0, 2.5, 3.0];
        let places: Vec<_> = (0..count).map(|b| b.min(count - b) as f64).collect();
        let along = Uneven::at_each((0..4).map(uneven).collect()).along(&knots, &places);
        let wide = |of: Uneven| Uneven {
            wide: Some(Wide {
                uneven: uneven(5),
                middle: 2,
                part: 1.0 / 3.0,
            }),
            ..of
        };
        let own_and_wide = wide(Uneven::at_each((0..=count / 2).map(uneven).collect()));
        let along_and_wide =
            wide(Uneven::at_each((0..4).map(uneven).collect()).along(&knots, &places));

        let chain_links = links(&hessians);
        let chain = CyclicChain::new(&chain_links, None, None).unwrap();
        let widths = chain.inverse_diagonal_blocks().unwrap();
        let blocks: Vec<_> = hessians
            .iter()
            .map(|h| h + 2.0 * Array2::eye(dof))
            .collect();
        let whole = dense_ring(&blocks, kappa);
        let inverse = chain.solve(Array2::eye(count * dof).view()).unwrap().values;
        assert!(
            (whole.dot(&inverse) - Array2::<f64>::eye(count * dof))
                .pow2()
                .sum()
                < 1e-20
        );

        let (all, directions) = crate::exact_eigh(inverse.view()).unwrap();
        let mut order: Vec<_> = (0..all.len()).collect();
        order.sort_by(|a, b| all[*b].abs().total_cmp(&all[*a].abs()));
        let of = |place: usize| (all[order[place]], directions.column(order[place]));

        for noise in [own, along, own_and_wide, along_and_wide] {
            // One entry of one measured Hessian after the other.
            let (mut mean, mut square, mut shared) = (0.0, 0.0, 0.0);
            let (mut own, mut coupled) = ([0.0; 2], [0.0; 2]);
            for (source, power) in noise.powers(&noise.matrices).iter().enumerate() {
                for i in 0..dof {
                    for j in 0..=i {
                        let mut entry = Array2::<f64>::zeros(whole.dim());
                        for bead in 0..count {
                            for (_, part) in noise.parts_of(bead, count).filter(|p| p.0 == source) {
                                entry[(bead * dof + i, bead * dof + j)] += part;
                                if i != j {
                                    entry[(bead * dof + j, bead * dof + i)] += part;
                                }
                            }
                        }
                        let variance = power[(i, j)] * if i == j { 2.0 } else { 1.0 };
                        let once = inverse.dot(&entry);
                        mean += 0.25 * variance * once.dot(&once).diag().sum();
                        square += 0.25 * variance * once.diag().sum().powi(2);
                        let [(width, softest), (next, second)] = [of(0), of(1)];
                        for (place, (width, along)) in [of(0), of(1)].into_iter().enumerate() {
                            let force = entry.dot(&along);
                            own[place] += variance * (force.dot(&along) * width).powi(2);
                            coupled[place] += variance * width * force.dot(&inverse.dot(&force));
                        }
                        shared +=
                            variance * width * next * entry.dot(&softest).dot(&second).powi(2);
                    }
                }
            }
            let (shift, soft) = noise.shift(&chain, &widths).unwrap();
            assert!((shift - mean).abs() < 1e-12, "{shift} {mean}");
            assert!((noise.noise(&widths) - square.sqrt()).abs() < 1e-12);
            for (soft, own) in soft.iter().zip(own) {
                assert!((soft.noise - own.sqrt()).abs() < 1e-5);
            }
            // The second direction leaves what it shares with the first to that.
            assert!((soft[0].coupling - (coupled[0] - own[0])).abs() < 1e-5);
            assert!((soft[1].coupling - (coupled[1] - own[1] - shared)).abs() < 1e-5);
            assert!(shared.abs() > 1e-4, "{shared}");
        }
        let mut faint = Uneven::at_each((0..=count / 2).map(uneven).collect());
        faint.scale(1e-3);
        assert_eq!(faint.shift(&chain, &widths).unwrap().0, 0.0);
    }

    #[test]
    fn a_torque_by_noise_at_a_small_force_hides_no_noise_at_the_other_end() {
        let position = ndarray::array![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        // Two atoms with a bond along x that pulls by `force`, and noise across it that
        // no shift of both shows.
        let hessian = |force: f64, noise: f64| {
            let pair = [1.0, 0.5 * force + noise, 0.5 * force];
            Array2::from_shape_fn((6, 6), |(i, j)| {
                let sign = if i / 3 == j / 3 { 1.0 } else { -1.0 };
                sign * pair[i % 3] * f64::from(u8::from(i % 3 == j % 3))
            })
        };
        let gradient =
            |force: f64, across: f64| ndarray::array![-force, -across, 0.0, force, across, 0.0];
        let masses = Masses::molecule(&[1.0, 1.0]).unwrap();
        let seen = |noise: f64, far: f64, near: f64| {
            let mut measured = Measured::at_each([hessian(0.5, noise), hessian(1e-3, noise)]);
            measured.look_for_noise(&masses);
            let (one, two) = (gradient(0.5, far), gradient(1e-3, near));
            let ends = [
                (0, position.view(), one.view()),
                (1, position.view(), two.view()),
            ];
            measured.look_for_noise_in_turns(&masses, &ends);
            let size = |seen: &Array2<f64>| seen.pow2().sum().sqrt();
            measured.uneven.seen.iter().map(size).collect::<Vec<_>>()
        };
        let by_noise = seen(0.01, 0.0, 1e-4);
        assert!(by_noise.iter().all(|seen| *seen > 0.01), "{by_noise:?}");
        assert!(seen(0.0, 0.0, 1e-4).iter().all(|seen| *seen < 1e-3));
        assert_eq!(seen(0.01, 0.05, 0.0), [0.0; 2]);
    }

    /// Two atoms in a field of the fourth power, which pulls more the further out
    /// they are.
    #[cfg(feature = "lineb-interpolated-hessian")]
    struct Outside;

    #[cfg(feature = "lineb-interpolated-hessian")]
    impl PointSurface for Outside {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (bond, sum) = (x[3] - x[0] - 2.0, x[0] + x[3]);
            let mut gradient = Array1::zeros(6);
            gradient[0] = sum.powi(3) - bond;
            gradient[3] = sum.powi(3) + bond;
            Ok((0.5 * bond * bond + 0.25 * sum.powi(4), gradient))
        }
    }

    #[cfg(feature = "lineb-interpolated-hessian")]
    #[test]
    fn interpolated_hessians_have_the_noise_of_the_measured_ones() {
        let masses = Masses::molecule(&[1.0, 1.0]).unwrap();
        let places = Array2::from_shape_fn((10, 6), |(i, k)| match k {
            0 => 0.1 * i as f64 - 1.0,
            3 => 0.1 * i as f64 + 1.0,
            _ => 0.0,
        });
        let step = Step {
            length: 1e-3,
            ours: false,
        };
        let seen = |places: &Array2<f64>, most: usize| {
            let measured = hessians_along(&Outside, &masses, places, step, most).unwrap();
            let size = |seen: &Array2<f64>| seen.pow2().sum().sqrt();
            measured.uneven.seen.iter().map(size).collect::<Vec<_>>()
        };
        let along = seen(&places, 4);
        let measured = seen(&places.select(Axis(0), &[0, 3, 6, 9]), 4);
        assert_eq!(along, measured);
        assert!(measured[3] > 2.0 * measured[2] && measured[2] > 2.0 * measured[1]);
    }

    #[test]
    fn a_direction_that_noise_can_turn_down_has_no_stiffness_of_its_own() {
        let of = |noise: f64| Soft {
            noise,
            coupling: 0.0,
        };
        let (seen, hidden) = (of(0.3), of(0.35));
        assert!(!seen.is_hidden() && hidden.is_hidden());
        assert!(seen.error() < 0.5 && hidden.error() == SOFTEST);
        assert!(seen.own() > 0.02 && hidden.own() == 0.0);
        // A stiffness far below the noise can also be far above the measured one.
        assert!(of(20.0).error() > SOFTEST);
    }

    #[test]
    fn the_steps_to_the_orbit_go_on_as_the_first_two_do() {
        let error = |way: Option<Way>, noise: f64| {
            Left {
                response: 0.0,
                way,
                replicas: Some(0.01),
                vibrations_alone: false,
                noise: Some(noise),
                noise_seen: None,
                shift: Some(0.0),
                step: Some(0.0),
                long_step: false,
                hidden: false,
            }
            .error(-0.02)
            .unwrap()
        };
        let near = |first: f64, second: f64, noise: f64| {
            let action = 0.03;
            let way = Way::Near {
                first,
                second,
                action,
            };
            error(Some(way), noise) - first
        };
        let close = |found: f64, right: f64| assert!((found - right).abs() < 1e-12, "{found}");
        close(error(None, 0.1), 0.13);
        assert_eq!(error(Some(Way::Far), 0.1), f64::INFINITY);
        // The second step counts once up to half of the first, and then all that
        // would follow it.
        close(near(0.4, 0.1, 0.0), 0.16);
        close(near(0.4, 0.3, 0.0), 0.96);
        assert_eq!(near(0.4, 0.4, 0.0), f64::INFINITY);
        // Below the rest of the error it does not tell how the steps go on.
        close(near(0.04, 0.05, 0.0), 0.11);
        close(near(0.3, 0.4, 0.5), 0.96);
    }

    #[test]
    fn a_shift_that_hides_no_direction_is_always_taken_out() {
        let taken = |shift: f64, noise: f64| {
            Left {
                response: 0.0,
                way: None,
                replicas: None,
                vibrations_alone: false,
                noise: Some(noise),
                noise_seen: None,
                shift: Some(shift),
                step: None,
                long_step: false,
                hidden: false,
            }
            .taken()
        };
        // Many small changes in a large molecule, and one large one.
        assert_eq!(taken(0.2, 0.1), 0.2);
        assert_eq!(taken(0.9, 1.0), 0.9);
        assert_eq!(taken(0.9, 0.8), 0.0);
    }

    #[test]
    fn cyclic_schur_complements_match_the_signed_dense_projection() {
        let blocks = vec![
            ndarray::array![[0., 1.], [1., 0.]],
            ndarray::array![[4., -0.3], [-0.3, 2.]],
            ndarray::array![[-2., 0.4], [0.4, 3.]],
            ndarray::array![[2., 0.7], [0.7, 1.]],
        ];
        let gauges = orthonormalize(vec![
            ndarray::array![2., 0., 1., 3., -1., 1., 0., 2.],
            ndarray::array![1., 2., -2., 0., 1., 1., 2., 0.],
        ]);
        let dense = projected_log_abs_det(dense_ring(&blocks, 0.5), gauges.clone()).unwrap();
        let force = ndarray::array![[1., -2.], [0.5, 3.], [2., 0.], [-1., 1.]];
        let (schur, response) = bordered_ring(&blocks, 0.5, &gauges, &force)
            .unwrap()
            .unwrap();
        let scaled = |bead: usize| &blocks[bead] / 0.5;
        let chain = held_response(scaled, &gauges, &(&force / 0.5)).unwrap();
        assert!((response - 0.5 * chain).abs() < 1e-10 * chain.abs());
        assert_eq!(schur.negative_modes, dense.negative_modes);
        assert!((schur.log_abs_det - dense.log_abs_det).abs() < 1e-11);
    }

    #[test]
    fn rescaling_and_mixing_gauges_preserves_the_border_determinant() {
        let blocks = vec![
            ndarray::array![[2.]],
            ndarray::array![[4.]],
            ndarray::array![[1.]],
            ndarray::array![[-2.]],
        ];
        let gauges = vec![
            ndarray::array![1., 2., 0., 0.],
            ndarray::array![2., 1., 3., 1.],
        ];
        let dense = projected_log_abs_det(dense_ring(&blocks, 0.4), gauges.clone()).unwrap();
        let force = Array2::zeros((4, 1));
        let (schur, _) = bordered_ring(&blocks, 0.4, &gauges, &force)
            .unwrap()
            .unwrap();
        assert_eq!(schur.negative_modes, dense.negative_modes);
        assert!((schur.log_abs_det - dense.log_abs_det).abs() < 1e-11);
    }

    #[test]
    fn singular_bead_pivot_uses_the_full_projected_operator() {
        let blocks = vec![
            ndarray::array![[0.]],
            ndarray::array![[2.]],
            ndarray::array![[3.]],
        ];
        let gauges = orthonormalize(vec![ndarray::array![1., 2., 2.]]);
        let force = ndarray::array![[1.], [-2.], [0.5]];
        assert!(
            bordered_ring(&blocks, 1., &gauges, &force)
                .unwrap()
                .is_none()
        );
        let dense = projected_log_abs_det(dense_ring(&blocks, 1.), gauges.clone()).unwrap();
        let (measured, _) = ring_spectrum(&blocks, 1., gauges, &force).unwrap();
        assert_eq!(measured.negative_modes, dense.negative_modes);
        assert_eq!(measured.log_abs_det, dense.log_abs_det);
    }

    #[test]
    fn dense_projection_removes_gauges_coupled_to_an_indefinite_block() {
        let basis = ndarray::array![
            [1., 1., 1., 1.],
            [1., -1., 1., -1.],
            [1., 1., -1., -1.],
            [1., -1., -1., 1.]
        ] * 0.5;
        let blocks = ndarray::array![
            [2., 3., 0.6, 0.7],
            [3., 4., -1., 0.],
            [0.6, -1., -3., 0.5],
            [0.7, 0., 0.5, 2.]
        ];
        let matrix = basis.dot(&blocks).dot(&basis.t());
        let gauges = vec![basis.column(0).to_owned(), basis.column(1).to_owned()];
        let value = projected_log_abs_det(matrix, gauges).unwrap();
        // The retained 2x2 block has determinant -6.25.
        assert_eq!(value.negative_modes, 1);
        assert!((value.log_abs_det - 6.25_f64.ln()).abs() < 64. * f64::EPSILON);
    }

    /// A free ring's spring Hessian has eigenvalues
    /// `4 κ sin²(π k / P)` on each coordinate. Removing the constant
    /// mode leaves `Π = κ^{P−1} P²`.
    #[test]
    fn spring_log_det_matches_the_sine_product() {
        let beads = 8;
        let dof = 1;
        let kappa = 2.5;
        let apply = |vector: ArrayView1<f64>| {
            let mut out = Array1::zeros(vector.len());
            for bead in 0..beads {
                let previous = if bead == 0 { beads - 1 } else { bead - 1 };
                let next = if bead + 1 == beads { 0 } else { bead + 1 };
                out[bead] = kappa * (2.0 * vector[bead] - vector[previous] - vector[next]);
            }
            out
        };
        let mut constant = Array1::zeros(beads * dof);
        constant.fill(1.0);
        constant /= l2(constant.view());
        let log_det = deflated_log_abs_det(beads, &[constant], kappa, apply)
            .unwrap()
            .log_abs_det;
        let expected = (beads - 1) as f64 * kappa.ln() + 2.0 * (beads as f64).ln();
        // Relative to the expected log-determinant.
        let scale = expected.abs();
        assert!(
            (log_det - expected).abs() <= scale * f64::EPSILON * (beads as f64).powi(2),
            "{log_det} vs {expected}"
        );
    }

    #[test]
    fn memory_that_no_machine_has_is_an_error() {
        assert!(check_memory(8, 24, 24).is_ok());
        for rows in [usize::MAX, 1 << 58] {
            let refused = check_memory(8, rows, 8).unwrap_err().to_string();
            assert!(refused.contains("8 beads need"), "{refused}");
        }
        assert!(check_ring(64, 30).is_ok());
        assert!(check_interpolated_ring(64, 30).is_ok());
        for dof in [usize::MAX, 1 << 40] {
            let refused = check_ring(2, dof).unwrap_err().to_string();
            assert!(refused.contains("2 beads need"), "{refused}");
            let refused = check_interpolated_ring(2, dof).unwrap_err().to_string();
            assert!(refused.contains("2 beads need"), "{refused}");
        }
        assert!(check_ring(1, 3).is_err() && check_ring(MAX_BEADS + 1, 3).is_err());
    }

    /// A diagonal operator with distinct entries, larger than the dense
    /// Krylov cutoff of the shared Lanczos. The log-determinant is the
    /// sum of the logs of the entries.
    #[test]
    fn deflated_lanczos_multiplies_distinct_eigenvalues() {
        let n = 128;
        let apply = |vector: ArrayView1<f64>| {
            Array1::from_iter((0..n).map(|index| (index + 1) as f64 * vector[index]))
        };
        let log_det = deflated_log_abs_det(n, &[], 1.0, apply)
            .unwrap()
            .log_abs_det;
        let expected: f64 = (1..=n).map(|k| (k as f64).ln()).sum();
        // Relative to the expected log-determinant.
        let scale = expected.abs();
        assert!(
            (log_det - expected).abs() <= scale * f64::EPSILON * (n as f64).powi(2),
            "{log_det} vs {expected}"
        );
    }
}
