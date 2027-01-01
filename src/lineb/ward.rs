//! Off-stationary rigid-column Hessian completion via molecular Ward identities.
//!
//! For an invariant molecular potential `V(x)` with Cartesian gradient
//! `g = ∇V(x)` and diagonal atomic masses `M`, translation invariance gives
//! `H a = 0` and rotational gradient equivariance gives
//! `H Ω (x - COM) = Ω g`, which is nonzero off the stationary set.
//!
//! In mass-weighted coordinates `W = M^{-1/2} H M^{-1/2}`, the rigid
//! generators `T = M^{1/2} [a, Ω (x - COM)]` and `B = M^{-1/2} [0, Ω g]`
//! satisfy `W T = B`. From the rank-`r` thin SVD `T = U Σ Zᵀ` and orthonormal
//! complement `Q`, the rigid columns `C = W U = B Z Σ⁻¹` come from the
//! gradient alone. Measuring only the `d - r` internal directional derivatives
//! `W Q` along Cartesian-normalized directions `z_j / ‖z_j‖` (`z_j = M^{-1/2} Q_j`)
//! recovers the full symmetric Hessian:
//!
//! `W = Q sym(Qᵀ W Q) Qᵀ + Q (Qᵀ C) Uᵀ + U (Qᵀ C)ᵀ Qᵀ + U sym(Uᵀ C) Uᵀ`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::mass::Masses;
use crate::checked;
use crate::error::SaddleError;
use crate::minmode::PointSurface;

/// A rotation that moves the atoms by less than this part of the largest one
/// counts as internal. Its column from the gradient would have the noise of the
/// forces over that short way, where a bend of the molecule must show its
/// stiffness.
const NEARLY_LINEAR: f64 = 1e-2;

/// Centered finite-difference gradient stencil for directional Hessian columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WardStencil {
    /// Second-order central difference `(g(+h) - g(-h)) / (2 h)`.
    Central,
    /// Fourth-order five-point stencil `D5(h)` at `{h, 2h}` with weights
    /// `[2/3, -1/12] / h`.
    FivePointD5,
    /// Nested sixth-order seven-point stencil `D7(h) = (16 D5(h/2) - D5(h)) / 15`
    /// at `{h/2, h, 2h}` with weights `[64/45, -2/9, 1/180] / h`.
    SevenPointD7,
}

impl WardStencil {
    /// Positive displacement radii in units of the base step `h` and matching
    /// antisymmetric difference weights for `(g(+r h) - g(-r h)) / h`.
    pub fn radii_and_weights(self) -> &'static [(f64, f64)] {
        match self {
            Self::Central => &[(1.0, 0.5)],
            Self::FivePointD5 => &[(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)],
            Self::SevenPointD7 => &[(0.5, 64.0 / 45.0), (1.0, -2.0 / 9.0), (2.0, 1.0 / 180.0)],
        }
    }

    /// The power of the step in the error of the difference.
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    pub(crate) fn order(self) -> i32 {
        match self {
            Self::Central => 2,
            Self::FivePointD5 => 4,
            Self::SevenPointD7 => 6,
        }
    }

    /// Displaced gradient evaluations required per queried direction.
    pub fn evals_per_direction(self) -> usize {
        2 * self.radii_and_weights().len()
    }
}

/// Orthonormal mass-weighted rigid/internal decomposition and Ward columns
/// `C = W U` at one Cartesian geometry.
#[derive(Clone, Debug)]
pub struct WardRigidFrame {
    /// Total Cartesian degrees of freedom `3 N`.
    pub dof: usize,
    /// Certified rigid subspace rank (`3`, `5`, or `6`).
    pub rank: usize,
    /// Orthonormal mass-weighted rigid basis `U`, shape `(dof, rank)`.
    pub u: Array2<f64>,
    /// Orthonormal mass-weighted internal complement `Q`, shape `(dof, dof - rank)`.
    pub q: Array2<f64>,
    /// Kept positive singular values of `T`, descending, length `rank`.
    pub sigma: Vec<f64>,
    /// Exact rigid-column images `C = W U = B Z Σ⁻¹`, shape `(dof, rank)`.
    pub c: Array2<f64>,
    /// Unit Cartesian internal displacement directions `z_j / ‖z_j‖`,
    /// shape `(dof - rank, dof)` where `z_j = M^{-1/2} Q_j`.
    pub unit_cartesian_dirs: Array2<f64>,
    /// Euclidean norms `‖M^{-1/2} Q_j‖_2` for each internal direction `j`.
    pub cartesian_norms: Vec<f64>,
}

/// Rigid rank a caller can fix.
///
/// [`Self::Three`] is the three translations. [`Self::Five`] and [`Self::Six`]
/// are the leading singular directions of the six rigid generators. Any other
/// count is refused by [`TryFrom`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum WardRigidRank {
    /// Three translations.
    Three,
    /// Leading five singular directions of the six generators.
    Five,
    /// Leading six singular directions of the six generators.
    Six,
}

impl WardRigidRank {
    /// `3`, `5`, or `6`.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Three => 3,
            Self::Five => 5,
            Self::Six => 6,
        }
    }
}

impl TryFrom<usize> for WardRigidRank {
    type Error = SaddleError;

    /// Rank `3`, `5`, or `6`.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] when `rank` is not 3, 5, or 6.
    fn try_from(rank: usize) -> Result<Self, SaddleError> {
        match rank {
            3 => Ok(Self::Three),
            5 => Ok(Self::Five),
            6 => Ok(Self::Six),
            _ => Err(SaddleError::Invalid(
                "Ward rigid rank must be 3, 5, or 6".into(),
            )),
        }
    }
}

/// A [`WardRigidFrame`] plus the combination that rebuilds its rigid columns.
///
/// `combination` is `Z Σ^{-1}` from the thin SVD `T = U Σ Zᵀ` of the same
/// generator matrix `T`. It has shape `(n_gen, rank)`. The first three rows
/// are translations along x, y, and z. When `n_gen` is 6, row `3 + a` is the
/// right-handed rotation `e_a × (x − COM)`: the velocity of a positive
/// angular velocity about that axis. [`Self::columns`] applies the
/// combination to another gradient, so the decomposition is not repeated.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WardFixedFrame {
    frame: WardRigidFrame,
    combination: Array2<f64>,
}

impl WardFixedFrame {
    /// Frame for the gradient passed to [`ward_rigid_frame_with_rank`].
    #[must_use]
    pub fn frame(&self) -> &WardRigidFrame {
        &self.frame
    }

    /// Frame by value. The stored combination is dropped.
    #[must_use]
    pub fn into_frame(self) -> WardRigidFrame {
        self.frame
    }

    /// `Z Σ^{-1}`, shape `(n_gen, rank)`, translations first.
    ///
    /// The rotation rows, when present, follow x, y, z and use the
    /// right-handed cross product `e_a × (x − COM)`.
    #[must_use]
    pub fn combination(&self) -> ArrayView2<'_, f64> {
        self.combination.view()
    }

    /// Rigid columns `C = B Z Σ^{-1}` for `gradient`.
    ///
    /// The geometry and the decomposition stay those of [`Self::frame`].
    /// Only the gradient changes. A translation-only frame has `C = 0`.
    /// `gradient` must have [`WardRigidFrame::dof`] entries.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] when `gradient` does not have the
    /// frame's length, or `masses` does not have that length.
    /// Returns [`SaddleError::NonFinite`] when `gradient` is not finite, or
    /// a column is not finite.
    /// Returns [`SaddleError::Invalid`] when the masses are not one isotropic
    /// value per atom.
    pub fn columns(
        &self,
        gradient: ArrayView1<f64>,
        masses: &Masses,
    ) -> Result<Array2<f64>, SaddleError> {
        if gradient.len() != self.frame.dof {
            return Err(SaddleError::Shape(
                "Ward rigid columns require a gradient with the frame length".into(),
            ));
        }
        ward_rigid_columns(self.combination.view(), gradient, masses)
    }
}

/// Which rank rule `rigid_frame` applies.
enum RigidSelection {
    /// [`ward_rigid_frame`], including the nearly-linear reduction.
    Automatic { include_rotations: bool },
    /// A caller-chosen rank. The nearly-linear reduction does not apply.
    Fixed(WardRigidRank),
}

/// Completed Cartesian and mass-weighted Hessians with Ward diagnostics.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WardHessian {
    /// Symmetric Cartesian Hessian `H = M^{1/2} W M^{1/2}`, shape `(dof, dof)`.
    pub cartesian: Array2<f64>,
    /// Symmetric mass-weighted Hessian `W`, shape `(dof, dof)`.
    pub weighted: Array2<f64>,
    /// Certified rigid subspace rank (`3`, `5`, or `6`).
    pub rigid_rank: usize,
    /// Smallest kept singular value `σ_min(T)`.
    pub min_rigid_singular_value: f64,
    /// Maximum entrywise rigid-column residual `max |W U - C|`.
    pub rigid_residual: f64,
    /// Frobenius norm of the skew part of `Uᵀ C`.
    pub rigid_skew: f64,
    /// Frobenius norm of the skew part of `Qᵀ W Q`.
    pub internal_skew: f64,
    /// That skew part in mass-weighted coordinates.
    #[cfg_attr(
        not(any(test, feature = "lineb-interpolated-hessian")),
        allow(dead_code)
    )]
    pub(crate) uneven: Array2<f64>,
}

fn cross_axis(axis: usize, v: [f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -v[2], v[1]],
        1 => [v[2], 0.0, -v[0]],
        _ => [-v[1], v[0], 0.0],
    }
}

/// Householder QR of `a` (`m x n`, `m >= n`) returning `(Q_full (m x m), R (n x n))`.
fn householder_qr_full(a_in: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (m, n) = a_in.dim();
    let mut a = a_in.clone();
    let mut q_full = Array2::<f64>::eye(m);
    let mut v = vec![0.0; m];
    for col in 0..n {
        let len = m - col;
        let mut norm2 = 0.0;
        for i in 0..len {
            let val = a[(col + i, col)];
            v[i] = val;
            norm2 += val * val;
        }
        let norm = norm2.sqrt();
        if norm == 0.0 {
            continue;
        }
        v[0] += norm.copysign(v[0]);
        let v_norm = v[..len].iter().map(|x| x * x).sum::<f64>().sqrt();
        if v_norm == 0.0 {
            continue;
        }
        for val in &mut v[..len] {
            *val /= v_norm;
        }
        // Left-apply H = I - 2 v v^T to a[col..m, col..n].
        for j in col..n {
            let mut dot = 0.0;
            for i in 0..len {
                dot += v[i] * a[(col + i, j)];
            }
            for i in 0..len {
                a[(col + i, j)] -= 2.0 * dot * v[i];
            }
        }
        // Right-apply H = I - 2 v v^T to q_full[0..m, col..m].
        for row in 0..m {
            let mut dot = 0.0;
            for i in 0..len {
                dot += q_full[(row, col + i)] * v[i];
            }
            for i in 0..len {
                q_full[(row, col + i)] -= 2.0 * dot * v[i];
            }
        }
    }
    let mut r = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in i..n {
            r[(i, j)] = a[(i, j)];
        }
    }
    (q_full, r)
}

/// One-sided Jacobi SVD of a small square matrix `r` (`n x n`, `n <= 6`).
///
/// Returns `(u_r, sigma, z)` with `u_r` orthogonal `(n x n)`, `sigma`
/// descending of length `n`, `z` orthogonal `(n x n)`, and `r = u_r diag(sigma) z^T`.
fn small_jacobi_svd(r: &Array2<f64>) -> (Array2<f64>, Vec<f64>, Array2<f64>) {
    let n = r.nrows();
    let mut w = r.clone();
    let mut z = Array2::<f64>::eye(n);

    for _sweep in 0..64 {
        let mut max_cos = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut a_pp = 0.0;
                let mut a_qq = 0.0;
                let mut a_pq = 0.0;
                for i in 0..n {
                    let wp = w[(i, p)];
                    let wq = w[(i, q)];
                    a_pp += wp * wp;
                    a_qq += wq * wq;
                    a_pq += wp * wq;
                }
                let denom = (a_pp * a_qq).sqrt();
                if denom == 0.0 {
                    continue;
                }
                let cos_angle = a_pq.abs() / denom;
                if cos_angle <= 1.0e-15 {
                    continue;
                }
                max_cos = max_cos.max(cos_angle);
                let tau = (a_qq - a_pp) / (2.0 * a_pq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..n {
                    let wp = w[(i, p)];
                    let wq = w[(i, q)];
                    w[(i, p)] = c * wp - s * wq;
                    w[(i, q)] = s * wp + c * wq;
                    let zp = z[(i, p)];
                    let zq = z[(i, q)];
                    z[(i, p)] = c * zp - s * zq;
                    z[(i, q)] = s * zp + c * zq;
                }
            }
        }
        if max_cos <= 1.0e-15 {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n)
        .map(|col| {
            let norm = (0..n)
                .map(|i| w[(i, col)] * w[(i, col)])
                .sum::<f64>()
                .sqrt();
            (norm, col)
        })
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let sigma: Vec<f64> = pairs.iter().map(|&(sv, _)| sv).collect();
    let max_sv = sigma.first().copied().unwrap_or(0.0);
    let nz_tol = f64::EPSILON * (n as f64) * max_sv;

    let mut u_r = Array2::<f64>::zeros((n, n));
    let mut z_sorted = Array2::<f64>::zeros((n, n));
    let mut kept = 0usize;
    for (out_col, &(sv, src_col)) in pairs.iter().enumerate() {
        for i in 0..n {
            z_sorted[(i, out_col)] = z[(i, src_col)];
        }
        if sv > nz_tol {
            for i in 0..n {
                u_r[(i, kept)] = w[(i, src_col)] / sv;
            }
            kept += 1;
        }
    }
    // Complete remaining columns of u_r to an orthonormal basis of R^n via
    // twice-reorthogonalized Gram-Schmidt on standard basis vectors.
    while kept < n {
        let mut best_vec = vec![0.0; n];
        let mut best_norm = -1.0_f64;
        for cand in 0..n {
            let mut vec = vec![0.0; n];
            vec[cand] = 1.0;
            for _ in 0..2 {
                for prev in 0..kept {
                    let dot: f64 = (0..n).map(|i| u_r[(i, prev)] * vec[i]).sum();
                    for i in 0..n {
                        vec[i] -= dot * u_r[(i, prev)];
                    }
                }
            }
            let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > best_norm {
                best_norm = norm;
                best_vec = vec;
            }
        }
        for i in 0..n {
            u_r[(i, kept)] = best_vec[i] / best_norm;
        }
        kept += 1;
    }

    (u_r, sigma, z_sorted)
}

/// Build the mass-weighted rigid/internal SVD frame and exact Ward columns
/// `C = W U` at one Cartesian geometry `(cartesian, gradient)`.
///
/// Set `include_rotations = true` for a free molecule in vacuum (3 translations
/// plus 2 or 3 rotations depending on linearity), or `false` when only
/// translational invariance holds (e.g. a periodic cell or external orienting
/// field). A nearly linear molecule has 2 as well, and the turn about its axis
/// is an internal direction. Refuses rank-deficient or coincident geometries
/// rather than guessing a threshold.
pub fn ward_rigid_frame(
    cartesian: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    masses: &Masses,
    include_rotations: bool,
) -> Result<WardRigidFrame, SaddleError> {
    Ok(rigid_frame(
        cartesian,
        gradient,
        masses,
        RigidSelection::Automatic { include_rotations },
    )?
    .frame)
}

/// Build a Ward frame at a caller-chosen rigid rank.
///
/// [`WardRigidRank::Three`] keeps the three translations and ignores
/// the rotations. [`WardRigidRank::Five`] and [`WardRigidRank::Six`] keep
/// that many leading singular directions of the six generators. The numerical
/// rank is the count of singular values above `ε · 3N · max(σ_max, ‖M^{1/2} x‖)`.
/// The second part is the rounding of the coordinates, so a straight molecule
/// far from the origin has rank 5 too. A chosen rank above that count is
/// refused. The nearly-linear reduction of
/// [`ward_rigid_frame`] does not apply, so a small but numerically nonzero
/// rotation stays when the caller asks for rank 6. That sixth column divides
/// the rotated gradient by that singular value, so a tiny value amplifies
/// gradient noise.
///
/// One atom has three coordinates. [`Masses::molecule`] refuses a single
/// atom, so pass [`Masses::coordinates`] with the three Cartesian masses.
/// Rank 5 or 6 is above those three coordinates and is refused.
///
/// The returned [`WardFixedFrame`] holds `Z Σ^{-1}` and can rebuild `C`
/// for another gradient. The factor has shape `(n_gen, rank)`. Its first
/// three rows are translations along x, y, and z. Rank 3 has `n_gen = 3`.
/// Rank 5 or 6 has `n_gen = 6`, and those next three rows are the
/// right-handed rotations `e_x × (x − COM)`, `e_y × (x − COM)`, and
/// `e_z × (x − COM)`.
///
/// # Errors
///
/// Returns [`SaddleError::Shape`] when the coordinates, gradient, and masses
/// disagree, or their common length is not a positive multiple of 3.
/// Returns [`SaddleError::NonFinite`] when an input or a column is
/// not finite. Returns [`SaddleError::Invalid`] when a mass is not one value
/// per atom, the total mass is not positive, or `rank` exceeds the numerical
/// rank. Returns [`SaddleError::Solver`] when the generator decomposition
/// fails its reconstruction check. The same geometry checks as
/// [`ward_rigid_frame`] still apply.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rginstanton::{Masses, WardRigidRank, ward_rigid_frame_with_rank};
///
/// let masses = Masses::molecule(&[12.0, 1.0, 16.0])?;
/// let x = array![-1.1, 0.0, 0.0, 0.1, 0.4, 0.0, 1.5, 0.0, 0.0];
/// let gradient = array![0.2, -0.1, 0.0, -0.3, 0.4, 0.0, 0.1, -0.3, 0.0];
/// let chosen = ward_rigid_frame_with_rank(
///     x.view(),
///     gradient.view(),
///     &masses,
///     WardRigidRank::Five,
/// )?;
/// assert_eq!(chosen.frame().rank, 5);
/// assert_eq!(chosen.combination().dim(), (6, 5));
/// let translations = ward_rigid_frame_with_rank(
///     x.view(),
///     gradient.view(),
///     &masses,
///     WardRigidRank::Three,
/// )?;
/// assert_eq!(translations.combination().dim(), (3, 3));
/// let rebuilt = chosen.columns(gradient.view(), &masses)?;
/// let gap = chosen
///     .frame()
///     .c
///     .iter()
///     .zip(rebuilt.iter())
///     .map(|(left, right)| (left - right).abs())
///     .fold(0.0_f64, f64::max);
/// assert!(gap == 0.0);
/// # Ok::<(), rginstanton::SaddleError>(())
/// ```
pub fn ward_rigid_frame_with_rank(
    cartesian: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    masses: &Masses,
    rank: WardRigidRank,
) -> Result<WardFixedFrame, SaddleError> {
    rigid_frame(cartesian, gradient, masses, RigidSelection::Fixed(rank))
}

/// Rigid columns `C = B Z Σ^{-1}` from a stored combination and a gradient.
///
/// `combination` has shape `(3, 3)` for translations, `(6, 5)` for five
/// directions, or `(6, 6)` for six. The first three rows are translations
/// along x, y, and z and do not contribute, because `B` is zero there. A
/// shape `(3, 3)` has only those rows and returns a zero matrix. When the
/// combination has six rows, the other three are right-handed rotations
/// about x, y, and z, in that order: row `3 + a` weights `e_a × g`. One atom
/// is described by [`Masses::coordinates`]. A rank
/// above the number of coordinates, such as a combination of rank 5 or 6
/// for a single atom, is refused.
///
/// # Errors
///
/// Returns [`SaddleError::Shape`] when `gradient` and `masses` disagree,
/// when that length is not a positive multiple of 3, or when `combination`
/// is not 3 by 3, 6 by 5, or 6 by 6. Returns
/// [`SaddleError::NonFinite`] when an input or a column is not finite.
/// Returns [`SaddleError::Invalid`] when the masses are not one value per
/// atom, or when `rank` is above the number of coordinates.
///
/// # Examples
///
/// ```
/// use ndarray::{array, Array2};
/// use rginstanton::{Masses, ward_rigid_columns};
///
/// let masses = Masses::coordinates(array![1.0, 1.0, 1.0].view())?;
/// let combination = Array2::<f64>::eye(3);
/// let gradient = array![0.2, -0.1, 0.4];
/// let columns = ward_rigid_columns(combination.view(), gradient.view(), &masses)?;
/// assert!(columns.iter().all(|value| *value == 0.0));
/// # Ok::<(), rginstanton::SaddleError>(())
/// ```
pub fn ward_rigid_columns(
    combination: ArrayView2<f64>,
    gradient: ArrayView1<f64>,
    masses: &Masses,
) -> Result<Array2<f64>, SaddleError> {
    let dof = gradient.len();
    let (n_gen, rank) = combination.dim();
    if dof < 3 || !dof.is_multiple_of(3) || dof != masses.dof() {
        return Err(SaddleError::Shape(
            "Ward rigid columns require 3N gradient components and masses".into(),
        ));
    }
    if !matches!((n_gen, rank), (3, 3) | (6, 5) | (6, 6)) {
        return Err(SaddleError::Shape(
            "Ward generator combination must have shape 3x3, 6x5, or 6x6".into(),
        ));
    }
    if rank > dof {
        return Err(SaddleError::Invalid(
            "Ward rigid rank is above the number of coordinates".into(),
        ));
    }
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("Ward rigid column gradient"));
    }
    if combination.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("Ward generator combination"));
    }
    let atoms = dof / 3;
    for atom in 0..atoms {
        let root = masses.sqrt_at(3 * atom);
        if masses.sqrt_at(3 * atom + 1) != root || masses.sqrt_at(3 * atom + 2) != root {
            return Err(SaddleError::Invalid(
                "Ward rigid columns require one isotropic atomic mass per atom".into(),
            ));
        }
    }

    let mut c = Array2::<f64>::zeros((dof, rank));
    if n_gen == 6 {
        for atom in 0..atoms {
            let inv_root = masses.inv_sqrt_at(3 * atom)?;
            let force = [
                gradient[3 * atom],
                gradient[3 * atom + 1],
                gradient[3 * atom + 2],
            ];
            for axis in 0..3 {
                let rotated = cross_axis(axis, force);
                for col in 0..rank {
                    let weight = inv_root * combination[(3 + axis, col)];
                    for (component, value) in rotated.iter().enumerate() {
                        c[(3 * atom + component, col)] += weight * value;
                    }
                }
            }
        }
    }
    if c.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("Ward rigid column"));
    }
    Ok(c)
}

fn rigid_frame(
    cartesian: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    masses: &Masses,
    selection: RigidSelection,
) -> Result<WardFixedFrame, SaddleError> {
    let include_rotations = match selection {
        RigidSelection::Automatic { include_rotations } => include_rotations,
        RigidSelection::Fixed(WardRigidRank::Three) => false,
        RigidSelection::Fixed(WardRigidRank::Five | WardRigidRank::Six) => true,
    };
    let dof = cartesian.len();
    if dof < 3 || !dof.is_multiple_of(3) || dof != gradient.len() || dof != masses.dof() {
        return Err(SaddleError::Shape(
            "Ward rigid completion requires 3N Cartesian coordinates, gradient, and masses".into(),
        ));
    }
    if cartesian
        .iter()
        .chain(gradient.iter())
        .any(|v| !v.is_finite())
    {
        return Err(SaddleError::NonFinite("Ward rigid completion input"));
    }
    let atoms = dof / 3;
    for atom in 0..atoms {
        let s0 = masses.sqrt_at(3 * atom);
        if masses.sqrt_at(3 * atom + 1) != s0 || masses.sqrt_at(3 * atom + 2) != s0 {
            return Err(SaddleError::Invalid(
                "Ward rigid completion requires one isotropic atomic mass per atom".into(),
            ));
        }
    }

    let mut total_mass = 0.0;
    let mut com = [0.0; 3];
    for atom in 0..atoms {
        let root = masses.sqrt_at(3 * atom);
        let m = root * root;
        total_mass += m;
        for axis in 0..3 {
            com[axis] += m * cartesian[3 * atom + axis];
        }
    }
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return Err(SaddleError::Invalid(
            "molecular total mass must be finite and positive".into(),
        ));
    }
    for slot in &mut com {
        *slot /= total_mass;
    }

    let n_gen = if include_rotations && atoms >= 2 {
        6
    } else {
        3
    };
    let mut t_mat = Array2::<f64>::zeros((dof, n_gen));
    let mut b_mat = Array2::<f64>::zeros((dof, n_gen));
    for atom in 0..atoms {
        let root = masses.sqrt_at(3 * atom);
        let inv_root = masses.inv_sqrt_at(3 * atom)?;
        let r = [
            cartesian[3 * atom] - com[0],
            cartesian[3 * atom + 1] - com[1],
            cartesian[3 * atom + 2] - com[2],
        ];
        let g = [
            gradient[3 * atom],
            gradient[3 * atom + 1],
            gradient[3 * atom + 2],
        ];
        for axis in 0..3 {
            t_mat[(3 * atom + axis, axis)] = root;
        }
        if n_gen == 6 {
            for axis in 0..3 {
                let rot = cross_axis(axis, r);
                let gr = cross_axis(axis, g);
                for comp in 0..3 {
                    t_mat[(3 * atom + comp, 3 + axis)] = root * rot[comp];
                    b_mat[(3 * atom + comp, 3 + axis)] = inv_root * gr[comp];
                }
            }
        }
    }

    let (q_full, r_tri) = householder_qr_full(&t_mat);
    let (u_r, sigma_all, z_mat) = small_jacobi_svd(&r_tri);
    if sigma_all.is_empty() || !(sigma_all[0].is_finite() && sigma_all[0] > 0.0) {
        return Err(SaddleError::Invalid(
            "degenerate rigid generator matrix in Ward completion".into(),
        ));
    }
    let tol = f64::EPSILON * (dof as f64) * sigma_all[0];
    let independent = sigma_all.iter().take_while(|&&sv| sv > tol).count();
    let turns = t_mat.columns().into_iter().skip(3);
    let size = turns.map(|turn| turn.dot(&turn).sqrt()).fold(0.0, f64::max);
    // A caller-chosen rank stays at that count. The nearly-linear reduction
    // belongs to the default rule only.
    let rank = match selection {
        RigidSelection::Automatic { .. } => {
            if independent == 6 && sigma_all[5] < NEARLY_LINEAR * size {
                5
            } else {
                independent
            }
        }
        RigidSelection::Fixed(chosen) => {
            // A straight molecule far from the origin is straight only to the
            // rounding of its coordinates, which grows with that distance.
            let reach = (0..dof)
                .map(|i| (masses.sqrt_at(i) * cartesian[i]).powi(2))
                .sum::<f64>()
                .sqrt();
            let rounding = tol.max(f64::EPSILON * (dof as f64) * reach);
            let wanted = chosen.count();
            if sigma_all.len() < wanted || sigma_all[wanted - 1] <= rounding {
                return Err(SaddleError::Invalid(
                    "requested Ward rigid rank exceeds the numerical rank".into(),
                ));
            }
            wanted
        }
    };
    if include_rotations && atoms >= 2 {
        if rank != 5 && rank != 6 {
            return Err(SaddleError::Invalid(
                "coincident or rank-deficient molecular geometry for Ward rigid completion".into(),
            ));
        }
    } else if rank != 3 {
        return Err(SaddleError::Invalid(
            "unexpected translational rigid rank in Ward completion".into(),
        ));
    }

    // Rotate the leading n_gen columns of q_full by u_r.
    let mut u_head = Array2::<f64>::zeros((dof, n_gen));
    for row in 0..dof {
        for col in 0..n_gen {
            let mut acc = 0.0;
            for k in 0..n_gen {
                acc += q_full[(row, k)] * u_r[(k, col)];
            }
            u_head[(row, col)] = acc;
        }
    }

    // Verify SVD reconstruction ||T - U Σ Z^T||_F <= (dof + n_gen)^2 * eps * ||T||_F.
    let mut t_norm2 = 0.0;
    let mut r_norm2 = 0.0;
    for row in 0..dof {
        for col in 0..n_gen {
            let mut recon = 0.0;
            for k in 0..independent {
                recon += u_head[(row, k)] * sigma_all[k] * z_mat[(col, k)];
            }
            let diff = t_mat[(row, col)] - recon;
            r_norm2 += diff * diff;
            t_norm2 += t_mat[(row, col)] * t_mat[(row, col)];
        }
    }
    let bound = ((dof + n_gen) as f64).powi(2) * f64::EPSILON * t_norm2.sqrt();
    if !r_norm2.is_finite() || r_norm2.sqrt() > bound {
        return Err(SaddleError::Solver(
            "Ward rigid generator SVD failed reconstruction residual check".into(),
        ));
    }

    let n_int = dof - rank;
    let mut u = Array2::<f64>::zeros((dof, rank));
    let mut q = Array2::<f64>::zeros((dof, n_int));
    for row in 0..dof {
        for col in 0..rank {
            u[(row, col)] = u_head[(row, col)];
        }
        for col in rank..n_gen {
            q[(row, col - rank)] = u_head[(row, col)];
        }
        for col in n_gen..dof {
            q[(row, (n_gen - rank) + (col - n_gen))] = q_full[(row, col)];
        }
    }

    let sigma = sigma_all[..rank].to_vec();
    // The default frame keeps the historical product `(B Z) / Σ`. A fixed
    // rank stores `Z Σ^{-1}` and builds `C` from that product once, which is
    // the product `columns` repeats for another gradient.
    let (c, combination) = if matches!(selection, RigidSelection::Fixed(_)) {
        let mut combination = Array2::<f64>::zeros((n_gen, rank));
        for col in 0..rank {
            let inv_sigma = 1.0 / sigma[col];
            for k in 0..n_gen {
                combination[(k, col)] = z_mat[(k, col)] * inv_sigma;
            }
        }
        let c = ward_rigid_columns(combination.view(), gradient, masses)?;
        (c, combination)
    } else {
        let mut c = Array2::<f64>::zeros((dof, rank));
        for row in 0..dof {
            for col in 0..rank {
                let mut acc = 0.0;
                for k in 0..n_gen {
                    acc += b_mat[(row, k)] * z_mat[(k, col)];
                }
                c[(row, col)] = acc / sigma[col];
            }
        }
        if c.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("Ward rigid completion column"));
        }
        (c, Array2::<f64>::zeros((0, 0)))
    };

    let mut unit_cartesian_dirs = Array2::<f64>::zeros((n_int, dof));
    let mut cartesian_norms = vec![0.0; n_int];
    for j in 0..n_int {
        let mut norm2 = 0.0;
        for row in 0..dof {
            let z_val = q[(row, j)] * masses.inv_sqrt_at(row)?;
            unit_cartesian_dirs[(j, row)] = z_val;
            norm2 += z_val * z_val;
        }
        let norm = norm2.sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(SaddleError::NonFinite("Ward internal displacement norm"));
        }
        cartesian_norms[j] = norm;
        for row in 0..dof {
            unit_cartesian_dirs[(j, row)] /= norm;
        }
    }

    Ok(WardFixedFrame {
        frame: WardRigidFrame {
            dof,
            rank,
            u,
            q,
            sigma,
            c,
            unit_cartesian_dirs,
            cartesian_norms,
        },
        combination,
    })
}

/// Complete the full Cartesian and mass-weighted Hessians from directional
/// Cartesian Hessian-vector products along `frame.unit_cartesian_dirs`.
///
/// `internal_cartesian_hvps` has shape `(dof - rank, dof)` where row `j` holds
/// `H (z_j / ‖z_j‖)`.
pub fn ward_complete_from_internal_hvps(
    frame: &WardRigidFrame,
    masses: &Masses,
    internal_cartesian_hvps: &Array2<f64>,
) -> Result<WardHessian, SaddleError> {
    let dof = frame.dof;
    let r = frame.rank;
    let n_int = dof - r;
    if masses.dof() != dof || internal_cartesian_hvps.dim() != (n_int, dof) {
        return Err(SaddleError::Shape(
            "Ward completion HVP dimensions do not match rigid frame".into(),
        ));
    }
    if internal_cartesian_hvps.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Ward completion HVP"));
    }

    // W Q = M^{-1/2} * H * (z_j) where z_j = ||z_j|| * unit_j.
    let mut wq = Array2::<f64>::zeros((dof, n_int));
    for j in 0..n_int {
        let scale = frame.cartesian_norms[j];
        for row in 0..dof {
            wq[(row, j)] = internal_cartesian_hvps[(j, row)] * scale * masses.inv_sqrt_at(row)?;
        }
    }

    let qt_wq = frame.q.t().dot(&wq);
    let mut internal_skew2 = 0.0;
    let mut s_qq = Array2::<f64>::zeros((n_int, n_int));
    let mut skew_qq = Array2::<f64>::zeros((n_int, n_int));
    for i in 0..n_int {
        s_qq[(i, i)] = qt_wq[(i, i)];
        for j in (i + 1)..n_int {
            let mean = 0.5 * (qt_wq[(i, j)] + qt_wq[(j, i)]);
            let skew = 0.5 * (qt_wq[(i, j)] - qt_wq[(j, i)]);
            internal_skew2 += 2.0 * skew * skew;
            skew_qq[(i, j)] = skew;
            skew_qq[(j, i)] = -skew;
            s_qq[(i, j)] = mean;
            s_qq[(j, i)] = mean;
        }
    }

    let m_qu = frame.q.t().dot(&frame.c);
    let ut_c = frame.u.t().dot(&frame.c);
    let mut rigid_skew2 = 0.0;
    let mut s_uu = Array2::<f64>::zeros((r, r));
    for i in 0..r {
        s_uu[(i, i)] = ut_c[(i, i)];
        for j in (i + 1)..r {
            let mean = 0.5 * (ut_c[(i, j)] + ut_c[(j, i)]);
            let skew = 0.5 * (ut_c[(i, j)] - ut_c[(j, i)]);
            rigid_skew2 += 2.0 * skew * skew;
            s_uu[(i, j)] = mean;
            s_uu[(j, i)] = mean;
        }
    }

    let q_sqq_qt = frame.q.dot(&s_qq).dot(&frame.q.t());
    let q_mqu_ut = frame.q.dot(&m_qu).dot(&frame.u.t());
    let u_suu_ut = frame.u.dot(&s_uu).dot(&frame.u.t());

    let mut weighted = &q_sqq_qt + &q_mqu_ut + q_mqu_ut.t() + &u_suu_ut;
    for i in 0..dof {
        for j in (i + 1)..dof {
            let mean = 0.5 * (weighted[(i, j)] + weighted[(j, i)]);
            weighted[(i, j)] = mean;
            weighted[(j, i)] = mean;
        }
    }

    let wu_diff = weighted.dot(&frame.u) - &frame.c;
    let rigid_residual = wu_diff.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    let mut cartesian = Array2::<f64>::zeros((dof, dof));
    for i in 0..dof {
        let si = masses.sqrt_at(i);
        for j in 0..dof {
            cartesian[(i, j)] = weighted[(i, j)] * si * masses.sqrt_at(j);
        }
    }
    if weighted
        .iter()
        .chain(cartesian.iter())
        .any(|v| !v.is_finite())
    {
        return Err(SaddleError::NonFinite("Ward completed Hessian"));
    }

    Ok(WardHessian {
        cartesian,
        weighted,
        rigid_rank: r,
        min_rigid_singular_value: *frame.sigma.last().unwrap_or(&0.0),
        rigid_residual,
        rigid_skew: rigid_skew2.sqrt(),
        internal_skew: internal_skew2.sqrt(),
        uneven: frame.q.dot(&skew_qq).dot(&frame.q.t()),
    })
}

/// Evaluate the full Cartesian and mass-weighted Hessians at one geometry using
/// Ward rigid-column completion with one batched `surface.eval_batch(...)` call
/// over the `dof - rank` internal directions.
///
/// Reuses `gradient` when supplied (zero base gradient calls). Uses full
/// translation + rotation completion when `masses` is a molecule (`Masses::molecule`).
/// For translation-only completion (periodic cell / external field), call
/// [`ward_cartesian_hessian_with_symmetry`].
pub fn ward_cartesian_hessian<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    cartesian: ArrayView1<f64>,
    gradient: Option<ArrayView1<f64>>,
    step: f64,
    stencil: WardStencil,
) -> Result<WardHessian, SaddleError> {
    if masses.atoms.is_none() {
        return Err(SaddleError::Invalid(
            "ward_cartesian_hessian requires molecular Masses::molecule; use ward_cartesian_hessian_with_symmetry for translation-only systems".into(),
        ));
    }
    ward_cartesian_hessian_with_symmetry(surface, masses, cartesian, gradient, step, stencil, true)
}

/// Evaluate the full Cartesian and mass-weighted Hessians at one geometry using
/// Ward rigid-column completion with explicit control over `include_rotations`.
pub fn ward_cartesian_hessian_with_symmetry<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    cartesian: ArrayView1<f64>,
    gradient: Option<ArrayView1<f64>>,
    step: f64,
    stencil: WardStencil,
    include_rotations: bool,
) -> Result<WardHessian, SaddleError> {
    if cartesian.is_empty() {
        return Err(SaddleError::Invalid("a nonempty image is required".into()));
    }
    crate::path_search::check_difference(cartesian.iter(), step, 1)?;
    let dof = cartesian.len();
    let owned_grad: Array1<f64>;
    let grad_view = match gradient {
        Some(g) => g,
        None => {
            let (_, g) = checked::eval(surface, cartesian)?;
            owned_grad = g;
            owned_grad.view()
        }
    };
    let frame = ward_rigid_frame(cartesian, grad_view, masses, include_rotations)?;
    let n_int = dof - frame.rank;
    if n_int == 0 {
        return ward_complete_from_internal_hvps(&frame, masses, &Array2::zeros((0, dof)));
    }

    let rw = stencil.radii_and_weights();
    let n_radii = rw.len();
    let total_points = n_int * n_radii * 2;
    let mut displacements = Array2::<f64>::zeros((total_points, dof));
    let mut row_idx = 0usize;
    for j in 0..n_int {
        for &(radius, _) in rw {
            let delta = step * radius;
            for sign in [1.0, -1.0] {
                for k in 0..dof {
                    displacements[(row_idx, k)] =
                        cartesian[k] + sign * delta * frame.unit_cartesian_dirs[(j, k)];
                }
                row_idx += 1;
            }
        }
    }

    let samples = checked::eval_batch(surface, displacements.view())?;

    let mut hvps = Array2::<f64>::zeros((n_int, dof));
    for j in 0..n_int {
        for (ri, &(_, weight)) in rw.iter().enumerate() {
            let base = (j * n_radii + ri) * 2;
            let g_plus = &samples[base].1;
            let g_minus = &samples[base + 1].1;
            let factor = weight / step;
            for k in 0..dof {
                hvps[(j, k)] += factor * (g_plus[k] - g_minus[k]);
            }
        }
    }

    ward_complete_from_internal_hvps(&frame, masses, &hvps)
}

/// Full Cartesian central/D5/D7 finite-difference Hessian without Ward
/// reduction (used as the rank-deficiency or anchored fallback).
#[cfg(any(test, feature = "lineb-interpolated-hessian"))]
pub(crate) fn full_stencil_cartesian_hessian<S: PointSurface>(
    surface: &S,
    cartesian: ArrayView1<f64>,
    step: f64,
    stencil: WardStencil,
) -> Result<Array2<f64>, SaddleError> {
    if cartesian.is_empty() {
        return Err(SaddleError::Invalid("a nonempty image is required".into()));
    }
    crate::path_search::check_difference(cartesian.iter(), step, 1)?;
    let dof = cartesian.len();
    let rw = stencil.radii_and_weights();
    let n_radii = rw.len();
    let total_points = dof * n_radii * 2;
    let mut displacements = Array2::from_shape_fn((total_points, dof), |(_, j)| cartesian[j]);
    for column in 0..dof {
        for (ri, &(radius, _)) in rw.iter().enumerate() {
            let base = (column * n_radii + ri) * 2;
            displacements[(base, column)] += step * radius;
            displacements[(base + 1, column)] -= step * radius;
        }
    }
    let samples = checked::eval_batch(surface, displacements.view())?;
    let mut hessian = Array2::<f64>::zeros((dof, dof));
    for column in 0..dof {
        for (ri, &(_, weight)) in rw.iter().enumerate() {
            let base = (column * n_radii + ri) * 2;
            let factor = weight / step;
            for row in 0..dof {
                hessian[(row, column)] +=
                    factor * (samples[base].1[row] - samples[base + 1].1[row]);
            }
        }
    }
    if hessian.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Cartesian image Hessian"));
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            lo + (hi - lo) * u
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.uniform(1e-12, 1.0);
            let u2 = self.uniform(0.0, 1.0);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    struct QuarticMolecule {
        atoms: usize,
        c: Vec<f64>,
        t: Vec<f64>,
        calls: AtomicUsize,
    }

    impl QuarticMolecule {
        fn exact_grad_hess(&self, x: ArrayView1<f64>) -> (Array1<f64>, Array2<f64>) {
            let a = self.atoms;
            let d = 3 * a;
            let mut g = Array1::zeros(d);
            let mut h = Array2::zeros((d, d));
            for i in 0..a {
                for j in 0..i {
                    let dx = [
                        x[3 * i] - x[3 * j],
                        x[3 * i + 1] - x[3 * j + 1],
                        x[3 * i + 2] - x[3 * j + 2],
                    ];
                    let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                    let k = self.c[i * a + j];
                    let f = r2 - self.t[i * a + j];
                    for p in 0..3 {
                        g[3 * i + p] += 4.0 * k * f * dx[p];
                        g[3 * j + p] -= 4.0 * k * f * dx[p];
                        for q in 0..3 {
                            let eye = if p == q { 1.0 } else { 0.0 };
                            let blk = 4.0 * k * f * eye + 8.0 * k * dx[p] * dx[q];
                            h[(3 * i + p, 3 * i + q)] += blk;
                            h[(3 * j + p, 3 * j + q)] += blk;
                            h[(3 * i + p, 3 * j + q)] -= blk;
                            h[(3 * j + p, 3 * i + q)] -= blk;
                        }
                    }
                }
            }
            (g, h)
        }
    }

    impl PointSurface for QuarticMolecule {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut e = 0.0;
            for i in 0..self.atoms {
                for j in 0..i {
                    let mut r2 = 0.0;
                    for p in 0..3 {
                        let dp = x[3 * i + p] - x[3 * j + p];
                        r2 += dp * dp;
                    }
                    let f = r2 - self.t[i * self.atoms + j];
                    e += self.c[i * self.atoms + j] * f * f;
                }
            }
            let (g, _) = self.exact_grad_hess(x);
            Ok((e, g))
        }
    }

    fn frob(a: &Array2<f64>) -> f64 {
        a.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    fn random_rotation(rng: &mut Lcg) -> [[f64; 3]; 3] {
        let mut axis = [rng.normal(), rng.normal(), rng.normal()];
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        for slot in &mut axis {
            *slot /= n;
        }
        let theta = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
        let (s, c) = theta.sin_cos();
        let t = 1.0 - c;
        let [ux, uy, uz] = axis;
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ]
    }

    #[test]
    fn ward_completion_recovers_64_nonstationary_molecules_and_is_se3_equivariant() {
        let mut rng = Lcg(784113);
        let mut worst_rel = 0.0_f64;
        let mut worst_rot = 0.0_f64;
        let mut min_wrong_if_zeroed = f64::INFINITY;

        for case in 0..64usize {
            let atoms = case % 7 + 3;
            let d = 3 * atoms;
            let x = Array1::from_iter((0..d).map(|_| rng.normal()));
            let atom_m: Vec<f64> = (0..atoms).map(|_| rng.normal().exp()).collect();
            let masses = Masses::molecule(&atom_m).unwrap();
            let c: Vec<f64> = (0..atoms * atoms).map(|_| rng.uniform(0.25, 2.0)).collect();
            let t: Vec<f64> = (0..atoms * atoms).map(|_| rng.uniform(0.25, 2.0)).collect();
            let mol = QuarticMolecule {
                atoms,
                c,
                t,
                calls: AtomicUsize::new(0),
            };

            let eval_case = |coords: ArrayView1<f64>| -> (WardHessian, Array2<f64>, f64) {
                let (g, h_exact) = mol.exact_grad_hess(coords);
                let frame = ward_rigid_frame(coords, g.view(), &masses, true).unwrap();
                assert_eq!(frame.rank, 6);
                let hvps = frame.unit_cartesian_dirs.dot(&h_exact);
                let wh = ward_complete_from_internal_hvps(&frame, &masses, &hvps).unwrap();
                let mut w_exact = Array2::zeros((d, d));
                for i in 0..d {
                    for j in 0..d {
                        w_exact[(i, j)] = h_exact[(i, j)]
                            * masses.inv_sqrt_at(i).unwrap()
                            * masses.inv_sqrt_at(j).unwrap();
                    }
                }
                let p_int = frame.q.dot(&frame.q.t());
                let vv = p_int.dot(&w_exact).dot(&p_int);
                let zeroed_err = frob(&(&vv - &w_exact)) / frob(&w_exact);
                (wh, w_exact, zeroed_err)
            };

            let (wh, w_exact, zeroed_err) = eval_case(x.view());
            let rel = frob(&(&wh.weighted - &w_exact)) / frob(&w_exact);
            worst_rel = worst_rel.max(rel);
            min_wrong_if_zeroed = min_wrong_if_zeroed.min(zeroed_err);
            assert!(wh.rigid_residual < 1.0e-11 * frob(&w_exact));
            assert!(wh.rigid_skew < 1.0e-11 * frob(&w_exact));

            let rot = random_rotation(&mut rng);
            let shift = [0.3, -0.4, 1.0];
            let mut x_rot = Array1::zeros(d);
            for a in 0..atoms {
                for p in 0..3 {
                    x_rot[3 * a + p] = shift[p]
                        + rot[p][0] * x[3 * a]
                        + rot[p][1] * x[3 * a + 1]
                        + rot[p][2] * x[3 * a + 2];
                }
            }
            let (wh_rot, _, _) = eval_case(x_rot.view());
            let mut q_big = Array2::zeros((d, d));
            for a in 0..atoms {
                for p in 0..3 {
                    for q_i in 0..3 {
                        q_big[(3 * a + p, 3 * a + q_i)] = rot[p][q_i];
                    }
                }
            }
            let expected = q_big.dot(&wh.weighted).dot(&q_big.t());
            let rot_err = frob(&(&wh_rot.weighted - &expected)) / frob(&wh.weighted);
            worst_rot = worst_rot.max(rot_err);
        }

        assert!(worst_rel < 2.0e-14, "worst relative error {worst_rel:.3e}");
        assert!(worst_rot < 2.0e-14, "worst SE(3) error {worst_rot:.3e}");
        assert!(
            min_wrong_if_zeroed > 1.0e-3,
            "zeroing rigid columns unexpectedly small: {min_wrong_if_zeroed:.3e}"
        );
    }

    #[test]
    fn ward_stencils_linear_and_translation_only_match_exact_hessian() {
        let masses = Masses::molecule(&[12.0, 1.0, 16.0, 14.0]).unwrap();
        let x = ndarray::array![
            0.0, 0.0, 0.0, 1.2, 0.1, -0.3, -0.4, 1.3, 0.5, 0.7, -0.9, 1.1
        ];
        let mol = QuarticMolecule {
            atoms: 4,
            c: vec![0.8; 16],
            t: vec![1.5; 16],
            calls: AtomicUsize::new(0),
        };
        let (g, h_exact) = mol.exact_grad_hess(x.view());

        let wh_d5 = ward_cartesian_hessian(
            &mol,
            &masses,
            x.view(),
            Some(g.view()),
            1.0e-2,
            WardStencil::FivePointD5,
        )
        .unwrap();
        assert_eq!(mol.calls.load(Ordering::Relaxed), 24); // 6 internal * 4
        assert!(frob(&(&wh_d5.cartesian - &h_exact)) / frob(&h_exact) < 1.0e-11);

        mol.calls.store(0, Ordering::Relaxed);
        let wh_d7 = ward_cartesian_hessian(
            &mol,
            &masses,
            x.view(),
            Some(g.view()),
            1.0e-2,
            WardStencil::SevenPointD7,
        )
        .unwrap();
        assert_eq!(mol.calls.load(Ordering::Relaxed), 36); // 6 internal * 6
        assert!(frob(&(&wh_d7.cartesian - &h_exact)) / frob(&h_exact) < 1.0e-11);

        // Translation-only: rank = 3, 9 internal directions.
        mol.calls.store(0, Ordering::Relaxed);
        let wh_tr = ward_cartesian_hessian_with_symmetry(
            &mol,
            &masses,
            x.view(),
            Some(g.view()),
            1.0e-2,
            WardStencil::FivePointD5,
            false,
        )
        .unwrap();
        assert_eq!(wh_tr.rigid_rank, 3);
        assert_eq!(mol.calls.load(Ordering::Relaxed), 36); // 9 internal * 4
        assert!(frob(&(&wh_tr.cartesian - &h_exact)) / frob(&h_exact) < 1.0e-11);

        // Linear 3-atom molecule: rank = 5, 4 internal directions.
        let lin_masses = Masses::molecule(&[12.0, 1.0, 16.0]).unwrap();
        let x_lin = ndarray::array![-1.1, 0.0, 0.0, 0.1, 0.0, 0.0, 1.5, 0.0, 0.0];
        let lin_mol = QuarticMolecule {
            atoms: 3,
            c: vec![0.9; 9],
            t: vec![1.0; 9],
            calls: AtomicUsize::new(0),
        };
        let (g_lin, h_lin) = lin_mol.exact_grad_hess(x_lin.view());
        let wh_lin = ward_cartesian_hessian(
            &lin_mol,
            &lin_masses,
            x_lin.view(),
            Some(g_lin.view()),
            1.0e-2,
            WardStencil::FivePointD5,
        )
        .unwrap();
        assert_eq!(wh_lin.rigid_rank, 5);
        assert_eq!(lin_mol.calls.load(Ordering::Relaxed), 16); // 4 internal * 4
        assert!(frob(&(&wh_lin.cartesian - &h_lin)) / frob(&h_lin) < 1.0e-11);

        // The turn about the axis of a nearly linear one is no exact column.
        let mut x_near = x_lin.clone();
        x_near[4] += 1e-6;
        let (g_near, h_near) = lin_mol.exact_grad_hess(x_near.view());
        let wh_near = ward_cartesian_hessian(
            &lin_mol,
            &lin_masses,
            x_near.view(),
            Some(g_near.view()),
            1.0e-2,
            WardStencil::FivePointD5,
        )
        .unwrap();
        assert_eq!(wh_near.rigid_rank, 5);
        assert!(frob(&(&wh_near.cartesian - &h_near)) / frob(&h_near) < 1.0e-11);

        // Coincident geometry must be refused.
        let x_bad = Array1::zeros(9);
        assert!(ward_rigid_frame(x_bad.view(), g_lin.view(), &lin_masses, true).is_err());
    }
}
