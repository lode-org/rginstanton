//! Imaginary-time response of a harmonic bath, with subspace bounds.
//!
//! A bath of stiffness `A` coupled by `C` contributes
//! `C^T (A + s I)^{-1} C` at a shift `s`. The same quantity is the transfer
//! function of the Hamiltonian embedding whose state is `(u, p)`: the drift
//! has blocks `(0, -I; A, 0)`, the input applies `C` to the momenta, and the
//! output reads `C^T u`.
//!
//! The relaxed kernel is `C^T (A^{-1} - (A + s I)^{-1}) C`, evaluated as
//! `s C^T A^{-1} (A + s I)^{-1} C`. The two forms are equal for `s >= 0`.
//! The product does not subtract two large responses.
//!
//! `bound_response` builds the Galerkin model on the supplied basis and the
//! Gauss-Radau completion that pins one node at a lower bound `alpha` of `A`.
//! The resolvent is the bath term eliminated by Caldeira and Leggett,
//! Ann. Phys. 149, 374 (1983), doi:10.1016/0003-4916(83)90202-6.
//!
//! The thin residual factor is the symmetric spectrum of `R^T R`. Its
//! singular vectors are defined up to signs and order; the upper response is
//! unchanged by that freedom. Singular values are returned ascending.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgmin::vecops::{gemm, gemv};
use rgsaddle::{relative_zero_tolerance, solve_dense_matrix};
use rgsafemath_core::{SpdFactor, SpdFactorError, StorageOrder, blue_norm2};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::gaussian_segment::{exceeds, frobenius, from_modes, symmetrized};

/// Stiffness and coupling of one harmonic bath.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BathModel {
    /// Environment stiffness, symmetric and positive after a legal shift.
    pub stiffness: Array2<f64>,
    /// Coupling of the environment rows to the system columns.
    pub coupling: Array2<f64>,
}

/// Lower and upper models of one response, and the residual of the basis.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ResponseBounds {
    /// Galerkin model on the supplied basis.
    pub lower_model: BathModel,
    /// Basis plus the residual directions.
    pub upper_model: BathModel,
    /// Left residual directions, one column per ascending singular value.
    pub residual_directions: Array2<f64>,
    /// Singular values of the residual, ascending.
    pub residual_singular_values: Array1<f64>,
    /// Response of `lower_model`.
    pub lower: Array2<f64>,
    /// Response of `upper_model`.
    pub upper: Array2<f64>,
}

/// Cholesky factor of one symmetric matrix, reused for every right-hand side.
pub(crate) struct BathFactor {
    factor: SpdFactor,
}

impl BathFactor {
    /// Factors the symmetric part of `matrix`, plus `shift` on the diagonal.
    pub(crate) fn new(matrix: ArrayView2<'_, f64>, shift: f64) -> Result<Self, SaddleError> {
        let n = matrix.nrows();
        if n == 0 || matrix.ncols() != n {
            return Err(shape("a bath factor needs a nonempty square matrix"));
        }
        if !shift.is_finite() || matrix.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("bath factor"));
        }
        let factor = SpdFactor::factor_with_shift(
            row_major(symmetrized(matrix).view()),
            n,
            StorageOrder::RowMajor,
            shift,
        )
        .map_err(map_spd)?;
        Ok(Self { factor })
    }

    /// Solves `(A + shift I) X = rhs` for every column.
    pub(crate) fn solve(&self, rhs: ArrayView2<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        if rhs.nrows() != self.factor.dimension() || rhs.ncols() == 0 {
            return Err(shape("a bath solve needs one right-hand side per row"));
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::NonFinite("bath solve"));
        }
        let mut packed = row_major(rhs);
        self.factor
            .solve(&mut packed, rhs.ncols(), StorageOrder::RowMajor)
            .map_err(map_spd)?;
        from_row_major(rhs.dim(), packed)
    }

    /// `ln det(A + shift I)`.
    pub(crate) fn log_det(&self) -> f64 {
        self.factor.log_det()
    }

    /// Inverse of `A + shift I`.
    pub(crate) fn inverse(&self) -> Result<Array2<f64>, SaddleError> {
        let n = self.factor.dimension();
        from_row_major((n, n), self.factor.inverse().map_err(map_spd)?)
    }
}

fn row_major(matrix: ArrayView2<'_, f64>) -> Vec<f64> {
    matrix.iter().copied().collect()
}

fn from_row_major(dim: (usize, usize), entries: Vec<f64>) -> Result<Array2<f64>, SaddleError> {
    Array2::from_shape_vec(dim, entries).map_err(|error| shape(error.to_string()))
}

fn map_spd(error: SpdFactorError) -> SaddleError {
    match error {
        SpdFactorError::Shape => shape("incompatible dimensions for the Cholesky factor"),
        SpdFactorError::Pivot { column, .. } => SaddleError::Singular(column),
        SpdFactorError::NonFinite { .. } => SaddleError::NonFinite("bath factorization"),
    }
}

pub(crate) fn shape(message: impl Into<String>) -> SaddleError {
    SaddleError::Shape(message.into())
}

pub(crate) fn invalid(message: impl Into<String>) -> SaddleError {
    SaddleError::Invalid(message.into())
}

pub(crate) fn finite_matrix(name: &'static str, matrix: &Array2<f64>) -> Result<(), SaddleError> {
    if matrix.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SaddleError::NonFinite(name))
    }
}

pub(crate) fn finite_vector(name: &'static str, vector: &Array1<f64>) -> Result<(), SaddleError> {
    if vector.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SaddleError::NonFinite(name))
    }
}

fn column_norm(column: ArrayView1<'_, f64>) -> f64 {
    match column.as_slice() {
        Some(entries) => blue_norm2(entries),
        None => blue_norm2(&column.to_vec()),
    }
}

fn positive_required(error: SaddleError) -> SaddleError {
    match error {
        SaddleError::Invalid(_) | SaddleError::Singular(_) => {
            invalid("positive shifted bath stiffness required")
        }
        other => other,
    }
}

impl BathModel {
    /// Builds a model after checking the shapes and the entries.
    pub fn new(stiffness: Array2<f64>, coupling: Array2<f64>) -> Result<Self, SaddleError> {
        let n = stiffness.nrows();
        if n == 0 || stiffness.ncols() != n {
            return Err(shape("bath stiffness must be a nonempty square matrix"));
        }
        if coupling.nrows() != n || coupling.ncols() == 0 {
            return Err(shape("bath coupling must have one row per stiffness row"));
        }
        finite_matrix("bath stiffness", &stiffness)?;
        finite_matrix("bath coupling", &coupling)?;
        Ok(Self {
            stiffness: symmetrized(stiffness.view()),
            coupling,
        })
    }

    /// `C^T (A + shift I)^{-1} C`, symmetrized.
    pub fn response(&self, shift: f64) -> Result<Array2<f64>, SaddleError> {
        if !shift.is_finite() {
            return Err(SaddleError::NonFinite("bath response shift"));
        }
        let factor = BathFactor::new(self.stiffness.view(), shift).map_err(positive_required)?;
        let solved = factor.solve(self.coupling.view())?;
        let response = symmetrized(gemm(self.coupling.t(), solved.view()).view());
        finite_matrix("bath response", &response)?;
        Ok(response)
    }

    /// `s C^T A^{-1} (A + s I)^{-1} C` for `s >= 0`, and zero at `s = 0`.
    ///
    /// This is `C^T (A^{-1} - (A + s I)^{-1}) C`. The product is the value
    /// that is formed: subtracting the two resolvents cancels every digit
    /// when `s` is small beside a stiff `A`.
    pub fn relaxed_response(&self, shift: f64) -> Result<Array2<f64>, SaddleError> {
        if !shift.is_finite() {
            return Err(SaddleError::NonFinite("bath response shift"));
        }
        if shift < 0.0 {
            return Err(invalid("a nonnegative bath shift is required"));
        }
        let response_dimension = self.coupling.ncols();
        if shift == 0.0 {
            return Ok(Array2::zeros((response_dimension, response_dimension)));
        }
        let dynamic = BathFactor::new(self.stiffness.view(), shift).map_err(positive_required)?;
        let once = dynamic.solve(self.coupling.view())?;
        let fixed = BathFactor::new(self.stiffness.view(), 0.0).map_err(positive_required)?;
        let twice = fixed.solve(once.view())?;
        let response = symmetrized((shift * gemm(self.coupling.t(), twice.view())).view());
        finite_matrix("bath response", &response)?;
        Ok(response)
    }

    /// Transfer function of the Hamiltonian embedding at `sqrt(shift)`.
    pub fn hamiltonian_transfer(&self, shift: f64) -> Result<Array2<f64>, SaddleError> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(invalid(
                "a positive bath shift is required for the embedding",
            ));
        }
        let n = self.stiffness.nrows();
        let r = self.coupling.ncols();
        let width = 2 * n;
        let mut pencil = Array2::zeros((width, width));
        let root = shift.sqrt();
        for i in 0..n {
            pencil[(i, i)] = root;
            pencil[(n + i, n + i)] = root;
            pencil[(i, n + i)] = -1.0;
            for j in 0..n {
                pencil[(n + i, j)] = self.stiffness[(i, j)];
            }
        }
        let mut input = Array2::zeros((width, r));
        for i in 0..n {
            for j in 0..r {
                input[(n + i, j)] = self.coupling[(i, j)];
            }
        }
        let solved = solve_dense_matrix(pencil.view(), input.view())?;
        let position = solved.slice(s![..n, ..]);
        let transfer = symmetrized(gemm(self.coupling.t(), position).view());
        finite_matrix("bath transfer", &transfer)?;
        Ok(transfer)
    }
}

impl ResponseBounds {
    /// Upper minus lower response at `shift`, formed without a subtraction.
    ///
    /// The upper model is `[[T, R^T], [R, E]]` and the lower one is `T`, with
    /// the coupling `(C, 0)`. Block elimination leaves
    /// `Y^T (E + s I - R (T + s I)^{-1} R^T)^{-1} Y` with
    /// `Y = R (T + s I)^{-1} C`, which is positive semidefinite as it stands.
    pub(crate) fn gap(&self, shift: f64) -> Result<Array2<f64>, SaddleError> {
        let m = self.lower_model.stiffness.nrows();
        let r = self.lower_model.coupling.ncols();
        let extended = &self.upper_model.stiffness;
        if extended.nrows() == m {
            return Ok(Array2::zeros((r, r)));
        }
        let residual = extended.slice(s![m.., ..m]);
        let kept =
            BathFactor::new(self.lower_model.stiffness.view(), shift).map_err(positive_required)?;
        let reached = gemm(
            residual,
            kept.solve(self.lower_model.coupling.view())?.view(),
        );
        let returned = gemm(residual, kept.solve(residual.t())?.view());
        let left_out = &extended.slice(s![m.., m..]) - &returned;
        let solved = BathFactor::new(left_out.view(), shift)
            .map_err(positive_required)?
            .solve(reached.view())?;
        let gap = symmetrized(gemm(reached.t(), solved.view()).view());
        finite_matrix("bath response bound", &gap)?;
        Ok(gap)
    }
}

/// Lower and upper responses on an orthonormal basis `Q` that contains the
/// coupling. `action` holds `A Q`. `alpha` is a lower bound of `A`, supplied
/// by the caller because a Ritz value cannot prove it.
pub fn bound_response(
    coupling: Array2<f64>,
    basis: Array2<f64>,
    action: Array2<f64>,
    alpha: f64,
    shift: f64,
) -> Result<ResponseBounds, SaddleError> {
    let (n, r) = coupling.dim();
    let (q_rows, m) = basis.dim();
    if n == 0 || r == 0 || m == 0 || m > n || q_rows != n || action.dim() != (n, m) {
        return Err(shape(
            "bath basis, action and coupling dimensions must match",
        ));
    }
    finite_matrix("bath coupling", &coupling)?;
    finite_matrix("bath basis", &basis)?;
    finite_matrix("bath action", &action)?;
    if !alpha.is_finite() || alpha < 0.0 || !shift.is_finite() || shift + alpha <= 0.0 {
        return Err(invalid(
            "finite compatible bath data and a positive spectral shift are required",
        ));
    }
    // A basis from one Gram-Schmidt pass is orthogonal to a few hundred
    // roundings, and the caller's action carries the same error.
    let accepted = 256.0 * f64::EPSILON * n as f64;
    let mut defect = gemm(basis.t(), basis.view());
    for i in 0..m {
        defect[(i, i)] -= 1.0;
    }
    if exceeds(frobenius(defect.view()), accepted) {
        return Err(invalid("orthonormal bath response basis required"));
    }
    let projected = gemm(basis.t(), coupling.view());
    let reconstructed = gemm(basis.view(), projected.view());
    for column in 0..r {
        let mut missing = coupling.column(column).to_owned();
        missing -= &reconstructed.column(column);
        let scale = column_norm(coupling.column(column));
        if exceeds(column_norm(missing.view()), accepted * scale) {
            return Err(invalid("bath coupling lies outside the supplied basis"));
        }
    }
    let product = gemm(basis.t(), action.view());
    let operator_scale = frobenius(action.view());
    let skew = &product - &product.t();
    if exceeds(frobenius(skew.view()), accepted * operator_scale) {
        return Err(invalid("self-adjoint bath operator actions required"));
    }
    let reduced = symmetrized(product.view());
    let mut shifted_ritz = reduced.clone();
    for i in 0..m {
        shifted_ritz[(i, i)] -= alpha;
    }
    let (ritz_values, ritz_vectors) = exact_eigh(shifted_ritz.view())?;
    // A negative Ritz value of `A - alpha I` inside the backward error of an
    // `m` by `m` product is rounding, not a violation of the declared bound.
    let tolerance = relative_zero_tolerance(operator_scale.max(alpha.abs()), m);
    if ritz_values.iter().any(|value| *value < -tolerance) {
        return Err(invalid(
            "bath actions violate the declared spectral lower bound",
        ));
    }
    let lower_model = BathModel::new(reduced.clone(), projected.clone())?;
    let lower = lower_model.response(shift)?;
    if m == n {
        return Ok(ResponseBounds {
            upper_model: lower_model.clone(),
            upper: lower.clone(),
            residual_directions: Array2::zeros((n, 0)),
            residual_singular_values: Array1::zeros(0),
            lower_model,
            lower,
        });
    }
    let mut residual = action.clone();
    residual -= &gemm(basis.view(), reduced.view());
    for _ in 0..2 {
        let coefficients = gemm(basis.t(), residual.view());
        residual -= &gemm(basis.view(), coefficients.view());
    }
    let gram_residual = gemm(residual.t(), residual.view());
    let (gram_values, right_vectors) = exact_eigh(gram_residual.view())?;
    // `R^T R` squares each singular value, so a direction below `sqrt(u) ||R||`
    // is smaller than one rounding of a Gram entry. That direction changes a
    // resolvent by at most its squared value over `alpha`, which is one
    // rounding of `||R||^2 / alpha`. The reported singular value stays the
    // value the spectrum returned.
    let mut singular = Array1::zeros(m);
    for (index, value) in gram_values.iter().enumerate() {
        singular[index] = value.max(0.0).sqrt();
    }
    let mut factor = Array2::zeros((m, m));
    for i in 0..m {
        for j in 0..m {
            factor[(i, j)] = singular[i] * right_vectors[(j, i)];
        }
    }
    let mut directions = Array2::zeros((n, m));
    for i in 0..m {
        if singular[i] > 0.0 {
            let column = gemv(residual.view(), right_vectors.column(i));
            directions.column_mut(i).assign(&(column / singular[i]));
        }
    }
    let mut inverse_values = Array1::zeros(m);
    for j in 0..m {
        if ritz_values[j] > tolerance {
            inverse_values[j] = 1.0 / ritz_values[j];
        } else {
            let coupled = gemv(factor.view(), ritz_vectors.column(j));
            if exceeds(column_norm(coupled.view()), accepted * operator_scale) {
                return Err(invalid(
                    "bath residual leaves the supported stiffness range",
                ));
            }
        }
    }
    let pseudoinverse = from_modes(&ritz_vectors, &inverse_values);
    let width = 2 * m;
    let mut extended = Array2::zeros((width, width));
    let middle = gemm(factor.view(), pseudoinverse.view());
    let corner = gemm(middle.view(), factor.t());
    extended.slice_mut(s![..m, ..m]).assign(&reduced);
    extended.slice_mut(s![m.., ..m]).assign(&factor);
    extended.slice_mut(s![..m, m..]).assign(&factor.t());
    extended.slice_mut(s![m.., m..]).assign(&corner);
    for i in m..width {
        extended[(i, i)] += alpha;
    }
    let mut extended_coupling = Array2::zeros((width, r));
    extended_coupling.slice_mut(s![..m, ..]).assign(&projected);
    let mut bounds = ResponseBounds {
        lower_model,
        upper_model: BathModel::new(extended, extended_coupling)?,
        residual_directions: directions,
        residual_singular_values: singular,
        upper: lower.clone(),
        lower,
    };
    bounds.upper += &bounds.gap(shift)?;
    finite_matrix("bath response bound", &bounds.upper)?;
    Ok(bounds)
}
