//! Imaginary-time response of a harmonic bath, with subspace bounds.
//!
//! A bath of stiffness `A` coupled by `C` contributes
//! `C^T (A + s I)^{-1} C` at a positive shift `s`. The same quantity is the
//! transfer function of the Hamiltonian embedding whose state is `(u, p)`:
//! the drift has blocks `(0, -I; A, 0)`, the input applies `C` to the
//! momenta, and the output reads `C^T u`. That embedding is the linear bath,
//! not a colored-noise thermostat.
//!
//! `bound_response` is the Galerkin lower bound and the residual completion
//! of the C++ unit. The header states the algorithm and names no paper. The
//! resolvent itself is the bath term eliminated by Caldeira and Leggett,
//! Ann. Phys. 149, 374 (1983), doi:10.1016/0003-4916(83)90202-6.
//!
//! The thin residual factor is the symmetric spectrum of `R^T R`. Its
//! singular vectors are defined up to signs and order; the upper response is
//! unchanged by that freedom. Singular values are returned ascending.

use ndarray::{Array1, Array2};

use crate::bath_linalg::{
    add_diagonal, checked_gemm, checked_gemv, column_norm, eigh, finite_matrix, frobenius, invalid,
    partial_pivot_solve, shape, spd_solve, symmetrize,
};
use crate::error::SaddleError;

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
            stiffness: symmetrize(&stiffness),
            coupling,
        })
    }

    /// `C^T (A + shift I)^{-1} C`, symmetrized.
    pub fn response(&self, shift: f64) -> Result<Array2<f64>, SaddleError> {
        if !shift.is_finite() {
            return Err(SaddleError::NonFinite("bath response shift"));
        }
        let shifted = add_diagonal(&self.stiffness, shift);
        let solved = spd_solve(&shifted, &self.coupling).map_err(|error| match error {
            SaddleError::Invalid(_) | SaddleError::Singular(_) => {
                invalid("positive shifted bath stiffness required")
            }
            other => other,
        })?;
        let product = checked_gemm(self.coupling.t(), solved.view())?;
        let response = symmetrize(&product);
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
        let solved = partial_pivot_solve(&pencil, &input)?;
        let mut transfer = Array2::zeros((r, r));
        for a in 0..r {
            for b in 0..r {
                let mut sum = 0.0;
                for i in 0..n {
                    sum += self.coupling[(i, a)] * solved[(i, b)];
                }
                transfer[(a, b)] = sum;
            }
        }
        finite_matrix("bath transfer", &transfer)?;
        Ok(symmetrize(&transfer))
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
    // The same acceptance width as the C++ unit: 256 eps times the dimension.
    let epsilon = 256.0 * f64::EPSILON * n as f64;
    let gram = checked_gemm(basis.t(), basis.view())?;
    let mut defect = gram;
    for i in 0..m {
        defect[(i, i)] -= 1.0;
    }
    if frobenius(&defect) > epsilon {
        return Err(invalid("orthonormal bath response basis required"));
    }
    let projected = checked_gemm(basis.t(), coupling.view())?;
    let reconstructed = checked_gemm(basis.view(), projected.view())?;
    for column in 0..r {
        let mut missing = coupling.column(column).to_owned();
        for row in 0..n {
            missing[row] -= reconstructed[(row, column)];
        }
        let missing_norm = blue_column(&missing);
        if missing_norm > epsilon * column_norm(&coupling, column) {
            return Err(invalid("bath coupling lies outside the supplied basis"));
        }
    }
    let mut reduced = symmetrize(&checked_gemm(basis.t(), action.view())?);
    let operator_scale = frobenius(&action);
    let skew = {
        let product = checked_gemm(basis.t(), action.view())?;
        let mut gap = product.clone();
        for i in 0..m {
            for j in 0..m {
                gap[(i, j)] -= product[(j, i)];
            }
        }
        frobenius(&gap)
    };
    if skew > epsilon * operator_scale {
        return Err(invalid("self-adjoint bath operator actions required"));
    }
    reduced = symmetrize(&reduced);
    let shifted_ritz = add_diagonal(&reduced, -alpha);
    let (ritz_values, ritz_vectors) = eigh(&shifted_ritz)?;
    let tolerance = epsilon * operator_scale.max(alpha.abs());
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
    let projected_action = checked_gemm(basis.view(), reduced.view())?;
    residual -= &projected_action;
    for _ in 0..2 {
        let coefficients = checked_gemm(basis.t(), residual.view())?;
        residual -= &checked_gemm(basis.view(), coefficients.view())?;
    }
    let gram_residual = checked_gemm(residual.t(), residual.view())?;
    let (gram_values, right_vectors) = eigh(&gram_residual)?;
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
            let column = checked_gemv(residual.view(), right_vectors.column(i))?;
            for row in 0..n {
                directions[(row, i)] = column[row] / singular[i];
            }
        }
    }
    let mut inverse = vec![0.0; m];
    for j in 0..m {
        if ritz_values[j] > tolerance {
            inverse[j] = 1.0 / ritz_values[j];
        } else {
            let coupled = checked_gemv(factor.view(), ritz_vectors.column(j))?;
            let coupled_norm = blue_column(&coupled);
            if coupled_norm > epsilon * operator_scale {
                return Err(invalid(
                    "bath residual leaves the supported stiffness range",
                ));
            }
        }
    }
    let mut pseudoinverse = Array2::zeros((m, m));
    for j in 0..m {
        if inverse[j] == 0.0 {
            continue;
        }
        for row in 0..m {
            for column in 0..m {
                pseudoinverse[(row, column)] +=
                    ritz_vectors[(row, j)] * inverse[j] * ritz_vectors[(column, j)];
            }
        }
    }
    let width = 2 * m;
    let mut extended = Array2::zeros((width, width));
    for i in 0..m {
        for j in 0..m {
            extended[(i, j)] = reduced[(i, j)];
            extended[(m + i, j)] = factor[(i, j)];
            extended[(i, m + j)] = factor[(j, i)];
        }
    }
    let middle = checked_gemm(factor.view(), pseudoinverse.view())?;
    let corner = checked_gemm(middle.view(), factor.t())?;
    for i in 0..m {
        for j in 0..m {
            extended[(m + i, m + j)] = corner[(i, j)];
        }
        extended[(m + i, m + i)] += alpha;
    }
    let mut extended_coupling = Array2::zeros((width, r));
    for i in 0..m {
        for j in 0..r {
            extended_coupling[(i, j)] = projected[(i, j)];
        }
    }
    let upper_model = BathModel::new(extended, extended_coupling)?;
    let upper = upper_model.response(shift)?;
    Ok(ResponseBounds {
        lower_model,
        upper_model,
        residual_directions: directions,
        residual_singular_values: singular,
        lower,
        upper,
    })
}

fn blue_column(column: &Array1<f64>) -> f64 {
    match column.as_slice() {
        Some(entries) => rgsafemath_core::blue_norm2(entries),
        None => rgsafemath_core::blue_norm2(&column.iter().copied().collect::<Vec<_>>()),
    }
}
