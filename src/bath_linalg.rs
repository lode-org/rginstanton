//! Shared factorizations for a harmonic bath.
//!
//! Symmetric products and dots go through `rgmin::vecops`. A symmetric
//! spectrum goes through `rgmin::small_eigen::symmetric_eigh`. A positive
//! definite solve goes through `rgsafemath_core::spd_solve_refine`. The
//! triangular factor of that solve is not returned, so a logarithm of a
//! determinant is the compensated sum of the logarithms of the eigenvalues.
//! The Hamiltonian bath pencil is nonsymmetric; neither crate factors a
//! general matrix, so the partial-pivot solve below stays private.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::small_eigen::symmetric_eigh;
use rgmin::vecops::{dot, gemm, gemv};
use rgsafemath_core::{blue_norm2, spd_solve_refine};

use crate::error::SaddleError;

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

pub(crate) fn square(name: &str, matrix: &Array2<f64>) -> Result<usize, SaddleError> {
    let (rows, columns) = matrix.dim();
    if rows == 0 || rows != columns {
        return Err(shape(format!("{name} must be a nonempty square matrix")));
    }
    Ok(rows)
}

pub(crate) fn row_major(matrix: &Array2<f64>) -> Vec<f64> {
    if matrix.is_standard_layout()
        && let Some(slice) = matrix.as_slice_memory_order()
    {
        return slice.to_vec();
    }
    matrix.iter().copied().collect()
}

pub(crate) fn frobenius(matrix: &Array2<f64>) -> f64 {
    blue_norm2(&row_major(matrix))
}

pub(crate) fn column_norm(matrix: &Array2<f64>, column: usize) -> f64 {
    let entries: Vec<f64> = matrix.column(column).iter().copied().collect();
    blue_norm2(&entries)
}

pub(crate) fn symmetrize(matrix: &Array2<f64>) -> Array2<f64> {
    let (rows, columns) = matrix.dim();
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        0.5 * (matrix[(i, j)] + matrix[(j, i)])
    })
}

pub(crate) fn checked_dot(
    left: ArrayView1<f64>,
    right: ArrayView1<f64>,
) -> Result<f64, SaddleError> {
    if left.len() != right.len() {
        return Err(shape("a dot product needs vectors of one length"));
    }
    Ok(dot(left, right))
}

pub(crate) fn checked_gemv(
    matrix: ArrayView2<f64>,
    vector: ArrayView1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    if matrix.ncols() != vector.len() {
        return Err(shape(
            "a matrix-vector product needs matching inner dimensions",
        ));
    }
    Ok(gemv(matrix, vector))
}

pub(crate) fn checked_gemm(
    left: ArrayView2<f64>,
    right: ArrayView2<f64>,
) -> Result<Array2<f64>, SaddleError> {
    if left.ncols() != right.nrows() {
        return Err(shape("a matrix product needs matching inner dimensions"));
    }
    Ok(gemm(left, right))
}

/// Eigenvalues ascending, and eigenvectors in columns of the same order.
pub(crate) fn eigh(matrix: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), SaddleError> {
    let n = square("a symmetric factor", matrix)?;
    finite_matrix("symmetric factor", matrix)?;
    let symmetric = symmetrize(matrix);
    let solved = symmetric_eigh(&row_major(&symmetric), n)
        .map_err(|error| SaddleError::Solver(format!("symmetric spectrum failed: {error}")))?;
    let vectors = Array2::from_shape_vec((n, n), solved.vectors)
        .map_err(|_| shape("symmetric spectrum returned the wrong number of entries"))?;
    Ok((solved.values, vectors))
}

/// Solves `A X = B` for a positive definite `A`.
pub(crate) fn spd_solve(
    matrix: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, SaddleError> {
    let n = square("a positive definite factor", matrix)?;
    finite_matrix("positive definite factor", matrix)?;
    finite_matrix("positive definite right-hand side", rhs)?;
    if rhs.nrows() != n || rhs.ncols() == 0 {
        return Err(shape(
            "a positive definite solve needs one right-hand side per row",
        ));
    }
    let nrhs = rhs.ncols();
    let rhs_entries = row_major(rhs);
    let mut solution = rhs_entries.clone();
    let solved = spd_solve_refine(
        &row_major(&symmetrize(matrix)),
        &rhs_entries,
        &mut solution,
        n,
        nrhs,
        3,
        16.0 * f64::EPSILON,
    );
    match solved {
        Ok(_) => Array2::from_shape_vec((n, nrhs), solution)
            .map_err(|_| shape("a positive definite solve changed its shape")),
        Err(rgsafemath_core::ExactGevError::Shape) => Err(shape(
            "a positive definite solve was given inconsistent dimensions",
        )),
        Err(rgsafemath_core::ExactGevError::NonFinite) => {
            Err(SaddleError::NonFinite("positive definite solve"))
        }
        Err(rgsafemath_core::ExactGevError::NonPositiveOverlap) => {
            Err(invalid("positive definite factor required"))
        }
        Err(rgsafemath_core::ExactGevError::PivotBreakdown(column)) => {
            Err(SaddleError::Singular(column))
        }
        Err(rgsafemath_core::ExactGevError::NotConverged) => Err(SaddleError::Solver(
            "positive definite solve did not converge".into(),
        )),
    }
}

/// Solves `A X = B` with partial pivoting. The factor is not symmetric.
pub(crate) fn partial_pivot_solve(
    matrix: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, SaddleError> {
    let n = square("a linear factor", matrix)?;
    finite_matrix("linear factor", matrix)?;
    finite_matrix("linear right-hand side", rhs)?;
    if rhs.nrows() != n || rhs.ncols() == 0 {
        return Err(shape("a linear solve needs one right-hand side per row"));
    }
    let nrhs = rhs.ncols();
    let mut lu = row_major(matrix);
    let mut x = row_major(rhs);
    let scale = blue_norm2(&lu).max(1.0);
    let pivot_floor = 256.0 * f64::EPSILON * scale;
    for k in 0..n {
        let mut pivot_row = k;
        let mut best = lu[k * n + k].abs();
        for row in (k + 1)..n {
            let value = lu[row * n + k].abs();
            if value > best {
                best = value;
                pivot_row = row;
            }
        }
        if !best.is_finite() || best <= pivot_floor {
            return Err(SaddleError::Singular(k));
        }
        if pivot_row != k {
            for column in 0..n {
                lu.swap(k * n + column, pivot_row * n + column);
            }
            for column in 0..nrhs {
                x.swap(k * nrhs + column, pivot_row * nrhs + column);
            }
        }
        let pivot = lu[k * n + k];
        for row in (k + 1)..n {
            let factor = lu[row * n + k] / pivot;
            lu[row * n + k] = factor;
            for column in (k + 1)..n {
                lu[row * n + column] -= factor * lu[k * n + column];
            }
            for column in 0..nrhs {
                x[row * nrhs + column] -= factor * x[k * nrhs + column];
            }
        }
    }
    for column in 0..nrhs {
        for row in (0..n).rev() {
            let mut sum = x[row * nrhs + column];
            for k in (row + 1)..n {
                sum -= lu[row * n + k] * x[k * nrhs + column];
            }
            x[row * nrhs + column] = sum / lu[row * n + row];
        }
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("linear solve"));
    }
    Array2::from_shape_vec((n, nrhs), x).map_err(|_| shape("a linear solve changed its shape"))
}

pub(crate) fn outer(left: ArrayView1<f64>, right: ArrayView1<f64>) -> Array2<f64> {
    Array2::from_shape_fn((left.len(), right.len()), |(i, j)| left[i] * right[j])
}

pub(crate) fn eye(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| if i == j { 1.0 } else { 0.0 })
}

pub(crate) fn add_diagonal(matrix: &Array2<f64>, shift: f64) -> Array2<f64> {
    let mut shifted = matrix.clone();
    for index in 0..matrix.nrows().min(matrix.ncols()) {
        shifted[(index, index)] += shift;
    }
    shifted
}
