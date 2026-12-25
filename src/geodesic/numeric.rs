//! Products and norms shared by the geodesic steps.
//!
//! Dots, Euclidean norms and matrix products come from `rgmin::vecops`.
//! The scaled norm is the Blue norm from `rgsafemath-core`: a mesh link can be
//! short beside a long one, and a plain sum of squares then overflows or
//! loses the short link.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rgmin::vecops::{self, gemm, gemv};
use rgsafemath_core::{blue_norm2, two_prod_fma};

pub(super) fn dot(x: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>) -> f64 {
    vecops::dot(x, y)
}

pub(super) fn norm(x: ArrayView1<'_, f64>) -> f64 {
    vecops::nrm2(x)
}

pub(super) fn stable_norm(x: ArrayView1<'_, f64>) -> f64 {
    match x.as_slice() {
        Some(entries) => blue_norm2(entries),
        None => blue_norm2(&x.to_vec()),
    }
}

/// One scaled norm of every component, in node order.
///
/// The pivot check compares this with the source of the same block equations.
/// A per-node norm would hide a large node behind the scaling of a small one.
pub(super) fn stacked_norm(rows: &[Array1<f64>]) -> f64 {
    let mut entries = Vec::new();
    for row in rows {
        entries.extend(row.iter().copied());
    }
    blue_norm2(&entries)
}

pub(super) fn mv(matrix: ArrayView2<'_, f64>, vector: ArrayView1<'_, f64>) -> Array1<f64> {
    gemv(matrix, vector)
}

pub(super) fn mm(left: ArrayView2<'_, f64>, right: ArrayView2<'_, f64>) -> Array2<f64> {
    gemm(left, right)
}

pub(super) fn outer(column: ArrayView1<'_, f64>, row: ArrayView1<'_, f64>) -> Array2<f64> {
    let column = column.insert_axis(Axis(1));
    let row = row.insert_axis(Axis(0));
    gemm(column, row)
}

pub(super) fn eye(dimension: usize) -> Array2<f64> {
    Array2::eye(dimension)
}

pub(super) fn projector(tangent: ArrayView1<'_, f64>) -> Array2<f64> {
    eye(tangent.len()) - outer(tangent, tangent)
}

/// `a b - c d` with the rounding of the second product put back.
///
/// The graded mesh residual is a difference of two products of a weight and a
/// length. Those products are close, and subtracting them after rounding
/// cancels the digits the constraint is made of.
pub(super) fn kahan_diff_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let (product, error) = two_prod_fma(c, d);
    a.mul_add(b, -product) - error
}
