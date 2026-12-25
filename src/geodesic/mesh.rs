//! Tangential retraction onto a geodesic mesh.
//!
//! Interior nodes move along the mesh tangent until each link has the length
//! the weights ask for. The ends stay where they are, so a harmonic cut and a
//! turning point are not moved by the mesh. The target `(1 - s) g(q)` keeps
//! the first-order change of a Newton step; a zero target is the mesh itself.
//!
//! The closest published construction is the string method, which moves a
//! path onto equal arc length by interpolation (E, Ren and Vanden-Eijnden,
//! J. Chem. Phys. 126, 164103 (2007), doi:10.1063/1.2720838). The step here is
//! a Newton correction of the chord-length constraints instead of that
//! interpolation.

use ndarray::{Array1, Array2, ArrayView1};
use rgsaddle::solve_dense;

use super::numeric::{dot, mv, stable_norm};
use crate::error::SaddleError;

struct Geometry {
    constraint: Array1<f64>,
    tangent: Vec<Array1<f64>>,
    left_unit: Vec<Array1<f64>>,
    right_unit: Vec<Array1<f64>>,
    left_weight: Vec<f64>,
    right_weight: Vec<f64>,
}

fn geometry(path: &[Array1<f64>], weights: &[f64]) -> Result<Geometry, SaddleError> {
    let n = path.len();
    if n < 3 || path[0].is_empty() || (!weights.is_empty() && weights.len() + 1 != n) {
        return Err(SaddleError::Invalid(
            "Compatible geodesic mesh geometry required".into(),
        ));
    }
    if weights
        .iter()
        .any(|weight| !(weight.is_finite() && *weight > 0.0))
    {
        return Err(SaddleError::Invalid(
            "Positive finite geodesic mesh weights required".into(),
        ));
    }
    let dimension = path[0].len();
    if path
        .iter()
        .any(|point| point.len() != dimension || point.iter().any(|v| !v.is_finite()))
    {
        return Err(SaddleError::Invalid(
            "Finite matching mesh coordinates required".into(),
        ));
    }
    let mut constraint = Array1::zeros(n - 2);
    let mut tangent = vec![Array1::zeros(dimension); n];
    let mut left_unit = vec![Array1::zeros(dimension); n];
    let mut right_unit = vec![Array1::zeros(dimension); n];
    let mut left_weight = vec![0.0; n];
    let mut right_weight = vec![0.0; n];
    for j in 1..n - 1 {
        let left = &path[j] - &path[j - 1];
        let right = &path[j + 1] - &path[j];
        let a = stable_norm(left.view());
        let b = stable_norm(right.view());
        if !(a > 0.0 && b > 0.0 && (a + b).is_finite()) {
            return Err(SaddleError::Invalid(
                "Distinct finite geodesic mesh links required".into(),
            ));
        }
        let (mut hm, mut hp) = if weights.is_empty() {
            (1.0, 1.0)
        } else {
            (weights[j - 1], weights[j])
        };
        let scale = hm.max(hp);
        hm /= scale;
        hp /= scale;
        if !(hm > 0.0 && hp > 0.0) {
            return Err(SaddleError::Invalid(
                "Resolved graded geodesic weights required".into(),
            ));
        }
        left_unit[j] = &left / a;
        right_unit[j] = &right / b;
        let direction = if weights.is_empty() {
            &left / a + &right / b
        } else {
            (&left * (hp / hm) + &right * (hm / hp)) / (hm + hp)
        };
        let norm = stable_norm(direction.view());
        if !(norm > 0.0 && norm.is_finite()) {
            return Err(SaddleError::Invalid(
                "Resolved geodesic mesh tangent required".into(),
            ));
        }
        tangent[j] = direction / norm;
        left_weight[j] = hm;
        right_weight[j] = hp;
        constraint[j - 1] = 2.0 * (hp * a - hm * b) / (hm + hp);
    }
    Ok(Geometry {
        constraint,
        tangent,
        left_unit,
        right_unit,
        left_weight,
        right_weight,
    })
}

/// Link-length constraints of a mesh, one per interior node.
pub fn geodesic_mesh_constraints(
    path: &[Array1<f64>],
    weights: &[f64],
) -> Result<Array1<f64>, SaddleError> {
    Ok(geometry(path, weights)?.constraint)
}

fn jacobian(data: &Geometry) -> Array2<f64> {
    let m = data.constraint.len();
    let mut jacobian = Array2::zeros((m, m));
    for row in 0..m {
        let j = row + 1;
        let hm = data.left_weight[j];
        let hp = data.right_weight[j];
        let sum = hm + hp;
        let mixed = &data.left_unit[j] * hp + &data.right_unit[j] * hm;
        jacobian[(row, row)] = 2.0 * dot(mixed.view(), data.tangent[j].view()) / sum;
        if row > 0 {
            jacobian[(row, row - 1)] =
                -2.0 * hp * dot(data.left_unit[j].view(), data.tangent[j - 1].view()) / sum;
        }
        if row + 1 < m {
            jacobian[(row, row + 1)] =
                -2.0 * hm * dot(data.right_unit[j].view(), data.tangent[j + 1].view()) / sum;
        }
    }
    jacobian
}

/// Move interior nodes along their tangents until the mesh constraints meet `target`.
///
/// `weights` is one positive value per link, or empty for equal links. `target`
/// has one value per interior node; `None` asks for a uniform mesh.
pub fn retract_geodesic_mesh(
    path: &[Array1<f64>],
    weights: &[f64],
    tolerance: f64,
    target: Option<ArrayView1<'_, f64>>,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(SaddleError::Invalid(
            "Positive mesh projection tolerance required".into(),
        ));
    }
    let mut current = path.to_vec();
    let mut data = geometry(&current, weights)?;
    let m = data.constraint.len();
    let goal = match target {
        None => Array1::zeros(m),
        Some(target) => target.to_owned(),
    };
    if goal.len() != m || goal.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::Invalid(
            "Finite matching mesh constraint target required".into(),
        ));
    }
    for _ in 0..32 {
        let residual = &data.constraint - &goal;
        let error = residual
            .iter()
            .fold(0.0_f64, |best, value| best.max(value.abs()));
        if error <= tolerance {
            return Ok(current);
        }
        let matrix = jacobian(&data);
        let step = match solve_dense(matrix.view(), (&residual * -1.0).view()) {
            Ok(step) => step,
            Err(SaddleError::Singular(_)) => {
                return Err(SaddleError::Invalid(
                    "Geodesic tangential mesh Jacobian is singular".into(),
                ));
            }
            Err(error) => return Err(error),
        };
        let corrected = &mv(matrix.view(), step.view()) + &residual;
        if step.iter().any(|v| !v.is_finite())
            || stable_norm(corrected.view()) > 1e-10 * stable_norm(residual.view()).max(1.0)
        {
            return Err(SaddleError::Invalid(
                "Unresolved geodesic mesh correction".into(),
            ));
        }
        if !line_search(&mut current, &mut data, weights, &goal, &step, error) {
            return Err(SaddleError::Invalid(
                "Geodesic mesh correction does not decrease the constraint".into(),
            ));
        }
    }
    Err(SaddleError::Invalid(
        "Geodesic mesh projection iteration limit".into(),
    ))
}

/// Halve the tangential step until the largest constraint falls.
fn line_search(
    current: &mut Vec<Array1<f64>>,
    data: &mut Geometry,
    weights: &[f64],
    goal: &Array1<f64>,
    step: &Array1<f64>,
    error: f64,
) -> bool {
    let mut scale = 1.0;
    for _ in 0..24 {
        let mut candidate = current.clone();
        for row in 0..step.len() {
            let displacement = &data.tangent[row + 1] * (scale * step[row]);
            candidate[row + 1] = &candidate[row + 1] + &displacement;
        }
        if let Ok(next) = geometry(&candidate, weights) {
            let defect = &next.constraint - goal;
            let next_error = defect
                .iter()
                .fold(0.0_f64, |best, value| best.max(value.abs()));
            if next_error < error {
                *current = candidate;
                *data = next;
                return true;
            }
        }
        scale *= 0.5;
    }
    false
}
