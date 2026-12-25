//! Zero-energy geodesic residual and its block Jacobian.
//!
//! An instanton is a shortest path of the Jacobi metric `ds sqrt(2 (V - E))`
//! (Anikin, Dobrokhotov and Katsnelson, Theoretical and Mathematical Physics
//! 188(2), 1210-1235 (2016), doi:10.1134/S0040577916080067). At zero energy the
//! geodesic equation on a polyline is `P grad V - 2 V kappa = 0`, with a mesh
//! term that keeps the nodes spaced. The same source states that instantons
//! are those shortest paths; it does not give this block Newton system. A
//! curve-shortening flow for the Jacobi metric in the classically allowed
//! region is given by Schwetlick and Zimmer (J. Chem. Phys. 130, 124106
//! (2009), doi:10.1063/1.3096294), which is a different region and a different
//! step.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsaddle::{solve_dense, solve_dense_matrix};

use super::numeric::{
    dot, eye, kahan_diff_of_products, mm, mv, norm, outer, projector, stacked_norm,
};
use crate::error::SaddleError;
use crate::gaussian_segment::{NormalModes, frobenius};
use crate::harmonic_reference::PotentialEvaluation;

/// Residual of a zero-energy geodesic, and the Jacobian when curvatures are supplied.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ZeroEnergyEvaluation {
    /// One block per node. The entrance holds the harmonic matching condition,
    /// an interior node the geodesic equation, and the last node the turning condition.
    pub residual: Vec<Array1<f64>>,
    /// Derivative of each residual with respect to the previous node. Empty without curvatures.
    pub lower: Vec<Array2<f64>>,
    /// Derivative with respect to the node itself. Empty without curvatures.
    pub diagonal: Vec<Array2<f64>>,
    /// Derivative with respect to the next node. Empty without curvatures.
    pub upper: Vec<Array2<f64>>,
    /// Largest transverse force, apart from the mesh term.
    pub force_residual: f64,
    /// Angular mismatch between the harmonic momentum and the entrance tangent.
    pub momentum_residual: f64,
    /// Distance of the entrance from the harmonic matching radius.
    pub radius_residual: f64,
    /// Largest mesh defect.
    pub mesh_residual: f64,
    /// `|V|` at the outer node. The contour sought there is `V = 0`.
    pub turning_energy_residual: f64,
    /// The harmonic momentum points along the first link.
    pub tail_points_outward: bool,
    /// The outer gradient points back along the last link.
    pub turning_points_inward: bool,
}

/// Sample `path` by arc length.
///
/// `weights` is one positive value per output link, or empty to keep one node
/// per input node. The ends are copied. Values on the new nodes are not.
pub fn regrid_geodesic_path(
    path: &[Array1<f64>],
    weights: &[f64],
) -> Result<Vec<Array1<f64>>, SaddleError> {
    if path.len() < 2 || path[0].is_empty() {
        return Err(SaddleError::Invalid(
            "A nonempty geodesic chart with two endpoints is required".into(),
        ));
    }
    let dimension = path[0].len();
    let mut arc = vec![0.0; path.len()];
    for (j, point) in path.iter().enumerate() {
        if point.len() != dimension || point.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::Invalid(
                "Finite matching geodesic chart coordinates required".into(),
            ));
        }
        if j > 0 {
            let length = norm((point - &path[j - 1]).view());
            if !(length > 0.0 && length.is_finite()) {
                return Err(SaddleError::Invalid(
                    "Distinct finite geodesic chart nodes required".into(),
                ));
            }
            arc[j] = arc[j - 1] + length;
        }
    }
    if !arc[path.len() - 1].is_finite() {
        return Err(SaddleError::Invalid(
            "Finite geodesic arclength required".into(),
        ));
    }
    let count = if weights.is_empty() {
        path.len()
    } else {
        weights.len() + 1
    };
    let scale = weights.iter().copied().fold(1.0_f64, f64::max);
    let mut fraction = vec![0.0; count];
    for j in 1..count {
        let weight = if weights.is_empty() {
            1.0
        } else {
            weights[j - 1]
        };
        if !(weight > 0.0 && weight.is_finite()) {
            return Err(SaddleError::Invalid(
                "Positive finite geodesic sampling weights required".into(),
            ));
        }
        fraction[j] = fraction[j - 1] + weight / scale;
        if !(fraction[j] > fraction[j - 1] && fraction[j].is_finite()) {
            return Err(SaddleError::Invalid(
                "Resolved positive geodesic sampling fractions required".into(),
            ));
        }
    }
    let mut result = vec![Array1::zeros(dimension); count];
    result[0] = path[0].clone();
    result[count - 1] = path[path.len() - 1].clone();
    for j in 1..count - 1 {
        let target = arc[path.len() - 1] * (fraction[j] / fraction[count - 1]);
        let upper = arc
            .iter()
            .position(|value| *value > target)
            .unwrap_or(arc.len());
        let right = upper.min(path.len() - 1);
        let left = right - 1;
        let t = (target - arc[left]) / (arc[right] - arc[left]);
        result[j] = &path[left] * (1.0 - t) + &path[right] * t;
    }
    Ok(result)
}

/// Graded tangent and curvature at one interior node.
pub(super) struct MeshFrame {
    pub tangent: Array1<f64>,
    pub curvature: Array1<f64>,
    pub speed: f64,
    pub left: f64,
    pub right: f64,
}

pub(super) fn mesh_frame(
    previous: ArrayView1<'_, f64>,
    point: ArrayView1<'_, f64>,
    next: ArrayView1<'_, f64>,
    mut left: f64,
    mut right: f64,
) -> Result<MeshFrame, SaddleError> {
    let scale = left.max(right);
    left /= scale;
    right /= scale;
    let first = (&(&point.to_owned() - &previous) * (right / left)
        + &(&next.to_owned() - &point) * (left / right))
        / (left + right);
    let second = (&(&next.to_owned() - &point) / right - &(&point.to_owned() - &previous) / left)
        * (2.0 / (left + right));
    let speed = norm(first.view());
    if !(speed > 0.0 && speed.is_finite()) || second.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::Invalid(
            "Resolved graded geodesic derivative required".into(),
        ));
    }
    let tangent = &first / speed;
    let curvature = (&second - &(&tangent * dot(tangent.view(), second.view()))) / (speed * speed);
    if curvature.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::Invalid(
            "Finite graded geodesic curvature required".into(),
        ));
    }
    Ok(MeshFrame {
        tangent,
        curvature,
        speed,
        left,
        right,
    })
}

/// Residual, and the Jacobian when `search_hessians` is non-empty.
///
/// `positive_well_root` is the symmetric square root of the mass-weighted
/// curvature at the well. Energies are measured from that well. Every node
/// except the outer one must lie where the energy is positive. `mesh_weights`
/// is empty for equal links and otherwise one positive weight per link.
pub fn evaluate_zero_energy_geodesic(
    positive_well_root: ArrayView2<'_, f64>,
    radius: f64,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    mesh_stiffness: f64,
    search_hessians: &[Array2<f64>],
    mesh_weights: &[f64],
) -> Result<ZeroEnergyEvaluation, SaddleError> {
    let n = path.len();
    let dimension = positive_well_root.nrows();
    if n < 3 || native.len() != n || (!search_hessians.is_empty() && search_hessians.len() != n) {
        return Err(SaddleError::Invalid(
            "Matching geodesic nodes and native values required".into(),
        ));
    }
    NormalModes::new(positive_well_root, "harmonic well root")?;
    if !(radius > 0.0 && radius.is_finite() && mesh_stiffness > 0.0 && mesh_stiffness.is_finite()) {
        return Err(SaddleError::Invalid(
            "Positive geodesic radius and mesh scale required".into(),
        ));
    }
    if !mesh_weights.is_empty() && mesh_weights.len() + 1 != n {
        return Err(SaddleError::Invalid(
            "One graded mesh weight per geodesic link required".into(),
        ));
    }
    if mesh_weights
        .iter()
        .any(|weight| !(weight.is_finite() && *weight > 0.0))
    {
        return Err(SaddleError::Invalid(
            "Positive finite geodesic mesh weights required".into(),
        ));
    }
    check_nodes(path, native, search_hessians, dimension)?;
    let (lengths, unit) = links(path)?;
    let mut out = ZeroEnergyEvaluation {
        residual: vec![Array1::zeros(dimension); n],
        lower: Vec::new(),
        diagonal: Vec::new(),
        upper: Vec::new(),
        force_residual: 0.0,
        momentum_residual: 0.0,
        radius_residual: 0.0,
        mesh_residual: 0.0,
        turning_energy_residual: 0.0,
        tail_points_outward: false,
        turning_points_inward: false,
    };
    if !search_hessians.is_empty() {
        out.lower = vec![Array2::zeros((dimension, dimension)); n];
        out.diagonal.clone_from(&out.lower);
        out.upper.clone_from(&out.lower);
    }
    entrance(
        &mut out,
        positive_well_root,
        radius,
        path,
        native,
        search_hessians,
        &lengths,
        &unit,
    )?;
    for j in 1..n - 1 {
        interior(
            &mut out,
            j,
            path,
            native,
            search_hessians,
            mesh_weights,
            mesh_stiffness,
            &lengths,
            &unit,
        )?;
    }
    turning(&mut out, path, native, search_hessians, &lengths, &unit);
    if out
        .residual
        .iter()
        .any(|row| row.iter().any(|value| !value.is_finite()))
    {
        return Err(SaddleError::NonFinite("geodesic residual"));
    }
    Ok(out)
}

fn check_nodes(
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: &[Array2<f64>],
    dimension: usize,
) -> Result<(), SaddleError> {
    for (j, (point, value)) in path.iter().zip(native).enumerate() {
        if point.len() != dimension
            || point.iter().any(|entry| !entry.is_finite())
            || value.gradient.len() != dimension
            || value.gradient.iter().any(|entry| !entry.is_finite())
            || !value.energy.is_finite()
        {
            return Err(SaddleError::Invalid("Invalid native geodesic point".into()));
        }
        if j + 1 < path.len() && !(value.energy.is_finite() && value.energy > 0.0) {
            return Err(SaddleError::Invalid(
                "Interior geodesic nodes must remain in the forbidden region".into(),
            ));
        }
        if !hessians.is_empty() {
            let hessian = &hessians[j];
            let skew = frobenius((hessian - &hessian.t()).view());
            if hessian.dim() != (dimension, dimension)
                || hessian.iter().any(|entry| !entry.is_finite())
                || skew >= 1e-12 * frobenius(hessian.view()).max(1.0)
            {
                return Err(SaddleError::Invalid(
                    "Invalid geodesic search curvature".into(),
                ));
            }
        }
    }
    Ok(())
}

fn links(path: &[Array1<f64>]) -> Result<(Vec<f64>, Vec<Array1<f64>>), SaddleError> {
    let mut lengths = Vec::with_capacity(path.len() - 1);
    let mut unit = Vec::with_capacity(path.len() - 1);
    for j in 0..path.len() - 1 {
        let delta = &path[j + 1] - &path[j];
        let length = norm(delta.view());
        if !(length > 0.0 && length.is_finite()) {
            return Err(SaddleError::Invalid(
                "Distinct finite geodesic nodes required".into(),
            ));
        }
        unit.push(&delta / length);
        lengths.push(length);
    }
    Ok((lengths, unit))
}

#[allow(clippy::too_many_arguments)]
fn entrance(
    out: &mut ZeroEnergyEvaluation,
    omega: ArrayView2<'_, f64>,
    radius: f64,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: &[Array2<f64>],
    lengths: &[f64],
    unit: &[Array1<f64>],
) -> Result<(), SaddleError> {
    let dimension = path[0].len();
    let r = norm(path[0].view());
    if !(r > 0.0 && r.is_finite()) {
        return Err(SaddleError::Invalid(
            "Nonzero harmonic matching cut required".into(),
        ));
    }
    let radial = &path[0] / r;
    let tangent = &unit[0];
    let radial_projector = projector(radial.view());
    let radicand = 2.0 * native[0].energy;
    if !(radicand > 0.0 && radicand.is_finite()) {
        return Err(SaddleError::Invalid(
            "Entrance momentum radicand is not finite and positive".into(),
        ));
    }
    let momentum_scale = radicand.sqrt();
    let frequency = omega.diag().sum() / dimension as f64;
    let momentum = &mv(omega, path[0].view()) - &(tangent * momentum_scale);
    let angular = mv(radial_projector.view(), momentum.view());
    out.residual[0] = &angular + &(&radial * (frequency * (r - radius)));
    out.momentum_residual = norm(angular.view());
    out.radius_residual = (r - radius).abs();
    out.tail_points_outward = dot(mv(omega, path[0].view()).view(), tangent.view()) > 0.0;
    if hessians.is_empty() {
        return Ok(());
    }
    let identity = eye(dimension);
    let tangent_projector = projector(tangent.view());
    for side in 0..2 {
        let on_node = if side == 0 { 1.0 } else { 0.0 };
        let dq = &identity * on_node;
        let dr = &mm(radial_projector.view(), dq.view()) / r;
        let sign = if side == 0 { -1.0 } else { 1.0 };
        let dt = &tangent_projector * (sign / lengths[0]);
        let gradient_row = mv(dq.t(), native[0].gradient.view());
        let dm = &mm(omega, dq.view())
            - &(&outer(tangent.view(), gradient_row.view()) / momentum_scale)
            - &(&dt * momentum_scale);
        let coupling = &identity * dot(momentum.view(), radial.view())
            + &outer(radial.view(), momentum.view());
        let radial_term = &mm(outer(radial.view(), radial.view()).view(), dq.view()) * frequency
            + &dr * (frequency * (r - radius));
        let block = &mm(radial_projector.view(), dm.view()) - &mm(coupling.view(), dr.view())
            + &radial_term;
        if side == 0 {
            out.diagonal[0] = block;
        } else {
            out.upper[0] = block;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn interior(
    out: &mut ZeroEnergyEvaluation,
    j: usize,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: &[Array2<f64>],
    mesh_weights: &[f64],
    stiffness: f64,
    lengths: &[f64],
    unit: &[Array1<f64>],
) -> Result<(), SaddleError> {
    let dimension = path[0].len();
    let a = lengths[j - 1];
    let b = lengths[j];
    let sum = a + b;
    let u = &unit[j - 1];
    let v = &unit[j];
    let both = u + v;
    let both_norm = norm(both.view());
    if !(both_norm.is_finite() && both_norm > 1e-12) {
        return Err(SaddleError::Invalid(
            "Geodesic links cannot reverse at an interior node".into(),
        ));
    }
    let mut tangent = &both / both_norm;
    let mut kappa = (v - u) * (2.0 / sum);
    let mut mesh = a - b;
    let mut graded = None;
    if !mesh_weights.is_empty() {
        let frame = mesh_frame(
            path[j - 1].view(),
            path[j].view(),
            path[j + 1].view(),
            mesh_weights[j - 1],
            mesh_weights[j],
        )?;
        tangent = frame.tangent.clone();
        kappa = frame.curvature.clone();
        mesh = 2.0 * kahan_diff_of_products(frame.right, a, frame.left, b)
            / (frame.left + frame.right);
        graded = Some(frame);
    }
    let gradient = &native[j].gradient;
    let tangential = projector(tangent.view());
    let force = &mv(tangential.view(), gradient.view()) - &(&kappa * (2.0 * native[j].energy));
    out.force_residual = out.force_residual.max(norm(force.view()));
    out.mesh_residual = out.mesh_residual.max(mesh.abs());
    out.residual[j] = &force + &(&tangent * (stiffness * mesh));
    if hessians.is_empty() {
        return Ok(());
    }
    let identity = eye(dimension);
    for side in -1..=1 {
        let (prev, here, next) = side_masks(dimension, side);
        let du = mm((&projector(u.view()) / a).view(), (&here - &prev).view());
        let dv = mm((&projector(v.view()) / b).view(), (&next - &here).view());
        let mut dt = mm(tangential.view(), (&du + &dv).view()) / both_norm;
        let mut dc = row_through((&here - &prev).view(), u.view())
            - row_through((&next - &here).view(), v.view());
        let mut dk = (&dv - &du) * (2.0 / sum);
        if graded.is_none() {
            let dl = row_through((&here - &prev).view(), u.view())
                + row_through((&next - &here).view(), v.view());
            dk = &dk - &outer(kappa.view(), dl.view()) / sum;
        }
        if let Some(frame) = &graded {
            let (hm, hp, speed) = (frame.left, frame.right, frame.speed);
            let dw = (&(&here - &prev) * (hp / hm) + &(&next - &here) * (hm / hp)) / (hm + hp);
            let dz = (&(&next - &here) / hp - &(&here - &prev) / hm) * (2.0 / (hm + hp));
            let second = (&(&path[j + 1] - &path[j]) / hp - &(&path[j] - &path[j - 1]) / hm)
                * (2.0 / (hm + hp));
            dt = mm(tangential.view(), dw.view()) / speed;
            let curvature_dt = &identity * dot(second.view(), tangent.view())
                + &outer(tangent.view(), second.view());
            dk = (&mm(tangential.view(), dz.view()) - &mm(curvature_dt.view(), dt.view()))
                / (speed * speed)
                - &outer(kappa.view(), mv(dw.t(), tangent.view()).view()) * (2.0 / speed);
            dc = (row_through((&here - &prev).view(), u.view()) * hp
                - row_through((&next - &here).view(), v.view()) * hm)
                * (2.0 / (hm + hp));
        }
        let hessian_term = mm(
            mm(tangential.view(), hessians[j].view()).view(),
            here.view(),
        );
        let force_dt = &identity * dot(gradient.view(), tangent.view())
            + &outer(tangent.view(), gradient.view());
        let block = &hessian_term
            - &mm(force_dt.view(), dt.view())
            - &mm(outer(kappa.view(), gradient.view()).view(), here.view()) * 2.0
            - &dk * (2.0 * native[j].energy)
            + &(outer(tangent.view(), dc.view()) + &dt * mesh) * stiffness;
        match side {
            -1 => out.lower[j] = block,
            0 => out.diagonal[j] = block,
            _ => out.upper[j] = block,
        }
    }
    Ok(())
}

fn side_masks(dimension: usize, side: i32) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let mask = |active| eye(dimension) * if active { 1.0 } else { 0.0 };
    (mask(side == -1), mask(side == 0), mask(side == 1))
}

/// Column form of `vector^T * matrix`.
fn row_through(matrix: ArrayView2<'_, f64>, vector: ArrayView1<'_, f64>) -> Array1<f64> {
    mv(matrix.t(), vector)
}

fn turning(
    out: &mut ZeroEnergyEvaluation,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: &[Array2<f64>],
    lengths: &[f64],
    unit: &[Array1<f64>],
) {
    let last = path.len() - 1;
    let dimension = path[0].len();
    let tangent = &unit[last - 1];
    let gradient = &native[last].gradient;
    let tangential = projector(tangent.view());
    let length = lengths[last - 1];
    let energy = native[last].energy;
    let transverse = mv(tangential.view(), gradient.view());
    out.residual[last] = &transverse + &(tangent * (energy / length));
    out.force_residual = out.force_residual.max(norm(transverse.view()));
    out.turning_energy_residual = energy.abs();
    out.turning_points_inward = dot(gradient.view(), tangent.view()) < 0.0;
    if hessians.is_empty() {
        return;
    }
    let identity = eye(dimension);
    for side in 0..2 {
        let here = &identity * if side == 1 { 1.0 } else { 0.0 };
        let delta = &identity * if side == 1 { 1.0 } else { -1.0 };
        let dt = mm(tangential.view(), delta.view()) / length;
        let dl = row_through(delta.view(), tangent.view());
        let middle = &identity * (-dot(gradient.view(), tangent.view()) + energy / length)
            - &outer(tangent.view(), gradient.view());
        let end = mv(here.t(), gradient.view()) / length - &dl * (energy / (length * length));
        let block = &mm(
            mm(tangential.view(), hessians[last].view()).view(),
            here.view(),
        ) + &mm(middle.view(), dt.view())
            + &outer(tangent.view(), end.view());
        if side == 0 {
            out.lower[last] = block;
        } else {
            out.diagonal[last] = block;
        }
    }
}

/// Newton step of a residual whose blocks were stored.
///
/// The blocks are eliminated along the path. A pivot that is singular to
/// rounding is [`SaddleError::Solver`]. So is a step that leaves more than `1e-8`
/// of the larger of the residual and one in the original equations.
pub fn solve_zero_energy_geodesic_step(
    state: &ZeroEnergyEvaluation,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let n = state.residual.len();
    if n < 3 || state.lower.len() != n || state.diagonal.len() != n || state.upper.len() != n {
        return Err(SaddleError::Invalid(
            "Geodesic Jacobian blocks required".into(),
        ));
    }
    let dimension = state.residual[0].len();
    if dimension == 0 {
        return Err(SaddleError::Invalid(
            "Nonempty geodesic metric required".into(),
        ));
    }
    for j in 0..n {
        if state.residual[j].len() != dimension
            || state.residual[j].iter().any(|value| !value.is_finite())
        {
            return Err(SaddleError::Invalid(
                "Invalid geodesic Newton source".into(),
            ));
        }
        for block in [&state.lower[j], &state.diagonal[j], &state.upper[j]] {
            if block.dim() != (dimension, dimension) || block.iter().any(|value| !value.is_finite())
            {
                return Err(SaddleError::Invalid("Invalid geodesic Newton block".into()));
            }
        }
    }
    let mut forward = vec![Array2::zeros((dimension, dimension)); n];
    let mut rhs: Vec<Array1<f64>> = Vec::with_capacity(n);
    for j in 0..n {
        let mut pivot = state.diagonal[j].clone();
        let mut source = &state.residual[j] * -1.0;
        if j > 0 {
            pivot = &pivot - &mm(state.lower[j].view(), forward[j - 1].view());
            source = &source - &mv(state.lower[j].view(), rhs[j - 1].view());
        }
        let unresolved = |_| SaddleError::Solver("Unresolved geodesic block pivot".into());
        rhs.push(solve_dense(pivot.view(), source.view()).map_err(unresolved)?);
        if j + 1 < n {
            forward[j] =
                solve_dense_matrix(pivot.view(), state.upper[j].view()).map_err(unresolved)?;
        }
    }
    let mut step = vec![Array1::zeros(dimension); n];
    step[n - 1] = rhs[n - 1].clone();
    for j in (0..n - 1).rev() {
        step[j] = &rhs[j] - &mv(forward[j].view(), step[j + 1].view());
    }
    let mut equation = Vec::with_capacity(n);
    for j in 0..n {
        let mut residual = &mv(state.diagonal[j].view(), step[j].view()) + &state.residual[j];
        if j > 0 {
            residual = &residual + &mv(state.lower[j].view(), step[j - 1].view());
        }
        if j + 1 < n {
            residual = &residual + &mv(state.upper[j].view(), step[j + 1].view());
        }
        equation.push(residual);
    }
    let error = stacked_norm(&equation);
    let scale = stacked_norm(&state.residual);
    if !error.is_finite() || error > 1e-8 * scale.max(1.0) {
        return Err(SaddleError::Solver(
            "Geodesic step fails its original block equations".into(),
        ));
    }
    Ok(step)
}
