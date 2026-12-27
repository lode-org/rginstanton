//! Whether a surface with one mass per coordinate is that of a free molecule.

use ndarray::{Array2, ArrayView1};

use super::action::l2;
use super::mass::Masses;
use super::ward::ward_rigid_frame;

/// Largest curvature along the rigid motions, over the curvatures of all
/// directions, that counts as none. With a fastest vibration of 3000 cm⁻¹ a
/// molecule that moves or turns as a whole at more than about 30 cm⁻¹ is held.
/// Differences over 0.02 bohr leave half of it for free H + CH₄.
const FREE_CURVATURE: f64 = 1e-4;

/// Largest share of the gradient along the rigid motions that counts as none.
const FREE_GRADIENT: f64 = 3e-3;

/// Whether the energy stays the same when all atoms move or turn together, as
/// the gradient and the mass-weighted Hessian at one geometry tell.
///
/// The gradient alone cannot tell: it has no net force and no torque either
/// where a molecule rests in the middle of what holds it.
pub(super) fn is_free_molecule(
    masses: &Masses,
    cartesian: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    weighted_hessian: &Array2<f64>,
) -> bool {
    if masses.atoms.is_some() || masses.dof() < 6 {
        return false;
    }
    let (Ok(frame), Ok(force)) = (
        ward_rigid_frame(cartesian, gradient, masses, true),
        masses.weighted_force(gradient),
    ) else {
        return false;
    };
    let along = frame.u.t().dot(&force);
    let curvature = frame
        .u
        .t()
        .dot(&(weighted_hessian.dot(&frame.u) - &frame.c));
    let norm = |a: &Array2<f64>| a.iter().map(|v| v * v).sum::<f64>().sqrt();
    l2(along.view()) <= FREE_GRADIENT * l2(force.view())
        && norm(&curvature) <= FREE_CURVATURE * norm(weighted_hessian)
}
