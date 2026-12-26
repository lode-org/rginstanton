//! Mass-weighted quaternion alignment of a finite system.
//!
//! The path length of a molecule is the mass-weighted distance after the
//! optimal rigid motion is removed. The rotation is the Kabsch quaternion:
//! the largest eigenvector of the 4×4 matrix built from the mass-weighted
//! covariance, the same matrix eOn and ASE use for `align_to`, through
//! [`crate::kabsch::kabsch_rotation`]. The rigid projection of a
//! force is rgmin's, in the mass-weighted chart.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgmin::{RigidMode, RigidRequest, RigidWorkspace};

use super::mass::Masses;
use crate::checked;
use crate::error::SaddleError;
use crate::kabsch::kabsch_rotation;
use crate::mass_metric::MassMetric;
use crate::minmode::PointSurface;
use crate::rigid_motion::{center, centre_of_mass, check_atom_masses};
use rgsafemath_core::sincos_certified;

/// Rigid placement that takes one image onto the reference orientation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placement {
    /// Maps centered mass-weighted coordinates of this image onto the
    /// reference orientation.
    pub rotation: [[f64; 3]; 3],
}

/// Remove the rigid motion between images. Rows hold `3 * atoms`
/// mass-weighted coordinates. With `adjacent` every image is fitted to its
/// aligned predecessor, so every chord has its minimum mass-weighted length.
/// Without it every image is fitted to image 0.
pub(crate) fn align_images(
    images: ArrayView2<f64>,
    metric: &MassMetric,
    atoms: usize,
    adjacent: bool,
) -> Result<(Array2<f64>, Vec<Placement>), SaddleError> {
    if atoms < 2 {
        return Err(SaddleError::Invalid(
            "quaternion alignment needs at least two atoms".into(),
        ));
    }
    let dof = 3 * atoms;
    if images.ncols() != dof || metric.len() != dof {
        return Err(SaddleError::Shape(
            "alignment expects 3 coordinates and one mass weight per atom".into(),
        ));
    }
    check_atom_masses(metric, atoms)?;
    let n = images.nrows();
    if n == 0 {
        return Err(SaddleError::Shape(
            "alignment needs at least one image".into(),
        ));
    }
    let mut aligned = Array2::zeros((n, dof));
    let mut placements = Vec::with_capacity(n);
    for i in 0..n {
        let reference = if adjacent && i > 0 {
            aligned.row(i - 1)
        } else {
            images.row(0)
        };
        let (row, placement) = align_to_reference(images.row(i), reference, metric, atoms)?;
        aligned.row_mut(i).assign(&row);
        placements.push(placement);
    }
    Ok((aligned, placements))
}

/// Remove rigid translations and rotations from a mass-weighted force
/// evaluated on the centred mass-weighted geometry `aligned`.
pub(crate) fn project_rigid(
    force: &mut Array1<f64>,
    aligned: ArrayView1<f64>,
    metric: &MassMetric,
    atoms: usize,
) -> Result<(), SaddleError> {
    let masses: Vec<f64> = (0..atoms)
        .map(|atom| {
            let root = metric.sqrt_at(3 * atom);
            root * root
        })
        .collect();
    if let (Some(positions), Some(values)) = (aligned.as_slice(), force.as_slice_mut()) {
        let mut request = RigidRequest::cartesian(positions, RigidMode::TranslationRotation);
        request.masses = Some(&masses);
        request.mass_weighted_coords = true;
        RigidWorkspace::new()
            .project(values, &request)
            .map_err(|error| SaddleError::Solver(format!("rigid projection: {error}")))?;
    }
    Ok(())
}

/// Rotate a mass-weighted force back to the stored orientation and remove
/// the rigid motions the alignment quotient does not feel. `aligned` is
/// the centred mass-weighted geometry the force was computed on.
pub(crate) fn restore_force(
    force: &mut Array1<f64>,
    placement: &Placement,
    aligned: ArrayView1<f64>,
    metric: &MassMetric,
    atoms: usize,
) -> Result<(), SaddleError> {
    project_rigid(force, aligned, metric, atoms)?;
    let mut rotated = Array1::zeros(force.len());
    for atom in 0..atoms {
        let f = [force[3 * atom], force[3 * atom + 1], force[3 * atom + 2]];
        for row in 0..3 {
            let mut acc = 0.0;
            for (col, component) in f.iter().enumerate() {
                acc += placement.rotation[col][row] * component;
            }
            rotated[3 * atom + row] = acc;
        }
    }
    *force = rotated;
    Ok(())
}

/// A Hessian in the stored orientation of an image, with its rows and columns
/// turned onto the reference orientation.
#[cfg(feature = "capi")]
pub(crate) fn rotate_hessian(hessian: &Array2<f64>, placement: &Placement) -> Array2<f64> {
    let rotation = &placement.rotation;
    let turn = |rows: &Array2<f64>| {
        Array2::from_shape_fn(rows.dim(), |(i, j)| {
            (0..3)
                .map(|k| rotation[i % 3][k] * rows[(i - i % 3 + k, j)])
                .sum::<f64>()
        })
    };
    let half = turn(hessian);
    turn(&half.reversed_axes()).reversed_axes()
}

/// Change of the energy of a moved copy, relative to the height of the barrier
/// above the tunneling energy, from which a surface is fixed in space.
const FREE_ENERGY_CHANGE: f64 = 0.02;

/// Refuses a surface that is fixed in space for a molecule.
///
/// The alignment moves and turns every image and drops the net force and
/// torque, which is right only if the energy does not depend on the place and
/// the orientation of the molecule. Two copies of one image show whether it
/// does. The energies are compared, and not the net forces, because the errors
/// of a net force do not cancel, and because the net force can vanish on a
/// fixed surface as well.
///
/// `image` is mass-weighted and has the energy `energy`, `height` above the
/// tunneling energy. A band below that energy is refused elsewhere.
pub(crate) fn refuse_fixed_surface<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    image: ArrayView1<f64>,
    energy: f64,
    height: f64,
) -> Result<(), SaddleError> {
    let Some(atoms) = masses.atoms.filter(|_| height > 0.0) else {
        return Ok(());
    };
    let x = masses.to_cartesian(image)?;
    let com = centre_of_mass(image, masses.metric(), atoms)?;
    let radius = (0..atoms)
        .map(|atom| {
            (0..3)
                .map(|k| (x[3 * atom + k] - com[k]).powi(2))
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
        .sqrt();
    // A shift by the size of the molecule and a turn by about 57 degrees, both
    // along no axis of symmetry, then both reversed.
    let axis = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
    let mut copies = Array2::zeros((2, x.len()));
    for (side, sign) in [1.0_f64, -1.0].into_iter().enumerate() {
        let (sin, cos) = sincos_certified(sign);
        for atom in 0..atoms {
            let r = [0, 1, 2].map(|k| x[3 * atom + k] - com[k]);
            let along: f64 = (0..3).map(|k| axis[k] * r[k]).sum();
            for k in 0..3 {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let turned = r[k] * cos
                    + (axis[i] * r[j] - axis[j] * r[i]) * sin
                    + axis[k] * along * (1.0 - cos);
                copies[(side, 3 * atom + k)] = com[k] + turned + sign * radius * axis[i];
            }
        }
    }
    let moved = checked::eval_batch(surface, copies.view())?;
    if moved.iter().any(|(v, _)| !v.is_finite()) {
        return Err(SaddleError::NonFinite("moved copy of a molecule"));
    }
    let change = moved
        .iter()
        .fold(0.0_f64, |change, (v, _)| change.max((v - energy).abs()));
    if change > FREE_ENERGY_CHANGE * height {
        return Err(SaddleError::Invalid(format!(
            "the energy changes by {change:.2e} when the whole molecule moves and turns, so the surface is fixed in space and must not be aligned: set molecular=False (molecular 0 in C, Masses::coordinates in Rust)"
        )));
    }
    Ok(())
}

fn align_to_reference(
    image: ArrayView1<f64>,
    reference: ArrayView1<f64>,
    metric: &MassMetric,
    atoms: usize,
) -> Result<(Array1<f64>, Placement), SaddleError> {
    let com = centre_of_mass(image, metric, atoms)?;
    let com_ref = centre_of_mass(reference, metric, atoms)?;
    let centered = center(image, metric, com);
    let centered_ref = center(reference, metric, com_ref);
    let rotation = kabsch_rotation(&centered.to_vec(), &centered_ref.to_vec(), atoms)?;
    let mut out = Array1::zeros(image.len());
    for atom in 0..atoms {
        let p = [
            centered[3 * atom],
            centered[3 * atom + 1],
            centered[3 * atom + 2],
        ];
        for row in 0..3 {
            let mut acc = 0.0;
            for (col, component) in p.iter().enumerate() {
                acc += rotation[row][col] * component;
            }
            out[3 * atom + row] = acc;
        }
    }
    Ok((out, Placement { rotation }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_motion::RigidMotion;
    use ndarray::array;

    #[test]
    fn a_right_angle_returns_to_the_reference() {
        let metric = MassMetric::coordinates(
            array![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0].view(),
            9,
        )
        .unwrap();
        let reference = array![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        // 90 degrees about z, then a translation of (4, -2, 7).
        let moved = array![4.0, -1.0, 7.0, 3.0, -2.0, 7.0, 4.0, -2.0, 8.0];
        let images = ndarray::stack(ndarray::Axis(0), &[reference.view(), moved.view()]).unwrap();
        let (aligned, _) = align_images(images.view(), &metric, 3, false).unwrap();
        let gap = &aligned.row(1) - &aligned.row(0);
        let scale = aligned.row(0).dot(&aligned.row(0)).sqrt();
        assert!(
            gap.dot(&gap).sqrt() <= scale * f64::EPSILON * 64.0,
            "{}",
            gap.dot(&gap).sqrt()
        );
    }

    /// The restored force has no component along a rigid motion of the
    /// mass-weighted geometry it was computed on.
    #[test]
    fn restored_force_has_no_rigid_component() {
        let atom_masses = array![1.0, 16.0, 2.0, 12.0];
        let metric = MassMetric::coordinates(
            Array1::from_iter((0..12).map(|i| atom_masses[i / 3])).view(),
            12,
        )
        .unwrap();
        let aligned =
            Array1::from_iter((0..12).map(|i| ((i as f64) * 0.7).sin() * metric.sqrt_at(i)));
        let mut force = Array1::from_iter((0..12).map(|i| ((i as f64) * 1.3).cos()));
        let identity = Placement {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let scale = force.dot(&force).sqrt();
        restore_force(&mut force, &identity, aligned.view(), &metric, 4).unwrap();
        let body = RigidMotion::Molecule(metric).orbit(&[aligned]).unwrap();
        for mode in body.directions.columns() {
            assert!(
                mode.dot(&force).abs() <= scale * f64::EPSILON * 64.0,
                "{}",
                mode.dot(&force)
            );
        }
    }
}
