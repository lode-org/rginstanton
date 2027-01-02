use ndarray::{Array1, Array2, ArrayView1, array};
use rginstanton::{
    Masses, SaddleError, WardRigidRank, ward_complete_from_internal_hvps, ward_rigid_columns,
    ward_rigid_frame, ward_rigid_frame_with_rank,
};

fn bent() -> Array1<f64> {
    array![-1.1, 0.0, 0.0, 0.1, 0.4, 0.0, 1.5, 0.0, 0.0]
}

fn cho_masses() -> Masses {
    Masses::molecule(&[12.0, 1.0, 16.0]).unwrap()
}

fn cross(axis: usize, v: [f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -v[2], v[1]],
        1 => [v[2], 0.0, -v[0]],
        _ => [-v[1], v[0], 0.0],
    }
}

fn copy_columns(matrix: &Array2<f64>, start: usize, count: usize) -> Array2<f64> {
    let mut out = Array2::zeros((matrix.nrows(), count));
    for row in 0..matrix.nrows() {
        for col in 0..count {
            out[(row, col)] = matrix[(row, start + col)];
        }
    }
    out
}

fn max_abs(matrix: &Array2<f64>) -> f64 {
    matrix.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn gram_defect(matrix: &Array2<f64>) -> f64 {
    let gram = matrix.t().dot(matrix);
    let mut worst = 0.0_f64;
    for row in 0..gram.nrows() {
        for col in 0..gram.ncols() {
            let want = if row == col { 1.0 } else { 0.0 };
            worst = worst.max((gram[(row, col)] - want).abs());
        }
    }
    worst
}

fn projector_gap(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    max_abs(&(&left.dot(&left.t()) - &right.dot(&right.t())))
}

/// Mass-weighted generators `T`, built from the masses the caller passed.
fn generators(x: &Array1<f64>, atom_mass: &[f64], rotations: bool) -> Array2<f64> {
    let atoms = atom_mass.len();
    let n_gen = if rotations { 6 } else { 3 };
    let mut total = 0.0;
    let mut com = [0.0; 3];
    for (atom, &mass) in atom_mass.iter().enumerate() {
        total += mass;
        for axis in 0..3 {
            com[axis] += mass * x[3 * atom + axis];
        }
    }
    for slot in &mut com {
        *slot /= total;
    }
    let mut t_mat = Array2::zeros((3 * atoms, n_gen));
    for (atom, &mass) in atom_mass.iter().enumerate() {
        let root = mass.sqrt();
        let r = [
            x[3 * atom] - com[0],
            x[3 * atom + 1] - com[1],
            x[3 * atom + 2] - com[2],
        ];
        for axis in 0..3 {
            t_mat[(3 * atom + axis, axis)] = root;
        }
        if rotations {
            for axis in 0..3 {
                let rot = cross(axis, r);
                for comp in 0..3 {
                    t_mat[(3 * atom + comp, 3 + axis)] = root * rot[comp];
                }
            }
        }
    }
    t_mat
}

fn quartic_grad_hess(x: ArrayView1<f64>, k: f64, target: f64) -> (Array1<f64>, Array2<f64>) {
    let atoms = x.len() / 3;
    let mut gradient = Array1::zeros(x.len());
    let mut hessian = Array2::zeros((x.len(), x.len()));
    for i in 0..atoms {
        for j in 0..i {
            let dx = [
                x[3 * i] - x[3 * j],
                x[3 * i + 1] - x[3 * j + 1],
                x[3 * i + 2] - x[3 * j + 2],
            ];
            let gap = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] - target;
            for p in 0..3 {
                gradient[3 * i + p] += 4.0 * k * gap * dx[p];
                gradient[3 * j + p] -= 4.0 * k * gap * dx[p];
                for q in 0..3 {
                    let eye = if p == q { 1.0 } else { 0.0 };
                    let block = 4.0 * k * gap * eye + 8.0 * k * dx[p] * dx[q];
                    hessian[(3 * i + p, 3 * i + q)] += block;
                    hessian[(3 * j + p, 3 * j + q)] += block;
                    hessian[(3 * i + p, 3 * j + q)] -= block;
                    hessian[(3 * j + p, 3 * i + q)] -= block;
                }
            }
        }
    }
    (gradient, hessian)
}

#[test]
fn only_three_five_and_six_are_ranks() {
    for count in [0, 1, 2, 4, 7, 8] {
        let result = WardRigidRank::try_from(count);
        assert!(
            matches!(result, Err(SaddleError::Invalid(ref text)) if text.contains("must be 3, 5, or 6")),
            "count {count} is not a fixed rank, got {result:?}"
        );
    }
    assert_eq!(WardRigidRank::try_from(3).unwrap().count(), 3);
    assert_eq!(WardRigidRank::try_from(5).unwrap().count(), 5);
    assert_eq!(WardRigidRank::try_from(6).unwrap().count(), 6);
}

#[test]
fn fixed_rank_six_keeps_the_rotation_a_nearly_linear_molecule_drops() {
    let masses = cho_masses();
    let mut x = array![-1.1, 0.0, 0.0, 0.1, 0.0, 0.0, 1.5, 0.0, 0.0];
    x[4] += 1.0e-6;
    let gradient = array![0.2, -0.1, 0.05, -0.4, 0.3, 0.0, 0.2, -0.2, -0.05];
    let automatic = ward_rigid_frame(x.view(), gradient.view(), &masses, true).unwrap();
    let fixed =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six).unwrap();
    assert_eq!(
        automatic.rank, 5,
        "the default rank of this nearly linear molecule is 5, got {}",
        automatic.rank
    );
    assert_eq!(
        fixed.frame().rank,
        6,
        "fixed rank 6 on a nearly linear molecule returned {}",
        fixed.frame().rank
    );
    assert_eq!(
        automatic.u,
        copy_columns(&fixed.frame().u, 0, 5),
        "the default frame dropped a direction other than the sixth"
    );
}

#[test]
fn fixed_rank_five_keeps_the_leading_directions_of_a_bent_molecule() {
    let masses = cho_masses();
    let x = bent();
    let gradient = array![0.2, -0.1, 0.0, -0.3, 0.4, 0.0, 0.1, -0.3, 0.0];
    let automatic = ward_rigid_frame(x.view(), gradient.view(), &masses, true).unwrap();
    let six =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six).unwrap();
    let five = ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Five)
        .unwrap();
    assert_eq!(
        automatic.rank, 6,
        "the default rank of this bent molecule is 6, got {}",
        automatic.rank
    );
    assert_eq!(
        five.frame().rank,
        5,
        "fixed rank 5 on a bent molecule returned {}",
        five.frame().rank
    );
    assert_eq!(
        five.combination().dim(),
        (6, 5),
        "rank 5 combination shape is {:?}, not six generators by five directions",
        five.combination().dim()
    );
    assert_eq!(
        five.frame().u,
        copy_columns(&six.frame().u, 0, 5),
        "fixed rank 5 is not the leading five directions"
    );
    assert_eq!(
        five.frame().sigma,
        six.frame().sigma[..5].to_vec(),
        "fixed rank 5 dropped a singular value other than the smallest"
    );
    assert_eq!(
        six.frame().u,
        automatic.u,
        "fixed rank 6 changed the default rigid basis"
    );
    assert_eq!(
        six.frame().sigma,
        automatic.sigma,
        "fixed rank 6 changed the default singular values"
    );
    let scale = max_abs(&automatic.c).max(1.0);
    let gap = max_abs(&(&six.frame().c - &automatic.c)) / scale;
    assert!(
        gap < 1.0e-12,
        "fixed rank 6 columns left the default columns by {gap:.3e}"
    );
}

#[test]
fn fixed_rank_three_is_the_translations_when_rotations_are_larger() {
    let masses = Masses::molecule(&[1.0, 1.0, 1.0]).unwrap();
    let x = array![0.0, 0.0, 0.0, 20.0, 0.5, 0.0, 40.0, 0.0, 0.0];
    let gradient = array![0.3, -0.2, 0.1, -0.1, 0.4, -0.2, -0.2, -0.2, 0.1];
    let translations = ward_rigid_frame(x.view(), gradient.view(), &masses, false).unwrap();
    let fixed =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Three)
            .unwrap();
    let six =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six).unwrap();
    assert_eq!(
        fixed.frame().u,
        translations.u,
        "fixed rank 3 changed the translation-only frame"
    );
    assert_eq!(
        fixed.frame().sigma,
        translations.sigma,
        "fixed rank 3 changed the translation singular values"
    );
    let gap = projector_gap(&fixed.frame().u, &copy_columns(&six.frame().u, 0, 3));
    assert!(
        gap > 0.1,
        "rank 3 matched the leading three singular directions, projector gap {gap:.3e}"
    );
    assert!(
        fixed.frame().c.iter().all(|value| *value == 0.0),
        "translation columns were not zero"
    );
    assert_eq!(
        fixed.combination().dim(),
        (3, 3),
        "rank 3 combination shape is {:?}, not the three translation rows",
        fixed.combination().dim()
    );
    assert_eq!(
        six.combination().dim(),
        (6, 6),
        "rank 6 combination shape is {:?}, not the six generator rows",
        six.combination().dim()
    );
}

#[test]
fn a_fixed_rank_above_the_numerical_rank_is_refused() {
    let masses = cho_masses();
    let gradient = array![0.2, -0.1, 0.0, -0.3, 0.2, 0.0, 0.1, -0.1, 0.0];
    let line = array![-1.1, 0.0, 0.0, 0.1, 0.0, 0.0, 1.5, 0.0, 0.0];
    let result =
        ward_rigid_frame_with_rank(line.view(), gradient.view(), &masses, WardRigidRank::Six);
    assert!(
        matches!(result, Err(SaddleError::Invalid(ref text)) if text.contains("exceeds the numerical rank")),
        "a straight line accepted rank 6, got {result:?}"
    );

    let one = Masses::coordinates(array![2.0, 2.0, 2.0].view()).unwrap();
    let atom = array![1.0e4, -2.0, 3.0];
    let atom_gradient = array![0.1, 0.2, -0.3];
    let three = ward_rigid_frame_with_rank(
        atom.view(),
        atom_gradient.view(),
        &one,
        WardRigidRank::Three,
    )
    .unwrap();
    assert_eq!(
        three.frame().rank,
        3,
        "one atom lost its three translations"
    );
    for rank in [WardRigidRank::Five, WardRigidRank::Six] {
        let result = ward_rigid_frame_with_rank(atom.view(), atom_gradient.view(), &one, rank);
        assert!(
            matches!(result, Err(SaddleError::Invalid(ref text)) if text.contains("exceeds the numerical rank")),
            "one atom accepted {rank:?}, got {result:?}"
        );
    }

    let coincident = ward_rigid_frame(Array1::zeros(9).view(), gradient.view(), &masses, true);
    assert!(
        matches!(
            coincident,
            Err(ref err) if err.to_string().contains("coincident or rank-deficient")
        ),
        "the default path changed the coincident-atom error: {coincident:?}"
    );
    let fixed = ward_rigid_frame_with_rank(
        Array1::zeros(9).view(),
        gradient.view(),
        &masses,
        WardRigidRank::Six,
    );
    assert!(
        matches!(fixed, Err(SaddleError::Invalid(ref text)) if text.contains("exceeds the numerical rank")),
        "coincident atoms accepted rank 6, got {fixed:?}"
    );
}

#[test]
fn a_straight_molecule_far_from_the_origin_has_no_sixth_direction() {
    let masses = Masses::molecule(&[1.0, 12.0, 14.0]).unwrap();
    let norm = (1.0_f64 + 0.7 * 0.7 + 0.4 * 0.4).sqrt();
    let along = [1.0 / norm, 0.7 / norm, -0.4 / norm];
    for distance in [1.0, 10.0, 1.0e2, 1.0e3, 1.0e4] {
        for turn in 0..50 {
            let angle = 0.13 * turn as f64;
            let origin = [
                distance * angle.cos(),
                distance * angle.sin(),
                0.3 * distance,
            ];
            let x = Array1::from_shape_fn(9, |i| {
                origin[i % 3] + [0.0, 1.07, 2.22][i / 3] * along[i % 3]
            });
            let (gradient, hessian) = quartic_grad_hess(x.view(), 0.9, 1.4);
            let six =
                ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six);
            assert!(
                matches!(six, Err(SaddleError::Invalid(ref text)) if text.contains("exceeds the numerical rank")),
                "a straight line at {distance}, turn {turn}, accepted rank 6"
            );
            let five =
                ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Five)
                    .unwrap();
            let products = five.frame().unit_cartesian_dirs.dot(&hessian);
            let completed =
                ward_complete_from_internal_hvps(five.frame(), &masses, &products).unwrap();
            let gap = max_abs(&(&completed.cartesian - &hessian)) / max_abs(&hessian);
            assert!(
                gap < 1.0e-10,
                "rank 5 at {distance}, turn {turn}, missed the exact Hessian by {gap:.3e}"
            );
        }
    }
}

#[test]
fn a_stored_combination_refuses_a_rank_above_the_coordinates() {
    let one = Masses::coordinates(array![2.0, 2.0, 2.0].view()).unwrap();
    let gradient = array![0.1, -0.2, 0.3];
    for (rows, cols) in [(6, 5), (6, 6)] {
        let combination = Array2::<f64>::ones((rows, cols));
        let result = ward_rigid_columns(combination.view(), gradient.view(), &one);
        assert!(
            matches!(result, Err(SaddleError::Invalid(ref text)) if text.contains("number of coordinates")),
            "a ({rows}, {cols}) factor was accepted for one atom, got {result:?}"
        );
    }
    let masses = cho_masses();
    let built = ward_rigid_frame_with_rank(
        bent().view(),
        array![0.2, -0.1, 0.0, -0.3, 0.4, 0.0, 0.1, -0.3, 0.0].view(),
        &masses,
        WardRigidRank::Six,
    )
    .unwrap();
    let short = array![0.1, 0.2, 0.3];
    let short_masses = Masses::coordinates(array![2.0, 2.0, 2.0].view()).unwrap();
    let result = built.columns(short.view(), &short_masses);
    assert!(
        matches!(result, Err(SaddleError::Shape(ref text)) if text.contains("frame length")),
        "a gradient that matches its masses but not the frame was accepted, got {result:?}"
    );
    let odd = Array2::<f64>::zeros((6, 3));
    let result = ward_rigid_columns(
        odd.view(),
        array![0.2, -0.1, 0.0, -0.3, 0.4, 0.0, 0.1, -0.3, 0.0].view(),
        &masses,
    );
    assert!(
        matches!(result, Err(SaddleError::Shape(ref text)) if text.contains("3x3, 6x5, or 6x6")),
        "a (6, 3) factor was accepted, got {result:?}"
    );
}

#[test]
fn columns_for_another_gradient_match_a_fresh_frame() {
    let masses = cho_masses();
    let x = array![-1.1, 0.2, 0.0, 0.1, 0.5, -0.3, 1.4, -0.2, 0.4];
    let first = Array1::zeros(9);
    let second = array![0.4, -0.2, 0.1, -0.5, 0.7, -0.2, 0.1, -0.5, 0.1];
    let built =
        ward_rigid_frame_with_rank(x.view(), first.view(), &masses, WardRigidRank::Six).unwrap();
    let from_method = built.columns(second.view(), &masses).unwrap();
    let from_stored = ward_rigid_columns(built.combination(), second.view(), &masses).unwrap();
    let direct =
        ward_rigid_frame_with_rank(x.view(), second.view(), &masses, WardRigidRank::Six).unwrap();
    assert_eq!(
        from_method,
        direct.frame().c,
        "columns for a second gradient differ from a fresh frame"
    );
    assert_eq!(
        from_stored,
        direct.frame().c,
        "a stored combination differs from WardFixedFrame::columns"
    );
    assert_eq!(
        built.frame().u,
        direct.frame().u,
        "a new gradient changed the rigid basis"
    );
    assert_ne!(
        from_method,
        built.frame().c,
        "columns for a second gradient stayed at the zero gradient"
    );
    let same = built.columns(first.view(), &masses).unwrap();
    assert_eq!(
        same,
        built.frame().c,
        "columns for the original gradient differ from the stored frame"
    );
}

#[test]
fn the_rigid_basis_is_the_generators_times_the_combination() {
    let atom_mass = [12.0, 1.0, 16.0];
    let masses = Masses::molecule(&atom_mass).unwrap();
    let x = bent();
    let gradient = array![0.2, -0.1, 0.0, -0.3, 0.4, 0.0, 0.1, -0.3, 0.0];
    let built =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six).unwrap();
    let t_mat = generators(&x, &atom_mass, true);
    let gap = max_abs(&(&t_mat.dot(&built.combination().to_owned()) - &built.frame().u));
    assert!(
        gap < 1.0e-12,
        "U is not T times the stored combination, gap {gap:.3e}"
    );
    let five = ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Five)
        .unwrap();
    let gap5 = max_abs(&(&t_mat.dot(&five.combination().to_owned()) - &five.frame().u));
    assert!(
        gap5 < 1.0e-12,
        "the rank 5 basis is not T times its combination, gap {gap5:.3e}"
    );
    let translations =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Three)
            .unwrap();
    let t3 = generators(&x, &atom_mass, false);
    let gap3 =
        max_abs(&(&t3.dot(&translations.combination().to_owned()) - &translations.frame().u));
    assert!(
        gap3 < 1.0e-12,
        "the translation basis is not T times its combination, gap {gap3:.3e}"
    );
}

fn nearly_linear_off_axis() -> Array1<f64> {
    let direction = [1.0_f64, 0.7, -0.4];
    let norm =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    let along = [
        direction[0] / norm,
        direction[1] / norm,
        direction[2] / norm,
    ];
    let aux = [0.2_f64, -0.5, 0.3];
    let raw = [
        along[1] * aux[2] - along[2] * aux[1],
        along[2] * aux[0] - along[0] * aux[2],
        along[0] * aux[1] - along[1] * aux[0],
    ];
    let side_norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let side = [raw[0] / side_norm, raw[1] / side_norm, raw[2] / side_norm];
    let origin = [0.3, -0.2, 0.4];
    let bend = 1.0e-3;
    let mut x = Array1::zeros(9);
    for (atom, distance) in [(0, 0.0), (1, 2.3), (2, 4.6)] {
        let offset = if atom == 1 { bend } else { 0.0 };
        for axis in 0..3 {
            x[3 * atom + axis] = origin[axis] + distance * along[axis] + offset * side[axis];
        }
    }
    x
}

fn weighted_times_rigid(
    hessian: &Array2<f64>,
    rigid: &Array2<f64>,
    atom_mass: &[f64],
) -> Array2<f64> {
    let (dof, rank) = rigid.dim();
    let mut image = Array2::zeros((dof, rank));
    for row in 0..dof {
        for col in 0..rank {
            let mut sum = 0.0;
            for k in 0..dof {
                let scale = (atom_mass[row / 3] * atom_mass[k / 3]).sqrt();
                sum += hessian[(row, k)] / scale * rigid[(k, col)];
            }
            image[(row, col)] = sum;
        }
    }
    image
}

#[test]
fn a_fixed_rank_frame_completes_an_exact_hessian() {
    let atom_mass = [12.0, 1.0, 16.0];
    let masses = Masses::molecule(&atom_mass).unwrap();
    let x = nearly_linear_off_axis();
    let (gradient, hessian) = quartic_grad_hess(x.view(), 0.9, 1.2);
    let automatic = ward_rigid_frame(x.view(), gradient.view(), &masses, true).unwrap();
    assert_eq!(
        automatic.rank, 5,
        "the default rank of this nearly linear molecule is 5, got {}",
        automatic.rank
    );
    let built =
        ward_rigid_frame_with_rank(x.view(), gradient.view(), &masses, WardRigidRank::Six).unwrap();
    assert_eq!(
        built.frame().rank,
        6,
        "fixed rank 6 on this nearly linear molecule returned {}",
        built.frame().rank
    );
    let products = built.frame().unit_cartesian_dirs.dot(&hessian);
    let completed = ward_complete_from_internal_hvps(built.frame(), &masses, &products).unwrap();
    let scale = max_abs(&hessian).max(1.0);
    let gap = max_abs(&(&completed.cartesian - &hessian)) / scale;
    assert!(
        gap < 1.0e-10,
        "the completed Hessian missed the exact Hessian by {gap:.3e}"
    );
    let recomputed = built.columns(gradient.view(), &masses).unwrap();
    let image = weighted_times_rigid(&hessian, &built.frame().u, &atom_mass);
    let column_scale = max_abs(&image).max(1.0);
    let column_gap = max_abs(&(&recomputed - &image)) / column_scale;
    assert!(
        column_gap < 1.0e-10,
        "recomputed columns missed W U of the exact Hessian by {column_gap:.3e}"
    );
}

#[test]
fn a_small_bend_stays_orthonormal_for_heavy_and_light_atoms() {
    let bends = [1.0e-3, 1.0e-6, 1.0e-8];
    let ratios = [1.0_f64, 240.0];
    let offsets = [0.0_f64, 1.0e4];
    for &offset in &offsets {
        for &ratio in &ratios {
            let masses = Masses::molecule(&[ratio, 1.0, 1.0]).unwrap();
            for &bend in &bends {
                let x = array![offset, 0.0, 0.0, offset + bend, 0.0, 5.8, offset, 0.0, 4.1];
                let gradient = array![0.2, -0.1, 0.05, -0.3, 0.2, -0.1, 0.1, -0.1, 0.05];
                let built = ward_rigid_frame_with_rank(
                    x.view(),
                    gradient.view(),
                    &masses,
                    WardRigidRank::Six,
                );
                let frame = match built {
                    Ok(frame) => frame,
                    Err(err) => {
                        panic!("bend {bend}, mass {ratio}, offset {offset} was refused: {err}")
                    }
                };
                assert_eq!(
                    frame.frame().rank,
                    6,
                    "bend {bend}, mass {ratio}, offset {offset} returned {}",
                    frame.frame().rank
                );
                let rigid = gram_defect(&frame.frame().u);
                assert!(
                    rigid <= 1.0e-10,
                    "U missed orthonormality at bend {bend}, mass {ratio}, offset {offset} by {rigid:.3e}"
                );
                let internal = gram_defect(&frame.frame().q);
                assert!(
                    internal <= 1.0e-10,
                    "Q missed orthonormality at bend {bend}, mass {ratio}, offset {offset} by {internal:.3e}"
                );
                let coupling = max_abs(&frame.frame().u.t().dot(&frame.frame().q));
                assert!(
                    coupling <= 1.0e-10,
                    "U^T Q missed orthogonality at bend {bend}, mass {ratio}, offset {offset} by {coupling:.3e}"
                );
            }
        }
    }
}
