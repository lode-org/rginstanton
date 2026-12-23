//! Links, open and closed chains and their constraints.
use ndarray::{Array1, Array2, s};
use rginstanton::{
    CyclicChain, GaussianSegment, HarmonicReference, PotentialEvaluation, ReferenceDiscretization,
    SegmentChain, exact_segment, frequency_fitted_kinetic, nodal_curvature_influence,
};

use crate::read::{Reference, Unit, check_inertia};

fn values() -> Reference {
    Reference::parse(include_str!("segments.txt"))
}

fn check_link(unit: &mut Unit<'_>, key: &str, link: &GaussianSegment) {
    unit.check(&format!("{key}.a"), &link.a);
    unit.check(&format!("{key}.right_a"), link.right_endpoint());
    unit.check(&format!("{key}.l"), &link.l);
    unit.logarithm(&format!("{key}.log_det_l"), link.log_det_l);
    unit.number(&format!("{key}.duration"), link.duration);
}

fn links(values: &Reference, chain: &str) -> Vec<GaussianSegment> {
    let durations = values.vector("durations");
    let link = |(j, &duration): (usize, &f64)| {
        let hessian = values.matrix(&format!("{chain}.hessian.{j}"));
        exact_segment(hessian.view(), duration).unwrap()
    };
    durations.iter().enumerate().map(link).collect()
}

#[test]
fn exact_links() {
    let values = values();
    let mut unit = Unit::new("exactSegment", &values, 1e-13);
    let unstable = values.matrix("link.unstable");
    let short = exact_segment(unstable.view(), 2e-4).unwrap();
    check_link(&mut unit, "link.exact.short", &short);
    let near = exact_segment(unstable.view(), 1.1).unwrap();
    check_link(&mut unit, "link.exact.unstable", &near);
    unit.number("link.exact.unstable.caustic", near.minimum_caustic_distance);
    for chain in ["stable", "saddle"] {
        for (j, link) in links(&values, chain).iter().enumerate() {
            check_link(&mut unit, &format!("{chain}.link.{j}"), link);
        }
    }
}

#[test]
fn frequency_fitted_links() {
    let values = values();
    let mut unit = Unit::new("frequencyFittedKinetic", &values, 1e-13);
    let unstable = values.matrix("link.unstable");
    let link = frequency_fitted_kinetic(unstable.view(), 1.1).unwrap();
    check_link(&mut unit, "link.fitted.unstable", &link);
    unit.number(
        "link.fitted.unstable.caustic",
        link.minimum_caustic_distance,
    );
}

#[test]
fn harmonic_reference_links() {
    let values = values();
    let mut unit = Unit::new("HarmonicReference", &values, 1e-13);
    let stable = values.matrix("link.stable");
    let quartic = |q: &Array1<f64>| {
        let kq = stable.dot(q);
        PotentialEvaluation {
            energy: 0.5 * q.dot(&kq) + 0.7 * q.mapv(|v| v.powi(4)).sum(),
            gradient: &kq + &q.mapv(|v| 2.8 * v.powi(3)),
        }
    };
    let hessian = |q: &Array1<f64>| &stable + &Array2::from_diag(&q.mapv(|v| 8.4 * v * v));
    let (left, right) = (values.vector("link.left"), values.vector("link.right"));
    for (key, curvature, discretization) in [
        (
            "link.residual",
            stable.clone(),
            ReferenceDiscretization::SymmetricResidual,
        ),
        (
            "link.fitted_kinetic",
            values.matrix("link.unstable"),
            ReferenceDiscretization::FrequencyFittedKinetic,
        ),
    ] {
        let reference =
            HarmonicReference::with_discretization(curvature.view(), 0.8, discretization).unwrap();
        let link = reference
            .evaluate(
                left.view(),
                right.view(),
                &quartic(&left),
                &quartic(&right),
                0.25,
            )
            .unwrap();
        unit.number(&format!("{key}.action"), link.action);
        unit.check(&format!("{key}.left_gradient"), &link.left_gradient);
        unit.check(&format!("{key}.right_gradient"), &link.right_gradient);
        let quadratic = reference
            .quadratic(hessian(&left).view(), hessian(&right).view())
            .unwrap();
        check_link(&mut unit, &format!("{key}.quadratic"), &quadratic);
    }
}

#[cfg(feature = "faer")]
#[test]
fn bath_references() {
    use rginstanton::{bounded_stationary_bath_reference, stationary_bath_reference};

    let values = values();
    let saddle = values.matrix("bath.saddle");
    let (one, two) = (values.matrix("bath.one"), values.matrix("bath.two"));
    let mut unit = Unit::new("stationaryBathReference", &values, 1e-12);
    unit.check(
        "bath.stationary",
        &stationary_bath_reference(saddle.view(), one.view()).unwrap(),
    );
    let mut unit = Unit::new("boundedStationaryBathReference", &values, 1e-12);
    for (key, directions) in [("bath.bounded.one", &one), ("bath.bounded.two", &two)] {
        let bath = bounded_stationary_bath_reference(saddle.view(), directions.view()).unwrap();
        unit.check(key, &bath);
    }
}

#[test]
fn open_chains() {
    let values = values();
    let hbar = values.number("hbar");
    let mut unit = Unit::new("Factorization", &values, 1e-12);
    for name in ["stable", "saddle"] {
        let key = |what: &str| format!("{name}.open.{what}");
        let chain = SegmentChain::new(&links(&values, name)).unwrap();
        unit.logarithm(&key("log_abs_det_k"), chain.log_abs_det_k());
        unit.logarithm(&key("log_abs_d"), chain.log_abs_d());
        check_inertia(&values, &format!("{name}.open"), chain.inertia());
        let solution = chain
            .solve_columns(values.matrix(&key("sources")).view())
            .unwrap();
        unit.check(&key("solution"), &solution);
        for (j, block) in chain.inverse_diagonal_blocks().iter().enumerate() {
            unit.check(&key(&format!("inverse_block.{j}")), block);
        }
        let normal = values.vector(&key("normal"));
        let restricted = chain.restrict_unit_normal(normal.view()).unwrap();
        unit.logarithm(&key("restricted.log_abs_d"), restricted.log_abs_d);
        unit.number(&key("restricted.sign"), f64::from(restricted.sign));
        unit.number(
            &key("restricted.inverse_quadratic"),
            restricted.inverse_quadratic,
        );
        check_inertia(&values, &key("restricted"), restricted.inertia);
        assert_eq!(
            chain.inertia().is_positive(),
            values.has(&key("log_kernel"))
        );
        if chain.inertia().is_positive() {
            unit.logarithm(
                &key("log_kernel"),
                chain.log_fixed_endpoint_kernel(hbar).unwrap(),
            );
            let hessian = values.matrix(&format!("{name}.hessian.0"));
            let whole = exact_segment(hessian.view(), chain.duration()).unwrap();
            let whole = SegmentChain::new(&[whole]).unwrap();
            let action = values.number(&key("density_ratio.action"));
            unit.logarithm(
                &key("density_ratio"),
                restricted.log_density_ratio(&whole, action, hbar).unwrap(),
            );
        }
    }
}

#[test]
fn closed_chains() {
    let values = values();
    let hbar = values.number("hbar");
    let mut trace = Unit::new("GaussianTwistedTrace", &values, 1e-12);
    let mut unit = Unit::new("GaussianTwistedRestriction", &values, 1e-12);
    for name in ["stable", "saddle"] {
        let links = links(&values, name);
        let normals = values.matrix(&format!("{name}.normals"));
        let features = values.matrix(&format!("{name}.features"));
        for closure in ["periodic", "twisted"] {
            let at = format!("{name}.{closure}");
            let twist = values.matrix(&format!("{at}.twist"));
            let free = CyclicChain::new(&links, Some(twist.view()), None).unwrap();
            trace.logarithm(
                &format!("{at}.trace.log_abs_det"),
                free.determinant().log_abs_det.unwrap(),
            );
            check_inertia(&values, &format!("{at}.trace"), free.determinant().inertia);
            for count in [1, 2] {
                let key = |what: &str| format!("{at}.restricted.{count}.{what}");
                let planes = normals.slice(s![.., ..count]);
                let chain = CyclicChain::new(&links, Some(twist.view()), Some(planes)).unwrap();
                let found = chain.determinant();
                unit.logarithm(&key("log_abs_det"), found.log_abs_det.unwrap());
                check_inertia(&values, &format!("{at}.restricted.{count}"), found.inertia);
                let solution = chain.solve(features.view()).unwrap();
                unit.check(&key("values"), &solution.values);
                unit.check(&key("multipliers"), &solution.multipliers);
                unit.check(
                    &key("inverse_projection"),
                    &chain.inverse_projection(features.view()).unwrap(),
                );
                assert_eq!(found.inertia.is_positive(), values.has(&key("covariance")));
                if found.inertia.is_positive() {
                    unit.logarithm(&key("log_density"), found.log_density(hbar).unwrap());
                    unit.check(
                        &key("covariance"),
                        &chain.covariance(features.view(), hbar).unwrap(),
                    );
                }
                for (j, block) in chain.inverse_diagonal_blocks().unwrap().iter().enumerate() {
                    unit.check(&key(&format!("inverse_block.{j}")), block);
                }
            }
        }
    }
}

#[test]
fn curvature_influence() {
    let values = values();
    let mut unit = Unit::new("nodalCurvatureRateInfluence", &values, 1e-12);
    for name in ["stable", "saddle"] {
        let key = |what: &str| format!("{name}.influence.{what}");
        let links = links(&values, name);
        let normals = values.matrix(&format!("{name}.normals"));
        let chain = CyclicChain::new(&links, None, Some(normals.view())).unwrap();
        let block = &chain.inverse_diagonal_blocks().unwrap()[1];
        let measured = values.matrix(&key("measured"));
        let found = nodal_curvature_influence(block.view(), 0.45, measured.view()).unwrap();
        unit.check(&key("gradient"), &found.gradient);
        unit.check(&key("unmeasured"), &found.unmeasured);
        unit.direction(&key("direction"), &found.direction);
        unit.number(&key("largest"), found.largest);
        unit.number(&key("frobenius"), found.frobenius);
    }
}

#[test]
fn one_link_closed_on_itself() {
    let values = values();
    let mut unit = Unit::new("GaussianTwistedRestriction, one link", &values, 1e-13);
    let link = exact_segment(values.matrix("single.hessian").view(), 0.9).unwrap();
    let links = [link];
    let twist = values.matrix("single.twist");
    let free = CyclicChain::new(&links, Some(twist.view()), None).unwrap();
    unit.logarithm(
        "single.trace.log_abs_det",
        free.determinant().log_abs_det.unwrap(),
    );
    let normal = values.matrix("single.normal");
    let chain = CyclicChain::new(&links, Some(twist.view()), Some(normal.view())).unwrap();
    let found = chain.determinant();
    unit.logarithm("single.restricted.log_abs_det", found.log_abs_det.unwrap());
    unit.logarithm(
        "single.restricted.log_density",
        found.log_density(values.number("hbar")).unwrap(),
    );
}
