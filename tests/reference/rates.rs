//! Sums over closed loops against `rates.txt`.
use ndarray::{Array2, ArrayView2, s};
use rginstanton::{
    CyclicChain, CyclicDeterminant, FamilyLoop, GaussianSegment, exact_segment,
    log_constrained_weight, log_family_rate, log_observable_jacobian, log_plane_jacobian,
};

use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("rates.txt"))
}

/// The exact links through the Hessians of `key`.
fn links(values: &Reference, key: &str) -> Vec<GaussianSegment> {
    let hessians = values.rows(&format!("{key}.hessians"));
    let link = |(hessian, &duration): (_, &f64)| {
        let hessian = Array2::from_shape_vec((2, 2), Vec::from_iter(hessian)).unwrap();
        exact_segment(hessian.view(), duration).unwrap()
    };
    hessians
        .into_iter()
        .zip(&values.vector("durations"))
        .map(link)
        .collect()
}

fn fluctuations(
    values: &Reference,
    key: &str,
    normals: Option<ArrayView2<'_, f64>>,
) -> CyclicDeterminant {
    let links = links(values, key);
    let chain = CyclicChain::new(&links, None, normals).unwrap();
    chain.determinant().clone()
}

#[test]
fn saddle_family_rates() {
    let values = values();
    let mut line = Unit::new("SaddleFamilyRate", &values, 1e-13);
    let mut surface = Unit::new("ConstrainedFamilyRate", &values, 1e-13);
    let well = FamilyLoop {
        action: values.number("well.action"),
        weight: 1.0,
        log_jacobian: 0.0,
        fluctuations: fluctuations(&values, "well", None),
    };
    line.logarithm("well.log_det", well.fluctuations.log_abs_det.unwrap());
    let (mut lines, mut surfaces) = (Vec::new(), Vec::new());
    for i in 0..3 {
        let key = |name: &str| format!("saddle.{i}.{name}");
        let normals = values.matrix(&key("normals"));
        let derivatives =
            ["first_derivative", "second_derivative"].map(|name| values.matrix(&key(name)));
        let targets = values.matrix(&key("target_derivatives"));
        let point = values.vector(&key("point"));
        for (planes, kept, unit, family) in [
            ("line", 1, &mut line, &mut lines),
            ("surface", 2, &mut surface, &mut surfaces),
        ] {
            let normals = normals.slice(s![.., ..kept]);
            let turns: Vec<_> = derivatives[..kept]
                .iter()
                .map(|turn| turn.slice(s![.., ..kept]).to_owned())
                .collect();
            let targets = targets.slice(s![..kept, ..kept]);
            let member = FamilyLoop {
                action: values.number(&key("action")),
                weight: values.number(&key("weight")),
                log_jacobian: log_plane_jacobian(normals, &turns, targets, point.view()).unwrap(),
                fluctuations: fluctuations(&values, &format!("saddle.{i}"), Some(normals)),
            };
            unit.logarithm(&key(&format!("{planes}.log_jacobian")), member.log_jacobian);
            let log_det = member.fluctuations.log_abs_det.unwrap();
            unit.logarithm(&key(&format!("{planes}.log_det")), log_det);
            family.push(member);
        }
    }
    let rate = |family: &[FamilyLoop], equivalent: f64| {
        log_family_rate(&well, family, values.number("hbar"), equivalent).unwrap()
    };
    line.logarithm("line.log_rate", rate(&lines, 2.0));
    line.logarithm("line.log_rate_of_first", rate(&lines[..1], 1.0));
    surface.logarithm("surface.log_rate", rate(&surfaces, 2.0));
}

#[test]
fn constrained_densities() {
    let values = values();
    let mut unit = Unit::new("ConstrainedQuantumProfile", &values, 1e-13);
    let hbar = values.number("hbar");
    let gradients = values.matrix("density.gradients");
    let normals = values.matrix("density.normals");
    for (kept, name) in [(1, "one"), (2, "both")] {
        let log_jacobian = log_observable_jacobian(gradients.slice(s![.., ..kept])).unwrap();
        unit.logarithm(&format!("density.{name}.log_jacobian"), log_jacobian);
        let family: Vec<_> = (0..3)
            .map(|i| FamilyLoop {
                action: values.number(&format!("density.{i}.action")),
                weight: values.number(&format!("density.{i}.weight")),
                log_jacobian,
                fluctuations: fluctuations(
                    &values,
                    &format!("density.{i}"),
                    Some(normals.slice(s![.., ..kept])),
                ),
            })
            .collect();
        let all = log_constrained_weight(&family, hbar).unwrap();
        unit.logarithm(&format!("density.{name}.log_weight"), all);
        if kept == 1 {
            let first = log_constrained_weight(&family[..1], hbar).unwrap();
            unit.logarithm("density.one.log_weight_of_first", first);
            let free_energy = (first - all) / values.number("density.beta");
            unit.number("density.free_energy", free_energy);
        }
    }
}
