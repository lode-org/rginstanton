//! Arcs closed by one harmonic link: their actions, searches and rates.
use ndarray::{Array1, Array2, array};
use rginstanton::{
    ArcQuadrature, ArcTailAction, ArcTailEvaluation, HarmonicTurningTail, PotentialEvaluation,
    linear_potential_action,
};

use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("arcs.txt"))
}

fn well(d: usize) -> Array2<f64> {
    if d == 1 {
        array![[1.0]]
    } else {
        array![[1.0, 0.2], [0.2, 4.0]]
    }
}

/// A cubic decay channel `x`, alone or with a stiff mode `y` coupled to it:
/// `V = p W p / 2 - x^3 / 2 + x^2 y^2 / 100`.
fn potential(p: &Array1<f64>) -> PotentialEvaluation {
    let x = p[0];
    if p.len() == 1 {
        return PotentialEvaluation {
            energy: 0.5 * x * x * (1.0 - x),
            gradient: array![x - 1.5 * x * x],
        };
    }
    let y = p[1];
    let linear = well(2).dot(p);
    PotentialEvaluation {
        energy: 0.5 * p.dot(&linear) - 0.5 * x * x * x + 0.01 * x * x * y * y,
        gradient: linear + array![-1.5 * x * x + 0.02 * x * y * y, 0.02 * x * x * y],
    }
}

fn curvature(p: &Array1<f64>) -> Array2<f64> {
    let x = p[0];
    if p.len() == 1 {
        return array![[1.0 - 3.0 * x]];
    }
    let y = p[1];
    let coupled = 0.04 * x * y;
    well(2) + array![[-3.0 * x + 0.02 * y * y, coupled], [coupled, 0.02 * x * x]]
}

/// The arc of the evaluation tests with its potential along the path.
struct Arc {
    action: ArcTailAction,
    duration: f64,
    path: Vec<Array1<f64>>,
    native: Vec<PotentialEvaluation>,
    hessians: Vec<Array2<f64>>,
}

fn arc(values: &Reference) -> Arc {
    let path = values.rows("arc.path");
    let action = ArcTailAction::new(
        well(2).view(),
        values.number("arc.period"),
        values.number("hbar"),
        values.vector("arc.shares").to_vec(),
    );
    Arc {
        action: action.unwrap(),
        duration: values.number("arc.duration"),
        native: path.iter().map(potential).collect(),
        hessians: path.iter().map(curvature).collect(),
        path,
    }
}

fn check_evaluation(unit: &mut Unit<'_>, key: &str, found: &ArcTailEvaluation) {
    unit.number(&format!("{key}.action"), found.action);
    unit.number(&format!("{key}.duration_gradient"), found.duration_gradient);
    unit.number(&format!("{key}.duration_hessian"), found.duration_hessian);
    unit.number(
        &format!("{key}.log_normalization"),
        found.log_kernel_normalization,
    );
    unit.check(&format!("{key}.gradient"), found.gradient.iter().flatten());
    unit.check(
        &format!("{key}.duration_cross_gradient"),
        found.duration_cross_gradient.iter().flatten(),
    );
    for (j, link) in found.fluctuation_segments.iter().enumerate() {
        unit.check(&format!("{key}.link.{j}.a"), &link.a);
        unit.check(&format!("{key}.link.{j}.right_a"), link.right_endpoint());
        unit.check(&format!("{key}.link.{j}.l"), &link.l);
    }
}

#[test]
fn arc_actions() {
    let values = values();
    let arc = arc(&values);
    for (name, key, quadrature) in [
        ("ArcTailAction", "arc.residual", ArcQuadrature::Residual),
        ("PositiveArcAction", "arc.positive", ArcQuadrature::Positive),
    ] {
        let mut unit = Unit::new(name, &values, 1e-13);
        let found = arc.action.evaluate_with(
            quadrature,
            &arc.path,
            &arc.native,
            arc.duration,
            Some(&arc.hessians),
        );
        check_evaluation(&mut unit, key, &found.unwrap());
    }
}

#[test]
fn modal_green_matrices() {
    let values = values();
    let arc = arc(&values);
    let mut unit = Unit::new("referenceModalGreen", &values, 1e-13);
    let green = arc.action.reference_modal_green(arc.duration).unwrap();
    for (mode, green) in green.iter().enumerate() {
        unit.check(&format!("arc.positive.green.{mode}"), green);
    }
}

#[test]
fn fixed_energy_actions() {
    let values = values();
    let mut unit = Unit::new("JacobiAction", &values, 1e-13);
    let path = values.matrix("jacobi.path");
    let native: Vec<_> = values.rows("jacobi.path").iter().map(potential).collect();
    let mut gradients = Array2::zeros(path.dim());
    for (mut row, value) in gradients.rows_mut().into_iter().zip(&native) {
        row.assign(&value.gradient);
    }
    let found = linear_potential_action(
        path.view(),
        native
            .iter()
            .map(|v| v.energy)
            .collect::<Array1<_>>()
            .view(),
        gradients.view(),
        array![1.0, 1.0].view(),
        values.number("jacobi.energy"),
        1.0,
    )
    .unwrap();
    unit.number("jacobi.action", found.action);
    unit.number("jacobi.traversal_time", found.traversal_time);
    unit.check("jacobi.gradient", &found.gradient);
}

#[test]
fn turning_tails() {
    let values = values();
    let hbar = values.number("hbar");
    let mut unit = Unit::new("HarmonicTurningTail", &values, 1e-12);
    let tail = HarmonicTurningTail::new(well(2).view()).unwrap();
    let point = values.vector("tail.point");
    for name in ["short", "middle", "long"] {
        let key = |what: &str| format!("tail.{name}.{what}");
        let found = tail
            .evaluate(point.view(), values.number(&key("half_duration")), hbar)
            .unwrap();
        unit.number(&key("action"), found.action);
        unit.number(&key("abbreviated_action"), found.abbreviated_action);
        unit.number(&key("log_energy"), found.log_energy);
        unit.number(&key("log_energy_derivative"), found.log_energy_derivative);
        unit.number(&key("log_diagonal_kernel"), found.log_diagonal_kernel);
        unit.check(&key("momentum"), &found.momentum);
        unit.check(&key("turning_point"), &found.turning_point);
    }
    let half =
        tail.half_duration_for_log_energy(point.view(), values.number("tail.log_energy"), hbar);
    unit.number("tail.half_duration", half.unwrap());
}
