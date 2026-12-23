//! `LineIntegralNEB` and `LineIntegralString`: forces, tangents, schedule,
//! spacing, restoration, stationary bands and the orbit along one of them.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array, s};
use rginstanton::reparam::{Reparametrization, reparametrize};
use rginstanton::{
    BandSurface, InteriorRestoration, LineNebAction, LineNebConfig, LineNebEvaluation, LineNebRule,
    LineNebSession, LineNebStatus, MassMetric, MeasuredBand, SaddleError, SmoothedForces,
    nonoscillatory_tangents,
};

use crate::read::{Reference, Unit};

const QUADRATURES: [(&str, LineNebAction); 2] = [
    ("trapezoid", LineNebAction::MomentumTrapezoid),
    ("linear", LineNebAction::LinearPotential),
];

fn values() -> Reference {
    Reference::parse(include_str!("bands.txt"))
}

pub struct Surface(pub fn(ArrayView1<'_, f64>) -> (f64, Array1<f64>));

impl BandSurface for Surface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.rows().into_iter().enumerate() {
            let (energy, gradient) = (self.0)(row);
            energies[i] = energy;
            gradients.row_mut(i).assign(&gradient);
        }
        Ok(())
    }
}

fn band(values: &Reference, key: &str) -> MeasuredBand {
    MeasuredBand {
        positions: values.matrix(&format!("{key}.path")),
        energies: values.vector(&format!("{key}.energies")),
        gradients: values.matrix(&format!("{key}.gradients")),
    }
}

fn config(values: &Reference) -> LineNebConfig {
    LineNebConfig::default()
        .with_energy(values.number("energy"))
        .with_reduced_planck(values.number("planck"))
        .with_spring_k(1.7)
        .with_endpoint_kappa(3.1)
}

fn check_forces(
    unit: &mut Unit,
    key: &str,
    config: &LineNebConfig,
    band: &MeasuredBand,
) -> LineNebEvaluation {
    let found = config.evaluate(band).unwrap();
    // The C++ action carries the factor hbar that this crate divides out.
    unit.number(
        &format!("{key}.action"),
        found.action * config.reduced_planck,
    );
    unit.check(&format!("{key}.action_force"), &found.action_force);
    unit.check(&format!("{key}.force"), &found.force);
    unit.number(
        &format!("{key}.endpoint_error"),
        found.endpoint_energy_error,
    );
    let enters = unit.values().number(&format!("{key}.enters"));
    assert_eq!(found.enters_barrier, enters == 1.0, "{key}");
    found
}

#[test]
fn forces_of_a_nudged_band() {
    let values = values();
    let mut unit = Unit::new("evaluateLineIntegralNEB", &values, 1e-14);
    let barrier = band(&values, "barrier");
    for (name, action) in QUADRATURES {
        let key = format!("nudged.{name}");
        let config = config(&values)
            .with_endpoint_kappa_last(5.3)
            .with_action(action);
        let found = check_forces(&mut unit, &key, &config, &barrier);
        unit.number(&format!("{key}.transverse_sum"), found.transverse_force_sum);
        assert_eq!(found.search_force, found.force);
        let scaled = config
            .with_geometric_scaling(true)
            .evaluate(&barrier)
            .unwrap();
        assert_eq!(scaled.force, found.force);
        unit.check(&format!("{key}.scaled"), &scaled.search_force);
    }
}

#[test]
fn forces_of_a_string() {
    // The C++ string reports the transverse sum of the band it is built on,
    // which belongs to another tangent, so that number is not compared.
    let values = values();
    let mut unit = Unit::new("evaluateLineIntegralString", &values, 1e-14);
    let turning = band(&values, "turning");
    for (name, action) in QUADRATURES {
        let config = config(&values)
            .with_rule(LineNebRule::EqualArc)
            .with_action(action);
        check_forces(&mut unit, &format!("string.{name}"), &config, &turning);
    }
}

#[test]
fn smoothed_forces_and_their_constants() {
    let values = values();
    let mut unit = Unit::new("evaluateLineIntegralNEB, smoothed", &values, 1e-14);
    let config = config(&values)
        .with_endpoint_kappa_last(5.3)
        .with_rule(LineNebRule::Smoothed(SmoothedForces::default()));
    let rising = band(&values, "rising");
    let found = check_forces(&mut unit, "smoothed", &config, &rising);
    unit.number("smoothed.transverse_sum", found.transverse_force_sum);

    let scheduled = config
        .with_time_step(values.number("near.time_step"))
        .scheduled(&band(&values, "near"))
        .unwrap();
    unit.number("near.spring", scheduled.spring_k);
    unit.number("near.first", scheduled.endpoint_kappa);
    unit.number("near.last", scheduled.endpoint_kappa_last.unwrap());
}

#[test]
fn nonoscillatory_tangents_of_a_band() {
    let values = values();
    let interior = |key: &str, order: usize| {
        let band = band(&values, key);
        let tangents =
            nonoscillatory_tangents(band.positions.view(), band.energies.view(), order).unwrap();
        tangents.slice(s![1..tangents.nrows() - 1, ..]).to_owned()
    };
    {
        let mut unit = Unit::new("lineIntegralENOTangents", &values, 1e-13);
        for order in 1..=4 {
            unit.check(&format!("tangents.{order}"), &interior("rising", order));
        }
        unit.check("falling.tangents", &interior("falling", 3));
    }
    let published = Reference::parse(include_str!("published.txt"));
    let mut unit = Unit::new("published tangents", &published, 1e-13);
    for key in ["barrier", "rising", "falling"] {
        for order in 1..=4 {
            unit.check(&format!("{key}.{order}"), &interior(key, order));
        }
    }
}

#[test]
fn an_even_spacing() {
    let values = values();
    let mut unit = Unit::new("reparameterizeLineIntegralString", &values, 1e-14);
    assert_eq!(values.number("uneven.needs"), 1.0);
    let mut path = values.matrix("uneven.path");
    reparametrize(&mut path, None, None, Reparametrization::Linear);
    unit.check("uneven.redistributed", &path);
}

#[test]
fn an_interior_back_in_the_barrier() {
    let values = values();
    let mut unit = Unit::new("restoreLineIntegralInterior", &values, 1e-14);
    let bowl = Surface(|q| {
        let slope = &q * &array![1.0, 2.0, 3.0];
        (0.5 * q.dot(&slope), slope)
    });
    let source = band(&values, "source");
    let metric = MassMetric::unit(3).unwrap();
    for (key, cap) in [("restored", 0.15), ("unrestored", 0.04)] {
        let mut trial = MeasuredBand::measure(&bowl, values.matrix("trial.path")).unwrap();
        let restored = InteriorRestoration::default()
            .with_max_step(cap)
            .restore(&bowl, &metric, 0.2, source.energies.view(), &mut trial)
            .unwrap();
        unit.check(&format!("{key}.path"), &trial.positions);
        unit.check(&format!("{key}.energies"), &trial.energies);
        unit.check(&format!("{key}.gradients"), &trial.gradients);
        assert_eq!(
            [restored.feasible as usize, restored.calls, restored.rows].map(|n| n as f64),
            ["feasible", "batches", "points"].map(|n| values.number(&format!("{key}.{n}"))),
            "{key}"
        );
    }
}

/// `sech^2 x + 2 (y - 0.3 x^2)^2`: the valley floor bends.
pub fn bent(q: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
    let (sech, off) = (q[0].cosh().recip(), q[1] - 0.3 * q[0] * q[0]);
    let slope = -2.0 * sech * sech * q[0].tanh() - 2.4 * q[0] * off;
    (sech * sech + 2.0 * off * off, array![slope, 4.0 * off])
}

fn stationary(rule: LineNebRule, action: LineNebAction, seed: Array2<f64>) -> (Array2<f64>, f64) {
    let last = if rule == LineNebRule::Nudged {
        6.0
    } else {
        4.0
    };
    let config = LineNebConfig::default()
        .with_energy(0.3)
        .with_spring_k(1.5)
        .with_endpoint_kappa(4.0)
        .with_endpoint_kappa_last(last)
        .with_force_tol(1e-11)
        .with_time_step(0.05)
        .with_rule(rule)
        .with_action(action);
    let mut session = LineNebSession::new(config, seed).unwrap();
    loop {
        let report = session.step(&Surface(bent)).unwrap();
        if report.status == LineNebStatus::Converged {
            return (session.positions(), report.action);
        }
        assert!(report.iteration < 200_000, "{report:?}");
    }
}

#[test]
fn stationary_bands_of_a_bent_valley() {
    let values = values();
    for (name, action) in QUADRATURES {
        // Both searches stop with an end image within 1e-11 of the fixed
        // energy. The trapezoid weighs it with sqrt(2 |V - E|), up to 5e-6,
        // and moves the images by a part of that; the other quadrature takes
        // it as a turning point.
        let tolerance = match action {
            LineNebAction::MomentumTrapezoid => 2.0_f64.sqrt() * 1e-11_f64.sqrt(),
            LineNebAction::LinearPotential => 1e-9,
        };
        let unit_name = match action {
            LineNebAction::MomentumTrapezoid => "stationary bands, trapezoid",
            LineNebAction::LinearPotential => "stationary bands, linear potential",
        };
        let mut unit = Unit::new(unit_name, &values, tolerance);
        for (kind, rule) in [
            ("nudged", LineNebRule::Nudged),
            ("string", LineNebRule::EqualArc),
        ] {
            let key = format!("stationary.{kind}.{name}");
            assert_eq!(values.number(&format!("{key}.converged")), 1.0);
            let (path, action) = stationary(rule, action, values.matrix("seed.path"));
            unit.check(&format!("{key}.path"), &path);
            unit.number(&format!("{key}.action"), action);
        }
    }
}

#[test]
fn an_orbit_along_a_stationary_band() {
    let values = values();
    let mut unit = Unit::new("lineIntegralOrbit", &values, 1e-14);
    let planck = values.number("planck");
    let orbit = LineNebConfig::default()
        .with_energy(0.3)
        .with_reduced_planck(planck)
        .with_action(LineNebAction::LinearPotential)
        .orbit(&band(&values, "orbit"), 10, 0.9, 1e-8)
        .unwrap();
    unit.number("orbit.action", orbit.action * planck);
    unit.number("orbit.period", orbit.period);
    unit.number("orbit.temperature", orbit.temperature);
    unit.number("orbit.euclidean_action", orbit.euclidean_action * planck);
    unit.check("orbit.ring", &orbit.ring);
}
