//! `GPLineIntegralNEB` and `GPBandNodeAcquisition`: the rounds of a search on
//! two models, and the nodes of a path that a measurement tells most about.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rginstanton::{
    LearnedBandOptions, LearnedBandStatus, LearnedSurface, LineNebAction, LineNebConfig,
    MeasuredBand, PointSurface, SaddleError, most_uncertain_nodes, optimize_learned_line_neb,
};

use crate::bands::{Surface, bent};
use crate::gaussian_process::GaussianProcess;
use crate::read::{Reference, Unit};

fn values() -> Reference {
    Reference::parse(include_str!("gp.txt"))
}

/// The surface as its own model.
struct Itself;

impl PointSurface for Itself {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok(bent(x))
    }
}

impl LearnedSurface for Itself {
    fn learn(
        &self,
        _: ArrayView2<'_, f64>,
        _: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        Ok(())
    }
}

fn check_search(key: &str, unit: &mut Unit, model: &impl LearnedSurface) {
    let values = unit.values();
    let key = |name: &str| format!("{key}.{name}");
    let config = LineNebConfig::default()
        .with_energy(0.3)
        .with_spring_k(1.5)
        .with_endpoint_kappa(4.0)
        .with_endpoint_kappa_last(6.0)
        .with_force_tol(values.number(&key("force_tolerance")))
        .with_time_step(0.05)
        .with_action(LineNebAction::LinearPotential);
    let options = LearnedBandOptions::default()
        .with_max_rounds(values.number(&key("rounds")) as usize)
        .with_max_model_steps(200_000)
        .with_endpoint_energy_tol(1e-11);
    let seed = MeasuredBand::measure(&Surface(bent), values.matrix(&key("seed"))).unwrap();
    let images = seed.positions.nrows();
    let (mut evaluations, mut actions, mut forces) = (Vec::new(), Vec::new(), Vec::new());
    let found =
        optimize_learned_line_neb(&config, seed, &Surface(bent), model, &options, |state| {
            // GPRidge counts the initial band too.
            evaluations.push((images + state.counts.surface_rows) as f64);
            actions.push(state.evaluation.action);
            let rows = state.evaluation.force.rows().into_iter();
            forces.push(rows.map(|f| f.dot(&f).sqrt()).fold(0.0, f64::max));
        })
        .unwrap();
    let status = if values.number(&key("converged")) == 1.0 {
        LearnedBandStatus::Converged
    } else {
        LearnedBandStatus::RoundLimit
    };
    assert_eq!(found.status, status);
    assert_eq!(found.state.counts.fits as f64, values.number(&key("fits")));
    assert_eq!(evaluations, values.vector(&key("evaluations")).to_vec());
    unit.check(&key("actions"), &actions);
    unit.check(&key("forces"), &forces);
    unit.check(&key("path"), &found.state.band.positions);
}

#[test]
fn a_search_on_the_surface_itself() {
    let values = values();
    let mut unit = Unit::new("optimizeGPLineIntegralNEB, exact model", &values, 1e-9);
    check_search("itself", &mut unit, &Itself);
}

#[test]
fn a_search_on_a_gaussian_process() {
    let values = values();
    let mut unit = Unit::new("optimizeGPLineIntegralNEB, Gaussian process", &values, 1e-6);
    let controls = values.vector("process.controls");
    let model = GaussianProcess::new(0.0, controls[0], controls[1], controls[2]);
    check_search("process", &mut unit, &model);
}

#[test]
fn nodes_that_a_measurement_tells_most_about() {
    let values = values();
    let mut unit = Unit::new("selectGPBandNodes", &values, 1e-15);
    let measured: Array2<f64> = values.matrix("nodes.measured");
    let found = most_uncertain_nodes(
        values.matrix("nodes.path").view(),
        values.vector("nodes.variances").view(),
        values.vector("nodes.weights").view(),
        measured.view(),
        9,
    )
    .unwrap();
    unit.check(
        "nodes.found",
        &Array1::from_iter(found.iter().map(|n| n.node as f64)),
    );
    unit.check(
        "nodes.scores",
        &Array1::from_iter(found.iter().map(|n| n.variance)),
    );
}
