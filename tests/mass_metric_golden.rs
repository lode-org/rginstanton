//! Fixed-energy paths against reference samples distributed with rgsaddle 0.8.0.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    BandSurface, FixedEnergySeed, FixedEnergyTrajectory, LineNebConfig, LineNebSession,
    PointSurface, SaddleError, arc_at_time, fixed_energy_action, fixed_energy_action_force,
    fixed_energy_mep_seed,
};
use std::collections::BTreeMap;
const LIGHT: f64 = 1.008;
const HEAVY: f64 = 15.999;

fn atom_masses() -> Array1<f64> {
    array![LIGHT, HEAVY]
}

fn coordinate_masses() -> Array1<f64> {
    Array1::from(vec![LIGHT, LIGHT, LIGHT, HEAVY, HEAVY, HEAVY])
}

fn energy_gradient(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let x0 = x[0];
    let well = 0.25 * (x0 * x0 - 1.0).powi(2);
    let mut transverse = 0.0;
    let mut gradient = Array1::zeros(x.len());
    gradient[0] = x0 * x0 * x0 - x0;
    for index in 1..x.len() {
        transverse += 0.5 * x[index] * x[index];
        gradient[index] = x[index];
    }
    (well + transverse, gradient)
}

struct SaddleWell;

impl PointSurface for SaddleWell {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok(energy_gradient(x))
    }
}

impl BandSurface for SaddleWell {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (image, row) in positions.outer_iter().enumerate() {
            let (energy, gradient) = energy_gradient(row);
            energies[image] = energy;
            gradients.row_mut(image).assign(&gradient);
        }
        Ok(())
    }
}

/// Coupled bowl so a shot along a mixed normal feels both masses.
fn stored() -> BTreeMap<&'static str, Vec<f64>> {
    let mut map: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut name: Option<&'static str> = None;
    let text = include_str!("data/mass_metric_golden.txt");
    let names = [
        "irc_gs2",
        "irc_morokuma",
        "irc_sella",
        "irc_launch",
        "line_action",
        "line_force",
        "line_session",
        "line_seed",
        "tunnel",
        "ohtst_surface",
        "plane_maps",
    ];
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("ITEM ") {
            let key = rest.split_whitespace().next().expect("item name");
            let key = names
                .into_iter()
                .find(|candidate| *candidate == key)
                .unwrap_or_else(|| panic!("unknown item {key}"));
            name = Some(key);
            map.insert(key, Vec::new());
        } else if let Some(key) = name {
            map.get_mut(key)
                .expect("item")
                .push(line.parse().unwrap_or_else(|_| panic!("float {line}")));
        }
    }
    map
}

fn expect_close(stored: &BTreeMap<&'static str, Vec<f64>>, name: &str, got: &[f64]) {
    let expected = stored
        .get(name)
        .unwrap_or_else(|| panic!("missing stored {name}"));
    assert_eq!(got.len(), expected.len(), "{name}");
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let gap = (got - expected).abs();
        let tolerance = 1.0e-9 * expected.abs();
        assert!(
            gap <= tolerance,
            "{name}[{index}] got {got:.17e} stored {expected:.17e}"
        );
    }
}
fn launch_mode() -> Array1<f64> {
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    mode
}

fn line_images() -> Array2<f64> {
    array![
        [-0.35, 0.02, -0.01, 0.04, 0.0, 0.01],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.28, -0.03, 0.02, -0.01, 0.05, -0.02],
    ]
}

struct ImageTable {
    positions: Array2<f64>,
    energies: Array1<f64>,
    gradients: Array2<f64>,
}

fn line_table() -> Result<ImageTable, SaddleError> {
    let positions = line_images();
    let mut energies = Array1::zeros(positions.nrows());
    let mut gradients = Array2::zeros(positions.raw_dim());
    BandSurface::eval(&SaddleWell, positions.view(), &mut energies, &mut gradients)?;
    Ok(ImageTable {
        positions,
        energies,
        gradients,
    })
}

fn tunneling() -> Result<Vec<f64>, SaddleError> {
    let positions = line_images();
    let mut gradients = Array2::zeros(positions.raw_dim());
    let mut energies = Array1::zeros(positions.nrows());
    BandSurface::eval(&SaddleWell, positions.view(), &mut energies, &mut gradients)?;
    let trajectory =
        FixedEnergyTrajectory::from_gradients(&positions, &gradients, coordinate_masses().view())?;
    let half = trajectory.half(0.25, 80)?;
    let mut out = Vec::new();
    out.push(half.len() as f64);
    for point in &half {
        out.push(point.time);
        out.push(point.arc);
        out.push(point.velocity);
    }
    let mid = 0.5 * half.last().map(|point| point.time).unwrap_or(0.0);
    out.push(arc_at_time(&half, mid)?);
    out.push(trajectory.period(0.25, 80)?);
    Ok(out)
}

#[test]
fn line_neb_matches_stored_values() {
    let stored = stored();
    let table = line_table().expect("images");
    let masses = coordinate_masses();
    let action = fixed_energy_action(
        table.positions.view(),
        table.energies.view(),
        masses.view(),
        0.05,
        1.0,
    )
    .expect("action");
    expect_close(&stored, "line_action", &[action]);
    let force = fixed_energy_action_force(
        table.positions.view(),
        table.energies.view(),
        table.gradients.view(),
        masses.view(),
        0.05,
        1.0,
    )
    .expect("force");
    expect_close(
        &stored,
        "line_force",
        force.as_slice().expect("force layout"),
    );
    let config = LineNebConfig::default()
        .with_energy(0.05)
        .with_masses(masses)
        .with_time_step(0.05)
        .with_reduced_planck(1.0)
        .with_spring_k(0.4);
    let mut session = LineNebSession::new(config, table.positions).expect("session");
    let report = session.step(&SaddleWell).expect("session step");
    let mut values = session
        .positions()
        .as_slice()
        .expect("position layout")
        .to_vec();
    values.push(report.action);
    values.push(report.max_interior_perpendicular);
    values.push(report.max_interior_spring);
    values.push(report.max_endpoint_optimized);
    values.push(report.iteration as f64);
    expect_close(&stored, "line_session", &values);
    let seed = FixedEnergySeed::default()
        .with_saddle_energy(0.25)
        .with_target_energy(0.2)
        .with_images(3)
        .with_max_evaluations(400);
    let images = fixed_energy_mep_seed(
        &SaddleWell,
        Array1::zeros(6).view(),
        launch_mode().view(),
        coordinate_masses().view(),
        seed,
    )
    .expect("seed");
    expect_close(
        &stored,
        "line_seed",
        images.as_slice().expect("seed layout"),
    );
}

#[test]
fn tunneling_path_matches_stored_values() {
    let stored = stored();
    expect_close(&stored, "tunnel", &tunneling().expect("trajectory"));
}
