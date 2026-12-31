//! Rates through stationary rings, what an error of the surface does to them
//! and the widths of the rings against `ring_rates.txt`.
use std::f64::consts::PI;
use std::slice::from_ref;

use ndarray::{Array1, Array2, array, s};
use rginstanton::{
    CyclicChain, MassMetric, MetastableWell, PotentialEvaluation, RateResponse,
    ReferenceDiscretization, RigidMotion, RigidOrbit, RingAction, RingClosure, RingFluctuations,
    StationaryPoint, exact_eigh,
};

use crate::read::{Reference, Unit, check_inertia};

fn values() -> Reference {
    Reference::parse(include_str!("ring_rates.txt"))
}

/// The symmetric matrices in the rows of `key`.
fn matrices(values: &Reference, key: &str) -> Vec<Array2<f64>> {
    let square = |row: Array1<f64>| {
        let d = row.len().isqrt();
        Array2::from_shape_vec((d, d), row.to_vec()).unwrap()
    };
    values.rows(key).into_iter().map(square).collect()
}

fn evaluations(values: &Reference, key: &str) -> Vec<PotentialEvaluation> {
    let energies = values.vector(&format!("{key}.energies"));
    let gradients = values.rows(&format!("{key}.gradients"));
    energies
        .into_iter()
        .zip(gradients)
        .map(|(energy, gradient)| PotentialEvaluation { energy, gradient })
        .collect()
}

/// A positive covariance of `count` numbers.
fn covariance(count: usize) -> Array2<f64> {
    Array2::from_shape_fn((count, count), |(a, b)| (-0.1 * a.abs_diff(b) as f64).exp())
}

/// A stationary ring with free links.
struct Ring {
    action: RingAction,
    path: Vec<Array1<f64>>,
    hessians: Vec<Array2<f64>>,
    motion: RigidMotion,
}

impl Ring {
    fn new(values: &Reference, key: &str, duration: f64, motion: RigidMotion) -> Self {
        let path = values.rows(&format!("{key}.path"));
        let d = path[0].len();
        let free = Array2::zeros((d, d));
        let kind = ReferenceDiscretization::default();
        let closure = RingClosure::Periodic;
        Self {
            action: RingAction::new(free.view(), kind, duration, path.len(), closure).unwrap(),
            path,
            hessians: matrices(values, &format!("{key}.hessians")),
            motion,
        }
    }

    fn fluctuations(&self) -> RingFluctuations {
        RingFluctuations::new(&self.action, &self.path, &self.hessians, &self.motion).unwrap()
    }

    /// Compares how the rate out of `well` answers the surface with the values
    /// of `key`, at the points for which there are any. The derivatives of the
    /// Hessians were taken with the weights that are compared here.
    fn check_response(&self, unit: &mut Unit, key: &str, well: &MetastableWell) -> RateResponse {
        let values = unit.values();
        let key = |name: &str| format!("{key}.{name}");
        let traces = values.matrix(&key("traces"));
        let points = traces.nrows();
        let response = well.ring_response(&self.action, &self.path, &self.hessians, |all, _| {
            let mut bent = Array2::zeros(all.raw_dim());
            bent.slice_mut(s![..points, ..]).assign(&traces);
            Ok(bent)
        });
        let response = response.unwrap();
        let energies = response.energies.slice(s![..points]);
        let gradients = response.gradients.slice(s![..points, ..]);
        let channels: Vec<_> = energies.iter().chain(&gradients.t()).copied().collect();
        unit.check(&key("channels"), &channels);
        let curvatures = response.curvatures[..points].iter().flatten();
        unit.check(&key("curvatures"), curvatures);

        let about = self.fluctuations();
        let unstable = about.unstable_mode().unwrap();
        unit.number(&key("unstable"), unstable.curvature);
        let shift = about.shift(&values.rows(&key("pushes"))).unwrap();
        let second_order = -shift.action / values.number("hbar");
        unit.number(&key("second_order"), second_order);
        response
    }
}

/// Three atoms with a well and a saddle.
struct Molecule {
    hbar: f64,
    duration: f64,
    masses: Array1<f64>,
    motion: RigidMotion,
    minimum: StationaryPoint,
    saddle: StationaryPoint,
    well: MetastableWell,
    ring: Ring,
}

impl Molecule {
    fn new(values: &Reference) -> Self {
        let number = |name: &str| values.number(&format!("molecule.{name}"));
        let hbar = values.number("hbar");
        let duration = number("duration");
        let masses = values.vector("molecule.masses");
        let metric = MassMetric::coordinates(masses.view(), masses.len()).unwrap();
        let motion = RigidMotion::Molecule(metric);
        let [minimum, saddle] = ["well", "saddle"].map(|name| StationaryPoint {
            position: values.vector(&format!("molecule.{name}.position")),
            energy: number(&format!("{name}.energy")),
            hessian: values.matrix(&format!("molecule.{name}.hessian")),
        });
        let well = MetastableWell::new(minimum.clone(), motion.clone(), hbar).unwrap();
        Self {
            hbar,
            duration,
            masses,
            well: well.with_equivalent(number("equivalent")).unwrap(),
            minimum,
            saddle,
            ring: Ring::new(values, "molecule.ring", duration, motion.clone()),
            motion,
        }
    }

    /// `ln det` of the mean tensor of inertia of the `nodes` in an orbit.
    fn log_inertia(&self, orbit: &RigidOrbit, nodes: usize) -> f64 {
        let nodes = nodes as f64;
        let mass = nodes * self.masses.sum() / 3.0;
        let turns = orbit.log_volume - 1.5 * mass.ln();
        2.0 * (turns - (8.0 * PI * PI).ln()) - 3.0 * nodes.ln()
    }
}

/// The direction of `q_(j+1) - q_(j-1)` over all nodes, across `rigid`.
fn phase(path: &[Array1<f64>], rigid: &Array2<f64>) -> Array1<f64> {
    let n = path.len();
    let mut along: Array1<f64> = (0..n)
        .flat_map(|j| &path[(j + 1) % n] - &path[(j + n - 1) % n])
        .collect();
    for _ in 0..2 {
        along -= &rigid.dot(&rigid.t().dot(&along));
    }
    let length = along.dot(&along).sqrt();
    along / length
}

#[test]
fn rates_of_a_molecule() {
    let values = values();
    let molecule = Molecule::new(&values);
    let mut shape = Unit::new("MolecularGeometry", &values, 1e-13);
    for (name, point) in [("well", &molecule.minimum), ("saddle", &molecule.saddle)] {
        let key = |part: &str| format!("molecule.{name}.{part}");
        let orbit = molecule.motion.orbit(from_ref(&point.position)).unwrap();
        let rigid = orbit.directions.dot(&orbit.directions.t());
        shape.check(&key("rigid"), &rigid);
        shape.check(&key("inner"), &(Array2::eye(9) - &rigid));
        shape.logarithm(&key("log_inertia"), molecule.log_inertia(&orbit, 1));
    }

    let Molecule { ring, well, .. } = &molecule;
    let (n, h) = (ring.path.len(), ring.action.step());
    let native = evaluations(&values, "molecule.ring");
    let forces = ring.action.evaluate(&ring.path, &native).unwrap().gradient;
    assert!(forces.iter().flatten().all(|f| f.abs() < 1e-13));
    let found = well
        .ring_rate(&ring.action, &ring.path, &native, &ring.hessians)
        .unwrap();

    // The ring collapsed to the minimum. The C++ units leave out the classical
    // partition function of its six rigid motions, along each of which the
    // orbit of all nodes is longer than that of one by `sqrt(n)`.
    let hessians = vec![molecule.minimum.hessian.clone(); n];
    let links = ring.action.fluctuation_links(&hessians).unwrap();
    let orbit = vec![molecule.minimum.position.clone(); n];
    let orbit = molecule.motion.orbit(&orbit).unwrap();
    let resting = CyclicChain::new(&links, None, Some(orbit.directions.view())).unwrap();
    let resting = resting.determinant();
    let rigid = 3.0 * (2.0 * PI * molecule.hbar * molecule.duration * n as f64).ln();
    let beads = resting.log_density(molecule.hbar).unwrap() + rigid;

    let over = well
        .log_transition_state_rate(&molecule.saddle, molecule.duration)
        .unwrap();
    // The tunnelling factor there has no well, so that its two partition
    // functions, that of the ring and the exact one, do not cancel.
    let rest = values.number("molecule.well.log_partition");
    let log_tunnelling = found.mesh_log_rate - over + beads - rest;

    let mut blocks = Unit::new("MolecularBlockRate", &values, 1e-11);
    check_inertia(&values, "molecule.block", found.inertia);
    let log_det = found.log_determinant_ratio + resting.log_abs_det.unwrap();
    blocks.logarithm("molecule.block.log_det", log_det);
    let orbit = molecule.motion.orbit(&ring.path).unwrap();
    let log_inertia = molecule.log_inertia(&orbit, n);
    blocks.logarithm("molecule.block.log_inertia", log_inertia);
    blocks.number("molecule.block.links", (found.phase_speed * h).powi(2));
    blocks.number("molecule.block.phase_residual", found.phase_residual);
    blocks.logarithm("molecule.block.log_rate", found.mesh_log_rate);
    blocks.logarithm("molecule.block.log_tunnelling", log_tunnelling);

    // All curvatures across the rigid motions, which are put above them.
    let rigid = orbit.directions.dot(&orbit.directions.t());
    let across = Array2::<f64>::eye(9 * n) - &rigid;
    let links = ring.action.fluctuation_links(&ring.hessians).unwrap();
    let chain = CyclicChain::new(&links, None, None).unwrap();
    let inner = across.dot(&chain.apply(across.view()).unwrap()) / h;
    let (curvatures, directions) = exact_eigh((inner + rigid * 1e3).view()).unwrap();
    let inner = s![..9 * n - 6];
    let curvatures = curvatures.slice(inner);
    let overlaps = phase(&ring.path, &orbit.directions).dot(&directions);
    let overlaps = overlaps.slice(inner);
    let closest = |a: &usize, b: &usize| overlaps[*a].abs().total_cmp(&overlaps[*b].abs());
    let p = (0..overlaps.len()).max_by(closest).unwrap();
    let mut modes = Unit::new("MolecularRingRate", &values, 1e-11);
    modes.logarithm("molecule.well.log_ring_partition", beads);
    modes.logarithm("molecule.log_transition_state_rate", over);
    modes.check("molecule.modes.eigenvalues", curvatures);
    modes.check("molecule.modes.phase", &[p as f64, overlaps[p].abs()]);
    // These rates leave out the curvature `p` of the phase. The determinant
    // across the plane with the unit normal `n` is the product of the others
    // times `(n . u_p)^2 + c_p sum_k (n . u_k)^2 / c_k`.
    let others: f64 = (0..overlaps.len())
        .filter(|k| *k != p)
        .map(|k| overlaps[k].powi(2) / curvatures[k])
        .sum();
    let plane = 0.5 * (overlaps[p].powi(2) + curvatures[p] * others).ln();
    modes.logarithm("molecule.modes.log_rate", found.mesh_log_rate + plane);
    modes.logarithm("molecule.modes.log_tunnelling", log_tunnelling + plane);
}

#[test]
fn responses_of_a_rate() {
    let values = values();
    let mut unit = Unit::new("InstantonRatePosterior", &values, 1e-10);
    let molecule = Molecule::new(&values);
    let key = "molecule.response";
    molecule.ring.check_response(&mut unit, key, &molecule.well);

    let minimum = StationaryPoint {
        position: Array1::zeros(2),
        energy: 0.0,
        hessian: array![[1.0, 0.0], [0.0, 4.0]],
    };
    let well = MetastableWell::new(minimum, RigidMotion::Held, molecule.hbar).unwrap();
    let duration = values.number("channel.duration");
    let [coarse, fine] = [16, 32].map(|n| {
        let channel = format!("channel.{n}");
        let key = |name: &str| format!("{channel}.{name}");
        let ring = Ring::new(&values, &channel, duration, RigidMotion::Held);
        let response = ring.check_response(&mut unit, &channel, &well);
        let errors = covariance(3 * (n + 1));
        unit.number(&key("variance"), response.variance(errors.view()).unwrap());
        let extra = evaluations(&values, &key("extra"));
        let bent = matrices(&values, &key("extra.hessians"));
        let change = response.change(&extra, Some(&bent)).unwrap();
        unit.number(&key("change"), change);
        ["change_by_speed", "change_by_length"].map(|name| values.number(&key(name)) - change)
    });
    // Without the plane of the phase the response is another one by an error
    // of the time step only. With the length of the ring in place of its speed
    // it is that of another rate.
    assert!(4.0 * fine[0].abs() < coarse[0].abs());
    assert!(coarse[1] > 0.1 && fine[1] > 0.1);
}

#[test]
fn widths_of_a_ring() {
    let values = values();
    let mut unit = Unit::new("RingCentroidSpread", &values, 1e-11);
    let molecule = Molecule::new(&values);
    let about = molecule.ring.fluctuations();
    let spread = about.spread(molecule.hbar).unwrap();
    let errors = covariance(10 * molecule.ring.path.len());
    let model = about.shift_width(errors.view()).unwrap();
    let roots = molecule.masses.mapv(f64::sqrt);
    for (name, width) in [
        ("centroid", &spread.centroid),
        ("orbit", &spread.orbit),
        ("thermal", &spread.thermal),
        ("physical", &spread.total()),
        ("model", &model),
    ] {
        unit.check(&format!("molecule.spread.{name}"), &(width / &roots));
    }
}
