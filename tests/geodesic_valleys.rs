//! Starts in valleys between a light and a heavy coordinate, in strongly
//! curved ones and in those with several channels.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array, s};
use rginstanton::{
    MetastableWell, PathSurface, PointSurface, PotentialEvaluation, ReferenceDiscretization,
    RigidMotion, RingAction, RingClosure, RingSearchOptions, SaddleError, StationaryPoint,
    ThermalInstantonStart, ThermalStartOptions, exact_eigh, optimize_ring, thermal_instanton_start,
};

/// Potentials of two coordinates, with `c(s) = s^2 (1 - s) / 2` along a
/// valley from the minimum at the origin.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// `c(s) + stiffness e^2` on axes turned by `degrees`.
    Straight { stiffness: f64, degrees: f64 },
    /// `c(x) + stiffness (y - bend x^2)^2 / 2`.
    Parabola { stiffness: f64, bend: f64 },
    /// The valley is a circle of this radius, and `s` the length on it.
    Circle { stiffness: f64, radius: f64 },
    /// Beyond the saddle the valley splits into two, of which `tilt` favours
    /// one.
    Fork { split: f64, tilt: f64 },
}

fn cubic(s: f64) -> (f64, f64) {
    (0.5 * s * s * (1.0 - s), s - 1.5 * s * s)
}

impl Shape {
    fn at(self, x: f64, y: f64) -> (f64, [f64; 2]) {
        match self {
            Self::Straight { stiffness, degrees } => {
                let (sine, cosine) = degrees.to_radians().sin_cos();
                let (energy, slope) = cubic(cosine * x + sine * y);
                let off = cosine * y - sine * x;
                let across = 2.0 * stiffness * off;
                (
                    energy + 0.5 * across * off,
                    [
                        cosine * slope - sine * across,
                        sine * slope + cosine * across,
                    ],
                )
            }
            Self::Parabola { stiffness, bend } => {
                let (energy, slope) = cubic(x);
                let off = y - bend * x * x;
                let across = stiffness * off;
                (
                    energy + 0.5 * across * off,
                    [slope - 2.0 * bend * x * across, across],
                )
            }
            Self::Circle { stiffness, radius } => {
                let (up, distance) = (radius - y, x.hypot(radius - y));
                let (sine, cosine) = (x / distance, up / distance);
                let (energy, slope) = cubic(radius * x.atan2(up));
                let off = distance - radius;
                let (across, along) = (stiffness * off, radius * slope / distance);
                (
                    energy + 0.5 * across * off,
                    [
                        across * sine + along * cosine,
                        along * sine - across * cosine,
                    ],
                )
            }
            Self::Fork { split, tilt } => {
                let (energy, slope) = cubic(x);
                let share = 1.0 / (1.0 + (-12.0 * (x - 0.75)).exp());
                let soft = -0.5 * (2.0 + split) * y * y + 4.0 * y.powi(4) + tilt * y;
                let pull = -(2.0 + split) * y + 16.0 * y.powi(3) + tilt;
                (
                    energy + y * y + share * soft,
                    [
                        slope + 12.0 * share * (1.0 - share) * soft,
                        2.0 * y + share * pull,
                    ],
                )
            }
        }
    }

    fn near_the_saddle(self) -> [f64; 2] {
        let s = 2.0 / 3.0;
        match self {
            Self::Straight { degrees, .. } => {
                let (sine, cosine) = degrees.to_radians().sin_cos();
                [cosine * s, sine * s]
            }
            Self::Parabola { bend, .. } => [s, bend * s * s],
            Self::Circle { radius, .. } => {
                let (sine, cosine) = (s / radius).sin_cos();
                [radius * sine, radius * (1.0 - cosine)]
            }
            Self::Fork { .. } => [s, 0.0],
        }
    }
}

/// A shape between a coordinate of mass one and one of this mass.
struct Valley {
    shape: Shape,
    root: f64,
    calls: AtomicUsize,
    hessians: AtomicUsize,
}

impl Valley {
    fn new(shape: Shape, mass: f64) -> Self {
        Self {
            shape,
            root: mass.sqrt(),
            calls: AtomicUsize::new(0),
            hessians: AtomicUsize::new(0),
        }
    }

    fn at(&self, q: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
        let (energy, [x, y]) = self.shape.at(q[0], q[1] / self.root);
        (energy, array![x, y / self.root])
    }

    /// Fourth-order differences of the gradient.
    fn hessian(&self, q: ArrayView1<'_, f64>) -> Array2<f64> {
        let mut hessian = Array2::zeros((2, 2));
        for (j, step) in [1e-3, 1e-3 * self.root].into_iter().enumerate() {
            let slope = |steps: f64| {
                let mut moved = q.to_owned();
                moved[j] += steps * step;
                self.at(moved.view()).1
            };
            let near = slope(1.0) - slope(-1.0);
            let far = slope(2.0) - slope(-2.0);
            hessian
                .column_mut(j)
                .assign(&((near * 8.0 - far) / (12.0 * step)));
        }
        (&hessian + &hessian.t()) * 0.5
    }

    fn stationary(&self, [x, y]: [f64; 2]) -> StationaryPoint {
        let mut position = array![x, y * self.root];
        for _ in 0..20 {
            let (_, slope) = self.at(position.view());
            let (values, modes) = exact_eigh(self.hessian(position.view()).view()).unwrap();
            position = &position - &modes.dot(&(modes.t().dot(&slope) / &values));
        }
        StationaryPoint {
            energy: self.at(position.view()).0,
            hessian: self.hessian(position.view()),
            position,
        }
    }

    fn ends(&self) -> (StationaryPoint, StationaryPoint) {
        (
            self.stationary([0.0, 0.0]),
            self.stationary(self.shape.near_the_saddle()),
        )
    }

    fn start(
        &self,
        multiple: f64,
        options: &ThermalStartOptions,
    ) -> Result<ThermalInstantonStart, SaddleError> {
        let (minimum, saddle) = self.ends();
        let period = multiple * crossover(&saddle);
        thermal_instanton_start(&minimum, &saddle, period, 1.0, self, options)
    }

    /// Calls of the surface so far, with a Hessian as the four gradients that
    /// central differences take.
    fn cost(&self) -> usize {
        self.calls.load(Relaxed) + 4 * self.hessians.load(Relaxed)
    }

    /// The action of the orbit that the search from `start` finds. It has one
    /// unstable direction.
    fn orbit(&self, start: &ThermalInstantonStart) -> f64 {
        let ring = RingAction::new(
            Array2::zeros((2, 2)).view(),
            ReferenceDiscretization::default(),
            start.period,
            start.nodes.len(),
            RingClosure::Reflected,
        )
        .unwrap();
        let options = RingSearchOptions::default().with_force_tolerance(1e-8);
        let found = optimize_ring(&ring, &start.nodes, None, self, &options, |_| {}).unwrap();
        assert!(found.converged(), "{:?} {}", self.shape, self.root);
        let state = &found.state;
        let well = MetastableWell::new(self.ends().0, RigidMotion::Held, 1.0).unwrap();
        well.require_orbit(&ring, &state.path, &state.native)
            .unwrap();
        assert_eq!(
            self.falling(&ring, &state.path),
            1,
            "{:?} {}",
            self.shape,
            self.root
        );
        state.evaluation.action
    }

    /// Directions in which the action of the stored nodes of `path` falls, from
    /// central differences of its gradient. A rate need not be resolved for it.
    fn falling(&self, ring: &RingAction, path: &[Array1<f64>]) -> usize {
        let gradient = |path: &[Array1<f64>]| {
            let native: Vec<_> = path
                .iter()
                .map(|node| {
                    let (energy, gradient) = self.at(node.view());
                    PotentialEvaluation { energy, gradient }
                })
                .collect();
            let found = ring.evaluate(path, &native).unwrap().gradient;
            Array1::from_iter(found.iter().flatten().copied())
        };
        let size = 2 * path.len();
        let step = 1e-6;
        let mut hessian = Array2::zeros((size, size));
        for k in 0..size {
            let moved = |sign: f64| {
                let mut moved = path.to_vec();
                moved[k / 2][k % 2] += sign * step;
                gradient(&moved)
            };
            hessian
                .column_mut(k)
                .assign(&((moved(1.0) - moved(-1.0)) / (2.0 * step)));
        }
        let (values, _) = exact_eigh(((&hessian + &hessian.t()) * 0.5).view()).unwrap();
        values.iter().filter(|&&value| value < 0.0).count()
    }
}

impl PointSurface for Valley {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Relaxed);
        Ok(self.at(q))
    }
}

impl PathSurface for Valley {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.hessians.fetch_add(q.nrows(), Relaxed);
        Ok(q.rows().into_iter().map(|row| self.hessian(row)).collect())
    }
}

/// A valley whose gradient has one component for its two coordinates.
struct Short(Valley);

impl PointSurface for Short {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = self.0.eval(q)?;
        Ok((energy, gradient.slice(s![..1]).to_owned()))
    }
}

impl PathSurface for Short {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.0.search_hessians(q)
    }
}

/// Without and with a held coordinate.
#[test]
fn a_gradient_of_the_wrong_size_is_refused() {
    let shape = Shape::Straight {
        stiffness: 0.5,
        degrees: 10.0,
    };
    for mass in [1.0, 1836.0] {
        let valley = Valley::new(shape, mass);
        let (minimum, saddle) = valley.ends();
        let period = 5.0 * crossover(&saddle);
        let options = ThermalStartOptions::default();
        let free = thermal_instanton_start(&minimum, &saddle, period, 1.0, &valley, &options)
            .unwrap()
            .basis
            .ncols();
        assert_eq!(free, if mass > 1.0 { 1 } else { 2 });
        let refused =
            thermal_instanton_start(&minimum, &saddle, period, 1.0, &Short(valley), &options)
                .unwrap_err();
        assert!(matches!(refused, SaddleError::Shape(_)), "{refused}");
    }
}

/// The period `2 pi / |omega|` of the unstable mode at the saddle.
fn crossover(saddle: &StationaryPoint) -> f64 {
    let (values, _) = exact_eigh(saddle.hessian.view()).unwrap();
    2.0 * PI / (-values[0]).sqrt()
}

const MASSES: [f64; 3] = [1.0, 100.0, 1836.0];

fn straight() -> impl Iterator<Item = Shape> {
    [0.5, 2.0, 10.0].into_iter().flat_map(|stiffness| {
        [10.0, 30.0, 60.0, 80.0]
            .into_iter()
            .map(move |degrees| Shape::Straight { stiffness, degrees })
    })
}

#[test]
fn a_straight_valley_starts_with_a_few_hundred_calls() {
    let mut costs = Vec::new();
    for shape in straight() {
        for mass in MASSES {
            let valley = Valley::new(shape, mass);
            let start = valley.start(5.0, &ThermalStartOptions::default()).unwrap();
            costs.push(valley.cost());
            valley.orbit(&start);
        }
    }
    costs.sort_unstable();
    assert!(costs[costs.len() / 2] <= 208, "{costs:?}");
    assert!(costs[costs.len() - 1] <= 1300, "{costs:?}");
}

/// The mean force on a held coordinate vanishes, and the geodesic lies in the
/// other one.
#[test]
fn a_coordinate_slower_than_the_period_is_held() {
    let shape = Shape::Straight {
        stiffness: 0.5,
        degrees: 10.0,
    };
    for mass in [1836.0, 20_000.0] {
        let valley = Valley::new(shape, mass);
        let start = valley.start(5.0, &ThermalStartOptions::default()).unwrap();
        assert!(valley.cost() <= 300, "{}", valley.cost());
        assert_eq!(start.basis.dim(), (2, 1));
        assert!((start.basis[(1, 0)] / start.basis[(0, 0)]).abs() < 0.02);
        let place = |node: &Array1<f64>| node[1] / valley.root;
        let slowest = start.nodes.iter().map(place).fold(f64::INFINITY, f64::min);
        let fastest = start.nodes.iter().map(place).fold(0.0, f64::max);
        assert!(slowest > 0.02 && fastest < 0.03, "{slowest} {fastest}");
        let forces: Vec<f64> = start
            .nodes
            .iter()
            .map(|node| valley.at(node.view()).1[1])
            .collect();
        let mean = forces.iter().sum::<f64>() / forces.len() as f64;
        let largest = forces.iter().fold(0.0_f64, |a, force| a.max(force.abs()));
        assert!(mean.abs() < 0.02 * largest, "{mean} of {largest}");
        let turning = start
            .basis
            .dot(&start.matching.as_ref().unwrap().outer_turning_point)
            + &start.origin;
        assert!((turning[0] - start.nodes[0][0]).abs() < 0.05);
        valley.orbit(&start);
    }
}

#[test]
fn a_curved_valley_has_a_start() {
    let parabola = |stiffness, bend| Shape::Parabola { stiffness, bend };
    let circle = |stiffness, radius| Shape::Circle { stiffness, radius };
    for (shape, masses, most) in [
        (parabola(4.0, 1.0), &MASSES[..], 500),
        (parabola(1.0, 2.0), &MASSES[..], 500),
        (parabola(4.0, 2.0), &MASSES[..], 500),
        (parabola(4.0, 3.0), &MASSES[..1], 500),
        (circle(8.0, 1.0), &MASSES[..], 500),
        (circle(30.0, 0.6), &MASSES[..], 800),
        (circle(30.0, 0.4), &MASSES[..], 800),
    ] {
        for &mass in masses {
            let valley = Valley::new(shape, mass);
            let start = valley
                .start(5.0, &ThermalStartOptions::default())
                .unwrap_or_else(|error| panic!("{shape:?} {mass}: {error}"));
            assert!(valley.cost() <= most, "{shape:?} {mass}: {}", valley.cost());
            valley.orbit(&start);
        }
    }
}

/// The tilt decides on the channel.
#[test]
fn a_valley_with_two_channels_has_a_start() {
    for split in [1.0, 3.0] {
        for mass in MASSES {
            let actions = [-0.1, 0.1].map(|tilt| {
                let valley = Valley::new(Shape::Fork { split, tilt }, mass);
                let start = valley.start(5.0, &ThermalStartOptions::default()).unwrap();
                assert!(valley.cost() <= 300, "{split} {mass}: {}", valley.cost());
                valley.orbit(&start)
            });
            assert!((actions[0] - actions[1]).abs() < 1e-9, "{actions:?}");
        }
    }
}

/// In the first valley the light coordinate crosses fast between two slow parts
/// of the motion, and 32 nodes step over it. In the second the heavy one is
/// held.
#[test]
fn a_ring_that_cannot_follow_the_motion_is_refused() {
    for (stiffness, degrees, few, most) in [(2.0, 30.0, 32, 1300), (0.5, 10.0, 8, 300)] {
        let valley = Valley::new(Shape::Straight { stiffness, degrees }, 1836.0);
        let options = ThermalStartOptions::default();
        let nodes = valley.start(5.0, &options).unwrap().nodes.len();
        let before = valley.cost();
        let refused = valley
            .start(5.0, &options.with_ring_nodes(few))
            .unwrap_err()
            .to_string();
        assert!(valley.cost() - before < most, "{}", valley.cost() - before);
        assert!(
            refused.contains(&format!("It takes {nodes} nodes")),
            "{refused}"
        );
    }
}

/// Most of 32 nodes rest in the well, and the search from them finds no orbit.
#[test]
fn a_start_with_too_few_nodes_has_the_number_it_takes() {
    let shape = Shape::Parabola {
        stiffness: 4.0,
        bend: 2.0,
    };
    let valley = Valley::new(shape, 1836.0);
    let options = ThermalStartOptions::default();
    let few = valley
        .start(5.0, &options.clone().with_ring_nodes(32))
        .unwrap();
    assert_eq!(few.nodes.len(), 32);
    let enough = few.enough_nodes.unwrap();
    assert!(enough > 64, "{enough}");
    let start = valley.start(5.0, &options).unwrap();
    assert_eq!(
        (start.nodes.len(), start.enough_nodes),
        (enough, few.enough_nodes)
    );
    valley.orbit(&start);
}

/// The chords of the first geodesic cross the walls, where its action is too
/// large by several percent. A second one starts with long links.
#[test]
fn a_geodesic_does_not_cross_the_walls() {
    for (bend, stiffness) in [(3.0, 4.0), (2.0, 16.0), (3.0, 16.0)] {
        let valley = Valley::new(Shape::Parabola { stiffness, bend }, 100.0);
        let start = valley.start(5.0, &ThermalStartOptions::default()).unwrap();
        assert!(start.geodesic.as_ref().unwrap().path.len() > 17);
        let action = valley.orbit(&start);
        let gap = start.matching.unwrap().abbreviated_action / action - 1.0;
        assert!(gap.abs() < 0.005, "{bend} {stiffness}: {gap}");
    }
}

/// Each doubling of the images doubles the weights of their links.
#[test]
fn mesh_weights_follow_every_refinement() {
    let shape = Shape::Parabola {
        stiffness: 4.0,
        bend: 2.0,
    };
    let valley = Valley::new(shape, 1836.0);
    let options = ThermalStartOptions::default().with_spatial_images(5);
    let mut weighted = options.clone();
    weighted.geodesic.mesh_weights = vec![1.0; 4];
    let start = valley.start(5.0, &weighted).unwrap();
    let plain = valley.start(5.0, &options).unwrap();
    let images = [&start, &plain].map(|start| start.geodesic.as_ref().unwrap().path.len());
    assert!(images[0] >= 17 && images[0] == images[1], "{images:?}");
    let [weighted, plain] = [start, plain].map(|start| start.matching.unwrap().abbreviated_action);
    assert!((weighted / plain - 1.0).abs() < 1e-6);
}

/// No motion along the geodesic is this short. The orbit is a small
/// oscillation about the saddle, whose action is below that of the saddle at
/// rest and grows with the period.
#[test]
fn a_period_near_the_crossover_starts_at_the_saddle() {
    let options = ThermalStartOptions::default();
    for degrees in [10.0, 30.0, 45.0] {
        for mass in [1.0, 4.0, 12.0] {
            let shape = Shape::Straight {
                stiffness: 1.0,
                degrees,
            };
            let mut last = 0.0;
            for multiple in [1.02, 1.1, 1.25, 1.5] {
                let valley = Valley::new(shape, mass);
                let start = valley.start(multiple, &options).unwrap();
                assert!(start.geodesic.is_none() && start.matching.is_none());
                assert!(valley.cost() <= 850, "{shape:?} {mass}: {}", valley.cost());
                assert!(start.energy_spread < 0.1, "{}", start.energy_spread);
                let action = valley.orbit(&start);
                let at_rest = start.period * valley.ends().1.energy;
                assert!(last < action && action < at_rest, "{shape:?} {mass}");
                last = action;
            }
        }
    }
}

/// Between equal masses the turned valley has the orbit of the straight one.
#[test]
fn an_oscillation_about_the_saddle_does_not_depend_on_the_axes() {
    let options = ThermalStartOptions::default();
    let actions = [0.0, 25.0, 70.0].map(|degrees| {
        let shape = Shape::Straight {
            stiffness: 1.0,
            degrees,
        };
        let valley = Valley::new(shape, 1.0);
        valley.orbit(&valley.start(1.3, &options).unwrap())
    });
    for action in actions {
        assert!((action / actions[0] - 1.0).abs() < 1e-10, "{actions:?}");
    }
}

/// The action of this valley falls with the amplitude at the crossover, so no
/// orbit grows out of the saddle.
#[test]
fn a_valley_without_a_small_orbit_is_refused() {
    let shape = Shape::Parabola {
        stiffness: 4.0,
        bend: 2.0,
    };
    let refused = Valley::new(shape, 100.0)
        .start(1.02, &ThermalStartOptions::default())
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("At 1.020 times the crossover period, no small oscillation"),
        "{refused}"
    );
}

#[test]
fn an_oscillation_about_the_saddle_takes_the_nodes_asked_for() {
    let shape = Shape::Straight {
        stiffness: 1.0,
        degrees: 45.0,
    };
    let valley = Valley::new(shape, 12.0);
    let options = ThermalStartOptions::default();
    let start = valley
        .start(1.25, &options.clone().with_ring_nodes(50))
        .unwrap();
    assert_eq!((start.nodes.len(), start.enough_nodes), (50, Some(32)));
    valley.orbit(&start);
    let bounded = valley.start(1.25, &options.with_proposal_radius(1.0));
    assert!(bounded.is_err());
}

/// A valley whose gradients are per angstrom where its positions are in bohr.
struct Scaled(Valley, f64);

impl PointSurface for Scaled {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = self.0.at(q);
        Ok((energy, gradient * self.1))
    }
}

impl PathSurface for Scaled {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows()
            .into_iter()
            .map(|row| self.0.hessian(row) * self.1)
            .collect())
    }
}

/// Near the crossover the height of a ring says little about its energies, so
/// their change is compared with their range.
#[test]
fn an_oscillation_with_forces_in_a_wrong_unit_is_refused() {
    let shape = Shape::Straight {
        stiffness: 1.0,
        degrees: 45.0,
    };
    for factor in [0.529_177, 1.889_726, 27.2114] {
        let valley = Valley::new(shape, 12.0);
        let (mut minimum, mut saddle) = valley.ends();
        minimum.hessian *= factor;
        saddle.hessian *= factor;
        let period = 1.02 * crossover(&saddle);
        let options = ThermalStartOptions::default();
        let surface = Scaled(valley, factor);
        let start = thermal_instanton_start(&minimum, &saddle, period, 1.0, &surface, &options);
        assert!(start.is_err(), "{factor}");
    }
}

/// The 32 nodes of the default start have links that are too long for the
/// vibration across these valleys. One search stops at a singular step, one
/// converges on a path that is no orbit, and one runs into its limit.
#[test]
fn a_stiff_bent_valley_has_a_rate_with_the_default_nodes() {
    let hbar = 0.05;
    for (stiffness, bend, period, end) in [
        (16.0, 0.6, 24.0, "too long"),
        (16.0, 0.3, 24.0, "is no orbit"),
        (25.0, 0.3, 28.0, "IterationLimit"),
    ] {
        let valley = Valley::new(Shape::Parabola { stiffness, bend }, 1.0);
        let (minimum, saddle) = valley.ends();
        let well = MetastableWell::new(minimum.clone(), RigidMotion::Held, hbar).unwrap();
        let rate = |nodes: usize, search: RingSearchOptions| {
            let options = ThermalStartOptions::default().with_ring_nodes(nodes);
            let start = thermal_instanton_start(&minimum, &saddle, period, hbar, &valley, &options)
                .unwrap();
            let kind = ReferenceDiscretization::default();
            let nodes = start.nodes.len();
            let curvature = minimum.hessian.view();
            let ring =
                RingAction::new(curvature, kind, period, nodes, RingClosure::Reflected).unwrap();
            let before = valley.calls.load(Relaxed);
            let found = optimize_ring(&ring, &start.nodes, None, &valley, &search, |_| {}).unwrap();
            let calls = valley.calls.load(Relaxed) - before;
            assert_eq!(found.state.counts.evaluations, calls);
            if !found.converged() {
                return Err(format!("{:?}", found.status));
            }
            let state = &found.state;
            let hessians: Vec<_> = state
                .path
                .iter()
                .map(|node| valley.hessian(node.view()))
                .collect();
            well.ring_rate(&found.ring, &state.path, &state.native, &hessians)
                .map(|rate| {
                    (
                        nodes,
                        found.ring.nodes(),
                        rate.log_rate,
                        rate.log_rate_error,
                    )
                })
                .map_err(|refused| refused.to_string())
        };
        let once = rate(0, RingSearchOptions::default().with_maximum_nodes(0)).unwrap_err();
        assert!(once.contains(end), "{once}");
        let (given, used, found, error) = rate(0, RingSearchOptions::default()).unwrap();
        assert!(given == 32 && used > 128, "{given} {used}");
        let (given, used, fine, own) = rate(512, RingSearchOptions::default()).unwrap();
        assert_eq!((given, used), (512, 512));
        assert!(error < 0.2 && own < 0.02, "{error} {own}");
        assert!((found - fine).abs() < error, "{found} {fine} {error}");
    }
}
