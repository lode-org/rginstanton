//! The motion that `thermal_instanton_start` records, against orbits known by
//! other means.

use std::f64::consts::{PI, SQRT_2};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    PathSurface, PointSurface, ReferenceDiscretization, RingAction, RingClosure, RingSearchOptions,
    SaddleError, StationaryPoint, ThermalInstantonStart, ThermalStartOptions, exact_eigh,
    optimize_ring, thermal_instanton_start,
};

/// Wells of one coordinate: the potential and its first two derivatives.
#[derive(Clone, Copy, Debug)]
enum Well {
    /// `x^2 (1 - x) / 2`.
    Cubic,
    /// `(x^2 - 1)^2 / 4 + tilt (x - 1)^2 (x + 2) / 4`. Both minima stay at
    /// `-1` and `1`, and the one at `-1` has the energy `tilt`.
    Double { tilt: f64 },
}

impl Well {
    fn at(self, x: f64) -> [f64; 3] {
        match self {
            Self::Cubic => [0.5 * x * x * (1.0 - x), x - 1.5 * x * x, 1.0 - 3.0 * x],
            Self::Double { tilt } => [
                0.25 * (x * x - 1.0).powi(2) + 0.25 * tilt * (x - 1.0).powi(2) * (x + 2.0),
                (x * x - 1.0) * (x + 0.75 * tilt),
                2.0 * x * (x + 0.75 * tilt) + x * x - 1.0,
            ],
        }
    }

    fn point(self, x: f64) -> StationaryPoint {
        let [energy, _, curvature] = self.at(x);
        StationaryPoint {
            position: array![x],
            energy,
            hessian: array![[curvature]],
        }
    }

    fn ends(self) -> (f64, f64) {
        match self {
            Self::Cubic => (0.0, 2.0 / 3.0),
            Self::Double { tilt } => (1.0, -0.75 * tilt),
        }
    }

    fn start(self, multiple: f64) -> Result<ThermalInstantonStart, SaddleError> {
        let (minimum, saddle) = self.ends();
        let saddle = self.point(saddle);
        let period = multiple * crossover(&saddle);
        let options = ThermalStartOptions::default();
        thermal_instanton_start(&self.point(minimum), &saddle, period, 1.0, &self, &options)
    }

    /// The period of the orbit of energy `energy` through elliptic integrals.
    fn elliptic_period(self, energy: f64) -> f64 {
        match self {
            Self::Cubic => {
                let root = |mut x: f64| {
                    for _ in 0..60 {
                        let [value, slope, _] = self.at(x);
                        x -= (value - energy) / slope;
                    }
                    x
                };
                let near = (2.0 * energy).sqrt();
                let (a, b, c) = (root(-near), root(near), root(1.0));
                4.0 * elliptic_k(((b - a) / (c - a)).sqrt()) / (c - a).sqrt()
            }
            Self::Double { .. } => {
                let root = energy.sqrt();
                let far = (1.0 + 2.0 * root).sqrt();
                4.0 * SQRT_2 * elliptic_k(2.0 * root.sqrt() / far) / far
            }
        }
    }

    /// The same period as a sum over the angle between the turning points,
    /// which converges faster than any power of the number of points.
    fn summed_period(self, energy: f64) -> f64 {
        let (minimum, top) = self.ends();
        let turning = |mut below: f64, mut above: f64| {
            for _ in 0..200 {
                let middle = 0.5 * (below + above);
                if self.at(middle)[0] > energy {
                    above = middle;
                } else {
                    below = middle;
                }
            }
            0.5 * (below + above)
        };
        let ends = [turning(minimum, top), turning(-1.0, top)];
        let (center, half) = (0.5 * (ends[0] + ends[1]), 0.5 * (ends[0] - ends[1]));
        let count = 40_000;
        let step = PI / f64::from(count);
        (0..count)
            .map(|j| {
                let (sine, cosine) = ((f64::from(j) + 0.5) * step - 0.5 * PI).sin_cos();
                let above = self.at(center + half * sine)[0] - energy;
                2.0 * step * half * cosine / (2.0 * above).sqrt()
            })
            .sum()
    }
}

/// `K` of the complementary modulus, from the arithmetic-geometric mean.
fn elliptic_k(complement: f64) -> f64 {
    let (mut a, mut b) = (1.0, complement);
    for _ in 0..60 {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    0.5 * PI / a
}

/// The period `2 pi / |omega|` of the unstable mode at the saddle.
fn crossover(saddle: &StationaryPoint) -> f64 {
    let (values, _) = exact_eigh(saddle.hessian.view()).unwrap();
    2.0 * PI / (-values[0]).sqrt()
}

impl PointSurface for Well {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let [energy, slope, _] = self.at(q[0]);
        Ok((energy, array![slope]))
    }
}

impl PathSurface for Well {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.column(0)
            .iter()
            .map(|&x| array![[self.at(x)[2]]])
            .collect())
    }
}

fn assert_close(value: f64, reference: f64, relative: f64, what: &str) {
    assert!(
        (value - reference).abs() <= relative * reference.abs(),
        "{what}: {value:e} and not {reference:e}"
    );
}

#[test]
fn the_recorded_period_is_that_of_the_orbit_at_the_recorded_energy() {
    let double = Well::Double { tilt: 0.0 };
    for (well, multiples) in [
        (Well::Cubic, &[2.0, 3.0, 5.0, 20.0, 100.0][..]),
        (double, &[2.5, 5.0, 20.0, 100.0][..]),
    ] {
        for &multiple in multiples {
            let what = format!("{well:?} at {multiple}");
            let motion = well.start(multiple).unwrap().matching.unwrap();
            let exact = well.elliptic_period(motion.energy);
            assert_close(motion.period, exact, 1e-5, &what);
            assert!(motion.period_residual.abs() <= 1e-12 * exact, "{what}");
            assert_close(motion.log_energy.exp(), motion.energy, 1e-12, &what);
        }
    }
}

#[test]
fn both_turning_points_lie_on_the_recorded_energy() {
    for (well, multiple) in [
        (Well::Cubic, 2.0),
        (Well::Cubic, 5.0),
        (Well::Double { tilt: 0.0 }, 2.5),
        (Well::Double { tilt: 0.0 }, 5.0),
    ] {
        let what = format!("{well:?} at {multiple}");
        let motion = well.start(multiple).unwrap().matching.unwrap();
        let origin = well.ends().0;
        for turning in [&motion.inner_turning_point, &motion.outer_turning_point] {
            let energy = well.at(origin + turning[0])[0];
            assert_close(energy, motion.energy, 3e-6, &what);
        }
    }
}

/// The path ends on a slope below a far minimum that lies lower, or beside one
/// at the height of the first. Above a higher one it has no end.
#[test]
fn a_tilted_double_well_has_the_period_of_its_orbit() {
    for tilt in [1e-12, -1e-9, -1e-6, -1e-3, -0.2] {
        for multiple in [2.5, 5.0] {
            let what = format!("tilt {tilt} at {multiple}");
            let well = Well::Double { tilt };
            let motion = well.start(multiple).unwrap().matching.unwrap();
            assert_close(
                motion.period,
                well.summed_period(motion.energy),
                1e-5,
                &what,
            );
        }
    }
    assert!(Well::Double { tilt: 1e-3 }.start(5.0).is_err());
}

/// The equation of motion `x'' = V'(x)` from the outer turning point.
#[test]
fn the_nodes_are_the_places_of_the_motion_at_their_times() {
    let well = Well::Cubic;
    let start = well.start(2.0).unwrap();
    let per_link = 200;
    let step = start.period / (4 * start.nodes.len() * per_link) as f64;
    let (mut x, mut v) = (start.matching.unwrap().outer_turning_point[0], 0.0);
    let force = |x: f64| well.at(x)[1];
    for (j, node) in start.nodes.iter().enumerate() {
        for _ in 0..if j == 0 { per_link } else { 2 * per_link } {
            let (k1, l1) = (v, force(x));
            let (k2, l2) = (v + 0.5 * step * l1, force(x + 0.5 * step * k1));
            let (k3, l3) = (v + 0.5 * step * l2, force(x + 0.5 * step * k2));
            let (k4, l4) = (v + step * l3, force(x + step * k3));
            x += step / 6.0 * (k1 + 2.0 * (k2 + k3) + k4);
            v += step / 6.0 * (l1 + 2.0 * (l2 + l3) + l4);
        }
        assert!((node[0] - x).abs() <= 1e-5, "node {j}: {} and {x}", node[0]);
    }
}

#[test]
fn the_ring_has_more_nodes_at_a_lower_temperature() {
    for (multiple, nodes) in [(2.0, 32), (5.0, 32), (10.0, 64), (20.0, 128)] {
        assert_eq!(Well::Cubic.start(multiple).unwrap().nodes.len(), nodes);
    }
    let (minimum, saddle) = Well::Cubic.ends();
    let build = |nodes| {
        thermal_instanton_start(
            &Well::Cubic.point(minimum),
            &Well::Cubic.point(saddle),
            40.0 * PI,
            1.0,
            &Well::Cubic,
            &ThermalStartOptions::default().with_ring_nodes(nodes),
        )
    };
    let half = build(64).unwrap();
    assert_eq!((half.nodes.len(), half.enough_nodes), (64, Some(128)));
    for few in [1, 2, 32] {
        assert!(matches!(build(few), Err(SaddleError::Invalid(_))));
    }
}

/// The cubic well along `a` and `2 b^2` across it, where the axes are turned by
/// 30 degrees before the second coordinate is scaled by the root of its mass.
struct Valley {
    mass: f64,
}

impl Valley {
    fn axes(&self) -> [Array1<f64>; 2] {
        let (sine, cosine) = (PI / 6.0).sin_cos();
        let root = self.mass.sqrt();
        [array![cosine, sine / root], array![-sine, cosine / root]]
    }

    fn hessian(&self, q: ArrayView1<'_, f64>) -> Array2<f64> {
        let [along, across] = self.axes();
        let square = |axis: &Array1<f64>| {
            let column = axis.view().insert_axis(Axis(1));
            column.dot(&column.t())
        };
        square(&along) * (1.0 - 3.0 * along.dot(&q)) + square(&across) * 4.0
    }

    fn point(&self, x: f64) -> StationaryPoint {
        let (sine, cosine) = (PI / 6.0).sin_cos();
        let position = array![cosine * x, sine * x * self.mass.sqrt()];
        StationaryPoint {
            energy: Well::Cubic.at(x)[0],
            hessian: self.hessian(position.view()),
            position,
        }
    }
}

impl PointSurface for Valley {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let [along, across] = self.axes();
        let off = across.dot(&q);
        let [energy, slope, _] = Well::Cubic.at(along.dot(&q));
        Ok((
            energy + 2.0 * off * off,
            along * slope + across * (4.0 * off),
        ))
    }
}

impl PathSurface for Valley {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows().into_iter().map(|row| self.hessian(row)).collect())
    }
}

/// The energy of a converged ring is that of the true orbit. It goes as
/// `exp(-omega period)` with the softest frequency of the well, which turns the
/// ratio of two energies into a difference of periods.
#[test]
fn a_valley_across_a_light_and_a_heavy_mass_has_a_start() {
    for mass in [1.0, 100.0, 1836.0] {
        let valley = Valley { mass };
        let (minimum, saddle) = (valley.point(0.0), valley.point(2.0 / 3.0));
        let (squares, _) = exact_eigh(minimum.hessian.view()).unwrap();
        for multiple in [3.0, 5.0, 20.0] {
            let period = multiple * crossover(&saddle);
            let nodes = if multiple > 5.0 { 0 } else { 400 };
            let start = thermal_instanton_start(
                &minimum,
                &saddle,
                period,
                1.0,
                &valley,
                &ThermalStartOptions::default().with_ring_nodes(nodes),
            )
            .unwrap();
            let action = RingAction::new(
                Array2::zeros((2, 2)).view(),
                ReferenceDiscretization::default(),
                period,
                start.nodes.len(),
                RingClosure::Reflected,
            )
            .unwrap();
            let options = RingSearchOptions::default().with_force_tolerance(1e-9);
            let ring =
                optimize_ring(&action, &start.nodes, None, &valley, &options, |_| {}).unwrap();
            assert!(ring.converged(), "{mass} at {multiple}");
            if nodes == 0 {
                continue;
            }
            let last = &ring.state.path[nodes - 1];
            let (energy, slope) = valley.eval(last.view()).unwrap();
            let from_turning = 0.5 * period / (2.0 * nodes as f64);
            let energy = energy - 0.5 * from_turning.powi(2) * slope.dot(&slope);
            let apart = (start.matching.as_ref().unwrap().energy / energy).ln() / squares[0].sqrt();
            assert!(
                apart.abs() <= 5e-3 * period,
                "{mass} at {multiple}: {apart}"
            );
        }
    }
}
