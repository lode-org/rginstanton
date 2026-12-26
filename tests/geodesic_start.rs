//! The geodesic start against the starts the ring searches already use.
//!
//! The ring stores 32 nodes and stops at a force of `1e-8`. A counting surface
//! separates the calls of the start from those of the search, because the start
//! is paid for as well.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rginstanton::{
    PathSurface, PointSurface, ReferenceDiscretization, RingAction, RingClosure, RingSearch,
    RingSearchOptions, SaddleError, StationaryPoint, ThermalStartOptions, exact_eigh,
    optimize_ring, thermal_instanton_start,
};

const NODES: usize = 32;

/// `x^2 (1 - x) / 2`, and across it `2 (y - bend x^2)^2` on a surface of two
/// coordinates: a cubic well whose valley follows a parabola.
struct Cubic {
    dimension: usize,
    bend: f64,
}

impl Cubic {
    const STIFFNESS: f64 = 4.0;

    fn hessian(&self, q: ArrayView1<'_, f64>) -> Array2<f64> {
        let x = q[0];
        let along = 1.0 - 3.0 * x;
        if self.dimension == 1 {
            return array![[along]];
        }
        let slope = 2.0 * self.bend * x;
        let off = q[1] - self.bend * x * x;
        let cross = -Self::STIFFNESS * slope;
        array![
            [
                along + Self::STIFFNESS * (slope * slope - 2.0 * self.bend * off),
                cross
            ],
            [cross, Self::STIFFNESS]
        ]
    }

    /// The point of the valley at `x`.
    fn floor(&self, x: f64) -> Array1<f64> {
        let mut point = Array1::zeros(self.dimension);
        point[0] = x;
        if self.dimension > 1 {
            point[1] = self.bend * x * x;
        }
        point
    }

    fn ends(&self) -> (StationaryPoint, StationaryPoint) {
        let point = |x: f64, energy: f64| {
            let position = self.floor(x);
            let hessian = self.hessian(position.view());
            StationaryPoint {
                position,
                energy,
                hessian,
            }
        };
        (point(0.0, 0.0), point(2.0 / 3.0, 2.0 / 27.0))
    }
}

impl PointSurface for Cubic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let x = q[0];
        let energy = 0.5 * x * x * (1.0 - x);
        let force = x * (1.0 - 1.5 * x);
        if self.dimension == 1 {
            return Ok((energy, array![force]));
        }
        let off = q[1] - self.bend * x * x;
        let across = Self::STIFFNESS * off;
        Ok((
            energy + 0.5 * across * off,
            array![force - 2.0 * self.bend * x * across, across],
        ))
    }
}

impl PathSurface for Cubic {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows().into_iter().map(|row| self.hessian(row)).collect())
    }
}

#[derive(Default)]
struct Counts {
    gradients: AtomicUsize,
    hessians: AtomicUsize,
}

impl Counts {
    fn take(&self) -> (usize, usize) {
        (
            self.gradients.swap(0, Relaxed),
            self.hessians.swap(0, Relaxed),
        )
    }
}

struct Counted<'a> {
    surface: &'a Cubic,
    counts: Counts,
}

impl PointSurface for Counted<'_> {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.counts.gradients.fetch_add(1, Relaxed);
        self.surface.eval(q)
    }
}

impl PathSurface for Counted<'_> {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.counts.hessians.fetch_add(q.nrows(), Relaxed);
        self.surface.search_hessians(q)
    }
}

fn on_the_floor(surface: &Cubic, period: f64, x: impl Fn(f64) -> f64) -> Vec<Array1<f64>> {
    let step = period / (2.0 * NODES as f64);
    (0..NODES)
        .map(|j| surface.floor(x(step * (j as f64 + 0.5))))
        .collect()
}

fn search(surface: &Counted<'_>, period: f64, nodes: &[Array1<f64>]) -> RingSearch {
    let dimension = nodes[0].len();
    let action = RingAction::new(
        Array2::zeros((dimension, dimension)).view(),
        ReferenceDiscretization::default(),
        period,
        nodes.len(),
        RingClosure::Reflected,
    )
    .unwrap();
    let options = RingSearchOptions::default()
        .with_force_tolerance(1e-8)
        .with_maximum_iterations(80);
    let found = optimize_ring(&action, nodes, None, surface, &options, |_| {}).unwrap();
    assert!(found.converged(), "{:?}", found.state.residuals);
    assert!(found.state.residuals.force <= 1e-8);
    found
}

const WELLS: [Cubic; 3] = [
    Cubic {
        dimension: 1,
        bend: 0.0,
    },
    Cubic {
        dimension: 2,
        bend: 0.5,
    },
    Cubic {
        dimension: 2,
        bend: 1.0,
    },
];

/// The period `2 pi / |omega|` of the unstable mode at the saddle.
fn crossover(saddle: &StationaryPoint) -> f64 {
    let (values, _) = exact_eigh(saddle.hessian.view()).unwrap();
    2.0 * std::f64::consts::PI / (-values[0]).sqrt()
}

/// Calls and Hessians of the start, then calls, Hessians and steps of the
/// search from it and from the pulse.
const TABLE: [[usize; 8]; 6] = [
    [37, 0, 96, 64, 2, 192, 160, 5],
    [37, 0, 128, 96, 3, 224, 192, 6],
    [163, 0, 96, 64, 2, 160, 128, 4],
    [160, 0, 128, 96, 3, 160, 128, 4],
    [183, 0, 96, 64, 2, 224, 192, 6],
    [180, 0, 128, 96, 3, 224, 192, 6],
];

/// The turning points are roots to the last digit, and the rounding of another
/// processor changes how many calls they take. The counts here differ by less
/// than this.
const ROUNDING: usize = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    1
} else {
    30
};

/// Both searches end on one orbit, and the one from the geodesic start takes
/// fewer steps. The rows are the table of `docs/orgmode/geodesic.org`.
#[test]
fn a_geodesic_start_reaches_the_orbit_of_a_pulse_in_fewer_steps() {
    let mut table = TABLE.iter();
    for well in &WELLS {
        let (minimum, saddle) = well.ends();
        let surface = Counted {
            surface: well,
            counts: Counts::default(),
        };
        for multiple in [2.0, 5.0] {
            let period = multiple * crossover(&saddle);
            let start = thermal_instanton_start(
                &minimum,
                &saddle,
                period,
                1.0,
                &surface,
                &ThermalStartOptions::default(),
            )
            .unwrap();
            let built = surface.counts.take();
            let found = search(&surface, period, &start.nodes);
            let from_start = surface.counts.take();
            let pulse = on_the_floor(well, period, |t| 1.1 * (-t * t / 8.0).exp());
            let usual = search(&surface, period, &pulse);
            let from_pulse = surface.counts.take();
            println!(
                "| {} | {} | {multiple} | {} {} | {} {} | {} | {} {} | {} | {:.12} |",
                well.dimension,
                well.bend,
                built.0,
                built.1,
                from_start.0,
                from_start.1,
                found.state.counts.steps,
                from_pulse.0,
                from_pulse.1,
                usual.state.counts.steps,
                found.state.evaluation.action,
            );
            let gap = found.state.evaluation.action - usual.state.evaluation.action;
            assert!(gap.abs() <= 1e-12, "actions differ by {gap:e}");
            assert!(found.state.counts.steps < usual.state.counts.steps);
            let row = [
                built.0,
                built.1,
                from_start.0,
                from_start.1,
                found.state.counts.steps,
                from_pulse.0,
                from_pulse.1,
                usual.state.counts.steps,
            ];
            let expected = table.next().unwrap();
            assert!(row[0].abs_diff(expected[0]) < ROUNDING, "{row:?}");
            assert_eq!(row[1..], expected[1..]);
        }
    }
}

/// No motion that comes near the minimum has a period this short. The start is
/// the oscillation about the saddle and leads to the orbit, where a cosine that
/// is too small ends at rest on the saddle.
#[test]
fn a_period_just_above_the_crossover_starts_at_the_saddle() {
    let well = &WELLS[0];
    let (minimum, saddle) = well.ends();
    let period = crossover(&saddle) / 0.95;
    let surface = Counted {
        surface: well,
        counts: Counts::default(),
    };
    let start = thermal_instanton_start(
        &minimum,
        &saddle,
        period,
        1.0,
        &surface,
        &ThermalStartOptions::default(),
    )
    .unwrap();
    assert!(start.geodesic.is_none() && start.matching.is_none());
    let (calls, hessians) = surface.counts.take();
    assert!(calls <= 80 && hessians == 0, "{calls} {hessians}");
    let cosine = on_the_floor(well, period, |t| {
        2.0 / 3.0 + 0.05 * (2.0 * std::f64::consts::PI * t / period).cos()
    });
    let [start, cosine] = [&start.nodes, &cosine]
        .map(|nodes| search(&surface, period, nodes).state.evaluation.action);
    let at_rest = period * saddle.energy;
    assert!((cosine - at_rest).abs() < 1e-9, "{cosine} {at_rest}");
    assert!(start < 0.995 * at_rest, "{start} {at_rest}");
}
