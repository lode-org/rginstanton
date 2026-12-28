//! Search for an instanton of small amplitude.
//!
//! Below the crossover temperature the instanton grows out of the path that
//! rests on the saddle point. While it is small, the action depends on the
//! amplitude `a` of the softest motion of the ring as `A a^2 + B a^4` with
//! `A < 0 < B` (Grabert and Weiss, Phys. Rev. Lett. 53, 1787 (1984),
//! doi:10.1103/PhysRevLett.53.1787). The path at rest, `a = 0`, and the
//! instanton, `a^2 = -A / 2 B`, are both stationary and lie close together.
//! [`optimize_ring`] may end on either, and the curvature that sets its steps
//! vanishes between them.
//!
//! [`optimize_ring_amplitude`] searches on planes of constant amplitude, on
//! which the rest of the equations stays regular. The force that holds such a
//! plane is `2 A a + 4 B a^3`. Divided by `a` it is linear in `a^2`, so that a
//! secant in `a^2` finds its zero with a few planes. The zero stays bracketed,
//! and an end of the bracket that is kept twice in a row counts half (Dowell
//! and Jarratt, BIT 11, 168 (1971), doi:10.1007/BF01934364).
//!
//! With `B < 0` the instanton does not grow out of the saddle point
//! (Chudnovsky, Phys. Rev. A 46, 8011 (1992), doi:10.1103/PhysRevA.46.8011).
//! Its amplitude is not small at the crossover, and `optimize_ring` finds it.
//!
//! # Examples
//!
//! For the barrier `-q^2 / 2 + q^4 / 4` the softest motion has the curvature
//! `c = 4 sin^2(pi / n) / h^2 - 1` on a ring of `n` links, and a small orbit
//! has the amplitude `a^2 = -4 c / 3`:
//!
//! ```
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
//! use rginstanton::{
//!     PathConstraints, PathSurface, PointSurface, ReferenceDiscretization, RingAction,
//!     RingAmplitudeOptions, RingClosure, SaddleError, optimize_ring_amplitude,
//! };
//! use std::f64::consts::PI;
//!
//! struct Barrier;
//! impl PointSurface for Barrier {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let q = q[0];
//!         Ok((q * q * (0.25 * q * q - 0.5), array![q * q * q - q]))
//!     }
//! }
//! impl PathSurface for Barrier {
//!     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
//!         Ok(q.iter().map(|q| array![[3.0 * q * q - 1.0]]).collect())
//!     }
//! }
//!
//! // The crossover is at the period 2 pi. Half of the ring runs from one
//! // turning point to the other.
//! let (nodes, period) = (50, 6.4);
//! let kind = ReferenceDiscretization::default();
//! let free = array![[0.0]];
//! let ring = RingAction::new(free.view(), kind, period, nodes, RingClosure::Reflected)?;
//! let swing: Array1<f64> = (0..nodes)
//!     .map(|j| ((j as f64 + 0.5) * PI / nodes as f64).cos())
//!     .collect();
//! let size = (0.5 * nodes as f64).sqrt();
//! let start: Vec<_> = swing.iter().map(|q| array![0.05 * q]).collect();
//! let normal = (&swing / size).insert_axis(Axis(1));
//! let planes = PathConstraints::new(normal, array![0.05 * size])?;
//!
//! let options = RingAmplitudeOptions::default();
//! let found = optimize_ring_amplitude(&ring, &start, &planes, &Barrier, &options, |_| ())?;
//! assert!(found.converged());
//! let amplitude = found.samples[found.selected].amplitude / size;
//! let softest = (2.0 / ring.step() * (0.5 * PI / nodes as f64).sin()).powi(2) - 1.0;
//! assert!((amplitude / (-4.0 * softest / 3.0).sqrt() - 1.0).abs() < 0.01);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::Array1;

use crate::error::SaddleError;
use crate::path_search::{PathConstraints, PathSearchStatus, PathSurface, largest_norm};
use crate::ring::RingAction;
use crate::ring_search::{
    RingSearch, RingSearchOptions, RingState, has_reference_to_leave, optimize_ring,
};

/// Planes and tolerances of [`optimize_ring_amplitude`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RingAmplitudeOptions {
    /// The search on each plane. The constraints may hold the path there,
    /// whatever [`RingSearchOptions::full_stationarity`] says. The force
    /// tolerance is also that of the instanton.
    pub search: RingSearchOptions,
    /// The constraint that fixes the amplitude; with none it is the last.
    pub amplitude: Option<usize>,
    /// A constraint that may hold the instanton as well. The nodes of a coarse
    /// ring hold an orbit in place, so that only some phases are stationary.
    /// With its phase held there is one for every phase, and
    /// [`log_family_rate`](crate::log_family_rate) sums over them.
    pub phase: Option<usize>,
    /// The first amplitude, in units of the target of its constraint.
    pub lower_factor: f64,
    /// The second amplitude in the same units. Where the action already grows
    /// at the first, the second is half of that instead.
    pub upper_factor: f64,
    /// Planes that may be searched. A first guess that is far off takes one
    /// for every factor of two.
    pub maximum_samples: usize,
}

impl Default for RingAmplitudeOptions {
    fn default() -> Self {
        Self {
            search: RingSearchOptions::default(),
            amplitude: None,
            phase: None,
            lower_factor: 1.0,
            upper_factor: 4.0,
            maximum_samples: 12,
        }
    }
}

with_setters!(RingAmplitudeOptions {
    with_search => search: val RingSearchOptions,
    with_amplitude => amplitude: opt usize,
    with_phase => phase: opt usize,
    with_lower_factor => lower_factor: val f64,
    with_upper_factor => upper_factor: val f64,
    with_maximum_samples => maximum_samples: val usize,
});

impl RingAmplitudeOptions {
    /// The index of the constraint that fixes the amplitude.
    fn amplitude_of(&self, constraints: &PathConstraints) -> Result<usize, SaddleError> {
        let refuse = |what: &str| Err(SaddleError::Invalid(what.into()));
        let count = constraints.target().len();
        let amplitude = self.amplitude.unwrap_or(count - 1);
        if amplitude >= count
            || self
                .phase
                .is_some_and(|phase| phase >= count || phase == amplitude)
        {
            return refuse("the amplitude and the phase are two of the constraints");
        }
        if constraints.target()[amplitude] <= 0.0 {
            return refuse("the target of an amplitude is positive");
        }
        let ordered = self.lower_factor > 0.0
            && self.upper_factor > self.lower_factor
            && self.upper_factor.is_finite();
        if !ordered || self.maximum_samples < 2 {
            return refuse("a search in the amplitude needs two positive amplitudes in order");
        }
        Ok(amplitude)
    }
}

/// The stationary path on one plane of constant amplitude.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingAmplitudeSample {
    /// Target of the constraint.
    pub amplitude: f64,
    /// Component of the action gradient along the normal of the plane, per
    /// unit of the time of a node and of the amplitude. It is negative where
    /// the action falls with the amplitude.
    pub force_ratio: f64,
    /// Largest norm of a node's action gradient per unit of its time, without
    /// the force of the phase if that may stay.
    pub residual: f64,
    pub search: RingSearch,
}

/// The planes that were searched and the reason there are no more.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RingAmplitudeSearch {
    /// In the order of the searches; there is at least one.
    pub samples: Vec<RingAmplitudeSample>,
    /// Index of the sample with the smallest residual.
    pub selected: usize,
    pub status: PathSearchStatus,
}

impl RingAmplitudeSearch {
    /// Whether the selected path is stationary within the force tolerance, and
    /// not only for its closeness to the path at rest.
    pub fn converged(&self) -> bool {
        self.status == PathSearchStatus::Converged
    }

    pub fn solution(&self) -> &RingState {
        &self.samples[self.selected].search.state
    }
}

/// Find the instanton that grows out of a saddle point.
///
/// `constraints` act on the stored nodes. One of them is the amplitude, with
/// a positive first guess as its target; the others keep their targets. Each
/// plane starts from the path of the last. `observe` sees every plane, for a
/// checkpoint or a log.
///
/// The search leaves a reference as [`optimize_ring`] does. It goes on from the
/// instanton without the plane of its amplitude, and the selected sample is
/// then the path on the ring without the reference. The rate takes the
/// [`RingSearch::ring`] of that sample.
///
/// All forces vanish with the amplitude. A path closer to the one at rest than
/// the first guess has to meet the force tolerance as if it had that distance.
pub fn optimize_ring_amplitude<S: PathSurface + ?Sized>(
    action: &RingAction,
    initial: &[Array1<f64>],
    constraints: &PathConstraints,
    surface: &S,
    options: &RingAmplitudeOptions,
    observe: impl FnMut(&RingAmplitudeSample),
) -> Result<RingAmplitudeSearch, SaddleError> {
    let amplitude = options.amplitude_of(constraints)?;
    let mut planes = Planes {
        action,
        surface,
        search: options
            .search
            .with_full_stationarity(false)
            .with_maximum_nodes(0),
        amplitude,
        guess: constraints.target()[amplitude],
        phase: options.phase.map(|phase| constraints.only(phase)),
        constraints: constraints.clone(),
        path: initial.to_vec(),
        samples: Vec::new(),
        observe,
    };
    let status = match planes.find(options) {
        Ok(status) | Err(End::Status(status)) => status,
        Err(End::Error(error)) => return Err(error),
    };
    let samples = &planes.samples;
    let selected = (0..samples.len())
        .min_by(|&i, &j| samples[i].residual.total_cmp(&samples[j].residual))
        .unwrap_or(0);
    if status == PathSearchStatus::Converged
        && options.search.maximum_nodes > 0
        && has_reference_to_leave(action)
    {
        planes.leave_reference(selected)?;
    }
    Ok(RingAmplitudeSearch {
        samples: planes.samples,
        selected,
        status,
    })
}

/// What ends a search in the amplitude before its planes are used up.
enum End {
    Status(PathSearchStatus),
    Error(SaddleError),
}

impl From<SaddleError> for End {
    fn from(error: SaddleError) -> Self {
        Self::Error(error)
    }
}

struct Planes<'a, S: ?Sized, F> {
    action: &'a RingAction,
    surface: &'a S,
    search: RingSearchOptions,
    /// Index of the constraint that moves.
    amplitude: usize,
    /// Its first target.
    guess: f64,
    phase: Option<PathConstraints>,
    constraints: PathConstraints,
    /// The path on the last plane.
    path: Vec<Array1<f64>>,
    samples: Vec<RingAmplitudeSample>,
    observe: F,
}

impl<S: PathSurface + ?Sized, F: FnMut(&RingAmplitudeSample)> Planes<'_, S, F> {
    fn sample(&self, amplitude: f64, search: RingSearch) -> RingAmplitudeSample {
        let (gradient, step) = (&search.state.evaluation.gradient, self.action.step());
        let force = self.constraints.components(gradient)[self.amplitude] / step;
        let residual = match &self.phase {
            Some(phase) => largest_norm(&phase.tangent(gradient)) / step,
            None => search.state.residuals.force,
        };
        RingAmplitudeSample {
            amplitude,
            force_ratio: force / amplitude,
            residual,
            search,
        }
    }

    /// Whether the path is stationary, and not only for its closeness to the
    /// one at rest.
    fn is_instanton(&self, sample: &RingAmplitudeSample) -> bool {
        let farther = (self.guess / sample.amplitude).max(1.0);
        sample.residual * farther <= self.search.force_tolerance
    }

    /// Go on from the instanton of the sample `selected` on the ring without
    /// the reference, where its amplitude is free.
    fn leave_reference(&mut self, selected: usize) -> Result<(), SaddleError> {
        let sample = &self.samples[selected];
        let mut search = sample.search.clone();
        let others = self.constraints.without(self.amplitude);
        // An orbit that is smaller than the first guess needs a smaller force.
        let smaller = (0.5 * sample.amplitude / self.guess).min(1.0);
        let options = self
            .search
            .with_force_tolerance(smaller * self.search.force_tolerance);
        search.leave_reference(&others, Vec::new(), self.surface, &options, |_| ())?;
        let amplitude = self.constraints.components(&search.state.path)[self.amplitude];
        let next = self.sample(amplitude, search);
        let left = next.search.ring != *self.action;
        if left && amplitude > 0.0 && self.is_instanton(&next) {
            (self.observe)(&next);
            self.samples[selected] = next;
        } else {
            self.samples[selected].search.state.counts = next.search.state.counts;
        }
        Ok(())
    }

    /// The force ratio on the plane of `amplitude`. The search ends where a
    /// path is stationary or cannot be found.
    fn force(&mut self, amplitude: f64) -> Result<Plane, End> {
        self.constraints.set_target(self.amplitude, amplitude);
        let search = optimize_ring(
            self.action,
            &self.path,
            Some(&self.constraints),
            self.surface,
            &self.search,
            |_| (),
        )?;
        self.path.clone_from(&search.state.path);
        let sample = self.sample(amplitude, search);
        (self.observe)(&sample);
        let status = sample.search.status.clone();
        let stationary = self.is_instanton(&sample);
        let plane = Plane {
            amplitude,
            force: sample.force_ratio,
        };
        self.samples.push(sample);
        if status != PathSearchStatus::Converged || stationary {
            return Err(End::Status(status));
        }
        Ok(plane)
    }

    fn find(&mut self, options: &RingAmplitudeOptions) -> Result<PathSearchStatus, End> {
        let first = self.force(self.guess * options.lower_factor)?;
        let (mut low, mut high) = if first.force < 0.0 {
            (first, self.force(self.guess * options.upper_factor)?)
        } else {
            (self.force(0.5 * first.amplitude)?, first)
        };
        while low.force > 0.0 || high.force < 0.0 {
            if self.samples.len() == options.maximum_samples {
                return Ok(PathSearchStatus::Unresolved(format!(
                    "no path between the amplitudes {:e} and {:e} is stationary",
                    low.amplitude, high.amplitude
                )));
            }
            if high.force < 0.0 {
                low = high;
                high = self.force(2.0 * high.amplitude)?;
            } else {
                high = low;
                low = self.force(0.5 * low.amplitude)?;
            }
        }
        let mut bracket = Bracket::new(low, high);
        while self.samples.len() < options.maximum_samples {
            let Some(amplitude) = bracket.between() else {
                return Ok(PathSearchStatus::Unresolved(
                    "the amplitude is known to the last bit and the force does not vanish".into(),
                ));
            };
            let plane = self.force(amplitude)?;
            bracket.narrow(plane);
        }
        Ok(PathSearchStatus::IterationLimit)
    }
}

/// An amplitude and its force ratio.
#[derive(Debug, Clone, Copy)]
struct Plane {
    amplitude: f64,
    force: f64,
}

/// Two planes whose forces drive a path to an amplitude between them.
struct Bracket {
    ends: [Plane; 2],
    weights: [f64; 2],
    /// The end that was replaced last.
    last: Option<usize>,
}

impl Bracket {
    fn new(low: Plane, high: Plane) -> Self {
        Self {
            ends: [low, high],
            weights: [1.0; 2],
            last: None,
        }
    }

    /// The zero of the line through the weighted forces over the squares of
    /// the amplitudes, or a middle of the bracket where roundoff takes that to
    /// an end. None when no number is left between the ends.
    fn between(&self) -> Option<f64> {
        let [low, high] = self.ends.map(|end| end.amplitude);
        let (x0, x1) = (low * low, high * high);
        let f0 = self.weights[0] * self.ends[0].force;
        let f1 = self.weights[1] * self.ends[1].force;
        [
            ((x0 * f1 - x1 * f0) / (f1 - f0)).sqrt(),
            x0.midpoint(x1).sqrt(),
            low.midpoint(high),
        ]
        .into_iter()
        .find(|a| *a > low && *a < high)
    }

    fn narrow(&mut self, plane: Plane) {
        let end = usize::from(plane.force >= 0.0);
        let kept = 1 - end;
        self.weights[kept] = if self.last == Some(end) {
            0.5 * self.weights[kept]
        } else {
            1.0
        };
        self.weights[end] = 1.0;
        self.ends[end] = plane;
        self.last = Some(end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointSurface;
    use crate::harmonic_reference::ReferenceDiscretization;
    use crate::ring::RingClosure;
    use ndarray::{Array2, ArrayView1, ArrayView2, Axis, array};
    use rgmin::root::bisect;
    use std::f64::consts::PI;

    /// `-q^2 / 2 + q^4 / 4` across the barrier and a mode of curvature 4. The
    /// steps know only the curvature of the saddle point.
    struct Barrier;

    impl PointSurface for Barrier {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y) = (q[0], q[1]);
            Ok((
                x * x * (0.25 * x * x - 0.5) + 2.0 * y * y,
                array![x * x * x - x, 4.0 * y],
            ))
        }
    }

    impl PathSurface for Barrier {
        fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(vec![Array2::from_diag(&array![-1.0, 4.0]); q.nrows()])
        }
    }

    /// The amplitude of the orbit `a sn(w t)` with the period `4 K(k) / w`,
    /// where `w^2 = 1 - a^2 / 2` and `k^2 = a^2 / 2 w^2`. The elliptic integral
    /// is `pi / 2` over the mean of 1 and `sqrt(1 - k^2)`.
    fn exact_amplitude(period: f64) -> f64 {
        let excess = |a: f64| {
            let square = 1.0 - 0.5 * a * a;
            let (mut x, mut y) = (1.0_f64, ((1.0 - a * a) / square).sqrt());
            for _ in 0..8 {
                (x, y) = (0.5 * (x + y), (x * y).sqrt());
            }
            Ok::<_, ()>(2.0 * PI / (x * square.sqrt()) - period)
        };
        bisect(excess, 1e-6, 0.999).unwrap()
    }

    fn ring(period: f64, nodes: usize, closure: RingClosure) -> RingAction {
        let free = Array2::zeros((2, 2));
        let kind = ReferenceDiscretization::default();
        RingAction::new(free.view(), kind, period, nodes, closure).unwrap()
    }

    /// The path `(amplitude cos t, 0.1 amplitude)` on a ring of `nodes`, with
    /// the normals of its phase and its amplitude in that order.
    fn swing(nodes: usize, amplitude: f64, phase: f64) -> (Vec<Array1<f64>>, PathConstraints) {
        let angle = |j: usize| 2.0 * PI * j as f64 / nodes as f64 - phase;
        let size = (0.5 * nodes as f64).sqrt();
        let normals = Array2::from_shape_fn((2 * nodes, 2), |(i, k)| match (i % 2, k) {
            (0, 0) => angle(i / 2).sin() / size,
            (0, _) => angle(i / 2).cos() / size,
            _ => 0.0,
        });
        let start = (0..nodes)
            .map(|j| array![amplitude * angle(j).cos(), 0.1 * amplitude])
            .collect();
        let target = array![0.0, amplitude * size];
        (start, PathConstraints::new(normals, target).unwrap())
    }

    /// The same for half of a ring, which needs no phase.
    fn half_swing(nodes: usize, amplitude: f64) -> (Vec<Array1<f64>>, PathConstraints) {
        let cosine = |j: usize| (PI * (j as f64 + 0.5) / nodes as f64).cos();
        let size = (0.5 * nodes as f64).sqrt();
        let normal: Array1<f64> = (0..2 * nodes)
            .map(|i| {
                if i % 2 == 0 {
                    cosine(i / 2) / size
                } else {
                    0.0
                }
            })
            .collect();
        let start = (0..nodes)
            .map(|j| array![amplitude * cosine(j), 0.1 * amplitude])
            .collect();
        let planes = PathConstraints::new(normal.insert_axis(Axis(1)), array![amplitude * size]);
        (start, planes.unwrap())
    }

    fn tight() -> RingAmplitudeOptions {
        let search = RingSearchOptions::default().with_force_tolerance(1e-11);
        RingAmplitudeOptions::default().with_search(search)
    }

    fn find(
        action: &RingAction,
        (start, planes): (Vec<Array1<f64>>, PathConstraints),
        options: &RingAmplitudeOptions,
    ) -> RingAmplitudeSearch {
        optimize_ring_amplitude(action, &start, &planes, &Barrier, options, |_| ()).unwrap()
    }

    /// The time step adds `x = w^4 h^2 / 12 (1 - w^2)` of itself to the negative
    /// curvature `w^2 - 1` of the softest motion, `w = 2 pi / T`. A small
    /// amplitude `a` follows the square root of the curvature, so its error is
    /// `x / 2` of it, to within `a^2` of that error. The rest of the error is
    /// smaller by the order of `x`, from the square root, and of `h^2`, from the
    /// next term of the difference quotient.
    #[test]
    fn a_small_orbit_has_the_turning_points_of_the_exact_motion() {
        for period in [6.5, 7.5] {
            let exact = exact_amplitude(period);
            let error = |nodes: usize| {
                let action = ring(period, nodes, RingClosure::Periodic);
                let found = find(&action, swing(nodes, 0.1, 0.0), &tight());
                assert!(found.converged(), "{:?}", found.status);
                let state = found.solution();
                assert!(state.residuals.force <= 1e-11);
                assert!(found.samples.len() <= 7, "{} planes", found.samples.len());
                assert!(state.path.iter().all(|q| q[1].abs() < 1e-11));
                state.path[0][0] - exact
            };
            let (coarse, fine) = (error(64), error(128));
            let frequency = 2.0 * PI / period;
            let square = (period / 64.0).powi(2);
            let shift = frequency.powi(4) * square / (12.0 * (1.0 - frequency.powi(2)));
            let ratio = fine / exact / (0.5 * 0.25 * shift);
            assert!((ratio - 1.0).abs() < exact * exact, "{ratio}");
            let order = coarse / fine;
            assert!((order - 4.0).abs() < shift + square, "{order}");
        }
    }

    #[test]
    fn planes_reach_the_orbit_that_a_plain_search_misses() {
        let action = ring(6.4, 40, RingClosure::Reflected);
        let (start, planes) = half_swing(40, 0.05);
        let options = tight();
        let plain = optimize_ring(&action, &start, None, &Barrier, &options.search, |_| ());
        let plain = plain.unwrap();
        assert!(plain.converged());
        assert!(plain.state.path.iter().all(|q| q[0].abs() < 1e-8));
        let found = find(&action, (start, planes), &options);
        assert!(found.converged(), "{:?}", found.status);
        let top = found.solution().path[0][0];
        assert!((top / exact_amplitude(6.4) - 1.0).abs() < 0.02, "{top}");
        // No plane holds it.
        let path = &found.solution().path;
        let free = optimize_ring(&action, path, None, &Barrier, &options.search, |_| ());
        let free = free.unwrap();
        assert!(free.converged());
        assert_eq!(free.state.counts.steps, 0);
    }

    /// [`Barrier`] with its own curvature.
    struct Exact;

    impl PointSurface for Exact {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Barrier.eval(q)
        }
    }

    impl PathSurface for Exact {
        fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            let hessian = |x: &f64| Array2::from_diag(&array![3.0 * x * x - 1.0, 4.0]);
            Ok(q.column(0).iter().map(hessian).collect())
        }
    }

    #[test]
    fn a_small_orbit_is_that_of_the_ring_without_the_reference() {
        let bent = array![[2.0, 0.0], [0.0, 4.0]];
        let kind = ReferenceDiscretization::default();
        for closure in [RingClosure::Reflected, RingClosure::Periodic] {
            let free = ring(6.6, 40, closure.clone());
            let action = RingAction::new(bent.view(), kind, 6.6, 40, closure.clone()).unwrap();
            let whole = closure == RingClosure::Periodic;
            let search = |action: &RingAction, nodes: usize, guess: f64, tolerance: f64| {
                let (start, planes) = match whole {
                    true => swing(40, guess, 0.0),
                    false => half_swing(40, guess),
                };
                let mut options = tight().with_phase(whole.then_some(0));
                options.search.force_tolerance = tolerance;
                options.search.maximum_nodes = nodes;
                let mut seen = Vec::new();
                let watch = |sample: &RingAmplitudeSample| seen.push(sample.amplitude);
                let found =
                    optimize_ring_amplitude(action, &start, &planes, &Exact, &options, watch);
                let found = found.unwrap();
                assert!(found.converged(), "{:?}", found.status);
                (
                    found.samples[found.selected].clone(),
                    found.samples.len(),
                    seen,
                )
            };
            let run = |action: &RingAction, nodes: usize| {
                search(action, nodes, 0.3, tight().search.force_tolerance)
            };
            let (exact, planes, seen) = run(&free, 1024);
            assert_eq!(seen.len(), planes);
            let (kept, before, _) = run(&action, 0);
            assert_eq!(kept.search.ring, action);
            let (left, after, seen) = run(&action, 1024);
            assert_eq!((&left.search.ring, after), (&free, before));
            assert_eq!(seen.len(), before + 1);
            assert_eq!(seen.last(), Some(&left.amplitude));
            assert!((left.amplitude / exact.amplitude - 1.0).abs() < 1e-8);
            assert!((kept.amplitude / exact.amplitude - 1.0).abs() > 1e-4);
            assert!(left.search.state.counts.steps > kept.search.state.counts.steps);
            // From a guess above the orbit.
            let (left, ..) = search(&action, 1024, 8.0, 1e-3);
            assert_eq!(left.search.ring, free);
            assert!((left.amplitude / exact.amplitude - 1.0).abs() < 1e-3);
        }
    }

    /// With four links the cube of the softest motion has no part outside of
    /// its phase and its amplitude. On a normal `n` the action is then exactly
    /// `h (c a^2 / 2 + a^4 sum n^4 / 4)`, with `c = 2 / h^2 - 1`.
    #[test]
    fn a_held_phase_leaves_the_amplitude_of_the_quartic_action() {
        let period = 6.6;
        let action = ring(period, 4, RingClosure::Periodic);
        let solve = |phase: f64, held: Option<usize>| {
            find(&action, swing(4, 0.1, phase), &tight().with_phase(held))
        };
        let found = solve(0.19, Some(0));
        assert!(found.converged(), "{:?}", found.status);
        let (_, planes) = swing(4, 0.1, 0.19);
        let quartic: f64 = planes.normals().column(1).iter().map(|n| n.powi(4)).sum();
        let step = period / 4.0;
        let curvature = 2.0 / (step * step) - 1.0;
        let amplitude = (-curvature / quartic).sqrt();
        // A force of `f` along the amplitude moves it by `f / -2 c`.
        let sample = &found.samples[found.selected];
        assert!((sample.amplitude / amplitude - 1.0).abs() < 1e-10);
        let state = found.solution();
        let action_value = -step * curvature * curvature / (4.0 * quartic);
        assert!((state.evaluation.action / action_value - 1.0).abs() < 1e-13);
        // The phase is held with the slope of the action over the phases.
        assert!(sample.residual <= 1e-11 && state.residuals.force > 1e-3);
        let turned = |phase| solve(phase, Some(0)).solution().evaluation.action;
        let slope = (turned(0.19 + 1e-4) - turned(0.19 - 1e-4)) / 2e-4;
        let held = planes.components(&state.evaluation.gradient)[0];
        assert!((slope - amplitude * held).abs() < 1e-7 * slope.abs());
        // Without the right to hold it, there is no orbit of this phase.
        assert!(!solve(0.19, None).converged());
    }

    #[test]
    fn a_search_in_the_amplitude_says_why_it_ended() {
        let action = ring(7.0, 16, RingClosure::Reflected);
        let mut seen = Vec::new();
        let (start, planes) = half_swing(16, 0.2);
        let two = tight().with_maximum_samples(2);
        let short = optimize_ring_amplitude(&action, &start, &planes, &Barrier, &two, |sample| {
            seen.push(sample.amplitude)
        })
        .unwrap();
        assert_eq!(short.status, PathSearchStatus::IterationLimit);
        assert_eq!(seen, [1.0, 4.0].map(|f| f * planes.target()[0]));
        let forces: Vec<_> = short.samples.iter().map(|s| s.force_ratio).collect();
        assert!(forces[0] < 0.0 && forces[1] > 0.0, "{forces:?}");
        assert!(short.samples.iter().all(|s| s.search.converged()));
        // Above the crossover temperature every amplitude is driven back.
        let hot = ring(6.0, 16, RingClosure::Reflected);
        let loose = tight().search.with_force_tolerance(1e-3);
        for options in [tight(), tight().with_search(loose)] {
            let driven = find(&hot, half_swing(16, 0.2), &options);
            assert!(matches!(driven.status, PathSearchStatus::Unresolved(_)));
            assert_eq!(driven.samples.len(), 12);
            assert!(driven.samples.iter().all(|s| s.force_ratio > 0.0));
        }
        // The first amplitude is far too large or far too small. The orbit has
        // the amplitude 0.5, six factors of two above the second.
        for start in [0.9, 0.002] {
            let patient = tight().with_maximum_samples(16);
            let far = find(&action, half_swing(16, start), &patient);
            assert!(far.converged(), "{start}: {:?}", far.status);
        }
        // A search on a plane that fails ends all.
        let none = tight().search.with_maximum_iterations(0);
        let failed = find(&action, half_swing(16, 0.2), &tight().with_search(none));
        assert_eq!(failed.status, PathSearchStatus::IterationLimit);
        assert_eq!(failed.samples.len(), 1);
        assert!(!failed.samples[0].search.converged());
    }

    #[test]
    fn a_bracket_closes_on_a_force_that_bends() {
        // A line through both ends would keep the upper one for ever.
        let force = |a: f64| Plane {
            amplitude: a,
            force: (a * a).powi(9) - 1e-3,
        };
        let root = 1e-3_f64.powf(1.0 / 18.0);
        let mut bracket = Bracket::new(force(0.1), force(1.0));
        let mut planes = 0;
        while bracket.ends[1].amplitude - bracket.ends[0].amplitude > 1e-12 {
            let a = bracket.between().unwrap();
            let next = force(a);
            if next.force == 0.0 {
                bracket.ends = [next; 2];
                break;
            }
            bracket.narrow(next);
            planes += 1;
            assert!(planes < 40);
        }
        assert!((bracket.ends[0].amplitude - root).abs() < 1e-12);
        let end = force(1.0);
        assert!(Bracket::new(end, end).between().is_none());
    }

    #[test]
    fn unusable_searches_in_the_amplitude_are_refused() {
        let action = ring(7.0, 4, RingClosure::Periodic);
        let (start, planes) = swing(4, 0.1, 0.0);
        let run = |planes: &PathConstraints, options: RingAmplitudeOptions| {
            optimize_ring_amplitude(&action, &start, planes, &Barrier, &options, |_| ())
        };
        for options in [
            tight().with_amplitude(2),
            tight().with_phase(1),
            tight().with_phase(2),
            // The target of the phase is zero.
            tight().with_amplitude(0),
            tight().with_lower_factor(0.0),
            tight().with_lower_factor(5.0),
            tight().with_upper_factor(f64::INFINITY),
            tight().with_upper_factor(f64::NAN),
            tight().with_maximum_samples(1),
            tight().with_search(tight().search.with_force_tolerance(0.0)),
        ] {
            assert!(run(&planes, options).is_err(), "{options:?}");
        }
        let (_, longer) = swing(5, 0.1, 0.0);
        assert!(run(&longer, tight()).is_err());
    }
}
