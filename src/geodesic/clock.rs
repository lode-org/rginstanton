//! Imaginary time along a geodesic on the measured surface.
//!
//! A motion of energy `E` along a path takes `ds / sqrt(2 (V - E))`. The
//! integrals here take `V` from the surface: from the nodes of the geodesic,
//! and from points between them until the time no longer changes. A smooth
//! curve runs through the nodes, and between two samples the energy is the cubic
//! with their values and slopes.
//!
//! Both ends of the motion lie on `V = E`. Near a turning point of finite slope
//! the integral is taken over the momentum, where it is regular. Near a
//! minimum the energy falls by a factor for each unit of time and soon lies far
//! below the last sample. There the path is the harmonic curve that leaves the
//! minimum, and the energy is that of the curvature times `1 + r`. The
//! correction `r` vanishes at the minimum and is a cubic in the distance from it
//! between two samples. The far end of a symmetric double well is such a minimum too.

use ndarray::{Array1, Array2, ArrayView2};
use rgmin::root::{RootError, brent};
use rgsaddle::solve_dense;
use rgsafemath_core::{
    exp_certified, expm1_certified, ln_certified, ln1p_certified, log_add_exp_certified,
};

use super::evaluate::mesh_frame;
use super::numeric::{dot, norm};
use super::period::ThermalJacobiPeriod;
use crate::error::SaddleError;
use crate::gaussian_segment::NormalModes;
use crate::goswami::gauss_legendre_nodes_weights;
use crate::harmonic_reference::PotentialEvaluation;
use crate::harmonic_tail::{HarmonicTurningTail, log_sech};
use crate::path_search::{PathSurface, evaluate_points, hessians_at};

/// Largest change of the time of one piece when its sampling is doubled, as a
/// fraction of the period. The finer time is the one that is kept.
const TIME_TOLERANCE: f64 = 1e-5;
/// Doublings of the sampling of one piece.
const ROUNDS: usize = 9;
/// Points of the rule on a link, and on a unit of the angle in a tail.
const LINK_ORDER: usize = 16;
const TAIL_ORDER: usize = 8;
/// The angle below the cut after which a tail is that of its softest mode.
const TAIL_DEPTH: f64 = 40.0;

/// A Gauss rule on `[0, 1]`.
struct Rule {
    points: Vec<f64>,
    weights: Vec<f64>,
}

impl Rule {
    fn new(order: usize) -> Result<Self, SaddleError> {
        let (points, weights) = gauss_legendre_nodes_weights(order)?;
        Ok(Self {
            points: points.iter().map(|x| 0.5 * (1.0 + x)).collect(),
            weights: weights.iter().map(|w| 0.5 * w).collect(),
        })
    }

    fn pairs(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.points
            .iter()
            .copied()
            .zip(self.weights.iter().copied())
    }
}

/// Time and `integral of sqrt(2 (V - E)) ds` of a piece.
#[derive(Clone, Copy, Default)]
struct Span {
    time: f64,
    action: f64,
}

impl std::ops::AddAssign for Span {
    fn add_assign(&mut self, other: Self) {
        self.time += other.time;
        self.action += other.action;
    }
}

/// The curve from a minimum to a point beside it, on which the harmonic motion
/// of energy zero leaves the minimum.
struct Tail {
    center: Array1<f64>,
    /// Energy of the minimum above that of the reactant.
    floor: f64,
    modes: NormalModes,
    harmonic: HarmonicTurningTail,
    cut: Array1<f64>,
    amplitude: Vec<f64>,
    /// `ln |a|` of every amplitude `a`.
    log_amplitude: Vec<f64>,
    /// `ln |q|` at the cut.
    log_cut: f64,
    /// Where the surface was read, the cut first and the minimum last.
    knots: Vec<Knot>,
}

/// The harmonic motion that leaves the minimum, at one time.
///
/// The share of a mode is `(a exp(w tau))^2`, its part of the squared distance.
/// The largest share counts as one and its logarithm is kept apart, so that the
/// shares do not all vanish far down the tail.
struct Departure {
    /// `ln |a| + w tau` of the largest share.
    log: f64,
    /// Sums of `w^k` times the shares for `k` from 0 to 3.
    moments: [f64; 4],
}

impl Departure {
    /// `ln |q|` for order 0 and `ln |dq/dtau|` for order 1.
    fn log_norm(&self, order: usize) -> f64 {
        self.log + 0.5 * ln_certified(self.moments[2 * order])
    }

    /// Derivative of [`Self::log_norm`] with respect to the time.
    fn growth(&self, order: usize) -> f64 {
        self.moments[2 * order + 1] / self.moments[2 * order]
    }
}

/// The correction `r` at one distance from the minimum, as a fraction of that
/// of the cut.
#[derive(Clone, Copy)]
struct Knot {
    distance: f64,
    tau: f64,
    excess: f64,
    slope: f64,
    /// The correction between this knot and the next no longer changes.
    settled: bool,
}

/// The angle `theta` of `sqrt(2 (V - floor)) = sqrt(2 E) cosh(theta)` in
/// steps from the cut down to the turning point.
struct TailTable {
    /// Angle below the cut, time on the curve and time of the motion.
    rows: Vec<(f64, f64, f64)>,
    log_scale: f64,
    angle: f64,
    time: f64,
    action: f64,
    /// Time per angle below the last row.
    rate: f64,
}

impl Tail {
    /// The tail at `cut`, a point relative to the minimum at `center`.
    fn new(
        center: Array1<f64>,
        floor: f64,
        curvature: ArrayView2<'_, f64>,
        cut: Array1<f64>,
        value: &PotentialEvaluation,
    ) -> Result<Self, SaddleError> {
        let modes = NormalModes::new(curvature, "thermal well")?;
        let harmonic = HarmonicTurningTail::new(curvature)?;
        let amplitude = modes.vectors.t().dot(&cut).to_vec();
        let log_amplitude = amplitude.iter().map(|a| ln_certified(a.abs())).collect();
        let mut tail = Self {
            center,
            floor,
            modes,
            harmonic,
            cut,
            amplitude,
            log_amplitude,
            log_cut: 0.0,
            knots: Vec::new(),
        };
        tail.log_cut = tail.departure(0.0).log_norm(0);
        let knot = tail.knot(0.0, value)?;
        // The slope at the minimum is that of the parabola through both knots.
        let minimum = Knot {
            distance: 0.0,
            tau: f64::NEG_INFINITY,
            excess: 0.0,
            slope: 2.0 * knot.excess - knot.slope,
            settled: true,
        };
        tail.knots = vec![knot, minimum];
        Ok(tail)
    }

    /// The correction where the surface has `value`.
    fn knot(&self, tau: f64, value: &PotentialEvaluation) -> Result<Knot, SaddleError> {
        let velocity = self.velocity(tau);
        let quadratic = 0.5 * dot(velocity.view(), velocity.view());
        let energy = value.energy - self.floor;
        if !(quadratic > 0.0 && energy > 0.0) {
            return Err(SaddleError::Invalid(
                "The path leaves a minimum below its energy".into(),
            ));
        }
        let ratio = energy / quadratic;
        let at = self.departure(tau);
        let rate = dot(value.gradient.view(), velocity.view()) / energy - 2.0 * at.growth(1);
        let (distance, speed) = self.distance(&at);
        Ok(Knot {
            distance,
            tau,
            excess: ratio - 1.0,
            slope: ratio * rate / speed,
            settled: false,
        })
    }

    fn fastest(&self) -> f64 {
        self.modes.frequencies[self.modes.frequencies.len() - 1]
    }

    /// Velocity of the motion that leaves the minimum.
    fn velocity(&self, tau: f64) -> Array1<f64> {
        let modal: Array1<f64> = self
            .amplitude
            .iter()
            .zip(&self.modes.frequencies)
            .map(|(a, w)| a * w * exp_certified(w * tau))
            .collect();
        self.modes.vectors.dot(&modal)
    }

    /// The harmonic motion at `tau`.
    fn departure(&self, tau: f64) -> Departure {
        let modes = self.log_amplitude.iter().zip(&self.modes.frequencies);
        let logs = modes.map(|(log, w)| (log + w * tau, *w));
        let log = logs
            .clone()
            .fold(f64::NEG_INFINITY, |largest, (log, _)| largest.max(log));
        let mut moments = [0.0; 4];
        for (mode, w) in logs {
            let mut term = exp_certified(2.0 * (mode - log));
            for moment in &mut moments {
                *moment += term;
                term *= w;
            }
        }
        Departure { log, moments }
    }

    /// Distance from the minimum over that of the cut, and its derivative.
    fn distance(&self, at: &Departure) -> (f64, f64) {
        let ratio = exp_certified(at.log - self.log_cut) * at.moments[0].sqrt();
        (ratio, ratio * at.growth(0))
    }

    fn position(&self, tau: f64) -> Array1<f64> {
        let modal: Array1<f64> = self
            .amplitude
            .iter()
            .zip(&self.modes.frequencies)
            .map(|(a, w)| a * exp_certified(w * tau))
            .collect();
        &self.center + &self.modes.vectors.dot(&modal)
    }

    /// The point at `tau` and its energy.
    fn place(&self, tau: f64) -> (Array1<f64>, f64) {
        let kinetic = 0.5 * exp_certified(2.0 * self.log_momentum(tau, true).0);
        (self.position(tau), self.floor + kinetic)
    }

    /// `r` and its derivative with respect to the time on the curve.
    fn excess(&self, at: &Departure) -> (f64, f64) {
        let (distance, rate) = self.distance(at);
        let below = self
            .knots
            .iter()
            .position(|knot| knot.distance <= distance)
            .unwrap_or(1)
            .max(1);
        let (value, slope) = self.between(below, distance);
        (value, slope * rate)
    }

    /// The cubic from knot `below` to the one before it.
    fn between(&self, below: usize, distance: f64) -> (f64, f64) {
        let ends = [&self.knots[below], &self.knots[below - 1]];
        hermite(
            ends.map(|knot| Sample {
                x: knot.distance,
                energy: knot.excess,
                slope: knot.slope,
            }),
            distance,
        )
    }

    /// The times on the curve at which the surface is read next.
    fn proposals(&self) -> Result<Vec<f64>, SaddleError> {
        self.knots
            .windows(2)
            .filter(|pair| !pair[0].settled)
            .map(|pair| {
                let distance = 0.5 * (pair[0].distance + pair[1].distance);
                let target = self.log_cut + ln_certified(distance);
                self.solve(pair[0].tau, |tau| {
                    let at = self.departure(tau);
                    (at.log_norm(0) - target, at.growth(0))
                })
            })
            .collect()
    }

    /// Add the values at the proposed places. A piece is settled when its
    /// cubic missed the value by less than `tolerance` in time.
    fn add(
        &mut self,
        taus: &[f64],
        values: &[PotentialEvaluation],
        tolerance: f64,
    ) -> Result<(), SaddleError> {
        let mut knots = Vec::with_capacity(self.knots.len() + taus.len());
        let mut read = taus.iter().zip(values);
        for below in 1..=self.knots.len() {
            let mut upper = self.knots[below - 1];
            if upper.settled {
                knots.push(upper);
                continue;
            }
            let (&tau, value) = read
                .next()
                .ok_or_else(|| SaddleError::Solver("a piece of the clock has no value".into()))?;
            let mut knot = self.knot(tau, value)?;
            let miss = knot.excess - self.between(below, knot.distance).0;
            let settled = (0.5 * miss * (upper.tau - tau)).abs() <= tolerance;
            upper.settled = settled;
            knot.settled = settled;
            knots.push(upper);
            knots.push(knot);
        }
        let count = knots.len();
        let first = knots[count - 2];
        knots[count - 1].slope = 2.0 * first.excess / first.distance - first.slope;
        self.knots = knots;
        Ok(())
    }

    fn settled(&self) -> bool {
        self.knots.iter().all(|knot| knot.settled)
    }

    /// Newton iteration for an increasing function of the time on the curve
    /// that is close to a straight line.
    fn solve(&self, start: f64, function: impl Fn(f64) -> (f64, f64)) -> Result<f64, SaddleError> {
        let mut tau = start;
        for _ in 0..60 {
            let (value, slope) = function(tau);
            if !(slope > 0.0 && value.is_finite()) {
                break;
            }
            let step = value / slope;
            tau -= step;
            if step.abs() <= 1e-13 * (1.0 / self.modes.frequencies[0]).max(tau.abs()) {
                return Ok(tau);
            }
        }
        Err(SaddleError::Solver(
            "The energy does not fall towards the minimum".into(),
        ))
    }

    /// `ln sqrt(2 (V - floor))` and its derivative.
    fn log_momentum(&self, tau: f64, corrected: bool) -> (f64, f64) {
        let at = self.departure(tau);
        let (log, slope) = (at.log_norm(1), at.growth(1));
        if !corrected {
            return (log, slope);
        }
        let (excess, rate) = self.excess(&at);
        let ratio = 1.0 + excess;
        (log + 0.5 * ln_certified(ratio), slope + 0.5 * rate / ratio)
    }

    /// The motion whose energy above the minimum has the logarithm `log_energy`.
    fn table(
        &self,
        log_energy: f64,
        corrected: bool,
        rule: &Rule,
    ) -> Result<TailTable, SaddleError> {
        let log_scale = 0.5 * (std::f64::consts::LN_2 + log_energy);
        let top = self.log_momentum(0.0, corrected).0 - log_scale;
        if !(top > 0.0 && top.is_finite()) {
            return Err(SaddleError::Invalid(
                "The energy of the motion lies above the edge of a minimum".into(),
            ));
        }
        let angle = top + ln1p_certified((-expm1_certified(-2.0 * top)).sqrt());
        let depth = angle.min(TAIL_DEPTH);
        let panels = depth.ceil().max(1.0) as usize;
        let width = depth / panels as f64;
        let mut rows = vec![(0.0, 0.0, 0.0)];
        let (mut tau, mut time, mut action) = (0.0, 0.0, 0.0);
        for panel in 0..panels {
            for (x, weight) in rule.pairs() {
                let below = width * (panel as f64 + x);
                tau = self.descend(tau, log_scale, angle - below, corrected)?;
                let rate = self.time_per_angle(tau, corrected);
                time += width * weight * rate;
                action += width * weight * rate * squared_momentum(log_scale, angle - below);
            }
            let below = width * (panel + 1) as f64;
            tau = self.descend(tau, log_scale, angle - below, corrected)?;
            rows.push((below, tau, time));
        }
        let rate = self.time_per_angle(tau, corrected);
        time += rate * (angle - depth);
        Ok(TailTable {
            rows,
            log_scale,
            angle,
            time,
            action,
            rate,
        })
    }

    fn descend(
        &self,
        start: f64,
        log_scale: f64,
        theta: f64,
        corrected: bool,
    ) -> Result<f64, SaddleError> {
        let target = log_scale - log_sech(theta.max(0.0));
        self.solve(start, |tau| {
            let (value, slope) = self.log_momentum(tau, corrected);
            (value - target, slope)
        })
    }

    fn time_per_angle(&self, tau: f64, corrected: bool) -> f64 {
        let at = self.departure(tau);
        if !corrected {
            return 1.0 / at.growth(1);
        }
        let (excess, rate) = self.excess(&at);
        let ratio = 1.0 + excess;
        1.0 / ((at.growth(1) + 0.5 * rate / ratio) * ratio.sqrt())
    }

    /// Time from the turning point to the cut. The harmonic part is exact in
    /// every mode, and the surface adds the difference of two integrals on one
    /// curve.
    fn span(&self, log_energy: f64, rule: &Rule) -> Result<Span, SaddleError> {
        let half = self
            .harmonic
            .half_duration_for_log_energy(self.cut.view(), log_energy, 1.0)?;
        let exact = self.harmonic.evaluate(self.cut.view(), half, 1.0)?;
        let true_curve = self.table(log_energy, true, rule)?;
        let harmonic = self.table(log_energy, false, rule)?;
        Ok(Span {
            time: half + (true_curve.time - harmonic.time),
            action: 0.5 * exact.abbreviated_action + (true_curve.action - harmonic.action),
        })
    }

    /// The point at `time` after the turning point, of `total` up to the cut.
    fn at(
        &self,
        table: &TailTable,
        time: f64,
        total: f64,
        rule: &Rule,
    ) -> Result<(Array1<f64>, f64), SaddleError> {
        let left = table.time * (1.0 - (time / total).clamp(0.0, 1.0));
        let last = table.rows[table.rows.len() - 1];
        if left >= last.2 {
            let below = (last.0 + (left - last.2) / table.rate).min(table.angle);
            let tau = self.descend(last.1, table.log_scale, table.angle - below, true)?;
            return Ok(self.place(tau));
        }
        let row = table
            .rows
            .windows(2)
            .find(|pair| left < pair[1].2)
            .ok_or_else(|| SaddleError::Solver("the time lies past the clock table".into()))?;
        let (start, mut tau, reached) = row[0];
        let width = row[1].0 - start;
        let mut below = width * (left - reached) / (row[1].2 - reached);
        for _ in 0..8 {
            let mut sum = 0.0;
            for (x, weight) in rule.pairs() {
                let theta = table.angle - start - below * x;
                tau = self.descend(tau, table.log_scale, theta, true)?;
                sum += below * weight * self.time_per_angle(tau, true);
            }
            tau = self.descend(tau, table.log_scale, table.angle - start - below, true)?;
            let step = (left - reached - sum) / self.time_per_angle(tau, true);
            below = (below + step).clamp(0.0, width);
            if step.abs() <= 1e-12 {
                break;
            }
        }
        let theta = table.angle - start - below;
        Ok(self.place(self.descend(tau, table.log_scale, theta, true)?))
    }
}

/// `2 E sinh(theta)^2`, where the energy may have underflowed.
fn squared_momentum(log_scale: f64, theta: f64) -> f64 {
    let sinh = -expm1_certified(-2.0 * theta);
    exp_certified(2.0 * (log_scale + theta - std::f64::consts::LN_2)) * sinh * sinh
}

/// The cubic with given ends and derivatives on `[0, 1]`.
struct Curve {
    ends: [Array1<f64>; 2],
    slopes: [Array1<f64>; 2],
}

impl Curve {
    fn at(&self, x: f64) -> (Array1<f64>, Array1<f64>) {
        let y = 1.0 - x;
        let point = &self.ends[0] * (y * y * (1.0 + 2.0 * x))
            + &self.ends[1] * (x * x * (1.0 + 2.0 * y))
            + &self.slopes[0] * (x * y * y)
            - &self.slopes[1] * (x * x * y);
        let chord = &self.ends[1] - &self.ends[0];
        let slope = chord * (6.0 * x * y)
            + &self.slopes[0] * (y * (1.0 - 3.0 * x))
            + &self.slopes[1] * (x * (3.0 * x - 2.0));
        (point, slope)
    }
}

/// Energy and its derivative at one place of a curve.
#[derive(Clone, Copy)]
struct Sample {
    x: f64,
    energy: f64,
    slope: f64,
}

/// Value and derivative at `x` of the cubic through two samples.
fn hermite([left, right]: [Sample; 2], x: f64) -> (f64, f64) {
    let width = right.x - left.x;
    let t = (x - left.x) / width;
    let u = 1.0 - t;
    let rise = right.energy - left.energy;
    let value = left.energy
        + rise * (t * t * (3.0 - 2.0 * t))
        + width * (left.slope * t * u * u - right.slope * t * t * u);
    let slope = rise * (6.0 * t * u) / width
        + left.slope * (u * (1.0 - 3.0 * t))
        + right.slope * (t * (3.0 * t - 2.0));
    (value, slope)
}

/// The part of a curve between two samples.
#[derive(Clone, Copy)]
struct Link {
    curve: usize,
    ends: [Sample; 2],
    settled: bool,
}

impl Link {
    /// Energy and derivative of the cubic through both samples.
    fn energy(&self, x: f64) -> (f64, f64) {
        hermite(self.ends, x)
    }

    /// Where the falling energy is `level`, at or a little beyond this link.
    fn crossing(&self, level: f64) -> Option<f64> {
        let [left, right] = self.ends;
        let width = right.x - left.x;
        let (mut low, mut high) = (left.x, right.x + 0.5 * width);
        let mut x = if left.energy > right.energy {
            left.x + width * (left.energy - level) / (left.energy - right.energy)
        } else {
            right.x
        };
        for _ in 0..200 {
            x = if x > low && x < high {
                x
            } else {
                0.5 * (low + high)
            };
            let (value, slope) = self.energy(x);
            if value > level {
                low = x;
            } else {
                high = x;
            }
            let next = x - (value - level) / slope;
            if slope < 0.0 && (next - x).abs() <= 4.0 * f64::EPSILON * width {
                return Some(x);
            }
            if high - low <= f64::EPSILON * width {
                return (high < right.x + 0.5 * width).then_some(x);
            }
            x = next;
        }
        None
    }
}

enum Outer {
    /// The energy crosses zero with a slope.
    Slope,
    /// The path ends at a second minimum.
    Minimum(Box<Tail>),
}

/// The motion of a given period along a zero-energy geodesic.
pub(super) struct Clock {
    inner: Tail,
    curves: Vec<Curve>,
    links: Vec<Link>,
    outer: Outer,
    lowest: f64,
    link_rule: Rule,
    tail_rule: Rule,
    period: f64,
    motion: Motion,
}

#[derive(Default)]
struct Motion {
    log_energy: f64,
    energy: f64,
    inner: Span,
    links: Vec<Span>,
    outer: Span,
}

impl Motion {
    fn half(&self) -> f64 {
        self.inner.time + self.links.iter().map(|span| span.time).sum::<f64>() + self.outer.time
    }

    fn action(&self) -> f64 {
        self.inner.action
            + self.links.iter().map(|span| span.action).sum::<f64>()
            + self.outer.action
    }
}

impl Clock {
    /// `path` is a converged zero-energy geodesic in the chart with the
    /// reactant minimum at the origin, and `well` the curvature there.
    /// `rounding` is the error of an energy of the surface.
    pub(super) fn new<S: PathSurface + ?Sized>(
        surface: &S,
        well: ArrayView2<'_, f64>,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        period: f64,
        rounding: f64,
    ) -> Result<Self, SaddleError> {
        let origin = Array1::zeros(path[0].len());
        let inner = Tail::new(origin, 0.0, well, path[0].clone(), &native[0])?;
        let (outer, last) = outer_end(surface, path, native, rounding)?;
        let start = inner.velocity(0.0);
        let end = match &outer {
            Outer::Slope => -&native[last].gradient,
            Outer::Minimum(tail) => -tail.velocity(0.0),
        };
        let curves = curves(&path[..=last], &start, &end)?;
        let links = curves
            .iter()
            .enumerate()
            .map(|(j, curve)| Link {
                curve: j,
                ends: [
                    sample(curve, 0.0, &native[j]),
                    sample(curve, 1.0, &native[j + 1]),
                ],
                settled: false,
            })
            .collect();
        let above = match outer {
            Outer::Slope => last,
            Outer::Minimum(_) => last + 1,
        };
        let lowest = native[..above]
            .iter()
            .map(|value| value.energy)
            .fold(f64::INFINITY, f64::min);
        let mut clock = Self {
            inner,
            curves,
            links,
            outer,
            lowest,
            link_rule: Rule::new(LINK_ORDER)?,
            tail_rule: Rule::new(TAIL_ORDER)?,
            period,
            motion: Motion::default(),
        };
        clock.refine(surface)?;
        Ok(clock)
    }

    fn outer_floor(&self) -> f64 {
        match &self.outer {
            Outer::Slope => 0.0,
            Outer::Minimum(tail) => tail.floor,
        }
    }

    /// The energy on both sides for a logarithm above the higher minimum.
    fn log_energies(&self, log: f64) -> (f64, f64) {
        let floor = self.outer_floor();
        if floor > 0.0 {
            (log_add_exp_certified(log, ln_certified(floor)), log)
        } else if floor < 0.0 {
            (log, log_add_exp_certified(log, ln_certified(-floor)))
        } else {
            (log, log)
        }
    }

    fn motion(&self, log: f64) -> Result<Motion, SaddleError> {
        let (inner, outer) = self.log_energies(log);
        let energy = exp_certified(inner);
        Ok(Motion {
            log_energy: inner,
            energy,
            inner: self.inner.span(inner, &self.tail_rule)?,
            links: self.arc(&self.links, energy, true)?,
            outer: match &self.outer {
                Outer::Slope => Span::default(),
                Outer::Minimum(tail) => tail.span(outer, &self.tail_rule)?,
            },
        })
    }

    /// The links up to the turning point. `last` says that the path ends with
    /// these links.
    fn arc(&self, links: &[Link], energy: f64, last: bool) -> Result<Vec<Span>, SaddleError> {
        let below = SaddleError::Solver(
            "The geodesic leaves the forbidden region between its nodes".into(),
        );
        let turns = last && matches!(self.outer, Outer::Slope);
        let mut spans = Vec::with_capacity(links.len());
        for (j, link) in links.iter().enumerate() {
            if turns && (j + 1 == links.len() || link.ends[1].energy <= energy) {
                spans.push(self.turning_span(link, energy, 1.0).ok_or(below)?);
                break;
            }
            spans.push(
                self.link_span(link, energy, link.ends[1].x)
                    .ok_or(below.clone())?,
            );
        }
        Ok(spans)
    }

    /// The part of a link from its start to `end`.
    fn link_span(&self, link: &Link, energy: f64, end: f64) -> Option<Span> {
        let start = link.ends[0].x;
        let mut span = Span::default();
        for (t, weight) in self.link_rule.pairs() {
            let x = start + (end - start) * t;
            let above = 2.0 * (link.energy(x).0 - energy);
            if above.is_nan() || above <= 0.0 {
                return None;
            }
            let length = (end - start) * weight * norm(self.curves[link.curve].at(x).1.view());
            span += Span {
                time: length / above.sqrt(),
                action: length * above.sqrt(),
            };
        }
        Some(span)
    }

    /// The part of the last link from the turning point up to `fraction` of
    /// the momentum at its start.
    fn turning_span(&self, link: &Link, energy: f64, fraction: f64) -> Option<Span> {
        let top = fraction * (2.0 * (link.ends[0].energy - energy)).sqrt();
        if top.is_nan() || top < 0.0 {
            return None;
        }
        let mut span = Span::default();
        for (t, weight) in self.link_rule.pairs() {
            let momentum = top * t;
            let (x, slope) = self.turning_place(link, energy, momentum)?;
            let speed = norm(self.curves[link.curve].at(x).1.view());
            let time = top * weight * speed / -slope;
            span += Span {
                time,
                action: time * momentum * momentum,
            };
        }
        Some(span)
    }

    fn turning_place(&self, link: &Link, energy: f64, momentum: f64) -> Option<(f64, f64)> {
        let x = link.crossing(energy + 0.5 * momentum * momentum)?;
        let slope = link.energy(x).1;
        (slope < 0.0).then_some((x, slope))
    }

    /// The motion of the requested period on the present samples.
    fn matched(&self) -> Result<Motion, SaddleError> {
        let floor = self.outer_floor().max(0.0);
        let highest = 0.5 * self.lowest - floor;
        if highest.is_nan() || highest <= 0.0 {
            return Err(SaddleError::Invalid(
                "A positive harmonic matching energy is required".into(),
            ));
        }
        let half = 0.5 * self.period;
        let right = ln_certified(highest);
        let at_right = self.motion(right)?.half() - half;
        if at_right > 0.0 {
            return Err(SaddleError::Invalid(
                "Thermal period is too short for this harmonic-cut branch".into(),
            ));
        }
        // A factor e of the energy is worth `1 / (2 omega)` of the time beside a
        // minimum, and no mode is faster than the last.
        let fastest = match &self.outer {
            Outer::Slope => self.inner.fastest(),
            Outer::Minimum(tail) => self.inner.fastest().max(tail.fastest()),
        };
        let left = right - 2.0 * fastest * -at_right - 4.0;
        let unmatched = || SaddleError::Solver("Thermal period matching does not converge".into());
        let root = brent(
            |log| Ok(self.motion(log)?.half() - half),
            left,
            right,
            0.0,
            1e-14 * right.abs().max(left.abs()),
            200,
        )
        .map_err(|error| match error {
            RootError::Evaluator(error) => error,
            _ => unmatched(),
        })?;
        let motion = self.motion(root)?;
        if (motion.half() - half).abs() <= 1e-12 * self.period {
            Ok(motion)
        } else {
            Err(unmatched())
        }
    }

    /// Read the surface between the samples until no piece changes its time.
    fn refine<S: PathSurface + ?Sized>(&mut self, surface: &S) -> Result<(), SaddleError> {
        for _ in 0..ROUNDS {
            let motion = self.matched();
            // Without a motion the pieces are compared next to the highest energy.
            let log = match &motion {
                Ok(motion) if self.outer_floor() > 0.0 => {
                    ln_certified((motion.energy - self.outer_floor()).max(f64::MIN_POSITIVE))
                }
                Ok(motion) => motion.log_energy,
                Err(SaddleError::Solver(_)) => ln_certified(0.25 * self.lowest),
                Err(_) => return motion.map(|_| ()),
            };
            if self.settled() {
                self.motion = motion?;
                return Ok(());
            }
            self.sample_once(surface, log)?;
        }
        if self.settled() {
            self.motion = self.matched()?;
            return Ok(());
        }
        Err(SaddleError::Solver(
            "The time along the geodesic does not settle".into(),
        ))
    }

    fn settled(&self) -> bool {
        self.inner.settled()
            && match &self.outer {
                Outer::Slope => true,
                Outer::Minimum(tail) => tail.settled(),
            }
            && self.links.iter().all(|link| link.settled)
    }

    fn sample_once<S: PathSurface + ?Sized>(
        &mut self,
        surface: &S,
        log: f64,
    ) -> Result<(), SaddleError> {
        let energy = exp_certified(self.log_energies(log).0);
        let tolerance = TIME_TOLERANCE * self.period;
        let inner = self.inner.proposals()?;
        let outer = match &self.outer {
            Outer::Slope => Vec::new(),
            Outer::Minimum(tail) => tail.proposals()?,
        };
        let mut points: Vec<_> = inner.iter().map(|&tau| self.inner.position(tau)).collect();
        if let Outer::Minimum(tail) = &self.outer {
            points.extend(outer.iter().map(|&tau| tail.position(tau)));
        }
        for link in self.links.iter().filter(|link| !link.settled) {
            let middle = 0.5 * (link.ends[0].x + link.ends[1].x);
            points.push(self.curves[link.curve].at(middle).0);
        }
        let values = evaluate_points(surface, &points)?;
        let (inner_values, rest) = values.split_at(inner.len());
        let (outer_values, rest) = rest.split_at(outer.len());
        self.inner.add(&inner, inner_values, tolerance)?;
        if let Outer::Minimum(tail) = &mut self.outer {
            tail.add(&outer, outer_values, tolerance)?;
        }
        let mut values = rest.iter();
        let old = std::mem::take(&mut self.links);
        let count = old.len();
        let mut links = Vec::with_capacity(2 * count);
        for (j, link) in old.into_iter().enumerate() {
            if link.settled {
                links.push(link);
                continue;
            }
            let [left, right] = link.ends;
            let middle = sample(
                &self.curves[link.curve],
                0.5 * (left.x + right.x),
                values.next().ok_or_else(|| {
                    SaddleError::Solver("a link of the clock has no value".into())
                })?,
            );
            let last = j + 1 == count;
            let half = |ends| Link {
                curve: link.curve,
                ends,
                settled: false,
            };
            let mut halves = [half([left, middle]), half([middle, right])];
            let time = |links: &[Link]| {
                self.arc(links, energy, last)
                    .map(|spans| spans.iter().map(|span| span.time).sum::<f64>())
            };
            if let (Ok(coarse), Ok(fine)) = (time(&[link]), time(&halves))
                && (fine - coarse).abs() <= tolerance
            {
                halves[0].settled = true;
                halves[1].settled = true;
            }
            links.extend(halves);
        }
        self.links = links;
        Ok(())
    }

    /// Position at `time` after the outer turning point, up to half a period,
    /// and the energy of the surface there.
    pub(super) fn at(&self, time: f64) -> Result<(Array1<f64>, f64), SaddleError> {
        let motion = &self.motion;
        let mut left = time.max(0.0);
        if let Outer::Minimum(tail) = &self.outer {
            if left <= motion.outer.time {
                let log = self.outer_log_energy();
                let table = tail.table(log, true, &self.tail_rule)?;
                return tail.at(&table, left, motion.outer.time, &self.tail_rule);
            }
            left -= motion.outer.time;
        }
        for j in (0..motion.links.len()).rev() {
            let (link, span) = (&self.links[j], motion.links[j].time);
            if left <= span {
                let turns = matches!(self.outer, Outer::Slope) && j + 1 == motion.links.len();
                return self.inside(link, span, left, turns);
            }
            left -= span;
        }
        let table = self.inner.table(motion.log_energy, true, &self.tail_rule)?;
        let from_well = (motion.inner.time - left).max(0.0);
        self.inner
            .at(&table, from_well, motion.inner.time, &self.tail_rule)
    }

    fn outer_log_energy(&self) -> f64 {
        let floor = self.outer_floor();
        if floor == 0.0 {
            self.motion.log_energy
        } else {
            ln_certified(self.motion.energy - floor)
        }
    }

    /// The point of a link that is reached `left` after its outer end.
    fn inside(
        &self,
        link: &Link,
        span: f64,
        left: f64,
        turns: bool,
    ) -> Result<(Array1<f64>, f64), SaddleError> {
        let energy = self.motion.energy;
        let place = |fraction: f64| {
            if turns {
                self.turning_place(
                    link,
                    energy,
                    fraction * (2.0 * (link.ends[0].energy - energy)).sqrt(),
                )
                .map(|place| place.0)
            } else {
                Some(link.ends[0].x + fraction * (link.ends[1].x - link.ends[0].x))
            }
        };
        let elapsed = |fraction: f64| {
            if turns {
                Some(self.turning_span(link, energy, fraction)?.time - left)
            } else {
                let end = place(fraction)?;
                Some(self.link_span(link, energy, end)?.time - (span - left))
            }
        };
        let lost = || SaddleError::Solver("A time has no place on the geodesic".into());
        let (at_start, at_end) = (
            elapsed(0.0).ok_or_else(lost)?,
            elapsed(1.0).ok_or_else(lost)?,
        );
        let fraction = if at_start >= 0.0 {
            0.0
        } else if at_end <= 0.0 {
            1.0
        } else {
            brent(
                |fraction| elapsed(fraction).ok_or_else(lost),
                0.0,
                1.0,
                0.0,
                1e-13,
                100,
            )
            .map_err(|error| match error {
                RootError::Evaluator(error) => error,
                _ => lost(),
            })?
        };
        let x = place(fraction).ok_or_else(lost)?;
        Ok((self.curves[link.curve].at(x).0, link.energy(x).0))
    }

    /// The record of this motion. The surface is read at the outer turning
    /// point, which moves along the path until it is on the energy.
    pub(super) fn record<S: PathSurface + ?Sized>(
        &self,
        surface: &S,
        path: &[Array1<f64>],
        native: &[PotentialEvaluation],
        rounding: f64,
    ) -> Result<ThermalJacobiPeriod, SaddleError> {
        let motion = &self.motion;
        let energy = motion.energy;
        let mut turning = self.at(0.0)?.0;
        let mut error = f64::INFINITY;
        for _ in 0..6 {
            let value = evaluate_points(surface, std::slice::from_ref(&turning))?.remove(0);
            error = (value.energy - energy).abs();
            let slope = dot(value.gradient.view(), value.gradient.view());
            if error <= rounding || error <= 1e-10 * energy || slope <= 0.0 {
                break;
            }
            turning = turning - &value.gradient * ((value.energy - energy) / slope);
        }
        let half = self.inner.harmonic.half_duration_for_log_energy(
            path[0].view(),
            motion.log_energy,
            1.0,
        )?;
        let harmonic = self.inner.harmonic.evaluate(path[0].view(), half, 1.0)?;
        let first = &path[1] - &path[0];
        let speed = (2.0 * (native[0].energy - energy)).sqrt();
        let momentum_gap = &harmonic.momentum - &(&first * (speed / norm(first.view())));
        let period = 2.0 * motion.half();
        let abbreviated_action = 2.0 * motion.action();
        let velocity = self.inner.velocity(0.0);
        let cut_energy = 0.5 * dot(velocity.view(), velocity.view());
        Ok(ThermalJacobiPeriod {
            energy,
            log_energy: motion.log_energy,
            tail_half_duration: motion.inner.time,
            one_way_arc_time: motion.half() - motion.inner.time,
            abbreviated_action,
            canonical_action: abbreviated_action + self.period * energy,
            period,
            period_residual: period - self.period,
            outer_contour_energy_error: error,
            matching_energy_error: (native[0].energy - cut_energy).abs(),
            outer_turning_displacement: norm((&turning - &path[path.len() - 1]).view()),
            cut_momentum_residual: norm(momentum_gap.view()),
            tail_momentum: harmonic.momentum,
            inner_turning_point: self.at(0.5 * self.period)?.0,
            outer_turning_point: turning,
        })
    }
}

fn sample(curve: &Curve, x: f64, value: &PotentialEvaluation) -> Sample {
    Sample {
        x,
        energy: value.energy,
        slope: dot(value.gradient.view(), curve.at(x).1.view()),
    }
}

/// Smooth curves between neighbouring nodes, with the directions `start` and
/// `end` at the two ends.
fn curves(
    path: &[Array1<f64>],
    start: &Array1<f64>,
    end: &Array1<f64>,
) -> Result<Vec<Curve>, SaddleError> {
    let last = path.len() - 1;
    let lengths: Vec<f64> = path
        .windows(2)
        .map(|pair| norm((&pair[1] - &pair[0]).view()))
        .collect();
    let mut tangents = Vec::with_capacity(path.len());
    let unit = |vector: &Array1<f64>, chord: Array1<f64>| {
        let length = norm(vector.view());
        // A direction that does not follow the path is no direction of it.
        if dot(vector.view(), chord.view()) > 0.5 * length * norm(chord.view()) {
            vector / length
        } else {
            &chord / norm(chord.view())
        }
    };
    tangents.push(unit(start, &path[1] - &path[0]));
    for j in 1..last {
        let frame = mesh_frame(
            path[j - 1].view(),
            path[j].view(),
            path[j + 1].view(),
            lengths[j - 1],
            lengths[j],
        )?;
        tangents.push(frame.tangent);
    }
    tangents.push(unit(end, &path[last] - &path[last - 1]));
    Ok((0..last)
        .map(|j| Curve {
            ends: [path[j].clone(), path[j + 1].clone()],
            slopes: [&tangents[j] * lengths[j], &tangents[j + 1] * lengths[j]],
        })
        .collect())
}

/// What the path ends at, and the last node before the turning point or the
/// second minimum.
fn outer_end<S: PathSurface + ?Sized>(
    surface: &S,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    rounding: f64,
) -> Result<(Outer, usize), SaddleError> {
    let last = path.len() - 1;
    let link = norm((&path[last] - &path[last - 1]).view());
    let slope = norm(native[last].gradient.view());
    // A potential that turns with a slope falls by about the slope times the
    // link. One with a minimum there has none left.
    if slope * link > 0.5 * native[last - 1].energy {
        return Ok((Outer::Slope, last));
    }
    let Some((center, value, curvature)) = minimum_near(surface, &path[last], link)? else {
        return Ok((Outer::Slope, last));
    };
    let floor = if value.energy.abs() <= rounding {
        0.0
    } else {
        value.energy
    };
    let edge = 0.5 * native[0].energy;
    let cut = (1..last)
        .rev()
        .find(|&j| native[j].energy >= edge)
        .unwrap_or(last - 1);
    let tail = Tail::new(
        center.clone(),
        floor,
        curvature.view(),
        &path[cut] - &center,
        &native[cut],
    )?;
    Ok((Outer::Minimum(Box::new(tail)), cut))
}

type Minimum = (Array1<f64>, PotentialEvaluation, Array2<f64>);

/// The minimum of the surface within `reach` of `point`, if there is one.
fn minimum_near<S: PathSurface + ?Sized>(
    surface: &S,
    point: &Array1<f64>,
    reach: f64,
) -> Result<Option<Minimum>, SaddleError> {
    let mut center = point.clone();
    let mut previous = f64::INFINITY;
    for _ in 0..12 {
        let here = std::slice::from_ref(&center);
        let value = evaluate_points(surface, here)?.remove(0);
        let hessian = hessians_at(surface, here)?.remove(0);
        if NormalModes::new(hessian.view(), "outer minimum").is_err() {
            return Ok(None);
        }
        let Ok(step) = solve_dense(hessian.view(), value.gradient.view()) else {
            return Ok(None);
        };
        let length = norm(step.view());
        if length <= 1e-12 * reach || length >= previous {
            return Ok((length <= 1e-6 * reach).then_some((center, value, hessian)));
        }
        previous = length;
        center = center - step;
        if norm((&center - point).view()) > reach {
            return Ok(None);
        }
    }
    Ok(None)
}
