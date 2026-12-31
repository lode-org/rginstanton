//! Cubic path, the period `−dW/dE`, and half-period dynamics.
//!
//! Images are knots of a cubic spline in the chord-length parameter `λ`.
//! The one-way action along that spline is `W = ∫ √(2(V−E)) ds` and the
//! half period is `−∂W/∂E = ∫ ds / √(2(V−E))`. The same half period is
//! the travel time of a particle on the spline under the inverted
//! potential,
//!
//! `λ̈ = −(T · f + (T · ∂T/∂λ) λ̇²) / (T · T)`,
//!
//! with `T = ∂q/∂λ`. This is the constrained dynamics in appendix B of
//! Zhang, Nimmrich, Johnson, Schenter, Khalil, and Govind, J. Chem.
//! Theory Comput. 21, 7517 (2025), doi:10.1021/acs.jctc.5c00673,
//! "Accelerating Instanton Theory with the Line Integral Nudged Elastic
//! Band Method and Gaussian Process Regression", which Ásgeirsson,
//! Arnaldsson and Jónsson, J. Chem. Phys. 148, 102334 (2018), use to
//! read the temperature of an optimal tunneling path. The closed orbit
//! has period `τ = 2` half periods and temperature `ℏ / (k_B τ)`.

use std::collections::HashMap;
use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::action::l2;
#[path = "path_force_clock.rs"]
mod force_integrator;
pub(super) use force_integrator::{action_only, force_clock, force_scale_along};
#[path = "path_noisy_clock.rs"]
mod noisy_clock;
#[path = "path_shape.rs"]
mod shape;
use shape::Node;
pub(crate) use shape::Shape;

use super::mass::Masses;
use crate::checked;
use crate::error::SaddleError;
use crate::minmode::PointSurface;
use crate::spline::Spline;

#[derive(Clone, Debug)]
pub(crate) struct Curve {
    knots: Vec<f64>,
    coords: Vec<Spline>,
}

impl Curve {
    #[cfg(test)]
    pub(crate) fn new(weighted: ArrayView2<f64>) -> Result<Self, SaddleError> {
        Self::with_end_tangents(weighted, None)
    }

    /// The cubic through the images. With `tangents` the two ends leave
    /// along the given unit directions. A particle released at rest at a
    /// turning point moves along the gradient there, so the gradient
    /// direction is the tangent of the orbit at each turn. The not-a-knot
    /// end follows the images alone and can differ from it by several
    /// degrees once the band curves between its first two images.
    pub(crate) fn with_end_tangents(
        weighted: ArrayView2<f64>,
        tangents: Option<&(Vec<f64>, Vec<f64>)>,
    ) -> Result<Self, SaddleError> {
        let n = weighted.nrows();
        let dof = weighted.ncols();
        if n < 3 {
            return Err(SaddleError::Shape(
                "a cubic tunneling path needs at least three images".into(),
            ));
        }
        let mut knots = Vec::with_capacity(n);
        knots.push(0.0);
        for j in 1..n {
            let mut length_sq = 0.0;
            for k in 0..dof {
                let d = weighted[(j, k)] - weighted[(j - 1, k)];
                length_sq += d * d;
            }
            let length = length_sq.sqrt();
            if length <= 0.0 || length.is_nan() {
                return Err(SaddleError::Invalid(
                    "a cubic tunneling path needs a positive chord between images".into(),
                ));
            }
            knots.push(knots[j - 1] + length);
        }
        if let Some((start, end)) = tangents
            && (start.len() != dof || end.len() != dof)
        {
            return Err(SaddleError::Shape(
                "an end tangent needs one component per coordinate".into(),
            ));
        }
        let mut coords = Vec::with_capacity(dof);
        for k in 0..dof {
            let values: Vec<f64> = (0..n).map(|j| weighted[(j, k)]).collect();
            coords.push(match tangents {
                Some((start, end)) => Spline::clamped(&knots, &values, start[k], end[k]),
                None => Spline::new(&knots, &values),
            });
        }
        Ok(Self { knots, coords })
    }

    pub(crate) fn length(&self) -> f64 {
        self.knots[self.knots.len() - 1]
    }

    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    pub(crate) fn knots(&self) -> &[f64] {
        &self.knots
    }

    pub(crate) fn at(&self, lambda: f64) -> Array1<f64> {
        Array1::from_iter(self.coords.iter().map(|spline| spline.value(lambda)))
    }

    pub(crate) fn tangent(&self, lambda: f64) -> Array1<f64> {
        Array1::from_iter(self.coords.iter().map(|spline| spline.derivative(lambda)))
    }

    fn curvature(&self, lambda: f64) -> Array1<f64> {
        Array1::from_iter(
            self.coords
                .iter()
                .map(|spline| spline.second_derivative(lambda)),
        )
    }
}

/// Chord coordinate, cumulative imaginary time, and dλ/dt from the path momentum.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TimeKnot {
    lambda: f64,
    time: f64,
    velocity: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct TimeTable {
    knots: Vec<TimeKnot>,
    pub(crate) linear: bool,
    /// Unit tangents `∂q/∂λ` of the spline at its two turning points,
    /// along the surface gradient there. `None` leaves the not-a-knot ends.
    pub(crate) end_tangents: Option<(Vec<f64>, Vec<f64>)>,
}

#[derive(Clone, Copy)]
struct Sample {
    energy: f64,
    gap: f64,
    lambda: f64,
    sigma: f64,
    speed: f64,
    /// `∂V/∂λ = −f · T`. Positive when the path climbs into the barrier.
    slope: f64,
}

fn sample<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    lambda: f64,
) -> Result<Sample, SaddleError> {
    let q = curve.at(lambda);
    let tangent = curve.tangent(lambda);
    let speed = l2(tangent.view());
    if speed <= 0.0 || speed.is_nan() {
        return Err(SaddleError::Invalid(
            "the cubic path has a vanishing tangent".into(),
        ));
    }
    let x = masses.to_cartesian(q.view())?;
    let (potential, gradient) = checked::eval(surface, x.view())?;
    if !potential.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
        return Err(SaddleError::NonFinite("path sample"));
    }
    let force = masses.weighted_force(gradient.view())?;
    let gap = potential - energy;
    let sigma = if gap > 0.0 { (2.0 * gap).sqrt() } else { 0.0 };
    Ok(Sample {
        energy,
        gap,
        lambda,
        sigma,
        speed,
        slope: -force.dot(&tangent),
    })
}

/// Period integrand in the end-point coordinate `u`, where
/// `λ = λ_turn ± u²` so `dλ = 2 u du`. On the end chord at the start the
/// barrier lies toward larger `λ`; on the one at the end, toward smaller.
fn end_rate(sample: &Sample, u: f64, from_start: bool) -> Result<f64, SaddleError> {
    if u.is_nan() {
        return Err(SaddleError::NonFinite("period integrand"));
    }
    let rise = if from_start {
        sample.slope
    } else {
        -sample.slope
    };
    let rate = if u <= 0.0 {
        // When an unrefined endpoint sits strictly above `E` beyond roundoff,
        // `σ(λ_turn) > 0`, so the exact continuous limit of `2 u · speed / σ`
        // as `u -> 0+` is `0` rather than the `V = E` turning-point limit.
        if sample.gap > energy_roundoff(sample.energy) && sample.sigma > 0.0 {
            0.0
        } else {
            if rise <= 0.0 || rise.is_nan() {
                return Err(SaddleError::Invalid(
                    "the potential does not rise as the path enters the barrier".into(),
                ));
            }
            2.0 * sample.speed / (2.0 * rise).sqrt()
        }
    } else if sample.sigma > 0.0 {
        2.0 * u * sample.speed / sample.sigma
    } else {
        return Err(SaddleError::Invalid(format!(
            "the tunneling momentum vanishes before the end of the path at E={}, λ={}, V−E={}, u={}, inward slope={}",
            sample.energy, sample.lambda, sample.gap, u, rise
        )));
    };
    if !rate.is_finite() {
        return Err(SaddleError::NonFinite("period integrand"));
    }
    Ok(rate)
}

fn simpson_weight(i: usize, intervals: usize) -> f64 {
    if i == 0 || i == intervals {
        1.0
    } else if i % 2 == 1 {
        4.0
    } else {
        2.0
    }
}

/// Move each end image onto `V = E` along the local full surface
/// gradient when that end is already within the optimizer's
/// equipotential residual `κ |V − E| ≤ opt_tol`.
/// Ends farther from the turning surface are left alone so
/// [`crate::lineb::optimize::LinebSession::path`] keeps its previous
/// behavior on bands that are not near-turning. Both signs of `V − E`
/// are corrected by the same Newton / bracketed root.
pub(crate) fn refine_near_turning_endpoints<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    mut weighted: Array2<f64>,
    energy: f64,
    restraint: super::action::EndpointRestraint,
    opt_tol: f64,
) -> Result<Array2<f64>, SaddleError> {
    let last = weighted.nrows() - 1;
    for end in [0, last] {
        let refined = refine_endpoint_to_energy(
            surface,
            masses,
            weighted.row(end).to_owned(),
            energy,
            restraint,
            opt_tol,
        )?;
        weighted.row_mut(end).assign(&refined);
    }
    Ok(weighted)
}

fn refine_endpoint_to_energy<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    point: Array1<f64>,
    energy: f64,
    restraint: super::action::EndpointRestraint,
    opt_tol: f64,
) -> Result<Array1<f64>, SaddleError> {
    let (potential, gradient) = eval_endpoint(surface, masses, point.view())?;
    let gap0 = potential - energy;
    let force = masses.weighted_force(gradient.view())?;
    let norm = l2(force.view());
    if norm <= 0.0 || norm.is_nan() {
        return Ok(point);
    }
    // Far from a converged turning point: leave the image for measure.
    if restraint.coefficient(norm) * gap0.abs() > opt_tol {
        return Ok(point);
    }
    if gap0 == 0.0 {
        return Ok(point);
    }

    // Root of V(q₀ + s f̂) − E along the local force direction. At s = 0
    // the directional derivative is −|f|, so the Newton step is
    // s = (V − E) / |f| for either sign of the residual.
    let mut hat = force;
    hat /= norm;
    let mut s = gap0 / norm;
    let mut s_below: Option<(f64, f64)> = None;
    let mut s_above: Option<(f64, f64)> = None;
    note_bracket(&mut s_below, &mut s_above, 0.0, gap0);

    for _ in 0..64 {
        let mut trial = point.clone();
        trial.scaled_add(s, &hat);
        let (trial_v, trial_g) = eval_endpoint(surface, masses, trial.view())?;
        let trial_gap = trial_v - energy;
        if trial_gap == 0.0 {
            return Ok(trial);
        }
        note_bracket(&mut s_below, &mut s_above, s, trial_gap);
        if let (Some((lo, _)), Some((hi, _))) = (s_below, s_above) {
            return root_along_ray(surface, masses, &point, &hat, lo, hi, energy);
        }
        let trial_force = masses.weighted_force(trial_g.view())?;
        // g(s) = V − E, g' = ∇_q V · f̂ = −f · f̂.
        let deriv = -trial_force.dot(&hat);
        if deriv == 0.0 || deriv.is_nan() {
            break;
        }
        let next = s - trial_gap / deriv;
        if next == s || next.is_nan() {
            break;
        }
        s = next;
    }
    // A one-sided Newton sequence can stall short of E; the doubled
    // first step crosses when the directional derivative keeps its sign.
    if s_below.is_none() || s_above.is_none() {
        let probe = 2.0 * (gap0 / norm);
        if probe != 0.0 && !probe.is_nan() {
            let mut trial = point.clone();
            trial.scaled_add(probe, &hat);
            let (trial_v, _) = eval_endpoint(surface, masses, trial.view())?;
            let trial_gap = trial_v - energy;
            if trial_gap == 0.0 {
                return Ok(trial);
            }
            note_bracket(&mut s_below, &mut s_above, probe, trial_gap);
        }
    }
    if let (Some((lo, _)), Some((hi, _))) = (s_below, s_above) {
        return root_along_ray(surface, masses, &point, &hat, lo, hi, energy);
    }
    Ok(point)
}

fn note_bracket(below: &mut Option<(f64, f64)>, above: &mut Option<(f64, f64)>, s: f64, gap: f64) {
    if gap < 0.0 {
        *below = Some((s, gap));
    } else if gap > 0.0 {
        *above = Some((s, gap));
    }
}

fn root_along_ray<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    origin: &Array1<f64>,
    hat: &Array1<f64>,
    mut s_lo: f64,
    mut s_hi: f64,
    energy: f64,
) -> Result<Array1<f64>, SaddleError> {
    let at = |s: f64| -> Result<(Array1<f64>, f64), SaddleError> {
        let mut q = origin.clone();
        q.scaled_add(s, hat);
        let (v, _) = eval_endpoint(surface, masses, q.view())?;
        Ok((q, v - energy))
    };
    let (_, mut gap_lo) = at(s_lo)?;
    let (_, mut gap_hi) = at(s_hi)?;
    for _ in 0..64 {
        let mid = 0.5 * (s_lo + s_hi);
        if mid == s_lo || mid == s_hi || mid.is_nan() {
            if gap_lo == 0.0 {
                return Ok(at(s_lo)?.0);
            }
            if gap_hi == 0.0 {
                return Ok(at(s_hi)?.0);
            }
            return Ok(if gap_hi > 0.0 {
                at(s_hi)?.0
            } else {
                at(s_lo)?.0
            });
        }
        let (q, gap) = at(mid)?;
        if gap == 0.0 {
            return Ok(q);
        }
        if gap < 0.0 {
            s_lo = mid;
            gap_lo = gap;
        } else {
            s_hi = mid;
            gap_hi = gap;
        }
    }
    // The collapsed bracket is one float; prefer the evaluated side on
    // V = E, then the side above E so end-chord samples keep σ > 0.
    if gap_lo == 0.0 {
        Ok(at(s_lo)?.0)
    } else if gap_hi >= 0.0 {
        Ok(at(s_hi)?.0)
    } else {
        Ok(at(s_lo)?.0)
    }
}

fn eval_endpoint<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    weighted: ArrayView1<f64>,
) -> Result<(f64, Array1<f64>), SaddleError> {
    let x = masses.to_cartesian(weighted)?;
    let (potential, gradient) = checked::eval(surface, x.view())?;
    if !potential.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
        return Err(SaddleError::NonFinite("turning endpoint"));
    }
    Ok((potential, gradient))
}

/// What [`quadrature`] measures along a path.
pub(super) struct Quadrature {
    pub(super) action: f64,
    pub(super) half_period: f64,
    pub(super) time_table: TimeTable,
    pub(super) shape: Option<Shape>,
    pub(super) energy_noise: Option<f64>,
}

/// Spline action, quadrature half-period, the replica imaginary-time table and
/// the shape of the barrier. Forces that do not match the energies are an error.
pub(super) fn quadrature<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
) -> Result<Quadrature, SaddleError> {
    if pairs < 1 {
        return Err(SaddleError::Invalid(
            "the period quadrature needs at least one Simpson pair per chord".into(),
        ));
    }
    // The quadrature nodes depend on the curve alone, apart from the
    // refinement near each turn. A pass over a placeholder surface records
    // the geometries it requests. They are measured as one batch, so a
    // provider may evaluate them concurrently. The integration then reads
    // those measurements and evaluates any other geometry on the surface.
    let recorder = Recorder {
        points: Mutex::new(Vec::new()),
        energy,
    };
    let _ = force_integrator::action_nodes(&recorder, masses, curve, energy, pairs);
    let _ = integrate(
        &Level {
            surface: &recorder,
            masses,
            curve,
            energy,
        },
        pairs,
    );
    let measured = Measured::new(surface, recorder.points.into_inner().unwrap_or_default())?;
    let (action, shape) = action_only(&measured, masses, curve, energy, pairs)?;
    let (half_period, time_table, energy_noise) = integrate(
        &Level {
            surface: &measured,
            masses,
            curve,
            energy,
        },
        pairs,
    )?;
    Ok(Quadrature {
        action,
        half_period,
        time_table,
        shape,
        energy_noise,
    })
}

fn geometry_key(x: ArrayView1<f64>) -> Vec<u64> {
    x.iter().map(|value| value.to_bits()).collect()
}

/// Records each distinct requested geometry and answers with a constant
/// barrier above the tunneling energy.
struct Recorder {
    points: Mutex<Vec<Array1<f64>>>,
    energy: f64,
}

impl PointSurface for Recorder {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut points = self
            .points
            .lock()
            .map_err(|_| SaddleError::Invalid("quadrature recorder poisoned".into()))?;
        if !points.iter().any(|seen| seen.view() == x) {
            points.push(x.to_owned());
        }
        Ok((self.energy + 1.0, Array1::from_elem(x.len(), 1e-3)))
    }
}

/// Batch measurements at recorded geometries, with the surface behind them.
struct Measured<'a, S> {
    surface: &'a S,
    known: HashMap<Vec<u64>, (f64, Array1<f64>)>,
}

impl<'a, S: PointSurface> Measured<'a, S> {
    fn new(surface: &'a S, points: Vec<Array1<f64>>) -> Result<Self, SaddleError> {
        let mut known = HashMap::with_capacity(points.len());
        if let Some(first) = points.first() {
            let mut rows = Array2::zeros((points.len(), first.len()));
            for (mut row, point) in rows.rows_mut().into_iter().zip(&points) {
                row.assign(point);
            }
            let observations = checked::eval_batch(surface, rows.view())?;
            for (point, observation) in points.iter().zip(observations) {
                known.insert(geometry_key(point.view()), observation);
            }
        }
        Ok(Self { surface, known })
    }
}

impl<S: PointSurface> PointSurface for Measured<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        match self.known.get(&geometry_key(x)) {
            Some(observation) => Ok(observation.clone()),
            None => checked::eval(self.surface, x),
        }
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        points
            .rows()
            .into_iter()
            .map(|row| self.eval(row))
            .collect()
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        checked::hessian_vector(self.surface, x, v)
    }
}

/// Half period and the `(λ, t)` time table. Interior chords use Simpson's
/// duration and split it between adjacent samples in proportion to their
/// trapezoidal durations.
fn integrate<S: PointSurface>(
    level: &Level<'_, S>,
    pairs: usize,
) -> Result<(f64, TimeTable, Option<f64>), SaddleError> {
    let mut half = 0.0;
    let mut noise: Option<f64> = None;
    let mut table = vec![TimeKnot {
        lambda: 0.,
        time: 0.,
        velocity: 0.,
    }];
    let mut clock = 0.0;
    let knots = &level.curve.knots;
    let last = knots.len() - 1;
    for j in 0..last {
        let (left, right) = (knots[j], knots[j + 1]);
        if j == 0 || j + 1 == last {
            let chord = EndChord::new(left, right, j == 0)?;
            let (samples, found) = end_clock(level, chord, pairs)?;
            noise = match (noise, found) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let gained = samples.last().map(|knot| knot.time).ok_or_else(|| {
                SaddleError::Invalid("the end chord produced no period samples".into())
            })?;
            for mut knot in samples.into_iter().skip(1) {
                knot.time += clock;
                table.push(knot);
            }
            clock += gained;
            half += gained;
        } else {
            half += open_duration(level, left, right, pairs, &mut table, &mut clock)?;
        }
    }
    if !(half.is_finite() && half > 0.0) {
        return Err(SaddleError::NonFinite("tunneling period"));
    }
    // A Hermite interval is monotone when both endpoint slopes lie in
    // [0, 3 Δλ/Δt]. Limit each shared knot against both adjacent intervals
    // to retain a continuous velocity. The orbit stands still at each turn.
    for i in 0..table.len() - 1 {
        let dt = table[i + 1].time - table[i].time;
        let dl = table[i + 1].lambda - table[i].lambda;
        if dt > 0. && dl >= 0. {
            let bound = 3. * dl / dt;
            table[i].velocity = table[i].velocity.min(bound);
            table[i + 1].velocity = table[i + 1].velocity.min(bound);
        }
    }
    if let Some(last) = table.last_mut() {
        last.velocity = 0.;
    }
    Ok((
        half,
        TimeTable {
            knots: table,
            linear: false,
            end_tangents: None,
        },
        noise,
    ))
}

fn open_duration<S: PointSurface>(
    level: &Level<'_, S>,
    left: f64,
    right: f64,
    pairs: usize,
    table: &mut Vec<TimeKnot>,
    clock: &mut f64,
) -> Result<f64, SaddleError> {
    let intervals = 2 * pairs;
    let h = (right - left) / intervals as f64;
    let mut half = 0.0;
    let mut rates = [0.0; 3];
    for i in 0..=intervals {
        let weight = simpson_weight(i, intervals);
        let lambda = left + h * i as f64;
        let sample = level.sample(lambda)?;
        if sample.sigma <= 0.0 || sample.sigma.is_nan() {
            return Err(SaddleError::Invalid(
                "the tunneling momentum vanishes in the interior of the path".into(),
            ));
        }
        let rate = sample.speed / sample.sigma;
        half += weight * rate;
        if i == 0 {
            rates[0] = rate;
        } else if i % 2 == 1 {
            rates[1] = rate;
        } else {
            rates[2] = rate;
            let [a, b, c] = rates;
            let duration = (a + 4.0 * b + c) * h / 3.0;
            let midpoint = *clock + duration * (a + b) / (a + 2.0 * b + c);
            table.push(TimeKnot {
                lambda: lambda - h,
                time: midpoint,
                velocity: 1. / b,
            });
            *clock += duration;
            table.push(TimeKnot {
                lambda,
                time: *clock,
                velocity: 1. / c,
            });
            rates[0] = c;
        }
    }
    Ok(half * h / 3.0)
}

/// The fixed-energy problem on one spline.
pub(crate) struct Level<'a, S> {
    pub(crate) surface: &'a S,
    pub(crate) masses: &'a Masses,
    pub(crate) curve: &'a Curve,
    pub(crate) energy: f64,
}

impl<S: PointSurface> Level<'_, S> {
    fn sample(&self, lambda: f64) -> Result<Sample, SaddleError> {
        sample(self.surface, self.masses, self.curve, self.energy, lambda)
    }
}

/// A chord that ends at a turning knot, in the coordinate `u` with
/// `λ = λ_turn ± u²`.
#[derive(Clone, Copy)]
struct EndChord {
    left: f64,
    right: f64,
    from_start: bool,
    u_max: f64,
}

impl EndChord {
    fn new(left: f64, right: f64, from_start: bool) -> Result<Self, SaddleError> {
        let u_max = (right - left).sqrt();
        if u_max <= 0.0 || u_max.is_nan() {
            return Err(SaddleError::Invalid(
                "an end chord of the tunneling path has no length".into(),
            ));
        }
        Ok(Self {
            left,
            right,
            from_start,
            u_max,
        })
    }

    /// `λ` at the distance `s` from the chord's path-order start.
    fn lambda(&self, s: f64) -> f64 {
        if self.from_start {
            self.left + s * s
        } else {
            let u = self.u_max - s;
            self.right - u * u
        }
    }

    /// `λ` at the distance `u` from the turning knot.
    fn inward(&self, u: f64) -> f64 {
        if self.from_start {
            self.left + u * u
        } else {
            self.right - u * u
        }
    }

    /// The slope of the barrier away from the turning knot.
    fn rise(&self, sample: &Sample) -> f64 {
        if self.from_start {
            sample.slope
        } else {
            -sample.slope
        }
    }

    /// `u` at the distance `s` from the chord's path-order start.
    fn u(&self, s: f64) -> f64 {
        if self.from_start { s } else { self.u_max - s }
    }
}

/// `∫ σ ds` on an end chord, Simpson in `u`. The samples join `nodes`.
fn end_action<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    pairs: usize,
    nodes: &mut Vec<Node>,
) -> Result<f64, SaddleError> {
    let intervals = 2 * pairs;
    let h = chord.u_max / intervals as f64;
    let mut action = 0.0;
    for i in 0..=intervals {
        let weight = simpson_weight(i, intervals);
        let u = h * i as f64;
        let lambda = if chord.from_start {
            chord.left + u * u
        } else {
            chord.right - u * u
        };
        let sample = level.sample(lambda)?;
        action += weight * sample.sigma * sample.speed * 2.0 * u;
        nodes.push(Node::end(&sample, u, chord.from_start, weight * h / 3.0));
    }
    Ok(action * h / 3.0)
}

/// Period samples along an end chord, in path order, and the noise of the
/// energies where that decides how finely the chord can be measured. Energies
/// without noise never meet the clock that allows for it.
fn end_clock<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    pairs: usize,
) -> Result<(Vec<TimeKnot>, Option<f64>), SaddleError> {
    let refused = match exact_clock(level, chord, pairs)? {
        Ok(samples) => return Ok((samples, None)),
        Err(refused) => refused,
    };
    match noisy_clock::end_clock(level, chord, pairs, refused.energy_error)? {
        Some((samples, noise)) => Ok((samples, Some(noise))),
        None => Err(refused.reason),
    }
}

/// Why the clock of an end chord did not settle.
struct Refused {
    reason: SaddleError,
    /// Error in every energy that would explain it, or zero.
    energy_error: f64,
}

impl From<SaddleError> for Refused {
    fn from(reason: SaddleError) -> Self {
        Self {
            reason,
            energy_error: 0.0,
        }
    }
}

/// Pieces, taken or halved, times the first panels of a chord, after which the
/// clock asks whether noise is what keeps it halving.
const TRIALS_WITHOUT_DOUBT: usize = 8;

/// Width of a piece, in panels, below which a smooth energy has settled. The
/// knot itself, where `V` misses `E` by its rounding, needs 2⁻²³.
const SMOOTH_WIDTH: f64 = 1.0 / (1 << 30) as f64;

/// The trials, times the same number, after which the clock gives up.
const MOST_TRIALS: usize = 512;

/// Period samples along an end chord, in path order. `s` runs from the
/// interior of the chord toward the turning knot on the right end, and
/// from the turning knot inward on the left. A piece no wider than the
/// caller's panel is halved until Simpson and its two halves agree to
/// within the allowance plus the rounding of the integrand.
///
/// Next to the turning knot `V − E` is a difference of two nearly equal
/// energies. An error `δV` in `V` moves the integrand `1/σ` by
/// `δV/σ²` of itself, and once that exceeds the allowance, halving
/// cannot make the two estimates agree. `δV` is taken as
/// `ENERGY_ULPS · ε · |E|`. The inner error says why no clock came of it.
fn exact_clock<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    pairs: usize,
) -> Result<Result<Vec<TimeKnot>, Refused>, SaddleError> {
    let u_max = chord.u_max;
    let panels = (2 * pairs) as f64;
    let panel = u_max / panels;
    let tol = (chord.right - chord.left) / panels.powi(4);
    let mut s = 0.0;
    let mut period = 0.0;
    let mut out = vec![TimeKnot {
        lambda: chord.lambda(0.),
        time: 0.,
        velocity: 0.,
    }];
    let mut trials = 0;
    let mut noise = None;
    let stalled = |reason: &str| Ok(Err(SaddleError::Stalled(reason.into()).into()));
    while u_max > s {
        let mut du = panel.min(u_max - s);
        loop {
            if du <= 0.0 || du.is_nan() {
                return stalled("the end-chord period step underflowed");
            }
            trials += 1;
            if trials > MOST_TRIALS * 2 * pairs {
                return stalled(
                    "the energies near an end of the path are too rough for its half period",
                );
            }
            let mid = s + 0.5 * du;
            let coarse = simpson_s(level, chord, s, s + du)?;
            let left = simpson_s(level, chord, s, mid)?;
            let right = simpson_s(level, chord, mid, s + du)?;
            let (coarse, left, right) = match (coarse, left, right) {
                (Ok(coarse), Ok(left), Ok(right)) => (coarse, left, right),
                (Err(refused), _, _) | (_, Err(refused), _) | (_, _, Err(refused)) => {
                    return Ok(Err(refused.into()));
                }
            };
            let fine = left.duration + right.duration;
            let allowance = tol * du / u_max + coarse.rounding + left.rounding + right.rounding;
            let miss = (fine - coarse.duration).abs();
            if miss <= allowance {
                let next = s + du;
                if next <= s || next.is_nan() {
                    return stalled("the end-chord period step stopped advancing");
                }
                period += fine + (fine - coarse.duration) / 15.0;
                s = next;
                out.push(TimeKnot {
                    lambda: chord.lambda(s),
                    time: period,
                    velocity: right.velocity,
                });
                break;
            }
            let moved = coarse.per_energy + left.per_energy + right.per_energy;
            if trials > TRIALS_WITHOUT_DOUBT * 2 * pairs {
                let noise = match noise {
                    Some(noise) => noise,
                    None => {
                        let found = noisy_clock::measured_noise(level, chord, noisy_clock::CLOSE)?;
                        let rounding = energy_roundoff(level.energy);
                        *noise.insert(if found > rounding { found } else { 0.0 })
                    }
                };
                if miss <= allowance + noise * moved {
                    return stalled("the end-chord period step chases the noise of the energies");
                }
            }
            du *= 0.5;
            if du < SMOOTH_WIDTH * panel {
                return Ok(Err(Refused {
                    reason: SaddleError::Stalled(
                        "the energies near an end of the path jump".into(),
                    ),
                    energy_error: miss / moved,
                }));
            }
        }
    }
    Ok(Ok(out))
}

/// Rounding of the energy, in units of `ε |E|`, that the end-chord
/// clock allows for.
const ENERGY_ULPS: f64 = 64.0;

pub(super) fn energy_roundoff(energy: f64) -> f64 {
    ENERGY_ULPS * f64::EPSILON * energy.abs()
}

/// Simpson on a piece of an end chord.
struct Simpson {
    duration: f64,
    /// Bound on the change of `duration` for each unit of error in every
    /// sampled `V`.
    per_energy: f64,
    /// The same bound for an error of `ENERGY_ULPS · ε · |E|` in every
    /// sampled `V`.
    rounding: f64,
    /// `dλ/dt` at the end of the piece.
    velocity: f64,
}

/// Simpson on `[s0, s1]`. The inner error is an integrand without a value.
fn simpson_s<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    s0: f64,
    s1: f64,
) -> Result<Result<Simpson, SaddleError>, SaddleError> {
    let delta_v = energy_roundoff(level.energy);
    let mid = 0.5 * (s0 + s1);
    let mut acc = 0.0;
    let mut rounding = 0.0;
    let mut per_energy = 0.0;
    let mut velocity = 0.;
    for (s, weight) in [(s0, 1.0), (mid, 4.0), (s1, 1.0)] {
        let taken = level.sample(chord.lambda(s))?;
        // The spline coordinate can round to the turning knot even when
        // repeated panel additions leave a positive residual in u.
        let turn = if chord.from_start {
            chord.left
        } else {
            chord.right
        };
        let u = if taken.lambda == turn {
            0.0
        } else {
            chord.u(s)
        };
        velocity = taken.sigma / taken.speed;
        let rate = match end_rate(&taken, u, chord.from_start) {
            Ok(rate) => rate,
            Err(refused) => return Ok(Err(refused)),
        };
        acc += weight * rate;
        if taken.sigma > 0.0 {
            rounding += weight * rate * delta_v / (taken.sigma * taken.sigma);
            per_energy += weight * rate / (taken.sigma * taken.sigma);
        }
    }
    Ok(Ok(Simpson {
        duration: acc * (s1 - s0) / 6.0,
        per_energy: per_energy * (s1 - s0) / 6.0,
        rounding: rounding * (s1 - s0) / 6.0,
        velocity,
    }))
}

/// Standard deviation of the noise in the energies at an end of a band, in the
/// coordinate toward its neighbor, and the length of the force there.
pub(super) struct EndNoise {
    pub(super) energy: f64,
    pub(super) force: f64,
}

pub(super) fn end_noise<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    weighted: ArrayView2<f64>,
    energy: f64,
) -> Result<[EndNoise; 2], SaddleError> {
    let curve = Curve::with_end_tangents(weighted, None)?;
    let level = Level {
        surface,
        masses,
        curve: &curve,
        energy,
    };
    let knots = &curve.knots;
    let last = knots.len() - 1;
    let at = |left: usize, end: usize| {
        let chord = EndChord::new(knots[left], knots[left + 1], end == 0)?;
        let (_, gradient) = eval_endpoint(surface, masses, weighted.row(end))?;
        Ok(EndNoise {
            energy: noisy_clock::measured_noise(&level, chord, noisy_clock::WIDE)?,
            force: l2(masses.weighted_force(gradient.view())?.view()),
        })
    };
    Ok([at(0, 0)?, at(last - 1, last)?])
}

enum Motion {
    Time(f64),
    TrialLimit,
}

/// Half period of the motion under the forces along the path.
///
/// The step follows from the distance of the images, and a steep side of the
/// barrier can be much shorter than that. A time that is not `expected`, the
/// half period from the energies, or a motion that misses the energy, comes from
/// too long a step or from the forces. Finer steps tell which: they change the
/// first and not the second.
pub(super) fn dynamics<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
    expected: f64,
) -> Result<f64, SaddleError> {
    let mut trials = 0;
    let longest = LONGEST_MOTION * 2 * pairs * (curve.knots.len() - 1);
    let mut last = match dynamics_with(surface, masses, curve, energy, pairs, longest, &mut trials)
    {
        Ok(Motion::Time(time)) => Ok(time),
        Ok(Motion::TrialLimit) => {
            return Err(SaddleError::Stalled(format!(
                "the motion along the path did not reach its end in {longest} steps. The forces may be too rough for it"
            )));
        }
        Err(error) => Err(error),
    };
    let mut refused = 0;
    for refinement in 1..=STEP_REFINEMENTS {
        let limit = match &last {
            Ok(time) if (time - expected).abs() <= PERIOD_TOLERANCE * expected => return last,
            Ok(_) => {
                refused = 0;
                TRIAL_GROWTH * trials + SHORT_MOTION
            }
            Err(SaddleError::Invalid(_)) if refused < 2 => {
                refused += 1;
                longest << (2 * refinement)
            }
            Err(_) => return last,
        };
        let mut used = 0;
        let finer = match dynamics_with(
            surface,
            masses,
            curve,
            energy,
            pairs << (2 * refinement),
            limit,
            &mut used,
        ) {
            Ok(Motion::TrialLimit) => return last,
            Ok(Motion::Time(time)) => Ok(time),
            Err(error) => Err(error),
        };
        trials = trials.max(used);
        match (&last, &finer) {
            (Ok(a), Ok(b)) if (a - b).abs() <= 0.1 * (b - expected).abs() => return finer,
            _ => last = finer,
        }
    }
    last
}

/// Relative difference of the two half periods that needs no finer step. A larger
/// one is settled when a finer step changes it by less than a tenth.
const PERIOD_TOLERANCE: f64 = 0.01;

/// Each refinement divides the tolerance of a step by 256. A step is a power of
/// two times the first one, and a smaller factor can leave it as it was.
const STEP_REFINEMENTS: usize = 4;

/// Under smooth forces the step goes with the fifth root of its tolerance, and a
/// refinement takes three times as many trials. Noise in the forces makes it the
/// square root and sixteen times as many, for steps that resolve the noise and
/// not the barrier. A refinement stops at this multiple.
const TRIAL_GROWTH: usize = 4;

/// Trials that a motion may take, times the Simpson panels of the path.
const LONGEST_MOTION: usize = 64;

/// Trials that a refinement may take beyond that multiple, for a first motion of
/// a few steps.
const SHORT_MOTION: usize = 40;

/// Fourth-order Runge–Kutta with step doubling. A step is accepted when
/// the two-half-step parameter agrees with the full step to within a
/// chord squared over the path length, the resolution of the spline.
/// The step doubles when that discrepancy is smaller by `2⁵`, the order
/// of the local Runge–Kutta error, and halves otherwise.
///
/// The dynamics sees only forces. An error of the forces, like that of the
/// integration, shifts the turning point, so the particle turns short of the
/// end or arrives there with velocity to spare. The time to its own rest is
/// first order in that error, while the time to the end alone goes with its
/// square root. Forces whose work misses the energy by more than
/// `FORCE_DRIFT` of the largest kinetic energy, or that turn the particle
/// back before the last chord, are an error. `trials` counts the steps, taken or
/// halved, and `limit` ends the motion with [`Motion::TrialLimit`].
#[allow(clippy::too_many_arguments)]
fn dynamics_with<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
    limit: usize,
    trials: &mut usize,
) -> Result<Motion, SaddleError> {
    let length = curve.length();
    let spacing = length / (curve.knots.len() - 1) as f64;
    // Simpson on a chord is fourth order in the panel width. The
    // Runge–Kutta discrepancy has to stay under that panel's truncation
    // or the half period drifts off the quadrature.
    let panels = (2 * pairs) as f64;
    let tolerance = spacing / panels.powi(4);
    let rest = spacing / panels.powi(2);
    let started = sample(surface, masses, curve, energy, 0.0)?;
    let mut velocity = started.sigma / started.speed;
    let accel0 = acceleration(surface, masses, curve, 0.0, velocity)?;
    if (accel0 <= 0.0 || accel0.is_nan()) && (velocity <= 0.0 || velocity.is_nan()) {
        return Err(SaddleError::Invalid(
            "the path does not move into the barrier at its first image".into(),
        ));
    }
    let driving = accel0.abs().max(velocity * velocity / spacing);
    let mut dt = (2.0 * spacing / driving).sqrt() / (2 * pairs) as f64;
    let end = |lambda| sample(surface, masses, curve, energy, lambda);
    // `velocity` is `dλ/dt`, and the chord parameter is no arc length.
    let kinetic =
        |lambda, velocity: f64| 0.5 * (velocity * l2(curve.tangent(lambda).view())).powi(2);
    let last_chord = curve.knots[curve.knots.len() - 2];
    let mut lambda = 0.0;
    let mut time = 0.0;
    // Largest kinetic energy so far, which is the height of the barrier.
    let mut peak = kinetic(0.0, velocity);
    while lambda < length {
        let remaining = length - lambda;
        if remaining <= tolerance {
            return Ok(Motion::Time(time + arrive(&end(length)?, velocity, peak)?));
        }
        if dt <= 0.0 || dt.is_nan() {
            return Err(SaddleError::Stalled(format!(
                "the half-period step underflowed at parameter {lambda} of {length} with velocity {velocity}"
            )));
        }
        if *trials == limit {
            return Ok(Motion::TrialLimit);
        }
        *trials += 1;
        let (full_lambda, _) = rk4(surface, masses, curve, lambda, velocity, dt)?;
        let (mid_lambda, mid_velocity) = rk4(surface, masses, curve, lambda, velocity, 0.5 * dt)?;
        let (half_lambda, half_velocity) =
            rk4(surface, masses, curve, mid_lambda, mid_velocity, 0.5 * dt)?;
        let discrepancy = (full_lambda - half_lambda).abs();
        let advanced = half_lambda - lambda;
        // Keep the step moving toward the far end. A step that passes the
        // turning point and falls back has a non-positive end velocity.
        let forward = advanced > 0.0 && half_velocity > 0.0;
        if discrepancy <= tolerance && forward {
            if half_lambda >= length {
                let mean = (half_velocity - velocity) / dt;
                let arrival = (velocity * velocity + 2.0 * mean * remaining)
                    .max(0.0)
                    .sqrt();
                time += 2.0 * remaining / (velocity + arrival);
                return Ok(Motion::Time(time + arrive(&end(length)?, arrival, peak)?));
            } else {
                let advanced_to = half_lambda;
                if advanced_to <= lambda || advanced_to.is_nan() {
                    return Err(SaddleError::Stalled(
                        "the half-period step stopped advancing along the path".into(),
                    ));
                }
                lambda = advanced_to;
                velocity = half_velocity;
                time += dt;
                peak = peak.max(kinetic(lambda, velocity));
                if discrepancy * 32.0 <= tolerance || discrepancy.is_nan() {
                    dt *= 2.0;
                }
            }
        } else if half_velocity <= 0.0
            && velocity * velocity * dt <= 2.0 * rest * (velocity - half_velocity)
        {
            // The time to the end takes the deceleration as constant. The band
            // resolves that over its last chord, not across a hump further in.
            if lambda < last_chord {
                return Err(SaddleError::Invalid(format!(
                    "the forces are not the gradient of the energy: the motion under them turns back at parameter {lambda} of {length}, before the last chord of the path"
                )));
            }
            let turn = end(lambda)?;
            refuse_wrong_forces(&turn, kinetic(lambda, velocity) - turn.gap, peak)?;
            let stop = velocity * dt / (velocity - half_velocity);
            let end = end(length)?;
            return Ok(Motion::Time(time + stop - time_to_rest(&end, end.sigma)));
        } else {
            dt *= 0.5;
        }
        if !time.is_finite() {
            return Err(SaddleError::NonFinite("half-period dynamics"));
        }
    }
    Ok(Motion::Time(time))
}

/// Largest energy, relative to the height of the barrier, by which the forces
/// may miss the energies along the path.
const FORCE_DRIFT: f64 = 0.5;

/// Time from `velocity` at the end of the path to rest, less that of a particle
/// with the energy of the surface there.
fn arrive(end: &Sample, velocity: f64, peak: f64) -> Result<f64, SaddleError> {
    let momentum = velocity * end.speed;
    refuse_wrong_forces(end, 0.5 * momentum * momentum - end.gap, peak)?;
    Ok(time_to_rest(end, momentum) - time_to_rest(end, end.sigma))
}

/// Time from `momentum` at the end of the path to rest, at the deceleration
/// there. A particle that turns before the end and one that arrives are both
/// measured against the rest of a particle with the energy of the surface, so
/// the half period is continuous where one case becomes the other.
fn time_to_rest(end: &Sample, momentum: f64) -> f64 {
    let deceleration = -end.slope / end.speed;
    if deceleration > 0.0 {
        momentum / deceleration
    } else {
        0.0
    }
}

fn refuse_wrong_forces(at: &Sample, drift: f64, peak: f64) -> Result<(), SaddleError> {
    if peak > 0.0 && drift.abs() <= FORCE_DRIFT * peak {
        return Ok(());
    }
    Err(SaddleError::Invalid(format!(
        "the forces are not the gradient of the energy: their work along the path up to parameter {} misses the energy there by {drift:.2e}, with a barrier {peak:.2e} above the tunneling energy",
        at.lambda
    )))
}

fn rk4<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    lambda: f64,
    velocity: f64,
    dt: f64,
) -> Result<(f64, f64), SaddleError> {
    let a1 = acceleration(surface, masses, curve, lambda, velocity)?;
    let v2 = velocity + 0.5 * dt * a1;
    let a2 = acceleration(surface, masses, curve, lambda + 0.5 * dt * velocity, v2)?;
    let v3 = velocity + 0.5 * dt * a2;
    let a3 = acceleration(surface, masses, curve, lambda + 0.5 * dt * v2, v3)?;
    let v4 = velocity + dt * a3;
    let a4 = acceleration(surface, masses, curve, lambda + dt * v3, v4)?;
    let lambda_next = lambda + dt * (velocity + 2.0 * v2 + 2.0 * v3 + v4) / 6.0;
    let velocity_next = velocity + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0;
    if !(lambda_next.is_finite() && velocity_next.is_finite()) {
        return Err(SaddleError::NonFinite("Runge-Kutta stage"));
    }
    Ok((lambda_next, velocity_next))
}

fn acceleration<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    lambda: f64,
    velocity: f64,
) -> Result<f64, SaddleError> {
    let tangent = curve.tangent(lambda);
    let curvature = curve.curvature(lambda);
    let q = curve.at(lambda);
    let x = masses.to_cartesian(q.view())?;
    let (_, gradient) = checked::eval(surface, x.view())?;
    if gradient.iter().any(|component| !component.is_finite()) {
        return Err(SaddleError::NonFinite("path acceleration"));
    }
    let force = masses.weighted_force(gradient.view())?;
    let scale = tangent.dot(&tangent);
    if scale <= 0.0 || scale.is_nan() {
        return Err(SaddleError::Invalid(
            "the cubic path has a vanishing tangent".into(),
        ));
    }
    let accel = -(tangent.dot(&force) + tangent.dot(&curvature) * velocity * velocity) / scale;
    if !accel.is_finite() {
        return Err(SaddleError::NonFinite("path acceleration"));
    }
    Ok(accel)
}

/// Replicas at `t_j = j τ / P` on the closed orbit, with the forward
/// chord parameter of each replica (the return half uses the same
/// parameter as its outbound twin).
pub(crate) struct Replicas {
    pub weighted: Array2<f64>,
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    pub parameter: Vec<f64>,
    pub period: f64,
}

/// Replicas at `t_j = j τ / P`. The return half retraces the spline.
/// The period is twice the last time in `table`, the time table that
/// [`quadrature`] built on the same images.
pub(crate) fn replicas(
    weighted: ArrayView2<f64>,
    clock: &TimeTable,
    beads: usize,
) -> Result<Replicas, SaddleError> {
    super::rate::check_beads(beads)?;
    let curve = Curve::with_end_tangents(weighted, clock.end_tangents.as_ref())?;
    let table = &clock.knots;
    let half = table.last().map_or(0.0, |knot| knot.time);
    if half <= 0.0 || half.is_nan() {
        return Err(SaddleError::Invalid(
            "the path has no imaginary-time duration".into(),
        ));
    }
    let period = 2.0 * half;
    let mut out = Array2::zeros((beads, weighted.ncols()));
    #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
    let mut parameter = Vec::with_capacity(beads);
    for bead in 0..beads {
        // Mirror the integer phase so both legs present identical geometry
        // to a potential that caches energy and gradient by coordinate.
        let outbound = bead.min(beads - bead);
        let forward = period * outbound as f64 / beads as f64;
        let lambda = invert_time(table, forward, clock.linear)?;
        out.row_mut(bead).assign(&curve.at(lambda));
        #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
        parameter.push(lambda);
    }
    Ok(Replicas {
        weighted: out,
        #[cfg(any(test, feature = "lineb-interpolated-hessian"))]
        parameter,
        period,
    })
}

fn invert_time(table: &[TimeKnot], time: f64, linear: bool) -> Result<f64, SaddleError> {
    let last = table.len() - 1;
    if time <= table[0].time || time.is_nan() {
        return Ok(table[0].lambda);
    }
    if time >= table[last].time || time.is_nan() {
        return Ok(table[last].lambda);
    }
    let mut lo = 0;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if table[mid].time <= time || table[mid].time.is_nan() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let left = table[lo];
    let right = table[hi];
    let span = right.time - left.time;
    if span <= 0.0 || span.is_nan() {
        return Err(SaddleError::Invalid(
            "the imaginary-time table stalled between samples".into(),
        ));
    }
    if linear {
        return Ok(left.lambda + (right.lambda - left.lambda) * (time - left.time) / span);
    }
    let t = (time - left.time) / span;
    let u = 1. - t;
    Ok(left.lambda
        + t * t * (3. - 2. * t) * (right.lambda - left.lambda)
        + span * t * u * (u * left.velocity - t * right.velocity))
}

/// `ℏ / (k_B τ)` for a full period `τ = 2` half periods.
pub(crate) fn temperature(half_period: f64, hbar: f64, boltzmann: f64) -> Result<f64, SaddleError> {
    let period = 2.0 * half_period;
    if !(hbar > 0.0 && boltzmann > 0.0 && period > 0.0) {
        return Err(SaddleError::Invalid(
            "temperature needs a positive period, hbar and Boltzmann constant".into(),
        ));
    }
    let value = hbar / (boltzmann * period);
    if !value.is_finite() {
        return Err(SaddleError::NonFinite("tunneling temperature"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    struct InvertedOscillator;

    impl PointSurface for InvertedOscillator {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok(((1. - x[0] * x[0]) * 0.5, array![-x[0]]))
        }
    }

    #[test]
    fn reflected_replicas_reuse_the_outbound_geometry() {
        let images = array![[-1.], [0.], [1.]];
        let masses = Masses::coordinates(array![1.].view()).unwrap();
        let curve = Curve::new(images.view()).unwrap();
        let table = quadrature(&InvertedOscillator, &masses, &curve, 0., 4)
            .unwrap()
            .time_table;
        for count in [17, 240] {
            let ring = replicas(images.view(), &table, count).unwrap();
            for j in 1..count {
                assert_eq!(ring.weighted.row(j), ring.weighted.row(count - j));
                assert_eq!(ring.parameter[j], ring.parameter[count - j]);
            }
        }
    }

    #[test]
    fn reflected_harmonic_orbit_has_the_physical_turning_point_acceleration() {
        let images = array![[-1.], [0.], [1.]];
        let masses = Masses::coordinates(array![1.].view()).unwrap();
        let curve = Curve::new(images.view()).unwrap();
        let table = quadrature(&InvertedOscillator, &masses, &curve, 0., 4)
            .unwrap()
            .time_table;
        for beads in [120, 480] {
            let ring = replicas(images.view(), &table, beads).unwrap();
            let dt = ring.period / beads as f64;
            for j in [0, beads / 2] {
                let x = ring.weighted[(j, 0)];
                let previous = ring.weighted[((j + beads - 1) % beads, 0)];
                let next = ring.weighted[((j + 1) % beads, 0)];
                let acceleration = (previous - x + next - x) / dt.powi(2);
                assert!(
                    (acceleration + x).abs() < 0.01,
                    "P={beads}, x={x}, acceleration={acceleration}"
                );
            }
        }
    }
}
