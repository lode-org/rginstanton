//! One-dimensional velocity Verlet on the cubic signed image force.

use super::*;
use crate::lineb::{LinebTurning, force_scale};

/// Integrate the action and the shape on the Simpson grid of both clocks, and
/// refuse forces that do not match the energies along the path.
pub(in crate::lineb) fn action_only<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
) -> Result<(f64, Option<Shape>), SaddleError> {
    let (action, nodes) = action_nodes(surface, masses, curve, energy, pairs)?;
    let level = Level {
        surface,
        masses,
        curve,
        energy,
    };
    refuse_wrong_scale(&level, &nodes, 2 * pairs)?;
    Ok((action, Shape::new(curve, &nodes)))
}

/// The work of the forces comes from the Simpson nodes of the action, and from
/// the trapezoidal rule on the same nodes, which shows whether they resolve it.
/// Both only raise a doubt, and [`force_scale_along`] settles it.
fn refuse_wrong_scale<S: PointSurface>(
    level: &Level<'_, S>,
    nodes: &[Node],
    intervals: usize,
) -> Result<(), SaddleError> {
    let mut heights = vec![nodes[0].gap()];
    let mut works = [vec![0.0], vec![0.0]];
    for chord in nodes.chunks(intervals + 1) {
        heights.push(chord[intervals].gap());
        let mut gained = [0.0; 2];
        for (i, node) in chord.iter().enumerate() {
            let end = i == 0 || i == intervals;
            gained[0] += node.work();
            gained[1] += node.work() * if end { 1.5 } else { 3.0 } / simpson_weight(i, intervals);
        }
        for (work, gained) in works.iter_mut().zip(gained) {
            work.push(work[work.len() - 1] + gained);
        }
    }
    let [simpson, trapezoid] =
        works.map(|work| force_scale::force_scale(&level.curve.knots, &heights, &work));
    let doubt = match (simpson, trapezoid) {
        (Some(scale), Some(rough)) => {
            force_scale::is_wrong(scale) || (scale - rough).abs() > 0.5 * force_scale::LIMIT
        }
        _ => false,
    };
    if doubt
        && let Some(scale) =
            force_scale_along(level.surface, level.masses, level.curve, level.energy)?
        && force_scale::is_wrong(scale)
    {
        return Err(SaddleError::Invalid(force_scale::mismatch(
            scale, "the path",
        )));
    }
    Ok(())
}

/// [`force_scale::force_scale`] with the work along the spline. The panels of
/// each chord are halved until the scale has settled inside the limit, or the
/// budget of panels is spent. `None` is a spline that was still crossing the
/// limit, one whose panels had only just reached its barrier, or one without a
/// barrier.
pub(in crate::lineb) fn force_scale_along<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
) -> Result<Option<f64>, SaddleError> {
    let level = Level {
        surface,
        masses,
        curve,
        energy,
    };
    let ends = curve
        .knots
        .iter()
        .map(|&knot| level.sample(knot))
        .collect::<Result<Vec<_>, _>>()?;
    let heights: Vec<f64> = ends.iter().map(|end| end.gap).collect();
    let chords: Vec<(f64, f64)> = curve
        .knots
        .windows(2)
        .map(|x| (x[0], x[1] - x[0]))
        .collect();
    let mut trapezoid: Vec<f64> = chords
        .iter()
        .zip(ends.windows(2))
        .map(|((_, length), end)| 0.5 * length * (end[0].slope + end[1].slope))
        .collect();
    let mut scale = f64::NAN;
    let mut steps = Vec::new();
    // Two successive estimates inside the limit, not one slow step outside it.
    let mut settled = false;
    for halving in 0..FORCE_SCALE_HALVINGS {
        let panels = 1 << halving;
        let mut work = vec![0.0];
        for (sum, (start, length)) in trapezoid.iter_mut().zip(&chords) {
            let width = length / panels as f64;
            let mut middle = 0.0;
            for i in 0..panels {
                middle += level.sample(start + width * (i as f64 + 0.5))?.slope;
            }
            let finer = 0.5 * (*sum + width * middle);
            work.push(work[work.len() - 1] + (4.0 * finer - *sum) / 3.0);
            *sum = finer;
        }
        let Some(next) = force_scale::force_scale(&curve.knots, &heights, &work) else {
            return Ok(None);
        };
        let change = (next - scale).abs();
        let close = halving > 2 && change <= 0.5 * force_scale::LIMIT;
        let inside = !force_scale::is_wrong(next);
        if inside && close && settled {
            return Ok(Some(next));
        }
        settled = inside && close;
        if halving > 0 {
            steps.push(next - scale);
        }
        scale = next;
    }
    let change = steps[steps.len() - 1].abs();
    let margin = (scale - 1.0).abs() - force_scale::LIMIT;
    // Until the panels reach a peak narrower than they are, the scale moves one
    // way by steps that shrink slowly. Two estimates have to follow the turn.
    let reaching = &steps[..steps.len() - 2];
    let creeping = reaching.iter().all(|step| step * reaching[0] > 0.0)
        && 32.0 * reaching[reaching.len() - 1].abs() > reaching[reaching.len() - 4].abs();
    if creeping || change > 0.25 * margin.abs() {
        return Ok(None);
    }
    Ok(Some(scale))
}

/// The last halving leaves 512 panels in each chord.
const FORCE_SCALE_HALVINGS: usize = 9;

/// The action and its Simpson nodes, `2 pairs + 1` for each chord, in the order
/// of the path.
pub(super) fn action_nodes<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
) -> Result<(f64, Vec<Node>), SaddleError> {
    let level = Level {
        surface,
        masses,
        curve,
        energy,
    };
    let mut action = 0.;
    let mut nodes = Vec::new();
    for (j, bounds) in curve.knots.windows(2).enumerate() {
        let (a, b) = (bounds[0], bounds[1]);
        if j == 0 || j + 2 == curve.knots.len() {
            let start = nodes.len();
            action += end_action(&level, EndChord::new(a, b, j == 0)?, pairs, &mut nodes)?;
            if j > 0 {
                // This chord runs from its turning point.
                nodes[start..].reverse();
            }
        } else {
            let n = 2 * pairs;
            let h = (b - a) / n as f64;
            let mut sum = 0.;
            for i in 0..=n {
                let v = level.sample(a + h * i as f64)?;
                if v.sigma <= 0. {
                    return Err(SaddleError::Invalid(
                        "the tunneling momentum vanishes in the interior of the path".into(),
                    ));
                }
                sum += simpson_weight(i, n) * v.sigma * v.speed;
                nodes.push(Node::interior(&v, simpson_weight(i, n) * h / 3.));
            }
            action += sum * h / 3.;
        }
    }
    if !action.is_finite() {
        return Err(SaddleError::NonFinite("tunneling action"));
    }
    Ok((action, nodes))
}

/// Project +∇V onto the mass-weighted unit tangent at each image. Propagate
/// in spline arc length s; λ is only the parameter of the coordinate spline.
pub(in crate::lineb) fn force_clock<S: PointSurface>(
    surface: &S,
    masses: &Masses,
    curve: &Curve,
    energy: f64,
    pairs: usize,
) -> Result<(f64, TimeTable, LinebTurning), SaddleError> {
    let mut arc = vec![0.];
    let mut lambda = vec![0.];
    let mut image_arc = vec![0.];
    let mut last_lambda = 0.;
    let mut last_arc = 0.;
    let panels = 8 * pairs;
    let metric = |x| l2(curve.tangent(x).view());
    for chord in curve.knots.windows(2) {
        for i in 1..=panels {
            let a = last_lambda;
            let b = if i == panels {
                chord[1]
            } else {
                chord[0] + (chord[1] - chord[0]) * i as f64 / panels as f64
            };
            let ds = (b - a) * (metric(a) + 4. * metric((a + b) / 2.) + metric(b)) / 6.;
            if !ds.is_finite() || ds <= 0. {
                return Err(SaddleError::Invalid("invalid spline arc length".into()));
            }
            last_arc += ds;
            last_lambda = b;
            arc.push(last_arc);
            lambda.push(b);
        }
        image_arc.push(last_arc);
    }
    let inverse = Spline::new(&arc, &lambda);
    let samples: Vec<_> = curve
        .knots
        .iter()
        .map(|&x| sample(surface, masses, curve, energy, x))
        .collect::<Result<_, _>>()?;
    let forces: Vec<_> = samples
        .iter()
        .map(|sample| sample.slope / sample.speed)
        .collect();
    let last = forces.len() - 1;
    if !(forces[0] > 0. && forces[last] < 0.) {
        return Err(SaddleError::Invalid(
            "both image forces must point into the turning interval".into(),
        ));
    }
    let length = image_arc[last];
    let f = Spline::new(&image_arc, &forces);
    // Launch from the end whose integrated force reaches its return turn
    // inside the tabulated arc. The resulting turning coordinates are retained.
    let from_right = f.primitive(length) > 0.;
    let sign = if from_right { -1. } else { 1. };
    let mut s = if from_right { length } else { 0. };
    let max_force = forces.iter().map(|x| x.abs()).fold(0., f64::max);
    let dt = (length / max_force).sqrt() / (64. * pairs as f64);
    let mut v = 0.;
    let mut a = f.value(s);
    let mut t = 0.;
    let mut knots = vec![TimeKnot {
        lambda: inverse.value(s),
        time: 0.,
        velocity: 0.,
    }];
    for _ in 0..1_000_000 {
        let pos = |h: f64| s + h * (v + 0.5 * h * a);
        let vel = |h: f64| v + 0.5 * h * (a + f.value(pos(h)));
        let turn = sign * vel(dt) <= 0.;
        let h = if turn {
            let (mut lo, mut hi) = (0., dt);
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if sign * vel(mid) > 0. {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        } else {
            dt
        };
        let sn = pos(h);
        let vn = if turn { 0. } else { vel(h) };
        // Verlet's return position can overstep an exact endpoint by O(dt²).
        let slack = dt * dt * max_force;
        if !sn.is_finite() || !vn.is_finite() || sn < -slack || sn > length + slack {
            return Err(SaddleError::Invalid(
                "force-interpolated orbit leaves the image interval".into(),
            ));
        }
        t += h;
        let bounded = sn.clamp(0., length);
        knots.push(TimeKnot {
            lambda: inverse.value(bounded),
            time: t,
            velocity: vn * inverse.derivative(bounded),
        });
        if turn {
            let endpoint = if from_right { 0 } else { last };
            let return_q = curve.at(inverse.value(bounded));
            let reference_q = curve.at(curve.knots[endpoint]);
            let reference_x = masses.to_cartesian(reference_q.view())?;
            let return_x = masses.to_cartesian(return_q.view())?;
            let (potential, _) = eval_endpoint(surface, masses, return_q.view())?;
            let turning = LinebTurning {
                launch_image: if from_right { last } else { 0 },
                path_arc_length: length,
                return_arc: bounded,
                max_cartesian_displacement: (&return_x - &reference_x)
                    .iter()
                    .map(|d| d.abs())
                    .fold(0., f64::max),
                energy_residual: potential - energy,
                endpoint_energy_difference: (potential - energy) - samples[endpoint].gap,
            };
            if from_right {
                knots.reverse();
                for knot in &mut knots {
                    knot.time = t - knot.time;
                    knot.velocity = -knot.velocity;
                }
            }
            return Ok((
                t,
                TimeTable {
                    knots,
                    linear: false,
                    end_tangents: None,
                },
                turning,
            ));
        }
        s = sn;
        v = vn;
        a = f.value(s);
    }
    Err(SaddleError::Invalid(
        "force-interpolated orbit has no resolved return turn".into(),
    ))
}
