//! Whether a stationary path of a mesh is an orbit of its surface.
//!
//! An orbit in imaginary time keeps the energy `E = V(q) - p^2 / 2`. When the
//! links of a path last about as long as its motion, the action of the mesh
//! has stationary paths that do not. Each node lies there where the pull of
//! its neighbours balances the slope, one or two links jump the barrier, and
//! the path stays where it is put: there can be several of them, each with its
//! own action. They converge, and they have one unstable direction like an
//! instanton, but a rate through them can miss that of the surface by orders
//! of magnitude. Their energy tells them apart: it changes along the path by
//! about the height that the path climbs.
//!
//! [`require_orbit`] refuses such a path. The rates
//! [`MetastableWell::ring_rate`](crate::MetastableWell::ring_rate) and
//! [`ArcState::rate`](crate::ArcState::rate) call it.
//! [`MetastableWell::require_orbit`](crate::MetastableWell::require_orbit) is
//! the check for a ring alone.
//!
//! Forces that do not match the energies, because one of the two is in another
//! unit, move the energy along the path as well, and by less than long links do
//! when they are off by a factor of two. The two rates and the check of a ring
//! therefore compare the work of the forces along the nodes with the energies.
//!
//! It is no measure of the mesh error of a rate. A ring can follow the orbit
//! closely enough and still have fluctuations that its links resolve badly,
//! above all when a stiff direction gets stiffer along the path. The rates
//! take that error out and estimate what is left
//! ([`RingRate::log_rate_error`](crate::RingRate::log_rate_error)).

use ndarray::{Array1, Array2, ArrayView1};

use crate::error::SaddleError;
use crate::exact_eigh;
use crate::harmonic_reference::PotentialEvaluation;
use crate::line_neb::MeasuredBand;
use crate::lineb::force_scale::{force_fit, mismatch};

/// The largest change of the energy along an orbit, over the height that it
/// climbs.
///
/// On wells of one coordinate, at 0.03 to 0.95 of the crossover temperature
/// and with 8 to 256 nodes on half a ring, no ring had a value between 0.54
/// and 0.71. All rings below had a rate within a factor of two of the exact
/// one.
pub(crate) const LARGEST_SPREAD: f64 = 0.6;

/// The same for a loop with the force-gradient correction, whose nodes lie
/// off the orbit by a multiple of the squared time step.
const LARGEST_CORRECTED_SPREAD: f64 = 0.8;

/// Fixed-point iterations for the way from a node to the minimum.
const DEPTH_ITERATIONS: usize = 30;

/// Refuse a path whose energy is not constant.
///
/// `potential` and `momenta` belong to the same nodes: the energy of the
/// surface and the momentum in mass-weighted coordinates, the mean of those
/// with which the links arrive and leave. `well` is the energy of the well.
/// The result is the largest change of `V - p^2 / 2` between two nodes, over
/// the height of the highest node above the well. It falls with the square of
/// the time step.
///
/// The energy is that of all coordinates. A path with a bath that is
/// integrated out needs the energy of the bath in `potential`.
///
/// ```
/// use ndarray::array;
/// use rginstanton::require_orbit;
///
/// // The bounce `sech^2(t / 2)` of the well `q^2 (1 - q) / 2`.
/// let bounce = |t: f64| (0.5 * t).cosh().powi(-2);
/// let times = || (0..40).map(|j| 0.25 * f64::from(j));
/// let potential: Vec<_> = times().map(|t| 0.5 * bounce(t).powi(2) * (1.0 - bounce(t))).collect();
/// let momenta: Vec<_> = times().map(|t| array![-bounce(t) * (0.5 * t).tanh()]).collect();
/// assert!(require_orbit(&potential, &momenta, 0.0)? < 1e-12);
///
/// // Two nodes on both sides of a barrier and one on its slope, at rest.
/// let still = vec![array![0.0]; 3];
/// assert!(require_orbit(&[0.0, 0.2, 0.01], &still, 0.0).is_err());
/// # Ok::<(), rginstanton::SaddleError>(())
/// ```
pub fn require_orbit(
    potential: &[f64],
    momenta: &[Array1<f64>],
    well: f64,
) -> Result<f64, SaddleError> {
    require_spread(potential, momenta, well, LARGEST_SPREAD)
}

/// [`require_orbit`] for a loop with the force-gradient correction.
pub(crate) fn require_corrected_orbit(
    potential: &[f64],
    momenta: &[Array1<f64>],
) -> Result<f64, SaddleError> {
    require_spread(potential, momenta, 0.0, LARGEST_CORRECTED_SPREAD)
}

/// Largest deviation of the work of the forces along a path from the change of
/// the energy, relative to that change. No ring with a rate reached it, among
/// 306 with the exact forces and 3719 with smooth errors of up to 6 % of the
/// largest force.
const LARGEST_WORK_ERROR: f64 = 0.2;

/// Largest leftover of the fit of the work to the energy, relative to the part
/// of the energy that is not linear in the arc length. When the scale exceeds
/// one the leftover is divided by it, because a pure factor multiplies it. A
/// factor of 27 on the arc of the cubic well stays under this bound. A short
/// wave in a correct force leaves more, and its scale is then no estimate.
const LARGEST_FIT_LEFTOVER: f64 = 0.35;

/// The check `orbit` of `path`, unless the forces at its nodes do not match the
/// energies. A path is then no orbit, however short its links are, and a small
/// mismatch passes for the error of the links.
pub(crate) fn refuse_wrong_forces(
    orbit: Result<f64, SaddleError>,
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: Option<&[Array2<f64>]>,
) -> Result<f64, SaddleError> {
    let path: Vec<_> = path.iter().map(|node| node.view()).collect();
    let energies: Vec<_> = native.iter().map(|at| at.energy).collect();
    let gradients: Vec<_> = native.iter().map(|at| at.gradient.view()).collect();
    match (
        orbit,
        wrong_force_scale(&path, &energies, &gradients, hessians),
    ) {
        (Ok(_), Some(scale)) => Err(SaddleError::Invalid(mismatch(scale, "the path"))),
        (Err(SaddleError::Invalid(reason)), Some(scale)) => Err(SaddleError::Invalid(format!(
            "{reason}. If more links do not help, {}",
            mismatch(scale, "the path")
        ))),
        (orbit, _) => orbit,
    }
}

/// Whether [`require_orbit`] refuses a stationary path of a well that is not
/// given. The lowest node stands in for the well where that decides, and
/// elsewhere [`depth_below`] tells how far the well lies below it. On 6000 bent
/// model wells the answer was that of the rate for each of the 5374 paths that
/// had a rate or were refused as no orbit.
pub(crate) fn is_no_orbit(
    path: &[Array1<f64>],
    native: &[PotentialEvaluation],
    hessians: &[Array2<f64>],
    momenta: &[Array1<f64>],
) -> Result<bool, SaddleError> {
    let potential: Vec<_> = native.iter().map(|at| at.energy).collect();
    let order = |a: &usize, b: &usize| potential[*a].total_cmp(&potential[*b]);
    let Some(top) = (0..path.len()).max_by(order) else {
        return Ok(false);
    };
    // The motion is slowest in its well. Beyond the barrier the surface may
    // have a deeper one, where a path that is no orbit can end.
    let side = if top >= path.len() - 1 - top {
        0..top + 1
    } else {
        top..path.len()
    };
    let low = side.min_by(order).unwrap_or(top);
    let least = potential[low];
    if potential[top] <= least || energy_spread(&potential, momenta, least)? <= LARGEST_SPREAD {
        return Ok(false);
    }
    let beside = [low.checked_sub(1), Some(low + 1)];
    let next = beside.into_iter().flatten().filter(|j| *j < path.len());
    let Some(next) = next.min_by(order) else {
        return Ok(true);
    };
    let link = &path[next] - &path[low];
    let bend = &hessians[low] - &hessians[next];
    match depth_below(&native[low].gradient, &hessians[low], &link, &bend)? {
        Some(depth) => Ok(energy_spread(&potential, momenta, least - depth)? > LARGEST_SPREAD),
        None => Ok(true),
    }
}

/// How far the minimum lies below a node with this gradient and Hessian, when
/// the Hessian goes on changing on the way as it does from the next node,
/// `link` away, by `bend`. It is exact for a cubic potential on the line of the
/// link. None when the curvature on the way is not positive, and when both nodes
/// are in one place, as at rest in the well.
fn depth_below(
    gradient: &Array1<f64>,
    hessian: &Array2<f64>,
    link: &Array1<f64>,
    bend: &Array2<f64>,
) -> Result<Option<f64>, SaddleError> {
    // The way in links, and its energy with the end correction of the
    // trapezoidal rule.
    let (mut links, mut depth) = (0.0, 0.0);
    for _ in 0..DEPTH_ITERATIONS {
        let (curvatures, modes) = exact_eigh((hessian + &(bend * (0.5 * links))).view())?;
        if curvatures.iter().any(|curvature| *curvature <= 0.0) {
            return Ok(None);
        }
        let way = modes.dot(&(modes.t().dot(gradient) / &curvatures));
        // The next way is about the shorter the longer this one, so half of the
        // change is closer.
        links = 0.5 * (links + way.dot(link) / link.dot(link));
        if !links.is_finite() {
            return Ok(None);
        }
        depth = 0.5 * gradient.dot(&way) + links * way.dot(&bend.dot(&way)) / 12.0;
    }
    Ok((depth.is_finite() && depth >= 0.0).then_some(depth))
}

/// Images from which on the links of a band tell the work of its forces. With
/// exact forces on 2754 random barriers in bent valleys, 6 images were refused
/// on 15 of them, 7 images on 5, and 8 or more on none. A band with only one to
/// three images in the upper half of its barrier can still be refused.
const FEWEST_IMAGES: usize = 8;

fn coarse_upper_half(energies: &[f64]) -> Option<&'static str> {
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for &energy in energies {
        if !energy.is_finite() {
            return None;
        }
        lowest = lowest.min(energy);
        highest = highest.max(energy);
    }
    let rise = highest - lowest;
    if !rise.is_finite() || rise <= 0.0 {
        return None;
    }
    let halfway = lowest + 0.5 * rise;
    match energies.iter().filter(|&&energy| energy >= halfway).count() {
        1 => Some("one image"),
        2 => Some("two images"),
        3 => Some("three images"),
        _ => None,
    }
}

/// Refuse a stationary band whose forces do not match its energies. The energies
/// alone give its action, and the forces decide where it comes to rest. When
/// the fitted scale is positive and one to three images sit in the upper half
/// of the barrier energy, the error also says that the band needs more images.
pub(crate) fn refuse_wrong_band_forces(band: &MeasuredBand) -> Result<(), SaddleError> {
    if band.positions.nrows() < FEWEST_IMAGES {
        return Ok(());
    }
    let images: Vec<_> = band.positions.rows().into_iter().collect();
    let energies = band.energies.to_vec();
    let gradients: Vec<_> = band.gradients.rows().into_iter().collect();
    let Some(scale) = wrong_force_scale(&images, &energies, &gradients, None) else {
        return Ok(());
    };
    let mut message = mismatch(scale, "the band");
    if scale > 0.0
        && let Some(words) = coarse_upper_half(&energies)
    {
        message = format!(
            "{message}. This band has only {words} in the upper half of its barrier and needs more images"
        );
    }
    Err(SaddleError::Invalid(message))
}

/// The scale of the forces, when every fit that tracks the energy puts it
/// outside the limit, on one side. The work on every second link misses the
/// energy by four times as much as on the links, so the fit over the links can
/// be off by a third of the difference of the two fits, and all of that range
/// has to be outside. A path whose fit over the links does not track the energy
/// passes. Where only the fit over every second link does not, the fit over the
/// links decides alone. With the `hessians` at the nodes the work on a link has
/// its next order as well, which long links need. Every second link then misses
/// the energy by sixteen times as much, and a fifteenth of the difference is
/// the error.
fn wrong_force_scale(
    path: &[ArrayView1<'_, f64>],
    energies: &[f64],
    gradients: &[ArrayView1<'_, f64>],
    hessians: Option<&[Array2<f64>]>,
) -> Option<f64> {
    let fit = |stride: usize| {
        let nodes: Vec<_> = (0..path.len()).step_by(stride).collect();
        let (mut place, mut work) = (vec![0.0], vec![0.0]);
        for (link, ends) in nodes.windows(2).enumerate() {
            let step = &path[ends[1]] - &path[ends[0]];
            let mut gained = 0.5 * step.dot(&(&gradients[ends[0]] + &gradients[ends[1]]));
            if let Some(hessians) = hessians {
                let change = &hessians[ends[1]] - &hessians[ends[0]];
                gained -= step.dot(&change.dot(&step)) / 12.0;
            }
            place.push(place[link] + step.dot(&step).sqrt());
            work.push(work[link] + gained);
        }
        let energy: Vec<_> = nodes.iter().map(|&j| energies[j]).collect();
        force_fit(&place, &energy, &work)
    };
    if path.len() < 6 {
        return None;
    }
    let (fine, fine_left) = fit(1)?;
    let (coarse, coarse_left) = fit(2)?;
    let shape = |scale: f64, left: f64| {
        if scale.abs() > 1.0 {
            left / scale.abs()
        } else {
            left
        }
    };
    let (fine_left, coarse_left) = (shape(fine, fine_left), shape(coarse, coarse_left));
    if fine_left.is_nan() || fine_left > LARGEST_FIT_LEFTOVER {
        return None;
    }
    let (low, high) = if coarse_left <= LARGEST_FIT_LEFTOVER {
        let parts = if hessians.is_some() { 15.0 } else { 3.0 };
        let error = (fine - coarse).abs() / parts;
        ((fine - error).min(coarse), (fine + error).max(coarse))
    } else {
        (fine, fine)
    };
    (high < 1.0 - LARGEST_WORK_ERROR || low > 1.0 + LARGEST_WORK_ERROR).then_some(fine)
}

/// The largest change of the energy along a path, over the height that it
/// climbs.
pub(crate) fn energy_spread(
    potential: &[f64],
    momenta: &[Array1<f64>],
    well: f64,
) -> Result<f64, SaddleError> {
    if potential.is_empty() || potential.len() != momenta.len() {
        return Err(SaddleError::Shape(format!(
            "{} energies and {} momenta of the nodes of a path",
            potential.len(),
            momenta.len()
        )));
    }
    let highest = potential.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let energies = || {
        potential
            .iter()
            .zip(momenta)
            .map(|(v, p)| v - 0.5 * p.dot(p))
    };
    let upper = energies().fold(f64::NEG_INFINITY, f64::max);
    let lower = energies().fold(f64::INFINITY, f64::min);
    let (height, change) = (highest - well, upper - lower);
    if !(height.is_finite() && change.is_finite() && energies().all(f64::is_finite)) {
        return Err(SaddleError::NonFinite("energy along a path"));
    }
    if height <= 0.0 {
        return Err(SaddleError::Invalid(
            "a path that does not climb out of its well is no orbit through a barrier".into(),
        ));
    }
    Ok(change / height)
}

fn require_spread(
    potential: &[f64],
    momenta: &[Array1<f64>],
    well: f64,
    largest: f64,
) -> Result<f64, SaddleError> {
    let spread = energy_spread(potential, momenta, well)?;
    if spread > largest {
        return Err(SaddleError::Invalid(format!(
            "a path of {} nodes is no orbit of the surface: its energy changes by {:.0} % of the height that it climbs, and an orbit keeps it. The links are too long for the motion; use more links",
            potential.len(),
            100.0 * spread
        )));
    }
    Ok(spread)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Axis, array};

    #[test]
    fn paths_without_an_energy_are_refused() {
        let still = [array![0.0], array![0.0]];
        assert!(require_orbit(&[], &[], 0.0).is_err());
        assert!(require_orbit(&[1.0], &still, 0.0).is_err());
        assert!(require_orbit(&[1.0, f64::NAN], &still, 0.0).is_err());
        assert!(require_orbit(&[1.0, 1.0], &still, f64::NAN).is_err());
        assert!(require_orbit(&[1.0, 1.0], &still, 1.0).is_err());
        assert_eq!(require_orbit(&[1.0, 1.0], &still, 0.0).unwrap(), 0.0);
    }

    /// Two coordinates, `(x^2 (1 - x) + 9 y^2) / 2` turned by an angle.
    #[test]
    fn a_cubic_well_is_found_from_two_nodes() {
        let (sine, cosine) = 0.4_f64.sin_cos();
        let axes = array![[cosine, sine], [-sine, cosine]];
        let gradient = |x: f64| axes.t().dot(&array![x - 1.5 * x * x, 0.0]);
        let hessian = |x: f64| {
            let own = Array2::from_diag(&array![1.0 - 3.0 * x, 9.0]);
            axes.t().dot(&own).dot(&axes)
        };
        for (x, next) in [(0.2, 0.3), (0.3, 0.8), (-0.3, -0.4)] {
            let link = axes.t().dot(&array![next - x, 0.0]);
            let bend = hessian(x) - hessian(next);
            let depth = depth_below(&gradient(x), &hessian(x), &link, &bend).unwrap();
            let exact = 0.5 * x * x * (1.0 - x);
            assert!((depth.unwrap() / exact - 1.0).abs() < 1e-3, "{x} {depth:?}");
        }
        let (link, still) = (array![0.1, 0.0], Array2::zeros((2, 2)));
        let top = depth_below(&gradient(0.6), &hessian(0.6), &link, &still);
        assert_eq!(top.unwrap(), None);
    }

    /// Nodes at rest at 1 and at `low`, so that the change over the height above
    /// the well is `1 - low`, and the lowest node lies far above the well.
    #[test]
    fn a_path_is_measured_from_its_well_and_not_from_its_lowest_node() {
        let still = [array![0.0], array![0.0]];
        for (low, refused) in [(0.41, false), (0.39, true)] {
            // `x^2 / 2` at the lower node, and another node uphill.
            let x = (2.0_f64 * low).sqrt();
            let native = [(low, x), (1.0, 1.0)].map(|(energy, slope)| PotentialEvaluation {
                energy,
                gradient: array![slope],
            });
            let path = [array![x], array![x + 0.5]];
            let hessians = [array![[1.0]], array![[1.0]]];
            assert_eq!(
                is_no_orbit(&path, &native, &hessians, &still).unwrap(),
                refused
            );
            // Without a minimum in sight the lowest node has to do.
            let saddle = [array![[-1.0]], array![[-1.0]]];
            assert!(is_no_orbit(&path, &native, &saddle, &still).unwrap());
        }
    }

    /// Three nodes rest in a well at 0, one crosses the barrier and one rests in
    /// a deeper well. The change of the energy is 0.65 of the height above the
    /// first well and 0.52 of that above the deeper one.
    #[test]
    fn a_deeper_well_beyond_the_barrier_is_not_that_of_the_path() {
        let nodes = [(-0.25, 2.0), (1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)];
        let mut path = nodes.map(|(_, x)| array![x]);
        let mut native = nodes.map(|(energy, _)| PotentialEvaluation {
            energy,
            gradient: array![0.0],
        });
        let mut momenta = [0.0, 1.2_f64.sqrt(), 0.0, 0.0, 0.0].map(|p| array![p]);
        let hessians = [1.0, -1.0, 1.0, 1.0, 1.0].map(|curvature| array![[curvature]]);
        assert!(is_no_orbit(&path, &native, &hessians, &momenta).unwrap());
        path.reverse();
        native.reverse();
        momenta.reverse();
        let hessians: Vec<_> = hessians.into_iter().rev().collect();
        assert!(is_no_orbit(&path, &native, &hessians, &momenta).unwrap());
    }

    #[test]
    fn a_band_of_fewer_than_eight_images_is_not_checked() {
        let band = |images: usize, factor: f64| {
            let x = Array1::linspace(-0.9, 0.9, images);
            MeasuredBand {
                positions: x.clone().insert_axis(Axis(1)),
                energies: x.mapv(|x| 1.0 - x * x),
                gradients: x.mapv(|x| -2.0 * factor * x).insert_axis(Axis(1)),
            }
        };
        assert!(refuse_wrong_band_forces(&band(8, 1.0)).is_ok());
        for factor in [0.5, -1.0, 2.0] {
            let refused = refuse_wrong_band_forces(&band(8, factor)).unwrap_err();
            let message = refused.to_string();
            assert!(message.contains("along the band"), "{message}");
            assert!(!message.contains("needs more images"), "{message}");
            assert!(refuse_wrong_band_forces(&band(7, factor)).is_ok());
        }
    }

    #[test]
    fn coarse_upper_half_hint_appears_only_for_coarse_positive_mismatch() {
        assert_eq!(coarse_upper_half(&[]), None);
        assert_eq!(coarse_upper_half(&[1.0; 8]), None);
        assert_eq!(coarse_upper_half(&[0.0, 1.0, f64::NAN, 0.0]), None);
        assert_eq!(coarse_upper_half(&[0.0, f64::INFINITY, 0.0]), None);
        assert_eq!(coarse_upper_half(&[f64::NEG_INFINITY, 1.0, 0.0]), None);
        assert_eq!(coarse_upper_half(&[-1.0e308, 1.0e308, -1.0e308]), None);

        let barrier = |images: usize, factor: f64| {
            let x: Array1<f64> = Array1::linspace(-1.0, 1.0, images);
            let sech2 = x.mapv(|v| {
                let c = (6.0 * v).cosh();
                1.0 / (c * c)
            });
            let gradients =
                Array1::from_shape_fn(images, |i| -12.0 * factor * (6.0 * x[i]).tanh() * sech2[i]);
            MeasuredBand {
                positions: x.insert_axis(Axis(1)),
                energies: sech2,
                gradients: gradients.insert_axis(Axis(1)),
            }
        };
        for (images, words) in [(8, "two images"), (9, "one image")] {
            let coarse = refuse_wrong_band_forces(&barrier(images, 1.0))
                .unwrap_err()
                .to_string();
            assert!(
                coarse.contains(&format!(
                    "This band has only {words} in the upper half of its barrier and needs more images"
                )),
                "{images}: {coarse}"
            );
            let flipped = refuse_wrong_band_forces(&barrier(images, -1.0))
                .unwrap_err()
                .to_string();
            assert!(
                !flipped.contains("needs more images"),
                "{images}: {flipped}"
            );
        }
        assert!(refuse_wrong_band_forces(&barrier(20, 1.0)).is_ok());
        for factor in [0.5, -1.0, 2.0] {
            let unit_error = refuse_wrong_band_forces(&barrier(20, factor))
                .unwrap_err()
                .to_string();
            assert!(
                !unit_error.contains("needs more images"),
                "{factor}: {unit_error}"
            );
        }

        let parabola = |xs: &[f64], factor: f64| {
            let x = Array1::from_vec(xs.to_vec());
            MeasuredBand {
                positions: x.clone().insert_axis(Axis(1)),
                energies: x.mapv(|v| 1.0 - v * v),
                gradients: x.mapv(|v| -2.0 * factor * v).insert_axis(Axis(1)),
            }
        };
        let samples = [
            (
                [-0.95, -0.9, -0.85, -0.8, -0.75, 0.0, 0.8, 0.85, 0.9, 0.95],
                "one image",
            ),
            (
                [-0.95, -0.9, -0.85, -0.8, -0.1, 0.1, 0.8, 0.85, 0.9, 0.95],
                "two images",
            ),
            (
                [-0.95, -0.9, -0.85, -0.8, -0.2, 0.0, 0.2, 0.85, 0.9, 0.95],
                "three images",
            ),
        ];
        for (xs, words) in samples {
            assert!(refuse_wrong_band_forces(&parabola(&xs, 1.0)).is_ok());
            for factor in [0.5, 2.0] {
                let message = refuse_wrong_band_forces(&parabola(&xs, factor))
                    .unwrap_err()
                    .to_string();
                assert!(message.contains("along the band"), "{factor}: {message}");
                assert!(
                    message.contains(&format!(
                        "This band has only {words} in the upper half of its barrier and needs more images"
                    )),
                    "{factor}: {message}"
                );
            }
            let flipped = refuse_wrong_band_forces(&parabola(&xs, -1.0))
                .unwrap_err()
                .to_string();
            assert!(!flipped.contains("needs more images"), "{flipped}");
        }
        let four_upper = [-1.0, -0.8, -0.3, -0.1, 0.1, 0.3, 0.8, 1.0];
        let resolved = refuse_wrong_band_forces(&parabola(&four_upper, 0.5))
            .unwrap_err()
            .to_string();
        assert!(resolved.contains("along the band"), "{resolved}");
        assert!(!resolved.contains("needs more images"), "{resolved}");
    }

    #[test]
    fn a_loop_with_the_correction_may_lie_further_off() {
        let still = [array![0.0], array![0.0]];
        for (low, plain, corrected) in [(0.41, true, true), (0.3, false, true), (0.1, false, false)]
        {
            let potential = [1.0, low];
            assert_eq!(require_orbit(&potential, &still, 0.0).is_ok(), plain);
            let found = require_corrected_orbit(&potential, &still);
            assert_eq!(found.is_ok(), corrected);
        }
    }
}
