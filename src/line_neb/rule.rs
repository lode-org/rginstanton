//! Which forces move the images of a fixed-energy band.

use ndarray::{Array1, Array2, ArrayRef1, ArrayView1, ArrayView2, Zip};
pub(super) use rgmin::vecops::nrm2 as norm;

use super::{
    LineNebConfig, MeasuredBand, evaluate, improved_tangent, max_abs, normalize_tangent, segments,
    upwind_weights,
};
use crate::SaddleError;
use crate::mass_metric::{MassMetric, MetricCovector};

/// Tangents, springs and spacing of a fixed-energy band.
///
/// Every rule moves the interior images along the action force normal to the
/// path, keeps both end images on the fixed energy by a restraint along
/// their gradient, and moves them along that contour towards the
/// neighbouring image. A band is stationary under all of them when the action
/// force has no normal part, so they differ in how the images are spaced and
/// in how a search behaves.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum LineNebRule {
    /// The band of Ásgeirsson, Arnaldsson, and Jónsson, J. Chem. Phys. 148,
    /// 102334 (2018), doi:10.1063/1.5007180: springs along the improved
    /// tangent.
    #[default]
    Nudged,
    /// A string: the tangent bisects the two links of an image, no spring
    /// acts between interior images, and the images are placed at equal
    /// lengths of the polyline through them.
    ///
    /// The placement is the one of the simplified string method (E, Ren, and
    /// Vanden-Eijnden, J. Chem. Phys. 126, 164103 (2007),
    /// doi:10.1063/1.2720838). It runs when neighbouring links differ by more
    /// than a tenth of the mean link, and before convergence is reported.
    /// [`LineNebConfig::spring_k`] then only pulls the end images.
    EqualArc,
    /// The forces of Zhang, Nimmrich, Johnson, Schenter, Khalil, and Govind,
    /// J. Chem. Theory Comput. 21, 7517 (2025),
    /// doi:10.1021/acs.jctc.5c00673.
    ///
    /// It needs [`super::LineNebAction::MomentumTrapezoid`].
    Smoothed(SmoothedForces),
}

/// Controls of [`LineNebRule::Smoothed`].
///
/// The band differs from [`LineNebRule::Nudged`] in five ways. The tangents
/// are those of [`nonoscillatory_tangents`]. The size of the action force on
/// an image is averaged with those of its interior neighbours, its direction
/// is kept. An interior image may lie below the fixed energy, where it has
/// no weight, and the potential part of its action force is dropped within
/// [`Self::gap_cutoff`] of that energy, where it grows as `1 / sqrt(V - E)`.
/// An end image is pulled as strongly as its neighbour is driven. The spring
/// and both restraints follow [`LineNebConfig::scheduled`].
///
/// Averaging leaves an image without rest where its own action force vanishes
/// and those of its neighbours do not, as on the top of a symmetric barrier:
/// it then moves about its place by an amount that falls with the square of
/// [`LineNebConfig::time_step`]. The force tolerance has to stay above that.
///
/// The defaults are the published values, in atomic units: a host in other
/// units sets every field but [`Self::tangent_order`] and
/// [`Self::update_interval`]. Start from [`Self::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SmoothedForces {
    /// Highest degree of the polynomials behind the tangents.
    pub tangent_order: usize,
    /// Energy above the fixed energy below which the potential part of the
    /// action force is dropped.
    pub gap_cutoff: f64,
    /// Steps between two updates of the spring and both restraints, the first
    /// before the first step. `None` keeps the configured constants.
    pub update_interval: Option<usize>,
    /// Least mean action force the spring is matched to.
    pub force_floor: f64,
    /// Energy error of an end image below which its restraint is capped.
    pub endpoint_energy_tol: f64,
    /// Force tolerance of an end image. The cap keeps the restraint of an end
    /// image within [`Self::endpoint_energy_tol`] at a fifth of it.
    pub endpoint_force_tol: f64,
    /// Bound on [`super::LineNebEvaluation::transverse_force_sum`] of a
    /// converged band.
    pub transverse_sum_tol: f64,
}

impl Default for SmoothedForces {
    fn default() -> Self {
        Self {
            tangent_order: 3,
            gap_cutoff: 1.0e-4,
            update_interval: Some(20),
            force_floor: 5.0e-3,
            endpoint_energy_tol: 1.0e-3,
            endpoint_force_tol: 1.0e-3,
            transverse_sum_tol: 5.0e-3,
        }
    }
}

with_setters!(SmoothedForces {
    with_tangent_order => tangent_order: val usize,
    with_gap_cutoff => gap_cutoff: val f64,
    with_update_interval => update_interval: opt usize,
    with_force_floor => force_floor: val f64,
    with_endpoint_energy_tol => endpoint_energy_tol: val f64,
    with_endpoint_force_tol => endpoint_force_tol: val f64,
    with_transverse_sum_tol => transverse_sum_tol: val f64,
});

impl SmoothedForces {
    pub(super) fn check(&self) -> Result<(), SaddleError> {
        if self.tangent_order == 0 || self.update_interval == Some(0) {
            return Err(SaddleError::Invalid(
                "LI-NEB tangent order and update interval must be positive".into(),
            ));
        }
        if !(self.gap_cutoff.is_finite() && self.gap_cutoff >= 0.0) {
            return Err(SaddleError::Invalid(
                "LI-NEB gap cutoff must be finite and not negative".into(),
            ));
        }
        for (name, value) in [
            ("force floor", self.force_floor),
            ("endpoint energy tolerance", self.endpoint_energy_tol),
            ("endpoint force tolerance", self.endpoint_force_tol),
            ("transverse force tolerance", self.transverse_sum_tol),
        ] {
            super::require_positive(name, value)?;
        }
        Ok(())
    }
}

impl LineNebRule {
    pub(super) fn smoothed(&self) -> Option<&SmoothedForces> {
        match self {
            Self::Smoothed(controls) => Some(controls),
            Self::Nudged | Self::EqualArc => None,
        }
    }

    /// Whether the constants are updated after `iteration` completed steps.
    pub(super) fn updates_constants(&self, iteration: usize) -> bool {
        self.smoothed()
            .and_then(|controls| controls.update_interval)
            .is_some_and(|interval| iteration.is_multiple_of(interval))
    }

    /// Unit tangent of every interior image, one row per image.
    pub(super) fn tangents(
        &self,
        q: ArrayView2<'_, f64>,
        energies: ArrayView1<'_, f64>,
        links: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, SaddleError> {
        if let Some(controls) = self.smoothed() {
            return nonoscillatory_tangents(q, energies, controls.tangent_order);
        }
        let mut tangents = Array2::zeros(q.raw_dim());
        for j in 1..q.nrows() - 1 {
            let tangent = if *self == Self::EqualArc {
                bisector(&links.row(j - 1), &links.row(j))?
            } else {
                improved_tangent(
                    q.row(j - 1),
                    q.row(j),
                    q.row(j + 1),
                    energies[j - 1],
                    energies[j],
                    energies[j + 1],
                )?
            };
            tangents.row_mut(j).assign(&tangent);
        }
        Ok(tangents)
    }
}

/// Unit vector halfway between two unit vectors.
fn bisector(left: &ArrayRef1<f64>, right: &ArrayRef1<f64>) -> Result<Array1<f64>, SaddleError> {
    // The sum of two opposite links is rounding error, not a direction.
    const FOLDED: f64 = 1.0e-12;
    let sum = left + right;
    let length = norm(sum.view());
    if length.is_nan() || length <= FOLDED {
        return Err(SaddleError::Invalid(
            "LI-NEB string folds back on itself".into(),
        ));
    }
    Ok(sum / length)
}

/// Unit tangents of a path from essentially nonoscillatory interpolation.
///
/// The images are interpolated in the length along the path. The polynomial of
/// a link starts from its two images and takes `order - 1` further ones, each
/// time on the side with the smaller divided difference, so no polynomial is
/// drawn through a sharp bend that one side of the link does not have
/// (Harten, Engquist, Osher, and Chakravarthy, J. Comput. Phys. 71, 231
/// (1987), doi:10.1016/0021-9991(87)90031-3). Ren, Commun. Math. Sci. 1, 377
/// (2003), doi:10.4310/CMS.2003.v1.n2.a10, takes the tangents of a string from
/// it.
///
/// Between its two links an image chooses as the improved tangent does
/// (Henkelman and Jónsson, J. Chem. Phys. 113, 9978 (2000),
/// doi:10.1063/1.1323224): the derivative at the image of the polynomial
/// towards higher energy, or both weighted by the energy differences at an
/// extremum. An end image takes the derivative of its only link.
///
/// `path` has one image per row, in the coordinates that define lengths. An
/// `order` of 1 gives the directions of the links, and one above the number of
/// links is that number.
///
/// # Errors
///
/// [`SaddleError::Shape`] for fewer than two images or another number of
/// energies. [`SaddleError::Invalid`] for an `order` of zero, for coincident
/// neighbours, and when the weighted derivatives cancel.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rginstanton::nonoscillatory_tangents;
/// // Three images on a corner. The parabola through them is symmetric about
/// // the middle one, where its tangent follows the chord of the ends.
/// let path = array![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
/// let tangents =
///     nonoscillatory_tangents(path.view(), array![0.0, 1.0, 2.0].view(), 2).unwrap();
/// let half = 0.5_f64.sqrt();
/// assert!((&tangents.row(1) - &array![half, half]).iter().all(|v| v.abs() < 1e-15));
/// ```
pub fn nonoscillatory_tangents(
    path: ArrayView2<'_, f64>,
    energies: ArrayView1<'_, f64>,
    order: usize,
) -> Result<Array2<f64>, SaddleError> {
    let images = path.nrows();
    if images < 2 || path.ncols() == 0 || energies.len() != images {
        return Err(SaddleError::Shape(format!(
            "tangents need at least two nonempty images with one energy each; got {images} x {} \
             and {} energies",
            path.ncols(),
            energies.len()
        )));
    }
    if order == 0 {
        return Err(SaddleError::Invalid(
            "the order of the tangents must be positive".into(),
        ));
    }
    let order = order.min(images - 1);
    let (_, lengths) = segments(path)?;
    let mut arc = vec![0.0; images];
    for (i, length) in lengths.iter().enumerate() {
        arc[i + 1] = arc[i] + length;
    }
    // `differences[l]` holds in row i the divided difference of images i to
    // i + l.
    let mut differences = vec![path.to_owned()];
    for l in 1..=order {
        let lower = &differences[l - 1];
        let mut next = Array2::zeros((images - l, path.ncols()));
        for (i, row) in next.rows_mut().into_iter().enumerate() {
            let span = arc[i + l] - arc[i];
            Zip::from(row)
                .and(lower.row(i + 1))
                .and(lower.row(i))
                .for_each(|next, &after, &before| *next = (after - before) / span);
        }
        differences.push(next);
    }
    // Derivative of the polynomial of `link` at its image `at`. A Newton term
    // of degree l vanishes at the l images before it, `at` among them, so only
    // the factor that is zero there is differentiated.
    let differentiate = |slope: &mut Array1<f64>, link: usize, at: usize| {
        slope.assign(&differences[1].row(link));
        let mut first = link;
        for (l, candidates) in differences.iter().enumerate().skip(2) {
            let factor: f64 = (first..first + l)
                .filter(|&m| m != at)
                .map(|m| arc[at] - arc[m])
                .product();
            let leftwards = first > 0
                && (first + l >= images
                    || norm(candidates.row(first)) > norm(candidates.row(first - 1)));
            first -= usize::from(leftwards);
            slope.scaled_add(factor, &candidates.row(first));
        }
    };
    let last = images - 1;
    let mut slope = Array1::zeros(path.ncols());
    let mut tangents = Array2::zeros(path.raw_dim());
    for (j, mut tangent) in tangents.rows_mut().into_iter().enumerate() {
        if j == 0 || j == last {
            differentiate(&mut slope, j.min(last - 1), j);
            let length = norm(slope.view());
            slope /= length;
            tangent.assign(&slope);
            continue;
        }
        let weights = upwind_weights(energies[j - 1], energies[j], energies[j + 1]);
        for (link, weight) in [j - 1, j].into_iter().zip(weights) {
            if weight != 0.0 {
                differentiate(&mut slope, link, j);
                tangent.scaled_add(weight, &slope);
            }
        }
        normalize_tangent(tangent)?;
    }
    if !tangents.iter().all(|v: &f64| v.is_finite()) {
        return Err(SaddleError::NonFinite("LI-NEB tangents"));
    }
    Ok(tangents)
}

/// The interior rows of `force`, each with the mean size of its own and of
/// the neighbouring interior rows.
pub(super) fn average_sizes(force: &Array2<f64>) -> Array2<f64> {
    let last = force.nrows() - 1;
    let sizes: Vec<f64> = force.rows().into_iter().map(norm).collect();
    let mut averaged = force.clone();
    for j in 1..last {
        let window = &sizes[(j - 1).max(1)..=(j + 1).min(last - 1)];
        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let scale = if sizes[j] > 0.0 { mean / sizes[j] } else { 0.0 };
        averaged.row_mut(j).mapv_inplace(|v| v * scale);
    }
    averaged
}

impl LineNebConfig {
    /// This configuration with the constants that
    /// [`LineNebRule::Smoothed`] gives `band`; unchanged under any other rule
    /// or without a [`SmoothedForces::update_interval`].
    ///
    /// With `g` the action force, `L` the length of the band, `n` its number of
    /// images, `h` the [`Self::time_step`] and lengths in the mass-scaled
    /// chart, the schedule of doi:10.1021/acs.jctc.5c00673 is
    ///
    /// - `spring_k = 10 n mean |g| / L`, so that links that differ by a tenth of
    ///   the mean link are pushed as strongly as the action drives the images;
    /// - `endpoint_kappa = 0.2 / (h^2 max |dV/dq|)` at each end, so that a step
    ///   removes about a fifth of the energy error, at most
    ///   `0.2 endpoint_force_tol / endpoint_energy_tol` once that error is
    ///   below its tolerance.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::evaluate`].
    pub fn scheduled(&self, band: &MeasuredBand) -> Result<Self, SaddleError> {
        let (metric, q) = self.chart_of(band)?;
        self.with_schedule(&metric, q.view(), band, 0)
    }

    pub(super) fn with_schedule(
        &self,
        metric: &MassMetric,
        q: ArrayView2<'_, f64>,
        band: &MeasuredBand,
        step: usize,
    ) -> Result<Self, SaddleError> {
        /// Least slope an end image is taken to have.
        const LEAST_SLOPE: f64 = 1.0e-3;
        let mut scheduled = self.clone();
        let Some(controls) = self.rule.smoothed() else {
            return Ok(scheduled);
        };
        if controls.update_interval.is_none() {
            return Ok(scheduled);
        }
        let last = q.nrows() - 1;
        let force = evaluate(self, metric, q, band, step)?.action_force;
        let mean = (1..last).map(|j| norm(force.row(j))).sum::<f64>() / (last - 1) as f64;
        let (_, lengths) = segments(q)?;
        scheduled.spring_k =
            mean.max(controls.force_floor) * 10.0 * q.nrows() as f64 / lengths.sum();
        let restraint = |end: usize| -> Result<f64, SaddleError> {
            let slope = metric.weight_covector(MetricCovector::new(band.gradients.row(end)))?;
            let slope = max_abs(slope.iter().copied()).max(LEAST_SLOPE);
            let kappa = 0.2 / (slope * self.time_step * self.time_step);
            Ok(
                if (band.energies[end] - self.energy).abs() < controls.endpoint_energy_tol {
                    kappa.min(0.2 * controls.endpoint_force_tol / controls.endpoint_energy_tol)
                } else {
                    kappa
                },
            )
        };
        scheduled.endpoint_kappa = restraint(0)?;
        scheduled.endpoint_kappa_last = Some(restraint(last)?);
        Ok(scheduled)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, array};

    use super::{average_sizes, bisector, nonoscillatory_tangents, norm};

    /// Images of `(x, x^2 - 0.3 x^3)` at uneven steps of `x`.
    fn cubic(points: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn((points.len(), 2), |(i, c)| {
            let x = points[i];
            [x, x * x - 0.3 * x * x * x][c]
        })
    }

    #[test]
    fn a_straight_path_has_one_tangent_at_every_order() {
        let direction = array![0.6, 0.0, -0.8];
        let path = Array2::from_shape_fn((6, 3), |(i, c)| (i * i + i) as f64 * direction[c]);
        let energies = array![0.0, 2.0, 1.0, 3.0, 3.5, 0.5];
        for order in 1..9 {
            let tangents = nonoscillatory_tangents(path.view(), energies.view(), order).unwrap();
            for tangent in tangents.rows() {
                assert!((&tangent - &direction).iter().all(|v| v.abs() < 1e-14));
            }
        }
    }

    #[test]
    fn the_error_of_a_tangent_falls_with_the_order() {
        // Halving the links divides the error of an interpolant of degree k
        // by 2^k; the length along a polyline agrees with that of the curve to
        // second order, which bounds the gain.
        let error = |links: usize, order: usize| {
            let points: Vec<f64> = (0..=links).map(|i| i as f64 / links as f64).collect();
            let energies: Array1<f64> = points.iter().copied().collect();
            let path = cubic(&points);
            let tangents = nonoscillatory_tangents(path.view(), energies.view(), order).unwrap();
            let middle = links / 2;
            let x = points[middle];
            let exact = array![1.0, 2.0 * x - 0.9 * x * x];
            let exact = &exact / norm(exact.view());
            norm((&tangents.row(middle) - &exact).view())
        };
        let ratio = |order| error(20, order) / error(40, order);
        assert!((ratio(1) - 2.0).abs() < 0.1, "{}", ratio(1));
        assert!((ratio(2) - 4.0).abs() < 0.4, "{}", ratio(2));
        assert!(error(40, 3) < 0.5 * error(40, 2));
    }

    #[test]
    fn the_stencil_does_not_cross_a_corner() {
        // Two straight pieces that meet at image 4. Away from the corner's own
        // links every polynomial stays on one piece.
        let path = Array2::from_shape_fn((9, 2), |(i, c)| {
            if c == 0 {
                i.min(4) as f64
            } else {
                i.saturating_sub(4) as f64
            }
        });
        let energies = Array1::from_iter((0..9).map(f64::from));
        let tangents = nonoscillatory_tangents(path.view(), energies.view(), 3).unwrap();
        for j in 0..9 {
            let expected = if j < 4 { [1.0, 0.0] } else { [0.0, 1.0] };
            for c in 0..2 {
                assert!((tangents[(j, c)] - expected[c]).abs() < 1e-15, "image {j}");
            }
        }
    }

    #[test]
    fn reading_the_path_backwards_reverses_the_tangents() {
        let path = cubic(&[-1.0, -0.7, -0.1, 0.2, 0.9, 1.1, 1.6]);
        let energies = array![0.0, 0.4, 1.3, 1.1, 1.5, 0.7, 0.2];
        let reversed = |array: &Array2<f64>| array.slice(ndarray::s![..;-1, ..]).to_owned();
        for order in 1..5 {
            let forward = nonoscillatory_tangents(path.view(), energies.view(), order).unwrap();
            let backward = nonoscillatory_tangents(
                reversed(&path).view(),
                energies.slice(ndarray::s![..;-1]),
                order,
            )
            .unwrap();
            let sum = &forward + &reversed(&backward);
            assert!(sum.iter().all(|v| v.abs() < 1e-14), "order {order}: {sum}");
        }
    }

    #[test]
    fn tangents_refuse_what_has_none() {
        let path = array![[0.0], [1.0], [1.0]];
        let energies = array![0.0, 1.0, 2.0];
        assert!(nonoscillatory_tangents(path.view(), energies.view(), 2).is_err());
        let path = array![[0.0], [1.0], [2.0]];
        assert!(nonoscillatory_tangents(path.view(), energies.view(), 0).is_err());
        assert!(nonoscillatory_tangents(path.view(), array![0.0, 1.0].view(), 2).is_err());
        assert!(bisector(&array![1.0, 0.0], &array![-1.0, 0.0]).is_err());
    }

    #[test]
    fn averaging_keeps_directions_and_evens_sizes() {
        let force = array![
            [9.0, 9.0],
            [3.0, 4.0],
            [0.0, 0.0],
            [0.0, -1.0],
            [2.0, 0.0],
            [9.0, 9.0]
        ];
        let averaged = average_sizes(&force);
        // The interior sizes are 5, 0, 1 and 2; an image without a force gets
        // none.
        let expected = [
            array![1.5, 2.0],
            array![0.0, 0.0],
            array![0.0, -1.0],
            array![1.5, 0.0],
        ];
        for (j, expected) in (1..5).zip(&expected) {
            let difference = &averaged.row(j) - expected;
            assert!(difference.iter().all(|v| v.abs() < 1e-15), "image {j}");
        }
        let even = average_sizes(&Array2::ones((6, 2)));
        assert!(even.iter().all(|v| (v - 1.0).abs() < 1e-15));
    }
}
