//! What a search for a stationary path needs besides its action.
//!
//! A search moves the nodes of a path on the planes of its
//! [`PathConstraints`] until the forces of a [`PathSurface`] vanish along it.
//! [`optimize_arc`](crate::optimize_arc) and
//! [`optimize_ring`](crate::optimize_ring) are such searches.

use ndarray::{Array1, Array2, ArrayView2, Axis, s};

use crate::PointSurface;
use crate::checked;
use crate::error::SaddleError;
use crate::gaussian_segment::{exceeds, frobenius, symmetric_part};
use crate::harmonic_reference::PotentialEvaluation;

/// A surface that has a Hessian for every point of a path.
///
/// The searches take it in the coordinates of their action: mass-weighted and
/// relative to the centre of the well, with energies above its bottom.
/// [`WeightedSurface`](crate::WeightedSurface) brings a surface of Cartesian
/// points there.
pub trait PathSurface: PointSurface {
    /// A Hessian for each row of `points`, used to propose steps. It may be
    /// that of a model; the search converges on the values of the surface
    /// whatever it is. The search takes the symmetric part and refuses a
    /// Hessian of which the rest is more than rounding error.
    fn search_hessians(&self, points: ArrayView2<'_, f64>)
    -> Result<Vec<Array2<f64>>, SaddleError>;
}

/// A converged search goes on as long as a step leaves less than this part of
/// the force or of the step after it. Noise in the forces ends that. A step cut
/// to the longest step of the search has to gain its share of the rest.
const SETTLING: f64 = 0.9;

/// Most of these steps, without those that were cut.
const SETTLING_STEPS: usize = 8;

/// Longest such step that is left out, over the extent of the path.
pub(crate) const SETTLED: f64 = 1e-6;

/// Linear conditions `N^T q = target` on the nodes of a path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathConstraints {
    normals: Array2<f64>,
    target: Array1<f64>,
}

impl PathConstraints {
    /// `normals` has one column per condition over all coordinates, node by
    /// node, orthonormal to `1e-10`.
    pub fn new(normals: Array2<f64>, target: Array1<f64>) -> Result<Self, SaddleError> {
        let count = normals.ncols();
        if count == 0 || count > normals.nrows() || target.len() != count {
            return Err(SaddleError::Shape(format!(
                "{} targets for {count} constraints on {} coordinates",
                target.len(),
                normals.nrows()
            )));
        }
        if normals.iter().chain(&target).any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("path constraints"));
        }
        let defect = normals.t().dot(&normals) - Array2::<f64>::eye(count);
        if exceeds(frobenius(defect.view()), 1e-10) {
            return Err(SaddleError::Invalid(
                "path constraints must be jointly orthonormal".into(),
            ));
        }
        Ok(Self { normals, target })
    }

    /// No condition on `total` coordinates.
    pub(crate) fn none(total: usize) -> Self {
        Self {
            normals: Array2::zeros((total, 0)),
            target: Array1::zeros(0),
        }
    }

    pub fn normals(&self) -> &Array2<f64> {
        &self.normals
    }

    /// The normals when there is a condition.
    pub(crate) fn planes(&self) -> Option<ArrayView2<'_, f64>> {
        (self.normals.ncols() > 0).then(|| self.normals.view())
    }

    /// The condition `column` alone.
    pub(crate) fn only(&self, column: usize) -> Self {
        Self {
            normals: self.normals.slice(s![.., column..=column]).to_owned(),
            target: self.target.slice(s![column..=column]).to_owned(),
        }
    }

    /// All conditions but `column`.
    pub(crate) fn without(&self, column: usize) -> Self {
        let others: Vec<_> = (0..self.target.len()).filter(|i| *i != column).collect();
        Self {
            normals: self.normals.select(Axis(1), &others),
            target: self.target.select(Axis(0), &others),
        }
    }

    pub(crate) fn set_target(&mut self, column: usize, target: f64) {
        self.target[column] = target;
    }

    pub fn target(&self) -> &Array1<f64> {
        &self.target
    }

    /// `N^T v`: the components of nodal vectors along the normals. For the
    /// gradient of an action these are the forces that hold the path on its
    /// planes.
    pub fn components(&self, v: &[Array1<f64>]) -> Array1<f64> {
        self.normals.t().dot(&flat(v))
    }

    /// `target - N^T q`: what a step still has to correct.
    pub fn defect(&self, q: &[Array1<f64>]) -> Array1<f64> {
        &self.target - &self.components(q)
    }

    /// Move `q` onto the planes along their normals.
    pub fn enforce(&self, q: &mut [Array1<f64>]) {
        let shifts = blocks(&self.normals.dot(&self.defect(q)), q.len());
        for (point, shift) in q.iter_mut().zip(&shifts) {
            *point += shift;
        }
    }

    /// The point of the planes closest to the origin, node by node.
    pub(crate) fn origin(&self, nodes: usize) -> Vec<Array1<f64>> {
        blocks(&self.normals.dot(&self.target), nodes)
    }

    /// `v` without its components along the normals.
    pub(crate) fn tangent(&self, v: &[Array1<f64>]) -> Vec<Array1<f64>> {
        let along = self.normals.dot(&self.components(v));
        blocks(&(flat(v) - along), v.len())
    }
}

/// Work done by a search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PathSearchCounts {
    /// Points at which the surface was evaluated.
    pub evaluations: usize,
    /// Batches in which they were evaluated.
    pub batches: usize,
    pub search_hessians: usize,
    /// Hessian-vector products of the surface, analytic or not.
    pub hessian_actions: usize,
    /// Accepted steps.
    pub steps: usize,
}

impl PathSearchCounts {
    pub(crate) fn add(&mut self, other: &Self) {
        self.evaluations += other.evaluations;
        self.batches += other.batches;
        self.search_hessians += other.search_hessians;
        self.hessian_actions += other.hessian_actions;
        self.steps += other.steps;
    }
}

/// Why a search ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathSearchStatus {
    Converged,
    IterationLimit,
    /// The path is stationary on the planes of its constraints, and they hold
    /// it against a force above the tolerance.
    Held,
    /// No fraction of the last step lowered the residuals.
    NoDescent,
    /// The path reached the largest displacement it was allowed.
    TrustBoundary,
    /// The equations of a step could not be solved.
    Unresolved(String),
}

/// A search that goes from one accepted path to the next.
pub(crate) trait Stepper {
    /// An accepted path with all that is known about it.
    type State;

    /// Whether the search ends at `state`, and how.
    fn outcome(&self, state: &Self::State) -> Option<PathSearchStatus>;

    /// The next accepted state, or why there is none.
    fn advance(
        &mut self,
        state: &Self::State,
    ) -> Result<Result<Self::State, PathSearchStatus>, SaddleError>;

    /// Take at most `limit` steps from `state`; `observe` sees it and every
    /// accepted one.
    fn run(
        &mut self,
        mut state: Self::State,
        limit: usize,
        mut observe: impl FnMut(&Self::State),
    ) -> Result<(Self::State, PathSearchStatus), SaddleError> {
        observe(&state);
        let mut status = self.outcome(&state);
        for _ in 0..limit {
            if status.is_some() {
                break;
            }
            match self.advance(&state)? {
                Ok(next) => {
                    state = next;
                    observe(&state);
                    status = self.outcome(&state);
                }
                Err(reason) => status = Some(reason),
            }
        }
        Ok((state, status.unwrap_or(PathSearchStatus::IterationLimit)))
    }
}

/// A search that can go on from the path on which it has converged until only the
/// noise of the forces is left.
///
/// A force that the tolerance accepts leaves a soft vibration, such as the bend
/// of a nearly straight molecule, far from its minimum, and a rate takes the
/// Hessian there. The length of the next step tells that, and the force does
/// not.
pub(crate) trait Settles: Stepper {
    /// A Newton step.
    type Step;

    fn path(state: &Self::State) -> &[Array1<f64>];

    fn displacement(step: &Self::Step) -> &[Array1<f64>];

    /// Take the search Hessians along the path of `state`.
    fn look_along(&mut self, state: &mut Self::State) -> Result<(), SaddleError>;

    /// Take back the last look, at a path that is refused.
    fn look_back(&mut self) {}

    /// The step from `state` to the zero of the gradient for the search Hessians
    /// at hand, or none where the path has a free direction.
    fn step_from(&self, state: &Self::State) -> Result<Option<Self::Step>, SaddleError>;

    /// The fraction of a step that keeps it within the limits of the search.
    fn admitted(&self, state: &Self::State, step: &Self::Step) -> f64;

    /// The state after `scale` times a step.
    fn trial(
        &mut self,
        state: &Self::State,
        step: &Self::Step,
        scale: f64,
    ) -> Result<Self::State, SaddleError>;

    /// The force that is left at `state`, on the scale of `reference`.
    fn residual(&self, state: &Self::State, reference: &Self::State) -> f64;

    fn accept(&mut self, state: Self::State) -> Self::State;

    /// Go on from the converged `state`. `known` says that the search Hessians
    /// at hand are those of the last step to it; they tell whether to go on.
    /// Returns whether it has looked at new ones.
    fn settle(
        &mut self,
        mut state: Self::State,
        known: bool,
        limit: usize,
        observe: &mut impl FnMut(&Self::State),
    ) -> Result<(Self::State, bool), SaddleError> {
        let least = SETTLED * extent(Self::path(&state));
        let far = |step: &Self::Step| largest_norm(Self::displacement(step)) > least;
        if known && !self.step_from(&state)?.as_ref().is_some_and(far) {
            return Ok((state, false));
        }
        self.look_along(&mut state)?;
        let mut step = self.step_from(&state)?;
        let mut whole = 0;
        for _ in 0..limit.max(SETTLING_STEPS) {
            let Some(own) = step.filter(far) else { break };
            let share = self.admitted(&state, &own);
            let mut next = self.trial(&state, &own, share)?;
            self.look_along(&mut next)?;
            let Some(further) = self.step_from(&next)? else {
                self.look_back();
                break;
            };
            let length = |step: &Self::Step| norm(&flat(Self::displacement(step)));
            let left = [
                length(&further) / length(&own),
                self.residual(&next, &state) / self.residual(&state, &state),
            ];
            let left = left[0].min(left[1]);
            if !(left < 1.0 && self.outcome(&next) == Some(PathSearchStatus::Converged)) {
                self.look_back();
                break;
            }
            state = self.accept(next);
            observe(&state);
            whole += usize::from(share == 1.0);
            if left > 1.0 - (1.0 - SETTLING) * share || whole == SETTLING_STEPS {
                break;
            }
            step = Some(further);
        }
        Ok((state, true))
    }
}

/// Longest distance of a node from the first one.
pub(crate) fn extent(path: &[Array1<f64>]) -> f64 {
    path.iter()
        .map(|node| norm(&(node - &path[0])))
        .fold(0.0, f64::max)
}

/// How the Hessians along a path change when it moves a little.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bend {
    /// The displacement of every node.
    pub(crate) way: Vec<Array1<f64>>,
    /// The change of the Hessian there.
    pub(crate) turns: Vec<Array2<f64>>,
}

/// The largest distance between corresponding points.
pub(crate) fn separation(a: &[Array1<f64>], b: &[Array1<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| norm(&(a - b)))
        .fold(0.0, f64::max)
}

/// `centre + fraction (path - centre)`.
pub(crate) fn contracted(
    centre: &[Array1<f64>],
    path: &[Array1<f64>],
    fraction: f64,
) -> Vec<Array1<f64>> {
    centre
        .iter()
        .zip(path)
        .map(|(centre, point)| centre + &((point - centre) * fraction))
        .collect()
}

/// The paths of which no node is farther than `radius` from `centre`.
#[derive(Debug, Clone)]
pub(crate) struct TrustRegion {
    pub(crate) centre: Vec<Array1<f64>>,
    pub(crate) radius: f64,
}

impl TrustRegion {
    /// `path`, or the last point of the straight way to it in the region.
    pub(crate) fn admit(&self, path: Vec<Array1<f64>>) -> Vec<Array1<f64>> {
        let distance = separation(&path, &self.centre);
        if distance > self.radius {
            contracted(&self.centre, &path, self.radius / distance)
        } else {
            path
        }
    }

    /// Whether a node of `path` has reached the boundary.
    pub(crate) fn bounds(&self, path: &[Array1<f64>]) -> bool {
        separation(path, &self.centre) >= self.radius * (1.0 - 64.0 * f64::EPSILON)
    }
}

/// Whether an action changed by what a model of it foretold, to one half of
/// that. A change within the rounding error of `action` tells nothing.
pub(crate) fn agrees(change: f64, foretold: f64, action: f64) -> bool {
    let roundoff = 128.0 * f64::EPSILON * action.abs();
    foretold.abs() > roundoff && (change - foretold).abs() <= 0.5 * foretold.abs()
}

/// What the action of a model leaves out, to first order around one path.
///
/// Action and gradient with it are the measured ones at that path, so the
/// model proposes no step from a stationary path, whatever its noise. This is
/// the consistency that lets a search on models converge (Alexandrov, Dennis,
/// Lewis and Torczon, Struct. Optim. 15, 16 (1998), doi:10.1007/BF01197433).
#[derive(Debug, Clone)]
pub(crate) struct ActionError {
    path: Vec<Array1<f64>>,
    action: f64,
    gradient: Vec<Array1<f64>>,
}

impl ActionError {
    /// Action and gradient at `path`, measured and of the model.
    pub(crate) fn between(
        path: &[Array1<f64>],
        measured: (f64, &[Array1<f64>]),
        modelled: (f64, &[Array1<f64>]),
    ) -> Self {
        Self {
            path: path.to_vec(),
            action: measured.0 - modelled.0,
            gradient: measured
                .1
                .iter()
                .zip(modelled.1)
                .map(|(measured, modelled)| measured - modelled)
                .collect(),
        }
    }

    /// Add it to the action and the gradient of the model at `path`. The
    /// action has `copies` of every node, the gradient is that of one.
    pub(crate) fn correct(
        &self,
        path: &[Array1<f64>],
        copies: f64,
        (action, gradient): (&mut f64, &mut [Array1<f64>]),
    ) {
        let along: f64 = self
            .gradient
            .iter()
            .zip(path.iter().zip(&self.path))
            .map(|(error, (point, centre))| error.dot(&(point - centre)))
            .sum();
        *action += self.action + copies * along;
        for (own, error) in gradient.iter_mut().zip(&self.gradient) {
            *own += error;
        }
    }
}

/// The coordinates of all nodes in one vector.
pub(crate) fn flat(q: &[Array1<f64>]) -> Array1<f64> {
    q.iter().flatten().copied().collect()
}

/// The inverse of [`flat`].
pub(crate) fn blocks(q: &Array1<f64>, nodes: usize) -> Vec<Array1<f64>> {
    let d = q.len() / nodes;
    (0..nodes)
        .map(|j| q.slice(s![j * d..(j + 1) * d]).to_owned())
        .collect()
}

pub(crate) fn norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

pub(crate) fn root_mean_square(v: &Array1<f64>) -> f64 {
    norm(v) / (v.len() as f64).sqrt()
}

pub(crate) fn largest_norm<'a>(points: impl IntoIterator<Item = &'a Array1<f64>>) -> f64 {
    points.into_iter().map(norm).fold(0.0, f64::max)
}

/// One point per row.
pub(crate) fn stacked(points: &[Array1<f64>]) -> Array2<f64> {
    let columns = points.first().map_or(0, Array1::len);
    let mut out = Array2::zeros((points.len(), columns));
    for (mut row, point) in out.rows_mut().into_iter().zip(points) {
        row.assign(point);
    }
    out
}

/// The surface at every point, with the dimensions checked.
pub(crate) fn evaluate_points<S: PointSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
) -> Result<Vec<PotentialEvaluation>, SaddleError> {
    let values = checked::eval_batch(surface, stacked(points).view())?;
    if values
        .iter()
        .any(|(energy, gradient)| !energy.is_finite() || gradient.iter().any(|v| !v.is_finite()))
    {
        return Err(SaddleError::NonFinite("surface along a path"));
    }
    Ok(values
        .into_iter()
        .map(|(energy, gradient)| PotentialEvaluation { energy, gradient })
        .collect())
}

/// Refuses a step that is too short for a central difference of a gradient
/// between points with these coordinates.
///
/// Rounding moves a displaced point by `ε |q|`, which is an error of `ε |q| / h`
/// in a first difference and of `ε |q|^2 / h^2` in a second one, relative to a
/// curvature that changes over the length `|q|`. The shortest steps allowed,
/// `1e-11 |q|` and `1e-6 |q|` for the largest coordinate `|q|`, keep the
/// errors near 2e-5 and 2e-4.
pub(crate) fn check_difference<'a>(
    coordinates: impl IntoIterator<Item = &'a f64>,
    step: f64,
    order: u32,
) -> Result<(), SaddleError> {
    if !(step > 0.0 && step.is_finite()) {
        return Err(SaddleError::Invalid(format!(
            "the step {step:e} of a Hessian difference must be positive and finite"
        )));
    }
    let largest = coordinates.into_iter().fold(0.0_f64, |a, q| a.max(q.abs()));
    let shortest = largest * if order == 1 { 1e-11 } else { 1e-6 };
    if step < shortest {
        return Err(SaddleError::Invalid(format!(
            "the step {step:e} of a Hessian difference is lost in rounding: coordinates up to {largest:.3e} need at least {shortest:.1e}"
        )));
    }
    Ok(())
}

/// `H(q_j) v_j` of the surface itself at every point: its own products when
/// it has them, else central differences of its gradients in one batch, with
/// the longest displacement `step`.
pub(crate) fn hessian_products<S: PointSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
    directions: &[Array1<f64>],
    step: f64,
    counts: &mut PathSearchCounts,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    counts.hessian_actions += points.len();
    let own = points
        .iter()
        .zip(directions)
        .map(|(q, v)| checked::hessian_vector(surface, q.view(), v.view()))
        .collect::<Result<Option<Vec<_>>, _>>()?;
    let products = match own {
        Some(products) => products,
        None => {
            let longest = largest_norm(directions);
            if longest == 0.0 {
                return Ok(directions.to_vec());
            }
            check_difference(points.iter().flatten(), step, 1)?;
            let scale = step / longest;
            let probes: Vec<_> = points
                .iter()
                .zip(directions)
                .flat_map(|(q, v)| [q + &(v * scale), q - &(v * scale)])
                .collect();
            let measured = evaluate_points(surface, &probes)?;
            counts.evaluations += probes.len();
            counts.batches += 1;
            let (pairs, _) = measured.as_chunks();
            pairs
                .iter()
                .map(|[ahead, behind]| (&ahead.gradient - &behind.gradient) / (2.0 * scale))
                .collect()
        }
    };
    if products.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Hessian-vector products of a path"));
    }
    Ok(products)
}

/// The symmetric part of the search Hessian at every point.
pub(crate) fn hessians_at<S: PathSurface + ?Sized>(
    surface: &S,
    points: &[Array1<f64>],
) -> Result<Vec<Array2<f64>>, SaddleError> {
    let hessians = checked::search_hessians(surface, stacked(points).view())?;
    hessians
        .iter()
        .map(|hessian| symmetric_part(hessian.view(), "search Hessian"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn the_constraint_planes_are_met_and_split_off() {
        // Two orthonormal conditions on four nodes, the first on the ends.
        let mut normals = Array2::zeros((8, 2));
        normals[(0, 0)] = 0.6;
        normals[(6, 0)] = 0.8;
        normals[(3, 1)] = 1.0;
        let planes = PathConstraints::new(normals, array![0.1, 0.15]).unwrap();
        let mut q = vec![
            array![0.2, -0.1],
            array![0.5, 0.1],
            array![0.9, 0.3],
            array![0.1, 0.2],
        ];
        planes.enforce(&mut q);
        assert!(planes.defect(&q).iter().all(|v| v.abs() < 1e-15));
        let origin = planes.origin(4);
        assert!(planes.defect(&origin).iter().all(|v| v.abs() < 1e-15));
        assert!((flat(&origin).dot(&flat(&origin)) - 0.01 - 0.0225).abs() < 1e-15);
        let force = vec![
            array![1.0, -2.0],
            array![0.3, 0.7],
            array![-1.1, 0.4],
            array![2.0, 0.6],
        ];
        let tangent = flat(&planes.tangent(&force));
        let along = planes.normals().t().dot(&tangent);
        assert!(along.iter().all(|v| v.abs() < 1e-14));
        assert!((tangent.dot(&(flat(&force) - &tangent))).abs() < 1e-14);
        for (normals, target) in [
            (Array2::zeros((8, 0)), array![]),
            (Array2::zeros((8, 1)), array![0.0]),
            (Array2::eye(8), array![0.0]),
            (Array2::from_elem((1, 1), f64::NAN), array![0.0]),
        ] {
            assert!(PathConstraints::new(normals, target).is_err());
        }
    }

    /// Each node counts twice in the action, as on a ring that is run back.
    #[test]
    fn a_corrected_action_is_exact_at_its_path_and_belongs_to_its_gradient() {
        let copies = 2.0;
        let model = |q: &[Array1<f64>]| {
            let action = q.iter().map(|q| q[0].powi(3) + q[0] * q[1]).sum::<f64>() * copies;
            let gradient: Vec<_> = q
                .iter()
                .map(|q| array![3.0 * q[0] * q[0] + q[1], q[0]])
                .collect();
            (action, gradient)
        };
        let path = [array![0.2, -0.1], array![0.5, 0.1]];
        let measured = (1.7, [array![0.3, -0.2], array![0.0, 0.4]]);
        let own = model(&path);
        let error = ActionError::between(&path, (measured.0, &measured.1), (own.0, &own.1));
        let corrected = |q: &[Array1<f64>]| {
            let (mut action, mut gradient) = model(q);
            error.correct(q, copies, (&mut action, &mut gradient));
            (action, gradient)
        };
        let here = corrected(&path);
        assert!((here.0 - measured.0).abs() < 1e-15);
        assert!(separation(&here.1, &measured.1) < 1e-15);
        let elsewhere = [array![0.4, 0.3], array![-0.2, 0.6]];
        let gradient = corrected(&elsewhere).1;
        let step = 1e-5;
        for (j, c) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let action = |step: f64| {
                let mut moved = elsewhere.clone();
                moved[j][c] += step;
                corrected(&moved).0
            };
            let slope = (action(step) - action(-step)) / (2.0 * step);
            // The third derivative of the model is 6, twice.
            assert!((slope - copies * gradient[j][c]).abs() < 2.0 * step * step + 1e-10);
        }
    }

    #[test]
    fn a_trust_region_shortens_the_way_and_not_its_direction() {
        let region = TrustRegion {
            centre: vec![array![1.0, 0.0], array![0.0, 0.0]],
            radius: 0.5,
        };
        let near = vec![array![1.3, 0.0], array![0.0, -0.2]];
        assert_eq!(region.admit(near.clone()), near);
        assert!(!region.bounds(&near));
        let far = region.admit(vec![array![1.3, 0.0], array![0.0, -1.0]]);
        assert!(separation(&far, &[array![1.15, 0.0], array![0.0, -0.5]]) < 1e-15);
        assert!(region.bounds(&far));
        let open = TrustRegion {
            radius: f64::INFINITY,
            ..region
        };
        let distant = vec![array![1e9, 0.0], array![0.0, 0.0]];
        assert_eq!(open.admit(distant.clone()), distant);
        assert!(!open.bounds(&distant));
    }

    #[test]
    fn a_change_agrees_within_half_of_what_was_foretold() {
        assert!(agrees(1.4, 1.0, 10.0) && agrees(-0.6, -1.0, 10.0));
        assert!(!agrees(1.6, 1.0, 10.0) && !agrees(0.4, 1.0, 10.0) && !agrees(-1.0, 1.0, 10.0));
        // Below the rounding error of the action nothing is known.
        assert!(!agrees(1e-15, 1e-15, 10.0) && !agrees(f64::NAN, 1.0, 10.0));
        // Agreement scales with the action rather than a unit floor.
        assert!(agrees(1.4e-20, 1.0e-20, 10.0e-20) && !agrees(1e-35, 1e-35, 10.0e-20));
    }

    #[test]
    fn the_symmetric_part_of_a_search_hessian_is_taken() {
        struct Skew(f64);
        impl PointSurface for Skew {
            fn eval(&self, x: ndarray::ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                Ok((0.0, x.to_owned()))
            }
        }
        impl PathSurface for Skew {
            fn search_hessians(&self, _: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
                Ok(vec![array![[2.0, 1.0 + self.0], [1.0 - self.0, 3.0]]])
            }
        }
        let point = [array![0.0, 0.0]];
        let taken = hessians_at(&Skew(1e-8), &point).unwrap();
        assert_eq!(taken, [array![[2.0, 1.0], [1.0, 3.0]]]);
        let refused = hessians_at(&Skew(1e-4), &point);
        assert!(matches!(refused, Err(SaddleError::Invalid(_))));
        let two = [point[0].clone(), point[0].clone()];
        assert!(matches!(
            hessians_at(&Skew(0.0), &two),
            Err(SaddleError::Shape(_))
        ));
    }
}
