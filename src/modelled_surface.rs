//! A surface with the curvature of a model that learns its values.
//!
//! The searches for a stationary path need a Hessian at every node for each
//! step, but only to propose it. A [`ModelledSurface`] gives them the Hessians
//! of a [`LearnedSurface`] and hands the model everything that was measured
//! before it is asked. [`optimize_arc`](crate::optimize_arc),
//! [`optimize_ring`](crate::optimize_ring) and
//! [`optimize_ring_amplitude`](crate::optimize_ring_amplitude) then converge on
//! the forces of the surface without a second derivative of it.
//! [`optimize_learned_arc`](crate::optimize_learned_arc) and
//! [`optimize_learned_ring`](crate::optimize_learned_ring) go further and look
//! for the whole path on the model before they measure it.
//!
//! # Examples
//!
//! ```
//! use std::sync::Mutex;
//!
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
//! use rginstanton::{
//!     LearnedSurface, ModelledSurface, PathSurface, PointSurface, ReferenceDiscretization,
//!     RingAction, RingClosure, RingSearchOptions, SaddleError, optimize_ring,
//! };
//!
//! /// `q^2 (1 - q) / 2`, without a Hessian.
//! struct Cubic;
//! impl PointSurface for Cubic {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let q = q[0];
//!         Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
//!     }
//! }
//!
//! /// The slopes it was told, and straight lines between them.
//! #[derive(Default)]
//! struct Table(Mutex<Vec<(f64, f64)>>);
//! impl PointSurface for Table {
//!     fn eval(&self, _: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         unreachable!("a search on the surface takes only Hessians from the model")
//!     }
//! }
//! impl LearnedSurface for Table {
//!     fn learn(
//!         &self,
//!         points: ArrayView2<f64>,
//!         values: &[(f64, Array1<f64>)],
//!         _: ArrayView2<f64>,
//!     ) -> Result<(), SaddleError> {
//!         let mut table = self.0.lock().unwrap();
//!         table.extend(points.iter().zip(values).map(|(q, (_, g))| (*q, g[0])));
//!         table.sort_by(|a, b| a.0.total_cmp(&b.0));
//!         Ok(())
//!     }
//! }
//! impl PathSurface for Table {
//!     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
//!         let table = self.0.lock().unwrap();
//!         let slope = |q: f64| {
//!             let right = table.partition_point(|entry| entry.0 <= q).clamp(1, table.len() - 1);
//!             let (a, b) = (table[right - 1], table[right]);
//!             array![[(b.1 - a.1) / (b.0 - a.0)]]
//!         };
//!         Ok(q.iter().map(|q| slope(*q)).collect())
//!     }
//! }
//!
//! let free = array![[0.0]];
//! let kind = ReferenceDiscretization::default();
//! let ring = RingAction::new(free.view(), kind, 30.0, 100, RingClosure::Reflected)?;
//! let start: Vec<_> = (0..100)
//!     .map(|j| array![(0.55 * ring.step() * (j as f64 + 0.5)).cosh().powi(-2)])
//!     .collect();
//! let table = Table::default();
//! let surface = ModelledSurface::new(&Cubic, &table);
//! let found = optimize_ring(&ring, &start, None, &surface, &RingSearchOptions::default(), |_| ())?;
//! assert!(found.converged());
//! let error = found.state.evaluation.action - 8.0 / 15.0;
//! assert!((error / (ring.step().powi(2) / 63.0) + 1.0).abs() < 0.01);
//! # Ok::<(), SaddleError>(())
//! ```

use std::sync::{Mutex, MutexGuard, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::PointSurface;
use crate::error::SaddleError;
use crate::learned_surface::{LearnedSurface, same_point};
use crate::path_search::{PathSurface, stacked};

/// Distance below which two points tell a model the same.
const RESOLUTION: f64 = 1e-3;

/// A surface whose search Hessians are those of a model that learns from it.
///
/// Energies, gradients and Hessian-vector products are those of the surface. A
/// point that was measured before is not measured again.
///
/// Before the model gives Hessians it learns the values at the points it is
/// asked for, and every other measured point that is farther than a resolution
/// from what it has. The rest are the probes of differences along a direction,
/// next to a node each, which would make the data of the model nearly linearly
/// dependent.
#[derive(Debug)]
pub struct ModelledSurface<'a, S: ?Sized, M: ?Sized> {
    surface: &'a S,
    model: &'a M,
    resolution: f64,
    memory: Mutex<Memory>,
}

/// Everything that was measured, one entry per point.
#[derive(Debug, Default)]
struct Memory {
    points: Vec<Array1<f64>>,
    values: Vec<(f64, Array1<f64>)>,
    lessons: Vec<Lesson>,
    /// The points for which the model learned last.
    focus: Option<Array2<f64>>,
    evaluations: usize,
    batches: usize,
    fits: usize,
}

/// What became of a measured point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lesson {
    Waiting,
    Learned,
    /// The model has a point next to it.
    PassedOver,
}

impl Memory {
    fn find(&self, point: ArrayView1<'_, f64>) -> Option<usize> {
        self.points
            .iter()
            .position(|other| same_point(other.view(), point))
    }

    fn push(&mut self, point: Array1<f64>, value: (f64, Array1<f64>)) {
        self.points.push(point);
        self.values.push(value);
        self.lessons.push(Lesson::Waiting);
    }
}

fn is_finite((energy, gradient): &(f64, Array1<f64>)) -> bool {
    energy.is_finite() && gradient.iter().all(|v| v.is_finite())
}

/// Whether no component of two points differs by more than `distance`.
fn is_near(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, distance: f64) -> bool {
    a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= distance)
}

impl<'a, S: ?Sized, M: ?Sized> ModelledSurface<'a, S, M> {
    /// The resolution is `1e-3` in the coordinates of the surface.
    pub fn new(surface: &'a S, model: &'a M) -> Self {
        Self {
            surface,
            model,
            resolution: RESOLUTION,
            memory: Mutex::default(),
        }
    }

    /// Largest difference of a component between two points that are one to
    /// the model.
    pub fn with_resolution(mut self, resolution: f64) -> Result<Self, SaddleError> {
        if !(resolution >= 0.0 && resolution.is_finite()) {
            return Err(SaddleError::Invalid(
                "the resolution of a modelled surface must be a distance".into(),
            ));
        }
        self.resolution = resolution;
        Ok(self)
    }

    /// Take values that were measured before, as those of a checkpoint. They
    /// are neither measured again nor counted.
    pub fn remember(
        &self,
        points: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
    ) -> Result<(), SaddleError> {
        if values.len() != points.nrows() || values.iter().any(|(_, g)| g.len() != points.ncols()) {
            return Err(SaddleError::Shape(format!(
                "{} values for {} remembered points of {} coordinates",
                values.len(),
                points.nrows(),
                points.ncols()
            )));
        }
        if !values.iter().all(is_finite) || points.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("remembered values of a surface"));
        }
        let mut memory = self.memory();
        for (point, value) in points.rows().into_iter().zip(values) {
            if memory.find(point).is_none() {
                memory.push(point.to_owned(), value.clone());
            }
        }
        Ok(())
    }

    /// Every measured or remembered point with its energy and gradient, for a
    /// checkpoint.
    pub fn measured(&self) -> (Array2<f64>, Vec<(f64, Array1<f64>)>) {
        let memory = self.memory();
        (stacked(&memory.points), memory.values.clone())
    }

    /// Points at which the surface was evaluated.
    pub fn evaluations(&self) -> usize {
        self.memory().evaluations
    }

    /// Batches in which they were evaluated.
    pub fn batches(&self) -> usize {
        self.memory().batches
    }

    /// Times the model learned.
    pub fn fits(&self) -> usize {
        self.memory().fits
    }

    pub fn surface(&self) -> &'a S {
        self.surface
    }

    pub fn model(&self) -> &'a M {
        self.model
    }

    fn memory(&self) -> MutexGuard<'_, Memory> {
        self.memory.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<S: ?Sized, M: LearnedSurface + ?Sized> ModelledSurface<'_, S, M> {
    /// Let the model learn before it is asked about the rows of `focus`.
    pub(crate) fn teach(&self, focus: ArrayView2<'_, f64>) -> Result<(), SaddleError> {
        let mut memory = self.memory();
        let (mut taught, mut others) = (Vec::new(), Vec::new());
        for (row, lesson) in memory.lessons.iter().enumerate() {
            if *lesson == Lesson::Waiting {
                let point = memory.points[row].view();
                if focus.rows().into_iter().any(|f| same_point(f, point)) {
                    taught.push(row);
                } else {
                    others.push(row);
                }
            }
        }
        for row in others {
            let point = memory.points[row].view();
            let near = |other: usize| is_near(memory.points[other].view(), point, self.resolution);
            let known = (0..memory.points.len())
                .any(|other| memory.lessons[other] == Lesson::Learned && near(other))
                || taught.iter().any(|&other| near(other));
            if known {
                memory.lessons[row] = Lesson::PassedOver;
            } else {
                taught.push(row);
            }
        }
        // A model that forgets what is far away has to learn for new points
        // even when nothing was measured.
        let moved = memory.focus.as_ref().is_none_or(|last| {
            focus.rows().into_iter().any(|point| {
                !last
                    .rows()
                    .into_iter()
                    .any(|other| is_near(other, point, self.resolution))
            })
        });
        if taught.is_empty() && !moved {
            return Ok(());
        }
        let mut points = Array2::zeros((taught.len(), focus.ncols()));
        for (mut line, &row) in points.rows_mut().into_iter().zip(&taught) {
            line.assign(&memory.points[row]);
        }
        let values: Vec<_> = taught
            .iter()
            .map(|&row| memory.values[row].clone())
            .collect();
        self.model.learn(points.view(), &values, focus)?;
        for row in taught {
            memory.lessons[row] = Lesson::Learned;
        }
        memory.focus = Some(focus.to_owned());
        memory.fits += 1;
        Ok(())
    }
}

/// Where the value of a requested point comes from.
enum Source {
    Memory(usize),
    Batch(usize),
}

impl<S, M> PointSurface for ModelledSurface<'_, S, M>
where
    S: PointSurface + ?Sized,
    M: Sync + ?Sized,
{
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut values = self.eval_batch(x.insert_axis(Axis(0)))?;
        values.pop().ok_or_else(|| {
            SaddleError::Surface("batch evaluation returned no value for one point".into())
        })
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        let mut new: Vec<usize> = Vec::new();
        let sources: Vec<Source> = {
            let memory = self.memory();
            let source = |(row, point)| match memory.find(point) {
                Some(index) => Source::Memory(index),
                None => {
                    let first = new
                        .iter()
                        .position(|&other| same_point(points.row(other), point));
                    Source::Batch(first.unwrap_or_else(|| {
                        new.push(row);
                        new.len() - 1
                    }))
                }
            };
            points.rows().into_iter().enumerate().map(source).collect()
        };
        let batch = if new.is_empty() {
            Vec::new()
        } else {
            self.surface
                .eval_batch(points.select(Axis(0), &new).view())?
        };
        if batch.len() != new.len() || batch.iter().any(|(_, g)| g.len() != points.ncols()) {
            return Err(SaddleError::Shape(format!(
                "a surface returns {} values for {} points of {} coordinates",
                batch.len(),
                new.len(),
                points.ncols()
            )));
        }
        let mut memory = self.memory();
        memory.evaluations += new.len();
        memory.batches += usize::from(!new.is_empty());
        for (&row, value) in new.iter().zip(&batch) {
            if is_finite(value) {
                memory.push(points.row(row).to_owned(), value.clone());
            }
        }
        Ok(sources
            .into_iter()
            .map(|source| match source {
                Source::Memory(index) => memory.values[index].clone(),
                Source::Batch(index) => batch[index].clone(),
            })
            .collect())
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        self.surface.hessian_vector(x, v)
    }

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.surface.excluded_modes(x)
    }
}

impl<S, M> PathSurface for ModelledSurface<'_, S, M>
where
    S: PointSurface + ?Sized,
    M: LearnedSurface + PathSurface + ?Sized,
{
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.teach(points)?;
        self.model.search_hessians(points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `q^4 / 4` along every coordinate, one row counted per evaluation.
    #[derive(Default)]
    struct Quartic {
        rows: Mutex<Vec<usize>>,
    }

    impl PointSurface for Quartic {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((
                x.iter().map(|x| 0.25 * x.powi(4)).sum(),
                x.mapv(|x| x * x * x),
            ))
        }

        fn eval_batch(&self, x: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
            self.rows.lock().unwrap().push(x.nrows());
            x.rows().into_iter().map(|x| self.eval(x)).collect()
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(&x * &x * 3.0 * v))
        }

        fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
            Ok(Array2::ones((1, x.len())))
        }
    }

    /// Every lesson: the points and how many were asked for.
    #[derive(Default)]
    struct Pupil {
        lessons: Mutex<Vec<(Vec<f64>, usize)>>,
    }

    impl PointSurface for Pupil {
        fn eval(&self, _: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Err(SaddleError::Surface("the model was evaluated".into()))
        }
    }

    impl LearnedSurface for Pupil {
        fn learn(
            &self,
            points: ArrayView2<'_, f64>,
            values: &[(f64, Array1<f64>)],
            focus: ArrayView2<'_, f64>,
        ) -> Result<(), SaddleError> {
            for (point, (energy, gradient)) in points.rows().into_iter().zip(values) {
                assert_eq!(
                    Quartic::default().eval(point).unwrap(),
                    (*energy, gradient.clone())
                );
            }
            let points = points.iter().copied().collect();
            self.lessons.lock().unwrap().push((points, focus.nrows()));
            Ok(())
        }
    }

    impl PathSurface for Pupil {
        fn search_hessians(&self, x: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(vec![array![[7.0]]; x.nrows()])
        }
    }

    #[test]
    fn a_point_is_measured_once() {
        let (quartic, pupil) = (Quartic::default(), Pupil::default());
        let surface = ModelledSurface::new(&quartic, &pupil);
        let values = surface
            .eval_batch(array![[1.0], [2.0], [1.0], [3.0]].view())
            .unwrap();
        assert_eq!(values[0], values[2]);
        assert_eq!(values[3], (81.0 / 4.0, array![27.0]));
        let again = surface.eval_batch(array![[3.0], [4.0]].view()).unwrap();
        assert_eq!(again[0], values[3]);
        assert_eq!(surface.eval(array![2.0].view()).unwrap(), values[1]);
        assert_eq!(*quartic.rows.lock().unwrap(), [3, 1]);
        assert_eq!((surface.evaluations(), surface.batches()), (4, 2));
        let (points, values) = surface.measured();
        assert_eq!(points, array![[1.0], [2.0], [3.0], [4.0]]);
        // A checkpoint is as good as the measurement.
        let resumed = ModelledSurface::new(&quartic, &pupil);
        resumed.remember(points.view(), &values).unwrap();
        resumed.remember(points.view(), &values).unwrap();
        assert_eq!(resumed.eval(array![4.0].view()).unwrap(), values[3]);
        assert_eq!((resumed.evaluations(), resumed.batches()), (0, 0));
        assert_eq!(resumed.measured().0, points);
        // The rest is the surface.
        let (x, v) = (array![2.0], array![0.5]);
        let product = surface.hessian_vector(x.view(), v.view()).unwrap();
        assert_eq!(product, Some(array![6.0]));
        assert_eq!(surface.excluded_modes(x.view()).unwrap(), array![[1.0]]);
    }

    #[test]
    fn the_model_learns_the_path_but_not_the_probes_beside_it() {
        let (quartic, pupil) = (Quartic::default(), Pupil::default());
        let surface = ModelledSurface::new(&quartic, &pupil);
        let path = array![[0.0], [1.0]];
        surface.eval_batch(path.view()).unwrap();
        // Differences along the path, a pair for each node.
        let probes = array![[1e-4], [-1e-4], [1.0001], [0.9999]];
        surface.eval_batch(probes.view()).unwrap();
        let lessons = || pupil.lessons.lock().unwrap().clone();
        let hessians = surface.search_hessians(path.view()).unwrap();
        assert_eq!(hessians, [array![[7.0]], array![[7.0]]]);
        assert_eq!(lessons(), [(vec![0.0, 1.0], 2)]);
        // The curvature at the probes is asked of the same model.
        surface.search_hessians(probes.view()).unwrap();
        assert_eq!(surface.fits(), 1);
        // The next path is learned however close it is, and so is a point that
        // was measured aside.
        let next = array![[1e-5], [1.00001]];
        surface.eval_batch(next.view()).unwrap();
        surface.eval_batch(array![[0.5], [0.5002]].view()).unwrap();
        surface.search_hessians(next.view()).unwrap();
        assert_eq!(lessons()[1], (vec![1e-5, 1.00001, 0.5], 2));
        // Other points, and nothing measured: the model may have forgotten
        // what is close to them.
        surface.search_hessians(array![[0.6]].view()).unwrap();
        assert_eq!(lessons()[2], (vec![], 1));
        surface.search_hessians(array![[0.6]].view()).unwrap();
        assert_eq!(surface.fits(), 3);
    }

    #[test]
    fn unusable_values_are_refused_or_left_out() {
        /// No value at zero, and one too few for a batch of three.
        struct Broken;
        impl PointSurface for Broken {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                Ok((x[0].recip(), x.to_owned()))
            }
            fn eval_batch(
                &self,
                x: ArrayView2<f64>,
            ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
                let rows = if x.nrows() == 3 { 2 } else { x.nrows() };
                x.rows()
                    .into_iter()
                    .take(rows)
                    .map(|x| self.eval(x))
                    .collect()
            }
        }
        let pupil = Pupil::default();
        let surface = ModelledSurface::new(&Broken, &pupil);
        let values = surface.eval_batch(array![[0.0], [1.0]].view()).unwrap();
        assert_eq!(values[0].0, f64::INFINITY);
        assert_eq!(surface.measured().0, array![[1.0]]);
        let short = surface.eval_batch(array![[2.0], [3.0], [4.0]].view());
        assert!(matches!(short, Err(SaddleError::Shape(_))));
        for (points, value) in [
            (array![[1.0], [2.0]], (0.0, array![0.0])),
            (array![[1.0]], (0.0, array![0.0, 0.0])),
            (array![[1.0]], (f64::NAN, array![0.0])),
            (array![[f64::INFINITY]], (0.0, array![0.0])),
        ] {
            assert!(surface.remember(points.view(), &[value]).is_err());
        }
        for resolution in [-1.0, f64::NAN, f64::INFINITY] {
            let surface = ModelledSurface::new(&Broken, &pupil);
            assert!(surface.with_resolution(resolution).is_err());
        }
    }
}
