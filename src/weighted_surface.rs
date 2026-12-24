//! A Cartesian surface in the coordinates of a path action.
//!
//! The path actions and their searches work in `q = sqrt(m) (x - origin)`,
//! where all masses are one, and measure energies from the bottom of a well.
//! [`WeightedSurface`] shows them a surface of Cartesian points that way.
//!
//! # Examples
//!
//! ```
//! use ndarray::{Array1, ArrayView1, array};
//! use rginstanton::{MassMetric, PointSurface, SaddleError, WeightedSurface};
//!
//! /// A spring of the stiffness 8 around `x = 3`.
//! struct Spring;
//! impl PointSurface for Spring {
//!     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         let d = x[0] - 3.0;
//!         Ok((4.0 * d * d - 0.5, array![8.0 * d]))
//!     }
//! }
//!
//! let metric = MassMetric::coordinates(array![2.0].view(), 1)?;
//! let surface = WeightedSurface::new(&Spring, &metric, array![3.0].view(), -0.5)?;
//! // A mass of 2 swings with the frequency 2: V = 4 q^2 / 2.
//! let (energy, gradient) = surface.eval(array![0.1].view())?;
//! assert!((energy - 2.0 * 0.01).abs() < 1e-15);
//! assert!((gradient[0] - 4.0 * 0.1).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::PointSurface;
use crate::error::SaddleError;
use crate::learned_surface::{LearnedSurface, SurfaceVariance, require_covariance};
use crate::mass_metric::MassMetric;
use crate::path_search::PathSurface;

/// `V(x) - energy` as a function of `q = sqrt(m) (x - origin)`.
pub struct WeightedSurface<'a, S: ?Sized> {
    surface: &'a S,
    origin: Array1<f64>,
    energy: f64,
    roots: Array1<f64>,
}

impl<'a, S: ?Sized> WeightedSurface<'a, S> {
    /// `origin` and `energy` are the bottom of the well, or any other point
    /// from which the coordinates and the energy are counted.
    pub fn new(
        surface: &'a S,
        metric: &MassMetric,
        origin: ArrayView1<'_, f64>,
        energy: f64,
    ) -> Result<Self, SaddleError> {
        if origin.len() != metric.len() {
            return Err(SaddleError::Shape(format!(
                "an origin of {} coordinates for {} masses",
                origin.len(),
                metric.len()
            )));
        }
        if !energy.is_finite() || origin.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("origin of a weighted surface"));
        }
        Ok(Self {
            surface,
            origin: origin.to_owned(),
            energy,
            roots: metric.sqrt_vector(),
        })
    }

    /// The Cartesian point at `q`.
    pub fn point(&self, q: ArrayView1<'_, f64>) -> Array1<f64> {
        &self.origin + &(&q / &self.roots)
    }

    /// The coordinates `q` of a Cartesian point.
    pub fn coordinates(&self, x: ArrayView1<'_, f64>) -> Array1<f64> {
        (&x - &self.origin) * &self.roots
    }

    fn points(&self, q: ArrayView2<'_, f64>) -> Array2<f64> {
        &self.origin + &(&q / &self.roots)
    }

    fn require(&self, coordinates: usize) -> Result<(), SaddleError> {
        let d = self.roots.len();
        if coordinates != d {
            return Err(SaddleError::Shape(format!(
                "{coordinates} coordinates on a surface of {d}"
            )));
        }
        Ok(())
    }

    /// An energy and a gradient of the surface in the coordinates `q`.
    fn weigh(
        &self,
        (energy, gradient): (f64, Array1<f64>),
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        self.require(gradient.len())?;
        Ok((energy - self.energy, gradient / &self.roots))
    }
}

impl<S: PointSurface + ?Sized> PointSurface for WeightedSurface<'_, S> {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.require(q.len())?;
        self.weigh(self.surface.eval(self.point(q).view())?)
    }

    fn eval_batch(&self, q: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.require(q.ncols())?;
        let values = self.surface.eval_batch(self.points(q).view())?;
        values.into_iter().map(|value| self.weigh(value)).collect()
    }

    fn hessian_vector(
        &self,
        q: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        self.require(q.len())?;
        self.require(v.len())?;
        let along = &v / &self.roots;
        let product = self
            .surface
            .hessian_vector(self.point(q).view(), along.view())?;
        product
            .map(|product| {
                self.require(product.len())?;
                Ok(product / &self.roots)
            })
            .transpose()
    }

    fn excluded_modes(&self, q: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.require(q.len())?;
        let modes = self.surface.excluded_modes(self.point(q).view())?;
        self.require(modes.ncols())?;
        Ok(modes * &self.roots)
    }
}

impl<S: PathSurface + ?Sized> PathSurface for WeightedSurface<'_, S> {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.require(q.ncols())?;
        let hessians = self.surface.search_hessians(self.points(q).view())?;
        hessians
            .into_iter()
            .map(|mut hessian| {
                self.require(hessian.nrows())?;
                self.require(hessian.ncols())?;
                for ((i, j), entry) in hessian.indexed_iter_mut() {
                    *entry /= self.roots[i] * self.roots[j];
                }
                Ok(hessian)
            })
            .collect()
    }
}

impl<S: LearnedSurface + ?Sized> LearnedSurface for WeightedSurface<'_, S> {
    fn learn(
        &self,
        q: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
        focus: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        self.require(q.ncols())?;
        self.require(focus.ncols())?;
        let values = values
            .iter()
            .map(|(energy, gradient)| {
                self.require(gradient.len())?;
                Ok((energy + self.energy, gradient * &self.roots))
            })
            .collect::<Result<Vec<_>, SaddleError>>()?;
        self.surface
            .learn(self.points(q).view(), &values, self.points(focus).view())
    }

    fn variances(&self, q: ArrayView2<'_, f64>) -> Result<Option<SurfaceVariance>, SaddleError> {
        self.require(q.ncols())?;
        self.surface
            .variances(self.points(q).view())?
            .map(|variance| {
                self.require(variance.gradients.ncols())?;
                Ok(SurfaceVariance {
                    energies: variance.energies,
                    gradients: variance.gradients / &(&self.roots * &self.roots),
                })
            })
            .transpose()
    }

    fn covariance(&self, q: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        let (points, d) = q.dim();
        self.require(d)?;
        let Some(mut covariance) = self.surface.covariance(self.points(q).view())? else {
            return Ok(None);
        };
        require_covariance(covariance.view(), points, d)?;
        // The energies have the weight one, a component that of its mass.
        let root = |row: usize| match row / points {
            0 => 1.0,
            component => self.roots[component - 1],
        };
        for ((i, j), entry) in covariance.indexed_iter_mut() {
            *entry /= root(i) * root(j);
        }
        Ok(Some(covariance))
    }

    fn distances(&self, q: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        self.require(q.ncols())?;
        self.surface.distances(self.points(q).view())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonic_reference::ReferenceDiscretization;
    use crate::ring::{RingAction, RingClosure};
    use crate::ring_search::{RingSearchOptions, optimize_ring};
    use ndarray::array;
    use std::sync::Mutex;

    /// `y (1 - y) (1 + y) z^2 + sin(y)` with `y = x_0` and `z = x_1`.
    struct Wavy;

    impl Wavy {
        fn hessian(x: ArrayView1<f64>) -> Array2<f64> {
            let (y, z) = (x[0], x[1]);
            let mixed = 2.0 * z * (1.0 - 3.0 * y * y);
            array![
                [-6.0 * y * z * z - y.sin(), mixed],
                [mixed, 2.0 * y * (1.0 - y * y)]
            ]
        }
    }

    impl PointSurface for Wavy {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (y, z) = (x[0], x[1]);
            let cubic = y * (1.0 - y * y);
            Ok((
                cubic * z * z + y.sin(),
                array![(1.0 - 3.0 * y * y) * z * z + y.cos(), 2.0 * cubic * z],
            ))
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(Self::hessian(x).dot(&v)))
        }

        fn excluded_modes(&self, _: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
            Ok(array![[1.0, 1.0]])
        }
    }

    impl PathSurface for Wavy {
        fn search_hessians(&self, x: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(x.rows().into_iter().map(Self::hessian).collect())
        }
    }

    #[test]
    fn derivatives_are_those_of_the_energy_in_the_new_coordinates() {
        let metric = MassMetric::coordinates(array![3.0, 0.5].view(), 2).unwrap();
        let origin = array![0.4, -0.7];
        let surface = WeightedSurface::new(&Wavy, &metric, origin.view(), 0.25).unwrap();
        let q = array![0.6, -0.2];
        let x = surface.point(q.view());
        assert!(
            (&surface.coordinates(x.view()) - &q)
                .iter()
                .all(|v| v.abs() < 1e-15)
        );
        let (energy, gradient) = surface.eval(q.view()).unwrap();
        assert_eq!(energy, Wavy.eval(x.view()).unwrap().0 - 0.25);
        let step = 1e-5;
        let hessian = &surface
            .search_hessians(q.view().insert_axis(ndarray::Axis(0)))
            .unwrap()[0];
        for i in 0..2 {
            let mut moved = [q.clone(), q.clone()];
            moved[0][i] += step;
            moved[1][i] -= step;
            let [up, down] = moved.map(|q| surface.eval(q.view()).unwrap());
            assert!(((up.0 - down.0) / (2.0 * step) - gradient[i]).abs() < 1e-9);
            let column = (up.1 - down.1) / (2.0 * step);
            assert!(
                (&column - &hessian.column(i))
                    .iter()
                    .all(|v| v.abs() < 1e-9)
            );
        }
        let v = array![0.3, 1.1];
        let product = surface.hessian_vector(q.view(), v.view()).unwrap().unwrap();
        assert!((product - hessian.dot(&v)).iter().all(|v| v.abs() < 1e-14));
        // A batch is one batch, and a rigid motion is weighted as a tangent.
        let batch = surface.eval_batch(array![[0.6, -0.2], [0.0, 0.0]].view());
        let batch = batch.unwrap();
        assert_eq!(batch[0], (energy, gradient));
        assert_eq!(batch[1].0, Wavy.eval(origin.view()).unwrap().0 - 0.25);
        let modes = surface.excluded_modes(q.view()).unwrap();
        assert_eq!(modes, array![[3.0_f64.sqrt(), 0.5_f64.sqrt()]]);
    }

    /// `x^2 (1 - x) / 2`, shifted to the well `x = 1` and the energy 5.
    struct Cubic;

    impl PointSurface for Cubic {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let x = x[0] - 1.0;
            Ok((5.0 + 0.5 * x * x * (1.0 - x), array![x - 1.5 * x * x]))
        }
    }

    impl PathSurface for Cubic {
        fn search_hessians(&self, x: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(x.iter().map(|x| array![[1.0 - 3.0 * (x - 1.0)]]).collect())
        }
    }

    /// Time scales with the root of the mass: `S(m, T) = sqrt(m) S(1, T /
    /// sqrt(m))`, on a ring as well.
    #[test]
    fn the_action_of_a_bounce_scales_with_the_root_of_the_mass() {
        let bounce = |mass: f64| {
            let metric = MassMetric::coordinates(array![mass].view(), 1).unwrap();
            let surface = WeightedSurface::new(&Cubic, &metric, array![1.0].view(), 5.0).unwrap();
            let free = array![[0.0]];
            let ring = RingAction::new(
                free.view(),
                ReferenceDiscretization::default(),
                12.0 * mass.sqrt(),
                40,
                RingClosure::Reflected,
            )
            .unwrap();
            let start: Vec<_> = (0..40)
                .map(|j| {
                    let t = ring.step() * (j as f64 + 0.5) / mass.sqrt();
                    let x = 1.0 + (0.5 * t).cosh().powi(-2);
                    surface.coordinates(array![x].view())
                })
                .collect();
            let options = RingSearchOptions::default().with_force_tolerance(1e-11);
            let found = optimize_ring(&ring, &start, None, &surface, &options, |_| ()).unwrap();
            assert!(found.converged());
            let top = surface.point(found.state.path[0].view())[0];
            (found.state.evaluation.action, top)
        };
        let (light, heavy) = (bounce(1.0), bounce(7.0));
        assert!((heavy.0 / (7.0_f64.sqrt() * light.0) - 1.0).abs() < 1e-14);
        assert!((heavy.1 - light.1).abs() < 1e-11);
    }

    /// A model that knows the last value it was given, at every point.
    #[derive(Default)]
    struct Echo(Mutex<Option<Lesson>>);

    #[derive(Clone)]
    struct Lesson {
        points: Array2<f64>,
        value: (f64, Array1<f64>),
        focus: Array2<f64>,
    }

    impl PointSurface for Echo {
        fn eval(&self, _: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok(self.0.lock().unwrap().clone().unwrap().value)
        }
    }

    impl LearnedSurface for Echo {
        fn learn(
            &self,
            points: ArrayView2<f64>,
            values: &[(f64, Array1<f64>)],
            focus: ArrayView2<f64>,
        ) -> Result<(), SaddleError> {
            *self.0.lock().unwrap() = Some(Lesson {
                points: points.to_owned(),
                value: values.last().unwrap().clone(),
                focus: focus.to_owned(),
            });
            Ok(())
        }

        fn variances(&self, x: ArrayView2<f64>) -> Result<Option<SurfaceVariance>, SaddleError> {
            Ok(Some(SurfaceVariance {
                energies: x.column(0).to_owned(),
                gradients: Array2::ones(x.raw_dim()),
            }))
        }

        fn covariance(&self, x: ArrayView2<f64>) -> Result<Option<Array2<f64>>, SaddleError> {
            let order = 3 * x.nrows();
            Ok((x[(0, 0)] < 9.0).then(|| Array2::ones((order, order))))
        }

        fn distances(&self, x: ArrayView2<f64>) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(x.column(1).to_owned()))
        }
    }

    #[test]
    fn a_model_learns_in_the_coordinates_of_the_surface() {
        let metric = MassMetric::coordinates(array![4.0, 0.25].view(), 2).unwrap();
        let model = Echo::default();
        let surface = WeightedSurface::new(&model, &metric, array![1.0, -1.0].view(), 0.5).unwrap();
        let (q, focus) = (array![[2.0, 1.0]], array![[0.0, 0.0], [4.0, 0.5]]);
        let value = (0.25, array![3.0, 4.0]);
        surface
            .learn(q.view(), std::slice::from_ref(&value), focus.view())
            .unwrap();
        // x = origin + q / sqrt(m), and dV/dx = sqrt(m) dV/dq.
        let lesson = model.0.lock().unwrap().clone().unwrap();
        assert_eq!(lesson.points, array![[2.0, 1.0]]);
        assert_eq!(lesson.value, (0.75, array![6.0, 2.0]));
        assert_eq!(lesson.focus, array![[1.0, -1.0], [3.0, 0.0]]);
        assert_eq!(surface.eval(q.row(0)).unwrap(), value);

        let variance = surface.variances(q.view()).unwrap().unwrap();
        assert_eq!(variance.energies, array![2.0]);
        assert_eq!(variance.gradients, array![[0.25, 4.0]]);
        let distances = surface.distances(focus.view()).unwrap().unwrap();
        assert_eq!(distances, array![-1.0, 0.0]);
        // The energies of both points, then their first and second components.
        let covariance = surface.covariance(focus.view()).unwrap().unwrap();
        let weight = array![1.0, 1.0, 0.5, 0.5, 2.0, 2.0];
        let expected = Array2::from_shape_fn((6, 6), |(i, j)| weight[i] * weight[j]);
        assert_eq!(covariance, expected);
        let unknown = surface.covariance(array![[20.0, 0.0]].view()).unwrap();
        assert_eq!(unknown, None);

        let narrow = array![[0.0]];
        let short = [(0.0, array![0.0])];
        assert!(surface.learn(narrow.view(), &short, focus.view()).is_err());
        assert!(surface.learn(q.view(), &short, focus.view()).is_err());
        assert!(
            surface
                .learn(q.view(), std::slice::from_ref(&value), narrow.view())
                .is_err()
        );
        assert!(surface.variances(narrow.view()).is_err());
        assert!(surface.covariance(narrow.view()).is_err());
        assert!(surface.distances(narrow.view()).is_err());
    }

    #[test]
    fn surfaces_of_another_size_are_refused() {
        let metric = MassMetric::unit(2).unwrap();
        let origin = array![0.0, 0.0];
        assert!(WeightedSurface::new(&Wavy, &metric, array![0.0].view(), 0.0).is_err());
        assert!(WeightedSurface::new(&Wavy, &metric, origin.view(), f64::NAN).is_err());
        let surface = WeightedSurface::new(&Wavy, &metric, origin.view(), 0.0).unwrap();
        let short = array![0.0];
        assert!(surface.eval(short.view()).is_err());
        assert!(surface.eval_batch(array![[0.0]].view()).is_err());
        assert!(surface.search_hessians(array![[0.0]].view()).is_err());
        assert!(surface.excluded_modes(short.view()).is_err());
        assert!(surface.hessian_vector(origin.view(), short.view()).is_err());
        // The surface has one coordinate, the metric two.
        let narrow = WeightedSurface::new(&Cubic, &metric, origin.view(), 0.0).unwrap();
        assert!(narrow.eval(origin.view()).is_err());
        assert!(narrow.search_hessians(array![[0.0, 0.0]].view()).is_err());
    }
}
