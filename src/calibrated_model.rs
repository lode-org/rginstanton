//! A model that is exact to second order at one measured point.
//!
//! Close to a saddle, and always near the crossover temperature, the action of
//! an instanton is set by the curvature of the surface at the saddle, which is
//! often known: the harmonic rate needs it. A [`CalibratedModel`] adds what a
//! model leaves out there, `e + g d + d C d / 2` with `d` the way from the
//! point. Its energy, gradient and Hessian are then the measured ones at the
//! point, whatever the model has learned elsewhere. Such corrections of second
//! order are those of Eldred, Giunta and Collis for the optimization with a
//! hierarchy of models (AIAA paper 2004-4457 (2004), doi:10.2514/6.2004-4457).
//!
//! # Examples
//!
//! ```
//! use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
//! use rginstanton::{CalibratedModel, PathSurface, PointSurface, SaddleError};
//!
//! /// A model that knows nothing: a plane.
//! struct Plane;
//! impl PointSurface for Plane {
//!     fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
//!         Ok((q[0], array![1.0, 0.0]))
//!     }
//! }
//! impl PathSurface for Plane {
//!     fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
//!         Ok(vec![Array2::zeros((2, 2)); q.nrows()])
//!     }
//! }
//!
//! let saddle = array![0.5, 0.0];
//! let curvature = array![[-2.0, 0.0], [0.0, 3.0]];
//! let model = CalibratedModel::new(&Plane, saddle, (1.0, array![0.0, 0.0]), curvature)?;
//! let (energy, gradient) = model.eval(array![0.6, 0.2].view())?;
//! assert!((energy - (1.0 - 0.01 + 0.06)).abs() < 1e-14);
//! assert!((gradient[0] + 0.2).abs() < 1e-14 && (gradient[1] - 0.6).abs() < 1e-14);
//! # Ok::<(), SaddleError>(())
//! ```

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::PointSurface;
use crate::error::SaddleError;
use crate::gaussian_segment::{require_symmetric, symmetric_part};
use crate::learned_surface::{LearnedSurface, SurfaceVariance};
use crate::path_search::PathSurface;

/// A model with the energy, the gradient and the Hessian that were measured at
/// one point.
///
/// What the model leaves out at the point is computed when it is first needed
/// and again after [`LearnedSurface::learn`]. The model must therefore learn
/// through this type alone.
#[derive(Debug)]
pub struct CalibratedModel<'a, M: ?Sized> {
    model: &'a M,
    point: Array1<f64>,
    exact: Jet,
    missing: Mutex<Option<Arc<Jet>>>,
}

/// Value and derivatives at one point.
#[derive(Debug, Clone)]
struct Jet {
    energy: f64,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
}

impl<'a, M: ?Sized> CalibratedModel<'a, M> {
    /// `gradient` need not vanish: the point may be any at which the Hessian
    /// is known.
    pub fn new(
        model: &'a M,
        point: Array1<f64>,
        (energy, gradient): (f64, Array1<f64>),
        hessian: Array2<f64>,
    ) -> Result<Self, SaddleError> {
        let d = point.len();
        if d == 0 || gradient.len() != d || hessian.dim() != (d, d) {
            return Err(SaddleError::Shape(format!(
                "a model cannot be calibrated at a point of {d} coordinates with {} forces and a \
                 Hessian of {:?}",
                gradient.len(),
                hessian.dim()
            )));
        }
        if !energy.is_finite() || point.iter().chain(&gradient).any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("point of a calibrated model"));
        }
        require_symmetric(hessian.view(), "Hessian of a calibrated model")?;
        Ok(Self {
            model,
            point,
            exact: Jet {
                energy,
                gradient,
                hessian,
            },
            missing: Mutex::default(),
        })
    }

    pub fn model(&self) -> &'a M {
        self.model
    }

    fn cached(&self) -> MutexGuard<'_, Option<Arc<Jet>>> {
        self.missing.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn require(&self, coordinates: usize) -> Result<(), SaddleError> {
        let d = self.point.len();
        if coordinates != d {
            return Err(SaddleError::Shape(format!(
                "{coordinates} coordinates on a calibrated model of {d}"
            )));
        }
        Ok(())
    }
}

impl<M: PathSurface + ?Sized> CalibratedModel<'_, M> {
    /// What the model leaves out at the point.
    fn missing(&self) -> Result<Arc<Jet>, SaddleError> {
        let mut cached = self.cached();
        if let Some(missing) = cached.as_ref() {
            return Ok(Arc::clone(missing));
        }
        let (energy, gradient) = self.model.eval(self.point.view())?;
        let row = self.point.view().insert_axis(Axis(0));
        let hessians = self.model.search_hessians(row)?;
        self.require(gradient.len())?;
        let [hessian] = hessians.as_slice() else {
            return Err(SaddleError::Shape(format!(
                "a model returns {} Hessians for one point",
                hessians.len()
            )));
        };
        self.require(hessian.nrows())?;
        let missing = Arc::new(Jet {
            energy: self.exact.energy - energy,
            gradient: &self.exact.gradient - &gradient,
            hessian: &self.exact.hessian - &symmetric_part(hessian.view(), "Hessian of a model")?,
        });
        *cached = Some(Arc::clone(&missing));
        Ok(missing)
    }

    fn complete(
        &self,
        missing: &Jet,
        x: ArrayView1<'_, f64>,
        (energy, gradient): (f64, Array1<f64>),
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        self.require(gradient.len())?;
        let away = &x - &self.point;
        let bent = missing.hessian.dot(&away);
        Ok((
            energy + missing.energy + away.dot(&missing.gradient) + 0.5 * away.dot(&bent),
            gradient + &missing.gradient + bent,
        ))
    }
}

impl<M: PathSurface + ?Sized> PointSurface for CalibratedModel<'_, M> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.require(x.len())?;
        let missing = self.missing()?;
        self.complete(&missing, x, self.model.eval(x)?)
    }

    fn eval_batch(&self, points: ArrayView2<f64>) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.require(points.ncols())?;
        let missing = self.missing()?;
        let values = self.model.eval_batch(points)?;
        points
            .rows()
            .into_iter()
            .zip(values)
            .map(|(x, value)| self.complete(&missing, x, value))
            .collect()
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        self.require(x.len())?;
        self.require(v.len())?;
        let Some(product) = self.model.hessian_vector(x, v)? else {
            return Ok(None);
        };
        self.require(product.len())?;
        Ok(Some(product + self.missing()?.hessian.dot(&v)))
    }

    fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        self.model.excluded_modes(x)
    }
}

impl<M: PathSurface + ?Sized> PathSurface for CalibratedModel<'_, M> {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.require(points.ncols())?;
        let missing = self.missing()?;
        self.model
            .search_hessians(points)?
            .into_iter()
            .map(|hessian| {
                self.require(hessian.nrows())?;
                self.require(hessian.ncols())?;
                Ok(hessian + &missing.hessian)
            })
            .collect()
    }
}

impl<M: LearnedSurface + PathSurface + ?Sized> LearnedSurface for CalibratedModel<'_, M> {
    fn learn(
        &self,
        points: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
        focus: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        let mut cached = self.cached();
        *cached = None;
        self.model.learn(points, values, focus)
    }

    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        self.model.variances(points)
    }

    fn distances(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        self.model.distances(points)
    }

    /// `None`: what the calibration adds has the errors of the model at the
    /// point, with those of its Hessian, of which no covariance tells.
    fn covariance(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        self.require(points.ncols())?;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `s x^3 y + y^2`, with a scale `s` that learning sets.
    struct Cubic {
        scale: Mutex<f64>,
        products: bool,
    }

    impl Cubic {
        fn new(scale: f64) -> Self {
            Self {
                scale: Mutex::new(scale),
                products: true,
            }
        }

        fn scale(&self) -> f64 {
            *self.scale.lock().unwrap()
        }

        fn hessian(&self, q: ArrayView1<f64>) -> Array2<f64> {
            let (x, y, s) = (q[0], q[1], self.scale());
            array![[6.0 * s * x * y, 3.0 * s * x * x], [3.0 * s * x * x, 2.0]]
        }
    }

    impl PointSurface for Cubic {
        fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y, s) = (q[0], q[1], self.scale());
            Ok((
                s * x.powi(3) * y + y * y,
                array![3.0 * s * x * x * y, s * x.powi(3) + 2.0 * y],
            ))
        }

        fn hessian_vector(
            &self,
            q: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(self.products.then(|| self.hessian(q).dot(&v)))
        }
    }

    impl PathSurface for Cubic {
        fn search_hessians(&self, q: ArrayView2<f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
            Ok(q.rows().into_iter().map(|q| self.hessian(q)).collect())
        }
    }

    impl LearnedSurface for Cubic {
        fn learn(
            &self,
            _: ArrayView2<'_, f64>,
            values: &[(f64, Array1<f64>)],
            _: ArrayView2<'_, f64>,
        ) -> Result<(), SaddleError> {
            *self.scale.lock().unwrap() = values[0].0;
            Ok(())
        }
    }

    fn one(q: &Array1<f64>) -> ArrayView2<'_, f64> {
        q.view().insert_axis(Axis(0))
    }

    /// The error of the calibrated model is that of its third derivatives, so
    /// it falls with the third power of the distance.
    #[test]
    fn the_model_is_exact_to_second_order_at_its_point() {
        let (exact, poor) = (Cubic::new(1.0), Cubic::new(-0.4));
        let point = array![0.7, -0.3];
        let measured = exact.eval(point.view()).unwrap();
        let hessian = exact.hessian(point.view());
        let model =
            CalibratedModel::new(&poor, point.clone(), measured.clone(), hessian.clone()).unwrap();
        let (energy, gradient) = model.eval(point.view()).unwrap();
        assert!((energy - measured.0).abs() < 1e-15);
        assert!((gradient - &measured.1).iter().all(|v| v.abs() < 1e-15));
        let own = &model.search_hessians(one(&point)).unwrap()[0];
        assert!((own - &hessian).iter().all(|v| v.abs() < 1e-15));
        let error = |step: f64, energy: bool| {
            let q = &point + &(array![0.6, 0.8] * step);
            let (ours, true_value) = (model.eval(q.view()).unwrap(), exact.eval(q.view()).unwrap());
            if energy {
                (ours.0 - true_value.0).abs()
            } else {
                (ours.1 - true_value.1).dot(&array![0.6, 0.8]).abs()
            }
        };
        for (energy, order) in [(true, 3.0), (false, 2.0)] {
            let ratio = (error(2e-2, energy) / error(1e-2, energy)).log2();
            assert!((ratio - order).abs() < 0.05, "{ratio} instead of {order}");
        }
        // A lesson changes the model but not what was measured at the point.
        model
            .learn(one(&point), &[(3.0, array![0.0, 0.0])], one(&point))
            .unwrap();
        assert_eq!(poor.scale(), 3.0);
        let (energy, gradient) = model.eval(point.view()).unwrap();
        assert!((energy - measured.0).abs() < 1e-15);
        assert!((gradient - &measured.1).iter().all(|v| v.abs() < 1e-15));
    }

    #[test]
    fn its_derivatives_are_those_of_its_energy() {
        let (exact, poor) = (Cubic::new(1.0), Cubic::new(-0.4));
        let point = array![0.7, -0.3];
        let measured = exact.eval(point.view()).unwrap();
        let hessian = exact.hessian(point.view());
        let model = CalibratedModel::new(&poor, point, measured, hessian).unwrap();
        let q = array![0.2, 0.4];
        let (gradient, hessian) = (
            model.eval(q.view()).unwrap().1,
            model.search_hessians(one(&q)).unwrap().remove(0),
        );
        let step = 1e-5;
        for i in 0..2 {
            let mut sides = Array2::from_shape_fn((2, 2), |(_, c)| q[c]);
            sides[(0, i)] += step;
            sides[(1, i)] -= step;
            let values = model.eval_batch(sides.view()).unwrap();
            let slope = (values[0].0 - values[1].0) / (2.0 * step);
            assert!((slope - gradient[i]).abs() < 1e-9);
            let column = (&values[0].1 - &values[1].1) / (2.0 * step);
            assert!((column - hessian.column(i)).iter().all(|v| v.abs() < 1e-8));
        }
        let v = array![0.3, -1.2];
        let product = model.hessian_vector(q.view(), v.view()).unwrap().unwrap();
        assert!((product - hessian.dot(&v)).iter().all(|v| v.abs() < 1e-14));
        let without = Cubic {
            products: false,
            ..Cubic::new(1.0)
        };
        let point = array![0.0, 0.0];
        let model =
            CalibratedModel::new(&without, point, (0.0, array![0.0, 0.0]), Array2::eye(2)).unwrap();
        assert_eq!(model.hessian_vector(q.view(), v.view()).unwrap(), None);
    }

    #[test]
    fn unusable_measurements_are_refused() {
        let cubic = Cubic::new(1.0);
        let zero = array![0.0, 0.0];
        for (point, value, hessian) in [
            (array![0.0], (0.0, zero.clone()), Array2::eye(2)),
            (zero.clone(), (0.0, array![0.0]), Array2::eye(2)),
            (zero.clone(), (0.0, zero.clone()), Array2::eye(3)),
            (zero.clone(), (f64::NAN, zero.clone()), Array2::eye(2)),
            (array![0.0, f64::NAN], (0.0, zero.clone()), Array2::eye(2)),
            (
                zero.clone(),
                (0.0, zero.clone()),
                array![[1.0, 0.1], [0.0, 1.0]],
            ),
        ] {
            assert!(CalibratedModel::new(&cubic, point, value, hessian).is_err());
        }
        let model = CalibratedModel::new(&cubic, zero.clone(), (0.0, zero), Array2::eye(2));
        assert!(model.unwrap().eval(array![0.0].view()).is_err());
    }
}
