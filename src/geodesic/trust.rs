//! Refuse a model trial that leaves a ball about the path it was built on.
//!
//! Clipping only the last node of an accepted step does not keep the
//! intermediate trials inside that ball. The check runs on every value and
//! every search Hessian, which are the calls that propose the next step.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::numeric::norm;
use crate::checked;
use crate::error::SaddleError;
use crate::path_search::PathSurface;
use rgsaddle::PointSurface;

/// A [`PathSurface`] that rejects an image outside a ball about `center`.
#[derive(Debug, Clone)]
pub struct GeodesicProposal<S> {
    surface: S,
    center: Vec<Array1<f64>>,
    radius: f64,
}

impl<S> GeodesicProposal<S> {
    /// `center` has one point per image. `radius` is the same for every image.
    pub fn restrict(
        surface: S,
        center: Vec<Array1<f64>>,
        radius: f64,
    ) -> Result<Self, SaddleError> {
        if center.is_empty() || !(radius > 0.0 && radius.is_finite()) {
            return Err(SaddleError::Invalid(
                "A finite positive geodesic proposal domain and model are required".into(),
            ));
        }
        let dimension = center[0].len();
        if center.iter().any(|point| {
            dimension == 0
                || point.len() != dimension
                || point.iter().any(|value| !value.is_finite())
        }) {
            return Err(SaddleError::Invalid(
                "Consistent finite geodesic domain centers required".into(),
            ));
        }
        Ok(Self {
            surface,
            center,
            radius,
        })
    }

    fn check(&self, points: ArrayView2<'_, f64>) -> Result<(), SaddleError> {
        if points.nrows() != self.center.len() {
            return Err(SaddleError::Invalid(
                "Geodesic proposal domain image count differs".into(),
            ));
        }
        for (j, row) in points.rows().into_iter().enumerate() {
            if row.len() != self.center[j].len() || row.iter().any(|value| !value.is_finite()) {
                return Err(SaddleError::Invalid(
                    "Geodesic proposal domain coordinates differ".into(),
                ));
            }
            let gap = &row.to_owned() - &self.center[j];
            if norm(gap.view()) > self.radius * (1.0 + 1e-12) {
                return Err(SaddleError::Invalid(
                    "Geodesic model trial exceeds the native displacement domain".into(),
                ));
            }
        }
        Ok(())
    }
}

impl<S: PointSurface> PointSurface for GeodesicProposal<S> {
    fn eval(&self, point: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        checked::eval(&self.surface, point)
    }

    fn eval_batch(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
        self.check(points)?;
        checked::eval_batch(&self.surface, points)
    }
}

impl<S: PathSurface> PathSurface for GeodesicProposal<S> {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        self.check(points)?;
        checked::search_hessians(&self.surface, points)
    }
}
