//! Calls of a surface that refuse an answer of the wrong size.
//!
//! Whoever implements [`PointSurface`], [`BandSurface`] or one of the traits on
//! top of them chooses the sizes of the arrays it hands back. An array of
//! another size would end in a panic, or, where `ndarray` stretches a single
//! column or `zip` stops at the shorter side, in a wrong result. So the crate
//! asks a surface only through these functions. Each has the arguments of the
//! method it calls. Whether the values are finite is for the caller to decide.

use std::fmt::Display;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::SaddleError;
use crate::learned_surface::{LearnedSurface, SurfaceVariance, require_covariance};
use crate::path_search::PathSurface;
use crate::{BandSurface, PointSurface};

fn require<T: PartialEq + Display>(
    what: impl Display,
    unit: &str,
    expected: T,
    received: T,
) -> Result<(), SaddleError> {
    if received == expected {
        return Ok(());
    }
    Err(SaddleError::Shape(format!(
        "{what}: expected {expected} {unit}, received {received}"
    )))
}

fn require_matrix(
    what: impl Display,
    expected: (usize, usize),
    received: (usize, usize),
) -> Result<(), SaddleError> {
    let size = |(rows, columns): (usize, usize)| format!("{rows} by {columns}");
    require(what, "values", size(expected), size(received))
}

/// [`PointSurface::eval`].
pub(crate) fn eval<S: PointSurface + ?Sized>(
    surface: &S,
    x: ArrayView1<'_, f64>,
) -> Result<(f64, Array1<f64>), SaddleError> {
    let (energy, gradient) = surface.eval(x)?;
    require("surface gradient", "components", x.len(), gradient.len())?;
    Ok((energy, gradient))
}

/// [`PointSurface::eval_batch`].
pub(crate) fn eval_batch<S: PointSurface + ?Sized>(
    surface: &S,
    points: ArrayView2<'_, f64>,
) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
    let values = surface.eval_batch(points)?;
    require(
        "surface energies and gradients of a batch",
        "points",
        points.nrows(),
        values.len(),
    )?;
    for (row, (_, gradient)) in values.iter().enumerate() {
        require(
            format_args!("surface gradient at point {row} of a batch"),
            "components",
            points.ncols(),
            gradient.len(),
        )?;
    }
    Ok(values)
}

/// [`BandSurface::eval`].
pub(crate) fn eval_band<S: BandSurface + ?Sized>(
    surface: &S,
    positions: ArrayView2<'_, f64>,
    energies: &mut Array1<f64>,
    gradients: &mut Array2<f64>,
) -> Result<(), SaddleError> {
    surface.eval(positions, energies, gradients)?;
    require(
        "surface energies of a band",
        "values",
        positions.nrows(),
        energies.len(),
    )?;
    require_matrix(
        "surface gradients of a band",
        positions.dim(),
        gradients.dim(),
    )
}

/// [`PointSurface::hessian_vector`].
pub(crate) fn hessian_vector<S: PointSurface + ?Sized>(
    surface: &S,
    x: ArrayView1<'_, f64>,
    v: ArrayView1<'_, f64>,
) -> Result<Option<Array1<f64>>, SaddleError> {
    let product = surface.hessian_vector(x, v)?;
    if let Some(product) = &product {
        require(
            "Hessian-vector product of a surface",
            "components",
            x.len(),
            product.len(),
        )?;
    }
    Ok(product)
}

/// [`PointSurface::excluded_modes`]. The surface chooses how many modes it has,
/// and an empty array of any width stands for none.
pub(crate) fn excluded_modes<S: PointSurface + ?Sized>(
    surface: &S,
    x: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, SaddleError> {
    let modes = surface.excluded_modes(x)?;
    if modes.nrows() == 0 {
        return Ok(Array2::zeros((0, x.len())));
    }
    require(
        "excluded modes of a surface",
        "components",
        x.len(),
        modes.ncols(),
    )?;
    Ok(modes)
}

/// [`PathSurface::search_hessians`].
pub(crate) fn search_hessians<S: PathSurface + ?Sized>(
    surface: &S,
    points: ArrayView2<'_, f64>,
) -> Result<Vec<Array2<f64>>, SaddleError> {
    let hessians = surface.search_hessians(points)?;
    require(
        "search Hessians of a surface",
        "matrices",
        points.nrows(),
        hessians.len(),
    )?;
    let d = points.ncols();
    for (row, hessian) in hessians.iter().enumerate() {
        require_matrix(
            format_args!("search Hessian at point {row}"),
            (d, d),
            hessian.dim(),
        )?;
    }
    Ok(hessians)
}

/// [`LearnedSurface::variances`].
pub(crate) fn variances<M: LearnedSurface + ?Sized>(
    model: &M,
    points: ArrayView2<'_, f64>,
) -> Result<Option<SurfaceVariance>, SaddleError> {
    let variances = model.variances(points)?;
    if let Some(SurfaceVariance {
        energies,
        gradients,
    }) = &variances
    {
        require(
            "energy variances of a model",
            "values",
            points.nrows(),
            energies.len(),
        )?;
        require_matrix(
            "gradient variances of a model",
            points.dim(),
            gradients.dim(),
        )?;
    }
    Ok(variances)
}

/// [`LearnedSurface::covariance`].
pub(crate) fn covariance<M: LearnedSurface + ?Sized>(
    model: &M,
    points: ArrayView2<'_, f64>,
) -> Result<Option<Array2<f64>>, SaddleError> {
    let covariance = model.covariance(points)?;
    if let Some(covariance) = &covariance {
        require_covariance(covariance.view(), points.nrows(), points.ncols())?;
    }
    Ok(covariance)
}

/// [`LearnedSurface::distances`].
pub(crate) fn distances<M: LearnedSurface + ?Sized>(
    model: &M,
    points: ArrayView2<'_, f64>,
) -> Result<Option<Array1<f64>>, SaddleError> {
    let distances = model.distances(points)?;
    if let Some(distances) = &distances {
        require(
            "distances of a model",
            "values",
            points.nrows(),
            distances.len(),
        )?;
    }
    Ok(distances)
}
