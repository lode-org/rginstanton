//! A Gaussian process on energies and gradients, the model of the tests.
//!
//! The package takes its models from elsewhere. This one is short enough to be
//! compared with its formulas: two energies have the covariance
//! `k(x, y) = s^2 exp(-|x - y|^2 / (2 l^2))`, and a derivative has the
//! derivative of it.
#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rginstanton::{LearnedSurface, PathSurface, PointSurface, SaddleError, SurfaceVariance};

pub struct GaussianProcess {
    /// Energy far from all data.
    rest: f64,
    /// `s`, the standard deviation of the energy far from all data.
    amplitude: f64,
    /// `l`.
    length: f64,
    /// Variance of the noise in units of the variance of the datum.
    noise: f64,
    data: Mutex<Data>,
}

/// Every point has its energy, then its gradient.
#[derive(Default)]
struct Data {
    points: Vec<Array1<f64>>,
    /// Rows of the Cholesky factor `L` of the covariance of the data `t`.
    factor: Vec<Vec<f64>>,
    /// `L^-1 (t - rest)`.
    reduced: Vec<f64>,
    /// `L^-T L^-1 (t - rest)`.
    weights: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl GaussianProcess {
    /// `rest` is the energy far from all data.
    pub fn new(rest: f64, amplitude: f64, length: f64, noise: f64) -> Self {
        Self {
            rest,
            amplitude,
            length,
            noise,
            data: Mutex::default(),
        }
    }

    /// Points it has learned.
    pub fn points(&self) -> usize {
        self.data().points.len()
    }

    /// Variances of the noise of an energy and of a derivative.
    pub fn noise(&self) -> [f64; 2] {
        let energy = self.noise * self.amplitude * self.amplitude;
        [energy, energy / (self.length * self.length)]
    }

    /// Largest misfit of a datum in units of the deviation of its noise.
    ///
    /// With the covariance `K` of the surface and `D` of the noise, the data
    /// `t` are missed by `D w`, `w = (K + D)^-1 t`. As `K + D >= D`, no
    /// element of `w` exceeds `sqrt(t^T (K + D)^-1 t) / sqrt(D_ii)`.
    pub fn misfit(&self) -> f64 {
        let data = self.data();
        dot(&data.reduced, &data.reduced).sqrt()
    }

    fn data(&self) -> MutexGuard<'_, Data> {
        self.data.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Covariance of the datum `a` at `x` with the datum `b` at `y`. The datum
    /// 0 is the energy, `c + 1` its derivative along the coordinate `c`.
    fn covariance(
        &self,
        x: ArrayView1<'_, f64>,
        a: usize,
        y: ArrayView1<'_, f64>,
        b: usize,
    ) -> f64 {
        let square = self.length * self.length;
        let apart: f64 = x.iter().zip(&y).map(|(x, y)| (x - y) * (x - y)).sum();
        let k = self.amplitude * self.amplitude * (-0.5 * apart / square).exp();
        let r = |c: usize| (x[c - 1] - y[c - 1]) / square;
        match (a, b) {
            (0, 0) => k,
            (0, b) => k * r(b),
            (a, 0) => -k * r(a),
            (a, b) if a == b => k * (1.0 / square - r(a) * r(a)),
            (a, b) => -k * r(a) * r(b),
        }
    }

    /// `L^-1 c` for the covariance `c` of the datum `a` at `x` with all data.
    fn known(&self, data: &Data, x: ArrayView1<'_, f64>, a: usize) -> Vec<f64> {
        let size = x.len() + 1;
        let mut row: Vec<f64> = Vec::with_capacity(data.factor.len() + 1);
        for (j, other) in data.factor.iter().enumerate() {
            let covariance = self.covariance(x, a, data.points[j / size].view(), j % size);
            row.push((covariance - dot(&row, other)) / other[j]);
        }
        row
    }

    /// Energy and gradient at `x`, and the Hessian when it is `bent`.
    fn mean(&self, x: ArrayView1<'_, f64>, bent: bool) -> (f64, Array1<f64>, Array2<f64>) {
        let data = self.data();
        let (d, square) = (x.len(), self.length * self.length);
        let (mut energy, mut gradient) = (self.rest, Array1::zeros(d));
        let mut hessian = Array2::zeros((d, d));
        for (y, weights) in data.points.iter().zip(data.weights.chunks_exact(d + 1)) {
            let r = &x - y;
            let k = self.amplitude * self.amplitude * (-0.5 * r.dot(&r) / square).exp();
            let (level, slopes) = (weights[0], ArrayView1::from(&weights[1..]));
            let value = level + r.dot(&slopes) / square;
            let slope = (&slopes - &(&r * value)) * (k / square);
            if bent {
                for ((a, b), own) in hessian.indexed_iter_mut() {
                    *own -= (slope[a] * r[b] + k / square * r[a] * slopes[b]) / square;
                }
                hessian
                    .diag_mut()
                    .scaled_add(-k * value / square, &Array1::ones(d));
            }
            energy += k * value;
            gradient += &slope;
        }
        (energy, gradient, hessian)
    }
}

impl PointSurface for GaussianProcess {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient, _) = self.mean(x, false);
        Ok((energy, gradient))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(Some(self.mean(x, true).2.dot(&v)))
    }
}

impl PathSurface for GaussianProcess {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessian = |x| self.mean(x, true).2;
        Ok(points.rows().into_iter().map(hessian).collect())
    }
}

impl LearnedSurface for GaussianProcess {
    fn learn(
        &self,
        points: ArrayView2<'_, f64>,
        values: &[(f64, Array1<f64>)],
        _: ArrayView2<'_, f64>,
    ) -> Result<(), SaddleError> {
        let mut data = self.data();
        for (x, (energy, gradient)) in points.rows().into_iter().zip(values) {
            let near = |y: &Array1<f64>| {
                let r = &x - y;
                r.iter().all(|r| r.abs() < 1e-9 * self.length)
            };
            if data.points.iter().any(near) {
                continue;
            }
            for a in 0..=x.len() {
                let mut row = self.known(&data, x, a);
                // The data of this point that are in the factor already.
                if a == 0 {
                    data.points.push(x.to_owned());
                }
                let own = self.covariance(x, a, x, a);
                let left = own * (1.0 + self.noise) - dot(&row, &row);
                if left.is_nan() || left <= 0.0 {
                    return Err(SaddleError::Singular(row.len()));
                }
                row.push(left.sqrt());
                let datum = if a == 0 {
                    energy - self.rest
                } else {
                    gradient[a - 1]
                };
                let reduced = (datum - dot(&row, &data.reduced)) / left.sqrt();
                data.reduced.push(reduced);
                data.factor.push(row);
            }
        }
        let mut rest = data.reduced.clone();
        for (i, row) in data.factor.iter().enumerate().rev() {
            let weight = rest[i] / row[i];
            rest[i] = weight;
            for (r, l) in rest[..i].iter_mut().zip(row) {
                *r -= l * weight;
            }
        }
        data.weights = rest;
        Ok(())
    }

    fn variances(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<SurfaceVariance>, SaddleError> {
        let data = self.data();
        let left = |x: ArrayView1<'_, f64>, a: usize| {
            let known = self.known(&data, x, a);
            (self.covariance(x, a, x, a) - dot(&known, &known)).max(0.0)
        };
        Ok(Some(SurfaceVariance {
            energies: points.rows().into_iter().map(|x| left(x, 0)).collect(),
            gradients: Array2::from_shape_fn(points.raw_dim(), |(i, c)| left(points.row(i), c + 1)),
        }))
    }

    fn covariance(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>, SaddleError> {
        let data = self.data();
        let n = points.nrows();
        let order = n * (1 + points.ncols());
        let datum = |row: usize| (points.row(row % n), row / n);
        let known: Vec<_> = (0..order)
            .map(|row| self.known(&data, datum(row).0, datum(row).1))
            .collect();
        Ok(Some(Array2::from_shape_fn((order, order), |(i, j)| {
            let ((x, a), (y, b)) = (datum(i), datum(j));
            self.covariance(x, a, y, b) - dot(&known[i], &known[j])
        })))
    }

    fn distances(&self, points: ArrayView2<'_, f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        let data = self.data();
        let closest = |x: ArrayView1<'_, f64>| {
            let apart = |y: &Array1<f64>| {
                let r = &x - y;
                r.dot(&r).sqrt() / self.length
            };
            data.points.iter().map(apart).fold(f64::INFINITY, f64::min)
        };
        Ok(Some(points.rows().into_iter().map(closest).collect()))
    }
}
