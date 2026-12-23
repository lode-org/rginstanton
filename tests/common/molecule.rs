//! A bent molecule of two heavy atoms and a light one between them.
//!
//! Every test file that includes this module uses a part of it.
#![allow(dead_code)]

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array, s};
use rginstanton::{PathSurface, PointSurface, SaddleError, exact_eigh};

/// Atoms whose distances are the variables of the energy.
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// A function of the three distances with its first two derivatives.
type Inner = (f64, Array1<f64>, Array2<f64>);

/// A molecule whose energy depends on its distances alone.
///
/// The heavy atoms are 2 apart and the distances of the light atom from them
/// have the sum 2.6. Their difference `d` has the energy `d^2 (1 - d) / 2`:
/// the light atom leaves its place in the middle over a barrier at
/// `d = 2 / 3`.
pub struct Molecule {
    /// How much of [`Self::change`] is in the energy.
    pub mixed: f64,
}

impl Molecule {
    /// Distances at the minimum and at the barrier of the unmixed surface.
    pub const WELL: [f64; 3] = [2.0, 1.3, 1.3];
    pub const SADDLE: [f64; 3] = [2.0, 1.3 + 1.0 / 3.0, 1.3 - 1.0 / 3.0];

    pub fn masses() -> Array1<f64> {
        array![3.0, 5.0, 0.5]
    }

    /// Distances at the difference `d`, with the others at rest.
    pub fn at(d: f64) -> [f64; 3] {
        [2.0, 1.3 + 0.5 * d, 1.3 - 0.5 * d]
    }

    fn bonds(r: &[f64; 3]) -> Inner {
        let (heavy, sum, d) = (r[0] - 2.0, r[1] + r[2] - 2.6, r[1] - r[2]);
        let slope = d * (1.0 - 1.5 * d);
        let bent = 1.0 - 3.0 * d;
        (
            2.0 * heavy * heavy + 4.0 * sum * sum + 0.5 * d * d * (1.0 - d),
            array![4.0 * heavy, 8.0 * sum + slope, 8.0 * sum - slope],
            array![
                [4.0, 0.0, 0.0],
                [0.0, 8.0 + bent, 8.0 - bent],
                [0.0, 8.0 - bent, 8.0 + bent]
            ],
        )
    }

    /// Another function of the distances. It has no symmetry and moves the
    /// minimum.
    pub fn change(r: &[f64; 3]) -> Inner {
        let [a, b, c] = *r;
        (
            0.5 * a * b + c.powi(3) / 3.0 - 0.25 * b * b * c,
            array![0.5 * b, 0.5 * a - 0.5 * b * c, c * c - 0.25 * b * b],
            array![
                [0.0, 0.5, 0.0],
                [0.5, -0.5 * c, -0.5 * b],
                [0.0, -0.5 * b, 2.0 * c]
            ],
        )
    }

    fn inner(&self, r: &[f64; 3]) -> Inner {
        let (own, other) = (Self::bonds(r), Self::change(r));
        (
            own.0 + self.mixed * other.0,
            own.1 + other.1 * self.mixed,
            own.2 + other.2 * self.mixed,
        )
    }

    /// The molecule with the distances `r`, in one plane.
    pub fn place(r: [f64; 3]) -> Array1<f64> {
        let along = (r[0] * r[0] + r[1] * r[1] - r[2] * r[2]) / (2.0 * r[0]);
        let across = (r[1] * r[1] - along * along).sqrt();
        array![0.0, 0.0, 0.0, r[0], 0.0, 0.0, along, across, 0.0]
    }

    /// The stationary geometry of this surface next to the distances `r`.
    pub fn stationary(&self, mut r: [f64; 3]) -> Array1<f64> {
        for _ in 0..50 {
            let (_, slope, curvature) = self.inner(&r);
            let (values, vectors) = exact_eigh(curvature.view()).unwrap();
            let step = vectors.dot(&(vectors.t().dot(&slope) / values));
            for (r, step) in r.iter_mut().zip(&step) {
                *r -= step;
            }
            if step.iter().all(|v| v.abs() < 1e-15) {
                break;
            }
        }
        assert!(self.inner(&r).1.iter().all(|v| v.abs() < 1e-14));
        Self::place(r)
    }

    fn all(&self, x: ArrayView1<'_, f64>) -> Inner {
        in_space(|r| self.inner(r), x)
    }
}

/// `inner` as a function of the nine coordinates, by the chain rule.
pub fn in_space(inner: impl Fn(&[f64; 3]) -> Inner, x: ArrayView1<'_, f64>) -> Inner {
    let mut r = [0.0; 3];
    let mut slopes = Array2::<f64>::zeros((3, 9));
    for (p, (a, b)) in PAIRS.into_iter().enumerate() {
        let apart = &x.slice(s![3 * a..3 * a + 3]) - &x.slice(s![3 * b..3 * b + 3]);
        r[p] = apart.dot(&apart).sqrt();
        for i in 0..3 {
            slopes[(p, 3 * a + i)] = apart[i] / r[p];
            slopes[(p, 3 * b + i)] = -apart[i] / r[p];
        }
    }
    let (energy, first, second) = inner(&r);
    let mut hessian = slopes.t().dot(&second).dot(&slopes);
    for (p, (a, b)) in PAIRS.into_iter().enumerate() {
        for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
            let along = slopes[(p, 3 * a + i)] * slopes[(p, 3 * a + j)];
            let bent = first[p] / r[p] * (f64::from(i == j) - along);
            hessian[(3 * a + i, 3 * a + j)] += bent;
            hessian[(3 * b + i, 3 * b + j)] += bent;
            hessian[(3 * a + i, 3 * b + j)] -= bent;
            hessian[(3 * b + i, 3 * a + j)] -= bent;
        }
    }
    (energy, slopes.t().dot(&first), hessian)
}

/// `x` turned about the three axes one after the other, then shifted.
pub fn moved(x: ArrayView1<'_, f64>, angles: [f64; 3], shift: [f64; 3]) -> Array1<f64> {
    let mut out = x.to_owned();
    for (axis, angle) in angles.into_iter().enumerate() {
        let (sin, cos) = angle.sin_cos();
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        for mut p in out.exact_chunks_mut(3) {
            (p[i], p[j]) = (cos * p[i] - sin * p[j], sin * p[i] + cos * p[j]);
        }
    }
    for mut p in out.exact_chunks_mut(3) {
        p += &ArrayView1::from(&shift);
    }
    out
}

impl PointSurface for Molecule {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient, _) = self.all(x);
        Ok((energy, gradient))
    }
}

impl PathSurface for Molecule {
    fn search_hessians(&self, x: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(x.rows().into_iter().map(|x| self.all(x).2).collect())
    }
}
