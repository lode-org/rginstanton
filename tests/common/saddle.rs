//! A tunnelling path with a closed form, and the session that finds it.
//!
//! Every test file that includes this module uses a part of it.
#![allow(dead_code)]

use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    BandSurface, LineNebConfig, LineNebReport, LineNebSession, LineNebStatus, MeasuredBand,
    PathSurface, PointSurface, SaddleError,
};

/// A complex number as its two parts.
pub type Complex = [f64; 2];

fn times(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn conjugate(a: Complex) -> Complex {
    [a[0], -a[1]]
}

/// A curve and its first two derivatives.
type Curve = fn(f64) -> [f64; 3];

/// A saddle whose tunnelling path at zero energy is known in closed form.
///
/// With `w = u + iv = f(z)` and `f(z) = z + i b z^2 / 2` the potential is
/// `V(z) = |f'(z)|^2 U(w)`, `U = U0(u) + 2 v^2`. The map is conformal, so
/// `sqrt(2 V) |dz| = sqrt(2 U) |dw|`: the path is the preimage of the real axis
/// of `w`, and its abbreviated action is the same for every `b`. The axes of
/// `z` are turned by 0.37 against those of the mass-scaled coordinates.
pub struct Saddle {
    bend: f64,
    along: Curve,
    pub masses: Array1<f64>,
}

impl Saddle {
    /// `U0 = 1 - u^2 / 2`: a path from `w = -sqrt(2)` to `sqrt(2)` with the
    /// action `pi`.
    pub fn new(bend: f64) -> Self {
        Self::on(bend, |u| [1.0 - 0.5 * u * u, -u, -1.0])
    }

    /// `U0 = u^2 (1 - u) / 2`: a bounce from the well at `w = 0` to `w = 1`,
    /// with the action `8 / 15` there and back.
    pub fn with_well(bend: f64) -> Self {
        Self::on(bend, |u| {
            [0.5 * u * u * (1.0 - u), u - 1.5 * u * u, 1.0 - 3.0 * u]
        })
    }

    pub fn on(bend: f64, along: Curve) -> Self {
        Self {
            bend,
            along,
            masses: array![2.0, 0.5],
        }
    }

    /// The curvature of the well and the direction in which it is softer, in
    /// mass-scaled coordinates.
    pub fn well(&self) -> (Array2<f64>, Array1<f64>) {
        let [soft, stiff] = [Self::turn(), times([0.0, 1.0], Self::turn())];
        let curvature = Array2::from_shape_fn((2, 2), |(i, j)| {
            (self.along)(0.0)[2] * soft[i] * soft[j] + 4.0 * stiff[i] * stiff[j]
        });
        (curvature, soft.to_vec().into())
    }

    fn turn() -> Complex {
        [0.37_f64.cos(), 0.37_f64.sin()]
    }

    fn map(&self, z: Complex) -> Complex {
        let square = times(z, z);
        [
            z[0] - 0.5 * self.bend * square[1],
            z[1] + 0.5 * self.bend * square[0],
        ]
    }

    /// `f'(z)`.
    fn stretch(&self, z: Complex) -> Complex {
        [1.0 - self.bend * z[1], self.bend * z[0]]
    }

    /// `2 w / (1 + f')` with `f' = sqrt(1 + 2 i b w)`.
    fn inverse(&self, w: Complex) -> Complex {
        let square = [1.0 - 2.0 * self.bend * w[1], 2.0 * self.bend * w[0]];
        let real = (0.5 * (square[0].hypot(square[1]) + square[0])).sqrt();
        let below = [1.0 + real, 0.5 * square[1] / real];
        let size = below[0] * below[0] + below[1] * below[1];
        times(w, conjugate(below)).map(|part| 2.0 * part / size)
    }

    /// `f(z)` at an image.
    pub fn read(&self, position: ArrayView1<'_, f64>) -> Complex {
        self.map(self.chart(position))
    }

    fn chart(&self, position: ArrayView1<'_, f64>) -> Complex {
        let q = [0, 1].map(|c| position[c] * self.masses[c].sqrt());
        times(q, conjugate(Self::turn()))
    }

    /// Images at the points `w(s)` for equal steps of `s` from 0 to 1.
    pub fn band(&self, images: usize, w: impl Fn(f64) -> Complex) -> Array2<f64> {
        let points: Vec<Complex> = (0..images)
            .map(|i| {
                let z = self.inverse(w(i as f64 / (images - 1) as f64));
                times(z, Self::turn())
            })
            .collect();
        Array2::from_shape_fn((images, 2), |(i, c)| points[i][c] / self.masses[c].sqrt())
    }

    /// A band next to the path, with its ends inside the barrier.
    pub fn seed(&self, images: usize) -> Array2<f64> {
        self.band(images, |s| {
            [-1.2 + 2.4 * s, 0.04 * (1.0 + 0.2 * (PI * s).sin())]
        })
    }

    /// Integral of `f(u) |dz| / sqrt(2 V)` along the path. With
    /// `u = sqrt(2) sin(t)` it is that of `f / |f'|^2` over `t`, smooth and
    /// periodic, for which equal steps are the best rule.
    pub fn along(&self, f: impl Fn(f64) -> f64) -> f64 {
        let nodes = 200;
        let step = PI / nodes as f64;
        let sum: f64 = (0..nodes)
            .map(|i| {
                let u = SQRT_2 * (step * (i as f64 + 0.5) - FRAC_PI_2).sin();
                f(u) / self.square_stretch(u)
            })
            .sum();
        step * sum
    }

    /// `|f'|^2 = |1 + 2 i b u|` on the path.
    pub fn square_stretch(&self, u: f64) -> f64 {
        (1.0 + (2.0 * self.bend * u).powi(2)).sqrt()
    }

    /// First and second derivative of `V` with respect to the length along
    /// the path, from `d/ds = |f'| d/du`.
    pub fn slopes(&self, u: f64) -> [f64; 2] {
        let m = self.square_stretch(u);
        let height = 1.0 - 0.5 * u * u;
        let c = 4.0 * self.bend * self.bend;
        let (dm, ddm) = (c * u / m, c / m - (c * u).powi(2) / m.powi(3));
        let first = dm * height - m * u;
        let second = ddm * height - 2.0 * dm * u - m;
        [m.sqrt() * first, 0.5 * dm * first + m * second]
    }

    /// Length of the path in the mass-scaled chart.
    pub fn length(&self) -> f64 {
        self.along(|u| (2.0 * self.square_stretch(u) * (1.0 - 0.5 * u * u)).sqrt())
    }
}

impl BandSurface for Saddle {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.rows().into_iter().enumerate() {
            let z = self.chart(row);
            let (w, stretch) = (self.map(z), self.stretch(z));
            let size = stretch[0] * stretch[0] + stretch[1] * stretch[1];
            let [height, slope, _] = (self.along)(w[0]);
            let height = height + 2.0 * w[1] * w[1];
            energies[i] = size * height;
            // `dV/dx + i dV/dy`: the change of `|f'|^2` and that of `U`.
            let widening = times(stretch, [0.0, -2.0 * height * self.bend]);
            let climb = times(conjugate(stretch), [size * slope, 4.0 * size * w[1]]);
            let gradient = times(
                [widening[0] + climb[0], widening[1] + climb[1]],
                Self::turn(),
            );
            for c in 0..2 {
                gradients[(i, c)] = gradient[c] * self.masses[c].sqrt();
            }
        }
        Ok(())
    }
}

impl PointSurface for Saddle {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let point = MeasuredBand::measure(self, x.insert_axis(Axis(0)).to_owned())?;
        Ok((point.energies[0], point.gradients.row(0).to_owned()))
    }
}

impl PathSurface for Saddle {
    fn search_hessians(
        &self,
        points: ArrayView2<'_, f64>,
    ) -> Result<Vec<Array2<f64>>, SaddleError> {
        let hessian = |x: ArrayView1<'_, f64>| {
            let z = self.chart(x);
            let ([u, v], [a, c], b) = (self.map(z), self.stretch(z), self.bend);
            let size = a * a + c * c;
            let [height, slope, curvature] = (self.along)(u);
            let height = height + 2.0 * v * v;
            // The gradient of `U` in the plane of `z`, and that of `|f'|^2`.
            let climb = [slope * a + 4.0 * v * c, 4.0 * v * a - slope * c];
            let widening = [2.0 * b * c, -2.0 * a * b];
            let bent = 2.0 * b * b * height;
            let straight = [
                bent + 2.0 * widening[0] * climb[0]
                    + size * (curvature * a * a + 4.0 * c * c + 4.0 * b * v),
                widening[0] * climb[1]
                    + widening[1] * climb[0]
                    + size * ((4.0 - curvature) * a * c - b * slope),
                bent + 2.0 * widening[1] * climb[1]
                    + size * (curvature * c * c + 4.0 * a * a - 4.0 * b * v),
            ];
            let [cos, sin] = Self::turn();
            let turn = array![[cos, -sin], [sin, cos]];
            let inner = array![[straight[0], straight[1]], [straight[1], straight[2]]];
            let turned = turn.dot(&inner).dot(&turn.t());
            Array2::from_shape_fn((2, 2), |(i, j)| {
                0.5 * (turned[(i, j)] + turned[(j, i)]) * (self.masses[i] * self.masses[j]).sqrt()
            })
        };
        Ok(points.rows().into_iter().map(hessian).collect())
    }
}

/// The saddle with its forces in another unit than its energies.
pub struct OtherUnit<'a> {
    pub saddle: &'a Saddle,
    pub factor: f64,
}

impl PointSurface for OtherUnit<'_> {
    fn eval(&self, x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, gradient) = PointSurface::eval(self.saddle, x)?;
        Ok((energy, self.factor * gradient))
    }
}

impl BandSurface for OtherUnit<'_> {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        BandSurface::eval(self.saddle, positions, energies, gradients)?;
        *gradients *= self.factor;
        Ok(())
    }
}

pub fn config(saddle: &Saddle) -> LineNebConfig {
    LineNebConfig::default()
        .with_masses(saddle.masses.clone())
        .with_force_tol(1e-9)
        .with_endpoint_kappa(2.0)
        .with_time_step(0.05)
}

/// The session after its last step, with the report of every step.
pub fn run(
    config: &LineNebConfig,
    seed: Array2<f64>,
    surface: &impl BandSurface,
) -> (LineNebSession, Result<Vec<LineNebReport>, SaddleError>) {
    let mut session = LineNebSession::new(config.clone(), seed).unwrap();
    let mut reports = Vec::new();
    loop {
        let report = match session.step(surface) {
            Ok(report) => report,
            Err(error) => return (session, Err(error)),
        };
        assert!(report.iteration < 200_000, "{report:?}");
        let converged = report.status == LineNebStatus::Converged;
        reports.push(report);
        if converged {
            return (session, Ok(reports));
        }
    }
}

pub fn converged_band(
    config: &LineNebConfig,
    seed: Array2<f64>,
    surface: &impl BandSurface,
) -> MeasuredBand {
    let (session, reports) = run(config, seed, surface);
    reports.unwrap();
    MeasuredBand::measure(surface, session.positions()).unwrap()
}
