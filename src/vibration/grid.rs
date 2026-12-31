//! Coordinates, their points, and the matrices of the derivatives on them.

use std::f64::consts::PI;

use gauss_jacobi_quad::rules::gauss_legendre;
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rgsaddle::faer_eigh;
use rgsafemath_core::{sincospi_certified, sinpi_certified};

use crate::SaddleError;

/// One coordinate of a vibration, with its range and its mass.
///
/// `mass` belongs to the unit of the coordinate. A distance has a mass, an
/// angle has a moment of inertia, and a mass-weighted coordinate has one.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coordinate {
    /// A straight coordinate between two ends, where the waves have to be zero.
    Line {
        /// Lower end.
        from: f64,
        /// Upper end.
        to: f64,
        /// Mass along the coordinate.
        mass: f64,
    },
    /// A coordinate that starts again at `from` when it comes to `to`, such as
    /// the angle of a turn about a bond.
    Periodic {
        /// Start of the period.
        from: f64,
        /// End of the period.
        to: f64,
        /// Mass along the coordinate.
        mass: f64,
    },
    /// Two equal straight coordinates with a potential that depends only on the
    /// distance from their origin, such as the bend of a straight molecule.
    ///
    /// The distance is the coordinate of the points. A potential that also
    /// depends on the direction needs two [`Self::Line`] coordinates.
    Plane {
        /// Largest distance from the origin.
        radius: f64,
        /// Mass along each of the two directions.
        mass: f64,
    },
}

impl Coordinate {
    /// A straight coordinate between two ends.
    #[must_use]
    pub fn line(from: f64, to: f64, mass: f64) -> Self {
        Self::Line { from, to, mass }
    }

    /// A coordinate with a period from `from` to `to`.
    #[must_use]
    pub fn periodic(from: f64, to: f64, mass: f64) -> Self {
        Self::Periodic { from, to, mass }
    }

    /// The distance from the origin of a plane, up to `radius`.
    #[must_use]
    pub fn plane(radius: f64, mass: f64) -> Self {
        Self::Plane { radius, mass }
    }

    /// Mass of the coordinate.
    #[must_use]
    pub fn mass(&self) -> f64 {
        match *self {
            Self::Line { mass, .. } | Self::Periodic { mass, .. } | Self::Plane { mass, .. } => {
                mass
            }
        }
    }

    pub(super) fn is_plane(&self) -> bool {
        matches!(self, Self::Plane { .. })
    }

    /// Lower and upper end of the points.
    pub(super) fn range(&self) -> [f64; 2] {
        match *self {
            Self::Line { from, to, .. } | Self::Periodic { from, to, .. } => [from, to],
            Self::Plane { radius, .. } => [0.0, radius],
        }
    }

    pub(super) fn length(&self) -> f64 {
        let [from, to] = self.range();
        to - from
    }

    fn check(&self) -> Result<(), SaddleError> {
        let [from, to] = self.range();
        if !(from.is_finite() && to.is_finite() && from < to && (to - from).is_finite()) {
            return Err(SaddleError::Invalid(format!(
                "a coordinate needs a finite range with its start below its end, not {from} to {to}"
            )));
        }
        let mass = self.mass();
        if !(mass.is_finite() && mass > 0.0) {
            return Err(SaddleError::Invalid(format!(
                "a coordinate needs a finite positive mass, not {mass}"
            )));
        }
        Ok(())
    }

    /// The same coordinate without at least `times` the part `widths` of its range at its
    /// lower and its upper end, and its number of points.
    ///
    /// A line keeps the points that are left, so that only the range changes.
    pub(super) fn inwards(&self, times: usize, widths: [f64; 2], count: usize) -> (Self, usize) {
        match *self {
            Self::Line { from, to, mass } => {
                let intervals = (count - 1) as f64;
                let most = (count - 2) / 2;
                let less = widths.map(|own| (times * (own * intervals).ceil() as usize).min(most));
                let [lower, upper] = less.map(|own| (to - from) * own as f64 / intervals);
                let short = Self::line(from + lower, to - upper, mass);
                (short, count - less[0] - less[1])
            }
            Self::Periodic { .. } => (*self, count),
            Self::Plane { radius, mass } => {
                let left = 1.0 - times as f64 * widths[1];
                let count = (left * count as f64).ceil() as usize;
                (Self::plane(left * radius, mass), count.max(2))
            }
        }
    }

    /// Largest kinetic energy that `count` points carry.
    pub(super) fn carried(&self, count: usize, hbar: f64) -> f64 {
        let intervals = match self {
            Self::Line { .. } => count as f64 - 1.0,
            Self::Periodic { .. } => count as f64,
            Self::Plane { .. } => 2.0 * count as f64 / PI,
        };
        let wave = PI * intervals / self.length();
        0.5 * (hbar * wave).powi(2) / self.mass()
    }

    /// Number of points that carry the kinetic energy `highest`.
    pub(super) fn count(&self, highest: f64, hbar: f64) -> usize {
        let intervals = self.length() * (2.0 * self.mass() * highest).sqrt() / (PI * hbar);
        // The cast saturates, and the caller compares the product with its limit.
        match self {
            Self::Line { .. } => (intervals.ceil() as usize).saturating_add(1).max(8),
            Self::Periodic { .. } => (intervals.ceil() as usize).max(8) | 1,
            Self::Plane { .. } => ((0.5 * PI * intervals).ceil() as usize)
                .saturating_add(2)
                .max(8),
        }
    }
}

pub(super) fn check_coordinates(coordinates: &[Coordinate]) -> Result<(), SaddleError> {
    if !(1..=3).contains(&coordinates.len()) {
        return Err(SaddleError::Invalid(format!(
            "a vibration has one to three coordinates, not {}",
            coordinates.len()
        )));
    }
    if coordinates.iter().filter(|own| own.is_plane()).count() > 1 {
        return Err(SaddleError::Invalid(
            "at most one coordinate can be a plane".into(),
        ));
    }
    coordinates.iter().try_for_each(Coordinate::check)
}

/// Product of the points of one to three coordinates.
///
/// The last coordinate runs fastest. An integral over the coordinates is the sum
/// over the points with [`Self::weights`]. A plane has the weight `r dr`, so its
/// factor `2 pi` is not there.
#[derive(Clone, Debug, PartialEq)]
pub struct VibrationGrid {
    coordinates: Vec<Coordinate>,
    points: Vec<Array1<f64>>,
    weights: Vec<Array1<f64>>,
}

impl VibrationGrid {
    /// Points of each coordinate.
    ///
    /// A line has equal steps with a point at each end. A periodic coordinate
    /// has equal steps from its start, and its end is the start again. A plane
    /// has the Gauss-Legendre points in the square of the distance.
    ///
    /// # Errors
    ///
    /// Without one to three valid coordinates, or with a count below two.
    pub fn new(coordinates: &[Coordinate], counts: &[usize]) -> Result<Self, SaddleError> {
        check_coordinates(coordinates)?;
        if coordinates.len() != counts.len() {
            return Err(SaddleError::Shape(format!(
                "{} coordinates have {} numbers of points",
                coordinates.len(),
                counts.len()
            )));
        }
        if let Some(count) = counts.iter().find(|count| **count < 2) {
            return Err(SaddleError::Invalid(format!(
                "a coordinate needs at least two points, not {count}"
            )));
        }
        let (mut points, mut weights) = (Vec::new(), Vec::new());
        for (coordinate, &count) in coordinates.iter().zip(counts) {
            let [from, to] = coordinate.range();
            match coordinate {
                Coordinate::Line { .. } | Coordinate::Periodic { .. } => {
                    let intervals = match coordinate {
                        Coordinate::Line { .. } => count - 1,
                        _ => count,
                    };
                    let step = (to - from) / intervals as f64;
                    points.push(Array1::from_shape_fn(count, |i| from + step * i as f64));
                    weights.push(Array1::from_elem(count, step));
                }
                Coordinate::Plane { radius, .. } => {
                    let rule = gauss_legendre(count).map_err(|error| {
                        SaddleError::Solver(format!("Gauss-Legendre rule failed: {error}"))
                    })?;
                    points.push(
                        rule.one_plus_x
                            .iter()
                            .map(|above| radius * (0.5 * above).sqrt())
                            .collect(),
                    );
                    weights.push(
                        rule.weights
                            .iter()
                            .map(|weight| 0.25 * radius * radius * weight)
                            .collect(),
                    );
                }
            }
        }
        Ok(Self {
            coordinates: coordinates.to_vec(),
            points,
            weights,
        })
    }

    /// The coordinates.
    #[must_use]
    pub fn coordinates(&self) -> &[Coordinate] {
        &self.coordinates
    }

    /// Number of points of each coordinate.
    #[must_use]
    pub fn counts(&self) -> Vec<usize> {
        self.points.iter().map(Array1::len).collect()
    }

    /// Number of points of the product.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.iter().map(Array1::len).product()
    }

    /// Always false, as each coordinate has two points or more.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Points of the product, one in each row, with a column for each coordinate.
    #[must_use]
    pub fn points(&self) -> Array2<f64> {
        let mut all = Array2::zeros((self.len(), self.points.len()));
        for (axis, own) in self.points.iter().enumerate() {
            self.spread(axis, own, |row, value| all[[row, axis]] = value);
        }
        all
    }

    /// Weight of each point of the product in an integral.
    #[must_use]
    pub fn weights(&self) -> Array1<f64> {
        let mut all = Array1::ones(self.len());
        for (axis, own) in self.weights.iter().enumerate() {
            self.spread(axis, own, |row, value| all[row] *= value);
        }
        all
    }

    pub(super) fn places(&self, coordinate: usize) -> &Array1<f64> {
        &self.points[coordinate]
    }

    /// Points along one coordinate.
    ///
    /// # Errors
    ///
    /// Without a coordinate of this number.
    pub fn along(&self, coordinate: usize) -> Result<&Array1<f64>, SaddleError> {
        self.known(coordinate)?;
        Ok(&self.points[coordinate])
    }

    fn known(&self, coordinate: usize) -> Result<Coordinate, SaddleError> {
        self.coordinates
            .get(coordinate)
            .copied()
            .ok_or_else(|| SaddleError::Shape(format!("there is no coordinate {coordinate}")))
    }

    fn spread(&self, axis: usize, own: &Array1<f64>, mut put: impl FnMut(usize, f64)) {
        let behind: usize = self.points[axis + 1..].iter().map(Array1::len).product();
        for row in 0..self.len() {
            put(row, own[row / behind % own.len()]);
        }
    }

    /// Kinetic energy along one coordinate as a matrix between its points.
    ///
    /// The matrix acts on the values of a wave times the root of their weights.
    /// These weights are equal on a line and on a periodic coordinate, so it acts
    /// on the values themselves there. In a plane it is that of the angular
    /// momentum `momentum`, which the other two kinds leave out. A plane has fewer waves
    /// of a momentum than points; values that belong to none of them get the largest
    /// kinetic energy of those waves.
    ///
    /// # Errors
    ///
    /// Without such a coordinate, or when the points hold no wave of the momentum.
    pub fn kinetic(
        &self,
        coordinate: usize,
        momentum: usize,
        hbar: f64,
    ) -> Result<Array2<f64>, SaddleError> {
        let own = self.known(coordinate)?;
        let count = self.points[coordinate].len();
        let scale = 0.5 * hbar * hbar / own.mass();
        match own {
            Coordinate::Line { .. } => {
                let step = self.weights[coordinate][0];
                let scale = scale / (step * step);
                Ok(Array2::from_shape_fn((count, count), |(i, j)| {
                    let apart = i.abs_diff(j);
                    match apart {
                        0 => scale * PI * PI / 3.0,
                        _ => alternating(apart) * 2.0 * scale / (apart as f64).powi(2),
                    }
                }))
            }
            Coordinate::Periodic { .. } => {
                let scale = scale * (2.0 * PI / own.length()).powi(2);
                let n = count as f64;
                let by_distance: Vec<f64> = (0..count)
                    .map(|apart| {
                        let (sine, cosine) = sincospi_certified(apart as f64 / n);
                        match (apart, count % 2) {
                            (0, 0) => scale * (n * n + 2.0) / 12.0,
                            (0, _) => scale * (n * n - 1.0) / 12.0,
                            (_, 0) => alternating(apart) * scale * 0.5 / (sine * sine),
                            _ => alternating(apart) * scale * 0.5 * cosine / (sine * sine),
                        }
                    })
                    .collect();
                Ok(Array2::from_shape_fn((count, count), |(i, j)| {
                    by_distance[i.abs_diff(j)]
                }))
            }
            Coordinate::Plane { .. } => {
                let functions = self.plane_functions(coordinate, momentum, hbar, f64::INFINITY)?;
                // The points outnumber the functions. What is left over gets the largest
                // kinetic energy, as with zero it would be a level of the potential alone.
                let most = functions.kinetic.iter().copied().fold(0.0, f64::max);
                let scaled = &functions.values * &functions.kinetic.mapv(|own| own - most);
                let mut matrix = scaled.dot(&functions.values.t());
                matrix.diag_mut().mapv_inplace(|own| own + most);
                Ok(matrix)
            }
        }
    }

    /// First derivative along a line or a periodic coordinate as a matrix between
    /// its points.
    ///
    /// # Errors
    ///
    /// Without such a coordinate, and for a plane, where the derivative takes a
    /// wave to another angular momentum.
    pub fn derivative(&self, coordinate: usize) -> Result<Array2<f64>, SaddleError> {
        let own = self.known(coordinate)?;
        let count = self.points[coordinate].len();
        let of: Box<dyn Fn(usize) -> f64> = match own {
            Coordinate::Line { .. } => {
                let step = self.weights[coordinate][0];
                Box::new(move |apart| alternating(apart) / (step * apart as f64))
            }
            Coordinate::Periodic { .. } => {
                let scale = PI / own.length();
                Box::new(move |apart| {
                    let (sine, cosine) = sincospi_certified(apart as f64 / count as f64);
                    let over = if count.is_multiple_of(2) { cosine } else { 1.0 };
                    alternating(apart) * scale * over / sine
                })
            }
            Coordinate::Plane { .. } => {
                return Err(SaddleError::Invalid(
                    "a plane has no matrix of a first derivative within one angular momentum"
                        .into(),
                ));
            }
        };
        Ok(Array2::from_shape_fn((count, count), |(i, j)| {
            match i.cmp(&j) {
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => of(i - j),
                std::cmp::Ordering::Less => -of(j - i),
            }
        }))
    }

    /// Functions of a plane that diagonalize its kinetic energy, up to `highest`.
    pub(super) fn plane_functions(
        &self,
        coordinate: usize,
        momentum: usize,
        hbar: f64,
        highest: f64,
    ) -> Result<Functions, SaddleError> {
        let Coordinate::Plane { radius, mass } = self.coordinates[coordinate] else {
            return Err(SaddleError::Invalid("the coordinate is no plane".into()));
        };
        let points = &self.points[coordinate];
        let weights = &self.weights[coordinate];
        let size = plane_size(points.len(), momentum);
        if size == 0 {
            return Err(SaddleError::Invalid(format!(
                "{} points hold no wave of the angular momentum {momentum}",
                points.len()
            )));
        }
        let (mut values, mut slopes) = polynomials(points, radius, momentum, size);
        let mut around = values.clone();
        for (i, (r, weight)) in points.iter().zip(weights).enumerate() {
            let root = weight.sqrt();
            values.row_mut(i).mapv_inplace(|own| root * own);
            slopes.row_mut(i).mapv_inplace(|own| root * own);
            around
                .row_mut(i)
                .mapv_inplace(|own| root * momentum as f64 / r * own);
        }
        let solve = |slopes: &Array2<f64>, around: &Array2<f64>| {
            let mut matrix = slopes.t().dot(slopes) + around.t().dot(around);
            matrix.mapv_inplace(|own| 0.5 * hbar * hbar / mass * own);
            faer_eigh(&matrix)
        };
        let (kinetic, turn) = solve(&slopes, &around)?;
        let kept = kinetic
            .iter()
            .take_while(|own| **own <= highest)
            .count()
            .max(1);
        // The largest energy of all polynomials grows with the fourth power of their number,
        // and so does the rounding error. Among the functions that are kept it is `highest`.
        let turn = turn.slice(ndarray::s![.., ..kept]);
        let (kinetic, last) = solve(&slopes.dot(&turn), &around.dot(&turn))?;
        Ok(Functions {
            values: values.dot(&turn).dot(&last),
            kinetic,
        })
    }

    /// The matrix that takes the values of a wave at the points of a coordinate to
    /// those at `places`.
    pub(super) fn between(
        &self,
        coordinate: usize,
        momentum: usize,
        places: ndarray::ArrayView1<f64>,
    ) -> Array2<f64> {
        let own = self.coordinates[coordinate];
        let points = &self.points[coordinate];
        let count = points.len();
        match own {
            Coordinate::Line { from, to, .. } => {
                let step = self.weights[coordinate][0];
                Array2::from_shape_fn((places.len(), count), |(p, i)| {
                    let apart = (places[p] - points[i]) / step;
                    if places[p] < from - step || places[p] > to + step {
                        0.0
                    } else if apart == 0.0 {
                        1.0
                    } else {
                        sinpi_certified(apart) / (PI * apart)
                    }
                })
            }
            Coordinate::Periodic { .. } => {
                let n = count as f64;
                Array2::from_shape_fn((places.len(), count), |(p, i)| {
                    let turns = (places[p] - points[i]) / own.length();
                    let turns = turns - turns.round();
                    let (sine, cosine) = sincospi_certified(turns);
                    if sine == 0.0 {
                        return 1.0;
                    }
                    let over = if count.is_multiple_of(2) { cosine } else { 1.0 };
                    sinpi_certified(n * turns) * over / (n * sine)
                })
            }
            Coordinate::Plane { radius, .. } => {
                let size = plane_size(count, momentum);
                let inside = places.mapv(|r| r.abs().min(radius));
                let (there, _) = polynomials(&inside, radius, momentum, size);
                let (here, _) = polynomials(points, radius, momentum, size);
                let mut all = there.dot(&here.t());
                for (mut column, weight) in
                    all.axis_iter_mut(Axis(1)).zip(&self.weights[coordinate])
                {
                    column.mapv_inplace(|own| own * weight);
                }
                all
            }
        }
    }

    /// Rows of `points` have to have a finite value for each coordinate.
    pub(super) fn check_places(&self, places: ArrayView2<f64>) -> Result<(), SaddleError> {
        if places.ncols() != self.coordinates.len() {
            return Err(SaddleError::Shape(format!(
                "places have {} columns for {} coordinates",
                places.ncols(),
                self.coordinates.len()
            )));
        }
        if places.iter().any(|x| !x.is_finite()) {
            return Err(SaddleError::NonFinite("a place of a wave"));
        }
        Ok(())
    }
}

fn alternating(apart: usize) -> f64 {
    if apart.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Orthonormal functions at the points of a coordinate, in the columns, with the
/// roots of the weights in their values.
pub(super) struct Functions {
    pub values: Array2<f64>,
    pub kinetic: Array1<f64>,
}

/// Number of functions whose kinetic energy `points` Gauss-Legendre points integrate
/// exactly.
fn plane_size(points: usize, momentum: usize) -> usize {
    (2 * points - 1).saturating_sub(momentum) / 2
}

/// The functions `u^(l/2) (1 - u) p_k(u)` of `u = (r/R)^2` at each radius, and their
/// derivatives in `r`. The `p_k` are the Jacobi polynomials that make them
/// orthonormal with the weight `r dr`.
fn polynomials(
    radii: &Array1<f64>,
    radius: f64,
    momentum: usize,
    size: usize,
) -> (Array2<f64>, Array2<f64>) {
    let l = momentum as f64;
    let (alpha, beta) = (2.0, l);
    let middle = |k: f64| {
        let sum = 2.0 * k + alpha + beta;
        0.5 + 0.5 * (beta * beta - alpha * alpha) / (sum * (sum + 2.0))
    };
    let beside = |k: f64| {
        let sum = 2.0 * k + alpha + beta;
        let square = 4.0 * k * (k + alpha) * (k + beta) * (k + alpha + beta)
            / (sum * sum * (sum + 1.0) * (sum - 1.0));
        0.5 * square.sqrt()
    };
    let norm = ((l + 1.0) * (l + 2.0) * (l + 3.0)).sqrt() / radius;
    let mut values = Array2::zeros((radii.len(), size));
    let mut slopes = Array2::zeros((radii.len(), size));
    for (i, r) in radii.iter().enumerate() {
        let x = r / radius;
        let u = x * x;
        let rest = (1.0 - x) * (1.0 + x);
        // `lower` is `x^(l-1)`, which a slope at the origin needs for `l = 1`.
        let power = |exponent: usize| x.powi(i32::try_from(exponent).unwrap_or(i32::MAX));
        let (whole, lower) = match momentum {
            0 => (1.0, 0.0),
            _ => (power(momentum), power(momentum - 1)),
        };
        let (mut before, mut own) = (0.0, norm);
        let (mut slope_before, mut slope) = (0.0, 0.0);
        for k in 0..size {
            values[[i, k]] = whole * rest * own;
            slopes[[i, k]] =
                (l * lower * rest * own + 2.0 * x * whole * (rest * slope - own)) / radius;
            let (middle, below, above) = (
                middle(k as f64),
                if k == 0 { 0.0 } else { beside(k as f64) },
                beside(k as f64 + 1.0),
            );
            let next = ((u - middle) * own - below * before) / above;
            let slope_next = (own + (u - middle) * slope - below * slope_before) / above;
            (before, own) = (own, next);
            (slope_before, slope) = (slope, slope_next);
        }
    }
    (values, slopes)
}
