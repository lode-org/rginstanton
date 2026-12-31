//! The lowest levels of one grid.

use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2, Axis};
use rgmin::{DeflatedPair, ExtremePairsConfig, lanczos_extreme_pairs};
use rgsaddle::faer_eigh;

use super::grid::Functions;
use crate::SaddleError;

pub(super) enum Along {
    /// Kinetic energy between the points.
    Points(Array2<f64>),
    /// Functions of the points that diagonalize it.
    Functions(Functions),
}

impl Along {
    fn size(&self) -> usize {
        match self {
            Self::Points(matrix) => matrix.nrows(),
            Self::Functions(functions) => functions.kinetic.len(),
        }
    }
}

/// `sum_a T_a + V` on a product grid, applied without its matrix.
pub(super) struct Operator<'a> {
    pub along: Vec<Along>,
    /// At each point, above the lowest one.
    pub potential: &'a [f64],
    /// Points that are not in a wall. A grid with functions has all of them.
    pub kept: Option<&'a [usize]>,
    /// Upper bound of the largest level.
    pub highest: f64,
}

/// The matrix `by` on one axis of a tensor.
fn turn(by: ArrayView2<f64>, shape: &mut [usize], axis: usize, tensor: &[f64]) -> Vec<f64> {
    let before: usize = shape[..axis].iter().product();
    let behind: usize = shape[axis + 1..].iter().product();
    let (to, from) = by.dim();
    debug_assert_eq!(from, shape[axis]);
    shape[axis] = to;
    let mut out = vec![0.0; before * to * behind];
    let view = |data, rows, columns| {
        ArrayView2::from_shape((rows, columns), data).expect("a block has its own length")
    };
    if behind == 1 {
        let mut out = ArrayViewMut2::from_shape((before, to), &mut out[..])
            .expect("a block has its own length");
        general_mat_mul(1.0, &view(tensor, before, from), &by.t(), 0.0, &mut out);
        return out.iter().copied().collect();
    }
    for (own, out) in tensor
        .chunks_exact(from * behind)
        .zip(out.chunks_exact_mut(to * behind))
    {
        let mut out =
            ArrayViewMut2::from_shape((to, behind), out).expect("a block has its own length");
        general_mat_mul(1.0, &by, &view(own, from, behind), 0.0, &mut out);
    }
    out
}

impl Operator<'_> {
    fn shape(&self) -> Vec<usize> {
        self.along.iter().map(Along::size).collect()
    }

    pub fn len(&self) -> usize {
        match self.kept {
            Some(kept) => kept.len(),
            None => self.shape().iter().product(),
        }
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let shape = self.shape();
        let whole;
        let full = match self.kept {
            None => x,
            Some(kept) => {
                let mut all = vec![0.0; self.potential.len()];
                for (place, own) in kept.iter().zip(x) {
                    all[*place] = *own;
                }
                whole = all;
                &whole[..]
            }
        };
        let mut out = vec![0.0; full.len()];
        for (axis, along) in self.along.iter().enumerate() {
            match along {
                Along::Points(matrix) => {
                    let part = turn(matrix.view(), &mut shape.clone(), axis, full);
                    out.iter_mut().zip(part).for_each(|(sum, own)| *sum += own);
                }
                Along::Functions(functions) => {
                    let behind: usize = shape[axis + 1..].iter().product();
                    for (i, (sum, own)) in out.iter_mut().zip(full).enumerate() {
                        *sum += functions.kinetic[i / behind % shape[axis]] * own;
                    }
                }
            }
        }
        let mut at_points = self.at_points(full);
        for (own, energy) in at_points.iter_mut().zip(self.potential) {
            *own *= energy;
        }
        let mut shape: Vec<usize> = (self.along.iter())
            .map(|along| match along {
                Along::Points(matrix) => matrix.nrows(),
                Along::Functions(functions) => functions.values.nrows(),
            })
            .collect();
        for (axis, along) in self.along.iter().enumerate() {
            if let Along::Functions(functions) = along {
                at_points = turn(functions.values.t(), &mut shape, axis, &at_points);
            }
        }
        out.iter_mut()
            .zip(at_points)
            .for_each(|(sum, own)| *sum += own);
        match self.kept {
            None => y.copy_from_slice(&out),
            Some(kept) => {
                for (y, place) in y.iter_mut().zip(kept) {
                    *y = out[*place];
                }
            }
        }
    }

    fn at_points(&self, full: &[f64]) -> Vec<f64> {
        let mut shape = self.shape();
        let mut values = full.to_vec();
        for (axis, along) in self.along.iter().enumerate() {
            if let Along::Functions(functions) = along {
                values = turn(functions.values.view(), &mut shape, axis, &values);
            }
        }
        values
    }

    /// Values at all points of the grid, times the roots of the weights.
    pub fn values(&self, vector: ArrayView1<f64>) -> Vec<f64> {
        match self.kept {
            None => self.at_points(&vector.to_vec()),
            Some(kept) => {
                let mut all = vec![0.0; self.potential.len()];
                for (place, own) in kept.iter().zip(vector) {
                    all[*place] = *own;
                }
                all
            }
        }
    }

    fn matrix(&self) -> Array2<f64> {
        let size = self.len();
        let mut matrix = Array2::zeros((size, size));
        let mut unit = vec![0.0; size];
        let mut out = vec![0.0; size];
        for (i, mut row) in matrix.axis_iter_mut(Axis(0)).enumerate() {
            unit[i] = 1.0;
            self.apply(&unit, &mut out);
            unit[i] = 0.0;
            row.assign(&ArrayView1::from(&out));
        }
        matrix
    }
}

/// Which levels of a grid are asked for: all below an energy, and at least a number.
#[derive(Clone, Copy, Debug)]
pub(super) struct Wanted {
    pub count: usize,
    pub below: f64,
    /// Energy where the last of the `count` levels is expected.
    pub expected: f64,
    /// Expected number of levels.
    pub number: usize,
    /// Largest residual.
    pub tolerance: f64,
    /// Largest size whose matrix is built.
    pub dense: usize,
}

/// Levels in ascending order with their vectors in the columns.
pub(super) struct Pairs {
    pub energies: Array1<f64>,
    pub vectors: Array2<f64>,
    pub residuals: Vec<f64>,
}

impl Pairs {
    fn first(self, wanted: &Wanted) -> Self {
        let below = self.energies.iter().take_while(|own| **own < wanted.below);
        let kept = below.count().max(wanted.count).min(self.energies.len());
        Self {
            energies: self.energies.slice(ndarray::s![..kept]).to_owned(),
            vectors: self.vectors.slice(ndarray::s![.., ..kept]).to_owned(),
            residuals: self.residuals[..kept].to_vec(),
        }
    }
}

/// The matrix is worth its cost for a larger grid when so many of its levels are asked
/// for that the Lanczos vectors take as much room.
const MANY: usize = 8;

pub(super) fn solve(operator: &Operator<'_>, wanted: &Wanted) -> Result<Pairs, SaddleError> {
    let size = operator.len();
    let many = size <= 8 * wanted.dense && MANY * wanted.number > size;
    if size <= wanted.dense || many {
        let (energies, vectors) = faer_eigh(&operator.matrix())?;
        let residuals = vec![0.0; energies.len()];
        let all = Pairs {
            energies,
            vectors,
            residuals,
        };
        return Ok(all.first(wanted));
    }
    by_lanczos(operator, wanted)
}

/// Rounds that may pass without a level or without convergence.
const MOST_ROUNDS: usize = 60;

fn by_lanczos(operator: &Operator<'_>, wanted: &Wanted) -> Result<Pairs, SaddleError> {
    let size = operator.len();
    let mut limit = wanted.below.max(wanted.expected);
    let mut found: Vec<Vec<f64>> = Vec::new();
    let mut subspace = 2 * wanted.number + 60;
    let failed = |why: String| SaddleError::Solver(format!("the levels of the grid failed: {why}"));
    let mut rounds = 0;
    loop {
        rounds += 1;
        if rounds > MOST_ROUNDS {
            return Err(failed(format!("no end after {MOST_ROUNDS} rounds")));
        }
        let mut shifted = |x: &[f64], y: &mut [f64]| {
            operator.apply(x, y);
            y.iter_mut().zip(x).for_each(|(y, x)| *y -= limit * x);
            Ok(())
        };
        let config = ExtremePairsConfig::default()
            .with_neg_abs_tol(wanted.tolerance)
            .with_neg_log_tol(f64::MAX)
            .with_pos_residual_tol(f64::MAX)
            .with_subspace_dim(subspace.min(size))
            .with_max_restarts(40)
            .with_seed(rounds as u64);
        let report = lanczos_extreme_pairs(size, &mut shifted, &found, config);
        let report = match report {
            Ok(report) if report.converged || report.span_exhausted => report,
            other if subspace >= size => {
                return Err(failed(match other {
                    Ok(_) => "the largest subspace did not converge".into(),
                    Err(error) => error.to_string(),
                }));
            }
            _ => {
                subspace *= 2;
                continue;
            }
        };
        // One run finds one vector of each set of equal levels. The next one, orthogonal
        // to all that are known, finds another until none is left.
        let new = report.negative.len();
        found.extend(
            report
                .negative
                .into_iter()
                .map(|pair: DeflatedPair| pair.vector),
        );
        if new > 0 {
            continue;
        }
        if found.len() >= wanted.count.min(size) {
            break;
        }
        limit += (2.0 * report.min_positive_ritz).max(0.25 * limit.abs());
        limit = limit.min(2.0 * operator.highest);
    }
    refined(operator, found).map(|all| all.first(wanted))
}

/// Levels of the operator between the vectors, with their residuals.
fn refined(operator: &Operator<'_>, found: Vec<Vec<f64>>) -> Result<Pairs, SaddleError> {
    let (size, number) = (operator.len(), found.len());
    if number == 0 {
        return Ok(Pairs {
            energies: Array1::zeros(0),
            vectors: Array2::zeros((size, 0)),
            residuals: Vec::new(),
        });
    }
    let mut basis = Array2::zeros((number, size));
    for (mut row, vector) in basis.axis_iter_mut(Axis(0)).zip(&found) {
        row.assign(&ArrayView1::from(vector));
    }
    let applied = |basis: &Array2<f64>| {
        let mut all = Array2::zeros((number, size));
        let mut out = vec![0.0; size];
        for (row, mut to) in basis.axis_iter(Axis(0)).zip(all.axis_iter_mut(Axis(0))) {
            operator.apply(&row.to_vec(), &mut out);
            to.assign(&ArrayView1::from(&out));
        }
        all
    };
    // Whitening twice makes the vectors orthonormal to rounding.
    for _ in 0..2 {
        let (squares, directions) = faer_eigh(&basis.dot(&basis.t()))?;
        let mut turned = directions.t().dot(&basis);
        for (mut row, square) in turned.axis_iter_mut(Axis(0)).zip(&squares) {
            row.mapv_inplace(|own| own / square.sqrt());
        }
        basis = turned;
    }
    let image = applied(&basis);
    let (energies, directions) = faer_eigh(&basis.dot(&image.t()))?;
    let vectors = directions.t().dot(&basis);
    let images = directions.t().dot(&image);
    let residuals = (0..number)
        .map(|k| {
            let rest = &images.row(k) - &(&vectors.row(k) * energies[k]);
            rest.dot(&rest).sqrt()
        })
        .collect();
    Ok(Pairs {
        energies,
        vectors: vectors.t().to_owned(),
        residuals,
    })
}
