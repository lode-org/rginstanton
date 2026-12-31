//! The waves of the levels on their grid.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::Found;
use super::grid::VibrationGrid;
use crate::SaddleError;

/// Waves of levels, in the order of the levels.
///
/// Each wave has the norm one with [`VibrationGrid::weights`]. In a plane it is the factor of
/// the distance, and the state is this factor times `exp(i l phi) / sqrt(2 pi)`.
#[derive(Clone, Debug, PartialEq)]
pub struct VibrationStates {
    grid: VibrationGrid,
    momenta: Vec<usize>,
    /// The waves at the points, a column for each level.
    waves: Array2<f64>,
}

impl VibrationStates {
    pub(super) fn new(grid: &VibrationGrid, found: &mut [Found]) -> Self {
        let mut waves = Array2::zeros((grid.len(), found.len()));
        let roots = grid.weights().mapv(f64::sqrt);
        for (mut column, own) in waves.axis_iter_mut(Axis(1)).zip(found.iter_mut()) {
            let amplitudes = Array1::from(own.amplitudes.take().unwrap_or_default());
            // The sign of a wave is free. Its largest value is positive here.
            let largest =
                (amplitudes.iter()).fold(0.0_f64, |a, b| if b.abs() > a.abs() { *b } else { a });
            column.assign(&(amplitudes / &roots * largest.signum()));
        }
        Self {
            grid: grid.clone(),
            momenta: found.iter().map(|own| own.momentum).collect(),
            waves,
        }
    }

    /// The grid of the waves.
    #[must_use]
    pub fn grid(&self) -> &VibrationGrid {
        &self.grid
    }

    /// Angular momentum of each level.
    #[must_use]
    pub fn momenta(&self) -> &[usize] {
        &self.momenta
    }

    /// The waves at the points of the grid, a row for each point and a column for each
    /// level.
    #[must_use]
    pub fn waves(&self) -> ArrayView2<'_, f64> {
        self.waves.view()
    }

    /// The waves at other places, a row for each place and a column for each level.
    ///
    /// This is the wave that the functions of the grid have there, and zero behind the
    /// ends of a line. Below the error of the levels its tail has no meaning.
    ///
    /// # Errors
    ///
    /// When a place has another number of coordinates or is not finite.
    pub fn at(&self, places: ArrayView2<f64>) -> Result<Array2<f64>, SaddleError> {
        self.grid.check_places(places)?;
        let mut all = Array2::zeros((places.nrows(), self.momenta.len()));
        let coordinates = self.grid.coordinates().len();
        let mut momenta = self.momenta.clone();
        momenta.sort_unstable();
        momenta.dedup();
        for momentum in momenta {
            let levels: Vec<usize> = (0..self.momenta.len())
                .filter(|level| self.momenta[*level] == momentum)
                .collect();
            let own = self.waves.select(Axis(1), &levels);
            let between: Vec<Array2<f64>> = (0..coordinates)
                .map(|axis| self.grid.between(axis, momentum, places.column(axis)))
                .collect();
            for (place, mut row) in all.axis_iter_mut(Axis(0)).enumerate() {
                let mut left = Array1::ones(1);
                for between in &between {
                    left = outer(left.view(), between.row(place));
                }
                for (level, value) in levels.iter().zip(left.dot(&own)) {
                    row[*level] = value;
                }
            }
        }
        Ok(all)
    }

    /// The elements `<i| D |j>` between these states in the rows and the `other` ones in
    /// the columns, where `D` has the value `operator` at each point. Without an
    /// `operator` they are the overlaps.
    ///
    /// The other states can be those of another potential. Two states of a plane with
    /// different momenta have the element zero, as `D` depends on the distance only.
    ///
    /// # Errors
    ///
    /// When the two grids are not the same, or `operator` has another length.
    pub fn elements(
        &self,
        other: &Self,
        operator: Option<ArrayView1<f64>>,
    ) -> Result<Array2<f64>, SaddleError> {
        let same = |a: &VibrationGrid, b: &VibrationGrid| {
            let places = |grid: &VibrationGrid| -> Vec<(f64, f64, bool)> {
                (grid.coordinates().iter())
                    .map(|own| (own.range()[0], own.range()[1], own.is_plane()))
                    .collect()
            };
            a.counts() == b.counts() && places(a) == places(b)
        };
        if !same(&self.grid, &other.grid) {
            return Err(SaddleError::Shape(format!(
                "states on grids of {:?} and {:?} points have no elements between them. Give both \
                 potentials at the points of one grid",
                self.grid.counts(),
                other.grid.counts()
            )));
        }
        let mut weights = self.grid.weights();
        if let Some(operator) = operator {
            if operator.len() != weights.len() {
                return Err(SaddleError::Shape(format!(
                    "an operator has {} values for {} points",
                    operator.len(),
                    weights.len()
                )));
            }
            weights *= &operator;
        }
        let weighted = &other.waves * &weights.insert_axis(Axis(1));
        let mut elements = self.waves.t().dot(&weighted);
        for ((i, j), own) in elements.indexed_iter_mut() {
            if self.momenta[i] != other.momenta[j] {
                *own = 0.0;
            }
        }
        Ok(elements)
    }
}

/// Products of all pairs, with the second factor running fastest.
fn outer(a: ArrayView1<f64>, b: ArrayView1<f64>) -> Array1<f64> {
    (a.iter())
        .flat_map(|a| b.iter().map(move |b| a * b))
        .collect()
}
