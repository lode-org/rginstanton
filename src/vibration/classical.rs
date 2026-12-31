//! How many levels a potential has below an energy, by its classical phase space.
//!
//! This count chooses the first grid and the highest level of a partition function.
//! It gives no level.

use std::f64::consts::PI;

use ndarray::ArrayView1;
use rgmin::root::bisect;
use rgsafemath_core::{erfc_certified, exp_certified, sum2};

use super::grid::{Coordinate, VibrationGrid};
use crate::SaddleError;

pub(super) struct Classical {
    /// Energies above `lowest` and shares of the range, without the walls.
    cells: Vec<(f64, f64)>,
    pub lowest: f64,
    dimensions: usize,
    /// Phase space of the range for a kinetic energy of one, in quanta.
    volume: f64,
}

impl Classical {
    /// Places of a survey. None is at an end, where a potential can be infinite.
    pub fn places(
        coordinates: &[Coordinate],
        counts: &[usize],
    ) -> Result<VibrationGrid, SaddleError> {
        let inner: Vec<Coordinate> = coordinates
            .iter()
            .zip(counts)
            .map(|(own, count)| match own {
                Coordinate::Line { from, to, mass } => {
                    let half = 0.5 * (to - from) / *count as f64;
                    Coordinate::line(from + half, to - half, *mass)
                }
                _ => *own,
            })
            .collect();
        VibrationGrid::new(&inner, counts)
    }

    pub fn new(
        coordinates: &[Coordinate],
        energies: ArrayView1<f64>,
        weights: ArrayView1<f64>,
        hbar: f64,
    ) -> Result<Self, SaddleError> {
        let lowest = energies.fold(f64::INFINITY, |low, own| low.min(*own));
        if !lowest.is_finite() {
            return Err(SaddleError::Invalid(
                "the potential is a wall in the whole range".into(),
            ));
        }
        let mut dimensions = 0;
        let mut volume = 1.0;
        for own in coordinates {
            let unit = (2.0 * own.mass()).sqrt() / (2.0 * PI * hbar);
            if own.is_plane() {
                dimensions += 2;
                volume *= PI * (own.length() * unit).powi(2);
            } else {
                dimensions += 1;
                volume *= own.length() * unit;
            }
        }
        // Volume of the ball of radius one.
        volume *= [2.0, PI, 4.0 * PI / 3.0, 0.5 * PI * PI][dimensions - 1];
        let whole = weights.sum();
        Ok(Self {
            cells: (energies.iter().zip(weights))
                .map(|(own, weight)| (own - lowest, weight / whole))
                .filter(|(height, _)| height.is_finite())
                .collect(),
            lowest,
            dimensions,
            volume,
        })
    }

    /// Number of levels below `energy`.
    pub fn count(&self, energy: f64) -> f64 {
        let top = energy - self.lowest;
        let sum: f64 = (self.cells.iter())
            .filter(|(height, _)| *height < top)
            .map(|(height, share)| share * self.power(top - height))
            .sum();
        self.volume * sum
    }

    fn power(&self, kinetic: f64) -> f64 {
        let whole = kinetic.powi((self.dimensions / 2) as i32);
        match self.dimensions % 2 {
            0 => whole,
            _ => whole * kinetic.sqrt(),
        }
    }

    /// Energy below which there are `count` levels.
    pub fn energy(&self, count: f64) -> Result<f64, SaddleError> {
        let mut top = 1.0;
        while self.count(self.lowest + top) > count && top > f64::MIN_POSITIVE {
            top *= 0.5;
        }
        while self.count(self.lowest + top) < count {
            top *= 2.0;
            if !top.is_finite() {
                return Err(SaddleError::NonFinite("the energy of the first grid"));
            }
        }
        let height = bisect(
            |height| Ok::<_, SaddleError>(self.count(self.lowest + height) - count),
            0.0,
            top,
        )
        .map_err(|error| SaddleError::Solver(format!("no energy for the first grid: {error}")))?;
        Ok(self.lowest + height)
    }

    /// Part of the partition function from the levels above `energy`, over
    /// `exp(-beta * lowest)`.
    pub fn above(&self, energy: f64, beta: f64) -> f64 {
        let top = energy - self.lowest;
        let gamma = [0.5 * PI.sqrt(), 1.0, 0.75 * PI.sqrt(), 2.0][self.dimensions - 1];
        let scale = self.volume * gamma / self.power(beta);
        let parts: Vec<f64> = (self.cells.iter())
            .map(|(height, share)| {
                let above = self.gamma_above(beta * (top - height).max(0.0));
                share * exp_certified(-beta * height) * above
            })
            .collect();
        scale * sum2(&parts)
    }

    /// Regularized incomplete gamma function `Q(d/2, x)`.
    fn gamma_above(&self, x: f64) -> f64 {
        let decay = exp_certified(-x);
        let root = x.sqrt();
        match self.dimensions {
            1 => erfc_certified(root),
            2 => decay,
            3 => erfc_certified(root) + 2.0 * root / PI.sqrt() * decay,
            _ => (1.0 + x) * decay,
        }
    }
}
