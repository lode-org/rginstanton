//! Use an existing rgpot engine handle, including its native result cache.
use crate::{PointSurface, SaddleError};
use ndarray::{Array1, ArrayView1};
use rgpot_core::engine::{EngineCacheCounts, EnginePotential, EngineRequest};
use std::sync::Mutex;

/// A potential for one fixed atom ordering and periodic cell.
/// Positions are Cartesian Å and the callback returns eV and eV/Å.
pub struct RgpotSurface {
    engine: Mutex<EnginePotential>,
    atomic_numbers: Vec<i32>,
    cell: [f64; 9],
}

impl RgpotSurface {
    /// Keep the engine's configuration and cache across all solver evaluations.
    pub fn new(
        engine: EnginePotential,
        atomic_numbers: Vec<i32>,
        cell: [f64; 9],
    ) -> Result<Self, SaddleError> {
        if atomic_numbers.is_empty()
            || atomic_numbers.iter().any(|&z| z <= 0)
            || !cell.iter().all(|v| v.is_finite())
        {
            return Err(SaddleError::Invalid(
                "expected positive atomic numbers and finite cell vectors".into(),
            ));
        }
        Ok(Self {
            engine: Mutex::new(engine),
            atomic_numbers,
            cell,
        })
    }

    /// Return rgpot's per-handle computed and served counters.
    pub fn cache_counts(&self) -> Result<EngineCacheCounts, SaddleError> {
        self.engine
            .lock()
            .map_err(|_| SaddleError::Surface("rgpot engine lock poisoned".into()))?
            .cache_counts()
            .map_err(|e| SaddleError::Surface(e.to_string()))
    }
}

impl PointSurface for RgpotSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if x.len() != 3 * self.atomic_numbers.len() {
            return Err(SaddleError::Shape(
                "rgpot coordinates must contain three entries per atom".into(),
            ));
        }
        let contiguous = x.as_standard_layout();
        let positions: std::borrow::Cow<'_, [f64]> = match contiguous.as_slice() {
            Some(slice) => std::borrow::Cow::Borrowed(slice),
            None => std::borrow::Cow::Owned(contiguous.iter().copied().collect()),
        };
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &self.atomic_numbers,
            box_matrix: &self.cell,
        };
        let mut engine = self
            .engine
            .lock()
            .map_err(|_| SaddleError::Surface("rgpot engine lock poisoned".into()))?;
        let result = engine
            .force(&request)
            .map_err(|e| SaddleError::Surface(e.to_string()))?;
        Ok((result.energy, -Array1::from(result.forces)))
    }
}
