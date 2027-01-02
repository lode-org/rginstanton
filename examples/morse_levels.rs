//! Vibrational levels of a diatomic molecule against the exact ones of its Morse curve.
//!
//! The curve is close to that of hydrogen, in atomic units.
use ndarray::ArrayView2;
use rginstanton::{Coordinate, SaddleError, Vibration, VibrationPotential};

const DEPTH: f64 = 0.174_49;
const STEEPNESS: f64 = 1.027_64;
const BOND: f64 = 1.401;
const REDUCED_MASS: f64 = 918.076;

fn exact(n: usize) -> f64 {
    let quantum = STEEPNESS * (2.0 * DEPTH / REDUCED_MASS).sqrt() * (n as f64 + 0.5);
    quantum - quantum * quantum / (4.0 * DEPTH)
}

fn main() -> Result<(), SaddleError> {
    let stretch = Vibration::new(&[Coordinate::line(0.1, 14.0, REDUCED_MASS)], 1.0)?;
    let mut curve = |lengths: ArrayView2<f64>| {
        let morse = |r: f64| DEPTH * (1.0 - (-STEEPNESS * (r - BOND)).exp()).powi(2);
        Ok(lengths.column(0).mapv(morse))
    };
    let found = stretch.lowest(VibrationPotential::Function(&mut curve), 12)?;

    println!(" n  level (Hartree)      exact (Hartree)      difference  error");
    let mut farthest = 0.0_f64;
    for (n, level) in found.levels.iter().enumerate() {
        let off = (level.energy - exact(n)).abs();
        assert!(off <= level.error, "the error of level {n} is too small");
        farthest = farthest.max(off);
        println!(
            "{n:2}  {:.15}    {:.15}    {off:.1e}     {:.1e}",
            level.energy,
            exact(n),
            level.error
        );
    }
    println!("Largest difference {farthest:.1e}, and each error holds its difference.");
    println!(
        "{} points on the last grid, {} energies in all",
        found.counts[0], found.evaluations
    );
    Ok(())
}
