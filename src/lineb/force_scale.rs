//! The work of the forces along a path against the change of the energy.

/// Largest deviation of the scale from 1 on a measured path. Errors of 3e-4
/// hartree per bohr on barriers from 0.002 hartree moved it by less than 0.02.
pub(super) const LIMIT: f64 = 0.2;

pub(super) fn is_wrong(scale: f64) -> bool {
    (scale - 1.0).abs() > LIMIT
}

/// Work per change of the energy: 1 for forces that are the gradient.
///
/// It is `k` of the least-squares fit `work = k V + b λ + c` over the images.
/// The term in `λ` takes up a constant error of the forces along the path,
/// whose work can be as large as a low barrier. `work` is summed from the first
/// image, and `None` stands for a band without a barrier.
pub(super) fn force_scale(place: &[f64], energy: &[f64], work: &[f64]) -> Option<f64> {
    let n = place.len();
    let chord = |i: usize| place[i] - place[i - 1];
    let weight: Vec<f64> = (0..n)
        .map(|i| {
            let before = if i > 0 { chord(i) } else { 0.0 };
            let after = if i + 1 < n { chord(i + 1) } else { 0.0 };
            before + after
        })
        .collect();
    let dot = |a: &[f64], b: &[f64]| -> f64 { (0..n).map(|i| weight[i] * a[i] * b[i]).sum() };
    let centred = |values: &[f64]| -> Vec<f64> {
        let mean = dot(values, &vec![1.0; n]) / weight.iter().sum::<f64>();
        values.iter().map(|v| v - mean).collect()
    };
    let place = centred(place);
    let mut barrier = centred(energy);
    let tilt = dot(&barrier, &place) / dot(&place, &place);
    for (v, s) in barrier.iter_mut().zip(&place) {
        *v -= tilt * s;
    }
    let scale = dot(&barrier, work) / dot(&barrier, &barrier);
    scale.is_finite().then_some(scale)
}

/// What a wrong scale says to the caller.
pub(super) fn mismatch(scale: f64, place: &str) -> String {
    format!(
        "the forces do not match the energies: their work along {place} is {scale:.4} times the change of the energy, where 1 is right. Check the unit and the sign of the forces"
    )
}
