//! The clock of an end chord whose energies carry noise.
//!
//! Next to a turning knot `V − E` is a difference of two nearly equal energies.
//! An error `δV` in `V` moves the integrand `1/σ` by `δV/σ²` of itself, and
//! where that exceeds what the quadrature allows, no halving makes two
//! estimates of a duration agree. Here the panel at the knot comes from the
//! energy at its inner end, and the other pieces allow for the noise.

use std::f64::consts::SQRT_2;

use rgsafemath_core::{atan_certified, atanh_certified};

use super::{EndChord, Level, Sample, TimeKnot, end_rate, energy_roundoff};
use crate::error::SaddleError;
use crate::minmode::PointSurface;

/// Largest noise that the clock takes, as a share of the rise over the chord.
const NOISE_SHARE: f64 = 0.01;

/// Pieces, taken or halved, that a chord may need, times its first panels.
const MOST_TRIALS: usize = 64;

/// Largest error that noise of a given standard deviation leaves in an energy.
const SPREAD: f64 = 3.0;

/// Points of a difference table.
const TABLE: usize = 9;

/// Distances of the points, as shares of the chord. Noise that differs from
/// each point to the next shows at the first one. An energy that jumps now and
/// then can be smooth there.
pub(super) const CLOSE: &[f64] = &[1.0 / (1 << 20) as f64];
pub(super) const WIDE: &[f64] = &[
    1.0 / (1 << 20) as f64,
    1.0 / (1 << 14) as f64,
    1.0 / (1 << 10) as f64,
];

/// Standard deviation of the noise in the energies next to the turning knot, or
/// zero where they are smooth, from a table for each of `steps`.
///
/// The differences of order `k` of a smooth function at close points vanish, and
/// those of noise of deviation `s` have the mean square `s² (2k)!/(k!)²`.
/// Three orders that agree on `s` have found noise. Moré and Wild, SIAM J. Sci.
/// Comput. 33, 1292 (2011), doi:10.1137/100786125.
pub(super) fn measured_noise<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    steps: &[f64],
) -> Result<f64, SaddleError> {
    let mut noise = 0.0_f64;
    for step in steps {
        noise = noise.max(table_noise(
            level,
            chord,
            step * (chord.right - chord.left),
        )?);
    }
    Ok(noise)
}

fn table_noise<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    step: f64,
) -> Result<f64, SaddleError> {
    let mut table = [0.0; TABLE];
    for (i, value) in table.iter_mut().enumerate() {
        let inward = step * i as f64;
        let lambda = if chord.from_start {
            chord.left + inward
        } else {
            chord.right - inward
        };
        *value = level.sample(lambda)?.gap;
    }
    let mut squares = 1.0;
    let mut found = [0.0; 3];
    for order in 1..=6 {
        let left = TABLE - order;
        for i in 0..left {
            table[i] = table[i + 1] - table[i];
        }
        squares *= (4 * order - 2) as f64 / order as f64;
        if order > 3 {
            let mean = table[..left].iter().map(|d| d * d).sum::<f64>() / left as f64;
            found[order - 4] = (mean / squares).sqrt();
        }
    }
    let largest = found.iter().copied().fold(0.0, f64::max);
    let smallest = found.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(if largest <= 4.0 * smallest {
        largest
    } else {
        0.0
    })
}

/// Period samples along an end chord, in path order, and the noise of the
/// energies. `least` is an error of the energies that is known to be there.
/// `None` where they carry none, so that the refusal of the clock without noise
/// stands.
pub(super) fn end_clock<S: PointSurface>(
    level: &Level<'_, S>,
    chord: EndChord,
    pairs: usize,
    least: f64,
) -> Result<Option<(Vec<TimeKnot>, f64)>, SaddleError> {
    let rounding = energy_roundoff(level.energy);
    let rise = level.sample(chord.inward(chord.u_max))?.gap.max(0.0);
    let limit = NOISE_SHARE * rise;
    let mut noise = least.max(SPREAD * measured_noise(level, chord, WIDE)?);
    let refusal = |noise: f64| {
        SaddleError::Stalled(format!(
            "the energies carry noise of about {:.1e}, too much for the half period at E={}: the path rises by {rise:.1e} between its end and the next image. Converge the energies more tightly, or use fewer images",
            noise / SPREAD,
            level.energy,
        ))
    };
    if noise > limit {
        return Err(refusal(noise));
    }
    let panels = 2 * pairs;
    let panel = chord.u_max / panels as f64;
    let precision = 1.0 / (16.0 * (panels as f64).powi(4));
    let Some(turn) = TurnPanel::settled(level, chord, panel, precision, limit)? else {
        return if noise > rounding {
            Err(refusal(noise))
        } else {
            Ok(None)
        };
    };
    if turn.relative_miss > precision {
        noise = noise.max(turn.miss);
    }
    let mut out = vec![TimeKnot {
        lambda: chord.lambda(0.),
        time: 0.,
        velocity: 0.,
    }];
    let (mut s, end) = if chord.from_start {
        out.push(TimeKnot {
            lambda: chord.lambda(turn.width),
            time: turn.duration,
            velocity: turn.velocity,
        });
        (turn.width, chord.u_max)
    } else {
        (0.0, chord.u_max - turn.width)
    };
    let mut period = out[out.len() - 1].time;
    let mut trials = 0;
    while end > s {
        let mut width = panel.min(end - s);
        let mut wider = f64::INFINITY;
        loop {
            trials += 1;
            if trials > MOST_TRIALS * panels || s + width <= s {
                return if noise > rounding {
                    Err(refusal(noise))
                } else {
                    Ok(None)
                };
            }
            let Some(piece) = Piece::new(level, chord, s, s + width)? else {
                if noise <= rounding {
                    return Ok(None);
                }
                return Err(refusal(noise));
            };
            let rough = piece.roughness();
            // The error of Simpson would have fallen by a factor of 16.
            if rough > 0.25 * wider && rough <= limit {
                noise = noise.max(rough);
            }
            wider = rough;
            let [coarse, fine] = piece.durations();
            if (fine - coarse).abs() <= precision * fine + piece.uncertainty(noise.max(rounding)) {
                period += fine + (fine - coarse) / 15.0;
                s += width;
                out.push(TimeKnot {
                    lambda: chord.lambda(s),
                    time: period,
                    velocity: piece.velocity,
                });
                break;
            }
            width *= 0.5;
        }
    }
    if !chord.from_start {
        out.push(TimeKnot {
            lambda: chord.right,
            time: period + turn.duration,
            velocity: 0.,
        });
    }
    Ok((noise > rounding).then_some((out, noise / SPREAD)))
}

/// The panel of an end chord at its turning knot. The barrier is the parabola in
/// `λ` through the energies at both ends of the panel, with the change of slope
/// that the forces have there. Its duration has a closed form.
struct TurnPanel {
    /// In `u`.
    width: f64,
    duration: f64,
    /// `dλ/dt` at the inner end.
    velocity: f64,
    /// How far the parabola misses the energy at the middle.
    miss: f64,
    relative_miss: f64,
}

impl TurnPanel {
    /// The widest panel whose parabola holds. Its relative miss falls with the
    /// fourth power of the width until it is the noise of the energies, and
    /// grows from there. `None` where no parabola holds to within `limit`.
    fn settled<S: PointSurface>(
        level: &Level<'_, S>,
        chord: EndChord,
        mut width: f64,
        precision: f64,
        limit: f64,
    ) -> Result<Option<Self>, SaddleError> {
        let turn = level.sample(chord.inward(0.0))?;
        let mut best = Self::new(level, chord, &turn, width)?;
        loop {
            if best
                .as_ref()
                .is_some_and(|panel| panel.relative_miss <= precision)
            {
                return Ok(best);
            }
            width *= 0.5;
            if chord.inward(0.5 * width) == turn.lambda {
                return Ok(best.filter(|panel| panel.miss <= limit));
            }
            let finer = Self::new(level, chord, &turn, width)?;
            let better = match (&best, &finer) {
                (Some(wide), Some(fine)) => fine.relative_miss <= 0.25 * wide.relative_miss,
                (None, _) => true,
                _ => false,
            };
            if better {
                best = finer;
            } else if best.as_ref().is_some_and(|panel| panel.miss <= limit) {
                return Ok(best);
            }
        }
    }

    /// `None` where the energy does not rise over the panel.
    fn new<S: PointSurface>(
        level: &Level<'_, S>,
        chord: EndChord,
        turn: &Sample,
        width: f64,
    ) -> Result<Option<Self>, SaddleError> {
        let middle = level.sample(chord.inward(0.5 * width))?;
        let inner = level.sample(chord.inward(width))?;
        let length = width * width;
        let start = turn.gap.max(0.0);
        let bend = 0.5 * (chord.rise(&inner) - chord.rise(turn)) / length;
        let at_middle = start + 0.25 * (inner.gap - start) - 0.1875 * bend * length * length;
        let roots = start.sqrt() + inner.gap.max(0.0).sqrt();
        let turned = bend.abs().sqrt() * length / roots;
        let rises = inner.gap > start && at_middle > 0.0 && (bend <= 0.0 || turned < 1.0);
        if !rises {
            return Ok(None);
        }
        let bent = if turned < 1e-8 {
            1.0
        } else if bend > 0.0 {
            atanh_certified(turned) / turned
        } else {
            atan_certified(turned) / turned
        };
        let speed = (turn.speed + 4.0 * middle.speed + inner.speed) / 6.0;
        let miss = (middle.gap - at_middle).abs();
        Ok(Some(Self {
            width,
            duration: SQRT_2 * speed * length / roots * bent,
            velocity: inner.sigma / inner.speed,
            miss,
            relative_miss: miss / middle.gap.abs(),
        }))
    }
}

/// A piece of an end chord away from its turning knot, with samples at its ends
/// and at the ends and middles of its halves.
struct Piece {
    width: f64,
    gaps: [f64; 5],
    rates: [f64; 5],
    /// `dλ/dt` at the end of the piece.
    velocity: f64,
}

impl Piece {
    /// `None` where an energy lies at or below `E`.
    fn new<S: PointSurface>(
        level: &Level<'_, S>,
        chord: EndChord,
        from: f64,
        to: f64,
    ) -> Result<Option<Self>, SaddleError> {
        let mut piece = Self {
            width: to - from,
            gaps: [0.0; 5],
            rates: [0.0; 5],
            velocity: 0.0,
        };
        for i in 0..5 {
            let s = from + 0.25 * i as f64 * piece.width;
            let sample = level.sample(chord.lambda(s))?;
            if sample.sigma <= 0.0 {
                return Ok(None);
            }
            piece.gaps[i] = sample.gap;
            piece.rates[i] = end_rate(&sample, chord.u(s), chord.from_start)?;
            piece.velocity = sample.sigma / sample.speed;
        }
        Ok(Some(piece))
    }

    /// Simpson on the piece, and on its halves.
    fn durations(&self) -> [f64; 2] {
        let [a, b, c, d, e] = self.rates;
        [
            self.width * (a + 4.0 * c + e) / 6.0,
            self.width * (a + 4.0 * b + 2.0 * c + 4.0 * d + e) / 12.0,
        ]
    }

    /// Bound on the change of the difference of [`Self::durations`] from an error
    /// of `noise` in every energy.
    fn uncertainty(&self, noise: f64) -> f64 {
        let moved = |i: usize| self.rates[i] * noise / (2.0 * self.gaps[i]);
        self.width * (3.0 * (moved(0) + moved(4)) + 4.0 * (moved(1) + moved(3)) + 10.0 * moved(2))
            / 12.0
    }

    /// Fourth difference of the energies, in deviations of noise that would give it.
    fn roughness(&self) -> f64 {
        let [a, b, c, d, e] = self.gaps;
        SPREAD * (a - 4.0 * b + 6.0 * c - 4.0 * d + e).abs() / 70.0_f64.sqrt()
    }
}
