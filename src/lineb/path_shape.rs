//! How far the barrier along a path is from a parabola.
//!
//! With the arc length `s` counted from the top, partial integration of
//! `W = ∫ σ ds`, where `σ = √(2(V−E))` vanishes at both turns, gives
//!
//! `W = −∫ s V' / σ ds`, so `W = ∫ (V − E − ½ s V') / σ ds`.
//!
//! On a parabola the bracket is `V_top − E` at every point. The sum over any
//! set of nodes is then `V_top − E` times the sum for `τ = ∫ ds / σ`, and the
//! difference `(V_top − E) τ − W` keeps only what is not parabolic. Separate
//! sums for `W` and `τ` leave their quadrature errors in it, which outweigh
//! it near the top.
//!
//! A band can end above `E`, where `σ` is not zero. The term `½ s σ` that this
//! leaves is not added: it belongs to the difference for the piece of path, and
//! would give a parabola a weight. The integral without it is that of the
//! whole orbit less the short piece beyond the band.

use super::{Curve, Sample, end_rate};
use crate::lineb::action::l2;

/// One quadrature node: its share `dt` of the half period, and the barrier.
pub(super) struct Node {
    lambda: f64,
    speed: f64,
    /// The share of `λ`.
    share: f64,
    duration: f64,
    gap: f64,
    /// `∂V/∂s`.
    slope: f64,
}

impl Node {
    /// A node of an interior chord, with weight `weight` in `λ`.
    pub(super) fn interior(sample: &Sample, weight: f64) -> Self {
        Self::new(sample, weight, weight * sample.speed / sample.sigma)
    }

    /// A node of an end chord, with weight `weight` in `u`.
    pub(super) fn end(sample: &Sample, u: f64, from_start: bool, weight: f64) -> Self {
        let rise = if from_start {
            sample.slope
        } else {
            -sample.slope
        };
        let rate = if u <= 0.0 && rise > 0.0 {
            // The turning-point limit, also when the band ends above `E`. The
            // orbit goes on to `V = E`, and this rate stands for part of the
            // piece that the band leaves out. A rate of 0 here would take the
            // weight further from that of the orbit at every gap.
            2.0 * sample.speed / (2.0 * rise).sqrt()
        } else {
            // A node without a rate makes the sums non-finite, and `Shape::new`
            // then returns `None`. The action alone does not need the rate.
            end_rate(sample, u, from_start).unwrap_or(f64::NAN)
        };
        Self::new(sample, weight * 2.0 * u, weight * rate)
    }

    pub(super) fn gap(&self) -> f64 {
        self.gap
    }

    /// Its share of the work of the forces, `∫ (∂V/∂λ) dλ`.
    pub(super) fn work(&self) -> f64 {
        self.share * self.slope * self.speed
    }

    fn new(sample: &Sample, share: f64, duration: f64) -> Self {
        Self {
            lambda: sample.lambda,
            speed: sample.speed,
            share,
            duration,
            gap: sample.gap,
            slope: sample.slope / sample.speed,
        }
    }
}

/// `∫ (V − E − ½ s V') / σ ds` and `∫ ds / σ` over the same nodes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    action: f64,
    half_period: f64,
}

impl Shape {
    /// `nodes` are in the order of the path.
    pub(super) fn new(curve: &Curve, nodes: &[Node]) -> Option<Self> {
        let speed = |lambda| l2(curve.tangent(lambda).view());
        let mut arc = Vec::with_capacity(nodes.len());
        let mut length = 0.0;
        arc.push(length);
        for pair in nodes.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let middle = speed(0.5 * (a.lambda + b.lambda));
            length += (b.lambda - a.lambda) * (a.speed + 4.0 * middle + b.speed) / 6.0;
            arc.push(length);
        }
        let below = (0..nodes.len().saturating_sub(1))
            .filter(|&i| nodes[i].slope > 0.0 && nodes[i + 1].slope <= 0.0)
            .max_by(|&i, &j| nodes[i].gap.total_cmp(&nodes[j].gap))?;
        let (a, b) = (&nodes[below], &nodes[below + 1]);
        let top = arc[below] + (arc[below + 1] - arc[below]) * a.slope / (a.slope - b.slope);
        let mut action = 0.0;
        let mut half_period = 0.0;
        for (node, s) in nodes.iter().zip(&arc) {
            action += node.duration * (node.gap - 0.5 * (s - top) * node.slope);
            half_period += node.duration;
        }
        (action.is_finite() && half_period.is_finite() && half_period > 0.0).then_some(Self {
            action,
            half_period,
        })
    }

    /// `1 − W / (ΔE τ)` for a top `delta_e` above the energy: 0 on a parabola.
    pub(crate) fn defect(&self, delta_e: f64) -> f64 {
        1.0 - self.action / (delta_e * self.half_period)
    }
}
