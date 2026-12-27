//! Decay of a metastable well at a fixed temperature.
//!
//! The well `V(q) = q^2 (1 - q) / 2` with unit mass is left by tunnelling at
//! low temperature with the rate `4 exp(-8 / 15 hbar) / sqrt(pi hbar)`. The
//! example finds the instanton as a ring polymer and as an arc that a harmonic
//! tail closes, and compares both rates with that value.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, array};
use rginstanton::{
    ArcQuadrature, ArcSearchOptions, ArcTailAction, MetastableWell, PathConstraints, PathSurface,
    PointSurface, ReferenceDiscretization, RigidMotion, RingAction, RingClosure, RingSearchOptions,
    SaddleError, StationaryPoint, optimize_arc, optimize_ring, reflect_outgoing,
};

struct Cubic;

impl PointSurface for Cubic {
    fn eval(&self, q: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let q = q[0];
        Ok((0.5 * q * q * (1.0 - q), array![q - 1.5 * q * q]))
    }
}

fn hessian(q: ArrayView1<'_, f64>) -> Array2<f64> {
    array![[1.0 - 3.0 * q[0]]]
}

fn hessians(path: &[Array1<f64>]) -> Vec<Array2<f64>> {
    path.iter().map(|q| hessian(q.view())).collect()
}

impl PathSurface for Cubic {
    fn search_hessians(&self, q: ArrayView2<'_, f64>) -> Result<Vec<Array2<f64>>, SaddleError> {
        Ok(q.rows().into_iter().map(hessian).collect())
    }
}

fn main() -> Result<(), SaddleError> {
    let hbar = 0.05;
    let period = 30.0; // hbar / (k_B T)
    let exact = 4.0_f64.ln() - 0.5 * (PI * hbar).ln() - 8.0 / (15.0 * hbar);
    let curvature = array![[1.0]]; // of the well

    // 1. A first path: out of the well, past the barrier and back.
    let pulse = |t: f64| array![1.1 * (-t * t / 8.0).exp()];

    // 2. Half a ring of 300 links. The reflection returns the other half and
    //    fixes the phase, so that the search needs no constraint.
    let (free, kind) = (array![[0.0]], ReferenceDiscretization::default());
    let ring = RingAction::new(free.view(), kind, period, 150, RingClosure::Reflected)?;
    let start: Vec<_> = (0..ring.nodes())
        .map(|j| pulse(ring.step() * (j as f64 + 0.5)))
        .collect();
    let options = RingSearchOptions::default().with_force_tolerance(1e-9);
    let found = optimize_ring(&ring, &start, None, &Cubic, &options, |_| ())?;
    assert!(found.converged(), "{:?}", found.status);

    // 3. Its rate, relative to the well at the same temperature. The ring is
    //    the one the search found: a second try has more nodes than `ring`.
    let minimum = StationaryPoint {
        position: array![0.0],
        energy: 0.0,
        hessian: curvature.clone(),
    };
    let well = MetastableWell::new(minimum, RigidMotion::Held, hbar)?;
    let state = &found.state;
    let rate = well.ring_rate(
        &found.ring,
        &state.path,
        &state.native,
        &hessians(&state.path),
    )?;
    println!(
        "ring: action {:.6}, ln k {:.4} +- {:.4}, {} evaluations in {} batches, {} Hessians",
        state.evaluation.action,
        rate.log_rate,
        rate.log_rate_error,
        state.counts.evaluations,
        state.counts.batches,
        state.counts.search_hessians,
    );

    // 4. The same loop as an arc of duration 24 on 129 nodes. The time outside
    //    it, at rest near the minimum, is one exact harmonic link.
    let (nodes, arc) = (129, 24.0);
    let shares = vec![1.0 / (nodes - 1) as f64; nodes - 1];
    let action = ArcTailAction::new(curvature.view(), period, hbar, shares)?;
    let mut start: Vec<_> = (0..nodes)
        .map(|j| pulse(arc * (j as f64 / (nodes - 1) as f64 - 0.5)))
        .collect();
    reflect_outgoing(&mut start)?;
    // A plane across the motion of the first path holds the phase.
    let velocity = action.nodal_velocity(ArcQuadrature::Positive, &start, arc)?;
    let normal = (&velocity / velocity.dot(&velocity).sqrt()).insert_axis(Axis(1));
    let phase = PathConstraints::new(normal, array![0.0])?;
    let options = ArcSearchOptions::fixed_duration()
        .with_quadrature(ArcQuadrature::Positive)
        .with_force_tolerance(1e-9);
    let found = optimize_arc(&action, &start, arc, &phase, &Cubic, &options, |_| ())?;
    assert!(found.converged(), "{:?}", found.status);
    let state = found.state;
    let rate = state.rate(&action, &hessians(&state.path), None, None)?;
    println!(
        "arc:  action {:.6}, ln k {:.4} +- {:.4}, {} evaluations in {} batches, {} Hessians",
        state.evaluation.action,
        rate.log_rate,
        rate.log_rate_error,
        state.counts.evaluations,
        state.counts.batches,
        state.counts.search_hessians,
    );
    println!("exact: action {:.6}, ln k {exact:.4}", 8.0 / 15.0);
    Ok(())
}
