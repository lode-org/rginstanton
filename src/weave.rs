//! Live continuation-path bead coalescing, variable-bead ragged packing and
//! LPT scheduling, and exact chunk-invariant Euclidean action reductions
//! backed by `rgweave`.

use std::sync::Arc;

use rgweave_ir::{Cost, ErrorBudget, Op, PrecisionTier, Reduction};
use rgweave_plan::{Bin, Caps, Load, QueueConfig, balance, pack, quantize};
use rgweave_rt::{
    Class, Coalescer, Config, Executor, Local, Output, Request, StreamSum, Ticket, batch_runner,
    reduce_sum,
};

use crate::error::SaddleError;

/// Default precision contract for batched bead action sums and spring
/// contractions (`1e-12` relative error starting in `f64`).
#[must_use]
pub fn default_action_budget() -> ErrorBudget {
    ErrorBudget {
        min_tier: PrecisionTier::F64,
        ..ErrorBudget::relative(1e-12)
    }
}

/// Live coalescer that merges concurrent ring-polymer and continuation-path
/// bead reductions (`Op::Sum`, `Op::Dot`) from multiple threads into shared
/// adaptive-precision `rgweave` batches.
pub struct InstantonBandCoalescer {
    inner: Coalescer<Class, Request, Result<Output, rgweave_ir::Error>>,
}

impl InstantonBandCoalescer {
    /// Construct a coalescer backed by `executor`.
    pub fn new(
        executor: Arc<Executor>,
        cfg: QueueConfig,
        max_lanes: usize,
    ) -> Result<Self, SaddleError> {
        let inner = Coalescer::new(cfg, max_lanes, batch_runner(executor))
            .map_err(|e| SaddleError::Solver(format!("rgweave coalescer init failed: {e}")))?;
        Ok(Self { inner })
    }

    /// Construct a coalescer using default host topology and queue settings.
    pub fn try_default() -> Result<Self, SaddleError> {
        let exec = Arc::new(
            Executor::new(Config::default())
                .map_err(|e| SaddleError::Solver(format!("rgweave executor init failed: {e}")))?,
        );
        Self::new(exec, QueueConfig::default(), 4)
    }

    /// Submit one path's link-action terms for adaptive batched `Op::Sum`.
    pub fn submit_bead_action_sum(
        &self,
        link_terms: Vec<f64>,
        budget: &ErrorBudget,
        priority: i32,
    ) -> Result<Ticket<Result<Output, rgweave_ir::Error>>, SaddleError> {
        let n = link_terms.len();
        let class = Class::new(Op::Sum as u32, 1.0, budget);
        let req = Request {
            inputs: vec![(link_terms, vec![n])],
        };
        self.inner
            .submit(class, req, n.max(1) as u64, priority)
            .map_err(|e| SaddleError::Solver(format!("rgweave coalescer submit failed: {e}")))
    }

    /// Submit one path's bead-gradient inner product for adaptive batched `Op::Dot`.
    pub fn submit_bead_dot(
        &self,
        lhs: Vec<f64>,
        rhs: Vec<f64>,
        budget: &ErrorBudget,
        priority: i32,
    ) -> Result<Ticket<Result<Output, rgweave_ir::Error>>, SaddleError> {
        if lhs.len() != rhs.len() {
            return Err(SaddleError::Shape(format!(
                "bead dot lengths differ: {} vs {}",
                lhs.len(),
                rhs.len()
            )));
        }
        let n = lhs.len();
        let class = Class::new(Op::Dot as u32, 1.0, budget);
        let req = Request {
            inputs: vec![(lhs, vec![n]), (rhs, vec![n])],
        };
        self.inner
            .submit(class, req, n.max(1) as u64, priority)
            .map_err(|e| SaddleError::Solver(format!("rgweave coalescer submit failed: {e}")))
    }

    /// Release all queued requests immediately without waiting for more arrivals.
    pub fn flush(&self) {
        self.inner.flush();
    }

    /// Serve remaining requests and stop worker threads.
    pub fn close(&self) {
        self.inner.close();
    }
}

/// Packed and LPT-scheduled layout for variable-bead instanton bands.
#[derive(Clone, Debug)]
pub struct BandSchedule {
    /// Quantized-row packed bins respecting bead and band caps.
    pub bins: Vec<Bin>,
    /// Assigned worker index for each bin in `bins`.
    pub bin_workers: Vec<usize>,
    /// Total unpadded bead count across all input bands.
    pub raw_beads: u64,
    /// Total quantized bead count across packed bins.
    pub padded_beads: u64,
    /// Fraction of padded slots wasted (`(padded - raw) / padded`).
    pub pad_waste_fraction: f64,
    /// Load imbalance ratio (`max_worker_cost / mean_worker_cost`).
    pub imbalance_ratio: f64,
}

/// Pack variable-bead instanton continuation paths into quantized-row bins
/// under `(max_beads_per_bin, max_bands_per_bin)` limits and balance the bins
/// across workers by linear/quadratic bead cost.
pub fn pack_instanton_bands(
    bead_counts: &[usize],
    dof: usize,
    max_beads_per_bin: u64,
    max_bands_per_bin: u64,
    worker_speeds: &[f64],
) -> Result<BandSchedule, SaddleError> {
    if dof == 0 {
        return Err(SaddleError::Invalid("dof must be positive".to_string()));
    }
    if bead_counts.is_empty() {
        return Ok(BandSchedule {
            bins: Vec::new(),
            bin_workers: Vec::new(),
            raw_beads: 0,
            padded_beads: 0,
            pad_waste_fraction: 0.0,
            imbalance_ratio: 1.0,
        });
    }
    let loads: Vec<Load> = bead_counts
        .iter()
        .map(|&p| {
            let rows = p as u64;
            let bytes = rows.saturating_mul(dof as u64).saturating_mul(8);
            Load {
                rows,
                edges: rows,
                bytes,
                cost: Cost::Quadratic.work(p, p) * (dof as f64),
            }
        })
        .collect();
    let idx: Vec<usize> = (0..bead_counts.len()).collect();
    let caps = Caps {
        items: max_bands_per_bin,
        rows: max_beads_per_bin,
        ..Caps::NONE
    };
    let bins = pack(&loads, &idx, caps, true)
        .map_err(|e| SaddleError::Invalid(format!("rgweave band packing failed: {e}")))?;
    let bin_costs: Vec<f64> = bins.iter().map(|b| b.cost).collect();
    let bin_workers = balance(&bin_costs, worker_speeds)
        .map_err(|e| SaddleError::Invalid(format!("rgweave band balancing failed: {e}")))?;

    let raw_beads: u64 = bins.iter().map(|b| b.rows).sum();
    let padded_beads: u64 = bins.iter().map(|b| quantize(b.rows)).sum();
    let pad_waste_fraction = if padded_beads == 0 {
        0.0
    } else {
        (padded_beads - raw_beads) as f64 / padded_beads as f64
    };

    let mut worker_loads = vec![0.0f64; worker_speeds.len()];
    for (bin, &w) in bins.iter().zip(&bin_workers) {
        worker_loads[w] += bin.cost / worker_speeds[w];
    }
    let mean = worker_loads.iter().sum::<f64>() / worker_speeds.len() as f64;
    let max = worker_loads.iter().copied().fold(0.0, f64::max);
    let imbalance_ratio = if mean > 0.0 { max / mean } else { 1.0 };

    Ok(BandSchedule {
        bins,
        bin_workers,
        raw_beads,
        padded_beads,
        pad_waste_fraction,
        imbalance_ratio,
    })
}

/// Exact, thread-count-invariant Euclidean action sum over link contributions
/// backed by `rgweave` [`reduce_sum`].
pub fn exact_euclidean_action(link_actions: &[f64], threads: usize) -> Result<f64, SaddleError> {
    reduce_sum(&Local, link_actions, Reduction::Exact, threads.max(1))
        .map_err(|e| SaddleError::Solver(format!("rgweave exact action reduction failed: {e}")))
}

/// Chunk- and merge-order-invariant streaming accumulator for ring-polymer
/// Euclidean action and kinetic/potential energy splits.
#[derive(Clone, Debug)]
pub struct ActionStream {
    sum: StreamSum,
}

impl Default for ActionStream {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionStream {
    /// Create a two-column stream (`[kinetic, potential]`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            sum: StreamSum::new(2),
        }
    }

    /// Push interleaved `(kinetic, potential)` bead link pairs.
    pub fn push_links(&mut self, interleaved_kp: &[f64]) -> Result<(), SaddleError> {
        self.sum
            .push(interleaved_kp)
            .map_err(|e| SaddleError::Shape(format!("action stream push failed: {e}")))
    }

    /// Merge another segment's accumulator into `self`.
    pub fn merge(&mut self, other: &Self) -> Result<(), SaddleError> {
        self.sum
            .merge(&other.sum)
            .map_err(|e| SaddleError::Shape(format!("action stream merge failed: {e}")))
    }

    /// Return `(exact_kinetic, exact_potential, exact_total)`.
    #[must_use]
    pub fn totals(&self) -> (f64, f64, f64) {
        let v = self.sum.values();
        (v[0], v[1], v[0] + v[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalescer_merges_concurrent_path_action_sums() {
        let coalescer = Arc::new(InstantonBandCoalescer::try_default().expect("coalescer"));
        let budget = default_action_budget();
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                let c = Arc::clone(&coalescer);
                std::thread::spawn(move || {
                    let mut tk = c
                        .submit_bead_action_sum(vec![1e16, (tid + 1) as f64, -1e16], &budget, 0)
                        .expect("submit");
                    let out = tk.wait().expect("recv").expect("eval");
                    out.item(0)[0]
                })
            })
            .collect();
        coalescer.flush();
        for (tid, h) in handles.into_iter().enumerate() {
            assert_eq!(h.join().expect("join"), (tid + 1) as f64);
        }
        coalescer.close();
    }

    #[test]
    fn pack_instanton_bands_slashes_padding_and_imbalance() {
        let beads: Vec<usize> = (0..48)
            .map(|i| {
                if i < 8 {
                    160 + 8 * (i % 5)
                } else {
                    16 + 4 * (i % 8)
                }
            })
            .collect();
        let sched = pack_instanton_bands(&beads, 9, 256, 8, &[1.0; 4]).expect("pack");
        assert!(sched.raw_beads > 0);
        assert!(
            sched.pad_waste_fraction < 0.15,
            "pad waste too high: {}",
            sched.pad_waste_fraction
        );
        assert!(
            sched.imbalance_ratio < 1.25,
            "imbalance too high: {}",
            sched.imbalance_ratio
        );
    }

    #[test]
    fn exact_action_and_stream_are_order_invariant() {
        let terms = [1e17, 0.25, -1e17, 0.75, 1.5, -0.5];
        let s1 = exact_euclidean_action(&terms, 1).expect("s1");
        let s4 = exact_euclidean_action(&terms, 4).expect("s4");
        assert_eq!(s1, 2.0);
        assert_eq!(s1, s4);

        let mut a = ActionStream::new();
        a.push_links(&[1e16, 2.0, 0.5, 1e16]).expect("push a");
        let mut b = ActionStream::new();
        b.push_links(&[-1e16, 3.0, 1.5, -1e16]).expect("push b");
        a.merge(&b).expect("merge");
        let (kin, pot, tot) = a.totals();
        assert_eq!(kin, 2.0);
        assert_eq!(pot, 5.0);
        assert_eq!(tot, 7.0);
    }
}
