//! Paired A/B benchmark for live continuation-path bead coalescing, ragged
//! variable-bead packing, and LPT scheduling in `rginstanton`.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use rginstanton::weave::{
    InstantonBandCoalescer, default_action_budget, exact_euclidean_action, pack_instanton_bands,
};
use rgweave_ir::{Batch, Cost, PrecisionTier, View};
use rgweave_plan::QueueConfig;
use rgweave_rt::{Config, Executor};

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn main() {
    let n_threads = 8usize;
    let reqs_per_thread = 20usize;
    let n_beads = 512usize;

    let paths: Vec<Vec<f64>> = (0..(n_threads * reqs_per_thread))
        .map(|idx| {
            let mut terms = Vec::with_capacity(n_beads);
            if idx % 10 == 0 {
                // Stiff high-curvature link cancellation path.
                for b in 0..n_beads {
                    let sign = if b % 2 == 0 { 1.0 } else { -1.0 };
                    terms.push(sign * 1e14 + 0.01 / ((b + 1) as f64));
                }
            } else {
                for b in 0..n_beads {
                    terms.push(0.1 + 1e-4 * ((idx + b) % 97) as f64);
                }
            }
            terms
        })
        .collect();

    let mut cfg = Config::default();
    cfg.start = Some(PrecisionTier::F64);
    let exec = Arc::new(Executor::new(cfg).expect("exec"));
    let budget = default_action_budget();

    let run_uncoalesced = || {
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let exec = Arc::clone(&exec);
                let slice: Vec<Vec<f64>> = (0..reqs_per_thread)
                    .map(|k| paths[tid * reqs_per_thread + k].clone())
                    .collect();
                std::thread::spawn(move || {
                    let mut total = 0.0;
                    for p in &slice {
                        let v = View::new(p, &[1, p.len()]).expect("view");
                        let b = Batch::dense(v).expect("batch");
                        let out = exec.run(rgweave_ir::Op::Sum, &[&b], &budget).expect("run");
                        total += out.item(0)[0];
                    }
                    total
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .sum::<f64>()
    };

    let run_coalesced = || {
        let qcfg = QueueConfig {
            capacity: 512,
            max_items: 16,
            max_weight: u64::MAX,
            max_wait_us: 200,
            adaptive: true,
        };
        let coalescer =
            Arc::new(InstantonBandCoalescer::new(Arc::clone(&exec), qcfg, 4).expect("coalescer"));
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let c = Arc::clone(&coalescer);
                let slice: Vec<Vec<f64>> = (0..reqs_per_thread)
                    .map(|k| paths[tid * reqs_per_thread + k].clone())
                    .collect();
                std::thread::spawn(move || {
                    let mut tickets = Vec::with_capacity(slice.len());
                    for p in slice {
                        tickets.push(c.submit_bead_action_sum(p, &budget, 0).expect("submit"));
                    }
                    c.flush();
                    let mut total = 0.0;
                    for mut tk in tickets {
                        let out = tk.wait().expect("wait").expect("eval");
                        total += out.item(0)[0];
                    }
                    total
                })
            })
            .collect();
        let sum = handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .sum::<f64>();
        coalescer.close();
        sum
    };

    // Warmup + exact parity check.
    let ref_val = run_uncoalesced();
    let coal_val = run_coalesced();
    let rel_diff = (ref_val - coal_val).abs() / ref_val.abs().max(1e-30);

    let pairs = 9;
    let mut t_uncoal = Vec::with_capacity(pairs);
    let mut t_coal = Vec::with_capacity(pairs);
    for p in 0..pairs {
        if p % 2 == 0 {
            let t0 = Instant::now();
            black_box(run_uncoalesced());
            t_uncoal.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            black_box(run_coalesced());
            t_coal.push(t1.elapsed().as_secs_f64() * 1e3);
        } else {
            let t1 = Instant::now();
            black_box(run_coalesced());
            t_coal.push(t1.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            black_box(run_uncoalesced());
            t_uncoal.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    let med_uncoal = median(t_uncoal);
    let med_coal = median(t_coal);
    let exact_first = exact_euclidean_action(&paths[0], 4).expect("exact");
    println!(
        "RGINSTANTON_COALESCE_BENCH threads={n_threads} total_reqs={} beads={n_beads} \
         uncoalesced_ms={med_uncoal:.3} coalesced_ms={med_coal:.3} speedup={:.2}x \
         rel_diff={rel_diff:.2e} exact_path0={exact_first:.6}",
        n_threads * reqs_per_thread,
        med_uncoal / med_coal,
    );

    // Variable-bead packing & LPT scheduling benchmark (64 paths, P = 8..192 beads).
    let bead_counts: Vec<usize> = (0..64)
        .map(|i| {
            if i < 10 {
                160 + 8 * (i % 5)
            } else {
                8 + 4 * (i % 10)
            }
        })
        .collect();
    let max_b = *bead_counts.iter().max().expect("nonempty") as u64;
    let raw_sum: u64 = bead_counts.iter().map(|&p| p as u64).sum();
    let naive_padded = max_b * bead_counts.len() as u64;
    let naive_pad_pct = 100.0 * (naive_padded - raw_sum) as f64 / naive_padded as f64;

    let workers = 8usize;
    let dof = 9usize;
    let mut naive_load = vec![0.0f64; workers];
    for (i, &p) in bead_counts.iter().enumerate() {
        naive_load[i / (bead_counts.len() / workers)] += Cost::Quadratic.work(p, p) * dof as f64;
    }
    let mean = naive_load.iter().sum::<f64>() / workers as f64;
    let naive_imb = naive_load.iter().copied().fold(0.0, f64::max) / mean;

    let sched = pack_instanton_bands(&bead_counts, dof, 256, 8, &vec![1.0; workers]).expect("pack");
    println!(
        "RGINSTANTON_PACK_BENCH bands=64 workers={workers} \
         naive_pad_pct={naive_pad_pct:.1}% packed_pad_pct={:.1}% \
         naive_imbalance={naive_imb:.3}x packed_imbalance={:.3}x bins={}",
        100.0 * sched.pad_waste_fraction,
        sched.imbalance_ratio,
        sched.bins.len(),
    );
}
