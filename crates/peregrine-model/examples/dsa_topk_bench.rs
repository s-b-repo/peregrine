//! Synthetic benchmark for the exact DSA top-k candidate filtering in
//! [`peregrine_model::dsa::select_topk`] (the threshold/filter/compact path
//! that replaced the full index sort) against a full-sort oracle.
//!
//!   cargo run --release -p peregrine-model --example dsa_topk_bench [-- quick] [-- csv]
//!
//! **SYNTHETIC.** Scores are generated in-memory by deterministic LCGs — they
//! are not indexer scores from any checkpoint, and this times only the Rust
//! selection routine on this CPU: no CUDA port, no DeepSelect kernel, and no
//! end-to-end model throughput is measured or claimed. Correctness is checked
//! on every configuration before it is timed: the filter path must return
//! exactly the oracle's ascending index set (finite selections, low-index
//! ties, signed-zero ties and NaN-last order included), and any mismatch
//! aborts the run with the timings withheld.

use peregrine_model::dsa::select_topk;
use std::time::Instant;

#[derive(Clone, Copy)]
enum Dist {
    Uniform,
    Gaussian,
    Ascending,
    Descending,
    HeavyTies,
    AllTies,
    NanMixed,
    SparseSpike,
}

impl Dist {
    fn name(self) -> &'static str {
        match self {
            Dist::Uniform => "uniform",
            Dist::Gaussian => "gaussian",
            Dist::Ascending => "ascending",
            Dist::Descending => "descending",
            Dist::HeavyTies => "heavy_ties",
            Dist::AllTies => "all_ties",
            Dist::NanMixed => "nan_mixed",
            Dist::SparseSpike => "sparse_spike",
        }
    }
}

const DISTS: [Dist; 8] = [
    Dist::Uniform,
    Dist::Gaussian,
    Dist::Ascending,
    Dist::Descending,
    Dist::HeavyTies,
    Dist::AllTies,
    Dist::NanMixed,
    Dist::SparseSpike,
];

struct Lcg(u64);

impl Lcg {
    /// Uniform in [0, 1), same generator family as the unit tests in dsa.rs.
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / 16_777_216.0
    }
}

fn gen_scores(n: usize, dist: Dist) -> Vec<f32> {
    // Fixed per-(dist, n) seed: the sweep is reproducible run to run.
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15
        ^ (n as u64).wrapping_mul(0x100_0000_01B3)
        ^ (dist
            .name()
            .bytes()
            .fold(0u64, |a, b| a.wrapping_mul(31) ^ u64::from(b))));
    (0..n)
        .map(|i| match dist {
            Dist::Uniform => rng.f(),
            Dist::Gaussian => (0..12).map(|_| rng.f()).sum::<f32>() - 6.0,
            Dist::Ascending => i as f32,
            Dist::Descending => (n - i) as f32,
            Dist::HeavyTies => (rng.f() * 5.0) as u32 as f32,
            Dist::AllTies => 0.0,
            Dist::NanMixed => {
                let v = rng.f();
                if v < 0.1 {
                    f32::NAN
                } else {
                    v
                }
            }
            Dist::SparseSpike => {
                let v = rng.f();
                if v < 0.01 {
                    1.0 + v
                } else {
                    0.0
                }
            }
        })
        .collect()
}

/// Full-sort oracle: rank by score descending (NaN last, ties to the lower
/// index), keep the first `k`, then restore ascending (causal) order. This is
/// the pre-filter algorithm `select_topk` replaced.
fn oracle(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        let (x, y) = (scores[a], scores[b]);
        match (x.is_nan(), y.is_nan()) {
            (true, true) => a.cmp(&b),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => y
                .partial_cmp(&x)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b)),
        }
    });
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn reps_for(n: usize, quick: bool) -> usize {
    let base = if n <= 4_096 {
        51
    } else if n <= 65_536 {
        21
    } else {
        9
    };
    if quick {
        (base / 3).max(5)
    } else {
        base
    }
}

fn ks_for(n: usize) -> Vec<usize> {
    let mut ks: Vec<usize> = [1usize, 64, 256, 1_024, 4_096, 16_384]
        .into_iter()
        .chain([n / 2])
        .filter(|&k| k > 0 && k < n)
        .collect();
    ks.sort_unstable();
    ks.dedup();
    ks
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "quick");
    let csv = args.iter().any(|a| a == "csv");

    let ns: &[usize] = if quick {
        &[1_024, 16_384, 65_536]
    } else {
        &[1_024, 4_096, 16_384, 65_536, 262_144]
    };

    if !csv {
        println!("SYNTHETIC DSA exact top-k benchmark — peregrine_model::dsa::select_topk (threshold/filter/compact) vs full-sort oracle");
        println!("Scores are deterministic synthetic LCGs (no checkpoint, no indexer scores); CPU-only Rust timing, no CUDA/DeepSelect kernel claim.");
        println!("Every configuration is verified against the oracle before timing; a mismatch aborts with timings withheld.\n");
        println!(
            "{:>12} {:>8} {:>7} {:>12} {:>12} {:>8} {:>10}",
            "dist", "N", "k", "filter_us", "oracle_us", "ratio", "cap_bound"
        );
    } else {
        println!("dist,N,k,filter_us_median,oracle_us_median,ratio_oracle_over_filter,returned_capacity,capacity_bound");
    }

    let mut verified = 0usize;
    let mut worst_ratio = f64::INFINITY;
    let mut best_ratio = 0.0f64;

    for &n in ns {
        for dist in DISTS {
            let scores = gen_scores(n, dist);
            for k in ks_for(n) {
                let expected = oracle(&scores, k);
                let got = select_topk(&scores, k);
                if got != expected {
                    println!(
                        "MISMATCH dist={} N={n} k={k}: filter path disagrees with full-sort oracle; timings withheld",
                        dist.name()
                    );
                    std::process::exit(1);
                }
                // Candidate storage bound from docs/todo.md: min(N, k + max(k, 1024)).
                let bound = k.saturating_add(k.max(1024)).min(n);
                if got.capacity() > bound {
                    println!(
                        "CAPACITY dist={} N={n} k={k}: capacity {} exceeds bound {bound}; timings withheld",
                        dist.name(),
                        got.capacity()
                    );
                    std::process::exit(1);
                }
                verified += 1;

                let reps = reps_for(n, quick);
                for _ in 0..3 {
                    std::hint::black_box(select_topk(&scores, k));
                    std::hint::black_box(oracle(&scores, k));
                }
                let (mut tf, mut to) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
                for rep in 0..reps {
                    // Alternate which side runs first so first-run cache/TLB
                    // effects do not systematically favour one arm.
                    if rep % 2 == 0 {
                        let t = Instant::now();
                        std::hint::black_box(select_topk(&scores, k));
                        tf.push(t.elapsed().as_secs_f64() * 1e6);
                        let t = Instant::now();
                        std::hint::black_box(oracle(&scores, k));
                        to.push(t.elapsed().as_secs_f64() * 1e6);
                    } else {
                        let t = Instant::now();
                        std::hint::black_box(oracle(&scores, k));
                        to.push(t.elapsed().as_secs_f64() * 1e6);
                        let t = Instant::now();
                        std::hint::black_box(select_topk(&scores, k));
                        tf.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                let (mf, mo) = (median(tf), median(to));
                let ratio = if mf > 0.0 { mo / mf } else { f64::INFINITY };
                if ratio < worst_ratio {
                    worst_ratio = ratio;
                }
                if ratio > best_ratio {
                    best_ratio = ratio;
                }
                if csv {
                    println!(
                        "{},{n},{k},{mf:.3},{mo:.3},{ratio:.3},{},{}",
                        dist.name(),
                        got.capacity(),
                        bound
                    );
                } else {
                    println!(
                        "{:>12} {n:>8} {k:>7} {mf:>12.2} {mo:>12.2} {ratio:>7.2}x {:>10}",
                        dist.name(),
                        bound
                    );
                }
            }
        }
    }

    if csv {
        eprintln!(
            "verified {verified} configurations identical to oracle; median ratio range [{worst_ratio:.2}x, {best_ratio:.2}x] (oracle/filter)"
        );
    } else {
        println!(
            "\nverified {verified} configurations identical to the full-sort oracle (ties, NaN-last and causal order included)"
        );
        println!(
            "oracle/filter median-time ratio across the sweep: min {worst_ratio:.2}x, max {best_ratio:.2}x (>1 means the filter path was faster)"
        );
        println!("Scores still take O(N) upstream (score_keys); this harness times selection only, given the scores.");
    }
}
