//! Offline replay instruments for the two measurement-first items in
//! `docs/research-other-systems-2026-12-14.md`:
//!
//! 1. **Graded-fetch curves** (item #8 there): over a weighted routing
//!    trace, what fraction of expert reads would HOBBIT-style cumulative
//!    gate-share grading mark high / low / skip at each threshold — i.e.
//!    what is the byte ceiling of fetching a cold expert at lower
//!    precision instead of full precision?
//! 2. **Warm-cache policy replay** (item #2): the same expert stream run
//!    through LRU / LFU / sweep / ghost-segmented simulators at a fixed
//!    slot budget, priced in misses. This decides cache-policy design
//!    before any engine change, on traces instead of opinions.
//!
//! Both are deliberately *upper bounds* and say so in their output:
//! grading is priced over all reads (in the engine it would apply on
//! cache misses only), and the cache replay counts per-occurrence
//! accesses (the engine unions within a position first). A curve that
//! fails to clear its kill bar even as an upper bound needs no
//! flip-rate run to reject; one that clears it has earned exactly one —
//! nothing here measures quality, and nothing here touches the engine.

use peregrine_core::{Context, Error};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// One routing frame: a layer's routed experts with their gate weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub layer: usize,
    pub experts: Vec<i32>,
    pub weights: Vec<f32>,
}

/// Read a weighted trace (`dump-routes --weights` envelope:
/// `{"version":1,"n_experts":E,"frames":[{layer,experts,weights}]}`).
///
/// The bare trace shape has no gate weights and cannot price grading —
/// refused loudly with the remedy, rather than silently treating every
/// weight as equal (which would fabricate the curve this tool exists to
/// measure).
pub fn read_weighted_trace(path: &Path) -> Result<(usize, Vec<Frame>), Error> {
    let bytes = std::fs::read(path).ctx(|| format!("read {}", path.display()))?;
    let v: Value = serde_json::from_slice(&bytes).ctx(|| "parse weighted trace".to_string())?;
    let frames = v.get("frames").and_then(|f| f.as_array()).ok_or_else(|| {
        Error::Format(
            "trace has no `frames` envelope — re-dump with weights \
                 (`peregrine dump-routes <model> <out> <len> --weights`)"
                .to_string(),
        )
    })?;
    let n_experts = v.get("n_experts").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let bad = |what: &str| Error::Format(format!("frame {i}: {what}"));
        let layer = f
            .get("layer")
            .and_then(|l| l.as_u64())
            .map(|l| l as usize)
            .ok_or_else(|| bad("missing/non-integer `layer`"))?;
        let ids = f
            .get("experts")
            .and_then(|e| e.as_array())
            .ok_or_else(|| bad("missing `experts` array"))?;
        let ws = f
            .get("weights")
            .and_then(|w| w.as_array())
            .ok_or_else(|| bad("missing `weights` array"))?;
        if ids.len() != ws.len() {
            return Err(bad("experts/weights length mismatch"));
        }
        let mut experts = Vec::with_capacity(ids.len());
        let mut weights = Vec::with_capacity(ws.len());
        for (id, w) in ids.iter().zip(ws) {
            experts.push(id.as_i64().ok_or_else(|| bad("non-integer expert id"))? as i32);
            weights.push(w.as_f64().ok_or_else(|| bad("non-numeric gate weight"))? as f32);
        }
        out.push(Frame {
            layer,
            experts,
            weights,
        });
    }
    Ok((n_experts, out))
}

/// One row of the graded-fetch curve at a single cumulative-share
/// threshold `t`: reads whose expert's cumulative gate share (over
/// *previous* frames of the same layer, HOBBIT's `s_ei`) exceeds `t` are
/// graded low; the rest fetch high. A two-threshold row additionally
/// marks share above the skip threshold as skippable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradeRow {
    pub threshold: f64,
    pub reads: u64,
    pub frac_low: f64,
    pub frac_skip: f64,
    /// Byte saving if `low` reads cost half (INT4→INT2 shadow) and skips
    /// cost nothing, as a share of fetching every read at full bytes.
    pub bytes_saved_pct: f64,
}

/// Cumulative-share grading over `frames`, one row per threshold in
/// `thresholds` (ascending). Shares use frames *before* the current one
/// (`s_ei = Σ_{j<i} ‖G(x_ej)‖`, normalized per layer), so the first frame
/// of every layer grades everything high — there is no history yet, which
/// is the honest cold-start behaviour.
pub fn graded_curve(frames: &[Frame], thresholds: &[f64], skip_threshold: f64) -> Vec<GradeRow> {
    // Precompute each read's prior cumulative share once; thresholds then
    // just bucket the same numbers.
    let mut shares: Vec<f64> = Vec::with_capacity(frames.iter().map(|f| f.experts.len()).sum());
    let mut cum: HashMap<(usize, i32), f64> = HashMap::new();
    let mut cum_total: HashMap<usize, f64> = HashMap::new();
    for fr in frames {
        let tot = cum_total.get(&fr.layer).copied().unwrap_or(0.0);
        for &e in &fr.experts {
            let prev = cum.get(&(fr.layer, e)).copied().unwrap_or(0.0);
            shares.push(if tot > 0.0 { prev / tot } else { 0.0 });
        }
        for (&e, &w) in fr.experts.iter().zip(&fr.weights) {
            *cum.entry((fr.layer, e)).or_insert(0.0) += f64::from(w.max(0.0));
            *cum_total.entry(fr.layer).or_insert(0.0) += f64::from(w.max(0.0));
        }
    }
    let reads = shares.len() as u64;
    thresholds
        .iter()
        .map(|&t| {
            let (mut low, mut skip) = (0u64, 0u64);
            for &s in &shares {
                if s > skip_threshold && skip_threshold > 0.0 {
                    skip += 1;
                } else if s > t {
                    low += 1;
                }
            }
            let saved = if reads > 0 {
                (0.5 * low as f64 + skip as f64) / reads as f64 * 100.0
            } else {
                0.0
            };
            GradeRow {
                threshold: t,
                reads,
                frac_low: if reads > 0 {
                    low as f64 / reads as f64
                } else {
                    0.0
                },
                frac_skip: if reads > 0 {
                    skip as f64 / reads as f64
                } else {
                    0.0
                },
                bytes_saved_pct: saved,
            }
        })
        .collect()
}

/// Cache policies the replay simulator scores. `Ghost` mirrors the
/// engine's `COLI_CACHE_GHOST` semantics in miniature: first-touch
/// insertions are probationary (evicted first), a hit promotes, and a
/// ghost re-touch (metadata-only record of an evicted key) readmits
/// straight to hot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Lru,
    Lfu,
    Sweep,
    Ghost,
}

impl Policy {
    pub fn all() -> [Policy; 4] {
        [Policy::Lru, Policy::Lfu, Policy::Sweep, Policy::Ghost]
    }
    pub fn name(self) -> &'static str {
        match self {
            Policy::Lru => "lru",
            Policy::Lfu => "lfu",
            Policy::Sweep => "sweep",
            Policy::Ghost => "ghost",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimResult {
    pub policy: Policy,
    pub hits: u64,
    pub misses: u64,
}

impl SimResult {
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 {
            0.0
        } else {
            self.hits as f64 / n as f64
        }
    }
}

#[derive(Clone)]
struct SimSlot {
    last: u64,
    freq: u64,
    probation: bool,
}

/// Replay the flattened `(layer, expert)` access stream of `frames`
/// through one policy at a fixed slot budget. Per-occurrence access —
/// the engine unions within a position, so absolute hit rates here
/// understate the engine's; the *comparison* between policies is the
/// product.
pub fn simulate(frames: &[Frame], slots: usize, policy: Policy) -> SimResult {
    let mut map: HashMap<(usize, i32), SimSlot> = HashMap::new();
    let mut ghosts: HashSet<(usize, i32)> = HashSet::new();
    let (mut hits, mut misses, mut clock) = (0u64, 0u64, 0u64);
    let ghost_cap = 8192usize;
    for fr in frames {
        for &e in &fr.experts {
            if e < 0 {
                continue;
            }
            clock += 1;
            let key = (fr.layer, e);
            if let Some(slot) = map.get_mut(&key) {
                hits += 1;
                slot.last = clock;
                slot.freq += 1;
                slot.probation = false;
                continue;
            }
            misses += 1;
            if slots == 0 {
                continue;
            }
            while map.len() >= slots {
                let victim = pick_victim(&map, policy);
                match victim {
                    Some(v) => {
                        if policy == Policy::Ghost && ghosts.len() < ghost_cap {
                            ghosts.insert(v);
                        }
                        map.remove(&v);
                    }
                    None => break,
                }
            }
            let probation = policy == Policy::Ghost && !ghosts.remove(&key);
            map.insert(
                key,
                SimSlot {
                    last: clock,
                    freq: 1,
                    probation,
                },
            );
        }
    }
    SimResult {
        policy,
        hits,
        misses,
    }
}

/// Victim ranking key: (score, expert-key). Lower is evicted first.
type VictimKey = ((u64, u64, u64), (usize, i32));

fn pick_victim(map: &HashMap<(usize, i32), SimSlot>, policy: Policy) -> Option<(usize, i32)> {
    // Deterministic victims: score first, then key ascending — a tie
    // broken by hash order would make the whole replay irreproducible.
    let mut best: Option<VictimKey> = None;
    for (&key, slot) in map.iter() {
        let score = match policy {
            // LRU: smallest last-used.
            Policy::Lru => (slot.last, 0, 0),
            // LFU: smallest frequency, then oldest.
            Policy::Lfu => (slot.freq, slot.last, 0),
            // Sweep (COLI_CACHE_SWEEP): highest layer first, then oldest.
            Policy::Sweep => (u64::MAX - key.0 as u64, slot.last, 0),
            // Ghost: probationary first (rank 0), then LFU within the class.
            Policy::Ghost => {
                if slot.probation {
                    (0, slot.freq, slot.last)
                } else {
                    (1, slot.freq, slot.last)
                }
            }
        };
        let better = match &best {
            None => true,
            Some((bs, bk)) => score < *bs || (score == *bs && key < *bk),
        };
        if better {
            best = Some((score, key));
        }
    }
    best.map(|(_, k)| k)
}

/// A deterministic synthetic weighted trace: per layer a fixed popularity
/// permutation (seeded), frames draw `topk` experts popularity-weighted
/// (rank `r` weighs `1/(r+1)`), so routing has the hot-head/long-tail
/// shape graded curves and cache policies live or die on. Same seed →
/// same trace, bit for bit.
pub fn synthetic_frames(
    positions: usize,
    layers: usize,
    n_experts: usize,
    topk: usize,
    seed: u64,
) -> Vec<Frame> {
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
    }
    let mut rng = Rng(if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    });
    // Per-layer popularity order: expert id -> rank (Fisher–Yates).
    let mut ranks: Vec<HashMap<i32, usize>> = Vec::with_capacity(layers);
    for _layer in 0..layers {
        let mut perm: Vec<i32> = (0..n_experts as i32).collect();
        for i in (1..perm.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut m = HashMap::new();
        for (rank, &e) in perm.iter().enumerate() {
            m.insert(e, rank);
        }
        ranks.push(m);
    }
    let mut out = Vec::with_capacity(positions * layers);
    for _pos in 0..positions {
        for (layer, rank_of) in ranks.iter().enumerate() {
            let mut picked: Vec<i32> = Vec::new();
            let mut weights: Vec<f32> = Vec::new();
            let mut guard = 0usize;
            while picked.len() < topk && guard < topk * 64 + 64 {
                guard += 1;
                // Draw an expert by rank: sample u in [0,1), rank ~ u^2 skews
                // toward the head; then invert through the permutation map by
                // scanning ranks (n_experts is small in synthetic fixtures).
                let u = rng.below_f64();
                let rank = (u * u * n_experts as f64) as usize;
                let Some((&e, _)) = rank_of.iter().find(|(_, &r)| r == rank) else {
                    continue;
                };
                if picked.contains(&e) {
                    continue;
                }
                picked.push(e);
                weights.push((1.0 / (rank as f32 + 1.0)) * (0.5 + rng.below_f64() as f32));
            }
            out.push(Frame {
                layer,
                experts: picked,
                weights,
            });
        }
    }
    out
}

/// Render the combined report: graded curves, then policy replay at
/// `slots`. Text, not prints — the caller owns the stream and tests can
/// assert on it.
pub fn format_report(frames: &[Frame], slots: usize) -> String {
    let reads: usize = frames.iter().map(|f| f.experts.len()).sum();
    let mut out = format!(
        "frames={} expert-reads={} slots={}\n",
        frames.len(),
        reads,
        slots
    );
    out.push_str("\n graded-fetch curve (upper bound: priced over ALL reads;\n");
    out.push_str("   engine grading would apply on cache misses only, and the\n");
    out.push_str("   skip tier is peregrine's closed route-pruning negative)\n");
    out.push_str("   T     frac_low  frac_skip  bytes_saved%  (low=half bytes, skip=zero)\n");
    for row in graded_curve(frames, &[0.5, 0.6, 0.7, 0.8, 0.9, 0.95], 0.9) {
        out.push_str(&format!(
            "   {:.2}  {:8.3}  {:9.3}  {:12.2}\n",
            row.threshold, row.frac_low, row.frac_skip, row.bytes_saved_pct
        ));
    }
    out.push_str("\n cache-policy replay (per-occurrence; engine unions per position)\n");
    out.push_str("   policy   hits     misses   hit_rate\n");
    for p in Policy::all() {
        let r = simulate(frames, slots, p);
        out.push_str(&format!(
            "   {:<7}  {:<7}  {:<7}  {:.4}\n",
            p.name(),
            r.hits,
            r.misses,
            r.hit_rate()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fr(layer: usize, experts: &[i32], weights: &[f32]) -> Frame {
        Frame {
            layer,
            experts: experts.to_vec(),
            weights: weights.to_vec(),
        }
    }

    #[test]
    fn graded_curve_is_zero_without_history_then_grades_the_head() {
        // Expert 1 dominates layer 0's cumulative mass from frame 1 on, so
        // its share crosses any threshold < 1 while expert 2 never does.
        let frames = vec![
            fr(0, &[1, 2], &[0.9, 0.1]),
            fr(0, &[1, 2], &[0.9, 0.1]),
            fr(0, &[1, 2], &[0.9, 0.1]),
        ];
        let rows = graded_curve(&frames, &[0.5], 2.0);
        assert_eq!(rows.len(), 1);
        // Frame 1: no history -> both high. Frames 2-3: expert 1 share is
        // cumulative 0.9/1.0 then 1.8/2.0 = 0.9 > 0.5 -> low (2 of 6 reads).
        let row = rows[0];
        assert_eq!(row.reads, 6);
        assert!((row.frac_low - 2.0 / 6.0).abs() < 1e-9, "{row:?}");
        assert_eq!(row.frac_skip, 0.0);
        assert!((row.bytes_saved_pct - (0.5 * 2.0 / 6.0) * 100.0).abs() < 1e-9);
    }

    #[test]
    fn graded_skip_tier_only_above_skip_threshold() {
        let frames = vec![fr(0, &[1], &[1.0]), fr(0, &[1], &[1.0])];
        let rows = graded_curve(&frames, &[0.5], 0.9);
        // Second read: prior share 1.0 > 0.9 -> skip, not low.
        assert_eq!(rows[0].frac_skip, 0.5);
        assert_eq!(rows[0].frac_low, 0.0);
    }

    #[test]
    fn lru_thrashes_on_a_cycle_one_bigger_than_the_cache() {
        // slots=3, cycle of 4 distinct keys: LRU evicts exactly the key
        // needed next, every time — the measured warm-cache failure shape.
        let mut frames = Vec::new();
        for _ in 0..10 {
            frames.push(fr(0, &[1, 2, 3, 4], &[0.25; 4]));
        }
        let r = simulate(&frames, 3, Policy::Lru);
        assert_eq!(r.hits, 0, "cyclic LRU must miss everything: {r:?}");
    }

    #[test]
    fn sweep_keeps_low_layers_where_lru_evicts_them() {
        // Layer-ordered stream, slots hold half a pass: LRU evicts layer 0
        // (oldest) exactly when the next pass needs it first; sweep keeps
        // the low layers and hits them every pass after the first.
        let pass = [
            fr(0, &[10], &[1.0]),
            fr(0, &[11], &[1.0]),
            fr(1, &[20], &[1.0]),
            fr(1, &[21], &[1.0]),
            fr(2, &[30], &[1.0]),
            fr(2, &[31], &[1.0]),
        ];
        let mut frames = Vec::new();
        for _ in 0..6 {
            frames.extend(pass.iter().cloned());
        }
        let lru = simulate(&frames, 4, Policy::Lru);
        let sweep = simulate(&frames, 4, Policy::Sweep);
        assert!(
            sweep.hits > lru.hits,
            "sweep {} must beat lru {} on a layer sweep: {sweep:?} vs {lru:?}",
            sweep.hits,
            lru.hits
        );
    }

    #[test]
    fn ghost_protects_proven_hot_keys_from_one_hit_wonders() {
        // Hot pair touched every round; between rounds a burst of unique
        // one-hit keys larger than the cache. LRU flushes the hot pair on
        // every burst; ghost-segmented evicts probation (the wonders)
        // first, so the hot pair keeps hitting — and a wonder that recurs
        // (ghost re-touch) is readmitted hot.
        let mut frames = Vec::new();
        let mut next = 1000i32;
        for _round in 0..8 {
            frames.push(fr(0, &[1, 2], &[0.5, 0.5]));
            for _ in 0..6 {
                next += 1;
                frames.push(fr(0, &[next], &[1.0]));
            }
        }
        let lru = simulate(&frames, 4, Policy::Lru);
        let ghost = simulate(&frames, 4, Policy::Ghost);
        assert!(
            ghost.hits > lru.hits,
            "ghost {} must beat lru {} under scan bursts",
            ghost.hits,
            lru.hits
        );
        assert!(
            ghost.hits >= 8,
            "hot pair should hit in later rounds: {ghost:?}"
        );
    }

    #[test]
    fn synthetic_trace_is_deterministic() {
        let a = synthetic_frames(12, 3, 16, 4, 42);
        let b = synthetic_frames(12, 3, 16, 4, 42);
        assert_eq!(a, b);
        assert_eq!(a.len(), 36);
        assert!(a.iter().all(|f| f.experts.len() == 4));
        let report = format_report(&a, 32);
        assert!(report.contains("ghost"), "{report}");
    }

    #[test]
    fn simulate_zero_slots_misses_everything() {
        let frames = vec![fr(0, &[1], &[1.0]), fr(0, &[1], &[1.0])];
        let r = simulate(&frames, 0, Policy::Ghost);
        assert_eq!((r.hits, r.misses), (0, 2));
    }
}
