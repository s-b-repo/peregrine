//! MoE router — Phase A of `moe()` (`c/glm.c:2705-2830`) plus the batch-union
//! (Phase B). Ported base path (CACHE_ROUTE / TOPP / TOPK overrides are later
//! opt-in features).
//!
//! Key subtlety carried over from the C: the correction **bias is used only to
//! select** the top-K experts; the stored gate weight is the plain sigmoid
//! `logit`, not the bias-augmented `choice`.

use peregrine_kernels::matmul_f32;

use crate::math::sigmoidf;

/// Routing decision for a batch of `S` positions, top-`K` each.
pub struct Routed {
    /// selected expert ids, `[S*K]`
    pub idx: Vec<i32>,
    /// gate weights (post norm/scale), `[S*K]`
    pub w: Vec<f32>,
    /// effective experts kept per position, `[S]`
    pub keff: Vec<i32>,
    pub k: usize,
}

/// Route `x[S,D]` through `router_w[E,D]` (+ `router_bias[E]`), selecting top-`k`
/// experts per position. `norm_topk` renormalizes the kept gate weights;
/// `routed_scale` multiplies them (DeepSeek `routed_scaling_factor`).
/// The routing configuration one `route` call needs beyond the tensors: how many
/// experts exist, how many to keep, and how the kept gate weights are scaled.
/// Grouping them keeps the entry point readable and makes the call sites
/// self-describing (they used to be six positional values, three of them
/// `usize`, which is easy to transpose silently).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterCfg {
    /// positions in this batch
    pub s_n: usize,
    /// model dim (router input width)
    pub d_n: usize,
    /// experts to choose from
    pub e_n: usize,
    /// experts kept per position
    pub k: usize,
    /// renormalize the kept gate weights to sum to 1
    pub norm_topk: bool,
    /// multiplier applied to the kept gate weights (`routed_scaling_factor`)
    pub routed_scale: f32,
    /// Drop trailing selections carrying less than this share of the position's
    /// gate mass (`0.0` = keep all `k`, the historical behaviour). See
    /// [`negligible_tail`].
    pub min_share: f32,
}

pub fn route(x: &[f32], router_w: &[f32], router_bias: &[f32], cfg: RouterCfg) -> Routed {
    let RouterCfg {
        s_n,
        d_n,
        e_n,
        k,
        norm_topk,
        routed_scale,
        min_share,
    } = cfg;
    if router_bias.len() < e_n {
        return Routed {
            idx: vec![0i32; s_n * k],
            w: vec![0f32; s_n * k],
            keff: vec![0i32; s_n],
            k,
        };
    }
    let mut logits = vec![0f32; s_n * e_n];
    // The router matmul runs once per MoE layer per token (`n_experts × hidden`
    // MACs — ~1M per layer at GLM-5.2 shapes, ~90M across the stack), and it was
    // the one matmul with no threading at all.
    //
    // Parallelized *around* the kernel rather than inside it: each output
    // element keeps its own left-to-right accumulation, so results are
    // bit-identical (`matmul_f32` is also this workspace's f32 reference oracle,
    // and its documented contract is to match the C engine bit-for-bit).
    let work = s_n.saturating_mul(d_n).saturating_mul(e_n);
    if work < (1 << 20) {
        matmul_f32(&mut logits, x, router_w, s_n, d_n, e_n);
    } else if s_n > 1 {
        // Prefill: one row per task.
        peregrine_par::par_rows_mut(
            &mut logits,
            e_n,
            s_n,
            peregrine_par::PAR_MATMUL_MIN,
            |s, row| {
                matmul_f32(row, &x[s * d_n..s * d_n + d_n], router_w, 1, d_n, e_n);
            },
        );
    } else {
        // Decode (a single row): split the *experts* instead, so the latency-
        // critical path still uses the pool.
        peregrine_par::par_chunks_mut(
            &mut logits,
            1,
            e_n,
            peregrine_par::PAR_MATMUL_MIN,
            |start, end, chunk| {
                matmul_f32(
                    chunk,
                    x,
                    &router_w[start * d_n..end * d_n],
                    1,
                    d_n,
                    end - start,
                );
            },
        );
    }

    let mut idx = vec![0i32; s_n * k];
    let mut w = vec![0f32; s_n * k];
    let mut choice = vec![0f32; e_n];
    // Per-position kept count; filled in as each position selects (a position
    // can keep fewer than `k` — see the selection loop).
    let mut keff = vec![k as i32; s_n];

    for s in 0..s_n {
        let logit = &mut logits[s * e_n..s * e_n + e_n];
        for e in 0..e_n {
            logit[e] = sigmoidf(logit[e]);
            choice[e] = logit[e] + router_bias[e];
        }
        // greedy top-k by `choice` (bias-augmented), no replacement; ties go to
        // the lowest index (strict `>`), matching the C selection loop.
        let ib = &mut idx[s * k..s * k + k];
        let wb = &mut w[s * k..s * k + k];
        // How many experts this position actually kept. Selection can come up
        // empty before `k` rounds — every expert already taken, or all-NaN
        // scores (`NaN > x` is false, so nothing is ever "best"). Recording the
        // real count keeps `keff` honest instead of emitting a `-1` expert id
        // that downstream indexing would turn into an out-of-bounds access.
        let mut kept = k;
        for kk in 0..k {
            let mut best = -1i32;
            let mut bv = f32::NEG_INFINITY;
            for (e, &c) in choice.iter().enumerate().take(e_n) {
                if ib[..kk].contains(&(e as i32)) {
                    continue;
                }
                if c > bv {
                    bv = c;
                    best = e as i32;
                }
            }
            let bi = match usize::try_from(best) {
                Ok(bi) => bi,
                Err(err) => {
                    peregrine_io::note_advisory_err("router best-expert conversion", &err);
                    kept = kk;
                    break;
                }
            };
            ib[kk] = best;
            wb[kk] = logit[bi]; // weight is the sigmoid, not choice
        }
        // Unfilled slots must not be read: zero their weight and point them at
        // expert 0 so even a caller that ignores `keff` stays in range.
        for slot in kk_range(kept, k) {
            ib[slot] = 0;
            wb[slot] = 0.0;
        }
        // Drop the negligible tail before normalization, so the `norm_topk`
        // block below renormalizes over the survivors and the MoE sum keeps its
        // original scale instead of quietly shrinking by the dropped mass.
        let drop = negligible_tail(wb, kept, min_share);
        for slot in (kept - drop)..kept {
            ib[slot] = 0;
            wb[slot] = 0.0;
        }
        kept -= drop;
        keff[s] = kept as i32;
        if norm_topk {
            let mut sm = 0f32;
            for &wi in wb.iter() {
                sm += wi;
            }
            sm += 1e-20;
            for wi in wb.iter_mut() {
                *wi /= sm;
            }
        }
        for wi in wb.iter_mut() {
            *wi *= routed_scale;
        }
    }

    // Diagnostics only, and only when asked: how much of the routed set carries a
    // negligible share of the gate mass. Every routed expert costs a full weight
    // read whatever its weight, so this is the number that says whether truncating
    // the set is worth anything on this workload.
    if gate_stats_enabled() {
        use std::sync::atomic::Ordering;
        let mut below = [0u64; 4];
        for s in 0..s_n {
            let kept = (keff[s].max(0) as usize).min(k);
            gate_share_below(&w[s * k..s * k + k], kept, k, &GATE_THRESHOLDS, &mut below);
            GATE_TOTAL.fetch_add(kept as u64, Ordering::Relaxed);
        }
        for (c, n) in GATE_BELOW.iter().zip(below) {
            c.fetch_add(n, Ordering::Relaxed);
        }
    }

    Routed { idx, w, keff, k }
}

/// How many *trailing* selections to drop because each carries less than
/// `min_share` of the position's gate mass. Returns `0` when the feature is off
/// (`min_share <= 0`), the row is degenerate, or nothing qualifies.
///
/// Every routed expert costs a full weight read — ~18.9 MB at int4, and 600 of
/// them per token — regardless of how much it contributes. An expert carrying 1%
/// of the gate mass costs exactly what the top expert costs and contributes 1%.
///
/// Only a trailing run is dropped, and only from the end of the *selection*
/// order. Selection ranks by the bias-augmented `choice` while the stored weight
/// is the plain sigmoid, so the weights are not guaranteed monotonic — scanning
/// from the end is the conservative reading of "the tail", and it keeps the
/// surviving slots in their original order, which the batch-union and the
/// position-keyed reduce both depend on.
///
/// At least one expert always survives: a position with no expert would leave the
/// token with only the shared expert's contribution.
///
/// Pure — unit-testable without a model.
pub fn negligible_tail(w: &[f32], kept: usize, min_share: f32) -> usize {
    if min_share <= 0.0 || kept <= 1 {
        return 0;
    }
    let kept = kept.min(w.len());
    let sum: f32 = w[..kept].iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return 0; // degenerate row — leave the selection alone
    }
    let mut drop = 0usize;
    while drop < kept - 1 {
        let i = kept - 1 - drop;
        if w[i] / sum >= min_share {
            break;
        }
        drop += 1;
    }
    drop
}

/// Minimum gate share a routed expert must carry to be worth its weight read
/// (`COLI_ROUTE_MIN_SHARE`). `0`/unset disables truncation.
///
/// **This is the one knob in the engine that changes token values.** Every other
/// adaptive knob may only move latency or residency; this one drops a real (if
/// small) term from the MoE sum. It is off by default for that reason, and
/// `COLI_GATE_STATS` is how to size it before turning it on.
pub fn route_min_share() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("COLI_ROUTE_MIN_SHARE")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|f| f.is_finite() && (0.0..1.0).contains(f))
            .unwrap_or(0.0)
    })
}

/// Cumulative-mass per-position trim (`COLI_ROUTE_TOPP`). `0`/unset disables
/// (the historical behaviour). When set in `(0, 1]`, each position keeps the
/// leading selections until the kept mass reaches `topp` of the position's
/// total, always keeping at least one. This is colibri's `TOPP`: cumulative
/// where `min_share` is per-expert, and it composes with `EXPERT_BUDGET`
/// (trim positions first, then cap the union).
///
/// Off by default because it changes token values: gate it with
/// `peregrine flip-rate --candidate-env COLI_ROUTE_TOPP=p`.
pub fn route_topp() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("COLI_ROUTE_TOPP")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|f| f.is_finite() && *f > 0.0 && *f <= 1.0)
            .unwrap_or(0.0)
    })
}

/// Trim each position's selection to the cumulative-mass prefix. Returns the
/// total slots dropped. Pure — unit-testable without a model.
pub fn apply_route_topp(
    r: &mut Routed,
    s_n: usize,
    topp: f32,
    norm_topk: bool,
    routed_scale: f32,
) -> usize {
    if !(topp > 0.0 && topp <= 1.0) {
        return 0;
    }
    let k = r.k;
    if k == 0 || s_n == 0 {
        return 0;
    }
    let mut dropped = 0usize;
    for s in 0..s_n {
        let kept = r.keff.get(s).copied().unwrap_or(0).max(0) as usize;
        let kept = kept.min(k);
        if kept <= 1 {
            continue;
        }
        let base = s * k;
        let total: f32 =
            r.w.get(base..base + kept.min(r.w.len().saturating_sub(base)))
                .map(|w| w.iter().sum())
                .unwrap_or(0.0);
        if !total.is_finite() || total <= 0.0 {
            continue;
        }
        let target = topp * total;
        let mut cum = 0f32;
        let mut keep_n = 0usize;
        for kk in 0..kept {
            cum += r.w.get(base + kk).copied().unwrap_or(0.0).abs();
            keep_n += 1;
            if cum >= target {
                break;
            }
        }
        keep_n = keep_n.max(1).min(kept);
        if keep_n >= kept {
            continue;
        }
        dropped += kept - keep_n;
        for slot in keep_n..k.min(r.idx.len().saturating_sub(base)) {
            r.idx[base + slot] = 0;
            r.w[base + slot] = 0.0;
        }
        if let Some(ke) = r.keff.get_mut(s) {
            *ke = keep_n as i32;
        }
        if norm_topk {
            let wlen = r.w.len();
            let end = base + keep_n.min(wlen.saturating_sub(base));
            let sum: f32 = r.w[base..end].iter().sum();
            if sum.is_finite() && sum > 0.0 && routed_scale.is_finite() {
                let gain = routed_scale / sum;
                for w in r.w[base..end].iter_mut() {
                    *w *= gain;
                }
            }
        }
    }
    dropped
}

/// Per-layer distinct-expert ceiling for the batch union (`COLI_EXPERT_BUDGET`).
/// `0`/unset disables the cap (the historical behaviour). When set, the union
/// is trimmed to the top-`budget` experts by aggregate gate weight across the
/// batch, per-position selections are compacted to the survivors, and positions
/// renormalize when `norm_topk` is on — the same scale-preserving rule `route`
/// applies to the negligible tail. This is the colibri `EXPERT_BUDGET` lever:
/// it trims the *cross-position* union where `min_share` trims within one
/// position, and the two compose.
///
/// Off by default because it changes token values like `min_share` does: size
/// it with `COLI_GATE_STATS`/`COLI_UNION_STATS` and gate it with
/// `peregrine flip-rate --candidate-env COLI_EXPERT_BUDGET=N`.
pub fn expert_budget() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("COLI_EXPERT_BUDGET")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Trim a routed batch to at most `budget` distinct experts. Returns the number
/// of distinct experts dropped (`0` when the feature is off or the union
/// already fits). Pure — unit-testable without a model.
pub fn apply_expert_budget(
    r: &mut Routed,
    s_n: usize,
    budget: usize,
    norm_topk: bool,
    routed_scale: f32,
) -> usize {
    if budget == 0 {
        return 0;
    }
    let k = r.k;
    if k == 0 || s_n == 0 {
        return 0;
    }
    let mut mass: std::collections::HashMap<i32, f32> = std::collections::HashMap::new();
    for s in 0..s_n {
        let kept = r.keff.get(s).copied().unwrap_or(0).max(0) as usize;
        for kk in 0..kept.min(k) {
            let (Some(&e), Some(&w)) = (r.idx.get(s * k + kk), r.w.get(s * k + kk)) else {
                continue;
            };
            if w.is_finite() {
                *mass.entry(e).or_insert(0.0) += w.abs();
            }
        }
    }
    if mass.len() <= budget {
        return 0;
    }
    let mut ranked: Vec<(i32, f32)> = mass.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(budget);
    let keep: std::collections::HashSet<i32> = ranked.into_iter().map(|(e, _)| e).collect();
    let before = batch_union_size(r, s_n);
    for s in 0..s_n {
        let kept = r.keff.get(s).copied().unwrap_or(0).max(0) as usize;
        let base = s * k;
        let mut dst = 0usize;
        for kk in 0..kept.min(k) {
            let (Some(&e), Some(&w)) = (r.idx.get(base + kk), r.w.get(base + kk)) else {
                continue;
            };
            if keep.contains(&e) {
                if dst != kk {
                    r.idx[base + dst] = e;
                    r.w[base + dst] = w;
                }
                dst += 1;
            }
        }
        for slot in dst..k.min(r.idx.len().saturating_sub(base)) {
            r.idx[base + slot] = 0;
            r.w[base + slot] = 0.0;
        }
        if let Some(ke) = r.keff.get_mut(s) {
            *ke = dst as i32;
        }
        if norm_topk && dst > 0 {
            let wlen = r.w.len();
            let end = base + dst.min(wlen.saturating_sub(base));
            let sum: f32 = r.w[base..end].iter().sum();
            if sum.is_finite() && sum > 0.0 && routed_scale.is_finite() {
                let gain = routed_scale / sum;
                for w in r.w[base..end].iter_mut() {
                    *w *= gain;
                }
            }
        }
    }
    before.saturating_sub(budget)
}

fn batch_union_size(r: &Routed, s_n: usize) -> usize {
    let mut seen = std::collections::HashSet::new();
    for s in 0..s_n {
        let kept = r.keff.get(s).copied().unwrap_or(0).max(0) as usize;
        for kk in 0..kept.min(r.k) {
            if let Some(&e) = r.idx.get(s * r.k + kk) {
                seen.insert(e);
            }
        }
    }
    seen.len()
}

/// Gate-share thresholds the accumulator reports on.
pub const GATE_THRESHOLDS: [f32; 4] = [0.005, 0.01, 0.02, 0.05];

/// Process-global gate-share tallies: `[below 0.5%, below 1%, below 2%, below 5%]`
/// plus the total routed count. Monotonic, lock-free, diagnostic only — nothing
/// reads them on the forward path. Mirrors the CUDA backend's `g_group_*`
/// counters rather than threading a reference through `ForwardCtx`, because
/// `route` is the one chokepoint both MoE paths share.
static GATE_BELOW: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static GATE_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether to tally gate shares (`COLI_GATE_STATS=1`). Off by default: the tally
/// is a handful of adds per position per layer, but it is pure diagnostics.
fn gate_stats_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("COLI_GATE_STATS").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// `(below-threshold counts, total routed)` accumulated since process start.
/// `None` when `COLI_GATE_STATS` is off, so a caller cannot mistake "not measured"
/// for "no tail".
pub fn gate_stats_snapshot() -> Option<([u64; 4], u64)> {
    if !gate_stats_enabled() {
        return None;
    }
    use std::sync::atomic::Ordering;
    let total = GATE_TOTAL.load(Ordering::Relaxed);
    if total == 0 {
        return None;
    }
    let mut below = [0u64; 4];
    for (i, c) in GATE_BELOW.iter().enumerate() {
        below[i] = c.load(Ordering::Relaxed);
    }
    Some((below, total))
}

/// Count, per threshold, how many of one position's kept experts carry a gate
/// share below it. `out[t]` is incremented for threshold `thresholds[t]`.
///
/// This is the measurement that decides whether truncating the routed set is
/// worth anything. Each routed expert costs a full weight read (~18.9 MB at int4,
/// 600 reads ≈ 11.3 GB per token) regardless of how much it contributes, and
/// nothing in the engine has ever looked at the magnitude of a gate weight — the
/// reduce multiplies it in and moves on. If the 7th and 8th experts routinely
/// carry ~1% of the mass, the same fraction of the disk budget is buying ~1% of
/// the output.
///
/// Shares are computed relative to the position's own kept sum, so the result is
/// independent of `norm_topk` and `routed_scale` (which scale every weight
/// alike). Positions with no kept experts, or a non-positive sum, contribute
/// nothing rather than dividing by zero.
///
/// Pure and allocation-free — safe on the forward path, unit-testable without a
/// model.
pub fn gate_share_below(w: &[f32], keff: usize, k: usize, thresholds: &[f32], out: &mut [u64]) {
    let kept = keff.min(k).min(w.len());
    if kept == 0 {
        return;
    }
    let sum: f32 = w[..kept].iter().sum();
    // NaN must be excluded explicitly: `sum <= 0.0` is false for NaN, so a naive
    // positivity check would let it through and divide every share into NaN.
    if !sum.is_finite() || sum <= 0.0 {
        return; // all-zero or NaN weights carry no information about the tail
    }
    for &wi in &w[..kept] {
        let share = wi / sum;
        for (t, &thr) in thresholds.iter().enumerate() {
            if share < thr {
                if let Some(c) = out.get_mut(t) {
                    *c = c.saturating_add(1);
                }
            }
        }
    }
}

/// The slot range `kept..k` — the selections a position did not fill.
#[inline]
fn kk_range(kept: usize, k: usize) -> std::ops::Range<usize> {
    kept.min(k)..k
}

/// Process-global batch-union tallies: total selections, distinct experts, and
/// calls. Same shape and rationale as the gate-share counters above — `batch_union`
/// is the one chokepoint both MoE paths reach (`concurrent.rs`, `mlp.rs`), so the
/// counter lives here rather than being threaded through `ForwardCtx`.
static UNION_SELECTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNION_DISTINCT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNION_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Distinct experts in the union whose **every** routing row carried a gate
/// share below [`LOW_GATE_SHARE`]. See [`union_low_gate_snapshot`].
static UNION_ALL_LOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Gate share below which an expert's contribution is a candidate for being
/// read at lower precision (or dropped, which is what `COLI_ROUTE_MIN_SHARE`
/// does today). 1% of a position's kept gate mass.
pub const LOW_GATE_SHARE: f32 = 0.01;

/// Whether to tally batch-union sharing (`COLI_UNION_STATS=1`). Off by default:
/// three relaxed adds per sparse layer per forward, but it is pure diagnostics.
fn union_stats_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("COLI_UNION_STATS").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// `(selections, distinct, calls)` accumulated since process start, or `None`
/// when `COLI_UNION_STATS` is off — so "not measured" cannot read as "no sharing".
///
/// **What this settles.** `selections / distinct` is the *expert-read sharing
/// factor*: how many routed selections each disk read actually serves.
/// `docs/benchmarks.md` attributes the measured 4.4× aggregate gain at B=16
/// "entirely" to this sharing, but a union model over GLM-5.2's parameters
/// (256 experts, top-8) predicts only ~1.26× at B=16. Both cannot be right, and
/// the same document already retracted a 1.45× that in-process sweeping had
/// manufactured. This counter reads the number off the live engine instead of
/// deriving it.
/// Distinct experts whose every routing row was low-gate, out of all distinct
/// experts read. `None` when `COLI_UNION_STATS` is off.
///
/// **This is the number that decides gate-mass mixed-precision loading.** The
/// idea is to read a low-gate expert at lower precision instead of at full
/// width. But the read is issued once per *union* entry, not once per row: an
/// expert routed by one row at 40% of its gate mass and another at 0.5% must be
/// read at the higher precision, because one of its consumers needs it. So the
/// saving materialises only for experts where **every** routing row is
/// low-gate, and that gets rarer as the batch grows — the per-token precision
/// idea is in direct tension with the batch-union amortization the engine
/// already relies on.
///
/// `COLI_GATE_STATS` counts low-gate *selections*; this counts low-gate
/// *reads*, which is what a precision decision can actually act on. The two
/// diverging is the whole point.
pub fn union_low_gate_snapshot() -> Option<(u64, u64)> {
    if !union_stats_enabled() {
        return None;
    }
    use std::sync::atomic::Ordering;
    Some((
        UNION_ALL_LOW.load(Ordering::Relaxed),
        UNION_DISTINCT.load(Ordering::Relaxed),
    ))
}

/// Of the distinct experts in one routed batch, how many had every routing row
/// below `thr` of its position's kept gate mass.
///
/// Pure so the tension it measures is testable without an engine — the same
/// reason `kv_admits` and `prefill_chunk` are pure.
pub fn union_all_low_gate(r: &Routed, s_n: usize, thr: f32) -> (usize, usize) {
    let mut any_high: std::collections::HashMap<i32, bool> = std::collections::HashMap::new();
    for s in 0..s_n {
        let keff = r.keff.get(s).copied().unwrap_or(0).max(0) as usize;
        let base = s * r.k;
        // Shares are relative to this position's kept mass, so the figure is
        // invariant to `norm_topk` and `routed_scale` — the same normalisation
        // `gate_share_below` uses.
        let total: f32 = (0..keff)
            .filter_map(|kk| r.w.get(base + kk))
            .map(|w| w.abs())
            .sum();
        for kk in 0..keff {
            let (Some(&e), Some(&w)) = (r.idx.get(base + kk), r.w.get(base + kk)) else {
                continue;
            };
            let share = if total > 0.0 { w.abs() / total } else { 0.0 };
            let slot = any_high.entry(e).or_insert(false);
            *slot |= share >= thr;
        }
    }
    let distinct = any_high.len();
    (any_high.values().filter(|high| !**high).count(), distinct)
}

pub fn union_stats_snapshot() -> Option<(u64, u64, u64)> {
    if !union_stats_enabled() {
        return None;
    }
    use std::sync::atomic::Ordering;
    let calls = UNION_CALLS.load(Ordering::Relaxed);
    if calls == 0 {
        return None;
    }
    Some((
        UNION_SELECTIONS.load(Ordering::Relaxed),
        UNION_DISTINCT.load(Ordering::Relaxed),
        calls,
    ))
}

/// Batch-union (Phase B): the set of distinct experts routed by any position, in
/// first-seen order. Each unique expert is computed once and applied to all its
/// rows — the invariant the concurrent scheduler (M4) enforces structurally.
pub fn batch_union(r: &Routed, s_n: usize) -> Vec<i32> {
    let mut seen = std::collections::HashSet::new();
    let mut uniq = Vec::new();
    for s in 0..s_n {
        for kk in 0..r.keff[s] as usize {
            let e = r.idx[s * r.k + kk];
            if seen.insert(e) {
                uniq.push(e);
            }
        }
    }
    // Tallied after the loop, and the selection count is re-derived from `keff`
    // rather than incremented inside it — so the hot path carries no counter at
    // all when the knob is off. Relaxed is right: these are monotonic
    // diagnostics read once at shutdown, never compared mid-flight.
    if union_stats_enabled() {
        use std::sync::atomic::Ordering;
        let selections: u64 = (0..s_n).map(|s| r.keff[s].max(0) as u64).sum();
        UNION_SELECTIONS.fetch_add(selections, Ordering::Relaxed);
        UNION_DISTINCT.fetch_add(uniq.len() as u64, Ordering::Relaxed);
        let (all_low, _) = union_all_low_gate(r, s_n, LOW_GATE_SHARE);
        UNION_ALL_LOW.fetch_add(all_low as u64, Ordering::Relaxed);
        UNION_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    uniq
}

/// The experts routed at a single position `s` (its top-k selection), in selection
/// order. For per-sequence prefetch prediction in batched decode, where position `s`
/// maps to sequence `s`.
pub fn routed_at(r: &Routed, s: usize) -> Vec<i32> {
    (0..r.keff[s] as usize)
        .map(|kk| r.idx[s * r.k + kk])
        .collect()
}

/// The router's own ranking of the top `n` experts for a **single** position — the
/// selection order [`route`] would produce, and nothing else.
///
/// This exists for the router look-ahead ([`crate::model`]), which runs layer `L+1`'s
/// router against layer `L`'s output to learn which experts that layer is *about* to
/// want. Prediction needs the ranking; it does not need gate weights, `norm_topk`
/// renormalization, `routed_scale`, or the negligible-tail truncation, so none of
/// that is computed.
///
/// It deliberately does **not** touch the `COLI_GATE_STATS` accumulators. Those tally
/// the *authoritative* routing decisions, and a speculative call folded into them
/// would silently double-count every layer — the same reason a speculative read is
/// not counted as a cache miss.
///
/// Ranking is by the bias-augmented `choice`, ties to the lowest index, exactly as in
/// `route`'s selection loop: this must be the router's order, not an approximation of
/// it, or the rank-precision profile the look-ahead's width is chosen from would not
/// describe the thing being measured.
///
/// Returns at most `n` ids; fewer only when the row is degenerate (all-NaN logits
/// select nothing, as in `route`).
pub fn route_ranks(
    x: &[f32],
    router_w: &[f32],
    router_bias: &[f32],
    d_n: usize,
    e_n: usize,
    n: usize,
) -> Vec<i32> {
    let n = n.min(e_n);
    if n == 0 || x.len() < d_n || router_bias.len() < e_n || router_w.len() < d_n * e_n {
        return Vec::new();
    }
    let mut logits = vec![0f32; e_n];
    // Single row, so the decode split in `route` is the only shape that applies:
    // parallelize across experts, each output element keeping its own left-to-right
    // accumulation so the logits are bit-identical to the serial kernel.
    if d_n.saturating_mul(e_n) < (1 << 20) {
        matmul_f32(&mut logits, x, router_w, 1, d_n, e_n);
    } else {
        peregrine_par::par_chunks_mut(
            &mut logits,
            1,
            e_n,
            peregrine_par::PAR_MATMUL_MIN,
            |start, end, chunk| {
                matmul_f32(
                    chunk,
                    x,
                    &router_w[start * d_n..end * d_n],
                    1,
                    d_n,
                    end - start,
                );
            },
        );
    }
    let mut choice = vec![0f32; e_n];
    for e in 0..e_n {
        choice[e] = sigmoidf(logits[e]) + router_bias[e];
    }
    let mut out: Vec<i32> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = -1i32;
        let mut bv = f32::NEG_INFINITY;
        for (e, &c) in choice.iter().enumerate().take(e_n) {
            if out.contains(&(e as i32)) {
                continue;
            }
            if c > bv {
                bv = c;
                best = e as i32;
            }
        }
        // Degenerate row (every candidate NaN): stop rather than emit a `-1` that
        // would index out of bounds downstream.
        if best < 0 {
            break;
        }
        out.push(best);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_share_zero_keeps_every_selection() {
        // Off is the default and must be exactly the historical behaviour.
        let w = vec![0.9f32, 0.05, 0.03, 0.02];
        assert_eq!(negligible_tail(&w, 4, 0.0), 0);
        assert_eq!(negligible_tail(&w, 4, -1.0), 0);
    }

    #[test]
    fn negligible_tail_drops_only_the_trailing_run() {
        // Shares: .9/.05/.03/.02 — the last three are each under 6%.
        let w = vec![0.9f32, 0.05, 0.03, 0.02];
        assert_eq!(negligible_tail(&w, 4, 0.06), 3);
        assert_eq!(
            negligible_tail(&w, 4, 0.04),
            2,
            "only .03 and .02 are under 4%"
        );
        assert_eq!(negligible_tail(&w, 4, 0.01), 0, "nothing is under 1%");
        // A big weight *after* a small one stops the scan: only a trailing run
        // goes, because selection order is not weight order (bias-augmented
        // `choice` picks, the plain sigmoid is stored).
        let interleaved = vec![0.5f32, 0.01, 0.48, 0.01];
        assert_eq!(
            negligible_tail(&interleaved, 4, 0.05),
            1,
            "the 0.48 halts the scan"
        );
    }

    #[test]
    fn negligible_tail_always_leaves_one_expert() {
        // Even an all-tiny row keeps something: a position with no routed expert
        // would fall back to the shared expert's contribution alone.
        let w = vec![0.25f32, 0.25, 0.25, 0.25];
        assert_eq!(negligible_tail(&w, 4, 0.99), 3, "at most k-1 dropped");
        assert_eq!(
            negligible_tail(&[1.0], 1, 0.99),
            0,
            "a single expert is never dropped"
        );
        // Degenerate rows are left alone rather than divided by zero.
        assert_eq!(negligible_tail(&[0.0, 0.0], 2, 0.5), 0);
        assert_eq!(negligible_tail(&[f32::NAN, 1.0], 2, 0.5), 0);
    }

    #[test]
    fn route_truncates_and_renormalizes_to_the_original_scale() {
        // End-to-end through `route`: one dominant expert and one negligible one.
        // The negligible expert must be dropped and the survivor must still carry
        // the full `routed_scale`, so the MoE sum does not silently shrink by the
        // dropped mass.
        let x = vec![1.0f32];
        // Two experts with very different logits → very different sigmoids.
        let router_w = vec![6.0f32, -6.0];
        let bias = vec![0.0f32, 0.0];
        let cfg = |ms: f32| RouterCfg {
            s_n: 1,
            d_n: 1,
            e_n: 2,
            k: 2,
            norm_topk: true,
            routed_scale: 2.5,
            min_share: ms,
        };
        let off = route(&x, &router_w, &bias, cfg(0.0));
        assert_eq!(off.keff[0], 2, "disabled keeps both");
        let on = route(&x, &router_w, &bias, cfg(0.05));
        assert_eq!(on.keff[0], 1, "the negligible expert is dropped");
        assert_eq!(
            on.idx[0], off.idx[0],
            "the survivor is still the top expert"
        );
        // Renormalized: the kept weights sum to `routed_scale` in both cases.
        let sum_on: f32 = on.w[..on.keff[0] as usize].iter().sum();
        let sum_off: f32 = off.w[..off.keff[0] as usize].iter().sum();
        assert!(
            (sum_on - 2.5).abs() < 1e-5,
            "kept mass must still be routed_scale, got {sum_on}"
        );
        assert!(
            (sum_off - 2.5).abs() < 1e-5,
            "baseline sums to routed_scale, got {sum_off}"
        );
    }

    /// A deterministic pseudo-random router, so the ranking under test has a
    /// non-trivial order rather than the identity permutation.
    fn synth_router(d_n: usize, e_n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1 << 24) as f32) - 0.5
        };
        let x: Vec<f32> = (0..d_n).map(|_| next()).collect();
        let w: Vec<f32> = (0..d_n * e_n).map(|_| next()).collect();
        let bias: Vec<f32> = (0..e_n).map(|_| next() * 0.25).collect();
        (x, w, bias)
    }

    #[test]
    fn route_ranks_is_the_routers_own_selection_order() {
        // The look-ahead's whole claim is that it asks the router rather than a
        // statistic over the router's past answers. If this prefix ever diverged
        // from `route`, the measured rank-precision profile would describe a
        // different predictor than the one shipping.
        let (d_n, e_n, k) = (32usize, 64usize, 8usize);
        let (x, w, bias) = synth_router(d_n, e_n);
        let full = route(
            &x,
            &w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n,
                e_n,
                k,
                norm_topk: true,
                routed_scale: 2.5,
                min_share: 0.0,
            },
        );
        let ranks = route_ranks(&x, &w, &bias, d_n, e_n, k);
        assert_eq!(
            ranks,
            full.idx[..k],
            "look-ahead ranking must be the router's selection order"
        );
        // A prefix request is the same prefix, not a re-ranking.
        assert_eq!(route_ranks(&x, &w, &bias, d_n, e_n, 3), full.idx[..3]);
    }

    #[test]
    fn route_refuses_short_router_bias_without_panicking() {
        let (s_n, d_n, e_n, k) = (2usize, 4usize, 8usize, 2usize);
        let x = vec![0.25f32; s_n * d_n];
        let w = vec![0.1f32; e_n * d_n];
        let r = route(
            &x,
            &w,
            &[0.0; 2],
            RouterCfg {
                s_n,
                d_n,
                e_n,
                k,
                norm_topk: true,
                routed_scale: 1.0,
                min_share: 0.0,
            },
        );
        assert_eq!(r.keff, vec![0, 0]);
        assert_eq!(r.idx.len(), s_n * k);
        assert_eq!(r.w, vec![0.0; s_n * k]);
    }

    #[test]
    fn route_ranks_is_bounded_and_refuses_a_malformed_call() {
        let (d_n, e_n) = (8usize, 16usize);
        let (x, w, bias) = synth_router(d_n, e_n);
        assert_eq!(
            route_ranks(&x, &w, &bias, d_n, e_n, 99).len(),
            e_n,
            "clamped to the expert count"
        );
        assert!(route_ranks(&x, &w, &bias, d_n, e_n, 0).is_empty());
        // Short tensors return empty rather than indexing out of bounds — the
        // look-ahead is advisory, so a malformed call must degrade, not panic.
        assert!(route_ranks(&x[..2], &w, &bias, d_n, e_n, 4).is_empty());
        assert!(route_ranks(&x, &w[..4], &bias, d_n, e_n, 4).is_empty());
        assert!(route_ranks(&x, &w, &bias[..2], d_n, e_n, 4).is_empty());
    }

    #[test]
    fn route_ranks_leaves_the_gate_accumulators_alone() {
        // Speculation must not be tallied as an authoritative routing decision,
        // for the same reason a speculative read is not a cache miss. (Under the
        // default `COLI_GATE_STATS` off, both reads are `None`; the assertion is
        // that the call is not what changes that.)
        let (d_n, e_n) = (8usize, 16usize);
        let (x, w, bias) = synth_router(d_n, e_n);
        let before = gate_stats_snapshot();
        let ranks = route_ranks(&x, &w, &bias, d_n, e_n, 6);
        assert_eq!(
            ranks.len(),
            6,
            "the ranking is still produced — this asserts silence, not inaction"
        );
        assert_eq!(before, gate_stats_snapshot());
    }

    #[test]
    fn route_ranks_survives_an_all_nan_row() {
        let e_n = 4usize;
        let x = vec![f32::NAN; 2];
        let w = vec![1.0f32; 2 * e_n];
        let bias = vec![0.0f32; e_n];
        // `NaN > x` is false, so nothing is ever "best" — `route` records a short
        // `keff` there and this must likewise come back short, never with a `-1`.
        let ranks = route_ranks(&x, &w, &bias, 2, e_n, 3);
        assert!(
            ranks.is_empty(),
            "degenerate row selects nothing, got {ranks:?}"
        );
    }

    #[test]
    fn gate_share_counts_the_negligible_tail() {
        // A peaked position: two experts carry 90% of the mass, six split 10%.
        let w = vec![0.45f32, 0.45, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01];
        let thr = [0.05f32, 0.03, 0.015];
        let mut out = [0u64; 3];
        gate_share_below(&w, 8, 8, &thr, &mut out);
        assert_eq!(out[0], 6, "six experts below a 5% share");
        assert_eq!(out[1], 6, "six below 3%");
        assert_eq!(out[2], 2, "two below 1.5%");
    }

    #[test]
    fn gate_share_is_invariant_to_uniform_scaling() {
        // `norm_topk` and `routed_scale` multiply every weight alike, so the
        // measurement must not depend on whether they ran.
        let base = vec![0.5f32, 0.3, 0.15, 0.05];
        let thr = [0.1f32];
        let mut a = [0u64; 1];
        gate_share_below(&base, 4, 4, &thr, &mut a);
        let scaled: Vec<f32> = base.iter().map(|v| v * 2.5).collect();
        let mut b = [0u64; 1];
        gate_share_below(&scaled, 4, 4, &thr, &mut b);
        assert_eq!(a, b, "scaling every weight must not change the shares");
        assert_eq!(a[0], 1, "only the 0.05 share is below 10%");
    }

    #[test]
    fn gate_share_ignores_unfilled_slots_and_degenerate_rows() {
        // Only `keff` entries are real; the rest are zeroed padding and must not
        // be counted as a negligible tail.
        let w = vec![0.6f32, 0.4, 0.0, 0.0];
        let thr = [0.1f32];
        let mut out = [0u64; 1];
        gate_share_below(&w, 2, 4, &thr, &mut out);
        assert_eq!(out[0], 0, "padding slots are not routed experts");
        // All-zero and empty rows contribute nothing rather than dividing by zero.
        let mut z = [0u64; 1];
        gate_share_below(&[0.0, 0.0], 2, 2, &thr, &mut z);
        assert_eq!(z[0], 0);
        let mut e = [0u64; 1];
        gate_share_below(&[], 0, 0, &thr, &mut e);
        assert_eq!(e[0], 0);
    }

    #[test]
    fn gate_share_of_a_flat_router_finds_no_tail() {
        // Maximum routing entropy: eight equal experts, each a 12.5% share, so no
        // threshold below that fires. This is the case where truncation buys
        // nothing — the measurement has to be able to say so.
        let w = vec![1.0f32; 8];
        let thr = [0.05f32, 0.12];
        let mut out = [0u64; 2];
        gate_share_below(&w, 8, 8, &thr, &mut out);
        assert_eq!(out, [0, 0], "a uniform router has no negligible tail");
    }

    #[test]
    fn selects_by_bias_weights_by_sigmoid() {
        // E=4, D=1, x=[1]. router rows = raw logits [2,-1,0.5,3]; bias pushes
        // expert 3 below expert 2 for *selection*, but weights stay sigmoid.
        let x = [1.0f32];
        let router_w = [2.0f32, -1.0, 0.5, 3.0]; // [E=4, D=1]
        let bias = [0.0f32, 0.0, 0.0, -0.5];
        let r = route(
            &x,
            &router_w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n: 1,
                e_n: 4,
                k: 2,
                norm_topk: true,
                routed_scale: 1.0,
                min_share: 0.0,
            },
        );

        // choice = [σ2, σ-1, σ0.5, σ3-0.5] = [.8808,.2689,.6225,.4526]
        // top-2 → experts 0 and 2
        assert_eq!(&r.idx[..], &[0, 2]);
        // weights = sigmoid(2), sigmoid(0.5), normalized
        let (s0, s2) = (sigmoidf(2.0), sigmoidf(0.5));
        let sum = s0 + s2;
        assert!((r.w[0] - s0 / sum).abs() < 1e-5);
        assert!((r.w[1] - s2 / sum).abs() < 1e-5);
        assert!((r.w[0] + r.w[1] - 1.0).abs() < 1e-5); // normalized
    }

    #[test]
    fn routed_scale_applies_after_norm() {
        let x = [1.0f32];
        let router_w = [2.0f32, 0.5];
        let bias = [0.0f32, 0.0];
        let r = route(
            &x,
            &router_w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n: 1,
                e_n: 2,
                k: 2,
                norm_topk: true,
                routed_scale: 2.5,
                min_share: 0.0,
            },
        );
        // normalized weights sum to 1, then ×2.5
        assert!((r.w[0] + r.w[1] - 2.5).abs() < 1e-5);
    }

    #[test]
    fn batching_erases_the_per_token_precision_decision() -> Result<(), peregrine_core::Error> {
        // **The tension gate-mass mixed-precision loading has to face.** The
        // read is issued once per *union* entry, not once per row. An expert
        // that one row barely wants and another leans on must be read at the
        // higher precision — so the saving exists only where *every* routing
        // row is low-gate, and that gets rarer as the batch grows.
        //
        // Two rows, both routing expert 0. Row 0 leans on it, row 1 barely uses
        // it. `gate_share_below` would count one low-gate selection; the read
        // cannot act on that, and this is the number that says so.
        let r = Routed {
            idx: vec![0, 1, 0, 2],
            // Expert 1's share is 0.005, strictly under the 1% threshold —
            // exactly 0.01 would sit on the boundary and prove nothing.
            w: vec![0.995, 0.005, 0.001, 0.999],
            keff: vec![2, 2],
            k: 2,
        };
        let (all_low, distinct) = union_all_low_gate(&r, 2, LOW_GATE_SHARE);
        assert_eq!(distinct, 3, "experts 0, 1 and 2 are read");
        assert_eq!(
            all_low, 1,
            "only expert 1 is low-gate for every row that wants it"
        );

        // Alone, row 1 would license reading expert 0 at low precision. Batched
        // with row 0, it does not — the same expert, the same gate weights, a
        // different answer purely because of who it shares a read with.
        let solo = Routed {
            idx: vec![0, 2],
            w: vec![0.001, 0.999],
            keff: vec![2],
            k: 2,
        };
        let (alone, _) = union_all_low_gate(&solo, 1, LOW_GATE_SHARE);
        assert_eq!(
            alone, 1,
            "expert 0 is low-gate when it is read for one row only"
        );
        Ok(())
    }

    #[test]
    fn an_unfilled_slot_does_not_dilute_the_gate_share() -> Result<(), peregrine_core::Error> {
        // `keff < k` after `COLI_ROUTE_MIN_SHARE` truncation. Shares must be
        // taken over the *kept* mass, or a truncated position would report
        // every survivor as more dominant than it is and hide the low-gate
        // tail this measurement exists to find.
        let r = Routed {
            idx: vec![0, 1, -1, -1],
            w: vec![0.5, 0.5, 0.0, 0.0],
            keff: vec![2],
            k: 4,
        };
        let (all_low, distinct) = union_all_low_gate(&r, 1, LOW_GATE_SHARE);
        assert_eq!(
            (all_low, distinct),
            (0, 2),
            "two experts at 50% each, neither low"
        );
        // A position with no kept experts contributes nothing rather than
        // dividing by zero.
        let empty = Routed {
            idx: vec![0, 1],
            w: vec![0.0, 0.0],
            keff: vec![0],
            k: 2,
        };
        assert_eq!(union_all_low_gate(&empty, 1, LOW_GATE_SHARE), (0, 0));
        Ok(())
    }

    #[test]
    fn parallel_router_matmul_is_bit_identical() {
        // The router matmul is parallelized around the kernel (each output keeps
        // its own left-to-right accumulation), so every dispatch path must agree
        // exactly — a one-ULP difference could flip a near-tie top-k selection
        // and route a different expert.
        let (d_n, e_n) = (2048usize, 96usize); // above the parallel-dispatch threshold
        let mut lcg = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((lcg >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let router_w: Vec<f32> = (0..e_n * d_n).map(|_| next()).collect();
        let bias = vec![0f32; e_n];
        for s_n in [1usize, 4] {
            let x: Vec<f32> = (0..s_n * d_n).map(|_| next()).collect();
            // Reference: the serial kernel, computed directly.
            let mut want = vec![0f32; s_n * e_n];
            matmul_f32(&mut want, &x, &router_w, s_n, d_n, e_n);
            let r = route(
                &x,
                &router_w,
                &bias,
                RouterCfg {
                    s_n,
                    d_n,
                    e_n,
                    k: 4,
                    norm_topk: false,
                    routed_scale: 1.0,
                    min_share: 0.0,
                },
            );
            // The routed weights are sigmoid(logit), so compare through it.
            for s in 0..s_n {
                for kk in 0..r.keff[s] as usize {
                    let e = r.idx[s * r.k + kk] as usize;
                    let expect = sigmoidf(want[s * e_n + e]);
                    assert_eq!(r.w[s * r.k + kk], expect, "s={s} kk={kk} e={e} (s_n={s_n})");
                }
            }
        }
    }

    #[test]
    fn batch_union_dedups() {
        // 2 positions, K=2: experts {0,2} and {2,3} → union {0,2,3}
        let r = Routed {
            idx: vec![0, 2, 2, 3],
            w: vec![1.0; 4],
            keff: vec![2, 2],
            k: 2,
        };
        let u = batch_union(&r, 2);
        assert_eq!(u, vec![0, 2, 3]); // first-seen order
    }

    #[test]
    fn union_stats_are_silent_unless_asked() {
        // Default-off is the contract: a caller must not be able to mistake
        // "the knob is off" for "no sharing was observed". The knob is read
        // once into a OnceLock, so this asserts the shipped default rather than
        // trying to toggle it mid-process.
        let r = Routed {
            idx: vec![0, 2, 2, 3],
            w: vec![1.0; 4],
            keff: vec![2, 2],
            k: 2,
        };
        assert_eq!(
            batch_union(&r, 2).len(),
            3,
            "the call still has to work with the tally off"
        );
        if std::env::var("COLI_UNION_STATS").is_err() {
            assert!(
                union_stats_snapshot().is_none(),
                "off by default, and 'off' is not 'zero'"
            );
        }
    }

    #[test]
    fn union_sharing_factor_is_selections_over_distinct() {
        // The quantity the counter exists to report. 2 positions x top-2 = 4
        // selections over 3 distinct experts → each read serves 4/3 selections.
        // This is the arithmetic behind the 4.4x-vs-1.26x disagreement, so it is
        // worth pinning even though the tally itself is env-gated.
        let r = Routed {
            idx: vec![0, 2, 2, 3],
            w: vec![1.0; 4],
            keff: vec![2, 2],
            k: 2,
        };
        let distinct = batch_union(&r, 2).len() as u64;
        let selections: u64 = (0..2).map(|s| r.keff[s].max(0) as u64).sum();
        assert_eq!((selections, distinct), (4, 3));
        assert!((selections as f64 / distinct as f64 - 4.0 / 3.0).abs() < 1e-12);

        // Fully disjoint routing shares nothing: the factor is exactly 1.0, the
        // floor a disk-bound engine gets no amortization from.
        let d = Routed {
            idx: vec![0, 1, 2, 3],
            w: vec![1.0; 4],
            keff: vec![2, 2],
            k: 2,
        };
        assert_eq!(batch_union(&d, 2).len(), 4);
    }

    #[test]
    fn selection_short_of_k_reports_keff_and_stays_in_range() {
        // k > e_n: after every expert is taken there is nothing left to select.
        // The old code stored -1 and then indexed `logit[-1 as usize]`.
        // `Cfg::validate` rejects this config, so this is the defence in depth.
        let x = [1.0f32];
        let router_w = [1.0f32, 2.0];
        let bias = [0.0f32, 0.0];
        let r = route(
            &x,
            &router_w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n: 1,
                e_n: 2,
                k: 4,
                norm_topk: false,
                routed_scale: 1.0,
                min_share: 0.0,
            },
        );
        assert_eq!(r.keff[0], 2, "only two experts exist to keep");
        assert!(
            r.idx.iter().all(|&e| e >= 0 && (e as usize) < 2),
            "no out-of-range expert ids: {:?}",
            r.idx
        );
        assert_eq!(&r.w[2..], &[0.0, 0.0], "unfilled slots carry zero weight");
    }

    #[test]
    fn nan_scores_do_not_emit_invalid_experts() {
        // NaN logits make every `choice[e] > bv` comparison false, so nothing is
        // ever selected — this must yield keff 0, not a -1 expert id.
        let x = [f32::NAN];
        let router_w = [1.0f32, 1.0];
        let bias = [0.0f32, 0.0];
        let r = route(
            &x,
            &router_w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n: 1,
                e_n: 2,
                k: 2,
                norm_topk: false,
                routed_scale: 1.0,
                min_share: 0.0,
            },
        );
        assert_eq!(r.keff[0], 0, "no selection is possible from NaN scores");
        assert!(r.idx.iter().all(|&e| e >= 0 && (e as usize) < 2));
        assert!(
            super::batch_union(&r, 1).is_empty(),
            "no experts are routed"
        );
    }

    #[test]
    fn ties_go_to_lowest_index() {
        // two experts with identical choice → lowest index selected first
        let x = [1.0f32];
        let router_w = [1.0f32, 1.0, 1.0];
        let bias = [0.0f32, 0.0, 0.0];
        let r = route(
            &x,
            &router_w,
            &bias,
            RouterCfg {
                s_n: 1,
                d_n: 1,
                e_n: 3,
                k: 2,
                norm_topk: false,
                routed_scale: 1.0,
                min_share: 0.0,
            },
        );
        assert_eq!(&r.idx[..], &[0, 1]);
    }

    #[test]
    fn expert_budget_zero_is_a_noop() {
        let mut r = Routed {
            idx: vec![0, 1, 2, 3],
            w: vec![0.4, 0.3, 0.2, 0.1],
            keff: vec![2, 2],
            k: 2,
        };
        assert_eq!(super::apply_expert_budget(&mut r, 2, 0, true, 1.0), 0);
        assert_eq!(
            (r.idx, r.w, r.keff),
            (vec![0, 1, 2, 3], vec![0.4, 0.3, 0.2, 0.1], vec![2, 2])
        );
    }

    #[test]
    fn expert_budget_keeps_top_mass_and_renormalizes() {
        // Mass {0:0.4, 1:0.1, 2:0.2, 3:0.1}; budget 2 keeps {0,2} by mass.
        let mut r = Routed {
            idx: vec![0, 1, 2, 3],
            w: vec![0.4, 0.1, 0.2, 0.1],
            keff: vec![2, 2],
            k: 2,
        };
        let dropped = super::apply_expert_budget(&mut r, 2, 2, true, 1.0);
        assert_eq!(dropped, 2);
        assert_eq!(r.keff, vec![1, 1]);
        assert_eq!(&r.idx[..], &[0, 0, 2, 0]);
        let s0: f32 = r.w[..1].iter().sum();
        let s1: f32 = r.w[2..3].iter().sum();
        assert!(
            (s0 - 1.0).abs() < 1e-6,
            "survivors renormalize to routed_scale, got {s0}"
        );
        assert!(
            (s1 - 1.0).abs() < 1e-6,
            "survivors renormalize to routed_scale, got {s1}"
        );
    }

    #[test]
    fn expert_budget_fitting_union_is_a_noop() {
        let mut r = Routed {
            idx: vec![0, 2, 2, 3],
            w: vec![1.0; 4],
            keff: vec![2, 2],
            k: 2,
        };
        assert_eq!(super::apply_expert_budget(&mut r, 2, 8, false, 1.0), 0);
        assert_eq!(super::batch_union(&r, 2), vec![0, 2, 3]);
    }

    #[test]
    fn route_topp_off_is_a_noop() {
        let mut r = Routed {
            idx: vec![0, 1],
            w: vec![0.9, 0.1],
            keff: vec![2],
            k: 2,
        };
        assert_eq!(super::apply_route_topp(&mut r, 1, 0.0, true, 1.0), 0);
        assert_eq!((r.idx, r.w, r.keff), (vec![0, 1], vec![0.9, 0.1], vec![2]));
    }

    #[test]
    fn route_topp_keeps_cumulative_prefix_and_renormalizes() {
        // Weights [0.7, 0.2, 0.1], topp 0.8 → keep [0.7, 0.2] (cum 0.9 ≥ 0.8).
        let mut r = Routed {
            idx: vec![0, 1, 2],
            w: vec![0.7, 0.2, 0.1],
            keff: vec![3],
            k: 3,
        };
        assert_eq!(super::apply_route_topp(&mut r, 1, 0.8, true, 1.0), 1);
        assert_eq!(r.keff, vec![2]);
        assert_eq!(&r.idx[..], &[0, 1, 0]);
        let sum: f32 = r.w[..2].iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "survivors renormalize, got {sum}");
        // Full mass keeps everything.
        let mut full = Routed {
            idx: vec![0, 1, 2],
            w: vec![0.7, 0.2, 0.1],
            keff: vec![3],
            k: 3,
        };
        assert_eq!(super::apply_route_topp(&mut full, 1, 1.0, false, 1.0), 0);
    }
}
