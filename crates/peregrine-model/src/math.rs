//! Elementary numerics ported exactly from `c/glm.c` — the building blocks of
//! the forward pass. RMSNorm accumulates in f64 then rounds to f32 (matching the
//! C), RoPE uses GLM's interleaved-in / split-half-out layout.

use peregrine_core::Cfg;

/// RMSNorm: `out[i] = x[i] * rsqrt(mean(x²) + eps) * w[i]`. Port of `rmsnorm`
/// (`c/glm.c:1208`) — accumulates sum-of-squares in `f64` via
/// [`peregrine_kernels::rmsnorm_f32`] (AVX2+FMA on x86_64, `<= 1` ULP vs
/// sequential `f64` scalar).
pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    // An empty row has no mean square to normalize by (0/0 = NaN); a norm
    // weight shorter than the row would index out of bounds. Both mean the
    // caller passed mismatched tensors, so leave `out` untouched.
    peregrine_kernels::rmsnorm_f32(x, w, eps, out);
}

/// In-place RMSNorm — identical arithmetic to [`rmsnorm`] with `out == x`, but
/// without the caller-side scratch copy that aliasing would otherwise force.
/// The sum of squares is accumulated over the whole row before any element is
/// written, so reading and writing the same buffer is safe.
pub fn rmsnorm_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    peregrine_kernels::rmsnorm_inplace_f32(v, w, eps);
}

/// Classic LayerNorm (mean + variance, weight + bias) — used by the DSA indexer
/// k_norm. Port of `layernorm` (`c/glm.c:1213`).
pub fn layernorm(v: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = v.len();
    if n == 0 || w.len() < n || b.len() < n {
        return; // mismatched norm tensors — see `rmsnorm`
    }
    let mut mu = 0f64;
    for &x in v.iter() {
        mu += x as f64;
    }
    mu /= n as f64;
    let mut var = 0f64;
    for &x in v.iter() {
        let d = x as f64 - mu;
        var += d * d;
    }
    var /= n as f64;
    let r = 1.0 / (var as f32 + eps).sqrt();
    for i in 0..n {
        v[i] = (v[i] - mu as f32) * r * w[i] + b[i];
    }
}

/// In-place softmax with max subtraction. Port of `softmax` (`c/glm.c:1219`).
///
/// Degenerate rows fall back to a uniform distribution rather than producing
/// NaNs: an all-`-inf` row (every key masked) would otherwise compute
/// `-inf - -inf = NaN` for every entry, and a non-finite sum would divide the
/// whole row to NaN. A NaN row poisons the logits and makes greedy decode latch
/// onto one token forever, so it must never leave this function.
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        let u = 1.0 / x.len() as f32;
        x.fill(u);
        return;
    }
    let mut s = 0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    if !s.is_finite() || s <= 0.0 {
        let u = 1.0 / x.len() as f32;
        x.fill(u);
        return;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

#[inline]
pub fn sigmoidf(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn siluf(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU elementwise: `g[i] = silu(g[i]) * u[i]`, in place — the fused
/// gate/up activation used by every MLP (`c/glm.c:3097`, etc.).
/// Keeps exact libm `exp()` (vectorized `peregrine_kernels::silu_mul_f32` and
/// `softmax_f32` remain opt-in because their Cody-Waite minimax `exp` differs
/// by 4–12 ULP from libm).
pub fn silu_mul(g: &mut [f32], u: &[f32]) {
    let n = g.len().min(u.len());
    if dead_measure_enabled() {
        let (zeros, total) = silu_mul_counted(&mut g[..n], &u[..n]);
        DEAD_ZEROS.fetch_add(zeros, std::sync::atomic::Ordering::Relaxed);
        DEAD_TOTAL.fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    } else {
        for (gi, &ui) in g[..n].iter_mut().zip(&u[..n]) {
            *gi = siluf(*gi) * ui;
        }
    }
}

/// [`silu_mul`] plus an exact-zero count of its outputs (`COLI_DEAD_MEASURE=1`).
fn silu_mul_counted(g: &mut [f32], u: &[f32]) -> (u64, u64) {
    let (mut zeros, mut total) = (0u64, 0u64);
    let n = g.len().min(u.len());
    for (gi, &ui) in g[..n].iter_mut().zip(&u[..n]) {
        *gi = siluf(*gi) * ui;
        total += 1;
        if *gi == 0.0 {
            zeros += 1;
        }
    }
    (zeros, total)
}

/// Process-global dead-intermediate counters (`COLI_DEAD_MEASURE=1`).
/// Relaxed atomics: these are measurement, not synchronization — a lost
/// increment under contention only understates the fraction slightly, and
/// the counters are read at calib-sidecar write time, never in a decision.
static DEAD_ZEROS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEAD_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn dead_measure_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("COLI_DEAD_MEASURE").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `(exact-zero outputs, total outputs)` counted by [`silu_mul`] since
/// process start (or the last [`reset_dead_stats`]). Both zero when the
/// measurement was never enabled.
pub fn dead_stats() -> (u64, u64) {
    (
        DEAD_ZEROS.load(std::sync::atomic::Ordering::Relaxed),
        DEAD_TOTAL.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn reset_dead_stats() {
    DEAD_ZEROS.store(0, std::sync::atomic::Ordering::Relaxed);
    DEAD_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Row-batched [`silu_mul`] over `rows` rows of `width`: `g[r, :] =
/// silu(g[r, :]) * u[r, :]`. Rows are independent (pure elementwise), so the
/// pool split is bit-identical; only rows wide enough to cover the dispatch
/// go parallel (same 256-wide rule as `rmsnorm_rows`), narrow shapes stay on
/// the serial loop above.
pub fn silu_mul_rows(g: &mut [f32], u: &[f32], rows: usize, width: usize) {
    let gate = if width >= 256 {
        peregrine_par::PAR_ROWS_MIN
    } else {
        usize::MAX
    };
    peregrine_par::par_chunks_mut(g, width, rows, gate, |start, end, g_chunk| {
        for r in start..end {
            let gr = &mut g_chunk[(r - start) * width..(r - start + 1) * width];
            let ur = &u[r * width..(r + 1) * width];
            silu_mul(gr, ur);
        }
    });
}

/// The inverse frequencies `theta^(-2j/qk)` for one RoPE lane count. They depend
/// only on the config, so they are computed once and shared by every rotation
/// instead of being re-derived with `powf` per head, per token, per layer.
#[derive(Clone, Debug)]
pub struct RopeTable {
    inv: Vec<f32>,
}

impl RopeTable {
    /// Build the table for `qk` lanes (`qk/2` pairs) at `theta`.
    pub fn new(qk: usize, theta: f32) -> RopeTable {
        let half = qk / 2;
        let inv = (0..half)
            .map(|j| theta.powf(-2.0 * j as f32 / qk as f32))
            .collect();
        RopeTable { inv }
    }

    /// The table for a config's attention RoPE lanes.
    pub fn from_cfg(c: &Cfg) -> RopeTable {
        RopeTable::new(c.qk_rope.max(0) as usize, c.theta)
    }

    /// Number of rotated pairs (`qk/2`).
    pub fn pairs(&self) -> usize {
        self.inv.len()
    }

    /// Fill `cos_out[..half]` and `sin_out[..half]` for position `pos`, so
    /// callers rotating many heads at the same position compute `cos`/`sin`
    /// once per position instead of once per head.
    pub fn fill_cos_sin(&self, pos: usize, cos_out: &mut [f32], sin_out: &mut [f32]) {
        let half = self.inv.len();
        if half == 0 || cos_out.len() < half || sin_out.len() < half {
            return;
        }
        let p = pos as f32;
        for ((&inv, cs), sn) in self
            .inv
            .iter()
            .zip(&mut cos_out[..half])
            .zip(&mut sin_out[..half])
        {
            let ang = p * inv;
            *cs = ang.cos();
            *sn = ang.sin();
        }
    }
}

/// Apply interleaved RoPE using precomputed per-position `(cos, sin)` tables.
/// Bit-identical to [`rope_interleave_with`]; uses a 256-float stack buffer so
/// common head dimensions allocate nothing.
pub fn rope_interleave_cs(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len().min(sin.len());
    if half == 0 || v.len() < 2 * half {
        return;
    }
    let mut stack = [0.0f32; 256];
    let heap;
    let inp: &[f32] = if 2 * half <= stack.len() {
        stack[..2 * half].copy_from_slice(&v[..2 * half]);
        &stack[..2 * half]
    } else {
        heap = v[..2 * half].to_vec();
        &heap
    };
    for j in 0..half {
        let (cs, sn) = (cos[j], sin[j]);
        let (a, b) = (inp[2 * j], inp[2 * j + 1]);
        v[j] = a * cs - b * sn;
        v[half + j] = b * cs + a * sn;
    }
}

/// Apply rotate-half ("neox") RoPE using precomputed per-position `(cos, sin)`
/// tables. Bit-identical to [`rope_neox_with`].
pub fn rope_neox_cs(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len().min(sin.len());
    if half == 0 || v.len() < 2 * half {
        return;
    }
    for j in 0..half {
        let (cs, sn) = (cos[j], sin[j]);
        let (a, b) = (v[j], v[half + j]);
        v[j] = a * cs - b * sn;
        v[half + j] = b * cs + a * sn;
    }
}

/// Interleaved RoPE on the first `qk_rope` lanes of `v` at position `pos`.
/// Port of `rope_interleave` (`c/glm.c:1225`): input pairs are interleaved
/// `(2j, 2j+1)`, output is split-half `(j, half+j)`.
pub fn rope_interleave(v: &mut [f32], pos: usize, c: &Cfg) {
    rope_interleave_with(v, pos, &RopeTable::from_cfg(c));
}

/// Rotate-half ("neox") RoPE over the first `2*pairs` lanes of `v`, in place —
/// the pairing HF's `apply_rotary_pos_emb` uses and therefore the one Qwen3
/// checkpoints are trained under. It differs from [`rope_interleave_with`] in
/// *both* respects that matter: input pairs are split-half `(j, half+j)` rather
/// than interleaved `(2j, 2j+1)`, and the output stays in place rather than
/// being permuted. Applying GLM's form to a Qwen head would scramble every
/// position while looking numerically plausible, which is why the pairing is
/// pinned by `rope_neox_matches_the_hand_computed_vector` below.
pub fn rope_neox_with(v: &mut [f32], pos: usize, table: &RopeTable) {
    let half = table.inv.len();
    // Same refusal as the interleaved form: never leave a rotation half-applied.
    if half == 0 || v.len() < 2 * half {
        return;
    }
    let p = pos as f32;
    for (j, &inv) in table.inv.iter().enumerate() {
        let ang = p * inv;
        let (cs, sn) = (ang.cos(), ang.sin());
        let (a, b) = (v[j], v[half + j]);
        v[j] = a * cs - b * sn;
        v[half + j] = b * cs + a * sn;
    }
}

/// [`rope_interleave`] against a precomputed [`RopeTable`] — the hot-path form.
/// Rotating `2*pairs` lanes, this is bit-identical to the `powf`-per-call
/// version (same frequencies, same order of operations). Uses a 256-float stack
/// buffer with heap fallback only when `2*pairs > 256`.
pub fn rope_interleave_with(v: &mut [f32], pos: usize, table: &RopeTable) {
    let half = table.inv.len();
    // A row shorter than the rotated span would leave the rotation half-applied
    // (some lanes rotated and permuted, the rest stale) — refuse instead.
    if half == 0 || v.len() < 2 * half {
        return;
    }
    let mut stack = [0.0f32; 256];
    let heap;
    let inp: &[f32] = if 2 * half <= stack.len() {
        stack[..2 * half].copy_from_slice(&v[..2 * half]);
        &stack[..2 * half]
    } else {
        heap = v[..2 * half].to_vec();
        &heap
    };
    let p = pos as f32;
    for (j, &inv) in table.inv.iter().enumerate() {
        let ang = p * inv;
        let (cs, sn) = (ang.cos(), ang.sin());
        let (a, b) = (inp[2 * j], inp[2 * j + 1]);
        v[j] = a * cs - b * sn;
        v[half + j] = b * cs + a * sn;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with_rope(qk_rope: i64, theta: f32) -> Result<Cfg, peregrine_core::Error> {
        // minimal Cfg for RoPE tests — only qk_rope/theta are read
        let j = serde_json::json!({
            "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1,
            "n_routed_experts": 1, "num_experts_per_tok": 1, "moe_intermediate_size": 4,
            "intermediate_size": 4, "first_k_dense_replace": 0, "q_lora_rank": 0,
            "kv_lora_rank": 1, "qk_nope_head_dim": 1, "qk_rope_head_dim": qk_rope,
            "v_head_dim": 1, "n_shared_experts": 0, "vocab_size": 8, "n_group": 1,
            "topk_group": 1, "rope_parameters": {"rope_theta": theta}
        });
        Cfg::from_json(&j)
    }

    #[test]
    fn rmsnorm_unit_weight() {
        let x = [3.0f32, 4.0]; // mean(x²) = 12.5, rms = sqrt(12.5)
        let w = [1.0f32, 1.0];
        let mut out = [0f32; 2];
        rmsnorm(&mut out, &x, &w, 0.0);
        let r = 1.0 / 12.5f32.sqrt();
        assert!((out[0] - 3.0 * r).abs() < 1e-6);
        assert!((out[1] - 4.0 * r).abs() < 1e-6);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0f32, 2.0, 3.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn rope_pos0_is_deinterleave() -> Result<(), peregrine_core::Error> {
        // pos=0 → all angles 0 → cs=1,sn=0 → output is evens-then-odds
        let c = cfg_with_rope(4, 10000.0)?;
        let mut v = [10.0f32, 11.0, 12.0, 13.0];
        rope_interleave(&mut v, 0, &c);
        assert_eq!(v, [10.0, 12.0, 11.0, 13.0]); // [a0,a1 | b0,b1]
        Ok(())
    }

    #[test]
    fn softmax_degenerate_rows_stay_finite() {
        // Every key masked: the max is -inf, so `x - m` would be NaN. A NaN row
        // reaches argmax and locks greedy decode onto one token forever.
        let mut all_masked = [f32::NEG_INFINITY; 4];
        softmax(&mut all_masked);
        assert!(
            all_masked.iter().all(|v| v.is_finite()),
            "no NaNs: {all_masked:?}"
        );
        assert!(
            (all_masked.iter().sum::<f32>() - 1.0).abs() < 1e-6,
            "uniform fallback sums to 1"
        );
        // Empty rows are a no-op rather than a panic.
        softmax(&mut []);
    }

    #[test]
    fn silu_mul_counted_counts_exact_zeros_and_matches_silu_mul() {
        // Dead-intermediate instrument: exact zeros come from u == 0 or
        // g == 0 (silu(0) == 0); generic dense values must not count. The
        // counted path must also be bit-identical to the plain one — it is
        // the same loop with a comparison added, and a measurement that
        // moved bits would invalidate every number taken with it.
        let mut g = vec![0.0f32, 1.5, -2.0, 3.25, 0.0, -0.5];
        let u = vec![2.0f32, 0.0, 1.0, -1.0, 4.0, 3.0];
        let want: Vec<f32> = g.iter().zip(&u).map(|(&gi, &ui)| siluf(gi) * ui).collect();
        let (zeros, total) = silu_mul_counted(&mut g, &u);
        assert_eq!(total, 6);
        assert_eq!(zeros, 3, "indices 0 (g=0), 1 (u=0), 4 (g=0) are dead");
        assert!(
            g.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
            "counted path must not move a bit"
        );
        // Global counters start consistent: silu_mul (measurement off in
        // tests unless COLI_DEAD_MEASURE is set) never reports zeros>total.
        let (z, t) = dead_stats();
        assert!(z <= t, "dead counters incoherent: {z}/{t}");
    }

    #[test]
    fn silu_mul_rows_matches_serial() {
        // width 512 clears the 256-wide gate (pool splits rows); width 16 stays
        // serial. Both must equal an independent elementwise oracle, exactly.
        for &(rows, width) in &[(17usize, 512usize), (5usize, 16usize)] {
            let g0: Vec<f32> = (0..rows * width)
                .map(|k| (((k * 13 + 1) as f32 * 0.05).sin()) * 3.0)
                .collect();
            let u: Vec<f32> = (0..rows * width)
                .map(|k| (((k * 7 + 5) as f32 * 0.03).cos()) * 3.0)
                .collect();
            let mut par = g0.clone();
            silu_mul_rows(&mut par, &u, rows, width);
            let want: Vec<f32> = g0.iter().zip(&u).map(|(&gi, &ui)| siluf(gi) * ui).collect();
            assert!(
                par.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "silu_mul_rows must be bit-identical (rows={rows}, width={width})"
            );
            assert_eq!(
                crate::testkit::hash_f32_bits(&par),
                crate::testkit::hash_f32_bits(&want),
                "shared hash must agree on identical tensors"
            );
        }
    }

    #[test]
    fn rmsnorm_inplace_matches_out_of_place() {
        let x = [3.0f32, -4.0, 0.5, 2.0];
        let w = [1.5f32, 0.25, -2.0, 1.0];
        let mut out = [0f32; 4];
        rmsnorm(&mut out, &x, &w, 1e-5);
        let mut inplace = x;
        rmsnorm_inplace(&mut inplace, &w, 1e-5);
        assert_eq!(out, inplace, "in-place RMSNorm must be bit-identical");
    }

    #[test]
    fn norms_ignore_mismatched_tensors() {
        // A short norm weight used to index out of bounds (an abort in release).
        let mut v = [1.0f32, 2.0, 3.0];
        rmsnorm_inplace(&mut v, &[1.0], 1e-5);
        assert_eq!(v, [1.0, 2.0, 3.0], "left untouched");
        let mut lv = [1.0f32, 2.0];
        layernorm(&mut lv, &[1.0], &[0.0], 1e-5);
        assert_eq!(lv, [1.0, 2.0]);
    }

    #[test]
    fn rope_table_matches_powf_path() -> Result<(), peregrine_core::Error> {
        let c = cfg_with_rope(8, 10000.0)?;
        let orig = [1.0f32, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75];
        let mut a = orig;
        rope_interleave(&mut a, 13, &c);
        let mut b = orig;
        rope_interleave_with(&mut b, 13, &RopeTable::from_cfg(&c));
        assert_eq!(a, b, "cached frequencies must be bit-identical");
        Ok(())
    }

    #[test]
    fn rope_neox_matches_the_hand_computed_vector() {
        // head_dim 4 → pairs (0,2) and (1,3); theta 10000 → inv = [1, 0.01].
        // pos=1, v=[1,2,3,4]:
        //   j=0: a=1,b=3 → v0 = cos(1) - 3 sin(1),  v2 = 3 cos(1) + sin(1)
        //   j=1: a=2,b=4 → v1 = 2 cos(.01) - 4 sin(.01), v3 = 4 cos(.01) + 2 sin(.01)
        let t = RopeTable::new(4, 10000.0);
        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        rope_neox_with(&mut v, 1, &t);
        let want = [-1.984_110_7, 1.959_900_7, 2.462_377_9, 4.019_799_7];
        for (got, want) in v.iter().zip(want) {
            assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
        }
        // pos=0 is the identity — no permutation, unlike the interleaved form.
        let mut v0 = [1.0f32, 2.0, 3.0, 4.0];
        rope_neox_with(&mut v0, 0, &t);
        assert_eq!(v0, [1.0, 2.0, 3.0, 4.0]);
        // Lanes beyond the table's span are untouched (partial rotary).
        let mut vp = [1.0f32, 2.0, 3.0, 4.0, 9.0, 9.0];
        rope_neox_with(&mut vp, 1, &t);
        assert_eq!(
            &vp[4..],
            &[9.0, 9.0],
            "partial rotary must not touch the pass-through lanes"
        );
    }

    #[test]
    fn rope_preserves_pair_energy() -> Result<(), peregrine_core::Error> {
        // each (a,b) pair is a rotation → magnitude preserved
        let c = cfg_with_rope(4, 10000.0)?;
        let orig = [1.0f32, 2.0, -3.0, 0.5];
        let mut v = orig;
        rope_interleave(&mut v, 7, &c);
        let half = 2;
        for j in 0..half {
            let e_in = orig[2 * j].powi(2) + orig[2 * j + 1].powi(2);
            let e_out = v[j].powi(2) + v[half + j].powi(2);
            assert!((e_in - e_out).abs() < 1e-4, "pair {j}");
        }
        Ok(())
    }

    #[test]
    fn rope_cs_matches_with_including_heap_fallback_over_256() {
        for qk in [8usize, 256, 260] {
            let table = RopeTable::new(qk, 10000.0);
            let half = table.pairs();
            let orig: Vec<f32> = (0..qk).map(|k| (k as f32 * 0.13).sin()).collect();
            let mut a = orig.clone();
            let mut b = orig.clone();
            rope_interleave_with(&mut a, 17, &table);
            let mut cos = vec![0.0f32; half];
            let mut sin = vec![0.0f32; half];
            table.fill_cos_sin(17, &mut cos, &mut sin);
            rope_interleave_cs(&mut b, &cos, &sin);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));

            let mut c = orig.clone();
            let mut d = orig;
            rope_neox_with(&mut c, 17, &table);
            rope_neox_cs(&mut d, &cos, &sin);
            assert!(c.iter().zip(&d).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
