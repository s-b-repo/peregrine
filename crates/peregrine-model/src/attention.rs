//! MLA (Multi-head Latent Attention) — `attention_rows` (`c/glm.c:2329-2638`).
//!
//! Two cores share one projection + KV-append front end:
//!   - [`mla_attention`] — dense reconstruction: rebuild `[k_nope|v]` for every
//!     cached position via `kv_b`, then standard scored attention.
//!   - [`mla_attention_absorb`] — the decode optimization: absorb `kv_b`'s
//!     `k_nope` rows into the query (`qabs`) and score against the latent `Lc`
//!     directly, and project the latent context average through `kv_b`'s value
//!     rows once — no per-token reconstruction. Algebraically identical to dense.
//!
//! DSA sparse selection is deferred (M5 remainder); attending over all cached
//! keys is exactly the "DSA selects everything" case the C engine validates as
//! reproducing dense attention.

use crate::dsa::IndexerWeights;
use crate::math::{rmsnorm_inplace, rope_interleave_with, softmax};
use crate::weight::QtWeight;
use peregrine_core::{f16_to_f32, f32_to_f16, f32_to_f8e4m3, f8e4m3_to_f32, Cfg, Error};
use std::sync::Arc;

/// Element type of the stored KV latents (`COLI_KV_DTYPE`).
///
/// **`F32` is the default and reproduces what shipped, bit for bit.** `F16`
/// halves resident KV — `(512 + 64) × 78` latents per token is 175.5 KiB at f32
/// and 87.8 KiB at f16 — which under `COLI_KV_BUDGET_MB` converts directly into
/// batch slots. Worth doing before any cleverer scheme, because every published
/// KV-quantization result is measured against an fp16 baseline: at f32 the
/// engine starts a full 2× behind the number it would be compared to.
///
/// **`F8`** (OCP FP8 E4M3) halves it again — 43.9 KiB/token at GLM-5.2 shapes,
/// a quarter of the f32 cache — the storage effect vLLM's FP8-KV work measures
/// (its *kernel* speedups are large-GPU tensor-core effects and do not apply
/// here; only the bytes do). The encoder saturates past ±448 rather than
/// producing NaN, so a merely-large latent stays a bounded error instead of
/// poisoning every dot it touches.
///
/// **All three narrower variants change token values.** The latents are
/// stored rounded, so none of them is an output-neutral knob; size them with
/// `Model::prediction_flip_rate`. Expect `F8` to cost roughly an order of
/// magnitude more error than `F16` (3 mantissa bits against 10) — it is a
/// capacity lever for long sessions under a byte budget, not a free win.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum KvDtype {
    #[default]
    F32,
    F16,
    F8,
}

impl KvDtype {
    /// Parse a `COLI_KV_DTYPE` value. `None` for anything unrecognised, so the
    /// caller can report a typo rather than silently picking a dtype — a
    /// mis-spelled value must not quietly change token values.
    pub fn parse(s: &str) -> Option<KvDtype> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "" => Some(KvDtype::F32),
            "f16" | "fp16" | "half" => Some(KvDtype::F16),
            "f8" | "fp8" | "e4m3" | "f8e4m3" => Some(KvDtype::F8),
            _ => None,
        }
    }

    fn elem_size(self) -> usize {
        match self {
            KvDtype::F32 => 4,
            KvDtype::F16 => 2,
            KvDtype::F8 => 1,
        }
    }
}

/// Rows a growing KV buffer reserves at a time once it is longer than this.
/// Below it the buffer still doubles, so short sequences keep the allocation
/// pattern they had; above it the unused tail is bounded by this rather than by
/// the sequence length. See [`KvBuf::reserve_for`].
const KV_GROW_ROWS: usize = 256;

/// Process-wide recycler for KV latent allocations (`COLI_KV_POOL_MB`, 0 = off).
///
/// The last open half of paged/block-pooled KV. The growth overshoot is already
/// bounded by [`KvBuf::reserve_for`]; what remained is that a **finished
/// sequence's buffers go back to the allocator rather than to the next
/// admission**, so every admission re-climbs the same growth ladder —
/// `n_layers × 3` buffers, each reallocating its way up from `Vec::new()`.
///
/// **Recycling happens in `Drop`, not at the engine's retirement points.** There
/// are at least six places a `SeqKv` dies (`active.retain`, the prefill forward
/// error, four early returns in `finish_prefill_chunk`, `active.clear()`,
/// prefix-cache eviction, `Model::reset`) and a hook at each is a hook that can
/// be forgotten when a seventh appears — silently, since a missed hook loses
/// only the benefit and never correctness. `Drop` covers all of them including
/// the refcounted prefix, whose buffers are freed by the `Arc` rather than by
/// any engine code at all.
///
/// **Why this cannot change token values.** A recycled buffer is `clear()`ed
/// before reuse, so its length is 0 and every reader goes through [`KvSpan`],
/// which reads only `[0, len)`. Stale bytes past `len` are unreachable by
/// construction. The pool changes *where an allocation comes from*, never what
/// is in it.
///
/// **Sizing.** The pool holds memory the engine is not using, so its cap is
/// additive to `COLI_KV_BUDGET_MB` rather than inside it: total KV RSS is
/// roughly `budget + pool`. Making it share the budget would have been worse —
/// admission would refuse sequences over memory that is free and about to be
/// handed straight back to them.
struct KvPool {
    f32s: Vec<Vec<f32>>,
    f16s: Vec<Vec<u16>>,
    f8s: Vec<Vec<u8>>,
    bytes: usize,
    cap_bytes: usize,
}

impl KvPool {
    fn new(cap_bytes: usize) -> KvPool {
        KvPool {
            f32s: Vec::new(),
            f16s: Vec::new(),
            f8s: Vec::new(),
            bytes: 0,
            cap_bytes,
        }
    }

    /// Take the **largest** buffer of this dtype with capacity ≥ `min_elems`.
    ///
    /// Largest rather than best-fit, deliberately. The first `reserve_for` on a
    /// virgin buffer asks for a single row, so best-fit would hand back the
    /// smallest scrap in the pool and leave the sequence to climb the ladder
    /// anyway — exactly the cost this exists to remove. Every buffer in the pool
    /// was previously grown to a size some sequence actually needed on this
    /// model, so the largest is the best guess at what the newcomer will need.
    fn take(&mut self, dt: KvDtype, min_elems: usize) -> Option<KvBuf> {
        match dt {
            KvDtype::F32 => {
                let i = Self::pick(self.f32s.iter().map(|v| v.capacity()), min_elems)?;
                let mut v = self.f32s.swap_remove(i);
                self.bytes = self.bytes.saturating_sub(v.capacity() * 4);
                v.clear();
                Some(KvBuf::F32(v))
            }
            KvDtype::F16 => {
                let i = Self::pick(self.f16s.iter().map(|v| v.capacity()), min_elems)?;
                let mut v = self.f16s.swap_remove(i);
                self.bytes = self.bytes.saturating_sub(v.capacity() * 2);
                v.clear();
                Some(KvBuf::F16(v))
            }
            KvDtype::F8 => {
                let i = Self::pick(self.f8s.iter().map(|v| v.capacity()), min_elems)?;
                let mut v = self.f8s.swap_remove(i);
                self.bytes = self.bytes.saturating_sub(v.capacity());
                v.clear();
                Some(KvBuf::F8(v))
            }
        }
    }

    /// Index of the largest-capacity entry that is at least `min_elems`.
    fn pick(caps: impl Iterator<Item = usize>, min_elems: usize) -> Option<usize> {
        caps.enumerate()
            .filter(|&(_, c)| c >= min_elems && c > 0)
            .max_by_key(|&(_, c)| c)
            .map(|(i, _)| i)
    }

    /// Return a buffer for reuse, or drop it if the pool is at its cap. Dropping
    /// is the correct overflow behavior: an unbounded recycler is a memory leak
    /// that reports as "reuse".
    fn give(&mut self, buf: KvBuf) {
        let b = match &buf {
            KvBuf::F32(v) => v.capacity() * 4,
            KvBuf::F16(v) => v.capacity() * 2,
            KvBuf::F8(v) => v.capacity(),
        };
        if b == 0 || self.bytes.saturating_add(b) > self.cap_bytes {
            return;
        }
        self.bytes += b;
        match buf {
            KvBuf::F32(mut v) => {
                v.clear();
                self.f32s.push(v);
            }
            KvBuf::F16(mut v) => {
                v.clear();
                self.f16s.push(v);
            }
            KvBuf::F8(mut v) => {
                v.clear();
                self.f8s.push(v);
            }
        }
    }
}

/// The pool, or `None` when `COLI_KV_POOL_MB` is unset/0 — in which case every
/// hook below is a single `Option` test and allocation behaves exactly as it
/// always has.
fn kv_pool() -> Option<&'static parking_lot::Mutex<KvPool>> {
    static P: std::sync::OnceLock<Option<parking_lot::Mutex<KvPool>>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let mb: usize = std::env::var("COLI_KV_POOL_MB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        if mb == 0 {
            None
        } else {
            Some(parking_lot::Mutex::new(KvPool::new(mb << 20)))
        }
    })
    .as_ref()
}

/// Stored latents in whichever element type the cache was created with.
#[derive(Clone)]
enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
    F8(Vec<u8>),
}

/// Move rows `keep` (ascending, relative to the buffer's own row 0) down so they
/// sit contiguously starting at `from`, then truncate. `copy_within` rather than
/// a fresh allocation because the destination never overtakes the source: `keep`
/// is ascending and every entry is `>= from + its own output index`.
fn gather_rows<T: Copy>(v: &mut Vec<T>, from: usize, keep: &[usize], width: usize) {
    for (out, &src) in keep.iter().enumerate() {
        let (dst_at, src_at) = ((from + out) * width, src * width);
        if dst_at != src_at {
            v.copy_within(src_at..src_at + width, dst_at);
        }
    }
    v.truncate((from + keep.len()) * width);
}

impl KvBuf {
    fn new(dt: KvDtype) -> KvBuf {
        match dt {
            KvDtype::F32 => KvBuf::F32(Vec::new()),
            KvDtype::F16 => KvBuf::F16(Vec::new()),
            KvDtype::F8 => KvBuf::F8(Vec::new()),
        }
    }

    fn dtype(&self) -> KvDtype {
        match self {
            KvBuf::F32(_) => KvDtype::F32,
            KvBuf::F16(_) => KvDtype::F16,
            KvBuf::F8(_) => KvDtype::F8,
        }
    }

    fn elems(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.len(),
            KvBuf::F16(v) => v.len(),
            KvBuf::F8(v) => v.len(),
        }
    }

    fn bytes(&self) -> usize {
        self.elems() * self.dtype().elem_size()
    }

    /// Keep only rows `keep` (ascending, each `< len/width`) of the trailing
    /// block that starts at row `from`, packed contiguously, and drop the rest.
    /// Rows before `from` are untouched.
    fn gather_tail(&mut self, from: usize, keep: &[usize], width: usize) {
        if width == 0 {
            return;
        }
        match self {
            KvBuf::F32(v) => gather_rows(v, from, keep, width),
            KvBuf::F16(v) => gather_rows(v, from, keep, width),
            KvBuf::F8(v) => gather_rows(v, from, keep, width),
        }
    }

    fn push(&mut self, row: &[f32]) {
        self.reserve_for(row.len());
        match self {
            KvBuf::F32(v) => v.extend_from_slice(row),
            KvBuf::F16(v) => v.extend(row.iter().map(|&x| f32_to_f16(x))),
            KvBuf::F8(v) => v.extend(row.iter().map(|&x| f32_to_f8e4m3(x))),
        }
    }

    /// Make room for one more row of `width`, growing by a **bounded** amount.
    ///
    /// `Vec` doubles, so a cache grown one position at a time ends up holding
    /// as much as 2× the capacity it uses. That is not a rounding error at
    /// GLM-5.2's 175.5 KiB/token: a 32-sequence batch of 4 k-token contexts
    /// uses ~23 GB of KV and can have ~46 GB allocated for it. Doubling below
    /// [`KV_GROW_ROWS`] and adding a fixed block above it caps the overshoot at
    /// `min(len, KV_GROW_ROWS)` rows instead of `len`, which costs one extra
    /// reallocation per block and nothing else.
    ///
    /// Cross-sequence reuse is [`KvPool`], hooked below at the one moment it
    /// pays: the first growth of a virgin buffer.
    fn reserve_for(&mut self, width: usize) {
        if width == 0 {
            return;
        }
        let (len, cap) = match self {
            KvBuf::F32(v) => (v.len(), v.capacity()),
            KvBuf::F16(v) => (v.len(), v.capacity()),
            KvBuf::F8(v) => (v.len(), v.capacity()),
        };
        if cap - len >= width {
            return;
        }
        // A virgin buffer (`cap == 0`) is a fresh admission about to climb the
        // whole growth ladder. This is the only point where a recycled
        // allocation replaces that climb rather than merely relocating it: past
        // this, the buffer holds live rows and adopting a pooled one would mean
        // copying them, which is what `reserve_exact` already does and
        // sometimes avoids by extending in place.
        if cap == 0 {
            if let Some(pool) = kv_pool() {
                if let Some(recycled) = pool.lock().take(self.dtype(), width) {
                    *self = recycled;
                    return;
                }
            }
        }
        let grow = width * (len / width).clamp(1, KV_GROW_ROWS);
        match self {
            KvBuf::F32(v) => v.reserve_exact(grow),
            KvBuf::F16(v) => v.reserve_exact(grow),
            KvBuf::F8(v) => v.reserve_exact(grow),
        }
    }

    /// Hand this buffer's allocation to the pool, leaving an empty one behind.
    /// Used by the `Drop` impls; a no-op when pooling is off.
    fn recycle(&mut self) {
        let Some(pool) = kv_pool() else { return };
        let empty = KvBuf::new(self.dtype());
        let taken = std::mem::replace(self, empty);
        pool.lock().give(taken);
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        match self {
            KvBuf::F32(v) => v.capacity(),
            KvBuf::F16(v) => v.capacity(),
            KvBuf::F8(v) => v.capacity(),
        }
    }

    fn truncate(&mut self, elems: usize) {
        match self {
            KvBuf::F32(v) => v.truncate(elems),
            KvBuf::F16(v) => v.truncate(elems),
            KvBuf::F8(v) => v.truncate(elems),
        }
    }

    fn clear(&mut self) {
        self.truncate(0);
    }

    fn run(&self) -> KvRun<'_> {
        match self {
            KvBuf::F32(v) => KvRun::F32(v),
            KvBuf::F16(v) => KvRun::F16(v),
            KvBuf::F8(v) => KvRun::F8(v),
        }
    }

    /// Append a run verbatim. The mixed arms cannot arise — a run always comes
    /// from a buffer of the same cache — but converting beats dropping data if
    /// a future caller ever mixes them.
    fn extend_run(&mut self, r: KvRun) {
        match (self, r) {
            (KvBuf::F32(v), KvRun::F32(s)) => v.extend_from_slice(s),
            (KvBuf::F16(v), KvRun::F16(s)) => v.extend_from_slice(s),
            (KvBuf::F8(v), KvRun::F8(s)) => v.extend_from_slice(s),
            (KvBuf::F32(v), KvRun::F16(s)) => v.extend(s.iter().map(|&x| f16_to_f32(x))),
            (KvBuf::F16(v), KvRun::F32(s)) => v.extend(s.iter().map(|&x| f32_to_f16(x))),
            (KvBuf::F32(v), KvRun::F8(s)) => v.extend(s.iter().map(|&x| f8e4m3_to_f32(x))),
            (KvBuf::F8(v), KvRun::F32(s)) => v.extend(s.iter().map(|&x| f32_to_f8e4m3(x))),
            (KvBuf::F16(v), KvRun::F8(s)) => {
                v.extend(s.iter().map(|&x| f32_to_f16(f8e4m3_to_f32(x))))
            }
            (KvBuf::F8(v), KvRun::F16(s)) => {
                v.extend(s.iter().map(|&x| f32_to_f8e4m3(f16_to_f32(x))))
            }
        }
    }
}

/// One contiguous run of stored latents, as read.
#[derive(Clone, Copy)]
enum KvRun<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    F8(&'a [u8]),
}

impl<'a> KvRun<'a> {
    fn empty_like(b: &KvBuf) -> KvRun<'static> {
        match b {
            KvBuf::F32(_) => KvRun::F32(&[]),
            KvBuf::F16(_) => KvRun::F16(&[]),
            KvBuf::F8(_) => KvRun::F8(&[]),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            KvRun::F32(v) => v.len(),
            KvRun::F16(v) => v.len(),
            KvRun::F8(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn head(&self, elems: usize) -> KvRun<'a> {
        let n = elems.min(self.len());
        match self {
            KvRun::F32(v) => KvRun::F32(&v[..n]),
            KvRun::F16(v) => KvRun::F16(&v[..n]),
            KvRun::F8(v) => KvRun::F8(&v[..n]),
        }
    }

    /// `Σ v[i] · self[off + i]`. The `F32` arm is the historical `dot`, term for
    /// term and in the same order — this must stay bit-identical, since it is
    /// the default path.
    #[inline]
    fn dot(&self, off: usize, width: usize, v: &[f32]) -> f32 {
        match self {
            KvRun::F32(s) => s[off..off + width]
                .iter()
                .zip(v)
                .map(|(&x, &y)| x * y)
                .sum(),
            KvRun::F16(s) => s[off..off + width]
                .iter()
                .zip(v)
                .map(|(&x, &y)| f16_to_f32(x) * y)
                .sum(),
            KvRun::F8(s) => s[off..off + width]
                .iter()
                .zip(v)
                .map(|(&x, &y)| f8e4m3_to_f32(x) * y)
                .sum(),
        }
    }

    /// `acc[i] += a · self[off + i]`.
    #[inline]
    fn axpy(&self, off: usize, width: usize, a: f32, acc: &mut [f32]) {
        match self {
            KvRun::F32(s) => {
                for (o, &x) in acc.iter_mut().zip(&s[off..off + width]) {
                    *o += a * x;
                }
            }
            KvRun::F16(s) => {
                for (o, &x) in acc.iter_mut().zip(&s[off..off + width]) {
                    *o += a * f16_to_f32(x);
                }
            }
            KvRun::F8(s) => {
                for (o, &x) in acc.iter_mut().zip(&s[off..off + width]) {
                    *o += a * f8e4m3_to_f32(x);
                }
            }
        }
    }

    fn extend_f32(&self, out: &mut Vec<f32>) {
        match self {
            KvRun::F32(s) => out.extend_from_slice(s),
            KvRun::F16(s) => out.extend(s.iter().map(|&x| f16_to_f32(x))),
            KvRun::F8(s) => out.extend(s.iter().map(|&x| f8e4m3_to_f32(x))),
        }
    }
}

/// An immutable, refcounted run of cached positions, shared by every sequence
/// seeded from the same prompt prefix.
///
/// Sound for the same reason the prefix cache above it is: each position
/// attends only its causal prefix, so two prompts agreeing on their first `n`
/// tokens produce bit-identical KV for those positions. Once built it is never
/// written again — a sequence's own new positions go in its private tail — so
/// sharing needs nothing beyond the refcount.
struct KvPrefix {
    lc: KvBuf,
    rc: KvBuf,
    /// DSA indexer keys, when the layer has an indexer. Empty otherwise — the
    /// stream costs nothing on a checkpoint without one.
    ix: KvBuf,
}

/// A frozen prefix dies when its last holder does, which no engine code
/// observes — the `Arc` decides. That is precisely why recycling belongs in
/// `Drop`: there is no other place this allocation could be caught.
impl Drop for KvPrefix {
    fn drop(&mut self) {
        self.lc.recycle();
        self.rc.recycle();
        self.ix.recycle();
    }
}

/// Per-layer KV cache holding the compressed latents and roped keys. Positions
/// are appended in order (`pos == len`), matching sequential prefill/decode.
///
/// Storage is a shared immutable prefix plus this sequence's private tail. The
/// prefix is what an admission from the cross-request prefix cache used to
/// **deep-copy** — ~350 MB per request for a 2 k-token shared system prompt at
/// GLM-5.2's 175.5 KiB/token — and is now a refcount bump. Readers never see
/// the seam: they go through [`KvSpan`], and
/// `kv_span_split_attention_is_bit_identical_to_contiguous` pins that a split
/// cache produces the same bits as a contiguous one.
#[derive(Clone)]
pub struct LayerKv {
    /// Shared immutable prefix, if this cache was seeded from one.
    shared: Option<Arc<KvPrefix>>,
    /// How many of `shared`'s rows this sequence uses. Always `<=` the rows the
    /// prefix holds, and may be *fewer*: that is what lets one frozen prefix
    /// serve requests matching it to different depths without a copy each.
    shared_rows: usize,
    /// This sequence's own positions, appended after the shared prefix.
    lc: KvBuf, // [len - shared_rows, kv_lora]
    rc: KvBuf, // [len - shared_rows, qk_rope]
    /// DSA indexer keys for this sequence's own positions. A *third stream with
    /// the same lifecycle* as the latents — appended in order, rewound by the
    /// same speculative truncate, shared across a common prefix by the same
    /// refcount — which is why it lives here rather than in a parallel
    /// structure that would have to re-implement all three.
    ix: KvBuf, // [len - shared_rows, ix_width], or empty when there is no indexer
    /// Width of one indexer key. `0` until the first key is appended, which is
    /// also the "no indexer" state.
    ix_width: usize,
    len: usize,
    kv_lora: usize,
    qk_rope: usize,
}

/// Return this sequence's private tail to [`KvPool`]. The shared prefix is not
/// touched here — it is owned by an `Arc` that other live sequences may still
/// hold, and recycling it from one holder's drop is exactly the corruption
/// `rewinding_into_a_shared_prefix_leaves_other_holders_intact` exists to
/// prevent. `KvPrefix`'s own `Drop` handles it when the last holder goes.
impl Drop for LayerKv {
    fn drop(&mut self) {
        self.lc.recycle();
        self.rc.recycle();
        self.ix.recycle();
    }
}

impl LayerKv {
    /// A cache storing f32 latents — the historical, output-neutral layout.
    pub fn new(kv_lora: usize, qk_rope: usize) -> LayerKv {
        LayerKv::with_dtype(kv_lora, qk_rope, KvDtype::F32)
    }

    /// A cache storing latents as `dt`. Separate from [`Self::new`] rather than
    /// reading the environment here, so the narrow path is reachable from a test
    /// — `iotune.rs` documents why a process-wide `OnceLock` enable flag makes a
    /// feature untestable.
    pub fn with_dtype(kv_lora: usize, qk_rope: usize, dt: KvDtype) -> LayerKv {
        LayerKv {
            shared: None,
            shared_rows: 0,
            lc: KvBuf::new(dt),
            rc: KvBuf::new(dt),
            ix: KvBuf::new(dt),
            ix_width: 0,
            len: 0,
            kv_lora,
            qk_rope,
        }
    }

    /// Element type of the stored latents.
    pub fn dtype(&self) -> KvDtype {
        self.lc.dtype()
    }

    /// Positions cached so far — the shared prefix this sequence uses plus its
    /// own tail.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no positions are cached yet.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append one position's latents. Positions must arrive in order: an
    /// out-of-order append would silently corrupt attention for the rest of the
    /// sequence, so the invariant is checked on every call. The failure is
    /// reported rather than asserted — a scheduler bug that mismatches a
    /// sequence with its cache must fail that one request, not abort the
    /// process (the release profile sets `panic = "abort"`, so a panic here
    /// would take every concurrent sequence down with it).
    pub(crate) fn append(
        &mut self,
        pos: usize,
        lc_row: &[f32],
        rc_row: &[f32],
    ) -> Result<(), Error> {
        if pos != self.len {
            return Err(Error::Format(format!(
                "KV cache append out of order: position {pos} into a cache of length {}",
                self.len
            )));
        }
        if lc_row.len() != self.kv_lora || rc_row.len() != self.qk_rope {
            return Err(Error::Format(format!(
                "KV cache append shape mismatch: got ({}, {}), expected ({}, {})",
                lc_row.len(),
                rc_row.len(),
                self.kv_lora,
                self.qk_rope
            )));
        }
        self.lc.push(lc_row);
        self.rc.push(rc_row);
        self.len += 1;
        Ok(())
    }

    /// Drop cached positions back to `new_len` — the speculative-decode rewind
    /// after rejected draft tokens. A no-op when `new_len >= len`.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        if new_len >= self.shared_rows {
            let own = new_len - self.shared_rows;
            self.lc.truncate(own * self.kv_lora);
            self.rc.truncate(own * self.qk_rope);
            self.ix.truncate(own * self.ix_width);
        } else {
            // Rewinding into the shared prefix. It is immutable and other
            // sequences may still be reading it, so narrow this cache's *view*
            // instead of the buffer. The dropped rows stay allocated until the
            // last holder goes — exactly the lifetime they had before sharing.
            self.shared_rows = new_len;
            self.lc.clear();
            self.rc.clear();
            self.ix.clear();
        }
        self.len = new_len;
    }

    /// Keep only positions `keep` of the block starting at `from`, packed down
    /// to `from..from + keep.len()`, and drop everything else at or after
    /// `from`. Positions before `from` are untouched.
    ///
    /// **This is what committing a token *tree* needs, and the only operation a
    /// chain never did.** A tree's candidates are laid out as consecutive cache
    /// slots in DFS order, so the accepted path — root, one child, one
    /// grandchild — is a *non-contiguous* subset of them with the rejected
    /// siblings interleaved. `truncate` can only drop a suffix, so the accepted
    /// rows have to be gathered down instead.
    ///
    /// Two properties make the gather a pure move rather than a recomputation.
    /// The latents do not depend on position at all; and the roped keys were
    /// roped at each row's **tree depth**, which is exactly the position it
    /// lands on once its ancestors are packed below it — so a path accepted out
    /// of a tree is already roped for where it ends up.
    ///
    /// `from` must be at or after the shared prefix: the block being compacted
    /// was appended by the forward that just ran, so it is private by
    /// construction, and a shared prefix is immutable for the other sequences
    /// still reading it. A `from` inside the prefix is refused rather than
    /// silently corrupting every holder.
    pub fn retain_tail(&mut self, from: usize, keep: &[usize]) -> Result<(), Error> {
        if from < self.shared_rows {
            return Err(Error::Format(format!(
                "kv retain_tail: from {from} is inside a shared prefix of {} rows — the block being \
                 compacted must be this sequence's own",
                self.shared_rows
            )));
        }
        if from > self.len {
            return Err(Error::Format(format!(
                "kv retain_tail: from {from} past the cache length {}",
                self.len
            )));
        }
        if keep.windows(2).any(|w| w[0] >= w[1]) || keep.iter().any(|&k| k < from || k >= self.len)
        {
            return Err(Error::Format(format!(
                "kv retain_tail: keep must be ascending and inside [{from}, {}), got {keep:?}",
                self.len
            )));
        }
        // Buffer-relative rows: the shared prefix is not in these buffers.
        let base = from - self.shared_rows;
        let rel: Vec<usize> = keep.iter().map(|&k| k - self.shared_rows).collect();
        self.lc.gather_tail(base, &rel, self.kv_lora);
        self.rc.gather_tail(base, &rel, self.qk_rope);
        if self.ix_width > 0 {
            self.ix.gather_tail(base, &rel, self.ix_width);
        }
        self.len = from + keep.len();
        Ok(())
    }

    /// Logical bytes of the cached latents: what this sequence would cost if it
    /// held every position privately. Unchanged by sharing, so a budget built on
    /// it stays correct (conservatively) however prefixes are shared — see
    /// [`Self::owned_bytes`] and [`Self::shared_bytes`] for the exact split.
    pub fn bytes(&self) -> usize {
        self.shared_rows * (self.kv_lora + self.qk_rope + self.ix_width) * self.dtype().elem_size()
            + self.owned_bytes()
    }

    /// Bytes this cache holds *by itself*, excluding any shared prefix.
    pub fn owned_bytes(&self) -> usize {
        self.lc.bytes() + self.rc.bytes() + self.ix.bytes()
    }

    /// Bytes of the whole shared prefix allocation — not just this cache's view
    /// of it, because the allocation is what actually occupies RAM while any
    /// sequence holds it.
    pub fn shared_bytes(&self) -> usize {
        self.shared
            .as_ref()
            .map_or(0, |p| p.lc.bytes() + p.rc.bytes() + p.ix.bytes())
    }

    /// Identity of the shared prefix allocation, if any. A budget summing many
    /// sequences uses it to count one shared prefix once rather than once per
    /// viewer. Pointer-derived and never dereferenced; two caches seeded from
    /// the same entry compare equal.
    pub fn shared_id(&self) -> Option<usize> {
        self.shared.as_ref().map(|p| Arc::as_ptr(p) as usize)
    }

    /// A cache holding only the first `n` positions, sharing storage with this
    /// one wherever it can.
    ///
    /// **This is the admission path's hot copy.** Every request matching a
    /// cached prompt prefix deep-copied the whole thing. When `n` falls inside
    /// an already-frozen prefix — the prefix cache's steady state, since its
    /// entries are themselves produced by this function — the result is a
    /// refcount bump and nothing is copied at all.
    ///
    /// Bit-identical by construction: the child sees the same bytes in the same
    /// order and never writes them.
    pub fn clone_prefix(&self, n: usize) -> LayerKv {
        let n = n.min(self.len);
        let dt = self.dtype();
        if n <= self.shared_rows {
            if let Some(pre) = &self.shared {
                return LayerKv {
                    shared: Some(Arc::clone(pre)),
                    shared_rows: n,
                    lc: KvBuf::new(dt),
                    rc: KvBuf::new(dt),
                    ix: KvBuf::new(dt),
                    ix_width: self.ix_width,
                    len: n,
                    kv_lora: self.kv_lora,
                    qk_rope: self.qk_rope,
                };
            }
        }
        // Freeze the first `n` positions into a new shared prefix. This copies
        // once, so that every later `clone_prefix` of the result takes the
        // refcount path above. Runs are copied verbatim, never converted: a
        // narrowed cache must not be re-rounded on every admission.
        let mut lc = KvBuf::new(dt);
        let mut rc = KvBuf::new(dt);
        let mut ix = KvBuf::new(dt);
        for run in self.lc_span(n).runs() {
            lc.extend_run(run);
        }
        for run in self.rc_span(n).runs() {
            rc.extend_run(run);
        }
        for run in self.ix_span(n).runs() {
            ix.extend_run(run);
        }
        LayerKv {
            shared: Some(Arc::new(KvPrefix { lc, rc, ix })),
            shared_rows: n,
            lc: KvBuf::new(dt),
            rc: KvBuf::new(dt),
            ix: KvBuf::new(dt),
            ix_width: self.ix_width,
            len: n,
            kv_lora: self.kv_lora,
            qk_rope: self.qk_rope,
        }
    }

    /// The compressed latents of the first `n` positions, in causal order.
    pub fn lc_span(&self, n: usize) -> KvSpan<'_> {
        let shared = self
            .shared
            .as_ref()
            .map_or_else(|| KvRun::empty_like(&self.lc), |p| p.lc.run());
        span_of(shared, self.lc.run(), self.shared_rows, n, self.kv_lora)
    }

    /// The roped keys of the first `n` positions, in causal order.
    pub fn rc_span(&self, n: usize) -> KvSpan<'_> {
        let shared = self
            .shared
            .as_ref()
            .map_or_else(|| KvRun::empty_like(&self.rc), |p| p.rc.run());
        span_of(shared, self.rc.run(), self.shared_rows, n, self.qk_rope)
    }

    /// The DSA indexer keys of the first `n` positions, in causal order. Empty
    /// unless the layer has an indexer and `COLI_DSA` is on.
    pub fn ix_span(&self, n: usize) -> KvSpan<'_> {
        let shared = self
            .shared
            .as_ref()
            .map_or_else(|| KvRun::empty_like(&self.ix), |p| p.ix.run());
        span_of(shared, self.ix.run(), self.shared_rows, n, self.ix_width)
    }

    /// Indexer keys cached so far. Equals [`Self::len`] once the indexer is
    /// running, `0` before its first append — the two can differ only across
    /// the step that enables DSA mid-sequence, which is why selection checks
    /// this rather than `len`.
    pub fn index_len(&self) -> usize {
        self.ix_span(self.len).rows(self.ix_width)
    }

    /// Width of one DSA indexer key row (`0` = no indexer keys yet). Needed by
    /// `SeqKv::export_prefix` to slice the `ix` stream it reads via
    /// [`Self::ix_span`].
    pub(crate) fn ix_width(&self) -> usize {
        self.ix_width
    }

    /// Row widths of the two latent streams — `SeqKv::export_prefix` slices its
    /// flat `f32` output with these.
    pub(crate) fn kv_lora_width(&self) -> usize {
        self.kv_lora
    }

    pub(crate) fn qk_rope_width(&self) -> usize {
        self.qk_rope
    }

    /// Cache one position's indexer key. Appended in the same order as the
    /// latents, immediately after that position's [`Self::append`], so the two
    /// streams stay row-aligned.
    pub fn append_index_key(&mut self, key: &[f32]) {
        if self.ix_width == 0 {
            self.ix_width = key.len();
        }
        if key.len() == self.ix_width {
            self.ix.push(key);
        }
    }

    /// Unused capacity across all three streams, in rows — the allocated-but-
    /// unwritten tail that [`KvBuf::reserve_for`] bounds.
    #[cfg(test)]
    fn slack_rows(&self) -> usize {
        let own = |b: &KvBuf, w: usize| (b.capacity() - b.elems()).checked_div(w).unwrap_or(0);
        own(&self.lc, self.kv_lora).min(own(&self.rc, self.qk_rope))
    }

    /// The whole cache as an attention view.
    pub fn view(&self) -> RowAttn<'_> {
        self.view_prefix(self.len)
    }

    /// The first `n` positions as an attention view — one row's causal prefix.
    pub fn view_prefix(&self, n: usize) -> RowAttn<'_> {
        let n = n.min(self.len);
        RowAttn {
            len: n,
            lc: self.lc_span(n),
            rc: self.rc_span(n),
        }
    }
}

/// The first `n` rows of `shared ++ own` as a span, where `shared_rows` of the
/// shared buffer belong to this cache.
///
/// Total by construction — every bound is clamped to what the buffers actually
/// hold. A slicing panic here would abort the process under the release
/// profile's `panic = "abort"`, taking every concurrent sequence with it, which
/// is the same reason [`LayerKv::append`] reports its errors instead of
/// asserting.
fn span_of<'a>(
    shared: KvRun<'a>,
    own: KvRun<'a>,
    shared_rows: usize,
    n: usize,
    width: usize,
) -> KvSpan<'a> {
    let head_rows = shared_rows
        .min(n)
        .min(shared.len().checked_div(width).unwrap_or(0));
    let tail_rows = (n - head_rows).min(own.len().checked_div(width).unwrap_or(0));
    KvSpan {
        head: shared.head(head_rows * width),
        tail: own.head(tail_rows * width),
    }
}

/// An ordered view of cached KV that may be split across **two** contiguous
/// runs: a shared, immutable prefix and this sequence's own tail.
///
/// **Why the readers stopped taking `&[f32]`.** Every KV improvement on the
/// roadmap — sharing a prefix by refcount instead of copying it, block-pooling
/// the allocation, narrowing the element type — makes the cache discontiguous
/// or changes its type, and every reader here demanded one contiguous slice.
/// That single requirement is what coupled four separate items into one
/// refactor; this is the seam that decouples them.
///
/// Two runs rather than an arbitrary block list, deliberately: it is
/// `Copy`, allocation-free, and index arithmetic stays two branches — enough
/// for prefix+tail, which is the case that exists today. A block table
/// generalises `row` and `runs` without touching any caller.
///
/// **Rows never straddle the boundary.** `head` always holds a whole number of
/// rows, so `row` is a bounds check and an offset, never a stitch across two
/// allocations. Callers construct spans from row-aligned prefixes only.
/// **The readers take operations, not rows.** `row(t) -> &[f32]` would force
/// the store to be f32, so the three things the cores actually do with a cached
/// row are the interface instead: score against it, accumulate it, or hand a
/// whole prefix to a bulk matmul. Every f32 arm below is the historical code
/// term for term, in the same order, so the default path is bit-identical.
#[derive(Clone, Copy)]
pub struct KvSpan<'a> {
    head: KvRun<'a>,
    tail: KvRun<'a>,
}

impl<'a> KvSpan<'a> {
    // The four slice constructors are `cfg(test)`. Production builds a span
    // from a `LayerKv`, which knows its own element type and split point; only
    // the tests need to construct one at an *arbitrary* cut, which is exactly
    // what the bit-identity proofs do. Shipping them as public API would put
    // four internals on the reachability audit's list, which exists to catch
    // shipped-but-unreachable *features* — and the f16 store is wired end to
    // end through `COLI_KV_DTYPE`.
    /// The whole cache in one run.
    #[cfg(test)]
    fn contiguous(all: &'a [f32]) -> KvSpan<'a> {
        KvSpan {
            head: KvRun::F32(all),
            tail: KvRun::F32(&[]),
        }
    }

    /// A shared prefix followed by an owned tail.
    #[cfg(test)]
    fn split(head: &'a [f32], tail: &'a [f32]) -> KvSpan<'a> {
        KvSpan {
            head: KvRun::F32(head),
            tail: KvRun::F32(tail),
        }
    }

    /// [`Self::contiguous`] over half-precision storage.
    #[cfg(test)]
    fn contiguous_f16(all: &'a [u16]) -> KvSpan<'a> {
        KvSpan {
            head: KvRun::F16(all),
            tail: KvRun::F16(&[]),
        }
    }

    /// [`Self::split`] over half-precision storage.
    #[cfg(test)]
    fn split_f16(head: &'a [u16], tail: &'a [u16]) -> KvSpan<'a> {
        KvSpan {
            head: KvRun::F16(head),
            tail: KvRun::F16(tail),
        }
    }

    /// Which run holds row `t`, and its element offset within that run.
    #[inline]
    fn locate(&self, t: usize, width: usize) -> (KvRun<'a>, usize) {
        let hrows = self.head.len().checked_div(width).unwrap_or(0);
        if t < hrows {
            (self.head, t * width)
        } else {
            (self.tail, (t - hrows) * width)
        }
    }

    /// Whole rows visible through this span.
    pub fn rows(&self, width: usize) -> usize {
        (self.head.len() + self.tail.len())
            .checked_div(width)
            .unwrap_or(0)
    }

    /// `Σ v[i] · row(t)[i]` — one cached position's score contribution.
    #[inline]
    pub fn dot_row(&self, t: usize, width: usize, v: &[f32]) -> f32 {
        let (run, off) = self.locate(t, width);
        run.dot(off, width, v)
    }

    /// `acc[i] += a · row(t)[i]` — the attention-weighted latent accumulation.
    #[inline]
    pub fn axpy_row(&self, t: usize, width: usize, a: f32, acc: &mut [f32]) {
        let (run, off) = self.locate(t, width);
        run.axpy(off, width, a, acc);
    }

    /// Rows `[0, n)` appended to `out` as f32 — the bulk-matmul input, for the
    /// dense core's `kv_b` reconstruction which consumes a whole prefix at once.
    pub fn extend_f32(&self, n: usize, width: usize, out: &mut Vec<f32>) {
        let hrows = self.head.len().checked_div(width).unwrap_or(0);
        let h = n.min(hrows);
        self.head.head(h * width).extend_f32(out);
        if n > h {
            let t = (n - h).min(self.tail.len().checked_div(width).unwrap_or(0));
            self.tail.head(t * width).extend_f32(out);
        }
    }

    /// The backing f32 slice when there is exactly one and it is wide enough —
    /// so a bulk consumer skips materialization on the default path, which is
    /// both the common case and the one that must not regress.
    pub fn as_contiguous_f32(&self, n: usize, width: usize) -> Option<&'a [f32]> {
        match (self.head, self.tail.is_empty()) {
            (KvRun::F32(h), true) if n * width <= h.len() => Some(&h[..n * width]),
            _ => None,
        }
    }

    /// The runs in causal order, skipping empties — for verbatim copies that
    /// must not convert between element types.
    fn runs(&self) -> impl Iterator<Item = KvRun<'a>> {
        [self.head, self.tail].into_iter().filter(|r| !r.is_empty())
    }
}

/// A view of one row's KV history for batched MLA decode: that row's own cached
/// latents (`lc[len, kv_lora]`, `rc[len, qk_rope]`) and causal length `len`.
/// Rows come from independent sequences, so each carries its own view.
pub struct RowAttn<'a> {
    pub len: usize,
    pub lc: KvSpan<'a>,
    pub rc: KvSpan<'a>,
}

/// The five projection weights of one attention block.
pub struct AttnWeights<'a> {
    pub q_a: &'a QtWeight,
    pub q_a_ln: &'a [f32],
    pub q_b: &'a QtWeight,
    pub kv_a: &'a QtWeight,
    pub kv_a_ln: &'a [f32],
    pub kv_b: &'a QtWeight,
    pub o: &'a QtWeight,
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Batched q/kv projection front end for `s_n` independent rows (one new token
/// per sequence): the q_a/q_b/kv_a matmuls stay batched across all rows, while
/// per-head query RoPE and the compressed KV (`Lc` normalized latent, `Rc` roped
/// key) use each row's own position `pos_of[s]`. Returns the roped queries
/// `Q[s_n, H*qk_head]` plus the per-row latents to append to each row's own
/// cache (`lc_rows[s_n, kv_lora]`, `rc_rows[s_n, qk_rope]`), and the normalized
/// q-LoRA rows `qr[s_n, q_lora]`. Performs no cache mutation, so it is
/// storage-agnostic (single cache or per-sequence caches).
///
/// `qr` is handed back because the DSA indexer's query projection consumes it
/// and it was otherwise dropped here. Returning the **post-`rmsnorm`** row —
/// the same tensor `q_b` consumes — rather than letting the indexer re-derive
/// its own keeps it from silently scoring against a differently normalized
/// query, which is a correctness fork no output test would catch.
fn project_batched(
    w: &AttnWeights,
    x: &[f32],
    s_n: usize,
    pos_of: &[usize],
    c: &Cfg,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let h_n = c.n_heads as usize;
    let qk_nope = c.qk_nope as usize;
    let qk_rope = c.qk_rope as usize;
    let qh = qk_nope + qk_rope;
    let kvl = c.kv_lora as usize;
    let cw = kvl + qk_rope;
    let q_lora = c.q_lora as usize;

    let mut qr = w.q_a.apply_vec(x, s_n);
    for s in 0..s_n {
        let row = &mut qr[s * q_lora..s * q_lora + q_lora];
        // In-place: `rmsnorm` reads the whole row before writing any element, so
        // the scratch copy this used to make (one allocation per row per token
        // per layer) bought nothing.
        rmsnorm_inplace(row, w.q_a_ln, c.eps);
    }
    let mut q = w.q_b.apply_vec(&qr, s_n);
    let comp = w.kv_a.apply_vec(x, s_n);

    let mut lc_rows = vec![0f32; s_n * kvl];
    let mut rc_rows = vec![0f32; s_n * qk_rope];
    // One RoPE table for the whole projection: it depends only on the config,
    // so rebuilding it per head per row (a Vec alloc + `powf` per pair, behind
    // `rope_interleave`) was pure overhead — ~n_heads+1 rebuilds per layer per
    // row. `rope_interleave_with` is bit-identical (same frequencies, same
    // order of operations), as the GQA path below already relies on.
    let table = crate::math::RopeTable::from_cfg(c);
    for s in 0..s_n {
        let pos = pos_of[s];
        for h in 0..h_n {
            let off = s * h_n * qh + h * qh + qk_nope;
            rope_interleave_with(&mut q[off..off + qk_rope], pos, &table);
        }
        let cs = &comp[s * cw..s * cw + cw];
        let dst_lc = &mut lc_rows[s * kvl..s * kvl + kvl];
        dst_lc.copy_from_slice(&cs[..kvl]);
        rmsnorm_inplace(dst_lc, w.kv_a_ln, c.eps);
        let dst_rc = &mut rc_rows[s * qk_rope..s * qk_rope + qk_rope];
        dst_rc.copy_from_slice(&cs[kvl..cw]);
        rope_interleave_with(dst_rc, pos, &table);
    }
    (q, qr, lc_rows, rc_rows)
}

/// Shared single-sequence front end: [`project_batched`] over the consecutive
/// positions `pos_base..pos_base+s_n`, appending each new latent to the one
/// `cache` in order. Bit-identical to the pre-batching projection (the appends
/// are independent of the query/latent arithmetic, so hoisting them is exact).
fn project(
    w: &AttnWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
) -> Result<Vec<f32>, Error> {
    let kvl = c.kv_lora as usize;
    let qk_rope = c.qk_rope as usize;
    let pos_of: Vec<usize> = (0..s_n).map(|s| pos_base + s).collect();
    let (q, _qr, lc_rows, rc_rows) = project_batched(w, x, s_n, &pos_of, c);
    for s in 0..s_n {
        cache.append(
            pos_base + s,
            &lc_rows[s * kvl..s * kvl + kvl],
            &rc_rows[s * qk_rope..s * qk_rope + qk_rope],
        )?;
    }
    Ok(q)
}

/// Dense core over independent rows: reconstruct `[k_nope|v]` through `kv_b`,
/// then causal scored attention. Row `r` attends its own `rows[r]` view and
/// writes `ctx[r]`.
///
/// **`owner[r]` is what makes the dense path affordable in a batch.** The `kv_b`
/// reconstruction is the expensive half and it is per *cache*, not per query, so
/// rows sharing an owner share one reconstruction sized to their longest. Pure
/// decode gives one row per owner and no sharing (which is why absorb exists);
/// a prefill chunk gives many rows on one owner and full sharing.
///
/// Keys per reconstruction block in the tiled dense path (`TiledDense`).
const DENSE_TILE_KEYS: usize = 64;

/// Above this many bytes of materialized `[tk, H·(qk_nope+v_head)]` KV, the
/// dense path switches to tiled reconstruction: the materialization (and its
/// allocation) grew without bound in context length — at tk=8192 on a
/// GLM-shape layer it is a ~10² MB transient *per chunk*, reallocated per
/// call. 64 MiB keeps every short-context call on the original single-pass
/// path (identical bits by construction) and bounds the transient beyond it.
const DENSE_MATERIALIZE_LIMIT: usize = 64 * 1024 * 1024;

/// Retained-scores budget for the tiled path. Within it, pass 1 saves the
/// score matrix and the values pass needs only one more reconstruction;
/// beyond it scores are recomputed per pass (bounded memory, one extra
/// reconstruction). Either way the accumulation order — and therefore every
/// bit — matches the materialized path: blocks ascend by key, keys ascend
/// within a block, softmax is max/exp/sum/divide over the same order.
const DENSE_RETAIN_LIMIT: usize = 64 * 1024 * 1024;

/// `sel`, when `Some`, restricts row `r` to the cached key indices in `sel[r]`
/// (the DSA lightning-indexer selection); `None` attends all causal keys.
/// Selecting every causal key is identical to dense.
fn attend_dense_rows(
    w: &AttnWeights,
    q: &[f32],
    rows: &[RowAttn],
    owner: &[usize],
    c: &Cfg,
    sel: Option<&[Option<Vec<usize>>]>,
) -> Vec<f32> {
    let s_n = rows.len();
    let h_n = c.n_heads as usize;
    let qk_nope = c.qk_nope as usize;
    let qk_rope = c.qk_rope as usize;
    let qh = qk_nope + qk_rope;
    let vh = c.v_head as usize;
    let kvl = c.kv_lora as usize;
    let kvb_head = qk_nope + vh;

    let mut ctx = vec![0f32; s_n * h_n * vh];
    let n_owners = owner.iter().copied().max().map_or(0, |m| m + 1);
    for o in 0..n_owners {
        let members: Vec<usize> = (0..s_n).filter(|&r| owner.get(r) == Some(&o)).collect();
        let Some(&first) = members.first() else {
            continue;
        };
        // One reconstruction per owner, sized to its longest row — every shorter
        // row of the same cache is a prefix of it.
        let mut longest = first;
        for &r in &members {
            if rows[r].len > rows[longest].len {
                longest = r;
            }
        }
        let tk = rows[longest].len;
        if tk == 0 {
            continue;
        }
        // `kv_b` wants one f32 block, which a contiguous f32 cache already is —
        // the default path hands it the backing slice and copies nothing. A
        // split or narrowed cache is gathered into scratch first, which costs
        // `tk × kv_lora` floats against the `tk × H × (qk_nope + v_head)` this
        // call is about to produce anyway.
        let lc_span = rows[longest].lc;
        let mut scratch: Vec<f32> = Vec::new();
        let lc_all: &[f32] = match lc_span.as_contiguous_f32(tk, kvl) {
            Some(v) => v,
            None => {
                lc_span.extend_f32(tk, kvl, &mut scratch);
                &scratch
            }
        };
        // Long-context owners reconstruct `kv_b` block by block instead of
        // materializing `[tk, H·(qk_nope+v_head)]` (see `TiledDense`).
        // Dense owners tile with implicit ranges; owners carrying DSA
        // selections tile over their resolved key lists when every list is
        // strictly ascending (the block walk bisects them — an unsorted
        // selection, e.g. a k-pool tail interleave, keeps the materialized
        // reconstruction below, bit-identical either way).
        let kvb_bytes = tk
            .saturating_mul(h_n)
            .saturating_mul(kvb_head)
            .saturating_mul(4);
        if tk > DENSE_TILE_KEYS && kvb_bytes > DENSE_MATERIALIZE_LIMIT {
            let any_sel = members
                .iter()
                .any(|&r| matches!(sel.and_then(|sets| sets.get(r)), Some(Some(_))));
            let tile_keys: Option<Option<Vec<Vec<usize>>>> = if !any_sel {
                members.iter().all(|&r| rows[r].len > 0).then_some(None)
            } else {
                let resolved: Vec<Vec<usize>> = members
                    .iter()
                    .map(|&r| {
                        let nt = rows[r].len;
                        let mut keys: Vec<usize> = match sel.and_then(|sets| sets.get(r)) {
                            Some(Some(set)) => set.iter().copied().filter(|&t| t < nt).collect(),
                            Some(None) => (0..nt).collect(),
                            None => match sel {
                                Some(_) => Vec::new(),
                                None => (0..nt).collect(),
                            },
                        };
                        if keys.is_empty() {
                            keys.push(nt.saturating_sub(1));
                        }
                        keys
                    })
                    .collect();
                let sorted = resolved.iter().all(|k| k.windows(2).all(|w| w[0] < w[1]));
                sorted.then_some(Some(resolved))
            };
            if let Some(sel_keys) = &tile_keys {
                TiledDense {
                    w,
                    q,
                    rows,
                    members: &members,
                    lc_all,
                    tk,
                    cfg: c,
                    retain_budget_bytes: DENSE_RETAIN_LIMIT,
                    sel_keys: sel_keys.as_deref(),
                }
                .run(&mut ctx);
                continue;
            }
        }
        let kvb_all = w.kv_b.apply_vec(lc_all, tk);

        for &r in &members {
            let nt = rows[r].len;
            let pos = nt.saturating_sub(1);
            // keys this query attends: an explicit selection (clamped causal),
            // or all of them.
            //
            // `sel` covers every row because the cores index it positionally,
            // but a row's entry may be `None`, meaning *dense*. That matters in
            // a mixed batch: one sequence speculating on a tree must not drag
            // every other row off this fast path, and materializing `0..nt` per
            // ordinary row would be O(rows x context) of `usize` for nothing.
            let mut keys: Vec<usize> = match sel.and_then(|sets| sets.get(r)) {
                Some(Some(set)) => set.iter().copied().filter(|&t| t < nt).collect(),
                Some(None) => (0..nt).collect(),
                // A selection that does not cover this row — rejected by the
                // public entry point before we get here.
                None => match sel {
                    Some(_) => Vec::new(),
                    None => (0..nt).collect(),
                },
            };
            // A query must always attend at least its own position. An empty
            // selection (indexer configured with no keys, or every selected key
            // beyond `pos`) would otherwise softmax an empty score row and leave
            // the context vector identically zero — silently blanking attention.
            if keys.is_empty() {
                keys.push(pos);
            }
            for h in 0..h_n {
                let qp = &q[r * h_n * qh + h * qh..r * h_n * qh + h * qh + qh];
                let (q_nope, q_rope) = qp.split_at(qk_nope);
                let mut sc = vec![0f32; keys.len()];
                for (i, &t) in keys.iter().enumerate() {
                    let base = t * h_n * kvb_head + h * kvb_head;
                    let kn = &kvb_all[base..base + qk_nope];
                    sc[i] =
                        (dot(q_nope, kn) + rows[r].rc.dot_row(t, qk_rope, q_rope)) * c.attn_scale;
                }
                softmax(&mut sc);
                let cx = &mut ctx[(r * h_n + h) * vh..(r * h_n + h) * vh + vh];
                for (i, &t) in keys.iter().enumerate() {
                    let base = t * h_n * kvb_head + h * kvb_head + qk_nope;
                    let vv = &kvb_all[base..base + vh];
                    let a = sc[i];
                    for d in 0..vh {
                        cx[d] += a * vv[d];
                    }
                }
            }
        }
    }
    ctx
}

/// Tiled dense attention for one owner at long context: reconstructs `kv_b`
/// in blocks of [`DENSE_TILE_KEYS`] keys instead of materializing all of it,
/// in three passes over the blocks — (1) per-(row,head) score max, saving the
/// scores when they fit `retain_budget_bytes`; (2) exp-sum in key order;
/// (3) weighted-value accumulation. A retained-scores run reconstructs twice,
/// a recomputing run three times; both are memory-bounded where the
/// materialized path was not.
///
/// **Bit-identical to the materialized path.** Every block is `kv_b` applied
/// to a slice of the same `lc_all` the materialized path uses wholesale, and
/// a quantized matmul's rows are independent, so block rows equal the
/// corresponding rows of the full reconstruction. Scores use the same
/// expression in the same key order; softmax's max/exp/sum/divide runs over
/// the same sequence (including its non-finite fallbacks); the value
/// accumulation adds in ascending key order exactly as the materialized
/// loop does. The only difference is how many times `kv_b` is re-applied and
/// how much transient memory is live — pinned by
/// `tiled_dense_matches_materialized_bit_for_bit`.
///
/// Key sets per member: `None` means dense (`0..nt` per row, the implicit
/// range); `Some` carries each member's resolved key list (DSA selections
/// included, ascending — the caller verifies sortedness before choosing
/// this path, since block iteration bisects the lists). Either way the
/// passes below walk keys in the same ascending order the materialized
/// loop accumulates them, so bits match.
struct TiledDense<'a> {
    w: &'a AttnWeights<'a>,
    q: &'a [f32],
    rows: &'a [RowAttn<'a>],
    members: &'a [usize],
    lc_all: &'a [f32],
    tk: usize,
    cfg: &'a Cfg,
    retain_budget_bytes: usize,
    sel_keys: Option<&'a [Vec<usize>]>,
}

#[derive(Clone, Copy)]
struct HeadScoreState {
    max: f32,
    sum: f32,
}

impl TiledDense<'_> {
    fn kv_block(&self, t0: usize, t1: usize) -> Vec<f32> {
        let kvl = self.cfg.kv_lora as usize;
        self.w
            .kv_b
            .apply_vec(&self.lc_all[t0 * kvl..t1 * kvl], t1 - t0)
    }

    /// The score of key `t` for row `r`, head `h` — the materialized path's
    /// expression, verbatim: `(q_nope·k_nope(t,h) + rc(t)·q_rope) · scale`.
    /// `kvb` is one block `[t0, t0+blen)`, so the block-local row is
    /// `t - t0`; the rc (rope-key) lookup stays in absolute positions.
    fn score(&self, kvb: &[f32], r: usize, h: usize, t: usize, t0: usize) -> f32 {
        let c = self.cfg;
        let (h_n, qk_nope, qk_rope, qh) = (
            c.n_heads as usize,
            c.qk_nope as usize,
            c.qk_rope as usize,
            (c.qk_nope + c.qk_rope) as usize,
        );
        let kvb_head = qk_nope + c.v_head as usize;
        let qp = &self.q[r * h_n * qh + h * qh..r * h_n * qh + h * qh + qh];
        let (q_nope, q_rope) = qp.split_at(qk_nope);
        let base = (t - t0) * h_n * kvb_head + h * kvb_head;
        (dot(q_nope, &kvb[base..base + qk_nope]) + self.rows[r].rc.dot_row(t, qk_rope, q_rope))
            * c.attn_scale
    }

    fn run(&self, ctx: &mut [f32]) {
        let c = self.cfg;
        let (h_n, vh) = (c.n_heads as usize, c.v_head as usize);
        let mcount = self.members.len();
        // Flat state per (member, head); `offs[mi]` bases the retained-score
        // block for member `mi` at `[mi][h][t]` (dense keys are t itself).
        let mut state = vec![
            HeadScoreState {
                max: f32::NEG_INFINITY,
                sum: 0.0
            };
            mcount * h_n
        ];
        // Per-member key count and the block-local index range of its keys:
        // dense rows index keys by position `t` itself; selected rows index
        // their (ascending, caller-verified) key list, bisected per block.
        let nkeys: Vec<usize> = (0..mcount)
            .map(|mi| match self.sel_keys {
                None => self.rows[self.members[mi]].len,
                Some(ks) => ks[mi].len(),
            })
            .collect();
        let key_at = |mi: usize, i: usize| match self.sel_keys {
            None => i,
            Some(ks) => ks[mi][i],
        };
        let idx_range = |mi: usize, t0: usize, t1: usize| -> (usize, usize) {
            match self.sel_keys {
                None => (t0, t1.min(self.rows[self.members[mi]].len)),
                Some(ks) => {
                    let keys = &ks[mi];
                    (
                        keys.partition_point(|&t| t < t0),
                        keys.partition_point(|&t| t < t1),
                    )
                }
            }
        };
        let mut offs = vec![0usize; mcount];
        let mut total_scores = 0usize;
        for mi in 0..mcount {
            offs[mi] = total_scores;
            total_scores = total_scores.saturating_add(nkeys[mi].saturating_mul(h_n));
        }
        let mut saved: Option<Vec<f32>> =
            if total_scores.saturating_mul(4) <= self.retain_budget_bytes {
                Some(vec![0.0; total_scores])
            } else {
                None
            };

        // Pass 1: score max per (row, head) (+ retained scores when budgeted).
        for t0 in (0..self.tk).step_by(DENSE_TILE_KEYS) {
            let t1 = (t0 + DENSE_TILE_KEYS).min(self.tk);
            let kvb = self.kv_block(t0, t1);
            for (mi, &r) in self.members.iter().enumerate() {
                let (i0, i1) = idx_range(mi, t0, t1);
                for h in 0..h_n {
                    let st = &mut state[mi * h_n + h];
                    for i in i0..i1 {
                        let s = self.score(&kvb, r, h, key_at(mi, i), t0);
                        if let Some(sv) = saved.as_mut() {
                            sv[offs[mi] + h * nkeys[mi] + i] = s;
                        }
                        st.max = st.max.max(s);
                    }
                }
            }
        }

        // Pass 2: exp-sum per (row, head), in ascending key order — the same
        // sequential sum `softmax` computes. Skipped per head when the max is
        // non-finite: `softmax` fills uniform there without summing.
        for t0 in (0..self.tk).step_by(DENSE_TILE_KEYS) {
            let t1 = (t0 + DENSE_TILE_KEYS).min(self.tk);
            let kvb = if saved.is_none() {
                Some(self.kv_block(t0, t1))
            } else {
                None
            };
            for (mi, &r) in self.members.iter().enumerate() {
                let (i0, i1) = idx_range(mi, t0, t1);
                for h in 0..h_n {
                    let st = &mut state[mi * h_n + h];
                    if !st.max.is_finite() {
                        continue;
                    }
                    for i in i0..i1 {
                        let s = match saved.as_ref() {
                            Some(sv) => sv[offs[mi] + h * nkeys[mi] + i],
                            // `kvb` is `Some` exactly when `saved` is `None`
                            // (both are decided together above).
                            None => {
                                self.score(kvb.as_deref().unwrap_or(&[]), r, h, key_at(mi, i), t0)
                            }
                        };
                        st.sum += (s - st.max).exp();
                    }
                }
            }
        }

        // Pass 3: weighted values, ascending key order — the materialized
        // loop's accumulation order, so every partial sum agrees bit-for-bit.
        for t0 in (0..self.tk).step_by(DENSE_TILE_KEYS) {
            let t1 = (t0 + DENSE_TILE_KEYS).min(self.tk);
            let kvb = self.kv_block(t0, t1);
            let kvb_head = c.qk_nope as usize + vh;
            for (mi, &r) in self.members.iter().enumerate() {
                let (i0, i1) = idx_range(mi, t0, t1);
                for h in 0..h_n {
                    let HeadScoreState { max, sum } = state[mi * h_n + h];
                    let uniform = !max.is_finite() || !sum.is_finite() || sum <= 0.0;
                    let cx = &mut ctx[(r * h_n + h) * vh..(r * h_n + h) * vh + vh];
                    for i in i0..i1 {
                        let t = key_at(mi, i);
                        let s = match saved.as_ref() {
                            Some(sv) => sv[offs[mi] + h * nkeys[mi] + i],
                            None => self.score(&kvb, r, h, t, t0),
                        };
                        let a = if uniform {
                            1.0 / nkeys[mi] as f32
                        } else {
                            (s - max).exp() / sum
                        };
                        let base = (t - t0) * h_n * kvb_head + h * kvb_head + c.qk_nope as usize;
                        let vv = &kvb[base..base + vh];
                        for d in 0..vh {
                            cx[d] += a * vv[d];
                        }
                    }
                }
            }
        }
    }
}

/// Single-sequence dense core: `s_n` new queries from `pos_base`, each attending
/// its own causal prefix of one `cache`. A thin wrapper over
/// [`attend_dense_rows`] with every row on owner 0, so they share the one
/// reconstruction — exactly what this did before it learned about owners.
fn attend_dense(
    w: &AttnWeights,
    q: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &LayerKv,
    c: &Cfg,
    sel: Option<&[Option<Vec<usize>>]>,
) -> Vec<f32> {
    let rows: Vec<RowAttn> = (0..s_n)
        .map(|s| cache.view_prefix(pos_base + s + 1))
        .collect();
    let owner = vec![0usize; s_n];
    attend_dense_rows(w, q, &rows, &owner, c, sel)
}

/// Absorb core over `s_n` independent rows: row `s` folds `kv_b`'s k_nope rows
/// into its query, scores against its own `rows[s].lc` (0..len), and projects the
/// latent average through `kv_b`'s value rows. Row `s` depends only on `q[s]` and
/// its own KV view, so a batched decode step is arithmetically identical to
/// running each sequence's decode alone (the `batched_matches_sequential` guard).
fn attend_absorb_batched(
    w: &AttnWeights,
    q: &[f32],
    rows: &[RowAttn],
    c: &Cfg,
    par_min: usize,
    sel: Option<&[Option<Vec<usize>>]>,
) -> Vec<f32> {
    let s_n = rows.len();
    let h_n = c.n_heads as usize;
    let qk_nope = c.qk_nope as usize;
    let qk_rope = c.qk_rope as usize;
    let qh = qk_nope + qk_rope;
    let vh = c.v_head as usize;
    let kvl = c.kv_lora as usize;

    // Row `s` reads only its own KV view + `q[s]` and writes only its own head-block
    // of `ctx` (stride `h_n*vh`), so rows run on the pool above `par_min` with a
    // result bit-identical to the serial loop. `par_min` is a parameter only so the
    // `attend_absorb_parallel_matches_serial` test can force each branch.
    let mut ctx = vec![0f32; s_n * h_n * vh];
    peregrine_par::par_rows_mut(&mut ctx, h_n * vh, s_n, par_min, |s, ctx_row| {
        let cache_lc = rows[s].lc;
        let cache_rc = rows[s].rc;
        let nt = rows[s].len;
        // Keys this row attends: the DSA selection clamped to its causal prefix
        // (own position forced in, as the dense core does), or all of them.
        // `None` keeps the historical `0..nt` loops term for term below — the
        // default dense path must not move a bit.
        // A row entry of `None` means *dense* — see the dense core for why a
        // mixed batch needs that — and takes the untouched `0..nt` loops below.
        let sel_keys: Option<Vec<usize>> = sel
            .and_then(|sets| sets.get(s))
            .and_then(Option::as_ref)
            .map(|set| {
                let mut k: Vec<usize> = set.iter().copied().filter(|&t| t < nt).collect();
                if k.is_empty() {
                    k.push(nt - 1);
                }
                k
            });
        // Scratch reused across every head and every kv_b row of this token.
        // These dequantizations re-derive an immutable weight, so allocating per
        // call cost ~h_n*(qk_nope+v_head) heap allocations per token per layer.
        let mut kvb_row = vec![0f32; kvl];
        let mut qabs = vec![0f32; kvl];
        let mut clat = vec![0f32; kvl];
        let mut sc = vec![0f32; nt];
        for h in 0..h_n {
            let qp = &q[s * h_n * qh + h * qh..s * h_n * qh + h * qh + qh];
            let (q_nope, q_rope) = qp.split_at(qk_nope);
            let rbase = h * (qk_nope + vh);

            // qabs = Σ_d q_nope[d] · kv_b_row(rbase+d)   (absorb k_nope into q)
            qabs.fill(0.0);
            for (d, &qd) in q_nope.iter().enumerate().take(qk_nope) {
                w.kv_b.dequant_row_into(rbase + d, &mut kvb_row);
                for (acc, &kv) in qabs.iter_mut().zip(kvb_row.iter()).take(kvl) {
                    *acc += qd * kv;
                }
            }

            sc.clear();
            match &sel_keys {
                Some(keys) => {
                    sc.resize(keys.len(), 0.0);
                    for (i, &t) in keys.iter().enumerate() {
                        let raw =
                            cache_lc.dot_row(t, kvl, &qabs) + cache_rc.dot_row(t, qk_rope, q_rope);
                        sc[i] = raw * c.attn_scale;
                    }
                }
                None => {
                    sc.resize(nt, 0.0);
                    for (t, sct) in sc.iter_mut().enumerate().take(nt) {
                        let raw =
                            cache_lc.dot_row(t, kvl, &qabs) + cache_rc.dot_row(t, qk_rope, q_rope);
                        *sct = raw * c.attn_scale;
                    }
                }
            }
            softmax(&mut sc);

            // clat = Σ_t sc[t] · Lc[t]; ctx = kv_b value rows · clat
            clat.fill(0.0);
            match &sel_keys {
                Some(keys) => {
                    for (i, &t) in keys.iter().enumerate() {
                        cache_lc.axpy_row(t, kvl, sc[i], &mut clat);
                    }
                }
                None => {
                    for (t, &a) in sc.iter().enumerate().take(nt) {
                        cache_lc.axpy_row(t, kvl, a, &mut clat);
                    }
                }
            }
            let cx = &mut ctx_row[h * vh..h * vh + vh];
            for (j, out) in cx.iter_mut().enumerate() {
                w.kv_b.dequant_row_into(rbase + qk_nope + j, &mut kvb_row);
                *out = dot(&kvb_row, &clat);
            }
        }
    });
    ctx
}

/// Absorb core (single sequence): the `s_n` new tokens each attend their own
/// causal prefix of the shared `cache`. A thin wrapper over
/// [`attend_absorb_batched`] with per-row prefix views — bit-identical to the
/// pre-batching core (same `nt`, same slices, same arithmetic).
fn attend_absorb(
    w: &AttnWeights,
    q: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &LayerKv,
    c: &Cfg,
) -> Vec<f32> {
    let rows: Vec<RowAttn> = (0..s_n)
        .map(|s| cache.view_prefix(pos_base + s + 1))
        .collect();
    attend_absorb_batched(w, q, &rows, c, peregrine_par::PAR_ATTN_MIN, None)
}

/// MLA attention (dense reconstruction). `s_n` new tokens from `pos_base`,
/// appended to `cache`; returns `out[s_n, hidden]`.
pub fn mla_attention(
    w: &AttnWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
) -> Result<Vec<f32>, Error> {
    let q = project(w, x, s_n, pos_base, cache, c)?;
    let ctx = attend_dense(w, &q, s_n, pos_base, cache, c, None);
    Ok(w.o.apply_vec(&ctx, s_n))
}

/// MLA attention over a caller-supplied DSA selection: each new query attends
/// only the `sel[s]` cached keys instead of all. Selecting every causal key
/// reproduces [`mla_attention`].
///
/// Private: [`mla_attention_dsa_indexed`] is the entry point the engine uses,
/// because a selection has to come from the layer's own indexer over its own
/// cached keys. This form exists so the selection-handling itself — causal
/// clamping, the empty-selection guard, dense equivalence — can be tested with
/// selections chosen by hand rather than ones the indexer happens to produce.
#[cfg(test)]
fn mla_attention_dsa(
    w: &AttnWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
    sel: &[Option<Vec<usize>>],
) -> Result<Vec<f32>, Error> {
    if sel.len() != s_n {
        return Err(Error::Format(format!(
            "DSA selection covers {} rows but {s_n} queries were projected",
            sel.len()
        )));
    }
    let q = project(w, x, s_n, pos_base, cache, c)?;
    let ctx = attend_dense(w, &q, s_n, pos_base, cache, c, Some(sel));
    Ok(w.o.apply_vec(&ctx, s_n))
}

/// MLA attention driven by the layer's own DSA lightning indexer.
///
/// Caches this step's indexer keys, then — once the context exceeds
/// `index_topk` — scores every cached key per query and attends only the top
/// `index_topk`. Below that threshold it attends densely and skips the scoring
/// pass entirely: attention over at most `index_topk` keys *is* the selection,
/// so this is exactly output-neutral rather than approximately so. That is the
/// C engine's activation rule.
///
/// **Keys are cached on every step regardless**, because a selection at
/// position `t` needs keys for every position before it. Only the scoring is
/// conditional.
///
/// Single-sequence only, deliberately: selection is implemented against the
/// dense core's `sel` argument, and [`mla_attention_batched`] runs the *absorb*
/// core, which has no sparse form. The batched engine therefore stays dense —
/// see `docs/configuration.md` under `COLI_DSA`.
pub fn mla_attention_dsa_indexed(
    w: &AttnWeights,
    ix: &IndexerWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
) -> Result<Vec<f32>, Error> {
    let hidden = c.hidden as usize;
    let ql = c.q_lora as usize;
    let kvl = c.kv_lora as usize;
    let qk_rope = c.qk_rope as usize;
    let pos_of: Vec<usize> = (0..s_n).map(|s| pos_base + s).collect();
    let (q, qr, lc_rows, rc_rows) = project_batched(w, x, s_n, &pos_of, c);
    // Latents and indexer keys advance together, position by position: a query
    // attends its own position, so its key has to be cached before selection.
    // The indexer reads the same input-normalized hidden the q/kv projections
    // do, which is what `project_batched` was handed.
    for s in 0..s_n {
        let pos = pos_base + s;
        let xs = &x[s * hidden..s * hidden + hidden];
        cache.append(
            pos,
            &lc_rows[s * kvl..s * kvl + kvl],
            &rc_rows[s * qk_rope..s * qk_rope + qk_rope],
        )?;
        cache.append_index_key(&ix.key_row(xs, pos, c));
    }

    let tk = cache.len();
    let dense_is_identical = ix.topk() == 0 || tk <= ix.topk() || cache.index_len() < tk;
    let ctx = if dense_is_identical {
        attend_dense(w, &q, s_n, pos_base, cache, c, None)
    } else {
        // One materialization of the key cache per call, reused across every
        // query in this step — `score_keys` is pinned to a flat `&[f32]` by its
        // own arithmetic test, and re-gathering per row would cost `s_n` times
        // as much for the same bytes.
        let mut keys: Vec<f32> = Vec::with_capacity(tk * ix.row_width());
        cache.ix_span(tk).extend_f32(tk, ix.row_width(), &mut keys);
        let sel: Vec<Option<Vec<usize>>> = (0..s_n)
            .map(|s| {
                let pos = pos_base + s;
                Some(ix.select(
                    &qr[s * ql..s * ql + ql],
                    &x[s * hidden..s * hidden + hidden],
                    pos,
                    c,
                    &keys,
                ))
            })
            .collect();
        attend_dense(w, &q, s_n, pos_base, cache, c, Some(&sel))
    };
    Ok(w.o.apply_vec(&ctx, s_n))
}

/// MLA attention (weight absorption). Same result as [`mla_attention`], via the
/// decode-optimized latent-space core.
pub fn mla_attention_absorb(
    w: &AttnWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
) -> Result<Vec<f32>, Error> {
    let q = project(w, x, s_n, pos_base, cache, c)?;
    let ctx = attend_absorb(w, &q, s_n, pos_base, cache, c);
    Ok(w.o.apply_vec(&ctx, s_n))
}

/// Batched MLA decode attention (absorb core) over `s_n` **independent
/// sequences**: `x[s_n, hidden]` are one new token each, `pos_of[s]` is that
/// token's absolute position in its sequence, and `caches[s]` is that sequence's
/// per-layer KV (the new latent is appended in place). Returns `out[s_n, hidden]`.
///
/// Precondition: exactly one new token per sequence (pure decode), so after the
/// append each row attends its sequence's whole causal cache. Output row `s` is
/// identical to running [`mla_attention_absorb`] on sequence `s` alone — the
/// property the `batched_matches_sequential` test guards. The MoE lane needs no
/// change: it is already row-batch-union'd over `s_n` rows regardless of which
/// sequence each row belongs to, so B sequences share one set of expert reads.
pub fn mla_attention_batched(
    w: &AttnWeights,
    x: &[f32],
    pos_of: &[usize],
    caches: &mut [&mut LayerKv],
    c: &Cfg,
    ix: Option<&IndexerWeights>,
    absorb: bool,
) -> Result<Vec<f32>, Error> {
    let s_n = pos_of.len();
    if caches.len() != s_n {
        return Err(Error::Format(format!(
            "batched attention: {} caches for {s_n} sequences",
            caches.len()
        )));
    }
    let owner: Vec<usize> = (0..s_n).collect();
    mla_attention_rows(w, x, RowLayout::rows(pos_of, &owner), caches, c, ix, absorb)
}

/// Where each row sits: its absolute position, and which cache it belongs to.
///
/// Bundled because they are always the same length and always travel together —
/// a row *is* a (position, owner) pair, and passing them as two slices invites a
/// length mismatch that shows up only as a wrong answer.
#[derive(Clone, Copy)]
pub struct RowLayout<'a> {
    pub pos_of: &'a [usize],
    pub owner: &'a [usize],
    /// RoPE position per row, when it differs from the cache slot. `None` — the
    /// only value any non-tree caller uses — means they are the same thing.
    ///
    /// They are the same thing for a chain and not for a tree. `pos_of` has to
    /// stay the cache slot, because [`LayerKv::append`] requires strictly
    /// ascending slots and the prefix views are cut by slot. But two sibling
    /// branches of a token tree sit at *different* slots and the *same* logical
    /// position, and RoPE has to be told the logical one or the siblings are
    /// rotated as if one followed the other.
    pub rope_pos: Option<&'a [usize]>,
    /// Per-row allowed key sets, as absolute cache indices. `None` = the whole
    /// causal prefix, which is every non-tree caller.
    ///
    /// When present it must cover **every** row, because the cores index it
    /// positionally — but an entry may be `None`, meaning *dense*. That is what
    /// lets one sequence speculate on a tree without dragging the rest of the
    /// batch onto the explicit-key path; materializing `0..nt` per ordinary row
    /// would be O(rows x context) of `usize` for no benefit.
    ///
    /// This is how a tree is expressed without changing `LayerKv` at all: lay
    /// the candidates out in DFS order as ordinary consecutive slots, and give
    /// each row its ancestors. Siblings then cannot see each other because
    /// neither is in the other's set, and a rejected branch disappears with the
    /// same `truncate` a rejected chain does.
    ///
    /// Supplying this **replaces** any DSA selection for the call rather than
    /// intersecting with it: a DSA mask is an efficiency choice about which
    /// keys are worth attending, a tree mask is a correctness constraint about
    /// which keys exist, and intersecting could drop an ancestor.
    pub sel: Option<&'a [Option<Vec<usize>>]>,
}

impl<'a> RowLayout<'a> {
    /// The ordinary chain layout: one cache slot per row, RoPE following the
    /// slot, full causal prefix. Every caller that is not building a tree.
    pub fn rows(pos_of: &'a [usize], owner: &'a [usize]) -> RowLayout<'a> {
        RowLayout {
            pos_of,
            owner,
            rope_pos: None,
            sel: None,
        }
    }
}

impl RowLayout<'_> {
    pub fn len(&self) -> usize {
        self.pos_of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos_of.is_empty()
    }

    /// RoPE positions for these rows — the explicit vector when a tree supplied
    /// one, the cache slots otherwise.
    pub fn rope_of(&self) -> &[usize] {
        self.rope_pos.unwrap_or(self.pos_of)
    }
}

/// Batched MLA attention over arbitrary **(position, cache) rows**.
///
/// [`mla_attention_batched`] is the one-token-per-sequence case of this;
/// `owner[r]` names which cache row `r` belongs to, so several rows may share
/// one sequence. That is what a prefill chunk is — many consecutive positions on
/// a single cache — and what a speculative draft is: `γ+1` tokens on one
/// sequence. Both were blocked on this signature.
///
/// Rows of one owner must arrive in ascending position order with no gaps;
/// [`LayerKv::append`] reports a violation rather than corrupting the cache, so
/// a scheduler bug fails one request instead of silently attending the wrong
/// history.
///
/// `ix` is this layer's DSA indexer, when `COLI_DSA` is on and the checkpoint
/// carries one. This is the path the batched server runs, so sparse long-context
/// selection had to reach *both* cores here rather than only the single-sequence
/// dense form of [`mla_attention_dsa_indexed`]: rows get their index keys cached
/// (per sequence — the key stream lives inside each row's own `LayerKv`, so two
/// sequences in one batch can never interleave keys), and past `index_topk` each
/// row attends only its selected keys in whichever core `absorb` picks. Below
/// `index_topk` the selection is the identity set and the step is exactly
/// output-neutral, the same activation rule the single-sequence path uses.
pub fn mla_attention_rows(
    w: &AttnWeights,
    x: &[f32],
    rows_at: RowLayout,
    caches: &mut [&mut LayerKv],
    c: &Cfg,
    ix: Option<&IndexerWeights>,
    absorb: bool,
) -> Result<Vec<f32>, Error> {
    let RowLayout {
        pos_of,
        owner,
        rope_pos,
        sel: tree_sel,
    } = rows_at;
    let rope_of: &[usize] = rope_pos.unwrap_or(pos_of);
    let s_n = pos_of.len();
    if rope_of.len() != s_n {
        return Err(Error::Format(format!(
            "row attention: {s_n} positions but {} rope positions",
            rope_of.len()
        )));
    }
    if let Some(sel) = tree_sel {
        if sel.len() != s_n {
            return Err(Error::Format(format!(
                "row attention: {s_n} rows but {} key sets",
                sel.len()
            )));
        }
    }
    if owner.len() != s_n {
        return Err(Error::Format(format!(
            "row attention: {s_n} positions but {} owners",
            owner.len()
        )));
    }
    if let Some(&bad) = owner.iter().find(|&&o| o >= caches.len()) {
        return Err(Error::Format(format!(
            "row attention: owner {bad} is out of range for {} caches",
            caches.len()
        )));
    }
    let hidden = c.hidden as usize;
    let kvl = c.kv_lora as usize;
    let qk_rope = c.qk_rope as usize;
    let (q, qr, lc_rows, rc_rows) = project_batched(w, x, s_n, rope_of, c);
    // Append in row order, so a chunk's later rows see its earlier ones — the
    // causal prefix, exactly as sequential prefill builds it. Indexer keys ride
    // the same append, one per row, into that row's own sequence's cache — the
    // third-stream lifecycle `LayerKv` already gives them.
    for s in 0..s_n {
        let pos = pos_of[s];
        let rpos = rope_of[s];
        caches[owner[s]].append(
            pos,
            &lc_rows[s * kvl..s * kvl + kvl],
            &rc_rows[s * qk_rope..s * qk_rope + qk_rope],
        )?;
        if let Some(ix) = ix {
            caches[owner[s]].append_index_key(&ix.key_row(
                &x[s * hidden..s * hidden + hidden],
                rpos,
                c,
            ));
        }
    }
    let views: Vec<&LayerKv> = caches.iter().map(|k| &**k).collect();
    let rows: Vec<RowAttn> = (0..s_n)
        .map(|s| views[owner[s]].view_prefix(pos_of[s] + 1))
        .collect();
    // DSA selections, per row, exactly when the single-sequence path would
    // select: past `index_topk`, with the key cache covering the row's whole
    // prefix. Below that, dense attention over ≤ topk keys *is* the selection,
    // so the row's entry is the identity set. `sel` covers every row or the
    // cores would read a missing entry as "attend self only" — which is why the
    // dense rows carry explicit identity sets instead of holes. Key buffers are
    // materialized once per *sequence*, the batched analogue of the
    // single-sequence path's once-per-call.
    let sel: Option<Vec<Option<Vec<usize>>>> = ix.map(|ix| {
        let ql = c.q_lora as usize;
        let mut key_mats: Vec<Option<Vec<f32>>> = vec![None; caches.len()];
        (0..s_n)
            .map(|s| {
                let o = owner[s];
                let tk = rows[s].len;
                let dense_is_identical =
                    ix.topk() == 0 || tk <= ix.topk() || views[o].index_len() < tk;
                if dense_is_identical {
                    // `None`, not `(0..tk)`: below `index_topk` the selection
                    // *is* the dense prefix, and saying so lets the core keep
                    // its untouched loops instead of walking a materialized
                    // identity set. Output-neutral either way, which is what
                    // `dsa_selecting_all_keys_equals_dense` pins.
                    return None;
                }
                let keys = key_mats[o].get_or_insert_with(|| {
                    let n = views[o].len();
                    let mut k = Vec::with_capacity(n * ix.row_width());
                    views[o].ix_span(n).extend_f32(n, ix.row_width(), &mut k);
                    k
                });
                Some(ix.select(
                    &qr[s * ql..s * ql + ql],
                    &x[s * hidden..s * hidden + hidden],
                    rope_of[s],
                    c,
                    keys,
                ))
            })
            .collect()
    });
    // A tree mask is a correctness constraint and wins outright; see
    // `RowLayout::sel`.
    let sel = tree_sel.or(sel.as_deref());
    // `absorb` is the caller's `COLI_MLA_ABSORB`. It used to be ignored here —
    // this core was absorb-only, so a served request ran its prefill dense and
    // every decode token absorbed, two numerically different implementations
    // inside one response, whatever the knob said.
    //
    // Dense in a batch costs what absorb exists to avoid: each sequence has its
    // own cache, so `attend_dense_rows` reconstructs once *per sequence* with
    // nothing shared, and that cost grows with context. That is a real reason to
    // set `COLI_MLA_ABSORB=1` for serving — but it is now the operator's
    // decision, taken against the documented default, instead of one the code
    // made silently.
    let ctx = if absorb {
        attend_absorb_batched(w, &q, &rows, c, peregrine_par::PAR_ATTN_MIN, sel)
    } else {
        attend_dense_rows(w, &q, &rows, owner, c, sel)
    };
    Ok(w.o.apply_vec(&ctx, s_n))
}

// ---------------------------------------------------------------------------
// GQA attention (Track C): the Qwen3-family full-attention layer. Used by
// `Arch::DenseGqa` on every layer and by `Arch::HybridGdn` on its
// full-attention layers (and, phase 2, by the Qwen MTP head's layer).
// ---------------------------------------------------------------------------

/// Grouped-query attention weights: plain projections, per-head q/k RMS norms,
/// and — when `gated` — an output gate folded into `wq` (Qwen3.5's
/// `attn_output_gate`: `wq` emits `[n_heads*head_dim*2]` laid out
/// **per-head interleaved** — each head owns a `2*head_dim` block, query lanes
/// first, gate lanes second. HF views the row as `[.., n_heads, 2*head_dim]`
/// and chunks the LAST dim; verbatim-verified against
/// `modeling_qwen3_next.py` 2026-08-16 after the flat-halves reading of this
/// same line scrambled every full-attention layer of the real checkpoint —
/// the exact failure Track C contract point (a) was flagged for).
/// `sigmoid(gate)` multiplies the attention output *before* `o`; gate lanes
/// are raw projections — never normed, never roped.
pub struct GqaWeights<'a> {
    pub wq: &'a QtWeight,
    pub wk: &'a QtWeight,
    pub wv: &'a QtWeight,
    pub o: &'a QtWeight,
    /// Per-head RMS norm applied to each q head over `head_dim`, before RoPE.
    pub q_norm: &'a [f32],
    /// Per-head RMS norm applied to each k head over `head_dim`, before RoPE.
    pub k_norm: &'a [f32],
    pub gated: bool,
}

/// GQA attention over `s_n` new positions starting at `pos_base`, against (and
/// appending to) `cache`. Rows are processed in order, each attending its own
/// causal prefix, so one prefill call and token-at-a-time decode produce
/// bit-identical outputs (`gqa_prefill_matches_stepwise_decode`).
///
/// The cache holds K rows in the first slot and V rows in the second — the
/// same width-parameterized [`LayerKv`] MLA uses for latents, which is what
/// lets the prefix cache and the disk KV store carry GQA sequences unchanged.
pub fn gqa_attention(
    w: &GqaWeights,
    x: &[f32],
    s_n: usize,
    pos_base: usize,
    cache: &mut LayerKv,
    c: &Cfg,
) -> Result<Vec<f32>, Error> {
    let nh = c.n_heads as usize;
    let nkv = (c.n_kv_heads as usize).max(1);
    let hd = c.head_dim as usize;
    let group = nh / nkv;
    let kdim = nkv * hd;
    let table = crate::math::RopeTable::from_cfg(c); // span = qk_rope (partial under HybridGdn)

    let qg = w.wq.apply_vec(x, s_n); // [s_n, nh*hd] or [s_n, 2*nh*hd] gated
                                     // De-interleave the gated projection up front: head h's block is
                                     // [query hd | gate hd] at offset h*2*hd (see GqaWeights). Everything
                                     // downstream then works on plain [s_n, nh*hd] buffers for both modes.
    let (mut qg, gate_all): (Vec<f32>, Option<Vec<f32>>) = if w.gated {
        let mut q = vec![0.0f32; s_n * nh * hd];
        let mut g = vec![0.0f32; s_n * nh * hd];
        for s in 0..s_n {
            for h in 0..nh {
                let blk = &qg[s * 2 * nh * hd + h * 2 * hd..s * 2 * nh * hd + (h + 1) * 2 * hd];
                q[s * nh * hd + h * hd..s * nh * hd + (h + 1) * hd].copy_from_slice(&blk[..hd]);
                g[s * nh * hd + h * hd..s * nh * hd + (h + 1) * hd].copy_from_slice(&blk[hd..]);
            }
        }
        (q, Some(g))
    } else {
        (qg, None)
    };
    let q_row_w = nh * hd;
    let mut k_all = w.wk.apply_vec(x, s_n);
    let v_all = w.wv.apply_vec(x, s_n);

    let mut ctx_out = vec![0.0f32; s_n * nh * hd];
    let mut kbuf: Vec<f32> = Vec::new();
    let mut vbuf: Vec<f32> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    for s in 0..s_n {
        let pos = pos_base + s;
        // Queries and keys: per-head RMS norm, then RoPE over the rotary span.
        let q_row = &mut qg[s * q_row_w..s * q_row_w + nh * hd];
        for h in 0..nh {
            let qh = &mut q_row[h * hd..(h + 1) * hd];
            crate::math::rmsnorm_inplace(qh, w.q_norm, c.eps);
            crate::math::rope_neox_with(qh, pos, &table);
        }
        let k_row = &mut k_all[s * kdim..(s + 1) * kdim];
        for h in 0..nkv {
            let kh = &mut k_row[h * hd..(h + 1) * hd];
            crate::math::rmsnorm_inplace(kh, w.k_norm, c.eps);
            crate::math::rope_neox_with(kh, pos, &table);
        }
        cache.append(pos, k_row, &v_all[s * kdim..(s + 1) * kdim])?;
        // Attend this row over its causal prefix (0..=pos). Spans are
        // materialized per row — O(n²) over a long prefill, which is the simple
        // correct form; chunked prefill bounds it, and the resident regime this
        // arch targets is decode-dominated (s_n = 1, one materialization).
        let tk = pos + 1;
        let ks = cache.lc_span(tk);
        let k_mat: &[f32] = match ks.as_contiguous_f32(tk, kdim) {
            Some(m) => m,
            None => {
                kbuf.clear();
                ks.extend_f32(tk, kdim, &mut kbuf);
                &kbuf
            }
        };
        let vs = cache.rc_span(tk);
        let v_mat: &[f32] = match vs.as_contiguous_f32(tk, kdim) {
            Some(m) => m,
            None => {
                vbuf.clear();
                vs.extend_f32(tk, kdim, &mut vbuf);
                &vbuf
            }
        };
        let q_row = &qg[s * q_row_w..s * q_row_w + nh * hd];
        for h in 0..nh {
            let qh = &q_row[h * hd..(h + 1) * hd];
            let kv_off = (h / group) * hd;
            scores.clear();
            scores.extend((0..tk).map(|t| {
                let kt = &k_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * c.attn_scale
            }));
            crate::math::softmax(&mut scores);
            let out = &mut ctx_out[s * nh * hd + h * hd..s * nh * hd + (h + 1) * hd];
            for (t, &a) in scores.iter().enumerate() {
                let vt = &v_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                for (o, &vv) in out.iter_mut().zip(vt) {
                    *o += a * vv;
                }
            }
        }
        if let Some(gate_all) = &gate_all {
            let gate = &gate_all[s * nh * hd..(s + 1) * nh * hd];
            let out = &mut ctx_out[s * nh * hd..(s + 1) * nh * hd];
            for (o, &g) in out.iter_mut().zip(gate) {
                *o *= crate::math::sigmoidf(g);
            }
        }
    }
    Ok(w.o.apply_vec(&ctx_out, s_n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight::test_support::quant_i4;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn cfg() -> Result<Cfg, peregrine_core::Error> {
        let j = serde_json::json!({
            "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
            "intermediate_size": 8, "first_k_dense_replace": 1, "q_lora_rank": 12,
            "kv_lora_rank": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4,
            "v_head_dim": 6, "n_shared_experts": 1, "vocab_size": 32, "n_group": 1,
            "topk_group": 1, "rope_parameters": {"rope_theta": 10000.0}, "rms_norm_eps": 1e-5
        });
        Cfg::from_json(&j)
    }

    struct Weights {
        q_a: QtWeight,
        q_a_ln: Vec<f32>,
        q_b: QtWeight,
        kv_a: QtWeight,
        kv_a_ln: Vec<f32>,
        kv_b: QtWeight,
        o: QtWeight,
    }
    impl Weights {
        fn view(&self) -> AttnWeights<'_> {
            AttnWeights {
                q_a: &self.q_a,
                q_a_ln: &self.q_a_ln,
                q_b: &self.q_b,
                kv_a: &self.kv_a,
                kv_a_ln: &self.kv_a_ln,
                kv_b: &self.kv_b,
                o: &self.o,
            }
        }
    }

    fn make_weights(c: &Cfg, seed: u64) -> Weights {
        let mut r = Lcg(seed);
        let (hidden, h, qh, vh) = (
            c.hidden as usize,
            c.n_heads as usize,
            c.qk_head as usize,
            c.v_head as usize,
        );
        let (ql, kvl, qkr, qkn) = (
            c.q_lora as usize,
            c.kv_lora as usize,
            c.qk_rope as usize,
            c.qk_nope as usize,
        );
        let w = |r: &mut Lcg, n: usize| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
        Weights {
            q_a: quant_i4(&w(&mut r, ql * hidden), ql, hidden),
            q_a_ln: (0..ql).map(|_| 0.5 + r.f() * 0.1).collect(),
            q_b: quant_i4(&w(&mut r, h * qh * ql), h * qh, ql),
            kv_a: quant_i4(&w(&mut r, (kvl + qkr) * hidden), kvl + qkr, hidden),
            kv_a_ln: (0..kvl).map(|_| 0.5 + r.f() * 0.1).collect(),
            kv_b: quant_i4(&w(&mut r, h * (qkn + vh) * kvl), h * (qkn + vh), kvl),
            o: quant_i4(&w(&mut r, hidden * h * vh), hidden, h * vh),
        }
    }

    fn new_cache(c: &Cfg) -> LayerKv {
        LayerKv::new(c.kv_lora as usize, c.qk_rope as usize)
    }

    /// Rows `[0, n)` of a span as f32, for comparing two caches' contents.
    fn span_rows(s: KvSpan, n: usize, width: usize) -> Vec<u32> {
        let mut v = Vec::new();
        s.extend_f32(n, width, &mut v);
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Both cores behind one signature, so a property can be asserted for each.
    fn attend_either(
        dense: bool,
        w: &AttnWeights,
        x: &[f32],
        s_n: usize,
        pos: usize,
        cache: &mut LayerKv,
        c: &Cfg,
    ) -> Result<Vec<f32>, Error> {
        if dense {
            mla_attention(w, x, s_n, pos, cache, c)
        } else {
            mla_attention_absorb(w, x, s_n, pos, cache, c)
        }
    }

    #[test]
    fn single_token_is_value_projection() -> Result<(), peregrine_core::Error> {
        let c = cfg()?;
        let w = make_weights(&c, 1);
        let (h, qkn, vh, kvl) = (
            c.n_heads as usize,
            c.qk_nope as usize,
            c.v_head as usize,
            c.kv_lora as usize,
        );
        let mut r = Lcg(555);
        let x: Vec<f32> = (0..c.hidden as usize).map(|_| r.f()).collect();
        let mut cache = new_cache(&c);
        let out = mla_attention(&w.view(), &x, 1, 0, &mut cache, &c)?;
        let mut lc0 = Vec::new();
        cache.lc_span(1).extend_f32(1, kvl, &mut lc0);
        let kvb = w.kv_b.apply_vec(&lc0, 1);
        let kvb_head = qkn + vh;
        let mut v = vec![0f32; h * vh];
        for hh in 0..h {
            let base = hh * kvb_head + qkn;
            v[hh * vh..hh * vh + vh].copy_from_slice(&kvb[base..base + vh]);
        }
        let expect = w.o.apply_vec(&v, 1);
        for d in 0..c.hidden as usize {
            assert!((out[d] - expect[d]).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn attention_is_causal() -> Result<(), peregrine_core::Error> {
        let c = cfg()?;
        let w = make_weights(&c, 2);
        let hidden = c.hidden as usize;
        let s_n = 4;
        let mut r = Lcg(999);
        let mut x: Vec<f32> = (0..s_n * hidden).map(|_| r.f()).collect();
        let mut ca = new_cache(&c);
        let out_a = mla_attention(&w.view(), &x, s_n, 0, &mut ca, &c)?;
        for d in 0..hidden {
            x[(s_n - 1) * hidden + d] += 1.0;
        }
        let mut cb = new_cache(&c);
        let out_b = mla_attention(&w.view(), &x, s_n, 0, &mut cb, &c)?;
        for p in 0..s_n - 1 {
            for d in 0..hidden {
                assert!((out_a[p * hidden + d] - out_b[p * hidden + d]).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn decode_step_matches_prefill() -> Result<(), peregrine_core::Error> {
        let c = cfg()?;
        let w = make_weights(&c, 3);
        let hidden = c.hidden as usize;
        let mut r = Lcg(24680);
        let x: Vec<f32> = (0..4 * hidden).map(|_| r.f()).collect();
        let mut full = new_cache(&c);
        let out_full = mla_attention(&w.view(), &x, 4, 0, &mut full, &c)?;
        let mut inc = new_cache(&c);
        mla_attention(&w.view(), &x[..3 * hidden], 3, 0, &mut inc, &c)?;
        let out_dec = mla_attention(&w.view(), &x[3 * hidden..4 * hidden], 1, 3, &mut inc, &c)?;
        for d in 0..hidden {
            assert!((out_full[3 * hidden + d] - out_dec[d]).abs() < 1e-4);
        }
        Ok(())
    }

    /// The tiled dense path (long-context block reconstruction) must agree
    /// bit-for-bit with the materialized path it replaces above the byte
    /// budget — same block rows, same score order, same softmax, same
    /// accumulation order. Both retention variants (scores saved vs
    /// recomputed) are checked, at lengths straddling the tile boundary.
    #[test]
    fn tiled_dense_matches_materialized_bit_for_bit() -> Result<(), peregrine_core::Error> {
        let c = cfg()?;
        let w = make_weights(&c, 11);
        let (hidden, h_n, qh, vh, kvl) = (
            c.hidden as usize,
            c.n_heads as usize,
            c.qk_head as usize,
            c.v_head as usize,
            c.kv_lora as usize,
        );
        let mut r = Lcg(4242);
        // Fill a 200-position cache through the public dense entry, then
        // attend from synthetic queries (attend_dense_rows takes q directly).
        let tk = 200;
        let x: Vec<f32> = (0..tk * hidden).map(|_| r.f()).collect();
        let mut cache = new_cache(&c);
        mla_attention(&w.view(), &x, tk, 0, &mut cache, &c)?;
        let rows: Vec<RowAttn<'_>> = [200usize, 129, 65, 64, 1]
            .iter()
            .map(|&n| cache.view_prefix(n))
            .collect();
        let s_n = rows.len();
        let q: Vec<f32> = (0..s_n * h_n * qh).map(|_| r.f()).collect();
        let owner = vec![0usize; s_n];

        let want = attend_dense_rows(&w.view(), &q, &rows, &owner, &c, None);

        // The fixture cache may be paged; gather exactly as the production
        // path does for a non-contiguous span.
        let mut lc_scratch: Vec<f32> = Vec::new();
        let lc_all: &[f32] = match rows[0].lc.as_contiguous_f32(tk, kvl) {
            Some(v) => v,
            None => {
                rows[0].lc.extend_f32(tk, kvl, &mut lc_scratch);
                &lc_scratch
            }
        };
        for retain_budget_bytes in [usize::MAX, 0] {
            let mut got = vec![0f32; s_n * h_n * vh];
            TiledDense {
                w: &w.view(),
                q: &q,
                rows: &rows,
                members: &[0, 1, 2, 3, 4],
                lc_all,
                tk,
                cfg: &c,
                retain_budget_bytes,
                sel_keys: None,
            }
            .run(&mut got);
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "index {i} (retain={retain_budget_bytes})"
                );
            }
        }
        Ok(())
    }

    /// The tiled path over DSA-style sparse selections must also match the
    /// materialized path bit for bit: same keys (sorted subsets), same
    /// scores, same accumulation order. Rows mix a sparse selection, a
    /// dense row (sel `None`), and a single-key selection across block
    /// boundaries.
    #[test]
    fn tiled_sparse_matches_materialized_bit_for_bit() -> Result<(), peregrine_core::Error> {
        let c = cfg()?;
        let w = make_weights(&c, 13);
        let (hidden, h_n, qh, vh, kvl) = (
            c.hidden as usize,
            c.n_heads as usize,
            c.qk_head as usize,
            c.v_head as usize,
            c.kv_lora as usize,
        );
        let mut r = Lcg(777);
        let tk = 200;
        let x: Vec<f32> = (0..tk * hidden).map(|_| r.f()).collect();
        let mut cache = new_cache(&c);
        mla_attention(&w.view(), &x, tk, 0, &mut cache, &c)?;
        let rows: Vec<RowAttn<'_>> = [200usize, 150, 70, 65]
            .iter()
            .map(|&n| cache.view_prefix(n))
            .collect();
        let s_n = rows.len();
        let q: Vec<f32> = (0..s_n * h_n * qh).map(|_| r.f()).collect();
        let owner = vec![0usize; s_n];
        let sparse: Vec<usize> = (0..200).step_by(3).collect();
        let sel: Vec<Option<Vec<usize>>> = vec![
            Some(sparse.clone()),
            None,
            Some(vec![63, 64, 65]),
            Some(vec![0]),
        ];
        let want = attend_dense_rows(&w.view(), &q, &rows, &owner, &c, Some(&sel));

        let mut lc_scratch: Vec<f32> = Vec::new();
        let lc_all: &[f32] = match rows[0].lc.as_contiguous_f32(tk, kvl) {
            Some(v) => v,
            None => {
                rows[0].lc.extend_f32(tk, kvl, &mut lc_scratch);
                &lc_scratch
            }
        };
        // Resolved keys exactly as the materialized loop computes them.
        let keys: Vec<Vec<usize>> = sel
            .iter()
            .enumerate()
            .map(|(i, s)| match s {
                Some(set) => set.iter().copied().filter(|&t| t < rows[i].len).collect(),
                None => (0..rows[i].len).collect(),
            })
            .collect();
        for retain_budget_bytes in [usize::MAX, 0] {
            let mut got = vec![0f32; s_n * h_n * vh];
            TiledDense {
                w: &w.view(),
                q: &q,
                rows: &rows,
                members: &[0, 1, 2, 3],
                lc_all,
                tk,
                cfg: &c,
                retain_budget_bytes,
                sel_keys: Some(&keys),
            }
            .run(&mut got);
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "index {i} (retain={retain_budget_bytes})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn absorb_approximates_dense() -> Result<(), peregrine_core::Error> {
        // absorb is an algebraic rearrangement of dense; they differ only by
        // kv_b activation quantization in the dense reconstruction.
        let c = cfg()?;
        let w = make_weights(&c, 7);
        let hidden = c.hidden as usize;
        let s_n = 5;
        let mut r = Lcg(31415);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| r.f()).collect();
        let mut cd = new_cache(&c);
        let dense = mla_attention(&w.view(), &x, s_n, 0, &mut cd, &c)?;
        let mut cabs = new_cache(&c);
        let absorb = mla_attention_absorb(&w.view(), &x, s_n, 0, &mut cabs, &c)?;
        for z in 0..s_n * hidden {
            let scale = dense[z].abs().max(1.0);
            assert!(
                (dense[z] - absorb[z]).abs() < 0.1 * scale,
                "z={z} dense={} absorb={}",
                dense[z],
                absorb[z]
            );
        }
        Ok(())
    }

    #[test]
    fn out_of_order_append_is_an_error_not_an_abort() -> Result<(), peregrine_core::Error> {
        // A scheduler bug that pairs a sequence with the wrong cache must fail
        // that request, not take the process down (release builds abort on panic,
        // so a panic here would kill every concurrent sequence).
        let c = cfg()?;
        let w = make_weights(&c, 13);
        let hidden = c.hidden as usize;
        let mut r = Lcg(0xDEAD);
        let x: Vec<f32> = (0..hidden).map(|_| r.f()).collect();
        let mut cache = new_cache(&c);
        // position 3 into an empty cache — out of order
        let err = mla_attention(&w.view(), &x, 1, 3, &mut cache, &c);
        assert!(err.is_err(), "out-of-order append must be reported");
        // the engine stays usable: the correct position still works
        let ok = mla_attention(&w.view(), &x, 1, 0, &mut cache, &c)?;
        assert_eq!(ok.len(), hidden);
        Ok(())
    }

    #[test]
    fn empty_dsa_selection_attends_self_not_nothing() -> Result<(), peregrine_core::Error> {
        // An empty selection used to softmax an empty score row, leaving the
        // context vector identically zero — attention silently blanked with no
        // error. Every query must still attend at least its own position.
        let c = cfg()?;
        let w = make_weights(&c, 17);
        let hidden = c.hidden as usize;
        let s_n = 3;
        let mut r = Lcg(0xBEEF);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| r.f()).collect();
        let mut cs = new_cache(&c);
        // `Some(empty)` — an explicit selection that happens to be empty, which
        // is the hazard. A row entry of `None` is a different thing entirely
        // (dense) and is covered by `dsa_selecting_all_keys_equals_dense`.
        let empty: Vec<Option<Vec<usize>>> = (0..s_n).map(|_| Some(Vec::new())).collect();
        let sparse = mla_attention_dsa(&w.view(), &x, s_n, 0, &mut cs, &c, &empty)?;
        assert!(
            sparse.iter().any(|v| v.abs() > 1e-9),
            "attention output must not be all zeros"
        );
        // self-only selection produces the same thing (that is what it falls back to)
        let mut cs2 = new_cache(&c);
        let self_only: Vec<Option<Vec<usize>>> = (0..s_n).map(|s| Some(vec![s])).collect();
        let expect = mla_attention_dsa(&w.view(), &x, s_n, 0, &mut cs2, &c, &self_only)?;
        for z in 0..s_n * hidden {
            assert!((sparse[z] - expect[z]).abs() < 1e-6, "z={z}");
        }
        // a selection with the wrong row count is a reported error
        let mut cs3 = new_cache(&c);
        assert!(mla_attention_dsa(&w.view(), &x, s_n, 0, &mut cs3, &c, &empty[..1]).is_err());
        Ok(())
    }

    #[test]
    fn dsa_selecting_all_keys_equals_dense() -> Result<(), peregrine_core::Error> {
        // The DSA sparse path must reproduce dense attention when the selection
        // covers every causal key (the indexer's "select everything" case).
        let c = cfg()?;
        let w = make_weights(&c, 11);
        let hidden = c.hidden as usize;
        let s_n = 4;
        let mut r = Lcg(0x5A5A);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| r.f()).collect();
        let mut cd = new_cache(&c);
        let dense = mla_attention(&w.view(), &x, s_n, 0, &mut cd, &c)?;
        let sel: Vec<Option<Vec<usize>>> = (0..s_n).map(|s| Some((0..=s).collect())).collect();
        let mut cs = new_cache(&c);
        let sparse = mla_attention_dsa(&w.view(), &x, s_n, 0, &mut cs, &c, &sel)?;
        for z in 0..s_n * hidden {
            assert!(
                (dense[z] - sparse[z]).abs() < 1e-6,
                "z={z} dense={} sparse={}",
                dense[z],
                sparse[z]
            );
        }
        Ok(())
    }

    #[test]
    fn absorb_is_causal() -> Result<(), peregrine_core::Error> {
        // the absorb core must be causal too (exact, no tolerance)
        let c = cfg()?;
        let w = make_weights(&c, 8);
        let hidden = c.hidden as usize;
        let s_n = 4;
        let mut r = Lcg(271);
        let mut x: Vec<f32> = (0..s_n * hidden).map(|_| r.f()).collect();
        let mut ca = new_cache(&c);
        let a = mla_attention_absorb(&w.view(), &x, s_n, 0, &mut ca, &c)?;
        for d in 0..hidden {
            x[(s_n - 1) * hidden + d] += 1.0;
        }
        let mut cb = new_cache(&c);
        let b = mla_attention_absorb(&w.view(), &x, s_n, 0, &mut cb, &c)?;
        for p in 0..s_n - 1 {
            for d in 0..hidden {
                assert!((a[p * hidden + d] - b[p * hidden + d]).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn batched_matches_sequential() -> Result<(), peregrine_core::Error> {
        // B independent sequences, each prefilled to a different length, then one
        // decode step. The batched absorb output for row s must equal running the
        // single-sequence absorb decode on sequence s alone — the amortization the
        // whole batching design rides on is only valid if this holds.
        let c = cfg()?;
        let w = make_weights(&c, 5);
        let hidden = c.hidden as usize;
        let b = 3usize;
        let lens = [2usize, 1, 3]; // prior context length per sequence
        let mut r = Lcg(13579);

        // per-sequence caches, prefilled with `lens[s]` tokens via the absorb path
        let mut seq_caches: Vec<LayerKv> = (0..b).map(|_| new_cache(&c)).collect();
        for (s, cache) in seq_caches.iter_mut().enumerate() {
            let pre: Vec<f32> = (0..lens[s] * hidden).map(|_| r.f()).collect();
            mla_attention_absorb(&w.view(), &pre, lens[s], 0, cache, &c)?;
        }

        // one new decode token per sequence
        let newtok: Vec<Vec<f32>> = (0..b)
            .map(|_| (0..hidden).map(|_| r.f()).collect())
            .collect();

        // sequential reference: decode each sequence on a clone of its cache
        let mut seq_out = vec![0f32; b * hidden];
        for s in 0..b {
            let mut refc = seq_caches[s].clone();
            let o = mla_attention_absorb(&w.view(), &newtok[s], 1, lens[s], &mut refc, &c)?;
            seq_out[s * hidden..s * hidden + hidden].copy_from_slice(&o);
        }

        // batched: all b tokens in one call, each with its own pos + cache
        let x: Vec<f32> = (0..b).flat_map(|s| newtok[s].clone()).collect();
        let pos_of: Vec<usize> = lens.iter().take(b).copied().collect();
        let mut refs: Vec<&mut LayerKv> = seq_caches.iter_mut().collect();
        // This test's reference is built with `mla_attention_absorb`, so the
        // batched call has to be the absorb core too — the comparison is
        // batched-vs-sequential, not dense-vs-absorb.
        let bat_out = mla_attention_batched(&w.view(), &x, &pos_of, &mut refs, &c, None, true)?;

        for z in 0..b * hidden {
            assert!(
                (seq_out[z] - bat_out[z]).abs() < 1e-6,
                "z={z} seq={} bat={}",
                seq_out[z],
                bat_out[z]
            );
        }
        Ok(())
    }

    #[test]
    fn kv_span_row_lookup_crosses_the_boundary_in_causal_order() {
        // The span's one non-obvious job: rows before the split come from the
        // head, rows after from the tail, and the numbering is continuous. An
        // off-by-one here would silently attend the wrong position.
        let head: Vec<f32> = (0..6).map(|k| k as f32).collect(); // 3 rows of 2
        let tail: Vec<f32> = (6..12).map(|k| k as f32).collect(); // 3 more
        let split = KvSpan::split(&head, &tail);
        let all: Vec<f32> = (0..12).map(|k| k as f32).collect();
        let contig = KvSpan::contiguous(&all);
        assert_eq!(split.rows(2), 6);
        assert_eq!(contig.rows(2), 6);
        let probe = [1.0f32, 10.0];
        for t in 0..6 {
            assert_eq!(
                split.dot_row(t, 2, &probe),
                contig.dot_row(t, 2, &probe),
                "row {t} scores the same either way"
            );
            let (mut a, mut b) = (vec![0f32; 2], vec![0f32; 2]);
            split.axpy_row(t, 2, 2.0, &mut a);
            contig.axpy_row(t, 2, 2.0, &mut b);
            assert_eq!(a, b, "row {t} accumulates the same either way");
        }
        assert_eq!(span_rows(split, 6, 2), span_rows(contig, 6, 2));
        // Degenerate shapes return empty rather than dividing by zero.
        assert_eq!(KvSpan::contiguous(&[]).rows(2), 0);
        assert_eq!(contig.rows(0), 0);
        // Only a single-run f32 span can hand out its backing slice.
        assert_eq!(contig.as_contiguous_f32(6, 2), Some(&all[..]));
        assert_eq!(
            contig.as_contiguous_f32(4, 2),
            Some(&all[..8]),
            "a shorter prefix is still contiguous"
        );
        assert_eq!(
            contig.as_contiguous_f32(7, 2),
            None,
            "asking past the end is not contiguous"
        );
        assert!(
            split.as_contiguous_f32(6, 2).is_none(),
            "a split span has no single slice"
        );
        assert!(
            KvSpan::split(&head, &[]).as_contiguous_f32(3, 2).is_some(),
            "an empty tail is still one run"
        );
    }

    #[test]
    fn an_f16_span_reads_back_exactly_what_f16_stored() {
        // `dot_row`, `axpy_row` and `extend_f32` are three views of the same
        // stored row and the cores mix them freely, so they must agree — and at
        // f16 each must decode the *stored* value, not an approximation of it.
        let vals: Vec<f32> = (0..12).map(|k| (k as f32) * 0.37 - 2.0).collect();
        let enc: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
        let dec: Vec<f32> = enc.iter().map(|&h| f16_to_f32(h)).collect();
        let narrow = KvSpan::contiguous_f16(&enc);
        let wide = KvSpan::contiguous(&dec); // the same values, stored at full width
        let (w, v) = (4usize, [1.0f32, -0.5, 0.25, 2.0]);

        assert_eq!(narrow.rows(w), 3);
        assert!(
            narrow.as_contiguous_f32(3, w).is_none(),
            "a narrow store has no f32 slice to hand out"
        );
        for t in 0..3 {
            assert_eq!(
                narrow.dot_row(t, w, &v).to_bits(),
                wide.dot_row(t, w, &v).to_bits(),
                "score of row {t}"
            );
            let (mut a, mut b) = (vec![0f32; w], vec![0f32; w]);
            narrow.axpy_row(t, w, 0.75, &mut a);
            wide.axpy_row(t, w, 0.75, &mut b);
            assert_eq!(a, b, "accumulation of row {t}");
        }
        assert_eq!(span_rows(narrow, 3, w), span_rows(wide, 3, w));
        // …and across a seam, at every cut.
        for cut in 0..=3 {
            let (h, t) = enc.split_at(cut * w);
            let sp = KvSpan::split_f16(h, t);
            assert_eq!(
                span_rows(sp, 3, w),
                span_rows(narrow, 3, w),
                "split at row {cut}"
            );
            for r in 0..3 {
                assert_eq!(
                    sp.dot_row(r, w, &v).to_bits(),
                    narrow.dot_row(r, w, &v).to_bits(),
                    "cut {cut}, row {r}"
                );
            }
        }
    }

    #[test]
    fn f16_kv_halves_the_bytes_and_tracks_f32_closely() -> Result<(), peregrine_core::Error> {
        // What `COLI_KV_DTYPE=f16` buys and what it costs, in one place. The
        // saving is exact and checked as such; the cost is that this is **not**
        // an output-neutral knob, which the test asserts rather than tolerates —
        // if the two ever agreed bit for bit, nothing here would be measuring.
        let c = cfg()?;
        let w = make_weights(&c, 37);
        let (hidden, kvl, qkr) = (c.hidden as usize, c.kv_lora as usize, c.qk_rope as usize);
        let n = 6usize;
        let mut r = Lcg(0xF16CA);
        let x: Vec<f32> = (0..n * hidden).map(|_| r.f()).collect();

        for dense in [true, false] {
            let mut wide = LayerKv::new(kvl, qkr);
            let want = attend_either(dense, &w.view(), &x, n, 0, &mut wide, &c)?;
            let mut narrow = LayerKv::with_dtype(kvl, qkr, KvDtype::F16);
            let got = attend_either(dense, &w.view(), &x, n, 0, &mut narrow, &c)?;

            assert_eq!(wide.dtype(), KvDtype::F32, "the default must stay f32");
            assert_eq!(narrow.dtype(), KvDtype::F16);
            assert_eq!(
                narrow.bytes() * 2,
                wide.bytes(),
                "f16 must be exactly half the bytes"
            );
            assert_eq!(narrow.len(), wide.len());

            // **The two cores do not pay the same price, and the gap is the
            // point.** Absorb dots the stored latent in f32, so its error sits
            // at f16's own relative precision (2^-11 ~ 4.9e-4; measured 1.8e-4
            // here). Dense pushes the latent back through `kv_b.apply_vec`,
            // which quantizes activations to int8 per row at `amax / 127` — so
            // a perturbation that moves the row maximum rescales the entire
            // quantization grid, turning a 1e-4 input error into ~1e-2 out.
            // Two orders of magnitude, from int8 activations rather than from
            // f16 storage. Anyone enabling `COLI_KV_DTYPE=f16` wants
            // `COLI_MLA_ABSORB` with it.
            let tol = if dense { 3e-2 } else { 2e-3 };
            let mut differs = false;
            for (k, (p, q)) in want.iter().zip(&got).enumerate() {
                let scale = p.abs().max(1.0);
                assert!(
                    (p - q).abs() < tol * scale,
                    "dense={dense}, output {k}: {p} vs {q} exceeds {tol}"
                );
                differs |= p.to_bits() != q.to_bits();
            }
            assert!(
                differs,
                "dense={dense}: f16 storage must actually round, or this proves nothing"
            );
        }
        Ok(())
    }

    #[test]
    fn f8_kv_quarters_the_bytes_and_tracks_f32_closely() -> Result<(), peregrine_core::Error> {
        // The f8 analogue of the f16 test above, with the cost stated as
        // coarsely as it deserves: e4m3 has 3 mantissa bits against f16's
        // 10, so per-element rounding is ~2^-4 — the assertions are a
        // quarter of the bytes, outputs that actually differ, and cosine
        // agreement with the f32 core (0.95 absorb / 0.85 dense; the dense
        // core pays the int8-activation rescaling described in the f16
        // test, on top of the coarser storage). If either cosine falls
        // below its bar the element type is not a capacity lever, it is a
        // quality cliff, and the knob should not survive review.
        let c = cfg()?;
        let w = make_weights(&c, 37);
        let (hidden, kvl, qkr) = (c.hidden as usize, c.kv_lora as usize, c.qk_rope as usize);
        let n = 6usize;
        let mut r = Lcg(0xF16CA);
        let x: Vec<f32> = (0..n * hidden).map(|_| r.f()).collect();

        for dense in [true, false] {
            let mut wide = LayerKv::new(kvl, qkr);
            let want = attend_either(dense, &w.view(), &x, n, 0, &mut wide, &c)?;
            let mut narrow = LayerKv::with_dtype(kvl, qkr, KvDtype::F8);
            let got = attend_either(dense, &w.view(), &x, n, 0, &mut narrow, &c)?;

            assert_eq!(narrow.dtype(), KvDtype::F8);
            assert_eq!(
                narrow.bytes() * 4,
                wide.bytes(),
                "f8 must be exactly a quarter of the f32 bytes"
            );
            assert_eq!(narrow.len(), wide.len());

            let dot: f32 = want.iter().zip(&got).map(|(p, q)| p * q).sum();
            let nw: f32 = want.iter().map(|p| p * p).sum::<f32>().sqrt();
            let ng: f32 = got.iter().map(|q| q * q).sum::<f32>().sqrt();
            let cos = dot / (nw * ng).max(1e-30);
            let bar = if dense { 0.85 } else { 0.95 };
            assert!(
                cos > bar,
                "dense={dense}: f8 cosine {cos} must clear {bar} (want/got norms {nw}/{ng})"
            );
            assert!(
                want.iter()
                    .zip(&got)
                    .any(|(p, q)| p.to_bits() != q.to_bits()),
                "dense={dense}: f8 storage must actually round, or this proves nothing"
            );
        }
        Ok(())
    }

    #[test]
    fn an_f8_prefix_is_shared_verbatim_not_re_rounded() -> Result<(), peregrine_core::Error> {
        // Same property as the f16 sharing test, at the narrower type:
        // freezing copies stored bytes, so an f8 prefix continuing on a
        // shared cache is bit-identical to continuing on the original.
        let c = cfg()?;
        let w = make_weights(&c, 41);
        let (hidden, kvl, qkr) = (c.hidden as usize, c.kv_lora as usize, c.qk_rope as usize);
        let (n, m) = (5usize, 3usize);
        let mut r = Lcg(0x5EED16);
        let x: Vec<f32> = (0..(n + m) * hidden).map(|_| r.f()).collect();

        let mut src = LayerKv::with_dtype(kvl, qkr, KvDtype::F8);
        mla_attention_absorb(&w.view(), &x[..n * hidden], n, 0, &mut src, &c)?;
        let entry = src.clone_prefix(n);
        assert_eq!(entry.dtype(), KvDtype::F8);
        assert_eq!(entry.bytes(), src.bytes());
        assert_eq!(
            span_rows(entry.lc_span(n), n, kvl),
            span_rows(src.lc_span(n), n, kvl),
            "lc copied verbatim"
        );

        let mut shared = entry.clone_prefix(n);
        let via_shared = mla_attention_absorb(&w.view(), &x[n * hidden..], m, n, &mut shared, &c)?;
        let via_own = mla_attention_absorb(&w.view(), &x[n * hidden..], m, n, &mut src, &c)?;
        for (k, (a, b)) in via_own.iter().zip(&via_shared).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "output {k}: sharing an f8 prefix moved a bit"
            );
        }
        Ok(())
    }

    #[test]
    fn a_narrowed_prefix_is_shared_verbatim_not_re_rounded() -> Result<(), peregrine_core::Error> {
        // Freezing a prefix copies the *stored* elements. Decoding and
        // re-encoding would be idempotent for f16 today, but it would make the
        // cache's contents a function of how many times it had been shared —
        // a property no future narrower element type would survive.
        let c = cfg()?;
        let w = make_weights(&c, 41);
        let (hidden, kvl, qkr) = (c.hidden as usize, c.kv_lora as usize, c.qk_rope as usize);
        let (n, m) = (5usize, 3usize);
        let mut r = Lcg(0x5EED16);
        let x: Vec<f32> = (0..(n + m) * hidden).map(|_| r.f()).collect();

        let mut src = LayerKv::with_dtype(kvl, qkr, KvDtype::F16);
        mla_attention_absorb(&w.view(), &x[..n * hidden], n, 0, &mut src, &c)?;
        let entry = src.clone_prefix(n);
        assert_eq!(
            entry.dtype(),
            KvDtype::F16,
            "the shared prefix keeps the element type"
        );
        assert_eq!(entry.bytes(), src.bytes());
        assert_eq!(
            span_rows(entry.lc_span(n), n, kvl),
            span_rows(src.lc_span(n), n, kvl),
            "lc copied verbatim"
        );
        assert_eq!(
            span_rows(entry.rc_span(n), n, qkr),
            span_rows(src.rc_span(n), n, qkr),
            "rc copied verbatim"
        );

        // Continuing on the shared prefix is bit-identical to continuing on the
        // original — sharing is orthogonal to the element type.
        let mut shared = entry.clone_prefix(n);
        let via_shared = mla_attention_absorb(&w.view(), &x[n * hidden..], m, n, &mut shared, &c)?;
        let via_own = mla_attention_absorb(&w.view(), &x[n * hidden..], m, n, &mut src, &c)?;
        for (k, (a, b)) in via_own.iter().zip(&via_shared).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "output {k}: sharing a narrowed prefix moved a bit"
            );
        }
        Ok(())
    }

    #[test]
    fn kv_span_split_attention_is_bit_identical_to_contiguous() -> Result<(), peregrine_core::Error>
    {
        // **The property the whole refactor rests on.** Sharing a prefix by
        // refcount, block-pooling the cache, or narrowing its element type all
        // make the KV discontiguous; none of them may move a single output bit.
        //
        // Achievable here — unlike vLLM's paged attention, which breaks batch
        // invariance by reducing over cached and current K/V separately —
        // because splitting changes only *where a row is read from*, never the
        // order rows are accumulated in. This test is what keeps that true.
        let c = cfg()?;
        let (kvl, qkr) = (c.kv_lora as usize, c.qk_rope as usize);
        let mut rng = Lcg(0xB0A75);
        let w = make_weights(&c, 11);
        let nt = 7usize;

        let lc: Vec<f32> = (0..nt * kvl).map(|_| rng.f()).collect();
        let rc: Vec<f32> = (0..nt * qkr).map(|_| rng.f()).collect();
        let (h_n, qh) = (c.n_heads as usize, c.qk_head as usize);
        let q: Vec<f32> = (0..h_n * qh).map(|_| rng.f()).collect();

        let whole = attend_absorb_batched(
            &w.view(),
            &q,
            &[RowAttn {
                len: nt,
                lc: KvSpan::contiguous(&lc),
                rc: KvSpan::contiguous(&rc),
            }],
            &c,
            usize::MAX,
            None,
        );
        // Every split point, including the degenerate ends, must agree.
        for cut in 0..=nt {
            let (lh, lt) = lc.split_at(cut * kvl);
            let (rh, rt) = rc.split_at(cut * qkr);
            let got = attend_absorb_batched(
                &w.view(),
                &q,
                &[RowAttn {
                    len: nt,
                    lc: KvSpan::split(lh, lt),
                    rc: KvSpan::split(rh, rt),
                }],
                &c,
                usize::MAX,
                None,
            );
            for (k, (a, b)) in whole.iter().zip(&got).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "split at row {cut}, output {k}: not bit-identical"
                );
            }
        }
        Ok(())
    }

    /// The pool's whole correctness claim in one test: a recycled allocation
    /// arrives holding another sequence's bytes, and none of them can be read.
    /// `clear()` on take is what makes that true, so this asserts it against a
    /// deliberately dirtied buffer rather than a fresh one.
    #[test]
    fn a_recycled_buffer_never_leaks_the_previous_sequence_s_bytes() -> Result<(), &'static str> {
        let mut pool = KvPool::new(1 << 20);
        // Hand-built so the donor's bytes are known exactly; `push` would route
        // through the global pool. `9.0` is the poison this test looks for.
        let mut dirty = KvBuf::F32(Vec::with_capacity(32));
        if let KvBuf::F32(v) = &mut dirty {
            v.extend(std::iter::repeat_n(9.0f32, 32));
        }
        assert_eq!(dirty.elems(), 32, "sanity: the donor holds real data");
        pool.give(dirty);

        let mut reused = pool.take(KvDtype::F32, 4).ok_or("a buffer was returned")?;
        assert_eq!(
            reused.elems(),
            0,
            "a recycled buffer is empty; readers see [0, len)"
        );
        reused.push(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(reused.elems(), 4);
        match &reused {
            KvBuf::F32(v) => {
                assert_eq!(
                    &v[..4],
                    &[1.0, 2.0, 3.0, 4.0],
                    "reads back exactly what was written"
                )
            }
            KvBuf::F16(_) | KvBuf::F8(_) => return Err("dtype must round-trip"),
        }
        Ok(())
    }

    #[test]
    fn kv_pool_respects_its_cap_and_never_hands_back_an_undersized_buffer() {
        // Cap of 64 bytes = 16 f32 elements. The second give must be refused
        // rather than growing the pool past its bound — an unbounded recycler is
        // a leak that reports as reuse.
        //
        // The fixtures are built by hand rather than through `push`, because
        // `push` consults the **global** pool: with `COLI_KV_POOL_MB` set in the
        // environment this test would otherwise adopt a recycled allocation of
        // some unrelated capacity and stop testing its own cap. (Found exactly
        // that way — the suite passes under `COLI_KV_POOL_MB=64` and this was
        // the one test that did not.)
        let mut pool = KvPool::new(64);
        let a = KvBuf::F32(Vec::with_capacity(16));
        let b = KvBuf::F32(Vec::with_capacity(16));
        pool.give(a);
        let before = pool.bytes;
        pool.give(b);
        assert!(
            pool.bytes <= 64,
            "pool must not exceed its cap (was {before}, now {})",
            pool.bytes
        );

        // A request larger than anything held returns None, so the caller
        // allocates rather than receiving a buffer it would overrun.
        assert!(
            pool.take(KvDtype::F32, 1_000_000).is_none(),
            "no buffer is big enough"
        );
        // Dtypes are separate allocations and must not cross.
        assert!(
            pool.take(KvDtype::F16, 1).is_none(),
            "an f32 buffer is not an f16 buffer"
        );
        assert!(
            pool.take(KvDtype::F32, 1).is_some(),
            "the f32 buffer is still there"
        );
    }

    /// Largest-fit, not best-fit. The first `reserve_for` on a virgin buffer asks
    /// for one row, and best-fit would answer with the smallest scrap — leaving
    /// the sequence to climb exactly the growth ladder the pool exists to skip.
    #[test]
    fn kv_pool_hands_back_the_largest_buffer_not_the_smallest_that_fits() -> Result<(), &'static str>
    {
        // Built by hand for the same reason as the cap test above: `push` would
        // consult the global pool and hand back an allocation of its choosing.
        let mut pool = KvPool::new(1 << 20);
        let small = KvBuf::F32(Vec::with_capacity(4));
        let large = KvBuf::F32(Vec::with_capacity(4096));
        let large_cap = match &large {
            KvBuf::F32(v) => v.capacity(),
            KvBuf::F16(v) => v.capacity(),
            KvBuf::F8(v) => v.capacity(),
        };
        pool.give(small);
        pool.give(large);
        let got = pool
            .take(KvDtype::F32, 1)
            .ok_or("something fits a one-element request")?;
        let got_cap = match &got {
            KvBuf::F32(v) => v.capacity(),
            KvBuf::F16(v) => v.capacity(),
            KvBuf::F8(v) => v.capacity(),
        };
        assert_eq!(
            got_cap, large_cap,
            "a one-row request must still get the big allocation"
        );
        Ok(())
    }

    #[test]
    fn kv_growth_overshoot_is_bounded_by_a_block_not_by_the_sequence() {
        // `Vec` doubles, so a cache grown one position at a time can hold ~2× the
        // capacity it uses — at GLM-5.2's 175.5 KiB/token that is ~23 GB of KV
        // in a 32×4k batch sitting in ~46 GB of allocation. The fix has to hold
        // at *both* ends: short sequences must not pay a fixed block, and long
        // ones must not pay a proportional one.
        let (kvl, qkr) = (8usize, 4usize);
        let (lc, rc) = (vec![0.5f32; kvl], vec![0.25f32; qkr]);

        // Short: still doubling, so the slack stays proportional and small in
        // absolute terms — no fixed KV_GROW_ROWS block charged to a 10-token
        // sequence.
        let mut short = LayerKv::new(kvl, qkr);
        for p in 0..10 {
            assert!(short.append(p, &lc, &rc).is_ok());
        }
        assert!(
            short.slack_rows() < KV_GROW_ROWS,
            "a 10-row cache must not reserve a whole block"
        );

        // Long: past the block size the slack stops tracking the length.
        let mut long = LayerKv::new(kvl, qkr);
        let n = KV_GROW_ROWS * 4;
        for p in 0..n {
            assert!(long.append(p, &lc, &rc).is_ok());
        }
        assert_eq!(long.len(), n);
        assert!(
            long.slack_rows() <= KV_GROW_ROWS,
            "slack {} exceeds one block at {n} rows — growth is still proportional",
            long.slack_rows()
        );
        // …and that is a real saving, not a restatement: doubling would leave
        // up to `n` rows of slack, which this is far below.
        assert!(
            long.slack_rows() * 4 < n,
            "capping the growth must actually cap it"
        );

        // Rows are unharmed by the reservation strategy.
        let span = long.lc_span(n);
        assert_eq!(span.rows(kvl), n);
        for t in [0usize, 1, KV_GROW_ROWS, n - 1] {
            assert_eq!(
                span.dot_row(t, kvl, &vec![1.0f32; kvl]),
                0.5 * kvl as f32,
                "row {t}"
            );
        }
    }

    #[test]
    fn a_shared_prefix_produces_the_same_bits_as_a_private_copy(
    ) -> Result<(), peregrine_core::Error> {
        // Prefix sharing's whole claim: `clone_prefix` hands out a refcounted
        // view instead of the deep copy every admission used to pay (~350 MB for
        // a 2 k-token system prompt at GLM-5.2's 175.5 KiB/token), and nothing
        // downstream can tell. Both cores are checked — the dense one because
        // its `kv_b` reconstruction now runs once per run and concatenates, the
        // absorb one because it reads every row through the span.
        let c = cfg()?;
        let w = make_weights(&c, 23);
        let hidden = c.hidden as usize;
        let (n, m) = (5usize, 3usize); // shared prefix, then this sequence's own tail
        let mut r = Lcg(0xC0FFEE);
        let x: Vec<f32> = (0..(n + m) * hidden).map(|_| r.f()).collect();

        for dense in [true, false] {
            // Private: one cache owning every position, as before this change.
            let mut owned = new_cache(&c);
            attend_either(dense, &w.view(), &x[..n * hidden], n, 0, &mut owned, &c)?;
            let want = attend_either(dense, &w.view(), &x[n * hidden..], m, n, &mut owned, &c)?;

            // Shared: freeze the prefix, then continue into a private tail.
            let mut src = new_cache(&c);
            attend_either(dense, &w.view(), &x[..n * hidden], n, 0, &mut src, &c)?;
            let mut shared = src.clone_prefix(n);
            assert!(
                shared.shared_id().is_some(),
                "clone_prefix must freeze into a shared prefix"
            );
            assert_eq!(
                shared.owned_bytes(),
                0,
                "a freshly seeded cache owns no rows of its own"
            );
            assert_eq!(shared.len(), n);
            let got = attend_either(dense, &w.view(), &x[n * hidden..], m, n, &mut shared, &c)?;

            assert_eq!(shared.len(), n + m);
            assert!(
                shared.owned_bytes() > 0,
                "the tail must be private, not written into the prefix"
            );
            for (k, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dense={dense}, output {k}: sharing moved a bit"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cloning_an_already_frozen_prefix_is_a_refcount_bump() -> Result<(), peregrine_core::Error> {
        // The steady state that makes 3a worth anything: the prefix cache's
        // entries are themselves `clone_prefix` results, so every admission
        // matching one takes the shared path. Identical allocation identity is
        // the direct evidence that nothing was copied.
        let c = cfg()?;
        let w = make_weights(&c, 29);
        let hidden = c.hidden as usize;
        let n = 6usize;
        let mut r = Lcg(0x51A7ED);
        let x: Vec<f32> = (0..n * hidden).map(|_| r.f()).collect();
        let mut src = new_cache(&c);
        mla_attention_absorb(&w.view(), &x, n, 0, &mut src, &c)?;

        let entry = src.clone_prefix(n); // the one copy: freezes the prefix
        assert!(
            src.shared_id().is_none(),
            "the source owned its rows privately"
        );
        let full = entry.clone_prefix(n);
        let partial = entry.clone_prefix(n - 2); // a shallower match reuses the same buffer
        assert_eq!(
            entry.shared_id(),
            full.shared_id(),
            "a full re-clone must not copy"
        );
        assert_eq!(
            entry.shared_id(),
            partial.shared_id(),
            "a shallower match must not copy either"
        );
        assert_eq!(partial.len(), n - 2);
        assert_eq!(partial.owned_bytes(), 0);
        // The shallower view charges its own logical size but shares the whole
        // allocation — the distinction `resident_kv` budgets on.
        assert!(
            partial.bytes() < entry.bytes(),
            "a shallower view is logically smaller"
        );
        assert_eq!(
            partial.shared_bytes(),
            entry.shared_bytes(),
            "…but the allocation is the same one"
        );

        // Rows read through the shallower view are the same rows.
        let kvl = c.kv_lora as usize;
        assert_eq!(
            span_rows(partial.lc_span(n - 2), n - 2, kvl),
            span_rows(entry.lc_span(n), n - 2, kvl),
            "the shallower view must read the same rows"
        );
        Ok(())
    }

    #[test]
    fn rewinding_into_a_shared_prefix_leaves_other_holders_intact(
    ) -> Result<(), peregrine_core::Error> {
        // Speculative decode rewinds the cache on a rejected draft, and the
        // rewind can land *inside* a prefix other sequences are still reading.
        // It must narrow this cache's view, never the shared buffer — truncating
        // the buffer would silently shorten every concurrent sequence seeded
        // from it, which is corruption no test downstream would catch.
        let c = cfg()?;
        let w = make_weights(&c, 31);
        let (hidden, kvl) = (c.hidden as usize, c.kv_lora as usize);
        let n = 6usize;
        let mut r = Lcg(0x2E17);
        let x: Vec<f32> = (0..n * hidden).map(|_| r.f()).collect();
        let mut src = new_cache(&c);
        mla_attention_absorb(&w.view(), &x, n, 0, &mut src, &c)?;

        let entry = src.clone_prefix(n);
        let mut a = entry.clone_prefix(n);
        let b = entry.clone_prefix(n);
        a.truncate(n - 3);
        assert_eq!(a.len(), n - 3);
        assert_eq!(
            b.len(),
            n,
            "the other holder must be untouched by a's rewind"
        );
        assert_eq!(
            span_rows(b.lc_span(n), n, kvl),
            span_rows(entry.lc_span(n), n, kvl),
            "the untouched holder"
        );
        assert_eq!(
            span_rows(a.lc_span(n - 3), n - 3, kvl),
            span_rows(entry.lc_span(n), n - 3, kvl),
            "surviving rows"
        );
        // The rewound cache still accepts the replacement tokens, in order.
        mla_attention_absorb(&w.view(), &x[..2 * hidden], 2, n - 3, &mut a, &c)?;
        assert_eq!(a.len(), n - 1);
        assert_eq!(b.len(), n, "…and appending to a still does not touch b");
        Ok(())
    }

    #[test]
    fn many_rows_on_one_cache_match_a_sequential_prefill() -> Result<(), peregrine_core::Error> {
        // The signature both the prefill/decode fusion and speculative decode
        // were blocked on: several rows of one sequence in a single batched
        // call. A prefill chunk is exactly that, and so is a γ+1 draft.
        //
        // The property is not "close" — a chunk of N rows must produce the same
        // bits as feeding those N positions through the single-sequence path,
        // because each row still attends only what precedes it. If it does not,
        // fusing prefill into the decode batch changes served output.
        let c = cfg()?;
        let w = make_weights(&c, 53);
        let hidden = c.hidden as usize;
        let n = 5usize;
        let mut r = Lcg(0xF05ED);
        let x: Vec<f32> = (0..n * hidden).map(|_| r.f()).collect();

        for absorb in [false, true] {
            // Reference: one sequence, one call, the single-sequence core.
            let mut refc = new_cache(&c);
            let want = attend_either(!absorb, &w.view(), &x, n, 0, &mut refc, &c)?;

            // Same n positions as n rows of one owner through the batched entry.
            let mut got_kv = new_cache(&c);
            let pos_of: Vec<usize> = (0..n).collect();
            let owner = vec![0usize; n];
            let mut refs: Vec<&mut LayerKv> = vec![&mut got_kv];
            let got = mla_attention_rows(
                &w.view(),
                &x,
                RowLayout::rows(&pos_of, &owner),
                &mut refs,
                &c,
                None,
                absorb,
            )?;

            assert_eq!(got.len(), want.len());
            for (k, (p, q)) in want.iter().zip(&got).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    q.to_bits(),
                    "absorb={absorb}, output {k}: a chunk is not its sequence"
                );
            }
            assert_eq!(got_kv.len(), n, "every row's latent is cached, once");
        }
        Ok(())
    }

    #[test]
    fn rows_of_different_sequences_do_not_see_each_other() -> Result<(), peregrine_core::Error> {
        // Mixed ownership is the fusion's real shape: a prefill chunk for one
        // sequence riding in the same call as another sequence's decode token.
        // Row `r` must attend `owner[r]`'s history and nothing else — a leak
        // here is silent, and would look like a plausible answer.
        let c = cfg()?;
        let w = make_weights(&c, 59);
        let hidden = c.hidden as usize;
        let mut r = Lcg(0x0FFE7);
        // seq A: three fresh positions (a prefill chunk). seq B: one decode
        // token at position 2, on a cache already holding two.
        let xa: Vec<f32> = (0..3 * hidden).map(|_| r.f()).collect();
        let xb_pre: Vec<f32> = (0..2 * hidden).map(|_| r.f()).collect();
        let xb: Vec<f32> = (0..hidden).map(|_| r.f()).collect();

        for absorb in [false, true] {
            let dense = !absorb;
            // References, each sequence entirely on its own.
            let mut ra = new_cache(&c);
            let want_a = attend_either(dense, &w.view(), &xa, 3, 0, &mut ra, &c)?;
            let mut rb = new_cache(&c);
            attend_either(dense, &w.view(), &xb_pre, 2, 0, &mut rb, &c)?;
            let want_b = attend_either(dense, &w.view(), &xb, 1, 2, &mut rb, &c)?;

            // Fused: A's three rows and B's one, in one call.
            let mut ka = new_cache(&c);
            let mut kb = new_cache(&c);
            attend_either(dense, &w.view(), &xb_pre, 2, 0, &mut kb, &c)?;
            let mut fused = xa.clone();
            fused.extend_from_slice(&xb);
            let pos_of = [0usize, 1, 2, 2];
            let owner = [0usize, 0, 0, 1];
            let mut refs: Vec<&mut LayerKv> = vec![&mut ka, &mut kb];
            let got = mla_attention_rows(
                &w.view(),
                &fused,
                RowLayout::rows(&pos_of, &owner),
                &mut refs,
                &c,
                None,
                absorb,
            )?;

            for (k, (p, q)) in want_a.iter().zip(&got[..3 * hidden]).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    q.to_bits(),
                    "absorb={absorb}, seq A output {k}"
                );
            }
            for (k, (p, q)) in want_b.iter().zip(&got[3 * hidden..]).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    q.to_bits(),
                    "absorb={absorb}, seq B output {k}"
                );
            }
            assert_eq!(
                (ka.len(), kb.len()),
                (3, 3),
                "each cache advanced by its own rows only"
            );
        }
        Ok(())
    }

    #[test]
    fn attend_absorb_parallel_matches_serial() -> Result<(), peregrine_core::Error> {
        // attend_absorb_batched runs rows on the pool above its gate; the parallel
        // and forced-serial branches must be bit-identical (rows are independent).
        // Synthetic q + per-row KV caches suffice — the arithmetic is the same.
        let c = cfg()?;
        let w = make_weights(&c, 9);
        let (h_n, qh, kvl, qkr) = (
            c.n_heads as usize,
            c.qk_head as usize,
            c.kv_lora as usize,
            c.qk_rope as usize,
        );
        let s_n = 8usize;
        let lens = [1usize, 2, 3, 1, 4, 2, 5, 3]; // varied causal lengths per row
        let mut r = Lcg(0x5eed);
        let q: Vec<f32> = (0..s_n * h_n * qh).map(|_| r.f()).collect();
        let lcs: Vec<Vec<f32>> = (0..s_n)
            .map(|s| (0..lens[s] * kvl).map(|_| r.f()).collect())
            .collect();
        let rcs: Vec<Vec<f32>> = (0..s_n)
            .map(|s| (0..lens[s] * qkr).map(|_| r.f()).collect())
            .collect();
        let rows: Vec<RowAttn> = (0..s_n)
            .map(|s| RowAttn {
                len: lens[s],
                lc: KvSpan::contiguous(&lcs[s]),
                rc: KvSpan::contiguous(&rcs[s]),
            })
            .collect();

        let par = attend_absorb_batched(&w.view(), &q, &rows, &c, 2, None); // parallel (s_n >= 2)
        let ser = attend_absorb_batched(&w.view(), &q, &rows, &c, usize::MAX, None); // forced serial
        assert!(
            par.iter()
                .zip(&ser)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "attend_absorb must be bit-identical parallel vs serial"
        );
        Ok(())
    }

    // --- GQA (Track C) ---

    fn gqa_cfg() -> Result<Cfg, peregrine_core::Error> {
        Cfg::from_json(&serde_json::json!({
            "model_type": "qwen3", "vocab_size": 32, "hidden_size": 16,
            "intermediate_size": 8, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
            "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "eos_token_id": 0
        }))
    }

    struct GqaW {
        wq: QtWeight,
        wk: QtWeight,
        wv: QtWeight,
        o: QtWeight,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        gated: bool,
    }
    impl GqaW {
        fn view(&self) -> GqaWeights<'_> {
            GqaWeights {
                wq: &self.wq,
                wk: &self.wk,
                wv: &self.wv,
                o: &self.o,
                q_norm: &self.q_norm,
                k_norm: &self.k_norm,
                gated: self.gated,
            }
        }
    }

    fn make_gqa_weights(c: &Cfg, seed: u64, gated: bool, zero_gate: bool) -> GqaW {
        let mut r = Lcg(seed);
        let (hidden, nh, nkv, hd) = (
            c.hidden as usize,
            c.n_heads as usize,
            c.n_kv_heads as usize,
            c.head_dim as usize,
        );
        let w = |r: &mut Lcg, n: usize| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
        let q_half = w(&mut r, nh * hd * hidden);
        let wq = if gated {
            // Per-head interleaved layout (the verbatim-verified HF one): each
            // head contributes hd query rows then hd gate rows.
            let gate_rows = if zero_gate {
                vec![0.0; nh * hd * hidden]
            } else {
                w(&mut r, nh * hd * hidden)
            };
            let mut full = Vec::with_capacity(2 * nh * hd * hidden);
            for h in 0..nh {
                full.extend_from_slice(&q_half[h * hd * hidden..(h + 1) * hd * hidden]);
                full.extend_from_slice(&gate_rows[h * hd * hidden..(h + 1) * hd * hidden]);
            }
            quant_i4(&full, 2 * nh * hd, hidden)
        } else {
            quant_i4(&q_half, nh * hd, hidden)
        };
        GqaW {
            wq,
            wk: quant_i4(&w(&mut r, nkv * hd * hidden), nkv * hd, hidden),
            wv: quant_i4(&w(&mut r, nkv * hd * hidden), nkv * hd, hidden),
            o: quant_i4(&w(&mut r, hidden * nh * hd), hidden, nh * hd),
            q_norm: (0..hd).map(|_| 0.5 + r.f() * 0.1).collect(),
            k_norm: (0..hd).map(|_| 0.5 + r.f() * 0.1).collect(),
            gated,
        }
    }

    #[test]
    fn gqa_prefill_matches_stepwise_decode() -> Result<(), peregrine_core::Error> {
        // The strongest self-consistency check available without a reference
        // implementation: one 5-position prefill call and five 1-position
        // decode calls must produce bit-identical outputs and caches.
        let c = gqa_cfg()?;
        let w = make_gqa_weights(&c, 11, false, false);
        let d = c.hidden as usize;
        let mut r = Lcg(99);
        let x: Vec<f32> = (0..5 * d).map(|_| r.f()).collect();

        let mut cache_a = LayerKv::new(c.kv_row_a() as usize, c.kv_row_b() as usize);
        let all = gqa_attention(&w.view(), &x, 5, 0, &mut cache_a, &c)?;

        let mut cache_b = LayerKv::new(c.kv_row_a() as usize, c.kv_row_b() as usize);
        let mut step = Vec::new();
        for s in 0..5 {
            step.extend(gqa_attention(
                &w.view(),
                &x[s * d..(s + 1) * d],
                1,
                s,
                &mut cache_b,
                &c,
            )?);
        }
        assert_eq!(all.len(), step.len());
        assert!(
            all.iter()
                .zip(&step)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "prefill and stepwise decode must be bit-identical"
        );
        assert_eq!(cache_a.len(), cache_b.len());
        Ok(())
    }

    #[test]
    fn gqa_zero_gate_halves_the_output_exactly() -> Result<(), peregrine_core::Error> {
        // attn_output_gate with all-zero gate rows multiplies the attention
        // output by sigmoid(0) = 0.5 before the (linear) o projection, so the
        // final output is exactly half the ungated one — halving is a power-of-2
        // scale and commutes with every f32 rounding step.
        let c = gqa_cfg()?;
        let plain = make_gqa_weights(&c, 21, false, false);
        let gated = GqaW {
            gated: true,
            ..make_gqa_weights(&c, 21, true, true)
        };
        let d = c.hidden as usize;
        let mut r = Lcg(7);
        let x: Vec<f32> = (0..3 * d).map(|_| r.f()).collect();
        let mut ca = LayerKv::new(c.kv_row_a() as usize, c.kv_row_b() as usize);
        let mut cb = LayerKv::new(c.kv_row_a() as usize, c.kv_row_b() as usize);
        let base = gqa_attention(&plain.view(), &x, 3, 0, &mut ca, &c)?;
        let half = gqa_attention(&gated.view(), &x, 3, 0, &mut cb, &c)?;
        assert!(
            base.iter()
                .zip(&half)
                .all(|(b, h)| (b * 0.5).to_bits() == h.to_bits()),
            "a zero gate must scale the output by exactly 0.5"
        );
        Ok(())
    }

    #[test]
    fn gqa_partial_rotary_only_touches_the_rotary_span() -> Result<(), peregrine_core::Error> {
        // Under HybridGdn geometry (partial_rotary 0.5 here) the same weights
        // must attend identically at position 0 regardless of the span (no
        // rotation happens at pos 0), and differently at later positions.
        let c_full = gqa_cfg()?;
        let mut j = serde_json::json!({
            "model_type": "qwen3_5",
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 8,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 4,
            "layer_types": ["full_attention", "full_attention"],
            "linear_num_key_heads": 1, "linear_num_value_heads": 1,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4, "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "eos_token_id": 0
        });
        // validate_hybrid skips linear checks when no layer is linear
        j["attn_output_gate"] = serde_json::json!(false);
        let c_part = Cfg::from_json(&j)?;
        assert_eq!(c_part.qk_rope, 2, "half of head_dim 4");
        let w = make_gqa_weights(&c_full, 31, false, false);
        let d = c_full.hidden as usize;
        let mut r = Lcg(3);
        let x: Vec<f32> = (0..2 * d).map(|_| r.f()).collect();
        let mut ca = LayerKv::new(c_full.kv_row_a() as usize, c_full.kv_row_b() as usize);
        let mut cb = LayerKv::new(c_part.kv_row_a() as usize, c_part.kv_row_b() as usize);
        let full = gqa_attention(&w.view(), &x, 2, 0, &mut ca, &c_full)?;
        let part = gqa_attention(&w.view(), &x, 2, 0, &mut cb, &c_part)?;
        let row0_same = full[..d]
            .iter()
            .zip(&part[..d])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            row0_same,
            "position 0 rotates nothing, so the spans cannot differ there"
        );
        let row1_differs = full[d..]
            .iter()
            .zip(&part[d..])
            .any(|(a, b)| a.to_bits() != b.to_bits());
        assert!(row1_differs, "position 1 must feel the span difference");
        Ok(())
    }
}
