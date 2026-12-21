//! Tolerance-keyed state fingerprints — the identity half of token-equivalence
//! memoization (Q4).
//!
//! The idea being served: if two hidden states are close enough, the expert
//! computation for one might be reusable for the other, turning an ~18.9 MB
//! read plus a matmul into a cache lookup. That is *computation* memoization,
//! not token caching.
//!
//! # The defect this module exists to avoid
//!
//! The obvious implementation hashes the state, then accepts any cached entry
//! **within `eps`** of the query. That is not a key. It memoizes on a *range*,
//! and ranges overlap: two lookups can both "hit" entries computed under
//! different tolerances, and no later reader can say which computation
//! answered. The failure is silent and it compounds — a reused result becomes
//! the input to the next reuse.
//!
//! So the tolerance is part of the **identity**, not a post-hoc acceptance
//! test: [`fingerprint`] hashes the quantized vector *and* the band together.
//! Two keys built under different bands can never collide, by construction.
//!
//! # The guarantee, and its exact shape
//!
//! Quantizing coordinate-wise onto a grid of width `band` gives a **provable
//! one-sided bound**:
//!
//! > If two states produce the same [`StateKey`], they differ by at most
//! > `band` in every coordinate (`L∞ ≤ band`).
//!
//! because `round(a/band) == round(b/band)` implies `|a − b| ≤ band`. That is
//! the direction that matters: a hit can never mean "arbitrarily far apart".
//!
//! The converse does **not** hold, and saying so is the point. Two states
//! closer than `band` can still straddle a grid boundary and get different
//! keys — a *miss* where a reuse was legitimate. This scheme is therefore
//! **conservative**: it loses opportunities, it does not invent equivalences.
//! For a correctness-sensitive cache that is the only acceptable direction to
//! be wrong in.
//!
//! # What this still does not prove
//!
//! The cache below ([`ExpertMemo`]) is the memoization the key was waiting
//! for, wired into the resident expert path in `mlp.rs` behind
//! `COLI_STATEFP_MEMO` (default off). It makes **no correctness-neutrality
//! claim**: an `L∞` bound on the hidden state does not in general imply a
//! usable bound on the expert output through a gated SwiGLU and a router.
//! The reuse is therefore experimental, off by default, and gated by
//! measurement: the synthetic flip rate on the tiny testkit model is pinned
//! in `mlp.rs` (`statefp_memo_flip_rate_on_tiny_model_is_bounded`), and that
//! number — on synthetic weights, not a real checkpoint — is the whole
//! evidence base. A real-checkpoint flip-rate run is still owed before this
//! is enabled anywhere by default.

/// A state fingerprint that carries its own tolerance.
///
/// `band_bits` is the raw bit pattern of the band, so two keys built under
/// different tolerances differ even when their quantized vectors coincide —
/// which is the whole reason the band is in here rather than in the lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StateKey {
    /// Hash of the quantized coordinates.
    pub digest: u64,
    /// Bit pattern of the band this key was built under.
    pub band_bits: u32,
    /// Vector length, so states of different widths cannot collide.
    pub len: u32,
}

impl StateKey {
    /// The band this key was built under.
    pub fn band(&self) -> f32 {
        f32::from_bits(self.band_bits)
    }

    /// Whether two keys were built under the same tolerance. A `false` here
    /// means the two are not comparable at all — not that the states differ.
    pub fn same_band(&self, other: &StateKey) -> bool {
        self.band_bits == other.band_bits
    }
}

/// Sentinel used for any coordinate that is not finite.
///
/// A NaN cannot be quantized onto a grid, and mapping it to 0 would make every
/// NaN-bearing state collide with a legitimate zero. It gets its own reserved
/// cell so such states collide only with each other — which in practice means a
/// broken forward memoizes against other broken forwards and never against a
/// good one.
const NONFINITE_CELL: i64 = i64::MIN;

/// Fingerprint `h` at tolerance `band`.
///
/// Returns `None` for a non-positive or non-finite band: a zero band would
/// divide by zero and a negative one would invert the grid, and both would
/// produce a key that looks valid. Refusing is the only safe answer, because
/// the caller's next move is to trust the key.
pub fn fingerprint(h: &[f32], band: f32) -> Option<StateKey> {
    if !band.is_finite() || band <= 0.0 {
        return None;
    }
    // FNV-1a over the quantized cells. An identity hash, not cryptography:
    // the adversary here is accidental collision, not a forger.
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: i64| {
        for b in v.to_le_bytes() {
            digest ^= u64::from(b);
            digest = digest.wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    for &x in h {
        let cell = if x.is_finite() {
            // `round` (half away from zero) rather than `floor`: floor makes
            // the bound one-sided (`0 <= a-b < band` only when both are in the
            // same cell), while rounding keeps `|a-b| <= band` symmetric.
            let q = (f64::from(x) / f64::from(band)).round();
            // Clamp rather than wrap: a coordinate large enough to overflow i64
            // at this band is pathological, and wrapping would alias it onto a
            // small cell — a false equivalence, the one outcome forbidden here.
            if q >= i64::MAX as f64 {
                i64::MAX
            } else if q <= (i64::MIN + 1) as f64 {
                i64::MIN + 1
            } else {
                q as i64
            }
        } else {
            NONFINITE_CELL
        };
        mix(cell);
    }
    // Fold the band and the length into the digest as well as carrying them in
    // the struct, so even a caller that compares only `digest` cannot cross
    // bands.
    mix(i64::from(band.to_bits()));
    mix(h.len() as i64);
    Some(StateKey {
        digest,
        band_bits: band.to_bits(),
        len: h.len() as u32,
    })
}

/// Largest coordinate-wise difference between two equal-length vectors.
///
/// The quantity the key's guarantee is stated in. Returns `None` on a length
/// mismatch rather than comparing a prefix, which would report a bound that
/// was never checked.
pub fn linf(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b)
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())),
    )
}

/// Whether every coordinate of `h` is finite.
///
/// The cache honors the non-finite cell convention in the strongest form:
/// a row containing any non-finite coordinate is never looked up and never
/// stored (counted as a bypass instead). [`fingerprint`] would give such a
/// row a reserved cell, but serving a stored output for a broken forward —
/// even against another broken forward — could poison a row whose other
/// coordinates were perfectly good. Bypass is the only safe answer.
pub fn row_is_finite(h: &[f32]) -> bool {
    h.iter().all(|x| x.is_finite())
}

/// Largest band the memo will accept.
///
/// The resident MoE input in this codebase is post-rmsnorm hidden state
/// (`nrm2` at the `moe_forward` call site), whose coordinates are O(1) by
/// construction. A band wider than the typical coordinate magnitude makes
/// the digest carry almost no information — nearly every row lands in the
/// same few cells — so the equivalence classes stop meaning "nearby
/// states" and start meaning "everything". That is refused rather than
/// trusted, for the same reason [`fingerprint`] refuses a non-positive
/// band: the caller's next move is to trust the key. Raising this cap
/// needs a measured flip rate at the higher band on a real checkpoint,
/// not a bigger number in an env var.
pub const MAX_STATEFP_BAND: f32 = 1.0;

/// Default band when `COLI_STATEFP_MEMO=1` sets no explicit band. Tuned on
/// the synthetic tiny model only; see the flip-rate pin in `mlp.rs`.
pub const DEFAULT_STATEFP_BAND: f32 = 0.25;

/// Default cache budget in charged bytes (64 MiB). At a real hidden width
/// of 6144 a stored row charges ~24 KiB of data plus overhead, so this
/// holds on the order of a few thousand expert-output rows.
pub const DEFAULT_MEMO_MAX_BYTES: usize = 64 << 20;

/// Default entry-count cap, charged alongside the byte budget so a cache
/// of very narrow rows cannot grow unboundedly in count.
pub const DEFAULT_MEMO_MAX_ENTRIES: usize = 1 << 15;

/// Per-entry accounting charge beyond the row data itself: the key, the
/// `Vec` header and allocation slack, rounded up. This is a budget charge,
/// not a claim about the allocator's exact bookkeeping.
const ENTRY_CHARGE_OVERHEAD: usize = 64;

/// Validated memoization configuration: tolerance plus both budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoConfig {
    pub band: f32,
    pub max_bytes: usize,
    pub max_entries: usize,
}

impl MemoConfig {
    /// Build a validated config, or `None` for any unusable field: a
    /// non-finite/non-positive/absurd band (see [`MAX_STATEFP_BAND`]), or a
    /// zero byte/entry budget (a zero budget would look enabled while
    /// storing nothing — a silent no-op, which is how a knob like this
    /// produces a vacuous measurement).
    pub fn new(band: f32, max_bytes: usize, max_entries: usize) -> Option<MemoConfig> {
        if !band.is_finite() || band <= 0.0 || band > MAX_STATEFP_BAND {
            return None;
        }
        if max_bytes == 0 || max_entries == 0 {
            return None;
        }
        Some(MemoConfig {
            band,
            max_bytes,
            max_entries,
        })
    }

    /// The `COLI_STATEFP_MEMO=1` defaults.
    pub fn defaults() -> MemoConfig {
        MemoConfig {
            band: DEFAULT_STATEFP_BAND,
            max_bytes: DEFAULT_MEMO_MAX_BYTES,
            max_entries: DEFAULT_MEMO_MAX_ENTRIES,
        }
    }
}

/// Cache key for one expert-output row: the tolerance-keyed state
/// fingerprint, the expert's index within its layer, and a digest of the
/// expert's actual weights (plus its SwiGLU clamp).
///
/// **Why there is no layer field, and what stands in for it.** The wired
/// call site is `mlp::moe_forward`, whose signature carries the experts
/// slice but no layer index — and widening that signature is a change to
/// callers this module does not own. The weight digest is strictly more
/// specific than `(layer, expert)`: two experts in different layers have
/// different packed weights, so their digests differ, while the same
/// `(layer, expert)` reloaded from a different container also differs.
/// The price is hashing the packed payloads once per used expert per
/// call — the honest cost of a sound identity at this seam; precomputing
/// digests at load time is the follow-up a production version would take
/// (it needs the loader, which is not this change).
///
/// **Why there is no position.** `Mlp::swiglu` is row-independent: each
/// output row is a function of that input row and the weights alone
/// (pinned bit-exactly by `moe_forward_parallel_matches_serial` and
/// `dense_mlp_is_swiglu` in `mlp.rs`). The router weight is applied by the
/// scatter *after* the expert compute, and attention/position are already
/// encoded in the hidden row the expert receives. So the same hidden row
/// at two positions through the same expert is the same computation, and
/// position in the key would only split legitimate reuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MemoKey {
    pub state: StateKey,
    pub expert: u32,
    pub weight_digest: u64,
}

/// Digest of an expert's weights for [`MemoKey`]: every packed byte and
/// scale of each projection, plus the SwiGLU clamp bits (two experts with
/// identical weights and different clamps compute different functions).
///
/// Mixing is over 8-byte chunks with an FNV-style multiply-xor. Like
/// [`fingerprint`]'s digest this is an identity hash against accidental
/// collision, not a cryptographic commitment.
pub fn weight_digest(limit_bits: u32, parts: &[(&[u8], &[f32])]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(PRIME);
        h ^= h >> 29;
    };
    mix(u64::from(limit_bits));
    mix(parts.len() as u64);
    for &(packed, scales) in parts {
        mix(packed.len() as u64);
        mix(scales.len() as u64);
        for chunk in packed.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            mix(u64::from_le_bytes(buf));
        }
        for chunk in scales.chunks(2) {
            let lo = u64::from(chunk[0].to_bits());
            let hi = if chunk.len() > 1 {
                u64::from(chunk[1].to_bits())
            } else {
                0
            };
            mix(lo | (hi << 32));
        }
    }
    h
}

/// Counters for one cache. `hits`/`misses` count row lookups that reached
/// the cache; non-finite rows bypass it entirely (see [`row_is_finite`])
/// and are counted separately so a bypass cannot read as a miss.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub bypass_nonfinite: u64,
    pub refused_oversize: u64,
    pub entries: usize,
    pub bytes: usize,
}

/// Bounded expert-output memo: charged-byte and entry budgets, FIFO
/// eviction.
///
/// Eviction is first-in-first-out by insertion order — deliberately not
/// LRU. A hit does not refresh an entry's position, which keeps eviction
/// a pure function of the insert sequence (and of no hash iteration
/// order): the same inserts in the same order always evict the same
/// entries, on every run and every platform. LRU would store reuse
/// slightly better and be harder to reason about; for a measured
/// prototype, deterministic-and-simple wins.
#[derive(Debug)]
pub struct ExpertMemo {
    cfg: MemoConfig,
    map: std::collections::HashMap<MemoKey, (Vec<f32>, usize)>,
    order: std::collections::VecDeque<MemoKey>,
    bytes: usize,
    stats: MemoStats,
}

fn entry_charge(row_len: usize) -> usize {
    row_len * size_of::<f32>() + ENTRY_CHARGE_OVERHEAD
}

impl ExpertMemo {
    pub fn new(cfg: MemoConfig) -> ExpertMemo {
        ExpertMemo {
            cfg,
            map: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            stats: MemoStats::default(),
        }
    }

    pub fn config(&self) -> MemoConfig {
        self.cfg
    }

    pub fn stats(&self) -> MemoStats {
        let mut s = self.stats;
        s.entries = self.map.len();
        s.bytes = self.bytes;
        s
    }

    /// Look up a cached output row. Counts a hit or a miss; the caller
    /// must have refused non-finite rows before calling (see
    /// [`row_is_finite`]).
    pub fn lookup(&mut self, key: &MemoKey) -> Option<Vec<f32>> {
        match self.map.get(key) {
            Some((row, _)) => {
                self.stats.hits += 1;
                Some(row.clone())
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Count a row that bypassed the cache because it (or its output)
    /// was non-finite.
    pub fn note_nonfinite_bypass(&mut self) {
        self.stats.bypass_nonfinite += 1;
    }

    /// Store an output row, evicting oldest-first until both budgets
    /// hold. Returns `false` — storing nothing — when the entry alone
    /// exceeds the byte budget: admitting it would evict everything else
    /// and still break the budget.
    pub fn insert(&mut self, key: MemoKey, row: Vec<f32>) -> bool {
        let charge = entry_charge(row.len());
        if charge > self.cfg.max_bytes {
            self.stats.refused_oversize += 1;
            return false;
        }
        if let Some((old, old_charge)) = self.map.insert(key, (row, charge)) {
            self.bytes = self.bytes.saturating_sub(old_charge) + charge;
            drop(old);
        } else {
            self.bytes += charge;
            self.order.push_back(key);
        }
        self.stats.inserts += 1;
        while self.bytes > self.cfg.max_bytes || self.map.len() > self.cfg.max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old_charge)) = self.map.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(old_charge);
                self.stats.evictions += 1;
            }
        }
        true
    }
}

/// Parse the memo env vars. Pure, so the semantics are unit-testable
/// without mutating process env:
///
/// - `COLI_STATEFP_MEMO` unset, `0`, `false` or `off` → disabled.
/// - `1`, `true` or `on` → enabled.
/// - Anything else → disabled (an unrecognized value must not enable a
///   knob that changes token values).
/// - `COLI_STATEFP_MEMO_BAND` / `COLI_STATEFP_MEMO_BYTES`, when set, must
///   parse and validate — a present-but-invalid override disables the
///   memo rather than silently substituting a band the operator did not
///   ask for.
pub fn parse_memo_config(
    memo: Option<&str>,
    band: Option<&str>,
    bytes: Option<&str>,
) -> Option<MemoConfig> {
    let v = memo?;
    let on = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on");
    if !on {
        return None;
    }
    let mut cfg = MemoConfig::defaults();
    if let Some(b) = band {
        cfg.band = b.trim().parse::<f32>().ok()?;
    }
    if let Some(n) = bytes {
        cfg.max_bytes = n.trim().parse::<usize>().ok()?;
    }
    MemoConfig::new(cfg.band, cfg.max_bytes, cfg.max_entries)
}

/// The env-configured memo config, latched on first read — the same
/// `OnceLock` pattern as the router knobs (`COLI_ROUTE_MIN_SHARE` &c.), so
/// the env is consulted once per process. The flip-rate harness runs each
/// arm in its own process precisely because of this; in-process tests use
/// [`set_memo_override`] instead.
fn env_memo_config() -> Option<MemoConfig> {
    static V: std::sync::OnceLock<Option<MemoConfig>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        parse_memo_config(
            std::env::var("COLI_STATEFP_MEMO").ok().as_deref(),
            std::env::var("COLI_STATEFP_MEMO_BAND").ok().as_deref(),
            std::env::var("COLI_STATEFP_MEMO_BYTES").ok().as_deref(),
        )
    })
}

thread_local! {
    /// Explicit per-thread override, ahead of the env latch. `None` (the
    /// outer cell) means "no override"; `Some(None)` forces the memo off
    /// on this thread; `Some(Some(cfg))` forces it on with `cfg`. This is
    /// a programmatic API for embedders and tests that cannot set env —
    /// a test thread forcing the memo on cannot leak activation into a
    /// concurrently running test on another thread, which an env toggle
    /// would.
    static MEMO_OVERRIDE: std::cell::Cell<Option<Option<MemoConfig>>> =
        const { std::cell::Cell::new(None) };
    /// The calling thread's cache. Keyed by the config it was built
    /// under: a lookup under a different config replaces it with a fresh
    /// empty cache (and restarts its counters), so entries are never
    /// served across bands or budgets.
    static MEMO_CACHE: std::cell::RefCell<Option<(MemoConfig, ExpertMemo)>> =
        const { std::cell::RefCell::new(None) };
}

/// Force the memo on this thread with `Some(cfg)`, or force it off
/// with `None`. To fall back to the env latch instead, use
/// [`clear_memo_override`].
pub fn set_memo_override(cfg: Option<MemoConfig>) {
    match MEMO_OVERRIDE.try_with(|c| c.set(Some(cfg))) {
        Ok(()) => {}
        Err(err) => {
            peregrine_io::note_advisory_err("statefp memo override set (thread local gone)", &err)
        }
    }
}

/// Remove any per-thread override; env semantics apply again.
pub fn clear_memo_override() {
    match MEMO_OVERRIDE.try_with(|c| c.set(None)) {
        Ok(()) => {}
        Err(err) => {
            peregrine_io::note_advisory_err("statefp memo override clear (thread local gone)", &err)
        }
    }
}

/// The memo config in force on this thread: per-thread override first,
/// then the latched env config.
pub fn active_memo_config() -> Option<MemoConfig> {
    match MEMO_OVERRIDE.try_with(|c| c.get()) {
        Ok(Some(forced)) => return forced,
        Ok(None) => {}
        Err(err) => {
            peregrine_io::note_advisory_err("statefp memo override read (thread local gone)", &err);
        }
    }
    env_memo_config()
}

fn with_cache<R>(cfg: MemoConfig, f: impl FnOnce(&mut ExpertMemo) -> R) -> Option<R> {
    MEMO_CACHE
        .try_with(|cell| {
            let mut slot = cell.try_borrow_mut().ok()?;
            match slot.as_mut() {
                Some((cached, memo)) if *cached == cfg => Some(f(memo)),
                _ => {
                    *slot = Some((cfg, ExpertMemo::new(cfg)));
                    slot.as_mut().map(|(_, memo)| f(memo))
                }
            }
        })
        .ok()
        .flatten()
}

/// Look up `key` in this thread's memo under `cfg` (creating or resetting
/// the cache if the config changed). A borrow failure — re-entrant use —
/// reads as a miss rather than panicking.
pub fn memo_lookup(cfg: MemoConfig, key: &MemoKey) -> Option<Vec<f32>> {
    with_cache(cfg, |memo| memo.lookup(key)).flatten()
}

/// Store `row` under `key` in this thread's memo under `cfg`.
pub fn memo_insert(cfg: MemoConfig, key: MemoKey, row: Vec<f32>) -> bool {
    with_cache(cfg, |memo| memo.insert(key, row)).unwrap_or(false)
}

/// Count a non-finite bypass in this thread's memo under `cfg`.
pub fn memo_note_nonfinite(cfg: MemoConfig) {
    match with_cache(cfg, |memo| memo.note_nonfinite_bypass()) {
        Some(()) => {}
        None => peregrine_io::note_advisory_err(
            "statefp memo nonfinite bypass (cache unavailable)",
            &"thread-local memo cache unavailable",
        ),
    }
}

/// This thread's memo counters, or `None` if no cache exists yet.
pub fn memo_stats() -> Option<MemoStats> {
    MEMO_CACHE
        .try_with(|cell| {
            cell.try_borrow()
                .ok()
                .and_then(|slot| slot.as_ref().map(|(_, memo)| memo.stats()))
        })
        .ok()
        .flatten()
}

/// Drop this thread's memo cache (counters included).
pub fn memo_clear() {
    match MEMO_CACHE.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut slot) => *slot = None,
        Err(err) => {
            peregrine_io::note_advisory_err("statefp memo clear (cache borrowed)", &err);
        }
    }) {
        Ok(()) => {}
        Err(err) => {
            peregrine_io::note_advisory_err("statefp memo clear (thread local gone)", &err);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random floats — no clock, no rand dependency.
    fn vecs(n: usize, len: usize, seed: u64, scale: f32) -> Vec<Vec<f32>> {
        let mut z = seed | 1;
        let mut next = || {
            z ^= z >> 12;
            z ^= z << 25;
            z ^= z >> 27;
            z = z.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((z >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        (0..n)
            .map(|_| (0..len).map(|_| (next() - 0.5) * 2.0 * scale).collect())
            .collect()
    }

    #[test]
    fn equal_keys_imply_the_bound_they_advertise() {
        // The module's one provable claim, checked exhaustively over colliding
        // pairs: same key => L-infinity <= band. If this ever fails, every
        // reuse the scheme would license is unbounded.
        // Low dimension and a coarse band relative to the spread, so
        // collisions are common. The first fixture used 8 dimensions at a fine
        // band and produced none — the assertion at the bottom caught that the
        // test was passing without testing anything, which is the failure mode
        // this whole repo keeps finding.
        let band = 0.4f32;
        let v = vecs(400, 3, 0xA11CE, 0.5);
        let mut compared = 0;
        for i in 0..v.len() {
            for j in (i + 1)..v.len() {
                let (Some(ki), Some(kj)) = (fingerprint(&v[i], band), fingerprint(&v[j], band))
                else {
                    continue;
                };
                if ki == kj {
                    compared += 1;
                    let d = linf(&v[i], &v[j]).unwrap_or(f32::INFINITY);
                    assert!(
                        d <= band * (1.0 + 1e-6),
                        "keys collided at L-inf {d} > band {band} — the bound is not held"
                    );
                }
            }
        }
        assert!(
            compared > 0,
            "the fixture produced no collisions, so nothing was actually tested"
        );
    }

    #[test]
    fn the_scheme_is_conservative_not_permissive() {
        // The converse deliberately does NOT hold: states closer than the band
        // can straddle a grid boundary and miss. Documented as the safe
        // direction to be wrong in, and pinned so nobody "fixes" it into a
        // permissive matcher.
        let band = 1.0f32;
        let a = [0.49f32];
        let b = [0.51f32];
        assert!(
            linf(&a, &b).unwrap_or(1.0) < band,
            "these are within the band"
        );
        assert_ne!(
            fingerprint(&a, band),
            fingerprint(&b, band),
            "a boundary straddle must MISS — losing a reuse is safe, inventing one is not"
        );
    }

    #[test]
    fn different_bands_can_never_share_a_key() {
        // The defect the module exists to prevent: without the band in the
        // identity, a lookup can hit an entry computed under a different
        // tolerance and no reader can tell which computation answered.
        let h = [0.1f32, 0.2, 0.3];
        let a = fingerprint(&h, 0.01);
        let b = fingerprint(&h, 0.02);
        assert!(a.is_some() && b.is_some());
        assert_ne!(
            a, b,
            "same vector, different tolerance, must not be the same key"
        );
        if let (Some(a), Some(b)) = (a, b) {
            assert_ne!(
                a.digest, b.digest,
                "the band must be folded into the digest, not only the struct"
            );
            assert!(!a.same_band(&b));
        }
    }

    #[test]
    fn a_post_hoc_epsilon_match_admits_pairs_the_key_does_not() {
        // Why the band belongs in the key rather than in the lookup. The
        // "hash then accept anything within eps" design is transitive by
        // accident: a~b and b~c does not give a~c, but a range-based cache will
        // happily serve `a` from `c`. Demonstrated rather than asserted.
        let band = 1.0f32;
        let (a, b, c) = ([0.0f32], [0.9f32], [1.8f32]);
        let within = |x: &[f32], y: &[f32]| linf(x, y).unwrap_or(f32::INFINITY) <= band;
        assert!(
            within(&a, &b) && within(&b, &c),
            "each neighbouring pair is inside the band"
        );
        assert!(
            !within(&a, &c),
            "but the ends are 1.8 apart — twice the tolerance"
        );
        // The key-based scheme cannot chain them: a and c land in different
        // cells and simply do not match.
        assert_ne!(fingerprint(&a, band), fingerprint(&c, band));
    }

    #[test]
    fn an_unusable_band_is_refused_rather_than_keyed() {
        // A zero band divides by zero; a negative one inverts the grid. Both
        // would return a key that looks valid, and the caller's next move is to
        // trust it.
        let h = [1.0f32, 2.0];
        assert!(fingerprint(&h, 0.0).is_none());
        assert!(fingerprint(&h, -0.5).is_none());
        assert!(fingerprint(&h, f32::NAN).is_none());
        assert!(fingerprint(&h, f32::INFINITY).is_none());
        assert!(
            fingerprint(&h, 1e-6).is_some(),
            "a small but positive band is legitimate"
        );
    }

    #[test]
    fn a_broken_forward_memoizes_only_against_other_broken_forwards() {
        // NaN cannot be placed on a grid. Mapping it to cell 0 would collide
        // every NaN-bearing state with a legitimate zero vector, which is the
        // one collision that would silently poison good results.
        let nan = [f32::NAN, 1.0f32];
        let zero = [0.0f32, 1.0f32];
        assert_ne!(fingerprint(&nan, 0.1), fingerprint(&zero, 0.1));
        let nan2 = [f32::NAN, 1.0f32];
        assert_eq!(
            fingerprint(&nan, 0.1),
            fingerprint(&nan2, 0.1),
            "NaN states share their own cell"
        );
    }

    #[test]
    fn vectors_of_different_widths_cannot_collide() {
        // A shorter state is a different computation, not a nearby one.
        let a = [1.0f32, 0.0];
        let b = [1.0f32];
        assert_ne!(fingerprint(&a, 0.5), fingerprint(&b, 0.5));
        assert_eq!(fingerprint(&a, 0.5).map(|k| k.len), Some(2));
    }

    #[test]
    fn fingerprints_are_deterministic_across_calls() {
        // A key that varied per call would make the cache a no-op that looked
        // like a working one.
        let v = vecs(1, 32, 7, 1.0);
        assert_eq!(v.len(), 1, "the fixture must produce the vector under test");
        let h = &v[0];
        assert_eq!(fingerprint(h, 0.01), fingerprint(h, 0.01));
    }

    #[test]
    fn a_wider_band_never_produces_fewer_collisions() {
        // Monotonicity in the tolerance: coarsening the grid can only merge
        // cells. If this failed, "increase eps to get more hits" would be
        // unsound advice.
        let v = vecs(120, 6, 0xBEEF, 0.5);
        let count = |band: f32| {
            let keys: Vec<Option<StateKey>> = v.iter().map(|x| fingerprint(x, band)).collect();
            let mut n = 0;
            for i in 0..keys.len() {
                for j in (i + 1)..keys.len() {
                    if keys[i].is_some() && keys[i] == keys[j] {
                        n += 1;
                    }
                }
            }
            n
        };
        let (narrow, wide) = (count(0.05), count(0.5));
        assert!(
            wide >= narrow,
            "a wider band gave fewer collisions ({wide} < {narrow})"
        );
    }

    #[test]
    fn linf_refuses_a_length_mismatch_rather_than_comparing_a_prefix() {
        // Comparing a prefix would report a bound that was never checked.
        assert!(linf(&[1.0, 2.0], &[1.0]).is_none());
        assert_eq!(linf(&[1.0, 2.0], &[1.5, 2.0]), Some(0.5));
    }

    fn key_for(seed: u64, expert: u32, weight: u64) -> MemoKey {
        let v = vecs(1, 4, seed, 0.5);
        let state = v.first().and_then(|h| fingerprint(h, 0.1));
        match state {
            Some(state) => MemoKey {
                state,
                expert,
                weight_digest: weight,
            },
            None => MemoKey {
                state: StateKey {
                    digest: 0,
                    band_bits: 0.1f32.to_bits(),
                    len: 4,
                },
                expert,
                weight_digest: weight,
            },
        }
    }

    #[test]
    fn memo_config_refuses_absurd_bands_and_zero_budgets() {
        // The negative-control design: absurd bands are refused at config
        // validation, so a huge-band run cannot silently become a
        // maximal-reuse run. MAX itself is admissible; anything above —
        // and every invalid field — is not.
        assert!(MemoConfig::new(MAX_STATEFP_BAND, 1024, 16).is_some());
        assert!(MemoConfig::new(MAX_STATEFP_BAND * 10.0, 1024, 16).is_none());
        assert!(MemoConfig::new(1e30, 1024, 16).is_none());
        assert!(MemoConfig::new(0.0, 1024, 16).is_none());
        assert!(MemoConfig::new(-0.1, 1024, 16).is_none());
        assert!(MemoConfig::new(f32::NAN, 1024, 16).is_none());
        assert!(MemoConfig::new(f32::INFINITY, 1024, 16).is_none());
        assert!(
            MemoConfig::new(0.1, 0, 16).is_none(),
            "zero bytes: silent no-op"
        );
        assert!(
            MemoConfig::new(0.1, 1024, 0).is_none(),
            "zero entries: silent no-op"
        );
    }

    #[test]
    fn memo_env_parse_is_off_unless_explicitly_on_and_refuses_bad_overrides() {
        assert_eq!(parse_memo_config(None, None, None), None);
        assert_eq!(parse_memo_config(Some("0"), None, None), None);
        assert_eq!(parse_memo_config(Some("off"), None, None), None);
        assert_eq!(parse_memo_config(Some("yes"), None, None), None);
        assert_eq!(
            parse_memo_config(Some("1"), None, None),
            Some(MemoConfig::defaults())
        );
        assert_eq!(
            parse_memo_config(Some(" ON "), Some("0.25"), Some("1048576")),
            MemoConfig::new(0.25, 1_048_576, DEFAULT_MEMO_MAX_ENTRIES)
        );
        // Present-but-invalid overrides disable rather than substitute.
        assert_eq!(parse_memo_config(Some("1"), Some("garbage"), None), None);
        assert_eq!(parse_memo_config(Some("1"), Some("2.0"), None), None);
        assert_eq!(parse_memo_config(Some("1"), None, Some("0")), None);
        assert_eq!(parse_memo_config(Some("1"), None, Some("-5")), None);
    }

    #[test]
    fn memo_cache_evicts_oldest_first_under_the_byte_budget_deterministically() {
        // Row of 4 floats charges 4*4+64 = 80 bytes; budget 170 admits
        // two entries, so inserting a third evicts the oldest — FIFO,
        // the same order on a second identically-fed cache.
        let cfg = MemoConfig::new(0.1, 170, 100).unwrap_or(MemoConfig::defaults());
        let run = || {
            let mut m = ExpertMemo::new(cfg);
            let (a, b, c) = (
                key_for(1001, 0, 7),
                key_for(2003, 0, 7),
                key_for(3005, 0, 7),
            );
            assert!(m.insert(a, vec![1.0; 4]));
            assert!(m.insert(b, vec![2.0; 4]));
            assert!(m.insert(c, vec![3.0; 4]));
            (m.lookup(&a), m.lookup(&b), m.lookup(&c), m.stats())
        };
        let (a1, b1, c1, s1) = run();
        let (a2, b2, c2, s2) = run();
        assert!(a1.is_none(), "oldest entry must be evicted first");
        assert_eq!(b1, Some(vec![2.0f32; 4]));
        assert_eq!(c1, Some(vec![3.0f32; 4]));
        assert_eq!(s1.evictions, 1);
        assert_eq!(s1.bytes, 160);
        assert_eq!(
            (a1, b1, c1, s1),
            (a2, b2, c2, s2),
            "eviction must be deterministic"
        );
    }

    #[test]
    fn memo_cache_entry_cap_and_oversize_refusal_are_counted() {
        // Entry cap binds even when bytes are plentiful.
        let cfg = MemoConfig::new(0.1, 1 << 20, 2).unwrap_or(MemoConfig::defaults());
        let mut m = ExpertMemo::new(cfg);
        assert!(m.insert(key_for(1011, 0, 1), vec![1.0; 4]));
        assert!(m.insert(key_for(2013, 0, 1), vec![2.0; 4]));
        assert!(m.insert(key_for(3017, 0, 1), vec![3.0; 4]));
        assert_eq!(m.stats().entries, 2);
        assert_eq!(m.stats().evictions, 1);
        // An entry larger than the whole byte budget is refused, counted,
        // and does not flush the cache to make room for itself.
        let tiny = MemoConfig::new(0.1, 100, 10).unwrap_or(MemoConfig::defaults());
        let mut m = ExpertMemo::new(tiny);
        assert!(!m.insert(key_for(21, 0, 1), vec![9.0; 64]));
        let s = m.stats();
        assert_eq!(s.entries, 0);
        assert_eq!(s.refused_oversize, 1);
    }

    #[test]
    fn weight_digest_distinguishes_weights_scales_and_clamp() {
        let a: (&[u8], &[f32]) = (&[1u8, 2, 3, 4, 5], &[0.5, 0.25]);
        let same: (&[u8], &[f32]) = (&[1u8, 2, 3, 4, 5], &[0.5, 0.25]);
        let diff_bytes: (&[u8], &[f32]) = (&[1u8, 2, 3, 4, 6], &[0.5, 0.25]);
        let diff_scale: (&[u8], &[f32]) = (&[1u8, 2, 3, 4, 5], &[0.5, 0.5]);
        assert_eq!(weight_digest(0, &[a]), weight_digest(0, &[same]));
        assert_ne!(weight_digest(0, &[a]), weight_digest(0, &[diff_bytes]));
        assert_ne!(weight_digest(0, &[a]), weight_digest(0, &[diff_scale]));
        assert_ne!(
            weight_digest(0, &[a]),
            weight_digest(1.5f32.to_bits(), &[a]),
            "the SwiGLU clamp changes the function and must change the identity"
        );
    }

    #[test]
    fn a_config_change_resets_the_thread_cache_instead_of_serving_across_bands() {
        // Entries must never be served across configs: the cache is keyed
        // by the config it was built under, and a different config starts
        // empty with restarted counters.
        memo_clear();
        let cfg_a = MemoConfig::new(0.1, 1 << 20, 100).unwrap_or(MemoConfig::defaults());
        let cfg_b = MemoConfig::new(0.2, 1 << 20, 100).unwrap_or(MemoConfig::defaults());
        let k = key_for(31, 2, 9);
        assert!(memo_insert(cfg_a, k, vec![4.0; 4]));
        assert_eq!(memo_lookup(cfg_a, &k), Some(vec![4.0f32; 4]));
        assert_eq!(
            memo_lookup(cfg_b, &k),
            None,
            "a different band must not serve the previous band's entry"
        );
        let s = memo_stats().unwrap_or(MemoStats {
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
            bypass_nonfinite: 0,
            refused_oversize: 0,
            entries: 0,
            bytes: 0,
        });
        assert_eq!(s.entries, 0);
        assert_eq!(s.hits, 0, "counters restart with the cache");
        assert_eq!(s.misses, 1);
        memo_clear();
    }

    #[test]
    fn nonfinite_rows_are_bypassed_not_memoized() {
        // row_is_finite is the gate the mlp wiring applies before any
        // lookup/insert; pin the helper and the bypass counter together.
        assert!(row_is_finite(&[1.0, -2.0, 0.0]));
        assert!(!row_is_finite(&[1.0, f32::NAN]));
        assert!(!row_is_finite(&[f32::INFINITY]));
        memo_clear();
        let cfg = MemoConfig::new(0.1, 1 << 20, 100).unwrap_or(MemoConfig::defaults());
        memo_note_nonfinite(cfg);
        let s = memo_stats().unwrap_or(MemoStats {
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
            bypass_nonfinite: 0,
            refused_oversize: 0,
            entries: 0,
            bytes: 0,
        });
        assert_eq!(s.bypass_nonfinite, 1);
        assert_eq!(s.entries, 0, "a bypass stores nothing");
        memo_clear();
    }
}
