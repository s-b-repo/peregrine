//! Typed engine configuration: the startup `COLI_*` knobs the model crate
//! resolves once, parsed in one place instead of scattered `env::var` +
//! per-site `OnceLock` helpers.
//!
//! **Latching policy.** Everything here is parsed once per process
//! ([`engine_config`]) and is therefore a *startup* knob: changing the
//! environment mid-process has no effect. Most fields replace individual
//! `OnceLock` helpers with identical semantics; `mtp_heat`/`dsa`/
//! `mla_absorb`/`direct`/`io_rings_explicit` were previously re-read per
//! call and are now latched too, following the rationale `mtp_pin_bytes`
//! already documented ("every arm of a two-arm measurement in one process
//! must see the same value, and a per-call `env::var` is a syscall-shaped
//! cost for a constant") — the `flip-rate` child-process mechanism exists
//! precisely for latched knobs and covers these.
//!
//! Two knobs deliberately live **outside** this struct, both load-tested
//! in-process A/B contracts: `COLI_ROUTER_LOOKAHEAD_K` (read per forward,
//! `model.rs`) and `COLI_PREFETCH_STALE_DROP`/`_SLACK` (read at model
//! build by `SweepClock::from_env`, so two arms in one process freeze
//! different values). Serve-side startup knobs live in the server's own
//! `Knobs` struct (`peregrine-serve/src/batch.rs`), constructed the same
//! way at boot.
//!
//! **Docs drift gate.** [`EngineConfig::ENV_NAMES`] lists every variable
//! this struct reads, and a test below asserts each one is mentioned in
//! `docs/configuration.md` — adding a knob here without documenting it
//! fails the suite, instead of drifting silently.

use crate::attention::KvDtype;

/// Every environment variable [`EngineConfig::from_env_with`] reads: the
/// typed fields below plus every name reachable through the raw accessors
/// ([`EngineConfig::value`] and friends). The drift test holds each one
/// against `docs/configuration.md`.
///
/// Deliberately absent (read outside this snapshot, each with its reason in
/// the module doc): `COLI_ROUTER_LOOKAHEAD_K` (per-forward A/B),
/// `COLI_PREFETCH_STALE_DROP`/`_SLACK` (per-model-build A/B),
/// `COLI_PREFETCH_VERIFY` (fresh at prefetch-pool spawn, by its own doc),
/// `COLI_CALIB_CAPTURE` (per load, so co-runs can differ per model).
pub const ENV_NAMES: &[&str] = &[
    "COLI_BW_GOVERNOR",
    "COLI_CACHE_COMPRESS_IDLE",
    "COLI_DIRECT",
    "COLI_DSA",
    "COLI_ECACHE_AUTO_FRAC",
    "COLI_ECACHE_GB",
    "COLI_ENTROPY_ADAPT",
    "COLI_FUSE_THRESHOLD",
    "COLI_GPU",
    "COLI_GPU_DENSE",
    "COLI_GPU_DENSE_HEADROOM_MB",
    "COLI_GPU_DENSE_LAYERS",
    "COLI_GPU_SPILL",
    "COLI_IO_DEVICE_SCHED",
    "COLI_IO_RINGS",
    "COLI_KV_DTYPE",
    "COLI_LAYOUT_SCHEDULE",
    "COLI_MLA_ABSORB",
    "COLI_MTP_HEAT",
    "COLI_MTP_PIN_MB",
    "COLI_MTP_PIN_VRAM_MB",
    "COLI_PAR_THREADS",
    "COLI_PERF_PREFETCH_FEEDBACK",
    "COLI_PHASE_THRESHOLD",
    "COLI_POWER_CAP_W",
    "COLI_PREDICT_EVAL",
    "COLI_PREDICT_EVAL_N",
    "COLI_PREDICT_SOURCE",
    "COLI_PREFETCH_DIST",
    "COLI_PREFETCH_DIST_MAX",
    "COLI_PREFETCH_HINT_PATHS",
    "COLI_PREFETCH_LANES",
    "COLI_PREFETCH_LOOKAHEAD",
    "COLI_PREFETCH_MIN_READS",
    "COLI_PREFETCH_MIN_YIELD",
    "COLI_PREFETCH_PROTECT",
    "COLI_PREFETCH_TUNE",
    "COLI_PREFETCH_WARM_PATHS",
    "COLI_RAM_OVERCOMMIT",
    "COLI_REPLICATE_K",
    "COLI_ROUTE_HIST_DEPTH",
    "COLI_ROUTER_LOOKAHEAD",
    "COLI_ROUTER_LOOKAHEAD_BATCH",
    "COLI_ROUTER_LOOKAHEAD_N",
    "COLI_ROUTE_STATS_PERSIST",
    "COLI_RSS_GUARD_GB",
    "COLI_STREAM",
    "COLI_THERMAL_LIMIT_C",
    "COLI_TIER_SEED",
    "COLI_TOPIC_HALFLIFE",
    "COLI_TOPIC_ROUTING",
];

/// The model crate's startup knobs, resolved once per process: typed fields
/// for the knobs with a single resolution site, plus the raw snapshot every
/// accessor reads from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// `COLI_GPU_SPILL` — act on the lane balancer's `GpuSpill` verdicts.
    pub gpu_spill: bool,
    /// `COLI_KV_DTYPE` — stored KV latent element type.
    pub kv_dtype: KvDtype,
    /// `COLI_MTP_HEAT` — count MTP experts toward residency heat.
    pub mtp_heat: bool,
    /// `COLI_MTP_PIN_MB` → bytes (0 = off) — warm-cache pin budget, MTP pool.
    pub mtp_pin_bytes: usize,
    /// `COLI_MTP_PIN_VRAM_MB` → bytes (0 = off) — VRAM pin budget, MTP pool.
    pub mtp_pin_vram_bytes: usize,
    /// `COLI_DSA` — run the DSA lightning indexer where present.
    pub dsa: bool,
    /// `COLI_MLA_ABSORB` — absorb attention core instead of dense.
    pub mla_absorb: bool,
    /// `COLI_DIRECT` — O_DIRECT streaming lane.
    pub direct: bool,
    /// `COLI_IO_RINGS` raw explicit value (>0), clamped at the use site —
    /// same split `io_rings()` / `io_rings_for()` always had.
    pub io_rings_explicit: Option<usize>,
    /// `COLI_PREFETCH_LANES` (default 1, floored at 1).
    pub prefetch_lanes: usize,
    /// `COLI_ROUTER_LOOKAHEAD_N` (default 6).
    pub router_lookahead_n: usize,
    /// `COLI_ROUTER_LOOKAHEAD_BATCH` (default on).
    pub router_lookahead_batch: bool,
    /// Raw snapshot of every name in [`ENV_NAMES`] at parse time. Sites with
    /// bespoke parse semantics (exact-match flags, untrimmed parses, ranged
    /// floats) read through [`Self::value`] and keep their own parsing —
    /// the snapshot only moves *when* the read happens (once, at first
    /// use), which is the consistency this struct exists to provide.
    raw: std::collections::HashMap<&'static str, Option<String>>,
}

/// `"1"`/`"true"` → on, everything else off — the exact predicate the
/// per-site helpers used (no trim, case-sensitive), preserved verbatim.
fn flag_on(v: Option<&str>) -> bool {
    matches!(v, Some("1") | Some("true"))
}

/// Default-on flag: `"0"`/`"false"` → off, everything else (incl. unset) on.
fn flag_default_on(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("false"))
}

/// Trimmed `usize` parse with a default — same shape as the old `env_usize`.
fn num(v: Option<&str>, default: usize) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

impl EngineConfig {
    /// Defaults with no environment consulted — the values every knob had
    /// before this struct existed (used by tests and as the parse fallback).
    pub fn defaults() -> EngineConfig {
        EngineConfig::from_env_with(&|_| None)
    }

    /// Raw snapshot value for `name` at parse time, exactly as the
    /// environment presented it then. Names outside [`ENV_NAMES`] are not
    /// snapshotted and read as unset — every in-tree caller is enumerated
    /// in `ENV_NAMES` (the drift test holds that list against the docs),
    /// so an unlisted name is a programming error the site's own default
    /// absorbs, never a silent live read.
    pub fn value(&self, name: &str) -> Option<&str> {
        self.raw.get(name).and_then(|v| v.as_deref())
    }

    /// `"1"`/`"true"` → on (exact, untrimmed — the historical predicate).
    pub fn flag(&self, name: &str) -> bool {
        flag_on(self.value(name))
    }

    /// Default-on flag: unset or anything but `"0"`/`"false"` → on.
    pub fn flag_default_on(&self, name: &str) -> bool {
        flag_default_on(self.value(name))
    }

    /// Whether `name` was present at parse time (any value, incl. empty) —
    /// the `env::var(...).is_ok()` predicate some sites use (`COLI_GPU`).
    pub fn is_set(&self, name: &str) -> bool {
        self.value(name).is_some()
    }

    /// Parse every field from `get` (the process environment in production,
    /// a closure in tests). Pure apart from the `COLI_KV_DTYPE` advisory on
    /// an unrecognised value, which is reported through the same
    /// `note_advisory_err` channel the old site used.
    pub fn from_env_with(get: &dyn Fn(&str) -> Option<String>) -> EngineConfig {
        let raw: std::collections::HashMap<&'static str, Option<String>> =
            ENV_NAMES.iter().map(|&k| (k, get(k))).collect();
        let s = |k: &str| raw.get(k).cloned().unwrap_or_else(|| get(k));
        let kv_dtype = match s("COLI_KV_DTYPE") {
            None => KvDtype::F32,
            Some(v) => match KvDtype::parse(&v) {
                Some(dt) => dt,
                None => {
                    peregrine_core::note_advisory_err(
                        "COLI_KV_DTYPE",
                        &format!("unrecognised value {v:?}; using f32 (accepted: f32, f16, f8)"),
                    );
                    KvDtype::F32
                }
            },
        };
        let mb = |k: &str| num(s(k).as_deref(), 0).saturating_mul(1024 * 1024);
        EngineConfig {
            gpu_spill: flag_on(s("COLI_GPU_SPILL").as_deref()),
            kv_dtype,
            mtp_heat: flag_on(s("COLI_MTP_HEAT").as_deref()),
            mtp_pin_bytes: mb("COLI_MTP_PIN_MB"),
            mtp_pin_vram_bytes: mb("COLI_MTP_PIN_VRAM_MB"),
            dsa: flag_on(s("COLI_DSA").as_deref()),
            mla_absorb: flag_on(s("COLI_MLA_ABSORB").as_deref()),
            direct: flag_on(s("COLI_DIRECT").as_deref()),
            io_rings_explicit: s("COLI_IO_RINGS")
                .as_deref()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0),
            prefetch_lanes: num(s("COLI_PREFETCH_LANES").as_deref(), 1).max(1),
            router_lookahead_n: num(s("COLI_ROUTER_LOOKAHEAD_N").as_deref(), 6),
            router_lookahead_batch: flag_default_on(s("COLI_ROUTER_LOOKAHEAD_BATCH").as_deref()),
            raw,
        }
    }
}

/// The process-wide configuration, parsed once from the real environment on
/// first use. See the module docs for the latching policy (and the one
/// deliberately-unlatched knob that lives outside this struct).
pub fn engine_config() -> &'static EngineConfig {
    static C: std::sync::OnceLock<EngineConfig> = std::sync::OnceLock::new();
    C.get_or_init(|| EngineConfig::from_env_with(&|k| std::env::var(k).ok()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config_from(pairs: &[(&str, &str)]) -> EngineConfig {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        EngineConfig::from_env_with(&|k| m.get(k).cloned())
    }

    #[test]
    fn defaults_match_the_pre_struct_site_values() {
        let c = config_from(&[]);
        assert_eq!(c, EngineConfig::defaults());
        assert!(c.router_lookahead_batch);
        assert_eq!(c.prefetch_lanes, 1);
        assert_eq!(c.router_lookahead_n, 6);
        assert_eq!(c.io_rings_explicit, None);
    }

    #[test]
    fn parses_flags_and_numbers_with_the_old_site_semantics() {
        let c = config_from(&[
            ("COLI_GPU_SPILL", "1"),
            ("COLI_KV_DTYPE", "f16"),
            ("COLI_MTP_PIN_MB", "512"),
            ("COLI_DSA", "true"),
            ("COLI_IO_RINGS", "0"),
            ("COLI_PREFETCH_LANES", "0"),
            ("COLI_ROUTER_LOOKAHEAD_N", " 3 "),
            ("COLI_ROUTER_LOOKAHEAD_BATCH", "false"),
        ]);
        assert!(c.gpu_spill);
        assert_eq!(c.kv_dtype, KvDtype::F16);
        assert_eq!(c.mtp_pin_bytes, 512 * 1024 * 1024);
        assert!(c.dsa);
        assert_eq!(c.io_rings_explicit, None, "0 is not a positive ring count");
        assert_eq!(c.prefetch_lanes, 1, "lane count floors at 1");
        assert_eq!(c.router_lookahead_n, 3);
        assert!(!c.router_lookahead_batch);
    }

    #[test]
    fn raw_accessors_read_the_snapshot_with_site_semantics() {
        let c = config_from(&[
            ("COLI_STREAM", "demand"),
            ("COLI_GPU", "0"),
            ("COLI_PREFETCH_TUNE", "1"),
            ("COLI_PREFETCH_LOOKAHEAD", "0"),
        ]);
        assert_eq!(c.value("COLI_STREAM"), Some("demand"));
        assert_eq!(c.value("COLI_ECACHE_GB"), None);
        assert!(c.is_set("COLI_GPU"), "`=0` is still set (is_ok semantics)");
        assert!(c.flag("COLI_PREFETCH_TUNE"));
        assert!(!c.flag_default_on("COLI_PREFETCH_LOOKAHEAD"));
        assert!(c.flag_default_on("COLI_ECACHE_GB"), "unset defaults on");
        assert_eq!(
            c.value("COLI_NOT_A_KNOB"),
            None,
            "unlisted names read unset"
        );
    }

    #[test]
    fn unrecognised_kv_dtype_falls_back_to_f32_not_a_guess() {
        let c = config_from(&[("COLI_KV_DTYPE", "bf16")]);
        assert_eq!(c.kv_dtype, KvDtype::F32);
    }

    /// The drift gate: every knob this struct reads must be documented in
    /// docs/configuration.md. Adding a field without a doc row fails here.
    #[test]
    fn every_configured_knob_is_documented() -> Result<(), peregrine_core::Error> {
        let doc =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/configuration.md");
        let text = std::fs::read_to_string(&doc)?;
        for name in ENV_NAMES {
            assert!(
                text.contains(name),
                "{name} is read by EngineConfig but missing from docs/configuration.md"
            );
        }
        Ok(())
    }
}
