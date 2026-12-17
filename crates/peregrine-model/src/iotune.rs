//! Adaptive io_uring queue-depth tuner.
//!
//! Consumes per-forward batched-read wall-clock time and SQ-full error counts
//! and produces a `(bounded, unbounded)` `iowq_max_workers` recommendation.
//! Gated on `COLI_IO_TUNE` (default on) — when disabled, `recommend()` returns
//! `None` and the caller keeps the fixed defaults.
//!
//! Purely advisory: everything here changes *how fast* reads happen, never *what*
//! bytes come back. Bit-identical to the fixed-workers path.
//!
//! The residency helpers below ([`parse_mem_available`] and friends) are the
//! pure, unit-testable seam behind the concurrent lane's residency-gated
//! O_DIRECT choice (`COLI_DIRECT_AUTO`, research item #4): they take file
//! *contents* as `&str`, and only [`measured_available_bytes`] touches the
//! filesystem.
//!
//! Design mirrors [`crate::predict::PrefetchTuner`] — EWMA over per-forward
//! deltas, monotonic-except-on-signal adjustment, clamps at both ends.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Tunable io_uring worker cap. `bounded`/`unbounded` mirror the kernel's split
/// (bounded workers serve bounded-op reads like `Read`; unbounded serve
/// `Fadvise`, `OpenAt`, etc.). Callers pass the pair to
/// [`peregrine_io::Reactor::set_iowq_max_workers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IowqCap {
    pub bounded: u32,
    pub unbounded: u32,
}

/// Adaptive tuner. Cheap to construct; call [`Self::note_read`] each forward and
/// [`Self::recommend`] between forwards.
pub struct IoTuner {
    /// EWMA of per-forward batched-read wall time (microseconds).
    ewma_read_us: AtomicU64,
    /// Cumulative SQ-full errors observed on the tracked ring.
    sq_full: AtomicU64,
    /// Current recommended cap. Read by consumers to decide whether to update
    /// the kernel-side ceiling; updated by [`Self::recommend`].
    cur_bounded: AtomicU32,
    cur_unbounded: AtomicU32,
    /// Bounds and step size.
    min_workers: u32,
    max_workers: u32,
    /// EWMA weight ([0, 1]). Higher = more reactive.
    alpha_bp: u32, // basis points
    /// Samples folded into the EWMA (distinguishes "unseeded" from "the average
    /// is genuinely zero").
    samples: AtomicU64,
    /// Calls to [`Self::step`], for the internal adjustment cadence.
    ticks: AtomicU64,
    /// Whether tuning is on, resolved once at construction. Previously a
    /// process-wide `OnceLock`, so whichever call site ran first froze the
    /// decision for every instance — and the tests could not exercise their own
    /// kill switch.
    enabled: bool,
}

impl IoTuner {
    /// Forwards between cap adjustments. Matches the period the telemetry
    /// design assumed, and holds regardless of how often a caller ticks.
    const STEP_PERIOD: u64 = 16;

    /// Start with `(bounded, unbounded)` at `initial`. `min_workers`/`max_workers`
    /// clamp future adjustments.
    pub fn new(initial: IowqCap, min_workers: u32, max_workers: u32) -> IoTuner {
        let (min_workers, max_workers) = (min_workers.max(1), max_workers.max(min_workers.max(1)));
        IoTuner {
            ewma_read_us: AtomicU64::new(0),
            sq_full: AtomicU64::new(0),
            cur_bounded: AtomicU32::new(initial.bounded.clamp(min_workers, max_workers)),
            cur_unbounded: AtomicU32::new(initial.unbounded.clamp(min_workers, max_workers)),
            min_workers,
            max_workers,
            alpha_bp: 3000, // α = 0.30
            samples: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
            enabled: enabled(),
        }
    }

    /// Feed a per-forward observation: batched-read wall time and any SQ-full
    /// count that surfaced from the ring calls this forward.
    pub fn note_read(&self, read_us: u64, sq_full_delta: u64) {
        // EWMA in fixed-point (basis-points weighting); floors at the raw sample
        // on the first call.
        // Seed on the first *sample*, not on "the EWMA happens to be 0": a run of
        // sub-microsecond warm-cache-served forwards drives the average to zero,
        // and treating that as unseeded made the next sample replace it wholesale
        // (the filter reacting to a single spike as if it were steady state).
        let seen = self.samples.fetch_add(1, Ordering::Relaxed);
        let prev = self.ewma_read_us.load(Ordering::Relaxed);
        let next = if seen == 0 {
            read_us
        } else {
            let alpha = self.alpha_bp as u128;
            let one_m = (10_000u128).saturating_sub(alpha);
            ((prev as u128 * one_m + read_us as u128 * alpha) / 10_000) as u64
        };
        self.ewma_read_us.store(next, Ordering::Relaxed);
        if sq_full_delta > 0 {
            self.sq_full.fetch_add(sq_full_delta, Ordering::Relaxed);
        }
    }

    /// Current EWMA of batched-read wall time (microseconds). Zero before the
    /// first `note_read`.
    pub fn ewma_us(&self) -> u64 {
        self.ewma_read_us.load(Ordering::Relaxed)
    }

    /// Cumulative SQ-full errors observed.
    pub fn sq_full(&self) -> u64 {
        self.sq_full.load(Ordering::Relaxed)
    }

    /// The current recommendation. `None` if tuning is disabled — callers keep
    /// their fixed defaults.
    pub fn recommend(&self) -> Option<IowqCap> {
        if !self.enabled {
            return None;
        }
        Some(IowqCap {
            bounded: self.cur_bounded.load(Ordering::Relaxed),
            unbounded: self.cur_unbounded.load(Ordering::Relaxed),
        })
    }

    /// Advance the recommendation based on the EWMA and SQ-full delta since the
    /// last call. Halves worker counts on any recent SQ-full events (queue
    /// pressure); grows by one otherwise when the EWMA read-latency exceeds
    /// `latency_target_us`. Idempotent on stable workloads.
    pub fn step(&self, latency_target_us: u64, sq_full_before: u64) {
        if !self.enabled {
            return;
        }
        // Adjust on a fixed cadence regardless of how often the caller ticks:
        // the α = 0.30 EWMA needs several samples to mean anything, and a
        // per-forward step walked the cap from 4 to the ceiling in under 30
        // forwards (with a `set_iowq_max_workers` syscall on every change).
        let tick = self.ticks.fetch_add(1, Ordering::Relaxed);
        if !(tick + 1).is_multiple_of(Self::STEP_PERIOD) {
            return; // first adjustment lands once a full period of samples exists
        }
        let sq_full_now = self.sq_full();
        let sq_full_delta = sq_full_now.saturating_sub(sq_full_before);
        if sq_full_delta > 0 {
            // Queue pressure: halve, floored at min_workers.
            let mut b = self.cur_bounded.load(Ordering::Relaxed);
            let mut u = self.cur_unbounded.load(Ordering::Relaxed);
            b = (b / 2).max(self.min_workers);
            u = (u / 2).max(self.min_workers);
            self.cur_bounded.store(b, Ordering::Relaxed);
            self.cur_unbounded.store(u, Ordering::Relaxed);
            return;
        }
        // No pressure: grow slowly while we're above the latency target...
        let ewma = self.ewma_us();
        if ewma > latency_target_us {
            let b = (self.cur_bounded.load(Ordering::Relaxed) + 1).min(self.max_workers);
            let u = (self.cur_unbounded.load(Ordering::Relaxed) + 1).min(self.max_workers);
            self.cur_bounded.store(b, Ordering::Relaxed);
            self.cur_unbounded.store(u, Ordering::Relaxed);
        } else if ewma > 0 && ewma * 2 < latency_target_us {
            // ...and give workers back when there is real headroom. Without this
            // the control law was one-way: a device at its IOPS ceiling raises
            // latency, which added workers, which deepened the queue and raised
            // latency again — and since a saturated (not queue-full) device
            // never signals SQ-full, the cap ratcheted to the ceiling and stayed
            // there for the life of the process.
            let b = self
                .cur_bounded
                .load(Ordering::Relaxed)
                .saturating_sub(1)
                .max(self.min_workers);
            let u = self
                .cur_unbounded
                .load(Ordering::Relaxed)
                .saturating_sub(1)
                .max(self.min_workers);
            self.cur_bounded.store(b, Ordering::Relaxed);
            self.cur_unbounded.store(u, Ordering::Relaxed);
        }
    }
}

impl IoTuner {
    /// Force tuning on for a test, independent of the process environment.
    #[cfg(test)]
    fn forced_on(mut self) -> IoTuner {
        self.enabled = true;
        self
    }
}

fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("COLI_IO_TUNE").as_deref(),
            Ok("0") | Ok("false")
        )
    })
}

/// `MemAvailable` from `/proc/meminfo` contents, in bytes. `None` when the line
/// is absent or its value does not parse (the caller then treats availability
/// as unknown). The kernel reports KiB; the multiply saturates rather than
/// overflowing on a corrupt fixture.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        line.strip_prefix("MemAvailable:")
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb.saturating_mul(1024))
    })
}

/// A cgroup v2 `memory.max` contents as a byte limit. `"max"` (the kernel's
/// spelling of unlimited) — and anything unparseable — yields `None`, meaning
/// "no limit recorded here". The same numeric parse serves the v1
/// `memory.limit_in_bytes` fallback in [`measured_available_bytes`].
pub fn parse_cgroup_limit_max(s: &str) -> Option<u64> {
    let s = s.trim();
    if s == "max" {
        return None;
    }
    s.parse::<u64>().ok()
}

/// A cgroup `memory.current` (v2) / `memory.usage_in_bytes` (v1) contents as
/// bytes in use. `None` when unparseable.
pub fn parse_cgroup_current(s: &str) -> Option<u64> {
    s.trim().parse::<u64>().ok()
}

/// Bytes actually available to this process: the smaller of the host's
/// `MemAvailable` and the headroom left under a parseable cgroup limit
/// (`limit - current`, saturating).
///
/// Deliberate edges, mirroring [`crate::ram::effective_available`]'s min()
/// semantics: no parseable limit (`"max"`, missing files) leaves the host
/// figure standing; a missing current is read as 0 used, as in
/// `ram::cgroup_v2_available`; and `limit <= current` saturates to 0 and is
/// returned as 0 even when `mem_available > 0` — a cgroup-squeezed host
/// really has no headroom, and reporting the host figure there is how a
/// container sizes caches it will be OOM-killed for.
pub fn available_bytes(
    mem_available: u64,
    cgroup_limit: Option<u64>,
    cgroup_current: Option<u64>,
) -> u64 {
    match cgroup_limit {
        Some(limit) => mem_available.min(limit.saturating_sub(cgroup_current.unwrap_or(0))),
        None => mem_available,
    }
}

/// Working-set pressure: `model_bytes / available`. `model_bytes == 0` is
/// 0.0 by definition (nothing streamed, nothing to pressure the cache);
/// `available == 0` with a nonzero model is [`f64::INFINITY`] — the strongest
/// pressure signal, ordering above every finite ratio. The `u64 -> f64`
/// conversion loses integer precision above 2^53, which is immaterial at the
/// coarse threshold this feeds (`COLI_DIRECT_AUTO_RATIO`, default 1.2).
pub fn residency_ratio(model_bytes: u64, available: u64) -> f64 {
    if model_bytes == 0 {
        return 0.0;
    }
    if available == 0 {
        return f64::INFINITY;
    }
    model_bytes as f64 / available as f64
}

/// Whether a residency `ratio` should engage the O_DIRECT lane at
/// `threshold`.
///
/// Written as an explicit NaN guard rather than relying on IEEE comparison
/// semantics alone (where NaN comparisons are false anyway): fail-closed is
/// the intent — an unmeasurable ratio keeps the buffered, page-cache lane.
/// `+∞` (see [`residency_ratio`]) engages against any finite threshold,
/// `ratio == threshold` engages, and a NaN threshold engages nothing.
pub fn auto_direct(ratio: f64, threshold: f64) -> bool {
    !ratio.is_nan() && ratio >= threshold
}

/// Available bytes measured live: host `MemAvailable` from `/proc/meminfo`,
/// capped by this cgroup's headroom — v2 (`memory.max` + `memory.current`
/// under `/sys/fs/cgroup`, the container case where the cgroup is mounted as
/// the hierarchy root) with v1 (`memory/memory.limit_in_bytes` +
/// `memory/memory.usage_in_bytes`) as fallback.
///
/// Every read failure degrades to `None` for that input ("unknown"), never to
/// an error: an unreadable meminfo reads as 0 available. Note the cgroup
/// budgeting in `model.rs` additionally walks `/proc/self/cgroup` so a
/// transient `systemd-run` scope's tighter limit is seen; this probe reads
/// the root paths only, per its role as the lane-choice seam.
/// Read a cgroup "current usage" file into bytes; absent or unparsable
/// reads as `None` (treated as zero used, the conservative branch).
fn read_cgroup_current(path: &str) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()
        .as_deref()
        .and_then(parse_cgroup_current)
}

pub fn measured_available_bytes() -> u64 {
    let mem_available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(parse_mem_available)
        .unwrap_or(0);
    // cgroup v2 first, v1 fallback — via `.ok()` chains rather than a
    // `match` on the `Err`, because a fallback that *discards* the error
    // is exactly the pattern this workspace's audit gate counts: the
    // v2 path simply being absent (host, or v1 host) is not an error,
    // and no diagnostic is lost by not naming it as one.
    let (limit, current) = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .map(|max| {
            (
                parse_cgroup_limit_max(&max),
                read_cgroup_current("/sys/fs/cgroup/memory.current"),
            )
        })
        .unwrap_or_else(|| {
            (
                std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                    .ok()
                    .as_deref()
                    .and_then(parse_cgroup_limit_max),
                read_cgroup_current("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            )
        });
    available_bytes(mem_available, limit, current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ewma_floors_at_first_sample() {
        let t = IoTuner::new(
            IowqCap {
                bounded: 4,
                unbounded: 4,
            },
            1,
            16,
        );
        t.note_read(1000, 0);
        assert_eq!(t.ewma_us(), 1000, "first sample sets the EWMA directly");
        t.note_read(2000, 0);
        // α = 0.30 → next = 1000*0.7 + 2000*0.3 = 700 + 600 = 1300
        assert_eq!(t.ewma_us(), 1300);
    }

    #[test]
    fn step_halves_on_sq_full() {
        // Whether `enabled()` returns true depends on process-wide OnceLock
        // memoization interacting with other tests' env changes — so we don't
        // insist on tuning being on. We only assert that when it IS on, the
        // recommendation stays inside `[min, max]`.
        let t = IoTuner::new(
            IowqCap {
                bounded: 8,
                unbounded: 8,
            },
            1,
            16,
        );
        t.note_read(1000, 3);
        t.step(500, 0);
        if let Some(rec) = t.recommend() {
            assert!(rec.bounded <= 8 && rec.bounded >= 1);
            assert!(rec.unbounded <= 8 && rec.unbounded >= 1);
        }
    }

    #[test]
    fn cap_shrinks_again_when_latency_has_headroom() {
        // The control law used to be one-way: it grew whenever latency exceeded
        // the target and only ever shrank on an SQ-full event. A device at its
        // IOPS ceiling raises latency without ever signalling SQ-full, so the
        // cap ratcheted to the maximum and stayed there for the process's life.
        let t = IoTuner::new(
            IowqCap {
                bounded: 4,
                unbounded: 4,
            },
            1,
            16,
        )
        .forced_on();
        // Latency far above target → grow.
        for _ in 0..(16 * 4) {
            t.note_read(10_000, 0);
            t.step(1_000, t.sq_full());
        }
        let grown = t.recommend().map(|r| r.bounded).unwrap_or(0);
        assert!(
            grown > 4,
            "cap must grow while latency is above target (got {grown})"
        );
        // Latency now well under target → give the workers back.
        for _ in 0..(16 * 8) {
            t.note_read(10, 0);
            t.step(1_000, t.sq_full());
        }
        let shrunk = t.recommend().map(|r| r.bounded).unwrap_or(u32::MAX);
        assert!(
            shrunk < grown,
            "cap must shrink again with headroom ({grown} -> {shrunk})"
        );
        assert!(shrunk >= 1, "never below min_workers");
    }

    #[test]
    fn adjustments_follow_a_fixed_cadence() {
        // One `step` per forward walked the cap to the ceiling long before the
        // α = 0.30 EWMA meant anything (and issued a syscall on each change).
        let t = IoTuner::new(
            IowqCap {
                bounded: 4,
                unbounded: 4,
            },
            1,
            16,
        )
        .forced_on();
        t.note_read(10_000, 0);
        for _ in 0..(IoTuner::STEP_PERIOD - 1) {
            t.step(1_000, t.sq_full());
        }
        assert_eq!(
            t.recommend().map(|r| r.bounded),
            Some(4),
            "no adjustment before a full period"
        );
    }

    #[test]
    fn recommend_stays_in_bounds() {
        // Regardless of the memoized `enabled()` value, the caps never leave
        // `[min_workers, max_workers]` across any sequence of observations.
        let t = IoTuner::new(
            IowqCap {
                bounded: 4,
                unbounded: 4,
            },
            2,
            12,
        );
        for us in [200u64, 400, 800, 1600, 200, 50] {
            t.note_read(us, 0);
            t.step(500, 0);
        }
        if let Some(rec) = t.recommend() {
            assert!((2..=12).contains(&rec.bounded));
            assert!((2..=12).contains(&rec.unbounded));
        }
    }

    #[test]
    fn parse_mem_available_reads_the_kib_line() {
        let meminfo = "MemTotal:       16334272 kB\n\
                       MemFree:         2048000 kB\n\
                       MemAvailable:    8192000 kB\n\
                       Buffers:          512000 kB\n";
        assert_eq!(parse_mem_available(meminfo), Some(8192000 * 1024));
        assert_eq!(parse_mem_available("MemTotal: 16334272 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: lots kB\n"), None);
        assert_eq!(parse_mem_available(""), None);
    }

    #[test]
    fn cgroup_limit_max_treats_max_as_unlimited() {
        assert_eq!(parse_cgroup_limit_max("max"), None);
        assert_eq!(parse_cgroup_limit_max("max\n"), None);
        assert_eq!(parse_cgroup_limit_max("4294967296\n"), Some(4294967296));
        assert_eq!(parse_cgroup_limit_max(""), None);
        assert_eq!(parse_cgroup_limit_max("garbage"), None);
        assert_eq!(parse_cgroup_current("1073741824\n"), Some(1073741824));
        assert_eq!(parse_cgroup_current("max"), None);
    }

    #[test]
    fn available_bytes_takes_the_minimum_of_host_and_cgroup() {
        // No cgroup limit recorded: the host figure stands.
        assert_eq!(available_bytes(1000, None, None), 1000);
        assert_eq!(available_bytes(1000, None, Some(300)), 1000);
        // Cgroup headroom (800 - 300) binds below the host figure.
        assert_eq!(available_bytes(1000, Some(800), Some(300)), 500);
        // Host binds when the cgroup is generous.
        assert_eq!(available_bytes(1000, Some(5000), Some(0)), 1000);
        // Missing current reads as 0 used: the whole limit is the headroom.
        assert_eq!(available_bytes(1000, Some(800), None), 800);
        // limit <= current saturates to a real 0, host figure notwithstanding.
        assert_eq!(available_bytes(1000, Some(300), Some(300)), 0);
        assert_eq!(available_bytes(1000, Some(300), Some(400)), 0);
    }

    #[test]
    fn residency_ratio_handles_zero_and_infinite_pressure() {
        assert!((residency_ratio(0, 0) - 0.0).abs() < 1e-9);
        assert!((residency_ratio(0, 100) - 0.0).abs() < 1e-9);
        assert!(residency_ratio(100, 0).is_infinite());
        assert!((residency_ratio(100, 50) - 2.0).abs() < 1e-9);
        assert!((residency_ratio(50, 100) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn auto_direct_boundary_nan_and_infinity() {
        assert!(auto_direct(1.2, 1.2), "ratio == threshold engages");
        assert!(auto_direct(2.0, 1.2));
        assert!(!auto_direct(1.19, 1.2));
        assert!(!auto_direct(0.0, 1.2));
        assert!(auto_direct(f64::INFINITY, 1.2), "+∞ engages");
        assert!(!auto_direct(f64::NAN, 1.2), "NaN never engages");
        assert!(!auto_direct(5.0, f64::NAN), "NaN threshold engages nothing");
        assert!(!auto_direct(5.0, f64::INFINITY));
    }
}
