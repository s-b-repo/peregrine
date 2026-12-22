//! colibrì expert streaming (M2): the I/O lane.
//!
//! - [`ring`] — batched positioned reads. On Linux, io_uring drives a whole ring
//!   of expert-slab reads with one enter syscall (the "reduce syscalls" goal);
//!   [`ring::pread_many`] is the portable fallback and correctness oracle.
//! - [`cache`] — the per-layer LRU expert cache (RAM warm tier).
//! - [`warmcache`] — the byte-budgeted `(layer,expert)` warm cache the concurrent
//!   scheduler consults before streaming (holds raw quantized bytes → hits are
//!   bit-identical to a fresh stream).
//! - [`tier`] — the LFRU hot-store eviction/promotion policy (`c/tier.h`).
//!
//! The concurrent hand-off between this lane and the CPU/GPU compute lanes is
//! the M4 scheduler.

// tier.h is ported with explicit expert-index loops for line-by-line parity.
// Quality gates: io_uring submission is the only (irreducible) `unsafe` here; no
// panicking error handling in library code.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

/// Report a failed best-effort operation (advisory kernel hints, cleanup,
/// shutdown signalling). Such failures are correctness-neutral by design —
/// they must never abort inference — but they should not vanish either:
/// set `COLI_DEBUG=1` to surface them on stderr.
pub fn note_advisory_err(op: &str, err: &dyn std::fmt::Display) {
    if debug_enabled() {
        eprintln!("[peregrine advisory] {op}: {err}");
    }
}

/// `COLI_DEBUG`, resolved once: advisory reporting sits on failure paths
/// across the whole engine, and re-checking the environment per failure was
/// a syscall-shaped cost for a process-lifetime constant. Startup knob —
/// set it before launch (the usual way it is set).
fn debug_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("COLI_DEBUG").is_some())
}

/// Whether `/proc` and `/sys` reads go through the ring (`COLI_IO_PROCFS`,
/// default `direct`; `ring` or `1` opts in to io_uring).
///
/// procfs and sysfs files are synthetic — `stat` reports 0 bytes and the kernel
/// cannot take io_uring's non-blocking fast path on them, so routing them
/// through a depth-1 ring punts every read to an io-wq worker. Direct `read(2)`
/// avoids both ring creation/teardown and the worker bounce on warm paths (the
/// RSS guard reading `/proc/self/statm`, the energy meter reading RAPL).
fn parse_procfs_via_ring(val: Option<&str>) -> bool {
    matches!(val, Some("ring") | Some("1"))
}

pub fn procfs_via_ring() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| parse_procfs_via_ring(std::env::var("COLI_IO_PROCFS").ok().as_deref()))
}

/// Read a `/proc` or `/sys` file as a `String`, honouring [`procfs_via_ring`].
/// The single entry point every synthetic-file reader in the workspace uses, so
/// the knob has one meaning everywhere.
pub fn read_proc_string(path: impl AsRef<std::path::Path>) -> std::io::Result<String> {
    let path = path.as_ref();
    if procfs_via_ring() {
        let bytes = ring::read_file_seq(path)?;
        // Synthetic files are kernel-formatted ASCII; a lossy decode cannot
        // change a parse that already only looks at digits and field names.
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    } else {
        std::fs::read_to_string(path)
    }
}

pub mod cache;
pub mod geometry;
pub mod latency;
pub mod mem;
pub mod perf;
pub mod ring;
pub mod sensors;
pub mod slab;
pub mod tier;
pub mod topo;
pub mod warmcache;

pub use cache::ExpertCache;
pub use mem::{
    advise_dontneed, advise_dontneed_slice, advise_hugepages, advise_hugepages_slice,
    bind_local_if_enabled, current_numa_node, hugepage_disabled, mbind_to_node, numa_pin_enabled,
    page_size, pin_current_thread, wire_resident, Wired,
};
pub use perf::PerfCounter;
pub use ring::{
    fadvise_many, mmap_many, pread_many, pread_many_threaded, probe_direct, pwrite_many, read_file,
    read_file_seq, read_region, write_file, OwnedReadReq, Reactor, ReadReq, RegionDone, WriteReq,
    FADV_DONTNEED, FADV_WILLNEED,
};
pub use sensors::{energy_uj, max_temp_c, EnergyMeter};
pub use slab::{
    align_down, align_up, pin_hook_installed, set_pin_hook, AlignedBuf, Bytes, SlabHandle,
    SlabPool, ALIGN,
};
pub use tier::{decay, lfru_score, pick_lfru, pick_swap, Swap};
pub use warmcache::{
    CacheHit, CacheHitArc, CompressedSlab, ExpertSlab, PreparedInsert, ResidencyHint, WarmCache,
    PIN_PRIORITY,
};

/// Cap glibc's per-thread malloc arenas (`M_ARENA_MAX=2`) and pin
/// `M_MMAP_THRESHOLD` (2 MiB) so the many worker threads streaming ~19 MB
/// expert buffers return freed slabs to the OS via `munmap` instead of letting
/// glibc's dynamic mmap threshold ratchet up to 32 MiB and trap them in arenas.
///
/// **Single-threaded precondition**: `mallopt(3)` is documented MT-Unsafe
/// (`const:mallopt`), so callers **must** invoke this once at process startup
/// before spawning Tokio, I/O, or compute threads. Returns whether the arena
/// cap was applied; a no-op (`false`) when `MALLOC_ARENA_MAX` or
/// `COLI_NO_ARENA_CAP` is set, or off glibc. `M_MMAP_THRESHOLD` is left
/// untouched when `MALLOC_MMAP_THRESHOLD_` is set.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn cap_malloc_arenas() -> bool {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some()
        || std::env::var_os("COLI_NO_ARENA_CAP").is_some()
    {
        return false; // respect an explicit user setting / opt-out
    }
    // SAFETY: `mallopt(3)` is MT-Unsafe (`const:mallopt`); caller must invoke
    // once at process startup before spawning threads. `M_ARENA_MAX` bounds
    // arena count, and `M_MMAP_THRESHOLD` disables dynamic ratcheting so
    // >=2 MiB allocations are mmap'd and munmap'd directly.
    unsafe {
        if std::env::var_os("MALLOC_MMAP_THRESHOLD_").is_none() {
            let rc = libc::mallopt(libc::M_MMAP_THRESHOLD, 2 * 1024 * 1024);
            if rc != 1 {
                note_advisory_err("mallopt(M_MMAP_THRESHOLD, 2MiB)", &"returned 0");
            }
        }
        libc::mallopt(libc::M_ARENA_MAX, 2) == 1
    }
}

/// Non-glibc: no per-thread arenas to cap.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn cap_malloc_arenas() -> bool {
    false
}

#[cfg(test)]
mod arena_tests {
    #[test]
    fn cap_malloc_arenas_runs() {
        // Must link and run without panicking; the boolean result depends on the
        // platform and environment (so it is not asserted).
        super::cap_malloc_arenas();
    }

    #[test]
    fn procfs_via_ring_defaults_direct() {
        assert!(!super::parse_procfs_via_ring(None));
        assert!(!super::parse_procfs_via_ring(Some("direct")));
        assert!(!super::parse_procfs_via_ring(Some("0")));
        assert!(!super::parse_procfs_via_ring(Some("")));
        assert!(super::parse_procfs_via_ring(Some("ring")));
        assert!(super::parse_procfs_via_ring(Some("1")));
    }
}
