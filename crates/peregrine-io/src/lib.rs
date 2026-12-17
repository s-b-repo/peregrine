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
/// default `ring`; `direct` or `0` restores a plain `read(2)`).
///
/// The knob exists because this is the one place where "all I/O is io_uring" is
/// a cost rather than a win. procfs and sysfs files are synthetic — `stat`
/// reports 0 bytes and the kernel cannot take io_uring's non-blocking fast path
/// on them, so every such read is punted to an io-wq worker. Two callers are on
/// warm paths (the RSS guard reads `/proc/self/statm` every few tokens, the
/// energy meter reads RAPL per sample), which is exactly where that extra
/// thread hand-off is worth being able to switch off and measure.
pub fn procfs_via_ring() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        !matches!(
            std::env::var("COLI_IO_PROCFS").as_deref(),
            Ok("direct") | Ok("0")
        )
    })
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
    CacheHit, CompressedSlab, ExpertSlab, PreparedInsert, ResidencyHint, WarmCache, PIN_PRIORITY,
};

/// Cap glibc's per-thread malloc arenas (`M_ARENA_MAX=2`) so the many worker
/// threads streaming ~18.9 MB expert buffers don't inflate RSS through arena
/// fragmentation — the reason the engine otherwise needs `MALLOC_ARENA_MAX=2` in
/// the environment. Call **once at process start**, before spawning the I/O and
/// compute worker pools. Returns whether the cap was applied; a no-op (`false`)
/// when the user already set `MALLOC_ARENA_MAX`, set `COLI_NO_ARENA_CAP`, or off
/// glibc. This is the pragmatic form of B2's goal; a reusable landing-buffer pool
/// (bounding the allocations themselves) is blocked by expert bytes being consumed
/// into `QtWeight`, and buys little on top of this arena cap.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn cap_malloc_arenas() -> bool {
    if std::env::var_os("MALLOC_ARENA_MAX").is_some()
        || std::env::var_os("COLI_NO_ARENA_CAP").is_some()
    {
        return false; // respect an explicit user setting / opt-out
    }
    // SAFETY: `mallopt` is a thread-safe glibc tuning call; `M_ARENA_MAX` bounds the
    // number of allocation arenas. Returns 1 on success.
    unsafe { libc::mallopt(libc::M_ARENA_MAX, 2) == 1 }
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
}
