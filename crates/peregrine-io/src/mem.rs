//! Memory hints for hot buffers.
//!
//! [`advise_hugepages`] asks the kernel to back a virtual-address range with
//! transparent huge pages (2 MB on x86_64). It is a soft hint — the kernel may
//! decline, and the mapping stays valid either way, so a failure returns `false`
//! without surfacing an error. On non-Linux it is a no-op that returns `false`.
//!
//! Gated on `COLI_HUGEPAGE` at the call sites (default on). Callers should skip
//! ranges smaller than the huge-page size — a 2 MB hint on a 4 KB buffer buys
//! nothing and just spends a syscall.

/// Advise the kernel to back `[ptr, ptr+len)` with transparent huge pages
/// (`MADV_HUGEPAGE`). No-op on non-Linux or when disabled by env. Returns
/// `true` on kernel-accepted advice, `false` on rejection / disabled / non-Linux.
///
/// # Safety
///
/// `ptr` must be a live allocation of at least `len` bytes, owned by the caller
/// for the duration of the call. The advice does not mutate contents.
pub unsafe fn advise_hugepages(ptr: *mut u8, len: usize) -> bool {
    if len == 0 || ptr.is_null() {
        return false;
    }
    if hugepage_disabled() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        // MADV_HUGEPAGE requires a page-aligned start; if it isn't, EINVAL and
        // we return false. Do NOT widen backwards — the pages before `ptr` may
        // belong to a different allocation, and MADV_HUGEPAGE / _DONTNEED
        // silently apply to those too (with _DONTNEED being actively
        // destructive). So narrow the range to whole pages *inside*
        // `[ptr, ptr+len)`.
        let (base, adj_len) = narrow_to_full_pages(ptr, len);
        if adj_len == 0 {
            return false;
        }
        // SAFETY: `[base, base+adj_len)` is a subset of the caller-owned range.
        let rc = unsafe { libc::madvise(base as *mut libc::c_void, adj_len, libc::MADV_HUGEPAGE) };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (_ptr, _len) = (ptr, len); // hint doesn't exist off-Linux; documented no-op
        false
    }
}

/// Narrow `[ptr, ptr+len)` to the largest subrange whose start and end are
/// both aligned to the 4 KB page. Returns `(base, len_in_bytes)`; `len_in_bytes`
/// is 0 when there is no full page inside the range (which is when the caller
/// should skip the advice entirely).
#[cfg(target_os = "linux")]
/// The kernel's page size, read once from `sysconf(_SC_PAGESIZE)`.
///
/// Hard-coding 4096 is right on x86_64 and wrong on plenty of Linux boxes this
/// engine is meant to run on: aarch64 kernels are commonly built with 16 KB or
/// 64 KB pages (RHEL/CentOS aarch64 ships 64 KB) and ppc64le uses 64 KB. Two
/// things then break *silently*, which is why this is a function and not a
/// constant:
///
/// - `/proc/self/statm` is denominated in kernel pages, so an RSS guard that
///   multiplies by 4096 understates by up to 16x and never fires.
/// - `madvise` wants a page-aligned start, so a merely-4096-aligned one is
///   rejected with `EINVAL` and the hugepage hint quietly stops working.
pub fn page_size() -> usize {
    #[cfg(target_os = "linux")]
    {
        static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            // SAFETY: `sysconf` takes no pointers, mutates no caller state, and
            // is documented thread-safe.
            let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            // A negative return means the name is unsupported. A non-power-of-two
            // would break the mask arithmetic in `narrow_to_full_pages`, so it is
            // rejected rather than trusted: 4096 is wrong on such a kernel but it
            // is *safely* wrong, where a bad mask is not.
            let n = usize::try_from(n).unwrap_or(0);
            if n > 0 && n.is_power_of_two() {
                n
            } else {
                4096
            }
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        4096
    }
}

fn narrow_to_full_pages(ptr: *mut u8, len: usize) -> (usize, usize) {
    let page = page_size();
    let start = ptr as usize;
    let end = start.saturating_add(len);
    let aligned_start = (start + page - 1) & !(page - 1);
    let aligned_end = end & !(page - 1);
    if aligned_start >= aligned_end {
        (aligned_start, 0)
    } else {
        (aligned_start, aligned_end - aligned_start)
    }
}

/// Advise the kernel that `[ptr, ptr+len)` will not be needed soon
/// (`MADV_DONTNEED`) — releases anonymous pages back to the OS, and drops
/// page-cache references for file-backed pages. Called on the tail of streamed
/// buffers to keep RSS flat under long-running workloads. Same failure/no-op
/// semantics as [`advise_hugepages`].
///
/// # Safety
///
/// Same constraints as [`advise_hugepages`]. Note that on file-backed mappings
/// `MADV_DONTNEED` is destructive to dirty writes; only call on read-only or
/// throw-away buffers.
pub unsafe fn advise_dontneed(ptr: *mut u8, len: usize) -> bool {
    if len == 0 || ptr.is_null() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        // Narrow to whole pages inside the range — see the caveat on
        // [`advise_hugepages`]. DONTNEED is destructive on anonymous pages, so
        // widening to the enclosing pages (which may belong to another
        // allocation) would silently corrupt it.
        let (base, adj_len) = narrow_to_full_pages(ptr, len);
        if adj_len == 0 {
            return false;
        }
        // SAFETY: `[base, base+adj_len)` is a subset of the caller-owned range.
        let rc = unsafe { libc::madvise(base as *mut libc::c_void, adj_len, libc::MADV_DONTNEED) };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (_ptr, _len) = (ptr, len); // hint doesn't exist off-Linux; documented no-op
        false
    }
}

/// Whether the hugepage hint is disabled by env. Cheap to call; not memoized
/// because the env may change between processes and callers only ask on rare
/// paths (allocation, ring registration).
pub fn hugepage_disabled() -> bool {
    std::env::var_os("COLI_HUGEPAGE").is_some_and(|v| v == "0")
}

/// Safe slice wrapper for [`advise_hugepages`]. The slice's lifetime bounds
/// the call, so no aliasing/UAF concern. Callers should only bother for slices
/// at least one huge page long (2 MB on x86_64) — smaller ones don't benefit.
pub fn advise_hugepages_slice(slice: &mut [u8]) -> bool {
    let len = slice.len();
    if len == 0 {
        return false;
    }
    // SAFETY: the mutable slice is live for the duration of the call and points
    // into an allocation the caller owns; advice is read-only from our viewpoint.
    unsafe { advise_hugepages(slice.as_mut_ptr(), len) }
}

/// Safe slice wrapper for [`advise_dontneed`]. Same constraints; only call on
/// throw-away or read-only buffers (see the raw function's caveat).
pub fn advise_dontneed_slice(slice: &mut [u8]) -> bool {
    let len = slice.len();
    if len == 0 {
        return false;
    }
    // SAFETY: as above.
    unsafe { advise_dontneed(slice.as_mut_ptr(), len) }
}

/// What [`wire_resident`] did, so a caller can report it honestly rather than
/// claiming a guarantee the kernel did not give.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wired {
    /// Not asked for (`COLI_MLOCK` unset), or not Linux.
    Skipped,
    /// The resident set is wired. `bytes` is `VmLck` read back from
    /// `/proc/self/status` — the kernel's number, not ours.
    Locked { bytes: u64 },
    /// The kernel refused. `limit` is the `RLIMIT_MEMLOCK` soft limit, because
    /// that is almost always the reason and the message is useless without it.
    Refused { errno: i32, limit: u64 },
}

/// Wire the process's *current* resident pages into RAM (`mlockall(MCL_CURRENT)`),
/// so the kernel cannot page out the model trunk under later memory pressure.
///
/// **This does not raise the memory ceiling; it removes variance.** A streaming MoE
/// engine spends its life with a large resident trunk and a cache sized to whatever
/// is left, which is precisely the shape that invites the kernel to reclaim trunk
/// pages to grow the page cache — and every reclaimed trunk page is re-read on the
/// next token, at disk speed, in the middle of the critical path. Wiring the trunk
/// makes that impossible. It cannot make a model that does not fit, fit; a machine
/// that was going to swap will now fail honestly instead, which is the better of the
/// two outcomes.
///
/// **`MCL_CURRENT` and deliberately not `MCL_FUTURE`.** Called after the resident
/// weights are loaded and before the warm cache fills, it wires the trunk and leaves
/// every later allocation — cache slabs, KV, streaming buffers — ordinary reclaimable
/// memory. That asymmetry is the entire point: the cache is *supposed* to be the part
/// the kernel can take back. `MCL_FUTURE` would wire the cache too and convert a
/// gentle slowdown into an allocation failure.
///
/// Opt-in via `COLI_MLOCK=1`, because it needs `RLIMIT_MEMLOCK` headroom that most
/// desktop defaults do not grant. Best-effort: a refusal is reported, never fatal.
pub fn wire_resident() -> Wired {
    if !matches!(std::env::var("COLI_MLOCK").as_deref(), Ok("1") | Ok("true")) {
        return Wired::Skipped;
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `mlockall` takes no pointers and mutates no process memory; it
        // only changes the paging policy of the existing address space.
        let rc = unsafe { libc::mlockall(libc::MCL_CURRENT) };
        if rc == 0 {
            return Wired::Locked {
                bytes: vm_locked_bytes().unwrap_or(0),
            };
        }
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        Wired::Refused {
            errno,
            limit: memlock_limit(),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        Wired::Skipped
    }
}

/// `VmLck` from `/proc/self/status`, in bytes — how much the kernel says is wired.
/// Read back rather than assumed, because `mlockall` succeeding does not by itself
/// say how much it locked.
#[cfg(target_os = "linux")]
fn vm_locked_bytes() -> Option<u64> {
    let status = crate::read_proc_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmLck:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// The `RLIMIT_MEMLOCK` soft limit in bytes, `u64::MAX` for unlimited.
#[cfg(target_os = "linux")]
fn memlock_limit() -> u64 {
    // SAFETY: `getrlimit` writes into the provided, fully-owned struct.
    unsafe {
        let mut rl: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) == 0 {
            // `rlim_t` is `u64` on glibc/linux-gnu; kept unannotated so a target
            // where it is narrower widens implicitly rather than being cast.
            rl.rlim_cur
        } else {
            0
        }
    }
}

/// Whether NUMA pinning and binding are enabled (`COLI_NUMA_PIN=1`).
///
/// **The single definition of what that knob means.** It used to be parsed at
/// five sites in two crates with two different polarities: the two *policy*
/// sites treated it as opt-in (`=1` enables, matching the documented default of
/// off) and the two *primitives* treated it as opt-out (`=0` disables, so unset
/// allowed them). That was not a live bug — each primitive has exactly one
/// caller and each caller gates on `=1` first — but the inner guards failed
/// **open**: a future caller that forgot to gate would have pinned threads on a
/// box whose operator had never asked for it, and the documentation says the
/// default is off.
///
/// Read per call rather than latched: this is decided at boot in practice, and
/// a `OnceLock` here would only make an in-process A/B compare an arm with
/// itself.
pub fn numa_pin_enabled() -> bool {
    matches!(
        std::env::var("COLI_NUMA_PIN").as_deref(),
        Ok("1") | Ok("true")
    )
}

/// Pin the *current* thread to a single logical CPU. Best-effort: returns
/// `true` on kernel-accepted binding, `false` on rejection / non-Linux. No-op
/// unless [`numa_pin_enabled`].
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: u32) -> bool {
    if !numa_pin_enabled() {
        return false;
    }
    // `CPU_SET` indexes the fixed-size `cpu_set_t` bit array without any bounds
    // check of its own, so a cpu id at or past its capacity would be an
    // out-of-bounds write. Reachable on very large hosts and from sparse sysfs
    // cpu ids, and this function's contract is "best effort, false when it
    // cannot pin".
    const CPU_SETSIZE_BITS: u32 = (8 * std::mem::size_of::<libc::cpu_set_t>()) as u32;
    if cpu >= CPU_SETSIZE_BITS {
        return false;
    }
    // SAFETY: `cpu_set_t` is initialized via `CPU_ZERO`; `cpu` is bounds-checked
    // above, so we set exactly one in-range bit, and the syscall reads (not
    // owns) the set. The syscall is documented thread-safe.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu as usize, &mut set);
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        rc == 0
    }
}

/// No affinity syscall exists off Linux, so nothing is ever pinned. The
/// signature is cfg-split (rather than binding the argument away in the body)
/// so the unused parameter is declared as such.
#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu: u32) -> bool {
    false
}

/// The NUMA node the calling thread is currently running on, from
/// `sched_getcpu(3)` + the topology probe. `None` on non-Linux, on syscall
/// failure, or when the CPU isn't in any discovered node (shouldn't happen on
/// a well-formed sysfs).
pub fn current_numa_node() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sched_getcpu takes no pointers; returns the current CPU or -1.
        let cpu = unsafe { libc::sched_getcpu() };
        if cpu < 0 {
            return None;
        }
        let cpu = cpu as u32;
        crate::topo::snapshot()
            .numa
            .iter()
            .find(|n| n.cpus.contains(&cpu))
            .map(|n| n.id)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// NUMA-bind a freshly-allocated large buffer to the calling thread's current
/// node — the "first-touch made explicit" policy for the streaming landing
/// buffers, so a ring thread's DMA targets live on its own node. Opt-in
/// (`COLI_NUMA_PIN=1`), multi-node only, and only worth it for buffers ≥ 2 MB.
/// Best-effort: any failure leaves the default first-touch policy in place.
///
/// # Safety
///
/// Same contract as [`mbind_to_node`]: `[ptr, ptr+len)` must be a live,
/// caller-owned allocation.
pub unsafe fn bind_local_if_enabled(ptr: *mut u8, len: usize) -> bool {
    if len < 2 * 1024 * 1024 {
        return false;
    }
    if !numa_pin_enabled() {
        return false;
    }
    if !crate::topo::snapshot().multi_numa() {
        return false; // single node — binding is a no-op with syscall cost
    }
    let Some(node) = current_numa_node() else {
        return false;
    };
    // SAFETY: forwarded caller contract.
    unsafe { mbind_to_node(ptr, len, node) }
}

/// Single-word NUMA nodemask covering nodes `0..64`. Returns `None` for
/// `node >= 64` so callers decline rather than passing an empty nodemask.
#[cfg(any(target_os = "linux", test))]
fn node_mask(node: u32) -> Option<u64> {
    (node < 64).then(|| 1u64 << node)
}

/// Bind `[ptr, ptr+len)` to a specific NUMA node (`MPOL_BIND`). Best-effort;
/// returns `false` on rejection / non-Linux / disabled / `node >= 64`.
///
/// # Safety
///
/// `ptr` must be a live allocation of at least `len` bytes owned by the caller
/// for the duration of the call. Only bind ranges you own — a shared mapping
/// gets its policy stomped.
pub unsafe fn mbind_to_node(ptr: *mut u8, len: usize, node: u32) -> bool {
    if len == 0 || ptr.is_null() {
        return false;
    }
    if !numa_pin_enabled() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        // MPOL_BIND == 2. `mbind` isn't in libc — call it via `syscall`.
        const MPOL_BIND: libc::c_ulong = 2;
        // One u64 covers nodes 0..64; passing an empty mask for node >= 64
        // asks the kernel for a bogus policy instead of declining.
        let Some(mask) = node_mask(node) else {
            return false;
        };
        // SAFETY: caller guarantees the range; the syscall reads `mask` as a
        // 64-bit unsigned; passing a bit width of 64 tells the kernel we only
        // supply one u64.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_mbind,
                ptr as usize,
                len,
                MPOL_BIND,
                (&mask as *const u64) as usize,
                64u64, // maxnode: 64 bits of mask
                0u64,  // flags
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (_ptr, _len, _node) = (ptr, len, node); // mbind doesn't exist off-Linux; documented no-op
        false
    }
}

/// This process's memory envelope as the kernel reports it in
/// `/proc/self/status`: current resident set (`VmRSS`), its high-water mark
/// (`VmHWM`, the figure an OOM post-mortem needs and `statm` cannot give), and
/// swapped-out bytes (`VmSwap`). Each `None` when absent or unreadable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcMemory {
    pub rss_bytes: Option<u64>,
    pub peak_rss_bytes: Option<u64>,
    pub swap_bytes: Option<u64>,
}

/// One `kB` field (`VmRSS:   1234 kB`) of a `/proc/<pid>/status` text, in bytes.
pub fn parse_proc_status_kib(status: &str, field: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        let rest = line.strip_prefix(field)?.strip_prefix(':')?;
        let mut it = rest.split_whitespace();
        let n: u64 = it.next()?.parse().ok()?;
        match it.next() {
            Some("kB") | None => Some(n.saturating_mul(1024)),
            Some(_) => None,
        }
    })
}

/// [`ProcMemory`] from a `/proc/<pid>/status` text.
pub fn parse_proc_memory(status: &str) -> ProcMemory {
    ProcMemory {
        rss_bytes: parse_proc_status_kib(status, "VmRSS"),
        peak_rss_bytes: parse_proc_status_kib(status, "VmHWM"),
        swap_bytes: parse_proc_status_kib(status, "VmSwap"),
    }
}

/// Read this process's [`ProcMemory`]. All-`None` when `/proc` is masked.
pub fn proc_memory() -> ProcMemory {
    match crate::read_proc_string("/proc/self/status") {
        Ok(s) => parse_proc_memory(&s),
        Err(e) => {
            if !matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) {
                crate::note_advisory_err("read /proc/self/status", &e);
            }
            ProcMemory::default()
        }
    }
}

/// Out-of-memory counters of this process's cgroup (v2 `memory.events`):
/// `oom` is how often the limit was hit with reclaim failing, `oom_kill` how
/// many processes the kernel killed for it. A process cannot record its own
/// OOM kill, but a successor — or a sibling server in the same cgroup — can
/// read it here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CgroupOom {
    pub oom: u64,
    pub oom_kill: u64,
}

/// Parse a cgroup-v2 `memory.events` text.
pub fn parse_memory_events(text: &str) -> Option<CgroupOom> {
    let mut out = CgroupOom::default();
    let mut seen = false;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match (it.next(), it.next().and_then(|v| v.parse::<u64>().ok())) {
            (Some("oom"), Some(v)) => {
                out.oom = v;
                seen = true;
            }
            (Some("oom_kill"), Some(v)) => {
                out.oom_kill = v;
                seen = true;
            }
            _ => {}
        }
    }
    seen.then_some(out)
}

/// The cgroup-v2 directory of this process from a `/proc/self/cgroup` text
/// (the `0::<path>` line), under `/sys/fs/cgroup`.
pub fn cgroup_v2_dir(proc_cgroup: &str) -> Option<std::path::PathBuf> {
    let rel = proc_cgroup
        .lines()
        .find_map(|l| l.strip_prefix("0::"))?
        .trim();
    Some(std::path::Path::new("/sys/fs/cgroup").join(rel.trim_start_matches('/')))
}

/// This process's cgroup OOM counters, or `None` without cgroup v2.
pub fn cgroup_oom() -> Option<CgroupOom> {
    let cg = crate::read_proc_string("/proc/self/cgroup").ok()?;
    let dir = cgroup_v2_dir(&cg)?;
    let text = crate::read_proc_string(dir.join("memory.events")).ok()?;
    parse_memory_events(&text)
}

#[cfg(test)]
mod tests {
    #[test]
    fn proc_status_fields_parse_to_bytes() {
        let s = "Name:\tperegrine\nVmPeak:\t  900 kB\nVmHWM:\t    2048 kB\nVmRSS:\t    1024 kB\nVmSwap:\t       0 kB\n";
        let m = super::parse_proc_memory(s);
        assert_eq!(m.rss_bytes, Some(1024 * 1024));
        assert_eq!(m.peak_rss_bytes, Some(2048 * 1024));
        assert_eq!(m.swap_bytes, Some(0));
        // A prefix of another field name must not match (VmRSS vs VmRSSx).
        assert_eq!(
            super::parse_proc_status_kib("VmRSSx: 5 kB\n", "VmRSS"),
            None
        );
        assert_eq!(
            super::parse_proc_memory("Name: x\n"),
            super::ProcMemory::default()
        );
    }

    #[test]
    fn this_process_reports_a_peak_at_least_its_current_rss() {
        let m = super::proc_memory();
        if let (Some(rss), Some(peak)) = (m.rss_bytes, m.peak_rss_bytes) {
            assert!(rss > 0 && peak >= rss, "rss {rss} peak {peak}");
        }
    }

    #[test]
    fn memory_events_and_cgroup_paths_parse() {
        let ev = "low 0\nhigh 0\nmax 12\noom 3\noom_kill 2\noom_group_kill 0\n";
        assert_eq!(
            super::parse_memory_events(ev),
            Some(super::CgroupOom {
                oom: 3,
                oom_kill: 2
            })
        );
        assert_eq!(super::parse_memory_events("low 0\n"), None);
        assert_eq!(
            super::cgroup_v2_dir("12:cpu:/x\n0::/user.slice/app.scope\n"),
            Some(std::path::PathBuf::from(
                "/sys/fs/cgroup/user.slice/app.scope"
            ))
        );
        assert_eq!(
            super::cgroup_v2_dir("0::/\n"),
            Some(std::path::PathBuf::from("/sys/fs/cgroup/"))
        );
        assert_eq!(super::cgroup_v2_dir("3:memory:/legacy\n"), None);
    }
    /// The mask arithmetic in `narrow_to_full_pages` is only correct for a
    /// power-of-two page, and every caller of `page_size` assumes a sane floor.
    /// Both are properties of the value, not of this box, so assert them rather
    /// than asserting 4096 — which is exactly the constant this replaced.
    #[test]
    fn page_size_is_a_sane_power_of_two() {
        let p = super::page_size();
        assert!(p.is_power_of_two(), "page size {p} is not a power of two");
        assert!(p >= 4096, "page size {p} below the 4 KB floor");
        assert!(p <= 1 << 20, "page size {p} implausibly large");
        assert_eq!(
            p,
            super::page_size(),
            "page_size must be stable across calls"
        );
    }

    /// The narrowing must land on real page boundaries and stay *inside* the
    /// caller's range. Widening backwards is the destructive case the function's
    /// own comment warns about (MADV_DONTNEED on a neighbour's pages), so the
    /// containment half of this matters more than the alignment half.
    #[test]
    fn narrowing_stays_inside_the_range_and_lands_on_page_boundaries() {
        let page = super::page_size();
        let mut buf = vec![0u8; page * 4];
        let ptr = buf.as_mut_ptr();
        let base = ptr as usize;
        for &off in &[0usize, 1, 17, 4095] {
            let len = page * 3;
            // SAFETY: `off + len` stays within the 4-page allocation above.
            let start = unsafe { ptr.add(off) };
            let (b, n) = super::narrow_to_full_pages(start, len);
            if n == 0 {
                continue;
            }
            assert_eq!(b % page, 0, "start {b:#x} not page-aligned (off {off})");
            assert_eq!(n % page, 0, "len {n} not a page multiple (off {off})");
            assert!(b >= base + off, "narrowed start ran backwards (off {off})");
            assert!(
                b + n <= base + off + len,
                "narrowed end ran past the range (off {off})"
            );
        }
    }

    #[test]
    fn numa_primitives_are_inert_unless_the_knob_is_on() {
        // `COLI_NUMA_PIN` used to be parsed at five sites with two polarities:
        // the policy sites opt-in, the primitives opt-out. Not a live bug — each
        // primitive had exactly one caller and that caller gated first — but the
        // primitives failed *open*, so a future ungated caller would have pinned
        // threads on a box that never asked, against a documented default of
        // off.
        //
        // Asserted as a consistency property rather than an absolute one, so it
        // holds whatever the ambient environment is and no test has to mutate
        // it (which this suite forbids): whenever the knob is off, every
        // primitive it governs must decline.
        if numa_pin_enabled() {
            return; // the operator asked for it; nothing to assert here
        }
        assert!(
            !pin_current_thread(0),
            "pinning must decline while COLI_NUMA_PIN is off"
        );
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        // SAFETY: `buf` is a live, exclusively-owned allocation for this call.
        let bound = unsafe { bind_local_if_enabled(buf.as_mut_ptr(), buf.len()) };
        assert!(
            !bound,
            "NUMA binding must decline while COLI_NUMA_PIN is off"
        );
        // SAFETY: same allocation, still exclusively owned.
        let forced = unsafe { mbind_to_node(buf.as_mut_ptr(), buf.len(), 0) };
        assert!(
            !forced,
            "an explicit mbind must decline too — that is the guard that used to fail open"
        );
    }
    use super::*;

    #[test]
    fn advise_on_a_regular_vec_does_not_crash() {
        let mut v = vec![0u8; 1 << 20]; // 1 MB — smaller than a hugepage but valid
                                        // SAFETY: the vec is live for the duration of the call. The bool results
                                        // are informational (kernel may decline the hints) — not asserted.
        unsafe { advise_hugepages(v.as_mut_ptr(), v.len()) };
        unsafe { advise_dontneed(v.as_mut_ptr(), v.len()) };
    }

    #[test]
    fn null_and_zero_len_are_noops() {
        // SAFETY: null / zero-len are the documented no-op cases.
        assert!(!unsafe { advise_hugepages(std::ptr::null_mut(), 0) });
        assert!(!unsafe { advise_dontneed(std::ptr::null_mut(), 100) });
    }

    #[test]
    fn wiring_is_opt_in_and_never_fatal() {
        // Unset (the default) must be `Skipped`, not an attempt: `mlockall` on a
        // desktop `RLIMIT_MEMLOCK` typically fails, and a failure on a path nobody
        // asked for would be noise at best.
        std::env::remove_var("COLI_MLOCK");
        assert_eq!(wire_resident(), Wired::Skipped);
        // Asked for: whatever the kernel says, the call returns rather than aborts.
        // Both outcomes are legitimate here — CI containers usually refuse — so the
        // assertion is on the shape, which is the contract callers depend on.
        std::env::set_var("COLI_MLOCK", "1");
        let w = wire_resident();
        std::env::remove_var("COLI_MLOCK");
        #[cfg(target_os = "linux")]
        assert!(
            matches!(w, Wired::Locked { .. } | Wired::Refused { .. }),
            "COLI_MLOCK=1 on Linux must attempt the lock, got {w:?}"
        );
        #[cfg(not(target_os = "linux"))]
        assert_eq!(
            w,
            Wired::Skipped,
            "there is no mlockall to attempt off Linux"
        );
    }

    #[test]
    fn env_disable_honored() {
        // Not asserting the exact return — only that setting the env is respected
        // and does not panic.
        std::env::set_var("COLI_HUGEPAGE", "0");
        assert!(hugepage_disabled());
        std::env::remove_var("COLI_HUGEPAGE");
        assert!(!hugepage_disabled());
    }

    #[test]
    fn node_mask_rejects_nodes_beyond_u64() {
        assert_eq!(super::node_mask(0), Some(1));
        assert_eq!(super::node_mask(63), Some(1u64 << 63));
        assert_eq!(super::node_mask(64), None);
        assert_eq!(super::node_mask(u32::MAX), None);
    }
}
