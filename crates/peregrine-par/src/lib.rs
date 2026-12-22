//! peregrine-par — a tiny **persistent** scoped worker pool for data-parallel,
//! **bit-identical** compute.
//!
//! `std::thread::scope` spawns fresh threads per call; a batched forward runs
//! ~200+ small parallel ops (2 norms + 1 attention per layer × ~78 layers), so
//! per-op spawn overhead would dominate the small batches decode uses. This pool
//! parks a fixed set of threads once and dispatches disjoint index sub-ranges to
//! them with a **cache-line-aligned generation-counter fork-join barrier**, zero
//! per-call heap allocations, adaptive spin-wait before condvar/futex park, and
//! dynamic atomic chunk-stealing so fast P-cores naturally absorb more work
//! than slower E-cores on hybrid CPUs (e.g., Alder Lake 2P+8E).
//!
//! The calling thread participates as **worker 0**, so a `W`-worker pool spawns
//! only `W - 1` background threads (no oversubscribed `W + 1` runnable threads).
//!
//! Soundness of the one lifetime-erasing `unsafe` (handing workers a pointer to
//! a borrowed closure): the dispatcher does not return until every dispatched
//! worker has published `done_gen == cur_gen` (`Release` → `Acquire`), so every
//! worker's deref of the closure *happens-before* the dispatcher's stack frame —
//! which owns the closure — can unwind. The closure is `Sync`, bounding the
//! concurrent shared reads; workers only read through it, and all writes go to
//! **disjoint** output rows/slots, so there is no data race.
//!
//! Determinism: each `par_*` runs the caller's `Fn` over disjoint indices with no
//! cross-index reduction, so the result is **bit-identical to a serial loop**
//! regardless of how work is scheduled — the property the model crate's
//! `parallel_matches_serial` tests assert exactly (`f32::to_bits`).
//!
//! `std`-only: no `crossbeam`/`rayon`/`libc` dependency. In release
//! (`panic = "abort"`) a panicking task aborts loudly; in debug the
//! `catch_unwind` net turns it into a re-raised panic on the dispatcher, never
//! a deadlock.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

/// Default parallel-eligibility gates (below these `n`, run serial — the barrier
/// isn't worth it). Centralized so the whole engine tunes in one place.
pub const PAR_ROWS_MIN: usize = 4;
pub const PAR_ATTN_MIN: usize = 2;
pub const PAR_MOE_MIN: usize = 2;
pub const PAR_MATMUL_MIN: usize = 8;

/// Fast spins before reading `Instant::now()` (avoids vDSO calls on bursty
/// dispatches) and adaptive spin budget before parking on the condvar/futex.
const SPIN_FAST_ITERS: u32 = 256;
const SPIN_CHECK_MASK: u32 = 255;
const SPIN_BUDGET_US: u64 = 150;
/// Spins on the join barrier before yielding to the OS scheduler (protects
/// against starving a preempted E-core worker if the host is busy).
const BARRIER_YIELD_ITERS: u32 = 4096;

/// Cache-line-aligned wrapper preventing false sharing across P/E cores.
#[repr(align(64))]
struct Aligned<T>(T);

/// Advisory-failure note for this std-only crate (it deliberately has no
/// dependency on `peregrine-io`'s shared reporter): visible with COLI_DEBUG=1.
fn note_advisory(msg: &str) {
    if std::env::var_os("COLI_DEBUG").is_some() {
        eprintln!("[peregrine advisory] {msg}");
    }
}

thread_local! {
    /// True on the pool's own worker threads and on the caller while executing
    /// as worker 0, so a *nested* `par_*` (e.g. an expert's matmul inside a
    /// parallel MoE) runs serial instead of dispatching — which would deadlock
    /// a fixed pool (or self-deadlock on `dispatch_mu`).
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores `IN_POOL` on scope exit (including unwind on debug builds).
struct InPoolGuard(bool);

impl InPoolGuard {
    #[inline]
    fn enter() -> InPoolGuard {
        let prev = IN_POOL.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        InPoolGuard(prev)
    }
}

impl Drop for InPoolGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.0;
        IN_POOL.with(|c| c.set(prev));
    }
}

/// A `Send`, lifetime-erased raw pointer to a borrowed `dyn Fn(usize) + Sync`.
/// Soundness discharged by the barrier in [`Pool::run_job`] (every deref
/// happens-before the pointee's frame unwinds) and the `Sync` bound on the pointee.
#[derive(Clone, Copy)]
struct TaskPtr(*const (dyn Fn(usize) + Sync + 'static));
// SAFETY: see the type doc — barrier + `Sync` pointee make cross-thread `&`-access sound.
unsafe impl Send for TaskPtr {}
// SAFETY: see the type doc — concurrent `&`-reads of a `Sync` closure are sound.
unsafe impl Sync for TaskPtr {}

/// Range variant (`Fn(start, end) + Sync`) for [`Pool::par_chunk_steal`].
#[derive(Clone, Copy)]
struct RangeTaskPtr(*const (dyn Fn(usize, usize) + Sync + 'static));
// SAFETY: barrier + `Sync` pointee make cross-thread `&`-access sound.
unsafe impl Send for RangeTaskPtr {}
// SAFETY: concurrent `&`-reads of a `Sync` closure are sound.
unsafe impl Sync for RangeTaskPtr {}

#[derive(Clone, Copy)]
enum JobKind {
    Empty,
    Index(TaskPtr),
    Range(RangeTaskPtr),
}

/// A `Sync` raw base pointer used only to form **disjoint** row sub-slices; the
/// dispatch guarantees each row index runs on exactly one worker, so no two
/// threads ever form overlapping `&mut`.
struct SendPtr<T>(*mut T);
// Manual Clone/Copy so `T` need not be `Copy`.
impl<T> Clone for SendPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
// SAFETY: only disjoint, non-overlapping sub-slices/slots are formed from this
// base (each index dispatched once), so shared `&`-access to the base is sound.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// The base pointer, read via `&self` so a closure captures the whole `SendPtr`
    /// (a `Sync` wrapper) rather than the bare `*mut T` field — Rust 2021 disjoint
    /// closure capture would otherwise grab the field and lose the `Sync` impl.
    #[inline]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Drops the slots [`Pool::par_map`] managed to write when a task panics
/// mid-batch. A panic leaves *gaps* rather than a filled prefix, so the guard
/// consults per-slot flags. Disarmed on the success path, where the returned
/// `Vec` takes ownership of every slot instead.
struct PartialInit<'a, R> {
    ptr: SendPtr<R>,
    filled: &'a [AtomicBool],
    armed: bool,
}

impl<R> Drop for PartialInit<'_, R> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for (i, done) in self.filled.iter().enumerate() {
            if done.load(Ordering::Acquire) {
                // SAFETY: slot `i` was written exactly once, and `set_len` was
                // never reached, so nothing else will ever drop this value.
                unsafe { std::ptr::drop_in_place(self.ptr.get().add(i)) };
            }
        }
    }
}

/// The largest row count `buf_len` elements can hold at `stride` per row — the
/// clamp the raw-slice row/chunk APIs apply to a caller-supplied `n`, so a
/// miscomputed count cannot hand workers slices past the end of the buffer.
#[inline]
fn clamp_rows(n: usize, stride: usize, buf_len: usize) -> usize {
    if stride == 0 {
        return 0;
    }
    n.min(buf_len / stride)
}

/// Hybrid CPU topology read directly from Linux sysfs (`/sys/devices/cpu_core/cpus`
/// and `/sys/devices/cpu_atom/cpus`). No external crate required.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridTopology {
    /// Logical CPU IDs belonging to performance (P) cores.
    pub p_cores: Vec<u32>,
    /// Logical CPU IDs belonging to efficiency (E) cores.
    pub e_cores: Vec<u32>,
}

/// Parse a Linux sysfs CPU list string such as `"0-3"` or `"0,2,4-7"`.
pub fn parse_cpu_list(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = part.split_once('-') {
            match (lo_s.trim().parse::<u32>(), hi_s.trim().parse::<u32>()) {
                (Ok(lo), Ok(hi)) if lo <= hi && hi - lo < 4096 => out.extend(lo..=hi),
                (Ok(_), Ok(_)) => note_advisory(&format!("parse cpu list invalid range '{part}'")),
                (Err(err), _) | (_, Err(err)) => {
                    note_advisory(&format!("parse cpu list range '{part}': {err}"));
                }
            }
        } else {
            match part.parse::<u32>() {
                Ok(cpu) => out.push(cpu),
                Err(err) => note_advisory(&format!("parse cpu list '{part}': {err}")),
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn read_sysfs_cpu_list(path: &str) -> Vec<u32> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_cpu_list(&text),
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                note_advisory(&format!("read {path}: {err}"));
            }
            Vec::new()
        }
    }
}

/// Detect Intel/ARM-style hybrid P-core / E-core CPU lists on Linux.
/// Returns `None` on non-hybrid systems or when the sysfs files are absent.
pub fn hybrid_cpu_topology() -> Option<HybridTopology> {
    #[cfg(target_os = "linux")]
    {
        let p_cores = read_sysfs_cpu_list("/sys/devices/cpu_core/cpus");
        let e_cores = read_sysfs_cpu_list("/sys/devices/cpu_atom/cpus");
        if p_cores.is_empty() && e_cores.is_empty() {
            return None;
        }
        Some(HybridTopology { p_cores, e_cores })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Logical CPU IDs ordered P-cores first, then E-cores (or empty on non-hybrid
/// systems). Useful for worker pinning so low-index workers get P-cores.
pub fn ordered_hybrid_cpus() -> Vec<u32> {
    match hybrid_cpu_topology() {
        Some(t) => {
            let mut out = Vec::with_capacity(t.p_cores.len() + t.e_cores.len());
            out.extend_from_slice(&t.p_cores);
            out.extend_from_slice(&t.e_cores);
            out
        }
        None => Vec::new(),
    }
}

/// Pin the calling OS thread to the given logical CPU set (Linux
/// `sched_setaffinity`, std-only). Returns `true` if the syscall succeeded.
#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_cpus(cpus: &[u32]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    // 128 bytes = 1024 logical CPUs (matches glibc `cpu_set_t`).
    const CPU_SET_BYTES: usize = 128;
    let mut mask = [0u8; CPU_SET_BYTES];
    let mut any = false;
    for &cpu in cpus {
        let idx = cpu as usize;
        let byte = idx / 8;
        if byte < CPU_SET_BYTES {
            mask[byte] |= 1u8 << (idx % 8);
            any = true;
        }
    }
    if !any {
        return false;
    }
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    }
    // SAFETY: `pid == 0` targets the calling thread; `mask` points to a valid
    // initialized 128-byte buffer matching `cpusetsize`.
    unsafe { sched_setaffinity(0, CPU_SET_BYTES, mask.as_ptr()) == 0 }
}

/// Off-Linux stub for [`pin_current_thread_to_cpus`].
#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_to_cpus(_cpus: &[u32]) -> bool {
    false
}

/// Pin the calling OS thread to a single logical CPU.
pub fn pin_current_thread_to_cpu(cpu: u32) -> bool {
    pin_current_thread_to_cpus(&[cpu])
}

/// Pin the calling OS thread to all detected P-cores (hybrid CPUs only).
/// Returns `true` if P-cores were found and `sched_setaffinity` succeeded.
pub fn pin_current_thread_to_p_cores() -> bool {
    match hybrid_cpu_topology() {
        Some(t) if !t.p_cores.is_empty() => pin_current_thread_to_cpus(&t.p_cores),
        _ => false,
    }
}

/// Optional worker-startup hook, run once by each spawned background worker
/// thread (indices `1..workers`) before it starts serving jobs. Set it with
/// [`set_worker_start_hook`] *before* the first pool is built (the global pool
/// is constructed lazily on first `par_*` call).
static WORKER_START_HOOK: OnceLock<fn(usize)> = OnceLock::new();

/// Install a hook run by every spawned pool worker at startup with its worker
/// index (`1..workers`; worker `0` is the calling thread). First caller wins;
/// later calls are ignored (returns whether this call set it).
pub fn set_worker_start_hook(f: fn(usize)) -> bool {
    WORKER_START_HOOK.set(f).is_ok()
}

/// Optional worker→group map for **hierarchical (two-level) dispatch**: group =
/// NUMA node (or socket). When set — `groups[i]` is worker `i`'s group — the
/// dispatcher splits the index range into contiguous per-group blocks sized
/// proportionally to each group's worker count, then workers steal chunks within
/// their own group's block. Bit-identical to flat dispatch (each index still
/// runs exactly once; writes stay disjoint).
static WORKER_GROUPS: OnceLock<Vec<usize>> = OnceLock::new();

/// Install the worker→group map (first caller wins; returns whether set).
pub fn set_worker_groups(groups: Vec<usize>) -> bool {
    WORKER_GROUPS.set(groups).is_ok()
}

/// Plan `(worker, start, end)` range assignments over `0..n` for `w` workers.
/// Retained as the reference partitioning oracle for hierarchical unit tests.
#[cfg(test)]
fn plan_assignments(n: usize, w: usize, groups: Option<&[usize]>) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(w);
    let flat = |out: &mut Vec<(usize, usize, usize)>| {
        let chunk = n.div_ceil(w);
        let mut start = 0usize;
        let mut worker = 0usize;
        while start < n && worker < w {
            let end = (start + chunk).min(n);
            out.push((worker, start, end));
            worker += 1;
            start = end;
        }
    };
    match groups {
        Some(g) if g.len() == w && w > 0 => {
            let mut order: Vec<usize> = Vec::new();
            let mut members: Vec<Vec<usize>> = Vec::new();
            for (i, &gid) in g.iter().enumerate() {
                match order.iter().position(|&x| x == gid) {
                    Some(k) => members[k].push(i),
                    None => {
                        order.push(gid);
                        members.push(vec![i]);
                    }
                }
            }
            let mut sizes: Vec<usize> = members.iter().map(|m| n * m.len() / w).collect();
            let assigned: usize = sizes.iter().sum();
            for (k, s) in sizes.iter_mut().enumerate() {
                if k < n - assigned {
                    *s += 1;
                }
            }
            let mut start = 0usize;
            for (m, &size) in members.iter().zip(&sizes) {
                if size == 0 {
                    continue;
                }
                let block_end = start + size;
                let chunk = size.div_ceil(m.len());
                let mut s = start;
                for &worker in m {
                    if s >= block_end {
                        break;
                    }
                    let e = (s + chunk).min(block_end);
                    out.push((worker, s, e));
                    s = e;
                }
                start = block_end;
            }
        }
        _ => flat(&mut out),
    }
    out
}

/// Per-worker cache-line-isolated generation handshake counters.
struct WorkerCtrl {
    req_gen: Aligned<AtomicU64>,
    done_gen: Aligned<AtomicU64>,
}

/// Per-group atomic steal counter for hierarchical (NUMA) dispatch.
struct GroupRange {
    next: AtomicUsize,
    end: UnsafeCell<usize>,
}

/// Fixed job slot overwritten exclusively by the single thread holding
/// `dispatch_mu` after the previous generation's join barrier has completed.
struct JobSlot {
    kind: JobKind,
    n: usize,
    chunk: usize,
    hierarchical: bool,
    group_scratch_order: Vec<usize>,
    group_scratch_counts: Vec<usize>,
}

struct PoolState {
    dispatch_mu: Mutex<()>,
    park_mu: Mutex<()>,
    park_cv: Condvar,
    sleeping_count: Aligned<AtomicUsize>,
    stop: Aligned<AtomicBool>,
    panicked: Aligned<AtomicBool>,
    next_idx: Aligned<AtomicUsize>,
    gen_counter: UnsafeCell<u64>,
    slot: UnsafeCell<JobSlot>,
    worker_group: Box<[UnsafeCell<usize>]>,
    groups: Box<[Aligned<GroupRange>]>,
    workers: Box<[WorkerCtrl]>,
}

// SAFETY: `dispatch_mu` serializes all dispatcher writes to `gen_counter`,
// `slot`, `worker_group`, and `groups[..].end`. Every worker only reads those
// fields after observing `req_gen == cur_gen` (`Acquire`), and the dispatcher
// waits for `done_gen == cur_gen` (`Acquire`) on every dispatched worker before
// releasing `dispatch_mu`. Thus no concurrent read/write or dangling read exists.
unsafe impl Sync for PoolState {}

/// Lock helper that recovers from poisoning instead of panicking.
#[inline]
fn lock_unpoison(m: &Mutex<()>) -> std::sync::MutexGuard<'_, ()> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Fetch `[start, end)` from `counter` without ever wrapping `usize` even for
/// extreme `chunk` sizes (e.g. `usize::MAX`). Fast-paths `fetch_add` whenever
/// wraparound is mathematically impossible on 64-bit targets.
#[inline]
fn steal_chunk(counter: &AtomicUsize, chunk: usize, limit: usize) -> Option<(usize, usize)> {
    #[cfg(target_pointer_width = "64")]
    let safe_fast = limit <= (1usize << 48) && chunk <= (1usize << 32);
    #[cfg(not(target_pointer_width = "64"))]
    let safe_fast = false;

    let start = if safe_fast {
        let s = counter.fetch_add(chunk, Ordering::Relaxed);
        if s >= limit {
            return None;
        }
        s
    } else {
        loop {
            let cur = counter.load(Ordering::Relaxed);
            if cur >= limit {
                return None;
            }
            let next = cur.saturating_add(chunk);
            if counter
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break cur;
            }
        }
    };
    Some((start, start.saturating_add(chunk).min(limit)))
}

/// Execute chunks belonging to `worker_id` for the currently published job.
///
/// # Safety
/// Caller must hold the generation handshake (`req_gen == g && done_gen < g`
/// for background workers, or hold `dispatch_mu` as worker 0).
#[inline]
unsafe fn execute_job(state: &PoolState, worker_id: usize) {
    let slot = &*state.slot.get();
    let chunk = slot.chunk;
    let kind = slot.kind;
    let hierarchical = slot.hierarchical;
    let n = slot.n;
    let counter: &AtomicUsize;
    let limit: usize;
    if hierarchical {
        let gi = *state.worker_group[worker_id].get();
        let grp = &state.groups[gi].0;
        counter = &grp.next;
        limit = *grp.end.get();
    } else {
        counter = &state.next_idx.0;
        limit = n;
    }
    match kind {
        JobKind::Empty => {}
        JobKind::Index(task) => {
            let f: &(dyn Fn(usize) + Sync) = &*task.0;
            while let Some((start, end)) = steal_chunk(counter, chunk, limit) {
                for i in start..end {
                    f(i);
                }
            }
        }
        JobKind::Range(task) => {
            let f: &(dyn Fn(usize, usize) + Sync) = &*task.0;
            while let Some((start, end)) = steal_chunk(counter, chunk, limit) {
                f(start, end);
            }
        }
    }
}

fn worker_loop(worker_id: usize, state: Arc<PoolState>) {
    if let Some(hook) = WORKER_START_HOOK.get() {
        if catch_unwind(AssertUnwindSafe(|| hook(worker_id))).is_err() {
            note_advisory(&format!("worker {worker_id} start hook panicked"));
        }
    }
    let in_pool = InPoolGuard::enter();
    let ctrl_idx = worker_id - 1;
    let ctrl = &state.workers[ctrl_idx];
    let mut seen_gen = 0u64;
    let mut spins = 0u32;
    let mut spin_start: Option<Instant> = None;

    loop {
        let g = ctrl.req_gen.0.load(Ordering::Acquire);
        if g != seen_gen {
            spins = 0;
            spin_start = None;
            // SAFETY: dispatcher published all job fields before storing
            // `req_gen = g` with `Release`, and will wait for our `done_gen`
            // store before mutating the slot or unwinding `task`.
            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                execute_job(&state, worker_id);
            }));
            if res.is_err() {
                state.panicked.0.store(true, Ordering::Relaxed);
            }
            seen_gen = g;
            ctrl.done_gen.0.store(g, Ordering::Release);
            continue;
        }
        if state.stop.0.load(Ordering::Acquire) {
            break;
        }
        if spins < SPIN_FAST_ITERS {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            continue;
        }
        if spins & SPIN_CHECK_MASK == 0 {
            let now = Instant::now();
            match spin_start {
                None => spin_start = Some(now),
                Some(t0) if now.duration_since(t0).as_micros() >= SPIN_BUDGET_US as u128 => {
                    // Dekker sleep protocol: publish sleeping_count with SeqCst
                    // before re-checking req_gen & stop under park_mu.
                    let mut guard = lock_unpoison(&state.park_mu);
                    state.sleeping_count.0.fetch_add(1, Ordering::SeqCst);
                    fence(Ordering::SeqCst);
                    while ctrl.req_gen.0.load(Ordering::Acquire) == seen_gen
                        && !state.stop.0.load(Ordering::Acquire)
                    {
                        guard = match state.park_cv.wait(guard) {
                            Ok(next) => next,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                    state.sleeping_count.0.fetch_sub(1, Ordering::Relaxed);
                    drop(guard);
                    spins = 0;
                    spin_start = None;
                    continue;
                }
                Some(_) => {}
            }
        }
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
    }
    drop(in_pool);
}

/// A persistent pool of parked worker threads reused across `par_*` calls.
/// The calling thread joins as worker `0`, so only `workers - 1` OS threads
/// are spawned.
pub struct Pool {
    state: Arc<PoolState>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool with `workers` total threads (`>= 1`, including the calling thread
    /// as worker `0`). `workers == 1` spawns no threads and runs every `par_*`
    /// inline — the serial oracle for tests.
    pub fn new(workers: usize) -> Pool {
        let target = workers.max(1);
        let bg_target = target - 1;
        let mut handles = Vec::with_capacity(bg_target);
        let mut ctrl_vec = Vec::with_capacity(bg_target);
        for _ in 0..bg_target {
            ctrl_vec.push(WorkerCtrl {
                req_gen: Aligned(AtomicU64::new(0)),
                done_gen: Aligned(AtomicU64::new(0)),
            });
        }
        let mut worker_group = Vec::with_capacity(target);
        let mut groups = Vec::with_capacity(target);
        for _ in 0..target {
            worker_group.push(UnsafeCell::new(0usize));
            groups.push(Aligned(GroupRange {
                next: AtomicUsize::new(0),
                end: UnsafeCell::new(0),
            }));
        }
        let state = Arc::new(PoolState {
            dispatch_mu: Mutex::new(()),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
            sleeping_count: Aligned(AtomicUsize::new(0)),
            stop: Aligned(AtomicBool::new(false)),
            panicked: Aligned(AtomicBool::new(false)),
            next_idx: Aligned(AtomicUsize::new(0)),
            gen_counter: UnsafeCell::new(0),
            slot: UnsafeCell::new(JobSlot {
                kind: JobKind::Empty,
                n: 0,
                chunk: 1,
                hierarchical: false,
                group_scratch_order: Vec::with_capacity(target),
                group_scratch_counts: Vec::with_capacity(target),
            }),
            worker_group: worker_group.into_boxed_slice(),
            groups: groups.into_boxed_slice(),
            workers: ctrl_vec.into_boxed_slice(),
        });
        let mut spawned = 0usize;
        for i in 1..=bg_target {
            let s = Arc::clone(&state);
            match std::thread::Builder::new()
                .name(format!("peregrine-w{i}"))
                .spawn(move || worker_loop(i, s))
            {
                Ok(h) => {
                    handles.push(h);
                    spawned += 1;
                }
                Err(err) => {
                    note_advisory(&format!("pool spawn worker {i} failed: {err}"));
                    break;
                }
            }
        }
        if spawned < bg_target {
            // Shrink active count by creating a matching state? Never reached in
            // normal runs, and `handles.len()` caps the dispatched worker count.
            // Safety: `self.handles.len()` is always `<= state.workers.len()`,
            // and we dispatch only `1..=self.handles.len()`.
            note_advisory(&format!(
                "pool running with {} workers ({} requested)",
                spawned + 1,
                target
            ));
        }
        Pool { state, handles }
    }

    /// Total worker count including the calling thread (worker `0`).
    #[inline]
    pub fn workers(&self) -> usize {
        1 + self.handles.len()
    }

    /// Core zero-allocation generation-counter fork-join dispatch.
    ///
    /// # Safety
    /// `kind` must reference a `Sync` closure owned by the caller's stack frame
    /// that remains alive until this method returns.
    #[inline]
    unsafe fn run_job(&self, n: usize, min_parallel: usize, chunk_override: usize, kind: JobKind) {
        self.run_job_with_groups(n, min_parallel, chunk_override, None, kind);
    }

    /// Core dispatch accepting an optional group map override (used by tests to
    /// exercise the live hierarchical path without mutating `WORKER_GROUPS`).
    ///
    /// # Safety
    /// `kind` must reference a `Sync` closure owned by the caller's stack frame
    /// that remains alive until this method returns.
    unsafe fn run_job_with_groups(
        &self,
        n: usize,
        min_parallel: usize,
        chunk_override: usize,
        groups_override: Option<&[usize]>,
        kind: JobKind,
    ) {
        if n == 0 {
            return;
        }
        let w = self.workers();
        if w < 2 || n < min_parallel.max(1) || IN_POOL.with(|c| c.get()) {
            let in_pool = InPoolGuard::enter();
            match kind {
                JobKind::Empty => {}
                JobKind::Index(task) => {
                    let f: &(dyn Fn(usize) + Sync) = &*task.0;
                    for i in 0..n {
                        f(i);
                    }
                }
                JobKind::Range(task) => {
                    let f: &(dyn Fn(usize, usize) + Sync) = &*task.0;
                    let step = chunk_override.clamp(1, n);
                    let mut s = 0usize;
                    while s < n {
                        let e = s.saturating_add(step).min(n);
                        f(s, e);
                        s = e;
                    }
                }
            }
            drop(in_pool);
            return;
        }

        let dispatch_guard = lock_unpoison(&self.state.dispatch_mu);
        let active = w.min(n);
        let bg_active = active - 1;
        let chunk = if chunk_override > 0 {
            chunk_override.min(n)
        } else {
            // Dynamic atomic chunk-stealing: ~4 chunks per active worker (capped
            // at 64) keeps atomic RMW overhead tiny while balancing P vs E cores.
            (n / (4 * active)).clamp(1, 64)
        };

        let slot = &mut *self.state.slot.get();
        slot.kind = kind;
        slot.n = n;
        slot.chunk = chunk;
        slot.hierarchical = false;

        let groups_opt = groups_override.or_else(|| WORKER_GROUPS.get().map(|g| g.as_slice()));
        if let Some(g) = groups_opt {
            if g.len() == w && active == w {
                slot.group_scratch_order.clear();
                slot.group_scratch_counts.clear();
                for (wi, &gid) in g.iter().enumerate() {
                    match slot.group_scratch_order.iter().position(|&x| x == gid) {
                        Some(k) => {
                            slot.group_scratch_counts[k] += 1;
                            *self.state.worker_group[wi].get() = k;
                        }
                        None => {
                            let k = slot.group_scratch_order.len();
                            slot.group_scratch_order.push(gid);
                            slot.group_scratch_counts.push(1);
                            *self.state.worker_group[wi].get() = k;
                        }
                    }
                }
                let ng = slot.group_scratch_order.len();
                // Align group boundaries to `chunk` for `JobKind::Range` (preserves
                // cache-line/chunk alignment across NUMA groups); use u128 math so
                // `total * count` cannot overflow.
                let align_to_chunk = matches!(kind, JobKind::Range(_)) && chunk > 1;
                let total_units = if align_to_chunk { n.div_ceil(chunk) } else { n };
                let mut assigned = 0usize;
                for k in 0..ng {
                    let part = ((total_units as u128) * (slot.group_scratch_counts[k] as u128)
                        / (w as u128)) as usize;
                    assigned += part;
                }
                let rem = total_units - assigned;
                let mut unit_start = 0usize;
                for k in 0..ng {
                    let units = ((total_units as u128) * (slot.group_scratch_counts[k] as u128)
                        / (w as u128)) as usize
                        + usize::from(k < rem);
                    let unit_end = unit_start + units;
                    let (start, end) = if align_to_chunk {
                        (
                            unit_start.saturating_mul(chunk).min(n),
                            unit_end.saturating_mul(chunk).min(n),
                        )
                    } else {
                        (unit_start, unit_end)
                    };
                    self.state.groups[k].0.next.store(start, Ordering::Relaxed);
                    *self.state.groups[k].0.end.get() = end;
                    unit_start = unit_end;
                }
                slot.hierarchical = true;
            }
        }
        if !slot.hierarchical {
            self.state.next_idx.0.store(0, Ordering::Relaxed);
        }
        self.state.panicked.0.store(false, Ordering::Relaxed);

        let cur_ptr = self.state.gen_counter.get();
        let next_gen = (*cur_ptr).wrapping_add(1).max(1);
        *cur_ptr = next_gen;

        for idx in 0..bg_active {
            self.state.workers[idx].req_gen.0.store(next_gen, Ordering::Release);
        }
        fence(Ordering::SeqCst);
        if bg_active > 0 && self.state.sleeping_count.0.load(Ordering::Acquire) > 0 {
            let guard = lock_unpoison(&self.state.park_mu);
            self.state.park_cv.notify_all();
            drop(guard);
        }

        // Caller joins as worker 0 (with IN_POOL guard so nested par_* runs serial,
        // and catch_unwind so a caller panic still reaches the join barrier).
        let inline_res = {
            let in_pool = InPoolGuard::enter();
            let res = catch_unwind(AssertUnwindSafe(|| {
                execute_job(&self.state, 0);
            }));
            drop(in_pool);
            res
        };

        // Join barrier: wait until every dispatched background worker publishes
        // `done_gen == next_gen`. Returning early would dangle `kind`'s pointer.
        for idx in 0..bg_active {
            let mut wait_spins = 0u32;
            while self.state.workers[idx].done_gen.0.load(Ordering::Acquire) != next_gen {
                if wait_spins < BARRIER_YIELD_ITERS {
                    std::hint::spin_loop();
                    wait_spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }

        // Read `panicked` BEFORE releasing `dispatch_guard`, otherwise a second
        // dispatcher could reset the flag to `false` before we observe it.
        let worker_panicked = self.state.panicked.0.load(Ordering::Relaxed);
        drop(dispatch_guard);
        if let Err(payload) = inline_res {
            resume_unwind(payload);
        }
        if worker_panicked {
            resume_unwind(Box::new("peregrine-par: a parallel task panicked"));
        }
    }

    /// Run `f(i)` for every `i in 0..n` across the pool, blocking until all done.
    fn run_ranges(&self, n: usize, min_parallel: usize, f: &(dyn Fn(usize) + Sync)) {
        // SAFETY: erase `f`'s borrow lifetime for the worker handoff. `run_job`
        // blocks until every dispatched worker publishes `done_gen == cur_gen`,
        // keeping `f` alive on this stack frame for the entire parallel region.
        let erased: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), _>(f) };
        unsafe { self.run_job(n, min_parallel, 0, JobKind::Index(TaskPtr(erased))) };
    }

    /// Dynamically steal contiguous `[start, end)` chunks of size `chunk_size`
    /// over `0..n` across all workers (caller joins as worker `0`). Zero
    /// per-call allocations; ideal for hybrid P/E cores and output-row GEMMs.
    pub fn par_chunk_steal(
        &self,
        n: usize,
        min_parallel: usize,
        chunk_size: usize,
        f: impl Fn(usize, usize) + Sync,
    ) {
        if n == 0 {
            return;
        }
        let step = chunk_size.clamp(1, n);
        let dyn_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        // SAFETY: same barrier invariant as `run_ranges`.
        let erased: *const (dyn Fn(usize, usize) + Sync + 'static) =
            unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), _>(dyn_ref) };
        unsafe {
            self.run_job_with_groups(n, min_parallel, step, None, JobKind::Range(RangeTaskPtr(erased)))
        };
    }

    /// Apply `f(row_index, &mut row)` to each of `n` disjoint `stride`-element rows
    /// of `out`, in parallel (serial below `min_parallel`). Bit-identical to the
    /// serial loop: rows are disjoint, no cross-row reduction.
    pub fn par_rows_mut(
        &self,
        out: &mut [f32],
        stride: usize,
        n: usize,
        min_parallel: usize,
        f: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        let n = clamp_rows(n, stride, out.len());
        let base = SendPtr(out.as_mut_ptr());
        let g = move |i: usize| {
            // SAFETY: rows are `stride` apart and each `i` is dispatched exactly
            // once, so this `&mut` never overlaps another worker's.
            let row = unsafe { std::slice::from_raw_parts_mut(base.get().add(i * stride), stride) };
            f(i, row);
        };
        self.run_ranges(n, min_parallel, &g);
    }

    /// Like [`Self::par_rows_mut`] but hands each row three disjoint strided slices
    /// (buffers `a`/`b`/`c` with `strides` `[sa,sb,sc]`).
    pub fn par_rows_mut3(
        &self,
        bufs: (&mut [f32], &mut [f32], &mut [f32]),
        strides: [usize; 3],
        n: usize,
        min_parallel: usize,
        f: impl Fn(usize, &mut [f32], &mut [f32], &mut [f32]) + Sync,
    ) {
        let (a, b, c) = bufs;
        let [sa, sb, sc] = strides;
        let n = clamp_rows(n, sa, a.len())
            .min(clamp_rows(n, sb, b.len()))
            .min(clamp_rows(n, sc, c.len()));
        let (pa, pb, pc) = (
            SendPtr(a.as_mut_ptr()),
            SendPtr(b.as_mut_ptr()),
            SendPtr(c.as_mut_ptr()),
        );
        let g = move |i: usize| {
            // SAFETY: three disjoint row-strided buffers; each `i` dispatched once.
            let (ra, rb, rc) = unsafe {
                (
                    std::slice::from_raw_parts_mut(pa.get().add(i * sa), sa),
                    std::slice::from_raw_parts_mut(pb.get().add(i * sb), sb),
                    std::slice::from_raw_parts_mut(pc.get().add(i * sc), sc),
                )
            };
            f(i, ra, rb, rc);
        };
        self.run_ranges(n, min_parallel, &g);
    }

    /// `f(i)` for `i in 0..n`, collected into `Vec<R>` in **index order** (regardless
    /// of completion order). Parallel above `min_parallel`. Zero auxiliary allocation
    /// when `!std::mem::needs_drop::<R>()`.
    pub fn par_map<R: Send>(
        &self,
        n: usize,
        min_parallel: usize,
        f: impl Fn(usize) -> R + Sync,
    ) -> Vec<R> {
        let mut out: Vec<R> = Vec::with_capacity(n);
        // Single `as_mut_ptr()` derivation reused by both the closure and
        // `PartialInit` (Stacked Borrows safe: no second reborrow of `out`).
        let base: SendPtr<R> = SendPtr(out.as_mut_ptr());
        if std::mem::needs_drop::<R>() && n > 0 {
            let filled: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
            let filled_ref = &filled;
            let g = |i: usize| {
                let val = f(i);
                // SAFETY: slot `i` is written exactly once (disjoint dispatch)
                // into uninitialized capacity derived from the sole `base` tag.
                unsafe { base.get().add(i).write(val) };
                filled_ref[i].store(true, Ordering::Release);
            };
            let mut guard = PartialInit {
                ptr: base,
                filled: filled_ref,
                armed: true,
            };
            self.run_ranges(n, min_parallel, &g);
            guard.armed = false;
        } else {
            let g = |i: usize| {
                let val = f(i);
                // SAFETY: slot `i` is written exactly once (disjoint dispatch)
                // into uninitialized capacity derived from `base`.
                unsafe { base.get().add(i).write(val) };
            };
            self.run_ranges(n, min_parallel, &g);
        }
        // SAFETY: `run_ranges` completed every index in `0..n` before returning.
        unsafe { out.set_len(n) };
        out
    }

    /// Split `out` into contiguous row-chunks and apply `f(start, end, chunk)` to
    /// each disjoint chunk in parallel; serial below `min_parallel`, on a
    /// one-worker pool, or when nested. Keeps chunk count bounded to `workers`
    /// so callers allocating per-chunk scratch do not multiply allocations.
    pub fn par_chunks_mut(
        &self,
        out: &mut [f32],
        stride: usize,
        n: usize,
        min_parallel: usize,
        f: impl Fn(usize, usize, &mut [f32]) + Sync,
    ) {
        let n = clamp_rows(n, stride, out.len());
        if n == 0 {
            return;
        }
        let w = self.workers();
        let serial = w < 2 || n < min_parallel.max(1) || IN_POOL.with(|c| c.get());
        let target = if serial { 1 } else { w.min(n) };
        let chunk = n.div_ceil(target);
        let nchunks = n.div_ceil(chunk);
        let base = SendPtr(out.as_mut_ptr());
        let g = move |ci: usize| {
            let start = ci * chunk;
            let end = (start + chunk).min(n);
            // SAFETY: chunks are disjoint contiguous row ranges; each `ci` runs once.
            let seg = unsafe {
                std::slice::from_raw_parts_mut(base.get().add(start * stride), (end - start) * stride)
            };
            f(start, end, seg);
        };
        // One coarse range per worker slot (`chunk_override = 1`).
        let dyn_ref: &(dyn Fn(usize) + Sync) = &g;
        let erased: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), _>(dyn_ref) };
        unsafe { self.run_job(nchunks, 2, 1, JobKind::Index(TaskPtr(erased))) };
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.state.stop.0.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        let guard = lock_unpoison(&self.state.park_mu);
        self.state.park_cv.notify_all();
        drop(guard);
        for h in self.handles.drain(..) {
            if h.join().is_err() {
                note_advisory("pool worker panicked during shutdown");
            }
        }
    }
}

/// The process-wide pool, sized to `min(cores, 16)` — or `COLI_PAR_THREADS` when
/// set (`1` = fully serial, for A/B benchmarking or single-core deployments).
/// Built on first use; lives for the process.
pub fn global() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let w = std::env::var("COLI_PAR_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().min(16))
                    .unwrap_or(4)
            });
        Pool::new(w)
    })
}

/// Total worker count of the global pool (including calling thread as worker `0`).
pub fn par_workers() -> usize {
    global().workers()
}

/// [`Pool::par_chunk_steal`] on the global pool.
pub fn par_chunk_steal(
    n: usize,
    min_parallel: usize,
    chunk_size: usize,
    f: impl Fn(usize, usize) + Sync,
) {
    global().par_chunk_steal(n, min_parallel, chunk_size, f);
}

/// [`Pool::par_rows_mut`] on the global pool.
pub fn par_rows_mut(
    out: &mut [f32],
    stride: usize,
    n: usize,
    min_parallel: usize,
    f: impl Fn(usize, &mut [f32]) + Sync,
) {
    global().par_rows_mut(out, stride, n, min_parallel, f);
}

/// [`Pool::par_rows_mut3`] on the global pool.
pub fn par_rows_mut3(
    bufs: (&mut [f32], &mut [f32], &mut [f32]),
    strides: [usize; 3],
    n: usize,
    min_parallel: usize,
    f: impl Fn(usize, &mut [f32], &mut [f32], &mut [f32]) + Sync,
) {
    global().par_rows_mut3(bufs, strides, n, min_parallel, f);
}

/// [`Pool::par_map`] on the global pool.
pub fn par_map<R: Send>(n: usize, min_parallel: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    global().par_map(n, min_parallel, f)
}

/// [`Pool::par_chunks_mut`] on the global pool.
pub fn par_chunks_mut(
    out: &mut [f32],
    stride: usize,
    n: usize,
    min_parallel: usize,
    f: impl Fn(usize, usize, &mut [f32]) + Sync,
) {
    global().par_chunks_mut(out, stride, n, min_parallel, f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpu_list_handles_ranges_and_lists() {
        assert_eq!(parse_cpu_list("0-3\n"), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpu_list("0,2,4-6,9"), vec![0, 2, 4, 5, 6, 9]);
        assert_eq!(parse_cpu_list(""), Vec::<u32>::new());
        assert_eq!(parse_cpu_list("bad,1-0,7"), vec![7]);
    }

    #[test]
    fn plan_assignments_covers_every_index_exactly_once() {
        for (n, w, groups) in [
            (1000usize, 4usize, None),
            (1000, 4, Some(vec![0usize, 0, 1, 1])),
            (7, 4, Some(vec![0, 0, 1, 1])),
            (3, 6, Some(vec![0, 0, 0, 1, 1, 1])),
            (1000, 6, Some(vec![0, 0, 0, 0, 1, 1])),
        ] {
            let plan = plan_assignments(n, w, groups.as_deref());
            let mut seen = vec![0u8; n];
            for &(worker, s, e) in &plan {
                assert!(worker < w);
                for slot in seen.iter_mut().take(e).skip(s) {
                    *slot += 1;
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "n={n} w={w} groups={groups:?}: each index exactly once"
            );
        }
    }

    #[test]
    fn hierarchical_blocks_are_group_contiguous() {
        let plan = plan_assignments(100, 4, Some(&[0, 0, 1, 1]));
        let g0_max = plan
            .iter()
            .filter(|&&(w, _, _)| w < 2)
            .map(|&(_, _, e)| e)
            .max()
            .unwrap_or(0);
        let g1_min = plan
            .iter()
            .filter(|&&(w, _, _)| w >= 2)
            .map(|&(_, s, _)| s)
            .min()
            .unwrap_or(usize::MAX);
        assert!(
            g0_max <= g1_min,
            "group 0's block ends before group 1's begins: {plan:?}"
        );
        assert_eq!(g0_max, 50);
    }

    #[test]
    fn par_map_matches_serial_and_order() {
        let pool = Pool::new(4);
        let n = 1000usize;
        let par = pool.par_map(n, 2, |i| (i as f32 * 1.5 - 3.0).sin());
        let serial: Vec<f32> = (0..n).map(|i| (i as f32 * 1.5 - 3.0).sin()).collect();
        assert_eq!(par.len(), n);
        assert!(
            par.iter()
                .zip(&serial)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "par_map must be bit-identical + ordered"
        );
    }

    #[test]
    fn par_chunk_steal_covers_every_index_exactly_once() {
        let pool = Pool::new(4);
        let n = 1031usize;
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.par_chunk_steal(n, 2, 16, |start, end| {
            for h in &hits[start..end] {
                h.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn par_chunk_steal_handles_zero_chunk_and_concurrent_callers() {
        let pool = Arc::new(Pool::new(4));
        let mut threads = Vec::new();
        for t in 0..4usize {
            let p = Arc::clone(&pool);
            threads.push(std::thread::spawn(move || {
                let mut out = vec![0usize; 257];
                let base = SendPtr(out.as_mut_ptr());
                p.par_chunk_steal(257, 2, 0, |start, end| {
                    for i in start..end {
                        unsafe { base.get().add(i).write(t * 1000 + i) };
                    }
                });
                for (i, &v) in out.iter().enumerate() {
                    assert_eq!(v, t * 1000 + i);
                }
            }));
        }
        for th in threads {
            assert!(th.join().is_ok());
        }
    }

    #[test]
    fn par_rows_mut_matches_serial() {
        let (n, stride) = (257usize, 40usize);
        let src: Vec<f32> = (0..n * stride).map(|k| (k as f32).cos()).collect();
        let write = |i: usize, row: &mut [f32]| {
            let s: f64 = src[i * stride..i * stride + stride]
                .iter()
                .map(|&v| v as f64 * v as f64)
                .sum();
            let inv = 1.0 / (s / stride as f64 + 1e-6).sqrt();
            for (d, out) in row.iter_mut().enumerate() {
                *out = (src[i * stride + d] as f64 * inv) as f32;
            }
        };
        let pool = Pool::new(4);
        let mut par = vec![0f32; n * stride];
        pool.par_rows_mut(&mut par, stride, n, 2, write);
        let mut serial = vec![0f32; n * stride];
        for i in 0..n {
            write(i, &mut serial[i * stride..i * stride + stride]);
        }
        assert!(par
            .iter()
            .zip(&serial)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn min_parallel_and_pool_of_one_are_serial() {
        let one = Pool::new(1);
        let many = Pool::new(8);
        let a = one.par_map(50, 2, |i| i as f32);
        let b = many.par_map(50, usize::MAX, |i| i as f32);
        let c = many.par_map(50, 2, |i| i as f32);
        let ref_: Vec<f32> = (0..50).map(|i| i as f32).collect();
        assert!(a.iter().zip(&ref_).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert!(b.iter().zip(&ref_).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert!(c.iter().zip(&ref_).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn par_rows_mut3_matches_serial() {
        let n = 33usize;
        let (sa, sb, sc) = (4usize, 2usize, 3usize);
        let write = |i: usize, a: &mut [f32], b: &mut [f32], c: &mut [f32]| {
            for (d, x) in a.iter_mut().enumerate() {
                *x = (i * 10 + d) as f32;
            }
            for (d, x) in b.iter_mut().enumerate() {
                *x = (i * 100 + d) as f32;
            }
            for (d, x) in c.iter_mut().enumerate() {
                *x = -((i + d) as f32);
            }
        };
        let pool = Pool::new(4);
        let (mut pa, mut pb, mut pc) = (vec![0f32; n * sa], vec![0f32; n * sb], vec![0f32; n * sc]);
        pool.par_rows_mut3((&mut pa, &mut pb, &mut pc), [sa, sb, sc], n, 2, write);
        let (mut ra, mut rb, mut rc) = (vec![0f32; n * sa], vec![0f32; n * sb], vec![0f32; n * sc]);
        for i in 0..n {
            write(
                i,
                &mut ra[i * sa..i * sa + sa],
                &mut rb[i * sb..i * sb + sb],
                &mut rc[i * sc..i * sc + sc],
            );
        }
        assert_eq!((pa, pb, pc), (ra, rb, rc));
    }

    #[test]
    fn par_chunks_mut_matches_serial() {
        let (n, stride) = (100usize, 7usize);
        let fill = |start: usize, end: usize, seg: &mut [f32]| {
            for (li, s) in (start..end).enumerate() {
                for d in 0..stride {
                    seg[li * stride + d] = (s * 31 + d) as f32;
                }
            }
        };
        let pool = Pool::new(4);
        let mut par = vec![0f32; n * stride];
        pool.par_chunks_mut(&mut par, stride, n, 8, fill);
        let mut ser = vec![0f32; n * stride];
        fill(0, n, &mut ser);
        assert!(par.iter().zip(&ser).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn nested_par_runs_serial_not_deadlock() {
        let pool = Pool::new(4);
        let outer = pool.par_map(16, 2, |i| {
            let inner = par_map(8, 2, |j| i * 8 + j);
            inner.iter().sum::<usize>()
        });
        let expect: Vec<usize> = (0..16).map(|i| (0..8).map(|j| i * 8 + j).sum()).collect();
        assert_eq!(outer, expect);
    }

    #[test]
    fn panicking_task_surfaces_not_deadlocks() {
        let pool = Pool::new(4);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.par_map(64, 2, |i| {
                if i == 40 {
                    assert_eq!(1, 2, "intentional test panic");
                }
                i
            })
        }));
        assert!(r.is_err(), "a panicking parallel task must surface, not deadlock");
        // Pool remains usable after recovering from a panic.
        let ok = pool.par_map(32, 2, |i| i + 1);
        assert_eq!(ok, (1..=32).collect::<Vec<_>>());
    }

    #[test]
    fn panicking_par_map_drops_written_values() {
        use std::sync::atomic::AtomicUsize;
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        struct Tracked(Box<usize>);
        impl Tracked {
            fn new() -> Tracked {
                LIVE.fetch_add(1, Ordering::Relaxed);
                Tracked(Box::new(1))
            }
        }
        impl Drop for Tracked {
            fn drop(&mut self) {
                LIVE.fetch_sub(*self.0, Ordering::Relaxed);
            }
        }

        let pool = Pool::new(4);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.par_map(64, 2, |i| {
                if i == 40 {
                    assert_eq!(1, 2, "intentional test panic");
                }
                Tracked::new()
            })
        }));
        assert!(r.is_err(), "the panic must surface");
        assert_eq!(
            LIVE.load(Ordering::Relaxed),
            0,
            "every written value must be dropped, not leaked"
        );
    }

    #[test]
    fn row_apis_clamp_an_oversized_row_count() {
        let pool = Pool::new(4);
        let mut out = vec![0f32; 8 * 4];
        pool.par_rows_mut(&mut out, 4, 64, 2, |i, row| row.fill(i as f32));
        assert_eq!(out.len(), 32);
        assert!(out
            .chunks(4)
            .enumerate()
            .all(|(i, r)| r.iter().all(|&v| v == i as f32)));
        pool.par_rows_mut(&mut out, 0, 4, 2, |_, _| {});
    }

    #[test]
    fn pool_survives_sleep_wake_cycles() {
        let pool = Pool::new(4);
        for round in 0..3usize {
            let out = pool.par_map(128, 2, |i| i + round);
            assert_eq!(out, (round..round + 128).collect::<Vec<_>>());
            // Sleep longer than SPIN_BUDGET_US so background workers park.
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn par_chunk_steal_clamps_huge_chunk_sizes_without_wraparound() {
        let pool = Pool::new(4);
        for chunk in [usize::MAX, usize::MAX / 2 + 10, 10_000] {
            let n = 100usize;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.par_chunk_steal(n, 2, chunk, |start, end| {
                assert!(start < end && end <= n);
                for h in &hits[start..end] {
                    h.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "chunk={chunk}: every index must run exactly once"
            );
        }
    }

    #[test]
    fn live_hierarchical_range_dispatch_aligns_to_chunk_boundaries() {
        let pool = Pool::new(4);
        let n = 100usize;
        let chunk = 16usize;
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        let f = |start: usize, end: usize| {
            // Every stolen chunk in hierarchical range mode must stay 16-aligned.
            assert_eq!(start % chunk, 0, "misaligned chunk start {start}");
            assert!(start < end && end <= n);
            for h in &hits[start..end] {
                h.fetch_add(1, Ordering::Relaxed);
            }
        };
        let dyn_ref: &(dyn Fn(usize, usize) + Sync) = &f;
        let erased: *const (dyn Fn(usize, usize) + Sync + 'static) =
            unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), _>(dyn_ref) };
        unsafe {
            pool.run_job_with_groups(
                n,
                2,
                chunk,
                Some(&[0, 0, 1, 1]),
                JobKind::Range(RangeTaskPtr(erased)),
            );
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }
}
