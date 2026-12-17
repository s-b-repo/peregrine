//! Page-aligned buffers for O_DIRECT streaming.
//!
//! O_DIRECT reads require the offset, length, **and** buffer address to be
//! aligned to the device's logical block size. [`AlignedBuf`] provides a
//! 4096-aligned heap buffer (a safe superset of 512/4096-byte NVMe sectors and
//! dm-crypt/LUKS logical sectors), and [`SlabPool`] hands them out from a bounded
//! free-list so the streaming path never allocates per read — which also keeps
//! peak RAM flat on memory-contended machines.
//!
//! This is the only module that performs aligned allocation; the `unsafe` is
//! isolated behind the safe [`AlignedBuf`] API. Pure Rust, no io_uring — it
//! compiles on every target (the O_DIRECT *reads* that use it are Linux-only).

use std::alloc::Layout;
use std::ptr::NonNull;

/// Alignment for O_DIRECT: offset, length, and buffer must all be multiples of
/// this. 4096 covers 512- and 4096-byte NVMe/dm-crypt sectors and the page size.
pub const ALIGN: usize = 4096;

/// Round `x` down to a multiple of `a` (which must be a power of two).
pub const fn align_down(x: u64, a: u64) -> u64 {
    x & !(a - 1)
}

/// Round `x` up to a multiple of `a` (which must be a power of two). Assumes no
/// overflow — file offsets are far below `u64::MAX - a`.
pub const fn align_up(x: u64, a: u64) -> u64 {
    (x + (a - 1)) & !(a - 1)
}

/// `usize` variant of [`align_up`] for buffer-capacity math.
pub const fn align_up_usize(x: usize, a: usize) -> usize {
    (x + (a - 1)) & !(a - 1)
}

/// Optional host-memory pin hook, installed once at process start by a backend
/// that needs these buffers DMA-able by something other than the kernel. Today
/// that is `peregrine-model`, which registers them with CUDA
/// (`cudaHostRegister`) so an io_uring O_DIRECT landing buffer *is* the H2D
/// source — no copy sits between the disk and the GPU.
///
/// A function-pointer pair rather than a trait object, so `peregrine-io` keeps
/// zero knowledge of CUDA and gains no dependency. Unset (the default) means
/// every buffer behaves exactly as it did before this existed.
///
/// The hook is called on **every** allocation, including the one-off buffers
/// `read_direct_aligned` makes when the pool is empty, so it owns its own
/// throttling: `cudaHostRegister` walks and pins page tables and is far too
/// expensive to run per read. Returning `false` declines a buffer, and a
/// declined buffer is never passed to `unpin`.
///
/// The pointers are `unsafe fn`: a pin hook dereferences the raw allocation
/// pointer by contract (`cudaHostRegister` needs the live range), so the
/// safety obligation belongs on the type — a backend that cannot honor it
/// cannot be installed — and the two invocation sites below carry the
/// `# SAFETY` arguments for why *their* calls uphold it.
type PinHook = (
    unsafe fn(*mut u8, usize) -> bool,
    unsafe fn(*mut u8, usize) -> bool,
);
static PIN_HOOK: std::sync::OnceLock<PinHook> = std::sync::OnceLock::new();

/// Install the [`PIN_HOOK`]. Returns `false` if one was already installed (the
/// first wins) — it is set once at startup, before any worker pool spawns, so a
/// second caller is a bug rather than a race.
/// `unpin` receives the same length `pin` was given, so a backend can keep
/// live-pinned-bytes accounting without a side table keyed by address.
///
pub fn set_pin_hook(
    pin: unsafe fn(*mut u8, usize) -> bool,
    unpin: unsafe fn(*mut u8, usize) -> bool,
) -> bool {
    PIN_HOOK.set((pin, unpin)).is_ok()
}

/// Whether a pin hook is installed — lets a caller report the lane it actually
/// got instead of the one it asked for.
pub fn pin_hook_installed() -> bool {
    PIN_HOOK.get().is_some()
}

/// A heap buffer whose base address and length are both multiples of [`ALIGN`].
/// RAII: frees its allocation on drop.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize, // multiple of ALIGN
    layout: Layout,
    /// Whether [`PIN_HOOK`]'s `pin` accepted this allocation, and therefore
    /// whether `unpin` must run before the `dealloc` in [`Drop`]. Unregistering
    /// has to happen while the pages are still mapped, and only for buffers the
    /// hook actually took.
    pinned: bool,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation (no interior aliasing,
// no thread-affinity), so moving it between threads is sound — exactly like
// `Box<[u8]>`. The streaming reactor lives behind a `Mutex` and hands these
// buffers around within one locked call, so it must be `Send`.
unsafe impl Send for AlignedBuf {}

// SAFETY: a shared `&AlignedBuf` only exposes `as_slice()` (immutable bytes) — the
// uniquely-owned allocation has no interior mutability, so concurrent shared reads
// from multiple threads are sound, exactly like `Box<[u8]>: Sync`. Needed so a
// streamed `QtWeight` holding an aligned `Bytes` stays `Sync` for the data-parallel
// matmul pool (`peregrine-par`).
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate an [`ALIGN`]-aligned buffer of at least `cap` bytes (rounded up to
    /// a multiple of `ALIGN`). Returns `None` on a bad layout or allocation
    /// failure — never panics (honoring the crate's no-panic gate).
    pub fn with_capacity(cap: usize) -> Option<AlignedBuf> {
        let len = align_up_usize(cap.max(1), ALIGN);
        let layout = Layout::from_size_align(len, ALIGN).ok()?;
        // SAFETY: `layout` has non-zero size (>= ALIGN) and a valid power-of-two
        // alignment. `alloc_zeroed` returns a fresh, uniquely-owned allocation or
        // null; null → `None` below (no `handle_alloc_error` panic).
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)?;
        debug_assert_eq!(
            ptr.as_ptr() as usize % ALIGN,
            0,
            "allocator honored the layout alignment"
        );
        // Ask the kernel to back the range with a transparent huge page when the
        // buffer is at least one huge page (2 MB) — the streaming path allocates
        // per-expert buffers that comfortably exceed that. No-op on non-Linux and
        // when the user set `COLI_HUGEPAGE=0`.
        if len >= 2 * 1024 * 1024 {
            // SAFETY: allocation just returned, unique, and lives for exactly `len`
            // bytes; the advice is read-only from the caller's viewpoint.
            unsafe {
                crate::mem::advise_hugepages(ptr.as_ptr(), len);
                // NUMA-bind to the allocating thread's node while the pages are
                // still untouched (binding before first touch is the correct
                // moment — MPOL_BIND controls where faults place pages). Opt-in
                // via COLI_NUMA_PIN=1 and multi-node boxes only.
                crate::mem::bind_local_if_enabled(ptr.as_ptr(), len);
            }
        }
        // Pin last: after the hugepage and NUMA advice, so the hook registers the
        // pages the kernel is actually going to back this range with.
        let pinned = match PIN_HOOK.get() {
            // SAFETY: `ptr` is a live allocation of exactly `len` bytes (created
            // above, not yet returned or freed), the exact precondition the pin
            // hook's contract states. On acceptance the buffer records `pinned`,
            // which is what routes the matching unpin through `Drop` below
            // before the range is ever deallocated.
            Some((pin, _)) => unsafe { pin(ptr.as_ptr(), len) },
            None => false,
        };
        Some(AlignedBuf {
            ptr,
            len,
            layout,
            pinned,
        })
    }

    /// Whether this buffer is registered with the [`PIN_HOOK`] backend — i.e.
    /// whether it can be the source of an async device copy without a bounce.
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// The usable capacity in bytes (a multiple of [`ALIGN`]).
    pub fn capacity(&self) -> usize {
        self.len
    }

    /// Mutable view of the whole buffer.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is a live allocation of exactly `len` bytes, uniquely
        // borrowed for the duration of `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Shared view of the whole buffer.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: as above, shared borrow tied to `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // Unregister before freeing: the backend's unpin needs the pages still
        // mapped, and a `cudaHostUnregister` of a freed pointer is undefined.
        if self.pinned {
            if let Some((_, unpin)) = PIN_HOOK.get() {
                // SAFETY: `self.pinned` means this exact (ptr, len) pair was
                // accepted by the pin hook, and `dealloc` below has not run —
                // the range is still mapped, which is the unpin contract.
                unsafe { unpin(self.ptr.as_ptr(), self.len) };
            }
        }
        // SAFETY: `ptr` came from `alloc_zeroed` with exactly `self.layout` and is
        // freed exactly once here.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Owned read-landing bytes that dereference to `[u8]`. Two shapes:
///
/// - [`Bytes::Vec`] — a plain heap `Vec` (buffered reads, resident weight loads,
///   and the warm cache's clones).
/// - [`Bytes::Aligned`] — an O_DIRECT [`AlignedBuf`] that exposes only its interior
///   region `[head, head+len)`. The kernel DMAs the 4096-aligned superset straight
///   into this buffer and the consumer reads the sub-slice through `Deref`, so the
///   O_DIRECT path needs **no realignment copy** — the bytes the matmul reads are
///   the bytes the disk wrote. `head` is the wanted region's offset inside the
///   aligned window (`0 <= head < ALIGN`); `head + len <= buf.capacity()`.
///
/// `Bytes` backs both a streamed `QtWeight` and an `ExpertSlab` region, so it must
/// be `Send` (it crosses the MoE worker channel) — both variants already are.
pub enum Bytes {
    Vec(Vec<u8>),
    Aligned {
        buf: AlignedBuf,
        head: usize,
        len: usize,
    },
    /// Refcounted bytes shared between holders. The warm cache stores slabs in
    /// this form so a hit hands out a refcount bump instead of copying the whole
    /// (~19 MB) expert — the copy used to happen while the cache lock was held,
    /// serializing every I/O lane behind it.
    Shared(std::sync::Arc<[u8]>),
    /// A refcounted **window** onto shared bytes: `owner[head..head + len]`.
    ///
    /// This is what lets one coalesced read be split back into its regions for
    /// free. An expert's three weight tensors are contiguous on disk, so they can
    /// be fetched as a single extent — but an [`ExpertSlab`] needs them as three
    /// separate [`Bytes`], and without a window that split costs a full copy of
    /// each. Backed by `Arc<[u8]>` rather than `Arc<Bytes>` so no variant has to
    /// become `Sync`: [`AlignedBuf`] holds a raw pointer and is deliberately not.
    View {
        owner: std::sync::Arc<[u8]>,
        head: usize,
        len: usize,
    },
}

impl Bytes {
    /// The exposed byte length (the logical region, not the aligned window).
    pub fn len(&self) -> usize {
        match self {
            Bytes::Vec(v) => v.len(),
            Bytes::Aligned { len, .. } => *len,
            Bytes::Shared(a) => a.len(),
            Bytes::View { len, .. } => *len,
        }
    }

    /// Resident footprint, which for an O_DIRECT region is the whole aligned
    /// window — up to a block larger than the exposed length. The cache budgets
    /// on this so it accounts for the memory it actually holds.
    ///
    /// A [`Bytes::View`] reports its **own** length, not its owner's. The regions
    /// carved out of one extent tile it exactly, so a slab's views sum back to the
    /// extent and the cache budget stays right; charging each view the whole owner
    /// would treble-count a merged expert. The trade is that a lone surviving view
    /// under-reports the owner it is pinning — which cannot happen here, because a
    /// slab holds all of its regions for exactly as long as it lives.
    pub fn footprint(&self) -> usize {
        match self {
            Bytes::Vec(v) => v.capacity(),
            Bytes::Aligned { buf, .. } => buf.capacity(),
            Bytes::Shared(a) => a.len(),
            Bytes::View { len, .. } => *len,
        }
    }

    /// Whether these bytes sit in memory the pin hook registered — i.e. whether
    /// they can be the source of an async device copy without the driver
    /// bouncing them through its own staging buffer. Only an aligned region can
    /// be: a `Vec` is never offered to the hook, and a shared region may be read
    /// by other holders.
    ///
    /// This is the exact question, as against "is the pointer 4096-aligned",
    /// which a plain `Vec` can answer yes to by luck.
    pub fn is_pinned(&self) -> bool {
        match self {
            Bytes::Aligned { buf, .. } => buf.is_pinned(),
            Bytes::Vec(_) | Bytes::Shared(_) | Bytes::View { .. } => false,
        }
    }

    /// The exposed bytes as a mutable slice, or `None` for a region other holders
    /// may be reading concurrently ([`Bytes::Shared`], [`Bytes::View`]).
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Bytes::Vec(v) => Some(v),
            Bytes::Aligned { buf, head, len } => Some(&mut buf.as_mut_slice()[*head..*head + *len]),
            Bytes::Shared(_) | Bytes::View { .. } => None,
        }
    }

    /// Convert into refcounted shared bytes (copies once, from an owned variant).
    /// Cloning the result is a refcount bump.
    ///
    /// Already-refcounted variants return themselves untouched — a [`Bytes::View`]
    /// is as shareable as a [`Bytes::Shared`], so admitting a coalesced expert to
    /// the warm cache costs no copy at all.
    pub fn into_shared(self) -> Bytes {
        match self {
            Bytes::Shared(a) => Bytes::Shared(a),
            v @ Bytes::View { .. } => v,
            other => Bytes::Shared(std::sync::Arc::from(other.as_slice())),
        }
    }

    /// Take the refcounted backing for this region, so windows can be carved from
    /// it with [`Bytes::view`]. Copies once for an owned variant; free otherwise.
    pub fn into_arc(self) -> std::sync::Arc<[u8]> {
        match self {
            Bytes::Shared(a) => a,
            Bytes::View { owner, head, len } if head == 0 && len == owner.len() => owner,
            other => std::sync::Arc::from(other.as_slice()),
        }
    }

    /// A refcounted window `owner[head..head + len]`, or `None` if that range does
    /// not lie inside `owner` — an out-of-range window would be a mis-split of a
    /// coalesced read, which must fail loudly rather than serve neighbouring bytes.
    pub fn view(owner: &std::sync::Arc<[u8]>, head: usize, len: usize) -> Option<Bytes> {
        if head.checked_add(len)? > owner.len() {
            return None;
        }
        Some(Bytes::View {
            owner: std::sync::Arc::clone(owner),
            head,
            len,
        })
    }

    /// Whether the exposed region is empty.
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// The exposed bytes as a shared slice (identical to `&self[..]`).
    pub fn as_slice(&self) -> &[u8] {
        self
    }
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // Total: the windowed variants' fields are public, so safe code can
        // construct a `head`/`len` outside the backing buffer — that must
        // yield an empty slice, never a panic from a `Deref` impl (which
        // would also fire inside formatting/logging of the value itself).
        // Sound values (head+len within the backing, by construction) are
        // unaffected bit-for-bit.
        match self {
            Bytes::Vec(v) => v,
            Bytes::Aligned { buf, head, len } => match head.checked_add(*len) {
                Some(end) => buf.as_slice().get(*head..end).unwrap_or(&[]),
                None => &[],
            },
            Bytes::Shared(a) => a,
            Bytes::View { owner, head, len } => match head.checked_add(*len) {
                Some(end) => owner.get(*head..end).unwrap_or(&[]),
                None => &[],
            },
        }
    }
}

impl Clone for Bytes {
    /// [`Bytes::Shared`] and [`Bytes::View`] clone by refcount; the owned variants
    /// copy their exposed region into a fresh [`Bytes::Vec`] (this keeps
    /// [`AlignedBuf`] non-cloneable while staying byte-identical to the original).
    fn clone(&self) -> Self {
        match self {
            Bytes::Shared(a) => Bytes::Shared(std::sync::Arc::clone(a)),
            Bytes::View { owner, head, len } => Bytes::View {
                owner: std::sync::Arc::clone(owner),
                head: *head,
                len: *len,
            },
            other => Bytes::Vec(other.to_vec()),
        }
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Self {
        Bytes::Vec(v)
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Bytes({} bytes)", self.len())
    }
}

/// A checked-out slab plus its generation tag — bumped every time the pool
/// takes the buffer back, so a stale [`SlabHandle`] can't accidentally be used
/// after a subsequent checkout hands the same allocation to someone else. The
/// generation is checked by [`SlabPool::checkin_tagged`] — **not** by
/// [`SlabPool::checkin`], which validates capacity and free-list length only.
///
/// **The check was inert until 2026-08-06 and is now real.** It asserted
/// `handle.gen < self.gen`, which every previously-issued handle satisfies —
/// `gen` only ever increases — so the double-return it advertised could not be
/// detected. Wiring the tagged pair without fixing that would have installed a
/// check that never fires, which is worse than no check: the doc claiming the
/// protection would finally have been *reachable* and still wrong. The pool now
/// tracks the set of generations actually outstanding, so a handle returned
/// twice, or returned to a pool that never issued it, is caught by absence.
pub struct SlabHandle {
    pub buf: AlignedBuf,
    pub gen: u32,
}

/// A bounded, reusable pool of [`AlignedBuf`]s of a fixed capacity. Checkout takes
/// a free buffer (or lazily allocates one up to `max_bufs`); checkin returns it.
/// Never grows past `max_bufs`, so total RAM is at most `max_bufs × buf_cap`.
///
/// Each slot carries a `gen` counter bumped on every `checkin` — see
/// [`SlabHandle`] for the misuse-detection story. The `Vec<AlignedBuf>` free-list
/// is intentionally simple; contention is not the bottleneck (the outer
/// `Mutex<Reactor>` already serializes access) and a lock-free swap here would
/// be dead weight until that outer mutex splits.
pub struct SlabPool {
    free: Vec<AlignedBuf>,
    buf_cap: usize,
    max_bufs: usize,
    allocated: usize,
    /// Next generation to stamp on a checkout — monotonically increasing across
    /// checkouts (never reused for the same buffer). Wraps every 2³² checkouts;
    /// aliasing across a full wrap is astronomically unlikely in a decode session.
    gen: u32,
    /// Generations currently checked out via [`SlabPool::checkout_tagged`] and
    /// not yet returned. This is what makes the tag mean anything: "is this
    /// handle live?" is a set-membership question, and comparing against a
    /// monotonic counter — the original check — can only answer "was a handle
    /// ever issued", which is true of every handle including one already
    /// returned. Bounded by `max_bufs` (typically 1–16), so the linear scan is
    /// cheaper than a hash.
    outstanding: Vec<u32>,
}

impl SlabPool {
    /// A pool of buffers each `buf_cap` bytes (rounded up to [`ALIGN`]), capped at
    /// `max_bufs` total. Allocates nothing until the first [`Self::checkout`].
    pub fn new(buf_cap: usize, max_bufs: usize) -> SlabPool {
        SlabPool {
            free: Vec::new(),
            buf_cap: align_up_usize(buf_cap.max(ALIGN), ALIGN),
            max_bufs: max_bufs.max(1),
            allocated: 0,
            gen: 0,
            outstanding: Vec::new(),
        }
    }

    /// Borrow a buffer able to hold `needed` bytes. Returns `None` if `needed`
    /// exceeds `buf_cap` (caller must allocate a one-off) or if the pool is at
    /// `max_bufs` with none free (caller must return a buffer first).
    pub fn checkout(&mut self, needed: usize) -> Option<AlignedBuf> {
        if needed > self.buf_cap {
            return None;
        }
        if let Some(b) = self.free.pop() {
            return Some(b);
        }
        if self.allocated < self.max_bufs {
            let b = AlignedBuf::with_capacity(self.buf_cap)?;
            self.allocated += 1;
            return Some(b);
        }
        None
    }

    /// Generation-tagged checkout. Prefer this over [`Self::checkout`] when the
    /// caller wants to be able to catch a "returned twice" or "returned to the
    /// wrong pool" mistake at checkin time (debug builds only).
    pub fn checkout_tagged(&mut self, needed: usize) -> Option<SlabHandle> {
        let buf = self.checkout(needed)?;
        let g = self.gen;
        self.gen = self.gen.wrapping_add(1);
        self.outstanding.push(g);
        Some(SlabHandle { buf, gen: g })
    }

    /// Return a buffer to the free-list for reuse.
    pub fn checkin(&mut self, buf: AlignedBuf) {
        // Only buffers this pool handed out may come back: a foreign or
        // wrong-sized buffer would make `free.len()` exceed `allocated` (so
        // `in_use()` underflows) and could later be checked out for a request it
        // cannot hold, slicing past its end.
        if buf.capacity() != self.buf_cap || self.free.len() >= self.allocated {
            crate::note_advisory_err(
                "slab checkin rejected (foreign or duplicate buffer)",
                &format!("capacity {} vs pool {}", buf.capacity(), self.buf_cap),
            );
            return; // dropping it frees the allocation; the pool stays consistent
        }
        self.free.push(buf);
    }

    /// Generation-checked checkin: the handle's generation must be one this pool
    /// issued and has not already taken back. A handle returned twice, or one
    /// belonging to a different pool, is rejected and its buffer dropped — the
    /// same outcome [`Self::checkin`] gives a foreign buffer, and for the same
    /// reason: putting it on the free-list would let a later checkout hand the
    /// same allocation to a second holder while the first still writes into it.
    ///
    /// The check runs in **release too**, unlike the `debug_assert!` this
    /// replaced. A straggler write into a recycled slab is a production
    /// phenomenon (a completion landing after its region was abandoned), so a
    /// check compiled out of release guards exactly the build that cannot hit it.
    pub fn checkin_tagged(&mut self, handle: SlabHandle) {
        match self.outstanding.iter().position(|&g| g == handle.gen) {
            Some(i) => {
                self.outstanding.swap_remove(i);
                self.checkin(handle.buf);
            }
            None => {
                crate::note_advisory_err(
                    "slab checkin_tagged rejected (handle already returned, or from another pool)",
                    &format!("generation {} is not outstanding", handle.gen),
                );
            }
        }
    }

    /// Capacity of each buffer in this pool (a multiple of [`ALIGN`]).
    pub fn buf_cap(&self) -> usize {
        self.buf_cap
    }

    /// Buffers currently checked out (allocated but not in the free-list).
    pub fn in_use(&self) -> usize {
        self.allocated.saturating_sub(self.free.len())
    }

    /// Total buffers this pool has ever allocated (≤ `max_bufs`).
    pub fn allocated(&self) -> usize {
        self.allocated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_arith() {
        assert_eq!(align_down(0, 4096), 0);
        assert_eq!(align_down(4095, 4096), 0);
        assert_eq!(align_down(4096, 4096), 4096);
        assert_eq!(align_down(4097, 4096), 4096);
        assert_eq!(align_up(0, 4096), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);
        assert_eq!(align_up_usize(19_000_000, 4096), 19_001_344);
    }

    #[test]
    fn aligned_buf_is_aligned_and_round_trips() -> Result<(), &'static str> {
        for cap in [1usize, 4095, 4096, 4097, 100_000] {
            let mut b = AlignedBuf::with_capacity(cap).ok_or("alloc failed")?;
            assert_eq!(
                b.as_slice().as_ptr() as usize % ALIGN,
                0,
                "base 4096-aligned"
            );
            assert_eq!(b.capacity(), align_up_usize(cap.max(1), ALIGN));
            // write a pattern through the mutable view, read it back
            for (i, x) in b.as_mut_slice().iter_mut().enumerate() {
                *x = (i % 251) as u8;
            }
            assert!(b
                .as_slice()
                .iter()
                .enumerate()
                .all(|(i, &x)| x == (i % 251) as u8));
        }
        Ok(())
    }

    /// The bug this pair of tests exists for: `checkin_tagged` asserted
    /// `handle.gen < self.gen`, which is true of **every** handle the pool ever
    /// issued, including one already returned. The check was reachable-looking
    /// and unfireable. A double return must now be caught.
    #[test]
    fn a_handle_returned_twice_is_rejected() -> Result<(), &'static str> {
        let mut p = SlabPool::new(4096, 1);
        let h = p.checkout_tagged(4096).ok_or("checkout")?;
        let gen = h.gen;
        assert_eq!(p.in_use(), 1);
        p.checkin_tagged(h);
        assert_eq!(p.in_use(), 0, "first return lands");

        // The forged second return is exactly what a straggler completion would
        // do: same generation, buffer already back on the free-list.
        let stray = AlignedBuf::with_capacity(4096).ok_or("alloc")?;
        p.checkin_tagged(SlabHandle { buf: stray, gen });
        assert_eq!(
            p.allocated(),
            1,
            "a rejected return must not enter the pool's accounting"
        );
        assert_eq!(p.in_use(), 0);

        // The decisive assertion: had the buffer been accepted, the free-list
        // would hold two entries for one allocation and the next two checkouts
        // would hand the same memory to two holders.
        let first = p.checkout_tagged(4096).ok_or("checkout after reject")?;
        assert!(
            p.checkout_tagged(4096).is_none(),
            "pool of 1 must not hand out a second buffer"
        );
        p.checkin_tagged(first);
        Ok(())
    }

    /// A handle from another pool has a generation this pool never issued, and is
    /// rejected by the same mechanism — absence from the outstanding set.
    #[test]
    fn a_handle_from_another_pool_is_rejected() -> Result<(), &'static str> {
        let mut a = SlabPool::new(4096, 1);
        let mut b = SlabPool::new(4096, 1);
        // Burn generations in `b` so its next tag is one `a` has genuinely issued —
        // a check that only compared magnitudes would wave this through.
        let h0 = b.checkout_tagged(4096).ok_or("b0")?;
        b.checkin_tagged(h0);
        let from_a = a.checkout_tagged(4096).ok_or("a0")?;
        b.checkin_tagged(from_a);
        assert_eq!(
            b.allocated(),
            1,
            "foreign buffer must not join the pool's accounting"
        );
        // `b` holds exactly the one allocation it made, free. If the foreign
        // buffer had been accepted its free-list would hold two entries against
        // one allocation, and `b` would hand out two live buffers from a pool of
        // one — the aliasing this check exists to prevent.
        let own = b
            .checkout_tagged(4096)
            .ok_or("b's own buffer is available")?;
        assert!(
            b.checkout_tagged(4096).is_none(),
            "pool of 1 must not hand out a second buffer"
        );
        b.checkin_tagged(own);
        Ok(())
    }

    #[test]
    fn pool_reuses_same_allocation_and_bounds() -> Result<(), &'static str> {
        let mut p = SlabPool::new(8192, 2);
        assert_eq!(p.buf_cap(), 8192);
        let mut a = p.checkout(4096).ok_or("checkout a")?;
        let b = p.checkout(8192).ok_or("checkout b")?;
        assert_eq!(p.in_use(), 2);
        // at the cap with none free → None
        assert!(p.checkout(4096).is_none(), "pool bounded at max_bufs");
        // tag `a`, return it, check the next checkout hands back the SAME allocation
        let addr_a = a.as_slice().as_ptr() as usize;
        a.as_mut_slice()[0] = 0xAB;
        p.checkin(a);
        let a2 = p.checkout(4096).ok_or("checkout a2")?;
        assert_eq!(
            a2.as_slice().as_ptr() as usize,
            addr_a,
            "reused, not re-allocated"
        );
        assert_eq!(
            a2.as_slice()[0],
            0xAB,
            "same buffer contents survived checkin/checkout"
        );
        assert_eq!(p.allocated(), 2, "no growth past max_bufs");
        p.checkin(a2);
        p.checkin(b);
        // a read larger than buf_cap cannot be served by this pool
        assert!(p.checkout(9000).is_none());
        Ok(())
    }

    /// The pin hook must fire exactly once per accepted allocation and unpin
    /// exactly once when that allocation is freed — a leaked `cudaHostRegister`
    /// would pin pages for the life of the process, and an unpin of a freed
    /// pointer is undefined behaviour.
    ///
    /// `PIN_HOOK` is process-global and set-once, so this test claims it for the
    /// whole test binary. It only accepts one distinctive capacity, which makes
    /// every other test's buffers a cheap declined call rather than a behaviour
    /// change.
    #[test]
    fn pin_hook_pins_and_unpins_each_accepted_buffer() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // 5 pages: no other allocation in this crate's tests asks for exactly this.
        const OWNED: usize = 5 * ALIGN;
        static PINS: AtomicUsize = AtomicUsize::new(0);
        static UNPINS: AtomicUsize = AtomicUsize::new(0);

        unsafe fn pin(_p: *mut u8, len: usize) -> bool {
            if len != OWNED {
                return false; // declined: not ours, and never passed to unpin
            }
            PINS.fetch_add(1, Ordering::SeqCst);
            true
        }
        unsafe fn unpin(_p: *mut u8, _len: usize) -> bool {
            UNPINS.fetch_add(1, Ordering::SeqCst);
            true
        }

        // The `unsafe fn` callbacks above only inspect the size and update
        // atomic counters; the hook install itself is safe.
        if !super::set_pin_hook(pin, unpin) {
            eprintln!("skipping: a pin hook was already installed in this process");
            return;
        }
        assert!(super::pin_hook_installed());

        let before = (PINS.load(Ordering::SeqCst), UNPINS.load(Ordering::SeqCst));
        {
            // An allocation failure is an environment problem, not a defect in
            // the hook, and there is nothing to assert about pinning without a
            // buffer. Skip rather than panic (the crate forbids panics).
            let Some(b) = AlignedBuf::with_capacity(OWNED) else {
                eprintln!("skipping: allocation of {OWNED} bytes failed");
                return;
            };
            assert!(
                b.is_pinned(),
                "the hook accepted this size, so the buffer must record it"
            );
            assert_eq!(PINS.load(Ordering::SeqCst), before.0 + 1, "pin ran once");
            assert_eq!(
                UNPINS.load(Ordering::SeqCst),
                before.1,
                "unpin must not run while the buffer lives"
            );
        }
        assert_eq!(
            UNPINS.load(Ordering::SeqCst),
            before.1 + 1,
            "unpin ran exactly once on drop"
        );

        // A declined buffer must never reach unpin.
        let unpins = UNPINS.load(Ordering::SeqCst);
        {
            let Some(b) = AlignedBuf::with_capacity(ALIGN) else {
                eprintln!("skipping: allocation of {ALIGN} bytes failed");
                return;
            };
            assert!(!b.is_pinned(), "the hook declined this size");
        }
        assert_eq!(
            UNPINS.load(Ordering::SeqCst),
            unpins,
            "a declined buffer must not be unpinned"
        );
    }
}
