[« Docs index](README.md)

# I/O & storage

`peregrine-io` owns every byte that moves between disk and RAM: an io_uring
reactor, the aligned slab pool, the warm expert cache, memory hints
(hugepages/NUMA), the topology probe, sensors, and perf counters. Design rule:
**minimal syscalls, zero userspace copies of bulk weight bytes**.

## The io_uring reactor (`ring.rs`)

A **custom single-owner reactor thread** built directly on the `io-uring`
crate — deliberately not `tokio-uring`, whose per-op Future model fights the
batched-submit / io-wq-worker-cap ownership the design needs.

- **Registered files** (`IOSQE_FIXED_FILE`): the streaming rings register
  every shard fd (buffered + O_DIRECT twins, `SafeTensors::shard_fds`) right
  after construction, so read SQEs name a fixed-file slot instead of
  re-resolving the fd each time. Rings run `COOP_TASKRUN`; **not**
  `SINGLE_ISSUER` — the scheduler's lane threads are respawned per layer, and
  a single-issuer ring would reject the new task with `EEXIST`.
- **Owned-completion lane** (`COLI_IO_COMPLETION`, default on): the demand
  path submits each claimed expert's regions with Reactor-owned landing
  buffers and reaps completions incrementally, forwarding every expert to the
  CPU pool the moment its last region lands — no whole-wave barrier, so
  compute on expert 1 overlaps the reads of experts 2..N. Bytes are
  byte-identical to the wave path (same regions, same carve); only delivery
  timing changes, which the `pos`-keyed reduce absorbs by construction.
  `COLI_IO_COMPLETION=0` restores the blocking wave;
  `COLI_IO_ENGINE=pread|regbuf` also implies the wave (those measurement arms
  are wave-shaped on purpose).
- **SQPOLL** (`COLI_SQPOLL=1`, default off): a kernel submission-polling
  thread that removes even the one enter syscall per submit batch
  (unprivileged since kernel 5.13). Opt-in because the poll kthread
  busy-polls a core until `COLI_SQPOLL_IDLE_MS` (default 2000) of quiet —
  usually the wrong trade on a CPU-contended box; the bench arm decides.
  `COLI_SQPOLL_CPU` pins the kthread. Streaming rings only, with graceful
  fallback to the plain `COOP_TASKRUN` ring if the kernel refuses. Under
  SQPOLL the tuner's `sq_full` signal reads near-zero (the kthread drains
  the SQ continuously); the read-µs EWMA remains the live signal.
- **Registered buffers**: `register_read_buffers()` + `IORING_OP_READ_FIXED`
  are implemented, tested, and reachable from the streaming path —
  `COLI_REGBUF` is read by the concurrent MoE lane (`concurrent.rs`) to select
  the registered-buffer read form.
- **Batched submits**: `read_experts_batched()` issues one deep submit per claim.
  An expert costs **two SQEs when its regions coalesce, six when they do not** —
  its three weight tensors are contiguous on disk (18,874,368 bytes at int4,
  37,748,736 on the int8 MTP layer) and its three `.qs` scales are a second run
  pooled at the front of the shard, so the common case is two reads. Experts
  straddling a shard boundary (~0.45 % of this container) keep all six.
  `COLI_EXPERT_MERGE=0` forces six, for A/B against a bit-identity assertion.
  Extents come from the load-time expert map (`ExpertIndex`), and each merged
  buffer is split back into six regions as refcounted `Bytes::View` windows —
  **no copy**, and admission to the warm cache is then free too, since a view is
  already shared. The split is computed from each tensor's own offset, never its
  position: on disk the three projections sit in alphabetical order (down, gate,
  up), so a positional split would load one matrix's bytes into another and still
  produce plausible activations.
  `read_many()` itself does **not** coalesce — it emits one SQE per `ReadReq`.
  This entry claimed "merge contiguous regions before submit" until 2026-08-09,
  describing an optimization no code performed; the merging now happens a level
  up, where the expert's extents are known.
- **fadvise integration**: `POSIX_FADV_WILLNEED` batched before main-path
  reads (`COLI_FADVISE_MAIN`, default on) — on the completion lane the hint
  covers the **next** claim window, issued on spare SQ slots while the current
  window streams (reads always outrank hints for slots); optional
  `POSIX_FADV_DONTNEED` after each streamed read for RSS-bounded runs
  (`COLI_FADVISE_DROP`).
- **Adaptive io-wq cap**: the [`IoTuner`](adaptive-runtime.md#iotuner)
  adjusts `iowq_max_workers` between forwards from an EWMA + SQ-full deltas
  (`COLI_IO_TUNE`, default on).
- **Retry ladder**: on a batched-read failure each region re-issues via
  `read_exact_retry` with linear backoff for transient
  `EIO`/`EAGAIN`/`EINTR` (`COLI_IO_RECOVERY`, default on).

Everything goes through the reactor — config, safetensors headers, all weight
loading. Only `tokenizer.json` and `/proc/meminfo` are read synchronously
(one-time).

## O_DIRECT lane

`COLI_DIRECT=1` enables the zero-copy DMA path: a twin fd opened with
O_DIRECT, 4 KiB base/length alignment, and `Reactor::read_direct_aligned`
DMA-ing each region's 4096-aligned superset straight into an owned
`AlignedBuf`, exposing the exact `[off, off+len)` sub-slice. This bypasses the
page cache entirely — the right call when streaming ~11 GB/token of
0.6 %-reuse expert data that would otherwise evict useful pages. Measured on
the reference box it raised raw device read rate by ~21 % (see
[Benchmarks](benchmarks.md)).

Weight loading itself is `pread` + `fadvise(DONTNEED)` for flat RSS — a
deliberate choice over mmap.

### Measuring the lane in isolation

[`examples/iobench.rs`](../crates/peregrine-io/examples/iobench.rs) drives the
`Reactor` against any file with no model loaded, mirroring colibrì's `iobench`
argument order so the two are directly comparable:

```bash
cargo run --release -p peregrine-io --example iobench -- FILE BLK_MB ITERS RINGS DIRECT
```

Each ring submits its whole batch in one call, so queue depth = `ITERS` — a
depth-1 loop measures per-request latency, not the device's parallel read rate,
and reads ~40 % low.

**Fixed 2026-08-02: the O_DIRECT lane itself ran at queue depth 1.**
`read_direct_aligned` looped one region at a time, each calling `read_many` with
a single-element slice, so a 96-region expert batch became 96 sequential ring
round-trips — the "batched reads" win never reached the direct path, and direct
reads measured *slower* than buffered ones. It now allocates every region's
landing buffer up front, submits them in one `read_many` (which chunks
internally to the ring's entry count), and completes short reads per region.
Peak memory is unchanged, since each region already owned its buffer for the
returned `Bytes`. Worth 1.2–1.3× on a LUKS NVMe; the residual gap to colibrì's
threaded-pread harness is still open, with dm-crypt CPU-boundness as the
hypothesis. See [Benchmarks](benchmarks.md#second-box-glm-52-on-a-7-gb-laptop).

## Slab pool (`slab.rs`)

A pool of aligned slabs for expert landing buffers. (Not lock-free, despite
older prose: `slab.rs` states outright that the outer `Mutex<Reactor>` already
serializes access, so a lock-free swap here would be dead weight.)
`checkout_tagged` / `checkin_tagged` return and verify a generation-tagged
`SlabHandle { gen }` so a straggler speculative load cannot write into a recycled
slab. **Wired 2026-08-06** — the O_DIRECT landing path (`ring.rs`, the sole
production call site) now checks out and returns tagged handles.

Two things had to be fixed before wiring, not after. The check asserted
`handle.gen < self.gen`, which **every** handle the pool ever issued satisfies,
because `gen` only increases — so the double-return it advertised could not be
detected, and wiring it first would merely have made an unfireable check
reachable. The pool now tracks the generations actually *outstanding*, and a
handle absent from that set — returned twice, or issued by a different pool — is
rejected with its buffer dropped rather than pushed onto the free-list, where it
would let two holders write the same allocation. And the check was a
`debug_assert!`, compiled out of exactly the build where a late completion can
happen; it now runs in release. Expert reads are
zero-copy into the weight: the landing region is a `peregrine_io::Bytes` the
streamed `QtWeight` moves in, and kernels read it via `Deref<[u8]>`.

## Warm cache & tiering

Covered in depth in [Prefetch & caching](prefetch-and-caching.md): the
budgeted warm RAM cache (`COLI_ECACHE_GB`) with Bloom-filter miss shortcut,
transparent zstd, negative TTL, heat-gated admission and idle recompression.

Eviction picks the lowest `(priority, recency)` — priority-weighted LRU
(`warmcache.rs::evict_to_budget`) — unless `COLI_CACHE_LFRU=1`, which replaces
the recency component with `tier::lfru_score` (`(heat << 8) | recency`) while
leaving priority as the primary key. Default off and bit-for-bit the historical
tuple; see [prefetch & caching](prefetch-and-caching.md#tiering--gpu-residency).

## Compression (`peregrine-core/src/compress.rs`)

One shared zstd codec threads through both storage levels:

- **On disk** — read support only. `SafeTensors` decodes compressed containers
  produced elsewhere, but no first-party path *writes* one:
  `pack::Blob::with_compression` has test-only callers, and
  `peregrine-requantize` writes uncompressed. The header carries
  `"compression": "zstd"` + `"uncompressed_nbytes"` and reads decompress
  transparently. See [Model format](model-format.md#safetensors-header-extensions).
- **In RAM** — `COLI_CACHE_COMPRESS` zstd-compresses warm-cache slabs on
  admit (~1.2× smaller — measured) and decodes on hit.

## Memory hints (`mem.rs`)

- **Hugepages** (`COLI_HUGEPAGE`, default on): `MADV_HUGEPAGE` applied at
  every ≥ 2 MB allocation choke point — `AlignedBuf::with_capacity`,
  registered read buffers, safetensors landing buffers. Ranges are narrowed
  to whole pages inside the caller's allocation so the destructive
  `MADV_DONTNEED` companion never touches neighboring mappings.
- **NUMA binding** (`COLI_NUMA_PIN=1`): `bind_local_if_enabled`
  (`sched_getcpu` → node → `mbind`) binds every ≥ 2 MB buffer to the
  allocating thread's node **before first touch**; worker threads pin
  round-robin across node-grouped CPUs (the `peregrine-par` pool via a
  std-only worker-startup hook, and the prefetch pool at spawn). CPUs are
  enumerated node-grouped, so consecutive workers fill a node before spilling
  to the next socket.
- **Malloc arenas**: both binaries call `cap_malloc_arenas()` at startup
  (`M_ARENA_MAX=2`); setting `MALLOC_ARENA_MAX` yourself or `COLI_NO_ARENA_CAP`
  makes it a no-op.
- **Trunk wiring** (`COLI_MLOCK=1`, `wire_resident`): `mlockall(MCL_CURRENT)`
  called from `Model::load` *after* the resident weights are in and *before* the
  warm cache fills, so it pins the trunk and leaves every later allocation —
  cache slabs, KV, streaming buffers — ordinary reclaimable memory.

  `MCL_CURRENT` and deliberately not `MCL_FUTURE`. That asymmetry is the whole
  design: a streaming MoE engine lives with a large resident trunk and a cache
  sized to the remainder, which is exactly the shape that invites the kernel to
  reclaim trunk pages to grow the page cache — and every reclaimed trunk page is
  re-read at disk speed in the middle of a token. The cache is *supposed* to be
  the part the kernel can take back; wiring it too would turn a gentle slowdown
  into an allocation failure.

  **It does not raise the memory ceiling, it removes variance.** A model that did
  not fit still does not fit — it now fails honestly instead of swapping, which is
  the better of the two. Needs `RLIMIT_MEMLOCK` headroom (`ulimit -l unlimited`,
  or `CAP_IPC_LOCK`); refusal is the normal outcome on a desktop default and is
  reported with the limit and the fix rather than failing the load. Note the
  interaction with `COLI_REGBUF_SLOTS`, which charges pinned pages against the
  same limit.

## Memory budgeting

`mem_available_bytes` is the smaller of `/proc/meminfo` `MemAvailable` and what
the process's cgroup permits (v2 `memory.max` − `memory.current`, else v1
`limit_in_bytes` − `usage_in_bytes`; unlimited sentinels are recognized by
magnitude and defer to the host figure).

`/proc/meminfo` is **not namespaced**, so inside a container it reports the host.
A 4 GB container on a 512 GB host would otherwise read 512 GB of headroom, size
its warm cache for hardware it is not running on, and be OOM-killed by the cgroup
while `[ram]` printed a comfortable projection. The parsing is pure and
unit-tested (`ram.rs`); the projection itself is unchanged.

See also the [expert-cache cliff](prefetch-and-caching.md#borrowed-negative-results):
a cache that fits by this arithmetic can still be too large, because `MemAvailable`
counts reclaimable page cache. `cache_cliff_warning` says so at load.

## Topology, sensors, perf (`topo.rs`, `sensors.rs`, `perf.rs`)

- **Topology probe**: logical CPUs, NUMA nodes
  (`/sys/devices/system/node/nodeN/cpulist`), Intel hybrid P/E core sets via
  `hybrid_cores()` (`/sys/devices/cpu_core/cpus` and
  `/sys/devices/cpu_atom/cpus` — appended as `, <P>P+<E>E hybrid` in
  `startup_banner()` when both sets are non-empty; used by `COLI_PIN_P_CORES`
  and `COLI_PIN_HYBRID`), and PCIe link speed/width per BDF
  (`/sys/bus/pci/devices/<bdf>/current_link_{speed,width}`); single-node
  fallback keeps every caller safe off-Linux.
- **Sensors**: `/sys/class/thermal` package temperature and a wrap-aware RAPL
  energy meter (`/sys/class/powercap`) — inputs to the
  [sensor governors](adaptive-runtime.md#sensor-governors).
- **Perf counters**: a real `perf_event_open(2)` LLC-miss counter
  (`PerfCounter::open_cache_misses`, hand-declared `PERF_ATTR_SIZE_VER0` attr
  layout, thread-following, user-space-only). Gated on
  `COLI_PERF_COUNTERS=1`; degrades to `None` wherever the kernel refuses.

## `unsafe` policy

`peregrine-io` is one of the three engine crates allowed `unsafe` — confined
to io_uring submission, aligned-buffer allocation, and the OS-interface
helpers (`madvise`, `sched_setaffinity`/`mbind`, `perf_event_open`). The
[bad-patterns audit](BAD_PATTERNS.md) reports any `unsafe` outside the
expected crates.

## Per-read latency distribution (`COLI_IO_LATENCY`)

Every other I/O figure on this page is a mean or a steady-state aggregate. None
of them can answer *"what is p99 for one token, and how much of it is page-fault
handling rather than device time"* — and **a mean is exactly the statistic an
SSD garbage-collection tail survives**. Periodic multi-hundred-millisecond
stalls move a mean by a few percent while dominating the tail, and `IoTuner`
smooths that signal by design.

`peregrine-io/src/latency.rs` is therefore a **histogram, not another EWMA**:
log-scale, four sub-buckets per octave, 0 µs–16 s, sampled **per completion** in
`Reactor::read_many` (a wave mean would average away the single slow read being
hunted), plus a `RUSAGE_THREAD` minor/major fault delta over the same window
(checkpointed via `Reactor::latency_checkpoint()` in `ring.rs::reap_owned` when
`reaped > 0`).
Per-ring histograms are merged at shutdown, because a per-ring p99 answers "how
slow was ring 2" when the question is "how slow was a read".

Related internal runtime accounting and retention bounds:

- `WarmCache::note_prefetch_deduped()` is called from `prefetch_worker` when a
  queued speculative item is already warm in the cache, tracking deduplicated
  prefetches separately from stale drops.
- `peregrine-model/src/weight.rs` caps retained thread-local scratch buffers
  at `I4G_TLS_MAX_RETAIN_ELEMS` (`1 << 20` `i32`s = 4 MiB) and
  `PREFILL_TLS_MAX_RETAIN_ELEMS` (`4 << 20` `f32`s = 16 MiB), shrinking back
  when a subsequent call uses at most one quarter of the cap.

### Reading it honestly

- The tail figure is **p99/p50**. The first version used p99/mean and was wrong
  in the only case that matters: one large outlier drags the mean above p99, so
  a fat tail reads as flat.
- `max/p50` is reported beside it. **p99 cannot resolve fewer than `count/100`
  stalls** — one stall in a hundred reads reports flat, correctly — so a window
  where p99 is flat and `max` is not prints "rare stalls p99 cannot resolve at
  this sample count", never "no tail".
- Undersampled quantiles print `n/a(20<100)`. A p99 from twenty samples is the
  slowest of twenty wearing the name.
- **Submit→complete is not device service time.** It includes queueing behind
  the ring's depth cap and io-wq scheduling. The report says so rather than
  letting a fat tail read as a statement about the drive.

### Measured on the real GLM-5.2 container, 2026-08-21

2400 expert reads, B=1, cold:

```
[latency] expert-read: n=2400 mean=61745.9us p50=40959us p90=114687us
                       p99=262143us p99.9=3381313us max=3381313us
[latency] expert-read: minor-faults=0 (0.00/read) major-faults=0
                       tail(p99/p50)=6.4x worst(max/p50)=82.6x
[latency] p99 is flat but the slowest read is >=10x the median: rare stalls
          p99 cannot resolve at this sample count.
```

**There is a fat tail, and p99 alone would have missed it.** The p99/p50 ratio is
6.4× — under the 10× threshold, i.e. "flat". The slowest read is **3.38 seconds
against a 41 ms median, 82.6×**. That is exactly the case the `max/p50` column
exists for, and the reason the report distinguishes "no tail" from "rare stalls
this window cannot resolve". A ratio-on-p99-alone instrument would have printed
reassurance.

**The host/device split is unambiguous here: zero.** `minor-faults=0`,
`major-faults=0` over 2400 reads, so essentially none of that latency is
page-fault handling — it is queueing plus device time. This answers directly a
question that had been put to this project and could not previously be answered.

Note what it does *not* settle: submit→complete includes queueing behind the
ring's depth cap, so a 3.38 s outlier is not yet proof the drive stalled. The
next step is an `iobench` arm at fixed queue depth to separate the two.

## Device geometry and layout alignment (`peregrine align-cost`)

The engine aligns O_DIRECT reads to 4096 (`slab::ALIGN`) because the *syscall*
requires it. That is not the granularity the **drive** serves at: NVMe parts
commonly advertise a 128 KB optimal transfer. An expert is read through six
regions, so a region whose start is arbitrary pays a straddled unit at each end,
six times per expert per routing.

`peregrine-io/src/geometry.rs` probes `optimal_io_size` from sysfs and models
what aligning region starts would cost and save. **The constant is probed, not
chosen** — an unprobeable device reports `ASSUMED` rather than quoting the
fallback as a measurement.

Note what this is *not* about. The idea arrived as "remap tensors to 2 MB
hugepages at the filesystem layer", which targets TLB pressure — and TLB
pressure is not in this read path, because **nothing `mmap`s the checkpoint**.
Reads go through io_uring or `pread` into owned buffers. What a straddled read
costs is **queue depth**: it becomes two device operations, and the second is
what stalls the pipeline.

Measured expectation on real expert shapes: a ~3 MB region spans ~23 units, so
starting mid-unit costs about **4 % more units for about 0.5 % more disk**. Small
but real — and a unit count is not a latency, so the writer stays untouched
until `iobench` confirms it on the real shards with a cold cache.
