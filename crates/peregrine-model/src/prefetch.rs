//! Background prefetch pool: per-stream io_uring lanes that warm the
//! expert cache ahead of the forward sweep.
//!
//! Extracted from `model.rs` (the pool, its spawn, and its worker loop) —
//! the lane machinery is self-contained given the sweep clock, the warm
//! cache, and the concurrent lane's item types. `Model` owns one pool and
//! stops it on drop; see `Model::prefetch`.

use std::sync::Arc;

use parking_lot::Mutex;
use peregrine_core::{Context, Error, SafeTensors};
use peregrine_io::{Reactor, WarmCache};

use crate::model::{max_expert_region_bytes, warm_item_is_stale, SweepClock};

/// Messages to the background prefetch lane.
pub(crate) enum PrefetchMsg {
    /// Warm these experts into the shared cache (skipping ones already resident).
    /// The `u64` is the [`SweepClock`] stamp at emit; `u64::MAX` marks a deliberate
    /// (non-speculative) warm the stale gate must never drop.
    Warm(Vec<crate::concurrent::PrefetchItem>, u64),
    /// Page-cache-hint these low-confidence experts via `fadvise(WILLNEED)` — no
    /// streaming, no cache insert (multi-path tier 2).
    Hint(Vec<crate::concurrent::HintItem>),
    /// Barrier: reply once every earlier message has been processed (tests).
    Sync(crossbeam_channel::Sender<()>),
    /// Drain and exit.
    Stop,
}

/// Owns the prefetch lane's channel + thread; joined on `Model` drop.
pub(crate) struct PrefetchHandle {
    pub(crate) tx: crossbeam_channel::Sender<PrefetchMsg>,
    join: Option<std::thread::JoinHandle<()>>,
}

/// A pool of background prefetch lanes, each with its own io_uring ring, so per-stream
/// prefetch proceeds in parallel. Lane 0 serves the single-stream path; batched serving
/// spreads sequences across lanes by `seq_id % lanes` for parallel-async prefetch.
pub(crate) struct PrefetchPool {
    lanes: Vec<PrefetchHandle>,
}

impl PrefetchPool {
    /// The lane assigned to work item `i` (round-robin). Never empty.
    ///
    /// **Only [`crate::model::Model::enqueue_seq_prefetch`] passes anything but 0**, and that is a
    /// policy rather than an oversight. The per-layer emitter and the router
    /// look-ahead are *staggered ahead of the compute cursor*: layer L's warm should
    /// land before layer L+1's, and a lane is FIFO only with respect to itself, so
    /// spreading one stream's emissions across lanes would let a later layer's read
    /// overtake an earlier one's — the opposite of what look-ahead is for. One
    /// logical stream therefore belongs on one lane.
    ///
    /// The genuinely spreadable callers are the bulk, order-free ones — the
    /// `tiers.json` seed and `enqueue_expert_replicas` — which enqueue a *set*. They
    /// stay on lane 0 until the lane-count measurement says lanes pay for themselves
    /// at all; parallelising a once-per-load warm on the strength of a plausible
    /// story is how the rest of this file grew knobs nobody measured.
    pub(crate) fn lane(&self, i: usize) -> &PrefetchHandle {
        &self.lanes[i % self.lanes.len()]
    }

    /// Block until every lane has drained its queue (FIFO barrier across the pool).
    pub(crate) fn barrier(&self) {
        for l in &self.lanes {
            let (tx, rx) = crossbeam_channel::bounded(1);
            if l.tx.send(PrefetchMsg::Sync(tx)).is_ok() && rx.recv().is_err() {
                peregrine_io::note_advisory_err(
                    "prefetch lane sync",
                    &"lane exited before acking the barrier",
                );
            }
        }
    }

    /// Drain and join every lane (called on `Model` drop). Idempotent: a lane
    /// whose handle is already taken is skipped, so the `Drop` backstop below
    /// is a no-op after an explicit `stop()`.
    pub(crate) fn stop(&mut self) {
        for l in &mut self.lanes {
            if l.join.is_none() {
                continue;
            }
            if l.tx.send(PrefetchMsg::Stop).is_err() {
                peregrine_io::note_advisory_err("prefetch lane stop", &"lane already exited");
            }
            if let Some(j) = l.join.take() {
                if j.join().is_err() {
                    peregrine_io::note_advisory_err("prefetch lane join", &"lane thread panicked");
                }
            }
        }
    }
}

impl Drop for PrefetchPool {
    /// Backstop for the paths that drop a pool without going through
    /// `Model::drop`'s explicit `stop()`: a post-spawn load error, or a pool
    /// dropped during unwinding. Lane threads also exit on sender disconnect,
    /// but joining here keeps shutdown deterministic instead of relying on
    /// detached workers noticing a closed channel.
    fn drop(&mut self) {
        self.stop();
    }
}

/// Number of parallel prefetch lanes. `COLI_PREFETCH_LANES` (default 1, floored at 1).
pub(crate) fn prefetch_lanes() -> usize {
    crate::engine_config::engine_config().prefetch_lanes
}

/// Spawn `lanes` prefetch workers sharing `cache`, each on its own ring. Read
/// `COLI_PREFETCH_VERIFY` fresh here (not a process-global) so it can be toggled at
/// load time: when set, each worker re-reads and byte-compares its speculative loads.
pub(crate) fn spawn_prefetch_pool(
    cache: &Arc<Mutex<WarmCache>>,
    st: &SafeTensors,
    direct: bool,
    lanes: usize,
    sweep: &Arc<SweepClock>,
) -> Result<PrefetchPool, Error> {
    let lanes = lanes.max(1);
    let verify = matches!(
        std::env::var("COLI_PREFETCH_VERIFY").as_deref(),
        Ok("1") | Ok("true")
    );
    let mut handles = Vec::with_capacity(lanes);
    for i in 0..lanes {
        let mut reactor = Reactor::new(64).ctx(|| "prefetch io_uring reactor init".to_string())?;
        if direct {
            reactor.configure_slab(max_expert_region_bytes(st), 2);
        }
        let cache = Arc::clone(cache);
        let sweep = Arc::clone(sweep);
        let (tx, rx) = crossbeam_channel::unbounded::<PrefetchMsg>();
        let join = std::thread::Builder::new()
            .name(format!("peregrine-prefetch-{i}"))
            .spawn(move || {
                numa_pin_worker(i); // opt-in NUMA affinity (COLI_NUMA_PIN=1)
                prefetch_worker(reactor, cache, rx, direct, verify, sweep)
            })
            .map_err(|e| Error::Format(format!("spawn prefetch thread: {e}")))?;
        handles.push(PrefetchHandle {
            tx,
            join: Some(join),
        });
    }
    Ok(PrefetchPool { lanes: handles })
}

/// Pin the calling worker thread to a CPU chosen round-robin from the discovered
/// NUMA topology. CPUs are enumerated node-grouped (all of node 0, then node 1,
/// …), so consecutive worker indices land on the same node first — keeping a
/// pool's memory traffic node-local before spilling to the next socket.
/// **Opt-in**: no-op unless `COLI_NUMA_PIN=1` (pinning on a single-node desktop
/// usually just fights the OS scheduler). Also installed as the `peregrine-par`
/// worker-startup hook (see [`install_numa_pin_hook`]).
pub(crate) fn numa_pin_worker(worker: usize) {
    if !peregrine_io::numa_pin_enabled() {
        return;
    }
    let topo = peregrine_io::topo::snapshot();
    let cpus: Vec<u32> = topo
        .numa
        .iter()
        .flat_map(|n| n.cpus.iter().copied())
        .collect();
    if cpus.is_empty() {
        return;
    }
    peregrine_io::pin_current_thread(cpus[worker % cpus.len()]);
}

fn prefetch_worker(
    mut reactor: Reactor,
    cache: Arc<Mutex<WarmCache>>,
    rx: crossbeam_channel::Receiver<PrefetchMsg>,
    direct: bool,
    verify: bool,
    sweep: Arc<SweepClock>,
) {
    loop {
        // `recv`'s only error is `Disconnected` — the model dropped its sender,
        // which is this thread's shutdown signal.
        let msg = match rx.recv() {
            Ok(msg) => msg,
            Err(crossbeam_channel::RecvError) => break,
        };
        match msg {
            PrefetchMsg::Warm(items, stamp) => {
                for item in items {
                    // Checked per item, not per batch: a batch can take long enough
                    // to service that it goes stale midway, and the whole point is
                    // to stop *before* the read. Two relaxed loads — cheaper than
                    // the cache probe below.
                    let slack = sweep.slack.load(std::sync::atomic::Ordering::Relaxed);
                    if warm_item_is_stale(sweep.now(), stamp, slack) {
                        cache.lock().note_prefetch_stale_dropped(1);
                        continue;
                    }
                    let key = item.key();
                    if cache.lock().contains(key) {
                        continue; // already warm — don't re-read
                    }
                    let slab = match crate::concurrent::prefetch_read(&mut reactor, &item, direct) {
                        Ok(slab) => slab,
                        // failed speculative read: dropped by design — the real
                        // forward will stream the expert through the normal path
                        Err(e) => {
                            peregrine_io::note_advisory_err("speculative prefetch read", &e);
                            continue;
                        }
                    };
                    if verify {
                        // re-read and byte-compare — a mismatch means a real I/O bug,
                        // recorded as a counter (never a panic — lint-forbidden).
                        match crate::concurrent::prefetch_read(&mut reactor, &item, direct) {
                            Ok(check) => {
                                if check != slab {
                                    cache.lock().note_verify_mismatch();
                                }
                            }
                            Err(e) => {
                                peregrine_io::note_advisory_err("prefetch verify re-read", &e)
                            }
                        }
                    }
                    let mut c = cache.lock();
                    c.note_prefetch_read(key.0);
                    c.insert_prefetched(key, slab);
                }
            }
            PrefetchMsg::Hint(items) => {
                for item in items {
                    for &(fd, off, len) in item.regions() {
                        // advisory only — moves no bytes, can't affect output
                        if let Err(e) = reactor.fadvise_willneed(fd, off, len) {
                            peregrine_io::note_advisory_err("fadvise willneed hint", &e);
                        }
                    }
                    cache.lock().note_fadvise();
                }
            }
            PrefetchMsg::Sync(reply) => {
                if reply.send(()).is_err() {
                    peregrine_io::note_advisory_err("prefetch sync ack", &"barrier requester gone");
                }
            }
            PrefetchMsg::Stop => break,
        }
    }
}
