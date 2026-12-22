//! Disk-persisted KV sessions (`COLI_KV_STORE_DIR`): the prefix cache extended
//! across process restarts — a port of ds4/DwarfStar's `ds4_kvstore` design.
//!
//! Why it pays on this engine in particular: a restored prefix of `n` tokens
//! skips `n` positions of prefill, and every prefill position streams its
//! routed-expert union from disk — ~10.85 GB per token measured. One stored
//! row is ~176 KiB (f32 at GLM-5.2 shapes), so the trade is roughly 60 000
//! bytes of expert reads saved per byte of checkpoint read back.
//!
//! Safety over cleverness, in the order the failure would bite:
//! - **Identity.** Every file records a fingerprint of the model container
//!   (config bytes + each shard's header page, which carries the requantize
//!   provenance stamp). A checkpoint from a different container — another
//!   quantization scheme, another model — is never even indexed.
//! - **Integrity.** An FNV-1a-64 trailer over the whole file; a flipped byte
//!   skips the file with an advisory, and the request cold-prefills instead.
//! - **Match by tokens, never by hash.** The full token ids live in the file
//!   and are compared against the prompt before use, preserving the prefix
//!   cache's documented no-collision invariant (`batch.rs`). The hash in the
//!   *filename* is only a dedup key.
//! - **Dtype.** The engine's `COLI_KV_DTYPE` must equal the file's; a mismatch
//!   is a skip, not a conversion — f16 rows restored into an f32 engine would
//!   build a cache no cold prefill of that engine could produce.
//!
//! Writes are asynchronous as of 2026-08-15 — the follow-up the previous
//! paragraph here named ("a background writer … if that ever shows") is now
//! the implementation. The engine thread pays only the prefix copy
//! (`SeqKv::export_prefix`, a memcpy that must borrow the live KV); the
//! serialize + hash + fsync — the 0.3–2 s a 2k-token/~350 MB entry costs —
//! happens on a dedicated writer thread behind a **depth-1 queue**. A writer
//! still busy with the previous checkpoint costs the new one (`dropped_busy`),
//! never a decode stall: a checkpoint is an optimization, and the one thing it
//! must never do is hold up the batch it exists to speed up. Files still
//! commit temp + atomic rename, so a crash mid-write leaves no torn entry.

use parking_lot::Mutex;
use peregrine_core::config::Cfg;
use peregrine_core::{durable, note_advisory_err, Context, Error};
use peregrine_model::{KvDtype, KvExport, KvLayerExport, Model, SeqKv};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufReader, Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MAGIC: [u8; 4] = *b"PGKV";
const VERSION: u32 = 1;

/// Prompts shorter than this never touch the disk store. Deliberately higher
/// than the in-memory `PREFIX_CACHE_MIN_TOKENS`: a disk entry costs a write, a
/// directory scan on every boot, and cap budget, so it must save a prefill
/// long enough to notice ("after long prefill" in ds4's trigger list).
const KV_STORE_MIN_TOKENS: usize = 256;

/// Bounded memory for remembered evicted heads (see `IndexState`): 4096
/// fingerprints are a few tens of KiB, and a head evicted longer ago than
/// that is cold enough that forgetting it costs at most one uncounted
/// redemand.
const EVICTED_HEAD_MAX: usize = 4096;

/// Cap on the demand map, cleared wholesale past this many heads. The map
/// only feeds the save gate, so losing every count at once is acceptable —
/// a head must simply re-earn its demand — and bounding it keeps a
/// long-running server's memory independent of how many distinct prompt
/// heads it has ever been probed with.
const DEMAND_MAP_MAX: usize = 65_536;

/// FNV-1a-64 — inline because `peregrine-serve` adds no dependency for eight
/// lines, and because this is a corruption tripwire and a dedup key, not
/// cryptography: nothing here defends against an adversary editing files.
fn fnv1a64(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// ds4's save canonicalization: trim a short tail (their BPE-boundary hedge —
/// the last few tokens of a stopped stream re-tokenize differently more often
/// than the body), then align down so re-saves of a growing session land on
/// shared boundaries and dedup instead of accumulating off-by-a-few variants.
fn save_len(n: usize, trim: usize, align: usize) -> usize {
    let n = n.saturating_sub(trim);
    if align > 1 {
        n - n % align
    } else {
        n
    }
}

/// Longest shared prefix of two token streams.
fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Fingerprint of a prompt head: the first 64 token ids, each hashed in
/// little-endian via the same `fnv1a64` the container fingerprint uses.
/// Demand and evicted-head bookkeeping key on this — deliberately a head,
/// not the whole prompt, because a growing session's later saves extend
/// the same opening and should inherit the head's demonstrated demand.
fn head_fp(tokens: &[i32]) -> u64 {
    let mut h = FNV_OFFSET;
    for &t in &tokens[..tokens.len().min(64)] {
        h = fnv1a64(h, &t.to_le_bytes());
    }
    h
}

/// Fingerprint the loaded shard set, including files resolved by model_paths.json.
/// File identity and change times invalidate locally replaced or edited weights.
fn container_fingerprint(model: &Model) -> Result<u64, Error> {
    let cfg_path = model.checkpoint_dir().join("config.json");
    let cfg_bytes =
        peregrine_io::read_file(&cfg_path).ctx(|| format!("read {}", cfg_path.display()))?;
    let mut h = fnv1a64(FNV_OFFSET, b"peregrine-kv-2");
    h = fnv1a64(h, &cfg_bytes);
    for (path, file) in model.checkpoint_shards() {
        let meta = file.metadata().ctx(|| format!("stat {}", path.display()))?;
        for value in [
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime() as u64,
            meta.mtime_nsec() as u64,
            meta.ctime() as u64,
            meta.ctime_nsec() as u64,
        ] {
            h = fnv1a64(h, &value.to_le_bytes());
        }
        let mut page = [0u8; 4096];
        let head = &mut page[..meta.len().min(4096) as usize];
        file.read_exact_at(head, 0)
            .ctx(|| format!("read header of {}", path.display()))?;
        h = fnv1a64(h, head);
    }
    Ok(h)
}

fn dtype_tag(dt: KvDtype) -> u32 {
    match dt {
        KvDtype::F32 => 0,
        KvDtype::F16 => 1,
        KvDtype::F8 => 2,
        KvDtype::Q8 => 3,
    }
}

fn dtype_from_tag(t: u32) -> Option<KvDtype> {
    match t {
        0 => Some(KvDtype::F32),
        1 => Some(KvDtype::F16),
        2 => Some(KvDtype::F8),
        3 => Some(KvDtype::Q8),
        _ => None,
    }
}

/// A `Write` shim that folds everything written through it into a running
/// FNV-1a-64, so a checkpoint streams to disk without ever assembling the
/// ~350 MB payload in memory just to hash it.
struct HashingWriter<W: Write> {
    w: W,
    h: u64,
}

/// A `std::io::Write` sink whose bytes reach the file through a borrowed
/// io_uring reactor (reused across checkpoints on the writer thread).
///
/// Two things `Write` does not give us and this has to carry itself. Positioned
/// writes need an explicit offset, so the sink owns its cursor. And a checkpoint
/// is emitted as a run of chunked `write_all`s, so the sink keeps coalescing
/// into a borrowed 8 MiB buffer and issues one `Reactor::write_all` per full
/// chunk without reallocating past `CHUNK`.
struct RingSink<'a> {
    reactor: &'a mut peregrine_io::Reactor,
    fd: std::os::unix::io::RawFd,
    /// Next file offset to write at — `Write` carries no position of its own.
    off: u64,
    buf: &'a mut Vec<u8>,
}

impl<'a> RingSink<'a> {
    /// Staging size. Large enough that the per-op cost disappears against the
    /// payload, small enough to be invisible next to the checkpoint itself.
    const CHUNK: usize = 8 << 20;

    fn new(
        reactor: &'a mut peregrine_io::Reactor,
        fd: std::os::unix::io::RawFd,
        buf: &'a mut Vec<u8>,
    ) -> RingSink<'a> {
        buf.clear();
        if buf.capacity() < Self::CHUNK {
            buf.reserve(Self::CHUNK - buf.capacity());
        }
        RingSink {
            reactor,
            fd,
            off: 0,
            buf,
        }
    }

    fn drain(&mut self) -> std::io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        self.reactor.write_all(self.fd, self.off, self.buf)?;
        self.off += self.buf.len() as u64;
        self.buf.clear();
        Ok(())
    }

    /// Flush anything staged, then force it to the device. Ordering is safe only
    /// because `write_all` reaps every write completion before this submits the
    /// sync — io_uring does not order a write against a following fsync.
    fn finish(&mut self) -> std::io::Result<()> {
        self.drain()?;
        self.reactor.fsync(self.fd)
    }
}

impl Write for RingSink<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut rest = buf;
        while !rest.is_empty() {
            let room = Self::CHUNK.saturating_sub(self.buf.len());
            if room == 0 {
                self.drain()?;
                continue;
            }
            let take = rest.len().min(room);
            self.buf.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.buf.len() >= Self::CHUNK {
                self.drain()?;
            }
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.drain()
    }
}

/// Chunk size for safe little-endian serialization and streaming reads (256 KiB).
const IO_SCRATCH_BYTES: usize = 256 << 10;

/// Streaming `Read` wrapper that hashes every body byte consumed into FNV-1a-64
/// and bounds reads strictly to `remaining` so a corrupt header cannot read
/// past the checksummed body into the trailer or trigger unbounded allocation.
struct HashingReader<'a, R: Read> {
    r: R,
    h: u64,
    remaining: u64,
    path: &'a Path,
}

impl<'a, R: Read> HashingReader<'a, R> {
    fn new(r: R, body_len: u64, path: &'a Path) -> Self {
        Self {
            r,
            h: FNV_OFFSET,
            remaining: body_len,
            path,
        }
    }

    fn read_exact_body(&mut self, dst: &mut [u8]) -> Result<(), Error> {
        if dst.len() as u64 > self.remaining {
            return Err(Error::Format(format!(
                "{}: truncated checkpoint body",
                self.path.display()
            )));
        }
        self.r
            .read_exact(dst)
            .ctx(|| format!("read {}", self.path.display()))?;
        self.h = fnv1a64(self.h, dst);
        self.remaining -= dst.len() as u64;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let mut b = [0u8; 4];
        self.read_exact_body(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        let mut b = [0u8; 8];
        self.read_exact_body(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn skip_and_hash(&mut self, mut n: u64, scratch: &mut [u8]) -> Result<(), Error> {
        if n > self.remaining {
            return Err(Error::Format(format!(
                "{}: truncated checkpoint body",
                self.path.display()
            )));
        }
        let step_cap = scratch.len().max(1);
        while n > 0 {
            let take = n.min(step_cap as u64) as usize;
            self.read_exact_body(&mut scratch[..take])?;
            n -= take as u64;
        }
        Ok(())
    }

    /// Read `keep` little-endian `f32` values from a `total`-element stream,
    /// hashing and discarding the remaining `total - keep` elements without
    /// allocating memory for them.
    fn read_f32s_prefix(
        &mut self,
        total: usize,
        keep: usize,
        scratch: &mut [u8],
    ) -> Result<Vec<f32>, Error> {
        let total_bytes = total
            .checked_mul(4)
            .ok_or_else(|| Error::Format("kvstore length overflow".into()))?
            as u64;
        if total_bytes > self.remaining {
            return Err(Error::Format(format!(
                "{}: stream length exceeds checkpoint size",
                self.path.display()
            )));
        }
        let keep = keep.min(total);
        let mut out = Vec::with_capacity(keep);
        let chunk_elems = (scratch.len() / 4).max(1);
        let mut left = keep;
        while left > 0 {
            let elems = left.min(chunk_elems);
            let nbytes = elems * 4;
            self.read_exact_body(&mut scratch[..nbytes])?;
            for c in scratch[..nbytes].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*c));
            }
            left -= elems;
        }
        let tail_bytes = ((total - keep) as u64) * 4;
        self.skip_and_hash(tail_bytes, scratch)?;
        Ok(out)
    }

    fn verify_trailer(mut self, scratch: &mut [u8]) -> Result<(), Error> {
        if self.remaining > 0 {
            let left = self.remaining;
            self.skip_and_hash(left, scratch)?;
        }
        let mut trailer = [0u8; 8];
        self.r
            .read_exact(&mut trailer)
            .ctx(|| format!("read trailer of {}", self.path.display()))?;
        let want = u64::from_le_bytes(trailer);
        if self.h != want {
            return Err(Error::Format(format!(
                "{}: checksum mismatch (corrupt or torn)",
                self.path.display()
            )));
        }
        Ok(())
    }
}

/// Write a slice of `f32` values as little-endian bytes in `scratch`-sized
/// chunks rather than one 4-byte `write_all` call per element.
fn write_f32_chunked<W: Write>(
    w: &mut W,
    vals: &[f32],
    scratch: &mut Vec<u8>,
) -> std::io::Result<()> {
    let chunk_elems = (IO_SCRATCH_BYTES / 4).max(1);
    for chunk in vals.chunks(chunk_elems) {
        scratch.clear();
        scratch.reserve(chunk.len() * 4);
        for &v in chunk {
            scratch.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(scratch)?;
    }
    Ok(())
}

/// Write a slice of token ids as little-endian `u32` bytes in chunks.
fn write_tokens_chunked<W: Write>(
    w: &mut W,
    tokens: &[i32],
    scratch: &mut Vec<u8>,
) -> std::io::Result<()> {
    let chunk_elems = (IO_SCRATCH_BYTES / 4).max(1);
    for chunk in tokens.chunks(chunk_elems) {
        scratch.clear();
        scratch.reserve(chunk.len() * 4);
        for &t in chunk {
            scratch.extend_from_slice(&(t as u32).to_le_bytes());
        }
        w.write_all(scratch)?;
    }
    Ok(())
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(buf)?;
        self.h = fnv1a64(self.h, &buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

/// One indexed checkpoint. Tokens are held in memory (a few KiB per entry) so
/// a lookup is a pure compare; the payload stays on disk until a hit.
struct IndexEntry {
    path: PathBuf,
    tokens: Vec<i32>,
    bytes: u64,
}

/// The shared index and its selective-promotion bookkeeping, behind the one
/// lock the writer thread already shares. Demand counts in `best_match_len`
/// (which takes `&self`, so its mutation needs interior access) and evictions
/// are recorded in `index_committed` (which runs on the writer thread with
/// only a `WriterCtx`), so both belong here beside the entries rather than
/// on `KvSessionStore` — reusing the existing lock instead of adding a
/// second one whose ordering against the index lock would need care.
struct IndexState {
    entries: Vec<IndexEntry>,
    /// Lookup demand per prompt head (`head_fp`), counting probe and load
    /// calls — see `note_demand`.
    demands: HashMap<u64, u32>,
    /// Heads evicted at the byte cap, oldest first, capped at
    /// `EVICTED_HEAD_MAX`; `evicted_set` is the same heads for membership.
    evicted_heads: VecDeque<u64>,
    evicted_set: HashSet<u64>,
    /// Cap evictions recorded writer-side. Entries a longer covering save
    /// supersedes are dedup, not evictions, and are not counted here.
    evictions: u64,
}

/// Counters for `/metrics`: the store snapshots this and stays
/// transport-agnostic. `hits` is the historical `loaded` counter and
/// `saves` the historical `saved` one, reused rather than duplicated —
/// see [`KvSessionStore::stats`], which the `/metrics` handler calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvStoreStats {
    pub lookups: u64,
    /// Prompt positions actually handed back by restores — the bytes a
    /// restored prefix did not have to re-prefill.
    pub tokens_restored: u64,
    pub hits: u64,
    pub misses: u64,
    pub saves: u64,
    pub saves_skipped_demand: u64,
    pub evictions: u64,
    pub redemands_after_eviction: u64,
}

/// The store: a directory of `.pgkv` checkpoints plus an in-memory token
/// index, LRU-ordered (scan order = mtime at boot, touched entries move to the
/// back, eviction pops the front). The index is shared with the writer thread
/// — a checkpoint appears in it only once its file has committed — and every
/// lock hold on it is index bookkeeping, never file I/O.
pub struct KvSessionStore {
    dir: PathBuf,
    trim: usize,
    align: usize,
    fingerprint: u64,
    dtype: KvDtype,
    cfg: Cfg,
    entries: Arc<Mutex<IndexState>>,
    /// The write path's inputs, kept for the synchronous mode; the writer
    /// thread owns a clone sharing the same `entries`.
    ctx: WriterCtx,
    /// `COLI_KV_STORE_SYNC=1`: serialize + fsync on the calling (engine) thread
    /// — the pre-2026-08-15 behaviour. Exists as the A/B control arm for the
    /// async writer and as an operator fallback; resolved once at open, never
    /// through a process-global.
    sync_writes: bool,
    /// Depth-1 channel to the writer thread; `None` if the spawn failed at open
    /// (checkpoints disabled by advisory, loads unaffected) or in sync mode.
    writer_tx: Option<std::sync::mpsc::SyncSender<WriterMsg>>,
    writer_busy: Arc<AtomicBool>,
    writer_join: Option<std::thread::JoinHandle<()>>,
    /// Checkpoints accepted for write. The write itself is asynchronous, so a
    /// downstream failure is an advisory, not a decrement — this counts what
    /// serving decided to persist.
    pub saved: u64,
    pub loaded: u64,
    pub tokens_restored: u64,
    /// Checkpoints declined because the writer was still busy with the previous
    /// one — each was an optimization forgone, never an error.
    pub dropped_busy: u64,
    /// `COLI_KV_STORE_MIN_DEMAND` (0 = historical always-save): a prefix is
    /// written only once its head has been looked up at least this many
    /// times — selective promotion, so one-off long prompts do not spend
    /// disk writes and cap budget. Set from the environment in `from_env`;
    /// `open` keeps the 0 default its historical callers rely on.
    min_demand: usize,
    /// `COLI_KV_STORE_MAX_LOAD_TOKENS` (0 = unlimited, historical): cap how
    /// many stored tokens one restore may hand back; the caller re-prefills
    /// the tail. Bounds restore size per request.
    max_load_tokens: usize,
    /// `load_longest` calls and the misses among them (`best_match_len`
    /// probes count as demand only, not lookups); hits are `loaded` above.
    lookups: u64,
    misses: u64,
    /// Saves the demand gate declined. Distinct from a covered dedup skip:
    /// the prefix was worth writing, it simply had not been demanded yet.
    saves_skipped_demand: u64,
    /// Misses whose head matches a previously evicted entry: evidence the
    /// cap evicted something still wanted.
    redemands_after_eviction: u64,
}

/// Work for the writer thread.
enum WriterMsg {
    /// Serialize + fsync one checkpoint, then index it.
    Write { tokens: Vec<i32>, export: KvExport },
    /// Barrier: reply once every earlier write has committed or failed. Tests
    /// and orderly shutdown use it; serving never does.
    Sync(std::sync::mpsc::Sender<()>),
}

/// Everything `write_entry` and the index bookkeeping need, snapshotted at
/// open so the writer owns its inputs outright. `Clone` because the store keeps
/// one copy for the synchronous path (`COLI_KV_STORE_SYNC`) and hands one to
/// the writer thread — the `entries` Arc makes both views the same index.
#[derive(Clone)]
struct WriterCtx {
    dir: PathBuf,
    fingerprint: u64,
    dtype: KvDtype,
    cfg: Cfg,
    cap_bytes: u64,
    entries: Arc<Mutex<IndexState>>,
    writer_busy: Arc<AtomicBool>,
}

impl KvSessionStore {
    /// Build from the environment: `None` when `COLI_KV_STORE_DIR` is unset —
    /// the historical no-disk behavior — or when the store cannot open (an
    /// advisory, never a fatal: a broken store must not take serving down).
    /// `COLI_KV_STORE_MB` caps the directory (default 16384); ds4's suffix
    /// trim is `COLI_KV_STORE_TRIM` (default 32 tokens).
    /// `COLI_KV_STORE_MIN_DEMAND` (default 0 = always save) gates saves on
    /// demonstrated lookup demand for the prompt head, and
    /// `COLI_KV_STORE_MAX_LOAD_TOKENS` (default 0 = unlimited) budgets how
    /// many stored tokens one restore may return.
    pub fn from_env(model: &Model, align: usize) -> Option<KvSessionStore> {
        let dir = std::env::var("COLI_KV_STORE_DIR").ok()?;
        let dir = PathBuf::from(dir.trim());
        if dir.as_os_str().is_empty() {
            return None;
        }
        let cap_mb = std::env::var("COLI_KV_STORE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(16384);
        let trim = std::env::var("COLI_KV_STORE_TRIM")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(32);
        let sync = matches!(
            std::env::var("COLI_KV_STORE_SYNC").ok().as_deref(),
            Some("1") | Some("true")
        );
        let min_demand = std::env::var("COLI_KV_STORE_MIN_DEMAND")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let max_load_tokens = std::env::var("COLI_KV_STORE_MAX_LOAD_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        match KvSessionStore::open(
            &dir,
            model,
            cap_mb.saturating_mul(1024 * 1024),
            trim,
            align,
            sync,
        ) {
            Ok(mut s) => {
                // `open` keeps the historical callers' zero defaults; the
                // environment knobs land here, where they are read.
                s.min_demand = min_demand;
                s.max_load_tokens = max_load_tokens;
                Some(s)
            }
            Err(e) => {
                note_advisory_err("kvstore open (disk KV disabled)", &e);
                None
            }
        }
    }

    pub(crate) fn open(
        dir: &Path,
        model: &Model,
        cap_bytes: u64,
        trim: usize,
        align: usize,
        sync: bool,
    ) -> Result<KvSessionStore, Error> {
        std::fs::create_dir_all(dir).ctx(|| format!("create {}", dir.display()))?;
        let writer_busy = Arc::new(AtomicBool::new(false));
        let ctx = WriterCtx {
            dir: dir.to_path_buf(),
            fingerprint: container_fingerprint(model)?,
            dtype: peregrine_model::kv_dtype(),
            cfg: model.cfg.clone(),
            cap_bytes,
            entries: Arc::new(Mutex::new(IndexState {
                entries: Vec::new(),
                demands: HashMap::new(),
                evicted_heads: VecDeque::new(),
                evicted_set: HashSet::new(),
                evictions: 0,
            })),
            writer_busy: Arc::clone(&writer_busy),
        };
        let mut s = KvSessionStore {
            dir: dir.to_path_buf(),
            trim,
            align: align.max(1),
            fingerprint: ctx.fingerprint,
            dtype: ctx.dtype,
            cfg: model.cfg.clone(),
            entries: Arc::clone(&ctx.entries),
            ctx,
            sync_writes: sync,
            writer_tx: None,
            writer_busy,
            writer_join: None,
            saved: 0,
            loaded: 0,
            tokens_restored: 0,
            dropped_busy: 0,
            min_demand: 0,
            max_load_tokens: 0,
            lookups: 0,
            misses: 0,
            saves_skipped_demand: 0,
            redemands_after_eviction: 0,
        };
        s.scan()?;
        if !sync {
            let ctx = s.ctx.clone();
            let (tx, rx) = std::sync::mpsc::sync_channel::<WriterMsg>(1);
            match std::thread::Builder::new()
                .name("peregrine-kvstore-writer".into())
                .spawn(move || writer_loop(ctx, rx))
            {
                Ok(j) => {
                    s.writer_tx = Some(tx);
                    s.writer_join = Some(j);
                }
                // No writer means no new checkpoints; restores still work, and a
                // store that cannot spawn a thread has bigger problems than this.
                Err(e) => note_advisory_err("kvstore writer spawn (checkpoints disabled)", &e),
            }
        }
        Ok(s)
    }

    /// Index every readable checkpoint for this container, oldest first.
    /// Wrong-fingerprint or wrong-dtype files are skipped without noise — they
    /// are valid checkpoints for some other configuration sharing the dir.
    fn scan(&mut self) -> Result<(), Error> {
        let mut found: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&self.dir)
            .ctx(|| format!("scan {}", self.dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "pgkv"))
            .filter_map(|p| {
                std::fs::metadata(&p)
                    .and_then(|m| m.modified())
                    .ok()
                    .map(|t| (t, p))
            })
            .collect();
        found.sort();
        for (_, path) in found {
            match self.read_header(&path) {
                Ok(Some((tokens, bytes))) => self.entries.lock().entries.push(IndexEntry {
                    path,
                    tokens,
                    bytes,
                }),
                Ok(None) => {} // another container's checkpoint; leave it be
                Err(e) => note_advisory_err("kvstore index (file skipped)", &e),
            }
        }
        Ok(())
    }

    /// Parse just the fixed header and token list; `Ok(None)` = a well-formed
    /// file that belongs to a different container or dtype.
    fn read_header(&self, path: &Path) -> Result<Option<(Vec<i32>, u64)>, Error> {
        let bytes = std::fs::metadata(path)
            .ctx(|| format!("stat {}", path.display()))?
            .len();
        // Two positioned reads rather than one batched submit: the token list's
        // length is parsed out of the fixed header, so the second read cannot be
        // sized until the first has landed.
        const FIXED: usize = 4 + 4 + 8 + 4 + 4 + 4 + 4 + 4;
        let fixed = peregrine_io::read_region(path, 0, FIXED)
            .ctx(|| format!("read header of {}", path.display()))?;
        if fixed.len() < FIXED {
            return Err(Error::Format(format!(
                "{}: truncated header",
                path.display()
            )));
        }
        let (magic, rest) = fixed.split_at(4);
        if magic != MAGIC {
            return Err(Error::Format(format!(
                "{}: not a PGKV file",
                path.display()
            )));
        }
        let u32_at = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let version = u32_at(rest, 0);
        if version != VERSION {
            return Err(Error::Format(format!(
                "{}: PGKV version {version}, this build reads {VERSION}",
                path.display()
            )));
        }
        let fp = u64::from_le_bytes([
            rest[4], rest[5], rest[6], rest[7], rest[8], rest[9], rest[10], rest[11],
        ]);
        let dt = u32_at(rest, 12);
        if fp != self.fingerprint || dtype_from_tag(dt) != Some(self.dtype) {
            return Ok(None);
        }
        let n_layers = u32_at(rest, 16) as usize;
        let n_tokens = u32_at(rest, 28) as usize;
        if n_layers != self.cfg.n_layers as usize {
            return Ok(None);
        }
        let want = n_tokens
            .checked_mul(4)
            .filter(|&size| size as u64 <= bytes.saturating_sub(FIXED as u64))
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: token count exceeds checkpoint size",
                    path.display()
                ))
            })?;
        let tok_bytes = peregrine_io::read_region(path, FIXED as u64, want)
            .ctx(|| format!("read tokens of {}", path.display()))?;
        if tok_bytes.len() < want {
            return Err(Error::Format(format!(
                "{}: truncated token list",
                path.display()
            )));
        }
        let tokens = tok_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        Ok(Some((tokens, bytes)))
    }

    /// Longest match the index *could* serve for `prompt`, without any file
    /// I/O — the cheap probe `PrefixStore` uses to decide whether reading a
    /// checkpoint can beat what memory already has.
    pub fn best_match_len(&self, prompt: &[i32]) -> usize {
        self.note_demand(prompt);
        let cap = prompt.len().saturating_sub(1);
        self.entries
            .lock()
            .entries
            .iter()
            .map(|e| common_prefix(&e.tokens, prompt).min(cap))
            .max()
            .unwrap_or(0)
    }

    /// Record one lookup demand for `prompt`'s head. Demand counts lookup
    /// calls: this probe and `load_longest` each count one, so an admission
    /// that probes then loads records two for the same turn, while a
    /// probe-only admission records one. The save gate compares with `>=`,
    /// so the default `COLI_KV_STORE_MIN_DEMAND=0` keeps the historical
    /// always-save behavior, and `=2` persists only prefixes demonstrated
    /// repeatedly — for a head not yet on disk that means, in practice, a
    /// second-turn prefix. Takes `&self` because `best_match_len` does; the
    /// map lives in the shared `IndexState` lock for that reason.
    fn note_demand(&self, prompt: &[i32]) {
        let fp = head_fp(prompt);
        let mut state = self.entries.lock();
        // Bounded memory: past the cap the whole map clears. It only feeds
        // the gate, so a cleared head simply re-earns its demand.
        if state.demands.len() > DEMAND_MAP_MAX {
            state.demands.clear();
        }
        let demand = state.demands.entry(fp).or_insert(0);
        *demand = demand.saturating_add(1);
    }

    /// Restore the longest stored prefix of `prompt`, capped (like the
    /// in-memory cache) at `prompt.len() - 1` so prefill still runs for at
    /// least one position. Every failure is an advisory and a `None` — the
    /// request then cold-prefills, which is always correct.
    ///
    /// When `COLI_KV_STORE_MAX_LOAD_TOKENS` is set, the restored prefix is
    /// further truncated to that budget: truncation only narrows the cache
    /// view handed back, and the caller re-prefills the tail
    /// (`prompt[n..]`) through the normal prefill path, so a budget below
    /// the stored length costs prefill work, never correctness.
    pub fn load_longest(&mut self, prompt: &[i32]) -> Option<(SeqKv, usize)> {
        self.note_demand(prompt);
        self.lookups += 1;
        let mut hit = self.load_longest_inner(prompt);
        if self.max_load_tokens > 0 {
            if let Some((kv, n)) = hit.as_mut() {
                if *n > self.max_load_tokens {
                    kv.truncate(self.max_load_tokens);
                    *n = self.max_load_tokens;
                }
            }
        }
        match &hit {
            // `tokens_restored` counts what was actually handed back, i.e.
            // after any budget truncation above — not what the file held.
            Some((_, n)) => self.tokens_restored += *n as u64,
            None => {
                self.misses += 1;
                // A miss for a head the cap evicted is a redemand: still
                // wanted, no longer served. Hits for that head (a longer
                // covering entry) do not count — only the miss path does.
                if self.entries.lock().evicted_set.contains(&head_fp(prompt)) {
                    self.redemands_after_eviction += 1;
                }
            }
        }
        hit
    }

    /// The restore proper: candidate pick, file read, LRU touch. The
    /// wrapper above owns demand, the load budget, and hit/miss accounting,
    /// so every exit here — empty prompt, no candidate, short match, torn
    /// file — is counted exactly once by the caller.
    fn load_longest_inner(&mut self, prompt: &[i32]) -> Option<(SeqKv, usize)> {
        let cap = prompt.len().checked_sub(1)?;
        // Pick the candidate under the lock, read its file outside it: the writer
        // thread indexes and evicts under the same lock, and a multi-hundred-MB
        // file read must not hold it. The index can shift while the file is read,
        // so the touch/remove below re-finds by path and shrugs if it's gone.
        let (path, n) = {
            let state = self.entries.lock();
            let (idx, n) = state
                .entries
                .iter()
                .enumerate()
                .map(|(i, e)| (i, common_prefix(&e.tokens, prompt).min(cap)))
                .max_by_key(|&(_, n)| n)?;
            (state.entries[idx].path.clone(), n)
        };
        if n < self.align.max(2) {
            return None;
        }
        match self.read_entry(&path, prompt, cap) {
            Ok(hit) => {
                if hit.is_some() {
                    // LRU touch: survivors of eviction are the ones being used.
                    let mut state = self.entries.lock();
                    if let Some(idx) = state.entries.iter().position(|e| e.path == path) {
                        let e = state.entries.remove(idx);
                        state.entries.push(e);
                    }
                    self.loaded += 1;
                }
                hit
            }
            Err(e) => {
                note_advisory_err("kvstore load (cold prefill instead)", &e);
                // Whatever is wrong with the file will be wrong next time too.
                let mut state = self.entries.lock();
                if let Some(idx) = state.entries.iter().position(|e| e.path == path) {
                    state.entries.remove(idx);
                }
                None
            }
        }
    }

    /// Streaming read of one checkpoint: hash the whole file in 1 MiB chunks
    /// without loading it into RAM, validate the file's token list against
    /// `prompt`, read only the matched `n`-token prefix into `KvExport`, verify
    /// the trailer before constructing `SeqKv`, and build `SeqKv` at length `n`.
    fn read_entry(
        &self,
        path: &Path,
        prompt: &[i32],
        cap: usize,
    ) -> Result<Option<(SeqKv, usize)>, Error> {
        let file = std::fs::File::open(path).ctx(|| format!("open {}", path.display()))?;
        let file_len = file
            .metadata()
            .ctx(|| format!("stat {}", path.display()))?
            .len();
        if file_len < 8 {
            return Err(Error::Format(format!("{}: truncated", path.display())));
        }
        let body_len = file_len - 8;
        let mut r = HashingReader::new(BufReader::with_capacity(1 << 20, file), body_len, path);
        let mut scratch = vec![0u8; IO_SCRATCH_BYTES];
        let mut magic = [0u8; 4];
        r.read_exact_body(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::Format(format!(
                "{}: not a PGKV file",
                path.display()
            )));
        }
        let version = r.u32()?;
        if version != VERSION {
            return Err(Error::Format(format!(
                "{}: PGKV version {version}",
                path.display()
            )));
        }
        let fp = r.u64()?;
        let dt = dtype_from_tag(r.u32()?);
        let n_layers = r.u32()? as usize;
        let kv_lora = r.u32()? as usize;
        let qk_rope = r.u32()? as usize;
        let n_tokens = r.u32()? as usize;
        if fp != self.fingerprint || dt != Some(self.dtype) {
            return Err(Error::Format(format!(
                "{}: container/dtype changed under the index",
                path.display()
            )));
        }
        if n_layers != self.cfg.n_layers as usize
            || kv_lora != self.cfg.kv_lora as usize
            || qk_rope != self.cfg.qk_rope as usize
        {
            return Err(Error::Format(format!(
                "{}: dims do not match this model",
                path.display()
            )));
        }
        let tok_bytes = n_tokens
            .checked_mul(4)
            .ok_or_else(|| Error::Format("kvstore token length overflow".into()))?
            as u64;
        if tok_bytes > r.remaining {
            return Err(Error::Format(format!(
                "{}: token count exceeds checkpoint size",
                path.display()
            )));
        }
        let mut tokens = Vec::with_capacity(n_tokens);
        let chunk_toks = (scratch.len() / 4).max(1);
        let mut left = n_tokens;
        while left > 0 {
            let take = left.min(chunk_toks);
            let nbytes = take * 4;
            r.read_exact_body(&mut scratch[..nbytes])?;
            for c in scratch[..nbytes].as_chunks::<4>().0 {
                tokens.push(u32::from_le_bytes(*c) as i32);
            }
            left -= take;
        }
        // The decisive match: full token compare against the file, never the
        // index and never a hash.
        let n = common_prefix(&tokens, prompt).min(cap);
        if n == 0 {
            r.verify_trailer(&mut scratch)?;
            return Ok(None);
        }
        // GQA models store `[K, V]` rows sized by `kv_row_a()`/`kv_row_b()`
        // rather than MLA's `kv_lora`/`qk_rope` header fields, matching
        // `SeqKv::import`.
        let (row_a, row_b) = (self.cfg.kv_row_a() as usize, self.cfg.kv_row_b() as usize);
        let want_lc = n_tokens
            .checked_mul(row_a)
            .ok_or_else(|| Error::Format("kvstore lc length overflow".into()))?;
        let want_rc = n_tokens
            .checked_mul(row_b)
            .ok_or_else(|| Error::Format("kvstore rc length overflow".into()))?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let ix_width = r.u32()? as usize;
            let lc_len = usize::try_from(r.u64()?).map_err(|e| {
                Error::Format(format!("{}: lc_len exceeds usize: {e}", path.display()))
            })?;
            let rc_len = usize::try_from(r.u64()?).map_err(|e| {
                Error::Format(format!("{}: rc_len exceeds usize: {e}", path.display()))
            })?;
            let ix_len = usize::try_from(r.u64()?).map_err(|e| {
                Error::Format(format!("{}: ix_len exceeds usize: {e}", path.display()))
            })?;
            let want_ix = if ix_width == 0 {
                0
            } else {
                n_tokens
                    .checked_mul(ix_width)
                    .ok_or_else(|| Error::Format("kvstore ix length overflow".into()))?
            };
            if lc_len != want_lc || rc_len != want_rc || ix_len != want_ix {
                return Err(Error::Format(format!(
                    "{}: layer stream lengths do not match {n_tokens} rows",
                    path.display()
                )));
            }
            let lc = r.read_f32s_prefix(lc_len, n * row_a, &mut scratch)?;
            let rc = r.read_f32s_prefix(rc_len, n * row_b, &mut scratch)?;
            let ix = r.read_f32s_prefix(ix_len, n * ix_width, &mut scratch)?;
            layers.push(KvLayerExport {
                lc,
                rc,
                ix,
                ix_width,
            });
        }
        r.verify_trailer(&mut scratch)?;
        drop(scratch);
        let export = KvExport { n, layers };
        let kv = SeqKv::import(&self.cfg, self.dtype, &export)?;
        Ok(Some((kv, n)))
    }

    /// Persist `tokens`' completed KV if it clears the floor and no
    /// equal-or-longer entry already covers it. Errors are advisories: a full
    /// disk must cost the checkpoint, never the request.
    ///
    /// Asynchronous: this pays only the prefix copy (`export_prefix` borrows the
    /// live KV, so it cannot move off this thread) and hands the serialize +
    /// hash + fsync to the writer. The entry appears in the index when its file
    /// commits, not when this returns.
    pub fn save(&mut self, tokens: &[i32], kv: &SeqKv) {
        let n = save_len(tokens.len().min(kv.len()), self.trim, self.align);
        if n < KV_STORE_MIN_TOKENS {
            return;
        }
        let tokens = &tokens[..n];
        if self
            .entries
            .lock()
            .entries
            .iter()
            .any(|e| e.tokens.len() >= n && e.tokens.starts_with(tokens))
        {
            return;
        }
        // Selective promotion, after the dedup checks above so a covered
        // re-save neither writes nor counts as demand-skipped: a head that
        // has not been looked up enough times has not demonstrated it will
        // be reused, so it does not earn a disk write. Checked before the
        // `export_prefix` copy below so a skip pays no serialize work.
        // `min_demand == 0` disables the gate entirely (historical).
        if self.min_demand > 0 {
            let demand = self
                .entries
                .lock()
                .demands
                .get(&head_fp(tokens))
                .copied()
                .unwrap_or(0);
            if (demand as usize) < self.min_demand {
                self.saves_skipped_demand += 1;
                return;
            }
        }
        if self.sync_writes {
            // The historical path, kept as the A/B control arm and operator
            // fallback: everything on the calling thread, durable on return.
            let export = kv.export_prefix(n);
            let mut ring_buf = Vec::new();
            let mut scratch = Vec::with_capacity(IO_SCRATCH_BYTES);
            match Self::write_entry(&self.ctx, tokens, &export, None, &mut ring_buf, &mut scratch) {
                Ok(entry) => {
                    self.saved += 1;
                    index_committed(&self.ctx, entry, tokens);
                }
                Err(e) => note_advisory_err("kvstore save", &e),
            }
            return;
        }
        let Some(tx) = self.writer_tx.clone() else {
            return; // spawn failed at open; the advisory already fired there
        };
        // Check busy state BEFORE copying the ~350 MB prefix on the engine
        // thread: if the writer is still mid-checkpoint, drop immediately with
        // zero memcpy and zero extra in-flight checkpoint buffer.
        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.dropped_busy += 1;
            return;
        }
        let mut busy_guard = BusyGuard::new(&self.writer_busy);
        let export = kv.export_prefix(n);
        let msg = WriterMsg::Write {
            tokens: tokens.to_vec(),
            export,
        };
        match tx.try_send(msg) {
            Ok(()) => {
                // Ownership of resetting `writer_busy` transfers to `writer_loop`.
                busy_guard.disarm();
                self.saved += 1;
            }
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                self.dropped_busy += 1;
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                note_advisory_err("kvstore save", &"writer thread exited");
            }
        }
    }

    /// Block until every accepted checkpoint has committed or failed. Serving
    /// never calls this — tests do, and so does anything that wants the index
    /// to reflect all prior [`Self::save`] calls before reading it.
    pub fn flush(&self) {
        let Some(tx) = self.writer_tx.as_ref() else {
            return;
        };
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        if tx.send(WriterMsg::Sync(ack_tx)).is_ok() && ack_rx.recv().is_err() {
            note_advisory_err("kvstore flush", &"writer exited before acking");
        }
    }

    /// Emit the checkpoint frame and its FNV-1a-64 trailer. Generic over the
    /// sink so the ring path and the no-ring fallback produce byte-identical
    /// files — the on-disk format is a compatibility surface (a checkpoint
    /// written by one build must load in the other), so there is exactly one
    /// place that decides its bytes.
    fn serialize_entry<W: Write>(
        w: &mut HashingWriter<W>,
        ctx: &WriterCtx,
        tokens: &[i32],
        export: &KvExport,
        scratch: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let n = tokens.len();
        let mut header = [0u8; 4 + 4 + 8 + 4 + 16];
        header[0..4].copy_from_slice(&MAGIC);
        header[4..8].copy_from_slice(&VERSION.to_le_bytes());
        header[8..16].copy_from_slice(&ctx.fingerprint.to_le_bytes());
        header[16..20].copy_from_slice(&dtype_tag(ctx.dtype).to_le_bytes());
        header[20..24].copy_from_slice(&(ctx.cfg.n_layers as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(ctx.cfg.kv_lora as u32).to_le_bytes());
        header[28..32].copy_from_slice(&(ctx.cfg.qk_rope as u32).to_le_bytes());
        header[32..36].copy_from_slice(&(n as u32).to_le_bytes());
        w.write_all(&header)
            .ctx(|| "kvstore header".to_string())?;
        write_tokens_chunked(w, tokens, scratch).ctx(|| "kvstore tokens".to_string())?;
        for le in &export.layers {
            let mut lhdr = [0u8; 4 + 8 + 8 + 8];
            lhdr[0..4].copy_from_slice(&(le.ix_width as u32).to_le_bytes());
            lhdr[4..12].copy_from_slice(&(le.lc.len() as u64).to_le_bytes());
            lhdr[12..20].copy_from_slice(&(le.rc.len() as u64).to_le_bytes());
            lhdr[20..28].copy_from_slice(&(le.ix.len() as u64).to_le_bytes());
            w.write_all(&lhdr).ctx(|| "kvstore layer".to_string())?;
            for stream in [&le.lc, &le.rc, &le.ix] {
                write_f32_chunked(w, stream, scratch)
                    .ctx(|| "kvstore payload".to_string())?;
            }
        }
        let trailer = w.h;
        w.write_all(&trailer.to_le_bytes())
            .ctx(|| "kvstore trailer".to_string())?;
        Ok(())
    }

    fn write_entry(
        ctx: &WriterCtx,
        tokens: &[i32],
        export: &KvExport,
        reactor: Option<&mut peregrine_io::Reactor>,
        ring_buf: &mut Vec<u8>,
        scratch: &mut Vec<u8>,
    ) -> Result<IndexEntry, Error> {
        let n = tokens.len();
        let mut name_hash = FNV_OFFSET;
        for &t in tokens {
            name_hash = fnv1a64(name_hash, &t.to_le_bytes());
        }
        let name = format!("{:016x}-{name_hash:016x}-{n}.pgkv", ctx.fingerprint);
        let path = ctx.dir.join(name);
        let tmp = durable::AtomicFile::new(&path)?;
        {
            let f = tmp.file();
            match reactor {
                Some(reactor) => {
                    use std::os::unix::io::AsRawFd;
                    let mut w = HashingWriter {
                        w: RingSink::new(reactor, f.as_raw_fd(), ring_buf),
                        h: FNV_OFFSET,
                    };
                    Self::serialize_entry(&mut w, ctx, tokens, export, scratch)?;
                    w.w.finish()
                        .ctx(|| format!("sync checkpoint {}", path.display()))?;
                }
                None => {
                    let mut w = HashingWriter {
                        w: std::io::BufWriter::with_capacity(1 << 20, f),
                        h: FNV_OFFSET,
                    };
                    Self::serialize_entry(&mut w, ctx, tokens, export, scratch)?;
                    w.flush().ctx(|| "kvstore flush".to_string())?;
                    let f =
                        w.w.into_inner()
                            .map_err(|e| Error::Format(format!("kvstore buffered write: {e}")))?;
                    f.sync_all()
                        .ctx(|| format!("sync checkpoint {}", path.display()))?;
                }
            }
        }
        tmp.commit()?;
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Ok(IndexEntry {
            path,
            tokens: tokens.to_vec(),
            bytes,
        })
    }

    /// Bytes currently indexed on disk.
    pub fn resident_bytes(&self) -> u64 {
        self.entries.lock().entries.iter().map(|e| e.bytes).sum()
    }

    pub fn entry_count(&self) -> usize {
        self.entries.lock().entries.len()
    }

    /// Snapshot of the store counters for `/metrics` wiring. `hits` reuses
    /// `loaded` and `saves` reuses `saved` — the counters serving already
    /// logs — so this adds only the genuinely new ones: lookups/misses
    /// from `load_longest`, demand-gate skips from `save`, cap evictions
    /// recorded writer-side in the shared index, and post-eviction
    /// redemands.
    pub fn stats(&self) -> KvStoreStats {
        KvStoreStats {
            tokens_restored: self.tokens_restored,
            lookups: self.lookups,
            hits: self.loaded,
            misses: self.misses,
            saves: self.saved,
            saves_skipped_demand: self.saves_skipped_demand,
            evictions: self.entries.lock().evictions,
            redemands_after_eviction: self.redemands_after_eviction,
        }
    }
}

impl Drop for KvSessionStore {
    fn drop(&mut self) {
        // Closing the channel is the writer's shutdown signal; the join bounds
        // the wait to the one checkpoint possibly in flight. (A process killed
        // harder than a drop still tears nothing — files commit temp + rename.)
        self.writer_tx = None;
        if let Some(j) = self.writer_join.take() {
            if j.join().is_err() {
                note_advisory_err("kvstore writer join", &"writer thread panicked");
            }
        }
    }
}

struct BusyGuard<'a> {
    flag: &'a AtomicBool,
    armed: bool,
}

impl<'a> BusyGuard<'a> {
    fn new(flag: &'a AtomicBool) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(false, Ordering::Release);
        }
    }
}

/// The writer thread: serialize + fsync checkpoints off the engine thread, then
/// index them. One job at a time, FIFO; `writer_busy` prevents the engine
/// thread from copying a checkpoint while the writer is occupied.
/// Reuses one `Reactor`, one 8 MiB ring staging buffer, and one 256 KiB chunk
/// scratch buffer across all writes.
fn writer_loop(ctx: WriterCtx, rx: std::sync::mpsc::Receiver<WriterMsg>) {
    let mut reactor = match peregrine_io::Reactor::new(8) {
        Ok(r) => Some(r),
        Err(e) => {
            note_advisory_err(
                "io_uring unavailable for checkpoint write (using buffered write)",
                &e,
            );
            None
        }
    };
    let mut ring_buf = Vec::new();
    let mut scratch = Vec::with_capacity(IO_SCRATCH_BYTES);
    loop {
        // `recv`'s only error is `Disconnected` — the store dropped its sender,
        // which is this thread's normal shutdown signal (same shape as
        // `prefetch_worker` in peregrine-model, and spelled out so the strict
        // audit can see the error path is handled, not swallowed).
        let msg = match rx.recv() {
            Ok(msg) => msg,
            Err(std::sync::mpsc::RecvError) => break,
        };
        match msg {
            WriterMsg::Write { tokens, export } => {
                let busy_guard = BusyGuard::new(&ctx.writer_busy);
                match KvSessionStore::write_entry(
                    &ctx,
                    &tokens,
                    &export,
                    reactor.as_mut(),
                    &mut ring_buf,
                    &mut scratch,
                ) {
                    Ok(entry) => index_committed(&ctx, entry, &tokens),
                    Err(e) => note_advisory_err("kvstore save", &e),
                }
                drop(busy_guard);
            }
            WriterMsg::Sync(ack) => {
                if ack.send(()).is_err() {
                    note_advisory_err("kvstore flush ack", &"flush requester gone");
                }
            }
        }
    }
}

/// Remember a cap-evicted entry's head so a later miss for it counts as a
/// redemand. The entry's stored tokens are at hand here, so no fingerprint
/// needed storing on the entry itself (and the on-disk format is unchanged).
/// A head already tracked stays tracked once: the set is the authority, and
/// a duplicate queue entry would let a front-pop remove it from the set
/// while the duplicate still sat in the queue.
fn record_evicted_head(state: &mut IndexState, tokens: &[i32]) {
    state.evictions += 1;
    let fp = head_fp(tokens);
    if state.evicted_set.insert(fp) {
        state.evicted_heads.push_back(fp);
        while state.evicted_heads.len() > EVICTED_HEAD_MAX {
            match state.evicted_heads.pop_front() {
                Some(old) => {
                    state.evicted_set.remove(&old);
                }
                None => break,
            }
        }
    }
}

/// Post-commit index bookkeeping, writer-side: replace any same-path row (a
/// racing save of the identical prefix commits to the same filename), drop
/// entries the new one strictly covers, append, and evict LRU-first to the cap
/// — the same rules `save` applied when it was synchronous. Victim files are
/// unlinked *outside* the lock: the engine thread probes this index on its hot
/// path, and unlink latency is the disk's business, not the index's.
fn index_committed(ctx: &WriterCtx, entry: IndexEntry, tokens: &[i32]) {
    let n = tokens.len();
    let mut victims: Vec<PathBuf> = Vec::new();
    {
        let mut state = ctx.entries.lock();
        state.entries.retain(|e| e.path != entry.path);
        let mut i = 0;
        while i < state.entries.len() {
            // Superseded by a longer entry serving the same head: dedup, not
            // an eviction — nothing still wanted was lost, so neither the
            // eviction count nor the evicted-head memory learns from it.
            if state.entries[i].tokens.len() < n && tokens.starts_with(&state.entries[i].tokens) {
                victims.push(state.entries.remove(i).path);
            } else {
                i += 1;
            }
        }
        state.entries.push(entry);
        let mut total: u64 = state.entries.iter().map(|e| e.bytes).sum();
        while total > ctx.cap_bytes && state.entries.len() > 1 {
            let victim = state.entries.remove(0);
            total = total.saturating_sub(victim.bytes);
            record_evicted_head(&mut state, &victim.tokens);
            victims.push(victim.path);
        }
    }
    for path in victims {
        if let Err(e) = std::fs::remove_file(&path) {
            if e.kind() != std::io::ErrorKind::NotFound {
                note_advisory_err("kvstore evict", &e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_dir(tag: &str) -> Result<PathBuf, Error> {
        let d =
            std::env::temp_dir().join(format!("peregrine_kvstore_{}_{}", std::process::id(), tag));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        peregrine_model::testkit::build_tiny_model(&d)?;
        Ok(d)
    }

    fn store_dir(tag: &str) -> Result<PathBuf, Error> {
        let d =
            std::env::temp_dir().join(format!("peregrine_kvdir_{}_{}", std::process::id(), tag));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        Ok(d)
    }

    /// A prompt long enough to clear the 256-token save floor after trim+align.
    fn long_prompt() -> Vec<i32> {
        (0..400).map(|k| (k * 3 + 1) % 32).collect()
    }

    #[test]
    fn save_len_trims_then_aligns() {
        // ds4's canonicalization: 400 - 32 = 368, aligned down to 64 → 320.
        assert_eq!(save_len(400, 32, 64), 320);
        assert_eq!(save_len(64, 32, 64), 0, "a short session rounds to nothing");
        assert_eq!(save_len(100, 0, 1), 100, "no trim, no align = identity");
        assert_eq!(save_len(10, 32, 64), 0, "trim never underflows");
    }

    #[test]
    fn a_restart_restores_the_prefix_and_decodes_identically() -> Result<(), Error> {
        // The whole point: save from one store instance, load from a *fresh*
        // one (the restart), and the restored cache must continue decoding
        // exactly where the live one would. Bit-identical logits are the
        // decisive check, same idiom as the prefix-cache seeding test.
        let mdir = tiny_dir("roundtrip")?;
        let sdir = store_dir("roundtrip")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;

        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.save(&prompt, &live);
        store.flush(); // the write is asynchronous; the index fills on commit
        assert_eq!(store.entry_count(), 1, "one checkpoint written");
        assert_eq!(store.saved, 1);

        // The restart: a fresh store over the same directory.
        let mut fresh = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        assert_eq!(
            fresh.entry_count(),
            1,
            "the checkpoint is re-indexed after restart"
        );
        let (mut restored, n) = fresh
            .load_longest(&prompt)
            .ok_or_else(|| Error::Format("expected a disk hit".into()))?;
        assert_eq!(n, 320, "trimmed and aligned length is what was stored");
        assert_eq!(restored.len(), n);
        assert_eq!(fresh.tokens_restored, n as u64);

        // Continue both caches over the identical remaining positions.
        let mut live_cut = live.clone_prefix(n);
        let want = model.forward_prefill_seq(&prompt[n..], &mut live_cut, n)?;
        let got = model.forward_prefill_seq(&prompt[n..], &mut restored, n)?;
        assert!(
            want.iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "decode from the restored KV must be bit-identical to the live path"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn a_flipped_byte_is_skipped_not_served() -> Result<(), Error> {
        let mdir = tiny_dir("corrupt")?;
        let sdir = store_dir("corrupt")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.save(&prompt, &live);
        store.flush();

        // Flip one payload byte in the checkpoint on disk.
        let path = store.entries.lock().entries[0].path.clone();
        let mut bytes = std::fs::read(&path)?;
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x40;
        std::fs::write(&path, &bytes)?;

        let mut fresh = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        assert!(
            fresh.load_longest(&prompt).is_none(),
            "a corrupt checkpoint must be skipped so the request cold-prefills"
        );
        assert_eq!(fresh.loaded, 0);
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn another_containers_checkpoint_is_never_indexed() -> Result<(), Error> {
        let mdir = tiny_dir("fpr")?;
        let sdir = store_dir("fpr")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.save(&prompt, &live);
        store.flush();

        // "Another container": same weights, but its config.json differs — the
        // fingerprint hashes config bytes, so this is a different identity, as
        // it must be (dims drive how the KV is rebuilt).
        let mut cfg_bytes = std::fs::read(mdir.join("config.json"))?;
        cfg_bytes.push(b' ');
        std::fs::write(mdir.join("config.json"), &cfg_bytes)?;
        let other = peregrine_model::Model::load(&mdir)?;
        let fresh = KvSessionStore::open(&sdir, &other, 1 << 30, 32, 64, false)?;
        assert_eq!(
            fresh.entry_count(),
            0,
            "a foreign checkpoint must not be indexed"
        );
        assert_eq!(fresh.best_match_len(&prompt), 0);
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn replacing_a_shard_in_an_external_model_directory_changes_identity() -> Result<(), Error> {
        let root = tiny_dir("split_fingerprint")?;
        let shard_dir = root.join("external");
        let replacement_dir = root.join("replacement");
        std::fs::create_dir(&shard_dir)?;
        let shard = shard_dir.join("model.safetensors");
        std::fs::rename(root.join("model.safetensors"), &shard)?;
        std::fs::write(root.join("model_paths.json"), br#"{"paths":["external"]}"#)?;
        let first = Model::load(&root)?;
        let before = container_fingerprint(&first)?;

        peregrine_model::testkit::build_tiny_model_seeded(&replacement_dir, 8192)?;
        std::fs::rename(replacement_dir.join("model.safetensors"), &shard)?;
        let second = Model::load(&root)?;
        assert_ne!(before, container_fingerprint(&second)?);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn the_size_cap_evicts_oldest_first_and_dedup_skips_covered_saves() -> Result<(), Error> {
        let mdir = tiny_dir("evict")?;
        let sdir = store_dir("evict")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let a = long_prompt();
        let mut b = long_prompt();
        b[10] = 0; // a[10] is 31, so the two prompts diverge at position 10
        let mut kv_a = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&a, &mut kv_a, 0)?;
        let mut kv_b = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&b, &mut kv_b, 0)?;

        // Cap below two entries: saving the second evicts the first (LRU).
        let mut store = KvSessionStore::open(&sdir, &model, 1, 32, 64, false)?;
        store.save(&a, &kv_a);
        store.flush();
        assert_eq!(store.entry_count(), 1);
        store.save(&b, &kv_b);
        store.flush();
        assert_eq!(
            store.entry_count(),
            1,
            "the cap holds one entry, oldest evicted"
        );
        // The survivor is the newer entry: its stored (trimmed+aligned) 320
        // tokens all match `b`, while `a` would diverge at position 10.
        assert_eq!(
            store.best_match_len(&b),
            320,
            "the survivor is the newer entry"
        );
        assert!(
            store.best_match_len(&a) < 320,
            "the evicted entry's prompt no longer matches deeply"
        );

        // A save already covered by an equal-or-longer entry writes nothing.
        let before = store.saved;
        store.save(&b[..320], &kv_b.clone_prefix(320));
        assert_eq!(
            store.saved, before,
            "a covered prefix must dedup, not rewrite"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn writer_busy_drops_before_export_and_never_blocks() -> Result<(), Error> {
        let mdir = tiny_dir("busy")?;
        let sdir = store_dir("busy")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.writer_busy.store(true, Ordering::Release);
        store.save(&prompt, &live);
        assert_eq!(store.dropped_busy, 1);
        assert_eq!(store.saved, 0);
        assert_eq!(store.entry_count(), 0);
        store.writer_busy.store(false, Ordering::Release);
        store.save(&prompt, &live);
        store.flush();
        assert_eq!(store.saved, 1);
        assert_eq!(store.entry_count(), 1);
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn streaming_restore_handles_partial_prefix_and_corrupt_tail() -> Result<(), Error> {
        let mdir = tiny_dir("partial_stream")?;
        let sdir = store_dir("partial_stream")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.save(&prompt, &live);
        store.flush();

        // Request matches only the first 192 tokens of the 320-token entry.
        let mut short_prompt = prompt[..192].to_vec();
        short_prompt.extend(std::iter::repeat_n(0, 16));
        let mut fresh = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        let (mut restored, n) = fresh
            .load_longest(&short_prompt)
            .ok_or_else(|| Error::Format("expected partial disk hit".into()))?;
        assert_eq!(n, 192);
        assert_eq!(restored.len(), 192);
        let mut live_cut = live.clone_prefix(192);
        let want = model.forward_prefill_seq(&short_prompt[192..], &mut live_cut, 192)?;
        let got = model.forward_prefill_seq(&short_prompt[192..], &mut restored, 192)?;
        assert!(
            want.iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "partial streaming restore must match live prefix bit-identically"
        );

        // Flip a byte in the discarded tail (just before the 8-byte trailer):
        // streaming restore must still hash through EOF and reject the file.
        let path = store.entries.lock().entries[0].path.clone();
        let mut bytes = std::fs::read(&path)?;
        let tail_idx = bytes.len() - 12;
        bytes[tail_idx] ^= 0x01;
        std::fs::write(&path, &bytes)?;
        let mut fresh2 = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        assert!(
            fresh2.load_longest(&short_prompt).is_none(),
            "corruption in the skipped tail must still fail trailer verification"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn chunked_f32_write_matches_little_endian_reference() -> Result<(), Error> {
        let vals: Vec<f32> = (0..(IO_SCRATCH_BYTES / 4 + 17))
            .map(|i| i as f32 * 0.25 - 10.0)
            .collect();
        let mut got = Vec::new();
        let mut scratch = Vec::new();
        write_f32_chunked(&mut got, &vals, &mut scratch)?;
        let mut want = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            want.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn sync_mode_commits_on_the_calling_thread_and_interoperates() -> Result<(), Error> {
        // COLI_KV_STORE_SYNC: the historical write path, kept as the A/B
        // control arm. Durable and indexed on return, no writer thread, and a
        // checkpoint it writes is indistinguishable to an async-mode store.
        let mdir = tiny_dir("syncmode")?;
        let sdir = store_dir("syncmode")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, true)?;
        assert!(
            store.writer_join.is_none(),
            "sync mode must not spawn a writer"
        );
        store.save(&prompt, &live);
        // Deliberately no flush: sync mode's contract is durable-on-return.
        assert_eq!(store.entry_count(), 1);
        assert_eq!(store.saved, 1);
        let mut fresh = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        assert!(
            fresh.load_longest(&prompt).is_some(),
            "an async-mode store must read a sync-mode checkpoint (same format, same index rules)"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn busy_guard_resets_flag_on_unwind_and_respects_disarm() -> Result<(), Error> {
        let busy = AtomicBool::new(true);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = BusyGuard::new(&busy);
            assert!(guard.armed);
            std::panic::resume_unwind(Box::new("simulated export unwind"));
        }));
        assert!(unwound.is_err(), "expected unwind to propagate to catch");
        assert!(
            !busy.load(Ordering::Acquire),
            "BusyGuard must clear writer_busy if producer export panics"
        );

        busy.store(true, Ordering::Release);
        {
            let mut guard = BusyGuard::new(&busy);
            guard.disarm();
        }
        assert!(
            busy.load(Ordering::Acquire),
            "disarmed BusyGuard must transfer reset responsibility to writer_loop"
        );

        let mdir = tiny_dir("busy_disconnect")?;
        let sdir = store_dir("busy_disconnect")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        let (dead_tx, dead_rx) = std::sync::mpsc::sync_channel(1);
        drop(dead_rx);
        store.writer_tx = Some(dead_tx);
        store.save(&prompt, &live);
        assert!(
            !store.writer_busy.load(Ordering::Acquire),
            "writer_busy must clear when try_send hits Disconnected"
        );
        assert_eq!(store.saved, 0);
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn min_demand_gate_skips_until_the_head_is_demanded_twice() -> Result<(), Error> {
        // Selective promotion: with MIN_DEMAND=2 a long prefix looked up
        // only once earns no disk write; a second lookup demand admits it.
        // The first demand here is a `best_match_len` probe (demand counts
        // lookup calls, probe included), the second a `load_longest`.
        let mdir = tiny_dir("mindemand")?;
        let sdir = store_dir("mindemand")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;
        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        store.min_demand = 2;
        assert_eq!(
            store.best_match_len(&prompt),
            0,
            "an empty store matches nothing"
        );
        store.save(&prompt, &live);
        store.flush();
        assert_eq!(
            store.entry_count(),
            0,
            "one lookup demand does not earn a write"
        );
        assert_eq!(store.stats().saves_skipped_demand, 1);
        assert_eq!(store.saved, 0);

        assert!(
            store.load_longest(&prompt).is_none(),
            "still nothing stored to restore"
        );
        store.save(&prompt, &live);
        store.flush();
        assert_eq!(
            store.entry_count(),
            1,
            "the second demand admits the prefix"
        );
        assert_eq!(store.stats().saves, 1);
        assert_eq!(
            store.stats().saves_skipped_demand,
            1,
            "the admitted save is not a skip"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn dtype_tag_round_trips_including_f8_and_q8() {
        for dt in [KvDtype::F32, KvDtype::F16, KvDtype::F8, KvDtype::Q8] {
            assert_eq!(dtype_from_tag(dtype_tag(dt)), Some(dt));
        }
    }

    #[test]
    fn max_load_tokens_truncates_the_restored_prefix() -> Result<(), Error> {
        // Budgeted restore: a 512-token stored prefix handed back under a
        // 300-token load budget comes back as exactly 300, the returned
        // count and the cache view in agreement (the caller re-prefills
        // the tail through the normal path).
        let mdir = tiny_dir("maxload")?;
        let sdir = store_dir("maxload")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt: Vec<i32> = (0..512).map(|k| (k * 3 + 1) % 32).collect();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;

        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 0, 1, false)?;
        store.save(&prompt, &live);
        store.flush();
        assert_eq!(store.entry_count(), 1, "the 512-token prefix was stored");

        // Extend the prompt so the `len - 1` restore cap does not itself
        // trim the stored 512 before the budget gets to it.
        let mut extended = prompt.clone();
        extended.extend_from_slice(&[7, 8, 9, 10, 11, 12, 13, 14]);
        store.max_load_tokens = 300;
        let (kv, n) = store
            .load_longest(&extended)
            .ok_or_else(|| Error::Format("expected a disk hit".into()))?;
        assert_eq!(n, 300);
        assert_eq!(kv.len(), 300);
        assert_eq!(
            store.tokens_restored, 300,
            "restored counts the truncated hand-back, not the stored length"
        );
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn stats_count_lookups_hits_misses_and_saves() -> Result<(), Error> {
        let mdir = tiny_dir("stats")?;
        let sdir = store_dir("stats")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let prompt = long_prompt();
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&prompt, &mut live, 0)?;

        let mut store = KvSessionStore::open(&sdir, &model, 1 << 30, 32, 64, false)?;
        assert!(
            store.load_longest(&prompt).is_none(),
            "nothing stored yet: a miss"
        );
        let st = store.stats();
        assert_eq!((st.lookups, st.hits, st.misses, st.saves), (1, 0, 1, 0));

        store.save(&prompt, &live);
        store.flush();
        let (kv, n) = store
            .load_longest(&prompt)
            .ok_or_else(|| Error::Format("expected a disk hit".into()))?;
        assert_eq!(kv.len(), n);

        // A prompt sharing no opening token with the stored entry misses.
        let other: Vec<i32> = (0..400).map(|_| 31).collect();
        assert!(store.load_longest(&other).is_none());
        let st = store.stats();
        assert_eq!((st.lookups, st.hits, st.misses, st.saves), (3, 1, 2, 1));
        assert_eq!(st.saves_skipped_demand, 0);
        assert_eq!(st.evictions, 0);
        assert_eq!(st.redemands_after_eviction, 0);
        assert_eq!(store.tokens_restored, n as u64);
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }

    #[test]
    fn an_evicted_head_redemands_only_on_a_later_miss() -> Result<(), Error> {
        // Cap-eviction memory: after `b` evicts `a`, looking `a` up again is
        // a miss that redemands the evicted head; a never-seen prompt's miss
        // (and a hit on the survivor) is not a redemand.
        let mdir = tiny_dir("redemand")?;
        let sdir = store_dir("redemand")?;
        let model = peregrine_model::Model::load(&mdir)?;
        let a = long_prompt();
        let mut b = long_prompt();
        b[10] = 0; // a[10] is 31, so the two prompts diverge at position 10
        let mut kv_a = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&a, &mut kv_a, 0)?;
        let mut kv_b = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(&b, &mut kv_b, 0)?;

        // Cap below two entries: saving the second evicts the first (LRU).
        let mut store = KvSessionStore::open(&sdir, &model, 1, 32, 64, false)?;
        store.save(&a, &kv_a);
        store.flush();
        store.save(&b, &kv_b);
        store.flush();
        assert_eq!(store.entry_count(), 1, "saving b evicted a");
        assert_eq!(store.stats().evictions, 1);

        assert!(
            store.load_longest(&a).is_none(),
            "a diverges from the survivor at token 10: a miss"
        );
        let st = store.stats();
        assert_eq!(st.misses, 1);
        assert_eq!(st.redemands_after_eviction, 1);

        let unseen: Vec<i32> = (0..400).map(|_| 31).collect();
        assert!(store.load_longest(&unseen).is_none());
        let st = store.stats();
        assert_eq!(st.misses, 2);
        assert_eq!(
            st.redemands_after_eviction, 1,
            "a never-seen prompt is not a redemand"
        );

        assert!(store.load_longest(&b).is_some(), "the survivor still hits");
        let st = store.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.redemands_after_eviction, 1, "a hit is not a redemand");
        std::fs::remove_dir_all(&mdir)?;
        std::fs::remove_dir_all(&sdir)?;
        Ok(())
    }
}
