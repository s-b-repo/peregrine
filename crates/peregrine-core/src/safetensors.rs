//! On-demand safetensors indexing and reading — the Rust port of `c/st.h`.
//!
//! Like the C engine this uses positioned reads (`pread`) rather than mmap, so
//! tensor pages do not stay resident in the process (the RSS fix). O_DIRECT
//! twin fds and `fadvise(DONTNEED)` streaming belong to the M2 I/O lane
//! (`peregrine-io`); this crate is the index plus straightforward converting reads.

use crate::compress::{decode, decode_into, Compression};
use crate::dtype::{bf16_to_f32, f16_to_f32, Dtype};
use crate::{Context, Error};
use parking_lot::Mutex;
use peregrine_io::{Bytes, Reactor};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Cap on the safetensors header size — real headers are KB..a few MB. A crafted
/// file declaring a huge `hlen` would force a giant allocation before any read.
const ST_MAX_HEADER: u64 = 512 << 20;

/// One tensor's location within a shard file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub file_idx: usize,
    /// absolute byte offset of the data within the file
    pub off: u64,
    /// On-disk byte length. Equals the logical tensor size for uncompressed
    /// entries; equals the compressed payload size when [`Self::compression`]
    /// is [`Compression::Zstd`].
    pub nbytes: i64,
    pub dtype: Dtype,
    pub numel: i64,
    pub shape: Vec<i64>,
    /// Compression scheme applied to the on-disk payload. `None` = raw bytes
    /// (the historical format); `Zstd` = decompress via [`crate::compress::decode`].
    pub compression: Compression,
    /// Original (post-decompression) size, in bytes. Equals `nbytes` for
    /// uncompressed entries.
    pub uncompressed_nbytes: i64,
    /// On-disk byte-layout tag + its `gs_bytes` parameter. `None` = the
    /// kernels' native row-major layout; `Some(("kblock", gs))` = group-block
    /// transposed, auto-converted back to native by `read_raw`.
    pub layout: Option<(String, usize)>,
}

/// The stack layer and tensor suffix encoded in a native checkpoint name.
/// Callers use the configured layer count to keep off-stack heads separate.
pub fn layer_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("model.language_model.layers."))?;
    let (layer, suffix) = rest.split_once('.')?;
    Some((layer.parse().ok()?, suffix))
}

/// Completed on-disk ranges keyed by shard index and absolute offset.
pub type TensorRanges = BTreeMap<(usize, u64), Bytes>;

/// Index over all `*.safetensors` shards in a model directory.
/// Device-ordinal mapping for a set of shard paths (Track A Seam 1) — pure so
/// the policy is unit-testable without env mutation or multiple real devices.
///
/// `devs[i]` is `st_dev` of `paths[i]`. `overrides` is `COLI_IO_DEVICE_MAP`:
/// comma-separated `path-prefix=ordinal` rules, longest matching prefix wins,
/// malformed entries ignored. Overridden paths keep their given ordinals
/// **verbatim** (a test dictates grouping, so renumbering would defeat it);
/// unmatched paths get dense first-seen `st_dev` ordinals numbered after the
/// highest override. Without overrides: dense first-seen order from 0. The
/// second return is `max ordinal + 1` — the sizing bound, which may exceed the
/// number of *used* ordinals under a sparse override.
fn path_prefix_matches(path: &str, prefix: &str) -> bool {
    let pre = prefix.trim_end_matches('/');
    if pre.is_empty() {
        return path.starts_with('/');
    }
    path == pre || path.strip_prefix(pre).is_some_and(|rest| rest.starts_with('/'))
}

fn device_map(paths: &[PathBuf], devs: &[u64], overrides: Option<&str>) -> (Vec<u8>, usize) {
    let rules: Vec<(&str, u8)> = match overrides {
        None => Vec::new(),
        Some(s) => s
            .split(',')
            .filter_map(|e| {
                let (p, o) = e.split_once('=')?;
                let p = p.trim();
                let o = o.trim().parse::<u8>().ok()?;
                if p.is_empty() {
                    None
                } else {
                    Some((p, o))
                }
            })
            .collect(),
    };
    let base = rules
        .iter()
        .map(|&(_, o)| o as usize + 1)
        .max()
        .unwrap_or(0);
    let mut seen: Vec<u64> = Vec::new();
    let mut out = Vec::with_capacity(paths.len());
    for (p, &d) in paths.iter().zip(devs) {
        let p_str = p.to_string_lossy();
        let hit = rules
            .iter()
            .filter(|(pre, _)| path_prefix_matches(&p_str, pre))
            .max_by_key(|(pre, _)| pre.len())
            .map(|&(_, o)| o);
        let ord = match hit {
            Some(o) => o,
            None => {
                let idx = match seen.iter().position(|&x| x == d) {
                    Some(i) => i,
                    None => {
                        seen.push(d);
                        seen.len() - 1
                    }
                };
                (base + idx).min(u8::MAX as usize) as u8
            }
        };
        out.push(ord);
    }
    let n = out.iter().map(|&o| o as usize + 1).max().unwrap_or(1);
    (out, n)
}

pub struct SafeTensors {
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    files: Vec<File>,
    /// O_DIRECT twin of `files[i]` for bulk expert streaming (bypasses the page
    /// cache). Populated eagerly only when `COLI_DIRECT` or `COLI_DIRECT_LOAD`
    /// is enabled; otherwise opened lazily on the first `region_direct()` call.
    direct_files: Vec<OnceLock<Option<File>>>,
    paths: Vec<PathBuf>,
    /// `devices[i]` = device ordinal of `files[i]`/`paths[i]` (see
    /// [`Self::device_of`]); computed once at open by [`device_map`].
    devices: Vec<u8>,
    /// `max ordinal + 1` — see [`Self::n_devices`].
    n_devices: usize,
    /// The io_uring lane every read goes through (interior mutability keeps the
    /// read methods `&self`). Serialized: one positioned read at a time.
    ///
    /// `None` on a host with no io_uring — an older kernel, `io_uring_disabled`,
    /// or a seccomp-restricted container. Loading is a small number of large
    /// positioned reads, so `pread` is an exact substitute here; it is the
    /// streaming lane that cares which engine it gets.
    reactor: Option<Mutex<Reactor>>,
}

impl SafeTensors {
    /// Read exactly `buf.len()` bytes at `off` from shard `file_idx` through the
    /// io_uring reactor. The single choke point for every disk read here.
    fn read_at(&self, file_idx: usize, off: u64, buf: &mut [u8]) -> Result<(), Error> {
        // O_DIRECT trunk load (`COLI_DIRECT_LOAD=1`), when this shard has a
        // working direct fd.
        //
        // This is the consumer `region_direct`'s doc has named since it was
        // written — "the block alignment O_DIRECT requires is applied by the
        // reader (`Reactor::read_direct_many`)" — while `read_direct_many` had
        // no caller outside its own test. The streaming lane uses the *other*
        // direct entry point (`read_direct_aligned`, which returns owned aligned
        // buffers); this one copies into a caller's buffer, which is exactly the
        // shape a loader reading into `out` needs, and is why the two exist.
        //
        // Worth having because the trunk is read **once**. Every byte of it that
        // lands in the page cache afterwards is a byte the warm expert cache
        // cannot use, on a box where that cache is the thing under pressure —
        // which is the problem `COLI_FADVISE_DROP` attacks after the fact and
        // O_DIRECT avoids entirely. Off by default: it is the model-load path,
        // and a fallback that silently produced different bytes would be the
        // worst possible failure, so the gate is explicit and the fallback is a
        // plain retry on the buffered fd.
        if direct_load_enabled() {
            if let Some(dfd) = self.direct_file_at(file_idx) {
                // O_DIRECT alignment is applied by `read_direct_many`, so this
                // path exists only when a ring does.
                if let Some(reactor) = self.reactor.as_ref() {
                    let mut req = [peregrine_io::ReadReq {
                        fd: dfd.as_raw_fd(),
                        offset: off,
                        buf,
                        tag: 0,
                    }];
                    let outcome = reactor.lock().read_direct_many(&mut req);
                    match outcome {
                        Ok(res) if res.first().copied().unwrap_or(-1) >= 0 => return Ok(()),
                        // Any direct failure falls through to the buffered path
                        // below, which reads the same bytes from the same offsets.
                        Ok(_) => peregrine_io::note_advisory_err(
                            "O_DIRECT trunk read returned an error code (using buffered)",
                            &"short or failed direct read",
                        ),
                        Err(e) => peregrine_io::note_advisory_err(
                            "O_DIRECT trunk read (using buffered)",
                            &e,
                        ),
                    }
                }
            }
        }
        // Buffered positioned reads (`pread`) are lock-free and parallel across
        // caller threads without taking the reactor mutex or bouncing through io-wq.
        std::os::unix::fs::FileExt::read_exact_at(&self.files[file_idx], buf, off)
            .ctx(|| format!("{}: pread @ {off}", self.paths[file_idx].display()))
    }

    fn direct_file_at(&self, file_idx: usize) -> Option<&File> {
        let slot = self.direct_files.get(file_idx)?;
        let path = self.paths.get(file_idx)?;
        slot.get_or_init(|| open_direct(path)).as_ref()
    }

    pub(crate) fn file_at(&self, file_idx: usize) -> Option<&File> {
        self.files.get(file_idx)
    }
}

fn direct_requested() -> bool {
    direct_load_enabled()
        || matches!(
            std::env::var("COLI_DIRECT").as_deref(),
            Ok("1") | Ok("true")
        )
}

/// Whether the trunk load reads through O_DIRECT (`COLI_DIRECT_LOAD=1`).
///
/// Separate from `COLI_DIRECT`, which selects the *streaming expert* lane. They
/// are different reads with different economics: experts are re-read constantly
/// and want the page cache bypassed to stop evicting the warm cache; the trunk
/// is read once at load and wants the same thing for a different reason. Fusing
/// them under one variable would make it impossible to A/B either.
fn direct_load_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("COLI_DIRECT_LOAD").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

impl SafeTensors {
    /// Index every `model*.safetensors` shard in `dir` — plus, when the dir
    /// carries a `model_paths.json` (`{"paths": ["/mnt/fast/model-part", ...]}`),
    /// every shard in each listed directory. This is how a model split across
    /// several drives is served without a symlink farm: the primary dir holds
    /// the sidecars and the paths file, each drive holds its own folder of
    /// shards, and relative entries resolve against the primary dir.
    ///
    /// Shards sort by **file name**, not full path (matching the C engine's
    /// ordering so fused-expert offsets line up across shards — and so the
    /// order is independent of which drive a shard lives on). A file name
    /// appearing in two directories is a hard error: silently preferring one
    /// copy would make the load depend on listing order.
    pub fn open(dir: &Path) -> Result<SafeTensors, Error> {
        Self::open_dir_with_mode(dir, header_cache_mode_from_env())
    }

    /// Open a model directory with explicit `.pghdr` binary header sidecar
    /// caching. When `write` is `false`, valid matching sidecars are used
    /// read-only and the model directory is never mutated; when `write` is
    /// `true`, missing or stale sidecars are atomically written after JSON
    /// parsing (write failures are advisory and never fail model load).
    pub fn open_with_header_cache(dir: &Path, write: bool) -> Result<SafeTensors, Error> {
        let mode = if write {
            HeaderCacheMode::ReadWrite
        } else {
            HeaderCacheMode::ReadOnly
        };
        Self::open_dir_with_mode(dir, mode)
    }

    fn open_dir_with_mode(dir: &Path, hdr_mode: HeaderCacheMode) -> Result<SafeTensors, Error> {
        let mut roots: Vec<PathBuf> = vec![dir.to_path_buf()];
        let paths_file = dir.join("model_paths.json");
        if paths_file.exists() {
            // Before `self.reactor` exists, so this uses the per-call ring
            // inside `read_file` rather than the loader's own.
            let bytes =
                peregrine_io::read_file(&paths_file).ctx(|| paths_file.display().to_string())?;
            let v: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|e| Error::Format(format!("{}: {e}", paths_file.display())))?;
            let arr = v.get("paths").and_then(|p| p.as_array()).ok_or_else(|| {
                Error::Format(format!(
                    "{}: expected {{\"paths\": [\"/dir\", ...]}}",
                    paths_file.display()
                ))
            })?;
            for p in arr {
                let s = p.as_str().ok_or_else(|| {
                    Error::Format(format!(
                        "{}: non-string entry in paths",
                        paths_file.display()
                    ))
                })?;
                let extra = if Path::new(s).is_absolute() {
                    PathBuf::from(s)
                } else {
                    dir.join(s)
                };
                if !extra.is_dir() {
                    return Err(Error::Format(format!(
                        "{}: {} is not a directory (drive not mounted?)",
                        paths_file.display(),
                        extra.display()
                    )));
                }
                roots.push(extra);
            }
        }
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        for root in &roots {
            for entry in std::fs::read_dir(root).ctx(|| root.display().to_string())? {
                // a failed directory entry is surfaced, not silently dropped
                let path = entry.ctx(|| root.display().to_string())?.path();
                if path.extension().is_some_and(|x| x == "safetensors") {
                    shard_paths.push(path);
                }
            }
        }
        shard_paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        for w in shard_paths.windows(2) {
            if w[0].file_name() == w[1].file_name() {
                return Err(Error::Format(format!(
                    "the same shard exists in two model directories ({} and {}) — \
                     refusing to guess which copy to serve",
                    w[0].display(),
                    w[1].display()
                )));
            }
        }
        if shard_paths.is_empty() {
            return Err(Error::Format(format!(
                "no .safetensors shards in {}",
                dir.display()
            )));
        }
        Self::index_shards_inner(shard_paths, true, hdr_mode)
    }

    /// Index one safetensors **file** as a one-shard store.
    ///
    /// A modular store's parts are one per file (`base/layer-003.safetensors`,
    /// `experts/coding/rust/layer-001.safetensors`), not a directory of them,
    /// so a caller that has already resolved which files it needs opens each
    /// one directly instead of re-scanning a directory and guessing. Same
    /// index, same reads, same O_DIRECT twin — just one file.
    pub fn open_single(path: &Path) -> Result<SafeTensors, Error> {
        let metadata = std::fs::metadata(path).ctx(|| path.display().to_string())?;
        if !metadata.is_file() {
            return Err(Error::Format(format!(
                "{}: not a safetensors file",
                path.display()
            )));
        }
        Self::index_shards_inner(vec![path.to_path_buf()], true, header_cache_mode_from_env())
    }

    /// Open one safetensors file without allocating a per-file `Reactor` or
    /// probing `O_DIRECT` (used by `ModuleStore`, which shares one reactor).
    pub(crate) fn open_single_no_reactor(path: &Path) -> Result<SafeTensors, Error> {
        let metadata = std::fs::metadata(path).ctx(|| path.display().to_string())?;
        if !metadata.is_file() {
            return Err(Error::Format(format!(
                "{}: not a safetensors file",
                path.display()
            )));
        }
        Self::index_shards_inner(
            vec![path.to_path_buf()],
            false,
            header_cache_mode_from_env(),
        )
    }

    /// Read several tensors — named `(shard index, tensor name)` pairs —
    /// across every shard of this index in one batch, returning each tensor's
    /// f32 values in request order.
    ///
    /// This is the multi-layer, multi-drive read. Every requested range is
    /// issued through one submission (the io_uring lane's `read_many`, which
    /// io-wq executes in parallel across the drives the shards live on), or
    /// — on a host without a ring — through a scope of threads driving
    /// positioned `pread`s. The bytes each caller receives are bit-identical
    /// to reading the same tensors one at a time through [`Self::read_f32`];
    /// the certificate `parallel_reads_match_the_serial_reader` pins that,
    /// because a fast path that returns different numbers is not a fast path.
    ///
    /// A read that fails fails the whole request: a half-read model is worse
    /// than no model. Compressed and quantized (U8) tensors are refused by
    /// name — a batch exists to move bytes, not to re-decode them, and the
    /// caller's fallback is the whole-tensor path that does.
    pub fn read_many_f32(
        &self,
        requests: &[(usize, &str)],
        threads: usize,
    ) -> Result<Vec<Vec<f32>>, Error> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // Resolve first: an unknown shard or tensor is an error before any
        // byte is read, so a caller that typo'd a name never pays for a disk
        // round trip to find out.
        let mut infos: Vec<&TensorInfo> = Vec::with_capacity(requests.len());
        for (shard, name) in requests {
            let info = self.tensor_by_shard(*shard, name).ok_or_else(|| {
                Error::Format(format!(
                    "missing tensor: {name} (shard {shard} of {})",
                    self.paths.len()
                ))
            })?;
            if info.dtype == Dtype::U8 {
                return Err(Error::Format(format!(
                    "read_many_f32 on quantized (U8) tensor '{name}' — use read_f32"
                )));
            }
            if info.dtype == Dtype::I64 {
                return Err(Error::Format(format!(
                    "read_many_f32 on I64 tensor '{name}' — use read_i64"
                )));
            }
            if !matches!(info.compression, Compression::None) {
                return Err(Error::Format(format!(
                    "read_many_f32 '{name}': tensor is compressed — use read_f32 (whole-tensor decompress)"
                )));
            }
            infos.push(info);
        }

        // One landing buffer per request, in request order, and the disjoint
        // mutable slices the batched readers need.
        let mut buffers: Vec<Vec<u8>> = infos
            .iter()
            .map(|info| vec![0u8; info.nbytes as usize])
            .collect();
        let results = {
            let mut reqs: Vec<peregrine_io::ReadReq<'_>> = Vec::with_capacity(infos.len());
            let mut rest: &mut [Vec<u8>] = &mut buffers[..];
            for (slot, info) in infos.iter().enumerate() {
                let (head, tail) = rest.split_at_mut(1);
                let buffer = &mut head[0][..];
                let fd = self
                    .files
                    .get(info.file_idx)
                    .ok_or_else(|| {
                        Error::Format(format!(
                            "tensor '{}' names shard {} of {}",
                            info.name,
                            info.file_idx,
                            self.files.len()
                        ))
                    })?
                    .as_raw_fd();
                reqs.push(peregrine_io::ReadReq {
                    fd,
                    offset: info.off,
                    buf: buffer,
                    tag: slot as u64,
                });
                rest = tail;
            }
            match self.reactor.as_ref() {
                // One submit, many SQEs: io-wq runs them across the devices
                // the shards live on, so a composition spanning several
                // drives is one enter() rather than N serial reads.
                Some(reactor) => {
                    let mut reactor = reactor.lock();
                    reactor
                        .read_many(&mut reqs)
                        .ctx(|| "batched io_uring read".to_string())?
                }
                // No ring: real threads, one positioned pread each. The
                // kernel parallelises across drives exactly as it does for
                // the ring, and this is the same bytes from the same offsets.
                None => peregrine_io::pread_many_threaded(&mut reqs, threads.max(1)),
            }
        };
        for (slot, info) in infos.iter().enumerate() {
            let got = results.get(slot).copied().unwrap_or(-1);
            let want = info.nbytes;
            if got < 0 || got as i64 != want {
                return Err(Error::Format(format!(
                    "batched read of '{}' returned {got} of {want} bytes",
                    info.name
                )));
            }
        }

        let mut out: Vec<Vec<f32>> = Vec::with_capacity(infos.len());
        for (slot, info) in infos.iter().enumerate() {
            let mut values = vec![0.0f32; info.numel as usize];
            convert_f32(info.dtype, &buffers[slot], &mut values)?;
            out.push(values);
        }
        Ok(out)
    }

    /// A tensor by `(shard index, name)` — the [`Self::read_many_f32`]
    /// addressing form. `None` when the shard is out of range or does not
    /// hold the tensor.
    pub fn tensor_by_shard(&self, shard: usize, name: &str) -> Option<&TensorInfo> {
        if shard >= self.paths.len() {
            return None;
        }
        self.index
            .get(name)
            .map(|&i| &self.tensors[i])
            .filter(|info| info.file_idx == shard)
    }

    /// Index an already-resolved set of shard files: open each, read its
    /// header (or validated `.pghdr` sidecar when enabled), and build the
    /// merged tensor index. Shared by [`Self::open`],
    /// [`Self::open_with_header_cache`], and [`Self::open_single`].
    fn index_shards_inner(
        shard_paths: Vec<PathBuf>,
        with_reactor: bool,
        hdr_mode: HeaderCacheMode,
    ) -> Result<SafeTensors, Error> {
        let eager_direct = with_reactor && direct_requested();
        let mut reactor = if with_reactor {
            match Reactor::new(256) {
                Ok(mut r) => {
                    if direct_load_enabled() {
                        r.configure_slab(16 * 1024 * 1024, 2);
                    }
                    Some(r)
                }
                Err(e) => {
                    peregrine_io::note_advisory_err("io_uring reactor init (loading via pread)", &e);
                    None
                }
            }
        } else {
            None
        };

        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut files: Vec<File> = Vec::with_capacity(shard_paths.len());
        let mut direct_files: Vec<OnceLock<Option<File>>> = Vec::with_capacity(shard_paths.len());
        let mut shard_devs: Vec<u64> = Vec::with_capacity(shard_paths.len());

        for (file_idx, path) in shard_paths.iter().enumerate() {
            let f = File::open(path).ctx(|| path.display().to_string())?;
            let direct_slot = OnceLock::new();
            if eager_direct {
                let opened = open_direct(path);
                if direct_slot.set(opened).is_err() {
                    peregrine_io::note_advisory_err("direct_slot set", &"already initialized");
                }
            }
            let meta = f.metadata().ctx(|| path.display().to_string())?;
            // Which physical device this shard lives on (st_dev of the opened
            // fd), for the io lane's device-aware scheduling. Taken from the
            // same `metadata` call the size check already needed.
            shard_devs.push(std::os::unix::fs::MetadataExt::dev(&meta));
            let fsz = meta.len();
            let read =
                |reactor: Option<&mut Reactor>, off: u64, buf: &mut [u8]| -> Result<(), Error> {
                    match reactor {
                        Some(r) => r
                            .read_exact(f.as_raw_fd(), off, buf)
                            .ctx(|| format!("{}: io_uring read @ {off}", path.display())),
                        // A header read is one small positioned read; `pread` is the
                        // exact same bytes from the same offset.
                        None => std::os::unix::fs::FileExt::read_exact_at(&f, buf, off)
                            .ctx(|| format!("{}: pread @ {off}", path.display())),
                    }
                };

            // Check the size before reading: an 8-byte read against a shorter
            // file surfaces an opaque io_uring short-read error instead of
            // "this is not a safetensors file".
            if fsz < 8 {
                return Err(Error::Format(format!(
                    "{}: too small to be a safetensors file ({fsz} bytes)",
                    path.display()
                )));
            }
            let mut lenbuf = [0u8; 8];
            read(reactor.as_mut(), 0, &mut lenbuf)?;
            let hlen = u64::from_le_bytes(lenbuf);
            if hlen > fsz - 8 || hlen > ST_MAX_HEADER {
                return Err(Error::Format(format!(
                    "{}: bad safetensors header length {hlen} (file {fsz} bytes)",
                    path.display()
                )));
            }
            let data_start: u64 = 8 + hlen;
            let stamp = shard_stamp(&meta, hlen);
            let cached = match (hdr_mode, stamp) {
                (HeaderCacheMode::ReadOnly | HeaderCacheMode::ReadWrite, Some(st)) => {
                    try_read_header_sidecar(path, st, file_idx)
                }
                _ => None,
            };

            let shard_tensors = match cached {
                Some(entries) => entries,
                None => {
                    let mut hdr = vec![0u8; hlen as usize];
                    read(reactor.as_mut(), 8, &mut hdr)?;
                    let parsed = parse_json_shard_header(path, file_idx, fsz, data_start, &hdr)?;
                    if hdr_mode == HeaderCacheMode::ReadWrite {
                        if let Some(st) = stamp {
                            if let Err(e) = encode_header_sidecar(st, &parsed).and_then(|bytes| {
                                let sidecar = header_sidecar_path(path);
                                crate::durable::write_atomic(&sidecar, &bytes)
                            }) {
                                peregrine_io::note_advisory_err(
                                    "write safetensors header sidecar",
                                    &e,
                                );
                            }
                        }
                    }
                    parsed
                }
            };

            for tensor in shard_tensors {
                let idx = tensors.len();
                let name = tensor.name.clone();
                tensors.push(tensor);
                if index.insert(name.clone(), idx).is_some() {
                    // Two shards claiming the same tensor (e.g. a directory
                    // holding both a full and a sharded copy) would resolve half
                    // the model to the wrong file.
                    return Err(Error::Format(format!(
                        "{}: tensor '{name}' appears in more than one shard",
                        path.display()
                    )));
                }
            }
            files.push(f);
            direct_files.push(direct_slot);
        }
        // Device ordinals for the io lane's device-aware scheduling (Track A).
        // The env override is read here, once per open — per-call, not through
        // a OnceLock latch, so a test can exercise the mapping and the flip
        // costs one getenv per model load.
        let map_env = match std::env::var("COLI_IO_DEVICE_MAP") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => {
                peregrine_io::note_advisory_err("COLI_IO_DEVICE_MAP read", &e);
                None
            }
        };
        let (devices, n_devices) = device_map(&shard_paths, &shard_devs, map_env.as_deref());
        Ok(SafeTensors {
            tensors,
            index,
            files,
            direct_files,
            paths: shard_paths,
            devices,
            n_devices,
            reactor: reactor.map(Mutex::new),
        })
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Device ordinal of shard `file_idx` — an opaque group key for io-lane
    /// scheduling (Track A): reads against the same ordinal contend on the
    /// same physical device. Derived once at open from the opened fd's
    /// `st_dev`, or dictated by `COLI_IO_DEVICE_MAP` (comma-separated
    /// `path-prefix=ordinal`, longest prefix wins) so a test can group shards
    /// without owning multiple real devices. Stable for the process lifetime.
    ///
    /// Ordinals are **not guaranteed dense** under an override — treat the
    /// value as a key, size per-device structures from [`Self::n_devices`],
    /// and never take a populated `0..n` range as given. Out of range → `0`,
    /// so the accessor is infallible (a wrong index degrades scheduling, never
    /// correctness — the bytes still come from whatever fd the region names).
    pub fn device_of(&self, file_idx: usize) -> u8 {
        self.devices.get(file_idx).copied().unwrap_or(0)
    }

    /// `max ordinal + 1` — the sizing bound for per-device structures. Slots
    /// below the bound may be unused when `COLI_IO_DEVICE_MAP` dictates sparse
    /// ordinals.
    pub fn n_devices(&self) -> usize {
        self.n_devices
    }

    /// The fd → device table for io-lane consumers whose plans carry
    /// `RawFd`-bearing regions rather than file indices (Track A Seam 2).
    /// Covers **every** open fd: the buffered shard files *and* their
    /// O_DIRECT twins — [`Self::region`] and [`Self::region_direct`] hand out
    /// either one, so a table built from the buffered fds alone would miss
    /// every direct-path read. A twin shares its shard's ordinal.
    pub fn fd_devices(&self) -> Vec<(RawFd, u8)> {
        self.files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_raw_fd(), self.device_of(i)))
            .chain(
                self.direct_files
                    .iter()
                    .enumerate()
                    .filter_map(|(i, slot)| {
                        slot.get()
                            .and_then(Option::as_ref)
                            .map(|f| (f.as_raw_fd(), self.device_of(i)))
                    }),
            )
            .collect()
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    pub fn numel(&self, name: &str) -> Option<i64> {
        self.find(name).map(|t| t.numel)
    }
    /// **On-disk** byte length — the compressed payload size for a zstd tensor.
    /// Callers deciding what a tensor *contains* (quantized container format,
    /// element counts) want [`Self::uncompressed_nbytes`] instead; this is for
    /// callers that are about to read those bytes off the disk.
    pub fn nbytes(&self, name: &str) -> Option<i64> {
        self.find(name).map(|t| t.nbytes)
    }

    /// Logical byte length after any decompression — the size of the buffer a
    /// reader ends up with, and the only length that describes the tensor's
    /// *contents*. Equals [`Self::nbytes`] for uncompressed entries.
    pub fn uncompressed_nbytes(&self, name: &str) -> Option<i64> {
        self.find(name).map(|t| t.uncompressed_nbytes)
    }

    /// Raw on-disk location of a tensor's data: `(fd, absolute_offset, nbytes)`.
    /// Lets the I/O lane stream the tensor **in place** from the checkpoint (no
    /// re-coalescing to a sidecar file). The `fd` stays valid as long as this
    /// `SafeTensors` is alive, so a streaming `Model` must keep it resident.
    pub fn region(&self, name: &str) -> Option<(RawFd, u64, usize)> {
        self.find(name)
            .map(|t| (self.files[t.file_idx].as_raw_fd(), t.off, t.nbytes as usize))
    }

    /// Like [`Self::region`] but returns the shard's **O_DIRECT** fd (same offset
    /// and length), or `None` when O_DIRECT is unavailable for that shard — the
    /// caller then falls back to [`Self::region`]. The block alignment O_DIRECT
    /// requires is applied by the reader ([`peregrine_io::Reactor::read_direct_many`]).
    pub fn region_direct(&self, name: &str) -> Option<(RawFd, u64, usize)> {
        let t = self.find(name)?;
        let df = self.direct_file_at(t.file_idx)?;
        Some((df.as_raw_fd(), t.off, t.nbytes as usize))
    }

    /// Eagerly probe/open O_DIRECT twin fds for all shards and return whether
    /// any shard supports O_DIRECT. Call before [`Self::has_any_direct`],
    /// [`Self::shard_fds`], or [`Self::fd_devices`] when opting into direct I/O
    /// programmatically without `COLI_DIRECT=1` / `COLI_DIRECT_LOAD=1`.
    pub fn ensure_direct_fds(&self) -> bool {
        let mut any = false;
        for i in 0..self.paths.len() {
            if self.direct_file_at(i).is_some() {
                any = true;
            }
        }
        any
    }

    /// Whether any shard currently has an open working O_DIRECT fd (eagerly
    /// populated when `COLI_DIRECT` or `COLI_DIRECT_LOAD` is set, or after
    /// [`Self::ensure_direct_fds`] / [`Self::region_direct`]).
    pub fn has_any_direct(&self) -> bool {
        self.direct_files
            .iter()
            .any(|slot| slot.get().is_some_and(Option::is_some))
    }

    /// Whether this process could open an io_uring instance for the checkpoint.
    pub fn supports_io_uring(&self) -> bool {
        self.reactor.is_some()
    }

    /// Every shard fd a streaming read can name: the buffered fd per shard plus
    /// its O_DIRECT twin where one exists — the exact set behind
    /// [`Self::region`] / [`Self::region_direct`]. For io_uring fixed-file
    /// registration (`IOSQE_FIXED_FILE` skips the per-op fd lookup/refcount on
    /// reads issued every token). The fds stay valid as long as this
    /// `SafeTensors` is alive.
    pub fn shard_fds(&self) -> Vec<RawFd> {
        self.files
            .iter()
            .map(|f| f.as_raw_fd())
            .chain(
                self.direct_files
                    .iter()
                    .filter_map(|slot| slot.get().and_then(Option::as_ref))
                    .map(|f| f.as_raw_fd()),
            )
            .collect()
    }

    /// The ordered shard paths and their already-open buffered files.
    pub fn shards(&self) -> impl Iterator<Item = (&Path, &File)> {
        self.paths.iter().map(PathBuf::as_path).zip(&self.files)
    }

    /// The compression scheme applied to `name` (`Compression::None` for
    /// uncompressed tensors or unknown names). Callers streaming raw bytes
    /// through the concurrent MoE lane should check this — compressed
    /// tensors need [`Self::read_raw`], which decompresses.
    pub fn compression(&self, name: &str) -> Compression {
        self.find(name)
            .map(|t| t.compression)
            .unwrap_or(Compression::None)
    }

    /// Whether any tensor in this index uses on-disk compression. When `true`
    /// the caller should force resident-expert mode (streamed expert reads
    /// hand raw bytes to the CPU/GPU kernels without a decompress step).
    pub fn has_compressed_tensors(&self) -> bool {
        self.tensors
            .iter()
            .any(|t| !matches!(t.compression, Compression::None))
    }

    /// Read a tensor as f32, converting BF16/F16/F32. `out` must hold `numel`
    /// floats. Errors on a U8 (quantized) tensor — use [`Self::read_raw`].
    pub fn read_f32(&self, name: &str, out: &mut [f32]) -> Result<i64, Error> {
        TensorReader::new(self).read_f32(name, out)
    }

    /// Read the raw bytes of tensor number `idx` (index into [`Self::tensors`]).
    /// Same semantics as [`Self::read_raw`] but addressed positionally — the
    /// offline relayout tool walks the index, not names.
    pub fn read_raw_by_index(&self, idx: usize, out: &mut [u8]) -> Result<(), Error> {
        let name = self
            .tensors
            .get(idx)
            .map(|t| t.name.clone())
            .ok_or_else(|| Error::Format(format!("tensor index {idx} out of range")))?;
        self.read_raw(&name, out)
    }

    /// Read the raw bytes of a tensor (no dtype conversion) — for the already
    /// int4/int8/int2-quantized U8 container payloads. `out` must be
    /// `uncompressed_nbytes`.
    pub fn read_raw(&self, name: &str, out: &mut [u8]) -> Result<(), Error> {
        TensorReader::new(self).read_raw(name, out)
    }

    /// Read `n_elems` starting at element `elem_off` (converted to f32). Used for
    /// GLM's fused-expert blocks where one tensor is `[E, ...]` and only one
    /// expert's sub-range is read.
    pub fn read_slice_f32(
        &self,
        name: &str,
        elem_off: i64,
        n_elems: i64,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let t = self.tensor(name)?;
        if t.dtype == Dtype::U8 {
            return Err(Error::Format(format!(
                "read_slice_f32 on quantized (U8) tensor '{name}'"
            )));
        }
        if !matches!(t.compression, Compression::None) {
            // Slicing reads bytes at an offset; a compressed payload has no
            // addressable element boundaries, so the bytes would be decoded as
            // if they were floats.
            return Err(Error::Format(format!(
                "read_slice_f32 '{name}': tensor is compressed — use read_f32 (whole-tensor decompress)"
            )));
        }
        let esz = t.dtype.elem_size() as i64;
        // All of this is attacker/corruption-reachable through the header, so it
        // is checked: a negative offset used to wrap to ~2^64 when cast, and the
        // slice could read past the tensor into the next one's bytes.
        if elem_off < 0 || n_elems < 0 {
            return Err(Error::Format(format!(
                "read_slice_f32 '{name}': negative offset/length"
            )));
        }
        let last = elem_off
            .checked_add(n_elems)
            .ok_or_else(|| Error::Format(format!("read_slice_f32 '{name}': range overflows")))?;
        if last > t.numel {
            return Err(Error::Format(format!(
                "read_slice_f32 '{name}': elements [{elem_off},{last}) exceed the tensor's {} elements",
                t.numel
            )));
        }
        let byte_off = elem_off
            .checked_mul(esz)
            .and_then(|b| u64::try_from(b).ok())
            .and_then(|b| t.off.checked_add(b))
            .ok_or_else(|| {
                Error::Format(format!("read_slice_f32 '{name}': byte offset overflows"))
            })?;
        let nb = n_elems
            .checked_mul(esz)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or_else(|| {
                Error::Format(format!("read_slice_f32 '{name}': byte length overflows"))
            })?;
        let boff = byte_off;
        if out.len() < n_elems as usize {
            return Err(Error::Format(format!(
                "read_slice_f32 '{name}': out buffer too small"
            )));
        }
        let (dtype, fidx) = (t.dtype, t.file_idx);
        let mut raw = vec![0u8; nb];
        maybe_hugepage(&mut raw);
        self.read_at(fidx, boff, &mut raw)?;
        convert_f32(dtype, &raw, &mut out[..n_elems as usize])?;
        Ok(())
    }

    pub fn read_i64(&self, name: &str, out: &mut [i64]) -> Result<(), Error> {
        let t = self.tensor(name)?;
        if t.dtype != Dtype::I64 || t.layout.is_some() || out.len() as i64 != t.numel {
            return Err(Error::Format(format!(
                "read_i64 '{name}': requires native I64 and exact output length"
            )));
        }
        let mut raw = vec![0; t.uncompressed_nbytes as usize];
        self.read_raw(name, &mut raw)?;
        for (value, bytes) in out.iter_mut().zip(raw.as_chunks::<8>().0) {
            *value = i64::from_le_bytes(*bytes);
        }
        Ok(())
    }

    fn tensor(&self, name: &str) -> Result<&TensorInfo, Error> {
        self.find(name)
            .ok_or_else(|| Error::Format(format!("missing tensor: {name}")))
    }
}

/// Read and decode against the checkpoint index, optionally using ranges that
/// were already read asynchronously. Both paths share the format checks.
pub struct TensorReader<'a> {
    pub index: &'a SafeTensors,
    ranges: Option<&'a TensorRanges>,
}

impl<'a> TensorReader<'a> {
    pub fn new(index: &'a SafeTensors) -> Self {
        Self {
            index,
            ranges: None,
        }
    }

    pub fn staged(index: &'a SafeTensors, ranges: &'a TensorRanges) -> Self {
        Self {
            index,
            ranges: Some(ranges),
        }
    }

    fn staged_bytes(ranges: &'a TensorRanges, t: &TensorInfo) -> Result<&'a [u8], Error> {
        let len = t.nbytes as usize;
        if len == 0 {
            return Ok(&[]);
        }
        let bytes = ranges
            .range((t.file_idx, 0)..=(t.file_idx, t.off))
            .next_back()
            .and_then(|(&(_, start), bytes)| {
                let offset = usize::try_from(t.off - start).ok()?;
                bytes.get(offset..offset.checked_add(len)?)
            });
        bytes.ok_or_else(|| {
            Error::Format(format!(
                "tensor '{}' is outside the staged layer ranges",
                t.name
            ))
        })
    }

    fn disk_bytes(&self, t: &TensorInfo) -> Result<Cow<'a, [u8]>, Error> {
        if let Some(ranges) = self.ranges {
            return Ok(Cow::Borrowed(Self::staged_bytes(ranges, t)?));
        }
        let mut disk = vec![0u8; t.nbytes as usize];
        maybe_hugepage(&mut disk);
        self.index.read_at(t.file_idx, t.off, &mut disk)?;
        Ok(Cow::Owned(disk))
    }

    pub fn read_f32(&self, name: &str, out: &mut [f32]) -> Result<i64, Error> {
        let t = self.index.tensor(name)?;
        if t.dtype == Dtype::U8 {
            return Err(Error::Format(format!(
                "read_f32 on quantized (U8) tensor '{name}'"
            )));
        }
        let need = t.numel as usize;
        if out.len() < need {
            return Err(Error::Format(format!(
                "read_f32 '{name}': out buffer {} < numel {need}",
                out.len()
            )));
        }
        let disk = self.disk_bytes(t)?;
        let raw = match t.compression {
            Compression::None => disk,
            other => Cow::Owned(
                decode(&disk, other, t.uncompressed_nbytes as usize)
                    .ctx(|| format!("read_f32 '{name}' decompress"))?,
            ),
        };
        convert_f32(t.dtype, &raw, &mut out[..need])?;
        Ok(need as i64)
    }

    pub fn read_raw(&self, name: &str, out: &mut [u8]) -> Result<(), Error> {
        let t = self.index.tensor(name)?;
        let need = t.uncompressed_nbytes as usize;
        if out.len() != need {
            return Err(Error::Format(format!(
                "read_raw '{name}': out buffer {} bytes, tensor is {need}",
                out.len()
            )));
        }
        maybe_hugepage(out);
        let is_kblock = t.layout.as_ref().is_some_and(|(tag, _)| tag == "kblock");
        match (t.compression, self.ranges, is_kblock) {
            (Compression::None, None, false) => self.index.read_at(t.file_idx, t.off, out)?,
            (Compression::None, None, true) => {
                let mut raw = vec![0u8; need];
                maybe_hugepage(&mut raw);
                self.index.read_at(t.file_idx, t.off, &mut raw)?;
                let o = t.shape.first().copied().unwrap_or(0).max(0) as usize;
                let gs_bytes = t.layout.as_ref().map(|(_, gs)| *gs).unwrap_or(0);
                if !crate::pack::from_kblock_into(&raw, out, o, gs_bytes) {
                    return Err(Error::Format(format!(
                        "read_raw '{name}': kblock layout does not tile (o={o}, gs_bytes={gs_bytes})"
                    )));
                }
            }
            (Compression::None, Some(ranges), false) => {
                out.copy_from_slice(Self::staged_bytes(ranges, t)?)
            }
            (Compression::None, Some(ranges), true) => {
                let o = t.shape.first().copied().unwrap_or(0).max(0) as usize;
                let gs_bytes = t.layout.as_ref().map(|(_, gs)| *gs).unwrap_or(0);
                if !crate::pack::from_kblock_into(Self::staged_bytes(ranges, t)?, out, o, gs_bytes)
                {
                    return Err(Error::Format(format!(
                        "read_raw '{name}': kblock layout does not tile (o={o}, gs_bytes={gs_bytes})"
                    )));
                }
            }
            (other, _, false) => {
                let disk = self.disk_bytes(t)?;
                decode_into(&disk, other, out).ctx(|| format!("read_raw '{name}' decompress"))?;
            }
            (other, _, true) => {
                let disk = self.disk_bytes(t)?;
                let raw =
                    decode(&disk, other, need).ctx(|| format!("read_raw '{name}' decompress"))?;
                let o = t.shape.first().copied().unwrap_or(0).max(0) as usize;
                let gs_bytes = t.layout.as_ref().map(|(_, gs)| *gs).unwrap_or(0);
                if !crate::pack::from_kblock_into(&raw, out, o, gs_bytes) {
                    return Err(Error::Format(format!(
                        "read_raw '{name}': kblock layout does not tile (o={o}, gs_bytes={gs_bytes})"
                    )));
                }
            }
        }
        Ok(())
    }
}

const HDR_CACHE_MAGIC: [u8; 8] = *b"PGHDRSFT";
const HDR_CACHE_VERSION: u32 = 2;
const HDR_CACHE_FIXED_BYTES: usize = 8 + 4 + 8 + 8 + 4 + 8 + 8 + 8 + 4 + 4;
const HDR_CACHE_MIN_ENTRY_BYTES: usize = 4 + 1 + 1 + 1 + 1 + 8 + 8 + 8 + 8 + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeaderCacheMode {
    Off,
    ReadOnly,
    ReadWrite,
}

fn header_cache_mode_from_str(s: &str) -> HeaderCacheMode {
    match s.trim() {
        "1" | "true" | "rw" | "write" => HeaderCacheMode::ReadWrite,
        "ro" | "read" => HeaderCacheMode::ReadOnly,
        _ => HeaderCacheMode::Off,
    }
}

fn header_cache_mode_from_env() -> HeaderCacheMode {
    match std::env::var("COLI_HDR_CACHE") {
        Ok(v) => header_cache_mode_from_str(&v),
        Err(std::env::VarError::NotPresent) => HeaderCacheMode::Off,
        Err(e) => {
            peregrine_io::note_advisory_err("COLI_HDR_CACHE read", &e);
            HeaderCacheMode::Off
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShardStamp {
    file_size: u64,
    mtime_secs: i64,
    mtime_nanos: u32,
    header_len: u64,
    dev: u64,
    ino: u64,
}

fn shard_stamp(meta: &std::fs::Metadata, header_len: u64) -> Option<ShardStamp> {
    let mtime_nanos = u32::try_from(std::os::unix::fs::MetadataExt::mtime_nsec(meta)).ok()?;
    Some(ShardStamp {
        file_size: meta.len(),
        mtime_secs: std::os::unix::fs::MetadataExt::mtime(meta),
        mtime_nanos,
        header_len,
        dev: std::os::unix::fs::MetadataExt::dev(meta),
        ino: std::os::unix::fs::MetadataExt::ino(meta),
    })
}

/// Sidecar path for a shard's binary header cache (`<shard>.pghdr`).
/// Keeps the full shard filename so sidecars never collide and are ignored by
/// `*.safetensors` directory scans.
pub fn header_sidecar_path(shard_path: &Path) -> PathBuf {
    let mut name = shard_path.as_os_str().to_os_string();
    name.push(".pghdr");
    PathBuf::from(name)
}

/// Parse one shard's JSON header and atomically write its `.pghdr` binary
/// sidecar, returning the sidecar path.
pub fn write_header_sidecar(shard_path: &Path) -> Result<PathBuf, Error> {
    let f = File::open(shard_path).ctx(|| shard_path.display().to_string())?;
    let meta = f.metadata().ctx(|| shard_path.display().to_string())?;
    if !meta.is_file() {
        return Err(Error::Format(format!(
            "{}: not a safetensors file",
            shard_path.display()
        )));
    }
    let fsz = meta.len();
    if fsz < 8 {
        return Err(Error::Format(format!(
            "{}: too small to be a safetensors file ({fsz} bytes)",
            shard_path.display()
        )));
    }
    let mut lenbuf = [0u8; 8];
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut lenbuf, 0)
        .ctx(|| format!("{}: pread @ 0", shard_path.display()))?;
    let hlen = u64::from_le_bytes(lenbuf);
    if hlen > fsz - 8 || hlen > ST_MAX_HEADER {
        return Err(Error::Format(format!(
            "{}: bad safetensors header length {hlen} (file {fsz} bytes)",
            shard_path.display()
        )));
    }
    let stamp = shard_stamp(&meta, hlen).ok_or_else(|| {
        Error::Format(format!(
            "{}: shard mtime nanoseconds out of range",
            shard_path.display()
        ))
    })?;
    let mut hdr = vec![0u8; hlen as usize];
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut hdr, 8)
        .ctx(|| format!("{}: pread @ 8", shard_path.display()))?;
    let parsed = parse_json_shard_header(shard_path, 0, fsz, 8 + hlen, &hdr)?;
    let bytes = encode_header_sidecar(stamp, &parsed)?;
    let sidecar = header_sidecar_path(shard_path);
    crate::durable::write_atomic(&sidecar, &bytes)?;
    Ok(sidecar)
}

fn sidecar_checksum(bytes: &[u8]) -> u64 {
    const SEED: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = SEED ^ ((bytes.len() as u64).wrapping_mul(MIX));
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        h ^= w;
        h = h.rotate_left(27).wrapping_mul(PRIME);
        h ^= h >> 33;
    }
    for &b in rem {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

fn dtype_to_code(dtype: Dtype) -> u8 {
    match dtype {
        Dtype::Bf16 => 0,
        Dtype::F16 => 1,
        Dtype::F32 => 2,
        Dtype::U8 => 3,
        Dtype::F8E4M3 => 4,
        Dtype::I64 => 5,
    }
}

fn dtype_from_code(code: u8) -> Option<Dtype> {
    match code {
        0 => Some(Dtype::Bf16),
        1 => Some(Dtype::F16),
        2 => Some(Dtype::F32),
        3 => Some(Dtype::U8),
        4 => Some(Dtype::F8E4M3),
        5 => Some(Dtype::I64),
        _ => None,
    }
}

fn compression_to_code(comp: Compression) -> u8 {
    match comp {
        Compression::None => 0,
        Compression::Zstd => 1,
    }
}

fn compression_from_code(code: u8) -> Option<Compression> {
    match code {
        0 => Some(Compression::None),
        1 => Some(Compression::Zstd),
        _ => None,
    }
}

fn encode_header_sidecar(stamp: ShardStamp, tensors: &[TensorInfo]) -> Result<Vec<u8>, Error> {
    let count = u32::try_from(tensors.len())
        .map_err(|e| Error::Format(format!("header sidecar tensor count overflows u32: {e}")))?;
    let mut out = Vec::with_capacity(HDR_CACHE_FIXED_BYTES + tensors.len() * 64 + 8);
    out.extend_from_slice(&HDR_CACHE_MAGIC);
    out.extend_from_slice(&HDR_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&stamp.file_size.to_le_bytes());
    out.extend_from_slice(&stamp.mtime_secs.to_le_bytes());
    out.extend_from_slice(&stamp.mtime_nanos.to_le_bytes());
    out.extend_from_slice(&stamp.header_len.to_le_bytes());
    out.extend_from_slice(&stamp.dev.to_le_bytes());
    out.extend_from_slice(&stamp.ino.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for t in tensors {
        let name_bytes = t.name.as_bytes();
        let name_len = u32::try_from(name_bytes.len())
            .map_err(|e| Error::Format(format!("header sidecar tensor name overflows u32: {e}")))?;
        let shape_rank = u32::try_from(t.shape.len())
            .map_err(|e| Error::Format(format!("header sidecar shape rank overflows u32: {e}")))?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.push(dtype_to_code(t.dtype));
        out.push(compression_to_code(t.compression));
        out.push(u8::from(t.layout.is_some()));
        out.push(0u8);
        out.extend_from_slice(&t.off.to_le_bytes());
        out.extend_from_slice(&t.nbytes.to_le_bytes());
        out.extend_from_slice(&t.numel.to_le_bytes());
        out.extend_from_slice(&t.uncompressed_nbytes.to_le_bytes());
        out.extend_from_slice(&shape_rank.to_le_bytes());
        for &dim in &t.shape {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        if let Some((ref tag, gs)) = t.layout {
            let tag_bytes = tag.as_bytes();
            let tag_len = u32::try_from(tag_bytes.len()).map_err(|e| {
                Error::Format(format!("header sidecar layout tag overflows u32: {e}"))
            })?;
            out.extend_from_slice(&tag_len.to_le_bytes());
            out.extend_from_slice(tag_bytes);
            out.extend_from_slice(&(gs as u64).to_le_bytes());
        }
    }
    let ck = sidecar_checksum(&out);
    out.extend_from_slice(&ck.to_le_bytes());
    Ok(out)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Option<i64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(i64::from_le_bytes(b))
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
}

fn decode_header_sidecar(
    bytes: &[u8],
    expected: ShardStamp,
    file_idx: usize,
) -> Option<Vec<TensorInfo>> {
    let min_len = HDR_CACHE_FIXED_BYTES.checked_add(8)?;
    if bytes.len() < min_len {
        return None;
    }
    let body_len = bytes.len() - 8;
    let (body, tail) = bytes.split_at(body_len);
    let want_ck = u64::from_le_bytes(tail.try_into().ok()?);
    if sidecar_checksum(body) != want_ck {
        return None;
    }
    let mut cur = Cursor { buf: body, pos: 0 };
    if cur.take(8)? != HDR_CACHE_MAGIC {
        return None;
    }
    if cur.read_u32()? != HDR_CACHE_VERSION {
        return None;
    }
    if cur.read_u64()? != expected.file_size {
        return None;
    }
    if cur.read_i64()? != expected.mtime_secs {
        return None;
    }
    if cur.read_u32()? != expected.mtime_nanos {
        return None;
    }
    if cur.read_u64()? != expected.header_len {
        return None;
    }
    if cur.read_u64()? != expected.dev {
        return None;
    }
    if cur.read_u64()? != expected.ino {
        return None;
    }
    let count = cur.read_u32()? as usize;
    if cur.read_u32()? != 0 {
        return None;
    }
    let data_start = 8u64.checked_add(expected.header_len)?;
    if data_start > expected.file_size {
        return None;
    }
    if count > cur.remaining() / HDR_CACHE_MIN_ENTRY_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::with_capacity(count);
    for _ in 0..count {
        let name_len = cur.read_u32()? as usize;
        let name_bytes = cur.take(name_len)?;
        let name = std::str::from_utf8(name_bytes).ok()?.to_string();
        if name == "__metadata__" || !seen.insert(name.clone()) {
            return None;
        }
        let dtype = dtype_from_code(cur.read_u8()?)?;
        let compression = compression_from_code(cur.read_u8()?)?;
        let layout_present = cur.read_u8()?;
        if layout_present > 1 || cur.read_u8()? != 0 {
            return None;
        }
        let off = cur.read_u64()?;
        let nbytes = cur.read_i64()?;
        let numel = cur.read_i64()?;
        let uncompressed_nbytes = cur.read_i64()?;
        let rank = cur.read_u32()? as usize;
        let shape_bytes = rank.checked_mul(8)?;
        if shape_bytes > cur.remaining() {
            return None;
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(cur.read_i64()?);
        }
        let layout = if layout_present == 1 {
            let tag_len = cur.read_u32()? as usize;
            let tag_bytes = cur.take(tag_len)?;
            let tag = std::str::from_utf8(tag_bytes).ok()?.to_string();
            let gs_u64 = cur.read_u64()?;
            if gs_u64 == 0 {
                return None;
            }
            let gs = usize::try_from(gs_u64).ok()?;
            Some((tag, gs))
        } else {
            None
        };
        out.push(TensorInfo {
            name,
            file_idx,
            off,
            nbytes,
            dtype,
            numel,
            shape,
            compression,
            uncompressed_nbytes,
            layout,
        });
    }
    if cur.remaining() != 0 {
        return None;
    }
    if validate_shard_tensors(Path::new("<sidecar>"), expected.file_size, data_start, &out).is_err()
    {
        return None;
    }
    Some(out)
}

fn try_read_header_sidecar(
    shard_path: &Path,
    stamp: ShardStamp,
    file_idx: usize,
) -> Option<Vec<TensorInfo>> {
    use std::io::Read;
    let sidecar = header_sidecar_path(shard_path);
    #[cfg(target_os = "linux")]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&sidecar)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                peregrine_io::note_advisory_err("open safetensors header sidecar", &e);
                return None;
            }
        }
    };
    #[cfg(not(target_os = "linux"))]
    let file = {
        match std::fs::symlink_metadata(&sidecar) {
            Ok(m) if m.file_type().is_file() => {}
            Ok(_) => {
                peregrine_io::note_advisory_err(
                    "safetensors header sidecar ignored",
                    &"not a regular file",
                );
                return None;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                peregrine_io::note_advisory_err("stat safetensors header sidecar", &e);
                return None;
            }
        }
        match File::open(&sidecar) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                peregrine_io::note_advisory_err("open safetensors header sidecar", &e);
                return None;
            }
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(e) => {
            peregrine_io::note_advisory_err("stat open header sidecar", &e);
            return None;
        }
    };
    if !meta.file_type().is_file() || meta.len() > ST_MAX_HEADER {
        peregrine_io::note_advisory_err(
            "safetensors header sidecar ignored",
            &"non-regular or oversized sidecar",
        );
        return None;
    }
    let mut bytes = Vec::new();
    let max_read = ST_MAX_HEADER.saturating_add(1);
    if let Err(e) = file.take(max_read).read_to_end(&mut bytes) {
        peregrine_io::note_advisory_err("read safetensors header sidecar", &e);
        return None;
    }
    if (bytes.len() as u64) > ST_MAX_HEADER {
        return None;
    }
    decode_header_sidecar(&bytes, stamp, file_idx)
}

fn validate_shard_tensors(
    path: &Path,
    fsz: u64,
    data_start: u64,
    shard_tensors: &[TensorInfo],
) -> Result<(), Error> {
    for t in shard_tensors {
        let nb = u64::try_from(t.nbytes).map_err(|e| {
            Error::Format(format!(
                "{}: tensor '{}' has negative byte length {}: {e}",
                path.display(),
                t.name,
                t.nbytes
            ))
        })?;
        let end = t.off.checked_add(nb).ok_or_else(|| {
            Error::Format(format!(
                "{}: tensor '{}' byte range overflows",
                path.display(),
                t.name
            ))
        })?;
        if t.off < data_start || end > fsz {
            return Err(Error::Format(format!(
                "{}: tensor '{}' range [{},{end}) out of file bounds ({data_start}..{fsz})",
                path.display(),
                t.name,
                t.off
            )));
        }
        if t.shape.iter().any(|&d| d < 0) {
            return Err(Error::Format(format!(
                "{}: tensor '{}' has a negative dimension",
                path.display(),
                t.name
            )));
        }
        let numel: i64 = t
            .shape
            .iter()
            .try_fold(1i64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: tensor '{}' shape overflows",
                    path.display(),
                    t.name
                ))
            })?;
        if numel != t.numel {
            return Err(Error::Format(format!(
                "{}: tensor '{}' numel mismatch ({} vs {numel})",
                path.display(),
                t.name,
                t.numel
            )));
        }
        if t.uncompressed_nbytes < 0 {
            return Err(Error::Format(format!(
                "{}: tensor '{}' has a negative uncompressed size",
                path.display(),
                t.name
            )));
        }
        if matches!(t.compression, Compression::None) && t.uncompressed_nbytes != t.nbytes {
            return Err(Error::Format(format!(
                "{}: uncompressed tensor '{}' size mismatch ({} vs {})",
                path.display(),
                t.name,
                t.uncompressed_nbytes,
                t.nbytes
            )));
        }
        if !matches!(t.dtype, Dtype::U8) {
            let want = numel.checked_mul(t.dtype.elem_size() as i64).ok_or_else(|| {
                Error::Format(format!(
                    "{}: tensor '{}' size overflows",
                    path.display(),
                    t.name
                ))
            })?;
            if want != t.uncompressed_nbytes {
                return Err(Error::Format(format!(
                    "{}: tensor '{}' declares {:?} shape {:?} ({want} bytes) but carries {}",
                    path.display(),
                    t.name,
                    t.dtype,
                    t.shape,
                    t.uncompressed_nbytes
                )));
            }
        }
        if let Some((ref tag, gs)) = t.layout {
            if tag == "kblock" && gs == 0 {
                return Err(Error::Format(format!(
                    "{}: tensor '{}' declares layout 'kblock' without positive layout_gs_bytes",
                    path.display(),
                    t.name
                )));
            }
        }
    }
    let mut ranges: Vec<_> = shard_tensors
        .iter()
        .filter(|tensor| tensor.nbytes > 0)
        .collect();
    ranges.sort_unstable_by_key(|tensor| tensor.off);
    for pair in ranges.windows(2) {
        if pair[0].off + pair[0].nbytes as u64 > pair[1].off {
            return Err(Error::Format(format!(
                "{}: tensors '{}' and '{}' have overlapping data ranges",
                path.display(),
                pair[0].name,
                pair[1].name
            )));
        }
    }
    Ok(())
}

fn parse_json_shard_header(
    path: &Path,
    file_idx: usize,
    fsz: u64,
    data_start: u64,
    hdr: &[u8],
) -> Result<Vec<TensorInfo>, Error> {
    let root: Value =
        serde_json::from_slice(hdr).ctx(|| format!("{}: header not JSON", path.display()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| Error::Format(format!("{}: header not a JSON object", path.display())))?;

    let mut parsed = Vec::with_capacity(obj.len());
    for (name, m) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dt = m.get("dtype").and_then(|v| v.as_str());
        let offs = m.get("data_offsets").and_then(|v| v.as_array());
        let shp = m.get("shape").and_then(|v| v.as_array());
        let (dt, offs, shp) = match (dt, offs, shp) {
            (Some(dt), Some(offs), Some(shp)) if offs.len() == 2 => (dt, offs, shp),
            _ => {
                return Err(Error::Format(format!(
                    "{}: tensor '{name}' malformed dtype/data_offsets/shape",
                    path.display()
                )))
            }
        };
        let dtype =
            Dtype::parse(dt).ok_or_else(|| Error::Format(format!("unsupported dtype: {dt}")))?;
        let a0 = offs[0].as_i64().unwrap_or(-1);
        let b0 = offs[1].as_i64().unwrap_or(-1);
        // Bounds in u64 with checked arithmetic: `data_start as i64 + b0`
        // wraps negative for a crafted offset near i64::MAX (release
        // builds do not check overflow), which passed this test and then
        // asked for an exabyte-sized allocation.
        let bounds_ok = match (u64::try_from(a0), u64::try_from(b0)) {
            (Ok(a), Ok(b)) => b >= a && data_start.checked_add(b).is_some_and(|end| end <= fsz),
            _ => false,
        };
        if !bounds_ok {
            return Err(Error::Format(format!(
                "{}: tensor '{name}' data_offsets [{a0},{b0}] out of file bounds ({fsz})",
                path.display()
            )));
        }
        let shape: Vec<i64> = shp
            .iter()
            .map(Value::as_i64)
            .collect::<Option<_>>()
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: tensor '{name}' has a non-integer dimension",
                    path.display()
                ))
            })?;
        if shape.iter().any(|&d| d < 0) {
            return Err(Error::Format(format!(
                "{}: tensor '{name}' has a negative dimension",
                path.display()
            )));
        }
        let numel: i64 = shape
            .iter()
            .try_fold(1i64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: tensor '{name}' shape overflows",
                    path.display()
                ))
            })?;
        let on_disk_nbytes = b0 - a0;
        // Optional compression + original size. Missing tag ⇒ raw bytes.
        let compression = Compression::from_tag(m.get("compression").and_then(|v| v.as_str()));
        let uncompressed_nbytes = match compression {
            Compression::None => on_disk_nbytes,
            _ => m
                .get("uncompressed_nbytes")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| {
                    Error::Format(format!(
                        "{}: compressed tensor '{name}' missing integer uncompressed_nbytes",
                        path.display()
                    ))
                })?,
        };
        if uncompressed_nbytes < 0 {
            return Err(Error::Format(format!(
                "{}: tensor '{name}' has a negative uncompressed size",
                path.display()
            )));
        }
        let layout = match (
            m.get("layout").and_then(|v| v.as_str()),
            m.get("layout_gs_bytes").and_then(|v| v.as_u64()),
        ) {
            (Some("kblock"), Some(gs)) if gs > 0 => {
                let gs = usize::try_from(gs).map_err(|e| {
                    Error::Format(format!(
                        "{}: tensor '{name}' layout_gs_bytes={gs} overflows usize: {e}",
                        path.display()
                    ))
                })?;
                Some(("kblock".to_string(), gs))
            }
            (Some("kblock"), _) => {
                return Err(Error::Format(format!(
                    "{}: tensor '{name}' declares layout 'kblock' without positive layout_gs_bytes",
                    path.display()
                )));
            }
            (Some(tag), Some(gs)) if gs > 0 => {
                let gs = usize::try_from(gs).map_err(|e| {
                    Error::Format(format!(
                        "{}: tensor '{name}' layout_gs_bytes={gs} overflows usize: {e}",
                        path.display()
                    ))
                })?;
                Some((tag.to_string(), gs))
            }
            _ => None,
        };
        parsed.push(TensorInfo {
            name: name.clone(),
            file_idx,
            off: data_start + a0 as u64,
            nbytes: on_disk_nbytes,
            dtype,
            numel,
            shape,
            compression,
            uncompressed_nbytes,
            layout,
        });
    }
    validate_shard_tensors(path, fsz, data_start, &parsed)?;
    Ok(parsed)
}

/// Ask the kernel to back a large landing buffer with transparent huge pages
/// (2 MB). Threshold matches the huge-page size — below that the advice does
/// nothing useful and just spends a syscall. All-safe wrapper around the
/// `unsafe` `libc::madvise` in `peregrine-io::mem`.
fn maybe_hugepage(buf: &mut [u8]) {
    if buf.len() >= 2 * 1024 * 1024 {
        peregrine_io::advise_hugepages_slice(buf);
    }
}

pub(crate) fn convert_f32(dtype: Dtype, raw: &[u8], out: &mut [f32]) -> Result<(), Error> {
    // `zip` stops at the shorter side, so a source that is too short used to
    // leave the tail of `out` untouched (zeros, or stale contents) and still
    // return Ok — half a weight row silently dequantizing to 0.0.
    let esz = dtype.elem_size();
    let want = out.len().saturating_mul(esz);
    if raw.len() < want {
        return Err(Error::Format(format!(
            "convert_f32: source holds {} bytes but {} elements ({want} bytes) were requested",
            raw.len(),
            out.len()
        )));
    }
    match dtype {
        // `as_chunks::<N>().0` is the array-typed view of `chunks_exact(N)`: it
        // yields the same floor(len/N) chunks in the same order and drops the
        // same trailing bytes, so the produced f32s are bit-identical. The
        // dropped tail is unreachable anyway — the length check above already
        // rejected any `raw` shorter than `out.len() * elem_size`.
        Dtype::F32 => {
            for (o, c) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        Dtype::Bf16 => {
            for (o, c) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = bf16_to_f32(u16::from_le_bytes(*c));
            }
        }
        Dtype::F16 => {
            for (o, c) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f16_to_f32(u16::from_le_bytes(*c));
            }
        }
        Dtype::F8E4M3 => {
            for (o, &b) in out.iter_mut().zip(raw.iter()) {
                *o = crate::dtype::f8e4m3_to_f32(b);
            }
        }
        // Callers (read_f32/read_slice_f32) reject U8 before converting; keep this
        // total (no `unreachable!`) so a misuse is a surfaced error, not a panic.
        Dtype::U8 => return Err(Error::Format("convert_f32 called on a U8 tensor".into())),
        Dtype::I64 => {
            return Err(Error::Format(
                "I64 requires read_i64; refusing lossy float conversion".into(),
            ))
        }
    }
    Ok(())
}

/// Open a second, O_DIRECT fd for `path`, kept only if a probe aligned read
/// succeeds (some filesystems accept the open but reject aligned reads with
/// EINVAL). `None` on any failure — the caller falls back to the buffered fd.
/// All-safe: the `O_DIRECT` open is std, and the probe's `unsafe` lives in
/// `peregrine-io` (this crate is `#![forbid(unsafe_code)]`).
#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let df = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()?;
    peregrine_io::probe_direct(df.as_raw_fd()).then_some(df)
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_path: &Path) -> Option<File> {
    None
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Dependency-free synthetic safetensors writer for tests (no torch/numpy).
    use serde_json::json;
    use std::path::Path;

    /// A tensor to embed: (name, dtype string, shape, little-endian raw bytes).
    pub struct Blob<'a> {
        pub name: &'a str,
        pub dtype: &'a str,
        pub shape: Vec<i64>,
        pub bytes: Vec<u8>,
    }

    /// Write a single-shard `model.safetensors` into `dir`.
    pub fn write_safetensors(dir: &Path, blobs: &[Blob]) -> Result<(), crate::Error> {
        write_safetensors_named(dir, "model.safetensors", blobs)
    }

    /// Same, but with a caller-chosen file name — the multi-directory tests
    /// need distinct shard names spread across several dirs.
    pub fn write_safetensors_named(
        dir: &Path,
        file: &str,
        blobs: &[Blob],
    ) -> Result<(), crate::Error> {
        let mut header = serde_json::Map::new();
        let mut cursor: i64 = 0;
        let mut data: Vec<u8> = Vec::new();
        for b in blobs {
            let start = cursor;
            let end = start + b.bytes.len() as i64;
            header.insert(
                b.name.to_string(),
                json!({"dtype": b.dtype, "shape": b.shape, "data_offsets": [start, end]}),
            );
            data.extend_from_slice(&b.bytes);
            cursor = end;
        }
        let hdr = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&data);
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(file), out)?;
        Ok(())
    }

    pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("coli_st_{}_{}", std::process::id(), tag));
        if let Err(e) = std::fs::remove_dir_all(&d) {
            if e.kind() != std::io::ErrorKind::NotFound {
                peregrine_io::note_advisory_err("pre-clean test tmpdir", &e);
            }
        }
        d
    }

    #[test]
    fn i64_exact_roundtrip_and_float_refusal() -> Result<(), Error> {
        let dir = tmpdir("i64");
        let values = [i64::MIN, i64::MAX, (1i64 << 54) + 3, -1, 0];
        assert_eq!(Dtype::parse("I64"), Some(Dtype::I64));
        assert_eq!(Dtype::I64.elem_size(), 8);
        write_safetensors(
            &dir,
            &[
                Blob {
                    name: "buffer",
                    dtype: "I64",
                    shape: vec![5],
                    bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                Blob {
                    name: "float",
                    dtype: "F32",
                    shape: vec![1],
                    bytes: f32_bytes(&[1.0]),
                },
            ],
        )?;
        let st = SafeTensors::open(&dir)?;
        let mut actual = [0; 5];
        st.read_i64("buffer", &mut actual)?;
        assert_eq!(actual, values);
        assert!(st.read_i64("buffer", &mut [0; 4]).is_err());
        assert!(st.read_i64("buffer", &mut [0; 6]).is_err());
        assert!(st.read_i64("float", &mut [0]).is_err());
        assert!(st.read_f32("buffer", &mut [0.0; 5]).is_err());
        assert!(st.read_slice_f32("buffer", 0, 1, &mut [0.0]).is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn device_map_is_dense_first_seen_without_overrides() {
        let paths: Vec<PathBuf> = ["/a/s1.st", "/a/s2.st", "/b/s3.st", "/a/s4.st"]
            .iter()
            .map(PathBuf::from)
            .collect();
        // Two distinct st_devs, interleaved: dense ordinals in first-seen order.
        let (ords, n) = device_map(&paths, &[7, 7, 9, 7], None);
        assert_eq!(ords, vec![0, 0, 1, 0]);
        assert_eq!(n, 2);
        // One device → one ordinal, n_devices 1.
        let (ords, n) = device_map(&paths, &[5, 5, 5, 5], None);
        assert_eq!(ords, vec![0, 0, 0, 0]);
        assert_eq!(n, 1);
    }

    #[test]
    fn device_map_overrides_keep_verbatim_ordinals_and_longest_prefix_wins() {
        let paths: Vec<PathBuf> = [
            "/srv/stripe/s1.st",
            "/srv/stripe/deep/s2.st",
            "/mnt/600p/s3.st",
            "/elsewhere/s4.st",
        ]
        .iter()
        .map(PathBuf::from)
        .collect();
        // All four on ONE real device — the override dictates grouping anyway,
        // which is its whole purpose (tests without multiple devices).
        let map = "/srv/stripe=3,/srv/stripe/deep=1,/mnt/600p=0";
        let (ords, n) = device_map(&paths, &[7, 7, 7, 7], Some(map));
        // Longest prefix wins for the deep path; verbatim ordinals elsewhere;
        // the unmatched path numbers after the highest override (3 + 1 = 4).
        assert_eq!(ords, vec![3, 1, 0, 4]);
        assert_eq!(n, 5, "sizing bound is max ordinal + 1, holes included");
        // Malformed entries are ignored, not fatal, and don't disturb the rest.
        let (ords, _) = device_map(
            &paths,
            &[7, 7, 7, 7],
            Some("garbage,=5,/mnt/600p=oops,/srv/stripe=2"),
        );
        assert_eq!(ords[0], 2, "the surviving rule still applies");
        assert_eq!(
            ords[2], 3,
            "unparseable rule leaves its path to st_dev numbering"
        );
    }

    #[test]
    fn device_api_reports_one_device_for_a_tmpdir_fixture() -> Result<(), Error> {
        // A single-dir fixture lives on one filesystem, so the whole API
        // surface is exercisable without owning two devices: one ordinal,
        // n_devices 1, out-of-range → 0, and the fd table covers every open fd.
        let dir = tmpdir("devids");
        write_safetensors(
            &dir,
            &[Blob {
                name: "a",
                dtype: "F32",
                shape: vec![2],
                bytes: f32_bytes(&[1.0, 2.0]),
            }],
        )?;
        let st = SafeTensors::open(&dir)?;
        assert_eq!(st.n_devices(), 1);
        assert_eq!(st.device_of(0), 0);
        assert_eq!(
            st.device_of(999),
            0,
            "out-of-range is infallible, not a panic"
        );
        let fds = st.fd_devices();
        let buffered = st.paths().len();
        assert!(
            fds.len() >= buffered,
            "every buffered shard fd is in the table"
        );
        assert!(
            fds.iter().all(|&(_, d)| d == 0),
            "one filesystem → one ordinal everywhere"
        );
        // The buffered region fd must resolve through the table — the property
        // Seam 2's fd→device lookup depends on.
        let (fd, _, _) = st
            .region("a")
            .ok_or_else(|| Error::Format("region".into()))?;
        assert!(
            fds.iter().any(|&(f, _)| f == fd),
            "region()'s fd is resolvable to a device"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn index_and_read_roundtrip() -> Result<(), Error> {
        let dir = tmpdir("roundtrip");
        write_safetensors(
            &dir,
            &[
                Blob {
                    name: "a",
                    dtype: "F32",
                    shape: vec![2],
                    bytes: f32_bytes(&[1.0, 2.0]),
                },
                Blob {
                    name: "b",
                    dtype: "BF16",
                    shape: vec![3],
                    bytes: bf16_bytes(&[1.0, 2.0, -4.0]),
                },
                Blob {
                    name: "w.qs",
                    dtype: "U8",
                    shape: vec![4],
                    bytes: vec![10, 20, 30, 40],
                },
            ],
        )?;
        let st = SafeTensors::open(&dir)?;
        assert_eq!(st.len(), 3);
        assert!(st.has("a") && st.has("b") && st.has("w.qs"));
        assert_eq!(st.numel("b"), Some(3));

        let mut a = [0f32; 2];
        st.read_f32("a", &mut a)?;
        assert_eq!(a, [1.0, 2.0]);

        let mut b = [0f32; 3];
        st.read_f32("b", &mut b)?;
        assert_eq!(b, [1.0, 2.0, -4.0]);

        let mut raw = [0u8; 4];
        st.read_raw("w.qs", &mut raw)?;
        assert_eq!(raw, [10, 20, 30, 40]);

        // reading a U8 tensor as f32 is an error
        let mut junk = [0f32; 4];
        assert!(st.read_f32("w.qs", &mut junk).is_err());

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn model_paths_json_merges_directories_bit_identically() -> Result<(), Error> {
        // The same two shards, once in a single dir and once split across a
        // primary + a second dir listed in model_paths.json, must load with
        // identical tensor sets and identical bytes — and a shard name present
        // in two directories must be refused, not silently resolved.
        let both = tmpdir("mp_both");
        let prim = tmpdir("mp_prim");
        let sec = tmpdir("mp_sec");
        let a = || Blob {
            name: "alpha",
            dtype: "F32",
            shape: vec![3],
            bytes: f32_bytes(&[1.0, -2.0, 3.5]),
        };
        let b = || Blob {
            name: "beta.qs",
            dtype: "U8",
            shape: vec![4],
            bytes: vec![9, 8, 7, 6],
        };
        write_safetensors_named(&both, "out-00000.safetensors", &[a()])?;
        write_safetensors_named(&both, "out-00001.safetensors", &[b()])?;
        write_safetensors_named(&prim, "out-00000.safetensors", &[a()])?;
        write_safetensors_named(&sec, "out-00001.safetensors", &[b()])?;
        std::fs::write(
            prim.join("model_paths.json"),
            format!(r#"{{"paths": ["{}"]}}"#, sec.display()),
        )?;

        let st1 = SafeTensors::open(&both)?;
        let st2 = SafeTensors::open(&prim)?;
        assert_eq!(st1.len(), st2.len());
        for st in [&st1, &st2] {
            assert!(st.has("alpha") && st.has("beta.qs"));
        }
        let (mut f1, mut f2) = ([0f32; 3], [0f32; 3]);
        st1.read_f32("alpha", &mut f1)?;
        st2.read_f32("alpha", &mut f2)?;
        assert_eq!(f1, f2);
        let (mut r1, mut r2) = ([0u8; 4], [0u8; 4]);
        st1.read_raw("beta.qs", &mut r1)?;
        st2.read_raw("beta.qs", &mut r2)?;
        assert_eq!(r1, r2);

        // duplicate shard name across dirs → hard error naming both homes
        write_safetensors_named(&prim, "out-00001.safetensors", &[b()])?;
        let Err(err) = SafeTensors::open(&prim) else {
            return Err(Error::Format("duplicate shard name was accepted".into()));
        };
        assert!(format!("{err:?}").contains("two model directories"));

        for d in [&both, &prim, &sec] {
            std::fs::remove_dir_all(d)?;
        }
        Ok(())
    }

    #[test]
    fn region_direct_matches_region_or_none() -> Result<(), Error> {
        // The O_DIRECT twin must expose the same (offset, length) as the buffered
        // region on a different fd — or be `None` (consistent with has_any_direct)
        // when the filesystem rejects O_DIRECT.
        let dir = tmpdir("regiondirect");
        write_safetensors(
            &dir,
            &[Blob {
                name: "w.qs",
                dtype: "U8",
                shape: vec![8],
                bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
            }],
        )?;
        let st = SafeTensors::open(&dir)?;
        let buf = st
            .region("w.qs")
            .ok_or_else(|| Error::Format("no region".into()))?;
        match st.region_direct("w.qs") {
            None => assert!(!st.has_any_direct(), "None region_direct ⇒ no direct fds"),
            Some(d) => {
                assert!(st.has_any_direct());
                assert_eq!(d.1, buf.1, "same offset");
                assert_eq!(d.2, buf.2, "same length");
                assert_ne!(d.0, buf.0, "twin uses a different fd");
            }
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn slice_read() -> Result<(), Error> {
        let dir = tmpdir("slice");
        write_safetensors(
            &dir,
            &[Blob {
                name: "x",
                dtype: "F32",
                shape: vec![6],
                bytes: f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            }],
        )?;
        let st = SafeTensors::open(&dir)?;
        let mut slice = [0f32; 3];
        st.read_slice_f32("x", 2, 3, &mut slice)?;
        assert_eq!(slice, [2.0, 3.0, 4.0]);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn rejects_truncated_header() -> Result<(), Error> {
        let dir = tmpdir("bad");
        std::fs::create_dir_all(&dir)?;
        // declare an 8 GB header in a tiny file
        let mut out = Vec::new();
        out.extend_from_slice(&(8u64 << 30).to_le_bytes());
        out.extend_from_slice(b"{}");
        std::fs::write(dir.join("model.safetensors"), out)?;
        assert!(SafeTensors::open(&dir).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn device_map_matches_path_segments_only() {
        let paths = vec![
            PathBuf::from("/mnt/a/s1.safetensors"),
            PathBuf::from("/mnt/ab/s2.safetensors"),
            PathBuf::from("/mnt/a"),
        ];
        let (ords, _) = device_map(&paths, &[1, 1, 1], Some("/mnt/a=2"));
        assert_eq!(ords, vec![2, 3, 2], "/mnt/a must not match /mnt/ab");
    }

    #[test]
    fn rejects_missing_uncompressed_nbytes_and_kblock_gs() -> Result<(), Error> {
        let dir = tmpdir("hdr_guards");
        std::fs::create_dir_all(&dir)?;
        let write_hdr = |hdr: &serde_json::Value| -> Result<(), Error> {
            let h = serde_json::to_vec(hdr)?;
            let mut out = Vec::new();
            out.extend_from_slice(&(h.len() as u64).to_le_bytes());
            out.extend_from_slice(&h);
            out.extend_from_slice(&[0u8; 16]);
            std::fs::write(dir.join("model.safetensors"), out)?;
            Ok(())
        };
        write_hdr(&serde_json::json!({
            "z": {"dtype":"U8","shape":[16],"data_offsets":[0,16],"compression":"zstd"}
        }))?;
        assert!(SafeTensors::open(&dir).is_err(), "compressed needs uncompressed_nbytes");
        write_hdr(&serde_json::json!({
            "k": {"dtype":"U8","shape":[4,4],"data_offsets":[0,16],"layout":"kblock","layout_gs_bytes":0}
        }))?;
        assert!(SafeTensors::open(&dir).is_err(), "kblock needs positive layout_gs_bytes");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn read_many_f32_rejects_i64_before_io() -> Result<(), Error> {
        let dir = tmpdir("i64_many");
        write_safetensors(
            &dir,
            &[Blob {
                name: "idx",
                dtype: "I64",
                shape: vec![2],
                bytes: [1i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect(),
            }],
        )?;
        let st = SafeTensors::open(&dir)?;
        let err = st.read_many_f32(&[(0, "idx")], 1);
        assert!(err.is_err());
        assert!(format!("{err:?}").contains("I64"));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn write_rich_shard(dir: &Path, name: &str) -> Result<PathBuf, Error> {
        std::fs::create_dir_all(dir)?;
        let raw_z = vec![0u8; 64];
        let enc_z = crate::compress::encode(&raw_z, Compression::Zstd, 3)?;
        let mut data = Vec::new();
        let mut hdr = serde_json::Map::new();
        let mut push = |key: &str, mut entry: serde_json::Map<String, Value>, bytes: &[u8]| {
            let start = data.len() as i64;
            data.extend_from_slice(bytes);
            let end = data.len() as i64;
            entry.insert("data_offsets".into(), serde_json::json!([start, end]));
            hdr.insert(key.into(), Value::Object(entry));
        };
        let obj = |v: Value| match v {
            Value::Object(m) => m,
            _ => serde_json::Map::new(),
        };
        push(
            "a_f32",
            obj(serde_json::json!({"dtype": "F32", "shape": [2, 2]})),
            &f32_bytes(&[1.0, 2.0, -3.5, 4.25]),
        );
        push(
            "b_bf16",
            obj(serde_json::json!({"dtype": "BF16", "shape": [3]})),
            &bf16_bytes(&[1.0, -2.0, 0.5]),
        );
        push(
            "c_i64",
            obj(serde_json::json!({"dtype": "I64", "shape": [2]})),
            &[11i64, -22i64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        push(
            "d_kblock",
            obj(serde_json::json!({
                "dtype": "U8",
                "shape": [4, 8],
                "layout": "kblock",
                "layout_gs_bytes": 4
            })),
            &vec![7u8; 32],
        );
        push(
            "e_zstd",
            obj(serde_json::json!({
                "dtype": "U8",
                "shape": [64],
                "compression": "zstd",
                "uncompressed_nbytes": 64
            })),
            &enc_z,
        );
        push(
            "f_custom",
            obj(serde_json::json!({
                "dtype": "F16",
                "shape": [4],
                "layout": "custom",
                "layout_gs_bytes": 2
            })),
            &[0u8; 8],
        );
        let h = serde_json::to_vec(&Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + h.len() + data.len());
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        let path = dir.join(name);
        std::fs::write(&path, out)?;
        Ok(path)
    }

    fn shard_stamp_for_path(path: &Path) -> Result<ShardStamp, Error> {
        let f = File::open(path)?;
        let meta = f.metadata()?;
        let mut lenbuf = [0u8; 8];
        std::os::unix::fs::FileExt::read_exact_at(&f, &mut lenbuf, 0)?;
        let hlen = u64::from_le_bytes(lenbuf);
        shard_stamp(&meta, hlen).ok_or_else(|| Error::Format("stamp".into()))
    }

    #[test]
    fn header_sidecar_mode_parsing() {
        assert_eq!(header_cache_mode_from_str(""), HeaderCacheMode::Off);
        assert_eq!(header_cache_mode_from_str("0"), HeaderCacheMode::Off);
        assert_eq!(header_cache_mode_from_str("false"), HeaderCacheMode::Off);
        assert_eq!(header_cache_mode_from_str("ro"), HeaderCacheMode::ReadOnly);
        assert_eq!(header_cache_mode_from_str("read"), HeaderCacheMode::ReadOnly);
        assert_eq!(header_cache_mode_from_str("1"), HeaderCacheMode::ReadWrite);
        assert_eq!(header_cache_mode_from_str("true"), HeaderCacheMode::ReadWrite);
        assert_eq!(header_cache_mode_from_str("rw"), HeaderCacheMode::ReadWrite);
        assert_eq!(header_cache_mode_from_str("write"), HeaderCacheMode::ReadWrite);
    }

    #[test]
    fn header_sidecar_round_trip_exact_parity() -> Result<(), Error> {
        let dir = tmpdir("hdr_rt");
        let shard = write_rich_shard(&dir, "model-00001.safetensors")?;
        let sidecar = header_sidecar_path(&shard);

        // Read-only mode must never mutate model directories.
        let baseline = SafeTensors::open_with_header_cache(&dir, false)?;
        assert!(!sidecar.exists(), "read-only open must not write .pghdr");

        // Write mode generates the sidecar atomically.
        let written = SafeTensors::open_with_header_cache(&dir, true)?;
        assert!(sidecar.exists(), "write mode must create .pghdr");
        assert_eq!(written.tensors(), baseline.tensors());

        // Subsequent read-only open loads from the valid sidecar identically.
        let from_sidecar = SafeTensors::open_with_header_cache(&dir, false)?;
        assert_eq!(from_sidecar.tensors(), baseline.tensors());

        // Standalone write_header_sidecar also yields exact parity (including non-zero file_idx).
        std::fs::remove_file(&sidecar)?;
        assert_eq!(write_header_sidecar(&shard)?, sidecar);
        let stamp = shard_stamp_for_path(&shard)?;
        let decoded = decode_header_sidecar(&std::fs::read(&sidecar)?, stamp, 3)
            .ok_or_else(|| Error::Format("valid sidecar failed to decode".into()))?;
        assert_eq!(decoded.len(), baseline.tensors().len());
        for (got, want) in decoded.iter().zip(baseline.tensors().iter()) {
            let mut expected = want.clone();
            expected.file_idx = 3;
            assert_eq!(got, &expected);
        }

        // Verify payload reads still match identically.
        let mut f_a = [0f32; 4];
        let mut f_b = [0f32; 4];
        baseline.read_f32("a_f32", &mut f_a)?;
        from_sidecar.read_f32("a_f32", &mut f_b)?;
        assert_eq!(f_a, f_b);
        let mut z_a = vec![0u8; 64];
        let mut z_b = vec![0u8; 64];
        baseline.read_raw("e_zstd", &mut z_a)?;
        from_sidecar.read_raw("e_zstd", &mut z_b)?;
        assert_eq!(z_a, z_b);

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn header_sidecar_invalidates_on_stamp_and_version_mismatch() -> Result<(), Error> {
        let dir = tmpdir("hdr_inv");
        let shard = write_rich_shard(&dir, "model.safetensors")?;
        let sidecar = write_header_sidecar(&shard)?;
        let bytes = std::fs::read(&sidecar)?;
        let stamp = shard_stamp_for_path(&shard)?;
        assert!(decode_header_sidecar(&bytes, stamp, 0).is_some());

        // File size mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                file_size: stamp.file_size + 1,
                ..stamp
            },
            0
        )
        .is_none());
        // mtime_secs mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                mtime_secs: stamp.mtime_secs.wrapping_add(2),
                ..stamp
            },
            0
        )
        .is_none());
        // mtime_nanos mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                mtime_nanos: (stamp.mtime_nanos + 1) % 1_000_000_000,
                ..stamp
            },
            0
        )
        .is_none());
        // header_len mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                header_len: stamp.header_len + 1,
                ..stamp
            },
            0
        )
        .is_none());
        // dev mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                dev: stamp.dev.wrapping_add(1),
                ..stamp
            },
            0
        )
        .is_none());
        // ino mismatch.
        assert!(decode_header_sidecar(
            &bytes,
            ShardStamp {
                ino: stamp.ino.wrapping_add(1),
                ..stamp
            },
            0
        )
        .is_none());

        // Version bump with recomputed checksum must still be rejected.
        let mut bumped = bytes.clone();
        bumped[8..12].copy_from_slice(&(HDR_CACHE_VERSION + 1).to_le_bytes());
        let body_len = bumped.len() - 8;
        let new_ck = sidecar_checksum(&bumped[..body_len]);
        bumped[body_len..].copy_from_slice(&new_ck.to_le_bytes());
        assert!(decode_header_sidecar(&bumped, stamp, 0).is_none());

        // Real on-disk mtime change cleanly falls back to JSON parsing.
        let new_time = std::fs::metadata(&shard)?
            .modified()?
            .checked_add(std::time::Duration::from_secs(4))
            .ok_or_else(|| Error::Format("time overflow".into()))?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&shard)?
            .set_modified(new_time)?;
        let st_mtime = SafeTensors::open_with_header_cache(&dir, false)?;
        assert_eq!(st_mtime.len(), 6);

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn header_sidecar_corrupt_checksum_falls_back_to_json() -> Result<(), Error> {
        let dir = tmpdir("hdr_ck");
        let shard = write_rich_shard(&dir, "model.safetensors")?;
        let sidecar = write_header_sidecar(&shard)?;
        let valid = std::fs::read(&sidecar)?;
        let stamp = shard_stamp_for_path(&shard)?;
        let baseline = SafeTensors::open(&dir)?;

        // Every byte position flip (header, payload, and checksum tail) must fail decode.
        for pos in [0usize, 10, 48, valid.len() / 2, valid.len() - 9, valid.len() - 1] {
            let mut bad = valid.clone();
            bad[pos] ^= 0x01;
            assert!(
                decode_header_sidecar(&bad, stamp, 0).is_none(),
                "flip at byte {pos} must invalidate sidecar"
            );
        }

        // On-disk corrupt sidecar cleanly falls back to JSON parsing.
        let mut bad_disk = valid;
        bad_disk[0] ^= 0xFF;
        std::fs::write(&sidecar, &bad_disk)?;
        let fallback = SafeTensors::open_with_header_cache(&dir, false)?;
        assert_eq!(fallback.tensors(), baseline.tensors());

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn header_sidecar_rejects_malformed_and_truncated() -> Result<(), Error> {
        let dir = tmpdir("hdr_mal");
        let shard = write_rich_shard(&dir, "model.safetensors")?;
        let sidecar = write_header_sidecar(&shard)?;
        let valid = std::fs::read(&sidecar)?;
        let stamp = shard_stamp_for_path(&shard)?;
        let baseline = SafeTensors::open(&dir)?;

        // Empty and every truncated prefix.
        assert!(decode_header_sidecar(&[], stamp, 0).is_none());
        for trunc in [1usize, 8, HDR_CACHE_FIXED_BYTES, valid.len() - 9, valid.len() - 1] {
            assert!(
                decode_header_sidecar(&valid[..trunc], stamp, 0).is_none(),
                "truncation to {trunc} bytes must be rejected"
            );
        }

        // Trailing garbage byte.
        let mut trailing = valid.clone();
        trailing.push(0xAA);
        assert!(decode_header_sidecar(&trailing, stamp, 0).is_none());

        // Helper to re-sign a crafted body with a valid checksum.
        let sign = |mut body: Vec<u8>| {
            let ck = sidecar_checksum(&body);
            body.extend_from_slice(&ck.to_le_bytes());
            body
        };

        // Crafted wrong magic.
        let mut bad_magic = valid[..valid.len() - 8].to_vec();
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        assert!(decode_header_sidecar(&sign(bad_magic), stamp, 0).is_none());

        // Crafted nonzero reserved header word.
        let mut bad_res = valid[..valid.len() - 8].to_vec();
        bad_res[44..48].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_header_sidecar(&sign(bad_res), stamp, 0).is_none());

        // Crafted enormous tensor_count (must reject before allocating).
        let mut bad_count = valid[..HDR_CACHE_FIXED_BYTES].to_vec();
        bad_count[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_header_sidecar(&sign(bad_count), stamp, 0).is_none());

        // Crafted enormous name_len (must reject before allocating).
        let mut bad_name_len = valid[..HDR_CACHE_FIXED_BYTES].to_vec();
        bad_name_len[40..44].copy_from_slice(&1u32.to_le_bytes());
        bad_name_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_header_sidecar(&sign(bad_name_len), stamp, 0).is_none());

        // Crafted unknown dtype code in an otherwise valid single-tensor sidecar.
        let mut bad_dtype = encode_header_sidecar(stamp, &baseline.tensors()[..1])?;
        let name_len = baseline.tensors()[0].name.len();
        bad_dtype.truncate(bad_dtype.len() - 8);
        bad_dtype[HDR_CACHE_FIXED_BYTES + 4 + name_len] = 99;
        assert!(decode_header_sidecar(&sign(bad_dtype), stamp, 0).is_none());

        // Crafted duplicate tensor name.
        let dup_tensor = baseline.tensors()[0].clone();
        let dup_bytes = encode_header_sidecar(stamp, &[dup_tensor.clone(), dup_tensor])?;
        assert!(decode_header_sidecar(&dup_bytes, stamp, 0).is_none());

        // Crafted truncated sidecar on disk falls back cleanly to JSON.
        std::fs::write(&sidecar, &valid[..12])?;
        let fallback = SafeTensors::open_with_header_cache(&dir, false)?;
        assert_eq!(fallback.tensors(), baseline.tensors());

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
