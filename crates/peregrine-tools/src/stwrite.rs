//! Shared safetensors file writing: header construction plus the durable
//! stream-fsync-rename commit ceremony.
//!
//! Factored out of `requant`'s [`ShardWriter`](crate::requant::ShardWriter)
//! flush path so `peregrine-reshard` can write exact-named files without
//! duplicating it — and, unlike the buffering writer, *stream* payloads: the
//! reshard tool knows every piece's size up front from the source index, so the
//! header can be written first and the payload copied through a bounded chunk
//! buffer instead of holding a whole shard in RAM (this box is RAM-contended;
//! a (layer, group) file of GLM-5.2 experts is ~1.6 GB).

use peregrine_core::{Context, Dtype, Error};
use std::io::Write;
use std::path::Path;

/// Shared streaming I/O buffer / copy chunk size (4 MiB). Matches
/// `peregrine-reshard` so sequential shard writes and copies avoid excessive
/// write syscalls while keeping peak RSS bounded.
pub const COPY_CHUNK: usize = 4 << 20;

/// Opt-in 4 KiB tensor alignment for `O_DIRECT`-friendly shard packing.
pub const TENSOR_ALIGN_4K: u64 = 4096;

/// The six per-expert regions, in the order the engine's `merge_run` wants
/// them on disk: all three weight projections abutting, then all three scale
/// tensors abutting, so 6 reads coalesce into 2.
pub const EXPERT_REGION_ORDER: [&str; 6] = [
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
    "gate_proj.weight.qs",
    "up_proj.weight.qs",
    "down_proj.weight.qs",
];

/// Rank of a routed-expert tensor within its expert's on-disk run: the six
/// known regions in `EXPERT_REGION_ORDER`, anything unexpected after them by
/// suffix name.
pub fn expert_region_rank(name: &str) -> (usize, &str) {
    let suffix = name
        .split(".mlp.experts.")
        .nth(1)
        .and_then(|rest| rest.split_once('.'))
        .map(|(_, s)| s)
        .unwrap_or("");
    let rank = EXPERT_REGION_ORDER
        .iter()
        .position(|&s| s == suffix)
        .unwrap_or(EXPERT_REGION_ORDER.len());
    (rank, suffix)
}

/// Safetensors header dtype spelling shared across tools.
pub fn dtype_str(d: Dtype) -> &'static str {
    match d {
        Dtype::F32 => "F32",
        Dtype::Bf16 => "BF16",
        Dtype::F16 => "F16",
        Dtype::U8 => "U8",
        Dtype::F8E4M3 => "F8_E4M3",
        Dtype::I64 => "I64",
    }
}

/// Best-effort `posix_fadvise(POSIX_FADV_SEQUENTIAL)` hint on Linux.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn advise_sequential(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_SEQUENTIAL: i32 = 2;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    let fd = file.as_raw_fd();
    // SAFETY: `posix_fadvise` takes no pointers and only advises the kernel on
    // `fd`'s access pattern; `file` remains open for the duration of the call.
    let rc = unsafe { posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL) };
    if rc != 0 {
        peregrine_core::note_advisory_err(
            "posix_fadvise(SEQUENTIAL)",
            &std::io::Error::from_raw_os_error(rc),
        );
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub fn advise_sequential(_file: &std::fs::File) {}

fn align_up(val: u64, align: u64, ctx: &str) -> Result<u64, Error> {
    if align <= 1 {
        return Ok(val);
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| Error::Format(format!("'{ctx}': aligned offset overflows u64")))
    }
}

/// One tensor's header entry for a file about to be written. `nbytes` is the
/// on-disk payload length; data offsets are derived from the piece order (and
/// optional alignment padding), so the payload must be streamed in exactly this
/// order.
pub struct PieceMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    pub nbytes: u64,
    /// Extra header fields carried verbatim (`compression`,
    /// `uncompressed_nbytes`, `layout`, `layout_gs_bytes`). A verbatim copier
    /// must forward these: dropping a `layout` tag would make the reader treat
    /// a kblock-tiled payload as row-major bytes, and dropping a `compression`
    /// tag would hand zstd frames to the dequantizer as weights.
    pub extra: Vec<(String, serde_json::Value)>,
}

/// Serialize the safetensors header JSON (without the 8-byte length prefix)
/// for `pieces` in order, with optional `__metadata__` entries and back-to-back
/// tensor offsets (the backward-compatible default).
pub fn header_bytes(meta: &[(String, String)], pieces: &[PieceMeta]) -> Result<Vec<u8>, Error> {
    header_bytes_aligned(meta, pieces, 0)
}

/// Like [`header_bytes`], but when `align > 1` pads both the header end
/// (`8 + hdr.len()`) with trailing ASCII spaces and every tensor's start offset
/// with zeros so every tensor's absolute file offset is a multiple of `align`.
/// Passing `0` or `1` produces the exact unpadded output of [`header_bytes`].
pub fn header_bytes_aligned(
    meta: &[(String, String)],
    pieces: &[PieceMeta],
    align: u64,
) -> Result<Vec<u8>, Error> {
    header_bytes_with_offsets(meta, pieces, align).map(|(hdr, _)| hdr)
}

fn header_bytes_with_offsets(
    meta: &[(String, String)],
    pieces: &[PieceMeta],
    align: u64,
) -> Result<(Vec<u8>, Vec<u64>), Error> {
    let mut header = serde_json::Map::new();
    if !meta.is_empty() {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(m));
    }
    let mut cursor: u64 = 0;
    let mut starts: Vec<u64> = Vec::with_capacity(pieces.len());
    for p in pieces {
        let start = align_up(cursor, align, &p.name)?;
        let end = start
            .checked_add(p.nbytes)
            .ok_or_else(|| Error::Format(format!("'{}': data offsets overflow u64", p.name)))?;
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".into(), serde_json::Value::String(p.dtype.clone()));
        entry.insert("shape".into(), serde_json::json!(p.shape));
        entry.insert("data_offsets".into(), serde_json::json!([start, end]));
        for (k, v) in &p.extra {
            entry.insert(k.clone(), v.clone());
        }
        if header
            .insert(p.name.clone(), serde_json::Value::Object(entry))
            .is_some()
        {
            // `SafeTensors::open` rejects duplicate names across shards; within
            // one file the later entry would silently shadow the earlier one.
            return Err(Error::Format(format!(
                "'{}': tensor listed twice in one output file",
                p.name
            )));
        }
        starts.push(start);
        cursor = end;
    }
    let mut hdr = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| Error::Format(format!("serialize safetensors header: {e}")))?;
    if align > 1 {
        // Trailing ASCII spaces keep the JSON valid while aligning data_base =
        // 8 + hdr.len() so tensor 0's absolute file offset is aligned too.
        let data_base = 8u64
            .checked_add(hdr.len() as u64)
            .ok_or_else(|| Error::Format("safetensors header length overflows u64".into()))?;
        let padded_base = align_up(data_base, align, "__header__")?;
        let pad = usize::try_from(padded_base - data_base)
            .map_err(|e| Error::Format(format!("header alignment padding too large: {e}")))?;
        hdr.resize(hdr.len() + pad, b' ');
    }
    Ok((hdr, starts))
}

/// Counts what flows through so a piece writing the wrong number of bytes is an
/// error, not a silent shift of every following tensor's offsets.
struct CountingWriter<W: Write> {
    inner: W,
    n: u64,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let k = self.inner.write(buf)?;
        self.n += k as u64;
        Ok(k)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Write one complete safetensors file at `path`: header first, then each
/// piece's payload streamed through `fill(piece_index, writer)`.
///
/// The file is assembled as `<path>.part`, fsynced, then atomically renamed —
/// so a file that exists is whole (the same durability contract `ShardWriter`
/// has always had, and the property resume/verify logic leans on). `fill` must
/// write exactly `pieces[i].nbytes` bytes; the count is enforced.
pub fn write_streaming(
    path: &Path,
    meta: &[(String, String)],
    pieces: &[PieceMeta],
    fill: impl FnMut(usize, &mut dyn Write) -> Result<(), Error>,
) -> Result<(), Error> {
    write_streaming_aligned(path, meta, pieces, 0, fill)
}

/// Like [`write_streaming`], with opt-in tensor alignment padding (`align > 1`,
/// e.g. [`TENSOR_ALIGN_4K`]). Passing `0` or `1` writes tensors back-to-back
/// with no padding (the backward-compatible default).
pub fn write_streaming_aligned(
    path: &Path,
    meta: &[(String, String)],
    pieces: &[PieceMeta],
    align: u64,
    mut fill: impl FnMut(usize, &mut dyn Write) -> Result<(), Error>,
) -> Result<(), Error> {
    let (hdr, starts) = header_bytes_with_offsets(meta, pieces, align)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ctx(|| format!("create {}", dir.display()))?;
    }
    let tmp = path.with_extension("safetensors.part");
    {
        let f = std::fs::File::create(&tmp).ctx(|| format!("create {}", tmp.display()))?;
        advise_sequential(&f);
        let mut w = CountingWriter {
            inner: std::io::BufWriter::with_capacity(COPY_CHUNK, f),
            n: 0,
        };
        w.write_all(&(hdr.len() as u64).to_le_bytes())
            .ctx(|| "write header length".to_string())?;
        w.write_all(&hdr).ctx(|| "write header".to_string())?;
        let data_base = 8u64
            .checked_add(hdr.len() as u64)
            .ok_or_else(|| Error::Format("safetensors header length overflows u64".into()))?;
        let zero_pad = [0u8; 4096];
        let mut cursor = 0u64;
        for (i, p) in pieces.iter().enumerate() {
            let start = starts[i];
            if start < cursor {
                return Err(Error::Format(format!(
                    "'{}': computed start offset {start} precedes cursor {cursor}",
                    p.name
                )));
            }
            let mut pad = start - cursor;
            while pad > 0 {
                let chunk = pad.min(zero_pad.len() as u64) as usize;
                w.write_all(&zero_pad[..chunk])
                    .ctx(|| format!("write alignment padding before '{}'", p.name))?;
                pad -= chunk as u64;
            }
            let expected = data_base
                .checked_add(start)
                .and_then(|s| s.checked_add(p.nbytes))
                .ok_or_else(|| Error::Format(format!("'{}': file offset overflow", p.name)))?;
            fill(i, &mut w)?;
            if w.n != expected {
                return Err(Error::Format(format!(
                    "'{}': payload wrote {} bytes, header declares {} — refusing to commit a \
                     file whose offsets are already wrong",
                    p.name,
                    (w.n + p.nbytes).saturating_sub(expected),
                    p.nbytes
                )));
            }
            cursor = start + p.nbytes;
        }
        let f = w
            .inner
            .into_inner()
            .map_err(|e| Error::Format(format!("flush {}: {e}", tmp.display())))?;
        // Durability before the rename: a file that exists must be complete.
        f.sync_all().ctx(|| format!("fsync {}", tmp.display()))?;
    }
    peregrine_core::commit_atomic(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine_core::SafeTensors;

    #[test]
    fn alignment_4k_pads_header_and_tensors_and_default_is_compact() -> Result<(), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_stwrite_align_{}", std::process::id()));
        let compact_dir = dir.join("compact");
        let aligned_dir = dir.join("aligned");
        for d in [&dir] {
            if let Err(e) = std::fs::remove_dir_all(d) {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "cleanup: {e}");
            }
        }
        let payloads: Vec<Vec<u8>> = vec![
            (0..13u8).collect(),
            (0..5000u32).map(|x| (x % 251) as u8).collect(),
            vec![0xABu8; 7],
        ];
        let pieces: Vec<PieceMeta> = payloads
            .iter()
            .enumerate()
            .map(|(i, b)| PieceMeta {
                name: format!("t{i}"),
                dtype: "U8".into(),
                shape: vec![b.len() as i64],
                nbytes: b.len() as u64,
                extra: Vec::new(),
            })
            .collect();

        write_streaming(
            &compact_dir.join("model.safetensors"),
            &[],
            &pieces,
            |i, w| w.write_all(&payloads[i]).map_err(Error::Io),
        )?;
        let st_compact = SafeTensors::open(&compact_dir)?;
        let t0 = st_compact
            .find("t0")
            .ok_or_else(|| Error::Format("t0 missing".into()))?;
        let t1 = st_compact
            .find("t1")
            .ok_or_else(|| Error::Format("t1 missing".into()))?;
        assert_eq!(t1.off, t0.off + t0.nbytes as u64, "default stays abutting");

        write_streaming_aligned(
            &aligned_dir.join("model.safetensors"),
            &[("align".into(), "4096".into())],
            &pieces,
            TENSOR_ALIGN_4K,
            |i, w| w.write_all(&payloads[i]).map_err(Error::Io),
        )?;
        let st_aligned = SafeTensors::open(&aligned_dir)?;
        for (i, want) in payloads.iter().enumerate() {
            let name = format!("t{i}");
            let info = st_aligned
                .find(&name)
                .ok_or_else(|| Error::Format(format!("{name} missing")))?;
            assert_eq!(
                info.off % TENSOR_ALIGN_4K,
                0,
                "{name}: expected 4 KiB-aligned file offset, got {}",
                info.off
            );
            let mut got = vec![0u8; want.len()];
            st_aligned.read_raw(&name, &mut got)?;
            assert_eq!(&got, want, "{name}: payload round-trips verbatim");
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
