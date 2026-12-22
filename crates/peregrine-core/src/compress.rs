//! Optional zstd compression for on-disk and in-memory expert payloads.
//!
//! Correctness-neutral: the compressed representation round-trips byte-for-byte
//! to the raw quantized bytes. Whether or not compression is used only affects
//! disk footprint and RAM cache density.
//!
//! Two directions:
//!
//! - [`encode`] — compress a raw payload (quantized weight bytes) with a chosen
//!   `level`. Higher levels shrink more but take longer; the packer picks a level
//!   once (default 3, matched to inference-time decode cost) and stamps it into
//!   the safetensors header alongside the tensor entry.
//! - [`decode`] — decompress into a preallocated buffer of the known original
//!   size. Fails on trailing garbage or truncation.

/// The on-disk / in-memory compression scheme used for a payload. Kept as a
/// small tagged type so future codecs (LZ4, Snappy) can slot in as variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// No compression — raw bytes.
    None,
    /// Zstandard, standard framed encoding.
    Zstd,
}

impl Compression {
    /// Parse the string tag used in safetensors headers ("zstd" → Zstd; absent
    /// or unknown → None).
    pub fn from_tag(s: Option<&str>) -> Compression {
        match s {
            Some("zstd") => Compression::Zstd,
            _ => Compression::None,
        }
    }

    /// The header tag for this scheme. `None` when uncompressed (so the tag can
    /// be omitted from the JSON entry rather than encoded as `"none"`).
    pub fn tag(&self) -> Option<&'static str> {
        match self {
            Compression::None => None,
            Compression::Zstd => Some("zstd"),
        }
    }
}

use std::cell::RefCell;

/// Default maximum single-shot allocation for zstd bulk decompression; larger
/// declared sizes fall back to bounded streaming decode in [`decode`] (and are
/// rejected outright in [`decode_into`]) to prevent crafted-header OOM.
pub const DEFAULT_MAX_BULK_DECODE_BYTES: usize = 1 << 30;

fn parse_bulk_decode_cap(raw: Option<&str>) -> usize {
    let Some(s) = raw else {
        return DEFAULT_MAX_BULK_DECODE_BYTES;
    };
    match s.trim().parse::<usize>() {
        Ok(n) if n > 0 => n,
        Ok(_) => {
            peregrine_io::note_advisory_err(
                "COLI_MAX_BULK_DECODE_BYTES must be positive (using default)",
                &"0",
            );
            DEFAULT_MAX_BULK_DECODE_BYTES
        }
        Err(e) => {
            peregrine_io::note_advisory_err(
                "COLI_MAX_BULK_DECODE_BYTES parse (using default)",
                &e,
            );
            DEFAULT_MAX_BULK_DECODE_BYTES
        }
    }
}

/// Active bulk-decode byte ceiling (`COLI_MAX_BULK_DECODE_BYTES`, defaulting to
/// [`DEFAULT_MAX_BULK_DECODE_BYTES`]).
pub fn max_bulk_decode_bytes() -> usize {
    match std::env::var("COLI_MAX_BULK_DECODE_BYTES") {
        Ok(v) => parse_bulk_decode_cap(Some(&v)),
        Err(std::env::VarError::NotPresent) => DEFAULT_MAX_BULK_DECODE_BYTES,
        Err(e) => {
            peregrine_io::note_advisory_err("COLI_MAX_BULK_DECODE_BYTES read", &e);
            DEFAULT_MAX_BULK_DECODE_BYTES
        }
    }
}

/// Validate a standard zstd frame header (RFC 8878 §3.1.1.1) before allocating
/// any decode buffer or initializing a decompressor. Returns the declared
/// `Frame_Content_Size` when present, rejecting bad magic, reserved bits,
/// truncated headers, and frames claiming more output than `declared_len`.
fn validate_zstd_frame_header(
    payload: &[u8],
    declared_len: usize,
) -> Result<Option<u64>, crate::Error> {
    use crate::Error;
    const ZSTD_MAGIC: u32 = 0xFD2F_B528;
    if payload.len() < 5 {
        return Err(Error::Format(format!(
            "zstd frame header truncated ({} bytes)",
            payload.len()
        )));
    }
    let magic = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if magic != ZSTD_MAGIC {
        return Err(Error::Format(format!(
            "invalid zstd frame magic 0x{magic:08x}"
        )));
    }
    let fhd = payload[4];
    // Bit 3 is reserved in RFC 8878 §3.1.1.1.1 and must be zero.
    if (fhd & 0x08) != 0 {
        return Err(Error::Format("invalid zstd frame header descriptor".into()));
    }
    let content_checksum = (fhd & 0x04) != 0;
    let single_segment = (fhd & 0x20) != 0;
    let window_bytes = usize::from(!single_segment);
    let dict_bytes = match fhd & 0x03 {
        0 => 0usize,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_bytes = match fhd >> 6 {
        0 if single_segment => 1usize,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    let fcs_off = 5 + window_bytes + dict_bytes;
    let header_end = fcs_off + fcs_bytes;
    // Every valid zstd frame carries at least one 3-byte block header after its
    // frame header, plus an optional 4-byte trailing content checksum.
    let min_frame_len = header_end + 3 + usize::from(content_checksum) * 4;
    if payload.len() < min_frame_len {
        return Err(Error::Format(format!(
            "zstd frame truncated: got {} bytes, need at least {min_frame_len}",
            payload.len()
        )));
    }
    let fcs = match fcs_bytes {
        0 => None,
        1 => Some(u64::from(payload[fcs_off])),
        2 => Some(u64::from(u16::from_le_bytes([
            payload[fcs_off],
            payload[fcs_off + 1],
        ])) + 256),
        4 => Some(u64::from(u32::from_le_bytes([
            payload[fcs_off],
            payload[fcs_off + 1],
            payload[fcs_off + 2],
            payload[fcs_off + 3],
        ]))),
        _ => Some(u64::from_le_bytes([
            payload[fcs_off],
            payload[fcs_off + 1],
            payload[fcs_off + 2],
            payload[fcs_off + 3],
            payload[fcs_off + 4],
            payload[fcs_off + 5],
            payload[fcs_off + 6],
            payload[fcs_off + 7],
        ])),
    };
    if let Some(frame_len) = fcs {
        if frame_len > declared_len as u64 {
            return Err(Error::Format(format!(
                "zstd frame content size {frame_len} exceeds declared length {declared_len}"
            )));
        }
    }
    Ok(fcs)
}

fn with_decompressor<T>(
    f: impl FnOnce(&mut zstd::bulk::Decompressor<'static>) -> Result<T, crate::Error>,
) -> Result<T, crate::Error> {
    use crate::Context;
    ZSTD_DECOMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let dec = match slot.as_mut() {
            Some(d) => d,
            None => {
                let d = zstd::bulk::Decompressor::new()
                    .ctx(|| "zstd decompressor init".to_string())?;
                slot.insert(d)
            }
        };
        f(dec)
    })
}

fn decode_streaming_bounded(
    payload: &[u8],
    orig_len: usize,
) -> Result<Vec<u8>, crate::Error> {
    use crate::{Context, Error};
    use std::io::Read;
    let limit = (orig_len as u64)
        .checked_add(1)
        .ok_or_else(|| Error::Format(format!("zstd declared size {orig_len} overflows u64")))?;
    let mut out = Vec::new();
    let dec = zstd::stream::Decoder::new(payload).ctx(|| "zstd decoder".to_string())?;
    dec.take(limit)
        .read_to_end(&mut out)
        .ctx(|| "zstd decode".to_string())?;
    if out.len() != orig_len {
        return Err(Error::Format(format!(
            "zstd decompressed length mismatch: header says {orig_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

thread_local! {
    static ZSTD_COMPRESSOR: RefCell<Option<(i32, zstd::bulk::Compressor<'static>)>> =
        const { RefCell::new(None) };
    static ZSTD_DECOMPRESSOR: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
}

/// Compress `raw` with the given scheme. `level` is the zstd compression level
/// (1..=22 typical; 3 is a sensible default for streaming inference). Returns
/// the raw bytes unchanged for [`Compression::None`].
pub fn encode(raw: &[u8], scheme: Compression, level: i32) -> Result<Vec<u8>, crate::Error> {
    use crate::{Context, Error};
    match scheme {
        Compression::None => Ok(raw.to_vec()),
        Compression::Zstd => {
            // Outside 1..=22 zstd returns an opaque codec error; name the real
            // problem instead.
            if !(1..=22).contains(&level) {
                return Err(Error::Format(format!(
                    "zstd level {level} is outside the valid range 1..=22"
                )));
            }
            ZSTD_COMPRESSOR.with(|cell| {
                let mut slot = cell.borrow_mut();
                match slot.as_mut() {
                    Some((cur_level, comp)) => {
                        if *cur_level != level {
                            comp.set_compression_level(level)
                                .ctx(|| "zstd set level".to_string())?;
                            *cur_level = level;
                        }
                        comp.compress(raw).ctx(|| "zstd encode".to_string())
                    }
                    None => {
                        let mut comp = zstd::bulk::Compressor::new(level)
                            .ctx(|| "zstd compressor init".to_string())?;
                        let out = comp.compress(raw).ctx(|| "zstd encode".to_string())?;
                        *slot = Some((level, comp));
                        Ok(out)
                    }
                }
            })
        }
    }
}

/// Decompress `payload` directly into `out`, which must be exactly the declared
/// pre-compression length. Reuses a thread-local zstd `DCtx` and refuses frames
/// that expand beyond or fall short of `out.len()`, lengths above
/// [`max_bulk_decode_bytes`], and corrupt frame headers before decoding.
pub fn decode_into(
    payload: &[u8],
    scheme: Compression,
    out: &mut [u8],
) -> Result<(), crate::Error> {
    decode_into_with_cap(payload, scheme, out, max_bulk_decode_bytes())
}

/// Like [`decode_into`], with an explicit bulk-decode size ceiling checked
/// before touching the frame or decompressor.
pub fn decode_into_with_cap(
    payload: &[u8],
    scheme: Compression,
    out: &mut [u8],
    max_bulk_bytes: usize,
) -> Result<(), crate::Error> {
    use crate::{Context, Error};
    match scheme {
        Compression::None => {
            if payload.len() != out.len() {
                return Err(Error::Format(format!(
                    "uncompressed length mismatch: header says {}, got {}",
                    out.len(),
                    payload.len()
                )));
            }
            out.copy_from_slice(payload);
            Ok(())
        }
        Compression::Zstd => {
            let want = out.len();
            if want > max_bulk_bytes {
                return Err(Error::Format(format!(
                    "zstd declared size {want} exceeds bulk decode cap {max_bulk_bytes}"
                )));
            }
            validate_zstd_frame_header(payload, want)?;
            let written = if want == 0 {
                let mut probe = [0u8; 1];
                with_decompressor(|dec| {
                    dec.decompress_to_buffer(payload, &mut probe[..])
                        .ctx(|| "zstd decode".to_string())
                })?
            } else {
                with_decompressor(|dec| {
                    dec.decompress_to_buffer(payload, out)
                        .ctx(|| "zstd decode".to_string())
                })?
            };
            if written != want {
                return Err(Error::Format(format!(
                    "zstd decompressed length mismatch: header says {want}, got {written}"
                )));
            }
            Ok(())
        }
    }
}

/// Decompress `payload` into a fresh `Vec<u8>` of at most `orig_len` bytes.
/// `orig_len` is the pre-compression size stored in the header — used to
/// preallocate and to detect truncation.
pub fn decode(
    payload: &[u8],
    scheme: Compression,
    orig_len: usize,
) -> Result<Vec<u8>, crate::Error> {
    decode_with_cap(payload, scheme, orig_len, max_bulk_decode_bytes())
}

/// Like [`decode`], with an explicit bulk-decode ceiling. Corrupt headers and
/// frames exceeding `orig_len` fail before any output allocation; declarations
/// above `max_bulk_bytes` or frames without an exact matching content size fall
/// back to bounded streaming decode so a crafted header cannot force an eager
/// giant allocation.
pub fn decode_with_cap(
    payload: &[u8],
    scheme: Compression,
    orig_len: usize,
    max_bulk_bytes: usize,
) -> Result<Vec<u8>, crate::Error> {
    use crate::{Context, Error};
    match scheme {
        Compression::None => {
            if payload.len() != orig_len {
                return Err(Error::Format(format!(
                    "uncompressed length mismatch: header says {orig_len}, got {}",
                    payload.len()
                )));
            }
            Ok(payload.to_vec())
        }
        Compression::Zstd => {
            let fcs = validate_zstd_frame_header(payload, orig_len)?;
            if orig_len == 0 {
                let mut empty = [];
                decode_into_with_cap(payload, Compression::Zstd, &mut empty, max_bulk_bytes)?;
                return Ok(Vec::new());
            }
            if orig_len > max_bulk_bytes || fcs != Some(orig_len as u64) {
                return decode_streaming_bounded(payload, orig_len);
            }
            let out = with_decompressor(|dec| {
                dec.decompress(payload, orig_len)
                    .ctx(|| "zstd decode".to_string())
            })?;
            if out.len() != orig_len {
                return Err(Error::Format(format!(
                    "zstd decompressed length mismatch: header says {orig_len}, got {}",
                    out.len()
                )));
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_is_bounded_by_the_declared_size() -> Result<(), crate::Error> {
        // A "zstd bomb": a small frame that expands enormously. The declared
        // size is known up front, so decoding must stop there instead of
        // materializing the whole expansion and only then noticing the mismatch.
        let huge = vec![0u8; 8 << 20]; // 8 MiB of zeros compresses to a few hundred bytes
        let frame = encode(&huge, Compression::Zstd, 3)?;
        assert!(
            frame.len() < 4096,
            "the bomb frame is small: {} bytes",
            frame.len()
        );
        // Claiming a small original size must fail without expanding 8 MiB.
        let err = decode(&frame, Compression::Zstd, 1024);
        assert!(err.is_err(), "an over-expanding frame must be rejected");
        // The honest size still round-trips.
        assert_eq!(
            decode(&frame, Compression::Zstd, huge.len())?.len(),
            huge.len()
        );
        Ok(())
    }

    #[test]
    fn encode_rejects_out_of_range_levels() {
        assert!(encode(b"data", Compression::Zstd, 0).is_err());
        assert!(encode(b"data", Compression::Zstd, 99).is_err());
        assert!(encode(b"data", Compression::Zstd, 3).is_ok());
    }

    #[test]
    fn none_is_verbatim() -> Result<(), crate::Error> {
        let raw = b"hello world".to_vec();
        let enc = encode(&raw, Compression::None, 0)?;
        assert_eq!(enc, raw);
        let back = decode(&enc, Compression::None, raw.len())?;
        assert_eq!(back, raw);
        Ok(())
    }

    #[test]
    fn zstd_round_trip() -> Result<(), crate::Error> {
        // A periodic ramp — NOT representative of a quantized payload (it is
        // ~1900x more compressible than real packed nibbles; see
        // `quantized_nibbles_compress_by_entropy_only` for the real figure).
        // It is here purely so the codec has non-degenerate input to round-trip.
        let mut raw = Vec::with_capacity(1 << 16);
        for i in 0..(1 << 16) {
            raw.push((i % 251) as u8);
        }
        let enc = encode(&raw, Compression::Zstd, 3)?;
        assert!(!enc.is_empty());
        // Compression ratio is a byproduct — assert on round-trip only.
        let back = decode(&enc, Compression::Zstd, raw.len())?;
        assert_eq!(back, raw);
        Ok(())
    }

    /// What zstd actually achieves on the payload the cache and the VRAM tier
    /// hold: per-row packed int4 nibbles from trained-looking weights.
    ///
    /// The entire gain is entropy coding, not repetition. Quantizing a bell-shaped
    /// weight distribution onto 16 levels concentrates the nibbles near the middle
    /// of the range (~3.1 of 4 bits of entropy), and zstd's FSE/Huffman stage wins
    /// that back — but there are no repeated byte sequences for the LZ stage to
    /// match. Two consequences worth keeping pinned down by a test:
    ///
    /// - the realistic ratio is ~1.2x (1.18x on this fixture, ~1.26x on true
    ///   Gaussian weights), *not* the 2-3x that prose once claimed;
    /// - an LZ-only codec (LZ4, Snappy) would score ~1.0x here, so swapping the
    ///   codec for a faster non-entropy one would silently give up the whole win.
    #[test]
    fn quantized_nibbles_compress_by_entropy_only() -> Result<(), crate::Error> {
        const O: usize = 256;
        const I: usize = 512;
        // Deterministic bell-shaped weights: sum of 4 LCG uniforms (CLT), so the
        // test needs no rand dependency and never varies between runs.
        let mut s: u32 = 0x9E3779B9;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32
        };
        let w: Vec<f32> = (0..O * I)
            .map(|_| (next() + next() + next() + next() - 2.0) * 0.02)
            .collect();
        let (packed, _scales) = crate::pack::quant_i4(&w, O, I);

        let enc = encode(&packed, Compression::Zstd, 3)?;
        let ratio = packed.len() as f64 / enc.len() as f64;
        assert!(
            (1.10..1.45).contains(&ratio),
            "packed int4 nibbles compress ~1.2x (entropy only); got {ratio:.3}x. \
             A ratio near 1.0 means the entropy stage was lost (LZ-only codec); \
             a ratio above 1.45 means this fixture stopped resembling trained weights."
        );
        assert_eq!(decode(&enc, Compression::Zstd, packed.len())?, packed);
        Ok(())
    }

    #[test]
    fn zstd_truncation_is_error() -> Result<(), crate::Error> {
        let raw = vec![7u8; 4096];
        let enc = encode(&raw, Compression::Zstd, 3)?;
        // Wrong `orig_len` must fail rather than silently produce a truncated buffer.
        assert!(decode(&enc, Compression::Zstd, 1000).is_err());
        Ok(())
    }

    #[test]
    fn from_tag_and_back() {
        assert_eq!(Compression::from_tag(Some("zstd")), Compression::Zstd);
        assert_eq!(Compression::from_tag(None), Compression::None);
        assert_eq!(Compression::from_tag(Some("garbage")), Compression::None);
        assert_eq!(Compression::Zstd.tag(), Some("zstd"));
        assert_eq!(Compression::None.tag(), None);
    }

    #[test]
    fn parse_bulk_decode_cap_validates_values() {
        assert_eq!(parse_bulk_decode_cap(None), DEFAULT_MAX_BULK_DECODE_BYTES);
        assert_eq!(parse_bulk_decode_cap(Some("4096")), 4096);
        assert_eq!(parse_bulk_decode_cap(Some("0")), DEFAULT_MAX_BULK_DECODE_BYTES);
        assert_eq!(parse_bulk_decode_cap(Some("abc")), DEFAULT_MAX_BULK_DECODE_BYTES);
    }

    #[test]
    fn decode_into_rejects_over_cap_and_corrupt_headers() -> Result<(), crate::Error> {
        let raw = vec![42u8; 128];
        let frame = encode(&raw, Compression::Zstd, 3)?;
        let mut out = vec![0u8; 128];
        // Declared size > explicit cap rejected cleanly.
        let err = decode_into_with_cap(&frame, Compression::Zstd, &mut out, 64);
        assert!(err.is_err());
        assert!(format!("{err:?}").contains("cap"));
        // Exact cap succeeds.
        decode_into_with_cap(&frame, Compression::Zstd, &mut out, 128)?;
        assert_eq!(out, raw);
        // Corrupt magic, reserved bit, truncated header, and oversized frame content size.
        assert!(decode_into_with_cap(b"not-zstd", Compression::Zstd, &mut out, 128).is_err());
        assert!(decode_into_with_cap(&frame[..4], Compression::Zstd, &mut out, 128).is_err());
        let mut bad_fhd = frame.clone();
        bad_fhd[4] |= 0x08;
        assert!(decode_into_with_cap(&bad_fhd, Compression::Zstd, &mut out, 128).is_err());
        let mut small_out = vec![0u8; 32];
        assert!(decode_into_with_cap(&frame, Compression::Zstd, &mut small_out, 128).is_err());
        Ok(())
    }

    #[test]
    fn decode_rejects_corrupt_and_oversized_declarations_without_eager_alloc(
    ) -> Result<(), crate::Error> {
        // Corrupt header with huge declared size must fail before any allocation.
        assert!(decode(b"bad!", Compression::Zstd, DEFAULT_MAX_BULK_DECODE_BYTES).is_err());
        // Valid tiny 16-byte frame claiming 1 GiB must not eagerly allocate 1 GiB
        // (routes to bounded streaming decode and rejects the mismatch).
        let tiny = encode(&[5u8; 16], Compression::Zstd, 3)?;
        assert!(decode(&tiny, Compression::Zstd, DEFAULT_MAX_BULK_DECODE_BYTES).is_err());
        // Frame larger than an explicit cap still round-trips via bounded streaming.
        let data = vec![9u8; 256];
        let enc = encode(&data, Compression::Zstd, 3)?;
        assert_eq!(decode_with_cap(&enc, Compression::Zstd, 256, 64)?, data);
        // Empty frame round-trips through both decode and decode_into.
        let empty = encode(&[], Compression::Zstd, 3)?;
        assert!(decode(&empty, Compression::Zstd, 0)?.is_empty());
        let mut empty_out = [];
        decode_into(&empty, Compression::Zstd, &mut empty_out)?;
        Ok(())
    }
}
