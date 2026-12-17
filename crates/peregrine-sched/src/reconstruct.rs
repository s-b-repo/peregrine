//! Reconstruct a streamed expert from the raw bytes of its safetensors tensors.
//!
//! Unlike the C engine's coalesced ~19 MB sidecar blob, peregrine streams each
//! expert's gate/up/down tensors **in place** from the checkpoint (6 regions:
//! packed weights + f32 scales, per projection). This module turns those raw
//! byte buffers back into `QtWeight`s / an `Mlp`, honoring the container format
//! (per-row int8/int4/int2 or grouped int4).

use peregrine_core::{Error, QtFmt};
use peregrine_model::{Mlp, QtWeight, QuantFmt};

/// Format + shape of one on-disk quantized tensor `[o, i]`.
#[derive(Clone, Copy, Debug)]
pub struct QtMeta {
    pub fmt: QtFmt,
    pub o: usize,
    pub i: usize,
    /// group size for [`QtFmt::Int4Grouped`], else 0
    pub gs: usize,
}

/// Decode f32 scales from their little-endian byte region.
fn scales_from_bytes(s: &[u8]) -> Vec<f32> {
    // `as_chunks` (not `chunks_exact`) so each group is a real `[u8; 4]` the
    // compiler can hand to `from_le_bytes` directly; the trailing partial group
    // (`.1`) is discarded, matching `chunks_exact`'s behavior exactly.
    s.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Rebuild one quantized weight from its streamed weight-bytes + scale-bytes.
/// Errors if the streamed metadata claims an unquantized (F32) tensor, which has
/// no compute path here.
pub fn qt_from_raw(meta: QtMeta, w: &[u8], s: &[u8]) -> Result<QtWeight, Error> {
    let scale = scales_from_bytes(s);
    match meta.fmt {
        QtFmt::Int4Grouped => Ok(QtWeight::new_grouped(
            meta.o,
            meta.i,
            w.to_vec(),
            scale,
            meta.gs,
        )),
        fmt => {
            let qf = QuantFmt::from_qt(fmt).ok_or_else(|| {
                Error::Format("streamed expert tensor is unquantized (F32)".into())
            })?;
            Ok(QtWeight::new(qf, meta.o, meta.i, w.to_vec(), scale))
        }
    }
}

/// Rebuild an expert from its three streamed (weight, scale) tensor buffers.
/// `metas`/`bufs` are ordered gate, up, down.
pub fn mlp_from_segments(
    metas: &[QtMeta; 3],
    bufs: &[(Vec<u8>, Vec<u8>); 3],
) -> Result<Mlp, Error> {
    Ok(Mlp {
        gate: qt_from_raw(metas[0], &bufs[0].0, &bufs[0].1)?,
        up: qt_from_raw(metas[1], &bufs[1].0, &bufs[1].1)?,
        down: qt_from_raw(metas[2], &bufs[2].0, &bufs[2].1)?,
        // This crate is the M4 GLM-5.2 scheduler; no clamped-SwiGLU model
        // routes through it (Glm5Next streams via `concurrent.rs`).
        limit: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le_scales(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn int8_and_int4_rebuild_match_direct_construction() -> Result<(), Error> {
        // int8: values are signed bytes; dequant is value * per-row scale.
        let w8: Vec<u8> = vec![1, 248, 3, 4, 5, 249, 7, 8]; // 2 rows x 4, negatives as u8
        let s8 = le_scales(&[0.5, 2.0]);
        let got = qt_from_raw(
            QtMeta {
                fmt: QtFmt::Int8,
                o: 2,
                i: 4,
                gs: 0,
            },
            &w8,
            &s8,
        )?;
        let want = QtWeight::new(QuantFmt::Int8, 2, 4, w8.clone(), vec![0.5, 2.0]);
        assert_eq!(bits(&got.dequant()), bits(&want.dequant()));

        // int4: packed nibbles, biased by -8.
        let w4: Vec<u8> = vec![0x21, 0x43, 0x65, 0x87];
        let got = qt_from_raw(
            QtMeta {
                fmt: QtFmt::Int4,
                o: 2,
                i: 4,
                gs: 0,
            },
            &w4,
            &s8,
        )?;
        let want = QtWeight::new(QuantFmt::Int4, 2, 4, w4.clone(), vec![0.5, 2.0]);
        assert_eq!(bits(&got.dequant()), bits(&want.dequant()));
        Ok(())
    }

    #[test]
    fn grouped_rebuild_uses_group_scales() -> Result<(), Error> {
        // o=1, i=32, gs=16: two groups, one scale each.
        let w: Vec<u8> = (0..16u8).collect();
        let s = le_scales(&[0.25, 4.0]);
        let got = qt_from_raw(
            QtMeta {
                fmt: QtFmt::Int4Grouped,
                o: 1,
                i: 32,
                gs: 16,
            },
            &w,
            &s,
        )?;
        let want = QtWeight::new_grouped(1, 32, w, vec![0.25, 4.0], 16);
        assert_eq!(bits(&got.dequant()), bits(&want.dequant()));
        Ok(())
    }

    #[test]
    fn unquantized_fmt_is_an_error_not_a_weight() {
        let err = qt_from_raw(
            QtMeta {
                fmt: QtFmt::F32,
                o: 1,
                i: 4,
                gs: 0,
            },
            &[0u8; 16],
            &[],
        );
        assert!(
            err.is_err(),
            "an F32 streamed tensor has no compute path here"
        );
    }

    #[test]
    fn trailing_partial_scale_bytes_are_discarded() {
        // 10 bytes = 2 whole f32 scales + 2 stray bytes (a short final
        // region): exactly the two scales survive, matching chunks_exact.
        let mut s = le_scales(&[1.5, -2.5]);
        s.extend_from_slice(&[0xAA, 0xBB]);
        assert_eq!(scales_from_bytes(&s), vec![1.5, -2.5]);
        assert!(scales_from_bytes(&[]).is_empty());
        assert!(
            scales_from_bytes(&[1, 2, 3]).is_empty(),
            "a sub-f32 fragment decodes to nothing"
        );
    }

    #[test]
    fn mlp_from_segments_rebuilds_all_three_projections() -> Result<(), Error> {
        let meta = |fmt| QtMeta {
            fmt,
            o: 1,
            i: 4,
            gs: 0,
        };
        let w = vec![1u8, 2, 3, 4];
        let s = le_scales(&[1.0]);
        let bufs: [(Vec<u8>, Vec<u8>); 3] = [
            (w.clone(), s.clone()),
            (w.clone(), s.clone()),
            (w.clone(), s.clone()),
        ];
        let mlp = mlp_from_segments(
            &[meta(QtFmt::Int8), meta(QtFmt::Int8), meta(QtFmt::Int8)],
            &bufs,
        )?;
        assert_eq!(
            bits(&mlp.gate.dequant()),
            [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(mlp.limit, 0.0, "the sched oracle never clamps SwiGLU");
        Ok(())
    }
}
