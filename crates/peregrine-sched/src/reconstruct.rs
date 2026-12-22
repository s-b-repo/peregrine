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
    s.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Rebuild one quantized weight from its streamed weight-bytes + scale-bytes.
/// Takes `w` by value so streamed landing buffers move into the `QtWeight` with
/// no copy. Errors if the streamed metadata claims an unquantized (F32) tensor,
/// which has no compute path here.
pub fn qt_from_raw(meta: QtMeta, w: Vec<u8>, s: &[u8]) -> Result<QtWeight, Error> {
    let scale = scales_from_bytes(s);
    match meta.fmt {
        QtFmt::Int4Grouped => Ok(QtWeight::new_grouped(meta.o, meta.i, w, scale, meta.gs)),
        fmt => {
            let qf = QuantFmt::from_qt(fmt)
                .ok_or_else(|| Error::Format("streamed expert tensor is unquantized (F32)".into()))?;
            Ok(QtWeight::new(qf, meta.o, meta.i, w, scale))
        }
    }
}

/// Rebuild an expert from its three streamed (weight, scale) tensor buffers.
/// `metas`/`bufs` are ordered gate, up, down.
pub fn mlp_from_segments(metas: &[QtMeta; 3], bufs: [(Vec<u8>, Vec<u8>); 3]) -> Result<Mlp, Error> {
    let [(gw, gs), (uw, us), (dw, ds)] = bufs;
    Ok(Mlp {
        gate: qt_from_raw(metas[0], gw, &gs)?,
        up: qt_from_raw(metas[1], uw, &us)?,
        down: qt_from_raw(metas[2], dw, &ds)?,
        // This crate is the M4 GLM-5.2 scheduler; no clamped-SwiGLU model
        // routes through it (Glm5Next streams via `concurrent.rs`).
        limit: 0.0,
    })
}
