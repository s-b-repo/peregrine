//! `QtWeight` — the bridge from `peregrine-core` container formats to `peregrine-kernels`
//! matmuls. Owns one quantized weight `[O, I]` (packed bytes + per-row scales)
//! and applies it to f32 activations via the IDOT path (quantize activations
//! with `qrow_i8`, then integer-dot).
//!
//! Supports every container format GLM-5.2 experts ship in — per-row int8
//! (fmt 1), per-row packed int4 (fmt 2), grouped packed int4 (fmt 4, the
//! coherence-critical format for GLM-5.2), and packed int2 (fmt 3).

use peregrine_core::safetensors::TensorReader;
use peregrine_core::{Error, QtFmt, QtInfo, SafeTensors};
use peregrine_io::Bytes;
use peregrine_kernels::{
    dot_i2i8, dot_i2i8_g64, dot_i2i8_g64_with_sx, dot_i3i8_g64, dot_i3i8_g64_with_sx,
    dot_i4i8_grouped_with_sx, matmul_i4_gemm_into, matmul_i4g_gemm_into_with_sx,
    matmul_q_gemm_into, qrow_i8, qrow_i8_with_sum, sum_i8_groups, ActQuant, GemmOut, MatShape,
};
use std::cell::RefCell;

const I4G_GSX_STACK: usize = 256;
const I4G_TLS_MAX_RETAIN_ELEMS: usize = 1 << 20; // 4 MiB of i32
const PREFILL_TLS_MAX_RETAIN_ELEMS: usize = 4 << 20; // 16 MiB of f32

thread_local! {
    // Reusable per-thread scratch buffers so grouped-int4 GEMMs and multi-tile
    // prefill avoid per-call / per-tile heap allocations.
    static I4G_GSX_SCRATCH: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static PREFILL_TILE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with a zero-alloc reusable `gsx_scratch` slice of length `needed`
/// (stack-backed up to `I4G_GSX_STACK`, TLS-reused above).
#[inline]
fn with_i4g_gsx(needed: usize, f: impl FnOnce(&mut [i32])) {
    if needed == 0 {
        f(&mut []);
        return;
    }
    if needed <= I4G_GSX_STACK {
        let mut stack = [0i32; I4G_GSX_STACK];
        f(&mut stack[..needed]);
        return;
    }
    I4G_GSX_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buf) => {
            if buf.len() < needed {
                buf.resize(needed, 0);
            }
            f(&mut buf[..needed]);
            if buf.capacity() > I4G_TLS_MAX_RETAIN_ELEMS && needed <= I4G_TLS_MAX_RETAIN_ELEMS / 4 {
                buf.truncate(needed);
                buf.shrink_to(needed);
            }
        }
        Err(err) => {
            peregrine_io::note_advisory_err("i4g gsx scratch re-entered", &err);
            let mut tmp = vec![0i32; needed];
            f(&mut tmp);
        }
    });
}

/// Run `f` with a reusable per-thread flat tile buffer of at least `needed` floats,
/// eliminating `n_tiles` per-worker `part` Vec allocations in prefill `apply_vec`.
#[inline]
fn with_prefill_tiles(needed: usize, f: impl FnOnce(&mut [f32])) {
    if needed == 0 {
        f(&mut []);
        return;
    }
    PREFILL_TILE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buf) => {
            if buf.len() < needed {
                buf.resize(needed, 0.0);
            }
            f(&mut buf[..needed]);
            if buf.capacity() > PREFILL_TLS_MAX_RETAIN_ELEMS
                && needed <= PREFILL_TLS_MAX_RETAIN_ELEMS / 4
            {
                buf.truncate(needed);
                buf.shrink_to(needed);
            }
        }
        Err(err) => {
            peregrine_io::note_advisory_err("prefill tile scratch re-entered", &err);
            let mut tmp = vec![0.0f32; needed];
            f(&mut tmp);
        }
    });
}

/// Pre-quantized activations owned once per matmul dispatch (or shared between
/// fused `gate` + `up` projections in `mlp.rs`). Eliminates redundant per-worker
/// `qrow_i8` work and per-chunk heap allocations.
pub(crate) struct QuantAct {
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
    pub row_sums: Option<Vec<i32>>,
    pub group_sx: Option<Vec<i32>>,
}

/// Round an output-tile size up to a multiple of 16 `f32`s (64 B cache line).
#[inline]
pub(crate) fn align16(n: usize) -> usize {
    (n.max(16) + 15) & !15
}

/// Choose an output-row tile size aligned to 16 `f32`s (64 B cache line) that
/// yields dynamic-stealing headroom across hybrid P/E workers while staying L2-friendly.
#[inline]
pub(crate) fn output_tile_size(o: usize) -> usize {
    let w = peregrine_par::par_workers().max(1);
    align16(o.div_ceil(w.saturating_mul(4))).min(256)
}

/// The quantized formats the compute path supports. F32 is rejected at load, so
/// it is deliberately *unrepresentable* here — this makes `apply`/`dequant`
/// exhaustive with no `unreachable!`/panic branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFmt {
    Int8,
    Int4,
    Int4Grouped,
    Int2,
    /// int3 with per-group scales, group 64 (colibrì fmt 5) — 3.5 bits/weight.
    Int3G64,
    /// **affine** int2 with a scale *and* zero-point per 64-value group, the two
    /// interleaved in the scale array as `[s, z]`. 3.0 bits/weight effective
    /// (the two f32 per group cost a full bit/weight on top of the payload).
    /// Unlike
    /// [`QuantFmt::Int2`] all four levels carry weight, because the bias is the
    /// group's own zero-point rather than a fixed `-2`.
    Int2G64,
}

impl QuantFmt {
    /// Narrow a detected container format to a computable one. `F32` (a tensor
    /// with no `.qs` scale sibling) and `Unknown` (a payload matching no
    /// container for the requested shape) have no quantized compute path.
    pub fn from_qt(f: QtFmt) -> Option<QuantFmt> {
        match f {
            QtFmt::Int8 => Some(QuantFmt::Int8),
            QtFmt::Int4 => Some(QuantFmt::Int4),
            QtFmt::Int4Grouped => Some(QuantFmt::Int4Grouped),
            QtFmt::Int2 => Some(QuantFmt::Int2),
            QtFmt::Int3G64 => Some(QuantFmt::Int3G64),
            QtFmt::Int2G64 => Some(QuantFmt::Int2G64),
            QtFmt::F32 | QtFmt::Unknown => None,
        }
    }
}

/// A VRAM-resident copy of a weight, when one exists. Uninhabited without the
/// `cuda` feature, so `Option<DevMatrix>` costs nothing and every non-cuda
/// build proves at compile time that no device path can be taken.
#[cfg(feature = "cuda")]
pub type DevMatrix = peregrine_cuda::GpuMatrix;
#[cfg(not(feature = "cuda"))]
pub type DevMatrix = std::convert::Infallible;

/// The landing buffer for a quantized payload: page-aligned when the caller
/// wants the GPU lane (see [`QtWeight::load_aligned`]), a plain `Vec` otherwise.
///
/// An aligned allocation that fails degrades to the `Vec`. Losing the pinned
/// lane is a performance outcome; it must never fail a model load.
fn landing(nb: usize, aligned: bool) -> Bytes {
    if aligned {
        if let Some(buf) = peregrine_io::AlignedBuf::with_capacity(nb) {
            return Bytes::Aligned {
                buf,
                head: 0,
                len: nb,
            };
        }
        peregrine_io::note_advisory_err(
            "aligned landing buffer for the GPU lane",
            &"allocation failed; using a pageable Vec",
        );
    }
    Bytes::Vec(vec![0u8; nb])
}

/// One quantized weight matrix `[O, I]`.
///
/// `fmt`/`o`/`i` are public because loaders and test-support build weights
/// field-by-field across modules, but they are part of the invariant with
/// the private `q`/`scale` buffers (`q` holds exactly `o` rows of the
/// format's packed pitch, `scale` exactly the per-row/grouped counts the
/// format implies). Mutating them after construction desyncs the weight;
/// `dequant_row_into` asserts the invariant rather than indexing on faith.
pub struct QtWeight {
    pub fmt: QuantFmt,
    pub o: usize,
    pub i: usize,
    /// packed weight bytes: int8 as u8 (reinterpreted), int4 as nibbles, int2 as
    /// 2-bit fields (4/byte). A [`Bytes`] region so a streamed expert can own its
    /// O_DIRECT aligned DMA buffer directly (zero-copy); resident loads use a plain
    /// `Vec`. Every kernel reads it as `&[u8]` via `Deref`, so the shape is invisible
    /// to the compute path.
    q: Bytes,
    /// scales: `O` per-row (int8/int4/int2) or `O*ceil(I/gs)` grouped (fmt 4),
    /// laid out `scale[o*ng + g]`
    scale: Vec<f32>,
    /// group size for [`QtFmt::Int4Grouped`] (weights per shared scale), else 0
    pub(crate) gs: usize,
    /// A VRAM-resident copy, when this weight was uploaded ([`Self::upload_to_device`]).
    /// Consulted only at `s_n == 1` — decode — where the device GEMV both wins
    /// on time and keeps f32 throughout; batched shapes stay on the CPU path,
    /// which is already parallel over output rows.
    dev: Option<DevMatrix>,
}

thread_local! {
    /// Per-thread activation-quantization scratch, reused across every
    /// `apply_vec` chunk this thread runs. The buffers only grow (to the
    /// largest shape seen); contents are fully rewritten by `qrow_i8`
    /// before every read, so reuse cannot change a value — it removes two
    /// allocations per chunk per matmul (the decode path alone issued
    /// ~10⁴ per token at resident shapes).
    static QUANT_SCRATCH: std::cell::RefCell<(Vec<i8>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// `COLI_ACT_F32=1`: compute quantized matmuls against **f32** activations
/// instead of the int8 ones `qrow_i8` produces ([`QtWeight::apply_vec_f32_act`]).
///
/// A `OnceLock` here rather than a build-time read, against this repo's usual
/// preference, and the reason is specific: this is a measurement knob with no
/// config plumbed to the matmul hot path, and the one harness that A/Bs it —
/// `peregrine flip-rate` — already runs each arm in its own **process**
/// (`--candidate-env`, built precisely because latched knobs cannot be
/// toggled in-process). So the latch cannot produce the vacuous same-arm
/// comparison it produces for serving knobs.
fn act_f32() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("COLI_ACT_F32").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

impl QtWeight {
    /// Build from already-quantized per-row data (also the test constructor).
    /// For grouped-int4 use [`Self::new_grouped`].
    pub fn new(
        fmt: QuantFmt,
        o: usize,
        i: usize,
        q: impl Into<Bytes>,
        scale: Vec<f32>,
    ) -> QtWeight {
        // A real `assert!`: a grouped-int4 reaching `new` (gs=0) would
        // silently run the wrong layout in release, where `debug_assert!` is off.
        assert!(
            matches!(
                fmt,
                QuantFmt::Int8
                    | QuantFmt::Int4
                    | QuantFmt::Int2
                    | QuantFmt::Int3G64
                    | QuantFmt::Int2G64
            ),
            "QtWeight::new is for formats with an implicit group layout (got {fmt:?}); \
             use new_grouped for grouped int4, whose group size is a runtime value"
        );
        QtWeight {
            fmt,
            o,
            i,
            q: q.into(),
            scale,
            gs: 0,
            dev: None,
        }
    }

    /// Build a grouped-int4 weight: `scale` holds `o*ceil(i/gs)` entries laid out
    /// `scale[o*ng + g]`.
    pub fn new_grouped(
        o: usize,
        i: usize,
        q: impl Into<Bytes>,
        scale: Vec<f32>,
        gs: usize,
    ) -> QtWeight {
        // A real `assert!`: `gs=0` panics downstream in release (`div_ceil(0)`)
        // and a non-multiple-of-16 gs quietly breaks nibble alignment (wrong
        // numbers) — neither should depend on the caller having built debug.
        assert!(
            gs > 0 && gs.is_multiple_of(16),
            "grouped-int4 gs must be a positive multiple of 16"
        );
        QtWeight {
            fmt: QuantFmt::Int4Grouped,
            o,
            i,
            q: q.into(),
            scale,
            gs,
            dev: None,
        }
    }

    /// Load a container weight `[O, I]` (`name` + `name.qs`) from a model dir.
    pub fn load(st: &SafeTensors, name: &str, o: usize, i: usize) -> Result<QtWeight, Error> {
        Self::load_from(&TensorReader::new(st), name, o, i)
    }

    /// [`Self::load`], but the quantized payload lands in a **page-aligned**
    /// buffer instead of a `Vec`.
    ///
    /// That single difference is the whole disk→GPU lane. An aligned buffer is
    /// what [`crate::pinned`]'s hook registers with CUDA, so io_uring DMAs the
    /// weight straight into memory the GPU can DMA out of: no userspace copy,
    /// and no pageable bounce inside the driver. Pair it with
    /// `GpuExpert::upload_int4_async`.
    ///
    /// Only worth asking for when the bytes are bound for VRAM as-is. A weight
    /// that will be dequantized on the host gains nothing — the f32 the GPU
    /// receives is computed, not read, so no read can land in the pinned buffer.
    pub fn load_aligned(
        st: &SafeTensors,
        name: &str,
        o: usize,
        i: usize,
    ) -> Result<QtWeight, Error> {
        Self::load_into(&TensorReader::new(st), name, o, i, true)
    }

    pub(crate) fn load_from(
        st: &TensorReader<'_>,
        name: &str,
        o: usize,
        i: usize,
    ) -> Result<QtWeight, Error> {
        Self::load_into(st, name, o, i, false)
    }

    fn load_into(
        st: &TensorReader<'_>,
        name: &str,
        o: usize,
        i: usize,
        aligned: bool,
    ) -> Result<QtWeight, Error> {
        let info = QtInfo::detect(st.index, name, o as i64, i as i64);
        let fmt = match QuantFmt::from_qt(info.fmt) {
            Some(f) => f,
            None if info.fmt == QtFmt::Unknown => {
                return Err(Error::Format(format!(
                    "weight '{name}': {} bytes match no quantized container for [{o},{i}] \
                     (truncated tensor, or the shape disagrees with the checkpoint)",
                    st.index.uncompressed_nbytes(name).unwrap_or(0)
                )))
            }
            None => {
                return Err(Error::Format(format!(
                    "weight '{name}': no `.qs` scale sibling (runtime-f32 weights are not \
                     supported on the quantized expert path)"
                )))
            }
        };
        let nb = match fmt {
            QuantFmt::Int8 => o * i,
            QuantFmt::Int4 | QuantFmt::Int4Grouped => o * (i.div_ceil(2)),
            QuantFmt::Int2 => o * (i.div_ceil(4)),
            QuantFmt::Int3G64 => {
                o * i.div_ceil(peregrine_core::pack::I3_GROUP)
                    * peregrine_core::pack::I3_GROUP_BYTES
            }
            QuantFmt::Int2G64 => {
                o * i.div_ceil(peregrine_core::pack::I2G_GROUP)
                    * peregrine_core::pack::I2G_GROUP_BYTES
            }
        };
        let mut q = landing(nb, aligned);
        {
            // Both landing shapes are writable; `as_mut_slice` is `Option` only
            // because the shared/view variants exist, and `landing` builds
            // neither.
            let Some(b) = q.as_mut_slice() else {
                return Err(Error::Format(format!(
                    "weight '{name}': landing buffer is not writable"
                )));
            };
            st.read_raw(name, b)?;
        }
        // The scales are a few KB against a multi-MB payload, so they stay a
        // plain `Vec`: pinning them would cost a page-table walk to save a
        // bounce the driver does in microseconds.
        let mut scale = vec![0f32; info.scale_count as usize];
        st.read_f32(&format!("{name}.qs"), &mut scale)?;
        Ok(QtWeight {
            fmt,
            o,
            i,
            q,
            scale,
            gs: info.gs as usize,
            dev: None,
        })
    }

    /// Whether the quantized payload sits in pinned memory — i.e. whether it
    /// can be the source of an async H2D copy. True only for a weight loaded
    /// through [`Self::load_aligned`] on a build where the pin hook is installed
    /// and the driver accepted the buffer.
    pub fn is_pinned(&self) -> bool {
        self.q.is_pinned()
    }

    /// Raw quantized payload: `(packed_bytes, per_row_scales)`. Lets the
    /// scheduler serialize a resident expert to a disk blob and reconstruct it
    /// after streaming (`QtWeight::new`).
    pub fn raw(&self) -> (&[u8], &[f32]) {
        (&self.q[..], &self.scale)
    }

    /// `q` viewed as int8 (only meaningful for [`QuantFmt::Int8`]). `u8` and `i8`
    /// are both `Pod` with identical layout, so `bytemuck` reinterprets the slice
    /// with no `unsafe` and no copy.
    fn as_i8(&self) -> &[i8] {
        bytemuck::cast_slice::<u8, i8>(&self.q[..])
    }

    /// `(bytes per weight row, scales per weight row)` — the row pitch an output-row
    /// window slices on. All computable formats are supported; returns `None` only
    /// for a malformed `Int4Grouped` weight with `gs == 0`.
    pub(crate) fn row_pitch(&self) -> Option<(usize, usize)> {
        match self.fmt {
            QuantFmt::Int8 => Some((self.i, 1)),
            QuantFmt::Int4 => Some((self.i.div_ceil(2), 1)),
            QuantFmt::Int4Grouped => (self.gs > 0).then(|| (self.i.div_ceil(2), self.i.div_ceil(self.gs))),
            QuantFmt::Int2 => Some((self.i.div_ceil(4), 1)),
            QuantFmt::Int3G64 => {
                let ng = self.i.div_ceil(peregrine_core::pack::I3_GROUP);
                Some((ng * peregrine_core::pack::I3_GROUP_BYTES, ng))
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP};
                let ng = self.i.div_ceil(I2G_GROUP);
                Some((ng * I2G_GROUP_BYTES, ng * I2G_SCALES_PER_GROUP))
            }
        }
    }

    /// Quantize `s_n` rows of `x[s_n, self.i]` once before parallel dispatch,
    /// fusing per-row integer sums (`qrow_i8_with_sum`) or per-group integer sums
    /// (`sum_i8_groups`) so worker chunks never re-quantize `x` or sum `x` per row.
    pub(crate) fn quantize_input(&self, x: &[f32], s_n: usize) -> QuantAct {
        let i_n = self.i;
        let mut xq = vec![0i8; s_n * i_n];
        let mut sx = vec![0f32; s_n];
        let (row_sums, group_sx) = match self.fmt {
            QuantFmt::Int8 | QuantFmt::Int4 => {
                let mut rs = vec![0i32; s_n];
                for s in 0..s_n {
                    let (sc, sum) = qrow_i8_with_sum(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                    sx[s] = sc;
                    rs[s] = sum;
                }
                (Some(rs), None)
            }
            QuantFmt::Int4Grouped => {
                for s in 0..s_n {
                    sx[s] = qrow_i8(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                }
                // For `s_n >= 4`, `matmul_i4g_gemm_into_with_sx` computes
                // `group_sx` into a reusable stack/TLS buffer. For decode
                // (`s_n < 4`), hoisting `group_sx` here lets every output-row
                // window call `dot_i4i8_grouped_with_sx` with zero redundant
                // `sum_i8`.
                let gsx = if self.gs > 0 && (self.gs & 1 == 0) && s_n < 4 && i_n > 0 {
                    let ng = i_n.div_ceil(self.gs);
                    let mut buf = vec![0i32; s_n * ng];
                    for s in 0..s_n {
                        sum_i8_groups(
                            &xq[s * i_n..s * i_n + i_n],
                            self.gs,
                            &mut buf[s * ng..s * ng + ng],
                        );
                    }
                    Some(buf)
                } else {
                    None
                };
                (None, gsx)
            }
            QuantFmt::Int2 => {
                for s in 0..s_n {
                    sx[s] = qrow_i8(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                }
                (None, None)
            }
            QuantFmt::Int3G64 => {
                let ng = i_n.div_ceil(peregrine_core::pack::I3_GROUP);
                let mut gsx = vec![0i32; s_n * ng];
                for s in 0..s_n {
                    let xr = &x[s * i_n..s * i_n + i_n];
                    let qr = &mut xq[s * i_n..s * i_n + i_n];
                    sx[s] = qrow_i8(xr, qr);
                    if i_n > 0 {
                        sum_i8_groups(
                            qr,
                            peregrine_core::pack::I3_GROUP,
                            &mut gsx[s * ng..s * ng + ng],
                        );
                    }
                }
                (None, Some(gsx))
            }
            QuantFmt::Int2G64 => {
                let ng = i_n.div_ceil(peregrine_core::pack::I2G_GROUP);
                let mut gsx = vec![0i32; s_n * ng];
                for s in 0..s_n {
                    let xr = &x[s * i_n..s * i_n + i_n];
                    let qr = &mut xq[s * i_n..s * i_n + i_n];
                    sx[s] = qrow_i8(xr, qr);
                    if i_n > 0 {
                        sum_i8_groups(
                            qr,
                            peregrine_core::pack::I2G_GROUP,
                            &mut gsx[s * ng..s * ng + ng],
                        );
                    }
                }
                (None, Some(gsx))
            }
        };
        QuantAct {
            xq,
            sx,
            row_sums,
            group_sx,
        }
    }

    /// Apply output rows `rows` against pre-quantized activations `act`, writing
    /// a contiguous `[s_n, rows.len()]` tile into `y`. Uses the register-blocked
    /// `matmul_{q,i4,i4g}_gemm_into` kernels and hoisted `*_with_sx` dot kernels.
    pub(crate) fn apply_o_range_quant(
        &self,
        rows: std::ops::Range<usize>,
        s_n: usize,
        act: &QuantAct,
        y: &mut [f32],
    ) {
        let o_len = rows.end.saturating_sub(rows.start);
        if s_n == 0 || o_len == 0 {
            return;
        }
        let Some((rb, sp)) = self.row_pitch() else {
            y[..s_n * o_len].fill(0.0);
            return;
        };
        let q = &self.q[rows.start * rb..rows.end * rb];
        let sc = &self.scale[rows.start * sp..rows.end * sp];
        let i_n = self.i;
        let aq = ActQuant {
            xq: &act.xq[..s_n * i_n],
            sx: &act.sx[..s_n],
            row_sums: act.row_sums.as_deref().map(|rs| &rs[..s_n]),
        };
        match self.fmt {
            QuantFmt::Int8 => matmul_q_gemm_into(
                GemmOut::contiguous(y, o_len),
                aq,
                bytemuck::cast_slice::<u8, i8>(q),
                sc,
                MatShape::new(s_n, i_n, o_len),
            ),
            QuantFmt::Int4 => matmul_i4_gemm_into(
                GemmOut::contiguous(y, o_len),
                aq,
                q,
                sc,
                MatShape::new(s_n, i_n, o_len),
            ),
            QuantFmt::Int4Grouped => {
                if s_n < 4 {
                    if let Some(gsx) = act.group_sx.as_deref() {
                        let ng = i_n.div_ceil(self.gs);
                        for o in 0..o_len {
                            let w = &q[o * rb..o * rb + rb];
                            let sco = &sc[o * ng..o * ng + ng];
                            for s in 0..s_n {
                                let d = dot_i4i8_grouped_with_sx(
                                    w,
                                    &aq.xq[s * i_n..s * i_n + i_n],
                                    &gsx[s * ng..s * ng + ng],
                                    sco,
                                    i_n,
                                    self.gs,
                                );
                                y[s * o_len + o] = d * aq.sx[s];
                            }
                        }
                        return;
                    }
                }
                let needed = if self.gs > 0 && (self.gs & 1 == 0) && i_n > 0 {
                    s_n.checked_mul(i_n.div_ceil(self.gs))
                } else {
                    Some(0)
                };
                if let Some(gsx_len) = needed {
                    with_i4g_gsx(gsx_len, |gsx| {
                        matmul_i4g_gemm_into_with_sx(
                            GemmOut::contiguous(y, o_len),
                            aq,
                            q,
                            sc,
                            MatShape::new(s_n, i_n, o_len),
                            self.gs,
                            gsx,
                        );
                    });
                } else {
                    y[..s_n * o_len].fill(0.0);
                }
            }
            QuantFmt::Int2 => {
                for o in 0..o_len {
                    let w = &q[o * rb..o * rb + rb];
                    let sco = sc[o];
                    for s in 0..s_n {
                        let d = dot_i2i8(w, &aq.xq[s * i_n..s * i_n + i_n], i_n) as f32;
                        y[s * o_len + o] = d * sco * aq.sx[s];
                    }
                }
            }
            QuantFmt::Int3G64 => {
                let ng = i_n.div_ceil(peregrine_core::pack::I3_GROUP);
                let gsx = act.group_sx.as_deref();
                for o in 0..o_len {
                    let w = &q[o * rb..o * rb + rb];
                    let sco = &sc[o * ng..o * ng + ng];
                    for s in 0..s_n {
                        let xs = &aq.xq[s * i_n..s * i_n + i_n];
                        let d = match gsx {
                            Some(g) => dot_i3i8_g64_with_sx(w, xs, &g[s * ng..s * ng + ng], sco, i_n),
                            None => dot_i3i8_g64(w, xs, sco, i_n),
                        };
                        y[s * o_len + o] = d * aq.sx[s];
                    }
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{I2G_GROUP, I2G_SCALES_PER_GROUP};
                let ng = i_n.div_ceil(I2G_GROUP);
                let sw = ng * I2G_SCALES_PER_GROUP;
                let gsx = act.group_sx.as_deref();
                for o in 0..o_len {
                    let w = &q[o * rb..o * rb + rb];
                    let sco = &sc[o * sw..o * sw + sw];
                    for s in 0..s_n {
                        let xs = &aq.xq[s * i_n..s * i_n + i_n];
                        let d = match gsx {
                            Some(g) => dot_i2i8_g64_with_sx(w, xs, &g[s * ng..s * ng + ng], sco, i_n),
                            None => dot_i2i8_g64(w, xs, sco, i_n),
                        };
                        y[s * o_len + o] = d * aq.sx[s];
                    }
                }
            }
        }
    }

    /// [`Self::apply`] restricted to output rows `rows`, for a **single** activation
    /// row. `y` receives exactly `rows.len()` floats.
    ///
    /// Weights are `[O, I]` row-major, so an output-row range is a contiguous slice
    /// of both the packed bytes and the scales — the window is a borrow, never a
    /// copy, and each row's dot is the same one the full-matrix path computes.
    #[cfg(test)]
    fn apply_window(
        &self,
        rows: std::ops::Range<usize>,
        x: &[f32],
        act: peregrine_kernels::ActScratch<'_>,
        y: &mut [f32],
    ) {
        let o_len = rows.end.saturating_sub(rows.start);
        if o_len == 0 {
            return;
        }
        let Some((rb, sp)) = self.row_pitch() else {
            return;
        };
        let i_n = self.i;
        let q = &self.q[rows.start * rb..rows.end * rb];
        let sc = &self.scale[rows.start * sp..rows.end * sp];
        let sx_val = qrow_i8(&x[..i_n], &mut act.xq[..i_n]);
        act.sx[0] = sx_val;
        let aq = ActQuant {
            xq: &act.xq[..i_n],
            sx: &act.sx[..1],
            row_sums: None,
        };
        match self.fmt {
            QuantFmt::Int8 => matmul_q_gemm_into(
                GemmOut::contiguous(y, o_len),
                aq,
                bytemuck::cast_slice::<u8, i8>(q),
                sc,
                MatShape::new(1, i_n, o_len),
            ),
            QuantFmt::Int4 => matmul_i4_gemm_into(
                GemmOut::contiguous(y, o_len),
                aq,
                q,
                sc,
                MatShape::new(1, i_n, o_len),
            ),
            QuantFmt::Int4Grouped => {
                let needed = if self.gs > 0 && (self.gs & 1 == 0) && i_n > 0 {
                    i_n.div_ceil(self.gs)
                } else {
                    0
                };
                with_i4g_gsx(needed, |gsx| {
                    matmul_i4g_gemm_into_with_sx(
                        GemmOut::contiguous(y, o_len),
                        aq,
                        q,
                        sc,
                        MatShape::new(1, i_n, o_len),
                        self.gs,
                        gsx,
                    );
                });
            }
            QuantFmt::Int2 => {
                for (o, dst) in y[..o_len].iter_mut().enumerate() {
                    let w = &q[o * rb..o * rb + rb];
                    *dst = dot_i2i8(w, &act.xq[..i_n], i_n) as f32 * sc[o] * sx_val;
                }
            }
            QuantFmt::Int3G64 => {
                let ng = i_n.div_ceil(peregrine_core::pack::I3_GROUP);
                let mut gsx = vec![0i32; ng];
                if i_n > 0 {
                    sum_i8_groups(&act.xq[..i_n], peregrine_core::pack::I3_GROUP, &mut gsx);
                }
                for (o, dst) in y[..o_len].iter_mut().enumerate() {
                    let w = &q[o * rb..o * rb + rb];
                    let sco = &sc[o * ng..o * ng + ng];
                    *dst = dot_i3i8_g64_with_sx(w, &act.xq[..i_n], &gsx, sco, i_n) * sx_val;
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{I2G_GROUP, I2G_SCALES_PER_GROUP};
                let ng = i_n.div_ceil(I2G_GROUP);
                let sw = ng * I2G_SCALES_PER_GROUP;
                let mut gsx = vec![0i32; ng];
                if i_n > 0 {
                    sum_i8_groups(&act.xq[..i_n], I2G_GROUP, &mut gsx);
                }
                for (o, dst) in y[..o_len].iter_mut().enumerate() {
                    let w = &q[o * rb..o * rb + rb];
                    let sco = &sc[o * sw..o * sw + sw];
                    *dst = dot_i2i8_g64_with_sx(w, &act.xq[..i_n], &gsx, sco, i_n) * sx_val;
                }
            }
        }
    }

    /// `y[s_n, O] = apply(self, x[s_n, I])`. Caller provides int8 activation
    /// scratch `xq[s_n*I]`, per-row scale scratch `sx[s_n]`, and output `y`.
    pub fn apply(&self, x: &[f32], s_n: usize, xq: &mut [i8], sx: &mut [f32], y: &mut [f32]) {
        if s_n == 0 || self.o == 0 {
            return;
        }
        let i_n = self.i;
        let o_n = self.o;
        match self.fmt {
            QuantFmt::Int8 | QuantFmt::Int4 => {
                let mut rs_stack = [0i32; 64];
                let mut rs_heap;
                let row_sums: &mut [i32] = if s_n <= 64 {
                    &mut rs_stack[..s_n]
                } else {
                    rs_heap = vec![0i32; s_n];
                    &mut rs_heap[..s_n]
                };
                for s in 0..s_n {
                    let (sc, sum) = qrow_i8_with_sum(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                    sx[s] = sc;
                    row_sums[s] = sum;
                }
                let aq = ActQuant {
                    xq: &xq[..s_n * i_n],
                    sx: &sx[..s_n],
                    row_sums: Some(row_sums),
                };
                if self.fmt == QuantFmt::Int8 {
                    matmul_q_gemm_into(
                        GemmOut::contiguous(y, o_n),
                        aq,
                        self.as_i8(),
                        &self.scale,
                        MatShape::new(s_n, i_n, o_n),
                    );
                } else {
                    matmul_i4_gemm_into(
                        GemmOut::contiguous(y, o_n),
                        aq,
                        &self.q[..],
                        &self.scale,
                        MatShape::new(s_n, i_n, o_n),
                    );
                }
            }
            QuantFmt::Int4Grouped => {
                for s in 0..s_n {
                    sx[s] = qrow_i8(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                }
                let aq = ActQuant {
                    xq: &xq[..s_n * i_n],
                    sx: &sx[..s_n],
                    row_sums: None,
                };
                let needed = if self.gs > 0 && (self.gs & 1 == 0) && i_n > 0 {
                    s_n.checked_mul(i_n.div_ceil(self.gs))
                } else {
                    Some(0)
                };
                if let Some(gsx_len) = needed {
                    with_i4g_gsx(gsx_len, |gsx| {
                        matmul_i4g_gemm_into_with_sx(
                            GemmOut::contiguous(y, o_n),
                            aq,
                            &self.q[..],
                            &self.scale,
                            MatShape::new(s_n, i_n, o_n),
                            self.gs,
                            gsx,
                        );
                    });
                } else {
                    y[..s_n * o_n].fill(0.0);
                }
            }
            QuantFmt::Int2 => {
                for s in 0..s_n {
                    sx[s] = qrow_i8(
                        &x[s * i_n..s * i_n + i_n],
                        &mut xq[s * i_n..s * i_n + i_n],
                    );
                }
                let rb = i_n.div_ceil(4);
                for o in 0..o_n {
                    let w = &self.q[o * rb..o * rb + rb];
                    let sc = self.scale[o];
                    for s in 0..s_n {
                        let d = dot_i2i8(w, &xq[s * i_n..s * i_n + i_n], i_n) as f32;
                        y[s * o_n + o] = d * sc * sx[s];
                    }
                }
            }
            QuantFmt::Int3G64 => {
                let ng = i_n.div_ceil(peregrine_core::pack::I3_GROUP);
                let mut gsx = vec![0i32; s_n * ng];
                for s in 0..s_n {
                    let xr = &x[s * i_n..s * i_n + i_n];
                    let qr = &mut xq[s * i_n..s * i_n + i_n];
                    sx[s] = qrow_i8(xr, qr);
                    if i_n > 0 {
                        sum_i8_groups(
                            qr,
                            peregrine_core::pack::I3_GROUP,
                            &mut gsx[s * ng..s * ng + ng],
                        );
                    }
                }
                let rb = ng * peregrine_core::pack::I3_GROUP_BYTES;
                for o in 0..o_n {
                    let w = &self.q[o * rb..o * rb + rb];
                    let sc = &self.scale[o * ng..o * ng + ng];
                    for s in 0..s_n {
                        let d = dot_i3i8_g64_with_sx(
                            w,
                            &xq[s * i_n..s * i_n + i_n],
                            &gsx[s * ng..s * ng + ng],
                            sc,
                            i_n,
                        );
                        y[s * o_n + o] = d * sx[s];
                    }
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP};
                let ng = i_n.div_ceil(I2G_GROUP);
                let mut gsx = vec![0i32; s_n * ng];
                for s in 0..s_n {
                    let xr = &x[s * i_n..s * i_n + i_n];
                    let qr = &mut xq[s * i_n..s * i_n + i_n];
                    sx[s] = qrow_i8(xr, qr);
                    if i_n > 0 {
                        sum_i8_groups(qr, I2G_GROUP, &mut gsx[s * ng..s * ng + ng]);
                    }
                }
                let rb = ng * I2G_GROUP_BYTES;
                let sw = ng * I2G_SCALES_PER_GROUP;
                for o in 0..o_n {
                    let w = &self.q[o * rb..o * rb + rb];
                    let sc = &self.scale[o * sw..o * sw + sw];
                    for s in 0..s_n {
                        let d = dot_i2i8_g64_with_sx(
                            w,
                            &xq[s * i_n..s * i_n + i_n],
                            &gsx[s * ng..s * ng + ng],
                            sc,
                            i_n,
                        );
                        y[s * o_n + o] = d * sx[s];
                    }
                }
            }
        }
    }

    /// Allocating convenience over [`Self::apply`]. Output rows are independent, so
    /// the matmul runs as batched row-chunks on the persistent compute pool above
    /// `PAR_MATMUL_MIN` — each chunk does one batched `apply` with its own quantized
    /// scratch, so the result is bit-identical to the serial whole-matrix call
    /// (guarded by `apply_vec_parallel_matches_serial`). Serial below the gate or
    /// when nested (e.g. an expert matmul inside a parallel MoE), so no
    /// oversubscription. This parallelizes every projection, lm_head, and expert.
    /// Upload this weight to `device` if it is per-row int4 and fits the
    /// device's free VRAM with `headroom` to spare. Returns whether it landed.
    ///
    /// Only per-row int4 (`fmt = 2`) uploads raw; every other format would be
    /// dequantized to f32 on the way, costing 8x the VRAM for the same weight,
    /// so those are declined rather than silently made expensive. Idempotent:
    /// an already-resident weight reports `true` without re-uploading.
    #[cfg(feature = "cuda")]
    pub fn upload_to_device(&mut self, device: i32, headroom: usize) -> Result<bool, Error> {
        if self.dev.is_some() {
            return Ok(true);
        }
        if self.fmt != QuantFmt::Int4 {
            return Ok(false);
        }
        let need = self.packed_bytes();
        let (free, _) = peregrine_cuda::mem_info(device)?;
        if free < need.saturating_add(headroom) {
            return Ok(false);
        }
        self.dev = Some(peregrine_cuda::GpuMatrix::upload_int4(
            device,
            &self.q[..],
            &self.scale,
            self.o,
            self.i,
        )?);
        Ok(true)
    }

    /// Without the backend there is no device to upload to, so this is always
    /// `false`. Split per-config rather than cfg'd inside one body: it keeps
    /// the parameters honestly unused here instead of needing a suppression.
    #[cfg(not(feature = "cuda"))]
    pub fn upload_to_device(&mut self, _device: i32, _headroom: usize) -> Result<bool, Error> {
        Ok(false)
    }

    /// Packed bytes this weight occupies in RAM — the denominator for "how
    /// much of the model is on the device".
    pub fn packed_bytes(&self) -> usize {
        self.q.len() + 4 * self.scale.len()
    }

    /// Bytes this weight occupies in VRAM (0 when it is not resident).
    pub fn device_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.dev.as_ref().map_or(0, |d| d.bytes())
        }
        // Without the backend `DevMatrix` is uninhabited, so this arm is
        // unreachable by construction — and reading the field here is what
        // proves it, rather than leaving a never-read field behind.
        #[cfg(not(feature = "cuda"))]
        {
            self.dev.as_ref().map_or(0, |d| match *d {})
        }
    }

    /// [`Self::apply_vec`] into a caller-owned `[s_n * o]` buffer — the
    /// allocation-free form for hot loops that reuse an output workspace
    /// across layers/calls. Bit-identical to `apply_vec` (same kernels, same
    /// dispatch); `out` shorter than `s_n * o` is a contract violation.
    pub fn apply_vec(&self, x: &[f32], s_n: usize) -> Vec<f32> {
        let mut y = vec![0f32; s_n * self.o];
        self.apply_vec_into(x, s_n, &mut y);
        y
    }

    pub fn apply_vec_into(&self, x: &[f32], s_n: usize, out: &mut [f32]) {
        assert!(
            out.len() >= s_n * self.o,
            "apply_vec_into: output holds {} floats, shape needs {}",
            out.len(),
            s_n * self.o
        );
        // Decode against a VRAM-resident weight: the device GEMV is both faster
        // (measured 6.7x on a real layer shape) and more accurate (f32
        // throughout, rms 1.1e-7 vs the CPU path's 3.0e-3 — this path never
        // quantizes activations). Only `s_n == 1`: batched shapes take the WMMA
        // kernels or the CPU's output-row split, both already efficient there.
        // A device failure falls back rather than failing the request.
        #[cfg(feature = "cuda")]
        if s_n == 1 {
            if let Some(d) = &self.dev {
                match d.matvec(x) {
                    Ok(y) => {
                        out[..y.len()].copy_from_slice(&y);
                        return;
                    }
                    Err(e) => peregrine_io::note_advisory_err("device matvec (CPU fallback)", &e),
                }
            }
        }
        // Measurement-only escape from activation quantization (`COLI_ACT_F32=1`).
        // Never a serving path — it dequantizes a weight row per output and dots
        // in f32, which is correct and slow. See [`Self::apply_vec_f32_act`].
        if act_f32() {
            self.apply_vec_f32_act(x, s_n, out);
            return;
        }
        let y = &mut out[..s_n * self.o];
        // Quantize `x` ONCE before parallel dispatch (eliminates 12x redundant
        // `qrow_i8` calls and per-worker heap allocations on decode & prefill).
        let act = self.quantize_input(x, s_n);
        let mac_gate = self.i.saturating_mul(self.o) >= 1 << 20 && self.row_pitch().is_some();
        if s_n == 1 && mac_gate && self.o >= 32 {
            // Decode (`s_n == 1`): split `o_n` into cache-line-aligned (16-float)
            // tiles with dynamic stealing across hybrid P/E workers. Zero extra
            // buffers and zero redundant `qrow_i8` calls.
            let tile = output_tile_size(self.o);
            let full_tiles = self.o / tile;
            if full_tiles >= 2 {
                let (y_full, y_tail) = y.split_at_mut(full_tiles * tile);
                peregrine_par::par_rows_mut(y_full, tile, full_tiles, 2, |ti, y_chunk| {
                    let o0 = ti * tile;
                    self.apply_o_range_quant(o0..o0 + tile, 1, &act, y_chunk);
                });
                if !y_tail.is_empty() {
                    self.apply_o_range_quant(full_tiles * tile..self.o, 1, &act, y_tail);
                }
                return;
            }
            self.apply_o_range_quant(0..self.o, 1, &act, y);
            return;
        }
        // Prefill / multi-row (`s_n > 1`): split on `o_n` (multiples of 16 for
        // 64 B cache lines — NOT `s_n`), so every thread streams only its slice
        // of the weight matrix from DRAM once while sharing `act.xq` in L2/L3.
        let mut gate = if mac_gate { 1 } else { usize::MAX };
        let probing = shape_dispatch_pre(self.fmt, self.o, self.i, s_n, &mut gate);
        let t0 = probing.map(|_| std::time::Instant::now());
        if gate <= s_n && self.o >= 32 && self.row_pitch().is_some() {
            let o_tile = output_tile_size(self.o);
            let n_tiles = self.o.div_ceil(o_tile);
            if n_tiles >= 2 {
                let o_n = self.o;
                // Under `#![forbid(unsafe_code)]`, `peregrine-par` exposes
                // contiguous `par_rows_mut` rather than strided 2D column views;
                // one reusable per-thread flat tile buffer eliminates all
                // `n_tiles` per-worker `part` Vec allocations and `par_map`'s
                // `Vec<Vec<f32>>` while keeping all tiles (incl. tail) parallel.
                if let Some(slot_len) = s_n.checked_mul(o_tile) {
                    if let Some(total) = n_tiles.checked_mul(slot_len) {
                        with_prefill_tiles(total, |tiled| {
                            peregrine_par::par_rows_mut(tiled, slot_len, n_tiles, 2, |ti, slot| {
                                let o0 = ti * o_tile;
                                let o1 = (o0 + o_tile).min(o_n);
                                let cols = o1 - o0;
                                self.apply_o_range_quant(
                                    o0..o1,
                                    s_n,
                                    &act,
                                    &mut slot[..s_n * cols],
                                );
                            });
                            for ti in 0..n_tiles {
                                let o0 = ti * o_tile;
                                let cols = (o0 + o_tile).min(o_n) - o0;
                                let part = &tiled[ti * slot_len..ti * slot_len + s_n * cols];
                                for s in 0..s_n {
                                    y[s * o_n + o0..s * o_n + o0 + cols]
                                        .copy_from_slice(&part[s * cols..(s + 1) * cols]);
                                }
                            }
                        });
                    } else {
                        self.apply_o_range_quant(0..self.o, s_n, &act, y);
                    }
                } else {
                    self.apply_o_range_quant(0..self.o, s_n, &act, y);
                }
            } else {
                self.apply_o_range_quant(0..self.o, s_n, &act, y);
            }
        } else {
            self.apply_o_range_quant(0..self.o, s_n, &act, y);
        }
        if let (Some(used_par), Some(t0)) = (probing, t0) {
            shape_dispatch_post(
                self.fmt,
                self.o,
                self.i,
                used_par,
                t0.elapsed().as_nanos() as u64,
            );
        }
    }

    /// The same matmul with **no activation quantization**: weights dequantized
    /// exactly, activations left in f32.
    ///
    /// Exists to answer a question the engine could not otherwise ask about
    /// itself. Every quantized matmul here computes int4/int8 weights against
    /// **int8 activations** (`qrow_i8`), so a container's served error has two
    /// sources — the weights it stores and the activations the kernel quantizes
    /// on the fly — and every quantization gate this repo has ever run measured
    /// their sum while attributing it to the weights alone. Flipping this knob
    /// holds the weights fixed and removes the activation term, so the two
    /// become separable: the difference between a gate run with it and without
    /// it *is* the activation contribution.
    ///
    /// Measured motivation: on one MLP shape the device's fp16-activation path
    /// sat 29x closer to an f32 truth than this crate's int8-activation path
    /// (1.09e-4 vs 3.18e-3 RMS), which is large enough to move a flip rate on
    /// its own and therefore large enough to have been silently inflating them.
    ///
    /// Deliberately unoptimized — a reference, not a kernel. It allocates a row
    /// buffer per output row and does f32 dots with no SIMD path; at GLM/Qwen
    /// widths expect it to be far slower than [`Self::apply_vec`]. That is the
    /// correct trade for a measurement instrument: a fast one would have to
    /// reintroduce the very approximations it exists to remove.
    fn apply_vec_f32_act(&self, x: &[f32], s_n: usize, y: &mut [f32]) {
        let mut row = vec![0f32; self.i];
        for o in 0..self.o {
            self.dequant_row_into(o, &mut row);
            for s in 0..s_n {
                let xr = &x[s * self.i..(s + 1) * self.i];
                // Same accumulation order as the reference dots elsewhere in
                // this file, so the only difference from `apply_vec` is the
                // activation precision — which is the whole point.
                y[s * self.o + o] = row.iter().zip(xr).map(|(w, v)| w * v).sum();
            }
        }
    }

    /// Dequantize a single output row `o` to f32 `[I]` — used by the MLA
    /// absorption path (`qt_addrow` / `qt_matvec_rows`), which reads individual
    /// `kv_b` rows rather than a batched matmul.
    pub fn dequant_row(&self, o: usize) -> Vec<f32> {
        let mut out = vec![0f32; self.i];
        self.dequant_row_into(o, &mut out);
        out
    }

    /// [`Self::dequant_row`] into a caller-owned buffer — the allocation-free
    /// form for hot loops. The MLA absorb core calls this once per (head,
    /// output element) per token per layer; allocating a fresh `Vec` each time
    /// cost on the order of a million allocations per decoded token, all of them
    /// re-deriving the same immutable weight.
    ///
    /// Direct f32 dot product `row(o) · x` without writing a dequantized row
    /// buffer to memory. Exact same arithmetic and order as `dequant_row_into`
    /// followed by left-to-right `dot`, used by MLA absorb decode.
    pub(crate) fn dot_row_f32(&self, o: usize, x: &[f32]) -> f32 {
        if o >= self.o || x.len() < self.i {
            return 0.0;
        }
        let i_n = self.i;
        let x = &x[..i_n];
        let mut acc = 0.0f32;
        match self.fmt {
            QuantFmt::Int8 => {
                let s = self.scale[o];
                let q = &self.as_i8()[o * i_n..o * i_n + i_n];
                for (&qi, &xi) in q.iter().zip(x) {
                    acc += (qi as f32 * s) * xi;
                }
            }
            QuantFmt::Int4 => {
                let s = self.scale[o];
                let rb = i_n.div_ceil(2);
                let q = &self.q[o * rb..o * rb + rb];
                let pairs = i_n / 2;
                for p in 0..pairs {
                    let byte = q[p];
                    let lo = ((byte & 0x0F) as i32 - 8) as f32 * s;
                    let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                    acc += lo * x[2 * p];
                    acc += hi * x[2 * p + 1];
                }
                if i_n & 1 == 1 {
                    let lo = ((q[pairs] & 0x0F) as i32 - 8) as f32 * s;
                    acc += lo * x[i_n - 1];
                }
            }
            QuantFmt::Int4Grouped => {
                if self.gs == 0 {
                    return 0.0;
                }
                let rb = i_n.div_ceil(2);
                let ng = i_n.div_ceil(self.gs);
                let q = &self.q[o * rb..o * rb + rb];
                let sc = &self.scale[o * ng..o * ng + ng];
                let mut start = 0usize;
                for g in 0..ng {
                    let end = (start + self.gs).min(i_n);
                    let s = sc[g];
                    let mut i = start;
                    if i & 1 == 1 && i < end {
                        let byte = q[i >> 1];
                        let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                        acc += hi * x[i];
                        i += 1;
                    }
                    while i + 1 < end {
                        let byte = q[i >> 1];
                        let lo = ((byte & 0x0F) as i32 - 8) as f32 * s;
                        let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                        acc += lo * x[i];
                        acc += hi * x[i + 1];
                        i += 2;
                    }
                    if i < end {
                        let lo = ((q[i >> 1] & 0x0F) as i32 - 8) as f32 * s;
                        acc += lo * x[i];
                    }
                    start = end;
                }
            }
            QuantFmt::Int2 => {
                let s = self.scale[o];
                let rb = i_n.div_ceil(4);
                let q = &self.q[o * rb..o * rb + rb];
                for (i, &xi) in x.iter().enumerate() {
                    let field = ((q[i >> 2] >> (2 * (i & 3))) & 0x03) as i32;
                    acc += ((field - 2) as f32 * s) * xi;
                }
            }
            QuantFmt::Int3G64 => {
                use peregrine_core::pack::{i3_value, I3_GROUP, I3_GROUP_BYTES, I3_LOW_BYTES};
                let ng = i_n.div_ceil(I3_GROUP);
                let rb = ng * I3_GROUP_BYTES;
                for g in 0..ng {
                    let s = self.scale[o * ng + g];
                    let gb = o * rb + g * I3_GROUP_BYTES;
                    let base = g * I3_GROUP;
                    let len = I3_GROUP.min(i_n - base);
                    for k in 0..len {
                        let v = i3_value(
                            self.q[gb + (k >> 2)],
                            self.q[gb + I3_LOW_BYTES + (k >> 3)],
                            k,
                        );
                        acc += (v as f32 * s) * x[base + k];
                    }
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{
                    i2g_field, I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP,
                };
                let ng = i_n.div_ceil(I2G_GROUP);
                let rb = ng * I2G_GROUP_BYTES;
                for g in 0..ng {
                    let si = (o * ng + g) * I2G_SCALES_PER_GROUP;
                    let (s, z) = (self.scale[si], self.scale[si + 1]);
                    let gb = o * rb + g * I2G_GROUP_BYTES;
                    let base = g * I2G_GROUP;
                    let len = I2G_GROUP.min(i_n - base);
                    for k in 0..len {
                        let wv = i2g_field(self.q[gb + (k >> 2)], k) as f32 * s + z;
                        acc += wv * x[base + k];
                    }
                }
            }
        }
        acc
    }

    /// Direct f32 axpy `acc[i] += a * row(o)[i]` without writing a dequantized
    /// row buffer to memory. Exact same arithmetic and order as `dequant_row_into`
    /// followed by `acc[i] += a * kvb_row[i]`.
    pub(crate) fn axpy_row_f32(&self, o: usize, a: f32, acc: &mut [f32]) {
        if o >= self.o || acc.len() < self.i {
            return;
        }
        let i_n = self.i;
        let acc = &mut acc[..i_n];
        match self.fmt {
            QuantFmt::Int8 => {
                let s = self.scale[o];
                let q = &self.as_i8()[o * i_n..o * i_n + i_n];
                for (dst, &qi) in acc.iter_mut().zip(q) {
                    *dst += a * (qi as f32 * s);
                }
            }
            QuantFmt::Int4 => {
                let s = self.scale[o];
                let rb = i_n.div_ceil(2);
                let q = &self.q[o * rb..o * rb + rb];
                let pairs = i_n / 2;
                for p in 0..pairs {
                    let byte = q[p];
                    let lo = ((byte & 0x0F) as i32 - 8) as f32 * s;
                    let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                    acc[2 * p] += a * lo;
                    acc[2 * p + 1] += a * hi;
                }
                if i_n & 1 == 1 {
                    let lo = ((q[pairs] & 0x0F) as i32 - 8) as f32 * s;
                    acc[i_n - 1] += a * lo;
                }
            }
            QuantFmt::Int4Grouped => {
                if self.gs == 0 {
                    return;
                }
                let rb = i_n.div_ceil(2);
                let ng = i_n.div_ceil(self.gs);
                let q = &self.q[o * rb..o * rb + rb];
                let sc = &self.scale[o * ng..o * ng + ng];
                let mut start = 0usize;
                for g in 0..ng {
                    let end = (start + self.gs).min(i_n);
                    let s = sc[g];
                    let mut i = start;
                    if i & 1 == 1 && i < end {
                        let byte = q[i >> 1];
                        let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                        acc[i] += a * hi;
                        i += 1;
                    }
                    while i + 1 < end {
                        let byte = q[i >> 1];
                        let lo = ((byte & 0x0F) as i32 - 8) as f32 * s;
                        let hi = ((byte >> 4) as i32 - 8) as f32 * s;
                        acc[i] += a * lo;
                        acc[i + 1] += a * hi;
                        i += 2;
                    }
                    if i < end {
                        let lo = ((q[i >> 1] & 0x0F) as i32 - 8) as f32 * s;
                        acc[i] += a * lo;
                    }
                    start = end;
                }
            }
            QuantFmt::Int2 => {
                let s = self.scale[o];
                let rb = i_n.div_ceil(4);
                let q = &self.q[o * rb..o * rb + rb];
                for (i, dst) in acc.iter_mut().enumerate() {
                    let field = ((q[i >> 2] >> (2 * (i & 3))) & 0x03) as i32;
                    *dst += a * ((field - 2) as f32 * s);
                }
            }
            QuantFmt::Int3G64 => {
                use peregrine_core::pack::{i3_value, I3_GROUP, I3_GROUP_BYTES, I3_LOW_BYTES};
                let ng = i_n.div_ceil(I3_GROUP);
                let rb = ng * I3_GROUP_BYTES;
                for g in 0..ng {
                    let s = self.scale[o * ng + g];
                    let gb = o * rb + g * I3_GROUP_BYTES;
                    let base = g * I3_GROUP;
                    let len = I3_GROUP.min(i_n - base);
                    for k in 0..len {
                        let v = i3_value(
                            self.q[gb + (k >> 2)],
                            self.q[gb + I3_LOW_BYTES + (k >> 3)],
                            k,
                        );
                        acc[base + k] += a * (v as f32 * s);
                    }
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{
                    i2g_field, I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP,
                };
                let ng = i_n.div_ceil(I2G_GROUP);
                let rb = ng * I2G_GROUP_BYTES;
                for g in 0..ng {
                    let si = (o * ng + g) * I2G_SCALES_PER_GROUP;
                    let (s, z) = (self.scale[si], self.scale[si + 1]);
                    let gb = o * rb + g * I2G_GROUP_BYTES;
                    let base = g * I2G_GROUP;
                    let len = I2G_GROUP.min(i_n - base);
                    for k in 0..len {
                        let wv = i2g_field(self.q[gb + (k >> 2)], k) as f32 * s + z;
                        acc[base + k] += a * wv;
                    }
                }
            }
        }
    }

    /// `out` must hold at least `self.i` floats and `o < self.o`; otherwise
    /// `out` is left untouched (no out-of-bounds panic).
    pub fn dequant_row_into(&self, o: usize, out: &mut [f32]) {
        if o >= self.o || out.len() < self.i {
            return;
        }
        // Contract check: `o` in range and the private buffers sized for the
        // (public, mutable) shape fields. A desynced weight — fields mutated
        // after construction — fails here with the invariant named, instead
        // of an index panic deep in a format arm. Internal callers derive
        // `o` from `self.o` loops, so this never fires on a sound weight.
        assert!(o < self.o, "dequant row {o} outside [0,{})", self.o);
        let (rb, need_scales) = match self.fmt {
            QuantFmt::Int8 => (self.i, o + 1),
            QuantFmt::Int4 => (self.i.div_ceil(2), o + 1),
            QuantFmt::Int4Grouped => {
                if self.gs == 0 {
                    return;
                }
                let ng = self.i.div_ceil(self.gs);
                (self.i.div_ceil(2), (o + 1) * ng)
            }
            QuantFmt::Int2 => (self.i.div_ceil(4), o + 1),
            QuantFmt::Int3G64 => {
                use peregrine_core::pack::{I3_GROUP, I3_GROUP_BYTES};
                let ng = self.i.div_ceil(I3_GROUP);
                (ng * I3_GROUP_BYTES, (o + 1) * ng)
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP};
                let ng = self.i.div_ceil(I2G_GROUP);
                (ng * I2G_GROUP_BYTES, (o + 1) * ng * I2G_SCALES_PER_GROUP)
            }
        };
        assert!(
            self.scale.len() >= need_scales,
            "dequant row {o}: {} scales, format needs {need_scales} (desynced QtWeight?)",
            self.scale.len()
        );
        assert!(
            self.q.len() >= rb.saturating_mul(o + 1),
            "dequant row {o}: {} packed bytes, format needs row pitch {rb} (desynced QtWeight?)",
            self.q.len()
        );
        let out = &mut out[..self.i];
        match self.fmt {
            QuantFmt::Int8 => {
                let s = self.scale[o];
                let q = self.as_i8();
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = q[o * self.i + i] as f32 * s;
                }
            }
            QuantFmt::Int4 => {
                let s = self.scale[o];
                let rb = self.i.div_ceil(2);
                for (i, dst) in out.iter_mut().enumerate() {
                    let byte = self.q[o * rb + (i >> 1)];
                    let nib = if i & 1 == 0 {
                        (byte & 0x0F) as i32
                    } else {
                        (byte >> 4) as i32
                    };
                    *dst = (nib - 8) as f32 * s;
                }
            }
            QuantFmt::Int4Grouped => {
                if self.gs == 0 {
                    return;
                }
                let rb = self.i.div_ceil(2);
                let ng = self.i.div_ceil(self.gs);
                for (i, dst) in out.iter_mut().enumerate() {
                    let s = self.scale[o * ng + i / self.gs];
                    let byte = self.q[o * rb + (i >> 1)];
                    let nib = if i & 1 == 0 {
                        (byte & 0x0F) as i32
                    } else {
                        (byte >> 4) as i32
                    };
                    *dst = (nib - 8) as f32 * s;
                }
            }
            QuantFmt::Int2 => {
                let s = self.scale[o];
                let rb = self.i.div_ceil(4);
                for (i, dst) in out.iter_mut().enumerate() {
                    let byte = self.q[o * rb + (i >> 2)];
                    let field = ((byte >> (2 * (i & 3))) & 0x03) as i32;
                    *dst = (field - 2) as f32 * s;
                }
            }
            QuantFmt::Int3G64 => {
                use peregrine_core::pack::{i3_value, I3_GROUP, I3_GROUP_BYTES, I3_LOW_BYTES};
                let ng = self.i.div_ceil(I3_GROUP);
                let rb = ng * I3_GROUP_BYTES;
                for (i, dst) in out.iter_mut().enumerate() {
                    let (g, k) = (i / I3_GROUP, i % I3_GROUP);
                    let gb = o * rb + g * I3_GROUP_BYTES;
                    let v = i3_value(
                        self.q[gb + (k >> 2)],
                        self.q[gb + I3_LOW_BYTES + (k >> 3)],
                        k,
                    );
                    *dst = v as f32 * self.scale[o * ng + g];
                }
            }
            QuantFmt::Int2G64 => {
                use peregrine_core::pack::{
                    i2g_field, I2G_GROUP, I2G_GROUP_BYTES, I2G_SCALES_PER_GROUP,
                };
                let ng = self.i.div_ceil(I2G_GROUP);
                let rb = ng * I2G_GROUP_BYTES;
                for (i, dst) in out.iter_mut().enumerate() {
                    let (g, k) = (i / I2G_GROUP, i % I2G_GROUP);
                    let si = (o * ng + g) * I2G_SCALES_PER_GROUP;
                    // Affine: `q·s + z`, not `(q - bias)·s`.
                    *dst = i2g_field(self.q[o * rb + g * I2G_GROUP_BYTES + (k >> 2)], k) as f32
                        * self.scale[si]
                        + self.scale[si + 1];
                }
            }
        }
    }

    /// Dequantize to a full f32 `[O, I]` matrix — for reference/validation paths.
    pub fn dequant(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.o * self.i];
        for o in 0..self.o {
            out[o * self.i..o * self.i + self.i].copy_from_slice(&self.dequant_row(o));
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Quantize an f32 weight `[O, I]` into a [`super::QtWeight`] for tests.
    use super::QtWeight;
    use super::QuantFmt;

    pub fn quant_i8(w: &[f32], o: usize, i: usize) -> QtWeight {
        let mut q = vec![0u8; o * i];
        let mut sc = vec![0f32; o];
        for oo in 0..o {
            let row = &w[oo * i..oo * i + i];
            let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let s = (amax / 127.0).max(1e-12);
            sc[oo] = s;
            for ii in 0..i {
                q[oo * i + ii] = ((row[ii] / s).round_ties_even() as i32 as i8) as u8;
            }
        }
        QtWeight::new(QuantFmt::Int8, o, i, q, sc)
    }

    /// Grouped-int4 quantizer (matches colibrì `quant_int4_grouped`): one scale
    /// per `gs`-element group along the input dim, `sc[o*ng + g]`.
    pub fn quant_i4_grouped(w: &[f32], o: usize, i: usize, gs: usize) -> QtWeight {
        let rb = i.div_ceil(2);
        let ng = i.div_ceil(gs);
        let mut q = vec![0u8; o * rb];
        let mut sc = vec![0f32; o * ng];
        for oo in 0..o {
            let row = &w[oo * i..oo * i + i];
            for g in 0..ng {
                let (s, e) = (g * gs, ((g + 1) * gs).min(i));
                let amax = row[s..e].iter().fold(0f32, |m, &v| m.max(v.abs()));
                let scale = (amax / 7.0).max(1e-12);
                sc[oo * ng + g] = scale;
                for ii in s..e {
                    let v = (row[ii] / scale).round_ties_even().clamp(-8.0, 7.0) as i32;
                    let bias = (v + 8) as u8 & 0x0F;
                    if ii & 1 == 0 {
                        q[oo * rb + (ii >> 1)] |= bias;
                    } else {
                        q[oo * rb + (ii >> 1)] |= bias << 4;
                    }
                }
            }
        }
        QtWeight::new_grouped(o, i, q, sc, gs)
    }

    pub fn quant_i4(w: &[f32], o: usize, i: usize) -> QtWeight {
        let rb = i.div_ceil(2);
        let mut q = vec![0u8; o * rb];
        let mut sc = vec![0f32; o];
        for oo in 0..o {
            let row = &w[oo * i..oo * i + i];
            let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let s = (amax / 7.0).max(1e-12);
            sc[oo] = s;
            for ii in 0..i {
                let v = (row[ii] / s).round_ties_even().clamp(-8.0, 7.0) as i32;
                let bias = (v + 8) as u8 & 0x0F;
                if ii & 1 == 0 {
                    q[oo * rb + (ii >> 1)] |= bias;
                } else {
                    q[oo * rb + (ii >> 1)] |= bias << 4;
                }
            }
        }
        QtWeight::new(QuantFmt::Int4, o, i, q, sc)
    }
}

#[cfg(test)]
mod tests {

    /// A VRAM-resident weight must compute the SAME matmul as the CPU one at
    /// decode — the property every served token depends on once the tier is on.
    /// Tolerance rather than equality, because the device path is the more
    /// accurate of the two (f32 throughout vs int8 activations), and the
    /// direction is asserted as well as the magnitude: uploading a weight must
    /// not make it worse.
    /// What a FAILED upload does to the weights already resident.
    ///
    /// The regime an open serving failure isolates to: a budget that dies
    /// mid-set. Every passing test so far placed a COMPLETE set with headroom;
    /// this places until the device refuses, then asks whether a weight
    /// uploaded BEFORE the refusal still computes correctly. If a failed
    /// allocation leaves the CUDA context in a sticky error state, subsequent
    /// launches can fail silently and return whatever was in the scratch
    /// buffer — correct-looking arithmetic on garbage, which is exactly the
    /// "argmax lands in the undefined tail of the vocab" signature.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_failed_upload_does_not_poison_the_weights_already_resident(
    ) -> Result<(), peregrine_core::Error> {
        if peregrine_cuda::init(&[0]) < 1 {
            return Ok(());
        }
        let _g = crate::gpu_test_lock::gpu_guard();
        let (o, i) = (2048usize, 5120usize);
        let mut seed = 0xFA17u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let w: Vec<f32> = (0..o * i).map(|_| rnd() * 0.1).collect();
        let mut good = super::test_support::quant_i4(&w, o, i);
        let x: Vec<f32> = (0..i).map(|_| rnd()).collect();
        if !good.upload_to_device(0, 1 << 20)? {
            return Ok(()); // no headroom to establish a baseline
        }
        let before = good.apply_vec(&x, 1);

        // Now drive the device to refusal: upload copies with a headroom demand
        // of zero until one is declined or errors.
        let mut hogs: Vec<QtWeight> = Vec::new();
        let mut refused = false;
        for _ in 0..64 {
            let mut h = super::test_support::quant_i4(&w, o, i);
            match h.upload_to_device(0, 0) {
                Ok(true) => hogs.push(h),
                Ok(false) => {
                    refused = true;
                    break;
                }
                Err(e) => {
                    // The hard-failure arm: reported, because whether the
                    // device REFUSED or FAILED is exactly the distinction this
                    // test exists to probe.
                    println!("device refused an upload with an error: {e}");
                    refused = true;
                    break;
                }
            }
        }
        if !refused {
            return Ok(()); // card too roomy to reach the regime today
        }
        // The weight that was resident BEFORE the refusal must still compute
        // what it computed before it.
        let after = good.apply_vec(&x, 1);
        assert!(
            before
                .iter()
                .zip(&after)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a resident weight changed its answer after a later upload was refused — \
             the device is returning stale or uninitialized memory rather than failing"
        );
        Ok(())
    }

    /// The device matvec across the SHAPES A REAL MODEL ACTUALLY HAS, not one
    /// convenient square-ish one.
    ///
    /// Written after a squat [384,256] test passed while a serving run went
    /// wrong: Qwen's weights span from [48,5120] (the DeltaNet gates — 48
    /// output rows against a 5120-long reduction, so few blocks each reducing a
    /// long row) to [17408,5120] and [5120,17408]. Those are different kernel
    /// regimes, and a reduction bug shows in one and not the others. Any shape
    /// that reduces wrong is caught here rather than in a token stream.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_device_matvec_is_correct_across_real_model_shapes() -> Result<(), peregrine_core::Error>
    {
        // Shares the one device with every other GPU test in the crate.
        let _g = crate::gpu_test_lock::gpu_guard();
        if peregrine_cuda::init(&[0]) < 1 {
            return Ok(());
        }
        // (o, i): GDN gates, GDN qkv-ish, attention q/o, MLP gate/up, MLP down,
        // plus degenerate single-row and odd widths.
        for (o, i) in [
            (48usize, 5120usize),
            (2048, 5120),
            (5120, 5120),
            (1024, 5120),
            (5120, 1024),
            (1, 4096),
            (7, 33),
        ] {
            let mut seed = 0xB0A7u64 ^ ((o * 131 + i) as u64);
            let mut rnd = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
            };
            let w: Vec<f32> = (0..o * i).map(|_| rnd() * 0.1).collect();
            let mut qt = super::test_support::quant_i4(&w, o, i);
            let x: Vec<f32> = (0..i).map(|_| rnd()).collect();
            let cpu = qt.apply_vec(&x, 1);
            if !qt.upload_to_device(0, 16 << 20)? {
                continue; // no headroom for this one right now
            }
            let gpu = qt.apply_vec(&x, 1);
            let mut row = vec![0f32; i];
            let mut truth = vec![0f32; o];
            for oo in 0..o {
                qt.dequant_row_into(oo, &mut row);
                truth[oo] = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            }
            let rms = |v: &[f32]| {
                (v.iter()
                    .zip(&truth)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    / v.len() as f32)
                    .sqrt()
            };
            let (e_cpu, e_gpu) = (
                rms(&cpu),
                rms(&truth.iter().zip(&gpu).map(|(_, g)| *g).collect::<Vec<_>>()),
            );
            let scale = truth.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            // A shape the device entry declines (it validates before computing)
            // falls back to the CPU, and the two results are then bit-identical.
            // That is correct behaviour, not a wrong answer, so it is
            // distinguished rather than asserted against — what must never
            // happen is the device RUNNING and returning something wrong.
            let fell_back = cpu
                .iter()
                .zip(&gpu)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "[{o}x{i}] rms vs truth: cpu {e_cpu:.3e}  gpu {e_gpu:.3e}  (scale {scale:.3e}){}",
                if fell_back { "  [declined -> CPU]" } else { "" }
            );
            if fell_back {
                continue;
            }
            assert!(
                e_gpu / scale < 1e-3,
                "device matvec is wrong at [{o}x{i}]: rms {e_gpu:.3e} on scale {scale:.3e}"
            );
            assert!(
                e_gpu <= e_cpu,
                "device must not be less accurate at [{o}x{i}]"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_resident_weight_matvecs_like_the_cpu_path_only_better() -> Result<(), peregrine_core::Error>
    {
        // Shares the one device with every other GPU test in the crate.
        let _g = crate::gpu_test_lock::gpu_guard();
        if peregrine_cuda::init(&[0]) < 1 {
            return Ok(());
        }
        let (o, i) = (512usize, 256usize);
        let mut seed = 0xD00Du64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let w: Vec<f32> = (0..o * i).map(|_| rnd() * 0.1).collect();
        let mut qt = super::test_support::quant_i4(&w, o, i);
        let x: Vec<f32> = (0..i).map(|_| rnd()).collect();

        let cpu = qt.apply_vec(&x, 1);
        if !qt.upload_to_device(0, 16 << 20)? {
            return Ok(()); // no headroom on the card right now
        }
        assert!(
            qt.device_bytes() > 0,
            "a resident weight must report its VRAM footprint"
        );
        let gpu = qt.apply_vec(&x, 1); // same call — dispatch is transparent

        // Truth over the weights the container actually holds.
        let mut row = vec![0f32; i];
        let mut truth = vec![0f32; o];
        for oo in 0..o {
            qt.dequant_row_into(oo, &mut row);
            truth[oo] = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        let rms = |v: &[f32]| {
            (v.iter()
                .zip(&truth)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / v.len() as f32)
                .sqrt()
        };
        let (e_cpu, e_gpu) = (rms(&cpu), rms(&gpu));
        println!("matvec rms vs truth: cpu {e_cpu:.4e}  gpu {e_gpu:.4e}");
        assert!(
            e_gpu <= e_cpu,
            "uploading a weight must not make it less accurate ({e_gpu:.4e} vs {e_cpu:.4e})"
        );

        // And batched shapes must still take the CPU path, untouched.
        let x2: Vec<f32> = (0..2 * i).map(|_| rnd()).collect();
        let batched = qt.apply_vec(&x2, 2);
        assert_eq!(
            batched.len(),
            2 * o,
            "s_n > 1 keeps the existing path and shape"
        );
        Ok(())
    }

    /// The f32-activation instrument must differ from the production path ONLY
    /// in activation precision — same weights, same shapes, same outputs to
    /// within the quantization error it removes. A bug that made it compute a
    /// different matmul entirely would make every attribution drawn from it
    /// wrong, so this pins it against a hand-rolled reference over the same
    /// dequantized weights (which is what it should equal exactly).
    #[test]
    fn the_f32_activation_path_computes_the_same_matmul_without_quantizing_x() {
        let (o, i, s_n) = (12usize, 32usize, 2usize);
        let mut seed = 0xACC0u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let w: Vec<f32> = (0..o * i).map(|_| rnd()).collect();
        let qt = super::test_support::quant_i4(&w, o, i);
        let x: Vec<f32> = (0..s_n * i).map(|_| rnd()).collect();

        // Reference: dequantized weights, f32 activations, plain dots.
        let mut row = vec![0f32; i];
        let mut want = vec![0f32; s_n * o];
        for oo in 0..o {
            qt.dequant_row_into(oo, &mut row);
            for s in 0..s_n {
                want[s * o + oo] = row
                    .iter()
                    .zip(&x[s * i..(s + 1) * i])
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        let mut got = vec![0f32; s_n * o];
        qt.apply_vec_f32_act(&x, s_n, &mut got);
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the instrument must be exactly the dequantized-weight f32 matmul"
        );

        // And it must be measurably CLOSER to that reference than the
        // production int8-activation path — the property the attribution rests
        // on. (Not merely different: closer.)
        let prod = qt.apply_vec(&x, s_n);
        let err = |v: &[f32]| {
            v.iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        assert!(
            err(&got) <= err(&prod),
            "instrument err {:.3e} must not exceed production err {:.3e}",
            err(&got),
            err(&prod)
        );
    }
    use super::test_support::*;
    use super::QtWeight;
    use peregrine_kernels::{matmul_f32, ActScratch};

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    #[test]
    fn grouped_int4_loads_from_disk_and_matches() -> Result<(), peregrine_core::Error> {
        // Emit a grouped-int4 weight in the container format the converter
        // writes, then load it through QtWeight::load (format detection + read)
        // and confirm the loaded weight forwards identically to the in-memory one.
        use super::QuantFmt;
        use peregrine_core::pack::{f32_bytes, quant_i4_grouped, write_safetensors, Blob};
        use peregrine_core::SafeTensors;

        let (o, i, gs) = (4usize, 64usize, 16usize); // ng=4 → 16 scales > o → grouped
        let mut rng = Lcg(0x515e);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let (q, s) = quant_i4_grouped(&wf, o, i, gs);

        let dir = std::env::temp_dir().join(format!("coli_wg_{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        write_safetensors(
            &dir,
            &[
                Blob::new("w", "U8", vec![o as i64, i.div_ceil(2) as i64], q.clone()),
                Blob::new("w.qs", "F32", vec![(o * (i / gs)) as i64], f32_bytes(&s)),
            ],
        )?;

        let st = SafeTensors::open(&dir)?;
        let loaded = QtWeight::load(&st, "w", o, i)?;
        assert_eq!(loaded.fmt, QuantFmt::Int4Grouped);
        assert_eq!(loaded.gs, gs);

        let mem = QtWeight::new_grouped(o, i, q, s, gs);
        let x: Vec<f32> = (0..2 * i).map(|_| rng.f()).collect();
        assert_eq!(
            loaded.apply_vec(&x, 2),
            mem.apply_vec(&x, 2),
            "disk-loaded grouped == in-memory"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn int2_g64_apply_matches_its_dequantized_matmul() {
        // Same contract as int3-g64 below, and it matters more here: the affine
        // form splits into `s·Σqx + z·Σx`, so a kernel that dropped the second
        // term would still produce plausible-looking numbers on centred weights.
        // A deliberately *off-centre* weight distribution makes the zero-point
        // carry real mass, so omitting it fails loudly.
        use peregrine_core::pack::quant_i2_g64;
        let (o, i, s_n) = (5usize, 128usize, 3usize);
        let mut rng = Lcg(0xC0FFEE);
        let wf: Vec<f32> = (0..o * i).map(|_| 2.0 + rng.f()).collect();
        let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
        let (q, sc) = quant_i2_g64(&wf, o, i);
        let w = QtWeight::new(super::QuantFmt::Int2G64, o, i, q, sc);

        let y = w.apply_vec(&xf, s_n);
        let wdq = w.dequant();
        let mut yref = vec![0f32; s_n * o];
        matmul_f32(&mut yref, &xf, &wdq, s_n, i, o);
        for k in 0..s_n * o {
            let tol = 0.05 * i as f32;
            assert!(
                (y[k] - yref[k]).abs() < tol,
                "k={k} kernel={} dequant-matmul={}",
                y[k],
                yref[k]
            );
        }
    }

    #[test]
    fn int3_g64_apply_matches_its_dequantized_matmul() {
        // New format, new kernel: the contract is that `dot_i3i8_g64` computes
        // the same thing as dequantizing and doing an f32 matmul, within the
        // activation-quantization error the IDOT path already carries for every
        // other format. Without this the kernel could decode the two planes in
        // the wrong order and still produce plausible numbers.
        use peregrine_core::pack::quant_i3_g64;
        let (o, i, s_n) = (5usize, 128usize, 3usize);
        let mut rng = Lcg(0xC0FFEE);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
        let (q, sc) = quant_i3_g64(&wf, o, i);
        let w = QtWeight::new(super::QuantFmt::Int3G64, o, i, q, sc);

        let y = w.apply_vec(&xf, s_n);
        let wdq = w.dequant();
        let mut yref = vec![0f32; s_n * o];
        matmul_f32(&mut yref, &xf, &wdq, s_n, i, o);
        for k in 0..s_n * o {
            let tol = 0.05 * i as f32;
            assert!(
                (y[k] - yref[k]).abs() < tol,
                "k={k} kernel={} dequant-matmul={}",
                y[k],
                yref[k]
            );
        }
    }

    #[test]
    fn core_dequant_matches_qtweight() {
        // `peregrine_core::pack::QtView` decodes container bytes for the offline
        // tools, which depend on core alone and cannot reach `QtWeight`. Two
        // implementations of one format is a drift risk, so this pins them: same
        // bytes in, bit-identical floats out, for every format the tools touch.
        use peregrine_core::pack::QtView;
        use peregrine_core::qt::QtFmt;
        let (o, i) = (6usize, 40usize);
        let mut rng = Lcg(0x5EED);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let i2 = {
            // int2 has no test_support constructor; build it from core's producer.
            let (q, sc) = peregrine_core::pack::quant_i2(&wf, o, i);
            QtWeight::new(super::QuantFmt::Int2, o, i, q, sc)
        };
        let i3g = {
            let (q, sc) = peregrine_core::pack::quant_i3_g64(&wf, o, i);
            QtWeight::new(super::QuantFmt::Int3G64, o, i, q, sc)
        };
        let i2g = {
            let (q, sc) = peregrine_core::pack::quant_i2_g64(&wf, o, i);
            QtWeight::new(super::QuantFmt::Int2G64, o, i, q, sc)
        };
        for (w, fmt, gs) in [
            (quant_i8(&wf, o, i), QtFmt::Int8, 0usize),
            (quant_i4(&wf, o, i), QtFmt::Int4, 0),
            (i2, QtFmt::Int2, 0),
            (quant_i4_grouped(&wf, o, i, 16), QtFmt::Int4Grouped, 16),
            // The grouped formats were missing from this pin, so core and engine
            // could have drifted on exactly the two decoders with the most
            // arithmetic in them (two planes; a zero-point).
            (i3g, QtFmt::Int3G64, 64),
            (i2g, QtFmt::Int2G64, 64),
        ] {
            let (q, scale) = w.raw();
            let view = QtView {
                fmt,
                o,
                i,
                gs,
                q,
                scale,
            };
            let mut a = vec![0f32; i];
            let mut b = vec![0f32; i];
            for r in 0..o {
                w.dequant_row_into(r, &mut a);
                view.dequant_row_into(r, &mut b);
                for k in 0..i {
                    assert_eq!(
                        a[k].to_bits(),
                        b[k].to_bits(),
                        "{fmt:?} row {r} col {k}: core != engine"
                    );
                }
            }
        }
    }

    #[test]
    fn dequant_row_into_is_bit_identical_to_the_full_matrix() {
        // `Model::embed` keeps the table packed and pulls one row per token
        // instead of materializing the whole `[vocab, hidden]` f32 matrix
        // (2.85 GB of resident set at GLM-5.2 shapes). That substitution is only
        // sound while row `r` of `dequant()` is bit-for-bit `dequant_row_into(r)`
        // — true by construction today, asserted here so it stays true.
        let (o, i) = (7usize, 48usize);
        let mut rng = Lcg(0xB19);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        for w in [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 16),
        ] {
            let whole = w.dequant();
            let mut row = vec![0f32; i];
            for r in 0..o {
                row.iter_mut().for_each(|v| *v = f32::NAN); // no stale-buffer pass
                w.dequant_row_into(r, &mut row);
                for k in 0..i {
                    assert_eq!(
                        row[k].to_bits(),
                        whole[r * i + k].to_bits(),
                        "fmt {:?} row {r} col {k}: row-wise dequant differs from the full matrix",
                        w.fmt
                    );
                }
            }
        }
    }

    #[test]
    fn dequant_apply_tracks_f32() {
        let (o, i, s_n) = (5usize, 40usize, 3usize);
        let mut rng = Lcg(0x77);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();

        for w in [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 16),
        ] {
            // apply() (quantized activations) vs a full-f32 matmul with the
            // dequantized weights — must agree within quant error.
            let y = w.apply_vec(&xf, s_n);
            let wdq = w.dequant();
            let mut yref = vec![0f32; s_n * o];
            matmul_f32(&mut yref, &xf, &wdq, s_n, i, o);
            for k in 0..s_n * o {
                let tol = 0.03 * i as f32;
                assert!(
                    (y[k] - yref[k]).abs() < tol,
                    "fmt {:?} k={k} y={} ref={}",
                    w.fmt,
                    y[k],
                    yref[k]
                );
            }
        }
    }

    #[test]
    fn apply_vec_parallel_matches_serial() {
        // apply_vec runs batched row-chunks on the pool when the matrix is large
        // enough (i·o ≥ 1<<20) and s_n ≥ PAR_MATMUL_MIN. Use 1024×1024 so the parallel
        // path actually engages, and assert it is bit-identical to one whole serial
        // `apply` for every format.
        let (o, i, s_n) = (1024usize, 1024usize, 16usize);
        let mut rng = Lcg(0x1234);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
        for w in [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 16),
        ] {
            let par = w.apply_vec(&xf, s_n);
            let mut xq = vec![0i8; s_n * i];
            let mut sx = vec![0f32; s_n];
            let mut ser = vec![0f32; s_n * o];
            w.apply(&xf, s_n, &mut xq, &mut sx, &mut ser);
            assert!(
                par.iter()
                    .zip(&ser)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "apply_vec parallel must match serial for {:?}",
                w.fmt
            );
        }
    }

    #[test]
    fn decode_splits_output_rows_and_stays_bit_identical() {
        // The decode case: ONE activation row. The batch split cannot engage
        // here (s_n = 1 < PAR_MATMUL_MIN), which is exactly why the output-row
        // window exists — before it, every decode matmul ran single-threaded.
        // Same 1024×1024 shape so `i·o ≥ 1<<20` puts us on the new path, and the
        // result must still be bit-identical to one whole serial `apply`.
        let (o, i, s_n) = (1024usize, 1024usize, 1usize);
        let mut rng = Lcg(0xBEEF);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
        for w in [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 16),
        ] {
            assert!(
                w.row_pitch().is_some(),
                "{:?} should take the window path",
                w.fmt
            );
            let win = w.apply_vec(&xf, s_n);
            let mut xq = vec![0i8; s_n * i];
            let mut sx = vec![0f32; s_n];
            let mut ser = vec![0f32; s_n * o];
            w.apply(&xf, s_n, &mut xq, &mut sx, &mut ser);
            assert!(
                win.iter()
                    .zip(&ser)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "output-row window must match serial for {:?}",
                w.fmt
            );
        }
    }

    #[test]
    fn a_window_is_the_matching_slice_of_the_whole_matmul() {
        // Directly pin the window's contract: rows [o0,o1) of the full result,
        // computed from a borrowed slice of the weights, equal the same rows of
        // the whole-matrix answer. This is what makes splitting them sound.
        let (o, i) = (1024usize, 1024usize);
        let mut rng = Lcg(0x5151);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..i).map(|_| rng.f()).collect();
        let w = quant_i4(&wf, o, i);
        let mut xq = vec![0i8; i];
        let mut sx = vec![0f32; 1];
        let mut full = vec![0f32; o];
        w.apply(&xf, 1, &mut xq, &mut sx, &mut full);
        for (o0, o1) in [(0usize, 1usize), (0, 333), (333, 700), (700, o), (o - 1, o)] {
            let mut part = vec![0f32; o1 - o0];
            let mut xq2 = vec![0i8; i];
            let mut sx2 = vec![0f32; 1];
            w.apply_window(
                o0..o1,
                &xf,
                ActScratch {
                    xq: &mut xq2,
                    sx: &mut sx2,
                },
                &mut part,
            );
            assert!(
                part.iter()
                    .zip(&full[o0..o1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "window [{o0},{o1}) must equal that slice of the full matmul"
            );
        }
    }

    #[test]
    fn int2_int3g64_int2g64_parallel_decode_matches_serial() {
        use peregrine_core::pack::{quant_i2, quant_i2_g64, quant_i3_g64};
        let (o, i) = (1024usize, 1024usize);
        let mut rng = Lcg(0x2364_D3C0);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..i).map(|_| rng.f()).collect();
        let (q2, s2) = quant_i2(&wf, o, i);
        let (q3g, s3g) = quant_i3_g64(&wf, o, i);
        let (q2g, s2g) = quant_i2_g64(&wf, o, i);
        for w in [
            QtWeight::new(super::QuantFmt::Int2, o, i, q2, s2),
            QtWeight::new(super::QuantFmt::Int3G64, o, i, q3g, s3g),
            QtWeight::new(super::QuantFmt::Int2G64, o, i, q2g, s2g),
        ] {
            assert!(w.row_pitch().is_some(), "{:?} must expose row_pitch", w.fmt);
            let par = w.apply_vec(&xf, 1);
            let mut xq = vec![0i8; i];
            let mut sx = vec![0f32; 1];
            let mut ser = vec![0f32; o];
            w.apply(&xf, 1, &mut xq, &mut sx, &mut ser);
            assert!(
                par.iter().zip(&ser).all(|(a, b)| a.to_bits() == b.to_bits()),
                "parallel decode mismatch for {:?}",
                w.fmt
            );
        }
    }

    #[test]
    fn prefill_gemm_matches_decode_matvec_bit_exact() {
        let (o, i) = (1031usize, 1024usize); // odd `o` exercises tail past align16
        let mut rng = Lcg(0x6E11_D3C0);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let weights = [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 64),
        ];
        for s_n in [4usize, 5, 16, 17] {
            let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
            for w in &weights {
                let gemm = w.apply_vec(&xf, s_n);
                for s in 0..s_n {
                    let mv = w.apply_vec(&xf[s * i..(s + 1) * i], 1);
                    assert!(
                        gemm[s * o..(s + 1) * o]
                            .iter()
                            .zip(&mv)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{:?} s_n={s_n} row={s}: prefill GEMM != decode matvec",
                        w.fmt
                    );
                }
            }
        }
    }

    #[test]
    fn dequant_row_into_guards_oob_and_zero_gs_and_row_dots_match() {
        use peregrine_core::pack::{quant_i2, quant_i2_g64, quant_i3_g64};
        let (o, i) = (5usize, 73usize); // non-multiple of 2, 4, 64
        let mut rng = Lcg(0xD075);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let xf: Vec<f32> = (0..i).map(|_| rng.f()).collect();
        let (q2, s2) = quant_i2(&wf, o, i);
        let (q3g, s3g) = quant_i3_g64(&wf, o, i);
        let (q2g, s2g) = quant_i2_g64(&wf, o, i);
        let bad_gs = QtWeight {
            fmt: super::QuantFmt::Int4Grouped,
            o,
            i,
            q: peregrine_io::Bytes::Vec(vec![0u8; o * i.div_ceil(2)]),
            scale: vec![1.0f32; o],
            gs: 0,
            dev: None,
        };
        assert!(bad_gs.row_pitch().is_none());
        let mut sentinel = vec![42.0f32; i];
        bad_gs.dequant_row_into(0, &mut sentinel);
        assert!(sentinel.iter().all(|&v| v == 42.0));

        for w in [
            quant_i8(&wf, o, i),
            quant_i4(&wf, o, i),
            quant_i4_grouped(&wf, o, i, 16),
            QtWeight::new(super::QuantFmt::Int2, o, i, q2, s2),
            QtWeight::new(super::QuantFmt::Int3G64, o, i, q3g, s3g),
            QtWeight::new(super::QuantFmt::Int2G64, o, i, q2g, s2g),
        ] {
            let mut out = vec![99.0f32; i];
            w.dequant_row_into(o, &mut out);
            assert!(out.iter().all(|&v| v == 99.0), "{:?} o==self.o must guard", w.fmt);

            let mut row = vec![0.0f32; i];
            let mut acc_fast = vec![0.25f32; i];
            let mut acc_ref = vec![0.25f32; i];
            w.dequant_row_into(2, &mut row);
            let want_dot: f32 = row.iter().zip(&xf).map(|(a, b)| a * b).sum();
            let got_dot = w.dot_row_f32(2, &xf);
            assert_eq!(got_dot.to_bits(), want_dot.to_bits(), "{:?} dot_row_f32", w.fmt);
            w.axpy_row_f32(2, 0.75, &mut acc_fast);
            for (dst, &rv) in acc_ref.iter_mut().zip(&row) {
                *dst += 0.75 * rv;
            }
            assert!(
                acc_fast
                    .iter()
                    .zip(&acc_ref)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{:?} axpy_row_f32",
                w.fmt
            );
        }
    }

    #[test]
    fn i4g_with_sx_zero_alloc_prefill_matches_scalar_and_reuses_tls() {
        // Exercises both stack (s_n*ng <= 256) and TLS (s_n*ng > 256) scratch
        // paths plus parallel multi-tile prefill with odd `o_n` and `gs`.
        let (o, i, gs) = (1033usize, 1024usize, 64usize); // ng = 16
        let mut rng = Lcg(0x46_58_A110);
        let wf: Vec<f32> = (0..o * i).map(|_| rng.f()).collect();
        let w = quant_i4_grouped(&wf, o, i, gs);

        for s_n in [5usize, 20usize] {
            // s_n=5 -> 5*16=80 (stack); s_n=20 -> 20*16=320 (TLS)
            let xf: Vec<f32> = (0..s_n * i).map(|_| rng.f()).collect();
            let got = w.apply_vec(&xf, s_n);
            let mut xq = vec![0i8; s_n * i];
            let mut sx = vec![0f32; s_n];
            let mut ref_y = vec![0f32; s_n * o];
            w.apply(&xf, s_n, &mut xq, &mut sx, &mut ref_y);
            assert!(
                got.iter()
                    .zip(&ref_y)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "s_n={s_n}: i4g_with_sx prefill != apply"
            );
            // Calling a second time reuses TLS buffers (no ptr churn).
            if s_n == 20 {
                let gsx_ptr_a = super::I4G_GSX_SCRATCH.with(|c| c.borrow().as_ptr());
                let tile_ptr_a = super::PREFILL_TILE_SCRATCH.with(|c| c.borrow().as_ptr());
                let got2 = w.apply_vec(&xf, s_n);
                let gsx_ptr_b = super::I4G_GSX_SCRATCH.with(|c| c.borrow().as_ptr());
                let tile_ptr_b = super::PREFILL_TILE_SCRATCH.with(|c| c.borrow().as_ptr());
                assert_eq!(gsx_ptr_a, gsx_ptr_b, "gsx scratch must be reused");
                assert_eq!(tile_ptr_a, tile_ptr_b, "prefill tile scratch must be reused");
                assert!(got.iter().zip(&got2).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}

/// Per-shape dispatch specialization (`COLI_SHAPE_SPECIALIZE=1`): the runtime
/// pendant to the global SIMD selection. For each `(fmt, o, i)` matmul shape,
/// the first `2 × PROBES` batched calls alternate serial vs parallel dispatch
/// while timing them; afterwards the measured-faster mode is memoized and used
/// unconditionally. Dispatch-level "runtime specialization of hot paths" — no
/// codegen, and bit-identical (both dispatch modes already are).
mod shape_dispatch {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    const PROBES: u32 = 4;
    const LOCAL_CACHE_CAP: usize = 256;

    #[derive(Default, Clone, Copy)]
    struct Stat {
        serial_ns: u64,
        serial_n: u32,
        par_ns: u64,
        par_n: u32,
    }

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("COLI_SHAPE_SPECIALIZE").as_deref(),
                Ok("1") | Ok("true")
            )
        })
    }

    /// Shape key → probe statistics.
    type ShapeTable = Mutex<HashMap<(u8, usize, usize), Stat>>;

    fn table() -> &'static ShapeTable {
        static T: OnceLock<ShapeTable> = OnceLock::new();
        T.get_or_init(|| Mutex::new(HashMap::new()))
    }

    // Lock-free per-thread cache of settled decisions so steady-state matmuls
    // never contend on the global `Mutex` once probing completes.
    thread_local! {
        static LOCAL_SETTLED: RefCell<HashMap<(u8, usize, usize), bool>> =
            RefCell::new(HashMap::new());
    }

    /// Pre-dispatch: overrides `gate` per the memoized (or probing) decision.
    /// Returns `Some(used_par)` while probing (the caller then reports timing
    /// via [`post`]), `None` when disabled or already locked in.
    pub fn pre(fmt: u8, o: usize, i: usize, s_n: usize, gate: &mut usize) -> Option<bool> {
        if !enabled() || s_n == 0 {
            return None;
        }
        let key = (fmt, o, i);
        if let Some(use_par) = LOCAL_SETTLED.with(|c| c.borrow().get(&key).copied()) {
            *gate = if use_par { 1 } else { usize::MAX };
            return None;
        }
        // Poisoned-lock recovery, not a swallowed error: poisoning requires a
        // panic while the table was held, i.e. mid probe-update. The table
        // holds only plain per-shape dispatch counters — no cross-entry
        // invariants — so the worst a panic can leave is a half-counted probe
        // for one shape. The data is still trusted, and recovering the guard
        // keeps every other shape's memoized decision alive instead of
        // silently disabling the whole specialization on one transient panic
        // elsewhere in the process.
        let mut t = table().lock().unwrap_or_else(|e| e.into_inner());
        let stat = t.entry(key).or_default();
        if stat.serial_n >= PROBES && stat.par_n >= PROBES {
            // locked in: pick the faster measured mean (per call) and cache lock-free
            let s_mean = stat.serial_ns / stat.serial_n.max(1) as u64;
            let p_mean = stat.par_ns / stat.par_n.max(1) as u64;
            let use_par = p_mean < s_mean;
            *gate = if use_par { 1 } else { usize::MAX };
            LOCAL_SETTLED.with(|c| {
                let mut m = c.borrow_mut();
                if m.len() < LOCAL_CACHE_CAP || m.contains_key(&key) {
                    m.insert(key, use_par);
                }
            });
            return None;
        }
        // probing: alternate, filling whichever side has fewer samples
        let use_par = stat.par_n <= stat.serial_n;
        *gate = if use_par { 1 } else { usize::MAX };
        Some(use_par)
    }

    /// Post-dispatch: record the probe timing.
    pub fn post(fmt: u8, o: usize, i: usize, used_par: bool, ns: u64) {
        // Same poisoned-lock recovery as `pre` (see there): plain counters, no
        // invariants to protect, so the guard is recovered rather than the
        // timing discarded.
        let mut t = table().lock().unwrap_or_else(|e| e.into_inner());
        let stat = t.entry((fmt, o, i)).or_default();
        if used_par {
            stat.par_ns = stat.par_ns.saturating_add(ns);
            stat.par_n = stat.par_n.saturating_add(1);
        } else {
            stat.serial_ns = stat.serial_ns.saturating_add(ns);
            stat.serial_n = stat.serial_n.saturating_add(1);
        }
    }
}

/// [`shape_dispatch::pre`] adapter taking the typed format.
fn shape_dispatch_pre(
    fmt: QuantFmt,
    o: usize,
    i: usize,
    s_n: usize,
    gate: &mut usize,
) -> Option<bool> {
    shape_dispatch::pre(fmt as u8, o, i, s_n, gate)
}

/// [`shape_dispatch::post`] adapter taking the typed format.
fn shape_dispatch_post(fmt: QuantFmt, o: usize, i: usize, used_par: bool, ns: u64) {
    shape_dispatch::post(fmt as u8, o, i, used_par, ns);
}
