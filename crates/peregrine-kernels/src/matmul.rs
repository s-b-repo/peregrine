//! Quantized matmuls — port of `matmul_q_idot` / `matmul_i4_idot`
//! (`c/glm.c:933,942`), plus AVX2+FMA `matmul_f32` and `M_r=4, N_r=2`
//! register-blocked prefill GEMM microkernels (AVX-VNNI `vpdpbusd` + AVX2).
//!
//! Output `y[s*O + o] = dot(w_o, xq_s) as f32 * scale[o] * sx[s]`, with the
//! multiply evaluated left-to-right so results are bit-identical to the scalar
//! integer-dot definition regardless of batch size `s_n` or tile blocking.
//!
//! Loop order for `M > 1` GEMMs is **`o0` outer (`step N_r=2`), `s0` inner
//! (`step M_r=4`)**: two weight rows (`<= 17 KiB` even at `I=17408` int4) stay
//! L1D-resident while streaming the weight matrix from DRAM **once**, and `xq`
//! stays L2/L3-resident across all `o` tiles while reusing unpacked weights 4×.

use crate::idot::{
    dot_i4i8, dot_i4i8_grouped, dot_i4i8_grouped_scalar, dot_i4i8_grouped_with_sx, dot_i8i8,
    sum_i8, sum_i8_groups,
};
use crate::quant::qrow_i8_with_sum;

/// Reference row-sum helper: computes `out_sums[s] = Σ xq[s*i_n .. (s+1)*i_n]`.
pub fn sum_i8_rows(xq: &[i8], i_n: usize, s_n: usize, out_sums: &mut [i32]) {
    assert!(out_sums.len() >= s_n);
    assert!(s_n.checked_mul(i_n).is_some() && xq.len() >= s_n.saturating_mul(i_n));
    for (s, dst) in out_sums.iter_mut().take(s_n).enumerate() {
        *dst = sum_i8(&xq[s * i_n..s * i_n + i_n]);
    }
}

/// The dimensions every matmul here shares: `S` rows of activations, `I` inputs
/// per row, `O` outputs per row (weights are row-major `[O, I]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatShape {
    /// rows of activations (batch)
    pub s_n: usize,
    /// inputs per row
    pub i_n: usize,
    /// outputs per row
    pub o_n: usize,
}

impl MatShape {
    pub fn new(s_n: usize, i_n: usize, o_n: usize) -> MatShape {
        MatShape { s_n, i_n, o_n }
    }
}

/// Per-row int8 activation scratch shared by the `*_from_f32` entry points:
/// `xq` holds `S*I` quantized activations, `sx` their `S` per-row scales.
pub struct ActScratch<'a> {
    pub xq: &'a mut [i8],
    pub sx: &'a mut [f32],
}

/// Borrowed quantized activations for GEMM entry points, with optional
/// precomputed per-row integer sums (`Σ xq[s, :]`) to eliminate all `Σ x`
/// work from the inner weight loop (from [`qrow_i8_with_sum`] / [`sum_i8_rows`]).
#[derive(Clone, Copy, Debug)]
pub struct ActQuant<'a> {
    pub xq: &'a [i8],
    pub sx: &'a [f32],
    pub row_sums: Option<&'a [i32]>,
}

/// Strided output window allowing callers (e.g. `weight.rs`) to partition `o_n`
/// across worker threads and write directly into disjoint output columns
/// `y[s * stride + col_offset .. +o_n]` with zero intermediate buffers.
#[derive(Debug)]
pub struct GemmOut<'a> {
    pub y: &'a mut [f32],
    pub stride: usize,
    pub col_offset: usize,
}

impl<'a> GemmOut<'a> {
    #[inline]
    pub fn contiguous(y: &'a mut [f32], o_n: usize) -> GemmOut<'a> {
        GemmOut {
            y,
            stride: o_n,
            col_offset: 0,
        }
    }
}

/// Scalar reference for [`matmul_f32`].
pub fn matmul_f32_scalar(y: &mut [f32], x: &[f32], w: &[f32], s_n: usize, d_n: usize, o_n: usize) {
    for s in 0..s_n {
        let xs = &x[s * d_n..s * d_n + d_n];
        for o in 0..o_n {
            let wo = &w[o * d_n..o * d_n + d_n];
            let mut acc = 0f32;
            for d in 0..d_n {
                acc += xs[d] * wo[d];
            }
            y[s * o_n + o] = acc;
        }
    }
}

/// Plain f32 matmul `y[S,O] = x[S,D] · wᵀ` where weights `w` are row-major
/// `[O, D]` (one row per output). Dispatches to AVX2+FMA with an identical
/// per-`(s, o)` lane reduction tree regardless of `s_n` so `s_n == 1` matches
/// batched `s_n > 1` **bit-for-bit** (`f32::to_bits`).
pub fn matmul_f32(y: &mut [f32], x: &[f32], w: &[f32], s_n: usize, d_n: usize, o_n: usize) {
    if s_n == 0 || o_n == 0 {
        return;
    }
    assert!(s_n.checked_mul(d_n).is_some() && x.len() >= s_n.saturating_mul(d_n));
    assert!(o_n.checked_mul(d_n).is_some() && w.len() >= o_n.saturating_mul(d_n));
    assert!(s_n.checked_mul(o_n).is_some() && y.len() >= s_n.saturating_mul(o_n));
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().matmul_f32)(y, x, w, s_n, d_n, o_n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    matmul_f32_scalar(y, x, w, s_n, d_n, o_n);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{GemmOut, MatShape};
    use crate::idot::dot_i4i8_scalar;
    use crate::idot::x86::{hsum256, unpack_i4_u8_32, unpack_i4_u8_64};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// AVX2+FMA `matmul_f32` with `M_r=4` reuse of weight rows and identical
    /// per-`(s, o)` lane reduction order across `s_n == 1` and `s_n >= 4`.
    ///
    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn matmul_f32_avx2_fma(
        y: &mut [f32],
        x: &[f32],
        w: &[f32],
        s_n: usize,
        d_n: usize,
        o_n: usize,
    ) {
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let yp = y.as_mut_ptr();
        for o in 0..o_n {
            let wo = wp.add(o * d_n);
            let mut s0 = 0usize;
            while s0 + 4 <= s_n {
                let x0 = xp.add(s0 * d_n);
                let x1 = xp.add((s0 + 1) * d_n);
                let x2 = xp.add((s0 + 2) * d_n);
                let x3 = xp.add((s0 + 3) * d_n);
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                let mut d = 0usize;
                while d + 16 <= d_n {
                    let w0 = _mm256_loadu_ps(wo.add(d));
                    let w1 = _mm256_loadu_ps(wo.add(d + 8));
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(d)), w0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(d + 8)), w1, a01);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.add(d)), w0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.add(d + 8)), w1, a11);
                    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.add(d)), w0, a20);
                    a21 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.add(d + 8)), w1, a21);
                    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.add(d)), w0, a30);
                    a31 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.add(d + 8)), w1, a31);
                    d += 16;
                }
                while d + 8 <= d_n {
                    let w0 = _mm256_loadu_ps(wo.add(d));
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(d)), w0, a00);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.add(d)), w0, a10);
                    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.add(d)), w0, a20);
                    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.add(d)), w0, a30);
                    d += 8;
                }
                let mut r0 = hsum_ps(_mm256_add_ps(a00, a01));
                let mut r1 = hsum_ps(_mm256_add_ps(a10, a11));
                let mut r2 = hsum_ps(_mm256_add_ps(a20, a21));
                let mut r3 = hsum_ps(_mm256_add_ps(a30, a31));
                while d < d_n {
                    let wv = *wo.add(d);
                    r0 += *x0.add(d) * wv;
                    r1 += *x1.add(d) * wv;
                    r2 += *x2.add(d) * wv;
                    r3 += *x3.add(d) * wv;
                    d += 1;
                }
                *yp.add(s0 * o_n + o) = r0;
                *yp.add((s0 + 1) * o_n + o) = r1;
                *yp.add((s0 + 2) * o_n + o) = r2;
                *yp.add((s0 + 3) * o_n + o) = r3;
                s0 += 4;
            }
            while s0 < s_n {
                let x0 = xp.add(s0 * d_n);
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut d = 0usize;
                while d + 16 <= d_n {
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(d)), _mm256_loadu_ps(wo.add(d)), a00);
                    a01 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(x0.add(d + 8)),
                        _mm256_loadu_ps(wo.add(d + 8)),
                        a01,
                    );
                    d += 16;
                }
                while d + 8 <= d_n {
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(d)), _mm256_loadu_ps(wo.add(d)), a00);
                    d += 8;
                }
                let mut r0 = hsum_ps(_mm256_add_ps(a00, a01));
                while d < d_n {
                    r0 += *x0.add(d) * *wo.add(d);
                    d += 1;
                }
                *yp.add(s0 * o_n + o) = r0;
                s0 += 1;
            }
        }
    }

    /// Tiled `M_r=4, N_r=2` int8×int8 GEMM via AVX-VNNI `vpdpbusd` + bias-128.
    /// Bit-identical to scalar `dot_i8i8_scalar` per `(s, o)`.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub(super) unsafe fn matmul_q_gemm_vnni(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q: &[i8],
        scale: &[f32],
        shape: MatShape,
    ) {
        let MatShape { s_n, i_n, o_n } = shape;
        let bias = _mm256_set1_epi8(-128i8);
        let qp = q.as_ptr();
        let xp = xq.as_ptr();
        let yp = out.y.as_mut_ptr();
        let stride = out.stride;
        let col_off = out.col_offset;

        let mut o0 = 0usize;
        while o0 + 2 <= o_n {
            let w0p = qp.add(o0 * i_n);
            let w1p = qp.add((o0 + 1) * i_n);
            let sc0 = scale[o0];
            let sc1 = scale[o0 + 1];
            let mut s0 = 0usize;
            while s0 + 4 <= s_n {
                let x0p = xp.add(s0 * i_n);
                let x1p = xp.add((s0 + 1) * i_n);
                let x2p = xp.add((s0 + 2) * i_n);
                let x3p = xp.add((s0 + 3) * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut a01 = _mm256_setzero_si256();
                let mut a10 = _mm256_setzero_si256();
                let mut a11 = _mm256_setzero_si256();
                let mut a20 = _mm256_setzero_si256();
                let mut a21 = _mm256_setzero_si256();
                let mut a30 = _mm256_setzero_si256();
                let mut a31 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 32 <= i_n {
                    let wu0 = _mm256_xor_si256(_mm256_loadu_si256(w0p.add(k) as *const __m256i), bias);
                    let wu1 = _mm256_xor_si256(_mm256_loadu_si256(w1p.add(k) as *const __m256i), bias);
                    let xv0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let xv1 = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                    let xv2 = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                    let xv3 = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, wu0, xv0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, wu1, xv0);
                    a10 = _mm256_dpbusd_avx_epi32(a10, wu0, xv1);
                    a11 = _mm256_dpbusd_avx_epi32(a11, wu1, xv1);
                    a20 = _mm256_dpbusd_avx_epi32(a20, wu0, xv2);
                    a21 = _mm256_dpbusd_avx_epi32(a21, wu1, xv2);
                    a30 = _mm256_dpbusd_avx_epi32(a30, wu0, xv3);
                    a31 = _mm256_dpbusd_avx_epi32(a31, wu1, xv3);
                    k += 32;
                }
                let accs = [(a00, a01), (a10, a11), (a20, a21), (a30, a31)];
                for (m, &(acc0, acc1)) in accs.iter().enumerate() {
                    let s = s0 + m;
                    let xs = xp.add(s * i_n);
                    let mut d0 = hsum256(acc0);
                    let mut d1 = hsum256(acc1);
                    let mut kt = k;
                    while kt < i_n {
                        let xv = *xs.add(kt) as i32;
                        d0 = d0.wrapping_add(((*w0p.add(kt) as i32) + 128) * xv);
                        d1 = d1.wrapping_add(((*w1p.add(kt) as i32) + 128) * xv);
                        kt += 1;
                    }
                    let corr = row_sums[s].wrapping_shl(7);
                    d0 = d0.wrapping_sub(corr);
                    d1 = d1.wrapping_sub(corr);
                    let sxs = sx[s];
                    let row = yp.add(s * stride + col_off + o0);
                    *row = d0 as f32 * sc0 * sxs;
                    *row.add(1) = d1 as f32 * sc1 * sxs;
                }
                s0 += 4;
            }
            while s0 < s_n {
                let x0p = xp.add(s0 * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut a01 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 32 <= i_n {
                    let wu0 = _mm256_xor_si256(_mm256_loadu_si256(w0p.add(k) as *const __m256i), bias);
                    let wu1 = _mm256_xor_si256(_mm256_loadu_si256(w1p.add(k) as *const __m256i), bias);
                    let xv0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, wu0, xv0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, wu1, xv0);
                    k += 32;
                }
                let mut d0 = hsum256(a00);
                let mut d1 = hsum256(a01);
                while k < i_n {
                    let xv = *x0p.add(k) as i32;
                    d0 = d0.wrapping_add(((*w0p.add(k) as i32) + 128) * xv);
                    d1 = d1.wrapping_add(((*w1p.add(k) as i32) + 128) * xv);
                    k += 1;
                }
                let corr = row_sums[s0].wrapping_shl(7);
                let sxs = sx[s0];
                let row = yp.add(s0 * stride + col_off + o0);
                *row = d0.wrapping_sub(corr) as f32 * sc0 * sxs;
                *row.add(1) = d1.wrapping_sub(corr) as f32 * sc1 * sxs;
                s0 += 1;
            }
            o0 += 2;
        }
        if o0 < o_n {
            let w0p = qp.add(o0 * i_n);
            let sc0 = scale[o0];
            let mut s0 = 0usize;
            while s0 < s_n {
                let x0p = xp.add(s0 * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 32 <= i_n {
                    let wu0 = _mm256_xor_si256(_mm256_loadu_si256(w0p.add(k) as *const __m256i), bias);
                    let xv0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, wu0, xv0);
                    k += 32;
                }
                let mut d0 = hsum256(a00);
                while k < i_n {
                    d0 = d0.wrapping_add(((*w0p.add(k) as i32) + 128) * (*x0p.add(k) as i32));
                    k += 1;
                }
                d0 = d0.wrapping_sub(row_sums[s0].wrapping_shl(7));
                *yp.add(s0 * stride + col_off + o0) = d0 as f32 * sc0 * sx[s0];
                s0 += 1;
            }
        }
    }

    /// Tiled `M_r=4, N_r=2` packed-int4 GEMM via AVX-VNNI `vpdpbusd` + bias-out.
    /// Zero `sub_epi8`, zero `sign_epi8`, zero `Σx` inside inner K loop!
    /// Streams `q4` once (L1D-resident pair of weight rows), reuses unpacked
    /// weights across 4 activation rows at a time.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub(super) unsafe fn matmul_i4_gemm_vnni(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
    ) {
        let MatShape { s_n, i_n, o_n } = shape;
        let rb = i_n.div_ceil(2);
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let qp = q4.as_ptr();
        let xp = xq.as_ptr();
        let yp = out.y.as_mut_ptr();
        let stride = out.stride;
        let col_off = out.col_offset;

        let mut o0 = 0usize;
        while o0 + 2 <= o_n {
            let w0p = qp.add(o0 * rb);
            let w1p = qp.add((o0 + 1) * rb);
            let sc0 = scale[o0];
            let sc1 = scale[o0 + 1];
            let mut s0 = 0usize;
            while s0 + 4 <= s_n {
                let x0p = xp.add(s0 * i_n);
                let x1p = xp.add((s0 + 1) * i_n);
                let x2p = xp.add((s0 + 2) * i_n);
                let x3p = xp.add((s0 + 3) * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut a01 = _mm256_setzero_si256();
                let mut a10 = _mm256_setzero_si256();
                let mut a11 = _mm256_setzero_si256();
                let mut a20 = _mm256_setzero_si256();
                let mut a21 = _mm256_setzero_si256();
                let mut a30 = _mm256_setzero_si256();
                let mut a31 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 64 <= i_n {
                    let (u0a, u0b) = unpack_i4_u8_64(w0p.add(k >> 1), m4);
                    let (u1a, u1b) = unpack_i4_u8_64(w1p.add(k >> 1), m4);
                    let x0a = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let x0b = _mm256_loadu_si256(x0p.add(k + 32) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0a, x0a);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0b, x0b);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1a, x0a);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1b, x0b);

                    let x1a = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                    let x1b = _mm256_loadu_si256(x1p.add(k + 32) as *const __m256i);
                    a10 = _mm256_dpbusd_avx_epi32(a10, u0a, x1a);
                    a10 = _mm256_dpbusd_avx_epi32(a10, u0b, x1b);
                    a11 = _mm256_dpbusd_avx_epi32(a11, u1a, x1a);
                    a11 = _mm256_dpbusd_avx_epi32(a11, u1b, x1b);

                    let x2a = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                    let x2b = _mm256_loadu_si256(x2p.add(k + 32) as *const __m256i);
                    a20 = _mm256_dpbusd_avx_epi32(a20, u0a, x2a);
                    a20 = _mm256_dpbusd_avx_epi32(a20, u0b, x2b);
                    a21 = _mm256_dpbusd_avx_epi32(a21, u1a, x2a);
                    a21 = _mm256_dpbusd_avx_epi32(a21, u1b, x2b);

                    let x3a = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                    let x3b = _mm256_loadu_si256(x3p.add(k + 32) as *const __m256i);
                    a30 = _mm256_dpbusd_avx_epi32(a30, u0a, x3a);
                    a30 = _mm256_dpbusd_avx_epi32(a30, u0b, x3b);
                    a31 = _mm256_dpbusd_avx_epi32(a31, u1a, x3a);
                    a31 = _mm256_dpbusd_avx_epi32(a31, u1b, x3b);
                    k += 64;
                }
                while k + 32 <= i_n {
                    let u0 = unpack_i4_u8_32(w0p.add(k >> 1), m4_128);
                    let u1 = unpack_i4_u8_32(w1p.add(k >> 1), m4_128);
                    let x0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let x1 = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                    let x2 = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                    let x3 = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0, x0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1, x0);
                    a10 = _mm256_dpbusd_avx_epi32(a10, u0, x1);
                    a11 = _mm256_dpbusd_avx_epi32(a11, u1, x1);
                    a20 = _mm256_dpbusd_avx_epi32(a20, u0, x2);
                    a21 = _mm256_dpbusd_avx_epi32(a21, u1, x2);
                    a30 = _mm256_dpbusd_avx_epi32(a30, u0, x3);
                    a31 = _mm256_dpbusd_avx_epi32(a31, u1, x3);
                    k += 32;
                }
                let accs = [(a00, a01), (a10, a11), (a20, a21), (a30, a31)];
                for (m, &(acc0, acc1)) in accs.iter().enumerate() {
                    let s = s0 + m;
                    let mut d0 = hsum256(acc0).wrapping_sub(row_sums[s].wrapping_shl(3));
                    let mut d1 = hsum256(acc1).wrapping_sub(row_sums[s].wrapping_shl(3));
                    if k < i_n {
                        // Undo bias subtraction on tail since dot_i4i8_scalar is already biased.
                        let xs = &xq[s * i_n + k..s * i_n + i_n];
                        let tail_sx: i32 = xs.iter().map(|&v| v as i32).sum();
                        d0 = d0
                            .wrapping_add(tail_sx.wrapping_shl(3))
                            .wrapping_add(dot_i4i8_scalar(&q4[o0 * rb + (k >> 1)..], xs, i_n - k));
                        d1 = d1
                            .wrapping_add(tail_sx.wrapping_shl(3))
                            .wrapping_add(dot_i4i8_scalar(
                                &q4[(o0 + 1) * rb + (k >> 1)..],
                                xs,
                                i_n - k,
                            ));
                    }
                    let sxs = sx[s];
                    let row = yp.add(s * stride + col_off + o0);
                    *row = d0 as f32 * sc0 * sxs;
                    *row.add(1) = d1 as f32 * sc1 * sxs;
                }
                s0 += 4;
            }
            while s0 < s_n {
                let x0p = xp.add(s0 * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut a01 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 64 <= i_n {
                    let (u0a, u0b) = unpack_i4_u8_64(w0p.add(k >> 1), m4);
                    let (u1a, u1b) = unpack_i4_u8_64(w1p.add(k >> 1), m4);
                    let xa = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let xb = _mm256_loadu_si256(x0p.add(k + 32) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0a, xa);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0b, xb);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1a, xa);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1b, xb);
                    k += 64;
                }
                while k + 32 <= i_n {
                    let u0 = unpack_i4_u8_32(w0p.add(k >> 1), m4_128);
                    let u1 = unpack_i4_u8_32(w1p.add(k >> 1), m4_128);
                    let x0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    a00 = _mm256_dpbusd_avx_epi32(a00, u0, x0);
                    a01 = _mm256_dpbusd_avx_epi32(a01, u1, x0);
                    k += 32;
                }
                let mut d0 = hsum256(a00).wrapping_sub(row_sums[s0].wrapping_shl(3));
                let mut d1 = hsum256(a01).wrapping_sub(row_sums[s0].wrapping_shl(3));
                if k < i_n {
                    let xs = &xq[s0 * i_n + k..s0 * i_n + i_n];
                    let tail_sx: i32 = xs.iter().map(|&v| v as i32).sum();
                    d0 = d0
                        .wrapping_add(tail_sx.wrapping_shl(3))
                        .wrapping_add(dot_i4i8_scalar(&q4[o0 * rb + (k >> 1)..], xs, i_n - k));
                    d1 = d1
                        .wrapping_add(tail_sx.wrapping_shl(3))
                        .wrapping_add(dot_i4i8_scalar(
                            &q4[(o0 + 1) * rb + (k >> 1)..],
                            xs,
                            i_n - k,
                        ));
                }
                let sxs = sx[s0];
                let row = yp.add(s0 * stride + col_off + o0);
                *row = d0 as f32 * sc0 * sxs;
                *row.add(1) = d1 as f32 * sc1 * sxs;
                s0 += 1;
            }
            o0 += 2;
        }
        if o0 < o_n {
            let w0p = qp.add(o0 * rb);
            let sc0 = scale[o0];
            let mut s0 = 0usize;
            while s0 < s_n {
                let x0p = xp.add(s0 * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 64 <= i_n {
                    let (u0a, u0b) = unpack_i4_u8_64(w0p.add(k >> 1), m4);
                    a00 = _mm256_dpbusd_avx_epi32(
                        a00,
                        u0a,
                        _mm256_loadu_si256(x0p.add(k) as *const __m256i),
                    );
                    a00 = _mm256_dpbusd_avx_epi32(
                        a00,
                        u0b,
                        _mm256_loadu_si256(x0p.add(k + 32) as *const __m256i),
                    );
                    k += 64;
                }
                while k + 32 <= i_n {
                    let u0 = unpack_i4_u8_32(w0p.add(k >> 1), m4_128);
                    a00 = _mm256_dpbusd_avx_epi32(
                        a00,
                        u0,
                        _mm256_loadu_si256(x0p.add(k) as *const __m256i),
                    );
                    k += 32;
                }
                let mut d0 = hsum256(a00).wrapping_sub(row_sums[s0].wrapping_shl(3));
                if k < i_n {
                    let xs = &xq[s0 * i_n + k..s0 * i_n + i_n];
                    let tail_sx: i32 = xs.iter().map(|&v| v as i32).sum();
                    d0 = d0
                        .wrapping_add(tail_sx.wrapping_shl(3))
                        .wrapping_add(dot_i4i8_scalar(&q4[o0 * rb + (k >> 1)..], xs, i_n - k));
                }
                *yp.add(s0 * stride + col_off + o0) = d0 as f32 * sc0 * sx[s0];
                s0 += 1;
            }
        }
    }

    /// Tiled `M_r=4, N_r=2` packed-int4 GEMM via plain AVX2 `maddubs` + bias-out.
    ///
    /// # Safety
    /// CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matmul_i4_gemm_avx2(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
    ) {
        let MatShape { s_n, i_n, o_n } = shape;
        let rb = i_n.div_ceil(2);
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let qp = q4.as_ptr();
        let xp = xq.as_ptr();
        let yp = out.y.as_mut_ptr();
        let stride = out.stride;
        let col_off = out.col_offset;

        let mut o0 = 0usize;
        while o0 + 2 <= o_n {
            let w0p = qp.add(o0 * rb);
            let w1p = qp.add((o0 + 1) * rb);
            let sc0 = scale[o0];
            let sc1 = scale[o0 + 1];
            let mut s0 = 0usize;
            while s0 + 4 <= s_n {
                let x0p = xp.add(s0 * i_n);
                let x1p = xp.add((s0 + 1) * i_n);
                let x2p = xp.add((s0 + 2) * i_n);
                let x3p = xp.add((s0 + 3) * i_n);
                let mut a00 = _mm256_setzero_si256();
                let mut a01 = _mm256_setzero_si256();
                let mut a10 = _mm256_setzero_si256();
                let mut a11 = _mm256_setzero_si256();
                let mut a20 = _mm256_setzero_si256();
                let mut a21 = _mm256_setzero_si256();
                let mut a30 = _mm256_setzero_si256();
                let mut a31 = _mm256_setzero_si256();
                let mut k = 0usize;
                while k + 64 <= i_n {
                    let (u0a, u0b) = unpack_i4_u8_64(w0p.add(k >> 1), m4);
                    let (u1a, u1b) = unpack_i4_u8_64(w1p.add(k >> 1), m4);
                    let x0a = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let x0b = _mm256_loadu_si256(x0p.add(k + 32) as *const __m256i);
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(u0a, x0a), ones16));
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(u0b, x0b), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(u1a, x0a), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(u1b, x0b), ones16));

                    let x1a = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                    let x1b = _mm256_loadu_si256(x1p.add(k + 32) as *const __m256i);
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(u0a, x1a), ones16));
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(u0b, x1b), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(u1a, x1a), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(u1b, x1b), ones16));

                    let x2a = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                    let x2b = _mm256_loadu_si256(x2p.add(k + 32) as *const __m256i);
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(u0a, x2a), ones16));
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(u0b, x2b), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(u1a, x2a), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(u1b, x2b), ones16));

                    let x3a = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                    let x3b = _mm256_loadu_si256(x3p.add(k + 32) as *const __m256i);
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(u0a, x3a), ones16));
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(u0b, x3b), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(u1a, x3a), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(u1b, x3b), ones16));
                    k += 64;
                }
                while k + 32 <= i_n {
                    let u0 = unpack_i4_u8_32(w0p.add(k >> 1), m4_128);
                    let u1 = unpack_i4_u8_32(w1p.add(k >> 1), m4_128);
                    let x0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                    let x1 = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                    let x2 = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                    let x3 = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x0), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x0), ones16));
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x1), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x1), ones16));
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x2), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x2), ones16));
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, x3), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, x3), ones16));
                    k += 32;
                }
                let accs = [(a00, a01), (a10, a11), (a20, a21), (a30, a31)];
                for (m, &(acc0, acc1)) in accs.iter().enumerate() {
                    let s = s0 + m;
                    let mut d0 = hsum256(acc0).wrapping_sub(row_sums[s].wrapping_shl(3));
                    let mut d1 = hsum256(acc1).wrapping_sub(row_sums[s].wrapping_shl(3));
                    if k < i_n {
                        let xs = &xq[s * i_n + k..s * i_n + i_n];
                        let tail_sx: i32 = xs.iter().map(|&v| v as i32).sum();
                        d0 = d0
                            .wrapping_add(tail_sx.wrapping_shl(3))
                            .wrapping_add(dot_i4i8_scalar(&q4[o0 * rb + (k >> 1)..], xs, i_n - k));
                        d1 = d1
                            .wrapping_add(tail_sx.wrapping_shl(3))
                            .wrapping_add(dot_i4i8_scalar(
                                &q4[(o0 + 1) * rb + (k >> 1)..],
                                xs,
                                i_n - k,
                            ));
                    }
                    let sxs = sx[s];
                    let row = yp.add(s * stride + col_off + o0);
                    *row = d0 as f32 * sc0 * sxs;
                    *row.add(1) = d1 as f32 * sc1 * sxs;
                }
                s0 += 4;
            }
            while s0 < s_n {
                let d0 = crate::idot::x86::dot_i4i8_avx2(
                    &q4[o0 * rb..o0 * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    i_n,
                );
                let d1 = crate::idot::x86::dot_i4i8_avx2(
                    &q4[(o0 + 1) * rb..(o0 + 1) * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    i_n,
                );
                let sxs = sx[s0];
                let row = yp.add(s0 * stride + col_off + o0);
                *row = d0 as f32 * sc0 * sxs;
                *row.add(1) = d1 as f32 * sc1 * sxs;
                s0 += 1;
            }
            o0 += 2;
        }
        if o0 < o_n {
            let sc0 = scale[o0];
            for s0 in 0..s_n {
                let d0 = crate::idot::x86::dot_i4i8_avx2(
                    &q4[o0 * rb..o0 * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    i_n,
                );
                *yp.add(s0 * stride + col_off + o0) = d0 as f32 * sc0 * sx[s0];
            }
        }
    }

    /// Tiled `M_r=4, N_r=2` grouped packed-int4 GEMM via AVX-VNNI `vpdpbusd`
    /// with precomputed `group_sx[s * ng + g]`. Accumulates per-group scales
    /// in exact group order `g = 0..ng`, so output is **bit-identical** to
    /// `dot_i4i8_grouped_scalar`. Precondition: `gs > 0 && gs & 1 == 0`.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub(super) unsafe fn matmul_i4g_gemm_vnni(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        group_sx: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
        gs: usize,
    ) {
        let MatShape { s_n, i_n, o_n } = shape;
        let rb = i_n.div_ceil(2);
        let ng = i_n.div_ceil(gs);
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let qp = q4.as_ptr();
        let xp = xq.as_ptr();
        let yp = out.y.as_mut_ptr();
        let stride = out.stride;
        let col_off = out.col_offset;

        let mut o0 = 0usize;
        while o0 + 2 <= o_n {
            let w0p = qp.add(o0 * rb);
            let w1p = qp.add((o0 + 1) * rb);
            let sc0_row = &scale[o0 * ng..o0 * ng + ng];
            let sc1_row = &scale[(o0 + 1) * ng..(o0 + 1) * ng + ng];
            let mut s0 = 0usize;
            while s0 + 4 <= s_n {
                let x0p = xp.add(s0 * i_n);
                let x1p = xp.add((s0 + 1) * i_n);
                let x2p = xp.add((s0 + 2) * i_n);
                let x3p = xp.add((s0 + 3) * i_n);
                let mut f00 = 0f32;
                let mut f01 = 0f32;
                let mut f10 = 0f32;
                let mut f11 = 0f32;
                let mut f20 = 0f32;
                let mut f21 = 0f32;
                let mut f30 = 0f32;
                let mut f31 = 0f32;
                let mut start = 0usize;
                let mut g = 0usize;
                while start < i_n {
                    let len = gs.min(i_n - start);
                    let g_end = start + len;
                    let sw0 = sc0_row[g];
                    let sw1 = sc1_row[g];
                    if len & 31 == 0 {
                        let mut a00 = _mm256_setzero_si256();
                        let mut a01 = _mm256_setzero_si256();
                        let mut a10 = _mm256_setzero_si256();
                        let mut a11 = _mm256_setzero_si256();
                        let mut a20 = _mm256_setzero_si256();
                        let mut a21 = _mm256_setzero_si256();
                        let mut a30 = _mm256_setzero_si256();
                        let mut a31 = _mm256_setzero_si256();
                        let mut k = start;
                        while k + 64 <= g_end {
                            let (u0a, u0b) = unpack_i4_u8_64(w0p.add(k >> 1), m4);
                            let (u1a, u1b) = unpack_i4_u8_64(w1p.add(k >> 1), m4);
                            let x0a = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                            let x0b = _mm256_loadu_si256(x0p.add(k + 32) as *const __m256i);
                            a00 = _mm256_dpbusd_avx_epi32(a00, u0a, x0a);
                            a00 = _mm256_dpbusd_avx_epi32(a00, u0b, x0b);
                            a01 = _mm256_dpbusd_avx_epi32(a01, u1a, x0a);
                            a01 = _mm256_dpbusd_avx_epi32(a01, u1b, x0b);

                            let x1a = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                            let x1b = _mm256_loadu_si256(x1p.add(k + 32) as *const __m256i);
                            a10 = _mm256_dpbusd_avx_epi32(a10, u0a, x1a);
                            a10 = _mm256_dpbusd_avx_epi32(a10, u0b, x1b);
                            a11 = _mm256_dpbusd_avx_epi32(a11, u1a, x1a);
                            a11 = _mm256_dpbusd_avx_epi32(a11, u1b, x1b);

                            let x2a = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                            let x2b = _mm256_loadu_si256(x2p.add(k + 32) as *const __m256i);
                            a20 = _mm256_dpbusd_avx_epi32(a20, u0a, x2a);
                            a20 = _mm256_dpbusd_avx_epi32(a20, u0b, x2b);
                            a21 = _mm256_dpbusd_avx_epi32(a21, u1a, x2a);
                            a21 = _mm256_dpbusd_avx_epi32(a21, u1b, x2b);

                            let x3a = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                            let x3b = _mm256_loadu_si256(x3p.add(k + 32) as *const __m256i);
                            a30 = _mm256_dpbusd_avx_epi32(a30, u0a, x3a);
                            a30 = _mm256_dpbusd_avx_epi32(a30, u0b, x3b);
                            a31 = _mm256_dpbusd_avx_epi32(a31, u1a, x3a);
                            a31 = _mm256_dpbusd_avx_epi32(a31, u1b, x3b);
                            k += 64;
                        }
                        while k + 32 <= g_end {
                            let u0 = unpack_i4_u8_32(w0p.add(k >> 1), m4_128);
                            let u1 = unpack_i4_u8_32(w1p.add(k >> 1), m4_128);
                            let x0 = _mm256_loadu_si256(x0p.add(k) as *const __m256i);
                            let x1 = _mm256_loadu_si256(x1p.add(k) as *const __m256i);
                            let x2 = _mm256_loadu_si256(x2p.add(k) as *const __m256i);
                            let x3 = _mm256_loadu_si256(x3p.add(k) as *const __m256i);
                            a00 = _mm256_dpbusd_avx_epi32(a00, u0, x0);
                            a01 = _mm256_dpbusd_avx_epi32(a01, u1, x0);
                            a10 = _mm256_dpbusd_avx_epi32(a10, u0, x1);
                            a11 = _mm256_dpbusd_avx_epi32(a11, u1, x1);
                            a20 = _mm256_dpbusd_avx_epi32(a20, u0, x2);
                            a21 = _mm256_dpbusd_avx_epi32(a21, u1, x2);
                            a30 = _mm256_dpbusd_avx_epi32(a30, u0, x3);
                            a31 = _mm256_dpbusd_avx_epi32(a31, u1, x3);
                            k += 32;
                        }
                        let b0 = group_sx[s0 * ng + g].wrapping_shl(3);
                        let b1 = group_sx[(s0 + 1) * ng + g].wrapping_shl(3);
                        let b2 = group_sx[(s0 + 2) * ng + g].wrapping_shl(3);
                        let b3 = group_sx[(s0 + 3) * ng + g].wrapping_shl(3);
                        f00 += sw0 * hsum256(a00).wrapping_sub(b0) as f32;
                        f01 += sw1 * hsum256(a01).wrapping_sub(b0) as f32;
                        f10 += sw0 * hsum256(a10).wrapping_sub(b1) as f32;
                        f11 += sw1 * hsum256(a11).wrapping_sub(b1) as f32;
                        f20 += sw0 * hsum256(a20).wrapping_sub(b2) as f32;
                        f21 += sw1 * hsum256(a21).wrapping_sub(b2) as f32;
                        f30 += sw0 * hsum256(a30).wrapping_sub(b3) as f32;
                        f31 += sw1 * hsum256(a31).wrapping_sub(b3) as f32;
                    } else {
                        let w0s = &q4[o0 * rb + (start >> 1)..];
                        let w1s = &q4[(o0 + 1) * rb + (start >> 1)..];
                        f00 += sw0 * dot_i4i8_scalar(w0s, &xq[s0 * i_n + start..], len) as f32;
                        f01 += sw1 * dot_i4i8_scalar(w1s, &xq[s0 * i_n + start..], len) as f32;
                        f10 += sw0 * dot_i4i8_scalar(w0s, &xq[(s0 + 1) * i_n + start..], len) as f32;
                        f11 += sw1 * dot_i4i8_scalar(w1s, &xq[(s0 + 1) * i_n + start..], len) as f32;
                        f20 += sw0 * dot_i4i8_scalar(w0s, &xq[(s0 + 2) * i_n + start..], len) as f32;
                        f21 += sw1 * dot_i4i8_scalar(w1s, &xq[(s0 + 2) * i_n + start..], len) as f32;
                        f30 += sw0 * dot_i4i8_scalar(w0s, &xq[(s0 + 3) * i_n + start..], len) as f32;
                        f31 += sw1 * dot_i4i8_scalar(w1s, &xq[(s0 + 3) * i_n + start..], len) as f32;
                    }
                    start = g_end;
                    g += 1;
                }
                let r0 = yp.add(s0 * stride + col_off + o0);
                *r0 = f00 * sx[s0];
                *r0.add(1) = f01 * sx[s0];
                let r1 = yp.add((s0 + 1) * stride + col_off + o0);
                *r1 = f10 * sx[s0 + 1];
                *r1.add(1) = f11 * sx[s0 + 1];
                let r2 = yp.add((s0 + 2) * stride + col_off + o0);
                *r2 = f20 * sx[s0 + 2];
                *r2.add(1) = f21 * sx[s0 + 2];
                let r3 = yp.add((s0 + 3) * stride + col_off + o0);
                *r3 = f30 * sx[s0 + 3];
                *r3.add(1) = f31 * sx[s0 + 3];
                s0 += 4;
            }
            while s0 < s_n {
                let d0 = crate::idot::x86::dot_i4i8_grouped_with_sx_vnni(
                    &q4[o0 * rb..o0 * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    &group_sx[s0 * ng..s0 * ng + ng],
                    sc0_row,
                    i_n,
                    gs,
                );
                let d1 = crate::idot::x86::dot_i4i8_grouped_with_sx_vnni(
                    &q4[(o0 + 1) * rb..(o0 + 1) * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    &group_sx[s0 * ng..s0 * ng + ng],
                    sc1_row,
                    i_n,
                    gs,
                );
                let row = yp.add(s0 * stride + col_off + o0);
                *row = d0 * sx[s0];
                *row.add(1) = d1 * sx[s0];
                s0 += 1;
            }
            o0 += 2;
        }
        if o0 < o_n {
            let sc0_row = &scale[o0 * ng..o0 * ng + ng];
            for s0 in 0..s_n {
                let d0 = crate::idot::x86::dot_i4i8_grouped_with_sx_vnni(
                    &q4[o0 * rb..o0 * rb + rb],
                    &xq[s0 * i_n..s0 * i_n + i_n],
                    &group_sx[s0 * ng..s0 * ng + ng],
                    sc0_row,
                    i_n,
                    gs,
                );
                *yp.add(s0 * stride + col_off + o0) = d0 * sx[s0];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_dispatch {
    use super::*;
    use std::sync::OnceLock;

    pub(super) struct Dispatch {
        pub(super) matmul_f32: fn(&mut [f32], &[f32], &[f32], usize, usize, usize),
        pub(super) has_vnni: bool,
        pub(super) has_avx2: bool,
    }

    #[inline(never)]
    fn matmul_f32_avx2_fma_w(
        y: &mut [f32],
        x: &[f32],
        w: &[f32],
        s_n: usize,
        d_n: usize,
        o_n: usize,
    ) {
        unsafe { x86::matmul_f32_avx2_fma(y, x, w, s_n, d_n, o_n) }
    }

    #[inline(never)]
    fn matmul_f32_scalar_w(
        y: &mut [f32],
        x: &[f32],
        w: &[f32],
        s_n: usize,
        d_n: usize,
        o_n: usize,
    ) {
        matmul_f32_scalar(y, x, w, s_n, d_n, o_n)
    }

    #[inline(never)]
    pub(super) fn matmul_q_gemm_vnni_w(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q: &[i8],
        scale: &[f32],
        shape: MatShape,
    ) {
        unsafe { x86::matmul_q_gemm_vnni(out, xq, sx, row_sums, q, scale, shape) }
    }

    #[inline(never)]
    pub(super) fn matmul_i4_gemm_vnni_w(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
    ) {
        unsafe { x86::matmul_i4_gemm_vnni(out, xq, sx, row_sums, q4, scale, shape) }
    }

    #[inline(never)]
    pub(super) fn matmul_i4_gemm_avx2_w(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        row_sums: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
    ) {
        unsafe { x86::matmul_i4_gemm_avx2(out, xq, sx, row_sums, q4, scale, shape) }
    }

    #[inline(never)]
    pub(super) fn matmul_i4g_gemm_vnni_w(
        out: GemmOut<'_>,
        xq: &[i8],
        sx: &[f32],
        group_sx: &[i32],
        q4: &[u8],
        scale: &[f32],
        shape: MatShape,
        gs: usize,
    ) {
        unsafe { x86::matmul_i4g_gemm_vnni(out, xq, sx, group_sx, q4, scale, shape, gs) }
    }

    #[inline]
    pub(super) fn table() -> &'static Dispatch {
        static TABLE: OnceLock<Dispatch> = OnceLock::new();
        TABLE.get_or_init(|| {
            let has_avx2 = std::is_x86_feature_detected!("avx2");
            let has_fma = has_avx2 && std::is_x86_feature_detected!("fma");
            let has_vnni = has_avx2 && std::is_x86_feature_detected!("avxvnni");
            Dispatch {
                matmul_f32: if has_fma {
                    matmul_f32_avx2_fma_w
                } else {
                    matmul_f32_scalar_w
                },
                has_vnni,
                has_avx2,
            }
        })
    }
}

/// Validate `GemmOut` bounds and ensure adjacent output rows cannot overlap
/// (`stride >= col_offset + o_n` when `s_n > 1`), using checked arithmetic.
fn validate_gemm_out(out: &GemmOut<'_>, s_n: usize, o_n: usize) -> bool {
    let row_end = match out.col_offset.checked_add(o_n) {
        Some(v) => v,
        None => {
            assert!(out.col_offset.checked_add(o_n).is_some(), "GemmOut col_offset + o_n overflow");
            return false;
        }
    };
    assert!(
        s_n <= 1 || out.stride >= row_end,
        "GemmOut stride {} < col_offset + o_n ({})",
        out.stride,
        row_end
    );
    let needed = (s_n - 1)
        .checked_mul(out.stride)
        .and_then(|v| v.checked_add(row_end));
    assert!(needed.is_some(), "GemmOut buffer size overflow");
    let needed = match needed {
        Some(v) => v,
        None => return false,
    };
    assert!(
        out.y.len() >= needed,
        "GemmOut y.len() {} < required {}",
        out.y.len(),
        needed
    );
    true
}

/// Tiled int8×int8 GEMM writing into a strided output window [`GemmOut`].
pub fn matmul_q_gemm_into(
    out: GemmOut<'_>,
    act: ActQuant<'_>,
    q: &[i8],
    scale: &[f32],
    shape: MatShape,
) {
    let MatShape { s_n, i_n, o_n } = shape;
    if s_n == 0 || o_n == 0 {
        return;
    }
    if !validate_gemm_out(&out, s_n, o_n) {
        return;
    }
    assert!(act.xq.len() >= s_n.saturating_mul(i_n) && s_n.checked_mul(i_n).is_some());
    assert!(act.sx.len() >= s_n);
    if let Some(rs) = act.row_sums {
        assert!(rs.len() >= s_n);
    }
    assert!(o_n.checked_mul(i_n).is_some() && q.len() >= o_n.saturating_mul(i_n));
    assert!(scale.len() >= o_n);
    #[cfg(target_arch = "x86_64")]
    if s_n >= 4 && x86_dispatch::table().has_vnni {
        if let Some(rs) = act.row_sums {
            x86_dispatch::matmul_q_gemm_vnni_w(out, act.xq, act.sx, rs, q, scale, shape);
            return;
        }
        let mut buf = [0i32; 64];
        if s_n <= 64 {
            sum_i8_rows(act.xq, i_n, s_n, &mut buf[..s_n]);
            x86_dispatch::matmul_q_gemm_vnni_w(out, act.xq, act.sx, &buf[..s_n], q, scale, shape);
        } else {
            let mut sums = vec![0i32; s_n];
            sum_i8_rows(act.xq, i_n, s_n, &mut sums);
            x86_dispatch::matmul_q_gemm_vnni_w(out, act.xq, act.sx, &sums, q, scale, shape);
        }
        return;
    }
    for o in 0..o_n {
        let w = &q[o * i_n..o * i_n + i_n];
        let sc = scale[o];
        for s in 0..s_n {
            let xs = &act.xq[s * i_n..s * i_n + i_n];
            let d = dot_i8i8(w, xs, i_n) as f32;
            out.y[s * out.stride + out.col_offset + o] = d * sc * act.sx[s];
        }
    }
}

/// Tiled packed-int4 GEMM writing into a strided output window [`GemmOut`].
pub fn matmul_i4_gemm_into(
    out: GemmOut<'_>,
    act: ActQuant<'_>,
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
) {
    let MatShape { s_n, i_n, o_n } = shape;
    if s_n == 0 || o_n == 0 {
        return;
    }
    if !validate_gemm_out(&out, s_n, o_n) {
        return;
    }
    let rb = i_n.div_ceil(2);
    assert!(s_n.checked_mul(i_n).is_some() && act.xq.len() >= s_n.saturating_mul(i_n));
    assert!(act.sx.len() >= s_n);
    if let Some(rs) = act.row_sums {
        assert!(rs.len() >= s_n);
    }
    assert!(o_n.checked_mul(rb).is_some() && q4.len() >= o_n.saturating_mul(rb));
    assert!(scale.len() >= o_n);
    #[cfg(target_arch = "x86_64")]
    if s_n >= 4 && x86_dispatch::table().has_avx2 {
        let call = if x86_dispatch::table().has_vnni {
            x86_dispatch::matmul_i4_gemm_vnni_w
        } else {
            x86_dispatch::matmul_i4_gemm_avx2_w
        };
        if let Some(rs) = act.row_sums {
            call(out, act.xq, act.sx, rs, q4, scale, shape);
            return;
        }
        let mut buf = [0i32; 64];
        if s_n <= 64 {
            sum_i8_rows(act.xq, i_n, s_n, &mut buf[..s_n]);
            call(out, act.xq, act.sx, &buf[..s_n], q4, scale, shape);
        } else {
            let mut sums = vec![0i32; s_n];
            sum_i8_rows(act.xq, i_n, s_n, &mut sums);
            call(out, act.xq, act.sx, &sums, q4, scale, shape);
        }
        return;
    }
    for o in 0..o_n {
        let w = &q4[o * rb..o * rb + rb];
        let sc = scale[o];
        for s in 0..s_n {
            let xs = &act.xq[s * i_n..s * i_n + i_n];
            let d = dot_i4i8(w, xs, i_n) as f32;
            out.y[s * out.stride + out.col_offset + o] = d * sc * act.sx[s];
        }
    }
}

/// Run grouped packed-int4 GEMM using precomputed `gsx[s * ng + g]`.
/// Precondition: `gs > 0 && gs & 1 == 0 && i_n > 0` and validated bounds.
fn run_i4g_gemm_with_gsx(
    out: GemmOut<'_>,
    act: ActQuant<'_>,
    gsx: &[i32],
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
) {
    let MatShape { s_n, i_n, o_n } = shape;
    let rb = i_n.div_ceil(2);
    let ng = i_n.div_ceil(gs);
    #[cfg(target_arch = "x86_64")]
    if s_n >= 4 && x86_dispatch::table().has_vnni {
        x86_dispatch::matmul_i4g_gemm_vnni_w(out, act.xq, act.sx, gsx, q4, scale, shape, gs);
        return;
    }
    for o in 0..o_n {
        let w = &q4[o * rb..o * rb + rb];
        let sc = &scale[o * ng..o * ng + ng];
        for s in 0..s_n {
            let xs = &act.xq[s * i_n..s * i_n + i_n];
            let d = dot_i4i8_grouped_with_sx(w, xs, &gsx[s * ng..s * ng + ng], sc, i_n, gs);
            out.y[s * out.stride + out.col_offset + o] = d * act.sx[s];
        }
    }
}

/// Zero-alloc tiled grouped packed-int4 GEMM writing into a strided output
/// window [`GemmOut`], reusing caller-provided `gsx_scratch` (must hold at
/// least `shape.s_n * shape.i_n.div_ceil(gs)` elements when `gs > 0`, `gs` is
/// even, and `shape.i_n > 0`) so per-column-chunk workers do ZERO heap allocs.
///
/// Guards `gs == 0` / `i_n == 0` (fills zeros) and odd `gs` (exact scalar,
/// without requiring `gsx_scratch`).
pub fn matmul_i4g_gemm_into_with_sx(
    out: GemmOut<'_>,
    act: ActQuant<'_>,
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
    gsx_scratch: &mut [i32],
) {
    let MatShape { s_n, i_n, o_n } = shape;
    if s_n == 0 || o_n == 0 {
        return;
    }
    if !validate_gemm_out(&out, s_n, o_n) {
        return;
    }
    if i_n == 0 || gs == 0 {
        for s in 0..s_n {
            out.y[s * out.stride + out.col_offset..s * out.stride + out.col_offset + o_n].fill(0.0);
        }
        return;
    }
    let rb = i_n.div_ceil(2);
    let ng = i_n.div_ceil(gs);
    assert!(s_n.checked_mul(i_n).is_some() && act.xq.len() >= s_n.saturating_mul(i_n));
    assert!(act.sx.len() >= s_n);
    assert!(o_n.checked_mul(rb).is_some() && q4.len() >= o_n.saturating_mul(rb));
    assert!(o_n.checked_mul(ng).is_some() && scale.len() >= o_n.saturating_mul(ng));
    if gs & 1 == 1 {
        for o in 0..o_n {
            let w = &q4[o * rb..o * rb + rb];
            let sc = &scale[o * ng..o * ng + ng];
            for s in 0..s_n {
                let d = dot_i4i8_grouped_scalar(w, &act.xq[s * i_n..s * i_n + i_n], sc, i_n, gs);
                out.y[s * out.stride + out.col_offset + o] = d * act.sx[s];
            }
        }
        return;
    }
    let gsx_len = s_n.checked_mul(ng);
    assert!(gsx_len.is_some(), "matmul_i4g_gemm_into_with_sx gsx size overflow");
    let needed = match gsx_len {
        Some(v) => v,
        None => return,
    };
    assert!(
        gsx_scratch.len() >= needed,
        "matmul_i4g_gemm_into_with_sx gsx_scratch len {} < required {}",
        gsx_scratch.len(),
        needed
    );
    let gsx = &mut gsx_scratch[..needed];
    for s in 0..s_n {
        sum_i8_groups(&act.xq[s * i_n..s * i_n + i_n], gs, &mut gsx[s * ng..s * ng + ng]);
    }
    run_i4g_gemm_with_gsx(out, act, gsx, q4, scale, shape, gs);
}

/// Tiled grouped packed-int4 GEMM writing into a strided output window
/// [`GemmOut`]. Guards `gs == 0` (fills zeros) and odd `gs` (exact scalar).
/// Allocates temporary `group_sx` scratch when `s_n >= 4` (VNNI) or `o_n >= 4`;
/// use [`matmul_i4g_gemm_into_with_sx`] to eliminate per-call allocations.
pub fn matmul_i4g_gemm_into(
    out: GemmOut<'_>,
    act: ActQuant<'_>,
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
) {
    let MatShape { s_n, i_n, o_n } = shape;
    if s_n == 0 || o_n == 0 {
        return;
    }
    if !validate_gemm_out(&out, s_n, o_n) {
        return;
    }
    if i_n == 0 || gs == 0 {
        for s in 0..s_n {
            out.y[s * out.stride + out.col_offset..s * out.stride + out.col_offset + o_n].fill(0.0);
        }
        return;
    }
    let rb = i_n.div_ceil(2);
    let ng = i_n.div_ceil(gs);
    assert!(s_n.checked_mul(i_n).is_some() && act.xq.len() >= s_n.saturating_mul(i_n));
    assert!(act.sx.len() >= s_n);
    assert!(o_n.checked_mul(rb).is_some() && q4.len() >= o_n.saturating_mul(rb));
    assert!(o_n.checked_mul(ng).is_some() && scale.len() >= o_n.saturating_mul(ng));
    if gs & 1 == 1 {
        for o in 0..o_n {
            let w = &q4[o * rb..o * rb + rb];
            let sc = &scale[o * ng..o * ng + ng];
            for s in 0..s_n {
                let d = dot_i4i8_grouped_scalar(w, &act.xq[s * i_n..s * i_n + i_n], sc, i_n, gs);
                out.y[s * out.stride + out.col_offset + o] = d * act.sx[s];
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let want_gsx = (s_n >= 4 && x86_dispatch::table().has_vnni) || o_n >= 4;
    #[cfg(not(target_arch = "x86_64"))]
    let want_gsx = o_n >= 4;
    if want_gsx {
        assert!(s_n.checked_mul(ng).is_some(), "matmul_i4g_gemm_into gsx size overflow");
        let mut gsx = vec![0i32; s_n.saturating_mul(ng)];
        for s in 0..s_n {
            sum_i8_groups(&act.xq[s * i_n..s * i_n + i_n], gs, &mut gsx[s * ng..s * ng + ng]);
        }
        run_i4g_gemm_with_gsx(out, act, &gsx, q4, scale, shape, gs);
        return;
    }
    for o in 0..o_n {
        let w = &q4[o * rb..o * rb + rb];
        let sc = &scale[o * ng..o * ng + ng];
        for s in 0..s_n {
            let xs = &act.xq[s * i_n..s * i_n + i_n];
            let d = dot_i4i8_grouped(w, xs, sc, i_n, gs);
            out.y[s * out.stride + out.col_offset + o] = d * act.sx[s];
        }
    }
}

/// Contiguous tiled int8×int8 GEMM convenience wrapper.
pub fn matmul_q_gemm(
    y: &mut [f32],
    act: ActQuant<'_>,
    q: &[i8],
    scale: &[f32],
    shape: MatShape,
) {
    matmul_q_gemm_into(GemmOut::contiguous(y, shape.o_n), act, q, scale, shape);
}

/// Contiguous tiled packed-int4 GEMM convenience wrapper.
pub fn matmul_i4_gemm(
    y: &mut [f32],
    act: ActQuant<'_>,
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
) {
    matmul_i4_gemm_into(GemmOut::contiguous(y, shape.o_n), act, q4, scale, shape);
}

/// Contiguous tiled grouped packed-int4 GEMM convenience wrapper.
pub fn matmul_i4g_gemm(
    y: &mut [f32],
    act: ActQuant<'_>,
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
) {
    matmul_i4g_gemm_into(GemmOut::contiguous(y, shape.o_n), act, q4, scale, shape, gs);
}

/// int8 weights `q[O*I]`, int8 activations `xq[S*I]` → `y[S*O]`.
pub fn matmul_q_idot(y: &mut [f32], xq: &[i8], sx: &[f32], q: &[i8], scale: &[f32], shape: MatShape) {
    matmul_q_gemm_into(
        GemmOut::contiguous(y, shape.o_n),
        ActQuant {
            xq,
            sx,
            row_sums: None,
        },
        q,
        scale,
        shape,
    );
}

/// packed-int4 weights `q4[O*ceil(I/2)]`, int8 activations `xq[S*I]` → `y[S*O]`.
pub fn matmul_i4_idot(
    y: &mut [f32],
    xq: &[i8],
    sx: &[f32],
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
) {
    matmul_i4_gemm_into(
        GemmOut::contiguous(y, shape.o_n),
        ActQuant {
            xq,
            sx,
            row_sums: None,
        },
        q4,
        scale,
        shape,
    );
}

/// grouped packed-int4 weights `q4[O*ceil(I/2)]` with group scales
/// `scale[O*ng]`, int8 activations `xq[S*I]` → `y[S*O]`.
pub fn matmul_i4g_idot(
    y: &mut [f32],
    xq: &[i8],
    sx: &[f32],
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
) {
    matmul_i4g_gemm_into(
        GemmOut::contiguous(y, shape.o_n),
        ActQuant {
            xq,
            sx,
            row_sums: None,
        },
        q4,
        scale,
        shape,
        gs,
    );
}

/// Convenience: quantize f32 activations row-wise (`qrow_i8_with_sum`), then run
/// [`matmul_i4g_idot`].
pub fn matmul_i4g_from_f32(
    y: &mut [f32],
    x: &[f32],
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    gs: usize,
    act: ActScratch<'_>,
) {
    let (i_n, s_n) = (shape.i_n, shape.s_n);
    let ActScratch { xq, sx } = act;
    for s in 0..s_n {
        sx[s] = qrow_i8_with_sum(&x[s * i_n..s * i_n + i_n], &mut xq[s * i_n..s * i_n + i_n]).0;
    }
    matmul_i4g_idot(y, xq, sx, q4, scale, shape, gs);
}

/// Convenience: quantize f32 activations row-wise (`qrow_i8_with_sum`), then run
/// [`matmul_q_gemm`].
pub fn matmul_i8_from_f32(
    y: &mut [f32],
    x: &[f32],
    q: &[i8],
    scale: &[f32],
    shape: MatShape,
    act: ActScratch<'_>,
) {
    let (i_n, s_n) = (shape.i_n, shape.s_n);
    let ActScratch { xq, sx } = act;
    let mut row_sums = vec![0i32; s_n];
    for s in 0..s_n {
        let (sc, rsum) = qrow_i8_with_sum(&x[s * i_n..s * i_n + i_n], &mut xq[s * i_n..s * i_n + i_n]);
        sx[s] = sc;
        row_sums[s] = rsum;
    }
    matmul_q_gemm(
        y,
        ActQuant {
            xq,
            sx,
            row_sums: Some(&row_sums),
        },
        q,
        scale,
        shape,
    );
}

/// Convenience: quantize f32 activations row-wise (`qrow_i8_with_sum`), then run
/// [`matmul_i4_gemm`].
pub fn matmul_i4_from_f32(
    y: &mut [f32],
    x: &[f32],
    q4: &[u8],
    scale: &[f32],
    shape: MatShape,
    act: ActScratch<'_>,
) {
    let (i_n, s_n) = (shape.i_n, shape.s_n);
    let ActScratch { xq, sx } = act;
    let mut row_sums = vec![0i32; s_n];
    for s in 0..s_n {
        let (sc, rsum) = qrow_i8_with_sum(&x[s * i_n..s * i_n + i_n], &mut xq[s * i_n..s * i_n + i_n]);
        sx[s] = sc;
        row_sums[s] = rsum;
    }
    matmul_i4_gemm(
        y,
        ActQuant {
            xq,
            sx,
            row_sums: Some(&row_sums),
        },
        q4,
        scale,
        shape,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idot::{dot_i4i8_grouped_scalar, dot_i4i8_scalar, dot_i8i8_scalar};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn quant_i8_rows(w: &[f32], o_n: usize, i_n: usize) -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; o_n * i_n];
        let mut sc = vec![0f32; o_n];
        for o in 0..o_n {
            let row = &w[o * i_n..o * i_n + i_n];
            let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let s = (amax / 127.0).max(1e-12);
            sc[o] = s;
            for i in 0..i_n {
                q[o * i_n + i] = (row[i] / s).round_ties_even() as i8;
            }
        }
        (q, sc)
    }

    fn quant_i4_rows(w: &[f32], o_n: usize, i_n: usize) -> (Vec<u8>, Vec<f32>) {
        let rb = i_n.div_ceil(2);
        let mut q = vec![0u8; o_n * rb];
        let mut sc = vec![0f32; o_n];
        for o in 0..o_n {
            let row = &w[o * i_n..o * i_n + i_n];
            let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let s = (amax / 7.0).max(1e-12);
            sc[o] = s;
            for i in 0..i_n {
                let v = (row[i] / s).round_ties_even().clamp(-8.0, 7.0) as i32;
                let bias = (v + 8) as u8 & 0x0F;
                if i & 1 == 0 {
                    q[o * rb + (i >> 1)] |= bias;
                } else {
                    q[o * rb + (i >> 1)] |= bias << 4;
                }
            }
        }
        (q, sc)
    }

    fn quant_i4_grouped(w: &[f32], o_n: usize, i_n: usize, gs: usize) -> (Vec<u8>, Vec<f32>) {
        let rb = i_n.div_ceil(2);
        let ng = i_n.div_ceil(gs);
        let mut q = vec![0u8; o_n * rb];
        let mut sc = vec![0f32; o_n * ng];
        for o in 0..o_n {
            let row = &w[o * i_n..o * i_n + i_n];
            for g in 0..ng {
                let (s, e) = (g * gs, ((g + 1) * gs).min(i_n));
                let amax = row[s..e].iter().fold(0f32, |m, &v| m.max(v.abs()));
                let scale = (amax / 7.0).max(1e-12);
                sc[o * ng + g] = scale;
                for i in s..e {
                    let v = (row[i] / scale).round_ties_even().clamp(-8.0, 7.0) as i32;
                    let bias = (v + 8) as u8 & 0x0F;
                    if i & 1 == 0 {
                        q[o * rb + (i >> 1)] |= bias;
                    } else {
                        q[o * rb + (i >> 1)] |= bias << 4;
                    }
                }
            }
        }
        (q, sc)
    }

    #[test]
    fn matmul_matches_scalar_dot_defn() {
        for (s_n, i_n, o_n) in [(3usize, 70usize, 5usize), (4, 128, 7), (9, 137, 5), (16, 256, 8)] {
            let mut rng = Lcg(0xabcd ^ (s_n as u64) ^ ((i_n as u64) << 16));
            let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
            let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
            let (q8, sc8) = quant_i8_rows(&wf, o_n, i_n);
            let mut xq = vec![0i8; s_n * i_n];
            let mut sx = vec![0f32; s_n];
            let mut y = vec![0f32; s_n * o_n];
            matmul_i8_from_f32(
                &mut y,
                &xf,
                &q8,
                &sc8,
                MatShape::new(s_n, i_n, o_n),
                ActScratch {
                    xq: &mut xq,
                    sx: &mut sx,
                },
            );
            for s in 0..s_n {
                for o in 0..o_n {
                    let d = dot_i8i8_scalar(
                        &q8[o * i_n..o * i_n + i_n],
                        &xq[s * i_n..s * i_n + i_n],
                        i_n,
                    ) as f32;
                    let expect = d * sc8[o] * sx[s];
                    assert_eq!(y[s * o_n + o].to_bits(), expect.to_bits(), "i8 s={s} o={o}");
                }
            }
        }
    }

    #[test]
    fn i4_matmul_matches_scalar_dot_defn() {
        for (s_n, i_n, o_n) in [(2usize, 96usize, 4usize), (4, 128, 5), (7, 133, 3), (16, 192, 6)] {
            let mut rng = Lcg(0x0f0f ^ (s_n as u64));
            let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
            let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
            let (q4, sc4) = quant_i4_rows(&wf, o_n, i_n);
            let rb = i_n.div_ceil(2);
            let mut xq = vec![0i8; s_n * i_n];
            let mut sx = vec![0f32; s_n];
            let mut y = vec![0f32; s_n * o_n];
            matmul_i4_from_f32(
                &mut y,
                &xf,
                &q4,
                &sc4,
                MatShape::new(s_n, i_n, o_n),
                ActScratch {
                    xq: &mut xq,
                    sx: &mut sx,
                },
            );
            for s in 0..s_n {
                for o in 0..o_n {
                    let d = dot_i4i8_scalar(
                        &q4[o * rb..o * rb + rb],
                        &xq[s * i_n..s * i_n + i_n],
                        i_n,
                    ) as f32;
                    let expect = d * sc4[o] * sx[s];
                    assert_eq!(y[s * o_n + o].to_bits(), expect.to_bits(), "i4 s={s} o={o}");
                }
            }
        }
    }

    #[test]
    fn gemm_strided_window_matches_full_matmul() {
        let (s_n, i_n, o_n) = (11usize, 160usize, 13usize);
        let mut rng = Lcg(0x4242);
        let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
        let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
        let (q4, sc4) = quant_i4_grouped(&wf, o_n, i_n, 64);
        let rb = i_n.div_ceil(2);
        let ng = i_n.div_ceil(64);

        let mut xq = vec![0i8; s_n * i_n];
        let mut sx = vec![0f32; s_n];
        for s in 0..s_n {
            sx[s] = qrow_i8_with_sum(&xf[s * i_n..(s + 1) * i_n], &mut xq[s * i_n..(s + 1) * i_n]).0;
        }
        let mut y_full = vec![0f32; s_n * o_n];
        matmul_i4g_idot(&mut y_full, &xq, &sx, &q4, &sc4, MatShape::new(s_n, i_n, o_n), 64);

        let mut y_win = vec![0f32; s_n * o_n];
        for (col_off, o_len) in [(0usize, 5usize), (5, 4), (9, 4)] {
            matmul_i4g_gemm_into(
                GemmOut {
                    y: &mut y_win,
                    stride: o_n,
                    col_offset: col_off,
                },
                ActQuant {
                    xq: &xq,
                    sx: &sx,
                    row_sums: None,
                },
                &q4[col_off * rb..(col_off + o_len) * rb],
                &sc4[col_off * ng..(col_off + o_len) * ng],
                MatShape::new(s_n, i_n, o_len),
                64,
            );
        }
        assert!(y_full
            .iter()
            .zip(&y_win)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn i4_grouped_matmul_matches_dot_defn_and_beats_perrow() {
        for (s_n, i_n, o_n, gs) in [(2usize, 128usize, 4usize, 32usize), (9, 160, 5, 64), (16, 256, 7, 128)] {
            let seed = if s_n == 2 { 0x6d6d } else { 0x6d6d ^ (s_n as u64) };
            let mut rng = Lcg(seed);
            let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
            let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
            let (q4, sc4) = quant_i4_grouped(&wf, o_n, i_n, gs);
            let rb = i_n.div_ceil(2);
            let ng = i_n.div_ceil(gs);
            let mut xq = vec![0i8; s_n * i_n];
            let mut sx = vec![0f32; s_n];
            let mut y = vec![0f32; s_n * o_n];
            matmul_i4g_from_f32(
                &mut y,
                &xf,
                &q4,
                &sc4,
                MatShape::new(s_n, i_n, o_n),
                gs,
                ActScratch {
                    xq: &mut xq,
                    sx: &mut sx,
                },
            );
            for s in 0..s_n {
                for o in 0..o_n {
                    let d = dot_i4i8_grouped_scalar(
                        &q4[o * rb..o * rb + rb],
                        &xq[s * i_n..s * i_n + i_n],
                        &sc4[o * ng..o * ng + ng],
                        i_n,
                        gs,
                    );
                    assert_eq!(y[s * o_n + o].to_bits(), (d * sx[s]).to_bits(), "grouped s={s} o={o}");
                }
            }
            if s_n == 2 {
                let (q4r, sc4r) = quant_i4_rows(&wf, o_n, i_n);
                let mut yr = vec![0f32; s_n * o_n];
                let (mut xqr, mut sxr) = (vec![0i8; s_n * i_n], vec![0f32; s_n]);
                matmul_i4_from_f32(
                    &mut yr,
                    &xf,
                    &q4r,
                    &sc4r,
                    MatShape::new(s_n, i_n, o_n),
                    ActScratch {
                        xq: &mut xqr,
                        sx: &mut sxr,
                    },
                );
                let (mut eg, mut er) = (0f32, 0f32);
                for s in 0..s_n {
                    for o in 0..o_n {
                        let r: f32 = (0..i_n).map(|i| wf[o * i_n + i] * xf[s * i_n + i]).sum();
                        eg += (y[s * o_n + o] - r).abs();
                        er += (yr[s * o_n + o] - r).abs();
                    }
                }
                assert!(eg <= er, "grouped err {eg} should be <= per-row err {er}");
            }
        }
    }

    #[test]
    fn matmul_f32_batched_is_bit_identical_to_single_row_and_tracks_scalar() {
        let (s_n, d_n, o_n) = (11usize, 73usize, 9usize);
        let mut rng = Lcg(0x7777);
        let x: Vec<f32> = (0..s_n * d_n).map(|_| rng.f()).collect();
        let w: Vec<f32> = (0..o_n * d_n).map(|_| rng.f()).collect();
        let mut y_batch = vec![0f32; s_n * o_n];
        matmul_f32(&mut y_batch, &x, &w, s_n, d_n, o_n);
        let mut y_ref = vec![0f32; s_n * o_n];
        matmul_f32_scalar(&mut y_ref, &x, &w, s_n, d_n, o_n);
        for s in 0..s_n {
            let mut y_one = vec![0f32; o_n];
            matmul_f32(&mut y_one, &x[s * d_n..(s + 1) * d_n], &w, 1, d_n, o_n);
            for o in 0..o_n {
                assert_eq!(
                    y_batch[s * o_n + o].to_bits(),
                    y_one[o].to_bits(),
                    "batched vs single-row must be bit-exact s={s} o={o}"
                );
                assert!(
                    (y_batch[s * o_n + o] - y_ref[s * o_n + o]).abs() < 1e-4,
                    "fma vs scalar drift s={s} o={o}"
                );
            }
        }
    }

    #[test]
    fn int8_matmul_approximates_f32() {
        let (s_n, i_n, o_n) = (4usize, 128usize, 6usize);
        let mut rng = Lcg(0x5151);
        let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
        let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
        let (q8, sc8) = quant_i8_rows(&wf, o_n, i_n);
        let mut xq = vec![0i8; s_n * i_n];
        let mut sx = vec![0f32; s_n];
        let mut y = vec![0f32; s_n * o_n];
        matmul_i8_from_f32(
            &mut y,
            &xf,
            &q8,
            &sc8,
            MatShape::new(s_n, i_n, o_n),
            ActScratch {
                xq: &mut xq,
                sx: &mut sx,
            },
        );
        for s in 0..s_n {
            for o in 0..o_n {
                let mut r = 0f32;
                for i in 0..i_n {
                    r += wf[o * i_n + i] * xf[s * i_n + i];
                }
                let got = y[s * o_n + o];
                let tol = 0.02 * i_n as f32;
                assert!((got - r).abs() < tol, "s={s} o={o} got={got} ref={r}");
            }
        }
    }

    #[test]
    fn gemm_into_rejects_overlapping_stride_and_short_row_sums() {
        let s_n = 4usize;
        let i_n = 32usize;
        let o_n = 8usize;
        let xq = vec![0i8; s_n * i_n];
        let sx = vec![1.0f32; s_n];
        let q8 = vec![0i8; o_n * i_n];
        let q4 = vec![0u8; o_n * (i_n / 2)];
        let sc = vec![1.0f32; o_n];

        // stride=4 < col_offset(4) + o_n(8) = 12 must panic instead of overlapping rows.
        let r_overlap = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut y = vec![0f32; 24];
            matmul_i4_gemm_into(
                GemmOut {
                    y: &mut y,
                    stride: 4,
                    col_offset: 4,
                },
                ActQuant {
                    xq: &xq,
                    sx: &sx,
                    row_sums: None,
                },
                &q4,
                &sc,
                MatShape::new(s_n, i_n, o_n),
            );
        }));
        assert!(r_overlap.is_err(), "overlapping GemmOut stride must be rejected");

        // Short row_sums must be rejected even on s_n < 4 fallback path.
        let r_rs = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut y = vec![0f32; 2 * o_n];
            matmul_q_gemm_into(
                GemmOut::contiguous(&mut y, o_n),
                ActQuant {
                    xq: &xq[..2 * i_n],
                    sx: &sx[..2],
                    row_sums: Some(&[0i32; 1]),
                },
                &q8,
                &sc,
                MatShape::new(2, i_n, o_n),
            );
        }));
        assert!(r_rs.is_err(), "short row_sums must be rejected on fallback path");
    }

    #[test]
    fn matmul_i4g_with_sx_matches_alloc_path_and_rejects_short_scratch() {
        let (s_n, i_n, o_n, gs) = (9usize, 160usize, 11usize, 64usize);
        let mut rng = Lcg(0x9999);
        let xf: Vec<f32> = (0..s_n * i_n).map(|_| rng.f()).collect();
        let wf: Vec<f32> = (0..o_n * i_n).map(|_| rng.f()).collect();
        let (q4, sc4) = quant_i4_grouped(&wf, o_n, i_n, gs);
        let ng = i_n.div_ceil(gs);
        let mut xq = vec![0i8; s_n * i_n];
        let mut sx = vec![0f32; s_n];
        for s in 0..s_n {
            sx[s] = qrow_i8_with_sum(&xf[s * i_n..(s + 1) * i_n], &mut xq[s * i_n..(s + 1) * i_n]).0;
        }
        let act = ActQuant {
            xq: &xq,
            sx: &sx,
            row_sums: None,
        };
        let shape = MatShape::new(s_n, i_n, o_n);
        let mut y_alloc = vec![0f32; s_n * o_n];
        let mut y_zero = vec![0f32; s_n * o_n];
        let mut gsx = vec![0i32; s_n * ng];
        matmul_i4g_gemm_into(GemmOut::contiguous(&mut y_alloc, o_n), act, &q4, &sc4, shape, gs);
        matmul_i4g_gemm_into_with_sx(
            GemmOut::contiguous(&mut y_zero, o_n),
            act,
            &q4,
            &sc4,
            shape,
            gs,
            &mut gsx,
        );
        assert!(y_alloc
            .iter()
            .zip(&y_zero)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        // Short gsx_scratch must panic cleanly.
        let r_short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut y = vec![0f32; s_n * o_n];
            let mut short_gsx = vec![0i32; s_n * ng - 1];
            matmul_i4g_gemm_into_with_sx(
                GemmOut::contiguous(&mut y, o_n),
                act,
                &q4,
                &sc4,
                shape,
                gs,
                &mut short_gsx,
            );
        }));
        assert!(r_short.is_err(), "short gsx_scratch must be rejected");
        // Odd gs works even with empty gsx_scratch.
        let (q4_odd, sc4_odd) = quant_i4_grouped(&wf, o_n, i_n, 33);
        let mut y_odd_a = vec![0f32; s_n * o_n];
        let mut y_odd_b = vec![0f32; s_n * o_n];
        matmul_i4g_gemm_into(GemmOut::contiguous(&mut y_odd_a, o_n), act, &q4_odd, &sc4_odd, shape, 33);
        matmul_i4g_gemm_into_with_sx(
            GemmOut::contiguous(&mut y_odd_b, o_n),
            act,
            &q4_odd,
            &sc4_odd,
            shape,
            33,
            &mut [],
        );
        assert!(y_odd_a
            .iter()
            .zip(&y_odd_b)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
