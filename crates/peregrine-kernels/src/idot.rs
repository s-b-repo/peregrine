//! Integer dot products — port of `dot_i8i8` and `dot_i4i8` (`c/glm.c:602,690`).
//!
//! These are the token-exactness anchor. The scalar versions are the reference;
//! the SIMD versions must produce the **identical** i32 accumulator (integer
//! addition is associative, so any lane grouping gives the same sum — there is
//! no rounding until the final f32 scale multiply in [`crate::matmul`]).
//!
//! On x86_64, runtime feature dispatch resolves **once** at startup into a
//! `OnceLock<Dispatch>` function-pointer table pointing at `#[inline(never)]`
//! wrappers (per `rust-lang/rust#116573` target-feature safety guidance), so
//! hot loops and grouped dot products never call `is_x86_feature_detected!`.
//!
//! On Alder Lake / Intel CPUs with AVX-VNNI (`avx2,avxvnni`, `vpdpbusd` ONLY —
//! no `vpdpbssd` / no AVX-512), all kernels use the bias-out trick:
//! `(q - bias) · x = q · x - bias · Σ x` with zero `sign_epi8` and exact
//! 32-bit wraparound arithmetic (`vpdpbusd`, NOT saturating `vpdpbusds`).
//!
//! Weights: int8 `w[0..I]`, or packed int4 `w4[0..(I+1)/2]` where element `i`
//! is the low nibble of byte `i/2` (even `i`) or the high nibble (odd `i`),
//! biased by −8 into `[-8, 7]`. Activations: int8 `x[0..I]` (from `qrow_i8`).

/// int8·int8 dot → i32. Reference implementation.
#[inline]
pub fn dot_i8i8_scalar(w: &[i8], x: &[i8], n: usize) -> i32 {
    let mut sum = 0i32;
    for i in 0..n {
        sum = sum.wrapping_add(w[i] as i32 * x[i] as i32);
    }
    sum
}

/// packed-int4·int8 dot → i32. Reference implementation.
#[inline]
pub fn dot_i4i8_scalar(w4: &[u8], x: &[i8], n: usize) -> i32 {
    let mut sum = 0i32;
    for i in 0..n {
        let byte = w4[i >> 1];
        let nib = if i & 1 == 0 {
            (byte & 0x0F) as i32
        } else {
            (byte >> 4) as i32
        };
        sum = sum.wrapping_add((nib - 8) * x[i] as i32);
    }
    sum
}

/// packed-int2·int8 dot → i32. Reference implementation. Element `i` is the
/// `2·(i&3)`-shifted 2-bit field of byte `i>>2`, biased by −2 into `[-2, 1]`.
#[inline]
pub fn dot_i2i8_scalar(w2: &[u8], x: &[i8], n: usize) -> i32 {
    let mut sum = 0i32;
    for i in 0..n {
        let byte = w2[i >> 2];
        let field = ((byte >> (2 * (i & 3))) & 0x03) as i32;
        sum = sum.wrapping_add((field - 2) * x[i] as i32);
    }
    sum
}

/// Exact integer sum `Σ x[i]` over an int8 slice (helper for bias-out hoisting).
#[inline]
pub fn sum_i8_scalar(x: &[i8]) -> i32 {
    let mut s = 0i32;
    for &v in x {
        s = s.wrapping_add(v as i32);
    }
    s
}

/// grouped packed-int4·int8 dot → f32. Reference implementation.
///
/// Returns `0.0` when `n == 0` or `gs == 0` (guards against infinite loop).
/// Handles odd `gs` cleanly by indexing nibbles by absolute element parity.
#[inline]
pub fn dot_i4i8_grouped_scalar(w4: &[u8], x: &[i8], scales: &[f32], n: usize, gs: usize) -> f32 {
    if n == 0 || gs == 0 {
        return 0.0;
    }
    let mut acc = 0f32;
    let mut start = 0usize;
    let mut g = 0usize;
    if gs & 1 == 0 {
        while start < n {
            let len = gs.min(n - start);
            let d = dot_i4i8_scalar(&w4[start >> 1..], &x[start..], len);
            acc += scales[g] * d as f32;
            start += gs;
            g += 1;
        }
    } else {
        while start < n {
            let end = (start + gs).min(n);
            let mut d = 0i32;
            for i in start..end {
                let byte = w4[i >> 1];
                let nib = if i & 1 == 0 {
                    (byte & 0x0F) as i32
                } else {
                    (byte >> 4) as i32
                };
                d = d.wrapping_add((nib - 8) * x[i] as i32);
            }
            acc += scales[g] * d as f32;
            start = end;
            g += 1;
        }
    }
    acc
}

/// **affine** int2-g64·int8 dot → f32. Reference implementation.
pub fn dot_i2i8_g64_scalar(w2: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
    const GROUP: usize = 64;
    const GROUP_BYTES: usize = 16;
    let mut acc = 0f32;
    let mut start = 0usize;
    let mut g = 0usize;
    while start < n {
        let len = GROUP.min(n - start);
        let base = g * GROUP_BYTES;
        let mut d = 0i32;
        let mut sx = 0i32;
        for k in 0..len {
            let field = ((w2[base + (k >> 2)] >> (2 * (k & 3))) & 0x03) as i32;
            let xv = x[start + k] as i32;
            d = d.wrapping_add(field * xv);
            sx = sx.wrapping_add(xv);
        }
        acc += scales[2 * g] * d as f32 + scales[2 * g + 1] * sx as f32;
        start += GROUP;
        g += 1;
    }
    acc
}

/// int3-g64·int8 dot → f32 (colibrì's fmt 5). Reference implementation.
pub fn dot_i3i8_g64_scalar(w3: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
    const GROUP: usize = 64;
    const LOW_BYTES: usize = 16;
    const GROUP_BYTES: usize = 24;
    let mut acc = 0f32;
    let mut start = 0usize;
    let mut g = 0usize;
    while start < n {
        let len = GROUP.min(n - start);
        let base = g * GROUP_BYTES;
        let mut d = 0i32;
        for k in 0..len {
            let lo = w3[base + (k >> 2)];
            let hi = w3[base + LOW_BYTES + (k >> 3)];
            let low = ((lo >> (2 * (k & 3))) & 0x03) as i32;
            let high = ((hi >> (k & 7)) & 0x01) as i32;
            d = d.wrapping_add(((low | (high << 2)) - 4) * x[start + k] as i32);
        }
        acc += scales[g] * d as f32;
        start += GROUP;
        g += 1;
    }
    acc
}

/// Exact integer sum `Σ x[i]` over an int8 slice (AVX-VNNI / AVX2 / scalar).
#[inline]
pub fn sum_i8(x: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().sum_i8)(x);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        sum_i8_scalar(x)
    }
}

/// Compute per-group integer sums `out[g] = Σ_{i in group g} x[i]`.
/// Writes `0` entries if `gs == 0` or `x.is_empty()`.
#[inline]
pub fn sum_i8_groups(x: &[i8], gs: usize, out: &mut [i32]) {
    if x.is_empty() || gs == 0 {
        return;
    }
    let ng = x.len().div_ceil(gs);
    assert!(out.len() >= ng);
    let mut start = 0usize;
    for slot in out.iter_mut().take(ng) {
        let end = (start + gs).min(x.len());
        *slot = sum_i8(&x[start..end]);
        start = end;
    }
}

/// Best available int8·int8 dot for this CPU (startup fn-ptr dispatch).
#[inline]
pub fn dot_i8i8(w: &[i8], x: &[i8], n: usize) -> i32 {
    let w = &w[..n];
    let x = &x[..n];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i8i8)(w, x, n);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return dot_i8i8_dotprod_w;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            return dot_i8i8_neon_w;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i8i8_scalar(w, x, n)
}

/// Best available packed-int4·int8 dot for this CPU (startup fn-ptr dispatch).
#[inline]
pub fn dot_i4i8(w4: &[u8], x: &[i8], n: usize) -> i32 {
    let w4 = &w4[..n.div_ceil(2)];
    let x = &x[..n];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i4i8)(w4, x, n);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return dot_i4i8_dotprod_w;
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            return dot_i4i8_neon_w;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i4i8_scalar(w4, x, n)
}

/// grouped packed-int4·int8 dot → f32, keeping the entire group loop inside
/// the dispatched `#[target_feature]` function (single `hsum256` per group).
/// Returns `0.0` if `n == 0` or `gs == 0`; odd `gs` falls back to exact scalar.
#[inline]
pub fn dot_i4i8_grouped(w4: &[u8], x: &[i8], scales: &[f32], n: usize, gs: usize) -> f32 {
    if n == 0 || gs == 0 {
        return 0.0;
    }
    let w4 = &w4[..n.div_ceil(2)];
    let x = &x[..n];
    let scales = &scales[..n.div_ceil(gs)];
    if gs & 1 == 1 {
        return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
    }
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i4i8_grouped)(w4, x, scales, n, gs);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = gs.min(n - start);
            let d = dot_i4i8(&w4[start >> 1..], &x[start..], len);
            acc += scales[g] * d as f32;
            start += gs;
            g += 1;
        }
        acc
    }
}

/// grouped packed-int4·int8 dot using precomputed per-group activation sums
/// `group_sx[g] = Σ_{i in group g} x[i]`, hoisting `sum(x)` out of row loops.
#[inline]
pub fn dot_i4i8_grouped_with_sx(
    w4: &[u8],
    x: &[i8],
    group_sx: &[i32],
    scales: &[f32],
    n: usize,
    gs: usize,
) -> f32 {
    if n == 0 || gs == 0 {
        return 0.0;
    }
    let ng = n.div_ceil(gs);
    let w4 = &w4[..n.div_ceil(2)];
    let x = &x[..n];
    let scales = &scales[..ng];
    if gs & 1 == 1 {
        return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
    }
    let group_sx = &group_sx[..ng];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i4i8_grouped_with_sx)(w4, x, group_sx, scales, n, gs);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        dot_i4i8_grouped(w4, x, scales, n, gs)
    }
}

/// Best available packed-int2·int8 dot for this CPU. Bit-identical to
/// [`dot_i2i8_scalar`].
#[inline]
pub fn dot_i2i8(w2: &[u8], x: &[i8], n: usize) -> i32 {
    let w2 = &w2[..n.div_ceil(4)];
    let x = &x[..n];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i2i8)(w2, x, n);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { aarch64::dot_i2i8_dotprod(w2, x, n) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i2i8_scalar(w2, x, n)
}

/// affine int2-g64·int8 dot → f32, using the best available inner kernel.
#[inline]
pub fn dot_i2i8_g64(w2: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
    let w2 = &w2[..n.div_ceil(4)];
    let x = &x[..n];
    let scales = &scales[..n.div_ceil(64) * 2];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i2i8_g64)(w2, x, scales, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i2i8_g64_scalar(w2, x, scales, n)
}

/// affine int2-g64·int8 dot using precomputed per-group activation sums
/// `group_sx[g] = Σ_{k in group g} x[64*g + k]` (hoisted across output rows;
/// drops the inner kernel to a single `hsum256` per group).
#[inline]
pub fn dot_i2i8_g64_with_sx(w2: &[u8], x: &[i8], group_sx: &[i32], scales: &[f32], n: usize) -> f32 {
    let ng = n.div_ceil(64);
    let w2 = &w2[..n.div_ceil(4)];
    let x = &x[..n];
    let group_sx = &group_sx[..ng];
    let scales = &scales[..ng * 2];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i2i8_g64_with_sx)(w2, x, group_sx, scales, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i2i8_g64_scalar(w2, x, scales, n)
}

/// int3-g64·int8 dot → f32, using the best available inner kernel.
#[inline]
pub fn dot_i3i8_g64(w3: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
    let groups = n.div_ceil(64);
    let tail = n % 64;
    let tail_bytes = if tail == 0 { 0 } else { 16 + tail.div_ceil(8) };
    let w3 = &w3[..(n / 64) * 24 + tail_bytes];
    let x = &x[..n];
    let scales = &scales[..groups];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i3i8_g64)(w3, x, scales, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i3i8_g64_scalar(w3, x, scales, n)
}

/// int3-g64·int8 dot using precomputed per-group activation sums `group_sx[g]`.
#[inline]
pub fn dot_i3i8_g64_with_sx(w3: &[u8], x: &[i8], group_sx: &[i32], scales: &[f32], n: usize) -> f32 {
    let groups = n.div_ceil(64);
    let tail = n % 64;
    let tail_bytes = if tail == 0 { 0 } else { 16 + tail.div_ceil(8) };
    let w3 = &w3[..(n / 64) * 24 + tail_bytes];
    let x = &x[..n];
    let group_sx = &group_sx[..groups];
    let scales = &scales[..groups];
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_i3i8_g64_with_sx)(w3, x, group_sx, scales, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_i3i8_g64_scalar(w3, x, scales, n)
}

#[cfg(target_arch = "aarch64")]
pub mod aarch64 {
    use super::{dot_i2i8_scalar, dot_i4i8_scalar, dot_i8i8_scalar};
    use std::arch::aarch64::*;

    /// # Safety
    /// The CPU must support NEON and the dot-product extension.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = acc;
        core::arch::asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
        out
    }

    /// # Safety
    /// Caller must have NEON.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn unpack_i4(by: uint8x16_t) -> (int8x16_t, int8x16_t) {
        let m4 = vdupq_n_u8(0x0F);
        let b8 = vdupq_n_s8(8);
        let lo = vandq_u8(by, m4);
        let hi = vshrq_n_u8::<4>(by);
        let n0 = vzip1q_u8(lo, hi);
        let n1 = vzip2q_u8(lo, hi);
        (
            vsubq_s8(vreinterpretq_s8_u8(n0), b8),
            vsubq_s8(vreinterpretq_s8_u8(n1), b8),
        )
    }

    /// # Safety
    /// The CPU must support NEON and the dot-product extension.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_i8i8_dotprod(w: &[i8], x: &[i8], n: usize) -> i32 {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = sdot(
                acc0,
                vld1q_s8(w.as_ptr().add(i)),
                vld1q_s8(x.as_ptr().add(i)),
            );
            acc1 = sdot(
                acc1,
                vld1q_s8(w.as_ptr().add(i + 16)),
                vld1q_s8(x.as_ptr().add(i + 16)),
            );
            i += 32;
        }
        while i + 16 <= n {
            acc0 = sdot(
                acc0,
                vld1q_s8(w.as_ptr().add(i)),
                vld1q_s8(x.as_ptr().add(i)),
            );
            i += 16;
        }
        let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
        if i < n {
            sum = sum.wrapping_add(dot_i8i8_scalar(&w[i..], &x[i..], n - i));
        }
        sum
    }

    /// # Safety
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_i8i8_neon(w: &[i8], x: &[i8], n: usize) -> i32 {
        let mut acc = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 16 <= n {
            let wv = vld1q_s8(w.as_ptr().add(i));
            let xv = vld1q_s8(x.as_ptr().add(i));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wv), vget_low_s8(xv)));
            acc = vpadalq_s16(acc, vmull_high_s8(wv, xv));
            i += 16;
        }
        let mut sum = vaddvq_s32(acc);
        if i < n {
            sum = sum.wrapping_add(dot_i8i8_scalar(&w[i..], &x[i..], n - i));
        }
        sum
    }

    /// # Safety
    /// The CPU must support NEON and the dot-product extension.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_i4i8_dotprod(w4: &[u8], x: &[i8], n: usize) -> i32 {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 32 <= n {
            let (w0, w1) = unpack_i4(vld1q_u8(w4.as_ptr().add(i >> 1)));
            acc0 = sdot(acc0, w0, vld1q_s8(x.as_ptr().add(i)));
            acc1 = sdot(acc1, w1, vld1q_s8(x.as_ptr().add(i + 16)));
            i += 32;
        }
        let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
        if i < n {
            sum = sum.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], n - i));
        }
        sum
    }

    /// # Safety
    /// The CPU must support NEON.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_i4i8_neon(w4: &[u8], x: &[i8], n: usize) -> i32 {
        let mut acc = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 32 <= n {
            let (w0, w1) = unpack_i4(vld1q_u8(w4.as_ptr().add(i >> 1)));
            let x0 = vld1q_s8(x.as_ptr().add(i));
            let x1 = vld1q_s8(x.as_ptr().add(i + 16));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
            acc = vpadalq_s16(acc, vmull_high_s8(w0, x0));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
            acc = vpadalq_s16(acc, vmull_high_s8(w1, x1));
            i += 32;
        }
        let mut sum = vaddvq_s32(acc);
        if i < n {
            sum = sum.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], n - i));
        }
        sum
    }

    /// # Safety
    /// The CPU must support NEON and the dot-product extension.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_i2i8_dotprod(w2: &[u8], x: &[i8], n: usize) -> i32 {
        let m2 = vdupq_n_u8(0x03);
        let b2 = vdupq_n_s8(2);
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i + 64 <= n {
            let by = vld1q_u8(w2.as_ptr().add(i >> 2));
            let f0 = vandq_u8(by, m2);
            let f1 = vandq_u8(vshrq_n_u8::<2>(by), m2);
            let f2 = vandq_u8(vshrq_n_u8::<4>(by), m2);
            let f3 = vshrq_n_u8::<6>(by);
            let a0 = vreinterpretq_u16_u8(vzip1q_u8(f0, f1));
            let a1 = vreinterpretq_u16_u8(vzip2q_u8(f0, f1));
            let b0 = vreinterpretq_u16_u8(vzip1q_u8(f2, f3));
            let b1 = vreinterpretq_u16_u8(vzip2q_u8(f2, f3));
            let z0 = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(a0, b0)), b2);
            let z1 = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(a0, b0)), b2);
            let z2 = vsubq_s8(vreinterpretq_s8_u16(vzip1q_u16(a1, b1)), b2);
            let z3 = vsubq_s8(vreinterpretq_s8_u16(vzip2q_u16(a1, b1)), b2);
            acc0 = sdot(acc0, z0, vld1q_s8(x.as_ptr().add(i)));
            acc1 = sdot(acc1, z1, vld1q_s8(x.as_ptr().add(i + 16)));
            acc0 = sdot(acc0, z2, vld1q_s8(x.as_ptr().add(i + 32)));
            acc1 = sdot(acc1, z3, vld1q_s8(x.as_ptr().add(i + 48)));
            i += 64;
        }
        let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
        if i < n {
            sum = sum.wrapping_add(dot_i2i8_scalar(&w2[i >> 2..], &x[i..], n - i));
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    //! AVX2 and AVX-VNNI (`vpdpbusd` ONLY — NO `vpdpbssd`, NO AVX-512) kernels.
    //! Every kernel uses exact integer arithmetic with zero `sign_epi8` bugs.
    use super::{
        dot_i2i8_scalar, dot_i4i8_grouped_scalar, dot_i4i8_scalar, dot_i8i8_scalar, sum_i8_scalar,
    };
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn hsum256(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let mut s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    }

    /// Unpack 16 packed-int4 bytes into 32 unsigned nibble bytes `[0, 15]` in order.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn unpack_i4_u8_32(ptr: *const u8, m4: __m128i) -> __m256i {
        let by = _mm_loadu_si128(ptr as *const __m128i);
        let lo = _mm_and_si128(by, m4);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(by), m4);
        let n0 = _mm_unpacklo_epi8(lo, hi);
        let n1 = _mm_unpackhi_epi8(lo, hi);
        _mm256_set_m128i(n1, n0)
    }

    /// Unpack 32 packed-int4 bytes into two vectors of 32 unsigned nibbles `[0, 15]`
    /// using one 32-byte load + two lane permutes.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn unpack_i4_u8_64(ptr: *const u8, m4: __m256i) -> (__m256i, __m256i) {
        let by = _mm256_loadu_si256(ptr as *const __m256i);
        let lo = _mm256_and_si256(by, m4);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(by), m4);
        let p0 = _mm256_unpacklo_epi8(lo, hi); // lane0: 0..15, lane1: 32..47
        let p1 = _mm256_unpackhi_epi8(lo, hi); // lane0: 16..31, lane1: 48..63
        let w0 = _mm256_permute2x128_si256::<0x20>(p0, p1);
        let w1 = _mm256_permute2x128_si256::<0x31>(p0, p1);
        (w0, w1)
    }

    /// Unpack 8 packed-int2 bytes into 32 unsigned 2-bit bytes `[0, 3]` in order.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unpack_i2_u8_32(ptr: *const u8, m2: __m128i) -> __m256i {
        let by = _mm_loadl_epi64(ptr as *const __m128i);
        let f0 = _mm_and_si128(by, m2);
        let f1 = _mm_and_si128(_mm_srli_epi16::<2>(by), m2);
        let f2 = _mm_and_si128(_mm_srli_epi16::<4>(by), m2);
        let f3 = _mm_and_si128(_mm_srli_epi16::<6>(by), m2);
        let lo01 = _mm_unpacklo_epi8(f0, f1);
        let lo23 = _mm_unpacklo_epi8(f2, f3);
        let r_lo = _mm_unpacklo_epi16(lo01, lo23);
        let r_hi = _mm_unpackhi_epi16(lo01, lo23);
        _mm256_set_m128i(r_hi, r_lo)
    }

    /// Exact `Σ x[i]` via AVX2 (`maddubs(1, x)` never overflows i16: `|2*128| << 32767`).
    ///
    /// # Safety
    /// CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn sum_i8_avx2(x: &[i8]) -> i32 {
        let n = x.len();
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let xp = x.as_ptr();
        while i + 64 <= n {
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16));
            i += 64;
        }
        while i + 32 <= n {
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            i += 32;
        }
        let mut sum = hsum256(_mm256_add_epi32(s0, s1));
        if i < n {
            sum = sum.wrapping_add(sum_i8_scalar(&x[i..]));
        }
        sum
    }

    /// Exact `Σ x[i]` via AVX-VNNI `vpdpbusd`.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn sum_i8_vnni(x: &[i8]) -> i32 {
        let n = x.len();
        let ones8 = _mm256_set1_epi8(1);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let xp = x.as_ptr();
        while i + 64 <= n {
            s0 = _mm256_dpbusd_avx_epi32(s0, ones8, _mm256_loadu_si256(xp.add(i) as *const __m256i));
            s1 = _mm256_dpbusd_avx_epi32(s1, ones8, _mm256_loadu_si256(xp.add(i + 32) as *const __m256i));
            i += 64;
        }
        while i + 32 <= n {
            s0 = _mm256_dpbusd_avx_epi32(s0, ones8, _mm256_loadu_si256(xp.add(i) as *const __m256i));
            i += 32;
        }
        let mut sum = hsum256(_mm256_add_epi32(s0, s1));
        if i < n {
            sum = sum.wrapping_add(sum_i8_scalar(&x[i..]));
        }
        sum
    }

    /// int8·int8 via AVX2 widening `cvtepi8_epi16` + `madd_epi16` → `i32`.
    ///
    /// Replaces the old `sign_epi8` trick which returned the wrong sign for
    /// `w == -128 && x == -128` AND for any `w < 0 && x == -128` (and could
    /// saturate `maddubs_epi16` on adjacent `(-128,-128)` pairs). Here every
    /// pair sums to at most `2 * 16384 = 32768`, directly in `i32` lanes.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i8i8_avx2(w: &[i8], x: &[i8], n: usize) -> i32 {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 32 <= n {
            let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
            let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(i) as *const __m128i));
            let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i + 16) as *const __m128i));
            let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(i + 16) as *const __m128i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
            i += 32;
        }
        while i + 16 <= n {
            let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp.add(i) as *const __m128i));
            let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(i) as *const __m128i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
            i += 16;
        }
        let mut sum = hsum256(_mm256_add_epi32(acc0, acc1));
        if i < n {
            sum = sum.wrapping_add(dot_i8i8_scalar(&w[i..], &x[i..], n - i));
        }
        sum
    }

    /// int8·int8 via AVX-VNNI `vpdpbusd` using bias-128 (`w_u = w ^ 0x80 ∈ [0,255]`):
    /// `Σ (w · x) = Σ (w_u · x) - 128 · Σ x`.
    ///
    /// Zero `sign_epi8`, exact for ALL `(w, x) ∈ [-128, 127]^2` including
    /// `(-128, -128)` and `w < 0, x == -128` (`vpdpbusd` is wrapping 32-bit
    /// addition, so the modular identity holds for every `n`).
    ///
    /// # Safety
    /// The CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i8i8_vnni(w: &[i8], x: &[i8], n: usize) -> i32 {
        let bias = _mm256_set1_epi8(-128i8);
        let ones = _mm256_set1_epi8(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut sx0 = _mm256_setzero_si256();
        let mut sx1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        while i + 64 <= n {
            let wu0 = _mm256_xor_si256(_mm256_loadu_si256(wp.add(i) as *const __m256i), bias);
            let xv0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, wu0, xv0);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, xv0);

            let wu1 = _mm256_xor_si256(_mm256_loadu_si256(wp.add(i + 32) as *const __m256i), bias);
            let xv1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc1 = _mm256_dpbusd_avx_epi32(acc1, wu1, xv1);
            sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, xv1);
            i += 64;
        }
        while i + 32 <= n {
            let wu0 = _mm256_xor_si256(_mm256_loadu_si256(wp.add(i) as *const __m256i), bias);
            let xv0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, wu0, xv0);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, xv0);
            i += 32;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sx = _mm256_add_epi32(sx0, sx1);
        let mut sum = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<7>(sx)));
        if i < n {
            sum = sum.wrapping_add(dot_i8i8_scalar(&w[i..], &x[i..], n - i));
        }
        sum
    }

    /// packed-int4·int8 via AVX2 bias-out trick: `(q-8)·x = q·x - 8·Σx`.
    /// `q ∈ [0, 15]` is already unsigned, so `maddubs(q, x)` never overflows i16
    /// (`2 * 15 * 128 = 3840 << 32767`) and `sign_epi8` is completely eliminated.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i4i8_avx2(w4: &[u8], x: &[i8], n: usize) -> i32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut sx0 = _mm256_setzero_si256();
        let mut sx1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while i + 64 <= n {
            let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
            sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16));
            sx1 = _mm256_add_epi32(sx1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16));
            i += 64;
        }
        while i + 32 <= n {
            let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
            sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            i += 32;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sx = _mm256_add_epi32(sx0, sx1);
        let mut sum = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<3>(sx)));
        if i < n {
            sum = sum.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], n - i));
        }
        sum
    }

    /// packed-int4·int8 via AVX-VNNI `vpdpbusd` using the bias-out trick:
    /// `(q - 8) · x = q · x - 8 · Σ x`. Zero `sub_epi8`, zero `sign_epi8`,
    /// 4 accumulators over 128 elements per iteration, single `hsum256`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i4i8_vnni(w4: &[u8], x: &[i8], n: usize) -> i32 {
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi8(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut sx0 = _mm256_setzero_si256();
        let mut sx1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while i + 128 <= n {
            let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
            acc1 = _mm256_dpbusd_avx_epi32(acc1, w1, x1);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
            sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, x1);

            let (w2, w3) = unpack_i4_u8_64(wp.add((i + 64) >> 1), m4);
            let x2 = _mm256_loadu_si256(xp.add(i + 64) as *const __m256i);
            let x3 = _mm256_loadu_si256(xp.add(i + 96) as *const __m256i);
            acc2 = _mm256_dpbusd_avx_epi32(acc2, w2, x2);
            acc3 = _mm256_dpbusd_avx_epi32(acc3, w3, x3);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x2);
            sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, x3);
            i += 128;
        }
        while i + 64 <= n {
            let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
            acc1 = _mm256_dpbusd_avx_epi32(acc1, w1, x1);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
            sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, x1);
            i += 64;
        }
        while i + 32 <= n {
            let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
            i += 32;
        }
        let acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
        let sx = _mm256_add_epi32(sx0, sx1);
        let mut sum = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<3>(sx)));
        if i < n {
            sum = sum.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], n - i));
        }
        sum
    }

    /// grouped packed-int4·int8 via AVX2 with the group loop INSIDE
    /// `#[target_feature]` (eliminates per-group dispatch and uses 1 `hsum256`
    /// per group). Precondition: `gs > 0 && gs & 1 == 0`.
    ///
    /// # Safety
    /// CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i4i8_grouped_avx2(
        w4: &[u8],
        x: &[i8],
        scales: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        if n == 0 || gs == 0 {
            return 0.0;
        }
        if gs & 1 == 1 {
            return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
        }
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut out = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while start < n {
            let len = gs.min(n - start);
            let g_end = start + len;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut sx0 = _mm256_setzero_si256();
            let mut sx1 = _mm256_setzero_si256();
            let mut i = start;
            while i + 64 <= g_end {
                let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
                let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
                sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16));
                sx1 = _mm256_add_epi32(sx1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16));
                i += 64;
            }
            while i + 32 <= g_end {
                let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
                let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
                sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
                i += 32;
            }
            let acc = _mm256_add_epi32(acc0, acc1);
            let sx = _mm256_add_epi32(sx0, sx1);
            let mut d = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<3>(sx)));
            if i < g_end {
                d = d.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], g_end - i));
            }
            out += scales[g] * d as f32;
            start = g_end;
            g += 1;
        }
        out
    }

    /// grouped packed-int4·int8 via AVX-VNNI `vpdpbusd` with the group loop
    /// INSIDE `#[target_feature]` (hoisted constants, 1 `hsum256` per group).
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i4i8_grouped_vnni(
        w4: &[u8],
        x: &[i8],
        scales: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        if n == 0 || gs == 0 {
            return 0.0;
        }
        if gs & 1 == 1 {
            return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
        }
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones = _mm256_set1_epi8(1);
        let mut out = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while start < n {
            let len = gs.min(n - start);
            let g_end = start + len;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut sx0 = _mm256_setzero_si256();
            let mut sx1 = _mm256_setzero_si256();
            let mut i = start;
            while i + 64 <= g_end {
                let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
                let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
                acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
                acc1 = _mm256_dpbusd_avx_epi32(acc1, w1, x1);
                sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
                sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, x1);
                i += 64;
            }
            while i + 32 <= g_end {
                let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
                let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
                sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
                i += 32;
            }
            let acc = _mm256_add_epi32(acc0, acc1);
            let sx = _mm256_add_epi32(sx0, sx1);
            let mut d = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<3>(sx)));
            if i < g_end {
                d = d.wrapping_add(dot_i4i8_scalar(&w4[i >> 1..], &x[i..], g_end - i));
            }
            out += scales[g] * d as f32;
            start = g_end;
            g += 1;
        }
        out
    }

    /// grouped packed-int4·int8 via AVX-VNNI with hoisted `group_sx[g]`.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i4i8_grouped_with_sx_vnni(
        w4: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        if n == 0 || gs == 0 {
            return 0.0;
        }
        if gs & 1 == 1 {
            return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
        }
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let mut out = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while start < n {
            let len = gs.min(n - start);
            let g_end = start + len;
            let d = if len & 31 == 0 {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut i = start;
                while i + 64 <= g_end {
                    let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        w0,
                        _mm256_loadu_si256(xp.add(i) as *const __m256i),
                    );
                    acc1 = _mm256_dpbusd_avx_epi32(
                        acc1,
                        w1,
                        _mm256_loadu_si256(xp.add(i + 32) as *const __m256i),
                    );
                    i += 64;
                }
                while i + 32 <= g_end {
                    let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        w0,
                        _mm256_loadu_si256(xp.add(i) as *const __m256i),
                    );
                    i += 32;
                }
                hsum256(_mm256_add_epi32(acc0, acc1)).wrapping_sub(group_sx[g].wrapping_shl(3))
            } else {
                dot_i4i8_scalar(&w4[start >> 1..], &x[start..], len)
            };
            out += scales[g] * d as f32;
            start = g_end;
            g += 1;
        }
        out
    }

    /// grouped packed-int4·int8 via AVX2 with hoisted `group_sx[g]`.
    ///
    /// # Safety
    /// CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i4i8_grouped_with_sx_avx2(
        w4: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        if n == 0 || gs == 0 {
            return 0.0;
        }
        if gs & 1 == 1 {
            return dot_i4i8_grouped_scalar(w4, x, scales, n, gs);
        }
        let m4 = _mm256_set1_epi8(0x0F);
        let m4_128 = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut out = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        let wp = w4.as_ptr();
        let xp = x.as_ptr();
        while start < n {
            let len = gs.min(n - start);
            let g_end = start + len;
            let d = if len & 31 == 0 {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut i = start;
                while i + 64 <= g_end {
                    let (w0, w1) = unpack_i4_u8_64(wp.add(i >> 1), m4);
                    let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                    let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
                    acc0 = _mm256_add_epi32(
                        acc0,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16),
                    );
                    acc1 = _mm256_add_epi32(
                        acc1,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16),
                    );
                    i += 64;
                }
                while i + 32 <= g_end {
                    let w0 = unpack_i4_u8_32(wp.add(i >> 1), m4_128);
                    let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
                    acc0 = _mm256_add_epi32(
                        acc0,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16),
                    );
                    i += 32;
                }
                hsum256(_mm256_add_epi32(acc0, acc1)).wrapping_sub(group_sx[g].wrapping_shl(3))
            } else {
                dot_i4i8_scalar(&w4[start >> 1..], &x[start..], len)
            };
            out += scales[g] * d as f32;
            start = g_end;
            g += 1;
        }
        out
    }

    /// packed-int2·int8 via AVX2 bias-out trick: `(q - 2) · x = q · x - 2 · Σ x`.
    /// 2 accumulators over 64 elements/iter, zero `sign_epi8`, single `hsum256`.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i2i8_avx2(w2: &[u8], x: &[i8], n: usize) -> i32 {
        let m2 = _mm_set1_epi8(0x03);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut sx0 = _mm256_setzero_si256();
        let mut sx1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w2.as_ptr();
        let xp = x.as_ptr();
        while i + 64 <= n {
            let w0 = unpack_i2_u8_32(wp.add(i >> 2), m2);
            let w1 = unpack_i2_u8_32(wp.add((i + 32) >> 2), m2);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
            sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16));
            sx1 = _mm256_add_epi32(sx1, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16));
            i += 64;
        }
        while i + 32 <= n {
            let w0 = unpack_i2_u8_32(wp.add(i >> 2), m2);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16));
            sx0 = _mm256_add_epi32(sx0, _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16));
            i += 32;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sx = _mm256_add_epi32(sx0, sx1);
        let mut sum = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<1>(sx)));
        if i < n {
            sum = sum.wrapping_add(dot_i2i8_scalar(&w2[i >> 2..], &x[i..], n - i));
        }
        sum
    }

    /// packed-int2·int8 via AVX-VNNI `vpdpbusd` using bias-out:
    /// `(q - 2) · x = q · x - 2 · Σ x`. Zero `sign_epi8`, 2 accumulators, 1 `hsum256`.
    ///
    /// # Safety
    /// CPU must support AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i2i8_vnni(w2: &[u8], x: &[i8], n: usize) -> i32 {
        let m2 = _mm_set1_epi8(0x03);
        let ones = _mm256_set1_epi8(1);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut sx0 = _mm256_setzero_si256();
        let mut sx1 = _mm256_setzero_si256();
        let mut i = 0usize;
        let wp = w2.as_ptr();
        let xp = x.as_ptr();
        while i + 64 <= n {
            let w0 = unpack_i2_u8_32(wp.add(i >> 2), m2);
            let w1 = unpack_i2_u8_32(wp.add((i + 32) >> 2), m2);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(i + 32) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
            acc1 = _mm256_dpbusd_avx_epi32(acc1, w1, x1);
            sx1 = _mm256_dpbusd_avx_epi32(sx1, ones, x1);
            i += 64;
        }
        while i + 32 <= n {
            let w0 = unpack_i2_u8_32(wp.add(i >> 2), m2);
            let x0 = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, w0, x0);
            sx0 = _mm256_dpbusd_avx_epi32(sx0, ones, x0);
            i += 32;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let sx = _mm256_add_epi32(sx0, sx1);
        let mut sum = hsum256(_mm256_sub_epi32(acc, _mm256_slli_epi32::<1>(sx)));
        if i < n {
            sum = sum.wrapping_add(dot_i2i8_scalar(&w2[i >> 2..], &x[i..], n - i));
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_i2g {
    use super::x86::{hsum256, unpack_i2_u8_32};
    use std::arch::x86_64::*;

    const GROUP: usize = 64;
    const GROUP_BYTES: usize = 16;

    /// # Safety
    /// AVX2 required.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i2i8_g64_avx2(w2: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            let (d, sx) = if len == GROUP {
                let w0 = unpack_i2_u8_32(w2.as_ptr().add(base), m2);
                let w1 = unpack_i2_u8_32(w2.as_ptr().add(base + 8), m2);
                let x0 = _mm256_loadu_si256(x.as_ptr().add(start) as *const __m256i);
                let x1 = _mm256_loadu_si256(x.as_ptr().add(start + 32) as *const __m256i);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16);
                let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16);
                let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16);
                (
                    hsum256(_mm256_add_epi32(d0, d1)),
                    hsum256(_mm256_add_epi32(s0, s1)),
                )
            } else {
                let mut d = 0i32;
                let mut sxs = 0i32;
                for k in 0..len {
                    let field = ((w2[base + (k >> 2)] >> (2 * (k & 3))) & 0x03) as i32;
                    let xv = x[start + k] as i32;
                    d = d.wrapping_add(field * xv);
                    sxs = sxs.wrapping_add(xv);
                }
                (d, sxs)
            };
            acc += scales[2 * g] * d as f32 + scales[2 * g + 1] * sx as f32;
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// # Safety
    /// AVX2 and AVX-VNNI required.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i2i8_g64_vnni(w2: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let ones = _mm256_set1_epi8(1);
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            let (d, sx) = if len == GROUP {
                let w0 = unpack_i2_u8_32(w2.as_ptr().add(base), m2);
                let w1 = unpack_i2_u8_32(w2.as_ptr().add(base + 8), m2);
                let x0 = _mm256_loadu_si256(x.as_ptr().add(start) as *const __m256i);
                let x1 = _mm256_loadu_si256(x.as_ptr().add(start + 32) as *const __m256i);
                let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
                let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, x1);
                let s0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x0);
                let s1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x1);
                (
                    hsum256(_mm256_add_epi32(d0, d1)),
                    hsum256(_mm256_add_epi32(s0, s1)),
                )
            } else {
                let mut d = 0i32;
                let mut sxs = 0i32;
                for k in 0..len {
                    let field = ((w2[base + (k >> 2)] >> (2 * (k & 3))) & 0x03) as i32;
                    let xv = x[start + k] as i32;
                    d = d.wrapping_add(field * xv);
                    sxs = sxs.wrapping_add(xv);
                }
                (d, sxs)
            };
            acc += scales[2 * g] * d as f32 + scales[2 * g + 1] * sx as f32;
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// Affine int2-g64 via AVX-VNNI with hoisted `group_sx[g]` — single
    /// `hsum256` per group, zero `Σx` work inside the weight loop.
    ///
    /// # Safety
    /// AVX2 and AVX-VNNI required.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i2i8_g64_with_sx_vnni(
        w2: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
    ) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            let (d, sx) = if len == GROUP {
                let w0 = unpack_i2_u8_32(w2.as_ptr().add(base), m2);
                let w1 = unpack_i2_u8_32(w2.as_ptr().add(base + 8), m2);
                let x0 = _mm256_loadu_si256(x.as_ptr().add(start) as *const __m256i);
                let x1 = _mm256_loadu_si256(x.as_ptr().add(start + 32) as *const __m256i);
                let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
                let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, x1);
                (hsum256(_mm256_add_epi32(d0, d1)), group_sx[g])
            } else {
                let mut d = 0i32;
                let mut sxs = 0i32;
                for k in 0..len {
                    let field = ((w2[base + (k >> 2)] >> (2 * (k & 3))) & 0x03) as i32;
                    let xv = x[start + k] as i32;
                    d = d.wrapping_add(field * xv);
                    sxs = sxs.wrapping_add(xv);
                }
                (d, sxs)
            };
            acc += scales[2 * g] * d as f32 + scales[2 * g + 1] * sx as f32;
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// Affine int2-g64 via AVX2 with hoisted `group_sx[g]`.
    ///
    /// # Safety
    /// AVX2 required.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i2i8_g64_with_sx_avx2(
        w2: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
    ) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            let (d, sx) = if len == GROUP {
                let w0 = unpack_i2_u8_32(w2.as_ptr().add(base), m2);
                let w1 = unpack_i2_u8_32(w2.as_ptr().add(base + 8), m2);
                let x0 = _mm256_loadu_si256(x.as_ptr().add(start) as *const __m256i);
                let x1 = _mm256_loadu_si256(x.as_ptr().add(start + 32) as *const __m256i);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16);
                (hsum256(_mm256_add_epi32(d0, d1)), group_sx[g])
            } else {
                let mut d = 0i32;
                let mut sxs = 0i32;
                for k in 0..len {
                    let field = ((w2[base + (k >> 2)] >> (2 * (k & 3))) & 0x03) as i32;
                    let xv = x[start + k] as i32;
                    d = d.wrapping_add(field * xv);
                    sxs = sxs.wrapping_add(xv);
                }
                (d, sxs)
            };
            acc += scales[2 * g] * d as f32 + scales[2 * g + 1] * sx as f32;
            start += GROUP;
            g += 1;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_i3 {
    use super::dot_i3i8_g64_scalar;
    use super::x86::{hsum256, unpack_i2_u8_32};
    use std::arch::x86_64::*;

    const GROUP: usize = 64;
    const LOW_BYTES: usize = 16;
    const GROUP_BYTES: usize = 24;

    /// Unpack one 32-element half of a 3-bit g64 group into unsigned `[0, 7]`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn unpack_i3_u8_32(
        w3_ptr: *const u8,
        half_idx: usize,
        m2: __m128i,
        b4: __m256i,
        bitmask: __m256i,
        spread: __m256i,
    ) -> __m256i {
        let k = half_idx * 32;
        let low = unpack_i2_u8_32(w3_ptr.add(k >> 2), m2);
        let hp = w3_ptr.add(LOW_BYTES + (k >> 3)) as *const i32;
        let bcast = _mm256_shuffle_epi8(_mm256_set1_epi32(hp.read_unaligned()), spread);
        let isset = _mm256_cmpeq_epi8(_mm256_and_si256(bcast, bitmask), bitmask);
        let high = _mm256_and_si256(isset, b4);
        _mm256_or_si256(low, high)
    }

    /// int3-g64 via AVX2 bias-out trick: `(q - 4) · x = q · x - 4 · Σ x`.
    /// Constants hoisted outside the group loop; 2 independent accumulators;
    /// single `hsum256` per group.
    ///
    /// # Safety
    /// Caller has verified AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i3i8_g64_avx2(w3: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let b4 = _mm256_set1_epi8(4);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let bitmask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64,
            -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        let spread = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            if len == GROUP {
                let wp = w3.as_ptr().add(base);
                let xp = x.as_ptr().add(start);
                let q0 = unpack_i3_u8_32(wp, 0, m2, b4, bitmask, spread);
                let q1 = unpack_i3_u8_32(wp, 1, m2, b4, bitmask, spread);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones16);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16);
                let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x0), ones16);
                let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, x1), ones16);
                let d = hsum256(_mm256_sub_epi32(
                    _mm256_add_epi32(d0, d1),
                    _mm256_slli_epi32::<2>(_mm256_add_epi32(s0, s1)),
                ));
                acc += scales[g] * d as f32;
            } else {
                acc += dot_i3i8_g64_scalar(&w3[base..], &x[start..], &scales[g..g + 1], len);
            }
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// int3-g64 via AVX-VNNI `vpdpbusd` using bias-out: `(q - 4) · x = q · x - 4 · Σ x`.
    /// Zero `sign_epi8`, hoisted constants, 2 accumulators, 1 `hsum256`/group.
    ///
    /// # Safety
    /// Caller has verified AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i3i8_g64_vnni(w3: &[u8], x: &[i8], scales: &[f32], n: usize) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let b4 = _mm256_set1_epi8(4);
        let ones = _mm256_set1_epi8(1);
        let bitmask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64,
            -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        let spread = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            if len == GROUP {
                let wp = w3.as_ptr().add(base);
                let xp = x.as_ptr().add(start);
                let q0 = unpack_i3_u8_32(wp, 0, m2, b4, bitmask, spread);
                let q1 = unpack_i3_u8_32(wp, 1, m2, b4, bitmask, spread);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q0, x0);
                let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q1, x1);
                let s0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x0);
                let s1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, x1);
                let d = hsum256(_mm256_sub_epi32(
                    _mm256_add_epi32(d0, d1),
                    _mm256_slli_epi32::<2>(_mm256_add_epi32(s0, s1)),
                ));
                acc += scales[g] * d as f32;
            } else {
                acc += dot_i3i8_g64_scalar(&w3[base..], &x[start..], &scales[g..g + 1], len);
            }
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// int3-g64 via AVX-VNNI with hoisted `group_sx[g]`.
    ///
    /// # Safety
    /// Caller has verified AVX2 and AVX-VNNI.
    #[target_feature(enable = "avx2,avxvnni")]
    pub unsafe fn dot_i3i8_g64_with_sx_vnni(
        w3: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
    ) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let b4 = _mm256_set1_epi8(4);
        let bitmask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64,
            -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        let spread = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            if len == GROUP {
                let wp = w3.as_ptr().add(base);
                let xp = x.as_ptr().add(start);
                let q0 = unpack_i3_u8_32(wp, 0, m2, b4, bitmask, spread);
                let q1 = unpack_i3_u8_32(wp, 1, m2, b4, bitmask, spread);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q0, x0);
                let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q1, x1);
                let d = hsum256(_mm256_add_epi32(d0, d1)).wrapping_sub(group_sx[g].wrapping_shl(2));
                acc += scales[g] * d as f32;
            } else {
                acc += dot_i3i8_g64_scalar(&w3[base..], &x[start..], &scales[g..g + 1], len);
            }
            start += GROUP;
            g += 1;
        }
        acc
    }

    /// int3-g64 via AVX2 with hoisted `group_sx[g]`.
    ///
    /// # Safety
    /// Caller has verified AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_i3i8_g64_with_sx_avx2(
        w3: &[u8],
        x: &[i8],
        group_sx: &[i32],
        scales: &[f32],
        n: usize,
    ) -> f32 {
        let m2 = _mm_set1_epi8(0x03);
        let b4 = _mm256_set1_epi8(4);
        let ones16 = _mm256_set1_epi16(1);
        let bitmask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8, 1, 2, 4, 8, 16, 32, 64,
            -128i8, 1, 2, 4, 8, 16, 32, 64, -128i8,
        );
        let spread = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let mut acc = 0f32;
        let mut start = 0usize;
        let mut g = 0usize;
        while start < n {
            let len = GROUP.min(n - start);
            let base = g * GROUP_BYTES;
            if len == GROUP {
                let wp = w3.as_ptr().add(base);
                let xp = x.as_ptr().add(start);
                let q0 = unpack_i3_u8_32(wp, 0, m2, b4, bitmask, spread);
                let q1 = unpack_i3_u8_32(wp, 1, m2, b4, bitmask, spread);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones16);
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16);
                let d = hsum256(_mm256_add_epi32(d0, d1)).wrapping_sub(group_sx[g].wrapping_shl(2));
                acc += scales[g] * d as f32;
            } else {
                acc += dot_i3i8_g64_scalar(&w3[base..], &x[start..], &scales[g..g + 1], len);
            }
            start += GROUP;
            g += 1;
        }
        acc
    }
}

/// Startup-initialized function-pointer dispatch table for x86_64. Every entry
/// is a `#[inline(never)]` wrapper isolating `#[target_feature]` boundaries
/// per `rust-lang/rust#116573` — zero feature detection inside hot loops.
#[cfg(target_arch = "x86_64")]
mod x86_dispatch {
    use super::*;
    use std::sync::OnceLock;

    pub(super) struct Dispatch {
        pub(super) sum_i8: fn(&[i8]) -> i32,
        pub(super) dot_i8i8: fn(&[i8], &[i8], usize) -> i32,
        pub(super) dot_i4i8: fn(&[u8], &[i8], usize) -> i32,
        pub(super) dot_i4i8_grouped: fn(&[u8], &[i8], &[f32], usize, usize) -> f32,
        pub(super) dot_i4i8_grouped_with_sx: fn(&[u8], &[i8], &[i32], &[f32], usize, usize) -> f32,
        pub(super) dot_i2i8: fn(&[u8], &[i8], usize) -> i32,
        pub(super) dot_i2i8_g64: fn(&[u8], &[i8], &[f32], usize) -> f32,
        pub(super) dot_i2i8_g64_with_sx: fn(&[u8], &[i8], &[i32], &[f32], usize) -> f32,
        pub(super) dot_i3i8_g64: fn(&[u8], &[i8], &[f32], usize) -> f32,
        pub(super) dot_i3i8_g64_with_sx: fn(&[u8], &[i8], &[i32], &[f32], usize) -> f32,
    }

    #[inline(never)]
    fn sum_i8_vnni_w(x: &[i8]) -> i32 {
        unsafe { x86::sum_i8_vnni(x) }
    }
    #[inline(never)]
    fn sum_i8_avx2_w(x: &[i8]) -> i32 {
        unsafe { x86::sum_i8_avx2(x) }
    }
    #[inline(never)]
    fn sum_i8_scalar_w(x: &[i8]) -> i32 {
        sum_i8_scalar(x)
    }

    #[inline(never)]
    fn dot_i8i8_vnni_w(w: &[i8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i8i8_vnni(w, x, n) }
    }
    #[inline(never)]
    fn dot_i8i8_avx2_w(w: &[i8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i8i8_avx2(w, x, n) }
    }
    #[inline(never)]
    fn dot_i8i8_scalar_w(w: &[i8], x: &[i8], n: usize) -> i32 {
        dot_i8i8_scalar(w, x, n)
    }

    #[inline(never)]
    fn dot_i4i8_vnni_w(w4: &[u8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i4i8_vnni(w4, x, n) }
    }
    #[inline(never)]
    fn dot_i4i8_avx2_w(w4: &[u8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i4i8_avx2(w4, x, n) }
    }
    #[inline(never)]
    fn dot_i4i8_scalar_w(w4: &[u8], x: &[i8], n: usize) -> i32 {
        dot_i4i8_scalar(w4, x, n)
    }

    #[inline(never)]
    fn dot_i4i8_grouped_vnni_w(w4: &[u8], x: &[i8], s: &[f32], n: usize, gs: usize) -> f32 {
        unsafe { x86::dot_i4i8_grouped_vnni(w4, x, s, n, gs) }
    }
    #[inline(never)]
    fn dot_i4i8_grouped_avx2_w(w4: &[u8], x: &[i8], s: &[f32], n: usize, gs: usize) -> f32 {
        unsafe { x86::dot_i4i8_grouped_avx2(w4, x, s, n, gs) }
    }
    #[inline(never)]
    fn dot_i4i8_grouped_scalar_w(w4: &[u8], x: &[i8], s: &[f32], n: usize, gs: usize) -> f32 {
        dot_i4i8_grouped_scalar(w4, x, s, n, gs)
    }

    #[inline(never)]
    fn dot_i4i8_grouped_sx_vnni_w(
        w4: &[u8],
        x: &[i8],
        gsx: &[i32],
        s: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        unsafe { x86::dot_i4i8_grouped_with_sx_vnni(w4, x, gsx, s, n, gs) }
    }
    #[inline(never)]
    fn dot_i4i8_grouped_sx_avx2_w(
        w4: &[u8],
        x: &[i8],
        gsx: &[i32],
        s: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        unsafe { x86::dot_i4i8_grouped_with_sx_avx2(w4, x, gsx, s, n, gs) }
    }
    #[inline(never)]
    fn dot_i4i8_grouped_sx_scalar_w(
        w4: &[u8],
        x: &[i8],
        _gsx: &[i32],
        s: &[f32],
        n: usize,
        gs: usize,
    ) -> f32 {
        dot_i4i8_grouped_scalar(w4, x, s, n, gs)
    }

    #[inline(never)]
    fn dot_i2i8_vnni_w(w2: &[u8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i2i8_vnni(w2, x, n) }
    }
    #[inline(never)]
    fn dot_i2i8_avx2_w(w2: &[u8], x: &[i8], n: usize) -> i32 {
        unsafe { x86::dot_i2i8_avx2(w2, x, n) }
    }
    #[inline(never)]
    fn dot_i2i8_scalar_w(w2: &[u8], x: &[i8], n: usize) -> i32 {
        dot_i2i8_scalar(w2, x, n)
    }

    #[inline(never)]
    fn dot_i2i8_g64_vnni_w(w2: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i2g::dot_i2i8_g64_vnni(w2, x, s, n) }
    }
    #[inline(never)]
    fn dot_i2i8_g64_avx2_w(w2: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i2g::dot_i2i8_g64_avx2(w2, x, s, n) }
    }
    #[inline(never)]
    fn dot_i2i8_g64_scalar_w(w2: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        dot_i2i8_g64_scalar(w2, x, s, n)
    }

    #[inline(never)]
    fn dot_i2i8_g64_sx_vnni_w(w2: &[u8], x: &[i8], gsx: &[i32], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i2g::dot_i2i8_g64_with_sx_vnni(w2, x, gsx, s, n) }
    }
    #[inline(never)]
    fn dot_i2i8_g64_sx_avx2_w(w2: &[u8], x: &[i8], gsx: &[i32], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i2g::dot_i2i8_g64_with_sx_avx2(w2, x, gsx, s, n) }
    }
    #[inline(never)]
    fn dot_i2i8_g64_sx_scalar_w(w2: &[u8], x: &[i8], _gsx: &[i32], s: &[f32], n: usize) -> f32 {
        dot_i2i8_g64_scalar(w2, x, s, n)
    }

    #[inline(never)]
    fn dot_i3i8_g64_vnni_w(w3: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i3::dot_i3i8_g64_vnni(w3, x, s, n) }
    }
    #[inline(never)]
    fn dot_i3i8_g64_avx2_w(w3: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i3::dot_i3i8_g64_avx2(w3, x, s, n) }
    }
    #[inline(never)]
    fn dot_i3i8_g64_scalar_w(w3: &[u8], x: &[i8], s: &[f32], n: usize) -> f32 {
        dot_i3i8_g64_scalar(w3, x, s, n)
    }

    #[inline(never)]
    fn dot_i3i8_g64_sx_vnni_w(w3: &[u8], x: &[i8], gsx: &[i32], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i3::dot_i3i8_g64_with_sx_vnni(w3, x, gsx, s, n) }
    }
    #[inline(never)]
    fn dot_i3i8_g64_sx_avx2_w(w3: &[u8], x: &[i8], gsx: &[i32], s: &[f32], n: usize) -> f32 {
        unsafe { x86_i3::dot_i3i8_g64_with_sx_avx2(w3, x, gsx, s, n) }
    }
    #[inline(never)]
    fn dot_i3i8_g64_sx_scalar_w(w3: &[u8], x: &[i8], _gsx: &[i32], s: &[f32], n: usize) -> f32 {
        dot_i3i8_g64_scalar(w3, x, s, n)
    }

    #[inline]
    pub(super) fn table() -> &'static Dispatch {
        static TABLE: OnceLock<Dispatch> = OnceLock::new();
        TABLE.get_or_init(|| {
            let has_avx2 = std::is_x86_feature_detected!("avx2");
            let has_vnni = has_avx2 && std::is_x86_feature_detected!("avxvnni");
            if has_vnni {
                Dispatch {
                    sum_i8: sum_i8_vnni_w,
                    dot_i8i8: dot_i8i8_vnni_w,
                    dot_i4i8: dot_i4i8_vnni_w,
                    dot_i4i8_grouped: dot_i4i8_grouped_vnni_w,
                    dot_i4i8_grouped_with_sx: dot_i4i8_grouped_sx_vnni_w,
                    dot_i2i8: dot_i2i8_vnni_w,
                    dot_i2i8_g64: dot_i2i8_g64_vnni_w,
                    dot_i2i8_g64_with_sx: dot_i2i8_g64_sx_vnni_w,
                    dot_i3i8_g64: dot_i3i8_g64_vnni_w,
                    dot_i3i8_g64_with_sx: dot_i3i8_g64_sx_vnni_w,
                }
            } else if has_avx2 {
                Dispatch {
                    sum_i8: sum_i8_avx2_w,
                    dot_i8i8: dot_i8i8_avx2_w,
                    dot_i4i8: dot_i4i8_avx2_w,
                    dot_i4i8_grouped: dot_i4i8_grouped_avx2_w,
                    dot_i4i8_grouped_with_sx: dot_i4i8_grouped_sx_avx2_w,
                    dot_i2i8: dot_i2i8_avx2_w,
                    dot_i2i8_g64: dot_i2i8_g64_avx2_w,
                    dot_i2i8_g64_with_sx: dot_i2i8_g64_sx_avx2_w,
                    dot_i3i8_g64: dot_i3i8_g64_avx2_w,
                    dot_i3i8_g64_with_sx: dot_i3i8_g64_sx_avx2_w,
                }
            } else {
                Dispatch {
                    sum_i8: sum_i8_scalar_w,
                    dot_i8i8: dot_i8i8_scalar_w,
                    dot_i4i8: dot_i4i8_scalar_w,
                    dot_i4i8_grouped: dot_i4i8_grouped_scalar_w,
                    dot_i4i8_grouped_with_sx: dot_i4i8_grouped_sx_scalar_w,
                    dot_i2i8: dot_i2i8_scalar_w,
                    dot_i2i8_g64: dot_i2i8_g64_scalar_w,
                    dot_i2i8_g64_with_sx: dot_i2i8_g64_sx_scalar_w,
                    dot_i3i8_g64: dot_i3i8_g64_scalar_w,
                    dot_i3i8_g64_with_sx: dot_i3i8_g64_sx_scalar_w,
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn i8_full(&mut self) -> i8 {
            (self.next() >> 33) as i8
        }
        fn nib(&mut self) -> i32 {
            (self.next() >> 40) as i32 % 16 - 8
        }
    }

    fn pack_i4(vals: &[i32]) -> Vec<u8> {
        let rb = vals.len().div_ceil(2);
        let mut out = vec![0u8; rb];
        for (i, &v) in vals.iter().enumerate() {
            let bias = (v + 8) as u8 & 0x0F;
            if i & 1 == 0 {
                out[i >> 1] |= bias;
            } else {
                out[i >> 1] |= bias << 4;
            }
        }
        out
    }

    const LENS: [usize; 14] = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 100, 128, 257];

    #[test]
    fn i8_neg128_times_neg128_and_signed_extremes() {
        // Explicit public-API regression test for the old sign_epi8 bug where
        // w == -128 && x == -128 (and w < 0 && x == -128) yielded the wrong sign
        // or saturated maddubs_epi16.
        for n in [1usize, 16, 32, 33, 64, 128, 257] {
            let w_all = vec![-128i8; n];
            let x_all = vec![-128i8; n];
            let want = n as i32 * 16_384;
            assert_eq!(dot_i8i8_scalar(&w_all, &x_all, n), want);
            assert_eq!(dot_i8i8(&w_all, &x_all, n), want, "dispatch -128*-128 n={n}");
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86::dot_i8i8_avx2(&w_all, &x_all, n) },
                        want,
                        "avx2 -128*-128 n={n}"
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(
                        unsafe { x86::dot_i8i8_vnni(&w_all, &x_all, n) },
                        want,
                        "vnni -128*-128 n={n}"
                    );
                }
            }

            let w_neg = vec![-5i8; n];
            let want_neg = n as i32 * 640;
            assert_eq!(dot_i8i8(&w_neg, &x_all, n), want_neg, "dispatch -5*-128 n={n}");
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86::dot_i8i8_avx2(&w_neg, &x_all, n) },
                        want_neg,
                        "avx2 -5*-128 n={n}"
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(
                        unsafe { x86::dot_i8i8_vnni(&w_neg, &x_all, n) },
                        want_neg,
                        "vnni -5*-128 n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn i8_simd_matches_scalar_full_range() {
        let mut rng = Lcg(0x1234_5678);
        for &n in &LENS {
            let w: Vec<i8> = (0..n).map(|_| rng.i8_full()).collect();
            let x: Vec<i8> = (0..n).map(|_| rng.i8_full()).collect();
            let reference = dot_i8i8_scalar(&w, &x, n);
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { x86::dot_i8i8_avx2(&w, &x, n) }, reference, "avx2 n={n}");
                    assert_eq!(unsafe { x86::sum_i8_avx2(&x) }, sum_i8_scalar(&x), "sum avx2 n={n}");
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(unsafe { x86::dot_i8i8_vnni(&w, &x, n) }, reference, "vnni n={n}");
                    assert_eq!(unsafe { x86::sum_i8_vnni(&x) }, sum_i8_scalar(&x), "sum vnni n={n}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    assert_eq!(
                        unsafe { aarch64::dot_i8i8_neon(&w, &x, n) },
                        reference,
                        "neon n={n}"
                    );
                }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    assert_eq!(
                        unsafe { aarch64::dot_i8i8_dotprod(&w, &x, n) },
                        reference,
                        "sdot n={n}"
                    );
                }
            }
            assert_eq!(dot_i8i8(&w, &x, n), reference, "dispatch n={n}");
            assert_eq!(sum_i8(&x), sum_i8_scalar(&x), "sum dispatch n={n}");
        }
    }

    #[test]
    fn i4_simd_matches_scalar_full_range() {
        let mut rng = Lcg(0x9e37_79b9);
        for &n in &LENS {
            let vals: Vec<i32> = (0..n).map(|_| rng.nib()).collect();
            let w4 = pack_i4(&vals);
            let x: Vec<i8> = (0..n).map(|_| rng.i8_full()).collect();
            let reference = dot_i4i8_scalar(&w4, &x, n);
            let hand: i32 = vals.iter().zip(&x).map(|(&v, &xi)| v * xi as i32).sum();
            assert_eq!(reference, hand, "pack/unpack n={n}");
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86::dot_i4i8_avx2(&w4, &x, n) },
                        reference,
                        "avx2 i4 n={n}"
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(unsafe { x86::dot_i4i8_vnni(&w4, &x, n) }, reference, "vnni i4 n={n}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    assert_eq!(
                        unsafe { aarch64::dot_i4i8_neon(&w4, &x, n) },
                        reference,
                        "neon i4 n={n}"
                    );
                }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    assert_eq!(
                        unsafe { aarch64::dot_i4i8_dotprod(&w4, &x, n) },
                        reference,
                        "sdot i4 n={n}"
                    );
                }
            }
            assert_eq!(dot_i4i8(&w4, &x, n), reference, "dispatch i4 n={n}");
        }
        // Extreme nibble/x combinations: q=0, q=15, x=-128, x=127.
        for q in [0i32, 15] {
            for xv in [-128i8, 127] {
                let vals = vec![q - 8; 137];
                let w4 = pack_i4(&vals);
                let x = vec![xv; 137];
                let want = 137 * (q - 8) * xv as i32;
                assert_eq!(dot_i4i8(&w4, &x, 137), want);
            }
        }
    }

    #[test]
    fn i4_grouped_guards_gs_zero_and_odd_gs() {
        let vals: Vec<i32> = (0..75).map(|i| (i * 5 % 16) - 8).collect();
        let w4 = pack_i4(&vals);
        let x: Vec<i8> = (0..75).map(|i| ((i * 29 % 256) as i32 - 128) as i8).collect();
        let scales = vec![0.25f32; 75];

        // gs == 0 must return 0.0 instead of looping forever.
        assert_eq!(dot_i4i8_grouped_scalar(&w4, &x, &scales, 75, 0).to_bits(), 0.0f32.to_bits());
        assert_eq!(dot_i4i8_grouped(&w4, &x, &scales, 75, 0).to_bits(), 0.0f32.to_bits());
        assert_eq!(
            dot_i4i8_grouped_with_sx(&w4, &x, &[], &scales, 75, 0).to_bits(),
            0.0f32.to_bits()
        );

        // Odd gs must preserve nibble parity across group boundaries.
        for gs in [1usize, 3, 7, 15, 33] {
            let ng = 75usize.div_ceil(gs);
            let sc: Vec<f32> = (0..ng).map(|g| 0.03 + 0.07 * g as f32).collect();
            let mut hand = 0f32;
            for (g, &scale) in sc.iter().enumerate() {
                let (s, e) = (g * gs, ((g + 1) * gs).min(75));
                let d: i32 = (s..e).map(|i| vals[i] * x[i] as i32).sum();
                hand += scale * d as f32;
            }
            assert_eq!(dot_i4i8_grouped_scalar(&w4, &x, &sc, 75, gs).to_bits(), hand.to_bits());
            assert_eq!(dot_i4i8_grouped(&w4, &x, &sc, 75, gs).to_bits(), hand.to_bits());
            assert_eq!(
                dot_i4i8_grouped_with_sx(&w4, &x, &[], &sc, 75, gs).to_bits(),
                hand.to_bits()
            );
        }
    }

    #[test]
    fn i4_grouped_simd_and_with_sx_match_scalar() {
        let mut rng = Lcg(0xdead_beef);
        for &(n, gs) in &[
            (0usize, 32usize),
            (32, 16),
            (96, 32),
            (128, 128),
            (70, 16),
            (10, 16),
            (256, 64),
            (260, 128),
            (192, 64),
        ] {
            let vals: Vec<i32> = (0..n).map(|_| rng.nib()).collect();
            let w4 = pack_i4(&vals);
            let x: Vec<i8> = (0..n).map(|_| rng.i8_full()).collect();
            let ng = if n == 0 { 0 } else { n.div_ceil(gs) };
            let scales: Vec<f32> = (0..ng).map(|g| 0.01 + 0.05 * g as f32).collect();
            let mut gsx = vec![0i32; ng];
            sum_i8_groups(&x, gs, &mut gsx);
            let want = dot_i4i8_grouped_scalar(&w4, &x, &scales, n, gs);
            assert_eq!(dot_i4i8_grouped(&w4, &x, &scales, n, gs).to_bits(), want.to_bits());
            assert_eq!(
                dot_i4i8_grouped_with_sx(&w4, &x, &gsx, &scales, n, gs).to_bits(),
                want.to_bits()
            );
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86::dot_i4i8_grouped_avx2(&w4, &x, &scales, n, gs) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86::dot_i4i8_grouped_with_sx_avx2(&w4, &x, &gsx, &scales, n, gs) }
                            .to_bits(),
                        want.to_bits()
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(
                        unsafe { x86::dot_i4i8_grouped_vnni(&w4, &x, &scales, n, gs) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86::dot_i4i8_grouped_with_sx_vnni(&w4, &x, &gsx, &scales, n, gs) }
                            .to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn i2_simd_matches_scalar_full_range() {
        let mut rng = Lcg(0x1357_2468);
        for &n in &LENS {
            let vals: Vec<i32> = (0..n).map(|_| (rng.next() >> 40) as i32 % 4 - 2).collect();
            let mut w2 = vec![0u8; n.div_ceil(4)];
            for (i, &v) in vals.iter().enumerate() {
                w2[i >> 2] |= (((v + 2) as u8) & 0x03) << (2 * (i & 3));
            }
            let x: Vec<i8> = (0..n).map(|_| rng.i8_full()).collect();
            let reference = dot_i2i8_scalar(&w2, &x, n);
            let hand: i32 = vals.iter().zip(&x).map(|(&v, &xi)| v * xi as i32).sum();
            assert_eq!(reference, hand);
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { x86::dot_i2i8_avx2(&w2, &x, n) }, reference, "avx2 i2 n={n}");
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(unsafe { x86::dot_i2i8_vnni(&w2, &x, n) }, reference, "vnni i2 n={n}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    assert_eq!(
                        unsafe { aarch64::dot_i2i8_dotprod(&w2, &x, n) },
                        reference,
                        "sdot i2 n={n}"
                    );
                }
            }
            assert_eq!(dot_i2i8(&w2, &x, n), reference, "dispatch i2 n={n}");
        }
    }

    #[test]
    fn int2_g64_simd_and_with_sx_match_scalar() {
        fn pack(codes: &[u8]) -> Vec<u8> {
            let ng = codes.len().div_ceil(64);
            let mut q = vec![0u8; ng * 16];
            for (k, &u) in codes.iter().enumerate() {
                let (g, j) = (k / 64, k % 64);
                q[g * 16 + (j >> 2)] |= (u & 0x03) << (2 * (j & 3));
            }
            q
        }
        for n in [0usize, 1, 31, 32, 63, 64, 65, 128, 192, 200] {
            let codes: Vec<u8> = (0..n).map(|k| (k * 7 % 4) as u8).collect();
            let q = pack(&codes);
            let ng = n.div_ceil(64);
            let sc: Vec<f32> = (0..ng)
                .flat_map(|g| [0.125 + g as f32 * 0.5, -0.75 + g as f32 * 0.25])
                .collect();
            let x: Vec<i8> = (0..n).map(|k| (((k * 37) % 256) as i32 - 128) as i8).collect();
            let mut gsx = vec![0i32; ng];
            sum_i8_groups(&x, 64, &mut gsx);
            let want = dot_i2i8_g64_scalar(&q, &x, &sc, n);
            assert_eq!(dot_i2i8_g64(&q, &x, &sc, n).to_bits(), want.to_bits(), "n={n}");
            assert_eq!(
                dot_i2i8_g64_with_sx(&q, &x, &gsx, &sc, n).to_bits(),
                want.to_bits(),
                "with_sx n={n}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86_i2g::dot_i2i8_g64_avx2(&q, &x, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86_i2g::dot_i2i8_g64_with_sx_avx2(&q, &x, &gsx, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(
                        unsafe { x86_i2g::dot_i2i8_g64_vnni(&q, &x, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86_i2g::dot_i2i8_g64_with_sx_vnni(&q, &x, &gsx, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn int2_g64_dot_matches_dequantized_reference() {
        let n = 128usize;
        let codes: Vec<u8> = (0..n).map(|k| (k * 3 % 4) as u8).collect();
        let ng = n.div_ceil(64);
        let mut q = vec![0u8; ng * 16];
        for (k, &u) in codes.iter().enumerate() {
            q[(k / 64) * 16 + ((k % 64) >> 2)] |= (u & 0x03) << (2 * ((k % 64) & 3));
        }
        let sc: Vec<f32> = (0..ng)
            .flat_map(|g| [0.5 + g as f32, -1.25 * (g + 1) as f32])
            .collect();
        let x: Vec<i8> = (0..n).map(|k| ((k % 17) as i32 - 8) as i8).collect();
        let mut want = 0f64;
        for k in 0..n {
            let g = k / 64;
            let w = codes[k] as f64 * sc[2 * g] as f64 + sc[2 * g + 1] as f64;
            want += w * x[k] as f64;
        }
        let got = dot_i2i8_g64(&q, &x, &sc, n) as f64;
        assert!((got - want).abs() < 1e-3, "kernel {got} vs dequantized reference {want}");
    }

    #[test]
    fn int3_g64_simd_and_with_sx_match_scalar() {
        fn pack(codes: &[u8]) -> Vec<u8> {
            let ng = codes.len().div_ceil(64);
            let mut q = vec![0u8; ng * 24];
            for (k, &u) in codes.iter().enumerate() {
                let (g, j) = (k / 64, k % 64);
                let base = g * 24;
                q[base + (j >> 2)] |= (u & 0x03) << (2 * (j & 3));
                q[base + 16 + (j >> 3)] |= ((u >> 2) & 0x01) << (j & 7);
            }
            q
        }
        for n in [0usize, 1, 32, 63, 64, 65, 128, 200] {
            let codes: Vec<u8> = (0..n).map(|k| (k * 5 % 8) as u8).collect();
            let q = pack(&codes);
            let ng = n.div_ceil(64);
            let sc: Vec<f32> = (0..ng).map(|g| 0.125 + g as f32 * 0.5).collect();
            let x: Vec<i8> = (0..n).map(|k| (((k * 53) % 256) as i32 - 128) as i8).collect();
            let mut gsx = vec![0i32; ng];
            sum_i8_groups(&x, 64, &mut gsx);
            let want = dot_i3i8_g64_scalar(&q, &x, &sc, n);
            assert_eq!(dot_i3i8_g64(&q, &x, &sc, n).to_bits(), want.to_bits(), "n={n}");
            assert_eq!(
                dot_i3i8_g64_with_sx(&q, &x, &gsx, &sc, n).to_bits(),
                want.to_bits(),
                "with_sx n={n}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { x86_i3::dot_i3i8_g64_avx2(&q, &x, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86_i3::dot_i3i8_g64_with_sx_avx2(&q, &x, &gsx, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
                {
                    assert_eq!(
                        unsafe { x86_i3::dot_i3i8_g64_vnni(&q, &x, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                    assert_eq!(
                        unsafe { x86_i3::dot_i3i8_g64_with_sx_vnni(&q, &x, &gsx, &sc, n) }.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }
}
