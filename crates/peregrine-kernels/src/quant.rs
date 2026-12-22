//! Activation quantization — port of `qrow_i8` (`c/glm.c:581`).
//!
//! The IDOT path quantizes each activation row to int8 with a single per-row
//! scale, then does an integer dot against the int8/int4 weights. Reproduced
//! exactly (including the `1e-12` scale floor and round-ties-to-even) so the
//! Rust decode path is bit-identical to the C engine's on the S=1 hot path.
//!
//! On x86_64 AVX2 (and AVX-VNNI for `sum_i8`), dispatch goes through a startup
//! `OnceLock` function-pointer table with `#[inline(never)]` wrappers per
//! `rust-lang/rust#116573`.

/// Scalar reference: quantize `x[0..I]` into `q[0..I]`, returning `(scale, sum_q)`.
#[inline]
pub fn qrow_i8_with_sum_scalar(x: &[f32], q: &mut [i8]) -> (f32, i32) {
    // A real `assert!`, not `debug_assert!`: in release a length mismatch would
    // otherwise silently truncate via `zip` while the scale covers the full row.
    assert_eq!(x.len(), q.len(), "qrow_i8_with_sum_scalar: x and q length mismatch");
    let mut amax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let mut s = amax / 127.0;
    if s < 1e-12 {
        s = 1e-12;
    }
    let inv = 1.0 / s;
    let mut sum = 0i32;
    for (qi, &xi) in q.iter_mut().zip(x) {
        let v = (xi * inv).round_ties_even() as i8;
        *qi = v;
        sum = sum.wrapping_add(v as i32);
    }
    (s, sum)
}

/// Scalar reference for [`qrow_i8`].
#[inline]
pub fn qrow_i8_scalar(x: &[f32], q: &mut [i8]) -> f32 {
    qrow_i8_with_sum_scalar(x, q).0
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::qrow_i8_with_sum_scalar;
    use std::arch::x86_64::*;

    #[inline(never)]
    pub(super) fn qrow_i8_scalar_wrap(x: &[f32], q: &mut [i8]) -> (f32, i32) {
        qrow_i8_with_sum_scalar(x, q)
    }

    #[inline(never)]
    pub(super) fn qrow_i8_avx2_wrap(x: &[f32], q: &mut [i8]) -> (f32, i32) {
        // SAFETY: selected once at startup only when `avx2` is detected.
        unsafe { qrow_i8_with_sum_avx2(x, q) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmax_ps(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let mut m = _mm_max_ps(lo, hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ps(m, _mm_shuffle_ps::<0x01>(m, m));
        _mm_cvtss_f32(m)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_i32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let mut s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    }

    /// AVX2 `qrow_i8` with fused `Σ q[i]`, bit-identical to the scalar oracle
    /// for all finite inputs (falls back to scalar if `amax` is non-finite).
    ///
    /// # Safety
    /// CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn qrow_i8_with_sum_avx2(x: &[f32], q: &mut [i8]) -> (f32, i32) {
        let n = x.len();
        let sign_mask = _mm256_set1_ps(-0.0);
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut nan_acc = _mm256_setzero_ps();
        let mut i = 0usize;
        let xp = x.as_ptr();
        let qp = q.as_mut_ptr();

        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(xp.add(i));
            let v1 = _mm256_loadu_ps(xp.add(i + 8));
            nan_acc = _mm256_or_ps(
                nan_acc,
                _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0),
                    _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1),
                ),
            );
            let a0 = _mm256_andnot_ps(sign_mask, v0);
            let a1 = _mm256_andnot_ps(sign_mask, v1);
            // Operand order preserves NaN-ignoring semantics of `if a > amax`.
            vmax0 = _mm256_max_ps(a0, vmax0);
            vmax1 = _mm256_max_ps(a1, vmax1);
            i += 16;
        }
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(xp.add(i));
            nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
            let a0 = _mm256_andnot_ps(sign_mask, v0);
            vmax0 = _mm256_max_ps(a0, vmax0);
            i += 8;
        }
        let mut amax = hmax_ps(_mm256_max_ps(vmax0, vmax1));
        while i < n {
            let a = (*xp.add(i)).abs();
            if a > amax {
                amax = a;
            }
            i += 1;
        }
        if !amax.is_finite() || _mm256_movemask_ps(nan_acc) != 0 {
            return qrow_i8_with_sum_scalar(x, q);
        }

        let mut s = amax / 127.0;
        if s < 1e-12 {
            s = 1e-12;
        }
        let inv = 1.0 / s;
        let inv_v = _mm256_set1_ps(inv);
        let lane_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut sum_v = _mm256_setzero_si256();
        let mut j = 0usize;

        while j + 32 <= n {
            let r0 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), inv_v),
            );
            let r1 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 8)), inv_v),
            );
            let r2 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 16)), inv_v),
            );
            let r3 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(j + 24)), inv_v),
            );
            let i0 = _mm256_cvttps_epi32(r0);
            let i1 = _mm256_cvttps_epi32(r1);
            let i2 = _mm256_cvttps_epi32(r2);
            let i3 = _mm256_cvttps_epi32(r3);
            // `|xi * inv| <= 127` for all finite inputs, so packing is lossless.
            sum_v = _mm256_add_epi32(sum_v, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let p8 = _mm256_packs_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(p8, lane_perm);
            _mm256_storeu_si256(qp.add(j) as *mut __m256i, ordered);
            j += 32;
        }
        while j + 8 <= n {
            let r0 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(j)), inv_v),
            );
            let i0 = _mm256_cvttps_epi32(r0);
            sum_v = _mm256_add_epi32(sum_v, i0);
            let lo = _mm256_castsi256_si128(i0);
            let hi = _mm256_extracti128_si256::<1>(i0);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(qp.add(j) as *mut __m128i, p8);
            j += 8;
        }
        let mut sum = hsum256_i32(sum_v);
        while j < n {
            let v = ((*xp.add(j)) * inv).round_ties_even() as i8;
            *qp.add(j) = v;
            sum = sum.wrapping_add(v as i32);
            j += 1;
        }
        (s, sum)
    }

    #[inline]
    pub(super) fn pick() -> fn(&[f32], &mut [i8]) -> (f32, i32) {
        static FN: std::sync::OnceLock<fn(&[f32], &mut [i8]) -> (f32, i32)> =
            std::sync::OnceLock::new();
        *FN.get_or_init(|| {
            if std::is_x86_feature_detected!("avx2") {
                qrow_i8_avx2_wrap
            } else {
                qrow_i8_scalar_wrap
            }
        })
    }
}

/// Quantize one activation row `x[0..I]` into `q[0..I]` (int8), returning both
/// the per-row scale `s` and the exact integer sum `Σ q[i]` for bias-out
/// (`(q_w - bias) * x = q_w * x - bias * Σ x`) integer-dot / GEMM kernels.
#[inline]
pub fn qrow_i8_with_sum(x: &[f32], q: &mut [i8]) -> (f32, i32) {
    assert_eq!(x.len(), q.len());
    #[cfg(target_arch = "x86_64")]
    {
        return (x86::pick())(x, q);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        qrow_i8_with_sum_scalar(x, q)
    }
}

/// Quantize one activation row `x[0..I]` into `q[0..I]` (int8), returning the
/// per-row scale `s` such that `x[i] ≈ q[i] * s`.
///
/// Mirrors `qrow_i8`: `s = amax/127` (floored at 1e-12), `q[i] = round(x[i]/s)`
/// with round-half-to-even (the default `lrintf` rounding mode).
#[inline]
pub fn qrow_i8(x: &[f32], q: &mut [i8]) -> f32 {
    qrow_i8_with_sum(x, q).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_dequant_roundtrip() {
        let x = [0.5f32, -1.25, 3.0, -0.001, 2.7, -3.0];
        let mut q = [0i8; 6];
        let s = qrow_i8(&x, &mut q);
        assert_eq!(q[2], 127);
        assert_eq!(q[5], -127);
        for (xi, qi) in x.iter().zip(q) {
            assert!((xi - qi as f32 * s).abs() <= s);
        }
    }

    #[test]
    fn all_zero_row() {
        let x = [0.0f32; 8];
        let mut q = [1i8; 8];
        let (s, sum) = qrow_i8_with_sum(&x, &mut q);
        assert_eq!(s, 1e-12);
        assert_eq!(sum, 0);
        assert!(q.iter().all(|&v| v == 0));
    }

    #[test]
    fn ties_to_even() {
        let mut x = [0.0f32; 4];
        x[0] = 127.0;
        x[1] = 1.5;
        x[2] = 2.5;
        x[3] = -1.5;
        let mut q = [0i8; 4];
        let (s, sum) = qrow_i8_with_sum(&x, &mut q);
        assert_eq!(s, 1.0);
        assert_eq!(q[1], 2);
        assert_eq!(q[2], 2);
        assert_eq!(q[3], -2);
        assert_eq!(sum, 127 + 2 + 2 - 2);
    }

    #[test]
    fn avx2_qrow_i8_matches_scalar_bit_exact() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 24, 31, 32, 33, 64, 127, 256, 5120] {
            let x: Vec<f32> = (0..n)
                .map(|i| {
                    let v = ((i * 37) % 255) as f32 - 127.0;
                    if i % 11 == 0 {
                        v * 0.5
                    } else {
                        v * 0.03125
                    }
                })
                .collect();
            let mut q_ref = vec![0i8; n];
            let mut q_got = vec![0i8; n];
            let (s_ref, sum_ref) = qrow_i8_with_sum_scalar(&x, &mut q_ref);
            let (s_got, sum_got) = qrow_i8_with_sum(&x, &mut q_got);
            assert_eq!(s_ref.to_bits(), s_got.to_bits(), "n={n} scale");
            assert_eq!(sum_ref, sum_got, "n={n} sum");
            assert_eq!(q_ref, q_got, "n={n} quantized bytes");
        }
    }

    #[test]
    fn qrow_i8_handles_nan_and_inf_like_scalar() {
        let x = [1.0f32, f32::NAN, -2.0, 0.5, f32::NEG_INFINITY, 0.0, 3.0, 4.0, -1.0];
        let mut q_ref = [0i8; 9];
        let mut q_got = [0i8; 9];
        let (s_ref, sum_ref) = qrow_i8_with_sum_scalar(&x, &mut q_ref);
        let (s_got, sum_got) = qrow_i8_with_sum(&x, &mut q_got);
        assert_eq!(s_ref.to_bits(), s_got.to_bits());
        assert_eq!(sum_ref, sum_got);
        assert_eq!(q_ref, q_got);

        let x_nan = [f32::NAN; 16];
        let mut qr = [0i8; 16];
        let mut qg = [0i8; 16];
        let (sr, sumr) = qrow_i8_with_sum_scalar(&x_nan, &mut qr);
        let (sg, sumg) = qrow_i8_with_sum(&x_nan, &mut qg);
        assert_eq!(sr.to_bits(), sg.to_bits());
        assert_eq!(sumr, sumg);
        assert_eq!(qr, qg);
    }
}
