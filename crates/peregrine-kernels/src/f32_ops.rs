//! Vectorized f32, f16 (F16C), and Q8_0 KV-cache kernels plus `rmsnorm`,
//! `silu_mul`, and `softmax` for `peregrine-kernels`.
//!
//! Exists so `#![forbid(unsafe_code)]` crates (notably `peregrine-model`) can
//! call runtime-dispatched AVX2+FMA+F16C and AVX-VNNI kernels cleanly behind
//! safe slice APIs.
//!
//! Dispatch follows the repository's `rust-lang/rust#116573` rule: feature
//! detection runs **once** into a `OnceLock<Dispatch>` table of function
//! pointers targeting `#[inline(never)]` wrappers. x86_64 uses AVX2+FMA+F16C
//! (and reuses `idot::dot_i8i8` AVX-VNNI `vpdpbusd` for Q8×Q8); **no**
//! `vpdpbssd` and **no** AVX-512.
//!
//! Accuracy notes (measured on x86_64 AVX2+FMA+F16C vs scalar `libm`):
//! - `dot_f16_f32` / `axpy_f16_f32`: IEEE-754 binary16 conversion via
//!   `vcvtph2ps` is bit-exact with [`f16_to_f32_scalar`] on normals, subnormals,
//!   ±0.0, and ±inf. FMA + tree reduction differs from sequential scalar F32
//!   only by rounding order (typically <= a few ULP for well-conditioned dots).
//! - `dot_q8_i8_f32` / `axpy_q8_i8_f32`: exact `i8 -> i32 -> f32` widening via
//!   `vpmovsxbd` + `vcvtdq2ps`; `dot_q8_i8_i8` delegates to `idot::dot_i8i8`
//!   and is bit-identical to [`dot_q8_i8_i8_scalar`].
//! - `rmsnorm_f32` / `rmsnorm_inplace_f32`: accumulates sum-of-squares in `f64`
//!   via 4-lane `__m256d` FMA; max error vs sequential scalar `f64` oracle is
//!   documented and asserted in the unit tests (typically `<= 1` ULP).
//! - `silu_mul_f32` / `softmax_f32`: vectorized `expf` uses Cody-Waite range
//!   reduction + Cephes degree-6 minimax polynomial + split `2^k` scaling so
//!   normal, subnormal, underflow (`0.0`), overflow (`+inf`), `±inf`, and `NaN`
//!   all behave smoothly with no premature overflow on `x ∈ [88.37, 88.72]`.
//!   Exact measured max-ULP bounds vs scalar `f32::exp` are asserted in tests
//!   (and kept <= 4 ULP across normal inputs; see `exp_ulp_and_edge_cases`).

use crate::idot::dot_i8i8;

/// Exact IEEE-754 binary16 → f32 conversion (matches
/// `peregrine_core::dtype::f16_to_f32`, including subnormals, ±0.0, ±inf, NaN).
#[inline]
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign: u32 = ((h & 0x8000) as u32) << 16;
    let mut exp: u32 = ((h >> 10) & 0x1F) as u32;
    let mut man: u32 = (h & 0x3FF) as u32;
    let u: u32 = if exp == 0 {
        if man == 0 {
            sign
        } else {
            exp = 127 - 15 + 1;
            while man & 0x400 == 0 {
                man <<= 1;
                exp -= 1;
            }
            man &= 0x3FF;
            sign | (exp << 23) | (man << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(u)
}

#[inline]
fn assert_byte_len<T>(len: usize, label: &str) {
    assert!(
        len.checked_mul(std::mem::size_of::<T>()).is_some(),
        "{label} byte length overflow"
    );
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
// ---------------------------------------------------------------------------

/// Scalar reference for [`dot_f16_f32`].
#[inline]
pub fn dot_f16_f32_scalar(k_f16_bits: &[u16], q: &[f32]) -> f32 {
    assert_eq!(k_f16_bits.len(), q.len());
    let mut acc = 0.0f32;
    for (&kb, &qv) in k_f16_bits.iter().zip(q) {
        acc += f16_to_f32_scalar(kb) * qv;
    }
    acc
}

/// Scalar reference for [`axpy_f16_f32`]: `out[i] += w * f16(v_f16_bits[i])`.
#[inline]
pub fn axpy_f16_f32_scalar(w: f32, v_f16_bits: &[u16], out: &mut [f32]) {
    assert_eq!(v_f16_bits.len(), out.len());
    for (o, &vb) in out.iter_mut().zip(v_f16_bits) {
        *o += w * f16_to_f32_scalar(vb);
    }
}

/// Scalar reference for [`dot_f32_f32`].
#[inline]
pub fn dot_f32_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (&av, &bv) in a.iter().zip(b) {
        acc += av * bv;
    }
    acc
}

/// Scalar reference for [`axpy_f32_f32`]: `out[i] += w * v[i]`.
#[inline]
pub fn axpy_f32_f32_scalar(w: f32, v: &[f32], out: &mut [f32]) {
    assert_eq!(v.len(), out.len());
    for (o, &vv) in out.iter_mut().zip(v) {
        *o += w * vv;
    }
}

/// Scalar reference for [`dot_q8_i8_f32`]: `(Σ k_q[i] * q[i]) * k_scale`.
#[inline]
pub fn dot_q8_i8_f32_scalar(k_q: &[i8], k_scale: f32, q: &[f32]) -> f32 {
    assert_eq!(k_q.len(), q.len());
    let mut acc = 0.0f32;
    for (&kv, &qv) in k_q.iter().zip(q) {
        acc += kv as f32 * qv;
    }
    acc * k_scale
}

/// Scalar reference for [`axpy_q8_i8_f32`]: `out[i] += (w * v_scale) * v_q[i]`.
#[inline]
pub fn axpy_q8_i8_f32_scalar(w: f32, v_q: &[i8], v_scale: f32, out: &mut [f32]) {
    assert_eq!(v_q.len(), out.len());
    let ws = w * v_scale;
    for (o, &vv) in out.iter_mut().zip(v_q) {
        *o += ws * vv as f32;
    }
}

/// Scalar reference for [`dot_q8_i8_i8`]: `dot_i8i8(k_q, q_q) * k_scale * q_scale`.
#[inline]
pub fn dot_q8_i8_i8_scalar(k_q: &[i8], k_scale: f32, q_q: &[i8], q_scale: f32) -> f32 {
    assert_eq!(k_q.len(), q_q.len());
    crate::idot::dot_i8i8_scalar(k_q, q_q, k_q.len()) as f32 * k_scale * q_scale
}

/// Scalar reference for [`rmsnorm_f32`] (sequential `f64` sum-of-squares,
/// matching `peregrine_model::math::rmsnorm`).
#[inline]
pub fn rmsnorm_f32_scalar(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    if d == 0 || weight.len() < d || out.len() < d {
        return;
    }
    let mut ms = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ms += vf * vf;
    }
    let r = 1.0f32 / ((ms / d as f64) as f32 + eps).sqrt();
    for ((dst, &xi), &wi) in out[..d].iter_mut().zip(x).zip(&weight[..d]) {
        *dst = xi * r * wi;
    }
}

/// Scalar reference for [`rmsnorm_inplace_f32`].
#[inline]
pub fn rmsnorm_inplace_f32_scalar(x: &mut [f32], weight: &[f32], eps: f32) {
    let d = x.len();
    if d == 0 || weight.len() < d {
        return;
    }
    let mut ms = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        ms += vf * vf;
    }
    let r = 1.0f32 / ((ms / d as f64) as f32 + eps).sqrt();
    for (xi, &wi) in x.iter_mut().zip(&weight[..d]) {
        *xi = *xi * r * wi;
    }
}

/// Scalar reference for [`silu_mul_f32`].
///
/// Matches HF / `peregrine_model::mlp`: when `limit` is `Some(lim)` with
/// `lim > 0.0`, `gate` is upper-clamped (`g.min(lim)`) and `up` is
/// symmetrically clamped (`u.clamp(-lim, lim)`).
#[inline]
pub fn silu_mul_f32_scalar(gate: &[f32], up: &[f32], out: &mut [f32], limit: Option<f32>) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    let clamp_lim = limit.filter(|&l| l > 0.0);
    for i in 0..n {
        let (g, u) = match clamp_lim {
            Some(lim) => (gate[i].min(lim), up[i].clamp(-lim, lim)),
            None => (gate[i], up[i]),
        };
        let silu = g / (1.0 + (-g).exp());
        out[i] = silu * u;
    }
}

/// Scalar reference for [`softmax_f32`] (matches
/// `peregrine_model::math::softmax`, with uniform fallback on degenerate rows).
#[inline]
pub fn softmax_f32_scalar(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        x.fill(1.0 / x.len() as f32);
        return;
    }
    let mut s = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    if !s.is_finite() || s <= 0.0 {
        x.fill(1.0 / x.len() as f32);
        return;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA + F16C kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::f16_to_f32_scalar;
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

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_pd(v: __m256d) -> f64 {
        let lo = _mm256_castpd256_pd128(v);
        let hi = _mm256_extractf128_pd::<1>(v);
        let s = _mm_add_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(s, s);
        _mm_cvtsd_f64(_mm_add_sd(s, hi64))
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

    /// Vectorized `exp(x)` using Cody-Waite range reduction, Cephes degree-6
    /// minimax polynomial, and split `2^k = 2^k1 * 2^k2` scaling.
    ///
    /// Handles subnormals (`[-103.97, -87.34]`), underflow (`-> 0.0`), overflow
    /// (`-> +inf`, without premature overflow on `(88.37, 88.72]`), `±inf`, and
    /// `NaN` propagation without branches.
    ///
    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_ps_avx2_fma(x: __m256) -> __m256 {
        let lo = _mm256_set1_ps(-105.0f32);
        let hi = _mm256_set1_ps(89.0f32);
        // Operand order preserves NaN propagation on x86 `maxps`/`minps`.
        let tc = _mm256_min_ps(hi, _mm256_max_ps(lo, x));

        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm256_set1_ps(f32::from_bits(0x3f31_7200)); // 0.693145751953125 (exact 8 zero LSBs)
        let ln2_lo = _mm256_set1_ps(f32::from_bits(0x35bf_be8e)); // ln(2) - ln2_hi

        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(tc, log2e),
        );
        let neg_k = _mm256_sub_ps(_mm256_setzero_ps(), k);
        let r = _mm256_fmadd_ps(neg_k, ln2_lo, _mm256_fmadd_ps(neg_k, ln2_hi, tc));

        // Cephes expf minimax polynomial on [-ln(2)/2, ln(2)/2].
        let c0 = _mm256_set1_ps(1.987_569_2e-4);
        let c1 = _mm256_set1_ps(1.398_199_9e-3);
        let c2 = _mm256_set1_ps(8.333_452e-3);
        let c3 = _mm256_set1_ps(4.166_579_6e-2);
        let c4 = _mm256_set1_ps(1.666_666_5e-1);
        let c5 = _mm256_set1_ps(5.000_000_1e-1);
        let one = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c0, r, c1);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c5);
        let r2 = _mm256_mul_ps(r, r);
        let y = _mm256_add_ps(_mm256_fmadd_ps(p, r2, r), one);

        // Split 2^k = 2^k1 * 2^k2 so k = 128 and k in [-151, -127] never wrap exponent bits.
        let ki = _mm256_cvtps_epi32(k);
        let k1 = _mm256_srai_epi32::<1>(ki);
        let k2 = _mm256_sub_epi32(ki, k1);
        let bias = _mm256_set1_epi32(127);
        let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k1, bias)));
        let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k2, bias)));
        _mm256_mul_ps(_mm256_mul_ps(y, s1), s2)
    }

    /// # Safety
    /// CPU must support AVX2, FMA, and F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_f16_f32_f16c(k_f16_bits: &[u16], q: &[f32]) -> f32 {
        let n = k_f16_bits.len();
        let kp = k_f16_bits.as_ptr();
        let qp = q.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i + 8) as *const __m128i));
            let k2 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i + 16) as *const __m128i));
            let k3 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i + 24) as *const __m128i));
            a0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp.add(i)), a0);
            a1 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qp.add(i + 8)), a1);
            a2 = _mm256_fmadd_ps(k2, _mm256_loadu_ps(qp.add(i + 16)), a2);
            a3 = _mm256_fmadd_ps(k3, _mm256_loadu_ps(qp.add(i + 24)), a3);
            i += 32;
        }
        while i + 8 <= n {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
            a0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp.add(i)), a0);
            i += 8;
        }
        let mut acc = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while i < n {
            acc += f16_to_f32_scalar(*kp.add(i)) * *qp.add(i);
            i += 1;
        }
        acc
    }

    /// # Safety
    /// CPU must support AVX2, FMA, and F16C.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn axpy_f16_f32_f16c(w: f32, v_f16_bits: &[u16], out: &mut [f32]) {
        let n = v_f16_bits.len();
        let vp = v_f16_bits.as_ptr();
        let op = out.as_mut_ptr();
        let wv = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i + 8) as *const __m128i));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i + 16) as *const __m128i));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i + 24) as *const __m128i));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wv, v0, _mm256_loadu_ps(op.add(i))));
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_fmadd_ps(wv, v1, _mm256_loadu_ps(op.add(i + 8))),
            );
            _mm256_storeu_ps(
                op.add(i + 16),
                _mm256_fmadd_ps(wv, v2, _mm256_loadu_ps(op.add(i + 16))),
            );
            _mm256_storeu_ps(
                op.add(i + 24),
                _mm256_fmadd_ps(wv, v3, _mm256_loadu_ps(op.add(i + 24))),
            );
            i += 32;
        }
        while i + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wv, v0, _mm256_loadu_ps(op.add(i))));
            i += 8;
        }
        while i < n {
            *op.add(i) += w * f16_to_f32_scalar(*vp.add(i));
            i += 1;
        }
    }

    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
            a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 16)),
                _mm256_loadu_ps(bp.add(i + 16)),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 24)),
                _mm256_loadu_ps(bp.add(i + 24)),
                a3,
            );
            i += 32;
        }
        while i + 8 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
            i += 8;
        }
        let mut acc = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while i < n {
            acc += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        acc
    }

    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f32_f32_avx2_fma(w: f32, v: &[f32], out: &mut [f32]) {
        let n = v.len();
        let vp = v.as_ptr();
        let op = out.as_mut_ptr();
        let wv = _mm256_set1_ps(w);
        let mut i = 0usize;
        while i + 32 <= n {
            _mm256_storeu_ps(
                op.add(i),
                _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(op.add(i))),
            );
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_fmadd_ps(
                    wv,
                    _mm256_loadu_ps(vp.add(i + 8)),
                    _mm256_loadu_ps(op.add(i + 8)),
                ),
            );
            _mm256_storeu_ps(
                op.add(i + 16),
                _mm256_fmadd_ps(
                    wv,
                    _mm256_loadu_ps(vp.add(i + 16)),
                    _mm256_loadu_ps(op.add(i + 16)),
                ),
            );
            _mm256_storeu_ps(
                op.add(i + 24),
                _mm256_fmadd_ps(
                    wv,
                    _mm256_loadu_ps(vp.add(i + 24)),
                    _mm256_loadu_ps(op.add(i + 24)),
                ),
            );
            i += 32;
        }
        while i + 8 <= n {
            _mm256_storeu_ps(
                op.add(i),
                _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(i)), _mm256_loadu_ps(op.add(i))),
            );
            i += 8;
        }
        while i < n {
            *op.add(i) += w * *vp.add(i);
            i += 1;
        }
    }

    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q8_i8_f32_avx2_fma(k_q: &[i8], k_scale: f32, q: &[f32]) -> f32 {
        let n = k_q.len();
        let kp = k_q.as_ptr();
        let qp = q.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            let k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                kp.add(i) as *const __m128i
            )));
            let k1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                kp.add(i + 8) as *const __m128i
            )));
            let k2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                kp.add(i + 16) as *const __m128i
            )));
            let k3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                kp.add(i + 24) as *const __m128i
            )));
            a0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp.add(i)), a0);
            a1 = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qp.add(i + 8)), a1);
            a2 = _mm256_fmadd_ps(k2, _mm256_loadu_ps(qp.add(i + 16)), a2);
            a3 = _mm256_fmadd_ps(k3, _mm256_loadu_ps(qp.add(i + 24)), a3);
            i += 32;
        }
        while i + 8 <= n {
            let k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                kp.add(i) as *const __m128i
            )));
            a0 = _mm256_fmadd_ps(k0, _mm256_loadu_ps(qp.add(i)), a0);
            i += 8;
        }
        let mut acc = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while i < n {
            acc += *kp.add(i) as f32 * *qp.add(i);
            i += 1;
        }
        acc * k_scale
    }

    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_q8_i8_f32_avx2_fma(
        w: f32,
        v_q: &[i8],
        v_scale: f32,
        out: &mut [f32],
    ) {
        let n = v_q.len();
        let vp = v_q.as_ptr();
        let op = out.as_mut_ptr();
        let ws = w * v_scale;
        let wsv = _mm256_set1_ps(ws);
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                vp.add(i) as *const __m128i
            )));
            let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                vp.add(i + 8) as *const __m128i
            )));
            let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                vp.add(i + 16) as *const __m128i
            )));
            let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                vp.add(i + 24) as *const __m128i
            )));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wsv, v0, _mm256_loadu_ps(op.add(i))));
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_fmadd_ps(wsv, v1, _mm256_loadu_ps(op.add(i + 8))),
            );
            _mm256_storeu_ps(
                op.add(i + 16),
                _mm256_fmadd_ps(wsv, v2, _mm256_loadu_ps(op.add(i + 16))),
            );
            _mm256_storeu_ps(
                op.add(i + 24),
                _mm256_fmadd_ps(wsv, v3, _mm256_loadu_ps(op.add(i + 24))),
            );
            i += 32;
        }
        while i + 8 <= n {
            let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                vp.add(i) as *const __m128i
            )));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wsv, v0, _mm256_loadu_ps(op.add(i))));
            i += 8;
        }
        while i < n {
            *op.add(i) += ws * *vp.add(i) as f32;
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rms_inv_f64_avx2_fma(x: &[f32], eps: f32) -> f32 {
        let d = x.len();
        let xp = x.as_ptr();
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut s2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= d {
            let d0 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
            let d1 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i + 4)));
            let d2 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i + 8)));
            let d3 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i + 12)));
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            s1 = _mm256_fmadd_pd(d1, d1, s1);
            s2 = _mm256_fmadd_pd(d2, d2, s2);
            s3 = _mm256_fmadd_pd(d3, d3, s3);
            i += 16;
        }
        while i + 4 <= d {
            let d0 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            i += 4;
        }
        let mut ms = hsum_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
        while i < d {
            let vf = *xp.add(i) as f64;
            ms += vf * vf;
            i += 1;
        }
        1.0f32 / ((ms / d as f64) as f32 + eps).sqrt()
    }

    /// # Safety
    /// CPU must support AVX2 and FMA. Caller ensures `d > 0`, `weight.len() >= d`, `out.len() >= d`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn rmsnorm_f32_avx2_fma(
        x: &[f32],
        weight: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let d = x.len();
        let r = rms_inv_f64_avx2_fma(x, eps);
        let rv = _mm256_set1_ps(r);
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= d {
            let o0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), rv), _mm256_loadu_ps(wp.add(i)));
            let o1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), rv), _mm256_loadu_ps(wp.add(i + 8)));
            let o2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 16)), rv), _mm256_loadu_ps(wp.add(i + 16)));
            let o3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 24)), rv), _mm256_loadu_ps(wp.add(i + 24)));
            _mm256_storeu_ps(op.add(i), o0);
            _mm256_storeu_ps(op.add(i + 8), o1);
            _mm256_storeu_ps(op.add(i + 16), o2);
            _mm256_storeu_ps(op.add(i + 24), o3);
            i += 32;
        }
        while i + 8 <= d {
            let o0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), rv), _mm256_loadu_ps(wp.add(i)));
            _mm256_storeu_ps(op.add(i), o0);
            i += 8;
        }
        while i < d {
            *op.add(i) = *xp.add(i) * r * *wp.add(i);
            i += 1;
        }
    }

    /// # Safety
    /// CPU must support AVX2 and FMA. Caller ensures `d > 0`, `weight.len() >= d`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn rmsnorm_inplace_f32_avx2_fma(x: &mut [f32], weight: &[f32], eps: f32) {
        let d = x.len();
        let r = rms_inv_f64_avx2_fma(x, eps);
        let rv = _mm256_set1_ps(r);
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        let mut i = 0usize;
        while i + 32 <= d {
            let o0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), rv), _mm256_loadu_ps(wp.add(i)));
            let o1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), rv), _mm256_loadu_ps(wp.add(i + 8)));
            let o2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 16)), rv), _mm256_loadu_ps(wp.add(i + 16)));
            let o3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 24)), rv), _mm256_loadu_ps(wp.add(i + 24)));
            _mm256_storeu_ps(xp.add(i), o0);
            _mm256_storeu_ps(xp.add(i + 8), o1);
            _mm256_storeu_ps(xp.add(i + 16), o2);
            _mm256_storeu_ps(xp.add(i + 24), o3);
            i += 32;
        }
        while i + 8 <= d {
            let o0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), rv), _mm256_loadu_ps(wp.add(i)));
            _mm256_storeu_ps(xp.add(i), o0);
            i += 8;
        }
        while i < d {
            *xp.add(i) = *xp.add(i) * r * *wp.add(i);
            i += 1;
        }
    }

    /// # Safety
    /// CPU must support AVX2 and FMA. Caller ensures `gate.len() == up.len() == out.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_mul_f32_avx2_fma(
        gate: &[f32],
        up: &[f32],
        out: &mut [f32],
        limit: Option<f32>,
    ) {
        let n = gate.len();
        let gp = gate.as_ptr();
        let up_p = up.as_ptr();
        let op = out.as_mut_ptr();
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let clamp_lim = limit.filter(|&l| l > 0.0);
        let mut i = 0usize;

        if let Some(lim) = clamp_lim {
            let lim_v = _mm256_set1_ps(lim);
            let neg_lim_v = _mm256_set1_ps(-lim);
            while i + 8 <= n {
                // `min(g, lim)` keeps `lim` on NaN (matches Rust `f32::min`).
                let g = _mm256_min_ps(_mm256_loadu_ps(gp.add(i)), lim_v);
                // `min(lim, max(-lim, u))` preserves NaN (matches Rust `f32::clamp`).
                let u = _mm256_min_ps(lim_v, _mm256_max_ps(neg_lim_v, _mm256_loadu_ps(up_p.add(i))));
                let e = exp_ps_avx2_fma(_mm256_sub_ps(zero, g));
                let silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(silu, u));
                i += 8;
            }
            while i < n {
                let g = (*gp.add(i)).min(lim);
                let u = (*up_p.add(i)).clamp(-lim, lim);
                let silu = g / (1.0 + (-g).exp());
                *op.add(i) = silu * u;
                i += 1;
            }
        } else {
            while i + 16 <= n {
                let g0 = _mm256_loadu_ps(gp.add(i));
                let g1 = _mm256_loadu_ps(gp.add(i + 8));
                let u0 = _mm256_loadu_ps(up_p.add(i));
                let u1 = _mm256_loadu_ps(up_p.add(i + 8));
                let e0 = exp_ps_avx2_fma(_mm256_sub_ps(zero, g0));
                let e1 = exp_ps_avx2_fma(_mm256_sub_ps(zero, g1));
                let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
                let s1 = _mm256_div_ps(g1, _mm256_add_ps(one, e1));
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(s0, u0));
                _mm256_storeu_ps(op.add(i + 8), _mm256_mul_ps(s1, u1));
                i += 16;
            }
            while i + 8 <= n {
                let g0 = _mm256_loadu_ps(gp.add(i));
                let u0 = _mm256_loadu_ps(up_p.add(i));
                let e0 = exp_ps_avx2_fma(_mm256_sub_ps(zero, g0));
                let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
                _mm256_storeu_ps(op.add(i), _mm256_mul_ps(s0, u0));
                i += 8;
            }
            while i < n {
                let g = *gp.add(i);
                let silu = g / (1.0 + (-g).exp());
                *op.add(i) = silu * *up_p.add(i);
                i += 1;
            }
        }
    }

    /// # Safety
    /// CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softmax_f32_avx2_fma(x: &mut [f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        let xp = x.as_mut_ptr();

        // Pass 1: NaN-ignoring max (operand order keeps accumulator on NaN).
        let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut m1 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 16 <= n {
            m0 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i)), m0);
            m1 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i + 8)), m1);
            i += 16;
        }
        while i + 8 <= n {
            m0 = _mm256_max_ps(_mm256_loadu_ps(xp.add(i)), m0);
            i += 8;
        }
        let mut m = hmax_ps(_mm256_max_ps(m0, m1));
        while i < n {
            m = m.max(*xp.add(i));
            i += 1;
        }
        if !m.is_finite() {
            x.fill(1.0 / n as f32);
            return;
        }

        // Pass 2: exp(x - m) and sum.
        let mv = _mm256_set1_ps(m);
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= n {
            let e0 = exp_ps_avx2_fma(_mm256_sub_ps(_mm256_loadu_ps(xp.add(j)), mv));
            let e1 = exp_ps_avx2_fma(_mm256_sub_ps(_mm256_loadu_ps(xp.add(j + 8)), mv));
            _mm256_storeu_ps(xp.add(j), e0);
            _mm256_storeu_ps(xp.add(j + 8), e1);
            s0 = _mm256_add_ps(s0, e0);
            s1 = _mm256_add_ps(s1, e1);
            j += 16;
        }
        while j + 8 <= n {
            let e0 = exp_ps_avx2_fma(_mm256_sub_ps(_mm256_loadu_ps(xp.add(j)), mv));
            _mm256_storeu_ps(xp.add(j), e0);
            s0 = _mm256_add_ps(s0, e0);
            j += 8;
        }
        let mut s = hsum_ps(_mm256_add_ps(s0, s1));
        while j < n {
            let e = (*xp.add(j) - m).exp();
            *xp.add(j) = e;
            s += e;
            j += 1;
        }
        if !s.is_finite() || s <= 0.0 {
            x.fill(1.0 / n as f32);
            return;
        }

        // Pass 3: normalize (multiply by reciprocal when normal, else exact divide).
        let inv = 1.0f32 / s;
        if inv.is_finite() && inv > 0.0 {
            let inv_v = _mm256_set1_ps(inv);
            let mut k = 0usize;
            while k + 32 <= n {
                _mm256_storeu_ps(xp.add(k), _mm256_mul_ps(_mm256_loadu_ps(xp.add(k)), inv_v));
                _mm256_storeu_ps(
                    xp.add(k + 8),
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(k + 8)), inv_v),
                );
                _mm256_storeu_ps(
                    xp.add(k + 16),
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(k + 16)), inv_v),
                );
                _mm256_storeu_ps(
                    xp.add(k + 24),
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(k + 24)), inv_v),
                );
                k += 32;
            }
            while k + 8 <= n {
                _mm256_storeu_ps(xp.add(k), _mm256_mul_ps(_mm256_loadu_ps(xp.add(k)), inv_v));
                k += 8;
            }
            while k < n {
                *xp.add(k) *= inv;
                k += 1;
            }
        } else {
            for v in x.iter_mut() {
                *v /= s;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_dispatch {
    use super::*;
    use std::sync::OnceLock;

    pub(super) struct Dispatch {
        pub(super) dot_f16_f32: fn(&[u16], &[f32]) -> f32,
        pub(super) axpy_f16_f32: fn(f32, &[u16], &mut [f32]),
        pub(super) dot_f32_f32: fn(&[f32], &[f32]) -> f32,
        pub(super) axpy_f32_f32: fn(f32, &[f32], &mut [f32]),
        pub(super) dot_q8_i8_f32: fn(&[i8], f32, &[f32]) -> f32,
        pub(super) axpy_q8_i8_f32: fn(f32, &[i8], f32, &mut [f32]),
        pub(super) rmsnorm_f32: fn(&[f32], &[f32], f32, &mut [f32]),
        pub(super) rmsnorm_inplace_f32: fn(&mut [f32], &[f32], f32),
        pub(super) silu_mul_f32: fn(&[f32], &[f32], &mut [f32], Option<f32>),
        pub(super) softmax_f32: fn(&mut [f32]),
    }

    #[inline(never)]
    fn dot_f16_f32_f16c_w(k: &[u16], q: &[f32]) -> f32 {
        unsafe { x86::dot_f16_f32_f16c(k, q) }
    }
    #[inline(never)]
    fn dot_f16_f32_scalar_w(k: &[u16], q: &[f32]) -> f32 {
        dot_f16_f32_scalar(k, q)
    }

    #[inline(never)]
    fn axpy_f16_f32_f16c_w(w: f32, v: &[u16], out: &mut [f32]) {
        unsafe { x86::axpy_f16_f32_f16c(w, v, out) }
    }
    #[inline(never)]
    fn axpy_f16_f32_scalar_w(w: f32, v: &[u16], out: &mut [f32]) {
        axpy_f16_f32_scalar(w, v, out)
    }

    #[inline(never)]
    fn dot_f32_f32_fma_w(a: &[f32], b: &[f32]) -> f32 {
        unsafe { x86::dot_f32_f32_avx2_fma(a, b) }
    }
    #[inline(never)]
    fn dot_f32_f32_scalar_w(a: &[f32], b: &[f32]) -> f32 {
        dot_f32_f32_scalar(a, b)
    }

    #[inline(never)]
    fn axpy_f32_f32_fma_w(w: f32, v: &[f32], out: &mut [f32]) {
        unsafe { x86::axpy_f32_f32_avx2_fma(w, v, out) }
    }
    #[inline(never)]
    fn axpy_f32_f32_scalar_w(w: f32, v: &[f32], out: &mut [f32]) {
        axpy_f32_f32_scalar(w, v, out)
    }

    #[inline(never)]
    fn dot_q8_i8_f32_fma_w(k_q: &[i8], k_scale: f32, q: &[f32]) -> f32 {
        unsafe { x86::dot_q8_i8_f32_avx2_fma(k_q, k_scale, q) }
    }
    #[inline(never)]
    fn dot_q8_i8_f32_scalar_w(k_q: &[i8], k_scale: f32, q: &[f32]) -> f32 {
        dot_q8_i8_f32_scalar(k_q, k_scale, q)
    }

    #[inline(never)]
    fn axpy_q8_i8_f32_fma_w(w: f32, v_q: &[i8], v_scale: f32, out: &mut [f32]) {
        unsafe { x86::axpy_q8_i8_f32_avx2_fma(w, v_q, v_scale, out) }
    }
    #[inline(never)]
    fn axpy_q8_i8_f32_scalar_w(w: f32, v_q: &[i8], v_scale: f32, out: &mut [f32]) {
        axpy_q8_i8_f32_scalar(w, v_q, v_scale, out)
    }

    #[inline(never)]
    fn rmsnorm_f32_fma_w(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        unsafe { x86::rmsnorm_f32_avx2_fma(x, w, eps, out) }
    }
    #[inline(never)]
    fn rmsnorm_f32_scalar_w(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        rmsnorm_f32_scalar(x, w, eps, out)
    }

    #[inline(never)]
    fn rmsnorm_inplace_f32_fma_w(x: &mut [f32], w: &[f32], eps: f32) {
        unsafe { x86::rmsnorm_inplace_f32_avx2_fma(x, w, eps) }
    }
    #[inline(never)]
    fn rmsnorm_inplace_f32_scalar_w(x: &mut [f32], w: &[f32], eps: f32) {
        rmsnorm_inplace_f32_scalar(x, w, eps)
    }

    #[inline(never)]
    fn silu_mul_f32_fma_w(gate: &[f32], up: &[f32], out: &mut [f32], limit: Option<f32>) {
        unsafe { x86::silu_mul_f32_avx2_fma(gate, up, out, limit) }
    }
    #[inline(never)]
    fn silu_mul_f32_scalar_w(gate: &[f32], up: &[f32], out: &mut [f32], limit: Option<f32>) {
        silu_mul_f32_scalar(gate, up, out, limit)
    }

    #[inline(never)]
    fn softmax_f32_fma_w(x: &mut [f32]) {
        unsafe { x86::softmax_f32_avx2_fma(x) }
    }
    #[inline(never)]
    fn softmax_f32_scalar_w(x: &mut [f32]) {
        softmax_f32_scalar(x)
    }

    #[inline]
    pub(super) fn table() -> &'static Dispatch {
        static TABLE: OnceLock<Dispatch> = OnceLock::new();
        TABLE.get_or_init(|| {
            let has_avx2 = std::is_x86_feature_detected!("avx2");
            let has_fma = has_avx2 && std::is_x86_feature_detected!("fma");
            let has_f16c = has_fma && std::is_x86_feature_detected!("f16c");
            Dispatch {
                dot_f16_f32: if has_f16c {
                    dot_f16_f32_f16c_w
                } else {
                    dot_f16_f32_scalar_w
                },
                axpy_f16_f32: if has_f16c {
                    axpy_f16_f32_f16c_w
                } else {
                    axpy_f16_f32_scalar_w
                },
                dot_f32_f32: if has_fma {
                    dot_f32_f32_fma_w
                } else {
                    dot_f32_f32_scalar_w
                },
                axpy_f32_f32: if has_fma {
                    axpy_f32_f32_fma_w
                } else {
                    axpy_f32_f32_scalar_w
                },
                dot_q8_i8_f32: if has_fma {
                    dot_q8_i8_f32_fma_w
                } else {
                    dot_q8_i8_f32_scalar_w
                },
                axpy_q8_i8_f32: if has_fma {
                    axpy_q8_i8_f32_fma_w
                } else {
                    axpy_q8_i8_f32_scalar_w
                },
                rmsnorm_f32: if has_fma {
                    rmsnorm_f32_fma_w
                } else {
                    rmsnorm_f32_scalar_w
                },
                rmsnorm_inplace_f32: if has_fma {
                    rmsnorm_inplace_f32_fma_w
                } else {
                    rmsnorm_inplace_f32_scalar_w
                },
                silu_mul_f32: if has_fma {
                    silu_mul_f32_fma_w
                } else {
                    silu_mul_f32_scalar_w
                },
                softmax_f32: if has_fma {
                    softmax_f32_fma_w
                } else {
                    softmax_f32_scalar_w
                },
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Public dispatched APIs
// ---------------------------------------------------------------------------

/// F16C+AVX2+FMA dot product of IEEE-754 binary16 bits `k_f16_bits` with `q`.
#[inline]
pub fn dot_f16_f32(k_f16_bits: &[u16], q: &[f32]) -> f32 {
    assert_eq!(k_f16_bits.len(), q.len());
    assert_byte_len::<u16>(k_f16_bits.len(), "dot_f16_f32 k");
    assert_byte_len::<f32>(q.len(), "dot_f16_f32 q");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_f16_f32)(k_f16_bits, q);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_f16_f32_scalar(k_f16_bits, q)
}

/// F16C+AVX2+FMA fused multiply-add: `out[i] += w * f16(v_f16_bits[i])`.
#[inline]
pub fn axpy_f16_f32(w: f32, v_f16_bits: &[u16], out: &mut [f32]) {
    assert_eq!(v_f16_bits.len(), out.len());
    assert_byte_len::<u16>(v_f16_bits.len(), "axpy_f16_f32 v");
    assert_byte_len::<f32>(out.len(), "axpy_f16_f32 out");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().axpy_f16_f32)(w, v_f16_bits, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    axpy_f16_f32_scalar(w, v_f16_bits, out)
}

/// AVX2+FMA dot product of two `f32` slices.
#[inline]
pub fn dot_f32_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert_byte_len::<f32>(a.len(), "dot_f32_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_f32_f32)(a, b);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_f32_f32_scalar(a, b)
}

/// AVX2+FMA fused multiply-add: `out[i] += w * v[i]`.
#[inline]
pub fn axpy_f32_f32(w: f32, v: &[f32], out: &mut [f32]) {
    assert_eq!(v.len(), out.len());
    assert_byte_len::<f32>(v.len(), "axpy_f32_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().axpy_f32_f32)(w, v, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    axpy_f32_f32_scalar(w, v, out)
}

/// AVX2+FMA Q8_0 key · f32 query dot product: `(Σ k_q[i] * q[i]) * k_scale`.
#[inline]
pub fn dot_q8_i8_f32(k_q: &[i8], k_scale: f32, q: &[f32]) -> f32 {
    assert_eq!(k_q.len(), q.len());
    assert_byte_len::<i8>(k_q.len(), "dot_q8_i8_f32 k_q");
    assert_byte_len::<f32>(q.len(), "dot_q8_i8_f32 q");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().dot_q8_i8_f32)(k_q, k_scale, q);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_q8_i8_f32_scalar(k_q, k_scale, q)
}

/// AVX2+FMA Q8_0 value accumulation: `out[i] += (w * v_scale) * v_q[i]`.
#[inline]
pub fn axpy_q8_i8_f32(w: f32, v_q: &[i8], v_scale: f32, out: &mut [f32]) {
    assert_eq!(v_q.len(), out.len());
    assert_byte_len::<i8>(v_q.len(), "axpy_q8_i8_f32 v_q");
    assert_byte_len::<f32>(out.len(), "axpy_q8_i8_f32 out");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().axpy_q8_i8_f32)(w, v_q, v_scale, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    axpy_q8_i8_f32_scalar(w, v_q, v_scale, out)
}

/// Q8_0 key · Q8_0 query dot product reusing [`crate::idot::dot_i8i8`]
/// (AVX-VNNI `vpdpbusd` bias-128 / AVX2 / NEON dotprod / scalar).
/// Bit-identical to [`dot_q8_i8_i8_scalar`].
#[inline]
pub fn dot_q8_i8_i8(k_q: &[i8], k_scale: f32, q_q: &[i8], q_scale: f32) -> f32 {
    assert_eq!(k_q.len(), q_q.len());
    dot_i8i8(k_q, q_q, k_q.len()) as f32 * k_scale * q_scale
}

/// AVX2+FMA RMSNorm with `f64` sum-of-squares accumulation:
/// `out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]`.
/// Leaves `out` untouched if `x.is_empty()`, `weight.len() < x.len()`, or
/// `out.len() < x.len()` (matching `peregrine_model::math::rmsnorm`).
#[inline]
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    if d == 0 || weight.len() < d || out.len() < d {
        return;
    }
    assert_byte_len::<f32>(d, "rmsnorm_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().rmsnorm_f32)(x, weight, eps, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    rmsnorm_f32_scalar(x, weight, eps, out)
}

/// In-place AVX2+FMA RMSNorm with `f64` sum-of-squares accumulation.
/// Leaves `x` untouched if `x.is_empty()` or `weight.len() < x.len()`.
#[inline]
pub fn rmsnorm_inplace_f32(x: &mut [f32], weight: &[f32], eps: f32) {
    let d = x.len();
    if d == 0 || weight.len() < d {
        return;
    }
    assert_byte_len::<f32>(d, "rmsnorm_inplace_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().rmsnorm_inplace_f32)(x, weight, eps);
    }
    #[cfg(not(target_arch = "x86_64"))]
    rmsnorm_inplace_f32_scalar(x, weight, eps)
}

/// Vectorized SwiGLU: `out[i] = silu(clamp_g(gate[i])) * clamp_u(up[i])`.
/// When `limit` is `Some(lim)` with `lim > 0.0`, `gate` is upper-clamped to
/// `<= lim` and `up` is clamped to `[-lim, lim]` (matching HF / `mlp.rs`).
#[inline]
pub fn silu_mul_f32(gate: &[f32], up: &[f32], out: &mut [f32], limit: Option<f32>) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    assert_byte_len::<f32>(n, "silu_mul_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().silu_mul_f32)(gate, up, out, limit);
    }
    #[cfg(not(target_arch = "x86_64"))]
    silu_mul_f32_scalar(gate, up, out, limit)
}

/// Vectorized in-place softmax with max subtraction and uniform fallback on
/// empty / all-`-inf` / `+inf` / `NaN` / non-finite-sum rows (matching
/// `peregrine_model::math::softmax`).
#[inline]
pub fn softmax_f32(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    assert_byte_len::<f32>(x.len(), "softmax_f32");
    #[cfg(target_arch = "x86_64")]
    {
        return (x86_dispatch::table().softmax_f32)(x);
    }
    #[cfg(not(target_arch = "x86_64"))]
    softmax_f32_scalar(x)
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
        fn f(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let x = v.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let man = x & 0x007F_FFFF;
        let exp = (((x >> 23) & 0xFF) as i32) - 112;
        if exp == 0xFF - 112 {
            return sign
                | 0x7C00
                | if man != 0 {
                    ((man >> 13) as u16).max(1)
                } else {
                    0
                };
        }
        if exp >= 0x1F {
            return sign | 0x7C00;
        }
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = man | 0x0080_0000;
            let shift = (14 - exp) as u32;
            let h = (m >> shift) as u16;
            let round = 1u32 << (shift - 1);
            let up = (m & round) != 0 && ((m & (round - 1)) != 0 || (h & 1) != 0);
            return sign | (h + u16::from(up));
        }
        let h = ((exp as u16) << 10) | ((man >> 13) as u16);
        let up = (man & 0x1000) != 0 && ((man & 0x0FFF) != 0 || (h & 1) != 0);
        sign | (h + u16::from(up))
    }

    fn ulp_diff(a: f32, b: f32) -> u32 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        if !a.is_finite() || !b.is_finite() {
            return u32::MAX;
        }
        let ordered = |v: f32| -> u32 {
            let bits = v.to_bits();
            if bits & 0x8000_0000 != 0 {
                0x8000_0000u32 - (bits & 0x7FFF_FFFF)
            } else {
                bits + 0x8000_0000u32
            }
        };
        ordered(a).abs_diff(ordered(b))
    }

    const LENS: [usize; 11] = [0, 1, 3, 7, 8, 9, 15, 16, 31, 32, 137];

    #[test]
    fn f16_and_f32_kv_kernels_match_scalar() {
        let mut rng = Lcg(0xabc1_2345);
        for &n in &LENS {
            let kf: Vec<f32> = (0..n).map(|_| rng.f(4.0)).collect();
            let kh: Vec<u16> = kf.iter().map(|&v| f32_to_f16_bits(v)).collect();
            let q: Vec<f32> = (0..n).map(|_| rng.f(4.0)).collect();
            let o0: Vec<f32> = (0..n).map(|_| rng.f(2.0)).collect();

            let d_ref = dot_f16_f32_scalar(&kh, &q);
            let d_got = dot_f16_f32(&kh, &q);
            assert!(
                (d_ref - d_got).abs() <= 1e-4 * (1.0 + d_ref.abs()),
                "dot_f16_f32 n={n} ref={d_ref} got={d_got}"
            );

            let mut oa = o0.clone();
            let mut ob = o0.clone();
            axpy_f16_f32_scalar(0.375, &kh, &mut oa);
            axpy_f16_f32(0.375, &kh, &mut ob);
            for i in 0..n {
                let scale = 1.0 + o0[i].abs() + (0.375 * f16_to_f32_scalar(kh[i])).abs();
                assert!(
                    (oa[i] - ob[i]).abs() <= 1e-6 * scale,
                    "axpy_f16_f32 n={n} i={i} ref={} got={}",
                    oa[i],
                    ob[i]
                );
                let want_fma = if i < (n & !7) {
                    0.375f32.mul_add(f16_to_f32_scalar(kh[i]), o0[i])
                } else {
                    o0[i] + 0.375 * f16_to_f32_scalar(kh[i])
                };
                assert!(
                    ulp_diff(want_fma, ob[i]) <= 1,
                    "axpy_f16_f32 fma n={n} i={i} want={want_fma} got={}",
                    ob[i]
                );
            }

            let df_ref = dot_f32_f32_scalar(&kf, &q);
            let df_got = dot_f32_f32(&kf, &q);
            assert!(
                (df_ref - df_got).abs() <= 1e-4 * (1.0 + df_ref.abs()),
                "dot_f32_f32 n={n} ref={df_ref} got={df_got}"
            );

            let mut fa = o0.clone();
            let mut fb = o0.clone();
            axpy_f32_f32_scalar(-0.625, &kf, &mut fa);
            axpy_f32_f32(-0.625, &kf, &mut fb);
            for i in 0..n {
                // FMA differs from unfused scalar by up to 0.5 ULP of the operands
                // (amplified in ULPs of the result under cancellation); compare
                // tightly against scalar AND verify exactness vs `mul_add`.
                let scale = 1.0 + o0[i].abs() + (-0.625 * kf[i]).abs();
                assert!(
                    (fa[i] - fb[i]).abs() <= 1e-6 * scale,
                    "axpy_f32_f32 n={n} i={i} ref={} got={}",
                    fa[i],
                    fb[i]
                );
                let want_fma = if i < (n & !7) {
                    (-0.625f32).mul_add(kf[i], o0[i])
                } else {
                    o0[i] + (-0.625) * kf[i]
                };
                assert_eq!(
                    want_fma.to_bits(),
                    fb[i].to_bits(),
                    "axpy_f32_f32 exact fma n={n} i={i}"
                );
            }
        }
    }

    #[test]
    fn f16_subnormals_zeros_and_inf_exact() {
        let mut bits = Vec::with_capacity(16);
        bits.extend_from_slice(&[
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest +subnormal
            0x8001, // smallest -subnormal
            0x03FF, // largest +subnormal
            0x0400, // smallest +normal
            0x3C00, // 1.0
            0x7BFF, // 65504.0
            0xFBFF, // -65504.0
            0x3555, // ~1/3
            0xBC00, // -1.0
            0x4000, // 2.0
            0xC000, // -2.0
            0x7C00, // +inf
            0xFC00, // -inf
            0x7E00, // qNaN
        ]);
        let ones = vec![1.0f32; bits.len()];
        let mut out_ref = vec![0.0f32; bits.len()];
        let mut out_got = vec![0.0f32; bits.len()];
        axpy_f16_f32_scalar(1.0, &bits, &mut out_ref);
        axpy_f16_f32(1.0, &bits, &mut out_got);
        for i in 0..bits.len() {
            if out_ref[i].is_nan() {
                assert!(out_got[i].is_nan(), "i={i} expected NaN");
            } else {
                assert_eq!(
                    out_ref[i].to_bits(),
                    out_got[i].to_bits(),
                    "bit-exact f16 decode i={i} bits={:#06x}",
                    bits[i]
                );
            }
        }
        // Finite subset dot matches scalar exactly.
        let d_ref = dot_f16_f32_scalar(&bits[..13], &ones[..13]);
        let d_got = dot_f16_f32(&bits[..13], &ones[..13]);
        assert!((d_ref - d_got).abs() <= 1e-4 * (1.0 + d_ref.abs()));
    }

    #[test]
    fn q8_kv_kernels_match_scalar() {
        let mut rng = Lcg(0x7711_2233);
        for &n in &LENS {
            let kq: Vec<i8> = (0..n).map(|_| ((rng.next() >> 33) as i32 % 256 - 128) as i8).collect();
            let qq: Vec<i8> = (0..n).map(|_| ((rng.next() >> 33) as i32 % 256 - 128) as i8).collect();
            let q: Vec<f32> = (0..n).map(|_| rng.f(2.0)).collect();
            let o0: Vec<f32> = (0..n).map(|_| rng.f(2.0)).collect();
            let ks = 0.03125f32;
            let qs = 0.015625f32;

            let df_ref = dot_q8_i8_f32_scalar(&kq, ks, &q);
            let df_got = dot_q8_i8_f32(&kq, ks, &q);
            assert!(
                (df_ref - df_got).abs() <= 1e-4 * (1.0 + df_ref.abs()),
                "dot_q8_i8_f32 n={n} ref={df_ref} got={df_got}"
            );

            let mut oa = o0.clone();
            let mut ob = o0;
            axpy_q8_i8_f32_scalar(0.25, &kq, ks, &mut oa);
            axpy_q8_i8_f32(0.25, &kq, ks, &mut ob);
            for i in 0..n {
                assert!(
                    ulp_diff(oa[i], ob[i]) <= 2,
                    "axpy_q8_i8_f32 n={n} i={i} ref={} got={}",
                    oa[i],
                    ob[i]
                );
            }

            let di_ref = dot_q8_i8_i8_scalar(&kq, ks, &qq, qs);
            let di_got = dot_q8_i8_i8(&kq, ks, &qq, qs);
            assert_eq!(di_ref.to_bits(), di_got.to_bits(), "dot_q8_i8_i8 bit-exact n={n}");
        }
    }

    #[test]
    fn rmsnorm_accuracy_and_edge_cases() {
        let mut rng = Lcg(0xfeed_face);
        let mut max_ulp = 0u32;
        for &n in &[1usize, 3, 4, 7, 8, 15, 16, 31, 32, 33, 128, 4096] {
            let x: Vec<f32> = (0..n).map(|_| rng.f(5.0)).collect();
            let w: Vec<f32> = (0..n).map(|_| rng.f(2.0)).collect();
            let mut r_ref = vec![0.0f32; n];
            let mut r_got = vec![0.0f32; n];
            rmsnorm_f32_scalar(&x, &w, 1e-5, &mut r_ref);
            rmsnorm_f32(&x, &w, 1e-5, &mut r_got);
            let mut inp = x.clone();
            rmsnorm_inplace_f32(&mut inp, &w, 1e-5);
            for i in 0..n {
                assert_eq!(r_got[i].to_bits(), inp[i].to_bits(), "inplace mismatch n={n} i={i}");
                max_ulp = max_ulp.max(ulp_diff(r_ref[i], r_got[i]));
            }
        }
        assert!(max_ulp <= 1, "rmsnorm max ULP vs scalar f64 oracle = {max_ulp}");

        // Empty and mismatched tensors leave output untouched.
        let mut out = [7.0f32; 4];
        rmsnorm_f32(&[], &[], 1e-5, &mut out);
        rmsnorm_f32(&[1.0, 2.0, 3.0], &[1.0], 1e-5, &mut out);
        rmsnorm_f32(&[1.0, 2.0, 3.0], &[1.0; 3], 1e-5, &mut out[..2]);
        assert_eq!(out, [7.0; 4]);
        let mut inp = [1.0f32, 2.0, 3.0];
        rmsnorm_inplace_f32(&mut inp, &[1.0], 1e-5);
        assert_eq!(inp, [1.0, 2.0, 3.0]);
        rmsnorm_inplace_f32(&mut [], &[], 1e-5);

        // Huge finite inputs (1e20) must not overflow f64 sum-of-squares.
        let huge = [1e20f32; 16];
        let w = [1.0f32; 16];
        let mut hr = [0.0f32; 16];
        let mut hg = [0.0f32; 16];
        rmsnorm_f32_scalar(&huge, &w, 1e-5, &mut hr);
        rmsnorm_f32(&huge, &w, 1e-5, &mut hg);
        for i in 0..16 {
            assert!(hg[i].is_finite(), "huge rmsnorm non-finite at {i}");
            assert!(ulp_diff(hr[i], hg[i]) <= 1);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_ulp_and_edge_cases() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        use std::arch::x86_64::*;

        // Dense sweep across normal range [-87.0, 88.7].
        let mut max_ulp_normal = 0u32;
        let mut max_ulp_sub = 0u32;
        let steps = 40_000usize;
        for chunk in (0..steps).step_by(8) {
            let mut vals = [0.0f32; 8];
            for k in 0..8 {
                let t = (chunk + k) as f32 / steps as f32;
                vals[k] = -104.5 + t * (88.72 - (-104.5));
            }
            let mut got = [0.0f32; 8];
            unsafe {
                let v = _mm256_loadu_ps(vals.as_ptr());
                let e = x86::exp_ps_avx2_fma(v);
                _mm256_storeu_ps(got.as_mut_ptr(), e);
            }
            for k in 0..8 {
                let want = vals[k].exp();
                let u = ulp_diff(want, got[k]);
                if vals[k] >= -87.3 && vals[k] <= 88.72 {
                    max_ulp_normal = max_ulp_normal.max(u);
                } else {
                    max_ulp_sub = max_ulp_sub.max(u);
                }
            }
        }
        assert!(max_ulp_normal <= 4, "exp_ps max normal ULP = {max_ulp_normal}");
        assert!(max_ulp_sub <= 6, "exp_ps max subnormal ULP = {max_ulp_sub}");

        // Edge cases: ±0, ±88.722839, ±1000, ±inf, ±MAX, NaN.
        let edges = [
            0.0f32,
            -0.0,
            88.722_84,
            88.722_85,
            -87.336_55,
            -103.972_08,
            -104.5,
            -1000.0,
            1000.0,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.346_573_6,
            -0.346_573_6,
        ];
        for chunk in edges.chunks(8) {
            let mut got = [0.0f32; 8];
            unsafe {
                let v = _mm256_loadu_ps(chunk.as_ptr());
                let e = x86::exp_ps_avx2_fma(v);
                _mm256_storeu_ps(got.as_mut_ptr(), e);
            }
            for k in 0..8 {
                let want = chunk[k].exp();
                if want.is_nan() {
                    assert!(got[k].is_nan(), "x={} expected NaN got {}", chunk[k], got[k]);
                } else if want.is_infinite() {
                    assert_eq!(got[k], want, "x={} expected inf", chunk[k]);
                } else if want == 0.0 {
                    assert_eq!(got[k], 0.0, "x={} expected 0 got {}", chunk[k], got[k]);
                } else {
                    let u = ulp_diff(want, got[k]);
                    assert!(u <= 4, "edge x={} want={} got={} ulp={u}", chunk[k], want, got[k]);
                }
            }
        }
    }

    #[test]
    fn silu_mul_and_softmax_accuracy_and_edge_cases() {
        let mut rng = Lcg(0xcafe_babe);
        let mut silu_ulp = 0u32;
        let mut sm_ulp = 0u32;

        for &n in &[0usize, 1, 7, 8, 9, 16, 33, 257] {
            let g: Vec<f32> = (0..n).map(|_| rng.f(20.0)).collect();
            let u: Vec<f32> = (0..n).map(|_| rng.f(10.0)).collect();
            for lim in [None, Some(0.0), Some(7.0)] {
                let mut o_ref = vec![0.0f32; n];
                let mut o_got = vec![0.0f32; n];
                silu_mul_f32_scalar(&g, &u, &mut o_ref, lim);
                silu_mul_f32(&g, &u, &mut o_got, lim);
                for i in 0..n {
                    let d = ulp_diff(o_ref[i], o_got[i]);
                    silu_ulp = silu_ulp.max(d);
                    // Near x = -20, small ULP difference in exp(-g) stays <= ~4 ULP; check tight rel too.
                    assert!(
                        d <= 4 || (o_ref[i] - o_got[i]).abs() <= 1e-6 * (1.0 + o_ref[i].abs()),
                        "silu n={n} lim={lim:?} i={i} g={} ref={} got={} ulp={d}",
                        g[i],
                        o_ref[i],
                        o_got[i]
                    );
                }
            }

            let xs: Vec<f32> = (0..n).map(|_| rng.f(12.0)).collect();
            let mut s_ref = xs.clone();
            let mut s_got = xs;
            softmax_f32_scalar(&mut s_ref);
            softmax_f32(&mut s_got);
            for i in 0..n {
                let d = ulp_diff(s_ref[i], s_got[i]);
                sm_ulp = sm_ulp.max(d);
                assert!(
                    d <= 8 || (s_ref[i] - s_got[i]).abs() <= 1e-6,
                    "softmax n={n} i={i} ref={} got={} ulp={d}",
                    s_ref[i],
                    s_got[i]
                );
            }
            if n > 0 {
                let sum: f32 = s_got.iter().sum();
                assert!((sum - 1.0).abs() <= 1e-5, "softmax n={n} sum={sum}");
            }
        }
        assert!(silu_ulp <= 6, "silu max ULP = {silu_ulp}");
        assert!(sm_ulp <= 12, "softmax max ULP = {sm_ulp}");

        // Softmax edge cases: len=1, all -inf, mixed -inf mask, +inf, NaN, huge.
        let mut one = [42.0f32];
        softmax_f32(&mut one);
        assert_eq!(one, [1.0]);

        let mut all_neg_inf = [f32::NEG_INFINITY; 17];
        softmax_f32(&mut all_neg_inf);
        assert!(all_neg_inf.iter().all(|v| v.is_finite()));
        assert!((all_neg_inf.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let mut masked = [f32::NEG_INFINITY; 17];
        masked[0] = 1.0;
        masked[9] = 2.0;
        let mut masked_ref = masked;
        softmax_f32_scalar(&mut masked_ref);
        softmax_f32(&mut masked);
        for i in 0..17 {
            assert!((masked[i] - masked_ref[i]).abs() <= 1e-6, "masked[{i}]");
        }

        let mut with_nan = [1.0f32, 2.0, f32::NAN, 0.5, 0.0, 1.0, 2.0, 3.0, 4.0];
        softmax_f32(&mut with_nan);
        assert!(with_nan.iter().all(|v| v.is_finite()));
        assert!((with_nan.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        let mut huge = [1e30f32; 16];
        huge[3] = 1e30 + 0.0;
        softmax_f32(&mut huge);
        assert!(huge.iter().all(|v| v.is_finite()));
        assert!((huge.iter().sum::<f32>() - 1.0).abs() < 1e-5);

        // SiLU extreme finite + limit NaN semantics.
        let g_ext = [-100.0f32, 100.0, -1000.0, 1000.0, f32::NAN, -50.0, 50.0, 0.0, -1.0];
        let u_ext = [2.0f32; 9];
        let mut er = [0.0f32; 9];
        let mut eg = [0.0f32; 9];
        silu_mul_f32_scalar(&g_ext, &u_ext, &mut er, Some(7.0));
        silu_mul_f32(&g_ext, &u_ext, &mut eg, Some(7.0));
        for i in 0..9 {
            assert!(
                ulp_diff(er[i], eg[i]) <= 2,
                "silu extreme i={i} ref={} got={}",
                er[i],
                eg[i]
            );
        }

        // f16 sNaN quietization and dot_f16_f32 +/-inf/NaN propagation.
        let snan_bits: u16 = 0x7C01; // positive signaling NaN in IEEE-754 binary16
        assert!(f16_to_f32_scalar(snan_bits).is_nan());
        let h_edge = [0x7C00u16, 0xFC00u16, snan_bits, 0x0000u16]; // +inf, -inf, sNaN, +0
        let x_edge = [1.0f32, 1.0, 1.0, 2.0];
        assert!(dot_f16_f32(&h_edge[..1], &x_edge[..1]).is_infinite());
        assert!(dot_f16_f32(&h_edge[..1], &x_edge[..1]).is_sign_positive());
        assert!(dot_f16_f32(&h_edge[1..2], &x_edge[..1]).is_infinite());
        assert!(dot_f16_f32(&h_edge[1..2], &x_edge[..1]).is_sign_negative());
        assert!(dot_f16_f32(&h_edge[..2], &x_edge[..2]).is_nan());
        assert!(dot_f16_f32(&h_edge[2..3], &x_edge[..1]).is_nan());
        assert!(dot_f16_f32(&h_edge[..4], &x_edge).is_nan());
    }
}
