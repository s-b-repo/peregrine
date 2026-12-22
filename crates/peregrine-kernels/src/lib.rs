//! colibrì CPU integer-dot kernels (M1): the token-exactness-critical matmul
//! path. Scalar reference implementations define the exact arithmetic; AVX2 and
//! AVX-VNNI variants are validated bit-identical to them. Ported from the IDOT
//! kernels in `c/glm.c` (`qrow_i8`, `dot_i8i8`, `dot_i4i8`, `matmul_*_idot`).

// Explicit index loops are the deliberate house style in these numeric kernels:
// they mirror the C ports (for line-by-line verification) and most index several
// slices at once, so `needless_range_loop` is noise here.
// Quality gates: SIMD intrinsics are the only (irreducible) `unsafe` here; no
// panicking error handling in library code.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod f32_ops;
pub mod idot;
pub mod matmul;
pub mod quant;

pub use f32_ops::{
    axpy_f16_f32, axpy_f16_f32_scalar, axpy_f32_f32, axpy_f32_f32_scalar, axpy_q8_i8_f32,
    axpy_q8_i8_f32_scalar, dot_f16_f32, dot_f16_f32_scalar, dot_f32_f32, dot_f32_f32_scalar,
    dot_q8_i8_f32, dot_q8_i8_f32_scalar, dot_q8_i8_i8, dot_q8_i8_i8_scalar, f16_to_f32_scalar,
    rmsnorm_f32, rmsnorm_f32_scalar, rmsnorm_inplace_f32, rmsnorm_inplace_f32_scalar,
    silu_mul_f32, silu_mul_f32_scalar, softmax_f32, softmax_f32_scalar,
};
pub use idot::{
    dot_i2i8, dot_i2i8_g64, dot_i2i8_g64_scalar, dot_i2i8_g64_with_sx, dot_i2i8_scalar,
    dot_i3i8_g64, dot_i3i8_g64_scalar, dot_i3i8_g64_with_sx, dot_i4i8, dot_i4i8_grouped,
    dot_i4i8_grouped_scalar, dot_i4i8_grouped_with_sx, dot_i4i8_scalar, dot_i8i8, dot_i8i8_scalar,
    sum_i8, sum_i8_groups, sum_i8_scalar,
};
pub use matmul::{
    matmul_f32, matmul_f32_scalar, matmul_i4_from_f32, matmul_i4_gemm, matmul_i4_gemm_into,
    matmul_i4_idot, matmul_i4g_from_f32, matmul_i4g_gemm, matmul_i4g_gemm_into,
    matmul_i4g_gemm_into_with_sx, matmul_i4g_idot, matmul_i8_from_f32, matmul_q_gemm,
    matmul_q_gemm_into, matmul_q_idot, sum_i8_rows, ActQuant, ActScratch, GemmOut, MatShape,
};
pub use quant::{qrow_i8, qrow_i8_scalar, qrow_i8_with_sum, qrow_i8_with_sum_scalar};

/// Human-readable summary of which SIMD kernel family this CPU will use, for
/// startup logging and to make the token-exactness caveat visible (batched/GPU
/// paths may round differently; the S=1 CPU path here is the reference).
pub fn cpu_kernel_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni") {
            return "x86_64 AVX-VNNI (vpdpbusd)";
        }
        if std::is_x86_feature_detected!("avx2") {
            return "x86_64 AVX2 (maddubs)";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "aarch64 NEON+dotprod (sdot)";
        }
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "aarch64 NEON (smull)";
        }
    }
    "portable scalar"
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_does_not_silently_fall_back_to_scalar() {
        let b = super::cpu_kernel_tier();
        assert!(
            b.starts_with("aarch64"),
            "expected a NEON backend on aarch64, got {b:?}"
        );
    }
}
