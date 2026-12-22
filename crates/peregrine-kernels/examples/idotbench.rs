//! Microbenchmark for integer-dot kernels (`M=1` baseline-compatible) and
//! tiled prefill GEMMs (`M=1,4,16,64`), `qrow_i8`, and `matmul_f32`.
//!
//!   cargo run --release -p peregrine-kernels --example idotbench

use peregrine_kernels::{
    axpy_f16_f32, dot_f16_f32, dot_i4i8, dot_i4i8_grouped, dot_i8i8, dot_q8_i8_f32, dot_q8_i8_i8,
    matmul_f32, matmul_i4_gemm, matmul_i4g_gemm, matmul_i4g_gemm_into_with_sx, matmul_q_gemm,
    qrow_i8_with_sum, rmsnorm_f32, silu_mul_f32, softmax_f32, ActQuant, GemmOut, MatShape,
};
use std::time::Instant;

fn main() {
    println!("kernel tier: {}", peregrine_kernels::cpu_kernel_tier());
    println!("--- M=1 dot_i4i8 (baseline-comparable) ---");
    // (name, n) — the reduction length, i.e. the input width of the matmul row.
    let shapes = [
        ("qwen mlp gate/up (n=5120)", 5120usize),
        ("qwen mlp down (n=17408)", 17408),
        ("glm expert (n=4096)", 4096),
    ];
    for (name, n) in shapes {
        let w4: Vec<u8> = (0..n / 2).map(|i| (i * 37 + 11) as u8).collect();
        let x: Vec<i8> = (0..n).map(|i| ((i * 17 + 3) % 251) as i8 - 125).collect();
        let reps = (4_000_000_000u64 / n as u64).max(1000) as usize;
        let mut sink = dot_i4i8(&w4, &x, n);
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                sink = sink.wrapping_add(dot_i4i8(&w4, &x, n));
            }
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let bytes = (n / 2) as f64 * reps as f64;
        println!(
            "{name:<26} {reps:>8} reps  best {:>6.3} s  {:>7.2} GB/s  {:>8.1} ns/dot  (sink {sink})",
            best,
            bytes / best / 1e9,
            best / reps as f64 * 1e9,
        );
    }

    println!("--- M=1 dot_i4i8_grouped (gs=128) & dot_i8i8 ---");
    for n in [4096usize, 5120] {
        let gs = 128usize;
        let ng = n / gs;
        let w4: Vec<u8> = (0..n / 2).map(|i| (i * 37 + 11) as u8).collect();
        let w8: Vec<i8> = (0..n).map(|i| ((i * 31 + 7) % 251) as i8 - 125).collect();
        let x: Vec<i8> = (0..n).map(|i| ((i * 17 + 3) % 251) as i8 - 125).collect();
        let sc: Vec<f32> = (0..ng).map(|g| 0.01 + g as f32 * 0.001).collect();
        let reps = (2_000_000_000u64 / n as u64).max(1000) as usize;

        let mut fsink = dot_i4i8_grouped(&w4, &x, &sc, n, gs);
        let mut best_g = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                fsink += dot_i4i8_grouped(&w4, &x, &sc, n, gs);
            }
            best_g = best_g.min(t0.elapsed().as_secs_f64());
        }
        let w4_bytes = (n / 2) as f64 * reps as f64;
        println!(
            "i4_g128 n={n:<5}            {reps:>8} reps  best {:>6.3} s  {:>7.2} GB/s  {:>8.1} ns/dot  (sink {fsink:.2})",
            best_g,
            w4_bytes / best_g / 1e9,
            best_g / reps as f64 * 1e9,
        );

        let mut isink = dot_i8i8(&w8, &x, n);
        let mut best_8 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                isink = isink.wrapping_add(dot_i8i8(&w8, &x, n));
            }
            best_8 = best_8.min(t0.elapsed().as_secs_f64());
        }
        let w8_bytes = n as f64 * reps as f64;
        println!(
            "i8      n={n:<5}            {reps:>8} reps  best {:>6.3} s  {:>7.2} GB/s  {:>8.1} ns/dot  (sink {isink})",
            best_8,
            w8_bytes / best_8 / 1e9,
            best_8 / reps as f64 * 1e9,
        );
    }

    println!("--- Tiled GEMM M=1,4,16,64 (I=4096, O=256) ---");
    let (i_n, o_n, gs) = (4096usize, 256usize, 128usize);
    let rb = i_n / 2;
    let ng = i_n / gs;
    let q4: Vec<u8> = (0..o_n * rb).map(|i| (i * 37 + 11) as u8).collect();
    let q8: Vec<i8> = (0..o_n * i_n).map(|i| ((i * 29 + 5) % 251) as i8 - 125).collect();
    let sc_row = vec![0.01f32; o_n];
    let sc_grp = vec![0.01f32; o_n * ng];
    for m in [1usize, 4, 16, 64] {
        let xf: Vec<f32> = (0..m * i_n).map(|i| ((i * 13) % 101) as f32 * 0.01 - 0.5).collect();
        let mut xq = vec![0i8; m * i_n];
        let mut sx = vec![0f32; m];
        let mut rsum = vec![0i32; m];
        for s in 0..m {
            let (sc, rs) = qrow_i8_with_sum(&xf[s * i_n..(s + 1) * i_n], &mut xq[s * i_n..(s + 1) * i_n]);
            sx[s] = sc;
            rsum[s] = rs;
        }
        let mut y_i4 = vec![0f32; m * o_n];
        let mut y_i4g = vec![0f32; m * o_n];
        let mut y_i8 = vec![0f32; m * o_n];
        let shape = MatShape::new(m, i_n, o_n);
        let act = ActQuant {
            xq: &xq,
            sx: &sx,
            row_sums: Some(&rsum),
        };
        let macs = (m * o_n * i_n) as f64;
        let reps = (64usize / m).max(4) * 4;

        let mut best_i4 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_i4_gemm(&mut y_i4, act, &q4, &sc_row, shape);
                std::hint::black_box(y_i4[0]);
            }
            best_i4 = best_i4.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_i4g = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_i4g_gemm(&mut y_i4g, act, &q4, &sc_grp, shape, gs);
                std::hint::black_box(y_i4g[0]);
            }
            best_i4g = best_i4g.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_i8 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_q_gemm(&mut y_i8, act, &q8, &sc_row, shape);
                std::hint::black_box(y_i8[0]);
            }
            best_i8 = best_i8.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let w4_eff = (o_n * rb) as f64;
        println!(
            "M={m:<2}  i4 {:>6.2} GMAC/s ({:>5.2} GB/s w)  i4g128 {:>6.2} GMAC/s  i8 {:>6.2} GMAC/s  (y0 {:.3}/{:.3}/{:.3})",
            macs / best_i4 / 1e9,
            w4_eff / best_i4 / 1e9,
            macs / best_i4g / 1e9,
            macs / best_i8 / 1e9,
            y_i4[0],
            y_i4g[0],
            y_i8[0],
        );
    }

    println!("--- qrow_i8 (n=5120) & matmul_f32 (M=1,4,16,64 D=512 O=128) ---");
    let xf5: Vec<f32> = (0..5120).map(|i| ((i * 19) % 255) as f32 * 0.01 - 1.27).collect();
    let mut q5 = vec![0i8; 5120];
    let qreps = 50_000usize;
    let mut best_q = f64::INFINITY;
    let mut qsink = 0i32;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..qreps {
            qsink = qsink.wrapping_add(qrow_i8_with_sum(&xf5, &mut q5).1);
        }
        best_q = best_q.min(t0.elapsed().as_secs_f64() / qreps as f64);
    }
    println!(
        "qrow_i8_with_sum n=5120    {:>7.1} ns/row  {:>6.2} GB/s  (sink {qsink})",
        best_q * 1e9,
        (5120.0 * 4.0) / best_q / 1e9,
    );
    let wf32: Vec<f32> = (0..128 * 512).map(|i| ((i * 7) % 101) as f32 * 0.01 - 0.5).collect();
    for m in [1usize, 4, 16, 64] {
        let xf32: Vec<f32> = (0..m * 512).map(|i| ((i * 11) % 97) as f32 * 0.01 - 0.5).collect();
        let mut yf32 = vec![0f32; m * 128];
        let freps = 200usize;
        let mut best_f = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..freps {
                matmul_f32(&mut yf32, &xf32, &wf32, m, 512, 128);
            }
            best_f = best_f.min(t0.elapsed().as_secs_f64() / freps as f64);
        }
        let gflops = (2.0 * m as f64 * 512.0 * 128.0) / best_f / 1e9;
        println!("matmul_f32 M={m:<2}            {:>7.2} us  {:>6.2} GFLOP/s  (y0 {:.3})", best_f * 1e6, gflops, yf32[0]);
    }

    println!("--- DRAM-streaming GEMM M=1,4,16,64 (I=4096, O=4096: i4=8 MiB, i8=16 MiB) ---");
    let (di_n, do_n, dgs) = (4096usize, 4096usize, 128usize);
    let drb = di_n / 2;
    let dng = di_n / dgs;
    let dq4: Vec<u8> = (0..do_n * drb).map(|i| (i * 37 + 11) as u8).collect();
    let dq8: Vec<i8> = (0..do_n * di_n).map(|i| ((i * 29 + 5) % 251) as i8 - 125).collect();
    let dsc_row = vec![0.01f32; do_n];
    let dsc_grp = vec![0.01f32; do_n * dng];
    for m in [1usize, 4, 16, 64] {
        let xf: Vec<f32> = (0..m * di_n).map(|i| ((i * 13) % 101) as f32 * 0.01 - 0.5).collect();
        let mut xq = vec![0i8; m * di_n];
        let mut sx = vec![0f32; m];
        let mut rsum = vec![0i32; m];
        for s in 0..m {
            let (sc, rs) = qrow_i8_with_sum(&xf[s * di_n..(s + 1) * di_n], &mut xq[s * di_n..(s + 1) * di_n]);
            sx[s] = sc;
            rsum[s] = rs;
        }
        let mut gsx_scratch = vec![0i32; m * dng];
        let mut y_i4 = vec![0f32; m * do_n];
        let mut y_i4g = vec![0f32; m * do_n];
        let mut y_i8 = vec![0f32; m * do_n];
        let shape = MatShape::new(m, di_n, do_n);
        let act = ActQuant {
            xq: &xq,
            sx: &sx,
            row_sums: Some(&rsum),
        };
        let macs = (m * do_n * di_n) as f64;
        let reps = (16usize / m).max(2);

        let mut best_i4 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_i4_gemm(&mut y_i4, act, &dq4, &dsc_row, shape);
                std::hint::black_box(y_i4[0]);
            }
            best_i4 = best_i4.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_i4g = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_i4g_gemm_into_with_sx(
                    GemmOut::contiguous(&mut y_i4g, do_n),
                    act,
                    &dq4,
                    &dsc_grp,
                    shape,
                    dgs,
                    &mut gsx_scratch,
                );
                std::hint::black_box(y_i4g[0]);
            }
            best_i4g = best_i4g.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_i8 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                matmul_q_gemm(&mut y_i8, act, &dq8, &dsc_row, shape);
                std::hint::black_box(y_i8[0]);
            }
            best_i8 = best_i8.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let w4_eff = (do_n * drb) as f64;
        let w8_eff = (do_n * di_n) as f64;
        println!(
            "M={m:<2}  i4 {:>6.2} GMAC/s ({:>5.2} GB/s w)  i4g128_sx {:>6.2} GMAC/s ({:>5.2} GB/s w)  i8 {:>6.2} GMAC/s ({:>5.2} GB/s w)  (y0 {:.3}/{:.3}/{:.3})",
            macs / best_i4 / 1e9,
            w4_eff / best_i4 / 1e9,
            macs / best_i4g / 1e9,
            w4_eff / best_i4g / 1e9,
            macs / best_i8 / 1e9,
            w8_eff / best_i8 / 1e9,
            y_i4[0],
            y_i4g[0],
            y_i8[0],
        );
    }

    println!("--- Wave-3 KV & f32 ops (F16C / AVX2+FMA / AVX-VNNI) ---");
    for n in [128usize, 512] {
        let kh: Vec<u16> = (0..n).map(|i| 0x3800u16.wrapping_add(((i * 13) % 1024) as u16)).collect();
        let kq: Vec<i8> = (0..n).map(|i| ((i * 23 + 5) % 251) as i8 - 125).collect();
        let qq: Vec<i8> = (0..n).map(|i| ((i * 19 + 3) % 251) as i8 - 125).collect();
        let q: Vec<f32> = (0..n).map(|i| ((i * 17) % 101) as f32 * 0.01 - 0.5).collect();
        let mut out = vec![0.0f32; n];
        let reps = 200_000usize;

        let mut best_df16 = f64::INFINITY;
        let mut fsink = 0.0f32;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                fsink += dot_f16_f32(&kh, &q);
            }
            best_df16 = best_df16.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_af16 = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                axpy_f16_f32(0.015625, &kh, &mut out);
                std::hint::black_box(out[0]);
            }
            best_af16 = best_af16.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_dq8f = f64::INFINITY;
        let mut qsink = 0.0f32;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                qsink += dot_q8_i8_f32(&kq, 0.03125, &q);
            }
            best_dq8f = best_dq8f.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mut best_dq8i = f64::INFINITY;
        let mut qisink = 0.0f32;
        for _ in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                qisink += dot_q8_i8_i8(&kq, 0.03125, &qq, 0.015625);
            }
            best_dq8i = best_dq8i.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let f16_bytes = (n * 2 + n * 4) as f64;
        let q8f_bytes = (n + n * 4) as f64;
        println!(
            "dot_f16_f32   n={n:<4} {:>6.1} ns  {:>6.2} GB/s  (sink {fsink:.1})",
            best_df16 * 1e9,
            f16_bytes / best_df16 / 1e9,
        );
        println!(
            "axpy_f16_f32  n={n:<4} {:>6.1} ns  {:>6.2} GB/s  (o0 {:.3})",
            best_af16 * 1e9,
            (n * 2 + n * 8) as f64 / best_af16 / 1e9,
            out[0],
        );
        println!(
            "dot_q8_i8_f32 n={n:<4} {:>6.1} ns  {:>6.2} GB/s  (sink {qsink:.1})",
            best_dq8f * 1e9,
            q8f_bytes / best_dq8f / 1e9,
        );
        println!(
            "dot_q8_i8_i8  n={n:<4} {:>6.1} ns  {:>6.2} GB/s  (sink {qisink:.1})",
            best_dq8i * 1e9,
            (n * 2) as f64 / best_dq8i / 1e9,
        );
    }
    let rn = 5120usize;
    let rx: Vec<f32> = (0..rn).map(|i| ((i * 19) % 255) as f32 * 0.01 - 1.27).collect();
    let rw = vec![1.1f32; rn];
    let mut ro = vec![0.0f32; rn];
    let mut ru: Vec<f32> = (0..rn).map(|i| ((i * 11) % 251) as f32 * 0.01 - 1.25).collect();
    let rreps = 50_000usize;
    let mut best_rms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..rreps {
            rmsnorm_f32(&rx, &rw, 1e-5, &mut ro);
            std::hint::black_box(ro[0]);
        }
        best_rms = best_rms.min(t0.elapsed().as_secs_f64() / rreps as f64);
    }
    let mut best_silu = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..rreps {
            silu_mul_f32(&rx, &ru, &mut ro, None);
            std::hint::black_box(ro[0]);
        }
        best_silu = best_silu.min(t0.elapsed().as_secs_f64() / rreps as f64);
    }
    let mut best_sm = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..rreps {
            ru.copy_from_slice(&rx);
            softmax_f32(&mut ru);
            std::hint::black_box(ru[0]);
        }
        best_sm = best_sm.min(t0.elapsed().as_secs_f64() / rreps as f64);
    }
    println!(
        "rmsnorm_f32   n={rn:<4} {:>6.1} ns  {:>6.2} GB/s",
        best_rms * 1e9,
        (rn * 12) as f64 / best_rms / 1e9,
    );
    println!(
        "silu_mul_f32  n={rn:<4} {:>6.1} ns  {:>6.2} GB/s",
        best_silu * 1e9,
        (rn * 12) as f64 / best_silu / 1e9,
    );
    println!(
        "softmax_f32   n={rn:<4} {:>6.1} ns  {:>6.2} GB/s (incl. copy)",
        best_sm * 1e9,
        (rn * 8) as f64 / best_sm / 1e9,
    );
}
