//! Step 5 Preview architecture benchmark on a generated fixture container.
//!
//! There is no real Step5 checkpoint on a typical dev box (600B params; the
//! importer contract is the testkit's), so this benches the *mechanisms* at
//! a scaled shape: `testkit::bench_step5_cfg_json` (hidden 512, 8 layers,
//! 16 experts top-4, vocab 4096, 3:1 SWA:CSA schedule with the region-merge
//! indexer). Numbers are fixture-scale — they price the Step5 forward
//! (sigmoid router, region indexer, dense/sparse FFN split, chunked vs
//! stepwise prefill, resident vs streamed experts, context growth), they do
//! NOT project to the 600B checkpoint's tok/s.
//!
//!   cargo run --release -p peregrine-model --example step5_bench
//!   cargo run --release -p peregrine-model --example step5_bench -- tiny
//!
//! Reports medians over reps. Batched serving is attempted and its result
//! (the documented Step5 refusal) printed, not hidden.

use peregrine_model::testkit::{
    bench_step5_cfg_json, build_step5_model_cfg, build_tiny_step5_model,
};
use peregrine_model::{Model, Sampler, SeqKv};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn lcg_ids(seed: u64, n: usize, vocab: i64) -> Vec<i32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % vocab as u64) as i32
        })
        .collect()
}

fn cfg_hidden(m: &Model) -> usize {
    m.cfg.hidden as usize
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

fn bench<F: FnMut() -> Result<(), peregrine_core::Error>>(name: &str, reps: usize, mut f: F) {
    // One warmup outside the reps (pool threads, page cache, lazy latches).
    match f() {
        Ok(()) => {}
        Err(e) => {
            println!("BENCH {name} ERROR {e}");
            return;
        }
    }
    let mut times = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        match f() {
            Ok(()) => times.push(t0.elapsed()),
            Err(e) => {
                println!("BENCH {name} ERROR {e}");
                return;
            }
        }
    }
    let med = median(times);
    println!("BENCH {name} median_ms={:.3}", med.as_secs_f64() * 1e3);
}

fn main() -> Result<(), peregrine_core::Error> {
    let args: Vec<String> = std::env::args().collect();
    let scale = args.get(1).map(String::as_str).unwrap_or("bench");
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "peregrine_step5_bench_{}_{}",
        std::process::id(),
        scale
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    let t_build = Instant::now();
    let vocab = if scale == "tiny" {
        build_tiny_step5_model(&dir, 42)?;
        32
    } else {
        build_step5_model_cfg(&dir, 42, bench_step5_cfg_json())?;
        4096
    };
    println!(
        "BENCH build_ms={:.3} scale={scale}",
        t_build.elapsed().as_secs_f64() * 1e3
    );

    let t_load = Instant::now();
    let mut m = Model::load(&dir)?;
    println!(
        "BENCH load_resident_ms={:.3}",
        t_load.elapsed().as_secs_f64() * 1e3
    );
    let prompt = lcg_ids(7, 512, vocab);

    // Teacher-forcing forward throughput (all positions, no sampling):
    // the clean prefill-equivalent number.
    bench("teacher_forcing_512", reps, || {
        m.teacher_forcing(&prompt)?;
        Ok(())
    });

    // Generate: prefill+1 vs prefill+decode separates prefill from decode.
    let mut sampler = Sampler::new(0.0, 0.9, 1);
    bench("generate_512x1_prefill", reps, || {
        m.generate(&prompt, 1, &mut sampler)?;
        Ok(())
    });
    bench("generate_512x32", reps, || {
        m.generate(&prompt, 32, &mut sampler)?;
        Ok(())
    });

    // Chunked vs stepwise forward_hidden over the same positions (also the
    // bit-identity property the step5 tests pin, timed here).
    let chunk_prompt = lcg_ids(11, 256, vocab);
    bench("forward_hidden_chunked_256", reps, || {
        m.reset();
        m.forward_hidden(&chunk_prompt, 0)?;
        Ok(())
    });
    bench("forward_hidden_stepwise_256", reps, || {
        m.reset();
        for (pos, tok) in chunk_prompt.iter().enumerate() {
            m.forward_hidden(&[*tok], pos)?;
        }
        Ok(())
    });

    // Decode cost as context grows (indexer regions accumulate): total
    // generate wall at several prompt lengths, 16 new tokens each.
    for ctx in [64usize, 256, 1024] {
        let p = lcg_ids(13 + ctx as u64, ctx, vocab);
        bench(&format!("generate_ctx{ctx}x16"), reps, || {
            m.generate(&p, 16, &mut sampler)?;
            Ok(())
        });
    }

    // Batched serving: documented refusal for Step5 (per-sequence indexer
    // cache has no multi-sequence rollback). Attempt it and report honestly.
    {
        let mut seqs: Vec<SeqKv> = (0..2).map(|_| SeqKv::new(&m.cfg)).collect();
        let toks = [3i32, 4];
        let pos = [prompt.len(), prompt.len()];
        let mut refs: Vec<&mut SeqKv> = seqs.iter_mut().collect();
        match m.forward_step_batched(&toks, &mut refs, &pos, None) {
            Ok(v) => println!("BENCH batched_attempt ok floats={}", v.len()),
            Err(e) => println!("BENCH batched_attempt refused: {e}"),
        }
    }

    // Streamed experts: same tokens, disk-backed expert reads.
    let t0 = Instant::now();
    let mut ms = Model::load_streaming(&dir, true)?;
    println!(
        "BENCH load_streamed_ms={:.3}",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let prompt256 = lcg_ids(7, 256, vocab);
    bench("streamed_generate_256x16", reps, || {
        ms.generate(&prompt256, 16, &mut sampler)?;
        Ok(())
    });
    // Resident-vs-streamed agreement on the same prompt (the docs' claim).
    let a = m.generate(&prompt256, 16, &mut sampler)?;
    let b = ms.generate(&prompt256, 16, &mut sampler)?;
    println!("BENCH resident_eq_streamed={}", a == b);
    if a != b {
        println!("BENCH resident_tokens={a:?}");
        println!("BENCH streamed_tokens={b:?}");
        let a2 = m.generate(&prompt256, 16, &mut sampler)?;
        println!("BENCH resident_repeat_eq={}", a2 == a);
        let b2 = ms.generate(&prompt256, 16, &mut sampler)?;
        println!("BENCH streamed_repeat_eq={}", b2 == b);
        // Localize: per-position teacher-forced argmax agreement (forward
        // only, no sampling state) over prompt + resident continuation.
        let mut full = prompt256.clone();
        full.extend_from_slice(&a);
        let ta = m.teacher_forcing(&full)?;
        let tb = ms.teacher_forcing(&full)?;
        let first_diff = ta.iter().zip(&tb).position(|(x, y)| x != y);
        println!("BENCH teacher_forcing_first_diff={first_diff:?}");
        m.reset();
        let ha = m.forward_hidden(&full, 0)?;
        ms.reset();
        let hb = ms.forward_hidden(&full, 0)?;
        let d = cfg_hidden(&m);
        let hdiff = ha
            .chunks_exact(d)
            .zip(hb.chunks_exact(d))
            .position(|(x, y)| x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()));
        println!("BENCH hidden_first_diff={hdiff:?}");
        if let Some(pos) = hdiff {
            let (x, y) = (&ha[pos * d..(pos + 1) * d], &hb[pos * d..(pos + 1) * d]);
            let maxdiff = x
                .iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max);
            let scale = x.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
            println!("BENCH hidden_diff_at_first max_abs={maxdiff:.3e} scale={scale:.3e}");
        }
        // Demand-mode streamed load (COLI_STREAM=demand reads the env at
        // Model::load): isolates concurrent-lane vs generic streamed reads.
        std::env::set_var("COLI_STREAM", "demand");
        let mut md = Model::load(&dir)?;
        std::env::remove_var("COLI_STREAM");
        let bd = md.generate(&prompt256, 16, &mut sampler)?;
        println!("BENCH demand_eq_resident={}", bd == a);
    }

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
