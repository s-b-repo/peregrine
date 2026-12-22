//! Runtime parity canary: the same prompts through every reuse path the
//! server has must produce the same greedy tokens.
//!
//! Each optimization here — the incremental KV cache, the batched engine, the
//! in-memory prefix cache, the disk KV store, the response memo — claims to be
//! output-neutral. Individually tested claims drift apart as the code moves;
//! this runs them side by side on one model and one prompt set and reports
//! every divergence. Greedy decoding (temperature 0) is the contract, because
//! it is the one mode whose output is reproducible by definition.
//!
//! Arms (reference = `kv_cache`):
//!
//! | arm | what produces the tokens |
//! |---|---|
//! | `no_kv_cache` | every step re-prefills prompt + output from an empty KV |
//! | `kv_cache` | prefill once, then incremental single-sequence decode steps |
//! | `engine_cold` | the batching engine, prefix cache off, all prompts concurrent |
//! | `engine_prefix_cache` | the engine with the prefix cache on; each prompt twice, the second seeded from the cache |
//! | `kvstore_restore` | KV saved to a disk store, restored by a fresh store, decode continued |
//! | `memo` | the response memo replaying the engine's stored answer |
//!
//! An arm whose reuse path did not engage (a prompt too short for the prefix
//! cache, a recurrent arch that disables it) is reported as `exercised: false`
//! rather than silently counted as a pass.
//!
//! Run from tests on tiny synthetic models, or against a model directory with
//! `peregrine-serve --model <dir> --parity-canary`.

use std::path::Path;
use std::sync::Arc;

use peregrine_core::Error;
use peregrine_model::{argmax, Model, Sampler, SeqKv};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::batch::{self, EngineKnobs, EngineOut, EngineRequest, Priority, RequestAttribution};

/// One arm's outcome.
#[derive(Debug)]
pub struct Arm {
    pub name: &'static str,
    /// Per prompt; `None` where the arm does not apply to that prompt.
    pub outputs: Vec<Option<Vec<u32>>>,
    /// Per prompt: positions served by the reuse path under test (0 = not engaged).
    pub reused: Vec<usize>,
}

impl Arm {
    fn exercised(&self) -> bool {
        self.outputs.iter().any(Option::is_some)
            && (matches!(
                self.name,
                "no_kv_cache" | "kv_cache" | "engine_cold" | "memo"
            ) || self.reused.iter().any(|&n| n > 0))
    }
}

/// The canary's result.
#[derive(Debug)]
pub struct ParityReport {
    pub prompts: Vec<Vec<i32>>,
    pub max_new: usize,
    pub reference: Vec<Vec<u32>>,
    pub arms: Vec<Arm>,
    pub divergences: Vec<String>,
}

impl ParityReport {
    pub fn passed(&self) -> bool {
        self.divergences.is_empty()
    }

    pub fn to_json(&self) -> Value {
        json!({
            "pass": self.passed(),
            "decoding": "greedy",
            "reference_arm": "kv_cache",
            "prompts": self.prompts.iter().map(Vec::len).collect::<Vec<_>>(),
            "max_new": self.max_new,
            "reference": self.reference,
            "arms": self.arms.iter().map(|a| json!({
                "name": a.name,
                "exercised": a.exercised(),
                "reused_positions": a.reused,
                "compared": a.outputs.iter().filter(|o| o.is_some()).count(),
            })).collect::<Vec<_>>(),
            "divergences": self.divergences,
        })
    }
}

/// A short, a prefix-cacheable (> 64 tokens) and a disk-storable (> 288
/// tokens) prompt of in-vocabulary ids. Content is irrelevant to parity.
pub fn default_prompts(vocab: usize) -> Vec<Vec<i32>> {
    let v = vocab.max(2) as i64;
    let mk = |n: i64, a: i64, b: i64| {
        (0..n)
            .map(|k| ((k * a + b) % (v - 1) + 1) as i32)
            .collect::<Vec<_>>()
    };
    vec![mk(5, 3, 7), mk(96, 5, 1), mk(400, 3, 1)]
}

/// Greedy continuation of `logits`' last row, then incremental decode.
fn decode_from(
    model: &Model,
    seq: &mut SeqKv,
    last_logits: &[f32],
    start: usize,
    n: usize,
) -> Result<Vec<u32>, Error> {
    let vocab = model.cfg.vocab as usize;
    let stop = &model.cfg.stop_ids;
    let mut tok = argmax(last_logits) as i32;
    let mut out = Vec::new();
    let mut pos = start;
    while out.len() < n && !stop.contains(&tok) {
        out.push(tok as u32);
        if out.len() >= n {
            break;
        }
        let mut one: [&mut SeqKv; 1] = [seq];
        let lg = model.forward_step_batched(&[tok], &mut one, &[pos], None)?;
        pos += 1;
        tok = argmax(&lg[..vocab]) as i32;
    }
    Ok(out)
}

fn last_row(logits: &[f32], vocab: usize) -> &[f32] {
    &logits[logits.len().saturating_sub(vocab)..]
}

/// Reference: prefill once, then incremental KV decode.
fn kv_cache_decode(model: &Model, prompt: &[i32], n: usize) -> Result<Vec<u32>, Error> {
    let mut seq = SeqKv::new(&model.cfg);
    let logits = model.forward_prefill_seq(prompt, &mut seq, 0)?;
    decode_from(
        model,
        &mut seq,
        last_row(&logits, model.cfg.vocab as usize),
        prompt.len(),
        n,
    )
}

/// No KV reuse at all: every token re-prefills the whole context.
fn no_kv_cache_decode(model: &Model, prompt: &[i32], n: usize) -> Result<Vec<u32>, Error> {
    let vocab = model.cfg.vocab as usize;
    let mut ctx = prompt.to_vec();
    let mut out = Vec::new();
    while out.len() < n {
        let mut fresh = SeqKv::new(&model.cfg);
        let logits = model.forward_prefill_seq(&ctx, &mut fresh, 0)?;
        let tok = argmax(last_row(&logits, vocab)) as i32;
        if model.cfg.stop_ids.contains(&tok) {
            break;
        }
        out.push(tok as u32);
        ctx.push(tok);
    }
    Ok(out)
}

/// Submit `prompt` to a running engine and collect its greedy tokens.
fn engine_generate(
    handle: &batch::EngineHandle,
    prompt: &[i32],
    n: usize,
) -> Result<(mpsc::UnboundedReceiver<EngineOut>, Arc<RequestAttribution>), Error> {
    let (tx, rx) = mpsc::unbounded_channel::<EngineOut>();
    let attribution = Arc::new(RequestAttribution::default());
    handle.submit(EngineRequest {
        prompt: prompt.to_vec(),
        max_new: n,
        sampler: Sampler::new(0.0, 0.95, 1),
        out: tx,
        priority: Priority::Normal,
        class: peregrine_model::TokenClass::Prose,
        attribution: Some(Arc::clone(&attribution)),
        json_object: false,
    })?;
    Ok((rx, attribution))
}

fn collect(mut rx: mpsc::UnboundedReceiver<EngineOut>) -> Result<Vec<u32>, Error> {
    let mut toks = Vec::new();
    while let Some(msg) = rx.blocking_recv() {
        match msg {
            EngineOut::Token(t) => toks.push(t),
            EngineOut::Finished(_) => break,
            EngineOut::Error(e) => return Err(Error::Format(format!("engine: {e}"))),
        }
    }
    Ok(toks)
}

fn shutdown(handle: batch::EngineHandle, join: std::thread::JoinHandle<()>) -> Result<(), Error> {
    drop(handle);
    match join.join() {
        Ok(()) => Ok(()),
        Err(payload) => Err(Error::Format(format!(
            "parity engine thread panicked: {}",
            payload
                .downcast_ref::<&str>()
                .copied()
                .unwrap_or("non-string panic payload")
        ))),
    }
}

/// Run every arm over `prompts` on the model in `model_dir`. `scratch` is a
/// writable directory for the disk KV store arm (created and removed here).
pub fn run(
    model_dir: &Path,
    prompts: &[Vec<i32>],
    max_new: usize,
    scratch: &Path,
) -> Result<ParityReport, Error> {
    let model = Model::load(model_dir)?;
    let mut reference = Vec::new();
    let mut no_kv = Arm {
        name: "no_kv_cache",
        outputs: Vec::new(),
        reused: Vec::new(),
    };
    for p in prompts {
        reference.push(kv_cache_decode(&model, p, max_new)?);
        no_kv
            .outputs
            .push(Some(no_kv_cache_decode(&model, p, max_new)?));
        no_kv.reused.push(0);
    }
    let kv_arm = Arm {
        name: "kv_cache",
        outputs: reference.iter().cloned().map(Some).collect(),
        reused: vec![0; prompts.len()],
    };

    // The batching engine, prefix cache off, every prompt in flight at once.
    let knobs = EngineKnobs::from_env();
    let (handle, join) =
        batch::spawn_with_knobs(Model::load(model_dir)?, 8, knobs.with_prefix_cache(0))?;
    let mut pending = Vec::new();
    for p in prompts {
        pending.push(engine_generate(&handle, p, max_new)?);
    }
    let mut cold = Arm {
        name: "engine_cold",
        outputs: Vec::new(),
        reused: Vec::new(),
    };
    for (rx, attr) in pending {
        cold.outputs.push(Some(collect(rx)?));
        let (_, pc, ks) = attr.snapshot();
        cold.reused.push(pc + ks);
    }
    shutdown(handle, join)?;

    // The engine with a prefix cache: each prompt twice, sequentially, so the
    // second run can be seeded from what the first one left behind.
    let budget = if knobs.prefix_cache_bytes() > 0 {
        knobs.prefix_cache_bytes()
    } else {
        64 << 20
    };
    let (handle, join) =
        batch::spawn_with_knobs(Model::load(model_dir)?, 8, knobs.with_prefix_cache(budget))?;
    let mut warm = Arm {
        name: "engine_prefix_cache",
        outputs: Vec::new(),
        reused: Vec::new(),
    };
    for p in prompts {
        let (rx, _) = engine_generate(&handle, p, max_new)?;
        collect(rx)?;
        let (rx, attr) = engine_generate(&handle, p, max_new)?;
        warm.outputs.push(Some(collect(rx)?));
        let (_, pc, ks) = attr.snapshot();
        warm.reused.push(pc + ks);
    }
    shutdown(handle, join)?;

    // Disk KV store: save from one store, restore through a fresh one (the
    // restart), continue decoding from the restored KV.
    let mut store_arm = Arm {
        name: "kvstore_restore",
        outputs: Vec::new(),
        reused: Vec::new(),
    };
    let store_dir = scratch.join("kvstore");
    if store_dir.exists() {
        std::fs::remove_dir_all(&store_dir)?;
    }
    let vocab = model.cfg.vocab as usize;
    for p in prompts {
        if !model.prefix_cachable() {
            store_arm.outputs.push(None);
            store_arm.reused.push(0);
            continue;
        }
        let mut live = SeqKv::new(&model.cfg);
        model.forward_prefill_seq(p, &mut live, 0)?;
        {
            let mut store =
                crate::kvstore::KvSessionStore::open(&store_dir, &model, 1 << 30, 32, 64, true)?;
            store.save(p, &live);
        }
        let mut fresh =
            crate::kvstore::KvSessionStore::open(&store_dir, &model, 1 << 30, 32, 64, true)?;
        match fresh.load_longest(p) {
            Some((mut kv, n)) => {
                let logits = model.forward_prefill_seq(&p[n..], &mut kv, n)?;
                store_arm.outputs.push(Some(decode_from(
                    &model,
                    &mut kv,
                    last_row(&logits, vocab),
                    p.len(),
                    max_new,
                )?));
                store_arm.reused.push(n);
            }
            None => {
                store_arm.outputs.push(None);
                store_arm.reused.push(0);
            }
        }
    }
    if store_dir.exists() {
        std::fs::remove_dir_all(&store_dir)?;
    }

    // The response memo: what a repeated greedy request is answered with.
    let mut memo = crate::memo::ResponseMemo::new(64, 64 << 20);
    let mut memo_arm = Arm {
        name: "memo",
        outputs: Vec::new(),
        reused: Vec::new(),
    };
    for (p, out) in prompts.iter().zip(&cold.outputs) {
        let Some(out) = out else {
            memo_arm.outputs.push(None);
            memo_arm.reused.push(0);
            continue;
        };
        let key = crate::memo::MemoKey {
            ids: p.iter().map(|&t| t as u32).collect(),
            max_new,
            top_p_bits: 0.95f32.to_bits(),
            top_k: 0,
            model: "parity".into(),
        };
        memo.insert(key.clone(), out.clone());
        let hit = memo.get(&key);
        memo_arm.reused.push(hit.as_ref().map_or(0, Vec::len));
        memo_arm.outputs.push(hit);
    }

    let arms = vec![no_kv, kv_arm, cold, warm, store_arm, memo_arm];
    let divergences = divergences(&arms, &reference, prompts);
    Ok(ParityReport {
        prompts: prompts.to_vec(),
        max_new,
        reference,
        arms,
        divergences,
    })
}

/// Every place an arm's output differs from the reference, with the first
/// differing output position.
fn divergences(arms: &[Arm], reference: &[Vec<u32>], prompts: &[Vec<i32>]) -> Vec<String> {
    let mut out = Vec::new();
    for arm in arms {
        for (i, (got, want)) in arm.outputs.iter().zip(reference).enumerate() {
            let Some(got) = got else { continue };
            if got != want {
                let at = got
                    .iter()
                    .zip(want)
                    .position(|(a, b)| a != b)
                    .unwrap_or(got.len().min(want.len()));
                out.push(format!(
                    "{}: prompt {i} ({} tokens) diverges from kv_cache at output token {at}: got {:?}, want {:?}",
                    arm.name,
                    prompts.get(i).map_or(0, Vec::len),
                    got,
                    want
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> Result<std::path::PathBuf, Error> {
        let d =
            std::env::temp_dir().join(format!("peregrine_parity_{}_{}", std::process::id(), tag));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        std::fs::create_dir_all(&d)?;
        Ok(d)
    }

    fn check(report: &ParityReport, must_exercise: &[&str]) {
        assert!(
            report.passed(),
            "parity divergences:\n{}",
            report.divergences.join("\n")
        );
        assert!(
            report.reference.iter().all(|r| !r.is_empty()),
            "the reference must decode something"
        );
        for name in must_exercise {
            let arm = report.arms.iter().find(|a| a.name == *name);
            assert!(
                arm.is_some_and(Arm::exercised),
                "arm {name} never engaged its reuse path: {arm:?}"
            );
        }
    }

    #[test]
    fn glm_tiny_greedy_output_is_identical_with_every_cache_on_and_off() -> Result<(), Error> {
        let d = scratch("glm")?;
        let model_dir = d.join("model");
        peregrine_model::testkit::build_tiny_model(&model_dir)?;
        let report = run(&model_dir, &default_prompts(32), 6, &d)?;
        check(
            &report,
            &[
                "no_kv_cache",
                "kv_cache",
                "engine_cold",
                "engine_prefix_cache",
                "kvstore_restore",
                "memo",
            ],
        );
        // The short prompt is below the prefix cache's 64-token floor, so its
        // warm run must report no reuse — the canary does not overclaim.
        let warm = report.arms.iter().find(|a| a.name == "engine_prefix_cache");
        assert_eq!(warm.map(|a| a.reused[0]), Some(0));
        assert!(
            warm.is_some_and(|a| a.reused[1] > 0 && a.reused[2] > 0),
            "{warm:?}"
        );
        let v = report.to_json();
        assert_eq!(v["pass"], json!(true));
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn qwen_tiny_greedy_output_is_identical_with_every_cache_on_and_off() -> Result<(), Error> {
        let d = scratch("qwen")?;
        let model_dir = d.join("model");
        peregrine_model::testkit::build_tiny_qwen_model(&model_dir, 0x0A1)?;
        let vocab = Model::load(&model_dir)?.cfg.vocab as usize;
        let report = run(&model_dir, &default_prompts(vocab), 6, &d)?;
        // Dense GQA keeps per-position KV, so every reuse path applies.
        check(
            &report,
            &[
                "no_kv_cache",
                "kv_cache",
                "engine_cold",
                "engine_prefix_cache",
                "kvstore_restore",
                "memo",
            ],
        );
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn hybrid_tiny_recurrent_state_decodes_identically_with_and_without_kv_reuse(
    ) -> Result<(), Error> {
        // The recurrent arch disables the prefix cache and disk store (its
        // context is a point state); the arms that remain must still agree,
        // and the disabled ones must say they never engaged.
        let d = scratch("hybrid")?;
        let model_dir = d.join("model");
        peregrine_model::testkit::build_tiny_hybrid_model(&model_dir, 45)?;
        let vocab = Model::load(&model_dir)?.cfg.vocab as usize;
        let report = run(&model_dir, &default_prompts(vocab), 5, &d)?;
        check(&report, &["no_kv_cache", "kv_cache", "engine_cold", "memo"]);
        for name in ["engine_prefix_cache", "kvstore_restore"] {
            let arm = report.arms.iter().find(|a| a.name == name);
            assert!(
                arm.is_some_and(|a| !a.exercised()),
                "{name} cannot engage on a recurrent arch: {arm:?}"
            );
        }
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn a_divergent_arm_is_reported_with_its_first_differing_token() {
        // The comparison itself, with no model: a canary that cannot fail
        // proves nothing.
        let arms = vec![
            Arm {
                name: "kv_cache",
                outputs: vec![Some(vec![4, 5, 6])],
                reused: vec![0],
            },
            Arm {
                name: "memo",
                outputs: vec![Some(vec![4, 9, 6])],
                reused: vec![3],
            },
            Arm {
                name: "kvstore_restore",
                outputs: vec![None],
                reused: vec![0],
            },
        ];
        let d = divergences(&arms, &[vec![4, 5, 6]], &[vec![1, 2]]);
        assert_eq!(d.len(), 1, "{d:?}");
        assert!(
            d[0].starts_with("memo: prompt 0 (2 tokens) diverges from kv_cache at output token 1"),
            "{d:?}"
        );
        // A shorter output diverges where it ends.
        let short = vec![Arm {
            name: "engine_cold",
            outputs: vec![Some(vec![4, 5])],
            reused: vec![0],
        }];
        let d = divergences(&short, &[vec![4, 5, 6]], &[vec![1]]);
        assert!(d[0].contains("at output token 2"), "{d:?}");
        let report = ParityReport {
            prompts: vec![],
            max_new: 3,
            reference: vec![],
            arms,
            divergences: d,
        };
        assert!(!report.passed());
        assert_eq!(report.to_json()["pass"], json!(false));
        let not_engaged = Arm {
            name: "engine_prefix_cache",
            outputs: vec![Some(vec![1])],
            reused: vec![0],
        };
        assert!(
            !not_engaged.exercised(),
            "a reuse arm with no reuse is not exercised"
        );
    }
}
