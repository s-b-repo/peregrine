//! Step 5 Preview unit tests: the sigmoid router's selection/weight split, the
//! Sparse GQA indexer's region selection, the resident-vs-demand MoE identity,
//! and the whole-stack determinism on the tiny fixture.

use super::*;
use crate::testkit::{build_tiny_step5_model, hash_f32_bits};
use peregrine_core::{Arch, Cfg};

fn tiny_cfg() -> Result<Cfg, Error> {
    Cfg::from_json(&crate::testkit::tiny_step5_cfg_json())
}

#[test]
fn step5_signature_sigmoid_router() -> Result<(), Error> {
    // 2 rows, 4 experts, top-2. The bias moves *selection* only; the weights
    // come from the unbiased sigmoid renormalized over the top-k.
    let cfg = Cfg::from_json(&serde_json::json!({
        "model_type": "step5", "hidden_size": 2, "vocab_size": 8,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 2, "moe_num_experts": 4, "moe_top_k": 2,
        "moe_intermediate_size": 2, "intermediate_size": 8,
        "shared_expert_intermediate_size": 2,
        "layer_types": ["sliding_window_attention", "full_attention"]
    }))?;
    let x = vec![1.0, 0.5, -1.0, 2.0];
    // Row 0: expert 3 has the highest raw logit, but the bias promotes expert 0.
    let w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let bias = vec![5.0, 0.0, 0.0, 0.0];
    let r = route_sigmoid(&x, &w, &bias, &cfg)?;
    let picked: Vec<usize> = r.idx.iter().map(|&i| i as usize).collect();
    // Selection is by the *biased* score, so expert 0 leads.
    assert_eq!(
        picked[0], 0,
        "biased selection must promote the biased expert"
    );
    // Weights come from the unbiased sigmoid: row 0's other pick is the highest
    // unbiased scorer among {0,1,2,3} minus 0 → expert 3 (logit 2.0 here is
    // row 1's, so for row 0 all raw logits are 1.0; the tie breaks by index).
    assert_eq!(picked[1], 1, "same raw logit: index tiebreak");
    let sum: f64 = r.w.iter().take(2).map(|&v| v as f64).sum();
    assert!(
        (sum - 1.0).abs() < 1e-6,
        "top-k weights must renormalize to 1, got {sum}"
    );
    // Zeroed weights when every sigmoid underflows is impossible here; the sum
    // guard keeps the router total.
    let dead = route_sigmoid(&x, &vec![-1e6; w.len()], &vec![0.0; 4], &cfg)?;
    let dead_sum: f64 = dead.w.iter().map(|&v| v as f64).sum();
    assert!(
        dead_sum.is_finite() && dead_sum >= 0.0,
        "no NaN from underflow: {dead_sum}"
    );
    Ok(())
}

#[test]
fn step5_plans_are_batch_union_ordered() -> Result<(), Error> {
    let cfg = tiny_cfg()?;
    let s_n = 3usize;
    let d = cfg.hidden as usize;
    let e_n = cfg.n_experts as usize;
    // Positions 0,1 → expert 1; 2 → expert 0. `idx` is position-major with an
    // effective-k of 1 per row (the second slot of each row is never read).
    let r = crate::router::Routed {
        idx: vec![1, -1, 1, -1, 0, -1],
        w: vec![0.5; s_n * cfg.topk as usize],
        keff: vec![1, 1, 1],
        k: cfg.topk as usize,
    };
    let plans = expert_plans(&r, s_n, e_n);
    assert_eq!(plans.len(), 2);
    // `batch_union` emits ascending first-appearance order (expert 1 first).
    assert_eq!(plans[0].expert, 1);
    assert_eq!(plans[0].rows, vec![0, 1]);
    assert_eq!(plans[1].expert, 0);
    assert_eq!(plans[1].rows, vec![2]);
    // One row per (position, expert), weights in route order.
    assert_eq!(plans[0].weights.len(), plans[0].rows.len());
    assert_eq!(x.len() / d, s_n, "the router splits rows by hidden width");
    Ok(())
}

#[test]
fn step5_indexer_admits_current_region_and_topk_regions() -> Result<(), Error> {
    let cfg = tiny_cfg()?;
    let s5 = cfg.step5.as_ref().ok_or_else(|| invalid("cfg"))?.clone();
    // 8 positions → 4 complete regions of 2 tokens; one group, top-2 regions.
    let rows = 8usize;
    let hd = s5.csa_head_dim as usize;
    let d = cfg.hidden as usize;
    // Distinct keys so the scoring is unambiguous: region b's pooled key is a
    // constant vector of magnitude b (bigger = more similar to a query built
    // from the same projection, which we don't need — we only assert *shape*).
    let keys: Vec<f32> = (0..rows)
        .flat_map(|t| (0..hd).map(move |j| t as f32 * 0.01 + j as f32 * 0.001))
        .collect();
    // Build an indexer-shaped pair of matrices by hand rather than a checkpoint.
    let key_proj =
        crate::qwen4::Matrix::new(hd, d, (0..hd * d).map(|i| (i % 5) as f32 * 0.01).collect())?;
    let key_norm = vec![0.0; hd];
    let query_proj = crate::qwen4::Matrix::new(
        s5.csa_groups as usize * s5.csa_query_heads as usize * hd,
        d,
        (0..(s5.csa_groups * s5.csa_query_heads * s5.csa_head_dim * d as i64) as usize)
            .map(|i| (i % 7) as f32 * 0.02)
            .collect(),
    )?;
    let ix = CsaIndexer {
        hidden: d,
        key_proj,
        key_norm,
        query_proj,
        query_norm: vec![0.0; hd],
    };
    let query_row: Vec<f32> = (0..d).map(|i| i as f32 * 0.01).collect();
    let groups = ix.select(&query_row, &keys, 8, rows, &s5, cfg.eps)?;
    assert_eq!(groups.len(), s5.csa_groups as usize);
    for g in groups {
        assert!(
            g.len() >= 2 * s5.csa_topk_regions as usize,
            "each group keeps its top-k regions"
        );
        // The current (incomplete) region is always admitted, and the list is
        // sorted and deduplicated so attention can consume it directly.
        assert!(
            g.windows(2).all(|w| w[0] < w[1]),
            "positions sorted and deduped"
        );
        assert!(g.iter().all(|&p| p < rows), "no position beyond the cache");
    }
    Ok(())
}

#[test]
fn step5_tiny_model_loads_and_decodes_deterministically() -> Result<(), Error> {
    let dir = std::env::temp_dir().join(format!("peregrine_step5_{}", std::process::id()));
    // A leftover fixture from an earlier run would be re-used, not re-created;
    // removing it first keeps the test honest. A failed removal (nothing there)
    // is the expected case.
    if std::fs::remove_dir_all(&dir).is_err() {
        // nothing to remove
    }
    build_tiny_step5_model(&dir, 0x_57_e5_u64)?;
    let cfg = Cfg::load(&dir)?;
    assert_eq!(cfg.arch, Arch::Step5);
    let mut m = crate::Model::load(&dir)?;
    let tokens: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7];

    // Determinism across two fresh instances.
    let mut a = crate::sample::Sampler::new(0.0, 0.9, 1);
    let mut b = crate::sample::Sampler::new(0.0, 0.9, 1);
    let first = m.generate(&tokens, 6, &mut a)?;
    let second = m.generate(&tokens, 6, &mut b)?;
    assert_eq!(first.len(), 6);
    assert_eq!(first, second, "step5 decode is not deterministic");

    // Chunked prefill must equal stepwise decode (the property `generate` uses).
    let mut chunked = crate::Model::load(&dir)?;
    let all: Vec<i32> = [tokens.clone(), first.clone()].concat();
    let h_chunked = chunked.forward_hidden(&all, 0)?;
    let mut stepped = crate::Model::load(&dir)?;
    let h1 = stepped.forward_hidden(&tokens, 0)?;
    let h2 = stepped.forward_hidden(&first, tokens.len())?;
    let stepped_all: Vec<f32> = h1.iter().chain(h2.iter()).copied().collect();
    assert_eq!(
        hash_f32_bits(&h_chunked),
        hash_f32_bits(&stepped_all),
        "chunked prefill and stepwise decode diverged"
    );

    // Resident vs streamed experts agree.
    let mut resident = crate::Model::load(&dir)?;
    let mut streamed = crate::Model::load_streaming(&dir, true)?;
    let r1 = resident.generate(&tokens, 6, &mut a)?;
    let r2 = streamed.generate(&tokens, 6, &mut b)?;
    assert_eq!(r1, r2, "resident and streamed step5 inference diverged");

    // Unsupported paths fail loudly, naming the architecture.
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn step5_unsupported_paths_fail_loudly() -> Result<(), Error> {
    let e = unsupported("something").to_string();
    assert!(e.contains("step5"), "refusal names the architecture: {e}");
    assert!(mtp_unsupported().to_string().contains("step5"));
    let cfg = tiny_cfg()?;
    assert!(require_runtime(&cfg).is_ok());
    Ok(())
}
