//! Synthetic-model generation — build a tiny GLM-5.2-shaped model directory
//! (config.json + int4/int8 `model.safetensors`) with random weights, using
//! only `peregrine_core::pack` (no torch/numpy). Used by tests and the `peregrine-engine`
//! demo mode to exercise loading + the full forward end-to-end.

use peregrine_core::pack::{f32_bytes, quant_i4, quant_i8, write_safetensors, Blob};
use peregrine_core::{Cfg, Error};
use std::path::Path;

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

/// The tiny GLM-5.2-shaped config: 3 layers (1 dense + 2 sparse MoE).
pub fn tiny_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "hidden_size": 16, "num_hidden_layers": 3, "num_attention_heads": 2,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
        "intermediate_size": 8, "first_k_dense_replace": 1, "q_lora_rank": 12,
        "kv_lora_rank": 8, "qk_nope_head_dim": 4, "qk_rope_head_dim": 4,
        "v_head_dim": 6, "n_shared_experts": 1, "vocab_size": 32, "n_group": 1,
        "topk_group": 1, "rope_parameters": {"rope_theta": 10000.0}, "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 2.5, "norm_topk_prob": true, "index_topk": 4096
    })
}

/// [`tiny_cfg_json`] with the DSA lightning indexer configured: two heads of
/// width 4, keeping the top `topk` keys.
///
/// A *separate* config rather than a flag on the shared one, because
/// `index_topk` here is deliberately tiny — small enough that a handful of
/// prompt tokens crosses it and the sparse path actually engages. The shared
/// tiny model keeps 4096, which no test prompt will ever exceed.
#[cfg(test)]
pub(crate) fn tiny_indexer_cfg_json(topk: i64) -> serde_json::Value {
    let mut v = tiny_cfg_json();
    if let Some(o) = v.as_object_mut() {
        o.insert("index_n_heads".into(), serde_json::json!(2));
        o.insert("index_head_dim".into(), serde_json::json!(4));
        o.insert("index_topk".into(), serde_json::json!(topk));
    }
    v
}

/// Write a tiny random model into `dir`, seeded by `seed` for reproducibility.
pub fn build_tiny_model_seeded(dir: &Path, seed: u64) -> Result<(), Error> {
    build_tiny_model_cfg(dir, seed, tiny_cfg_json())
}

/// A tiny model that also carries DSA indexer tensors, keeping the top `topk`
/// keys. Separate from [`build_tiny_model_seeded`] so the several hundred tests
/// built on the shared fixture keep loading a checkpoint *without* an indexer —
/// the state a real laptop-converted container is in.
#[cfg(test)]
pub(crate) fn build_tiny_model_with_indexer(dir: &Path, seed: u64, topk: i64) -> Result<(), Error> {
    build_tiny_model_cfg(dir, seed, tiny_indexer_cfg_json(topk))
}

/// Write a tiny random model for an arbitrary tiny config.
fn build_tiny_model_cfg(dir: &Path, seed: u64, cfg_json: serde_json::Value) -> Result<(), Error> {
    let cfg: Cfg = Cfg::from_json(&cfg_json)?;
    let mut r = Lcg(seed);
    let rnd = |n: usize, r: &mut Lcg| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
    let (d, h) = (cfg.hidden as usize, cfg.n_heads as usize);
    let (qkh, vh) = (cfg.qk_head as usize, cfg.v_head as usize);
    let (ql, kvl, qkr, qkn) = (
        cfg.q_lora as usize,
        cfg.kv_lora as usize,
        cfg.qk_rope as usize,
        cfg.qk_nope as usize,
    );
    let vocab = cfg.vocab as usize;

    let mut blobs = Vec::new();
    let w4 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i4(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, (i.div_ceil(2)) as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    let wf = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
        let v: Vec<f32> = (0..n).map(|_| 1.0 + r.f() * 0.1).collect();
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![n as i64],
            f32_bytes(&v),
        ));
    };

    // embed + lm_head (int8) + final norm
    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "model.embed_tokens.weight",
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        "model.embed_tokens.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "lm_head.weight",
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        "lm_head.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    wf(&mut blobs, "model.norm.weight", d, &mut r);

    // layers 0..n_layers are the main stack; layer n_layers is the MTP head layer.
    for i in 0..=cfg.n_layers as usize {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        wf(&mut blobs, &p("input_layernorm.weight"), d, &mut r);
        wf(&mut blobs, &p("post_attention_layernorm.weight"), d, &mut r);
        w4(&mut blobs, &p("self_attn.q_a_proj.weight"), ql, d, &mut r);
        wf(&mut blobs, &p("self_attn.q_a_layernorm.weight"), ql, &mut r);
        w4(
            &mut blobs,
            &p("self_attn.q_b_proj.weight"),
            h * qkh,
            ql,
            &mut r,
        );
        w4(
            &mut blobs,
            &p("self_attn.kv_a_proj_with_mqa.weight"),
            kvl + qkr,
            d,
            &mut r,
        );
        wf(
            &mut blobs,
            &p("self_attn.kv_a_layernorm.weight"),
            kvl,
            &mut r,
        );
        w4(
            &mut blobs,
            &p("self_attn.kv_b_proj.weight"),
            h * (qkn + vh),
            kvl,
            &mut r,
        );
        w4(&mut blobs, &p("self_attn.o_proj.weight"), d, h * vh, &mut r);
        if i < cfg.first_dense as usize {
            let di = cfg.dense_inter as usize;
            w4(&mut blobs, &p("mlp.gate_proj.weight"), di, d, &mut r);
            w4(&mut blobs, &p("mlp.up_proj.weight"), di, d, &mut r);
            w4(&mut blobs, &p("mlp.down_proj.weight"), d, di, &mut r);
        } else {
            let (e_n, mi, si) = (
                cfg.n_experts as usize,
                cfg.moe_inter as usize,
                (cfg.moe_inter * cfg.n_shared) as usize,
            );
            let rw = rnd(e_n * d, &mut r);
            blobs.push(Blob::new(
                p("mlp.gate.weight"),
                "F32",
                vec![e_n as i64, d as i64],
                f32_bytes(&rw),
            ));
            let rb: Vec<f32> = (0..e_n).map(|_| r.f() * 0.1).collect();
            blobs.push(Blob::new(
                p("mlp.gate.e_score_correction_bias"),
                "F32",
                vec![e_n as i64],
                f32_bytes(&rb),
            ));
            w4(
                &mut blobs,
                &p("mlp.shared_experts.gate_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("mlp.shared_experts.up_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("mlp.shared_experts.down_proj.weight"),
                d,
                si,
                &mut r,
            );
            for e in 0..e_n {
                let pe = |s: &str| format!("model.layers.{i}.mlp.experts.{e}.{s}");
                w4(&mut blobs, &pe("gate_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &pe("up_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &pe("down_proj.weight"), d, mi, &mut r);
            }
        }
        // DSA lightning indexer, when the config configures one. Same tensor
        // names the real converter emits with `--indexer`, so `IndexerWeights`
        // is loaded by the production path rather than a test-only shortcut.
        if cfg.index_nh > 0 && cfg.index_hd > 0 {
            let (inh, ihd) = (cfg.index_nh as usize, cfg.index_hd as usize);
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.wq_b"),
                inh * ihd,
                ql,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.wk"),
                ihd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.weights_proj"),
                inh,
                d,
                &mut r,
            );
            wf(
                &mut blobs,
                &p("self_attn.indexer.k_norm.weight"),
                ihd,
                &mut r,
            );
            let kb: Vec<f32> = (0..ihd).map(|_| r.f() * 0.1).collect();
            blobs.push(Blob::new(
                p("self_attn.indexer.k_norm.bias"),
                "F32",
                vec![ihd as i64],
                f32_bytes(&kb),
            ));
        }
        // the MTP head layer also carries the embed/hidden projection + norms.
        if i == cfg.n_layers as usize {
            w4(&mut blobs, &p("eh_proj.weight"), d, 2 * d, &mut r);
            wf(&mut blobs, &p("enorm.weight"), d, &mut r);
            wf(&mut blobs, &p("hnorm.weight"), d, &mut r);
            wf(&mut blobs, &p("shared_head.norm.weight"), d, &mut r);
        }
    }

    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
    write_safetensors(dir, &blobs)?;
    Ok(())
}

/// Convenience: build the tiny model with the default seed.
/// Write a directory with a valid but tensor-free safetensors pair, for tests
/// that need a borrowable `SafeTensors` and never read from it.
#[cfg(test)]
pub(crate) fn write_empty_safetensors(dir: &Path) -> Result<(), Error> {
    peregrine_core::pack::write_safetensors(dir, &[]).map_err(Error::Io)
}

pub fn build_tiny_model(dir: &Path) -> Result<(), Error> {
    build_tiny_model_seeded(dir, 0xC0FFEE)
}

/// Tiny model with an explicit vocabulary size (everything else identical to
/// [`build_tiny_model`]). For serve tests that pair the fixture model with
/// the real GPT-2 tokenizer (vocab 50257): the model/embed/lm_head must span
/// that vocabulary or every real token id is out-of-range for it.
pub fn build_tiny_model_with_vocab(dir: &Path, vocab: i64) -> Result<(), Error> {
    let mut cj = tiny_cfg_json();
    if let Some(o) = cj.as_object_mut() {
        o.insert("vocab_size".into(), serde_json::json!(vocab));
    }
    build_tiny_model_cfg(dir, 0xC0FFEE, cj)
}

/// The tiny GLM-5.3-Flash-shaped config: the multimodal wrapper nesting, a
/// KDA/DSA hybrid schedule (3 KDA + 1 DSA over 4 layers, like the real 3:1),
/// one dense-prefix layer, the k-pool indexer, mHC hyper-connections and the
/// SwiGLU clamp — every Glm5Next mechanism at toy dims.
pub fn tiny_glm53_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text",
            "vocab_size": 32, "hidden_size": 16,
            "num_hidden_layers": 4, "num_attention_heads": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 8, "intermediate_size": 8,
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "layer_types": ["linear_attention", "linear_attention",
                            "deepseek_sparse_attention", "linear_attention"],
            "indexer_types": ["full", "full", "full", "full"],
            "q_lora_rank": 12, "kv_lora_rank": 8,
            "qk_nope_head_dim": 4, "qk_rope_head_dim": 0, "v_head_dim": 4,
            "n_shared_experts": 1, "n_group": 1, "topk_group": 1,
            "norm_topk_prob": true, "routed_scaling_factor": 2.5,
            "rms_norm_eps": 1e-5, "swiglu_limit": 10.0,
            "linear_attn_config": {"num_heads": 2, "head_dim": 4,
                                   "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
            "index_topk": 8, "index_n_heads": 2, "index_head_dim": 4,
            "index_kpool": 4, "index_kpool_always_select_tail": true,
            "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "mhc": true,
            "eos_token_id": 0
        }
    })
}

/// [`tiny_glm53_cfg_json`] with the indexer's keep budget overridden — small
/// enough that a handful of prompt tokens crosses it and the k-pool sparse
/// path actually engages (`topk` must stay a multiple of `index_kpool` 4).
#[cfg(test)]
pub(crate) fn tiny_glm53_indexer_cfg_json(topk: i64) -> serde_json::Value {
    let mut v = tiny_glm53_cfg_json();
    v["text_config"]["index_topk"] = serde_json::json!(topk);
    v
}

/// Write a tiny random GLM-5.3-Flash-shaped model into `dir`, emitting exactly
/// the container contract `peregrine-import-hf` produces for `glm5_next`: the
/// GLM `model.` stem (the importer renames `model.language_model.`), int4 +
/// `.qs` big projections, **int8** + `.qs` gate-critical matrices (hc `fn`,
/// KDA `f_*`/`g_*`/`b`, the k-pool compress gate), F32 norms/vectors, and the
/// GLM-dialect MTP head layer at index `n_layers` (DSA + sparse, no hc).
pub fn build_tiny_glm53_model(dir: &Path, seed: u64) -> Result<(), Error> {
    build_tiny_glm53_model_cfg(dir, seed, tiny_glm53_cfg_json())
}

/// [`build_tiny_glm53_model`] for an arbitrary tiny Glm5Next config.
pub(crate) fn build_tiny_glm53_model_cfg(
    dir: &Path,
    seed: u64,
    cfg_json: serde_json::Value,
) -> Result<(), Error> {
    let cfg: Cfg = Cfg::from_json(&cfg_json)?;
    let mut r = Lcg(seed);
    let rnd = |n: usize, r: &mut Lcg| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
    let (d, h) = (cfg.hidden as usize, cfg.n_heads as usize);
    let (qkh, vh) = (cfg.qk_head as usize, cfg.v_head as usize);
    let (ql, kvl, qkr, qkn) = (
        cfg.q_lora as usize,
        cfg.kv_lora as usize,
        cfg.qk_rope as usize,
        cfg.qk_nope as usize,
    );
    let (lh, ld, taps) = (
        cfg.lin_k_heads as usize,
        cfg.lin_k_dim as usize,
        cfg.lin_conv_k as usize,
    );
    let lqkv = lh * ld;
    let hc = cfg.hc_mult.max(1) as usize;
    let vocab = cfg.vocab as usize;

    let mut blobs = Vec::new();
    let w4 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i4(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, (i.div_ceil(2)) as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    let w8 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i8(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, i as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    let wf = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
        let v: Vec<f32> = (0..n).map(|_| 1.0 + r.f() * 0.1).collect();
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![n as i64],
            f32_bytes(&v),
        ));
    };
    let wraw = |blobs: &mut Vec<Blob>, name: &str, v: &[f32], shape: Vec<i64>| {
        blobs.push(Blob::new(name.to_string(), "F32", shape, f32_bytes(v)));
    };

    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "model.embed_tokens.weight",
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        "model.embed_tokens.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "lm_head.weight",
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        "lm_head.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    wf(&mut blobs, "model.norm.weight", d, &mut r);

    // layers 0..n_layers are the main stack; layer n_layers is the MTP head
    // layer — DSA whatever the schedule would say, sparse, and hc-free.
    for i in 0..=cfg.n_layers as usize {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        let is_mtp = i == cfg.n_layers as usize;
        let full = is_mtp || cfg.full_attn.get(i).copied().unwrap_or(false);
        wf(&mut blobs, &p("input_layernorm.weight"), d, &mut r);
        wf(&mut blobs, &p("post_attention_layernorm.weight"), d, &mut r);
        if full {
            w4(&mut blobs, &p("self_attn.q_a_proj.weight"), ql, d, &mut r);
            wf(&mut blobs, &p("self_attn.q_a_layernorm.weight"), ql, &mut r);
            w4(
                &mut blobs,
                &p("self_attn.q_b_proj.weight"),
                h * qkh,
                ql,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.kv_a_proj_with_mqa.weight"),
                kvl + qkr,
                d,
                &mut r,
            );
            wf(
                &mut blobs,
                &p("self_attn.kv_a_layernorm.weight"),
                kvl,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.kv_b_proj.weight"),
                h * (qkn + vh),
                kvl,
                &mut r,
            );
            w4(&mut blobs, &p("self_attn.o_proj.weight"), d, h * vh, &mut r);
            // DSA indexer with the k-pool compressor.
            let (inh, ihd) = (cfg.index_nh as usize, cfg.index_hd as usize);
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.wq_b"),
                inh * ihd,
                ql,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.wk"),
                ihd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.indexer_projections.weights_proj"),
                inh,
                d,
                &mut r,
            );
            wf(
                &mut blobs,
                &p("self_attn.indexer.k_norm.weight"),
                ihd,
                &mut r,
            );
            let kb: Vec<f32> = (0..ihd).map(|_| r.f() * 0.1).collect();
            wraw(
                &mut blobs,
                &p("self_attn.indexer.k_norm.bias"),
                &kb,
                vec![ihd as i64],
            );
            let kp = cfg.index_kpool as usize;
            w8(
                &mut blobs,
                &p("self_attn.indexer.index_kpool_compress_gate"),
                ihd,
                d,
                &mut r,
            );
            let ape: Vec<f32> = (0..kp * ihd).map(|_| r.f() * 0.1).collect();
            wraw(
                &mut blobs,
                &p("self_attn.indexer.index_kpool_compress_ape"),
                &ape,
                vec![kp as i64, ihd as i64],
            );
        } else {
            w4(&mut blobs, &p("self_attn.q_proj.weight"), lqkv, d, &mut r);
            w4(&mut blobs, &p("self_attn.k_proj.weight"), lqkv, d, &mut r);
            w4(&mut blobs, &p("self_attn.v_proj.weight"), lqkv, d, &mut r);
            for t in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                let conv = rnd(lqkv * taps, &mut r);
                wraw(
                    &mut blobs,
                    &p(&format!("self_attn.{t}.weight")),
                    &conv,
                    vec![lqkv as i64, 1, taps as i64],
                );
            }
            w8(&mut blobs, &p("self_attn.f_a_proj.weight"), ld, d, &mut r);
            w8(
                &mut blobs,
                &p("self_attn.f_b_proj.weight"),
                lqkv,
                ld,
                &mut r,
            );
            let dtb: Vec<f32> = (0..lqkv).map(|_| r.f() * 0.5).collect();
            wraw(&mut blobs, &p("self_attn.dt_bias"), &dtb, vec![lqkv as i64]);
            let a_log: Vec<f32> = (0..lh).map(|_| r.f() * 0.5).collect();
            wraw(&mut blobs, &p("self_attn.A_log"), &a_log, vec![lh as i64]);
            w8(&mut blobs, &p("self_attn.b_proj.weight"), lh, d, &mut r);
            w8(&mut blobs, &p("self_attn.g_a_proj.weight"), ld, d, &mut r);
            w8(
                &mut blobs,
                &p("self_attn.g_b_proj.weight"),
                lqkv,
                ld,
                &mut r,
            );
            wf(&mut blobs, &p("self_attn.o_norm.weight"), ld, &mut r);
            w4(&mut blobs, &p("self_attn.o_proj.weight"), d, lqkv, &mut r);
        }
        // mHC hyper-connections on main-stack layers only.
        if !is_mtp {
            let mix = (2 + hc) * hc;
            for site in ["attn", "ffn"] {
                w8(
                    &mut blobs,
                    &p(&format!("hc_{site}_fn")),
                    mix,
                    hc * d,
                    &mut r,
                );
                let base: Vec<f32> = (0..mix).map(|_| r.f() * 0.5).collect();
                wraw(
                    &mut blobs,
                    &p(&format!("hc_{site}_base")),
                    &base,
                    vec![mix as i64],
                );
                let scale: Vec<f32> = (0..3).map(|_| 1.0 + r.f() * 0.1).collect();
                wraw(&mut blobs, &p(&format!("hc_{site}_scale")), &scale, vec![3]);
            }
        }
        if i < cfg.first_dense as usize {
            let di = cfg.dense_inter as usize;
            w4(&mut blobs, &p("mlp.gate_proj.weight"), di, d, &mut r);
            w4(&mut blobs, &p("mlp.up_proj.weight"), di, d, &mut r);
            w4(&mut blobs, &p("mlp.down_proj.weight"), d, di, &mut r);
        } else {
            let (e_n, mi, si) = (
                cfg.n_experts as usize,
                cfg.moe_inter as usize,
                (cfg.moe_inter * cfg.n_shared) as usize,
            );
            let rw = rnd(e_n * d, &mut r);
            blobs.push(Blob::new(
                p("mlp.gate.weight"),
                "F32",
                vec![e_n as i64, d as i64],
                f32_bytes(&rw),
            ));
            let rb: Vec<f32> = (0..e_n).map(|_| r.f() * 0.1).collect();
            blobs.push(Blob::new(
                p("mlp.gate.e_score_correction_bias"),
                "F32",
                vec![e_n as i64],
                f32_bytes(&rb),
            ));
            w4(
                &mut blobs,
                &p("mlp.shared_experts.gate_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("mlp.shared_experts.up_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("mlp.shared_experts.down_proj.weight"),
                d,
                si,
                &mut r,
            );
            for e in 0..e_n {
                let pe = |s: &str| format!("model.layers.{i}.mlp.experts.{e}.{s}");
                w4(&mut blobs, &pe("gate_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &pe("up_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &pe("down_proj.weight"), d, mi, &mut r);
            }
        }
        if is_mtp {
            w4(&mut blobs, &p("eh_proj.weight"), d, 2 * d, &mut r);
            wf(&mut blobs, &p("enorm.weight"), d, &mut r);
            wf(&mut blobs, &p("hnorm.weight"), d, &mut r);
            wf(&mut blobs, &p("shared_head.norm.weight"), d, &mut r);
        }
    }

    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
    write_safetensors(dir, &blobs)?;
    Ok(())
}

/// The tiny classic-Qwen3 (dense GQA) config — Track C's GQA core fixture.
/// Dims mirror `peregrine_core::config`'s tests and C2's importer fixture.
pub fn tiny_qwen_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3", "vocab_size": 32, "hidden_size": 16,
        "intermediate_size": 8, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "eos_token_id": 0
    })
}

/// The tiny Qwen3.5-hybrid config: 3 layers (linear, linear, full), the
/// output-gated attention, partial rotary 0.25 — every hybrid mechanism at toy
/// dims. Kept in sync with the config tests and C2's importer fixture.
pub fn tiny_hybrid_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 8,
            "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4, "attn_output_gate": true,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
            "rms_norm_eps": 1e-6, "eos_token_id": 0
        }
    })
}

/// A dense-GQA config at caller-chosen width — the fixture for tests whose
/// *numerics* must be representative rather than merely structural. The 16-wide
/// [`tiny_qwen_cfg_json`] exercises every code path but sits inside a single
/// WMMA tile, where edge handling and short accumulations make GPU/CPU
/// agreement look worse than it is at real widths.
pub fn sized_qwen_cfg_json(
    hidden: i64,
    inter: i64,
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
) -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3", "vocab_size": 32, "hidden_size": hidden,
        "intermediate_size": inter, "num_hidden_layers": 2,
        "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "eos_token_id": 0
    })
}

/// [`sized_qwen_cfg_json`] written to disk as a loadable model.
pub fn build_sized_qwen_model(
    dir: &Path,
    seed: u64,
    cfg_json: serde_json::Value,
) -> Result<(), Error> {
    build_tiny_gqa_family(dir, seed, cfg_json)
}

/// A hybrid config at caller-chosen width. The 16-wide [`tiny_hybrid_cfg_json`]
/// exercises every code path structurally, but it is below the width at which
/// the device GEMV entry engages — so a GPU test built on it passes without the
/// device ever computing. Tests that must actually reach the kernel use this.
pub fn sized_hybrid_cfg_json(
    hidden: i64,
    inter: i64,
    head_dim: i64,
    lin_dim: i64,
) -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 32, "hidden_size": hidden, "intermediate_size": inter,
            "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": head_dim,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": lin_dim, "linear_value_head_dim": lin_dim,
            "linear_conv_kernel_dim": 4, "attn_output_gate": true,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
            "rms_norm_eps": 1e-6, "eos_token_id": 0
        }
    })
}

/// [`sized_hybrid_cfg_json`] written to disk as a loadable model.
pub fn build_sized_hybrid_model(
    dir: &Path,
    seed: u64,
    cfg_json: serde_json::Value,
) -> Result<(), Error> {
    build_tiny_gqa_family(dir, seed, cfg_json)
}

/// Write a tiny random dense-GQA (classic Qwen3) model into `dir`.
pub fn build_tiny_qwen_model(dir: &Path, seed: u64) -> Result<(), Error> {
    build_tiny_gqa_family(dir, seed, tiny_qwen_cfg_json())
}

/// Write a tiny random Qwen3.5-hybrid model into `dir`.
pub fn build_tiny_hybrid_model(dir: &Path, seed: u64) -> Result<(), Error> {
    build_tiny_gqa_family(dir, seed, tiny_hybrid_cfg_json())
}

/// [`build_tiny_hybrid_model`] plus a Qwen-dialect MTP head, for the tests that
/// need a *recurrent* checkpoint that can speculate.
///
/// Deliberately a separate entry point rather than a flag on the shared
/// fixture, for the same reason `build_tiny_model_with_indexer` is: every other
/// test on the hybrid fixture should keep loading a checkpoint where
/// `has_mtp()` is false, which is the state a converter without `--mtp`
/// produces and the one those tests were written against.
pub fn build_tiny_hybrid_model_with_mtp(dir: &Path, seed: u64) -> Result<(), Error> {
    build_tiny_gqa_family_inner(dir, seed, tiny_hybrid_cfg_json(), true)
}

/// Shared writer for the two Qwen-family fixtures: emits exactly the Track C
/// tensor contract (HF names verbatim, int4 + `.qs` matrices, float norms and
/// GDN scalars, int8 embed/lm_head) so the production loader is what the tests
/// exercise — no test-only naming.
fn build_tiny_gqa_family(dir: &Path, seed: u64, cfg_json: serde_json::Value) -> Result<(), Error> {
    build_tiny_gqa_family_inner(dir, seed, cfg_json, false)
}

/// [`build_tiny_gqa_family`], optionally emitting the `mtp.` head tensors.
fn build_tiny_gqa_family_inner(
    dir: &Path,
    seed: u64,
    cfg_json: serde_json::Value,
    mtp: bool,
) -> Result<(), Error> {
    let cfg: Cfg = Cfg::from_json(&cfg_json)?;
    let hybrid = cfg.arch == peregrine_core::Arch::HybridGdn;
    let mut r = Lcg(seed);
    let rnd = |n: usize, r: &mut Lcg| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
    let d = cfg.hidden as usize;
    let (nh, nkv, hd) = (
        cfg.n_heads as usize,
        cfg.n_kv_heads as usize,
        cfg.head_dim as usize,
    );
    let vocab = cfg.vocab as usize;
    let di = cfg.dense_inter as usize;

    let mut blobs = Vec::new();
    let w4 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i4(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, (i.div_ceil(2)) as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    let wf = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
        let v: Vec<f32> = (0..n).map(|_| 1.0 + r.f() * 0.1).collect();
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![n as i64],
            f32_bytes(&v),
        ));
    };

    let stem = if hybrid {
        "model.language_model"
    } else {
        "model"
    };
    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        format!("{stem}.embed_tokens.weight"),
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        format!("{stem}.embed_tokens.weight.qs"),
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    let w = rnd(vocab * d, &mut r);
    let (q, s) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "lm_head.weight".to_string(),
        "U8",
        vec![vocab as i64, d as i64],
        q,
    ));
    blobs.push(Blob::new(
        "lm_head.weight.qs".to_string(),
        "F32",
        vec![vocab as i64],
        f32_bytes(&s),
    ));
    wf(&mut blobs, &format!("{stem}.norm.weight"), d, &mut r);

    for i in 0..cfg.n_layers as usize {
        let p = |s: &str| format!("{stem}.layers.{i}.{s}");
        wf(&mut blobs, &p("input_layernorm.weight"), d, &mut r);
        wf(&mut blobs, &p("post_attention_layernorm.weight"), d, &mut r);
        let full = !hybrid || cfg.full_attn.get(i).copied().unwrap_or(false);
        if full {
            let q_rows = if cfg.attn_gate { 2 * nh * hd } else { nh * hd };
            w4(&mut blobs, &p("self_attn.q_proj.weight"), q_rows, d, &mut r);
            w4(
                &mut blobs,
                &p("self_attn.k_proj.weight"),
                nkv * hd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.v_proj.weight"),
                nkv * hd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.o_proj.weight"),
                d,
                nh * hd,
                &mut r,
            );
            wf(&mut blobs, &p("self_attn.q_norm.weight"), hd, &mut r);
            wf(&mut blobs, &p("self_attn.k_norm.weight"), hd, &mut r);
        } else {
            let (kh, vh, kd, vd, taps) = (
                cfg.lin_k_heads as usize,
                cfg.lin_v_heads as usize,
                cfg.lin_k_dim as usize,
                cfg.lin_v_dim as usize,
                cfg.lin_conv_k as usize,
            );
            let conv_dim = 2 * kh * kd + vh * vd;
            w4(
                &mut blobs,
                &p("linear_attn.in_proj_qkv.weight"),
                conv_dim,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("linear_attn.in_proj_z.weight"),
                vh * vd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("linear_attn.in_proj_a.weight"),
                vh,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("linear_attn.in_proj_b.weight"),
                vh,
                d,
                &mut r,
            );
            let conv = rnd(conv_dim * taps, &mut r);
            blobs.push(Blob::new(
                p("linear_attn.conv1d.weight"),
                "F32",
                vec![conv_dim as i64, 1, taps as i64],
                f32_bytes(&conv),
            ));
            let a_log: Vec<f32> = (0..vh).map(|_| r.f() * 0.5).collect();
            blobs.push(Blob::new(
                p("linear_attn.A_log"),
                "F32",
                vec![vh as i64],
                f32_bytes(&a_log),
            ));
            let dtb: Vec<f32> = (0..vh).map(|_| r.f() * 0.5).collect();
            blobs.push(Blob::new(
                p("linear_attn.dt_bias"),
                "F32",
                vec![vh as i64],
                f32_bytes(&dtb),
            ));
            wf(&mut blobs, &p("linear_attn.norm.weight"), vd, &mut r);
            w4(
                &mut blobs,
                &p("linear_attn.out_proj.weight"),
                d,
                vh * vd,
                &mut r,
            );
        }
        w4(&mut blobs, &p("mlp.gate_proj.weight"), di, d, &mut r);
        w4(&mut blobs, &p("mlp.up_proj.weight"), di, d, &mut r);
        w4(&mut blobs, &p("mlp.down_proj.weight"), d, di, &mut r);
    }

    // The Qwen-dialect MTP head: its own `mtp.` prefix, and its single layer is
    // dense full-attention whatever the stack does at index `n_layers` — the
    // hybrid's stack would say "linear attention" there, and the loader's
    // `LayerSite { full_attn: Some(true), sparse: Some(false) }` says otherwise
    // on purpose. Tensor names are the converter's verbatim, so the production
    // loader path is what a test exercises.
    if mtp {
        let pm = |s: &str| format!("mtp.layers.0.{s}");
        wf(&mut blobs, &pm("input_layernorm.weight"), d, &mut r);
        wf(
            &mut blobs,
            &pm("post_attention_layernorm.weight"),
            d,
            &mut r,
        );
        let q_rows = if cfg.attn_gate { 2 * nh * hd } else { nh * hd };
        w4(
            &mut blobs,
            &pm("self_attn.q_proj.weight"),
            q_rows,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &pm("self_attn.k_proj.weight"),
            nkv * hd,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &pm("self_attn.v_proj.weight"),
            nkv * hd,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &pm("self_attn.o_proj.weight"),
            d,
            nh * hd,
            &mut r,
        );
        wf(&mut blobs, &pm("self_attn.q_norm.weight"), hd, &mut r);
        wf(&mut blobs, &pm("self_attn.k_norm.weight"), hd, &mut r);
        w4(&mut blobs, &pm("mlp.gate_proj.weight"), di, d, &mut r);
        w4(&mut blobs, &pm("mlp.up_proj.weight"), di, d, &mut r);
        w4(&mut blobs, &pm("mlp.down_proj.weight"), d, di, &mut r);
        w4(&mut blobs, "mtp.fc.weight", d, 2 * d, &mut r);
        // Zero-centered, like every other norm in a Qwen3Next-family
        // checkpoint: the loader adds 1.0, so these are written around 0 rather
        // than around 1 as `wf` does for the main stack's RMSNorms.
        let wf0 = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
            let v: Vec<f32> = (0..n).map(|_| r.f() * 0.1).collect();
            blobs.push(Blob::new(
                name.to_string(),
                "F32",
                vec![n as i64],
                f32_bytes(&v),
            ));
        };
        wf0(&mut blobs, "mtp.pre_fc_norm_embedding.weight", d, &mut r);
        wf0(&mut blobs, "mtp.pre_fc_norm_hidden.weight", d, &mut r);
        wf0(&mut blobs, "mtp.norm.weight", d, &mut r);
    }

    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
    write_safetensors(dir, &blobs)?;
    Ok(())
}

/// The tiny Qwen3.8-Flash-Next (`qwen4_exp`) config: layer 0 GDN, layer 1 QSA
/// full attention, PLE on layer 0, MoE with a shared expert — every mechanism
/// at toy dims, one indexed layer exercising the indexer.
#[cfg(test)]
pub(crate) fn tiny_qwen4_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen4_exp_text", "hidden_size": 8, "vocab_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 4, "hc_count": 2, "hc_lowrank": 2,
        "layer_types": ["linear_attention", "qwen_sparse_attention"],
        "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 4,
        "indexer_budget": 2, "indexer_compress_ratio": 2,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "ple_layer_ids": [1], "ple_embed_dim": 4, "ple_conv_kernel_size": 2,
        "ngram_size": 2, "heads_per_ngram": 2, "ngram_vocab_size_base": 11,
        "make_ngram_vocab_size_divisible_by": 8, "eos_token_id": 0, "seed": 1234,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 4,
        "shared_expert_intermediate_size": 4, "norm_topk_prob": true,
        "linear_num_key_heads": 1, "linear_num_value_heads": 2,
        "linear_key_head_dim": 2, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 2, "output_gate_type": "sigmoid",
        "rms_norm_eps": 1e-6
    })
}

/// The tiny Step 5 Preview config: 4 layers (3 SWA + 1 sparse), layers 1–3 MoE
/// with a shared expert, layer 0 dense FFN — every mechanism at toy dims.
pub fn tiny_step5_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "step5", "hidden_size": 8, "vocab_size": 32,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 4, "sliding_window": 4,
        "layer_types": ["sliding_window_attention","sliding_window_attention",
            "sliding_window_attention","full_attention"],
        "moe_layer_list": [2,3,4],
        "moe_num_experts": 4, "moe_top_k": 2,
        "moe_intermediate_size": 6, "shared_expert_intermediate_size": 6,
        "intermediate_size": 8,
        "indexer_region_size": 2, "indexer_topk_regions": 2,
        "indexer_num_heads": 2, "indexer_num_groups": 1, "indexer_head_dim": 4,
        "rope_theta": 10000.0, "sparse_rope_theta": 1000000.0,
        "sparse_rope_head_dim": 2, "eos_token_id": 0,
        "attn_output_gate": true, "qk_norm": true,
        "moe_router_scaling_factor": 1.0, "rms_norm_eps": 1e-6
    })
}

/// Write a tiny random `step5` model into `dir`: the container contract the
/// importer emits (trunk `model.` naming, per-expert tensors, the sparse
/// indexer on the full-attention layer) at the tiny config's shapes.
pub fn build_tiny_step5_model(dir: &Path, seed: u64) -> Result<(), Error> {
    build_step5_model_cfg(dir, seed, tiny_step5_cfg_json())
}

/// Bench-scale Step5 config (hidden 512, 8 layers, 16 experts top-4): large
/// enough that matmul/indexer costs dominate launch overhead, small enough
/// to build and hold resident on a laptop. Same 3:1 SWA:CSA schedule and
/// dense-layer pattern (first three + last) as the real checkpoint.
pub fn bench_step5_cfg_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "step5", "hidden_size": 512, "vocab_size": 4096,
        "num_hidden_layers": 8, "num_attention_heads": 16, "num_key_value_heads": 4,
        "head_dim": 32, "sliding_window": 512,
        "layer_types": ["sliding_window_attention","sliding_window_attention",
            "sliding_window_attention","full_attention",
            "sliding_window_attention","sliding_window_attention",
            "sliding_window_attention","full_attention"],
        "moe_layer_list": [4,5,6,7],
        "moe_num_experts": 16, "moe_top_k": 4,
        "moe_intermediate_size": 1024, "shared_expert_intermediate_size": 1024,
        "intermediate_size": 2048,
        "indexer_region_size": 8, "indexer_topk_regions": 8,
        "indexer_num_heads": 8, "indexer_num_groups": 4, "indexer_head_dim": 32,
        "rope_theta": 10000.0, "sparse_rope_theta": 1000000.0,
        "sparse_rope_head_dim": 16, "eos_token_id": 0,
        "attn_output_gate": true, "qk_norm": true,
        "moe_router_scaling_factor": 1.0, "rms_norm_eps": 1e-6
    })
}

/// Step5 fixture at an arbitrary config (same container contract): the
/// benchmark/example entry point for scaled shapes. The config must pass
/// the same `Cfg::from_json` Step5 validation the tiny one does.
pub fn build_step5_model_cfg(
    dir: &Path,
    seed: u64,
    cfg_json: serde_json::Value,
) -> Result<(), Error> {
    let cfg: Cfg = Cfg::from_json(&cfg_json)?;
    let s5 = cfg
        .step5
        .as_ref()
        .ok_or_else(|| Error::Format("fixture: missing step5 config".into()))?
        .clone();
    let mut r = Lcg(seed);
    let rnd = |n: usize, r: &mut Lcg| (0..n).map(|_| r.f() * 0.2).collect::<Vec<f32>>();
    let d = cfg.hidden as usize;
    let vocab = cfg.vocab as usize;
    let (nh, nkv, hd) = (
        cfg.n_heads as usize,
        cfg.n_kv_heads as usize,
        cfg.head_dim as usize,
    );
    let layers = cfg.n_layers as usize;
    let sparse: Vec<bool> = (0..layers).map(|i| cfg.full_attn[i]).collect();

    let mut blobs = Vec::new();
    // f32 helper (norms, indexer matrices, gates).
    let wf = |blobs: &mut Vec<Blob>, name: &str, rows: usize, cols: usize, r: &mut Lcg| {
        let v = if rows * cols == 0 {
            Vec::new()
        } else {
            rnd(rows * cols, r)
        };
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![rows as i64, cols as i64],
            f32_bytes(&v),
        ));
    };
    // int4 helper with per-row scales (the container's per-row int4 layout).
    let w4 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i4(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, (i.div_ceil(2)) as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    // 1-D f32 helper (norms and vectors).
    let wf1 = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
        let v = if n == 0 { Vec::new() } else { rnd(n, r) };
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![n as i64],
            f32_bytes(&v),
        ));
    };

    // Embedding and output head are untied.
    w4(&mut blobs, "model.embed_tokens.weight", vocab, d, &mut r);
    w4(&mut blobs, "lm_head.weight", vocab, d, &mut r);

    for i in 0..layers {
        let pre = format!("model.layers.{i}");
        wf1(
            &mut blobs,
            &format!("{pre}.input_layernorm.weight"),
            d,
            &mut r,
        );
        wf1(
            &mut blobs,
            &format!("{pre}.post_attention_layernorm.weight"),
            d,
            &mut r,
        );
        // Attention: q_proj carries query rows then gate rows per head (the
        // `attn_output_gate` packing every gated GQA container uses).
        w4(
            &mut blobs,
            &format!("{pre}.self_attn.q_proj.weight"),
            2 * nh * hd,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &format!("{pre}.self_attn.k_proj.weight"),
            nkv * hd,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &format!("{pre}.self_attn.v_proj.weight"),
            nkv * hd,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &format!("{pre}.self_attn.o_proj.weight"),
            d,
            nh * hd,
            &mut r,
        );
        wf1(
            &mut blobs,
            &format!("{pre}.self_attn.q_norm.weight"),
            hd,
            &mut r,
        );
        wf1(
            &mut blobs,
            &format!("{pre}.self_attn.k_norm.weight"),
            hd,
            &mut r,
        );
        if sparse.get(i).copied().unwrap_or(false) {
            let ihd = s5.csa_head_dim as usize;
            wf(
                &mut blobs,
                &format!("{pre}.self_attn.index_key_proj.weight"),
                ihd,
                d,
                &mut r,
            );
            wf1(
                &mut blobs,
                &format!("{pre}.self_attn.index_key_norm.weight"),
                ihd,
                &mut r,
            );
            wf(
                &mut blobs,
                &format!("{pre}.self_attn.index_query_proj.weight"),
                s5.csa_groups as usize * s5.csa_query_heads as usize * ihd,
                d,
                &mut r,
            );
            wf1(
                &mut blobs,
                &format!("{pre}.self_attn.index_query_norm.weight"),
                ihd,
                &mut r,
            );
        }
        // Feed-forward: dense on the dense layers, routed MoE + shared expert
        // elsewhere (the router's correction bias included).
        let e_n = cfg.n_experts as usize;
        let mi = cfg.moe_inter as usize;
        let si = (cfg.moe_inter * cfg.n_shared) as usize;
        // Dense-FFN partition is the config's explicit layer list (Step5's
        // last layer is dense *and* CSA — the attention-sparse flag above
        // must not decide the FFN shape).
        let dense_ffn = s5
            .dense_layers
            .get(i)
            .copied()
            .unwrap_or(i < cfg.first_dense as usize);
        if dense_ffn {
            w4(
                &mut blobs,
                &format!("{pre}.mlp.gate_proj.weight"),
                cfg.dense_inter as usize,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &format!("{pre}.mlp.up_proj.weight"),
                cfg.dense_inter as usize,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &format!("{pre}.mlp.down_proj.weight"),
                d,
                cfg.dense_inter as usize,
                &mut r,
            );
        } else {
            wf(
                &mut blobs,
                &format!("{pre}.mlp.gate.weight"),
                e_n,
                d,
                &mut r,
            );
            wf1(
                &mut blobs,
                &format!("{pre}.mlp.gate.e_score_correction_bias"),
                e_n,
                &mut r,
            );
            w4(
                &mut blobs,
                &format!("{pre}.mlp.shared_experts.gate_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &format!("{pre}.mlp.shared_experts.up_proj.weight"),
                si,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &format!("{pre}.mlp.shared_experts.down_proj.weight"),
                d,
                si,
                &mut r,
            );
            for e in 0..e_n {
                let pe = format!("{pre}.mlp.experts.{e}");
                w4(&mut blobs, &format!("{pe}.gate_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &format!("{pe}.up_proj.weight"), mi, d, &mut r);
                w4(&mut blobs, &format!("{pe}.down_proj.weight"), d, mi, &mut r);
            }
        }
    }
    wf1(&mut blobs, "model.norm.weight", d, &mut r);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
    write_safetensors(dir, &blobs)?;
    Ok(())
}

/// Write a tiny random `qwen4_exp` model into `dir`: the importer's container
/// contract (trunk `model.`, per-expert expert tensors, one PLE table per PLE
/// layer at per-head row width) at the tiny config's shapes.
#[cfg(test)]
pub(crate) fn build_tiny_qwen4_model(dir: &Path, seed: u64) -> Result<(), Error> {
    let cfg_json = tiny_qwen4_cfg_json();
    let cfg: Cfg = Cfg::from_json(&cfg_json)?;
    let q = cfg
        .qwen4
        .as_ref()
        .ok_or_else(|| Error::Format("fixture: missing qwen4 config".into()))?;
    let mut r = Lcg(seed);
    let rnd = |n: usize, r: &mut Lcg| (0..n).map(|_| r.f()).collect::<Vec<f32>>();
    let d = cfg.hidden as usize;
    let hc = q.hc_count as usize;
    let hcv = d * q.hc_count as usize;
    let (nh, nkv, hd) = (
        cfg.n_heads as usize,
        cfg.n_kv_heads as usize,
        cfg.head_dim as usize,
    );
    let (vhn, vd, kht, kdt) = (
        cfg.lin_v_heads as usize,
        cfg.lin_v_dim as usize,
        cfg.lin_k_heads as usize,
        cfg.lin_k_dim as usize,
    );
    let (e_n, mi, si) = (
        cfg.n_experts as usize,
        cfg.moe_inter as usize,
        (cfg.moe_inter * cfg.n_shared) as usize,
    );
    let vocab = cfg.vocab as usize;
    let ngram_heads = if q.ple_layer_ids.is_empty() {
        0
    } else {
        ((q.ngram_size - 1) * q.heads_per_ngram) as usize
    };
    // `checked_div` on a zero head count yields 0, which is exactly the
    // "no PLE layer" width — no branch needed.
    let ple_w = (q.ple_embed_dim as usize)
        .checked_div(ngram_heads)
        .unwrap_or(0);

    let mut blobs = Vec::new();
    let w4 = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i4(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, (i.div_ceil(2)) as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };
    let wf = |blobs: &mut Vec<Blob>, name: &str, n: usize, r: &mut Lcg| {
        let v: Vec<f32> = (0..n).map(|_| r.f() * 0.1).collect();
        blobs.push(Blob::new(
            name.to_string(),
            "F32",
            vec![n as i64],
            f32_bytes(&v),
        ));
    };
    let hc_w = |blobs: &mut Vec<Blob>, name: &str, o: usize, i: usize, r: &mut Lcg| {
        let w = rnd(o * i, r);
        let (q, s) = quant_i8(&w, o, i);
        blobs.push(Blob::new(
            name.to_string(),
            "U8",
            vec![o as i64, i as i64],
            q,
        ));
        blobs.push(Blob::new(
            format!("{name}.qs"),
            "F32",
            vec![o as i64],
            f32_bytes(&s),
        ));
    };

    let w = rnd(vocab * d, &mut r);
    let (qv, sv) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "model.embed_tokens.weight",
        "U8",
        vec![vocab as i64, d as i64],
        qv,
    ));
    blobs.push(Blob::new(
        "model.embed_tokens.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&sv),
    ));
    let w = rnd(vocab * d, &mut r);
    let (qv, sv) = quant_i8(&w, vocab, d);
    blobs.push(Blob::new(
        "lm_head.weight",
        "U8",
        vec![vocab as i64, d as i64],
        qv,
    ));
    blobs.push(Blob::new(
        "lm_head.weight.qs",
        "F32",
        vec![vocab as i64],
        f32_bytes(&sv),
    ));

    let hc_mixer = |blobs: &mut Vec<Blob>, prefix: &str, combine: bool, r: &mut Lcg| {
        wf(blobs, &format!("{prefix}.hc_norm.weight"), hcv, r);
        hc_w(
            blobs,
            &format!("{prefix}.input_mix_weight_down.weight"),
            q.hc_lowrank as usize,
            hcv,
            r,
        );
        hc_w(
            blobs,
            &format!("{prefix}.input_mix_weight_up.weight"),
            hcv,
            q.hc_lowrank as usize,
            r,
        );
        if combine {
            hc_w(
                blobs,
                &format!("{prefix}.block_inject_weight.weight"),
                hc,
                hcv,
                r,
            );
        }
    };
    hc_mixer(&mut blobs, "model.hyper_connection_mixer", false, &mut r);
    for i in 0..cfg.n_layers as usize {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        hc_mixer(&mut blobs, &p("attn_hyper_connection"), true, &mut r);
        hc_mixer(&mut blobs, &p("mlp_hyper_connection"), true, &mut r);
        if cfg.full_attn[i] {
            w4(
                &mut blobs,
                &p("self_attn.q_proj.weight"),
                2 * nh * hd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.k_proj.weight"),
                nkv * hd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.v_proj.weight"),
                nkv * hd,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("self_attn.o_proj.weight"),
                d,
                nh * hd,
                &mut r,
            );
            wf(&mut blobs, &p("self_attn.q_norm.weight"), hd, &mut r);
            wf(&mut blobs, &p("self_attn.k_norm.weight"), hd, &mut r);
            let ix = q
                .qsa
                .as_ref()
                .ok_or_else(|| Error::Format("fixture: missing qsa".into()))?;
            hc_w(
                &mut blobs,
                &p("self_attn.indexer.index_qk_proj.weight"),
                ((ix.n_heads + 1) * ix.head_dim) as usize,
                d,
                &mut r,
            );
            wf(
                &mut blobs,
                &p("self_attn.indexer.q_layernorm.weight"),
                ix.head_dim as usize,
                &mut r,
            );
            wf(
                &mut blobs,
                &p("self_attn.indexer.k_layernorm.weight"),
                ix.head_dim as usize,
                &mut r,
            );
        } else {
            let conv_dim = 2 * kht * kdt + vhn * vd;
            w4(
                &mut blobs,
                &p("linear_attn.in_proj_qkv.weight"),
                conv_dim,
                d,
                &mut r,
            );
            w4(
                &mut blobs,
                &p("linear_attn.out_proj.weight"),
                d,
                vhn * vd,
                &mut r,
            );
            hc_w(
                &mut blobs,
                &p("linear_attn.in_proj_z.weight"),
                vhn * vd,
                d,
                &mut r,
            );
            hc_w(
                &mut blobs,
                &p("linear_attn.in_proj_a.weight"),
                vhn,
                d,
                &mut r,
            );
            hc_w(
                &mut blobs,
                &p("linear_attn.in_proj_b.weight"),
                vhn,
                d,
                &mut r,
            );
            let conv: Vec<f32> = (0..conv_dim * cfg.lin_conv_k as usize)
                .map(|_| r.f() * 0.1)
                .collect();
            blobs.push(Blob::new(
                p("linear_attn.conv1d.weight"),
                "F32",
                vec![conv_dim as i64, 1, cfg.lin_conv_k],
                f32_bytes(&conv),
            ));
            let a_log: Vec<f32> = (0..vhn).map(|_| r.f() * 0.1 - 0.05).collect();
            blobs.push(Blob::new(
                p("linear_attn.A_log"),
                "F32",
                vec![vhn as i64],
                f32_bytes(&a_log),
            ));
            let dt_bias: Vec<f32> = (0..vhn).map(|_| r.f() * 0.2 - 0.1).collect();
            blobs.push(Blob::new(
                p("linear_attn.dt_bias"),
                "F32",
                vec![vhn as i64],
                f32_bytes(&dt_bias),
            ));
            wf(&mut blobs, &p("linear_attn.norm.weight"), vd, &mut r);
        }
        if q.ple_layer_ids.contains(&(i as i64 + 1)) {
            let pp = |s: &str| format!("model.layers.{i}.ple.{s}");
            let rows = crate::qwen4::NgramHash::new(&cfg, i as i64 + 1)?.padded_vocab as usize;
            let w: Vec<f32> = (0..rows * ple_w).map(|_| r.f()).collect();
            let (qb, sb) = quant_i8(&w, rows, ple_w);
            let table = format!("model.layers.{i}.ple.ple_embedding.ngram_embedding.weight");
            blobs.push(Blob::new(&table, "U8", vec![rows as i64, ple_w as i64], qb));
            blobs.push(Blob::new(
                format!("{table}.qs"),
                "F32",
                vec![rows as i64],
                f32_bytes(&sb),
            ));
            hc_w(
                &mut blobs,
                &pp("key_proj.weight"),
                hcv,
                q.ple_embed_dim as usize,
                &mut r,
            );
            hc_w(
                &mut blobs,
                &pp("value_proj.weight"),
                d,
                q.ple_embed_dim as usize,
                &mut r,
            );
            wf(&mut blobs, &pp("norm_key.weight"), hcv, &mut r);
            wf(&mut blobs, &pp("norm_query.weight"), hcv, &mut r);
            wf(&mut blobs, &pp("norm_conv.weight"), hcv, &mut r);
            let cv: Vec<f32> = (0..hcv * q.ple_conv_kernel_size as usize)
                .map(|_| r.f() * 0.1)
                .collect();
            blobs.push(Blob::new(
                pp("conv1d.weight"),
                "F32",
                vec![hcv as i64, 1, q.ple_conv_kernel_size],
                f32_bytes(&cv),
            ));
        }
        let rw = rnd(e_n * d, &mut r);
        blobs.push(Blob::new(
            p("mlp.gate.weight"),
            "F32",
            vec![e_n as i64, d as i64],
            f32_bytes(&rw),
        ));
        hc_w(
            &mut blobs,
            &p("mlp.shared_expert_gate.weight"),
            1,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &p("mlp.shared_experts.gate_proj.weight"),
            si,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &p("mlp.shared_experts.up_proj.weight"),
            si,
            d,
            &mut r,
        );
        w4(
            &mut blobs,
            &p("mlp.shared_experts.down_proj.weight"),
            d,
            si,
            &mut r,
        );
        for e in 0..e_n {
            let pe = |s: &str| format!("model.layers.{i}.mlp.experts.{e}.{s}");
            w4(&mut blobs, &pe("gate_proj.weight"), mi, d, &mut r);
            w4(&mut blobs, &pe("up_proj.weight"), mi, d, &mut r);
            w4(&mut blobs, &pe("down_proj.weight"), d, mi, &mut r);
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
    write_safetensors(dir, &blobs)?;
    Ok(())
}

/// Compact bit-identity hash for parallel-oracle tests (FNV-1a over the
/// little-endian bits): one `u64` per tensor for logs and cross-run anchors
/// where a full comparison is verbose. Bit-level, not value-level (`-0.0` and
/// `0.0` hash differently), deterministic across platforms for the same
/// values. A hash-only check could in principle collide (2⁻⁶⁴); oracle tests
/// pair it with an exact `to_bits` comparison, which remains the arbiter.
///
/// Shared here — rather than one copy per architecture family — so every
/// family's parallel-oracle tests hash the same way.
pub fn hash_f32_bits(values: &[f32]) -> u64 {
    let mut h = 14695981039346656037u64;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
    }
    h
}
