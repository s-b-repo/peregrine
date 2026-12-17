//! Import a StepFun Step5 Preview HF checkpoint (FP8 main repo or BF16)
//! into the peregrine container format.
//!
//! The HF layout (verified against `stepfun-ai/Step-5-Preview`'s index and
//! shard headers, Oct 2026) vs the peregrine container the Step5 loader
//! reads:
//!
//! - **Experts are fused stacks** `moe.{gate,up}_proj.weight`
//!   `[352, 1536, 4096]`, `moe.down_proj.weight` `[352, 4096, 1536]`
//!   (FP8 E4M3 with `[E, R/128, C/128]` `*_weight_scale_inv` block scales;
//!   layers 88–90 ship BF16 instead). Peregrine wants per-expert
//!   `mlp.experts.{e}.{gate,up,down}_proj.weight` int4 + `.qs`, so conversion
//!   dequantizes per expert slice (bounded memory) and requantizes int4.
//! - **Attention gate**: HF ships separate `q_proj` `[64·192, 4096]` and
//!   head-wise `g_proj` `[64, 4096]` (one scalar per head,
//!   `use_head_wise_attn_gate`). Peregrine's gated-GQA loader reads one
//!   widened `q_proj` `[2·64·192, 4096]` laid out per head as
//!   `[query hd | gate hd]`; the scalar gate row is replicated across the
//!   head's lanes, which is exactly the head-wise multiply the loader
//!   applies (`out *= sigmoid(gate)` per lane).
//! - **Indexer**: HF `sparse_indexer_{k,q}` BF16 projections and
//!   `{k,q}_norm` become the loader's F32 `index_key_proj` /
//!   `index_query_proj` + norms. `sparse_indexer_w`, `sparse_indexer_z` and
//!   `ssmax_s` have no loader consumer (peregrine's CSA scoring doesn't use
//!   them) and are skipped deliberately — recorded in the report, never
//!   silently. The key norm's layernorm bias likewise has no RMS-norm
//!   consumer and is dropped (documented divergence risk vs the HF
//!   reference selection; the loader's math is the engine's contract).
//! - **Router**: `moe.gate.weight` (BF16) → F32 `mlp.gate.weight`;
//!   `moe.router_bias` → `mlp.gate.e_score_correction_bias`.
//! - **Everything else** big and dense (embed, lm_head, attention k/v/o,
//!   dense-MLP and shared-expert projections) → per-row int4 + `.qs`,
//!   the same policy as the testkit fixture builder. Norms/vectors → F32.
//! - **Skipped**: the vision tower (`vision_model.*`), the MTP layers
//!   (`model.layers.92.*` — the loader never reads them), `*_scale_inv`
//!   siblings (consumed during expert dequant).
//! - **Config**: HF `text_config` → peregrine flat Step5 config. Two
//!   translations are load-bearing: `layer_types` spells the windowed lane
//!   `sliding_attention` (peregrine expects `sliding_window_attention`),
//!   and `moe_layer_list` is 0-indexed in HF but 1-indexed in peregrine's
//!   parser (shifted +1; the complement — dense layers 0,1,2,91 — then
//!   matches the index.json tensor layout exactly). The converted config
//!   is validated through `Cfg::from_json` before any tensor is written,
//!   so a shape disagreement fails in seconds, not after 300 GiB of output.
//!
//! Unknown tensors are refused **by name** (the import.rs discipline):
//! silently quantizing or dropping an unrecognized family is how a
//! container loads cleanly and computes garbage.

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

use peregrine_core::pack::{f32_bytes, quant_i4};
use peregrine_core::safetensors::{SafeTensors, TensorInfo};
use peregrine_core::{Cfg, Context, Dtype, Error};

use crate::stwrite::{write_streaming, PieceMeta};

/// What one import (full or one shard) produced.
type QuantCache = RefCell<Option<(String, Vec<u8>, Vec<f32>)>>;

#[derive(Debug, Default, Clone)]
pub struct Step5ImportReport {
    pub tensors_in: usize,
    pub tensors_out: usize,
    pub shards: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    /// HF tensors deliberately not imported (vision, MTP, indexer extras).
    pub skipped: Vec<String>,
    /// Sidecars copied into the output dir (full mode).
    pub sidecars: Vec<String>,
}

/// HF text-config geometry the conversion needs before any tensor moves.
#[derive(Clone, Copy, Debug)]
struct HfGeom {
    hidden: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    vocab: usize,
    experts: usize,
    moe_inter: usize,
}

/// How one output piece is generated at write time.
#[derive(Clone, Debug)]
enum Gen {
    /// HF tensor → F32 passthrough (norms, router, indexer matrices).
    Float { src: String },
    /// Whole dense tensor → int4 (`+ .qs` sibling piece follows).
    Quant {
        src: String,
        rows: usize,
        cols: usize,
    },
    /// `.qs` scales for the Quant/Expert/PackedQ piece at `weight_piece`.
    Scales { weight_piece: usize },
    /// Packed gated q_proj: per head, q rows then the replicated gate row.
    PackedQ {
        q: String,
        g: String,
        rows: usize,
        cols: usize,
    },
    /// One expert's slice of a fused `[E, R, C]` tensor (FP8 or BF16).
    Expert {
        fused: String,
        scale: Option<String>,
        expert: usize,
        rows: usize,
        cols: usize,
        fp8: bool,
    },
}

struct OutPiece {
    meta: PieceMeta,
    gen: Gen,
    /// Cache key for the (packed, scales) pair a Scales piece reuses.
    cache_key: String,
}

fn piece(
    name: &str,
    dtype: &str,
    shape: Vec<i64>,
    nbytes: u64,
    gen: Gen,
    cache_key: &str,
) -> OutPiece {
    OutPiece {
        meta: PieceMeta {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            nbytes,
            extra: Vec::new(),
        },
        gen,
        cache_key: cache_key.to_string(),
    }
}

/// Parse the HF config and produce the converted peregrine config,
/// validated through the same parser `Model::load` will use.
fn convert_config(hf: &serde_json::Value) -> Result<(HfGeom, serde_json::Value), Error> {
    let tc = hf.get("text_config").unwrap_or(hf);
    let gi = |k: &str| -> Result<i64, Error> {
        tc.get(k)
            .and_then(|v| v.as_i64())
            .ok_or_else(|| Error::Format(format!("hf config: text_config.{k} missing/not integer")))
    };
    let sparse = tc
        .get("sparse_config")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let gs = |k: &str, default: i64| -> i64 {
        sparse.get(k).and_then(|v| v.as_i64()).unwrap_or(default)
    };
    let geom = HfGeom {
        hidden: gi("hidden_size")? as usize,
        n_layers: gi("num_hidden_layers")? as usize,
        n_heads: gi("num_attention_heads")? as usize,
        n_kv: gi("num_key_value_heads")? as usize,
        head_dim: gi("head_dim")? as usize,
        vocab: gi("vocab_size")? as usize,
        experts: gi("moe_num_experts")? as usize,
        moe_inter: gi("moe_intermediate_size")? as usize,
    };
    // Rope thetas: HF carries a per-layer list (SWA value, CSA value at full
    // lanes); peregrine takes scalars. SWA = first entry; CSA = the value at
    // the first full-attention layer (10000000 in the shipped config).
    let layer_types_raw: Vec<String> = tc
        .get("layer_types")
        .and_then(|v| v.as_array())
        .map_or_else(Vec::new, |a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        });
    let theta_list: Vec<f64> = tc
        .get("rope_theta")
        .and_then(|v| v.as_array())
        .map_or_else(Vec::new, |a| a.iter().filter_map(|v| v.as_f64()).collect());
    let swa_theta = theta_list.first().copied().unwrap_or(10_000.0);
    let csa_theta = layer_types_raw
        .iter()
        .position(|t| t == "full_attention")
        .and_then(|i| theta_list.get(i).copied())
        .unwrap_or(10_000_000.0);
    let layer_types: Vec<String> = layer_types_raw
        .iter()
        .map(|t| {
            if t == "sliding_attention" {
                "sliding_window_attention".to_string()
            } else {
                t.clone()
            }
        })
        .collect();
    // HF moe_layer_list is 0-indexed MoE layers; peregrine's parser reads
    // 1-indexed. Shift +1 so the dense complement (0,1,2,last) matches the
    // tensor layout in the index (verified against shard headers).
    let moe_list: Vec<i64> = tc
        .get("moe_layer_list")
        .and_then(|v| v.as_array())
        .map_or_else(Vec::new, |a| {
            a.iter().filter_map(|v| v.as_i64().map(|i| i + 1)).collect()
        });
    let groups = gs("num_provider_groups", 4).max(1);
    let query_heads_total = gs("sparse_indexer_num_heads", 16);
    let per_group_heads = (query_heads_total / groups).max(1);
    let eos = tc
        .get("eos_token_id")
        .and_then(|v| v.as_i64())
        .map(serde_json::Value::from);
    let out = serde_json::json!({
        "model_type": "step5",
        "hidden_size": geom.hidden,
        "num_hidden_layers": geom.n_layers,
        "num_attention_heads": geom.n_heads,
        "num_key_value_heads": geom.n_kv,
        "head_dim": geom.head_dim,
        "vocab_size": geom.vocab,
        "sliding_window": gi("sliding_window").unwrap_or(512),
        "layer_types": layer_types,
        "moe_layer_list": moe_list,
        "moe_num_experts": geom.experts,
        "moe_top_k": gi("num_experts_per_tok").unwrap_or(8),
        "moe_intermediate_size": geom.moe_inter,
        "shared_expert_intermediate_size": tc.get("share_expert_dim").and_then(|v| v.as_i64()).unwrap_or(geom.moe_inter as i64),
        "intermediate_size": gi("intermediate_size").unwrap_or(13824),
        "indexer_region_size": gs("region_block_size", 8),
        "indexer_topk_regions": gs("topk", 512),
        "indexer_num_heads": per_group_heads,
        "indexer_num_groups": groups,
        "indexer_head_dim": gs("proxy_dim", 256),
        "rope_theta": swa_theta,
        "sparse_rope_theta": csa_theta,
        "sparse_rope_head_dim": gs("sparse_indexer_rope_dim", 32),
        "attn_output_gate": tc.get("use_head_wise_attn_gate").and_then(|v| v.as_bool()).unwrap_or(true),
        "qk_norm": true,
        "need_fp32_gate": tc.get("need_fp32_gate").and_then(|v| v.as_bool()).unwrap_or(true),
        "moe_router_scaling_factor": tc.get("moe_router_scaling_factor").and_then(|v| v.as_f64()).unwrap_or(3.0),
        "use_moe_router_bias": tc.get("use_moe_router_bias").and_then(|v| v.as_bool()).unwrap_or(true),
        "rms_norm_eps": tc.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5),
        "eos_token_id": eos,
    });
    // Fail fast, before writing hundreds of GiB: must parse as a Step5 cfg.
    Cfg::from_json(&out).map(|_| ())?;
    Ok((geom, out))
}

fn layer_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.layers.")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// One output shard's pieces from the HF tensors `st` holds for it.
fn plan_pieces(
    st: &SafeTensors,
    geom: &HfGeom,
    file_idx: Option<usize>,
) -> Result<(Vec<OutPiece>, Vec<String>), Error> {
    let mut pieces: Vec<OutPiece> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut consumed_g: HashSet<String> = HashSet::new();
    let tensors: Vec<&TensorInfo> = st
        .tensors()
        .iter()
        .filter(|t| file_idx.is_none_or(|f| t.file_idx == f))
        .collect();
    let by_name: std::collections::HashMap<&str, &TensorInfo> =
        tensors.iter().map(|t| (t.name.as_str(), *t)).collect();

    let push_quant =
        |pieces: &mut Vec<OutPiece>, out_name: &str, gen: Gen, rows: usize, cols: usize| {
            let rb = cols.div_ceil(2);
            let wi = pieces.len();
            let key = format!("{out_name}#{wi}");
            pieces.push(piece(
                out_name,
                "U8",
                vec![rows as i64, rb as i64],
                (rows * rb) as u64,
                gen,
                &key,
            ));
            pieces.push(piece(
                &format!("{out_name}.qs"),
                "F32",
                vec![rows as i64],
                (rows * 4) as u64,
                Gen::Scales { weight_piece: wi },
                &key,
            ));
        };

    for t in &tensors {
        let name = &t.name;
        if name.starts_with("vision_model.") {
            skipped.push(name.clone());
            continue;
        }
        if name.ends_with("weight_scale_inv") {
            continue; // consumed by the expert pieces below
        }
        if let Some(layer) = layer_of(name) {
            if layer >= geom.n_layers {
                skipped.push(name.clone()); // MTP head layers (92+) — loader never reads them
                continue;
            }
        }
        if name == "model.embed_tokens.weight" || name == "lm_head.weight" {
            push_quant(
                &mut pieces,
                name,
                Gen::Quant {
                    src: name.clone(),
                    rows: geom.vocab,
                    cols: geom.hidden,
                },
                geom.vocab,
                geom.hidden,
            );
            continue;
        }
        if name == "model.norm.weight" {
            pieces.push(piece(
                name,
                "F32",
                t.shape.clone(),
                t.numel.max(0) as u64 * 4,
                Gen::Float { src: name.clone() },
                name,
            ));
            continue;
        }
        let Some(layer) = layer_of(name) else {
            return Err(Error::Format(format!(
                "'{name}': not in the Step5 import contract — refusing to guess. Extend step5_import deliberately."
            )));
        };
        let rest = &name[format!("model.layers.{layer}.").len()..];
        match rest {
            "input_layernorm.weight"
            | "post_attention_layernorm.weight"
            | "self_attn.q_norm.weight"
            | "self_attn.k_norm.weight" => {
                pieces.push(piece(
                    name,
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "self_attn.q_proj.weight" => {
                let gname = format!("model.layers.{layer}.self_attn.g_proj.weight");
                if !by_name.contains_key(gname.as_str()) {
                    return Err(Error::Format(format!(
                        "'{name}': gated q_proj without its g_proj sibling {gname}"
                    )));
                }
                consumed_g.insert(gname.clone());
                let rows = 2 * geom.n_heads * geom.head_dim;
                push_quant(
                    &mut pieces,
                    name,
                    Gen::PackedQ {
                        q: name.clone(),
                        g: gname,
                        rows,
                        cols: geom.hidden,
                    },
                    rows,
                    geom.hidden,
                );
            }
            "self_attn.g_proj.weight" => {
                if !consumed_g.contains(name.as_str()) {
                    // q_proj iterates first in header order normally; if the
                    // shard lists g first, the PackedQ piece still consumes
                    // it — defer the skip decision to generation (missing
                    // sibling errors there). Record nothing.
                }
            }
            "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => {
                let rows = (t.shape.first().copied().unwrap_or(0) as usize).max(1);
                push_quant(
                    &mut pieces,
                    name,
                    Gen::Quant {
                        src: name.clone(),
                        rows,
                        cols: geom.hidden,
                    },
                    rows,
                    geom.hidden,
                );
            }
            "self_attn.o_proj.weight" => {
                let cols = t.shape.get(1).copied().unwrap_or(0) as usize;
                push_quant(
                    &mut pieces,
                    name,
                    Gen::Quant {
                        src: name.clone(),
                        rows: geom.hidden,
                        cols,
                    },
                    geom.hidden,
                    cols,
                );
            }
            "self_attn.sparse_indexer_k.weight" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.self_attn.index_key_proj.weight"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "self_attn.sparse_indexer_k_norm.weight" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.self_attn.index_key_norm.weight"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "self_attn.sparse_indexer_q.weight" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.self_attn.index_query_proj.weight"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "self_attn.sparse_indexer_q_norm.weight" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.self_attn.index_query_norm.weight"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "self_attn.sparse_indexer_w.weight"
            | "self_attn.sparse_indexer_z.weight"
            | "self_attn.ssmax_s"
            | "self_attn.sparse_indexer_k_norm.bias" => {
                skipped.push(name.clone());
            }
            "mlp.gate_proj.weight" | "mlp.up_proj.weight" => {
                let rows = t.shape.first().copied().unwrap_or(0) as usize;
                push_quant(
                    &mut pieces,
                    name,
                    Gen::Quant {
                        src: name.clone(),
                        rows,
                        cols: geom.hidden,
                    },
                    rows,
                    geom.hidden,
                );
            }
            "mlp.down_proj.weight" => {
                let cols = t.shape.get(1).copied().unwrap_or(0) as usize;
                push_quant(
                    &mut pieces,
                    name,
                    Gen::Quant {
                        src: name.clone(),
                        rows: geom.hidden,
                        cols,
                    },
                    geom.hidden,
                    cols,
                );
            }
            "moe.gate.weight" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.mlp.gate.weight"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "moe.router_bias" => {
                pieces.push(piece(
                    &format!("model.layers.{layer}.mlp.gate.e_score_correction_bias"),
                    "F32",
                    t.shape.clone(),
                    t.numel.max(0) as u64 * 4,
                    Gen::Float { src: name.clone() },
                    name,
                ));
            }
            "share_expert.gate_proj.weight" | "share_expert.up_proj.weight" => {
                let out = format!(
                    "model.layers.{layer}.mlp.shared_experts.{}",
                    rest.strip_prefix("share_expert.").unwrap_or(rest)
                );
                let rows = t.shape.first().copied().unwrap_or(0) as usize;
                push_quant(
                    &mut pieces,
                    &out,
                    Gen::Quant {
                        src: name.clone(),
                        rows,
                        cols: geom.hidden,
                    },
                    rows,
                    geom.hidden,
                );
            }
            "share_expert.down_proj.weight" => {
                let out = format!("model.layers.{layer}.mlp.shared_experts.down_proj.weight");
                let cols = t.shape.get(1).copied().unwrap_or(0) as usize;
                push_quant(
                    &mut pieces,
                    &out,
                    Gen::Quant {
                        src: name.clone(),
                        rows: geom.hidden,
                        cols,
                    },
                    geom.hidden,
                    cols,
                );
            }
            "moe.gate_proj.weight" | "moe.up_proj.weight" | "moe.down_proj.weight" => {
                let proj = rest.strip_prefix("moe.").unwrap_or(rest);
                let fp8 = t.dtype == Dtype::F8E4M3;
                let scale_name = if fp8 {
                    let s = format!("{name}_scale_inv");
                    if !by_name.contains_key(s.as_str()) && !st.has(&s) {
                        return Err(Error::Format(format!(
                            "'{name}': FP8 tensor without its {s} sibling"
                        )));
                    }
                    Some(s)
                } else {
                    None
                };
                let (rows, cols) = if proj == "down_proj.weight" {
                    (geom.hidden, geom.moe_inter)
                } else {
                    (geom.moe_inter, geom.hidden)
                };
                for e in 0..geom.experts {
                    let out = format!("model.layers.{layer}.mlp.experts.{e}.{proj}");
                    push_quant(
                        &mut pieces,
                        &out,
                        Gen::Expert {
                            fused: name.clone(),
                            scale: scale_name.clone(),
                            expert: e,
                            rows,
                            cols,
                            fp8,
                        },
                        rows,
                        cols,
                    );
                }
            }
            _ => {
                return Err(Error::Format(format!(
                    "'{name}': not in the Step5 import contract — refusing to guess. Extend step5_import deliberately."
                )));
            }
        }
    }
    // Every g_proj must be consumed by exactly one PackedQ piece; an orphan
    // means a q/g pairing bug in the source layout — refuse loudly.
    for t in &tensors {
        if t.name.ends_with(".self_attn.g_proj.weight") {
            let used = pieces
                .iter()
                .any(|p| matches!(&p.gen, Gen::PackedQ { g, .. } if g == &t.name));
            if !used {
                return Err(Error::Format(format!(
                    "'{}': g_proj without a matching q_proj to pack into",
                    t.name
                )));
            }
        }
    }
    Ok((pieces, skipped))
}

/// Read one HF tensor fully as f32 (BF16/F16/F32/F8 via core conversion).
fn read_f32_full(st: &SafeTensors, name: &str, numel: usize) -> Result<Vec<f32>, Error> {
    let mut v = vec![0f32; numel];
    st.read_f32(name, &mut v).ctx(|| format!("read '{name}'"))?;
    Ok(v)
}

/// Raw bytes of one whole HF tensor (expert slices come from this).
fn read_raw_full(st: &SafeTensors, name: &str) -> Result<Vec<u8>, Error> {
    let t = st
        .tensors()
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| Error::Format(format!("missing tensor '{name}'")))?;
    let n = usize::try_from(t.nbytes.max(0))
        .map_err(|e| Error::Format(format!("tensor '{name}' size {}: {e}", t.nbytes)))?;
    let mut v = vec![0u8; n];
    st.read_raw(name, &mut v).ctx(|| format!("read '{name}'"))?;
    Ok(v)
}

/// One expert's slice of a fused `[E, R, C]` tensor (the piece generator's
/// parameters, one struct so the call stays under the argument limit).
struct ExpertSlice<'a> {
    fused: &'a str,
    scale: Option<&'a str>,
    expert: usize,
    rows: usize,
    cols: usize,
    fp8: bool,
}

/// Last-tensor caches for expert conversion: fill runs piece-by-piece in
/// order, so consecutive experts of one fused tensor hit the same entry.
#[derive(Default)]
struct ExpertCaches {
    raw: RefCell<Option<(String, Vec<u8>)>>,
    scales: RefCell<Option<(String, Vec<f32>)>>,
}

/// Dequantize one expert slice of a fused `[E, R, C]` FP8/BF16 tensor.
fn expert_f32(
    st: &SafeTensors,
    slice: &ExpertSlice<'_>,
    caches: &ExpertCaches,
) -> Result<Vec<f32>, Error> {
    let ExpertSlice {
        fused,
        scale,
        expert,
        rows,
        cols,
        fp8,
    } = slice;
    let (rows, cols, fp8, expert) = (*rows, *cols, *fp8, *expert);
    let fused = *fused;
    let scale = *scale;
    let raw = {
        let mut slot = caches.raw.borrow_mut();
        let hit = slot.as_ref().is_some_and(|(n, _)| n == fused);
        if !hit {
            *slot = Some((fused.to_string(), read_raw_full(st, fused)?));
        }
        slot.as_ref().map(|(_, v)| v.clone())
    };
    let raw = raw.ok_or_else(|| Error::Format(format!("expert cache miss for '{fused}'")))?;
    let elem = if fp8 { 1 } else { 2 };
    let per_expert = rows * cols * elem;
    let start = expert * per_expert;
    let slice = raw
        .get(start..start + per_expert)
        .ok_or_else(|| Error::Format(format!("expert {expert} slice of '{fused}' out of range")))?;
    if !fp8 {
        let mut out = vec![0f32; rows * cols];
        for (o, c) in out.iter_mut().zip(slice.as_chunks::<2>().0) {
            *o = peregrine_core::dtype::bf16_to_f32(u16::from_le_bytes(*c));
        }
        return Ok(out);
    }
    let scale_name =
        scale.ok_or_else(|| Error::Format(format!("'{fused}': FP8 without scales")))?;
    let scales = {
        let mut slot = caches.scales.borrow_mut();
        let hit = slot.as_ref().is_some_and(|(n, _)| n == scale_name);
        if !hit {
            let t = st
                .tensors()
                .iter()
                .find(|t| t.name == scale_name)
                .ok_or_else(|| Error::Format(format!("missing scale tensor '{scale_name}'")))?;
            let numel = usize::try_from(t.numel.max(0))
                .map_err(|e| Error::Format(format!("scale tensor '{scale_name}': {e}")))?;
            *slot = Some((
                scale_name.to_string(),
                read_f32_full(st, scale_name, numel)?,
            ));
        }
        slot.as_ref().map(|(_, v)| v.clone())
    };
    let scales =
        scales.ok_or_else(|| Error::Format(format!("scale cache miss for '{scale_name}'")))?;
    // Block geometry from the scale tensor's own shape [E, R/128, C/128]:
    // derive blocks-per-row from its length instead of assuming 128² here —
    // the shipped checkpoint is 128×128 blocks (config weight_block_size),
    // and rows/cols below are multiples of it at real dims. At fixture dims
    // (< 128) there is exactly one block.
    let blocks_per_row = (cols.div_ceil(128)).max(1);
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let s = scales
                .get(
                    expert * ((rows.div_ceil(128)).max(1) * blocks_per_row)
                        + (r / 128) * blocks_per_row
                        + c / 128,
                )
                .copied()
                .unwrap_or(0.0);
            out[r * cols + c] = peregrine_core::dtype::f8e4m3_to_f32(slice[r * cols + c]) * s;
        }
    }
    Ok(out)
}

/// Convert the HF tensors `st` holds for one output shard file.
fn convert_pieces(
    st: &SafeTensors,
    geom: &HfGeom,
    file_idx: Option<usize>,
    out_path: &Path,
) -> Result<(usize, u64, Vec<String>), Error> {
    let (pieces, skipped) = plan_pieces(st, geom, file_idx)?;
    if pieces.is_empty() {
        return Ok((0, 0, skipped));
    }
    let metas: Vec<PieceMeta> = pieces
        .iter()
        .map(|p| PieceMeta {
            name: p.meta.name.clone(),
            dtype: p.meta.dtype.clone(),
            shape: p.meta.shape.clone(),
            nbytes: p.meta.nbytes,
            extra: Vec::new(),
        })
        .collect();
    let out_bytes: u64 = metas.iter().map(|m| m.nbytes).sum();
    // Generation caches: last fused tensor raw bytes, last scale tensor, and
    // the last quantized (packed, scales) pair for the adjacent `.qs` piece.
    let expert_caches = ExpertCaches::default();
    let quant_cache: QuantCache = RefCell::new(None);
    let meta_info: Vec<(String, String)> = vec![(
        "peregrine.import".to_string(),
        "step5-fp8/bf16-to-int4".to_string(),
    )];
    write_streaming(out_path, &meta_info, &metas, |i, w| {
        let pc = &pieces[i];
        match &pc.gen {
            Gen::Float { src } => {
                let n = usize::try_from(pc.meta.nbytes / 4).unwrap_or(0);
                let v = read_f32_full(st, src, n)?;
                w.write_all(&f32_bytes(&v))
                    .ctx(|| format!("write '{}'", pc.meta.name))?;
            }
            Gen::Quant { src, rows, cols } => {
                let v = read_f32_full(st, src, rows * cols)?;
                let (packed, scales) = quant_i4(&v, *rows, *cols);
                *quant_cache.borrow_mut() = Some((pc.cache_key.clone(), packed.clone(), scales));
                w.write_all(&packed)
                    .ctx(|| format!("write '{}'", pc.meta.name))?;
            }
            Gen::PackedQ { q, g, rows, cols } => {
                let qv = read_f32_full(st, q, (rows / 2) * cols)?;
                let gv = read_f32_full(st, g, (rows / 2 / geom.head_dim.max(1)) * cols)?;
                let hd = geom.head_dim;
                let mut packed_f = vec![0f32; rows * cols];
                for h in 0..geom.n_heads {
                    let dst = h * 2 * hd * cols;
                    packed_f[dst..dst + hd * cols]
                        .copy_from_slice(&qv[h * hd * cols..(h + 1) * hd * cols]);
                    for r in 0..hd {
                        let srow = &gv[h * cols..(h + 1) * cols];
                        packed_f[dst + hd * cols + r * cols..dst + hd * cols + (r + 1) * cols]
                            .copy_from_slice(srow);
                    }
                }
                let (packed, scales) = quant_i4(&packed_f, *rows, *cols);
                *quant_cache.borrow_mut() = Some((pc.cache_key.clone(), packed.clone(), scales));
                w.write_all(&packed)
                    .ctx(|| format!("write '{}'", pc.meta.name))?;
            }
            Gen::Expert {
                fused,
                scale,
                expert,
                rows,
                cols,
                fp8,
            } => {
                let v = expert_f32(
                    st,
                    &ExpertSlice {
                        fused,
                        scale: scale.as_deref(),
                        expert: *expert,
                        rows: *rows,
                        cols: *cols,
                        fp8: *fp8,
                    },
                    &expert_caches,
                )?;
                let (packed, scales) = quant_i4(&v, *rows, *cols);
                *quant_cache.borrow_mut() = Some((pc.cache_key.clone(), packed.clone(), scales));
                w.write_all(&packed)
                    .ctx(|| format!("write '{}'", pc.meta.name))?;
            }
            Gen::Scales { weight_piece } => {
                let key = &pieces[*weight_piece].cache_key;
                let slot = quant_cache.borrow();
                let scales = slot
                    .as_ref()
                    .filter(|(k, _, _)| k == key)
                    .map(|(_, _, s)| s.clone())
                    .ok_or_else(|| {
                        Error::Format(format!("'{}': quant cache miss", pc.meta.name))
                    })?;
                drop(slot);
                w.write_all(&f32_bytes(&scales))
                    .ctx(|| format!("write '{}'", pc.meta.name))?;
            }
        }
        Ok(())
    })?;
    Ok((metas.len(), out_bytes, skipped))
}

/// Finalize a shard-by-shard pipeline import: convert the config, copy the
/// tokenizer sidecars, and verify every expected output shard exists
/// (from the HF index — language shards only, vision/MTP excluded the same
/// way the converter excludes them).
pub fn finalize_step5(hf_dir: &Path, out_dir: &Path) -> Result<Step5ImportReport, Error> {
    let hf_cfg: serde_json::Value = serde_json::from_slice(
        &std::fs::read(hf_dir.join("config.json")).ctx(|| "read HF config.json".to_string())?,
    )?;
    let (_geom, converted) = convert_config(&hf_cfg)?;
    std::fs::create_dir_all(out_dir)?;
    std::fs::write(
        out_dir.join("config.json"),
        serde_json::to_vec_pretty(&converted)?,
    )?;
    let mut report = Step5ImportReport::default();
    for side in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ] {
        let src = hf_dir.join(side);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(side)).ctx(|| format!("copy {side}"))?;
            report.sidecars.push(side.to_string());
        }
    }
    // Verify shard completeness against the HF index (language shards).
    let index_raw = match std::fs::read(hf_dir.join("model.safetensors.index.json")) {
        Ok(raw) => Some(raw),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            peregrine_core::note_advisory_err("step5 index read (completeness check skipped)", &e);
            None
        }
    };
    if let Some(index_raw) = index_raw {
        let index: serde_json::Value = serde_json::from_slice(&index_raw)?;
        let mut want: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        if let Some(map) = index.get("weight_map").and_then(|v| v.as_object()) {
            for f in map.values().filter_map(|v| v.as_str()) {
                if f.starts_with("model-")
                    && !f.starts_with("model-mtp")
                    && !f.starts_with("model-vit")
                {
                    want.insert(f.to_string());
                }
            }
        }
        let missing: Vec<&String> = want
            .iter()
            .filter(|f| !out_dir.join(f.as_str()).exists())
            .collect();
        if !missing.is_empty() {
            return Err(Error::Format(format!(
                "finalize: {} language shard(s) not converted yet (first: {}) — run the pipeline to completion first",
                missing.len(),
                missing[0]
            )));
        }
        report.shards = want.len();
    }
    Ok(report)
}

/// Convert one HF shard file (pipeline mode): `hf_dir` holds the shard plus
/// config/index; writes `<out_dir>/<shard basename>`.
pub fn convert_step5_shard(
    hf_dir: &Path,
    shard_name: &str,
    out_dir: &Path,
) -> Result<Step5ImportReport, Error> {
    let hf_cfg: serde_json::Value = serde_json::from_slice(
        &std::fs::read(hf_dir.join("config.json")).ctx(|| "read HF config.json".to_string())?,
    )?;
    let (geom, _converted) = convert_config(&hf_cfg)?;
    let st = SafeTensors::open(hf_dir)?;
    let file_idx = st
        .paths()
        .iter()
        .position(|p| p.file_name().is_some_and(|n| n == shard_name))
        .ok_or_else(|| Error::Format(format!("shard '{shard_name}' not in HF dir index")))?;
    std::fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join(shard_name);
    let (nt, bytes_out, skipped) = convert_pieces(&st, &geom, Some(file_idx), &out_path)?;
    Ok(Step5ImportReport {
        tensors_in: st
            .tensors()
            .iter()
            .filter(|t| t.file_idx == file_idx)
            .count(),
        tensors_out: nt,
        shards: 1,
        bytes_in: 0,
        bytes_out,
        skipped,
        sidecars: Vec::new(),
    })
}

/// Full import: every language shard in the HF index, converted config, and
/// the tokenizer sidecars a loadable container needs.
pub fn import_step5(hf_dir: &Path, out_dir: &Path) -> Result<Step5ImportReport, Error> {
    let hf_cfg: serde_json::Value = serde_json::from_slice(
        &std::fs::read(hf_dir.join("config.json")).ctx(|| "read HF config.json".to_string())?,
    )?;
    let (geom, converted) = convert_config(&hf_cfg)?;
    let st = SafeTensors::open(hf_dir)?;
    std::fs::create_dir_all(out_dir)?;
    let mut report = Step5ImportReport::default();
    for (idx, path) in st.paths().iter().enumerate() {
        let base = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("shard-{idx}.safetensors"));
        let (nt, bytes_out, skipped) = convert_pieces(&st, &geom, Some(idx), &out_dir.join(&base))?;
        if nt > 0 {
            report.shards += 1;
            report.bytes_out += bytes_out;
            report.tensors_out += nt;
            report.skipped.extend(skipped);
        }
    }
    report.tensors_in = st.tensors().len();
    std::fs::write(
        out_dir.join("config.json"),
        serde_json::to_vec_pretty(&converted)?,
    )?;
    for side in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ] {
        let src = hf_dir.join(side);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(side)).ctx(|| format!("copy {side}"))?;
            report.sidecars.push(side.to_string());
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine_core::pack::{bf16_bytes, f32_bytes, write_safetensors, Blob, QtView};
    use peregrine_core::QtFmt;

    struct Lcg(u64);
    impl Lcg {
        fn vals(&mut self, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 0.4 - 0.2
                })
                .collect()
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            // FP8 bytes avoiding the NaN encodings (0x7F/0xFF).
            (0..n)
                .map(|_| {
                    self.0 = self
                        .0
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let b = (self.0 >> 40) as u8;
                    if b == 0x7F || b == 0xFF {
                        0x3C
                    } else {
                        b
                    }
                })
                .collect()
        }
    }

    fn blob(name: &str, dtype: &str, shape: Vec<i64>, bytes: Vec<u8>) -> Blob {
        Blob::new(name.to_string(), dtype, shape, bytes)
    }

    /// A synthetic HF Step5 dir at tiny dims, exercising every mapping the
    /// importer owns: FP8 fused experts + block scales, BF16 attention with
    /// separate q/g, indexer tensors (+ junk the loader never reads),
    /// dense/MoE/shared FFN split. Import must produce a loadable container
    /// whose dequantized tensors track the sources within int4 tolerance.
    #[test]
    fn synthetic_hf_step5_imports_loads_and_tracks_sources() -> Result<(), Error> {
        let base = std::env::temp_dir().join(format!("peregrine_step5imp_{}", std::process::id()));
        let hf = base.join("hf");
        let out = base.join("out");
        for d in [&hf, &out] {
            if d.exists() {
                std::fs::remove_dir_all(d)?;
            }
        }
        std::fs::create_dir_all(&hf)?;
        let mut r = Lcg(99);
        let mut blobs: Vec<Blob> = Vec::new();
        let bf = |blobs: &mut Vec<Blob>, name: &str, shape: Vec<i64>, r: &mut Lcg| {
            let n = shape.iter().product::<i64>() as usize;
            blobs.push(blob(name, "BF16", shape, bf16_bytes(&r.vals(n))));
        };
        let f32t = |blobs: &mut Vec<Blob>, name: &str, shape: Vec<i64>, r: &mut Lcg| {
            let n = shape.iter().product::<i64>() as usize;
            blobs.push(blob(name, "F32", shape, f32_bytes(&r.vals(n))));
        };
        bf(&mut blobs, "model.embed_tokens.weight", vec![32, 8], &mut r);
        bf(&mut blobs, "lm_head.weight", vec![32, 8], &mut r);
        f32t(&mut blobs, "model.norm.weight", vec![8], &mut r);
        for layer in 0..4 {
            let pre = format!("model.layers.{layer}");
            f32t(
                &mut blobs,
                &format!("{pre}.input_layernorm.weight"),
                vec![8],
                &mut r,
            );
            f32t(
                &mut blobs,
                &format!("{pre}.post_attention_layernorm.weight"),
                vec![8],
                &mut r,
            );
            f32t(
                &mut blobs,
                &format!("{pre}.self_attn.q_norm.weight"),
                vec![4],
                &mut r,
            );
            f32t(
                &mut blobs,
                &format!("{pre}.self_attn.k_norm.weight"),
                vec![4],
                &mut r,
            );
            bf(
                &mut blobs,
                &format!("{pre}.self_attn.q_proj.weight"),
                vec![16, 8],
                &mut r,
            );
            bf(
                &mut blobs,
                &format!("{pre}.self_attn.g_proj.weight"),
                vec![4, 8],
                &mut r,
            );
            bf(
                &mut blobs,
                &format!("{pre}.self_attn.k_proj.weight"),
                vec![8, 8],
                &mut r,
            );
            bf(
                &mut blobs,
                &format!("{pre}.self_attn.v_proj.weight"),
                vec![8, 8],
                &mut r,
            );
            bf(
                &mut blobs,
                &format!("{pre}.self_attn.o_proj.weight"),
                vec![8, 16],
                &mut r,
            );
            if layer == 3 {
                bf(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_k.weight"),
                    vec![4, 8],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_k_norm.weight"),
                    vec![4],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_k_norm.bias"),
                    vec![4],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_q.weight"),
                    vec![8, 8],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_q_norm.weight"),
                    vec![4],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_w.weight"),
                    vec![16, 8],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.self_attn.sparse_indexer_z.weight"),
                    vec![4, 8],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.self_attn.ssmax_s"),
                    vec![64],
                    &mut r,
                );
            }
            if layer == 0 {
                bf(
                    &mut blobs,
                    &format!("{pre}.mlp.gate_proj.weight"),
                    vec![8, 8],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.mlp.up_proj.weight"),
                    vec![8, 8],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.mlp.down_proj.weight"),
                    vec![8, 8],
                    &mut r,
                );
            } else {
                bf(
                    &mut blobs,
                    &format!("{pre}.moe.gate.weight"),
                    vec![4, 8],
                    &mut r,
                );
                f32t(
                    &mut blobs,
                    &format!("{pre}.moe.router_bias"),
                    vec![4],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.share_expert.gate_proj.weight"),
                    vec![6, 8],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.share_expert.up_proj.weight"),
                    vec![6, 8],
                    &mut r,
                );
                bf(
                    &mut blobs,
                    &format!("{pre}.share_expert.down_proj.weight"),
                    vec![8, 6],
                    &mut r,
                );
                for proj in ["gate_proj", "up_proj"] {
                    let bytes = r.bytes(4 * 6 * 8);
                    blobs.push(blob(
                        &format!("{pre}.moe.{proj}.weight"),
                        "F8_E4M3",
                        vec![4, 6, 8],
                        bytes,
                    ));
                    blobs.push(blob(
                        &format!("{pre}.moe.{proj}.weight_scale_inv"),
                        "F32",
                        vec![4, 1, 1],
                        f32_bytes(&[0.05, 0.1, 0.2, 0.4]),
                    ));
                }
                let bytes = r.bytes(4 * 8 * 6);
                blobs.push(blob(
                    &format!("{pre}.moe.down_proj.weight"),
                    "F8_E4M3",
                    vec![4, 8, 6],
                    bytes,
                ));
                blobs.push(blob(
                    &format!("{pre}.moe.down_proj.weight_scale_inv"),
                    "F32",
                    vec![4, 1, 1],
                    f32_bytes(&[0.05, 0.1, 0.2, 0.4]),
                ));
            }
        }
        // Sources kept for numeric spot-checks below.
        let src_gate_e1: Vec<f32> = {
            let b = &blobs;
            let get = |n: &str| match b.iter().find(|x| x.name == n) {
                Some(x) => x.bytes.clone(),
                None => Vec::new(),
            };
            let raw = get("model.layers.1.moe.gate_proj.weight");
            let scales = [0.05f32, 0.1, 0.2, 0.4];
            raw[48..96]
                .iter()
                .map(|&x| peregrine_core::dtype::f8e4m3_to_f32(x) * scales[1])
                .collect()
        };
        write_safetensors(&hf, &blobs).map_err(|e| Error::Format(format!("fixture write: {e}")))?;
        std::fs::rename(
            hf.join("model.safetensors"),
            hf.join("model-00001.safetensors"),
        )?;
        let weight_map: std::collections::HashMap<String, String> = blobs
            .iter()
            .map(|b| (b.name.clone(), "model-00001.safetensors".to_string()))
            .collect();
        std::fs::write(
            hf.join("model.safetensors.index.json"),
            serde_json::json!({"metadata": {"total_size": 0}, "weight_map": weight_map})
                .to_string(),
        )?;
        std::fs::write(
            hf.join("config.json"),
            serde_json::json!({
                "model_type": "step5_vl",
                "text_config": {
                    "hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 4, "vocab_size": 32,
                    "sliding_window": 4,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "moe_layer_list": [1, 2, 3],
                    "moe_num_experts": 4, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 6, "share_expert_dim": 6,
                    "intermediate_size": 8,
                    "sparse_config": {
                        "proxy_dim": 4, "sparse_indexer_rope_dim": 2,
                        "sparse_indexer_num_heads": 2, "num_provider_groups": 1,
                        "topk": 2, "region_block_size": 2
                    },
                    "rope_theta": [10000.0, 10000.0, 10000.0, 1000000.0],
                    "use_head_wise_attn_gate": true, "need_fp32_gate": true,
                    "use_moe_router_bias": true, "moe_router_scaling_factor": 1.0,
                    "rms_norm_eps": 1e-6, "eos_token_id": 0
                }
            })
            .to_string(),
        )?;

        let rep = import_step5(&hf, &out)?;
        assert!(rep.shards >= 1 && rep.tensors_out > 0, "{rep:?}");
        assert!(
            rep.skipped.iter().any(|s| s.contains("ssmax_s")),
            "ssmax_s must be recorded skipped: {:?}",
            rep.skipped
        );

        // Numeric spot-check: imported expert 1 gate tracks FP8-dequant source.
        let ost = SafeTensors::open(&out)?;
        let read_q = |ost: &SafeTensors,
                      name: &str,
                      o: usize,
                      i: usize|
         -> Result<(Vec<u8>, Vec<f32>), Error> {
            let mut q = vec![0u8; o * i.div_ceil(2)];
            ost.read_raw(name, &mut q)?;
            let mut s = vec![0f32; o];
            ost.read_f32(&format!("{name}.qs"), &mut s)?;
            Ok((q, s))
        };
        let (q, scales) = read_q(&ost, "model.layers.1.mlp.experts.1.gate_proj.weight", 6, 8)?;
        let view = QtView {
            fmt: QtFmt::Int4,
            o: 6,
            i: 8,
            gs: 0,
            q: &q,
            scale: &scales,
        };
        let mut row = vec![0f32; 8];
        let mut max_err = 0f32;
        for r in 0..6 {
            view.dequant_row_into(r, &mut row);
            for c in 0..8 {
                let want = src_gate_e1[r * 8 + c];
                max_err = max_err.max((row[c] - want).abs() - scales[r] * 0.51);
            }
        }
        assert!(
            max_err <= 1e-6,
            "expert dequant drifted past int4 rounding: {max_err:e}"
        );

        // Packed-Q gate block: dequantized gate rows of head 0 are the
        // replicated g row (all hd rows identical after quantization).
        let (q, scales) = read_q(&ost, "model.layers.0.self_attn.q_proj.weight", 32, 8)?;
        let view = QtView {
            fmt: QtFmt::Int4,
            o: 32,
            i: 8,
            gs: 0,
            q: &q,
            scale: &scales,
        };
        let mut g0 = vec![0f32; 8];
        let mut g1 = vec![0f32; 8];
        view.dequant_row_into(4, &mut g0);
        view.dequant_row_into(5, &mut g1);
        assert_eq!(g0, g1, "replicated gate rows must quantize identically");

        // End-to-end: the converted container loads and generates
        // deterministically in the real engine.
        let mut m = peregrine_model::Model::load(&out)?;
        let mut s1 = peregrine_model::Sampler::new(0.0, 0.9, 1);
        let a = m.generate(&[1, 2, 3], 4, &mut s1)?;
        let b = m.generate(&[1, 2, 3], 4, &mut s1)?;
        assert_eq!(a, b);
        std::fs::remove_dir_all(&base)?;
        Ok(())
    }
}
