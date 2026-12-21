//! Native layer-by-layer off-disk streaming executor for `unifur-modules/1`
//! stores (shared base + plug-in MoSME expert layers).
//!
//! Previously, `peregrine-serve --nina-modules` kept unselected specialist
//! folders on disk and shelled out to `dblocks nina chat --modules`, which
//! composed and executed the entire model inside Burn RAM. This module wires
//! [`peregrine_core::module_store::ModuleStore::read_parts`] directly into a
//! streaming forward pass:
//!
//! 1. Only `manifest.json` and `config.json` are parsed when opening.
//! 2. `base/embed.safetensors` is read to embed the input bytes and compute
//!    the timestep-zero conditioning vector (`t = 0.0`).
//! 3. Each trunk layer `0..num_layers` is read from disk **one layer at a
//!    time** (its `base/layer-NNN.safetensors` plus only the selected
//!    expert's `experts/<group>/<key>/layer-NNN.safetensors`), executed with
//!    mandatory `Verify::Full` SHA-256 verification, and dropped before layer
//!    `i + 1` is read.
//! 4. `base/norm.safetensors` final-norms the hidden state and projects via
//!    the tied `token_embedding` matrix.
//!
//! # Honest scope
//!
//! - When `base/head.safetensors` has zero `readout.weight` and
//!   `readout.bias`, the geometric stream is an exact no-op and this trunk
//!   pass matches `GeometricStudent::forward`.
//! - When `readout.weight` or `readout.bias` is non-zero, this executor sets
//!   [`NinaStreamStats::geom_stream_active`] to `true` and reports that the
//!   streamed pass covers the trunk only (not the geometric residual writer).
//! - Unselected experts' layer files are never opened or read.

use std::collections::BTreeMap;
use std::path::Path;

use peregrine_core::module_store::{ModuleStore, PartRole, Verify};
use peregrine_core::Error;
use serde_json::Value;

use crate::math::{rmsnorm, siluf, softmax};

const LINEAR_EPS: f32 = 1e-6;
const ROTARY_BASE: f64 = 10_000.0;
const DEFAULT_NORM_EPS: f32 = 1e-12;

/// Parsed subset of `unifur-modules/1`'s `config.json`.
#[derive(Debug, Clone)]
pub struct NinaModuleConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub context: usize,
    pub intermediate_size: usize,
    pub cond_hidden_size: usize,
    pub frequency_embedding_size: usize,
    pub rotary_fraction: f64,
    pub qk_norm: bool,
    pub experts_per_box: usize,
    pub top_box: usize,
    pub top_expert: usize,
    pub mosme_every: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub attention_schedule: String,
    pub geom_slots: usize,
    pub geom_dim: usize,
    pub geom_refine_steps: usize,
    pub ncm_concept_codes: usize,
    pub geom_cond_hidden: usize,
    pub geom_frequency: usize,
    pub geom_norm_eps: f32,
}

impl NinaModuleConfig {
    fn from_json(v: &Value) -> Result<Self, Error> {
        let u = |key: &str| -> Result<usize, Error> {
            v.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::Format(format!("nina_stream config missing integer '{key}'")))
        };
        let hidden_size = u("hidden_size")?;
        let num_layers = u("num_layers")?;
        let num_heads = u("num_heads")?;
        let num_kv_heads = u("num_kv_heads")?;
        if hidden_size == 0 || num_layers == 0 || num_heads == 0 || num_kv_heads == 0 {
            return Err(Error::Format(
                "nina_stream config requires positive hidden/layers/heads/kv_heads".into(),
            ));
        }
        if !hidden_size.is_multiple_of(num_heads) || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(Error::Format(format!(
                "nina_stream config head divisibility mismatch: h={hidden_size} heads={num_heads} kv={num_kv_heads}"
            )));
        }
        let head_dim = hidden_size / num_heads;
        let rotary_fraction = v
            .get("rotary_fraction")
            .and_then(Value::as_f64)
            .unwrap_or(0.25);
        if !(0.0..=1.0).contains(&rotary_fraction) {
            return Err(Error::Format(format!(
                "nina_stream rotary_fraction {rotary_fraction} out of [0, 1]"
            )));
        }
        let rotary_dim = ((head_dim as f64) * rotary_fraction).floor() as usize;
        if !rotary_dim.is_multiple_of(2) {
            return Err(Error::Format(format!(
                "nina_stream rotary_dim {rotary_dim} must be even (head_dim={head_dim}, fraction={rotary_fraction})"
            )));
        }
        Ok(Self {
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            context: u("context")?,
            intermediate_size: u("intermediate_size")?,
            cond_hidden_size: u("cond_hidden_size")?,
            frequency_embedding_size: u("frequency_embedding_size")?,
            rotary_fraction,
            qk_norm: v.get("qk_norm").and_then(Value::as_bool).unwrap_or(true),
            experts_per_box: u("experts_per_box")?,
            top_box: v.get("top_box").and_then(Value::as_u64).unwrap_or(1) as usize,
            top_expert: v.get("top_expert").and_then(Value::as_u64).unwrap_or(1) as usize,
            mosme_every: u("mosme_every")?,
            vocab_size: u("vocab_size")?,
            norm_eps: DEFAULT_NORM_EPS,
            attention_schedule: v
                .get("attention")
                .and_then(Value::as_str)
                .unwrap_or("3:1")
                .to_string(),
            geom_slots: v.get("geom_slots").and_then(Value::as_u64).unwrap_or(0) as usize,
            geom_dim: v.get("geom_dim").and_then(Value::as_u64).unwrap_or(0) as usize,
            geom_refine_steps: v
                .get("geom_refine_steps")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            ncm_concept_codes: v
                .get("ncm_concept_codes")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            geom_cond_hidden: v
                .get("geom_cond_hidden")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            geom_frequency: v
                .get("geom_frequency")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            geom_norm_eps: 1e-5,
        })
    }

    fn is_mosme_layer(&self, layer: usize) -> bool {
        let n = self.mosme_every.max(1);
        layer % n == n - 1
    }

    fn is_dense_attention(&self, layer: usize) -> bool {
        match self.attention_schedule.as_str() {
            "dense" | "full" => true,
            "linear" => false,
            "3:1" => layer % 4 == 3,
            "7:1" => layer % 8 == 7,
            "1:1" => layer % 2 == 1,
            _ => layer % 4 == 3,
        }
    }
}

/// Measured proof of layer-by-layer streaming during one forward pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NinaStreamStats {
    pub layers_streamed: usize,
    pub peak_layer_bytes: u64,
    pub total_bytes_read: u64,
    pub verified_files: usize,
    /// True when `base/head.safetensors` has non-zero `readout` weights.
    pub geom_stream_active: bool,
    /// True when the causal geometric residual stream (`geometric_pass`)
    /// was actually executed into the final hidden state.
    pub geom_stream_executed: bool,
}

/// Output of one streamed `unifur-modules/1` forward pass.
#[derive(Debug, Clone)]
pub struct NinaStreamOutput {
    /// Logits for the final sequence position, length `vocab_size`.
    pub last_logits: Vec<f32>,
    pub stats: NinaStreamStats,
}

/// Deterministic anti-repetition controls for streamed byte generation.
///
/// Small byte models under pure `argmax` readily fall into repeating loops
/// (`"and and and "`, `"   "`). Defaulting `repetition_penalty` to `1.0` and
/// `no_repeat_ngram_size` to `0` keeps raw greedy parity exact; enabling them
/// suppresses loops without mutating model weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NinaDecodeOptions {
    pub max_new_tokens: usize,
    pub eos_token: Option<u16>,
    /// Ctrl/HF multiplicative penalty on recent generated tokens (`1.0` = off).
    pub repetition_penalty: f32,
    /// Trailing generated-token window inspected by `repetition_penalty`.
    pub repetition_window: usize,
    /// Block any token that would repeat a generated n-gram of this length (`0` = off).
    pub no_repeat_ngram_size: usize,
}

impl Default for NinaDecodeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            eos_token: Some(257),
            repetition_penalty: 1.0,
            repetition_window: 64,
            no_repeat_ngram_size: 0,
        }
    }
}

/// Apply multiplicative repetition penalty and exact n-gram loop blocking
/// in-place over `logits`, reading only `generated` (never banning prompt tokens).
pub fn apply_decode_penalties(logits: &mut [f32], generated: &[u16], opts: &NinaDecodeOptions) {
    if opts.repetition_penalty > 1.0 && opts.repetition_window > 0 && !generated.is_empty() {
        let start = generated.len().saturating_sub(opts.repetition_window);
        let p = opts.repetition_penalty;
        for &tok in &generated[start..] {
            let idx = usize::from(tok);
            if let Some(val) = logits.get_mut(idx) {
                if val.is_finite() {
                    if *val > 0.0 {
                        *val /= p;
                    } else {
                        *val *= p;
                    }
                }
            }
        }
    }
    let n = opts.no_repeat_ngram_size;
    if n >= 2 && generated.len() >= n - 1 {
        let prefix = &generated[generated.len() - (n - 1)..];
        let mut banned = Vec::new();
        for win in generated.windows(n) {
            if &win[..n - 1] == prefix {
                banned.push(usize::from(win[n - 1]));
            }
        }
        if !banned.is_empty() {
            let finite_count = logits.iter().filter(|v| v.is_finite()).count();
            // Keep at least one selectable token if every candidate would be banned.
            if banned.len() < finite_count {
                for idx in banned {
                    if let Some(val) = logits.get_mut(idx) {
                        *val = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
}

/// Layer-by-layer streaming runner over a `unifur-modules/1` directory.
pub struct NinaModuleStreamer {
    store: ModuleStore,
    config: NinaModuleConfig,
    verify: Verify,
    threads: usize,
}

impl NinaModuleStreamer {
    /// Open `store_dir` reading only `config.json` and `manifest.json`.
    pub fn open(store_dir: &Path, verify: Verify, threads: usize) -> Result<Self, Error> {
        let cfg_path = store_dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| Error::Format(format!("reading '{}': {e}", cfg_path.display())))?;
        let cfg_json: Value = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| Error::Format(format!("parsing '{}': {e}", cfg_path.display())))?;
        let config = NinaModuleConfig::from_json(&cfg_json)?;
        let store = ModuleStore::open(store_dir)?;
        Ok(Self {
            store,
            config,
            verify,
            threads: threads.max(1),
        })
    }

    pub fn config(&self) -> &NinaModuleConfig {
        &self.config
    }

    /// Generate up to `opts.max_new_tokens` bytes greedily with optional
    /// anti-repetition controls, streaming one layer at a time from disk.
    pub fn generate_tokens(
        &self,
        prompt_tokens: &[u16],
        expert: (&str, &str),
        opts: &NinaDecodeOptions,
    ) -> Result<(Vec<u16>, NinaStreamStats), Error> {
        let mut tokens = prompt_tokens.to_vec();
        let mut generated = Vec::with_capacity(opts.max_new_tokens);
        let mut agg = NinaStreamStats {
            layers_streamed: 0,
            peak_layer_bytes: 0,
            total_bytes_read: 0,
            verified_files: 0,
            geom_stream_active: false,
            geom_stream_executed: false,
        };
        for _ in 0..opts.max_new_tokens {
            if tokens.len() >= self.config.context {
                break;
            }
            let mut out = self.forward_last_logits(&tokens, expert)?;
            agg.layers_streamed += out.stats.layers_streamed;
            agg.peak_layer_bytes = agg.peak_layer_bytes.max(out.stats.peak_layer_bytes);
            agg.total_bytes_read += out.stats.total_bytes_read;
            agg.verified_files += out.stats.verified_files;
            agg.geom_stream_active |= out.stats.geom_stream_active;
            agg.geom_stream_executed |= out.stats.geom_stream_executed;
            apply_decode_penalties(&mut out.last_logits, &generated, opts);
            let next = out
                .last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u16)
                .ok_or_else(|| Error::Format("nina_stream: empty logits".into()))?;
            if opts.eos_token == Some(next) {
                break;
            }
            tokens.push(next);
            generated.push(next);
        }
        Ok((generated, agg))
    }

    fn find_part(&self, role: &PartRole, layer: Option<usize>, suffix: &str) -> Result<usize, Error> {
        self.store
            .parts()
            .iter()
            .position(|p| {
                p.role == *role
                    && p.layer == layer
                    && p.path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n == suffix)
            })
            .ok_or_else(|| {
                Error::Format(format!(
                    "nina_stream: missing part role={role:?} layer={layer:?} file={suffix}"
                ))
            })
    }

    /// Stream one forward pass over `tokens` using the selected expert
    /// `(group, key)` (e.g. `("coding", "rust")` or `("field", "general")`).
    pub fn forward_last_logits(
        &self,
        tokens: &[u16],
        expert: (&str, &str),
    ) -> Result<NinaStreamOutput, Error> {
        if tokens.is_empty() {
            return Err(Error::Format("nina_stream: empty token sequence".into()));
        }
        if tokens.len() > self.config.context {
            return Err(Error::Format(format!(
                "nina_stream: sequence length {} exceeds context {}",
                tokens.len(),
                self.config.context
            )));
        }
        for &t in tokens {
            if usize::from(t) >= self.config.vocab_size {
                return Err(Error::Format(format!(
                    "nina_stream: token id {t} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let n = tokens.len();
        let mut stats = NinaStreamStats {
            layers_streamed: 0,
            peak_layer_bytes: 0,
            total_bytes_read: 0,
            verified_files: 0,
            geom_stream_active: false,
            geom_stream_executed: false,
        };

        // 1. Load embedding & timestep-0 conditioning (`base/embed.safetensors`).
        let embed_part = self.find_part(&PartRole::Base, None, "embed.safetensors")?;
        let embed_tensors = read_map(
            &self.store,
            embed_part,
            &[
                "model.token_embedding.weight",
                "model.time_embedder.linear_1.weight",
                "model.time_embedder.linear_1.bias",
                "model.time_embedder.linear_2.weight",
                "model.time_embedder.linear_2.bias",
            ],
            self.verify,
            self.threads,
        )?;
        stats.total_bytes_read += self.store.parts()[embed_part].bytes;
        stats.verified_files += 1;

        let tok_emb = get_t(&embed_tensors, "model.token_embedding.weight")?;
        let mut x = vec![0.0f32; n * h];
        for (pos, &tok) in tokens.iter().enumerate() {
            let src = usize::from(tok) * h;
            x[pos * h..(pos + 1) * h].copy_from_slice(&tok_emb[src..src + h]);
        }
        let cond = compute_conditioning(
            cfg.frequency_embedding_size,
            cfg.cond_hidden_size,
            get_t(&embed_tensors, "model.time_embedder.linear_1.weight")?,
            get_t(&embed_tensors, "model.time_embedder.linear_1.bias")?,
            get_t(&embed_tensors, "model.time_embedder.linear_2.weight")?,
            get_t(&embed_tensors, "model.time_embedder.linear_2.bias")?,
        );

        let expert_role = PartRole::Expert {
            group: expert.0.to_string(),
            key: expert.1.to_string(),
        };

        // 2. Stream each layer off disk one at a time, dropping weights on loop exit.
        for layer in 0..cfg.num_layers {
            let fname = format!("layer-{layer:03}.safetensors");
            let base_part = self.find_part(&PartRole::Base, Some(layer), &fname)?;
            let mut layer_bytes = self.store.parts()[base_part].bytes;
            let mut req_names: Vec<String> = vec![
                format!("model.layers.{layer}.ada_ln.linear.weight"),
                format!("model.layers.{layer}.ada_ln.linear.bias"),
                format!("model.layers.{layer}.layernorm_before.Rms.weight"),
                format!("model.layers.{layer}.layernorm_after.Rms.weight"),
                format!("model.layers.{layer}.attention.query.weight"),
                format!("model.layers.{layer}.attention.query.bias"),
                format!("model.layers.{layer}.attention.key.weight"),
                format!("model.layers.{layer}.attention.key.bias"),
                format!("model.layers.{layer}.attention.value.weight"),
                format!("model.layers.{layer}.attention.value.bias"),
                format!("model.layers.{layer}.attention.dense.weight"),
                format!("model.layers.{layer}.attention.dense.bias"),
            ];
            if cfg.qk_norm {
                req_names.push(format!("model.layers.{layer}.attention.q_norm.weight"));
                req_names.push(format!("model.layers.{layer}.attention.k_norm.weight"));
            }
            let is_mosme = cfg.is_mosme_layer(layer);
            if !is_mosme {
                req_names.push(format!("model.layers.{layer}.mlp.Dense.fc_in.weight"));
                req_names.push(format!("model.layers.{layer}.mlp.Dense.fc_in.bias"));
                req_names.push(format!("model.layers.{layer}.mlp.Dense.fc_out.weight"));
                req_names.push(format!("model.layers.{layer}.mlp.Dense.fc_out.bias"));
            }

            let mut requests: Vec<(usize, &str)> =
                req_names.iter().map(|s| (base_part, s.as_str())).collect();

            let exp_names: Vec<String> = if is_mosme {
                let exp_part = self.find_part(&expert_role, Some(layer), &fname)?;
                layer_bytes += self.store.parts()[exp_part].bytes;
                let mut names = vec![
                    format!("model.layers.{layer}.mlp.expert_router.linear.weight"),
                    format!("model.layers.{layer}.mlp.expert_router.linear.bias"),
                    format!("model.layers.{layer}.mlp.mask"),
                ];
                for e in 0..cfg.experts_per_box {
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_in.weight"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_in.bias"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_out.weight"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_out.bias"));
                }
                stats.verified_files += 1;
                names
            } else {
                Vec::new()
            };
            if is_mosme {
                let exp_part = self.find_part(&expert_role, Some(layer), &fname)?;
                for name in &exp_names {
                    requests.push((exp_part, name.as_str()));
                }
            }

            let values = self.store.read_parts(&requests, self.verify, self.threads)?;
            let mut tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
            for ((_, name), vals) in requests.iter().zip(values) {
                tensors.insert((*name).to_string(), vals);
            }
            stats.total_bytes_read += layer_bytes;
            stats.peak_layer_bytes = stats.peak_layer_bytes.max(layer_bytes);
            stats.verified_files += 1;
            stats.layers_streamed += 1;

            // adaLN modulation: `SiLU(Linear(cond))` -> [6*h]
            let mut mods = linear_row(
                &cond,
                cfg.cond_hidden_size,
                6 * h,
                get_t(&tensors, &format!("model.layers.{layer}.ada_ln.linear.weight"))?,
                get_t(&tensors, &format!("model.layers.{layer}.ada_ln.linear.bias"))?,
            );
            for v in &mut mods {
                *v = siluf(*v);
            }
            let (shift_msa, scale_msa, gate_msa) = (&mods[0..h], &mods[h..2 * h], &mods[2 * h..3 * h]);
            let (shift_mlp, scale_mlp, gate_mlp) =
                (&mods[3 * h..4 * h], &mods[4 * h..5 * h], &mods[5 * h..6 * h]);

            // Attention branch
            let ln1 = get_t(&tensors, &format!("model.layers.{layer}.layernorm_before.Rms.weight"))?;
            let mut normed = vec![0.0f32; n * h];
            for pos in 0..n {
                rmsnorm(
                    &mut normed[pos * h..(pos + 1) * h],
                    &x[pos * h..(pos + 1) * h],
                    ln1,
                    cfg.norm_eps,
                );
                for c in 0..h {
                    normed[pos * h + c] = normed[pos * h + c] * (1.0 + scale_msa[c]) + shift_msa[c];
                }
            }
            let attended = run_attention(cfg, layer, n, &normed, &tensors)?;
            for pos in 0..n {
                for c in 0..h {
                    x[pos * h + c] += attended[pos * h + c] * gate_msa[c];
                }
            }

            // MLP branch (dense or single-box MoSME with selected expert)
            let ln2 = get_t(&tensors, &format!("model.layers.{layer}.layernorm_after.Rms.weight"))?;
            let mut mlp_in = vec![0.0f32; n * h];
            for pos in 0..n {
                rmsnorm(
                    &mut mlp_in[pos * h..(pos + 1) * h],
                    &x[pos * h..(pos + 1) * h],
                    ln2,
                    cfg.norm_eps,
                );
                for c in 0..h {
                    mlp_in[pos * h + c] = mlp_in[pos * h + c] * (1.0 + scale_mlp[c]) + shift_mlp[c];
                }
            }
            let mlp_out = if is_mosme {
                run_mosme_expert(cfg, layer, n, &mlp_in, &cond, &tensors)?
            } else {
                run_dense_mlp(
                    n,
                    h,
                    cfg.intermediate_size,
                    &mlp_in,
                    get_t(&tensors, &format!("model.layers.{layer}.mlp.Dense.fc_in.weight"))?,
                    get_t(&tensors, &format!("model.layers.{layer}.mlp.Dense.fc_in.bias"))?,
                    get_t(&tensors, &format!("model.layers.{layer}.mlp.Dense.fc_out.weight"))?,
                    get_t(&tensors, &format!("model.layers.{layer}.mlp.Dense.fc_out.bias"))?,
                )
            };
            for pos in 0..n {
                for c in 0..h {
                    x[pos * h + c] += mlp_out[pos * h + c] * gate_mlp[c];
                }
            }
            // `tensors` drops here before the next layer is read from disk.
        }

        // 3. Apply the causal geometric residual stream (`base/head.safetensors`)
        // when `readout.weight` or `readout.bias` is non-zero.
        if let Ok(head_part) = self.find_part(&PartRole::Base, None, "head.safetensors") {
            let head_vals = self.store.read_parts(
                &[(head_part, "readout.weight"), (head_part, "readout.bias")],
                self.verify,
                self.threads,
            )?;
            stats.total_bytes_read += self.store.parts()[head_part].bytes;
            stats.verified_files += 1;
            stats.geom_stream_active = head_vals.iter().flatten().any(|v| *v != 0.0);
            if stats.geom_stream_active {
                let geom_names = [
                    "slot_init.weight",
                    "slot_init.bias",
                    "geom.attn_tau",
                    "geom.repulsion",
                    "geom.metric.lower",
                    "geom.metric.log_diag",
                    "geom.sigma_embedder.linear_1.weight",
                    "geom.sigma_embedder.linear_1.bias",
                    "geom.sigma_embedder.linear_2.weight",
                    "geom.sigma_embedder.linear_2.bias",
                    "geom.film_scale.weight",
                    "geom.film_scale.bias",
                    "geom.film_shift.weight",
                    "geom.film_shift.bias",
                    "geom.norm_tokens.gamma",
                    "geom.norm_tokens.beta",
                    "geom.q_proj.weight",
                    "geom.q_proj.bias",
                    "geom.k_proj.weight",
                    "geom.k_proj.bias",
                    "geom.v_proj.weight",
                    "geom.v_proj.bias",
                    "readout.weight",
                    "readout.bias",
                ];
                let head_map = read_map(&self.store, head_part, &geom_names, self.verify, self.threads)?;
                let delta_last = run_causal_geom_last(cfg, n, &x, &head_map)?;
                for c in 0..h {
                    x[(n - 1) * h + c] += delta_last[c];
                }
                stats.geom_stream_executed = true;
            }
        }

        // 4. Final RMSNorm + tied embedding logits for the last position.
        let norm_part = self.find_part(&PartRole::Base, None, "norm.safetensors")?;
        let norm_map = read_map(
            &self.store,
            norm_part,
            &["model.final_norm.Rms.weight"],
            self.verify,
            self.threads,
        )?;
        stats.total_bytes_read += self.store.parts()[norm_part].bytes;
        stats.verified_files += 1;

        let mut last_normed = vec![0.0f32; h];
        rmsnorm(
            &mut last_normed,
            &x[(n - 1) * h..n * h],
            get_t(&norm_map, "model.final_norm.Rms.weight")?,
            cfg.norm_eps,
        );
        let mut last_logits = vec![0.0f32; cfg.vocab_size];
        for (v, out) in last_logits.iter_mut().enumerate() {
            let row = &tok_emb[v * h..(v + 1) * h];
            let mut acc = 0.0f32;
            for c in 0..h {
                acc += last_normed[c] * row[c];
            }
            *out = acc;
        }

        Ok(NinaStreamOutput { last_logits, stats })
    }
}

fn read_map(
    store: &ModuleStore,
    part: usize,
    names: &[&str],
    verify: Verify,
    threads: usize,
) -> Result<BTreeMap<String, Vec<f32>>, Error> {
    let reqs: Vec<(usize, &str)> = names.iter().map(|n| (part, *n)).collect();
    let vals = store.read_parts(&reqs, verify, threads)?;
    let mut map = BTreeMap::new();
    for (name, val) in names.iter().zip(vals) {
        map.insert((*name).to_string(), val);
    }
    Ok(map)
}

fn get_t<'a>(map: &'a BTreeMap<String, Vec<f32>>, name: &str) -> Result<&'a [f32], Error> {
    map.get(name)
        .map(Vec::as_slice)
        .ok_or_else(|| Error::Format(format!("nina_stream: missing tensor '{name}'")))
}

/// Burn `Linear` layout: weight is `[d_in, d_out]`, computing `x @ W + b`.
fn linear_row(x: &[f32], d_in: usize, d_out: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = b.to_vec();
    for i in 0..d_in {
        let xi = x[i];
        let row = &w[i * d_out..(i + 1) * d_out];
        for o in 0..d_out {
            out[o] += xi * row[o];
        }
    }
    out
}

fn linear_seq(x: &[f32], n: usize, d_in: usize, d_out: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; n * d_out];
    for pos in 0..n {
        let row = linear_row(&x[pos * d_in..(pos + 1) * d_in], d_in, d_out, w, b);
        out[pos * d_out..(pos + 1) * d_out].copy_from_slice(&row);
    }
    out
}

fn exact_gelu(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7).
    let z = (x as f64) / std::f64::consts::SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t
        + 0.254_829_592)
        * t;
    let erf = sign * (1.0 - poly * (-az * az).exp());
    (0.5 * (x as f64) * (1.0 + erf)) as f32
}

fn compute_conditioning(
    freq_dim: usize,
    cond_dim: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
) -> Vec<f32> {
    // At t = 0.0: cos(0) = 1.0 for first half, sin(0) = 0.0 for second half.
    let half = freq_dim / 2;
    let mut t_freq = vec![0.0f32; freq_dim];
    for v in t_freq.iter_mut().take(half) {
        *v = 1.0;
    }
    let mut h1 = linear_row(&t_freq, freq_dim, cond_dim, w1, b1);
    for v in &mut h1 {
        *v = siluf(*v);
    }
    let mut cond = linear_row(&h1, cond_dim, cond_dim, w2, b2);
    for v in &mut cond {
        *v = siluf(*v);
    }
    cond
}

fn apply_rotary_partial_row(head: &mut [f32], pos: usize, rotary_dim: usize) {
    if rotary_dim == 0 {
        return;
    }
    let half = rotary_dim / 2;
    for i in 0..half {
        let exponent = -2.0 * (i as f64) / (rotary_dim as f64);
        let freq = ROTARY_BASE.powf(exponent);
        let angle = (pos as f64) * freq;
        let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
        let x1 = head[i];
        let x2 = head[i + half];
        head[i] = x1 * cos - x2 * sin;
        head[i + half] = x2 * cos + x1 * sin;
    }
}

fn run_attention(
    cfg: &NinaModuleConfig,
    layer: usize,
    n: usize,
    normed: &[f32],
    tensors: &BTreeMap<String, Vec<f32>>,
) -> Result<Vec<f32>, Error> {
    let h = cfg.hidden_size;
    let nh = cfg.num_heads;
    let nkv = cfg.num_kv_heads;
    let hd = h / nh;
    let kv_dim = nkv * hd;
    let rotary_dim = ((hd as f64) * cfg.rotary_fraction).floor() as usize;

    let mut q = linear_seq(
        normed,
        n,
        h,
        h,
        get_t(tensors, &format!("model.layers.{layer}.attention.query.weight"))?,
        get_t(tensors, &format!("model.layers.{layer}.attention.query.bias"))?,
    );
    let mut k = linear_seq(
        normed,
        n,
        h,
        kv_dim,
        get_t(tensors, &format!("model.layers.{layer}.attention.key.weight"))?,
        get_t(tensors, &format!("model.layers.{layer}.attention.key.bias"))?,
    );
    let v = linear_seq(
        normed,
        n,
        h,
        kv_dim,
        get_t(tensors, &format!("model.layers.{layer}.attention.value.weight"))?,
        get_t(tensors, &format!("model.layers.{layer}.attention.value.bias"))?,
    );

    if cfg.qk_norm {
        let qn = get_t(tensors, &format!("model.layers.{layer}.attention.q_norm.weight"))?;
        let kn = get_t(tensors, &format!("model.layers.{layer}.attention.k_norm.weight"))?;
        for pos in 0..n {
            for head in 0..nh {
                let slice = &mut q[pos * h + head * hd..pos * h + (head + 1) * hd];
                let copy = slice.to_vec();
                rmsnorm(slice, &copy, qn, 1e-6);
            }
            for head in 0..nkv {
                let slice = &mut k[pos * kv_dim + head * hd..pos * kv_dim + (head + 1) * hd];
                let copy = slice.to_vec();
                rmsnorm(slice, &copy, kn, 1e-6);
            }
        }
    }

    for pos in 0..n {
        for head in 0..nh {
            apply_rotary_partial_row(
                &mut q[pos * h + head * hd..pos * h + (head + 1) * hd],
                pos,
                rotary_dim,
            );
        }
        for head in 0..nkv {
            apply_rotary_partial_row(
                &mut k[pos * kv_dim + head * hd..pos * kv_dim + (head + 1) * hd],
                pos,
                rotary_dim,
            );
        }
    }

    let mut ctx = vec![0.0f32; n * h];
    if cfg.is_dense_attention(layer) {
        for head in 0..nh {
            let kvh = head % nkv;
            for pos in 0..n {
                let qrow = &q[pos * h + head * hd..pos * h + (head + 1) * hd];
                let mut scores = vec![0.0f32; pos + 1];
                for (j, score) in scores.iter_mut().enumerate().take(pos + 1) {
                    let krow = &k[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qrow[d] * krow[d];
                    }
                    // `1 / sqrt(head_dim)` is already folded into `query.weight`/`bias` in Unifur.
                    *score = dot;
                }
                softmax(&mut scores);
                let out = &mut ctx[pos * h + head * hd..pos * h + (head + 1) * hd];
                for (j, &w) in scores.iter().enumerate() {
                    let vrow = &v[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        out[d] += w * vrow[d];
                    }
                }
            }
        }
    } else {
        // `elu(x) + 1 = max(x, 0) + exp(min(x, 0))` (positive for all x).
        let feat = |val: f32| if val >= 0.0 { val + 1.0 } else { val.exp() };
        for head in 0..nh {
            let kvh = head % nkv;
            let mut s_mat = vec![0.0f32; hd * hd];
            let mut z_vec = vec![0.0f32; hd];
            for pos in 0..n {
                let krow = &k[pos * kv_dim + kvh * hd..pos * kv_dim + (kvh + 1) * hd];
                let vrow = &v[pos * kv_dim + kvh * hd..pos * kv_dim + (kvh + 1) * hd];
                let qrow = &q[pos * h + head * hd..pos * h + (head + 1) * hd];
                for d in 0..hd {
                    let fk = feat(krow[d]);
                    z_vec[d] += fk;
                    let srow = &mut s_mat[d * hd..(d + 1) * hd];
                    for m in 0..hd {
                        srow[m] += fk * vrow[m];
                    }
                }
                let mut denom = LINEAR_EPS;
                let out = &mut ctx[pos * h + head * hd..pos * h + (head + 1) * hd];
                for d in 0..hd {
                    let fq = feat(qrow[d]);
                    denom += fq * z_vec[d];
                    let srow = &s_mat[d * hd..(d + 1) * hd];
                    for m in 0..hd {
                        out[m] += fq * srow[m];
                    }
                }
                for slot in out.iter_mut().take(hd) {
                    *slot /= denom;
                }
            }
        }
    }

    Ok(linear_seq(
        &ctx,
        n,
        h,
        h,
        get_t(tensors, &format!("model.layers.{layer}.attention.dense.weight"))?,
        get_t(tensors, &format!("model.layers.{layer}.attention.dense.bias"))?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_dense_mlp(
    n: usize,
    h: usize,
    inter: usize,
    x: &[f32],
    w_in: &[f32],
    b_in: &[f32],
    w_out: &[f32],
    b_out: &[f32],
) -> Vec<f32> {
    let mut mid = linear_seq(x, n, h, inter, w_in, b_in);
    for v in &mut mid {
        *v = exact_gelu(*v);
    }
    linear_seq(&mid, n, inter, h, w_out, b_out)
}

fn run_mosme_expert(
    cfg: &NinaModuleConfig,
    layer: usize,
    n: usize,
    mlp_in: &[f32],
    cond: &[f32],
    tensors: &BTreeMap<String, Vec<f32>>,
) -> Result<Vec<f32>, Error> {
    let h = cfg.hidden_size;
    let c = cfg.cond_hidden_size;
    let e_cnt = cfg.experts_per_box;
    let top_k = cfg.top_expert.clamp(1, e_cnt);
    let r_in = c + h;
    let rw = get_t(
        tensors,
        &format!("model.layers.{layer}.mlp.expert_router.linear.weight"),
    )?;
    let rb = get_t(
        tensors,
        &format!("model.layers.{layer}.mlp.expert_router.linear.bias"),
    )?;
    let mask = get_t(tensors, &format!("model.layers.{layer}.mlp.mask"))?;

    let mut out = vec![0.0f32; n * h];
    for pos in 0..n {
        let mut router_x = Vec::with_capacity(r_in);
        router_x.extend_from_slice(cond);
        router_x.extend_from_slice(&mlp_in[pos * h..(pos + 1) * h]);
        let mut logits = linear_row(&router_x, r_in, e_cnt, rw, rb);
        for (e, logit) in logits.iter_mut().enumerate() {
            *logit += mask[e];
        }
        softmax(&mut logits);
        let mut order: Vec<usize> = (0..e_cnt).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let mut gate_sum = 0.0f32;
        for &idx in order.iter().take(top_k) {
            gate_sum += logits[idx];
        }
        let denom = if gate_sum > 0.0 { gate_sum } else { 1.0 };
        for &idx in order.iter().take(top_k) {
            let g = logits[idx] / denom;
            if g == 0.0 {
                continue;
            }
            let e_out = run_dense_mlp(
                1,
                h,
                cfg.intermediate_size,
                &mlp_in[pos * h..(pos + 1) * h],
                get_t(
                    tensors,
                    &format!("model.layers.{layer}.mlp.experts.{idx}.fc_in.weight"),
                )?,
                get_t(
                    tensors,
                    &format!("model.layers.{layer}.mlp.experts.{idx}.fc_in.bias"),
                )?,
                get_t(
                    tensors,
                    &format!("model.layers.{layer}.mlp.experts.{idx}.fc_out.weight"),
                )?,
                get_t(
                    tensors,
                    &format!("model.layers.{layer}.mlp.experts.{idx}.fc_out.bias"),
                )?,
            );
            for d in 0..h {
                out[pos * h + d] += g * e_out[d];
            }
        }
    }
    Ok(out)
}

fn layer_norm_seq(x: &[f32], n: usize, h: usize, gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * h];
    let inv_h = 1.0 / (h as f32);
    for pos in 0..n {
        let row = &x[pos * h..(pos + 1) * h];
        let mean: f32 = row.iter().sum::<f32>() * inv_h;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() * inv_h;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..h {
            out[pos * h + c] = (row[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
    out
}

/// Exact port of `GeometricStudent::geometric_pass` evaluated at the final
/// sequence position `t = n - 1` (identical because every position's slots,
/// geodesic attention, relaxation, and readout are strictly causal).
fn run_causal_geom_last(
    cfg: &NinaModuleConfig,
    n: usize,
    h_seq: &[f32],
    t: &BTreeMap<String, Vec<f32>>,
) -> Result<Vec<f32>, Error> {
    let h = cfg.hidden_size;
    let slots = cfg.geom_slots;
    let dim = cfg.geom_dim;
    let steps = cfg.geom_refine_steps;
    if slots == 0 || dim == 0 || steps == 0 || cfg.geom_cond_hidden == 0 || cfg.geom_frequency == 0 {
        return Err(Error::Format(
            "nina_stream: active geometric readout requires positive geom_* config fields".into(),
        ));
    }

    // 1. Initial concept slots for final position t = n - 1 (`PrefixChunks`).
    let slot_w = get_t(t, "slot_init.weight")?;
    let slot_b = get_t(t, "slot_init.bias")?;
    let proj = linear_seq(h_seq, n, h, dim, slot_w, slot_b);
    let mut z0 = vec![0.0f32; slots * dim];
    for j in 0..slots {
        let start = j * n / slots;
        let end = ((j + 1) * n / slots).max(start + 1);
        let inv_len = 1.0 / ((end - start) as f32);
        for p in start..end {
            for d in 0..dim {
                z0[j * dim + d] += proj[p * dim + d];
            }
        }
        for d in 0..dim {
            z0[j * dim + d] *= inv_len;
        }
    }

    // 2. Residual nearest-code encoding (`nested_concepts`, straight-through forward).
    let codes = cfg.ncm_concept_codes;
    let mut z = if codes > 0 {
        if !slots.is_power_of_two() {
            return Err(Error::Format(format!(
                "nina_stream: geom_slots {slots} must be a power of two when ncm_concept_codes > 0"
            )));
        }
        let levels = slots.ilog2() as usize + 1;
        if levels * codes > h {
            return Err(Error::Format(format!(
                "nina_stream: nested concept codebook rows {} exceed hidden_size {h}",
                levels * codes
            )));
        }
        let scale = (h as f32 / dim as f32).sqrt();
        let mut decoded = vec![0.0f32; slots * dim];
        for level in 0..levels {
            let groups = 1usize << level;
            let span = slots / groups;
            let book_start = level * codes;
            for grp in 0..groups {
                let mut res = vec![0.0f32; dim];
                let inv_span = 1.0 / (span as f32);
                for s in 0..span {
                    let slot = grp * span + s;
                    for d in 0..dim {
                        res[d] += (z0[slot * dim + d] - decoded[slot * dim + d]) * inv_span;
                    }
                }
                let mut best_c = 0usize;
                let mut best_score = f32::INFINITY;
                for c in 0..codes {
                    let row = &slot_w[(book_start + c) * dim..(book_start + c + 1) * dim];
                    let mut norm2 = 0.0f32;
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        let e = row[d] * scale;
                        norm2 += e * e;
                        dot += res[d] * e;
                    }
                    let score = norm2 - 2.0 * dot;
                    if score < best_score {
                        best_score = score;
                        best_c = c;
                    }
                }
                let chosen = &slot_w[(book_start + best_c) * dim..(book_start + best_c + 1) * dim];
                for s in 0..span {
                    let slot = grp * span + s;
                    for d in 0..dim {
                        decoded[slot * dim + d] += chosen[d] * scale;
                    }
                }
            }
        }
        decoded
    } else {
        z0
    };

    // 3. Landscape at sigma = 0.0 (`GeomBlock::landscape`).
    let cond = compute_conditioning(
        cfg.geom_frequency,
        cfg.geom_cond_hidden,
        get_t(t, "geom.sigma_embedder.linear_1.weight")?,
        get_t(t, "geom.sigma_embedder.linear_1.bias")?,
        get_t(t, "geom.sigma_embedder.linear_2.weight")?,
        get_t(t, "geom.sigma_embedder.linear_2.bias")?,
    );
    let gamma_f = linear_row(
        &cond,
        cfg.geom_cond_hidden,
        h,
        get_t(t, "geom.film_scale.weight")?,
        get_t(t, "geom.film_scale.bias")?,
    );
    let beta_f = linear_row(
        &cond,
        cfg.geom_cond_hidden,
        h,
        get_t(t, "geom.film_shift.weight")?,
        get_t(t, "geom.film_shift.bias")?,
    );
    let mut stream = vec![0.0f32; n * h];
    for pos in 0..n {
        for c in 0..h {
            stream[pos * h + c] = h_seq[pos * h + c] * (gamma_f[c] + 1.0) + beta_f[c];
        }
    }
    let hn = layer_norm_seq(
        &stream,
        n,
        h,
        get_t(t, "geom.norm_tokens.gamma")?,
        get_t(t, "geom.norm_tokens.beta")?,
        cfg.geom_norm_eps,
    );
    let keys = linear_seq(
        &hn,
        n,
        h,
        dim,
        get_t(t, "geom.k_proj.weight")?,
        get_t(t, "geom.k_proj.bias")?,
    );
    let values = linear_seq(
        &hn,
        n,
        h,
        dim,
        get_t(t, "geom.v_proj.weight")?,
        get_t(t, "geom.v_proj.bias")?,
    );
    let raw_tau = get_t(t, "geom.attn_tau")?[0];
    let cap = 2.0 * dim.max(1) as f32;
    let tau = ((1.0 + raw_tau.exp()).ln() + 1e-3).max(1e-3).min(cap);
    let raw_rep = get_t(t, "geom.repulsion")?[0];
    let lambda = (1.0 + raw_rep.exp()).ln();

    // 4. Positive-definite metric G = L L^T and Lipschitz step size eta.
    let lower = get_t(t, "geom.metric.lower")?;
    let log_diag = get_t(t, "geom.metric.log_diag")?;
    let mut chol = vec![0.0f32; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            if r > c {
                chol[r * dim + c] = lower[r * dim + c];
            } else if r == c {
                chol[r * dim + c] = log_diag[r].exp();
            }
        }
    }
    let mut g = vec![0.0f32; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            let mut acc = 0.0f32;
            for k in 0..dim {
                acc += chol[r * dim + k] * chol[c * dim + k];
            }
            g[r * dim + c] = acc;
        }
    }
    let mut v = vec![(dim as f32).sqrt().recip(); dim];
    for _ in 0..24 {
        let mut mv = vec![0.0f32; dim];
        for r in 0..dim {
            for c in 0..dim {
                mv[r] += g[r * dim + c] * v[c];
            }
        }
        let norm = mv.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-8);
        for c in 0..dim {
            v[c] = mv[c] / norm;
        }
    }
    let mut mv = vec![0.0f32; dim];
    for r in 0..dim {
        for c in 0..dim {
            mv[r] += g[r * dim + c] * v[c];
        }
    }
    let lam_max = mv.iter().map(|a| a * a).sum::<f32>().sqrt() * 1.1;
    let bound = 2.0 * (1.0 + 2.0 * lambda * slots as f32) * lam_max * lam_max.max(1.0);
    let eta = 1.0 / bound.max(1e-8);

    // 5. Geodesic context over all visible keys 0..n (all visible to t = n - 1).
    let queries = linear_seq(
        &z,
        slots,
        dim,
        dim,
        get_t(t, "geom.q_proj.weight")?,
        get_t(t, "geom.q_proj.bias")?,
    );
    let mut key_norms = vec![0.0f32; n];
    for pos in 0..n {
        let krow = &keys[pos * dim..(pos + 1) * dim];
        let mut acc = 0.0f32;
        for r in 0..dim {
            let mut kg = 0.0f32;
            for c in 0..dim {
                kg += krow[c] * g[c * dim + r];
            }
            acc += kg * krow[r];
        }
        key_norms[pos] = acc;
    }
    let scale = 1.0 / tau;
    let mut context = vec![0.0f32; slots * dim];
    for j in 0..slots {
        let qrow = &queries[j * dim..(j + 1) * dim];
        let mut qg = vec![0.0f32; dim];
        for r in 0..dim {
            let mut acc = 0.0f32;
            for c in 0..dim {
                acc += qrow[c] * g[c * dim + r];
            }
            qg[r] = acc;
        }
        let mut scores = vec![0.0f32; n];
        for pos in 0..n {
            let krow = &keys[pos * dim..(pos + 1) * dim];
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += qg[d] * krow[d];
            }
            scores[pos] = (2.0 * dot - key_norms[pos]) * scale;
        }
        softmax(&mut scores);
        for (pos, &w) in scores.iter().enumerate() {
            let vrow = &values[pos * dim..(pos + 1) * dim];
            for d in 0..dim {
                context[j * dim + d] += w * vrow[d];
            }
        }
    }

    // 6. Certified energy descent (`energy_grad_step`).
    let mut z_next = vec![0.0f32; slots * dim];
    for _ in 0..steps {
        let mut sums = vec![0.0f32; dim];
        for j in 0..slots {
            for d in 0..dim {
                sums[d] += z[j * dim + d];
            }
        }
        for j in 0..slots {
            let mut total = vec![0.0f32; dim];
            for d in 0..dim {
                let rep = (z[j * dim + d] * (slots as f32) - sums[d]) * (2.0 * lambda);
                total[d] = z[j * dim + d] - context[j * dim + d] + rep;
            }
            for r in 0..dim {
                let mut grad_r = 0.0f32;
                for c in 0..dim {
                    grad_r += total[c] * g[c * dim + r];
                }
                z_next[j * dim + r] = z[j * dim + r] - 2.0 * eta * grad_r;
            }
        }
        z.copy_from_slice(&z_next);
    }

    // 7. Pool relaxed slots and project back into the residual stream.
    let mut pooled = vec![0.0f32; dim];
    let inv_slots = 1.0 / (slots as f32);
    for j in 0..slots {
        for d in 0..dim {
            pooled[d] += z[j * dim + d] * inv_slots;
        }
    }
    Ok(linear_row(
        &pooled,
        dim,
        h,
        get_t(t, "readout.weight")?,
        get_t(t, "readout.bias")?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine_core::sha256::Sha256;
    use std::path::PathBuf;

    fn write_st(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Result<(String, u64), Error> {
        let mut data = Vec::<u8>::new();
        let mut header = serde_json::Map::new();
        let mut sorted: Vec<&(&str, Vec<usize>, Vec<f32>)> = tensors.iter().collect();
        sorted.sort_by_key(|(name, _, _)| *name);
        for (name, shape, vals) in sorted {
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let mut hdr = serde_json::to_vec(&Value::Object(header))
            .map_err(|e| Error::Format(e.to_string()))?;
        while hdr.len() % 8 != 0 {
            hdr.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + data.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr);
        file_bytes.extend_from_slice(&data);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &file_bytes)?;
        let mut hasher = Sha256::new();
        hasher.update(&file_bytes);
        let digest: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok((digest, file_bytes.len() as u64))
    }

    fn build_tiny_store(dir: &Path) -> Result<(), Error> {
        if dir.exists() {
            std::fs::remove_dir_all(dir)?;
        }
        std::fs::create_dir_all(dir)?;
        let (h, c, f, inter, vocab) = (8usize, 4usize, 4usize, 4usize, 16usize);
        let cfg = serde_json::json!({
            "hidden_size": h,
            "num_layers": 2,
            "num_heads": 2,
            "num_kv_heads": 1,
            "context": 16,
            "intermediate_size": inter,
            "cond_hidden_size": c,
            "frequency_embedding_size": f,
            "attention": "1:1",
            "rotary_fraction": 0.5,
            "qk_norm": true,
            "experts_per_box": 2,
            "top_box": 1,
            "top_expert": 1,
            "mosme_every": 2,
            "vocab_size": vocab
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&cfg).map_err(|e| Error::Format(e.to_string()))?,
        )?;

        let mut files = Vec::new();
        let mut push_file = |rel: &str, layer: Option<usize>, ts: &[(&str, Vec<usize>, Vec<f32>)]| -> Result<(), Error> {
            let (sha, bytes) = write_st(&dir.join(rel), ts)?;
            let mut entries = Vec::new();
            for (name, shape, _) in ts {
                entries.push(serde_json::json!({
                    "name": name, "param_path": name, "dtype": "F32", "shape": shape, "slice": "whole"
                }));
            }
            files.push(serde_json::json!({
                "path": rel, "sha256": sha, "bytes": bytes, "layer": layer, "tensors": entries
            }));
            Ok(())
        };

        let emb: Vec<f32> = (0..vocab * h).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        push_file(
            "base/embed.safetensors",
            None,
            &[
                ("model.token_embedding.weight", vec![vocab, h], emb),
                ("model.time_embedder.linear_1.weight", vec![f, c], vec![0.05; f * c]),
                ("model.time_embedder.linear_1.bias", vec![c], vec![0.0; c]),
                ("model.time_embedder.linear_2.weight", vec![c, c], vec![0.05; c * c]),
                ("model.time_embedder.linear_2.bias", vec![c], vec![0.0; c]),
            ],
        )?;
        push_file(
            "base/head.safetensors",
            None,
            &[
                ("readout.weight", vec![4, h], vec![0.0; 4 * h]),
                ("readout.bias", vec![h], vec![0.0; h]),
            ],
        )?;
        push_file(
            "base/norm.safetensors",
            None,
            &[("model.final_norm.Rms.weight", vec![h], vec![1.0; h])],
        )?;
        for layer in 0..2usize {
            let mut ts = vec![
                (format!("model.layers.{layer}.ada_ln.linear.weight"), vec![c, 6 * h], vec![0.02; c * 6 * h]),
                (format!("model.layers.{layer}.ada_ln.linear.bias"), vec![6 * h], vec![0.0; 6 * h]),
                (format!("model.layers.{layer}.layernorm_before.Rms.weight"), vec![h], vec![1.0; h]),
                (format!("model.layers.{layer}.layernorm_after.Rms.weight"), vec![h], vec![1.0; h]),
                (format!("model.layers.{layer}.attention.query.weight"), vec![h, h], vec![0.05; h * h]),
                (format!("model.layers.{layer}.attention.query.bias"), vec![h], vec![0.0; h]),
                (format!("model.layers.{layer}.attention.key.weight"), vec![h, 4], vec![0.05; h * 4]),
                (format!("model.layers.{layer}.attention.key.bias"), vec![4], vec![0.0; 4]),
                (format!("model.layers.{layer}.attention.value.weight"), vec![h, 4], vec![0.05; h * 4]),
                (format!("model.layers.{layer}.attention.value.bias"), vec![4], vec![0.0; 4]),
                (format!("model.layers.{layer}.attention.dense.weight"), vec![h, h], vec![0.05; h * h]),
                (format!("model.layers.{layer}.attention.dense.bias"), vec![h], vec![0.0; h]),
                (format!("model.layers.{layer}.attention.q_norm.weight"), vec![4], vec![1.0; 4]),
                (format!("model.layers.{layer}.attention.k_norm.weight"), vec![4], vec![1.0; 4]),
            ];
            if layer == 0 {
                ts.push((format!("model.layers.{layer}.mlp.Dense.fc_in.weight"), vec![h, inter], vec![0.05; h * inter]));
                ts.push((format!("model.layers.{layer}.mlp.Dense.fc_in.bias"), vec![inter], vec![0.0; inter]));
                ts.push((format!("model.layers.{layer}.mlp.Dense.fc_out.weight"), vec![inter, h], vec![0.05; inter * h]));
                ts.push((format!("model.layers.{layer}.mlp.Dense.fc_out.bias"), vec![h], vec![0.0; h]));
            }
            let refs: Vec<(&str, Vec<usize>, Vec<f32>)> =
                ts.iter().map(|(n, s, v)| (n.as_str(), s.clone(), v.clone())).collect();
            push_file(&format!("base/layer-{layer:03}.safetensors"), Some(layer), &refs)?;
        }
        for (key, val) in [("rust", 0.08f32), ("python", -0.08f32)] {
            let rel = format!("experts/coding/{key}/layer-001.safetensors");
            let ts = vec![
                ("model.layers.1.mlp.expert_router.linear.weight", vec![c + h, 2], vec![0.01; (c + h) * 2]),
                ("model.layers.1.mlp.expert_router.linear.bias", vec![2], vec![0.0; 2]),
                ("model.layers.1.mlp.mask", vec![1, 2], vec![0.0, 0.0]),
                ("model.layers.1.mlp.experts.0.fc_in.weight", vec![h, inter], vec![val; h * inter]),
                ("model.layers.1.mlp.experts.0.fc_in.bias", vec![inter], vec![0.0; inter]),
                ("model.layers.1.mlp.experts.0.fc_out.weight", vec![inter, h], vec![val; inter * h]),
                ("model.layers.1.mlp.experts.0.fc_out.bias", vec![h], vec![0.0; h]),
                ("model.layers.1.mlp.experts.1.fc_in.weight", vec![h, inter], vec![val; h * inter]),
                ("model.layers.1.mlp.experts.1.fc_in.bias", vec![inter], vec![0.0; inter]),
                ("model.layers.1.mlp.experts.1.fc_out.weight", vec![inter, h], vec![val; inter * h]),
                ("model.layers.1.mlp.experts.1.fc_out.bias", vec![h], vec![0.0; h]),
            ];
            push_file(&rel, Some(1), &ts)?;
        }
        let manifest = serde_json::json!({
            "format_version": 1,
            "base_digest": "0".repeat(64),
            "files": files
        });
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&manifest).map_err(|e| Error::Format(e.to_string()))?,
        )?;
        Ok(())
    }

    #[test]
    fn streams_one_layer_at_a_time_and_isolates_experts() -> Result<(), Error> {
        let dir: PathBuf = std::env::temp_dir().join(format!(
            "peregrine-nina-stream-{}",
            std::process::id()
        ));
        build_tiny_store(&dir)?;
        let streamer = NinaModuleStreamer::open(&dir, Verify::Full, 2)?;
        let rust_out = streamer.forward_last_logits(&[1, 2, 3, 4], ("coding", "rust"))?;
        let py_out = streamer.forward_last_logits(&[1, 2, 3, 4], ("coding", "python"))?;

        assert_eq!(rust_out.stats.layers_streamed, 2);
        assert!(rust_out.stats.peak_layer_bytes < rust_out.stats.total_bytes_read);
        assert!(!rust_out.stats.geom_stream_active);
        assert_eq!(rust_out.last_logits.len(), 16);
        assert!(rust_out.last_logits.iter().all(|v| v.is_finite()));
        assert_ne!(
            rust_out.last_logits, py_out.last_logits,
            "selecting different expert files must change logits"
        );
        // Tampering the unselected python expert must not affect rust's verified read.
        let py_path = dir.join("experts/coding/python/layer-001.safetensors");
        let mut bytes = std::fs::read(&py_path)?;
        if let Some(last) = bytes.last_mut() {
            *last ^= 0xff;
        }
        std::fs::write(&py_path, bytes)?;
        let rust_again = streamer.forward_last_logits(&[1, 2, 3, 4], ("coding", "rust"))?;
        assert_eq!(rust_out.last_logits, rust_again.last_logits);
        // Reading the tampered python expert must fail SHA-256 verification.
        assert!(streamer
            .forward_last_logits(&[1, 2, 3, 4], ("coding", "python"))
            .is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires local /run/media/kali/632F-C23C/step5-distill-run/modules/store"]
    fn streams_real_step5_module_store() -> Result<(), Error> {
        let store = Path::new("/run/media/kali/632F-C23C/step5-distill-run/modules/store");
        let streamer = NinaModuleStreamer::open(store, Verify::Full, 4)?;
        let mut tokens: Vec<u16> = vec![256, b'd' as u16, b'e' as u16, b'f' as u16, b' ' as u16];
        let mut decoded = Vec::new();
        for _ in 0..8 {
            let out = streamer.forward_last_logits(&tokens, ("field", "general"))?;
            assert_eq!(out.stats.layers_streamed, 8);
            assert!(out.stats.peak_layer_bytes < out.stats.total_bytes_read);
            assert!(out.stats.geom_stream_active);
            assert!(out.stats.geom_stream_executed);
            assert_eq!(out.last_logits.len(), 259);
            assert!(out.last_logits.iter().all(|v| v.is_finite()));
            let next = out
                .last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u16)
                .ok_or_else(|| Error::Format("empty logits".into()))?;
            tokens.push(next);
            decoded.push(next as u8);
        }
        assert_eq!(
            String::from_utf8_lossy(&decoded),
            "(seturn ",
            "streamed greedy output diverged from dblocks reference"
        );
        Ok(())
    }

    #[test]
    fn decode_penalties_suppress_loops_and_preserve_raw_greedy() {
        let mut raw = vec![0.2f32, 1.5, 1.4, -0.5];
        let raw_orig = raw.clone();
        apply_decode_penalties(&mut raw, &[1, 2, 1, 2], &NinaDecodeOptions::default());
        assert_eq!(raw, raw_orig, "default options must preserve raw greedy logits");

        let opts = NinaDecodeOptions {
            max_new_tokens: 8,
            eos_token: None,
            repetition_penalty: 1.5,
            repetition_window: 8,
            no_repeat_ngram_size: 3,
        };
        let mut penalized = vec![0.2f32, 1.5, 1.4, -0.5];
        // History ends in [1, 2], and [1, 2, 1] already occurred -> token 1 blocked.
        // Token 2 (positive, seen twice) is divided; token 3 (unseen) is untouched.
        apply_decode_penalties(&mut penalized, &[1, 2, 1, 2], &opts);
        assert!(penalized[1].is_infinite() && penalized[1].is_sign_negative());
        assert!(penalized[2] < 1.4 && penalized[2] > 0.0);
        assert_eq!(penalized[3], -0.5, "unseen tokens must stay untouched");

        let mut neg_seen = vec![-0.4f32, 0.5];
        apply_decode_penalties(&mut neg_seen, &[0], &opts);
        assert!((neg_seen[0] - (-0.6)).abs() < 1e-6, "seen negative logit must be multiplied by penalty");
        assert_eq!(neg_seen[1], 0.5);
    }

    #[test]
    fn generate_tokens_respects_context_and_decode_options() -> Result<(), Error> {
        let dir: PathBuf = std::env::temp_dir().join(format!(
            "peregrine-nina-gen-{}",
            std::process::id()
        ));
        build_tiny_store(&dir)?;
        let streamer = NinaModuleStreamer::open(&dir, Verify::Full, 2)?;
        let opts = NinaDecodeOptions {
            max_new_tokens: 4,
            eos_token: Some(15),
            repetition_penalty: 1.2,
            repetition_window: 16,
            no_repeat_ngram_size: 3,
        };
        let (gen, stats) = streamer.generate_tokens(&[1, 2, 3], ("coding", "rust"), &opts)?;
        assert!(gen.len() <= 4);
        assert!(stats.layers_streamed >= 2);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
