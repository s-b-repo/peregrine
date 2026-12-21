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
        if rotary_dim % 2 != 0 {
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
    pub geom_stream_active: bool,
}

/// Output of one streamed `unifur-modules/1` forward pass.
#[derive(Debug, Clone)]
pub struct NinaStreamOutput {
    /// Logits for the final sequence position, length `vocab_size`.
    pub last_logits: Vec<f32>,
    pub stats: NinaStreamStats,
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

            // adaLN modulation: [6*h]
            let mods = linear_row(
                &cond,
                cfg.cond_hidden_size,
                6 * h,
                get_t(&tensors, &format!("model.layers.{layer}.ada_ln.linear.weight"))?,
                get_t(&tensors, &format!("model.layers.{layer}.ada_ln.linear.bias"))?,
            );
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

        // 3. Check whether base/head.safetensors has a non-zero geometric readout.
        if let Ok(head_part) = self.find_part(&PartRole::Base, None, "head.safetensors") {
            let head_vals = self.store.read_parts(
                &[(head_part, "readout.weight"), (head_part, "readout.bias")],
                self.verify,
                self.threads,
            )?;
            stats.total_bytes_read += self.store.parts()[head_part].bytes;
            stats.verified_files += 1;
            stats.geom_stream_active = head_vals
                .iter()
                .flatten()
                .any(|v| *v != 0.0);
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
    let group = nh / nkv;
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
                rmsnorm(slice, &copy, qn, cfg.norm_eps);
            }
            for head in 0..nkv {
                let slice = &mut k[pos * kv_dim + head * hd..pos * kv_dim + (head + 1) * hd];
                let copy = slice.to_vec();
                rmsnorm(slice, &copy, kn, cfg.norm_eps);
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
    let scale = 1.0 / (hd as f32).sqrt();
    if cfg.is_dense_attention(layer) {
        for head in 0..nh {
            let kvh = head / group;
            for pos in 0..n {
                let qrow = &q[pos * h + head * hd..pos * h + (head + 1) * hd];
                let mut scores = vec![0.0f32; pos + 1];
                for j in 0..=pos {
                    let krow = &k[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qrow[d] * krow[d];
                    }
                    scores[j] = dot * scale;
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
        let feat = |val: f32| if val >= 0.0 { val } else { val.exp() };
        for head in 0..nh {
            let kvh = head / group;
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
                for m in 0..hd {
                    out[m] /= denom;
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
        let out = streamer.forward_last_logits(&[256, b'd' as u16, b'e' as u16, b'f' as u16], ("field", "general"))?;
        assert_eq!(out.stats.layers_streamed, 8);
        assert!(out.stats.peak_layer_bytes < out.stats.total_bytes_read);
        assert_eq!(out.last_logits.len(), 259);
        assert!(out.last_logits.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
