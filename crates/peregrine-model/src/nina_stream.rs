//! Native layer-by-layer off-disk streaming executor for `unifur-modules/1`
//! stores (shared base + plug-in MoSME expert layers).
//!
//! [`NinaModuleStreamer`] wires
//! [`peregrine_core::module_store::ModuleStore::read_parts_session`] directly
//! into a streaming, cache-backed forward and decode executor:
//!
//! 1. Only `manifest.json` and `config.json` are parsed when opening (and
//!    `manifest.json` metadata + SHA-256 are exposed so callers do not re-read
//!    or re-hash it).
//! 2. `base/embed.safetensors`, `base/head.safetensors` (read **once**, even
//!    when the geometric stream is active), and `base/norm.safetensors` are
//!    loaded once per decode session.
//! 3. Each trunk layer `0..num_layers` is read from disk **one layer at a
//!    time** into a flat typed [`LayerWeights`] struct (no `BTreeMap` lookups),
//!    with double-buffered background prefetch of layer `i + 1` while layer `i`
//!    executes, and dropped before layer `i + 2` is received.
//! 4. Under [`Verify::Full`], each touched file's SHA-256 is verified **once
//!    per session** via [`ModuleStore::read_parts_session`].
//! 5. Incremental per-layer KV caches (dense attention), `(s_mat, z_vec)`
//!    recurrent state caches (linear attention), and cached geometric stream
//!    metrics/projections (`G`, `eta`, `proj`, `keys`, `values`, `key_norms`)
//!    turn decode from `O(T^2 * L)` disk reads + `O(T^3)` compute into
//!    `O(T * L)` streamed reads + `O(T)` incremental state updates.
//!
//! # Honest scope
//!
//! - When `base/head.safetensors` has zero `readout.weight` and
//!   `readout.bias`, the geometric stream is an exact no-op and this trunk
//!   pass matches `GeometricStudent::forward`.
//! - When `readout.weight` or `readout.bias` is non-zero, this executor sets
//!   [`NinaStreamStats::geom_stream_active`] and
//!   [`NinaStreamStats::geom_stream_executed`] to `true` and executes the
//!   exact causal geometric residual stream.
//! - Unselected experts' layer files are never opened or read.

use std::collections::HashSet;
use std::path::Path;
use std::sync::mpsc;

use parking_lot::Mutex;
use peregrine_core::module_store::{ModuleStore, PartRole, Verify};
use peregrine_core::Error;
use peregrine_kernels::matmul_f32;
use serde_json::Value;

use crate::math::{rmsnorm, rmsnorm_inplace, siluf, softmax};

const LINEAR_EPS: f32 = 1e-6;
const ROTARY_BASE: f64 = 10_000.0;
const DEFAULT_NORM_EPS: f32 = 1e-12;
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const PAR_MATMUL_WORK_MIN: usize = 131_072;
const PAR_ATTN_WORK_MIN: usize = 32_768;

const GEOM_PARAM_NAMES: [&str; 22] = [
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
];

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

impl NinaStreamStats {
    fn empty() -> Self {
        Self {
            layers_streamed: 0,
            peak_layer_bytes: 0,
            total_bytes_read: 0,
            verified_files: 0,
            geom_stream_active: false,
            geom_stream_executed: false,
        }
    }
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
            banned.sort_unstable();
            banned.dedup();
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

struct LinearWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct ExpertWeights {
    fc_in: LinearWeights,
    fc_out: LinearWeights,
}

enum LayerMlp {
    Dense(ExpertWeights),
    Mosme {
        router: LinearWeights,
        mask: Vec<f32>,
        experts: Vec<ExpertWeights>,
    },
}

struct LayerWeights {
    ada_ln: LinearWeights,
    ln_before: Vec<f32>,
    ln_after: Vec<f32>,
    query: LinearWeights,
    key: LinearWeights,
    value: LinearWeights,
    dense: LinearWeights,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    mlp: LayerMlp,
    bytes: u64,
    verified: usize,
}

struct EmbedWeights {
    tok_emb: Vec<f32>,
    cond: Vec<f32>,
    bytes: u64,
    verified: usize,
}

struct GeomParams {
    slot_init: LinearWeights,
    gamma_f_plus_one: Vec<f32>,
    beta_f: Vec<f32>,
    norm_gamma: Vec<f32>,
    norm_beta: Vec<f32>,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    readout: LinearWeights,
    metric_g: Vec<f32>,
    eta: f32,
    inv_tau: f32,
    lambda: f32,
    nested_scale: f32,
}

struct HeadLoad {
    params: Option<GeomParams>,
    bytes: u64,
    verified: usize,
    active: bool,
}

struct GeomCache {
    proj: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    key_norms: Vec<f32>,
}

impl GeomCache {
    fn with_capacity(cap: usize, dim: usize) -> Self {
        Self {
            proj: Vec::with_capacity(cap * dim),
            keys: Vec::with_capacity(cap * dim),
            values: Vec::with_capacity(cap * dim),
            key_norms: Vec::with_capacity(cap),
        }
    }
}

enum LayerCache {
    Dense {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Linear {
        s_mat: Vec<f32>,
        z_vec: Vec<f32>,
    },
}

struct LayerPlan {
    base_part: usize,
    exp_part: Option<usize>,
    is_mosme: bool,
    base_names: Vec<String>,
    exp_names: Vec<String>,
    bytes: u64,
}

struct Scratch {
    mods: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    attended: Vec<f32>,
    scores: Vec<f32>,
    mlp_mid: Vec<f32>,
    mlp_out: Vec<f32>,
    router_x: Vec<f32>,
    router_logits: Vec<f32>,
    router_order: Vec<usize>,
    expert_out: Vec<f32>,
    last_normed: Vec<f32>,
    g_stream: Vec<f32>,
    g_hn: Vec<f32>,
    g_proj_tmp: Vec<f32>,
    g_keys_tmp: Vec<f32>,
    g_vals_tmp: Vec<f32>,
    g_z0: Vec<f32>,
    g_z: Vec<f32>,
    g_z_next: Vec<f32>,
    g_q: Vec<f32>,
    g_qg: Vec<f32>,
    g_context: Vec<f32>,
    g_scores: Vec<f32>,
    g_sums: Vec<f32>,
    g_total: Vec<f32>,
    g_pooled: Vec<f32>,
    g_res: Vec<f32>,
    g_delta: Vec<f32>,
    head_ctx: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &NinaModuleConfig, initial_rows: usize) -> Self {
        let h = cfg.hidden_size;
        let nh = cfg.num_heads;
        let hd = h / nh;
        let kv_dim = cfg.num_kv_heads * hd;
        let inter = cfg.intermediate_size;
        let c = cfg.cond_hidden_size;
        let e = cfg.experts_per_box;
        let slots = cfg.geom_slots;
        let dim = cfg.geom_dim;
        Self {
            mods: vec![0.0; 6 * h],
            normed: vec![0.0; initial_rows * h],
            q: vec![0.0; initial_rows * h],
            k: vec![0.0; initial_rows * kv_dim],
            v: vec![0.0; initial_rows * kv_dim],
            ctx: vec![0.0; initial_rows * h],
            attended: vec![0.0; initial_rows * h],
            scores: vec![0.0; cfg.context],
            mlp_mid: vec![0.0; initial_rows * inter],
            mlp_out: vec![0.0; initial_rows * h],
            router_x: vec![0.0; c + h],
            router_logits: vec![0.0; e],
            router_order: Vec::with_capacity(e),
            expert_out: vec![0.0; h],
            last_normed: vec![0.0; h],
            g_stream: Vec::new(),
            g_hn: Vec::new(),
            g_proj_tmp: Vec::new(),
            g_keys_tmp: Vec::new(),
            g_vals_tmp: Vec::new(),
            g_z0: vec![0.0; slots * dim],
            g_z: vec![0.0; slots * dim],
            g_z_next: vec![0.0; slots * dim],
            g_q: vec![0.0; slots * dim],
            g_qg: vec![0.0; dim],
            g_context: vec![0.0; slots * dim],
            g_scores: if dim > 0 {
                vec![0.0; cfg.context]
            } else {
                Vec::new()
            },
            g_sums: vec![0.0; dim],
            g_total: vec![0.0; dim],
            g_pooled: vec![0.0; dim],
            g_res: vec![0.0; dim],
            g_delta: vec![0.0; h],
            head_ctx: Vec::new(),
        }
    }

    fn ensure_rows(&mut self, cfg: &NinaModuleConfig, m: usize) {
        let h = cfg.hidden_size;
        let kv_dim = cfg.num_kv_heads * (h / cfg.num_heads);
        let inter = cfg.intermediate_size;
        if self.normed.len() < m * h {
            self.normed.resize(m * h, 0.0);
        }
        if self.q.len() < m * h {
            self.q.resize(m * h, 0.0);
        }
        if self.k.len() < m * kv_dim {
            self.k.resize(m * kv_dim, 0.0);
        }
        if self.v.len() < m * kv_dim {
            self.v.resize(m * kv_dim, 0.0);
        }
        if self.ctx.len() < m * h {
            self.ctx.resize(m * h, 0.0);
        }
        if self.attended.len() < m * h {
            self.attended.resize(m * h, 0.0);
        }
        if self.mlp_mid.len() < m * inter {
            self.mlp_mid.resize(m * inter, 0.0);
        }
        if self.mlp_out.len() < m * h {
            self.mlp_out.resize(m * h, 0.0);
        }
    }
}

struct DecodeSession {
    embed: EmbedWeights,
    head: Option<GeomParams>,
    geom_active: bool,
    final_norm: Vec<f32>,
    plans: Vec<LayerPlan>,
    layer_caches: Vec<LayerCache>,
    geom_cache: Option<GeomCache>,
    scratch: Scratch,
    x_buf: Vec<f32>,
    pos: usize,
}

/// Layer-by-layer streaming runner over a `unifur-modules/1` directory.
pub struct NinaModuleStreamer {
    store: ModuleStore,
    config: NinaModuleConfig,
    verify: Verify,
    threads: usize,
    manifest_sha256: String,
    manifest: Value,
    verified_parts: Mutex<HashSet<usize>>,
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

        let manifest_path = store_dir.join("manifest.json");
        let manifest_meta = std::fs::metadata(&manifest_path)
            .map_err(|e| Error::Format(format!("reading '{}': {e}", manifest_path.display())))?;
        if manifest_meta.len() > MAX_MANIFEST_BYTES {
            return Err(Error::Format(format!(
                "'{}' exceeds {MAX_MANIFEST_BYTES} bytes",
                manifest_path.display()
            )));
        }
        let manifest_bytes = std::fs::read(&manifest_path)
            .map_err(|e| Error::Format(format!("reading '{}': {e}", manifest_path.display())))?;
        let manifest_sha256 = peregrine_core::sha256::sha256_hex(&manifest_bytes);
        let manifest: Value = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| Error::Format(format!("parsing '{}': {e}", manifest_path.display())))?;

        let store = ModuleStore::open(store_dir)?;
        Ok(Self {
            store,
            config,
            verify,
            threads: threads.max(1),
            manifest_sha256,
            manifest,
            verified_parts: Mutex::new(HashSet::new()),
        })
    }

    pub fn config(&self) -> &NinaModuleConfig {
        &self.config
    }

    /// SHA-256 hex digest of `manifest.json`, computed once at [`Self::open`].
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Parsed `manifest.json` JSON value, loaded once at [`Self::open`].
    pub fn manifest(&self) -> &Value {
        &self.manifest
    }

    /// Generate up to `opts.max_new_tokens` bytes greedily with optional
    /// anti-repetition controls, streaming one layer at a time off disk with
    /// incremental KV, linear-state, and geometric caching.
    pub fn generate_tokens(
        &self,
        prompt_tokens: &[u16],
        expert: (&str, &str),
        opts: &NinaDecodeOptions,
    ) -> Result<(Vec<u16>, NinaStreamStats), Error> {
        self.generate_tokens_stream(prompt_tokens, expert, opts, |_| true)
    }

    /// Like [`Self::generate_tokens`], invoking `on_token(tok)` immediately as
    /// each token is decoded. Returning `false` stops generation early.
    pub fn generate_tokens_stream<F>(
        &self,
        prompt_tokens: &[u16],
        expert: (&str, &str),
        opts: &NinaDecodeOptions,
        mut on_token: F,
    ) -> Result<(Vec<u16>, NinaStreamStats), Error>
    where
        F: FnMut(u16) -> bool,
    {
        if opts.max_new_tokens == 0 || prompt_tokens.len() >= self.config.context {
            return Ok((Vec::new(), NinaStreamStats::empty()));
        }
        self.validate_tokens(prompt_tokens)?;
        let cap_tokens = prompt_tokens
            .len()
            .saturating_add(opts.max_new_tokens)
            .min(self.config.context);
        let mut agg = NinaStreamStats::empty();
        let mut session = self.init_session(expert, prompt_tokens.len(), cap_tokens, &mut agg)?;
        let mut generated = Vec::with_capacity(opts.max_new_tokens);
        let mut last_logits = vec![0.0f32; self.config.vocab_size];

        // Prefill prompt tokens once, populating KV/linear/geom caches.
        self.step_session(&mut session, prompt_tokens, &mut last_logits, &mut agg)?;

        for step in 0..opts.max_new_tokens {
            if step > 0 {
                if session.pos >= self.config.context {
                    break;
                }
                let prev = generated[generated.len() - 1];
                self.step_session(&mut session, &[prev], &mut last_logits, &mut agg)?;
            }
            apply_decode_penalties(&mut last_logits, &generated, opts);
            let next = last_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u16)
                .ok_or_else(|| Error::Format("nina_stream: empty logits".into()))?;
            if opts.eos_token == Some(next) {
                break;
            }
            generated.push(next);
            if !on_token(next) {
                break;
            }
        }
        Ok((generated, agg))
    }

    /// Stream one full forward pass over `tokens` using the selected expert
    /// `(group, key)` (e.g. `("coding", "rust")` or `("field", "general")`).
    pub fn forward_last_logits(
        &self,
        tokens: &[u16],
        expert: (&str, &str),
    ) -> Result<NinaStreamOutput, Error> {
        self.validate_tokens(tokens)?;
        let mut stats = NinaStreamStats::empty();
        let mut session = self.init_session(expert, tokens.len(), tokens.len(), &mut stats)?;
        let mut last_logits = vec![0.0f32; self.config.vocab_size];
        self.step_session(&mut session, tokens, &mut last_logits, &mut stats)?;
        Ok(NinaStreamOutput { last_logits, stats })
    }

    fn validate_tokens(&self, tokens: &[u16]) -> Result<(), Error> {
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
        Ok(())
    }

    fn try_find_part(&self, role: &PartRole, layer: Option<usize>, suffix: &str) -> Option<usize> {
        self.store.parts().iter().position(|p| {
            p.role == *role
                && p.layer == layer
                && p.path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == suffix)
        })
    }

    fn find_part(
        &self,
        role: &PartRole,
        layer: Option<usize>,
        suffix: &str,
    ) -> Result<usize, Error> {
        self.try_find_part(role, layer, suffix).ok_or_else(|| {
            Error::Format(format!(
                "nina_stream: missing part role={role:?} layer={layer:?} file={suffix}"
            ))
        })
    }

    fn read_tensors(&self, requests: &[(usize, &str)]) -> Result<(Vec<Vec<f32>>, usize), Error> {
        if requests.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut touched: Vec<usize> = Vec::with_capacity(2);
        for &(part, _) in requests {
            if !touched.contains(&part) {
                touched.push(part);
            }
        }
        let mut newly_verified = 0usize;
        let vals = match self.verify {
            Verify::Full => self.store.read_parts_session(requests, self.threads)?,
            Verify::Skip => self.store.read_parts(requests, Verify::Skip, self.threads)?,
        };
        if self.verify == Verify::Full {
            let mut guard = self.verified_parts.lock();
            for p in touched {
                if guard.insert(p) {
                    newly_verified += 1;
                }
            }
        }
        Ok((vals, newly_verified))
    }

    fn init_session(
        &self,
        expert: (&str, &str),
        prompt_len: usize,
        cache_cap: usize,
        stats: &mut NinaStreamStats,
    ) -> Result<DecodeSession, Error> {
        let cfg = &self.config;
        let embed = self.load_embed()?;
        stats.total_bytes_read += embed.bytes;
        stats.verified_files += embed.verified;

        let head_load = self.load_head()?;
        stats.total_bytes_read += head_load.bytes;
        stats.verified_files += head_load.verified;
        stats.geom_stream_active |= head_load.active;

        let norm_part = self.find_part(&PartRole::Base, None, "norm.safetensors")?;
        let (mut norm_vals, norm_verified) =
            self.read_tensors(&[(norm_part, "model.final_norm.Rms.weight")])?;
        let final_norm = norm_vals.pop().ok_or_else(|| {
            Error::Format("nina_stream: missing tensor 'model.final_norm.Rms.weight'".into())
        })?;
        check_len(&final_norm, cfg.hidden_size, "model.final_norm.Rms.weight")?;
        stats.total_bytes_read += self.store.parts()[norm_part].bytes;
        stats.verified_files += norm_verified;

        let plans = self.build_layer_plans(expert)?;
        let nh = cfg.num_heads;
        let hd = cfg.hidden_size / nh;
        let kv_dim = cfg.num_kv_heads * hd;
        let mut layer_caches = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            if cfg.is_dense_attention(layer) {
                layer_caches.push(LayerCache::Dense {
                    k: Vec::with_capacity(cache_cap.saturating_mul(kv_dim)),
                    v: Vec::with_capacity(cache_cap.saturating_mul(kv_dim)),
                });
            } else {
                layer_caches.push(LayerCache::Linear {
                    s_mat: vec![0.0; nh * hd * hd],
                    z_vec: vec![0.0; nh * hd],
                });
            }
        }
        let geom_cache = head_load
            .params
            .as_ref()
            .map(|_| GeomCache::with_capacity(cache_cap, cfg.geom_dim));

        Ok(DecodeSession {
            embed,
            head: head_load.params,
            geom_active: head_load.active,
            final_norm,
            plans,
            layer_caches,
            geom_cache,
            scratch: Scratch::new(cfg, prompt_len),
            x_buf: vec![0.0; prompt_len * cfg.hidden_size],
            pos: 0,
        })
    }

    fn load_embed(&self) -> Result<EmbedWeights, Error> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let f = cfg.frequency_embedding_size;
        let c = cfg.cond_hidden_size;
        let embed_part = self.find_part(&PartRole::Base, None, "embed.safetensors")?;
        let names = [
            "model.token_embedding.weight",
            "model.time_embedder.linear_1.weight",
            "model.time_embedder.linear_1.bias",
            "model.time_embedder.linear_2.weight",
            "model.time_embedder.linear_2.bias",
        ];
        let reqs: Vec<(usize, &str)> = names.iter().map(|n| (embed_part, *n)).collect();
        let (vals, verified) = self.read_tensors(&reqs)?;
        let mut iter = vals.into_iter();
        let tok_emb = take_vec(
            &mut iter,
            "model.token_embedding.weight",
            checked_mul(cfg.vocab_size, h, "token_embedding")?,
        )?;
        let w1 = take_vec(
            &mut iter,
            "model.time_embedder.linear_1.weight",
            checked_mul(f, c, "time_embedder.linear_1.weight")?,
        )?;
        let b1 = take_vec(&mut iter, "model.time_embedder.linear_1.bias", c)?;
        let w2 = take_vec(
            &mut iter,
            "model.time_embedder.linear_2.weight",
            checked_mul(c, c, "time_embedder.linear_2.weight")?,
        )?;
        let b2 = take_vec(&mut iter, "model.time_embedder.linear_2.bias", c)?;
        let cond = compute_conditioning(f, c, &w1, &b1, &w2, &b2);
        Ok(EmbedWeights {
            tok_emb,
            cond,
            bytes: self.store.parts()[embed_part].bytes,
            verified,
        })
    }

    fn load_head(&self) -> Result<HeadLoad, Error> {
        let Some(head_part) = self.try_find_part(&PartRole::Base, None, "head.safetensors") else {
            return Ok(HeadLoad {
                params: None,
                bytes: 0,
                verified: 0,
                active: false,
            });
        };
        let mut req_names: Vec<&str> = Vec::with_capacity(2 + GEOM_PARAM_NAMES.len());
        req_names.push("readout.weight");
        req_names.push("readout.bias");
        let mut present_flags = [false; 22];
        for (i, &name) in GEOM_PARAM_NAMES.iter().enumerate() {
            if self.store.tensor(head_part, name).is_some() {
                present_flags[i] = true;
                req_names.push(name);
            }
        }
        let reqs: Vec<(usize, &str)> = req_names.iter().map(|n| (head_part, *n)).collect();
        // Single read & single SHA-256 verification of head.safetensors.
        let (vals, verified) = self.read_tensors(&reqs)?;
        let bytes = self.store.parts()[head_part].bytes;
        let mut iter = vals.into_iter();
        let readout_w = iter
            .next()
            .ok_or_else(|| Error::Format("nina_stream: missing tensor 'readout.weight'".into()))?;
        let readout_b = iter
            .next()
            .ok_or_else(|| Error::Format("nina_stream: missing tensor 'readout.bias'".into()))?;
        let active =
            readout_w.iter().any(|&v| v != 0.0) || readout_b.iter().any(|&v| v != 0.0);
        if !active {
            return Ok(HeadLoad {
                params: None,
                bytes,
                verified,
                active: false,
            });
        }

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let slots = cfg.geom_slots;
        let dim = cfg.geom_dim;
        let steps = cfg.geom_refine_steps;
        let gc = cfg.geom_cond_hidden;
        let gf = cfg.geom_frequency;
        if slots == 0 || dim == 0 || steps == 0 || gc == 0 || gf == 0 {
            return Err(Error::Format(
                "nina_stream: active geometric readout requires positive geom_* config fields"
                    .into(),
            ));
        }
        if cfg.ncm_concept_codes > 0 {
            if !slots.is_power_of_two() {
                return Err(Error::Format(format!(
                    "nina_stream: geom_slots {slots} must be a power of two when ncm_concept_codes > 0"
                )));
            }
            let levels = slots.ilog2() as usize + 1;
            let needed = checked_mul(levels, cfg.ncm_concept_codes, "ncm codebook")?;
            if needed > h {
                return Err(Error::Format(format!(
                    "nina_stream: nested concept codebook rows {needed} exceed hidden_size {h}"
                )));
            }
        }
        for (i, &present) in present_flags.iter().enumerate() {
            if !present {
                return Err(Error::Format(format!(
                    "nina_stream: missing tensor '{}'",
                    GEOM_PARAM_NAMES[i]
                )));
            }
        }
        let dim2 = checked_mul(dim, dim, "geom metric")?;
        let h_dim = checked_mul(h, dim, "geom h*dim")?;
        let slot_w = take_vec(&mut iter, "slot_init.weight", h_dim)?;
        let slot_b = take_vec(&mut iter, "slot_init.bias", dim)?;
        let raw_tau = take_vec(&mut iter, "geom.attn_tau", 1)?[0];
        let raw_rep = take_vec(&mut iter, "geom.repulsion", 1)?[0];
        let lower = take_vec(&mut iter, "geom.metric.lower", dim2)?;
        let log_diag = take_vec(&mut iter, "geom.metric.log_diag", dim)?;
        let s_w1 = take_vec(
            &mut iter,
            "geom.sigma_embedder.linear_1.weight",
            checked_mul(gf, gc, "sigma_embedder.linear_1.weight")?,
        )?;
        let s_b1 = take_vec(&mut iter, "geom.sigma_embedder.linear_1.bias", gc)?;
        let s_w2 = take_vec(
            &mut iter,
            "geom.sigma_embedder.linear_2.weight",
            checked_mul(gc, gc, "sigma_embedder.linear_2.weight")?,
        )?;
        let s_b2 = take_vec(&mut iter, "geom.sigma_embedder.linear_2.bias", gc)?;
        let fs_w = take_vec(
            &mut iter,
            "geom.film_scale.weight",
            checked_mul(gc, h, "film_scale.weight")?,
        )?;
        let fs_b = take_vec(&mut iter, "geom.film_scale.bias", h)?;
        let fb_w = take_vec(
            &mut iter,
            "geom.film_shift.weight",
            checked_mul(gc, h, "film_shift.weight")?,
        )?;
        let fb_b = take_vec(&mut iter, "geom.film_shift.bias", h)?;
        let norm_gamma = take_vec(&mut iter, "geom.norm_tokens.gamma", h)?;
        let norm_beta = take_vec(&mut iter, "geom.norm_tokens.beta", h)?;
        let q_w = take_vec(&mut iter, "geom.q_proj.weight", dim2)?;
        let q_b = take_vec(&mut iter, "geom.q_proj.bias", dim)?;
        let k_w = take_vec(&mut iter, "geom.k_proj.weight", h_dim)?;
        let k_b = take_vec(&mut iter, "geom.k_proj.bias", dim)?;
        let v_w = take_vec(&mut iter, "geom.v_proj.weight", h_dim)?;
        let v_b = take_vec(&mut iter, "geom.v_proj.bias", dim)?;
        check_len(&readout_w, h_dim, "readout.weight")?;
        check_len(&readout_b, h, "readout.bias")?;

        let cond = compute_conditioning(gf, gc, &s_w1, &s_b1, &s_w2, &s_b2);
        let mut gamma_f_plus_one = linear_row(&cond, gc, h, &fs_w, &fs_b);
        for v in &mut gamma_f_plus_one {
            *v += 1.0;
        }
        let beta_f = linear_row(&cond, gc, h, &fb_w, &fb_b);
        let cap = 2.0 * dim.max(1) as f32;
        let tau = ((1.0 + raw_tau.exp()).ln() + 1e-3).max(1e-3).min(cap);
        let inv_tau = 1.0 / tau;
        let lambda = (1.0 + raw_rep.exp()).ln();

        // Precompute positive-definite metric G = L L^T and Lipschitz step size eta once.
        let mut chol = vec![0.0f32; dim2];
        for r in 0..dim {
            for c in 0..dim {
                if r > c {
                    chol[r * dim + c] = lower[r * dim + c];
                } else if r == c {
                    chol[r * dim + c] = log_diag[r].exp();
                }
            }
        }
        let mut metric_g = vec![0.0f32; dim2];
        for r in 0..dim {
            for c in 0..dim {
                let mut acc = 0.0f32;
                for k in 0..dim {
                    acc += chol[r * dim + k] * chol[c * dim + k];
                }
                metric_g[r * dim + c] = acc;
            }
        }
        let mut v = vec![(dim as f32).sqrt().recip(); dim];
        let mut mv = vec![0.0f32; dim];
        for _ in 0..24 {
            mv.fill(0.0);
            for r in 0..dim {
                for c in 0..dim {
                    mv[r] += metric_g[r * dim + c] * v[c];
                }
            }
            let norm = mv.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-8);
            for c in 0..dim {
                v[c] = mv[c] / norm;
            }
        }
        mv.fill(0.0);
        for r in 0..dim {
            for c in 0..dim {
                mv[r] += metric_g[r * dim + c] * v[c];
            }
        }
        let lam_max = mv.iter().map(|a| a * a).sum::<f32>().sqrt() * 1.1;
        let bound = 2.0 * (1.0 + 2.0 * lambda * slots as f32) * lam_max * lam_max.max(1.0);
        let eta = 1.0 / bound.max(1e-8);

        Ok(HeadLoad {
            params: Some(GeomParams {
                slot_init: LinearWeights {
                    weight: slot_w,
                    bias: slot_b,
                },
                gamma_f_plus_one,
                beta_f,
                norm_gamma,
                norm_beta,
                q_proj: LinearWeights {
                    weight: q_w,
                    bias: q_b,
                },
                k_proj: LinearWeights {
                    weight: k_w,
                    bias: k_b,
                },
                v_proj: LinearWeights {
                    weight: v_w,
                    bias: v_b,
                },
                readout: LinearWeights {
                    weight: readout_w,
                    bias: readout_b,
                },
                metric_g,
                eta,
                inv_tau,
                lambda,
                nested_scale: (h as f32 / dim as f32).sqrt(),
            }),
            bytes,
            verified,
            active: true,
        })
    }

    fn build_layer_plans(&self, expert: (&str, &str)) -> Result<Vec<LayerPlan>, Error> {
        let cfg = &self.config;
        let expert_role = PartRole::Expert {
            group: expert.0.to_string(),
            key: expert.1.to_string(),
        };
        let mut plans = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let fname = format!("layer-{layer:03}.safetensors");
            let base_part = self.find_part(&PartRole::Base, Some(layer), &fname)?;
            let mut bytes = self.store.parts()[base_part].bytes;
            let mut base_names = vec![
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
                base_names.push(format!("model.layers.{layer}.attention.q_norm.weight"));
                base_names.push(format!("model.layers.{layer}.attention.k_norm.weight"));
            }
            let is_mosme = cfg.is_mosme_layer(layer);
            let (exp_part, exp_names) = if is_mosme {
                let ep = self.find_part(&expert_role, Some(layer), &fname)?;
                bytes += self.store.parts()[ep].bytes;
                let mut names = Vec::with_capacity(3 + 4 * cfg.experts_per_box);
                names.push(format!("model.layers.{layer}.mlp.expert_router.linear.weight"));
                names.push(format!("model.layers.{layer}.mlp.expert_router.linear.bias"));
                names.push(format!("model.layers.{layer}.mlp.mask"));
                for e in 0..cfg.experts_per_box {
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_in.weight"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_in.bias"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_out.weight"));
                    names.push(format!("model.layers.{layer}.mlp.experts.{e}.fc_out.bias"));
                }
                (Some(ep), names)
            } else {
                base_names.push(format!("model.layers.{layer}.mlp.Dense.fc_in.weight"));
                base_names.push(format!("model.layers.{layer}.mlp.Dense.fc_in.bias"));
                base_names.push(format!("model.layers.{layer}.mlp.Dense.fc_out.weight"));
                base_names.push(format!("model.layers.{layer}.mlp.Dense.fc_out.bias"));
                (None, Vec::new())
            };
            plans.push(LayerPlan {
                base_part,
                exp_part,
                is_mosme,
                base_names,
                exp_names,
                bytes,
            });
        }
        Ok(plans)
    }

    fn load_layer(&self, plan: &LayerPlan) -> Result<LayerWeights, Error> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let c = cfg.cond_hidden_size;
        let hd = h / cfg.num_heads;
        let kv_dim = cfg.num_kv_heads * hd;
        let inter = cfg.intermediate_size;

        let mut requests: Vec<(usize, &str)> =
            Vec::with_capacity(plan.base_names.len() + plan.exp_names.len());
        for name in &plan.base_names {
            requests.push((plan.base_part, name.as_str()));
        }
        if let Some(ep) = plan.exp_part {
            for name in &plan.exp_names {
                requests.push((ep, name.as_str()));
            }
        }
        let (vals, verified) = self.read_tensors(&requests)?;
        let mut iter = vals.into_iter();
        let ada_ln = LinearWeights {
            weight: take_vec(&mut iter, "ada_ln.linear.weight", checked_mul(c, 6 * h, "ada_ln")?)?,
            bias: take_vec(&mut iter, "ada_ln.linear.bias", 6 * h)?,
        };
        let ln_before = take_vec(&mut iter, "layernorm_before.Rms.weight", h)?;
        let ln_after = take_vec(&mut iter, "layernorm_after.Rms.weight", h)?;
        let query = LinearWeights {
            weight: take_vec(&mut iter, "attention.query.weight", checked_mul(h, h, "query")?)?,
            bias: take_vec(&mut iter, "attention.query.bias", h)?,
        };
        let key = LinearWeights {
            weight: take_vec(&mut iter, "attention.key.weight", checked_mul(h, kv_dim, "key")?)?,
            bias: take_vec(&mut iter, "attention.key.bias", kv_dim)?,
        };
        let value = LinearWeights {
            weight: take_vec(&mut iter, "attention.value.weight", checked_mul(h, kv_dim, "value")?)?,
            bias: take_vec(&mut iter, "attention.value.bias", kv_dim)?,
        };
        let dense = LinearWeights {
            weight: take_vec(&mut iter, "attention.dense.weight", checked_mul(h, h, "dense")?)?,
            bias: take_vec(&mut iter, "attention.dense.bias", h)?,
        };
        let (q_norm, k_norm) = if cfg.qk_norm {
            (
                Some(take_vec(&mut iter, "attention.q_norm.weight", hd)?),
                Some(take_vec(&mut iter, "attention.k_norm.weight", hd)?),
            )
        } else {
            (None, None)
        };
        let h_inter = checked_mul(h, inter, "mlp")?;
        let mlp = if plan.is_mosme {
            let e_cnt = cfg.experts_per_box;
            let r_in = c + h;
            let router = LinearWeights {
                weight: take_vec(&mut iter, "expert_router.linear.weight", checked_mul(r_in, e_cnt, "router")?)?,
                bias: take_vec(&mut iter, "expert_router.linear.bias", e_cnt)?,
            };
            let mask = take_vec(&mut iter, "mlp.mask", e_cnt)?;
            let mut experts = Vec::with_capacity(e_cnt);
            for _ in 0..e_cnt {
                experts.push(ExpertWeights {
                    fc_in: LinearWeights {
                        weight: take_vec(&mut iter, "expert.fc_in.weight", h_inter)?,
                        bias: take_vec(&mut iter, "expert.fc_in.bias", inter)?,
                    },
                    fc_out: LinearWeights {
                        weight: take_vec(&mut iter, "expert.fc_out.weight", h_inter)?,
                        bias: take_vec(&mut iter, "expert.fc_out.bias", h)?,
                    },
                });
            }
            LayerMlp::Mosme {
                router,
                mask,
                experts,
            }
        } else {
            LayerMlp::Dense(ExpertWeights {
                fc_in: LinearWeights {
                    weight: take_vec(&mut iter, "mlp.Dense.fc_in.weight", h_inter)?,
                    bias: take_vec(&mut iter, "mlp.Dense.fc_in.bias", inter)?,
                },
                fc_out: LinearWeights {
                    weight: take_vec(&mut iter, "mlp.Dense.fc_out.weight", h_inter)?,
                    bias: take_vec(&mut iter, "mlp.Dense.fc_out.bias", h)?,
                },
            })
        };
        Ok(LayerWeights {
            ada_ln,
            ln_before,
            ln_after,
            query,
            key,
            value,
            dense,
            q_norm,
            k_norm,
            mlp,
            bytes: plan.bytes,
            verified,
        })
    }

    fn step_session(
        &self,
        session: &mut DecodeSession,
        new_tokens: &[u16],
        out_logits: &mut [f32],
        stats: &mut NinaStreamStats,
    ) -> Result<(), Error> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let m = new_tokens.len();
        let start_pos = session.pos;
        if session.x_buf.len() < m * h {
            session.x_buf.resize(m * h, 0.0);
        }
        let x = &mut session.x_buf[..m * h];
        for (t, &tok) in new_tokens.iter().enumerate() {
            let src = usize::from(tok) * h;
            x[t * h..(t + 1) * h].copy_from_slice(&session.embed.tok_emb[src..src + h]);
        }
        session.scratch.ensure_rows(cfg, m);

        // Stream layers with double-buffered layer `i + 1` prefetch (rendezvous
        // channel guarantees at most 2 layers resident at once).
        let n_layers = cfg.num_layers;
        if n_layers == 1 {
            let lw = self.load_layer(&session.plans[0])?;
            self.run_layer(
                start_pos,
                m,
                &lw,
                &session.embed.cond,
                x,
                &mut session.layer_caches[0],
                &mut session.scratch,
            );
            stats.total_bytes_read += lw.bytes;
            stats.peak_layer_bytes = stats.peak_layer_bytes.max(lw.bytes);
            stats.verified_files += lw.verified;
            stats.layers_streamed += 1;
        } else {
            let plans = &session.plans;
            let (tx, rx) = mpsc::sync_channel::<Result<LayerWeights, Error>>(0);
            let run_result: Result<(), Error> = std::thread::scope(|scope| {
                scope.spawn(move || {
                    for plan in &plans[1..] {
                        let loaded = self.load_layer(plan);
                        let is_err = loaded.is_err();
                        if tx.send(loaded).is_err() || is_err {
                            break;
                        }
                    }
                });
                // Move `rx` into `consume` by value so it is guaranteed to drop
                // on Ok, `?`, or panic unwind BEFORE `thread::scope` joins the
                // prefetch thread (preventing `sync_channel(0)` deadlock).
                let mut consume = |rx: mpsc::Receiver<Result<LayerWeights, Error>>| -> Result<(), Error> {
                    let mut current = self.load_layer(&plans[0])?;
                    for layer in 0..n_layers {
                        self.run_layer(
                            start_pos,
                            m,
                            &current,
                            &session.embed.cond,
                            x,
                            &mut session.layer_caches[layer],
                            &mut session.scratch,
                        );
                        stats.total_bytes_read += current.bytes;
                        stats.peak_layer_bytes = stats.peak_layer_bytes.max(current.bytes);
                        stats.verified_files += current.verified;
                        stats.layers_streamed += 1;
                        // Drop current layer before receiving next (bounded to <= 2 layers in RAM).
                        drop(current);
                        if layer + 1 < n_layers {
                            current = rx.recv().map_err(|err| {
                                Error::Format(format!(
                                    "nina_stream: prefetch channel closed early: {err}"
                                ))
                            })??;
                        } else {
                            break;
                        }
                    }
                    Ok(())
                };
                consume(rx)
            });
            run_result?;
        }

        let new_total = start_pos + m;
        let last_start = (m - 1) * h;
        let mut last_h = session.x_buf[last_start..last_start + h].to_vec();

        if session.geom_active {
            if let (Some(gp), Some(gc)) = (session.head.as_ref(), session.geom_cache.as_mut()) {
                push_geom_rows(
                    cfg,
                    gp,
                    gc,
                    m,
                    &session.x_buf[..m * h],
                    &mut session.scratch,
                );
                eval_geom_last(cfg, gp, gc, new_total, &mut session.scratch);
                for c in 0..h {
                    last_h[c] += session.scratch.g_delta[c];
                }
                stats.geom_stream_executed = true;
            }
        }

        session.pos = new_total;
        rmsnorm(
            &mut session.scratch.last_normed,
            &last_h,
            &session.final_norm,
            cfg.norm_eps,
        );
        matmul_f32(
            &mut out_logits[..cfg.vocab_size],
            &session.scratch.last_normed,
            &session.embed.tok_emb,
            1,
            h,
            cfg.vocab_size,
        );
        Ok(())
    }
}

struct LayerExec<'a> {
    cfg: &'a NinaModuleConfig,
    start_pos: usize,
    m: usize,
    lw: &'a LayerWeights,
    cond: &'a [f32],
}

impl NinaModuleStreamer {
    fn run_layer(
        &self,
        start_pos: usize,
        m: usize,
        lw: &LayerWeights,
        cond: &[f32],
        x: &mut [f32],
        cache: &mut LayerCache,
        scratch: &mut Scratch,
    ) {
        let exec = LayerExec {
            cfg: &self.config,
            start_pos,
            m,
            lw,
            cond,
        };
        let h = exec.cfg.hidden_size;

        // adaLN modulation: `SiLU(Linear(cond))` -> [6*h]
        linear_seq_into(
            &mut scratch.mods,
            exec.cond,
            1,
            exec.cfg.cond_hidden_size,
            6 * h,
            &lw.ada_ln.weight,
            &lw.ada_ln.bias,
        );
        for v in &mut scratch.mods {
            *v = siluf(*v);
        }

        // Attention branch
        for t in 0..m {
            let dst = &mut scratch.normed[t * h..(t + 1) * h];
            rmsnorm(dst, &x[t * h..(t + 1) * h], &lw.ln_before, exec.cfg.norm_eps);
            for c in 0..h {
                dst[c] = dst[c] * (1.0 + scratch.mods[h + c]) + scratch.mods[c];
            }
        }
        run_attention_cached(&exec, cache, scratch);
        for t in 0..m {
            for c in 0..h {
                x[t * h + c] += scratch.attended[t * h + c] * scratch.mods[2 * h + c];
            }
        }

        // MLP branch
        for t in 0..m {
            let dst = &mut scratch.normed[t * h..(t + 1) * h];
            rmsnorm(dst, &x[t * h..(t + 1) * h], &lw.ln_after, exec.cfg.norm_eps);
            for c in 0..h {
                dst[c] = dst[c] * (1.0 + scratch.mods[4 * h + c]) + scratch.mods[3 * h + c];
            }
        }
        match &lw.mlp {
            LayerMlp::Dense(ew) => {
                run_dense_mlp_into(
                    m,
                    h,
                    exec.cfg.intermediate_size,
                    &scratch.normed[..m * h],
                    ew,
                    &mut scratch.mlp_mid[..m * exec.cfg.intermediate_size],
                    &mut scratch.mlp_out[..m * h],
                );
            }
            LayerMlp::Mosme {
                router,
                mask,
                experts,
            } => {
                run_mosme_expert_into(exec.cfg, m, exec.cond, router, mask, experts, scratch);
            }
        }
        for t in 0..m {
            for c in 0..h {
                x[t * h + c] += scratch.mlp_out[t * h + c] * scratch.mods[5 * h + c];
            }
        }
    }
}

fn checked_mul(a: usize, b: usize, label: &str) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Format(format!("nina_stream: size overflow for '{label}'")))
}

fn check_len(vals: &[f32], expected: usize, name: &str) -> Result<(), Error> {
    if vals.len() != expected {
        return Err(Error::Format(format!(
            "nina_stream: tensor '{name}' has {} elems, expected {expected}",
            vals.len()
        )));
    }
    Ok(())
}

fn take_vec(
    iter: &mut impl Iterator<Item = Vec<f32>>,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>, Error> {
    let vals = iter
        .next()
        .ok_or_else(|| Error::Format(format!("nina_stream: missing tensor '{name}'")))?;
    check_len(&vals, expected, name)?;
    Ok(vals)
}

/// Burn `Linear` layout: weight is `[d_in, d_out]`, computing `x @ W + b`.
fn linear_row(x: &[f32], d_in: usize, d_out: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; d_out];
    linear_seq_into(&mut out, x, 1, d_in, d_out, w, b);
    out
}

/// Zero-allocation tiled/parallel Burn `Linear` (`x[n, d_in] @ W[d_in, d_out] + b`).
/// Preserves exact `i = 0..d_in` accumulation order for every `(pos, o)`, keeping
/// parallel and tiled paths bit-identical to the scalar reference.
fn linear_seq_into(
    out: &mut [f32],
    x: &[f32],
    n: usize,
    d_in: usize,
    d_out: usize,
    w: &[f32],
    b: &[f32],
) {
    if n == 0 || d_out == 0 {
        return;
    }
    let work = n.saturating_mul(d_in).saturating_mul(d_out);
    if n == 1 {
        if work >= PAR_MATMUL_WORK_MIN && d_out >= 128 {
            // Cache-line-aligned column tile (64 floats = 256 B) avoids false sharing.
            let tile = 64usize;
            let n_tiles = d_out / tile;
            peregrine_par::par_chunks_mut(&mut out[..n_tiles * tile], tile, n_tiles, 2, |s, e, dst| {
                let o0 = s * tile;
                let len = (e - s) * tile;
                dst.copy_from_slice(&b[o0..o0 + len]);
                for i in 0..d_in {
                    let xi = x[i];
                    let row = &w[i * d_out + o0..i * d_out + o0 + len];
                    for o in 0..len {
                        dst[o] += xi * row[o];
                    }
                }
            });
            let tail0 = n_tiles * tile;
            if tail0 < d_out {
                let dst = &mut out[tail0..d_out];
                let len = d_out - tail0;
                dst.copy_from_slice(&b[tail0..d_out]);
                for i in 0..d_in {
                    let xi = x[i];
                    let row = &w[i * d_out + tail0..i * d_out + d_out];
                    for o in 0..len {
                        dst[o] += xi * row[o];
                    }
                }
            }
        } else {
            let dst = &mut out[..d_out];
            dst.copy_from_slice(&b[..d_out]);
            for i in 0..d_in {
                let xi = x[i];
                let row = &w[i * d_out..(i + 1) * d_out];
                for o in 0..d_out {
                    dst[o] += xi * row[o];
                }
            }
        }
        return;
    }

    let run_rows = |start_pos: usize, dst: &mut [f32]| {
        let rows = dst.len() / d_out;
        let mut r = 0usize;
        while r + 4 <= rows {
            let x0 = &x[(start_pos + r) * d_in..(start_pos + r + 1) * d_in];
            let x1 = &x[(start_pos + r + 1) * d_in..(start_pos + r + 2) * d_in];
            let x2 = &x[(start_pos + r + 2) * d_in..(start_pos + r + 3) * d_in];
            let x3 = &x[(start_pos + r + 3) * d_in..(start_pos + r + 4) * d_in];
            let (d0, rest) = dst[r * d_out..(r + 4) * d_out].split_at_mut(d_out);
            let (d1, rest) = rest.split_at_mut(d_out);
            let (d2, d3) = rest.split_at_mut(d_out);
            d0.copy_from_slice(&b[..d_out]);
            d1.copy_from_slice(&b[..d_out]);
            d2.copy_from_slice(&b[..d_out]);
            d3.copy_from_slice(&b[..d_out]);
            for i in 0..d_in {
                let (v0, v1, v2, v3) = (x0[i], x1[i], x2[i], x3[i]);
                let row = &w[i * d_out..(i + 1) * d_out];
                for o in 0..d_out {
                    let wv = row[o];
                    d0[o] += v0 * wv;
                    d1[o] += v1 * wv;
                    d2[o] += v2 * wv;
                    d3[o] += v3 * wv;
                }
            }
            r += 4;
        }
        while r < rows {
            let xr = &x[(start_pos + r) * d_in..(start_pos + r + 1) * d_in];
            let dr = &mut dst[r * d_out..(r + 1) * d_out];
            dr.copy_from_slice(&b[..d_out]);
            for i in 0..d_in {
                let xi = xr[i];
                let row = &w[i * d_out..(i + 1) * d_out];
                for o in 0..d_out {
                    dr[o] += xi * row[o];
                }
            }
            r += 1;
        }
    };
    if n >= peregrine_par::PAR_ROWS_MIN && work >= PAR_MATMUL_WORK_MIN {
        peregrine_par::par_chunks_mut(
            &mut out[..n * d_out],
            d_out,
            n,
            peregrine_par::PAR_ROWS_MIN,
            |start, _end, seg| run_rows(start, seg),
        );
    } else {
        run_rows(0, &mut out[..n * d_out]);
    }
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

fn run_attention_cached(exec: &LayerExec<'_>, cache: &mut LayerCache, scratch: &mut Scratch) {
    let cfg = exec.cfg;
    let h = cfg.hidden_size;
    let nh = cfg.num_heads;
    let nkv = cfg.num_kv_heads;
    let hd = h / nh;
    let kv_dim = nkv * hd;
    let m = exec.m;
    let start_pos = exec.start_pos;
    let rotary_dim = ((hd as f64) * cfg.rotary_fraction).floor() as usize;
    let normed = &scratch.normed[..m * h];

    linear_seq_into(
        &mut scratch.q[..m * h],
        normed,
        m,
        h,
        h,
        &exec.lw.query.weight,
        &exec.lw.query.bias,
    );
    linear_seq_into(
        &mut scratch.k[..m * kv_dim],
        normed,
        m,
        h,
        kv_dim,
        &exec.lw.key.weight,
        &exec.lw.key.bias,
    );
    linear_seq_into(
        &mut scratch.v[..m * kv_dim],
        normed,
        m,
        h,
        kv_dim,
        &exec.lw.value.weight,
        &exec.lw.value.bias,
    );

    if let (Some(qn), Some(kn)) = (exec.lw.q_norm.as_deref(), exec.lw.k_norm.as_deref()) {
        for t in 0..m {
            for head in 0..nh {
                let slice = &mut scratch.q[t * h + head * hd..t * h + (head + 1) * hd];
                rmsnorm_inplace(slice, qn, 1e-6);
            }
            for head in 0..nkv {
                let slice =
                    &mut scratch.k[t * kv_dim + head * hd..t * kv_dim + (head + 1) * hd];
                rmsnorm_inplace(slice, kn, 1e-6);
            }
        }
    }

    for t in 0..m {
        let abs_pos = start_pos + t;
        for head in 0..nh {
            apply_rotary_partial_row(
                &mut scratch.q[t * h + head * hd..t * h + (head + 1) * hd],
                abs_pos,
                rotary_dim,
            );
        }
        for head in 0..nkv {
            apply_rotary_partial_row(
                &mut scratch.k[t * kv_dim + head * hd..t * kv_dim + (head + 1) * hd],
                abs_pos,
                rotary_dim,
            );
        }
    }

    match cache {
        LayerCache::Dense {
            k: k_cache,
            v: v_cache,
        } => {
            k_cache.extend_from_slice(&scratch.k[..m * kv_dim]);
            v_cache.extend_from_slice(&scratch.v[..m * kv_dim]);
            let total_pos = start_pos + m;
            let work = m.saturating_mul(nh).saturating_mul(total_pos).saturating_mul(hd);
            let q = &scratch.q[..m * h];
            if m == 1 {
                let out_all = &mut scratch.ctx[..h];
                if nh >= peregrine_par::PAR_ATTN_MIN && work >= PAR_ATTN_WORK_MIN {
                    peregrine_par::par_rows_mut(
                        out_all,
                        hd,
                        nh,
                        peregrine_par::PAR_ATTN_MIN,
                        |head, out| {
                            let kvh = head % nkv;
                            let qrow = &q[head * hd..(head + 1) * hd];
                            let mut scores = vec![0.0f32; total_pos];
                            for (j, score) in scores.iter_mut().enumerate() {
                                let krow = &k_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                                let mut dot = 0.0f32;
                                for d in 0..hd {
                                    dot += qrow[d] * krow[d];
                                }
                                // `1 / sqrt(head_dim)` is already folded into `query.weight`/`bias`.
                                *score = dot;
                            }
                            softmax(&mut scores);
                            out.fill(0.0);
                            for (j, &w) in scores.iter().enumerate() {
                                let vrow = &v_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                                for d in 0..hd {
                                    out[d] += w * vrow[d];
                                }
                            }
                        },
                    );
                } else {
                    let scores = &mut scratch.scores[..total_pos];
                    for head in 0..nh {
                        let kvh = head % nkv;
                        let qrow = &q[head * hd..(head + 1) * hd];
                        for (j, score) in scores.iter_mut().enumerate() {
                            let krow = &k_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qrow[d] * krow[d];
                            }
                            *score = dot;
                        }
                        softmax(scores);
                        let out = &mut out_all[head * hd..(head + 1) * hd];
                        out.fill(0.0);
                        for (j, &w) in scores.iter().enumerate() {
                            let vrow = &v_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                            for d in 0..hd {
                                out[d] += w * vrow[d];
                            }
                        }
                    }
                }
            } else if nh >= peregrine_par::PAR_ATTN_MIN && work >= PAR_ATTN_WORK_MIN {
                let per_head = m * hd;
                if scratch.head_ctx.len() < nh * per_head {
                    scratch.head_ctx.resize(nh * per_head, 0.0);
                }
                let head_ctx = &mut scratch.head_ctx[..nh * per_head];
                peregrine_par::par_rows_mut(
                    head_ctx,
                    per_head,
                    nh,
                    peregrine_par::PAR_ATTN_MIN,
                    |head, h_out| {
                        let kvh = head % nkv;
                        let mut scores = vec![0.0f32; total_pos];
                        for t in 0..m {
                            let abs_pos = start_pos + t;
                            let qrow = &q[t * h + head * hd..t * h + (head + 1) * hd];
                            let sc = &mut scores[..abs_pos + 1];
                            for (j, score) in sc.iter_mut().enumerate() {
                                let krow = &k_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                                let mut dot = 0.0f32;
                                for d in 0..hd {
                                    dot += qrow[d] * krow[d];
                                }
                                *score = dot;
                            }
                            softmax(sc);
                            let out = &mut h_out[t * hd..(t + 1) * hd];
                            out.fill(0.0);
                            for (j, &w) in sc.iter().enumerate() {
                                let vrow = &v_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                                for d in 0..hd {
                                    out[d] += w * vrow[d];
                                }
                            }
                        }
                    },
                );
                for head in 0..nh {
                    for t in 0..m {
                        scratch.ctx[t * h + head * hd..t * h + (head + 1) * hd]
                            .copy_from_slice(&head_ctx[head * per_head + t * hd..head * per_head + (t + 1) * hd]);
                    }
                }
            } else {
                scratch.ctx[..m * h].fill(0.0);
                for head in 0..nh {
                    let kvh = head % nkv;
                    for t in 0..m {
                        let abs_pos = start_pos + t;
                        let qrow = &q[t * h + head * hd..t * h + (head + 1) * hd];
                        let sc = &mut scratch.scores[..abs_pos + 1];
                        for (j, score) in sc.iter_mut().enumerate() {
                            let krow = &k_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qrow[d] * krow[d];
                            }
                            *score = dot;
                        }
                        softmax(sc);
                        let out = &mut scratch.ctx[t * h + head * hd..t * h + (head + 1) * hd];
                        for (j, &w) in sc.iter().enumerate() {
                            let vrow = &v_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                            for d in 0..hd {
                                out[d] += w * vrow[d];
                            }
                        }
                    }
                }
            }
        }
        LayerCache::Linear { s_mat, z_vec } => {
            // `elu(x) + 1 = max(x, 0) + exp(min(x, 0))` (positive for all x).
            let feat = |val: f32| if val >= 0.0 { val + 1.0 } else { val.exp() };
            let q = &scratch.q[..m * h];
            let k = &scratch.k[..m * kv_dim];
            let v = &scratch.v[..m * kv_dim];
            let ctx = &mut scratch.ctx[..m * h];
            ctx.fill(0.0);
            for head in 0..nh {
                let kvh = head % nkv;
                let s_head = &mut s_mat[head * hd * hd..(head + 1) * hd * hd];
                let z_head = &mut z_vec[head * hd..(head + 1) * hd];
                for t in 0..m {
                    let krow = &k[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                    let vrow = &v[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                    let qrow = &q[t * h + head * hd..t * h + (head + 1) * hd];
                    for d in 0..hd {
                        let fk = feat(krow[d]);
                        z_head[d] += fk;
                        let srow = &mut s_head[d * hd..(d + 1) * hd];
                        for col in 0..hd {
                            srow[col] += fk * vrow[col];
                        }
                    }
                    let mut denom = LINEAR_EPS;
                    let out = &mut ctx[t * h + head * hd..t * h + (head + 1) * hd];
                    for d in 0..hd {
                        let fq = feat(qrow[d]);
                        denom += fq * z_head[d];
                        let srow = &s_head[d * hd..(d + 1) * hd];
                        for col in 0..hd {
                            out[col] += fq * srow[col];
                        }
                    }
                    for slot in out.iter_mut().take(hd) {
                        *slot /= denom;
                    }
                }
            }
        }
    }

    linear_seq_into(
        &mut scratch.attended[..m * h],
        &scratch.ctx[..m * h],
        m,
        h,
        h,
        &exec.lw.dense.weight,
        &exec.lw.dense.bias,
    );
}

fn run_dense_mlp_into(
    n: usize,
    h: usize,
    inter: usize,
    x: &[f32],
    weights: &ExpertWeights,
    mid: &mut [f32],
    out: &mut [f32],
) {
    linear_seq_into(
        &mut mid[..n * inter],
        x,
        n,
        h,
        inter,
        &weights.fc_in.weight,
        &weights.fc_in.bias,
    );
    for v in &mut mid[..n * inter] {
        *v = exact_gelu(*v);
    }
    linear_seq_into(
        &mut out[..n * h],
        &mid[..n * inter],
        n,
        inter,
        h,
        &weights.fc_out.weight,
        &weights.fc_out.bias,
    );
}

fn run_mosme_expert_into(
    cfg: &NinaModuleConfig,
    n: usize,
    cond: &[f32],
    router: &LinearWeights,
    mask: &[f32],
    experts: &[ExpertWeights],
    scratch: &mut Scratch,
) {
    let h = cfg.hidden_size;
    let c = cfg.cond_hidden_size;
    let e_cnt = cfg.experts_per_box;
    let top_k = cfg.top_expert.clamp(1, e_cnt);
    let r_in = c + h;
    scratch.router_x[..c].copy_from_slice(cond);
    scratch.mlp_out[..n * h].fill(0.0);

    for pos in 0..n {
        scratch.router_x[c..r_in].copy_from_slice(&scratch.normed[pos * h..(pos + 1) * h]);
        linear_seq_into(
            &mut scratch.router_logits[..e_cnt],
            &scratch.router_x[..r_in],
            1,
            r_in,
            e_cnt,
            &router.weight,
            &router.bias,
        );
        for (e, logit) in scratch.router_logits.iter_mut().take(e_cnt).enumerate() {
            *logit += mask[e];
        }
        softmax(&mut scratch.router_logits[..e_cnt]);
        scratch.router_order.clear();
        scratch.router_order.extend(0..e_cnt);
        let logits = &scratch.router_logits[..e_cnt];
        scratch
            .router_order
            .sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let mut gate_sum = 0.0f32;
        for &idx in scratch.router_order.iter().take(top_k) {
            gate_sum += logits[idx];
        }
        let denom = if gate_sum > 0.0 { gate_sum } else { 1.0 };
        for &idx in scratch.router_order.iter().take(top_k) {
            let g = logits[idx] / denom;
            if g == 0.0 {
                continue;
            }
            run_dense_mlp_into(
                1,
                h,
                cfg.intermediate_size,
                &scratch.router_x[c..r_in],
                &experts[idx],
                &mut scratch.mlp_mid[..cfg.intermediate_size],
                &mut scratch.expert_out[..h],
            );
            let dst = &mut scratch.mlp_out[pos * h..(pos + 1) * h];
            for d in 0..h {
                dst[d] += g * scratch.expert_out[d];
            }
        }
    }
}

fn layer_norm_seq_into(
    out: &mut [f32],
    x: &[f32],
    n: usize,
    h: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) {
    let inv_h = 1.0 / (h as f32);
    for pos in 0..n {
        let row = &x[pos * h..(pos + 1) * h];
        let mean: f32 = row.iter().sum::<f32>() * inv_h;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() * inv_h;
        let inv_std = 1.0 / (var + eps).sqrt();
        let dst = &mut out[pos * h..(pos + 1) * h];
        for c in 0..h {
            dst[c] = (row[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

/// Incrementally append `m` new hidden rows into the cached geometric stream
/// (`proj`, `keys`, `values`, `key_norms`). `G`, `eta`, `cond`, `gamma_f`, and
/// `beta_f` were precomputed once on session load.
fn push_geom_rows(
    cfg: &NinaModuleConfig,
    gp: &GeomParams,
    gc: &mut GeomCache,
    m: usize,
    h_new: &[f32],
    scratch: &mut Scratch,
) {
    let h = cfg.hidden_size;
    let dim = cfg.geom_dim;
    if scratch.g_proj_tmp.len() < m * dim {
        scratch.g_proj_tmp.resize(m * dim, 0.0);
    }
    if scratch.g_stream.len() < m * h {
        scratch.g_stream.resize(m * h, 0.0);
    }
    if scratch.g_hn.len() < m * h {
        scratch.g_hn.resize(m * h, 0.0);
    }
    if scratch.g_keys_tmp.len() < m * dim {
        scratch.g_keys_tmp.resize(m * dim, 0.0);
    }
    if scratch.g_vals_tmp.len() < m * dim {
        scratch.g_vals_tmp.resize(m * dim, 0.0);
    }

    linear_seq_into(
        &mut scratch.g_proj_tmp[..m * dim],
        h_new,
        m,
        h,
        dim,
        &gp.slot_init.weight,
        &gp.slot_init.bias,
    );
    gc.proj.extend_from_slice(&scratch.g_proj_tmp[..m * dim]);

    for pos in 0..m {
        let src = &h_new[pos * h..(pos + 1) * h];
        let dst = &mut scratch.g_stream[pos * h..(pos + 1) * h];
        for c in 0..h {
            dst[c] = src[c] * gp.gamma_f_plus_one[c] + gp.beta_f[c];
        }
    }
    layer_norm_seq_into(
        &mut scratch.g_hn[..m * h],
        &scratch.g_stream[..m * h],
        m,
        h,
        &gp.norm_gamma,
        &gp.norm_beta,
        cfg.geom_norm_eps,
    );
    linear_seq_into(
        &mut scratch.g_keys_tmp[..m * dim],
        &scratch.g_hn[..m * h],
        m,
        h,
        dim,
        &gp.k_proj.weight,
        &gp.k_proj.bias,
    );
    linear_seq_into(
        &mut scratch.g_vals_tmp[..m * dim],
        &scratch.g_hn[..m * h],
        m,
        h,
        dim,
        &gp.v_proj.weight,
        &gp.v_proj.bias,
    );
    gc.keys.extend_from_slice(&scratch.g_keys_tmp[..m * dim]);
    gc.values.extend_from_slice(&scratch.g_vals_tmp[..m * dim]);
    for pos in 0..m {
        let krow = &scratch.g_keys_tmp[pos * dim..(pos + 1) * dim];
        let mut acc = 0.0f32;
        for r in 0..dim {
            let mut kg = 0.0f32;
            for c in 0..dim {
                kg += krow[c] * gp.metric_g[c * dim + r];
            }
            acc += kg * krow[r];
        }
        gc.key_norms.push(acc);
    }
}

/// Exact port of `GeometricStudent::geometric_pass` evaluated at final position
/// `t = n - 1` using cached `proj`/`keys`/`values`/`key_norms` and precomputed
/// metric `G` and Lipschitz step size `eta`.
fn eval_geom_last(
    cfg: &NinaModuleConfig,
    gp: &GeomParams,
    gc: &GeomCache,
    n: usize,
    scratch: &mut Scratch,
) {
    let h = cfg.hidden_size;
    let slots = cfg.geom_slots;
    let dim = cfg.geom_dim;
    let steps = cfg.geom_refine_steps;
    let codes = cfg.ncm_concept_codes;

    // 1. Initial concept slots for final position t = n - 1 (`PrefixChunks`).
    let z0 = &mut scratch.g_z0[..slots * dim];
    z0.fill(0.0);
    for j in 0..slots {
        let start = j * n / slots;
        let end = ((j + 1) * n / slots).max(start + 1);
        let inv_len = 1.0 / ((end - start) as f32);
        for p in start..end {
            for d in 0..dim {
                z0[j * dim + d] += gc.proj[p * dim + d];
            }
        }
        for d in 0..dim {
            z0[j * dim + d] *= inv_len;
        }
    }

    // 2. Residual nearest-code encoding (`nested_concepts`, straight-through forward).
    let z = &mut scratch.g_z[..slots * dim];
    if codes > 0 {
        let levels = slots.ilog2() as usize + 1;
        let scale = gp.nested_scale;
        let slot_w = &gp.slot_init.weight;
        z.fill(0.0);
        for level in 0..levels {
            let groups = 1usize << level;
            let span = slots / groups;
            let book_start = level * codes;
            let inv_span = 1.0 / (span as f32);
            for grp in 0..groups {
                scratch.g_res.fill(0.0);
                for s in 0..span {
                    let slot = grp * span + s;
                    for d in 0..dim {
                        scratch.g_res[d] += (z0[slot * dim + d] - z[slot * dim + d]) * inv_span;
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
                        dot += scratch.g_res[d] * e;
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
                        z[slot * dim + d] += chosen[d] * scale;
                    }
                }
            }
        }
    } else {
        z.copy_from_slice(z0);
    }

    // 3. Geodesic context over all visible cached keys 0..n.
    linear_seq_into(
        &mut scratch.g_q[..slots * dim],
        z,
        slots,
        dim,
        dim,
        &gp.q_proj.weight,
        &gp.q_proj.bias,
    );
    let context = &mut scratch.g_context[..slots * dim];
    context.fill(0.0);
    let scores = &mut scratch.g_scores[..n];
    for j in 0..slots {
        let qrow = &scratch.g_q[j * dim..(j + 1) * dim];
        for r in 0..dim {
            let mut acc = 0.0f32;
            for c in 0..dim {
                acc += qrow[c] * gp.metric_g[c * dim + r];
            }
            scratch.g_qg[r] = acc;
        }
        for (pos, score) in scores.iter_mut().enumerate() {
            let krow = &gc.keys[pos * dim..(pos + 1) * dim];
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += scratch.g_qg[d] * krow[d];
            }
            *score = (2.0 * dot - gc.key_norms[pos]) * gp.inv_tau;
        }
        softmax(scores);
        for (pos, &w) in scores.iter().enumerate() {
            let vrow = &gc.values[pos * dim..(pos + 1) * dim];
            for d in 0..dim {
                context[j * dim + d] += w * vrow[d];
            }
        }
    }

    // 4. Certified energy descent (`energy_grad_step`).
    let z_next = &mut scratch.g_z_next[..slots * dim];
    for _ in 0..steps {
        scratch.g_sums.fill(0.0);
        for j in 0..slots {
            for d in 0..dim {
                scratch.g_sums[d] += z[j * dim + d];
            }
        }
        for j in 0..slots {
            for d in 0..dim {
                let rep = (z[j * dim + d] * (slots as f32) - scratch.g_sums[d]) * (2.0 * gp.lambda);
                scratch.g_total[d] = z[j * dim + d] - context[j * dim + d] + rep;
            }
            for r in 0..dim {
                let mut grad_r = 0.0f32;
                for c in 0..dim {
                    grad_r += scratch.g_total[c] * gp.metric_g[c * dim + r];
                }
                z_next[j * dim + r] = z[j * dim + r] - 2.0 * gp.eta * grad_r;
            }
        }
        z.copy_from_slice(z_next);
    }

    // 5. Pool relaxed slots and project back into the residual stream.
    scratch.g_pooled.fill(0.0);
    let inv_slots = 1.0 / (slots as f32);
    for j in 0..slots {
        for d in 0..dim {
            scratch.g_pooled[d] += z[j * dim + d] * inv_slots;
        }
    }
    linear_seq_into(
        &mut scratch.g_delta[..h],
        &scratch.g_pooled[..dim],
        1,
        dim,
        h,
        &gp.readout.weight,
        &gp.readout.bias,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine_core::sha256::Sha256;
    use std::path::PathBuf;

    fn write_st(
        path: &Path,
        tensors: &[(&str, Vec<usize>, Vec<f32>)],
    ) -> Result<(String, u64), Error> {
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
        let mut hdr =
            serde_json::to_vec(&Value::Object(header)).map_err(|e| Error::Format(e.to_string()))?;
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

    fn build_tiny_store(dir: &Path, active_geom: bool) -> Result<(), Error> {
        if dir.exists() {
            std::fs::remove_dir_all(dir)?;
        }
        std::fs::create_dir_all(dir)?;
        let (h, c, f, inter, vocab) = (8usize, 4usize, 4usize, 4usize, 16usize);
        let (slots, dim, steps, codes, gc, gf) = (2usize, 4usize, 2usize, 2usize, 4usize, 4usize);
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
            "vocab_size": vocab,
            "geom_slots": if active_geom { slots } else { 0 },
            "geom_dim": if active_geom { dim } else { 0 },
            "geom_refine_steps": if active_geom { steps } else { 0 },
            "ncm_concept_codes": if active_geom { codes } else { 0 },
            "geom_cond_hidden": if active_geom { gc } else { 0 },
            "geom_frequency": if active_geom { gf } else { 0 }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&cfg).map_err(|e| Error::Format(e.to_string()))?,
        )?;

        let mut files = Vec::new();
        let mut push_file = |rel: &str,
                             layer: Option<usize>,
                             ts: &[(&str, Vec<usize>, Vec<f32>)]|
         -> Result<(), Error> {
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

        let emb: Vec<f32> = (0..vocab * h)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        push_file(
            "base/embed.safetensors",
            None,
            &[
                ("model.token_embedding.weight", vec![vocab, h], emb),
                (
                    "model.time_embedder.linear_1.weight",
                    vec![f, c],
                    vec![0.05; f * c],
                ),
                ("model.time_embedder.linear_1.bias", vec![c], vec![0.0; c]),
                (
                    "model.time_embedder.linear_2.weight",
                    vec![c, c],
                    vec![0.05; c * c],
                ),
                ("model.time_embedder.linear_2.bias", vec![c], vec![0.0; c]),
            ],
        )?;
        if active_geom {
            let ramp = |n: usize, s: f32| -> Vec<f32> {
                (0..n).map(|i| ((i % 5) as f32 - 2.0) * s).collect()
            };
            push_file(
                "base/head.safetensors",
                None,
                &[
                    ("slot_init.weight", vec![h, dim], ramp(h * dim, 0.03)),
                    ("slot_init.bias", vec![dim], ramp(dim, 0.02)),
                    ("geom.attn_tau", vec![1], vec![0.1]),
                    ("geom.repulsion", vec![1], vec![-0.2]),
                    ("geom.metric.lower", vec![dim, dim], ramp(dim * dim, 0.04)),
                    ("geom.metric.log_diag", vec![dim], ramp(dim, 0.05)),
                    (
                        "geom.sigma_embedder.linear_1.weight",
                        vec![gf, gc],
                        ramp(gf * gc, 0.03),
                    ),
                    ("geom.sigma_embedder.linear_1.bias", vec![gc], vec![0.0; gc]),
                    (
                        "geom.sigma_embedder.linear_2.weight",
                        vec![gc, gc],
                        ramp(gc * gc, 0.03),
                    ),
                    ("geom.sigma_embedder.linear_2.bias", vec![gc], vec![0.0; gc]),
                    (
                        "geom.film_scale.weight",
                        vec![gc, h],
                        ramp(gc * h, 0.02),
                    ),
                    ("geom.film_scale.bias", vec![h], vec![0.01; h]),
                    (
                        "geom.film_shift.weight",
                        vec![gc, h],
                        ramp(gc * h, 0.02),
                    ),
                    ("geom.film_shift.bias", vec![h], vec![-0.01; h]),
                    ("geom.norm_tokens.gamma", vec![h], vec![1.0; h]),
                    ("geom.norm_tokens.beta", vec![h], vec![0.0; h]),
                    ("geom.q_proj.weight", vec![dim, dim], ramp(dim * dim, 0.05)),
                    ("geom.q_proj.bias", vec![dim], vec![0.0; dim]),
                    ("geom.k_proj.weight", vec![h, dim], ramp(h * dim, 0.04)),
                    ("geom.k_proj.bias", vec![dim], vec![0.0; dim]),
                    ("geom.v_proj.weight", vec![h, dim], ramp(h * dim, 0.04)),
                    ("geom.v_proj.bias", vec![dim], vec![0.0; dim]),
                    ("readout.weight", vec![dim, h], ramp(dim * h, 0.06)),
                    ("readout.bias", vec![h], ramp(h, 0.01)),
                ],
            )?;
        } else {
            push_file(
                "base/head.safetensors",
                None,
                &[
                    ("readout.weight", vec![4, h], vec![0.0; 4 * h]),
                    ("readout.bias", vec![h], vec![0.0; h]),
                ],
            )?;
        }
        push_file(
            "base/norm.safetensors",
            None,
            &[("model.final_norm.Rms.weight", vec![h], vec![1.0; h])],
        )?;
        for layer in 0..2usize {
            let vary = |n: usize, base: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| base + ((i + layer) % 3) as f32 * 0.01)
                    .collect()
            };
            let mut ts = vec![
                (
                    format!("model.layers.{layer}.ada_ln.linear.weight"),
                    vec![c, 6 * h],
                    vary(c * 6 * h, 0.02),
                ),
                (
                    format!("model.layers.{layer}.ada_ln.linear.bias"),
                    vec![6 * h],
                    vec![0.0; 6 * h],
                ),
                (
                    format!("model.layers.{layer}.layernorm_before.Rms.weight"),
                    vec![h],
                    vec![1.0; h],
                ),
                (
                    format!("model.layers.{layer}.layernorm_after.Rms.weight"),
                    vec![h],
                    vec![1.0; h],
                ),
                (
                    format!("model.layers.{layer}.attention.query.weight"),
                    vec![h, h],
                    vary(h * h, 0.04),
                ),
                (
                    format!("model.layers.{layer}.attention.query.bias"),
                    vec![h],
                    vec![0.0; h],
                ),
                (
                    format!("model.layers.{layer}.attention.key.weight"),
                    vec![h, 4],
                    vary(h * 4, 0.04),
                ),
                (
                    format!("model.layers.{layer}.attention.key.bias"),
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    format!("model.layers.{layer}.attention.value.weight"),
                    vec![h, 4],
                    vary(h * 4, 0.05),
                ),
                (
                    format!("model.layers.{layer}.attention.value.bias"),
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    format!("model.layers.{layer}.attention.dense.weight"),
                    vec![h, h],
                    vary(h * h, 0.03),
                ),
                (
                    format!("model.layers.{layer}.attention.dense.bias"),
                    vec![h],
                    vec![0.0; h],
                ),
                (
                    format!("model.layers.{layer}.attention.q_norm.weight"),
                    vec![4],
                    vec![1.0; 4],
                ),
                (
                    format!("model.layers.{layer}.attention.k_norm.weight"),
                    vec![4],
                    vec![1.0; 4],
                ),
            ];
            if layer == 0 {
                ts.push((
                    format!("model.layers.{layer}.mlp.Dense.fc_in.weight"),
                    vec![h, inter],
                    vary(h * inter, 0.05),
                ));
                ts.push((
                    format!("model.layers.{layer}.mlp.Dense.fc_in.bias"),
                    vec![inter],
                    vec![0.0; inter],
                ));
                ts.push((
                    format!("model.layers.{layer}.mlp.Dense.fc_out.weight"),
                    vec![inter, h],
                    vary(inter * h, 0.05),
                ));
                ts.push((
                    format!("model.layers.{layer}.mlp.Dense.fc_out.bias"),
                    vec![h],
                    vec![0.0; h],
                ));
            }
            let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = ts
                .iter()
                .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
                .collect();
            push_file(&format!("base/layer-{layer:03}.safetensors"), Some(layer), &refs)?;
        }
        for (key, val) in [("rust", 0.08f32), ("python", -0.08f32)] {
            let rel = format!("experts/coding/{key}/layer-001.safetensors");
            let ts = vec![
                (
                    "model.layers.1.mlp.expert_router.linear.weight",
                    vec![c + h, 2],
                    vec![0.01; (c + h) * 2],
                ),
                ("model.layers.1.mlp.expert_router.linear.bias", vec![2], vec![0.0; 2]),
                ("model.layers.1.mlp.mask", vec![1, 2], vec![0.0, 0.0]),
                (
                    "model.layers.1.mlp.experts.0.fc_in.weight",
                    vec![h, inter],
                    vec![val; h * inter],
                ),
                ("model.layers.1.mlp.experts.0.fc_in.bias", vec![inter], vec![0.0; inter]),
                (
                    "model.layers.1.mlp.experts.0.fc_out.weight",
                    vec![inter, h],
                    vec![val; inter * h],
                ),
                ("model.layers.1.mlp.experts.0.fc_out.bias", vec![h], vec![0.0; h]),
                (
                    "model.layers.1.mlp.experts.1.fc_in.weight",
                    vec![h, inter],
                    vec![val; h * inter],
                ),
                ("model.layers.1.mlp.experts.1.fc_in.bias", vec![inter], vec![0.0; inter]),
                (
                    "model.layers.1.mlp.experts.1.fc_out.weight",
                    vec![inter, h],
                    vec![val; inter * h],
                ),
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
        let dir: PathBuf =
            std::env::temp_dir().join(format!("peregrine-nina-stream-{}", std::process::id()));
        build_tiny_store(&dir, false)?;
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
        // Reading the tampered python expert in a fresh session (before caching
        // its SHA-256 verification) must fail verification.
        let fresh = NinaModuleStreamer::open(&dir, Verify::Full, 2)?;
        assert!(fresh
            .forward_last_logits(&[1, 2, 3, 4], ("coding", "python"))
            .is_err());
        // Within the same session, an already-verified rust expert keeps working.
        assert_eq!(
            rust_out.last_logits,
            fresh.forward_last_logits(&[1, 2, 3, 4], ("coding", "rust"))?.last_logits
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn streams_real_step5_module_store() -> Result<(), Error> {
        let store = std::env::var_os("PEREGRINE_STEP5_STORE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from("/run/media/kali/632F-C23C/step5-distill-run/modules/store")
            });
        if !store.join("manifest.json").is_file() {
            eprintln!(
                "note: skipping streams_real_step5_module_store (missing local store '{}'; set PEREGRINE_STEP5_STORE)",
                store.display()
            );
            return Ok(());
        }
        let streamer = NinaModuleStreamer::open(&store, Verify::Full, 4)?;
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
        assert!(
            (neg_seen[0] - (-0.6)).abs() < 1e-6,
            "seen negative logit must be multiplied by penalty"
        );
        assert_eq!(neg_seen[1], 0.5);
    }

    #[test]
    fn no_repeat_ngram_size_deduplicates_banned_candidates() {
        let opts = NinaDecodeOptions {
            max_new_tokens: 8,
            eos_token: None,
            repetition_penalty: 1.0,
            repetition_window: 0,
            no_repeat_ngram_size: 3,
        };
        // History repeats [1, 2] -> continuation token `1` appears 3 times.
        // With only 3 finite logits, an un-deduplicated Vec has len 3 >= 3 and
        // silently disables blocking. After dedup, len 1 < 3 so token 1 is banned.
        let mut logits = vec![0.1f32, 2.0, 0.5, f32::NEG_INFINITY];
        apply_decode_penalties(&mut logits, &[1, 2, 1, 2, 1, 2, 1, 2], &opts);
        assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
        assert_eq!(logits[0], 0.1);
        assert_eq!(logits[2], 0.5);

        // If every finite token would genuinely be banned, keep them selectable.
        let mut tight = vec![0.5f32, 1.0, f32::NEG_INFINITY];
        apply_decode_penalties(&mut tight, &[0, 1, 0, 0, 1, 1, 0], &opts);
        assert!(tight.iter().any(|v| v.is_finite()));
    }

    #[test]
    fn cached_incremental_decode_matches_full_recompute_oracle() -> Result<(), Error> {
        let dir: PathBuf = std::env::temp_dir().join(format!(
            "peregrine-nina-oracle-{}",
            std::process::id()
        ));
        build_tiny_store(&dir, true)?;
        let streamer = NinaModuleStreamer::open(&dir, Verify::Full, 2)?;
        let prompt = [1u16, 2, 3, 4];
        let opts = NinaDecodeOptions {
            max_new_tokens: 6,
            eos_token: None,
            repetition_penalty: 1.0,
            repetition_window: 0,
            no_repeat_ngram_size: 0,
        };

        // Cached incremental decode session.
        let mut cached_stats = NinaStreamStats::empty();
        let mut session = streamer.init_session(
            ("coding", "rust"),
            prompt.len(),
            prompt.len() + opts.max_new_tokens,
            &mut cached_stats,
        )?;
        assert!(cached_stats.geom_stream_active);
        let head_bytes = std::fs::metadata(dir.join("base/head.safetensors"))?.len();
        let embed_bytes = std::fs::metadata(dir.join("base/embed.safetensors"))?.len();
        let norm_bytes = std::fs::metadata(dir.join("base/norm.safetensors"))?.len();
        assert_eq!(
            cached_stats.total_bytes_read,
            head_bytes + embed_bytes + norm_bytes,
            "head.safetensors must be read exactly once even when geom stream is active"
        );

        let mut oracle_tokens = prompt.to_vec();
        let mut cached_tokens = Vec::new();
        let mut cached_logits = vec![0.0f32; streamer.config().vocab_size];
        for step in 0..opts.max_new_tokens {
            if step == 0 {
                streamer.step_session(
                    &mut session,
                    &prompt,
                    &mut cached_logits,
                    &mut cached_stats,
                )?;
            } else {
                let prev = cached_tokens[cached_tokens.len() - 1];
                streamer.step_session(
                    &mut session,
                    &[prev],
                    &mut cached_logits,
                    &mut cached_stats,
                )?;
            }
            let oracle_out = streamer.forward_last_logits(&oracle_tokens, ("coding", "rust"))?;
            assert!(oracle_out.stats.geom_stream_executed);
            assert!(cached_stats.geom_stream_executed);
            assert_eq!(cached_logits.len(), oracle_out.last_logits.len());
            for (v, (&got, &want)) in cached_logits
                .iter()
                .zip(oracle_out.last_logits.iter())
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "step {step} logit[{v}] mismatch: cached={got} oracle={want}"
                );
            }
            let next = cached_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u16)
                .ok_or_else(|| Error::Format("empty logits".into()))?;
            cached_tokens.push(next);
            oracle_tokens.push(next);
        }

        // Verify public generate_tokens_stream yields identical tokens and verifies each file once.
        let mut streamed = Vec::new();
        let (gen, gen_stats) = streamer.generate_tokens_stream(
            &prompt,
            ("coding", "rust"),
            &opts,
            |tok| {
                streamed.push(tok);
                true
            },
        )?;
        assert_eq!(gen, cached_tokens);
        assert_eq!(streamed, cached_tokens);
        assert_eq!(gen_stats.verified_files, 0, "files already verified in this session");
        assert!(gen_stats.geom_stream_active && gen_stats.geom_stream_executed);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn generate_tokens_respects_context_and_decode_options() -> Result<(), Error> {
        let dir: PathBuf =
            std::env::temp_dir().join(format!("peregrine-nina-gen-{}", std::process::id()));
        build_tiny_store(&dir, false)?;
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
        // 6 unique files: embed, head, norm, base/layer-000, base/layer-001, expert/layer-001.
        assert_eq!(stats.verified_files, 6);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn prefetch_returns_err_without_deadlock_on_corrupt_layers() -> Result<(), Error> {
        let dir0: PathBuf =
            std::env::temp_dir().join(format!("peregrine-nina-dl0-{}", std::process::id()));
        let dir1: PathBuf =
            std::env::temp_dir().join(format!("peregrine-nina-dl1-{}", std::process::id()));
        let dir2: PathBuf =
            std::env::temp_dir().join(format!("peregrine-nina-dl2-{}", std::process::id()));
        // Build a 3-layer store so layer-1 error also has a layer-2 iteration behind it.
        let build_3 = |d: &Path| -> Result<(), Error> {
            build_tiny_store(d, false)?;
            let cfg_path = d.join("config.json");
            let mut cfg: Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)
                .map_err(|e| Error::Format(e.to_string()))?;
            cfg["num_layers"] = serde_json::json!(3);
            std::fs::write(
                &cfg_path,
                serde_json::to_vec(&cfg).map_err(|e| Error::Format(e.to_string()))?,
            )?;
            let (h, inter, c) = (8usize, 4usize, 4usize);
            let ts = vec![
                ("model.layers.2.ada_ln.linear.weight", vec![c, 6 * h], vec![0.02; c * 6 * h]),
                ("model.layers.2.ada_ln.linear.bias", vec![6 * h], vec![0.0; 6 * h]),
                ("model.layers.2.layernorm_before.Rms.weight", vec![h], vec![1.0; h]),
                ("model.layers.2.layernorm_after.Rms.weight", vec![h], vec![1.0; h]),
                ("model.layers.2.attention.query.weight", vec![h, h], vec![0.04; h * h]),
                ("model.layers.2.attention.query.bias", vec![h], vec![0.0; h]),
                ("model.layers.2.attention.key.weight", vec![h, 4], vec![0.04; h * 4]),
                ("model.layers.2.attention.key.bias", vec![4], vec![0.0; 4]),
                ("model.layers.2.attention.value.weight", vec![h, 4], vec![0.05; h * 4]),
                ("model.layers.2.attention.value.bias", vec![4], vec![0.0; 4]),
                ("model.layers.2.attention.dense.weight", vec![h, h], vec![0.03; h * h]),
                ("model.layers.2.attention.dense.bias", vec![h], vec![0.0; h]),
                ("model.layers.2.attention.q_norm.weight", vec![4], vec![1.0; 4]),
                ("model.layers.2.attention.k_norm.weight", vec![4], vec![1.0; 4]),
                ("model.layers.2.mlp.Dense.fc_in.weight", vec![h, inter], vec![0.05; h * inter]),
                ("model.layers.2.mlp.Dense.fc_in.bias", vec![inter], vec![0.0; inter]),
                ("model.layers.2.mlp.Dense.fc_out.weight", vec![inter, h], vec![0.05; inter * h]),
                ("model.layers.2.mlp.Dense.fc_out.bias", vec![h], vec![0.0; h]),
            ];
            let (sha, bytes) = write_st(&d.join("base/layer-002.safetensors"), &ts)?;
            let man_path = d.join("manifest.json");
            let mut man: Value = serde_json::from_slice(&std::fs::read(&man_path)?)
                .map_err(|e| Error::Format(e.to_string()))?;
            if let Some(arr) = man.get_mut("files").and_then(Value::as_array_mut) {
                arr.push(serde_json::json!({
                    "path": "base/layer-002.safetensors",
                    "sha256": sha,
                    "bytes": bytes,
                    "layer": 2,
                    "tensors": []
                }));
            }
            std::fs::write(
                &man_path,
                serde_json::to_vec(&man).map_err(|e| Error::Format(e.to_string()))?,
            )?;
            Ok(())
        };

        for (d, target) in [
            (&dir0, "base/layer-000.safetensors"),
            (&dir1, "base/layer-001.safetensors"),
            (&dir2, "base/layer-002.safetensors"),
        ] {
            build_3(d)?;
            let p = d.join(target);
            let mut bytes = std::fs::read(&p)?;
            if let Some(last) = bytes.last_mut() {
                *last ^= 0xff;
            }
            std::fs::write(&p, bytes)?;
            let store_dir = d.clone();
            let (done_tx, done_rx) = mpsc::channel();
            std::thread::spawn(move || {
                let res = NinaModuleStreamer::open(&store_dir, Verify::Full, 2)
                    .and_then(|s| s.forward_last_logits(&[1, 2], ("coding", "rust")));
                if let Err(err) = done_tx.send(res.is_err()) {
                    peregrine_io::note_advisory_err("deadlock regression send", &err);
                }
            });
            let failed = done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .map_err(|err| Error::Format(format!("prefetch deadlocked on {target}: {err}")))?;
            assert!(failed, "expected error on tampered {target}");
            std::fs::remove_dir_all(d)?;
        }
        Ok(())
    }
}
