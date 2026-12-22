//! StepFun Step 5 Preview (`model_type: step5`) mechanisms: the sigmoid MoE
//! router (selection-only expert bias, FP32 logits, no renormalization), and
//! *Sparse GQA* — the full-attention lane's block-merge indexer, which pools
//! 8-token regions and lets each KV group select its own top-k regions before
//! the main path reads token-level K/V inside them.
//!
//! Supported today (exercised by `step5_tests` on a tiny fixture): the
//! single-stream CPU forward — `generate`, `forward_step`, `forward_hidden` and
//! `teacher_forcing` — with bit-identical chunked-prefill vs stepwise-decode
//! state handling, both the sliding-window and the sparse full-attention lanes,
//! and both the dense-FFN and the routed-MoE layers.
//!
//! Not supported — each refuses loudly with a `step5`-prefixed error rather
//! than running a degraded path:
//! * batched / concurrent serving (the region-selection path has no
//!   multi-sequence rollback wired yet);
//! * MTP drafts and speculative decoding (the checkpoint's three MTP layers are
//!   not loaded; greedy stays plain-greedy rather than mis-verified);
//! * GPU lanes (the Step5 forward never consults them — CPU-only, no silent
//!   fallback involved);
//! * the vision tower (the model is multimodal; this engine runs the language
//!   backbone and refuses image inputs rather than dropping them).
//!
//! Parallelism: resident `moe_forward_step5` evaluates routed-expert plans in
//! parallel via `peregrine_par::par_map` and `CsaIndexer::select` parallelizes
//! per-group block scoring above its work gate, while demand mode stays
//! one-expert-at-a-time by contract. Reductions and scatters stay in serial
//! batch-union order so results stay bit-identical to the scalar reference.

#[cfg(test)]
#[path = "step5_tests.rs"]
mod tests;

use peregrine_core::config::Step5Cfg;
use peregrine_core::{Cfg, Error};

fn invalid(message: &str) -> Error {
    Error::Format(format!("step5: {message}"))
}

/// Loud refusal for one of the paths listed as unsupported in the module docs.
pub(crate) fn unsupported(what: &str) -> Error {
    Error::Format(format!(
        "step5: {what} is not supported on this architecture"
    ))
}

pub fn mtp_unsupported() -> Error {
    Error::Format(
        "step5: MTP and speculative decoding are not supported on this architecture".into(),
    )
}

pub(crate) fn require_runtime(_cfg: &Cfg) -> Result<(), Error> {
    // The single-stream forward is implemented in `Model::forward_hidden_step5`.
    Ok(())
}

fn finite(values: &[f32]) -> Result<(), Error> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite mechanism input or output"));
    }
    Ok(())
}

fn load_vector(
    st: &peregrine_core::SafeTensors,
    name: &str,
    shape: &[i64],
) -> Result<Vec<f32>, Error> {
    let t = st
        .tensors()
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| invalid(&format!("missing {name}")))?;
    if t.dtype != peregrine_core::Dtype::F32 || t.shape != shape {
        return Err(invalid(&format!("{name}: expected F32 {shape:?}")));
    }
    let mut values = vec![0.0; shape.iter().product::<i64>() as usize];
    st.read_f32(name, &mut values)?;
    finite(&values)?;
    Ok(values)
}

/// One routed-expert selection plan in batch-union order: the expert, the rows
/// that route to it, and each row's gate weight. Shared by the resident and the
/// on-demand paths so the scatter order — and therefore the f32 accumulation
/// order — is identical between them.
pub(crate) struct Step5Plan {
    pub expert: usize,
    pub rows: Vec<usize>,
    pub weights: Vec<f32>,
}

/// Step 5's router: `sigmoid(logit)` in FP32, top-k by *biased* score, weights
/// taken from the *unbiased* sigmoid and renormalized over the top-k, then
/// scaled by `moe_router_scaling_factor`.
///
/// The bias (`use_moe_router_bias`) is added for selection only and removed from
/// the weights — a load-balancing nudge that must not change served tokens.
/// There is no `norm_topk_prob` step: the checkpoint does not renormalize.
pub(crate) fn route_sigmoid(
    x: &[f32],
    router_w: &[f32],
    router_bias: &[f32],
    cfg: &Cfg,
) -> Result<crate::router::Routed, Error> {
    let s5 = cfg
        .step5
        .as_ref()
        .ok_or_else(|| invalid("missing step5 geometry"))?;
    let d = cfg.hidden as usize;
    let k = cfg.topk as usize;
    let e_n = cfg.n_experts as usize;
    let s_n = x.len() / d;
    if d == 0 || x.len() != s_n * d || router_w.len() != e_n * d {
        return Err(invalid("invalid step5 router geometry"));
    }
    if router_bias.len() != e_n {
        return Err(invalid("step5 router bias width mismatch"));
    }
    finite(x)?;
    finite(router_w)?;
    finite(router_bias)?;
    let scale = s5.router_scale as f64;
    // FP32 logits accumulated in f64: exact on the host, and the ordering is
    // fixed by the sort's index tiebreak, so thread count cannot change ids.
    let mut logits = vec![0.0f64; e_n];
    let mut routed = crate::router::Routed {
        idx: Vec::with_capacity(s_n * k),
        w: Vec::with_capacity(s_n * k),
        keff: vec![k as i32; s_n],
        k,
    };
    for row in x.chunks_exact(d) {
        for (logit, w_row) in logits.iter_mut().zip(router_w.chunks_exact(d)) {
            *logit = w_row
                .iter()
                .zip(row)
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
        }
        let mut order: Vec<usize> = (0..e_n).collect();
        // Descending by biased score, ties by expert index (ascending) — the
        // same determinism rule the softmax router uses.
        order.sort_by(|&a, &b| {
            (logits[b] + router_bias[b] as f64)
                .total_cmp(&(logits[a] + router_bias[a] as f64))
                .then(a.cmp(&b))
        });
        order.truncate(k);
        // `sigmoid(l) = 1 / (1 + exp(-l))` — the negation must bind before the
        // exponent, or a zero logit divides by zero.
        let sum: f64 = order
            .iter()
            .map(|&e| 1.0 / (1.0 + (-logits[e]).exp()))
            .sum::<f64>();
        let sum = if sum > 0.0 { sum } else { 1.0 };
        for &e in order.iter() {
            routed.idx.push(e as i32);
            routed
                .w
                .push(((1.0 / (1.0 + (-logits[e]).exp()) / sum) * scale) as f32);
        }
    }
    Ok(routed)
}

/// Bucket every routed row by expert in batch-union order, one row per
/// (position, expert). `batch_union` order is what fixes the scatter order.
pub(crate) fn expert_plans(r: &crate::router::Routed, s_n: usize, e_n: usize) -> Vec<Step5Plan> {
    let union = crate::router::batch_union(r, s_n);
    let mut slot_of: Vec<Option<usize>> = vec![None; e_n];
    let mut plans: Vec<Step5Plan> = Vec::with_capacity(union.len());
    for &e in union.iter() {
        if let Some(slot) = usize::try_from(e).ok().filter(|&e| e < e_n) {
            if slot_of[slot].is_none() {
                slot_of[slot] = Some(plans.len());
                plans.push(Step5Plan {
                    expert: slot,
                    rows: Vec::new(),
                    weights: Vec::new(),
                });
            }
        }
    }
    for s in 0..s_n {
        for kk in 0..(r.keff[s].max(0) as usize).min(r.k) {
            let e = match usize::try_from(r.idx[s * r.k + kk]) {
                Ok(e) => e,
                Err(err) => {
                    peregrine_io::note_advisory_err("expert id conversion (row skipped)", &err);
                    continue;
                }
            };
            let Some(&Some(pi)) = slot_of.get(e) else {
                continue;
            };
            if plans[pi].rows.last() == Some(&s) {
                continue;
            }
            plans[pi].rows.push(s);
            plans[pi].weights.push(r.w[s * r.k + kk]);
        }
    }
    plans.retain(|p| !p.rows.is_empty());
    plans
}

/// The Sparse GQA indexer. Region keys are mean-pooled `csa_region`-token blocks
/// of each token's projected key; each provider group scores the blocks with its
/// own query heads and keeps its own top-k regions, so different KV groups read
/// different history. Weights live in `step5::Layer` (they are `Matrix`/f32
/// tensors `QtWeight` cannot carry).
pub(crate) struct CsaIndexer {
    /// The hidden width the key/query projections consume.
    hidden: usize,
    /// `[csa_head_dim, hidden]` — projects a token into indexer key space.
    key_proj: crate::qwen4::Matrix,
    /// Per-head RMS norm over the indexer key dim, applied after the pooling.
    key_norm: Vec<f32>,
    /// `[groups * q_heads * csa_head_dim, hidden]` — the indexer queries.
    query_proj: crate::qwen4::Matrix,
    /// Per-head RMS norm over the indexer query dim.
    query_norm: Vec<f32>,
}

impl CsaIndexer {
    pub(crate) fn load(
        st: &peregrine_core::SafeTensors,
        prefix: &str,
        s5: &Step5Cfg,
        hidden: usize,
    ) -> Result<Self, Error> {
        let hd = s5.csa_head_dim as usize;
        Ok(Self {
            hidden,
            key_proj: crate::qwen4::Matrix::load_critical(
                st,
                &format!("{prefix}index_key_proj.weight"),
                hd,
                hidden,
            )?,
            key_norm: load_vector(st, &format!("{prefix}index_key_norm.weight"), &[hd as i64])?,
            query_proj: crate::qwen4::Matrix::load_critical(
                st,
                &format!("{prefix}index_query_proj.weight"),
                s5.csa_groups as usize * s5.csa_query_heads as usize * hd,
                hidden,
            )?,
            query_norm: load_vector(
                st,
                &format!("{prefix}index_query_norm.weight"),
                &[hd as i64],
            )?,
        })
    }

    /// The indexer key for one position: `key_proj · hidden`, then the per-head
    /// norm. Appended to the layer's key cache in forward order.
    ///
    /// `key_width_hint` is the per-position cache width (`csa_head_dim`), so a
    /// caller can slice a partially-filled cache to the rows it may score.
    pub(crate) fn key_width_hint(&self) -> usize {
        self.key_norm.len()
    }

    pub(crate) fn key(&self, hidden: &[f32], eps: f32) -> Result<Vec<f32>, Error> {
        let projected = self.key_proj.apply(hidden)?;
        crate::qwen4::rms_norm(&projected, &self.key_norm, self.key_norm.len(), eps)
    }

    /// For the query at `pos`, the sorted position list each provider group
    /// admits. Region `b` covers `[b*region, (b+1)*region)`; the query's own
    /// (incomplete) region is always admitted in full — it is not yet scorable.
    ///
    /// `keys` is the layer's cached key vector per position, `[kv_rows, hd]`.
    #[cfg(test)]
    pub(crate) fn select(
        &self,
        hidden: &[f32],
        keys: &[f32],
        kv_rows: usize,
        s5: &Step5Cfg,
        eps: f32,
    ) -> Result<Vec<Vec<usize>>, Error> {
        let region = s5.csa_region as usize;
        let hd = s5.csa_head_dim as usize;
        if region == 0
            || hd == 0
            || hidden.len() != self.hidden
            || !keys.len().is_multiple_of(hd)
            || keys.len() / hd != kv_rows
        {
            return Err(invalid("invalid CSA indexer cache geometry"));
        }
        finite(hidden)?;
        finite(keys)?;
        let complete = kv_rows / region;
        let region_keys = if complete > 0 {
            let mut pooled = vec![0.0f32; complete * hd];
            for b in 0..complete {
                for t in (b * region)..((b + 1) * region) {
                    for (o, &v) in pooled[b * hd..(b + 1) * hd]
                        .iter_mut()
                        .zip(&keys[t * hd..(t + 1) * hd])
                    {
                        *o += v;
                    }
                }
                for v in pooled[b * hd..(b + 1) * hd].iter_mut() {
                    *v /= region as f32;
                }
            }
            crate::qwen4::rms_norm(&pooled, &self.key_norm, hd, eps)?
        } else {
            Vec::new()
        };
        self.select_from_region_keys(hidden, &region_keys, kv_rows, s5, eps)
    }

    /// Score pre-pooled and normed `region_keys` (`[kv_rows / region, hd]`)
    /// so `step5_attention` pools newly completed blocks incrementally instead
    /// of re-pooling and re-scanning all historical keys on every token.
    pub(crate) fn select_from_region_keys(
        &self,
        hidden: &[f32],
        region_keys: &[f32],
        kv_rows: usize,
        s5: &Step5Cfg,
        eps: f32,
    ) -> Result<Vec<Vec<usize>>, Error> {
        let region = s5.csa_region as usize;
        let groups = s5.csa_groups as usize;
        let q_heads = s5.csa_query_heads as usize;
        let hd = s5.csa_head_dim as usize;
        let top_regions = s5.csa_topk_regions as usize;
        if region == 0 || hd == 0 || groups == 0 || hidden.len() != self.hidden {
            return Err(invalid("invalid CSA indexer cache geometry"));
        }
        let complete = kv_rows / region;
        if region_keys.len() != complete * hd {
            return Err(invalid("invalid CSA indexer region key geometry"));
        }
        // The current (incomplete) region: always admitted, by rule.
        let current: Vec<usize> = (complete * region..kv_rows).collect();
        if complete == 0 {
            return Ok(vec![current; groups]);
        }
        // The query heads, normed once and reused by every group.
        let query_all = self.query_proj.apply(hidden)?;
        let query = crate::qwen4::rms_norm(&query_all, &self.query_norm, hd, eps)?;
        let gate = if groups >= 2 && complete.saturating_mul(q_heads).saturating_mul(hd) >= 1 << 14
        {
            peregrine_par::PAR_ATTN_MIN
        } else {
            usize::MAX
        };
        let inv_hd = 1.0 / hd as f32;
        let results: Vec<Result<Vec<usize>, Error>> =
            peregrine_par::par_map(groups, gate, |g| {
                let mut scores: Vec<f32> = Vec::with_capacity(complete);
                let qg = &query[g * q_heads * hd..(g + 1) * q_heads * hd];
                for b in 0..complete {
                    let block = &region_keys[b * hd..(b + 1) * hd];
                    let score = qg
                        .chunks_exact(hd)
                        .map(|q| {
                            q.iter()
                                .zip(block)
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                .max(0.0)
                        })
                        .sum::<f32>()
                        * inv_hd;
                    scores.push(score);
                }
                finite(&scores)?;
                let keep = crate::dsa::select_topk(&scores, top_regions.min(complete));
                let mut positions: Vec<usize> =
                    Vec::with_capacity(keep.len() * region + current.len());
                for block in keep {
                    positions.extend(block * region..(block + 1) * region);
                }
                positions.extend(current.iter().copied());
                positions.sort_unstable();
                positions.dedup();
                Ok(positions)
            });
        let mut out = Vec::with_capacity(groups);
        for res in results {
            out.push(res?);
        }
        Ok(out)
    }
}

/// Per-layer Step 5 weights beyond the shared [`crate::model::LayerW`] fields:
/// the sparse indexer (`Some` on the full-attention lanes only). The q/k norms
/// and the attention projections ride in `LayerW`'s `Gqa` variant, so nothing
/// else is architecture-specific here.
pub(crate) struct Layer {
    pub indexer: Option<CsaIndexer>,
}

impl Layer {
    pub(crate) fn load(
        st: &peregrine_core::SafeTensors,
        layer: usize,
        cfg: &Cfg,
    ) -> Result<Self, Error> {
        let s5 = cfg
            .step5
            .as_ref()
            .ok_or_else(|| invalid("missing step5 geometry"))?;
        let pre = format!("model.layers.{layer}.self_attn");
        let indexer = cfg
            .full_attn
            .get(layer)
            .copied()
            .unwrap_or(false)
            .then(|| CsaIndexer::load(st, &format!("{pre}."), s5, cfg.hidden as usize))
            .transpose()?;
        Ok(Self { indexer })
    }
}

/// The MoE forward for Step 5: sigmoid-route, compute one expert per plan,
/// scatter in plan order, then add the shared expert. Plan order and scatter
/// order are the resident shape's, so the demand (one-expert-at-a-time) and
/// resident forms accumulate bit-identically.
/// The information the Step 5 MoE forward needs beyond its input rows: the
/// resident expert set (empty in demand mode), the always-on shared expert, and
/// — in demand mode — where to read one routed expert at a time.
pub(crate) struct Step5MoeCtx<'a> {
    pub router_w: &'a [f32],
    pub router_bias: &'a [f32],
    pub experts: &'a [crate::mlp::Mlp],
    pub shared: Option<&'a crate::mlp::Mlp>,
    /// `Some((reader, layer))` reads each routed expert on demand and holds one
    /// at a time; `None` computes them from `experts`.
    pub demand: Option<(&'a peregrine_core::safetensors::TensorReader<'a>, usize)>,
}

pub(crate) fn moe_forward_step5(
    x: &[f32],
    cfg: &Cfg,
    s_n: usize,
    ctx: Step5MoeCtx<'_>,
) -> Result<Vec<f32>, Error> {
    let Step5MoeCtx {
        router_w,
        router_bias,
        experts,
        shared,
        demand,
    } = ctx;
    let d = cfg.hidden as usize;
    let e_n = cfg.n_experts as usize;
    if d == 0 || s_n == 0 || x.len() != s_n * d || !router_w.len().is_multiple_of(d) {
        return Err(invalid("invalid step5 MoE geometry"));
    }
    if demand.is_none() && experts.len() != e_n {
        return Err(invalid("step5 resident expert count disagrees with router"));
    }
    let r = route_sigmoid(x, router_w, router_bias, cfg)?;
    let mut out = vec![0.0f32; s_n * d];
    let plans = expert_plans(&r, s_n, e_n);
    match demand {
        Some((st, layer)) => {
            let mi = cfg.moe_inter as usize;
            let mut rows = Vec::new();
            for plan in &plans {
                let nr = plan.rows.len();
                let inp: &[f32] = if let &[row] = plan.rows.as_slice() {
                    &x[row * d..row * d + d]
                } else {
                    rows.clear();
                    rows.reserve(nr * d);
                    for &s in &plan.rows {
                        rows.extend_from_slice(&x[s * d..s * d + d]);
                    }
                    &rows
                };
                let e = format!("model.layers.{layer}.mlp.experts.{}.", plan.expert);
                let expert = crate::mlp::Mlp {
                    gate: crate::weight::QtWeight::load_from(
                        st,
                        &format!("{e}gate_proj.weight"),
                        mi,
                        d,
                    )?,
                    up: crate::weight::QtWeight::load_from(
                        st,
                        &format!("{e}up_proj.weight"),
                        mi,
                        d,
                    )?,
                    down: crate::weight::QtWeight::load_from(
                        st,
                        &format!("{e}down_proj.weight"),
                        d,
                        mi,
                    )?,
                    limit: cfg.swiglu_limit,
                };
                let h = expert.swiglu(inp, nr);
                for (ri, (&s, &w)) in plan.rows.iter().zip(&plan.weights).enumerate() {
                    for (o, &v) in out[s * d..s * d + d].iter_mut().zip(&h[ri * d..ri * d + d]) {
                        *o += w * v;
                    }
                }
            }
        }
        None => {
            let hs: Vec<Result<Vec<f32>, Error>> =
                peregrine_par::par_map(plans.len(), peregrine_par::PAR_MOE_MIN, |i| {
                    let plan = &plans[i];
                    let e = experts
                        .get(plan.expert)
                        .ok_or_else(|| invalid("step5 expert missing"))?;
                    let nr = plan.rows.len();
                    if let &[row] = plan.rows.as_slice() {
                        return Ok(e.swiglu(&x[row * d..row * d + d], 1));
                    }
                    let mut rows = Vec::with_capacity(nr * d);
                    for &s in &plan.rows {
                        rows.extend_from_slice(&x[s * d..s * d + d]);
                    }
                    Ok(e.swiglu(&rows, nr))
                });
            for (plan, h_res) in plans.iter().zip(hs) {
                let h = h_res?;
                for (ri, (&s, &w)) in plan.rows.iter().zip(&plan.weights).enumerate() {
                    for (o, &v) in out[s * d..s * d + d].iter_mut().zip(&h[ri * d..ri * d + d]) {
                        *o += w * v;
                    }
                }
            }
        }
    }
    if let Some(sh) = shared {
        let hs = sh.swiglu(x, s_n);
        for (o, &v) in out.iter_mut().zip(&hs) {
            *o += v;
        }
    }
    finite(&out)?;
    Ok(out)
}
/// One Step 5 attention layer over `s_n` new positions starting at `pos_base`,
/// appending to `cache`. The sliding-window lanes rotate the whole head at
/// `swa_theta` and attend the last `swa_window` positions; the sparse lanes
/// rotate `csa_rotary_dim` dims at `csa_theta` and admit only the keys the
/// indexer selects per KV group. One prefill call and token-at-a-time decode
/// produce bit-identical outputs (each row reads exactly its own admitted set).
///
/// `keys` is the layer's indexer-key cache, one projected key per position, in
/// append order — the CSA lane scores regions from it. It is appended to for
/// every position this call covers, so callers pass a per-layer buffer that
/// lives exactly as long as the sequence.
pub(crate) struct Step5Attn<'a> {
    /// The layer's gated-GQA weights.
    pub w: &'a crate::attention::GqaWeights<'a>,
    /// The sparse indexer, `Some` on the full-attention lanes only.
    pub indexer: Option<&'a CsaIndexer>,
    /// This call's rows.
    pub x: &'a [f32],
    pub s_n: usize,
    pub pos_base: usize,
    /// The layer's KV cache (mutated by the append).
    pub cache: &'a mut crate::attention::LayerKv,
    /// The layer's indexer key cache (mutated by the append).
    pub keys: &'a mut Vec<f32>,
}

pub(crate) fn step5_attention(a: Step5Attn<'_>, cfg: &Cfg, eps: f32) -> Result<Vec<f32>, Error> {
    let Step5Attn {
        w,
        indexer,
        x,
        s_n,
        pos_base,
        cache,
        keys,
    } = a;
    let s5 = cfg
        .step5
        .as_ref()
        .ok_or_else(|| invalid("missing step5 geometry"))?;
    let nh = cfg.n_heads as usize;
    let nkv = cfg.n_kv_heads as usize;
    let hd = cfg.head_dim as usize;
    let d = cfg.hidden as usize;
    if d == 0
        || s_n == 0
        || nh == 0
        || nkv == 0
        || hd == 0
        || x.len() != s_n * d
        || !nh.is_multiple_of(nkv)
    {
        return Err(invalid("invalid step5 attention geometry"));
    }
    let group = nh / nkv;
    let kdim = nkv * hd;
    if indexer.is_some() && (s5.csa_region == 0 || s5.csa_head_dim == 0 || s5.csa_groups == 0) {
        return Err(invalid("invalid CSA indexer geometry"));
    }
    finite(x)?;
    let window = s5.swa_window as usize;
    let (theta, rotary_dim) = if indexer.is_some() {
        (s5.csa_theta, s5.csa_rotary_dim as usize)
    } else {
        (s5.swa_theta, cfg.qk_rope as usize)
    };
    if rotary_dim > hd || rotary_dim % 2 != 0 {
        return Err(invalid("invalid step5 rotary geometry"));
    }
    let rope = crate::math::RopeTable::new(rotary_dim, theta);
    let half = rope.pairs();
    let mut cs_stack = [0.0f32; 128];
    let mut sn_stack = [0.0f32; 128];
    let (mut cs_heap, mut sn_heap);
    let (cos, sin): (&mut [f32], &mut [f32]) = if half <= 128 {
        (&mut cs_stack[..half], &mut sn_stack[..half])
    } else {
        cs_heap = vec![0.0f32; half];
        sn_heap = vec![0.0f32; half];
        (&mut cs_heap[..half], &mut sn_heap[..half])
    };

    // Project once: q (plus its per-head gate), k, v.
    let qg = w.wq.apply_vec(x, s_n);
    let (mut q_all, gate_all): (Vec<f32>, Option<Vec<f32>>) = if w.gated {
        let mut q = vec![0.0f32; s_n * nh * hd];
        let mut g = vec![0.0f32; s_n * nh * hd];
        for s in 0..s_n {
            for h in 0..nh {
                let blk = &qg[s * 2 * nh * hd + h * 2 * hd..s * 2 * nh * hd + (h + 1) * 2 * hd];
                q[s * nh * hd + h * hd..s * nh * hd + (h + 1) * hd].copy_from_slice(&blk[..hd]);
                g[s * nh * hd + h * hd..s * nh * hd + (h + 1) * hd].copy_from_slice(&blk[hd..]);
            }
        }
        (q, Some(g))
    } else {
        (qg, None)
    };
    let mut k_all = w.wk.apply_vec(x, s_n);
    let v_all = w.wv.apply_vec(x, s_n);

    let mut ctx_out = vec![0.0f32; s_n * nh * hd];
    let mut kbuf: Vec<f32> = Vec::new();
    let mut vbuf: Vec<f32> = Vec::new();
    let mut materialized = false;
    // Incrementally pooled & RMS-normed CSA region keys across `0..s_n` so we
    // never re-pool or re-scan all past keys on every token of a prefill chunk.
    let mut region_keys: Vec<f32> = Vec::new();
    let mut pooled_blocks = 0usize;
    let attn_scale = cfg.attn_scale;
    for s in 0..s_n {
        let pos = pos_base + s;
        if half > 0 {
            rope.fill_cos_sin(pos, cos, sin);
        }
        // Compute the indexer key BEFORE mutating `cache` so an `ix.key` error
        // never leaves `cache` one row ahead of `keys` (and likewise do not push
        // to `keys` if `cache.append` fails).
        let k_row = &mut k_all[s * kdim..s * kdim + kdim];
        for h in 0..nkv {
            let kh = &mut k_row[h * hd..h * hd + hd];
            crate::math::rmsnorm_inplace(kh, w.k_norm, eps);
            if half > 0 {
                crate::math::rope_neox_cs(kh, cos, sin);
            }
        }
        if let Some(ix) = indexer {
            let ix_k = ix.key(&x[s * d..s * d + d], eps)?;
            cache.append(pos, k_row, &v_all[s * kdim..s * kdim + kdim])?;
            keys.extend_from_slice(&ix_k);
        } else {
            cache.append(pos, k_row, &v_all[s * kdim..s * kdim + kdim])?;
        }
        // Queries: per-head norm, then this lane's rotary span.
        let q_row = &mut q_all[s * nh * hd..s * nh * hd + nh * hd];
        for h in 0..nh {
            let qh = &mut q_row[h * hd..h * hd + hd];
            crate::math::rmsnorm_inplace(qh, w.q_norm, eps);
            if half > 0 {
                crate::math::rope_neox_cs(qh, cos, sin);
            }
        }
        let tk = pos + 1;
        let ks = cache.lc_span(tk);
        let vs = cache.rc_span(tk);
        let (k_mat, v_mat): (&[f32], &[f32]) =
            match (ks.as_contiguous_f32(tk, kdim), vs.as_contiguous_f32(tk, kdim)) {
                (Some(km), Some(vm)) => (km, vm),
                _ => {
                    if !materialized {
                        kbuf.clear();
                        vbuf.clear();
                        kbuf.reserve((pos_base + s_n) * kdim);
                        vbuf.reserve((pos_base + s_n) * kdim);
                        ks.extend_f32(tk, kdim, &mut kbuf);
                        vs.extend_f32(tk, kdim, &mut vbuf);
                        materialized = true;
                    } else {
                        ks.extend_row_f32(pos, kdim, &mut kbuf);
                        vs.extend_row_f32(pos, kdim, &mut vbuf);
                    }
                    (&kbuf, &vbuf)
                }
            };
        let q_row = &q_all[s * nh * hd..s * nh * hd + nh * hd];
        let ctx_row = &mut ctx_out[s * nh * hd..s * nh * hd + nh * hd];
        if let Some(ix) = indexer {
            let ix_hd = ix.key_width_hint();
            let region = s5.csa_region as usize;
            let kv_rows = tk.min(keys.len().checked_div(ix_hd).unwrap_or(0));
            let complete = kv_rows / region;
            if complete > pooled_blocks {
                let new_blocks = complete - pooled_blocks;
                let mut pooled = vec![0.0f32; new_blocks * ix_hd];
                for bi in 0..new_blocks {
                    let b = pooled_blocks + bi;
                    let dst = &mut pooled[bi * ix_hd..(bi + 1) * ix_hd];
                    for t in (b * region)..((b + 1) * region) {
                        for (o, &v) in dst.iter_mut().zip(&keys[t * ix_hd..(t + 1) * ix_hd]) {
                            *o += v;
                        }
                    }
                    for v in dst.iter_mut() {
                        *v /= region as f32;
                    }
                }
                let normed = crate::qwen4::rms_norm(&pooled, &ix.key_norm, ix_hd, eps)?;
                region_keys.extend_from_slice(&normed);
                pooled_blocks = complete;
            }
            // Validate the incomplete current region before selection (completed
            // blocks were already checked by `qwen4::rms_norm` above) so a
            // caller-supplied non-finite key tail cannot slip into attention.
            finite(&keys[complete * region * ix_hd..kv_rows * ix_hd])?;
            // `select_from_region_keys` already returns sorted, deduplicated
            // position lists per KV group — no re-sort, no per-head clone.
            let groups = ix.select_from_region_keys(
                &x[s * d..s * d + d],
                &region_keys,
                kv_rows,
                s5,
                eps,
            )?;
            let g_len = groups.len().max(1);
            let mut scores_g: Vec<f32> = Vec::new();
            for kvh in 0..nkv {
                let vis = &groups[kvh % g_len];
                let vis_len = vis.len();
                let kv_off = kvh * hd;
                let h0 = kvh * group;
                scores_g.clear();
                scores_g.resize(group * vis_len, 0.0);
                for (i, &t) in vis.iter().enumerate() {
                    let kt = &k_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                    for g in 0..group {
                        let qh = &q_row[(h0 + g) * hd..(h0 + g + 1) * hd];
                        scores_g[g * vis_len + i] =
                            qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * attn_scale;
                    }
                }
                for g in 0..group {
                    crate::math::softmax(&mut scores_g[g * vis_len..(g + 1) * vis_len]);
                }
                for (i, &t) in vis.iter().enumerate() {
                    let vt = &v_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                    for g in 0..group {
                        let a = scores_g[g * vis_len + i];
                        let out = &mut ctx_row[(h0 + g) * hd..(h0 + g + 1) * hd];
                        for (o, &vv) in out.iter_mut().zip(vt) {
                            *o += a * vv;
                        }
                    }
                }
            }
        } else {
            // Sliding-window lane: iterate `start..tk` directly (no `Vec<usize>`
            // cloned `nh` times) with group-head GQA tiling.
            let start = tk.saturating_sub(window);
            let vis_len = tk - start;
            let mut scores_g = vec![0.0f32; group * vis_len];
            for kvh in 0..nkv {
                let kv_off = kvh * hd;
                let h0 = kvh * group;
                for t in start..tk {
                    let i = t - start;
                    let kt = &k_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                    for g in 0..group {
                        let qh = &q_row[(h0 + g) * hd..(h0 + g + 1) * hd];
                        scores_g[g * vis_len + i] =
                            qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * attn_scale;
                    }
                }
                for g in 0..group {
                    crate::math::softmax(&mut scores_g[g * vis_len..(g + 1) * vis_len]);
                }
                for t in start..tk {
                    let i = t - start;
                    let vt = &v_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                    for g in 0..group {
                        let a = scores_g[g * vis_len + i];
                        let out = &mut ctx_row[(h0 + g) * hd..(h0 + g + 1) * hd];
                        for (o, &vv) in out.iter_mut().zip(vt) {
                            *o += a * vv;
                        }
                    }
                }
            }
        }
        // Per-head output gate, applied to this head's context before o_proj.
        if let Some(g) = &gate_all {
            let gate = &g[s * nh * hd..(s + 1) * nh * hd];
            for (o, &gv) in ctx_row.iter_mut().zip(gate) {
                *o /= 1.0 + (-gv).exp();
            }
        }
    }
    let out = w.o.apply_vec(&ctx_out, s_n);
    Ok(out)
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use crate::weight::test_support::quant_i4;

    #[test]
    fn step5_attention_ix_key_error_does_not_advance_cache_ahead_of_keys() -> Result<(), Error> {
        let cfg = Cfg::from_json(&crate::testkit::tiny_step5_cfg_json())?;
        let s5 = cfg.step5.as_ref().ok_or_else(|| invalid("cfg"))?.clone();
        let d = cfg.hidden as usize;
        let nh = cfg.n_heads as usize;
        let nkv = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let ix_hd = s5.csa_head_dim as usize;
        let q_out = if cfg.attn_gate { 2 * nh * hd } else { nh * hd };
        let wq = quant_i4(&vec![0.01f32; q_out * d], q_out, d);
        let wk = quant_i4(&vec![0.01f32; nkv * hd * d], nkv * hd, d);
        let wv = quant_i4(&vec![0.01f32; nkv * hd * d], nkv * hd, d);
        let wo = quant_i4(&vec![0.01f32; d * nh * hd], d, nh * hd);
        let q_norm = vec![1.0f32; hd];
        let k_norm = vec![1.0f32; hd];
        let w = crate::attention::GqaWeights {
            wq: &wq,
            wk: &wk,
            wv: &wv,
            o: &wo,
            q_norm: &q_norm,
            k_norm: &k_norm,
            gated: cfg.attn_gate,
        };
        // Craft an indexer whose `key_proj` overflows to infinity on finite `x`
        // so `step5_attention`'s input `finite(x)?` passes while `ix.key()` fails.
        let ix = CsaIndexer {
            hidden: d,
            key_proj: crate::qwen4::Matrix::new(ix_hd, d, vec![1e38f32; ix_hd * d])?,
            key_norm: vec![1.0f32; ix_hd],
            query_proj: crate::qwen4::Matrix::new(
                s5.csa_groups as usize * s5.csa_query_heads as usize * ix_hd,
                d,
                vec![0.0f32; s5.csa_groups as usize * s5.csa_query_heads as usize * ix_hd * d],
            )?,
            query_norm: vec![1.0f32; ix_hd],
        };
        let x = vec![10.0f32; d];
        let mut cache = crate::attention::LayerKv::new(cfg.kv_row_a() as usize, cfg.kv_row_b() as usize);
        let mut keys = Vec::new();
        let res = step5_attention(
            Step5Attn {
                w: &w,
                indexer: Some(&ix),
                x: &x,
                s_n: 1,
                pos_base: 0,
                cache: &mut cache,
                keys: &mut keys,
            },
            &cfg,
            cfg.eps,
        );
        assert!(res.is_err(), "overflowing ix.key must fail");
        assert_eq!(cache.len(), 0, "cache must not advance past failed ix.key");
        assert!(keys.is_empty(), "keys must remain empty on failed ix.key");
        Ok(())
    }

    #[test]
    fn step5_select_from_region_keys_matches_select() -> Result<(), Error> {
        let cfg = Cfg::from_json(&crate::testkit::tiny_step5_cfg_json())?;
        let s5 = cfg.step5.as_ref().ok_or_else(|| invalid("cfg"))?.clone();
        let d = cfg.hidden as usize;
        let hd = s5.csa_head_dim as usize;
        let region = s5.csa_region as usize;
        let rows = region * 3 + 1;
        let keys: Vec<f32> = (0..rows * hd).map(|i| (i as f32 * 0.03).sin()).collect();
        let key_norm = vec![1.0f32; hd];
        let ix = CsaIndexer {
            hidden: d,
            key_proj: crate::qwen4::Matrix::new(hd, d, vec![0.02f32; hd * d])?,
            key_norm: key_norm.clone(),
            query_proj: crate::qwen4::Matrix::new(
                s5.csa_groups as usize * s5.csa_query_heads as usize * hd,
                d,
                (0..s5.csa_groups as usize * s5.csa_query_heads as usize * hd * d)
                    .map(|i| (i as f32 * 0.07).cos())
                    .collect(),
            )?,
            query_norm: vec![1.0f32; hd],
        };
        let hidden: Vec<f32> = (0..d).map(|i| (i as f32 * 0.11).sin()).collect();
        let want = ix.select(&hidden, &keys, rows, &s5, cfg.eps)?;
        let complete = rows / region;
        let mut pooled = vec![0.0f32; complete * hd];
        for b in 0..complete {
            for t in (b * region)..((b + 1) * region) {
                for (o, &v) in pooled[b * hd..(b + 1) * hd]
                    .iter_mut()
                    .zip(&keys[t * hd..(t + 1) * hd])
                {
                    *o += v;
                }
            }
            for v in pooled[b * hd..(b + 1) * hd].iter_mut() {
                *v /= region as f32;
            }
        }
        let rk = crate::qwen4::rms_norm(&pooled, &key_norm, hd, cfg.eps)?;
        let got = ix.select_from_region_keys(&hidden, &rk, rows, &s5, cfg.eps)?;
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn step5_attention_rejects_nonfinite_incomplete_current_region_key() -> Result<(), Error> {
        let cfg = Cfg::from_json(&crate::testkit::tiny_step5_cfg_json())?;
        let s5 = cfg.step5.as_ref().ok_or_else(|| invalid("cfg"))?.clone();
        let d = cfg.hidden as usize;
        let nh = cfg.n_heads as usize;
        let nkv = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let ix_hd = s5.csa_head_dim as usize;
        let q_out = if cfg.attn_gate { 2 * nh * hd } else { nh * hd };
        let wq = quant_i4(&vec![0.01f32; q_out * d], q_out, d);
        let wk = quant_i4(&vec![0.01f32; nkv * hd * d], nkv * hd, d);
        let wv = quant_i4(&vec![0.01f32; nkv * hd * d], nkv * hd, d);
        let wo = quant_i4(&vec![0.01f32; d * nh * hd], d, nh * hd);
        let q_norm = vec![1.0f32; hd];
        let k_norm = vec![1.0f32; hd];
        let w = crate::attention::GqaWeights {
            wq: &wq,
            wk: &wk,
            wv: &wv,
            o: &wo,
            q_norm: &q_norm,
            k_norm: &k_norm,
            gated: cfg.attn_gate,
        };
        let ix = CsaIndexer {
            hidden: d,
            key_proj: crate::qwen4::Matrix::new(ix_hd, d, vec![0.02f32; ix_hd * d])?,
            key_norm: vec![1.0f32; ix_hd],
            query_proj: crate::qwen4::Matrix::new(
                s5.csa_groups as usize * s5.csa_query_heads as usize * ix_hd,
                d,
                vec![0.01f32; s5.csa_groups as usize * s5.csa_query_heads as usize * ix_hd * d],
            )?,
            query_norm: vec![1.0f32; ix_hd],
        };
        let region = s5.csa_region as usize;
        let mut cache =
            crate::attention::LayerKv::new(cfg.kv_row_a() as usize, cfg.kv_row_b() as usize);
        let x0 = vec![0.1f32; d];
        let mut keys = Vec::new();
        for p in 0..region {
            step5_attention(
                Step5Attn {
                    w: &w,
                    indexer: Some(&ix),
                    x: &x0,
                    s_n: 1,
                    pos_base: p,
                    cache: &mut cache,
                    keys: &mut keys,
                },
                &cfg,
                cfg.eps,
            )?;
        }
        // Seed one non-finite row in the incomplete current region (just past
        // a completed block boundary).
        keys.extend(std::iter::repeat_n(f32::NAN, ix_hd));
        let res = step5_attention(
            Step5Attn {
                w: &w,
                indexer: Some(&ix),
                x: &x0,
                s_n: 1,
                pos_base: region,
                cache: &mut cache,
                keys: &mut keys,
            },
            &cfg,
            cfg.eps,
        );
        assert!(res.is_err(), "non-finite incomplete region key must error");
        Ok(())
    }
}
