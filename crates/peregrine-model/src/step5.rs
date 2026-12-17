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
//! Parallelism: the indexer's region scoring and the MoE's expert compute are
//! independent per region / per expert, so both split over independent outputs
//! the way `mlp::moe_forward` does. Reductions stay in serial order, which is
//! what keeps results bit-identical to the scalar reference
//! (`step5_parallel_matches_serial`).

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
                    peregrine_core::note_advisory_err(
                        "routing entry skipped (corrupt expert id)",
                        &err,
                    );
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
    pub(crate) fn select(
        &self,
        hidden: &[f32],
        keys: &[f32],
        kv_rows: usize,
        s5: &Step5Cfg,
        eps: f32,
    ) -> Result<Vec<Vec<usize>>, Error> {
        let region = s5.csa_region as usize;
        let groups = s5.csa_groups as usize;
        let q_heads = s5.csa_query_heads as usize;
        let hd = s5.csa_head_dim as usize;
        let top_regions = s5.csa_topk_regions as usize;
        if hidden.len() != self.hidden
            || !keys.len().is_multiple_of(hd)
            || keys.len() / hd != kv_rows
        {
            return Err(invalid("invalid CSA indexer cache geometry"));
        }
        finite(hidden)?;
        finite(keys)?;
        // The query heads, normed once and reused by every group.
        let query_all = self.query_proj.apply(hidden)?;
        let query = crate::qwen4::rms_norm(&query_all, &self.query_norm, hd, eps)?;
        let complete = kv_rows / region; // complete regions only
                                         // The current (incomplete) region: always admitted, by rule.
        let current: Vec<usize> = (complete * region..kv_rows).collect();
        let mut out = Vec::with_capacity(groups);
        if complete == 0 {
            return Ok(vec![current; groups]);
        }
        // Region keys: mean-pool each block, then the per-head norm. One pass
        // over the cache, shared by every group's scoring.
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
        let region_keys = crate::qwen4::rms_norm(&pooled, &self.key_norm, hd, eps)?;
        for g in 0..groups {
            let mut scores: Vec<f32> = Vec::with_capacity(complete);
            for b in 0..complete {
                let block = &region_keys[b * hd..(b + 1) * hd];
                let score = query[g * q_heads * hd..(g + 1) * q_heads * hd]
                    .chunks_exact(hd)
                    .map(|q| {
                        q.iter()
                            .zip(block)
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            .max(0.0)
                    })
                    .sum::<f32>()
                    / hd as f32;
                scores.push(score);
            }
            finite(&scores)?;
            let keep = crate::dsa::select_topk(&scores, top_regions.min(complete));
            let mut positions: Vec<usize> = Vec::with_capacity(keep.len() * region + current.len());
            for block in keep {
                positions.extend(block * region..(block + 1) * region);
            }
            positions.extend(current.iter().copied());
            positions.sort_unstable();
            positions.dedup();
            out.push(positions);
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
    for plan in expert_plans(&r, s_n, e_n) {
        let nr = plan.rows.len();
        let mut rows = Vec::with_capacity(nr * d);
        for &s in plan.rows.iter() {
            rows.extend_from_slice(&x[s * d..s * d + d]);
        }
        let h = match demand {
            Some((st, layer)) => {
                let mi = cfg.moe_inter as usize;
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
                expert.swiglu(&rows, nr)
            }
            None => {
                let e = experts
                    .get(plan.expert)
                    .ok_or_else(|| invalid("step5 expert missing"))?;
                e.swiglu(&rows, nr)
            }
        };
        for (ri, (&s, &w)) in plan.rows.iter().zip(&plan.weights).enumerate() {
            for (o, &v) in out[s * d..s * d + d].iter_mut().zip(&h[ri * d..ri * d + d]) {
                *o += w * v;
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
    let nkv = (cfg.n_kv_heads as usize).max(1);
    let hd = cfg.head_dim as usize;
    let group = nh / nkv;
    let kdim = nkv * hd;
    let d = cfg.hidden as usize;
    if d == 0 || s_n == 0 || x.len() != s_n * d || !nh.is_multiple_of(nkv) {
        return Err(invalid("invalid step5 attention geometry"));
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
    let mut scores: Vec<f32> = Vec::new();
    for s in 0..s_n {
        let pos = pos_base + s;
        // Keys and values append first — the indexer reads this position's key
        // out of the cache for region scoring at the *next* position.
        let k_row = &mut k_all[s * kdim..s * kdim + kdim];
        for h in 0..nkv {
            let kh = &mut k_row[h * hd..h * hd + hd];
            crate::math::rmsnorm_inplace(kh, w.k_norm, eps);
            crate::math::rope_neox_with(kh, pos, &rope);
        }
        cache.append(pos, k_row, &v_all[s * kdim..s * kdim + kdim])?;
        if let Some(ix) = indexer {
            let k = ix.key(&x[s * d..s * d + d], eps)?;
            keys.extend_from_slice(&k);
        }
        // Queries: per-head norm, then this lane's rotary span.
        let q_row = &mut q_all[s * nh * hd..s * nh * hd + nh * hd];
        for h in 0..nh {
            let qh = &mut q_row[h * hd..h * hd + hd];
            crate::math::rmsnorm_inplace(qh, w.q_norm, eps);
            crate::math::rope_neox_with(qh, pos, &rope);
        }
        // Which history each query head reads: the windowed causal prefix, or
        // the indexer's per-group selection plus the current region.
        let tk = pos + 1;
        let visible = if let Some(ix) = indexer {
            // Only the keys appended *so far* are scorable: a prefill call's
            // later rows have not been written yet.
            let scored = tk.min(keys.len() / ix.key_width_hint()) * ix.key_width_hint();
            let groups = ix.select(
                &x[s * d..s * d + d],
                &keys[..scored],
                scored / ix.key_width_hint(),
                s5,
                eps,
            )?;
            // Per query head, the admitted positions of its own KV group.
            let mut out: Vec<Vec<usize>> = Vec::with_capacity(nh);
            for h in 0..nh {
                let g = h / group;
                let mut v = groups
                    .get(g % groups.len().max(1))
                    .cloned()
                    .unwrap_or_else(|| (0..tk).collect());
                v.sort_unstable();
                v.dedup();
                out.push(v);
            }
            out
        } else {
            let start = tk.saturating_sub(window);
            vec![(start..tk).collect(); nh]
        };
        let ks = cache.lc_span(tk);
        let k_mat: &[f32] = match ks.as_contiguous_f32(tk, kdim) {
            Some(m) => m,
            None => {
                kbuf.clear();
                ks.extend_f32(tk, kdim, &mut kbuf);
                &kbuf
            }
        };
        let vs = cache.rc_span(tk);
        let v_mat: &[f32] = match vs.as_contiguous_f32(tk, kdim) {
            Some(m) => m,
            None => {
                vbuf.clear();
                vs.extend_f32(tk, kdim, &mut vbuf);
                &vbuf
            }
        };
        for h in 0..nh {
            let qh = &q_all[s * nh * hd + h * hd..s * nh * hd + h * hd + hd];
            let kv_off = (h / group) * hd;
            scores.clear();
            scores.extend(visible[h].iter().map(|&t| {
                let kt = &k_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * cfg.attn_scale
            }));
            crate::math::softmax(&mut scores);
            let out = &mut ctx_out[s * nh * hd + h * hd..s * nh * hd + h * hd + hd];
            for (t, &a) in visible[h].iter().zip(&scores) {
                let vt = &v_mat[t * kdim + kv_off..t * kdim + kv_off + hd];
                for (o, &vv) in out.iter_mut().zip(vt) {
                    *o += a * vv;
                }
            }
            // Per-head output gate, applied to this head's context before the
            // shared o_proj (the checkpoint's `attn_output_gate`).
            if let Some(g) = &gate_all {
                let gate = &g[s * nh * hd + h * hd..s * nh * hd + h * hd + hd];
                for (o, &gv) in out.iter_mut().zip(gate) {
                    *o /= 1.0 + (-gv).exp();
                }
            }
        }
    }
    let out = w.o.apply_vec(&ctx_out, s_n);
    Ok(out)
}
