//! MLP compute: the SwiGLU block shared by the dense layers, the shared expert,
//! and every routed expert, plus the full MoE forward (route → gather → expert
//! SwiGLU → weighted scatter → shared expert). Ports `dense_mlp` (`c/glm.c:3201`)
//! and the MoE compute of `moe()` (Phase A–E), minus the streaming/tiering
//! (M2), CACHE_ROUTE, and EXPERT_BUDGET opt-ins.

use crate::math::silu_mul_rows;
use crate::router::{batch_union, route, Routed, RouterCfg};
use crate::weight::QtWeight;
use peregrine_core::safetensors::TensorReader;
use peregrine_core::Error;

/// One expert (or the shared expert / a dense layer's MLP): gate, up, down.
pub struct Mlp {
    pub gate: QtWeight,
    pub up: QtWeight,
    pub down: QtWeight,
    /// Glm5Next SwiGLU clamp (`Cfg::swiglu_limit`): gate pre-activations are
    /// clamped to `<= limit`, up to `[-limit, limit]`, before the SiLU⊙up.
    /// `0.0` = no clamp — bit-identical to the historical path on every other
    /// architecture.
    pub limit: f32,
}

impl Mlp {
    pub(crate) fn load(
        st: &TensorReader<'_>,
        prefix: &str,
        hidden: usize,
        inter: usize,
    ) -> Result<Self, Error> {
        Ok(Self {
            gate: QtWeight::load_from(st, &format!("{prefix}gate_proj.weight"), inter, hidden)?,
            up: QtWeight::load_from(st, &format!("{prefix}up_proj.weight"), inter, hidden)?,
            down: QtWeight::load_from(st, &format!("{prefix}down_proj.weight"), hidden, inter)?,
            limit: 0.0,
        })
    }

    /// SwiGLU: `down( silu(clamp(gate·x)) ⊙ clamp(up·x) )`. Input
    /// `x[s_n, gate.i]`, output `[s_n, down.o]`. The clamp is Glm5Next's
    /// `swiglu_limit` and is skipped entirely at `limit == 0` — every other
    /// architecture takes the unclamped path bit-identically.
    pub fn swiglu(&self, x: &[f32], s_n: usize) -> Vec<f32> {
        // Gate and up are independent projections of the same input: run them
        // concurrently on the pool (index-ordered, each half deterministic, so
        // the pair is bit-identical to the serial gate-then-up). Decode ran at
        // ~190% of 1200% CPU with the serial shape; the two halves are the
        // cheapest available parallelism on that path.
        let mut parts = peregrine_par::par_map(2, 2, |i| {
            if i == 0 {
                self.gate.apply_vec(x, s_n)
            } else {
                self.up.apply_vec(x, s_n)
            }
        });
        // `par_map` returns one value per index (0 = gate, 1 = up), popped last
        // first, so this yields `(up, gate)`. A short result is a pool defect
        // rather than an input condition; recomputing both halves in serial
        // order is the correct fallback either way — same output, and no panic
        // and no silent zero matrix.
        let (mut u, mut g) = match (parts.pop(), parts.pop()) {
            (Some(u), Some(g)) => (u, g),
            _ => (self.up.apply_vec(x, s_n), self.gate.apply_vec(x, s_n)),
        };
        if self.limit > 0.0 {
            let lim = self.limit;
            for v in g.iter_mut() {
                *v = v.min(lim); // gate: upper clamp only (HF reference)
            }
            for v in u.iter_mut() {
                *v = v.clamp(-lim, lim);
            }
        }
        let width = self.gate.o;
        silu_mul_rows(&mut g, &u, s_n, width);
        self.down.apply_vec(&g, s_n)
    }
}

/// The per-layer MoE configuration: batch shape plus the routing knobs. One
/// value instead of five positional parameters, so a call site cannot silently
/// transpose `hidden` and `k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeCfg {
    pub s_n: usize,
    pub hidden: usize,
    pub k: usize,
    pub norm_topk: bool,
    pub routed_scale: f32,
}

/// Full MoE layer forward. `x[s_n, hidden]` → `out[s_n, hidden]`.
///
/// Each unique routed expert is computed once over the positions that route to
/// it (the batch-union invariant), its output scattered back weighted by the
/// gate weight; the shared expert (if any) is added to every position.
pub fn moe_forward(
    x: &[f32],
    router_w: &[f32],
    router_bias: &[f32],
    experts: &[Mlp],
    shared: Option<&Mlp>,
    cfg: MoeCfg,
) -> Vec<f32> {
    // Token-equivalence memoization (`statefp`), resident path only and
    // off by default: when no memo config is in force this branch is not
    // taken and the code below is the historical path, bit for bit.
    if let Some(memo_cfg) = crate::statefp::active_memo_config() {
        return moe_forward_memoized(x, router_w, router_bias, experts, shared, cfg, memo_cfg);
    }
    let MoeCfg {
        s_n,
        hidden,
        k,
        norm_topk,
        routed_scale,
    } = cfg;
    let e_n = experts.len();
    let mut r = route(
        x,
        router_w,
        router_bias,
        RouterCfg {
            s_n,
            d_n: hidden,
            e_n,
            k,
            norm_topk,
            routed_scale,
            min_share: crate::router::route_min_share(),
        },
    );
    crate::router::apply_route_topp(
        &mut r,
        s_n,
        crate::router::route_topp(),
        norm_topk,
        routed_scale,
    );
    crate::router::apply_expert_budget(
        &mut r,
        s_n,
        crate::router::expert_budget(),
        norm_topk,
        routed_scale,
    );
    let mut out = vec![0f32; s_n * hidden];
    let plans = expert_plans(&r, s_n, e_n);
    let hs: Vec<Vec<f32>> = peregrine_par::par_map(plans.len(), peregrine_par::PAR_MOE_MIN, |i| {
        let plan = &plans[i];
        let mut rows = Vec::with_capacity(plan.rows.len() * hidden);
        plan.gather(x, hidden, &mut rows);
        experts[plan.expert].swiglu(&rows, plan.rows.len())
    });
    for (plan, h) in plans.iter().zip(&hs) {
        plan.scatter(&mut out, h, hidden);
    }
    add_shared(&mut out, shared, x, s_n);
    out
}

/// Identity digest of one expert's full computation: packed weights,
/// scales and SwiGLU clamp. See [`crate::statefp::MemoKey`] for why this
/// stands in for `(layer, expert)` at this seam.
fn expert_weight_digest(m: &Mlp) -> u64 {
    crate::statefp::weight_digest(m.limit.to_bits(), &[m.gate.raw(), m.up.raw(), m.down.raw()])
}

/// `moe_forward` with the statefp memo active. Routing, plans and the
/// weighted scatter are identical to [`moe_forward`]; only the per-expert
/// row compute differs: a row whose `(fingerprint, expert, weight
/// digest)` is cached reuses the stored output row, misses are computed
/// exactly as usual (on the pool, per plan) and then stored.
///
/// Non-finite rows are never served from or written to the cache — they
/// are computed fresh and counted as bypasses — and a computed
/// non-finite output row is likewise never stored. The fingerprinted
/// identity is the input row only: `swiglu` is row-independent and the
/// gate weight multiplies the output in the scatter, outside the expert
/// computation, so neither position nor gate share belongs in the key.
fn moe_forward_memoized(
    x: &[f32],
    router_w: &[f32],
    router_bias: &[f32],
    experts: &[Mlp],
    shared: Option<&Mlp>,
    cfg: MoeCfg,
    memo_cfg: crate::statefp::MemoConfig,
) -> Vec<f32> {
    let MoeCfg {
        s_n,
        hidden,
        k,
        norm_topk,
        routed_scale,
    } = cfg;
    let e_n = experts.len();
    let mut r = route(
        x,
        router_w,
        router_bias,
        RouterCfg {
            s_n,
            d_n: hidden,
            e_n,
            k,
            norm_topk,
            routed_scale,
            min_share: crate::router::route_min_share(),
        },
    );
    crate::router::apply_route_topp(
        &mut r,
        s_n,
        crate::router::route_topp(),
        norm_topk,
        routed_scale,
    );
    crate::router::apply_expert_budget(
        &mut r,
        s_n,
        crate::router::expert_budget(),
        norm_topk,
        routed_scale,
    );
    let mut out = vec![0f32; s_n * hidden];
    let plans = expert_plans(&r, s_n, e_n);

    struct PlanWork {
        gathered: Vec<f32>,
        outputs: Vec<f32>,
        misses: Vec<usize>,
    }

    // Phase 1 (serial, on this thread — the memo is thread-local):
    // gather each plan's rows and serve what the cache holds.
    let mut works: Vec<PlanWork> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let mut gathered = Vec::with_capacity(plan.rows.len() * hidden);
        plan.gather(x, hidden, &mut gathered);
        let digest = expert_weight_digest(&experts[plan.expert]);
        let mut outputs = vec![0f32; plan.rows.len() * hidden];
        let mut misses: Vec<usize> = Vec::new();
        for (ri, row) in gathered.chunks_exact(hidden).enumerate() {
            if !crate::statefp::row_is_finite(row) {
                crate::statefp::memo_note_nonfinite(memo_cfg);
                misses.push(ri);
                continue;
            }
            let Some(fp) = crate::statefp::fingerprint(row, memo_cfg.band) else {
                misses.push(ri);
                continue;
            };
            let key = crate::statefp::MemoKey {
                state: fp,
                expert: plan.expert as u32,
                weight_digest: digest,
            };
            match crate::statefp::memo_lookup(memo_cfg, &key) {
                Some(hit) => outputs[ri * hidden..(ri + 1) * hidden].copy_from_slice(&hit),
                None => misses.push(ri),
            }
        }
        works.push(PlanWork {
            gathered,
            outputs,
            misses,
        });
    }

    // Phase 2: compute the miss sub-blocks, one per plan, on the pool —
    // the same per-plan parallelism as the unmemoized path.
    let miss_outputs: Vec<Vec<f32>> =
        peregrine_par::par_map(works.len(), peregrine_par::PAR_MOE_MIN, |i| {
            let work = &works[i];
            if work.misses.is_empty() {
                return Vec::new();
            }
            let mut sub = Vec::with_capacity(work.misses.len() * hidden);
            for &ri in &work.misses {
                sub.extend_from_slice(&work.gathered[ri * hidden..(ri + 1) * hidden]);
            }
            experts[plans[i].expert].swiglu(&sub, work.misses.len())
        });

    // Phase 3 (serial): place miss outputs and store the finite ones.
    for (wi, work) in works.iter_mut().enumerate() {
        let miss_out = &miss_outputs[wi];
        let digest = expert_weight_digest(&experts[plans[wi].expert]);
        for (slot, &ri) in work.misses.iter().enumerate() {
            let src = &miss_out[slot * hidden..(slot + 1) * hidden];
            work.outputs[ri * hidden..(ri + 1) * hidden].copy_from_slice(src);
            let input_row = &work.gathered[ri * hidden..(ri + 1) * hidden];
            if crate::statefp::row_is_finite(input_row) && crate::statefp::row_is_finite(src) {
                if let Some(fp) = crate::statefp::fingerprint(input_row, memo_cfg.band) {
                    let key = crate::statefp::MemoKey {
                        state: fp,
                        expert: plans[wi].expert as u32,
                        weight_digest: digest,
                    };
                    crate::statefp::memo_insert(memo_cfg, key, src.to_vec());
                }
            } else if !crate::statefp::row_is_finite(input_row) {
                // Already counted as a bypass in phase 1.
            } else {
                crate::statefp::memo_note_nonfinite(memo_cfg);
            }
        }
    }

    for (plan, work) in plans.iter().zip(&works) {
        plan.scatter(&mut out, &work.outputs, hidden);
    }
    add_shared(&mut out, shared, x, s_n);
    out
}

pub(crate) fn moe_forward_demand(
    r: &Routed,
    x: &[f32],
    shared: Option<&Mlp>,
    cfg: MoeCfg,
    n_experts: usize,
    mut load: impl FnMut(usize) -> Result<Mlp, Error>,
) -> Result<Vec<f32>, Error> {
    let MoeCfg { s_n, hidden, .. } = cfg;
    let mut out = vec![0.0; s_n * hidden];
    let mut rows = Vec::new();
    for plan in expert_plans(r, s_n, n_experts) {
        plan.gather(x, hidden, &mut rows);
        let output = load(plan.expert)?.swiglu(&rows, plan.rows.len());
        plan.scatter(&mut out, &output, hidden);
    }
    add_shared(&mut out, shared, x, s_n);
    Ok(out)
}

struct ExpertPlan {
    expert: usize,
    rows: Vec<usize>,
    weights: Vec<f32>,
}

impl ExpertPlan {
    fn gather(&self, input: &[f32], hidden: usize, rows: &mut Vec<f32>) {
        rows.clear();
        for &row in &self.rows {
            rows.extend_from_slice(&input[row * hidden..(row + 1) * hidden]);
        }
    }

    fn scatter(&self, out: &mut [f32], values: &[f32], hidden: usize) {
        for ((&row, &weight), src) in self
            .rows
            .iter()
            .zip(&self.weights)
            .zip(values.chunks_exact(hidden))
        {
            let dst = &mut out[row * hidden..(row + 1) * hidden];
            for (o, &value) in dst.iter_mut().zip(src) {
                *o += weight * value;
            }
        }
    }
}

fn expert_plans(r: &Routed, s_n: usize, e_n: usize) -> Vec<ExpertPlan> {
    // One pass over the routing table buckets every expert's rows; the previous
    // shape rescanned the whole table once per unique expert
    // (O(|union| × S × K) — millions of comparisons per sparse layer on a long
    // prefill) to recover information a single sweep already has.
    //
    // Emission stays in `batch_union` order and rows stay in ascending `s` with
    // the first matching `kk` per position, so the scatter order — and therefore
    // the f32 accumulation order — is bit-identical to the rescan version.
    let union = batch_union(r, s_n);
    let mut slot_of: Vec<Option<usize>> = vec![None; e_n];
    let mut plans = Vec::with_capacity(union.len());
    for &e in union.iter() {
        if let Some(slot) = usize::try_from(e).ok().filter(|&e| e < e_n) {
            if slot_of[slot].is_none() {
                slot_of[slot] = Some(plans.len());
                plans.push(ExpertPlan {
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
            // one row per position per expert — mirrors the original `break`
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

fn add_shared(out: &mut [f32], shared: Option<&Mlp>, x: &[f32], s_n: usize) {
    if let Some(sh) = shared {
        for (o, value) in out.iter_mut().zip(sh.swiglu(x, s_n)) {
            *o += value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::siluf;
    use crate::weight::test_support::quant_i4;
    use peregrine_kernels::matmul_f32;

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

    // Full-f32 reference SwiGLU using dequantized weights.
    fn swiglu_ref(m: &Mlp, x: &[f32], s_n: usize, hidden: usize, inter: usize) -> Vec<f32> {
        let mut g = vec![0f32; s_n * inter];
        let mut u = vec![0f32; s_n * inter];
        matmul_f32(&mut g, x, &m.gate.dequant(), s_n, hidden, inter);
        matmul_f32(&mut u, x, &m.up.dequant(), s_n, hidden, inter);
        for z in 0..s_n * inter {
            g[z] = siluf(g[z]) * u[z];
        }
        let mut h = vec![0f32; s_n * hidden];
        matmul_f32(&mut h, &g, &m.down.dequant(), s_n, inter, hidden);
        h
    }

    fn make_mlp(rng: &mut Lcg, hidden: usize, inter: usize) -> Mlp {
        let gate: Vec<f32> = (0..inter * hidden).map(|_| rng.f()).collect();
        let up: Vec<f32> = (0..inter * hidden).map(|_| rng.f()).collect();
        let down: Vec<f32> = (0..hidden * inter).map(|_| rng.f()).collect();
        Mlp {
            gate: quant_i4(&gate, inter, hidden),
            up: quant_i4(&up, inter, hidden),
            down: quant_i4(&down, hidden, inter),
            limit: 0.0,
        }
    }

    #[test]
    fn moe_forward_tracks_f32_reference() {
        let (hidden, inter, e_n, k, s_n) = (16usize, 8usize, 4usize, 2usize, 3usize);
        let mut rng = Lcg(0xdead_beef);

        let x: Vec<f32> = (0..s_n * hidden).map(|_| rng.f()).collect();
        let router_w: Vec<f32> = (0..e_n * hidden).map(|_| rng.f()).collect();
        let router_bias: Vec<f32> = (0..e_n).map(|_| rng.f() * 0.1).collect();
        let experts: Vec<Mlp> = (0..e_n)
            .map(|_| make_mlp(&mut rng, hidden, inter))
            .collect();
        let shared = make_mlp(&mut rng, hidden, inter);

        let out = moe_forward(
            &x,
            &router_w,
            &router_bias,
            &experts,
            Some(&shared),
            MoeCfg {
                s_n,
                hidden,
                k,
                norm_topk: true,
                routed_scale: 2.5,
            },
        );

        // Reference: identical routing (f32 router), f32 expert compute.
        let r = route(
            &x,
            &router_w,
            &router_bias,
            RouterCfg {
                s_n,
                d_n: hidden,
                e_n,
                k,
                norm_topk: true,
                routed_scale: 2.5,
                min_share: 0.0,
            },
        );
        let mut refout = vec![0f32; s_n * hidden];
        for s in 0..s_n {
            for kk in 0..k {
                let e = r.idx[s * k + kk] as usize;
                let wgt = r.w[s * k + kk];
                let h = swiglu_ref(
                    &experts[e],
                    &x[s * hidden..s * hidden + hidden],
                    1,
                    hidden,
                    inter,
                );
                for d in 0..hidden {
                    refout[s * hidden + d] += wgt * h[d];
                }
            }
        }
        let hs = swiglu_ref(&shared, &x, s_n, hidden, inter);
        for z in 0..s_n * hidden {
            refout[z] += hs[z];
        }

        for z in 0..s_n * hidden {
            let tol = 0.05 * (inter + hidden) as f32;
            assert!(
                (out[z] - refout[z]).abs() < tol,
                "z={z} out={} ref={}",
                out[z],
                refout[z]
            );
        }
    }

    #[test]
    fn moe_forward_parallel_matches_serial() {
        // moe_forward now computes experts on the pool and scatters serially; it must
        // be bit-identical to a hand-serial gather→swiglu→scatter in batch-union order.
        let (hidden, inter, e_n, k, s_n) = (16usize, 8usize, 6usize, 2usize, 9usize);
        let mut rng = Lcg(0x9a1e);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| rng.f()).collect();
        let router_w: Vec<f32> = (0..e_n * hidden).map(|_| rng.f()).collect();
        let router_bias: Vec<f32> = (0..e_n).map(|_| rng.f() * 0.1).collect();
        let experts: Vec<Mlp> = (0..e_n)
            .map(|_| make_mlp(&mut rng, hidden, inter))
            .collect();
        let shared = make_mlp(&mut rng, hidden, inter);

        let par = moe_forward(
            &x,
            &router_w,
            &router_bias,
            &experts,
            Some(&shared),
            MoeCfg {
                s_n,
                hidden,
                k,
                norm_topk: true,
                routed_scale: 2.5,
            },
        );

        // serial oracle: gather → swiglu → scatter, in batch-union order
        let r = route(
            &x,
            &router_w,
            &router_bias,
            RouterCfg {
                s_n,
                d_n: hidden,
                e_n,
                k,
                norm_topk: true,
                routed_scale: 2.5,
                min_share: 0.0,
            },
        );
        let mut ser = vec![0f32; s_n * hidden];
        for &e in batch_union(&r, s_n).iter() {
            let e = e as usize;
            let (mut rows, mut rw): (Vec<usize>, Vec<f32>) = (Vec::new(), Vec::new());
            for s in 0..s_n {
                for kk in 0..r.keff[s] as usize {
                    if r.idx[s * r.k + kk] as usize == e {
                        rows.push(s);
                        rw.push(r.w[s * r.k + kk]);
                        break;
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let nr = rows.len();
            let mut xg = vec![0f32; nr * hidden];
            for (ri, &s) in rows.iter().enumerate() {
                xg[ri * hidden..ri * hidden + hidden]
                    .copy_from_slice(&x[s * hidden..s * hidden + hidden]);
            }
            let h = experts[e].swiglu(&xg, nr);
            for (ri, (&s, &wgt)) in rows.iter().zip(&rw).enumerate() {
                for d in 0..hidden {
                    ser[s * hidden + d] += wgt * h[ri * hidden + d];
                }
            }
        }
        let sh = shared.swiglu(&x, s_n);
        for z in 0..s_n * hidden {
            ser[z] += sh[z];
        }

        assert!(
            par.iter()
                .zip(&ser)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "moe_forward must be bit-identical parallel vs serial"
        );
    }

    fn memo_cfg(band: f32) -> crate::statefp::MemoConfig {
        crate::statefp::MemoConfig::new(band, 1 << 20, 10_000)
            .unwrap_or(crate::statefp::MemoConfig::defaults())
    }

    fn memo_stats_or_default() -> crate::statefp::MemoStats {
        crate::statefp::memo_stats().unwrap_or(crate::statefp::MemoStats {
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
            bypass_nonfinite: 0,
            refused_oversize: 0,
            entries: 0,
            bytes: 0,
        })
    }

    /// Force-off and on runs over duplicate rows: identical inputs are an
    /// exact-hit case, so the memoized output must be bit-identical to
    /// the unmemoized one — and the counters must prove the second run
    /// actually hit, not merely agree by never reusing anything.
    #[test]
    fn statefp_memo_reuses_exact_rows_bit_identically_and_counts_hits() {
        use crate::statefp;
        statefp::memo_clear();
        let (hidden, inter, e_n, k) = (16usize, 8usize, 4usize, 2usize);
        let mut rng = Lcg(0x77aa);
        // Rows repeat in pairs: a, b, a, b routed identically.
        let a: Vec<f32> = (0..hidden).map(|_| rng.f()).collect();
        let b: Vec<f32> = (0..hidden).map(|_| rng.f()).collect();
        let x: Vec<f32> = [a.clone(), b.clone(), a, b].concat();
        let s_n = 4;
        let router_w: Vec<f32> = (0..e_n * hidden).map(|_| rng.f()).collect();
        let router_bias: Vec<f32> = (0..e_n).map(|_| rng.f() * 0.1).collect();
        let experts: Vec<Mlp> = (0..e_n)
            .map(|_| make_mlp(&mut rng, hidden, inter))
            .collect();
        let cfg = MoeCfg {
            s_n,
            hidden,
            k,
            norm_topk: true,
            routed_scale: 2.5,
        };

        statefp::set_memo_override(None);
        let off = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
        assert_eq!(
            statefp::memo_stats(),
            None,
            "forced off must not even create the cache"
        );

        statefp::set_memo_override(Some(memo_cfg(0.05)));
        let warm = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
        assert!(
            off.iter()
                .zip(&warm)
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "the warm (computing) run must agree bit-for-bit with forced-off"
        );
        let before = memo_stats_or_default();
        let on = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
        let after = memo_stats_or_default();
        statefp::clear_memo_override();
        statefp::memo_clear();

        assert!(
            off.iter().zip(&on).all(|(p, q)| p.to_bits() == q.to_bits()),
            "exact-row reuse must be bit-identical to computing fresh"
        );
        assert!(
            after.hits > before.hits,
            "the warm run must hit (before {:?}, after {:?})",
            before,
            after
        );
        assert!(after.misses > 0, "the cold run must have missed: {after:?}");
    }

    #[test]
    fn statefp_memo_never_memoizes_nonfinite_rows() {
        use crate::statefp;
        use crate::weight::test_support::quant_i8;
        statefp::memo_clear();
        // One expert, chosen by every row. Its down-projection is scaled
        // to overflow to +inf on finite inputs, so the output-nonfinite
        // refusal is what stands between this run and a stored inf row.
        // (The input-nonfinite bypass is exercised at the statefp level:
        // a NaN *input* row poisons the router's scores and is dropped
        // by routing before any expert sees it — defense in depth there
        // is pinned by `row_is_finite` and the bypass counter, not by a
        // moe_forward fixture that cannot reach the cache.)
        let (hidden, inter, s_n) = (16usize, 8usize, 2usize);
        let gate = quant_i4(&vec![30.0f32; inter * hidden], inter, hidden);
        let up = quant_i4(&vec![30.0f32; inter * hidden], inter, hidden);
        let down = quant_i8(&vec![1e33f32; hidden * inter], hidden, inter);
        let experts = vec![Mlp {
            gate,
            up,
            down,
            limit: 0.0,
        }];
        let x: Vec<f32> = vec![2.0f32; s_n * hidden];
        let router_w = vec![0.0f32; hidden];
        let router_bias = vec![0.0f32];
        let cfg = MoeCfg {
            s_n,
            hidden,
            k: 1,
            norm_topk: true,
            routed_scale: 1.0,
        };
        statefp::set_memo_override(Some(memo_cfg(0.5)));
        let out1 = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
        let s1 = memo_stats_or_default();
        let out2 = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
        assert!(
            out2.iter().any(|v| v.is_infinite()),
            "the second run must overflow again, never serve a stored row"
        );
        let s2 = memo_stats_or_default();
        statefp::clear_memo_override();
        statefp::memo_clear();
        assert!(
            out1.iter().any(|v| v.is_infinite()),
            "fixture must actually overflow, else this test proves nothing"
        );
        assert!(
            s1.bypass_nonfinite >= 1,
            "overflowing outputs must bypass, counted: {s1:?}"
        );
        assert_eq!(s1.entries, 0, "a non-finite output must never be stored");
        assert!(
            s2.bypass_nonfinite > s1.bypass_nonfinite,
            "the same rows must bypass again on the second run, never hit: {s2:?}"
        );
        assert_eq!(s2.hits, 0, "nothing here may ever hit: {s2:?}");
    }

    /// Negative control: an absurd band cannot be turned into a
    /// maximal-reuse run — config validation refuses it before any cache
    /// exists (the cache-side pin is in `statefp`).
    #[test]
    fn statefp_memo_absurd_band_is_refused() {
        assert!(crate::statefp::MemoConfig::new(1e30, 1 << 20, 1024).is_none());
        assert!(crate::statefp::MemoConfig::new(
            crate::statefp::MAX_STATEFP_BAND * 100.0,
            1 << 20,
            1024
        )
        .is_none());
    }

    /// Measured flip rate, SYNTHETIC tiny testkit model (seeded random
    /// weights, no real checkpoint): cache warmed on corpus A, then
    /// corpus B (A with every 8th token perturbed) teacher-forced memo
    /// off vs memo on at the default band, compared with
    /// `Model::prediction_flip_rate`.
    ///
    /// Measured at band [`crate::statefp::DEFAULT_STATEFP_BAND`] (0.25):
    /// flip = 0.0000 over 32 positions with 20 near-row hits in the
    /// B run (236 total misses including the cold warm-up run). The
    /// bound asserted below (≤ 0.10) is that measurement with headroom
    /// for platform f32 variation — 0.0 measured, not 0.0 claimed: in
    /// tuning, band 1.0 (the maximum admissible) produced 35 hits and
    /// still 0 flips on this fixture, which says the tiny random
    /// model's argmax is robust, not that reuse is safe in general.
    /// The hits>0 assert keeps the comparison non-vacuous.
    ///
    /// This bounds the damage on synthetic weights only. It is NOT
    /// correctness-neutrality, and the real-checkpoint gate (the
    /// `peregrine flip-rate` harness with `--candidate-env
    /// COLI_STATEFP_MEMO=1`) is still owed before any default-on.
    #[test]
    fn statefp_memo_flip_rate_on_tiny_model_is_bounded() -> Result<(), Error> {
        use crate::statefp;
        let dir =
            std::env::temp_dir().join(format!("peregrine_statefp_flip_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        crate::testkit::build_tiny_model(&dir)?;
        let mut m = crate::Model::load(&dir)?;
        // Repetitive corpus over a small token subset, and a perturbed
        // twin: the cache is populated on A, then B is measured memo-on
        // vs memo-off. (Measuring B against a cache warmed on B itself
        // would only exercise exact-row reuse — identical inputs are
        // deterministic, so the flip rate would be a vacuous 0.0. The
        // A/B split is what makes near-row reuse, the actual risk,
        // show up in the number.)
        let tokens_a: Vec<i32> = (0..32).map(|k| (k / 4) % 8 + 1).collect();
        let tokens_b: Vec<i32> = tokens_a
            .iter()
            .enumerate()
            .map(|(k, &t)| if k % 8 == 5 { t % 31 + 1 } else { t })
            .collect();

        statefp::memo_clear();
        statefp::set_memo_override(None);
        let off = m.teacher_forcing(&tokens_b)?;

        const BAND: f32 = crate::statefp::DEFAULT_STATEFP_BAND;
        statefp::set_memo_override(Some(memo_cfg(BAND)));
        let warm = m.teacher_forcing(&tokens_a)?;
        assert_eq!(
            warm.len(),
            tokens_a.len(),
            "the warm run must score every position of A"
        );
        let on = m.teacher_forcing(&tokens_b)?;
        let flip = crate::Model::prediction_flip_rate(&off, &on).unwrap_or(1.0);
        let stats = memo_stats_or_default();
        statefp::clear_memo_override();
        statefp::memo_clear();
        std::fs::remove_dir_all(&dir)?;

        eprintln!(
            "statefp memo flip measurement (synthetic tiny model): flip={flip:.4} \
             hits={} misses={} bypass_nonfinite={} at band {BAND}",
            stats.hits, stats.misses, stats.bypass_nonfinite
        );
        assert!(
            stats.hits > 0,
            "no hits — the flip rate would be vacuous: {stats:?}"
        );
        assert!(stats.misses > 0, "no misses — fixture wrong: {stats:?}");
        assert!(
            flip <= 0.10,
            "SYNTHETIC flip rate {flip} exceeds the pinned bound (measured 0.0): {stats:?}"
        );
        Ok(())
    }

    #[test]
    fn dense_mlp_is_swiglu() {
        // a "dense" layer is just an Mlp::swiglu over all positions
        let (hidden, inter, s_n) = (12usize, 6usize, 2usize);
        let mut rng = Lcg(0x1234);
        let m = make_mlp(&mut rng, hidden, inter);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| rng.f()).collect();
        let y = m.swiglu(&x, s_n);
        let yref = swiglu_ref(&m, &x, s_n, hidden, inter);
        for z in 0..s_n * hidden {
            assert!((y[z] - yref[z]).abs() < 0.05 * (inter + hidden) as f32);
        }
    }
}
