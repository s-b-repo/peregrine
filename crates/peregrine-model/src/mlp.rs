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
