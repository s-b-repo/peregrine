//! MLP compute: the SwiGLU block shared by the dense layers, the shared expert,
//! and every routed expert, plus the full MoE forward (route → gather → expert
//! SwiGLU → weighted scatter → shared expert). Ports `dense_mlp` (`c/glm.c:3201`)
//! and the MoE compute of `moe()` (Phase A–E), minus the streaming/tiering
//! (M2), CACHE_ROUTE, and EXPERT_BUDGET opt-ins.

use crate::math::{silu_mul, silu_mul_rows};
use crate::router::{batch_union, route, Routed, RouterCfg};
use crate::weight::{output_tile_size, QtWeight, QuantAct};
use peregrine_core::safetensors::TensorReader;
use peregrine_core::Error;

/// Parameters for one fused `gate` + `up` output-row tile.
struct GateUpTile<'a> {
    o0: usize,
    o1: usize,
    s_n: usize,
    act_g: &'a QuantAct,
    act_u: &'a QuantAct,
    lim: f32,
}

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
        if s_n == 0 || self.down.o == 0 {
            return Vec::new();
        }
        let width = self.gate.o;
        let can_fuse = s_n == 1
            && self.gate.i == self.up.i
            && self.gate.o == self.up.o
            && self.gate.i.saturating_mul(width) >= 1 << 20
            && width >= 32
            && self.gate.row_pitch().is_some()
            && self.up.row_pitch().is_some();
        if can_fuse {
            // Decode fast path: quantize `x` ONCE (reuse across `up` when format
            // and group size match), fuse `gate` + `up` + optional clamp +
            // `silu*u` in one cache-line-aligned parallel output-row pass, and
            // skip both intermediate `g`/`u` Vecs and the `silu_mul_rows` barrier.
            let act_g = self.gate.quantize_input(x, 1);
            let act_u_owned =
                (self.up.fmt != self.gate.fmt || self.up.gs != self.gate.gs)
                    .then(|| self.up.quantize_input(x, 1));
            let act_u: &QuantAct = act_u_owned.as_ref().unwrap_or(&act_g);
            let mut fused = vec![0f32; width];
            let tile = output_tile_size(width);
            let full_tiles = width / tile;
            let lim = self.limit;
            if full_tiles >= 2 {
                let (head, tail) = fused.split_at_mut(full_tiles * tile);
                peregrine_par::par_rows_mut(head, tile, full_tiles, 2, |ti, g_chunk| {
                    let o0 = ti * tile;
                self.fused_gate_up_tile(
                    GateUpTile {
                        o0,
                        o1: o0 + tile,
                        s_n: 1,
                        act_g: &act_g,
                        act_u,
                        lim,
                    },
                    g_chunk,
                );
                });
                if !tail.is_empty() {
                self.fused_gate_up_tile(
                    GateUpTile {
                        o0: full_tiles * tile,
                        o1: width,
                        s_n: 1,
                        act_g: &act_g,
                        act_u,
                        lim,
                    },
                    tail,
                );
                }
            } else {
                self.fused_gate_up_tile(
                    GateUpTile {
                        o0: 0,
                        o1: width,
                        s_n: 1,
                        act_g: &act_g,
                        act_u,
                        lim,
                    },
                    &mut fused,
                );
            }
            return self.down.apply_vec(&fused, 1);
        }
        // Run `gate` and `up` sequentially so each matmul uses ALL pool workers
        // instead of trapping both serial inside `par_map(2)` (`IN_POOL=true`).
        let mut g = self.gate.apply_vec(x, s_n);
        let mut u = self.up.apply_vec(x, s_n);
        if self.limit > 0.0 {
            let lim = self.limit;
            for v in g.iter_mut() {
                *v = v.min(lim); // gate: upper clamp only (HF reference)
            }
            for v in u.iter_mut() {
                *v = v.clamp(-lim, lim);
            }
        }
        silu_mul_rows(&mut g, &u, s_n, width);
        self.down.apply_vec(&g, s_n)
    }

    /// Compute `silu(clamp(gate[o0..o1]·x)) ⊙ clamp(up[o0..o1]·x)` into `dst`
    /// using pre-quantized activations. Keeps `u` on the stack for tiles up to
    /// 256 floats so worker chunks allocate nothing.
    fn fused_gate_up_tile(&self, tile: GateUpTile<'_>, dst: &mut [f32]) {
        let GateUpTile {
            o0,
            o1,
            s_n,
            act_g,
            act_u,
            lim,
        } = tile;
        let len = s_n * (o1 - o0);
        self.gate
            .apply_o_range_quant(o0..o1, s_n, act_g, &mut dst[..len]);
        let mut u_stack = [0.0f32; 256];
        let mut u_heap;
        let u_buf: &mut [f32] = if len <= u_stack.len() {
            &mut u_stack[..len]
        } else {
            u_heap = vec![0.0f32; len];
            &mut u_heap[..len]
        };
        self.up.apply_o_range_quant(o0..o1, s_n, act_u, u_buf);
        if lim > 0.0 {
            for v in dst[..len].iter_mut() {
                *v = v.min(lim);
            }
            for v in u_buf.iter_mut() {
                *v = v.clamp(-lim, lim);
            }
        }
        silu_mul(&mut dst[..len], u_buf);
    }

    /// Compute `self.swiglu(x, s_n)` and accumulate into `out` without
    /// allocating a temporary `[hidden]` output buffer on decode (`s_n == 1`).
    fn swiglu_add_into(&self, x: &[f32], s_n: usize, out: &mut [f32]) {
        if s_n == 0 || self.down.o == 0 {
            return;
        }
        if s_n == 1 && self.down.row_pitch().is_some() {
            let width = self.gate.o;
            let mut fused = vec![0f32; width];
            let act_g = self.gate.quantize_input(x, 1);
            let act_u_owned =
                (self.up.fmt != self.gate.fmt || self.up.gs != self.gate.gs)
                    .then(|| self.up.quantize_input(x, 1));
            let act_u: &QuantAct = act_u_owned.as_ref().unwrap_or(&act_g);
            let lim = self.limit;
            let gate_par = self.gate.i.saturating_mul(width) >= 1 << 20
                && width >= 32
                && self.gate.i == self.up.i
                && self.gate.o == self.up.o
                && self.gate.row_pitch().is_some()
                && self.up.row_pitch().is_some();
            if gate_par {
                let tile = output_tile_size(width);
                let full_tiles = width / tile;
                if full_tiles >= 2 {
                    let (head, tail) = fused.split_at_mut(full_tiles * tile);
                    peregrine_par::par_rows_mut(head, tile, full_tiles, 2, |ti, g_chunk| {
                        let o0 = ti * tile;
                    self.fused_gate_up_tile(
                    GateUpTile {
                        o0,
                        o1: o0 + tile,
                        s_n: 1,
                        act_g: &act_g,
                        act_u,
                        lim,
                    },
                    g_chunk,
                );
                    });
                    if !tail.is_empty() {
                        self.fused_gate_up_tile(
                            GateUpTile {
                                o0: full_tiles * tile,
                                o1: width,
                                s_n: 1,
                                act_g: &act_g,
                                act_u,
                                lim,
                            },
                            tail,
                        );
                    }
                } else {
                    self.fused_gate_up_tile(
                    GateUpTile {
                        o0: 0,
                        o1: width,
                        s_n: 1,
                        act_g: &act_g,
                        act_u,
                        lim,
                    },
                    &mut fused,
                );
                }
            } else {
                let mut g = self.gate.apply_vec(x, 1);
                let mut u = self.up.apply_vec(x, 1);
                if lim > 0.0 {
                    for v in g.iter_mut() {
                        *v = v.min(lim);
                    }
                    for v in u.iter_mut() {
                        *v = v.clamp(-lim, lim);
                    }
                }
                silu_mul(&mut g, &u);
                fused = g;
            }
            let act_d = self.down.quantize_input(&fused, 1);
            let o_n = self.down.o;
            let tile = output_tile_size(o_n);
            let down_par = self.down.i.saturating_mul(o_n) >= 1 << 20 && o_n >= 32;
            let full_tiles = o_n / tile;
            if down_par && full_tiles >= 2 {
                let (head, tail) = out[..o_n].split_at_mut(full_tiles * tile);
                peregrine_par::par_rows_mut(head, tile, full_tiles, 2, |ti, dst| {
                    let o0 = ti * tile;
                    let mut buf = [0.0f32; 256];
                    self.down.apply_o_range_quant(o0..o0 + tile, 1, &act_d, &mut buf[..tile]);
                    for (d, &v) in dst.iter_mut().zip(&buf[..tile]) {
                        *d += v;
                    }
                });
                if !tail.is_empty() {
                    let mut buf = [0.0f32; 256];
                    let tlen = tail.len();
                    self.down
                        .apply_o_range_quant(full_tiles * tile..o_n, 1, &act_d, &mut buf[..tlen]);
                    for (d, &v) in tail.iter_mut().zip(&buf[..tlen]) {
                        *d += v;
                    }
                }
            } else {
                let mut buf = [0.0f32; 256];
                let mut o0 = 0usize;
                while o0 < o_n {
                    let cols = (o_n - o0).min(256);
                    self.down
                        .apply_o_range_quant(o0..o0 + cols, 1, &act_d, &mut buf[..cols]);
                    for (d, &v) in out[o0..o0 + cols].iter_mut().zip(&buf[..cols]) {
                        *d += v;
                    }
                    o0 += cols;
                }
            }
            return;
        }
        for (o, value) in out.iter_mut().zip(self.swiglu(x, s_n)) {
            *o += value;
        }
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
    let workers = peregrine_par::par_workers().max(1);
    let can_steal_chunks = !plans.is_empty()
        && workers >= 2
        && plans.len() < workers.saturating_mul(2)
        && plans.iter().all(|p| {
            let m = &experts[p.expert];
            m.gate.i == hidden
                && m.up.i == hidden
                && m.gate.o == m.up.o
                && m.down.i == m.gate.o
                && m.down.o == hidden
                && m.gate.o >= 16
                && m.down.o >= 16
                && m.gate.i.saturating_mul(m.gate.o) >= 1 << 18
                && m.gate.row_pitch().is_some()
                && m.up.row_pitch().is_some()
                && m.down.row_pitch().is_some()
        });
    if can_steal_chunks {
        // Dynamic chunk-stealing across `(plan, row_chunk)` eliminates the
        // `IN_POOL` trap when `plans.len() < workers` (e.g. decode topk=6..8
        // on 12T), keeping P- and E-cores busy while preserving bit-identical
        // scatter order.
        let mut scratch_rows: Vec<Vec<f32>> = vec![Vec::new(); plans.len()];
        let mut acts_g: Vec<QuantAct> = Vec::with_capacity(plans.len());
        let mut acts_u: Vec<Option<QuantAct>> = Vec::with_capacity(plans.len());
        let mut gu_tasks: Vec<(usize, usize, usize)> = Vec::new();
        let target_tasks = workers.saturating_mul(4);
        let avg_inter = experts[plans[0].expert].gate.o;
        let gu_tile = crate::weight::align16(
            (plans.len().saturating_mul(avg_inter)).div_ceil(target_tasks),
        )
        .min(256);
        for (pi, plan) in plans.iter().enumerate() {
            let m = &experts[plan.expert];
            let nr = plan.rows.len();
            let inp = plan_input(plan, x, hidden, &mut scratch_rows[pi]);
            let ag = m.gate.quantize_input(inp, nr);
            let au = (m.up.fmt != m.gate.fmt || m.up.gs != m.gate.gs)
                .then(|| m.up.quantize_input(inp, nr));
            acts_g.push(ag);
            acts_u.push(au);
            let mut o0 = 0usize;
            while o0 < m.gate.o {
                let o1 = (o0 + gu_tile).min(m.gate.o);
                gu_tasks.push((pi, o0, o1));
                o0 = o1;
            }
        }
        let act_slots: Vec<parking_lot::Mutex<Vec<f32>>> = plans
            .iter()
            .map(|p| {
                parking_lot::Mutex::new(vec![0f32; p.rows.len() * experts[p.expert].gate.o])
            })
            .collect();
        peregrine_par::par_chunk_steal(gu_tasks.len(), 2, 1, |start, end| {
            for &(pi, o0, o1) in &gu_tasks[start..end] {
                let plan = &plans[pi];
                let m = &experts[plan.expert];
                let nr = plan.rows.len();
                let inter = m.gate.o;
                let cols = o1 - o0;
                let act_g = &acts_g[pi];
                let act_u = acts_u[pi].as_ref().unwrap_or(act_g);
                let len = nr * cols;
                let mut g_stack = [0.0f32; 256];
                let mut g_heap;
                let g_buf: &mut [f32] = if len <= g_stack.len() {
                    &mut g_stack[..len]
                } else {
                    g_heap = vec![0.0f32; len];
                    &mut g_heap[..len]
                };
                m.fused_gate_up_tile(
                    GateUpTile {
                        o0,
                        o1,
                        s_n: nr,
                        act_g,
                        act_u,
                        lim: m.limit,
                    },
                    g_buf,
                );
                let mut dst = act_slots[pi].lock();
                for r in 0..nr {
                    dst[r * inter + o0..r * inter + o1]
                        .copy_from_slice(&g_buf[r * cols..(r + 1) * cols]);
                }
            }
        });
        let mut acts_d: Vec<QuantAct> = Vec::with_capacity(plans.len());
        let mut dn_tasks: Vec<(usize, usize, usize)> = Vec::new();
        let dn_tile = crate::weight::align16(
            (plans.len().saturating_mul(hidden)).div_ceil(target_tasks),
        )
        .min(256);
        for (pi, slot) in act_slots.into_iter().enumerate() {
            let fused = slot.into_inner();
            let plan = &plans[pi];
            let m = &experts[plan.expert];
            let nr = plan.rows.len();
            acts_d.push(m.down.quantize_input(&fused, nr));
            let mut o0 = 0usize;
            while o0 < hidden {
                let o1 = (o0 + dn_tile).min(hidden);
                dn_tasks.push((pi, o0, o1));
                o0 = o1;
            }
        }
        let h_slots: Vec<parking_lot::Mutex<Vec<f32>>> = plans
            .iter()
            .map(|p| parking_lot::Mutex::new(vec![0f32; p.rows.len() * hidden]))
            .collect();
        peregrine_par::par_chunk_steal(dn_tasks.len(), 2, 1, |start, end| {
            for &(pi, o0, o1) in &dn_tasks[start..end] {
                let plan = &plans[pi];
                let m = &experts[plan.expert];
                let nr = plan.rows.len();
                let cols = o1 - o0;
                let len = nr * cols;
                let mut h_stack = [0.0f32; 256];
                let mut h_heap;
                let h_buf: &mut [f32] = if len <= h_stack.len() {
                    &mut h_stack[..len]
                } else {
                    h_heap = vec![0.0f32; len];
                    &mut h_heap[..len]
                };
                m.down.apply_o_range_quant(o0..o1, nr, &acts_d[pi], h_buf);
                let mut dst = h_slots[pi].lock();
                for r in 0..nr {
                    dst[r * hidden + o0..r * hidden + o1]
                        .copy_from_slice(&h_buf[r * cols..(r + 1) * cols]);
                }
            }
        });
        for (plan, slot) in plans.iter().zip(h_slots) {
            let h = slot.into_inner();
            plan.scatter(&mut out, &h, hidden);
        }
        add_shared(&mut out, shared, x, s_n);
        return out;
    }
    let hs: Vec<Vec<f32>> = peregrine_par::par_map(plans.len(), peregrine_par::PAR_MOE_MIN, |i| {
        let plan = &plans[i];
        let mut rows = Vec::new();
        let inp = plan_input(plan, x, hidden, &mut rows);
        experts[plan.expert].swiglu(inp, plan.rows.len())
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
        digest: u64,
    }

    // Phase 1 (serial, on this thread — the memo is thread-local):
    // gather each plan's rows (zero-copy when `rows.len() == 1`) and serve what
    // the cache holds.
    let mut works: Vec<PlanWork> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let mut gathered = Vec::new();
        let input_rows = plan_input(plan, x, hidden, &mut gathered);
        let digest = expert_weight_digest(&experts[plan.expert]);
        let mut outputs = vec![0f32; plan.rows.len() * hidden];
        let mut misses: Vec<usize> = Vec::new();
        for (ri, row) in input_rows.chunks_exact(hidden).enumerate() {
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
            digest,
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
            let src_rows: &[f32] = if let &[row] = plans[i].rows.as_slice() {
                &x[row * hidden..(row + 1) * hidden]
            } else {
                &work.gathered
            };
            if work.misses.len() == 1 {
                let ri = work.misses[0];
                return experts[plans[i].expert]
                    .swiglu(&src_rows[ri * hidden..(ri + 1) * hidden], 1);
            }
            let mut sub = Vec::with_capacity(work.misses.len() * hidden);
            for &ri in &work.misses {
                sub.extend_from_slice(&src_rows[ri * hidden..(ri + 1) * hidden]);
            }
            experts[plans[i].expert].swiglu(&sub, work.misses.len())
        });

    // Phase 3 (serial): place miss outputs and store the finite ones.
    for (wi, work) in works.iter_mut().enumerate() {
        let miss_out = &miss_outputs[wi];
        let digest = work.digest;
        let src_rows: &[f32] = if let &[row] = plans[wi].rows.as_slice() {
            &x[row * hidden..(row + 1) * hidden]
        } else {
            &work.gathered
        };
        for (slot, &ri) in work.misses.iter().enumerate() {
            let src = &miss_out[slot * hidden..(slot + 1) * hidden];
            work.outputs[ri * hidden..(ri + 1) * hidden].copy_from_slice(src);
            let input_row = &src_rows[ri * hidden..(ri + 1) * hidden];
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
        let inp = plan_input(&plan, x, hidden, &mut rows);
        let output = load(plan.expert)?.swiglu(inp, plan.rows.len());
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

fn plan_input<'a>(
    plan: &ExpertPlan,
    input: &'a [f32],
    hidden: usize,
    scratch: &'a mut Vec<f32>,
) -> &'a [f32] {
    if let &[row] = plan.rows.as_slice() {
        return &input[row * hidden..(row + 1) * hidden];
    }
    plan.gather(input, hidden, scratch);
    scratch.as_slice()
}

fn add_shared(out: &mut [f32], shared: Option<&Mlp>, x: &[f32], s_n: usize) {
    if let Some(sh) = shared {
        sh.swiglu_add_into(x, s_n, out);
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

    #[test]
    fn fused_swiglu_and_swiglu_add_into_match_unfused_bit_exact() {
        let (hidden, inter) = (1024usize, 1031usize); // clears 1<<20 gate + odd tail
        let mut rng = Lcg(0xF05E_1234);
        for limit in [0.0f32, 3.5] {
            let mut m = make_mlp(&mut rng, hidden, inter);
            m.limit = limit;
            let x: Vec<f32> = (0..hidden).map(|_| rng.f() * 2.0).collect();

            // Unfused oracle: separate gate/up/clamp/silu_mul/down.
            let mut g = m.gate.apply_vec(&x, 1);
            let mut u = m.up.apply_vec(&x, 1);
            if limit > 0.0 {
                for v in g.iter_mut() {
                    *v = v.min(limit);
                }
                for v in u.iter_mut() {
                    *v = v.clamp(-limit, limit);
                }
            }
            silu_mul(&mut g, &u);
            let want = m.down.apply_vec(&g, 1);

            let got = m.swiglu(&x, 1);
            assert!(
                got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "fused swiglu mismatch for limit={limit}"
            );

            let base: Vec<f32> = (0..hidden).map(|_| rng.f()).collect();
            let mut got_add = base.clone();
            m.swiglu_add_into(&x, 1, &mut got_add);
            let want_add: Vec<f32> = base.iter().zip(&want).map(|(b, w)| b + w).collect();
            assert!(
                got_add
                    .iter()
                    .zip(&want_add)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "swiglu_add_into mismatch for limit={limit}"
            );
        }
    }

    #[test]
    fn moe_forward_chunk_steal_matches_serial_bit_exact() {
        // inter*hidden = 512*512 = 1<<18 clears `can_steal_chunks` with 2 plans < 2*workers.
        let (hidden, inter, e_n, k, s_n) = (512usize, 512usize, 2usize, 1usize, 3usize);
        let mut rng = Lcg(0x57EA1);
        let x: Vec<f32> = (0..s_n * hidden).map(|_| rng.f()).collect();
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
            routed_scale: 1.5,
        };
        let got = moe_forward(&x, &router_w, &router_bias, &experts, None, cfg);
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
                routed_scale: 1.5,
                min_share: 0.0,
            },
        );
        let mut want = vec![0.0f32; s_n * hidden];
        let mut scratch = Vec::new();
        for plan in expert_plans(&r, s_n, e_n) {
            let inp = plan_input(&plan, &x, hidden, &mut scratch);
            let h = experts[plan.expert].swiglu(inp, plan.rows.len());
            plan.scatter(&mut want, &h, hidden);
        }
        assert!(
            got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
            "chunk-stealing moe_forward must match serial bit-identically"
        );
    }
}
