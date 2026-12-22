//! colibrì GLM-5.2 forward pass (M1, in progress).
//!
//! Ported piece by piece from `c/glm.c`, each validated in isolation before the
//! full forward is wired up. Present: the elementary numerics ([`math`]) and the
//! MoE router ([`router`]). Next: MLA attention, the MoE/dense-MLP expert compute
//! on [`peregrine_kernels`], the full layer/forward loop, and — on a machine with
//! `transformers` — the token-exact gate against `c/ref_glm.json`.

// Explicit index loops mirror the C forward pass (for verification) and mostly
// index several tensors at once — `needless_range_loop` is noise in this crate.

// Quality gates: no unsafe here, and no panicking error handling anywhere
// (denied even in tests).
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub mod attention;
pub mod concurrent;
pub mod devices;
pub mod draftdist;
pub mod dsa;
pub mod engine_config;
pub mod gdn;
pub mod gpu;
pub mod hyper;
pub mod iotune;
pub mod lane;
mod layer_stream;
pub mod learn;
pub mod ledger;
pub mod math;
pub mod mlp;
pub mod model;
pub mod mtp;
pub mod ngram;
pub mod nina_stream;
pub mod pinned;
pub mod predeval;
pub mod predict;
pub mod qwen4;
pub mod ram;
pub mod remote;
pub mod rlm;
pub mod router;
pub mod sample;
pub mod ssdclock;
pub mod statefp;
pub mod step5;
pub mod telemetry;
pub mod testkit;
pub mod topic;
pub mod tree;

/// One serialization point for every GPU test in this crate.
///
/// The tests share a single device: one CUDA context, one VRAM pool, one global
/// scratch arena that the C entries `reserve()` and may reallocate. The engine
/// itself only ever calls those entries from the one thread that owns the model,
/// so they are not written to be thread-safe — but `cargo test`'s default pool
/// runs test fns concurrently, which violated that quietly for as long as the
/// GPU tests lived in one module and loudly (SIGSEGV, and `mem_info` failing
/// outright) once a second module grew tests of its own. The lock lives at crate
/// level so `gpu.rs` and `model.rs` share ONE, rather than each serializing only
/// against itself.
///
/// Gated on the `cuda` feature, not merely `test`, because every caller is a
/// `#[cfg(feature = "cuda")]` test: under a plain `cfg(test)` the lock has zero
/// reachable callers in a default (no-CUDA) build and compiles as dead code.
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod gpu_test_lock {
    static GPU_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    /// `unwrap_or_else` recovers a poisoned lock (a panicked test) without
    /// tripping the no-`unwrap` gate.
    pub(crate) fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
        GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }
}
pub mod weight;
pub mod wmma_tune;
pub mod workload;

pub use attention::{
    mla_attention, mla_attention_absorb, mla_attention_batched, mla_attention_rows, AttnWeights,
    KvDtype, KvSpan, LayerKv, RowAttn, RowLayout,
};
pub use draftdist::DraftDist;
pub use engine_config::{engine_config, EngineConfig};
pub use iotune::{IoTuner, IowqCap};
pub use lane::{Bias, BubbleTuner, LaneBalancer, LaneTimings, LaneTimingsAccum, Placement};
pub use learn::{learn_mode, BanditScheduler, KnobArm, LearnMode, QAction, QScheduler, QState};
pub use math::{
    layernorm, rmsnorm, rmsnorm_inplace, rope_interleave, rope_interleave_with, sigmoidf, silu_mul,
    siluf, softmax, RopeTable,
};
pub use mlp::{moe_forward, Mlp, MoeCfg};
pub use model::{
    accept_run, accept_run_sampled, io_rings, kv_dtype, lookahead_issued, save_automaton,
    save_macrostates, KvExport, KvLayerExport, Model, PrefixCheckpoint, SeqKv, Verified,
};
pub use mtp::{speculative_sample, speculative_sample_at};
pub use ngram::NgramDrafter;
pub use predeval::{ArmReport, PredictEval, Separation, CONTROL_ARM};
pub use predict::{
    phase_boost, Momentum, PredictSource, PrefetchTuner, RouteHistory, TransitionTable,
};
pub use rlm::{rlm_enabled, rlm_layers, rlm_margin, rlm_max_depth, RLMController};
pub use router::{
    apply_expert_budget, apply_route_topp, batch_union, expert_budget, gate_share_below,
    gate_stats_snapshot, route, route_topp, union_low_gate_snapshot, union_stats_snapshot, Routed,
    RouterCfg,
};
pub use sample::{argmax, pick_batch_greedy, Sampler};
pub use telemetry::{open_l3_miss_counter, PlanOptimizer, RuntimeTelemetry};
pub use tree::{accept_tree, CandidateTree, TreeRows};
pub use weight::{QtWeight, QuantFmt};
pub use wmma_tune::{KernelShape, TileConfig, WmmaTuner};
pub use workload::{classify_str, TokenClass};

/// Re-exported so the binaries can cap glibc malloc arenas at startup (drops the
/// `MALLOC_ARENA_MAX=2` requirement). See [`peregrine_io::cap_malloc_arenas`].
pub use peregrine_io::cap_malloc_arenas;
/// Device I/O geometry, re-exported so the CLI can price layout alignment
/// without the engine binary taking a direct edge on `peregrine-io`.
pub use peregrine_io::geometry;

/// One-line-per-fact description of the machine this process will run on:
/// SIMD tier, CPU/NUMA topology, GPU backend status, and PCIe link per display
/// device.
///
/// **This function exists because four separate probes were written for exactly
/// this purpose and none of them had a caller.** `peregrine_kernels::cpu_kernel_tier`
/// ("for startup logging"), `peregrine_cuda::is_available` / `status`
/// ("for startup logging"), and `peregrine_io::topo::pcie_link_by_bdf` were all
/// reachable only from tests, while `docs/` described runtime topology discovery
/// as a shipped feature. They are assembled here rather than in the binary
/// because `peregrine-engine` depends on neither `peregrine-kernels`,
/// `peregrine-io` nor `peregrine-cuda` directly — this crate is the only one
/// that can see all four.
///
/// Returned as a `String` rather than printed so the caller decides the stream
/// and the tests can assert on the content.
pub fn startup_banner() -> String {
    let topo = peregrine_io::topo::snapshot();
    let mut s = format!(
        "peregrine: cpu={} | {} logical CPUs, {} NUMA node(s)",
        peregrine_kernels::cpu_kernel_tier(),
        topo.logical_cpus,
        topo.numa.len().max(1)
    );
    if let Some(h) = peregrine_io::topo::hybrid_cores() {
        s.push_str(&format!(", {}P+{}E hybrid", h.p_cores.len(), h.e_cores.len()));
    }
    // The GPU half is cfg-split rather than absent off-CUDA: "not built" is a
    // fact worth printing, and it is the one people misread as "no GPU here".
    #[cfg(feature = "cuda")]
    {
        // `probe_device_count`, not `device_count`: the banner runs before any
        // `init`, and `device_count` reports contexts this process has built —
        // which is 0 at this point on every host, GPU or not.
        s.push_str(&format!(
            "\nperegrine: gpu={} ({}, {} device(s) visible)",
            if peregrine_cuda::is_available() {
                "available"
            } else {
                "unavailable"
            },
            peregrine_cuda::status(),
            peregrine_cuda::probe_device_count()
        ));
    }
    #[cfg(not(feature = "cuda"))]
    {
        s.push_str("\nperegrine: gpu=unavailable (CUDA backend not built — rebuild with `--features cuda`)");
    }
    // What is plugged in, regardless of what was compiled: presence and
    // usability are different questions, and the gap between them is exactly
    // what an operator with a mixed-vendor box needs to see. One line, only
    // when there is something to say.
    let present = crate::devices::present_counts();
    if !present.is_empty() {
        let parts: Vec<String> = present
            .iter()
            .map(|(v, n)| {
                if v.backend_compiled() {
                    format!("{}×{n}", v.name())
                } else {
                    format!("{}×{n} (no backend — {})", v.name(), v.requirement())
                }
            })
            .collect();
        s.push_str(&format!("\nperegrine: gpus present: {}", parts.join(", ")));
    }
    for (bdf, link) in peregrine_io::topo::gpu_pcie_links() {
        // An x16 card negotiated to x4 makes `COLI_PCIE_BUDGET_MB` the wrong
        // knob to reach for, and nothing else in the engine would tell you.
        s.push_str(&format!(
            "\nperegrine: pcie {bdf} {} x{}",
            link.speed, link.width
        ));
    }
    match std::env::var("HSA_OVERRIDE_GFX_VERSION") {
        Ok(v) => {
            if !v.is_empty() {
                s.push_str(&format!("\nperegrine: hsa_override_gfx={v}"));
            }
        }
        // NotUTF8 is the only error a live variable can raise, and it means the
        // value cannot be printed — report it rather than dropping it.
        Err(e) => peregrine_io::note_advisory_err("HSA_OVERRIDE_GFX_VERSION read", &e),
    }
    s
}

#[cfg(test)]
mod banner_tests {
    /// The banner must actually consult each probe, not print a placeholder.
    ///
    /// Written as content assertions rather than "it returned a string" because
    /// the whole point of the function is that four probes acquired a caller —
    /// a test that only checks it is non-empty would still pass if someone
    /// replaced the body with a constant, which is precisely how these symbols
    /// became unreachable in the first place.
    #[test]
    fn banner_reports_every_probe_it_was_built_to_wire() {
        let b = super::startup_banner();
        assert!(b.contains("cpu="), "SIMD tier line missing: {b}");
        assert!(b.contains("gpu="), "GPU status line missing: {b}");
        assert!(b.contains("logical CPUs"), "topology line missing: {b}");
        assert!(b.contains("NUMA node"), "NUMA count missing: {b}");
        // `cpu_kernel_tier` returns one of three known strings; the banner must
        // carry whichever this host reports rather than a hardcoded guess.
        let tier = peregrine_kernels::cpu_kernel_tier();
        assert!(
            b.contains(tier),
            "banner must carry cpu_kernel_tier()'s answer ({tier}): {b}"
        );
    }

    /// `is_available()` must not be `device_count() > 0`. That form is false
    /// until `init` has run, which made it useless for gating `init` and made
    /// it report "unavailable" on a working GPU. On a non-CUDA build both are
    /// 0 and this is vacuous; on a CUDA host it is the regression guard.
    #[test]
    fn gpu_availability_does_not_depend_on_having_initialized_first() {
        #[cfg(feature = "cuda")]
        {
            // Deliberately does NOT call init() first.
            let probed = peregrine_cuda::probe_device_count();
            assert_eq!(
                peregrine_cuda::is_available(),
                probed > 0,
                "is_available must track the driver's device count, not initialized contexts"
            );
        }
    }
}
