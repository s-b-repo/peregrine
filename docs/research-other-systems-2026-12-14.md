[« Docs index](README.md)

# Other current systems: what peregrine can take — cross-read 2026-12-14

A survey of the other current (established, still-maintained) LLM inference
systems, read for transferable mechanisms rather than adopted code. Three
parallel research tracks: (1) llama.cpp / KTransformers / ExLlamaV2,
(2) vLLM / SGLang, (3) TensorRT-LLM / LMDeploy / MLC / TGI / AirLLM /
PowerInfer-2 / HOBBIT-class MoE offload / the LMCache–Mooncake–Dynamo
KV-tiering cluster. Primary sources only (official docs, repos, papers);
vendor numbers are flagged as such and are not cited as evidence below.

**Already cross-read in this repo and not re-derived here:** colibrì
([study](peregrine-vs-colibri.md), [ideas-from-colibri](ideas-from-colibri.md)),
ds4/DwarfStar and WASTE/deltafin (borrowed negatives in
[prefetch-and-caching](prefetch-and-caching.md#borrowed-negative-results)),
AngelSpec/DFlash ([dflash](dflash.md)), Edge0/DeepSelect
([todo §Edge0](todo.md#edge0--deepselect-follow-up-2026-09-17)), AirLLM
([airllm-qwen4-streaming](airllm-qwen4-streaming.md)). HOBBIT was previously
cited shallowly (skip-vs-replace curve); this pass adds its cache policy
and PowerInfer-2's sub-expert loading, which are new.

**Framing arithmetic (unchanged):** at ~11.3 GB/token requested
(~6.9 GB/token from disk after batch union + warm cache), decode tok/s ≈
delivered GB/s ÷ bytes/token. A mechanism only matters here if it
(a) reduces bytes fetched per token, (b) raises cache-hit bytes, or
(c) is operability, honestly labelled as such. Everything that merely
speeds up GPU-resident execution lands in the already-measured
scheduling-only class (~1.004×).

**Closed negatives respected throughout** (do not re-propose):
uniform int2/int3 round-to-nearest (flip rates 1.000 / 0.514 / 0.447),
route-min-share tail pruning (21–28% top-1 flips), CPU/GPU split GEMM
(timing-dependent logits), persistent CUDA kernels (would delete the
CUDA-graph cache), ungated speculative depth (union growth makes it
slower), bigger warm cache at budgets far below one pass.

## The field at a glance

| System | 2026 status | Residency assumption | Verdict for peregrine |
|---|---|---|---|
| llama.cpp (ggml-org) | Active; MoE cache + pipelined O_DIRECT merged Dec 2026 | Host-RAM experts, GPU cache over them | **Same regime.** Take lane-choice + quantization allocation ideas |
| KTransformers / kt-kernel | Active (via SGLang integration) | 382 GB–1 TB DRAM, duplicate GPU+CPU copies | Numbers don't transfer; dynamic placement idea does |
| vLLM (V1) | Active (v0.35.x) | GPU-resident weights, HBM KV pool | Take selective-KV + speculation budgeting, priced in bytes |
| SGLang | Active (0.5.x) | GPU-resident, multi-GPU EP at scale | Take selective write policy + gated cache-aware admission |
| TensorRT-LLM | Active (PyTorch backend primary) | HBM cluster, NVLink EP | Mostly non-transfer; cold-page KV compression does |
| LMDeploy / TurboMind | Active | GPU-resident | Profiling-gated only (offline packing) |
| LMCache / Mooncake / Dynamo KVBM | Active | Cluster KV tiering | Single-node residue: CacheBlend, block lifecycle design |
| PowerInfer-2, HOBBIT, MoE-Infinity | Research artifacts (2024–25); HOBBIT not open-sourced | Personal-device offload | Design sources: segmented cache, two-phase fetch, LHU |
| HF TGI | **Archived 21 Mar 2026** (maintenance from Dec 2025) | — | Literally legacy now; nothing peregrine lacks |
| ExLlamaV2 | **Archived** ("for now"), dev moved to V3 | VRAM-resident GPTQ/EXL2 | Only EXL2's allocation objective transfers |
| MLC LLM | Active repo, slow cadence | Compile-to-many-targets | Orthogonal; no offload mechanism |
| AirLLM | Active hobbyist repo | Layer-at-a-time disk streaming | Strict subset of peregrine (already documented) |

## Same-regime systems

### llama.cpp

The only other system working peregrine's exact problem (huge MoE, experts
not in VRAM) at comparable maturity. Upstream disk streaming is still an
open PR (#25294); what has merged is a GPU cache over host-resident
experts (`--moe-cache-mib`, in-graph hit/miss for small batches) and a
pipelined O_DIRECT upload ring (#33698: 32×2 MiB pinned slots/GPU, async
upload per landing, event-gated reuse).

- **Residency-gated lane choice is the transferable lesson.** O_DIRECT
  wins ~5× when the working set ≫ RAM (cold-cache prompt 151.7 s → 9.5 s,
  DGX Spark, PR-measured) and *loses* when page cache holds the working
  set (GLM-5.3-Flash warm: 15.1 → 7.2 tok/s; maintainer VM decode
  22.0 → 15.2 t/s while prompt gained, in the same PR's review). The
  crossover disagrees between bare-metal and VM reports — 1.2× (the PR's
  auto threshold) is not a constant to copy. Peregrine already has the
  O_DIRECT lane and cgroup-aware budgeting; the delta is choosing the
  lane from *measured* residency (mincore / MemAvailable ∧ cgroup) per
  phase, not from an env knob.
- **Imatrix / `--target-bpw` allocation.** Bits are allocated per tensor
  against activation-weighted error to hit a mean bpw (IQ2_XS 2.59 … IQ4_NL
  4.68 bpw). This is *not* the closed uniform-RTN negative — it is the
  calibration-aware direction peregrine already built
  (`peregrine-requantize --calib`, pooled per-layer weights, weighted
  int3-g64 producer) and then shelved the measurement night
  (2026-08-16). ExLlamaV2's EXL2 allocation is an independent variant:
  pick the per-matrix bpw combination minimizing *maximum* layer error at
  a target average bpw. Two allocation objectives (imatrix-weighted vs
  minimax) converge on the same point: **the remaining lever is running
  the calibrated gate, not building new tooling.** New IQ decoders would
  be the larger follow-on if weighted int3 passes or fails instructively.
- **`moe-cache-tune.py` replay tuner** (method, not mechanism): fit
  upload/CPU speeds, replay recorded routing through a cache model,
  recommend size/share offline. Peregrine has the traces
  (`dump-routes`) and the flip-rate discipline; an offline replay tuner
  gets adaptation without live timing-dependent splits.
- **Wave-partitional prefill** (open PR #25294: run expert GEMMs in waves
  of ≤ slot count, masking the rest) is a real design for slot-bounded
  prefill — but the contributor retracted its bit-exact claim (reduction
  order flips argmax over long generations). Gate with flip-rate or
  don't take it.
- KV quant types (q8_0/q4_0/iq4_nl/f8_e4m3) and unified-KV/idle-slot spill
  are RAM-side items; Q8 KV is the only one that maps here (frees RAM for
  the warm cache; still a token-value change → gate).

### KTransformers / kt-kernel

Headline results assume 382 GB–1 TB DRAM with two full weight copies
(GPU BF16/FP8 **plus** converted CPU AMXINT4/GGUF) — outside peregrine's
envelope (494 GB model, tens of GB RAM). All KT throughput tables found
are vendor/tutorial numbers.

- **Dynamic expert placement from the current prompt's prefill**
  (`--kt-enable-dynamic-expert-update`: collect routing during layerwise
  prefill ≥512–1024 tokens, redistribute GPU experts before decode;
  vendor table: 70.2 vs 58.6 t/s at 10% GPU experts). Peregrine's
  analogue exists (`route_stats.json`, topic routing, `reheat`
  knapsack) but ranks by *history*; the delta is re-placing from *this
  prompt's* prefill. Lossless as placement — except GPU-vs-CPU numeric
  paths differ, so gate near-tie flips.
- Non-transfers: AMX tile kernels (no AMX on the target Ryzen; prefill
  only anyway), `--kt-max-deferred-experts-per-token` (docs warn 5–7
  causes noticeable accuracy loss — lossy async execution, against
  peregrine's exactness posture), "use 6 of 8 experts" (route pruning;
  peregrine measured this class at 21–28% flips), per-NUMA matrix
  duplication (multi-socket only; peregrine already has NUMA pinning).

### HOBBIT / MoE-Infinity / PowerInfer-2 (research artifacts)

The academic offload line peregrine's problem belongs to. HOBBIT
(arXiv:2411.01433) has no public code found; treat as design source.

- **HOBBIT cache priority (LHU).** Evict by *weighted* miss penalty —
  least high-precision-frequency-used — not raw hit count: a miss on a
  high-precision expert costs more bytes than a miss on a low-precision
  one. LHU alone cut weighted miss penalty ~15% vs LFU in their trace
  (paper). Peregrine's warm cache scores by priority/LFRU/joint-survival;
  cost-weighting by reload bytes is the net-new term.
- **HOBBIT graded fetch** (cumulative gate share above T1 → fetch
  low-precision, above T2 → skip; 67/30/3% on Mixtral). The skip tier is
  peregrine's closed route-pruning negative — do not import. The
  fetch-low-precision tier on an INT4 base becomes INT4→INT2 shadow,
  next to the closed int2 negative in spirit; HOBBIT's accuracy evidence
  is on FP16/INT8 bases and does not establish safety at INT4. Largest
  ceiling, highest risk — see ranked list #8.
- **PowerInfer-2 segmented cache** (arXiv:2406.06282): fixed region
  (attention/KV, never evicted), hot region (neuron *clusters*,
  cluster-LRU), cold region (individual neurons). Scan-resistant by
  construction: a cold streaming pass cannot flush hot residency.
  Peregrine's trunk is resident separately, but the expert warm cache
  has no probationary segment — one-hit experts are admitted on first
  touch (mitigated only by the heat-admission threshold and negative
  TTL). The non-LLM legacy analogue is the same idea: TinyLFU /
  ghost-cache admission (Caffeine), CLOCK-Pro, Linux MGLRU — admit on
  *second* touch, keep metadata-only ghost entries for evicted items.
  Peregrine's warm cache has no ghost entries (verified in
  `warmcache.rs`); they cost no RAM and would let admission be learned
  online instead of by fixed heat threshold.
- **PowerInfer-2 two-phase bundle loading:** Gate+Up and Down for one
  expert stored as a bundle; fetch Gate first, fetch Up/Down only if
  the intermediate is live. Sub-expert granularity, orthogonal to
  everything peregrine has. If the dead-intermediate test is exact this
  is *lossless* byte saving; the gating question is the dead fraction
  on GLM-5.2, unmeasured. Offline activation capture (the
  `calib-capture` hook pattern) answers it before any engine change.

## GPU-resident serving systems

### vLLM V1 / SGLang — what transfers is pricing, not machinery

Both assume weights never leave HBM and a static HBM pool; both hide
~ms of Python scheduling under GPU steps (vLLM async depth-2, SGLang
overlap-one-batch-ahead). On peregrine a tick is seconds of NVMe time —
that entire class is the closed 1.004× negative. PD disaggregation,
EP/EPLB over NVLink, and multi-worker routing are hardware-gated here
(designs already in [scale-out-design](scale-out-design.md)). The
transferable residue is three *pricing* ideas:

- **Selective, budgeted disk-KV promotion.** SGLang HiCache's
  `write_through_selective` (only persist past a hit-count threshold)
  and vLLM's `store_threshold` (min lookups before offload) +
  `max_load_tokens` (cap restore, recompute the tail). Peregrine's
  kvstore checkpoints every completed prefix ≥256 tokens (LRU trim,
  verified in `kvstore.rs`) — checkpoint writes compete with expert
  streaming for the same NVMe, including one-off prompts nobody
  re-reads. Transfer: demand-gated persistence + capped restore with
  recompute-tail (lossless: causal prefix KV is identical either way).
  Keep peregrine's exact-token verification; vLLM/HiCache trust block
  hashes, which peregrine has deliberately rejected everywhere.
- **Byte-priced speculation admission.** vLLM's adaptive verification
  (per-position survival-probability product, global budget) and
  SGLang's adaptive EMA (per-batch-size accept-length trackers,
  hysteresis, steps → 0 at high BS) are the GPU-priced forms. The
  peregrine form prices draft slots in *marginal unique expert bytes
  added to the tick union*: admit draft position *i* of request *r*
  iff expected accepted-token saving outweighs its marginal union
  bytes. This sits between the shipped `COLI_SPEC_CONF` floor and
  `COLI_SPEC_UNION_MAX` ceiling — the instrumented version of the
  tuning both already call for, and independently corroborated by
  AngelSpec's D-cut result already recorded in [todo](todo.md).
- **Gated cache-aware admission.** SGLang's LPM gating (only scan the
  queue when threatened reuse ≥1.5× capacity) and `uniboost` (bounded
  boost ∝ small uncached work, anti-starvation) are the disciplined
  forms; vLLM's cache-aware window is the same instinct weaker. For
  peregrine the metric must be estimated *uncached expert-union bytes*,
  and reordering only pays if it groups requests into shared-union
  ticks. Conditional: reject if bytes/request don't drop (the 1.004×
  lesson).

Other vLLM/SGLang items checked: RadixAttention/paged block tables —
peregrine's token-trie prefix + refcounted `Arc` prefix + block-grown
`KvBuf` already covers the local form, and peregrine's split-KV
bit-identity (impossible under paged attention) is strictly stronger
(see [todo §12](todo.md)). FP8 KV *kernel* speedups are Hopper+
tensor-core effects (SM86 falls back to weight-only in vLLM itself);
only the storage halving transfers (#9 below). Tree speculation
(EAGLE topk branches) expands the routed union here — must pass the
byte-pricing test, not be adopted at face value.

### TensorRT-LLM / LMDeploy

Wide-EP/EPLB (expert slots decoupled from IDs, hot experts replicated)
assumes all weights HBM-resident across NVLink — the opposite regime.
Two narrow residues:

- **Cold-page KV compression** (TensorRT-LLM, vendor blog: evicted KV
  pages stored at NVFP4, 0.56 B/value vs 2 B FP16; first/last tokens
  kept lossless in separate pages). Maps directly onto peregrine's
  disk KV tier: ~2–3.5× smaller checkpoints, fewer onboard bytes,
  decompress on the CPU/IO lane. Accuracy claim is vendor-only;
  flip-gate per layer slice before believing it.
- **TurboMind offline packing** (LMDeploy paper, author-run baselines):
  hardware-aware intra-expert INT4→fragment layout packed offline,
  dequant overlapped with MMA. Lossless and composable with streaming
  *if* strictly intra-expert (Louvain layout is inter-expert). But it
  only matters if dequant/GEMM is a material share of token time —
  profile first; while disk-bound the expected gain is ~zero.

### KV-tiering cluster (LMCache / Mooncake / Dynamo)

Cluster machinery (RDMA pooling, PD disaggregation, shared L3) is
single-node non-transfer. Two residues:

- **CacheBlend** (LMCache, EuroSys'25): reuse non-prefix KV chunks with
  selective recompute of ~5–18% of boundary tokens + RoPE realignment;
  2.2–3.3× TTFT on multi-chunk RAG, quality within ~0.02 F1 (paper).
  Peregrine's prefix cache is prefix-only; multi-turn/tool/RAG prompts
  interleave shared chunks non-prefix. Caveat: selective recompute is
  approximate, and MLA-latent behaviour is unverified anywhere found.
  Measure reuse potential on real traces before building.
- **Dynamo KVBM block lifecycle** (immutable hash-addressed blocks,
  async onboard/offboard states, Rust): a clean design template for
  peregrine's disk tier, not code to adopt. Its lesson is already
  half-learned: peregrine's kvstore LRU should gain demand counters
  (re-demanded-after-eviction, time-to-first-demand — vLLM's ARC-style
  observability) before any smarter policy.

## Ranked shortlist for peregrine

> **Status 2026-12-14 (implementation pass).** Six items landed behind their
> gates, all default-off and all bit-identical when off; one measurement item
> is blocked on a real checkpoint this box does not have, and its offline
> instrument shipped instead:
>
> | # | Item | Status |
> |---|---|---|
> | 1 | Byte-priced speculation | **Landed** — `COLI_SPEC_BYTEPRICE`, per-sequence `accept_ema`; `/metrics spec.byteprice_stops` |
> | 2 | Segmented warm cache (ghost admission) | **Landed** — `COLI_CACHE_GHOST`, probation segment + bounded ghosts |
> | 3 | Selective + budgeted disk-KV | **Landed** — `COLI_KV_STORE_MIN_DEMAND`, `COLI_KV_STORE_MAX_LOAD_TOKENS`, demand/redemand counters on `/metrics` |
> | 4 | Residency-gated O_DIRECT | **Landed (report-ready, automation opt-in)** — `COLI_DIRECT_AUTO`; `model_bytes` wired from load-time `routed_expert_bytes` |
> | 5 | Two-phase sub-expert fetch | **Instrumented, not built** — `COLI_DEAD_MEASURE` reports the dead fraction; the gate that decides it |
> | 6 | Calibrated mixed-bpw requant | **Tooling unchanged, gate still owed** — needs a checkpoint; `peregrine-replay` now prices the graded variant offline |
> | 7 | CacheBlend non-prefix reuse | Not started (MLA/RoPE unverified; measure prefix-hit rate first) |
> | 8 | Graded cold-expert fetch | **Priced offline** — `peregrine-replay` prints the threshold curves |
> | 9 | FP8 / cold-page KV storage | **Landed (f8 KV)** — `COLI_KV_DTYPE=f8`, saturating e4m3 encoder, flip-gate named |
> | 10 | Structured-output masking | **Landed** — `response_format: json_object` with per-token automaton; `json_schema` refused with 400 |
>
> Full gate state: `cargo test --workspace` 1123 passed / 0 failed,
> `scripts/audit-bad-patterns.sh --strict` OK, clippy and fmt clean.

Lossless / output-neutral first (no flip-rate gate needed), then lossy
(flip-gated), then operability. Each names its seam and its kill test.

### Lossless

1. **Byte-priced speculation admission** (vLLM adaptive verification +
   SGLang adaptive EMA + AngelSpec D-cut). Seam: draft-row admission in
   `peregrine-serve/src/batch.rs`, between `COLI_SPEC_CONF` and
   `COLI_SPEC_UNION_MAX`; price = marginal unique expert bytes.
   Measure: unique reads/token and accepted tokens/GB vs the current
   +37%/−22% baseline across B∈{1,4,16}. Risk: confidence
   miscalibration per workload class — per-(source, BS) EMA trackers.
2. **Segmented warm cache with ghost admission** (PowerInfer-2 regions
   + HOBBIT LHU cost-weighting + TinyLFU ghosts). Seam:
   `peregrine-io/src/warmcache.rs` — probationary segment (admit on
   second touch / ghost hit), evict by reload-byte-weighted priority,
   protected hot segment. Measure offline first: replay simulator over
   existing `dump-routes` traces, disk GB/token at fixed RAM vs current
   policy; fit on one workload family, validate on another. Risk: low
   (no accuracy path); wire-weights overfitting is the failure mode.
3. **Selective + budgeted disk-KV** (HiCache selective write, vLLM
   `store_threshold`/`max_load_tokens`). Seam: `kvstore.rs` write path
   + admission restore in `batch.rs`; add demand/re-demand counters to
   `/metrics` first (cheap, tells you the threshold). Measure: TTFT
   full-restore vs capped-restore+recompute-tail, and checkpoint-write
   interference on concurrent expert streaming. Risk: threshold
   misfires; SSD wear. Keep exact-token verification.
4. **Residency-gated O_DIRECT choice** (llama.cpp #33698 boundary
   measurements). Seam: lane selection in `peregrine-io/src/ring.rs`
   driven by `iotune.rs` + a measured residency ratio
   (mincore/MemAvailable∧cgroup, per phase). Measure the ratio first
   as telemetry; only then automate. Risk: crossover is rig-dependent
   (VM vs bare-metal disagree on record) — never hardcode 1.2×.
5. **Two-phase sub-expert fetch, lossless half** (PowerInfer-2 bundle).
   Seam: expert region layout in `peregrine-core` safetensors +
   streaming claim order in `concurrent.rs`. Prereq is an offline
   measurement: dead-intermediate fraction per expert on GLM-5.2 via a
   `calib-capture`-style activation hook. If dead fraction ≈ 0, drop
   the idea here; #8's lossy half is separate.

### Lossy — flip-rate gate is the price of admission

6. **Run the calibrated mixed-bpw night** (llama.cpp imatrix/target-bpw,
   EXL2 minimax). No new tooling needed to start: pooled-calibration
   weighted int3-g64 is code-complete (`requant.rs --calib`,
   `quant_i3_g64_weighted`) and was shelved 2026-08-16 for scheduling,
   not on evidence. Measure: flip-rate vs int4 source on the standard
   512-position corpus, then bytes/token from the byte ledger. Kill
   criterion already exists (FLIP_MAX). If weighted int3 passes where
   RTN failed (0.447), per-tensor bpw allocation (EXL2 objective) and
   IQ-format decoders become the follow-on research project.
7. **CacheBlend-style non-prefix reuse** (LMCache). Seam: disk KV tier
   in `kvstore.rs`/`batch.rs`. Prereq: measure non-prefix chunk reuse
   potential on real multi-turn traces (if prefix hits already cover
   the workload, expected gain is small). Risk: MLA/RoPE unverified;
   selective recompute is approximate → flip-gate, held-out corpus.
8. **Graded cold-expert fetch** (HOBBIT T1 tier only, on cache miss,
   never skip). Seam: streaming lane in `concurrent.rs`. Prereq:
   offline trace replay — cumulative-gate byte-savings curve on
   GLM-5.2 + simulated flip-rate across thresholds. Risk: high;
   overlaps the closed int2 negative in spirit and HOBBIT's evidence
   is FP16-base. Kill if savings <10% of disk bytes at any gated
   threshold.
9. **FP8 / cold-page KV storage** (vLLM measured storage effect;
   TensorRT-LLM cold pages). Seam: `KvDtype` extension in
   `attention.rs` + versioned kvstore format; layer-slice skip lists.
   Measure: flip-rate per layer group, tokens retained per MB,
   restore onboard bytes/time. Reject any slice failing the gate.
   (vLLM's FP8 *kernel* wins do not transfer to SM86 — storage only.)

### Operability (zero bytes/token, labelled as such)

10. **Structured-output masking** (xgrammar/llguidance). Peregrine's
    `ChatRequest` has no `response_format` field (verified) — JSON-schema
    requests are silently non-compliant while tool calls are bridged by
    hand. A Rust-native backend (llguidance) with a schema-hash mask
    cache; mask must also constrain draft acceptance under
    `COLI_DRAFT`. Measure: schema TTFT incl. compile, invalid-JSON
    rate, accept-rate change. Ranked here because it is API
    correctness, not throughput.

Profiling-gated, probably-no: TurboMind-style offline packing and
KT-style tokens-per-expert kernel dispatch — build only if a token-time
split (SSD-wait / dequant / GEMM) shows ≥15% post-arrival compute.
Hardware-gated, unchanged: multi-GPU EP/EPLB, PD disaggregation, GDS —
designs in [scale-out-design](scale-out-design.md); nothing in this
survey changes their seams.

## Explicit non-transfers

| Mechanism (source) | Why not |
|---|---|
| Async/overlap scheduling, CUDA graphs for launch overhead (vLLM, SGLang) | Hides ms of Python under GPU steps; peregrine ticks are seconds of disk — the closed 1.004× class |
| Static HBM pool sizing (`gpu_memory_utilization` etc.) | Assumes weights never move; peregrine's economics are the opposite |
| TP/PP/DP/EP, DeepEP, EPLB, PD disaggregation (SGLang/TRT-LLM/Mooncake) | Multi-GPU/cluster; hardware-gated, seams already designed |
| Hash-trusted KV identity (vLLM block hash, HiCache L3 page hash) | Peregrine's exact-token compare is strictly safer and costs RAM compares, not reads — keep |
| FP8 attention kernel speedups (vLLM measured) | Hopper/Blackwell tensor cores; SM86 falls back to weight-only in vLLM itself |
| Expert skipping / deferred experts / 6-of-8 selection (HOBBIT T2, KT) | Peregrine's measured route-pruning negative (21–28% flips) |
| CPU/GPU compute placement splits (Fiddler, PowerInfer, llama cpu-share) | Closed split-GEMM negative when timing-derived; fixed load-time placement is #5-in-list territory only via the replay tuner |
| AMX kernels, NUMA matrix duplication (KT) | No AMX on target host; multi-socket only |
| Adopting TRT-LLM/LMDeploy/MLC/TGI as a base | Wrong residency assumptions, or archived (TGI Mar 2026, ExLlamaV2) |

## Claims hygiene

- **Merged + measured (boundary contested):** llama.cpp O_DIRECT
  pipelining (#33698) — wins ≫RAM agreed by maintainer and third-party
  sweeps; crossover ≥1.4× disagreed.
- **Paper-measured, other hardware:** HOBBIT (Mixtral/Phi-MoE, 4090/Orin;
  expert loading 85–95% of layer time), PowerInfer-2 (phones/UFS),
  CacheBlend (Llama-family GQA), Mooncake FAST'25 (simulation caveat on
  long-context gains).
- **Vendor/author-run only:** all KT throughput tables; TRT-LLM
  cold-page accuracy; LMDeploy/TurboMind headlines vs author-run
  baselines; LMCache MP-mode TTFT; SGLang large-scale EP (authors flag
  in-distribution EPLB and 2–5 s TTFT).
- **Blog-graph, no tabulated setup found:** vLLM V1 1.7×, tiered
  offloading >2×, HiCache 3×/2× transfer claims, SGLang EAGLE table.
  Treat as unverified until a repro script is run.
- **Unverified anywhere found:** CacheBlend on GLM-5.2 MLA latents;
  HOBBIT code availability; graded-fetch safety on an INT4 base.

## Suggested order of attack

1. **Offline warm-cache replay simulator** (#2) over existing traces —
   cheapest, decides segmented/ghost/LHU design before engine changes.
2. **Calibrated int3-g64 flip gate** (#6) — the shelved measurement
   night; tooling exists, one overnight run answers it.
3. **Byte-priced speculation counters** (#1) — marginal-union-bytes per
   draft position on `/metrics` alongside existing spec counters;
   admission rule after the counters prove the price varies.
4. **kvstore demand counters → selective write** (#3) — counters first,
   threshold second; both small.
5. **Residency-ratio telemetry** (#4) — report-only until the crossover
   on this box is measured cold and warm.
6. **Dead-intermediate fraction** (#5) — activation-capture offline;
   gates both two-phase fetch and any graded-fetch follow-on (#8).

## Sources

Accessed 2026-12-14. Primary only; vendor items flagged in-line above.

- llama.cpp: MoE cache docs
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/moe-cache.md>;
  O_DIRECT pipelining <https://github.com/ggml-org/llama.cpp/pull/33698>,
  predecessor <https://github.com/ggml-org/llama.cpp/pull/33490>,
  motivating issue <https://github.com/ggml-org/llama.cpp/issues/29130>;
  disk streaming (open) <https://github.com/ggml-org/llama.cpp/pull/25294>,
  PoC <https://github.com/ggml-org/llama.cpp/discussions/23324>,
  slot-pool RFC <https://github.com/ggml-org/llama.cpp/discussions/28248>;
  quantize/imatrix <https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md>;
  server <https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md>
- KTransformers: <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/kt-kernel/README.md>,
  AMX <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/AMX.md>,
  placement table <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/experts-sched-Tutorial.md>,
  DeepSeek tutorial <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/DeepseekR1_V3_tutorial.md>,
  GLM-5.2 tutorial <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/GLM-5.2-Tutorial.md>,
  prefix cache <https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/prefix_cache.md>
- ExLlamaV2 (archived): <https://raw.githubusercontent.com/turboderp-org/exllamav2/master/README.md>
- vLLM: prefix caching <https://docs.vllm.ai/en/stable/design/prefix_caching/>,
  V1 blog <https://vllm.ai/blog/2025-01-27-v1-alpha-release>,
  KV offloading <https://docs.vllm.ai/en/stable/features/kv_offloading_usage/>,
  tiered offloading blog <https://vllm.ai/blog/2026-09-10-tiered-kv-offloading>,
  scheduler config <https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/>,
  speculative decoding <https://docs.vllm.ai/en/stable/features/speculative_decoding/>,
  adaptive verification <https://docs.vllm.ai/en/stable/features/speculative_decoding/adaptive_verification/>,
  FP8 KV <https://vllm.ai/blog/2026-04-22-fp8-kvcache>,
  structured outputs <https://docs.vllm.ai/en/latest/features/structured_outputs/>
- SGLang: RadixAttention <https://www.lmsys.org/blog/2024-01-17-sglang/>,
  HiCache design <https://docs.sglang.ai/advanced_features/hicache_design.html>
  and blog <https://www.lmsys.org/blog/2025-09-10-sglang-hicache/>,
  v0.4 overlap blog <https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/>,
  hyperparameter tuning <https://docs.sglang.ai/advanced_features/hyperparameter_tuning.html>,
  speculative decoding <https://docs.sglang.ai/advanced_features/speculative_decoding.html>,
  adaptive speculative <https://docs.sglang.ai/advanced_features/adaptive_speculative_decoding.html>,
  large-scale EP blog <https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>,
  PD disaggregation <https://docs.sglang.ai/advanced_features/pd_disaggregation.html>
- TensorRT-LLM <https://github.com/NVIDIA/TensorRT-LLM>; LMDeploy/TurboMind
  <https://arxiv.org/abs/2508.15601>; LMCache <https://github.com/LMCache/LMCache>;
  Mooncake <https://github.com/kvcache-ai/Mooncake>; Dynamo
  <https://github.com/ai-dynamo/dynamo>
- HOBBIT <https://arxiv.org/abs/2411.01433>; MoE-Infinity
  <https://arxiv.org/abs/2401.14361>; PowerInfer-2 <https://arxiv.org/abs/2406.06282>;
  Fiddler <https://arxiv.org/abs/2402.07033>; MoE-Lightning
  <https://arxiv.org/abs/2411.11217>
- TGI archived: <https://huggingface.co/docs/inference-endpoints/en/engines/tgi>
