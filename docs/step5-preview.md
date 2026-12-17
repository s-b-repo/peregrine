[« Docs index](README.md)

# Step 5 Preview (StepFun)

Native support for StepFun's Step 5 Preview (`model_type: step5`,
`Step5ForConditionalGeneration`): a 92-layer, 4096-hidden sparse MoE with a
narrow-but-deep layout. This page is what the engine runs, what it refuses, and
how the pieces are verified.

## What the checkpoint is

| Property | Value |
|---|---|
| Layers / hidden | 92 / 4096 |
| Attention | 64 query heads, 4 KV heads, head dim 192, per-head output gate, Q/K RMS norm |
| Attention schedule | 3 sliding-window lanes (512-token window, full-head RoPE, θ=10⁴) then 1 Sparse GQA lane (64-dim RoPE, θ=10⁶) — 69 SWA + 23 CSA |
| Feed-forward | 352 routed experts, top-8, + 1 shared expert (1536); layers 0, 1, 2 and 91 are dense FFN (13824) |
| Router | sigmoid over FP32 logits, selection-only correction bias, `moe_router_scaling_factor`, **no renormalization** |
| Vocabulary | 128896, untied embedding and output head |
| MTP | 3 extra prediction layers (present in the checkpoint, not loaded here) |
| Multimodal | the release also carries a vision tower; this engine runs the language backbone |

`Arch::Step5` is detected on `model_type` alone — never guessed from field
presence — so an unrelated checkpoint fails loudly instead of loading as the
wrong math. The multimodal wrapper's nested `text_config` is unwrapped
automatically; a flat text-only export parses identically.

## Sparse GQA: the region-merge indexer

The full-attention lanes do not score every past key. Instead:

1. Each position's hidden state is projected to indexer key space
   (`index_key_proj`, then a per-head RMS norm).
2. Positions are pooled into `indexer_region_size`-token **regions** (8 in the
   checkpoint) by mean-pooling their keys.
3. Each of the `indexer_num_groups` provider groups (4) scores the regions with
   its own `indexer_num_heads` (16) query heads and keeps its own top
   `indexer_topk_regions` (512) regions.
4. Attention reads token-level K/V **inside** the selected regions — plus the
   query's own, still-incomplete region, which is always admitted.

Consequences the implementation preserves:

- **Different KV groups read different history.** The group's selection is
  applied per query head through that head's KV group.
- **Selection is deterministic.** Scores are computed in f32 with a fixed
  accumulation order, and the top-k uses the same index tiebreak as the softmax
  router, so thread count cannot change the admitted set.
- **The indexer's keys are not the KV cache's keys.** The cache stores the
  *rotated, normed* K rows; the indexer needs the *projected* hidden states. The
  model therefore carries one extra per-layer key cache, appended in forward
  order, cleared with the sequence.

## The router

`sigmoid(logit)` in FP32 (accumulated in f64 on the host), top-k by the
**biased** score, weights taken from the **unbiased** sigmoid and renormalized
over the top-k, then scaled by `moe_router_scaling_factor`. The correction bias
is a load-balancing nudge: it changes which experts run, never the gate weights
applied to their output. There is no `norm_topk_prob` step.

## What is supported

- Single-stream CPU inference: `generate`, `forward_step`, `forward_hidden`,
  `teacher_forcing`.
- Both attention lanes (windowed and sparse), and both feed-forward shapes
  (dense FFN and routed MoE + shared expert).
- Chunked prefill and token-at-a-time decode are **bit-identical** — the
  property `generate` depends on (`step5_tiny_model_loads_and_decodes…`).
- Resident and on-demand (streamed) routed experts produce the same tokens.

## What is refused, and why

Each of these fails with a `step5:`-prefixed error naming the capability,
rather than running a degraded path:

| Path | Reason |
|---|---|
| Batched / concurrent serving | The per-sequence indexer key cache has no multi-sequence rollback wired yet |
| MTP / speculative decoding | The checkpoint's three MTP layers are not loaded; greedy stays plain greedy rather than mis-verified |
| RLM recursive replay | Region selection is not replayable |
| GPU lanes | The Step5 forward never consults them — CPU-only, no silent fallback |
| Image inputs | The engine runs the language backbone; refusing is safer than dropping the pixels silently |

## Running one

Point the engine at an imported directory exactly as for the other
architectures — `config.json` declares `step5` and the rest follows:

```bash
peregrine --model /path/to/step5 --prompt "..." --max-new 64
```

A model with 600B total parameters needs the expert-streaming lane to fit in
RAM: `COLI_STREAM=1` holds the non-expert weights resident and streams routed
experts per forward. The Qwen4-style demand path applies unchanged
(`moe_forward_step5` takes the same resident/demand split).

## Importing the real checkpoint

`peregrine-import-step5` converts the HF FP8 (or BF16) release
(`stepfun-ai/Step-5-Preview[-BF16]`) into a peregrine container:
FP8 block-dequantized fused experts split per-expert and requantized int4,
head-wise gate expansion into the packed q_proj, indexer projections
widened to F32, config translated (layer-type spellings, the 0-indexed →
1-indexed `moe_layer_list` shift). Mapping details and deliberate skips are
documented at the top of `crates/peregrine-tools/src/step5_import.rs`;
the conversion is verified end-to-end on a synthetic HF fixture
(`synthetic_hf_step5_imports_loads_and_tracks_sources`).

`scripts/download-step5-convert.sh` runs the full 635 GiB FP8 download as a
disk-bounded, resumable shard-by-shard pipeline (download → convert →
delete source; peak ≈350 GiB). At the ~3.4 MB/s sustained bandwidth
measured from Hugging Face on the reference box that is ~52 h of transfer
plus conversion — start it and let it run; progress is in
`step5-work/pipeline.log`, and re-running resumes where it stopped. The
finished container lands in `step5-work/peregrine-step5/`; serve it with
`COLI_STREAM=1`.

## How it is verified

`crates/peregrine-model/src/step5_tests.rs`, on a tiny fixture that exercises
every mechanism at toy dims (`testkit::build_tiny_step5_model`):

- **config parsing** — the wrapper nesting, the 3:1 schedule, the dense-layer
  partition, the sigmoid-router fields that must *not* be read as GLM's, plus
  four hostile-config rejections (top-k over the expert count, a non-divisible
  KV-head count, an absurd indexer selection, a dense-layer list naming a
  nonexistent layer).
- **the sigmoid router** — biased selection, unbiased weights, renormalization,
  no NaN under underflow.
- **the region indexer** — each group keeps its top-k regions, the current
  region is always admitted, and the position list is sorted and deduplicated.
- **the plan bucketing** — batch-union order, one row per (position, expert).
- **end-to-end** — the tiny model loads, decodes deterministically across two
  instances, reproduces chunked-prefill bit-exactly through stepwise decode, and
  agrees between resident and streamed experts.

## Benchmarks

`crates/peregrine-model/examples/step5_bench.rs` benches the mechanisms on
generated fixture containers (tiny shipped fixture, or the bench-scale
`testkit::bench_step5_cfg_json`): teacher-forcing throughput, prefill vs
decode split, chunked-vs-stepwise forward, context growth, resident vs
streamed timing, and the batched-serving refusal. Latest run:
[`bench-data/2026-12-14-step5/`](../bench-data/2026-12-14-step5/summary.md) —
including a finding that record carries: at bench scale (not tiny dims)
resident and streamed experts deterministically diverge from position 263
on; that discrepancy is **not** yet explained or fixed (see the summary).