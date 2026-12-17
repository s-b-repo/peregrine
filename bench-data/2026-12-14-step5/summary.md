# Step 5 Preview benchmark — 2026-12-14

## What was benched (and what was not)

No real Step5 checkpoint exists on this machine (600B-parameter model; no
imported container anywhere on disk — searched). The benchmark therefore
runs the **generated fixture container** at two scales via the new
`crates/peregrine-model/examples/step5_bench.rs`:

- `tiny`: the shipped `testkit::build_tiny_step5_model` fixture
  (hidden 8, 4 layers, vocab 32) — mechanism smoke at toy dims.
- `bench`: `testkit::bench_step5_cfg_json` (hidden 512, 8 layers,
  16 experts top-4, vocab 4096, 3:1 SWA:CSA with region indexer).

These numbers price the Step5 *mechanisms* (sigmoid router, region-merge
indexer, dense/sparse FFN split, chunked vs stepwise prefill, resident vs
streamed experts, context growth). They do **not** project to the real
checkpoint's tok/s — set against a real container when one is imported.

Run: `cargo run --release -p peregrine-model --example step5_bench -- [bench|tiny] [reps]`
(medians; provenance in `BUILD.txt`; raw output in `results.txt` /
`results-tiny.txt`; whole-binary wall/RSS in `run.stat`).

## Results (bench scale, medians of 5)

| Measurement | Median | Derived |
|---|---|---|
| Build fixture | 1.82 s | — |
| Load resident | 37 ms | — |
| Teacher forcing, 512 tok | 3.03 s | ~169 tok/s forward |
| Generate 512×1 (prefill) | 2.96 s | ~5.8 ms/prefill token at ctx 512 |
| Generate 512×32 | 3.29 s | decode marginal ≈ (3290−2964)/31 ≈ **10.5 ms/tok (~95 tok/s)** at ctx ~512 |
| Forward hidden chunked 256 | 1.32 s | ~193 tok/s |
| Forward hidden stepwise 256 | 2.26 s | ~113 tok/s — chunked is **1.7×** stepwise |
| Generate ctx64×16 | 0.43 s | prefill-dominated |
| Generate ctx256×16 | 1.47 s | |
| Generate ctx1024×16 | 6.89 s | prefill-dominated |
| Load streamed | 18 ms | — |
| Streamed generate 256×16 | 1.53 s | ≈ ctx256 resident (1.47 s), ~+5% (but see finding 2) |

(An earlier pre-fix run measured ~19 tok/s decode: the fixture then had
layer 7 as MoE under the old first_dense-prefix rule; the real Step5
partition makes it dense, which is both cheaper and correct — see
finding 3.)

Tiny scale for contrast: teacher forcing 512 in 18.7 ms (~27k tok/s);
chunked/stepwise ratio there is ~5× (7.5 ms vs 38.8 ms) — per-token call
overhead dominates at toy dims, matmul at bench dims.

## Findings beyond timings

1. **Batched serving refusal confirmed live** on Step5:
   `step5: batched / concurrent serving (per-sequence indexer key caches
   have no multi-sequence counterpart yet) is not supported`. Matches
   `docs/step5-preview.md`.
2. **Resident ≠ streamed at bench scale (correctness finding).** At tiny
   dims they agree (as the step5 tests pin). At bench dims both streamed
   modes (concurrent ring lane and `COLI_STREAM=demand`) diverge from
   resident deterministically (repeat runs identical): first differing
   hidden state at position **263** (max abs diff 1.5e-2 vs scale 0.67 —
   gross, not float dust), first differing argmax shortly after. Not
   prefetch (identical with lookahead knobs off), and position 263 is
   invariant across fixture weight draws — a structural boundary
   (indexer region 32 completes at 264 rows), not data-dependent. The
   mechanism is not yet isolated (streamed expert bytes vs indexer
   selection at region completion are the candidates). The shipped
   step5 tests assert resident≡streamed only at tiny dims; this needs a
   scaled fixture test and a fix in the streamed path for Step5.
3. **Loader partition bug found and fixed by this benchmark.** The
   FFN dense/MoE choice derived from a `first_dense` prefix rule, but
   real Step5's last layer (91) is dense-FFN *and* a CSA lane — it would
   have loaded through the MoE branch and failed on missing expert
   tensors. Loader (+ builder, + streamed-load expert check) now honor
   `Step5Cfg.dense_layers`. The tiny fixture masked this (its only dense
   layer is layer 0).
4. Chunked prefill beats stepwise 1.7× at bench scale even though both
   are bit-identical (asserted continuously by the step5 test suite).

## Reproduce

```bash
cargo run --release -p peregrine-model --example step5_bench          # bench scale, 3 reps
cargo run --release -p peregrine-model --example step5_bench -- tiny  # shipped tiny fixture
```
