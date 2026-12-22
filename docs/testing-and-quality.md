[« Docs index](README.md)

# Testing & quality gates

**1103 tests listed (18 ignored), 0 clippy warnings, 0 audit hits** (debug
+ release), plus a strict bad-patterns audit. This page is what to run, what
each gate enforces, and the correctness philosophy behind the test suite.

## The gates

```bash
cargo test --workspace                     # 1103 tests listed, CPU-only, no GPU needed
cargo clippy --workspace --all-targets     # 0 warnings (the documented baseline was 3)
scripts/audit-bad-patterns.sh --strict     # panic / UB / suppression / Cargo gate (CI)
scripts/audit-reachability.py --list       # [R] shipped-but-unreachable pass
scripts/test-aarch64.sh                    # CPU kernels as real ARM code under qemu
cargo check --features cuda --all-targets -p peregrine-model -p peregrine-cuda
cargo test -p peregrine-cuda --features cuda   # GPU-gated tests (NVIDIA host only)
```

`test-aarch64.sh` is the one gate that needs setup beyond the toolchain
(`rustup target add aarch64-unknown-linux-musl` plus a `qemu-aarch64` binary),
and it is the only thing standing between the NEON kernels and shipping on
reasoning: the scalar path is the token-exactness anchor, and a SIMD kernel that
disagrees with it produces wrong tokens rather than a crash. See
[portability.md](portability.md).

Run all of them after any change to the streaming, scheduler, or serve paths.

`--all-targets` on the `cuda` check is not optional: without it `cargo check` skips
test targets, so a signature change can leave the `#[cfg(all(test, feature = "cuda"))]
modules uncompilable while the check still reports success. That is exactly how the
`GpuTier::build` call sites in `gpu.rs` went stale. It does not link (no `nvcc` needed),
so it runs anywhere.

## Correctness philosophy

The suite is built around **bit-identity anchors** rather than tolerances:

- **Scalar kernels are the reference.** The scalar integer-dot kernels are
  the token-exactness reference; AVX2/AVX-VNNI variants are checked
  bit-for-bit against them (accumulation order is controlled via `std::arch`,
  never `portable_simd`).
- **Parallel == serial, exactly.** The `peregrine-par` pool is bit-identical
  to serial execution (`f32::to_bits`-exact tests) for rmsnorm, resident MoE,
  per-row attention, and every matmul — fixed-order reduces make this
  possible.
- **Concurrent == sequential.** Deterministic position-keyed reduce, so lane
  interleaving cannot change the result. The production 3-lane path
  (`peregrine-model/concurrent.rs`) is covered at the attention level by
  `batched_matches_sequential`.
- **Streamed == production, across engines.** `peregrine-sched`'s
  `streamed_matches_the_production_concurrent_path` (2026-08-06) runs
  `moe_streamed` and `moe_forward_concurrent` over **the same container bytes**
  — this crate's `DiskQt`s are built from `SafeTensors::region`, the same
  triples `concurrent.rs`'s private `tplan` uses — with the router passed to
  both, so routing is identical by construction and only the expert path is
  compared. This is the check that gives the two-lane ancestor a reason to stay
  in the workspace; before it, nothing compared the two implementations.
  Tolerance, not bits: the lanes accumulate in different orders and `f32 +=` is
  not associative. That crate's older `concurrent_matches_sequential` compared
  `moe_streamed` against the **resident** reference while reading as if it were
  the cross-engine check; it is now `streamed_matches_the_resident_reference`.
- **Chunked == whole.** Chunked prefill is bit-identical to whole-prompt
  prefill (`engine_chunked_prefill_matches_reference`).
- **Adaptive knobs are bit-identical when off.** Almost all are also
  correctness-neutral when on — they may change latency or residency, never
  token values. **Ten deliberate exceptions:**
  - `COLI_ROUTE_MIN_SHARE` drops routed experts carrying a negligible share of the
    gate mass, which removes a real (if small) term from the MoE sum. It is off by
    default, and it is gated by `Model::prediction_flip_rate` rather than by an
    equality assertion, because a lossy change fails every bit-identity anchor by
    construction. `COLI_GATE_STATS` is how to size it before enabling it.
  - `COLI_MLA_ABSORB` swaps the dense attention reconstruction for weight
    absorption. The two are algebraically equal but not numerically identical:
    dense pushes the cached latent back through the quantized `kv_b`, absorb folds
    that weight into the query instead. `absorb_approximates_dense` bounds *one
    call* at 10% relative; end-to-end that difference compounds through the stack,
    and it has not been measured on a real checkpoint. Off by default, and its
    test asserts only what is verifiable — inert when unset, genuinely wired when
    set — rather than an invented closeness bound. **It did not reach the batched
    decode path until 2026-08-03**: `forward_layer_batched` called an absorb-only
    core unconditionally, so a served request ran its prefill dense and every
    decode token absorbed — two numerically different cores inside one response,
    whatever the knob said. The dense core now takes per-row cache owners, and
    `batched_decode_honours_the_absorb_knob_and_defaults_to_dense` asserts the
    documented contract from both sides: at the default, batched decode is
    bit-identical to the single-sequence decode; with the knob set, it differs.
  - `COLI_KV_DTYPE=f16` stores the KV latents rounded, halving resident KV
    exactly. Unlike the two above, its cost is *bounded by construction* on the
    absorb path — the latent is dotted in f32, so the error is f16's own
    precision (1.8e-4 measured) — while the dense path measures ~100× worse,
    1.7e-2. That gap is **not** f16: `kv_b.apply_vec` quantizes activations to
    int8 at `amax / 127`, so a perturbation that moves a row's maximum rescales
    the whole grid. Recorded as a per-core tolerance in
    `f16_kv_halves_the_bytes_and_tracks_f32_closely`, which also asserts the two
    dtypes *do* differ — a lossy knob whose test would pass unchanged if the
    knob did nothing is not testing the knob.
  - `COLI_DSA` runs the lightning indexer, so each query attends the top
    `index_topk` cached keys instead of all of them. **Inert two ways, both
    asserted bit-exact**: with no indexer in the checkpoint there is nothing to
    run, and at or below `index_topk` cached positions the selection is the
    identity, so the scoring pass is skipped rather than run and discarded
    (`dsa_is_inert_without_an_indexer_and_below_index_topk`). Above the
    threshold it changes token values, and
    `dsa_selects_a_subset_once_context_exceeds_index_topk` asserts that it
    *does* — a sparse-attention flag whose test would pass unchanged if
    selection did nothing is not testing selection.
  - `COLI_CUDA_FUSED_REDUCE` accumulates GPU-resident experts on the device
    instead of in the host reduce. Nothing is dropped or approximated — the same
    products are summed — but they are summed in a different **order**: GPU
    experts among themselves first, then the CPU lane's contributions, instead of
    interleaved in batch-union order. `f32 +=` is not associative, so that is a
    real difference in the low bits. What it must *not* be is unstable, and that
    is the assertion: `fused_reduce_is_bit_stable_across_repeats` runs identical
    input three times and requires identical bits, which is the test an atomic
    scatter fails while every tolerance-based test around it keeps passing.
  - `COLI_CUDA_AUTOTUNE` selects among three WMMA fragment shapes for the W4A16
    arm. All three share `K = 16` and the same k-loop, so identical per-element
    sum order is *expected* — but that is reasoning about hardware reduction
    order, not a measurement, and nothing has run on a GPU here to check it.
    Listed as an exception because the honest status is "unverified", not
    "verified equal".
  - `COLI_DRAFT_SAMPLED` extends speculation to temperature > 0 via rejection
    sampling. The emitted **distribution** is exactly the request's own —
    `sampled_speculation_emits_the_requests_own_distribution` asserts it over
    40 000 draws against the sampler's own transform — but the emitted
    **sequence** is not what the same seed produces unspeculated, because the
    accept path draws two uniforms per draft where plain decode draws one per
    token. A distributional guarantee is not a reproducibility guarantee, and a
    caller pinning outputs by seed would see different text with nothing
    erroring. `COLI_CUDA_GRAPH` and `COLI_GPU_TIER_SWAP`, by contrast, are *not*
    on this list: the first replays the same kernels with the same arguments in
    the same order, and the second only changes which experts are resident.
  - `COLI_GPU_DENSE` places a dense model's MLP weights in VRAM and computes
    them there. It belongs here for the **opposite** reason to most of this
    list: the device path is *more* accurate, not less — measured rms 1.1e-7
    against the CPU path's 3.0e-3 at decode, because the CPU path quantizes
    activations to int8 and the device path stays in f32. Which layers are
    resident therefore changes the tokens produced. Left unset, the tier takes
    whatever fits in free VRAM, so placement depends on whatever else holds the
    card and two boots of one container can differ; `COLI_GPU_DENSE_LAYERS`
    pins the count, and **any measurement arm must pin it** or the comparison
    is not repeatable. Note that `COLI_GPU_TIER_SWAP` above is *not* on this
    list while this is: swapping which experts are resident does not change how
    they are computed, and this does.
  - `COLI_ACT_F32` computes quantized matmuls against f32 activations instead
    of the int8 ones `qrow_i8` produces. Same weights, more accurate
    activations — again a trade in the accurate direction, and again a change.
    Latched in a `OnceLock`, which is safe only because its one harness
    (`peregrine flip-rate --candidate-env`) runs each arm in its own process;
    that is the same latch that would make a serving-knob A/B vacuously compare
    an arm against itself.
  - **A requantized checkpoint** (`peregrine-requantize`) changes token values by
    existing, not by being toggled, so it has no knob row. int4 → int2 is a double
    quantization; measure it with `prediction_flip_rate` against the source
    container rather than assuming the halved bytes are free.

    **How to actually run that** (wired 2026-08-08 — before then the converter
    told operators to measure a thing no binary could):

    ```bash
    peregrine flip-rate <source-dir> <candidate-dir> --text sample.txt --tokens 512
    ```

    It loads the two containers **one at a time** — two streaming loads would put
    two warm caches against one page cache and measure the slower container while
    the faster one evicted it. `--text` tokenizes with the *source* container's
    `tokenizer.json`; without it the run uses uniform-random ids and says so
    loudly, because a flip rate over ids the model never saw in training is a
    harness smoke test, not a quality figure.

    **Pick `--tokens` large.** The gate runs under teacher forcing — one forward
    over the whole prompt, one argmax per position — and the bytes read are the
    routed *union*, which saturates: at top-8 over 256 experts a 128-position
    forward already touches ~98 % of the container, so 512 positions cost ~2 %
    more bytes than 128 and buy 4× the statistics. Reading this as a per-token
    cost is what made an available measurement look hardware-blocked for a day.

    Top-1 agreement on one text is a **floor** on quality, not a summary: a
    container can hold argmax everywhere and still shift the distribution
    underneath.
- **Format round-trips.** Config / safetensors index / QT formats / dtype
  round-trips; zstd and kblock layouts decode byte-identically;
  `apply_layout_is_bit_identical` gates the physical checkpoint rewrite with
  teacher-forcing equality.
- **io_uring reads and writes validated byte-for-byte vs `pread`/`pwrite`** —
  *when the harness can run them.* Every such test returns `Ok(())` on a kernel
  without io_uring or a filesystem that rejects O_DIRECT (tmpfs, overlayfs, many
  CI containers), and `cargo test` swallows the `eprintln!` skip notice without
  `--nocapture`. For the read tests nothing asserts that at least one of them
  executed, so a green run is still compatible with that half of the story never
  having been exercised — check it explicitly on any machine you intend to trust
  the claim on.

  The **write** tests added with the write/fsync opcodes close that hole for
  themselves: `COLI_REQUIRE_URING=1` turns a skip into a failure, so
  `COLI_REQUIRE_URING=1 cargo test -p peregrine-io` proves the ring path really
  ran rather than merely not failing. Verified on the cortix box (kernel 7.1):
  all six execute. Extending the same gate to the read tests is the obvious
  follow-up.
- **Tokenizer parity.** Id-for-id equality with the HF `tokenizers` oracle
  over an edge-case corpus (`crates/peregrine-serve/tests/tokenizer_parity.rs`).
  The HF crate is also a **runtime dependency** of `peregrine-serve`: ByteLevel
  BPE goes through gigatoken, other `tokenizer.json` formats through the HF
  fallback lane (`TokenBackend::HuggingFace` in `serve/src/tok.rs`).
- **The lossy-container gate, gated itself**
  (`crates/peregrine-tools/tests/flip_rate_gate.rs`). `prediction_flip_rate` is
  the repo's only non-equality check, which makes it the one gate whose
  *sensitivity* a passing suite cannot demonstrate: a flip rate stuck at 0.000
  would be indistinguishable from a lossless conversion and would license a
  container on a broken measurement. So both directions are asserted — a
  container against itself must flip nothing, and a deliberately lossy
  requantization must flip something.
- **The engine report follows dispatch, not the environment**
  (`crates/peregrine-model/tests/moe_engine_report.rs`). It has to be an
  integration test: the MoE engine is a process-global `OnceLock`, so installing
  one inside the library's unit-test binary would change dispatch for every
  other test in that binary, order-dependently.
- **The HTTP tool-calling surface** (`crates/peregrine-serve/src/main.rs`'s
  `mod tests`). Prompt assembly, `tool_choice`, content-part flattening, and the
  OpenAI response shape. Worth naming here because until 2026-08-08 `main.rs`
  had **no test module at all**, so the whole wiring between `tools.rs` and the
  wire format was reachable only through a running server with a loaded model.
- **Statistical gates** where exactness isn't the contract:
  `speculative_sample` rejection sampling is statistically lossless.

## The bad-patterns audit

`scripts/audit-bad-patterns.sh` (`--strict` = the CI gate) is a re-runnable
workspace-wide scan documented in [BAD_PATTERNS.md](BAD_PATTERNS.md):

- **[P] Panicking error handling — must be zero.** `unwrap`/`expect`/
  `panic!`/`unreachable!`/`todo!`/`unwrap_or_default` on the engine paths; a
  panic mid-inference takes the whole process down. The crates also
  `#![deny(clippy::unwrap_used, expect_used, panic)]`; the gate enforces it
  uniformly and catches what the clippy lints miss.
- **[B] Silent error swallowing — must be zero.** `let _ = fallible()`,
  `if let Ok(x)`-only handling, `Err(_) =>`, error-discarding
  `map_err`/`or_else`. Advisory operations (madvise/fadvise hints, NUMA
  pinning, route-stats persistence) stay correctness-neutral but must report
  through `note_advisory_err` (surfaced by `COLI_DEBUG=1`), never vanish.
- **[U] UB / concurrency footguns — must be zero.** `static mut`,
  `transmute`, `mem::forget`, `assume_init`.
- **[C] Lint suppression — must be zero.** `#[allow(...)]`, item-level
  `#[deny(...)]`, `#[ignore]`. The workspace removed all 14 of its `#[allow]`s by
  fixing what they hid; this keeps that true by gate rather than by prose.
- **[Q] Cargo.toml hygiene — must be zero.** Wildcard versions and unpinned git
  dependencies. A dependency moving under you can shift the bit-identity anchors
  this suite is built on without a commit to blame.
- **[R] Shipped but unreachable — informational.** `pub fn`s no production path
  reaches, via `scripts/audit-reachability.py`. This is the one class greps
  cannot see and tests cannot catch — the code under test is correct, it simply
  runs nowhere, and `pub` keeps clippy's `dead_code` quiet. Five instances had
  shipped, each documented as live. **Run it before marking anything complete.**
- **[I] `unsafe` outside the expected crates — informational.** `unsafe` is
  expected only in `peregrine-io` (io_uring, madvise/mbind, perf),
  `peregrine-cuda` (FFI), `peregrine-kernels` (SIMD); `peregrine-core` is
  `#![forbid(unsafe_code)]`, and `peregrine-serve` too.

Current status: `--strict` green — **P=0, B=0, U=0, C=0, Q=0, I=0** (55 files;
`peregrine-token` excluded as vendored — its gate is the parity suite).
Waivers use `// audit-allow:` comments, and none remain in first-party code.
There are **zero production `assert!`s**: the last one (KV-cache append order)
became `LayerKv::append -> Result`, so a violation fails that one request instead
of aborting the process — the release profile sets `panic = "abort"`, which would
have taken every concurrent sequence down with it.

## Error handling contract

Every fallible public API returns `peregrine_core::Error` (thiserror + the
`Context`/`.ctx()` extension) — structured errors workspace-wide, no
`Result<_, String>` outside the vendored crate. Binaries print
`peregrine: <error>` and exit 1; advisory (non-fatal) failures are reported
via a shared reporter that `COLI_DEBUG=1` surfaces on stderr.

## Toolchain

Stable Rust ≥ 1.95 (declared `rust-version` workspace-wide), edition 2021
(the vendored `peregrine-token` is edition 2024 crate-locally for
let-chains — still stable toolchain). Release profile:
`opt-level 3`, fat LTO, single codegen unit, `panic = "unwind"` (a panic on
the serving thread isolates to it instead of aborting the process and
skipping Drop-time flushes; the deny-lint gate is what keeps panics at zero
in production code, not the abort). `clippy.toml`
at the workspace root tightens the lint set.

**CI is four hard-gated jobs** (`ci-automation.yml`, all blocking — nothing
is `continue-on-error`): the workspace job (source audit + doc links, fmt
check, full test suite, clippy, `cargo audit`, coverage), release-profile
tests for the fast crates (the shipped profile's semantics exercised where
they ship), an aarch64 compile check for the NEON paths, and a CUDA job
that installs a real `nvcc` and compile-checks the backend plus every
`cfg(cuda)` caller — the host-gated code that previously compiled only on
the author's box. CodeQL runs rust+python+actions (build-mode `none`).

## Writing new code

- No `unwrap`/`expect`/`panic` in engine crates — return
  `peregrine_core::Error` with `.ctx(|| …)` context.
- New adaptive features must be env-gated, default-off (or
  default-historical), and bit-identical when off; add the A/B test proving it.
  If a feature changes token values when on, say so at its definition, in its
  knob-table row, and here — and gate it with a bounded flip rate, not equality.
- New kernels need a scalar reference and a bit-exact comparison test.
- Keep `unsafe` inside the three sanctioned crates; anything else will show
  up in the audit's [I] section.
- Re-run all four gates before calling work done.
