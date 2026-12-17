[« Docs index](README.md)

# Gaps & improvements audit — 2026-12-14

Four parallel read-only audits (code/performance, documentation,
bugs/safety/tests, build/release/benchmarks), each claim spot-verified against
the tree before acting. This page is the consolidated record: **what this pass
fixed**, and **what remains**, ranked, with why it was deferred. Nothing here
is a roadmap promise — effort/risk are the auditors' estimates.

Baseline state (unchanged in kind by this pass): `cargo check --workspace`
clean, `scripts/audit-bad-patterns.sh --strict` clean (P/B/U/C/Q = 0; info
I=1 — the new SAFETY-commented block in `gpu.rs` — L=28, R=49),
`scripts/check-doc-links.py` 0 broken links, zero
`TODO/FIXME/HACK` in first-party Rust. The strict panic/unsafe gate on
first-party `src/` genuinely holds; the gaps below live at its edges
(vendored code, release profile, CI, docs, release machinery).

## Fixed in this pass

### Code (each bit-identical or error-only; tests below)

- **LM head no longer projected for discarded rows (was P0).**
  `forward_prefill_seq` split into a hidden-returning core; new
  `forward_prefill_seq_chunk(..., final_chunk)` returns only the final chunk's
  last row (empty for intermediate chunks). Serve's chunked prefill and
  `generate`/`generate_speculative` prefill project one row instead of
  `[chunk, vocab]`/`[prompt, vocab]`. Pinned by
  `prefill_chunk_last_row_matches_full_prefill`.
- **RoPE table built once per projection, not per head per row (was P0).**
  `project_batched` (MLA) and DSA `select` hoist `RopeTable::from_cfg`
  (Vec alloc + `powf` per pair per head/layer/row → one per call).
  `rope_interleave_with` is bit-identical by construction.
- **Hostile `num_hidden_layers` aborted the process (was P1, verified
  SIGABRT).** The GLM, GQA and GLM-5-Next config parsers allocated
  `vec![false; n_layers]` *before* `validate()` range-checks. All three now
  reject outside `[1,128]` before allocating, with the same error text
  `validate()` produced. Regression test:
  `hostile_num_hidden_layers_is_an_error_not_an_abort` (GLM/GQA/glm5_next ×
  `i64::MAX`/`0`/`-3`). This closes the gap between the documented intent
  ("rejects hostile dimensions before any downstream allocation") and reality.
- **Unsupported-`model_type` error now lists all supported archs**
  (`qwen4_exp`, `step5` were missing from the string).
- **`PrefetchPool` gains a `Drop` backstop** (explicit `stop()` is now
  idempotent), so a post-spawn load error cannot leave lanes to sender-drop
  disconnect alone.
- **Release-visible contracts**: `QtWeight::new`/`new_grouped` format and
  group-size, `qrow_i8` length equality, and `dot_i4i8_grouped` `gs > 0` are
  `assert!`, not `debug_assert!` — in the shipped `panic=abort` release build
  they previously failed silently (wrong numbers) or spun.
- **`GpuExpert::upload_int4_async` is now `unsafe fn`** with a `# Safety`
  section: the safe signature let any caller break the keep-buffers-alive /
  sync-before-free obligations (DMA use-after-free). Both call sites updated
  with SAFETY justifications (production caller holds buffers in
  `HostStaging`, whose drop/drain syncs).

### Docs (the P0s were both "docs say X, code does ¬X")

- **"Every knob is performance-only" corrected everywhere it appeared**
  (README, getting-started, docs index, this page's predecessor text in
  `configuration.md`). The token-changing table now lists all of them,
  including the four previously omitted (`COLI_GPU_DENSE`, `COLI_ACT_F32`,
  `COLI_ROUTE_TOPP`, `COLI_EXPERT_BUDGET`, plus `COLI_DRAFT_SAMPLED`), under a
  linkable heading: *Knobs that change token values*.
- **Two flipped defaults fixed** in README + `configuration.md`:
  `COLI_IO_DEVICE_SCHED` and `COLI_PREFETCH_STALE_DROP` default **on**
  (`=0` disables), not off.
- **`flip-rate` CLI reference completed**: `--reference-json`/`--dump-flips`
  and the `--text` mutual exclusion documented; the deployment doc's
  rejected `--text` invocation fixed. Missing subcommands documented
  (`route-stats`, `expert-map`, `calib-capture` — the `route-stats` anchor
  now resolves); the "no flags" synopsis corrected (`--draft N` exists).
- **`POST /v1/debug/tokenize`** added to the serving reference (shape +
  auth/verbatim-echo warning); `/health` example notes the HF lane value.
- **Tools index completed**: all 9 `peregrine-tools` binaries listed
  (`import-hf`, `reshard`, `basisfit`, `coactivation-experiment` were absent
  or unlisted); missing flags added (requantize `--down/--calib/
  --keep-last-layers`, skipbound `--bounds`, basisfit `--baseline/--layers/
  --experts/--shuffled`, prune `--keep-min/--shard-gb`, layout-reorg
  `--compress zstd`).
- **HF tokenizer fallback corrected** in the three places denying it
  (testing-and-quality, `peregrine-token/README`, roadmap): ByteLevel BPE →
  gigatoken, other formats → HF `tokenizers` runtime fallback.
- **Stale status text**: test counts and roadmap percentages removed from
  README/docs-index/getting-started (single source: testing-and-quality /
  `todo.md` dashboard); fused prefill no longer listed as not-yet-done;
  `model-format.md` artifact table corrected (`kernel_tuning.json` is
  written/read; `topic_profiles.json`, `model_paths.json`,
  `expert_bounds.json` rows added; `routes.json` `--weights` envelope shown);
  "Config-tag guards" is now a heading so its anchor resolves; multi-GPU
  "exactly two lines" claim replaced (device selection/partitioning landed);
  DSA "single-sequence only" corrected; REGBUF/`pick_lfru` reachability
  corrected; `BAD_PATTERNS.md` triage rows carry a dated resolution note.
- **Undocumented env vars added** to `configuration.md`:
  `COLI_TOKENIZER_WORKERS`, `COLI_GPU_DEVICES`, `COLI_JOINT_EVICTION`,
  `COLI_CUDA_GRAPHS` (alias).
- **Install section** in getting-started (`cargo install --path …`, no
  prebuilt binaries published); troubleshooting rows added (RAM guard,
  missing `tokenizer.json`, port-in-use, CUDA toolkit); stable-Rust floor
  stated (≥1.85 for the edition-2024 token crate); workspace map corrected
  (11 crates; tools = lib + 9 binaries; int2/int3 kernels).
- **Release config**: `version.txt` added to release-please `extra-files`
  (it was never bumped); `bump-manifest.py` now matches lowercase
  `version.txt` and cites its real path.

### Hygiene

- **`scripts/install.sh` deleted** — it was the 3,370-line NousResearch
  *Hermes Agent* installer, referenced by no doc; running it installed an
  unrelated agent. Historical copies remain in git history.
- **Root `LICENSE` (MIT) added** — the workspace claimed MIT with no license
  text to ship. README now links it (and `DISCLAIMER.md`, previously orphaned).
- **Tracked root logs untracked** (`git rm --cached`, files kept on disk;
  `/.gitignore` already had `/*.log` — the rule just never untracked them).
  No secrets were found in them (verified by audit).
- **`peregrine.env` untracked + gitignored**; `peregrine.env.example`
  committed with a placeholder model path (the real file hard-coded absolute
  machine paths; it contains no secrets).
- **`.gitignore` holes closed**: `scripts/*.log`,
  `model-bench/results/*.log`, `coverage.xml`, `.env.local`, `peregrine.env`.

### Verification of this pass

`cargo check --workspace` clean; `peregrine-core` (88) + `peregrine-kernels`
(15) + `peregrine-serve` (137) full suites pass; `peregrine-model` rope /
generate / prefill / dsa / batched filters pass plus the new chunk-equivalence
test; doc-link check and bad-pattern audit re-run at the end of the pass.

## Remaining gaps (ranked; not done here)

### P0 — decide/measure before building

1. **Dense MLA prefill is quadratic.** `attend_dense_rows` materializes
   `[tk, H·(qk_nope+v_head)]` KV per chunk (`attention.rs`); chunked prefill
   re-runs it per chunk (documented ~64× redundant at N=8192, C=64 in
   `batch.rs`). Options: default-on absorb (changes bits, needs flip-rate
   gates), tiled/flash-style per-key-block `kv_b` (can be bit-identical), or
   cached reconstructed rows. Effort L, risk M.
2. **CUDA decode syncs host↔device per projection.**
   `coli_cuda_w4_matvec` and siblings `cudaStreamSynchronize` every call;
   graphs/`pipe_*` device-resident buffers exist but are not wired into the
   decode loop. Likely why the GPU lane measures slower than CPU. Needs a
   GPU host to develop/verify. Effort L, risk M.
3. **Two release systems both tag.** `.github/workflows/release.yml`
   (unpinned reusable workflow @main) and `release-please.yml` both fire on
   push to main; tags `v0.2.1`–`v0.2.9` are empty releases on chore commits
   while files still say `0.2.0`. **Owner decision required**: keep
   release-please (manifest/config assume it), delete or pin the other, then
   reconcile tags/changelog. This pass fixed only the config bugs underneath
   (`version.txt` bumping, helper filename case).

### P1 — real wins/risks

- **Per-layer thread/channel churn**: `moe_forward_concurrent` spawns fresh
  scoped threads + channels per sparse layer per token (~1.5k spawns/token at
  78 layers) instead of using the persistent `peregrine-par` pool. Dominant
  overhead on warm/resident models; negligible disk-bound. Effort L.
- **Allocation storm in the forward path**: fresh `Vec`s per norm/layer/
  matmul-chunk/expert-gather. A `ForwardCtx` scratch arena (`apply_vec_into`)
  is the fix; bit-identical if orders are preserved. Effort M–L.
- **Kernel dispatch re-detected per dot** (and per 128-group in grouped-int4):
  resolve a kernel fn-ptr once per matmul. Effort S–M, low risk — the
  cheapest remaining perf item.
- **Vendored tokenizer is outside the panic/unsafe gate** and runs on
  untrusted prompts with `panic=abort`: 114 `unwrap` / 38 panic-family /
  388 unsafe lines (incl. tests) in `peregrine-token`, excluded by the audit
  script. Ratchet production files into the gate and fuzz `encode`.
- **~150 `COLI_*` knobs, read ad-hoc**, with inconsistent caching (some
  `OnceLock`-latched, some per-call env reads). One typed config parsed at
  the `Model::load`/binary boundary would delete a class of
  silent-typo/default bugs. Effort L (huge parity surface; do per-knob groups).
- **`model.rs` god-object** (9.5k prod lines, ~64-field `Model`, duplicated
  HC/batched forward variants; five hand-rolled MoE implementations across
  the tree sharing one plan/scatter algorithm). Split by concern behind the
  same facade. Effort L.
- **CI gates toothless where it matters**: clippy + coverage are
  `continue-on-error`; no `cargo fmt --check` (tree currently fails it —
  adopt-or-document decision needed); no `--features cuda` compile check
  (the exact omission `testing-and-quality.md` warns about); CodeQL is
  configured `language: python` on a Rust repo; no MSRV/`rust-toolchain`
  pin; no `--release` test run (the shipped profile's panic-abort/overflow
  semantics are never exercised); no aarch64 job (NEON paths compile nowhere
  in CI).
- **Release profile `panic="abort"`** converts any residual panic (indexing,
  overflow) into a full-process kill with no cleanup. Consider unwind for
  binary crates (serve already joins thread panics), or at minimum a
  `--release` CI run.

### P2 — bounded, worthwhile

- **Silent wrong-answer paths**: out-of-vocab prompt ids clamp to `vocab-1`
  instead of erroring at the serve boundary; corrupt routing entries skip
  silently; `pack.rs` dequant returns zeros it cannot report.
- **Safe-API invariant holes** (panic, not UB): pub `Bytes` variants/`head`,
  pub `QtWeight::{o,i,fmt}` mutable after construction. Constructors +
  private fields, or `#[non_exhaustive]`.
- **Compressed-size allocation bomb (offline tools)**: a crafted zstd U8
  tensor can declare a huge uncompressed size; `peregrine-tools` allocates
  it directly. Cap at open vs on-disk size.
- **`GpuExpert::Drop` frees without sync** — mitigated by the new `unsafe fn`
  contract, but a sync backstop in `Drop` (needs device tracked on the
  struct) would close it mechanically.
- **Prefix-cache lookup is a linear scan** over entries × prompt; fine at
  current budgets, bites with many cached system prompts.
- **Scalar paths**: `matmul_f32` is sequential by oracle constraint;
  elementwise `exp` everywhere; batched GQA/GDN decode loops rows serially.
  Each needs an accuracy knob + flip-rate measurement, or a `target-cpu`
  opt-in profile decision.
- **Layering inversion**: `peregrine-core` depends on `peregrine-io` (every
  formats consumer pulls io_uring). Move the few helpers to their call sites.
- **Dependency hygiene**: only `serde_json` is workspace-pinned; repeated
  loose versions; two thread-pool ecosystems (custom `peregrine-par` +
  rayon/crossbeam). Centralize versions; feature-gate the HF `tokenizers`
  fallback to slim the default serve binary (263-crate tree).
- **Docs residue**: README's env tables duplicate `configuration.md` (the
  duplication caused the flipped defaults — delete the README copies and
  link); `scripts/` has no index (24 of 48 files mentioned nowhere);
  `chat_template.jinja` at root is a reference copy the engine never loads
  (say so in `model-format.md` or move it to examples); `docs/DESIGN.md` /
  `peregrine-vs-colibri.md` present-tense tables want historical banners;
  `/metrics` field list in `serving.md` omits `gpu.*`/`mtp_pinned`/`kvstore`/
  `sptc` blocks and Omni/Nina modes serve no `/metrics` (unstated).
- **Bench reproducibility**: 25 files hardcode `/home/cortix/…` paths/ports
  (`model-bench/run_tests.py` included); only 3 of 28 dated `bench-data/`
  dirs carry a `BUILD.txt`, and it omits rustc/governor/kernel/page-cache
  state; no bench runs in CI (a tiny-fixture smoke bench could); the 17 MB of
  generated `routes-*.json` traces in `bench-data/` want the same
  ignore/archive treatment `kvstore/` already gets; committed cron/watchdog
  scripts depend on gitignored `scripts/loop-watchdog.sh`, so a fresh clone's
  ops suite is broken by construction. Extract machine-specific ops from the
  product repo.
- **Engine CLI has no `help`** and a mistyped subcommand falls through to
  serve-mode model loading. A `help` arm + rejecting unknown first args that
  are not paths would close it (documented in the CLI reference meanwhile).
- **Audit info debt is ungated**: R=49 unreachable pub fns, L=28 let-else
  discards — tracked, but nothing stops growth. `peregrine-sched` is linked
  into both binaries though reachable only via `COLI_MOE_ENGINE=sched`;
  feature-gate it (keep as dev-dependency oracle).
- **Test gaps at feature/target boundaries**: `peregrine-sched` (2 tests,
  both strong oracle tests), `layer_stream.rs` (no direct tests), token
  `hf.rs`/`mask.rs`/`state_machine.rs` (indirect only), tools `*_main.rs`
  binaries, `http.rs` auth. Core paths are genuinely well covered.

## Second pass (same day): release, wiring, CI, consolidation

Done since the first pass above:

- **Release unified.** The duplicate reusable-workflow tagger
  (`.github/workflows/release.yml`, unpinned `@main`) and its three orphaned
  helpers in `.github/release/` are deleted; Release Please is the single
  system. Versions reconciled to **0.2.9** everywhere (manifest,
  `version.txt`, 11 crate manifests, lockfile) with an honest changelog
  backfill (0.2.1–0.2.9 carried only CI/dependabot chores; 0.1.6 section
  added). Reusable workflows pinned by SHA.
- **Dense MLA tiled (P0-2 first half).** Long-context dense owners now
  reconstruct `kv_b` in 64-key blocks (scores retained when the budget
  allows, else recomputed) instead of materializing `[tk, H·(qk+v)]` —
  memory-bounded at any context, bit-for-bit identical (accumulation order
  preserved; pinned by `tiled_dense_matches_materialized_bit_for_bit`).
  DSA-selected rows keep the materialized path.
- **CUDA seam wired (P0-2 second half, host-verifiable part).**
  `coli_cuda_pipe_w4_gemv` (device-resident GEMV, no transfers/sync,
  capturable) + async pipe staging entries; safe RAII `PipeBuffer`;
  `upload_int4_async` made safe-by-construction via
  `upload_int4_async_staged`/`StagedUpload` (ownership guard discharges
  sync-before-free), which also fixed a real break the default build hid:
  the model crate's `#![forbid(unsafe_code)]` rejected the previous
  call-site `unsafe` block under `--features cuda`. CI now compile-checks
  all of it with a real `nvcc`. **Not done (needs a GPU host to verify):**
  capturing a whole decode step end-to-end resident — the remaining item.
- **CI hard gates (item 3).** clippy/coverage `continue-on-error` removed;
  `cargo fmt --check`, `cargo audit`, release-profile tests, aarch64
  compile check, and the CUDA compile job added; CodeQL now analyses
  rust+python+actions; `rust-version = 1.95` declared workspace-wide
  (clippy's incompatible-msrv lint priced the floor: `as_chunks` 1.88,
  AVX-VNNI intrinsics 1.89, `AtomicU64::try_update` 1.95).
- **Consolidation (item 4).** Typed `EngineConfig` (one parse, drift-gated
  against `configuration.md` by test) replaces thirteen scattered
  once-lock/env helpers in the model crate, preserving the two deliberate
  exceptions (`COLI_ROUTER_LOOKAHEAD_K` per-forward,
  `COLI_PREFETCH_STALE_*` at model build) — see the module doc for the
  latching policy. Kernel dispatch resolved once per matmul/grouped row
  instead of per dot. `cargo fmt` applied tree-wide so the new fmt gate
  is green.

Still open from the lists above: persistent MoE lanes (thread-per-layer
spawns), the full forward-path scratch arena, the `model.rs` split and
five-way MoE unification, tokenizer panic-gate ratchet + encode fuzz,
typed config for the remaining ~130 knobs, and the silent-wrong-answer /
pub-invariant P2s. Each remains as ranked.

## Third pass (same day): restore-and-use, remaining items done properly

Nothing from the passes above was left deleted — everything removed was
either restored and wired in, or replaced by the thing that uses it:

- **Release machinery restored and used.** `release.yml` is back as a
  *manual-dispatch-only* escape hatch (pinned SHA; it must never regain a
  push trigger — that is what made the empty tags). The
  `.github/release/` helpers are exercised by CI's new
  `release-consistency` job (version-surface agreement + helper smoke
  runs). `scripts/install.sh` is a real peregrine installer again
  (builds + installs both binaries, `--cuda` supported) — the foreign
  Hermes script it replaced is gone from the tree (history only).
  Root bench logs and `peregrine.env` are re-tracked evidence/config.
- **Release profile `panic="unwind"`** (was abort): a serving-thread panic
  now isolates instead of killing the process and skipping Drop-time
  flushes (KV, route-stats persist, prefetch joins).
- **Silent wrong-answer paths closed**: serve and stdio-`GEN` boundaries
  reject out-of-vocabulary token ids (400 / bad-GEN frame) instead of the
  embed clamp serving a different prompt; `--text` corpora are validated
  against the container vocabulary; corrupt routing entries now advisory-
  report instead of vanishing (all five MoE lanes); `QtView` gained a
  strict `try_dequant_row_into` used by every offline tool (the zero-fill
  form remains only where ranges are established by construction).
- **Pub invariants hardened**: `Bytes::Deref` is total (bogus windows read
  empty, never panic); `QtWeight::dequant_row_into` asserts its
  shape/buffer contract; compressed-size allocation bomb capped at open
  (1024× on-disk + slack), at decode, and at the tools allocation site.
- **`GpuExpert`/`GpuMatrix` now track their device and drain in `Drop`**
  before freeing tensors.
- **Prefix cache is a token trie** (rebuilt on mutation, exact-match by
  construction, O(match) lookup instead of O(entries × LCP)).
- **Tokenizer**: load-time `unwrap`/`assert` in `from_ranks` became proper
  errors; a deterministic adversarial fuzz test covers encode/decode/
  batch on random and structured hostile input; malformed-JSON loader
  tests added; the audit gate gained a **[T] ratchet** — the vendored
  panic/UB surface is counted against a committed baseline (195) and can
  only shrink. [R]/[L] info counts are likewise baselined in CI.
- **Typed config completed for the model crate**: `EngineConfig` now
  snapshots every startup knob (~55 names, drift-tested against
  `configuration.md`) with raw accessors preserving each site's exact
  parse semantics. The three documented exceptions stay dynamic
  (`COLI_ROUTER_LOOKAHEAD_K`, `COLI_PREFETCH_STALE_*`,
  `COLI_PREFETCH_VERIFY`, `COLI_CALIB_CAPTURE`).
- **Batched GQA/GDN row dispatch is parallel** for distinct-owner batches
  (safe `thread::scope` splits; shared-owner rows keep serial order),
  bit-identical per row — pinned by 16-sequence solo-vs-batched tests on
  both arches. **Sparse (DSA) tiled attention** landed alongside dense:
  selections resolve exactly as the materialized path computes them and
  tile when ascending (unsorted selections keep the materialized path).
- **Scratch**: thread-local activation-quant buffers in `apply_vec`
  (reused across chunks/workers) and a public `apply_vec_into` used by
  `project_logits`.
- **Structure**: prefetch pool + worker extracted from `model.rs` into
  `prefetch.rs`; dependencies centralized in `[workspace.dependencies]`;
  engine CLI gained `help` and unknown-command rejection with usage.
- **Bench/ops**: `model-bench/run_tests.py` and `bench-speed.py` are
  env-parameterized (no `/home/cortix` defaults); `bench-measure.sh`
  provenance now includes rustc/kernel/governor/MemAvailable;
  `scripts/loop-watchdog.sh` is written and committed (the suite's
  callers depended on a gitignored, missing file), the watchdog scripts
  are root-relative, and `scripts/README.md` indexes the whole directory.

Still genuinely open, with designs recorded rather than rushed:

- **Persistent MoE lanes.** Replacing the per-layer `thread::scope`
  spawns with a Model-owned pool needs the per-layer context owned
  (`Arc` plans/x/ecache/heat/timings) and — for the IO lanes — a
  slot-fill protocol whose every exit path (including a panicking ring
  thread) fills or errors every claimed slot; a missed path hangs the
  forward instead of erroring it. The CPU-lane-only step (persistent
  workers, scoped IO/GPU lanes) is the safe first increment when someone
  can spend the verification time on a streaming fixture.
- **Five-way MoE unification + the rest of the `model.rs` split**
  (prefetch is extracted; load/forward remain). Mechanical but large;
  do it as its own change with the bit-identity suites as the gate.
- **Whole-decode CUDA graph capture** end-to-end resident (needs a GPU
  host to verify; the seam — pipe GEMV, async staging, staged uploads —
  is landed and CI-compiled).
- **Core→io layering inversion** (`peregrine-core` depends on
  `peregrine-io` for `read_file`): fixing it properly means moving the
  read path or introducing a leaf crate; the advisory reporter already
  has a single home in io with a core re-export used by model code.

## Suggested order of attack

0. **Owner decisions (no code)**: pick one release system; adopt-or-document
   `cargo fmt`; decide `panic=abort` vs unwind for binaries.
1. Kernel dispatch hoist (S, bit-identical) → scratch arena (M) → tokenizer
   gate ratchet + encode fuzz (M, risk) → persistent MoE lanes (L).
2. Dense-MLA tiled prefill (L, bit-identical if accumulation order is kept)
   and CUDA decode graphs (L, needs GPU) — the two remaining P0 perf items.
3. CI: drop `continue-on-error`s, add fmt + `--features cuda` compile +
   `--release` test jobs, fix CodeQL languages.
