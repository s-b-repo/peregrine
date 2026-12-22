# Changelog

All notable changes to this project are documented in this file by [Release Please].

## [0.2.9](https://github.com/s-b-repo/peregrine/compare/v0.2.8...v0.2.9) (2026-12-14)

Reconciliation release. Tags `v0.2.1`–`v0.2.9` were created by two competing
release workflows firing on every push to `main` (a reusable-workflow tagger
and Release Please); the intervening versions contained only CI/dependency
chore commits (`ci: add CodeQL analysis`, dependabot action/dependency bumps)
and no functional changes, and the crate manifest stayed at 0.2.0 throughout.
The reusable-workflow tagger and its orphaned release helpers are removed;
Release Please is now the single release system. Versions in the manifest,
`version.txt`, crate manifests and lockfile are reconciled to 0.2.9.

## [0.2.0](https://github.com/s-b-repo/peregrine/compare/v0.1.6...v0.2.0) (2026-12-05)


### Features

* land the Qwen4 (`qwen4_exp`) architecture with AirLLM-style routed-expert streaming: only the experts each forward selects are read, one at a time, bounding peak expert RAM ([fc71c43](https://github.com/s-b-repo/peregrine/commit/fc71c43d21077af6a7b0ed90f5d9a37b38e1a88b))
* add Step 5 Preview (StepFun, `model_type: step5`) support: the 3:1 sliding-window / Sparse-GQA schedule, the region-merge indexer, the sigmoid router with a selection-only correction bias, four dense FFN layers, and the single-stream forward with bit-identical chunked-prefill vs stepwise decode
* keep the stacked branch's GLM-5.3-Flash (`glm5_next`) support, sPTC hosted tools (`--host-tool`) and the sharded tokenizer pool (`COLI_TOKENIZER_WORKERS`)

## [0.1.6](https://github.com/s-b-repo/peregrine/compare/v0.1.5...v0.1.6)

* **CI:** add automated releases + quality/security workflows (backfilled section; this release contained only that CI commit).

## [0.1.5](https://github.com/s-b-repo/peregrine/compare/v0.1.4...v0.1.5) (2026-11-29)


### Features

* **serve:** serve Nina expert module stores and report serving identity ([e288661](https://github.com/s-b-repo/peregrine/commit/e288661fe73a78e38d2900f9036b0da0aae2fb1e))

## [0.1.4](https://github.com/s-b-repo/peregrine/compare/v0.1.3...v0.1.4) (2026-11-27)

### Features

- Stream complete transformer layers through a bounded asynchronous `io_uring` window for native MLA, GQA, and hybrid GDN checkpoints. `peregrine-reshard --layer-drive` distributes layers across drive directories and writes `model_paths.json`.
- Load one routed expert at a time with `COLI_STREAM=demand`, including compressed expert weights.
- Use a shared OpenAI-compatible server interface for native and Omni models, with Hugging Face tokenizer fallback and a common launcher.

### Fixes

- Validate completion limits, request bodies, authentication, and Omni conversation history.
- Harden persisted state and KV cache writes, handle interrupted kernel I/O, and update Tokio to 1.54.1.
- Configure Release Please to update crate versions and the lockfile within a virtual Cargo workspace.

[Release Please]: https://github.com/googleapis/release-please
