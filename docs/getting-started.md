[« Docs index](README.md)

# Getting started

## Prerequisites

- **Linux.** io_uring is the I/O backbone and a modern kernel gets the best of
  it (5.11+ for the registered-file ring features; ≥ 5.13 if you opt into
  unprivileged `COLI_SQPOLL=1`) — but it is **no longer required**. When no ring
  can be created, the engine probes once, says so, and falls back to the `pread`
  engine for loading and streaming alike. See
  [portability.md](portability.md) for what that costs and what else varies
  across machines.
- **Stable Rust ≥ 1.95** (the workspace is edition 2021, except the vendored
  `peregrine-token` crate at edition 2024; no nightly features anywhere).
  The floor is declared as `rust-version` in the workspace manifest.
- **Optional — NVIDIA GPU + CUDA toolkit** (`nvcc`) for the GPU lane. The
  default build is CPU-only and the entire test suite runs without a GPU.

## Build & test

```bash
cargo build --release                    # optimized (fat LTO)
cargo test --workspace                   # full suite, CPU-only
cargo clippy --workspace --all-targets   # clean
scripts/audit-bad-patterns.sh --strict   # quality gate (see docs/BAD_PATTERNS.md)

# GPU lane (NVIDIA host with CUDA installed) — build a binary with the
# feature, not just the FFI lib:
cargo build --release -p peregrine-engine --features cuda
cargo test  -p peregrine-cuda --features cuda
```

## Install

No prebuilt binaries are published; install from the checkout:

```bash
cargo install --path crates/peregrine-engine   # the `peregrine` binary
cargo install --path crates/peregrine-serve    # the `peregrine-serve` binary
# GPU lane (NVIDIA host): add `--features cuda` to either line.
```

## First run: the demo

No model needed — `demo` builds a tiny synthetic one, loads it, generates,
and cleans up:

```bash
cargo run -p peregrine-engine --bin peregrine -- demo
```

## Serve a model

Two binaries serve, for different callers:

**1. `peregrine` — stdio protocol** (drop-in for colibrì's `c/glm` behind
`openai_server.py`):

```bash
cargo run --bin peregrine -- build /tmp/demo-model      # write a tiny model
COLI_MODEL=/tmp/demo-model cargo run --bin peregrine    # emits READY, then:
#   GEN <ngen> <tok0> <tok1> ...   → greedy-generates, replies, emits END
#   QUIT
```

**2. `peregrine-serve` — native OpenAI-compatible HTTP** (continuous
batching, SSE streaming):

```bash
cargo run --release -p peregrine-serve -- --model /path/to/model --port 8080
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"glm-5.2","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

Note: the HTTP server also needs `<model-dir>/tokenizer.json`. ByteLevel BPE
files load through the vendored gigatoken engine; other formats that Hugging
Face Tokenizers can read load through it instead (see
[tokenizer](tokenizer.md)). The tiny `build` model has none, so use the stdio
engine with it.

The same binary can also front an Omni suite bundle (`--omni-suite`) or a Nina
expert-module store (`--nina-modules` with `--nina-decoder`); see
[Serving](serving.md#serve-the-trained-nina-and-triskele-models).

## Real models

`Model::load` accepts any real int4/int8 container model directory in the
GLM-5.2 weight-naming scheme (`model.layers.N.self_attn.*`,
`mlp.experts.M.*`, …) — the format colibrì's FP8→int4 converter emits. Details
in [Model format](model-format.md). The `COLI_MODEL` env var name is kept
from colibrì for drop-in compatibility.

Streaming vs resident mode is decided automatically from available RAM;
`COLI_STREAM=1|0` overrides. On a big-MoE model the routed experts stream from
SSD per token; the dense sub-model stays resident.

## Make it faster (optional offline passes)

```bash
# everything at once: automaton + macro-states + routing trace + disk schedule (+ tiers)
cargo run --release --bin peregrine -- galactic /path/to/model 512

# bundle the artifacts into one atomically-consumed plan
cargo run --release --bin peregrine -- compile-plan /path/to/model

# or run the layout step manually / with a different method:
cargo run --release --bin peregrine -- dump-routes /path/to/model routes.json 512
cargo run --release --bin peregrine-layout-reorg -- \
    --routes routes.json --out /path/to/model --method louvain --optimize
```

Artifacts land in the model directory and are picked up automatically at the
next load. See [Layout tools](layout-tools.md) and
[Prefetch & caching](prefetch-and-caching.md).

## Benchmarks

```bash
COLI_MODEL=/path/to/model cargo run --release --bin peregrine -- bench 1 4 16
cargo run --release -p peregrine-serve -- --model /path/to/model \
    --bench-tokenizer big_text_file.txt
```

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `peregrine: usage: …` | missing positional args — see the [CLI reference](cli-peregrine.md) |
| `tokenizer.json: … (gigatoken: …)` at boot | neither gigatoken nor Hugging Face Tokenizers could load the file; both errors are in the message ([tokenizer](tokenizer.md)) |
| `[peregrine] compressed checkpoint detected — disabling expert streaming` | zstd-compressed tensors force resident mode; keep experts uncompressed to stream |
| `this engine requires n_group=1 (GLM-5.2)` | the model config uses grouped routing — unsupported |
| Advisory failures seem swallowed | set `COLI_DEBUG=1` to surface them on stderr |
| Perf counter never opens | needs `perf_event_paranoid ≤ 2` and a PMU; it degrades to off by design |
| Want the serial A/B baseline | `COLI_PAR_THREADS=1` (fully serial, bit-identical) |
| Server refuses to start: RSS/RAM guard | the checkpoint does not fit the configured budget — raise the relevant budget knob (`COLI_KV_BUDGET_MB` for resident KV; see [Configuration](configuration.md)) or use a streaming container |
| `peregrine-serve` cannot find `tokenizer.json` | serve needs the tokenizer in the model dir (ByteLevel BPE → gigatoken; other formats → the HF `tokenizers` fallback); point `--model` at a converted container, see [Serving](serving.md) |
| Port already in use | the default port is taken — pass `--port <n>` or stop the other listener (`ss -tlnp`) |
| CUDA build warns/errors about `nvcc` | the toolkit is not on `PATH` — set `CUDA_HOME`/`ROCM_PATH`, see [GPU vendors](gpu-vendors.md); the CPU build needs neither |

Every tuning knob is documented in [Configuration](configuration.md). **Most**
cannot change the token stream; the ones that can are listed at the top of
that page under *Knobs that change token values* — gate those with
`peregrine flip-rate` before relying on them.
