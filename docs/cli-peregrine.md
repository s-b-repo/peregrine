[« Docs index](README.md)

# `peregrine` CLI reference

The engine binary (crate `peregrine-engine`). Subcommand arguments are
positional; serve mode additionally accepts `--draft N` (MTP draft depth,
also read by `bench`). `peregrine help` (also `--help`/`-h`) prints the
subcommand list. An unrecognized first argument that is not an existing
directory (and no `COLI_MODEL`) is rejected with the usage text instead of
a model-load error. Exit code is `0` on success, `1` on any error
(printed as `peregrine: <error>` on stderr).
Build with `--features cuda` on an NVIDIA host to enable the GPU lane
(runtime opt-in via `COLI_GPU`).

```
peregrine demo
peregrine build-info                                   (build provenance as JSON)
peregrine build <dir>
peregrine build-hdr-cache <model-dir>
peregrine serve-remote-moe <model-dir> [bind-addr]
peregrine bench [B ...]                                (model from COLI_MODEL)
peregrine build-automaton <model-dir> [corpus-len]
peregrine dump-routes <model-dir> <out.json> [corpus-len] [--text FILE] [--weights]
peregrine galactic <model-dir> [corpus-len]
peregrine calib-capture <model-dir> <out.json> [corpus-len] [--text FILE]
peregrine flip-rate <src> <cand|--reference-json FILE> [--text FILE] [--tokens N] [--dump-flips FILE] [--candidate-env KEY=VAL]...
peregrine align-cost <model-dir>
peregrine route-stats <routes.json> [n_experts]
peregrine expert-map <name=routes.json> [name=routes.json ...]
peregrine compile-plan <model-dir>
peregrine <model-dir> [--draft N]                        serve mode (stdio protocol)
```

## Subcommands

### `demo`

Self-contained end-to-end smoke test: builds a tiny synthetic model in a temp
directory, loads it, greedy-generates 8 tokens from a fixed prompt, prints the
result, and deletes the temp dir. Needs no model, no GPU, no network.

### `build-info`

Prints this binary's build provenance as JSON on stdout and exits: git
revision, dirty flag, `source_diff_sha256`, an untracked-file digest, the
`Cargo.lock` digest, `rustc -V`, and the build profile, target, features and
rustflags. Values read `null` when git or the repository was absent at build
time. `peregrine-serve --build-info` prints the same record; see
[Serving → Build provenance](serving.md#build-provenance).

### `build <dir>`

Writes a tiny deterministic GLM-5.2-shaped demo model to `<dir>`
(`config.json` + `model.safetensors`; hidden 16, 3 layers — 1 dense + 2 MoE —
4 routed experts top-2, vocab 32, fixed seed). Useful as a serve/bench target
and as the shape reference for a [valid model directory](model-format.md).

### `build-hdr-cache <model-dir>`

Parses every `*.safetensors` shard's JSON header in `<model-dir>` (sorted by
filename) and atomically writes its `.pghdr` v2 binary sidecar
(`<shard>.pghdr`, stamped with file size, `mtime`, header length, `dev`, and
`ino` plus a checksum). Load the sidecars with `COLI_HDR_CACHE=ro` or
`COLI_HDR_CACHE=write` — see [Model format → `.pghdr` header sidecars](model-format.md#binary-header-sidecars-shardpghdr-v2)
and [Configuration](configuration.md). Fails if `<model-dir>` has no
`*.safetensors` files.

### `serve-remote-moe <model-dir> [bind-addr]`

Loads `<model-dir>` and serves whole-layer MoE calls over TCP using the `PRMX`
v1 binary framing protocol (`peregrine_model::remote::serve_remote_moe`).
`bind-addr` defaults to `127.0.0.1:8090`. Prints `READY <addr>` on stdout once
bound and shuts down cleanly when stdin reaches EOF.

> **Status note:** `RemoteMoeEngine` (the client implementation) exists as a
> library type in `peregrine-model`, and `serve-remote-moe` runs the server
> side, but **`COLI_REMOTE_ADDR` client wiring is not yet hooked up in the
> `peregrine` or `peregrine-serve` binaries**.

### `bench [B ...]`

Aggregate decode-throughput sweep over batch sizes. The model comes **only**
from `COLI_MODEL` (no positional argument). Default batch set is `1 4 16`;
each row runs `COLI_BENCH_STEPS` decode steps (default 3) and reports
aggregate and per-sequence tok/s. Non-numeric or zero batch args are silently
dropped.

```bash
COLI_MODEL=/path/to/model cargo run --release --bin peregrine -- bench 1 4 16
```

### `build-automaton <model-dir> [corpus-len]`

Loads the model in forced streaming mode, runs a deterministic synthetic
corpus (default length 256), and writes the expert-transition FSA to
`<model-dir>/automaton.json` (config-tagged; auto-loaded on the next
`Model::load`). See [Prefetch & prediction](prefetch-and-caching.md).

### `dump-routes <model-dir> <out.json> [corpus-len] [--text FILE] [--weights]`

Writes the raw per-forward routing trace to `<out.json>` (any path). The trace is
a bare nested array `[forward][layer][expert-id]` — the input format of
[`peregrine-layout-reorg`](layout-tools.md) and of
[`route-stats`](#route-stats-routesjson-n_experts).

**Pass `--text` for anything that reads the trace as a statement about routing.**
Without it the corpus is uniform-random token ids, and random ids route randomly:
`route-stats` over such a trace reports consecutive-token overlap at the
independence null *however the router behaves*, which reads as proof that
prefetch has nothing to predict when it is only proof that the corpus was noise.
`--text` encodes a real file with the tokenizer that travels with the container,
truncated to `corpus-len`. The subcommand warns loudly when it is absent.

Layout tools are less sensitive to this — they want co-occurrence over whatever
workload you serve — but they are not *insensitive*, and the same flag applies.


**`--weights`** emits the envelope form
`{"version":1,"n_experts":E,"frames":[{layer,experts,weights}]}` instead of the
bare `[position][layer][expert_id]` array. It is the **only** trace shape that
carries gate mass: routing is normally recorded from `batch_union`, which keeps
distinct expert ids and discards the weights, so every artifact the engine wrote
before this flag existed carried selections only. `peregrine-prune` ranks
experts by Σ gate weight and its own report has been correctly saying "ranking
degrades to counting" on every real trace it was ever given.

Off by default, because the bare array is what `read_routes` consumers
(`route-stats`, `layout-reorg`) and every committed trace use, and changing the
default would move numbers on a re-run. Both shapes are readable everywhere —
`read_routes` projects the envelope back to selections and
`read_routes_accepts_both_trace_shapes` pins that the two agree.

Streaming only: routing is recorded from `moe_forward_concurrent`, and the
resident path logs nothing. A resident model is refused with that reason rather
than writing an empty trace.

### `calib-capture <model-dir> <out.json> [corpus-len] [--text FILE]`

Teacher-forces the corpus with the calibration capture hook installed and
writes the mean-|x|-per-channel sidecar that `peregrine-requantize --calib`
reads (default corpus length 2048). Pass `--text` for anything real: without
it the capture runs on uniform-random token ids and warns loudly that the
importance profile is noise a conversion would bake into the container's
rounding. Composable with `COLI_PREDICT_EVAL=1` in the same process.

### `galactic <model-dir> [corpus-len]`

The one-shot offline preprocessing pass: ONE corpus run emits every artifact —
`automaton.json`, `macrostates.json`, `routes.json`, `schedule.json`
(Louvain ordering + per-layer 2-opt), optional `tiers.json` (only when
`COLI_TIER_VRAM_MB` and/or `COLI_TIER_RAM_MB` are set), and a
`route_stats.json` seed. All are picked up automatically at the next load.

### `flip-rate <source-dir> <candidate-dir> [--text FILE] [--tokens N] [--candidate-env KEY=VAL]...`

The quality gate for a **lossy** container — a `peregrine-requantize` output
measured against the checkpoint it was converted from. Every other gate in this
repo is bit-identity, which a requantized container fails by construction, so
`prediction_flip_rate` (top-1 agreement under teacher forcing) is what stands in
its place. Prints `positions`, `flips` and `flip_rate` on stdout.

```bash
peregrine flip-rate ~/models/GLM-5.2-int4 /mnt/models/GLM-5.2-int2g64 \
  --text sample.txt --tokens 512
```

It also gates a **lossy knob** against the same container:
`--candidate-env KEY=VAL` (repeatable) applies the vars to the candidate arm
only, by running that arm in a child process (`flip-arm`, an internal
subcommand — token ids on stdin, predictions on stdout). A child process is
the mechanism, not a convenience: knobs like `COLI_ROUTE_MIN_SHARE` latch in a
process-global `OnceLock`, so an exported var would set **both** arms and the
gate would read 0.000 exactly as a harmless knob would. For the same reason a
key that is also set in the parent's environment is refused, not warned about.
The arm echoes the `COLI_*` environment it actually ran with on stderr.

```bash
peregrine flip-rate ~/models/GLM-5.2 ~/models/GLM-5.2 \
  --text sample.txt --tokens 512 --candidate-env COLI_ROUTE_MIN_SHARE=0.05
```

- **The models load one at a time.** Two streaming loads would hold two warm
  caches against one page cache, and the slower container would be measured
  while the faster one evicted it. Peak RSS is one model's.
- **`--text` uses the *source* container's `tokenizer.json`**, so the ids are
  the ones that container was converted from. Without it the run uses
  uniform-random token ids and says so loudly on stderr — that is a smoke test
  of the harness, not a quality figure for the container.
- **Pick `--tokens` large.** One forward covers every position, and the bytes
  read are the routed *union*, which saturates: at top-8 over 256 experts a
  128-position forward already touches ~98% of the container, so 512 positions
  cost ~2% more bytes than 128 and buy 4× the statistics. There is no per-token
  read cost to economize on here.
- Top-1 on one text is a **floor** on quality, not a summary — a container can
  hold argmax everywhere and still shift the distribution underneath. The gate
  itself is pinned in both directions by `flip_rate_gate.rs`: zero flips against
  an identical container, non-zero against a deliberately lossy one.

#### `flip-rate --reference-json FILE [--dump-flips FILE]`

`--reference-json` replaces the candidate-container form: instead of loading
a second container, the reference arm is read from a dump shaped
`{"tokens": [...], "argmax": [...]}` (as produced by
`scripts/qwen-parity-reference.py` against the HF bf16/FP8 model). Token ids
come **from the dump**, so tokenization is out of the equation entirely and
the number is pure model-forward agreement. Consequences worth knowing:

- `--text` is **rejected** alongside `--reference-json` (the dump carries its
  own token ids; drop `--text`). `--tokens N` truncates the dump's sequence.
- Give a candidate dir **or** `--reference-json`, never both.
- `--dump-flips FILE` writes the disagreeing positions (position, reference
  argmax, candidate argmax) to a JSON file for inspection.

### `align-cost <model-dir>`

Prices aligning the container's routed-expert regions to the **drive's own**
transfer unit, before any layout writer is touched. Probes `optimal_io_size`
from sysfs (resolving partitions to their parent device) and reports, over the
container's real offsets: device units touched as laid out versus with every
start on a boundary, and the padding bytes that would cost.

```
[align] 4680 regions, unit=128 KB (probed)
[align] device units: 112320 now -> 108160 aligned (3.70% fewer)
[align] padding: 68.60 MB (0.49% container inflation)
[align] VERDICT: worth measuring for real. ...
```

**The constant is probed, not chosen.** An unprobeable device prints `ASSUMED`
rather than quoting the 128 KB fallback as a measurement — the original form of
this idea was "remap tensors to 2 MB hugepages", which targets TLB pressure, and
TLB pressure is not in this engine's read path: nothing `mmap`s the checkpoint.
What a straddled read costs is **queue depth**.

Two things cut against acting on it and both are in the verdict: the O_DIRECT
lane is already 4096-aligned, so any win lives above that; and the padding
inflates the container, which is the quantity §13 exists to reduce. A unit count
is not a latency — confirm with `iobench` on the real shards with a cold cache
before touching the writer.

### `route-stats <routes.json> [n_experts]`

Reads a trace written by `dump-routes`/`galactic` and reports what the router
actually does: consecutive-token expert overlap against the independence
null, and union growth over speculative windows / batch proxies. The pool
size is not recorded in the trace, so it is the optional third argument
(GLM-5.2: 256); omit it and the report prints overlap **without** a null
rather than guessing one — it says so on stderr.

### `expert-map <name=routes.json> [name=routes.json ...]`

Do these domains route to different expert cores? Pure analysis over traces,
no model load (at least two labelled traces required). Each trace is split
contiguously into four chunks (contiguous on purpose: an interleaved split
would give every chunk the same span and hide the positional drift the pair
table exists to expose), and pairwise separations are reported against a
permutation null at core sizes of 100 / 600 / 2400 slots (bracketing the
~600-slot stable component measured on GLM-5.2).

### `compile-plan <model-dir>`

Pure file bundling, no model load: folds whatever artifacts exist
(`automaton.json`, `macrostates.json`, `schedule.json`, `tiers.json`, and the
learned policy from `route_stats.json`) into one `<model-dir>/plan.json`
(`"version": 1`) that `Model::load` consumes atomically — the profile-guided
execution plan. Missing parts are skipped silently; if *nothing* is found it
errors with a pointer to run `peregrine galactic` first.

### Serve mode (default)

With a model directory (positional or `COLI_MODEL` — **the env var wins** when
both are given), the binary speaks colibrì's stdio protocol as a drop-in for
`c/glm` behind `openai_server.py`.

## The stdio protocol

Sentinels are byte-exact matches for colibrì's:

- `READY` frame: `\x01\x01READY\x01\x01\n` — emitted once after the model loads.
- `END` frame: `\x01\x01END\x01\x01\n` — terminates every request.

Requests are read line-by-line from stdin:

| Input line | Behavior |
|---|---|
| `GEN <ngen> <tok0> <tok1> ...` | greedy-generates `ngen` tokens from the prompt ids; replies with the generated ids (decimal, space-separated, one line), then `END`. Only generated tokens are returned, not the prompt. |
| `QUIT` | exits cleanly (no `END`) |
| empty line | ignored (no `END`) |
| EOF | exits cleanly |
| anything else | ignored, but still answered with an `END` frame |

Notes:

- Generation is deterministic (greedy; temperature 0).
- A malformed `GEN` prints `peregrine: bad GEN request: <msg>` to stderr and
  still emits `END` with no data line. `ngen == 0` or an empty prompt likewise
  produce just `END`.
- After each generation, cache/prefetch diagnostics go to stderr when an
  expert cache is active: `[ecache] hits=… misses=… disk_reads=… hit_rate=…`
  and `[prefetch] used=… wasted=… accuracy=… fadvise=… verify_mismatch=…`.
- A broken pipe (peer closed mid-response) exits `0`, not `1`.

```bash
cargo run --bin peregrine -- build /tmp/demo-model
COLI_MODEL=/tmp/demo-model cargo run --bin peregrine
# → READY
GEN 8 1 5 9 2
# → <8 token ids>
# → END
QUIT
```

## Environment variables read by the binary

| Var | Used by | Effect |
|---|---|---|
| `COLI_MODEL` | serve, `bench` | model directory (wins over the positional arg in serve mode; the only source for `bench`) |
| `COLI_BENCH_STEPS` | `bench` | decode steps per batch size (default 3) |
| `COLI_TIER_VRAM_MB` / `COLI_TIER_RAM_MB` | `galactic` | tier byte budgets; `tiers.json` is emitted only when at least one is > 0 |

Everything else (`COLI_STREAM`, `COLI_ECACHE_GB`, `COLI_DIRECT`, `COLI_GPU`,
prefetch/cache/governor knobs, …) is read inside the model/io crates during
load — see [Configuration](configuration.md).

The offline passes (`build-automaton`, `galactic`, `dump-routes`) force
streaming mode; on a model too small to trigger auto-streaming they still work
because the loader is invoked with streaming forced on. The synthetic corpus
is a fixed-seed LCG, so the same corpus length always produces byte-identical
artifacts.

## Related pages

- [Model format & artifacts](model-format.md) — what each emitted JSON file
  contains and who consumes it.
- [Layout tools](layout-tools.md) — turning `routes.json` into `schedule.json`
  and a physically rewritten checkpoint.
- [Serving](serving.md) — the native HTTP server (`peregrine-serve`).
