# Edge0/DeepSelect follow-up measurements — 2026-12-16

Measurement harnesses for the open items in `docs/todo.md` (Edge0 section,
lines 163–176 and the GDS status in §4). **Everything below was measured on
this box on 2026-12-16; everything synthetic is labeled synthetic.** No real
checkpoint exists on this machine (see §4), so no real-checkpoint throughput
or accuracy claim is made anywhere in this file.

Box detections (verified, not assumed):

- CPU: 12th Gen Intel Core i5-1235U, 12 threads; Linux 7.1.5+kali1 x86_64;
  `rustc 1.100.0`.
- **No GPU**: no `nvidia-smi`, no `nvcc`, no `/dev/nvidia*` nodes, no loaded
  NVIDIA driver.
- **No cuFile**: no `cufile.h` header, no `libcufile` in the ldconfig cache.
- **No `/usr/bin/time`** on this box (IO harness falls back to a python3
  `RUSAGE_CHILDREN` wrapper; see §2).
- `/proc/sys/vm/drop_caches` is **not writable** by this user and `sudo`
  requires a password — global cache dropping was not attempted via sudo.
- Repo/filesystem here is exFAT (USB-attached `/run/media/kali/...`), which
  matters for the cold-cache arm in §2.

Commands run (exact):

```bash
scripts/bench-dsa-topk.sh <out> full
scripts/bench-edge0-io.sh target/edge0-logs/io-results.tsv
scripts/probe-gds.sh
scripts/checkpoint-gate.sh
bash -n scripts/bench-dsa-topk.sh scripts/bench-edge0-io.sh scripts/probe-gds.sh scripts/checkpoint-gate.sh
cargo clippy -p peregrine-model --example dsa_topk_bench   # my example only; see §5
```

## 1. DSA exact top-k benchmark (SYNTHETIC scores)

Harness: `crates/peregrine-model/examples/dsa_topk_bench.rs` +
`scripts/bench-dsa-topk.sh`. It times the shipped threshold/filter/compact
selection (`peregrine_model::dsa::select_topk`, bound
`min(N, k + max(k, 1024))`) against a full-sort oracle, sweeping
N ∈ {1024, 4096, 16384, 65536, 262144}, k ∈ {1, 64, 256, 1024, 4096, 16384,
N/2} (k < N), and 8 deterministic-seed score distributions (uniform,
gaussian, ascending, descending, heavy_ties, all_ties, nan_mixed 10%,
sparse_spike). Every one of the **232 configurations was verified identical
to the oracle** (selection set, ties, NaN-last, causal order, capacity
bound) before timing; medians of 9–51 reps, arms interleaved.

Selected rows from the full run (µs, median; ratio = oracle/filter):

| dist | N | k | filter | oracle | ratio |
|---|---|---|---|---|---|
| uniform | 4096 | 64 | 53.9 | 918.0 | 17.0× |
| uniform | 16384 | 256 | 239.3 | 5622.9 | 23.5× |
| uniform | 65536 | 256 | 577.0 | 29021.5 | 50.3× |
| uniform | 262144 | 256 | 1734.5 | 111458.9 | 64.3× |
| uniform | 262144 | 16384 | 8043.4 | 110968.8 | 13.8× |
| uniform | 262144 | 131072 | 20770.1 | 121048.4 | 5.8× |
| gaussian | 262144 | 1 | 1057.7 | 124541.8 | 117.8× |
| ascending | 4096 | 1024 | 102.8 | 24.8 | **0.24×** |
| ascending | 262144 | 131072 | 11427.8 | 3923.6 | **0.34×** |
| descending | 262144 | 1024 | 990.9 | 4074.2 | 4.1× |
| nan_mixed | 262144 | 256 | 2484.6 | 147852.9 | 59.5× |

Per-distribution oracle/filter ratio ranges over the sweep: uniform
3.1–104.7×, gaussian 3.2–117.8×, heavy_ties 2.0–21.6×, sparse_spike
1.9–31.9×, nan_mixed 3.0–64.9×, descending 0.8–4.1×, all_ties 0.9–10.1×,
ascending 0.24–1.36×. Overall range 0.24×–117.75×.

Reading (synthetic, this CPU, selection given the scores only):

- For unstructured scores the filter path is much faster than a full sort,
  and the advantage grows with N and shrinks as k → N/2.
- **Adversarial ascending scores reverse it**: every new element beats the
  threshold, so the candidate block compacts repeatedly, while the oracle's
  sort of an already-sorted index set is near-linear — the filter path is up
  to ~4× slower there. Real indexer scores are not ascending sequences, but
  the harness now measures the worst case instead of assuming it away.

Limits: scores are synthetic LCGs, not indexer scores from any checkpoint;
`score_keys` is still O(N) upstream and is **not** timed here; CPU Rust only
— no CUDA port and no DeepSelect kernel speedup is claimed.

## 2. IO engines over generated files (SYNTHETIC files, not real shards)

Harness: `scripts/bench-edge0-io.sh`, driving the existing `iobench`
example. Workload: 4 files × 256 MiB of deterministic generated pattern,
4 rings × 8 iters × 8 MB = 268,435,456 bytes per pass (no offset wrap),
engines mmap / pread / uring-buffered (direct=0, the comparable arm),
5 reps per arm, byte counts verified by `iobench` on every rep. Cold =
per-file `posix_fadvise(DONTNEED)` immediately before each read (global
`drop_caches` was not permitted, see header). Warm = one untimed warmup per
file, then timed reps with no eviction. RSS/page faults via the python3
rusage wrapper because `/usr/bin/time` is absent on this box.

Medians over 5 reps (all 6 arms completed; **every rep verified exactly
268,435,456 bytes**):

| state | engine | median GB/s | med maxrss KB | med minflt | med majflt |
|---|---|---|---|---|---|
| cold | mmap | 0.380 | 227805 | 69813 | 4 |
| cold | pread | 0.430 | 255284 | 65771 | 0 |
| cold | uring | 0.420 | 249096 | 65675 | 0 |
| warm | mmap | 0.430 | 254344 | 69828 | 4 |
| warm | pread | 0.440 | 245164 | 65772 | 0 |
| warm | uring | 0.450 | 250424 | 65676 | 0 |

Honest reading:

- All three engines verified identical byte counts at equal work; dispatch
  parity holds on this box.
- Per-rep spread is large (cold uring 0.29–0.44 GB/s, cold mmap 0.31–0.44),
  so the small median gaps — including mmap's slightly lower cold median —
  are **inside the noise floor** and are not an engine ranking.
- mmap shows ~4.1k more minor page faults per pass than pread/uring
  (69.8k vs 65.7k) — the mapping windows faulting pages in — and exactly 4
  major faults per rep vs 0; maxrss is comparable across engines (dominated
  by the 4×8×8 MiB landing buffers iobench allocates, not by the engine).
- **Cold/warm caveat**: cold ≈ warm for every engine on this exFAT USB
  filesystem. `posix_fadvise(DONTNEED)` eviction effectiveness cannot be
  verified on exFAT (and the device may cache internally), so these are
  *fadvise-cooled* numbers, not proven cold-device numbers. Global
  drop_caches was not permitted.
- p50/p99 latency and decode tok/s are **not** measured by this harness
  (iobench reports aggregate GB/s per pass); real-shard numbers still
  require a real checkpoint. Files generated are pattern blobs, not
  safetensors shards.

## 3. GDS probe verdict

`scripts/probe-gds.sh` run on this box (exit 1 = ran, requirement absent):

```
GPU hardware           ABSENT   nvidia-smi absent; /dev/nvidia* device nodes: 0
NVIDIA driver          ABSENT   no /proc/driver/nvidia/version, no loaded nvidia module, nvidia-smi unusable
CUDA toolkit (nvcc)    ABSENT   no nvcc on PATH, under $CUDA_HOME, or in /usr/local/cuda/bin
cuFile header          ABSENT   no cufile.h under $CUDA_HOME, /usr/local/cuda*, /usr/include, /opt/cuda*
cuFile library         ABSENT   ldconfig cache has no libcufile and no libcufile.so* in the standard CUDA lib dirs
VERDICT: GDS NOT CAPABLE on this box. Missing: GPU hardware NVIDIA driver CUDA toolkit (nvcc) cuFile header cuFile library
```

The deliverable is the codified per-requirement check: it exits 0 only when
GPU + driver + nvcc + cuFile header + library are all present.

## 4. Real-checkpoint gate search result

`scripts/checkpoint-gate.sh` (search mode) run on this box, exit 1:

- Searched `$COLI_MODEL` (unset), `~/models`, `<repo>/models`,
  `/home/cortix/models/GLM-5.2-colibri-int4-with-int8-mtp` (the path
  `bench-io-engines.sh` documents), `/mnt/models`, `/models` — **every
  location absent; 0 runnable checkpoint dirs found** (runnable =
  `config.json` + safetensors shards or `model_paths.json`).
- No reference-logits / `--text` artifacts were supplied or found.

Gate verdict printed by the script (nothing passed, correctly): owed are
(1) a runnable baseline checkpoint dir, (2) a distinct runnable candidate
dir, (3) token ids via a `--text` file or a `--reference-json` carrying ids
+ logits, (4) reference logits if not using the two-checkpoint `--text`
form, (5) a task-scored evaluation on top of flip-rate. When a real pair +
text are supplied, the script prints/runs exactly:

```bash
peregrine flip-rate <baseline-dir> <candidate-dir> --text <text-file>
```

and claims success only if that command actually ran and exited 0. Its
found-pair branch was exercised against throwaway dirs under `/tmp` purely
to verify the script logic (it printed the command above and exited 1 for
want of the binary) — that test is **not** a gate pass and used no real
artifacts.

## 5. Build/lint state during this run

- `bash -n` passes on all four new scripts.
- The example is rustfmt-clean; `cargo clippy -p peregrine-model --example
  dsa_topk_bench` reports no warnings in the new example. (One initial
  `match_overlapping_arm` warning in the example was fixed.)
- `cargo clippy -p peregrine-model --all-targets` could not complete because
  other workstreams' concurrent edits left the lib *test* target broken at
  run time (e.g. missing `BalancedPick`, mismatched types in their files) —
  not in any file owned here. Two earlier transient breaks from concurrent
  work (`statefp.rs` `Eq` derive, a `gpu.rs` comment line) were fixed by
  their owners mid-session; the DSA and IO harnesses were then built and run
  successfully against the shipped code.
