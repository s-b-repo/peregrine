# scripts/ index

Every script in this directory, grouped by purpose. Machine-specific
operator tooling (hardcoded model paths, dated one-off waves) is marked as
such — those scripts are evidence of how a measurement was run, not part of
the reusable harness; the reusable bench/serve scripts take their targets
from the environment (`COLI_MODEL`, `PEREGRINE_ROOT`) and run anywhere.

## Quality gates (CI runs these)

| Script | What |
|---|---|
| `audit-bad-patterns.sh` | Panic/UB/suppression gate over first-party Rust + vendored-tokenizer ratchet (`audit-token-baseline.txt`) + reachability. `--strict` is the CI gate. |
| `audit-reachability.py` | The audit's [R] section: `pub fn`s with no production caller. |
| `check-doc-links.py` | Relative markdown links must resolve to existing files (CI gate). |

## Install & serve

| Script | What |
|---|---|
| `install.sh` | Build + install `peregrine` and `peregrine-serve` into a prefix (`--prefix`, `--cuda`). The supported install path — no prebuilt binaries are published. |
| `start-serve.sh` | Launch a native checkpoint or an Omni suite with the OpenAI-compatible API. |
| `serve-glm52-cuda.sh` | Operator launch profile: GLM-5.2 + CUDA with this repo's measured tuning. Machine-specific paths. |
| `ollama-proxy.py` | Translate Ollama's Qwen3 `reasoning` field to `content` for OpenAI-compatible clients. |
| `run_glm.py` | Drive the stdio engine (`GEN`/decode round-trip) — the stdio coherence harness. |

## Benchmarks (reusable)

| Script | What |
|---|---|
| `bench-measure.sh` | Instrumented isolated-batch measurement; writes `BUILD.txt` provenance (git rev, dirty count, rustc, kernel, governor) per run dir. |
| `bench-arms.sh` | Multi-arm decode-throughput A/B (`peregrine bench` per arm, fresh process each). |
| `bench-io-engines.sh` | `COLI_IO_ENGINE` A/B: uring-buffered vs pread vs uring-O_DIRECT. |
| `bench-b1-isolate.sh` | B=1 knob isolation with repeats. |
| `bench-prefetch-arms.sh` | Isolate the warm cache's low hit rate, one arm per hypothesis. |
| `bench-serve-batch.sh` | Aggregate decode throughput vs serve batch depth. |
| `bench-serve-envarms.sh` | A/B environment profiles over the serving path at fixed batch depth. |
| `bench-serve-lanes.sh` | Sweep `COLI_PREFETCH_LANES` over the serving path, report medians. |
| `bench-serve-arrivals.py` | Open-loop load (fixed request *rate*) — finds the saturation knee. |
| `bench-serve-gaps.py` | Inter-token gap percentiles over concurrent SSE streams. |
| `bench-serve-lanes.py` | Concurrent streaming completions vs a running `peregrine-serve`. |
| `bench-speed.py` | Extract tok/s from the latest `model-bench` result JSON. |
| `prefetch-stale-ab.sh` | `COLI_PREFETCH_STALE_DROP` A/B (dated wave evidence). |
| `runstat.py` | Run a command, report wall time + peak RSS (a `/usr/bin/time -v` stand-in). |
| `kvstore-smoke.sh` | End-to-end smoke for the disk-persisted KV session store. |
| `test-aarch64.sh` | Build and *run* the CPU kernels as real aarch64 code under qemu. |

## Model preparation

| Script | What |
|---|---|
| `download-qwen3.8-27b.sh` | Download the Qwen3.8-27B bf16 source (Track C evidence script). |
| `qwen-download-import.sh` | Download Qwen3.8-27B from HF, verify checksums, import to a container. |
| `qwen-refix-shards.sh` | Re-download corrupt HF shards (Gate-0 recovery). |
| `qwen-parity-reference.py` | Dump the HF bf16 reference `{"tokens", "argmax"}` that `peregrine flip-rate --reference-json` consumes. |
| `download-step5-convert.sh` | Real Step5 pipeline: shard-by-shard download → `peregrine-import-step5` convert → delete source (disk-bounded, resumable; ~635 GiB FP8 at measured ~3.4 MB/s ≈ 52 h transfer). |
| `plan-shard-split.py` | Plan a bandwidth-proportional multi-device shard split; emit a verifiable move script. |
| `build-model-tier.sh` | Build the model storage tier (M4 campaign; run as root on the operator box). |
| `finish-model-migration.sh` | Finish a 5-drive migration after `peregrine-reshard` has written + verified. |
| `swap-shard-links.sh` | Verify pre-copied shard groups against originals, swap links (M4a). |
| `heat-pass.sh` | Produce the routing-heat profile `peregrine-requantize --tier-hot-frac` consumes. |

## Auto-improve watchdog suite (operator infra)

Keeps the self-improvement loop alive for a 1-week window. Root-relative
(`PEREGRINE_ROOT` overrides); state files (`.watchdog-start.time`,
`auto-improve-loop.pid`, `auto-improve-loop.log`) live at the repo root and
are gitignored.

| Script | What |
|---|---|
| `loop-watchdog.sh` | The watchdog itself: stamps/checks the 1-week window, restarts the loop when its PID is dead, stops scheduling at expiry. Invoked by systemd timer, crontab, or the fallback loops. |
| `cron-watchdog-loop.sh` | User-space mini-cron fallback (every 2 min; skips when the systemd timer is active). |
| `crontab-backup.sh` | Lightweight background loop invoking the watchdog every 2 min. |
| `start-cron-watchdog-fallback.sh` | Daemonizes `cron-watchdog-loop.sh`. |
| `check-watchdog-status.sh` | One-shot status report (timer, fallback loop, loop PID, Ollama, log tail). |
| `peregrine-crontab` | Crontab fragment installing the 2-minute watchdog entry. |
| `auto-improve-loop.sh` | Entry point delegating to the unbreakable implementation. |
| `auto-improve-loop-unbreakable.sh` | The loop itself (OpenCode via Ollama; SIGTERM/SIGINT-proof by design). Operator-machine specific. |
| `opencode-prompt.txt` | Prompt text fed to the loop's OpenCode runs. |

## Dated one-off waves (evidence, not harness)

| Script | What |
|---|---|
| `bench-queue-2026-08-15.sh` | Serialized bench queue for the 2026-08-15 confirmation wave. |
| `bench-queue-phase2-2026-08-15.sh` | Phase 2 of that queue (glob-order fix). |
| `bench-queue-phase3-2026-08-15.sh` | Phase 3 (late-enabled jobs). |
| `overnight-2026-08-13.sh` | One-shot measurement chain, 2026-08-13 wave. |
| `overnight-2026-08-15.sh` | One-shot measurement chain, 2026-08-15 ds4-port wave. |
| `setup-glm53-dflash2.sh` | One-off GLM-5.3-Flash-DFlash2 setup. |
| `throughput-env.sh` | Throughput env profile for the 2-tok/s-aggregate campaign (M1). |

Dated scripts hardcode their wave's jobs and paths by design: they exist so
the numbers in `bench-data/` stay reproducible *as run*, not as a general
harness. Parameterize (env-driven model/queue dirs) before reusing one.
