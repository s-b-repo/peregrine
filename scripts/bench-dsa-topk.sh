#!/usr/bin/env bash
# SYNTHETIC benchmark: exact DSA top-k threshold/filter/compact selection
# (peregrine_model::dsa::select_topk) vs the full-sort oracle it replaced.
#
# Scores come from deterministic in-memory LCGs in the example — not from a
# checkpoint or the lightning indexer, and this times CPU Rust selection only.
# No CUDA port or DeepSelect kernel speedup is claimed (docs/todo.md, Edge0).
#
#   scripts/bench-dsa-topk.sh [out-file] [quick|full]
#
# The example verifies every configuration against the oracle before timing
# it and exits nonzero on any mismatch, so a printed table implies parity.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
OUT=${1:-}
MODE=${2:-full}

echo "== SYNTHETIC DSA top-k benchmark (scripts/bench-dsa-topk.sh) =="
echo "date:  $(date -Is 2>/dev/null || date)"
echo "host:  $(uname -a)"
echo "cpu:   $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')"
echo "rustc: $(rustc --version 2>/dev/null)"

cargo build --release -p peregrine-model --example dsa_topk_bench
BIN=target/release/examples/dsa_topk_bench
[ -x "$BIN" ] || { echo "built example missing at $BIN" >&2; exit 1; }

ARGS=()
[ "$MODE" = "quick" ] && ARGS+=(quick)

if [ -n "$OUT" ]; then
    mkdir -p "$(dirname "$OUT")"
    "$BIN" "${ARGS[@]}" | tee "$OUT"
else
    "$BIN" "${ARGS[@]}"
fi
