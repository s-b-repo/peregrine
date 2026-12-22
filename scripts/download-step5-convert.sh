#!/usr/bin/env bash
# download-step5-convert.sh — shard-by-shard download → convert → delete
# pipeline for the REAL Step 5 Preview FP8 checkpoint (600B params, ~635 GiB
# of language shards at ~3.4 MB/s measured HF bandwidth ≈ 52 h of transfer;
# conversion overlaps nothing — it runs per shard between downloads).
#
# Peak disk stays bounded (~one source shard + converted output so far,
# ≈350 GiB worst case) because each source shard is deleted right after its
# conversion. Resumable: converted shards are skipped, in-flight downloads
# resume with curl -C -.
#
# Env:
#   STEP5_WORK   work dir (default <repo>/step5-work)
#   HF_REPO      HF repo id (default stepfun-ai/Step-5-Preview)
#   MIN_FREE_GB  abort a shard download below this free space (default 60)
#
# Final state: $STEP5_WORK/peregrine-step5/ is a loadable peregrine
# container (serve with COLI_STREAM=1 — 11 GB RAM cannot hold it resident;
# experts stream from disk).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${STEP5_WORK:-$ROOT/step5-work}"
HF_REPO="${HF_REPO:-stepfun-ai/Step-5-Preview}"
MIN_FREE_GB="${MIN_FREE_GB:-60}"
HF_DIR="$WORK/hf"
OUT_DIR="$WORK/peregrine-step5"
IMP="$ROOT/target/release/peregrine-import-step5"
mkdir -p "$HF_DIR" "$OUT_DIR"

ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }
log() { echo "[$(ts)] [step5-pipeline] $*"; }

if [ ! -x "$IMP" ]; then
    log "building importer..."
    cargo build --release --locked -p peregrine-tools --bin peregrine-import-step5
fi

# Small files first (config/index/tokenizer): the index drives the shard loop.
# config+index are required; the rest are optional sidecars (not every repo
# ships every one — the FP8 repo has no generation_config.json).
for f in config.json model.safetensors.index.json tokenizer.json; do
    if [ ! -s "$HF_DIR/$f" ]; then
        log "fetch $f"
        curl -fL -C - --retry 5 --retry-delay 10 -o "$HF_DIR/$f" \
            "https://huggingface.co/$HF_REPO/resolve/main/$f"
    fi
done
for f in tokenizer_config.json generation_config.json chat_template.jinja special_tokens_map.json; do
    if [ ! -s "$HF_DIR/$f" ]; then
        curl -fL -C - --retry 3 --retry-delay 10 -o "$HF_DIR/$f" \
            "https://huggingface.co/$HF_REPO/resolve/main/$f" 2>/dev/null \
            || log "optional sidecar $f not in repo — continuing without it"
    fi
done

mapfile -t SHARDS < <(python3 - "$HF_DIR/model.safetensors.index.json" <<'PY'
import json, sys
idx = json.load(open(sys.argv[1]))
files = sorted({v for v in idx["weight_map"].values()
                if v.startswith("model-") and not v.startswith("model-mtp") and not v.startswith("model-vit")})
print("\n".join(files))
PY
)

total=${#SHARDS[@]}
log "language shards: $total"
n=0
for shard in "${SHARDS[@]}"; do
    n=$((n + 1))
    if [ -f "$OUT_DIR/$shard" ]; then
        log "[$n/$total] $shard already converted — skipping (removing source if present)"
        rm -f "$HF_DIR/$shard"
        continue
    fi
    free_gb=$(df -Pk "$WORK" | awk 'NR==2 {print int($4/1048576)}')
    if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
        log "ABORT: only ${free_gb} GiB free (< ${MIN_FREE_GB} GiB floor) before $shard"
        exit 1
    fi
    log "[$n/$total] downloading $shard (free ${free_gb} GiB; ~3.4 MB/s sustained → hours per full pass)"
    curl -fL -C - --retry 5 --retry-delay 15 -o "$HF_DIR/$shard" \
        "https://huggingface.co/$HF_REPO/resolve/main/$shard"
    log "[$n/$total] converting $shard"
    "$IMP" --shard "$shard" "$HF_DIR" "$OUT_DIR"
    rm -f "$HF_DIR/$shard"
    log "[$n/$total] done $shard (source deleted)"
done

log "finalizing (config + sidecars + completeness check)"
"$IMP" --config-only "$HF_DIR" "$OUT_DIR"
log "COMPLETE: loadable container at $OUT_DIR"
log "serve/bench it with: COLI_STREAM=1 COLI_MODEL=$OUT_DIR peregrine-serve --model $OUT_DIR --port 8132"
