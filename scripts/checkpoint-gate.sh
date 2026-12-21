#!/usr/bin/env bash
# Real-checkpoint gate for the Edge0 follow-up (docs/todo.md lines 163-166):
# find a runnable baseline+candidate checkpoint pair plus token ids (a --text
# file the baseline tokenizer encodes, or a --reference-json with its own ids
# and logits), then run `peregrine flip-rate --text`.
#
# This script NEVER prints success without the artifacts: success means the
# flip-rate command actually ran and exited 0 in this invocation. Anything
# less — no pair, no text/reference, no binary — prints exactly what is owed
# and exits nonzero. Flip-rate itself is top-1 agreement under teacher
# forcing on one text; it is not task accuracy, and a task-scored evaluation
# remains owed on top of it.
#
# Usage:
#   scripts/checkpoint-gate.sh                      # search only
#   BASELINE_DIR=… CANDIDATE_DIR=… TEXT_FILE=… scripts/checkpoint-gate.sh --run
#   scripts/checkpoint-gate.sh <baseline-dir> <candidate-dir> --text FILE --run
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BASELINE=${BASELINE_DIR:-}
CANDIDATE=${CANDIDATE_DIR:-}
TEXT=${TEXT_FILE:-}
REFERENCE=${REFERENCE_JSON:-}
RUN=0
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --run) RUN=1 ;;
        --text) shift; TEXT=${1:-} ;;
        --reference-json) shift; REFERENCE=${1:-} ;;
        --*) echo "unknown flag: $1" >&2; exit 2 ;;
        *) POS+=("$1") ;;
    esac
    shift
done
[ "${#POS[@]}" -ge 1 ] && BASELINE=${POS[0]}
[ "${#POS[@]}" -ge 2 ] && CANDIDATE=${POS[1]}

echo "== real-checkpoint flip-rate gate =="
echo "LABEL: searches for real artifacts only; no synthetic substitute is accepted and no success is claimed without them."

# --- runnable-dir check ------------------------------------------------------
check_dir() { # path label -> prints verdict, sets CHECK_OK
    local d=$1 label=$2
    CHECK_OK=0
    if [ -z "$d" ]; then echo "$label: (not specified)"; return; fi
    if [ ! -d "$d" ]; then echo "$label: $d — NOT FOUND (missing directory)"; return; fi
    local missing=""
    [ -f "$d/config.json" ] || missing="$missing config.json"
    # Container shapes this engine loads: *.safetensors shards or a model_paths.json manifest.
    if ls "$d"/*.safetensors >/dev/null 2>&1 || [ -f "$d/model_paths.json" ]; then
        :
    else
        missing="$missing shards(*.safetensors|model_paths.json)"
    fi
    if [ -z "$missing" ]; then
        CHECK_OK=1
        echo "$label: $d — RUNNABLE (config.json + shards present)"
    else
        echo "$label: $d — NOT RUNNABLE (missing:$missing)"
    fi
}

echo "-- explicit pair --"
check_dir "$BASELINE" "baseline"
BASE_OK=$CHECK_OK
check_dir "$CANDIDATE" "candidate"
CAND_OK=$CHECK_OK

echo "-- searched candidate locations --"
declare -a ROOTS=()
[ -n "${COLI_MODEL:-}" ] && ROOTS+=("$COLI_MODEL")
ROOTS+=("$HOME/models" "$ROOT/models" "/home/cortix/models/GLM-5.2-colibri-int4-with-int8-mtp" "/mnt/models" "/models")
declare -a FOUND=()
for r in "${ROOTS[@]}"; do
    if [ ! -d "$r" ]; then
        echo "search: $r — absent"
        continue
    fi
    # The root itself plus immediate children carrying a config.json (bounded depth).
    while IFS= read -r cfg; do
        d=$(dirname "$cfg")
        check_dir "$d" "found"
        [ "$CHECK_OK" = 1 ] && FOUND+=("$d")
    done < <(find "$r" -maxdepth 2 -name config.json 2>/dev/null | sort | head -n 50)
done
echo "runnable checkpoint dirs found in search: ${#FOUND[@]}"
for d in ${FOUND[@]+"${FOUND[@]}"}; do echo "  runnable: $d"; done

# A pair can also be assembled from the search when exactly the two dirs are
# distinct; never guess which two when more are runnable.
if [ "$BASE_OK" = 0 ] && [ "$CAND_OK" = 0 ] && [ "${#FOUND[@]}" -eq 2 ] && [ "${FOUND[0]}" != "${FOUND[1]}" ]; then
    BASELINE=${FOUND[0]}; CANDIDATE=${FOUND[1]}; BASE_OK=1; CAND_OK=1
    echo "assembled search pair: baseline=$BASELINE candidate=$CANDIDATE"
fi

echo "-- token ids / reference logits --"
REF_OK=0
if [ -n "$REFERENCE" ]; then
    if [ -s "$REFERENCE" ]; then REF_OK=1; echo "reference-json: $REFERENCE — present"; else echo "reference-json: $REFERENCE — MISSING/EMPTY"; fi
else
    echo "reference-json: (not specified; searched runnable dirs for *logits*.json / *reference*.json)"
    for d in ${FOUND[@]+"${FOUND[@]}"}; do
        find "$d" -maxdepth 2 \( -name '*logits*.json' -o -name '*reference*.json' \) 2>/dev/null | head -n 5 | while read -r f; do echo "  candidate reference file: $f"; done
    done
fi
TEXT_OK=0
if [ -n "$TEXT" ]; then
    if [ -s "$TEXT" ]; then TEXT_OK=1; echo "text: $TEXT — present"; else echo "text: $TEXT — MISSING/EMPTY"; fi
else
    echo "text: (not specified — flip-rate without --text falls back to a SYNTHETIC corpus, which this gate does not accept)"
fi

# --- verdict -----------------------------------------------------------------
CMD_BIN=${PEREGRINE_BIN:-$ROOT/target/release/peregrine}
if [ "$BASE_OK" = 1 ] && [ "$CAND_OK" = 1 ] && [ "$BASELINE" != "$CANDIDATE" ] && { [ "$TEXT_OK" = 1 ] || [ "$REF_OK" = 1 ]; }; then
    if [ "$REF_OK" = 1 ]; then
        printf -v CMD '%s flip-rate %s --reference-json %s' "$CMD_BIN" "$BASELINE" "$REFERENCE"
    else
        printf -v CMD '%s flip-rate %s %s --text %s' "$CMD_BIN" "$BASELINE" "$CANDIDATE" "$TEXT"
    fi
    echo
    echo "artifacts complete. command:"
    echo "  $CMD"
    if [ "$RUN" != 1 ]; then
        echo "NOT RUN (pass --run to execute). No gate result is claimed."
        exit 1
    fi
    if [ ! -x "$CMD_BIN" ]; then
        echo "binary missing at $CMD_BIN — build it first: cargo build --release -p peregrine-engine"
        echo "No gate result is claimed."
        exit 1
    fi
    echo "running…"
    if [ "$REF_OK" = 1 ]; then
        "$CMD_BIN" flip-rate "$BASELINE" --reference-json "$REFERENCE"
    else
        "$CMD_BIN" flip-rate "$BASELINE" "$CANDIDATE" --text "$TEXT"
    fi
    st=$?
    if [ "$st" = 0 ]; then
        echo "GATE RESULT: flip-rate completed (exit 0). This is top-1 agreement under teacher forcing on one text corpus — NOT task accuracy; the task-scored quality evaluation is still owed."
        exit 0
    fi
    echo "GATE RESULT: flip-rate FAILED (exit $st). No pass is claimed."
    exit 1
fi

echo
echo "GATE: NOT RUN — artifacts owed (nothing below is optional for a pass):"
[ "$BASE_OK" = 1 ] || echo "  1. baseline checkpoint dir: runnable (config.json + safetensors shards / model_paths.json), on disk and immutable while read"
[ "$CAND_OK" = 1 ] || echo "  2. candidate checkpoint dir: runnable, in the same container format, distinct from the baseline"
{ [ "$TEXT_OK" = 1 ] || [ "$REF_OK" = 1 ]; } || echo "  3. token ids: either a --text file (flip-rate encodes it with the baseline tokenizer) OR a --reference-json carrying its own token ids + reference logits"
[ "$REF_OK" = 1 ] || echo "  4. reference logits: a *-logits.json / --reference-json produced by the reference implementation on those token ids (only if not using the two-checkpoint --text form)"
echo "  5. task-scored quality evaluation on top of flip-rate (flip-rate alone is never task accuracy)"
echo "searched: \$COLI_MODEL, ~/models, $ROOT/models, /home/cortix/models/GLM-5.2-colibri-int4-with-int8-mtp, /mnt/models, /models (depth 2)"
exit 1
