#!/usr/bin/env bash
# SYNTHETIC-FILE IO engine sweep: COLI_IO_ENGINE=mmap vs pread vs uring over
# generated shard-like files, cold (per-file fadvise-evicted) and warm.
#
# These are NOT real checkpoints and NOT SSD throughput claims about the
# production model path: the files are deterministic generated blobs sized
# like shards, read through the same `iobench` example the small-file smoke
# checks use (which verifies byte counts on every read). What this harness
# can establish here is engine dispatch, byte-count parity at equal work,
# relative latency on THIS box, and per-run RSS / page-fault counts. Real-shard
# mmap-vs-pread/uring numbers still require a real checkpoint (docs/todo.md).
#
# Cold/warm: global drop_caches needs root and is attempted ONLY when the
# knobs file is already writable by this user (never via sudo). Otherwise the
# cold arm evicts each file with posix_fadvise(DONTNEED) immediately before
# its read — the same no-root mechanism bench-io-engines.sh uses — and the
# output says so. If the workdir sits on tmpfs the warning says the sweep is
# measuring RAM, not a device.
#
# Env knobs: SIZE_MB FILES BLK_MB RINGS ITERS REPS WORKDIR
#   usage: scripts/bench-edge0-io.sh [out-tsv]
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
OUT=${1:-}
BIN=${BIN_IOBENCH:-target/release/examples/iobench}
SIZE_MB=${SIZE_MB:-256}
FILES=${FILES:-4}
BLK_MB=${BLK_MB:-8}
RINGS=${RINGS:-4}
ITERS=${ITERS:-8}
REPS=${REPS:-5}
WORK=${WORKDIR:-$ROOT/target/edge0-io-bench}
TSV=$WORK/results.tsv
LOGDIR=$WORK/logs

mkdir -p "$WORK" "$LOGDIR"

echo "== SYNTHETIC-FILE IO engine sweep (mmap / pread / uring) =="
echo "LABEL: generated shard-like files, not real safetensors shards; dispatch/count parity + relative latency on this box only."
echo "date:  $(date -Is 2>/dev/null || date)"
echo "host:  $(uname -a)"

FSTYPE=$(stat -f -c %T "$WORK" 2>/dev/null || df -T "$WORK" 2>/dev/null | awk 'NR==2{print $2}')
case "$FSTYPE" in
    tmpfs | tmpfs*)
        echo "WARNING: workdir $WORK is on tmpfs ($FSTYPE) — this sweep measures RAM/pagecache behaviour, not a storage device."
        ;;
    *)
        echo "workdir: $WORK (fs: ${FSTYPE:-unknown})"
        ;;
esac

# --- drop_caches permission (checked, never escalated) ----------------------
if [ -w /proc/sys/vm/drop_caches ]; then
    sync 2>/dev/null || true
    echo 3 > /proc/sys/vm/drop_caches 2>/dev/null \
        && echo "drop_caches: permitted, dropped before the sweep" \
        || echo "drop_caches: writable check passed but the write failed; using per-file fadvise only"
    DROP_LABEL="drop_caches+per-file-fadvise"
else
    echo "drop_caches: NOT permitted for this user (/proc/sys/vm/drop_caches not writable; no sudo attempted) — cold arm uses per-file posix_fadvise(DONTNEED) only"
    DROP_LABEL="per-file-fadvise-only"
fi

# --- build iobench if needed -------------------------------------------------
if [ ! -x "$BIN" ]; then
    echo "building iobench: cargo build --release -p peregrine-io --example iobench"
    cargo build --release -p peregrine-io --example iobench || { echo "BUILD FAILED" >&2; exit 2; }
fi
[ -x "$BIN" ] || { echo "no iobench at $BIN" >&2; exit 2; }

# --- generate shard-like files (deterministic pattern, exact size) ----------
NEED_BYTES=$((SIZE_MB * 1024 * 1024))
WORK_BYTES=$((RINGS * ITERS * BLK_MB * 1024 * 1024))
if [ "$WORK_BYTES" -gt "$NEED_BYTES" ]; then
    echo "WARNING: per-pass work $WORK_BYTES bytes exceeds file size $NEED_BYTES — offsets wrap and later reads hit page cache (equal-wrap across engines, but not a device measure)."
fi
for i in $(seq 0 $((FILES - 1))); do
    f=$WORK/shard-like-$i.bin
    cur=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$cur" != "$NEED_BYTES" ]; then
        python3 - "$f" "$SIZE_MB" <<'PY'
import sys
path, mb = sys.argv[1], int(sys.argv[2])
chunk = bytes(range(256)) * 4096  # 1 MiB deterministic pattern
with open(path, "wb") as fh:
    for _ in range(mb):
        fh.write(chunk)
PY
        echo "generated $f ($SIZE_MB MiB, deterministic pattern)"
    fi
done

drop_file() {
    python3 -c "
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)" "$1" 2>/dev/null
}

# --- one timed iobench run; normalised timev lands in $LOGDIR/<tag>.timev ---
# Uses /usr/bin/time -v when present; else a python3 RUSAGE_CHILDREN wrapper
# (fresh wrapper per run, so ru_maxrss is this child's peak and the fault
# counters are this child's totals).
run_timed() { # engine file tag
    local engine=$1 file=$2 tag=$3
    local log=$LOGDIR/$tag.log tv=$LOGDIR/$tag.timev
    if [ -x /usr/bin/time ]; then
        /usr/bin/time -v "$BIN" "$file" "$BLK_MB" "$ITERS" "$RINGS" 0 "$engine" 1 >"$log" 2>"$tv.raw"
        local st=$?
        {
            echo "elapsed_s $(grep 'Elapsed (wall clock)' "$tv.raw" | awk '{print $NF}')"
            echo "maxrss_kb $(grep 'Maximum resident set size' "$tv.raw" | awk '{print $NF}')"
            echo "minflt $(grep 'Minor (requiring only' "$tv.raw" | awk '{print $NF}')"
            echo "majflt $(grep 'Major (requiring I/O)' "$tv.raw" | awk '{print $NF}')"
            echo "status $st"
        } >"$tv"
    else
        python3 - "$log" "$tv" "$BIN" "$file" "$BLK_MB" "$ITERS" "$RINGS" 0 "$engine" 1 <<'PY'
import resource, subprocess, sys, time
log, tv, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
before = resource.getrusage(resource.RUSAGE_CHILDREN)
t0 = time.monotonic()
rc = subprocess.run(cmd, stdout=open(log, "wb"), stderr=subprocess.STDOUT).returncode
after = resource.getrusage(resource.RUSAGE_CHILDREN)
with open(tv, "w") as fh:
    fh.write(f"elapsed_s {time.monotonic() - t0:.6f}\n")
    fh.write(f"maxrss_kb {after.ru_maxrss}\n")
    fh.write(f"minflt {after.ru_minflt - before.ru_minflt}\n")
    fh.write(f"majflt {after.ru_majflt - before.ru_majflt}\n")
    fh.write(f"status {rc}\n")
PY
    fi
    if [ -x /usr/bin/time ]; then echo "(time -v)"; else echo "(python3 rusage wrapper; /usr/bin/time absent)"; fi >/dev/null
    return 0
}

tvget() { awk -v k="$2" '$1==k{print $2}' "$1" 2>/dev/null; }

echo "workload: $RINGS rings x $ITERS iters x $BLK_MB MB = $WORK_BYTES bytes per pass over $SIZE_MB MiB files; engines mmap/pread/uring(buffered, direct=0); cold=$DROP_LABEL"
echo "timev: $([ -x /usr/bin/time ] && echo '/usr/bin/time -v' || echo 'python3 rusage wrapper (/usr/bin/time absent)')"
echo "state	engine	rep	file	gbs	bytes_verified	maxrss_kb	minflt	majflt	elapsed_s	status" > "$TSV"

OK_ARMS=0
for state in cold warm; do
    for engine in mmap pread uring; do
        arm_ok=1
        if [ "$state" = warm ]; then
            # One untimed pass per file so the timed reps really are warm.
            for i in $(seq 0 $((FILES - 1))); do
                "$BIN" "$WORK/shard-like-$i.bin" "$BLK_MB" "$ITERS" "$RINGS" 0 "$engine" 1 >"$LOGDIR/warmup-$engine-$i.log" 2>&1 || true
            done
        fi
        for rep in $(seq 1 "$REPS"); do
            f=$WORK/shard-like-$((rep % FILES)).bin
            [ "$state" = cold ] && drop_file "$f"
            tag="$state-$engine-$rep"
            run_timed "$engine" "$f" "$tag"
            log=$LOGDIR/$tag.log tv=$LOGDIR/$tag.timev
            gbs=$(grep -oE -- '-> [0-9.]+ GB/s' "$log" 2>/dev/null | grep -oE '[0-9.]+' | head -n1)
            byt=$(grep -oE '[0-9]+ bytes \(verified\)' "$log" 2>/dev/null | grep -oE '[0-9]+' | head -n1)
            st=$(tvget "$tv" status); [ -n "$st" ] || st=missing
            if [ "$st" != 0 ] || [ -z "${gbs:-}" ]; then
                arm_ok=0
                echo "ARM FAIL state=$state engine=$engine rep=$rep status=$st — tail: $(tail -n 2 "$log" 2>/dev/null | tr '\n' ' ')"
            fi
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$state" "$engine" "$rep" "$(basename "$f")" "${gbs:-NA}" "${byt:-NA}" \
                "$(tvget "$tv" maxrss_kb)" "$(tvget "$tv" minflt)" "$(tvget "$tv" majflt)" "$(tvget "$tv" elapsed_s)" "$st" >> "$TSV"
        done
        [ "$arm_ok" = 1 ] && OK_ARMS=$((OK_ARMS + 1))
    done
done

echo
echo "== summary (medians over reps; synthetic-file, this box only) =="
python3 - "$TSV" <<'PY'
import statistics, sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])][1:]
groups = {}
for r in rows:
    if len(r) == 11:
        groups.setdefault((r[0], r[1]), []).append(r)
print(f"{'state':<6} {'engine':<7} {'n_ok':>4} {'median GB/s':>12} {'bytes_verified':>15} {'med maxrss KB':>14} {'med minflt':>11} {'med majflt':>11}")
for (state, engine) in sorted(groups):
    g = groups[(state, engine)]
    ok = [r for r in g if r[10] == "0" and r[4] != "NA"]
    if not ok:
        print(f"{state:<6} {engine:<7} {0:>4}  ARM DID NOT RUN — see ARM FAIL lines and logs")
        continue
    med = lambda i: statistics.median(float(r[i]) for r in ok if r[i] not in ("", "NA"))
    byt = ",".join(sorted({r[5] for r in ok}))
    print(f"{state:<6} {engine:<7} {len(ok):>4} {med(4):>12.3f} {byt:>15} {med(6):>14.0f} {med(7):>11.0f} {med(8):>11.0f}")
PY

echo
echo "Arms completed cleanly: $OK_ARMS of 6 (3 engines x cold/warm). Per-run logs: $LOGDIR"
echo "interpretation limit: generated files on this box/host FS; dispatch + byte-count parity + relative latency only — not real-shard throughput, decode tok/s, or p50/p99 of the model path."
[ -n "$OUT" ] && cp "$TSV" "$OUT"
[ "$OK_ARMS" -gt 0 ]
