#!/usr/bin/env bash
# GDS (GPUDirect Storage / cuFile) capability probe.
#
# Prints a per-requirement verdict — GPU hardware, NVIDIA driver, CUDA
# toolkit, cuFile header, cuFile library — each PRESENT/ABSENT with the
# evidence found, then an overall verdict. Running this probe fabricates
# nothing: on a box without a GPU/driver/cuFile it reports exactly that.
#
# Exit status: 0 = every requirement present (GDS capable), 1 = probe ran
# but at least one requirement absent, 2 = probe itself failed to run.
set -uo pipefail

declare -a MISSING=()

report() { # name status evidence
    printf '%-22s %-8s %s\n' "$1" "$2" "$3"
    [ "$2" = "ABSENT" ] && MISSING+=("$1")
}

echo "== GDS / cuFile capability probe =="
echo "host: $(uname -a)"
echo

# --- GPU hardware -----------------------------------------------------------
GPU_COUNT=0
GPU_EVIDENCE=""
for d in /dev/nvidia[0-9]*; do
    [ -e "$d" ] || continue
    GPU_COUNT=$((GPU_COUNT + 1))
done
if command -v nvidia-smi >/dev/null 2>&1; then
    SMI_OUT=$(nvidia-smi -L 2>/dev/null) && SMI_N=$(printf '%s\n' "$SMI_OUT" | grep -c '^GPU ' || true)
    [ "${SMI_N:-0}" -gt 0 ] 2>/dev/null && GPU_COUNT=$SMI_N
    GPU_EVIDENCE="nvidia-smi found: ${SMI_N:-0} GPU(s)"
else
    GPU_EVIDENCE="nvidia-smi absent; /dev/nvidia* device nodes: $GPU_COUNT"
fi
if [ "$GPU_COUNT" -gt 0 ]; then
    report "GPU hardware" PRESENT "$GPU_EVIDENCE (count=$GPU_COUNT)"
else
    report "GPU hardware" ABSENT "$GPU_EVIDENCE"
fi

# --- NVIDIA driver ----------------------------------------------------------
DRIVER_EVIDENCE=""
if [ -r /proc/driver/nvidia/version ]; then
    DRIVER_EVIDENCE=$(head -n1 /proc/driver/nvidia/version)
elif command -v lsmod >/dev/null 2>&1 && lsmod 2>/dev/null | grep -q '^nvidia'; then
    DRIVER_EVIDENCE="nvidia module loaded (lsmod)"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --version >/dev/null 2>&1; then
    DRIVER_EVIDENCE="nvidia-smi responds"
else
    DRIVER_EVIDENCE="no /proc/driver/nvidia/version, no loaded nvidia module, nvidia-smi unusable"
fi
if [ "$DRIVER_EVIDENCE" = "no /proc/driver/nvidia/version, no loaded nvidia module, nvidia-smi unusable" ]; then
    report "NVIDIA driver" ABSENT "$DRIVER_EVIDENCE"
else
    report "NVIDIA driver" PRESENT "$DRIVER_EVIDENCE"
fi

# --- CUDA toolkit -----------------------------------------------------------
CUDA_BIN=""
for c in "${CUDA_HOME:+$CUDA_HOME/bin/nvcc}" /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    [ -n "$c" ] && [ -x "$c" ] && { CUDA_BIN=$c; break; }
done
if [ -n "$CUDA_BIN" ]; then
    report "CUDA toolkit (nvcc)" PRESENT "$("$CUDA_BIN" --version 2>/dev/null | head -n1)"
else
    report "CUDA toolkit (nvcc)" ABSENT "no nvcc on PATH, under \$CUDA_HOME, or in /usr/local/cuda/bin"
fi

# --- cuFile header ----------------------------------------------------------
HEADER=""
for root in "${CUDA_HOME:-}" /usr/local/cuda /usr/include /opt/cuda; do
    [ -n "$root" ] && [ -e "$root/cufile.h" ] && { HEADER="$root/cufile.h"; break; }
    [ -n "$root" ] && [ -e "$root/include/cufile.h" ] && { HEADER="$root/include/cufile.h"; break; }
done
if [ -z "$HEADER" ]; then
    for root in /usr/local/cuda* /opt/cuda*; do
        [ -e "$root/include/cufile.h" ] && { HEADER="$root/include/cufile.h"; break; }
    done
fi
if [ -n "$HEADER" ]; then
    report "cuFile header" PRESENT "$HEADER"
else
    report "cuFile header" ABSENT "no cufile.h under \$CUDA_HOME, /usr/local/cuda*, /usr/include, /opt/cuda*"
fi

# --- cuFile library ---------------------------------------------------------
LIB=""
if command -v ldconfig >/dev/null 2>&1; then
    LIB=$(ldconfig -p 2>/dev/null | grep -i 'libcufile' | head -n1 | sed 's/^ *//')
fi
if [ -z "$LIB" ]; then
    for pat in /usr/local/cuda*/lib64/libcufile.so* /usr/local/cuda/lib64/libcufile.so* /usr/lib/x86_64-linux-gnu/libcufile.so* /usr/lib/libcufile.so*; do
        for f in $pat; do
            [ -e "$f" ] && { LIB=$(ls "$f" 2>/dev/null | head -n1); break; }
        done
        [ -n "$LIB" ] && break
    done
fi
if [ -n "$LIB" ]; then
    report "cuFile library" PRESENT "$LIB"
else
    report "cuFile library" ABSENT "ldconfig cache has no libcufile and no libcufile.so* in the standard CUDA lib dirs"
fi

echo
if [ "${#MISSING[@]}" -eq 0 ]; then
    echo "VERDICT: GDS CAPABLE — GPU, driver, CUDA toolkit, cuFile header and library all present."
    echo "(Component presence only; an end-to-end GDS read path is a separate, unbuilt item.)"
    exit 0
fi
echo "VERDICT: GDS NOT CAPABLE on this box. Missing: ${MISSING[*]}"
echo "Owed before any GDS work: a host with (1) an NVIDIA GPU, (2) the NVIDIA kernel driver, (3) the CUDA toolkit, (4) cuFile header (libcufile-dev / CUDA >= 11.8 GDS component), (5) libcufile.so."
exit 1
