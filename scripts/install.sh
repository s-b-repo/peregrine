#!/usr/bin/env bash
# peregrine installer — build the workspace binaries from this checkout and
# install them into a prefix (default ~/.local).
#
# Usage:
#   scripts/install.sh [--prefix DIR] [--cuda]
#
#   --prefix DIR   install destination (default $PREFIX or ~/.local)
#   --cuda         build with the CUDA feature (needs nvcc on the host)
#
# There are no published prebuilt binaries; this script is the install path
# (see docs/getting-started.md). It installs exactly two binaries:
# `peregrine` (stdio engine + offline subcommands) and `peregrine-serve`
# (OpenAI-compatible HTTP server).
set -euo pipefail

PREFIX="${PREFIX:-$HOME/.local}"
CUDA=0
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --cuda) CUDA=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "install.sh: unknown argument $1 (try --help)" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FEATURES=()
if [ "$CUDA" = 1 ]; then
    command -v nvcc >/dev/null 2>&1 || { echo "install.sh: --cuda needs nvcc on PATH (or CUDA_HOME set)" >&2; exit 1; }
    FEATURES=(--features cuda)
fi
command -v cargo >/dev/null 2>&1 || { echo "install.sh: cargo not found — install stable Rust >= 1.95 first" >&2; exit 1; }

echo "install.sh: building release binaries (prefix: $PREFIX${CUDA:+", cuda"})"
cargo build --release --locked -p peregrine-engine -p peregrine-serve "${FEATURES[@]}"

mkdir -p "$PREFIX/bin"
install -m 0755 target/release/peregrine "$PREFIX/bin/peregrine"
install -m 0755 target/release/peregrine-serve "$PREFIX/bin/peregrine-serve"

echo "install.sh: installed $PREFIX/bin/peregrine and $PREFIX/bin/peregrine-serve"
case ":$PATH:" in
    *":$PREFIX/bin:"*) ;;
    *) echo "install.sh: note: $PREFIX/bin is not on PATH — add it or use full paths" ;;
esac
