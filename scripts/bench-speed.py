#!/usr/bin/env python3
"""Extract token/sec from the latest peregrine-serve benchmark result.

Usage: bench-speed.py [results-dir]   (default: $MODEL_BENCH_RESULTS or
<repo>/model-bench/results; the peregrine server entry is matched by the
PEREGRINE_PORT env or the historical 8132 suffix)."""
import json, sys, glob, os
from pathlib import Path

if len(sys.argv) > 1:
    results_dir = sys.argv[1]
else:
    results_dir = os.environ.get(
        "MODEL_BENCH_RESULTS",
        str(Path(__file__).resolve().parent.parent / "model-bench" / "results"),
    )
PORT_SUFFIX = os.environ.get("PEREGRINE_PORT", "8132")
latest = sorted(glob.glob(f"{results_dir}/*.json"), key=os.path.getmtime)[-1]

with open(latest) as f:
    d = json.load(f)

for srv, data in d.get("servers", {}).items():
    if PORT_SUFFIX not in srv and not srv.startswith("peregrine_serve"):
        continue
    for r in data.get("results", []):
        if r.get("error"):
            continue
        tok = len(r["text"].split())
        sec = r["latency_ms"] / 1000.0
        if sec > 0 and tok > 0:
            print(f"{tok/sec:.2f}")
            exit(0)
print("0.0")
