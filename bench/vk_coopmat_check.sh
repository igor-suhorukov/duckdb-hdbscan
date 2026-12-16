#!/usr/bin/env bash
# Regression for the first FP16 K1/K2 pipeline lookup taking the probe lock twice.
# Usage after bench/build.sh: bench/vk_coopmat_check.sh [device]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
timing="${STAGE_TIMING:-$here/build/stage_timing}"
[[ -x "$timing" ]] || { echo "run bench/build.sh first" >&2; exit 1; }

vectors="$(mktemp)"
trap 'rm -f "$vectors"' EXIT
# Include partial row and dimension tiles. The harness runs both cold and warm fits.
python3 - "$vectors" <<'PY'
import random, struct, sys

m, n = 257, 33
rng = random.Random(21)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("=4sII", b"HDBV", m, n))
    for i in range(m):
        row = [(i % 3 == j % 3) + rng.random() * 0.2 for j in range(n)]
        f.write(struct.pack(f"={n}f", *row))
PY

export DUCKDB_HDBSCAN_VULKAN_DEVICE="${1:-${DUCKDB_HDBSCAN_VULKAN_DEVICE:-}}"
export DUCKDB_HDBSCAN_VULKAN_TRACE=1
status=0
log=$(timeout -k 2s 30s "$timing" "$vectors" --m 257 --min-samples 5 --gpu-coopmat 2>&1) || status=$?
printf '%s\n' "$log"
if (( status != 0 )); then exit "$status"; fi
if grep -q '^gate .*REFUSED' <<<"$log"; then exit 77; fi

# A skipped arm or an FP32 fallback must never look like a passing FP16 test.
grep -q 'distances via coopmat fp16' <<<"$log"
grep -q 'fp32 256, coopmat 256, want 256 .* ok; coopmat arm deterministic' <<<"$log"
