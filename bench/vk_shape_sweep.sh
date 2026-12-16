#!/usr/bin/env bash
# vk_shape_sweep.sh — §7.1's equivalence sweep, made re-runnable.
#
# The plan's §7.1 asks for m x n x metric coverage against the CPU, and both
# Phase 2a (§5.3c) and Phase 3 (§5.5c) report a count from it.  This is the
# script that produces those counts.
#
#   bench/vk_shape_sweep.sh <vectors.f32> [device] [mode] [metrics...]
#
#     device   Vulkan device index (bench/vk_probe lists them).  Default 1.
#     mode     mst      — Phase 2a: the full GPU MST against ComputeCoreDists + PrimMST
#              medoids  — Phase 3: K3's medoid rows against ComputeMedoidsCpu
#     metrics  default: euclidean
#
# Every cell must come back exact: identical MST edge sets, or identical medoid
# rows.  A cell that reports no work is counted separately and is not a pass —
# the smallest m produce no clusters at all, and for medoids K3's profitability
# gate would refuse most real shapes, so this forces that half of the gate off
# (DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE): the sweep is about correctness across
# tile boundaries, not about whether the GPU is the faster choice.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"

vectors="${1:?usage: $0 <vectors.f32> [device] [mode] [metrics...]}"
device="${2:-1}"
mode="${3:-mst}"
shift 3 2>/dev/null || shift $#
metrics=("$@")
[[ ${#metrics[@]} -eq 0 ]] && metrics=(euclidean)

case "$mode" in
    mst)     flag="--gpu-mst";     mcs=3; ms=1; probe="^edges " ;;
    medoids) flag="--gpu-medoids"; mcs=2; ms=1; probe="^agree " ;;
    *) echo "mode must be mst or medoids" >&2; exit 2 ;;
esac

timing="$here/build/stage_timing"
[[ -x "$timing" ]] || { echo "run bench/build.sh first" >&2; exit 1; }

pass=0; fail=0; nowork=0
for m in 2 3 64 65 300 2000; do
  for n in 1 7 16 17 128 768; do
    for metric in "${metrics[@]}"; do
      out=$(DUCKDB_HDBSCAN_VULKAN=1 DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE=1 \
            DUCKDB_HDBSCAN_VULKAN_DEVICE="$device" \
            "$timing" "$vectors" "$flag" --m "$m" --dims "$n" \
                --min-cluster-size "$mcs" --min-samples "$ms" --metric "$metric" 2>&1)
      if grep -q "^gate   : REFUSED" <<<"$out"; then
        nowork=$((nowork + 1)); continue
      fi
      if grep -qE "MISMATCH|FAILED" <<<"$out"; then
        fail=$((fail + 1)); echo "FAIL   m=$m n=$n $metric"
        grep -E "$probe|^gpu |^medoid" <<<"$out"; continue
      fi
      # mst: no edge unique to either side.  medoids: no row differs.
      if [[ "$mode" == mst ]]; then
        unique=$(sed -n 's/.*, \([0-9]*\) unique to one side.*/\1/p' <<<"$out")
        ok=$([[ "$unique" == "0" ]] && echo yes || echo no)
      else
        differ=$(sed -n 's/.*(\([0-9]*\) rows differ).*/\1/p' <<<"$out")
        ok=$([[ "$differ" == "0" ]] && echo yes || echo no)
      fi
      if [[ "$ok" == yes ]]; then
        pass=$((pass + 1))
      else
        fail=$((fail + 1)); echo "DIFFER m=$m n=$n $metric"
        grep -E "^mst |^agree |^         (cpu|gpu)-only|^         cluster " <<<"$out" | head -4
      fi
    done
  done
done

echo "device $device, mode $mode, metrics ${metrics[*]}: $pass exact, $fail differing, $nowork no-work"
[[ $fail -eq 0 ]] || exit 1
