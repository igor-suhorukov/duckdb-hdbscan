#!/usr/bin/env bash
# vk_device_matrix.sh — run K1 against the CPU on every Vulkan device, for every
# metric.
#
# This is §7.5 (subgroup-width independence) and part of §7.1 (equivalence),
# made runnable.  Phase 0 measured that this machine exposes three devices whose
# subgroup widths are 8 (lavapipe), 32 (NVIDIA) and 64 (AMD) — the whole
# spectrum the kernel has to survive.  The plan originally proposed forcing
# widths with VK_EXT_subgroup_size_control; that cannot work on the RTX 5080,
# whose control range is 32..32, and running three real drivers is a stronger
# test anyway.
#
#   bench/vk_device_matrix.sh <vectors.f32> [m] [min_samples] [mode] [min_cluster_size]
#
# Every row should report a small ULP difference and nothing else.  A device
# that refuses the shape prints why and is not a failure: lavapipe caps one
# storage buffer at 128 MB, so a full-size X legitimately stays on the CPU.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
vectors="${1:?usage: $0 <vectors.f32> [m] [min_samples] [mode] [min_cluster_size]}"
m="${2:-4000}"
min_samples="${3:-5}"
# core    = Phase 1's K1 comparison
# mst     = Phase 2a's full K1+Borůvka comparison
# medoids = Phase 3's K3 comparison
mode="${4:-core}"
# Medoids need clusters worth gathering, so this defaults higher there: the
# clustering CLI's own min_cluster_size = 3 produces a swarm of tiny clusters
# that K3's profitability gate refuses (§5.5), which would make every cell of
# the matrix a vacuous REFUSED.
#
# Even so, the gate is disabled outright for this mode.  It is a *profitability*
# gate, and this matrix asks an equivalence question -- whether three drivers at
# subgroup widths 8, 32 and 64 name the same medoid rows -- which is worth asking
# at any cluster size.  Leaving it on made the answer depend on a constant that
# moves whenever the CPU side gets faster: it went 64 -> 1024 in §5.7 and would
# have silently turned all twelve cells into CPU-vs-CPU.
force_medoids=0
case "$mode" in
    core)    flag="--gpu-core";    mcs="${5:-3}" ;;
    mst)     flag="--gpu-mst";     mcs="${5:-3}" ;;
    medoids) flag="--gpu-medoids"; mcs="${5:-10}"; force_medoids=1 ;;
    *) echo "mode must be core, mst or medoids" >&2; exit 2 ;;
esac

probe="$here/build/vk_probe"
timing="$here/build/stage_timing"
[[ -x "$probe" && -x "$timing" ]] || { echo "run bench/build.sh first" >&2; exit 1; }

mapfile -t devices < <("$probe" | sed -n 's/^=== device \([0-9]*\): \(.*\) ===$/\1|\2/p')
if [[ ${#devices[@]} -eq 0 ]]; then
    echo "vk_device_matrix.sh: no Vulkan devices" >&2
    exit 1
fi

for entry in "${devices[@]}"; do
    index="${entry%%|*}"
    name="${entry#*|}"
    for metric in euclidean sqeuclidean cosine l1; do
        echo "=============================================================="
        echo "device $index ($name) — $metric, m=$m, min_samples=$min_samples, mcs=$mcs"
        echo "=============================================================="
        DUCKDB_HDBSCAN_VULKAN_DEVICE="$index" \
        DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE="$force_medoids" \
            "$timing" "$vectors" "$flag" --m "$m" --min-cluster-size "$mcs" \
                --min-samples "$min_samples" --metric "$metric" \
            | sed -n '/^device \|^core\[\]\|^edges \|^mst \|^labels \|^input \|^medoid\|^agree \|^time\|^gate\|^gpu \|^         [cg]pu-only\|^         cluster /p'
        echo
    done
done
