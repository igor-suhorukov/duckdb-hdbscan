#!/usr/bin/env bash
# vulkan_sql_check.sh — does routing steps 1-2 through Vulkan change what SQL returns?
#
# bench/stage_timing --gpu-mst answers this against the library; this answers it
# against the actual extension, through the actual hdbscan() aggregate, which is
# the only path a user takes.  The seam is an environment variable
# (cpu_hdbscan.cpp ComputeMst) and an environment variable is process-global, so
# the two arms have to be two processes -- hence the checksum rather than a join.
#
# The checksum is over the PARTITION, not the raw label ids: labels are
# renumbered to each cluster's minimum key first.  Since Phase 2a the GPU arm
# computes its own MST, whose fp32 edge weights differ from the CPU's by a few
# ULP; identical partitions then come back with their clusters discovered — and
# therefore numbered — in a different order, which a raw-id checksum would
# misreport as a difference.  Membership, cluster count and noise remain
# byte-strict.
#
# Since Phase 3 the fit also asks for medoids and the flag goes into the same
# checksum, so K3 is covered by the same one-line answer.  The GPU arm sets
# DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE: a real collection clusters into a swarm
# of tiny clusters, which K3's profitability gate refuses (§5.5), and without
# the override the medoid half of this check would silently be CPU-vs-CPU.
#
#   bench/vulkan_sql_check.sh <db> <table> [limit] [min_cluster_size] [min_samples]
#
# The source database is attached READ_ONLY.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"

db="${1:?usage: $0 <db> <table> [limit] [min_cluster_size] [min_samples]}"
table="${2:?missing table}"
limit="${3:-}"
mcs="${4:-3}"
ms="${5:-1}"

[[ "$table" =~ ^[A-Za-z0-9_]+$ ]] || { echo "table must be [A-Za-z0-9_]+" >&2; exit 2; }
[[ -z "$limit" || "$limit" =~ ^[0-9]+$ ]] || { echo "limit must be an integer" >&2; exit 2; }

duckdb="$root/build/release/duckdb"
[[ -x "$duckdb" ]] || { echo "run 'make release' first" >&2; exit 1; }

run_one() { # <backend> <force>
    # A checksum over (key, canonical label, is_medoid) in key order, plus the
    # shape, so a membership or medoid difference anywhere shows up as a
    # different number while a mere renumbering does not (see the header).
    DUCKDB_HDBSCAN_VULKAN="$2" DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE="$2" \
        "$duckdb" -noheader -list <<EOF
ATTACH '$db' AS src (READ_ONLY);
CREATE OR REPLACE TEMP TABLE fit AS
SELECT UNNEST(hdbscan(task_id, emb,
                      min_cluster_size := $mcs,
                      min_samples      := $ms,
                      calculate_medoid := true,
                      backend          := '$1'), recursive := true)
FROM (SELECT task_id, l2_normalize(embedding_vector) AS emb
      FROM src.$table WHERE embedding_vector IS NOT NULL
      ORDER BY hash(task_id), task_id ${limit:+LIMIT $limit});
SELECT count(*) || ' rows, ' || count(DISTINCT label) FILTER (WHERE label >= 0) || ' clusters, '
    || count(*) FILTER (WHERE label < 0) || ' noise, '
    || count(*) FILTER (WHERE is_medoid) || ' medoids, checksum '
    || md5(string_agg(key || ':' || canon || ':' || is_medoid::INT, ',' ORDER BY key)) AS summary
FROM (SELECT key, label, is_medoid,
             CASE WHEN label < 0 THEN '-1'
                  ELSE CAST(min(key) OVER (PARTITION BY label) AS VARCHAR) END AS canon
      FROM fit);
EOF
}

echo "table $table, min_cluster_size=$mcs, min_samples=$ms${limit:+, limit $limit}"
# Three arms, because Phase 4 added a second way in and both have to agree with
# the CPU: the environment override that predates it (still how the losing
# regimes stay measurable) and `backend := 'vulkan'`.  MEDOID_FORCE stays on for
# both GPU arms -- it disables K3's profitability gate, not its correctness, and
# a real collection's swarm of tiny clusters would otherwise make the medoid
# half of this check CPU-vs-CPU.
cpu="$(run_one cpu 0)"
forced="$(run_one cpu 1)"
vulkan="$(run_one vulkan 1)"
echo "  backend := 'cpu'                        : $cpu"
echo "  backend := 'cpu'  + DUCKDB_HDBSCAN_VULKAN=1 : $forced"
echo "  backend := 'vulkan'                     : $vulkan"
if [[ "$cpu" == "$forced" && "$cpu" == "$vulkan" ]]; then
    echo "  IDENTICAL"
else
    echo "  DIFFERENT — investigate before trusting the Vulkan path" >&2
    exit 1
fi
