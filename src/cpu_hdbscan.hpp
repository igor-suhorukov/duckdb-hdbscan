#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb_hdbscan {

struct HdbscanCpuParams {
    int min_cluster_size = 5;
    int min_samples = 5;
    int max_cluster_size = 0;          // 0 = no limit
    double cluster_selection_epsilon = 0.0;
    double alpha = 1.0;
    bool allow_single_cluster = false;
    std::string cluster_selection_method = "eom"; // "eom" or "leaf"
    std::string metric = "euclidean";
    int num_threads = 0;                          // 0 = auto (hardware_concurrency)
    // May ComputeMst take the Vulkan rungs of doc/vulkan_backend_plan.md §3.1?
    // ClusterRun resolves this from `backend` and the gates of §5.6a; it is a
    // parameter rather than an environment read so that two seams of one fit
    // cannot disagree, and so a test can drive both arms directly.
    bool allow_vulkan = false;
};

// An edge of the minimum spanning tree over the mutual-reachability graph.
// The seam of doc/vulkan_backend_plan.md §2.2: steps 1-2 produce this, steps
// 3-6 consume it, and every semantic parameter lives in the consumer.
struct Edge {
    int src, dst;
    float weight;
};

// Steps 1-2: core distances + MST.  Edges are ordered by the total order
// (weight, min(src,dst), max(src,dst)) -- see PrimMST -- so the same edge set
// comes back whichever backend built it.  Empty only for m < 2.
// Throws std::runtime_error on an unknown metric.
std::vector<Edge> ComputeMst(const float* X, size_t m, size_t n,
                             const HdbscanCpuParams& params);

// Steps 3-6: dendrogram, condense, select, label.  Sorts `mst` in place.
// Writes labels[m] (int64_t, -1=noise) and probabilities[m] (float).
void LabelFromMst(std::vector<Edge>& mst, size_t m,
                  const HdbscanCpuParams& params,
                  int64_t* labels, float* probabilities);

// The fast DBCV approximation -- hdbscan's `relative_validity_` -- of an
// arbitrary labelling of the same points, read off the MST of steps 1-2.
//
// It is the same seam as LabelFromMst read the other way round: the MST is a
// property of the points, min_samples and the metric alone, so a labelling that
// no single HDBSCAN call produced (ours is many calls, gates and an attach pass)
// can still be scored against it.  Per cluster the density sparseness is its
// widest internal MST edge and the density separation its narrowest edge to
// another cluster; the score is their normalised difference, weighted by cluster
// size over *all* m points so that noise dilutes it.  In [-1, 1], higher is
// better; NaN when no cluster is labelled at all.
//
// `labels` may be any integers -- they are densified here -- and every negative
// one is noise, which is the convention of the labels this extension emits.
double RelativeValidityFromMst(const std::vector<Edge>& mst, const int64_t* labels, size_t m);

// Run HDBSCAN* on X (row-major, m rows, n cols): ComputeMst + LabelFromMst.
// Writes labels[m] (int64_t, -1=noise) and probabilities[m] (float).
// Throws std::runtime_error on error.
void RunCpuHdbscan(const float* X, size_t m, size_t n,
                   const HdbscanCpuParams& params,
                   int64_t* labels, float* probabilities);

} // namespace duckdb_hdbscan
