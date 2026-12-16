#pragma once
#include <cstdint>
#include <cstddef>
#include <string>

namespace duckdb_hdbscan {

// Sets label=-1, prob=0 for any cluster with size >= total_records * fraction
// Only called when fraction in (0,1). m = number of rows in X/labels.
void DropLargeClustersAsNoise(int64_t* labels, float* prob, size_t m, size_t total_records, double fraction);

// Computes medoids: for each non-noise cluster, find the member minimizing sum of distances to others.
// Sets is_medoid[i]=1 for medoid, 0 otherwise. Parallel over row ranges within clusters as well as
// across them, so a fit whose work is one dominant cluster still uses the whole pool.
// X is row-major m*n. metric is e.g. "euclidean" (throws std::invalid_argument if unknown).
//
// Dispatches to the Vulkan backend (K3, doc/vulkan_backend_plan.md §3.8) when
// allow_vulkan is set and it accepts the shape -- K3 has a profitability gate
// of its own, on the labels rather than on m (§5.5b) -- and to
// ComputeMedoidsCpu otherwise.
void ComputeMedoids(const float* X, size_t m, size_t n, const int64_t* labels,
                    const std::string& metric, char* is_medoid,
                    bool allow_vulkan = false);

// The CPU implementation, always available and always correct.  Named so that
// both arms of an equivalence test can be called directly rather than through
// an environment variable -- the same reason ComputeMst and LabelFromMst are a
// public pair.
void ComputeMedoidsCpu(const float* X, size_t m, size_t n, const int64_t* labels,
                       const std::string& metric, char* is_medoid);

} // namespace duckdb_hdbscan
