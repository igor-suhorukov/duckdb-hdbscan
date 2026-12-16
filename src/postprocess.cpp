#include "postprocess.hpp"
#include "distance.hpp"
#include "parallel.hpp"

#ifdef HDBSCAN_HAVE_VULKAN
#include "vulkan/vk_hdbscan.hpp"
#endif

#include <algorithm>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <limits>

namespace duckdb_hdbscan {

// ---------------------------------------------------------------------------
// DropLargeClustersAsNoise
// ---------------------------------------------------------------------------

void DropLargeClustersAsNoise(int64_t* labels, float* prob,
                               size_t m, size_t total_records, double fraction) {
    // Count members per cluster (skip noise label -1).
    std::unordered_map<int64_t, size_t> cluster_sizes;
    cluster_sizes.reserve(64);
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] != -1) {
            cluster_sizes[labels[i]]++;
        }
    }

    // Compute the size threshold.
    const double threshold = static_cast<double>(total_records) * fraction;

    // Collect labels that exceed the threshold.
    std::vector<int64_t> oversized;
    for (const auto& kv : cluster_sizes) {
        if (static_cast<double>(kv.second) >= threshold) {
            oversized.push_back(kv.first);
        }
    }

    if (oversized.empty()) {
        return;
    }

    // Build a fast lookup set (unordered_map<label, true>).
    std::unordered_map<int64_t, bool> drop_set;
    drop_set.reserve(oversized.size() * 2);
    for (int64_t lbl : oversized) {
        drop_set[lbl] = true;
    }

    // Relabel oversized clusters as noise.
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] != -1 && drop_set.count(labels[i])) {
            labels[i] = -1;
            prob[i]   = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// ComputeMedoids
// ---------------------------------------------------------------------------

void ComputeMedoids(const float* X, size_t m, size_t n, const int64_t* labels,
                    const std::string& metric, char* is_medoid,
                    bool allow_vulkan) {
#ifdef HDBSCAN_HAVE_VULKAN
    // Phase 3 of doc/vulkan_backend_plan.md (§3.8): the same tiled-distance
    // kernel as K1 with a sum instead of a top-k.  Enabled by the same resolved
    // decision as the MST seam (Phase 4), and advisory in the same way -- any
    // refusal (no device, no room for the gathered rows, every cluster a
    // singleton, or K3's own profitability gate) falls through to the CPU,
    // which is always correct.
    if ((allow_vulkan || vk::Forced()) &&
        vk::ComputeMedoidsGpu(X, m, n, labels, metric, is_medoid)) {
        return;
    }
#endif
    (void)allow_vulkan;
    ComputeMedoidsCpu(X, m, n, labels, metric, is_medoid);
}

void ComputeMedoidsCpu(const float* X, size_t m, size_t n, const int64_t* labels,
                       const std::string& metric, char* is_medoid) {
    // Zero out output.
    std::memset(is_medoid, 0, m * sizeof(char));

    // Group row indices by cluster label (skip noise).
    std::unordered_map<int64_t, std::vector<size_t>> clusters;
    clusters.reserve(64);
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] != -1) {
            clusters[labels[i]].push_back(i);
        }
    }

    if (clusters.empty()) {
        return;
    }

    std::vector<std::pair<int64_t, std::vector<size_t>>> cluster_list(
        clusters.begin(), clusters.end());

    const size_t num_clusters = cluster_list.size();

    // Resolve the metric before any thread starts: it is the only step here that
    // can throw, and it keeps a string comparison out of the O(sz^2) loop below.
    const DistFn dist = ResolveDist(metric);

    // One sum slot per member of every cluster, laid end to end.  Splitting the
    // pass into per-row sums plus a serial argmin is what lets a single cluster
    // use the whole pool: parallelising across clusters alone left a fit with one
    // dominant cluster running on one thread, which is most of what made the GPU
    // medoid pass look 132x faster (doc/vulkan_backend_plan.md §5.5b).
    std::vector<size_t> sum_base(num_clusters, 0);
    size_t total_rows = 0;
    double pair_work = 0.0;
    for (size_t c = 0; c < num_clusters; ++c) {
        const size_t sz = cluster_list[c].second.size();
        sum_base[c] = total_rows;
        total_rows += sz;
        if (sz > 1) pair_work += static_cast<double>(sz) * static_cast<double>(sz);
    }
    std::vector<float> sums(total_rows, 0.0f);

    // A row range inside one cluster.  Rows, never columns: a row's sum has to be
    // accumulated by one thread in ascending member order, in float, because that
    // is the order the serial version used and a different one would return a
    // different medoid on a near-tie.
    auto sum_rows = [&](size_t c, size_t begin, size_t end) {
        const std::vector<size_t>& mem = cluster_list[c].second;
        const size_t sz = mem.size();
        float* out = sums.data() + sum_base[c];

        for (size_t pi = begin; pi < end; ++pi) {
            const float* row_p = X + mem[pi] * n;

            float sum = 0.0f;
            for (size_t qi = 0; qi < sz; ++qi) {
                if (qi == pi) continue;
                sum += dist(row_p, X + mem[qi] * n, n);
            }
            out[pi] = sum;
        }
    };

    const double work = pair_work * static_cast<double>(n);
    // The same gate shape as ComputeMst's phases: below a few million element-ops
    // the pool costs more than it saves.
    size_t threads = (work >= 4.0e6) ? DefaultThreadCount() : 1;

    struct Chunk { size_t cluster, begin, end; };
    std::vector<Chunk> chunks;
    if (threads > 1) {
        // Aim for ~4 chunks per thread so that one huge cluster's rows spread
        // across the pool and no straggler holds the pass open, but never below a
        // chunk worth its own dispatch.
        const double target = std::max(work / (static_cast<double>(threads) * 4.0), 2.0e5);
        for (size_t c = 0; c < num_clusters; ++c) {
            const size_t sz = cluster_list[c].second.size();
            if (sz < 2) continue; // a singleton is its own medoid; no pairs to sum
            const double per_row = static_cast<double>(sz) * static_cast<double>(n);
            size_t rows = static_cast<size_t>(target / per_row);
            rows = std::min(std::max<size_t>(rows, 1), sz);
            for (size_t b = 0; b < sz; b += rows) {
                chunks.push_back({c, b, std::min(b + rows, sz)});
            }
        }
    }

    // Chunk cost is uniform by construction, but the count is not a multiple of
    // the pool size and the last chunk of each cluster is short, so pull from a
    // shared queue rather than hand each thread a fixed slice.
    if (chunks.size() > 1) {
        ThreadPool pool(std::min(threads, chunks.size()));
        pool.ParallelForDynamic(chunks.size(), [&](size_t k) {
            sum_rows(chunks[k].cluster, chunks[k].begin, chunks[k].end);
        });
    } else {
        for (size_t c = 0; c < num_clusters; ++c) {
            const size_t sz = cluster_list[c].second.size();
            if (sz >= 2) sum_rows(c, 0, sz);
        }
    }

    // Serial, and O(p) against the pass's O(Σ size^2 * n): a cluster's winner has
    // to be picked in ascending member order for the tie rule to mean anything.
    for (size_t c = 0; c < num_clusters; ++c) {
        const std::vector<size_t>& mem = cluster_list[c].second;
        const size_t sz = mem.size();
        if (sz == 1) {
            is_medoid[mem[0]] = 1; // single-member cluster: trivially the medoid
            continue;
        }

        const float* row_sums = sums.data() + sum_base[c];
        size_t best_idx = mem[0];
        float best_sum  = std::numeric_limits<float>::max();
        for (size_t pi = 0; pi < sz; ++pi) {
            // Strictly less than, from a FLT_MAX sentinel: ties go to the smaller
            // row index, because mem[] was built from i = 0..m-1.  The sentinel is
            // not redundant -- it is what makes a NaN sum lose to a later finite
            // one -- and vk_hdbscan.cpp's host argmin mirrors this exactly.
            if (row_sums[pi] < best_sum) {
                best_sum = row_sums[pi];
                best_idx = mem[pi];
            }
        }
        is_medoid[best_idx] = 1;
    }
}

} // namespace duckdb_hdbscan
