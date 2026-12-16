#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include "cpu_hdbscan.hpp"

namespace duckdb_hdbscan {

// Auto uses Vulkan on eligible devices when the fit is large enough, otherwise CPU.
enum class Backend { Auto, CPU, Vulkan };

struct HdbscanParams {
    int min_cluster_size = 5;
    int min_samples = -1;          // -1 means use min_cluster_size
    int max_cluster_size = 0;
    double cluster_selection_epsilon = 0.0;
    double alpha = 1.0;
    bool allow_single_cluster = false;
    bool calculate_medoid = false;
    double max_cluster_size_fraction = 0.0;  // 0=disabled
    std::string cluster_selection_method = "eom";
    std::string metric = "euclidean";
    Backend backend = Backend::Auto;
    int num_threads = 0;                     // CPU backend only; 0 = auto
    // The device `SET hdbscan_vulkan_device` names: an index from
    // hdbscan_vulkan_devices(), a case-sensitive substring of a device name, or
    // empty for DUCKDB_HDBSCAN_VULKAN_DEVICE and then the automatic ranking.
    // Read at bind time, because the setting is per-session and a fit is not.
    std::string vulkan_device;

    // Returns effective min_samples
    int effective_min_samples() const {
        return min_samples < 0 ? min_cluster_size : min_samples;
    }
};

// Parse backend from string "auto"|"cpu"|"vulkan", throws on unknown
Backend ParseBackend(const std::string& s);

// The name ParseBackend accepts for this backend -- the inverse, for diagnostics.
std::string BackendName(Backend backend);

// Run clustering. X is row-major float[m*n]. m=clustered points. total_records=full input count.
// labels[m], prob[m] must be pre-allocated.
// Returns error string on failure, empty string on success.
std::string ClusterRun(const float* X, size_t m, size_t n, size_t total_records,
                       const HdbscanParams& params,
                       int64_t* labels, float* prob,
                       char* is_medoid);  // is_medoid[m] or nullptr

// Score a labelling of X that this extension did not necessarily produce: build
// the mutual-reachability MST of the points (the same steps 1-2, on the same
// backends) and hand it to RelativeValidityFromMst.
//
// Score the caller's final grouping, even when it combines several fits.
// Only min_samples, metric, alpha, backend and num_threads are read.
//
// Writes *score (NaN when nothing was labelled) and returns an empty string, or
// leaves *score untouched and returns the error.
std::string RelativeValidityRun(const float* X, size_t m, size_t n, const int64_t* labels,
                                const HdbscanParams& params, double* score);

} // namespace duckdb_hdbscan
