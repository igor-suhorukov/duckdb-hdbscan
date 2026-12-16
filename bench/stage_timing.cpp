/*
 * stage_timing — time the CPU HDBSCAN fit one stage at a time.
 *
 * Phase 0 of vulkan_backend_plan.md: "Measure, don't extrapolate".  §1 of that
 * plan estimates ~12 s for a 38k x 768 fit by scaling a synthetic 8000x256
 * measurement; the gate for Phase 1 is that estimate confirmed or replaced, and
 * the step-1-vs-step-2 split known.  Both need the real vectors and the real
 * stage boundaries, so this includes cpu_hdbscan.cpp rather than linking it:
 * every stage between ComputeCoreDists and AssignLabels is `static` there, and
 * the point of the exercise is to time them individually.
 *
 * The stages are driven in exactly the order and with exactly the thread-pool
 * gating of RunCpuHdbscan (cpu_hdbscan.cpp:880) — a harness that sized its pool
 * differently would be measuring a fit the extension never performs.
 *
 * Input is the flat file written by export_vectors:
 *     magic "HDBV" | uint32 m | uint32 n | m*n float32, row-major.
 *
 * Vectors are L2-normalised by default, because every hdbscan() call the
 * clustering module makes wraps its embedding column in l2_normalize()
 * (FlatClustering.java:72 and friends).  --raw skips it.
 *
 * Build: see bench/build.sh
 */

#include "../src/cpu_hdbscan.cpp" // NOLINT — deliberate: reaches the static stages

#include "../src/postprocess.hpp" // ComputeMedoidsCpu, for --gpu-medoids
#include "drift_kernels.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using duckdb_hdbscan::CondensedNode;
using duckdb_hdbscan::DendrogramNode;
using duckdb_hdbscan::Edge;
using duckdb_hdbscan::HdbscanCpuParams;
using duckdb_hdbscan::ThreadPool;

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[noreturn]] void Die(const std::string &what) {
    std::fprintf(stderr, "stage_timing: %s\n", what.c_str());
    std::exit(1);
}

struct Dataset {
    std::vector<float> x;
    size_t m = 0;
    size_t n = 0;
};

// Reads the whole file.  At 38213 x 2048 that is 299 MB, which is small next to
// the O(m^2) work being timed and keeps the measurement free of I/O.
Dataset LoadVectors(const char *path) {
    std::FILE *f = std::fopen(path, "rb");
    if (!f) Die(std::string("cannot open ") + path);

    uint32_t header[3];
    if (std::fread(header, sizeof(header), 1, f) != 1) Die("short header");
    if (std::memcmp(header, "HDBV", 4) != 0) Die("bad magic (expected HDBV)");

    Dataset d;
    d.m = header[1];
    d.n = header[2];
    if (d.m == 0 || d.n == 0) Die("header says the file is empty");

    d.x.resize(d.m * d.n);
    if (std::fread(d.x.data(), sizeof(float), d.x.size(), f) != d.x.size()) {
        Die("short read — file is truncated relative to its header");
    }
    std::fclose(f);
    return d;
}

// Takes the first `m` rows and the first `dims` columns of each.
//
// Truncating columns is a *timing* device only: the first k dimensions of an
// embedding are not a meaningful k-dimensional embedding.  It exists so the
// n-scaling can be checked against the plan's assumed n, and any run that uses
// it is reported as such.
std::vector<float> Slice(const Dataset &d, size_t m, size_t dims) {
    std::vector<float> out(m * dims);
    for (size_t i = 0; i < m; ++i) {
        std::memcpy(out.data() + i * dims, d.x.data() + i * d.n, dims * sizeof(float));
    }
    return out;
}

// Matches l2_normalize (l2_normalize.cpp:86): a zero vector is left alone
// rather than turned into NaN.
void NormalizeRows(std::vector<float> &x, size_t m, size_t n) {
    for (size_t i = 0; i < m; ++i) {
        float *row = x.data() + i * n;
        float norm = duckdb_hdbscan::NormL2(row, n);
        if (norm > 0.0f) {
            for (size_t j = 0; j < n; ++j) row[j] /= norm;
        }
    }
}

struct StageTimes {
    double core = 0;   // step 1
    double mst = 0;    // step 2
    double dend = 0;   // step 3
    double condense = 0; // step 4
    double select = 0; // step 5
    double label = 0;  // step 6
    double total = 0;

    double tail() const { return dend + condense + select + label; }
};

struct FitResult {
    StageTimes t;
    size_t mst_edges = 0;
    size_t clusters = 0;
    size_t noise = 0;
    size_t threads = 0;
    bool core_on_gpu = false;
};

// A stage-by-stage replay of RunCpuHdbscan.  Kept deliberately parallel to it,
// including the pool-gating arithmetic, so that the sum of the stage times is
// the fit's own wall time and not a differently-configured lookalike.
FitResult RunTimed(const float *X, size_t m, size_t n, const HdbscanCpuParams &params,
                   bool use_gpu) {
    FitResult r;
    const auto t_all = Clock::now();

    const int min_samples = std::max(1, params.min_samples);
    const int min_cluster_size = std::max(2, params.min_cluster_size);
    const duckdb_hdbscan::DistFn dist = duckdb_hdbscan::ResolveDist(params.metric);

    const double work_core = static_cast<double>(m) * static_cast<double>(m) * static_cast<double>(n);
    const double work_mst = static_cast<double>(m) * static_cast<double>(n);
    const bool par_core = (m >= 64) && (work_core >= 4.0e6);
    const bool par_mst = (m >= 64) && (work_mst >= 3.0e4);

    std::unique_ptr<ThreadPool> pool;
    if (par_core || par_mst) {
        size_t threads;
        if (params.num_threads > 0) {
            threads = static_cast<size_t>(params.num_threads);
        } else {
            threads = duckdb_hdbscan::DefaultThreadCount();
            threads = std::min(threads, std::max<size_t>(m / 32, 1));
            if (par_mst) {
                const size_t by_work = static_cast<size_t>(work_mst / 16384.0);
                threads = std::min(threads, std::max<size_t>(by_work, 1));
            }
        }
        if (threads > 1) pool.reset(new ThreadPool(threads));
    }
    r.threads = pool ? pool->Size() : 1;

    // The same seam RunCpuHdbscan has (cpu_hdbscan.cpp, step 1), so that the
    // GPU and CPU totals below differ in exactly one stage and are otherwise the
    // same code under the same conditions -- comparing a GPU number from one run
    // against a CPU number from another would be measuring the room temperature
    // as much as the kernel.
    auto t0 = Clock::now();
    std::vector<float> core;
#ifdef HDBSCAN_HAVE_VULKAN
    if (use_gpu) {
        core.assign(m, 0.0f);
        r.core_on_gpu =
            duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric, core.data());
    }
#else
    (void)use_gpu;
#endif
    if (!r.core_on_gpu) {
        core =
            duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, dist, par_core ? pool.get() : nullptr);
    }
    r.t.core = SecondsSince(t0);

    t0 = Clock::now();
    std::vector<Edge> mst =
        duckdb_hdbscan::PrimMST(X, m, n, core, params.alpha, dist, par_mst ? pool.get() : nullptr);
    r.t.mst = SecondsSince(t0);
    r.mst_edges = mst.size();
    if (mst.empty()) Die("Prim returned no edges");

    t0 = Clock::now();
    std::vector<DendrogramNode> dend = duckdb_hdbscan::BuildDendrogram(mst, m);
    r.t.dend = SecondsSince(t0);

    t0 = Clock::now();
    std::vector<CondensedNode> clusters = duckdb_hdbscan::CondenseTree(dend, m, min_cluster_size);
    r.t.condense = SecondsSince(t0);

    t0 = Clock::now();
    duckdb_hdbscan::ComputeStabilities(clusters);
    std::vector<int> selected;
    if (params.cluster_selection_method == "leaf") {
        selected = duckdb_hdbscan::SelectClustersLeaf(clusters, params.max_cluster_size,
                                                      params.allow_single_cluster);
    } else {
        selected = duckdb_hdbscan::SelectClustersEOM(clusters, params.max_cluster_size,
                                                     params.allow_single_cluster);
    }
    selected = duckdb_hdbscan::EpsilonSearch(clusters, selected, params.cluster_selection_epsilon,
                                             params.allow_single_cluster);
    r.t.select = SecondsSince(t0);

    std::vector<int64_t> labels(m, -1);
    std::vector<float> probs(m, 0.0f);
    t0 = Clock::now();
    duckdb_hdbscan::AssignLabels(clusters, selected, m, labels.data(), probs.data());
    r.t.label = SecondsSince(t0);

    r.clusters = selected.size();
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] < 0) ++r.noise;
    }
    r.t.total = SecondsSince(t_all);
    return r;
}

// ---------------------------------------------------------------------------
//  --drift: what the expanded form costs, with everything else held fixed
// ---------------------------------------------------------------------------
//
// Run the same CPU stages twice with different distance kernels to isolate
// the effect of the expanded form used by the experimental Vulkan kernel.

// Distance in ULPs between two same-signed non-negative floats.
int64_t UlpDistance(float a, float b) {
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    return std::abs(static_cast<int64_t>(ia) - static_cast<int64_t>(ib));
}

// Adjusted Rand index over two labellings, noise kept as one shared label.
// Cluster ids mean nothing across two runs, so this is the only comparison of
// the partitions that is not an artefact of discovery order.
double AdjustedRandIndex(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    std::map<std::pair<int64_t, int64_t>, double> cells;
    std::map<int64_t, double> rows, cols;
    for (size_t i = 0; i < a.size(); ++i) {
        cells[{a[i], b[i]}] += 1.0;
        rows[a[i]] += 1.0;
        cols[b[i]] += 1.0;
    }
    auto choose2 = [](double x) { return x * (x - 1.0) / 2.0; };
    double sum_ij = 0, sum_a = 0, sum_b = 0;
    for (const auto &c : cells) sum_ij += choose2(c.second);
    for (const auto &r : rows) sum_a += choose2(r.second);
    for (const auto &c : cols) sum_b += choose2(c.second);
    const double n2 = choose2(static_cast<double>(a.size()));
    const double expected = sum_a * sum_b / n2;
    const double max_index = (sum_a + sum_b) / 2.0;
    if (max_index == expected) return 1.0;
    return (sum_ij - expected) / (max_index - expected);
}

// Steps 3-6, verbatim, so both arms of the comparison share one tail.
void LabelFromMst(std::vector<Edge> &mst, size_t m, const HdbscanCpuParams &params,
                  std::vector<int64_t> &labels, std::vector<float> &probs) {
    std::vector<DendrogramNode> dend = duckdb_hdbscan::BuildDendrogram(mst, m);
    std::vector<CondensedNode> clusters =
        duckdb_hdbscan::CondenseTree(dend, m, std::max(2, params.min_cluster_size));
    duckdb_hdbscan::ComputeStabilities(clusters);
    std::vector<int> selected =
        (params.cluster_selection_method == "leaf")
            ? duckdb_hdbscan::SelectClustersLeaf(clusters, params.max_cluster_size,
                                                 params.allow_single_cluster)
            : duckdb_hdbscan::SelectClustersEOM(clusters, params.max_cluster_size,
                                                params.allow_single_cluster);
    selected = duckdb_hdbscan::EpsilonSearch(clusters, selected, params.cluster_selection_epsilon,
                                             params.allow_single_cluster);
    labels.assign(m, -1);
    probs.assign(m, 0.0f);
    duckdb_hdbscan::AssignLabels(clusters, selected, m, labels.data(), probs.data());
}

// The undirected key BuildDendrogram's comparator now orders by, so two MSTs
// can be compared as multisets without caring which way Prim emitted an edge.
std::vector<std::pair<std::pair<int, int>, float>> EdgeKeys(const std::vector<Edge> &mst) {
    std::vector<std::pair<std::pair<int, int>, float>> keys;
    keys.reserve(mst.size());
    for (const Edge &e : mst) {
        keys.push_back({{std::min(e.src, e.dst), std::max(e.src, e.dst)}, e.weight});
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

void RunDrift(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    const int min_samples = std::max(1, params.min_samples);
    const duckdb_hdbscan::DistFn direct = duckdb_hdbscan::ResolveDist(params.metric);
    const duckdb_hdbscan::DistFn expanded =
        (params.metric == "sqeuclidean") ? &duckdb_hdbscan_bench::DistSquaredL2Expanded
                                         : &duckdb_hdbscan_bench::DistL2Expanded;

    std::unique_ptr<ThreadPool> pool(new ThreadPool(duckdb_hdbscan::DefaultThreadCount()));

    std::vector<float> core_d =
        duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, direct, pool.get());
    std::vector<float> core_e =
        duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, expanded, pool.get());

    size_t core_diff = 0;
    double max_abs = 0, max_rel = 0, max_rel_at = 0;
    int64_t max_ulp = 0;
    for (size_t i = 0; i < m; ++i) {
        if (core_d[i] == core_e[i]) continue;
        ++core_diff;
        const double abs_err = std::fabs(static_cast<double>(core_d[i]) - core_e[i]);
        max_abs = std::max(max_abs, abs_err);
        if (core_d[i] != 0.0f && abs_err / std::fabs(core_d[i]) > max_rel) {
            max_rel = abs_err / std::fabs(core_d[i]);
            // §8 predicts the relative error is worst where the points are close,
            // so report the distance it happened at rather than the error alone.
            max_rel_at = core_d[i];
        }
        max_ulp = std::max(max_ulp, UlpDistance(core_d[i], core_e[i]));
    }
    std::printf("core[] : %zu of %zu differ (%.2f%%), max abs %.3e, max rel %.3e (at core = %.3e), "
                "max %" PRId64 " ulp\n",
                core_diff, m, 100.0 * static_cast<double>(core_diff) / static_cast<double>(m),
                max_abs, max_rel, max_rel_at, max_ulp);

    // Each arm keeps its own core[]: a Vulkan kernel computing distances the
    // expanded way computes its core distances that way too, so pairing an
    // expanded MST with direct core distances would measure a hybrid nothing
    // will ever run.
    std::vector<Edge> mst_d = duckdb_hdbscan::PrimMST(X, m, n, core_d, params.alpha, direct, pool.get());
    std::vector<Edge> mst_e = duckdb_hdbscan::PrimMST(X, m, n, core_e, params.alpha, expanded, pool.get());

    const auto keys_d = EdgeKeys(mst_d);
    const auto keys_e = EdgeKeys(mst_e);
    size_t same_edge_same_weight = 0, same_edge_diff_weight = 0;
    {
        std::map<std::pair<int, int>, float> by_pair;
        for (const auto &k : keys_d) by_pair[k.first] = k.second;
        for (const auto &k : keys_e) {
            auto it = by_pair.find(k.first);
            if (it == by_pair.end()) continue;
            if (it->second == k.second) ++same_edge_same_weight;
            else ++same_edge_diff_weight;
        }
    }
    const size_t shared = same_edge_same_weight + same_edge_diff_weight;
    std::printf("mst    : %zu edges each; %zu shared as vertex pairs (%.3f%%), of which %zu carry a "
                "different weight; %zu edges are unique to one MST\n",
                mst_d.size(), shared,
                100.0 * static_cast<double>(shared) / static_cast<double>(mst_d.size()),
                same_edge_diff_weight, mst_d.size() - shared);

    std::vector<int64_t> lab_d, lab_e;
    std::vector<float> prob_d, prob_e;
    LabelFromMst(mst_d, m, params, lab_d, prob_d);
    LabelFromMst(mst_e, m, params, lab_e, prob_e);

    auto count_clusters = [](const std::vector<int64_t> &l) {
        int64_t mx = -1;
        for (int64_t v : l) mx = std::max(mx, v);
        return static_cast<size_t>(mx + 1);
    };
    size_t noise_d = 0, noise_e = 0, noise_flip = 0;
    for (size_t i = 0; i < m; ++i) {
        if (lab_d[i] < 0) ++noise_d;
        if (lab_e[i] < 0) ++noise_e;
        if ((lab_d[i] < 0) != (lab_e[i] < 0)) ++noise_flip;
    }
    std::printf("labels : %zu vs %zu clusters, %zu vs %zu noise; %zu points (%.3f%%) change "
                "noise status; ARI %.6f\n",
                count_clusters(lab_d), count_clusters(lab_e), noise_d, noise_e, noise_flip,
                100.0 * static_cast<double>(noise_flip) / static_cast<double>(m),
                AdjustedRandIndex(lab_d, lab_e));
}

// ---------------------------------------------------------------------------
//  --gpu-core: Phase 1's gate, measured directly
// ---------------------------------------------------------------------------
//
// Phase 1 of vulkan_backend_plan.md replaces ComputeCoreDists and nothing else,
// and gates on "K1's core[] matches CPU" plus roughly 2x end to end.  Both are
// answered here without going through DuckDB: run the same rows through both
// implementations, compare value by value, and time each.
//
// §7.2 as revised by Phase 0 is the standard being applied: a bit-compare is
// the wrong gate because the two reduce in different orders, so what is checked
// is a tolerance, and the MST edge set is what has to be exact (§7.4, Phase 2a).
#ifdef HDBSCAN_HAVE_VULKAN
void RunGpuCore(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    const int min_samples = std::max(1, params.min_samples);
    const duckdb_hdbscan::DistFn dist = duckdb_hdbscan::ResolveDist(params.metric);

    std::printf("device : %s\n", duckdb_hdbscan::vk::DeviceDescription().c_str());
    if (!duckdb_hdbscan::vk::CoreDistsSupported(m, n, min_samples, params.metric)) {
        std::printf("gate   : REFUSED for m=%zu n=%zu min_samples=%d metric=%s "
                    "— this shape stays on the CPU\n",
                    m, n, min_samples, params.metric.c_str());
        return;
    }

    std::unique_ptr<ThreadPool> pool(new ThreadPool(duckdb_hdbscan::DefaultThreadCount()));
    auto t0 = Clock::now();
    std::vector<float> cpu =
        duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, dist, pool.get());
    const double cpu_s = SecondsSince(t0);

    // Twice: the first call pays device and pipeline creation (50-200 ms, 2.7),
    // which a repeated fit inside one clustering run pays only once.
    std::vector<float> gpu(m, 0.0f);
    t0 = Clock::now();
    bool ok = duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric,
                                                      gpu.data());
    const double gpu_cold_s = SecondsSince(t0);
    t0 = Clock::now();
    ok = ok && duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric,
                                                       gpu.data());
    const double gpu_s = SecondsSince(t0);
    if (!ok) {
        std::printf("gpu    : FAILED — falling back to CPU is what the extension would do\n");
        return;
    }

    size_t differ = 0;
    double max_abs = 0, max_rel = 0, max_rel_at = 0;
    int64_t max_ulp = 0;
    for (size_t i = 0; i < m; ++i) {
        if (cpu[i] == gpu[i]) continue;
        ++differ;
        const double abs_err = std::fabs(static_cast<double>(cpu[i]) - gpu[i]);
        max_abs = std::max(max_abs, abs_err);
        if (cpu[i] != 0.0f && abs_err / std::fabs(cpu[i]) > max_rel) {
            max_rel = abs_err / std::fabs(cpu[i]);
            max_rel_at = cpu[i];
        }
        max_ulp = std::max(max_ulp, UlpDistance(cpu[i], gpu[i]));
    }
    std::printf("core[] : %zu of %zu differ (%.2f%%), max abs %.3e, max rel %.3e (at core = %.3e), "
                "max %" PRId64 " ulp\n",
                differ, m, 100.0 * static_cast<double>(differ) / static_cast<double>(m), max_abs,
                max_rel, max_rel_at, max_ulp);
    std::printf("time   : cpu %.3f s | gpu %.3f s (%.3f s incl. first-call setup) | %.1fx\n",
                cpu_s, gpu_s, gpu_cold_s, cpu_s / (gpu_s > 0 ? gpu_s : 1e-9));
}
#endif

// --gpu-equiv: does K1's core[] change the answer?
//
// §7.4 and §7.6 for Phase 1.  core[] feeds PrimMST, which feeds the dendrogram,
// which decides the partition, so a small difference there is only harmless if
// it stays harmless downstream -- and Phase 0 (§5.1c/§4.1c) showed exactly how
// tie-sensitive that chain is.  Both arms run the identical Prim and the
// identical tail; the only difference in the whole pipeline is which
// implementation produced core[].
#ifdef HDBSCAN_HAVE_VULKAN
void RunGpuEquiv(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    const int min_samples = std::max(1, params.min_samples);
    const duckdb_hdbscan::DistFn dist = duckdb_hdbscan::ResolveDist(params.metric);
    std::printf("device : %s\n", duckdb_hdbscan::vk::DeviceDescription().c_str());
    if (!duckdb_hdbscan::vk::CoreDistsSupported(m, n, min_samples, params.metric)) {
        std::printf("gate   : REFUSED — this shape stays on the CPU\n");
        return;
    }

    std::unique_ptr<ThreadPool> pool(new ThreadPool(duckdb_hdbscan::DefaultThreadCount()));
    std::vector<float> core_cpu =
        duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, dist, pool.get());
    std::vector<float> core_gpu(m, 0.0f);
    if (!duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric,
                                                 core_gpu.data())) {
        std::printf("gpu    : FAILED\n");
        return;
    }

    std::vector<Edge> mst_cpu =
        duckdb_hdbscan::PrimMST(X, m, n, core_cpu, params.alpha, dist, pool.get());
    std::vector<Edge> mst_gpu =
        duckdb_hdbscan::PrimMST(X, m, n, core_gpu, params.alpha, dist, pool.get());

    const auto keys_cpu = EdgeKeys(mst_cpu);
    const auto keys_gpu = EdgeKeys(mst_gpu);
    std::map<std::pair<int, int>, float> by_pair;
    for (const auto &kv : keys_cpu) by_pair[kv.first] = kv.second;
    size_t shared = 0, shared_diff_weight = 0;
    for (const auto &kv : keys_gpu) {
        auto it = by_pair.find(kv.first);
        if (it == by_pair.end()) continue;
        ++shared;
        if (it->second != kv.second) ++shared_diff_weight;
    }
    // §7.3's assertion, and the one that catches a structural error immediately.
    std::printf("mst    : %zu vs %zu edges (want %zu); %zu shared as vertex pairs (%.4f%%), "
                "%zu of those differ in weight\n",
                mst_cpu.size(), mst_gpu.size(), m - 1, shared,
                100.0 * static_cast<double>(shared) / static_cast<double>(mst_cpu.size()),
                shared_diff_weight);

    std::vector<int64_t> lab_cpu, lab_gpu;
    std::vector<float> prob_cpu, prob_gpu;
    LabelFromMst(mst_cpu, m, params, lab_cpu, prob_cpu);
    LabelFromMst(mst_gpu, m, params, lab_gpu, prob_gpu);

    size_t label_diff = 0, noise_flip = 0, prob_diff = 0;
    for (size_t i = 0; i < m; ++i) {
        if (lab_cpu[i] != lab_gpu[i]) ++label_diff;
        if ((lab_cpu[i] < 0) != (lab_gpu[i] < 0)) ++noise_flip;
        if (prob_cpu[i] != prob_gpu[i]) ++prob_diff;
    }
    std::printf("labels : %zu of %zu differ by id, %zu change noise status, %zu differ in "
                "probability; ARI %.6f\n",
                label_diff, m, noise_flip, prob_diff, AdjustedRandIndex(lab_cpu, lab_gpu));
}
#endif

// ---------------------------------------------------------------------------
//  --gpu-mst: Phase 2a's gate, measured directly
// ---------------------------------------------------------------------------
//
// §5's Phase 2a row: "MST edge set equals PrimMST's and has exactly v−1 edges
// (2.13); 4–8× end-to-end".  Both sides now order edges by the same total
// order (weight, min, max) — PrimMST via its tie-broken relax, Borůvka via the
// packed per-vertex argmin plus the host-side component fold — and under a
// total order the MST is unique, so the edge SETS must agree exactly wherever
// the WEIGHTS agree exactly.  Weights are fp32 from two different machines, so
// a residual ULP-scale disagreement can move an edge; that is reported
// separately from a structural mismatch, which any nonzero unique-edge count
// at equal weights would be.
#ifdef HDBSCAN_HAVE_VULKAN
void RunGpuMst(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    const int min_samples = std::max(1, params.min_samples);
    const duckdb_hdbscan::DistFn dist = duckdb_hdbscan::ResolveDist(params.metric);
    std::printf("device : %s\n", duckdb_hdbscan::vk::DeviceDescription().c_str());
    if (!duckdb_hdbscan::vk::MstSupported(m, n, min_samples, params.metric, params.alpha)) {
        std::printf("gate   : REFUSED — this shape stays on the CPU\n");
        return;
    }

    // The CPU arm, timed with the extension's own pool gating (RunTimed's).
    std::unique_ptr<ThreadPool> pool(new ThreadPool(duckdb_hdbscan::DefaultThreadCount()));
    auto t0 = Clock::now();
    std::vector<float> core_cpu =
        duckdb_hdbscan::ComputeCoreDists(X, m, n, min_samples, dist, pool.get());
    const double cpu_core_s = SecondsSince(t0);
    t0 = Clock::now();
    std::vector<Edge> mst_cpu =
        duckdb_hdbscan::PrimMST(X, m, n, core_cpu, params.alpha, dist, pool.get());
    const double cpu_mst_s = SecondsSince(t0);

    // The GPU arm, twice: the first call pays device and pipeline creation.
    std::vector<Edge> mst_gpu;
    t0 = Clock::now();
    bool ok = duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                params.alpha, mst_gpu);
    const double gpu_cold_s = SecondsSince(t0);
    mst_gpu.clear();
    t0 = Clock::now();
    ok = ok && duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                 params.alpha, mst_gpu);
    const double gpu_s = SecondsSince(t0);
    if (!ok) {
        std::printf("gpu    : FAILED — falling back to CPU is what the extension would do\n");
        return;
    }

    // §7.3 first: exactly v−1 edges, the assertion that catches a structural
    // error (2.13's duplicate emission) immediately.
    std::printf("edges  : cpu %zu, gpu %zu, want %zu — %s\n", mst_cpu.size(), mst_gpu.size(),
                m - 1, (mst_cpu.size() == m - 1 && mst_gpu.size() == m - 1) ? "ok" : "MISMATCH");

    // §7.4: the edge set as a multiset of vertex pairs, then the weights.
    const auto keys_cpu = EdgeKeys(mst_cpu);
    const auto keys_gpu = EdgeKeys(mst_gpu);
    std::map<std::pair<int, int>, float> by_pair;
    for (const auto &kv : keys_cpu) by_pair[kv.first] = kv.second;
    size_t shared = 0, shared_diff_weight = 0;
    int64_t max_weight_ulp = 0;
    for (const auto &kv : keys_gpu) {
        auto it = by_pair.find(kv.first);
        if (it == by_pair.end()) continue;
        ++shared;
        if (it->second != kv.second) {
            ++shared_diff_weight;
            max_weight_ulp = std::max(max_weight_ulp, UlpDistance(it->second, kv.second));
        }
    }
    std::printf("mst    : %zu shared as vertex pairs (%.4f%%), %zu unique to one side; "
                "%zu shared edges differ in weight (max %" PRId64 " ulp)\n",
                shared, 100.0 * static_cast<double>(shared) / static_cast<double>(mst_cpu.size()),
                mst_cpu.size() + mst_gpu.size() - 2 * shared, shared_diff_weight, max_weight_ulp);

    // When the edge sets differ at all, say WHERE.  The expected cause is a
    // ULP-scale near-tie — the two arms' fp32 weights order two competing
    // edges oppositely — and for that the unique edges arrive in pairs whose
    // weights are within a few ULP of each other.  Anything else is structure.
    if (shared != mst_cpu.size() || shared != mst_gpu.size()) {
        std::map<std::pair<int, int>, float> gpu_pairs;
        for (const auto &kv : keys_gpu) gpu_pairs[kv.first] = kv.second;
        size_t shown = 0;
        for (const auto &kv : keys_cpu) {
            if (gpu_pairs.count(kv.first) || shown >= 8) continue;
            std::printf("         cpu-only  (%6d,%6d) w=%.9g\n", kv.first.first, kv.first.second,
                        kv.second);
            ++shown;
        }
        shown = 0;
        for (const auto &kv : keys_gpu) {
            if (by_pair.count(kv.first) || shown >= 8) continue;
            std::printf("         gpu-only  (%6d,%6d) w=%.9g\n", kv.first.first, kv.first.second,
                        kv.second);
            ++shown;
        }
    }

    // End-to-end: the same tail on both MSTs.
    std::vector<int64_t> lab_cpu, lab_gpu;
    std::vector<float> prob_cpu, prob_gpu;
    LabelFromMst(mst_cpu, m, params, lab_cpu, prob_cpu);
    LabelFromMst(mst_gpu, m, params, lab_gpu, prob_gpu);
    size_t label_diff = 0, noise_flip = 0, prob_diff = 0;
    for (size_t i = 0; i < m; ++i) {
        if (lab_cpu[i] != lab_gpu[i]) ++label_diff;
        if ((lab_cpu[i] < 0) != (lab_gpu[i] < 0)) ++noise_flip;
        if (prob_cpu[i] != prob_gpu[i]) ++prob_diff;
    }
    std::printf("labels : %zu of %zu differ by id, %zu change noise status, %zu differ in "
                "probability; ARI %.6f\n",
                label_diff, m, noise_flip, prob_diff, AdjustedRandIndex(lab_cpu, lab_gpu));
    std::printf("time   : cpu %.3f s (core %.3f + mst %.3f) | gpu %.3f s (%.3f s cold) | %.1fx\n",
                cpu_core_s + cpu_mst_s, cpu_core_s, cpu_mst_s, gpu_s, gpu_cold_s,
                (cpu_core_s + cpu_mst_s) / (gpu_s > 0 ? gpu_s : 1e-9));
}
#endif

// ---------------------------------------------------------------------------
//  --gpu-coopmat: §7.7's A/B, measured directly
// ---------------------------------------------------------------------------
//
// "fp32 vs coopmat-fp16 A/B on a real collection: report how many points
// change label."  Per §5.1b the RTX 5080 exposes no fp32-input cooperative
// matrix shape, so the B arm is inherently fp16-input AND expanded-form; both
// error sources arrive together and this measures their joint effect on a
// real fit, which is what decides whether fp16 is ever a default (§8 says no).
//
// Both arms are FULL GPU fits (K1 + K2) through the same CPU tail, so the only
// difference anywhere is the distance arithmetic.  Cluster ids are arbitrary
// across two different partitions, so "points that change label" is counted
// under a canonical relabelling — each cluster renamed to its minimum member —
// alongside ARI and noise flips.
#ifdef HDBSCAN_HAVE_VULKAN
std::vector<int64_t> CanonicalLabels(const std::vector<int64_t> &labels) {
    std::map<int64_t, int64_t> min_member;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] < 0) continue;
        auto it = min_member.find(labels[i]);
        if (it == min_member.end()) min_member[labels[i]] = static_cast<int64_t>(i);
    }
    std::vector<int64_t> canon(labels.size(), -1);
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= 0) canon[i] = min_member[labels[i]];
    }
    return canon;
}

void RunGpuCoopmat(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    const int min_samples = std::max(1, params.min_samples);
    std::printf("device : %s\n", duckdb_hdbscan::vk::DeviceDescription().c_str());
    if (!duckdb_hdbscan::vk::CoopmatAvailable()) {
        std::printf("gate   : REFUSED — no usable f16/f16->f32 cooperative matrix shape here\n");
        return;
    }
    if (!duckdb_hdbscan::vk::MstSupported(m, n, min_samples, params.metric, params.alpha)) {
        std::printf("gate   : REFUSED — this shape stays on the CPU\n");
        return;
    }

    // Arm A: the production fp32 kernels.
    unsetenv("DUCKDB_HDBSCAN_VULKAN_COOPMAT");
    std::vector<Edge> mst32;
    bool ok = duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                params.alpha, mst32);
    mst32.clear();
    auto t0 = Clock::now();
    ok = ok && duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                 params.alpha, mst32);
    const double f32_s = SecondsSince(t0);

    std::vector<float> core32(m, 0.0f);
    ok = ok && duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric,
                                                       core32.data());
    if (!ok) {
        std::printf("gpu    : fp32 arm FAILED\n");
        return;
    }

    // Arm B: the coopmat kernels.  Run twice warm — the second pair of runs is
    // the arm's own determinism check.
    setenv("DUCKDB_HDBSCAN_VULKAN_COOPMAT", "1", 1);
    std::vector<Edge> mstcm, mstcm2;
    t0 = Clock::now();
    ok = duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric, params.alpha,
                                           mstcm);
    const double cm_cold_s = SecondsSince(t0);
    mstcm.clear();
    t0 = Clock::now();
    ok = ok && duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                 params.alpha, mstcm);
    const double cm_s = SecondsSince(t0);
    ok = ok && duckdb_hdbscan::vk::ComputeMstGpu(X, m, n, min_samples, params.metric,
                                                 params.alpha, mstcm2);
    std::vector<float> corecm(m, 0.0f);
    ok = ok && duckdb_hdbscan::vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric,
                                                       corecm.data());
    unsetenv("DUCKDB_HDBSCAN_VULKAN_COOPMAT");
    if (!ok) {
        std::printf("gpu    : coopmat arm FAILED\n");
        return;
    }
    const bool deterministic = EdgeKeys(mstcm) == EdgeKeys(mstcm2);

    // The quantisation itself, before anything downstream: fp16 inputs +
    // expanded form against the fp32 kernels' core distances.
    size_t core_diff = 0;
    double max_abs = 0, max_rel = 0, max_rel_at = 0;
    for (size_t i = 0; i < m; ++i) {
        if (core32[i] == corecm[i]) continue;
        ++core_diff;
        const double abs_err = std::fabs(static_cast<double>(core32[i]) - corecm[i]);
        max_abs = std::max(max_abs, abs_err);
        if (core32[i] != 0.0f && abs_err / std::fabs(core32[i]) > max_rel) {
            max_rel = abs_err / std::fabs(core32[i]);
            max_rel_at = core32[i];
        }
    }
    std::printf("core[] : %zu of %zu differ (%.2f%%), max abs %.3e, max rel %.3e (at core = %.3e)\n",
                core_diff, m, 100.0 * static_cast<double>(core_diff) / static_cast<double>(m),
                max_abs, max_rel, max_rel_at);

    std::printf("edges  : fp32 %zu, coopmat %zu, want %zu — %s; coopmat arm %s across two runs\n",
                mst32.size(), mstcm.size(), m - 1,
                (mst32.size() == m - 1 && mstcm.size() == m - 1) ? "ok" : "MISMATCH",
                deterministic ? "deterministic" : "NOT DETERMINISTIC");

    const auto keys32 = EdgeKeys(mst32);
    const auto keyscm = EdgeKeys(mstcm);
    std::map<std::pair<int, int>, float> by_pair;
    for (const auto &kv : keys32) by_pair[kv.first] = kv.second;
    size_t shared = 0;
    for (const auto &kv : keyscm) shared += by_pair.count(kv.first);
    std::printf("mst    : %zu shared as vertex pairs (%.3f%%), %zu unique to one side\n", shared,
                100.0 * static_cast<double>(shared) / static_cast<double>(mst32.size()),
                mst32.size() + mstcm.size() - 2 * shared);

    // §7.7's deliverable: the same tail on both MSTs, then the label damage.
    std::vector<int64_t> lab32, labcm;
    std::vector<float> prob32, probcm;
    LabelFromMst(mst32, m, params, lab32, prob32);
    LabelFromMst(mstcm, m, params, labcm, probcm);
    const std::vector<int64_t> canon32 = CanonicalLabels(lab32);
    const std::vector<int64_t> canoncm = CanonicalLabels(labcm);
    size_t moved = 0, noise_flip = 0, noise32 = 0, noisecm = 0;
    for (size_t i = 0; i < m; ++i) {
        if (canon32[i] != canoncm[i]) ++moved;
        if ((lab32[i] < 0) != (labcm[i] < 0)) ++noise_flip;
        if (lab32[i] < 0) ++noise32;
        if (labcm[i] < 0) ++noisecm;
    }
    auto count_clusters = [](const std::vector<int64_t> &l) {
        int64_t mx = -1;
        for (int64_t v : l) mx = std::max(mx, v);
        return static_cast<size_t>(mx + 1);
    };
    std::printf("labels : %zu of %zu points (%.2f%%) change cluster under canonical ids, "
                "%zu change noise status; %zu vs %zu clusters, %zu vs %zu noise; ARI %.6f\n",
                moved, m, 100.0 * static_cast<double>(moved) / static_cast<double>(m), noise_flip,
                count_clusters(lab32), count_clusters(labcm), noise32, noisecm,
                AdjustedRandIndex(lab32, labcm));
    std::printf("time   : fp32 fit %.3f s | coopmat fit %.3f s (%.3f s cold) | coopmat is %.2fx\n",
                f32_s, cm_s, cm_cold_s, f32_s / (cm_s > 0 ? cm_s : 1e-9));
}
#endif

// ---------------------------------------------------------------------------
//  --gpu-medoids: Phase 3's gate, measured directly
// ---------------------------------------------------------------------------
//
// §3.8 / §5's Phase 3 row: medoids on the K1 kernel.  The output is a set of
// row indices, one per cluster, so unlike core[] there is no tolerance to
// apply -- either the two implementations name the same rows or they do not,
// and the sharp assertion is simply "identical medoid set".
//
// When they do differ, the expected cause is a near-tie between two members
// whose fp32 sums order oppositely under the two reduction orders, so each
// disagreement is re-scored in fp64 on the host and both candidates' sums are
// printed.  A difference that is NOT a near-tie is a defect.
//
// Both arms are handed the SAME labels, from one CPU fit, so nothing here is
// contaminated by the MST differences Phase 2a measures.
#ifdef HDBSCAN_HAVE_VULKAN
void RunGpuMedoids(const float *X, size_t m, size_t n, const HdbscanCpuParams &params) {
    std::printf("device : %s\n", duckdb_hdbscan::vk::DeviceDescription().c_str());

    // One fit for the labels, shared by both arms, so nothing below is
    // contaminated by which MST produced them.  This goes through ComputeMst's
    // own seam, i.e. DUCKDB_HDBSCAN_VULKAN=1 makes the *setup* fast; the CPU
    // arm below calls ComputeMedoidsCpu directly and is unaffected either way.
    std::vector<Edge> mst = duckdb_hdbscan::ComputeMst(X, m, n, params);
    std::vector<int64_t> labels;
    std::vector<float> probs;
    LabelFromMst(mst, m, params, labels, probs);

    std::map<int64_t, std::vector<size_t>> members;
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] >= 0) members[labels[i]].push_back(i);
    }
    size_t clustered = 0, singletons = 0, biggest = 0, rows = 0, pair_work = 0;
    for (const auto &kv : members) {
        clustered += kv.second.size();
        biggest = std::max(biggest, kv.second.size());
        if (kv.second.size() == 1) {
            ++singletons; // its own medoid; never reaches the kernel
            continue;
        }
        rows += kv.second.size();
        pair_work += kv.second.size() * kv.second.size();
    }
    std::printf("input  : %zu clusters (%zu singletons), %zu clustered points, largest %zu; "
                "%zu gathered rows, sum size^2 = %zu (%.1f per row), sum size^2 * n = %.3e\n",
                members.size(), singletons, clustered, biggest, rows, pair_work,
                rows ? static_cast<double>(pair_work) / static_cast<double>(rows) : 0.0,
                static_cast<double>(pair_work) * static_cast<double>(n));

    if (!duckdb_hdbscan::vk::MedoidsSupported(rows, n, pair_work, params.metric)) {
        std::printf("gate   : REFUSED for p=%zu n=%zu metric=%s — these medoids stay on the CPU\n",
                    rows, n, params.metric.c_str());
        return;
    }

    std::vector<char> cpu(m, 0), gpu(m, 0);
    auto t0 = Clock::now();
    duckdb_hdbscan::ComputeMedoidsCpu(X, m, n, labels.data(), params.metric, cpu.data());
    const double cpu_s = SecondsSince(t0);

    // Twice: the first call pays device and pipeline creation (2.7).
    t0 = Clock::now();
    bool ok = duckdb_hdbscan::vk::ComputeMedoidsGpu(X, m, n, labels.data(), params.metric,
                                                    gpu.data());
    const double gpu_cold_s = SecondsSince(t0);
    t0 = Clock::now();
    ok = ok && duckdb_hdbscan::vk::ComputeMedoidsGpu(X, m, n, labels.data(), params.metric,
                                                     gpu.data());
    const double gpu_s = SecondsSince(t0);
    if (!ok) {
        std::printf("gpu    : FAILED — falling back to CPU is what the extension would do\n");
        return;
    }

    size_t cpu_count = 0, gpu_count = 0, differ = 0;
    for (size_t i = 0; i < m; ++i) {
        cpu_count += cpu[i] != 0;
        gpu_count += gpu[i] != 0;
        if ((cpu[i] != 0) != (gpu[i] != 0)) ++differ;
    }
    std::printf("medoid : cpu %zu, gpu %zu, want one per cluster = %zu — %s\n", cpu_count,
                gpu_count, members.size(),
                (cpu_count == members.size() && gpu_count == members.size()) ? "ok" : "MISMATCH");
    std::printf("agree  : %zu of %zu clusters pick the same medoid (%zu rows differ)\n",
                members.size() - differ / 2, members.size(), differ);

    // Every disagreement re-scored exactly, so a near-tie is distinguishable
    // from a wrong answer.  fp64 over the same terms; the metric is resolved
    // once, as everywhere else.
    if (differ != 0) {
        const duckdb_hdbscan::DistFn dist = duckdb_hdbscan::ResolveDist(params.metric);
        auto exact_sum = [&](const std::vector<size_t> &mem, size_t p) {
            double s = 0;
            for (size_t q : mem) {
                if (q != p) s += dist(X + p * n, X + q * n, n);
            }
            return s;
        };
        size_t shown = 0;
        for (const auto &kv : members) {
            size_t p_cpu = m, p_gpu = m;
            for (size_t i : kv.second) {
                if (cpu[i]) p_cpu = i;
                if (gpu[i]) p_gpu = i;
            }
            if (p_cpu == p_gpu || shown >= 8) continue;
            const double s_cpu = exact_sum(kv.second, p_cpu);
            const double s_gpu = exact_sum(kv.second, p_gpu);
            std::printf("         cluster %6" PRId64 " (%zu members): cpu row %zu sum %.9g | "
                        "gpu row %zu sum %.9g | fp64 gap %.3e (%.2e relative)\n",
                        kv.first, kv.second.size(), p_cpu, s_cpu, p_gpu, s_gpu,
                        std::fabs(s_cpu - s_gpu),
                        s_cpu != 0 ? std::fabs(s_cpu - s_gpu) / std::fabs(s_cpu) : 0.0);
            ++shown;
        }
    }
    std::printf("time   : cpu %.3f s | gpu %.3f s (%.3f s cold) | %.1fx\n", cpu_s, gpu_s,
                gpu_cold_s, cpu_s / (gpu_s > 0 ? gpu_s : 1e-9));
}
#endif

void Usage() {
    std::fprintf(stderr,
                 "usage: stage_timing <vectors.f32> [options]\n"
                 "  --m N                rows to fit (repeatable; default 8000 20000 all)\n"
                 "  --dims N             truncate each vector to its first N dims (timing only)\n"
                 "  --min-cluster-size N default 3   (clustering/Main.java's default)\n"
                 "  --min-samples N      default 1   (clustering/Main.java's default)\n"
                 "  --metric NAME        euclidean|sqeuclidean|cosine|l1 (default euclidean)\n"
                 "  --alpha X            mutual-reachability alpha (default 1; divides d, see PrimMST)\n"
                 "  --threads N          0 = the extension's own auto sizing (default)\n"
                 "  --raw                skip the l2_normalize the clustering module applies\n"
                 "  --repeat N           fits per size, fastest reported (default 1)\n"
                 "  --drift              instead of timing, fit twice — direct vs expanded-form\n"
                 "                       distances — and report what the expanded form changes\n"
                 "  --gpu-core           compare and time the Vulkan core-distance kernel (K1)\n"
                 "                       against ComputeCoreDists — Phase 1's gate\n"
                 "  --gpu                route step 1 through Vulkan while timing the whole fit\n"
                 "  --gpu-equiv          fit twice, CPU core[] vs GPU core[], and compare the MST\n"
                 "                       edge set and the labels they produce\n"
                 "  --gpu-mst            Phase 2a's gate: the full GPU MST (K1 + Borůvka) against\n"
                 "                       ComputeCoreDists + PrimMST — edge set, labels, speedup\n"
                 "  --gpu-coopmat        §7.7's A/B: the fp32 GPU fit against the coopmat-fp16 GPU\n"
                 "                       fit — how many points change label, and what it buys\n"
                 "  --gpu-medoids        Phase 3's gate: K3's medoids against ComputeMedoids —\n"
                 "                       same medoid rows, and what the reduction costs\n");
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        Usage();
        return 2;
    }
    const char *path = argv[1];

    std::vector<size_t> sizes;
    size_t dims = 0;
    int repeat = 1;
    bool normalize = true;
    bool drift = false;
    bool gpu_core = false;
    bool use_gpu = false;
    bool gpu_equiv = false;
    bool gpu_mst = false;
    bool gpu_coopmat = false;
    bool gpu_medoids = false;
    HdbscanCpuParams params;
    params.min_cluster_size = 3;
    params.min_samples = 1;
    params.metric = "euclidean";
    params.num_threads = 0;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char *what) -> const char * {
            if (i + 1 >= argc) Die(std::string("missing value for ") + what);
            return argv[++i];
        };
        if (arg == "--m") {
            sizes.push_back(std::strtoull(next("--m"), nullptr, 10));
        } else if (arg == "--dims") {
            dims = std::strtoull(next("--dims"), nullptr, 10);
        } else if (arg == "--min-cluster-size") {
            params.min_cluster_size = std::atoi(next("--min-cluster-size"));
        } else if (arg == "--min-samples") {
            params.min_samples = std::atoi(next("--min-samples"));
        } else if (arg == "--metric") {
            params.metric = next("--metric");
        } else if (arg == "--alpha") {
            params.alpha = std::atof(next("--alpha"));
        } else if (arg == "--threads") {
            params.num_threads = std::atoi(next("--threads"));
        } else if (arg == "--repeat") {
            repeat = std::atoi(next("--repeat"));
        } else if (arg == "--raw") {
            normalize = false;
        } else if (arg == "--drift") {
            drift = true;
        } else if (arg == "--gpu-core") {
            gpu_core = true;
        } else if (arg == "--gpu") {
            use_gpu = true;
        } else if (arg == "--gpu-equiv") {
            gpu_equiv = true;
        } else if (arg == "--gpu-mst") {
            gpu_mst = true;
        } else if (arg == "--gpu-coopmat") {
            gpu_coopmat = true;
        } else if (arg == "--gpu-medoids") {
            gpu_medoids = true;
        } else {
            Usage();
            Die("unknown option " + arg);
        }
    }
    if (repeat < 1) Die("--repeat must be >= 1");

    const Dataset data = LoadVectors(path);
    if (dims == 0) dims = data.n;
    if (dims > data.n) Die("--dims exceeds the file's vector length");
    if (sizes.empty()) sizes = {8000, 20000, data.m};

    std::printf("file      : %s (%zu x %zu)\n", path, data.m, data.n);
    std::printf("fit       : n=%zu%s, metric=%s, min_cluster_size=%d, min_samples=%d, %s\n",
                dims, dims == data.n ? "" : " (TRUNCATED — timing only)", params.metric.c_str(),
                params.min_cluster_size, params.min_samples,
                normalize ? "l2-normalised" : "raw");
    std::printf("simd      : %s, hardware_concurrency-derived default %zu\n",
                duckdb_hdbscan::SimdKernelName(), duckdb_hdbscan::DefaultThreadCount());
    if (gpu_medoids) {
        std::printf("mode      : Vulkan K3 medoids vs ComputeMedoids, over one CPU fit's labels\n");
    } else if (gpu_coopmat) {
        std::printf("mode      : fp32 GPU fit vs coopmat-fp16 GPU fit (§7.7 A/B), same CPU tail\n");
    } else if (gpu_mst) {
        std::printf("mode      : full GPU MST (K1 + dense Borůvka) vs ComputeCoreDists + PrimMST\n");
    } else if (gpu_equiv) {
        std::printf("mode      : CPU core[] vs GPU core[], through the same Prim and the same tail\n");
    } else if (gpu_core) {
        std::printf("mode      : Vulkan K1 vs ComputeCoreDists\n");
    } else if (drift) {
        std::printf("mode      : direct (L2SqrtUnexpanded) vs expanded (L2SqrtExpanded); "
                    "same stages, same comparator, same tail\n");
    } else {
        std::printf("\n%8s %6s %9s %9s %9s %9s %9s %8s %8s %7s\n", "m", "thr", "core[s]", "mst[s]",
                    "tail[s]", "total[s]", "op/s", "core%", "mst%", "amdahl");
    }
    std::fflush(stdout);

    for (size_t m : sizes) {
        if (m < 2 || m > data.m) Die("--m out of range for this file");
        std::vector<float> x = Slice(data, m, dims);
        if (normalize) NormalizeRows(x, m, dims);

        if (gpu_medoids) {
            std::printf("\n=== m = %zu ===\n", m);
#ifdef HDBSCAN_HAVE_VULKAN
            RunGpuMedoids(x.data(), m, dims, params);
#else
            std::printf("built without HDBSCAN_HAVE_VULKAN — see bench/build.sh\n");
#endif
            std::fflush(stdout);
            continue;
        }
        if (gpu_coopmat) {
            std::printf("\n=== m = %zu ===\n", m);
#ifdef HDBSCAN_HAVE_VULKAN
            RunGpuCoopmat(x.data(), m, dims, params);
#else
            std::printf("built without HDBSCAN_HAVE_VULKAN — see bench/build.sh\n");
#endif
            std::fflush(stdout);
            continue;
        }
        if (gpu_mst) {
            std::printf("\n=== m = %zu ===\n", m);
#ifdef HDBSCAN_HAVE_VULKAN
            RunGpuMst(x.data(), m, dims, params);
#else
            std::printf("built without HDBSCAN_HAVE_VULKAN — see bench/build.sh\n");
#endif
            std::fflush(stdout);
            continue;
        }
        if (gpu_equiv) {
            std::printf("\n=== m = %zu ===\n", m);
#ifdef HDBSCAN_HAVE_VULKAN
            RunGpuEquiv(x.data(), m, dims, params);
#else
            std::printf("built without HDBSCAN_HAVE_VULKAN — see bench/build.sh\n");
#endif
            std::fflush(stdout);
            continue;
        }
        if (gpu_core) {
            std::printf("\n=== m = %zu ===\n", m);
#ifdef HDBSCAN_HAVE_VULKAN
            RunGpuCore(x.data(), m, dims, params);
#else
            std::printf("built without HDBSCAN_HAVE_VULKAN — see bench/build.sh\n");
#endif
            std::fflush(stdout);
            continue;
        }
        if (drift) {
            std::printf("\n=== m = %zu ===\n", m);
            RunDrift(x.data(), m, dims, params);
            std::fflush(stdout);
            continue;
        }

        FitResult best;
        for (int rep = 0; rep < repeat; ++rep) {
            FitResult r = RunTimed(x.data(), m, dims, params, use_gpu);
            if (rep == 0 || r.t.total < best.t.total) best = r;
        }

        // Both O(m^2 n) stages together move ~2 m^2 n vector elements.
        const double elem_ops = 2.0 * static_cast<double>(m) * static_cast<double>(m) *
                                static_cast<double>(dims);
        const double gpu_stages = best.t.core + best.t.mst;
        std::printf("%8zu %6zu %9.3f %9.3f %9.3f %9.3f %9.2e %7.1f%% %7.1f%% %6.1fx\n", m,
                    best.threads, best.t.core, best.t.mst, best.t.tail(), best.t.total,
                    elem_ops / (gpu_stages > 0 ? gpu_stages : 1.0),
                    100.0 * best.t.core / best.t.total, 100.0 * best.t.mst / best.t.total,
                    best.t.total / (best.t.tail() > 0 ? best.t.tail() : 1e-9));
        std::printf("%8s step 1 ran on %s\n", "", best.core_on_gpu ? "the GPU" : "the CPU");
        std::printf("%8s dendrogram %.3f  condense %.3f  select %.3f  label %.3f | "
                    "edges %zu  clusters %zu  noise %zu (%.1f%%)\n",
                    "", best.t.dend, best.t.condense, best.t.select, best.t.label, best.mst_edges,
                    best.clusters, best.noise, 100.0 * static_cast<double>(best.noise) /
                                                   static_cast<double>(m));
        std::fflush(stdout);
    }
    return 0;
}
