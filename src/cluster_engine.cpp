#include "cluster_engine.hpp"
#include "cpu_hdbscan.hpp"
#include "postprocess.hpp"
#ifdef HDBSCAN_HAVE_VULKAN
// context.hpp for ContextLive() -- the gate below needs to know whether the
// 50-200 ms of 2.7 has already been paid, which is a fact about the harness
// rather than about the backend.
#include "vulkan/context.hpp"
#include "vulkan/vk_hdbscan.hpp"
#endif

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <string>

namespace duckdb_hdbscan {

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

Backend ParseBackend(const std::string& s) {
    const std::string lower = to_lower(s);
    if (lower == "auto")   return Backend::Auto;
    if (lower == "cpu")    return Backend::CPU;
    if (lower == "vulkan") return Backend::Vulkan;
    throw std::invalid_argument("Unknown backend '" + s +
                                "'; expected 'auto', 'vulkan', or 'cpu'");
}

std::string BackendName(Backend backend) {
    switch (backend) {
    case Backend::Auto:   return "auto";
    case Backend::Vulkan: return "vulkan";
    case Backend::CPU:    break;
    }
    return "cpu";
}

#ifdef HDBSCAN_HAVE_VULKAN
// Is a Vulkan fit worth its fixed costs at this shape?
//
// §3.7 proposed one gate, `m >= 20000 || m^2*n >= 1e11`.  Measuring it (§5.6a)
// says two things that form does not: the *device class* decides more than the
// size does, which is vk::AutoEligible()'s job; and the fixed cost that matters
// at small m is the 50-200 ms of device and pipeline creation, which 2.7 pays
// at most once per process.  So there are two constants here, not one, and both
// are in m^2*n -- the CPU's own cost model -- rather than in m, because a
// 2 000-row fit over 2 048 dimensions and one over 16 are three orders of
// magnitude apart in work and identical in m.
//
// The CPU runs steps 1-2 at ~1e11 element-ops/s in this range (§5.1a), so the
// cold gate is ~0.3 s of CPU work -- comfortably more than the setup it has to
// earn back -- and the warm gate ~0.01 s, below which nothing is worth moving
// anywhere.  Measured on the RTX 5080, the GPU already wins at 5e8 (m = 2 000,
// n = 2048: 2.4x), so the warm gate is deliberately conservative rather than
// tuned to the last percent.
static bool VulkanProfitable(size_t m, size_t n) {
    const double work = static_cast<double>(m) * static_cast<double>(m) * static_cast<double>(n);
    const double gate = vk::ContextLive() ? 1.0e9 : 3.0e10;
    return work >= gate;
}

// An explicit Vulkan request reports an unavailable device. Auto may fall back to CPU.
static bool ResolveVulkan(const HdbscanParams& params, size_t m, size_t n, std::string& error) {
    if (params.backend == Backend::CPU) return false;

    // The session's device choice.  A request rather than a switch: the device
    // is process-global (2.7) and another fit may be on it, so the rebuild
    // happens between fits, inside vk_hdbscan.cpp's fit lock.
    vk::SelectDevice(params.vulkan_device);

    // DUCKDB_HDBSCAN_VULKAN=1 -- the override that keeps the losing regimes
    // measurable.  Skips every gate below, including the device class.
    if (vk::Forced()) return true;

    if (params.backend == Backend::Vulkan) {
        // Named explicitly: no profitability gate, because an explicit backend
        // is a decision and not a hint.  But no device at all is an error, not
        // a quiet CPU fit -- the one place this backend is not advisory.
        if (!vk::Available()) {
            error = "Vulkan backend requested but not available: " + vk::DeviceDescription();
            return false;
        }
        return true;
    }

    // Deliberately does not call Available(): AutoEligible() has already proved
    // a usable device exists by enumerating, and every seam downstream is
    // advisory, so the device itself is created by whichever kernel first has
    // work worth doing -- and not at all when none does.
    return VulkanProfitable(m, n) && vk::AutoEligible();
}
#endif

std::string ClusterRun(const float* X, size_t m, size_t n, size_t total_records,
                       const HdbscanParams& params,
                       int64_t* labels, float* prob,
                       char* is_medoid) {
    try {
        // alpha divides the raw distance inside the mutual reachability (see
        // PrimMST), so a non-positive value is a division by zero or a sign
        // flip rather than merely an odd setting.  The reference implementation
        // rejects it too.  The negated form also rejects NaN.
        if (!(params.alpha > 0.0)) {
            return "HDBSCAN error: alpha must be > 0";
        }

        // Resolved once and used by both seams -- steps 1-2 and the medoid pass
        // -- so one fit cannot run half on each backend by accident.
        bool allow_vulkan = false;
#ifdef HDBSCAN_HAVE_VULKAN
        {
            std::string vulkan_error;
            allow_vulkan = ResolveVulkan(params, m, n, vulkan_error);
            if (!vulkan_error.empty()) return vulkan_error;
        }
#else
        if (params.backend == Backend::Vulkan) {
            return "Vulkan backend requested but this build has no Vulkan support "
                   "(vulkan/vulkan.h and glslc are needed at build time)";
        }
#endif

        HdbscanCpuParams cpu_params;
        cpu_params.min_cluster_size          = params.min_cluster_size;
        cpu_params.min_samples               = params.effective_min_samples();
        cpu_params.max_cluster_size          = params.max_cluster_size;
        cpu_params.cluster_selection_epsilon = params.cluster_selection_epsilon;
        cpu_params.alpha                     = params.alpha;
        cpu_params.allow_single_cluster      = params.allow_single_cluster;
        cpu_params.cluster_selection_method  = params.cluster_selection_method;
        cpu_params.metric                    = params.metric;
        cpu_params.num_threads               = params.num_threads;
        cpu_params.allow_vulkan              = allow_vulkan;

        RunCpuHdbscan(X, m, n, cpu_params, labels, prob);

        if (params.max_cluster_size_fraction > 0.0 &&
            params.max_cluster_size_fraction < 1.0) {
            DropLargeClustersAsNoise(labels, prob, m, total_records,
                                     params.max_cluster_size_fraction);
        }

        if (is_medoid != nullptr) {
            ComputeMedoids(X, m, n, labels, params.metric, is_medoid, allow_vulkan);
        }

    } catch (const std::exception& ex) {
        return std::string("HDBSCAN error: ") + ex.what();
    } catch (...) {
        return "HDBSCAN: unknown error";
    }

    return {};
}

std::string RelativeValidityRun(const float* X, size_t m, size_t n, const int64_t* labels,
                                const HdbscanParams& params, double* score) {
    try {
        if (!(params.alpha > 0.0)) {
            return "HDBSCAN error: alpha must be > 0";
        }
        if (m < 2) {
            *score = std::nan("");
            return {};
        }

        // The same resolution ClusterRun makes, for the same reason: this is
        // steps 1-2 and nothing else, so it takes the MST backend the fit would
        // have taken at this shape.
        bool allow_vulkan = false;
#ifdef HDBSCAN_HAVE_VULKAN
        {
            std::string vulkan_error;
            allow_vulkan = ResolveVulkan(params, m, n, vulkan_error);
            if (!vulkan_error.empty()) return vulkan_error;
        }
#else
        if (params.backend == Backend::Vulkan) {
            return "Vulkan backend requested but this build has no Vulkan support "
                   "(vulkan/vulkan.h and glslc are needed at build time)";
        }
#endif

        HdbscanCpuParams cpu_params;
        cpu_params.min_samples  = params.effective_min_samples();
        cpu_params.alpha        = params.alpha;
        cpu_params.metric       = params.metric;
        cpu_params.num_threads  = params.num_threads;
        cpu_params.allow_vulkan = allow_vulkan;

        std::vector<Edge> mst = ComputeMst(X, m, n, cpu_params);
        *score = mst.empty() ? std::nan("") : RelativeValidityFromMst(mst, labels, m);
    } catch (const std::exception& ex) {
        return std::string("HDBSCAN error: ") + ex.what();
    } catch (...) {
        return "HDBSCAN: unknown error";
    }
    return {};
}

} // namespace duckdb_hdbscan
