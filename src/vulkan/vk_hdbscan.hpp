#pragma once
// The GPU half of the HDBSCAN fit.  Phase 1 of doc/vulkan_backend_plan.md
// moved K1 (core distances) to the GPU; Phase 2a adds K2, a dense Borůvka MST,
// so the whole of steps 1-2 runs there and the CPU keeps only the m log m tail.
//
// Every entry point here is advisory.  A false return is never an error the
// caller should propagate -- no device, too little memory, a parameter the
// kernel does not cover -- it means "run the CPU path instead", which is always
// correct, just slower.

#include "cpu_hdbscan.hpp" // Edge — the §2.2 seam's currency

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace duckdb_hdbscan {
namespace vk {

// True if a usable Vulkan device exists.  Cheap after the first call; the first
// call pays 50-200 ms of device and pipeline creation (2.7).
bool Available();

// True if §7.7's cooperative-matrix experiment arm can run here: the device
// advertises the 16x16x16 f16/f16 -> f32 subgroup shape and the features its
// SPIR-V needs.  The arm itself is opt-in through DUCKDB_HDBSCAN_VULKAN_COOPMAT=1
// and silently degrades to the fp32 kernels when this is false; the harness
// checks it so a refused arm is reported rather than measured vacuously.
bool CoopmatAvailable();

// One line describing the device in use, or why there is none.  Fed to
// hdbscan_gpu_info() in Phase 4; useful in tests before then.
std::string DeviceDescription();

// The subgroup width a compute shader on this device actually runs at, or 0 if
// it could not be measured.
//
// Deliberately not VkPhysicalDeviceSubgroupProperties::subgroupSize: that is
// what the driver advertises, and RADV advertises 64 while compiling compute
// shaders as wave32 under RADV_PERFTEST=cswave32.  §7.5 is a statement about the
// width the kernel ran at, so it is read from inside a kernel.  Cached.
uint32_t ActualSubgroupSize();

// Would ComputeCoreDistsGpu accept this shape?  Split out so the caller can
// decide between backends before touching any data, and so tests can assert the
// gate rather than infer it from a timing.
bool CoreDistsSupported(size_t m, size_t n, int min_samples, const std::string &metric);

// Fills core[0..m) with the min_samples-th smallest distance from each row of X
// to any other row -- the same value ComputeCoreDists produces, up to the
// floating-point reassociation any different reduction order implies (§5.1c,
// §7.2).  X is row-major, m rows of n floats.
//
// Returns false without touching core[] if the fit could not run, including
// every failure inside Vulkan.  Never throws.
bool ComputeCoreDistsGpu(const float *X, size_t m, size_t n, int min_samples,
                         const std::string &metric, float *core);

// Would ComputeMstGpu accept this shape?  Everything CoreDistsSupported gates
// on, plus the 64-bit shader integer and buffer-atomic features §3.3's packed
// argmin needs, plus alpha > 0 (it divides — see PrimMST's note).
bool MstSupported(size_t m, size_t n, int min_samples, const std::string &metric, double alpha);

// The whole of steps 1-2 on the GPU: K1's core distances feeding a dense
// Borůvka MST (§3.3 / §3.4a).  On success `mst` holds a spanning tree of the
// mutual reachability graph — the same edge set PrimMST produces, because both
// sides order edges by the same total order (weight, min(src,dst),
// max(src,dst)) and under a total order the MST is unique.  On a disconnected
// input (unreachable through a complete finite graph, but §3.4b's termination
// rule) it holds a spanning forest, which is also what Prim returns there.
//
// Returns false with `mst` untouched if the fit could not run.  Never throws.
bool ComputeMstGpu(const float *X, size_t m, size_t n, int min_samples,
                   const std::string &metric, double alpha, std::vector<Edge> &mst);

// Would ComputeMedoidsGpu accept this shape?  Both numbers come from the
// caller's labels rather than from m: `p` is the rows it would touch — the
// members of clusters with at least two of them — and `pair_work` is
// Σ sizeᶜ², the pairs it would compute.
//
// Unlike the other two gates this one refuses *profitable* shapes as well as
// impossible ones.  The kernel moves p·n floats to compute pair_work·n of
// them, so a collection of many tiny clusters spends all its time on the
// transfer: measured, 2 199 clusters of ≤ 26 members over 10 035 rows take
// 0.006 s on the CPU and 0.099 s here.  See vk_hdbscan.cpp for the constant.
bool MedoidsSupported(size_t p, size_t n, size_t pair_work, const std::string &metric);

// Sets is_medoid[i] = 1 for the medoid of each cluster and 0 elsewhere — the
// same output ComputeMedoids produces (postprocess.cpp), computed by K3: the
// per-row sums of within-cluster distances on the GPU, the argmin on the host.
// `labels` is the caller's labelling, -1 for noise; X is row-major, m rows of n
// floats, in the caller's own row order.
//
// The tie rule is the CPU's: the first member, in ascending row index, that
// attains the minimum sum.  Sums are fp32 and accumulated in the CPU's order,
// but the individual distances carry the reassociation of a different
// n-reduction, so a near-tie between two members can resolve the other way —
// the same class of difference as §5.2d's MST weights.
//
// Returns false with is_medoid untouched if the fit could not run, including
// when there is no GPU-shaped work at all (every cluster a singleton), so a
// true return always means the kernel ran.  Never throws.
bool ComputeMedoidsGpu(const float *X, size_t m, size_t n, const int64_t *labels,
                       const std::string &metric, char *is_medoid);

// DUCKDB_HDBSCAN_VULKAN=1 -- force the Vulkan path wherever a kernel accepts
// the shape, ignoring every profitability gate.
//
// Phase 4 moved the *decision* to `backend := 'vulkan'` and the auto resolution
// order of §3.7, so this is no longer how a fit reaches the GPU.  It survives
// as the override that keeps the losing regimes measurable -- the same role
// DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE plays for K3's gate (§5.5b) -- and as the
// switch bench/vulkan_sql_check.sh and bench/concurrent_check.c already use.
bool Forced();

// Would `backend := 'auto'` be willing to run on the device the selector points
// at?  Only for a device the user named explicitly, or a discrete GPU.
//
// Measured 2026-08-14 (§5.6a): against 16 CPU cores, this machine's integrated
// Radeon runs steps 1-2 at 0.1-0.2x at every size from m = 500 to 8 000 -- flat,
// so there is no crossover to find -- and lavapipe at 0.0-0.1x, while the
// discrete RTX wins from m = 500 upwards.  A software or integrated device is
// therefore not something `auto` should discover on its own; it is something a
// user asks for.
//
// Enumeration only: no device is created, so this is cheap enough to ask on
// every fit and cannot cost the 50-200 ms of 2.7 for a fit that then runs on
// the CPU anyway.
bool AutoEligible();

// Points the backend at a device, using the grammar of
// DUCKDB_HDBSCAN_VULKAN_DEVICE: an index from hdbscan_vulkan_devices(), a
// case-sensitive substring of the device name, or "" for the environment
// variable and then the automatic ranking.
//
// Takes effect at the next fit: the device is process-global (2.7) and one may
// be running, so the rebuild happens under the fit lock rather than here.
void SelectDevice(const std::string &selector);

// Drops the cached pipelines and then the device.
//
// Use this rather than vk::Shutdown() directly: the pipeline cache holds objects
// that reference the context, so tearing the context down first leaves them
// pointing at freed memory.  Nothing calls this in a normal run -- the context
// is meant to outlive individual fits (2.7) and is deliberately leaked at exit,
// because releasing a Vulkan device during static destruction is a well-known
// way to crash on the way out.
void ReleaseResources();

} // namespace vk
} // namespace duckdb_hdbscan
