#include "vulkan/vk_hdbscan.hpp"

#include "distance.hpp"
#include "vulkan/context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <vector>

namespace duckdb_hdbscan {
namespace vk {

namespace {

// Bundled SPIR-V words are compiled directly into the extension.
const uint32_t kKnnTileSpv[] = {
#include "shaders/compiled/knn_tile.spv.inc"
};

const uint32_t kBoruvkaMinEdgeSpv[] = {
#include "shaders/compiled/boruvka_minedge.spv.inc"
};

// §7.7's experimental arm (fp16-input cooperative matrices); see the shader
// headers for why it exists and why it can never be the default.
const uint32_t kKnnTileCmSpv[] = {
#include "shaders/compiled/knn_tile_cm.spv.inc"
};

const uint32_t kBoruvkaMinEdgeCmSpv[] = {
#include "shaders/compiled/boruvka_minedge_cm.spv.inc"
};

// K3 — the medoid reduction (Phase 3, §3.8).
const uint32_t kMedoidSumSpv[] = {
#include "shaders/compiled/medoid_sum.spv.inc"
};

const uint32_t kSubgroupProbeSpv[] = {
#include "shaders/compiled/subgroup_probe.spv.inc"
};

// Which shader a cached pipeline was built from.  Part of the cache key: the
// kernels share tile/metric tuples, and a key that ignored the shader would
// hand K2 a K1 pipeline.
enum Shader : uint32_t {
    kShaderKnnTile = 0,
    kShaderBoruvkaMinEdge = 1,
    kShaderKnnTileCoopmat = 2,
    kShaderBoruvkaMinEdgeCoopmat = 3,
    kShaderMedoidSum = 4,
};

// Specialization constant ids, matching the layout(constant_id = ...) in
// knn_tile.comp.
enum KnnSpecId : uint32_t {
    kSpecTileM = 0,
    kSpecTileN = 1,
    kSpecTileK = 2,
    kSpecKCap = 3,
    kSpecMetric = 4,
    kSpecExpanded = 5,
    kSpecWorkgroup = 6,
};

// ...and in boruvka_minedge.comp, which has no top-k and therefore no K_CAP.
enum BoruvkaSpecId : uint32_t {
    kBSpecTileM = 0,
    kBSpecTileN = 1,
    kBSpecTileK = 2,
    kBSpecMetric = 3,
    kBSpecExpanded = 4,
    kBSpecWorkgroup = 5,
};

// ...and in the *_cm.comp pair, whose tile geometry is compiled in (the
// 16x16x16 fragment shape fixes it) so only these remain to specialise.
enum KnnCmSpecId : uint32_t {
    kCmSpecKCap = 0,
    kCmSpecMetric = 1,
    kCmSpecWorkgroup = 2,
};
enum BoruvkaCmSpecId : uint32_t {
    kBCmSpecMetric = 0,
    kBCmSpecWorkgroup = 1,
};

// ...and in medoid_sum.comp, which shares K2's set exactly (no top-k either).
enum MedoidSpecId : uint32_t {
    kMSpecTileM = 0,
    kMSpecTileN = 1,
    kMSpecTileK = 2,
    kMSpecMetric = 3,
    kMSpecExpanded = 4,
    kMSpecWorkgroup = 5,
};

// The *_cm.comp output tile edge, matching their `const uint TILE`.
constexpr uint32_t kCmTile = 64;
// ...and their workgroup contract: one subgroup per fragment subtile (the
// fastest of the occupancy configurations tried — see knn_tile_cm.comp).
constexpr uint32_t kCmSubgroups = 16;

struct KnnParams {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t row_block0;
};

struct BoruvkaParams {
    uint32_t m;
    uint32_t n;
    uint32_t row_block0;
    float alpha;
};

struct MedoidParams {
    uint32_t p; // gathered rows, not the caller's m
    uint32_t n;
    uint32_t row_block0;
};

// Above this the K1 shader's per-row queue no longer fits the shapes below, and
// a bigger one would cost every row shared memory it does not need.
// min_samples is 1-25 in practice (Main.java defaults to 1), so this is not a
// real ceiling; anything past it is simply the CPU's.
constexpr uint32_t kMaxK = 32;

struct TileShape {
    uint32_t m, n, k;
    uint32_t Workgroup() const { return (m / 2) * (n / 2); } // 2x2 register blocking
    uint32_t KnnSharedBytes(uint32_t k_cap) const {
        return 4u * (k * (m + 1) + k * (n + 1) + m * n + m * k_cap);
    }
    // No score tile and no queue -- the reduction goes through four small
    // uint arrays instead -- so the same 64x64 tile that needs K1 to shrink on
    // lavapipe fits everywhere here.
    uint32_t BoruvkaSharedBytes() const {
        return 4u * (k * (m + 1) + k * (n + 1) + 2 * (m + n));
    }
    // K1's staging and score tile, without the top-k queue: a row's sum is one
    // register, so the largest tile fits lavapipe's 32 KB floor too.
    uint32_t MedoidSharedBytes() const {
        return 4u * (k * (m + 1) + k * (n + 1) + m * n);
    }
};

// Tried largest first.  A bigger row/column tile is a straight reduction in
// global traffic -- each workgroup re-reads X once per row block -- so the only
// reason to use a small one is a device that cannot hold the staging arrays.
// lavapipe's 32 KB is what makes the last two entries necessary (§5.1b).
constexpr TileShape kTileShapes[] = {
    {64, 64, 16},
    {48, 48, 32},
    {32, 32, 32},
    {16, 16, 32},
};

uint32_t RoundK(int min_samples) {
    uint32_t k = 4;
    while (k < static_cast<uint32_t>(min_samples)) k *= 2;
    return k;
}

bool PickKnnTiles(const DeviceInfo &info, uint32_t k_cap, TileShape &out) {
    for (const TileShape &shape : kTileShapes) {
        if (shape.Workgroup() > info.max_workgroup_invocations) continue;
        if (shape.KnnSharedBytes(k_cap) > info.max_shared_memory) continue;
        out = shape;
        return true;
    }
    return false;
}

bool PickBoruvkaTiles(const DeviceInfo &info, TileShape &out) {
    for (const TileShape &shape : kTileShapes) {
        if (shape.Workgroup() > info.max_workgroup_invocations) continue;
        if (shape.BoruvkaSharedBytes() > info.max_shared_memory) continue;
        out = shape;
        return true;
    }
    return false;
}

bool PickMedoidTiles(const DeviceInfo &info, TileShape &out) {
    for (const TileShape &shape : kTileShapes) {
        if (shape.Workgroup() > info.max_workgroup_invocations) continue;
        if (shape.MedoidSharedBytes() > info.max_shared_memory) continue;
        out = shape;
        return true;
    }
    return false;
}

// Round-by-round progress on stderr, for the bench harnesses and for §7-style
// debugging.  Never on by default: this is a library inside a database.
bool TraceEnabled() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN_TRACE");
    return env && env[0] == '1';
}

// §8's knob, and what §7.7's A/B needs to be runnable at all.  Off by default:
// Phase 0 (§5.1c) measured that the expanded form buys nothing here and costs
// four orders of magnitude of relative accuracy on near-duplicate pairs.
bool WantExpanded() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN_EXPANDED");
    return env && env[0] == '1';
}

// §7.7's knob: route the distance work through the *_cm.comp pair (fp16-input
// cooperative matrices).  An experiment arm, never a default — §8 explains why
// fp16 inputs are disqualifying, §5.4 measures it.  When requested but the
// device cannot (no extension, no fitting shape, l1) the fit silently runs the
// fp32 kernels: an experiment knob must not change whether a fit succeeds.
bool WantCoopmat() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN_COOPMAT");
    return env && env[0] == '1';
}

// K3's profitability gate, as a weighted mean cluster size: Σ sizeᶜ² / p is the
// size of the cluster an average clustered POINT belongs to, which is exactly
// the pair work each uploaded row earns.  Below the crossover the kernel moves
// more bytes than it computes and the transfer has nothing to amortise against.
//
// **Was 64, raised to 1024 on 2026-08-14** when ComputeMedoidsCpu gained
// within-cluster parallelism (§5.7): the CPU side of every comparison below got
// up to 8x faster, so the crossover moved with it.  Measured on real `themes`
// vectors, ratio → GPU speedup over the CPU, before → after that change:
//
//   5.8 → 0.06x → 0.3x   158 → 2.6x → 0.8x    610 → 5.5x → 1.0x
//   39.7 → 0.2x → 0.4x   281 → 2.0x → 0.8x    25 006 → 132x → 15.8x
//
// Parity is now at ratio ≈ 610 rather than ≈ 84, and this constant sits just
// past it.  Past rather than at, for a reason the old placement did not have:
// choosing the GPU can cost the 191 ms of first device creation (§5.6a) to save
// the ~2 ms the two arms differ by down there, while the band between parity and
// 1024 is worth ~10 ms either way.  Above it the GPU is still an order of
// magnitude ahead, which is the case the gate exists to let through.
constexpr size_t kMedoidMinMeanClusterSize = 1024;

// Ignores the profitability half of K3's gate, so the losing regime stays
// measurable rather than merely asserted -- the same reason
// DUCKDB_HDBSCAN_VULKAN_COOPMAT survived §5.4's verdict.  A number in the plan
// that cannot be re-run is a number that rots.
bool ForceMedoids() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN_MEDOID_FORCE");
    return env && env[0] == '1';
}

bool CoopmatUsable(const Context &ctx) {
    const DeviceInfo &info = ctx.Info();
    if (!info.has_coopmat_f16_f32) return false;
    uint32_t sg = ActualSubgroupSize();
    if (sg == 0) sg = info.subgroup_size;
    if (sg == 0) return false;
    if (kCmSubgroups * sg > info.max_workgroup_invocations) return false;
    // Worst-case shared budget of the pair: knn_tile_cm at K_CAP = 32 —
    // fp16 strips (4 KB) + the fp32 dot tile (16 KB) + the top-k (8 KB).
    if (info.max_shared_memory < 28u * 1024u) return false;
    return true;
}

// A pipeline costs 50-200 ms to build and depends only on this tuple, while an
// iterative clustering run fits the same shape over and over (2.7).
struct PipelineKey {
    uint32_t shader, tile_m, tile_n, tile_k, k_cap, metric, expanded;
    bool operator<(const PipelineKey &o) const {
        return std::tie(shader, tile_m, tile_n, tile_k, k_cap, metric, expanded) <
               std::tie(o.shader, o.tile_m, o.tile_n, o.tile_k, o.k_cap, o.metric, o.expanded);
    }
};

// The measured subgroup width (§7.5), and whether it has been probed on the
// current device. ActualSubgroupSize() can also run outside a fit. When
// both locks are needed, take g_fit_mutex before g_subgroup_mutex.
std::mutex g_subgroup_mutex;
uint32_t g_subgroup_size = 0;
bool g_subgroup_probed = false;

// 2.6, at fit granularity: the cached pipelines above are shared, and a
// pipeline's descriptor set is rebound per fit, so two concurrent hdbscan()
// aggregates must not interleave BindBuffers/Dispatch on the same pipeline.
// One GPU serves one fit at a time anyway, so a coarse mutex costs nothing a
// finer scheme would win back.
std::mutex g_fit_mutex;
std::map<PipelineKey, Pipeline> g_pipelines;

// All callers hold g_fit_mutex from lookup through the final dispatch.
// The coopmat path can therefore probe the subgroup without already
// holding the mutex that protects the probe.
Pipeline *GetPipeline(Context &ctx, const PipelineKey &key) {
    auto it = g_pipelines.find(key);
    if (it != g_pipelines.end()) return it->second.Valid() ? &it->second : nullptr;

    const TileShape tiles{key.tile_m, key.tile_n, key.tile_k};
    Pipeline pipeline;
    if (key.shader == kShaderKnnTile) {
        const std::vector<SpecConstant> spec = {
            {kSpecTileM, key.tile_m},   {kSpecTileN, key.tile_n},
            {kSpecTileK, key.tile_k},   {kSpecKCap, key.k_cap},
            {kSpecMetric, key.metric},  {kSpecExpanded, key.expanded},
            {kSpecWorkgroup, tiles.Workgroup()},
        };
        pipeline = ctx.CreatePipeline(kKnnTileSpv, sizeof(kKnnTileSpv) / sizeof(uint32_t),
                                      /*binding_count=*/3, sizeof(KnnParams), spec);
    } else if (key.shader == kShaderBoruvkaMinEdge) {
        const std::vector<SpecConstant> spec = {
            {kBSpecTileM, key.tile_m},   {kBSpecTileN, key.tile_n},
            {kBSpecTileK, key.tile_k},   {kBSpecMetric, key.metric},
            {kBSpecExpanded, key.expanded}, {kBSpecWorkgroup, tiles.Workgroup()},
        };
        pipeline = ctx.CreatePipeline(kBoruvkaMinEdgeSpv,
                                      sizeof(kBoruvkaMinEdgeSpv) / sizeof(uint32_t),
                                      /*binding_count=*/5, sizeof(BoruvkaParams), spec);
    } else if (key.shader == kShaderMedoidSum) {
        const std::vector<SpecConstant> spec = {
            {kMSpecTileM, key.tile_m},   {kMSpecTileN, key.tile_n},
            {kMSpecTileK, key.tile_k},   {kMSpecMetric, key.metric},
            {kMSpecExpanded, key.expanded}, {kMSpecWorkgroup, tiles.Workgroup()},
        };
        pipeline = ctx.CreatePipeline(kMedoidSumSpv, sizeof(kMedoidSumSpv) / sizeof(uint32_t),
                                      /*binding_count=*/4, sizeof(MedoidParams), spec);
    } else {
        // The coopmat pair.  Their workgroup is kCmSubgroups of the width the
        // device actually runs (see knn_tile_cm.comp on the subtile contract),
        // measured rather than read off a property for the §7.5 reason.
        uint32_t sg = ActualSubgroupSize();
        if (sg == 0) sg = ctx.Info().subgroup_size;
        const uint32_t wg = kCmSubgroups * sg;
        if (key.shader == kShaderKnnTileCoopmat) {
            const std::vector<SpecConstant> spec = {
                {kCmSpecKCap, key.k_cap},
                {kCmSpecMetric, key.metric},
                {kCmSpecWorkgroup, wg},
            };
            pipeline = ctx.CreatePipeline(kKnnTileCmSpv, sizeof(kKnnTileCmSpv) / sizeof(uint32_t),
                                          /*binding_count=*/3, sizeof(KnnParams), spec);
        } else {
            const std::vector<SpecConstant> spec = {
                {kBCmSpecMetric, key.metric},
                {kBCmSpecWorkgroup, wg},
            };
            pipeline = ctx.CreatePipeline(kBoruvkaMinEdgeCmSpv,
                                          sizeof(kBoruvkaMinEdgeCmSpv) / sizeof(uint32_t),
                                          /*binding_count=*/5, sizeof(BoruvkaParams), spec);
        }
    }
    // A failed pipeline is cached too: it will fail identically next time, and
    // re-attempting a 200 ms compile on every fit would be worse than the miss.
    auto inserted = g_pipelines.emplace(key, std::move(pipeline));
    return inserted.first->second.Valid() ? &inserted.first->second : nullptr;
}

// Squared L2 norm per row, matching NormL2's plain linear sum (distance.cpp:682)
// so the shader's cosine agrees with the CPU's on the same reduction order.
std::vector<float> RowNorms(const float *X, size_t m, size_t n) {
    std::vector<float> norms(m);
    for (size_t i = 0; i < m; ++i) {
        const float *row = X + i * n;
        float acc = 0.0f;
        for (size_t j = 0; j < n; ++j) acc += row[j] * row[j];
        norms[i] = acc;
    }
    return norms;
}

// One dispatch covers this many multiply-adds at most.  §8: a single dispatch
// spanning the whole fit would sit on the queue for seconds and trip Windows'
// TDR reset; splitting it costs one submission each and nothing else.  The
// number is chosen so a dispatch is tens of milliseconds on a real GPU and
// still well under the 60 s deadlock guard on lavapipe.
constexpr double kFlopsPerDispatch = 2.0e11;

// Uploads X (and, when the metric needs them, the row norms) into freshly
// created device buffers.  Staging is scoped inside so the copies are released
// before any kernel runs: on a 38k x 2048 fit that is 313 MB of memory handed
// back before the dispatches need headroom.
bool UploadInputs(Context &ctx, const float *X, size_t m, size_t n, bool needs_norms,
                  Buffer &x_dev, Buffer &norm_dev) {
    const uint64_t x_bytes = static_cast<uint64_t>(m) * n * sizeof(float);
    // Only cosine and the expanded form read norms, but the descriptor set
    // always binds the slot, so give the others a minimal real allocation
    // rather than a null descriptor.
    const uint64_t norm_bytes = needs_norms ? m * sizeof(float) : sizeof(float);

    x_dev = ctx.CreateBuffer(x_bytes, BufferKind::Device);
    norm_dev = ctx.CreateBuffer(norm_bytes, BufferKind::Device);
    if (!x_dev.Valid() || !norm_dev.Valid()) return false;

    {
        Buffer stage = ctx.CreateBuffer(x_bytes, BufferKind::Upload);
        if (!stage.Valid()) return false;
        std::memcpy(stage.Mapped(), X, x_bytes);
        if (!ctx.CopyBuffer(x_dev, stage, x_bytes)) return false;

        Buffer norm_stage = ctx.CreateBuffer(norm_bytes, BufferKind::Upload);
        if (!norm_stage.Valid()) return false;
        if (needs_norms) {
            const std::vector<float> norms = RowNorms(X, m, n);
            std::memcpy(norm_stage.Mapped(), norms.data(), norm_bytes);
        } else {
            std::memset(norm_stage.Mapped(), 0, static_cast<size_t>(norm_bytes));
        }
        if (!ctx.CopyBuffer(norm_dev, norm_stage, norm_bytes)) return false;
    }
    return true;
}

// K1 against buffers that already live on the device.  Shared by the public
// core-distance entry point and the MST path, which keeps X and core[] resident
// between the two kernels instead of round-tripping them.
bool RunCoreKernel(Context &ctx, const TileShape &tiles, uint32_t k_cap, uint32_t metric_id,
                   bool expanded, bool coopmat, size_t m, size_t n, int min_samples, Buffer &x_dev,
                   Buffer &norm_dev, Buffer &core_dev) {
    const PipelineKey key{coopmat ? kShaderKnnTileCoopmat : kShaderKnnTile,
                          tiles.m,
                          tiles.n,
                          tiles.k,
                          k_cap,
                          metric_id,
                          (expanded && !coopmat) ? 1u : 0u};
    Pipeline *pipeline = GetPipeline(ctx, key);
    if (!pipeline) return false;

    ctx.BindBuffers(*pipeline, {&x_dev, &norm_dev, &core_dev});

    KnnParams params{};
    params.m = static_cast<uint32_t>(m);
    params.n = static_cast<uint32_t>(n);
    params.k = static_cast<uint32_t>(min_samples);

    const uint32_t total_blocks = static_cast<uint32_t>((m + tiles.m - 1) / tiles.m);
    // Each row block sweeps every column, so its cost is fixed: 2 * TILE_M * m * n.
    const double per_block_flops = 2.0 * tiles.m * static_cast<double>(m) * static_cast<double>(n);
    uint32_t blocks_per_dispatch =
        static_cast<uint32_t>(std::max(1.0, kFlopsPerDispatch / std::max(per_block_flops, 1.0)));
    blocks_per_dispatch = std::min(blocks_per_dispatch, total_blocks);
    blocks_per_dispatch = static_cast<uint32_t>(
        std::min<uint64_t>(blocks_per_dispatch, ctx.Info().max_workgroup_count_x));

    for (uint32_t first = 0; first < total_blocks; first += blocks_per_dispatch) {
        params.row_block0 = first;
        const uint32_t count = std::min(blocks_per_dispatch, total_blocks - first);
        if (!ctx.Dispatch(*pipeline, &params, sizeof(params), count, 1, 1)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
//  K2 — dense Borůvka (§3.3, §3.4a)
// ---------------------------------------------------------------------------

// Union-find with path halving, single-threaded and therefore deterministic.
// The per-round fold, de-duplication and union stay on the host: they are
// O(m α(m)) against the round's O(m²n/2) scan — the same argument that keeps
// steps 3-6 on the CPU (§2.2, §5.1a) — and the host is where the full 96-bit
// undirected edge key fits without packing.
struct HostUnionFind {
    std::vector<uint32_t> parent;
    explicit HostUnionFind(size_t m) : parent(m) {
        std::iota(parent.begin(), parent.end(), 0u);
    }
    uint32_t Find(uint32_t v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    }
    bool Unite(uint32_t a, uint32_t b) {
        a = Find(a);
        b = Find(b);
        if (a == b) return false;
        // Lower root wins, so a component's id is stable under processing order.
        if (a < b) parent[b] = a;
        else parent[a] = b;
        return true;
    }
};

// §3.4b's restart hooks, built in even though nothing uses them yet: the solver
// takes the component structure as state, is bounded, and terminates on steady
// state.  A future sparse variant (§3.4b) can stop it, add edges, and resume —
// the shape RAFT's MST_solver exposes with initialize_colors / iterations.
struct BoruvkaRestart {
    // In: component id per vertex, canonical (empty = every vertex its own).
    // Out: the final components — one id for a spanning tree, several for the
    // forest a disconnected input yields.
    std::vector<uint32_t> colors;
    int max_rounds = 64; // a bound, not a target; ⌈log₂ m⌉ is the theoretical worst
    int rounds_used = 0;
};

// The candidate a component put forward this round, carried with its full
// undirected key.  The GPU's packed per-vertex argmin orders (weight, partner)
// — which for a FIXED vertex i is exactly the undirected order (weight,
// min(i,j), max(i,j)) restricted to i's edges — but ACROSS a component's
// vertices the packed keys are direction-dependent, so the component-level
// minimum must be re-compared here under the one global order.  Without this,
// equal-weight picks could form a >2-cycle across three components and an
// arbitrary edge of it would be dropped; under one global total order a cycle
// of picks collapses to the mutual pair, every duplicate is the identical
// undirected edge, and the result is the unique total-order MST — the same
// tree PrimMST now builds.
struct ComponentPick {
    uint32_t wbits = 0;
    uint32_t lo = 0, hi = 0; // min(i,j), max(i,j) — the tie-break
    uint32_t i = 0, j = 0;   // as discovered, for the emitted Edge
    bool valid = false;
};

constexpr uint64_t kBestSentinel = ~0ull;

bool RunBoruvka(Context &ctx, const TileShape &tiles, uint32_t metric_id, bool expanded,
                bool coopmat, size_t m, size_t n, float alpha, Buffer &x_dev, Buffer &norm_dev,
                Buffer &core_dev, BoruvkaRestart &restart, std::vector<Edge> &edges) {
    const PipelineKey key{coopmat ? kShaderBoruvkaMinEdgeCoopmat : kShaderBoruvkaMinEdge,
                          tiles.m,
                          tiles.n,
                          tiles.k,
                          0,
                          metric_id,
                          (expanded && !coopmat) ? 1u : 0u};
    Pipeline *pipeline = GetPipeline(ctx, key);
    if (!pipeline) return false;

    const uint64_t color_bytes = m * sizeof(uint32_t);
    const uint64_t best_bytes = m * sizeof(uint64_t);
    Buffer color_dev = ctx.CreateBuffer(color_bytes, BufferKind::Device);
    Buffer best_dev = ctx.CreateBuffer(best_bytes, BufferKind::Device);
    // Persistent staging: one upload and one readback per round.
    Buffer color_stage = ctx.CreateBuffer(color_bytes, BufferKind::Upload);
    Buffer best_read = ctx.CreateBuffer(best_bytes, BufferKind::Download);
    if (!color_dev.Valid() || !best_dev.Valid() || !color_stage.Valid() || !best_read.Valid()) {
        return false;
    }

    ctx.BindBuffers(*pipeline, {&x_dev, &norm_dev, &core_dev, &color_dev, &best_dev});

    HostUnionFind uf(m);
    if (restart.colors.empty()) {
        restart.colors.resize(m);
        std::iota(restart.colors.begin(), restart.colors.end(), 0u);
    } else {
        if (restart.colors.size() != m) return false;
        for (size_t v = 0; v < m; ++v) {
            if (restart.colors[v] >= m) return false;
            uf.Unite(static_cast<uint32_t>(v), restart.colors[v]);
        }
        for (size_t v = 0; v < m; ++v) restart.colors[v] = uf.Find(static_cast<uint32_t>(v));
    }
    std::vector<uint32_t> &colors = restart.colors;

    const uint32_t total_blocks = static_cast<uint32_t>((m + tiles.m - 1) / tiles.m);
    std::vector<uint64_t> best(m);
    std::vector<ComponentPick> picks(m);

    BoruvkaParams params{};
    params.m = static_cast<uint32_t>(m);
    params.n = static_cast<uint32_t>(n);
    params.alpha = alpha;

    edges.reserve(m - 1);
    for (int round = 0; round < restart.max_rounds && edges.size() < m - 1; ++round) {
        std::memcpy(color_stage.Mapped(), colors.data(), color_bytes);
        if (!ctx.CopyBuffer(color_dev, color_stage, color_bytes)) return false;
        if (!ctx.FillBuffer(best_dev, 0xFFFFFFFFu)) return false;

        // The upper-triangle scan, split by the same FLOP budget as K1 (§8,
        // watchdog).  Row block r covers column blocks [r, total), so its cost
        // shrinks as r grows and the chunking is greedy rather than fixed.
        const double per_tile_flops =
            2.0 * tiles.m * tiles.n * static_cast<double>(n);
        uint32_t first = 0;
        while (first < total_blocks) {
            uint32_t count = 0;
            double flops = 0.0;
            while (first + count < total_blocks &&
                   (count == 0 || flops < kFlopsPerDispatch)) {
                flops += per_tile_flops * (total_blocks - (first + count));
                ++count;
            }
            count = static_cast<uint32_t>(
                std::min<uint64_t>(count, ctx.Info().max_workgroup_count_x));
            params.row_block0 = first;
            // groups_y spans [first, total): every column block any row in the
            // chunk needs; the shader discards the sub-diagonal corner.
            if (!ctx.Dispatch(*pipeline, &params, sizeof(params), count,
                              total_blocks - first, 1)) {
                return false;
            }
            first += count;
        }

        if (!ctx.CopyBuffer(best_read, best_dev, best_bytes)) return false;
        std::memcpy(best.data(), best_read.Mapped(), best_bytes);

        // Pass B, on the host: fold the per-vertex minima into one pick per
        // component under the global undirected order (see ComponentPick).
        for (size_t c = 0; c < m; ++c) picks[c].valid = false;
        bool any = false;
        for (size_t i = 0; i < m; ++i) {
            const uint64_t packed = best[i];
            if (packed == kBestSentinel) continue;
            const uint32_t wbits = static_cast<uint32_t>(packed >> 32);
            const uint32_t j = static_cast<uint32_t>(packed);
            if (j >= m || colors[j] == colors[i]) return false; // GPU malfunction
            const uint32_t lo = std::min(static_cast<uint32_t>(i), j);
            const uint32_t hi = std::max(static_cast<uint32_t>(i), j);
            ComponentPick &pick = picks[colors[i]];
            if (!pick.valid || wbits < pick.wbits ||
                (wbits == pick.wbits && (lo < pick.lo || (lo == pick.lo && hi < pick.hi)))) {
                pick.wbits = wbits;
                pick.lo = lo;
                pick.hi = hi;
                pick.i = static_cast<uint32_t>(i);
                pick.j = j;
                pick.valid = true;
            }
            any = true;
        }
        if (!any) break; // steady state: no component has an outgoing edge (§3.4b)

        // Union and emit, ascending component id for determinism.  Under the
        // global order the only duplicate pick is the mutual pair choosing the
        // one identical edge (2.13), and the union-find absorbs exactly it.
        size_t emitted = 0;
        for (size_t c = 0; c < m; ++c) {
            const ComponentPick &pick = picks[c];
            if (!pick.valid) continue;
            if (!uf.Unite(pick.i, pick.j)) continue;
            float w;
            std::memcpy(&w, &pick.wbits, sizeof(w));
            edges.push_back({static_cast<int>(pick.i), static_cast<int>(pick.j), w});
            ++emitted;
        }
        restart.rounds_used = round + 1;
        if (TraceEnabled()) {
            std::fprintf(stderr, "hdbscan vulkan: boruvka round %d: +%zu edges, %zu total\n",
                         restart.rounds_used, emitted, edges.size());
        }
        if (emitted == 0) break; // unreachable while picks exist, but never loop on it

        for (size_t v = 0; v < m; ++v) colors[v] = uf.Find(static_cast<uint32_t>(v));
    }
    return true;
}

// ---------------------------------------------------------------------------
//  K3 — medoids (§3.8)
// ---------------------------------------------------------------------------

// The cluster-contiguous layout medoid_sum.comp reads, built from the caller's
// labels.  Clusters come out in ascending label order and their members in
// ascending caller row index, which is what makes the shader's summation order
// the CPU's (see the shader header).
//
// Singletons never reach the GPU: their medoid is themselves, which is also
// ComputeMedoids' own special case, and a one-member cluster contributes a
// whole idle tile otherwise.
struct MedoidLayout {
    std::vector<uint32_t> order;  // p entries; kernel row t is caller row order[t]
    std::vector<uint32_t> bounds; // 2p entries; [begin, end) of t's cluster
    std::vector<uint32_t> starts; // one per multi-member cluster, into order[]
    std::vector<uint32_t> ends;
    std::vector<uint32_t> singletons; // caller rows that are their own medoid
    size_t pair_work = 0;             // Σ sizeᶜ² over the clusters below
    size_t Rows() const { return order.size(); }
};

MedoidLayout BuildMedoidLayout(size_t m, const int64_t *labels) {
    // Ordered rather than hashed: ComputeMedoids does not care which order it
    // visits clusters in, but the gathered layout is an input to a kernel, and
    // a layout that changed between two identical calls would make the fit
    // non-reproducible for no gain.
    std::map<int64_t, std::vector<uint32_t>> by_label;
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] >= 0) by_label[labels[i]].push_back(static_cast<uint32_t>(i));
    }

    MedoidLayout layout;
    for (const auto &kv : by_label) {
        if (kv.second.size() == 1) {
            layout.singletons.push_back(kv.second[0]);
            continue;
        }
        const uint32_t begin = static_cast<uint32_t>(layout.order.size());
        layout.order.insert(layout.order.end(), kv.second.begin(), kv.second.end());
        const uint32_t end = static_cast<uint32_t>(layout.order.size());
        layout.starts.push_back(begin);
        layout.ends.push_back(end);
        layout.pair_work += kv.second.size() * kv.second.size();
    }
    layout.bounds.resize(2 * layout.order.size());
    for (size_t c = 0; c < layout.starts.size(); ++c) {
        for (uint32_t t = layout.starts[c]; t < layout.ends[c]; ++t) {
            layout.bounds[2 * t] = layout.starts[c];
            layout.bounds[2 * t + 1] = layout.ends[c];
        }
    }
    return layout;
}

// Gathers the layout's rows straight into the staging buffer, so the only copy
// of the permuted X anywhere is the one being uploaded.  At the real workload
// that is 82 MB of clustered rows against the caller's 313 MB, which is also
// why the storage-buffer gate below is on p rather than m.
bool UploadGathered(Context &ctx, const float *X, size_t n, const std::vector<uint32_t> &order,
                    bool needs_norms, Buffer &x_dev, Buffer &norm_dev) {
    const size_t p = order.size();
    const uint64_t x_bytes = static_cast<uint64_t>(p) * n * sizeof(float);
    const uint64_t norm_bytes = needs_norms ? p * sizeof(float) : sizeof(float);
    const size_t row_bytes = n * sizeof(float);

    x_dev = ctx.CreateBuffer(x_bytes, BufferKind::Device);
    norm_dev = ctx.CreateBuffer(norm_bytes, BufferKind::Device);
    if (!x_dev.Valid() || !norm_dev.Valid()) return false;

    {
        Buffer stage = ctx.CreateBuffer(x_bytes, BufferKind::Upload);
        if (!stage.Valid()) return false;
        char *dst = static_cast<char *>(stage.Mapped());
        for (size_t t = 0; t < p; ++t) {
            std::memcpy(dst + t * row_bytes, X + static_cast<size_t>(order[t]) * n, row_bytes);
        }
        if (!ctx.CopyBuffer(x_dev, stage, x_bytes)) return false;

        Buffer norm_stage = ctx.CreateBuffer(norm_bytes, BufferKind::Upload);
        if (!norm_stage.Valid()) return false;
        if (needs_norms) {
            // NormL2's plain linear sum (distance.cpp:682), over the gathered
            // rows, so cosine agrees with the CPU's on the same reduction order.
            std::vector<float> norms(p);
            for (size_t t = 0; t < p; ++t) {
                const float *row = X + static_cast<size_t>(order[t]) * n;
                float acc = 0.0f;
                for (size_t j = 0; j < n; ++j) acc += row[j] * row[j];
                norms[t] = acc;
            }
            std::memcpy(norm_stage.Mapped(), norms.data(), norm_bytes);
        } else {
            std::memset(norm_stage.Mapped(), 0, static_cast<size_t>(norm_bytes));
        }
        if (!ctx.CopyBuffer(norm_dev, norm_stage, norm_bytes)) return false;
    }
    return true;
}

// The column range a row block sweeps: from the start of its first row's
// cluster, rounded down to a tile boundary, to the end of its last row's.  The
// shader derives the same two numbers from `bounds`; the host needs them to
// size the dispatch chunks, since blocks differ in cost by orders of magnitude
// when clusters do.
void MedoidBlockSpan(const std::vector<uint32_t> &bounds, size_t p, const TileShape &tiles,
                     uint32_t block, uint32_t &first, uint32_t &last_excl) {
    const size_t row0 = static_cast<size_t>(block) * tiles.m;
    const size_t last_row = std::min(row0 + tiles.m, p) - 1;
    const uint32_t col_lo = bounds[2 * row0];
    last_excl = bounds[2 * last_row + 1];
    first = (col_lo / tiles.n) * tiles.n;
}

bool RunMedoidKernel(Context &ctx, const TileShape &tiles, uint32_t metric_id, bool expanded,
                     size_t p, size_t n, const std::vector<uint32_t> &bounds, Buffer &x_dev,
                     Buffer &norm_dev, Buffer &bounds_dev, Buffer &sum_dev) {
    const PipelineKey key{kShaderMedoidSum, tiles.m, tiles.n, tiles.k, 0, metric_id,
                          expanded ? 1u : 0u};
    Pipeline *pipeline = GetPipeline(ctx, key);
    if (!pipeline) return false;

    ctx.BindBuffers(*pipeline, {&x_dev, &norm_dev, &bounds_dev, &sum_dev});

    MedoidParams params{};
    params.p = static_cast<uint32_t>(p);
    params.n = static_cast<uint32_t>(n);

    const uint32_t total_blocks = static_cast<uint32_t>((p + tiles.m - 1) / tiles.m);
    // §8's watchdog split, greedy over the blocks' real spans: one cluster of
    // 30 000 and one of 4 are both ordinary here, so a fixed blocks-per-dispatch
    // would be either useless or unsafe.
    uint32_t first = 0;
    while (first < total_blocks) {
        uint32_t count = 0;
        double flops = 0.0;
        while (first + count < total_blocks && (count == 0 || flops < kFlopsPerDispatch)) {
            uint32_t lo = 0, hi = 0;
            MedoidBlockSpan(bounds, p, tiles, first + count, lo, hi);
            flops += 2.0 * tiles.m * static_cast<double>(hi - lo) * static_cast<double>(n);
            ++count;
        }
        count = static_cast<uint32_t>(std::min<uint64_t>(count, ctx.Info().max_workgroup_count_x));
        params.row_block0 = first;
        if (!ctx.Dispatch(*pipeline, &params, sizeof(params), count, 1, 1)) return false;
        first += count;
    }
    return true;
}

} // namespace

bool Available() {
    // A pending device change is answered by enumeration rather than by
    // rebuilding: the caller is outside the fit lock (ResolveVulkan asks this
    // before a fit starts), and tearing a device down there could pull it from
    // under a fit running on another thread.  The rebuild happens in
    // EnsureDevice; what matters here is only whether the *new* selector has
    // something to point at.
    if (DeviceSelectorPending()) {
        std::string error;
        for (const DeviceListEntry &entry : EnumerateDevices(error)) {
            if (entry.selected) return true;
        }
        return false;
    }
    return Acquire() != nullptr;
}

uint32_t ActualSubgroupSize() {
    // Not a function-local static: Phase 4 can swap the device under a running
    // process (SET hdbscan_vulkan_device), and a width cached from the previous
    // device would then be reported for the new one.  ReleaseResources() clears
    // it, which is the same place the pipelines built for that device go.
    std::lock_guard<std::mutex> lock(g_subgroup_mutex);
    if (g_subgroup_probed) return g_subgroup_size;
    g_subgroup_probed = true;
    g_subgroup_size = [ ]() -> uint32_t {
        Context *ctx = Acquire();
        if (!ctx) return 0;
        // 64 invocations so gl_NumSubgroups is meaningful at every width this
        // machine can produce (4 on lavapipe through 64 on RADV).
        const uint32_t wg = 64;
        Pipeline pipeline = ctx->CreatePipeline(kSubgroupProbeSpv,
                                                sizeof(kSubgroupProbeSpv) / sizeof(uint32_t),
                                                /*binding_count=*/1, /*push_constant_bytes=*/0,
                                                {{kSpecWorkgroup, wg}});
        if (!pipeline.Valid()) return 0;
        Buffer out = ctx->CreateBuffer(2 * sizeof(uint32_t), BufferKind::Device);
        Buffer readback = ctx->CreateBuffer(2 * sizeof(uint32_t), BufferKind::Download);
        if (!out.Valid() || !readback.Valid()) return 0;
        ctx->BindBuffers(pipeline, {&out});
        if (!ctx->Dispatch(pipeline, nullptr, 0, 1, 1, 1)) return 0;
        if (!ctx->CopyBuffer(readback, out, 2 * sizeof(uint32_t))) return 0;
        uint32_t result[2] = {0, 0};
        std::memcpy(result, readback.Mapped(), sizeof(result));
        return result[0];
    }();
    return g_subgroup_size;
}

namespace {

// Requires g_fit_mutex. Destroy pipelines while their borrowed context is
// alive and exclude standalone subgroup probes until shutdown is complete.
void ReleaseResourcesLocked() {
    g_pipelines.clear();
    std::lock_guard<std::mutex> lock(g_subgroup_mutex);
    g_subgroup_probed = false;
    g_subgroup_size = 0;
    Shutdown();
}

// The context a fit should run on, rebuilding it first if `SET
// hdbscan_vulkan_device` has named a different one since it was created.
//
// Callers must hold g_fit_mutex: the rebuild destroys a VkDevice and every
// pipeline cached against it, which is safe exactly when no fit is in flight.
// That is also why SetDeviceSelector() only records the request -- the switch
// has to happen here, between fits, and not where the SET is executed.
Context *EnsureDevice() {
    if (DeviceSelectorPending()) ReleaseResourcesLocked();
    return Acquire();
}

} // namespace

void ReleaseResources() {
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    ReleaseResourcesLocked();
}

bool CoopmatAvailable() {
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    Context *ctx = EnsureDevice();
    return ctx != nullptr && CoopmatUsable(*ctx);
}

std::string DeviceDescription() {
    // Describes the device the *next fit* will use, so it applies a pending
    // selector change first -- under the fit lock, because that means tearing
    // the current device down.  Without this, hdbscan_gpu_info() would keep
    // reporting the previous device after a SET until something else fitted.
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    Context *ctx = EnsureDevice();
    if (!ctx) {
        const std::string &err = Context::LastError();
        return err.empty() ? "no Vulkan device" : ("no Vulkan device: " + err);
    }
    const DeviceInfo &info = ctx->Info();
    // The width shown is the *measured* one -- what a compute shader on this
    // device actually ran at -- because that is the number §7.5 is about.  The
    // driver's advertised width is shown only when it disagrees, which is the
    // interesting case and the one a capability check would get wrong.
    const uint32_t actual = ActualSubgroupSize();
    std::string subgroup;
    if (actual == 0) {
        subgroup = std::to_string(info.subgroup_size) + " (reported; probe failed)";
    } else if (actual != info.subgroup_size) {
        subgroup = std::to_string(actual) + " (driver reports " +
                   std::to_string(info.subgroup_size) + ")";
    } else {
        subgroup = std::to_string(actual);
    }
    return info.name + " (" + info.driver + ", subgroup " + subgroup + ", shared " +
           std::to_string(info.max_shared_memory) + "B)";
}

bool CoreDistsSupported(size_t m, size_t n, int min_samples, const std::string &metric) {
    Context *ctx = Acquire();
    if (!ctx) return false;
    if (m < 2 || n == 0) return false;
    if (min_samples < 1) return false;
    // ComputeCoreDists has a separate branch for "fewer neighbours than k" that
    // returns the farthest finite distance instead of the k-th (cpu_hdbscan.cpp:111).
    // Rather than reproduce it in GLSL for a case that only arises on inputs far
    // below any sensible size gate, leave those to the CPU.
    if (static_cast<size_t>(min_samples) >= m) return false;
    if (static_cast<uint32_t>(min_samples) > kMaxK) return false;

    try {
        (void)ParseMetric(metric);
    } catch (...) {
        return false;
    }

    const DeviceInfo &info = ctx->Info();
    TileShape tiles{};
    if (!PickKnnTiles(info, RoundK(min_samples), tiles)) return false;

    // X has to be one storage-buffer binding.  lavapipe caps that at 128 MB
    // (§5.1b), which is the whole reason a full-size fit cannot run there.
    const uint64_t bytes = static_cast<uint64_t>(m) * n * sizeof(float);
    if (bytes > info.max_storage_buffer_range) return false;
    return true;
}

bool ComputeCoreDistsGpu(const float *X, size_t m, size_t n, int min_samples,
                         const std::string &metric, float *core) {
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    Context *ctx = EnsureDevice();
    if (!ctx) return false;
    if (!CoreDistsSupported(m, n, min_samples, metric)) return false;

    const uint32_t k_cap = RoundK(min_samples);
    const uint32_t metric_id = static_cast<uint32_t>(ParseMetric(metric));
    const bool coopmat = WantCoopmat() && CoopmatUsable(*ctx) && metric_id != 3; // l1: 2.5
    const bool expanded = WantExpanded();

    TileShape tiles{kCmTile, kCmTile, 16};
    if (!coopmat && !PickKnnTiles(ctx->Info(), k_cap, tiles)) return false;

    const bool needs_norms = (metric_id == 2) || expanded || coopmat;
    const uint64_t core_bytes = static_cast<uint64_t>(m) * sizeof(float);

    Buffer x_dev, norm_dev;
    if (!UploadInputs(*ctx, X, m, n, needs_norms, x_dev, norm_dev)) return false;
    Buffer core_dev = ctx->CreateBuffer(core_bytes, BufferKind::Device);
    if (!core_dev.Valid()) return false;

    if (!RunCoreKernel(*ctx, tiles, k_cap, metric_id, expanded, coopmat, m, n, min_samples, x_dev,
                       norm_dev, core_dev)) {
        return false;
    }

    Buffer readback = ctx->CreateBuffer(core_bytes, BufferKind::Download);
    if (!readback.Valid()) return false;
    if (!ctx->CopyBuffer(readback, core_dev, core_bytes)) return false;
    std::memcpy(core, readback.Mapped(), core_bytes);
    return true;
}

bool MstSupported(size_t m, size_t n, int min_samples, const std::string &metric, double alpha) {
    Context *ctx = Acquire();
    if (!ctx) return false;
    const DeviceInfo &info = ctx->Info();
    // §3.3's packed argmin needs 64-bit integers in shaders and 64-bit buffer
    // atomics; 2.4 guarantees the atomics on any 1.2 device, shaderInt64 is
    // merely universal in practice.  Measured present on all three local
    // devices (§5.1b).
    if (!info.has_shader_int64 || !info.has_buffer_int64_atomics) return false;
    // alpha divides the raw distance (see PrimMST); ClusterRun guards this
    // upstream, but a refusal beats a division by zero if a new caller forgets.
    if (!(alpha > 0.0)) return false;
    if (!CoreDistsSupported(m, n, min_samples, metric)) return false;
    TileShape tiles{};
    return PickBoruvkaTiles(info, tiles);
}

bool ComputeMstGpu(const float *X, size_t m, size_t n, int min_samples,
                   const std::string &metric, double alpha, std::vector<Edge> &mst) {
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    Context *ctx = EnsureDevice();
    if (!ctx) return false;
    if (!MstSupported(m, n, min_samples, metric, alpha)) return false;

    const uint32_t k_cap = RoundK(min_samples);
    const uint32_t metric_id = static_cast<uint32_t>(ParseMetric(metric));
    const bool coopmat = WantCoopmat() && CoopmatUsable(*ctx) && metric_id != 3; // l1: 2.5
    const bool expanded = WantExpanded();

    TileShape knn_tiles{kCmTile, kCmTile, 16}, boruvka_tiles{kCmTile, kCmTile, 16};
    if (!coopmat) {
        if (!PickKnnTiles(ctx->Info(), k_cap, knn_tiles)) return false;
        if (!PickBoruvkaTiles(ctx->Info(), boruvka_tiles)) return false;
    }
    if (TraceEnabled()) {
        std::fprintf(stderr, "hdbscan vulkan: distances via %s\n",
                     coopmat ? "coopmat fp16 (§7.7 experiment arm)" : "fp32");
    }

    const bool needs_norms = (metric_id == 2) || expanded || coopmat;

    Buffer x_dev, norm_dev;
    if (!UploadInputs(*ctx, X, m, n, needs_norms, x_dev, norm_dev)) return false;
    Buffer core_dev = ctx->CreateBuffer(static_cast<uint64_t>(m) * sizeof(float),
                                        BufferKind::Device);
    if (!core_dev.Valid()) return false;

    // K1, with core[] staying resident: K2 reads it m²/2 times, and the exact
    // ties mutual reachability lives on hold only if K2 compares against the
    // very bits K1 computed.
    if (!RunCoreKernel(*ctx, knn_tiles, k_cap, metric_id, expanded, coopmat, m, n, min_samples,
                       x_dev, norm_dev, core_dev)) {
        return false;
    }

    BoruvkaRestart restart;
    std::vector<Edge> edges;
    if (!RunBoruvka(*ctx, boruvka_tiles, metric_id, expanded, coopmat, m, n,
                    static_cast<float>(alpha), x_dev, norm_dev, core_dev, restart, edges)) {
        return false;
    }
    mst = std::move(edges);
    return true;
}

bool MedoidsSupported(size_t p, size_t n, size_t pair_work, const std::string &metric) {
    Context *ctx = Acquire();
    if (!ctx) return false;
    if (p < 2 || n == 0) return false;
    if (pair_work < kMedoidMinMeanClusterSize * p && !ForceMedoids()) return false;

    try {
        (void)ParseMetric(metric);
    } catch (...) {
        return false;
    }

    const DeviceInfo &info = ctx->Info();
    TileShape tiles{};
    if (!PickMedoidTiles(info, tiles)) return false;

    // The gathered X has to be one storage-buffer binding, exactly as in
    // CoreDistsSupported -- but over p, not m, so a noise-heavy collection can
    // run its medoids on a device that refused its MST.
    const uint64_t bytes = static_cast<uint64_t>(p) * n * sizeof(float);
    if (bytes > info.max_storage_buffer_range) return false;
    return true;
}

bool ComputeMedoidsGpu(const float *X, size_t m, size_t n, const int64_t *labels,
                       const std::string &metric, char *is_medoid) {
    std::lock_guard<std::mutex> fit_lock(g_fit_mutex);
    Context *ctx = EnsureDevice();
    if (!ctx) return false;

    const MedoidLayout layout = BuildMedoidLayout(m, labels);
    const size_t p = layout.Rows();
    // Nothing tiled to do: every cluster is a singleton, or there are none.
    // Refused rather than answered on the host, so that a true return always
    // means the kernel ran -- what the harness and §7's gates assert.
    if (p == 0) return false;
    if (!MedoidsSupported(p, n, layout.pair_work, metric)) return false;

    if (TraceEnabled()) {
        std::fprintf(stderr,
                     "hdbscan vulkan: medoids over %zu clusters, %zu rows (%zu singletons "
                     "on the host), %zu pairs\n",
                     layout.starts.size(), p, layout.singletons.size(), layout.pair_work);
    }

    const uint32_t metric_id = static_cast<uint32_t>(ParseMetric(metric));
    const bool expanded = WantExpanded();
    // No coopmat arm: §5.4 measured that fp16 inputs recluster real points for
    // 2x, and this kernel is not where a fit spends its time.
    TileShape tiles{};
    if (!PickMedoidTiles(ctx->Info(), tiles)) return false;

    const bool needs_norms = (metric_id == 2) || expanded;
    Buffer x_dev, norm_dev;
    if (!UploadGathered(*ctx, X, n, layout.order, needs_norms, x_dev, norm_dev)) return false;

    const uint64_t bounds_bytes = static_cast<uint64_t>(p) * 2 * sizeof(uint32_t);
    const uint64_t sum_bytes = static_cast<uint64_t>(p) * sizeof(float);
    Buffer bounds_dev = ctx->CreateBuffer(bounds_bytes, BufferKind::Device);
    Buffer sum_dev = ctx->CreateBuffer(sum_bytes, BufferKind::Device);
    if (!bounds_dev.Valid() || !sum_dev.Valid()) return false;
    {
        Buffer stage = ctx->CreateBuffer(bounds_bytes, BufferKind::Upload);
        if (!stage.Valid()) return false;
        std::memcpy(stage.Mapped(), layout.bounds.data(), bounds_bytes);
        if (!ctx->CopyBuffer(bounds_dev, stage, bounds_bytes)) return false;
    }

    if (!RunMedoidKernel(*ctx, tiles, metric_id, expanded, p, n, layout.bounds, x_dev, norm_dev,
                         bounds_dev, sum_dev)) {
        return false;
    }

    Buffer readback = ctx->CreateBuffer(sum_bytes, BufferKind::Download);
    if (!readback.Valid()) return false;
    if (!ctx->CopyBuffer(readback, sum_dev, sum_bytes)) return false;
    std::vector<float> sums(p);
    std::memcpy(sums.data(), readback.Mapped(), sum_bytes);

    // The argmin, O(p) and therefore the host's -- the same disproportion that
    // keeps steps 3-6 there.  ComputeMedoids' tie rule exactly: strictly less
    // than, walking members in ascending caller row index from a sentinel of
    // FLT_MAX, so ties and NaNs both keep the cluster's first member.
    std::memset(is_medoid, 0, m * sizeof(char));
    for (uint32_t row : layout.singletons) is_medoid[row] = 1;
    for (size_t c = 0; c < layout.starts.size(); ++c) {
        uint32_t best_t = layout.starts[c];
        float best = std::numeric_limits<float>::max();
        for (uint32_t t = layout.starts[c]; t < layout.ends[c]; ++t) {
            if (sums[t] < best) {
                best = sums[t];
                best_t = t;
            }
        }
        is_medoid[layout.order[best_t]] = 1;
    }
    return true;
}

bool Forced() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_VULKAN");
    return env && env[0] == '1';
}

bool AutoEligible() {
    // Enumeration is cheap but not free -- it creates an instance when no
    // context is live -- and `auto` asks this on every fit, including the ones
    // that then run on the CPU in 5 ms.  Cached against the selector, which is
    // the only input that changes within a process.
    static std::mutex cache_mutex;
    static bool cached = false;
    static std::string cached_selector;
    static bool cached_answer = false;

    const std::string selector = DeviceSelector();
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (cached && cached_selector == selector) return cached_answer;

    std::string error;
    const std::vector<DeviceListEntry> devices = EnumerateDevices(error);
    bool answer = false;
    for (const DeviceListEntry &d : devices) {
        if (!d.selected) continue;
        // Naming a device is asking for it, whatever class it is -- that is how
        // lavapipe stays reachable in CI and how someone with a fast integrated
        // GPU opts in.  Unasked, only a discrete GPU is a safe default (§5.6a).
        answer = !selector.empty() || d.info.discrete;
        break;
    }

    cached = true;
    cached_selector = selector;
    cached_answer = answer;
    return answer;
}

void SelectDevice(const std::string &selector) { SetDeviceSelector(selector); }

} // namespace vk
} // namespace duckdb_hdbscan
