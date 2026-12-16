// cpu_hdbscan.cpp
// Self-contained CPU HDBSCAN* implementation (Campello et al. 2013,
// McInnes & Healy 2017).  C++17, MSVC-compatible, no POSIX, no VLAs.
#include "cpu_hdbscan.hpp"
#include "distance.hpp"
#include "parallel.hpp"

#ifdef HDBSCAN_HAVE_VULKAN
#include "vulkan/vk_hdbscan.hpp"
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace duckdb_hdbscan {

// ============================================================
//  Internal helpers
// ============================================================

// Union-Find with path compression + union-by-rank.
// Used during MST construction and dendrogram labelling.
struct UnionFind {
    std::vector<int> parent;
    std::vector<int> rank_;
    std::vector<int> sz;

    explicit UnionFind(int n) : parent(n), rank_(n, 0), sz(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int Find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]]; // path halving
            x = parent[x];
        }
        return x;
    }

    // Returns new root, -1 if already in same component.
    int Union(int a, int b) {
        a = Find(a);
        b = Find(b);
        if (a == b) return -1;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent[b] = a;
        sz[a] += sz[b];
        if (rank_[a] == rank_[b]) ++rank_[a];
        return a;
    }

    int Size(int x) { return sz[Find(x)]; }
};

// A node in the condensed cluster tree.
struct CondensedNode {
    int parent_id;      // -1 for root
    float lambda_birth; // lambda at which this cluster was born
    float lambda_death; // lambda at which this cluster dies (splits/ends)
    int size;           // number of original points covered
    bool is_leaf;       // true if never split further
    // For EOM stability bookkeeping
    double stability;
    bool selected;
    // Members: all original point indices that fall into this cluster and
    // their individual lambda values (lambda_p = lambda at which they fell out
    // or the cluster's lambda_death if still a member when cluster ends).
    std::vector<int>   members;
    std::vector<float> member_lambdas;
};

// ============================================================
//  Step 1 – Core distances  O(m^2 * n)
// ============================================================
// Row i only reads X and only writes core[i], so this parallelises with no
// coordination at all.  Each chunk gets its own `dists` scratch — sharing one
// buffer is precisely what kept the original serial.  The result is
// bit-identical to the serial version at any thread count.
static std::vector<float> ComputeCoreDists(
        const float* X, size_t m, size_t n,
        int min_samples,
        DistFn dist,
        ThreadPool* pool) {

    // min_samples-th nearest neighbour (excluding self).
    // We need the (min_samples)-th smallest distance from each point
    // (1-indexed: 1st NN is closest, min_samples-th NN is the core dist).
    // We use a partial sort of the distance row.
    int k = min_samples; // number of neighbours required
    std::vector<float> core(m, 0.0f);

    auto compute_rows = [&](size_t begin, size_t end, size_t /*chunk*/) {
        std::vector<float> dists(m);
        for (size_t i = begin; i < end; ++i) {
            const float* row_i = X + i * n;
            // Compute distances from i to all others
            for (size_t j = 0; j < m; ++j) {
                dists[j] = (j == i) ? std::numeric_limits<float>::infinity()
                                     : dist(row_i, X + j * n, n);
            }
            // nth_element gives us the k-th smallest (0-indexed: k-1)
            int idx = k - 1; // 0-based index of the min_samples-th neighbour
            if (idx >= static_cast<int>(m) - 1) {
                // Not enough neighbours; use the farthest finite distance
                float mx = 0.0f;
                for (size_t j = 0; j < m; ++j) {
                    if (j != i && dists[j] > mx && std::isfinite(dists[j])) mx = dists[j];
                }
                core[i] = mx;
            } else {
                std::nth_element(dists.begin(), dists.begin() + idx, dists.end());
                core[i] = dists[idx];
            }
        }
    };

    if (pool) {
        pool->ParallelFor(m, compute_rows);
    } else {
        compute_rows(0, m, 0);
    }
    return core;
}

// ============================================================
//  Step 2 – MST via Prim on mutual reachability graph  O(m^2)
// ============================================================
// Prim's outer loop is inherently sequential, but each iteration's relax pass is
// O(m*n) and parallel over v.  The next root's argmin is fused into that same
// pass — a chunk knows the cheapest vertex it owns as soon as it has finished
// relaxing it — so the second O(m) sweep disappears.
//
// Tie-break: edges are compared by (weight, min(a,b), max(a,b)) — the same
// total order BuildDendrogram sorts by — rather than by weight alone.  Mutual
// reachability makes exact weight ties the norm, not the exception (see the 2.3
// note in BuildDendrogram), and under a total order in which every edge is
// distinct the minimum spanning tree is *unique*: any correct algorithm using
// this order returns the same edge set.  That is what lets the Vulkan backend's
// Borůvka (doc/vulkan_backend_plan.md §3.3, Phase 2a) be checked against Prim
// for exact edge-set equality (§7.4) instead of "equal up to tie-breaks" — §8's
// "expected once weights are compared as a total order on both sides".  Before
// this, ties were resolved by scan order (first relaxer kept, lowest index
// picked next), which no other algorithm can be made to reproduce.
//
// Determinism: each chunk finds its own order-minimum; merging them in
// ascending chunk order with the same strict comparison reproduces the serial
// scan exactly, and full edge keys are unique, so the MST does not depend on
// the thread count.
//
// alpha: the mutual reachability distance is
//     mrd(a,b) = max(core_a, core_b, d(a,b) / alpha)
// i.e. alpha divides the raw distance *inside* the max, leaving the core
// distances untouched — verified against the reference `hdbscan` package's
// mutual_reachability() at alpha in {0.5, 2, 3}.  Scaling the finished mrd
// instead (what this did until 2026-08-14) multiplies every edge weight by the
// same constant, which cannot change the MST, the condensed tree, the stability
// ordering or the probabilities; it only moves the birth distances that
// cluster_selection_epsilon is compared against.  Core distances are computed
// from raw distances and are deliberately not scaled here.
static std::vector<Edge> PrimMST(
        const float* X, size_t m, size_t n,
        const std::vector<float>& core,
        double alpha,
        DistFn dist,
        ThreadPool* pool) {

    // key[i] = cheapest edge connecting i to the current MST
    std::vector<float> key(m, std::numeric_limits<float>::infinity());
    std::vector<int>   mst_parent(m, -1);
    // char rather than vector<bool>: this is read on every thread in the hot
    // loop, and bit extraction there is pure overhead.
    std::vector<char>  in_mst(m, 0);

    key[0] = 0.0f;

    std::vector<Edge> mst;
    mst.reserve(m - 1);

    const size_t chunks = pool ? pool->Size() : 1;
    std::vector<float> chunk_best(chunks);
    std::vector<int>   chunk_arg(chunks);

    // The total order: is edge {a1,b1} at weight w1 before edge {a2,b2} at w2?
    // Weights first; the endpoint pair, direction-independently, breaks ties.
    // An MST never revisits an edge, so this never compares an edge to itself
    // and the order is strict.
    auto edge_before = [](float w1, int a1, int b1, float w2, int a2, int b2) {
        if (w1 != w2) return w1 < w2;
        const int lo1 = a1 < b1 ? a1 : b1;
        const int lo2 = a2 < b2 ? a2 : b2;
        if (lo1 != lo2) return lo1 < lo2;
        const int hi1 = a1 < b1 ? b1 : a1;
        const int hi2 = a2 < b2 ? b2 : a2;
        return hi1 < hi2;
    };

    int u = 0; // key[0] == 0, so the serial scan always picked 0 first
    for (size_t iter = 0; iter < m; ++iter) {
        in_mst[static_cast<size_t>(u)] = 1;
        if (mst_parent[static_cast<size_t>(u)] != -1) {
            mst.push_back({mst_parent[static_cast<size_t>(u)], u, key[static_cast<size_t>(u)]});
        }

        const float* row_u  = X + static_cast<size_t>(u) * n;
        const float  core_u = core[static_cast<size_t>(u)];

        // Relax neighbours, and pick this chunk's next candidate while we are here.
        auto relax = [&](size_t begin, size_t end, size_t chunk) {
            float best = std::numeric_limits<float>::infinity();
            int   arg  = -1;
            for (size_t v = begin; v < end; ++v) {
                if (in_mst[v]) continue;
                float d = dist(row_u, X + v * n, n);
                // alpha divides the *raw* distance, inside the max — it does not
                // scale the finished mutual reachability.  See the note above.
                if (alpha != 1.0) {
                    d = static_cast<float>(static_cast<double>(d) / alpha);
                }
                float w = std::max({core_u, core[v], d});
                // A weight tie goes to whichever edge the total order puts
                // first, not to the incumbent; key[v] < infinity implies v has
                // been relaxed before, so mst_parent[v] is a real vertex there.
                if (w < key[v] ||
                    (w == key[v] && edge_before(w, u, static_cast<int>(v),
                                                key[v], mst_parent[v], static_cast<int>(v)))) {
                    key[v] = w;
                    mst_parent[v] = u;
                }
                if (key[v] < best ||
                    (key[v] == best && arg != -1 &&
                     edge_before(key[v], mst_parent[v], static_cast<int>(v),
                                 best, mst_parent[static_cast<size_t>(arg)], arg))) {
                    best = key[v];
                    arg  = static_cast<int>(v);
                }
            }
            // ParallelFor invokes this for every chunk index, empty range or not,
            // so these slots are never stale from the previous iteration.
            chunk_best[chunk] = best;
            chunk_arg[chunk]  = arg;
        };

        if (pool) {
            pool->ParallelFor(m, relax);
        } else {
            relax(0, m, 0);
        }

        int   next = -1;
        float best = std::numeric_limits<float>::infinity();
        for (size_t c = 0; c < chunks; ++c) {
            if (chunk_arg[c] == -1) continue;
            if (next == -1 || chunk_best[c] < best ||
                (chunk_best[c] == best &&
                 edge_before(chunk_best[c], mst_parent[static_cast<size_t>(chunk_arg[c])],
                             chunk_arg[c], best, mst_parent[static_cast<size_t>(next)], next))) {
                best = chunk_best[c];
                next = chunk_arg[c];
            }
        }
        if (next == -1) break; // disconnected (shouldn't happen with complete graph)
        u = next;
    }
    return mst;
}

// ============================================================
//  Step 3 – Single-linkage dendrogram via sorted MST + union-find
// ============================================================
// Dendrogram representation:
//   nodes 0..m-1  : leaves (original points)
//   nodes m..2m-2 : merge events
// For merge event node k (k >= m):
//   merge_children[k-m]  = {left, right}
//   merge_lambda[k-m]    = 1/weight  (= infinity if weight==0)
//   merge_size[k-m]      = combined subtree size

struct DendrogramNode {
    int left, right;
    float lambda; // 1/distance of the merge
    int size;
};

static std::vector<DendrogramNode> BuildDendrogram(
        std::vector<Edge>& mst, size_t m) {

    // A total order, not just an ordering by weight.
    //
    // Mutual reachability produces exact ties by construction, and in bulk:
    // max(core_a, core_b, d) returns a *core distance* rather than the raw
    // distance for ~96% of MST edges, and every neighbour of a point x that is
    // nearer than core[x] takes the value core[x] exactly.  Measured over 40
    // random datasets: ~9% of MST edges share a weight with another edge, and 38
    // of the 40 contain at least one tie.
    //
    // Ordering on weight alone therefore leaves the dendrogram -- and through it
    // whether CondenseTree sees both children reach min_cluster_size, i.e. the
    // cluster granularity -- decided by whatever std::sort does with equal
    // elements.  That is unspecified and not stable, so a libstdc++ or compiler
    // change could silently re-cluster a large fraction of inputs.
    //
    // Breaking ties on the endpoints makes the result a function of the MST
    // alone.  min/max rather than src/dst so the order does not depend on which
    // direction PrimMST happened to emit an edge in.  An MST has no repeated
    // edge, so (weight, min, max) is a strict total order.
    //
    // Different implementations may choose a different tie order.
    // Ordering the endpoints makes this implementation reproducible.
    std::sort(mst.begin(), mst.end(),
              [](const Edge& a, const Edge& b) {
                  if (a.weight != b.weight) return a.weight < b.weight;
                  const int a_lo = a.src < a.dst ? a.src : a.dst;
                  const int b_lo = b.src < b.dst ? b.src : b.dst;
                  if (a_lo != b_lo) return a_lo < b_lo;
                  const int a_hi = a.src < a.dst ? a.dst : a.src;
                  const int b_hi = b.src < b.dst ? b.dst : b.src;
                  return a_hi < b_hi;
              });

    std::vector<DendrogramNode> dend;
    dend.reserve(m - 1);

    // union-find over 2m-1 nodes; leaves start at 0..m-1.
    // We track the "canonical" node index for each component (the merge node id).
    UnionFind uf(static_cast<int>(2 * m - 1));
    // component_root[find(i)] gives the dendrogram node id for that component.
    std::vector<int> comp_node(2 * m - 1);
    std::iota(comp_node.begin(), comp_node.end(), 0);

    int next_node = static_cast<int>(m); // next merge node index

    for (auto& e : mst) {
        int ra = uf.Find(e.src);
        int rb = uf.Find(e.dst);
        int ca = comp_node[ra];
        int cb = comp_node[rb];
        int sz_a = uf.Size(e.src);
        int sz_b = uf.Size(e.dst);

        float lam = (e.weight == 0.0f)
                    ? std::numeric_limits<float>::infinity()
                    : 1.0f / e.weight;

        dend.push_back({ca, cb, lam, sz_a + sz_b});

        int new_root = uf.Union(ra, rb);
        comp_node[new_root] = next_node;
        ++next_node;
    }
    return dend;
}

// ============================================================
//  Step 4 – Condense the tree
// ============================================================
// We walk the dendrogram top-down and produce condensed clusters.
// Each condensed cluster records the lambda at birth, its members,
// and each member's individual lambda (= lambda at which they "fell out"
// or the cluster death lambda).

// Returns the condensed tree as a vector of CondensedNode.
// condensed[0] is always the root cluster.
// We also output, for each original point, which condensed cluster it
// belongs to and its individual lambda (for later labelling).

static std::vector<CondensedNode> CondenseTree(
        const std::vector<DendrogramNode>& dend,
        size_t m,
        int min_cluster_size) {

    // The root of the dendrogram is node (2m-2).
    // We do a recursive DFS (iterative to avoid stack overflow on large m).

    // Output: condensed clusters.
    std::vector<CondensedNode> clusters;

    // For each original point: which condensed cluster index and lambda.
    // We'll fill these in during traversal.
    // point_cluster[i] and point_lambda[i] start unset (-1).
    std::vector<int>   point_cluster(m, -1);
    std::vector<float> point_lambda(m, 0.0f);

    // We represent the condensed tree via parent links stored in clusters[].

    // Iterative DFS stack: (dendrogram_node_id, parent_condensed_id, lambda_birth)
    struct StackFrame {
        int dend_node;
        int condensed_parent;
        float lambda_birth;
    };

    int root_dend = static_cast<int>(2 * m - 2);

    // Create root condensed cluster
    {
        CondensedNode root;
        root.parent_id   = -1;
        root.lambda_birth = 0.0f;
        root.lambda_death = 0.0f;
        root.size        = static_cast<int>(m);
        root.is_leaf     = false;
        root.stability   = 0.0;
        root.selected    = false;
        clusters.push_back(std::move(root));
    }

    std::vector<StackFrame> stack;
    stack.push_back({root_dend, 0, 0.0f});

    // Helper: get size of a dendrogram node (leaf = 1, merge = dend[k-m].size)
    auto dend_size = [&](int node) -> int {
        if (node < static_cast<int>(m)) return 1;
        return dend[static_cast<size_t>(node - m)].size;
    };

    // Helper: collect all original-point leaves under a dendrogram node.
    // Uses iterative DFS.
    auto collect_leaves = [&](int dend_node) -> std::vector<int> {
        std::vector<int> leaves;
        std::vector<int> stk;
        stk.push_back(dend_node);
        while (!stk.empty()) {
            int nd = stk.back(); stk.pop_back();
            if (nd < static_cast<int>(m)) {
                leaves.push_back(nd);
            } else {
                const auto& dn = dend[static_cast<size_t>(nd - m)];
                stk.push_back(dn.left);
                stk.push_back(dn.right);
            }
        }
        return leaves;
    };

    while (!stack.empty()) {
        StackFrame fr = stack.back(); stack.pop_back();
        int nd   = fr.dend_node;
        int cpar = fr.condensed_parent;
        float lb = fr.lambda_birth;

        if (nd < static_cast<int>(m)) {
            // Leaf dendrogram node — shouldn't normally appear here unless m==2
            // Assign this single point to cpar
            if (point_cluster[nd] == -1) {
                point_cluster[nd] = cpar;
                point_lambda[nd]  = lb;
            }
            continue;
        }

        const DendrogramNode& dn = dend[static_cast<size_t>(nd - m)];
        float lam = dn.lambda;

        int sz_l = dend_size(dn.left);
        int sz_r = dend_size(dn.right);

        bool left_survives  = (sz_l >= min_cluster_size);
        bool right_survives = (sz_r >= min_cluster_size);

        if (left_survives && right_survives) {
            // Both children survive → this merge is a split in the condensed tree.
            // Update death lambda of current condensed cluster.
            clusters[static_cast<size_t>(cpar)].lambda_death = lam;

            // Create two new condensed child clusters.
            int left_cid  = static_cast<int>(clusters.size());
            {
                CondensedNode cn;
                cn.parent_id   = cpar;
                cn.lambda_birth = lam;
                cn.lambda_death = lam;
                cn.size        = sz_l;
                cn.is_leaf     = false;
                cn.stability   = 0.0;
                cn.selected    = false;
                clusters.push_back(std::move(cn));
            }
            int right_cid = static_cast<int>(clusters.size());
            {
                CondensedNode cn;
                cn.parent_id   = cpar;
                cn.lambda_birth = lam;
                cn.lambda_death = lam;
                cn.size        = sz_r;
                cn.is_leaf     = false;
                cn.stability   = 0.0;
                cn.selected    = false;
                clusters.push_back(std::move(cn));
            }

            stack.push_back({dn.left,  left_cid,  lam});
            stack.push_back({dn.right, right_cid, lam});

        } else if (!left_survives && !right_survives) {
            // Both fall out — all points become noise at lambda lam.
            // Assign all leaves to the current condensed cluster with lambda lam.
            std::vector<int> lv_l = collect_leaves(dn.left);
            std::vector<int> lv_r = collect_leaves(dn.right);
            for (int pt : lv_l) {
                if (point_cluster[pt] == -1) {
                    point_cluster[pt] = cpar;
                    point_lambda[pt]  = lam;
                }
            }
            for (int pt : lv_r) {
                if (point_cluster[pt] == -1) {
                    point_cluster[pt] = cpar;
                    point_lambda[pt]  = lam;
                }
            }
            clusters[static_cast<size_t>(cpar)].lambda_death = lam;

        } else {
            // One survives, one falls out → current cluster continues on surviving side.
            int surviving_child  = left_survives  ? dn.left  : dn.right;
            int falling_child    = left_survives  ? dn.right : dn.left;

            // Falling-out points get assigned to the current condensed cluster at lam.
            std::vector<int> fallen = collect_leaves(falling_child);
            for (int pt : fallen) {
                if (point_cluster[pt] == -1) {
                    point_cluster[pt] = cpar;
                    point_lambda[pt]  = lam;
                }
            }

            // The surviving side continues as the same condensed cluster cpar.
            stack.push_back({surviving_child, cpar, lb});
        }
    }

    // Populate members / member_lambdas for each condensed cluster.
    for (size_t i = 0; i < m; ++i) {
        int cid = point_cluster[i];
        if (cid >= 0) {
            clusters[static_cast<size_t>(cid)].members.push_back(static_cast<int>(i));
            clusters[static_cast<size_t>(cid)].member_lambdas.push_back(point_lambda[i]);
        }
    }

    // Mark leaf clusters (clusters with no condensed children).
    // A cluster is a leaf if no other cluster has it as a parent.
    std::vector<bool> has_child(clusters.size(), false);
    for (size_t i = 1; i < clusters.size(); ++i) {
        int par = clusters[i].parent_id;
        if (par >= 0) has_child[static_cast<size_t>(par)] = true;
    }
    for (size_t i = 0; i < clusters.size(); ++i) {
        clusters[i].is_leaf = !has_child[i];
    }

    return clusters;
}

// ============================================================
//  Step 5 – Cluster selection
// ============================================================

// Compute per-cluster stability: sum of (lambda_p - lambda_birth) for each member.
static void ComputeStabilities(std::vector<CondensedNode>& clusters) {
    for (auto& cn : clusters) {
        double stab = 0.0;
        float lb = cn.lambda_birth;
        for (size_t k = 0; k < cn.members.size(); ++k) {
            float lp = cn.member_lambdas[k];
            double contrib = static_cast<double>(lp) - static_cast<double>(lb);
            if (contrib > 0.0) stab += contrib;
        }
        cn.stability = stab;
    }
}

// The distance at which a cluster separated from its parent — the scale
// cluster_selection_epsilon is a threshold on.  lambda is 1/distance, so the
// root (lambda_birth 0, born from nothing) is infinitely far away and no
// epsilon ever merges it upward.
static inline double BirthDistance(const CondensedNode& cn) {
    return cn.lambda_birth > 0.0f
        ? 1.0 / static_cast<double>(cn.lambda_birth)
        : std::numeric_limits<double>::infinity();
}

// Reference `traverse_upwards`: from a selected cluster that split off below
// epsilon, climb to the cluster that still exists at that scale — the first
// ancestor born farther away than epsilon.  Stops under the root unless a
// single cluster is allowed, so a merge cannot swallow the whole dataset.
static int TraverseUpwards(const std::vector<CondensedNode>& clusters, int selected,
                           double epsilon, bool allow_single_cluster) {
    int current = selected;
    while (true) {
        int parent = clusters[static_cast<size_t>(current)].parent_id;
        if (parent < 0) {
            return current;                                     // already the root
        }
        if (clusters[static_cast<size_t>(parent)].parent_id < 0) {
            return allow_single_cluster ? parent : current;     // the parent is the root
        }
        if (BirthDistance(clusters[static_cast<size_t>(parent)]) > epsilon) {
            return parent;
        }
        current = parent;
    }
}

// Reference `epsilon_search`, applied to whatever a selection method picked.
//
// cluster_selection_epsilon means "do not accept a split that happens closer
// than this": a pick born below epsilon is replaced by the ancestor that exists
// at that scale, so a LARGER epsilon yields FEWER, larger clusters.  A pick born
// at or beyond epsilon is left exactly as the selection method chose it, and
// epsilon 0 is a no-op.
//
// This used to be a `lambda_birth < 1/epsilon` test inside the EOM loop that
// *blocked* a cluster from being selected — the opposite comparison driving the
// opposite action, and because the root's lambda_birth is 0 that test was true
// for every finite positive epsilon.  The magnitude was therefore discarded
// entirely: measured on a 75-point production cloud, every epsilon from 1e-6 to
// 1e9 returned byte-identical labels, and only 0 differed.
static std::vector<int> EpsilonSearch(const std::vector<CondensedNode>& clusters,
                                      const std::vector<int>& selected_ids,
                                      double epsilon,
                                      bool allow_single_cluster) {
    if (epsilon <= 0.0 || selected_ids.empty()) {
        return selected_ids;
    }

    std::vector<char> chosen(clusters.size(), 0);
    for (int id : selected_ids) {
        if (BirthDistance(clusters[static_cast<size_t>(id)]) >= epsilon) {
            chosen[static_cast<size_t>(id)] = 1;
        } else {
            chosen[static_cast<size_t>(
                TraverseUpwards(clusters, id, epsilon, allow_single_cluster))] = 1;
        }
    }

    // Two picks can climb to the same ancestor, and a pick left alone can sit
    // beneath one another pick climbed to.  Keeping both would label the same
    // points twice; the ancestor is the one epsilon asked for.
    std::vector<int> result;
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (!chosen[i]) {
            continue;
        }
        bool superseded = false;
        for (int p = clusters[i].parent_id; p >= 0 && !superseded;
             p = clusters[static_cast<size_t>(p)].parent_id) {
            superseded = chosen[static_cast<size_t>(p)] != 0;
        }
        if (!superseded) {
            result.push_back(static_cast<int>(i));
        }
    }

    // The same guard the selection methods apply: if the merging left the root
    // standing alone, that is one cluster holding everything.
    if (!allow_single_cluster && result.size() == 1 && result[0] == 0) {
        return {};
    }
    return result;
}

// EOM (Excess of Mass) selection.
// Returns a set of selected cluster indices.
static std::vector<int> SelectClustersEOM(
        std::vector<CondensedNode>& clusters,
        int max_cluster_size,
        bool allow_single_cluster) {

    int n_clusters = static_cast<int>(clusters.size());

    // We process clusters from leaves toward the root (bottom-up).
    // For each cluster we decide: select it or propagate children's selections.

    // selected_subtree_stability[i] = best stability achievable in subtree of i
    // (either by selecting i itself, or by combining its children's selected subsets).
    std::vector<double> subtree_stab(static_cast<size_t>(n_clusters), 0.0);
    // selected[i]: whether cluster i is itself selected
    std::vector<bool> selected(static_cast<size_t>(n_clusters), false);

    // Build children list
    std::vector<std::vector<int>> children(static_cast<size_t>(n_clusters));
    for (int i = 1; i < n_clusters; ++i) {
        int par = clusters[static_cast<size_t>(i)].parent_id;
        if (par >= 0) children[static_cast<size_t>(par)].push_back(i);
    }

    // Process in reverse order (leaves first, since clusters are appended in DFS
    // top-down order, so higher indices tend to be deeper — process from highest index).
    for (int i = n_clusters - 1; i >= 0; --i) {
        auto& cn = clusters[static_cast<size_t>(i)];
        const auto& ch = children[static_cast<size_t>(i)];

        // Max cluster size constraint. Epsilon is deliberately not applied here:
        // it is a merge over what EOM chose, not a veto during the choosing, and
        // EpsilonSearch runs over the result — the order the reference uses.
        bool size_block = (max_cluster_size > 0 && cn.size > max_cluster_size);

        // Without allow_single_cluster the root is not a candidate at all, which
        // is the reference's `node_list[:-1]`: excess of mass compares a cluster
        // against its own descendants, and the root wins that comparison on any
        // data with no dominant peak.  Treating it as selectable and then
        // rejecting the answer afterwards turned "the root won" into "there are
        // no clusters" — measured on a 75-point production cloud, this returned
        // every point as noise.  When the root is excluded,
        // its children compete on their own, which is the question EOM is for.
        if (i == 0 && !allow_single_cluster && !ch.empty()) {
            double children_stab = 0.0;
            for (int c : ch) {
                children_stab += subtree_stab[static_cast<size_t>(c)];
            }
            subtree_stab[0] = children_stab;
            selected[0] = false;
            continue;
        }

        if (ch.empty()) {
            // Leaf cluster: select it (unless size_blocked).
            subtree_stab[static_cast<size_t>(i)] = size_block ? 0.0 : cn.stability;
            selected[static_cast<size_t>(i)] = !size_block;
        } else {
            double children_stab = 0.0;
            for (int c : ch) {
                children_stab += subtree_stab[static_cast<size_t>(c)];
            }

            if (!size_block && cn.stability >= children_stab) {
                // Select this cluster; deselect all descendants.
                selected[static_cast<size_t>(i)] = true;
                subtree_stab[static_cast<size_t>(i)] = cn.stability;
                // Unmark any previously selected descendants.
                // BFS/DFS through children subtree.
                std::vector<int> stk(ch);
                while (!stk.empty()) {
                    int nd = stk.back(); stk.pop_back();
                    selected[static_cast<size_t>(nd)] = false;
                    for (int gc : children[static_cast<size_t>(nd)]) {
                        stk.push_back(gc);
                    }
                }
            } else {
                // Propagate children's selections.
                subtree_stab[static_cast<size_t>(i)] = children_stab;
                selected[static_cast<size_t>(i)] = false;
            }
        }
    }

    // The root is selectable only when it is childless (no split ever happened)
    // or when a single cluster was allowed; either way, it standing alone means
    // one cluster holding everything, which without allow_single_cluster is the
    // answer "no structure" rather than "one group".
    if (!allow_single_cluster && selected[0]) {
        return {};
    }

    std::vector<int> result;
    for (int i = 0; i < n_clusters; ++i) {
        if (selected[static_cast<size_t>(i)]) result.push_back(i);
    }
    return result;
}

// Leaf selection: select only leaf condensed clusters.
static std::vector<int> SelectClustersLeaf(
        const std::vector<CondensedNode>& clusters,
        int max_cluster_size,
        bool allow_single_cluster) {

    std::vector<int> result;
    for (int i = 0; i < static_cast<int>(clusters.size()); ++i) {
        const auto& cn = clusters[static_cast<size_t>(i)];
        if (!cn.is_leaf) continue;
        if (max_cluster_size > 0 && cn.size > max_cluster_size) continue;
        result.push_back(i);
    }

    // If only the root is a leaf (no splits ever happened), check allow_single_cluster.
    if (!allow_single_cluster && result.size() == 1 && result[0] == 0) {
        return {};
    }
    return result;
}

// ============================================================
//  Step 6 – Assign labels and probabilities
// ============================================================
static void AssignLabels(
        const std::vector<CondensedNode>& clusters,
        const std::vector<int>& selected_ids,
        size_t m,
        int64_t* labels,
        float*   probabilities) {

    // Initialise to noise.
    for (size_t i = 0; i < m; ++i) {
        labels[i]        = -1;
        probabilities[i] = 0.0f;
    }

    if (selected_ids.empty()) return;

    // For each selected cluster, find all original points that belong to it
    // (directly recorded in members / member_lambdas) and assign label + prob.
    //
    // A point can be a member of multiple condensed clusters up the tree
    // (ancestor clusters recorded it when it fell out of a child cluster).
    // We want the *deepest* selected cluster the point is a member of.
    //
    // Strategy: for each selected cluster, its members are exactly the points
    // that fell out directly inside that cluster.  But a selected cluster also
    // "owns" all points in its sub-tree that weren't claimed by a deeper
    // selected cluster.
    //
    // Because the condensed tree is already built so that each point is
    // recorded in exactly one condensed cluster (the one where it last fell
    // out or ended), we just need to walk up the tree from each point's
    // recorded cluster to find the first ancestor that is selected.

    // Build a quick lookup: is cluster i selected?
    std::vector<bool> is_selected(clusters.size(), false);
    for (int cid : selected_ids) {
        is_selected[static_cast<size_t>(cid)] = true;
    }

    // Assign integer label to each selected cluster.
    std::vector<int64_t> cluster_label(clusters.size(), -1);
    int64_t next_label = 0;
    for (int cid : selected_ids) {
        cluster_label[static_cast<size_t>(cid)] = next_label++;
    }

    // For each point, walk up the condensed tree to find its selected cluster.
    // Each point is recorded exactly once (in one condensed cluster).
    // We need to know: for each condensed cluster index, which condensed cluster
    // recorded the point.
    //
    // Rebuild point → (condensed_cluster, lambda_p) mapping by scanning all clusters.
    std::vector<int>   point_cid(m, -1);
    std::vector<float> point_lam(m, 0.0f);

    for (int cid = 0; cid < static_cast<int>(clusters.size()); ++cid) {
        const auto& cn = clusters[static_cast<size_t>(cid)];
        for (size_t k = 0; k < cn.members.size(); ++k) {
            int pt = cn.members[k];
            point_cid[static_cast<size_t>(pt)] = cid;
            point_lam[static_cast<size_t>(pt)] = cn.member_lambdas[k];
        }
    }

    for (size_t i = 0; i < m; ++i) {
        int cid = point_cid[i];
        if (cid < 0) continue; // unassigned (shouldn't happen)

        // Walk up to find the first selected ancestor (or the cluster itself).
        int cur = cid;
        while (cur >= 0 && !is_selected[static_cast<size_t>(cur)]) {
            cur = clusters[static_cast<size_t>(cur)].parent_id;
        }
        if (cur < 0 || !is_selected[static_cast<size_t>(cur)]) continue; // noise

        int64_t lbl = cluster_label[static_cast<size_t>(cur)];
        if (lbl < 0) continue;

        labels[i] = lbl;

        // Probability = min(lambda_p, lambda_death) / lambda_death.
        //
        // This is the reference's cluster membership strength (get_probabilities
        // in _hdbscan_tree.pyx).  `lambda_death`
        // is the reference's deaths[cluster] = the largest lambda over this
        // cluster's direct child rows: for a leaf that is its largest member
        // lambda, and for a selected non-leaf it is the split lambda, since every
        // point that fell out did so before the split.
        //
        // The min() is load-bearing.  A point recorded in an unselected
        // descendant rolls up to this cluster (see the walk above) carrying a
        // lambda from *below* the split, i.e. above this cluster's death; the
        // reference clamps it to 1.0 rather than letting it exceed the range.
        //
        // Until 2026-08-14 this normalised over the cluster's own lambda span,
        // (lambda_p - lambda_birth) / (lambda_death - lambda_birth), which agrees
        // only when lambda_birth == 0 (root-level clusters) and is systematically
        // lower everywhere else -- so the CPU backend disagreed with both the
        // reference and this extension's own GPU backend on every non-root
        // cluster.
        const float ld = clusters[static_cast<size_t>(cur)].lambda_death;
        const float lp = point_lam[i];

        float prob;
        if (ld <= 0.0f || !std::isfinite(lp)) {
            // No spread to measure against, or a zero-distance merge.
            prob = 1.0f;
        } else {
            prob = std::min(lp, ld) / ld;
        }
        if (!std::isfinite(prob)) prob = 1.0f;
        // Clamp
        if (prob < 0.0f) prob = 0.0f;
        if (prob > 1.0f) prob = 1.0f;

        probabilities[i] = prob;
    }
}

// ============================================================
//  Public entry points
// ============================================================
// RunCpuHdbscan is split at §2.2's seam (doc/vulkan_backend_plan.md): steps 1-2
// produce the MST, steps 3-6 consume it, and every semantic parameter —
// cluster_selection_method, epsilon, allow_single_cluster, max_cluster_size —
// lives entirely in the consumer.  A backend that returns the MST therefore
// gets all of those behaviours identical by construction.

std::vector<Edge> ComputeMst(const float* X, size_t m, size_t n,
                             const HdbscanCpuParams& params) {
    if (m < 2) return {};

    const int min_samples = std::max(1, params.min_samples);

    // Resolve the metric once, up front: this keeps a std::string comparison out
    // of the O(m^2) inner loops, and it means the only step that can throw runs
    // here on the calling thread rather than inside a worker.
    const DistFn dist = ResolveDist(params.metric);

#ifdef HDBSCAN_HAVE_VULKAN
    // Phase 4: the decision is the caller's -- ClusterRun resolves `backend`
    // and the profitability gates into this one flag, so this seam and
    // ComputeMedoids' cannot disagree about it.  vk::Forced() is the
    // DUCKDB_HDBSCAN_VULKAN=1 override that predates the parameter and still
    // drives the bench harnesses (§5.6b).
    const bool use_gpu = params.allow_vulkan || vk::Forced();

    // Phase 2a: the whole of steps 1-2 on the GPU -- K1 core distances feeding
    // a dense Borůvka MST (§3.3/§3.4a).  Any refusal -- no device, no int64
    // atomics, a shape the kernels do not cover -- falls through to the next
    // rung, never errors.
    if (use_gpu) {
        std::vector<Edge> mst;
        if (vk::ComputeMstGpu(X, m, n, min_samples, params.metric, params.alpha, mst)) {
            return mst;
        }
    }
#endif

    // Threading is a pessimisation on small inputs, so gate each phase on the
    // work it actually has.  Core distances is one pass of m^2*n; the MST pays a
    // dispatch per Prim iteration, so its gate is on the *per-iteration* m*n.
    const double work_core = static_cast<double>(m) * static_cast<double>(m) * static_cast<double>(n);
    const double work_mst  = static_cast<double>(m) * static_cast<double>(n);
    const bool par_core = (m >= 64) && (work_core >= 4.0e6);
    const bool par_mst  = (m >= 64) && (work_mst >= 3.0e4);

    std::unique_ptr<ThreadPool> pool;
    if (par_core || par_mst) {
        size_t threads;
        if (params.num_threads > 0) {
            threads = static_cast<size_t>(params.num_threads); // explicit: honour it
        } else {
            threads = DefaultThreadCount();
            // Keep at least ~32 rows of work per chunk.
            threads = std::min(threads, std::max<size_t>(m / 32, 1));
            // The MST re-dispatches once per Prim iteration, so each chunk has to
            // carry enough relax work to cover the barrier.  Both phases move the
            // same total m^2*n, so sizing the pool to the MST's constraint costs
            // the core-distance pass nothing.
            if (par_mst) {
                const size_t by_work = static_cast<size_t>(work_mst / 16384.0);
                threads = std::min(threads, std::max<size_t>(by_work, 1));
            }
        }
        if (threads > 1) pool.reset(new ThreadPool(threads));
    }

    // ---- Step 1: Core distances ----
    //
    // Phase 1's rung of the ladder: K1 alone, with Prim still on the CPU.
    // Reached when the full GPU MST above was refused but the core-distance
    // kernel is still usable -- §5.1a measured steps 3-6 at 0.025% of a fit, so
    // nothing downstream needs to know which backend produced core[].
    std::vector<float> core;
    bool core_done = false;
#ifdef HDBSCAN_HAVE_VULKAN
    if (use_gpu) {
        core.assign(m, 0.0f);
        core_done = vk::ComputeCoreDistsGpu(X, m, n, min_samples, params.metric, core.data());
    }
#endif
    if (!core_done) {
        core = ComputeCoreDists(X, m, n, min_samples, dist, par_core ? pool.get() : nullptr);
    }

    // ---- Step 2: MST via Prim ----
    return PrimMST(X, m, n, core, params.alpha, dist, par_mst ? pool.get() : nullptr);
}

void LabelFromMst(std::vector<Edge>& mst, size_t m,
                  const HdbscanCpuParams& params,
                  int64_t* labels, float* probabilities) {
    const int min_cluster_size = std::max(2, params.min_cluster_size);

    // ---- Step 3: Single-linkage dendrogram ----
    std::vector<DendrogramNode> dend = BuildDendrogram(mst, m);

    // ---- Step 4: Condense ----
    std::vector<CondensedNode> clusters = CondenseTree(dend, m, min_cluster_size);

    // ---- Step 5: Stability + cluster selection ----
    ComputeStabilities(clusters);

    std::vector<int> selected_ids;
    if (params.cluster_selection_method == "leaf") {
        selected_ids = SelectClustersLeaf(clusters,
                                          params.max_cluster_size,
                                          params.allow_single_cluster);
    } else {
        // Default: EOM
        selected_ids = SelectClustersEOM(clusters,
                                         params.max_cluster_size,
                                         params.allow_single_cluster);
    }
    // After either method, and over both for the reason the reference gives:
    // epsilon says how fine a split may be before it stops being one, which is
    // the same question whichever rule proposed the split.
    selected_ids = EpsilonSearch(clusters, selected_ids,
                                 params.cluster_selection_epsilon,
                                 params.allow_single_cluster);

    // ---- Step 6: Assign labels and probabilities ----
    AssignLabels(clusters, selected_ids, m, labels, probabilities);
}

void RunCpuHdbscan(const float* X, size_t m, size_t n,
                   const HdbscanCpuParams& params,
                   int64_t* labels, float* probabilities) {

    // Edge cases
    if (m == 0) return;
    if (m == 1) {
        labels[0]        = -1;
        probabilities[0] = 0.0f;
        return;
    }

    std::vector<Edge> mst = ComputeMst(X, m, n, params);

    if (mst.empty()) {
        // m == 1 already handled; m >= 2 but no MST came back — mark all noise
        for (size_t i = 0; i < m; ++i) {
            labels[i]        = -1;
            probabilities[i] = 0.0f;
        }
        return;
    }

    LabelFromMst(mst, m, params, labels, probabilities);
}

double RelativeValidityFromMst(const std::vector<Edge>& mst, const int64_t* labels, size_t m) {
    // Densify: the labels this is asked about come from a table where a cluster
    // id is whatever the fit's running offset made it, not 0..k-1.
    std::unordered_map<int64_t, size_t> index;
    std::vector<size_t> sizes;
    std::vector<size_t> dense(m, static_cast<size_t>(-1));
    for (size_t i = 0; i < m; ++i) {
        if (labels[i] < 0) continue;                    // noise, in whatever spelling
        auto found = index.find(labels[i]);
        if (found == index.end()) {
            found = index.emplace(labels[i], sizes.size()).first;
            sizes.push_back(0);
        }
        dense[i] = found->second;
        sizes[found->second]++;
    }
    const size_t k = sizes.size();
    if (k == 0 || m == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> sparseness(k, 0.0);             // DSC:  widest edge inside a cluster
    std::vector<double> separation(k, inf);             // DSPC: narrowest edge leaving it
    double max_distance = 0.0;
    double min_outlier_sep = inf;

    for (const Edge& edge : mst) {
        // An MST over m points has m-1 edges with both ends in range, but this
        // is fed a labelling from elsewhere: refuse to read past it rather than
        // trust the caller's arithmetic.
        if (edge.src < 0 || edge.dst < 0 ||
            static_cast<size_t>(edge.src) >= m || static_cast<size_t>(edge.dst) >= m) {
            continue;
        }
        const double weight = static_cast<double>(edge.weight);
        max_distance = std::max(max_distance, weight);
        const size_t a = dense[static_cast<size_t>(edge.src)];
        const size_t b = dense[static_cast<size_t>(edge.dst)];
        const bool a_noise = a == static_cast<size_t>(-1);
        const bool b_noise = b == static_cast<size_t>(-1);
        if (a_noise && b_noise) {
            continue;
        }
        if (a_noise || b_noise) {
            // Exactly one end is noise: how far the nearest outlier sits, which
            // is the separation a single-cluster labelling has instead of one to
            // another cluster (Moulavi et al.).
            min_outlier_sep = std::min(min_outlier_sep, weight);
            continue;
        }
        if (a == b) {
            sparseness[a] = std::max(sparseness[a], weight);
        } else {
            separation[a] = std::min(separation[a], weight);
            separation[b] = std::min(separation[b], weight);
        }
    }

    if (min_outlier_sep == inf) {
        min_outlier_sep = max_distance;
    }
    // A cluster the MST never connected to another one is given a separation
    // twice the widest edge there is: it is further from everything than
    // anything measured, and leaving it at infinity would score it a flat 1.
    const double correction = 2.0 * (k > 1 ? max_distance : min_outlier_sep);

    double score = 0.0;
    for (size_t c = 0; c < k; ++c) {
        const double dspc = separation[c] == inf ? correction : separation[c];
        const double scale = std::max(dspc, sparseness[c]);
        const double validity = scale > 0.0 ? (dspc - sparseness[c]) / scale : 0.0;
        score += validity * static_cast<double>(sizes[c]) / static_cast<double>(m);
    }
    return score;
}

} // namespace duckdb_hdbscan
