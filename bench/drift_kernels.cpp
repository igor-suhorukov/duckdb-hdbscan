#include "drift_kernels.hpp"

#include <cmath>

namespace duckdb_hdbscan_bench {

namespace {

// The three dot products are accumulated in fp32 in one pass, which is what a
// tiled GPU kernel does: ‖a‖² and ‖b‖² would normally be precomputed once per
// row, but precomputing changes only the cost, not the value — the summation
// order is the same either way, so the cancellation being measured is identical.
inline void Dots(const float *a, const float *b, size_t n, float &aa, float &bb, float &ab) {
    float sa = 0.0f, sb = 0.0f, sab = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sa += a[i] * a[i];
        sb += b[i] * b[i];
        sab += a[i] * b[i];
    }
    aa = sa;
    bb = sb;
    ab = sab;
}

} // namespace

float DistSquaredL2Expanded(const float *a, const float *b, size_t n) {
    float aa, bb, ab;
    Dots(a, b, n, aa, bb, ab);
    // The clamp §8 calls for: cancellation can drive this below zero for points
    // that are close, and a negative squared distance would become NaN in the
    // sqrt below and then poison every max() it reaches.
    const float d2 = aa + bb - 2.0f * ab;
    return d2 > 0.0f ? d2 : 0.0f;
}

float DistL2Expanded(const float *a, const float *b, size_t n) {
    return std::sqrt(DistSquaredL2Expanded(a, b, n));
}

} // namespace duckdb_hdbscan_bench
