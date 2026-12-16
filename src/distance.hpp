#pragma once
#include <cstddef>
#include <string>

namespace duckdb_hdbscan {

// Supported metric names: "euclidean", "sqeuclidean", "cosine", "l1"
enum class Metric { Euclidean, SqEuclidean, Cosine, L1 };

// Throws std::invalid_argument for an unknown metric name.
Metric ParseMetric(const std::string &metric);

// A resolved pairwise-distance kernel over two length-n float rows.
using DistFn = float (*)(const float *a, const float *b, size_t n);

// Resolve the metric ONCE, outside any loop, and call through the pointer: the
// string-comparing ComputeDist below costs more than the arithmetic it guards
// when it sits in an O(m^2) inner loop.  Resolving up front also keeps the only
// throwing step on the calling thread, so worker threads cannot raise.
DistFn ResolveDist(Metric metric) noexcept;
DistFn ResolveDist(const std::string &metric); // throws like ParseMetric

// Which SIMD kernel family was selected for this host: "avx2", "sse2", "neon"
// or "scalar".  All of them produce the same answer -- see distance.cpp -- so
// this is for diagnostics only.
const char *SimdKernelName() noexcept;

// Squared L2 distance between rows a and b of length n
float DistSquaredL2(const float *a, const float *b, size_t n);

// L2 (Euclidean) distance
float DistL2(const float *a, const float *b, size_t n);

// Cosine distance (1 - cosine_similarity)
float DistCosine(const float *a, const float *b, size_t n);

// L1 (Manhattan) distance
float DistL1(const float *a, const float *b, size_t n);

// L2 norm of vector a of length n
float NormL2(const float *a, size_t n);

// Convenience wrapper for one-off distances; resolves the metric on every call.
// Throws std::invalid_argument for an unknown metric.
float ComputeDist(const float *a, const float *b, size_t n, const std::string &metric);

} // namespace duckdb_hdbscan
