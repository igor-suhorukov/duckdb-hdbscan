#pragma once
#include <cstddef>

// Expanded-form distance kernels, for the §8 precision question.
//
// A GEMM-based kernel evaluates ‖x−y‖² as ‖x‖² + ‖y‖² − 2x·y.
// The direct approach squares and sums the coordinate differences. The
// results can diverge for close points, where clustering decisions are made.
//
// These live in their own translation unit so they can be built with
// -ffp-contract=off, the same discipline CMakeLists.txt imposes on
// src/distance.cpp: with contraction left on, the compiler may fuse the
// multiply-add and the measurement would depend on the host's SIMD level rather
// than on the algebra being compared.  A real GPU would fuse, and fusing helps
// here — so what this measures is the *conservative* end of the drift.

namespace duckdb_hdbscan_bench {

// sqrt(max(0, ‖a‖² + ‖b‖² − 2a·b)) — the analogue of DistL2.
float DistL2Expanded(const float *a, const float *b, size_t n);

// max(0, ‖a‖² + ‖b‖² − 2a·b) — the analogue of DistSquaredL2.
float DistSquaredL2Expanded(const float *a, const float *b, size_t n);

} // namespace duckdb_hdbscan_bench
