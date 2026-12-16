// distance.cpp
// Pairwise distance kernels for the CPU HDBSCAN backend.
//
// Three properties beyond raw speed shape this file:
//
//  * The metric is resolved to a function pointer once (ResolveDist) rather
//    than re-compared as a std::string per pair inside the O(m^2) loops.
//
//  * Every kernel -- scalar, SSE2, AVX2, AVX-512, NEON -- accumulates element i
//    into lane (i % 16) and folds the sixteen lanes with the same fixed tree,
//    and the n % 16 tail runs through the same scalar helper in all of them.  A
//    fit therefore does not change its answer because the host happens to have
//    AVX-512.  Sixteen is the lane count because it is the widest kernel's
//    natural width: an 8-lane sum cannot be reassociated into a 16-lane one, so
//    the narrower kernels split their lanes across 2 or 4 registers instead.
//
//  * No kernel uses FMA: a fused multiply-add rounds once where the scalar
//    reference rounds twice.
//
// Rows shorter than one full vector bypass all of that -- see kLanes below.

#include "distance.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) || defined(_M_X64)
    #define HDBSCAN_X86_64 1
    #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
    #define HDBSCAN_NEON 1
    #include <arm_neon.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
    #define HDBSCAN_TARGET(isa) __attribute__((target(isa)))
    #define HDBSCAN_HAS_TARGET_ATTR 1
#else
    // MSVC has no per-function target attribute, so it stays on the SSE2
    // baseline rather than risk AVX leaking into unguarded code.
    #define HDBSCAN_TARGET(isa)
#endif

// Contraction MUST be off in this file.  target("avx512f") implies FMA while
// target("avx2") and the SSE2/scalar baselines do not, so with contraction on
// the compiler fuses mul+add in the AVX-512 kernel only -- and, worse, inside
// the *shared* short-row helpers once they inline into it.  That silently makes
// a fit's answer depend on the host's SIMD level, which is the one thing the
// lane layout here exists to prevent.  CMakeLists.txt also passes
// -ffp-contract=off; this pragma keeps the guarantee if the file is ever built
// on its own.  (MSVC needs neither: SSE2 has no FMA to contract into.)
#if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC optimize("fp-contract=off")
#elif defined(__clang__)
    #pragma clang fp contract(off)
#endif

namespace duckdb_hdbscan {

namespace {

constexpr size_t kLanes = 16;

// The lane buffers are explicitly over-aligned to a full zmm.  GCC will happily
// turn a _mm512_storeu_ps into an aligned vmovaps once it thinks it has proved
// the stack array's alignment, and then anything that moves that slot -- ASan's
// redzones, for one -- faults.  Stating the alignment takes the guesswork out.
constexpr size_t kAccAlign = 64;

// The one fold order every kernel uses.
inline float Fold16(const float acc[kLanes]) {
    float h[8];
    for (int j = 0; j < 8; ++j) {
        h[j] = acc[j] + acc[j + 8];
    }
    return ((h[0] + h[1]) + (h[2] + h[3])) + ((h[4] + h[5]) + (h[6] + h[7]));
}

// ---------------------------------------------------------------------------
// Short rows: fewer elements than one vector.  Folding 16 lanes costs 15 adds,
// which is more arithmetic than a short row contains, so every kernel delegates
// here instead.  Doing it in one shared place keeps short rows bit-identical
// across ISAs as well -- and this is a plain linear sum, so it also matches the
// pre-SIMD implementation exactly.
// ---------------------------------------------------------------------------

inline float CosineFinish(float dot, float na, float nb) {
    // Both zero vectors are treated as identical (distance 0)
    if (na == 0.0f || nb == 0.0f) {
        return 0.0f;
    }
    float cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    // Clamp to [-1, 1] to guard against floating-point overshoot
    if (cos_sim > 1.0f) cos_sim = 1.0f;
    if (cos_sim < -1.0f) cos_sim = -1.0f;
    return 1.0f - cos_sim;
}

inline float SmallSqL2(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
}

inline float SmallL1(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += std::fabs(a[i] - b[i]);
    }
    return acc;
}

inline float SmallCosine(const float *a, const float *b, size_t n) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return CosineFinish(dot, na, nb);
}

// Tail helpers: `from` is always a multiple of kLanes, so (i & 15) is the
// element's position within its group and matches the vector lane it would have
// landed in.
inline void TailSqDiff(const float *a, const float *b, size_t from, size_t n, float acc[kLanes]) {
    for (size_t i = from; i < n; ++i) {
        const float d = a[i] - b[i];
        acc[i & (kLanes - 1)] += d * d;
    }
}

inline void TailAbsDiff(const float *a, const float *b, size_t from, size_t n, float acc[kLanes]) {
    for (size_t i = from; i < n; ++i) {
        acc[i & (kLanes - 1)] += std::fabs(a[i] - b[i]);
    }
}

inline void TailCosine(const float *a, const float *b, size_t from, size_t n, float dot[kLanes],
                       float na[kLanes], float nb[kLanes]) {
    for (size_t i = from; i < n; ++i) {
        const size_t l = i & (kLanes - 1);
        dot[l] += a[i] * b[i];
        na[l] += a[i] * a[i];
        nb[l] += b[i] * b[i];
    }
}

// ===========================================================================
//  Scalar kernels (the reference the SIMD paths reproduce)
// ===========================================================================

float SqL2Scalar(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallSqL2(a, b, n);
    alignas(kAccAlign) float acc[kLanes] = {0};
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (size_t j = 0; j < kLanes; ++j) {
            const float d = a[i + j] - b[i + j];
            acc[j] += d * d;
        }
    }
    TailSqDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float L1Scalar(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallL1(a, b, n);
    alignas(kAccAlign) float acc[kLanes] = {0};
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (size_t j = 0; j < kLanes; ++j) {
            acc[j] += std::fabs(a[i + j] - b[i + j]);
        }
    }
    TailAbsDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float CosineScalar(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallCosine(a, b, n);
    alignas(kAccAlign) float dot[kLanes] = {0}, na[kLanes] = {0}, nb[kLanes] = {0};
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        for (size_t j = 0; j < kLanes; ++j) {
            dot[j] += a[i + j] * b[i + j];
            na[j] += a[i + j] * a[i + j];
            nb[j] += b[i + j] * b[i + j];
        }
    }
    TailCosine(a, b, i, n, dot, na, nb);
    return CosineFinish(Fold16(dot), Fold16(na), Fold16(nb));
}

float L2Scalar(const float *a, const float *b, size_t n) {
    return std::sqrt(SqL2Scalar(a, b, n));
}

// ===========================================================================
//  SSE2 -- baseline on x86-64, so no compile flags and no runtime check.
//  Four registers hold lanes 0-3 / 4-7 / 8-11 / 12-15.
// ===========================================================================
#if defined(HDBSCAN_X86_64)

float SqL2Sse2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallSqL2(a, b, n);
    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4));
        const __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8));
        const __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        s0 = _mm_add_ps(s0, _mm_mul_ps(d0, d0));
        s1 = _mm_add_ps(s1, _mm_mul_ps(d1, d1));
        s2 = _mm_add_ps(s2, _mm_mul_ps(d2, d2));
        s3 = _mm_add_ps(s3, _mm_mul_ps(d3, d3));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm_storeu_ps(acc, s0);
    _mm_storeu_ps(acc + 4, s1);
    _mm_storeu_ps(acc + 8, s2);
    _mm_storeu_ps(acc + 12, s3);
    TailSqDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float L1Sse2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallL1(a, b, n);
    const __m128 sign = _mm_set1_ps(-0.0f);
    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4));
        const __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8));
        const __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        s0 = _mm_add_ps(s0, _mm_andnot_ps(sign, d0));
        s1 = _mm_add_ps(s1, _mm_andnot_ps(sign, d1));
        s2 = _mm_add_ps(s2, _mm_andnot_ps(sign, d2));
        s3 = _mm_add_ps(s3, _mm_andnot_ps(sign, d3));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm_storeu_ps(acc, s0);
    _mm_storeu_ps(acc + 4, s1);
    _mm_storeu_ps(acc + 8, s2);
    _mm_storeu_ps(acc + 12, s3);
    TailAbsDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float CosineSse2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallCosine(a, b, n);
    // Twelve accumulators is a lot for sixteen xmm registers, so each quarter is
    // scoped to keep only two loaded vectors live at a time.
    __m128 d0 = _mm_setzero_ps(), d1 = _mm_setzero_ps();
    __m128 d2 = _mm_setzero_ps(), d3 = _mm_setzero_ps();
    __m128 p0 = _mm_setzero_ps(), p1 = _mm_setzero_ps();
    __m128 p2 = _mm_setzero_ps(), p3 = _mm_setzero_ps();
    __m128 q0 = _mm_setzero_ps(), q1 = _mm_setzero_ps();
    __m128 q2 = _mm_setzero_ps(), q3 = _mm_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        {
            const __m128 av = _mm_loadu_ps(a + i), bv = _mm_loadu_ps(b + i);
            d0 = _mm_add_ps(d0, _mm_mul_ps(av, bv));
            p0 = _mm_add_ps(p0, _mm_mul_ps(av, av));
            q0 = _mm_add_ps(q0, _mm_mul_ps(bv, bv));
        }
        {
            const __m128 av = _mm_loadu_ps(a + i + 4), bv = _mm_loadu_ps(b + i + 4);
            d1 = _mm_add_ps(d1, _mm_mul_ps(av, bv));
            p1 = _mm_add_ps(p1, _mm_mul_ps(av, av));
            q1 = _mm_add_ps(q1, _mm_mul_ps(bv, bv));
        }
        {
            const __m128 av = _mm_loadu_ps(a + i + 8), bv = _mm_loadu_ps(b + i + 8);
            d2 = _mm_add_ps(d2, _mm_mul_ps(av, bv));
            p2 = _mm_add_ps(p2, _mm_mul_ps(av, av));
            q2 = _mm_add_ps(q2, _mm_mul_ps(bv, bv));
        }
        {
            const __m128 av = _mm_loadu_ps(a + i + 12), bv = _mm_loadu_ps(b + i + 12);
            d3 = _mm_add_ps(d3, _mm_mul_ps(av, bv));
            p3 = _mm_add_ps(p3, _mm_mul_ps(av, av));
            q3 = _mm_add_ps(q3, _mm_mul_ps(bv, bv));
        }
    }
    alignas(kAccAlign) float dot[kLanes], na[kLanes], nb[kLanes];
    _mm_storeu_ps(dot, d0);
    _mm_storeu_ps(dot + 4, d1);
    _mm_storeu_ps(dot + 8, d2);
    _mm_storeu_ps(dot + 12, d3);
    _mm_storeu_ps(na, p0);
    _mm_storeu_ps(na + 4, p1);
    _mm_storeu_ps(na + 8, p2);
    _mm_storeu_ps(na + 12, p3);
    _mm_storeu_ps(nb, q0);
    _mm_storeu_ps(nb + 4, q1);
    _mm_storeu_ps(nb + 8, q2);
    _mm_storeu_ps(nb + 12, q3);
    TailCosine(a, b, i, n, dot, na, nb);
    return CosineFinish(Fold16(dot), Fold16(na), Fold16(nb));
}

float L2Sse2(const float *a, const float *b, size_t n) {
    return std::sqrt(SqL2Sse2(a, b, n));
}

    #if defined(HDBSCAN_HAS_TARGET_ATTR)
// -----------------------------------------------------------------------
//  AVX2 -- two ymm hold lanes 0-7 and 8-15.  Runtime-dispatched.
// -----------------------------------------------------------------------

HDBSCAN_TARGET("avx2")
float SqL2Avx2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallSqL2(a, b, n);
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(d1, d1));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm256_storeu_ps(acc, s0);
    _mm256_storeu_ps(acc + 8, s1);
    TailSqDiff(a, b, i, n, acc);
    return Fold16(acc);
}

HDBSCAN_TARGET("avx2")
float L1Avx2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallL1(a, b, n);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_add_ps(s0, _mm256_andnot_ps(sign, d0));
        s1 = _mm256_add_ps(s1, _mm256_andnot_ps(sign, d1));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm256_storeu_ps(acc, s0);
    _mm256_storeu_ps(acc + 8, s1);
    TailAbsDiff(a, b, i, n, acc);
    return Fold16(acc);
}

HDBSCAN_TARGET("avx2")
float CosineAvx2(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallCosine(a, b, n);
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m256 a0 = _mm256_loadu_ps(a + i), a1 = _mm256_loadu_ps(a + i + 8);
        const __m256 b0 = _mm256_loadu_ps(b + i), b1 = _mm256_loadu_ps(b + i + 8);
        d0 = _mm256_add_ps(d0, _mm256_mul_ps(a0, b0));
        d1 = _mm256_add_ps(d1, _mm256_mul_ps(a1, b1));
        p0 = _mm256_add_ps(p0, _mm256_mul_ps(a0, a0));
        p1 = _mm256_add_ps(p1, _mm256_mul_ps(a1, a1));
        q0 = _mm256_add_ps(q0, _mm256_mul_ps(b0, b0));
        q1 = _mm256_add_ps(q1, _mm256_mul_ps(b1, b1));
    }
    alignas(kAccAlign) float dot[kLanes], na[kLanes], nb[kLanes];
    _mm256_storeu_ps(dot, d0);
    _mm256_storeu_ps(dot + 8, d1);
    _mm256_storeu_ps(na, p0);
    _mm256_storeu_ps(na + 8, p1);
    _mm256_storeu_ps(nb, q0);
    _mm256_storeu_ps(nb + 8, q1);
    TailCosine(a, b, i, n, dot, na, nb);
    return CosineFinish(Fold16(dot), Fold16(na), Fold16(nb));
}

float L2Avx2(const float *a, const float *b, size_t n) {
    return std::sqrt(SqL2Avx2(a, b, n));
}

// -----------------------------------------------------------------------
//  AVX-512 -- one zmm holds all sixteen lanes, which is why kLanes is 16.
//  Targets avx512f only, so this also covers Skylake-X.
// -----------------------------------------------------------------------

HDBSCAN_TARGET("avx512f")
float SqL2Avx512(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallSqL2(a, b, n);
    __m512 s = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s = _mm512_add_ps(s, _mm512_mul_ps(d, d));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm512_storeu_ps(acc, s);
    TailSqDiff(a, b, i, n, acc);
    return Fold16(acc);
}

HDBSCAN_TARGET("avx512f")
float L1Avx512(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallL1(a, b, n);
    __m512 s = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        // _mm512_abs_ps is AVX512F; the DQ-only andnot_ps is deliberately avoided.
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s = _mm512_add_ps(s, _mm512_abs_ps(d));
    }
    alignas(kAccAlign) float acc[kLanes];
    _mm512_storeu_ps(acc, s);
    TailAbsDiff(a, b, i, n, acc);
    return Fold16(acc);
}

HDBSCAN_TARGET("avx512f")
float CosineAvx512(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallCosine(a, b, n);
    __m512 d = _mm512_setzero_ps();
    __m512 p = _mm512_setzero_ps();
    __m512 q = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const __m512 av = _mm512_loadu_ps(a + i);
        const __m512 bv = _mm512_loadu_ps(b + i);
        d = _mm512_add_ps(d, _mm512_mul_ps(av, bv));
        p = _mm512_add_ps(p, _mm512_mul_ps(av, av));
        q = _mm512_add_ps(q, _mm512_mul_ps(bv, bv));
    }
    alignas(kAccAlign) float dot[kLanes], na[kLanes], nb[kLanes];
    _mm512_storeu_ps(dot, d);
    _mm512_storeu_ps(na, p);
    _mm512_storeu_ps(nb, q);
    TailCosine(a, b, i, n, dot, na, nb);
    return CosineFinish(Fold16(dot), Fold16(na), Fold16(nb));
}

float L2Avx512(const float *a, const float *b, size_t n) {
    return std::sqrt(SqL2Avx512(a, b, n));
}

    #endif // HDBSCAN_HAS_TARGET_ATTR
#endif     // HDBSCAN_X86_64

// ===========================================================================
//  NEON -- baseline on aarch64.  Four registers, same split as SSE2.
// ===========================================================================
#if defined(HDBSCAN_NEON)

float SqL2Neon(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallSqL2(a, b, n);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        // vmulq + vaddq rather than vmlaq: vmlaq fuses into FMLA on aarch64.
        s0 = vaddq_f32(s0, vmulq_f32(d0, d0));
        s1 = vaddq_f32(s1, vmulq_f32(d1, d1));
        s2 = vaddq_f32(s2, vmulq_f32(d2, d2));
        s3 = vaddq_f32(s3, vmulq_f32(d3, d3));
    }
    alignas(kAccAlign) float acc[kLanes];
    vst1q_f32(acc, s0);
    vst1q_f32(acc + 4, s1);
    vst1q_f32(acc + 8, s2);
    vst1q_f32(acc + 12, s3);
    TailSqDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float L1Neon(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallL1(a, b, n);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        s0 = vaddq_f32(s0, vabdq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        s1 = vaddq_f32(s1, vabdq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
        s2 = vaddq_f32(s2, vabdq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
        s3 = vaddq_f32(s3, vabdq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    alignas(kAccAlign) float acc[kLanes];
    vst1q_f32(acc, s0);
    vst1q_f32(acc + 4, s1);
    vst1q_f32(acc + 8, s2);
    vst1q_f32(acc + 12, s3);
    TailAbsDiff(a, b, i, n, acc);
    return Fold16(acc);
}

float CosineNeon(const float *a, const float *b, size_t n) {
    if (n < kLanes) return SmallCosine(a, b, n);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
    float32x4_t p0 = vdupq_n_f32(0.0f), p1 = vdupq_n_f32(0.0f);
    float32x4_t p2 = vdupq_n_f32(0.0f), p3 = vdupq_n_f32(0.0f);
    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
    float32x4_t q2 = vdupq_n_f32(0.0f), q3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        {
            const float32x4_t av = vld1q_f32(a + i), bv = vld1q_f32(b + i);
            d0 = vaddq_f32(d0, vmulq_f32(av, bv));
            p0 = vaddq_f32(p0, vmulq_f32(av, av));
            q0 = vaddq_f32(q0, vmulq_f32(bv, bv));
        }
        {
            const float32x4_t av = vld1q_f32(a + i + 4), bv = vld1q_f32(b + i + 4);
            d1 = vaddq_f32(d1, vmulq_f32(av, bv));
            p1 = vaddq_f32(p1, vmulq_f32(av, av));
            q1 = vaddq_f32(q1, vmulq_f32(bv, bv));
        }
        {
            const float32x4_t av = vld1q_f32(a + i + 8), bv = vld1q_f32(b + i + 8);
            d2 = vaddq_f32(d2, vmulq_f32(av, bv));
            p2 = vaddq_f32(p2, vmulq_f32(av, av));
            q2 = vaddq_f32(q2, vmulq_f32(bv, bv));
        }
        {
            const float32x4_t av = vld1q_f32(a + i + 12), bv = vld1q_f32(b + i + 12);
            d3 = vaddq_f32(d3, vmulq_f32(av, bv));
            p3 = vaddq_f32(p3, vmulq_f32(av, av));
            q3 = vaddq_f32(q3, vmulq_f32(bv, bv));
        }
    }
    alignas(kAccAlign) float dot[kLanes], na[kLanes], nb[kLanes];
    vst1q_f32(dot, d0);
    vst1q_f32(dot + 4, d1);
    vst1q_f32(dot + 8, d2);
    vst1q_f32(dot + 12, d3);
    vst1q_f32(na, p0);
    vst1q_f32(na + 4, p1);
    vst1q_f32(na + 8, p2);
    vst1q_f32(na + 12, p3);
    vst1q_f32(nb, q0);
    vst1q_f32(nb + 4, q1);
    vst1q_f32(nb + 8, q2);
    vst1q_f32(nb + 12, q3);
    TailCosine(a, b, i, n, dot, na, nb);
    return CosineFinish(Fold16(dot), Fold16(na), Fold16(nb));
}

float L2Neon(const float *a, const float *b, size_t n) {
    return std::sqrt(SqL2Neon(a, b, n));
}

#endif // HDBSCAN_NEON

// ===========================================================================
//  Runtime selection
// ===========================================================================

struct KernelSet {
    DistFn euclidean;
    DistFn sqeuclidean;
    DistFn cosine;
    DistFn l1;
    const char *name;
};

// Kernel families, widest last.
enum Level { kScalar = 0, kSse2 = 1, kNeon = 1, kAvx2 = 2, kAvx512 = 3 };

// AVX-512 is deliberately NOT the default.  Measured on Zen 5 (16C/32T), 512-bit
// code is a ~18% win on cosine -- which does 3 multiplies and 3 adds per lane --
// but a ~10% *loss* on euclidean and l1, which are memory-bound enough that the
// wider vectors buy nothing and the power/clock cost shows up instead.  Euclidean
// is the default metric and the one used on L2-normalised embeddings, so the
// default stays at AVX2 and 512-bit is opt-in.
constexpr int kDefaultLevel = kAvx2;

// DUCKDB_HDBSCAN_SIMD selects the family: "scalar", "sse2", "neon", "avx2",
// "avx512".  The request is clamped to what the host actually supports, so
// asking for avx512 on a machine without it degrades rather than fails, and it
// is safe to set globally.  Anything unrecognised falls back to the default.
int RequestedLevel() {
    const char *env = std::getenv("DUCKDB_HDBSCAN_SIMD");
    if (env == nullptr || env[0] == '\0') return kDefaultLevel;
    const std::string want(env);
    if (want == "scalar") return kScalar;
    if (want == "sse2" || want == "neon") return kSse2;
    if (want == "avx2") return kAvx2;
    if (want == "avx512") return kAvx512;
    return kDefaultLevel;
}

KernelSet SelectKernels() {
    const int cap = RequestedLevel();
#if defined(HDBSCAN_X86_64) && defined(HDBSCAN_HAS_TARGET_ATTR)
    if (cap >= 3 && __builtin_cpu_supports("avx512f")) {
        return KernelSet{L2Avx512, SqL2Avx512, CosineAvx512, L1Avx512, "avx512"};
    }
    if (cap >= 2 && __builtin_cpu_supports("avx2")) {
        return KernelSet{L2Avx2, SqL2Avx2, CosineAvx2, L1Avx2, "avx2"};
    }
#endif
#if defined(HDBSCAN_X86_64)
    if (cap >= 1) {
        return KernelSet{L2Sse2, SqL2Sse2, CosineSse2, L1Sse2, "sse2"};
    }
#elif defined(HDBSCAN_NEON)
    if (cap >= 1) {
        return KernelSet{L2Neon, SqL2Neon, CosineNeon, L1Neon, "neon"};
    }
#endif
    return KernelSet{L2Scalar, SqL2Scalar, CosineScalar, L1Scalar, "scalar"};
}

// Function-local static: thread-safe initialisation, and KernelSet is trivially
// destructible so nothing runs at dlclose time.
const KernelSet &Kernels() {
    static const KernelSet k = SelectKernels();
    return k;
}

} // namespace

// ---------------------------------------------------------------------------

Metric ParseMetric(const std::string &metric) {
    if (metric == "euclidean") return Metric::Euclidean;
    if (metric == "sqeuclidean") return Metric::SqEuclidean;
    if (metric == "cosine") return Metric::Cosine;
    if (metric == "l1") return Metric::L1;
    throw std::invalid_argument("Unknown distance metric: " + metric);
}

DistFn ResolveDist(Metric metric) noexcept {
    const KernelSet &k = Kernels();
    switch (metric) {
    case Metric::SqEuclidean:
        return k.sqeuclidean;
    case Metric::Cosine:
        return k.cosine;
    case Metric::L1:
        return k.l1;
    case Metric::Euclidean:
    default:
        return k.euclidean;
    }
}

DistFn ResolveDist(const std::string &metric) {
    return ResolveDist(ParseMetric(metric));
}

const char *SimdKernelName() noexcept {
    return Kernels().name;
}

float DistSquaredL2(const float *a, const float *b, size_t n) {
    return Kernels().sqeuclidean(a, b, n);
}

float DistL2(const float *a, const float *b, size_t n) {
    return Kernels().euclidean(a, b, n);
}

float DistCosine(const float *a, const float *b, size_t n) {
    return Kernels().cosine(a, b, n);
}

float DistL1(const float *a, const float *b, size_t n) {
    return Kernels().l1(a, b, n);
}

float NormL2(const float *a, size_t n) {
    // Called once per vector by l2_normalize, never inside an O(m^2) loop.
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * a[i];
    }
    return std::sqrt(acc);
}

float ComputeDist(const float *a, const float *b, size_t n, const std::string &metric) {
    return ResolveDist(metric)(a, b, n);
}

} // namespace duckdb_hdbscan
