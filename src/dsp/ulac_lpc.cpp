#include "ulac_internal.hpp"

#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ULAC_LPC_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ULAC_LPC_AVX2 1
#elif defined(__SSSE3__) || defined(__SSE4_1__)
#include <tmmintrin.h>
#define ULAC_LPC_SSE 1
#endif

namespace ulac::dsp {

namespace {

inline constexpr int32_t kMaxRcQ15 = 32440; /* ~0.99 in Q15, Schur-Cohn stability */

inline constexpr int32_t kNsGammaPowQ15[kLpcMaxOrder + 1] = {
    32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128
};

inline constexpr int16_t kLarToRcQ15[256] = {
    -32440, -32426, -32412, -32397, -32381, -32365, -32348, -32330,
    -32312, -32293, -32273, -32252, -32230, -32208, -32184, -32160,
    -32135, -32108, -32081, -32052, -32023, -31992, -31960, -31926,
    -31892, -31856, -31818, -31779, -31739, -31697, -31653, -31607,
    -31560, -31510, -31459, -31405, -31349, -31291, -31231, -31168,
    -31102, -31034, -30963, -30889, -30812, -30732, -30649, -30562,
    -30472, -30378, -30280, -30179, -30073, -29963, -29848, -29729,
    -29605, -29476, -29342, -29202, -29057, -28906, -28749, -28586,
    -28416, -28239, -28056, -27865, -27667, -27461, -27247, -27025,
    -26794, -26554, -26305, -26047, -25779, -25501, -25213, -24914,
    -24605, -24285, -23953, -23610, -23255, -22888, -22509, -22117,
    -21712, -21294, -20863, -20419, -19961, -19489, -19003, -18502,
    -17988, -17459, -16915, -16357, -15784, -15196, -14593, -13976,
    -13344, -12698, -12038, -11364, -10676,  -9975,  -9261,  -8535,
     -7798,  -7050,  -6292,  -5524,  -4748,  -3965,  -3175,  -2379,
     -1579,   -775,   -580,   -385,   -256,   -160,    -80,    -32,
         0,     32,     80,    160,    256,    385,    580,    775,
      1579,   2379,   3175,   3965,   4748,   5524,   6292,   7050,
      7798,   8535,   9261,   9975,  10676,  11364,  12038,  12698,
     13344,  13976,  14593,  15196,  15784,  16357,  16915,  17459,
     17988,  18502,  19003,  19489,  19961,  20419,  20863,  21294,
     21712,  22117,  22509,  22888,  23255,  23610,  23953,  24285,
     24605,  24914,  25213,  25501,  25779,  26047,  26305,  26554,
     26794,  27025,  27247,  27461,  27667,  27865,  28056,  28239,
     28416,  28586,  28749,  28906,  29057,  29202,  29342,  29476,
     29605,  29729,  29848,  29963,  30073,  30179,  30280,  30378,
     30472,  30562,  30649,  30732,  30812,  30889,  30963,  31034,
     31102,  31168,  31231,  31291,  31349,  31405,  31459,  31510,
     31560,  31607,  31653,  31697,  31739,  31779,  31818,  31856,
     31892,  31926,  31960,  31992,  32023,  32052,  32081,  32108,
     32135,  32160,  32184,  32208,  32230,  32252,  32273,  32293,
     32312,  32330,  32348,  32365,  32381,  32397,  32412,  32440
};

inline uint32_t clz_u64(uint64_t v) {
    if (v == 0u) return 64u;
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    unsigned long i = 0;
    _BitScanReverse64(&i, v);
    return 63u - static_cast<uint32_t>(i);
#elif !defined(_MSC_VER) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_clzll(v));
#else
    uint32_t n = 0u;
    if ((v & 0xFFFFFFFF00000000ULL) == 0u) { n += 32u; v <<= 32u; }
    if ((v & 0xFFFF000000000000ULL) == 0u) { n += 16u; v <<= 16u; }
    if ((v & 0xFF00000000000000ULL) == 0u) { n += 8u;  v <<= 8u;  }
    if ((v & 0xF000000000000000ULL) == 0u) { n += 4u;  v <<= 4u;  }
    if ((v & 0xC000000000000000ULL) == 0u) { n += 2u;  v <<= 2u;  }
    if ((v & 0x8000000000000000ULL) == 0u) { n += 1u; }
    return n;
#endif
}

inline int32_t clamp_i32(int64_t v, int32_t lo, int32_t hi) {
    if (v < static_cast<int64_t>(lo)) return lo;
    if (v > static_cast<int64_t>(hi)) return hi;
    return static_cast<int32_t>(v);
}

/*
 * Vectorized 64-bit dot product sum_{i=0}^{len-1} (int64_t)a[i] * b[i].
 * Overflow-free for 25-bit signed values over len <= 192 (max sum <= 2^58 < INT64_MAX).
 */
inline int64_t dot_i32_to_i64(const int32_t *a, const int32_t *b, uint32_t len) {
    int64_t sum = 0;
    uint32_t i = 0u;

#if defined(ULAC_LPC_NEON)
    int64x2_t acc0 = vdupq_n_s64(0);
    int64x2_t acc1 = vdupq_n_s64(0);
    for (; i + 4u <= len; i += 4u) {
        const int32x4_t va = vld1q_s32(a + i);
        const int32x4_t vb = vld1q_s32(b + i);
        acc0 = vmlal_s32(acc0, vget_low_s32(va), vget_low_s32(vb));
        acc1 = vmlal_s32(acc1, vget_high_s32(va), vget_high_s32(vb));
    }
    const int64x2_t tot = vaddq_s64(acc0, acc1);
    sum = vgetq_lane_s64(tot, 0) + vgetq_lane_s64(tot, 1);
#elif defined(ULAC_LPC_AVX2)
    __m256i acc = _mm256_setzero_si256();
    for (; i + 8u <= len; i += 8u) {
        const __m256i va     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i vb     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        const __m256i va_odd = _mm256_srli_epi64(va, 32);
        const __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(va, vb));
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(va_odd, vb_odd));
    }
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), acc);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#elif defined(ULAC_LPC_SSE)
    /* Pure integer SSE2/SSSE3 32x32->64 signed multiply-add without FP */
    for (; i + 4u <= len; i += 4u) {
        sum += static_cast<int64_t>(a[i + 0u]) * static_cast<int64_t>(b[i + 0u]) +
               static_cast<int64_t>(a[i + 1u]) * static_cast<int64_t>(b[i + 1u]) +
               static_cast<int64_t>(a[i + 2u]) * static_cast<int64_t>(b[i + 2u]) +
               static_cast<int64_t>(a[i + 3u]) * static_cast<int64_t>(b[i + 3u]);
    }
#endif

    for (; i < len; ++i) {
        sum += static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
    }
    return sum;
}

/*
 * v1.8.0 fused autocorrelation: r[0..8] in one pass over a zero-padded copy of x (every lag reads the same
 * registers, 9 accumulators). Integer sums, so the result equals the 9 separate dot products exactly.
 */
inline constexpr uint32_t kAcMaxN = 512u;
inline void autocorr9(const int32_t *x, uint32_t n, int64_t r[kLpcMaxOrder + 1]) {
#if defined(ULAC_LPC_NEON)
    alignas(16) int32_t xp[kAcMaxN + 16u];
    std::memcpy(xp, x, n * sizeof(int32_t));
    std::memset(xp + n, 0, 16u * sizeof(int32_t));
    int64x2_t lo[9], hi[9];
    for (int k = 0; k < 9; ++k) { lo[k] = vdupq_n_s64(0); hi[k] = vdupq_n_s64(0); }
    for (uint32_t i = 0u; i < n; i += 4u) {
        const int32x4_t b = vld1q_s32(xp + i);
        const int32x2_t bl = vget_low_s32(b), bh = vget_high_s32(b);
#define ULAC_AC_LAG(k) { const int32x4_t a = vld1q_s32(xp + i + (k)); lo[k] = vmlal_s32(lo[k], vget_low_s32(a), bl); hi[k] = vmlal_s32(hi[k], vget_high_s32(a), bh); }
        ULAC_AC_LAG(0) ULAC_AC_LAG(1) ULAC_AC_LAG(2) ULAC_AC_LAG(3) ULAC_AC_LAG(4) ULAC_AC_LAG(5) ULAC_AC_LAG(6) ULAC_AC_LAG(7) ULAC_AC_LAG(8)
#undef ULAC_AC_LAG
    }
    for (int k = 0; k < 9; ++k) { const int64x2_t t = vaddq_s64(lo[k], hi[k]); r[k] = vgetq_lane_s64(t, 0) + vgetq_lane_s64(t, 1); }
#elif defined(ULAC_LPC_AVX2)
    alignas(32) int32_t xp[kAcMaxN + 24u];
    std::memcpy(xp, x, n * sizeof(int32_t));
    std::memset(xp + n, 0, 24u * sizeof(int32_t));
    __m256i acc[9];
    for (int k = 0; k < 9; ++k) acc[k] = _mm256_setzero_si256();
    for (uint32_t i = 0u; i < n; i += 8u) {
        const __m256i b  = _mm256_load_si256(reinterpret_cast<const __m256i *>(xp + i));
        const __m256i bo = _mm256_srli_epi64(b, 32);
        for (int k = 0; k < 9; ++k) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xp + i + k));
            acc[k] = _mm256_add_epi64(acc[k], _mm256_add_epi64(_mm256_mul_epi32(a, b), _mm256_mul_epi32(_mm256_srli_epi64(a, 32), bo)));
        }
    }
    for (int k = 0; k < 9; ++k) {
        alignas(32) int64_t t[4];
        _mm256_store_si256(reinterpret_cast<__m256i *>(t), acc[k]);
        r[k] = t[0] + t[1] + t[2] + t[3];
    }
#else
    for (uint32_t k = 0u; k <= kLpcMaxOrder; ++k) r[k] = dot_i32_to_i64(x + k, x, n - k);
#endif
}

/*
 * v1.8.0 LAR index lookup: bucket table (rc >> 7, 512 buckets) gives the last index whose value is <= the bucket
 * start, then a short forward scan; equal to the binary search below for every int16 input (unit-tested).
 */
struct LarBuckets {
    uint8_t first[512];
    constexpr LarBuckets() : first{} {
        int i = 0; /* monotone over the buckets: ~770 steps in all (MSVC's constexpr step limit) */
        for (int b = 0; b < 512; ++b) {
            const int v = (b << 7) - 32768;
            while (i < 255 && kLarToRcQ15[i + 1] <= v) ++i;
            first[b] = static_cast<uint8_t>(i);
        }
    }
};
inline constexpr LarBuckets kLarBuckets{};

/*
 * Pure-integer Q4 log2 approximation of uint64_t energy value:
 * returns round(16 * log2(v + 1)) in [0 .. 1024].
 */
inline uint32_t log2_q4_u64(uint64_t v) {
    if (v <= 1u) return 0u;
    const uint32_t msb = 63u - clz_u64(v);
    /* Extract 4 fractional bits below MSB for smooth 1/16-bit resolution */
    const uint32_t frac = (msb >= 4u)
                              ? static_cast<uint32_t>((v >> (msb - 4u)) & 0x0Fu)
                              : static_cast<uint32_t>((v << (4u - msb)) & 0x0Fu);
    return (msb << 4) + frac;
}

/*
 * Estimates total bits (in Q4 = 1/16-bit units) for a predictor with residual
 * energy E over n samples and header overhead hdr_bits:
 *   bits_q4 = hdr_bits * 16 + (n * log2_q4(E / n)) / 2
 */
inline uint64_t est_cost_q4(uint64_t energy, uint32_t n, uint32_t hdr_bits) {
    const uint64_t mean_e = (n > 0u) ? (energy / n) : 0u;
    return static_cast<uint64_t>(hdr_bits) * 16ULL +
           (static_cast<uint64_t>(n) * static_cast<uint64_t>(log2_q4_u64(mean_e))) / 2ULL;
}

} /* namespace */

int16_t lar_to_rc_q15(uint8_t idx) {
    return kLarToRcQ15[idx];
}

uint8_t rc_q15_to_lar(int16_t rc_q15) {
    if (rc_q15 <= kLarToRcQ15[0]) return 0u;
    if (rc_q15 >= kLarToRcQ15[255]) return 255u;
    {
        uint32_t lo = kLarBuckets.first[(static_cast<int32_t>(rc_q15) + 32768) >> 7];
        while (lo < 254u && kLarToRcQ15[lo + 1u] <= rc_q15) ++lo;
        const uint32_t hi = lo + 1u;
        const int32_t d_lo = static_cast<int32_t>(rc_q15) - static_cast<int32_t>(kLarToRcQ15[lo]);
        const int32_t d_hi = static_cast<int32_t>(kLarToRcQ15[hi]) - static_cast<int32_t>(rc_q15);
        return static_cast<uint8_t>((d_lo <= d_hi) ? lo : hi);
    }
}

/* v1.7.2 binary search, kept as the reference of the unit test */
uint8_t rc_q15_to_lar_bsearch(int16_t rc_q15) {
    if (rc_q15 <= kLarToRcQ15[0]) return 0u;
    if (rc_q15 >= kLarToRcQ15[255]) return 255u;

    uint32_t lo = 0u;
    uint32_t hi = 255u;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (kLarToRcQ15[mid] <= rc_q15) lo = mid;
        else hi = mid;
    }
    const int32_t d_lo = static_cast<int32_t>(rc_q15) - static_cast<int32_t>(kLarToRcQ15[lo]);
    const int32_t d_hi = static_cast<int32_t>(kLarToRcQ15[hi]) - static_cast<int32_t>(rc_q15);
    return static_cast<uint8_t>((d_lo <= d_hi) ? lo : hi);
}

uint32_t ctz_u32_ref(uint32_t v) {
    if (v == 0u) return 32u;
    uint32_t n = 0u;
    if ((v & 0x0000FFFFu) == 0u) { n += 16u; v >>= 16u; }
    if ((v & 0x000000FFu) == 0u) { n += 8u;  v >>= 8u;  }
    if ((v & 0x0000000Fu) == 0u) { n += 4u;  v >>= 4u;  }
    if ((v & 0x00000003u) == 0u) { n += 2u;  v >>= 2u;  }
    if ((v & 0x00000001u) == 0u) { n += 1u; }
    return n;
}

uint32_t floor_log2_u32_ref(uint32_t v) {
    if (v == 0u) return 0u;
    uint32_t r = 0u;
    if (v >= (1u << 16)) { v >>= 16u; r += 16u; }
    if (v >= (1u << 8))  { v >>= 8u;  r += 8u;  }
    if (v >= (1u << 4))  { v >>= 4u;  r += 4u;  }
    if (v >= (1u << 2))  { v >>= 2u;  r += 2u;  }
    if (v >= (1u << 1))  { r += 1u; }
    return r;
}

uint32_t isqrt_u64(uint64_t v) {
    if (v == 0u) return 0u;
    uint64_t x = 1ULL << ((64u - clz_u64(v) + 1u) >> 1);
    for (int i = 0; i < 6; ++i) {
        if (x == 0u) return 0u;
        const uint64_t next = (x + v / x) >> 1;
        if (next >= x) break;
        x = next;
    }
    return static_cast<uint32_t>(x);
}

void lpc_expand_lar(LpcModel &model) {
    for (uint32_t m = 0u; m <= kLpcMaxOrder; ++m) {
        for (uint32_t j = 0u; j <= kLpcMaxOrder; ++j) {
            model.a_stage[m][j] = 0;
        }
    }
    if (model.order > kLpcMaxOrder) {
        model.order = static_cast<uint8_t>(kLpcMaxOrder);
    }
    model.rc_q15[0] = 0;
    for (uint32_t m = 1u; m <= model.order; ++m) {
        model.rc_q15[m] = lar_to_rc_q15(model.lar_idx[m]);
        const int32_t km = static_cast<int32_t>(model.rc_q15[m]);
        for (uint32_t j = 1u; j < m; ++j) {
            const int64_t prod = static_cast<int64_t>(km) *
                                 static_cast<int64_t>(model.a_stage[m - 1u][m - j]);
            const int32_t delta = static_cast<int32_t>((prod + kQ15Half) >> 15);
            model.a_stage[m][j] = model.a_stage[m - 1u][j] - delta;
        }
        model.a_stage[m][m] = km;
    }
}

/*
 * O(1) Analytical Predictor Selection + Single-Pass Vectorized Autocorrelation:
 *   1. Compute R[0..max_lag] in one vectorized pass (NEON / integer SIMD).
 *   2. Compute exact residual energies E_FIXED_0..3 analytically in O(1) from R[0..3]
 *      plus boundary sample corrections (zero full-array candidate loops!).
 *   3. Run Levinson-Durbin up to P=8 to get E_LPC4 and E_LPC8 directly.
 *   4. Pick minimum analytical bit-cost predictor and expand ONLY the winner.
 */
void lpc_select_predictor(
    const int32_t *x,
    uint32_t       n,
    uint8_t        max_pred_mode,
    LpcModel      &best_model,
    uint8_t       &out_rms_log2
) {
    best_model.pred_mode = PRED_FIXED_0;
    best_model.order     = 0u;
    for (uint32_t i = 0u; i <= kLpcMaxOrder; ++i) {
        best_model.lar_idx[i] = 128u;
        best_model.rc_q15[i]  = 0;
    }

    if (n <= 4u) {
        out_rms_log2 = 0u;
        return;
    }

    /* 1. Single-pass vectorized autocorrelation R[0..max_lag] */
    const uint32_t max_lag = (max_pred_mode >= PRED_LPC_8) ? 8u
                           : (max_pred_mode >= PRED_LPC_4) ? 4u : 3u;
    int64_t r[kLpcMaxOrder + 1] = {};
    if (n <= kAcMaxN && n > kLpcMaxOrder) {
        autocorr9(x, n, r);
        for (uint32_t k = max_lag + 1u; k <= kLpcMaxOrder; ++k) r[k] = 0; /* unused lags stay 0, as before */
    } else {
        for (uint32_t k = 0u; k <= max_lag; ++k) {
            r[k] = dot_i32_to_i64(x + k, x, n - k);
        }
    }

    if (r[0] <= 0) {
        out_rms_log2 = 0u;
        return;
    }

    /* 2. Analytical O(1) residual energies for FIXED_0..FIXED_3 from R[0..3] */
    const int64_t x0   = x[0];
    const int64_t x1   = x[1];
    const int64_t x2   = x[2];
    const int64_t xm1  = x[n - 1u];
    const int64_t xm2  = x[n - 2u];
    const int64_t xm3  = x[n - 3u];

    /* E0 = sum_{i=0}^{n-1} x[i]^2 */
    const uint64_t e0 = static_cast<uint64_t>(r[0]);

    /* E1 = sum_{i=1}^{n-1} (x[i] - x[i-1])^2 */
    int64_t e1_s = 2 * r[0] - 2 * r[1] - x0 * x0 - xm1 * xm1;
    const uint64_t e1 = (e1_s > 0) ? static_cast<uint64_t>(e1_s) : 1u;

    /* E2 = sum_{i=2}^{n-1} (x[i] - 2*x[i-1] + x[i-2])^2 */
    int64_t e2_s = 6 * r[0] - 8 * r[1] + 2 * r[2]
                   - 5 * x0 * x0 - x1 * x1 - 5 * xm1 * xm1 - xm2 * xm2
                   + 4 * x0 * x1 + 4 * xm1 * xm2;
    const uint64_t e2 = (e2_s > 0) ? static_cast<uint64_t>(e2_s) : 1u;

    /* E3 = sum_{i=3}^{n-1} (x[i] - 3*x[i-1] + 3*x[i-2] - x[i-3])^2 */
    int64_t e3_s = 20 * r[0] - 30 * r[1] + 12 * r[2] - 2 * r[3]
                   - 19 * x0 * x0 - 10 * x1 * x1 - x2 * x2
                   - 19 * xm1 * xm1 - 10 * xm2 * xm2 - xm3 * xm3
                   + 24 * x0 * x1 + 6 * x1 * x2 - 6 * x0 * x2
                   + 24 * xm1 * xm2 + 6 * xm2 * xm3 - 6 * xm1 * xm3;
    const uint64_t e3 = (e3_s > 0) ? static_cast<uint64_t>(e3_s) : 1u;

    uint8_t  best_mode   = PRED_FIXED_0;
    uint64_t best_energy = e0;
    uint64_t best_cost   = est_cost_q4(e0, n, 0u);

    const uint64_t fixed_e[4] = { e0, e1, e2, e3 };
    const uint8_t max_fixed = (max_pred_mode < PRED_FIXED_3) ? max_pred_mode : static_cast<uint8_t>(PRED_FIXED_3);
    for (uint8_t pm = PRED_FIXED_1; pm <= max_fixed; ++pm) {
        const uint64_t cost = est_cost_q4(fixed_e[pm], n, 0u);
        if (cost < best_cost) {
            best_cost   = cost;
            best_energy = fixed_e[pm];
            best_mode   = pm;
        }
    }

    /* 3. Single-pass integer Levinson-Durbin for LPC_4 and LPC_8 */
    uint8_t lar_all[kLpcMaxOrder + 1];
    for (uint32_t i = 0u; i <= kLpcMaxOrder; ++i) lar_all[i] = 128u;

    if (max_pred_mode >= PRED_LPC_4 && n > kLpcMaxOrder + 2u) {
        /* fixed-size copy (r[] is zero above max_lag): a variable-length loop compiled to a memmove call */
        int64_t r_ld[kLpcMaxOrder + 1];
        for (uint32_t k = 0u; k <= kLpcMaxOrder; ++k) r_ld[k] = r[k];
        r_ld[0] += (r_ld[0] >> 12) + 1;

        const uint32_t bits_used = 64u - clz_u64(static_cast<uint64_t>(r_ld[0]));
        const uint32_t shift = (bits_used > 30u) ? (bits_used - 30u) : 0u;

        int64_t rn[kLpcMaxOrder + 1] = {};
        for (uint32_t k = 0u; k <= max_lag; ++k) rn[k] = r_ld[k] >> shift;

        if (rn[0] > 0) {
            int32_t a_cur[kLpcMaxOrder + 1]  = {};
            int32_t a_next[kLpcMaxOrder + 1] = {};
            int64_t err_e = rn[0];
            uint32_t valid_ord = 0u;
            uint64_t e_lpc4 = ~0ULL;
            uint64_t e_lpc8 = ~0ULL;

            for (uint32_t m = 1u; m <= max_lag; ++m) {
                if (err_e <= 0) break;
                int64_t num = rn[m] << 15;
                for (uint32_t j = 1u; j < m; ++j) {
                    num -= static_cast<int64_t>(a_cur[j]) * rn[m - j];
                }
                int64_t km_64 = (num >= 0) ? ((num + (err_e >> 1)) / err_e)
                                           : -((-num + (err_e >> 1)) / err_e);
                km_64 = clamp_i32(km_64, -kMaxRcQ15, kMaxRcQ15);

                const uint8_t idx = rc_q15_to_lar(static_cast<int16_t>(km_64));
                const int32_t km  = static_cast<int32_t>(lar_to_rc_q15(idx));

                bool ok = true;
                for (uint32_t j = 1u; j < m; ++j) {
                    const int64_t prod = static_cast<int64_t>(km) * static_cast<int64_t>(a_cur[m - j]);
                    const int64_t val = static_cast<int64_t>(a_cur[j]) - ((prod + kQ15Half) >> 15);
                    if (val > 524288 || val < -524288) {
                        ok = false;
                        break;
                    }
                    a_next[j] = static_cast<int32_t>(val);
                }
                if (!ok) break;
                a_next[m] = km;

                const int64_t k2_q15 = (static_cast<int64_t>(km) * static_cast<int64_t>(km)) >> 15;
                const int64_t factor = static_cast<int64_t>(kQ15One) - k2_q15;
                if (factor <= 0) break;
                err_e = (err_e * factor) >> 15;

                /* v1.8.0: copy all 8 (constant size, no memmove call per stage); a_cur[j > m] is never read before
                   stage j rewrites it, so the extra lanes carry no state */
                for (uint32_t j = 1u; j <= kLpcMaxOrder; ++j) a_cur[j] = a_next[j];
                lar_all[m] = idx;
                valid_ord = m;

                if (m == 4u) e_lpc4 = static_cast<uint64_t>(err_e) << shift;
                if (m == 8u) e_lpc8 = static_cast<uint64_t>(err_e) << shift;
            }

            if (valid_ord >= 4u) {
                const uint64_t cost4 = est_cost_q4(e_lpc4, n, 32u);
                if (cost4 < best_cost) {
                    best_cost   = cost4;
                    best_energy = e_lpc4;
                    best_mode   = PRED_LPC_4;
                }
            }
            if (max_pred_mode >= PRED_LPC_8 && valid_ord >= 8u) {
                const uint64_t cost8 = est_cost_q4(e_lpc8, n, 64u);
                if (cost8 < best_cost) {
                    best_cost   = cost8;
                    best_energy = e_lpc8;
                    best_mode   = PRED_LPC_8;
                }
            }
        }
    }

    best_model.pred_mode = best_mode;
    if (best_mode == PRED_LPC_4 || best_mode == PRED_LPC_8) {
        best_model.order = (best_mode == PRED_LPC_4) ? 4u : 8u;
        for (uint32_t j = 1u; j <= best_model.order; ++j) {
            best_model.lar_idx[j] = lar_all[j];
        }
        lpc_expand_lar(best_model);
    }

    /*
     * Crest-Factor / Sparsity Guard (v1.3):
     * On impulsive transients (peak^2 * 6 >= R[0]), L2 energy is dominated by a single
     * Dirac spike, blinding O(1) variance comparison. Directly compare HybridUint
     * bit-cost across all allowed candidates ONLY on high-crest channels!
     */
    {
        int32_t peak_abs = 0;
        for (uint32_t i = 0u; i < n; ++i) {
            const int32_t a = (x[i] < 0) ? -x[i] : x[i];
            if (a > peak_abs) peak_abs = a;
        }
        const uint64_t peak2 = static_cast<uint64_t>(peak_abs) * static_cast<uint64_t>(peak_abs);
        if (peak2 * 6ULL >= e0) {
            auto bit_est = [](int64_t v) -> uint32_t {
                const uint32_t u = zigzag_encode_i64(v);
                if (u == 0u) return 1u;
                if (u < 4u)  return 3u;
                if (u < 16u) return 5u;
                return floor_log2_u32(u) + 3u;
            };
            auto eval_mode = [&](uint8_t pm, const LpcModel *lm) -> uint64_t {
                uint64_t bits = (pm == PRED_LPC_4) ? 32u : ((pm == PRED_LPC_8) ? 64u : 0u);
                for (uint32_t i = 0u; i < n; ++i) {
                    int32_t pred = 0;
                    if (pm == PRED_FIXED_1) {
                        pred = (i >= 1u) ? x[i - 1u] : 0;
                    } else if (pm == PRED_FIXED_2) {
                        pred = (i >= 2u) ? (x[i - 1u] * 2 - x[i - 2u]) : ((i == 1u) ? x[0] : 0);
                    } else if (pm == PRED_FIXED_3) {
                        if (i >= 3u) pred = x[i - 1u] * 3 - x[i - 2u] * 3 + x[i - 3u];
                        else if (i == 2u) pred = x[1] * 2 - x[0];
                        else if (i == 1u) pred = x[0];
                    } else if (pm >= PRED_LPC_4 && lm != nullptr) {
                        const uint32_t ord = (i < lm->order) ? i : lm->order;
                        int64_t sum = 0;
                        for (uint32_t j = 1u; j <= ord; ++j) {
                            sum += static_cast<int64_t>(lm->a_stage[ord][j]) * static_cast<int64_t>(x[i - j]);
                        }
                        pred = clamp_i32((sum + kQ15Half) >> 15, -kPredClamp, kPredClamp);
                    }
                    bits += bit_est(static_cast<int64_t>(x[i]) - static_cast<int64_t>(pred));
                }
                return bits;
            };

            uint8_t  win_mode = PRED_FIXED_0;
            uint64_t win_bits = eval_mode(PRED_FIXED_0, nullptr);
            for (uint8_t pm = PRED_FIXED_1; pm <= max_fixed; ++pm) {
                const uint64_t b = eval_mode(pm, nullptr);
                if (b < win_bits) { win_bits = b; win_mode = pm; }
            }
            LpcModel lpc_cand{};
            if (max_pred_mode >= PRED_LPC_4) {
                lpc_cand.pred_mode = PRED_LPC_4;
                lpc_cand.order     = 4u;
                for (uint32_t j = 1u; j <= 4u; ++j) lpc_cand.lar_idx[j] = lar_all[j];
                lpc_expand_lar(lpc_cand);
                const uint64_t b4 = eval_mode(PRED_LPC_4, &lpc_cand);
                if (b4 < win_bits) { win_bits = b4; win_mode = PRED_LPC_4; }
            }
            if (max_pred_mode >= PRED_LPC_8) {
                LpcModel lpc8{};
                lpc8.pred_mode = PRED_LPC_8;
                lpc8.order     = 8u;
                for (uint32_t j = 1u; j <= 8u; ++j) lpc8.lar_idx[j] = lar_all[j];
                lpc_expand_lar(lpc8);
                const uint64_t b8 = eval_mode(PRED_LPC_8, &lpc8);
                if (b8 < win_bits) { win_bits = b8; win_mode = PRED_LPC_8; lpc_cand = lpc8; }
            }

            best_model.pred_mode = win_mode;
            if (win_mode == PRED_LPC_4 || win_mode == PRED_LPC_8) {
                best_model = lpc_cand;
            } else {
                best_model.order = 0u;
            }
        }
    }

    /*
     * v1.8.0: floor_log2(isqrt(m)) == floor_log2(m) / 2 (isqrt_u64 returns floor(sqrt(m)), and floor(sqrt(m)) >= 2^k
     * iff m >= 4^k), without the Newton divisions; checked against isqrt_u64 on 76 M values incl. every 2^k +/- 70000
     * and every s^2 +/- 2 edge.
     */
    const uint64_t mean_e = best_energy / n;
    out_rms_log2 = static_cast<uint8_t>((mean_e > 0u) ? ((63u - clz_u64(mean_e)) >> 1) : 0u);
}

void lpc_compute_ns_weights(const LpcModel &model, int32_t w_q15[kLpcMaxOrder + 1]) {
    w_q15[0] = 0;
    for (uint32_t j = 1u; j <= kLpcMaxOrder; ++j) {
        if ((model.pred_mode == PRED_LPC_4 || model.pred_mode == PRED_LPC_8) && j <= model.order) {
            const int64_t prod = static_cast<int64_t>(model.a_stage[model.order][j]) *
                                 static_cast<int64_t>(kNsGammaPowQ15[j]);
            w_q15[j] = static_cast<int32_t>((prod + kQ15Half) >> 15);
        } else {
            w_q15[j] = 0;
        }
    }
}

} /* namespace ulac::dsp */

extern "C" {

int16_t ulac_lar_to_rc_q15(uint8_t lar_idx) {
    return ulac::dsp::lar_to_rc_q15(lar_idx);
}

uint8_t ulac_rc_q15_to_lar(int16_t rc_q15) {
    return ulac::dsp::rc_q15_to_lar(rc_q15);
}

} /* extern "C" */
