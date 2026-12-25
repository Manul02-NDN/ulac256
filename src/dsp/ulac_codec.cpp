#include "ulac_internal.hpp"

#include <cstring>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ULAC_DEC_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ULAC_DEC_AVX2 1
#endif
#if !defined(__wasm__)
#include <atomic>
#include <thread>
#endif

namespace ulac::dsp {

namespace {

inline constexpr int32_t kNsFirstOrderGammaQ15 = 29491; /* 0.90 in Q15 */

/*
 * Step-dependent PNFF noise-shaping damping in Q15:
 *   s_ch <= 6:      32768 (full weight)
 *   7 <= s_ch <= 11: smooth ramp down
 *   s_ch >= 12:     0 (feedback off -> pure symmetric dead-zone quantizer)
 */
inline int32_t ns_damping_q15(uint8_t shift_s) {
    if (shift_s <= 6u) return 32768;
    switch (shift_s) {
        case 7u:  return 26214; /* 0.80 */
        case 8u:  return 19661; /* 0.60 */
        case 9u:  return 13107; /* 0.40 */
        case 10u: return 6554;  /* 0.20 */
        case 11u: return 3277;  /* 0.10 */
        default:  return 0;     /* >= 12: pure dead-zone quantizer */
    }
}

inline int frame_size_to_code(uint16_t frame_size) {
    switch (frame_size) {
        case 32u:  return 0;
        case 48u:  return 1;
        case 96u:  return 2;
        case 192u: return 3;
        case 24u:  return 4; /* v1.9.0: sub-ms 0.5 ms @ 48 kHz IEM frame (signaled via bit 6 of frame_q) */
        default:   return -1;
    }
}

inline uint16_t code_to_frame_size(uint8_t code) {
    switch (code & 3u) {
        case 0u: return 32u;
        case 1u: return 48u;
        case 2u: return 96u;
        default: return 192u;
    }
}

inline bool validate_config(const ulac_config_t *cfg) {
    if (cfg == nullptr) return false;
    if (cfg->num_channels == 0u || cfg->num_channels > ULAC_MAX_CHANNELS) return false;
    if (frame_size_to_code(cfg->frame_size) < 0) return false;
    if (cfg->bit_depth != 16u && cfg->bit_depth != 24u) return false;
    if (cfg->tile_size == 0u || cfg->tile_size > kMaxTileChannels) return false;
    if (cfg->shift_s > ULAC_MAX_SHIFT) return false;
    if (cfg->noise_shaping > ULAC_NS_LPC_WEIGHTED) return false;
    if (cfg->qmode > ULAC_QMODE_TARGET_KBPS) return false;
    if (cfg->profile > ULAC_PROFILE_L3) return false;
    return true;
}

inline int32_t clamp_pred(int64_t v) {
    if (v > kPredClamp) return kPredClamp;
    if (v < -kPredClamp) return -kPredClamp;
    return static_cast<int32_t>(v);
}

inline int32_t clamp_pcm(int32_t v, uint8_t bit_depth) {
    const int32_t max_v = (bit_depth == 16u) ? 32767 : 8388607;
    const int32_t min_v = (bit_depth == 16u) ? -32768 : -8388608;
    if (v > max_v) return max_v;
    if (v < min_v) return min_v;
    return v;
}

inline int64_t abs64(int32_t v) {
    return (v < 0) ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
}

inline int32_t compute_pred(const LpcModel &lpc, const int32_t *x_rec, uint32_t i) {
    switch (lpc.pred_mode) {
        case PRED_FIXED_0:
            return 0;
        case PRED_FIXED_1:
            return (i >= 1u) ? x_rec[i - 1u] : 0;
        case PRED_FIXED_2:
            if (i >= 2u) {
                return clamp_pred(static_cast<int64_t>(x_rec[i - 1u]) * 2 -
                                  static_cast<int64_t>(x_rec[i - 2u]));
            }
            return (i == 1u) ? x_rec[0] : 0;
        case PRED_FIXED_3:
            if (i >= 3u) {
                return clamp_pred(static_cast<int64_t>(x_rec[i - 1u]) * 3 -
                                  static_cast<int64_t>(x_rec[i - 2u]) * 3 +
                                  static_cast<int64_t>(x_rec[i - 3u]));
            }
            if (i == 2u) {
                return clamp_pred(static_cast<int64_t>(x_rec[1]) * 2 -
                                  static_cast<int64_t>(x_rec[0]));
            }
            return (i == 1u) ? x_rec[0] : 0;
        default: {
            const uint32_t ord = (i < lpc.order) ? i : lpc.order;
            if (ord == 0u) return 0;
            int64_t sum = 0;
            const int32_t *a = lpc.a_stage[ord];
            for (uint32_t j = 1u; j <= ord; ++j) {
                sum += static_cast<int64_t>(a[j]) * static_cast<int64_t>(x_rec[i - j]);
            }
            return clamp_pred((sum + kQ15Half) >> 15);
        }
    }
}

inline uint32_t zz64(int64_t q) {
    return static_cast<uint32_t>((static_cast<uint64_t>(q) << 1) ^ static_cast<uint64_t>(q >> 63));
}

/* lossless steady state (x_rec == x): open-loop FIR, same int64 arithmetic as compute_pred() */
template <uint32_t ORD>
inline void lossless_lpc_steady(const int32_t *a, const int32_t *x, uint32_t i0, uint32_t n, uint32_t *u_out) {
    uint32_t i = i0;
#if defined(ULAC_DEC_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) /* AArch64-only intrinsics (vmlal_high_n, vcgtq_s64) */
    const int64x2_t rnd = vdupq_n_s64(kQ15Half), hi_c = vdupq_n_s64(kPredClamp), lo_c = vdupq_n_s64(-kPredClamp);
    for (; i + 4u <= n; i += 4u) {
        int64x2_t s0 = vdupq_n_s64(0), s1 = vdupq_n_s64(0);
        for (uint32_t j = 1u; j <= ORD; ++j) {
            const int32x4_t xv = vld1q_s32(x + i - j);
            s0 = vmlal_n_s32(s0, vget_low_s32(xv), a[j]);
            s1 = vmlal_high_n_s32(s1, xv, a[j]);
        }
        s0 = vshrq_n_s64(vaddq_s64(s0, rnd), 15);
        s1 = vshrq_n_s64(vaddq_s64(s1, rnd), 15);
        s0 = vbslq_s64(vcgtq_s64(s0, hi_c), hi_c, s0); s0 = vbslq_s64(vcltq_s64(s0, lo_c), lo_c, s0);
        s1 = vbslq_s64(vcgtq_s64(s1, hi_c), hi_c, s1); s1 = vbslq_s64(vcltq_s64(s1, lo_c), lo_c, s1);
        const int32x4_t xc = vld1q_s32(x + i);
        const int64x2_t q0 = vsubq_s64(vmovl_s32(vget_low_s32(xc)), s0);
        const int64x2_t q1 = vsubq_s64(vmovl_high_s32(xc), s1);
        const uint64x2_t z0 = veorq_u64(vshlq_n_u64(vreinterpretq_u64_s64(q0), 1), vreinterpretq_u64_s64(vshrq_n_s64(q0, 63)));
        const uint64x2_t z1 = veorq_u64(vshlq_n_u64(vreinterpretq_u64_s64(q1), 1), vreinterpretq_u64_s64(vshrq_n_s64(q1, 63)));
        vst1q_u32(u_out + i, vcombine_u32(vmovn_u64(z0), vmovn_u64(z1)));
    }
#endif
    for (; i < n; ++i) {
        int64_t sum = 0;
        for (uint32_t j = 1u; j <= ORD; ++j) sum += static_cast<int64_t>(a[j]) * static_cast<int64_t>(x[i - j]);
        u_out[i] = zz64(static_cast<int64_t>(x[i]) - static_cast<int64_t>(clamp_pred((sum + kQ15Half) >> 15)));
    }
}

/*
 * v1.8.0 lossless (shift_s == 0) residuals: the predictor reads x itself (x_rec == x), so the per-sample mode switch
 * of compute_pred() leaves the loop: warm-up samples (i < order) still go through compute_pred(), the steady state
 * runs one fixed-order loop per mode (NEON for LPC). Same values for every sample (zigzag of x - pred, int64).
 */
bool encode_lossless_residuals(const int32_t *x, uint32_t n, const LpcModel &lpc, uint32_t *u_out) {
    uint32_t w = 0u;
    switch (lpc.pred_mode) {
        case PRED_FIXED_0: w = 0u; break;
        case PRED_FIXED_1: w = 1u; break;
        case PRED_FIXED_2: w = 2u; break;
        case PRED_FIXED_3: w = 3u; break;
        case PRED_LPC_4:   if (lpc.order != 4u) return false; w = 4u; break;
        case PRED_LPC_8:   if (lpc.order != 8u) return false; w = 8u; break;
        default: return false;
    }
    if (w > n) w = n;
    for (uint32_t i = 0u; i < w; ++i) u_out[i] = zz64(static_cast<int64_t>(x[i]) - static_cast<int64_t>(compute_pred(lpc, x, i)));
    switch (lpc.pred_mode) {
        case PRED_FIXED_0:
            for (uint32_t i = w; i < n; ++i) u_out[i] = zz64(static_cast<int64_t>(x[i]));
            break;
        case PRED_FIXED_1:
            for (uint32_t i = w; i < n; ++i) u_out[i] = zz64(static_cast<int64_t>(x[i]) - static_cast<int64_t>(x[i - 1u]));
            break;
        case PRED_FIXED_2:
            for (uint32_t i = w; i < n; ++i) {
                const int32_t p = clamp_pred(static_cast<int64_t>(x[i - 1u]) * 2 - static_cast<int64_t>(x[i - 2u]));
                u_out[i] = zz64(static_cast<int64_t>(x[i]) - static_cast<int64_t>(p));
            }
            break;
        case PRED_FIXED_3:
            for (uint32_t i = w; i < n; ++i) {
                const int32_t p = clamp_pred(static_cast<int64_t>(x[i - 1u]) * 3 - static_cast<int64_t>(x[i - 2u]) * 3 +
                                             static_cast<int64_t>(x[i - 3u]));
                u_out[i] = zz64(static_cast<int64_t>(x[i]) - static_cast<int64_t>(p));
            }
            break;
        case PRED_LPC_4: lossless_lpc_steady<4u>(lpc.a_stage[4], x, w, n, u_out); break;
        default:         lossless_lpc_steady<8u>(lpc.a_stage[8], x, w, n, u_out); break;
    }
    return true;
}

void encode_channel_residuals(
    const int32_t  *x,
    uint32_t        n,
    uint8_t         shift_s,
    uint8_t         ns_mode,
    const LpcModel &lpc,
    uint32_t       *u_out
) {
    if (shift_s == 0u && encode_lossless_residuals(x, n, lpc, u_out)) return;

    int32_t x_rec[kMaxFrameSize];
    int32_t err[kMaxFrameSize];
    int32_t w_q15[kLpcMaxOrder + 1] = {};

    const int32_t damp_q15 = (shift_s > 0u) ? ns_damping_q15(shift_s) : 0;
    const bool use_ns = (shift_s > 0u) && (ns_mode != ULAC_NS_NONE) && (damp_q15 > 0);

    if (use_ns && ns_mode == ULAC_NS_LPC_WEIGHTED &&
        (lpc.pred_mode == PRED_LPC_4 || lpc.pred_mode == PRED_LPC_8)) {
        lpc_compute_ns_weights(lpc, w_q15);
        if (damp_q15 < 32768) {
            for (uint32_t j = 1u; j <= lpc.order; ++j) {
                w_q15[j] = static_cast<int32_t>(
                    (static_cast<int64_t>(w_q15[j]) * damp_q15 + kQ15Half) >> 15
                );
            }
        }
    }

    const int32_t gamma1_eff = static_cast<int32_t>(
        (static_cast<int64_t>(kNsFirstOrderGammaQ15) * damp_q15 + kQ15Half) >> 15
    );
    const int64_t half = (shift_s > 0u) ? (1LL << (shift_s - 1u)) : 0LL;
    /* Symmetric dead-zone for large s_ch >= 12 (feedback off) */
    const int64_t dz = (shift_s >= 12u) ? (1LL << (shift_s - 2u)) : 0LL;

    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t pred = compute_pred(lpc, x_rec, i);

        if (shift_s == 0u) {
            const int64_t q = static_cast<int64_t>(x[i]) - static_cast<int64_t>(pred);
            x_rec[i] = x[i];
            u_out[i] = zigzag_encode_i64(q);
        } else {
            int32_t fb = 0;
            if (use_ns) {
                if (ns_mode == ULAC_NS_FIRST_ORDER && i > 0u) {
                    const int64_t prod = static_cast<int64_t>(gamma1_eff) *
                                         static_cast<int64_t>(err[i - 1u]);
                    fb = -static_cast<int32_t>((prod + kQ15Half) >> 15);
                } else if (ns_mode == ULAC_NS_LPC_WEIGHTED) {
                    const uint32_t ord = (i < lpc.order) ? i : lpc.order;
                    if (ord > 0u && (lpc.pred_mode == PRED_LPC_4 || lpc.pred_mode == PRED_LPC_8)) {
                        int64_t sum_fb = 0;
                        for (uint32_t j = 1u; j <= ord; ++j) {
                            sum_fb += static_cast<int64_t>(w_q15[j]) * static_cast<int64_t>(err[i - j]);
                        }
                        fb = static_cast<int32_t>((sum_fb + kQ15Half) >> 15);
                    } else if (i > 0u) {
                        const int64_t prod = static_cast<int64_t>(gamma1_eff >> 1) *
                                             static_cast<int64_t>(err[i - 1u]);
                        fb = -static_cast<int32_t>((prod + kQ15Half) >> 15);
                    }
                }
            }

            const int64_t u_val = static_cast<int64_t>(x[i]) - static_cast<int64_t>(pred) +
                                  static_cast<int64_t>(fb);
            int64_t q = 0;
            if (shift_s >= 12u) {
                /* Symmetric rounding with dead-zone (zero DC bias, no feedback ringing) */
                if (u_val >= 0) {
                    q = (u_val + half - dz) >> shift_s;
                    if (q < 0) q = 0;
                } else {
                    const int64_t a = -u_val;
                    int64_t qa = (a + half - dz) >> shift_s;
                    if (qa < 0) qa = 0;
                    q = -qa;
                }
            } else {
                q = (u_val + half) >> shift_s;
            }

            const int64_t r_hat = q << shift_s;
            x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + r_hat);

            if (use_ns) {
                if (ns_mode == ULAC_NS_FIRST_ORDER ||
                    (ns_mode == ULAC_NS_LPC_WEIGHTED && lpc.pred_mode != PRED_LPC_4 && lpc.pred_mode != PRED_LPC_8)) {
                    err[i] = static_cast<int32_t>(r_hat - u_val);
                } else {
                    err[i] = x_rec[i] - x[i];
                }
            }

            u_out[i] = zigzag_encode_i64(q);
        }
    }
}

template <uint32_t ORD>
inline void lpc_steady(const int32_t *a, const uint32_t *u_in, uint32_t i0, uint32_t n, uint8_t shift_s, int32_t *x) {
    for (uint32_t i = i0; i < n; ++i) {
        int64_t sum = 0;
        for (uint32_t j = 1u; j <= ORD; ++j) sum += static_cast<int64_t>(a[j]) * static_cast<int64_t>(x[i - j]);
        const int32_t pred = clamp_pred((sum + kQ15Half) >> 15);
        const int64_t q    = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
        x[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + ((shift_s > 0u) ? (q << shift_s) : q));
    }
}

template <uint32_t ORD>
inline void lpc_steady2(const int32_t *a, const uint32_t *ua, int32_t *xa,
                        const int32_t *b, const uint32_t *ub, int32_t *xb,
                        uint32_t i0, uint32_t n, uint8_t shift_s) {
    /* two independent channels in one loop: their recursions overlap in the pipeline (same arithmetic per sample) */
    for (uint32_t i = i0; i < n; ++i) {
        int64_t sa = 0, sb = 0;
        for (uint32_t j = 1u; j <= ORD; ++j) {
            sa += static_cast<int64_t>(a[j]) * static_cast<int64_t>(xa[i - j]);
            sb += static_cast<int64_t>(b[j]) * static_cast<int64_t>(xb[i - j]);
        }
        const int64_t qa = static_cast<int64_t>(zigzag_decode_u32(ua[i]));
        const int64_t qb = static_cast<int64_t>(zigzag_decode_u32(ub[i]));
        xa[i] = static_cast<int32_t>(static_cast<int64_t>(clamp_pred((sa + kQ15Half) >> 15)) + ((shift_s > 0u) ? (qa << shift_s) : qa));
        xb[i] = static_cast<int32_t>(static_cast<int64_t>(clamp_pred((sb + kQ15Half) >> 15)) + ((shift_s > 0u) ? (qb << shift_s) : qb));
    }
}

/*
 * v1.7.1: the predictor is dispatched once per channel instead of once per sample (switch + variable-order
 * inner loop). Every sample is still x = pred + r with the same int64 arithmetic and clamps as compute_pred():
 * the warm-up samples (i < order) go through compute_pred() itself, the steady state uses a fixed order.
 */
void decode_channel_residuals(
    const uint32_t *u_in,
    uint32_t        n,
    uint8_t         shift_s,
    const LpcModel &lpc,
    int32_t        *x_rec
) {
    uint32_t warm = 0u;
    switch (lpc.pred_mode) {
        case PRED_FIXED_0: warm = 0u; break;
        case PRED_FIXED_1: warm = 1u; break;
        case PRED_FIXED_2: warm = 2u; break;
        case PRED_FIXED_3: warm = 3u; break;
        default:           warm = lpc.order; break;
    }
    if (warm > n) warm = n;
    for (uint32_t i = 0u; i < warm; ++i) {
        const int32_t pred  = compute_pred(lpc, x_rec, i);
        const int64_t q     = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
        const int64_t r_hat = (shift_s > 0u) ? (q << shift_s) : q;
        x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + r_hat);
    }
    switch (lpc.pred_mode) {
        case PRED_FIXED_0:
            for (uint32_t i = warm; i < n; ++i) {
                const int64_t q = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
                x_rec[i] = static_cast<int32_t>((shift_s > 0u) ? (q << shift_s) : q);
            }
            return;
        case PRED_FIXED_1:
            for (uint32_t i = warm; i < n; ++i) {
                const int64_t q = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
                x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(x_rec[i - 1u]) + ((shift_s > 0u) ? (q << shift_s) : q));
            }
            return;
        case PRED_FIXED_2:
            for (uint32_t i = warm; i < n; ++i) {
                const int32_t pred = clamp_pred(static_cast<int64_t>(x_rec[i - 1u]) * 2 - static_cast<int64_t>(x_rec[i - 2u]));
                const int64_t q    = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
                x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + ((shift_s > 0u) ? (q << shift_s) : q));
            }
            return;
        case PRED_FIXED_3:
            for (uint32_t i = warm; i < n; ++i) {
                const int32_t pred = clamp_pred(static_cast<int64_t>(x_rec[i - 1u]) * 3 - static_cast<int64_t>(x_rec[i - 2u]) * 3 +
                                                static_cast<int64_t>(x_rec[i - 3u]));
                const int64_t q    = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
                x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + ((shift_s > 0u) ? (q << shift_s) : q));
            }
            return;
        default:
            if (lpc.order == 8u)      lpc_steady<8u>(lpc.a_stage[8], u_in, warm, n, shift_s, x_rec);
            else if (lpc.order == 4u) lpc_steady<4u>(lpc.a_stage[4], u_in, warm, n, shift_s, x_rec);
            else for (uint32_t i = warm; i < n; ++i) {
                const int32_t pred  = compute_pred(lpc, x_rec, i);
                const int64_t q     = static_cast<int64_t>(zigzag_decode_u32(u_in[i]));
                x_rec[i] = static_cast<int32_t>(static_cast<int64_t>(pred) + ((shift_s > 0u) ? (q << shift_s) : q));
            }
            return;
    }
}

/*
 * v1.7.2 vertical reconstruction of the fixed polynomial predictors (FIXED_0..3), 8 channels at a time.
 * The steady state of every fixed mode is one formula with per-channel constants:
 *   pred = clamp(c1 * x[i-1] + c2 * x[i-2] + c3 * x[i-3]),  x[i] = (int32)(pred + (q << shift))
 *   FIXED_0: c = (0, 0, 0); FIXED_1: (1, 0, 0), no clamp; FIXED_2: (2, -1, 0); FIXED_3: (3, -3, 1), clamp +/- 2^25
 * The products and the sum are exact in 64 bits (as in compute_pred()), the clamp is the same, and the final
 * int32 conversion keeps the low 32 bits, so the residual term is only needed modulo 2^32 (a 32-bit shift).
 * Samples 0..2 (warm-up) are computed per channel by decode_channel_residuals() before this runs.
 */
inline void transpose8x8_i32(const int32_t *src, size_t sstride, int32_t *dst, size_t dstride) {
#if defined(ULAC_DEC_AVX2)
    __m256i r[8];
    for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + k * sstride));
    const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
    const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
    const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
    const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
    const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
    const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
    const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
    const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 0u * dstride), _mm256_permute2x128_si256(b0, b4, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 1u * dstride), _mm256_permute2x128_si256(b1, b5, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 2u * dstride), _mm256_permute2x128_si256(b2, b6, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 3u * dstride), _mm256_permute2x128_si256(b3, b7, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 4u * dstride), _mm256_permute2x128_si256(b0, b4, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 5u * dstride), _mm256_permute2x128_si256(b1, b5, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 6u * dstride), _mm256_permute2x128_si256(b2, b6, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 7u * dstride), _mm256_permute2x128_si256(b3, b7, 0x31));
#elif defined(ULAC_DEC_NEON)
    for (uint32_t bi = 0u; bi < 8u; bi += 4u) {
        for (uint32_t bj = 0u; bj < 8u; bj += 4u) {
            const int32x4_t r0 = vld1q_s32(src + (bi + 0u) * sstride + bj);
            const int32x4_t r1 = vld1q_s32(src + (bi + 1u) * sstride + bj);
            const int32x4_t r2 = vld1q_s32(src + (bi + 2u) * sstride + bj);
            const int32x4_t r3 = vld1q_s32(src + (bi + 3u) * sstride + bj);
            const int32x4_t t0 = vtrn1q_s32(r0, r1), t1 = vtrn2q_s32(r0, r1);
            const int32x4_t t2 = vtrn1q_s32(r2, r3), t3 = vtrn2q_s32(r2, r3);
            int32_t *d = dst + bj * dstride + bi;
            vst1q_s32(d + 0u * dstride, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2))));
            vst1q_s32(d + 1u * dstride, vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3))));
            vst1q_s32(d + 2u * dstride, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2))));
            vst1q_s32(d + 3u * dstride, vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3))));
        }
    }
#else
    for (uint32_t k = 0u; k < 8u; ++k) for (uint32_t j = 0u; j < 8u; ++j) dst[j * dstride + k] = src[k * sstride + j];
#endif
}

/* G groups of 8 channels (G = 1 or 2): the recursions of the two groups are independent and overlap in the pipeline */
template <uint32_t G>
void fixed_vertical8(int32_t *const row[8 * G], const uint32_t *const u[8 * G], const uint8_t shift[8 * G], const uint8_t mode[8 * G], uint32_t n) {
    constexpr uint32_t i0 = 3u;
    alignas(32) int32_t rt[G][kMaxFrameSize * 8u]; /* [i][8]: residual term (q << shift) mod 2^32, then x */
    int32_t c1[G][8], c2[G][8], c3[G][8];
    alignas(16) int64_t lo[G][8], hi[G][8];
    for (uint32_t g = 0u; g < G; ++g) {
        /* 1. residual terms, transposed */
        uint32_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            int32_t blk[64];
            for (uint32_t k = 0u; k < 8u; ++k) std::memcpy(blk + k * 8u, u[g * 8u + k] + i, 8u * sizeof(int32_t));
            transpose8x8_i32(blk, 8u, rt[g] + static_cast<size_t>(i) * 8u, 8u);
        }
        for (; i < n; ++i) for (uint32_t k = 0u; k < 8u; ++k) rt[g][i * 8u + k] = static_cast<int32_t>(u[g * 8u + k][i]);
        uint32_t sh[8];
        for (uint32_t k = 0u; k < 8u; ++k) sh[k] = shift[g * 8u + k];
        for (uint32_t t = 0u; t < n; ++t) {
            uint32_t *v = reinterpret_cast<uint32_t *>(rt[g] + static_cast<size_t>(t) * 8u);
            for (uint32_t k = 0u; k < 8u; ++k) v[k] = ((v[k] >> 1) ^ (0u - (v[k] & 1u))) << sh[k]; /* zigzag, then << shift */
        }
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint8_t m = mode[g * 8u + k];
            c1[g][k] = (m == PRED_FIXED_3) ? 3 : ((m == PRED_FIXED_2) ? 2 : ((m == PRED_FIXED_1) ? 1 : 0));
            c2[g][k] = (m == PRED_FIXED_3) ? -3 : ((m == PRED_FIXED_2) ? -1 : 0);
            c3[g][k] = (m == PRED_FIXED_3) ? 1 : 0;
            const bool clamp = (m == PRED_FIXED_2) || (m == PRED_FIXED_3);
            lo[g][k] = clamp ? -static_cast<int64_t>(kPredClamp) : INT64_MIN;
            hi[g][k] = clamp ? static_cast<int64_t>(kPredClamp) : INT64_MAX;
        }
    }
    /* 2. recursion, x[i] written over rt[i] */
#if defined(ULAC_DEC_AVX2)
    {
        __m256i x1[G], x2[G], x3[G], x1o[G], x2o[G], x3o[G], C1[G], C2[G], C3[G], C1o[G], C2o[G], C3o[G], LOe[G], LOo[G], HIe[G], HIo[G];
        for (uint32_t g = 0u; g < G; ++g) {
            int32_t *const *rw = row + g * 8u;
            x1[g] = _mm256_setr_epi32(rw[0][2], rw[1][2], rw[2][2], rw[3][2], rw[4][2], rw[5][2], rw[6][2], rw[7][2]);
            x2[g] = _mm256_setr_epi32(rw[0][1], rw[1][1], rw[2][1], rw[3][1], rw[4][1], rw[5][1], rw[6][1], rw[7][1]);
            x3[g] = _mm256_setr_epi32(rw[0][0], rw[1][0], rw[2][0], rw[3][0], rw[4][0], rw[5][0], rw[6][0], rw[7][0]);
            x1o[g] = _mm256_srli_epi64(x1[g], 32); x2o[g] = _mm256_srli_epi64(x2[g], 32); x3o[g] = _mm256_srli_epi64(x3[g], 32);
            C1[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c1[g])); C1o[g] = _mm256_srli_epi64(C1[g], 32);
            C2[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c2[g])); C2o[g] = _mm256_srli_epi64(C2[g], 32);
            C3[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c3[g])); C3o[g] = _mm256_srli_epi64(C3[g], 32);
            LOe[g] = _mm256_setr_epi64x(lo[g][0], lo[g][2], lo[g][4], lo[g][6]); LOo[g] = _mm256_setr_epi64x(lo[g][1], lo[g][3], lo[g][5], lo[g][7]);
            HIe[g] = _mm256_setr_epi64x(hi[g][0], hi[g][2], hi[g][4], hi[g][6]); HIo[g] = _mm256_setr_epi64x(hi[g][1], hi[g][3], hi[g][5], hi[g][7]);
        }
        for (uint32_t t = i0; t < n; ++t) {
            for (uint32_t g = 0u; g < G; ++g) {
                /* oldest terms first: the newest sample x[i-1] enters last (short dependency chain) */
                __m256i pe = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epi32(x3[g], C3[g]), _mm256_mul_epi32(x2[g], C2[g])), _mm256_mul_epi32(x1[g], C1[g]));
                __m256i po = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epi32(x3o[g], C3o[g]), _mm256_mul_epi32(x2o[g], C2o[g])), _mm256_mul_epi32(x1o[g], C1o[g]));
                pe = _mm256_blendv_epi8(pe, HIe[g], _mm256_cmpgt_epi64(pe, HIe[g]));
                pe = _mm256_blendv_epi8(pe, LOe[g], _mm256_cmpgt_epi64(LOe[g], pe));
                po = _mm256_blendv_epi8(po, HIo[g], _mm256_cmpgt_epi64(po, HIo[g]));
                po = _mm256_blendv_epi8(po, LOo[g], _mm256_cmpgt_epi64(LOo[g], po));
                __m256i *rp = reinterpret_cast<__m256i *>(rt[g] + static_cast<size_t>(t) * 8u);
                const __m256i x = _mm256_add_epi32(_mm256_blend_epi32(pe, _mm256_slli_epi64(po, 32), 0xAA), _mm256_loadu_si256(rp));
                _mm256_storeu_si256(rp, x);
                x3[g] = x2[g]; x2[g] = x1[g]; x1[g] = x;
                x3o[g] = x2o[g]; x2o[g] = x1o[g]; x1o[g] = _mm256_srli_epi64(x, 32);
            }
        }
    }
#elif defined(ULAC_DEC_NEON)
    {
        int32x4_t x1a[G], x1b[G], x2a[G], x2b[G], x3a[G], x3b[G], C1a[G], C1b[G], C2a[G], C2b[G], C3a[G], C3b[G];
        int64x2_t LO[G][4], HI[G][4];
        for (uint32_t g = 0u; g < G; ++g) {
            int32_t init[3][8];
            for (uint32_t q = 0u; q < 3u; ++q) for (uint32_t k = 0u; k < 8u; ++k) init[q][k] = row[g * 8u + k][i0 - 1u - q];
            x1a[g] = vld1q_s32(init[0]); x1b[g] = vld1q_s32(init[0] + 4);
            x2a[g] = vld1q_s32(init[1]); x2b[g] = vld1q_s32(init[1] + 4);
            x3a[g] = vld1q_s32(init[2]); x3b[g] = vld1q_s32(init[2] + 4);
            C1a[g] = vld1q_s32(c1[g]); C1b[g] = vld1q_s32(c1[g] + 4);
            C2a[g] = vld1q_s32(c2[g]); C2b[g] = vld1q_s32(c2[g] + 4);
            C3a[g] = vld1q_s32(c3[g]); C3b[g] = vld1q_s32(c3[g] + 4);
            for (uint32_t q = 0u; q < 4u; ++q) { LO[g][q] = vld1q_s64(lo[g] + 2u * q); HI[g][q] = vld1q_s64(hi[g] + 2u * q); }
        }
        for (uint32_t t = i0; t < n; ++t) {
            for (uint32_t g = 0u; g < G; ++g) {
                /* oldest terms first: the newest sample x[i-1] enters with the last multiply-add (short dependency chain) */
                int64x2_t p0 = vmull_s32(vget_low_s32(x3a[g]), vget_low_s32(C3a[g]));
                int64x2_t p1 = vmull_high_s32(x3a[g], C3a[g]);
                int64x2_t p2 = vmull_s32(vget_low_s32(x3b[g]), vget_low_s32(C3b[g]));
                int64x2_t p3 = vmull_high_s32(x3b[g], C3b[g]);
                p0 = vmlal_s32(p0, vget_low_s32(x2a[g]), vget_low_s32(C2a[g]));
                p1 = vmlal_high_s32(p1, x2a[g], C2a[g]);
                p2 = vmlal_s32(p2, vget_low_s32(x2b[g]), vget_low_s32(C2b[g]));
                p3 = vmlal_high_s32(p3, x2b[g], C2b[g]);
                p0 = vmlal_s32(p0, vget_low_s32(x1a[g]), vget_low_s32(C1a[g]));
                p1 = vmlal_high_s32(p1, x1a[g], C1a[g]);
                p2 = vmlal_s32(p2, vget_low_s32(x1b[g]), vget_low_s32(C1b[g]));
                p3 = vmlal_high_s32(p3, x1b[g], C1b[g]);
                p0 = vbslq_s64(vcgtq_s64(p0, HI[g][0]), HI[g][0], p0); p0 = vbslq_s64(vcgtq_s64(LO[g][0], p0), LO[g][0], p0);
                p1 = vbslq_s64(vcgtq_s64(p1, HI[g][1]), HI[g][1], p1); p1 = vbslq_s64(vcgtq_s64(LO[g][1], p1), LO[g][1], p1);
                p2 = vbslq_s64(vcgtq_s64(p2, HI[g][2]), HI[g][2], p2); p2 = vbslq_s64(vcgtq_s64(LO[g][2], p2), LO[g][2], p2);
                p3 = vbslq_s64(vcgtq_s64(p3, HI[g][3]), HI[g][3], p3); p3 = vbslq_s64(vcgtq_s64(LO[g][3], p3), LO[g][3], p3);
                int32_t *rp = rt[g] + static_cast<size_t>(t) * 8u;
                const int32x4_t xa = vaddq_s32(vcombine_s32(vmovn_s64(p0), vmovn_s64(p1)), vld1q_s32(rp));
                const int32x4_t xb = vaddq_s32(vcombine_s32(vmovn_s64(p2), vmovn_s64(p3)), vld1q_s32(rp + 4));
                vst1q_s32(rp, xa);
                vst1q_s32(rp + 4, xb);
                x3a[g] = x2a[g]; x2a[g] = x1a[g]; x1a[g] = xa;
                x3b[g] = x2b[g]; x2b[g] = x1b[g]; x1b[g] = xb;
            }
        }
    }
#else
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            const int32_t *rw = row[g * 8u + k];
            int64_t a1 = rw[2], a2 = rw[1], a3 = rw[0];
            for (uint32_t t = i0; t < n; ++t) {
                int64_t pr = c1[g][k] * a1 + c2[g][k] * a2 + c3[g][k] * a3;
                if (pr > hi[g][k]) pr = hi[g][k];
                if (pr < lo[g][k]) pr = lo[g][k];
                const int32_t x = static_cast<int32_t>(static_cast<uint32_t>(pr) + static_cast<uint32_t>(rt[g][t * 8u + k]));
                rt[g][t * 8u + k] = x;
                a3 = a2; a2 = a1; a1 = x;
            }
        }
    }
#endif
    /* 3. back to rows (samples i0..n-1; the warm-up samples stay as computed) */
    for (uint32_t g = 0u; g < G; ++g) {
        int32_t *const *rw = row + g * 8u;
        uint32_t t = i0;
        for (; t < n && (t & 7u) != 0u; ++t) for (uint32_t k = 0u; k < 8u; ++k) rw[k][t] = rt[g][t * 8u + k];
        for (; t + 8u <= n; t += 8u) {
            int32_t blk[64];
            transpose8x8_i32(rt[g] + static_cast<size_t>(t) * 8u, 8u, blk, 8u);
            for (uint32_t k = 0u; k < 8u; ++k) std::memcpy(rw[k] + t, blk + k * 8u, 8u * sizeof(int32_t));
        }
        for (; t < n; ++t) for (uint32_t k = 0u; k < 8u; ++k) rw[k][t] = rt[g][t * 8u + k];
    }
}

size_t write_raw_tile(
    const int32_t  *pcm_planar,
    const uint16_t *active_ch,
    uint32_t        num_active,
    uint32_t        frame_size,
    uint8_t         bit_depth,
    uint8_t         shift_s,
    uint8_t        *out,
    size_t          out_cap
) {
    const uint32_t raw_bits = (bit_depth > shift_s) ? static_cast<uint32_t>(bit_depth - shift_s) : 1u;
    const uint32_t bps = (raw_bits <= 8u) ? 1u : ((raw_bits <= 16u) ? 2u : 3u);
    const size_t needed = 2u + static_cast<size_t>(num_active) * frame_size * bps;
    if (needed > out_cap) return 0u;

    out[0] = kTileFlagRawBypass;
    out[1] = shift_s;
    uint8_t *p = out + 2u;
    const int64_t half = (shift_s > 0u) ? (1LL << (shift_s - 1u)) : 0LL;

    for (uint32_t a = 0u; a < num_active; ++a) {
        const int32_t *src = pcm_planar + static_cast<size_t>(active_ch[a]) * frame_size;
        for (uint32_t n = 0u; n < frame_size; ++n) {
            const int32_t q = (shift_s > 0u)
                                  ? static_cast<int32_t>((static_cast<int64_t>(src[n]) + half) >> shift_s)
                                  : src[n];
            const uint32_t u = static_cast<uint32_t>(q);
            p[0] = static_cast<uint8_t>(u & 0xFFu);
            if (bps >= 2u) p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
            if (bps == 3u) p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
            p += bps;
        }
    }
    return needed;
}

size_t read_raw_tile(
    const uint8_t  *in,
    size_t          in_size,
    const uint16_t *active_ch,
    uint32_t        num_active,
    uint32_t        frame_size,
    uint8_t         bit_depth,
    int32_t        *pcm_out
) {
    if (in_size < 2u) return 0u;
    const uint8_t shift_s = in[1];
    if (shift_s > ULAC_MAX_SHIFT) return 0u;

    const uint32_t raw_bits = (bit_depth > shift_s) ? static_cast<uint32_t>(bit_depth - shift_s) : 1u;
    const uint32_t bps = (raw_bits <= 8u) ? 1u : ((raw_bits <= 16u) ? 2u : 3u);
    const size_t needed = 2u + static_cast<size_t>(num_active) * frame_size * bps;
    if (needed > in_size) return 0u;

    const uint8_t *p = in + 2u;
    for (uint32_t a = 0u; a < num_active; ++a) {
        int32_t *dst = pcm_out + static_cast<size_t>(active_ch[a]) * frame_size;
        for (uint32_t n = 0u; n < frame_size; ++n) {
            int32_t q = 0;
            if (bps == 1u) {
                q = static_cast<int32_t>(static_cast<int8_t>(p[0]));
            } else if (bps == 2u) {
                const uint16_t u = static_cast<uint16_t>(p[0]) |
                                   static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
                q = static_cast<int32_t>(static_cast<int16_t>(u));
            } else {
                uint32_t u = static_cast<uint32_t>(p[0]) |
                             (static_cast<uint32_t>(p[1]) << 8) |
                             (static_cast<uint32_t>(p[2]) << 16);
                if ((u & 0x00800000u) != 0u) u |= 0xFF000000u;
                q = static_cast<int32_t>(u);
            }
            p += bps;
            dst[n] = (shift_s > 0u)
                         ? clamp_pcm(static_cast<int32_t>(static_cast<int64_t>(q) << shift_s), bit_depth)
                         : q;
        }
    }
    return needed;
}

uint16_t resolve_target_kbps(const ulac_config_t *cfg) {
    if (cfg->qmode == ULAC_QMODE_TARGET_KBPS) {
        return (cfg->target_kbps_per_ch > 0u) ? cfg->target_kbps_per_ch : 112u;
    }
    switch (cfg->profile) {
        case ULAC_PROFILE_L1: return 224u; /* HD Near-Lossless: 192-256 kbps/active ch */
        case ULAC_PROFILE_L2: return 112u; /* Perceptual Clean: 96-128 kbps/active ch */
        case ULAC_PROFILE_L3: return 56u;  /* Survival Link:    45-75 kbps/active ch */
        default:              return 0u;
    }
}

size_t encode_active_tile(
    const ulac_config_t *cfg,
    const int32_t       *pcm_planar,
    const uint16_t      *active_ch,
    const int8_t        *local_slot,
    uint32_t             tile_span,
    uint32_t             num_active,
    uint8_t             *out_buf,
    size_t               out_cap,
    bool                 wide = false
) {
    const uint32_t frame_sz  = cfg->frame_size;
    const uint8_t  bit_depth = cfg->bit_depth;
    const uint8_t  ns_mode   = cfg->noise_shaping;

    int32_t  tile_buf[kMaxWideTileChannels][kMaxFrameSize];
    int32_t  work_buf[kMaxWideTileChannels][kMaxFrameSize];
    uint32_t tile_u[kMaxWideTileChannels * kMaxFrameSize];
    uint8_t  tile_comp[49152];

    for (uint32_t a = 0u; a < num_active; ++a) {
        const int32_t *src = pcm_planar + static_cast<size_t>(active_ch[a]) * frame_sz;
        for (uint32_t n = 0u; n < frame_sz; ++n) {
            tile_buf[a][n] = src[n];
        }
    }

    uint16_t ms_mask = 0u;
    for (uint32_t p = 0u; p + 1u < tile_span; p += 2u) {
        const int8_t s_l = local_slot[p];
        const int8_t s_r = local_slot[p + 1u];
        if (s_l >= 0 && s_r >= 0) {
            int64_t energy_lr = 0;
            int64_t energy_ms = 0;
            int32_t *bl = tile_buf[s_l];
            int32_t *br = tile_buf[s_r];
            for (uint32_t n = 0u; n < frame_sz; ++n) {
                int32_t mv, sv;
                ulac_ms_forward(bl[n], br[n], &mv, &sv);
                energy_lr += abs64(bl[n]) + abs64(br[n]);
                energy_ms += abs64(mv) + abs64(sv);
            }
            if (energy_ms < energy_lr) {
                ms_mask |= static_cast<uint16_t>(1u << (p >> 1));
                for (uint32_t n = 0u; n < frame_sz; ++n) {
                    int32_t mv, sv;
                    ulac_ms_forward(bl[n], br[n], &mv, &sv);
                    bl[n] = mv;
                    br[n] = sv;
                }
            }
        }
    }

    const bool is_lossless = (cfg->qmode == ULAC_QMODE_FIXED_SHIFT && cfg->shift_s == 0u) ||
                             (cfg->qmode == ULAC_QMODE_PROFILE && cfg->profile == ULAC_PROFILE_L0);
    const bool is_adaptive = !is_lossless && (cfg->qmode != ULAC_QMODE_FIXED_SHIFT);

    LpcModel models[kMaxWideTileChannels];
    uint8_t  rms_log2[kMaxWideTileChannels];
    uint8_t  wasted[kMaxWideTileChannels] = {};
    uint8_t  s_ch[kMaxWideTileChannels]   = {};

    uint8_t max_pred_mode = PRED_LPC_8;
    const uint16_t target_kbps = is_adaptive ? resolve_target_kbps(cfg) : 0u;
    if (is_adaptive) {
        if (target_kbps <= 75u) {
            max_pred_mode = static_cast<uint8_t>(PRED_FIXED_2); /* 0-byte header for L3! */
        } else if (target_kbps <= 160u) {
            max_pred_mode = static_cast<uint8_t>(PRED_LPC_4);   /* <= 4B header for L2 */
        }
    }

    for (uint32_t a = 0u; a < num_active; ++a) {
        if (is_lossless) {
            uint32_t or_all = 0u;
            for (uint32_t n = 0u; n < frame_sz; ++n) {
                or_all |= static_cast<uint32_t>(tile_buf[a][n]);
            }
            uint8_t w = (or_all != 0u) ? static_cast<uint8_t>(ctz_u32(or_all)) : 0u;
            if (w > 23u) w = 23u;
            wasted[a] = w;
            if (w > 0u) {
                for (uint32_t n = 0u; n < frame_sz; ++n) work_buf[a][n] = tile_buf[a][n] >> w;
            } else {
                for (uint32_t n = 0u; n < frame_sz; ++n) work_buf[a][n] = tile_buf[a][n];
            }
        } else {
            for (uint32_t n = 0u; n < frame_sz; ++n) work_buf[a][n] = tile_buf[a][n];
        }
        lpc_select_predictor(work_buf[a], frame_sz, max_pred_mode, models[a], rms_log2[a]);
    }

    uint32_t target_tile_bytes = 0u;
    int32_t  s_extra_cap = 1;
    if (is_lossless) {
        for (uint32_t a = 0u; a < num_active; ++a) s_ch[a] = 0u;
    } else if (!is_adaptive) {
        for (uint32_t a = 0u; a < num_active; ++a) s_ch[a] = cfg->shift_s;
    } else {
        target_tile_bytes = static_cast<uint32_t>(
            (static_cast<uint64_t>(num_active) * frame_sz * target_kbps * 1000ULL) / (48000ULL * 8ULL)
        );
        if (target_tile_bytes < num_active * 2u + 24u) {
            target_tile_bytes = num_active * 2u + 24u;
        }
        int32_t target_mantissa = 2;
        if (target_kbps >= 180u) {
            target_mantissa = 4;
            s_extra_cap     = 0;
        } else if (target_kbps >= 90u) {
            target_mantissa = 2;
            s_extra_cap     = 1;
        } else {
            target_mantissa = 0;
            s_extra_cap     = 2;
        }

        for (uint32_t a = 0u; a < num_active; ++a) {
            if (static_cast<int32_t>(rms_log2[a]) <= target_mantissa) {
                s_ch[a] = 0u; /* Quiet channels keep full resolution (no reverb tail gating) */
            } else {
                int32_t sc = static_cast<int32_t>(rms_log2[a]) - target_mantissa;
                if (sc > static_cast<int32_t>(ULAC_MAX_SHIFT)) sc = static_cast<int32_t>(ULAC_MAX_SHIFT);
                s_ch[a] = static_cast<uint8_t>(sc);
            }
        }
    }

    size_t best_comp_bytes = 0u;
    const uint32_t max_iters = is_adaptive ? 3u : 1u;

    for (uint32_t iter = 0u; iter < max_iters; ++iter) {
        for (uint32_t a = 0u; a < num_active; ++a) {
            encode_channel_residuals(
                work_buf[a],
                frame_sz,
                s_ch[a],
                ns_mode,
                models[a],
                tile_u + static_cast<size_t>(a) * frame_sz
            );
        }

        size_t comp_pos = 0u;
        tile_comp[comp_pos++] = 0x00u;
        tile_comp[comp_pos++] = static_cast<uint8_t>(ms_mask & 0xFFu);
        if (wide) tile_comp[comp_pos++] = static_cast<uint8_t>(ms_mask >> 8);

        for (uint32_t a = 0u; a < num_active; ++a) {
            const uint8_t param = is_lossless ? wasted[a] : s_ch[a];
            tile_comp[comp_pos++] = static_cast<uint8_t>(
                (param & 0x1Fu) | ((models[a].pred_mode & 0x07u) << 5)
            );
            if (models[a].pred_mode == PRED_LPC_4 || models[a].pred_mode == PRED_LPC_8) {
                for (uint32_t j = 1u; j <= models[a].order; ++j) {
                    tile_comp[comp_pos++] = models[a].lar_idx[j];
                }
            }
        }

        const size_t ent_len = rans4_hybrid_encode_tile(
            tile_u,
            num_active * frame_sz,
            tile_comp + comp_pos,
            sizeof(tile_comp) - comp_pos
        );
        if (ent_len == 0u) {
            best_comp_bytes = 0u;
            break;
        }
        best_comp_bytes = comp_pos + ent_len;

        if (!is_adaptive || iter + 1u == max_iters) break;

        const uint32_t hi_lim = target_tile_bytes + (target_tile_bytes >> 4) + 6u;
        const uint32_t lo_lim = target_tile_bytes - (target_tile_bytes >> 3);

        if (best_comp_bytes > hi_lim) {
            const uint64_t excess_bits = (best_comp_bytes - target_tile_bytes) * 8ULL;
            uint32_t step = static_cast<uint32_t>(excess_bits / (static_cast<uint64_t>(num_active) * frame_sz));
            if (step == 0u) step = 1u;
            if (step > 4u) step = 4u;
            bool changed = false;
            for (uint32_t a = 0u; a < num_active; ++a) {
                int32_t cap = static_cast<int32_t>(rms_log2[a]) + s_extra_cap;
                if (cap > static_cast<int32_t>(ULAC_MAX_SHIFT)) cap = static_cast<int32_t>(ULAC_MAX_SHIFT);
                if (cap < 0) cap = 0;
                if (rms_log2[a] > 1u && s_ch[a] < static_cast<uint8_t>(cap)) {
                    const uint32_t ns = static_cast<uint32_t>(s_ch[a]) + step;
                    s_ch[a] = static_cast<uint8_t>(ns > static_cast<uint32_t>(cap) ? static_cast<uint32_t>(cap) : ns);
                    changed = true;
                }
            }
            if (!changed) break;
        } else if (best_comp_bytes < lo_lim) {
            bool changed = false;
            for (uint32_t a = 0u; a < num_active; ++a) {
                if (s_ch[a] > 0u) {
                    --s_ch[a];
                    changed = true;
                }
            }
            if (!changed) break;
        } else {
            break;
        }
    }

    const uint8_t raw_shift = is_lossless ? 0u : (is_adaptive ? s_ch[0] : cfg->shift_s);
    const uint32_t raw_bits = (bit_depth > raw_shift) ? static_cast<uint32_t>(bit_depth - raw_shift) : 1u;
    const uint32_t raw_bps  = (raw_bits <= 8u) ? 1u : ((raw_bits <= 16u) ? 2u : 3u);
    const size_t raw_tile_bytes = 2u + static_cast<size_t>(num_active) * frame_sz * raw_bps;

    if (best_comp_bytes > 0u && (is_adaptive || best_comp_bytes < raw_tile_bytes)) {
        if (best_comp_bytes > out_cap) return 0u;
        std::memcpy(out_buf, tile_comp, best_comp_bytes);
        return best_comp_bytes;
    }

    return write_raw_tile(
        pcm_planar, active_ch, num_active, frame_sz, bit_depth, raw_shift, out_buf, out_cap
    );
}

size_t decode_active_tile(
    const uint8_t  *in_buf,
    size_t          in_size,
    bool            is_lossless,
    const uint16_t *active_ch,
    const int8_t   *local_slot,
    uint32_t        tile_span,
    uint32_t        num_active,
    uint32_t        frame_sz,
    uint8_t         bit_depth,
    int32_t        *pcm_out,
    bool            wide = false
) {
    if (in_size < 1u) return 0u;
    if ((in_buf[0] & kTileFlagRawBypass) != 0u) {
        return read_raw_tile(in_buf, in_size, active_ch, num_active, frame_sz, bit_depth, pcm_out);
    }

    const size_t ms_bytes = wide ? 2u : 1u;
    if (in_size < 1u + ms_bytes) return 0u;
    const uint16_t ms_mask = static_cast<uint16_t>(in_buf[1]) |
                             static_cast<uint16_t>(wide ? (static_cast<uint32_t>(in_buf[2]) << 8) : 0u);
    size_t pos = 1u + ms_bytes;

    LpcModel models[kMaxWideTileChannels];
    uint8_t  wasted[kMaxWideTileChannels] = {};
    uint8_t  s_ch[kMaxWideTileChannels]   = {};

    for (uint32_t a = 0u; a < num_active; ++a) {
        if (pos >= in_size) return 0u;
        const uint8_t ch_hdr = in_buf[pos++];
        const uint8_t param  = static_cast<uint8_t>(ch_hdr & 0x1Fu);
        const uint8_t pmode  = static_cast<uint8_t>((ch_hdr >> 5) & 0x07u);
        if (pmode > PRED_LPC_8) return 0u;

        if (is_lossless) {
            if (param > 23u) return 0u;
            wasted[a] = param;
            s_ch[a]   = 0u;
        } else {
            if (param > ULAC_MAX_SHIFT) return 0u;
            wasted[a] = 0u;
            s_ch[a]   = param;
        }

        models[a].pred_mode = pmode;
        models[a].order = (pmode == PRED_LPC_4) ? 4u : ((pmode == PRED_LPC_8) ? 8u : 0u);
        for (uint32_t j = 0u; j <= kLpcMaxOrder; ++j) models[a].lar_idx[j] = 128u;

        if (models[a].order > 0u) {
            if (pos + models[a].order > in_size) return 0u;
            for (uint32_t j = 1u; j <= models[a].order; ++j) {
                models[a].lar_idx[j] = in_buf[pos++];
            }
            lpc_expand_lar(models[a]);
        }
    }

    uint32_t tile_u[kMaxWideTileChannels * kMaxFrameSize];
    const size_t ent_consumed = rans4_hybrid_decode_tile(
        in_buf + pos, in_size - pos, num_active * frame_sz, tile_u
    );
    if (ent_consumed == 0u) return 0u;
    pos += ent_consumed;

    /* v1.7.1: channels are reconstructed straight into their output rows (no tile_buf + copy pass) */
    int32_t *row[kMaxWideTileChannels];
    for (uint32_t a = 0u; a < num_active; ++a) row[a] = pcm_out + static_cast<size_t>(active_ch[a]) * frame_sz;
    bool done[kMaxWideTileChannels] = {};
    /* v1.7.2: FIXED_0..3 channels, 8 at a time (padding lanes write to a scratch row) */
    if (frame_sz >= 8u) {
        uint32_t fx[kMaxWideTileChannels];
        uint32_t nfx = 0u;
        for (uint32_t a = 0u; a < num_active; ++a) if (models[a].pred_mode <= PRED_FIXED_3) fx[nfx++] = a;
        alignas(32) int32_t scratch_row[kMaxFrameSize];
        static const uint32_t zero_u[kMaxFrameSize] = {};
        for (uint32_t g = 0u; g < nfx; ) {
            const uint32_t lanes = (nfx - g > 8u) ? 16u : 8u;
            int32_t *rows8[16];
            const uint32_t *u8[16];
            uint8_t sh8[16], md8[16];
            for (uint32_t k = 0u; k < lanes; ++k) {
                if (g + k < nfx) {
                    const uint32_t a = fx[g + k];
                    rows8[k] = row[a];
                    u8[k]    = tile_u + static_cast<size_t>(a) * frame_sz;
                    sh8[k]   = s_ch[a];
                    md8[k]   = models[a].pred_mode;
                    decode_channel_residuals(u8[k], 3u, sh8[k], models[a], rows8[k]);
                    done[a] = true;
                } else {
                    rows8[k] = scratch_row;
                    u8[k]    = zero_u;
                    sh8[k]   = 0u;
                    md8[k]   = PRED_FIXED_0;
                    scratch_row[0] = scratch_row[1] = scratch_row[2] = 0;
                }
            }
            if (lanes == 16u) fixed_vertical8<2u>(rows8, u8, sh8, md8, frame_sz);
            else              fixed_vertical8<1u>(rows8, u8, sh8, md8, frame_sz);
            g += lanes;
        }
    }
    /* pairs of LPC channels with the same order and shift: warm-up each, then one joint steady-state loop */
    for (uint32_t a = 0u; a + 1u < num_active; ++a) {
        if (done[a]) continue;
        const uint32_t ord = models[a].order;
        if (ord != 4u && ord != 8u) continue;
        uint32_t b = a + 1u;
        while (b < num_active && (done[b] || models[b].order != ord || s_ch[b] != s_ch[a])) ++b;
        if (b >= num_active || ord >= frame_sz) continue;
        const uint32_t *ua = tile_u + static_cast<size_t>(a) * frame_sz;
        const uint32_t *ub = tile_u + static_cast<size_t>(b) * frame_sz;
        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t c = q ? b : a;
            const uint32_t *u = q ? ub : ua;
            for (uint32_t i = 0u; i < ord; ++i) {
                const int32_t pred = compute_pred(models[c], row[c], i);
                const int64_t qv   = static_cast<int64_t>(zigzag_decode_u32(u[i]));
                row[c][i] = static_cast<int32_t>(static_cast<int64_t>(pred) + ((s_ch[c] > 0u) ? (qv << s_ch[c]) : qv));
            }
        }
        if (ord == 8u) lpc_steady2<8u>(models[a].a_stage[8], ua, row[a], models[b].a_stage[8], ub, row[b], 8u, frame_sz, s_ch[a]);
        else           lpc_steady2<4u>(models[a].a_stage[4], ua, row[a], models[b].a_stage[4], ub, row[b], 4u, frame_sz, s_ch[a]);
        done[a] = done[b] = true;
    }
    for (uint32_t a = 0u; a < num_active; ++a) {
        if (done[a]) continue;
        decode_channel_residuals(
            tile_u + static_cast<size_t>(a) * frame_sz,
            frame_sz,
            s_ch[a],
            models[a],
            row[a]
        );
    }
    for (uint32_t a = 0u; a < num_active; ++a) {
        if (is_lossless && wasted[a] > 0u) {
            const uint8_t w = wasted[a];
            int32_t *x = row[a];
            for (uint32_t n = 0u; n < frame_sz; ++n) {
                x[n] = static_cast<int32_t>(static_cast<uint32_t>(x[n]) << w);
            }
        }
    }

    for (uint32_t p = 0u; p + 1u < tile_span; p += 2u) {
        if ((ms_mask & static_cast<uint16_t>(1u << (p >> 1))) != 0u) {
            const int8_t s_l = local_slot[p];
            const int8_t s_r = local_slot[p + 1u];
            if (s_l >= 0 && s_r >= 0) {
                int32_t *bl = row[s_l];
                int32_t *br = row[s_r];
                /* ulac_ms_inverse(), written out so the loop vectorises */
                for (uint32_t n = 0u; n < frame_sz; ++n) {
                    const int32_t m = bl[n];
                    const int32_t sd = br[n];
                    const int32_t l = m + ((sd + 1) >> 1);
                    bl[n] = l;
                    br[n] = l - sd;
                }
            }
        }
    }

    if (!is_lossless) {
        for (uint32_t a = 0u; a < num_active; ++a) {
            int32_t *x = row[a];
            for (uint32_t n = 0u; n < frame_sz; ++n) x[n] = clamp_pcm(x[n], bit_depth);
        }
    }
    return pos;
}

#if !defined(__wasm__)
/*
 * Pre-spawned lock-free tile worker pool (zero allocations in hot loop).
 * Supports up to 4 threads for parallel tile encoding across 256 channels.
 */
struct TileEncodeJob {
    const ulac_config_t *cfg;
    const int32_t       *pcm_planar;
    const uint8_t       *active_mask;
    uint16_t             num_tiles;
    uint8_t              tile_bufs[32][4096];
    size_t               tile_lens[32];
    std::atomic<uint32_t> next_tile;
};

class LockFreeTilePool {
public:
    static constexpr uint32_t kMaxWorkers = 3u; /* + 1 main thread = 4 threads total */

    LockFreeTilePool() : stop_(false), gen_(0u), active_workers_(0u), done_count_(0u), job_(nullptr) {}

    ~LockFreeTilePool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        for (uint32_t i = 0u; i < kMaxWorkers; ++i) {
            if (threads_[i].joinable()) threads_[i].join();
        }
    }

    void ensure_started(uint32_t total_threads) {
        const uint32_t need = (total_threads > 1u)
                                  ? ((total_threads - 1u < kMaxWorkers) ? (total_threads - 1u) : kMaxWorkers)
                                  : 0u;
        for (uint32_t i = 0u; i < need; ++i) {
            if (!threads_[i].joinable()) {
                threads_[i] = std::thread(&LockFreeTilePool::worker_loop, this, i);
            }
        }
    }

    void run_encode_tiles(TileEncodeJob &job, uint32_t total_threads) {
        ensure_started(total_threads);
        const uint32_t workers = (total_threads > 1u)
                                     ? ((total_threads - 1u < kMaxWorkers) ? (total_threads - 1u) : kMaxWorkers)
                                     : 0u;
        job_ = &job;
        active_workers_.store(workers, std::memory_order_relaxed);
        done_count_.store(0u, std::memory_order_relaxed);
        gen_.fetch_add(1u, std::memory_order_release);

        /* Main thread participates in lock-free work stealing */
        process_tiles(job);

        /* Spin-wait for worker completion (typically < 50 us) */
        while (done_count_.load(std::memory_order_acquire) < workers) {
            std::this_thread::yield();
        }
        job_ = nullptr;
    }

private:
    static void process_tiles(TileEncodeJob &job) {
        const ulac_config_t *cfg = job.cfg;
        const uint16_t num_ch    = cfg->num_channels;
        const uint8_t  tile_sz   = cfg->tile_size;

        for (;;) {
            const uint32_t t = job.next_tile.fetch_add(1u, std::memory_order_relaxed);
            if (t >= job.num_tiles) break;

            const uint16_t ch_start = static_cast<uint16_t>(t * tile_sz);
            const uint16_t ch_end   = (ch_start + tile_sz < num_ch)
                                          ? static_cast<uint16_t>(ch_start + tile_sz)
                                          : num_ch;

            uint16_t active_ch[kMaxTileChannels];
            int8_t   local_slot[kMaxTileChannels];
            uint32_t num_active = 0u;

            for (uint16_t c = ch_start; c < ch_end; ++c) {
                const uint32_t loc = static_cast<uint32_t>(c - ch_start);
                if ((job.active_mask[c >> 3] & static_cast<uint8_t>(1u << (c & 7u))) != 0u) {
                    local_slot[loc] = static_cast<int8_t>(num_active);
                    active_ch[num_active++] = c;
                } else {
                    local_slot[loc] = -1;
                }
            }
            if (num_active == 0u) {
                job.tile_lens[t] = 0u;
                continue;
            }
            job.tile_lens[t] = encode_active_tile(
                cfg,
                job.pcm_planar,
                active_ch,
                local_slot,
                static_cast<uint32_t>(ch_end - ch_start),
                num_active,
                job.tile_bufs[t],
                sizeof(job.tile_bufs[t])
            );
        }
    }

    void worker_loop(uint32_t id) {
        uint32_t last_gen = 0u;
        for (;;) {
            uint32_t cur_gen = gen_.load(std::memory_order_acquire);
            while (cur_gen == last_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                std::this_thread::yield();
                cur_gen = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            last_gen = cur_gen;

            if (id < active_workers_.load(std::memory_order_relaxed) && job_ != nullptr) {
                process_tiles(*job_);
                done_count_.fetch_add(1u, std::memory_order_release);
            }
        }
    }

    std::atomic<bool>     stop_;
    std::atomic<uint32_t> gen_;
    std::atomic<uint32_t> active_workers_;
    std::atomic<uint32_t> done_count_;
    TileEncodeJob        *job_;
    std::thread           threads_[kMaxWorkers];
};

LockFreeTilePool &global_tile_pool() {
    static LockFreeTilePool pool;
    return pool;
}
#endif

} /* namespace */

} /* namespace ulac::dsp */

extern "C" {

void ulac_ms_forward(int32_t l, int32_t r, int32_t *m_out, int32_t *s_out) {
    *m_out = (l + r) >> 1;
    *s_out = l - r;
}

void ulac_ms_inverse(int32_t m, int32_t s, int32_t *l_out, int32_t *r_out) {
    const int32_t l = m + ((s + 1) >> 1);
    *l_out = l;
    *r_out = l - s;
}

size_t ulac_max_encoded_size(const ulac_config_t *cfg) {
    if (!ulac::dsp::validate_config(cfg)) return 0u;
    const size_t header_bytes = 8u + ULAC_ACTIVE_MASK_BYTES;
    const size_t num_tiles = (cfg->num_channels + cfg->tile_size - 1u) / cfg->tile_size;
    const size_t bps = (cfg->bit_depth == 24u) ? 3u : 2u;
    return header_bytes + num_tiles * 64u +
           static_cast<size_t>(cfg->num_channels) * cfg->frame_size * bps + 256u;
}

ulac_status_t ulac_encode_superframe(
    const ulac_config_t *cfg,
    const int32_t       *pcm_planar,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size,
    ulac_frame_info_t   *out_info
) {
    using namespace ulac::dsp;

    if (!validate_config(cfg) || pcm_planar == nullptr || out_buf == nullptr || out_size == nullptr) {
        return ULAC_ERR_INVALID_ARG;
    }

    const uint16_t num_ch    = cfg->num_channels;
    const uint16_t frame_sz  = cfg->frame_size;
    const uint8_t  bit_depth = cfg->bit_depth;
    const uint8_t  tile_sz   = cfg->tile_size;

    const bool is_lossless = (cfg->qmode == ULAC_QMODE_FIXED_SHIFT && cfg->shift_s == 0u) ||
                             (cfg->qmode == ULAC_QMODE_PROFILE && cfg->profile == ULAC_PROFILE_L0);

    const uint8_t mask_bytes = static_cast<uint8_t>((num_ch + 7u) / 8u);
    const size_t  header_len = 8u + mask_bytes;
    if (out_capacity < header_len) return ULAC_ERR_BUFFER_TOO_SMALL;

    uint8_t active_mask[ULAC_ACTIVE_MASK_BYTES] = {};
    uint16_t active_total = 0u;
    for (uint16_t c = 0u; c < num_ch; ++c) {
        const int32_t *ch_ptr = pcm_planar + static_cast<size_t>(c) * frame_sz;
        int32_t acc = 0;
        for (uint16_t n = 0u; n < frame_sz; ++n) acc |= ch_ptr[n];
        if (acc != 0) {
            active_mask[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
            ++active_total;
        }
    }

    const uint8_t ver_flags = static_cast<uint8_t>(
        (kFormatVersion & 0x0Fu) |
        ((bit_depth == 24u) ? 0x10u : 0x00u) |
        (is_lossless ? 0x20u : 0x00u) |
        ((cfg->noise_shaping & 0x03u) << 6)
    );
    const int fcode = frame_size_to_code(frame_sz);
    const uint8_t frame_q = static_cast<uint8_t>(
        (static_cast<uint8_t>((fcode >= 0 && fcode <= 3) ? fcode : 0) & 0x03u) |
        ((cfg->qmode & 0x03u) << 2) |
        ((cfg->profile & 0x03u) << 4) |
        ((fcode == 4) ? 0x40u : 0x00u)
    );

    out_buf[0] = kMagic0;
    out_buf[1] = kMagic1;
    out_buf[2] = ver_flags;
    out_buf[3] = frame_q;
    out_buf[4] = static_cast<uint8_t>(num_ch - 1u);
    out_buf[5] = tile_sz;
    out_buf[6] = cfg->shift_s;
    out_buf[7] = mask_bytes;
    for (uint8_t i = 0u; i < mask_bytes; ++i) out_buf[8u + i] = active_mask[i];

    size_t write_pos = header_len;
    const uint16_t num_tiles = static_cast<uint16_t>((num_ch + tile_sz - 1u) / tile_sz);

#if !defined(__wasm__)
    if (cfg->num_threads > 1u && num_tiles >= 2u && num_tiles <= 32u) {
        /* Lock-free parallel tile encoding (pre-spawned worker pool, zero hot allocations) */
        static thread_local TileEncodeJob job;
        job.cfg         = cfg;
        job.pcm_planar  = pcm_planar;
        job.active_mask = active_mask;
        job.num_tiles   = num_tiles;
        job.next_tile.store(0u, std::memory_order_relaxed);

        global_tile_pool().run_encode_tiles(job, cfg->num_threads);

        for (uint16_t t = 0u; t < num_tiles; ++t) {
            const size_t len = job.tile_lens[t];
            if (len == 0u) continue;
            if (write_pos + len > out_capacity) return ULAC_ERR_BUFFER_TOO_SMALL;
            std::memcpy(out_buf + write_pos, job.tile_bufs[t], len);
            write_pos += len;
        }
    } else
#endif
    {
        for (uint16_t t = 0u; t < num_tiles; ++t) {
            const uint16_t ch_start = static_cast<uint16_t>(t * tile_sz);
            const uint16_t ch_end   = (ch_start + tile_sz < num_ch)
                                          ? static_cast<uint16_t>(ch_start + tile_sz)
                                          : num_ch;

            uint16_t active_ch[kMaxTileChannels];
            int8_t   local_slot[kMaxTileChannels];
            uint32_t num_active = 0u;

            for (uint16_t c = ch_start; c < ch_end; ++c) {
                const uint32_t loc = static_cast<uint32_t>(c - ch_start);
                if ((active_mask[c >> 3] & static_cast<uint8_t>(1u << (c & 7u))) != 0u) {
                    local_slot[loc] = static_cast<int8_t>(num_active);
                    active_ch[num_active++] = c;
                } else {
                    local_slot[loc] = -1;
                }
            }
            if (num_active == 0u) continue;

            const size_t written = encode_active_tile(
                cfg,
                pcm_planar,
                active_ch,
                local_slot,
                static_cast<uint32_t>(ch_end - ch_start),
                num_active,
                out_buf + write_pos,
                out_capacity - write_pos
            );
            if (written == 0u) return ULAC_ERR_BUFFER_TOO_SMALL;
            write_pos += written;
        }
    }

    *out_size = write_pos;
    if (out_info != nullptr) {
        out_info->num_channels    = num_ch;
        out_info->frame_size      = frame_sz;
        out_info->bit_depth       = bit_depth;
        out_info->tile_size       = tile_sz;
        out_info->shift_s         = cfg->shift_s;
        out_info->noise_shaping   = cfg->noise_shaping;
        out_info->qmode           = cfg->qmode;
        out_info->profile         = cfg->profile;
        out_info->active_channels = active_total;
        for (uint32_t i = 0u; i < ULAC_ACTIVE_MASK_BYTES; ++i) {
            out_info->active_mask[i] = active_mask[i];
        }
        out_info->encoded_bytes = write_pos;
    }
    return ULAC_OK;
}

ulac_status_t ulac_decode_superframe(
    const uint8_t     *in_buf,
    size_t             in_size,
    int32_t           *pcm_out,
    size_t             pcm_out_samples,
    ulac_frame_info_t *out_info
) {
    using namespace ulac::dsp;

    if (in_buf == nullptr || pcm_out == nullptr || in_size < 8u) return ULAC_ERR_INVALID_ARG;
    if (in_buf[0] != kMagic0 || in_buf[1] != kMagic1) return ULAC_ERR_CORRUPT_STREAM;

    const uint8_t ver_flags = in_buf[2];
    if ((ver_flags & 0x0Fu) != kFormatVersion) return ULAC_ERR_UNSUPPORTED;

    const uint8_t  bit_depth   = ((ver_flags & 0x10u) != 0u) ? 24u : 16u;
    const bool     is_lossless = ((ver_flags & 0x20u) != 0u);
    const uint8_t  ns_mode     = static_cast<uint8_t>((ver_flags >> 6) & 0x03u);
    const uint8_t  frame_q     = in_buf[3];
    const uint16_t frame_sz    = ((frame_q & 0x40u) != 0u) ? 24u : code_to_frame_size(frame_q & 0x03u);
    const uint8_t  qmode       = static_cast<uint8_t>((frame_q >> 2) & 0x03u);
    const uint8_t  profile     = static_cast<uint8_t>((frame_q >> 4) & 0x03u);
    const uint16_t num_ch      = static_cast<uint16_t>(in_buf[4]) + 1u;
    const uint8_t  tile_sz     = in_buf[5];
    const uint8_t  shift_s     = in_buf[6];
    const uint8_t  mask_bytes  = in_buf[7];

    if (tile_sz == 0u || tile_sz > kMaxTileChannels || shift_s > ULAC_MAX_SHIFT ||
        mask_bytes != static_cast<uint8_t>((num_ch + 7u) / 8u)) {
        return ULAC_ERR_CORRUPT_STREAM;
    }

    const size_t header_len = 8u + mask_bytes;
    if (in_size < header_len) return ULAC_ERR_CORRUPT_STREAM;
    if (pcm_out_samples < static_cast<size_t>(num_ch) * frame_sz) return ULAC_ERR_BUFFER_TOO_SMALL;

    uint8_t active_mask[ULAC_ACTIVE_MASK_BYTES] = {};
    for (uint8_t i = 0u; i < mask_bytes; ++i) active_mask[i] = in_buf[8u + i];

    uint16_t active_total = 0u;
    for (uint16_t c = 0u; c < num_ch; ++c) {
        if ((active_mask[c >> 3] & static_cast<uint8_t>(1u << (c & 7u))) == 0u) {
            int32_t *dst = pcm_out + static_cast<size_t>(c) * frame_sz;
            for (uint16_t n = 0u; n < frame_sz; ++n) dst[n] = 0;
        } else {
            ++active_total;
        }
    }

    size_t read_pos = header_len;
    const uint16_t num_tiles = static_cast<uint16_t>((num_ch + tile_sz - 1u) / tile_sz);
    for (uint16_t t = 0u; t < num_tiles; ++t) {
        const uint16_t ch_start = static_cast<uint16_t>(t * tile_sz);
        const uint16_t ch_end   = (ch_start + tile_sz < num_ch)
                                      ? static_cast<uint16_t>(ch_start + tile_sz)
                                      : num_ch;

        uint16_t active_ch[kMaxTileChannels];
        int8_t   local_slot[kMaxTileChannels];
        uint32_t num_active = 0u;

        for (uint16_t c = ch_start; c < ch_end; ++c) {
            const uint32_t loc = static_cast<uint32_t>(c - ch_start);
            if ((active_mask[c >> 3] & static_cast<uint8_t>(1u << (c & 7u))) != 0u) {
                local_slot[loc] = static_cast<int8_t>(num_active);
                active_ch[num_active++] = c;
            } else {
                local_slot[loc] = -1;
            }
        }
        if (num_active == 0u) continue;

        const size_t consumed = decode_active_tile(
            in_buf + read_pos,
            in_size - read_pos,
            is_lossless,
            active_ch,
            local_slot,
            static_cast<uint32_t>(ch_end - ch_start),
            num_active,
            frame_sz,
            bit_depth,
            pcm_out
        );
        if (consumed == 0u) return ULAC_ERR_CORRUPT_STREAM;
        read_pos += consumed;
    }

    if (out_info != nullptr) {
        out_info->num_channels    = num_ch;
        out_info->frame_size      = frame_sz;
        out_info->bit_depth       = bit_depth;
        out_info->tile_size       = tile_sz;
        out_info->shift_s         = shift_s;
        out_info->noise_shaping   = ns_mode;
        out_info->qmode           = qmode;
        out_info->profile         = profile;
        out_info->active_channels = active_total;
        for (uint32_t i = 0u; i < ULAC_ACTIVE_MASK_BYTES; ++i) {
            out_info->active_mask[i] = active_mask[i];
        }
        out_info->encoded_bytes = read_pos;
    }
    return ULAC_OK;
}

ulac_status_t ulac_encode_tile_slice(
    const ulac_config_t *cfg,
    const int32_t       *pcm_tile_planar,
    uint8_t              tile_ch_count,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size
) {
    return ulac_encode_tile_slice_ex(cfg, pcm_tile_planar, tile_ch_count, 0u, out_buf, out_capacity, out_size);
}

ulac_status_t ulac_encode_tile_slice_ex(
    const ulac_config_t *cfg,
    const int32_t       *pcm_tile_planar,
    uint8_t              tile_ch_count,
    uint32_t             ext_flags,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size
) {
    using namespace ulac::dsp;

    const bool wide = (ext_flags & ULAC_TILE_EXT_WIDE32) != 0u;
    const uint32_t max_ch = wide ? kMaxWideTileChannels : kMaxTileChannels;
    if (!validate_config(cfg) || pcm_tile_planar == nullptr || out_buf == nullptr ||
        out_size == nullptr || tile_ch_count == 0u || tile_ch_count > max_ch) {
        return ULAC_ERR_INVALID_ARG;
    }
    const size_t mask_bytes = wide ? 4u : 2u;
    if (out_capacity < 1u + mask_bytes) return ULAC_ERR_BUFFER_TOO_SMALL;

    const bool is_lossless = (cfg->qmode == ULAC_QMODE_FIXED_SHIFT && cfg->shift_s == 0u) ||
                             (cfg->qmode == ULAC_QMODE_PROFILE && cfg->profile == ULAC_PROFILE_L0);

    uint32_t active_mask = 0u;
    uint32_t const_mask  = 0u;
    uint16_t active_ch[kMaxWideTileChannels];
    int8_t   local_slot[kMaxWideTileChannels];
    uint32_t num_active = 0u;
    uint32_t num_const  = 0u;
    /* Constant channels are an exact (lossless) shortcut: only offered for lossless tiles */
    const bool try_const = (ext_flags & ULAC_TILE_EXT_CONST_CH) != 0u && is_lossless;

    for (uint8_t c = 0u; c < tile_ch_count; ++c) {
        const int32_t *src = pcm_tile_planar + static_cast<size_t>(c) * cfg->frame_size;
        int32_t acc = 0;
        int32_t diff = 0;
        for (uint16_t n = 0u; n < cfg->frame_size; ++n) {
            acc  |= src[n];
            diff |= src[n] ^ src[0];
        }
        if (acc != 0) {
            active_mask |= (1u << c);
            if (try_const && diff == 0) {
                const_mask |= (1u << c);
                local_slot[c] = -1;
                ++num_const;
                continue;
            }
            local_slot[c] = static_cast<int8_t>(num_active);
            active_ch[num_active++] = c;
        } else {
            local_slot[c] = -1;
        }
    }

    out_buf[0] = static_cast<uint8_t>((is_lossless ? 0x01u : 0x00u) | (num_const > 0u ? 0x02u : 0x00u) | (wide ? 0x04u : 0x00u));
    size_t pos = 1u;
    for (size_t k = 0u; k < mask_bytes; ++k) out_buf[pos++] = static_cast<uint8_t>((active_mask >> (8u * k)) & 0xFFu);
    if (num_const > 0u) {
        /* [const mask 16 (32 if wide)][3 B little-endian value per constant channel, in channel order] */
        if (out_capacity < pos + mask_bytes + 3u * num_const) return ULAC_ERR_BUFFER_TOO_SMALL;
        for (size_t k = 0u; k < mask_bytes; ++k) out_buf[pos++] = static_cast<uint8_t>((const_mask >> (8u * k)) & 0xFFu);
        for (uint8_t c = 0u; c < tile_ch_count; ++c) {
            if ((const_mask & (1u << c)) == 0u) continue;
            const uint32_t v = static_cast<uint32_t>(pcm_tile_planar[static_cast<size_t>(c) * cfg->frame_size]);
            out_buf[pos++] = static_cast<uint8_t>(v & 0xFFu);
            out_buf[pos++] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out_buf[pos++] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        }
    }

    if (num_active == 0u) {
        *out_size = pos;
        return ULAC_OK;
    }

    const size_t written = encode_active_tile(
        cfg, pcm_tile_planar, active_ch, local_slot, tile_ch_count, num_active,
        out_buf + pos, out_capacity - pos, wide
    );
    if (written == 0u) return ULAC_ERR_BUFFER_TOO_SMALL;

    *out_size = pos + written;
    return ULAC_OK;
}

ulac_status_t ulac_decode_tile_slice(
    const uint8_t *in_buf,
    size_t         in_size,
    uint8_t        tile_ch_count,
    uint16_t       frame_size,
    uint8_t        bit_depth,
    int32_t       *pcm_tile_out
) {
    using namespace ulac::dsp;

    if (in_buf == nullptr || pcm_tile_out == nullptr || in_size < 3u || tile_ch_count == 0u) {
        return ULAC_ERR_INVALID_ARG;
    }
    const bool wide = (in_buf[0] & 0x04u) != 0u;
    if (tile_ch_count > (wide ? kMaxWideTileChannels : kMaxTileChannels)) return ULAC_ERR_INVALID_ARG;
    const size_t mask_bytes = wide ? 4u : 2u;
    if (in_size < 1u + mask_bytes) return ULAC_ERR_CORRUPT_STREAM;

    const bool is_lossless = (in_buf[0] & 0x01u) != 0u;
    const bool has_const   = (in_buf[0] & 0x02u) != 0u;
    uint32_t active_mask = 0u;
    size_t pos = 1u;
    for (size_t k = 0u; k < mask_bytes; ++k) active_mask |= static_cast<uint32_t>(in_buf[pos++]) << (8u * k);
    uint32_t const_mask = 0u;
    if (has_const) {
        if (in_size < pos + mask_bytes) return ULAC_ERR_CORRUPT_STREAM;
        for (size_t k = 0u; k < mask_bytes; ++k) const_mask |= static_cast<uint32_t>(in_buf[pos++]) << (8u * k);
        if ((const_mask & ~active_mask) != 0u) return ULAC_ERR_CORRUPT_STREAM;
    }
    if (wide && tile_ch_count < 32u && (active_mask >> tile_ch_count) != 0u) return ULAC_ERR_CORRUPT_STREAM;

    uint16_t active_ch[kMaxWideTileChannels];
    int8_t   local_slot[kMaxWideTileChannels];
    uint32_t num_active = 0u;

    for (uint8_t c = 0u; c < tile_ch_count; ++c) {
        const uint32_t bit = 1u << c;
        int32_t *dst = pcm_tile_out + static_cast<size_t>(c) * frame_size;
        if ((const_mask & bit) != 0u) {
            if (in_size < pos + 3u) return ULAC_ERR_CORRUPT_STREAM;
            uint32_t u = static_cast<uint32_t>(in_buf[pos]) | (static_cast<uint32_t>(in_buf[pos + 1u]) << 8) |
                         (static_cast<uint32_t>(in_buf[pos + 2u]) << 16);
            if ((u & 0x00800000u) != 0u) u |= 0xFF000000u;
            pos += 3u;
            const int32_t v = static_cast<int32_t>(u);
            for (uint16_t n = 0u; n < frame_size; ++n) dst[n] = v;
            local_slot[c] = -1;
        } else if ((active_mask & bit) != 0u) {
            local_slot[c] = static_cast<int8_t>(num_active);
            active_ch[num_active++] = c;
        } else {
            local_slot[c] = -1;
            for (uint16_t n = 0u; n < frame_size; ++n) dst[n] = 0;
        }
    }

    if (num_active == 0u) return ULAC_OK;

    const size_t consumed = decode_active_tile(
        in_buf + pos, in_size - pos, is_lossless, active_ch, local_slot,
        tile_ch_count, num_active, frame_size, bit_depth, pcm_tile_out, wide
    );
    return (consumed > 0u) ? ULAC_OK : ULAC_ERR_CORRUPT_STREAM;
}

} /* extern "C" */
