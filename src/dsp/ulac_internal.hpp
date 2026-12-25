#ifndef ULAC_INTERNAL_HPP
#define ULAC_INTERNAL_HPP

#include "ulac/ulac.h"

#include <cstddef>
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace ulac::dsp {

inline constexpr uint8_t  kMagic0          = 0x55u; /* 'U' */
inline constexpr uint8_t  kMagic1          = 0x4Cu; /* 'L' */
inline constexpr uint8_t  kFormatVersion   = 2u;    /* DSP v1.1 */
inline constexpr uint32_t kMaxTileChannels = 16u;
inline constexpr uint32_t kMaxWideTileChannels = 32u; /* v1.7.1: wide tiles (ULAC_TILE_EXT_WIDE32), Ethernet only */
inline constexpr uint32_t kMaxFrameSize    = 192u;
inline constexpr uint32_t kLpcMaxOrder     = 8u;
inline constexpr int32_t  kQ15One          = 32768;
inline constexpr int32_t  kQ15Half         = 16384;
inline constexpr int32_t  kPredClamp       = 33554432; /* +/- 2^25 */
inline constexpr uint32_t kHybridAlphabet  = 60u;

/* Tile header flags */
inline constexpr uint8_t kTileFlagRawBypass = 0x01u;

/* 3-bit predictor competition modes */
enum PredMode : uint8_t {
    PRED_FIXED_0 = 0u,
    PRED_FIXED_1 = 1u,
    PRED_FIXED_2 = 2u,
    PRED_FIXED_3 = 3u,
    PRED_LPC_4   = 4u,
    PRED_LPC_8   = 5u
};

struct LpcModel {
    uint8_t pred_mode; /* PredMode */
    uint8_t order;     /* 0, 4, or 8 for LPC modes */
    uint8_t lar_idx[kLpcMaxOrder + 1]; /* 8-bit LAR indices for 1..order */
    int16_t rc_q15[kLpcMaxOrder + 1];  /* dequantized Q15 reflection coeffs */
    /* Nested direct-form predictors a_stage[m][1..m] in Q15 for intra-block warmup */
    int32_t a_stage[kLpcMaxOrder + 1][kLpcMaxOrder + 1];
};

/* 8-bit LAR <-> Q15 reflection coefficient conversion (ROM table, |rc| <= 32440) */
int16_t lar_to_rc_q15(uint8_t idx);
uint8_t rc_q15_to_lar(int16_t rc_q15);

/*
 * Integer bit utilities (zero FP). v1.8.0: inline, on the compiler's bit-scan intrinsics (one CLZ / RBIT+CLZ /
 * LZCNT / BSR instruction) instead of the branch ladders; same results for every input (0 -> 32 / 0).
 */
inline uint32_t ctz_u32(uint32_t v) {
    if (v == 0u) return 32u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i = 0;
    _BitScanForward(&i, v);
    return static_cast<uint32_t>(i);
#else
    return static_cast<uint32_t>(__builtin_ctz(v));
#endif
}

inline uint32_t floor_log2_u32(uint32_t v) {
    if (v == 0u) return 0u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i = 0;
    _BitScanReverse(&i, v);
    return static_cast<uint32_t>(i);
#else
    return 31u - static_cast<uint32_t>(__builtin_clz(v));
#endif
}

uint32_t ctz_u32_ref(uint32_t v);        /* v1.7.2 branch-ladder references (unit test) */
uint32_t floor_log2_u32_ref(uint32_t v);
uint32_t isqrt_u64(uint64_t v);
uint8_t  rc_q15_to_lar_bsearch(int16_t rc_q15); /* v1.7.2 reference of rc_q15_to_lar() */

/*
 * Runs single-pass Levinson-Durbin up to P=8 in Q15, quantizing reflection
 * coefficients via 8-bit LAR table, then competes FIXED_0..FIXED_3, LPC_4, LPC_8
 * by estimated bit cost (header + HybridUint residual entropy).
 * Also outputs open-loop residual RMS log2 for adaptive quantization.
 */
void lpc_select_predictor(
    const int32_t *x,
    uint32_t       n,
    uint8_t        max_pred_mode,
    LpcModel      &best_model,
    uint8_t       &out_rms_log2
);

/* Expands LAR indices -> rc_q15 -> nested direct-form a_stage[m][1..m] in Q15 */
void lpc_expand_lar(LpcModel &model);

/* Perceptually weighted LPC noise-shaping weights (gamma = 0.5 in Q15) */
void lpc_compute_ns_weights(const LpcModel &model, int32_t w_q15[kLpcMaxOrder + 1]);

/* ZigZag signed <-> unsigned mapping (overflow-safe) */
inline uint32_t zigzag_encode_i64(int64_t v) {
    if (v >= 0) {
        return static_cast<uint32_t>(static_cast<uint64_t>(v) << 1);
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(-v) << 1) - 1u);
}

inline int32_t zigzag_decode_u32(uint32_t u) {
    return static_cast<int32_t>((u >> 1) ^ (~(u & 1u) + 1u));
}

/*
 * HybridUint(4, 1) tokenization (ALPHABET <= 60):
 *   u < 16: token = u, n_extra = 0, extra = 0
 *   u >= 16: b = floor_log2(u), msb1 = (u >> (b-1)) & 1,
 *            token = 16 + ((b-4) << 1) + msb1, n_extra = b - 1, extra = u & ((1<<n_extra)-1)
 */
inline void hybrid_uint_encode(uint32_t u, uint8_t &token, uint32_t &extra, uint8_t &n_extra) {
    if (u < 16u) {
        token   = static_cast<uint8_t>(u);
        extra   = 0u;
        n_extra = 0u;
        return;
    }
    const uint32_t b    = floor_log2_u32(u);
    const uint32_t msb1 = (u >> (b - 1u)) & 1u;
    const uint32_t tok  = 16u + ((b - 4u) << 1) + msb1;
    token   = static_cast<uint8_t>(tok < kHybridAlphabet ? tok : (kHybridAlphabet - 1u));
    n_extra = static_cast<uint8_t>(b - 1u);
    extra   = u & ((1u << n_extra) - 1u);
}

inline uint32_t hybrid_uint_decode(uint8_t token, uint32_t extra, uint8_t &n_extra_out) {
    if (token < 16u) {
        n_extra_out = 0u;
        return static_cast<uint32_t>(token);
    }
    const uint32_t t    = static_cast<uint32_t>(token) - 16u;
    const uint32_t b    = 4u + (t >> 1);
    const uint32_t msb1 = t & 1u;
    n_extra_out = static_cast<uint8_t>(b - 1u);
    return (1u << b) | (msb1 << (b - 1u)) | extra;
}

inline uint8_t hybrid_uint_extra_bits(uint8_t token) {
    if (token < 16u) return 0u;
    return static_cast<uint8_t>(3u + ((static_cast<uint32_t>(token) - 16u) >> 1));
}

/*
 * Tile-shared HybridUint(4,1) + 4-stream rANS4 (PROB_BITS=12) encoder/decoder.
 * rANS4 stream is written forward from start of entropy region; extra raw bits
 * are written backward from the end of the entropy region.
 */
size_t rans4_hybrid_encode_tile(
    const uint32_t *u_tile,
    uint32_t        total_samples,
    uint8_t        *out_buf,
    size_t          out_cap
);

size_t rans4_hybrid_decode_tile(
    const uint8_t *in_buf,
    size_t         in_size,
    uint32_t       total_samples,
    uint32_t      *u_tile
);

} /* namespace ulac::dsp */

#endif /* ULAC_INTERNAL_HPP */
