#include "ulac_fec.hpp"

#include <algorithm>
#include <climits>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ULAC_HAS_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ULAC_HAS_AVX2 1
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#define ULAC_HAS_SSSE3 1
#endif

namespace ulac::transport {

namespace {

struct Gf256Tables {
    uint8_t exp[512];
    uint8_t log[256];
    uint8_t inv[256];
    uint8_t mul_lo[256][16];
    uint8_t mul_hi[256][16];

    constexpr Gf256Tables() : exp{}, log{}, inv{}, mul_lo{}, mul_hi{} {
        uint32_t x = 1u;
        for (uint32_t i = 0u; i < 255u; ++i) {
            exp[i]       = static_cast<uint8_t>(x);
            exp[i + 255] = static_cast<uint8_t>(x);
            log[x]       = static_cast<uint8_t>(i);
            x <<= 1;
            if ((x & 0x100u) != 0u) {
                x ^= 0x11Du; /* Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 */
            }
        }
        exp[510] = exp[0];
        exp[511] = exp[1];
        log[0]   = 0u;

        inv[0] = 0u;
        for (uint32_t a = 1u; a < 256u; ++a) {
            inv[a] = exp[255u - log[a]];
        }

        for (uint32_t c = 0u; c < 256u; ++c) {
            for (uint32_t n = 0u; n < 16u; ++n) {
                if (c == 0u || n == 0u) {
                    mul_lo[c][n] = 0u;
                    mul_hi[c][n] = 0u;
                } else {
                    mul_lo[c][n] = exp[static_cast<uint32_t>(log[c]) + static_cast<uint32_t>(log[n])];
                    mul_hi[c][n] = exp[static_cast<uint32_t>(log[c]) + static_cast<uint32_t>(log[n << 4])];
                }
            }
        }
    }
};

inline constexpr Gf256Tables kGf{};

inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint16_t get_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t get_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

/*
 * Cauchy column of the j-th packet of a window. Interleaved lanes number columns by absolute packet,
 * so a packet keeps its column in every equation and all the minors are truly Cauchy (nonsingular).
 * The single-lane code keeps its original window-relative columns (canonical wire vectors).
 */
inline uint8_t window_col(uint32_t base_seq, uint32_t stride, uint32_t j) {
    return static_cast<uint8_t>((stride > 1u ? base_seq / stride + j : j) & 0x7Fu);
}

void gf256_scale_region(uint8_t *dst, uint8_t coef, size_t len) {
    if (coef == 1u) return;
    if (coef == 0u) {
        std::memset(dst, 0, len);
        return;
    }
    const uint8_t *lo = kGf.mul_lo[coef];
    const uint8_t *hi = kGf.mul_hi[coef];
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t v = dst[i];
        dst[i] = static_cast<uint8_t>(lo[v & 0x0Fu] ^ hi[v >> 4]);
    }
}

} /* namespace */

uint8_t gf256_mul(uint8_t a, uint8_t b) {
    if (a == 0u || b == 0u) return 0u;
    return kGf.exp[static_cast<uint32_t>(kGf.log[a]) + static_cast<uint32_t>(kGf.log[b])];
}

uint8_t gf256_inv(uint8_t a) {
    return kGf.inv[a];
}

uint8_t gf256_cauchy_coef(uint8_t row_id, uint8_t col_idx) {
    /* row_id in [0..127], col in [128..255] -> (row_id ^ col) is strictly non-zero */
    const uint8_t x = static_cast<uint8_t>(row_id & 0x7Fu);
    const uint8_t y = static_cast<uint8_t>(0x80u | (col_idx & 0x7Fu));
    return kGf.inv[static_cast<uint8_t>(x ^ y)];
}

void gf256_mul_add_region_scalar(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len) {
    if (coef == 0u || len == 0u) return;
    if (coef == 1u) {
        for (size_t i = 0u; i < len; ++i) {
            dst[i] ^= src[i];
        }
        return;
    }
    const uint8_t *lo = kGf.mul_lo[coef];
    const uint8_t *hi = kGf.mul_hi[coef];
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t s = src[i];
        dst[i] ^= static_cast<uint8_t>(lo[s & 0x0Fu] ^ hi[s >> 4]);
    }
}

void gf256_mul_add_region(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len) {
    if (coef == 0u || len == 0u) return;

    size_t i = 0u;
    if (coef == 1u) {
#if defined(ULAC_HAS_NEON)
        for (; i + 16u <= len; i += 16u) {
            const uint8x16_t d = vld1q_u8(dst + i);
            const uint8x16_t s = vld1q_u8(src + i);
            vst1q_u8(dst + i, veorq_u8(d, s));
        }
#elif defined(ULAC_HAS_AVX2)
        for (; i + 32u <= len; i += 32u) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(d, s));
        }
#elif defined(ULAC_HAS_SSSE3)
        for (; i + 16u <= len; i += 16u) {
            const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + i));
            const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(d, s));
        }
#endif
        for (; i < len; ++i) dst[i] ^= src[i];
        return;
    }

#if defined(ULAC_HAS_NEON)
    const uint8x16_t tbl_lo = vld1q_u8(kGf.mul_lo[coef]);
    const uint8x16_t tbl_hi = vld1q_u8(kGf.mul_hi[coef]);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t s  = vld1q_u8(src + i);
        const uint8x16_t d  = vld1q_u8(dst + i);
        const uint8x16_t lo = vandq_u8(s, mask0f);
        const uint8x16_t hi = vshrq_n_u8(s, 4);
        const uint8x16_t p  = veorq_u8(vqtbl1q_u8(tbl_lo, lo), vqtbl1q_u8(tbl_hi, hi));
        vst1q_u8(dst + i, veorq_u8(d, p));
    }
#elif defined(ULAC_HAS_AVX2)
    const __m128i tbl_lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_lo[coef]));
    const __m128i tbl_hi128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_hi[coef]));
    const __m256i tbl_lo    = _mm256_broadcastsi128_si256(tbl_lo128);
    const __m256i tbl_hi    = _mm256_broadcastsi128_si256(tbl_hi128);
    const __m256i mask0f    = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= len; i += 32u) {
        const __m256i s  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m256i d  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
        const __m256i lo = _mm256_and_si256(s, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f);
        const __m256i p  = _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo, lo),
                                            _mm256_shuffle_epi8(tbl_hi, hi));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(d, p));
    }
#elif defined(ULAC_HAS_SSSE3)
    const __m128i tbl_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_lo[coef]));
    const __m128i tbl_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_hi[coef]));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (; i + 16u <= len; i += 16u) {
        const __m128i s  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        const __m128i d  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(dst + i));
        const __m128i lo = _mm_and_si128(s, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(s, 4), mask0f);
        const __m128i p  = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, lo), _mm_shuffle_epi8(tbl_hi, hi));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_xor_si128(d, p));
    }
#endif

    const uint8_t *lo = kGf.mul_lo[coef];
    const uint8_t *hi = kGf.mul_hi[coef];
    for (; i < len; ++i) {
        const uint8_t s = src[i];
        dst[i] ^= static_cast<uint8_t>(lo[s & 0x0Fu] ^ hi[s >> 4]);
    }
}

void gf256_mul_set_region(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len) {
    if (len == 0u) return;
    if (coef == 0u) { std::memset(dst, 0, len); return; }
    if (coef == 1u) { std::memcpy(dst, src, len); return; }
    size_t i = 0u;
#if defined(ULAC_HAS_NEON)
    const uint8x16_t tbl_lo = vld1q_u8(kGf.mul_lo[coef]);
    const uint8x16_t tbl_hi = vld1q_u8(kGf.mul_hi[coef]);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t s = vld1q_u8(src + i);
        vst1q_u8(dst + i, veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s, 4))));
    }
#elif defined(ULAC_HAS_AVX2)
    const __m256i tbl_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_lo[coef])));
    const __m256i tbl_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_hi[coef])));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= len; i += 32u) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo, _mm256_and_si256(s, mask0f)),
                                           _mm256_shuffle_epi8(tbl_hi, _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), p);
    }
#elif defined(ULAC_HAS_SSSE3)
    const __m128i tbl_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_lo[coef]));
    const __m128i tbl_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(kGf.mul_hi[coef]));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (; i + 16u <= len; i += 16u) {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, _mm_and_si128(s, mask0f)), _mm_shuffle_epi8(tbl_hi, _mm_and_si128(_mm_srli_epi16(s, 4), mask0f))));
    }
#endif
    const uint8_t *lo = kGf.mul_lo[coef];
    const uint8_t *hi = kGf.mul_hi[coef];
    for (; i < len; ++i) dst[i] = static_cast<uint8_t>(lo[src[i] & 0x0Fu] ^ hi[src[i] >> 4]);
}

/* ==================== EwRlcEncoder ==================== */

EwRlcEncoder::EwRlcEncoder(uint32_t window_size, size_t sym_stride)
    : stride_(std::clamp(sym_stride, kFecStdSymStride, fec_sym_stride_for(kChronoMaxUdpBytes))),
      pool_(static_cast<size_t>(kFecMaxWindow + 1u) * stride_, 0u),
      window_size_(12u), lanes_(1u), lane_(0u), head_(0u), count_(0u), next_row_id_(0u), repair_seq_(0x80000000u) {
    set_window_size(window_size);
    reset();
}

void EwRlcEncoder::set_window_size(uint32_t w) {
    if (w < 1u) w = 1u;
    if (w > kFecMaxWindow) w = kFecMaxWindow;
    window_size_ = w;
}

void EwRlcEncoder::set_lane(uint32_t lanes, uint32_t lane) {
    lanes_ = std::clamp<uint32_t>(lanes, 1u, kFecMaxLanes);
    lane_  = lane % lanes_;
    reset();
}

void EwRlcEncoder::reset() {
    head_        = 0u;
    count_       = 0u;
    next_row_id_ = 0u;
    repair_seq_  = 0x80000000u + lane_;
    for (uint32_t i = 0u; i < kFecMaxWindow; ++i) {
        ring_[i].valid = false;
    }
}

void EwRlcEncoder::push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len) {
    if (pkt_bytes == nullptr || pkt_len == 0u || static_cast<size_t>(pkt_len) + 2u > stride_) {
        return;
    }
    WinEntry &e = ring_[head_];
    uint8_t *es = sym(head_);
    e.valid   = true;
    e.pkt_seq = pkt_seq;
    e.pkt_len = pkt_len;
    put_u16_le(es, pkt_len);
    std::memcpy(es + 2u, pkt_bytes, pkt_len);
    std::memset(es + 2u + pkt_len, 0, stride_ - (static_cast<size_t>(pkt_len) + 2u));

    head_ = (head_ + 1u) % window_size_;
    if (count_ < window_size_) {
        ++count_;
    }
}

bool EwRlcEncoder::generate_repair_packet(
    uint32_t          stream_id,
    uint64_t          sample_seq_64,
    uint64_t          capture_pts_ns,
    uint16_t          frame_samples,
    EncodedUdpPacket &out_repair
) {
    if (count_ == 0u) return false;

    const uint32_t oldest_idx = (count_ == window_size_) ? head_ : 0u;
    const uint32_t base_seq   = ring_[oldest_idx].pkt_seq;

    /* Ensure contiguous pkt_seq window */
    uint32_t win_cnt = 0u;
    uint16_t max_sym = 0u;
    for (uint32_t j = 0u; j < count_; ++j) {
        const WinEntry &e = ring_[(oldest_idx + j) % window_size_];
        if (!e.valid || e.pkt_seq != base_seq + j * lanes_) {
            break;
        }
        const uint16_t slen = static_cast<uint16_t>(e.pkt_len + 2u);
        if (slen > max_sym) max_sym = slen;
        ++win_cnt;
    }

    if (win_cnt == 0u || max_sym > stride_ || kChronoHeaderBytes + kFecRepairHdrBytes + max_sym > kChronoMaxUdpBytes) {
        return false;
    }

    const uint8_t row_id = static_cast<uint8_t>(next_row_id_ & 0x7Fu);
    next_row_id_ = static_cast<uint8_t>((next_row_id_ + 1u) & 0x7Fu);

    uint8_t *repair_sym = sym(kFecMaxWindow); /* pre-allocated accumulator row (no 1.4-9 KB stack array) */
    std::memset(repair_sym, 0, max_sym);
    for (uint32_t j = 0u; j < win_cnt; ++j) {
        const uint8_t coef = gf256_cauchy_coef(row_id, window_col(base_seq, lanes_, j));
        gf256_mul_add_region(repair_sym, sym((oldest_idx + j) % window_size_), coef, max_sym);
    }

    ChronoHeader hdr{};
    hdr.magic          = kChronoMagic;
    hdr.version_flags  = kFlagIsFec;
    hdr.tile_id        = 0xFFu;
    hdr.tile_ch_offset = (lanes_ > 1u) ? static_cast<uint8_t>(lanes_) : uint8_t{ 0u }; /* interleave stride */
    hdr.tile_ch_count  = 0u;
    hdr.frame_samples  = frame_samples;
    hdr.payload_len    = static_cast<uint16_t>(kFecRepairHdrBytes + max_sym);
    hdr.stream_id      = stream_id;
    hdr.pkt_seq        = repair_seq_;
    repair_seq_ += lanes_;
    hdr.sample_seq_64  = sample_seq_64;
    hdr.capture_pts_ns = capture_pts_ns;

    size_t pos = serialize_chrono_header(hdr, out_repair.bytes);
    put_u32_le(out_repair.bytes + pos + 0u, base_seq);
    out_repair.bytes[pos + 4u] = static_cast<uint8_t>(win_cnt);
    out_repair.bytes[pos + 5u] = row_id;
    put_u16_le(out_repair.bytes + pos + 6u, max_sym);
    pos += kFecRepairHdrBytes;

    std::memcpy(out_repair.bytes + pos, repair_sym, max_sym);
    pos += max_sym;

    out_repair.pkt_seq = hdr.pkt_seq;
    out_repair.len     = static_cast<uint16_t>(pos);
    return true;
}

/* ==================== EwRlcLaneEncoder ==================== */

EwRlcLaneEncoder::EwRlcLaneEncoder(uint32_t lanes, uint32_t window_size, size_t sym_stride)
    : enc_(std::clamp<uint32_t>(lanes, 1u, kFecMaxLanes), EwRlcEncoder(window_size, sym_stride)), next_lane_(0u) {
    for (uint32_t i = 0u; i < enc_.size(); ++i) enc_[i].set_lane(this->lanes(), i);
}

void EwRlcLaneEncoder::push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len) {
    enc_[pkt_seq % lanes()].push_media_packet(pkt_seq, pkt_bytes, pkt_len);
}

bool EwRlcLaneEncoder::generate_repair_packet(
    uint32_t          stream_id,
    uint64_t          sample_seq_64,
    uint64_t          capture_pts_ns,
    uint16_t          frame_samples,
    EncodedUdpPacket &out_repair
) {
    EwRlcEncoder &e = enc_[next_lane_];
    next_lane_ = (next_lane_ + 1u) % lanes();
    return e.generate_repair_packet(stream_id, sample_seq_64, capture_pts_ns, frame_samples, out_repair);
}

/* ==================== XorParityEncoder ==================== */

XorParityEncoder::XorParityEncoder(size_t sym_stride)
    : stride_(std::clamp(sym_stride, kFecStdSymStride, fec_sym_stride_for(kChronoMaxUdpBytes))),
      pool_(static_cast<size_t>(kXorLanes) * stride_, 0u), lanes_{}, ready_mask_(0u), repairs_(0u) {
    reset();
}

void XorParityEncoder::reset() {
    for (Lane &l : lanes_) {
        l.count   = 0u;
        l.max_sym = 0u;
    }
    std::memset(pool_.data(), 0, pool_.size());
    ready_mask_ = 0u;
    repairs_    = 0u;
}

bool XorParityEncoder::push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len) {
    if (pkt_bytes == nullptr || pkt_len == 0u || static_cast<size_t>(pkt_len) + 2u > stride_ ||
        static_cast<size_t>(pkt_len) + 2u + kChronoHeaderBytes + kFecRepairHdrBytes > kChronoMaxUdpBytes) return false;
    Lane &l = lanes_[pkt_seq % kXorLanes];
    uint8_t *a = acc(pkt_seq % kXorLanes);
    if (l.count == 0u) l.base_seq = pkt_seq;
    else if (pkt_seq != l.base_seq + l.count * kXorLanes) return false; /* gap in the send order: never happens */
    a[0] ^= static_cast<uint8_t>(pkt_len & 0xFFu);
    a[1] ^= static_cast<uint8_t>(pkt_len >> 8);
    gf256_mul_add_region(a + 2u, pkt_bytes, 1u, pkt_len); /* coefficient 1 = plain SIMD XOR */
    const uint16_t sym = static_cast<uint16_t>(pkt_len + 2u);
    if (sym > l.max_sym) l.max_sym = sym;
    if (++l.count == kXorBlock) {
        ready_mask_ |= 1u << (pkt_seq % kXorLanes);
        return true;
    }
    return false;
}

bool XorParityEncoder::pop_repair_packet(uint32_t stream_id, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                         uint16_t frame_samples, EncodedUdpPacket &out, bool flush) {
    uint32_t lane = kXorLanes;
    for (uint32_t i = 0u; i < kXorLanes; ++i) {
        if ((ready_mask_ & (1u << i)) != 0u || (flush && lanes_[i].count > 0u)) { lane = i; break; }
    }
    if (lane == kXorLanes) return false;
    Lane &l = lanes_[lane];
    ChronoHeader hdr{};
    hdr.magic          = kChronoMagic;
    hdr.version_flags  = kFlagIsFec;
    hdr.tile_id        = 0xFFu;
    hdr.tile_ch_offset = static_cast<uint8_t>(kXorLanes); /* interleave stride */
    hdr.tile_ch_count  = 0u;
    hdr.frame_samples  = frame_samples;
    hdr.payload_len    = static_cast<uint16_t>(kFecRepairHdrBytes + l.max_sym);
    hdr.stream_id      = stream_id;
    hdr.pkt_seq        = kRepairSeqBase + repairs_++; /* repair numbering space, as EW-RLC */
    hdr.sample_seq_64  = sample_seq_64;
    hdr.capture_pts_ns = capture_pts_ns;
    size_t pos = serialize_chrono_header(hdr, out.bytes);
    put_u32_le(out.bytes + pos + 0u, l.base_seq);
    out.bytes[pos + 4u] = static_cast<uint8_t>(l.count);
    out.bytes[pos + 5u] = kFecXorRowId;
    put_u16_le(out.bytes + pos + 6u, l.max_sym);
    pos += kFecRepairHdrBytes;
    std::memcpy(out.bytes + pos, acc(lane), l.max_sym);
    pos += l.max_sym;
    out.pkt_seq = hdr.pkt_seq;
    out.len     = static_cast<uint16_t>(pos);
    std::memset(acc(lane), 0, l.max_sym);
    l.count   = 0u;
    l.max_sym = 0u;
    ready_mask_ &= ~(1u << lane);
    return true;
}

/* ==================== Raid6Encoder ==================== */

Raid6Encoder::Raid6Encoder(size_t sym_stride, Raid6Geometry g)
    : g_{ std::clamp<uint32_t>(g.lanes, 1u, kRaid6Lanes), std::clamp<uint32_t>(g.block, 2u, kFecMaxWindow), g.delay_p, g.delay_q },
      stride_(std::clamp(sym_stride, kFecStdSymStride, fec_sym_stride_for(kChronoMaxUdpBytes))),
      pool_(static_cast<size_t>(4u * kRaid6Lanes) * stride_ + 64u, 0u), base_(nullptr), lanes_{}, pend_{}, media_ctr_(0u), repairs_(0u) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(pool_.data());
    base_ = pool_.data() + ((64u - (p & 63u)) & 63u);
    reset();
}

void Raid6Encoder::reset() {
    for (Lane &l : lanes_) { l.count = 0u; l.max_sym = 0u; l.cur = 0u; }
    for (Pending &d : pend_) { d.p_left = d.q_left = false; }
    media_ctr_ = 0u;
    repairs_   = 0u;
}

void Raid6Encoder::close_block(uint32_t li) {
    Lane &l = lanes_[li];
    Pending &d = pend_[li];
    d.p_left = d.q_left = true;
    d.base_seq = l.base_seq; d.count = l.count; d.max_sym = l.max_sym;
    d.due_p = media_ctr_ + g_.delay_p;
    d.due_q = media_ctr_ + g_.delay_q;
    /* the closed pair is kept as it is (no copy); the next block accumulates into the other pair from scratch */
    l.cur ^= 1u;
    l.count = 0u; l.max_sym = 0u;
}

namespace {
/* acc[o .. o + n) op= coef * src: XOR / multiply-add below `valid`, store at and above it */
inline void acc_span(uint8_t *acc, size_t o, const uint8_t *src, size_t n, uint8_t coef, size_t valid) {
    if (n == 0u) return;
    if (o < valid) {
        const size_t k = std::min(n, valid - o);
        gf256_mul_add_region(acc + o, src, coef, k);
        o += k; src += k; n -= k;
    }
    if (n > 0u) gf256_mul_set_region(acc + o, src, coef, n);
}
} /* namespace */

void Raid6Encoder::accumulate(uint32_t li, uint32_t pkt_seq, const uint8_t *head, uint16_t hlen, const uint8_t *body, uint16_t blen) {
    Lane &l = lanes_[li];
    if (l.count == 0u) l.base_seq = pkt_seq;
    if (pkt_seq != l.base_seq + l.count * g_.lanes) return;
    const uint8_t c  = gf256_cauchy_coef(kRaid6RowId, window_col(l.base_seq, g_.lanes, l.count));
    const uint16_t pkt_len = static_cast<uint16_t>(hlen + blen);
    const uint8_t len_le[2] = { static_cast<uint8_t>(pkt_len & 0xFFu), static_cast<uint8_t>(pkt_len >> 8) };
    uint8_t *P = row(li, l.cur, false), *Q = row(li, l.cur, true);
    const size_t valid = l.count == 0u ? 0u : l.max_sym;
    acc_span(P, 0u, len_le, 2u, 1u, valid);
    acc_span(Q, 0u, len_le, 2u, c, valid);
    acc_span(P, 2u, head, hlen, 1u, valid);
    acc_span(Q, 2u, head, hlen, c, valid);
    acc_span(P, 2u + hlen, body, blen, 1u, valid);
    acc_span(Q, 2u + hlen, body, blen, c, valid);
    const uint16_t sym = static_cast<uint16_t>(pkt_len + 2u);
    if (l.count == 0u || sym > l.max_sym) l.max_sym = sym;
    /* the previous block's rows are due long before this one closes (lanes x M media apart vs delay_q) */
    if (++l.count == g_.block && !pend_[li].p_left && !pend_[li].q_left) close_block(li);
}

bool Raid6Encoder::any_due() const {
    for (uint32_t li = 0u; li < g_.lanes; ++li) {
        const Pending &d = pend_[li];
        if ((d.p_left && d.due_p <= media_ctr_) || (d.q_left && d.due_q <= media_ctr_)) return true;
    }
    return false;
}

bool Raid6Encoder::push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len) {
    return push_media_iov(pkt_seq, pkt_bytes, pkt_len, nullptr, 0u);
}

bool Raid6Encoder::push_media_iov(uint32_t pkt_seq, const uint8_t *head, uint16_t hlen, const uint8_t *body, uint16_t blen) {
    const size_t pkt_len = static_cast<size_t>(hlen) + blen;
    if (head == nullptr || hlen == 0u || (blen > 0u && body == nullptr) || pkt_len + 2u > stride_ ||
        pkt_len + 2u + kChronoHeaderBytes + kFecRepairHdrBytes > kChronoMaxUdpBytes) return false;
    ++media_ctr_;
    accumulate(pkt_seq % g_.lanes, pkt_seq, head, hlen, body, blen);
    return any_due();
}

size_t Raid6Encoder::emit_header(uint32_t li, bool is_p, uint32_t stream_id, uint64_t sseq, uint64_t pts, uint16_t fs, uint8_t *out) {
    const Pending &d = pend_[li];
    ChronoHeader hdr{};
    hdr.magic          = kChronoMagic;
    hdr.version_flags  = kFlagIsFec;
    hdr.tile_id        = 0xFFu;
    hdr.tile_ch_offset = static_cast<uint8_t>(g_.lanes);
    hdr.tile_ch_count  = 0u;
    hdr.frame_samples  = fs;
    hdr.payload_len    = static_cast<uint16_t>(kFecRepairHdrBytes + d.max_sym);
    hdr.stream_id      = stream_id;
    hdr.pkt_seq        = kRepairSeqBase + repairs_++;
    hdr.sample_seq_64  = sseq;
    hdr.capture_pts_ns = pts;
    size_t pos = serialize_chrono_header(hdr, out);
    put_u32_le(out + pos + 0u, d.base_seq);
    out[pos + 4u] = static_cast<uint8_t>(d.count);
    out[pos + 5u] = is_p ? kFecXorRowId : kRaid6RowId;
    put_u16_le(out + pos + 6u, d.max_sym);
    return pos + kFecRepairHdrBytes;
}

bool Raid6Encoder::next_due(bool flush, uint32_t &li_out, bool &is_p) {
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t li = 0u; li < g_.lanes; ++li) {
            Pending &d = pend_[li];
            if (d.p_left && (flush || d.due_p <= media_ctr_)) { d.p_left = false; li_out = li; is_p = true;  return true; }
            if (d.q_left && (flush || d.due_q <= media_ctr_)) { d.q_left = false; li_out = li; is_p = false; return true; }
        }
        if (!flush) return false;
        bool any = false;
        for (uint32_t li = 0u; li < g_.lanes; ++li) {
            if (lanes_[li].count > 0u) { close_block(li); any = true; }
        }
        if (!any) return false;
    }
    return false;
}

bool Raid6Encoder::pop_repair_iov(uint32_t stream_id, uint64_t sseq, uint64_t pts, uint16_t fs, FecRepairIov &out, bool flush) {
    uint32_t li = 0u;
    bool is_p = false;
    if (!next_due(flush, li, is_p)) return false;
    (void)emit_header(li, is_p, stream_id, sseq, pts, fs, out.hdr);
    out.sym     = row(li, lanes_[li].cur ^ 1u, !is_p);
    out.sym_len = pend_[li].max_sym;
    out.pkt_seq = kRepairSeqBase + repairs_ - 1u;
    return true;
}

bool Raid6Encoder::pop_repair_packet(uint32_t stream_id, uint64_t sseq, uint64_t pts, uint16_t fs, EncodedUdpPacket &out, bool flush) {
    FecRepairIov r;
    if (!pop_repair_iov(stream_id, sseq, pts, fs, r, flush)) return false;
    std::memcpy(out.bytes, r.hdr, sizeof(r.hdr));
    std::memcpy(out.bytes + sizeof(r.hdr), r.sym, r.sym_len);
    out.pkt_seq = r.pkt_seq;
    out.len     = static_cast<uint16_t>(sizeof(r.hdr) + r.sym_len);
    return true;
}

/* ==================== EwRlcDecoder ==================== */

EwRlcDecoder::EwRlcDecoder(uint32_t known_cache, size_t sym_stride)
    : stride_(std::clamp(sym_stride, kFecStdSymStride, fec_sym_stride_for(kChronoMaxUdpBytes))), known_size_(64u), eqs_(kMaxEquations) {
    while (known_size_ < known_cache && known_size_ < 4096u) known_size_ <<= 1u;
    known_.resize(known_size_);
    /* every buffer is allocated here, once: nothing on the packet path allocates or puts a symbol on the stack */
    known_pool_.assign(static_cast<size_t>(known_size_) * stride_, 0u);
    eq_pool_.assign(static_cast<size_t>(kMaxEquations) * stride_, 0u);
    gj_pool_.assign(static_cast<size_t>(kMaxEquations + 1u) * stride_, 0u);
    for (uint32_t i = 0u; i < known_size_; ++i) known_[i].sym = known_pool_.data() + static_cast<size_t>(i) * stride_;
    for (uint32_t i = 0u; i < kMaxEquations; ++i) eqs_[i].rhs = eq_pool_.data() + static_cast<size_t>(i) * stride_;
    reset();
}

void EwRlcDecoder::reset() {
    for (uint32_t i = 0u; i < known_size_; ++i) known_[i].valid = false;
    for (uint32_t i = 0u; i < kMaxEquations; ++i)   eqs_[i].active  = false;
}

const EwRlcDecoder::KnownPkt *EwRlcDecoder::find_known(uint32_t stream_id, uint32_t pkt_seq) const {
    const KnownPkt &k = known_[pkt_seq & (known_size_ - 1u)];
    if (k.valid && k.stream_id == stream_id && k.pkt_seq == pkt_seq) {
        return &k;
    }
    return nullptr;
}

void EwRlcDecoder::store_known(
    uint32_t       stream_id,
    uint32_t       pkt_seq,
    const uint8_t *pkt_bytes,
    uint16_t       pkt_len
) {
    if (static_cast<size_t>(pkt_len) + 2u > stride_) return;
    KnownPkt &k = known_[pkt_seq & (known_size_ - 1u)];
    k.valid     = true;
    k.stream_id = stream_id;
    k.pkt_seq   = pkt_seq;
    k.pkt_len   = pkt_len;
    put_u16_le(k.sym, pkt_len);
    std::memcpy(k.sym + 2u, pkt_bytes, pkt_len);
    std::memset(k.sym + 2u + pkt_len, 0, stride_ - (static_cast<size_t>(pkt_len) + 2u));
}

void EwRlcDecoder::substitute_known_into_eq(Equation &eq) {
    if (!eq.active) return;
    for (uint32_t j = 0u; j < eq.win_count; ++j) {
        const uint8_t c = eq.coeffs[j];
        if (c == 0u) continue;
        const KnownPkt *kp = find_known(eq.stream_id, eq.base_seq + j * eq.stride);
        if (kp != nullptr) {
            const size_t n = std::min(static_cast<size_t>(eq.sym_bytes), static_cast<size_t>(kp->pkt_len) + 2u);
            gf256_mul_add_region(eq.rhs, kp->sym, c, n);
            eq.coeffs[j] = 0u;
        }
    }
}

void EwRlcDecoder::solve_equations(
    const Equation                &key,
    std::vector<EncodedUdpPacket> &out_delivered,
    uint32_t                      &recovered_cnt
) {
    const uint32_t stream_id = key.stream_id;
    const uint8_t  stride    = key.stride;
    const uint32_t lane      = key.base_seq % stride;
    /* Repeat on-the-fly Gauss-Jordan reduction until no new packets are recovered */
    bool progress = true;
    while (progress) {
        progress = false;

        /* 1. Substitute all currently known packets & check for single-unknown equations */
        for (uint32_t e = 0u; e < kMaxEquations; ++e) {
            if (!eqs_[e].active || !same_lane(eqs_[e], stream_id, stride, lane)) continue;
            substitute_known_into_eq(eqs_[e]);

            uint32_t nz_cnt = 0u;
            uint32_t last_j = 0u;
            for (uint32_t j = 0u; j < eqs_[e].win_count; ++j) {
                if (eqs_[e].coeffs[j] != 0u) {
                    ++nz_cnt;
                    last_j = j;
                }
            }

            if (nz_cnt == 0u) {
                eqs_[e].active = false;
            } else if (nz_cnt == 1u) {
                /* Direct single-unknown recovery! */
                const uint8_t inv_c = gf256_inv(eqs_[e].coeffs[last_j]);
                gf256_scale_region(eqs_[e].rhs, inv_c, eqs_[e].sym_bytes);

                const uint32_t rec_seq = eqs_[e].base_seq + last_j * stride;
                const uint16_t rec_len = get_u16_le(eqs_[e].rhs);
                eqs_[e].active = false;

                if (rec_len >= kChronoHeaderBytes &&
                    static_cast<size_t>(rec_len) + 2u <= eqs_[e].sym_bytes &&
                    rec_len <= kChronoMaxUdpBytes &&
                    find_known(eqs_[e].stream_id, rec_seq) == nullptr) {
                    store_known(eqs_[e].stream_id, rec_seq, eqs_[e].rhs + 2u, rec_len);

                    EncodedUdpPacket rec{};
                    rec.pkt_seq = rec_seq;
                    rec.len     = rec_len;
                    std::memcpy(rec.bytes, eqs_[e].rhs + 2u, rec_len);
                    out_delivered.push_back(rec);
                    ++recovered_cnt;
                    progress = true;
                }
            }
        }

        if (progress) continue;

        /*
         * XOR parity rows are solved by single-unknown substitution only, unless the lane also holds a Cauchy row
         * (RAID-6 P + Q): then both enter Gauss-Jordan together (2 erasures per block).
         */
        bool lane_has_q = false;
        for (uint32_t e = 0u; e < kMaxEquations && !lane_has_q; ++e) {
            lane_has_q = eqs_[e].active && !eqs_[e].xor_only && same_lane(eqs_[e], stream_id, stride, lane);
        }
        if (!lane_has_q) break;

        /* 2. Multi-unknown Gauss-Jordan elimination over active equations */
        /* Gather distinct active unknown pkt_seqs (up to 32) */
        uint32_t unk_seqs[32];
        uint32_t num_unk = 0u;
        uint32_t active_idx[kMaxEquations];
        uint32_t num_act = 0u;

        for (uint32_t e = 0u; e < kMaxEquations; ++e) {
            if (!eqs_[e].active || !same_lane(eqs_[e], stream_id, stride, lane)) continue;
            /* An equation whose unknowns do not all fit must be left out: ignoring one of its
               unknowns would "solve" it into a corrupt packet. */
            uint32_t fresh = 0u;
            for (uint32_t j = 0u; j < eqs_[e].win_count; ++j) {
                if (eqs_[e].coeffs[j] == 0u) continue;
                bool seen = false;
                for (uint32_t u = 0u; u < num_unk && !seen; ++u) seen = unk_seqs[u] == eqs_[e].base_seq + j * stride;
                if (!seen) ++fresh;
            }
            if (num_unk + fresh > 32u) continue;
            active_idx[num_act++] = e;
            for (uint32_t j = 0u; j < eqs_[e].win_count; ++j) {
                if (eqs_[e].coeffs[j] == 0u) continue;
                const uint32_t seq = eqs_[e].base_seq + j * stride;
                bool found = false;
                for (uint32_t u = 0u; u < num_unk; ++u) {
                    if (unk_seqs[u] == seq) { found = true; break; }
                }
                if (!found && num_unk < 32u) {
                    unk_seqs[num_unk++] = seq;
                }
            }
        }

        if (num_act < 2u || num_unk < 2u) {
            break;
        }

        /* Build dense matrix M[num_act][num_unk] + RHS copy for Gauss-Jordan */
        uint8_t  mat[kMaxEquations][32] = {};
        uint8_t *rhs_tmp[kMaxEquations];
        uint16_t max_sym = 0u;

        for (uint32_t r = 0u; r < num_act; ++r) {
            const Equation &eq = eqs_[active_idx[r]];
            if (eq.sym_bytes > max_sym) max_sym = eq.sym_bytes;
            rhs_tmp[r] = gj_pool_.data() + static_cast<size_t>(r) * stride_;
            std::memset(rhs_tmp[r], 0, stride_);
            std::memcpy(rhs_tmp[r], eq.rhs, eq.sym_bytes);
            for (uint32_t j = 0u; j < eq.win_count; ++j) {
                if (eq.coeffs[j] == 0u) continue;
                const uint32_t seq = eq.base_seq + j * stride;
                for (uint32_t u = 0u; u < num_unk; ++u) {
                    if (unk_seqs[u] == seq) {
                        mat[r][u] = eq.coeffs[j];
                        break;
                    }
                }
            }
        }

        /* Perform Gauss-Jordan elimination */
        uint32_t pivot_row = 0u;
        for (uint32_t col = 0u; col < num_unk && pivot_row < num_act; ++col) {
            uint32_t sel = num_act;
            for (uint32_t r = pivot_row; r < num_act; ++r) {
                if (mat[r][col] != 0u) { sel = r; break; }
            }
            if (sel == num_act) continue;

            if (sel != pivot_row) {
                for (uint32_t c = 0u; c < num_unk; ++c) std::swap(mat[pivot_row][c], mat[sel][c]);
                std::swap(rhs_tmp[pivot_row], rhs_tmp[sel]); /* rows are pointers into gj_pool_: no copy */
            }

            const uint8_t inv_p = gf256_inv(mat[pivot_row][col]);
            if (inv_p != 1u) {
                for (uint32_t c = 0u; c < num_unk; ++c) {
                    mat[pivot_row][c] = gf256_mul(mat[pivot_row][c], inv_p);
                }
                gf256_scale_region(rhs_tmp[pivot_row], inv_p, max_sym);
            }

            for (uint32_t r = 0u; r < num_act; ++r) {
                if (r == pivot_row) continue;
                const uint8_t factor = mat[r][col];
                if (factor == 0u) continue;
                for (uint32_t c = 0u; c < num_unk; ++c) {
                    mat[r][c] ^= gf256_mul(factor, mat[pivot_row][c]);
                }
                gf256_mul_add_region(rhs_tmp[r], rhs_tmp[pivot_row], factor, max_sym);
            }
            ++pivot_row;
        }

        /* Extract any rows that solved down to a single unit unknown */
        for (uint32_t r = 0u; r < pivot_row; ++r) {
            uint32_t nz = 0u;
            uint32_t u_col = 0u;
            for (uint32_t c = 0u; c < num_unk; ++c) {
                if (mat[r][c] != 0u) { ++nz; u_col = c; }
            }
            if (nz == 1u && mat[r][u_col] == 1u) {
                const uint32_t rec_seq = unk_seqs[u_col];
                const uint16_t rec_len = get_u16_le(rhs_tmp[r]);
                if (rec_len >= kChronoHeaderBytes &&
                    static_cast<size_t>(rec_len) + 2u <= max_sym &&
                    rec_len <= kChronoMaxUdpBytes &&
                    find_known(stream_id, rec_seq) == nullptr) {
                    store_known(stream_id, rec_seq, rhs_tmp[r] + 2u, rec_len);

                    EncodedUdpPacket rec{};
                    rec.pkt_seq = rec_seq;
                    rec.len     = rec_len;
                    std::memcpy(rec.bytes, rhs_tmp[r] + 2u, rec_len);
                    out_delivered.push_back(rec);
                    ++recovered_cnt;
                    progress = true;
                }
            }
        }
    }
}

void EwRlcDecoder::push_packet(
    const uint8_t                 *pkt_bytes,
    uint16_t                       pkt_len,
    std::vector<EncodedUdpPacket> &out_delivered,
    uint32_t                      *out_fec_recovered_count
) {
    uint32_t rec_cnt = 0u;
    ChronoHeader hdr{};
    if (!parse_chrono_header(pkt_bytes, pkt_len, hdr)) {
        if (out_fec_recovered_count != nullptr) *out_fec_recovered_count = 0u;
        return;
    }

    if ((hdr.version_flags & kFlagIsFec) == 0u) {
        /* Media packet: multipath deduplication by (stream_id, pkt_seq) */
        if (find_known(hdr.stream_id, hdr.pkt_seq) != nullptr) {
            if (out_fec_recovered_count != nullptr) *out_fec_recovered_count = 0u;
            return;
        }
        store_known(hdr.stream_id, hdr.pkt_seq, pkt_bytes, pkt_len);
        /* Equations further back than the known-packet cache can never be completed */
        for (uint32_t i = 0u; i < kMaxEquations; ++i) {
            if (eqs_[i].active && eqs_[i].stream_id == hdr.stream_id &&
                static_cast<int32_t>(hdr.pkt_seq - eqs_[i].base_seq) > static_cast<int32_t>(known_size_)) {
                eqs_[i].active = false;
            }
        }

        EncodedUdpPacket pkt{};
        pkt.pkt_seq = hdr.pkt_seq;
        pkt.len     = pkt_len;
        std::memcpy(pkt.bytes, pkt_bytes, pkt_len);
        out_delivered.push_back(pkt);

        /* Only an equation that contains this packet can have become solvable */
        for (uint32_t i = 0u; i < kMaxEquations; ++i) {
            const Equation &eq = eqs_[i];
            if (!eq.active || eq.stream_id != hdr.stream_id) continue;
            const uint32_t off = hdr.pkt_seq - eq.base_seq;
            if (off % eq.stride == 0u && off / eq.stride < eq.win_count && eq.coeffs[off / eq.stride] != 0u) {
                const Equation key = eq;
                solve_equations(key, out_delivered, rec_cnt);
            }
        }
    } else {
        /* FEC Repair packet */
        if (pkt_len < kChronoHeaderBytes + kFecRepairHdrBytes) {
            if (out_fec_recovered_count != nullptr) *out_fec_recovered_count = 0u;
            return;
        }
        const uint8_t *rp = pkt_bytes + kChronoHeaderBytes;
        const uint32_t base_seq  = get_u32_le(rp + 0u);
        const uint8_t  win_count = rp[4];
        const uint8_t  row_id    = rp[5];
        const uint16_t sym_bytes = get_u16_le(rp + 6u);
        const uint8_t  stride    = (hdr.tile_ch_offset > 1u) ? hdr.tile_ch_offset : uint8_t{ 1u };

        if (stride > kFecMaxLanes || win_count == 0u || win_count > kFecMaxWindow ||
            sym_bytes < 2u || sym_bytes > stride_ ||
            kChronoHeaderBytes + kFecRepairHdrBytes + sym_bytes != pkt_len) {
            if (out_fec_recovered_count != nullptr) *out_fec_recovered_count = 0u;
            return;
        }

        /* Find free equation slot (or evict the oldest, by signed modular age: survives the 2^32 wrap) */
        uint32_t slot = kMaxEquations;
        uint32_t oldest_slot = 0u;
        int32_t  oldest_age  = INT32_MIN;
        for (uint32_t i = 0u; i < kMaxEquations; ++i) {
            if (!eqs_[i].active) {
                slot = i;
                break;
            }
            const int32_t age = static_cast<int32_t>(base_seq - eqs_[i].base_seq);
            if (age > oldest_age) {
                oldest_age  = age;
                oldest_slot = i;
            }
        }
        if (slot == kMaxEquations) slot = oldest_slot;

        Equation &eq = eqs_[slot];
        eq.active    = true;
        eq.stream_id = hdr.stream_id;
        eq.base_seq  = base_seq;
        eq.stride    = stride;
        eq.win_count = win_count;
        eq.sym_bytes = sym_bytes;
        eq.xor_only  = row_id == kFecXorRowId;
        for (uint32_t j = 0u; j < kFecMaxWindow; ++j) {
            eq.coeffs[j] = (j < win_count) ? (eq.xor_only ? uint8_t{ 1u } : gf256_cauchy_coef(row_id, window_col(base_seq, stride, j)))
                                           : uint8_t{ 0u };
        }
        std::memset(eq.rhs, 0, stride_);
        std::memcpy(eq.rhs, rp + kFecRepairHdrBytes, sym_bytes);

        const Equation key = eq;
        solve_equations(key, out_delivered, rec_cnt);
    }

    if (out_fec_recovered_count != nullptr) {
        *out_fec_recovered_count = rec_cnt;
    }
}

} /* namespace ulac::transport */
