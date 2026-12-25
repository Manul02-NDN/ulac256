#include <cstdlib> /* _byteswap_uint64 (MSVC) */
#include <cstring>
#include "ulac_internal.hpp"

namespace ulac::dsp {

namespace {

inline constexpr uint32_t kProbBits  = 12u;
inline constexpr uint32_t kProbScale = 1u << kProbBits; /* 4096 */
inline constexpr uint32_t kRansL     = 1u << 23;

inline void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline uint16_t read_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u64_le(uint8_t *p, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8u));
    }
    return v;
}

/* v1.7.2 rans_enc_put (state / freq division) replaced by rans_enc_put_sym below: same states, see RansEncSym */

inline uint8_t rans_dec_get(
    uint32_t       &state,
    const uint16_t *freq,
    const uint16_t *start,
    const uint8_t  *sym_lut,
    const uint8_t *&ptr,
    const uint8_t  *end
) {
    const uint32_t cf  = state & (kProbScale - 1u);
    const uint8_t  sym = sym_lut[cf];
    state = static_cast<uint32_t>(freq[sym]) * (state >> kProbBits) + cf - start[sym];
    while (state < kRansL) {
        if (ptr >= end) {
            return static_cast<uint8_t>(kHybridAlphabet); /* error sentinel */
        }
        state = (state << 8) | static_cast<uint32_t>(*ptr++);
    }
    return sym;
}

/*
 * v1.8.0 encoder symbol: state / freq via an exact 32x32->64 reciprocal (the rans_byte construction): for every
 * state < 2^31 (the encoder bound: state < x_max = 2^19 * freq <= 2^31) it gives the same quotient as the division,
 * so the coded state is identical. freq == 1 uses rcp = ~0 with the start + 4095 bias (q = x - 1).
 * Checked against rans_enc_put for every freq 1..4096 on edge and random states.
 */
struct RansEncSym {
    uint32_t x_max;
    uint32_t rcp;
    uint32_t bias;
    uint16_t cmpl;
    uint16_t shift;
};

inline void rans_enc_sym_init(RansEncSym &e, uint16_t start, uint16_t freq) {
    e.x_max = ((kRansL >> kProbBits) << 8) * static_cast<uint32_t>(freq);
    e.cmpl  = static_cast<uint16_t>(kProbScale - freq);
    if (freq < 2u) {
        e.rcp   = ~0u;
        e.shift = 0u;
        e.bias  = static_cast<uint32_t>(start) + kProbScale - 1u;
    } else {
        uint32_t sh = 0u;
        while (static_cast<uint32_t>(freq) > (1u << sh)) ++sh;
        e.rcp   = static_cast<uint32_t>(((1ULL << (sh + 31u)) + freq - 1u) / freq);
        e.shift = static_cast<uint16_t>(sh - 1u);
        e.bias  = start;
    }
}

inline void rans_enc_put_sym(uint32_t &state, const RansEncSym &e, uint8_t *&rev_ptr, uint8_t *rev_min) {
    uint32_t x = state;
    while (x >= e.x_max) {
        if (rev_ptr > rev_min) {
            *(--rev_ptr) = static_cast<uint8_t>(x & 0xFFu);
        }
        x >>= 8;
    }
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * e.rcp) >> 32) >> e.shift;
    state = x + e.bias + q * e.cmpl;
}

/* Forward bit-writer into temporary buffer (reversed onto end of entropy block) */
struct ExtraBitWriter {
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    uint64_t acc;
    uint32_t bits;
    bool     overflow;

    void init(uint8_t *b, size_t c) {
        buf = b; cap = c; pos = 0u; acc = 0u; bits = 0u; overflow = false;
    }

    void put_bits(uint32_t val, uint32_t nbits) {
        if (nbits == 0u) return;
        acc |= (static_cast<uint64_t>(val) << bits);
        bits += nbits;
        while (bits >= 8u) {
            if (pos < cap) {
                buf[pos++] = static_cast<uint8_t>(acc & 0xFFu);
            } else {
                overflow = true;
            }
            acc >>= 8;
            bits -= 8u;
        }
    }

    size_t flush() {
        if (bits > 0u) {
            if (pos < cap) {
                buf[pos++] = static_cast<uint8_t>(acc & 0xFFu);
            } else {
                overflow = true;
            }
            acc = 0u;
            bits = 0u;
        }
        return overflow ? 0u : pos;
    }
};

/* Backward bit-reader reading from the end of the entropy region toward the start */
struct ReverseBitReader {
    const uint8_t *begin;
    const uint8_t *cur; /* points one past next byte to read backwards */
    uint64_t       acc;
    uint32_t       bits;
    bool           underrun;

    void init(const uint8_t *b, const uint8_t *e) {
        begin = b; cur = e; acc = 0u; bits = 0u; underrun = false;
    }

    void refill() {
        /* v1.7.1: 4 bytes at a time while they exist (bytes cur-1, cur-2, cur-3, cur-4 = big-endian word at cur-4) */
        while (bits <= 32u && cur - begin >= 4) {
            cur -= 4;
            const uint32_t w = (static_cast<uint32_t>(cur[3])) | (static_cast<uint32_t>(cur[2]) << 8) |
                               (static_cast<uint32_t>(cur[1]) << 16) | (static_cast<uint32_t>(cur[0]) << 24);
            acc |= static_cast<uint64_t>(w) << bits;
            bits += 32u;
        }
        while (bits <= 56u && cur > begin) {
            acc |= (static_cast<uint64_t>(*(--cur)) << bits);
            bits += 8u;
        }
    }

    uint32_t get_bits(uint32_t nbits) {
        if (nbits == 0u) return 0u;
        if (bits < nbits) {
            refill();
            if (bits < nbits) {
                underrun = true;
                return 0u;
            }
        }
        const uint32_t mask = (nbits == 32u) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
        const uint32_t v = static_cast<uint32_t>(acc) & mask;
        acc >>= nbits;
        bits -= nbits;
        return v;
    }
};

/* Normalize non-zero histogram counts to exact sum == kProbScale (4096) */
void normalize_histogram(const uint32_t hist[kHybridAlphabet], uint32_t total, uint16_t freq[kHybridAlphabet]) {
    uint32_t sum = 0u;
    uint32_t max_sym = 0u;
    uint32_t max_cnt = 0u;

    for (uint32_t s = 0u; s < kHybridAlphabet; ++s) {
        if (hist[s] == 0u) {
            freq[s] = 0u;
        } else {
            uint32_t f = static_cast<uint32_t>(
                (static_cast<uint64_t>(hist[s]) * kProbScale + (total >> 1)) / total
            );
            if (f == 0u) f = 1u;
            freq[s] = static_cast<uint16_t>(f);
            sum += f;
            if (hist[s] > max_cnt) {
                max_cnt = hist[s];
                max_sym = s;
            }
        }
    }

    /* Fix rounding residual deterministically */
    while (sum > kProbScale) {
        uint32_t best = kHybridAlphabet;
        uint32_t best_f = 1u;
        for (uint32_t s = 0u; s < kHybridAlphabet; ++s) {
            if (freq[s] > best_f) {
                best_f = freq[s];
                best = s;
            }
        }
        if (best >= kHybridAlphabet) break;
        --freq[best];
        --sum;
    }
    while (sum < kProbScale) {
        ++freq[max_sym];
        ++sum;
    }
}

} /* namespace */

size_t rans4_hybrid_encode_tile(
    const uint32_t *u_tile,
    uint32_t        total_samples,
    uint8_t        *out_buf,
    size_t          out_cap
) {
    /*
     * Tile entropy block layout:
     *   [8 bytes] active token bitmask (bits 0..59)
     *   [varint bytes] normalized freq[s] for each active token except the last
     *   [2 bytes] dual_len = total bytes of (rANS4 forward + extra bits backward)
     *   [dual_len bytes]:
     *       forward from start: 4 x uint32_t rANS4 states + rANS4 stream
     *       backward from end:  extra raw bits (byte-reversed)
     */
    if (total_samples == 0u || (total_samples & 3u) != 0u || out_cap < 32u) {
        return 0u;
    }

    uint8_t  tokens[kMaxWideTileChannels * kMaxFrameSize];
    uint32_t hist[kHybridAlphabet] = {};
    /* v1.7.1: wide (32-ch) tiles get 2x scratch; 16-ch tiles keep the v1.6 limits (same raw fallbacks, same bytes) */
    const bool wide_tile = total_samples > kMaxTileChannels * kMaxFrameSize;

    uint8_t extra_tmp[32768];
    ExtraBitWriter ebw;
    ebw.init(extra_tmp, wide_tile ? sizeof(extra_tmp) : 16384u);

    /*
     * 1. Tokenize with HybridUint(4,1), build tile histogram, pack extra bits.
     * v1.8.0: the bit accumulator stores 32 bits at a time (LSB-first, same byte order as ExtraBitWriter::put_bits:
     * identical bytes); 4 histogram copies break the ++hist[tok] store-to-load chain on runs of one token.
     */
    {
        uint32_t h4[4][kHybridAlphabet] = {};
        uint64_t acc = 0u;
        uint32_t bits = 0u;
        size_t   epos = 0u;
        const size_t ecap = ebw.cap;
        for (uint32_t i = 0u; i < total_samples; ++i) {
            const uint32_t u = u_tile[i];
            uint32_t tok;
            if (u < 16u) {
                tok = u;
            } else {
                const uint32_t bl  = floor_log2_u32(u);
                const uint32_t nb  = bl - 1u;
                const uint32_t raw = 16u + ((bl - 4u) << 1) + ((u >> nb) & 1u);
                tok = raw < kHybridAlphabet ? raw : (kHybridAlphabet - 1u);
                acc |= static_cast<uint64_t>(u & ((1u << nb) - 1u)) << bits;
                bits += nb;
                if (bits >= 32u) {
                    if (epos + 4u <= ecap) {
                        write_u32_le(extra_tmp + epos, static_cast<uint32_t>(acc));
                        epos += 4u;
                    } else {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (epos < ecap) extra_tmp[epos++] = static_cast<uint8_t>(acc >> (8u * k));
                            else ebw.overflow = true;
                        }
                    }
                    acc >>= 32;
                    bits -= 32u;
                }
            }
            tokens[i] = static_cast<uint8_t>(tok);
            ++h4[i & 3u][tok];
        }
        for (uint32_t t = 0u; t < kHybridAlphabet; ++t) hist[t] = h4[0][t] + h4[1][t] + h4[2][t] + h4[3][t];
        ebw.pos  = epos;
        ebw.acc  = 0u;
        ebw.bits = 0u;
        while (bits >= 8u) { /* drain whole bytes through the reference writer (same overflow rule) */
            ebw.put_bits(static_cast<uint32_t>(acc & 0xFFu), 8u);
            acc >>= 8;
            bits -= 8u;
        }
        if (bits > 0u) ebw.put_bits(static_cast<uint32_t>(acc), bits);
    }
    const size_t extra_len = ebw.flush();
    if (ebw.overflow) {
        return 0u;
    }

    /* 2. Normalize tile-shared frequency table to PROB_SCALE = 4096 */
    uint16_t freq[kHybridAlphabet];
    uint16_t start[kHybridAlphabet];
    normalize_histogram(hist, total_samples, freq);

    uint64_t mask = 0u;
    uint16_t cum = 0u;
    uint32_t active_syms[kHybridAlphabet];
    uint32_t num_active_syms = 0u;
    for (uint32_t s = 0u; s < kHybridAlphabet; ++s) {
        start[s] = cum;
        if (freq[s] > 0u) {
            mask |= (1ULL << s);
            active_syms[num_active_syms++] = s;
            cum = static_cast<uint16_t>(cum + freq[s]);
        }
    }

    /* 3. Serialize sparse frequency table */
    size_t pos = 0u;
    write_u64_le(out_buf + pos, mask);
    pos += 8u;

    /* Omit last active symbol's frequency (deduced as 4096 - sum) */
    for (uint32_t i = 0u; i + 1u < num_active_syms; ++i) {
        const uint16_t f = freq[active_syms[i]];
        if (pos + 2u > out_cap) return 0u;
        if (f < 128u) {
            out_buf[pos++] = static_cast<uint8_t>(f);
        } else {
            out_buf[pos++] = static_cast<uint8_t>((f & 0x7Fu) | 0x80u);
            out_buf[pos++] = static_cast<uint8_t>(f >> 7);
        }
    }

    /* 4. Encode tokens in reverse across 4 interleaved rANS4 states */
    uint8_t rans_scratch[16384];
    uint8_t *rev_ptr = rans_scratch + sizeof(rans_scratch);
    uint8_t *const rev_min = wide_tile ? rans_scratch : rans_scratch + (sizeof(rans_scratch) - 8192u);

    RansEncSym esym[kHybridAlphabet];
    for (uint32_t k = 0u; k < num_active_syms; ++k) {
        const uint32_t sy = active_syms[k];
        rans_enc_sym_init(esym[sy], start[sy], freq[sy]);
    }
    uint32_t st[4] = { kRansL, kRansL, kRansL, kRansL };
    for (uint32_t i = total_samples; i > 0u; i -= 4u) {
        rans_enc_put_sym(st[3], esym[tokens[i - 1u]], rev_ptr, rev_min);
        rans_enc_put_sym(st[2], esym[tokens[i - 2u]], rev_ptr, rev_min);
        rans_enc_put_sym(st[1], esym[tokens[i - 3u]], rev_ptr, rev_min);
        rans_enc_put_sym(st[0], esym[tokens[i - 4u]], rev_ptr, rev_min);
    }
    if (rev_ptr == rev_min) {
        return 0u;
    }

    const size_t rans_stream_len = static_cast<size_t>((rans_scratch + sizeof(rans_scratch)) - rev_ptr);
    const size_t dual_len = 16u + rans_stream_len + extra_len;
    if (pos + 2u + dual_len > out_cap || dual_len > 65535u) {
        return 0u;
    }

    write_u16_le(out_buf + pos, static_cast<uint16_t>(dual_len));
    pos += 2u;

    /* Write rANS4 forward from start of dual region */
    uint8_t *dual_start = out_buf + pos;
    write_u32_le(dual_start + 0u,  st[0]);
    write_u32_le(dual_start + 4u,  st[1]);
    write_u32_le(dual_start + 8u,  st[2]);
    write_u32_le(dual_start + 12u, st[3]);
    uint8_t *p = dual_start + 16u;
    for (size_t i = 0u; i < rans_stream_len; ++i) {
        p[i] = rev_ptr[i];
    }

    /* Write extra raw bits backward from end of dual region */
    uint8_t *dual_end = dual_start + dual_len;
    for (size_t i = 0u; i < extra_len; ++i) {
        dual_end[-1 - static_cast<ptrdiff_t>(i)] = extra_tmp[i];
    }

    return pos + dual_len;
}

/*
 * v1.7.2 one fused rANS4 + HybridUint step (see rans4_hybrid_decode_tile): x' = freq * (x >> 12) + (slot - start),
 * renormalisation from the step's 64-bit byte window, extra bits from the backward window at bit position p.
 */
#if defined(_MSC_VER) && !defined(__clang__)
#define ULAC_FORCE_INLINE __forceinline
#else
#define ULAC_FORCE_INLINE inline __attribute__((always_inline))
#endif
ULAC_FORCE_INLINE void ulac_rans_step(uint32_t &x, const uint32_t *fb, uint64_t wv, uint32_t &off,
                                      const uint8_t *eend, uint64_t &p, const uint32_t *tok_bn, uint32_t *uo) {
    const uint32_t e   = fb[x & (kProbScale - 1u)];
    const uint32_t sym = (e >> 12) & 63u;
    const uint32_t y   = (e >> 18) * (x >> kProbBits) + (e & (kProbScale - 1u));
    /*
     * rans_dec_get() reads a 1st byte iff y < 2^23 and a 2nd iff (y << 8 | b0) < 2^23, i.e. iff y < 2^15 whatever
     * b0 is: the count depends on y only. Branchless: sh = 8 * cnt, bsw = b0 << 8 | b1,
     * cnt 0/1/2 -> y, y << 8 | b0, y << 16 | b0 << 8 | b1 == (y << sh) | (bsw >> (16 - sh)).
     */
    const uint32_t cnt = static_cast<uint32_t>(y < kRansL) + static_cast<uint32_t>(y < (kRansL >> 8));
    const uint32_t v16 = static_cast<uint32_t>(wv >> off) & 0xFFFFu;
    const uint32_t bsw = ((v16 & 0xFFu) << 8) | (v16 >> 8);
    const uint32_t sh  = cnt << 3;
    x = (y << sh) | (bsw >> (16u - sh));
    off += sh;
    const uint8_t *w = eend - 8 - (p >> 3);
    uint64_t v;
    std::memcpy(&v, w, 8u);
#if defined(_MSC_VER) && !defined(__clang__)
    v = _byteswap_uint64(v);
#elif !(defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__))
    v = __builtin_bswap64(v);
#endif
    const uint32_t bn  = tok_bn[sym];
    const uint32_t nb  = bn >> 26;
    const uint32_t ext = static_cast<uint32_t>(v >> (p & 7u)) & ((1u << nb) - 1u);
    p += nb;
    *uo = (bn & 0x03FFFFFFu) | ext;
}

size_t rans4_hybrid_decode_tile(
    const uint8_t *in_buf,
    size_t         in_size,
    uint32_t       total_samples,
    uint32_t      *u_tile
) {
    if (total_samples == 0u || (total_samples & 3u) != 0u || in_size < 10u) {
        return 0u;
    }

    size_t pos = 0u;
    const uint64_t mask = read_u64_le(in_buf + pos);
    pos += 8u;

    uint32_t active_syms[kHybridAlphabet];
    uint32_t num_active_syms = 0u;
    for (uint32_t s = 0u; s < kHybridAlphabet; ++s) {
        if ((mask & (1ULL << s)) != 0u) {
            active_syms[num_active_syms++] = s;
        }
    }
    if (num_active_syms == 0u) {
        return 0u;
    }

    uint16_t freq[kHybridAlphabet] = {};
    uint16_t start[kHybridAlphabet] = {};
    uint32_t sum = 0u;

    for (uint32_t i = 0u; i + 1u < num_active_syms; ++i) {
        if (pos >= in_size) return 0u;
        uint32_t b0 = in_buf[pos++];
        uint32_t f  = b0 & 0x7Fu;
        if ((b0 & 0x80u) != 0u) {
            if (pos >= in_size) return 0u;
            f |= static_cast<uint32_t>(in_buf[pos++]) << 7;
        }
        if (f == 0u || sum + f >= kProbScale) return 0u;
        freq[active_syms[i]] = static_cast<uint16_t>(f);
        sum += f;
    }
    freq[active_syms[num_active_syms - 1u]] = static_cast<uint16_t>(kProbScale - sum);

    /* Build O(1) 4096-entry symbol LUT (v1.7.1: one memset per active symbol) */
    uint8_t sym_lut[kProbScale];
    {
        uint32_t cum = 0u;
        for (uint32_t k = 0u; k < num_active_syms; ++k) {
            const uint32_t s = active_syms[k];
            start[s] = static_cast<uint16_t>(cum);
            std::memset(sym_lut + cum, static_cast<int>(s), freq[s]);
            cum += freq[s];
        }
    }

    if (pos + 2u > in_size) return 0u;
    const uint32_t dual_len = read_u16_le(in_buf + pos);
    pos += 2u;
    if (dual_len < 16u || pos + dual_len > in_size) {
        return 0u;
    }

    const uint8_t *dual_start = in_buf + pos;
    const uint8_t *dual_end   = dual_start + dual_len;
    const uint8_t *rans_ptr   = dual_start;

    uint32_t st[4];
    st[0] = read_u32_le(rans_ptr + 0u);
    st[1] = read_u32_le(rans_ptr + 4u);
    st[2] = read_u32_le(rans_ptr + 8u);
    st[3] = read_u32_le(rans_ptr + 12u);
    rans_ptr += 16u;

    for (int i = 0; i < 4; ++i) {
        if (st[i] < kRansL) return 0u;
    }

    /* 1. Decode 4-way interleaved rANS4 tokens forward */
    uint8_t tokens[kMaxWideTileChannels * kMaxFrameSize];
    uint32_t i = 0u;  /* tokens already turned into values (u_tile) */
    uint64_t p = 0u;  /* extra bits already consumed, counted from dual_end backwards */
    if (num_active_syms == 1u) {
        /* freq == 4096: every step maps the state onto itself and reads no byte (silence / one token) */
        std::memset(tokens, static_cast<int>(active_syms[0]), total_samples);
    } else {
        /*
         * v1.7.2: one packed 32-bit entry per slot replaces the sym -> freq / start chain:
         *   bits 0..11 = slot - start[sym], bits 12..17 = sym, bits 18..30 = freq[sym]
         * so a decode step is one load: x' = freq * (x >> 12) + (slot - start). Same states as rans_dec_get().
         */
        alignas(64) uint32_t slot2fb[kProbScale];
        for (uint32_t k = 0u; k < num_active_syms; ++k) {
            const uint32_t s0 = active_syms[k];
            const uint32_t base = (static_cast<uint32_t>(freq[s0]) << 18) | (s0 << 12);
            uint32_t *d = slot2fb + start[s0];
            const uint32_t f = freq[s0];
            for (uint32_t j = 0u; j < f; ++j) d[j] = base + j;
        }
        /* HybridUint(4,1) detokenisation without branches: value = base | extra, extra has nb bits.
         * Packed: bits 0..25 = base, bits 26..30 = nb (alphabet 60: nb <= 24, base < 2^26) */
        uint32_t tok_bn[64];
        for (uint32_t t0 = 0u; t0 < 64u; ++t0) {
            if (t0 < 16u) { tok_bn[t0] = t0; continue; }
            const uint32_t t = t0 - 16u;
            const uint32_t b = 4u + (t >> 1);
            const uint32_t base = (b < 26u) ? ((1u << b) | ((t & 1u) << (b - 1u))) : 0u;
            tok_bn[t0] = base | ((b - 1u) << 26);
        }
        /*
         * Fused rANS + extra bits. A decode step leaves state >= freq * (state >> 12) >= 2^11, so renormalisation
         * reads at most 2 bytes per state: while >= 8 bytes remain, the 4 states of one step cannot run past the
         * end, and the step's bytes are all inside one 64-bit little-endian word loaded at its start (state k takes
         * its bytes at the offset left by states 0..k-1: a shift, not a dependent load).
         * rans_dec_get() reads a 1st byte iff x < 2^23 and a 2nd iff (x << 8 | b0) < 2^23, i.e. iff x < 2^15 whatever
         * b0 is: the byte count depends on x only. Same bytes, same order, same states.
         * The extra bits of a token are the bit string read backwards from dual_end (bit q = bit (q & 7) of
         * byte dual_end[-1 - (q >> 3)]); a token has at most 24 of them (alphabet 60), so 4 tokens take <= 12 bytes
         * and a 64-bit window at the current position stays inside the dual region while (p >> 3) + 20 <= dual_len.
         * The region boundary between rANS bytes and extra bits is only known at the end: if the extra bits used
         * run past it, the stream is short exactly as the reader below would find it (underrun) -> checked after.
         */
        const uint8_t *eend = dual_end;
        /* the four states, the bit position and the output pointer live in registers (no stack round trips) */
        uint32_t x0 = st[0], x1 = st[1], x2 = st[2], x3 = st[3];
        uint64_t pp = p;
        uint32_t *uo = u_tile + i;
        const uint32_t *fb = slot2fb;
        const uint8_t *rp = rans_ptr;
        const uint32_t n4 = total_samples & ~3u;
        uint32_t ii = i;
        for (; ii < n4 && (dual_end - rp) >= 8 && (pp >> 3) + 20u <= dual_len; ii += 4u, uo += 4) {
            uint64_t wv;
            std::memcpy(&wv, rp, 8u);
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
            wv = __builtin_bswap64(wv);
#endif
            uint32_t off = 0u; /* bits of wv already taken by earlier states of this step */
            ulac_rans_step(x0, fb, wv, off, eend, pp, tok_bn, uo + 0);
            ulac_rans_step(x1, fb, wv, off, eend, pp, tok_bn, uo + 1);
            ulac_rans_step(x2, fb, wv, off, eend, pp, tok_bn, uo + 2);
            ulac_rans_step(x3, fb, wv, off, eend, pp, tok_bn, uo + 3);
            rp += off >> 3;
        }
        st[0] = x0; st[1] = x1; st[2] = x2; st[3] = x3;
        p = pp;
        i = ii;
        rans_ptr = rp;
        for (uint32_t j = i; j < total_samples; j += 4u) {
            const uint8_t t0 = rans_dec_get(st[0], freq, start, sym_lut, rans_ptr, dual_end);
            const uint8_t t1 = rans_dec_get(st[1], freq, start, sym_lut, rans_ptr, dual_end);
            const uint8_t t2 = rans_dec_get(st[2], freq, start, sym_lut, rans_ptr, dual_end);
            const uint8_t t3 = rans_dec_get(st[3], freq, start, sym_lut, rans_ptr, dual_end);
            if (t0 >= kHybridAlphabet || t1 >= kHybridAlphabet ||
                t2 >= kHybridAlphabet || t3 >= kHybridAlphabet) {
                return 0u;
            }
            tokens[j + 0u] = t0;
            tokens[j + 1u] = t1;
            tokens[j + 2u] = t2;
            tokens[j + 3u] = t3;
        }
    }

    /* 2. Read extra raw bits backward from end of dual region */
    const size_t ebytes = static_cast<size_t>(dual_end - rans_ptr);
    if (p > static_cast<uint64_t>(ebytes) * 8u) return 0u; /* the fused loop already ran past the region: underrun */
    ReverseBitReader rbr;
    rbr.init(rans_ptr, dual_end);

    /*
     * v1.7.1 fast path: the extra bits are a bit string read backwards from dual_end; bit p of it is bit (p & 7)
     * of byte dual_end[-1 - (p >> 3)]. Each value is taken from a 64-bit window at its absolute bit position (no
     * refill branches, the only serial dependency is p += nb). Valid while the window stays inside the region;
     * the tail (and any underrun) goes through the original reader, positioned exactly where the fast path stopped.
     */
    {
        const uint8_t *eend = dual_end;
        for (; i < total_samples && ((p >> 3) + 8u) <= ebytes; ++i) {
            const uint8_t *w = eend - 8 - (p >> 3);
            const uint64_t v = (static_cast<uint64_t>(w[7]))       | (static_cast<uint64_t>(w[6]) << 8) |
                               (static_cast<uint64_t>(w[5]) << 16) | (static_cast<uint64_t>(w[4]) << 24) |
                               (static_cast<uint64_t>(w[3]) << 32) | (static_cast<uint64_t>(w[2]) << 40) |
                               (static_cast<uint64_t>(w[1]) << 48) | (static_cast<uint64_t>(w[0]) << 56);
            const uint32_t tok = tokens[i];
            const uint32_t big = (tok >= 16u) ? 1u : 0u;
            const uint32_t t   = big ? tok - 16u : 0u;
            const uint32_t b   = 4u + (t >> 1);
            const uint32_t nb  = big ? (b - 1u) : 0u;
            const uint32_t ext = static_cast<uint32_t>(v >> (p & 7u)) & ((1u << nb) - 1u);
            p += nb;
            u_tile[i] = big ? ((1u << b) | ((t & 1u) << (b - 1u)) | ext) : tok;
        }
        /* hand over to the byte reader: consume whole bytes, keep the partial byte's remaining bits */
        rbr.cur = eend - (p >> 3);
        rbr.acc = 0u;
        rbr.bits = 0u;
        if ((p & 7u) != 0u) {
            --rbr.cur;
            rbr.acc  = static_cast<uint64_t>(*rbr.cur) >> (p & 7u);
            rbr.bits = 8u - static_cast<uint32_t>(p & 7u);
        }
    }
    for (; i < total_samples; ++i) {
        const uint8_t tok = tokens[i];
        if (tok < 16u) { u_tile[i] = tok; continue; }
        const uint8_t nb  = hybrid_uint_extra_bits(tok);
        const uint32_t ext = rbr.get_bits(nb);
        if (rbr.underrun) return 0u;
        uint8_t dummy_nb = 0u;
        u_tile[i] = hybrid_uint_decode(tok, ext, dummy_nb);
    }

    return pos + dual_len;
}

} /* namespace ulac::dsp */
