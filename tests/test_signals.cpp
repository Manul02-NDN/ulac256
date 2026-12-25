#include "test_signals.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ulac::test {

namespace {

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    int32_t next_signed(int32_t max_abs) {
        const uint64_t r = next_u64();
        const int64_t span = static_cast<int64_t>(max_abs) * 2 + 1;
        return static_cast<int32_t>(static_cast<int64_t>(r % static_cast<uint64_t>(span)) - max_abs);
    }
};

/* Pure-integer sine approximation in Q15 (phase in [0, 65536)) */
int32_t isin_q15(uint32_t phase16) {
    phase16 &= 0xFFFFu;
    const bool neg = (phase16 >= 32768u);
    uint32_t x = neg ? (phase16 - 32768u) : phase16;
    if (x > 16384u) x = 32768u - x;
    const int64_t t = static_cast<int64_t>(x);
    const int64_t u2 = (t * t) >> 14;
    const int64_t p = 25736 - (((10583 - ((1306 * u2) >> 14)) * u2) >> 14);
    int64_t val = (t * p) >> 13;
    if (val > 32767) val = 32767;
    return neg ? -static_cast<int32_t>(val) : static_cast<int32_t>(val);
}

inline int32_t clamp_pcm(int64_t v, uint8_t bit_depth) {
    const int64_t max_v = (bit_depth == 16u) ? 32767 : 8388607;
    const int64_t min_v = (bit_depth == 16u) ? -32768 : -8388608;
    if (v > max_v) return static_cast<int32_t>(max_v);
    if (v < min_v) return static_cast<int32_t>(min_v);
    return static_cast<int32_t>(v);
}

inline constexpr uint32_t kMultiToneHz[12] = {
    20u, 45u, 100u, 220u, 440u, 880u, 1760u, 3200u, 5500u, 9600u, 14400u, 20000u
};

int32_t synth_multitone_sample(uint32_t global_n, uint32_t ch_offset, int32_t full_scale) {
    int64_t sum = 0;
    for (uint32_t k = 0u; k < 12u; ++k) {
        const uint64_t phase = (static_cast<uint64_t>(kMultiToneHz[k]) * 65536ULL * global_n) / 48000ULL
                               + static_cast<uint64_t>(ch_offset * 1319u + k * 5471u);
        sum += isin_q15(static_cast<uint32_t>(phase));
    }
    return static_cast<int32_t>((sum * (full_scale / 16)) >> 15);
}

/* Harmonic instrument with -6 dB/oct rolloff (1/h amplitude weighting) */
int32_t synth_harmonic_rolloff_sample(uint32_t global_n, uint32_t f0_hz, uint32_t phase_off, int32_t amp) {
    int64_t sum = 0;
    for (uint32_t h = 1u; h <= 6u; ++h) {
        const uint32_t f = f0_hz * h;
        if (f >= 18000u) break;
        const uint64_t phase = (static_cast<uint64_t>(f) * 65536ULL * global_n) / 48000ULL + phase_off * h;
        sum += static_cast<int64_t>(isin_q15(static_cast<uint32_t>(phase))) / static_cast<int64_t>(h);
    }
    return static_cast<int32_t>((sum * amp) >> 16);
}

int32_t synth_transient_sample(uint32_t n, uint32_t frame_size, uint32_t ch, int32_t full_scale) {
    const uint32_t hit_pos = (ch * 7u + 5u) % frame_size;
    if (n == hit_pos) {
        return (ch & 1u) ? -((full_scale * 7) / 8) : ((full_scale * 7) / 8);
    }
    if (n > hit_pos) {
        const uint32_t dt = n - hit_pos;
        if (dt < 20u) {
            const int64_t env = static_cast<int64_t>(full_scale) >> (1u + (dt / 3u));
            const uint32_t phase = dt * (3800u + (ch % 5u) * 900u);
            return static_cast<int32_t>((env * isin_q15(phase)) >> 15);
        }
    }
    const uint32_t bg_phase = n * 410u + ch * 1024u;
    return static_cast<int32_t>((static_cast<int64_t>(full_scale >> 8) * isin_q15(bg_phase)) >> 15);
}

} /* namespace */

std::vector<int32_t> generate_signal(
    SignalType type,
    uint16_t   num_channels,
    uint16_t   frame_size,
    uint8_t    bit_depth,
    uint32_t   frame_index
) {
    std::vector<int32_t> pcm(static_cast<size_t>(num_channels) * frame_size, 0);
    const int32_t full_scale = (bit_depth == 16u) ? 32767 : 8388607;
    const uint32_t base_n = frame_index * frame_size;

    if (type == SignalType::Silence) {
        return pcm;
    }

    Rng rng(0x554C414325600001ULL ^ (static_cast<uint64_t>(frame_index) * 0x9E3779B97F4A7C15ULL));

    for (uint16_t c = 0u; c < num_channels; ++c) {
        int32_t *dst = pcm.data() + static_cast<size_t>(c) * frame_size;

        if (type == SignalType::WhiteNoise) {
            for (uint16_t n = 0u; n < frame_size; ++n) {
                dst[n] = clamp_pcm(rng.next_signed((full_scale * 3) / 4), bit_depth);
            }
        } else if (type == SignalType::Multitone) {
            for (uint16_t n = 0u; n < frame_size; ++n) {
                dst[n] = clamp_pcm(synth_multitone_sample(base_n + n, c, full_scale), bit_depth);
            }
        } else if (type == SignalType::Transients) {
            for (uint16_t n = 0u; n < frame_size; ++n) {
                dst[n] = clamp_pcm(synth_transient_sample(n, frame_size, c, full_scale), bit_depth);
            }
        } else if (type == SignalType::CorrelatedStereo) {
            if ((c & 1u) == 0u) {
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t mid = synth_multitone_sample(base_n + n, c >> 1, full_scale);
                    const int32_t side = static_cast<int32_t>(
                        (static_cast<int64_t>(isin_q15((base_n + n) * 600u + c * 97u)) * (full_scale >> 5)) >> 15
                    );
                    dst[n] = clamp_pcm(static_cast<int64_t>(mid) + side, bit_depth);
                }
            } else {
                const int32_t *left = pcm.data() + static_cast<size_t>(c - 1u) * frame_size;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t side = static_cast<int32_t>(
                        (static_cast<int64_t>(isin_q15((base_n + n) * 600u + (c - 1u) * 97u)) * (full_scale >> 5)) >> 15
                    );
                    dst[n] = clamp_pcm(static_cast<int64_t>(left[n]) - 2 * side, bit_depth);
                }
            }
        } else if (type == SignalType::StudioHarmonicMix) {
            /*
             * Realistic studio multitrack:
             *   - Stereo harmonic pairs with -6 dB/oct rolloff (keys, strings, vocals, guitar)
             *   - Deep bass stems (55-110 Hz)
             *   - Percussive drum hits with smooth damped body
             *   - 25% of channels are 16-bit-in-24-bit stems (8 LSBs = 0 -> wasted_bits = 8!)
             */
            const uint32_t pair_id = c >> 1;
            const bool is_right = (c & 1u) != 0u;
            const uint32_t role = pair_id % 4u;

            if (role == 0u) {
                /* Warm stereo harmonic pad / keys (-6 dB/oct rolloff) */
                const uint32_t f0 = 110u + (pair_id * 37u) % 330u;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t mid = synth_harmonic_rolloff_sample(base_n + n, f0, pair_id * 700u, (full_scale * 3) / 4);
                    const int32_t side = synth_harmonic_rolloff_sample(base_n + n, f0 * 2u, pair_id * 311u, full_scale >> 4);
                    dst[n] = clamp_pcm(is_right ? (static_cast<int64_t>(mid) - side)
                                                : (static_cast<int64_t>(mid) + side), bit_depth);
                }
            } else if (role == 1u) {
                /* Deep stereo bass stem (55 - 110 Hz, strong correlation) */
                const uint32_t f0 = 55u + (pair_id * 13u) % 55u;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t mid = synth_harmonic_rolloff_sample(base_n + n, f0, pair_id * 199u, (full_scale * 3) / 4);
                    const int32_t side = static_cast<int32_t>(
                        (static_cast<int64_t>(isin_q15((base_n + n) * 140u + pair_id * 41u)) * (full_scale >> 7)) >> 15
                    );
                    dst[n] = clamp_pcm(is_right ? (static_cast<int64_t>(mid) - side)
                                                : (static_cast<int64_t>(mid) + side), bit_depth);
                }
            } else if (role == 2u) {
                /* 16-bit-in-24-bit studio stem (exact 8 zero LSBs when bit_depth == 24) */
                const uint32_t f0 = 220u + (pair_id * 53u) % 440u;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t s = synth_harmonic_rolloff_sample(base_n + n, f0, c * 113u, (full_scale * 2) / 3);
                    if (bit_depth == 24u) {
                        dst[n] = clamp_pcm(static_cast<int64_t>(s & ~0xFF), bit_depth);
                    } else {
                        dst[n] = clamp_pcm(s, bit_depth);
                    }
                }
            } else {
                /* Drum / percussive stem: resonant kick/snare body + subtle transient */
                const uint32_t f0 = 90u + (pair_id * 29u) % 160u;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const uint32_t gn = base_n + n;
                    const uint32_t beat_pos = gn % 240u;
                    const int32_t env = (beat_pos < 120u) ? ((full_scale * 3) >> (2u + beat_pos / 24u))
                                                          : (full_scale >> 7);
                    const int32_t body = synth_harmonic_rolloff_sample(gn, f0, c * 211u, env);
                    dst[n] = clamp_pcm(body, bit_depth);
                }
            }
        } else if (type == SignalType::Mix256Gated40) {
            if ((c % 10u) < 4u) continue;
            const uint32_t bucket = c % 6u;
            if (bucket == 0u || bucket == 1u) {
                if ((c & 1u) == 0u || ((c - 1u) % 10u) < 4u) {
                    for (uint16_t n = 0u; n < frame_size; ++n) {
                        dst[n] = clamp_pcm(synth_multitone_sample(base_n + n, c, full_scale / 2), bit_depth);
                    }
                } else {
                    const int32_t *prev = pcm.data() + static_cast<size_t>(c - 1u) * frame_size;
                    for (uint16_t n = 0u; n < frame_size; ++n) {
                        const int32_t diff = static_cast<int32_t>(
                            (static_cast<int64_t>(isin_q15((base_n + n) * 330u + c * 51u)) * (full_scale >> 6)) >> 15
                        );
                        dst[n] = clamp_pcm(static_cast<int64_t>(prev[n]) + diff, bit_depth);
                    }
                }
            } else if (bucket == 2u) {
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    dst[n] = clamp_pcm(synth_transient_sample(n, frame_size, c, full_scale / 2), bit_depth);
                }
            } else if (bucket == 3u || bucket == 4u) {
                const uint32_t f1 = 80u + (c * 17u) % 600u;
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    dst[n] = clamp_pcm(
                        synth_harmonic_rolloff_sample(base_n + n, f1, c * 97u, full_scale >> 1),
                        bit_depth
                    );
                }
            } else {
                for (uint16_t n = 0u; n < frame_size; ++n) {
                    const int32_t tone = static_cast<int32_t>(
                        (static_cast<int64_t>(isin_q15((base_n + n) * 200u + c * 77u)) * (full_scale >> 4)) >> 15
                    );
                    const int32_t nse  = rng.next_signed(full_scale >> 9);
                    dst[n] = clamp_pcm(static_cast<int64_t>(tone) + nse, bit_depth);
                }
            }
        }
    }

    return pcm;
}

std::string sha256_hex(const uint8_t *data, size_t len) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t {
        return (x >> n) | (x << (32u - n));
    };

    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    auto process_block = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(blk[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t offset = 0u;
    while (len - offset >= 64u) {
        process_block(data + offset);
        offset += 64u;
    }

    uint8_t tail[128] = {};
    const size_t rem = len - offset;
    for (size_t i = 0u; i < rem; ++i) tail[i] = data[offset + i];
    tail[rem] = 0x80u;
    const size_t total_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[total_blocks * 64u - 1u - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    process_block(tail);
    if (total_blocks == 2u) process_block(tail + 64u);

    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    out[64] = '\0';
    return std::string(out);
}

namespace {

/*
 * Integer Q14 2-stage A-weighting biquad filter at 48 kHz (IEC 61672):
 *   Stage 1: High-pass (f0 ~ 107.7 Hz + 20.6 Hz combined rolloff)
 *   Stage 2: Band-emphasis / high-frequency shelf (~ 12.2 kHz rolloff)
 * Used strictly in tests/ as a perceptual W-SNR measurement instrument.
 */
struct AWeightQ14 {
    int64_t x1[2], x2[2], y1[2], y2[2];
    AWeightQ14() : x1{}, x2{}, y1{}, y2{} {}

    int32_t process(int32_t in) {
        /* Stage 1 (HPF ~ 180 Hz at 48 kHz, Q14): b = {16114, -32228, 16114}, a = {16384, -32225, 15847} */
        /* Stage 2 (LPF ~ 12.2 kHz at 48 kHz, Q14): b = {6405, 12810, 6405}, a = {16384, -3721, 12957} */
        static constexpr int64_t b0[2] = {  16114,   6405 };
        static constexpr int64_t b1[2] = { -32228,  12810 };
        static constexpr int64_t b2[2] = {  16114,   6405 };
        static constexpr int64_t a1[2] = { -32225,  -3721 };
        static constexpr int64_t a2[2] = {  15847,  12957 };

        int64_t v = static_cast<int64_t>(in);
        for (int s = 0; s < 2; ++s) {
            const int64_t y = (b0[s] * v + b1[s] * x1[s] + b2[s] * x2[s]
                               - a1[s] * y1[s] - a2[s] * y2[s] + 8192) >> 14;
            x2[s] = x1[s]; x1[s] = v;
            y2[s] = y1[s]; y1[s] = y;
            v = y;
        }
        return static_cast<int32_t>(v);
    }
};

} /* namespace */

double compute_planar_wsnr(
    const int32_t *ref_planar,
    const int32_t *dec_planar,
    uint16_t       num_channels,
    uint16_t       frame_size
) {
    double sig_pow = 0.0;
    double err_pow = 0.0;
    for (uint16_t c = 0u; c < num_channels; ++c) {
        AWeightQ14 f_sig, f_err;
        const int32_t *r = ref_planar + static_cast<size_t>(c) * frame_size;
        const int32_t *d = dec_planar + static_cast<size_t>(c) * frame_size;
        for (uint16_t n = 0u; n < frame_size; ++n) {
            const double ws = static_cast<double>(f_sig.process(r[n]));
            const double we = static_cast<double>(f_err.process(d[n] - r[n]));
            sig_pow += ws * ws;
            err_pow += we * we;
        }
    }
    if (err_pow <= 0.0) return 999.0;
    if (sig_pow <= 0.0) return 0.0;
    return 10.0 * std::log10(sig_pow / err_pow);
}

QualityMetrics compute_quality(const int32_t *ref, const int32_t *dec, size_t count) {
    double sig_pow = 0.0;
    double err_pow = 0.0;
    int32_t max_err = 0;
    uint64_t exact_zero = 0u;
    AWeightQ14 f_sig, f_err;
    double wsig_pow = 0.0;
    double werr_pow = 0.0;

    for (size_t i = 0u; i < count; ++i) {
        const double r = static_cast<double>(ref[i]);
        const int64_t diff = static_cast<int64_t>(dec[i]) - static_cast<int64_t>(ref[i]);
        const int32_t adiff = static_cast<int32_t>(diff < 0 ? -diff : diff);
        if (adiff == 0) ++exact_zero;
        if (adiff > max_err) max_err = adiff;
        sig_pow += r * r;
        err_pow += static_cast<double>(diff) * static_cast<double>(diff);
        const double ws = static_cast<double>(f_sig.process(ref[i]));
        const double we = static_cast<double>(f_err.process(static_cast<int32_t>(diff)));
        wsig_pow += ws * ws;
        werr_pow += we * we;
    }

    double snr  = (err_pow > 0.0 && sig_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 999.0;
    double wsnr = (werr_pow > 0.0 && wsig_pow > 0.0) ? (10.0 * std::log10(wsig_pow / werr_pow)) : 999.0;
    return QualityMetrics{snr, wsnr, max_err, exact_zero};
}

} /* namespace ulac::test */
