#include "ulac_asrc.hpp"
#include "ulac_worker_pool.hpp"

#include <algorithm>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define ULAC_ASRC_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define ULAC_ASRC_AVX2 1
#endif

namespace ulac::sync {

namespace {

inline int32_t clamp_pcm(int64_t v, uint8_t bit_depth) {
    const int64_t max_v = (bit_depth == 16u) ? 32767 : 8388607;
    const int64_t min_v = (bit_depth == 16u) ? -32768 : -8388608;
    if (v > max_v) return static_cast<int32_t>(max_v);
    if (v < min_v) return static_cast<int32_t>(min_v);
    return static_cast<int32_t>(v);
}

inline int32_t *align64_i32(int32_t *p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return p + ((64u - (a & 63u)) & 63u) / sizeof(int32_t);
}

/* rows[k][0..n) -> out[t * 8 + k]; AVX2 does 8 x 8 blocks with unpack/permute (pure data movement) */
inline void transpose8(const int32_t *const rows[8], uint32_t n, int32_t *out) {
    uint32_t t = 0u;
#if defined(ULAC_ASRC_AVX2)
    for (; t + 8u <= n; t += 8u) {
        __m256i r[8];
        for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rows[k] + t));
        const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
        const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
        const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
        const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
        const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
        const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
        int32_t *d = out + static_cast<size_t>(t) * 8u;
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d +  0), _mm256_permute2x128_si256(b0, b4, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d +  8), _mm256_permute2x128_si256(b1, b5, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 16), _mm256_permute2x128_si256(b2, b6, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 24), _mm256_permute2x128_si256(b3, b7, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 32), _mm256_permute2x128_si256(b0, b4, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 40), _mm256_permute2x128_si256(b1, b5, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 48), _mm256_permute2x128_si256(b2, b6, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 56), _mm256_permute2x128_si256(b3, b7, 0x31));
    }
#endif
    for (; t < n; ++t) for (uint32_t k = 0u; k < 8u; ++k) out[static_cast<size_t>(t) * 8u + k] = rows[k][t];
}

/* inverse: in[t * 8 + k] -> rows[k][0..n) (an 8 x 8 transpose is its own inverse: same network, rows <-> blocks) */
inline void untranspose8(const int32_t *in, uint32_t n, int32_t *const rows[8]) {
    uint32_t t = 0u;
#if defined(ULAC_ASRC_AVX2)
    for (; t + 8u <= n; t += 8u) {
        __m256i r[8];
        for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + (static_cast<size_t>(t) + k) * 8u));
        const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
        const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
        const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
        const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
        const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
        const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[0] + t), _mm256_permute2x128_si256(b0, b4, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[1] + t), _mm256_permute2x128_si256(b1, b5, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[2] + t), _mm256_permute2x128_si256(b2, b6, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[3] + t), _mm256_permute2x128_si256(b3, b7, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[4] + t), _mm256_permute2x128_si256(b0, b4, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[5] + t), _mm256_permute2x128_si256(b1, b5, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[6] + t), _mm256_permute2x128_si256(b2, b6, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[7] + t), _mm256_permute2x128_si256(b3, b7, 0x31));
    }
#endif
    for (; t < n; ++t) for (uint32_t k = 0u; k < 8u; ++k) rows[k][t] = in[static_cast<size_t>(t) * 8u + k];
}

} /* namespace */

PolyphaseAsrc::PolyphaseAsrc()
    : num_channels_(0u),
      bit_depth_(24u),
      clock_sync_disabled_(false),
      max_in_frames_(0u),
      max_out_frames_(0u),
      max_threads_(1u),
      max_line_(0u),
      phase_q32_(0u),
      step_q32_(kUnitStepQ32) {}

void PolyphaseAsrc::configure(
    uint16_t num_channels,
    uint8_t  bit_depth,
    bool     clock_sync_disabled,
    uint32_t max_block_frames,
    uint32_t max_threads
) {
    num_channels_        = num_channels;
    bit_depth_           = bit_depth;
    clock_sync_disabled_ = clock_sync_disabled;
    max_in_frames_       = (max_block_frames < 64u) ? 64u : max_block_frames;
    /* Pure integer 1.15x + 64 output headroom rounded up to 8-sample SIMD alignment (0 FP!) */
    max_out_frames_      = (((max_in_frames_ * 115u + 99u) / 100u) + 64u + 7u) & ~7u;
    const uint32_t pthr  = (pool_ != nullptr && pool_->threads() > max_threads) ? pool_->threads() : max_threads;
    max_threads_         = (pthr < 1u) ? 1u : ((pthr > 16u) ? 16u : pthr);
    max_line_            = (static_cast<size_t>(kAsrcTaps) + max_in_frames_ + 7u) & ~static_cast<size_t>(7u);

    /* Pre-allocate ALL 8 internal buffers upfront so process_planar() executes 0 heap allocations */
    hist_.assign(static_cast<size_t>(num_channels_) * kAsrcTaps, 0);
    lin_.assign(max_line_ * max_threads_, 0);
    vlin_store_.assign(max_line_ * 8u * max_threads_ + 16u, 0);
    vout_store_.assign(static_cast<size_t>(max_out_frames_) * 8u * max_threads_ + 16u, 0);
    vlin_ptr_ = align64_i32(vlin_store_.data());
    vout_ptr_ = align64_i32(vout_store_.data());

    o_ip_.assign(max_out_frames_, 0u);
    o_sub_.assign(max_out_frames_, 0u);
    o_alpha_.assign(max_out_frames_, 0);
    live_ch_.assign(num_channels_ > 0u ? num_channels_ : 1u, 0u);
    n_live_        = 0u;
    chunked_calls_ = 0u;
    reset();
}

void PolyphaseAsrc::set_worker_pool(WorkerPool *pool) {
    pool_ = pool;
    if (pool_ != nullptr && num_channels_ > 0u && pool_->threads() > max_threads_) {
        configure(num_channels_, bit_depth_, clock_sync_disabled_, max_in_frames_, pool_->threads());
    }
}

void PolyphaseAsrc::reset() {
    phase_q32_ = 0u;
    step_q32_  = kUnitStepQ32;
    n_live_    = 0u;
    std::fill(hist_.begin(), hist_.end(), 0);
}

void PolyphaseAsrc::set_step_q32(uint64_t step_q32) {
    const uint64_t min_step = ppm_to_step_q32(-kMaxAsrcPpm);
    const uint64_t max_step = ppm_to_step_q32(kMaxAsrcPpm);
    if (step_q32 < min_step) step_q32 = min_step;
    if (step_q32 > max_step) step_q32 = max_step;
    step_q32_ = step_q32;
}

bool PolyphaseAsrc::is_bit_exact_bypass() const {
    return clock_sync_disabled_ ||
           (step_q32_ == kUnitStepQ32 && (phase_q32_ & 0xFFFFFFFFULL) == 0u);
}

int32_t PolyphaseAsrc::convolve_32_scalar(
    const int32_t *x32,
    const int32_t *h0,
    const int32_t *h1,
    int32_t        alpha_q15
) {
    int64_t acc0 = 0;
    int64_t acc1 = 0;
    for (uint32_t t = 0u; t < kAsrcTaps; ++t) {
        const int64_t xv = static_cast<int64_t>(x32[t]);
        acc0 += xv * static_cast<int64_t>(h0[t]);
        acc1 += xv * static_cast<int64_t>(h1[t]);
    }
    const int64_t y0 = (acc0 + (1LL << 23)) >> 24;
    const int64_t y1 = (acc1 + (1LL << 23)) >> 24;
    return static_cast<int32_t>(y0 + (((y1 - y0) * static_cast<int64_t>(alpha_q15) + 16384LL) >> 15));
}

int32_t PolyphaseAsrc::convolve_32_simd(
    const int32_t *x32,
    const int32_t *h0,
    const int32_t *h1,
    int32_t        alpha_q15
) {
#if defined(ULAC_ASRC_NEON)
    int64x2_t sum0 = vdupq_n_s64(0);
    int64x2_t sum1 = vdupq_n_s64(0);

    for (uint32_t t = 0u; t < 32u; t += 4u) {
        const int32x4_t vx  = vld1q_s32(x32 + t);
        const int32x4_t vh0 = vld1q_s32(h0 + t);
        const int32x4_t vh1 = vld1q_s32(h1 + t);

        sum0 = vmlal_s32(sum0, vget_low_s32(vx),  vget_low_s32(vh0));
        sum0 = vmlal_s32(sum0, vget_high_s32(vx), vget_high_s32(vh0));
        sum1 = vmlal_s32(sum1, vget_low_s32(vx),  vget_low_s32(vh1));
        sum1 = vmlal_s32(sum1, vget_high_s32(vx), vget_high_s32(vh1));
    }

    const int64_t acc0 = vgetq_lane_s64(sum0, 0) + vgetq_lane_s64(sum0, 1);
    const int64_t acc1 = vgetq_lane_s64(sum1, 0) + vgetq_lane_s64(sum1, 1);
    const int64_t y0 = (acc0 + (1LL << 23)) >> 24;
    const int64_t y1 = (acc1 + (1LL << 23)) >> 24;
    return static_cast<int32_t>(y0 + (((y1 - y0) * static_cast<int64_t>(alpha_q15) + 16384LL) >> 15));
#elif defined(ULAC_ASRC_AVX2)
    __m256i sum0 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    for (uint32_t t = 0u; t < 32u; t += 8u) {
        const __m256i vx      = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x32 + t));
        const __m256i vh0     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(h0 + t));
        const __m256i vh1     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(h1 + t));
        const __m256i vx_odd  = _mm256_srli_epi64(vx, 32);
        const __m256i vh0_odd = _mm256_srli_epi64(vh0, 32);
        const __m256i vh1_odd = _mm256_srli_epi64(vh1, 32);

        sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(vx, vh0));
        sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(vx_odd, vh0_odd));
        sum1 = _mm256_add_epi64(sum1, _mm256_mul_epi32(vx, vh1));
        sum1 = _mm256_add_epi64(sum1, _mm256_mul_epi32(vx_odd, vh1_odd));
    }
    alignas(32) int64_t tmp0[4];
    alignas(32) int64_t tmp1[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp0), sum0);
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp1), sum1);
    const int64_t acc0 = tmp0[0] + tmp0[1] + tmp0[2] + tmp0[3];
    const int64_t acc1 = tmp1[0] + tmp1[1] + tmp1[2] + tmp1[3];
    const int64_t y0 = (acc0 + (1LL << 23)) >> 24;
    const int64_t y1 = (acc1 + (1LL << 23)) >> 24;
    return static_cast<int32_t>(y0 + (((y1 - y0) * static_cast<int64_t>(alpha_q15) + 16384LL) >> 15));
#else
    return convolve_32_scalar(x32, h0, h1, alpha_q15);
#endif
}

uint32_t PolyphaseAsrc::process_chunk_noalloc(
    const int32_t *in_planar,
    uint32_t       in_frames,
    uint32_t       in_stride,
    int32_t       *out_planar,
    uint32_t       out_frames,
    uint32_t       out_stride,
    uint32_t      *out_produced
) {
    /* Clamp strictly to pre-allocated capacities (0 heap allocations guaranteed) */
    const uint32_t cap_in  = (in_frames <= max_in_frames_) ? in_frames : max_in_frames_;
    const uint32_t cap_out = (out_frames <= max_out_frames_) ? out_frames : max_out_frames_;

    const uint64_t start_phase = phase_q32_;
    uint64_t p = start_phase;
    uint32_t produced = 0u;
    while (produced < cap_out && (p >> 32) <= cap_in) {
        p += step_q32_;
        ++produced;
    }

    const uint32_t consumed = static_cast<uint32_t>(std::min<uint64_t>(p >> 32, cap_in));
    if (produced == 0u) {
        phase_q32_ = p - (static_cast<uint64_t>(consumed) << 32);
        if (out_produced != nullptr) *out_produced = 0u;
        return consumed;
    }

    {
        uint64_t cp = start_phase;
        for (uint32_t o = 0u; o < produced; ++o) {
            const uint32_t frac32 = static_cast<uint32_t>(cp & 0xFFFFFFFFULL);
            o_ip_[o]    = static_cast<uint32_t>(cp >> 32);
            o_sub_[o]   = static_cast<uint16_t>(frac32 >> 24);
            o_alpha_[o] = static_cast<int32_t>((frac32 >> 9) & 0x7FFFu);
            cp += step_q32_;
        }
    }

    const size_t line = static_cast<size_t>(kAsrcTaps) + cap_in;
    n_live_ = 0u;

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        const int32_t *src = in_planar + static_cast<size_t>(c) * in_stride;
        const int32_t *h   = hist_.data() + static_cast<size_t>(c) * kAsrcTaps;
        int32_t any = 0;
        for (uint32_t t = 0u; t < kAsrcTaps; ++t) any |= h[t];
        for (uint32_t t = 0u; t < cap_in; ++t) any |= src[t];
        if (any == 0) {
            std::memset(out_planar + static_cast<size_t>(c) * out_stride, 0, static_cast<size_t>(produced) * sizeof(int32_t));
            ++silent_ch_frames_;
        } else {
            live_ch_[n_live_++] = c;
        }
    }

    const uint32_t n_units = (n_live_ + 7u) / 8u;
    const uint32_t want_th = (pool_ != nullptr && n_units > 1u) ? pool_->threads() : 1u;
    const uint32_t nthr    = (want_th <= max_threads_) ? want_th : 1u;

    UnitJob job{ this, in_planar, cap_in, in_stride, out_planar, out_stride, produced, line };
    if (nthr > 1u) pool_->run(n_units, &PolyphaseAsrc::unit_task, &job);
    else for (uint32_t u = 0u; u < n_units; ++u) process_unit(job, u, 0u);

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        const int32_t *src = in_planar + static_cast<size_t>(c) * in_stride;
        int32_t       *h   = hist_.data() + static_cast<size_t>(c) * kAsrcTaps;
        if (consumed >= kAsrcTaps) {
            std::memcpy(h, src + (consumed - kAsrcTaps), kAsrcTaps * sizeof(int32_t));
        } else if (consumed > 0u) {
            const uint32_t keep = kAsrcTaps - consumed;
            std::memmove(h, h + consumed, keep * sizeof(int32_t));
            std::memcpy(h + keep, src, consumed * sizeof(int32_t));
        }
    }

    phase_q32_ = p - (static_cast<uint64_t>(consumed) << 32);
    if (out_produced != nullptr) *out_produced = produced;
    return consumed;
}

uint32_t PolyphaseAsrc::process_planar(
    const int32_t *in_planar,
    uint32_t       in_frames,
    uint32_t       in_stride,
    int32_t       *out_planar,
    uint32_t       out_frames,
    uint32_t       out_stride,
    uint32_t      *out_produced
) {
    if (in_planar == nullptr || out_planar == nullptr || num_channels_ == 0u ||
        in_frames == 0u || out_frames == 0u || max_in_frames_ == 0u || max_out_frames_ == 0u) {
        if (out_produced != nullptr) *out_produced = 0u;
        return 0u;
    }

    if (is_bit_exact_bypass()) {
        const uint32_t n = std::min(in_frames, out_frames);
        for (uint16_t c = 0u; c < num_channels_; ++c) {
            const int32_t *src = in_planar + static_cast<size_t>(c) * in_stride;
            int32_t       *dst = out_planar + static_cast<size_t>(c) * out_stride;
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(int32_t));

            int32_t *h = hist_.data() + static_cast<size_t>(c) * kAsrcTaps;
            if (n >= kAsrcTaps) {
                std::memcpy(h, src + (n - kAsrcTaps), kAsrcTaps * sizeof(int32_t));
            } else {
                const uint32_t keep = kAsrcTaps - n;
                std::memmove(h, h + n, keep * sizeof(int32_t));
                std::memcpy(h + keep, src, n * sizeof(int32_t));
            }
        }
        if (out_produced != nullptr) *out_produced = n;
        return n;
    }

    if (in_frames <= max_in_frames_ && out_frames <= max_out_frames_) {
        return process_chunk_noalloc(in_planar, in_frames, in_stride, out_planar, out_frames, out_stride, out_produced);
    }

    /* Zero-allocation chunked fallback when caller passes blocks larger than configured max_block_frames */
    ++chunked_calls_;
    uint32_t total_consumed = 0u;
    uint32_t total_produced = 0u;
    while (total_consumed < in_frames && total_produced < out_frames) {
        const uint32_t rem_in  = in_frames - total_consumed;
        const uint32_t rem_out = out_frames - total_produced;
        const uint32_t chk_in  = (rem_in <= max_in_frames_) ? rem_in : max_in_frames_;
        const uint32_t chk_out = (rem_out <= max_out_frames_) ? rem_out : max_out_frames_;
        uint32_t prod = 0u;
        const uint32_t cons = process_chunk_noalloc(
            in_planar + total_consumed, chk_in, in_stride,
            out_planar + total_produced, chk_out, out_stride,
            &prod
        );
        total_consumed += cons;
        total_produced += prod;
        if (cons == 0u && prod == 0u) break;
    }
    if (out_produced != nullptr) *out_produced = total_produced;
    return total_consumed;
}

void PolyphaseAsrc::unit_task(void *ctx, uint32_t task, uint32_t worker) {
    const UnitJob &j = *static_cast<const UnitJob *>(ctx);
    j.self->process_unit(j, task, worker);
}

void PolyphaseAsrc::process_unit(const UnitJob &j, uint32_t u, uint32_t w) {
    const int32_t *in_planar  = j.in_planar;
    const uint32_t in_frames  = j.in_frames;
    const uint32_t in_stride  = j.in_stride;
    int32_t       *out_planar = j.out_planar;
    const uint32_t out_stride = j.out_stride;
    const uint32_t produced   = j.produced;
    const size_t   n_live     = static_cast<size_t>(n_live_);
    const uint16_t *chs       = live_ch_.data() + static_cast<size_t>(u) * 8u;
    const size_t   cnt        = std::min<size_t>(8u, n_live - static_cast<size_t>(u) * 8u);
    const int32_t pcm_max = (bit_depth_ == 16u) ? 32767 : 8388607;
    const int32_t pcm_min = (bit_depth_ == 16u) ? -32768 : -8388608;
    (void)pcm_max; (void)pcm_min;
#if defined(ULAC_ASRC_NEON)
    const bool vertical = false;
#else
    const bool vertical = cnt == 8u;
#endif
    if (vertical) {
        /* 64-byte aligned per-worker slots -> every 8-channel vector x + t*8 is 32-byte AVX2 aligned! */
        int32_t *v  = vlin_ptr_ + static_cast<size_t>(w) * max_line_ * 8u;
        int32_t *vo = vout_ptr_ + static_cast<size_t>(w) * static_cast<size_t>(max_out_frames_) * 8u;
        const int32_t *rows_h[8];
        const int32_t *rows_s[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            rows_h[k] = hist_.data() + static_cast<size_t>(chs[k]) * kAsrcTaps;
            rows_s[k] = in_planar + static_cast<size_t>(chs[k]) * in_stride;
        }
        transpose8(rows_h, kAsrcTaps, v);
        transpose8(rows_s, in_frames, v + static_cast<size_t>(kAsrcTaps) * 8u);

        uint32_t o = 0u;
#if defined(ULAC_ASRC_NEON)
        for (; o + 2u <= produced; o += 2u) {
            int64x2_t acc[2][2][4];
            for (uint32_t q = 0u; q < 2u; ++q) for (uint32_t r = 0u; r < 2u; ++r) for (uint32_t k = 0u; k < 4u; ++k) acc[q][r][k] = vdupq_n_s64(0);
            const int32_t *xq[2] = { v + static_cast<size_t>(o_ip_[o]) * 8u, v + static_cast<size_t>(o_ip_[o + 1u]) * 8u };
            const int32_t *hq[2][2] = { { kAsrcSincQ24[o_sub_[o]], kAsrcSincQ24[o_sub_[o] + 1u] },
                                        { kAsrcSincQ24[o_sub_[o + 1u]], kAsrcSincQ24[o_sub_[o + 1u] + 1u] } };
            for (uint32_t t = 0u; t < kAsrcTaps; ++t) {
                for (uint32_t q = 0u; q < 2u; ++q) {
                    const int32x4_t xa = vld1q_s32(xq[q] + t * 8u);
                    const int32x4_t xb = vld1q_s32(xq[q] + t * 8u + 4u);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const int32_t cf = hq[q][r][t];
                        acc[q][r][0] = vmlal_n_s32(acc[q][r][0], vget_low_s32(xa), cf);
                        acc[q][r][1] = vmlal_n_s32(acc[q][r][1], vget_high_s32(xa), cf);
                        acc[q][r][2] = vmlal_n_s32(acc[q][r][2], vget_low_s32(xb), cf);
                        acc[q][r][3] = vmlal_n_s32(acc[q][r][3], vget_high_s32(xb), cf);
                    }
                }
            }
            for (uint32_t q = 0u; q < 2u; ++q) {
                const int32_t alpha = o_alpha_[o + q];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const int64x2_t y0 = vrshrq_n_s64(acc[q][0][k], 24);
                    const int64x2_t y1 = vrshrq_n_s64(acc[q][1][k], 24);
                    const int64x2_t d  = vsubq_s64(y1, y0);
                    const int64x2_t yi = vaddq_s64(y0, vrshrq_n_s64(vmull_n_s32(vmovn_s64(d), alpha), 15));
                    alignas(16) int64_t yy[2];
                    vst1q_s64(yy, yi);
                    vo[(o + q) * 8u + 2u * k]      = clamp_pcm(yy[0], bit_depth_);
                    vo[(o + q) * 8u + 2u * k + 1u] = clamp_pcm(yy[1], bit_depth_);
                }
            }
        }
#elif defined(ULAC_ASRC_AVX2)
        for (; o < produced; ++o) {
            const int32_t *x  = v + static_cast<size_t>(o_ip_[o]) * 8u;
            const int32_t *h0 = kAsrcSincQ24[o_sub_[o]];
            const int32_t *h1 = kAsrcSincQ24[o_sub_[o] + 1u];
            __m256i s0e = _mm256_setzero_si256();
            __m256i s0o = _mm256_setzero_si256();
            __m256i s1e = _mm256_setzero_si256();
            __m256i s1o = _mm256_setzero_si256();
            for (uint32_t t = 0u; t < kAsrcTaps; ++t) {
                const __m256i xv  = _mm256_load_si256(reinterpret_cast<const __m256i *>(x + t * 8u));
                const __m256i xo  = _mm256_srli_epi64(xv, 32);
                const __m256i hb0 = _mm256_set1_epi32(h0[t]);
                const __m256i hb1 = _mm256_set1_epi32(h1[t]);
                s0e = _mm256_add_epi64(s0e, _mm256_mul_epi32(xv, hb0));
                s0o = _mm256_add_epi64(s0o, _mm256_mul_epi32(xo, hb0));
                s1e = _mm256_add_epi64(s1e, _mm256_mul_epi32(xv, hb1));
                s1o = _mm256_add_epi64(s1o, _mm256_mul_epi32(xo, hb1));
            }
            const __m256i r24 = _mm256_set1_epi64x((1LL << 23) + (1LL << 62));
            const __m256i b24 = _mm256_set1_epi64x(1LL << 38);
            const __m256i r15 = _mm256_set1_epi64x(16384LL + (1LL << 62));
            const __m256i b15 = _mm256_set1_epi64x(1LL << 47);
            const __m256i va  = _mm256_set1_epi32(o_alpha_[o]);
            const __m256i y0e = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s0e, r24), 24), b24);
            const __m256i y1e = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s1e, r24), 24), b24);
            const __m256i y0o = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s0o, r24), 24), b24);
            const __m256i y1o = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s1o, r24), 24), b24);
            const __m256i pe  = _mm256_mul_epi32(_mm256_sub_epi64(y1e, y0e), va);
            const __m256i po  = _mm256_mul_epi32(_mm256_sub_epi64(y1o, y0o), va);
            const __m256i ye  = _mm256_add_epi64(y0e, _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(pe, r15), 15), b15));
            const __m256i yo  = _mm256_add_epi64(y0o, _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(po, r15), 15), b15));
            __m256i y8 = _mm256_or_si256(_mm256_and_si256(ye, _mm256_set1_epi64x(0xFFFFFFFFLL)), _mm256_slli_epi64(yo, 32));
            y8 = _mm256_min_epi32(_mm256_max_epi32(y8, _mm256_set1_epi32(pcm_min)), _mm256_set1_epi32(pcm_max));
            _mm256_store_si256(reinterpret_cast<__m256i *>(vo + static_cast<size_t>(o) * 8u), y8);
        }
#endif
        for (; o < produced; ++o) {
            const int32_t *x  = v + static_cast<size_t>(o_ip_[o]) * 8u;
            const int32_t *h0 = kAsrcSincQ24[o_sub_[o]];
            const int32_t *h1 = kAsrcSincQ24[o_sub_[o] + 1u];
            int64_t a0[8] = {};
            int64_t a1[8] = {};
            for (uint32_t t = 0u; t < kAsrcTaps; ++t) {
                const int64_t c0 = h0[t];
                const int64_t c1 = h1[t];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const int64_t xv = x[t * 8u + k];
                    a0[k] += xv * c0;
                    a1[k] += xv * c1;
                }
            }
            const int64_t alpha = o_alpha_[o];
            for (uint32_t k = 0u; k < 8u; ++k) {
                const int64_t y0 = (a0[k] + (1LL << 23)) >> 24;
                const int64_t y1 = (a1[k] + (1LL << 23)) >> 24;
                vo[o * 8u + k] = clamp_pcm(y0 + (((y1 - y0) * alpha + 16384LL) >> 15), bit_depth_);
            }
        }
        int32_t *dst8[8];
        for (uint32_t k = 0u; k < 8u; ++k) dst8[k] = out_planar + static_cast<size_t>(chs[k]) * out_stride;
        untranspose8(vo, produced, dst8);
        return;
    }

    int32_t *lin = lin_.data() + static_cast<size_t>(w) * max_line_;
    for (size_t li = 0u; li < cnt; ++li) {
        const uint16_t c = chs[li];
        const int32_t *src = in_planar + static_cast<size_t>(c) * in_stride;
        int32_t       *dst = out_planar + static_cast<size_t>(c) * out_stride;
        const int32_t *h   = hist_.data() + static_cast<size_t>(c) * kAsrcTaps;
        std::memcpy(lin, h, kAsrcTaps * sizeof(int32_t));
        std::memcpy(lin + kAsrcTaps, src, static_cast<size_t>(in_frames) * sizeof(int32_t));
        for (uint32_t o = 0u; o < produced; ++o) {
            const int32_t y = convolve_32_simd(lin + o_ip_[o], kAsrcSincQ24[o_sub_[o]], kAsrcSincQ24[o_sub_[o] + 1u], o_alpha_[o]);
            dst[o] = clamp_pcm(y, bit_depth_);
        }
    }
}

} /* namespace ulac::sync */
