#ifndef ULAC_SYNC_ASRC_HPP
#define ULAC_SYNC_ASRC_HPP

#include "ulac_asrc_table.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ulac::sync {

inline constexpr uint64_t kUnitStepQ32   = (1ULL << 32);
inline constexpr int32_t  kMaxAsrcPpm    = 5000; /* mechanical limit of the resampler */
inline constexpr int32_t  kMaxMusicalPpm = 1800; /* control loop + elastic slew: 3.1 cents */

inline uint64_t ppm_to_step_q32(int32_t ppm) {
    if (ppm > kMaxAsrcPpm)  ppm = kMaxAsrcPpm;
    if (ppm < -kMaxAsrcPpm) ppm = -kMaxAsrcPpm;
    const int64_t delta = (static_cast<int64_t>(ppm) * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL;
    return static_cast<uint64_t>(static_cast<int64_t>(kUnitStepQ32) + delta);
}

inline int32_t step_q32_to_ppm(uint64_t step_q32) {
    const int64_t delta = static_cast<int64_t>(step_q32) - static_cast<int64_t>(kUnitStepQ32);
    return static_cast<int32_t>((delta * 1000000LL) / static_cast<int64_t>(kUnitStepQ32));
}

/*
 * Studio Polyphase Q32.32 SIMD ASRC (0 FP instructions, 0 RT heap allocations):
 *   - 256 subphases x 32 taps Kaiser-Sinc in int32_t Q24 (exact row sum == 1<<24)
 *   - > 135 dB @ 1 kHz, > 109 dB @ 18 kHz THD+N/SNR
 *   - Single shared phase_q32 across all channels (0.00 samples inter-channel skew)
 *   - Bit-Exact Bypass when step_q32 == 1.0 && subphase == 0 or clock_sync_disabled
 *   - v1.9.0: ALL 8 internal buffers are 100% pre-allocated & 64-byte aligned in configure().
 */
class WorkerPool;

class PolyphaseAsrc {
public:
    static constexpr uint32_t kDefaultMaxBlockFrames = 2048u;
    static constexpr uint32_t kDefaultMaxThreads     = 4u;

    PolyphaseAsrc();

    void configure(
        uint16_t num_channels,
        uint8_t  bit_depth,
        bool     clock_sync_disabled = false,
        uint32_t max_block_frames    = kDefaultMaxBlockFrames,
        uint32_t max_threads         = kDefaultMaxThreads
    );
    void reset();

    void     set_step_q32(uint64_t step_q32);
    uint64_t step_q32() const { return step_q32_; }
    uint64_t phase_q32() const { return phase_q32_; }
    bool     is_bit_exact_bypass() const;

    uint32_t process_planar(
        const int32_t *in_planar,
        uint32_t       in_frames,
        uint32_t       in_stride,
        int32_t       *out_planar,
        uint32_t       out_frames,
        uint32_t       out_stride,
        uint32_t      *out_produced = nullptr
    );

    /* v1.7.2: units of 8 live channels run on this pool (nullptr = the calling thread only) */
    void set_worker_pool(WorkerPool *pool);

    static int32_t convolve_32_simd(const int32_t *x32, const int32_t *h0, const int32_t *h1, int32_t alpha_q15);
    static int32_t convolve_32_scalar(const int32_t *x32, const int32_t *h0, const int32_t *h1, int32_t alpha_q15);

    uint64_t silent_channel_frames() const { return silent_ch_frames_; }
    uint64_t chunked_calls() const { return chunked_calls_; }
    uint32_t max_in_frames() const { return max_in_frames_; }
    uint32_t max_out_frames() const { return max_out_frames_; }

private:
    uint32_t process_chunk_noalloc(
        const int32_t *in_planar,
        uint32_t       in_frames,
        uint32_t       in_stride,
        int32_t       *out_planar,
        uint32_t       out_frames,
        uint32_t       out_stride,
        uint32_t      *out_produced
    );

    uint16_t              num_channels_;
    uint8_t               bit_depth_;
    bool                  clock_sync_disabled_;
    uint32_t              max_in_frames_;
    uint32_t              max_out_frames_;
    uint32_t              max_threads_;
    size_t                max_line_;
    uint64_t              phase_q32_;
    uint64_t              step_q32_;
    std::vector<int32_t>  hist_;
    std::vector<int32_t>  lin_;        /* [32 history | input] per worker thread */
    std::vector<int32_t>  vlin_store_; /* 64-byte aligned backing arena for 8-ch vertical input */
    std::vector<int32_t>  vout_store_; /* 64-byte aligned backing arena for 8-ch vertical output */
    int32_t              *vlin_ptr_ = nullptr;
    int32_t              *vout_ptr_ = nullptr;
    std::vector<uint32_t> o_ip_;
    std::vector<uint16_t> o_sub_;
    std::vector<int32_t>  o_alpha_;
    std::vector<uint16_t> live_ch_;
    uint32_t              n_live_           = 0u;
    uint64_t              silent_ch_frames_ = 0u;
    uint64_t              chunked_calls_    = 0u;
    WorkerPool           *pool_             = nullptr;

    struct UnitJob {
        PolyphaseAsrc *self;
        const int32_t *in_planar;
        uint32_t       in_frames, in_stride;
        int32_t       *out_planar;
        uint32_t       out_stride, produced;
        size_t         line;
    };
    static void unit_task(void *ctx, uint32_t task, uint32_t worker);
    void        process_unit(const UnitJob &j, uint32_t u, uint32_t w);
};

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_ASRC_HPP */
