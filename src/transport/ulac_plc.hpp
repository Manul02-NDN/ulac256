#ifndef ULAC_TRANSPORT_PLC_HPP
#define ULAC_TRANSPORT_PLC_HPP

#include "ulac/ulac.h"

#include <cstdint>
#include <vector>

namespace ulac::transport {

inline constexpr uint32_t kPlcHistorySamples = 192u;
inline constexpr uint32_t kPlcCrossfadeLen   = 16u;

/*
 * Strictly integer, phase-coherent multi-channel PLC v1.2 (0 FP instructions):
 *   - 192-sample per-channel history + local-peak amplitude limiter (<= 1.0 * local_peak)
 *   - Joint pitch search for linked stereo pairs (2k, 2k+1) -> 0 inter-channel phase skew
 *   - Forward Overlap Tail (16 samples): synthesizes N+16 samples during PLC and saves
 *     plc_tail[0..15] for click-free 16-sample Q15 cosine crossfade on live/Ghost recovery
 */
class MultiChannelPlc {
public:
    MultiChannelPlc();

    void configure(uint16_t num_channels, uint16_t frame_size, uint8_t bit_depth);
    void reset();

    void on_live_channel(uint16_t ch, int32_t *pcm_ch_inout);
    void conceal_lost_channels(const uint8_t lost_mask[ULAC_ACTIVE_MASK_BYTES], int32_t *pcm_planar_out);

private:
    struct ChState {
        bool     in_plc;
        uint16_t lost_streak;
        uint16_t pitch_period;
        int32_t  gain_q15;
        int32_t  hist[kPlcHistorySamples];
        int32_t  plc_tail[kPlcCrossfadeLen]; /* Forward overlap tail for recovery crossfade */
    };

    uint16_t find_pitch_period(const int32_t *hist) const;
    uint16_t find_joint_stereo_pitch(const int32_t *hist_l, const int32_t *hist_r) const;
    void     generate_plc_frame(ChState &st, uint16_t pitch, int32_t *out);
    void     push_history(ChState &st, const int32_t *samples);

    uint16_t             num_channels_;
    uint16_t             frame_size_;
    uint8_t              bit_depth_;
    std::vector<ChState> states_;
};

} /* namespace ulac::transport */

#endif /* ULAC_TRANSPORT_PLC_HPP */
