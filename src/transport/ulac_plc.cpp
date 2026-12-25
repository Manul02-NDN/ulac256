#include "ulac_plc.hpp"

#include <cstring>

namespace ulac::transport {

namespace {

/* 16-sample raised-cosine fade-in window in Q15 */
inline constexpr int32_t kCosFadeInQ15[kPlcCrossfadeLen] = {
      79,   708,  1941,  3735,  6022,  8712, 11703, 14881,
   18119, 21297, 24288, 26978, 29265, 31059, 32292, 32689
};

/* Per-frame attenuation during extended blackout (~0.875 = -1.16 dB per 1 ms frame) */
inline constexpr int32_t kPlcDecayQ15 = 28672;

inline int32_t clamp_i32_bound(int64_t v, int32_t lo, int32_t hi) {
    if (v > hi) return hi;
    if (v < lo) return lo;
    return static_cast<int32_t>(v);
}

inline int32_t clamp_pcm(int64_t v, uint8_t bit_depth) {
    const int32_t max_v = (bit_depth == 16u) ? 32767 : 8388607;
    const int32_t min_v = (bit_depth == 16u) ? -32768 : -8388608;
    return clamp_i32_bound(v, min_v, max_v);
}

inline int64_t abs64(int32_t v) {
    return (v < 0) ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
}

} /* namespace */

MultiChannelPlc::MultiChannelPlc()
    : num_channels_(0u), frame_size_(48u), bit_depth_(24u) {}

void MultiChannelPlc::configure(uint16_t num_channels, uint16_t frame_size, uint8_t bit_depth) {
    num_channels_ = num_channels;
    frame_size_   = frame_size;
    bit_depth_    = bit_depth;
    states_.assign(num_channels_, ChState{});
    reset();
}

void MultiChannelPlc::reset() {
    for (auto &s : states_) {
        s.in_plc       = false;
        s.lost_streak  = 0u;
        s.pitch_period = 48u;
        s.gain_q15     = 32768;
        std::memset(s.hist, 0, sizeof(s.hist));
        std::memset(s.plc_tail, 0, sizeof(s.plc_tail));
    }
}

void MultiChannelPlc::push_history(ChState &st, const int32_t *samples) {
    if (frame_size_ >= kPlcHistorySamples) {
        std::memcpy(st.hist, samples + (frame_size_ - kPlcHistorySamples),
                    kPlcHistorySamples * sizeof(int32_t));
        return;
    }
    const uint32_t keep = kPlcHistorySamples - frame_size_;
    std::memmove(st.hist, st.hist + frame_size_, keep * sizeof(int32_t));
    std::memcpy(st.hist + keep, samples, frame_size_ * sizeof(int32_t));
}

uint16_t MultiChannelPlc::find_pitch_period(const int32_t *hist) const {
    constexpr uint32_t kMinLag = 16u;
    constexpr uint32_t kMaxLag = 96u;
    constexpr uint32_t kWin    = 64u;
    const uint32_t base = kPlcHistorySamples - kWin;

    uint16_t best_lag  = 48u;
    int64_t  best_amdf = (1LL << 62);

    for (uint32_t lag = kMinLag; lag <= kMaxLag; ++lag) {
        int64_t diff_sum = 0;
        for (uint32_t i = 0u; i < kWin; ++i) {
            diff_sum += abs64(hist[base + i] - hist[base + i - lag]);
        }
        if (diff_sum < best_amdf) {
            best_amdf = diff_sum;
            best_lag  = static_cast<uint16_t>(lag);
        }
    }
    return best_lag;
}

uint16_t MultiChannelPlc::find_joint_stereo_pitch(const int32_t *hist_l, const int32_t *hist_r) const {
    int32_t mono[kPlcHistorySamples];
    for (uint32_t i = 0u; i < kPlcHistorySamples; ++i) {
        mono[i] = (hist_l[i] + hist_r[i]) >> 1;
    }
    return find_pitch_period(mono);
}

void MultiChannelPlc::generate_plc_frame(ChState &st, uint16_t pitch, int32_t *out) {
    if (pitch < 16u || pitch > 96u) pitch = 48u;

    /* Compute local peak over last 192 samples to strictly bound PLC amplitude */
    int32_t local_peak = 0;
    for (uint32_t i = 0u; i < kPlcHistorySamples; ++i) {
        const int32_t a = (st.hist[i] < 0) ? -st.hist[i] : st.hist[i];
        if (a > local_peak) local_peak = a;
    }

    const bool first_lost = !st.in_plc;
    if (first_lost) {
        st.in_plc       = true;
        st.lost_streak  = 1u;
        st.pitch_period = pitch;
        st.gain_q15     = 32768;
    } else {
        ++st.lost_streak;
        st.gain_q15 = static_cast<int32_t>((static_cast<int64_t>(st.gain_q15) * kPlcDecayQ15 + 16384) >> 15);
    }

    const int32_t start_gain = st.gain_q15;
    const int32_t end_gain   = (st.lost_streak >= 2u)
                                   ? static_cast<int32_t>((static_cast<int64_t>(start_gain) * kPlcDecayQ15 + 16384) >> 15)
                                   : start_gain;

    /*
     * Generate N + 16 samples:
     *   [0 .. N-1]   -> output frame T-1
     *   [N .. N+15]  -> saved in st.plc_tail[0..15] for click-free recovery crossfade
     */
    const int32_t last_s = st.hist[kPlcHistorySamples - 1u];
    const uint32_t total_gen = static_cast<uint32_t>(frame_size_) + kPlcCrossfadeLen;

    for (uint32_t n = 0u; n < total_gen; ++n) {
        const uint32_t src_idx = kPlcHistorySamples - pitch + (n % pitch);
        const int32_t  p_samp  = st.hist[src_idx];

        const uint32_t g_idx = (n < frame_size_) ? n : frame_size_;
        const int32_t  g_q15 = start_gain +
                               static_cast<int32_t>((static_cast<int64_t>(end_gain - start_gain) * g_idx) / frame_size_);

        int64_t val = (static_cast<int64_t>(p_samp) * g_q15 + 16384) >> 15;

        if (n < kPlcCrossfadeLen) {
            const int32_t w = kCosFadeInQ15[n];
            const int64_t prev_cont = first_lost ? static_cast<int64_t>(last_s)
                                                 : static_cast<int64_t>(st.plc_tail[n]);
            val = (prev_cont * (32768 - w) + val * w + 16384) >> 15;
        }

        const int32_t bounded = clamp_i32_bound(clamp_pcm(val, bit_depth_), -local_peak, local_peak);
        if (n < frame_size_) {
            out[n] = bounded;
        } else {
            /* Anchor forward overlap tail smoothly to out[frame_size_-1] to prevent pitch-wrap clicks */
            const uint32_t ti = n - frame_size_;
            const int32_t anchor = out[frame_size_ - 1u];
            const int32_t tw = kCosFadeInQ15[ti];
            const int64_t smooth_tail = (static_cast<int64_t>(anchor) * (32768 - tw) +
                                         static_cast<int64_t>(bounded) * tw + 16384) >> 15;
            st.plc_tail[ti] = clamp_i32_bound(smooth_tail, -local_peak, local_peak);
        }
    }

    push_history(st, out);
}

void MultiChannelPlc::on_live_channel(uint16_t ch, int32_t *pcm_ch_inout) {
    if (ch >= num_channels_ || pcm_ch_inout == nullptr) return;
    ChState &st = states_[ch];

    if (st.in_plc) {
        /* Smooth 16-sample Q15 cosine crossfade between saved plc_tail[0..15] and live/Ghost frame */
        const uint32_t fade_n = (frame_size_ < kPlcCrossfadeLen) ? frame_size_ : kPlcCrossfadeLen;
        for (uint32_t n = 0u; n < fade_n; ++n) {
            const int32_t w = kCosFadeInQ15[n];
            const int64_t blended = (static_cast<int64_t>(st.plc_tail[n]) * (32768 - w) +
                                     static_cast<int64_t>(pcm_ch_inout[n]) * w + 16384) >> 15;
            pcm_ch_inout[n] = clamp_pcm(blended, bit_depth_);
        }
        st.in_plc      = false;
        st.lost_streak = 0u;
        st.gain_q15    = 32768;
    }

    push_history(st, pcm_ch_inout);
}

void MultiChannelPlc::conceal_lost_channels(
    const uint8_t lost_mask[ULAC_ACTIVE_MASK_BYTES],
    int32_t      *pcm_planar_out
) {
    if (pcm_planar_out == nullptr) return;

    auto is_lost = [&](uint16_t c) -> bool {
        return (lost_mask[c >> 3] & static_cast<uint8_t>(1u << (c & 7u))) != 0u;
    };

    for (uint16_t c = 0u; c < num_channels_; c = static_cast<uint16_t>(c + 2u)) {
        const bool lost_l = is_lost(c);
        const bool has_r  = (c + 1u < num_channels_);
        const bool lost_r = has_r && is_lost(static_cast<uint16_t>(c + 1u));

        if (lost_l && lost_r) {
            uint16_t joint_pitch = states_[c].in_plc
                                       ? states_[c].pitch_period
                                       : find_joint_stereo_pitch(states_[c].hist, states_[c + 1u].hist);
            generate_plc_frame(states_[c],      joint_pitch, pcm_planar_out + static_cast<size_t>(c) * frame_size_);
            generate_plc_frame(states_[c + 1u], joint_pitch, pcm_planar_out + static_cast<size_t>(c + 1u) * frame_size_);
        } else {
            if (lost_l) {
                const uint16_t p = states_[c].in_plc ? states_[c].pitch_period : find_pitch_period(states_[c].hist);
                generate_plc_frame(states_[c], p, pcm_planar_out + static_cast<size_t>(c) * frame_size_);
            }
            if (lost_r) {
                const uint16_t p = states_[c + 1u].in_plc ? states_[c + 1u].pitch_period : find_pitch_period(states_[c + 1u].hist);
                generate_plc_frame(states_[c + 1u], p, pcm_planar_out + static_cast<size_t>(c + 1u) * frame_size_);
            }
        }
    }
}

} /* namespace ulac::transport */
