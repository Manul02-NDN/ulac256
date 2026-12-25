#include "ulac_avsync.hpp"

#include <algorithm>
#include <cstring>

namespace ulac::sync {

ChronoAvSync::ChronoAvSync()
    : num_channels_(0u),
      sample_rate_hz_(48000u),
      ptp_win_{},
      ptp_idx_(0u),
      ptp_cnt_(0u),
      ptp_init_(false),
      clock_offset_ns_(0),
      min_rtt_ns_(0),
      drift_ppb_(0),
      drift_init_(false),
      epoch_best_{},
      epoch_n_(0u),
      epochs_{},
      epoch_idx_(0u),
      epoch_cnt_(0u),
      max_delay_samples_(24000u),
      av_delay_samples_(0u),
      delay_write_pos_(0u) {}

void ChronoAvSync::configure(uint16_t num_channels, uint32_t sample_rate_hz) {
    num_channels_      = num_channels;
    sample_rate_hz_    = (sample_rate_hz > 0u) ? sample_rate_hz : 48000u;
    /* 500 ms max delay + 256 samples headroom */
    max_delay_samples_ = static_cast<uint32_t>((static_cast<uint64_t>(sample_rate_hz_) * 500ULL) / 1000ULL) + 256u;
    delay_buf_.assign(static_cast<size_t>(num_channels_) * max_delay_samples_, 0);
    reset();
}

void ChronoAvSync::reset() {
    ptp_idx_          = 0u;
    ptp_cnt_          = 0u;
    ptp_init_         = false;
    clock_offset_ns_  = 0;
    min_rtt_ns_       = 0;
    drift_ppb_        = 0;
    drift_init_       = false;
    epoch_n_          = 0u;
    epoch_idx_        = 0u;
    epoch_cnt_        = 0u;
    av_delay_samples_ = 0u;
    delay_write_pos_  = 0u;
    std::fill(delay_buf_.begin(), delay_buf_.end(), 0);
}

void ChronoAvSync::update_ptp_exchange(int64_t t1_ns, int64_t t2_ns, int64_t t3_ns, int64_t t4_ns) {
    /*
     * Standard 4-timestamp PTP-Lite equations:
     *   rtt_ns    = (t4 - t1) - (t3 - t2)
     *   offset_ns = ((t2 - t1) + (t3 - t4)) / 2   (TX_clock - RX_clock)
     */
    const int64_t rtt    = (t4_ns - t1_ns) - (t3_ns - t2_ns);
    if (rtt < 0) return;

    const int64_t offset = ((t2_ns - t1_ns) + (t3_ns - t4_ns)) / 2;
    const int64_t t_mid  = t1_ns / 2 + t4_ns / 2 + ((t1_ns % 2) + (t4_ns % 2)) / 2;

    ptp_win_[ptp_idx_] = PtpSample{ rtt, offset, t_mid };
    ptp_idx_ = (ptp_idx_ + 1u) % kPtpWindowSize;
    if (ptp_cnt_ < kPtpWindowSize) ++ptp_cnt_;

    /* Select minimum-RTT sample over 64-sample window to reject asymmetric Wi-Fi queue spikes */
    uint32_t best_i   = 0u;
    int64_t  best_rtt = ptp_win_[0].rtt_ns;
    for (uint32_t i = 1u; i < ptp_cnt_; ++i) {
        if (ptp_win_[i].rtt_ns < best_rtt) {
            best_rtt = ptp_win_[i].rtt_ns;
            best_i   = i;
        }
    }

    /*
     * v1.7 24/7: the min-RTT probe may be up to a whole window old (64 probes = 3.2 s at 20 Hz). Its
     * offset is stale by drift * age (30 ppm * 3.2 s = 96 us), so the drift is measured between the
     * min-RTT probes of the oldest and the newest of 16 epochs of 32 probes (~24 s baseline at 20 Hz:
     * 10 us of queueing noise reads as 0.4 ppm) and the chosen offset is carried to now. A thermal
     * ramp of 1 ppm/min lags by < 0.2 ppm over that baseline.
     * Integer only (0 FP): |doff| < 2^33 ns keeps doff * 1e9 inside int64.
     */
    if (epoch_n_ == 0u || rtt < epoch_best_.rtt_ns) epoch_best_ = PtpSample{ rtt, offset, t_mid };
    if (++epoch_n_ == kPtpEpochProbes) {
        epochs_[epoch_idx_] = epoch_best_;
        epoch_idx_ = (epoch_idx_ + 1u) % kPtpEpochs;
        if (epoch_cnt_ < kPtpEpochs) ++epoch_cnt_;
        epoch_n_ = 0u;
        if (epoch_cnt_ >= 3u) {
            const PtpSample &e_new = epochs_[(epoch_idx_ + kPtpEpochs - 1u) % kPtpEpochs];
            const PtpSample &e_old = epochs_[(epoch_idx_ + kPtpEpochs - epoch_cnt_) % kPtpEpochs];
            const int64_t dt   = e_new.t_ns - e_old.t_ns;
            const int64_t doff = e_new.offset_ns - e_old.offset_ns;
            constexpr int64_t kMaxDriftPpb = 2000000; /* +/-2000 ppm: anything beyond is a clock step */
            if (dt >= 1000000000 && doff > -(1LL << 33) && doff < (1LL << 33)) {
                drift_ppb_  = std::clamp<int64_t>((doff * 1000000000LL) / dt, -kMaxDriftPpb, kMaxDriftPpb);
                drift_init_ = true;
            }
        }
    }

    min_rtt_ns_ = best_rtt;
    const int64_t age      = t_mid - ptp_win_[best_i].t_ns;
    const int64_t best_off = ptp_win_[best_i].offset_ns +
                             (drift_init_ && age > 0 && age < (1LL << 40) ? (drift_ppb_ * age) / 1000000000LL : 0);
    if (!ptp_init_) {
        clock_offset_ns_ = best_off;
        ptp_init_        = true;
    } else {
        /* Smooth integer EMA (alpha = 1/4) toward min-RTT offset */
        clock_offset_ns_ += (best_off - clock_offset_ns_) >> 2;
    }
}

void ChronoAvSync::set_video_render_latency_ns(int64_t video_latency_ns, int64_t audio_pipeline_latency_ns) {
    if (video_latency_ns < 0) video_latency_ns = 0;
    if (video_latency_ns > kMaxVideoLatencyNs) video_latency_ns = kMaxVideoLatencyNs;

    const int64_t delta_ns = video_latency_ns - audio_pipeline_latency_ns;
    if (delta_ns <= 0) {
        av_delay_samples_ = 0u;
        return;
    }

    /* Round to nearest sample: round(delta_ns * sample_rate_hz / 1e9) -> <= 0.5 sample (10.4 us) error! */
    const uint64_t num = static_cast<uint64_t>(delta_ns) * static_cast<uint64_t>(sample_rate_hz_) + 500000000ULL;
    uint32_t samples = static_cast<uint32_t>(num / 1000000000ULL);
    if (samples >= max_delay_samples_) samples = max_delay_samples_ - 1u;
    av_delay_samples_ = samples;
}

int64_t ChronoAvSync::compute_actual_playout_pts_ns(
    uint64_t capture_pts_ns,
    uint32_t playout_buf_samples,
    bool     asrc_active
) const {
    const uint32_t total_samples = playout_buf_samples +
                                   (asrc_active ? kAsrcGroupDelay : 0u) +
                                   av_delay_samples_;
    const int64_t delay_ns = static_cast<int64_t>(
        (static_cast<uint64_t>(total_samples) * 1000000000ULL + (sample_rate_hz_ >> 1)) / sample_rate_hz_
    );
    /* Convert TX capture_pts_ns into RX clock domain and add exact audio path delay */
    return (static_cast<int64_t>(capture_pts_ns) - clock_offset_ns_) + delay_ns;
}

void ChronoAvSync::process_delay_line(const int32_t *in_planar, int32_t *out_planar, uint32_t frame_size) {
    if (in_planar == nullptr || out_planar == nullptr || num_channels_ == 0u || frame_size == 0u) {
        return;
    }

    if (av_delay_samples_ == 0u) {
        if (in_planar != out_planar) {
            std::memcpy(out_planar, in_planar,
                        static_cast<size_t>(num_channels_) * frame_size * sizeof(int32_t));
        }
        return;
    }

    const uint32_t cap = max_delay_samples_;
    const uint32_t read_start = (delay_write_pos_ + cap - av_delay_samples_) % cap;

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        const int32_t *src = in_planar  + static_cast<size_t>(c) * frame_size;
        int32_t       *dst = out_planar + static_cast<size_t>(c) * frame_size;
        int32_t       *buf = delay_buf_.data() + static_cast<size_t>(c) * cap;

        uint32_t wp = delay_write_pos_;
        uint32_t rp = read_start;
        for (uint32_t n = 0u; n < frame_size; ++n) {
            buf[wp] = src[n];
            dst[n]  = buf[rp];
            if (++wp == cap) wp = 0u;
            if (++rp == cap) rp = 0u;
        }
    }

    delay_write_pos_ = (delay_write_pos_ + frame_size) % cap;
}

} /* namespace ulac::sync */
