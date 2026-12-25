#ifndef ULAC_SYNC_AVSYNC_HPP
#define ULAC_SYNC_AVSYNC_HPP

#include "ulac_asrc_table.hpp"

#include <cstdint>
#include <vector>

namespace ulac::sync {

/*
 * ChronoAnchor PTP-Lite (4-timestamp min-RTT filter over 64-sample window)
 * + Multi-Channel A/V Alignment Delay Line (0..500 ms, <= 1 sample accuracy, 0 FP).
 */
class ChronoAvSync {
public:
    static constexpr uint32_t kPtpWindowSize     = 64u;
    static constexpr int64_t  kMaxVideoLatencyNs = 500000000LL; /* 500 ms */

    ChronoAvSync();

    void configure(uint16_t num_channels, uint32_t sample_rate_hz = 48000u);
    void reset();

    /*
     * 4-timestamp PTP-Lite update (all in int64_t nanoseconds):
     *   t1: RX sends sync request
     *   t2: TX receives request
     *   t3: TX sends reply
     *   t4: RX receives reply
     * Rejects asymmetric Wi-Fi queue spikes via 64-sample sliding minimum-RTT filter.
     */
    void update_ptp_exchange(int64_t t1_ns, int64_t t2_ns, int64_t t3_ns, int64_t t4_ns);

    int64_t clock_offset_ns() const { return clock_offset_ns_; }
    int64_t min_rtt_ns() const { return min_rtt_ns_; }
    int64_t drift_ppb() const { return drift_ppb_; }

    /*
     * Sets target video render latency (0..500 ms). Automatically computes the
     * integer sample delay required for the audio alignment delay line so that
     * A/V sync error is <= 1 sample (20.8 us at 48 kHz).
     */
    void set_video_render_latency_ns(int64_t video_latency_ns, int64_t audio_pipeline_latency_ns);

    uint32_t av_delay_samples() const { return av_delay_samples_; }

    /*
     * Computes exact playout PTS in RX clock domain for the frame going to DAC,
     * including playout buffer depth, 8-sample ASRC group delay, and A/V delay line.
     */
    int64_t compute_actual_playout_pts_ns(
        uint64_t capture_pts_ns,
        uint32_t playout_buf_samples,
        bool     asrc_active
    ) const;

    /* Processes planar audio through the multi-channel A/V alignment delay line */
    void process_delay_line(const int32_t *in_planar, int32_t *out_planar, uint32_t frame_size);

private:
    struct PtpSample {
        int64_t rtt_ns;
        int64_t offset_ns;
        int64_t t_ns; /* local midpoint (t1 + t4) / 2: the instant the offset belongs to */
    };

    uint16_t             num_channels_;
    uint32_t             sample_rate_hz_;
    PtpSample            ptp_win_[kPtpWindowSize];
    uint32_t             ptp_idx_;
    uint32_t             ptp_cnt_;
    bool                 ptp_init_;
    int64_t              clock_offset_ns_;
    int64_t              min_rtt_ns_;
    int64_t              drift_ppb_;   /* remote-vs-local frequency from min-RTT probes of past epochs */
    bool                 drift_init_;
    /* Epochs of kPtpEpochProbes probes: the min-RTT probe of each, kept for kPtpEpochs epochs */
    static constexpr uint32_t kPtpEpochProbes = 32u;
    static constexpr uint32_t kPtpEpochs      = 16u;
    PtpSample            epoch_best_;
    uint32_t             epoch_n_;
    PtpSample            epochs_[kPtpEpochs];
    uint32_t             epoch_idx_;
    uint32_t             epoch_cnt_;

    uint32_t             max_delay_samples_;
    uint32_t             av_delay_samples_;
    uint32_t             delay_write_pos_;
    std::vector<int32_t> delay_buf_; /* [num_channels * max_delay_samples_] */
};

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_AVSYNC_HPP */
