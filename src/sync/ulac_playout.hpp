#ifndef ULAC_SYNC_PLAYOUT_HPP
#define ULAC_SYNC_PLAYOUT_HPP

#include "ulac/ulac.h"
#include "ulac_asrc.hpp"
#include "ulac_pll.hpp"

#include <cstdint>
#include <vector>

namespace ulac::sync {

struct PlayoutStats {
    uint64_t underruns;
    uint64_t overruns;
    uint32_t current_fill_samples;
    uint32_t target_delay_samples;
    uint32_t jitter_p995_us;
    int32_t  current_ppm;
    /* v1.8.0 LINK_GAP (counted apart from underruns) */
    uint64_t link_gaps;          /* enter_link_gap() calls that started a gap */
    uint64_t gap_mute_frames;    /* frames played as fade-out / silence inside a gap (not underruns) */
    uint64_t gap_recenters;      /* recenter_after_gap() calls */
    int64_t  last_recenter_delta_samples; /* samples padded (+) or dropped (-) by the last recentre */
};

/*
 * Dual-mode Elastic / Locked Playout Buffer integrating:
 *   - ADAPTIVE target = max(P99.5 jitter + 4.0 ms, peak-hold jitter + 2.5 ms); the peak envelope
 *     attacks instantly, holds 4 s and then falls 0.8 ms/s. One isolated outlier lifts the target to
 *     at most max(floor, P99.5 + 4 ms) + 12 ms (a background scan); a second one within 4 s counts
 *     in full (AWDL, 1 Hz)
 *   - Integer 2nd-order PI-PLL
 *   - Polyphase Q32.32 SIMD ASRC (with Bit-Exact Bypass option)
 */
class PlayoutBuffer {
public:
    static constexpr uint32_t kMaxDelaySamples = 12000u; /* 250 ms at 48 kHz */
    static constexpr uint32_t kDefaultRingCapacity = 16384u; /* 341 ms at 48 kHz */

    PlayoutBuffer();

    void configure(
        uint16_t           num_channels,
        uint16_t           frame_size,
        uint8_t            bit_depth,
        ulac_buffer_mode_t mode,
        uint32_t           target_delay_samples,
        uint32_t           min_delay_samples,
        uint32_t           max_delay_samples,
        bool               clock_sync_disabled = false,
        uint32_t           ring_capacity = kDefaultRingCapacity, /* power of two; LOCKED Ethernet: 2048 */
        uint32_t           sample_rate_hz = 48000u               /* v1.9.0: exact ms windows at 48 / 96 kHz */
    );

    /* Bytes held by the sample ring (RAM audit) */
    size_t ring_bytes() const { return ring_store_.size() * sizeof(int32_t); }

    void reset();

    /*
     * Pushes a decoded planar frame (`frame_size` samples per channel) into the buffer.
     * `arrival_jitter_us`: observed packet inter-arrival jitter in microseconds.
     * `sub_sample_phase_q8`: optional fractional arrival phase in Q8 samples [0..frame_size<<8)
     *                        for immediate sub-sample PI-PLL frequency slope sensing.
     */
    void push_frame(const int32_t *pcm_planar, uint32_t arrival_jitter_us = 0u, int32_t sub_sample_phase_q8 = 0);

    /*
     * De-jittered media phase at the coming pull (Q8 samples): how far the TX media clock has
     * advanced past the last pushed sample. Lets the caller feed the PI-PLL a timestamp-derived
     * phase instead of raw packet arrival, so network jitter never reads as crystal drift.
     */
    void set_media_phase_q8(int32_t phase_q8) { err_filt_q8_ = phase_q8; }

    /*
     * Pulls one DAC frame (`frame_size` samples per channel) through PI-PLL + Q32.32 ASRC.
     */
    void pull_frame(int32_t *pcm_planar_out);

    /*
     * v1.8.0 link-flap resilience (LINK_GAP: the network went silent for > 25 ms):
     *   enter_link_gap()     - PI-PLL integrator frozen (PiPll::set_hold); buffered audio keeps playing, and once
     *                          it is exhausted the output fades out over 16 samples from the last played sample
     *                          and stays silent: such frames count as gap_mute_frames, not underruns, and leave
     *                          no underrun debt;
     *   recenter_after_gap() - call right after pushing the first complete superframe after the gap, with the media
     *                          phase the next pull will be given (set_media_phase_q8): the level is set so that this
     *                          pull sees exactly target_delay_samples (fill - frame + phase = target, to the sample;
     *                          the PLL error starts at the sub-sample remainder), by padding silence before the new
     *                          audio or dropping the oldest samples; the first 16 new samples are faded in; the
     *                          resampler restarts at phase 0; PLL hold released.
     */
    void enter_link_gap();
    /* v1.8.1: extra_samples = start margin added on top of the steady-state level (LOCKED: half a frame) */
    void recenter_after_gap(int32_t next_pull_media_phase_q8 = 0, uint32_t extra_samples = 0u);
    bool in_link_gap() const { return gap_; }
    /*
     * v1.8.1 LOCKED start margin: the playout runs `samples` above the target at the first pull (after the start or a
     * LINK_GAP return) and gives them back at kStartMarginSlewPpm through the decoupled elastic path (outside the PI
     * integrator, like the ADAPTIVE slew): the PLL error is measured against target + the remaining margin.
     */
    void set_start_margin(uint32_t samples) { margin_q32_ = static_cast<int64_t>(samples) << 32; }
    int32_t start_margin_left_q8() const { return static_cast<int32_t>(margin_q32_ >> 24); }
    static constexpr int64_t kStartMarginSlewPpm = 100; /* 24 samples in 5.0 s, 0.17 cent */

    /* ADAPTIVE floor, live: raised while a radio wakes up, lowered afterwards */
    void set_min_delay(uint32_t samples);

    /* Drops the peak-hold memory: a start-up event says nothing about the stream that follows */
    void forget_peaks();

    /* Survives configure() / reset(): it describes the hardware, not the stream */
    void set_dac_ppm(int32_t ppm) { pll_.set_dac_ppm(ppm); }

    const PlayoutStats &stats() const { return stats_; }
    uint32_t            fill_samples() const { return fill_; }
    uint32_t            target_delay_samples() const { return target_delay_; }
    uint32_t            sample_rate_hz() const { return sample_rate_hz_; }
    uint64_t            asrc_step_q32() const { return asrc_.step_q32(); }
    int32_t             pll_integrator_ppm() const { return pll_.integrator_ppm(); }
    int64_t             pll_integrator_q32() const { return pll_.integrator_q32(); }
    bool                asrc_is_bypass() const { return asrc_.is_bit_exact_bypass(); }
    uint64_t            asrc_silent_channel_frames() const { return asrc_.silent_channel_frames(); }
    /* v1.7.2 --rx-threads: the ASRC runs its 8-channel units on this pool */
    void                set_worker_pool(WorkerPool *pool) { asrc_.set_worker_pool(pool); }

private:
    static constexpr uint32_t kJitterWinSize = 200u; /* 2nd max = exact P99.5 */

    void update_jitter_estimator(uint32_t jitter_us);

    uint16_t           num_channels_;
    uint16_t           frame_size_;
    uint8_t            bit_depth_;
    uint32_t           sample_rate_hz_ = 48000u;
    ulac_buffer_mode_t mode_;
    uint32_t           target_delay_;
    uint32_t           min_delay_;
    uint32_t           max_delay_;
    bool               primed_;

    uint32_t             write_pos_;
    uint32_t             read_pos_;
    uint32_t             fill_;
    uint32_t             ring_cap_;  /* samples per channel */
    std::vector<int32_t> ring_store_; /* [num_channels * ring_cap_] + 64-byte alignment slack */
    int32_t             *ring_;
    std::vector<int32_t> scratch_in_;

    uint32_t jitter_ring_[kJitterWinSize];
    uint32_t jitter_idx_;
    uint32_t jitter_cnt_;
    uint32_t jitter_seen_;     /* pushes so far, saturating */
    uint64_t peak_us_q8_;      /* peak-hold envelope */
    uint32_t spike_age_smp_;   /* media samples since the last outlier, saturating */
    uint32_t peak_hold_smp_;   /* media samples left before the envelope starts to fall */
    int32_t  err_filt_q8_;
    uint32_t underrun_debt_; /* samples replaced by silence that must be skipped on arrival */
    bool     fast_relax_;    /* ADAPTIVE: level far above target, draining at the fast rate */
    int64_t  ref_delay_q32_; /* Decoupled elastic reference level in Q32 samples */

    bool                 gap_ = false;
    bool                 gap_faded_ = false;  /* the 16-sample fade-out of this gap has been played */
    std::vector<int32_t> last_out_;           /* last output sample per channel (fade-out start) */
    uint32_t             gap_pushed_ = 0u;
    int64_t              margin_q32_ = 0;     /* v1.8.1 LOCKED start margin still to give back (Q32 samples) */    /* samples pushed since enter_link_gap() (the new audio) */

    PiPll         pll_;
    PolyphaseAsrc asrc_;
    PlayoutStats  stats_;
};

/*
 * v1.8.1 RX daemon policy (shared by ulac_node and test_link_flap_recovery):
 *   - rx_eof_expired: the receiver ends on stream silence only with an explicit --rx-eof-timeout-ms (0 = never; a
 *     silent link stays in LINK_GAP until BYE, its own --duration or SIGINT / SIGTERM);
 *   - locked_start_margin_samples: LOCKED first pull after RX_START and after a LINK_GAP return sees target + half a
 *     frame, so a delivery stall as long as the whole buffer still leaves the full target before an underrun.
 */
inline bool rx_eof_expired(int64_t silent_ns, uint32_t eof_timeout_ms) {
    return eof_timeout_ms != 0u && silent_ns > static_cast<int64_t>(eof_timeout_ms) * 1000000LL;
}
constexpr uint32_t locked_start_margin_samples(uint16_t frame_size) { return frame_size / 2u; }

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_PLAYOUT_HPP */
