#ifndef ULAC_SYNC_ABR_HPP
#define ULAC_SYNC_ABR_HPP

#include "ulac/ulac.h"

#include <cstddef>
#include <cstdint>

namespace ulac::sync {

inline constexpr uint16_t kFeedbackMagic = 0x5546u; /* 'U','F' LE */
inline constexpr size_t   kFeedbackBytes = 28u;

/*
 * 28-byte wire feedback packet (including CRC32) from RX -> TX:
 *   [0..1]   magic (0x5546)
 *   [2]      version (2)
 *   [3]      flags             (bit 0 = Alert: out-of-schedule, window still open)
 *   [4..5]   pre_fec_loss_q16  (0..65535 = 0..100%)
 *   [6..7]   post_fec_loss_q16 (0..65535 = 0..100%)
 *   [8..9]   max_burst_len     (packets)
 *   [10..11] jitter_p99_us     (microseconds)
 *   [12..15] min_rtt_us        (microseconds)
 *   [16..19] buffer_headroom_samples (signed int32)
 *   [20..21] owd_inflation_us  (median transit above its 10 s baseline = queue growth)
 *   [22..23] buffer_pressure_pct (required jitter buffer as % of its ceiling)
 *   [24..27] crc32             (IEEE 802.3 CRC32 over bytes 0..23)
 */
struct ChronoFeedback {
    uint16_t pre_fec_loss_q16;
    uint16_t post_fec_loss_q16;
    uint16_t max_burst_len;
    uint16_t jitter_p99_us;
    uint32_t min_rtt_us;
    int32_t  buffer_headroom_samples;
    uint16_t owd_inflation_us;
    uint16_t buffer_pressure_pct;
    uint8_t  flags;
};

inline constexpr uint8_t kFeedbackFlagAlert = 0x01u;

size_t serialize_feedback(const ChronoFeedback &fb, uint8_t out[kFeedbackBytes]);
bool   parse_feedback(const uint8_t *in, size_t in_size, ChronoFeedback &fb);

struct AbrDecision {
    ulac_profile_t profile;
    uint8_t        fec_overhead_pct; /* 0, 12, 25, or 33 */
    bool           enable_ghost;
    uint8_t        ghost_delay;
    uint8_t        state_level;      /* 0=Clean, 1=Mild, 2=Congestion, 3=Storm */
};

/*
 * Deterministic Network Quality Controller (0 FP, one report every 100 ms):
 *   - ULAC_QUALITY_FIXED:    holds fixed profile & FEC level
 *   - ULAC_QUALITY_ADAPTIVE: quality follows LOSS and QUEUE GROWTH only. Stationary jitter is the
 *     jitter buffer's job and never lowers quality.
 *     Down: 1 s mean raw loss > 0.5 % -> L1, > 2 % -> L2, > 5 % -> L3 (may jump); one more level for
 *           persistent unrecovered loss, queue growth > 8 ms for 300 ms, or a jitter buffer at
 *           >= 85 % of its ceiling.
 *     Alert report: its loss stands in for the window in progress; the regular report replaces it.
 *     Blind-Shield: > 350 ms without any report keeps the profile but adds 25 % FEC + Ghost(3);
 *           > 2.5 s costs one level (L0 -> L1 only). Three clean reports in a row undo both.
 *     Startup Umbrella: the first 3.5 s of a stream run L0 + 20 % FEC + Ghost(6), because a radio
 *           that was idle drops one burst while it wakes up. Less than 1.5 % loss (1 s mean) does
 *           not lower quality there. It ends after 0.5 s without loss, 7 s at the latest, and goes
 *           through 12 % FEC for 0.5 s.
 *     Up:   one level per 2.5 s with < 0.1 % loss and the queue drained, all the way back to L0.
 */
class AbrController {
public:
    AbrController();

    void configure(
        ulac_quality_mode_t mode,
        ulac_profile_t      fixed_profile = ULAC_PROFILE_L0,
        uint8_t             fixed_fec_pct = 0u,
        bool                fixed_ghost   = false
    );

    void reset();

    /* Feeds a ChronoFeedback report (e.g. every 100 ms) and returns current TX settings */
    AbrDecision on_feedback(const ChronoFeedback &fb);

    /* Arms the Startup Umbrella; call when media starts (again). on_stream_time() ends it. */
    void        begin_stream();
    AbrDecision on_stream_time(uint32_t stream_ms);
    bool        umbrella() const { return umbrella_ != 0u; }

    /* Call regularly with the time since the last valid report */
    AbrDecision on_silence(uint32_t silent_ms);
    bool blind_shield() const { return shield_; }

    const AbrDecision &current() const { return decision_; }

private:
    void apply_level(uint8_t level);
    uint8_t wanted_level(uint32_t loss_q16) const;
    bool    umbrella_holds(uint32_t loss_q16) const;

    ulac_quality_mode_t mode_;
    ulac_profile_t      fixed_profile_;
    uint8_t             fixed_fec_pct_;
    bool                fixed_ghost_;
    uint8_t             level_;
    static constexpr uint32_t kLossWin   = 10u; /* 1 s of reports */
    static constexpr uint32_t kCleanWin  = 25u; /* 2.5 s of reports per step up */
    static constexpr uint32_t kHoldOff   = 5u;  /* 0.5 s between level-by-level step-downs */

    uint16_t            loss_hist_[kCleanWin];
    uint32_t            hist_idx_;
    uint32_t            hist_cnt_;      /* total reports, saturating at kCleanWin */
    uint32_t            clean_cnt_;     /* reports since the last level change / impairment */
    uint32_t            since_down_;
    uint32_t            bloat_streak_;
    uint32_t            unrec_hist_;    /* 1 bit per report: unrecovered loss seen */
    uint32_t            press_streak_;
    bool                shield_;        /* Blind-Shield protection active */
    bool                blind_down_;    /* L1 was entered because of silence alone */
    uint32_t            shield_clean_;
    uint8_t             umbrella_;      /* 0 = off, 1 = full, 2 = tail */
    uint32_t            umb_clean_;     /* loss-free reports in a row */
    uint32_t            umb_tail_ms_;
    uint32_t            stream_ms_;
    AbrDecision         decision_;
};

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_ABR_HPP */
