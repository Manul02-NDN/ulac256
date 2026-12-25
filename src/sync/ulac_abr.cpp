#include "ulac_abr.hpp"

namespace ulac::sync {

namespace {

inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint16_t get_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t get_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (~(crc & 1u)) + 1u;
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

} /* namespace */

size_t serialize_feedback(const ChronoFeedback &fb, uint8_t out[kFeedbackBytes]) {
    put_u16_le(out + 0u,  kFeedbackMagic);
    out[2] = 2u; /* version */
    out[3] = fb.flags;
    put_u16_le(out + 4u,  fb.pre_fec_loss_q16);
    put_u16_le(out + 6u,  fb.post_fec_loss_q16);
    put_u16_le(out + 8u,  fb.max_burst_len);
    put_u16_le(out + 10u, fb.jitter_p99_us);
    put_u32_le(out + 12u, fb.min_rtt_us);
    put_u32_le(out + 16u, static_cast<uint32_t>(fb.buffer_headroom_samples));
    put_u16_le(out + 20u, fb.owd_inflation_us);
    put_u16_le(out + 22u, fb.buffer_pressure_pct);
    const uint32_t crc = crc32_ieee(out, 24u);
    put_u32_le(out + 24u, crc);
    return kFeedbackBytes;
}

bool parse_feedback(const uint8_t *in, size_t in_size, ChronoFeedback &fb) {
    if (in == nullptr || in_size < kFeedbackBytes) return false;
    if (get_u16_le(in + 0u) != kFeedbackMagic || in[2] != 2u) return false;
    const uint32_t expected_crc = crc32_ieee(in, 24u);
    if (get_u32_le(in + 24u) != expected_crc) return false;

    fb.flags                   = in[3];
    fb.pre_fec_loss_q16        = get_u16_le(in + 4u);
    fb.post_fec_loss_q16       = get_u16_le(in + 6u);
    fb.max_burst_len           = get_u16_le(in + 8u);
    fb.jitter_p99_us           = get_u16_le(in + 10u);
    fb.min_rtt_us              = get_u32_le(in + 12u);
    fb.buffer_headroom_samples = static_cast<int32_t>(get_u32_le(in + 16u));
    fb.owd_inflation_us        = get_u16_le(in + 20u);
    fb.buffer_pressure_pct     = get_u16_le(in + 22u);
    return true;
}

AbrController::AbrController()
    : mode_(ULAC_QUALITY_ADAPTIVE),
      fixed_profile_(ULAC_PROFILE_L0),
      fixed_fec_pct_(0u),
      fixed_ghost_(false),
      level_(0u),
      loss_hist_{},
      hist_idx_(0u),
      hist_cnt_(0u),
      clean_cnt_(0u),
      since_down_(0u),
      bloat_streak_(0u),
      unrec_hist_(0u),
      press_streak_(0u),
      shield_(false),
      blind_down_(false),
      shield_clean_(0u),
      umbrella_(0u),
      umb_clean_(0u),
      umb_tail_ms_(0u),
      stream_ms_(0u),
      decision_{} {
    reset();
}

void AbrController::configure(
    ulac_quality_mode_t mode,
    ulac_profile_t      fixed_profile,
    uint8_t             fixed_fec_pct,
    bool                fixed_ghost
) {
    mode_          = mode;
    fixed_profile_ = fixed_profile;
    fixed_fec_pct_ = fixed_fec_pct;
    fixed_ghost_   = fixed_ghost;
    reset();
}

void AbrController::reset() {
    level_         = 0u;
    for (uint32_t i = 0u; i < kCleanWin; ++i) loss_hist_[i] = 0u;
    hist_idx_     = 0u;
    hist_cnt_     = 0u;
    clean_cnt_    = 0u;
    since_down_   = kHoldOff;
    bloat_streak_ = 0u;
    unrec_hist_   = 0u;
    press_streak_ = 0u;
    shield_       = false;
    blind_down_   = false;
    shield_clean_ = 0u;
    umbrella_     = 0u;
    umb_clean_    = 0u;
    umb_tail_ms_  = 0u;
    stream_ms_    = 0u;
    if (mode_ == ULAC_QUALITY_FIXED) {
        decision_.profile          = fixed_profile_;
        decision_.fec_overhead_pct = fixed_fec_pct_;
        decision_.enable_ghost     = fixed_ghost_;
        decision_.ghost_delay      = 3u;
        decision_.state_level      = static_cast<uint8_t>(fixed_profile_);
    } else {
        apply_level(0u);
    }
}

void AbrController::apply_level(uint8_t level) {
    level_ = (level > 3u) ? 3u : level;
    decision_.state_level = level_;
    decision_.ghost_delay = (umbrella_ == 1u) ? 6u : 3u;
    switch (level_) {
        case 0u: /* Clean Ethernet: L0 Studio Lossless, 0% FEC */
            decision_.profile          = ULAC_PROFILE_L0;
            decision_.fec_overhead_pct = 0u;
            decision_.enable_ghost     = false;
            break;
        case 1u: /* Low loss: L1 HD Near-Lossless, 12% FEC */
            decision_.profile          = ULAC_PROFILE_L1;
            decision_.fec_overhead_pct = 12u;
            decision_.enable_ghost     = false;
            break;
        case 2u: /* Congestion: L2 Perceptual Clean, 25% EW-RLC + Ghost(D=3) */
            decision_.profile          = ULAC_PROFILE_L2;
            decision_.fec_overhead_pct = 25u;
            decision_.enable_ghost     = true;
            break;
        default: /* Severe Storm: L3 Survival Link, 33% EW-RLC + Ghost(D=3) */
            decision_.profile          = ULAC_PROFILE_L3;
            decision_.fec_overhead_pct = 33u;
            decision_.enable_ghost     = true;
            break;
    }
    if (umbrella_ == 2u && decision_.fec_overhead_pct < 12u) decision_.fec_overhead_pct = 12u;
    if (shield_ || umbrella_ == 1u) {
        const uint8_t pct = shield_ ? 25u : 20u; /* a cold radio must not get many more packets */
        if (decision_.fec_overhead_pct < pct) decision_.fec_overhead_pct = pct;
        decision_.enable_ghost = true;
    }
}

uint8_t AbrController::wanted_level(uint32_t loss) const {
    /* 0.5 % = 328, 2 % = 1311, 5 % = 3277 */
    if (loss > 3277u)                 return 3u;
    if (loss > 1311u && level_ < 2u)  return 2u;
    if (loss > 328u && level_ < 1u)   return 1u;
    return level_;
}

void AbrController::begin_stream() {
    if (mode_ == ULAC_QUALITY_FIXED) return;
    reset();
    umbrella_ = 1u;
    apply_level(0u);
}

AbrDecision AbrController::on_stream_time(uint32_t stream_ms) {
    stream_ms_ = stream_ms;
    if (umbrella_ == 1u && stream_ms >= 3500u && (umb_clean_ >= 5u || stream_ms >= 7000u)) {
        umbrella_    = 2u;
        umb_tail_ms_ = stream_ms;
        if (level_ == 0u) {
            /* The wake-up burst has been dealt with: it must not count against the link later */
            for (uint32_t i = 0u; i < kCleanWin; ++i) loss_hist_[i] = 0u;
            hist_cnt_     = kCleanWin;
            unrec_hist_   = 0u;
            bloat_streak_ = 0u;
            press_streak_ = 0u;
        }
        apply_level(level_);
    } else if (umbrella_ == 2u && stream_ms - umb_tail_ms_ >= 500u) {
        umbrella_ = 0u;
        apply_level(level_);
    }
    return decision_;
}

/* 1.5 % = 983 */
bool AbrController::umbrella_holds(uint32_t loss) const {
    return umbrella_ == 1u && level_ == 0u && loss < 983u;
}

AbrDecision AbrController::on_silence(uint32_t silent_ms) {
    if (mode_ == ULAC_QUALITY_FIXED) return decision_;
    if (silent_ms > 350u && !shield_) {
        shield_ = true;
        apply_level(level_);
    }
    if (shield_) {
        if (silent_ms > 350u) shield_clean_ = 0u;
        if (silent_ms > 2500u && !blind_down_ && level_ == 0u && (umbrella_ != 1u || stream_ms_ >= 3500u)) {
            blind_down_ = true;
            clean_cnt_  = 0u; /* clean history from before the blackout proves nothing */
            apply_level(1u);
        }
    }
    return decision_;
}

AbrDecision AbrController::on_feedback(const ChronoFeedback &fb) {
    if (mode_ == ULAC_QUALITY_FIXED) {
        return decision_;
    }

    if ((fb.flags & kFeedbackFlagAlert) != 0u) {
        /* Window in progress: nine finished windows + this one. Nothing is stored. */
        const uint32_t past = (hist_cnt_ < kLossWin - 1u) ? hist_cnt_ : kLossWin - 1u;
        uint32_t s = fb.pre_fec_loss_q16;
        for (uint32_t i = 1u; i <= past; ++i) s += loss_hist_[(hist_idx_ + kCleanWin - i) % kCleanWin];
        /* Under the umbrella the mean is over a full second even when less has been seen */
        const uint32_t mean = s / (umbrella_ == 1u ? kLossWin : past + 1u);
        const uint8_t  w    = umbrella_holds(mean) ? level_ : wanted_level(mean);
        umb_clean_    = 0u;
        shield_clean_ = 0u;
        if (w > level_) {
            since_down_ = 0u;
            clean_cnt_  = 0u;
            blind_down_ = false; /* a measured reason from here on */
            apply_level(w);
        }
        return decision_;
    }

    if (shield_) {
        shield_clean_ = (fb.pre_fec_loss_q16 < 66u) ? shield_clean_ + 1u : 0u;
        if (shield_clean_ >= 3u) {
            shield_ = false;
            apply_level(blind_down_ ? 0u : level_);
            blind_down_   = false;
            shield_clean_ = 0u;
        }
    }

    loss_hist_[hist_idx_] = fb.pre_fec_loss_q16;
    hist_idx_ = (hist_idx_ + 1u) % kCleanWin;
    if (hist_cnt_ < kCleanWin) ++hist_cnt_;

    /* Mean raw loss over the last second (Q16): one isolated burst is not a degraded link */
    const uint32_t n = (hist_cnt_ < kLossWin) ? hist_cnt_ : kLossWin;
    uint32_t sum = 0u;
    for (uint32_t i = 1u; i <= n; ++i) sum += loss_hist_[(hist_idx_ + kCleanWin - i) % kCleanWin];
    const uint32_t loss = sum / (umbrella_ == 1u ? kLossWin : n);
    const bool     hold = umbrella_holds(loss);
    umb_clean_ = (fb.pre_fec_loss_q16 < 66u) ? umb_clean_ + 1u : 0u;

    uint8_t want = hold ? level_ : wanted_level(loss);

    if (since_down_ < kHoldOff) ++since_down_;
    unrec_hist_   = ((unrec_hist_ << 1) | ((fb.post_fec_loss_q16 > 0u || fb.max_burst_len >= 8u) ? 1u : 0u)) & 0x1Fu;
    bloat_streak_ = (fb.owd_inflation_us > 8000u) ? bloat_streak_ + 1u : 0u;
    press_streak_ = (fb.buffer_pressure_pct >= 85u) ? press_streak_ + 1u : 0u;
    uint32_t unrec = 0u;
    for (uint32_t b = unrec_hist_; b != 0u; b >>= 1) unrec += b & 1u;

    if (!hold && want == level_ && level_ < 3u && since_down_ >= kHoldOff &&
        (bloat_streak_ >= 3u || press_streak_ >= 3u || unrec >= 3u)) {
        want = static_cast<uint8_t>(level_ + 1u);
        bloat_streak_ = 0u;
        press_streak_ = 0u;
        unrec_hist_   = 0u;
    }
    if (want > level_) {
        since_down_ = 0u;
        clean_cnt_  = 0u;
        blind_down_ = false;
        apply_level(want);
        return decision_;
    }

    /* Step up: 2.5 s below 0.1 % (66) mean loss with the queue back under half its alarm level */
    if (fb.owd_inflation_us > 4000u || fb.buffer_pressure_pct >= 85u) clean_cnt_ = 0u;
    else if (clean_cnt_ < kCleanWin) ++clean_cnt_;
    if (level_ > 0u && clean_cnt_ >= kCleanWin) {
        uint32_t total = 0u;
        for (uint32_t i = 0u; i < kCleanWin; ++i) total += loss_hist_[i];
        if (total < 66u * kCleanWin) {
            clean_cnt_ = 0u;
            apply_level(static_cast<uint8_t>(level_ - 1u));
        }
    }
    return decision_;
}

} /* namespace ulac::sync */
