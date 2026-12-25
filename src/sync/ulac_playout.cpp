#include "ulac_playout.hpp"

#include <algorithm>
#include <cstring>

namespace ulac::sync {

namespace {
constexpr uint32_t kSpikeWinSmp = 4u * 48000u; /* second outlier this close = periodic */
constexpr uint32_t kSpikeUs     = 12000u; /* what one isolated outlier may add to the target */
constexpr uint32_t kPeakGuardUs = 2500u;
}

PlayoutBuffer::PlayoutBuffer()
    : num_channels_(0u),
      frame_size_(48u),
      bit_depth_(24u),
      mode_(ULAC_BUFFER_LOCKED),
      target_delay_(96u),
      min_delay_(96u),
      max_delay_(960u),
      primed_(false),
      write_pos_(0u),
      read_pos_(0u),
      fill_(0u),
      ring_cap_(kDefaultRingCapacity),
      ring_(nullptr),
      jitter_ring_{},
      jitter_idx_(0u),
      jitter_cnt_(0u),
      jitter_seen_(0u),
      peak_us_q8_(0u),
      spike_age_smp_(kSpikeWinSmp + 1u),
      peak_hold_smp_(0u),
      err_filt_q8_(0),
      underrun_debt_(0u),
      fast_relax_(false),
      ref_delay_q32_(96LL << 32),
      stats_{} {}

void PlayoutBuffer::configure(
    uint16_t           num_channels,
    uint16_t           frame_size,
    uint8_t            bit_depth,
    ulac_buffer_mode_t mode,
    uint32_t           target_delay_samples,
    uint32_t           min_delay_samples,
    uint32_t           max_delay_samples,
    bool               clock_sync_disabled,
    uint32_t           ring_capacity,
    uint32_t           sample_rate_hz
) {
    num_channels_   = num_channels;
    frame_size_     = frame_size;
    bit_depth_      = bit_depth;
    sample_rate_hz_ = (sample_rate_hz > 0u) ? sample_rate_hz : 48000u;
    mode_           = mode;
    /*
     * ADAPTIVE keeps 2 frames + ASRC taps of guard. LOCKED honours an explicit 2-frame target
     * (2.0 ms @ N=48): a pull needs frame_size + 4 samples, the 32-tap history lives in the ASRC.
     */
    const uint32_t guard = (mode == ULAC_BUFFER_LOCKED) ? 0u : kAsrcTaps;
    min_delay_    = std::max<uint32_t>(min_delay_samples, static_cast<uint32_t>(frame_size) * 2u + guard);
    uint32_t cap = 256u;
    const uint32_t cap_ceil = (sample_rate_hz_ > 48000u) ? (kDefaultRingCapacity * 2u) : kDefaultRingCapacity;
    while (cap < ring_capacity && cap < cap_ceil) cap <<= 1u;
    ring_cap_ = cap;
    const uint32_t delay_ceil = (sample_rate_hz_ > 48000u) ? (kMaxDelaySamples * (sample_rate_hz_ / 48000u)) : kMaxDelaySamples;
    /* The ring must hold the deepest allowed delay plus one frame */
    max_delay_    = std::min<uint32_t>(std::min<uint32_t>(std::max(max_delay_samples, min_delay_), delay_ceil),
                                       ring_cap_ - frame_size - 8u);
    target_delay_ = std::clamp(target_delay_samples, std::min(min_delay_, max_delay_), max_delay_);

    ring_store_.assign(static_cast<size_t>(num_channels_) * ring_cap_ + 16u, 0);
    const uintptr_t a = reinterpret_cast<uintptr_t>(ring_store_.data());
    ring_ = ring_store_.data() + ((64u - (a & 63u)) & 63u) / sizeof(int32_t);
    scratch_in_.assign(static_cast<size_t>(num_channels_) * (frame_size_ + 32u), 0);
    last_out_.assign(num_channels_, 0);

    pll_.configure(mode_, sample_rate_hz_, frame_size_);
    asrc_.configure(num_channels_, bit_depth_, clock_sync_disabled, static_cast<uint32_t>(frame_size_) + 64u, 4u);
    reset();
}

void PlayoutBuffer::reset() {
    primed_        = false;
    write_pos_     = 0u;
    read_pos_      = 0u;
    fill_          = 0u;
    jitter_idx_    = 0u;
    jitter_cnt_    = 0u;
    jitter_seen_   = 0u;
    peak_us_q8_    = 0u;
    spike_age_smp_ = 4u * sample_rate_hz_ + 1u;
    peak_hold_smp_ = 0u;
    err_filt_q8_   = 0;
    underrun_debt_ = 0u;
    fast_relax_    = false;
    ref_delay_q32_ = static_cast<int64_t>(target_delay_) << 32;
    margin_q32_    = 0;
    std::memset(jitter_ring_, 0, sizeof(jitter_ring_));
    std::fill(ring_store_.begin(), ring_store_.end(), 0);
    pll_.reset();
    asrc_.reset();
    stats_ = PlayoutStats{};
    stats_.target_delay_samples = target_delay_;
    gap_        = false;
    gap_faded_  = false;
    gap_pushed_ = 0u;
    std::fill(last_out_.begin(), last_out_.end(), 0);
}

void PlayoutBuffer::enter_link_gap() {
    if (gap_ || !primed_) return;
    gap_        = true;
    gap_faded_  = false;
    gap_pushed_ = 0u;
    pll_.set_hold(true);
    ++stats_.link_gaps;
}

void PlayoutBuffer::recenter_after_gap(int32_t next_pull_media_phase_q8, uint32_t extra_samples) {
    if (!gap_) return;
    /* the level the next pull sees in the steady state: target + one frame, less the media phase (in samples) */
    const int64_t ph   = (static_cast<int64_t>(next_pull_media_phase_q8) + 128) >> 8;
    int64_t       want = static_cast<int64_t>(target_delay_) + frame_size_ + extra_samples - ph;
    /* v1.8.1: the sub-sample remainder of the integer recentre (|r| <= 0.5 smp) goes into the elastic margin, so the
       PI-PLL sees zero error at the first pull instead of a step of up to half a sample */
    const int64_t rem_q8 = (ph << 8) - static_cast<int64_t>(next_pull_media_phase_q8);
    want = std::clamp<int64_t>(want, static_cast<int64_t>(frame_size_) + 4, static_cast<int64_t>(ring_cap_) - frame_size_ - 8);
    const uint32_t w    = static_cast<uint32_t>(want);
    const uint32_t newn = std::min(gap_pushed_, fill_); /* audio pushed since the gap began */
    const uint32_t keep = std::min(newn, w);            /* newest samples kept */
    const uint32_t pad  = w - keep;                     /* silence before them */
    const uint32_t first_new = (write_pos_ + ring_cap_ - keep) % ring_cap_;
    stats_.last_recenter_delta_samples = static_cast<int64_t>(w) - static_cast<int64_t>(fill_);
    read_pos_ = (first_new + ring_cap_ - pad) % ring_cap_;
    for (uint16_t c = 0u; c < num_channels_; ++c) {
        int32_t *ch = ring_ + static_cast<size_t>(c) * ring_cap_;
        for (uint32_t k = 0u; k < pad; ++k) ch[(read_pos_ + k) % ring_cap_] = 0;
        const uint32_t fade = std::min<uint32_t>(16u, keep);
        for (uint32_t k = 0u; k < fade; ++k) {
            int32_t &v = ch[(first_new + k) % ring_cap_];
            v = static_cast<int32_t>((static_cast<int64_t>(v) * static_cast<int64_t>(k + 1u)) / 16); /* 16-sample fade-in */
        }
    }
    fill_          = w;
    underrun_debt_ = 0u;
    margin_q32_    = (static_cast<int64_t>(extra_samples) << 32) - (rem_q8 << 24); /* = level the next pull sees - target */
    ref_delay_q32_ = (static_cast<int64_t>(target_delay_) << 32) + margin_q32_;
    primed_        = true;
    asrc_.reset();  /* the resampler restarts on the padded silence: no pre-gap history, phase 0 */
    pll_.set_hold(false);
    gap_        = false;
    gap_pushed_ = 0u;
    ++stats_.gap_recenters;
    stats_.current_fill_samples = fill_;
}

void PlayoutBuffer::set_min_delay(uint32_t samples) {
    const uint32_t guard = (mode_ == ULAC_BUFFER_LOCKED) ? 0u : kAsrcTaps;
    min_delay_ = std::min(std::max<uint32_t>(samples, static_cast<uint32_t>(frame_size_) * 2u + guard), max_delay_);
}

void PlayoutBuffer::forget_peaks() {
    peak_us_q8_    = 0u;
    peak_hold_smp_ = 0u;
    spike_age_smp_ = 4u * sample_rate_hz_ + 1u;
}

void PlayoutBuffer::update_jitter_estimator(uint32_t jitter_us) {
    const uint32_t sr      = (sample_rate_hz_ > 0u) ? sample_rate_hz_ : 48000u;
    const uint32_t smp_ms  = sr / 1000u;
    const uint32_t spike_w = 4u * sr;
    /* The first 50 ms are start-up handshake, not network jitter */
    const bool handshake = jitter_seen_ < 50u * smp_ms;
    if (handshake) {
        jitter_seen_ += frame_size_;
        jitter_us = 0u;
    }
    jitter_ring_[jitter_idx_] = jitter_us;
    jitter_idx_ = (jitter_idx_ + 1u) % kJitterWinSize;
    if (jitter_cnt_ < kJitterWinSize) ++jitter_cnt_;

    /* Exact P99.5 over sliding window of 200 samples = 2nd largest value (O(N) pure integer) */
    uint32_t max1 = 0u;
    uint32_t max2 = 0u;
    for (uint32_t i = 0u; i < jitter_cnt_; ++i) {
        const uint32_t v = jitter_ring_[i];
        if (v >= max1) {
            max2 = max1;
            max1 = v;
        } else if (v > max2) {
            max2 = v;
        }
    }
    const uint32_t p995_us = (jitter_cnt_ >= 4u) ? max2 : max1;
    stats_.jitter_p995_us = p995_us;

    if (mode_ == ULAC_BUFFER_ADAPTIVE && !handshake) {
        /* Until primed the configured start level stands; the envelope already listens */
        /* Peak-hold envelope: instant attack, 4 s hold, then -0.8 ms/s (205 us/s per 256) */
        uint32_t peak_in = jitter_us;
        if (spike_age_smp_ <= spike_w) spike_age_smp_ += frame_size_;
        const uint32_t floor_us = static_cast<uint32_t>((static_cast<uint64_t>(min_delay_) * 1000000ULL) / sr);
        const uint32_t cap_us   = std::max(floor_us, p995_us + 4000u) + kSpikeUs - kPeakGuardUs;
        if (jitter_us > cap_us) {
            if (spike_age_smp_ > spike_w) peak_in = cap_us;
            spike_age_smp_ = 0u;
        }
        const uint64_t in_q8 = static_cast<uint64_t>(peak_in) << 8;
        if (in_q8 >= peak_us_q8_) {
            peak_us_q8_    = in_q8;
            peak_hold_smp_ = 4u * sr;
        } else if (peak_hold_smp_ > frame_size_) {
            peak_hold_smp_ -= frame_size_;
        } else {
            /* 800 us/s = 800 * 256 * frame / sr in Q8 per frame */
            const uint64_t fall = (800ULL * 256ULL * frame_size_) / sr;
            peak_hold_smp_ = 0u;
            peak_us_q8_    = (peak_us_q8_ > in_q8 + fall) ? peak_us_q8_ - fall : in_q8;
        }
        const uint64_t need_us   = std::max<uint64_t>(static_cast<uint64_t>(p995_us) + 4000ULL, (peak_us_q8_ >> 8) + kPeakGuardUs);
        const uint64_t delay_cap = (sr > 48000u) ? (static_cast<uint64_t>(kMaxDelaySamples) * (sr / 48000u)) : static_cast<uint64_t>(kMaxDelaySamples);
        const uint64_t need      = std::min<uint64_t>((need_us * smp_ms + 999ULL) / 1000ULL, delay_cap);
        if (primed_) target_delay_ = std::clamp(static_cast<uint32_t>(need), min_delay_, max_delay_);
    }
    stats_.target_delay_samples = target_delay_;
}

void PlayoutBuffer::push_frame(const int32_t *pcm_planar, uint32_t arrival_jitter_us, int32_t sub_sample_phase_q8) {
    if (pcm_planar == nullptr || num_channels_ == 0u) return;
    update_jitter_estimator(arrival_jitter_us);
    err_filt_q8_ = sub_sample_phase_q8;

    if (fill_ + frame_size_ > ring_cap_) {
        /* Overrun: drop oldest frame to keep latency bounded */
        const uint32_t drop = (fill_ + frame_size_) - ring_cap_;
        read_pos_ = (read_pos_ + drop) % ring_cap_;
        fill_    -= drop;
        ++stats_.overruns;
    }

    const uint32_t first_part = std::min<uint32_t>(frame_size_, ring_cap_ - write_pos_);
    const uint32_t sec_part   = frame_size_ - first_part;

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        const int32_t *src = pcm_planar + static_cast<size_t>(c) * frame_size_;
        int32_t       *dst = ring_ + static_cast<size_t>(c) * ring_cap_;
        std::memcpy(dst + write_pos_, src, first_part * sizeof(int32_t));
        if (sec_part > 0u) {
            std::memcpy(dst, src + first_part, sec_part * sizeof(int32_t));
        }
    }

    write_pos_ = (write_pos_ + frame_size_) % ring_cap_;
    fill_     += frame_size_;
    if (gap_) gap_pushed_ = std::min<uint32_t>(gap_pushed_ + frame_size_, ring_cap_);

    /* Late audio whose slot was already played as silence is skipped: latency stays constant */
    if (underrun_debt_ > 0u) {
        const uint32_t skip = std::min(underrun_debt_, fill_);
        read_pos_ = (read_pos_ + skip) % ring_cap_;
        fill_          -= skip;
        underrun_debt_ -= skip;
    }

    const int32_t eff_fill_q8 = (static_cast<int32_t>(fill_) << 8) + err_filt_q8_;
    const int32_t prime_thr_q8 =
        (static_cast<int32_t>(target_delay_ + frame_size_) << 8) -
        (static_cast<int32_t>(frame_size_) << 7);
    if (!primed_ && eff_fill_q8 >= prime_thr_q8 && fill_ >= frame_size_ + 8u) {
        primed_        = true;
        ref_delay_q32_ = static_cast<int64_t>(target_delay_) << 32;
    }
    stats_.current_fill_samples = static_cast<uint32_t>(
        std::max<int32_t>(0, static_cast<int32_t>(fill_) + ((err_filt_q8_ + 128) >> 8))
    );
}

void PlayoutBuffer::pull_frame(int32_t *pcm_planar_out) {
    if (pcm_planar_out == nullptr || num_channels_ == 0u) return;

    if (!primed_) {
        std::memset(pcm_planar_out, 0, static_cast<size_t>(num_channels_) * frame_size_ * sizeof(int32_t));
        return;
    }

    /*
     * Decoupled Elastic Slewing + Crystal Drift Observer (0 FP):
     *   - Elastic slew (`elastic_delta_q32`) moves `ref_delay_q32_` toward `target_delay_`
     *     at a bounded proportional velocity WITHOUT polluting the crystal integrator.
     *   - Crystal phase error (`fill_err_q8`) is measured against `ref_delay_q32_`,
     *     so elastic target jumps cancel out identically in the crystal PLL!
     */
    int64_t elastic_delta_q32 = 0;
    int32_t rail_ppm          = kMaxMusicalPpm;
    if (mode_ == ULAC_BUFFER_ADAPTIVE) {
        /*
         * Two-speed slew: 0.9 ms/s near the target, 1.65 ms/s when more than 25 % away from it
         * (until within 10 %). With the crystal correction on top the resampler never leaves
         * +/-1800 ppm (3.1 cents). More than 14 ms too deep (after a cold start): up to 2.35 ms/s,
         * rail 2400 ppm (4.1 cents), blended in over 2 ms.
         */
        const int64_t target_q32 = static_cast<int64_t>(target_delay_) << 32;
        const int64_t dist_q32   = (ref_delay_q32_ > target_q32) ? ref_delay_q32_ - target_q32 : target_q32 - ref_delay_q32_;
        if (dist_q32 > (target_q32 >> 2))          fast_relax_ = true;
        else if (dist_q32 <= target_q32 / 10)      fast_relax_ = false;
        const uint32_t smp_ms   = ((sample_rate_hz_ > 0u) ? sample_rate_hz_ : 48000u) / 1000u;
        int64_t        slew_ppm = fast_relax_ ? 1650LL : 900LL;
        const int64_t  deep     = ref_delay_q32_ - target_q32 - (static_cast<int64_t>(14u * smp_ms) << 32);
        if (deep > 0) {
            const int64_t two_ms = static_cast<int64_t>(2u * smp_ms);
            slew_ppm = 1650LL + std::min<int64_t>(700LL, ((deep >> 32) * 700LL) / (two_ms > 0 ? two_ms : 96LL));
            rail_ppm = static_cast<int32_t>(std::min<int64_t>(slew_ppm + 150LL, 2400LL));
        }
        const int64_t max_elastic_q32 = (slew_ppm * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL;
        const int64_t elastic_err_q8  = (ref_delay_q32_ >> 24) - (static_cast<int64_t>(target_delay_) << 8);
        elastic_delta_q32 = elastic_err_q8 * 1200LL;
        if (elastic_delta_q32 > max_elastic_q32)  elastic_delta_q32 = max_elastic_q32;
        if (elastic_delta_q32 < -max_elastic_q32) elastic_delta_q32 = -max_elastic_q32;
    } else {
        /* v1.8.1 LOCKED start margin: reference = target + margin left, given back on the elastic path */
        if (margin_q32_ != 0) {
            const int64_t max_q32 = (kStartMarginSlewPpm * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL;
            elastic_delta_q32 = std::clamp<int64_t>(margin_q32_ / frame_size_, -max_q32, max_q32); /* toward 0, no overshoot */
            if (elastic_delta_q32 == 0) margin_q32_ = 0;
        }
        ref_delay_q32_ = (static_cast<int64_t>(target_delay_) << 32) + margin_q32_;
    }

    const int32_t ref_before_pull_q8 =
        static_cast<int32_t>((ref_delay_q32_ >> 24) + (static_cast<int64_t>(frame_size_) << 8));
    const int32_t asrc_frac_q8 = static_cast<int32_t>((asrc_.phase_q32() & 0xFFFFFFFFULL) >> 24);
    const int32_t fill_err_q8  =
        ((static_cast<int32_t>(fill_) << 8) + err_filt_q8_ - asrc_frac_q8) - ref_before_pull_q8;
    const uint64_t step = pll_.update(fill_err_q8, elastic_delta_q32, rail_ppm);
    asrc_.set_step_q32(step);

    /* Ensure enough input samples are available for ASRC step_q32 */
    const uint32_t max_in_needed = frame_size_ + 4u;
    if (gap_ && fill_ < max_in_needed) {
        /* LINK_GAP: buffered audio exhausted -> 16-sample fade-out from the last played sample, then silence */
        std::memset(pcm_planar_out, 0, static_cast<size_t>(num_channels_) * frame_size_ * sizeof(int32_t));
        if (!gap_faded_) {
            const uint32_t fl = std::min<uint32_t>(16u, frame_size_);
            for (uint16_t c = 0u; c < num_channels_; ++c) {
                int32_t *o = pcm_planar_out + static_cast<size_t>(c) * frame_size_;
                for (uint32_t k = 0u; k < fl; ++k) {
                    o[k] = static_cast<int32_t>((static_cast<int64_t>(last_out_[c]) * static_cast<int64_t>(15u - k)) / 16);
                }
                last_out_[c] = 0;
            }
            gap_faded_ = true;
        }
        ++stats_.gap_mute_frames;
        stats_.current_fill_samples = fill_;
        stats_.current_ppm          = pll_.current_ppm();
        return;
    }
    if (fill_ < max_in_needed) {
        ++stats_.underruns;
        /*
         * LOCKED: hold the latency (skip the missed slot later). ADAPTIVE: let the delay grow by
         * one frame and move the PLL reference with it, so the slip is not read as drift.
         */
        const int64_t grown = (ref_delay_q32_ >> 32) + static_cast<int64_t>(frame_size_);
        if (mode_ == ULAC_BUFFER_ADAPTIVE && grown <= static_cast<int64_t>(max_delay_)) {
            ref_delay_q32_ += static_cast<int64_t>(frame_size_) << 32;
        } else {
            underrun_debt_ += frame_size_;
        }
        std::memset(pcm_planar_out, 0, static_cast<size_t>(num_channels_) * frame_size_ * sizeof(int32_t));
        stats_.current_fill_samples = static_cast<uint32_t>(
        std::max<int32_t>(0, static_cast<int32_t>(fill_) + ((err_filt_q8_ + 128) >> 8))
    );
        stats_.current_ppm          = pll_.current_ppm();
        return;
    }

    const uint32_t avail_in   = std::min<uint32_t>(fill_, max_in_needed);
    const uint32_t stride_in  = frame_size_ + 32u;
    const uint32_t first_part = std::min<uint32_t>(avail_in, ring_cap_ - read_pos_);
    const uint32_t sec_part   = avail_in - first_part;

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        const int32_t *src = ring_ + static_cast<size_t>(c) * ring_cap_;
        int32_t       *dst = scratch_in_.data() + static_cast<size_t>(c) * stride_in;
        std::memcpy(dst, src + read_pos_, first_part * sizeof(int32_t));
        if (sec_part > 0u) {
            std::memcpy(dst + first_part, src, sec_part * sizeof(int32_t));
        }
    }

    uint32_t produced = 0u;
    const uint32_t consumed = asrc_.process_planar(
        scratch_in_.data(), avail_in, stride_in,
        pcm_planar_out, frame_size_, frame_size_, &produced
    );

    read_pos_ = (read_pos_ + consumed) % ring_cap_;
    fill_    -= consumed;
    for (uint16_t c = 0u; c < num_channels_; ++c) last_out_[c] = pcm_planar_out[static_cast<size_t>(c) * frame_size_ + frame_size_ - 1u];
    if (mode_ == ULAC_BUFFER_ADAPTIVE && elastic_delta_q32 != 0) {
        ref_delay_q32_ -= elastic_delta_q32 * static_cast<int64_t>(frame_size_);
    } else if (elastic_delta_q32 != 0) {
        margin_q32_ -= elastic_delta_q32 * static_cast<int64_t>(frame_size_);
    }

    stats_.current_fill_samples = static_cast<uint32_t>(
        std::max<int32_t>(0, static_cast<int32_t>(fill_) + ((err_filt_q8_ + 128) >> 8))
    );
    stats_.target_delay_samples = target_delay_;
    stats_.current_ppm          = pll_.current_ppm();
}

} /* namespace ulac::sync */
