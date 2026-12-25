#include "ulac_pll.hpp"

namespace ulac::sync {

PiPll::PiPll()
    : mode_(ULAC_BUFFER_LOCKED),
      max_ppm_(250),
      max_delta_q32_(0),
      max_integ_q40_(0),
      kp_fast_per_q8_(0),
      ki_fast_per_q8_(0),
      kp_track_per_q8_(0),
      ki_track_per_q8_(0),
      tick_count_(0u),
      integrator_q40_(0),
      step_q32_(kUnitStepQ32) {
    configure(ULAC_BUFFER_LOCKED, 48000u, 48u);
}

void PiPll::configure(ulac_buffer_mode_t mode, uint32_t sample_rate_hz, uint16_t frame_size) {
    (void)sample_rate_hz;
    (void)frame_size;
    mode_          = mode;
    max_ppm_       = (mode == ULAC_BUFFER_LOCKED) ? 250 : 1200;
    max_delta_q32_ = (static_cast<int64_t>(max_ppm_) * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL;
    max_integ_q40_ = max_delta_q32_ << 8;

    /*
     * 2-Speed Gear-Shifting PI-PLL (1 kHz tick, N=48 samples/ms, K_plant = 48 / 2^32):
     *   - Fast Gear (0 .. 2500 ms): kp_fast_per_q8_ = 6400 (381 ppm per sample), ki = 5400.
     *     Locks +/-100 ppm in 1.16 s, but is only as good as its phase input: feed it a
     *     de-jittered phase (PlayoutBuffer::set_media_phase_q8), never raw packet arrival.
     *   - Tracking Gear (> 2500 ms, wn ~ 0.6 rad/s, zeta ~ 1.25):
     *       Kp = 135,000 Q32/sample  -> kp_track_per_q8_ = 527
     *       Ki = 32 Q32/(smp*ms)     -> ki_track_per_q8_ = 32 (zero deadband in Q40!)
     */
    if (mode == ULAC_BUFFER_LOCKED) {
        kp_fast_per_q8_  = 6400;
        ki_fast_per_q8_  = 5400;
        kp_track_per_q8_ = 527;
        ki_track_per_q8_ = 32;
    } else {
        kp_fast_per_q8_  = 6400;
        ki_fast_per_q8_  = 5400;
        kp_track_per_q8_ = 800;
        ki_track_per_q8_ = 64;
    }
    reset();
}

void PiPll::reset() {
    hold_           = false;
    tick_count_     = 0u;
    integrator_q40_ = 0;
    step_q32_       = kUnitStepQ32;
}

uint64_t PiPll::update(int32_t err_samples_q8, int64_t elastic_delta_q32, int32_t rail_ppm) {
    if (hold_) {
        int64_t held = integrator_q40_ >> 8;
        if (held > max_delta_q32_)  held = max_delta_q32_;
        if (held < -max_delta_q32_) held = -max_delta_q32_;
        step_q32_ = static_cast<uint64_t>(static_cast<int64_t>(kUnitStepQ32) + ff_q32_ + held);
        return step_q32_;
    }
    /* Smooth gear shift between 2500 ms and 3500 ms (pure integer) */
    int64_t kp = kp_track_per_q8_;
    int64_t ki = ki_track_per_q8_;
    if (tick_count_ < 2500u) {
        kp = kp_fast_per_q8_;
        ki = ki_fast_per_q8_;
    } else if (tick_count_ < 3500u) {
        const int64_t blend = static_cast<int64_t>(tick_count_ - 2500u); /* 0..999 */
        kp = kp_fast_per_q8_ + ((kp_track_per_q8_ - kp_fast_per_q8_) * blend) / 1000LL;
        ki = ki_fast_per_q8_ + ((ki_track_per_q8_ - ki_fast_per_q8_) * blend) / 1000LL;
    }
    if (tick_count_ < 1000000u) ++tick_count_;

    /* Zero-deadband Q40 integration: even err_samples_q8 == +/- 1 accumulates cleanly */
    const int64_t integ_before = integrator_q40_;
    integrator_q40_ += static_cast<int64_t>(err_samples_q8) * ki;
    if (integrator_q40_ > max_integ_q40_)  integrator_q40_ = max_integ_q40_;
    if (integrator_q40_ < -max_integ_q40_) integrator_q40_ = -max_integ_q40_;

    const int64_t integ_q32 = integrator_q40_ >> 8;
    const int64_t prop_q32  = static_cast<int64_t>(err_samples_q8) * kp;
    int64_t total_delta     = integ_q32 + prop_q32;

    /*
     * Anti-windup: while the actuator is saturated in the direction the error pushes, the
     * loop is slew-limited and the error says nothing about the crystal -> hold the integrator.
     */
    const int64_t crystal_delta = integ_q32 + prop_q32;
    if ((crystal_delta > max_delta_q32_ && err_samples_q8 > 0) ||
        (crystal_delta < -max_delta_q32_ && err_samples_q8 < 0)) {
        integrator_q40_ = integ_before;
    }

    /* The crystal correction keeps its own limit; elastic slew rides on top of it */
    if (total_delta > max_delta_q32_)  total_delta = max_delta_q32_;
    if (total_delta < -max_delta_q32_) total_delta = -max_delta_q32_;
    total_delta += elastic_delta_q32;
    const int64_t hard = (static_cast<int64_t>(rail_ppm) * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL;
    if ((total_delta > hard && err_samples_q8 > 0) || (total_delta < -hard && err_samples_q8 < 0)) {
        integrator_q40_ = integ_before; /* resampler rail: same anti-windup rule */
    }
    if (total_delta > hard)  total_delta = hard;
    if (total_delta < -hard) total_delta = -hard;

    step_q32_ = static_cast<uint64_t>(static_cast<int64_t>(kUnitStepQ32) + ff_q32_ + total_delta);
    return step_q32_;
}

} /* namespace ulac::sync */
