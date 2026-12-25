#ifndef ULAC_SYNC_PLL_HPP
#define ULAC_SYNC_PLL_HPP

#include "ulac/ulac.h"
#include "ulac_asrc.hpp"

#include <cstdint>

namespace ulac::sync {

/*
 * Zero-Deadband 2-Speed Gear-Shifting Integer PI-PLL (0 FP instructions):
 *   - Integrator stored directly in Q40 (Q32 << 8) with zero truncation deadband
 *   - Fast Acquisition Gear (first 2.5 s): wide bandwidth locks +/-100 ppm in < 2.5 s
 *   - Narrowband Tracking Gear (after 2.5 s): overdamped (zeta >= 1.1), < 0.1 ppm error
 */
class PiPll {
public:
    PiPll();

    void configure(ulac_buffer_mode_t mode, uint32_t sample_rate_hz = 48000u, uint16_t frame_size = 48u);
    void reset();

    /*
     * Updates PI-PLL with signed crystal phase error in Q8 samples.
     * Optional `elastic_delta_q32` adds a decoupled elastic buffer slewing velocity
     * directly to the output ASRC step without polluting the crystal integrator.
     * Returns Q32.32 ASRC step_q32.
     */
    /* Feed-forward for a DAC whose measured clock is far off nominal (HDMI): positive = DAC runs fast.
       It restores the original pitch, so the musical slew limit does not apply to it. */
    void set_dac_ppm(int32_t ppm) { ppm = ppm > 5000 ? 5000 : (ppm < -5000 ? -5000 : ppm); ff_q32_ = -(static_cast<int64_t>(ppm) * static_cast<int64_t>(kUnitStepQ32)) / 1000000LL; }

    uint64_t update(int32_t err_samples_q8, int64_t elastic_delta_q32 = 0, int32_t rail_ppm = kMaxMusicalPpm);

    /*
     * v1.8.0 LINK_GAP hold: while held, update() neither integrates nor applies the proportional term; the step
     * stays at the crystal estimate (integrator + DAC feed-forward), so a blackout of the network cannot drag the
     * learned crystal offset. The gear-shift clock does not advance either.
     */
    void set_hold(bool hold) { hold_ = hold; }
    bool held() const { return hold_; }

    uint64_t step_q32() const { return step_q32_; }
    int32_t  current_ppm() const { return step_q32_to_ppm(step_q32_); }
    int64_t  integrator_q32() const { return integrator_q40_ >> 8; }
    int32_t  integrator_ppm() const {
        return static_cast<int32_t>(((integrator_q40_ >> 8) * 1000000LL) / static_cast<int64_t>(kUnitStepQ32));
    }

private:
    ulac_buffer_mode_t mode_;
    int32_t            max_ppm_;
    int64_t            max_delta_q32_;
    int64_t            max_integ_q40_;
    int64_t            kp_fast_per_q8_;
    int64_t            ki_fast_per_q8_;
    int64_t            kp_track_per_q8_;
    int64_t            ki_track_per_q8_;
    uint32_t           tick_count_;
    int64_t            integrator_q40_; /* Q32 << 8 for zero deadband */
    uint64_t           step_q32_;
    int64_t  ff_q32_ = 0; /* measured DAC clock offset, outside every limit below */
    bool     hold_ = false;
};

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_PLL_HPP */
