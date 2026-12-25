#include "ulac/ulac_av_bridge.h"
#include "ulac_avsync.hpp"

#include <cstring>
#include <new>

struct ulac_av_bridge {
    ulac::sync::ChronoAvSync avsync;
    uint32_t                 sample_rate_hz;
    uint16_t                 num_channels;
    uint16_t                 reserved;
    ulac_av_telemetry_t      tel;
};

namespace {

inline uint32_t clz_u32(uint32_t v) {
    if (v == 0u) return 32u;
    uint32_t n = 0u;
    if ((v & 0xFFFF0000u) == 0u) { n += 16u; v <<= 16u; }
    if ((v & 0xFF000000u) == 0u) { n += 8u;  v <<= 8u;  }
    if ((v & 0xF0000000u) == 0u) { n += 4u;  v <<= 4u;  }
    if ((v & 0xC0000000u) == 0u) { n += 2u;  v <<= 2u;  }
    if ((v & 0x80000000u) == 0u) { n += 1u; }
    return n;
}

/*
 * Pure-integer fixed-point peak to centi-dBFS (0 = 0.00 dBFS, -14400 = -144.00 dBFS)
 * for 24-bit full scale (8388607 = 2^23 - 1), 0 FP instructions:
 *   20 * log10(peak / 2^23) ~= 6.0206 * (log2(peak) - 23) dB -> 602 * (log2_q4 - 368) / 16 cdB
 */
inline int16_t peak24_to_cdbfs(uint32_t peak) {
    if (peak == 0u) return -14400;
    if (peak >= 8388607u) return 0;
    const uint32_t msb  = 31u - clz_u32(peak);
    const uint32_t frac = (msb >= 4u)
                              ? ((peak >> (msb - 4u)) & 0x0Fu)
                              : ((peak << (4u - msb)) & 0x0Fu);
    const int32_t log2_q4 = static_cast<int32_t>((msb << 4) + frac);
    const int32_t diff_q4 = log2_q4 - (23 * 16); /* negative */
    int32_t cdbfs = (diff_q4 * 602) / 16;
    if (cdbfs < -14400) cdbfs = -14400;
    if (cdbfs > 0) cdbfs = 0;
    return static_cast<int16_t>(cdbfs);
}

} /* namespace */

extern "C" {

size_t ulac_av_bridge_state_size(void) {
    return sizeof(ulac_av_bridge_t);
}

ulac_av_bridge_t *ulac_av_bridge_init(void *mem, size_t mem_bytes, uint32_t sample_rate_hz, uint16_t num_channels) {
    if (mem == nullptr || mem_bytes < sizeof(ulac_av_bridge_t)) return nullptr;
    auto *b = ::new (mem) ulac_av_bridge_t();
    std::memset(&b->tel, 0, sizeof(b->tel));
    b->sample_rate_hz = (sample_rate_hz > 0u) ? sample_rate_hz : 48000u;
    b->num_channels   = (num_channels > ULAC_MAX_CHANNELS) ? ULAC_MAX_CHANNELS : num_channels;
    b->avsync.configure(1u, b->sample_rate_hz);
    b->avsync.reset();
    for (uint16_t c = 0u; c < ULAC_MAX_CHANNELS; ++c) {
        b->tel.channel_peak_cdbfs[c] = -14400;
    }
    return b;
}

void ulac_av_bridge_feed_ptp(ulac_av_bridge_t *bridge, int64_t t1_ns, int64_t t2_ns, int64_t t3_ns, int64_t t4_ns) {
    if (bridge == nullptr) return;
    bridge->avsync.update_ptp_exchange(t1_ns, t2_ns, t3_ns, t4_ns);
    bridge->tel.ptp_clock_offset_ns = bridge->avsync.clock_offset_ns();
    bridge->tel.ptp_min_rtt_ns      = bridge->avsync.min_rtt_ns();
}

int32_t ulac_av_bridge_anchor_video(
    ulac_av_bridge_t                *bridge,
    const ulac_video_frame_anchor_t *video_anchor,
    int64_t                          audio_playout_pts_ns
) {
    if (bridge == nullptr || video_anchor == nullptr) return 0;
    const int64_t video_present_ns = video_anchor->frame_pts_ns + video_anchor->render_pipeline_delay_ns;
    const int64_t lip_sync_ns      = video_present_ns - audio_playout_pts_ns;
    bridge->tel.av_lip_sync_offset_us = static_cast<int32_t>(lip_sync_ns / 1000LL);

    bridge->avsync.set_video_render_latency_ns(video_anchor->render_pipeline_delay_ns, 0LL);
    bridge->tel.target_audio_delay_samples = bridge->avsync.av_delay_samples();
    return bridge->tel.av_lip_sync_offset_us;
}

void ulac_av_bridge_update_audio_frame(
    ulac_av_bridge_t *bridge,
    const int32_t    *pcm_planar,
    uint16_t          num_channels,
    uint16_t          frame_size,
    uint32_t          tile_loss_mask,
    int32_t           pll_crystal_drift_ppm,
    uint8_t           profile,
    uint8_t           fec_pct,
    uint8_t           ghost_enabled
) {
    if (bridge == nullptr) return;
    bridge->tel.tile_loss_mask        = tile_loss_mask;
    bridge->tel.pll_crystal_drift_ppm = pll_crystal_drift_ppm;
    bridge->tel.current_profile       = profile;
    bridge->tel.current_fec_pct       = fec_pct;
    bridge->tel.ghost_enabled         = ghost_enabled;

    if (pcm_planar != nullptr && frame_size > 0u) {
        const uint16_t ch = (num_channels > ULAC_MAX_CHANNELS) ? ULAC_MAX_CHANNELS : num_channels;
        for (uint16_t c = 0u; c < ch; ++c) {
            const int32_t *src = pcm_planar + static_cast<size_t>(c) * frame_size;
            uint32_t peak = 0u;
            for (uint16_t i = 0u; i < frame_size; ++i) {
                const int32_t s = src[i];
                const uint32_t a = static_cast<uint32_t>((s < 0) ? -static_cast<int64_t>(s) : static_cast<int64_t>(s));
                if (a > peak) peak = a;
            }
            bridge->tel.channel_peak_cdbfs[c] = peak24_to_cdbfs(peak);
        }
    }
}

void ulac_av_bridge_get_telemetry(const ulac_av_bridge_t *bridge, ulac_av_telemetry_t *out_tel) {
    if (bridge == nullptr || out_tel == nullptr) return;
    std::memcpy(out_tel, &bridge->tel, sizeof(ulac_av_telemetry_t));
}

} /* extern "C" */
