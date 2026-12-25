#ifndef ULAC_AV_BRIDGE_H
#define ULAC_AV_BRIDGE_H

#include "ulac/ulac.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ULAC-256 / ChronoAudio C99 A/V Production Integration Bridge (v1.4)
 * Designed for direct drop-in integration into video receivers (OBS Studio / obs-lanvid,
 * multi-camera mobile production pipelines, NDI/WebRTC gateways).
 * Zero floating-point instructions inside the bridge core.
 */

typedef struct ulac_av_bridge ulac_av_bridge_t;

typedef struct ulac_video_frame_anchor {
    uint32_t video_stream_id;
    int64_t  frame_pts_ns;              /* Monotonic presentation timestamp of video frame */
    int64_t  render_pipeline_delay_ns;  /* Known decode + compositor latency in ns */
} ulac_video_frame_anchor_t;

typedef struct ulac_av_telemetry {
    /* Lip-sync alignment (microseconds, positive = audio ahead of video) */
    int32_t  av_lip_sync_offset_us;
    uint32_t target_audio_delay_samples;
    int64_t  ptp_clock_offset_ns;
    int64_t  ptp_min_rtt_ns;

    /* PI-PLL & Adaptive Quality state */
    int32_t  pll_crystal_drift_ppm;
    uint8_t  current_profile;           /* ULAC_PROFILE_L0..L3 */
    uint8_t  current_fec_pct;           /* 0..50 */
    uint8_t  ghost_enabled;             /* 0 or 1 */
    uint8_t  reserved;

    /* Per-tile loss bitmap (bit i = 1 if tile i was recovered via PLC/Ghost in last frame) */
    uint32_t tile_loss_mask;

    /* Per-channel fixed-point peak level in centi-dBFS (0 = 0.00 dBFS, -14400 = -144.00 dBFS) */
    int16_t  channel_peak_cdbfs[ULAC_MAX_CHANNELS];
} ulac_av_telemetry_t;

/* Lifecycle (caller-allocated or opaque heap-free state size query) */
size_t            ulac_av_bridge_state_size(void);
ulac_av_bridge_t *ulac_av_bridge_init(void *mem, size_t mem_bytes, uint32_t sample_rate_hz, uint16_t num_channels);

/* Feed PTP-Lite 4-timestamp sample (t1..t4 in ns) */
void ulac_av_bridge_feed_ptp(ulac_av_bridge_t *bridge, int64_t t1_ns, int64_t t2_ns, int64_t t3_ns, int64_t t4_ns);

/* Anchor an incoming video frame and compute updated audio alignment */
int32_t ulac_av_bridge_anchor_video(
    ulac_av_bridge_t                *bridge,
    const ulac_video_frame_anchor_t *video_anchor,
    int64_t                          audio_playout_pts_ns
);

/* Update per-channel fixed-point peak meters (planar 24-bit-in-int32_t) & transport state */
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
);

/* Snapshot complete A/V + 256-channel metering telemetry (lock-free copy) */
void ulac_av_bridge_get_telemetry(const ulac_av_bridge_t *bridge, ulac_av_telemetry_t *out_tel);

#ifdef __cplusplus
}
#endif

#endif /* ULAC_AV_BRIDGE_H */
