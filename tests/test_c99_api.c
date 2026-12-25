#include "ulac/ulac.h"
#include "ulac/ulac_av_bridge.h"
#include "ulac/ulac_midi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    ulac_config_t cfg;
    ulac_midi_frame_header_t mhdr;
    ulac_midi_event_wire_t mevw;
    ulac_midi_event_t mev;
    memset(&mhdr, 0, sizeof(mhdr));
    memset(&mevw, 0, sizeof(mevw));
    memset(&mev, 0, sizeof(mev));
    if (ULAC_MIDI_DEFAULT_PORT != 50215u || sizeof(mevw.status) != 1u) {
        fprintf(stderr, "C99 ulac_midi.h check failed\n");
        return 1;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.num_channels  = 2u;
    cfg.frame_size    = 48u;
    cfg.bit_depth     = 24u;
    cfg.tile_size     = 16u;
    cfg.shift_s       = 0u;
    cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;

    int32_t pcm_in[2 * 48];
    int32_t pcm_out[2 * 48];
    uint8_t bitbuf[1024];
    size_t  out_sz = 0u;
    ulac_frame_info_t info;
    size_t i;

    for (i = 0u; i < 48u; ++i) {
        pcm_in[i]      = (int32_t)(i * 10000 - 240000);
        pcm_in[48 + i] = (int32_t)(i * 10000 - 235000);
    }

    if (ulac_encode_superframe(&cfg, pcm_in, bitbuf, sizeof(bitbuf), &out_sz, &info) != ULAC_OK) {
        fprintf(stderr, "C99 encode failed\n");
        return 1;
    }

    if (ulac_decode_superframe(bitbuf, out_sz, pcm_out, 2u * 48u, &info) != ULAC_OK) {
        fprintf(stderr, "C99 decode failed\n");
        return 1;
    }

    for (i = 0u; i < 2u * 48u; ++i) {
        if (pcm_in[i] != pcm_out[i]) {
            fprintf(stderr, "C99 mismatch at %zu: %d != %d\n", i, pcm_in[i], pcm_out[i]);
            return 1;
        }
    }

    /* Verify C99 A/V Production Integration Bridge (v1.4, 0 FP) */
    {
        uint8_t bridge_mem[4096];
        ulac_av_bridge_t *br = ulac_av_bridge_init(bridge_mem, sizeof(bridge_mem), 48000u, 2u);
        ulac_video_frame_anchor_t va;
        ulac_av_telemetry_t tel;
        if (!br || ulac_av_bridge_state_size() > sizeof(bridge_mem)) {
            fprintf(stderr, "C99 av_bridge init failed\n");
            return 1;
        }
        ulac_av_bridge_feed_ptp(br, 1000000LL, 1000400LL, 1000450LL, 1000900LL);
        va.video_stream_id = 1u;
        va.frame_pts_ns = 1000000000LL;
        va.render_pipeline_delay_ns = 33333000LL;
        (void)ulac_av_bridge_anchor_video(br, &va, 1033333000LL);
        ulac_av_bridge_update_audio_frame(br, pcm_out, 2u, 48u, 0u, 50, ULAC_PROFILE_L0, 0u, 0u);
        ulac_av_bridge_get_telemetry(br, &tel);
        if (tel.av_lip_sync_offset_us != 0 || tel.pll_crystal_drift_ppm != 50) {
            fprintf(stderr, "C99 av_bridge telemetry mismatch\n");
            return 1;
        }
    }

    printf("C99 API + AV-Bridge test PASSED (encoded %zu bytes).\n", out_sz);
    return 0;
}
