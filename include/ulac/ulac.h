#ifndef ULAC_ULAC_H
#define ULAC_ULAC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ULAC_VERSION_MAJOR     1u
#define ULAC_VERSION_MINOR     9u
#define ULAC_VERSION_PATCH     0u
#define ULAC_VERSION_STRING    "1.9.0-unified"

#define ULAC_MAX_CHANNELS      256u
#define ULAC_ACTIVE_MASK_BYTES 32u
#define ULAC_LPC_ORDER         6u
#define ULAC_LPC_MAX_ORDER     8u
#define ULAC_MAX_SHIFT         22u

typedef enum ulac_status {
    ULAC_OK                   = 0,
    ULAC_ERR_INVALID_ARG      = -1,
    ULAC_ERR_BUFFER_TOO_SMALL = -2,
    ULAC_ERR_CORRUPT_STREAM   = -3,
    ULAC_ERR_UNSUPPORTED      = -4
} ulac_status_t;

typedef enum ulac_noise_shaping {
    ULAC_NS_NONE         = 0,
    ULAC_NS_FIRST_ORDER  = 1,
    ULAC_NS_LPC_WEIGHTED = 2
} ulac_noise_shaping_t;

typedef enum ulac_qmode {
    ULAC_QMODE_FIXED_SHIFT = 0,
    ULAC_QMODE_PROFILE     = 1,
    ULAC_QMODE_TARGET_KBPS = 2
} ulac_qmode_t;

typedef enum ulac_profile {
    ULAC_PROFILE_L0 = 0, /* Studio Lossless: s_ch = 0, max_err = 0 */
    ULAC_PROFILE_L1 = 1, /* HD Near-Lossless: ~192-256 kbps/active ch */
    ULAC_PROFILE_L2 = 2, /* Perceptual Clean: ~96-128 kbps/active ch */
    ULAC_PROFILE_L3 = 3  /* Survival Link:    ~45-75 kbps/active ch */
} ulac_profile_t;

typedef enum ulac_buffer_mode {
    ULAC_BUFFER_LOCKED   = 0, /* Fixed target delay + PI-PLL +/-250 ppm quartz tracking */
    ULAC_BUFFER_ADAPTIVE = 1  /* P99.5 jitter tracker + PI-PLL/ASRC +/-1200 ppm */
} ulac_buffer_mode_t;

typedef enum ulac_quality_mode {
    ULAC_QUALITY_FIXED    = 0, /* Static profile & FEC rate */
    ULAC_QUALITY_ADAPTIVE = 1  /* AIMD controller with hysteresis driven by ChronoFeedback */
} ulac_quality_mode_t;

typedef struct ulac_config {
    uint16_t num_channels;       /* 1 .. 256 */
    uint16_t frame_size;         /* 24, 32, 48, 96, or 192 samples per channel (24 = 0.5 ms sub-ms IEM) */
    uint8_t  bit_depth;          /* 16 or 24 */
    uint8_t  tile_size;          /* 1 .. 16 (typical 8 or 16) */
    uint8_t  shift_s;            /* 0 .. 22 (used when qmode == ULAC_QMODE_FIXED_SHIFT) */
    uint8_t  noise_shaping;      /* ulac_noise_shaping_t */
    uint8_t  qmode;              /* ulac_qmode_t (0 = FIXED_SHIFT) */
    uint8_t  profile;            /* ulac_profile_t (when qmode == ULAC_QMODE_PROFILE) */
    uint16_t target_kbps_per_ch; /* kbps/active ch (when qmode == ULAC_QMODE_TARGET_KBPS) */
    uint8_t  num_threads;        /* 0 or 1 = single-threaded; 2..4 = lock-free tile pool */
} ulac_config_t;

typedef struct ulac_frame_info {
    uint16_t num_channels;
    uint16_t frame_size;
    uint8_t  bit_depth;
    uint8_t  tile_size;
    uint8_t  shift_s;
    uint8_t  noise_shaping;
    uint8_t  qmode;
    uint8_t  profile;
    uint16_t active_channels;
    uint8_t  active_mask[ULAC_ACTIVE_MASK_BYTES];
    size_t   encoded_bytes;
} ulac_frame_info_t;

size_t ulac_max_encoded_size(const ulac_config_t *cfg);

ulac_status_t ulac_encode_superframe(
    const ulac_config_t *cfg,
    const int32_t       *pcm_planar,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size,
    ulac_frame_info_t   *out_info /* optional, may be NULL */
);

ulac_status_t ulac_decode_superframe(
    const uint8_t     *in_buf,
    size_t             in_size,
    int32_t           *pcm_out,
    size_t             pcm_out_samples,
    ulac_frame_info_t *out_info /* optional, may be NULL */
);

ulac_status_t ulac_encode_tile_slice(
    const ulac_config_t *cfg,
    const int32_t       *pcm_tile_planar,
    uint8_t              tile_ch_count,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size
);

/*
 * v1.7 tile encoder with opt-in extensions (flags). ULAC_TILE_EXT_CONST_CH: a channel whose every sample
 * equals a non-zero x[0] is coded as one 24-bit value (no autocorrelation / LPC / rANS); the tile then
 * carries flag 0x02 and a 16-bit constant-channel mask. With flags = 0, or when no channel is constant,
 * the output is byte-identical to ulac_encode_tile_slice(). ulac_decode_tile_slice() reads both.
 */
#define ULAC_TILE_EXT_CONST_CH 0x01u
/*
 * v1.7.1 ULAC_TILE_EXT_WIDE32: a tile of up to 32 channels (one shared rANS4 table for all of them, 16 M/S
 * pairs). Flag 0x04 in byte 0, 32-bit active (and constant) masks, 2-byte M/S mask. Used by the Ethernet
 * container v3 only; 16-channel tiles without this flag are unchanged (canonical SHA-256 vectors).
 */
#define ULAC_TILE_EXT_WIDE32   0x02u

ulac_status_t ulac_encode_tile_slice_ex(
    const ulac_config_t *cfg,
    const int32_t       *pcm_tile_planar,
    uint8_t              tile_ch_count,
    uint32_t             ext_flags,
    uint8_t             *out_buf,
    size_t               out_capacity,
    size_t              *out_size
);

ulac_status_t ulac_decode_tile_slice(
    const uint8_t *in_buf,
    size_t         in_size,
    uint8_t        tile_ch_count,
    uint16_t       frame_size,
    uint8_t        bit_depth,
    int32_t       *pcm_tile_out
);

/* Exposed integer primitives for direct unit verification. */
void ulac_ms_forward(int32_t l, int32_t r, int32_t *m_out, int32_t *s_out);
void ulac_ms_inverse(int32_t m, int32_t s, int32_t *l_out, int32_t *r_out);
int16_t ulac_lar_to_rc_q15(uint8_t lar_idx);
uint8_t ulac_rc_q15_to_lar(int16_t rc_q15);

#ifdef __cplusplus
}
#endif

#endif /* ULAC_ULAC_H */
