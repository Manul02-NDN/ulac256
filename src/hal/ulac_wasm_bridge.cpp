/*
 * Standalone WebAssembly SIMD128 Bridge for ChromeOS / WebAudio AudioWorklet.
 * Compiles with upstream LLVM clang++ --target=wasm32-unknown-unknown -msimd128 -O3 -nostdlib
 * (zero libc, zero external runtime dependencies!).
 */
#include "ulac/ulac.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__wasm__)
extern "C" {

/* Minimal freestanding memcpy/memset for -nostdlib wasm32 */
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = static_cast<uint8_t *>(dst);
    const uint8_t *s = static_cast<const uint8_t *>(src);
    for (size_t i = 0u; i < n; ++i) d[i] = s[i];
    return dst;
}

void *memset(void *dst, int v, size_t n) {
    uint8_t *d = static_cast<uint8_t *>(dst);
    for (size_t i = 0u; i < n; ++i) d[i] = static_cast<uint8_t>(v);
    return dst;
}

/* Static linear-memory scratch buffers for zero-GC AudioWorklet operation */
static int32_t g_pcm_buf[32 * 192];
static uint8_t g_bit_buf[32768];

__attribute__((export_name("ulac_wasm_pcm_ptr")))
int32_t *ulac_wasm_pcm_ptr(void) {
    return g_pcm_buf;
}

__attribute__((export_name("ulac_wasm_bit_ptr")))
uint8_t *ulac_wasm_bit_ptr(void) {
    return g_bit_buf;
}

__attribute__((export_name("ulac_wasm_encode_frame")))
uint32_t ulac_wasm_encode_frame(uint32_t channels, uint32_t frame_size, uint32_t profile) {
    ulac_config_t cfg{};
    cfg.num_channels  = static_cast<uint16_t>(channels);
    cfg.frame_size    = static_cast<uint16_t>(frame_size);
    cfg.bit_depth     = 24u;
    cfg.tile_size     = 16u;
    cfg.qmode         = ULAC_QMODE_PROFILE;
    cfg.profile       = static_cast<uint8_t>(profile);
    cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;
    cfg.num_threads   = 1u;

    size_t out_sz = 0u;
    const ulac_status_t st = ulac_encode_superframe(
        &cfg, g_pcm_buf, g_bit_buf, sizeof(g_bit_buf), &out_sz, nullptr
    );
    return (st == ULAC_OK) ? static_cast<uint32_t>(out_sz) : 0u;
}

__attribute__((export_name("ulac_wasm_decode_frame")))
uint32_t ulac_wasm_decode_frame(uint32_t in_bytes, uint32_t max_samples) {
    const ulac_status_t st = ulac_decode_superframe(
        g_bit_buf, in_bytes, g_pcm_buf, max_samples, nullptr
    );
    return (st == ULAC_OK) ? 1u : 0u;
}

} /* extern "C" */
#endif
