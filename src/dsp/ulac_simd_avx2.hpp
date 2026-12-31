#pragma once

#include <cstddef>
#include <cstdint>

namespace ulac {
namespace simd {

/* Pure-integer AVX2 kernels isolated in ulac_simd_avx2.cpp (compiled with /arch:AVX2 / -mavx2).
 * Always call strictly behind ulac::simd::cpu_has_avx2(). */

int64_t lpc_dot_i32_to_i64_avx2(const int32_t *a, const int32_t *b, uint32_t len) noexcept;
void    lpc_autocorr9_avx2(const int32_t *x, uint32_t n, int64_t r[9]) noexcept;

void codec_transpose8x8_i32_avx2(const int32_t *src, size_t sstride, int32_t *dst, size_t dstride) noexcept;
void codec_fixed_vertical8_rec_g1_avx2(
    int32_t *const row[8], int32_t *rt0,
    const int32_t c1[8], const int32_t c2[8], const int32_t c3[8],
    const int64_t lo[8], const int64_t hi[8], uint32_t i0, uint32_t n) noexcept;
void codec_fixed_vertical8_rec_g2_avx2(
    int32_t *const row[16], int32_t *rt0, int32_t *rt1,
    const int32_t c1[2][8], const int32_t c2[2][8], const int32_t c3[2][8],
    const int64_t lo[2][8], const int64_t hi[2][8], uint32_t i0, uint32_t n) noexcept;

void    asrc_transpose8_avx2(const int32_t *const rows[8], uint32_t n, int32_t *out) noexcept;
void    asrc_untranspose8_avx2(const int32_t *in, uint32_t n, int32_t *const rows[8]) noexcept;
int32_t asrc_convolve32_avx2(const int32_t *x32, const int32_t *h0, const int32_t *h1, int32_t alpha_q15) noexcept;
void    asrc_process_batch8_avx2(
    const int32_t *v, int32_t *vo, uint32_t produced,
    const uint32_t *o_ip, const uint16_t *o_sub, const int32_t *o_alpha,
    const int32_t (*sinc_q24)[32], uint32_t taps, int32_t pcm_min, int32_t pcm_max) noexcept;

void fec_xor_region_avx2(uint8_t *dst, const uint8_t *src, size_t len) noexcept;
void fec_gf256_mul_add_avx2(uint8_t *dst, const uint8_t *src, const uint8_t tbl_lo[16], const uint8_t tbl_hi[16], size_t len) noexcept;
void fec_gf256_mul_set_avx2(uint8_t *dst, const uint8_t *src, const uint8_t tbl_lo[16], const uint8_t tbl_hi[16], size_t len) noexcept;

} /* namespace simd */
} /* namespace ulac */
