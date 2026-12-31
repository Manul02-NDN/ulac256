#include "ulac_simd_avx2.hpp"

#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>

namespace ulac {
namespace simd {

/* ==================== LPC ==================== */

int64_t lpc_dot_i32_to_i64_avx2(const int32_t *a, const int32_t *b, uint32_t len) noexcept {
    int64_t sum = 0;
    uint32_t i = 0u;
    __m256i acc = _mm256_setzero_si256();
    for (; i + 8u <= len; i += 8u) {
        const __m256i va     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i vb     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        const __m256i va_odd = _mm256_srli_epi64(va, 32);
        const __m256i vb_odd = _mm256_srli_epi64(vb, 32);
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(va, vb));
        acc = _mm256_add_epi64(acc, _mm256_mul_epi32(va_odd, vb_odd));
    }
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), acc);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < len; ++i) {
        sum += static_cast<int64_t>(a[i]) * static_cast<int64_t>(b[i]);
    }
    return sum;
}

void lpc_autocorr9_avx2(const int32_t *x, uint32_t n, int64_t r[9]) noexcept {
    constexpr uint32_t kAcMaxN = 512u;
    alignas(32) int32_t xp[kAcMaxN + 24u];
    std::memcpy(xp, x, n * sizeof(int32_t));
    std::memset(xp + n, 0, 24u * sizeof(int32_t));
    __m256i acc[9];
    for (int k = 0; k < 9; ++k) acc[k] = _mm256_setzero_si256();
    for (uint32_t i = 0u; i < n; i += 8u) {
        const __m256i b  = _mm256_load_si256(reinterpret_cast<const __m256i *>(xp + i));
        const __m256i bo = _mm256_srli_epi64(b, 32);
        for (int k = 0; k < 9; ++k) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xp + i + k));
            acc[k] = _mm256_add_epi64(acc[k], _mm256_add_epi64(_mm256_mul_epi32(a, b), _mm256_mul_epi32(_mm256_srli_epi64(a, 32), bo)));
        }
    }
    for (int k = 0; k < 9; ++k) {
        alignas(32) int64_t t[4];
        _mm256_store_si256(reinterpret_cast<__m256i *>(t), acc[k]);
        r[k] = t[0] + t[1] + t[2] + t[3];
    }
}

/* ==================== Codec ==================== */

void codec_transpose8x8_i32_avx2(const int32_t *src, size_t sstride, int32_t *dst, size_t dstride) noexcept {
    __m256i r[8];
    for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + k * sstride));
    const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
    const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
    const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
    const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
    const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
    const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
    const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
    const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 0u * dstride), _mm256_permute2x128_si256(b0, b4, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 1u * dstride), _mm256_permute2x128_si256(b1, b5, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 2u * dstride), _mm256_permute2x128_si256(b2, b6, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 3u * dstride), _mm256_permute2x128_si256(b3, b7, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 4u * dstride), _mm256_permute2x128_si256(b0, b4, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 5u * dstride), _mm256_permute2x128_si256(b1, b5, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 6u * dstride), _mm256_permute2x128_si256(b2, b6, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 7u * dstride), _mm256_permute2x128_si256(b3, b7, 0x31));
}

template <uint32_t G>
static void codec_fixed_vertical8_rec_impl(
    int32_t *const *row, int32_t *rt[G],
    const int32_t (*c1)[8], const int32_t (*c2)[8], const int32_t (*c3)[8],
    const int64_t (*lo)[8], const int64_t (*hi)[8], uint32_t i0, uint32_t n) noexcept {
    __m256i x1[G], x2[G], x3[G], x1o[G], x2o[G], x3o[G], C1[G], C2[G], C3[G], C1o[G], C2o[G], C3o[G], LOe[G], LOo[G], HIe[G], HIo[G];
    for (uint32_t g = 0u; g < G; ++g) {
        int32_t *const *rw = row + g * 8u;
        x1[g] = _mm256_setr_epi32(rw[0][2], rw[1][2], rw[2][2], rw[3][2], rw[4][2], rw[5][2], rw[6][2], rw[7][2]);
        x2[g] = _mm256_setr_epi32(rw[0][1], rw[1][1], rw[2][1], rw[3][1], rw[4][1], rw[5][1], rw[6][1], rw[7][1]);
        x3[g] = _mm256_setr_epi32(rw[0][0], rw[1][0], rw[2][0], rw[3][0], rw[4][0], rw[5][0], rw[6][0], rw[7][0]);
        x1o[g] = _mm256_srli_epi64(x1[g], 32); x2o[g] = _mm256_srli_epi64(x2[g], 32); x3o[g] = _mm256_srli_epi64(x3[g], 32);
        C1[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c1[g])); C1o[g] = _mm256_srli_epi64(C1[g], 32);
        C2[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c2[g])); C2o[g] = _mm256_srli_epi64(C2[g], 32);
        C3[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c3[g])); C3o[g] = _mm256_srli_epi64(C3[g], 32);
        LOe[g] = _mm256_setr_epi64x(lo[g][0], lo[g][2], lo[g][4], lo[g][6]); LOo[g] = _mm256_setr_epi64x(lo[g][1], lo[g][3], lo[g][5], lo[g][7]);
        HIe[g] = _mm256_setr_epi64x(hi[g][0], hi[g][2], hi[g][4], hi[g][6]); HIo[g] = _mm256_setr_epi64x(hi[g][1], hi[g][3], hi[g][5], hi[g][7]);
    }
    for (uint32_t t = i0; t < n; ++t) {
        for (uint32_t g = 0u; g < G; ++g) {
            __m256i pe = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epi32(x3[g], C3[g]), _mm256_mul_epi32(x2[g], C2[g])), _mm256_mul_epi32(x1[g], C1[g]));
            __m256i po = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epi32(x3o[g], C3o[g]), _mm256_mul_epi32(x2o[g], C2o[g])), _mm256_mul_epi32(x1o[g], C1o[g]));
            pe = _mm256_blendv_epi8(pe, HIe[g], _mm256_cmpgt_epi64(pe, HIe[g]));
            pe = _mm256_blendv_epi8(pe, LOe[g], _mm256_cmpgt_epi64(LOe[g], pe));
            po = _mm256_blendv_epi8(po, HIo[g], _mm256_cmpgt_epi64(po, HIo[g]));
            po = _mm256_blendv_epi8(po, LOo[g], _mm256_cmpgt_epi64(LOo[g], po));
            __m256i *rp = reinterpret_cast<__m256i *>(rt[g] + static_cast<size_t>(t) * 8u);
            const __m256i x = _mm256_add_epi32(_mm256_blend_epi32(pe, _mm256_slli_epi64(po, 32), 0xAA), _mm256_loadu_si256(rp));
            _mm256_storeu_si256(rp, x);
            x3[g] = x2[g]; x2[g] = x1[g]; x1[g] = x;
            x3o[g] = x2o[g]; x2o[g] = x1o[g]; x1o[g] = _mm256_srli_epi64(x, 32);
        }
    }
}

void codec_fixed_vertical8_rec_g1_avx2(
    int32_t *const row[8], int32_t *rt0,
    const int32_t c1[8], const int32_t c2[8], const int32_t c3[8],
    const int64_t lo[8], const int64_t hi[8], uint32_t i0, uint32_t n) noexcept {
    int32_t *rt[1] = {rt0};
    codec_fixed_vertical8_rec_impl<1u>(row, rt,
        reinterpret_cast<const int32_t (*)[8]>(c1),
        reinterpret_cast<const int32_t (*)[8]>(c2),
        reinterpret_cast<const int32_t (*)[8]>(c3),
        reinterpret_cast<const int64_t (*)[8]>(lo),
        reinterpret_cast<const int64_t (*)[8]>(hi), i0, n);
}

void codec_fixed_vertical8_rec_g2_avx2(
    int32_t *const row[16], int32_t *rt0, int32_t *rt1,
    const int32_t c1[2][8], const int32_t c2[2][8], const int32_t c3[2][8],
    const int64_t lo[2][8], const int64_t hi[2][8], uint32_t i0, uint32_t n) noexcept {
    int32_t *rt[2] = {rt0, rt1};
    codec_fixed_vertical8_rec_impl<2u>(row, rt, c1, c2, c3, lo, hi, i0, n);
}

/* ==================== ASRC ==================== */

void asrc_transpose8_avx2(const int32_t *const rows[8], uint32_t n, int32_t *out) noexcept {
    uint32_t t = 0u;
    for (; t + 8u <= n; t += 8u) {
        __m256i r[8];
        for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rows[k] + t));
        const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
        const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
        const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
        const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
        const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
        const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
        int32_t *d = out + static_cast<size_t>(t) * 8u;
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d +  0), _mm256_permute2x128_si256(b0, b4, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d +  8), _mm256_permute2x128_si256(b1, b5, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 16), _mm256_permute2x128_si256(b2, b6, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 24), _mm256_permute2x128_si256(b3, b7, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 32), _mm256_permute2x128_si256(b0, b4, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 40), _mm256_permute2x128_si256(b1, b5, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 48), _mm256_permute2x128_si256(b2, b6, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 56), _mm256_permute2x128_si256(b3, b7, 0x31));
    }
    for (; t < n; ++t) for (uint32_t k = 0u; k < 8u; ++k) out[static_cast<size_t>(t) * 8u + k] = rows[k][t];
}

void asrc_untranspose8_avx2(const int32_t *in, uint32_t n, int32_t *const rows[8]) noexcept {
    uint32_t t = 0u;
    for (; t + 8u <= n; t += 8u) {
        __m256i r[8];
        for (uint32_t k = 0u; k < 8u; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + (static_cast<size_t>(t) + k) * 8u));
        const __m256i a0 = _mm256_unpacklo_epi32(r[0], r[1]), a1 = _mm256_unpackhi_epi32(r[0], r[1]);
        const __m256i a2 = _mm256_unpacklo_epi32(r[2], r[3]), a3 = _mm256_unpackhi_epi32(r[2], r[3]);
        const __m256i a4 = _mm256_unpacklo_epi32(r[4], r[5]), a5 = _mm256_unpackhi_epi32(r[4], r[5]);
        const __m256i a6 = _mm256_unpacklo_epi32(r[6], r[7]), a7 = _mm256_unpackhi_epi32(r[6], r[7]);
        const __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
        const __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
        const __m256i b4 = _mm256_unpacklo_epi64(a4, a6), b5 = _mm256_unpackhi_epi64(a4, a6);
        const __m256i b6 = _mm256_unpacklo_epi64(a5, a7), b7 = _mm256_unpackhi_epi64(a5, a7);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[0] + t), _mm256_permute2x128_si256(b0, b4, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[1] + t), _mm256_permute2x128_si256(b1, b5, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[2] + t), _mm256_permute2x128_si256(b2, b6, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[3] + t), _mm256_permute2x128_si256(b3, b7, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[4] + t), _mm256_permute2x128_si256(b0, b4, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[5] + t), _mm256_permute2x128_si256(b1, b5, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[6] + t), _mm256_permute2x128_si256(b2, b6, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(rows[7] + t), _mm256_permute2x128_si256(b3, b7, 0x31));
    }
    for (; t < n; ++t) for (uint32_t k = 0u; k < 8u; ++k) rows[k][t] = in[static_cast<size_t>(t) * 8u + k];
}

int32_t asrc_convolve32_avx2(const int32_t *x32, const int32_t *h0, const int32_t *h1, int32_t alpha_q15) noexcept {
    __m256i sum0 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    for (uint32_t t = 0u; t < 32u; t += 8u) {
        const __m256i vx      = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x32 + t));
        const __m256i vh0     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(h0 + t));
        const __m256i vh1     = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(h1 + t));
        const __m256i vx_odd  = _mm256_srli_epi64(vx, 32);
        const __m256i vh0_odd = _mm256_srli_epi64(vh0, 32);
        const __m256i vh1_odd = _mm256_srli_epi64(vh1, 32);

        sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(vx, vh0));
        sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(vx_odd, vh0_odd));
        sum1 = _mm256_add_epi64(sum1, _mm256_mul_epi32(vx, vh1));
        sum1 = _mm256_add_epi64(sum1, _mm256_mul_epi32(vx_odd, vh1_odd));
    }
    alignas(32) int64_t tmp0[4];
    alignas(32) int64_t tmp1[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp0), sum0);
    _mm256_store_si256(reinterpret_cast<__m256i *>(tmp1), sum1);
    const int64_t acc0 = tmp0[0] + tmp0[1] + tmp0[2] + tmp0[3];
    const int64_t acc1 = tmp1[0] + tmp1[1] + tmp1[2] + tmp1[3];
    const int64_t y0 = (acc0 + (1LL << 23)) >> 24;
    const int64_t y1 = (acc1 + (1LL << 23)) >> 24;
    return static_cast<int32_t>(y0 + (((y1 - y0) * static_cast<int64_t>(alpha_q15) + 16384LL) >> 15));
}

void asrc_process_batch8_avx2(
    const int32_t *v, int32_t *vo, uint32_t produced,
    const uint32_t *o_ip, const uint16_t *o_sub, const int32_t *o_alpha,
    const int32_t (*sinc_q24)[32], uint32_t taps, int32_t pcm_min, int32_t pcm_max) noexcept {
    const __m256i r24 = _mm256_set1_epi64x((1LL << 23) + (1LL << 62));
    const __m256i b24 = _mm256_set1_epi64x(1LL << 38);
    const __m256i r15 = _mm256_set1_epi64x(16384LL + (1LL << 62));
    const __m256i b15 = _mm256_set1_epi64x(1LL << 47);
    const __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
    const __m256i vmin = _mm256_set1_epi32(pcm_min);
    const __m256i vmax = _mm256_set1_epi32(pcm_max);

    for (uint32_t o = 0u; o < produced; ++o) {
        const int32_t *x  = v + static_cast<size_t>(o_ip[o]) * 8u;
        const int32_t *h0 = sinc_q24[o_sub[o]];
        const int32_t *h1 = sinc_q24[o_sub[o] + 1u];
        __m256i s0e = _mm256_setzero_si256();
        __m256i s0o = _mm256_setzero_si256();
        __m256i s1e = _mm256_setzero_si256();
        __m256i s1o = _mm256_setzero_si256();
        for (uint32_t t = 0u; t < taps; ++t) {
            const __m256i xv  = _mm256_load_si256(reinterpret_cast<const __m256i *>(x + t * 8u));
            const __m256i xo  = _mm256_srli_epi64(xv, 32);
            const __m256i hb0 = _mm256_set1_epi32(h0[t]);
            const __m256i hb1 = _mm256_set1_epi32(h1[t]);
            s0e = _mm256_add_epi64(s0e, _mm256_mul_epi32(xv, hb0));
            s0o = _mm256_add_epi64(s0o, _mm256_mul_epi32(xo, hb0));
            s1e = _mm256_add_epi64(s1e, _mm256_mul_epi32(xv, hb1));
            s1o = _mm256_add_epi64(s1o, _mm256_mul_epi32(xo, hb1));
        }
        const __m256i va  = _mm256_set1_epi32(o_alpha[o]);
        const __m256i y0e = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s0e, r24), 24), b24);
        const __m256i y1e = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s1e, r24), 24), b24);
        const __m256i y0o = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s0o, r24), 24), b24);
        const __m256i y1o = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(s1o, r24), 24), b24);
        const __m256i pe  = _mm256_mul_epi32(_mm256_sub_epi64(y1e, y0e), va);
        const __m256i po  = _mm256_mul_epi32(_mm256_sub_epi64(y1o, y0o), va);
        const __m256i ye  = _mm256_add_epi64(y0e, _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(pe, r15), 15), b15));
        const __m256i yo  = _mm256_add_epi64(y0o, _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(po, r15), 15), b15));
        __m256i y8 = _mm256_or_si256(_mm256_and_si256(ye, mask32), _mm256_slli_epi64(yo, 32));
        y8 = _mm256_min_epi32(_mm256_max_epi32(y8, vmin), vmax);
        _mm256_store_si256(reinterpret_cast<__m256i *>(vo + static_cast<size_t>(o) * 8u), y8);
    }
}

/* ==================== FEC ==================== */

void fec_xor_region_avx2(uint8_t *dst, const uint8_t *src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(d, s));
    }
    for (; i < len; ++i) dst[i] ^= src[i];
}

void fec_gf256_mul_add_avx2(uint8_t *dst, const uint8_t *src, const uint8_t tbl_lo[16], const uint8_t tbl_hi[16], size_t len) noexcept {
    size_t i = 0u;
    const __m128i tbl_lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tbl_lo));
    const __m128i tbl_hi128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tbl_hi));
    const __m256i v_lo      = _mm256_broadcastsi128_si256(tbl_lo128);
    const __m256i v_hi      = _mm256_broadcastsi128_si256(tbl_hi128);
    const __m256i mask0f    = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= len; i += 32u) {
        const __m256i s  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m256i d  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst + i));
        const __m256i lo = _mm256_and_si256(s, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f);
        const __m256i p  = _mm256_xor_si256(_mm256_shuffle_epi8(v_lo, lo),
                                            _mm256_shuffle_epi8(v_hi, hi));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(d, p));
    }
    for (; i < len; ++i) {
        const uint8_t s = src[i];
        dst[i] ^= static_cast<uint8_t>(tbl_lo[s & 0x0Fu] ^ tbl_hi[s >> 4]);
    }
}

void fec_gf256_mul_set_avx2(uint8_t *dst, const uint8_t *src, const uint8_t tbl_lo[16], const uint8_t tbl_hi[16], size_t len) noexcept {
    size_t i = 0u;
    const __m256i v_lo   = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tbl_lo)));
    const __m256i v_hi   = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tbl_hi)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= len; i += 32u) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
        const __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(v_lo, _mm256_and_si256(s, mask0f)),
                                           _mm256_shuffle_epi8(v_hi, _mm256_and_si256(_mm256_srli_epi16(s, 4), mask0f)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), p);
    }
    for (; i < len; ++i) {
        const uint8_t s = src[i];
        dst[i] = static_cast<uint8_t>(tbl_lo[s & 0x0Fu] ^ tbl_hi[s >> 4]);
    }
}

} /* namespace simd */
} /* namespace ulac */

#endif /* defined(__AVX2__) */
