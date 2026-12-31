#include "ulac/ulac.h"
#include "ulac/ulac_cpu_simd.hpp"
#include "ulac_asrc.hpp"
#include "ulac_fec.hpp"
#include "test_signals.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

std::atomic<bool>     g_rt_guard{false};
std::atomic<uint64_t> g_rt_allocs{0u};

} /* namespace */

void *operator new(std::size_t sz) {
    if (g_rt_guard.load(std::memory_order_relaxed)) {
        g_rt_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void *p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

static int fail(const char *msg) {
    std::fprintf(stderr, "FAIL [ulac256 test_arch03b_simd_cpuid_equivalence]: %s\n", msg);
    return 1;
}

int main() {
    const bool hw_avx2 = ulac::simd::hw_has_avx2();
    std::printf("[ulac256 ARCH-03B] hw_has_avx2=%d\n", hw_avx2 ? 1 : 0);

    /* 1. Codec encode/decode bit-exact equivalence (LPC + Fixed vertical8 + transpose8x8) */
    constexpr uint16_t kCh = 16u;
    constexpr uint16_t kN  = 96u;
    const std::vector<int32_t> pcm_in =
        ulac::test::generate_signal(ulac::test::SignalType::StudioHarmonicMix, kCh, kN, 24u, 0u);

    ulac_config_t cfg{};
    cfg.num_channels  = kCh;
    cfg.frame_size    = kN;
    cfg.bit_depth     = 24u;
    cfg.tile_size     = 8u;
    cfg.shift_s       = 0u;
    cfg.noise_shaping = ULAC_NS_NONE;
    cfg.qmode         = ULAC_QMODE_FIXED_SHIFT;
    cfg.profile       = 0u;
    cfg.num_threads   = 1u;

    const size_t max_sz = ulac_max_encoded_size(&cfg);
    std::vector<uint8_t> pkt_avx2(max_sz, 0u);
    std::vector<uint8_t> pkt_sse(max_sz, 0u);
    std::vector<int32_t> dec_avx2(static_cast<size_t>(kCh) * kN, 0);
    std::vector<int32_t> dec_sse(static_cast<size_t>(kCh) * kN, 0);

    /* Warmup once so CPUID static cache is initialized */
    (void)ulac::simd::cpu_has_avx2();

    g_rt_allocs.store(0u, std::memory_order_relaxed);
    g_rt_guard.store(true, std::memory_order_relaxed);

    ulac::simd::set_force_sse42(false);
    size_t sz_avx2 = 0u;
    if (ulac_encode_superframe(&cfg, pcm_in.data(), pkt_avx2.data(), pkt_avx2.size(), &sz_avx2, nullptr) != ULAC_OK) {
        g_rt_guard.store(false);
        return fail("encode AVX2 path failed");
    }
    if (ulac_decode_superframe(pkt_avx2.data(), sz_avx2, dec_avx2.data(), dec_avx2.size(), nullptr) != ULAC_OK) {
        g_rt_guard.store(false);
        return fail("decode AVX2 path failed");
    }

    ulac::simd::set_force_sse42(true);
    if (ulac::simd::cpu_has_avx2()) {
        g_rt_guard.store(false);
        return fail("set_force_sse42(true) did not disable cpu_has_avx2()");
    }
    size_t sz_sse = 0u;
    if (ulac_encode_superframe(&cfg, pcm_in.data(), pkt_sse.data(), pkt_sse.size(), &sz_sse, nullptr) != ULAC_OK) {
        g_rt_guard.store(false);
        return fail("encode SSE4.2 path failed");
    }
    if (ulac_decode_superframe(pkt_sse.data(), sz_sse, dec_sse.data(), dec_sse.size(), nullptr) != ULAC_OK) {
        g_rt_guard.store(false);
        return fail("decode SSE4.2 path failed");
    }

    g_rt_guard.store(false, std::memory_order_relaxed);
    ulac::simd::set_force_sse42(false);

    if (sz_avx2 != sz_sse || std::memcmp(pkt_avx2.data(), pkt_sse.data(), sz_avx2) != 0) {
        return fail("encoded bitstream mismatch between AVX2 and forced SSE4.2 paths");
    }
    if (std::memcmp(dec_avx2.data(), pcm_in.data(), pcm_in.size() * sizeof(int32_t)) != 0 ||
        std::memcmp(dec_sse.data(), pcm_in.data(), pcm_in.size() * sizeof(int32_t)) != 0) {
        return fail("decoded PCM mismatch between AVX2 and forced SSE4.2 paths");
    }

    /* 2. PolyphaseAsrc bit-exact equivalence (16 channels, fractional ratio +125 ppm) */
    ulac::sync::PolyphaseAsrc asrc_avx2;
    ulac::sync::PolyphaseAsrc asrc_sse;
    asrc_avx2.configure(kCh, 24u, false, 256u, 1u);
    asrc_sse.configure(kCh, 24u, false, 256u, 1u);
    const uint64_t step_q32 = (1ull << 32) + 536871ull; /* ~+125 ppm */
    asrc_avx2.set_step_q32(step_q32);
    asrc_sse.set_step_q32(step_q32);

    constexpr uint32_t kOutStride = 128u;
    std::vector<int32_t> asrc_out_avx2(static_cast<size_t>(kCh) * kOutStride, 0);
    std::vector<int32_t> asrc_out_sse(static_cast<size_t>(kCh) * kOutStride, 0);
    uint32_t prod_avx2 = 0u, prod_sse = 0u;

    g_rt_guard.store(true, std::memory_order_relaxed);
    ulac::simd::set_force_sse42(false);
    const uint32_t cons_avx2 = asrc_avx2.process_planar(
        pcm_in.data(), kN, kN, asrc_out_avx2.data(), kOutStride, kOutStride, &prod_avx2);
    ulac::simd::set_force_sse42(true);
    const uint32_t cons_sse = asrc_sse.process_planar(
        pcm_in.data(), kN, kN, asrc_out_sse.data(), kOutStride, kOutStride, &prod_sse);
    g_rt_guard.store(false, std::memory_order_relaxed);
    ulac::simd::set_force_sse42(false);

    if (cons_avx2 != cons_sse || prod_avx2 != prod_sse || prod_avx2 == 0u) {
        return fail("ASRC consumed/produced frame count mismatch");
    }
    if (std::memcmp(asrc_out_avx2.data(), asrc_out_sse.data(), asrc_out_avx2.size() * sizeof(int32_t)) != 0) {
        return fail("ASRC output mismatch between AVX2 and forced SSE4.2 paths");
    }

    /* 3. FEC GF(256) XOR / mul_add / mul_set bit-exact equivalence */
    constexpr size_t kFecLen = 1027u; /* intentionally non-multiple of 32 */
    std::vector<uint8_t> src(kFecLen), dst_avx2(kFecLen), dst_sse(kFecLen);
    for (size_t i = 0u; i < kFecLen; ++i) {
        src[i]      = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        dst_avx2[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        dst_sse[i]  = dst_avx2[i];
    }

    std::vector<uint8_t> set_avx2(kFecLen, 0u), set_sse(kFecLen, 0u);

    g_rt_guard.store(true, std::memory_order_relaxed);
    for (uint8_t coef : {uint8_t{1u}, uint8_t{37u}, uint8_t{199u}}) {
        ulac::simd::set_force_sse42(false);
        ulac::transport::gf256_mul_add_region(dst_avx2.data(), src.data(), coef, kFecLen);
        ulac::simd::set_force_sse42(true);
        ulac::transport::gf256_mul_add_region(dst_sse.data(), src.data(), coef, kFecLen);
    }
    ulac::simd::set_force_sse42(false);
    ulac::transport::gf256_mul_set_region(set_avx2.data(), src.data(), 143u, kFecLen);
    ulac::simd::set_force_sse42(true);
    ulac::transport::gf256_mul_set_region(set_sse.data(), src.data(), 143u, kFecLen);
    g_rt_guard.store(false, std::memory_order_relaxed);
    ulac::simd::set_force_sse42(false);

    if (dst_avx2 != dst_sse || set_avx2 != set_sse) {
        return fail("FEC GF(256) mismatch between AVX2 and forced SSE4.2 paths");
    }

    const uint64_t rt_allocs = g_rt_allocs.load(std::memory_order_relaxed);
    if (rt_allocs != 0u) {
        std::fprintf(stderr, "FAIL: rt_allocs=%llu (expected 0)\n", static_cast<unsigned long long>(rt_allocs));
        return 1;
    }

    std::printf("PASS [ulac256 test_arch03b_simd_cpuid_equivalence]: hw_avx2=%d codec=bit-exact asrc=bit-exact fec=bit-exact rt_alloc=0\n",
                hw_avx2 ? 1 : 0);
    return 0;
}
