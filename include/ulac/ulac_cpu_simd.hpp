#pragma once

#include <atomic>
#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace ulac {
namespace simd {

/*
 * Sovereign runtime x86_64 CPUID + XGETBV feature detector (0 FP, 0 heap alloc, cached once).
 * Checks:
 *   - CPUID leaf 0: max_leaf >= 7
 *   - CPUID leaf 1: OSXSAVE (ECX bit 27) & AVX (ECX bit 28)
 *   - XGETBV(0):    (XCR0 & 0x6) == 0x6 (OS saves XMM & YMM registers)
 *   - CPUID leaf 7, subleaf 0: AVX2 (EBX bit 5)
 */
inline bool probe_hw_avx2_once() noexcept {
#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;

    __cpuid(regs, 1);
    const uint32_t ecx1 = static_cast<uint32_t>(regs[2]);
    const bool osxsave  = (ecx1 & (1u << 27)) != 0u;
    const bool avx      = (ecx1 & (1u << 28)) != 0u;
    if (!osxsave || !avx) return false;

    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) return false;

    __cpuidex(regs, 7, 0);
    const uint32_t ebx7 = static_cast<uint32_t>(regs[1]);
    return (ebx7 & (1u << 5)) != 0u;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (__get_cpuid(0u, &eax, &ebx, &ecx, &edx) == 0 || eax < 7u) return false;

    if (__get_cpuid(1u, &eax, &ebx, &ecx, &edx) == 0) return false;
    const bool osxsave = (ecx & (1u << 27)) != 0u;
    const bool avx     = (ecx & (1u << 28)) != 0u;
    if (!osxsave || !avx) return false;

    unsigned int xcr0_lo = 0u, xcr0_hi = 0u;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;

    if (__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx) == 0) return false;
    return (ebx & (1u << 5)) != 0u;
#else
    return false;
#endif
#else
    return false;
#endif
}

inline std::atomic<bool> &force_sse42_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline bool hw_has_avx2() noexcept {
    static const bool cached = probe_hw_avx2_once();
    return cached;
}

inline void set_force_sse42(bool force) noexcept {
    force_sse42_flag().store(force, std::memory_order_relaxed);
}

inline bool force_sse42() noexcept {
    return force_sse42_flag().load(std::memory_order_relaxed);
}

inline bool cpu_has_avx2() noexcept {
    return !force_sse42_flag().load(std::memory_order_relaxed) && hw_has_avx2();
}

} /* namespace simd */
} /* namespace ulac */
