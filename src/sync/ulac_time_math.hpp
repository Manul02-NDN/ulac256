#ifndef ULAC_SYNC_TIME_MATH_HPP
#define ULAC_SYNC_TIME_MATH_HPP

/*
 * v1.7 24/7 integer time arithmetic (0 FP). Every conversion splits whole seconds first, so no
 * intermediate product can overflow int64 for any stream age a machine can reach:
 *   naive  samples * 1e9 / sr  overflows at 9.22e9 samples = 53.4 h at 48 kHz,
 *   naive  ticks * 1e9 / freq  overflows at 9.22e9 ticks  = 15.4 min of uptime at 10 MHz QPC.
 * Sequence counters compare by signed modular distance, so a 32-bit pkt_seq survives its wrap
 * (2^32 datagrams = 47.7 h at 25 000 pkt/s).
 */
#include <cstdint>

namespace ulac::sync {

inline constexpr int64_t kNsPerSec = 1000000000LL;

/* samples -> ns at rate sr: (s / sr) * 1e9 + ((s % sr) * 1e9) / sr */
inline int64_t samples_to_ns(uint64_t samples, uint32_t sr = 48000u) {
    return static_cast<int64_t>(samples / sr) * kNsPerSec +
           static_cast<int64_t>(((samples % sr) * static_cast<uint64_t>(kNsPerSec)) / sr);
}

/* ns -> whole samples at rate sr (floor), same split */
inline uint64_t ns_to_samples(int64_t ns, uint32_t sr = 48000u) {
    if (ns <= 0) return 0u;
    const uint64_t u = static_cast<uint64_t>(ns);
    return (u / static_cast<uint64_t>(kNsPerSec)) * sr + ((u % static_cast<uint64_t>(kNsPerSec)) * sr) / static_cast<uint64_t>(kNsPerSec);
}

/* signed ns -> Q8 samples at rate sr (12288 Q8 samples/ms at 48 kHz, 24576 at 96 kHz), overflow-free for |ns| < 2^63 */
inline int64_t ns_to_q8_samples(int64_t ns, uint32_t sr = 48000u) {
    const int64_t s = ns / kNsPerSec, r = ns % kNsPerSec;
    const int64_t sr_q8 = static_cast<int64_t>(sr) * 256LL;
    const int64_t sr_q8_per_ms = sr_q8 / 1000LL;
    return s * sr_q8 + (r * sr_q8_per_ms) / 1000000LL;
}

/* performance-counter ticks -> ns (QPC, mach ticks expressed as freq) */
inline int64_t ticks_to_ns(int64_t ticks, int64_t freq) {
    return (ticks / freq) * kNsPerSec + ((ticks % freq) * kNsPerSec) / freq;
}

/* Signed modular distance a - b of 32-bit sequence numbers: > 0 means a is newer */
inline int32_t seq_diff(uint32_t a, uint32_t b) { return static_cast<int32_t>(a - b); }
inline bool    seq_newer(uint32_t a, uint32_t b) { return seq_diff(a, b) > 0; }

/* Same for the 64-bit sample counter (never wraps in practice; kept symmetric) */
inline int64_t seq64_diff(uint64_t a, uint64_t b) { return static_cast<int64_t>(a - b); }

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_TIME_MATH_HPP */
