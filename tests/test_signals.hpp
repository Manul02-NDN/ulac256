#ifndef ULAC_TEST_SIGNALS_HPP
#define ULAC_TEST_SIGNALS_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace ulac::test {

enum class SignalType {
    Silence,
    WhiteNoise,
    Multitone,
    Transients,
    CorrelatedStereo,
    Mix256Gated40,
    StudioHarmonicMix
};

/*
 * Generates deterministic planar PCM (num_channels * frame_size int32_t samples)
 * using purely integer/table-based arithmetic so input vectors are 100%
 * bit-identical across ARM64, x86_64, macOS, Android, and Windows.
 */
std::vector<int32_t> generate_signal(
    SignalType type,
    uint16_t   num_channels,
    uint16_t   frame_size,
    uint8_t    bit_depth,
    uint32_t   frame_index = 0u
);

/* Minimal standalone SHA-256 (0 external dependencies) returning lowercase hex */
std::string sha256_hex(const uint8_t *data, size_t len);

struct QualityMetrics {
    double   snr_db;
    double   wsnr_db; /* Perceptual A-weighted SNR (Q15 biquad filter) */
    int32_t  max_abs_err;
    uint64_t exact_zero_err_samples;
};

QualityMetrics compute_quality(
    const int32_t *ref,
    const int32_t *dec,
    size_t         count
);

/* Per-channel planar perceptual A-weighted SNR (integer Q15 filter) */
double compute_planar_wsnr(
    const int32_t *ref_planar,
    const int32_t *dec_planar,
    uint16_t       num_channels,
    uint16_t       frame_size
);

} /* namespace ulac::test */

#endif /* ULAC_TEST_SIGNALS_HPP */
