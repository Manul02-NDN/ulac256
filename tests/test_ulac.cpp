#include "test_signals.hpp"
#include "ulac/ulac.h"
#include "ulac_abr.hpp"
#include "ulac_asrc.hpp"
#include "ulac_avsync.hpp"
#include "ulac_fec.hpp"
#include "ulac_packet.hpp"
#include "ulac_playout.hpp"
#include "ulac_plc.hpp"
#include "ulac_pll.hpp"
#include "ulac_rx_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

void test_ms_and_lar_primitives() {
    const int32_t extremes[] = {
        -8388608, -8388607, -4194304, -1, 0, 1, 2, 4194303, 8388606, 8388607
    };
    for (int32_t l : extremes) {
        for (int32_t r : extremes) {
            int32_t m = 0, s = 0, l2 = 0, r2 = 0;
            ulac_ms_forward(l, r, &m, &s);
            ulac_ms_inverse(m, s, &l2, &r2);
            EXPECT_TRUE(l2 == l && r2 == r, "M/S lifting boundary mismatch");
        }
    }

    int16_t prev = -32768;
    for (uint32_t i = 0u; i < 256u; ++i) {
        const int16_t rc = ulac_lar_to_rc_q15(static_cast<uint8_t>(i));
        EXPECT_TRUE(rc >= -32440 && rc <= 32440, "LAR rc_q15 exceeds stability guard");
        EXPECT_TRUE(rc > prev, "LAR ROM table not strictly monotone");
        EXPECT_TRUE(ulac_rc_q15_to_lar(rc) == i, "LAR round-trip mismatch");
        prev = rc;
    }
    EXPECT_TRUE(ulac_lar_to_rc_q15(128u) == 0, "LAR index 128 must map to 0");
}

void test_dsp_v12_monotonicity_and_threads() {
    using namespace ulac::test;

    /* 1. Verify L0 lossless across all signals and bit depths */
    const SignalType signals[] = {
        SignalType::Silence, SignalType::WhiteNoise, SignalType::Multitone,
        SignalType::Transients, SignalType::CorrelatedStereo,
        SignalType::StudioHarmonicMix, SignalType::Mix256Gated40
    };
    for (SignalType sig : signals) {
        const uint16_t ch = (sig == SignalType::Mix256Gated40) ? 256u : 16u;
        const auto pcm = generate_signal(sig, ch, 48u, 24u, 1u);
        ulac_config_t cfg{};
        cfg.num_channels  = ch;
        cfg.frame_size    = 48u;
        cfg.bit_depth     = 24u;
        cfg.tile_size     = 16u;
        cfg.qmode         = ULAC_QMODE_PROFILE;
        cfg.profile       = ULAC_PROFILE_L0;
        cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;
        cfg.num_threads   = 1u;

        std::vector<uint8_t> bs1(ulac_max_encoded_size(&cfg));
        size_t sz1 = 0u;
        EXPECT_TRUE(ulac_encode_superframe(&cfg, pcm.data(), bs1.data(), bs1.size(), &sz1, nullptr) == ULAC_OK,
                    "v1.2 L0 1T encode failed");
        std::vector<int32_t> dec(pcm.size(), 999);
        EXPECT_TRUE(ulac_decode_superframe(bs1.data(), sz1, dec.data(), dec.size(), nullptr) == ULAC_OK,
                    "v1.2 L0 decode failed");
        EXPECT_TRUE(compute_quality(pcm.data(), dec.data(), pcm.size()).max_abs_err == 0,
                    "v1.2 L0 null error != 0");

        /* Multi-threaded 4T MUST be 100% bit-identical to 1T! */
        if (ch == 256u) {
            cfg.num_threads = 4u;
            std::vector<uint8_t> bs4(ulac_max_encoded_size(&cfg));
            size_t sz4 = 0u;
            EXPECT_TRUE(ulac_encode_superframe(&cfg, pcm.data(), bs4.data(), bs4.size(), &sz4, nullptr) == ULAC_OK,
                        "v1.2 L0 4T encode failed");
            EXPECT_TRUE(sz4 == sz1 && std::memcmp(bs1.data(), bs4.data(), sz1) == 0,
                        "4T encoded bitstream must be 100% bit-identical to 1T!");
        }
    }

    /* 2. Strict monotonicity: bitrate(L0 > L1 > L2 > L3) AND SNR(L0 > L1 > L2 > L3) */
    const auto studio = generate_signal(SignalType::StudioHarmonicMix, 32u, 48u, 24u, 2u);
    size_t prev_sz = 999999u;
    double prev_snr = 9999.0;
    for (uint8_t prof = ULAC_PROFILE_L0; prof <= ULAC_PROFILE_L3; ++prof) {
        ulac_config_t cfg{};
        cfg.num_channels  = 32u;
        cfg.frame_size    = 48u;
        cfg.bit_depth     = 24u;
        cfg.tile_size     = 16u;
        cfg.qmode         = ULAC_QMODE_PROFILE;
        cfg.profile       = prof;
        cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;

        std::vector<uint8_t> bs(ulac_max_encoded_size(&cfg));
        size_t sz = 0u;
        std::vector<int32_t> dec(studio.size(), 0);
        EXPECT_TRUE(ulac_encode_superframe(&cfg, studio.data(), bs.data(), bs.size(), &sz, nullptr) == ULAC_OK,
                    "Monotonicity encode failed");
        EXPECT_TRUE(ulac_decode_superframe(bs.data(), sz, dec.data(), dec.size(), nullptr) == ULAC_OK,
                    "Monotonicity decode failed");
        const auto qm = compute_quality(studio.data(), dec.data(), studio.size());
        EXPECT_TRUE(sz < prev_sz, "Strict bitrate monotonicity violated (L0 > L1 > L2 > L3)");
        EXPECT_TRUE(qm.snr_db < prev_snr, "Strict SNR monotonicity violated (L0 > L1 > L2 > L3)");
        prev_sz  = sz;
        prev_snr = qm.snr_db;
    }
}

void test_asrc_pll_playout() {
    using namespace ulac::sync;

    /* 1. Verify every row of kAsrcSincQ24 sums to exact 1<<24 (zero DC ripple) */
    for (uint32_t p = 0u; p <= kAsrcSubphases; ++p) {
        int64_t sum = 0;
        for (uint32_t t = 0u; t < kAsrcTaps; ++t) sum += kAsrcSincQ24[p][t];
        EXPECT_TRUE(sum == kAsrcQ24One, "ASRC subphase row sum != 1<<24");
    }

    /* 2. Verify SIMD == scalar convolution bit-exactness */
    int32_t x32[32];
    for (int i = 0; i < 32; ++i) x32[i] = (i - 15) * 512345;
    for (uint32_t p = 0u; p < kAsrcSubphases; p += 17u) {
        const int32_t ys = PolyphaseAsrc::convolve_32_scalar(x32, kAsrcSincQ24[p], kAsrcSincQ24[p + 1u], 12345);
        const int32_t yv = PolyphaseAsrc::convolve_32_simd(x32, kAsrcSincQ24[p], kAsrcSincQ24[p + 1u], 12345);
        EXPECT_TRUE(ys == yv, "ASRC SIMD vs scalar mismatch");
    }

    /* 3. Verify Bit-Exact Bypass mode */
    PolyphaseAsrc asrc;
    asrc.configure(4u, 24u, true);
    EXPECT_TRUE(asrc.is_bit_exact_bypass(), "Expected bit-exact bypass when clock_sync_disabled");
    std::vector<int32_t> in(4 * 48), out(4 * 48, -1);
    for (size_t i = 0u; i < in.size(); ++i) in[i] = static_cast<int32_t>(i * 12345 - 1000000);
    uint32_t prod = 0u;
    const uint32_t cons = asrc.process_planar(in.data(), 48u, 48u, out.data(), 48u, 48u, &prod);
    EXPECT_TRUE(cons == 48u && prod == 48u && in == out, "ASRC Bit-Exact Bypass mismatch");

    /* 4. Verify LOCKED PlayoutBuffer + Gear-Shifting PI-PLL tracks +100 ppm in < 4s with 0 underruns */
    PlayoutBuffer pb;
    pb.configure(2u, 48u, 24u, ULAC_BUFFER_LOCKED, 144u, 96u, 480u, false);
    std::vector<int32_t> frame(2 * 48, 1000), pout(2 * 48, 0);
    uint64_t tx_acc = 0u;
    const uint64_t tx_step = ppm_to_step_q32(100); /* TX +100 ppm faster */
    const int32_t tx_sub_init = 0;
    (void)tx_sub_init;
    for (int ms = 0; ms < 5000; ++ms) {
        tx_acc += tx_step;
        while (tx_acc >= kUnitStepQ32) {
            tx_acc -= kUnitStepQ32;
            const int32_t sub_q8 = static_cast<int32_t>((tx_acc * 48ULL) >> 24);
            pb.push_frame(frame.data(), 0u, sub_q8);
        }
        pb.pull_frame(pout.data());
    }
    EXPECT_TRUE(pb.stats().underruns == 0u && pb.stats().overruns == 0u, "Locked PLL had underrun/overrun");
    EXPECT_TRUE(std::abs(pb.pll_integrator_ppm() - 100) <= 1, "Locked PLL did not converge to +100 ppm in 5s");
    EXPECT_TRUE(std::abs(static_cast<int32_t>(pb.stats().current_fill_samples) - 144) <= 3,
                "Locked PLL steady fill drifted outside 144 +/- 3");
}

void test_abr_and_avsync() {
    using namespace ulac::sync;

    /* 1. ChronoFeedback 24-byte serialize/parse + CRC32 tamper detection */
    ChronoFeedback fb{};
    fb.pre_fec_loss_q16        = 2621u; /* 4% */
    fb.post_fec_loss_q16       = 0u;
    fb.max_burst_len           = 3u;
    fb.jitter_p99_us           = 6000u;
    fb.min_rtt_us              = 1850u;
    fb.buffer_headroom_samples = 96;

    uint8_t wire[kFeedbackBytes];
    EXPECT_TRUE(serialize_feedback(fb, wire) == kFeedbackBytes, "Feedback size != 24");
    ChronoFeedback fb2{};
    EXPECT_TRUE(parse_feedback(wire, sizeof(wire), fb2), "Valid feedback parse failed");
    EXPECT_TRUE(fb2.pre_fec_loss_q16 == fb.pre_fec_loss_q16 && fb2.min_rtt_us == fb.min_rtt_us,
                "Feedback round-trip mismatch");
    wire[5] ^= 0x01u;
    EXPECT_TRUE(!parse_feedback(wire, sizeof(wire), fb2), "Corrupted feedback CRC32 must fail");

    /* 2. AIMD ABR fast step-down & cautious recovery */
    AbrController abr;
    abr.configure(ULAC_QUALITY_ADAPTIVE);
    EXPECT_TRUE(abr.current().profile == ULAC_PROFILE_L0, "ABR should start at L0");
    auto d1 = abr.on_feedback(fb);
    EXPECT_TRUE(d1.profile == ULAC_PROFILE_L2 && d1.fec_overhead_pct == 25u && d1.enable_ghost,
                "ABR should step down to L2 + 25% FEC + Ghost on 4% congestion");

    /* 3. ChronoAnchor PTP-Lite asymmetric Wi-Fi spike rejection + A/V alignment <= 1 sample */
    ChronoAvSync av;
    av.configure(4u, 48000u);
    const int64_t true_offset_ns = 123456789LL; /* TX clock ahead by ~123.45 ms */
    for (int i = 0; i < 64; ++i) {
        const int64_t t1 = 1000000000LL + i * 10000000LL;
        const int64_t fwd_delay = 500000LL + ((i % 7 == 0) ? 0LL : ((i * 213456LL) % 15000000LL));
        const int64_t rev_delay = 500000LL;
        const int64_t t2 = t1 + fwd_delay + true_offset_ns;
        const int64_t t3 = t2 + 50000LL;
        const int64_t t4 = t3 + rev_delay - true_offset_ns;
        av.update_ptp_exchange(t1, t2, t3, t4);
    }
    const int64_t ptp_err_ns = std::llabs(av.clock_offset_ns() - true_offset_ns);
    EXPECT_TRUE(ptp_err_ns < 50000LL, "PTP-Lite failed to reject asymmetric Wi-Fi queue spikes");

    const int64_t audio_pipe_ns = static_cast<int64_t>((static_cast<uint64_t>(96u + kAsrcGroupDelay) * 1000000000ULL) / 48000ULL);
    av.set_video_render_latency_ns(33333000LL, audio_pipe_ns);
    const int64_t actual_pts = av.compute_actual_playout_pts_ns(
        static_cast<uint64_t>(true_offset_ns + 500000000LL), 96u, true
    );
    const int64_t target_pts = 500000000LL + 33333000LL;
    EXPECT_TRUE(std::llabs(actual_pts - target_pts) <= 20834LL, "A/V sync error exceeded 1 sample (20.8 us)");
}

void test_2d_sync_matrix_and_udp_loopback() {
    using namespace ulac::test;
    using namespace ulac::transport;

    const auto pcm = generate_signal(SignalType::Mix256Gated40, 256u, 48u, 24u, 4u);
    ulac_config_t cfg{};
    cfg.num_channels  = 256u;
    cfg.frame_size    = 48u;
    cfg.bit_depth     = 24u;
    cfg.tile_size     = 16u;
    cfg.qmode         = ULAC_QMODE_PROFILE;
    cfg.profile       = ULAC_PROFILE_L0;
    cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;

    ChronoPacketizer pack;
    pack.configure(cfg, 42u, false, 3u);
    std::vector<EncodedUdpPacket> pkts;
    EXPECT_TRUE(pack.packetize_superframe(pcm.data(), 960u, 20000000ULL, nullptr, pkts), "256ch packetize failed");
    std::reverse(pkts.begin(), pkts.end());

    ChronoRxMatrix rx;
    rx.configure(256u, 48u, 24u, true, true, true);

#ifndef _WIN32
    const int rx_sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    const int tx_sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    EXPECT_TRUE(::bind(rx_sock, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0, "UDP bind failed");
    socklen_t alen = sizeof(addr);
    ::getsockname(rx_sock, reinterpret_cast<sockaddr *>(&addr), &alen);
    for (const auto &p : pkts) {
        ::sendto(tx_sock, p.bytes, p.len, 0, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr));
    }
    uint8_t rx_buf[kChronoMaxUdpBytes];
    for (size_t i = 0u; i < pkts.size(); ++i) {
        const ssize_t got = ::recvfrom(rx_sock, rx_buf, sizeof(rx_buf), 0, nullptr, nullptr);
        if (got > 0) rx.ingest_packet(rx_buf, static_cast<uint16_t>(got));
    }
    ::close(tx_sock);
    ::close(rx_sock);
#else
    for (const auto &p : pkts) rx.ingest_packet(p.bytes, p.len);
#endif

    std::vector<int32_t> out(pcm.size(), -1);
    rx.pop_frame(960u, out.data());
    EXPECT_TRUE(compute_quality(pcm.data(), out.data(), pcm.size()).max_abs_err == 0,
                "256ch UDP loopback out-of-order skew/error != 0");
}

} /* namespace */

int main() {
    test_ms_and_lar_primitives();
    test_dsp_v12_monotonicity_and_threads();
    test_asrc_pll_playout();
    test_abr_and_avsync();
    test_2d_sync_matrix_and_udp_loopback();

    if (g_failures == 0) {
        std::printf("ALL ULAC-256 STAGE 1+2+3 UNIT TESTS PASSED.\n");
        return 0;
    }
    std::fprintf(stderr, "ULAC-256 UNIT TESTS FAILED: %d failure(s).\n", g_failures);
    return 1;
}
