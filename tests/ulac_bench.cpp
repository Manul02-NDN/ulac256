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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

class GilbertElliottChannel {
public:
    GilbertElliottChannel(uint64_t seed, double target_loss_rate, double mean_burst_len)
        : rng_(seed), in_bad_(false) {
        if (target_loss_rate <= 0.0) {
            p_g2b_ = 0.0;
            p_b2g_ = 1.0;
        } else {
            p_b2g_ = 1.0 / std::max(1.0, mean_burst_len);
            p_g2b_ = (target_loss_rate * p_b2g_) / std::max(1e-6, 1.0 - target_loss_rate);
        }
    }

    bool should_drop() {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        if (!in_bad_) {
            if (u < p_g2b_) in_bad_ = true;
        } else {
            if (u < p_b2g_) in_bad_ = false;
        }
        return in_bad_;
    }

    uint64_t next_u64() {
        uint64_t z = (rng_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

private:
    uint64_t rng_;
    double   p_g2b_;
    double   p_b2g_;
    bool     in_bad_;
};

void run_sha256_verification() {
    using namespace ulac::test;
    using namespace ulac::transport;
    using namespace ulac::sync;

    const auto pcm = generate_signal(SignalType::Mix256Gated40, 256u, 48u, 24u, 7u);
    const uint8_t profiles[4] = { ULAC_PROFILE_L0, ULAC_PROFILE_L1, ULAC_PROFILE_L2, ULAC_PROFILE_L3 };
    for (uint8_t prof : profiles) {
        ulac_config_t cfg{};
        cfg.num_channels  = 256u;
        cfg.frame_size    = 48u;
        cfg.bit_depth     = 24u;
        cfg.tile_size     = 16u;
        cfg.qmode         = ULAC_QMODE_PROFILE;
        cfg.profile       = prof;
        cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;
        cfg.num_threads   = 1u;

        std::vector<uint8_t> bitbuf(ulac_max_encoded_size(&cfg));
        size_t enc_sz = 0u;
        ulac_encode_superframe(&cfg, pcm.data(), bitbuf.data(), bitbuf.size(), &enc_sz, nullptr);
        std::vector<int32_t> dec(pcm.size(), 0);
        ulac_decode_superframe(bitbuf.data(), enc_sz, dec.data(), dec.size(), nullptr);
        std::printf("SHA256_V12_L%u_BS (%zu B): %s\n", prof, enc_sz, sha256_hex(bitbuf.data(), enc_sz).c_str());
    }

    /* Deterministic ASRC +100 ppm output SHA-256 */
    PolyphaseAsrc asrc;
    asrc.configure(2u, 24u, false);
    asrc.set_step_q32(ppm_to_step_q32(100));
    const auto st = generate_signal(SignalType::StudioHarmonicMix, 2u, 192u, 24u, 0u);
    std::vector<int32_t> out(2u * 192u, 0);
    uint32_t prod = 0u;
    asrc.process_planar(st.data(), 192u, 192u, out.data(), 180u, 192u, &prod);
    std::printf("SHA256_ASRC_100PPM (%u f): %s\n", prod,
                sha256_hex(reinterpret_cast<const uint8_t *>(out.data()), out.size() * sizeof(int32_t)).c_str());
}

void run_dsp_v12_profile_table() {
    using namespace ulac::test;

    struct Case { const char *name; SignalType sig; uint16_t ch; };
    const Case cases[] = {
        { "Dirac / Transients",     SignalType::Transients,        32u  },
        { "Multitone (20Hz-20kHz)", SignalType::Multitone,         32u  },
        { "StudioHarmonicMix",      SignalType::StudioHarmonicMix, 32u  },
        { "Mix256 (40% gated)",     SignalType::Mix256Gated40,     256u }
    };
    const uint16_t frame_sizes[] = { 48u, 96u };
    const uint8_t  profiles[]    = { ULAC_PROFILE_L0, ULAC_PROFILE_L1, ULAC_PROFILE_L2, ULAC_PROFILE_L3 };

    std::printf("\n=== DSP v1.2 PROFILES L0..L3 (Unweighted SNR & Perceptual W-SNR, 24-bit 48kHz) ===\n");
    std::printf("%-24s | N  | Prof | Ratio | kbps/ch | SNR (dB) | W-SNR (dB) | PeakErr\n", "Signal");
    std::printf("-------------------------+----+------+-------+---------+----------+------------+--------\n");

    for (const auto &c : cases) {
        for (uint16_t n : frame_sizes) {
            constexpr uint32_t kNumFrames = 16u;
            std::vector<std::vector<int32_t>> frames;
            for (uint32_t f = 0u; f < kNumFrames; ++f) {
                frames.push_back(generate_signal(c.sig, c.ch, n, 24u, f));
            }

            for (uint8_t prof : profiles) {
                ulac_config_t cfg{};
                cfg.num_channels  = c.ch;
                cfg.frame_size    = n;
                cfg.bit_depth     = 24u;
                cfg.tile_size     = 16u;
                cfg.qmode         = ULAC_QMODE_PROFILE;
                cfg.profile       = prof;
                cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;

                std::vector<uint8_t> bitbuf(ulac_max_encoded_size(&cfg));
                std::vector<int32_t> dec(static_cast<size_t>(c.ch) * n, 0);
                size_t total_bytes = 0u;
                const size_t raw_bytes = static_cast<size_t>(c.ch) * n * 3u;

                /* Concatenate full stream for accurate W-SNR filter settling */
                std::vector<int32_t> full_ref(static_cast<size_t>(c.ch) * n * kNumFrames);
                std::vector<int32_t> full_dec(static_cast<size_t>(c.ch) * n * kNumFrames);
                double sig_pow = 0.0, err_pow = 0.0;
                int32_t max_err = 0;

                for (uint32_t f = 0u; f < kNumFrames; ++f) {
                    size_t enc_sz = 0u;
                    ulac_encode_superframe(&cfg, frames[f].data(), bitbuf.data(), bitbuf.size(), &enc_sz, nullptr);
                    ulac_decode_superframe(bitbuf.data(), enc_sz, dec.data(), dec.size(), nullptr);
                    total_bytes += enc_sz;

                    for (uint16_t ch = 0u; ch < c.ch; ++ch) {
                        const int32_t *rf = frames[f].data() + static_cast<size_t>(ch) * n;
                        const int32_t *df = dec.data() + static_cast<size_t>(ch) * n;
                        std::memcpy(full_ref.data() + static_cast<size_t>(ch) * (n * kNumFrames) + f * n, rf, n * sizeof(int32_t));
                        std::memcpy(full_dec.data() + static_cast<size_t>(ch) * (n * kNumFrames) + f * n, df, n * sizeof(int32_t));
                        for (uint16_t i = 0u; i < n; ++i) {
                            const double r = static_cast<double>(rf[i]);
                            const int64_t d = static_cast<int64_t>(df[i]) - static_cast<int64_t>(rf[i]);
                            const int32_t ad = static_cast<int32_t>(d < 0 ? -d : d);
                            if (ad > max_err) max_err = ad;
                            sig_pow += r * r;
                            err_pow += static_cast<double>(d) * static_cast<double>(d);
                        }
                    }
                }

                const double avg_b = static_cast<double>(total_bytes) / kNumFrames;
                const double ratio = static_cast<double>(raw_bytes) / avg_b;
                const double kbps  = (avg_b * 8.0 * (48000.0 / n)) / (1000.0 * c.ch);
                if (prof == ULAC_PROFILE_L0) {
                    std::printf("%-24s | %2u |  L%u  | %5.2fx | %7.1f |  EXACT   |   EXACT    | %d\n",
                                c.name, n, prof, ratio, kbps, max_err);
                } else {
                    const double snr  = (err_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 999.0;
                    const double wsnr = compute_planar_wsnr(full_ref.data(), full_dec.data(), c.ch,
                                                            static_cast<uint16_t>(n * kNumFrames));
                    std::printf("%-24s | %2u |  L%u  | %5.2fx | %7.1f | %8.2f | %10.2f | %d\n",
                                c.name, n, prof, ratio, kbps, snr, wsnr, max_err);
                }
            }
        }
    }
}

void run_crn_gilbert_elliott_torture() {
    using namespace ulac::test;
    using namespace ulac::transport;

    struct NetScenario { const char *name; double loss; double mean_burst; uint64_t seed; };
    const NetScenario scenarios[] = {
        { "0% Loss (OOO+Dup)",        0.00, 1.0, 0x1001ULL },
        { "3% Burst Loss (b=2.5)",    0.03, 2.5, 0x2002ULL },
        { "10% Heavy Burst (b=4.5)",  0.10, 4.5, 0x3003ULL },
        { "20% Extreme Blackout",     0.20, 6.0, 0x4004ULL }
    };
    struct StackCfg { const char *name; bool fec; bool ghost; bool plc; };
    const StackCfg stacks[] = {
        { "(1) Raw Drop",               false, false, false },
        { "(2) +25% EW-RLC",            true,  false, false },
        { "(3) +25% EW-RLC+Ghost(3)",   true,  true,  false },
        { "(4) Full: EW-RLC+Ghost+PLC", true,  true,  true  }
    };

    constexpr uint16_t kCh        = 32u;
    constexpr uint16_t kN         = 48u;
    constexpr uint32_t kNumFrames = 120u;
    constexpr uint32_t kPlayoutD  = 5u;

    std::vector<std::vector<int32_t>> ref_frames;
    for (uint32_t f = 0u; f < kNumFrames; ++f) {
        ref_frames.push_back(generate_signal(SignalType::StudioHarmonicMix, kCh, kN, 24u, f));
    }

    std::printf("\n=== CRN GILBERT-ELLIOTT TORTURE (Independent Primary/FEC PRNGs, 32ch L2) ===\n");
    std::printf("%-24s | %-26s | Exact%% | Ghost%% | PLC%%  | SNR(dB) | MaxClick(LSB)\n",
                "Channel Scenario", "Resilience Stack");
    std::printf("-------------------------+----------------------------+--------+--------+-------+---------+--------------\n");

    for (const auto &sc : scenarios) {
        for (const auto &st : stacks) {
            ulac_config_t cfg{};
            cfg.num_channels  = kCh;
            cfg.frame_size    = kN;
            cfg.bit_depth     = 24u;
            cfg.tile_size     = 8u;
            cfg.qmode         = ULAC_QMODE_PROFILE;
            cfg.profile       = ULAC_PROFILE_L2;
            cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;

            ChronoPacketizer pack;
            pack.configure(cfg, 0x5555u, st.ghost, 3u);
            EwRlcEncoder fec_enc(12u);
            ChronoRxMatrix rx;
            rx.configure(kCh, kN, 24u, st.fec, st.ghost, st.plc);

            /* Common Random Numbers: separate PRNGs for Primary media vs FEC repair packets! */
            GilbertElliottChannel chan_primary(sc.seed, sc.loss, sc.mean_burst);
            GilbertElliottChannel chan_fec(sc.seed ^ 0xFECFECFECULL, sc.loss, sc.mean_burst);

            std::vector<std::vector<int32_t>> out_frames(kNumFrames, std::vector<int32_t>(kCh * kN, 0));
            uint32_t media_since_fec = 0u;

            for (uint32_t f = 0u; f < kNumFrames + kPlayoutD; ++f) {
                if (f < kNumFrames) {
                    std::vector<EncodedUdpPacket> tx_pkts;
                    pack.packetize_superframe(ref_frames[f].data(), static_cast<uint64_t>(f) * kN,
                                              static_cast<uint64_t>(f) * 1000000ULL, nullptr, tx_pkts);

                    for (const auto &p : tx_pkts) {
                        /* Primary packet uses chan_primary ONLY -> identical loss map across all 4 stacks! */
                        if (!chan_primary.should_drop()) {
                            rx.ingest_packet(p.bytes, p.len);
                            if ((chan_primary.next_u64() & 7u) == 0u) rx.ingest_packet(p.bytes, p.len);
                        }
                        if (st.fec) {
                            fec_enc.push_media_packet(p.pkt_seq, p.bytes, p.len);
                            if (++media_since_fec == 4u) {
                                media_since_fec = 0u;
                                EncodedUdpPacket rep{};
                                if (fec_enc.generate_repair_packet(0x5555u, static_cast<uint64_t>(f) * kN,
                                                                   static_cast<uint64_t>(f) * 1000000ULL, kN, rep)) {
                                    if (!chan_fec.should_drop()) {
                                        rx.ingest_packet(rep.bytes, rep.len);
                                    }
                                }
                            }
                        }
                    }
                }
                if (f >= kPlayoutD) {
                    const uint32_t play_f = f - kPlayoutD;
                    rx.pop_frame(static_cast<uint64_t>(play_f) * kN, out_frames[play_f].data());
                }
            }

            double sig_pow = 0.0, err_pow = 0.0;
            int32_t max_click = 0;
            for (uint32_t f = 4u; f < kNumFrames; ++f) {
                for (uint16_t c = 0u; c < kCh; ++c) {
                    const int32_t *rf = ref_frames[f].data() + static_cast<size_t>(c) * kN;
                    const int32_t *df = out_frames[f].data() + static_cast<size_t>(c) * kN;
                    for (uint16_t n = 0u; n < kN; ++n) {
                        const double r = static_cast<double>(rf[n]);
                        const double d = static_cast<double>(df[n]) - r;
                        sig_pow += r * r;
                        err_pow += d * d;
                    }
                    const int64_t ref_step = std::llabs(
                        static_cast<int64_t>(rf[0]) -
                        static_cast<int64_t>(ref_frames[f - 1u][static_cast<size_t>(c) * kN + (kN - 1u)])
                    );
                    const int64_t dec_step = std::llabs(
                        static_cast<int64_t>(df[0]) -
                        static_cast<int64_t>(out_frames[f - 1u][static_cast<size_t>(c) * kN + (kN - 1u)])
                    );
                    const int32_t click = static_cast<int32_t>(std::max<int64_t>(0, dec_step - ref_step));
                    if (click > max_click) max_click = click;
                }
            }

            const auto &rs = rx.stats();
            const double tot_chf   = static_cast<double>(kCh) * kNumFrames;
            const double exact_pct = (static_cast<double>(rs.ch_frames_primary + rs.ch_frames_fec) / tot_chf) * 100.0;
            const double ghost_pct = (static_cast<double>(rs.ch_frames_ghost) / tot_chf) * 100.0;
            const double plc_pct   = (static_cast<double>(rs.ch_frames_plc) / tot_chf) * 100.0;
            const double snr_db    = (err_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 999.0;

            std::printf("%-24s | %-26s | %5.1f%% | %5.1f%% | %4.1f%% | %7.2f | %12d\n",
                        sc.name, st.name, exact_pct, ghost_pct, plc_pct, snr_db, max_click);
        }
    }
}

void run_clock_drift_and_asrc_torture() {
    using namespace ulac::sync;

    std::printf("\n=== 600-SECOND CLOCK DRIFT TORTURE (600,000 x 1ms frames) ===\n");
    std::printf("Scenario                       | Underrun | Overrun | LockTime(s) | FinalPPM | Err(ppm) | Fill(smp)\n");
    std::printf("-------------------------------+----------+---------+-------------+----------+----------+----------\n");

    struct DriftCase {
        const char        *name;
        ulac_buffer_mode_t mode;
        int32_t            drift_ppm;
        uint32_t           jitter_max_us;
        uint32_t           target_smp;
    };

    const DriftCase cases[] = {
        { "+100 ppm Locked (3.0ms)",      ULAC_BUFFER_LOCKED,   100,  0u,    144u },
        { "-100 ppm Locked (3.0ms)",      ULAC_BUFFER_LOCKED,  -100,  0u,    144u },
        { "+50 ppm + Wi-Fi Jitter (Adp)", ULAC_BUFFER_ADAPTIVE,  50,  5000u, 144u }
    };

    std::vector<int32_t> frame(48, 0), out(48, 0);
    for (const auto &dc : cases) {
        PlayoutBuffer pb;
        pb.configure(1u, 48u, 24u, dc.mode, dc.target_smp, 96u, 960u, false);

        uint64_t tx_acc = 0u;
        const uint64_t tx_step = ppm_to_step_q32(dc.drift_ppm);
        uint64_t rng = 0xCAFE1234ULL;
        int lock_ms = -1;

        for (int ms = 0; ms < 600000; ++ms) {
            tx_acc += tx_step;
            uint32_t jit = 0u;
            if (dc.jitter_max_us > 0u) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                jit = static_cast<uint32_t>((rng >> 32) % dc.jitter_max_us);
            }
            while (tx_acc >= kUnitStepQ32) {
                tx_acc -= kUnitStepQ32;
                const int32_t sub_q8 = static_cast<int32_t>((tx_acc * 48ULL) >> 24);
                pb.push_frame(frame.data(), jit, sub_q8);
            }
            pb.pull_frame(out.data());
            if (lock_ms < 0 && ms > 200 && std::abs(pb.pll_integrator_ppm() - dc.drift_ppm) <= 1) {
                lock_ms = ms;
            }
        }
        const double integ_ppm = (static_cast<double>(pb.pll_integrator_q32()) * 1e6) /
                                 static_cast<double>(kUnitStepQ32);
        std::printf("%-30s | %8llu | %7llu | %11.2f | %+8.3f | %8.4f | %9u\n",
                    dc.name,
                    static_cast<unsigned long long>(pb.stats().underruns),
                    static_cast<unsigned long long>(pb.stats().overruns),
                    (lock_ms >= 0) ? (lock_ms / 1000.0) : -1.0,
                    integ_ppm,
                    std::fabs(integ_ppm - dc.drift_ppm),
                    pb.stats().current_fill_samples);
    }

    /* Q32.32 ASRC THD+N / SNR on 1 kHz and 18 kHz sine at +100 ppm */
    std::printf("\n=== Q32.32 POLYPHASE SIMD ASRC AUDIO QUALITY (+100 ppm, 24-bit 48kHz) ===\n");
    const double freqs[2] = { 1000.0, 18000.0 };
    for (double fhz : freqs) {
        PolyphaseAsrc asrc;
        asrc.configure(1u, 24u, false);
        const uint64_t step_q = ppm_to_step_q32(100);
        asrc.set_step_q32(step_q);
        const double step_d = static_cast<double>(step_q) / static_cast<double>(kUnitStepQ32);

        constexpr uint32_t kInLen  = 4200u;
        constexpr uint32_t kOutLen = 4096u;
        std::vector<int32_t> in_s(kInLen), out_s(kOutLen, 0);
        const double amp = 6000000.0;
        for (uint32_t i = 0u; i < kInLen; ++i) {
            in_s[i] = static_cast<int32_t>(std::llround(amp * std::sin(2.0 * 3.14159265358979323846 * fhz * i / 48000.0)));
        }
        uint32_t prod = 0u;
        asrc.process_planar(in_s.data(), kInLen, kInLen, out_s.data(), kOutLen, kOutLen, &prod);

        /* Exact least-squares fundamental fit (THD+N) over steady-state region [64 .. prod-64) */
        double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
        for (uint32_t n = 64u; n + 64u < prod; ++n) {
            const double ang = 2.0 * 3.14159265358979323846 * fhz * (n * step_d) / 48000.0;
            const double s = std::sin(ang), c = std::cos(ang), y = static_cast<double>(out_s[n]);
            ss += s * s; cc += c * c; sc += s * c; ys += y * s; yc += y * c;
        }
        const double det = ss * cc - sc * sc;
        const double a = (ys * cc - yc * sc) / det;
        const double b = (ss * yc - sc * ys) / det;
        double fund_p = 0.0, err_p = 0.0;
        for (uint32_t n = 64u; n + 64u < prod; ++n) {
            const double ang = 2.0 * 3.14159265358979323846 * fhz * (n * step_d) / 48000.0;
            const double f = a * std::sin(ang) + b * std::cos(ang);
            const double e = static_cast<double>(out_s[n]) - f;
            fund_p += f * f;
            err_p  += e * e;
        }
        const double thdn_db = 10.0 * std::log10(fund_p / std::max(err_p, 1e-12));
        std::printf("ASRC %5.0f Hz sine (+100 ppm): THD+N / SNR = %.2f dB\n", fhz, thdn_db);
    }
}

void run_dynamic_abr_and_avsync_verification() {
    using namespace ulac::sync;

    /* 30-second 4-phase dynamic network profile (100 ms feedback cadence = 300 ticks) */
    std::printf("\n=== 30-SECOND DYNAMIC ADAPTIVE QUALITY (AIMD) + ADAPTIVE BUFFER ===\n");
    std::printf("Phase (time)                     | Profile | FEC%% | Ghost | TargetBuf(ms) | Underruns\n");
    std::printf("---------------------------------+---------+------+-------+---------------+----------\n");

    AbrController abr;
    abr.configure(ULAC_QUALITY_ADAPTIVE);
    PlayoutBuffer pb;
    pb.configure(2u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 144u, 96u, 1440u, false);
    std::vector<int32_t> frame(2 * 48, 1000), out(2 * 48, 0);

    struct Phase { const char *name; int start_s; int end_s; uint16_t loss_q16; uint16_t burst; uint16_t jit_us; };
    const Phase phases[] = {
        { "1. Clean Ethernet (0-7s)",      0,  7,    0u, 0u,   200u },
        { "2. Wi-Fi Congestion (7-15s)",   7, 15, 2621u, 3u,  6000u },
        { "3. Severe Storm (15-22s)",     15, 22, 9830u, 6u, 14000u },
        { "4. Recovery Clean (22-30s)",   22, 30,    0u, 0u,   300u }
    };

    for (const auto &ph : phases) {
        AbrDecision last_dec{};
        for (int s = ph.start_s; s < ph.end_s; ++s) {
            for (int tick = 0; tick < 10; ++tick) {
                for (int ms = 0; ms < 100; ++ms) {
                    pb.push_frame(frame.data(), ph.jit_us);
                    pb.pull_frame(out.data());
                }
                ChronoFeedback fb{};
                fb.pre_fec_loss_q16        = ph.loss_q16;
                fb.post_fec_loss_q16       = (ph.loss_q16 > 5000u) ? 655u : 0u;
                fb.max_burst_len           = ph.burst;
                fb.jitter_p99_us           = ph.jit_us;
                fb.min_rtt_us              = 1200u;
                fb.buffer_headroom_samples = static_cast<int32_t>(pb.fill_samples()) - 96;
                last_dec = abr.on_feedback(fb);
            }
        }
        std::printf("%-32s |   L%u    | %3u%% | %-5s | %11.2f   | %9llu\n",
                    ph.name,
                    static_cast<unsigned>(last_dec.profile),
                    static_cast<unsigned>(last_dec.fec_overhead_pct),
                    last_dec.enable_ghost ? "ON" : "OFF",
                    static_cast<double>(pb.target_delay_samples()) / 48.0,
                    static_cast<unsigned long long>(pb.stats().underruns));
    }

    /* ChronoAnchor PTP-Lite + A/V Sync under 15 ms asymmetric Wi-Fi queue spikes */
    std::printf("\n=== CHRONOANCHOR PTP-LITE & A/V ALIGNMENT (Asymmetric Wi-Fi Jitter <= 15ms) ===\n");
    ChronoAvSync av;
    av.configure(2u, 48000u);
    const int64_t true_off = 500000000LL; /* 500 ms clock offset */
    uint64_t rng = 0xABCD9876ULL;
    for (int i = 0; i < 64; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int64_t t1 = 1000000000LL + i * 20000000LL;
        /* Asymmetric forward queue spike up to 15 ms; 10% of probes see clean queue */
        const int64_t asym_q = ((i % 10) == 0) ? 0LL : static_cast<int64_t>((rng >> 32) % 15000000ULL);
        const int64_t t2 = t1 + 400000LL + asym_q + true_off;
        const int64_t t3 = t2 + 25000LL;
        const int64_t t4 = t3 + 400000LL - true_off;
        av.update_ptp_exchange(t1, t2, t3, t4);
    }
    const int64_t off_err_us = std::llabs(av.clock_offset_ns() - true_off) / 1000LL;
    std::printf("PTP-Lite clock_offset_ns error (under 15ms asym Wi-Fi jitter): %lld us (min_rtt=%lld us)\n",
                static_cast<long long>(off_err_us),
                static_cast<long long>(av.min_rtt_ns() / 1000LL));

    const int64_t vid_lats[2] = { 33333000LL, 85000000LL };
    for (int64_t vlat : vid_lats) {
        const uint32_t buf_smp = 96u;
        const int64_t audio_pipe_ns = static_cast<int64_t>((static_cast<uint64_t>(buf_smp + kAsrcGroupDelay) * 1000000000ULL) / 48000ULL);
        av.set_video_render_latency_ns(vlat, audio_pipe_ns);
        const int64_t actual = av.compute_actual_playout_pts_ns(static_cast<uint64_t>(true_off + 2000000000LL), buf_smp, true);
        const int64_t target = 2000000000LL + vlat;
        const int64_t av_err_ns = std::llabs(actual - target);
        std::printf("VideoLatency=%.3f ms -> av_delay=%u smp, A/V sync error = %.2f us (<= 20.8 us target)\n",
                    vlat / 1e6, av.av_delay_samples(), av_err_ns / 1000.0);
    }
}

void run_stage3_timing_benchmark() {
    using namespace ulac::test;

    std::printf("\n=== STAGE 3 TIMING (DSP v1.2 O(1) LPC, 1T vs 4T, N=48 = 1ms frame, 24-bit) ===\n");
    std::printf("Workload                             | Encode (us) | Decode (us) | Total (us) | %% of 1ms\n");
    std::printf("-------------------------------------+-------------+-------------+------------+---------\n");

    struct BenchCfg { const char *label; SignalType sig; uint16_t ch; uint8_t prof; uint8_t threads; int iters; };
    const BenchCfg cfgs[] = {
        { "32ch  DSP v1.2 L0 (1T StudioMix)",  SignalType::StudioHarmonicMix, 32u,  ULAC_PROFILE_L0, 1u, 2000 },
        { "32ch  DSP v1.2 L2 (1T StudioMix)",  SignalType::StudioHarmonicMix, 32u,  ULAC_PROFILE_L2, 1u, 2000 },
        { "256ch DSP v1.2 L0 (1T Mix40Gate)",  SignalType::Mix256Gated40,     256u, ULAC_PROFILE_L0, 1u, 400  },
        { "256ch DSP v1.2 L2 (1T Mix40Gate)",  SignalType::Mix256Gated40,     256u, ULAC_PROFILE_L2, 1u, 400  },
        { "256ch DSP v1.2 L0 (4T Mix40Gate)",  SignalType::Mix256Gated40,     256u, ULAC_PROFILE_L0, 4u, 400  },
        { "256ch DSP v1.2 L2 (4T Mix40Gate)",  SignalType::Mix256Gated40,     256u, ULAC_PROFILE_L2, 4u, 400  }
    };

    for (const auto &b : cfgs) {
        const auto pcm = generate_signal(b.sig, b.ch, 48u, 24u, 2u);
        ulac_config_t cfg{};
        cfg.num_channels  = b.ch;
        cfg.frame_size    = 48u;
        cfg.bit_depth     = 24u;
        cfg.tile_size     = 16u;
        cfg.qmode         = ULAC_QMODE_PROFILE;
        cfg.profile       = b.prof;
        cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;
        cfg.num_threads   = b.threads;

        std::vector<uint8_t> bitbuf(ulac_max_encoded_size(&cfg));
        std::vector<int32_t> dec(pcm.size(), 0);
        size_t enc_sz = 0u;

        for (int i = 0; i < 20; ++i) {
            ulac_encode_superframe(&cfg, pcm.data(), bitbuf.data(), bitbuf.size(), &enc_sz, nullptr);
            ulac_decode_superframe(bitbuf.data(), enc_sz, dec.data(), dec.size(), nullptr);
        }

        const auto t0 = Clock::now();
        for (int i = 0; i < b.iters; ++i) {
            ulac_encode_superframe(&cfg, pcm.data(), bitbuf.data(), bitbuf.size(), &enc_sz, nullptr);
        }
        const auto t1 = Clock::now();
        for (int i = 0; i < b.iters; ++i) {
            ulac_decode_superframe(bitbuf.data(), enc_sz, dec.data(), dec.size(), nullptr);
        }
        const auto t2 = Clock::now();

        const double enc_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / b.iters;
        const double dec_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / b.iters;
        std::printf("%-36s | %11.2f | %11.2f | %10.2f | %7.2f%%\n",
                    b.label, enc_us, dec_us, enc_us + dec_us, (enc_us + dec_us) / 10.0);
    }
}

} /* namespace */

int main() {
    run_sha256_verification();
    run_dsp_v12_profile_table();
    run_crn_gilbert_elliott_torture();
    run_clock_drift_and_asrc_torture();
    run_dynamic_abr_and_avsync_verification();
    run_stage3_timing_benchmark();
    return 0;
}
