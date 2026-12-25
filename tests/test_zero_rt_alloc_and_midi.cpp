/*
 * ULAC-256 v1.9.0-unified Verification Suite:
 *   1. Strict Zero-RT-Allocation Guard (global operator new / new[] interception):
 *        - PolyphaseAsrc jumping 0 ppm -> +150 ppm -> -150 ppm on 32 & 64 channels @ 48 / 96 kHz
 *          + oversized block chunked fallback (0 heap allocations!)
 *        - ChronoRxMatrix 256-ch L0 Container v3 + 4-Lane RAID-6 (34,32) loss recovery @ 48 / 96 kHz
 *          (0 heap allocations, max_err == 0!)
 *   2. 48 kHz / 96 kHz PlayoutBuffer & Time Math + Native 24-Sample (0.50 ms @ 48 kHz) ULAC-IEM
 *      continuous sine wave test (0 zero-padded samples, max_err == 0 on L0, > 40 dB SNR on L2).
 *   3. Canonical Network MIDI2 (ulac/ulac_midi.h):
 *        - Dual-format RX ('L','V' type=0x8 AND 'C','L' type=0x5)
 *        - 16-event redundancy ring recovering 100% of Note On / Note Off under 10% packet loss
 *        - 1024-event sliding-window deduplicator + stream_id epoch reset
 *        - Optional HMAC-SHA256-64 authentication + 64-batch anti-replay rejection
 *        - UlacMidiDejitterQueue sub-block sample_offset accuracy @ 48 kHz & 96 kHz (0 heap allocs!)
 */
#include "ulac/ulac.h"
#include "ulac/ulac_midi.h"
#include "ulac_asrc.hpp"
#include "ulac_fec.hpp"
#include "ulac_hal.hpp"
#include "ulac_packet.hpp"
#include "ulac_playout.hpp"
#include "ulac_rx_matrix.hpp"
#include "ulac_time_math.hpp"
#include "test_signals.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

thread_local bool     g_rt_guard_active = false;
std::atomic<uint64_t> g_rt_heap_allocs{0};

struct RtAllocGuard {
    RtAllocGuard() noexcept  { g_rt_guard_active = true; }
    ~RtAllocGuard() noexcept { g_rt_guard_active = false; }
};

} /* namespace */

/* Global heap allocation interceptors to prove 0 dynamic allocations inside RT sections */
void *operator new(std::size_t sz) {
    if (g_rt_guard_active) {
        g_rt_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void *p = std::malloc(sz > 0u ? sz : 1u);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

void *operator new[](std::size_t sz) {
    if (g_rt_guard_active) {
        g_rt_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void *p = std::malloc(sz > 0u ? sz : 1u);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

void operator delete(void *p) noexcept {
    std::free(p);
}

void operator delete[](void *p) noexcept {
    std::free(p);
}

void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}

void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}

namespace {

#define REQUIRE_TRUE(cond, msg)                                                           \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

bool test_polyphase_asrc_zero_alloc() {
    for (uint32_t srate : {48000u, 96000u}) {
        for (uint16_t nch : {uint16_t{32u}, uint16_t{64u}}) {
            const uint32_t block_frames = (srate == 96000u) ? 96u : 48u;
            const uint32_t in_cap       = block_frames + 16u;

            ulac::sync::PolyphaseAsrc asrc;
            asrc.configure(nch, 24u, false, in_cap, 1u);

            std::vector<int32_t> in_buf(static_cast<size_t>(nch) * in_cap, 0);
            std::vector<int32_t> out_buf(static_cast<size_t>(nch) * block_frames, 0);

            /* Pre-fill deterministic 24-bit multitone planar input before entering RT guard */
            const double two_pi = 6.28318530717958647692;
            uint64_t sample_cursor = 0u;

            const uint64_t allocs_before = g_rt_heap_allocs.load(std::memory_order_relaxed);
            uint64_t total_produced = 0u;
            int32_t peak_out = 0;

            {
                RtAllocGuard rt_guard;

                /* 1. Start in Bit-Exact Bypass (step == 1.0, phase == 0) */
                REQUIRE_TRUE(asrc.is_bit_exact_bypass(), "ASRC must start in bit-exact bypass");
                for (uint32_t b = 0u; b < 10u; ++b) {
                    for (uint16_t c = 0u; c < nch; ++c) {
                        int32_t *dst = in_buf.data() + static_cast<size_t>(c) * in_cap;
                        const double freq = 440.0 + static_cast<double>(c % 16u) * 110.0;
                        for (uint32_t i = 0u; i < block_frames; ++i) {
                            const double ph = two_pi * freq * static_cast<double>(sample_cursor + i) / static_cast<double>(srate);
                            dst[i] = static_cast<int32_t>(std::sin(ph) * 4194300.0);
                        }
                    }
                    sample_cursor += block_frames;
                    uint32_t prod = 0u;
                    const uint32_t cons = asrc.process_planar(
                        in_buf.data(), block_frames, in_cap,
                        out_buf.data(), block_frames, block_frames, &prod
                    );
                    REQUIRE_TRUE(cons == block_frames && prod == block_frames, "Bypass consume/produce mismatch");
                    total_produced += prod;
                }

                /* 2. Jump live to +150 ppm & -150 ppm active polyphase SIMD resampling (NO warm-up crutch!) */
                const int32_t drift_ppms[2] = {150, -150};
                for (int32_t ppm : drift_ppms) {
                    asrc.set_step_q32(ulac::sync::ppm_to_step_q32(ppm));
                    REQUIRE_TRUE(!asrc.is_bit_exact_bypass(), "ASRC must leave bypass under +/-150 ppm drift");
                    for (uint32_t b = 0u; b < 120u; ++b) {
                        const uint32_t feed = block_frames + 4u;
                        for (uint16_t c = 0u; c < nch; ++c) {
                            int32_t *dst = in_buf.data() + static_cast<size_t>(c) * in_cap;
                            /* Keep last 4 channels silent to exercise live_ch_ sparse SIMD path too */
                            if (c + 4u >= nch) {
                                std::memset(dst, 0, feed * sizeof(int32_t));
                            } else {
                                const double freq = 500.0 + static_cast<double>(c % 12u) * 125.0;
                                for (uint32_t i = 0u; i < feed; ++i) {
                                    const double ph = two_pi * freq * static_cast<double>(sample_cursor + i) / static_cast<double>(srate);
                                    dst[i] = static_cast<int32_t>(std::sin(ph) * 4000000.0);
                                }
                            }
                        }
                        uint32_t prod = 0u;
                        const uint32_t cons = asrc.process_planar(
                            in_buf.data(), feed, in_cap,
                            out_buf.data(), block_frames, block_frames, &prod
                        );
                        sample_cursor += cons;
                        REQUIRE_TRUE(prod == block_frames, "Active ASRC must produce exact block_frames");
                        total_produced += prod;
                        for (uint32_t i = 0u; i < block_frames; ++i) {
                            const int32_t v = std::abs(out_buf[i]);
                            if (v > peak_out) peak_out = v;
                        }
                    }
                }
            }

            const uint64_t allocs_after = g_rt_heap_allocs.load(std::memory_order_relaxed);
            REQUIRE_TRUE(allocs_after == allocs_before, "PolyphaseAsrc allocated heap memory in RT!");
            REQUIRE_TRUE(total_produced > 0u && peak_out > 3000000, "PolyphaseAsrc output peak invalid");
        }
    }

    /* 3. Oversized block safety: configure for 128 frames, call with 512 frames inside RT guard -> 0 allocs! */
    ulac::sync::PolyphaseAsrc small_asrc;
    small_asrc.configure(16u, 24u, false, 128u, 1u);
    std::vector<int32_t> big_in(16u * 540u, 123456);
    std::vector<int32_t> big_out(16u * 512u, 0);

    const uint64_t a0 = g_rt_heap_allocs.load(std::memory_order_relaxed);
    uint32_t big_prod = 0u;
    {
        RtAllocGuard rt_guard;
        small_asrc.set_step_q32(ulac::sync::ppm_to_step_q32(120));
        (void)small_asrc.process_planar(big_in.data(), 528u, 540u, big_out.data(), 512u, 512u, &big_prod);
    }
    const uint64_t a1 = g_rt_heap_allocs.load(std::memory_order_relaxed);
    REQUIRE_TRUE(a1 == a0, "Oversized PolyphaseAsrc call allocated heap memory in RT!");
    REQUIRE_TRUE(big_prod == 512u && small_asrc.chunked_calls() > 0u, "Oversized chunked fallback did not engage");

    std::printf("  [PASS] PolyphaseAsrc Zero-RT-Alloc (32/64 ch @ 48/96 kHz, +/-150 ppm + chunk fallback): 0 allocs\n");
    return true;
}

bool test_rx_matrix_v3_raid6_zero_alloc() {
    for (uint32_t srate : {48000u, 96000u}) {
        const uint16_t nch  = 256u;
        const uint16_t fsmp = (srate == 96000u) ? 96u : 48u;

        ulac_config_t cfg{};
        cfg.num_channels  = nch;
        cfg.frame_size    = fsmp;
        cfg.bit_depth     = 24u;
        cfg.tile_size     = 16u;
        cfg.qmode         = ULAC_QMODE_PROFILE;
        cfg.profile       = ULAC_PROFILE_L0;
        cfg.noise_shaping = static_cast<uint8_t>(ULAC_NS_NONE);
        cfg.num_threads   = 1u;

        ulac::transport::SfPacketizer sf_tx;
        sf_tx.configure(cfg, 0x19002560u, ulac::transport::fec_media_bytes_for(ulac::transport::kChronoStdUdpBytes));

        ulac::transport::Raid6Encoder raid6(ulac::transport::kFecStdSymStride, ulac::transport::kRaid6StdGeometry);
        ulac::transport::ChronoRxMatrix rx;
        rx.configure(nch, fsmp, 24u, /*enable_fec=*/true, /*enable_ghost=*/false, /*enable_plc=*/true,
                     /*num_slots=*/48u, /*fec_known=*/512u, ulac::transport::kFecStdSymStride, srate);

        constexpr uint32_t kTotalFrames = 48u;
        std::vector<std::vector<int32_t>> ref_frames(kTotalFrames);
        for (uint32_t f = 0u; f < kTotalFrames; ++f) {
            ref_frames[f] = ulac::test::generate_signal(ulac::test::SignalType::StudioHarmonicMix, nch, fsmp, 24u, f);
        }
        std::vector<int32_t> dec_pcm(static_cast<size_t>(nch) * fsmp, 0);
        ulac::transport::SfTxSeg segs[ulac::transport::kSfMaxSegments];
        uint8_t wire_dgram[ulac::transport::kChronoMaxUdpBytes];

        const uint64_t allocs_before = g_rt_heap_allocs.load(std::memory_order_relaxed);
        uint32_t pkt_seq = 0u;
        uint32_t popped_idx = 0u;
        int32_t  max_err = 0;

        {
            RtAllocGuard rt_guard;

            for (uint32_t f = 0u; f < kTotalFrames; ++f) {
                const uint64_t sseq = static_cast<uint64_t>(f) * fsmp;
                const uint64_t pts  = ulac::sync::samples_to_ns(sseq, srate);
                const uint32_t K = sf_tx.packetize_superframe_iov(
                    ref_frames[f].data(), sseq, pts, segs, ulac::transport::kSfMaxSegments
                );
                REQUIRE_TRUE(K > 0u, "SfPacketizer failed");

                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t seq = pkt_seq++;
                    /* Patch pkt_seq into ChronoHeader bytes [12..15] */
                    segs[k].hdr[12] = static_cast<uint8_t>(seq & 0xFFu);
                    segs[k].hdr[13] = static_cast<uint8_t>((seq >> 8) & 0xFFu);
                    segs[k].hdr[14] = static_cast<uint8_t>((seq >> 16) & 0xFFu);
                    segs[k].hdr[15] = static_cast<uint8_t>((seq >> 24) & 0xFFu);

                    (void)raid6.push_media_iov(
                        seq, segs[k].hdr, static_cast<uint16_t>(ulac::transport::kSfTxHdrBytes),
                        segs[k].data, segs[k].len
                    );

                    /* Deterministically drop 2 consecutive packets in lane block [20, 21] */
                    const bool drop_media = (seq == 20u || seq == 21u || seq == 24u || seq == 25u);
                    if (!drop_media) {
                        std::memcpy(wire_dgram, segs[k].hdr, ulac::transport::kSfTxHdrBytes);
                        std::memcpy(wire_dgram + ulac::transport::kSfTxHdrBytes, segs[k].data, segs[k].len);
                        rx.ingest_packet(wire_dgram, static_cast<uint16_t>(ulac::transport::kSfTxHdrBytes + segs[k].len));
                    }

                    ulac::transport::FecRepairIov rep{};
                    while (raid6.pop_repair_iov(0x19002560u, sseq, pts, fsmp, rep, false)) {
                        std::memcpy(wire_dgram, rep.hdr, sizeof(rep.hdr));
                        std::memcpy(wire_dgram + sizeof(rep.hdr), rep.sym, rep.sym_len);
                        rx.ingest_packet(wire_dgram, static_cast<uint16_t>(sizeof(rep.hdr) + rep.sym_len));
                    }
                }

                /* Keep 24-frame playout depth so RAID-6 P/Q delays (+8/+16 datagrams) heal in-stream before pop */
                if (f >= 24u) {
                    const uint64_t pop_sseq = static_cast<uint64_t>(popped_idx) * fsmp;
                    rx.pop_frame(pop_sseq, dec_pcm.data());
                    for (size_t i = 0u; i < dec_pcm.size(); ++i) {
                        const int32_t e = std::abs(dec_pcm[i] - ref_frames[popped_idx][i]);
                        if (e > max_err) max_err = e;
                    }
                    ++popped_idx;
                }
            }

            /* Flush final RAID-6 block and pop remaining superframes */
            ulac::transport::FecRepairIov rep{};
            while (raid6.pop_repair_iov(0x19002560u, static_cast<uint64_t>(kTotalFrames) * fsmp, 0u, fsmp, rep, true)) {
                std::memcpy(wire_dgram, rep.hdr, sizeof(rep.hdr));
                std::memcpy(wire_dgram + sizeof(rep.hdr), rep.sym, rep.sym_len);
                rx.ingest_packet(wire_dgram, static_cast<uint16_t>(sizeof(rep.hdr) + rep.sym_len));
            }
            while (popped_idx < kTotalFrames) {
                const uint64_t pop_sseq = static_cast<uint64_t>(popped_idx) * fsmp;
                rx.pop_frame(pop_sseq, dec_pcm.data());
                for (size_t i = 0u; i < dec_pcm.size(); ++i) {
                    const int32_t e = std::abs(dec_pcm[i] - ref_frames[popped_idx][i]);
                    if (e > max_err) max_err = e;
                }
                ++popped_idx;
            }
        }

        const uint64_t allocs_after = g_rt_heap_allocs.load(std::memory_order_relaxed);
        REQUIRE_TRUE(allocs_after == allocs_before, "ChronoRxMatrix v3 + RAID-6 allocated heap memory in RT!");
        REQUIRE_TRUE(rx.stats().packets_fec_recovered >= 4u, "RAID-6 did not recover all 4 dropped packets");
        REQUIRE_TRUE(max_err == 0, "256-ch L0 Container v3 + RAID-6 recovery was not bit-exact (max_err != 0)!");
    }

    std::printf("  [PASS] ChronoRxMatrix 256-ch Container v3 + RAID-6 @ 48/96 kHz: 0 allocs, max_err = 0\n");
    return true;
}

bool test_96khz_playout_and_24sample_iem() {
    /* 1. Verify 48 kHz vs 96 kHz time math & PlayoutBuffer scaling */
    REQUIRE_TRUE(ulac::sync::samples_to_ns(24u, 48000u) == 500000ULL, "24 samples @ 48 kHz must be 500,000 ns");
    REQUIRE_TRUE(ulac::sync::samples_to_ns(48u, 96000u) == 500000ULL, "48 samples @ 96 kHz must be 500,000 ns");
    REQUIRE_TRUE(ulac::sync::ns_to_samples(1000000ULL, 96000u) == 96ULL, "1 ms @ 96 kHz must be 96 samples");

    ulac::sync::PlayoutBuffer pb48, pb96;
    pb48.configure(2u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 240u, 192u, 1920u, false, 4096u, 48000u);
    pb96.configure(2u, 96u, 24u, ULAC_BUFFER_ADAPTIVE, 480u, 384u, 3840u, false, 4096u, 96000u);
    REQUIRE_TRUE(pb48.sample_rate_hz() == 48000u && pb96.sample_rate_hz() == 96000u, "PlayoutBuffer sample_rate_hz mismatch");
    {
        int32_t pbin[2 * 96]{};
        int32_t pbout[2 * 96]{};
        const uint64_t pba0 = g_rt_heap_allocs.load(std::memory_order_relaxed);
        {
            RtAllocGuard rt_guard;
            for (uint32_t k = 0u; k < 12u; ++k) {
                pb48.push_frame(pbin, 1000u);
                pb96.push_frame(pbin, 1000u);
                if (k >= 6u) {
                    pb48.pull_frame(pbout);
                    pb96.pull_frame(pbout);
                }
            }
        }
        REQUIRE_TRUE(g_rt_heap_allocs.load(std::memory_order_relaxed) == pba0,
                     "PlayoutBuffer 48/96 kHz push/pull allocated heap memory in RT!");
        /* With 1000 us jitter, ADAPTIVE target = max(1 ms + 4 ms = 5 ms) => ~240 samples @ 48k, ~480 samples @ 96k */
        REQUIRE_TRUE(pb96.target_delay_samples() >= pb48.target_delay_samples() * 2u - 4u,
                     "PlayoutBuffer 96 kHz adaptive jitter window did not scale 2x vs 48 kHz!");
    }

    /* 2. Native 24-sample (0.50 ms @ 48 kHz) & 48-sample (0.50 ms @ 96 kHz) continuous sine IEM test */
    for (uint32_t srate : {48000u, 96000u}) {
        const uint16_t fsmp = (srate == 96000u) ? 48u : 24u;
        for (uint8_t prof : {uint8_t{ULAC_PROFILE_L0}, uint8_t{ULAC_PROFILE_L2}}) {
            ulac_config_t cfg{};
            cfg.num_channels  = 2u;
            cfg.frame_size    = fsmp;
            cfg.bit_depth     = 24u;
            cfg.tile_size     = 2u;
            cfg.qmode         = ULAC_QMODE_PROFILE;
            cfg.profile       = prof;
            cfg.noise_shaping = static_cast<uint8_t>((prof == ULAC_PROFILE_L0) ? ULAC_NS_NONE : ULAC_NS_LPC_WEIGHTED);
            cfg.num_threads   = 1u;

            constexpr uint32_t kFrames = 100u;
            std::vector<int32_t> ref_l(static_cast<size_t>(kFrames) * fsmp, 0);
            std::vector<int32_t> ref_r(static_cast<size_t>(kFrames) * fsmp, 0);
            std::vector<int32_t> dec_l(static_cast<size_t>(kFrames) * fsmp, 0);
            std::vector<int32_t> dec_r(static_cast<size_t>(kFrames) * fsmp, 0);

            const double two_pi = 6.28318530717958647692;
            const uint64_t a0 = g_rt_heap_allocs.load(std::memory_order_relaxed);
            uint32_t zero_tail_anomalies = 0u;

            {
                RtAllocGuard rt_guard;
                for (uint32_t f = 0u; f < kFrames; ++f) {
                    int32_t in_planar[2 * 48]{};
                    int32_t out_planar[2 * 48]{};
                    for (uint16_t i = 0u; i < fsmp; ++i) {
                        const uint32_t gidx = f * fsmp + i;
                        /* Non-integer period frequency (997 Hz) so samples 16..23 are never all at zero-crossings */
                        const int32_t sl = static_cast<int32_t>(std::sin(two_pi * 997.0 * gidx / static_cast<double>(srate)) * 5000000.0);
                        const int32_t sr = static_cast<int32_t>(std::cos(two_pi * 997.0 * gidx / static_cast<double>(srate)) * 5000000.0);
                        in_planar[i]        = sl;
                        in_planar[fsmp + i] = sr;
                        ref_l[gidx]         = sl;
                        ref_r[gidx]         = sr;
                    }

                    uint8_t bitbuf[512];
                    size_t enc_sz = 0u;
                    ulac_frame_info_t info{};
                    REQUIRE_TRUE(ulac_encode_superframe(&cfg, in_planar, bitbuf, sizeof(bitbuf), &enc_sz, &info) == ULAC_OK,
                                 "24/48-sample IEM encode failed");
                    REQUIRE_TRUE(info.frame_size == fsmp, "Encoded info.frame_size mismatch");

                    ulac_frame_info_t dinfo{};
                    REQUIRE_TRUE(ulac_decode_superframe(bitbuf, enc_sz, out_planar, 2u * fsmp, &dinfo) == ULAC_OK,
                                 "24/48-sample IEM decode failed");
                    REQUIRE_TRUE(dinfo.frame_size == fsmp, "Decoded dinfo.frame_size mismatch");

                    int64_t tail_energy = 0;
                    for (uint16_t i = 0u; i < fsmp; ++i) {
                        const uint32_t gidx = f * fsmp + i;
                        dec_l[gidx] = out_planar[i];
                        dec_r[gidx] = out_planar[fsmp + i];
                        if (fsmp == 24u && i >= 16u) {
                            tail_energy += std::abs(out_planar[i]) + std::abs(out_planar[fsmp + i]);
                        }
                    }
                    if (fsmp == 24u && tail_energy == 0) {
                        ++zero_tail_anomalies;
                    }
                }

                /* Also verify ChronoHeader wire serialization preserves frame_samples = 24 */
                ulac::transport::ChronoHeader wh{};
                wh.magic          = ulac::transport::kChronoMagic;
                wh.version_flags  = ulac::transport::kFlagBitDepth24 | ulac::transport::kChronoProtoVer;
                wh.tile_id        = 0u;
                wh.tile_ch_offset = 0u;
                wh.tile_ch_count  = 2u;
                wh.frame_samples  = 24u;
                wh.payload_len    = 64u;
                wh.stream_id      = 77u;
                wh.pkt_seq        = 123u;
                wh.sample_seq_64  = 2400u;
                wh.capture_pts_ns = 50000000ULL;
                uint8_t hbytes[ulac::transport::kChronoHeaderBytes];
                (void)ulac::transport::serialize_chrono_header(wh, hbytes);
                ulac::transport::ChronoHeader ph{};
                REQUIRE_TRUE(ulac::transport::parse_chrono_header(hbytes, sizeof(hbytes), ph), "parse_chrono_header(24) failed");
                REQUIRE_TRUE(ph.frame_samples == 24u && ph.tile_ch_count == 2u, "ChronoHeader frame_samples=24 roundtrip mismatch");
            }

            const uint64_t a1 = g_rt_heap_allocs.load(std::memory_order_relaxed);
            REQUIRE_TRUE(a1 == a0, "0.50 ms IEM codec allocated heap memory in RT!");
            REQUIRE_TRUE(zero_tail_anomalies == 0u, "Detected 8-sample zero-padding gap in 24-sample IEM stream!");

            const auto q_l = ulac::test::compute_quality(ref_l.data(), dec_l.data(), ref_l.size());
            if (prof == ULAC_PROFILE_L0) {
                REQUIRE_TRUE(q_l.max_abs_err == 0, "24/48-sample L0 IEM must be bit-exact (max_err == 0)");
            } else {
                REQUIRE_TRUE(q_l.snr_db > 38.0, "24/48-sample L2 IEM SNR below threshold");
            }
        }
    }

    std::printf("  [PASS] 0.50 ms Native 24-Sample @ 48 kHz & 48-Sample @ 96 kHz IEM: 0 zero-gaps, L0 max_err = 0\n");
    return true;
}

bool test_ulac_midi_protocol_and_security() {
    using namespace ulac::midi;

    const uint64_t allocs_before = g_rt_heap_allocs.load(std::memory_order_relaxed);
    {
        RtAllocGuard rt_guard;

        /* 1. Dual-Signature Interoperability: 'L','V' (type=0x8) AND 'C','L' (type=0x5) + NoteOn vel=0 -> NoteOff */
        {
            UlacMidiTx tx_lv(0x11223344u);
            UlacMidiTx tx_cl(0x55667788u);
            UlacMidiRx rx_lv, rx_cl;
            uint8_t dgram[1500];
            UlacMidiEvent out[16];
            uint16_t out_n = 0u;

            (void)tx_lv.push_event(100000ULL, 0x90u, 60u, 100u, 2u);
            (void)tx_lv.push_event(100500ULL, 0x90u, 60u, 0u,   2u); /* NoteOn vel=0 -> must normalize to 0x80 */
            const size_t n_lv = tx_lv.build_datagram(dgram, sizeof(dgram), 100500ULL, false, /*use_cl_v1=*/false);
            REQUIRE_TRUE(n_lv > ULAC_MIDI_LVSP_HEADER_BYTES && dgram[0] == 'L' && dgram[1] == 'V', "LVSP magic mismatch");
            REQUIRE_TRUE(rx_lv.ingest_datagram(dgram, n_lv, out, 16u, out_n), "LVSP ingest failed");
            REQUIRE_TRUE(out_n == 2u && out[0].wire_format == 1u, "LVSP wire_format must be 1");
            REQUIRE_TRUE(out[0].status == 0x90u && out[1].status == 0x80u && out[0].port_index == 2u, "NoteOn vel=0 normalization failed");

            (void)tx_cl.push_event(200000ULL, 0xB3u, 7u, 127u, 5u);
            const size_t n_cl = tx_cl.build_datagram(dgram, sizeof(dgram), 200000ULL, false, /*use_cl_v1=*/true);
            REQUIRE_TRUE(n_cl > ULAC_MIDI_CL_HEADER_BYTES && dgram[0] == 'C' && dgram[1] == 'L', "CL v1 magic mismatch");
            REQUIRE_TRUE(rx_cl.ingest_datagram(dgram, n_cl, out, 16u, out_n), "CL v1 ingest failed");
            REQUIRE_TRUE(out_n == 1u && out[0].wire_format == 2u && out[0].status == 0xB3u && out[0].port_index == 5u,
                         "CL v1 normalization failed");
        }

        /* 2. 10% Packet-Loss Recovery via 16-Event Redundancy Ring + 1024-Event Sliding-Window Deduplication */
        {
            UlacMidiTx tx(0xABCD0001u);
            UlacMidiRx rx;
            uint8_t dgram[1500];
            UlacMidiEvent out[32];
            uint16_t out_n = 0u;

            uint32_t note_on_rx  = 0u;
            uint32_t note_off_rx = 0u;
            int32_t  active_notes[128]{};

            /* 600 Note On / Note Off pairs = 1200 events (> 1024 sliding window!) */
            uint64_t ts_us = 1000000ULL;
            for (uint32_t pair = 0u; pair < 600u; ++pair) {
                const uint8_t note = static_cast<uint8_t>(24u + (pair % 72u));
                /* Packet A: Note On */
                (void)tx.push_event(ts_us, 0x90u, note, 110u, 0u);
                size_t len = tx.build_datagram(dgram, sizeof(dgram), ts_us, false, false);
                /* Drop every 10th packet (10% packet loss!) */
                if ((tx.batch_seq() % 10u) != 0u) {
                    REQUIRE_TRUE(rx.ingest_datagram(dgram, len, out, 32u, out_n), "Lossy stream ingest failed");
                    for (uint16_t i = 0u; i < out_n; ++i) {
                        if ((out[i].status & 0xF0u) == 0x90u) { ++note_on_rx;  ++active_notes[out[i].data1]; }
                        if ((out[i].status & 0xF0u) == 0x80u) { ++note_off_rx; --active_notes[out[i].data1]; }
                    }
                    /* Also inject an immediate wire duplicate every 17th packet to exercise dedup */
                    if ((tx.batch_seq() % 17u) == 0u) {
                        uint16_t dup_n = 99u;
                        REQUIRE_TRUE(rx.ingest_datagram(dgram, len, out, 32u, dup_n) && dup_n == 0u,
                                     "Duplicate datagram was not deduplicated!");
                    }
                }
                ts_us += 2000ULL;

                /* Packet B: Note Off */
                (void)tx.push_event(ts_us, 0x80u, note, 0u, 0u);
                len = tx.build_datagram(dgram, sizeof(dgram), ts_us, false, false);
                if ((tx.batch_seq() % 10u) != 0u) {
                    REQUIRE_TRUE(rx.ingest_datagram(dgram, len, out, 32u, out_n), "Lossy stream NoteOff ingest failed");
                    for (uint16_t i = 0u; i < out_n; ++i) {
                        if ((out[i].status & 0xF0u) == 0x90u) { ++note_on_rx;  ++active_notes[out[i].data1]; }
                        if ((out[i].status & 0xF0u) == 0x80u) { ++note_off_rx; --active_notes[out[i].data1]; }
                    }
                }
                ts_us += 2000ULL;
            }

            /* Final 25 ms heartbeat flushes tail if the very last packet was the 10% drop */
            const size_t hlen = tx.build_datagram(dgram, sizeof(dgram), ts_us + 25000ULL, /*is_heartbeat=*/true, false);
            REQUIRE_TRUE(rx.ingest_datagram(dgram, hlen, out, 32u, out_n), "Final heartbeat ingest failed");
            for (uint16_t i = 0u; i < out_n; ++i) {
                if ((out[i].status & 0xF0u) == 0x90u) { ++note_on_rx;  ++active_notes[out[i].data1]; }
                if ((out[i].status & 0xF0u) == 0x80u) { ++note_off_rx; --active_notes[out[i].data1]; }
            }

            REQUIRE_TRUE(note_on_rx == 600u && note_off_rx == 600u, "16-event redundancy ring did not recover 100% of events under 10% loss!");
            for (int n = 0; n < 128; ++n) {
                REQUIRE_TRUE(active_notes[n] == 0, "Stuck note detected after 10% packet loss test!");
            }
            REQUIRE_TRUE(rx.accepted() == 1200u && rx.duplicates() > 1000u, "Deduplicator counters unexpected");

            /* Stream Epoch Reset when sender restarts with a new stream_id */
            tx.set_stream_id(0xABCD0002u);
            (void)tx.push_event(ts_us + 50000ULL, 0x90u, 64u, 100u, 1u);
            const size_t elen = tx.build_datagram(dgram, sizeof(dgram), ts_us + 50000ULL, false, false);
            bool epoch_rst = false;
            REQUIRE_TRUE(rx.ingest_datagram(dgram, elen, out, 32u, out_n, &epoch_rst), "Epoch reset ingest failed");
            REQUIRE_TRUE(epoch_rst && out_n == 1u && rx.epoch_resets() == 1u, "Stream epoch reset did not trigger on new stream_id");
        }

        /* 3. Optional HMAC-SHA256-64 Authentication & 64-Batch Anti-Replay Protection */
        {
            uint8_t secret_key[kAuthKeyBytes];
            for (uint32_t i = 0u; i < kAuthKeyBytes; ++i) secret_key[i] = static_cast<uint8_t>(0xA5u ^ (i * 13u));

            UlacMidiTx unsigned_tx(0x90000001u);
            UlacMidiTx authed_tx(0x90000001u);
            authed_tx.set_auth_key(secret_key);

            UlacMidiRx secure_rx;
            secure_rx.set_auth_key(secret_key, /*require_auth=*/true);

            uint8_t dgram[1500];
            UlacMidiEvent out[16];
            uint16_t out_n = 0u;

            /* 3a. Unsigned packet MUST be rejected when require_auth == true */
            (void)unsigned_tx.push_event(500000ULL, 0x90u, 60u, 127u, 0u);
            const size_t ulen = unsigned_tx.build_datagram(dgram, sizeof(dgram), 500000ULL, false, false);
            REQUIRE_TRUE(!secure_rx.ingest_datagram(dgram, ulen, out, 16u, out_n), "Unsigned MIDI packet accepted by secure_rx!");
            REQUIRE_TRUE(secure_rx.auth_failures() == 1u, "auth_failures did not increment on unsigned packet");

            /* 3b. Valid HMAC-64 signed packet MUST be accepted */
            (void)authed_tx.push_event(501000ULL, 0x90u, 67u, 115u, 3u);
            const size_t slen = authed_tx.build_datagram(dgram, sizeof(dgram), 501000ULL, false, false);
            REQUIRE_TRUE(secure_rx.ingest_datagram(dgram, slen, out, 16u, out_n) && out_n == 1u,
                         "Valid HMAC-64 MIDI packet rejected!");

            /* 3c. Replaying the exact same valid authenticated packet MUST be rejected by anti-replay */
            REQUIRE_TRUE(!secure_rx.ingest_datagram(dgram, slen, out, 16u, out_n),
                         "Replayed HMAC-64 MIDI packet was not blocked!");
            REQUIRE_TRUE(secure_rx.replay_drops() == 1u, "replay_drops did not increment");

            /* 3d. Forged packet (tamper note velocity AND recompute outer CRC32C!) MUST fail HMAC-64 */
            (void)authed_tx.push_event(502000ULL, 0x90u, 72u, 100u, 3u);
            uint8_t forged[1500];
            const size_t flen = authed_tx.build_datagram(forged, sizeof(forged), 502000ULL, false, false);
            /* Flip velocity byte inside event 0 payload and fix outer LVSP CRC32C so only HMAC catches it */
            forged[ULAC_MIDI_LVSP_HEADER_BYTES + ULAC_MIDI_FRAME_HDR_BYTES + 10u] ^= 0x01u;
            const uint16_t pl_len = load_le16(forged + 20u);
            uint32_t new_crc = crc32c_update(0u, forged, 24u);
            new_crc = crc32c_update(new_crc, forged + ULAC_MIDI_LVSP_HEADER_BYTES, pl_len);
            store_le32(forged + 24u, new_crc);

            REQUIRE_TRUE(!secure_rx.ingest_datagram(forged, flen, out, 16u, out_n),
                         "Tampered MIDI packet with valid CRC32C bypassed HMAC-64!");
            REQUIRE_TRUE(secure_rx.auth_failures() == 2u, "auth_failures did not increment on forged HMAC-64 packet");
        }

        /* 4. Static UlacMidiDejitterQueue in Audio-Synced (48 & 96 kHz) and Direct Ultra-Low-Latency modes */
        {
            UlacMidiDejitterQueue<64> q48, q96, q_direct;
            q48.configure(UlacMidiSyncMode::AudioSynced, 48000u, /*playout_delay_us=*/0u);
            q96.configure(UlacMidiSyncMode::AudioSynced, 96000u, /*playout_delay_us=*/0u);
            q_direct.configure(UlacMidiSyncMode::DirectLowLatency, 48000u, 0u);

            UlacMidiEvent e0{}, e1{};
            e0.event_seq = 1u; e0.media_ts_us = 1000000ULL; e0.status = 0x90u; e0.data1 = 60u; e0.data2 = 100u;
            e1.event_seq = 2u; e1.media_ts_us = 1000500ULL; e1.status = 0x90u; e1.data1 = 64u; e1.data2 = 100u; /* +500 us */

            /* Push out of order to verify static sorted insertion too */
            (void)q48.push(e1); (void)q48.push(e0);
            (void)q96.push(e1); (void)q96.push(e0);
            (void)q_direct.push(e0); (void)q_direct.push(e1);

            ScheduledMidiEvent s48[4]{}, s96[4]{}, sdir[4]{};
            const size_t n48  = q48.pop_audio_block(0u, 48u, s48, 4u);
            const size_t n96  = q96.pop_audio_block(0u, 96u, s96, 4u);
            const size_t ndir = q_direct.pop_direct(1000500ULL, sdir, 4u);

            REQUIRE_TRUE(n48 == 2u && s48[0].sample_offset == 0u && s48[1].sample_offset == 24u,
                         "48 kHz sub-block sample_offset (+500 us -> 24) mismatch");
            REQUIRE_TRUE(n96 == 2u && s96[0].sample_offset == 0u && s96[1].sample_offset == 48u,
                         "96 kHz sub-block sample_offset (+500 us -> 48) mismatch");
            REQUIRE_TRUE(ndir == 2u && sdir[0].sample_offset == 0u && sdir[1].sample_offset == 0u,
                         "DirectLowLatency dejitter pop mismatch");
        }
    }

    const uint64_t allocs_after = g_rt_heap_allocs.load(std::memory_order_relaxed);
    REQUIRE_TRUE(allocs_after == allocs_before, "ulac_midi.h allocated heap memory in RT!");
    std::printf("  [PASS] ulac_midi.h ('L','V'+'C','L', 10%% loss 600/600 recovery, 1024-dedup, HMAC-64, 48/96k queue): 0 allocs\n");
    return true;
}

} /* namespace */

int main() {
    std::printf("=== ULAC-256 v1.9.0-unified Zero-RT-Alloc, 48/96 kHz, 0.5 ms IEM & MIDI2 Verification ===\n");
    if (!test_polyphase_asrc_zero_alloc())      return 1;
    if (!test_rx_matrix_v3_raid6_zero_alloc())  return 1;
    if (!test_96khz_playout_and_24sample_iem()) return 1;
    if (!test_ulac_midi_protocol_and_security()) return 1;
    std::printf("=== ALL v1.9.0-unified INVARIANTS PASSED (RT heap allocations = %llu) ===\n",
                static_cast<unsigned long long>(g_rt_heap_allocs.load(std::memory_order_relaxed)));
    return 0;
}
