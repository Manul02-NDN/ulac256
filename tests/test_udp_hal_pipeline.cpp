/*
 * Self-contained transport / RT-ring integration test over REAL 127.0.0.1 UDP sockets:
 *   1. PTP-Lite convergence against a responder thread with a known injected clock offset
 *   2. ChronoFeedback wire round-trip + CRC rejection + AIMD reaction
 *   3. Dual-Path duplicate suppression + mid-stream Path A cut (0 lost / 0 duplicated frames)
 *   4. Late duplicates never clobber newer matrix slots
 *   5. SpscRingBuffer 100,000-cycle two-thread stress (order, loss, tearing)
 */
#include "test_signals.hpp"
#include "ulac/ulac.h"
#include "ulac_abr.hpp"
#include "ulac_avsync.hpp"
#include "ulac_packet.hpp"
#include "ulac_rx_matrix.hpp"
#include "ulac_spsc_ring.hpp"
#include "ulac_udp_engine.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace ulac::net;
using namespace ulac::sync;
using namespace ulac::test;
using namespace ulac::transport;

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

bool open_local(UdpEngine &e, bool dual = false) {
    UdpEngineConfig c{};
    c.dscp             = 46u;
    c.bind_ip          = "127.0.0.1";
    c.bind_ip_b        = "127.0.0.1";
    c.enable_dual_path = dual;
    return e.open(c);
}

/* Blocking receive with a 1 s ceiling so a lost loopback datagram fails instead of hanging */
int recv_wait(UdpEngine &e, uint8_t *buf, size_t cap, UdpEndpoint *src, int64_t *rx_ns) {
    const int64_t end = monotonic_time_ns() + 1000000000LL;
    while (monotonic_time_ns() < end) {
        const int n = e.recv_nonblocking(buf, cap, src, rx_ns);
        if (n > 0) return n;
        e.wait_readable(5);
    }
    return -1;
}

void test_ptp() {
    constexpr int64_t kInjectedOffsetNs = 123456789LL;
    constexpr int     kRounds           = 80;
    UdpEngine a, b;
    CHECK(open_local(a) && open_local(b), "ptp sockets");
    const UdpEndpoint to_b{ "127.0.0.1", b.local_port() };

    std::thread responder([&]() {
        uint8_t buf[256];
        for (int i = 0; i < kRounds; ++i) {
            UdpEndpoint src{};
            int64_t rx = 0;
            const int n = recv_wait(b, buf, sizeof(buf), &src, &rx);
            PtpLitePacket p{};
            if (n <= 0 || !parse_ptp_packet(buf, static_cast<size_t>(n), p)) return;
            p.type  = 2u;
            p.t2_ns = rx + kInjectedOffsetNs;
            p.t3_ns = monotonic_time_ns() + kInjectedOffsetNs;
            uint8_t out[kPtpBytes];
            serialize_ptp_packet(p, out);
            b.send_to(src, out, sizeof(out));
        }
    });

    ChronoAvSync av;
    av.configure(2u, 48000u);
    int got = 0;
    for (int i = 0; i < kRounds; ++i) {
        PtpLitePacket p{};
        p.type  = 1u;
        p.seq   = static_cast<uint32_t>(i);
        p.t1_ns = monotonic_time_ns();
        uint8_t out[kPtpBytes];
        serialize_ptp_packet(p, out);
        a.send_to(to_b, out, sizeof(out));
        uint8_t buf[256];
        int64_t t4 = 0;
        const int n = recv_wait(a, buf, sizeof(buf), nullptr, &t4);
        PtpLitePacket r{};
        if (n <= 0 || !parse_ptp_packet(buf, static_cast<size_t>(n), r)) break;
        CHECK(r.seq == p.seq && r.t1_ns == p.t1_ns, "ptp echo fields");
        av.update_ptp_exchange(r.t1_ns, r.t2_ns, r.t3_ns, t4);
        ++got;
    }
    responder.join();
    CHECK(got == kRounds, "ptp rounds");
    /* |error| of a 4-timestamp estimate is bounded by rtt/2 */
    const int64_t err = av.clock_offset_ns() - kInjectedOffsetNs;
    CHECK(std::llabs(err) <= av.min_rtt_ns() / 2 + 5000LL, "ptp offset beyond min_rtt/2");
    std::printf("ptp: rounds=%d min_rtt=%lld ns offset_err=%lld ns\n", got,
                static_cast<long long>(av.min_rtt_ns()), static_cast<long long>(err));
}

void test_feedback() {
    UdpEngine a, b;
    CHECK(open_local(a) && open_local(b), "fb sockets");
    ChronoFeedback fb{};
    fb.pre_fec_loss_q16        = 6000u; /* 9.2 % -> storm */
    fb.post_fec_loss_q16       = 700u;
    fb.max_burst_len           = 7u;
    fb.jitter_p99_us           = 12345u;
    fb.min_rtt_us              = 987654u;
    fb.buffer_headroom_samples = -321;
    uint8_t w[kFeedbackBytes];
    serialize_feedback(fb, w);
    a.send_to({ "127.0.0.1", b.local_port() }, w, sizeof(w));
    uint8_t buf[256];
    const int n = recv_wait(b, buf, sizeof(buf), nullptr, nullptr);
    ChronoFeedback r{};
    CHECK(n == static_cast<int>(kFeedbackBytes) && parse_feedback(buf, static_cast<size_t>(n), r), "fb parse");
    CHECK(r.pre_fec_loss_q16 == fb.pre_fec_loss_q16 && r.post_fec_loss_q16 == fb.post_fec_loss_q16 &&
          r.max_burst_len == fb.max_burst_len && r.jitter_p99_us == fb.jitter_p99_us &&
          r.min_rtt_us == fb.min_rtt_us && r.buffer_headroom_samples == fb.buffer_headroom_samples, "fb fields");
    for (size_t i = 0u; i < kFeedbackBytes; ++i) {
        uint8_t bad[kFeedbackBytes];
        std::memcpy(bad, w, sizeof(bad));
        bad[i] ^= 0x04u;
        ChronoFeedback t{};
        CHECK(!parse_feedback(bad, sizeof(bad), t), "corrupted feedback accepted");
    }
    AbrController abr;
    abr.configure(ULAC_QUALITY_ADAPTIVE);
    CHECK(abr.current().profile == ULAC_PROFILE_L0, "abr start");
    CHECK(abr.on_feedback(r).profile == ULAC_PROFILE_L3, "abr storm reaction");
    ChronoFeedback clean{};
    int steps = 0;
    while (abr.current().profile != ULAC_PROFILE_L0 && steps < 200) { abr.on_feedback(clean); ++steps; }
    CHECK(steps > 30 && steps < 100, "abr recovery hysteresis");
}

void test_dual_path() {
    constexpr uint16_t kCh     = 32u;
    constexpr uint32_t kFrames = 400u;
    constexpr uint32_t kCut    = 200u;

    UdpEngine rx, tx;
    CHECK(open_local(rx) && open_local(tx, true), "dual sockets");
    CHECK(tx.is_dual_path() && tx.local_port(0) != tx.local_port(1), "two distinct paths");
    const UdpEndpoint dst{ "127.0.0.1", rx.local_port() };
    const uint16_t pa = tx.local_port(0);

    ulac_config_t cfg{};
    cfg.num_channels  = kCh;
    cfg.frame_size    = 48u;
    cfg.bit_depth     = 24u;
    cfg.tile_size     = 8u;
    cfg.qmode         = ULAC_QMODE_PROFILE;
    cfg.noise_shaping = ULAC_NS_LPC_WEIGHTED;
    cfg.num_threads   = 1u;
    ChronoPacketizer pack;
    pack.configure(cfg, 1u, false, 3u);
    auto m = std::make_unique<ChronoRxMatrix>();
    m->configure(kCh, 48u, 24u, true, true, true);

    uint64_t path_a = 0u, path_b = 0u, exact = 0u;
    std::vector<int32_t> out(static_cast<size_t>(kCh) * 48u);
    for (uint32_t f = 0u; f < kFrames; ++f) {
        if (f == kCut) tx.set_path_enabled(0, false);
        const auto pcm = generate_signal(SignalType::StudioHarmonicMix, kCh, 48u, 24u, f);
        std::vector<EncodedUdpPacket> pk;
        pack.packetize_superframe(pcm.data(), static_cast<uint64_t>(f) * 48u, 0u, nullptr, pk);
        for (const auto &p : pk) tx.send_to(dst, p.bytes, p.len, &dst);
        const size_t expect = pk.size() * (f < kCut ? 2u : 1u);
        for (size_t i = 0u; i < expect; ++i) {
            uint8_t buf[kChronoMaxUdpBytes];
            UdpEndpoint src{};
            const int n = recv_wait(rx, buf, sizeof(buf), &src, nullptr);
            CHECK(n > 0, "loopback datagram lost");
            if (n <= 0) return;
            (src.port == pa ? path_a : path_b) += 1u;
            m->ingest_packet(buf, static_cast<uint16_t>(n));
        }
        CHECK(m->frame_complete(static_cast<uint64_t>(f) * 48u), "frame incomplete");
        m->pop_frame(static_cast<uint64_t>(f) * 48u, out.data());
        if (std::memcmp(out.data(), pcm.data(), pcm.size() * sizeof(int32_t)) == 0) ++exact;
    }
    CHECK(exact == kFrames, "dual-path L0 not bit-exact");
    CHECK(path_b > path_a && path_a > 0u, "path accounting");
    CHECK(m->stats().ch_frames_primary == static_cast<uint64_t>(kFrames) * kCh, "duplicate or lost channel-frames");
    CHECK(m->stats().ch_frames_plc == 0u && m->stats().ch_frames_ghost == 0u, "concealment used");
    std::printf("dual-path: frames=%u exact=%llu path_a=%llu path_b=%llu\n", kFrames,
                static_cast<unsigned long long>(exact), static_cast<unsigned long long>(path_a),
                static_cast<unsigned long long>(path_b));

    /* A duplicate 16..64 frames late maps to the slot of a newer pending frame: must be ignored */
    ChronoPacketizer p2;
    p2.configure(cfg, 2u, false, 3u);
    m->reset();
    std::vector<std::vector<EncodedUdpPacket>> hist;
    std::vector<std::vector<int32_t>> ref;
    uint64_t ok = 0u;
    for (uint32_t f = 0u; f < 120u; ++f) {
        ref.push_back(generate_signal(SignalType::StudioHarmonicMix, kCh, 48u, 24u, f));
        hist.emplace_back();
        p2.packetize_superframe(ref.back().data(), static_cast<uint64_t>(f) * 48u, 0u, nullptr, hist.back());
        for (const auto &p : hist.back()) m->ingest_packet(p.bytes, p.len);
        for (uint32_t late = 16u; late <= 64u && late <= f; late += 16u) {
            for (const auto &p : hist[f - late]) m->ingest_packet(p.bytes, p.len);
        }
        if (f >= 10u) {
            m->pop_frame(static_cast<uint64_t>(f - 10u) * 48u, out.data());
            if (std::memcmp(out.data(), ref[f - 10u].data(), out.size() * sizeof(int32_t)) == 0) ++ok;
        }
    }
    CHECK(ok == 110u, "late duplicate corrupted a newer frame");
}

void test_spsc() {
    struct Item { uint32_t seq; uint32_t inv; uint64_t mix; };
    constexpr uint32_t kCycles = 100000u;
    auto ring = std::make_unique<ulac::hal::SpscRingBuffer<Item, 64>>();
    std::atomic<bool> bad{false};
    std::thread prod([&]() {
        uint32_t s = 0u;
        while (s < kCycles) {
            Item it[7];
            const uint32_t want = 1u + (s % 7u);
            const uint32_t n = (kCycles - s < want) ? kCycles - s : want;
            for (uint32_t i = 0u; i < n; ++i) it[i] = { s + i, ~(s + i), static_cast<uint64_t>(s + i) * 0x9E3779B97F4A7C15ULL };
            const size_t w = ring->write(it, n);
            s += static_cast<uint32_t>(w);
            if (w == 0u) std::this_thread::yield();
        }
    });
    uint32_t e = 0u;
    while (e < kCycles && !bad.load()) {
        Item it[5];
        const size_t n = ring->read(it, 5u);
        if (n == 0u) { std::this_thread::yield(); continue; }
        if (ring->size() > 64u) bad.store(true);
        for (size_t i = 0u; i < n; ++i, ++e) {
            if (it[i].seq != e || it[i].inv != ~e || it[i].mix != static_cast<uint64_t>(e) * 0x9E3779B97F4A7C15ULL) bad.store(true);
        }
    }
    prod.join();
    CHECK(!bad.load() && e == kCycles && ring->size() == 0u, "spsc loss / reorder / tearing");
    std::printf("spsc: %u items verified\n", e);
}

} /* namespace */

int main() {
    test_ptp();
    test_feedback();
    test_dual_path();
    test_spsc();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_udp_hal_pipeline: %d FAILURE(S)\n", g_fail);
        return EXIT_FAILURE;
    }
    std::printf("test_udp_hal_pipeline: PASSED\n");
    return EXIT_SUCCESS;
}
