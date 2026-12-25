/*
 * v1.7.0-eth 24/7 audit (Directive 12, Part 1.4 d):
 *   - pkt_seq starts at 0xFFFFFFE0 and wraps through 2^32 under bursty loss; XOR-only parity (K=4, M=16)
 *     and Cauchy GF(2^8) EW-RLC both rebuild every lost datagram bit-exactly across the wrap;
 *   - sample_seq_64 = 1728000000000 (1 year of 48 kHz stream age = 1.728e12 + change), so every
 *     samples <-> ns conversion must split whole seconds first;
 *   - Multi-Tile v2 container parse + malformed rejection; constant-channel tile extension.
 * v1.7.1-eth (Directive 13): container v3 (32-channel tiles sliced into equal segments, per-tile decode of what
 * arrived) + RAID-6 (34,32) x 2 lanes across the 2^32 wrap under [media + P] loss, 2 media per block and
 * 4-datagram bursts; malformed v3 segments rejected.
 * Built and run under ASan + UBSan in the sanitizer matrix (no UB, no leak).
 */
#include "test_signals.hpp"
#include "ulac_avsync.hpp"
#include "ulac_fec.hpp"
#include "ulac_packet.hpp"
#include "ulac_playout.hpp"
#include "ulac_rx_matrix.hpp"
#include "ulac_time_math.hpp"
#include "ulac_worker_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ulac::transport;
using namespace ulac::sync;
using ulac::test::SignalType;
using ulac::test::generate_signal;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

static constexpr uint64_t kSeqBase   = 1728000000000ULL;
static constexpr uint32_t kPktBase   = 0xFFFFFFE0u;

static void stamp_pkt_seq(EncodedUdpPacket &p, uint32_t seq) {
    p.pkt_seq = seq;
    for (unsigned b = 0u; b < 4u; ++b) p.bytes[12u + b] = static_cast<uint8_t>(seq >> (8u * b));
}

static ulac_config_t l0_cfg(uint16_t ch, uint16_t n) {
    ulac_config_t c{};
    c.num_channels = ch; c.frame_size = n; c.bit_depth = 24u; c.tile_size = 16u;
    c.qmode = ULAC_QMODE_PROFILE; c.profile = ULAC_PROFILE_L0; c.noise_shaping = ULAC_NS_LPC_WEIGHTED; c.num_threads = 1u;
    return c;
}

static void test_time_math() {
    /* 1.728e12 samples = 36 000 000 s: naive s * 1e9 = 1.728e21 would overflow int64 (9.22e18) */
    CHECK(samples_to_ns(kSeqBase) == 36000000000000000LL, "samples_to_ns(1.728e12) = %lld", static_cast<long long>(samples_to_ns(kSeqBase)));
    CHECK(samples_to_ns(kSeqBase + 1u) == 36000000000020833LL, "samples_to_ns(+1) = %lld", static_cast<long long>(samples_to_ns(kSeqBase + 1u)));
    CHECK(ns_to_samples(samples_to_ns(kSeqBase + 47u)) == kSeqBase + 46u || ns_to_samples(samples_to_ns(kSeqBase + 47u)) == kSeqBase + 47u, "ns_to_samples round trip");
    CHECK(ns_to_samples(36000000000000000LL) == kSeqBase, "ns_to_samples(36e15)");
    /* worst case of the split: 2^63-1 ns */
    CHECK(ns_to_samples(INT64_MAX) == 442721857769029ULL, "ns_to_samples(INT64_MAX) = %llu", static_cast<unsigned long long>(ns_to_samples(INT64_MAX)));
    CHECK(ns_to_q8_samples(1000000LL) == 12288, "ns_to_q8 1 ms");
    CHECK(ns_to_q8_samples(-1000000LL) == -12288, "ns_to_q8 -1 ms");
    CHECK(ns_to_q8_samples(36000000000000000LL) == 36000000LL * 48000LL * 256LL, "ns_to_q8 36e15");
    /* QPC 10 MHz after 1 year of uptime: naive ticks * 1e9 overflows after 15.4 min */
    const int64_t qpc = 315360000000000LL; /* 365 d * 86400 s * 1e7 */
    CHECK(ticks_to_ns(qpc, 10000000LL) == 31536000000000000LL, "ticks_to_ns(1 y of QPC)");
    CHECK(ticks_to_ns(qpc + 3, 10000000LL) == 31536000000000300LL, "ticks_to_ns(+3 ticks)");
    /* mach ticks, numer/denom 125/3 (M1): 1 y of 24 MHz ticks */
    CHECK(ticks_to_ns(756864000000000LL, 24000000LL) == 31536000000000000LL, "ticks_to_ns(24 MHz)");
    /* modular comparisons across the 2^32 wrap */
    CHECK(seq_diff(0x00000005u, 0xFFFFFFF0u) == 21, "seq_diff across wrap");
    CHECK(seq_newer(0x00000000u, 0xFFFFFFFFu), "0 newer than 0xFFFFFFFF");
    CHECK(!seq_newer(0xFFFFFFFFu, 0x00000000u), "0xFFFFFFFF older than 0");
    CHECK(seq_diff(0x7FFFFFFFu, 0u) == INT32_MAX, "half range");
    CHECK(seq64_diff(kSeqBase, kSeqBase + 48u) == -48, "seq64_diff");
}

/*
 * Sends `frames` superframes of 256 ch / N=48 L0 from sample_seq 1.728e12, pkt_seq from 0xFFFFFFE0,
 * drops bursts of `burst` consecutive datagrams (media or repair) every `period`, and checks that every
 * superframe pops bit-exactly. xor = true: XorParityEncoder (6.25 %); false: Cauchy EW-RLC 8 lanes,
 * one repair per 8 media (12.5 %).
 */
static void run_wrap(bool use_xor, uint32_t burst, uint32_t period, uint32_t frames) {
    const uint16_t ch = 256u, n = 48u;
    const ulac_config_t cfg = l0_cfg(ch, n);
    MtPacketizer mp;
    mp.configure(cfg, 7u, 0u, fec_media_bytes_for(1460u));
    XorParityEncoder xe;
    EwRlcLaneEncoder ge(8u, 32u);
    ChronoRxMatrix rx;
    rx.configure(ch, n, 24u, true, false, true, 16u, 256u);

    /* Oracle for the XOR code: lane = pkt_seq % 4 (2^32 % 4 == 0, so lanes run straight through the wrap),
       block = 16 consecutive media of a lane. A block heals iff it lost exactly 1 media and its parity row
       arrived; >= 2 losses in one block (or a lost parity) leave its lost media to PLC. */
    struct Blk { uint32_t lost; bool parity_lost; std::vector<uint32_t> lost_frames; };
    std::vector<Blk> blk;
    uint32_t lane_cnt[kXorLanes] = {};
    auto blk_id = [](uint32_t lane, uint32_t b) { return b * kXorLanes + lane; };

    std::vector<std::vector<int32_t>> pcm(frames);
    std::vector<EncodedUdpPacket> fr;
    struct Wire { EncodedUdpPacket *p; int32_t blk; bool parity; };
    std::vector<EncodedUdpPacket> repairs;
    std::vector<int32_t> out(static_cast<size_t>(ch) * n);
    std::vector<uint8_t> exact_f(frames, 0u);
    uint32_t seq = kPktBase, media = 0u, sent = 0u, dropped = 0u, dropped_media = 0u, wrapped = 0u, exact = 0u;
    const uint32_t lag = 14u;         /* pop 14 frames behind (16 slots): every repair of a frame has arrived */
    const uint32_t clean_tail = 16u;  /* no loss in the last frames: no repair follows them */

    auto lose = [&](uint32_t f) { const uint32_t k = sent++; return f + clean_tail < frames && (k % period) < burst; };
    auto pop = [&](uint32_t f) {
        rx.pop_frame(kSeqBase + static_cast<uint64_t>(f) * n, out.data());
        if (out == pcm[f]) { ++exact; exact_f[f] = 1u; }
    };

    for (uint32_t f = 0u; f < frames; ++f) {
        pcm[f] = generate_signal(SignalType::StudioHarmonicMix, ch, n, 24u, f);
        const uint64_t sseq = kSeqBase + static_cast<uint64_t>(f) * n;
        fr.clear(); /* packetize_superframe appends */
        CHECK(mp.packetize_superframe(pcm[f].data(), sseq, samples_to_ns(sseq), fr), "packetize");
        for (auto &p : fr) {
            if (seq == 0u) ++wrapped;
            stamp_pkt_seq(p, seq++);
            ++media;
            const uint32_t lane = p.pkt_seq % kXorLanes;
            const uint32_t id = blk_id(lane, lane_cnt[lane]++ / kXorBlock);
            if (blk.size() <= id) blk.resize(id + 1u, Blk{ 0u, false, {} });
            if (lose(f)) { ++dropped; ++dropped_media; ++blk[id].lost; blk[id].lost_frames.push_back(f); }
            else rx.ingest_packet(p.bytes, p.len);
            EncodedUdpPacket r{};
            if (use_xor) {
                if (xe.push_media_packet(p.pkt_seq, p.bytes, p.len) && xe.pop_repair_packet(7u, sseq, 0u, n, r)) {
                    if (lose(f)) { ++dropped; blk[id].parity_lost = true; } else rx.ingest_packet(r.bytes, r.len);
                }
            } else {
                ge.push_media_packet(p.pkt_seq, p.bytes, p.len);
                if ((media % 8u) == 0u && ge.generate_repair_packet(7u, sseq, 0u, n, r)) {
                    if (lose(f)) ++dropped; else rx.ingest_packet(r.bytes, r.len);
                }
            }
        }
        if (f >= lag) pop(f - lag);
    }
    if (use_xor) { /* flush partial lanes so the tail is protected too */
        EncodedUdpPacket r{};
        while (xe.pop_repair_packet(7u, 0u, 0u, n, r, true)) rx.ingest_packet(r.bytes, r.len);
    }
    for (uint32_t f = frames - lag; f < frames; ++f) pop(f);

    const RxMatrixStats &st = rx.stats();
    uint64_t expect_rec = 0u;
    std::vector<uint8_t> bad(frames, 0u);
    uint32_t unrec = 0u;
    if (use_xor) {
        for (const Blk &b : blk) {
            if (b.lost == 1u && !b.parity_lost) { ++expect_rec; continue; }
            unrec += b.lost;
            for (uint32_t f : b.lost_frames) bad[f] = 1u;
        }
    } else {
        expect_rec = dropped_media; /* the pattern below stays inside the Cauchy code's reach */
    }
    /* a concealed frame also differs in the next one (16-sample PLC recovery crossfade) */
    uint32_t expect_exact = 0u;
    for (uint32_t f = 0u; f < frames; ++f) {
        const bool hit = bad[f] != 0u || (f > 0u && bad[f - 1u] != 0u);
        if (!hit) {
            ++expect_exact;
            CHECK(exact_f[f] != 0u, "%s frame %u should be bit-exact", use_xor ? "xor" : "gf", f);
        }
    }

    std::printf("%s wrap: frames=%u media=%u wire=%u dropped=%u (media %u; burst %u every %u) pkt_seq 0x%08X..0x%08X wrapped=%u "
                "fec_recovered=%llu (expected %llu, unrecoverable %u) exact=%u/%u (expected %u)\n",
                use_xor ? "XOR 4x16" : "GF  8x32", frames, media, sent, dropped, dropped_media, burst, period, kPktBase, seq - 1u, wrapped,
                static_cast<unsigned long long>(st.packets_fec_recovered), static_cast<unsigned long long>(expect_rec), unrec,
                exact, frames, expect_exact);
    CHECK(wrapped == 1u, "pkt_seq must cross 2^32 exactly once");
    CHECK(dropped_media > 0u && st.packets_fec_recovered == expect_rec, "fec recovered %llu, oracle %llu",
          static_cast<unsigned long long>(st.packets_fec_recovered), static_cast<unsigned long long>(expect_rec));
    CHECK(exact == expect_exact, "exact %u, oracle %u", exact, expect_exact);
}

static void test_v2_container() {
    const uint16_t ch = 48u, n = 48u;
    const ulac_config_t cfg = l0_cfg(ch, n);
    MtPacketizer mp;
    mp.configure(cfg, 3u, 0u, fec_media_bytes_for(1460u));
    const std::vector<int32_t> pcm = generate_signal(SignalType::StudioHarmonicMix, ch, n, 24u, 5u);
    std::vector<EncodedUdpPacket> fr;
    CHECK(mp.packetize_superframe(pcm.data(), kSeqBase, 0u, fr), "packetize");
    CHECK(!fr.empty(), "containers");
    uint32_t tiles = 0u, ch_seen = 0u;
    for (auto &p : fr) {
        CHECK(p.len <= fec_media_bytes_for(1460u), "container %u B exceeds media budget", p.len);
        ParsedChronoPacket pp{};
        CHECK(parse_chrono_packet(p.bytes, p.len, pp), "parse v2");
        CHECK(chrono_proto(pp.hdr) == kChronoProtoVerMt, "proto 2");
        CHECK(pp.hdr.sample_seq_64 == kSeqBase, "sseq");
        MtTileRef tr[kMtMaxTiles];
        const uint32_t nt = parse_mt_container(pp, tr);
        CHECK(nt == pp.hdr.tile_id && nt > 0u, "tile count");
        tiles += nt;
        for (uint32_t i = 0u; i < nt; ++i) ch_seen += tr[i].ch_count;

        /* malformed: tile_id 0, 65; ch_count != 0; truncated descriptor; trailing byte */
        EncodedUdpPacket bad = p;
        bad.bytes[3] = 0u;  CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "tile_id 0 accepted");
        bad.bytes[3] = 65u; CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "tile_id 65 accepted");
        bad = p; bad.bytes[5] = 1u; CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "v2 ch_count != 0 accepted");
        bad = p; bad.bytes[3] = static_cast<uint8_t>(p.bytes[3] + 1u);
        if (parse_chrono_packet(bad.bytes, bad.len, pp)) CHECK(parse_mt_container(pp, tr) == 0u, "missing tile accepted");
        bad = p; bad.bytes[32u + 3u] = static_cast<uint8_t>(bad.bytes[32u + 3u] + 1u); /* first tile len + 1 */
        if (parse_chrono_packet(bad.bytes, bad.len, pp)) CHECK(parse_mt_container(pp, tr) == 0u, "bad tile len accepted");
    }
    CHECK(ch_seen == ch, "every channel exactly once (%u)", ch_seen);
    std::printf("v2 container: %zu containers, %u tiles, %u channels\n", fr.size(), tiles, ch_seen);
}

static void test_const_channels() {
    const uint16_t n = 48u;
    const ulac_config_t cfg = l0_cfg(16u, n);
    std::vector<int32_t> pcm = generate_signal(SignalType::StudioHarmonicMix, 16u, n, 24u, 9u);
    uint8_t a[8192], b[8192];
    size_t la = 0u, lb = 0u;
    /* no constant channel: the extension must be byte-identical to the v1.6.1 tile */
    CHECK(ulac_encode_tile_slice(&cfg, pcm.data(), 16u, a, sizeof(a), &la) == ULAC_OK, "enc");
    CHECK(ulac_encode_tile_slice_ex(&cfg, pcm.data(), 16u, ULAC_TILE_EXT_CONST_CH, b, sizeof(b), &lb) == ULAC_OK, "enc ex");
    CHECK(la == lb && std::memcmp(a, b, la) == 0, "ext changed a tile without constant channels");
    /* DC channels (+, -, full scale), a zero channel, and live channels */
    const int32_t dc[4] = { 1, -1, 8388607, -8388608 };
    for (uint32_t i = 0u; i < 4u; ++i) for (uint16_t s = 0u; s < n; ++s) pcm[(3u + i * 3u) * n + s] = dc[i];
    for (uint16_t s = 0u; s < n; ++s) pcm[15u * n + s] = 0;
    CHECK(ulac_encode_tile_slice(&cfg, pcm.data(), 16u, a, sizeof(a), &la) == ULAC_OK, "enc dc");
    CHECK(ulac_encode_tile_slice_ex(&cfg, pcm.data(), 16u, ULAC_TILE_EXT_CONST_CH, b, sizeof(b), &lb) == ULAC_OK, "enc ex dc");
    CHECK((b[0] & 0x02u) != 0u && lb < la, "const flag / size %zu vs %zu", lb, la);
    std::vector<int32_t> da(16u * n), db(16u * n);
    CHECK(ulac_decode_tile_slice(a, la, 16u, n, 24u, da.data()) == ULAC_OK && da == pcm, "legacy decode");
    CHECK(ulac_decode_tile_slice(b, lb, 16u, n, 24u, db.data()) == ULAC_OK && db == pcm, "const decode");
    /* all-constant tile */
    for (uint32_t c = 0u; c < 16u; ++c) for (uint16_t s = 0u; s < n; ++s) pcm[c * n + s] = static_cast<int32_t>(c) * 1000 - 7000;
    CHECK(ulac_encode_tile_slice_ex(&cfg, pcm.data(), 16u, ULAC_TILE_EXT_CONST_CH, b, sizeof(b), &lb) == ULAC_OK, "enc all const");
    CHECK(lb == 3u + 2u + 3u * 15u, "all-const tile %zu B", lb); /* channel 7 is 0 = inactive */
    CHECK(ulac_decode_tile_slice(b, lb, 16u, n, 24u, db.data()) == ULAC_OK && db == pcm, "all-const decode");
    /* malformed: const mask outside active mask, truncated values */
    uint8_t bad[64];
    std::memcpy(bad, b, lb);
    bad[1] = 0u; bad[2] = 0u;
    CHECK(ulac_decode_tile_slice(bad, lb, 16u, n, 24u, db.data()) != ULAC_OK, "const outside active accepted");
    CHECK(ulac_decode_tile_slice(b, lb - 1u, 16u, n, 24u, db.data()) != ULAC_OK, "truncated const accepted");
    std::printf("const-channel tile: v1.6.1 %zu B with 4 DC channels; all-const 16 ch -> %zu B\n", la, lb);
}

static void test_playout_ring_at_age() {
    /* 2048-sample LOCKED ring fed with 1.728e12-old timestamps: fill and target stay sane */
    PlayoutBuffer pb;
    pb.configure(64u, 48u, 24u, ULAC_BUFFER_LOCKED, 576u, 96u, 1900u, false, 2048u);
    CHECK(pb.ring_bytes() >= 64u * 2048u * 4u && pb.ring_bytes() <= 64u * 2048u * 4u + 64u, "ring bytes %zu", pb.ring_bytes());
    std::vector<int32_t> f(64u * 48u), o(64u * 48u);
    for (uint32_t i = 0u; i < 20000u; ++i) {
        for (uint32_t k = 0u; k < f.size(); ++k) f[k] = static_cast<int32_t>((i * 48u + k) & 0x7FFFu);
        pb.push_frame(f.data());
        if (i >= 12u) pb.pull_frame(o.data());
    }
    CHECK(pb.stats().underruns == 0u && pb.stats().overruns == 0u, "underruns %llu overruns %llu",
          static_cast<unsigned long long>(pb.stats().underruns), static_cast<unsigned long long>(pb.stats().overruns));
    CHECK(pb.fill_samples() <= 2048u, "fill %u", pb.fill_samples());
}


/*
 * Part 1.4 (c): PTP-Lite min-RTT window under slow thermal drift. 20 Hz probes, 64-probe window (3.2 s),
 * clocks 30 ppm apart with a +1 ppm/min thermal ramp, 10 min. Queueing delay per direction: 70 % of the
 * probes 0..2 ms, 30 % clean (0..20 us). The offset estimate must follow the drifting clock, not the
 * offset of a probe up to 3.2 s old.
 */
static void test_ptp_thermal_drift() {
    ChronoAvSync av;
    av.configure(2u, 48000u);
    uint64_t lcg = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&lcg](uint32_t m) { lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<uint32_t>((lcg >> 33) % m); };
    const int64_t period = 50000000LL; /* 20 Hz */
    int64_t off = 5000000000LL;        /* remote - local, ns, Q0 */
    int64_t frac_ppb_acc = 0;          /* sub-ns remainder of the drift integration */
    std::vector<int64_t> err;
    for (int64_t k = 0; k < 12000; ++k) {
        const int64_t t1 = k * period;
        /* drift in ppb: 30 ppm + 1 ppm per minute */
        const int64_t ppb = 30000 + (t1 / 60000000LL);
        frac_ppb_acc += ppb * period;
        off += frac_ppb_acc / 1000000000LL;
        frac_ppb_acc %= 1000000000LL;
        const int64_t q1 = rnd(10u) < 7u ? rnd(2000000u) : rnd(20000u);
        const int64_t q2 = rnd(10u) < 7u ? rnd(2000000u) : rnd(20000u);
        const int64_t base = 150000;
        const int64_t t2 = t1 + base + q1 + off;      /* remote clock */
        const int64_t t3 = t2 + 30000;               /* remote turnaround */
        const int64_t t4 = (t3 - off) + base + q2;    /* back on the local clock */
        av.update_ptp_exchange(t1, t2, t3, t4);
        if (k >= 1200) err.push_back(av.clock_offset_ns() - off); /* after 1 min */
    }
    std::vector<int64_t> a(err.size());
    for (size_t i = 0u; i < err.size(); ++i) a[i] = err[i] < 0 ? -err[i] : err[i];
    std::sort(a.begin(), a.end());
    int64_t sum = 0;
    for (int64_t e : err) sum += e;
    const int64_t p50 = a[a.size() / 2u], p99 = a[(a.size() * 99u) / 100u], mx = a.back();
    std::printf("ptp thermal drift (30 ppm + 1 ppm/min, 20 Hz, 64-probe window): |offset err| p50=%lld p99=%lld max=%lld ns, mean=%lld ns\n",
                static_cast<long long>(p50), static_cast<long long>(p99), static_cast<long long>(mx),
                static_cast<long long>(sum / static_cast<int64_t>(err.size())));
    CHECK(p99 < 25000, "PTP offset error p99 %lld ns >= 25 us under drift", static_cast<long long>(p99));
}


/*
 * v1.7.2: container v3 + RAID-6 (34,32) x 4 lanes, 256 ch / N=48 L0 from pkt_seq 0xFFFFFFE0 (crosses 2^32).
 * mode 0: in every block of every lane with b % 2 == 0 lose media #7 AND that block's P row
 * mode 1: in every lane-0 block lose media #3 and #20 (P and Q arrive)
 * mode 2: lose `run` consecutive datagrams (media or repair) every `period`
 * Oracle per lane block: heals iff lost media <= repair rows received. The patterns with must_heal heal 100 %.
 */
static void run_raid6_v3(int mode, uint32_t period, uint32_t frames, bool must_heal = true, uint32_t run = 8u, size_t mtu = 1472u) {
    const uint16_t ch = 256u, n = 48u;
    const ulac_config_t cfg = l0_cfg(ch, n);
    SfPacketizer sp;
    sp.configure(cfg, 9u, fec_media_bytes_for(mtu));
    const Raid6Geometry g = raid6_geometry_for(mtu);
    Raid6Encoder r6(fec_sym_stride_for(mtu), g);
    ChronoRxMatrix rx;
    /* A block spans lanes x M media + the Q delay: 1472 B 4 x 32 + 16 ~10.5 frames at N=48; v1.8.0 jumbo 8900 B
       1 x 16 + 4 ~7.7 frames (v1.7.2: 4 x 32 + 16 ~55 frames). The playout lag must cover it. */
    const uint32_t lag = mtu > 1472u ? 12u : 14u, clean_tail = lag + 2u;
    rx.configure(ch, n, 24u, true, false, true, lag + 3u, 256u, fec_sym_stride_for(mtu));
    struct Blk { uint32_t lost = 0u, rows = 0u; std::vector<uint32_t> lost_frames; };
    std::vector<Blk> blk;
    uint32_t lane_cnt[kRaid6Lanes] = {};
    auto blk_of = [&](uint32_t lane, uint32_t b) -> Blk & { const size_t id = static_cast<size_t>(b) * g.lanes + lane; if (blk.size() <= id) blk.resize(id + 1u); return blk[id]; };
    std::vector<std::vector<int32_t>> pcm(frames);
    std::vector<EncodedUdpPacket> fr;
    std::vector<int32_t> out(static_cast<size_t>(ch) * n);
    std::vector<uint8_t> exact_f(frames, 0u);
    uint32_t seq = kPktBase, media = 0u, wire = 0u, dropped_media = 0u, dropped_rep = 0u, wrapped = 0u, exact = 0u, segs = 0u;
    auto burst_hit = [&](uint32_t f) { const uint32_t k = wire++; return mode == 2 && f + clean_tail < frames && (k % period) < run; };
    auto ingest_rep = [&](uint32_t f, const EncodedUdpPacket &r) {
        /* repair header: base_seq at +32, row_id at +37 */
        const uint32_t base = static_cast<uint32_t>(r.bytes[32]) | (static_cast<uint32_t>(r.bytes[33]) << 8) |
                              (static_cast<uint32_t>(r.bytes[34]) << 16) | (static_cast<uint32_t>(r.bytes[35]) << 24);
        const uint32_t lane = base % g.lanes;
        const uint32_t b = (base - kPktBase) / (g.lanes * g.block);
        Blk &k = blk_of(lane, b);
        bool lose = burst_hit(f);
        if (mode == 0 && r.bytes[37] == kFecXorRowId && (b % 2u) == 0u && f + clean_tail < frames) lose = true;
        if (lose) ++dropped_rep; else { ++k.rows; rx.ingest_packet(r.bytes, r.len); }
    };
    auto pop = [&](uint32_t f) {
        rx.pop_frame(kSeqBase + static_cast<uint64_t>(f) * n, out.data());
        if (out == pcm[f]) { ++exact; exact_f[f] = 1u; }
    };
    for (uint32_t f = 0u; f < frames; ++f) {
        pcm[f] = generate_signal(SignalType::StudioHarmonicMix, ch, n, 24u, f);
        const uint64_t sseq = kSeqBase + static_cast<uint64_t>(f) * n;
        fr.clear();
        CHECK(sp.packetize_superframe(pcm[f].data(), sseq, samples_to_ns(sseq), fr), "sf packetize");
        segs += static_cast<uint32_t>(fr.size());
        for (auto &p : fr) {
            if (seq == 0u) ++wrapped;
            stamp_pkt_seq(p, seq++);
            ++media;
            const uint32_t lane = p.pkt_seq % g.lanes;
            const uint32_t pos  = lane_cnt[lane] % g.block;
            const uint32_t b    = lane_cnt[lane]++ / g.block;
            Blk &k = blk_of(lane, b);
            bool lose = burst_hit(f);
            if (f + clean_tail < frames) {
                if (mode == 0 && (b % 2u) == 0u && pos == 7u) lose = true;
                if (mode == 1 && lane == 0u && (pos == 3u || pos == g.block - 12u)) lose = true;
            }
            if (lose) { ++dropped_media; ++k.lost; k.lost_frames.push_back(f); }
            else rx.ingest_packet(p.bytes, p.len);
            EncodedUdpPacket r{};
            if (r6.push_media_packet(p.pkt_seq, p.bytes, p.len)) while (r6.pop_repair_packet(9u, sseq, 0u, n, r)) ingest_rep(f, r);
        }
        if (f >= lag) pop(f - lag);
    }
    { EncodedUdpPacket r{}; while (r6.pop_repair_packet(9u, 0u, 0u, n, r, true)) ingest_rep(frames - 1u, r); }
    for (uint32_t f = frames - lag; f < frames; ++f) pop(f);

    uint64_t expect_rec = 0u;
    uint32_t unrec = 0u;
    std::vector<uint8_t> bad(frames, 0u);
    for (const Blk &k : blk) {
        if (k.lost <= k.rows) { expect_rec += k.lost; continue; }
        unrec += k.lost;
        for (uint32_t f : k.lost_frames) bad[f] = 1u;
    }
    uint32_t expect_exact = 0u;
    for (uint32_t f = 0u; f < frames; ++f) if (!(bad[f] != 0u || (f > 0u && bad[f - 1u] != 0u))) ++expect_exact;
    const RxMatrixStats &st = rx.stats();
    static const char *names[3] = { "media+P per block", "2 media per block", "datagram runs" };
    std::printf("RAID-6 %u+2 x%u + v3 mtu=%zu lag=%u [%s run=%u period=%u]: frames=%u segments/frame=%.2f media=%u dropped media=%u repair=%u pkt_seq 0x%08X..0x%08X wrapped=%u "
                "fec_recovered=%llu (oracle %llu, unrecoverable %u) exact=%u/%u\n",
                g.block, g.lanes, mtu, lag, names[mode], mode == 2 ? run : 0u, period, frames, static_cast<double>(segs) / frames, media, dropped_media, dropped_rep, kPktBase, seq - 1u, wrapped,
                static_cast<unsigned long long>(st.packets_fec_recovered), static_cast<unsigned long long>(expect_rec), unrec, exact, frames);
    CHECK(wrapped == 1u, "pkt_seq must cross 2^32");
    CHECK(dropped_media > 0u, "pattern dropped nothing");
    if (must_heal) CHECK(unrec == 0u, "RAID-6 pattern %d left %u media unrecoverable", mode, unrec);
    CHECK(st.packets_fec_recovered == expect_rec, "recovered %llu, oracle %llu", static_cast<unsigned long long>(st.packets_fec_recovered),
          static_cast<unsigned long long>(expect_rec));
    CHECK(exact == expect_exact && (!must_heal || exact == frames), "exact %u/%u (oracle %u)", exact, frames, expect_exact);
}


/* v1.8.0: zero-copy RAID-6 (iov spans, store-or-accumulate, no clears) == copy path == naive reference, byte for byte */
static void test_raid6_iov_identity(size_t mtu) {
    const Raid6Geometry g = raid6_geometry_for(mtu);
    const size_t stride = fec_sym_stride_for(mtu), maxlen = fec_media_bytes_for(mtu);
    Raid6Encoder a(stride, g), b(stride, g);
    std::vector<std::vector<uint8_t>> pk;
    uint32_t rng = 12345u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    uint32_t seq = kPktBase, rows = 0u, mism = 0u;
    struct RefBlk { std::vector<uint8_t> p, q; uint32_t base = 0u, count = 0u; uint16_t maxs = 0u; };
    std::vector<RefBlk> ref(g.lanes);
    std::vector<std::vector<uint8_t>> ref_rows; /* P, Q of every closed block in closing order per lane, checked by base/row */
    auto check = [&](const EncodedUdpPacket &x, const FecRepairIov &y) {
        ++rows;
        if (x.len != sizeof(y.hdr) + y.sym_len || std::memcmp(x.bytes, y.hdr, sizeof(y.hdr)) != 0 ||
            std::memcmp(x.bytes + sizeof(y.hdr), y.sym, y.sym_len) != 0) ++mism;
        /* naive: rebuild P or Q of that block from the stored packets */
        const uint32_t base = static_cast<uint32_t>(x.bytes[32]) | (static_cast<uint32_t>(x.bytes[33]) << 8) |
                              (static_cast<uint32_t>(x.bytes[34]) << 16) | (static_cast<uint32_t>(x.bytes[35]) << 24);
        const uint32_t cnt = x.bytes[36];
        const bool is_p = x.bytes[37] == kFecXorRowId;
        std::vector<uint8_t> acc(stride, 0u);
        size_t ms = 0u;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const std::vector<uint8_t> &m = pk[base + j * g.lanes - kPktBase];
            const uint8_t c = is_p ? 1u : gf256_cauchy_coef(kRaid6RowId, static_cast<uint8_t>((g.lanes > 1u ? base / g.lanes + j : j) & 0x7Fu));
            std::vector<uint8_t> sym(m.size() + 2u);
            sym[0] = static_cast<uint8_t>(m.size() & 0xFFu); sym[1] = static_cast<uint8_t>(m.size() >> 8);
            std::memcpy(sym.data() + 2u, m.data(), m.size());
            for (size_t i = 0u; i < sym.size(); ++i) acc[i] ^= gf256_mul(sym[i], c);
            ms = std::max(ms, sym.size());
        }
        if (ms != y.sym_len || std::memcmp(acc.data(), y.sym, ms) != 0) ++mism;
    };
    for (uint32_t k = 0u; k < 3000u; ++k, ++seq) {
        const size_t len = 39u + rnd() % (maxlen - 38u);
        std::vector<uint8_t> m(len);
        for (auto &v : m) v = static_cast<uint8_t>(rnd());
        pk.push_back(m);
        const uint16_t h = static_cast<uint16_t>(1u + rnd() % 38u);
        const bool da = a.push_media_packet(seq, m.data(), static_cast<uint16_t>(len));
        const bool db = b.push_media_iov(seq, m.data(), h, m.data() + h, static_cast<uint16_t>(len - h));
        CHECK(da == db, "due mismatch");
        EncodedUdpPacket x{};
        FecRepairIov y{};
        while (a.pop_repair_packet(9u, 1u, 2u, 48u, x)) { CHECK(b.pop_repair_iov(9u, 1u, 2u, 48u, y), "iov row missing"); check(x, y); }
    }
    EncodedUdpPacket x{};
    FecRepairIov y{};
    while (a.pop_repair_packet(9u, 1u, 2u, 48u, x, true)) { CHECK(b.pop_repair_iov(9u, 1u, 2u, 48u, y, true), "iov flush row missing"); check(x, y); }
    std::printf("RAID-6 zero-copy identity mtu=%zu (%u+2 x%u, P+%u Q+%u): rows=%u mismatches=%u\n", mtu, g.block, g.lanes, g.delay_p, g.delay_q, rows, mism);
    CHECK(rows > 100u && mism == 0u, "RAID-6 iov path differs");
}

/* v3 container: segments are 100 % full but the last, every tile decodes from whatever segments arrived */
static void test_v3_container() {
    const uint16_t ch = 256u, n = 48u;
    const ulac_config_t cfg = l0_cfg(ch, n);
    SfPacketizer sp;
    sp.configure(cfg, 3u, fec_media_bytes_for(1472u));
    const std::vector<int32_t> pcm = generate_signal(SignalType::StudioHarmonicMix, ch, n, 24u, 11u);
    std::vector<EncodedUdpPacket> fr;
    CHECK(sp.packetize_superframe(pcm.data(), kSeqBase, 0u, fr), "packetize v3");
    CHECK(sp.tiles() == 8u, "8 wide tiles, got %llu", static_cast<unsigned long long>(sp.tiles()));
    const uint32_t K = static_cast<uint32_t>(fr.size());
    size_t sum = 0u;
    uint8_t tbl[16] = {};
    for (uint32_t k = 0u; k < K; ++k) {
        EncodedUdpPacket &p = fr[k];
        stamp_pkt_seq(p, k);
        ParsedChronoPacket pp{};
        SfSegment sg{};
        CHECK(parse_chrono_packet(p.bytes, p.len, pp) && parse_sf_segment(pp, sg), "parse v3 seg %u", k);
        CHECK(chrono_proto(pp.hdr) == kChronoProtoVerSf && sg.idx == k && sg.count == K && sg.tiles == 8u, "v3 header");
        CHECK(p.len <= fec_media_bytes_for(1472u), "segment %u B over budget", p.len);
        if (k + 1u < K) CHECK(sg.len == sp.segment_capacity(), "segment %u not full (%zu of %u)", k, sg.len, sp.segment_capacity());
        CHECK(sg.offset == sum, "offset");
        if (k == 0u) std::memcpy(tbl, sg.data, 16u);
        sum += sg.len;
        /* malformed: idx >= count, 0 / 9 tiles, offset beyond total, ghost flag */
        EncodedUdpPacket bad = p;
        bad.bytes[3] = static_cast<uint8_t>(K); CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "idx >= count accepted");
        bad = p; bad.bytes[5] = 0u; CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "0 tiles accepted");
        bad = p; bad.bytes[5] = 9u; CHECK(!parse_chrono_packet(bad.bytes, bad.len, pp), "9 tiles accepted");
        bad = p; bad.bytes[34] = 0xFFu;
        if (parse_chrono_packet(bad.bytes, bad.len, pp)) CHECK(!parse_sf_segment(pp, sg), "offset beyond total accepted");
    }
    CHECK(sum == sp.superframe_bytes(), "bytes %zu vs %llu", sum, static_cast<unsigned long long>(sp.superframe_bytes()));
    /* drop segment 3: exactly the tiles overlapping it are missing, every other tile is bit-exact */
    const uint32_t drop = 3u;
    ChronoRxMatrix rx;
    rx.configure(ch, n, 24u, false, false, true, 16u, 256u);
    for (uint32_t k = 0u; k < K; ++k) if (k != drop) rx.ingest_packet(fr[k].bytes, fr[k].len);
    const size_t d0 = static_cast<size_t>(drop) * sp.segment_capacity(), d1 = d0 + sp.segment_capacity();
    std::vector<int32_t> out(static_cast<size_t>(ch) * n);
    CHECK(!rx.frame_complete(kSeqBase), "frame complete despite a lost segment");
    rx.pop_frame(kSeqBase, out.data());
    size_t a = 16u;
    uint32_t lost_tiles = 0u, good_tiles = 0u;
    for (uint32_t t = 0u; t < 8u; ++t) {
        const size_t len = static_cast<size_t>(tbl[2u * t]) | (static_cast<size_t>(tbl[2u * t + 1u]) << 8);
        const bool hit = a < d1 && a + len > d0;
        const bool same = std::equal(out.begin() + static_cast<std::ptrdiff_t>(t * 32u * n), out.begin() + static_cast<std::ptrdiff_t>((t + 1u) * 32u * n),
                                     pcm.begin() + static_cast<std::ptrdiff_t>(t * 32u * n));
        if (hit) ++lost_tiles; else { ++good_tiles; CHECK(same, "tile %u not hit by the loss but not bit-exact", t); }
        a += len;
    }
    CHECK(lost_tiles >= 1u && lost_tiles <= 2u, "lost tiles %u", lost_tiles);
    std::printf("v3 container: %u segments of %u B (last %zu B), superframe %llu B; segment %u lost -> %u tile(s) to PLC, %u tiles bit-exact\n",
                K, sp.segment_capacity(), sum - static_cast<size_t>(K - 1u) * sp.segment_capacity(),
                static_cast<unsigned long long>(sp.superframe_bytes()), drop, lost_tiles, good_tiles);
}

/*
 * v1.7.2 --rx-threads: the RX chain (v3 RAID-6 x4 ingest with losses, deferred parallel tile decode, pop, ASRC
 * units with a moving PLL phase so the step is not 1.0, 5 silent channels so the last unit is short) gives the
 * same bytes on 1, 2, 3 and 4 threads. Also the TSan target for the worker pool.
 */
static void test_rx_threads_identical() {
    const uint16_t ch = 256u, n = 96u;
    const uint32_t frames = 60u;
    const ulac_config_t cfg = l0_cfg(ch, n);
    SfPacketizer sp;
    sp.configure(cfg, 9u, fec_media_bytes_for(1472u));
    Raid6Encoder r6;
    std::vector<std::vector<EncodedUdpPacket>> wire(frames);
    uint32_t seq = kPktBase, k = 0u;
    for (uint32_t f = 0u; f < frames; ++f) {
        std::vector<int32_t> pcm = generate_signal(SignalType::StudioHarmonicMix, ch, n, 24u, f);
        for (uint32_t c = 200u; c < 205u; ++c) std::memset(pcm.data() + static_cast<size_t>(c) * n, 0, n * sizeof(int32_t));
        std::vector<EncodedUdpPacket> fr;
        CHECK(sp.packetize_superframe(pcm.data(), kSeqBase + static_cast<uint64_t>(f) * n, 0u, fr), "packetize");
        for (auto &p : fr) {
            stamp_pkt_seq(p, seq++);
            if ((k++ % 53u) != 7u) wire[f].push_back(p); /* ~2 % single losses: FEC rebuilds them */
            EncodedUdpPacket r{};
            if (r6.push_media_packet(p.pkt_seq, p.bytes, p.len)) while (r6.pop_repair_packet(9u, 0u, 0u, n, r)) wire[f].push_back(r);
        }
    }
    uint64_t ref_pop = 0u, ref_dac = 0u;
    for (uint32_t thr = 1u; thr <= 4u; ++thr) {
        ulac::sync::WorkerPool pool;
        CHECK(pool.start(thr, 20u) == thr, "pool threads");
        ChronoRxMatrix rx;
        rx.configure(ch, n, 24u, true, false, true, 24u, 256u);
        PlayoutBuffer pb;
        pb.configure(ch, n, 24u, ULAC_BUFFER_LOCKED, 576u, 2u * n, 1900u, false, 2048u);
        if (thr > 1u) { rx.set_worker_pool(&pool); pb.set_worker_pool(&pool); }
        std::vector<int32_t> out(static_cast<size_t>(ch) * n), dac(out.size());
        uint64_t hp = 1469598103934665603ULL, hd = hp;
        const uint32_t lag = 8u;
        auto pop = [&](uint32_t f) {
            rx.pop_frame(kSeqBase + static_cast<uint64_t>(f) * n, out.data());
            for (int32_t v : out) hp = (hp ^ static_cast<uint32_t>(v)) * 1099511628211ULL;
            pb.push_frame(out.data());
            pb.set_media_phase_q8(static_cast<int32_t>((f * 37u) % 512u) - 256); /* PLL keeps moving: ASRC step != 1.0 */
            pb.pull_frame(dac.data());
            for (int32_t v : dac) hd = (hd ^ static_cast<uint32_t>(v)) * 1099511628211ULL;
        };
        for (uint32_t f = 0u; f < frames; ++f) {
            for (auto &p : wire[f]) rx.ingest_packet(p.bytes, p.len);
            if (f >= lag) pop(f - lag);
        }
        for (uint32_t f = frames - lag; f < frames; ++f) pop(f);
        if (thr == 1u) { ref_pop = hp; ref_dac = hd; }
        std::printf("rx-threads %u (placement %s): popped PCM hash %016llx, ASRC output hash %016llx, pool jobs %llu, fec_recovered %llu\n", thr, pool.placement(),
                    static_cast<unsigned long long>(hp), static_cast<unsigned long long>(hd), static_cast<unsigned long long>(pool.jobs()),
                    static_cast<unsigned long long>(rx.stats().packets_fec_recovered));
        CHECK(hp == ref_pop && hd == ref_dac, "rx-threads %u output differs from 1 thread", thr);
        CHECK(thr == 1u || pool.jobs() > 0u, "pool unused");
    }
}

int main() {
    test_time_math();
    test_ptp_thermal_drift();
    run_wrap(true, 4u, 97u, 240u);   /* XOR: bursts of 4 every 97 datagrams (one per block: all heal unless the burst hits the parity) */
    run_wrap(true, 1u, 23u, 240u);   /* XOR: single losses every 23 (~3 per block: oracle decides) */
    run_wrap(false, 1u, 29u, 240u);  /* Cauchy GF(2^8): single losses every 29 */
    run_wrap(false, 6u, 160u, 240u); /* Cauchy GF(2^8), 8 lanes: bursts of 6 */
    test_v2_container();
    test_v3_container();
    test_raid6_iov_identity(1472u);
    test_raid6_iov_identity(8900u);
    run_raid6_v3(0, 0u, 240u);
    run_raid6_v3(1, 0u, 240u);
    /* runs of 8: one run per lane block (media + its Q row span ~136 + 17 datagrams on the wire) */
    run_raid6_v3(2, 167u, 240u);
    run_raid6_v3(2, 211u, 240u);
    run_raid6_v3(2, 173u, 240u, true, 7u);
    run_raid6_v3(2, 149u, 240u, false); /* runs of 8 every 149: a run can take 2 media and the next one that block's Q: oracle only */
    run_raid6_v3(2, 89u, 240u, false);  /* runs of 8 every 89: 2 runs can hit one block: beyond 2 erasures, oracle only */
    run_raid6_v3(2, 61u, 240u, false, 9u); /* runs of 9 > 8: a lane can lose 3 of a block, oracle only */
    /* v1.7.2 jumbo frames: 8900 B datagrams (sym_stride 8960), same RAID-6 guarantees */
    run_raid6_v3(0, 0u, 240u, true, 8u, 8900u);
    run_raid6_v3(1, 0u, 240u, true, 8u, 8900u);
    run_raid6_v3(2, 41u, 240u, true, 2u, 8900u);   /* 1 lane x 16: runs of 2 heal (v1.7.2 4 x 32: runs of 8, 55-frame lag) */
    run_raid6_v3(2, 43u, 240u, false, 3u, 8900u);  /* runs of 3 > 2: oracle only */
    test_const_channels();
    test_rx_threads_identical();
    test_playout_ring_at_age();
    if (fails == 0) std::printf("test_24x7_wraparound: PASS\n");
    else std::printf("test_24x7_wraparound: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
