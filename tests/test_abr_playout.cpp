/* v1.5 regression: loss/inflation-driven ABR, 250 ms playout buffer, two-speed relaxation, FEC decoder expiry */
#include "ulac_abr.hpp"
#include "ulac_fec.hpp"
#include "ulac_packet.hpp"
#include "ulac_playout.hpp"
#include "ulac_rx_matrix.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace ulac::sync;
using namespace ulac::transport;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

static uint32_t rng_state = 12345u;
static uint32_t rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

/* Stationary Wi-Fi: jitter P99 2.5 .. 4.0 ms, median transit wandering up to 3 ms */
static ChronoFeedback wifi() {
    ChronoFeedback f{};
    f.jitter_p99_us       = static_cast<uint16_t>(2500u + rnd() % 1500u);
    f.owd_inflation_us    = static_cast<uint16_t>(rnd() % 3000u);
    f.buffer_pressure_pct = 12u;
    f.buffer_headroom_samples = 300;
    return f;
}

static void abr_cycle() {
    AbrController a;
    a.configure(ULAC_QUALITY_ADAPTIVE);

    for (int i = 0; i < 600; ++i) CHECK(a.on_feedback(wifi()).state_level == 0u, "left L0 on pure jitter at report %d", i);

    /* One isolated 16-packet burst (4 % of one 100 ms window) is not a degraded link */
    ChronoFeedback b = wifi();
    b.pre_fec_loss_q16 = 2621u; b.max_burst_len = 16u; b.post_fec_loss_q16 = 1000u;
    CHECK(a.on_feedback(b).state_level == 0u, "isolated burst");
    for (int i = 0; i < 50; ++i) CHECK(a.on_feedback(wifi()).state_level == 0u, "after isolated burst");

    /* 8 % storm: L0 -> L3 */
    int t_l1 = -1, t_l3 = -1;
    for (int i = 0; i < 60; ++i) {
        ChronoFeedback s = wifi();
        s.pre_fec_loss_q16 = 5243u; s.max_burst_len = 4u;
        const auto d = a.on_feedback(s);
        if (t_l1 < 0 && d.state_level >= 1u) t_l1 = i + 1;
        if (t_l3 < 0 && d.state_level == 3u) t_l3 = i + 1;
    }
    CHECK(t_l1 > 0 && t_l1 <= 3, "first reaction after %d reports", t_l1);
    CHECK(t_l3 > 0 && t_l3 <= 10, "L3 after %d reports", t_l3);

    /* Storm over, same jitter: L3 -> L2 -> L1 -> L0, 2.5 .. 3.5 s per step */
    int step[4] = { -1, -1, -1, 0 };
    uint8_t prev = 3u;
    for (int i = 1; i <= 110; ++i) {
        const uint8_t l = a.on_feedback(wifi()).state_level;
        CHECK(l == prev || l + 1u == prev, "non-monotone recovery %u -> %u", prev, l);
        if (l != prev) step[l] = i;
        prev = l;
    }
    CHECK(step[0] > 0, "never returned to L0");
    for (int l = 2; l >= 0; --l) {
        const int d = step[l] - step[l + 1];
        CHECK(d >= 25 && d <= 35, "step to L%d took %d reports", l, d);
    }
    CHECK(a.current().profile == ULAC_PROFILE_L0 && a.current().fec_overhead_pct == 0u && !a.current().enable_ghost, "final state not L0");
    std::printf("abr: L1 after %d, L3 after %d reports; back L2/L1/L0 at %d/%d/%d reports\n", t_l1, t_l3, step[2], step[1], step[0]);

    /* Moderate thresholds */
    const struct { uint16_t q16; uint8_t lvl; } th[] = { { 200u, 0u }, { 655u, 1u }, { 1966u, 2u }, { 3932u, 3u } };
    for (const auto &t : th) {
        a.reset();
        for (int i = 0; i < 20; ++i) { ChronoFeedback s = wifi(); s.pre_fec_loss_q16 = t.q16; a.on_feedback(s); }
        CHECK(a.current().state_level == t.lvl, "loss q16 %u -> L%u", t.q16, a.current().state_level);
    }
    /* Bufferbloat and buffer ceiling, both without loss, both reversible */
    for (int k = 0; k < 2; ++k) {
        a.reset();
        for (int i = 0; i < 3; ++i) {
            ChronoFeedback s = wifi();
            if (k == 0) s.owd_inflation_us = 12000u; else s.buffer_pressure_pct = 90u;
            a.on_feedback(s);
        }
        CHECK(a.current().state_level == 1u, "trigger %d -> L%u", k, a.current().state_level);
        for (int i = 0; i < 40; ++i) a.on_feedback(wifi());
        CHECK(a.current().state_level == 0u, "trigger %d did not recover", k);
    }
}

static void feedback_wire() {
    ChronoFeedback f = wifi(), g{};
    f.owd_inflation_us = 8123u; f.buffer_pressure_pct = 77u;
    uint8_t w[kFeedbackBytes];
    serialize_feedback(f, w);
    CHECK(parse_feedback(w, sizeof(w), g) && g.owd_inflation_us == 8123u && g.buffer_pressure_pct == 77u, "feedback v2 round trip");
    w[21] ^= 1u;
    CHECK(!parse_feedback(w, sizeof(w), g), "feedback CRC");
}

/* 1 kHz push / pull with a 120 ms radio pause every second */
static void playout_250ms() {
    PlayoutBuffer pb;
    std::vector<int32_t> fr(48, 1), out(48);
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 7680u, 144u, 12000u);
    CHECK(pb.target_delay_samples() == 7680u, "160 ms target refused: %u", pb.target_delay_samples());
    for (int i = 0; i < 161; ++i) pb.push_frame(fr.data(), 120000u, 0);
    for (int ms = 0; ms < 15000; ++ms) {
        const int ph = ms % 1000;
        if (ph >= 120) pb.push_frame(fr.data(), 120000u, 0);
        if (ph == 120) for (int i = 0; i < 120; ++i) pb.push_frame(fr.data(), 120000u, 0);
        pb.set_media_phase_q8(ph < 120 ? (ph + 1) * 48 * 256 : 0);
        pb.pull_frame(out.data());
    }
    CHECK(pb.stats().underruns == 0u && pb.stats().overruns == 0u, "120 ms pauses: underruns=%llu overruns=%llu",
          static_cast<unsigned long long>(pb.stats().underruns), static_cast<unsigned long long>(pb.stats().overruns));
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 99999u, 144u, 99999u);
    CHECK(pb.target_delay_samples() == 12000u, "ceiling %u", pb.target_delay_samples());
}

static void playout_relax() {
    PlayoutBuffer pb;
    std::vector<int32_t> fr(48, 1), out(48);
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 1104u, 144u, 3600u); /* start at 23 ms */
    for (int i = 0; i < 24; ++i) pb.push_frame(fr.data(), 300u, 0);
    int t10 = -1;
    int64_t worst = 0;
    for (int ms = 0; ms < 20000; ++ms) {
        pb.push_frame(fr.data(), (ms % 100 == 0) ? 2500u : 300u, 0);
        pb.pull_frame(out.data());
        worst = std::max<int64_t>(worst, std::llabs(static_cast<int64_t>(pb.asrc_step_q32()) - static_cast<int64_t>(kUnitStepQ32)));
        if (t10 < 0 && pb.fill_samples() <= 480u) t10 = ms;
    }
    const int64_t ppm = worst * 1000000LL / static_cast<int64_t>(kUnitStepQ32);
    CHECK(t10 > 0 && t10 <= 10000, "23 -> 10 ms took %d ms", t10);
    CHECK(ppm <= 2400, "resampler reached %lld ppm", static_cast<long long>(ppm));
    CHECK(pb.stats().underruns == 0u, "relaxation underruns");
    CHECK(pb.pll_integrator_ppm() >= -3 && pb.pll_integrator_ppm() <= 3, "relaxation leaked into crystal integrator: %d ppm", pb.pll_integrator_ppm());
    std::printf("playout: 23 -> 10 ms in %d ms, worst step %lld ppm, integrator %d ppm\n", t10, static_cast<long long>(ppm), pb.pll_integrator_ppm());
}

/* Cold start: 58 ms, floor 52 ms for 3 s, a 48 ms queue at 1.3 s, then 22 ms */
static void playout_cold_start() {
    PlayoutBuffer pb;
    std::vector<int32_t> fr(48, 1), out(48);
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 2784u, 2496u, 3600u);
    for (int i = 0; i < 59; ++i) pb.push_frame(fr.data(), 300u, 0);
    int64_t worst = 0, worst_near = 0;
    for (int ms = 0; ms < 19650; ++ms) {
        if (ms == 2650) { pb.forget_peaks(); pb.set_min_delay(1056u); }
        pb.push_frame(fr.data(), ms == 1000 ? 48000u : 2000u, 0);
        const uint32_t before = pb.fill_samples();
        pb.pull_frame(out.data());
        const int64_t d = std::llabs(static_cast<int64_t>(pb.asrc_step_q32()) - static_cast<int64_t>(kUnitStepQ32));
        worst = std::max(worst, d);
        if (before <= pb.target_delay_samples() + 14u * 48u) worst_near = std::max(worst_near, d);
        if (ms < 2650) CHECK(pb.target_delay_samples() >= 2400u && pb.fill_samples() >= 2400u, "cold floor broken at %d ms", ms);
    }
    const int64_t u = static_cast<int64_t>(kUnitStepQ32);
    CHECK(worst * 1000000LL / u <= 2400 && worst * 1000000LL / u > 1800, "deep drain %lld ppm", static_cast<long long>(worst * 1000000LL / u));
    CHECK(worst_near * 1000000LL / u <= 1800, "near target %lld ppm", static_cast<long long>(worst_near * 1000000LL / u));
    CHECK(pb.fill_samples() >= 1056u && pb.fill_samples() <= 1248u, "after 20 s: %u samples", pb.fill_samples());
    CHECK(pb.stats().underruns == 0u, "cold start underruns");
    std::printf("cold start: 58 -> %.1f ms in 20 s, worst %lld ppm, %lld ppm within 14 ms of the target\n", pb.fill_samples() / 48.0,
                static_cast<long long>(worst * 1000000LL / u), static_cast<long long>(worst_near * 1000000LL / u));
}

/* Envelope: one 10 ms pause -> 12.5 ms at once, held 4 s, then -0.8 ms/s; start-up spikes ignored */
static void playout_envelope() {
    PlayoutBuffer pb;
    std::vector<int32_t> fr(48, 1), out(48);
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 1104u, 144u, 3600u);
    for (int i = 0; i < 50; ++i) { pb.push_frame(fr.data(), i == 10 ? 30000u : 300u, 0); if (i >= 24) pb.pull_frame(out.data()); }
    for (int i = 0; i < 1000; ++i) { pb.push_frame(fr.data(), 300u, 0); pb.pull_frame(out.data()); }
    CHECK(pb.target_delay_samples() <= 210u, "handshake spike leaked: target %u", pb.target_delay_samples());
    pb.push_frame(fr.data(), 10000u, 0); pb.pull_frame(out.data());
    CHECK(pb.target_delay_samples() == 600u, "peak attack: %u", pb.target_delay_samples());
    for (int i = 0; i < 3990; ++i) { pb.push_frame(fr.data(), 300u, 0); pb.pull_frame(out.data()); }
    CHECK(pb.target_delay_samples() == 600u, "peak hold: %u", pb.target_delay_samples());
    for (int i = 0; i < 5010; ++i) { pb.push_frame(fr.data(), 300u, 0); pb.pull_frame(out.data()); }
    /* 5 s * 0.8 ms/s = 4 ms = 192 samples (Q8 truncation allows a little less) */
    CHECK(pb.target_delay_samples() >= 404u && pb.target_delay_samples() <= 414u, "peak decay: %u", pb.target_delay_samples());
}

/* 4 packets per frame, 1 kHz: a burst of n packets is n / 400 of one 100 ms report */
static void startup_umbrella() {
    AbrController a;
    a.configure(ULAC_QUALITY_ADAPTIVE);
    auto lost = [](uint32_t n) { ChronoFeedback f = wifi(); f.pre_fec_loss_q16 = static_cast<uint16_t>(n * 65536u / 400u); f.max_burst_len = static_cast<uint16_t>(n); f.post_fec_loss_q16 = 2000u; return f; };
    auto safe = [&] { const auto &d = a.current(); return d.profile == ULAC_PROFILE_L0 && d.fec_overhead_pct == 20u && d.ghost_delay == 6u && d.enable_ghost; };

    for (uint32_t burst_at : { 1u, 11u, 19u, 29u, 33u }) {
        a.begin_stream();
        CHECK(safe(), "umbrella not up at start");
        uint32_t off = 0u;
        for (uint32_t r = 1u; r <= 80u; ++r) {
            if (r == burst_at) { ChronoFeedback al = lost(31u); al.flags = kFeedbackFlagAlert; a.on_feedback(al); a.on_feedback(lost(31u)); }
            else a.on_feedback(wifi());
            a.on_stream_time(r * 100u);
            CHECK(a.current().state_level == 0u, "31-packet wake-up burst at %u00 ms cost L0 at %u00 ms", burst_at, r);
            if (r < 35u) CHECK(safe(), "umbrella fell early at %u00 ms", r);
            if (off == 0u && !a.umbrella()) off = r;
        }
        CHECK(off >= 39u && off <= 45u, "umbrella off at %u00 ms", off);
        CHECK(a.current().fec_overhead_pct == 0u && !a.current().enable_ghost && a.current().ghost_delay == 3u, "not back to L0 + 0 %%");
    }
    /* Real storm inside the umbrella: 5 % from the first report on */
    a.begin_stream();
    uint32_t t1 = 0u, t2 = 0u;
    for (uint32_t r = 1u; r <= 12u; ++r) {
        const auto d = a.on_feedback(lost(20u));
        a.on_stream_time(r * 100u);
        if (t1 == 0u && d.state_level >= 1u) t1 = r;
        if (t2 == 0u && d.state_level >= 2u) t2 = r;
        CHECK(d.fec_overhead_pct >= 20u && d.enable_ghost, "protection dropped in a storm");
    }
    CHECK(t1 > 0u && t1 <= 4u && t2 > 0u && t2 <= 5u, "storm under umbrella: L1 at %u00 ms, L2 at %u00 ms", t1, t2);
    /* A trickle of loss must not hold the umbrella open for ever */
    a.begin_stream();
    for (uint32_t r = 1u; r <= 80u; ++r) { a.on_feedback(lost(1u)); a.on_stream_time(r * 100u); }
    CHECK(!a.umbrella(), "umbrella stuck");
    /* Silent reverse path from the start: L0 is held for 3.5 s */
    a.begin_stream();
    a.on_stream_time(3499u); a.on_silence(3499u);
    /* Blind-Shield lifts the umbrella's 20 % to its own 25 %; the profile must not move */
    CHECK(a.current().profile == ULAC_PROFILE_L0 && a.current().fec_overhead_pct == 25u && a.current().enable_ghost && a.current().ghost_delay == 6u,
          "silence cost L0 under the umbrella");
    a.on_stream_time(3600u); a.on_silence(3600u);
    CHECK(a.current().profile == ULAC_PROFILE_L1, "silence after the umbrella window ignored");
    std::printf("umbrella: storm -> L1/L2 after %u/%u reports\n", t1, t2);
}

/* One 88 ms scan pause versus the 92 ms / 1 Hz pauses of macOS AWDL */
static void playout_two_spikes() {
    PlayoutBuffer pb;
    std::vector<int32_t> fr(48, 1), out(48);
    auto run = [&](int n) { for (int i = 0; i < n; ++i) { pb.push_frame(fr.data(), 2000u, 0); pb.pull_frame(out.data()); } };
    auto start = [&] { pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 1152u, 864u, 7200u); for (int i = 0; i < 25; ++i) pb.push_frame(fr.data(), 2000u, 0); run(2000); };
    /* 18 ms floor: a 22 ms pause counts in full (24.5 ms), a lone 88 ms one is cut at 18 + 12 = 30 ms */
    start();
    pb.push_frame(fr.data(), 22000u, 0); pb.pull_frame(out.data());
    CHECK(pb.target_delay_samples() == 1176u, "single 22 ms spike: %u", pb.target_delay_samples());
    start();
    pb.push_frame(fr.data(), 88000u, 0); pb.pull_frame(out.data());
    CHECK(pb.target_delay_samples() == 1440u, "single 88 ms spike moved the target to %u", pb.target_delay_samples());
    /* second one 5 s later is still isolated */
    run(5000);
    pb.push_frame(fr.data(), 88000u, 0); pb.pull_frame(out.data());
    CHECK(pb.target_delay_samples() == 1440u, "spikes 5 s apart: %u", pb.target_delay_samples());
    /* 1 Hz x 92 ms: the second opens up to 94.5 ms, and it stays there */
    start();
    pb.push_frame(fr.data(), 92000u, 0); pb.pull_frame(out.data());
    CHECK(pb.target_delay_samples() == 1440u, "first AWDL pause: %u", pb.target_delay_samples());
    for (int k = 0; k < 10; ++k) {
        run(999);
        if (k > 0) CHECK(pb.target_delay_samples() == 4536u, "AWDL target lost before pause %d: %u", k, pb.target_delay_samples());
        pb.push_frame(fr.data(), 92000u, 0); pb.pull_frame(out.data());
        CHECK(pb.target_delay_samples() == 4536u, "AWDL pause %d: %u", k + 2, pb.target_delay_samples());
    }
    /* live floor: 28 ms while the radio wakes up, 18 ms after that */
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 1344u, 1344u, 7200u);
    for (int i = 0; i < 29; ++i) pb.push_frame(fr.data(), 2000u, 0);
    run(3000);
    CHECK(pb.target_delay_samples() == 1344u, "wake-up floor: %u", pb.target_delay_samples());
    pb.set_min_delay(864u);
    run(10);
    CHECK(pb.target_delay_samples() == 864u, "floor after wake-up: %u", pb.target_delay_samples());
    /* ceiling still rules */
    pb.configure(1u, 48u, 24u, ULAC_BUFFER_ADAPTIVE, 1152u, 864u, 3600u);
    for (int i = 0; i < 25; ++i) pb.push_frame(fr.data(), 2000u, 0);
    run(2000);
    for (int k = 0; k < 2; ++k) { pb.push_frame(fr.data(), 92000u, 0); pb.pull_frame(out.data()); run(999); }
    CHECK(pb.target_delay_samples() == 3600u, "ceiling: %u", pb.target_delay_samples());
}

static void blind_shield() {
    AbrController a;
    a.configure(ULAC_QUALITY_ADAPTIVE);
    for (int i = 0; i < 60; ++i) a.on_feedback(wifi());
    auto d = a.on_silence(350u);
    CHECK(d.fec_overhead_pct == 0u && !a.blind_shield(), "shield too early");
    d = a.on_silence(351u);
    CHECK(d.profile == ULAC_PROFILE_L0 && d.fec_overhead_pct == 25u && d.enable_ghost, "shield not up");
    d = a.on_silence(2500u);
    CHECK(d.profile == ULAC_PROFILE_L0, "left L0 before 2.5 s");
    d = a.on_silence(2501u); d = a.on_silence(9000u);
    CHECK(d.profile == ULAC_PROFILE_L1 && d.fec_overhead_pct == 25u && d.enable_ghost, "long blackout must cost exactly one level");
    d = a.on_feedback(wifi()); d = a.on_feedback(wifi());
    CHECK(a.blind_shield() && d.profile == ULAC_PROFILE_L1, "shield dropped too early");
    d = a.on_feedback(wifi());
    CHECK(d.profile == ULAC_PROFILE_L0 && d.fec_overhead_pct == 0u && !d.enable_ghost, "shield not lifted");
    /* Blackout that ends in a storm: protection stays, quality follows the measured loss */
    a.reset();
    a.on_silence(400u);
    ChronoFeedback s = wifi();
    s.pre_fec_loss_q16 = 5243u;
    for (int i = 0; i < 12; ++i) d = a.on_feedback(s);
    CHECK(d.state_level == 3u && d.fec_overhead_pct == 33u, "storm after blackout");
    /* Alert: acts inside the window, is never counted twice */
    a.reset();
    for (int i = 0; i < 20; ++i) a.on_feedback(wifi());
    s.flags = kFeedbackFlagAlert;
    CHECK(a.on_feedback(s).state_level == 1u, "alert ignored");
    a.reset();
    for (int i = 0; i < 20; ++i) a.on_feedback(wifi());
    s.pre_fec_loss_q16 = 2621u;
    for (int i = 0; i < 5; ++i) CHECK(a.on_feedback(s).state_level == 0u, "isolated burst counted %d times", i + 1);
}

/* Long 25 % loss: every packet the decoder claims to have recovered must be bit-exact */
static void fec_storm() {
    EwRlcEncoder enc(12u);
    EwRlcDecoder dec;
    std::vector<std::vector<uint8_t>> sent;
    uint32_t rec_total = 0u, bad = 0u, seq_lost = 0u;
    int burst = 0;
    for (uint32_t s = 0u; s < 6000u; ++s) {
        ChronoHeader h{};
        h.magic = kChronoMagic; h.frame_samples = 48u; h.stream_id = 7u; h.pkt_seq = s; h.tile_ch_count = 1u; h.payload_len = 200u;
        uint8_t p[kChronoHeaderBytes + 200u];
        serialize_chrono_header(h, p);
        for (size_t i = kChronoHeaderBytes; i < sizeof(p); ++i) p[i] = static_cast<uint8_t>(rnd());
        sent.emplace_back(p, p + sizeof(p));
        enc.push_media_packet(s, p, sizeof(p));
        if (burst == 0 && rnd() % 16u == 0u) burst = 1 + static_cast<int>(rnd() % 9u);
        std::vector<EncodedUdpPacket> out;
        uint32_t rec = 0u;
        auto feed = [&](const uint8_t *d, uint16_t n, size_t skip) {
            out.clear();
            dec.push_packet(d, n, out, &rec);
            rec_total += rec;
            for (size_t i = skip; i < out.size(); ++i) {
                const auto q = out[i].pkt_seq;
                if (q >= sent.size() || out[i].len != sent[q].size() || std::memcmp(out[i].bytes, sent[q].data(), out[i].len) != 0) ++bad;
            }
        };
        const bool lost = burst > 0;
        if (burst > 0) --burst;
        if (lost) ++seq_lost; else feed(p, sizeof(p), 1u);
        if (s % 4u == 3u) {
            EncodedUdpPacket r{};
            if (enc.generate_repair_packet(7u, 0u, 0u, 48u, r) && rnd() % 4u != 0u) feed(r.bytes, r.len, 0u);
        }
    }
    CHECK(bad == 0u, "FEC delivered %u corrupt packets", bad);
    CHECK(rec_total > 0u, "FEC recovered nothing");
    std::printf("fec storm: lost=%u recovered=%u corrupt=%u\n", seq_lost, rec_total, bad);
}

/*
 * Burst loss against the K-lane interleave. `wire` = consecutive datagrams dropped (media + repair).
 * Returns the worst recovery time in media packets after the first loss; every offset is tried.
 */
static uint32_t lane_burst(uint32_t lanes, uint32_t win, uint32_t every, uint32_t wire, bool must_recover, uint32_t *lost_media) {
    uint32_t worst = 0u, failed = 0u;
    *lost_media = 0u;
    const uint32_t cycle = lanes * every + lanes;
    for (uint32_t off = 0u; off < cycle; ++off) {
        EwRlcLaneEncoder enc(lanes, win);
        EwRlcDecoder dec;
        std::vector<std::vector<uint8_t>> sent;
        std::vector<uint32_t> missing;
        uint32_t w = 0u, first = 0u, done = 0u, bad = 0u;
        const uint32_t from = 600u + off;
        auto feed = [&](const uint8_t *d, uint16_t n, uint32_t now) {
            std::vector<EncodedUdpPacket> out;
            dec.push_packet(d, n, out, nullptr);
            for (const auto &o : out) {
                if (o.len != sent[o.pkt_seq].size() || std::memcmp(o.bytes, sent[o.pkt_seq].data(), o.len) != 0) ++bad;
                const auto it = std::find(missing.begin(), missing.end(), o.pkt_seq);
                if (it != missing.end()) { missing.erase(it); if (missing.empty() && w > from + wire) done = now; }
            }
        };
        for (uint32_t s = 0u; s < 1000u; ++s) {
            const uint16_t pay = static_cast<uint16_t>(100u + rnd() % 900u); /* mixed sizes */
            ChronoHeader h{};
            h.magic = kChronoMagic; h.frame_samples = 48u; h.stream_id = 7u; h.pkt_seq = s; h.tile_ch_count = 1u; h.payload_len = pay;
            std::vector<uint8_t> p(kChronoHeaderBytes + pay);
            serialize_chrono_header(h, p.data());
            for (size_t i = kChronoHeaderBytes; i < p.size(); ++i) p[i] = static_cast<uint8_t>(rnd());
            sent.push_back(p);
            enc.push_media_packet(s, p.data(), static_cast<uint16_t>(p.size()));
            auto dropped = [&] { return w >= from && w < from + wire; };
            if (dropped()) { if (missing.empty()) first = s; missing.push_back(s); *lost_media = std::max<uint32_t>(*lost_media, static_cast<uint32_t>(missing.size())); }
            else feed(p.data(), static_cast<uint16_t>(p.size()), s);
            ++w;
            if (s % every == every - 1u) {
                EncodedUdpPacket r{};
                CHECK(enc.generate_repair_packet(7u, 0u, 0u, 48u, r), "no repair packet");
                if (!dropped()) feed(r.bytes, r.len, s);
                ++w;
            }
        }
        CHECK(bad == 0u, "lanes=%u: %u corrupt packets", lanes, bad);
        if (!missing.empty()) ++failed;
        else worst = std::max(worst, done - first);
    }
    if (must_recover) CHECK(failed == 0u, "lanes=%u W=%u every=%u: burst of %u not recovered at %u of %u offsets", lanes, win, every, wire, failed, cycle);
    else CHECK(failed > 0u, "control: lanes=%u recovered a burst of %u", lanes, wire);
    return worst;
}

static void fec_lanes() {
    uint32_t lm = 0u;
    /* Studio: 8 lanes, +12.5 %: 8 packets lost in Ethernet must be back inside the 8 ms buffer (24.4 pkt/ms) */
    const uint32_t eth = lane_burst(8u, 32u, 8u, 8u, true, &lm);
    CHECK(eth <= 98u, "8-lane recovery took %u media packets (> 4 ms)", eth);
    std::printf("fec lanes: K=8 M=8 burst 8 -> back after %u media packets (%.2f ms at 24.4 pkt/ms)\n", eth, eth / 24.4);
    /* Phone wake-up: 4 lanes, +33 %: 18..20 packets, at 4 pkt/ms, inside the 24-frame wait */
    for (uint32_t b : { 18u, 19u, 20u }) {
        const uint32_t t = lane_burst(4u, 32u, 3u, b, true, &lm);
        CHECK(t <= 96u, "4-lane recovery of %u took %u media packets (> 24 ms)", b, t);
        std::printf("fec lanes: K=4 M=3 burst %u (%u media) -> back after %u media packets (%.2f ms at 4 pkt/ms)\n", b, lm, t, t / 4.0);
    }
    /* Umbrella of v1.6.1: +20 %, i.e. gentler on a cold radio and slower to repair; the cushion is 58 ms */
    for (uint32_t b : { 18u, 22u }) {
        const uint32_t t = lane_burst(4u, 32u, 5u, b, true, &lm);
        CHECK(t <= 160u, "4-lane +20 %% recovery of %u took %u media packets (> 40 ms)", b, t);
        std::printf("fec lanes: K=4 M=5 burst %u (%u media) -> back after %u media packets (%.2f ms at 4 pkt/ms)\n", b, lm, t, t / 4.0);
    }
    /* 20 lost MEDIA packets (27 on the wire) */
    const uint32_t t27 = lane_burst(4u, 32u, 3u, 27u, true, &lm);
    CHECK(lm >= 20u, "only %u media packets lost", lm);
    std::printf("fec lanes: K=4 M=3 burst 27 (%u media) -> back after %u media packets\n", lm, t27);
    /* Control: the v1.5 code (one lane, W = 12, 25 %) cannot */
    (void)lane_burst(1u, 12u, 4u, 18u, false, &lm);
}

/* The packet limit keeps every media packet inside a repair symbol */
static void fec_mtu() {
    ulac_config_t c{};
    c.num_channels = 16u; c.frame_size = 48u; c.bit_depth = 24u; c.tile_size = 16u;
    c.qmode = ULAC_QMODE_PROFILE; c.profile = ULAC_PROFILE_L0; c.noise_shaping = ULAC_NS_LPC_WEIGHTED; c.num_threads = 1u;
    ChronoPacketizer p;
    p.configure(c, 7u, false);
    p.set_max_packet_bytes(kFecWifiMaxMediaBytes);
    std::vector<int32_t> pcm(16u * 48u);
    std::vector<EncodedUdpPacket> out;
    for (uint32_t f = 0u; f < 400u; ++f) {
        const uint32_t amp = 1u << (f % 23u);
        for (auto &v : pcm) v = static_cast<int32_t>(static_cast<uint32_t>(rnd()) % (2u * amp)) - static_cast<int32_t>(amp);
        CHECK(p.packetize_superframe(pcm.data(), f * 48u, 0u, nullptr, out), "packetize");
    }
    size_t mx = 0u;
    for (const auto &k : out) mx = std::max<size_t>(mx, k.len);
    CHECK(mx <= kFecWifiMaxMediaBytes, "unprotected packet of %zu bytes", mx);
    EwRlcLaneEncoder e(8u, 32u);
    EncodedUdpPacket r{};
    for (const auto &k : out) e.push_media_packet(k.pkt_seq, k.bytes, k.len);
    CHECK(e.generate_repair_packet(7u, 0u, 0u, 48u, r) && r.len <= kChronoWifiUdpBytes, "repair over MTU");
}

/* Five frames in a row vanish, no FEC: Ghost(6) covers every channel, nothing reaches the PLC */
static void ghost_six() {
    ulac_config_t c{};
    c.num_channels = 16u; c.frame_size = 48u; c.bit_depth = 24u; c.tile_size = 8u;
    c.qmode = ULAC_QMODE_PROFILE; c.profile = ULAC_PROFILE_L0; c.noise_shaping = ULAC_NS_LPC_WEIGHTED; c.num_threads = 1u;
    ChronoPacketizer p;
    p.configure(c, 7u, true, 6u);
    auto rx = std::make_unique<ChronoRxMatrix>();
    rx->configure(16u, 48u, 24u, true, true, true);
    std::vector<int32_t> pcm(16u * 48u), out(16u * 48u);
    for (uint32_t f = 0u; f < 100u; ++f) {
        for (size_t i = 0u; i < pcm.size(); ++i) pcm[i] = static_cast<int32_t>((i * 37u + f * 11u) % 2000u) - 1000;
        std::vector<EncodedUdpPacket> k;
        CHECK(p.packetize_superframe(pcm.data(), f * 48u, 0u, nullptr, k), "packetize");
        if (f < 50u || f > 54u) for (const auto &x : k) rx->ingest_packet(x.bytes, x.len);
        if (f >= 20u) rx->pop_frame((f - 20u) * 48u, out.data());
    }
    CHECK(rx->stats().ch_frames_ghost == 5u * 16u && rx->stats().ch_frames_plc == 0u, "Ghost(6): ghost=%llu plc=%llu",
          static_cast<unsigned long long>(rx->stats().ch_frames_ghost), static_cast<unsigned long long>(rx->stats().ch_frames_plc));
}

int main() {
    abr_cycle();
    feedback_wire();
    playout_250ms();
    playout_relax();
    playout_cold_start();
    playout_envelope();
    blind_shield();
    startup_umbrella();
    playout_two_spikes();
    fec_storm();
    fec_lanes();
    fec_mtu();
    ghost_six();
    std::printf("test_abr_playout: %s\n", fails == 0 ? "PASSED" : "FAILED");
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
