/*
 * v1.8.0 link-flap resilience: a 300 ms network blackout in the middle of a 256-channel L0 stream (N = 48, LOCKED
 * 12 ms, v3 slice container), simulated on a deterministic clock: the TX crystal runs +20 ppm against the DAC, the
 * packets arrive at their send time, the DAC pulls every 1.000 ms. The RX side follows the live node (ulac_node
 * run_rx_eth): PLC on the DAC deadline while the stream is silent, LINK_GAP after 25 ms (PI-PLL integrator held,
 * playout fade-out / silence counted apart from underruns), resume at the first frame after the gap and recentre
 * the playout on the first complete superframe.
 *
 * v1.8.1 (Directive 16): a second case with a 6.0 s blackout, longer than the old 4 s end-of-stream timeout. The RX
 * loop applies the node's exit rule (ulac::sync::rx_eof_expired with the default --rx-eof-timeout-ms 0) on every
 * pull: the receiver must stay in LINK_GAP for the whole blackout (the old 4000 ms rule would have ended it), and
 * the recentre adds the LOCKED start margin (half a frame, ulac::sync::locked_start_margin_samples) as the node does.
 *
 * Pass criteria (Directive 15, item 1.4c; Directive 16, item 3), for both cases:
 *   - RX alive through the blackout (no exit by the default policy; the 4000 ms rule would have fired for 6 s);
 *   - PLL: |integrator - integrator at the blackout| < 0.5 ppm at the return and over the 3 s after it;
 *   - playout recentred exactly on 12.0 ms + the start margin (576 + 24 = 600 samples) as seen by the next pull, the
 *     margin given back on the elastic path (0 left) and the level back on 12.0 ms (+/- 1 smp ASRC fraction) at the end;
 *   - 100 % L0 bit-exact from the 2nd frame after the return;
 *   - 0 underruns over the whole run (gap frames are gap_mute_frames).
 */
#include "test_signals.hpp"
#include "ulac_fec.hpp"
#include "ulac_packet.hpp"
#include "ulac_playout.hpp"
#include "ulac_rx_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ulac::transport;
using namespace ulac::sync;
using ulac::test::SignalType;
using ulac::test::generate_signal;

namespace {

constexpr uint16_t kCh = 256u;
constexpr uint16_t kN = 48u;
constexpr uint32_t kTarget = 576u;          /* LOCKED 12.0 ms */
constexpr uint32_t kLoop = 64u;             /* distinct PCM frames, repeated */
constexpr int64_t  kPsPerMs = 1000000000LL; /* picoseconds */
constexpr int64_t  kTxPpm = 20;             /* TX crystal fast by 20 ppm */
constexpr int64_t  kGapPs = 25LL * kPsPerMs;
constexpr int64_t  kBlackoutStartPs = 6000LL * kPsPerMs;
constexpr size_t   kMtu = 1472u;
constexpr uint32_t kEofTimeoutMs = 0u;      /* ulac_node default (v1.8.1) */
constexpr uint32_t kOldEofTimeoutMs = 4000u; /* v1.8.0 and earlier */

double ppm_of(int64_t integ_q32) { return static_cast<double>(integ_q32) * 1e6 / static_cast<double>(kUnitStepQ32); }

bool run_case(int64_t kBlackoutPs, int64_t kEndPs) {
    const uint32_t margin = locked_start_margin_samples(kN);
    ulac_config_t c{};
    c.num_channels = kCh; c.frame_size = kN; c.bit_depth = 24u; c.tile_size = 16u;
    c.qmode = ULAC_QMODE_PROFILE; c.profile = ULAC_PROFILE_L0; c.noise_shaping = ULAC_NS_LPC_WEIGHTED; c.num_threads = 1u;

    std::vector<std::vector<int32_t>> ref(kLoop);
    for (uint32_t f = 0u; f < kLoop; ++f) ref[f] = generate_signal(SignalType::StudioHarmonicMix, kCh, kN, 24u, f);

    SfPacketizer sp;
    sp.configure(c, 1u, fec_media_bytes_for(kMtu));
    ChronoRxMatrix rx;
    rx.configure(kCh, kN, 24u, true, false, true, 16u, 256u, fec_sym_stride_for(kMtu));
    PlayoutBuffer pb;
    pb.configure(kCh, kN, 24u, ULAC_BUFFER_LOCKED, kTarget, 2u * kN, 1900u, false, 2048u);

    std::vector<EncodedUdpPacket> pk;
    std::vector<int32_t> pcm(static_cast<size_t>(kCh) * kN), dac(static_cast<size_t>(kCh) * kN);

    uint64_t next_pop = 0u, max_f = 0u, tx_f = 0u, pulls = 0u;
    uint32_t pkt_seq = 0u;
    uint64_t last_rx_f = 0u;
    bool any_rx = false, dac_on = false, in_gap = false;
    int64_t last_rx_ps = 0, dac0_ps = 0;
    uint64_t gaps = 0u, backs = 0u, plc_pops = 0u, back_f = 0u, after_n = 0u, after_exact = 0u, skipped = 0u, mismatch_before = 0u;
    int64_t integ_at_gap = 0, integ_at_back = 0, max_dev_after = 0;
    uint32_t level_seen_by_next_pull = 0u, fill_after_first_pull = 0u;
    bool want_first_pull = false;
    int64_t level_q8_seen = 0;
    double gap_ms = 0.0;
    bool exited = false;
    int64_t last_level_q8 = 0;
    int64_t max_silent_ps = 0;

    auto tx_time = [](uint64_t k) { /* k * 1 ms / (1 + 20 ppm), in ps */
        const int64_t nominal = static_cast<int64_t>(k) * kPsPerMs; /* < 2^63 for k < 9.2e6 */
        return nominal - (nominal * kTxPpm) / (1000000 + kTxPpm);
    };
    /*
     * media phase as the live node computes it (media_phase_q8): media time = local time less the transit, on the
     * TX clock (transit = arrival - pts of the newest frame), in nominal samples, less the frames popped so far
     */
    auto media_phase_q8 = [&](int64_t t_ps, uint64_t popped_next) {
        const int64_t media_ns = static_cast<int64_t>(last_rx_f) * 1000000LL + (t_ps - tx_time(last_rx_f)) / 1000;
        const int64_t v_q8 = (media_ns * 48 * 256) / 1000000LL - static_cast<int64_t>(popped_next - 1u) * kN * 256;
        return static_cast<int32_t>(std::clamp<int64_t>(v_q8, -4000000LL, 4000000LL));
    };
    auto pop_one = [&]() {
        const bool full = rx.frame_complete(next_pop * kN);
        rx.pop_frame(next_pop * kN, pcm.data());
        const bool exact = std::memcmp(pcm.data(), ref[next_pop % kLoop].data(), pcm.size() * sizeof(int32_t)) == 0;
        if (backs > 0u && next_pop >= back_f + 1u) { ++after_n; if (full && exact) ++after_exact; }
        if (backs == 0u && gaps == 0u && full && !exact) ++mismatch_before;
        pb.push_frame(pcm.data(), 0u, 0);
        if (pb.in_link_gap() && full) {
            /* the next pull: its nominal time and the pop cursor after this frame */
            const int64_t t_next = dac0_ps + static_cast<int64_t>(pulls) * kPsPerMs;
            pb.recenter_after_gap(media_phase_q8(t_next, next_pop + 1u), margin);
            in_gap = false;
            ++backs;
            back_f = next_pop;
            integ_at_back = pb.pll_integrator_q32();
            level_seen_by_next_pull = pb.fill_samples();
            want_first_pull = true;
        }
        if (!dac_on && pb.fill_samples() >= kTarget + kN / 2u) {
            dac_on = true;
            dac0_ps = tx_time(next_pop) + kPsPerMs / 2; /* pulls half-way between pushes */
        }
        ++next_pop;
    };

    for (;;) {
        const int64_t t_tx = tx_time(tx_f);
        const int64_t t_pull = dac_on ? dac0_ps + static_cast<int64_t>(pulls) * kPsPerMs : INT64_MAX;
        const int64_t t = std::min(t_tx, t_pull);
        if (t > kEndPs) break;
        if (t == t_tx) {
            const bool dark = t >= kBlackoutStartPs && t < kBlackoutStartPs + kBlackoutPs;
            pk.clear();
            sp.packetize_superframe(ref[tx_f % kLoop].data(), tx_f * kN, tx_f * 1000000ULL /* TX clock, ns */, pk);
            for (auto &p : pk) { /* the TX loop numbers the datagrams (header bytes 12..15), also the suppressed ones */
                p.pkt_seq = pkt_seq++;
                for (unsigned b = 0u; b < 4u; ++b) p.bytes[12u + b] = static_cast<uint8_t>(p.pkt_seq >> (8u * b));
            }
            if (!dark) {
                if (in_gap && tx_f > max_f && tx_f > next_pop) {
                    gap_ms = static_cast<double>(t - last_rx_ps) / 1e9;
                    skipped = tx_f - next_pop;
                    next_pop = tx_f;
                    max_f = tx_f;
                }
                for (const auto &p : pk) rx.ingest_packet(p.bytes, p.len);
                last_rx_ps = t;
                last_rx_f = tx_f;
                any_rx = true;
                max_f = std::max(max_f, tx_f);
                while (next_pop <= max_f && rx.frame_complete(next_pop * kN)) pop_one();
            }
            ++tx_f;
        } else {
            if (any_rx) {
                max_silent_ps = std::max(max_silent_ps, t - last_rx_ps);
                if (rx_eof_expired((t - last_rx_ps) / 1000, kEofTimeoutMs)) { exited = true; break; } /* the node's exit rule */
            }
            if (any_rx && t - last_rx_ps > kGapPs && !in_gap) {
                in_gap = true;
                ++gaps;
                integ_at_gap = pb.pll_integrator_q32();
                pb.enter_link_gap();
            }
            if (!in_gap && pb.fill_samples() < kN + 8u && next_pop >= max_f && t - last_rx_ps > kPsPerMs) {
                pop_one();
                ++plc_pops;
                max_f = std::max(max_f, next_pop - 1u);
            }
            const int32_t ph = media_phase_q8(t, next_pop);
            pb.set_media_phase_q8(ph);
            if (want_first_pull) level_q8_seen = (static_cast<int64_t>(pb.fill_samples()) - kN) * 256 + ph;
            last_level_q8 = (static_cast<int64_t>(pb.fill_samples()) - kN) * 256 + ph;
            pb.pull_frame(dac.data());
            ++pulls;
            if (want_first_pull) { fill_after_first_pull = pb.fill_samples(); want_first_pull = false; }
            if (backs > 0u && t <= tx_time(back_f) + 3000LL * kPsPerMs) {
                max_dev_after = std::max<int64_t>(max_dev_after, std::llabs(pb.pll_integrator_q32() - integ_at_gap));
            }
        }
    }

    const auto &st = pb.stats();
    const double dev_back = std::fabs(ppm_of(integ_at_back - integ_at_gap));
    const double dev_after = ppm_of(max_dev_after);
    const bool old_rule_fires = rx_eof_expired(max_silent_ps / 1000, kOldEofTimeoutMs);
    std::printf("test_link_flap_recovery: 256 ch L0 N=48 LOCKED 12 ms, TX +%lld ppm, blackout %.0f ms at %.1f s, run %.1f s, frames tx=%llu pulls=%llu\n",
                static_cast<long long>(kTxPpm), static_cast<double>(kBlackoutPs) / 1e9, static_cast<double>(kBlackoutStartPs) / 1e12,
                static_cast<double>(kEndPs) / 1e12, static_cast<unsigned long long>(tx_f), static_cast<unsigned long long>(pulls));
    std::printf("  RX alive through the blackout: %s (max silence %.1f ms, --rx-eof-timeout-ms %u; the old %u ms rule would %s)\n",
                exited ? "NO" : "yes", static_cast<double>(max_silent_ps) / 1e9, kEofTimeoutMs, kOldEofTimeoutMs, old_rule_fires ? "have ended the stream" : "not have fired");
    std::printf("  link_gaps=%llu recovered=%llu gap=%.1f ms skipped_frames=%llu plc_frames=%llu gap_mute_frames=%llu recentres=%llu\n",
                static_cast<unsigned long long>(gaps), static_cast<unsigned long long>(backs), gap_ms, static_cast<unsigned long long>(skipped),
                static_cast<unsigned long long>(plc_pops), static_cast<unsigned long long>(st.gap_mute_frames), static_cast<unsigned long long>(st.gap_recenters));
    std::printf("  PLL integrator: at blackout %+.4f ppm, at return %+.4f ppm (|dev| %.4f), max |dev| over 3 s after return %.4f ppm (limit 0.5)\n",
                ppm_of(integ_at_gap), ppm_of(integ_at_back), dev_back, dev_after);
    const double level_ms = static_cast<double>(level_q8_seen) / 256.0 / 48.0;
    std::printf("  playout: level seen by the next pull after the recentre (fill - frame + media phase) = %.4f smp = %.4f ms (target %u smp + start margin %u smp = %.4f ms; "
                "fill %u smp before, %u after that pull), recentre delta %+lld smp\n",
                static_cast<double>(level_q8_seen) / 256.0, level_ms, kTarget, margin, (kTarget + margin) / 48.0, level_seen_by_next_pull, fill_after_first_pull,
                static_cast<long long>(st.last_recenter_delta_samples));
    std::printf("  start margin given back on the elastic path (%lld ppm): left %.4f smp at the end, level at the last pull %.4f smp = %.4f ms\n",
                static_cast<long long>(PlayoutBuffer::kStartMarginSlewPpm), pb.start_margin_left_q8() / 256.0,
                static_cast<double>(last_level_q8) / 256.0, static_cast<double>(last_level_q8) / 256.0 / 48.0);
    std::printf("  L0 bit-exact from the 2nd frame after the return: %llu/%llu; before the blackout mismatches %llu\n",
                static_cast<unsigned long long>(after_exact), static_cast<unsigned long long>(after_n), static_cast<unsigned long long>(mismatch_before));
    std::printf("  underruns=%llu overruns=%llu\n", static_cast<unsigned long long>(st.underruns), static_cast<unsigned long long>(st.overruns));

    const bool ok = !exited && gaps == 1u && backs == 1u && dev_back < 0.5 && dev_after < 0.5 &&
                    std::llabs(level_q8_seen - static_cast<int64_t>(kTarget + margin) * 256) <= 128 && pb.start_margin_left_q8() == 0 &&
                    std::llabs(last_level_q8 - static_cast<int64_t>(kTarget) * 256) <= 256 && /* +/- 1 smp: the ASRC fractional read position is not in this sum */
                    after_n > 3000u && after_exact == after_n && mismatch_before == 0u && st.underruns == 0u && st.overruns == 0u;
    std::printf("  case: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} /* namespace */

int main() {
    const bool a = run_case(300LL * kPsPerMs, 12500LL * kPsPerMs);   /* v1.8.0: 300 ms blackout */
    const bool b = run_case(6000LL * kPsPerMs, 18500LL * kPsPerMs); /* v1.8.1: 6.0 s blackout > old 4 s timeout */
    const bool ok = a && b;
    std::printf("test_link_flap_recovery: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
