/*
 * Golden Invariant #3: 10 canonical SHA-256 digests over a fixed 256-channel 24-bit signal.
 * Any single-bit deviation on any platform / compiler / SIMD path fails ctest.
 * `--print` emits the computed digests (to review a deliberate format change).
 */
#include "test_signals.hpp"
#include "ulac/ulac.h"
#include "ulac_asrc.hpp"
#include "ulac_fec.hpp"
#include "ulac_packet.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ulac::test;
using namespace ulac::transport;
using namespace ulac::sync;

namespace {

constexpr uint16_t kCh = 256u;
constexpr uint16_t kN  = 48u;

struct Golden {
    const char *name;
    const char *sha;
};

const Golden kInput = { "INPUT_PCM_256CH", "f67cacd4f2744762d32d33f32ea2daed030f21ad67c1ed913bc9a2580c5a848b" };

const Golden kGolden[10] = {
    { "BITSTREAM_L0",      "15a7b215d17820a5a5b9d543966a44070e41055fd352ab15da96b1ceefe858c0" },
    { "BITSTREAM_L1",      "e4d08a8140779ba7399cf7f26f59a13002b674b65adca87d7d9bf43aa9cb2295" },
    { "BITSTREAM_L2",      "a1ce6bc5c49669f3d64585bd704f02e822f9ca81e430c634be19ebd0a4835f41" },
    { "BITSTREAM_L3",      "7ace9f69ec6e6bb20ab6becff3bd70bc4c0593461229a2f647170e2f3a03c1df" },
    { "PCM_L0",            "f67cacd4f2744762d32d33f32ea2daed030f21ad67c1ed913bc9a2580c5a848b" },
    { "PCM_L1",            "63d2ccd4045bd9bfc9b88c41a527bab1bc7aa7a2e28a478cafe2d1bd0fe21173" },
    { "PCM_L2",            "3375e0f7bc4f783f8696b678a8ace8a30a9ab20bf6a3a16bd29485e662bbb0e5" },
    { "PCM_L3",            "a9b4220761a530ad456ae5732a0f74b8cf07a0bc5a2ba23ece04f364e78e9594" },
    { "EWRLC_REPAIR_PKT",  "2ff951d229275dc5252c01a281a5c388d68ceef1f3a5ac42cd9852f31db75a36" },
    { "ASRC_256CH_100PPM", "45e5ccfbc9890e48ecd32bd462da0de9ac596f4e29a8fa2a0fc28a2d8dc578c3" }
};

int  g_fail  = 0;
bool g_print = false;

void fail(const char *what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fail;
}

/* PCM is hashed as explicit little-endian int32 so the digest is host-endian independent */
std::string hash_pcm(const std::vector<int32_t> &v) {
    std::vector<uint8_t> b(v.size() * 4u);
    for (size_t i = 0u; i < v.size(); ++i) {
        const uint32_t u = static_cast<uint32_t>(v[i]);
        for (size_t k = 0u; k < 4u; ++k) b[i * 4u + k] = static_cast<uint8_t>((u >> (8u * k)) & 0xFFu);
    }
    return sha256_hex(b.data(), b.size());
}

void check(const Golden &g, const std::string &got) {
    if (g_print) {
        std::printf("%s %s\n", g.name, got.c_str());
        return;
    }
    const bool ok = (got == g.sha);
    std::printf("[%s] %-18s %s\n", ok ? "OK" : "MISMATCH", g.name, got.c_str());
    if (!ok) {
        std::fprintf(stderr, "  expected %s\n", g.sha);
        fail(g.name);
    }
}

ulac_config_t make_cfg(uint8_t profile, uint8_t threads) {
    ulac_config_t c{};
    c.num_channels  = kCh;
    c.frame_size    = kN;
    c.bit_depth     = 24u;
    c.tile_size     = 16u;
    c.qmode         = ULAC_QMODE_PROFILE;
    c.profile       = profile;
    c.noise_shaping = ULAC_NS_LPC_WEIGHTED;
    c.num_threads   = threads;
    return c;
}

void codec_vectors(const std::vector<int32_t> &pcm) {
    for (uint8_t p = 0u; p < 4u; ++p) {
        const ulac_config_t c1 = make_cfg(p, 1u);
        std::vector<uint8_t> bs(ulac_max_encoded_size(&c1));
        size_t n = 0u;
        if (ulac_encode_superframe(&c1, pcm.data(), bs.data(), bs.size(), &n, nullptr) != ULAC_OK) {
            fail("encode");
            continue;
        }
        check(kGolden[p], sha256_hex(bs.data(), n));

        /* The 4-thread tile pool must emit the identical bitstream */
        const ulac_config_t c4 = make_cfg(p, 4u);
        std::vector<uint8_t> bs4(ulac_max_encoded_size(&c4));
        size_t n4 = 0u;
        if (ulac_encode_superframe(&c4, pcm.data(), bs4.data(), bs4.size(), &n4, nullptr) != ULAC_OK ||
            n4 != n || std::memcmp(bs.data(), bs4.data(), n) != 0) {
            fail("4-thread bitstream differs from 1-thread");
        }

        std::vector<int32_t> dec(pcm.size(), -1);
        if (ulac_decode_superframe(bs.data(), n, dec.data(), dec.size(), nullptr) != ULAC_OK) {
            fail("decode");
            continue;
        }
        check(kGolden[4u + p], hash_pcm(dec));
        if (p == ULAC_PROFILE_L0) {
            int32_t max_err = 0;
            for (size_t i = 0u; i < pcm.size(); ++i) max_err = std::max(max_err, std::abs(pcm[i] - dec[i]));
            if (max_err != 0) fail("L0 max_abs_err != 0");
        }
    }
}

void fec_vectors(const std::vector<int32_t> &pcm) {
    ulac_config_t c = make_cfg(ULAC_PROFILE_L0, 1u);
    c.tile_size = 8u;
    ChronoPacketizer pack;
    pack.configure(c, 0x20260401u, false, 3u);
    std::vector<EncodedUdpPacket> media;
    if (!pack.packetize_superframe(pcm.data(), 48000u, 1000000000ULL, nullptr, media) || media.size() < 12u) {
        fail("packetize");
        return;
    }
    media.resize(12u);

    EwRlcEncoder enc(12u);
    for (const auto &m : media) enc.push_media_packet(m.pkt_seq, m.bytes, m.len);
    std::vector<EncodedUdpPacket> rep(3u);
    for (auto &r : rep) {
        if (!enc.generate_repair_packet(0x20260401u, 48000u, 1000000000ULL, kN, r)) fail("repair gen");
    }
    check(kGolden[8], sha256_hex(rep[0].bytes, rep[0].len));

    /* 1 lost -> direct solve; 3 lost -> true multi-unknown Gauss-Jordan. Byte-exact both ways. */
    const std::vector<std::vector<size_t>> patterns = { { 5u }, { 1u, 6u, 11u } };
    for (const auto &lost : patterns) {
        EwRlcDecoder dec;
        std::vector<EncodedUdpPacket> got;
        for (size_t i = 0u; i < media.size(); ++i) {
            if (std::find(lost.begin(), lost.end(), i) != lost.end()) continue;
            dec.push_packet(media[i].bytes, media[i].len, got, nullptr);
        }
        uint32_t total_rec = 0u;
        for (size_t r = 0u; r < lost.size(); ++r) {
            uint32_t rec = 0u;
            dec.push_packet(rep[r].bytes, rep[r].len, got, &rec);
            total_rec += rec;
        }
        if (total_rec != lost.size()) fail("Gauss-Jordan recovered count");
        for (size_t i : lost) {
            bool exact = false;
            for (const auto &g : got) {
                if (g.pkt_seq == media[i].pkt_seq && g.len == media[i].len &&
                    std::memcmp(g.bytes, media[i].bytes, g.len) == 0) exact = true;
            }
            if (!exact) fail("recovered packet is not byte-exact");
        }
    }
}

void asrc_vector() {
    constexpr uint32_t kIn  = 192u;
    constexpr uint32_t kOut = 180u;
    PolyphaseAsrc a;
    a.configure(kCh, 24u, false);
    a.set_step_q32(ppm_to_step_q32(100));
    const auto in = generate_signal(SignalType::StudioHarmonicMix, kCh, kIn, 24u, 0u);
    std::vector<int32_t> out(static_cast<size_t>(kCh) * kIn, 0);
    uint32_t produced = 0u;
    a.process_planar(in.data(), kIn, kIn, out.data(), kOut, kIn, &produced);
    if (produced != kOut) fail("ASRC produced frames");
    check(kGolden[9], hash_pcm(out));
}

} /* namespace */

int main(int argc, char **argv) {
    g_print = (argc > 1 && std::strcmp(argv[1], "--print") == 0);
    const auto pcm = generate_signal(SignalType::Mix256Gated40, kCh, kN, 24u, 7u);
    check(kInput, hash_pcm(pcm)); /* separates "signal differs" from "codec differs" */
    codec_vectors(pcm);
    fec_vectors(pcm);
    asrc_vector();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_bit_identity: %d FAILURE(S)\n", g_fail);
        return EXIT_FAILURE;
    }
    if (!g_print) std::printf("test_bit_identity: 10/10 canonical SHA-256 match\n");
    return EXIT_SUCCESS;
}
