/*
 * ULAC-256 v1.9.0 Canonical Network MIDI Protocol (ulac_midi.h)
 * Copyright (c) 2026 ULAC-256 / CrossLink / ChronoOS Project. MIT License.
 *
 * Self-contained C99 / C++20 module (0 external dependencies, 0 GPL/LGPL,
 * 0 floating-point instructions, 0 dynamic heap allocations).
 *
 * Wire Compatibility & Security:
 *   - Canonical TX emits LVSP v1 MIDI2 ('L','V', version=1, PacketType=0x8,
 *     28-byte outer header with Castagnoli CRC32C 0x82F63B78 + 20-byte MidiFrameHeader
 *     + N x 12-byte MidiEventPacket, up to 16 MIDI ports) for 100% compatibility
 *     with LanVid Studio & ChronoOS.
 *   - Optional CrossLink v1 TX helper ('C','L', version=1, PacketType=0x5, 24-byte header).
 *   - UlacMidiRx transparently accepts BOTH ('L','V' type=0x8) AND ('C','L' type=0x5),
 *     normalizing events into UlacMidiEvent.
 *   - Static 16-Event Redundancy Ring (immediate emit + 2 re-transmits + 25 ms heartbeats).
 *   - Static 1024-Event Sliding-Window Deduplicator + Stream Epoch Reset on stream_id change.
 *   - Optional kUlacMidiFlagHmac64 (0x0004): appends an 8-byte HMAC-SHA256-64 cryptographic
 *     authentication tag with 64-batch sliding-window anti-replay protection.
 *   - Static UlacMidiDejitterQueue (0 malloc) supporting Audio-Synced (48/96 kHz sample cursor)
 *     and Direct Ultra-Low-Latency delivery modes.
 */
#ifndef ULAC_MIDI_H
#define ULAC_MIDI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <algorithm>
#include <array>
#include <cstring>
#else
#include <string.h>
#endif

/* ---- C99 / C++20 Shared Protocol Constants ---- */
#define ULAC_MIDI_DEFAULT_PORT         50215u
#define ULAC_MIDI_MULTICAST_IPV4_HOST  0xEFFF32D7u /* 239.255.50.215 */
#define ULAC_MIDI_MAX_PORTS            16u
#define ULAC_MIDI_MAX_EVENTS_PER_PKT   64u
#define ULAC_MIDI_REDUNDANCY_RING_SIZE 16u
#define ULAC_MIDI_DEDUP_WINDOW_SIZE    1024u
#define ULAC_MIDI_HEARTBEAT_MS         25u
#define ULAC_MIDI_HMAC64_TAG_BYTES     8u
#define ULAC_MIDI_KEY_BYTES            32u

#define ULAC_MIDI_LVSP_MAGIC0          0x4Cu /* 'L' */
#define ULAC_MIDI_LVSP_MAGIC1          0x56u /* 'V' */
#define ULAC_MIDI_LVSP_VERSION         1u
#define ULAC_MIDI_LVSP_TYPE_MIDI2      0x8u
#define ULAC_MIDI_LVSP_HEADER_BYTES    28u

#define ULAC_MIDI_CL_MAGIC0            0x43u /* 'C' */
#define ULAC_MIDI_CL_MAGIC1            0x4Cu /* 'L' */
#define ULAC_MIDI_CL_VERSION           1u
#define ULAC_MIDI_CL_TYPE_MIDI2        0x5u
#define ULAC_MIDI_CL_HEADER_BYTES      24u

#define ULAC_MIDI_PKT_FLAG_HAS_CRC     0x01u
#define ULAC_MIDI_FRAME_HDR_BYTES      20u
#define ULAC_MIDI_EVENT_WIRE_BYTES     12u
#define ULAC_MIDI_SUB_PKT_BYTES        32u

/* MidiFrameHeader::flags bitmask */
#define ULAC_MIDI_FLAG_REDUNDANT       0x0001u
#define ULAC_MIDI_FLAG_HEARTBEAT       0x0002u
#define ULAC_MIDI_FLAG_HMAC64          0x0004u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ulac_midi_frame_header {
    uint32_t stream_id;
    uint32_t batch_seq;
    uint64_t base_media_ts_us;
    uint16_t event_count;
    uint16_t flags;
} ulac_midi_frame_header_t;

typedef struct ulac_midi_event_wire {
    uint32_t event_seq;
    int32_t  offset_us;
    uint8_t  status;
    uint8_t  data1;
    uint8_t  data2;
    uint8_t  port_index;
} ulac_midi_event_wire_t;

typedef struct ulac_midi_event {
    uint32_t event_seq;
    uint64_t media_ts_us;
    int32_t  offset_us;
    uint8_t  status;
    uint8_t  data1;
    uint8_t  data2;
    uint8_t  port_index;
    uint8_t  wire_format; /* 1 = LVSP ('L','V' 0x8), 2 = CrossLink ('C','L' 0x5) */
} ulac_midi_event_t;

#ifdef __cplusplus
} /* extern "C" */

namespace ulac::midi {

inline constexpr uint16_t kDefaultPort         = ULAC_MIDI_DEFAULT_PORT;
inline constexpr uint32_t kMulticastIpv4Host   = ULAC_MIDI_MULTICAST_IPV4_HOST;
inline constexpr uint8_t  kMaxMidiPorts        = ULAC_MIDI_MAX_PORTS;
inline constexpr uint16_t kMaxEventsPerPacket  = ULAC_MIDI_MAX_EVENTS_PER_PKT;
inline constexpr uint32_t kRedundancyRingSize  = ULAC_MIDI_REDUNDANCY_RING_SIZE;
inline constexpr uint32_t kDedupWindowSize     = ULAC_MIDI_DEDUP_WINDOW_SIZE;
inline constexpr uint32_t kHeartbeatIntervalMs = ULAC_MIDI_HEARTBEAT_MS;
inline constexpr size_t   kHmac64TagBytes      = ULAC_MIDI_HMAC64_TAG_BYTES;
inline constexpr size_t   kAuthKeyBytes        = ULAC_MIDI_KEY_BYTES;

inline constexpr uint16_t kUlacMidiFlagRedundant = ULAC_MIDI_FLAG_REDUNDANT;
inline constexpr uint16_t kUlacMidiFlagHeartbeat = ULAC_MIDI_FLAG_HEARTBEAT;
inline constexpr uint16_t kUlacMidiFlagHmac64    = ULAC_MIDI_FLAG_HMAC64;

using UlacMidiFrameHeader = ulac_midi_frame_header_t;
using UlacMidiEventWire   = ulac_midi_event_wire_t;
using UlacMidiEvent       = ulac_midi_event_t;

/* ---- Endianness Helpers (0 UB, 0 FP) ---- */
inline void store_le16(uint8_t *p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}
inline void store_le32(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}
inline void store_le64(uint8_t *p, uint64_t v) noexcept {
    store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    store_le32(p + 4u, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}
inline void store_be32(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}
inline void store_be64(uint8_t *p, uint64_t v) noexcept {
    store_be32(p, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
    store_be32(p + 4u, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
}
inline uint16_t load_le16(const uint8_t *p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t load_le32(const uint8_t *p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t load_le64(const uint8_t *p) noexcept {
    return static_cast<uint64_t>(load_le32(p)) | (static_cast<uint64_t>(load_le32(p + 4u)) << 32);
}
inline uint32_t load_be32(const uint8_t *p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

/* ---- Castagnoli CRC32C (polynomial 0x82F63B78, constexpr table, 0 alloc) ---- */
struct Crc32cTable {
    uint32_t t[256];
    constexpr Crc32cTable() : t{} {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};
inline constexpr Crc32cTable kCrc32cTable{};

inline uint32_t crc32c_update(uint32_t crc, const uint8_t *data, size_t len) noexcept {
    uint32_t c = ~crc;
    for (size_t i = 0u; i < len; ++i) {
        c = kCrc32cTable.t[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

/* ---- Clean-Room Integer SHA-256 & HMAC-SHA256-64 (0 external deps, 0 heap alloc) ---- */
namespace detail {

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau,
    0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;

    void init() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total_len = 0u;
        buf_len   = 0u;
    }

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) w[i] = load_be32(block + i * 4u);
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t *data, size_t len) noexcept {
        total_len += len;
        size_t pos = 0u;
        if (buf_len > 0u) {
            const size_t take = std::min<size_t>(64u - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            pos += take;
            if (buf_len == 64u) {
                transform(buf);
                buf_len = 0u;
            }
        }
        while (pos + 64u <= len) {
            transform(data + pos);
            pos += 64u;
        }
        if (pos < len) {
            buf_len = len - pos;
            std::memcpy(buf, data + pos, buf_len);
        }
    }

    void final(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_len * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            while (buf_len < 64u) buf[buf_len++] = 0u;
            transform(buf);
            buf_len = 0u;
        }
        while (buf_len < 56u) buf[buf_len++] = 0u;
        store_be64(buf + 56u, bit_len);
        transform(buf);
        for (uint32_t i = 0u; i < 8u; ++i) store_be32(out + i * 4u, state[i]);
    }
};

} /* namespace detail */

inline void hmac_sha256_64(
    const uint8_t  key[kAuthKeyBytes],
    const uint8_t *msg,
    size_t         msg_len,
    uint8_t        out_tag[kHmac64TagBytes]
) noexcept {
    uint8_t ipad[64];
    uint8_t opad[64];
    for (size_t i = 0u; i < 64u; ++i) {
        const uint8_t kb = (i < kAuthKeyBytes) ? key[i] : 0u;
        ipad[i] = static_cast<uint8_t>(kb ^ 0x36u);
        opad[i] = static_cast<uint8_t>(kb ^ 0x5Cu);
    }
    uint8_t inner[32];
    detail::Sha256Ctx ctx;
    ctx.init();
    ctx.update(ipad, 64u);
    if (msg != nullptr && msg_len > 0u) ctx.update(msg, msg_len);
    ctx.final(inner);

    uint8_t full[32];
    ctx.init();
    ctx.update(opad, 64u);
    ctx.update(inner, 32u);
    ctx.final(full);
    std::memcpy(out_tag, full, kHmac64TagBytes);
}

inline bool ct_tag_equal(const uint8_t a[kHmac64TagBytes], const uint8_t b[kHmac64TagBytes]) noexcept {
    uint8_t diff = 0u;
    for (size_t i = 0u; i < kHmac64TagBytes; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    return diff == 0u;
}

/* ---- Low-Level Wire Serialization (LVSP v1 'L','V' type=0x8 & CrossLink v1 'C','L' type=0x5) ---- */

inline size_t serialize_midi_payload(
    uint8_t                    *pl,
    size_t                      cap,
    const UlacMidiFrameHeader  &hdr,
    const UlacMidiEventWire    *events,
    uint16_t                    count,
    const uint8_t              *auth_key32 = nullptr
) noexcept {
    if (pl == nullptr || count > kMaxEventsPerPacket) return 0u;
    const bool with_hmac = (auth_key32 != nullptr) || ((hdr.flags & kUlacMidiFlagHmac64) != 0u);
    if (with_hmac && auth_key32 == nullptr) return 0u;

    const size_t body_len  = ULAC_MIDI_FRAME_HDR_BYTES + static_cast<size_t>(count) * ULAC_MIDI_EVENT_WIRE_BYTES;
    const size_t total_len = body_len + (with_hmac ? kHmac64TagBytes : 0u);
    if (cap < total_len) return 0u;

    const uint16_t eff_flags = static_cast<uint16_t>(
        with_hmac ? (hdr.flags | kUlacMidiFlagHmac64) : (hdr.flags & static_cast<uint16_t>(~kUlacMidiFlagHmac64))
    );

    store_le32(pl + 0u,  hdr.stream_id);
    store_le32(pl + 4u,  hdr.batch_seq);
    store_le64(pl + 8u,  hdr.base_media_ts_us);
    store_le16(pl + 16u, count);
    store_le16(pl + 18u, eff_flags);

    for (uint16_t i = 0u; i < count; ++i) {
        uint8_t *ep = pl + ULAC_MIDI_FRAME_HDR_BYTES + static_cast<size_t>(i) * ULAC_MIDI_EVENT_WIRE_BYTES;
        store_le32(ep + 0u, events[i].event_seq);
        store_le32(ep + 4u, static_cast<uint32_t>(events[i].offset_us));
        ep[8]  = events[i].status;
        ep[9]  = events[i].data1;
        ep[10] = events[i].data2;
        ep[11] = static_cast<uint8_t>(events[i].port_index & 0x0Fu);
    }

    if (with_hmac) {
        hmac_sha256_64(auth_key32, pl, body_len, pl + body_len);
    }
    return total_len;
}

/* Canonical TX serializer: LVSP v1 ('L','V', version=1, type=0x8, 28B outer header + CRC32C) */
inline size_t write_lvsp_midi_datagram(
    uint8_t                   *out,
    size_t                     cap,
    const UlacMidiFrameHeader &hdr,
    const UlacMidiEventWire   *events,
    uint16_t                   count,
    uint32_t                   wallclock_us,
    const uint8_t             *auth_key32 = nullptr
) noexcept {
    if (out == nullptr || cap < ULAC_MIDI_LVSP_HEADER_BYTES + ULAC_MIDI_FRAME_HDR_BYTES) return 0u;
    uint8_t *pl = out + ULAC_MIDI_LVSP_HEADER_BYTES;
    const size_t pl_len = serialize_midi_payload(pl, cap - ULAC_MIDI_LVSP_HEADER_BYTES, hdr, events, count, auth_key32);
    if (pl_len == 0u || pl_len > 0xFFFFu) return 0u;

    out[0] = ULAC_MIDI_LVSP_MAGIC0;
    out[1] = ULAC_MIDI_LVSP_MAGIC1;
    out[2] = static_cast<uint8_t>(((ULAC_MIDI_LVSP_VERSION & 0x0Fu) << 4) | (ULAC_MIDI_LVSP_TYPE_MIDI2 & 0x0Fu));
    out[3] = ULAC_MIDI_PKT_FLAG_HAS_CRC;
    store_le32(out + 4u,  hdr.batch_seq);
    store_le32(out + 8u,  wallclock_us);
    store_le16(out + 12u, 0u);
    store_le16(out + 14u, 1u);
    store_le16(out + 16u, 0u);
    store_le16(out + 18u, 1u);
    store_le16(out + 20u, static_cast<uint16_t>(pl_len));
    store_le16(out + 22u, static_cast<uint16_t>(hdr.batch_seq & 0xFFFFu));

    uint32_t crc = crc32c_update(0u, out, 24u);
    crc = crc32c_update(crc, pl, pl_len);
    store_le32(out + 24u, crc);
    return ULAC_MIDI_LVSP_HEADER_BYTES + pl_len;
}

/* Legacy / CrossLink v1 ('C','L', version=1, type=0x5, 24B outer header + CRC32C) serializer */
inline size_t write_cl_midi_datagram(
    uint8_t                   *out,
    size_t                     cap,
    const UlacMidiFrameHeader &hdr,
    const UlacMidiEventWire   *events,
    uint16_t                   count,
    uint32_t                   wallclock_us,
    const uint8_t             *auth_key32 = nullptr
) noexcept {
    if (out == nullptr || cap < ULAC_MIDI_CL_HEADER_BYTES + ULAC_MIDI_FRAME_HDR_BYTES) return 0u;
    uint8_t *pl = out + ULAC_MIDI_CL_HEADER_BYTES;
    const size_t pl_len = serialize_midi_payload(pl, cap - ULAC_MIDI_CL_HEADER_BYTES, hdr, events, count, auth_key32);
    if (pl_len == 0u || pl_len > 0xFFFFu) return 0u;

    out[0] = ULAC_MIDI_CL_MAGIC0;
    out[1] = ULAC_MIDI_CL_MAGIC1;
    out[2] = static_cast<uint8_t>(((ULAC_MIDI_CL_VERSION & 0x0Fu) << 4) | (ULAC_MIDI_CL_TYPE_MIDI2 & 0x0Fu));
    out[3] = ULAC_MIDI_PKT_FLAG_HAS_CRC;
    store_le32(out + 4u,  hdr.batch_seq);
    store_le32(out + 8u,  wallclock_us);
    store_le16(out + 12u, static_cast<uint16_t>(hdr.stream_id & 0xFFFFu));
    store_le16(out + 14u, static_cast<uint16_t>((hdr.stream_id >> 16) & 0xFFFFu));
    store_le16(out + 16u, static_cast<uint16_t>(pl_len));
    store_le16(out + 18u, static_cast<uint16_t>(hdr.batch_seq & 0xFFFFu));

    uint32_t crc = crc32c_update(0u, out, 20u);
    crc = crc32c_update(crc, pl, pl_len);
    store_le32(out + 20u, crc);
    return ULAC_MIDI_CL_HEADER_BYTES + pl_len;
}

/* Dual-signature parser: accepts BOTH ('L','V' type=0x8) AND ('C','L' type=0x5) */
inline bool parse_midi_datagram(
    const uint8_t       *in,
    size_t               len,
    UlacMidiFrameHeader &hdr,
    UlacMidiEventWire   *out_events,
    uint16_t             max_events,
    uint32_t            *out_wallclock_us = nullptr,
    uint8_t             *out_wire_format  = nullptr,
    const uint8_t       *auth_key32       = nullptr,
    bool                 require_auth     = false,
    bool                *out_auth_failed  = nullptr
) noexcept {
    if (out_auth_failed != nullptr) *out_auth_failed = false;
    if (in == nullptr || len < ULAC_MIDI_CL_HEADER_BYTES + ULAC_MIDI_FRAME_HDR_BYTES) return false;

    const uint8_t *pl = nullptr;
    size_t pl_len = 0u;
    uint8_t wfmt = 0u;

    if (in[0] == ULAC_MIDI_LVSP_MAGIC0 && in[1] == ULAC_MIDI_LVSP_MAGIC1) {
        if (len < ULAC_MIDI_LVSP_HEADER_BYTES + ULAC_MIDI_FRAME_HDR_BYTES) return false;
        const uint8_t ver  = static_cast<uint8_t>(in[2] >> 4);
        const uint8_t type = static_cast<uint8_t>(in[2] & 0x0Fu);
        if (ver != ULAC_MIDI_LVSP_VERSION || type != ULAC_MIDI_LVSP_TYPE_MIDI2) return false;
        const uint8_t flags = in[3];
        if (out_wallclock_us != nullptr) *out_wallclock_us = load_le32(in + 8u);
        pl_len = load_le16(in + 20u);
        if (ULAC_MIDI_LVSP_HEADER_BYTES + pl_len > len || pl_len < ULAC_MIDI_FRAME_HDR_BYTES) return false;
        pl = in + ULAC_MIDI_LVSP_HEADER_BYTES;
        if ((flags & ULAC_MIDI_PKT_FLAG_HAS_CRC) != 0u) {
            const uint32_t wire_crc = load_le32(in + 24u);
            uint32_t calc = crc32c_update(0u, in, 24u);
            calc = crc32c_update(calc, pl, pl_len);
            if (calc != wire_crc) return false;
        }
        wfmt = 1u;
    } else if (in[0] == ULAC_MIDI_CL_MAGIC0 && in[1] == ULAC_MIDI_CL_MAGIC1) {
        const uint8_t ver  = static_cast<uint8_t>(in[2] >> 4);
        const uint8_t type = static_cast<uint8_t>(in[2] & 0x0Fu);
        if (ver != ULAC_MIDI_CL_VERSION || type != ULAC_MIDI_CL_TYPE_MIDI2) return false;
        const uint8_t flags = in[3];
        if (out_wallclock_us != nullptr) *out_wallclock_us = load_le32(in + 8u);
        pl_len = load_le16(in + 16u);
        if (ULAC_MIDI_CL_HEADER_BYTES + pl_len > len || pl_len < ULAC_MIDI_FRAME_HDR_BYTES) return false;
        pl = in + ULAC_MIDI_CL_HEADER_BYTES;
        if ((flags & ULAC_MIDI_PKT_FLAG_HAS_CRC) != 0u) {
            const uint32_t wire_crc = load_le32(in + 20u);
            uint32_t calc = crc32c_update(0u, in, 20u);
            calc = crc32c_update(calc, pl, pl_len);
            if (calc != wire_crc) return false;
        }
        wfmt = 2u;
    } else {
        return false;
    }

    if (out_wire_format != nullptr) *out_wire_format = wfmt;

    hdr.stream_id        = load_le32(pl + 0u);
    hdr.batch_seq        = load_le32(pl + 4u);
    hdr.base_media_ts_us = load_le64(pl + 8u);
    hdr.event_count      = load_le16(pl + 16u);
    hdr.flags            = load_le16(pl + 18u);

    if (hdr.event_count > kMaxEventsPerPacket) return false;
    const size_t body_len = ULAC_MIDI_FRAME_HDR_BYTES + static_cast<size_t>(hdr.event_count) * ULAC_MIDI_EVENT_WIRE_BYTES;
    const bool has_hmac   = (hdr.flags & kUlacMidiFlagHmac64) != 0u;
    const size_t need_len = body_len + (has_hmac ? kHmac64TagBytes : 0u);
    if (pl_len < need_len) return false;

    if (require_auth && !has_hmac) {
        if (out_auth_failed != nullptr) *out_auth_failed = true;
        return false;
    }
    if (has_hmac && auth_key32 != nullptr) {
        uint8_t expected[kHmac64TagBytes];
        hmac_sha256_64(auth_key32, pl, body_len, expected);
        if (!ct_tag_equal(expected, pl + body_len)) {
            if (out_auth_failed != nullptr) *out_auth_failed = true;
            return false;
        }
    } else if (require_auth && auth_key32 == nullptr) {
        if (out_auth_failed != nullptr) *out_auth_failed = true;
        return false;
    }

    if (out_events != nullptr) {
        const uint16_t n = std::min<uint16_t>(hdr.event_count, max_events);
        for (uint16_t i = 0u; i < n; ++i) {
            const uint8_t *ep = pl + ULAC_MIDI_FRAME_HDR_BYTES + static_cast<size_t>(i) * ULAC_MIDI_EVENT_WIRE_BYTES;
            out_events[i].event_seq  = load_le32(ep + 0u);
            out_events[i].offset_us  = static_cast<int32_t>(load_le32(ep + 4u));
            out_events[i].status     = ep[8];
            out_events[i].data1      = ep[9];
            out_events[i].data2      = ep[10];
            out_events[i].port_index = ep[11];
            if (out_events[i].port_index >= kMaxMidiPorts) return false;
        }
        hdr.event_count = n;
    }
    return true;
}

/* ---- Dynamic LAN Subscription Packet ("CMID", 32 bytes, optional HMAC-64) ---- */
enum UlacMidiSubOp : uint8_t {
    kSubOpHello       = 1u,
    kSubOpUnsubscribe = 2u,
    kSubOpAck         = 3u
};

enum UlacMidiSubFlags : uint8_t {
    kSubFlagAudioSynced  = 0x01u,
    kSubFlagDirectLowLat = 0x02u,
    kSubFlagSendToHub    = 0x04u,
    kSubFlagHmac64       = 0x80u
};

struct UlacMidiSubPacket {
    uint8_t  op          = kSubOpHello;
    uint8_t  flags       = kSubFlagDirectLowLat;
    uint16_t port_mask   = 0xFFFFu;
    uint16_t ch_mask     = 0xFFFFu;
    uint16_t listen_port = 0u;
    uint32_t client_id   = 0u;
    char     name[16]{};
};

inline size_t write_sub_packet(
    uint8_t                 *out,
    size_t                   cap,
    const UlacMidiSubPacket &sp,
    const uint8_t           *auth_key32 = nullptr
) noexcept {
    if (out == nullptr || cap < ULAC_MIDI_SUB_PKT_BYTES) return 0u;
    std::memset(out, 0, ULAC_MIDI_SUB_PKT_BYTES);
    out[0] = 'C'; out[1] = 'M'; out[2] = 'I'; out[3] = 'D';
    out[4] = sp.op;
    out[5] = static_cast<uint8_t>(auth_key32 != nullptr ? (sp.flags | kSubFlagHmac64) : (sp.flags & static_cast<uint8_t>(~kSubFlagHmac64)));
    store_le16(out + 6u,  sp.port_mask);
    store_le16(out + 8u,  sp.ch_mask);
    store_le16(out + 10u, sp.listen_port);
    store_le32(out + 12u, sp.client_id);
    if (auth_key32 != nullptr) {
        std::memcpy(out + 16u, sp.name, 7u);
        out[23] = '\0';
        hmac_sha256_64(auth_key32, out, 24u, out + 24u);
    } else {
        std::memcpy(out + 16u, sp.name, 15u);
        out[31] = '\0';
    }
    return ULAC_MIDI_SUB_PKT_BYTES;
}

inline bool parse_sub_packet(
    const uint8_t     *in,
    size_t             len,
    UlacMidiSubPacket &sp,
    const uint8_t     *auth_key32   = nullptr,
    bool               require_auth = false
) noexcept {
    if (in == nullptr || len < ULAC_MIDI_SUB_PKT_BYTES) return false;
    if (in[0] != 'C' || in[1] != 'M' || in[2] != 'I' || in[3] != 'D') return false;
    const uint8_t op = in[4];
    const uint8_t fl = in[5];
    if (op < kSubOpHello || op > kSubOpAck) return false;
    const bool has_hmac = (fl & kSubFlagHmac64) != 0u;
    if (require_auth && (!has_hmac || auth_key32 == nullptr)) return false;
    if (has_hmac && auth_key32 != nullptr) {
        uint8_t tag[kHmac64TagBytes];
        hmac_sha256_64(auth_key32, in, 24u, tag);
        if (!ct_tag_equal(tag, in + 24u)) return false;
    }
    sp.op          = op;
    sp.flags       = fl;
    sp.port_mask   = load_le16(in + 6u);
    sp.ch_mask     = load_le16(in + 8u);
    sp.listen_port = load_le16(in + 10u);
    sp.client_id   = load_le32(in + 12u);
    std::memset(sp.name, 0, sizeof(sp.name));
    std::memcpy(sp.name, in + 16u, has_hmac ? 7u : 15u);
    return true;
}

/*
 * ============================================================================
 * 1. UlacMidiTx — Static 16-Event Redundancy Ring + Optional HMAC-SHA256-64
 *    Zero dynamic heap allocations.
 * ============================================================================
 */
class UlacMidiTx {
public:
    struct RingEntry {
        uint64_t media_ts_us = 0u;
        uint32_t event_seq   = 0u;
        uint8_t  status      = 0u;
        uint8_t  data1       = 0u;
        uint8_t  data2       = 0u;
        uint8_t  port_index  = 0u;
        uint8_t  tx_copies   = 0u;
        bool     valid       = false;
    };

    explicit UlacMidiTx(uint32_t stream_id = 0x554C4D32u) noexcept {
        set_stream_id(stream_id);
    }

    void set_stream_id(uint32_t sid) noexcept {
        stream_id_      = sid != 0u ? sid : 0x554C4D32u;
        next_event_seq_ = 1u;
        batch_seq_      = 0u;
        ring_head_      = 0u;
        ring_count_     = 0u;
        for (uint32_t i = 0u; i < kRedundancyRingSize; ++i) ring_[i].valid = false;
    }

    uint32_t stream_id() const noexcept { return stream_id_; }
    uint32_t batch_seq() const noexcept { return batch_seq_; }

    void set_auth_key(const uint8_t key[kAuthKeyBytes]) noexcept {
        if (key == nullptr) { clear_auth_key(); return; }
        std::memcpy(auth_key_, key, kAuthKeyBytes);
        has_auth_key_ = true;
    }

    void clear_auth_key() noexcept {
        std::memset(auth_key_, 0, sizeof(auth_key_));
        has_auth_key_ = false;
    }

    bool has_auth_key() const noexcept { return has_auth_key_; }

    uint32_t push_event(uint64_t media_ts_us, uint8_t status, uint8_t d1, uint8_t d2, uint8_t port_idx = 0u) noexcept {
        /* Normalize Note On vel=0 -> Note Off for deterministic release tracking */
        if ((status & 0xF0u) == 0x90u && d2 == 0u) {
            status = static_cast<uint8_t>(0x80u | (status & 0x0Fu));
        }
        const uint32_t seq = next_event_seq_++;
        RingEntry &e = ring_[ring_head_];
        e.media_ts_us = media_ts_us;
        e.event_seq   = seq;
        e.status      = status;
        e.data1       = d1;
        e.data2       = d2;
        e.port_index  = static_cast<uint8_t>(port_idx & 0x0Fu);
        e.tx_copies   = 0u;
        e.valid       = true;
        ring_head_ = (ring_head_ + 1u) % kRedundancyRingSize;
        if (ring_count_ < kRedundancyRingSize) ++ring_count_;
        return seq;
    }

    /* Builds a canonical LVSP v1 ('L','V' type=0x8) or CrossLink v1 ('C','L' type=0x5) datagram */
    size_t build_datagram(
        uint8_t *out,
        size_t   cap,
        uint64_t now_us,
        bool     is_heartbeat = false,
        bool     use_cl_v1    = false
    ) noexcept {
        UlacMidiEventWire evs[kRedundancyRingSize]{};
        uint16_t cnt = 0u;
        bool has_redundant = false;

        const uint32_t start = (ring_count_ == kRedundancyRingSize) ? ring_head_ : 0u;
        for (uint32_t i = 0u; i < ring_count_; ++i) {
            RingEntry &e = ring_[(start + i) % kRedundancyRingSize];
            if (!e.valid) continue;
            if (!is_heartbeat && e.tx_copies >= 3u) continue;
            if (is_heartbeat && e.tx_copies >= 6u && (now_us > e.media_ts_us) && (now_us - e.media_ts_us) > 500000ULL) continue;
            if (e.tx_copies > 0u) has_redundant = true;

            int64_t diff = static_cast<int64_t>(e.media_ts_us) - static_cast<int64_t>(now_us);
            if (diff > 2000000LL)  diff = 2000000LL;
            if (diff < -2000000LL) diff = -2000000LL;

            evs[cnt].event_seq  = e.event_seq;
            evs[cnt].offset_us  = static_cast<int32_t>(diff);
            evs[cnt].status     = e.status;
            evs[cnt].data1      = e.data1;
            evs[cnt].data2      = e.data2;
            evs[cnt].port_index = e.port_index;
            if (e.tx_copies < 255u) ++e.tx_copies;
            ++cnt;
        }
        if (cnt == 0u && !is_heartbeat) return 0u;

        UlacMidiFrameHeader hdr{};
        hdr.stream_id        = stream_id_;
        hdr.batch_seq        = ++batch_seq_;
        hdr.base_media_ts_us = now_us;
        hdr.event_count      = cnt;
        hdr.flags            = static_cast<uint16_t>(
            (has_redundant ? kUlacMidiFlagRedundant : 0u) |
            (is_heartbeat  ? kUlacMidiFlagHeartbeat : 0u) |
            (has_auth_key_ ? kUlacMidiFlagHmac64    : 0u)
        );
        const uint32_t wc = static_cast<uint32_t>(now_us & 0xFFFFFFFFULL);
        const uint8_t *kp = has_auth_key_ ? auth_key_ : nullptr;
        return use_cl_v1 ? write_cl_midi_datagram(out, cap, hdr, evs, cnt, wc, kp)
                         : write_lvsp_midi_datagram(out, cap, hdr, evs, cnt, wc, kp);
    }

    bool has_pending_retransmit() const noexcept {
        for (uint32_t i = 0u; i < ring_count_; ++i) {
            if (ring_[i].valid && ring_[i].tx_copies < 3u) return true;
        }
        return false;
    }

private:
    uint32_t  stream_id_      = 0x554C4D32u;
    uint32_t  next_event_seq_ = 1u;
    uint32_t  batch_seq_      = 0u;
    uint32_t  ring_head_      = 0u;
    uint32_t  ring_count_     = 0u;
    bool      has_auth_key_   = false;
    uint8_t   auth_key_[kAuthKeyBytes]{};
    RingEntry ring_[kRedundancyRingSize]{};
};

/*
 * ============================================================================
 * 2. UlacMidiRx — Dual-Format Receiver + 1024-Event Sliding-Window Deduplicator
 *    + Stream Epoch Reset + HMAC-SHA256-64 Verification & 64-Packet Anti-Replay
 *    Zero dynamic heap allocations.
 * ============================================================================
 */
class UlacMidiRx {
public:
    void reset() noexcept {
        has_stream_       = false;
        stream_id_        = 0u;
        max_event_seq_    = 0u;
        has_batch_        = false;
        max_batch_seq_    = 0u;
        batch_replay_map_ = 0u;
        std::memset(seen_bitmap_, 0, sizeof(seen_bitmap_));
        accepted_      = 0u;
        duplicates_    = 0u;
        epoch_resets_  = 0u;
        auth_failures_ = 0u;
        replay_drops_  = 0u;
    }

    void set_auth_key(const uint8_t key[kAuthKeyBytes], bool require_auth = true) noexcept {
        if (key == nullptr) { clear_auth_key(); return; }
        std::memcpy(auth_key_, key, kAuthKeyBytes);
        has_auth_key_ = true;
        require_auth_ = require_auth;
    }

    void clear_auth_key() noexcept {
        std::memset(auth_key_, 0, sizeof(auth_key_));
        has_auth_key_ = false;
        require_auth_ = false;
    }

    /*
     * Ingests one raw UDP datagram ('L','V' type=0x8 OR 'C','L' type=0x5), verifies CRC32C,
     * optional HMAC-SHA256-64 + anti-replay, deduplicates events over a 1024-event sliding window,
     * and writes ONLY newly accepted events into `out_events[0..max_out-1]`.
     * Returns true if the packet was valid (even if 0 new events remained after deduplication).
     */
    bool ingest_datagram(
        const uint8_t *dgram,
        size_t         len,
        UlacMidiEvent *out_events,
        uint16_t       max_out,
        uint16_t      &out_new_count,
        bool          *out_epoch_reset = nullptr
    ) noexcept {
        out_new_count = 0u;
        if (out_epoch_reset != nullptr) *out_epoch_reset = false;

        UlacMidiFrameHeader hdr{};
        UlacMidiEventWire   wire_evs[kMaxEventsPerPacket];
        uint8_t wfmt = 0u;
        bool auth_fail = false;
        const bool ok = parse_midi_datagram(
            dgram, len, hdr, wire_evs, kMaxEventsPerPacket,
            nullptr, &wfmt, has_auth_key_ ? auth_key_ : nullptr, require_auth_, &auth_fail
        );
        if (!ok) {
            if (auth_fail) ++auth_failures_;
            return false;
        }

        /* Epoch change check before anti-replay & event dedup */
        if (has_stream_ && hdr.stream_id != stream_id_) {
            stream_id_        = hdr.stream_id;
            has_batch_        = false;
            max_batch_seq_    = 0u;
            batch_replay_map_ = 0u;
            max_event_seq_    = 0u;
            has_event_seq_    = false;
            std::memset(seen_bitmap_, 0, sizeof(seen_bitmap_));
            ++epoch_resets_;
            if (out_epoch_reset != nullptr) *out_epoch_reset = true;
        } else if (!has_stream_) {
            has_stream_    = true;
            stream_id_     = hdr.stream_id;
            has_event_seq_ = false;
        }

        /* Anti-replay window on authenticated batches (64-batch sliding bitmap) */
        if ((hdr.flags & kUlacMidiFlagHmac64) != 0u && has_auth_key_) {
            if (!accept_batch_seq(hdr.batch_seq)) {
                ++replay_drops_;
                return false;
            }
        }

        for (uint16_t i = 0u; i < hdr.event_count; ++i) {
            const UlacMidiEventWire &we = wire_evs[i];
            if (!accept_event_seq(we.event_seq)) continue;
            if (out_events != nullptr && out_new_count < max_out) {
                UlacMidiEvent &ev = out_events[out_new_count++];
                ev.event_seq   = we.event_seq;
                const int64_t ts = static_cast<int64_t>(hdr.base_media_ts_us) + static_cast<int64_t>(we.offset_us);
                ev.media_ts_us = (ts > 0) ? static_cast<uint64_t>(ts) : 0u;
                ev.offset_us   = we.offset_us;
                ev.status      = ((we.status & 0xF0u) == 0x90u && we.data2 == 0u)
                                     ? static_cast<uint8_t>(0x80u | (we.status & 0x0Fu))
                                     : we.status;
                ev.data1       = we.data1;
                ev.data2       = we.data2;
                ev.port_index  = static_cast<uint8_t>(we.port_index & 0x0Fu);
                ev.wire_format = wfmt;
            }
        }
        return true;
    }

    /* Direct deduplicator entry point for pre-parsed events */
    bool accept_event(uint32_t stream_id, uint32_t event_seq, bool *out_epoch_reset = nullptr) noexcept {
        if (out_epoch_reset != nullptr) *out_epoch_reset = false;
        if (!has_stream_ || stream_id != stream_id_) {
            if (has_stream_) {
                ++epoch_resets_;
                if (out_epoch_reset != nullptr) *out_epoch_reset = true;
            }
            has_stream_    = true;
            stream_id_     = stream_id;
            has_event_seq_ = false;
            std::memset(seen_bitmap_, 0, sizeof(seen_bitmap_));
        }
        return accept_event_seq(event_seq);
    }

    uint64_t accepted() const noexcept      { return accepted_; }
    uint64_t duplicates() const noexcept    { return duplicates_; }
    uint64_t epoch_resets() const noexcept  { return epoch_resets_; }
    uint64_t auth_failures() const noexcept { return auth_failures_; }
    uint64_t replay_drops() const noexcept  { return replay_drops_; }
    uint32_t stream_id() const noexcept     { return stream_id_; }

private:
    bool accept_batch_seq(uint32_t bseq) noexcept {
        if (!has_batch_) {
            has_batch_        = true;
            max_batch_seq_    = bseq;
            batch_replay_map_ = 1ULL;
            return true;
        }
        const int32_t diff = static_cast<int32_t>(bseq - max_batch_seq_);
        if (diff > 0) {
            if (diff >= 64) batch_replay_map_ = 1ULL;
            else            batch_replay_map_ = (batch_replay_map_ << static_cast<uint32_t>(diff)) | 1ULL;
            max_batch_seq_ = bseq;
            return true;
        }
        const uint32_t age = static_cast<uint32_t>(-diff);
        if (age >= 64u) return false;
        const uint64_t bit = 1ULL << age;
        if ((batch_replay_map_ & bit) != 0u) return false;
        batch_replay_map_ |= bit;
        return true;
    }

    bool accept_event_seq(uint32_t eseq) noexcept {
        if (!has_event_seq_) {
            has_event_seq_ = true;
            max_event_seq_ = eseq;
            set_bit(eseq);
            ++accepted_;
            return true;
        }
        const int32_t diff = static_cast<int32_t>(eseq - max_event_seq_);
        if (diff > 0) {
            if (static_cast<uint32_t>(diff) >= kDedupWindowSize) {
                std::memset(seen_bitmap_, 0, sizeof(seen_bitmap_));
            } else {
                for (int32_t step = 1; step <= diff; ++step) {
                    clear_bit(max_event_seq_ + static_cast<uint32_t>(step));
                }
            }
            max_event_seq_ = eseq;
            set_bit(eseq);
            ++accepted_;
            return true;
        }
        const uint32_t age = static_cast<uint32_t>(-diff);
        if (age >= kDedupWindowSize || get_bit(eseq)) {
            ++duplicates_;
            return false;
        }
        set_bit(eseq);
        ++accepted_;
        return true;
    }

    void set_bit(uint32_t seq) noexcept {
        const uint32_t idx = seq & (kDedupWindowSize - 1u);
        seen_bitmap_[idx >> 6] |= (1ULL << (idx & 63u));
    }
    void clear_bit(uint32_t seq) noexcept {
        const uint32_t idx = seq & (kDedupWindowSize - 1u);
        seen_bitmap_[idx >> 6] &= ~(1ULL << (idx & 63u));
    }
    bool get_bit(uint32_t seq) const noexcept {
        const uint32_t idx = seq & (kDedupWindowSize - 1u);
        return (seen_bitmap_[idx >> 6] & (1ULL << (idx & 63u))) != 0u;
    }

    bool     has_stream_        = false;
    bool     has_event_seq_     = false;
    bool     has_batch_         = false;
    bool     has_auth_key_      = false;
    bool     require_auth_      = false;
    uint32_t stream_id_         = 0u;
    uint32_t max_event_seq_     = 0u;
    uint32_t max_batch_seq_     = 0u;
    uint64_t batch_replay_map_  = 0u;
    uint8_t  auth_key_[kAuthKeyBytes]{};
    uint64_t seen_bitmap_[kDedupWindowSize / 64u]{};
    uint64_t accepted_          = 0u;
    uint64_t duplicates_        = 0u;
    uint64_t epoch_resets_      = 0u;
    uint64_t auth_failures_     = 0u;
    uint64_t replay_drops_      = 0u;
};

/*
 * ============================================================================
 * 3. UlacMidiDejitterQueue — Fixed-Array RT MIDI Dejitter & Sample-Offset Queue
 *    Zero malloc/new, zero FP instructions.
 *    Modes:
 *      - DirectLowLatency : delivers immediately on arrival / up to `now_us`
 *      - AudioSynced      : maps timestamped MIDI events onto a 48 / 96 kHz
 *                           sample cursor with exact sub-block `sample_offset`
 * ============================================================================
 */
enum class UlacMidiSyncMode : uint8_t {
    DirectLowLatency = 0u,
    AudioSynced      = 1u
};

struct ScheduledMidiEvent {
    UlacMidiEvent ev;
    uint32_t      sample_offset; /* [0 .. block_frames - 1] in AudioSynced mode, 0 in Direct */
};

template <size_t Capacity = 256u>
class UlacMidiDejitterQueue {
    static_assert(Capacity >= 16u, "UlacMidiDejitterQueue Capacity must be >= 16");
public:
    void configure(
        UlacMidiSyncMode mode,
        uint32_t         sample_rate_hz  = 48000u,
        uint32_t         playout_delay_us = 2000u
    ) noexcept {
        mode_             = mode;
        sample_rate_hz_   = (sample_rate_hz > 0u) ? sample_rate_hz : 48000u;
        playout_delay_us_ = playout_delay_us;
        clear();
    }

    void clear() noexcept {
        count_    = 0u;
        anchored_ = false;
    }

    size_t size() const noexcept { return count_; }
    uint64_t overflows() const noexcept { return overflows_; }

    /* Inserts event sorted by (media_ts_us, event_seq) into fixed RAM array (0 malloc) */
    bool push(const UlacMidiEvent &ev) noexcept {
        if (count_ >= Capacity) {
            /* Drop oldest to bound latency without ever allocating */
            for (size_t i = 1u; i < count_; ++i) items_[i - 1u] = items_[i];
            --count_;
            ++overflows_;
        }
        size_t pos = count_;
        while (pos > 0u && comes_before(ev, items_[pos - 1u])) {
            items_[pos] = items_[pos - 1u];
            --pos;
        }
        items_[pos] = ev;
        ++count_;
        return true;
    }

    /* Direct Ultra-Low-Latency pop: drains all events ready up to `now_us` */
    size_t pop_direct(uint64_t now_us, ScheduledMidiEvent *out, size_t max_out) noexcept {
        if (out == nullptr || max_out == 0u || count_ == 0u) return 0u;
        size_t n = 0u;
        while (n < count_ && n < max_out) {
            if (mode_ == UlacMidiSyncMode::AudioSynced &&
                items_[n].media_ts_us + playout_delay_us_ > now_us) {
                break;
            }
            out[n].ev            = items_[n];
            out[n].sample_offset = 0u;
            ++n;
        }
        erase_front(n);
        return n;
    }

    /*
     * Audio-Synced (48 / 96 kHz) block pop:
     * Maps media timestamps onto [block_start_samples, block_start_samples + block_frames)
     * and computes exact integer sub-block `sample_offset` in [0 .. block_frames - 1] (0 FP!).
     */
    size_t pop_audio_block(
        uint64_t            block_start_samples,
        uint32_t            block_frames,
        ScheduledMidiEvent *out,
        size_t              max_out
    ) noexcept {
        if (out == nullptr || max_out == 0u || count_ == 0u || block_frames == 0u) return 0u;

        if (mode_ == UlacMidiSyncMode::DirectLowLatency) {
            const size_t n = std::min(count_, max_out);
            for (size_t i = 0u; i < n; ++i) {
                out[i].ev            = items_[i];
                out[i].sample_offset = 0u;
            }
            erase_front(n);
            return n;
        }

        if (!anchored_) {
            anchor_media_us_ = items_[0].media_ts_us;
            anchor_sample_   = block_start_samples;
            anchored_        = true;
        }

        const uint64_t block_end_samples = block_start_samples + block_frames;
        size_t emitted = 0u;
        size_t consumed = 0u;

        for (size_t i = 0u; i < count_ && emitted < max_out; ++i) {
            const int64_t dt_us = static_cast<int64_t>(items_[i].media_ts_us + playout_delay_us_) -
                                  static_cast<int64_t>(anchor_media_us_);
            int64_t target_smp = static_cast<int64_t>(anchor_sample_);
            if (dt_us >= 0) {
                const uint64_t u = static_cast<uint64_t>(dt_us);
                target_smp += static_cast<int64_t>((u / 1000000ULL) * sample_rate_hz_ +
                                                   ((u % 1000000ULL) * sample_rate_hz_) / 1000000ULL);
            } else {
                const uint64_t u = static_cast<uint64_t>(-dt_us);
                target_smp -= static_cast<int64_t>((u / 1000000ULL) * sample_rate_hz_ +
                                                   ((u % 1000000ULL) * sample_rate_hz_) / 1000000ULL);
            }

            if (target_smp >= static_cast<int64_t>(block_end_samples)) {
                break; /* Belongs to a future audio block */
            }
            uint32_t off = 0u;
            if (target_smp > static_cast<int64_t>(block_start_samples)) {
                off = static_cast<uint32_t>(target_smp - static_cast<int64_t>(block_start_samples));
                if (off >= block_frames) off = block_frames - 1u;
            }
            out[emitted].ev            = items_[i];
            out[emitted].sample_offset = off;
            ++emitted;
            ++consumed;
        }
        erase_front(consumed);
        return emitted;
    }

private:
    static bool comes_before(const UlacMidiEvent &a, const UlacMidiEvent &b) noexcept {
        if (a.media_ts_us != b.media_ts_us) return a.media_ts_us < b.media_ts_us;
        return static_cast<int32_t>(a.event_seq - b.event_seq) < 0;
    }

    void erase_front(size_t n) noexcept {
        if (n == 0u) return;
        if (n >= count_) { count_ = 0u; return; }
        for (size_t i = n; i < count_; ++i) items_[i - n] = items_[i];
        count_ -= n;
    }

    UlacMidiSyncMode mode_             = UlacMidiSyncMode::DirectLowLatency;
    uint32_t         sample_rate_hz_   = 48000u;
    uint32_t         playout_delay_us_ = 2000u;
    bool             anchored_         = false;
    uint64_t         anchor_media_us_  = 0u;
    uint64_t         anchor_sample_    = 0u;
    size_t           count_            = 0u;
    uint64_t         overflows_        = 0u;
    UlacMidiEvent    items_[Capacity]{};
};

} /* namespace ulac::midi */
#endif /* __cplusplus */

#endif /* ULAC_MIDI_H */
