#ifndef ULAC_TRANSPORT_PACKET_HPP
#define ULAC_TRANSPORT_PACKET_HPP

#include "ulac/ulac.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ulac::transport {

inline constexpr uint16_t kChronoMagic       = 0x554Cu; /* 'U','L' LE */
inline constexpr uint8_t  kChronoProtoVer    = 1u;
inline constexpr uint8_t  kChronoProtoVerMt  = 2u;     /* v1.7 Multi-Tile Super-Datagram (Ethernet) */
/*
 * v1.7.1 Superframe Slice Container (proto 3, Ethernet): the superframe is coded once as
 * [uint16 tile_byte_len[T]][tile 0]..[tile T-1] (32-channel wide tiles, tile t = channels 32t..32t+31) and that
 * byte string is cut into segments of equal capacity. Header: tile_id = segment index, tile_ch_offset = segment
 * count, tile_ch_count = T. Payload: [uint24 byte_offset][uint24 total_len][bytes].
 */
inline constexpr uint8_t  kChronoProtoVerSf  = 3u;
inline constexpr size_t   kSfSegHdrBytes     = 6u;
inline constexpr uint32_t kSfTileChannels    = 32u;
inline constexpr uint32_t kSfMaxTiles        = 8u;   /* 256 / 32 */
inline constexpr uint32_t kSfMaxSegments     = 255u;
inline constexpr size_t   kChronoHeaderBytes = 32u;
inline constexpr size_t   kChronoAnchorBytes = 12u;
/* Standard datagram: the largest UDP payload of a 1500 B Ethernet MTU (IPv4 20 + UDP 8) */
inline constexpr size_t   kChronoStdUdpBytes = 1472u;
/* v1.7.2 buffer ceiling: jumbo frames (9000 B UDP payload; --mtu-payload up to this) */
inline constexpr size_t   kChronoMaxUdpBytes = 9000u;
/* Wi-Fi / phone datagram ceiling of v1.x (the default packet size stays 1200 B / 1158 B with FEC) */
inline constexpr size_t   kChronoWifiUdpBytes = 1200u;
/* Multi-Tile container: per tile [tile_idx][ch_offset][(ch_count-1)<<4 | len>>8][len & 0xFF] */
inline constexpr size_t   kMtDescBytes       = 4u;
inline constexpr uint32_t kMtMaxTiles        = 64u;
inline constexpr size_t   kGhostHeaderBytes  = 4u;
inline constexpr uint32_t kGhostMaxDelay     = 8u;

inline constexpr uint8_t kFlagHasAnchor  = 0x10u;
inline constexpr uint8_t kFlagHasGhost   = 0x20u;
inline constexpr uint8_t kFlagIsFec      = 0x40u;
inline constexpr uint8_t kFlagBitDepth24 = 0x80u;

struct ChronoAnchor {
    uint16_t video_stream_id;
    uint16_t sample_offset_in_frame;
    uint32_t video_frame_number;
    uint32_t smpte_bcd;
};

struct ChronoHeader {
    uint16_t magic;
    uint8_t  version_flags;
    uint8_t  tile_id;
    uint8_t  tile_ch_offset;
    uint8_t  tile_ch_count;
    uint16_t frame_samples; /* 24, 32, 48, 96, or 192 */
    uint16_t payload_len;
    uint32_t stream_id;
    uint32_t pkt_seq;
    uint64_t sample_seq_64;
    uint64_t capture_pts_ns;
};

struct ParsedChronoPacket {
    ChronoHeader   hdr;
    bool           has_anchor;
    ChronoAnchor   anchor;
    bool           has_ghost;
    uint8_t        ghost_delay_frames;
    uint8_t        ghost_ch_count;
    const uint8_t *primary_ptr;
    size_t         primary_len;
    const uint8_t *ghost_ptr;
    size_t         ghost_len;
};

/*
 * v1.7.2: the buffer holds a jumbo datagram (9000 B), so a packet is never zero-filled on construction and a copy
 * moves only the `len` bytes in use (a 1472 B datagram costs what it did before the jumbo ceiling).
 */
struct EncodedUdpPacket {
    uint32_t pkt_seq;
    uint16_t len;
    uint8_t  bytes[kChronoMaxUdpBytes];

    EncodedUdpPacket() : pkt_seq(0u), len(0u) {}
    EncodedUdpPacket(const EncodedUdpPacket &o) : pkt_seq(o.pkt_seq), len(o.len) { copy_bytes(o); }
    EncodedUdpPacket &operator=(const EncodedUdpPacket &o) {
        if (this != &o) { pkt_seq = o.pkt_seq; len = o.len; copy_bytes(o); }
        return *this;
    }

private:
    void copy_bytes(const EncodedUdpPacket &o) {
        const size_t n = o.len <= kChronoMaxUdpBytes ? o.len : kChronoMaxUdpBytes;
        for (size_t i = 0u; i < n; ++i) bytes[i] = o.bytes[i];
    }
};

/* Strictly aligned, UB-free Little-Endian serialization / parsing with validation */
size_t serialize_chrono_header(const ChronoHeader &hdr, uint8_t out[kChronoHeaderBytes]);
bool   parse_chrono_header(const uint8_t *in, size_t in_size, ChronoHeader &hdr);

size_t serialize_chrono_anchor(const ChronoAnchor &anc, uint8_t out[kChronoAnchorBytes]);
bool   parse_chrono_anchor(const uint8_t *in, size_t in_size, ChronoAnchor &anc);

bool   parse_chrono_packet(const uint8_t *in, size_t in_size, ParsedChronoPacket &out);

/* Proto version of a parsed header: 1 = one tile per datagram, 2 = Multi-Tile container */
inline uint8_t chrono_proto(const ChronoHeader &h) { return static_cast<uint8_t>(h.version_flags & 0x03u); }

struct MtTileRef {
    uint8_t        tile_idx;
    uint8_t        ch_offset;
    uint8_t        ch_count;
    uint16_t       len;
    const uint8_t *data;
};

/*
 * Walks the descriptors of a v2 container payload (tile count = hdr.tile_id). Every tile is a complete
 * ulac_encode_tile_slice() blob: it decodes on its own, whatever happened to its neighbours.
 * Returns the number of tiles, 0 on any malformed / out-of-range descriptor.
 */
uint32_t parse_mt_container(const ParsedChronoPacket &p, MtTileRef out[kMtMaxTiles]);

/*
 * Stateful ChronoAudio superframe packetizer:
 *   - Encodes tiles with ulac_encode_tile_slice
 *   - Automatically sub-tiles whenever a packet would exceed 1200 B MTU
 *   - Optionally attaches an L3 Ghost side-stream block for frame (T - D)
 */
class ChronoPacketizer {
public:
    ChronoPacketizer();

    void configure(
        const ulac_config_t &cfg,
        uint32_t             stream_id,
        bool                 enable_ghost,
        uint8_t              ghost_delay_frames = 3u
    );

    void reset();

    /*
     * Packetizes one planar superframe into <= 1200 B UDP packets.
     * Appends emitted packets to out_packets.
     */
    bool packetize_superframe(
        const int32_t                 *pcm_planar,
        uint64_t                       sample_seq_64,
        uint64_t                       capture_pts_ns,
        const ChronoAnchor            *anchor, /* optional */
        std::vector<EncodedUdpPacket> &out_packets
    );

    uint32_t next_pkt_seq() const { return next_pkt_seq_; }

    /* Live ABR switch: changes profile / Ghost without resetting pkt_seq continuity */
    void set_profile(uint8_t profile, bool enable_ghost, uint8_t ghost_delay_frames = 3u);

    /* Split tiles so that no packet exceeds `bytes` (e.g. kFecMaxMediaBytes when FEC is in use) */
    void set_max_packet_bytes(size_t bytes);

private:
    static constexpr uint32_t kMaxGhostDelay = kGhostMaxDelay;
    static constexpr uint32_t kGhostRingSize = kGhostMaxDelay + 1u;

    struct GhostTileCache {
        uint8_t  ch_offset;
        uint8_t  ch_count;
        uint16_t len;
        uint8_t  data[512];
    };

    struct GhostFrameCache {
        bool           valid;
        uint64_t       sample_seq_64;
        uint32_t       num_tiles;
        GhostTileCache tiles[32];
    };

    bool emit_tile_recursive(
        const int32_t                 *pcm_planar,
        uint8_t                        ch_offset,
        uint8_t                        ch_count,
        uint8_t                       &tile_id,
        uint64_t                       sample_seq_64,
        uint64_t                       capture_pts_ns,
        const ChronoAnchor            *anchor,
        const GhostFrameCache         *ghost_src,
        std::vector<EncodedUdpPacket> &out_packets
    );

    ulac_config_t   cfg_;
    ulac_config_t   ghost_cfg_;
    uint32_t        stream_id_;
    uint32_t        next_pkt_seq_;
    bool            enable_ghost_;
    uint8_t         ghost_delay_;
    size_t          max_packet_;
    uint32_t        frame_counter_;
    GhostFrameCache ghost_ring_[kGhostRingSize];
};

/*
 * v1.7 Multi-Tile Super-Datagram packetizer (wired Ethernet, L0 / fixed profile, no Ghost):
 * packs several self-contained tiles of ONE superframe into each datagram <= max_bytes.
 * Tile spans are chosen from the previous frame's per-channel sizes so that a container is filled
 * in one encode pass; a tile that turns out too big is re-encoded with fewer channels (counted).
 * Containers never mix superframes, so a lost datagram costs only its own channels of one frame.
 */
struct SfSegment {
    uint8_t        idx, count, tiles;
    uint32_t       offset, total;
    const uint8_t *data;
    size_t         len;
};
/* Validates a v3 media datagram (already parsed) and returns its segment */
bool parse_sf_segment(const ParsedChronoPacket &p, SfSegment &out);

/* v1.8.0 zero-copy v3 segment: 38 B header (Chrono 32 + segment 6) and a slice of the packetizer's superframe buffer */
inline constexpr size_t kSfTxHdrBytes = kChronoHeaderBytes + kSfSegHdrBytes;
struct SfTxSeg {
    uint8_t        hdr[kSfTxHdrBytes];
    const uint8_t *data;   /* valid until the next packetize call */
    uint16_t       len;
};

class SfPacketizer {
public:
    /* cfg.num_channels = all channels of the stream (<= 256); max_bytes = largest media datagram */
    void configure(const ulac_config_t &cfg, uint32_t stream_id, size_t max_bytes);
    /* Appends the segments of one superframe (pkt_seq left 0: the sender numbers datagrams) */
    bool packetize_superframe(const int32_t *pcm_planar, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                              std::vector<EncodedUdpPacket> &out_packets);
    /* Same superframe without copying the payload: returns the segment count (0 = failure), pkt_seq left 0 */
    uint32_t packetize_superframe_iov(const int32_t *pcm_planar, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                      SfTxSeg *out, uint32_t max_out);
    uint64_t tiles() const { return tiles_; }
    uint64_t superframe_bytes() const { return bytes_; }
    uint32_t segment_capacity() const { return static_cast<uint32_t>(cap_); }

private:
    ulac_config_t        cfg_{};
    uint32_t             stream_id_ = 1u;
    size_t               cap_ = 0u;
    std::vector<uint8_t> buf_;
    uint64_t             tiles_ = 0u, bytes_ = 0u;
};

class MtPacketizer {
public:
    MtPacketizer();

    /* ch0: first global channel of this part (parallel encoders own contiguous ranges) */
    void configure(const ulac_config_t &cfg, uint32_t stream_id, uint16_t ch0, size_t max_bytes);

    /* Encodes channels [ch0, ch0 + cfg.num_channels) of pcm_planar (global planar layout). */
    bool packetize_superframe(const int32_t *pcm_planar_global, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                              std::vector<EncodedUdpPacket> &out_packets);

    /* Safety margin on the predicted tile size, Q8 (default 16 = 6.25 %) */
    void set_fill_margin_q8(uint32_t m) { margin_q8_ = m; }

    uint64_t tiles() const { return tiles_; }
    uint64_t reencodes() const { return reencodes_; }

private:
    struct Open {
        EncodedUdpPacket pkt;
        size_t           pos;
        uint32_t         n_tiles;
    };
    void open_container(uint64_t sample_seq_64, uint64_t capture_pts_ns);
    void close_container(std::vector<EncodedUdpPacket> &out);

    ulac_config_t        cfg_;
    uint32_t             stream_id_;
    uint16_t             ch0_;
    size_t               max_bytes_;
    std::vector<uint16_t> est_;   /* bytes per channel, Q4, from the previous frame */
    Open                 cur_;
    uint8_t              tile_idx_;
    uint32_t             margin_q8_ = 16u;
    uint64_t             tiles_, reencodes_;
};

} /* namespace ulac::transport */

#endif /* ULAC_TRANSPORT_PACKET_HPP */
