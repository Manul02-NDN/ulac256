#include "ulac_packet.hpp"

#include <algorithm>
#include <cstring>

namespace ulac::transport {

namespace {

inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t *p, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline uint16_t get_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t get_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8u));
    }
    return v;
}

inline int frame_samples_to_code(uint16_t n) {
    switch (n) {
        case 32u:  return 0;
        case 48u:  return 1;
        case 96u:  return 2;
        case 192u: return 3;
        case 24u:  return 4; /* v1.9.0: sub-ms 24-sample frame (bit 7 of out[5]) */
        default:   return -1;
    }
}

inline uint16_t code_to_frame_samples(uint8_t code) {
    switch (code & 3u) {
        case 0u: return 32u;
        case 1u: return 48u;
        case 2u: return 96u;
        default: return 192u;
    }
}

} /* namespace */

size_t serialize_chrono_header(const ChronoHeader &hdr, uint8_t out[kChronoHeaderBytes]) {
    const int fcode = frame_samples_to_code(hdr.frame_samples);
    const uint8_t pv  = static_cast<uint8_t>(hdr.version_flags & 0x03u);
    const uint8_t ver = (pv == kChronoProtoVerMt || pv == kChronoProtoVerSf) ? pv : kChronoProtoVer;
    const uint8_t vf = static_cast<uint8_t>(
        (hdr.version_flags & 0xF0u) |
        (ver & 0x03u) |
        ((static_cast<uint8_t>((fcode >= 0 && fcode <= 3) ? fcode : 1) & 0x03u) << 2)
    );

    put_u16_le(out + 0u,  kChronoMagic);
    out[2] = vf;
    out[3] = hdr.tile_id;
    out[4] = hdr.tile_ch_offset;
    out[5] = static_cast<uint8_t>((hdr.tile_ch_count & 0x7Fu) | ((fcode == 4) ? 0x80u : 0x00u));
    put_u16_le(out + 6u,  hdr.payload_len);
    put_u32_le(out + 8u,  hdr.stream_id);
    put_u32_le(out + 12u, hdr.pkt_seq);
    put_u64_le(out + 16u, hdr.sample_seq_64);
    put_u64_le(out + 24u, hdr.capture_pts_ns);
    return kChronoHeaderBytes;
}

bool parse_chrono_header(const uint8_t *in, size_t in_size, ChronoHeader &hdr) {
    if (in == nullptr || in_size < kChronoHeaderBytes || in_size > kChronoMaxUdpBytes) {
        return false;
    }
    const uint16_t magic = get_u16_le(in + 0u);
    if (magic != kChronoMagic) {
        return false;
    }
    const uint8_t vf = in[2];
    const uint8_t ver = static_cast<uint8_t>(vf & 0x03u);
    if (ver != kChronoProtoVer && ver != kChronoProtoVerMt && ver != kChronoProtoVerSf) {
        return false;
    }
    const bool is_f24  = (in[5] & 0x80u) != 0u;
    hdr.magic          = magic;
    hdr.version_flags  = vf;
    hdr.tile_id        = in[3];
    hdr.tile_ch_offset = in[4];
    hdr.tile_ch_count  = static_cast<uint8_t>(in[5] & 0x7Fu);
    hdr.frame_samples  = is_f24 ? 24u : code_to_frame_samples(static_cast<uint8_t>((vf >> 2) & 0x03u));
    hdr.payload_len    = get_u16_le(in + 6u);
    hdr.stream_id      = get_u32_le(in + 8u);
    hdr.pkt_seq        = get_u32_le(in + 12u);
    hdr.sample_seq_64  = get_u64_le(in + 16u);
    hdr.capture_pts_ns = get_u64_le(in + 24u);

    if ((vf & kFlagIsFec) == 0u && ver == kChronoProtoVerSf) {
        /* Slice container: segment idx < count, 1..8 tiles, no Ghost */
        if (hdr.tile_ch_offset == 0u || hdr.tile_id >= hdr.tile_ch_offset || hdr.tile_ch_count == 0u ||
            hdr.tile_ch_count > kSfMaxTiles || (vf & kFlagHasGhost) != 0u) return false;
    } else if ((vf & kFlagIsFec) == 0u && ver == kChronoProtoVerMt) {
        /* Container: tile_id = number of tiles, the spans live in the descriptors */
        if (hdr.tile_id == 0u || hdr.tile_id > kMtMaxTiles || hdr.tile_ch_count != 0u || hdr.tile_ch_offset != 0u ||
            (vf & kFlagHasGhost) != 0u) return false;
    } else if ((vf & kFlagIsFec) == 0u) {
        if (hdr.tile_ch_count == 0u || hdr.tile_ch_count > 16u) return false;
        if (static_cast<uint32_t>(hdr.tile_ch_offset) + hdr.tile_ch_count > ULAC_MAX_CHANNELS) {
            return false;
        }
    }
    return true;
}

size_t serialize_chrono_anchor(const ChronoAnchor &anc, uint8_t out[kChronoAnchorBytes]) {
    put_u16_le(out + 0u, anc.video_stream_id);
    put_u16_le(out + 2u, anc.sample_offset_in_frame);
    put_u32_le(out + 4u, anc.video_frame_number);
    put_u32_le(out + 8u, anc.smpte_bcd);
    return kChronoAnchorBytes;
}

bool parse_chrono_anchor(const uint8_t *in, size_t in_size, ChronoAnchor &anc) {
    if (in == nullptr || in_size < kChronoAnchorBytes) return false;
    anc.video_stream_id        = get_u16_le(in + 0u);
    anc.sample_offset_in_frame = get_u16_le(in + 2u);
    anc.video_frame_number     = get_u32_le(in + 4u);
    anc.smpte_bcd              = get_u32_le(in + 8u);
    return true;
}

bool parse_chrono_packet(const uint8_t *in, size_t in_size, ParsedChronoPacket &out) {
    out = ParsedChronoPacket{};
    if (!parse_chrono_header(in, in_size, out.hdr)) {
        return false;
    }

    size_t pos = kChronoHeaderBytes;
    if ((out.hdr.version_flags & kFlagHasAnchor) != 0u) {
        if (pos + kChronoAnchorBytes > in_size) return false;
        if (!parse_chrono_anchor(in + pos, in_size - pos, out.anchor)) return false;
        out.has_anchor = true;
        pos += kChronoAnchorBytes;
    }

    if (pos + out.hdr.payload_len != in_size) {
        return false;
    }

    const uint8_t *pay = in + pos;
    const size_t   plen = out.hdr.payload_len;

    if ((out.hdr.version_flags & kFlagHasGhost) != 0u) {
        if (plen < kGhostHeaderBytes) return false;
        const uint16_t glen = get_u16_le(pay + 0u);
        const uint8_t  gdel = pay[2];
        const uint8_t  gch  = pay[3];
        if (gdel == 0u || gdel > kGhostMaxDelay || gch == 0u || gch > 16u) return false;
        if (kGhostHeaderBytes + glen > plen) return false;

        out.has_ghost          = true;
        out.ghost_delay_frames = gdel;
        out.ghost_ch_count     = gch;
        out.primary_ptr        = pay + kGhostHeaderBytes;
        out.primary_len        = plen - kGhostHeaderBytes - glen;
        out.ghost_ptr          = out.primary_ptr + out.primary_len;
        out.ghost_len          = glen;
    } else {
        out.has_ghost   = false;
        out.primary_ptr = pay;
        out.primary_len = plen;
        out.ghost_ptr   = nullptr;
        out.ghost_len   = 0u;
    }

    return true;
}

bool parse_sf_segment(const ParsedChronoPacket &p, SfSegment &out) {
    if (chrono_proto(p.hdr) != kChronoProtoVerSf || (p.hdr.version_flags & kFlagIsFec) != 0u ||
        p.primary_ptr == nullptr || p.primary_len <= kSfSegHdrBytes) return false;
    const uint8_t *d = p.primary_ptr;
    out.idx    = p.hdr.tile_id;
    out.count  = p.hdr.tile_ch_offset;
    out.tiles  = p.hdr.tile_ch_count;
    out.offset = static_cast<uint32_t>(d[0]) | (static_cast<uint32_t>(d[1]) << 8) | (static_cast<uint32_t>(d[2]) << 16);
    out.total  = static_cast<uint32_t>(d[3]) | (static_cast<uint32_t>(d[4]) << 8) | (static_cast<uint32_t>(d[5]) << 16);
    out.data   = d + kSfSegHdrBytes;
    out.len    = p.primary_len - kSfSegHdrBytes;
    return out.total >= 2u * out.tiles && static_cast<uint64_t>(out.offset) + out.len <= out.total;
}

void SfPacketizer::configure(const ulac_config_t &cfg, uint32_t stream_id, size_t max_bytes) {
    cfg_       = cfg;
    stream_id_ = stream_id;
    if (max_bytes > kChronoMaxUdpBytes) max_bytes = kChronoMaxUdpBytes;
    cap_ = (max_bytes > kChronoHeaderBytes + kSfSegHdrBytes + 64u) ? max_bytes - kChronoHeaderBytes - kSfSegHdrBytes : 64u;
    const uint32_t T = (cfg.num_channels + kSfTileChannels - 1u) / kSfTileChannels;
    /* worst case per tile: raw 24-bit bypass + masks/flags */
    buf_.assign(2u * T + static_cast<size_t>(T) * (static_cast<size_t>(kSfTileChannels) * cfg.frame_size * 3u + 64u), 0u);
    tiles_ = bytes_ = 0u;
}

uint32_t SfPacketizer::packetize_superframe_iov(const int32_t *pcm, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                                SfTxSeg *out, uint32_t max_out) {
    if (pcm == nullptr || out == nullptr || cfg_.num_channels == 0u) return 0u;
    const uint32_t T = (cfg_.num_channels + kSfTileChannels - 1u) / kSfTileChannels;
    if (T > kSfMaxTiles) return 0u;
    size_t pos = 2u * T;
    /* Every tile is coded exactly once (no re-encodes) */
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t c0  = t * kSfTileChannels;
        const uint32_t cnt = std::min<uint32_t>(kSfTileChannels, cfg_.num_channels - c0);
        ulac_config_t tc = cfg_;
        tc.num_channels = static_cast<uint16_t>(cnt);
        size_t n = 0u;
        if (ulac_encode_tile_slice_ex(&tc, pcm + static_cast<size_t>(c0) * cfg_.frame_size, static_cast<uint8_t>(cnt),
                                      ULAC_TILE_EXT_CONST_CH | ULAC_TILE_EXT_WIDE32, buf_.data() + pos, buf_.size() - pos, &n) != ULAC_OK ||
            n > 0xFFFFu) return 0u;
        put_u16_le(buf_.data() + 2u * t, static_cast<uint16_t>(n));
        pos += n;
    }
    const size_t total = pos;
    const size_t K = (total + cap_ - 1u) / cap_;
    if (K == 0u || K > kSfMaxSegments || K > max_out || total > 0xFFFFFFu) return 0u;
    tiles_ += T;
    bytes_ += total;
    ChronoHeader hdr{};
    hdr.magic          = kChronoMagic;
    hdr.version_flags  = static_cast<uint8_t>(((cfg_.bit_depth == 24u) ? kFlagBitDepth24 : 0u) | kChronoProtoVerSf);
    hdr.tile_ch_offset = static_cast<uint8_t>(K);
    hdr.tile_ch_count  = static_cast<uint8_t>(T);
    hdr.frame_samples  = cfg_.frame_size;
    hdr.stream_id      = stream_id_;
    hdr.sample_seq_64  = sample_seq_64;
    hdr.capture_pts_ns = capture_pts_ns;
    for (size_t k = 0u; k < K; ++k) {
        const size_t off = k * cap_;
        const size_t len = std::min(cap_, total - off);
        SfTxSeg &sg = out[k];
        hdr.tile_id     = static_cast<uint8_t>(k);
        hdr.payload_len = static_cast<uint16_t>(kSfSegHdrBytes + len);
        const size_t p = serialize_chrono_header(hdr, sg.hdr);
        uint8_t *d = sg.hdr + p;
        d[0] = static_cast<uint8_t>(off & 0xFFu); d[1] = static_cast<uint8_t>((off >> 8) & 0xFFu); d[2] = static_cast<uint8_t>((off >> 16) & 0xFFu);
        d[3] = static_cast<uint8_t>(total & 0xFFu); d[4] = static_cast<uint8_t>((total >> 8) & 0xFFu); d[5] = static_cast<uint8_t>((total >> 16) & 0xFFu);
        sg.data = buf_.data() + off;
        sg.len  = static_cast<uint16_t>(len);
    }
    return static_cast<uint32_t>(K);
}

bool SfPacketizer::packetize_superframe(const int32_t *pcm, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                        std::vector<EncodedUdpPacket> &out) {
    SfTxSeg seg[kSfMaxSegments];
    const uint32_t K = packetize_superframe_iov(pcm, sample_seq_64, capture_pts_ns, seg, kSfMaxSegments);
    if (K == 0u) return false;
    for (uint32_t k = 0u; k < K; ++k) {
        out.emplace_back();
        EncodedUdpPacket &pk = out.back();
        std::memcpy(pk.bytes, seg[k].hdr, kSfTxHdrBytes);
        std::memcpy(pk.bytes + kSfTxHdrBytes, seg[k].data, seg[k].len);
        pk.len     = static_cast<uint16_t>(kSfTxHdrBytes + seg[k].len);
        pk.pkt_seq = 0u;
    }
    return true;
}

uint32_t parse_mt_container(const ParsedChronoPacket &p, MtTileRef out[kMtMaxTiles]) {
    if (chrono_proto(p.hdr) != kChronoProtoVerMt || (p.hdr.version_flags & kFlagIsFec) != 0u || p.primary_ptr == nullptr) return 0u;
    const uint32_t n = p.hdr.tile_id;
    size_t pos = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (pos + kMtDescBytes > p.primary_len) return 0u;
        const uint8_t *d = p.primary_ptr + pos;
        MtTileRef &t = out[i];
        t.tile_idx  = d[0];
        t.ch_offset = d[1];
        t.ch_count  = static_cast<uint8_t>((d[2] >> 4) + 1u);
        t.len       = static_cast<uint16_t>((static_cast<uint16_t>(d[2] & 0x0Fu) << 8) | d[3]);
        pos += kMtDescBytes;
        if (t.len < 3u || pos + t.len > p.primary_len ||
            static_cast<uint32_t>(t.ch_offset) + t.ch_count > ULAC_MAX_CHANNELS) return 0u;
        t.data = p.primary_ptr + pos;
        pos += t.len;
    }
    return pos == p.primary_len ? n : 0u;
}

ChronoPacketizer::ChronoPacketizer()
    : cfg_{},
      ghost_cfg_{},
      stream_id_(1u),
      next_pkt_seq_(0u),
      enable_ghost_(false),
      ghost_delay_(3u),
      max_packet_(kChronoWifiUdpBytes),
      frame_counter_(0u) {
    reset();
}

void ChronoPacketizer::configure(
    const ulac_config_t &cfg,
    uint32_t             stream_id,
    bool                 enable_ghost,
    uint8_t              ghost_delay_frames
) {
    cfg_          = cfg;
    stream_id_    = stream_id;
    enable_ghost_ = enable_ghost;
    ghost_delay_  = (ghost_delay_frames < 1u) ? 1u :
                    (ghost_delay_frames > kMaxGhostDelay ? static_cast<uint8_t>(kMaxGhostDelay) : ghost_delay_frames);

    /* Ghost always uses ultra-compact L3 Survival Link profile */
    ghost_cfg_               = cfg;
    ghost_cfg_.qmode         = ULAC_QMODE_PROFILE;
    ghost_cfg_.profile       = ULAC_PROFILE_L3;
    ghost_cfg_.noise_shaping = ULAC_NS_LPC_WEIGHTED;

    reset();
}

void ChronoPacketizer::reset() {
    next_pkt_seq_  = 0u;
    frame_counter_ = 0u;
    for (uint32_t i = 0u; i < kGhostRingSize; ++i) {
        ghost_ring_[i].valid     = false;
        ghost_ring_[i].num_tiles = 0u;
    }
}

/* ==================== MtPacketizer ==================== */

MtPacketizer::MtPacketizer()
    : cfg_{}, stream_id_(1u), ch0_(0u), max_bytes_(kChronoStdUdpBytes), cur_{}, tile_idx_(0u), tiles_(0u), reencodes_(0u) {}

void MtPacketizer::configure(const ulac_config_t &cfg, uint32_t stream_id, uint16_t ch0, size_t max_bytes) {
    cfg_       = cfg;
    stream_id_ = stream_id;
    ch0_       = ch0;
    /* v2 tile descriptors carry 12-bit lengths: Multi-Tile containers stay within the 1472 B standard datagram
       (jumbo frames are a v3 container feature) */
    max_bytes_ = (max_bytes < 256u) ? 256u : (max_bytes > kChronoStdUdpBytes ? kChronoStdUdpBytes : max_bytes);
    /* First frame: assume 2 B / sample until real sizes are known */
    est_.assign(cfg.num_channels, static_cast<uint16_t>(cfg.frame_size * 2u * 16u));
    tiles_ = reencodes_ = 0u;
}

void MtPacketizer::open_container(uint64_t sample_seq_64, uint64_t capture_pts_ns) {
    ChronoHeader hdr{};
    hdr.magic          = kChronoMagic;
    hdr.version_flags  = static_cast<uint8_t>(((cfg_.bit_depth == 24u) ? kFlagBitDepth24 : 0u) | kChronoProtoVerMt);
    hdr.frame_samples  = cfg_.frame_size;
    hdr.stream_id      = stream_id_;
    hdr.sample_seq_64  = sample_seq_64;
    hdr.capture_pts_ns = capture_pts_ns;
    cur_.pos     = serialize_chrono_header(hdr, cur_.pkt.bytes); /* tile count / length patched on close */
    cur_.n_tiles = 0u;
}

void MtPacketizer::close_container(std::vector<EncodedUdpPacket> &out) {
    if (cur_.n_tiles == 0u) return;
    cur_.pkt.bytes[3] = static_cast<uint8_t>(cur_.n_tiles);
    put_u16_le(cur_.pkt.bytes + 6u, static_cast<uint16_t>(cur_.pos - kChronoHeaderBytes));
    cur_.pkt.len     = static_cast<uint16_t>(cur_.pos);
    cur_.pkt.pkt_seq = 0u; /* the sender numbers datagrams in channel order */
    out.push_back(cur_.pkt);
    cur_.n_tiles = 0u;
}

bool MtPacketizer::packetize_superframe(const int32_t *pcm, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                        std::vector<EncodedUdpPacket> &out) {
    if (pcm == nullptr) return false;
    const uint32_t n = cfg_.num_channels, fs = cfg_.frame_size;
    constexpr size_t kMinBody = 24u; /* below this a container is closed rather than given a sliver */
    uint8_t scratch[4096];
    tile_idx_ = 0u;
    open_container(sample_seq_64, capture_pts_ns);
    uint32_t c = 0u;
    while (c < n) {
        const size_t room = max_bytes_ - cur_.pos;
        if (room < kMtDescBytes + kMinBody) {
            close_container(out);
            open_container(sample_seq_64, capture_pts_ns);
            continue;
        }
        const size_t body = room - kMtDescBytes;
        /* Largest span whose predicted size (+6 % margin) fits the room left */
        uint32_t k = 0u;
        uint64_t acc_q4 = 3u * 16u;
        while (k < 16u && c + k < n) {
            acc_q4 += est_[c + k];
            if (acc_q4 + ((acc_q4 * margin_q8_) >> 8) > body * 16u) break;
            ++k;
        }
        if (k == 0u) {
            if (cur_.n_tiles > 0u) { close_container(out); open_container(sample_seq_64, capture_pts_ns); continue; }
            k = 1u;
        }
        /* Keep M/S stereo pairs together inside a tile when the span starts on a pair */
        if (k > 1u && (k & 1u) != 0u && (c & 1u) == 0u && c + k < n) --k;
        for (;;) {
            size_t len = 0u;
            const int32_t *src = pcm + (static_cast<size_t>(ch0_) + c) * fs;
            if (ulac_encode_tile_slice_ex(&cfg_, src, static_cast<uint8_t>(k), ULAC_TILE_EXT_CONST_CH, scratch, sizeof(scratch), &len) != ULAC_OK) return false;
            if (len <= body && len <= 0x0FFFu) {
                uint8_t *d = cur_.pkt.bytes + cur_.pos;
                d[0] = tile_idx_++;
                d[1] = static_cast<uint8_t>(ch0_ + c);
                d[2] = static_cast<uint8_t>(((k - 1u) << 4) | ((len >> 8) & 0x0Fu));
                d[3] = static_cast<uint8_t>(len & 0xFFu);
                std::memcpy(d + kMtDescBytes, scratch, len);
                cur_.pos += kMtDescBytes + len;
                ++cur_.n_tiles;
                ++tiles_;
                const uint16_t per = static_cast<uint16_t>(std::min<size_t>(0xFFFFu, (len * 16u + k - 1u) / k));
                for (uint32_t i = 0u; i < k; ++i) est_[c + i] = per;
                c += k;
                if (cur_.n_tiles == kMtMaxTiles) { close_container(out); open_container(sample_seq_64, capture_pts_ns); }
                break;
            }
            ++reencodes_;
            const uint16_t per = static_cast<uint16_t>(std::min<size_t>(0xFFFFu, (len * 16u + k - 1u) / k));
            for (uint32_t i = 0u; i < k; ++i) est_[c + i] = per;
            if (k > 1u) {
                const uint32_t fit = static_cast<uint32_t>((static_cast<uint64_t>(k) * body * 15u) / (static_cast<uint64_t>(len) * 16u));
                k = std::max<uint32_t>(1u, std::min<uint32_t>(k - 1u, fit));
                continue;
            }
            if (cur_.n_tiles == 0u) return false; /* one channel larger than an empty datagram */
            close_container(out);
            open_container(sample_seq_64, capture_pts_ns);
            break; /* re-plan in the fresh container */
        }
    }
    close_container(out);
    return true;
}

void ChronoPacketizer::set_max_packet_bytes(size_t bytes) {
    max_packet_ = (bytes < 256u) ? 256u : (bytes > kChronoWifiUdpBytes ? kChronoWifiUdpBytes : bytes);
}

void ChronoPacketizer::set_profile(uint8_t profile, bool enable_ghost, uint8_t ghost_delay_frames) {
    cfg_.qmode   = ULAC_QMODE_PROFILE;
    cfg_.profile = profile;
    if (enable_ghost && !enable_ghost_) {
        /* Ring content predates the switch: never attach it to a wrong frame */
        for (uint32_t i = 0u; i < kGhostRingSize; ++i) ghost_ring_[i].valid = false;
    }
    enable_ghost_ = enable_ghost;
    ghost_delay_  = (ghost_delay_frames < 1u) ? uint8_t{ 1u } :
                    (ghost_delay_frames > kMaxGhostDelay ? static_cast<uint8_t>(kMaxGhostDelay) : ghost_delay_frames);
}

bool ChronoPacketizer::emit_tile_recursive(
    const int32_t                 *pcm_planar,
    uint8_t                        ch_offset,
    uint8_t                        ch_count,
    uint8_t                       &tile_id,
    uint64_t                       sample_seq_64,
    uint64_t                       capture_pts_ns,
    const ChronoAnchor            *anchor,
    const GhostFrameCache         *ghost_src,
    std::vector<EncodedUdpPacket> &out_packets
) {
    uint8_t primary_buf[4096];
    size_t  primary_len = 0u;

    const int32_t *tile_pcm = pcm_planar + static_cast<size_t>(ch_offset) * cfg_.frame_size;
    if (ulac_encode_tile_slice(&cfg_, tile_pcm, ch_count, primary_buf, sizeof(primary_buf), &primary_len) != ULAC_OK) {
        return false;
    }

    const size_t base_hdr = kChronoHeaderBytes + ((anchor != nullptr) ? kChronoAnchorBytes : 0u);

    /* Find matching Ghost block (same ch_offset and ch_count) if available */
    const GhostTileCache *matched_ghost = nullptr;
    if (enable_ghost_ && ghost_src != nullptr && ghost_src->valid) {
        for (uint32_t i = 0u; i < ghost_src->num_tiles; ++i) {
            if (ghost_src->tiles[i].ch_offset == ch_offset &&
                ghost_src->tiles[i].ch_count == ch_count) {
                matched_ghost = &ghost_src->tiles[i];
                break;
            }
        }
    }

    const size_t ghost_overhead = (matched_ghost != nullptr) ? (kGhostHeaderBytes + matched_ghost->len) : 0u;

    /* Auto sub-tiling if packet exceeds 1200 B MTU */
    if (base_hdr + primary_len + ghost_overhead > max_packet_) {
        if (ch_count > 1u) {
            const uint8_t left_cnt  = static_cast<uint8_t>(ch_count / 2u);
            const uint8_t right_cnt = static_cast<uint8_t>(ch_count - left_cnt);
            return emit_tile_recursive(pcm_planar, ch_offset, left_cnt, tile_id, sample_seq_64,
                                       capture_pts_ns, anchor, ghost_src, out_packets) &&
                   emit_tile_recursive(pcm_planar, static_cast<uint8_t>(ch_offset + left_cnt), right_cnt,
                                       tile_id, sample_seq_64, capture_pts_ns, anchor, ghost_src, out_packets);
        }
        /* Single channel still exceeds MTU with ghost: drop ghost attachment first */
        matched_ghost = nullptr;
        if (base_hdr + primary_len > kChronoWifiUdpBytes) {
            return false;
        }
    }

    EncodedUdpPacket pkt{};
    ChronoHeader hdr{};
    hdr.magic         = kChronoMagic;
    hdr.version_flags = static_cast<uint8_t>(
        ((cfg_.bit_depth == 24u) ? kFlagBitDepth24 : 0u) |
        ((anchor != nullptr) ? kFlagHasAnchor : 0u) |
        ((matched_ghost != nullptr) ? kFlagHasGhost : 0u)
    );
    hdr.tile_id        = tile_id++;
    hdr.tile_ch_offset = ch_offset;
    hdr.tile_ch_count  = ch_count;
    hdr.frame_samples  = cfg_.frame_size;
    hdr.stream_id      = stream_id_;
    hdr.pkt_seq        = next_pkt_seq_++;
    hdr.sample_seq_64  = sample_seq_64;
    hdr.capture_pts_ns = capture_pts_ns;

    const size_t total_payload = primary_len + ((matched_ghost != nullptr) ? (kGhostHeaderBytes + matched_ghost->len) : 0u);
    hdr.payload_len = static_cast<uint16_t>(total_payload);

    size_t pos = serialize_chrono_header(hdr, pkt.bytes);
    if (anchor != nullptr) {
        pos += serialize_chrono_anchor(*anchor, pkt.bytes + pos);
    }
    if (matched_ghost != nullptr) {
        put_u16_le(pkt.bytes + pos, matched_ghost->len);
        pkt.bytes[pos + 2u] = ghost_delay_;
        pkt.bytes[pos + 3u] = matched_ghost->ch_count;
        pos += kGhostHeaderBytes;
    }
    std::memcpy(pkt.bytes + pos, primary_buf, primary_len);
    pos += primary_len;
    if (matched_ghost != nullptr) {
        std::memcpy(pkt.bytes + pos, matched_ghost->data, matched_ghost->len);
        pos += matched_ghost->len;
    }

    pkt.pkt_seq = hdr.pkt_seq;
    pkt.len     = static_cast<uint16_t>(pos);
    out_packets.push_back(pkt);
    return true;
}

bool ChronoPacketizer::packetize_superframe(
    const int32_t                 *pcm_planar,
    uint64_t                       sample_seq_64,
    uint64_t                       capture_pts_ns,
    const ChronoAnchor            *anchor,
    std::vector<EncodedUdpPacket> &out_packets
) {
    if (pcm_planar == nullptr) return false;

    const GhostFrameCache *ghost_src = nullptr;
    if (enable_ghost_ && frame_counter_ >= ghost_delay_) {
        const uint32_t prev_slot = (frame_counter_ - ghost_delay_) % kGhostRingSize;
        if (ghost_ring_[prev_slot].valid) {
            ghost_src = &ghost_ring_[prev_slot];
        }
    }

    /* Emit primary packets (with Ghost from frame T - D if available) */
    uint8_t tile_id = 0u;
    const uint16_t num_ch  = cfg_.num_channels;
    const uint8_t  tile_sz = cfg_.tile_size;
    for (uint16_t ch = 0u; ch < num_ch; ch = static_cast<uint16_t>(ch + tile_sz)) {
        const uint8_t cnt = (ch + tile_sz <= num_ch)
                                ? tile_sz
                                : static_cast<uint8_t>(num_ch - ch);
        if (!emit_tile_recursive(pcm_planar, static_cast<uint8_t>(ch), cnt, tile_id,
                                 sample_seq_64, capture_pts_ns, anchor, ghost_src, out_packets)) {
            return false;
        }
    }

    /* Cache current frame's L3 Ghost blocks matching the emitted tile spans */
    if (enable_ghost_) {
        const uint32_t cur_slot = frame_counter_ % kGhostRingSize;
        GhostFrameCache &gc = ghost_ring_[cur_slot];
        gc.valid         = true;
        gc.sample_seq_64 = sample_seq_64;
        gc.num_tiles     = 0u;

        /* Cache at both nominal tile_sz and sub-tile spans matching emitted packets */
        for (uint16_t ch = 0u; ch < num_ch && gc.num_tiles < 32u; ch = static_cast<uint16_t>(ch + tile_sz)) {
            const uint8_t cnt = (ch + tile_sz <= num_ch)
                                    ? tile_sz
                                    : static_cast<uint8_t>(num_ch - ch);
            GhostTileCache &tc = gc.tiles[gc.num_tiles];
            size_t glen = 0u;
            const int32_t *tile_pcm = pcm_planar + static_cast<size_t>(ch) * cfg_.frame_size;
            if (ulac_encode_tile_slice(&ghost_cfg_, tile_pcm, cnt, tc.data, sizeof(tc.data), &glen) == ULAC_OK) {
                tc.ch_offset = static_cast<uint8_t>(ch);
                tc.ch_count  = cnt;
                tc.len       = static_cast<uint16_t>(glen);
                ++gc.num_tiles;
            }
        }
    }

    ++frame_counter_;
    return true;
}

} /* namespace ulac::transport */
