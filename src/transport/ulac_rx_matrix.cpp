#include "ulac_rx_matrix.hpp"

#include <algorithm>
#include <cstring>

namespace ulac::transport {

ChronoRxMatrix::ChronoRxMatrix()
    : num_channels_(0u),
      frame_size_(48u),
      bit_depth_(24u),
      enable_fec_(true),
      enable_ghost_(true),
      enable_plc_(true),
      fec_dec_(std::make_unique<EwRlcDecoder>()),
      num_slots_(0u),
      pop_floor_(0u),
      stats_{} {}

void ChronoRxMatrix::configure(
    uint16_t num_channels,
    uint16_t frame_size,
    uint8_t  bit_depth,
    bool     enable_fec,
    bool     enable_ghost,
    bool     enable_plc,
    uint32_t num_slots,
    uint32_t fec_known,
    size_t   fec_sym_stride,
    uint32_t sample_rate_hz
) {
    num_channels_   = num_channels;
    frame_size_     = frame_size;
    bit_depth_      = bit_depth;
    sample_rate_hz_ = (sample_rate_hz > 0u) ? sample_rate_hz : 48000u;
    enable_fec_     = enable_fec;
    enable_ghost_   = enable_ghost;
    enable_plc_     = enable_plc;

    num_slots_ = num_slots < 2u ? 2u : num_slots;
    /* Frame stride rounded to a cache line so every slot starts 64-byte aligned */
    const size_t frame_samples = (static_cast<size_t>(num_channels_) * frame_size_ + 15u) & ~static_cast<size_t>(15u);
    const size_t per_slot = frame_samples * (enable_ghost_ ? 2u : 1u);
    arena_.assign(per_slot * num_slots_ + 16u, 0);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(arena_.data());
    int32_t *base = arena_.data() + ((64u - (base_addr & 63u)) & 63u) / sizeof(int32_t);
    slots_.assign(num_slots_, FrameSlot{});
    for (uint32_t i = 0u; i < num_slots_; ++i) {
        slots_[i].primary_pcm = base + per_slot * i;
        slots_[i].ghost_pcm   = enable_ghost_ ? slots_[i].primary_pcm + frame_samples : nullptr;
    }
    /* v1.9.0: Pre-allocate Container v3 superframe reassembly arena & worker scratch upfront (0 RT heap allocs!) */
    const uint32_t T = (num_channels_ + kSfTileChannels - 1u) / kSfTileChannels;
    sf_cap_ = 2u * T + static_cast<size_t>(T) * (static_cast<size_t>(kSfTileChannels) * frame_size_ * 3u + 64u);
    sf_arena_.assign(sf_cap_ * num_slots_, 0u);
    sf_off_.assign(static_cast<size_t>(kSfMaxSegments) * num_slots_, 0u);
    sf_len_.assign(static_cast<size_t>(kSfMaxSegments) * num_slots_, 0u);
    pend_pcm_.assign(static_cast<size_t>(kPendMax) * kSfTileChannels * frame_size_, 0);

    fec_dec_ = std::make_unique<EwRlcDecoder>(fec_known, fec_sym_stride);
    delivered_.clear();
    delivered_.reserve(128u);

    plc_.configure(num_channels_, frame_size_, bit_depth_);
    reset();
}

void ChronoRxMatrix::reset() {
    n_pend_ = 0u;
    fec_dec_->reset();
    plc_.reset();
    stats_ = RxMatrixStats{};
    pop_floor_ = 0u;
    for (uint32_t i = 0u; i < num_slots_; ++i) {
        slots_[i].valid         = false;
        slots_[i].sample_seq_64 = 0u;
        slots_[i].primary_cnt   = 0u;
        slots_[i].sf_init       = false;
        std::memset(slots_[i].primary_mask, 0, sizeof(slots_[i].primary_mask));
        std::memset(slots_[i].fec_mask,     0, sizeof(slots_[i].fec_mask));
        std::memset(slots_[i].ghost_mask,   0, sizeof(slots_[i].ghost_mask));
    }
}

ChronoRxMatrix::FrameSlot *ChronoRxMatrix::find_slot(uint64_t sample_seq_64) {
    const uint32_t idx = static_cast<uint32_t>((sample_seq_64 / frame_size_) % num_slots_);
    if (slots_[idx].valid && slots_[idx].sample_seq_64 == sample_seq_64) {
        return &slots_[idx];
    }
    return nullptr;
}

ChronoRxMatrix::FrameSlot *ChronoRxMatrix::get_or_alloc_slot(uint64_t sample_seq_64) {
    const uint32_t idx = static_cast<uint32_t>((sample_seq_64 / frame_size_) % num_slots_);
    FrameSlot &s = slots_[idx];
    /*
     * A late tile (Dual-Path duplicate, Wi-Fi reorder) must never resurrect a popped frame
     * nor clobber the slot of a newer pending frame. Anything older than kStaleWindow is
     * treated as a stream restart rather than as a late tile.
     */
    /* Signed modular distances: correct for any 64-bit start value, including a wrap of the counter */
    const int64_t stale_window = static_cast<int64_t>(sample_rate_hz_);
    const int64_t behind_floor = static_cast<int64_t>(pop_floor_ - sample_seq_64);
    if (behind_floor > 0 && behind_floor <= stale_window) return nullptr;
    const int64_t behind_slot = static_cast<int64_t>(s.sample_seq_64 - sample_seq_64);
    if (s.valid && behind_slot > 0 && behind_slot <= stale_window) return nullptr;
    if (!s.valid || s.sample_seq_64 != sample_seq_64) {
        if (n_pend_ > 0u) flush_pending(); /* queued tiles may still point into this slot */
        s.valid         = true;
        s.sample_seq_64 = sample_seq_64;
        s.primary_cnt   = 0u;
        s.sf_init       = false;
        std::memset(s.primary_mask, 0, sizeof(s.primary_mask));
        std::memset(s.fec_mask,     0, sizeof(s.fec_mask));
        std::memset(s.ghost_mask,   0, sizeof(s.ghost_mask));
    }
    return &s;
}

void ChronoRxMatrix::ingest_media_packet(const uint8_t *pkt_bytes, uint16_t pkt_len, bool from_fec) {
    ParsedChronoPacket parsed{};
    if (!parse_chrono_packet(pkt_bytes, pkt_len, parsed)) {
        return;
    }
    if ((parsed.hdr.version_flags & kFlagIsFec) != 0u) {
        return;
    }
    if (parsed.hdr.frame_samples != frame_size_) {
        return;
    }

    FrameSlot *slot = get_or_alloc_slot(parsed.hdr.sample_seq_64);
    if (slot == nullptr) {
        ++stats_.stale_tiles_dropped;
        return;
    }
    if (chrono_proto(parsed.hdr) == kChronoProtoVerSf) {
        SfSegment sg{};
        if (parse_sf_segment(parsed, sg)) ingest_sf_segment(slot, sg, from_fec);
        return;
    }
    if (chrono_proto(parsed.hdr) == kChronoProtoVerMt) {
        /* v1.7 container: every tile decodes on its own */
        MtTileRef tiles[kMtMaxTiles];
        const uint32_t nt = parse_mt_container(parsed, tiles);
        for (uint32_t i = 0u; i < nt; ++i) {
            if (static_cast<uint32_t>(tiles[i].ch_offset) + tiles[i].ch_count > num_channels_) continue;
            place_tile(slot, tiles[i].data, tiles[i].len, tiles[i].ch_offset, tiles[i].ch_count, from_fec);
        }
        return;
    }

    const uint8_t ch_off = parsed.hdr.tile_ch_offset;
    const uint8_t ch_cnt = parsed.hdr.tile_ch_count;
    if (static_cast<uint32_t>(ch_off) + ch_cnt > num_channels_) {
        return;
    }

    /* 1. Decode Primary tile directly into exact [sample_seq_64][ch_off..ch_off+ch_cnt-1] */
    place_tile(slot, parsed.primary_ptr, parsed.primary_len, ch_off, ch_cnt, from_fec);
    int32_t tile_pcm[16 * 192];

    /* 2. Decode Ghost L3 block into earlier slot (sample_seq_64 - D * frame_size) */
    if (enable_ghost_ && parsed.has_ghost && parsed.ghost_len > 0u) {
        const uint64_t delay_samples = static_cast<uint64_t>(parsed.ghost_delay_frames) * frame_size_;
        if (parsed.hdr.sample_seq_64 >= delay_samples &&
            static_cast<uint32_t>(ch_off) + parsed.ghost_ch_count <= num_channels_) {
            const uint64_t ghost_seq = parsed.hdr.sample_seq_64 - delay_samples;
            FrameSlot *gslot = get_or_alloc_slot(ghost_seq);

            if (gslot != nullptr &&
                ulac_decode_tile_slice(parsed.ghost_ptr, parsed.ghost_len, parsed.ghost_ch_count,
                                       frame_size_, bit_depth_, tile_pcm) == ULAC_OK) {
                for (uint8_t c = 0u; c < parsed.ghost_ch_count; ++c) {
                    const uint16_t gc  = static_cast<uint16_t>(ch_off + c);
                    const uint8_t  bit = static_cast<uint8_t>(1u << (gc & 7u));
                    if ((gslot->ghost_mask[gc >> 3] & bit) == 0u) {
                        std::memcpy(
                            gslot->ghost_pcm + static_cast<size_t>(gc) * frame_size_,
                            tile_pcm + static_cast<size_t>(c) * frame_size_,
                            static_cast<size_t>(frame_size_) * sizeof(int32_t)
                        );
                        gslot->ghost_mask[gc >> 3] |= bit;
                    }
                }
            }
        }
    }
}

bool ChronoRxMatrix::sf_covered(const FrameSlot *slot, size_t si, uint32_t a, uint32_t b, bool *via_fec) const {
    /* segments are in byte order by index: one pass decides whether [a, b) was fully received */
    uint32_t pos = a;
    for (uint32_t k = 0u; k < slot->sf_count && pos < b; ++k) {
        if ((slot->sf_rx[k >> 6] & (1ULL << (k & 63u))) == 0u) continue;
        const uint32_t o = sf_off_[si * kSfMaxSegments + k];
        const uint32_t e = o + sf_len_[si * kSfMaxSegments + k];
        if (o <= pos && pos < e) {
            pos = e;
            if (via_fec != nullptr && (slot->sf_fec[k >> 6] & (1ULL << (k & 63u))) != 0u) *via_fec = true;
        }
    }
    return pos >= b;
}

void ChronoRxMatrix::ingest_sf_segment(FrameSlot *slot, const SfSegment &sg, bool from_fec) {
    /* Never allocate on the RT packet path: sf_arena_ is pre-allocated in configure() */
    if (sf_cap_ == 0u) return;
    if (sg.total > sf_cap_ || static_cast<uint32_t>(sg.tiles) * kSfTileChannels < num_channels_ ||
        (static_cast<uint32_t>(sg.tiles) - 1u) * kSfTileChannels >= num_channels_) return;
    const size_t si = static_cast<size_t>(slot - slots_.data());
    if (!slot->sf_init) {
        slot->sf_init = true;
        slot->sf_count = sg.count; slot->sf_tiles = sg.tiles; slot->sf_total = sg.total; slot->sf_tile_done = 0u;
        std::memset(slot->sf_rx, 0, sizeof(slot->sf_rx));
        std::memset(slot->sf_fec, 0, sizeof(slot->sf_fec));
    } else if (slot->sf_count != sg.count || slot->sf_tiles != sg.tiles || slot->sf_total != sg.total) {
        return; /* inconsistent with the segments already held */
    }
    const uint64_t bit = 1ULL << (sg.idx & 63u);
    if ((slot->sf_rx[sg.idx >> 6] & bit) != 0u) return; /* duplicate */
    uint8_t *base = sf_arena_.data() + si * sf_cap_;
    std::memcpy(base + sg.offset, sg.data, sg.len);
    slot->sf_rx[sg.idx >> 6] |= bit;
    if (from_fec) slot->sf_fec[sg.idx >> 6] |= bit;
    sf_off_[si * kSfMaxSegments + sg.idx] = sg.offset;
    sf_len_[si * kSfMaxSegments + sg.idx] = static_cast<uint16_t>(sg.len);

    const uint32_t T = slot->sf_tiles;
    if (!sf_covered(slot, si, 0u, 2u * T, nullptr)) return; /* tile table not here yet */
    uint32_t a = 2u * T;
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t len = static_cast<uint32_t>(base[2u * t]) | (static_cast<uint32_t>(base[2u * t + 1u]) << 8);
        const uint32_t b = a + len;
        if (b > slot->sf_total) return; /* corrupt table */
        if ((slot->sf_tile_done & (1u << t)) == 0u && len >= 3u) {
            bool via_fec = false;
            if (sf_covered(slot, si, a, b, &via_fec)) {
                slot->sf_tile_done = static_cast<uint8_t>(slot->sf_tile_done | (1u << t));
                if (pool_ != nullptr) {
                    if (n_pend_ == kPendMax) flush_pending();
                    pend_[n_pend_++] = PendTile{ static_cast<uint32_t>(si), t, a, len, via_fec || from_fec, false, false };
                } else {
                    const uint32_t c0  = t * kSfTileChannels;
                    const uint32_t cnt = std::min<uint32_t>(kSfTileChannels, num_channels_ - c0);
                    bool all_missing = true;
                    for (uint32_t c = c0; c < c0 + cnt && all_missing; ++c) all_missing = (slot->primary_mask[c >> 3] & (1u << (c & 7u))) == 0u;
                    int32_t *dst = slot->primary_pcm + static_cast<size_t>(c0) * frame_size_;
                    alignas(64) int32_t tmp[kSfTileChannels * 192];
                    if (ulac_decode_tile_slice(base + a, len, static_cast<uint8_t>(cnt), frame_size_, bit_depth_, all_missing ? dst : tmp) == ULAC_OK) {
                        commit_sf_tile(slot, t, tmp, all_missing, via_fec || from_fec);
                    }
                }
            }
        }
        a = b;
    }
    /* every tile of this superframe is queued: one parallel job for all of them */
    if (pool_ != nullptr && n_pend_ > 0u && slot->sf_tile_done == static_cast<uint8_t>((1u << T) - 1u)) flush_pending();
}

void ChronoRxMatrix::commit_sf_tile(FrameSlot *slot, uint32_t t, const int32_t *src, bool decoded_in_place, bool fec) {
    const uint32_t c0  = t * kSfTileChannels;
    const uint32_t cnt = std::min<uint32_t>(kSfTileChannels, num_channels_ - c0);
    for (uint32_t c = c0; c < c0 + cnt; ++c) {
        const uint8_t m = static_cast<uint8_t>(1u << (c & 7u));
        if ((slot->primary_mask[c >> 3] & m) != 0u) continue;
        if (!decoded_in_place) std::memcpy(slot->primary_pcm + static_cast<size_t>(c) * frame_size_, src + static_cast<size_t>(c - c0) * frame_size_,
                                           static_cast<size_t>(frame_size_) * sizeof(int32_t));
        slot->primary_mask[c >> 3] |= m;
        ++slot->primary_cnt;
        if (fec) slot->fec_mask[c >> 3] |= m;
    }
}

void ChronoRxMatrix::set_worker_pool(ulac::sync::WorkerPool *pool) {
    if (n_pend_ > 0u) flush_pending();
    pool_ = pool;
    const size_t need = static_cast<size_t>(kPendMax) * kSfTileChannels * frame_size_;
    if (pool_ != nullptr && pend_pcm_.size() < need) pend_pcm_.assign(need, 0);
}

void ChronoRxMatrix::decode_task(void *ctx, uint32_t task, uint32_t worker) {
    (void)worker;
    ChronoRxMatrix &m = *static_cast<ChronoRxMatrix *>(ctx);
    PendTile &p = m.pend_[task];
    FrameSlot *slot = &m.slots_[p.slot];
    const uint32_t c0  = p.tile * kSfTileChannels;
    const uint32_t cnt = std::min<uint32_t>(kSfTileChannels, m.num_channels_ - c0);
    /* masks are only read here: every mask write happens in the serial commit after the job */
    bool all_missing = true;
    for (uint32_t c = c0; c < c0 + cnt && all_missing; ++c) all_missing = (slot->primary_mask[c >> 3] & (1u << (c & 7u))) == 0u;
    int32_t *dst = all_missing ? slot->primary_pcm + static_cast<size_t>(c0) * m.frame_size_
                               : m.pend_pcm_.data() + static_cast<size_t>(task) * kSfTileChannels * m.frame_size_;
    const uint8_t *base = m.sf_arena_.data() + static_cast<size_t>(p.slot) * m.sf_cap_;
    p.in_place = all_missing;
    p.ok = ulac_decode_tile_slice(base + p.a, p.len, static_cast<uint8_t>(cnt), m.frame_size_, m.bit_depth_, dst) == ULAC_OK;
}

void ChronoRxMatrix::flush_pending() {
    if (n_pend_ == 0u) return;
    const uint32_t n = n_pend_;
    if (pool_ != nullptr) pool_->run(n, &ChronoRxMatrix::decode_task, this);
    else for (uint32_t i = 0u; i < n; ++i) decode_task(this, i, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
        const PendTile &p = pend_[i];
        if (p.ok) commit_sf_tile(&slots_[p.slot], p.tile, pend_pcm_.data() + static_cast<size_t>(i) * kSfTileChannels * frame_size_, p.in_place, p.fec);
    }
    n_pend_ = 0u;
}

void ChronoRxMatrix::place_tile(FrameSlot *slot, const uint8_t *data, size_t len, uint8_t ch_off, uint8_t ch_cnt, bool from_fec) {
    /* Already complete for this span (duplicate path / FEC re-delivery): skip the decode */
    bool need = false;
    for (uint8_t c = 0u; c < ch_cnt && !need; ++c) {
        const uint16_t gc = static_cast<uint16_t>(ch_off + c);
        need = (slot->primary_mask[gc >> 3] & static_cast<uint8_t>(1u << (gc & 7u))) == 0u;
    }
    if (!need) return;
    alignas(64) int32_t tile_pcm[16 * 192];
    if (ulac_decode_tile_slice(data, len, ch_cnt, frame_size_, bit_depth_, tile_pcm) != ULAC_OK) return;
    for (uint8_t c = 0u; c < ch_cnt; ++c) {
        const uint16_t gc  = static_cast<uint16_t>(ch_off + c);
        const uint8_t  bit = static_cast<uint8_t>(1u << (gc & 7u));
        /* Do not overwrite an already-received primary channel */
        if ((slot->primary_mask[gc >> 3] & bit) == 0u) {
            std::memcpy(slot->primary_pcm + static_cast<size_t>(gc) * frame_size_,
                        tile_pcm + static_cast<size_t>(c) * frame_size_,
                        static_cast<size_t>(frame_size_) * sizeof(int32_t));
            slot->primary_mask[gc >> 3] |= bit;
            ++slot->primary_cnt;
            if (from_fec) slot->fec_mask[gc >> 3] |= bit;
        }
    }
}

void ChronoRxMatrix::ingest_packet(const uint8_t *pkt_bytes, uint16_t pkt_len) {
    if (pkt_bytes == nullptr || pkt_len < kChronoHeaderBytes) return;
    ++stats_.packets_received;

    if (!enable_fec_) {
        ChronoHeader hdr{};
        if (!parse_chrono_header(pkt_bytes, pkt_len, hdr)) return;
        if ((hdr.version_flags & kFlagIsFec) != 0u) return;
        ingest_media_packet(pkt_bytes, pkt_len, false);
        return;
    }

    std::vector<EncodedUdpPacket> &delivered = delivered_;
    delivered.clear();
    uint32_t fec_rec = 0u;
    fec_dec_->push_packet(pkt_bytes, pkt_len, delivered, &fec_rec);
    stats_.packets_fec_recovered += fec_rec;

    /*
     * Note: if the incoming packet itself was a media packet, delivered[0] is the
     * direct media packet and any remaining items are FEC-recovered packets.
     * If incoming was an FEC repair packet, ALL items in delivered[] are FEC-recovered.
     */
    ChronoHeader hdr{};
    const bool incoming_is_fec = parse_chrono_header(pkt_bytes, pkt_len, hdr) &&
                                 ((hdr.version_flags & kFlagIsFec) != 0u);

    for (size_t i = 0u; i < delivered.size(); ++i) {
        const bool from_fec = incoming_is_fec || (i > 0u);
        ingest_media_packet(delivered[i].bytes, delivered[i].len, from_fec);
    }
}

void ChronoRxMatrix::pop_frame(uint64_t sample_seq_64, int32_t *pcm_out) {
    if (pcm_out == nullptr) return;
    if (n_pend_ > 0u) flush_pending();

    FrameSlot *slot = find_slot(sample_seq_64);
    uint8_t lost_mask[ULAC_ACTIVE_MASK_BYTES] = {};
    bool any_lost = false;

    for (uint16_t c = 0u; c < num_channels_; ++c) {
        int32_t *dst = pcm_out + static_cast<size_t>(c) * frame_size_;
        const uint8_t bit = static_cast<uint8_t>(1u << (c & 7u));

        const bool has_primary = (slot != nullptr) && ((slot->primary_mask[c >> 3] & bit) != 0u);
        const bool has_fec     = (slot != nullptr) && ((slot->fec_mask[c >> 3] & bit) != 0u);
        const bool has_ghost   = enable_ghost_ && (slot != nullptr) &&
                                 ((slot->ghost_mask[c >> 3] & bit) != 0u);

        if (has_primary) {
            std::memcpy(dst, slot->primary_pcm + static_cast<size_t>(c) * frame_size_,
                        static_cast<size_t>(frame_size_) * sizeof(int32_t));
            if (has_fec) ++stats_.ch_frames_fec;
            else         ++stats_.ch_frames_primary;
            if (enable_plc_) plc_.on_live_channel(c, dst);
        } else if (has_ghost) {
            std::memcpy(dst, slot->ghost_pcm + static_cast<size_t>(c) * frame_size_,
                        static_cast<size_t>(frame_size_) * sizeof(int32_t));
            ++stats_.ch_frames_ghost;
            if (enable_plc_) plc_.on_live_channel(c, dst);
        } else {
            if (enable_plc_) {
                lost_mask[c >> 3] |= bit;
                any_lost = true;
                ++stats_.ch_frames_plc;
            } else {
                std::memset(dst, 0, static_cast<size_t>(frame_size_) * sizeof(int32_t));
                ++stats_.ch_frames_raw_drop;
            }
        }
    }

    if (enable_plc_ && any_lost) {
        plc_.conceal_lost_channels(lost_mask, pcm_out);
    }

    if (slot != nullptr) {
        slot->valid = false;
    }
    pop_floor_ = sample_seq_64 + frame_size_;
}

bool ChronoRxMatrix::frame_complete(uint64_t sample_seq_64) {
    if (n_pend_ > 0u) flush_pending();
    const FrameSlot *slot = find_slot(sample_seq_64);
    return slot != nullptr && slot->primary_cnt >= num_channels_;
}

} /* namespace ulac::transport */
