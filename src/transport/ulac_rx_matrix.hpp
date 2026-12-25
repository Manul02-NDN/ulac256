#ifndef ULAC_TRANSPORT_RX_MATRIX_HPP
#define ULAC_TRANSPORT_RX_MATRIX_HPP

#include "ulac_fec.hpp"
#include "ulac_packet.hpp"
#include "ulac_plc.hpp"
#include "ulac_worker_pool.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace ulac::transport {

struct RxMatrixStats {
    uint64_t packets_received;
    uint64_t packets_fec_recovered;
    uint64_t ch_frames_primary;
    uint64_t ch_frames_fec;
    uint64_t ch_frames_ghost;
    uint64_t ch_frames_plc;
    uint64_t ch_frames_raw_drop;
    uint64_t stale_tiles_dropped; /* late tiles for already-popped / superseded frames */
};

/*
 * 2D Playout Sync Matrix [slot][channel] keyed by sample_seq_64:
 *   - Guarantees 0 samples inter-channel skew across all 256 channels even with
 *     out-of-order tile arrivals
 *   - Integrates: Multipath dedup -> GF(2^8) EW-RLC -> Ghost L3 -> Phase-Coherent PLC
 */
class ChronoRxMatrix {
public:
    static constexpr uint32_t kNumSlots = 48u; /* default; LOCKED Ethernet uses 16 */

    ChronoRxMatrix();

    /*
     * num_slots: superframes held at once (reorder depth + 1 is enough). fec_known: media packets the
     * FEC decoder remembers. PCM lives in one 64-byte aligned arena; Ghost PCM only when Ghost is on.
     */
    void configure(
        uint16_t num_channels,
        uint16_t frame_size,
        uint8_t  bit_depth,
        bool     enable_fec,
        bool     enable_ghost,
        bool     enable_plc,
        uint32_t num_slots = kNumSlots,
        uint32_t fec_known = 512u,
        size_t   fec_sym_stride = kFecStdSymStride, /* v1.7.2: fec_sym_stride_for(mtu_payload) for jumbo frames */
        uint32_t sample_rate_hz = 48000u            /* v1.9.0: exact 1.0 s stale-tile window at 48 / 96 kHz */
    );

    /* Bytes of PCM held by the slots (RAM audit) */
    size_t arena_bytes() const { return arena_.size() * sizeof(int32_t); }

    void reset();

    /* Ingests an incoming UDP packet (media or FEC repair) */
    void ingest_packet(const uint8_t *pkt_bytes, uint16_t pkt_len);

    /*
     * Pops the exact superframe at `sample_seq_64` into planar `pcm_out`.
     * Missing channels fall back in priority order: Primary/FEC -> Ghost -> PLC -> Silence.
     */
    void pop_frame(uint64_t sample_seq_64, int32_t *pcm_out);

    const RxMatrixStats &stats() const { return stats_; }

    /* True when every channel of `sample_seq_64` is present bit-exactly (primary or FEC). */
    bool frame_complete(uint64_t sample_seq_64);

    /*
     * v1.7.2 --rx-threads 2..4: v3 tiles whose bytes are complete are queued instead of decoded on arrival and
     * decoded together on `pool` when their superframe has every tile queued (one Eco burst = 8 tiles in one
     * job), when a slot is recycled, or before pop_frame() / frame_complete(). nullptr = decode on arrival.
     * Same decoder, same output: bit-identical for any thread count.
     */
    void set_worker_pool(ulac::sync::WorkerPool *pool);
    void flush_pending();

private:
    struct FrameSlot {
        bool                 valid;
        uint64_t             sample_seq_64;
        uint8_t              primary_mask[ULAC_ACTIVE_MASK_BYTES];
        uint8_t              fec_mask[ULAC_ACTIVE_MASK_BYTES];
        uint8_t              ghost_mask[ULAC_ACTIVE_MASK_BYTES];
        uint16_t             primary_cnt; /* channels present: frame_complete() in O(1) */
        /* v1.7.1 slice container (proto 3) reassembly */
        bool                 sf_init;
        uint8_t              sf_count, sf_tiles, sf_tile_done;
        uint32_t             sf_total;
        uint64_t             sf_rx[4], sf_fec[4];
        int32_t             *primary_pcm;
        int32_t             *ghost_pcm;
    };

    FrameSlot *get_or_alloc_slot(uint64_t sample_seq_64);
    FrameSlot *find_slot(uint64_t sample_seq_64);
    void       ingest_media_packet(const uint8_t *pkt_bytes, uint16_t pkt_len, bool from_fec);
    void       ingest_sf_segment(FrameSlot *slot, const SfSegment &sg, bool from_fec);
    bool       sf_covered(const FrameSlot *slot, size_t slot_idx, uint32_t a, uint32_t b, bool *via_fec) const;
    void       place_tile(FrameSlot *slot, const uint8_t *data, size_t len, uint8_t ch_off, uint8_t ch_cnt, bool from_fec);
    void       commit_sf_tile(FrameSlot *slot, uint32_t t, const int32_t *src, bool decoded_in_place, bool fec);
    static void decode_task(void *ctx, uint32_t task, uint32_t worker);

    struct PendTile {
        uint32_t slot, tile, a, len;
        bool     fec, in_place, ok;
    };
    static constexpr uint32_t kPendMax = 16u;
    ulac::sync::WorkerPool *pool_ = nullptr;
    PendTile                pend_[kPendMax];
    uint32_t                n_pend_ = 0u;
    std::vector<int32_t>    pend_pcm_; /* kPendMax x 32 ch x frame_size, allocated by set_worker_pool() */

    uint16_t        num_channels_;
    uint16_t        frame_size_;
    uint8_t         bit_depth_;
    uint32_t        sample_rate_hz_ = 48000u;
    bool            enable_fec_;
    bool            enable_ghost_;
    bool            enable_plc_;

    std::unique_ptr<EwRlcDecoder> fec_dec_;
    MultiChannelPlc plc_;
    uint32_t        num_slots_;
    std::vector<FrameSlot> slots_;
    std::vector<int32_t>   arena_;
    /* v1.7.1 slice container: superframe bytes + per-segment [offset, len) per slot, sized on first use */
    std::vector<uint8_t>   sf_arena_;
    std::vector<uint32_t>  sf_off_;
    std::vector<uint16_t>  sf_len_;
    size_t                 sf_cap_ = 0u;
public:
    size_t sf_arena_bytes() const { return sf_arena_.size() + sf_off_.size() * 4u + sf_len_.size() * 2u; }
private:
    std::vector<EncodedUdpPacket> delivered_; /* reused: no allocation per packet */
    uint64_t        pop_floor_; /* first sample_seq_64 not yet popped */
    RxMatrixStats   stats_;
};

} /* namespace ulac::transport */

#endif /* ULAC_TRANSPORT_RX_MATRIX_HPP */
