#ifndef ULAC_TRANSPORT_FEC_HPP
#define ULAC_TRANSPORT_FEC_HPP

#include "ulac_packet.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ulac::transport {

inline constexpr uint32_t kFecMaxWindow      = 32u;
inline constexpr uint32_t kFecMaxLanes       = 8u;
inline constexpr size_t   kFecRepairHdrBytes = 8u;
inline constexpr size_t   kFecMaxSymBytes    = kChronoMaxUdpBytes - kChronoHeaderBytes - kFecRepairHdrBytes;
/*
 * v1.7.2 dynamic symbol stride: FEC buffers are pre-allocated once per encoder / decoder with a row stride of
 * align64(mtu_payload + 48) bytes (1472 -> 1536, 8900 -> 8960, 9000 -> 9088) instead of fixed kFecMaxSymBytes
 * arrays, so jumbo frames cost RAM only when configured. The default stride serves the 1472 B standard datagram.
 */
inline constexpr size_t   fec_sym_stride_for(size_t mtu_payload) { return (mtu_payload + 48u + 63u) & ~static_cast<size_t>(63u); }
inline constexpr size_t   kFecStdSymStride   = fec_sym_stride_for(kChronoStdUdpBytes);
/* Largest media packet a repair packet can carry: anything bigger would go out unprotected */
inline constexpr size_t   kFecMaxMediaBytes  = kFecMaxSymBytes - 2u;
/* Same for the 1200 B Wi-Fi ceiling (v1.x default: 1158 B) */
inline constexpr size_t   kFecWifiMaxMediaBytes = kChronoWifiUdpBytes - kChronoHeaderBytes - kFecRepairHdrBytes - 2u;
/* Media ceiling so that a repair packet still fits `mtu_payload` */
inline constexpr size_t   fec_media_bytes_for(size_t mtu_payload) { return mtu_payload - kChronoHeaderBytes - kFecRepairHdrBytes - 2u; }

/* XOR-only parity rows are marked by this row_id (Cauchy rows use 0..127) */
inline constexpr uint8_t  kFecXorRowId       = 0xFFu;
inline constexpr uint32_t kXorLanes          = 4u;
inline constexpr uint32_t kXorBlock          = 16u; /* media packets per parity row per lane: +6.25 % */

/* GF(2^8) polynomial 0x11D primitives (0 FP instructions) */
uint8_t gf256_mul(uint8_t a, uint8_t b);
uint8_t gf256_inv(uint8_t a);
uint8_t gf256_cauchy_coef(uint8_t row_id, uint8_t col_idx);

/*
 * Vectorized dst[i] ^= gf256_mul(src[i], coef) for i in [0..len-1]:
 *   - ARM64 NEON vqtbl1q_u8
 *   - x86_64 SSSE3/AVX2 pshufb
 *   - Pure integer scalar fallback
 */
void gf256_mul_add_region(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len);
void gf256_mul_add_region_scalar(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len);
/* dst = coef * src (coef 1: copy) */
void gf256_mul_set_region(uint8_t *dst, const uint8_t *src, uint8_t coef, size_t len);

/*
 * Causal Sliding-Window Cauchy EW-RLC Encoder (W <= 32).
 * Media packets are sent with 0 latency; repair packets carry a Cauchy linear
 * combination over the current sliding window with embedded payload_len protection.
 * With lanes > 1 it serves ONE lane of an interleave: only packets whose pkt_seq % lanes matches.
 */
class EwRlcEncoder {
public:
    explicit EwRlcEncoder(uint32_t window_size = 12u, size_t sym_stride = kFecStdSymStride);

    void reset();
    void set_window_size(uint32_t w);
    void set_lane(uint32_t lanes, uint32_t lane); /* resets; (1, 0) = the classic single window */

    /* Feeds a transmitted media packet into the causal sliding window */
    void push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len);

    /*
     * Generates a Cauchy repair packet covering the current window.
     * Returns false if window is empty or symbol exceeds MTU.
     */
    bool generate_repair_packet(
        uint32_t          stream_id,
        uint64_t          sample_seq_64,
        uint64_t          capture_pts_ns,
        uint16_t          frame_samples,
        EncodedUdpPacket &out_repair
    );

private:
    struct WinEntry {
        bool     valid;
        uint32_t pkt_seq;
        uint16_t pkt_len;
    };
    uint8_t *sym(uint32_t i) { return pool_.data() + static_cast<size_t>(i) * stride_; } /* [len_lo, len_hi, pkt_bytes...] */

    size_t   stride_;
    std::vector<uint8_t> pool_;     /* kFecMaxWindow rows + one repair accumulator row */
    uint32_t window_size_;
    uint32_t lanes_;
    uint32_t lane_;
    uint32_t head_;
    uint32_t count_;
    uint8_t  next_row_id_;
    uint32_t repair_seq_;
    WinEntry ring_[kFecMaxWindow];
};

/*
 * K interleaved EW-RLC lanes: a packet belongs to lane pkt_seq % K and repair packets rotate over the
 * lanes, so a burst of B packets costs a lane only ceil(B / K) erasures. K = 1 is the classic code.
 */
class EwRlcLaneEncoder {
public:
    EwRlcLaneEncoder(uint32_t lanes, uint32_t window_size, size_t sym_stride = kFecStdSymStride);

    void push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len);

    /* Next repair packet in lane rotation */
    bool generate_repair_packet(uint32_t stream_id, uint64_t sample_seq_64, uint64_t capture_pts_ns,
                                uint16_t frame_samples, EncodedUdpPacket &out_repair);

    uint32_t lanes() const { return static_cast<uint32_t>(enc_.size()); }

private:
    std::vector<EwRlcEncoder> enc_;
    uint32_t                  next_lane_;
};

/*
 * v1.7 XOR-Only Parity fast path (--fec-pct 6): K = 4 interleaved lanes, one parity row per M = 16 media
 * packets of a lane (pkt_seq % 4). Pure XOR (NEON / AVX2), no GF tables, no Gauss-Jordan. Any run of
 * up to 4 consecutive lost datagrams costs each lane at most one packet per block and is rebuilt
 * bit-exactly. Wire format = an EW-RLC repair row with row_id kFecXorRowId and all coefficients 1.
 */
class XorParityEncoder {
public:
    explicit XorParityEncoder(size_t sym_stride = kFecStdSymStride);
    void reset();
    /* Accumulates a sent media packet; returns true when its lane's block is complete (repair ready) */
    bool push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len);
    /* Emits the parity row of the lane that just completed (or, flush = true, any partial lane) */
    bool pop_repair_packet(uint32_t stream_id, uint64_t sample_seq_64, uint64_t capture_pts_ns, uint16_t frame_samples,
                           EncodedUdpPacket &out_repair, bool flush = false);

private:
    struct Lane {
        uint32_t base_seq;
        uint32_t count;
        uint16_t max_sym;
    };
    uint8_t *acc(uint32_t lane) { return pool_.data() + static_cast<size_t>(lane) * stride_; }
    static constexpr uint32_t kRepairSeqBase = 0x80000000u;
    size_t   stride_;
    std::vector<uint8_t> pool_;
    Lane     lanes_[kXorLanes];
    uint32_t ready_mask_;
    uint32_t repairs_;
};

/*
 * v1.7.2 RAID-6 (34, 32) parity (--fec-pct 6): L = 4 interleaved lanes (pkt_seq % 4), per block of M = 32 media
 * packets of a lane two repair rows: P = plain XOR (row_id kFecXorRowId, SIMD XOR) and Q = one Cauchy GF(2^8) row
 * (row_id kRaid6RowId, coefficients distinct per column). Overhead 2 / 32 = 6.25 % as XOR 4 x 16, but any 2
 * erasures of a block (media and/or one of its rows) are rebuilt bit-exactly.
 * The rows are not sent next to the block's last media: P follows kRaid6DelayP and Q kRaid6DelayQ further media
 * datagrams. A run of 8 consecutive lost datagrams holds at most 2 media of a lane (8 media over 4 lanes), and a
 * run that holds a block's P holds none of its media (>= 8 media sent in between) nor its Q (>= 8 media after P):
 * every block loses <= 2 of its 34 symbols, always healable. (v1.7.1: 2 lanes, delays 4 / 8, runs of 4.)
 * Price: a lane block spans 4 x 32 = 128 media datagrams, so a loss early in a block is rebuilt up to
 * 128 + 16 media later (N=48: ~10.5 frames; N=96: ~5.4 frames).
 * Repair packets are numbered kRepairSeqBase + 0, 1, 2 ... so the receiver can count lost repair rows.
 */
inline constexpr uint32_t kRaid6Lanes  = 4u;
inline constexpr uint32_t kRaid6Block  = 32u;
inline constexpr uint8_t  kRaid6RowId  = 0u;
inline constexpr uint32_t kRaid6DelayP = 8u;
inline constexpr uint32_t kRaid6DelayQ = 16u;

/*
 * v1.8.0 RAID-6 geometry. Standard datagrams keep 4 lanes x 32 (P +8, Q +16). Jumbo datagrams carry a whole
 * N=48 superframe in ~2.6 datagrams, so a 4 x 32 block would span ~55 frames: above 2 x 1472 B the encoder uses
 * one lane of M = 16 media with P +2 / Q +4 (a block + its rows span 20 datagrams: N=48 ~7.7 frames, N=96 ~4.2),
 * overhead 2 / 16 = 12.5 % whatever --fec-pct asks (6.25 % would need M = 32: ~14 frames at N=48).
 * The decoder needs nothing: lanes, block size and columns travel in every repair header.
 */
struct Raid6Geometry {
    uint32_t lanes, block, delay_p, delay_q;
};
inline constexpr Raid6Geometry kRaid6StdGeometry{ kRaid6Lanes, kRaid6Block, kRaid6DelayP, kRaid6DelayQ };
inline constexpr Raid6Geometry kRaid6JumboGeometry{ 1u, 16u, 2u, 4u };
inline constexpr Raid6Geometry raid6_geometry_for(size_t mtu_payload) {
    return mtu_payload > 2u * kChronoStdUdpBytes ? kRaid6JumboGeometry : kRaid6StdGeometry;
}

/* v1.8.0 zero-copy repair row: header (Chrono 32 B + FEC 8 B) built here, symbol = pointer into the encoder */
struct FecRepairIov {
    uint8_t        hdr[kChronoHeaderBytes + kFecRepairHdrBytes];
    const uint8_t *sym;
    uint16_t       sym_len;
    uint32_t       pkt_seq;
};

class Raid6Encoder {
public:
    explicit Raid6Encoder(size_t sym_stride = kFecStdSymStride, Raid6Geometry g = kRaid6StdGeometry);
    void reset();
    const Raid6Geometry &geometry() const { return g_; }
    /* Accumulates a sent media packet (send order); true when at least one repair row is due now */
    bool push_media_packet(uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len);
    /*
     * v1.8.0 zero-copy form: the datagram is head[0..hlen) followed by body[0..blen) (v3: 38 B segment header +
     * a slice of the superframe buffer). P / Q are accumulated in place, straight from both spans: bytes below the
     * lane's longest symbol so far are XOR-ed (P) / multiply-added (Q), bytes above it are stored, so the 64 B
     * aligned accumulators are never cleared.
     */
    bool push_media_iov(uint32_t pkt_seq, const uint8_t *head, uint16_t hlen, const uint8_t *body, uint16_t blen);
    /* Pops the next due repair row; flush = close partial blocks and pop every pending row */
    bool pop_repair_packet(uint32_t stream_id, uint64_t sample_seq_64, uint64_t capture_pts_ns, uint16_t frame_samples,
                           EncodedUdpPacket &out_repair, bool flush = false);
    /* Same row without a copy: out.sym stays valid until that lane's next block closes (>= M media later) */
    bool pop_repair_iov(uint32_t stream_id, uint64_t sample_seq_64, uint64_t capture_pts_ns, uint16_t frame_samples,
                        FecRepairIov &out, bool flush = false);
    static constexpr uint32_t kRepairSeqBase = 0x80000000u;

private:
    struct Lane {
        uint32_t base_seq;
        uint32_t count;
        uint16_t max_sym;
        uint8_t  cur;          /* accumulator pair in use (0 / 1); the other one holds the closed block */
    };
    struct Pending {           /* one closed block of a lane waiting for its rows to be due */
        bool     p_left, q_left;
        uint32_t base_seq, count;
        uint16_t max_sym;
        uint64_t due_p, due_q;
    };
    /* pool rows: [pair 0: P][pair 0: Q][pair 1: P][pair 1: Q] per lane */
    uint8_t *row(uint32_t li, uint32_t pair, bool q) { return base_ + static_cast<size_t>(4u * li + 2u * pair + (q ? 1u : 0u)) * stride_; }
    void accumulate(uint32_t li, uint32_t pkt_seq, const uint8_t *head, uint16_t hlen, const uint8_t *body, uint16_t blen);
    bool any_due() const;
    void close_block(uint32_t li);
    bool next_due(bool flush, uint32_t &li, bool &is_p);
    size_t   emit_header(uint32_t li, bool is_p, uint32_t stream_id, uint64_t sseq, uint64_t pts, uint16_t fs, uint8_t *out);
    Raid6Geometry g_;
    size_t   stride_;
    std::vector<uint8_t> pool_;
    uint8_t *base_;
    Lane     lanes_[kRaid6Lanes];
    Pending  pend_[kRaid6Lanes];
    uint64_t media_ctr_;
    uint32_t repairs_;
};

/*
 * Causal EW-RLC Decoder with:
 *   - Multipath (stream_id, pkt_seq) deduplication
 *   - On-the-fly incremental Gauss-Jordan elimination over GF(2^8)
 */
class EwRlcDecoder {
public:
    explicit EwRlcDecoder(uint32_t known_cache = 512u, size_t sym_stride = kFecStdSymStride);
    EwRlcDecoder(const EwRlcDecoder &) = delete;            /* rows point into the owned pools */
    EwRlcDecoder &operator=(const EwRlcDecoder &) = delete;
    size_t sym_stride() const { return stride_; }
    void reset();

    /*
     * Feeds any incoming packet (media or FEC repair).
     * - Duplicate media packets are ignored (returns false, out_delivered empty).
     * - New media packets are delivered immediately and may trigger FEC recoveries.
     * - Repair packets may immediately recover 1 or more missing media packets.
     */
    void push_packet(
        const uint8_t                 *pkt_bytes,
        uint16_t                       pkt_len,
        std::vector<EncodedUdpPacket> &out_delivered,
        uint32_t                      *out_fec_recovered_count = nullptr
    );

private:
    static constexpr uint32_t kMaxEquations   = 64u;

    struct KnownPkt {
        bool     valid;
        uint32_t stream_id;
        uint32_t pkt_seq;
        uint16_t pkt_len;
        uint8_t *sym;      /* row of known_pool_: [len_lo, len_hi, pkt_bytes...] */
    };

    struct Equation {
        bool     active;
        uint32_t stream_id;
        uint32_t base_seq;
        uint8_t  stride;    /* lanes of the interleave */
        uint8_t  win_count;
        bool     xor_only;  /* parity row: never enters Gauss-Jordan */
        uint16_t sym_bytes;
        uint8_t  coeffs[kFecMaxWindow];
        uint8_t *rhs;      /* row of eq_pool_ */
    };

    const KnownPkt *find_known(uint32_t stream_id, uint32_t pkt_seq) const;
    void            store_known(uint32_t stream_id, uint32_t pkt_seq, const uint8_t *pkt_bytes, uint16_t pkt_len);
    void            substitute_known_into_eq(Equation &eq);
    /* Solves one lane: the equations sharing stream, stride and base_seq % stride with `key` */
    void            solve_equations(const Equation &key, std::vector<EncodedUdpPacket> &out_delivered, uint32_t &recovered_cnt);
    static bool     same_lane(const Equation &a, uint32_t stream_id, uint8_t stride, uint32_t lane) {
        return a.stream_id == stream_id && a.stride == stride && a.base_seq % stride == lane;
    }

    size_t                stride_;
    uint32_t              known_size_; /* power of two: pkt_seq % size stays continuous across the 2^32 wrap */
    std::vector<KnownPkt> known_;
    std::vector<Equation> eqs_;
    std::vector<uint8_t>  known_pool_; /* known_size_ rows */
    std::vector<uint8_t>  eq_pool_;    /* kMaxEquations rows */
    std::vector<uint8_t>  gj_pool_;    /* Gauss-Jordan scratch: kMaxEquations rows + 1 swap row */
};

} /* namespace ulac::transport */

#endif /* ULAC_TRANSPORT_FEC_HPP */
