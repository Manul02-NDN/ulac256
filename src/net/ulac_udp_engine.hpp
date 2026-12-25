#ifndef ULAC_NET_UDP_ENGINE_HPP
#define ULAC_NET_UDP_ENGINE_HPP

#include "ulac_abr.hpp"
#include "ulac_avsync.hpp"
#include "ulac_packet.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ulac::net {

inline constexpr uint16_t kPtpMagic       = 0x5550u; /* 'U','P' LE */
inline constexpr size_t   kPtpBytes       = 40u;
inline constexpr uint16_t kKeepaliveMagic = 0x554Bu; /* 'U','K' LE (Anti-PSM Radio Pacer) */
inline constexpr size_t   kKeepaliveBytes = 8u;

struct PtpLitePacket {
    uint16_t magic;
    uint8_t  type; /* 1 = REQ, 2 = RESP */
    uint8_t  reserved;
    uint32_t seq;
    int64_t  t1_ns;
    int64_t  t2_ns;
    int64_t  t3_ns;
    int64_t  t4_ns;
};

size_t serialize_ptp_packet(const PtpLitePacket &p, uint8_t out[kPtpBytes]);
bool   parse_ptp_packet(const uint8_t *in, size_t in_size, PtpLitePacket &p);

/* High-resolution monotonic clock in nanoseconds (CLOCK_MONOTONIC / mach_absolute_time / QPC) */
int64_t monotonic_time_ns();

struct UdpEndpoint {
    std::string ip;
    uint16_t    port;
};

/* One datagram of a batched receive: no strings, no allocation */
struct RxDatagram {
    uint8_t *data;    /* points into the caller's storage */
    uint16_t len;
    uint32_t src_ip;  /* network byte order */
    uint16_t src_port;
    int64_t  rx_ns;
};

/* Pre-resolved IPv4 destination (resolve once, send many) */
struct UdpDest {
    uint32_t ip_be   = 0u;
    uint16_t port_be = 0u;
    bool     valid   = false;
};

/* v1.8.0 scatter-gather datagram: head[0..hlen) + body[0..blen) (v3: 38 B header + superframe slice) */
struct TxIov {
    const uint8_t *head;
    uint16_t       hlen;
    const uint8_t *body;
    uint16_t       blen;
};

/* v1.8.0: send error that means the local link / address is gone (ENETDOWN, ENETUNREACH, EHOSTUNREACH,
   EADDRNOTAVAIL and their WSA twins), not a momentarily full queue */
bool is_link_down_error(int err);
/* the bound source address is gone (EADDRNOTAVAIL / WSAEADDRNOTAVAIL): re-bind before the next probe */
bool is_addr_missing_error(int err);

struct UdpEngineConfig {
    uint16_t local_port;
    uint8_t  dscp;               /* 46 = EF (default), 48 = CS6 */
    int      socket_buf_bytes;   /* >= 2 MB default */
    uint32_t tile_pacing_us;     /* micro-pacing spread across multi-tile bursts */
    uint32_t pace_group;         /* alternative: groups of this many packets ... */
    uint32_t pace_gap_us;        /* ... this far apart (clock spin, no system sleep) */
    bool     enable_dual_path;   /* SMPTE 2022-7 style redundant second path */
    uint16_t secondary_local_port;
    std::string bind_ip;         /* "" = INADDR_ANY; else local IPv4 of the egress NIC (Path A) */
    std::string bind_ip_b;       /* same for Path B */
    bool        use_rio = false; /* Windows: Registered I/O receive on Path A (falls back to the burst loop) */
    uint32_t    rio_slot_bytes = 1536u; /* RIO receive slot (>= largest datagram + 64; jumbo 9000 -> 9088) */
};

/*
 * Cross-platform non-blocking UDP engine (POSIX + Winsock2, 0 external deps):
 *   - DSCP EF(46) / CS6(48) QoS marking
 *   - >= 2 MB SO_SNDBUF / SO_RCVBUF
 *   - Tile Micro-Pacing for 64-256 ch multi-packet bursts
 *   - Dual-Path Hitless Redundancy (SMPTE 2022-7)
 */
class UdpEngine {
public:
    UdpEngine();
    ~UdpEngine();

    bool open(const UdpEngineConfig &cfg);
    void close();
    bool is_open() const { return sock_a_ >= 0; }
    bool is_dual_path() const { return sock_b_ >= 0; }
    uint16_t local_port(int path = 0) const;

    /* Live path kill-switch (simulated cable cut): a disabled path neither sends nor delivers */
    void set_path_enabled(int path, bool enabled) { (path == 0 ? tx_a_ : tx_b_) = enabled; }

    /* Sends single datagram (optionally mirrored on Path B if dual-path is active) */
    bool send_to(const UdpEndpoint &dst_a, const uint8_t *data, size_t len,
                 const UdpEndpoint *dst_b = nullptr);

    /* Sends one datagram on one specific path (0 = A, 1 = B) */
    bool send_on_path(int path, const UdpEndpoint &dst, const uint8_t *data, size_t len);

    /* Sends one datagram with a different DSCP, then restores the socket's own marking */
    bool send_marked(const UdpEndpoint &dst, const uint8_t *data, size_t len, uint8_t dscp);

    /* Sends a multi-tile burst with optional micro-pacing across tile_pacing_us */
    uint32_t send_burst_paced(
        const UdpEndpoint                                  &dst_a,
        const std::vector<ulac::transport::EncodedUdpPacket> &pkts,
        const UdpEndpoint                                  *dst_b = nullptr
    );

    /* Resolves an endpoint once for send_batch() */
    static UdpDest resolve(const UdpEndpoint &ep);
    static std::string ip_string(uint32_t ip_be);

    /*
     * v1.7 batched send on Path A: sendmsg_x (macOS), sendmmsg (Linux / Android), a tight sendto loop
     * (Windows). Returns datagrams accepted by the kernel; *out_syscalls counts the system calls used.
     */
    uint32_t send_batch(const UdpDest &dst, const ulac::transport::EncodedUdpPacket *pkts, uint32_t n,
                        uint32_t *out_syscalls = nullptr);

    /* v1.8.0 zero-copy batched send: each datagram is two spans (iovec[2] / WSABUF[2]), nothing is copied */
    uint32_t send_batch_iov(const UdpDest &dst, const TxIov *v, uint32_t n, uint32_t *out_syscalls = nullptr);

    /* errno / WSA error of the last failed batched send (0: the last batch went out whole) */
    int last_send_error() const { return last_send_err_; }

    /*
     * v1.8.0 link-flap: re-opens Path A on the same port and the configured bind address (INADDR_ANY when none).
     * The address is not swapped for INADDR_ANY on purpose: on a Mac that would move the stream to the primary
     * route (Wi-Fi). Fails while the address is still missing; the caller retries.
     */
    bool rebind();
    /*
     * v1.8.0: connect() Path A to the single destination. The kernel then skips the per-datagram route lookup and
     * address handling in sendmsg_x / sendmmsg (msg_name = NULL); replies are accepted from that peer only.
     */
    bool connect_peer(const UdpDest &dst);
    bool path_a_open() const { return sock_a_ >= 0; }

    /*
     * v1.7 batched receive on Path A: recvmsg_x (macOS), recvmmsg (Linux / Android), a non-blocking
     * burst drain (Windows). storage = max * slot_bytes. Returns datagrams (0 = nothing pending).
     */
    uint32_t recv_batch(RxDatagram *out, uint32_t max, uint8_t *storage, size_t slot_bytes, uint32_t *out_syscalls = nullptr);

    /* Name of the batching backend in use ("sendmsg_x", "sendmmsg", "rio", "loop") */
    const char *batch_backend() const;

    /* Non-blocking poll/receive across Path A (and Path B if enabled) */
    int recv_nonblocking(uint8_t *buf, size_t cap, UdpEndpoint *out_src = nullptr,
                         int64_t *out_rx_ns = nullptr, int *out_path = nullptr);

    /* Waits up to timeout_ms for incoming UDP data on Path A/B */
    bool wait_readable(int timeout_ms);

    /* Waits for data or an absolute monotonic deadline (high-resolution timer on Windows / Linux) */
    bool wait_readable_until(int64_t deadline_ns);

    /*
     * Anti-PSM 802.11 Wi-Fi Radio Pacer:
     * Sends a tiny 8-byte DSCP-EF keepalive frame every interval_ms (default 4 ms), preventing
     * mobile Wi-Fi chips from entering 802.11 Power Save Mode between router beacons.
     * With idle_only it stays silent while real traffic (media, feedback, PTP; either direction)
     * crossed the socket within the last 3.5 ms: that traffic keeps the radio awake already.
     */
    bool send_keepalive_if_idle(const UdpEndpoint &peer, int64_t now_ns, uint32_t interval_ms = 4u, bool idle_only = true);
    static bool is_keepalive_packet(const uint8_t *buf, size_t len);

private:
    int open_single_socket(uint16_t bind_port, uint8_t dscp, int buf_bytes, const std::string &bind_ip, bool rio = false);
    bool rio_init(uint32_t slot_bytes);

    struct RioState;              /* Windows Registered I/O (defined in the .cpp only) */
    RioState       *rio_ = nullptr;

    int             sock_a_;
    int             sock_b_;
    bool            tx_a_;
    bool            tx_b_;
    int64_t         last_keepalive_ns_;
    int64_t         last_traffic_ns_;
    void           *rx_event_;   /* Windows: WSAEVENT / waitable timer for wait_readable_until */
    void           *rx_timer_;
    int             kq_;          /* macOS: kqueue for ns-precision waits (EVFILT_TIMER NOTE_CRITICAL) */
    int             batch_ok_;    /* -1 unknown, 0 fall back to the loop, 1 batched syscalls work */
    int             last_send_err_ = 0;
    UdpDest         peer_{};      /* connect_peer() target (valid = Path A is connected) */
    uint32_t        keepalive_seq_;
    UdpEngineConfig cfg_;
};

} /* namespace ulac::net */

#endif /* ULAC_NET_UDP_ENGINE_HPP */
