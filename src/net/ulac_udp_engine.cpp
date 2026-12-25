#include "ulac_udp_engine.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mswsock.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <ifaddrs.h>
#include <mach/mach_time.h>
#include <net/if.h>
#include <sys/event.h>
#include <sys/uio.h>
/* XNU batched datagram calls (libsystem_kernel, since 10.11; not in the public SDK headers) */
extern "C" {
struct msghdr_x {
    void         *msg_name;
    socklen_t     msg_namelen;
    struct iovec *msg_iov;
    int           msg_iovlen;
    void         *msg_control;
    socklen_t     msg_controllen;
    int           msg_flags;
    size_t        msg_datalen;
};
ssize_t sendmsg_x(int s, const struct msghdr_x *msgp, u_int cnt, int flags);
ssize_t recvmsg_x(int s, const struct msghdr_x *msgp, u_int cnt, int flags);
}
#elif defined(__linux__)
#include <sys/uio.h>
#endif
#endif

namespace ulac::net {

namespace {

inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
}

inline void put_i64_le(uint8_t *p, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((u >> (i * 8)) & 0xFFu);
}

inline uint16_t get_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t get_u32_le(const uint8_t *p) {
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (i * 8);
    return v;
}

inline int64_t get_i64_le(const uint8_t *p) {
    uint64_t u = 0u;
    for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(p[i]) << (i * 8);
    return static_cast<int64_t>(u);
}

#ifdef __APPLE__
bool bind_to_owning_interface(int sock, const in_addr &ip) {
    struct ifaddrs *ifs = nullptr;
    if (::getifaddrs(&ifs) != 0) return false;
    unsigned idx = 0u;
    for (const struct ifaddrs *i = ifs; i != nullptr; i = i->ifa_next) {
        if (i->ifa_addr == nullptr || i->ifa_addr->sa_family != AF_INET) continue;
        sockaddr_in sin{};
        std::memcpy(&sin, i->ifa_addr, sizeof(sin));
        if (sin.sin_addr.s_addr == ip.s_addr) {
            idx = ::if_nametoindex(i->ifa_name);
            break;
        }
    }
    ::freeifaddrs(ifs);
    if (idx == 0u) return false;
    return ::setsockopt(sock, IPPROTO_IP, IP_BOUND_IF, &idx, sizeof(idx)) == 0;
}
#endif

bool send_one(int sock, const UdpEndpoint &ep, const uint8_t *d, size_t n) {
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port   = htons(ep.port);
    if (::inet_pton(AF_INET, ep.ip.c_str(), &to.sin_addr) != 1) return false;
#ifdef _WIN32
    const int r = ::sendto(static_cast<SOCKET>(sock), reinterpret_cast<const char *>(d),
                           static_cast<int>(n), 0, reinterpret_cast<const sockaddr *>(&to), sizeof(to));
    return r == static_cast<int>(n);
#else
    ssize_t r = ::sendto(sock, d, n, 0, reinterpret_cast<const sockaddr *>(&to), sizeof(to));
    /* a connect()-ed socket (v1.8.0 TX) takes no address on BSD / macOS: its peer is the only destination */
    if (r < 0 && errno == EISCONN) r = ::send(sock, d, n, 0);
    return r == static_cast<ssize_t>(n);
#endif
}

} /* namespace */

size_t serialize_ptp_packet(const PtpLitePacket &p, uint8_t out[kPtpBytes]) {
    put_u16_le(out + 0u, kPtpMagic);
    out[2] = p.type;
    out[3] = p.reserved;
    put_u32_le(out + 4u,  p.seq);
    put_i64_le(out + 8u,  p.t1_ns);
    put_i64_le(out + 16u, p.t2_ns);
    put_i64_le(out + 24u, p.t3_ns);
    put_i64_le(out + 32u, p.t4_ns);
    return kPtpBytes;
}

bool parse_ptp_packet(const uint8_t *in, size_t in_size, PtpLitePacket &p) {
    if (in == nullptr || in_size != kPtpBytes) return false;
    if (get_u16_le(in + 0u) != kPtpMagic) return false;
    p.magic    = kPtpMagic;
    p.type     = in[2];
    p.reserved = in[3];
    p.seq      = get_u32_le(in + 4u);
    p.t1_ns    = get_i64_le(in + 8u);
    p.t2_ns    = get_i64_le(in + 16u);
    p.t3_ns    = get_i64_le(in + 24u);
    p.t4_ns    = get_i64_le(in + 32u);
    return (p.type == 1u || p.type == 2u);
}

int64_t monotonic_time_ns() {
#ifdef _WIN32
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    /* Split whole seconds: QuadPart * 1e9 overflows int64 after ~15 min of uptime at 10 MHz */
    const int64_t q = now.QuadPart / freq.QuadPart;
    const int64_t r = now.QuadPart % freq.QuadPart;
    return q * 1000000000LL + (r * 1000000000LL) / freq.QuadPart;
#elif defined(__APPLE__)
    static mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    const uint64_t t = mach_absolute_time();
    /* Split by denom first: t * numer has no headroom issue today, but 24/7 code never multiplies a raw counter */
    return static_cast<int64_t>((t / tb.denom) * tb.numer + ((t % tb.denom) * tb.numer) / tb.denom);
#else
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
#endif
}

UdpEngine::UdpEngine() : sock_a_(-1), sock_b_(-1), tx_a_(true), tx_b_(true), last_keepalive_ns_(0), last_traffic_ns_(0), rx_event_(nullptr), rx_timer_(nullptr), kq_(-1), batch_ok_(-1), keepalive_seq_(0u), cfg_{} {}


#if defined(_WIN32)
/*
 * v1.7 Windows Registered I/O receive (Winsock, no external dependency): 1024 pre-posted receives into one
 * registered slab. Completions are dequeued in user mode (no system call); re-posts are deferred and
 * committed once per batch, so a burst of 18-35 datagrams costs one kernel transition instead of one
 * recvfrom each. Waiting uses RIONotify + a high-resolution waitable timer.
 */
struct UdpEngine::RioState {
    static constexpr ULONG kSlots     = 1024u;
    ULONG                  slot_sz = 1536u;    /* set once before registration (UdpEngineConfig::rio_slot_bytes) */
    static constexpr ULONG kRes       = 256u;
    static constexpr ULONG kSend      = 16u;          /* small control sends (PTP replies) */
    static constexpr ULONG kSendTag   = 0x80000000u;  /* RequestContext bit of a send completion */

    RIO_EXTENSION_FUNCTION_TABLE f{};
    std::vector<uint8_t>       data;
    std::vector<SOCKADDR_INET> addr;
    std::vector<uint8_t>       sdata;
    std::vector<SOCKADDR_INET> saddr;
    RIO_BUFFERID data_id  = RIO_INVALID_BUFFERID;
    RIO_BUFFERID addr_id  = RIO_INVALID_BUFFERID;
    RIO_BUFFERID sdata_id = RIO_INVALID_BUFFERID;
    RIO_BUFFERID saddr_id = RIO_INVALID_BUFFERID;
    ULONG        send_next = 0u;
    RIO_CQ       cq      = RIO_INVALID_CQ;
    RIO_RQ       rq      = RIO_INVALID_RQ;
    HANDLE       ev      = nullptr;
    bool         armed   = false;
    RIORESULT    res[kRes]{};
    ULONG        res_n   = 0u;
    ULONG        res_pos = 0u;

    bool post(ULONG i, DWORD flags) {
        RIO_BUF d{ data_id, i * slot_sz, slot_sz };
        RIO_BUF a{ addr_id, static_cast<ULONG>(i * sizeof(SOCKADDR_INET)), static_cast<ULONG>(sizeof(SOCKADDR_INET)) };
        return f.RIOReceiveEx(rq, &d, 1u, nullptr, &a, nullptr, nullptr, flags,
                              reinterpret_cast<void *>(static_cast<uintptr_t>(i))) != FALSE;
    }
    void commit() { (void)f.RIOReceive(rq, nullptr, 0u, RIO_MSG_COMMIT_ONLY, nullptr); }
    /* A RIO socket does not take sendto(): control datagrams go through RIOSendEx from a small slot ring */
    bool send(uint32_t ip_be, uint16_t port_be, const uint8_t *p, size_t len) {
        if (len > slot_sz) return false;
        const ULONG k = send_next++ % kSend;
        std::memcpy(sdata.data() + static_cast<size_t>(k) * slot_sz, p, len);
        SOCKADDR_INET &a = saddr[k];
        std::memset(&a, 0, sizeof(a));
        a.Ipv4.sin_family      = AF_INET;
        a.Ipv4.sin_addr.s_addr = ip_be;
        a.Ipv4.sin_port        = port_be;
        RIO_BUF d{ sdata_id, k * slot_sz, static_cast<ULONG>(len) };
        RIO_BUF r{ saddr_id, static_cast<ULONG>(k * sizeof(SOCKADDR_INET)), static_cast<ULONG>(sizeof(SOCKADDR_INET)) };
        return f.RIOSendEx(rq, &d, 1u, nullptr, &r, nullptr, nullptr, 0u,
                           reinterpret_cast<void *>(static_cast<uintptr_t>(kSendTag | k))) != FALSE;
    }
    /* user mode: refills the result stash when it is empty */
    bool dequeue() {
        if (res_pos < res_n) return true;
        const ULONG n = f.RIODequeueCompletion(cq, res, kRes);
        res_pos = 0u;
        res_n   = (n == RIO_CORRUPT_CQ) ? 0u : n;
        return res_n > 0u;
    }
    ~RioState() {
        if (cq != RIO_INVALID_CQ) f.RIOCloseCompletionQueue(cq);
        if (data_id != RIO_INVALID_BUFFERID) f.RIODeregisterBuffer(data_id);
        if (addr_id != RIO_INVALID_BUFFERID) f.RIODeregisterBuffer(addr_id);
        if (sdata_id != RIO_INVALID_BUFFERID) f.RIODeregisterBuffer(sdata_id);
        if (saddr_id != RIO_INVALID_BUFFERID) f.RIODeregisterBuffer(saddr_id);
        if (ev != nullptr) CloseHandle(ev);
    }
};

bool UdpEngine::rio_init(uint32_t slot_bytes) {
    auto *r = new RioState();
    r->slot_sz = static_cast<ULONG>(std::clamp<uint32_t>((slot_bytes + 63u) & ~63u, 1536u, 9088u));
    GUID  id = WSAID_MULTIPLE_RIO;
    DWORD bytes = 0;
    const SOCKET s = static_cast<SOCKET>(sock_a_);
    bool ok = WSAIoctl(s, SIO_GET_MULTIPLE_EXTENSION_FUNCTION_POINTER, &id, sizeof(id), &r->f, sizeof(r->f), &bytes, nullptr, nullptr) == 0;
    if (ok) {
        r->data.assign(static_cast<size_t>(RioState::kSlots) * r->slot_sz, 0u);
        r->addr.assign(RioState::kSlots, SOCKADDR_INET{});
        r->data_id = r->f.RIORegisterBuffer(reinterpret_cast<PCHAR>(r->data.data()), static_cast<DWORD>(r->data.size()));
        r->addr_id = r->f.RIORegisterBuffer(reinterpret_cast<PCHAR>(r->addr.data()), static_cast<DWORD>(r->addr.size() * sizeof(SOCKADDR_INET)));
        r->sdata.assign(static_cast<size_t>(RioState::kSend) * r->slot_sz, 0u);
        r->saddr.assign(RioState::kSend, SOCKADDR_INET{});
        r->sdata_id = r->f.RIORegisterBuffer(reinterpret_cast<PCHAR>(r->sdata.data()), static_cast<DWORD>(r->sdata.size()));
        r->saddr_id = r->f.RIORegisterBuffer(reinterpret_cast<PCHAR>(r->saddr.data()), static_cast<DWORD>(r->saddr.size() * sizeof(SOCKADDR_INET)));
        r->ev      = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ok = r->data_id != RIO_INVALID_BUFFERID && r->addr_id != RIO_INVALID_BUFFERID &&
             r->sdata_id != RIO_INVALID_BUFFERID && r->saddr_id != RIO_INVALID_BUFFERID && r->ev != nullptr;
    }
    if (ok) {
        RIO_NOTIFICATION_COMPLETION nc{};
        nc.Type              = RIO_EVENT_COMPLETION;
        nc.Event.EventHandle = r->ev;
        nc.Event.NotifyReset = TRUE;
        r->cq = r->f.RIOCreateCompletionQueue(RioState::kSlots + RioState::kSend, &nc);
        ok = r->cq != RIO_INVALID_CQ;
    }
    if (ok) {
        r->rq = r->f.RIOCreateRequestQueue(s, RioState::kSlots, 1u, RioState::kSend, 1u, r->cq, r->cq, nullptr);
        ok = r->rq != RIO_INVALID_RQ;
    }
    for (ULONG i = 0u; ok && i < RioState::kSlots; ++i) ok = r->post(i, RIO_MSG_DEFER);
    if (ok) r->commit();
    if (!ok) {
        delete r;
        return false;
    }
    rio_ = r;
    return true;
}
#endif

UdpDest UdpEngine::resolve(const UdpEndpoint &ep) {
    UdpDest d{};
    in_addr a{};
    if (::inet_pton(AF_INET, ep.ip.c_str(), &a) == 1) {
        d.ip_be   = a.s_addr;
        d.port_be = htons(ep.port);
        d.valid   = true;
    }
    return d;
}

std::string UdpEngine::ip_string(uint32_t ip_be) {
    in_addr a{};
    a.s_addr = ip_be;
    char b[64] = {};
    ::inet_ntop(AF_INET, &a, b, sizeof(b));
    return std::string(b);
}

const char *UdpEngine::batch_backend() const {
#if defined(__APPLE__)
    return batch_ok_ == 0 ? "loop(sendto/recvfrom)" : "sendmsg_x/recvmsg_x";
#elif defined(__linux__)
    return batch_ok_ == 0 ? "loop(sendto/recvfrom)" : "sendmmsg/recvmmsg";
#else
    return rio_ != nullptr ? "rio(RIOReceiveEx/RIOSendEx)" : "burst-loop(sendto/recvfrom)";
#endif
}

uint32_t UdpEngine::send_batch(const UdpDest &dst, const ulac::transport::EncodedUdpPacket *pkts, uint32_t n, uint32_t *out_syscalls) {
    uint32_t calls = 0u, sent = 0u;
    if (sock_a_ < 0 || !dst.valid || pkts == nullptr || n == 0u || !tx_a_) {
        if (out_syscalls != nullptr) *out_syscalls = 0u;
        return 0u;
    }
    sockaddr_in to{};
    to.sin_family      = AF_INET;
    to.sin_port        = dst.port_be;
    to.sin_addr.s_addr = dst.ip_be;
#if defined(__APPLE__) || defined(__linux__)
    const bool conn = peer_.valid && peer_.ip_be == dst.ip_be && peer_.port_be == dst.port_be;
    constexpr uint32_t kChunk = 64u;
    if (batch_ok_ != 0) {
        while (sent < n) {
            const uint32_t m = std::min<uint32_t>(kChunk, n - sent);
            struct iovec iov[kChunk];
#if defined(__APPLE__)
            struct msghdr_x h[kChunk];
#else
            struct mmsghdr h[kChunk];
#endif
            std::memset(h, 0, sizeof(h));
            for (uint32_t i = 0u; i < m; ++i) {
                iov[i].iov_base = const_cast<uint8_t *>(pkts[sent + i].bytes);
                iov[i].iov_len  = pkts[sent + i].len;
#if defined(__APPLE__)
                h[i].msg_name    = conn ? nullptr : &to;
                h[i].msg_namelen = conn ? 0u : static_cast<socklen_t>(sizeof(to));
                h[i].msg_iov     = &iov[i];
                h[i].msg_iovlen  = 1;
#else
                h[i].msg_hdr.msg_name    = conn ? nullptr : &to;
                h[i].msg_hdr.msg_namelen = conn ? 0u : static_cast<socklen_t>(sizeof(to));
                h[i].msg_hdr.msg_iov     = &iov[i];
                h[i].msg_hdr.msg_iovlen  = 1;
#endif
            }
            ++calls;
#if defined(__APPLE__)
            const ssize_t r = ::sendmsg_x(sock_a_, h, m, 0);
#else
            const int r = ::sendmmsg(sock_a_, h, m, 0);
#endif
            if (r <= 0) {
                last_send_err_ = errno;
                if (batch_ok_ < 0 && errno != EAGAIN && errno != ENOBUFS && !is_link_down_error(errno)) { batch_ok_ = 0; break; } /* unsupported: loop */
                batch_ok_ = 1; /* EAGAIN / ENOBUFS: queue full for a moment, the rest is reported as not sent */
                break;
            }
            batch_ok_ = 1;
            sent += static_cast<uint32_t>(r);
            if (static_cast<uint32_t>(r) < m) {
                /* partial: the rest is dropped (EAGAIN) - never block the frame */
                n = sent; /* stop */
            }
        }
        if (batch_ok_ == 1) {
            if (sent == n) last_send_err_ = 0;
            if (sent > 0u) last_traffic_ns_ = monotonic_time_ns();
            if (out_syscalls != nullptr) *out_syscalls = calls;
            return sent;
        }
        sent = 0u;
    }
#endif
    last_send_err_ = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        ++calls;
#ifdef _WIN32
        const int r = ::sendto(static_cast<SOCKET>(sock_a_), reinterpret_cast<const char *>(pkts[i].bytes), static_cast<int>(pkts[i].len), 0,
                               reinterpret_cast<const sockaddr *>(&to), sizeof(to));
        if (r == static_cast<int>(pkts[i].len)) ++sent; else last_send_err_ = WSAGetLastError();
#else
        const ssize_t r = conn ? ::send(sock_a_, pkts[i].bytes, pkts[i].len, 0)
                               : ::sendto(sock_a_, pkts[i].bytes, pkts[i].len, 0, reinterpret_cast<const sockaddr *>(&to), sizeof(to));
        if (r == static_cast<ssize_t>(pkts[i].len)) ++sent; else last_send_err_ = errno;
#endif
    }
    if (sent > 0u) last_traffic_ns_ = monotonic_time_ns();
    if (out_syscalls != nullptr) *out_syscalls = calls;
    return sent;
}

bool is_link_down_error(int err) {
#ifdef _WIN32
    return err == WSAENETDOWN || err == WSAENETUNREACH || err == WSAEHOSTUNREACH || err == WSAEADDRNOTAVAIL;
#else
    return err == ENETDOWN || err == ENETUNREACH || err == EHOSTUNREACH || err == EADDRNOTAVAIL;
#endif
}

bool is_addr_missing_error(int err) {
#ifdef _WIN32
    return err == WSAEADDRNOTAVAIL;
#else
    return err == EADDRNOTAVAIL;
#endif
}

uint32_t UdpEngine::send_batch_iov(const UdpDest &dst, const TxIov *v, uint32_t n, uint32_t *out_syscalls) {
    uint32_t calls = 0u, sent = 0u;
    if (sock_a_ < 0 || !dst.valid || v == nullptr || n == 0u || !tx_a_) {
        if (out_syscalls != nullptr) *out_syscalls = 0u;
        return 0u;
    }
    sockaddr_in to{};
    to.sin_family      = AF_INET;
    to.sin_port        = dst.port_be;
    to.sin_addr.s_addr = dst.ip_be;
    last_send_err_ = 0;
#if defined(__APPLE__) || defined(__linux__)
    const bool conn = peer_.valid && peer_.ip_be == dst.ip_be && peer_.port_be == dst.port_be;
    constexpr uint32_t kChunk = 64u;
    if (batch_ok_ != 0) {
        bool ok = true;
        while (sent < n) {
            const uint32_t m = std::min<uint32_t>(kChunk, n - sent);
            struct iovec iov[2u * kChunk];
#if defined(__APPLE__)
            struct msghdr_x h[kChunk];
#else
            struct mmsghdr h[kChunk];
#endif
            std::memset(h, 0, sizeof(h));
            for (uint32_t i = 0u; i < m; ++i) {
                const TxIov &d = v[sent + i];
                iov[2u * i].iov_base     = const_cast<uint8_t *>(d.head);
                iov[2u * i].iov_len      = d.hlen;
                iov[2u * i + 1u].iov_base = const_cast<uint8_t *>(d.body);
                iov[2u * i + 1u].iov_len  = d.blen;
                const int cnt = d.blen > 0u ? 2 : 1;
#if defined(__APPLE__)
                h[i].msg_name    = conn ? nullptr : &to;
                h[i].msg_namelen = conn ? 0u : static_cast<socklen_t>(sizeof(to));
                h[i].msg_iov     = &iov[2u * i];
                h[i].msg_iovlen  = cnt;
#else
                h[i].msg_hdr.msg_name    = conn ? nullptr : &to;
                h[i].msg_hdr.msg_namelen = conn ? 0u : static_cast<socklen_t>(sizeof(to));
                h[i].msg_hdr.msg_iov     = &iov[2u * i];
                h[i].msg_hdr.msg_iovlen  = static_cast<size_t>(cnt);
#endif
            }
            ++calls;
#if defined(__APPLE__)
            const ssize_t r = ::sendmsg_x(sock_a_, h, m, 0);
#else
            const int r = ::sendmmsg(sock_a_, h, m, 0);
#endif
            if (r <= 0) {
                last_send_err_ = errno;
                if (batch_ok_ < 0 && errno != EAGAIN && errno != ENOBUFS && !is_link_down_error(errno)) { ok = false; batch_ok_ = 0; }
                break;
            }
            batch_ok_ = 1;
            sent += static_cast<uint32_t>(r);
            if (static_cast<uint32_t>(r) < m) break; /* partial: the rest is dropped - never block the frame */
        }
        if (ok) {
            if (sent > 0u) last_traffic_ns_ = monotonic_time_ns();
            if (out_syscalls != nullptr) *out_syscalls = calls;
            return sent;
        }
        sent = 0u;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        struct iovec io[2] = { { const_cast<uint8_t *>(v[i].head), v[i].hlen }, { const_cast<uint8_t *>(v[i].body), v[i].blen } };
        struct msghdr mh{};
        mh.msg_name    = conn ? nullptr : &to;
        mh.msg_namelen = conn ? 0u : static_cast<socklen_t>(sizeof(to));
        mh.msg_iov     = io;
        mh.msg_iovlen  = v[i].blen > 0u ? 2 : 1;
        ++calls;
        const ssize_t r = ::sendmsg(sock_a_, &mh, 0);
        if (r == static_cast<ssize_t>(v[i].hlen + v[i].blen)) ++sent; else last_send_err_ = errno;
    }
#else
    for (uint32_t i = 0u; i < n; ++i) {
        WSABUF b[2];
        b[0].buf = reinterpret_cast<CHAR *>(const_cast<uint8_t *>(v[i].head)); b[0].len = v[i].hlen;
        b[1].buf = reinterpret_cast<CHAR *>(const_cast<uint8_t *>(v[i].body)); b[1].len = v[i].blen;
        DWORD done = 0u;
        ++calls;
        const int r = ::WSASendTo(static_cast<SOCKET>(sock_a_), b, v[i].blen > 0u ? 2u : 1u, &done, 0u,
                                  reinterpret_cast<const sockaddr *>(&to), sizeof(to), nullptr, nullptr);
        if (r == 0 && done == static_cast<DWORD>(v[i].hlen + v[i].blen)) ++sent; else last_send_err_ = WSAGetLastError();
    }
#endif
    if (sent > 0u) last_traffic_ns_ = monotonic_time_ns();
    if (out_syscalls != nullptr) *out_syscalls = calls;
    return sent;
}

bool UdpEngine::connect_peer(const UdpDest &dst) {
    peer_ = UdpDest{};
    if (sock_a_ < 0 || !dst.valid) return false;
    sockaddr_in to{};
    to.sin_family      = AF_INET;
    to.sin_port        = dst.port_be;
    to.sin_addr.s_addr = dst.ip_be;
#ifdef _WIN32
    if (::connect(static_cast<SOCKET>(sock_a_), reinterpret_cast<const sockaddr *>(&to), sizeof(to)) != 0) return false;
#else
    if (::connect(sock_a_, reinterpret_cast<const sockaddr *>(&to), sizeof(to)) != 0) return false;
#endif
    peer_ = dst;
    return true;
}

bool UdpEngine::rebind() {
#if defined(_WIN32)
    if (rio_ != nullptr) return false; /* RX-only RIO sockets are not re-bound */
#endif
    const uint16_t port = local_port(0) != 0u ? local_port(0) : cfg_.local_port;
    /* close first (Windows has no SO_REUSEADDR here); a failed bind leaves Path A closed until the next try */
#ifdef _WIN32
    if (sock_a_ >= 0) closesocket(static_cast<SOCKET>(sock_a_));
#else
    if (sock_a_ >= 0) ::close(sock_a_);
#endif
    sock_a_   = open_single_socket(port, cfg_.dscp, cfg_.socket_buf_bytes, cfg_.bind_ip, false);
    batch_ok_ = -1;
    const UdpDest was = peer_;
    peer_ = UdpDest{};
    if (sock_a_ >= 0 && was.valid) (void)connect_peer(was);
    return sock_a_ >= 0;
}

uint32_t UdpEngine::recv_batch(RxDatagram *out, uint32_t max, uint8_t *storage, size_t slot_bytes, uint32_t *out_syscalls) {
    uint32_t calls = 0u, got = 0u;
    if (sock_a_ < 0 || out == nullptr || storage == nullptr || max == 0u) {
        if (out_syscalls != nullptr) *out_syscalls = 0u;
        return 0u;
    }
#if defined(_WIN32)
    if (rio_ != nullptr) {
        RioState &r = *rio_;
        uint32_t reposted = 0u;
        const int64_t t = monotonic_time_ns();
        while (got < max && r.dequeue()) {
            const RIORESULT &x = r.res[r.res_pos++];
            if ((x.RequestContext & RioState::kSendTag) != 0u) continue; /* a control send completed */
            const ULONG i = static_cast<ULONG>(x.RequestContext);
            if (x.Status == 0 && x.BytesTransferred > 0u && x.BytesTransferred <= slot_bytes) {
                uint8_t *slot = storage + got * slot_bytes;
                std::memcpy(slot, r.data.data() + static_cast<size_t>(i) * r.slot_sz, x.BytesTransferred);
                const SOCKADDR_INET &sa = r.addr[i];
                out[got].data     = slot;
                out[got].len      = static_cast<uint16_t>(x.BytesTransferred);
                out[got].src_ip   = sa.Ipv4.sin_addr.s_addr;
                out[got].src_port = ntohs(sa.Ipv4.sin_port);
                out[got].rx_ns    = t;
                ++got;
            }
            (void)r.post(i, RIO_MSG_DEFER);
            ++reposted;
        }
        if (reposted > 0u) {
            r.commit();
            ++calls;
            last_traffic_ns_ = t;
        }
        if (out_syscalls != nullptr) *out_syscalls = calls;
        return got;
    }
#endif
#if defined(__APPLE__) || defined(__linux__)
    constexpr uint32_t kChunk = 64u;
    if (batch_ok_ != 0) {
        const uint32_t m = std::min<uint32_t>(kChunk, max);
        struct iovec iov[kChunk];
        sockaddr_in from[kChunk];
#if defined(__APPLE__)
        struct msghdr_x h[kChunk];
#else
        struct mmsghdr h[kChunk];
#endif
        std::memset(h, 0, sizeof(h));
        for (uint32_t i = 0u; i < m; ++i) {
            iov[i].iov_base = storage + i * slot_bytes;
            iov[i].iov_len  = slot_bytes;
#if defined(__APPLE__)
            h[i].msg_name    = &from[i];
            h[i].msg_namelen = sizeof(from[i]);
            h[i].msg_iov     = &iov[i];
            h[i].msg_iovlen  = 1;
#else
            h[i].msg_hdr.msg_name    = &from[i];
            h[i].msg_hdr.msg_namelen = sizeof(from[i]);
            h[i].msg_hdr.msg_iov     = &iov[i];
            h[i].msg_hdr.msg_iovlen  = 1;
#endif
        }
        ++calls;
#if defined(__APPLE__)
        const ssize_t r = ::recvmsg_x(sock_a_, h, m, MSG_DONTWAIT);
#else
        const int r = ::recvmmsg(sock_a_, h, m, MSG_DONTWAIT, nullptr);
#endif
        if (r > 0) {
            batch_ok_ = 1;
            const int64_t t = monotonic_time_ns();
            for (uint32_t i = 0u; i < static_cast<uint32_t>(r); ++i) {
#if defined(__APPLE__)
                const size_t len = h[i].msg_datalen;
#else
                const size_t len = h[i].msg_len;
#endif
                out[got].data     = storage + i * slot_bytes;
                out[got].len      = static_cast<uint16_t>(len);
                out[got].src_ip   = from[i].sin_addr.s_addr;
                out[got].src_port = ntohs(from[i].sin_port);
                out[got].rx_ns    = t;
                ++got;
            }
            last_traffic_ns_ = t;
            if (out_syscalls != nullptr) *out_syscalls = calls;
            return got;
        }
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && batch_ok_ < 0) batch_ok_ = 0;
        if (batch_ok_ != 0) {
            if (out_syscalls != nullptr) *out_syscalls = calls;
            return 0u;
        }
    }
#endif
    /* Burst drain: every datagram already queued, one wake-up */
    while (got < max) {
        sockaddr_in from{};
        uint8_t *slot = storage + got * slot_bytes;
        ++calls;
#ifdef _WIN32
        int flen = sizeof(from);
        const int r = ::recvfrom(static_cast<SOCKET>(sock_a_), reinterpret_cast<char *>(slot), static_cast<int>(slot_bytes), 0,
                                 reinterpret_cast<sockaddr *>(&from), &flen);
#else
        socklen_t flen = sizeof(from);
        const ssize_t r = ::recvfrom(sock_a_, slot, slot_bytes, 0, reinterpret_cast<sockaddr *>(&from), &flen);
#endif
        if (r <= 0) break;
        out[got].data     = slot;
        out[got].len      = static_cast<uint16_t>(r);
        out[got].src_ip   = from.sin_addr.s_addr;
        out[got].src_port = ntohs(from.sin_port);
        out[got].rx_ns    = monotonic_time_ns();
        ++got;
    }
    if (got > 0u) last_traffic_ns_ = out[got - 1u].rx_ns;
    if (out_syscalls != nullptr) *out_syscalls = calls;
    return got;
}

UdpEngine::~UdpEngine() {
    close();
}

int UdpEngine::open_single_socket(uint16_t bind_port, uint8_t dscp, int buf_bytes, const std::string &bind_ip, bool rio) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET s = rio ? ::WSASocketW(AF_INET, SOCK_DGRAM, IPPROTO_UDP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_REGISTERED_IO)
                   : ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) return -1;
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    /* Do not let an ICMP port-unreachable from a peer poison recvfrom() (WSAECONNRESET) */
    BOOL  no_reset = FALSE;
    DWORD ret_bytes = 0;
    WSAIoctl(s, _WSAIOW(IOC_VENDOR, 12), &no_reset, sizeof(no_reset), nullptr, 0, &ret_bytes, nullptr, nullptr);
    int tos = static_cast<int>(dscp & 0x3Fu) << 2;
    setsockopt(s, IPPROTO_IP, IP_TOS, reinterpret_cast<const char *>(&tos), sizeof(tos));
    int bsz = (buf_bytes > 0) ? buf_bytes : (2 * 1024 * 1024);
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char *>(&bsz), sizeof(bsz));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char *>(&bsz), sizeof(bsz));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (!bind_ip.empty() && ::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        closesocket(s);
        return -1;
    }
    addr.sin_port        = htons(bind_port);
    if (::bind(s, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
        closesocket(s);
        return -1;
    }
    return static_cast<int>(s);
#else
    const int s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s < 0) return -1;

    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags >= 0) ::fcntl(s, F_SETFL, flags | O_NONBLOCK);

    const int reuse = 1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    /* QoS DSCP EF (46) or CS6 (48) -> IP_TOS = dscp << 2 */
    const int tos = static_cast<int>(dscp & 0x3Fu) << 2;
    ::setsockopt(s, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));

    /* >= 2 MB socket buffers to absorb Wi-Fi bursts without kernel drops */
    const int bsz = (buf_bytes > 0) ? buf_bytes : (2 * 1024 * 1024);
    ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, &bsz, sizeof(bsz));
    ::setsockopt(s, SOL_SOCKET, SO_RCVBUF, &bsz, sizeof(bsz));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (!bind_ip.empty()) {
        if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
            ::close(s);
            return -1;
        }
#ifdef __APPLE__
        /*
         * Two NICs on one subnet: binding the source address alone still egresses via the
         * primary route. IP_BOUND_IF pins the socket to the NIC that owns bind_ip.
         */
        if (!bind_to_owning_interface(s, addr.sin_addr)) {
            ::close(s);
            return -1;
        }
#endif
    }
    addr.sin_port        = htons(bind_port);
    if (::bind(s, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(s);
        return -1;
    }
    return s;
#endif
}

bool UdpEngine::open(const UdpEngineConfig &cfg) {
    close();
    cfg_    = cfg;
    tx_a_ = tx_b_ = true;
    sock_a_ = open_single_socket(cfg.local_port, cfg.dscp, cfg.socket_buf_bytes, cfg.bind_ip, cfg.use_rio);
    if (sock_a_ < 0) return false;
#if defined(_WIN32)
    if (cfg.use_rio && !rio_init(cfg.rio_slot_bytes)) rio_ = nullptr; /* fall back to the burst loop */
#endif
    if (cfg.enable_dual_path) {
        sock_b_ = open_single_socket(cfg.secondary_local_port, cfg.dscp, cfg.socket_buf_bytes, cfg.bind_ip_b);
        if (sock_b_ < 0) {
            close();
            return false;
        }
    }
    return true;
}

uint16_t UdpEngine::local_port(int path) const {
    const int sock = (path == 0) ? sock_a_ : sock_b_;
    if (sock < 0) return 0u;
    sockaddr_in a{};
#ifdef _WIN32
    int alen = sizeof(a);
    if (::getsockname(static_cast<SOCKET>(sock), reinterpret_cast<sockaddr *>(&a), &alen) != 0) return 0u;
#else
    socklen_t alen = sizeof(a);
    if (::getsockname(sock, reinterpret_cast<sockaddr *>(&a), &alen) != 0) return 0u;
#endif
    return ntohs(a.sin_port);
}

void UdpEngine::close() {
#ifdef _WIN32
    if (rx_event_ != nullptr) { WSACloseEvent(static_cast<WSAEVENT>(rx_event_)); rx_event_ = nullptr; }
    if (rx_timer_ != nullptr) { CloseHandle(static_cast<HANDLE>(rx_timer_)); rx_timer_ = nullptr; }
    if (sock_a_ >= 0) { closesocket(static_cast<SOCKET>(sock_a_)); sock_a_ = -1; }
    if (sock_b_ >= 0) { closesocket(static_cast<SOCKET>(sock_b_)); sock_b_ = -1; }
    delete rio_; /* after the socket: its request queue goes with it */
    rio_ = nullptr;
#else
    (void)rio_;
    if (kq_ >= 0) { ::close(kq_); kq_ = -1; }
    if (sock_a_ >= 0) { ::close(sock_a_); sock_a_ = -1; }
    if (sock_b_ >= 0) { ::close(sock_b_); sock_b_ = -1; }
#endif
    batch_ok_ = -1;
}

bool UdpEngine::send_to(
    const UdpEndpoint &dst_a,
    const uint8_t     *data,
    size_t             len,
    const UdpEndpoint *dst_b
) {
    if (sock_a_ < 0 || data == nullptr || len == 0u) return false;

#if defined(_WIN32)
    if (rio_ != nullptr) {
        const UdpDest d = resolve(dst_a);
        const bool ok = tx_a_ && d.valid && rio_->send(d.ip_be, d.port_be, data, len);
        if (ok) last_traffic_ns_ = monotonic_time_ns();
        return ok;
    }
#endif
    const bool ok_a = tx_a_ && send_one(sock_a_, dst_a, data, len);
    bool ok_b = false;
    if (sock_b_ >= 0 && tx_b_ && dst_b != nullptr && !dst_b->ip.empty()) {
        ok_b = send_one(sock_b_, *dst_b, data, len);
    }
    if (ok_a || ok_b) last_traffic_ns_ = monotonic_time_ns();
    return ok_a || ok_b;
}

bool UdpEngine::send_marked(const UdpEndpoint &dst, const uint8_t *data, size_t len, uint8_t dscp) {
    auto mark = [this](uint8_t d) {
        const int tos = static_cast<int>(d & 0x3Fu) << 2;
#ifdef _WIN32
        setsockopt(static_cast<SOCKET>(sock_a_), IPPROTO_IP, IP_TOS, reinterpret_cast<const char *>(&tos), sizeof(tos));
#else
        ::setsockopt(sock_a_, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
#endif
    };
    if (sock_a_ < 0) return false;
    mark(dscp);
    const bool ok = send_to(dst, data, len);
    mark(cfg_.dscp);
    return ok;
}

bool UdpEngine::send_on_path(int path, const UdpEndpoint &dst, const uint8_t *data, size_t len) {
    const int sock = (path == 0) ? sock_a_ : sock_b_;
    if (sock < 0 || !(path == 0 ? tx_a_ : tx_b_) || data == nullptr || len == 0u) return false;
    const bool ok = send_one(sock, dst, data, len);
    if (ok) last_traffic_ns_ = monotonic_time_ns();
    return ok;
}

uint32_t UdpEngine::send_burst_paced(
    const UdpEndpoint                                    &dst_a,
    const std::vector<ulac::transport::EncodedUdpPacket> &pkts,
    const UdpEndpoint                                    *dst_b
) {
    const size_t n = pkts.size();
    if (n == 0u) return 0u;

    uint32_t sent = 0u;
    const int64_t start_ns = monotonic_time_ns();
    const int64_t step_ns = (cfg_.tile_pacing_us > 0u && n >= 4u)
                                ? (static_cast<int64_t>(cfg_.tile_pacing_us) * 1000LL) / static_cast<int64_t>(n)
                                : 0LL;

    for (size_t i = 0u; i < n; ++i) {
        if (cfg_.pace_group > 0u && i > 0u && i % cfg_.pace_group == 0u) {
            const int64_t until = monotonic_time_ns() + static_cast<int64_t>(cfg_.pace_gap_us) * 1000LL;
            while (monotonic_time_ns() < until) { /* 25..35 us: shorter than any system sleep */ }
        }
        if (step_ns > 0LL && i > 0u) {
            const int64_t target_ns = start_ns + static_cast<int64_t>(i) * step_ns;
            while (monotonic_time_ns() < target_ns) {
                std::this_thread::yield();
            }
        }
        if (send_to(dst_a, pkts[i].bytes, pkts[i].len, dst_b)) {
            ++sent;
        }
    }
    return sent;
}

int UdpEngine::recv_nonblocking(
    uint8_t     *buf,
    size_t       cap,
    UdpEndpoint *out_src,
    int64_t     *out_rx_ns,
    int         *out_path
) {
    if (buf == nullptr || cap == 0u || sock_a_ < 0) return -1;

    auto try_recv = [&](int sock) -> int {
        if (sock < 0) return -1;
        sockaddr_in from{};
#ifdef _WIN32
        int flen = sizeof(from);
        const int r = ::recvfrom(static_cast<SOCKET>(sock), reinterpret_cast<char *>(buf),
                                 static_cast<int>(cap), 0, reinterpret_cast<sockaddr *>(&from), &flen);
#else
        socklen_t flen = sizeof(from);
        const ssize_t r = ::recvfrom(sock, buf, cap, 0, reinterpret_cast<sockaddr *>(&from), &flen);
#endif
        if (r > 0) {
            const int64_t t = monotonic_time_ns();
            if (out_rx_ns != nullptr) *out_rx_ns = t;
            if (!is_keepalive_packet(buf, static_cast<size_t>(r))) last_traffic_ns_ = t;
            if (out_src != nullptr) {
                char ipbuf[64] = {};
                ::inet_ntop(AF_INET, &from.sin_addr, ipbuf, sizeof(ipbuf));
                out_src->ip   = ipbuf;
                out_src->port = ntohs(from.sin_port);
            }
            return static_cast<int>(r);
        }
        return -1;
    };

    int ra = try_recv(sock_a_);
    while (ra > 0 && !tx_a_) ra = try_recv(sock_a_); /* cut path: discard whatever still arrives */
    if (ra > 0) { if (out_path != nullptr) *out_path = 0; return ra; }
    if (sock_b_ < 0) return -1;
    int rb = try_recv(sock_b_);
    while (rb > 0 && !tx_b_) rb = try_recv(sock_b_);
    if (out_path != nullptr) *out_path = 1;
    return rb;
}

bool UdpEngine::wait_readable_until(int64_t deadline_ns) {
    if (sock_a_ < 0) return false;
    const int64_t rem = deadline_ns - monotonic_time_ns();
#if defined(_WIN32)
    if (rio_ != nullptr) {
        RioState &r = *rio_;
        if (r.dequeue()) return true;
        if (rem <= 0) return false;
        if (!r.armed) {
            const INT rc = r.f.RIONotify(r.cq);
            r.armed = (rc == ERROR_SUCCESS || rc == WSAEALREADY);
        }
        if (r.dequeue()) return true; /* landed before the notification was armed */
        if (rx_timer_ == nullptr) rx_timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
        LARGE_INTEGER due;
        due.QuadPart = -(rem / 100);
        if (rx_timer_ == nullptr || due.QuadPart >= 0 ||
            !SetWaitableTimer(static_cast<HANDLE>(rx_timer_), &due, 0, nullptr, nullptr, FALSE)) return r.dequeue();
        HANDLE h[2] = { r.ev, static_cast<HANDLE>(rx_timer_) };
        if (WaitForMultipleObjects(2, h, FALSE, 1000) == WAIT_OBJECT_0) r.armed = false;
        return r.dequeue();
    }
#endif
    if (rem <= 0) return wait_readable(0);
#if defined(_WIN32)
    if (rx_event_ == nullptr) {
        rx_event_ = WSACreateEvent();
        WSAEventSelect(static_cast<SOCKET>(sock_a_), static_cast<WSAEVENT>(rx_event_), FD_READ);
        if (sock_b_ >= 0) WSAEventSelect(static_cast<SOCKET>(sock_b_), static_cast<WSAEVENT>(rx_event_), FD_READ);
        rx_timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
    }
    if (wait_readable(0)) return true;
    LARGE_INTEGER due;
    due.QuadPart = -(rem / 100);
    if (rx_timer_ == nullptr || due.QuadPart >= 0 ||
        !SetWaitableTimer(static_cast<HANDLE>(rx_timer_), &due, 0, nullptr, nullptr, FALSE)) return wait_readable(0);
    HANDLE h[2] = { static_cast<HANDLE>(rx_event_), static_cast<HANDLE>(rx_timer_) };
    if (WaitForMultipleObjects(2, h, FALSE, 1000) == WAIT_OBJECT_0) WSAResetEvent(static_cast<WSAEVENT>(rx_event_));
    return wait_readable(0);
#elif defined(__APPLE__)
    /* kqueue: socket readability OR a non-coalesced (NOTE_CRITICAL) ns timer - sub-ms sleeps without spinning */
    if (kq_ < 0) {
        kq_ = ::kqueue();
        if (kq_ >= 0) {
            struct kevent ev[2];
            EV_SET(&ev[0], sock_a_, EVFILT_READ, EV_ADD, 0, 0, nullptr);
            int nev = 1;
            if (sock_b_ >= 0) { EV_SET(&ev[1], sock_b_, EVFILT_READ, EV_ADD, 0, 0, nullptr); nev = 2; }
            if (::kevent(kq_, ev, nev, nullptr, 0, nullptr) < 0) { ::close(kq_); kq_ = -1; }
        }
    }
    if (kq_ < 0) return wait_readable(static_cast<int>(rem / 1000000LL));
    struct kevent tm;
    EV_SET(&tm, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_NSECONDS | NOTE_CRITICAL, rem, nullptr);
    struct kevent got[2];
    const int r = ::kevent(kq_, &tm, 1, got, 2, nullptr);
    bool readable = false;
    for (int i = 0; i < r; ++i) readable = readable || got[i].filter == EVFILT_READ;
    if (readable) {
        /* delete a still-pending timer so it does not wake the next wait */
        EV_SET(&tm, 1, EVFILT_TIMER, EV_DELETE, 0, 0, nullptr);
        (void)::kevent(kq_, &tm, 1, nullptr, 0, nullptr);
    }
    return readable;
#else
    struct pollfd fds[2]{};
    nfds_t nfds = 1u;
    fds[0].fd = sock_a_; fds[0].events = POLLIN;
    if (sock_b_ >= 0) { fds[1].fd = sock_b_; fds[1].events = POLLIN; nfds = 2u; }
    struct timespec ts{};
    ts.tv_sec  = static_cast<time_t>(rem / 1000000000LL);
    ts.tv_nsec = static_cast<long>(rem % 1000000000LL);
    return ::ppoll(fds, nfds, &ts, nullptr) > 0;
#endif
}

bool UdpEngine::wait_readable(int timeout_ms) {
    if (sock_a_ < 0) return false;
#ifdef _WIN32
    WSAPOLLFD fds[2]{};
    ULONG nfds = 1;
    fds[0].fd     = static_cast<SOCKET>(sock_a_);
    fds[0].events = POLLRDNORM;
    if (sock_b_ >= 0) {
        fds[1].fd     = static_cast<SOCKET>(sock_b_);
        fds[1].events = POLLRDNORM;
        nfds = 2;
    }
    return WSAPoll(fds, nfds, timeout_ms) > 0;
#else
    struct pollfd fds[2]{};
    nfds_t nfds = 1u;
    fds[0].fd     = sock_a_;
    fds[0].events = POLLIN;
    if (sock_b_ >= 0) {
        fds[1].fd     = sock_b_;
        fds[1].events = POLLIN;
        nfds = 2u;
    }
    return ::poll(fds, nfds, timeout_ms) > 0;
#endif
}

bool UdpEngine::send_keepalive_if_idle(const UdpEndpoint &peer, int64_t now_ns, uint32_t interval_ms, bool idle_only) {
    if (sock_a_ < 0 || peer.ip.empty() || peer.port == 0u) return false;
    const int64_t interval_ns = static_cast<int64_t>(interval_ms) * 1000000LL;
    if (last_keepalive_ns_ != 0 && (now_ns - last_keepalive_ns_) < interval_ns) {
        return false;
    }
    if (idle_only && last_traffic_ns_ != 0 && (now_ns - last_traffic_ns_) < 3500000LL) return false;
    uint8_t pkt[kKeepaliveBytes];
    const uint32_t seq = keepalive_seq_++;
    pkt[0] = static_cast<uint8_t>(kKeepaliveMagic & 0xFFu);
    pkt[1] = static_cast<uint8_t>((kKeepaliveMagic >> 8) & 0xFFu);
    pkt[2] = 0u;
    pkt[3] = 0u;
    pkt[4] = static_cast<uint8_t>(seq & 0xFFu);
    pkt[5] = static_cast<uint8_t>((seq >> 8) & 0xFFu);
    pkt[6] = static_cast<uint8_t>((seq >> 16) & 0xFFu);
    pkt[7] = static_cast<uint8_t>((seq >> 24) & 0xFFu);
    last_keepalive_ns_ = now_ns;
    if (tx_a_) return send_one(sock_a_, peer, pkt, kKeepaliveBytes);
    return sock_b_ >= 0 && tx_b_ && send_one(sock_b_, peer, pkt, kKeepaliveBytes);
}

bool UdpEngine::is_keepalive_packet(const uint8_t *buf, size_t len) {
    if (buf == nullptr || len != kKeepaliveBytes) return false;
    const uint16_t magic = static_cast<uint16_t>(buf[0]) | static_cast<uint16_t>(static_cast<uint16_t>(buf[1]) << 8);
    return magic == kKeepaliveMagic;
}

} /* namespace ulac::net */
