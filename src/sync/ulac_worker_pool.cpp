#include "ulac_worker_pool.hpp"

#include <chrono>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#elif defined(__linux__) || defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#include <cstdio>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define ULAC_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__) && !defined(_MSC_VER)
#define ULAC_CPU_RELAX() __asm__ __volatile__("yield")
#else
#define ULAC_CPU_RELAX() std::this_thread::yield()
#endif

namespace ulac::sync {

namespace {

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* integer-only text helpers (no printf in the core library) */
void put_str(char *dst, size_t cap, size_t &pos, const char *s) {
    while (*s != '\0' && pos + 1u < cap) dst[pos++] = *s++;
    dst[pos] = '\0';
}
[[maybe_unused]] void put_uint(char *dst, size_t cap, size_t &pos, uint32_t v) {
    char t[12];
    int n = 0;
    do { t[n++] = static_cast<char>('0' + v % 10u); v /= 10u; } while (v != 0u && n < 11);
    while (n > 0 && pos + 1u < cap) dst[pos++] = t[--n];
    dst[pos] = '\0';
}

} /* namespace */

WorkerPool::WorkerPool()
    : threads_(1u), spin_us_(200u), place_(true), gen_(0u), next_(0u), done_(0u), active_(0u), stop_(false),
      fn_(nullptr), ctx_(nullptr), n_(0u), sleepers_(0u), wakeups_(0u), jobs_(0u), cpu_of_{}, grp_of_{}, placement_{} {
    for (uint32_t i = 0u; i < kMaxThreads; ++i) { cpu_of_[i] = -1; grp_of_[i] = 0u; }
    std::memcpy(placement_, "none", 5u);
}

WorkerPool::~WorkerPool() { stop(); }

uint32_t WorkerPool::start(uint32_t threads, uint32_t spin_us, bool place) {
    stop();
    threads_ = threads < 1u ? 1u : (threads > kMaxThreads ? kMaxThreads : threads);
    spin_us_ = spin_us;
    place_   = place;
    stop_.store(false);
    std::memcpy(placement_, "none", 5u);
    if (threads_ > 1u && place_) plan_placement();
    for (uint32_t i = 1u; i < threads_; ++i) thr_[i] = std::thread(&WorkerPool::worker_loop, this, i);
    return threads_;
}

void WorkerPool::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_.store(true);
        gen_.fetch_add(2u);
    }
    cv_.notify_all();
    for (uint32_t i = 1u; i < kMaxThreads; ++i) if (thr_[i].joinable()) thr_[i].join();
    threads_ = 1u;
}

void WorkerPool::work(uint32_t worker) {
    for (;;) {
        const uint32_t t = next_.fetch_add(1u);
        if (t >= n_) break;
        fn_(ctx_, t, worker);
        done_.fetch_add(1u);
    }
}

void WorkerPool::run(uint32_t n_tasks, TaskFn fn, void *ctx) {
    if (n_tasks == 0u) return;
    if (threads_ <= 1u || n_tasks == 1u) {
        for (uint32_t t = 0u; t < n_tasks; ++t) fn(ctx, t, 0u);
        return;
    }
    /*
     * gen_ is even when a job is published and odd while the next one is prepared: a late worker of the previous
     * job either sees the odd value and backs off, or is counted in active_ and drained here before the fields
     * change (it finds no task left).
     */
    gen_.fetch_add(1u);
    while (active_.load() != 0u) ULAC_CPU_RELAX();
    fn_ = fn; ctx_ = ctx; n_ = n_tasks;
    done_.store(0u);
    next_.store(0u);
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(m_);
        gen_.fetch_add(1u);
        notify = sleepers_ > 0u;
    }
    if (notify) { cv_.notify_all(); ++wakeups_; }
    ++jobs_;
    work(0u);
    while (done_.load() < n_tasks) ULAC_CPU_RELAX();
    while (active_.load() != 0u) ULAC_CPU_RELAX();
}

void WorkerPool::worker_loop(uint32_t id) {
    place_worker(id);
    uint32_t seen = gen_.load();
    for (;;) {
        /* spin for a while after the last job, then block */
        auto ready = [&](uint32_t v) { return (v != seen && (v & 1u) == 0u) || stop_.load(); };
        uint32_t g = gen_.load();
        if (!ready(g)) {
            const int64_t until = now_ns() + static_cast<int64_t>(spin_us_) * 1000;
            uint32_t k = 0u;
            while (!ready(g = gen_.load())) {
                ULAC_CPU_RELAX();
                if ((++k & 63u) == 0u && now_ns() >= until) break;
            }
            if (!ready(g)) {
                std::unique_lock<std::mutex> lk(m_);
                ++sleepers_;
                cv_.wait(lk, [&] { return ready(gen_.load()); });
                --sleepers_;
                g = gen_.load();
            }
        }
        if (stop_.load()) return;
        if ((g & 1u) != 0u) continue;
        seen = g;
        active_.fetch_add(1u);
        if (gen_.load() == g && !stop_.load()) work(id);
        active_.fetch_sub(1u);
    }
}

void WorkerPool::plan_placement() {
    size_t pos = 0u;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    struct Core { WORD group; uint32_t first; BYTE eff; bool caller; };
    std::vector<Core> cores;
    PROCESSOR_NUMBER pn{};
    GetCurrentProcessorNumberEx(&pn);
    if (len > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        for (DWORD off = 0; off < len;) {
            const auto *p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + off);
            if (p->Relationship == RelationProcessorCore && p->Processor.GroupCount >= 1) {
                const GROUP_AFFINITY &ga = p->Processor.GroupMask[0];
                uint32_t first = 0u;
                while (first < 64u && ((ga.Mask >> first) & 1u) == 0u) ++first;
                if (first < 64u) {
                    const bool caller = ga.Group == pn.Group && ((ga.Mask >> pn.Number) & 1u) != 0u;
                    cores.push_back(Core{ ga.Group, first, p->Processor.EfficiencyClass, caller });
                }
            }
            off += p->Size;
        }
    }
    BYTE top = 0;
    for (const Core &c : cores) if (c.eff > top) top = c.eff;
    uint32_t w = 1u;
    put_str(placement_, sizeof(placement_), pos, "win-core:");
    /* highest-numbered performance cores first (core 0 takes most interrupts); one logical CPU per core */
    for (size_t i = cores.size(); i > 0u && w < threads_; --i) {
        const Core &c = cores[i - 1u];
        if (c.caller || c.eff != top) continue;
        cpu_of_[w] = static_cast<int32_t>(c.first);
        grp_of_[w] = c.group;
        if (w > 1u) put_str(placement_, sizeof(placement_), pos, ",");
        put_uint(placement_, sizeof(placement_), pos, c.first);
        ++w;
    }
    if (w == 1u) { pos = 0u; put_str(placement_, sizeof(placement_), pos, "os"); }
#elif defined(__APPLE__)
    put_str(placement_, sizeof(placement_), pos, "qos-user-interactive");
#elif defined(__linux__) || defined(__ANDROID__)
    std::vector<uint32_t> fmax;
    for (uint32_t c = 0u; c < 64u; ++c) {
        char path[96];
        size_t p = 0u;
        put_str(path, sizeof(path), p, "/sys/devices/system/cpu/cpu");
        put_uint(path, sizeof(path), p, c);
        put_str(path, sizeof(path), p, "/cpufreq/cpuinfo_max_freq");
        FILE *f = std::fopen(path, "r");
        if (f == nullptr) { if (c > 0u && fmax.size() == c) break; fmax.push_back(0u); continue; }
        uint32_t v = 0u;
        int ch;
        while ((ch = std::fgetc(f)) >= '0' && ch <= '9') v = v * 10u + static_cast<uint32_t>(ch - '0');
        std::fclose(f);
        fmax.push_back(v);
    }
    uint32_t top = 0u;
    for (uint32_t v : fmax) if (v > top) top = v;
    const int self = sched_getcpu();
    uint32_t w = 1u;
    put_str(placement_, sizeof(placement_), pos, "big:");
    for (size_t i = fmax.size(); i > 0u && w < threads_; --i) {
        const uint32_t c = static_cast<uint32_t>(i - 1u);
        if (fmax[c] != top || static_cast<int>(c) == self) continue;
        cpu_of_[w] = static_cast<int32_t>(c);
        if (w > 1u) put_str(placement_, sizeof(placement_), pos, ",");
        put_uint(placement_, sizeof(placement_), pos, c);
        ++w;
    }
    if (w == 1u) { pos = 0u; put_str(placement_, sizeof(placement_), pos, "os"); }
#else
    put_str(placement_, sizeof(placement_), pos, "os");
#endif
}

void WorkerPool::place_worker(uint32_t id) {
    if (!place_) return;
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    if (cpu_of_[id] >= 0) {
        GROUP_AFFINITY ga{};
        ga.Group = grp_of_[id];
        ga.Mask  = static_cast<KAFFINITY>(1) << cpu_of_[id];
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    }
    THREAD_POWER_THROTTLING_STATE ts{};
    ts.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    ts.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    ts.StateMask   = 0;
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &ts, sizeof(ts));
#elif defined(__APPLE__)
    (void)id;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__) || defined(__ANDROID__)
    if (cpu_of_[id] >= 0) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(static_cast<size_t>(cpu_of_[id]), &s);
        sched_setaffinity(0, sizeof(s), &s);
    }
#else
    (void)id;
#endif
}

} /* namespace ulac::sync */
