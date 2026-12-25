#ifndef ULAC_HAL_PROC_STATS_HPP
#define ULAC_HAL_PROC_STATS_HPP

/*
 * v1.7 process telemetry (tools / HAL only, never in libulac256):
 *   - CPU time of the whole process, user + kernel (getrusage / GetProcessTimes)
 *   - resident memory: macOS phys_footprint + resident_size, Linux VmRSS, Windows Working Set
 */
#include <cstdint>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#else
#include <cstdio>
#include <sys/resource.h>
#endif

namespace ulac::hal {

struct ProcSample {
    int64_t  cpu_user_ns;
    int64_t  cpu_kernel_ns;
    uint64_t rss_bytes;        /* resident set / Working Set */
    uint64_t footprint_bytes;  /* macOS phys_footprint (what Activity Monitor shows); else = rss */
    uint64_t peak_rss_bytes;
    uint64_t cycles;           /* Windows: QueryProcessCycleTime (TSC units, charged at context switch) */
    uint64_t tsc;              /* Windows: __rdtsc() at the sample */
};

inline ProcSample proc_sample() {
    ProcSample s{};
#if defined(_WIN32)
    FILETIME c, e, k, u;
    if (GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) {
        const auto ft = [](const FILETIME &f) {
            return static_cast<int64_t>((static_cast<uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 100LL;
        };
        s.cpu_user_ns   = ft(u);
        s.cpu_kernel_ns = ft(k);
    }
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        s.rss_bytes       = pmc.WorkingSetSize;
        s.peak_rss_bytes  = pmc.PeakWorkingSetSize;
        s.footprint_bytes = pmc.WorkingSetSize;
    }
    ULONG64 cyc = 0u;
    if (QueryProcessCycleTime(GetCurrentProcess(), &cyc)) s.cycles = cyc;
    s.tsc = __rdtsc();
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        s.cpu_user_ns   = static_cast<int64_t>(ru.ru_utime.tv_sec) * 1000000000LL + static_cast<int64_t>(ru.ru_utime.tv_usec) * 1000LL;
        s.cpu_kernel_ns = static_cast<int64_t>(ru.ru_stime.tv_sec) * 1000000000LL + static_cast<int64_t>(ru.ru_stime.tv_usec) * 1000LL;
#if defined(__APPLE__)
        s.peak_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss); /* bytes on macOS */
#else
        s.peak_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss) * 1024u; /* KiB on Linux */
#endif
    }
#if defined(__APPLE__)
    task_vm_info_data_t vi{};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vi), &cnt) == KERN_SUCCESS) {
        s.footprint_bytes = vi.phys_footprint;
        s.rss_bytes       = vi.resident_size;
    }
#else
    if (FILE *f = std::fopen("/proc/self/statm", "r")) {
        unsigned long pages = 0, res = 0;
        if (std::fscanf(f, "%lu %lu", &pages, &res) == 2) s.rss_bytes = static_cast<uint64_t>(res) * 4096u;
        std::fclose(f);
    }
    s.footprint_bytes = s.rss_bytes;
#endif
#endif
    return s;
}

/* CPU of the process between two samples, in % of ONE core (100 = one core fully busy) */
inline double proc_cpu_pct(const ProcSample &a, const ProcSample &b, int64_t wall_ns) {
    if (wall_ns <= 0) return 0.0;
    const int64_t used = (b.cpu_user_ns - a.cpu_user_ns) + (b.cpu_kernel_ns - a.cpu_kernel_ns);
    return 100.0 * static_cast<double>(used) / static_cast<double>(wall_ns);
}

/*
 * Precise CPU %: Windows GetProcessTimes charges whole timer ticks to whichever mode a thread is in when
 * the tick fires, which misreads a thread that sleeps ~1000 times a second. QueryProcessCycleTime is
 * charged with the TSC at every context switch, so cycles / elapsed TSC is exact (invariant TSC).
 * macOS / Linux getrusage is already charged at context switch: same as proc_cpu_pct.
 */
inline double proc_cpu_pct_precise(const ProcSample &a, const ProcSample &b, int64_t wall_ns) {
#if defined(_WIN32)
    (void)wall_ns;
    if (b.tsc <= a.tsc || b.cycles < a.cycles) return -1.0;
    return 100.0 * static_cast<double>(b.cycles - a.cycles) / static_cast<double>(b.tsc - a.tsc);
#else
    return proc_cpu_pct(a, b, wall_ns);
#endif
}

/*
 * Windows: opt the thread out of EcoQoS / power throttling (no timer coalescing, no E-core parking)
 * and join the MMCSS "Pro Audio" task. Other platforms: no-op (promote_current_thread_rt covers them).
 */
inline bool disable_power_throttling_current_thread() {
#if defined(_WIN32)
#if defined(THREAD_POWER_THROTTLING_CURRENT_VERSION)
    THREAD_POWER_THROTTLING_STATE st{};
    st.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask   = 0; /* control the policy, state = off */
    const BOOL ok = SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &st, sizeof(st));
    PROCESS_POWER_THROTTLING_STATE ps{};
    ps.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    ps.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    ps.StateMask   = 0;
    (void)SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &ps, sizeof(ps));
    return ok != FALSE;
#else
    return false;
#endif
#else
    return true;
#endif
}

} /* namespace ulac::hal */

#endif /* ULAC_HAL_PROC_STATS_HPP */
