#ifndef ULAC_HAL_RT_THREAD_HPP
#define ULAC_HAL_RT_THREAD_HPP

#include <cstdint>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#elif defined(__ANDROID__) || defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#include <avrt.h>
#endif

namespace ulac::hal {

/*
 * Elevates the calling thread to real-time audio priority and pins it to
 * performance (big) CPU cores where supported (Zero-DSP-in-Callback DSP worker).
 */
inline void promote_current_thread_rt(bool pin_big_cores = true) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    thread_time_constraint_policy_data_t policy{};
    policy.period      = 0u; /* aperiodic */
    /* Policy fields are Mach ticks, not ns (1 tick = 41.7 ns on Apple Silicon) */
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    const auto ticks = [&tb](uint64_t ns) { return static_cast<uint32_t>(ns * tb.denom / tb.numer); };
    policy.computation = ticks(700000u);  /* 0.7 ms of work ... */
    policy.constraint  = ticks(1000000u); /* ... inside each 1 ms frame */
    policy.preemptible = 1;
    thread_policy_set(mach_thread_self(),
                      THREAD_TIME_CONSTRAINT_POLICY,
                      reinterpret_cast<thread_policy_t>(&policy),
                      THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    (void)pin_big_cores;
#elif defined(__ANDROID__) || defined(__linux__)
    setpriority(PRIO_PROCESS, 0, -19);
    if (pin_big_cores) {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu >= 6) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            /* Pin to upper half of SoC cores (big/prime cores on 8-core ARM big.LITTLE) */
            for (long c = ncpu / 2; c < ncpu; ++c) {
                CPU_SET(static_cast<int>(c), &cpuset);
            }
            sched_setaffinity(0, sizeof(cpuset), &cpuset);
        }
    }
#elif defined(_WIN32)
    DWORD task_idx = 0;
    AvSetMmThreadCharacteristicsA("Pro Audio", &task_idx);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    (void)pin_big_cores;
#else
    (void)pin_big_cores;
#endif
}

} /* namespace ulac::hal */

#endif /* ULAC_HAL_RT_THREAD_HPP */
