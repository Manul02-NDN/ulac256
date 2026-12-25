#ifndef ULAC_HAL_PRECISE_TIMER_HPP
#define ULAC_HAL_PRECISE_TIMER_HPP

#include "ulac_udp_engine.hpp" /* monotonic_time_ns */

#include <cstdint>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#elif defined(__APPLE__)
#include <mach/mach_time.h>
#else
#include <time.h>
#endif

namespace ulac::hal {

inline constexpr int64_t kSpinNs = 150000; /* last 150 us are spun on the clock */

/*
 * Absolute deadline wait on the monotonic clock: sleep in the kernel's high-resolution timer until
 * `spin_ns` before the deadline, then spin. Sleeping also keeps a macOS time-constraint thread
 * inside its computation budget (a thread that only spins is demoted by the scheduler).
 */
inline void precise_wait_until(int64_t deadline_ns, int64_t spin_ns = kSpinNs) {
    const int64_t sleep_to = deadline_ns - spin_ns;
    const int64_t now = ulac::net::monotonic_time_ns();
    if (sleep_to > now) {
#if defined(_WIN32)
        static thread_local HANDLE timer =
            CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (timer != nullptr) {
            LARGE_INTEGER due;
            due.QuadPart = -((sleep_to - now) / 100);
            if (due.QuadPart < 0 && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, 1000);
        }
#elif defined(__APPLE__)
        static const mach_timebase_info_data_t tb = []() { mach_timebase_info_data_t t{}; mach_timebase_info(&t); return t; }();
        mach_wait_until(static_cast<uint64_t>(sleep_to) * tb.denom / tb.numer);
#else
        struct timespec ts{};
        ts.tv_sec  = static_cast<time_t>(sleep_to / 1000000000LL);
        ts.tv_nsec = static_cast<long>(sleep_to % 1000000000LL);
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
#endif
    }
    while (ulac::net::monotonic_time_ns() < deadline_ns) {
        /* spin */
    }
}

} /* namespace ulac::hal */

#endif /* ULAC_HAL_PRECISE_TIMER_HPP */
