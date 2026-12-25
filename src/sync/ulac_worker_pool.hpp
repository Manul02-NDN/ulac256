#ifndef ULAC_SYNC_WORKER_POOL_HPP
#define ULAC_SYNC_WORKER_POOL_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace ulac::sync {

/*
 * v1.7.2 RX worker pool (--rx-threads 1..4): `threads - 1` workers are spawned once, before the stream, and
 * the calling thread is worker 0 of every job, so a job never waits for a thread to start.
 *  - run(n, fn, ctx): fn(ctx, task, worker) for task 0..n-1, tasks claimed through one atomic counter
 *    (lock-free work sharing); returns when every task is done and no worker still touches the job.
 *  - Idle workers spin (CPU relax) for spin_us after their last job, then block on a condition variable:
 *    no core is burnt between superframes, a job that follows quickly is picked up without a wake-up.
 *  - Placement: Windows - each worker on its own physical core (GetLogicalProcessorInformationEx,
 *    SMT siblings skipped, the caller's core left free), time-critical priority; Apple - QoS USER_INTERACTIVE
 *    (P-cores); Linux / Android - each worker on its own core among those with the highest cpuinfo_max_freq.
 * Pure integer code (0 FP instructions); no allocation and no system call on the job path except the
 * notify of sleeping workers.
 */
class WorkerPool {
public:
    using TaskFn = void (*)(void *ctx, uint32_t task, uint32_t worker);
    static constexpr uint32_t kMaxThreads = 4u;

    WorkerPool();
    ~WorkerPool();
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    /* threads = total including the caller (1 = no workers). Returns the thread count in use. */
    uint32_t start(uint32_t threads, uint32_t spin_us = 200u, bool place = true);
    void     stop();
    uint32_t threads() const { return threads_; }

    void run(uint32_t n_tasks, TaskFn fn, void *ctx);

    /* Where the workers were placed, e.g. "win-core:7,6,5" / "qos-ui" / "big:4,5,6" / "none" */
    const char *placement() const { return placement_; }
    /* Jobs that found at least one worker blocked (paid a wake-up) */
    uint64_t wakeups() const { return wakeups_; }
    uint64_t jobs() const { return jobs_; }

private:
    void worker_loop(uint32_t id);
    void place_worker(uint32_t id);
    void plan_placement();
    void work(uint32_t worker);

    uint32_t                 threads_;
    uint32_t                 spin_us_;
    bool                     place_;
    std::thread              thr_[kMaxThreads];
    std::atomic<uint32_t>    gen_;
    std::atomic<uint32_t>    next_;
    std::atomic<uint32_t>    done_;
    std::atomic<uint32_t>    active_;
    std::atomic<bool>        stop_;
    TaskFn                   fn_;
    void                    *ctx_;
    uint32_t                 n_;
    std::mutex               m_;
    std::condition_variable  cv_;
    uint32_t                 sleepers_; /* guarded by m_ */
    uint64_t                 wakeups_;
    uint64_t                 jobs_;
    int32_t                  cpu_of_[kMaxThreads]; /* planned logical CPU per worker (-1 = none) */
    uint16_t                 grp_of_[kMaxThreads]; /* Windows processor group */
    char                     placement_[64];
};

} /* namespace ulac::sync */

#endif /* ULAC_SYNC_WORKER_POOL_HPP */
