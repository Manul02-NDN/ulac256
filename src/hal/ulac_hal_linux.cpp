#if defined(__linux__) && !defined(__ANDROID__)
#include "ulac_hal.hpp"

#include <alsa/asoundlib.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace ulac::hal {

namespace {

int64_t mono_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

/*
 * Direct Linux ALSA mmap HAL + mlockall + SCHED_FIFO (PREEMPT_RT ready)
 */
class AlsaMmapLinuxHal final : public IAudioHal {
public:
    AlsaMmapLinuxHal()
        : pcm_(nullptr), running_(false), period_frames_(48u),
          cb_count_(0u), xrun_count_(0u) {}

    ~AlsaMmapLinuxHal() override { close(); }

    bool open(const HalConfig &cfg, HalCallback cb) override {
        close();
        cfg_ = cfg;
        cb_  = std::move(cb);

        mlockall(MCL_CURRENT | MCL_FUTURE);

        const snd_pcm_stream_t dir = (cfg.enable_input && !cfg.enable_output)
                                         ? SND_PCM_STREAM_CAPTURE
                                         : SND_PCM_STREAM_PLAYBACK;
        if (snd_pcm_open(&pcm_, "hw:0,0", dir, 0) < 0) {
            if (snd_pcm_open(&pcm_, "default", dir, 0) < 0) return false;
        }

        snd_pcm_hw_params_t *hw = nullptr;
        snd_pcm_hw_params_alloca(&hw);
        snd_pcm_hw_params_any(pcm_, hw);
        snd_pcm_hw_params_set_access(pcm_, hw, SND_PCM_ACCESS_MMAP_INTERLEAVED);
        snd_pcm_hw_params_set_format(pcm_, hw, SND_PCM_FORMAT_S32_LE);
        snd_pcm_hw_params_set_channels(pcm_, hw, cfg.channels);

        unsigned int sr = cfg.sample_rate_hz;
        snd_pcm_hw_params_set_rate_near(pcm_, hw, &sr, nullptr);

        snd_pcm_uframes_t period = cfg.frames_per_callback;
        snd_pcm_hw_params_set_period_size_near(pcm_, hw, &period, nullptr);
        snd_pcm_uframes_t buf_sz = period * 2u;
        snd_pcm_hw_params_set_buffer_size_near(pcm_, hw, &buf_sz);

        if (snd_pcm_hw_params(pcm_, hw) < 0) {
            close();
            return false;
        }
        period_frames_ = static_cast<uint32_t>(period);
        planar_scratch_.assign(static_cast<size_t>(cfg.channels) * period_frames_, 0);
        return true;
    }

    bool start() override {
        if (pcm_ == nullptr) return false;
        running_.store(true, std::memory_order_release);
        rt_thread_ = std::thread(&AlsaMmapLinuxHal::rt_loop, this);
        return true;
    }

    void stop() override {
        running_.store(false, std::memory_order_release);
        if (rt_thread_.joinable()) rt_thread_.join();
        if (pcm_ != nullptr) snd_pcm_drop(pcm_);
    }

    void close() override {
        stop();
        if (pcm_ != nullptr) {
            snd_pcm_close(pcm_);
            pcm_ = nullptr;
        }
    }

    HalTelemetry telemetry() const override {
        HalTelemetry t{};
        t.backend_name           = "Linux Direct ALSA mmap (SCHED_FIFO)";
        t.sharing_mode           = "ALSA_MMAP_EXCLUSIVE";
        t.is_mmap_exclusive      = true;
        t.actual_sample_rate     = cfg_.sample_rate_hz;
        t.frames_per_burst       = period_frames_;
        t.buffer_capacity_frames = period_frames_ * 2u;
        t.callback_count         = cb_count_.load(std::memory_order_relaxed);
        t.xrun_count             = xrun_count_.load(std::memory_order_relaxed);
        return t;
    }

private:
    void rt_loop() {
        struct sched_param sp{};
        sp.sched_priority = 80;
        pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);

        snd_pcm_prepare(pcm_);
        while (running_.load(std::memory_order_acquire)) {
            const snd_pcm_sframes_t avail = snd_pcm_avail_update(pcm_);
            if (avail < 0) {
                ++xrun_count_;
                snd_pcm_recover(pcm_, static_cast<int>(avail), 1);
                continue;
            }
            if (static_cast<uint32_t>(avail) < period_frames_) {
                snd_pcm_wait(pcm_, 2);
                continue;
            }
            const snd_pcm_channel_area_t *areas = nullptr;
            snd_pcm_uframes_t offset = 0, frames = period_frames_;
            if (snd_pcm_mmap_begin(pcm_, &areas, &offset, &frames) == 0) {
                const int64_t pts_ns = mono_ns();
                if (cb_) cb_(nullptr, planar_scratch_.data(), static_cast<uint32_t>(frames), pts_ns);
                cb_count_.fetch_add(1u, std::memory_order_relaxed);

                int32_t *dst = reinterpret_cast<int32_t *>(
                    static_cast<uint8_t *>(areas[0].addr) + (offset * areas[0].step) / 8u
                );
                if (cfg_.silent_output) {
                    std::memset(dst, 0, frames * cfg_.channels * sizeof(int32_t));
                } else {
                    for (uint32_t i = 0u; i < frames; ++i) {
                        for (uint16_t c = 0u; c < cfg_.channels; ++c) {
                            dst[i * cfg_.channels + c] = planar_scratch_[static_cast<size_t>(c) * frames + i] << 8;
                        }
                    }
                }
                snd_pcm_mmap_commit(pcm_, offset, frames);
            }
        }
    }

    snd_pcm_t            *pcm_;
    HalConfig             cfg_{};
    HalCallback           cb_;
    std::atomic<bool>     running_;
    std::thread           rt_thread_;
    uint32_t              period_frames_;
    std::atomic<uint64_t> cb_count_;
    std::atomic<uint64_t> xrun_count_;
    std::vector<int32_t>  planar_scratch_;
};

} /* namespace */

std::unique_ptr<IAudioHal> create_platform_hal() {
    return std::make_unique<AlsaMmapLinuxHal>();
}

} /* namespace ulac::hal */
#endif /* __linux__ && !__ANDROID__ */
