#if defined(__ANDROID__)
#include "ulac_hal.hpp"

#include <aaudio/AAudio.h>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

namespace ulac::hal {

namespace {

int64_t mono_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);
}

/*
 * Pure Native Android AAudio Low-Latency HAL (0 third-party dependencies):
 *   - AAUDIO_PERFORMANCE_MODE_LOW_LATENCY
 *   - AAUDIO_SHARING_MODE_EXCLUSIVE (MMAP) with automatic fallback to SHARED
 *   - AAudioStream_getTimestamp(CLOCK_MONOTONIC) for exact capture_pts_ns
 *   - Elevated audio thread priority + big-core affinity hint to avoid screen-off throttling
 */
class AAudioAndroidHal final : public IAudioHal {
public:
    AAudioAndroidHal()
        : stream_(nullptr), running_(false), is_exclusive_(false),
          actual_sr_(48000u), frames_per_burst_(0u), buf_cap_(0u),
          cb_count_(0u), last_cb_ns_(0), total_dsp_ns_(0), prio_set_(false) {}

    ~AAudioAndroidHal() override { close(); }

    bool open(const HalConfig &cfg, HalCallback cb) override {
        close();
        cfg_ = cfg;
        cb_  = std::move(cb);

        AAudioStreamBuilder *builder = nullptr;
        if (AAudio_createStreamBuilder(&builder) != AAUDIO_OK || builder == nullptr) {
            return false;
        }

        AAudioStreamBuilder_setDirection(builder,
            (cfg.enable_input && !cfg.enable_output) ? AAUDIO_DIRECTION_INPUT : AAUDIO_DIRECTION_OUTPUT);
        AAudioStreamBuilder_setSampleRate(builder, static_cast<int32_t>(cfg.sample_rate_hz));
        AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(cfg.channels));
        AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
        AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        AAudioStreamBuilder_setSharingMode(builder,
            cfg.prefer_exclusive ? AAUDIO_SHARING_MODE_EXCLUSIVE : AAUDIO_SHARING_MODE_SHARED);
        AAudioStreamBuilder_setDataCallback(builder, &AAudioAndroidHal::data_cb, this);

        aaudio_result_t res = AAudioStreamBuilder_openStream(builder, &stream_);
        if (res != AAUDIO_OK && cfg.prefer_exclusive) {
            /* Graceful fallback to SHARED low-latency if EXCLUSIVE MMAP is busy */
            AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
            res = AAudioStreamBuilder_openStream(builder, &stream_);
        }
        AAudioStreamBuilder_delete(builder);
        if (res != AAUDIO_OK || stream_ == nullptr) {
            stream_ = nullptr;
            return false;
        }

        is_exclusive_     = (AAudioStream_getSharingMode(stream_) == AAUDIO_SHARING_MODE_EXCLUSIVE);
        actual_sr_        = static_cast<uint32_t>(AAudioStream_getSampleRate(stream_));
        frames_per_burst_ = static_cast<uint32_t>(AAudioStream_getFramesPerBurst(stream_));
        buf_cap_          = static_cast<uint32_t>(AAudioStream_getBufferCapacityInFrames(stream_));

        /* Tune active buffer size to 2 bursts for minimal latency without XRuns */
        AAudioStream_setBufferSizeInFrames(stream_, static_cast<int32_t>(frames_per_burst_ * 2u));

        planar_scratch_.assign(static_cast<size_t>(cfg.channels) * 2048u, 0);
        jitter_samples_.assign(4096u, 0u);
        jitter_idx_.store(0u, std::memory_order_relaxed);
        return true;
    }

    bool start() override {
        if (stream_ == nullptr) return false;
        cb_count_.store(0u, std::memory_order_relaxed);
        last_cb_ns_ = 0;
        total_dsp_ns_.store(0, std::memory_order_relaxed);
        prio_set_ = false;
        running_.store(true, std::memory_order_release);
        return AAudioStream_requestStart(stream_) == AAUDIO_OK;
    }

    void stop() override {
        running_.store(false, std::memory_order_release);
        if (stream_ != nullptr) {
            AAudioStream_requestStop(stream_);
        }
    }

    void close() override {
        stop();
        if (stream_ != nullptr) {
            AAudioStream_close(stream_);
            stream_ = nullptr;
        }
    }

    HalTelemetry telemetry() const override {
        HalTelemetry t{};
        t.backend_name           = "Android Native AAudio";
        t.sharing_mode           = is_exclusive_ ? "EXCLUSIVE_MMAP" : "SHARED_LOW_LATENCY";
        t.is_mmap_exclusive      = is_exclusive_;
        t.actual_sample_rate     = actual_sr_;
        t.frames_per_burst       = frames_per_burst_;
        t.buffer_capacity_frames = buf_cap_;
        t.callback_count         = cb_count_.load(std::memory_order_relaxed);
        t.xrun_count             = (stream_ != nullptr)
                                       ? static_cast<uint64_t>(AAudioStream_getXRunCount(stream_))
                                       : 0u;

        const uint32_t n = std::min<uint32_t>(
            jitter_idx_.load(std::memory_order_relaxed),
            static_cast<uint32_t>(jitter_samples_.size())
        );
        if (n > 0u) {
            std::vector<uint32_t> sorted(jitter_samples_.begin(), jitter_samples_.begin() + n);
            std::sort(sorted.begin(), sorted.end());
            t.cb_jitter_p50_us = sorted[n / 2u];
            t.cb_jitter_p99_us = sorted[(n * 99u) / 100u];
        }
        if (t.callback_count > 0u) {
            t.avg_dsp_in_cb_us = static_cast<double>(total_dsp_ns_.load(std::memory_order_relaxed)) /
                                 (static_cast<double>(t.callback_count) * 1000.0);
        }
        return t;
    }

private:
    static aaudio_data_callback_result_t data_cb(
        AAudioStream *stream,
        void         *userData,
        void         *audioData,
        int32_t       numFrames
    ) {
        auto *self = static_cast<AAudioAndroidHal *>(userData);
        if (!self->running_.load(std::memory_order_acquire) || audioData == nullptr || numFrames <= 0) {
            return AAUDIO_CALLBACK_RESULT_STOP;
        }

        if (!self->prio_set_) {
            self->prio_set_ = true;
            /* Elevate callback thread priority and bias toward big cores (CPUs 4..7) */
            setpriority(PRIO_PROCESS, 0, -19);
            cpu_set_t mask;
            CPU_ZERO(&mask);
            for (int c = 4; c < 8; ++c) CPU_SET(c, &mask);
            sched_setaffinity(0, sizeof(mask), &mask);
        }

        const int64_t now_ns = mono_ns();
        int64_t frame_pos = 0;
        int64_t ts_ns     = now_ns;
        if (AAudioStream_getTimestamp(stream, CLOCK_MONOTONIC, &frame_pos, &ts_ns) != AAUDIO_OK) {
            ts_ns = now_ns;
        }

        if (self->last_cb_ns_ > 0 && self->actual_sr_ > 0u) {
            const int64_t expected_ns = (static_cast<int64_t>(numFrames) * 1000000000LL) / self->actual_sr_;
            const int64_t jit_us      = std::llabs((now_ns - self->last_cb_ns_) - expected_ns) / 1000LL;
            const uint32_t idx        = self->jitter_idx_.fetch_add(1u, std::memory_order_relaxed);
            if (idx < self->jitter_samples_.size()) {
                self->jitter_samples_[idx] = static_cast<uint32_t>(jit_us);
            }
        }
        self->last_cb_ns_ = now_ns;

        const uint32_t frames = std::min<uint32_t>(static_cast<uint32_t>(numFrames), 2048u);
        const int64_t t0 = mono_ns();
        if (self->cb_) {
            self->cb_(nullptr, self->planar_scratch_.data(), frames, ts_ns);
        }
        const int64_t t1 = mono_ns();
        self->total_dsp_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        self->cb_count_.fetch_add(1u, std::memory_order_relaxed);

        float *out = static_cast<float *>(audioData);
        if (self->cfg_.silent_output) {
            std::memset(out, 0, static_cast<size_t>(numFrames) * self->cfg_.channels * sizeof(float));
        } else {
            constexpr float kInv24 = 1.0f / 8388608.0f;
            const uint16_t chs = self->cfg_.channels;
            for (uint32_t i = 0u; i < frames; ++i) {
                for (uint16_t c = 0u; c < chs; ++c) {
                    out[i * chs + c] = static_cast<float>(self->planar_scratch_[static_cast<size_t>(c) * frames + i]) * kInv24;
                }
            }
        }

        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    AAudioStream         *stream_;
    HalConfig             cfg_{};
    HalCallback           cb_;
    std::atomic<bool>     running_;
    bool                  is_exclusive_;
    uint32_t              actual_sr_;
    uint32_t              frames_per_burst_;
    uint32_t              buf_cap_;
    std::atomic<uint64_t> cb_count_;
    int64_t               last_cb_ns_;
    std::atomic<int64_t>  total_dsp_ns_;
    bool                  prio_set_;
    std::vector<int32_t>  planar_scratch_;
    std::vector<uint32_t> jitter_samples_;
    std::atomic<uint32_t> jitter_idx_;
};

} /* namespace */

std::unique_ptr<IAudioHal> create_platform_hal() {
    return std::make_unique<AAudioAndroidHal>();
}

} /* namespace ulac::hal */
#endif /* __ANDROID__ */
