#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include "ulac_hal.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace ulac::hal {

namespace {

class CoreAudioMacHal final : public IAudioHal {
public:
    CoreAudioMacHal()
        : au_(nullptr), running_(false), frames_per_burst_(0u),
          cb_count_(0u), xrun_count_(0u), last_cb_ns_(0), total_dsp_ns_(0) {
        mach_timebase_info(&tb_);
    }

    ~CoreAudioMacHal() override { close(); }

    bool open(const HalConfig &cfg, HalCallback cb) override {
        close();
        cfg_ = cfg;
        cb_  = std::move(cb);

        /* Resolve default output device */
        AudioObjectPropertyAddress pa = {
            kAudioHardwarePropertyDefaultOutputDevice,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        AudioDeviceID dev = kAudioObjectUnknown;
        UInt32 sz = sizeof(dev);
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &pa, 0, nullptr, &sz, &dev) != noErr ||
            dev == kAudioObjectUnknown) {
            return false;
        }

        /* Request low-latency IO buffer frame size (32 / 48 / 64 / 128) */
        UInt32 req_frames = cfg.frames_per_callback;
        AudioObjectPropertyAddress buf_pa = {
            kAudioDevicePropertyBufferFrameSize,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        AudioObjectSetPropertyData(dev, &buf_pa, 0, nullptr, sizeof(req_frames), &req_frames);
        sz = sizeof(frames_per_burst_);
        AudioObjectGetPropertyData(dev, &buf_pa, 0, nullptr, &sz, &frames_per_burst_);

        AudioComponentDescription desc{};
        desc.componentType         = kAudioUnitType_Output;
        desc.componentSubType      = kAudioUnitSubType_HALOutput;
        desc.componentManufacturer = kAudioUnitManufacturer_Apple;

        AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
        if (comp == nullptr || AudioComponentInstanceNew(comp, &au_) != noErr) {
            return false;
        }

        /* Enable output on Bus 0 */
        UInt32 one = 1u;
        AudioUnitSetProperty(au_, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Output, 0, &one, sizeof(one));
        AudioUnitSetProperty(au_, kAudioOutputUnitProperty_CurrentDevice,
                             kAudioUnitScope_Global, 0, &dev, sizeof(dev));

        /* Query nominal sample rate */
        Float64 sr = cfg.sample_rate_hz;
        AudioObjectPropertyAddress sr_pa = {
            kAudioDevicePropertyNominalSampleRate,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        sz = sizeof(sr);
        AudioObjectGetPropertyData(dev, &sr_pa, 0, nullptr, &sz, &sr);
        actual_sr_ = static_cast<uint32_t>(std::llround(sr));

        /* Configure Float32 non-interleaved (planar) format on Bus 0 input */
        AudioStreamBasicDescription asbd{};
        asbd.mSampleRate       = sr;
        asbd.mFormatID         = kAudioFormatLinearPCM;
        asbd.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
        asbd.mBitsPerChannel   = 32;
        asbd.mChannelsPerFrame = cfg.channels;
        asbd.mFramesPerPacket  = 1;
        asbd.mBytesPerFrame    = 4;
        asbd.mBytesPerPacket   = 4;

        if (AudioUnitSetProperty(au_, kAudioUnitProperty_StreamFormat,
                                 kAudioUnitScope_Input, 0, &asbd, sizeof(asbd)) != noErr) {
            close();
            return false;
        }

        AURenderCallbackStruct rc{};
        rc.inputProc       = &CoreAudioMacHal::render_cb;
        rc.inputProcRefCon = this;
        if (AudioUnitSetProperty(au_, kAudioUnitProperty_SetRenderCallback,
                                 kAudioUnitScope_Input, 0, &rc, sizeof(rc)) != noErr) {
            close();
            return false;
        }

        if (AudioUnitInitialize(au_) != noErr) {
            close();
            return false;
        }

        planar_scratch_.assign(static_cast<size_t>(cfg.channels) * 2048u, 0);
        jitter_samples_.assign(4096u, 0u);
        jitter_idx_.store(0u, std::memory_order_relaxed);
        return true;
    }

    bool start() override {
        if (au_ == nullptr) return false;
        cb_count_.store(0u, std::memory_order_relaxed);
        xrun_count_.store(0u, std::memory_order_relaxed);
        last_cb_ns_ = 0;
        total_dsp_ns_.store(0, std::memory_order_relaxed);
        running_.store(true, std::memory_order_release);
        return AudioOutputUnitStart(au_) == noErr;
    }

    void stop() override {
        running_.store(false, std::memory_order_release);
        if (au_ != nullptr) {
            AudioOutputUnitStop(au_);
        }
    }

    void close() override {
        stop();
        if (au_ != nullptr) {
            AudioUnitUninitialize(au_);
            AudioComponentInstanceDispose(au_);
            au_ = nullptr;
        }
    }

    HalTelemetry telemetry() const override {
        HalTelemetry t{};
        t.backend_name           = "macOS CoreAudio HALOutput";
        t.sharing_mode           = "HALOutput_LowLatency";
        t.is_mmap_exclusive      = false;
        t.actual_sample_rate     = actual_sr_;
        t.frames_per_burst       = frames_per_burst_;
        t.buffer_capacity_frames = frames_per_burst_;
        t.callback_count         = cb_count_.load(std::memory_order_relaxed);
        t.xrun_count             = xrun_count_.load(std::memory_order_relaxed);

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
    int64_t host_to_ns(uint64_t ht) const {
        return static_cast<int64_t>((ht / tb_.denom) * tb_.numer + ((ht % tb_.denom) * tb_.numer) / tb_.denom);
    }

    static OSStatus render_cb(
        void                       *inRefCon,
        AudioUnitRenderActionFlags *ioActionFlags,
        const AudioTimeStamp       *inTimeStamp,
        UInt32                      inBusNumber,
        UInt32                      inNumberFrames,
        AudioBufferList            *ioData
    ) {
        (void)ioActionFlags;
        (void)inBusNumber;
        auto *self = static_cast<CoreAudioMacHal *>(inRefCon);
        if (!self->running_.load(std::memory_order_acquire) || ioData == nullptr) {
            return noErr;
        }

        const int64_t now_ns = self->host_to_ns(mach_absolute_time());
        const int64_t pts_ns = (inTimeStamp != nullptr && (inTimeStamp->mFlags & kAudioTimeStampHostTimeValid))
                                   ? self->host_to_ns(inTimeStamp->mHostTime)
                                   : now_ns;

        if (self->last_cb_ns_ > 0 && self->actual_sr_ > 0u) {
            const int64_t expected_ns = (static_cast<int64_t>(inNumberFrames) * 1000000000LL) / self->actual_sr_;
            const int64_t dt_ns       = now_ns - self->last_cb_ns_;
            const int64_t jit_us      = std::llabs(dt_ns - expected_ns) / 1000LL;
            const uint32_t idx        = self->jitter_idx_.fetch_add(1u, std::memory_order_relaxed);
            if (idx < self->jitter_samples_.size()) {
                self->jitter_samples_[idx] = static_cast<uint32_t>(jit_us);
            }
        }
        self->last_cb_ns_ = now_ns;

        const uint32_t frames = std::min<uint32_t>(inNumberFrames, 2048u);
        const int64_t t0 = self->host_to_ns(mach_absolute_time());
        if (self->cb_) {
            self->cb_(nullptr, self->planar_scratch_.data(), frames, pts_ns);
        }
        const int64_t t1 = self->host_to_ns(mach_absolute_time());
        self->total_dsp_ns_.fetch_add(t1 - t0, std::memory_order_relaxed);
        self->cb_count_.fetch_add(1u, std::memory_order_relaxed);

        const uint32_t num_bufs = std::min<uint32_t>(ioData->mNumberBuffers, self->cfg_.channels);
        for (uint32_t c = 0u; c < num_bufs; ++c) {
            float *out = static_cast<float *>(ioData->mBuffers[c].mData);
            if (out == nullptr) continue;
            if (self->cfg_.silent_output) {
                std::memset(out, 0, inNumberFrames * sizeof(float));
            } else {
                const int32_t *src = self->planar_scratch_.data() + static_cast<size_t>(c) * frames;
                constexpr float kInv24 = 1.0f / 8388608.0f;
                for (uint32_t i = 0u; i < frames; ++i) {
                    out[i] = static_cast<float>(src[i]) * kInv24;
                }
            }
        }
        return noErr;
    }

    AudioUnit               au_;
    HalConfig               cfg_{};
    HalCallback             cb_;
    mach_timebase_info_data_t tb_{};
    std::atomic<bool>       running_;
    uint32_t                actual_sr_ = 48000u;
    uint32_t                frames_per_burst_;
    std::atomic<uint64_t>   cb_count_;
    std::atomic<uint64_t>   xrun_count_;
    int64_t                 last_cb_ns_;
    std::atomic<int64_t>    total_dsp_ns_;
    std::vector<int32_t>    planar_scratch_;
    std::vector<uint32_t>   jitter_samples_;
    std::atomic<uint32_t>   jitter_idx_;
};

} /* namespace */

std::unique_ptr<IAudioHal> create_platform_hal() {
    return std::make_unique<CoreAudioMacHal>();
}

} /* namespace ulac::hal */
#endif
#endif
