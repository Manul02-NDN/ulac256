#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE

#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#include "ulac_hal.hpp"

#include <arpa/inet.h>
#include <mach/mach_time.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace ulac::hal {

namespace {

/*
 * iOS / iPadOS RemoteIO AudioUnit HAL + Active 5-ms Anti-PS-Poll Wi-Fi Pacer:
 *   - AVAudioSessionCategoryPlayAndRecord + AVAudioSessionModeMeasurement
 *   - Minimum preferredIOBufferDuration (48 / 48000 = 1.0 ms)
 *   - 5-ms UDP keepalive pacer prevents iPhone Wi-Fi radio from entering PS-Poll micro-sleep
 */
class RemoteIoIosHal final : public IAudioHal {
public:
    RemoteIoIosHal()
        : au_(nullptr), running_(false), pacer_sock_(-1),
          frames_per_burst_(48u), cb_count_(0u), xrun_count_(0u) {
        mach_timebase_info(&tb_);
    }

    ~RemoteIoIosHal() override { close(); }

    bool open(const HalConfig &cfg, HalCallback cb) override {
        close();
        cfg_ = cfg;
        cb_  = std::move(cb);

        @autoreleasepool {
            AVAudioSession *session = [AVAudioSession sharedInstance];
            NSError *err = nil;
            [session setCategory:AVAudioSessionCategoryPlayAndRecord
                            mode:AVAudioSessionModeMeasurement
                         options:AVAudioSessionCategoryOptionDefaultToSpeaker |
                                 AVAudioSessionCategoryOptionAllowBluetoothA2DP
                           error:&err];
            [session setPreferredSampleRate:static_cast<double>(cfg.sample_rate_hz) error:&err];
            const double dur = static_cast<double>(cfg.frames_per_callback) /
                               static_cast<double>(cfg.sample_rate_hz);
            [session setPreferredIOBufferDuration:dur error:&err];
            [session setActive:YES error:&err];
            frames_per_burst_ = static_cast<uint32_t>(
                session.IOBufferDuration * session.sampleRate + 0.5
            );
        }

        AudioComponentDescription desc{};
        desc.componentType         = kAudioUnitType_Output;
        desc.componentSubType      = kAudioUnitSubType_RemoteIO;
        desc.componentManufacturer = kAudioUnitManufacturer_Apple;

        AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
        if (comp == nullptr || AudioComponentInstanceNew(comp, &au_) != noErr) {
            return false;
        }

        UInt32 one = 1u;
        AudioUnitSetProperty(au_, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Output, 0, &one, sizeof(one));
        if (cfg.enable_input) {
            AudioUnitSetProperty(au_, kAudioOutputUnitProperty_EnableIO,
                                 kAudioUnitScope_Input, 1, &one, sizeof(one));
        }

        AudioStreamBasicDescription asbd{};
        asbd.mSampleRate       = static_cast<Float64>(cfg.sample_rate_hz);
        asbd.mFormatID         = kAudioFormatLinearPCM;
        asbd.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
        asbd.mBitsPerChannel   = 32;
        asbd.mChannelsPerFrame = cfg.channels;
        asbd.mFramesPerPacket  = 1;
        asbd.mBytesPerFrame    = 4;
        asbd.mBytesPerPacket   = 4;

        AudioUnitSetProperty(au_, kAudioUnitProperty_StreamFormat,
                             kAudioUnitScope_Input, 0, &asbd, sizeof(asbd));

        AURenderCallbackStruct rc{};
        rc.inputProc       = &RemoteIoIosHal::render_cb;
        rc.inputProcRefCon = this;
        AudioUnitSetProperty(au_, kAudioUnitProperty_SetRenderCallback,
                             kAudioUnitScope_Input, 0, &rc, sizeof(rc));

        if (AudioUnitInitialize(au_) != noErr) {
            close();
            return false;
        }

        planar_scratch_.assign(static_cast<size_t>(cfg.channels) * 2048u, 0);
        return true;
    }

    bool start() override {
        if (au_ == nullptr) return false;
        running_.store(true, std::memory_order_release);
        start_wifi_pacer();
        return AudioOutputUnitStart(au_) == noErr;
    }

    void stop() override {
        running_.store(false, std::memory_order_release);
        stop_wifi_pacer();
        if (au_ != nullptr) AudioOutputUnitStop(au_);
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
        t.backend_name           = "iOS RemoteIO + Anti-PS-Poll Wi-Fi Pacer";
        t.sharing_mode           = "AVAudioSessionModeMeasurement";
        t.is_mmap_exclusive      = false;
        t.actual_sample_rate     = cfg_.sample_rate_hz;
        t.frames_per_burst       = frames_per_burst_;
        t.buffer_capacity_frames = frames_per_burst_;
        t.callback_count         = cb_count_.load(std::memory_order_relaxed);
        t.xrun_count             = xrun_count_.load(std::memory_order_relaxed);
        return t;
    }

private:
    void start_wifi_pacer() {
        pacer_sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (pacer_sock_ < 0) return;
        const int tos = 46 << 2; /* DSCP EF */
        ::setsockopt(pacer_sock_, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
        pacer_thread_ = std::thread([this]() {
            sockaddr_in dst{};
            dst.sin_family      = AF_INET;
            dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            dst.sin_port        = htons(50299);
            const uint8_t ping[8] = { 'U', 'L', 'P', 'S', 0, 0, 0, 1 };
            while (running_.load(std::memory_order_acquire)) {
                ::sendto(pacer_sock_, ping, sizeof(ping), 0,
                         reinterpret_cast<const sockaddr *>(&dst), sizeof(dst));
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }

    void stop_wifi_pacer() {
        if (pacer_thread_.joinable()) pacer_thread_.join();
        if (pacer_sock_ >= 0) { ::close(pacer_sock_); pacer_sock_ = -1; }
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
        auto *self = static_cast<RemoteIoIosHal *>(inRefCon);
        if (!self->running_.load(std::memory_order_acquire) || ioData == nullptr) return noErr;

        const uint64_t ht = (inTimeStamp != nullptr && (inTimeStamp->mFlags & kAudioTimeStampHostTimeValid))
                                ? inTimeStamp->mHostTime
                                : mach_absolute_time();
        const int64_t pts_ns = static_cast<int64_t>((ht * self->tb_.numer) / self->tb_.denom);

        const uint32_t frames = (inNumberFrames <= 2048u) ? inNumberFrames : 2048u;
        if (self->cb_) {
            self->cb_(nullptr, self->planar_scratch_.data(), frames, pts_ns);
        }
        self->cb_count_.fetch_add(1u, std::memory_order_relaxed);

        const uint32_t nbuf = (ioData->mNumberBuffers < self->cfg_.channels)
                                  ? ioData->mNumberBuffers : self->cfg_.channels;
        for (uint32_t c = 0u; c < nbuf; ++c) {
            float *out = static_cast<float *>(ioData->mBuffers[c].mData);
            if (out == nullptr) continue;
            if (self->cfg_.silent_output) {
                std::memset(out, 0, inNumberFrames * sizeof(float));
            } else {
                const int32_t *src = self->planar_scratch_.data() + static_cast<size_t>(c) * frames;
                constexpr float kInv24 = 1.0f / 8388608.0f;
                for (uint32_t i = 0u; i < frames; ++i) out[i] = static_cast<float>(src[i]) * kInv24;
            }
        }
        return noErr;
    }

    AudioUnit                 au_;
    HalConfig                 cfg_{};
    HalCallback               cb_;
    mach_timebase_info_data_t tb_{};
    std::atomic<bool>         running_;
    int                       pacer_sock_;
    std::thread               pacer_thread_;
    uint32_t                  frames_per_burst_;
    std::atomic<uint64_t>     cb_count_;
    std::atomic<uint64_t>     xrun_count_;
    std::vector<int32_t>      planar_scratch_;
};

} /* namespace */

std::unique_ptr<IAudioHal> create_platform_hal() {
    return std::make_unique<RemoteIoIosHal>();
}

} /* namespace ulac::hal */

#endif /* TARGET_OS_IPHONE */
#endif /* __APPLE__ */
