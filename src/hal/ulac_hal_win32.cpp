#if defined(_WIN32)
#include "ulac_hal.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <windows.h>
#include <audioclient.h>
#include <avrt.h>
#include <mmdeviceapi.h>
#include <objbase.h>
#include <propsys.h>
#include <timeapi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ulac::hal {

namespace {

/*
 * ============================================================================
 * 1. Clean-Room Direct COM Full-Duplex ASIO Host (0 external SDKs, 0 GPL/Steinberg)
 *    Binary-compatible IASIO COM vtable + HKLM\SOFTWARE\ASIO registry discovery
 *    + simultaneous Input & Output DMA bufferSwitchTimeInfo (Int16 / Int24 / Int32 / Float32 / Float64)
 * ============================================================================
 */
using AsioBool  = long;
using AsioError = long;

enum AsioSampleType : long {
    kAsioInt16LSB   = 16,
    kAsioInt24LSB   = 17,
    kAsioInt32LSB   = 18,
    kAsioFloat32LSB = 19,
    kAsioFloat64LSB = 20
};

struct AsioBufferInfo {
    AsioBool isInput;
    long     channelNum;
    void    *buffers[2];
};

struct AsioChannelInfo {
    long     channel;
    AsioBool isInput;
    AsioBool isActive;
    long     channelGroup;
    long     type;
    char     name[32];
};

struct AsioTime;

struct AsioCallbacks {
    void (*bufferSwitch)(long doubleBufferIndex, AsioBool directProcess);
    void (*sampleRateDidChange)(double sRate);
    long (*asioMessage)(long selector, long value, void *message, double *opt);
    AsioTime *(*bufferSwitchTimeInfo)(AsioTime *params, long doubleBufferIndex, AsioBool directProcess);
};

struct IASIO : public IUnknown {
    virtual AsioBool  init(void *sysHandle) = 0;
    virtual void      getDriverName(char *name) = 0;
    virtual long      getDriverVersion() = 0;
    virtual void      getErrorMessage(char *string) = 0;
    virtual AsioError start() = 0;
    virtual AsioError stop() = 0;
    virtual AsioError getChannels(long *numInputChannels, long *numOutputChannels) = 0;
    virtual AsioError getLatencies(long *inputLatency, long *outputLatency) = 0;
    virtual AsioError getBufferSize(long *minSize, long *maxSize, long *preferredSize, long *granularity) = 0;
    virtual AsioError canSampleRate(double sampleRate) = 0;
    virtual AsioError getSampleRate(double *sampleRate) = 0;
    virtual AsioError setSampleRate(double sampleRate) = 0;
    virtual AsioError getClockSources(void *clocks, long *numSources) = 0;
    virtual AsioError setClockSource(long reference) = 0;
    virtual AsioError getSamplePosition(void *sPos, void *tStamp) = 0;
    virtual AsioError getChannelInfo(AsioChannelInfo *info) = 0;
    virtual AsioError createBuffers(AsioBufferInfo *bufferInfos, long numChannels, long bufferSize, AsioCallbacks *callbacks) = 0;
    virtual AsioError disposeBuffers() = 0;
    virtual AsioError controlPanel() = 0;
    virtual AsioError future(long selector, void *opt) = 0;
    virtual AsioError outputReady() = 0;
};

struct AsioDriver {
    CLSID       clsid;
    std::string name;
};

std::vector<AsioDriver> list_asio_drivers() {
    std::vector<AsioDriver> out;
    HKEY root = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\ASIO", 0, KEY_READ, &root) != ERROR_SUCCESS) return out;
    char  subkey[128] = {};
    DWORD len = sizeof(subkey);
    for (DWORD idx = 0; RegEnumKeyExA(root, idx, subkey, &len, nullptr, nullptr, nullptr, nullptr) == ERROR_SUCCESS;
         ++idx, len = sizeof(subkey)) {
        char  id[64] = {};
        DWORD clen = sizeof(id) - 1u;
        if (RegGetValueA(root, subkey, "CLSID", RRF_RT_REG_SZ, nullptr, id, &clen) != ERROR_SUCCESS) continue;
        wchar_t wid[64] = {};
        MultiByteToWideChar(CP_UTF8, 0, id, -1, wid, 64);
        AsioDriver d{};
        if (CLSIDFromString(wid, &d.clsid) != S_OK) continue;
        d.name = subkey;
        out.push_back(d);
    }
    RegCloseKey(root);
    return out;
}

const PROPERTYKEY kPkeyFriendlyName = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 14
};

const GUID kSubformatPcm   = { 0x00000001, 0x0000, 0x0010, { 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71 } };
const GUID kSubformatFloat = { 0x00000003, 0x0000, 0x0010, { 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71 } };

std::string friendly_name(IMMDevice *dev) {
    std::string out = "?";
    IPropertyStore *ps = nullptr;
    if (dev == nullptr || FAILED(dev->OpenPropertyStore(STGM_READ, &ps))) return out;
    PROPVARIANT v;
    PropVariantInit(&v);
    if (SUCCEEDED(ps->GetValue(kPkeyFriendlyName, &v)) && v.vt == VT_LPWSTR) {
        char buf[256] = {};
        WideCharToMultiByte(CP_UTF8, 0, v.pwszVal, -1, buf, sizeof(buf) - 1, nullptr, nullptr);
        out = buf;
    }
    if (v.vt == VT_LPWSTR) CoTaskMemFree(v.pwszVal);
    ps->Release();
    return out;
}

IMMDeviceEnumerator *make_enumerator() {
    IMMDeviceEnumerator *en = nullptr;
    const HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                        __uuidof(IMMDeviceEnumerator), reinterpret_cast<void **>(&en));
    return SUCCEEDED(hr) ? en : nullptr;
}

int64_t qpc_ns() {
    static const int64_t freq = []() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<int64_t>(f.QuadPart);
    }();
    LARGE_INTEGER n;
    QueryPerformanceCounter(&n);
    return (n.QuadPart / freq) * 1000000000LL + ((n.QuadPart % freq) * 1000000000LL) / freq;
}

DWORD default_channel_mask(uint32_t ch) {
    switch (ch) {
        case 1u: return 0x4u;    /* SPEAKER_FRONT_CENTER */
        case 2u: return 0x3u;    /* FL | FR */
        case 4u: return 0x33u;   /* Quad */
        case 6u: return 0x3Fu;   /* 5.1 */
        case 8u: return 0x63Fu;  /* 7.1 */
        default: return 0u;      /* SPEAKER_DIRECTOUT for discrete 2..64 ch studio interfaces */
    }
}

struct CbStats {
    std::atomic<uint64_t> count{0u};
    std::atomic<uint64_t> xruns{0u};
    std::atomic<int64_t>  busy_ns{0};
    std::atomic<uint32_t> n{0u};
    int64_t               last_ns = 0;
    std::vector<uint32_t> jit;

    void reset() {
        count = 0u; xruns = 0u; busy_ns = 0; n = 0u; last_ns = 0;
        jit.assign(4096u, 0u);
    }
    void reset_clock() { last_ns = 0; }
    void enter(int64_t now, int64_t period_ns) {
        if (last_ns != 0 && period_ns > 0 && !jit.empty()) {
            const int64_t dev = std::llabs((now - last_ns) - period_ns);
            const uint32_t i = n.load(std::memory_order_relaxed);
            jit[i & 4095u] = static_cast<uint32_t>(dev / 1000);
            n.store(i + 1u, std::memory_order_release);
            if (now - last_ns > 2 * period_ns) xruns.fetch_add(1u, std::memory_order_relaxed);
        }
        last_ns = now;
        count.fetch_add(1u, std::memory_order_relaxed);
    }
};

/*
 * ============================================================================
 * 2. Windows Low-Latency Full-Duplex HAL:
 *    Clean-Room ASIO (in + out) / Multichannel WASAPI Exclusive (2..64 ch) / IAudioClient3
 * ============================================================================
 */
class Win32AudioHal final : public IAudioHal {
public:
    Win32AudioHal() = default;
    ~Win32AudioHal() override { close(); }

    bool open(const HalConfig &cfg, HalCallback cb) override {
        close();
        cfg_ = cfg;
        cb_  = std::move(cb);
        req_in_ch_  = cfg_.enable_input  ? (cfg_.input_channels  > 0u ? cfg_.input_channels  : std::max<uint16_t>(cfg_.channels, 1u)) : 0u;
        req_out_ch_ = cfg_.enable_output ? (cfg_.output_channels > 0u ? cfg_.output_channels : std::max<uint16_t>(cfg_.channels, 1u)) : 0u;
        if (req_in_ch_ == 0u && req_out_ch_ == 0u) req_out_ch_ = std::max<uint16_t>(cfg_.channels, 2u);

        const size_t max_ch = static_cast<size_t>(std::max<uint16_t>(std::max(req_in_ch_, req_out_ch_), 64u));
        com_ok_ = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED));
        in_planar_scratch_.assign(max_ch * kMaxFrames, 0);
        out_planar_scratch_.assign(max_ch * kMaxFrames, 0);
        src_cb_scratch_.assign(max_ch * kMaxFrames, 0);
        src_fifo_.assign(max_ch * kSrcFifoCap, 0);
        src_hist_.assign(max_ch * 4u, 0);
        src_fifo_r_ = 0u;
        src_fifo_w_ = 0u;
        src_phase_  = 0.0;
        src_primed_ = false;
        asio_clk_t0_ns_ = 0;
        asio_clk_frames_ = 0u;
        st_.reset();
        dma_armed_.store(!cfg_.defer_dma_start, std::memory_order_release);

        const std::string &b = cfg.backend;
        if (b == "asio" || (b.empty() && cfg.prefer_exclusive)) {
            if (open_asio()) { mode_ = Mode::Asio; return true; }
            if (b == "asio") return false;
        }
        if (b == "wasapi-exclusive") {
            if (!open_wasapi_exclusive()) return false;
            mode_ = Mode::WasapiExclusive;
            return true;
        }
        if (!open_wasapi_shared()) return false;
        mode_ = Mode::WasapiShared;
        return true;
    }

    bool start() override {
        running_.store(true, std::memory_order_release);
        st_.reset_clock();
        if (mode_ == Mode::Asio) {
            if (asio_ == nullptr) return false;
            if (cfg_.defer_dma_start && !dma_armed_.load(std::memory_order_acquire)) {
                asio_deferred_start_pending_ = true;
                return true;
            }
            return asio_->start() == 0;
        }
        if (client_ == nullptr && cap_client_ == nullptr) return false;

        /* Pre-fill full WASAPI render buffer before hardware DMA start (eliminates initial dry-buffer underrun!) */
        prefill_wasapi_render();

        thread_ready_.store(false, std::memory_order_release);
        wasapi_thread_ = std::thread(&Win32AudioHal::wasapi_loop, this);
        while (!thread_ready_.load(std::memory_order_acquire) && running_.load(std::memory_order_acquire)) {
            YieldProcessor();
        }

        if (!cfg_.defer_dma_start || dma_armed_.load(std::memory_order_acquire)) {
            return start_wasapi_clients();
        }
        return true;
    }

    void trigger_armed_start() override {
        const bool was_armed = dma_armed_.exchange(true, std::memory_order_acq_rel);
        if (was_armed || !running_.load(std::memory_order_acquire)) return;
        st_.reset_clock();
        if (mode_ == Mode::Asio) {
            if (asio_ != nullptr && asio_deferred_start_pending_) {
                asio_deferred_start_pending_ = false;
                (void)asio_->start();
            }
            return;
        }
        if (arm_event_ != nullptr) SetEvent(arm_event_);
    }

    void stop() override {
        const bool was = running_.exchange(false, std::memory_order_acq_rel);
        dma_armed_.store(true, std::memory_order_release);
        if (arm_event_ != nullptr) SetEvent(arm_event_);
        if (asio_ != nullptr && was && !asio_deferred_start_pending_) asio_->stop();
        asio_deferred_start_pending_ = false;
        if (event_ != nullptr) SetEvent(event_);
        if (wasapi_thread_.joinable()) wasapi_thread_.join();
        if (client_ != nullptr && was && wasapi_started_.exchange(false)) client_->Stop();
        if (cap_client_ != nullptr && was && cap_started_.exchange(false)) cap_client_->Stop();
    }

    void close() override {
        stop();
        if (asio_ != nullptr) {
            if (asio_buffers_) asio_->disposeBuffers();
            asio_->Release();
            asio_ = nullptr;
            asio_buffers_ = false;
        }
        Win32AudioHal *expected = this;
        (void)s_self.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);

        if (render_client_ != nullptr)  { render_client_->Release();  render_client_ = nullptr; }
        if (capture_client_ != nullptr) { capture_client_->Release(); capture_client_ = nullptr; }
        if (clock_ != nullptr)          { clock_->Release();          clock_ = nullptr; }
        if (client_ != nullptr)         { client_->Release();         client_ = nullptr; }
        if (cap_client_ != nullptr)     { cap_client_->Release();     cap_client_ = nullptr; }
        if (event_ != nullptr)          { CloseHandle(event_);        event_ = nullptr; }
        if (arm_event_ != nullptr)      { CloseHandle(arm_event_);    arm_event_ = nullptr; }
        if (com_ok_) { CoUninitialize(); com_ok_ = false; }
    }

    HalTelemetry telemetry() const override {
        HalTelemetry t{};
        t.backend_name = (mode_ == Mode::Asio ? "Windows Clean-Room ASIO (" : "Windows WASAPI (") + dev_name_ + ")";
        t.sharing_mode = mode_ == Mode::Asio ? "ASIO_DMA_DIRECT"
                       : mode_ == Mode::WasapiExclusive ? "WASAPI_EXCLUSIVE_EVENT" : "WASAPI_SHARED_LOW_LATENCY";
        t.is_mmap_exclusive      = (mode_ == Mode::WasapiExclusive || mode_ == Mode::Asio);
        t.actual_sample_rate     = actual_sr_;
        t.frames_per_burst       = burst_frames_;
        t.buffer_capacity_frames = cap_frames_;
        t.callback_count         = st_.count.load(std::memory_order_relaxed);
        t.xrun_count             = st_.xruns.load(std::memory_order_relaxed);
        t.device_clock_ppm       = clk_ppm_.load(std::memory_order_relaxed);
        t.buffer_denied          = denied_.load(std::memory_order_relaxed);
        t.actual_input_channels  = actual_in_ch_;
        t.actual_output_channels = actual_out_ch_;
        const uint32_t n_tot = st_.n.load(std::memory_order_acquire);
        const uint32_t n = std::min<uint32_t>(n_tot, static_cast<uint32_t>(st_.jit.size()));
        if (n > 0u) {
            std::vector<uint32_t> v(st_.jit.begin(), st_.jit.begin() + n);
            std::sort(v.begin(), v.end());
            t.cb_jitter_p50_us = v[n / 2u];
            t.cb_jitter_p99_us = v[(static_cast<size_t>(n) * 99u) / 100u];
        }
        if (t.callback_count > 0u) {
            t.avg_dsp_in_cb_us = static_cast<double>(st_.busy_ns.load(std::memory_order_relaxed)) /
                                 (static_cast<double>(t.callback_count) * 1000.0);
        }
        return t;
    }

    uint32_t fast_burst_frames() const override { return burst_frames_; }
    double   fast_clock_ppm() const override { return clk_ppm_.load(std::memory_order_relaxed); }
    uint64_t fast_xruns() const override { return st_.xruns.load(std::memory_order_relaxed); }

private:
    enum class Mode { None, Asio, WasapiShared, WasapiExclusive };
    static constexpr uint32_t kMaxFrames  = 4096u;
    static constexpr uint32_t kSrcFifoCap = 8192u; /* power-of-two per-channel SRC FIFO */

    int64_t period_ns() const {
        return actual_sr_ > 0u ? (static_cast<int64_t>(burst_frames_) * 1000000000LL) / actual_sr_ : 0;
    }

    static int32_t hermite4_i24(const int32_t *h, float mu) noexcept {
        const float y0 = static_cast<float>(h[0]);
        const float y1 = static_cast<float>(h[1]);
        const float y2 = static_cast<float>(h[2]);
        const float y3 = static_cast<float>(h[3]);
        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        const float v  = ((c3 * mu + c2) * mu + c1) * mu + c0;
        if (v >= 8388607.0f) return 8388607;
        if (v <= -8388608.0f) return -8388608;
        return static_cast<int32_t>(std::lrintf(v));
    }

    void run_user_cb_resampled_out(bool has_in, uint32_t out_frames, int64_t now) {
        const uint32_t n_out = std::min(out_frames, kMaxFrames);
        const uint32_t nch   = actual_out_ch_;
        if (nch == 0u || n_out == 0u) return;

        const double step = static_cast<double>(cfg_.sample_rate_hz) / static_cast<double>(actual_sr_);
        const uint32_t pull_chunk = std::clamp<uint32_t>(cfg_.frames_per_callback > 0u ? cfg_.frames_per_callback : 48u, 32u, 512u);
        const uint32_t fmask = kSrcFifoCap - 1u;

        auto pull_engine_block = [&]() {
            std::memset(src_cb_scratch_.data(), 0, static_cast<size_t>(nch) * pull_chunk * sizeof(int32_t));
            if (cb_) {
                cb_(has_in ? in_planar_scratch_.data() : nullptr, src_cb_scratch_.data(), pull_chunk, now);
            }
            for (uint32_t c = 0u; c < nch; ++c) {
                int32_t *fifo_c = src_fifo_.data() + static_cast<size_t>(c) * kSrcFifoCap;
                const int32_t *sc = src_cb_scratch_.data() + static_cast<size_t>(c) * pull_chunk;
                for (uint32_t i = 0u; i < pull_chunk; ++i) {
                    fifo_c[(src_fifo_w_ + i) & fmask] = sc[i];
                }
            }
            src_fifo_w_ += pull_chunk;
        };

        auto pop_one_to_hist = [&]() {
            if (src_fifo_w_ == src_fifo_r_) pull_engine_block();
            for (uint32_t c = 0u; c < nch; ++c) {
                int32_t *hc = src_hist_.data() + static_cast<size_t>(c) * 4u;
                const int32_t *fifo_c = src_fifo_.data() + static_cast<size_t>(c) * kSrcFifoCap;
                hc[0] = hc[1];
                hc[1] = hc[2];
                hc[2] = hc[3];
                hc[3] = fifo_c[src_fifo_r_ & fmask];
            }
            ++src_fifo_r_;
        };

        if (!src_primed_) {
            for (int k = 0; k < 4; ++k) pop_one_to_hist();
            src_phase_  = 0.0;
            src_primed_ = true;
        }

        for (uint32_t i = 0u; i < n_out; ++i) {
            while (src_phase_ >= 1.0) {
                pop_one_to_hist();
                src_phase_ -= 1.0;
            }
            const float mu = static_cast<float>(src_phase_);
            for (uint32_t c = 0u; c < nch; ++c) {
                const int32_t *hc = src_hist_.data() + static_cast<size_t>(c) * 4u;
                out_planar_scratch_[static_cast<size_t>(c) * n_out + i] = hermite4_i24(hc, mu);
            }
            src_phase_ += step;
        }
        st_.busy_ns.fetch_add(qpc_ns() - now, std::memory_order_relaxed);
    }

    void run_user_cb(bool has_in, bool has_out, uint32_t frames, int64_t now) {
        const uint32_t n = std::min(frames, kMaxFrames);
        if (has_out) {
            std::memset(out_planar_scratch_.data(), 0, static_cast<size_t>(actual_out_ch_) * n * sizeof(int32_t));
        }
        if (cb_) {
            cb_(has_in ? in_planar_scratch_.data() : nullptr,
                has_out ? out_planar_scratch_.data() : nullptr,
                n, now);
        }
        st_.busy_ns.fetch_add(qpc_ns() - now, std::memory_order_relaxed);
    }

    /* ------------------------------ ASIO (Full-Duplex In + Out) ------------------------------ */
    static std::atomic<Win32AudioHal *> s_self;

    static size_t sample_bytes_for_asio(long type) {
        switch (type) {
            case kAsioInt16LSB:   return 2u;
            case kAsioInt24LSB:   return 3u;
            case kAsioFloat64LSB: return 8u;
            default:              return 4u;
        }
    }

    static void read_asio(const void *src, int32_t *dst, uint32_t n, long asio_type) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        constexpr int32_t kMax24 = 8388607, kMin24 = -8388608;
        switch (asio_type) {
            case kAsioInt16LSB:
                for (uint32_t i = 0u; i < n; ++i) {
                    const int16_t s = static_cast<int16_t>(static_cast<uint16_t>(p[i * 2u]) |
                                                           static_cast<uint16_t>(static_cast<uint16_t>(p[i * 2u + 1u]) << 8));
                    dst[i] = static_cast<int32_t>(s) * 256;
                }
                break;
            case kAsioInt24LSB:
                for (uint32_t i = 0u; i < n; ++i) {
                    uint32_t u = static_cast<uint32_t>(p[i * 3u]) |
                                 (static_cast<uint32_t>(p[i * 3u + 1u]) << 8) |
                                 (static_cast<uint32_t>(p[i * 3u + 2u]) << 16);
                    if ((u & 0x00800000u) != 0u) u |= 0xFF000000u;
                    dst[i] = static_cast<int32_t>(u);
                }
                break;
            case kAsioInt32LSB:
                for (uint32_t i = 0u; i < n; ++i) {
                    dst[i] = static_cast<const int32_t *>(src)[i] >> 8;
                }
                break;
            case kAsioFloat32LSB:
                for (uint32_t i = 0u; i < n; ++i) {
                    const float sc = static_cast<const float *>(src)[i] * 8388608.0f;
                    dst[i] = sc >= 8388607.0f ? kMax24 : (sc <= -8388608.0f ? kMin24 : static_cast<int32_t>(std::lrintf(sc)));
                }
                break;
            case kAsioFloat64LSB:
                for (uint32_t i = 0u; i < n; ++i) {
                    const double sc = static_cast<const double *>(src)[i] * 8388608.0;
                    dst[i] = sc >= 8388607.0 ? kMax24 : (sc <= -8388608.0 ? kMin24 : static_cast<int32_t>(std::llround(sc)));
                }
                break;
            default:
                std::memset(dst, 0, static_cast<size_t>(n) * sizeof(int32_t));
                break;
        }
    }

    static void write_pcm(uint8_t *dst, uint32_t bytes, const int32_t *src, uint32_t n, uint32_t stride) {
        for (uint32_t i = 0u; i < n; ++i) {
            uint8_t *p = dst + static_cast<size_t>(i) * stride * bytes;
            const uint32_t v = static_cast<uint32_t>(std::clamp(src[i], -8388608, 8388607));
            if (bytes == 2u)      { p[0] = static_cast<uint8_t>(v >> 8); p[1] = static_cast<uint8_t>(v >> 16); }
            else if (bytes == 3u) { p[0] = static_cast<uint8_t>(v); p[1] = static_cast<uint8_t>(v >> 8); p[2] = static_cast<uint8_t>(v >> 16); }
            else                  { p[0] = 0u; p[1] = static_cast<uint8_t>(v); p[2] = static_cast<uint8_t>(v >> 8); p[3] = static_cast<uint8_t>(v >> 16); }
        }
    }

    static void write_asio(void *dst, const int32_t *src, uint32_t n, long asio_type, size_t sample_bytes) {
        uint8_t *p = static_cast<uint8_t *>(dst);
        switch (asio_type) {
            case kAsioInt16LSB:   write_pcm(p, 2u, src, n, 1u); break;
            case kAsioInt24LSB:   write_pcm(p, 3u, src, n, 1u); break;
            case kAsioInt32LSB:   write_pcm(p, 4u, src, n, 1u); break;
            case kAsioFloat32LSB: for (uint32_t i = 0u; i < n; ++i) static_cast<float *>(dst)[i] = static_cast<float>(src[i]) * (1.0f / 8388608.0f); break;
            case kAsioFloat64LSB: for (uint32_t i = 0u; i < n; ++i) static_cast<double *>(dst)[i] = static_cast<double>(src[i]) * (1.0 / 8388608.0); break;
            default:              std::memset(dst, 0, static_cast<size_t>(n) * sample_bytes); break;
        }
    }

    static void asio_switch(long index, AsioBool) {
        Win32AudioHal *h = s_self.load(std::memory_order_acquire);
        if (h == nullptr || !h->running_.load(std::memory_order_acquire)) return;
        const int64_t now = qpc_ns();
        const uint32_t frames = std::min(h->burst_frames_, kMaxFrames);
        h->st_.enter(now, h->period_ns());
        if (h->actual_sr_ > 0u) {
            if (h->asio_clk_t0_ns_ == 0) {
                h->asio_clk_t0_ns_ = now;
                h->asio_clk_frames_ = 0u;
            } else {
                h->asio_clk_frames_ += frames;
                const double el_s = static_cast<double>(now - h->asio_clk_t0_ns_) * 1e-9;
                if (el_s > 1.0) {
                    const double ppm = ((static_cast<double>(h->asio_clk_frames_) / static_cast<double>(h->actual_sr_)) / el_s - 1.0) * 1e6;
                    h->clk_ppm_.store(std::clamp(ppm, -5000.0, 5000.0), std::memory_order_relaxed);
                }
            }
        }

        /* 1. Capture: zero scratch first so any unmapped ASIO channel is strict digital silence (0) */
        const bool has_in  = h->actual_in_ch_ > 0u;
        const bool has_out = h->actual_out_ch_ > 0u;
        if (has_in) {
            std::memset(h->in_planar_scratch_.data(), 0, static_cast<size_t>(h->actual_in_ch_) * frames * sizeof(int32_t));
            for (const auto &b : h->asio_bufs_) {
                if (!b.isInput || b.buffers[index] == nullptr || b.channelNum < 0 ||
                    b.channelNum >= static_cast<long>(h->actual_in_ch_)) continue;
                int32_t *dst = h->in_planar_scratch_.data() + static_cast<size_t>(b.channelNum) * frames;
                read_asio(b.buffers[index], dst, frames, h->asio_in_type_);
            }
        }

        /* 2. Full-duplex RT callback */
        h->run_user_cb(has_in, has_out, frames, now);

        /* 3. Render: convert 24-bit planar scratch into all ASIO output buffers */
        if (has_out) {
            for (const auto &b : h->asio_bufs_) {
                if (b.isInput || b.buffers[index] == nullptr) continue;
                if (h->cfg_.silent_output || b.channelNum < 0 || b.channelNum >= static_cast<long>(h->actual_out_ch_)) {
                    std::memset(b.buffers[index], 0, static_cast<size_t>(frames) * h->asio_out_sample_bytes_);
                    continue;
                }
                const int32_t *src = h->out_planar_scratch_.data() + static_cast<size_t>(b.channelNum) * frames;
                write_asio(b.buffers[index], src, frames, h->asio_out_type_, h->asio_out_sample_bytes_);
            }
        }
        if (h->asio_ready_) h->asio_->outputReady();
    }

    static AsioTime *asio_switch_ti(AsioTime *p, long index, AsioBool d) {
        asio_switch(index, d);
        return p;
    }
    static void asio_rate_changed(double) {}
    static long asio_message(long selector, long value, void *, double *) {
        switch (selector) {
            case 1:  return (value == 1 || value == 2 || value == 15) ? 1 : 0;
            case 2:  return 2;
            case 15: {
                Win32AudioHal *h = s_self.load(std::memory_order_acquire);
                if (h != nullptr) h->st_.xruns.fetch_add(1u, std::memory_order_relaxed);
                return 1;
            }
            default: return 0;
        }
    }

    bool open_asio() {
        for (const auto &d : list_asio_drivers()) {
            if (cfg_.device.empty() &&
                (d.name.find("CrossLink") != std::string::npos || d.name.find("LanVid") != std::string::npos)) {
                continue; /* Never self-loop into our own virtual ASIO bus when picking default physical ASIO! */
            }
            if (!cfg_.device.empty() && d.name.find(cfg_.device) == std::string::npos) continue;
            if (try_asio(d)) return true;
        }
        return false;
    }

    bool try_asio(const AsioDriver &d) {
        Win32AudioHal *expected = nullptr;
        if (!s_self.compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
            return false; /* Another in-proc ASIO instance is already active */
        }
        if (FAILED(CoCreateInstance(d.clsid, nullptr, CLSCTX_INPROC_SERVER, d.clsid,
                                    reinterpret_cast<void **>(&asio_))) || asio_ == nullptr) {
            asio_ = nullptr;
            s_self.store(nullptr, std::memory_order_release);
            return false;
        }
        long nin = 0, nout = 0, mn = 0, mx = 0, pref = 0, gran = 0;
        double sr = 0.0;
        bool ok = asio_->init(GetDesktopWindow()) != 0 &&
                  asio_->getChannels(&nin, &nout) == 0 &&
                  asio_->getBufferSize(&mn, &mx, &pref, &gran) == 0 &&
                  pref > 0;
        if (ok) {
            if (cfg_.sample_rate_hz > 0u && asio_->getSampleRate(&sr) == 0) {
                const double want_sr = static_cast<double>(cfg_.sample_rate_hz);
                if (std::fabs(sr - want_sr) > 1.0 && asio_->canSampleRate(want_sr) == 0) {
                    (void)asio_->setSampleRate(want_sr);
                }
            }
            ok = asio_->getSampleRate(&sr) == 0 && sr > 0.0;
        }
        if (ok) {
            long want_in  = (req_in_ch_ > 0u && nin > 0)   ? std::min<long>(nin,  static_cast<long>(req_in_ch_))  : 0;
            long want_out = (req_out_ch_ > 0u && nout > 0) ? std::min<long>(nout, static_cast<long>(req_out_ch_)) : 0;
            if (cfg_.silent_output && want_in > 0 && !cfg_.enable_output) want_out = 0;
            if (want_in == 0 && want_out == 0) {
                if (nout > 0) want_out = std::min<long>(nout, static_cast<long>( std::max<uint16_t>(cfg_.channels, 2u) ));
                else if (nin > 0) want_in = std::min<long>(nin, static_cast<long>( std::max<uint16_t>(cfg_.channels, 2u) ));
            }

            asio_bufs_.clear();
            asio_bufs_.reserve(static_cast<size_t>(want_in + want_out));
            for (long c = 0; c < want_in; ++c)  asio_bufs_.push_back(AsioBufferInfo{ 1, c, { nullptr, nullptr } });
            for (long c = 0; c < want_out; ++c) asio_bufs_.push_back(AsioBufferInfo{ 0, c, { nullptr, nullptr } });

            if (want_in > 0) {
                AsioChannelInfo ci{};
                ci.channel = 0; ci.isInput = 1;
                ok = ok && (asio_->getChannelInfo(&ci) == 0);
                asio_in_type_ = ci.type;
            }
            if (want_out > 0) {
                AsioChannelInfo co{};
                co.channel = 0; co.isInput = 0;
                ok = ok && (asio_->getChannelInfo(&co) == 0);
                asio_out_type_         = co.type;
                asio_out_sample_bytes_ = sample_bytes_for_asio(co.type);
            }

            actual_in_ch_  = static_cast<uint16_t>(want_in);
            actual_out_ch_ = static_cast<uint16_t>(want_out);
            const size_t need_ch = static_cast<size_t>(std::max(actual_in_ch_, actual_out_ch_));
            if (in_planar_scratch_.size() < need_ch * kMaxFrames)  in_planar_scratch_.assign(need_ch * kMaxFrames, 0);
            if (out_planar_scratch_.size() < need_ch * kMaxFrames) out_planar_scratch_.assign(need_ch * kMaxFrames, 0);

            long chosen_buf = pref;
            if (cfg_.frames_per_callback >= 32u && mn > 0 && mx >= mn) {
                const long req_b = static_cast<long>(cfg_.frames_per_callback);
                if (req_b >= mn && req_b <= mx && (gran == 0 || (gran < 0 && (req_b & (req_b - 1)) == 0) || (gran > 0 && ((req_b - mn) % gran) == 0))) {
                    chosen_buf = req_b;
                }
            }
            burst_frames_ = static_cast<uint32_t>(chosen_buf);
            cap_frames_   = burst_frames_ * 2u;
            actual_sr_    = static_cast<uint32_t>(sr + 0.5);
            dev_name_     = d.name + " [" + std::to_string(actual_in_ch_) + "in/" + std::to_string(actual_out_ch_) + "out]";
            asio_cbs_     = AsioCallbacks{ &asio_switch, &asio_rate_changed, &asio_message, &asio_switch_ti };
            ok = ok && (want_in + want_out) > 0 &&
                 asio_->createBuffers(asio_bufs_.data(), want_in + want_out, chosen_buf, &asio_cbs_) == 0;
            if (ok) {
                asio_buffers_ = true;
                asio_ready_   = asio_->outputReady() == 0;
            }
        }
        if (!ok) {
            char msg[256] = {};
            asio_->getErrorMessage(msg);
            std::fprintf(stderr, "ASIO '%s' unavailable: %s\n", d.name.c_str(), msg);
            asio_->Release();
            asio_ = nullptr;
            s_self.store(nullptr, std::memory_order_release);
        }
        return ok;
    }

    /* ----------------------------- WASAPI (2..64 ch Exclusive + Full-Duplex) ----------------------------- */
    IMMDevice *find_endpoint(EDataFlow flow) {
        IMMDeviceEnumerator *en = make_enumerator();
        if (en == nullptr) return nullptr;
        IMMDevice *dev = nullptr;
        if (cfg_.device.empty()) {
            en->GetDefaultAudioEndpoint(flow, eConsole, &dev);
        } else {
            IMMDeviceCollection *col = nullptr;
            UINT n = 0;
            if (SUCCEEDED(en->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &col))) {
                col->GetCount(&n);
                for (UINT i = 0; i < n && dev == nullptr; ++i) {
                    IMMDevice *d = nullptr;
                    if (FAILED(col->Item(i, &d))) continue;
                    if (friendly_name(d).find(cfg_.device) != std::string::npos) dev = d;
                    else d->Release();
                }
                col->Release();
            }
        }
        en->Release();
        if (dev != nullptr && dev_name_.empty()) dev_name_ = friendly_name(dev);
        return dev;
    }

    bool finish_wasapi_render() {
        event_     = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        arm_event_ = CreateEventW(nullptr, TRUE, !cfg_.defer_dma_start, nullptr);
        UINT32 bf = 0;
        if (FAILED(client_->SetEventHandle(event_)) || FAILED(client_->GetBufferSize(&bf))) return false;
        cap_frames_ = bf;
        clk_p0_ = clk_q0_ = 0u;
        if (FAILED(client_->GetService(__uuidof(IAudioClock), reinterpret_cast<void **>(&clock_)))) clock_ = nullptr;
        if (clock_ != nullptr && (FAILED(clock_->GetFrequency(&clk_f_)) || clk_f_ == 0u)) { clock_->Release(); clock_ = nullptr; }
        return SUCCEEDED(client_->GetService(__uuidof(IAudioRenderClient), reinterpret_cast<void **>(&render_client_)));
    }

    void try_open_wasapi_capture_companion(bool exclusive) {
        if (req_in_ch_ == 0u) return;
        IMMDevice *cdev = find_endpoint(eCapture);
        if (cdev == nullptr) return;

        if (!exclusive) {
            IAudioClient *cc = nullptr;
            WAVEFORMATEX *cf = nullptr;
            if (SUCCEEDED(cdev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void **>(&cc))) &&
                SUCCEEDED(cc->GetMixFormat(&cf)) && cf != nullptr && cf->nSamplesPerSec == actual_sr_) {
                bool is_fl = (cf->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
                if (cf->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
                    const auto *x = reinterpret_cast<const WAVEFORMATEXTENSIBLE *>(cf);
                    is_fl = IsEqualGUID(x->SubFormat, kSubformatFloat) != 0;
                }
                if (SUCCEEDED(cc->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 200000, 0, cf, nullptr)) &&
                    SUCCEEDED(cc->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void **>(&capture_client_)))) {
                    cap_client_   = cc;
                    cap_channels_ = std::min<uint32_t>(cf->nChannels, 64u);
                    actual_in_ch_ = static_cast<uint16_t>(std::min<uint32_t>(cap_channels_, req_in_ch_));
                    cap_float32_  = is_fl && cf->wBitsPerSample == 32u;
                    cap_pcm_bytes_ = cf->wBitsPerSample / 8u;
                    cc = nullptr;
                }
            }
            if (cf != nullptr) CoTaskMemFree(cf);
            if (cc != nullptr) cc->Release();
            cdev->Release();
            return;
        }

        /* Exclusive capture negotiation (2..64 ch) matching actual_sr_ */
        const uint16_t cands[] = { req_in_ch_, 64u, 32u, 24u, 16u, 12u, 8u, 6u, 4u, 2u };
        struct Fmt { WORD bits, valid; bool flt; };
        const Fmt ftries[] = { { 32, 24, false }, { 32, 32, true }, { 32, 32, false }, { 24, 24, false }, { 16, 16, false } };
        for (uint16_t ch : cands) {
            if (ch < 2u || ch > 64u) continue;
            for (const auto &f : ftries) {
                for (int m_try = 0; m_try < 2; ++m_try) {
                    WAVEFORMATEXTENSIBLE w{};
                    w.Format.wFormatTag      = WAVE_FORMAT_EXTENSIBLE;
                    w.Format.nChannels       = ch;
                    w.Format.nSamplesPerSec  = actual_sr_;
                    w.Format.wBitsPerSample  = f.bits;
                    w.Format.nBlockAlign     = static_cast<WORD>(ch * (f.bits / 8u));
                    w.Format.nAvgBytesPerSec = w.Format.nSamplesPerSec * w.Format.nBlockAlign;
                    w.Format.cbSize          = 22;
                    w.Samples.wValidBitsPerSample = f.valid;
                    w.dwChannelMask          = (m_try == 0) ? default_channel_mask(ch) : (ch <= 18u ? ((1u << ch) - 1u) : 0u);
                    w.SubFormat              = f.flt ? kSubformatFloat : kSubformatPcm;

                    IAudioClient *cc = nullptr;
                    if (FAILED(cdev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void **>(&cc)))) break;
                    if (cc->IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, &w.Format, nullptr) == S_OK) {
                        REFERENCE_TIME def_p = 0, min_p = 0;
                        cc->GetDevicePeriod(&def_p, &min_p);
                        const REFERENCE_TIME per = (def_p > min_p * 2) ? def_p : (min_p * 2);
                        if (SUCCEEDED(cc->Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, 0, per, per, &w.Format, nullptr)) &&
                            SUCCEEDED(cc->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void **>(&capture_client_)))) {
                            cap_client_    = cc;
                            cap_channels_  = ch;
                            actual_in_ch_  = std::min<uint16_t>(ch, req_in_ch_);
                            cap_float32_   = f.flt;
                            cap_pcm_bytes_ = f.bits / 8u;
                            cdev->Release();
                            return;
                        }
                    }
                    cc->Release();
                }
            }
        }
        cdev->Release();
    }

    bool open_wasapi_shared() {
        IMMDevice *dev = find_endpoint(eRender);
        if (dev == nullptr) return false;
        IAudioClient3 *c3 = nullptr;
        const HRESULT hr_act = dev->Activate(__uuidof(IAudioClient3), CLSCTX_ALL, nullptr, reinterpret_cast<void **>(&c3));
        dev->Release();
        if (FAILED(hr_act) || c3 == nullptr) return false;
        client_ = c3;

        WAVEFORMATEX *fmt = nullptr;
        if (FAILED(c3->GetMixFormat(&fmt)) || fmt == nullptr) return false;
        UINT32 def_p = 0, fund_p = 0, min_p = 0, max_p = 0;
        HRESULT hr = c3->GetSharedModeEnginePeriod(fmt, &def_p, &fund_p, &min_p, &max_p);
        if (SUCCEEDED(hr)) hr = c3->InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK, min_p, fmt, nullptr);
        actual_sr_     = fmt->nSamplesPerSec;
        fmt_channels_  = fmt->nChannels;
        actual_out_ch_ = (req_out_ch_ > 0u) ? static_cast<uint16_t>(std::min<uint32_t>(fmt_channels_, req_out_ch_)) : 0u;
        block_align_   = fmt->nBlockAlign;
        bool is_fl     = (fmt->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
        if (fmt->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
            const auto *x = reinterpret_cast<const WAVEFORMATEXTENSIBLE *>(fmt);
            is_fl = IsEqualGUID(x->SubFormat, kSubformatFloat) != 0;
        }
        fmt_float32_   = is_fl && fmt->wBitsPerSample == 32u;
        pcm_bytes_     = fmt->wBitsPerSample / 8u;
        burst_frames_  = min_p;
        CoTaskMemFree(fmt);
        if (FAILED(hr)) {
            std::fprintf(stderr, "WASAPI shared init failed: 0x%08lx\n", static_cast<unsigned long>(hr));
            return false;
        }
        if (!finish_wasapi_render()) return false;
        try_open_wasapi_capture_companion(false);
        return true;
    }

    bool open_wasapi_exclusive() {
        IMMDevice *dev = find_endpoint(eRender);
        if (dev == nullptr) return false;

        /* Negotiate multichannel WAVEFORMATEXTENSIBLE (2..64 channels) @ 48 / 96 kHz */
        const uint16_t want = std::clamp<uint16_t>(req_out_ch_ > 0u ? req_out_ch_ : cfg_.channels, 2u, 64u);
        const uint16_t ch_candidates[] = { want, 64u, 32u, 24u, 16u, 12u, 8u, 6u, 4u, 2u };
        std::vector<uint16_t> unique_chs;
        unique_chs.reserve(10u);
        for (uint16_t c : ch_candidates) {
            if (c >= 2u && c <= 64u && std::find(unique_chs.begin(), unique_chs.end(), c) == unique_chs.end()) {
                unique_chs.push_back(c);
            }
        }

        struct Fmt { WORD bits, valid; bool flt; };
        const Fmt tries[] = {
            { 32, 24, false },
            { 32, 32, true  },
            { 32, 32, false },
            { 24, 24, false },
            { 16, 16, false }
        };

        HRESULT hr = E_FAIL;
        for (uint16_t ch : unique_chs) {
            for (const auto &f : tries) {
                const DWORD m0 = default_channel_mask(ch);
                const DWORD m1 = (ch <= 18u) ? ((1u << ch) - 1u) : 0u;
                const DWORD masks[2] = { m0, m1 };
                const int n_masks = (m0 == m1) ? 1 : 2;

                for (int mi = 0; mi < n_masks && hr != S_OK; ++mi) {
                    WAVEFORMATEXTENSIBLE w{};
                    w.Format.wFormatTag      = WAVE_FORMAT_EXTENSIBLE;
                    w.Format.nChannels       = ch;
                    w.Format.nSamplesPerSec  = cfg_.sample_rate_hz;
                    w.Format.wBitsPerSample  = f.bits;
                    w.Format.nBlockAlign     = static_cast<WORD>(ch * (f.bits / 8u));
                    w.Format.nAvgBytesPerSec = w.Format.nSamplesPerSec * w.Format.nBlockAlign;
                    w.Format.cbSize          = 22;
                    w.Samples.wValidBitsPerSample = f.valid;
                    w.dwChannelMask          = masks[mi];
                    w.SubFormat              = f.flt ? kSubformatFloat : kSubformatPcm;

                    REFERENCE_TIME period = 0, min_period = 0;
                    for (int attempt = 0; attempt < 2; ++attempt) {
                        if (client_ != nullptr) { client_->Release(); client_ = nullptr; }
                        hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void **>(&client_));
                        if (FAILED(hr)) break;
                        if (attempt == 0) {
                            hr = client_->IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, &w.Format, nullptr);
                            if (hr != S_OK) break;
                            client_->GetDevicePeriod(nullptr, &min_period);
                            period = min_period;
                            if (cfg_.frames_per_callback >= 32u) {
                                const REFERENCE_TIME req_rt = static_cast<REFERENCE_TIME>(
                                    10000000.0 * cfg_.frames_per_callback / cfg_.sample_rate_hz + 0.5);
                                if (req_rt > period) period = req_rt;
                            }
                        }
                        hr = client_->Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                                                 period, period, &w.Format, nullptr);
                        if (hr != AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED) break;
                        UINT32 aligned = 0;
                        client_->GetBufferSize(&aligned);
                        period = static_cast<REFERENCE_TIME>(10000000.0 * aligned / cfg_.sample_rate_hz + 0.5);
                    }
                    if (hr == S_OK) {
                        actual_sr_     = cfg_.sample_rate_hz;
                        fmt_channels_  = ch;
                        actual_out_ch_ = (req_out_ch_ > 0u) ? std::min<uint16_t>(ch, req_out_ch_) : 0u;
                        block_align_   = w.Format.nBlockAlign;
                        fmt_float32_   = f.flt;
                        pcm_bytes_     = f.bits / 8u;
                        break;
                    }
                }
                if (hr == S_OK) break;
            }
            if (hr == S_OK) break;
        }
        dev->Release();
        if (hr != S_OK) {
            std::fprintf(stderr, "WASAPI exclusive init failed on '%s': 0x%08lx\n", dev_name_.c_str(),
                         static_cast<unsigned long>(hr));
            return false;
        }
        if (!finish_wasapi_render()) return false;
        burst_frames_ = cap_frames_;
        try_open_wasapi_capture_companion(true);
        return true;
    }

    void prefill_wasapi_render() {
        if (render_client_ == nullptr || cap_frames_ == 0u) return;
        UINT32 fill_n = cap_frames_;
        if (mode_ != Mode::WasapiExclusive) {
            UINT32 pad = 0u;
            if (SUCCEEDED(client_->GetCurrentPadding(&pad)) && cap_frames_ > pad) fill_n = cap_frames_ - pad;
        }
        BYTE *p = nullptr;
        if (fill_n > 0u && SUCCEEDED(render_client_->GetBuffer(fill_n, &p))) {
            if (p != nullptr) std::memset(p, 0, static_cast<size_t>(fill_n) * block_align_);
            (void)render_client_->ReleaseBuffer(fill_n, AUDCLNT_BUFFERFLAGS_SILENT);
        }
    }

    bool start_wasapi_clients() {
        bool ok = true;
        if (cap_client_ != nullptr && !cap_started_.load(std::memory_order_acquire)) {
            if (SUCCEEDED(cap_client_->Start())) cap_started_.store(true, std::memory_order_release);
        }
        if (client_ != nullptr && !wasapi_started_.load(std::memory_order_acquire)) {
            ok = SUCCEEDED(client_->Start());
            if (ok) wasapi_started_.store(true, std::memory_order_release);
        }
        return ok;
    }

    void drain_wasapi_capture(uint32_t want_frames) {
        if (capture_client_ == nullptr || actual_in_ch_ == 0u) return;
        const uint32_t target = std::min(want_frames, kMaxFrames);
        uint32_t collected = 0u;
        UINT32 pkt_sz = 0u;
        constexpr int32_t kMax24 = 8388607, kMin24 = -8388608;

        while (collected < target && SUCCEEDED(capture_client_->GetNextPacketSize(&pkt_sz)) && pkt_sz > 0u) {
            BYTE *data = nullptr;
            UINT32 fr = 0u;
            DWORD flags = 0u;
            if (FAILED(capture_client_->GetBuffer(&data, &fr, &flags, nullptr, nullptr))) break;
            const uint32_t copy_n = std::min(fr, target - collected);
            const bool silent = ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0u) || (data == nullptr);
            for (uint32_t c = 0u; c < actual_in_ch_; ++c) {
                int32_t *dst = in_planar_scratch_.data() + static_cast<size_t>(c) * target + collected;
                if (silent || c >= cap_channels_) {
                    std::memset(dst, 0, static_cast<size_t>(copy_n) * sizeof(int32_t));
                    continue;
                }
                for (uint32_t i = 0u; i < copy_n; ++i) {
                    const size_t idx = static_cast<size_t>(i) * cap_channels_ + c;
                    int32_t v = 0;
                    if (cap_float32_) {
                        const float s = reinterpret_cast<const float *>(data)[idx];
                        if (!std::isfinite(s)) {
                            v = 0;
                        } else {
                            const float sc = std::clamp(s, -1.0f, 1.0f) * 8388608.0f;
                            v = sc >= 8388607.0f ? kMax24 : (sc <= -8388608.0f ? kMin24 : static_cast<int32_t>(std::lrintf(sc)));
                        }
                    } else if (cap_pcm_bytes_ == 2u) {
                        v = static_cast<int32_t>(reinterpret_cast<const int16_t *>(data)[idx]) * 256;
                    } else if (cap_pcm_bytes_ == 3u) {
                        const uint8_t *bp = data + idx * 3u;
                        uint32_t u = static_cast<uint32_t>(bp[0]) | (static_cast<uint32_t>(bp[1]) << 8) | (static_cast<uint32_t>(bp[2]) << 16);
                        if ((u & 0x00800000u) != 0u) u |= 0xFF000000u;
                        v = static_cast<int32_t>(u);
                    } else {
                        v = reinterpret_cast<const int32_t *>(data)[idx] >> 8;
                    }
                    dst[i] = v;
                }
            }
            (void)capture_client_->ReleaseBuffer(fr);
            collected += copy_n;
        }
        if (collected < target) {
            for (uint32_t c = 0u; c < actual_in_ch_; ++c) {
                std::memset(in_planar_scratch_.data() + static_cast<size_t>(c) * target + collected, 0,
                            static_cast<size_t>(target - collected) * sizeof(int32_t));
            }
        }
    }

    void wasapi_loop() {
        struct MmTimerGuard {
            MmTimerGuard() { timeBeginPeriod(1); }
            ~MmTimerGuard() { timeEndPeriod(1); }
        } timer_guard;
        DWORD task_idx = 0;
        HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_idx);
        if (mmcss != nullptr) AvSetMmThreadPriority(mmcss, AVRT_PRIORITY_CRITICAL);
        const bool excl = mode_ == Mode::WasapiExclusive;

        thread_ready_.store(true, std::memory_order_release);

        if (cfg_.defer_dma_start && !dma_armed_.load(std::memory_order_acquire)) {
            while (running_.load(std::memory_order_acquire) && !dma_armed_.load(std::memory_order_acquire)) {
                if (arm_event_ != nullptr) (void)WaitForSingleObject(arm_event_, 50);
                else Sleep(1);
            }
            if (running_.load(std::memory_order_acquire)) {
                prefill_wasapi_render();
                if (event_ != nullptr) ResetEvent(event_);
                st_.reset_clock();
                (void)start_wasapi_clients();
            }
        }

        while (running_.load(std::memory_order_acquire)) {
            if (WaitForSingleObject(event_, 100) != WAIT_OBJECT_0) {
                if (wasapi_started_.load(std::memory_order_acquire)) {
                    st_.xruns.fetch_add(1u, std::memory_order_relaxed);
                }
                continue;
            }
            if (!running_.load(std::memory_order_acquire)) break;
            const int64_t now = qpc_ns();

            UINT32 frames = cap_frames_;
            if (!excl) {
                UINT32 padding = 0;
                client_->GetCurrentPadding(&padding);
                frames = (cap_frames_ > padding) ? (cap_frames_ - padding) : 0u;
                if (frames == 0u) continue;
            }
            frames = std::min<UINT32>(frames, kMaxFrames);
            BYTE *dst = nullptr;
            const HRESULT hb = render_client_->GetBuffer(frames, &dst);
            if (FAILED(hb) || dst == nullptr) {
                denied_.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            st_.enter(now, period_ns());

            const bool has_in  = (capture_client_ != nullptr && actual_in_ch_ > 0u);
            const bool has_out = (actual_out_ch_ > 0u);
            const bool need_out_src = has_out && !excl && cfg_.sample_rate_hz > 0u && actual_sr_ > 0u && actual_sr_ != cfg_.sample_rate_hz;
            if (has_in) drain_wasapi_capture(frames);
            if (need_out_src) {
                run_user_cb_resampled_out(has_in, frames, now);
            } else {
                run_user_cb(has_in, has_out, frames, now);
            }

            if (clock_ != nullptr) {
                UINT64 pos = 0, q = 0;
                if (SUCCEEDED(clock_->GetPosition(&pos, &q)) && pos > 0u) {
                    if (clk_p0_ == 0u) { clk_p0_ = pos; clk_q0_ = q; }
                    else if (q > clk_q0_) {
                        const double el = static_cast<double>(q - clk_q0_) * 1e-7;
                        if (el > 1.0) {
                            clk_ppm_.store(std::clamp((static_cast<double>(pos - clk_p0_) / static_cast<double>(clk_f_) / el - 1.0) * 1e6, -5000.0, 5000.0),
                                           std::memory_order_relaxed);
                        }
                    }
                }
            }

            DWORD flags = 0;
            if (cfg_.silent_output || !has_out || (!fmt_float32_ && !excl && pcm_bytes_ == 0u)) {
                flags = AUDCLNT_BUFFERFLAGS_SILENT;
            } else if (!fmt_float32_) {
                std::memset(dst, 0, static_cast<size_t>(frames) * block_align_);
                for (uint32_t c = 0u; c < fmt_channels_ && c < actual_out_ch_; ++c) {
                    write_pcm(dst + static_cast<size_t>(c) * pcm_bytes_, pcm_bytes_,
                              out_planar_scratch_.data() + static_cast<size_t>(c) * frames,
                              frames, fmt_channels_);
                }
            } else {
                float *out = reinterpret_cast<float *>(dst);
                constexpr float kInv24 = 1.0f / 8388608.0f;
                for (uint32_t i = 0u; i < frames; ++i) {
                    for (uint32_t c = 0u; c < fmt_channels_; ++c) {
                        out[i * fmt_channels_ + c] = (c < actual_out_ch_)
                            ? static_cast<float>(out_planar_scratch_[static_cast<size_t>(c) * frames + i]) * kInv24 : 0.0f;
                    }
                }
            }
            render_client_->ReleaseBuffer(frames, flags);
        }
        if (mmcss != nullptr) AvRevertMmThreadCharacteristics(mmcss);
    }

    HalConfig                   cfg_{};
    HalCallback                 cb_;
    uint16_t                    req_in_ch_ = 0u;
    uint16_t                    req_out_ch_ = 2u;
    uint16_t                    actual_in_ch_ = 0u;
    uint16_t                    actual_out_ch_ = 0u;
    std::atomic<bool>           running_{false};
    std::atomic<bool>           thread_ready_{false};
    std::atomic<bool>           dma_armed_{true};
    std::atomic<bool>           wasapi_started_{false};
    std::atomic<bool>           cap_started_{false};
    bool                        asio_deferred_start_pending_ = false;
    Mode                        mode_ = Mode::None;
    bool                        com_ok_ = false;
    std::string                 dev_name_;
    IASIO                      *asio_ = nullptr;
    bool                        asio_buffers_ = false;
    bool                        asio_ready_ = false;
    size_t                      asio_out_sample_bytes_ = 4u;
    long                        asio_in_type_ = kAsioInt32LSB;
    long                        asio_out_type_ = kAsioInt32LSB;
    uint32_t                    pcm_bytes_ = 4u;
    std::vector<AsioBufferInfo> asio_bufs_;
    AsioCallbacks               asio_cbs_{};
    IAudioClient               *client_ = nullptr;
    IAudioRenderClient         *render_client_ = nullptr;
    IAudioClient               *cap_client_ = nullptr;
    IAudioCaptureClient        *capture_client_ = nullptr;
    uint32_t                    cap_channels_ = 0u;
    uint32_t                    cap_pcm_bytes_ = 4u;
    bool                        cap_float32_ = false;
    IAudioClock                *clock_ = nullptr;
    UINT64                      clk_f_ = 1u, clk_p0_ = 0u, clk_q0_ = 0u;
    std::atomic<double>         clk_ppm_{0.0};
    std::atomic<uint64_t>       denied_{0u};
    HANDLE                      event_ = nullptr;
    HANDLE                      arm_event_ = nullptr;
    std::thread                 wasapi_thread_;
    uint32_t                    actual_sr_ = 48000u;
    uint32_t                    burst_frames_ = 48u;
    uint32_t                    cap_frames_ = 0u;
    uint32_t                    fmt_channels_ = 2u;
    uint32_t                    block_align_ = 8u;
    bool                        fmt_float32_ = false;
    CbStats                     st_;
    std::vector<int32_t>        in_planar_scratch_;
    std::vector<int32_t>        out_planar_scratch_;
    std::vector<int32_t>        src_cb_scratch_;
    std::vector<int32_t>        src_fifo_;
    std::vector<int32_t>        src_hist_;
    uint32_t                    src_fifo_r_ = 0u;
    uint32_t                    src_fifo_w_ = 0u;
    double                      src_phase_  = 0.0;
    bool                        src_primed_ = false;
    int64_t                     asio_clk_t0_ns_ = 0;
    uint64_t                    asio_clk_frames_ = 0u;
};

std::atomic<Win32AudioHal *> Win32AudioHal::s_self{nullptr};

} /* namespace */

std::unique_ptr<IAudioHal> create_platform_hal() {
    return std::make_unique<Win32AudioHal>();
}

std::string win32_audio_inventory() {
    std::string out;
    const bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED));
    for (const auto &d : list_asio_drivers()) out += "ASIO    " + d.name + "\n";
    if (IMMDeviceEnumerator *en = make_enumerator()) {
        for (const EDataFlow flow : { eRender, eCapture }) {
            IMMDevice *def = nullptr;
            en->GetDefaultAudioEndpoint(flow, eConsole, &def);
            const std::string def_name = def != nullptr ? friendly_name(def) : "";
            if (def != nullptr) def->Release();
            IMMDeviceCollection *col = nullptr;
            if (FAILED(en->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &col))) continue;
            UINT n = 0;
            col->GetCount(&n);
            for (UINT i = 0; i < n; ++i) {
                IMMDevice *d = nullptr;
                if (FAILED(col->Item(i, &d))) continue;
                const std::string nm = friendly_name(d);
                out += (flow == eRender ? "RENDER  " : "CAPTURE ") + nm;
                IAudioClient3 *c = nullptr;
                if (SUCCEEDED(d->Activate(__uuidof(IAudioClient3), CLSCTX_ALL, nullptr, reinterpret_cast<void **>(&c)))) {
                    WAVEFORMATEX *f = nullptr;
                    REFERENCE_TIME mp = 0;
                    UINT32 a = 0, b = 0, mn = 0, mx = 0;
                    c->GetDevicePeriod(nullptr, &mp);
                    if (SUCCEEDED(c->GetMixFormat(&f)) && f != nullptr) {
                        c->GetSharedModeEnginePeriod(f, &a, &b, &mn, &mx);
                        char t[128];
                        std::snprintf(t, sizeof(t), " | %lu Hz %uch, shared min %u smp, excl min %.2f ms",
                                      f->nSamplesPerSec, f->nChannels, mn, static_cast<double>(mp) / 10000.0);
                        out += t;
                        CoTaskMemFree(f);
                    }
                    c->Release();
                }
                out += (nm == def_name) ? " [DEFAULT]\n" : "\n";
                d->Release();
            }
            col->Release();
        }
        en->Release();
    }
    if (com) CoUninitialize();
    return out;
}

} /* namespace ulac::hal */
#endif /* _WIN32 */
