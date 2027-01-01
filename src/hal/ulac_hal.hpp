#ifndef ULAC_HAL_HPP
#define ULAC_HAL_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ulac::hal {

struct HalConfig {
    uint32_t    sample_rate_hz = 48000u;
    uint16_t    channels = 2u;
    uint16_t    frames_per_callback = 48u; /* 24, 32, 48, 64, 96, 128, 192 */
    bool        enable_input = false;
    bool        enable_output = true;
    bool        prefer_exclusive = false;  /* AAudio Exclusive MMAP / WASAPI Exclusive / ASIO */
    bool        silent_output = false;     /* Output silence to speakers while keeping live RT callback */
    std::string backend;                   /* Windows: "", "asio", "wasapi-shared", "wasapi-exclusive" */
    std::string device;                    /* Windows: case-sensitive substring of the driver / endpoint name */
    uint16_t    input_channels = 0u;       /* 0 = use `channels` when enable_input is true */
    uint16_t    output_channels = 0u;      /* 0 = use `channels` when enable_output is true */
    bool        defer_dma_start = false;   /* v1.9.0: pre-fill buffers on start(), wait for trigger_armed_start() */
};

struct HalTelemetry {
    std::string backend_name;
    std::string sharing_mode;     /* e.g. "EXCLUSIVE_MMAP", "SHARED", "HALOutput", "ASIO_DMA_DIRECT" */
    bool        is_mmap_exclusive;
    uint32_t    actual_sample_rate;
    uint32_t    frames_per_burst;
    uint32_t    buffer_capacity_frames;
    uint64_t    callback_count;
    uint64_t    xrun_count;
    uint32_t    cb_jitter_p50_us;
    uint32_t    cb_jitter_p99_us;
    double      avg_dsp_in_cb_us;
    double      device_clock_ppm;  /* hardware position vs the OS clock; 0 = not measured */
    uint64_t    buffer_denied;     /* callbacks skipped because the endpoint had no room */
    uint16_t    actual_input_channels;
    uint16_t    actual_output_channels;
};

/*
 * Real-time audio callback:
 *   - in_planar:  captured 24-bit-in-int32_t planar audio (nullptr if output-only)
 *   - out_planar: playback 24-bit-in-int32_t planar audio (nullptr if input-only)
 *   - frames:     actual frames in this hardware callback
 *   - pts_ns:     hardware capture/playout monotonic timestamp in nanoseconds
 */
using HalCallback = std::function<void(
    const int32_t *in_planar,
    int32_t       *out_planar,
    uint32_t       frames,
    int64_t        pts_ns
)>;

class IAudioHal {
public:
    virtual ~IAudioHal() = default;
    virtual bool         open(const HalConfig &cfg, HalCallback cb) = 0;
    virtual bool         start() = 0;
    virtual void         trigger_armed_start() {} /* v1.9.0: kicks deferred DMA once upper ring is primed */
    virtual void         stop() = 0;
    virtual void         close() = 0;
    virtual HalTelemetry telemetry() const = 0;
    /* Zero-allocation RT-safe scalar accessors (rt_alloc == 0, 0 std::sort on audio threads!) */
    virtual uint32_t     fast_burst_frames() const { return telemetry().frames_per_burst; }
    virtual double       fast_clock_ppm() const { return telemetry().device_clock_ppm; }
    virtual uint64_t     fast_xruns() const { return telemetry().xrun_count; }
};

std::unique_ptr<IAudioHal> create_platform_hal();

#ifdef _WIN32
/* Registry ASIO drivers + active WASAPI render/capture endpoints, human-readable */
std::string win32_audio_inventory();
#endif

} /* namespace ulac::hal */

#endif /* ULAC_HAL_HPP */
