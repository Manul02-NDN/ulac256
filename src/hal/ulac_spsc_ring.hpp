#ifndef ULAC_HAL_SPSC_RING_HPP
#define ULAC_HAL_SPSC_RING_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ulac::hal {

/*
 * Lock-Free Single-Producer Single-Consumer (SPSC) RingBuffer for RT Audio Callbacks.
 * Zero heap allocations, zero locks, acquire/release memory ordering.
 */
template <typename T, size_t CapacityPow2>
class SpscRingBuffer {
    static_assert((CapacityPow2 & (CapacityPow2 - 1u)) == 0u, "CapacityPow2 must be power of 2");

public:
    SpscRingBuffer() : head_(0u), tail_(0u) {}

    void reset() {
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
    }

    size_t size() const {
        const size_t t = tail_.load(std::memory_order_acquire);
        const size_t h = head_.load(std::memory_order_acquire);
        return h - t;
    }

    size_t write(const T *src, size_t count) {
        const size_t h = head_.load(std::memory_order_relaxed);
        const size_t t = tail_.load(std::memory_order_acquire);
        const size_t avail = CapacityPow2 - (h - t);
        if (count > avail) count = avail;
        if (count == 0u) return 0u;

        const size_t idx   = h & kMask;
        const size_t first = (count <= CapacityPow2 - idx) ? count : (CapacityPow2 - idx);
        std::memcpy(buf_ + idx, src, first * sizeof(T));
        if (count > first) {
            std::memcpy(buf_, src + first, (count - first) * sizeof(T));
        }
        head_.store(h + count, std::memory_order_release);
        return count;
    }

    size_t read(T *dst, size_t count) {
        const size_t t = tail_.load(std::memory_order_relaxed);
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t avail = h - t;
        if (count > avail) count = avail;
        if (count == 0u) return 0u;

        const size_t idx   = t & kMask;
        const size_t first = (count <= CapacityPow2 - idx) ? count : (CapacityPow2 - idx);
        std::memcpy(dst, buf_ + idx, first * sizeof(T));
        if (count > first) {
            std::memcpy(dst + first, buf_, (count - first) * sizeof(T));
        }
        tail_.store(t + count, std::memory_order_release);
        return count;
    }

private:
    static constexpr size_t kMask = CapacityPow2 - 1u;
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
    T buf_[CapacityPow2];
};

} /* namespace ulac::hal */

#endif /* ULAC_HAL_SPSC_RING_HPP */
