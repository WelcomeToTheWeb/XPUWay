// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The tensor-parallel layout's all-reduce (tp_exchange.hpp).  Measured on two B70s (Gen5 x8 and Gen4 x4 slots,
// compute-runtime 26.44, one SYCL context a GPU): 3.3 / 6.5 / 11.7 us an exchange of 1 / 2 / 4 rows of 2048 floats,
// the CPU in the loop 9.4 us for one row; the time past ~1 us grows with the bytes, the slower link's.
#include "strata/kernels/tp_exchange.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

namespace {

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

inline uint32_t read_host(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

// A wait gives up after this many reads of the flag and sets the fail word: 2^25 reads of host memory, about half a
// minute at a read's ~1 us round trip over PCIe (the B70's): past a first window's kernel builds on the other GPU
// (a whole TP start, builds included, took 24-26 s on the B70 pair, 2026-12-08), and short of the engine's 60 s
// watchdog (XESTRATA_WATCHDOG_S), so a wait that runs out fails the step with its message instead of the watchdog
// stopping the engine first (2^26, about a minute, lost that race in every TP stall seen through 2026-12-08).
constexpr uint32_t kSpinMax = 1u << 25u;
constexpr int kWg = 256;
// work-groups an exchange spreads over: enough lanes that each moves a few 16-byte pieces of a wide window's rows
constexpr size_t kMaxLanes = (size_t) 64 * kWg;

// XESTRATA_TP_BF16=1: the partials cross as BF16 (half the bytes over the link).  Each GPU rounds its own partial to
// BF16 in place too, so both add the same two BF16 values (in FP32) and hold the same sum to the bit.
bool tp_bf16() {
    static const bool on = [] {
        const char* v = strata::env_get("TP_BF16");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
inline uint16_t to_bf16(float x) {   // round to nearest even (finite values; a NaN keeps a payload bit)
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) ((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline float from_bf16(uint16_t h) { return sycl::bit_cast<float>((uint32_t) h << 16); }

}  // namespace

bool tp_bulk_bf16() {
    static const bool on = [] {
        const char* v = strata::env_get("TP_BULK_BF16");
        return v != nullptr ? std::strtol(v, nullptr, 10) != 0 : tp_bf16();
    }();
    return on;
}

bool tp_ring_open(TpRing& r, size_t cap, int dev0, int dev1, std::string& err) {
    cap = (cap + 3) & ~(size_t) 3;
    {
        const core::OnDevice on(dev0);
        if (!gpu::alloc_host(&r.buf, 4 * cap * sizeof(float)) || !gpu::alloc_host(&r.flag, 64 * sizeof(uint32_t))) {
            err = "tensor parallel: the exchange ring's host memory";
            return false;
        }
        r.fail = r.flag + 48;
        if (!gpu::alloc_device(&r.counter[0], 64)) {
            err = "tensor parallel: the exchange counter on GPU " + std::to_string(dev0);
            return false;
        }
    }
    {
        const core::OnDevice on(dev1);
        if (!gpu::alloc_device(&r.counter[1], 64)) {
            err = "tensor parallel: the exchange counter on GPU " + std::to_string(dev1);
            return false;
        }
    }
    r.cap = cap;
    if (!tp_ring_reset(r, dev0, dev1)) {
        err = "tensor parallel: zeroing the exchange ring";
        return false;
    }
    // GPU dev1's kernels read and write host memory of dev0's runtime while running (Level Zero on the xe driver maps
    // it through the shared virtual memory; a GPU that cannot does not run the layout): a kernel reads a value the
    // host wrote, writes one back, and spins (bounded) until the host answers
    try {
        const core::OnDevice on(dev1);
        volatile uint32_t* f = r.flag;
        f[32] = 0x5a5a1234u;
        f[33] = 0;
        f[34] = 0;
        uint32_t* p = r.flag;
        sycl::queue& q = core::Runtime::get().compute();
        auto ev = q.single_task([=] {
            const uint32_t v = read_host(p + 32);
            *reinterpret_cast<volatile uint32_t*>(p + 33) = v + 1;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            uint32_t spins = 0;
            while (read_host(p + 34) == 0 && ++spins < kSpinMax) {
            }
        });
        const auto t0 = std::chrono::steady_clock::now();
        while (f[33] != 0x5a5a1235u && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
        }
        const bool saw = f[33] == 0x5a5a1235u;
        f[34] = 1;
        ev.wait();
        if (!saw) {
            err = "tensor parallel: GPU " + std::to_string(dev1) + "'s kernels do not see the exchange's host memory";
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("tensor parallel: the exchange check: ") + e.what();
        return false;
    }
    std::memset(r.flag, 0, 64 * sizeof(uint32_t));
    return true;
}

void tp_ring_close(TpRing& r, int dev0, int dev1) {
    {
        const core::OnDevice on(dev0);
        gpu::free(r.buf);
        gpu::free(r.flag);
        gpu::free(r.counter[0]);
        if (r.scratch[0] != nullptr) gpu::free(r.scratch[0]);
    }
    {
        const core::OnDevice on(dev1);
        gpu::free(r.counter[1]);
        if (r.scratch[1] != nullptr) gpu::free(r.scratch[1]);
    }
    r = TpRing{};
}

bool tp_ring_reset(TpRing& r, int dev0, int dev1) {
    std::memset(r.flag, 0, 64 * sizeof(uint32_t));
    for (int c = 0; c < 2; ++c) {
        const core::OnDevice on(c ? dev1 : dev0);
        if (!gpu::memset(r.counter[c], 0, 64)) return false;
        r.host_k[c] = 0;
    }
    return true;
}

bool tp_ring_failed(const TpRing& r) { return *reinterpret_cast<const volatile uint32_t*>(r.fail) != 0; }

void tp_allreduce(float* v, size_t n, int gpu, const TpRing& r, void* stream, bool exact) {
    // more than the ring holds: exchanges of a ring's size each (both GPUs cut the same pieces)
    if (n > r.cap) {
        for (size_t off = 0; off < n; off += r.cap) tp_allreduce(v + off, std::min(r.cap, n - off), gpu, r, stream, exact);
        return;
    }
    sycl::queue& q = Q(stream);
    uint32_t* counter = r.counter[gpu];
    float* mine = r.buf + (size_t) gpu * 2 * r.cap;
    const float* other = r.buf + (size_t) (1 - gpu) * 2 * r.cap;
    uint32_t* myflag = r.flag + 16 * gpu;
    const uint32_t* otherflag = r.flag + 16 * (1 - gpu);
    uint32_t* fail = r.fail;
    const size_t cap = r.cap;
    const bool vec = n % 4 == 0 && reinterpret_cast<uintptr_t>(v) % 16 == 0;
    const size_t items = vec ? n / 4 : n;
    const size_t lanes = std::max<size_t>(kWg, std::min(kMaxLanes, (items + kWg - 1) / kWg * kWg));
    const bool half = !exact && tp_bf16();
    if (half) {   // XESTRATA_TP_BF16: steps 1 and 3 with BF16 partials (the buffers' first half of each parity)
        q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
            const uint32_t k = *counter + 1;
            uint16_t* m = reinterpret_cast<uint16_t*>(mine + (size_t) (k & 1) * cap);
            const size_t step = it.get_global_range(0);
            if (vec) {
                auto* m4 = reinterpret_cast<sycl::vec<uint16_t, 4>*>(m);
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const sycl::float4 x = v4[i];
                    const sycl::vec<uint16_t, 4> h(to_bf16(x.x()), to_bf16(x.y()), to_bf16(x.z()), to_bf16(x.w()));
                    m4[i] = h;
                    v4[i] = sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                }
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const uint16_t h = to_bf16(v[i]);
                    m[i] = h;
                    v[i] = from_bf16(h);
                }
            }
        });
    } else
    // 1. the partial into this GPU's buffer of the exchange's parity (16-byte stores where the rows allow)
    q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
        const uint32_t k = *counter + 1;
        float* m = mine + (size_t) (k & 1) * cap;
        const size_t step = it.get_global_range(0);
        if (vec) {
            auto* m4 = reinterpret_cast<sycl::float4*>(m);
            const auto* v4 = reinterpret_cast<const sycl::float4*>(v);
            for (size_t i = it.get_global_id(0); i < items; i += step) m4[i] = v4[i];
        } else {
            for (size_t i = it.get_global_id(0); i < items; i += step) m[i] = v[i];
        }
    });
    // 2. the flag, after the partial (an in-order queue; one device's writes reach host memory in order)
    q.single_task([=] {
        const uint32_t k = *counter + 1;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        *reinterpret_cast<volatile uint32_t*>(myflag) = k;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    });
    // 3. every work-group waits for the other GPU's flag, then adds its share of the other's partial
    q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
        const uint32_t k = *counter + 1;
        const float* o = other + (size_t) (k & 1) * cap;
        if (it.get_local_id(0) == 0) {
            uint32_t spins = 0;
            while (read_host(otherflag) < k && read_host(fail) == 0) {
                if (++spins >= kSpinMax) {
                    *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                }
            }
        }
        sycl::group_barrier(it.get_group());
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        const size_t step = it.get_global_range(0);
        if (half) {
            const uint16_t* o16 = reinterpret_cast<const uint16_t*>(o);
            if (vec) {
                const auto* o4 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(o16);
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const sycl::vec<uint16_t, 4> h = o4[i];
                    v4[i] += sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                }
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) v[i] += from_bf16(o16[i]);
            }
        } else if (vec) {
            const auto* o4 = reinterpret_cast<const sycl::float4*>(o);
            auto* v4 = reinterpret_cast<sycl::float4*>(v);
            for (size_t i = it.get_global_id(0); i < items; i += step) v4[i] += o4[i];
        } else {
            for (size_t i = it.get_global_id(0); i < items; i += step) v[i] += o[i];
        }
    });
    // 4. the exchange counted (after every work-group read it)
    q.single_task([=] { *counter = *counter + 1; });
}

bool tp_ring_bulk_prepare(TpRing& r, int dev0, int dev1, std::string& err) {
    for (int c = 0; c < 2; ++c) {
        if (r.scratch[c] != nullptr) continue;
        const core::OnDevice on(c == 0 ? dev0 : dev1);
        if (!gpu::alloc_device(&r.scratch[c], r.cap * sizeof(float))) {
            err = "tensor parallel: no room on GPU " + std::to_string(c == 0 ? dev0 : dev1) + " for the exchange's " +
                  std::to_string(r.cap * sizeof(float) >> 20) + " MiB";
            return false;
        }
    }
    return true;
}

void tp_allreduce_bulk(float* v, size_t n, int gpu, TpRing& r, void* stream, int bf16) {
    if (bf16 < 0) bf16 = tp_bulk_bf16() ? 1 : 0;
    if (n > r.cap) {
        for (size_t off = 0; off < n; off += r.cap)
            tp_allreduce_bulk(v + off, std::min(r.cap, n - off), gpu, r, stream, bf16);
        return;
    }
    if (n == 0) return;
    sycl::queue& q = Q(stream);
    if (r.scratch[gpu] == nullptr) {   // tp_ring_bulk_prepare was not called: every wait gives up at once
        *reinterpret_cast<volatile uint32_t*>(r.fail) = 1;
        return;
    }
    const uint32_t k = ++r.host_k[gpu];
    float* m = r.buf + (size_t) gpu * 2 * r.cap + (size_t) (k & 1) * r.cap;
    const float* o = r.buf + (size_t) (1 - gpu) * 2 * r.cap + (size_t) (k & 1) * r.cap;
    uint32_t* myflag = r.flag + 16 * gpu;
    const uint32_t* otherflag = r.flag + 16 * (1 - gpu);
    uint32_t* fail = r.fail;
    float* in = r.scratch[gpu];
    const bool vec = n % 4 == 0 && reinterpret_cast<uintptr_t>(v) % 16 == 0;
    if (bf16 != 0) {
        // BF16 (tp_bulk_bf16): the partial rounded in place and packed into the scratch's first half, copied out; the
        // other's copied into its second half (n <= cap floats: 2n bytes each), then added.  Half the link's bytes for
        // one more pass over the rows on the GPU (~0.1 ms for a 4096-token chunk's 33.5 MB)
        auto* out16 = reinterpret_cast<uint16_t*>(in);
        uint16_t* in16 = out16 + r.cap;
        auto* m16 = reinterpret_cast<uint16_t*>(m);        // the parity's buffers, the first half of each
        const auto* o16 = reinterpret_cast<const uint16_t*>(o);
        const bool vec16 = vec && r.cap % 4 == 0;   // in16's 8-byte pieces stay aligned
        if (vec16) {
            auto* v4 = reinterpret_cast<sycl::float4*>(v);
            auto* h4 = reinterpret_cast<sycl::vec<uint16_t, 4>*>(out16);
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
                const sycl::float4 x = v4[i];
                const sycl::vec<uint16_t, 4> h(to_bf16(x.x()), to_bf16(x.y()), to_bf16(x.z()), to_bf16(x.w()));
                h4[i] = h;
                v4[i] = sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
            });
        } else {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                const uint16_t h = to_bf16(v[i]);
                out16[i] = h;
                v[i] = from_bf16(h);
            });
        }
        q.memcpy(m16, out16, n * sizeof(uint16_t));
        q.single_task([=] {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(myflag) = k;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        });
        q.single_task([=] {
            uint32_t spins = 0;
            while (read_host(otherflag) < k && read_host(fail) == 0) {
                if (++spins >= kSpinMax) {
                    *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                }
            }
        });
        q.memcpy(in16, o16, n * sizeof(uint16_t));
        if (vec16) {
            auto* v4 = reinterpret_cast<sycl::float4*>(v);
            const auto* h4 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(in16);
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
                const sycl::vec<uint16_t, 4> h = h4[i];
                v4[i] += sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
            });
        } else {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { v[i] += from_bf16(in16[i]); });
        }
        return;
    }
    // one copy out, the flag, the wait, one copy in.  Pieces on the copy engine and the compute queue at once (the
    // link's two directions) gained nothing measurable: the Gen4 x4 link moved 7.1 GB/s one way and 3.5-3.9 GB/s each
    // way at once on a B70 (27-28 and 13 on the x16 one), so the bytes alone set the time
    q.memcpy(m, v, n * sizeof(float));
    q.single_task([=] {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        *reinterpret_cast<volatile uint32_t*>(myflag) = k;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    });
    q.single_task([=] {
        uint32_t spins = 0;
        while (read_host(otherflag) < k && read_host(fail) == 0) {
            if (++spins >= kSpinMax) {
                *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            }
        }
    });
    q.memcpy(in, o, n * sizeof(float));
    if (vec) {
        auto* v4 = reinterpret_cast<sycl::float4*>(v);
        const auto* i4 = reinterpret_cast<const sycl::float4*>(in);
        q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { v4[i] += i4[i]; });
    } else {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { v[i] += in[i]; });
    }
}

}  // namespace strata::kernels
