// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// tp_allreduce on the first two GPUs: each GPU's graph of X exchanges (each after a kernel that writes the GPU's own
// partial for that exchange), replayed on both at once several times; after every replay both GPUs hold the exact
// sum, the same bits on both.  Then one GPU's graph alone: its waits run out, the fail word is set, and it returns.
// tp_allreduce_bulk (the prompt path's), in FP32 and in BF16: both GPUs queue X exchanges of wide rows at once,
// several rounds; both hold the exact sum (BF16: of the two partials each rounded to BF16), the same bits on both.
// One GPU (or a pair whose kernels do not see the host memory): skipped (exit 77).
#include "strata/kernels/tp_exchange.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

namespace {
// the partial GPU c writes before exchange x, element i: values whose sum rounds (exercises the order of the add)
inline float part(int c, int x, size_t i) {
    return (c ? 0.1f : 1.0f / 3.0f) * (float) ((int) ((i * 7 + x * 13) % 97) - 48) + (c ? 1e-3f * (float) x : 0.0f);
}
// the exchange's BF16 rounding (round to nearest even; the values here are finite)
inline float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffU + ((u >> 16U) & 1U);
    u &= 0xffff0000U;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
inline bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

// tp_allreduce_bulk on both GPUs at once (their waits are on the GPUs, so one host thread queues both)
int bulk(const int dev[2], int bf16) {
    std::string err;
    k::TpRing ring;
    const size_t cap = 4 * 4096 + 4;
    if (!k::tp_ring_open(ring, cap, dev[0], dev[1], err) || !k::tp_ring_bulk_prepare(ring, dev[0], dev[1], err)) {
        std::printf("bulk: %s\n", err.c_str());
        return 1;
    }
    int bad = 0;
    // in one piece, odd (the scalar path), and more than the ring holds (pieces of the ring's size)
    for (const size_t n : {(size_t) 4 * 4096, (size_t) 4097, (size_t) 3 * cap + 8}) {
        const int X = 6;
        g::Stream st[2];
        float* v[2];
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            st[c] = g::stream_create();
            g::alloc_device(&v[c], n * 4 + 64);
        }
        for (int x = 0; x < X; ++x) {
            for (int c = 0; c < 2; ++c) {
                const core::OnDevice on(dev[c]);
                float* vc = v[c];
                const int cc = c;
                core::Runtime::get().stream(st[c]).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                    vc[i] = part(cc, x, i);
                });
                k::tp_allreduce_bulk(v[c], n, c, ring, st[c], bf16);
            }
        }
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            g::stream_sync(st[c]);
        }
        std::vector<float> h[2];
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            h[c].resize(n);
            g::copy(h[c].data(), v[c], n * 4);
        }
        size_t wrong = 0, rounded = 0;
        for (size_t i = 0; i < n; ++i) {
            const float a = part(0, X - 1, i), b = part(1, X - 1, i);
            const float want = bf16 ? bf16_round(a) + bf16_round(b) : a + b;
            rounded += bf16 && !same_bits(want, a + b);
            if (!same_bits(h[0][i], want) || !same_bits(h[1][i], want)) {
                if (wrong++ == 0)
                    std::printf("  first at %zu: GPU0 %.9g GPU1 %.9g want %.9g\n", i, h[0][i], h[1][i], want);
            }
        }
        const bool failed = k::tp_ring_failed(ring);
        std::printf("bulk %s n %zu, %d exchanges: %s%s\n", bf16 ? "BF16" : "FP32", n, X,
                    wrong ? "WRONG" : "exact on both GPUs", failed ? " (fail word set)" : "");
        bad += wrong != 0 || failed || (bf16 && rounded == 0);   // BF16 that did not round: not the BF16 path
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            g::free(v[c]);
            g::stream_destroy(st[c]);
        }
    }
    k::tp_ring_close(ring, dev[0], dev[1]);
    return bad;
}
}  // namespace

int main() {
    if (core::Runtime::count() < 2) {
        std::printf("tp_exchange_test: one GPU, skipped\n");
        return 77;
    }
    const int dev[2] = {0, 1};
    std::string err;
    k::TpRing ring;
    const size_t cap = 6 * 2048 + 6;
    if (!k::tp_ring_open(ring, cap, dev[0], dev[1], err)) {
        std::printf("tp_exchange_test: %s, skipped\n", err.c_str());
        return 77;
    }
    int bad = 0;
    for (const size_t n : {(size_t) 2048, (size_t) 4 * 2048, (size_t) 6 * 2048 + 6, (size_t) 3}) {
        const int X = 12, reps = 5;
        g::Stream st[2];
        float* v[2];
        g::Graph* gr[2];
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            st[c] = g::stream_create();
            g::alloc_device(&v[c], n * 4 + 64);
            g::begin_capture(st[c]);
            sycl::queue& q = core::Runtime::get().stream(st[c]);
            for (int x = 0; x < X; ++x) {
                float* vc = v[c];
                const int cc = c;
                q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vc[i] = part(cc, x, i); });
                k::tp_allreduce(v[c], n, c, ring, st[c]);
            }
            g::end_capture(st[c], &gr[c]);
        }
        for (int r = 0; r < reps; ++r) {
            for (int c = 0; c < 2; ++c) {
                const core::OnDevice on(dev[c]);
                g::graph_launch(gr[c], st[c]);
            }
            for (int c = 0; c < 2; ++c) {
                const core::OnDevice on(dev[c]);
                g::stream_sync(st[c]);
            }
        }
        std::vector<float> h[2];
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            h[c].resize(n);
            g::copy(h[c].data(), v[c], n * 4);
        }
        size_t wrong = 0;
        for (size_t i = 0; i < n; ++i) {
            const float want = part(0, X - 1, i) + part(1, X - 1, i);
            if (std::memcmp(&h[0][i], &want, 4) != 0 || std::memcmp(&h[1][i], &want, 4) != 0) {
                if (wrong++ == 0)
                    std::printf("  first at %zu: GPU0 %.9g GPU1 %.9g want %.9g\n", i, h[0][i], h[1][i], want);
            }
        }
        const bool failed = k::tp_ring_failed(ring);
        std::printf("n %zu, %d exchanges x %d replays: %s%s\n", n, X, reps, wrong ? "WRONG" : "exact on both GPUs",
                    failed ? " (fail word set)" : "");
        bad += wrong != 0 || failed;
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            g::graph_destroy(gr[c]);
            g::free(v[c]);
            g::stream_destroy(st[c]);
        }
    }
    // the other GPU never runs: GPU 0's first wait runs out, sets the fail word, and its later waits return at once
    {
        const core::OnDevice on(dev[0]);
        g::Stream s = g::stream_create();
        float* v = nullptr;
        g::alloc_device(&v, 2048 * 4);
        for (int x = 0; x < 4; ++x) k::tp_allreduce(v, 2048, 0, ring, s);
        g::stream_sync(s);
        const bool failed = k::tp_ring_failed(ring);
        std::printf("peer absent: %s\n", failed ? "fail word set, returned" : "NOT FLAGGED");
        bad += !failed;
        g::free(v);
        g::stream_destroy(s);
    }
    k::tp_ring_close(ring, dev[0], dev[1]);
    bad += bulk(dev, 0);
    bad += bulk(dev, 1);
    std::printf("tp_exchange_test: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
