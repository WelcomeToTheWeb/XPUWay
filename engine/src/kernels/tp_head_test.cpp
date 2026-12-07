// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// The split head's picks (tp_head.hpp) against sample_tokens' greedy pick of the whole rows, on the first GPU: both
// GPUs' local picks are taken here one after the other, their 4T floats added as the exchange adds them, then merged.
// Rows with a tie across the cut, a tie inside a half, NaN, -inf, all -inf, all NaN, and plain random rows.
#include "strata/kernels/tp_head.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

int main() {
    if (core::Runtime::count() < 1) {
        std::printf("tp_head_test: no GPU, skipped\n");
        return 77;
    }
    const int V = 248320, T = 9;
    const int vh = ((V + 1) / 2 + 255) / 256 * 256, vn[2] = {vh, V - vh}, v0[2] = {0, vh};
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> h((size_t) T * V);
    for (auto& x : h) x = nd(rng);
    auto row = [&](int t) { return h.data() + (size_t) t * V; };
    row(1)[vh - 1] = 50.f; row(1)[vh] = 50.f;                          // a tie across the cut: the lower id
    row(2)[vh + 10] = 60.f; row(2)[vh + 900] = 60.f;                   // a tie inside GPU 1's half
    row(3)[5] = nan; row(3)[vh + 5] = 70.f; row(3)[vh + 6] = nan;      // NaN never taken
    for (int v = 0; v < V; ++v) row(4)[v] = -inf;                      // all -inf: 0
    for (int v = 0; v < V; ++v) row(5)[v] = nan;                       // all NaN: 0
    for (int v = 0; v < vh; ++v) row(6)[v] = -inf;                     // GPU 0's half empty
    row(7)[V - 1] = 80.f;                                              // the last id
    row(8)[0] = 80.f; row(8)[V - 1] = 80.f;                            // the first id beats the last

    float *d_full = nullptr, *d_half[2] = {nullptr, nullptr}, *d_pick[2] = {nullptr, nullptr}, *d_sum = nullptr;
    int *d_ref = nullptr, *d_out = nullptr;
    g::alloc_device(&d_full, h.size() * 4);
    for (int c = 0; c < 2; ++c) { g::alloc_device(&d_half[c], (size_t) T * vn[c] * 4); g::alloc_device(&d_pick[c], 4 * T * 4); }
    g::alloc_device(&d_sum, 4 * T * 4);
    g::alloc_device(&d_ref, T * 4);
    g::alloc_device(&d_out, T * 4);
    g::copy(d_full, h.data(), h.size() * 4);
    for (int c = 0; c < 2; ++c) {
        std::vector<float> hh((size_t) T * vn[c]);
        for (int t = 0; t < T; ++t)
            for (int v = 0; v < vn[c]; ++v) hh[(size_t) t * vn[c] + v] = row(t)[v0[c] + v];
        g::copy(d_half[c], hh.data(), hh.size() * 4);
    }
    g::Stream s = g::stream_create();
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    k::sample_tokens(d_full, T, V, nullptr, 0, sp, d_ref, s);
    for (int c = 0; c < 2; ++c) k::tp_head_pick_local(d_half[c], T, vn[c], v0[c], V, c, d_pick[c], s);
    g::stream_sync(s);
    std::vector<float> p0(4 * T), p1(4 * T), ps(4 * T);
    g::copy(p0.data(), d_pick[0], p0.size() * 4);
    g::copy(p1.data(), d_pick[1], p1.size() * 4);
    for (int i = 0; i < 4 * T; ++i) ps[i] = p0[i] + p1[i];   // the exchange's sum (one side is 0)
    g::copy(d_sum, ps.data(), ps.size() * 4);
    k::tp_head_pick_merge(d_sum, T, V, d_out, s);
    g::stream_sync(s);
    std::vector<int> ref(T), out(T);
    g::copy(ref.data(), d_ref, T * 4);
    g::copy(out.data(), d_out, T * 4);
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const bool ok = ref[t] == out[t];
        bad += !ok;
        std::printf("row %d: whole %d split %d %s\n", t, ref[t], out[t], ok ? "ok" : "DIFFERS");
    }
    std::printf("tp_head_test: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
