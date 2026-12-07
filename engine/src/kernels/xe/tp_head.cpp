// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The tensor-parallel layout's split head (tp_head.hpp).
#include "strata/kernels/tp_head.hpp"
#include "strata/core/runtime.hpp"
#include <sycl/sycl.hpp>
#include <limits>

namespace strata::kernels {
namespace {

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
constexpr int kThreads = 256;

// (v, i) beats (bv, bi): the larger value, the lower id of a tie (an order-free rule: any reduction order, one answer)
inline bool beats(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace

void tp_head_pick_local(const float* logits, int T, int vn, int v0, int n_vocab, int gpu, float* pick, void* stream) {
    if (T <= 0) return;
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kThreads), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(kThreads), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * kThreads, kThreads), [=](sycl::nd_item<1> it) {
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * (size_t) vn;
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_vocab;   // none: loses to every candidate
            for (int v = tid; v < vn; v += kThreads) {
                const float s = l[v];
                if (s > bv) { bv = s; bi = v0 + v; }   // NaN and -inf never taken; the first of a tie kept
            }
            sv[tid] = bv;
            si[tid] = bi;
            for (int w = kThreads / 2; w > 0; w >>= 1) {
                sycl::group_barrier(it.get_group());
                if (tid < w && beats(sv[tid + w], si[tid + w], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + w];
                    si[tid] = si[tid + w];
                }
            }
            if (tid == 0) {
                float* mine = pick + (size_t) gpu * 2 * T;
                float* other = pick + (size_t) (1 - gpu) * 2 * T;
                mine[t] = sv[0];
                mine[T + t] = (float) si[0];   // exact: ids < 2^24
                other[t] = 0.0f;
                other[T + t] = 0.0f;
            }
        });
    });
}

void tp_head_pick_merge(const float* pick, int T, int n_vocab, int* out, void* stream) {
    if (T <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) T), [=](sycl::id<1> id) {
        const int t = (int) id[0];
        const float v0 = pick[t], v1 = pick[2 * T + t];
        const int i0 = (int) pick[T + t], i1 = (int) pick[3 * T + t];
        const int i = beats(v1, i1, v0, i0) ? i1 : i0;
        out[t] = i < n_vocab ? i : 0;   // sample_tokens' greedy answer where no logit was taken
    });
}

}  // namespace strata::kernels
