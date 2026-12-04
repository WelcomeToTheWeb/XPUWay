// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/hy4flash.cpp - see include/strata/kernels/hy4flash.hpp.
//
// Transcribed from llama.cpp's src/models/hy-v4-flash.cpp (PR #32517 at b7c3f5d) and ggml's CPU rope; MIT License,
// Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE.  Written for correctness first; the
// block is checked against llama.cpp's own run of the model.
#include "strata/kernels/hy4flash.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_hy4flash
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HC = 4;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

}  // namespace

void hy4flash_hc_mix(const float* x, const float* mixes, int n_mix, const float* scale, const float* base,
                     float rms_eps, float hc_eps, float magnitude, float* pre, float* post, int64_t n_embd,
                     int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || (post != nullptr && n_mix < 2 * HC) || n_mix < HC)
        throw core::DeviceError("hy4flash_hc_mix: n_embd " + std::to_string(n_embd) + ", " + std::to_string(n_mix) +
                                " mixes");
    constexpr int WG = 256;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * HC * N;
            float ss = 0.0f;
            for (int64_t i = lid; i < HC * N; i += WG) ss += xt[i] * xt[i];
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) (HC * N) + rms_eps);
            const float* m = mixes + t * n_mix;
            if (lid < HC) {
                pre[t * HC + lid] = sigmoid(m[lid] * inv * scale[0] + base[lid]) + hc_eps;
            } else if (post != nullptr && lid < 2 * HC) {
                const int s = lid - HC;
                post[t * HC + s] = sigmoid(m[HC + s] * inv * scale[1] + base[HC + s]) * magnitude + hc_eps;
            }
        });
    sync_if_needed(stream, event, "hy4flash_hc_mix");
}

void hy4flash_engram_gate(float* x, const float* kv, const float* bias, const float* gate_w, const float* gamma,
                          const float* hc_scale, const float* keep, float eps, int64_t n_embd, int64_t n_tokens,
                          void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0) throw core::DeviceError("hy4flash_engram_gate: n_embd " + std::to_string(n_embd));
    constexpr int WG = 256;
    const int64_t N = n_embd;
    const float inv_sqrt_n = 1.0f / std::sqrt((float) N);
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float kp = keep[t];
            if (kp == 0.0f) return;   // the whole group returns together: keep is the token's
            float* xt = x + t * HC * N;
            const float* kt = kv + t * (HC + 1) * N;
            // the sums of squares: the four streams, the four keys, the value
            float sx[HC] = {0.0f, 0.0f, 0.0f, 0.0f}, sk[HC] = {0.0f, 0.0f, 0.0f, 0.0f}, sv = 0.0f;
            for (int64_t d = lid; d < N; d += WG) {
                const float* xs = xt + d;
                const float* ks = kt + d;
                const float* bs = bias + d;
                for (int s = 0; s < HC; ++s) {
                    const float xv = *xs, k = *ks + *bs;
                    sx[s] += xv * xv;
                    sk[s] += k * k;
                    xs += N;
                    ks += N;
                    bs += N;
                }
                const float v = *ks + *bs;   // the fifth row: the value
                sv += v * v;
            }
            float rx[HC], rk[HC];
            for (int s = 0; s < HC; ++s) {
                rx[s] = 1.0f / sycl::sqrt(sycl::reduce_over_group(grp, sx[s], sycl::plus<float>()) / (float) N + eps);
                rk[s] = 1.0f / sycl::sqrt(sycl::reduce_over_group(grp, sk[s], sycl::plus<float>()) / (float) N + eps);
            }
            const float rv = 1.0f / sycl::sqrt(sycl::reduce_over_group(grp, sv, sycl::plus<float>()) / (float) N + eps);
            float dot[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int64_t d = lid; d < N; d += WG) {
                const float* xs = xt + d;
                const float* ks = kt + d;
                const float* bs = bias + d;
                const float* gs = gate_w + d;
                for (int s = 0; s < HC; ++s) {
                    dot[s] += *xs * rx[s] * (*ks + *bs) * rk[s] * *gs;
                    xs += N;
                    ks += N;
                    bs += N;
                    gs += N;
                }
            }
            float g[HC];
            for (int s = 0; s < HC; ++s) {
                const float dv = sycl::reduce_over_group(grp, dot[s], sycl::plus<float>()) * inv_sqrt_n;
                const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dv), 1e-6f));
                g[s] = sigmoid(dv < 0.0f ? -mag : mag);
            }
            for (int64_t d = lid; d < N; d += WG) {
                const float sig = (kt[HC * N + d] + bias[HC * N + d]) * rv * gamma[d] * kp;
                float* xs = xt + d;
                const float* hs = hc_scale + d;
                for (int s = 0; s < HC; ++s) {
                    *xs += sig * (g[s] + *hs);
                    xs += N;
                    hs += N;
                }
            }
        });
    sync_if_needed(stream, event, "hy4flash_engram_gate");
}

void hy4flash_kv_finish(const float* raw, const float* w, float eps, float* out, int64_t rank, int64_t rope,
                        int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    constexpr int WG = 256;
    const int64_t R = rank, W = rank + rope;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* r = raw + t * W;
            float* o = out + t * W;
            float ss = 0.0f;
            for (int64_t i = lid; i < R; i += WG) ss += r[i] * r[i];
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) R + eps);
            for (int64_t i = lid; i < R; i += WG) o[i] = r[i] * inv * w[i];
            for (int64_t i = R + lid; i < W; i += WG) o[i] = r[i];
        });
    sync_if_needed(stream, event, "hy4flash_kv_finish");
}

void hy4flash_q_split(const float* q, float* qn, float* qf, int64_t heads, int64_t nope, int64_t rope, int64_t rank,
                      int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    const int64_t H = heads, QK = nope + rope, F = rank + rope, T = n_tokens;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (T * H * QK)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t d = i % QK, th = i / QK, h = th % H, t = th / H;
        if (d < nope) qn[(h * T + t) * nope + d] = q[i];
        else qf[th * F + rank + (d - nope)] = q[i];
    });
    sync_if_needed(stream, event, "hy4flash_q_split");
}

void hy4flash_q_join(const float* abs, float* qf, int64_t heads, int64_t rank, int64_t rope, int64_t n_tokens,
                     void* stream) {
    if (n_tokens <= 0) return;
    const int64_t H = heads, R = rank, F = rank + rope, T = n_tokens;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (T * H * R)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t d = i % R, th = i / R, h = th % H, t = th / H;
        qf[th * F + d] = abs[(h * T + t) * R + d];
    });
    sync_if_needed(stream, event, "hy4flash_q_join");
}

void hy4flash_heads_out(const float* att, float* lat, int64_t heads, int64_t rank, int64_t rope, int64_t n_tokens,
                        void* stream) {
    if (n_tokens <= 0) return;
    const int64_t H = heads, R = rank, F = rank + rope, T = n_tokens;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (T * H * R)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t d = i % R, th = i / R, h = th % H, t = th / H;
        lat[(h * T + t) * R + d] = att[th * F + d];
    });
    sync_if_needed(stream, event, "hy4flash_heads_out");
}

void hy4flash_sigmoid_mul(float* a, const float* g, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        a[i] *= sigmoid(g[i]);
    });
    sync_if_needed(stream, event, "hy4flash_sigmoid_mul");
}

void hy4flash_rows_store2(const float* a, const float* b, const int32_t* pos, float* dst, int64_t wa, int64_t wb,
                          int64_t cells, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    const int64_t W = wa + wb;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * W)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / W, d = i % W;
        const int64_t p = pos[t];
        if (p < 0 || p >= cells) return;
        dst[p * W + d] = d < wa ? a[t * wa + d] : b[t * wb + (d - wa)];
    });
    sync_if_needed(stream, event, "hy4flash_rows_store2");
}

void hy4flash_idx_pool(const float* cache, const float* ape, const float* norm_w, float eps, const int32_t* pos,
                       int kpool, int n_rot, float freq_base, float* pooled, int64_t dim, int64_t n_tokens,
                       void* stream) {
    if (n_tokens <= 0) return;
    if (kpool < 2 || kpool > 16 || n_rot <= 0 || (n_rot & 1) || n_rot > dim || dim > 1024)
        throw core::DeviceError("hy4flash_idx_pool: pool " + std::to_string(kpool) + ", " + std::to_string(n_rot) +
                                " rotated of " + std::to_string(dim));
    constexpr int WG = 128;
    const int64_t D = dim;
    // ggml_rope_cache_init's scale, on the host in float as ds41_rope's
    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_rot);
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> row(sycl::range<1>((size_t) D), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t p = pos[t];
            if ((p + 1) % kpool != 0) return;   // the whole group: the token closes no pool
            const int64_t g = p / kpool, c0 = g * kpool;
            float ss = 0.0f;
            for (int64_t d = lid; d < D; d += WG) {
                float lg[16], mx = -INFINITY;
                for (int k = 0; k < kpool; ++k) {
                    lg[k] = cache[(c0 + k) * 2 * D + D + d] + ape[(int64_t) k * D + d];
                    mx = sycl::fmax(mx, lg[k]);
                }
                float sum = 0.0f, acc = 0.0f;
                for (int k = 0; k < kpool; ++k) {
                    const float e = sycl::exp(lg[k] - mx);
                    sum += e;
                    acc += e * cache[(c0 + k) * 2 * D + d];
                }
                const float v = acc / sum;
                row[d] = v;
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) D + eps);
            for (int64_t d = lid; d < D; d += WG) row[d] = row[d] * inv * norm_w[d];
            sycl::group_barrier(it.get_group());
            float* out = pooled + g * D;
            const int64_t off = D - n_rot;
            for (int64_t d = lid; d < D; d += WG) {
                if (d < off) {
                    out[d] = row[d];
                    continue;
                }
                const int i0 = (int) (d - off) & ~1;
                float theta = (float) c0;
                for (int k = 0; k < i0 / 2; ++k) theta *= theta_scale;
                const float ct = sycl::cos(theta), st = sycl::sin(theta);
                const float x0 = row[off + i0], x1 = row[off + i0 + 1];
                out[d] = ((d - off) & 1) == 0 ? x0 * ct - x1 * st : x0 * st + x1 * ct;
            }
        });
    });
    sync_if_needed(stream, event, "hy4flash_idx_pool");
}

void hy4flash_expand_sel(const int32_t* pool_ids, const int32_t* pool_cnt, const int32_t* pos, int kpool,
                         int64_t pool_cap, int32_t* ids, int32_t* cnt, int64_t cap, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (cap < pool_cap * kpool + kpool)
        throw core::DeviceError("hy4flash_expand_sel: " + std::to_string(cap) + " cells for " +
                                std::to_string(pool_cap) + " pools");
    constexpr int WG = 256;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t p = pos[t];
            const int64_t np = sycl::min<int64_t>(pool_cnt[t], pool_cap);
            const int64_t nt = p % kpool, n = np * kpool + nt;
            int32_t* o = ids + t * cap;
            for (int64_t j = lid; j < n; j += WG) {
                if (j < np * kpool) o[j] = pool_ids[t * pool_cap + j / kpool] * kpool + (int32_t) (j % kpool);
                else o[j] = (int32_t) (p - nt + (j - np * kpool));
            }
            if (lid == 0) cnt[t] = (int32_t) n;
        });
    sync_if_needed(stream, event, "hy4flash_expand_sel");
}

void hy4flash_moe_combine(const float* parts, const float* w, const float* shared, float* out, int64_t n_embd, int k,
                          int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || k < 1) throw core::DeviceError("hy4flash_moe_combine: width " + std::to_string(n_embd) + ", " + std::to_string(k) + " experts");
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * N)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / N, d = i % N;
        const float* p = parts + t * k * N + d;
        const float* wt = w + t * k;
        float acc = shared != nullptr ? shared[i] : 0.0f;
        for (int j = 0; j < k; ++j) {
            acc += wt[j] * *p;
            p += N;
        }
        out[i] = acc;
    });
    sync_if_needed(stream, event, "hy4flash_moe_combine");
}

namespace {
constexpr int kMlaG = 16;    // heads of a work-group (each row read once for them)
constexpr int kMlaWarp = 32;
/// The key splits of a window: about 512 work-groups over the tokens and head groups (the prompt's windows of 8 as
/// well as one-token decode keep the GPU busy), at most 32, a split at least 16 keys
int mla_splits(int64_t n_tokens, int n_heads, int64_t max_keys) {
    const int64_t hg = std::max<int64_t>(1, n_heads / kMlaG);
    int64_t s = std::clamp<int64_t>(512 / std::max<int64_t>(1, n_tokens * hg), 1, 32);
    s = std::min<int64_t>(s, std::max<int64_t>(1, max_keys / 16));
    return (int) s;
}

constexpr int64_t kMlaMinKeys = 16;
/// The splits of S that a token's nk keys use: at least kMlaMinKeys keys a split, at least one split
inline int mla_live_splits(int64_t nk, int S) {
    const int64_t n = (nk + kMlaMinKeys - 1) / kMlaMinKeys;
    return n < 1 ? 1 : n > S ? S : (int) n;
}
}  // namespace

int64_t hy4flash_mla_attn_scratch(int64_t n_tokens, int n_heads, int dim_v, int64_t max_keys) {
    int64_t most = 0;
    for (int64_t t = 1; t <= n_tokens; ++t)
        most = std::max<int64_t>(most, t * n_heads * mla_splits(t, n_heads, max_keys));
    return most * (dim_v + 2);
}

void hy4flash_mla_attn(const float* q, const float* raw, int64_t ring, const int32_t* pos, int window, const float* comp,
                       int64_t comp_stride, const int32_t* ids, const int32_t* count, int64_t id_cap,
                       const float* sinks, float scale, int n_heads, int dim, int dim_v, int64_t n_tokens, float* out,
                       float* scratch, void* stream) {
    if (n_tokens <= 0) return;
    if (n_heads % kMlaG != 0 || dim_v % 256 != 0 || dim_v > 512 || dim_v > dim || dim % 2 != 0 || window <= 0 ||
        ring < window)
        throw core::DeviceError("hy4flash_mla_attn: " + std::to_string(n_heads) + " heads, value " +
                                std::to_string(dim_v) + " of " + std::to_string(dim) + ", window " +
                                std::to_string(window));
    constexpr int WG = 256, G = kMlaG, W = kMlaWarp;
    const int HG = n_heads / G;
    const int64_t max_keys = window + (count ? id_cap : 0);
    const int S = mla_splits(n_tokens, n_heads, max_keys);
    const int64_t cmax = (max_keys + S - 1) / S;
    if (dim % 8 != 0) throw core::DeviceError("hy4flash_mla_attn: dim " + std::to_string(dim) + " (a multiple of 8)");
    const int D = dim, DV = dim_v, NDV = dim_v / 256, DH = dim / 2, QS = dim + 4;   // QS: q_l's padded row (float4)
    const int64_t PW = DV + 2;   // a partial: the head's sums, then its max and its sum of exponentials
    auto& qu = queue_for(stream);
    qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_l(sycl::range<1>((size_t) G * QS), h);
        sycl::local_accessor<float, 1> s_l(sycl::range<1>((size_t) G * std::max<int64_t>(cmax, 1)), h);
        sycl::local_accessor<sycl::float4, 1> k_l(sycl::range<1>((size_t) (WG / W) * (D / 4)), h);   // a row a sub-group
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * HG * S * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t wg = (int64_t) it.get_group(0);
            const int s = (int) (wg % S), hg = (int) ((wg / S) % HG);
            const int64_t t = wg / ((int64_t) S * HG);
            const int lid = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
            const int sgi = (int) sg.get_group_linear_id(), n_sg = (int) sg.get_group_linear_range();
            const int64_t p = pos[t];
            const int64_t first = sycl::max<int64_t>(0, p - window + 1);
            const int64_t nw = p - first + 1, nk = nw + (count ? count[t] : 0);
            // the splits the token's keys need (at least kMlaMinKeys a split): the graph's S is sized for the most
            // keys, so at a short context the rest leave at once and the merge reads only these
            const int Se = mla_live_splits(nk, S);
            if (s >= Se) return;   // uniform over the work-group, before any barrier
            for (int i = lid; i < G * D; i += WG) q_l[(i / D) * QS + i % D] = q[(t * n_heads + hg * G + i / D) * D + i % D];
            const int64_t C = (nk + Se - 1) / Se, j0 = sycl::min<int64_t>(nk, (int64_t) s * C);
            const int64_t n = sycl::min<int64_t>(nk, j0 + C) - j0;
            const auto key_of = [&](int64_t j) -> const float* {
                return j < nw ? raw + ((first + j) % ring) * D : comp + (int64_t) ids[t * id_cap + (j - nw)] * comp_stride;
            };
            sycl::group_barrier(it.get_group());
            // the scores: a sub-group a key; lane g + 16 k computes head g's product over half k of the row (the
            // row's values broadcast to the lanes, q from local memory at a padded stride), one shuffle adds the halves
            // (the row staged in local memory by the sub-group's coalesced float4 loads first: read in place, one
            // float a step, the dot was a chain of dependent global loads)
            const int g = lane % G, half = lane / G;
            const sycl::float4* qg4 = reinterpret_cast<const sycl::float4*>(&q_l[g * QS + half * DH]);
            sycl::float4* kb4 = &k_l[(size_t) sgi * (D / 4)];
            const sycl::float4* kh4 = kb4 + half * (DH / 4);
            for (int64_t jj = sgi; jj < n; jj += n_sg) {
                const sycl::float4* kj4 = reinterpret_cast<const sycl::float4*>(key_of(j0 + jj));
                for (int i = lane; i < D / 4; i += W) kb4[i] = kj4[i];
                sycl::group_barrier(sg);
                float dot = 0.0f;
#pragma unroll 8
                for (int d4 = 0; d4 < DH / 4; ++d4) {
                    const sycl::float4 a = qg4[d4], b = kh4[d4];
                    dot += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
                }
                dot += sycl::permute_group_by_xor(sg, dot, G);
                if (half == 0) s_l[g * cmax + jj] = dot * scale;
                sycl::group_barrier(sg);
            }
            sycl::group_barrier(it.get_group());
            // each head's max and exponentials over the split (a sub-group a head, in turn)
            float* part = scratch + ((t * HG + hg) * S + s) * (int64_t) G * PW;
            for (int hh = sgi; hh < G; hh += n_sg) {
                float m = -INFINITY;
                for (int64_t jj = lane; jj < n; jj += W) m = sycl::fmax(m, s_l[hh * cmax + jj]);
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                float l = 0.0f;
                for (int64_t jj = lane; jj < n; jj += W) {
                    const float e = sycl::exp(s_l[hh * cmax + jj] - m);
                    s_l[hh * cmax + jj] = e;
                    l += e;
                }
                l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
                if (lane == 0) {
                    part[hh * PW + DV] = n > 0 ? m : -INFINITY;
                    part[hh * PW + DV + 1] = l;
                }
            }
            sycl::group_barrier(it.get_group());
            // the values: a work-item a dim (and the one 256 on), every head from one read of the row
            float acc[G][2];
            for (int hh = 0; hh < G; ++hh) acc[hh][0] = acc[hh][1] = 0.0f;
#pragma unroll 4
            for (int64_t jj = 0; jj < n; ++jj) {
                const float* kj = key_of(j0 + jj);
                const float k0 = kj[lid], k1 = NDV > 1 ? kj[lid + 256] : 0.0f;
                for (int hh = 0; hh < G; ++hh) {
                    const float pj = s_l[hh * cmax + jj];
                    acc[hh][0] += pj * k0;
                    acc[hh][1] += pj * k1;
                }
            }
            for (int hh = 0; hh < G; ++hh) {
                part[hh * PW + lid] = acc[hh][0];
                if (NDV > 1) part[hh * PW + lid + 256] = acc[hh][1];
            }
        });
    });
    // the merge: per token and head, the splits' sums rescaled to the common max, with the sink in the denominator
    const auto ev2 = qu.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * n_heads * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t th = (int64_t) it.get_group(0);
            const int64_t t = th / n_heads;
            const int hh = (int) (th % n_heads), hg = hh / G, g = hh % G;
            const int lid = (int) it.get_local_id(0);
            const int64_t p = pos[t];
            const int64_t nk = p - sycl::max<int64_t>(0, p - window + 1) + 1 + (count ? count[t] : 0);
            const int Se = mla_live_splits(nk, S);
            const float sink = sinks[hh];
            float m = sink;
            for (int s = 0; s < Se; ++s) m = sycl::fmax(m, scratch[(((t * HG + hg) * S + s) * G + g) * PW + DV]);
            float den = sycl::exp(sink - m);
            for (int s = 0; s < Se; ++s) {
                const float* pt = scratch + (((t * HG + hg) * S + s) * G + g) * PW;
                den += pt[DV + 1] * sycl::exp(pt[DV] - m);
            }
            const float inv = 1.0f / den;
            for (int d = lid; d < DV; d += WG) {
                float o = 0.0f;
                for (int s = 0; s < Se; ++s) {
                    const float* pt = scratch + (((t * HG + hg) * S + s) * G + g) * PW;
                    o += pt[d] * sycl::exp(pt[DV] - m);
                }
                out[th * D + d] = o * inv;
            }
        });
    });
    sync_if_needed(stream, ev2, "hy4flash_mla_attn");
}

void hy4flash_heads_gemv_q8_0(const void* w, bool rows, int64_t K, int64_t R, int64_t H, const float* x, int64_t xs_t,
                              int64_t xs_h, float* y, int64_t ys_t, int64_t ys_h, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    constexpr int WG = 256, W = 32, RPW = 32;   // RPW rows a work-group, all of one head: its x slice staged once
    if (K % 32 != 0 || K > 1024 || n_tokens > 8 || R % RPW != 0)
        throw core::DeviceError("hy4flash_heads_gemv_q8_0: K " + std::to_string(K) + ", R " + std::to_string(R));
    const int64_t nb = K / 32, row_bytes = nb * 34, total = H * R;
    const int T = (int) n_tokens;
    const int64_t KK = K;
    const auto* wb = static_cast<const uint8_t*>(w);
    static const bool old_gemv = [] {
        const char* e = std::getenv("XEMAYA_HY4FLASH_GEMV1");
        return e != nullptr && e[0] == '1';
    }();
    if (rows && K % 64 == 0 && R % 64 == 0 && !old_gemv) {
        // the engine's row order: 16 lanes a row, 4 int8 a lane a step (64 of the row), each half of a sub-group four
        // rows at once (8 rows in flight a sub-group, 64 a work-group), the 16 lanes' sums by shuffles
        constexpr int L16 = 16, RPH = 1, RPW4 = 8 * 2 * RPH;   // 16 rows a work-group
        const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
            sycl::local_accessor<sycl::float4, 1> x_l(sycl::range<1>((size_t) (T * K / 4)), hd);
            hd.parallel_for(sycl::nd_range<1>((size_t) (total / RPW4) * WG, WG),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t row0 = (int64_t) it.get_group(0) * RPW4;
                const int64_t h = row0 / R;
                const int lid = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
                const int sgi = (int) sg.get_group_linear_id();
                const int half = lane / L16, l16 = lane % L16;
                const int K4 = (int) (KK / 4);
                for (int i = lid; i < T * K4; i += WG) {
                    const float* xs = x + (int64_t) (i / K4) * xs_t + h * xs_h + (int64_t) (i % K4) * 4;
                    x_l[i] = sycl::float4(xs[0], xs[1], xs[2], xs[3]);
                }
                sycl::group_barrier(it.get_group());
                const int64_t rbase = row0 + sgi * (2 * RPH) + half * RPH;
                const uint8_t* rp[RPH];
                for (int q = 0; q < RPH; ++q) rp[q] = wb + (rbase + q) * row_bytes;
                float acc[RPH][8];
                for (int q = 0; q < RPH; ++q)
                    for (int t = 0; t < 8; ++t) acc[q][t] = 0.0f;
                for (int64_t k = l16 * 4; k < KK; k += 64) {
                    const int64_t b = k / 32;
                    for (int q = 0; q < RPH; ++q) {
                        const int32_t pk = *reinterpret_cast<const int32_t*>(rp[q] + k);
                        const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp[q] + nb * 32 + 2 * b);
                        const float d = (float) sycl::bit_cast<sycl::half>(sb);
                        const sycl::float4 wq = sycl::bit_cast<sycl::vec<int8_t, 4>>(pk).convert<float>();
                        for (int t = 0; t < T; ++t)   // the block's scale on the 4 products' sum
                            acc[q][t] += d * sycl::dot(wq, x_l[t * K4 + (int) (k / 4)]);
                    }
                }
                for (int q = 0; q < RPH; ++q) {
                    const int64_t r = (rbase + q) % R;
                    for (int t = 0; t < T; ++t) {
                        float v = acc[q][t];
                        for (int off = L16 / 2; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
                        if (l16 == 0) y[t * ys_t + h * ys_h + r] = v;
                    }
                }
            });
        });
        sync_if_needed(stream, event, "hy4flash_heads_gemv_q8_0");
        return;
    }
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> x_l(sycl::range<1>((size_t) (8 * K)), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) (total / RPW) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row0 = (int64_t) it.get_group(0) * RPW;
            const int64_t h = row0 / R;
            const int lid = (int) it.get_local_id(0), lane = (int) sg.get_local_linear_id();
            const int sgi = (int) sg.get_group_linear_id(), n_sg = (int) sg.get_group_linear_range();
            for (int64_t i = lid; i < (int64_t) T * KK; i += WG) x_l[i] = x[(i / KK) * xs_t + h * xs_h + i % KK];
            sycl::group_barrier(it.get_group());
            for (int rr = sgi; rr < RPW; rr += n_sg) {
                const int64_t row = row0 + rr, r = row % R;
                const uint8_t* rp = wb + row * row_bytes;
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int64_t b = 0; b < nb; ++b) {
                    int8_t qv;
                    uint16_t sb;
                    if (rows) {
                        qv = (int8_t) rp[b * 32 + lane];
                        sb = (uint16_t) (rp[nb * 32 + 2 * b] | (rp[nb * 32 + 2 * b + 1] << 8));
                    } else {
                        qv = (int8_t) rp[b * 34 + 2 + lane];
                        sb = (uint16_t) (rp[b * 34] | (rp[b * 34 + 1] << 8));
                    }
                    const float wv = (float) sycl::bit_cast<sycl::half>(sb) * (float) qv;
                    const int64_t k = b * 32 + lane;
                    for (int t = 0; t < T; ++t) acc[t] += wv * x_l[t * KK + k];
                }
                for (int t = 0; t < T; ++t) {
                    const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (lane == 0) y[t * ys_t + h * ys_h + r] = v;
                }
            }
        });
    });
    sync_if_needed(stream, event, "hy4flash_heads_gemv_q8_0");
}

namespace {
/// ds41_rope's angle (ggml_rope_cache_init: theta = p theta_scale^i by repeated products in float; no scaling)
inline void rope_cs(float p, int i0, float theta_scale, float& ct, float& st) {
    float theta = p;
    for (int k = 0; k < i0 / 2; ++k) theta *= theta_scale;
    ct = sycl::cos(theta);
    st = sycl::sin(theta);
}
}  // namespace

void hy4flash_hc_read(const float* x, const float* fn, int n_mix, const float* scale, const float* base, float rms_eps,
                      float hc_eps, float magnitude, float* pre, float* post, float* y, int64_t n_embd,
                      int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || n_mix > 2 * HC || n_mix < HC || (post != nullptr && n_mix < 2 * HC))
        throw core::DeviceError("hy4flash_hc_read: n_embd " + std::to_string(n_embd) + ", " + std::to_string(n_mix) +
                                " mixes");
    constexpr int WG = 256;
    const int64_t N = n_embd, F = HC * n_embd;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> w_l(sycl::range<1>(2 * HC), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * F;
            float ss = 0.0f, mx[2 * HC] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = lid; i < F; i += WG) {
                const float v = xt[i];
                ss += v * v;
                const float* f = fn + i;
                for (int o = 0; o < n_mix; ++o) {
                    mx[o] += *f * v;
                    f += F;
                }
            }
            ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
            for (int o = 0; o < n_mix; ++o) mx[o] = sycl::reduce_over_group(grp, mx[o], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) F + rms_eps);
            if (lid < HC) {
                const float pv = sigmoid(mx[lid] * inv * scale[0] + base[lid]) + hc_eps;
                w_l[lid] = pv;
                pre[t * HC + lid] = pv;
            } else if (post != nullptr && lid < 2 * HC) {
                const int s = lid - HC;
                post[t * HC + s] = sigmoid(mx[HC + s] * inv * scale[1] + base[HC + s]) * magnitude + hc_eps;
            }
            sycl::group_barrier(grp);
            const float p0 = w_l[0], p1 = w_l[1], p2 = w_l[2], p3 = w_l[3];
            for (int64_t d = lid; d < N; d += WG) {
                const float* xs = xt + d;
                float acc = p0 * *xs;
                xs += N;
                acc += p1 * *xs;
                xs += N;
                acc += p2 * *xs;
                xs += N;
                acc += p3 * *xs;
                y[t * N + d] = acc;
            }
        });
    });
    sync_if_needed(stream, event, "hy4flash_hc_read");
}

void hy4flash_kv_store(const float* raw, const float* w, float eps, const int32_t* pos, float freq_base,
                       float* cells, int64_t ring, int64_t rank, int64_t rope, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (rope <= 0 || (rope & 1)) throw core::DeviceError("hy4flash_kv_store: rope " + std::to_string(rope));
    constexpr int WG = 256;
    const int64_t R = rank, Wd = rank + rope;
    const float theta_scale = std::pow(freq_base, -2.0f / (float) rope);
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* r = raw + t * Wd;
            const int64_t p = pos[t];
            float* o = cells + (p % ring) * Wd;
            float ss = 0.0f;
            for (int64_t i = lid; i < R; i += WG) ss += r[i] * r[i];
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) R + eps);
            for (int64_t i = lid; i < R; i += WG) o[i] = r[i] * inv * w[i];
            for (int64_t i = lid; i < rope / 2; i += WG) {
                float ct, st;
                rope_cs((float) p, (int) (2 * i), theta_scale, ct, st);
                const float x0 = r[R + 2 * i], x1 = r[R + 2 * i + 1];
                o[R + 2 * i] = x0 * ct - x1 * st;
                o[R + 2 * i + 1] = x0 * st + x1 * ct;
            }
        });
    sync_if_needed(stream, event, "hy4flash_kv_store");
}

void hy4flash_q_tail(const float* q, const int32_t* pos, float freq_base, float* qf, int64_t heads, int64_t nope,
                     int64_t rope, int64_t rank, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (rope <= 0 || (rope & 1)) throw core::DeviceError("hy4flash_q_tail: rope " + std::to_string(rope));
    const int64_t H = heads, QK = nope + rope, F = rank + rope, half = rope / 2;
    const float theta_scale = std::pow(freq_base, -2.0f / (float) rope);
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * H * half)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t k = i % half, th = i / half, t = th / H;
        float ct, st;
        rope_cs((float) pos[t], (int) (2 * k), theta_scale, ct, st);
        const float* v = q + th * QK + nope + 2 * k;
        float* o = qf + th * F + rank + 2 * k;
        o[0] = v[0] * ct - v[1] * st;
        o[1] = v[0] * st + v[1] * ct;
    });
    sync_if_needed(stream, event, "hy4flash_q_tail");
}

void hy4flash_router_topk(const float* logits, const float* bias, int n_tokens, int n_expert, int k, bool norm,
                          float scale, int32_t* ids, float* weights, void* stream) {
    constexpr int SG = 32;
    if (n_tokens <= 0) return;
    if (n_expert <= 0 || n_expert > 1024 || k <= 0 || k > SG || k > n_expert)
        throw core::DeviceError("hy4flash_router_topk: " + std::to_string(k) + " of " + std::to_string(n_expert) +
                                " experts");
    const int EP = (n_expert + SG - 1) / SG * SG;           // the experts padded to a sub-group
    const int NP = EP * 2 <= 1024 ? 2 : 1, WG = EP * NP;     // NP lanes an expert, each counting 1/NP of the order
    const int E = n_expert;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> v_l(sycl::range<1>((size_t) EP), h);
        sycl::local_accessor<int32_t, 1> r_l(sycl::range<1>((size_t) EP), h);
        sycl::local_accessor<float, 1> s_l(sycl::range<1>(SG), h);
        sycl::local_accessor<int32_t, 1> i_l(sycl::range<1>(SG), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0), lid = (int) it.get_local_id(0);
            const int e = lid % EP, part = lid / EP;
            const float* l = logits + (size_t) t * E;
            if (part == 0) {
                v_l[e] = e < E ? sigmoid(l[e]) + bias[e] : -INFINITY;
                r_l[e] = 0;
            }
            sycl::group_barrier(grp);
            const float v = v_l[e];
            int rank = 0;
            {
                // the rank: the experts ahead in the order, 4 scores a step from SLM (the padding is -inf: behind all)
                const sycl::float4* v4 = reinterpret_cast<const sycl::float4*>(&v_l[0]);
                const int n4 = EP / 4 / NP;
#pragma unroll 4
                for (int j4 = part * n4; j4 < (part + 1) * n4; ++j4) {
                    const sycl::float4 o = v4[j4];
                    const int j = j4 * 4;
                    rank += (o.x() > v || (o.x() == v && j < e)) ? 1 : 0;
                    rank += (o.y() > v || (o.y() == v && j + 1 < e)) ? 1 : 0;
                    rank += (o.z() > v || (o.z() == v && j + 2 < e)) ? 1 : 0;
                    rank += (o.w() > v || (o.w() == v && j + 3 < e)) ? 1 : 0;
                }
            }
            if (NP > 1) {
                if (part == 1) r_l[e] = rank;
                sycl::group_barrier(grp);
                rank += r_l[e];
            }
            if (part == 0 && e < E) {
                if (rank < k) {
                    i_l[rank] = e;
                    s_l[rank] = sigmoid(l[e]);
                }
            }
            sycl::group_barrier(grp);
            if (lid < SG) {   // the first sub-group: lane i holds pick i, as glm5_router_sigmoid's
                const sycl::sub_group sg = it.get_sub_group();
                const float mine = e < k ? s_l[e] : 0.0f;
                float div = 1.0f;
                if (norm) {
                    const float sum = sycl::reduce_over_group(sg, mine, sycl::plus<float>());
                    div = sycl::fmax(sum, 6.103515625e-05f);
                }
                if (e < k) {
                    ids[(size_t) t * k + e] = i_l[e];
                    weights[(size_t) t * k + e] = mine / div * scale;
                }
            }
        });
    });
    sync_if_needed(stream, event, "hy4flash_router_topk");
}

void hy4flash_idx_scores(const float* q, const float* w, const float* keys, int64_t key_stride,
                         const int32_t* n_visible, int n_heads, int dim, int64_t n_tokens, int64_t score_stride,
                         float* scores, void* stream) {
    // a sub-group of 32 (the NVIDIA card has no 16) takes two pools at once, 16 lanes each, a lane a head
    constexpr int SG = 32, HL = 16, NSG = 4, WG = SG * NSG, PPS = 2, KPG = NSG * PPS;   // 8 pools a work-group
    constexpr int SLOTS = NSG * 2;
    if (n_tokens <= 0 || score_stride <= 0) return;
    if (n_heads <= 0 || dim <= 0) throw core::DeviceError("hy4flash_idx_scores: heads and width");
    const int64_t groups = (score_stride + KPG - 1) / KPG;
    const int QS = dim + 1;   // padded: the lanes (heads) read the same d in other banks
    const int H = n_heads, D = dim;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_l(sycl::range<1>((size_t) H * QS), h);
        sycl::local_accessor<float, 1> w_l(sycl::range<1>((size_t) H), h);
        sycl::local_accessor<float, 1> k_l(sycl::range<1>((size_t) SLOTS * D), h);
        sycl::local_accessor<float, 1> p_l(sycl::range<1>((size_t) SLOTS * H), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n_tokens * groups * WG), WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t g = (int64_t) it.get_group(0);
            const int64_t t = g / groups, c0 = (g % groups) * KPG;
            const int lid = (int) it.get_local_id(0);
            const int s = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int half = lane / HL, hl = lane % HL, slot = s * 2 + half;
            const int64_t nv = n_visible[t];
            float* out = scores + t * score_stride;
            if (c0 >= nv) {   // nothing visible here (uniform over the work-group)
                for (int64_t c = c0 + lid; c < sycl::min<int64_t>(c0 + KPG, score_stride); c += WG) out[c] = -INFINITY;
                return;
            }
            for (int i = lid; i < H * D; i += WG) q_l[(i / D) * QS + i % D] = q[t * H * D + i];
            for (int i = lid; i < H; i += WG) w_l[i] = w[t * H + i];
            sycl::group_barrier(grp);
            float* kl = &k_l[slot * D];
            float* pl = &p_l[slot * H];
            for (int j = 0; j < PPS; j += 2) {
                const int64_t c = c0 + (int64_t) (j + half) * NSG + s;   // uniform over the half
                const bool live = c < score_stride && c < nv;
                if (live) {
                    const float* kc = keys + c * key_stride;
                    for (int d = hl; d < D; d += HL) kl[d] = kc[d];
                }
                sycl::group_barrier(sg);
                if (live) {
                    for (int hh = hl; hh < H; hh += HL) {
                        const float* qh = &q_l[hh * QS];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += qh[d] * kl[d];
                        pl[hh] = sycl::fmax(dot, 0.0f) * w_l[hh];
                    }
                }
                sycl::group_barrier(sg);
                if (hl == 0 && c < score_stride) {
                    float acc = -INFINITY;
                    if (live) {
                        acc = 0.0f;
                        for (int hh = 0; hh < H; ++hh) acc += pl[hh];
                    }
                    out[c] = acc;
                }
                sycl::group_barrier(sg);
            }
        });
    });
    sync_if_needed(stream, event, "hy4flash_idx_scores");
}

void hy4flash_hc_mix_split(const float* x, const float* fn, int n_mix, const float* scale, const float* base,
                           float rms_eps, float hc_eps, float magnitude, float* pre, float* post, float* partial,
                           int64_t n_embd, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || n_mix > 2 * HC || n_mix < HC || (post != nullptr && n_mix < 2 * HC))
        throw core::DeviceError("hy4flash_hc_mix_split: n_embd " + std::to_string(n_embd) + ", " +
                                std::to_string(n_mix) + " mixes");
    constexpr int WG = 256, NS = kHcSplits, SG = 32;
    const int64_t F = HC * n_embd, CH = (F + NS - 1) / NS;
    const int PW = n_mix + 1;
    auto& qu = queue_for(stream);
    qu.parallel_for(sycl::nd_range<1>((size_t) n_tokens * NS * WG, WG), [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int64_t g = (int64_t) it.get_group(0), t = g / NS, sp = g % NS;
        const int lid = (int) it.get_local_id(0);
        const float* xt = x + t * F;
        float ss = 0.0f, mx[2 * HC] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int64_t e = sycl::min<int64_t>(F, (sp + 1) * CH);
        for (int64_t i = sp * CH + lid; i < e; i += WG) {
            const float v = xt[i];
            ss += v * v;
            const float* f = fn + i;
            for (int o = 0; o < n_mix; ++o) {
                mx[o] += *f * v;
                f += F;
            }
        }
        float* pt = partial + g * PW;
        for (int o = 0; o < n_mix; ++o) {
            const float r = sycl::reduce_over_group(grp, mx[o], sycl::plus<float>());
            if (lid == 0) pt[o] = r;
        }
        ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
        if (lid == 0) pt[n_mix] = ss;
    });
    const auto event = qu.parallel_for(sycl::nd_range<1>((size_t) n_tokens * SG, SG),
                                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t t = (int64_t) it.get_group(0);
        const int lane = (int) sg.get_local_linear_id();
        float v = 0.0f;
        if (lane < PW)
            for (int sp = 0; sp < NS; ++sp) v += partial[(t * NS + sp) * PW + lane];
        const float ssum = sycl::select_from_group(sg, v, n_mix);
        const float inv = 1.0f / sycl::sqrt(ssum / (float) F + rms_eps);
        if (lane < HC) {
            pre[t * HC + lane] = sigmoid(v * inv * scale[0] + base[lane]) + hc_eps;
        } else if (post != nullptr && lane < 2 * HC) {
            const int s = lane - HC;
            post[t * HC + s] = sigmoid(v * inv * scale[1] + base[HC + s]) * magnitude + hc_eps;
        }
    });
    sync_if_needed(stream, event, "hy4flash_hc_mix_split");
}

}  // namespace strata::kernels
