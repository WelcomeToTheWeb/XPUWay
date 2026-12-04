// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/hy4flash.hpp - Hy4-flash's (hy_v4_flash) own pieces for the Xe engine: the iHC mixes (no
// cross-stream comb), its Engram write, the MLA rows (latent + rotated tail) in and out of the per-head layout, the
// attention output's sigmoid gate, and the k-pool indexer's cache rows, pools and selection.  The arithmetic follows
// llama.cpp's src/models/hy-v4-flash.cpp (PR #32517 at b7c3f5d) and src/llama-kv-cache-kpool.cpp; MIT License,
// Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE.  The RoPE (ds41_rope), the stream read
// (ds41_hc_collapse), the attention with sinks (ds41_sink_attn), the indexer's scores and top-k (ds41_idx_scores,
// ds41_topk), the write after a sub-layer (glm5_hc_post with an identity comb) and the sigmoid router
// (glm5_router_sigmoid) are ds41.hpp's and glm5.hpp's.
//
// Every buffer is a device pointer; `stream` null runs synchronously.  T is the number of tokens, N the model width,
// H a layer's heads, R the latent rank (kv_lora_rank), P the rotated dims (rope.dimension_count).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// iHC's mixes of the four streams (build_hc_pre / build_hc_head): with inv = 1 / rms(x[t]) over its 4N values (eps
/// `rms_eps`), pre[t][s] = sigmoid(mix[t][s] inv scale[0] + base[s]) + hc_eps; when `post` is given (n_mix 8),
/// post[t][s] = sigmoid(mix[t][4 + s] inv scale[1] + base[4 + s]) magnitude + hc_eps.  x [T][4][N], mixes [T][n_mix]
/// (hc_fn applied to the raw streams), pre and post [T][4].
void hy4flash_hc_mix(const float* x, const float* mixes, int n_mix, const float* scale, const float* base,
                     float rms_eps, float hc_eps, float magnitude, float* pre, float* post, int64_t n_embd,
                     int64_t n_tokens, void* stream);

/// Hy4-flash's Engram write into the streams (build_engram, after the table rows were normed and engram_kv applied):
/// with kvb = kv[t] + bias (keys kvb[0..4) and value kvb[4], each N wide) and rmsnorm without weight at eps `eps`,
/// dot[s] = sum_d rmsnorm(x[t][s])[d] rmsnorm(key[s])[d] gate_w[s][d] / sqrt(N), g[s] = sigmoid(sign(dot)
/// sqrt(max(|dot|, 1e-6))) (sign(0) = +1); x[t][s][d] += keep[t] rmsnorm(value)[d] gamma[d] (g[s] + hc_scale[s][d]).
/// x [T][4][N] in place, kv [T][5][N], bias [5][N], gate_w and hc_scale [4][N], gamma [N], keep [T] (0 or 1).
void hy4flash_engram_gate(float* x, const float* kv, const float* bias, const float* gate_w, const float* gamma,
                          const float* hc_scale, const float* keep, float eps, int64_t n_embd, int64_t n_tokens,
                          void* stream);

/// The MLA's K row a token (kv_a's output, the latent then the rotated tail): out[t][0..R) = rmsnorm(raw[t][0..R)) w
/// (eps `eps`), out[t][R..R + P) = raw[t][R..R + P) (rotated after).  raw, out [T][R + P].
void hy4flash_kv_finish(const float* raw, const float* w, float eps, float* out, int64_t rank, int64_t rope,
                        int64_t n_tokens, void* stream);

/// The query's parts: q [T][H][nope + P] (q_b's output, its tail rotated) into qn [H][T][nope] (each head's rows
/// together, for its wk_b) and the tail into qf[t][h][R..R + P) (qf [T][H][R + P]).
void hy4flash_q_split(const float* q, float* qn, float* qf, int64_t heads, int64_t nope, int64_t rope, int64_t rank,
                      int64_t n_tokens, void* stream);

/// The absorbed queries into the full ones: qf[t][h][0..R) = abs[h][t][0..R).  abs [H][T][R], qf [T][H][R + P].
void hy4flash_q_join(const float* abs, float* qf, int64_t heads, int64_t rank, int64_t rope, int64_t n_tokens,
                     void* stream);

/// The attention's output over K rows (the latent's sums, its first R values a head): lat[h][t][0..R) =
/// att[t][h][0..R).  att [T][H][R + P], lat [H][T][R].
void hy4flash_heads_out(const float* att, float* lat, int64_t heads, int64_t rank, int64_t rope, int64_t n_tokens,
                        void* stream);

/// a[i] *= sigmoid(g[i]), n values (the attention's elementwise output gate).
void hy4flash_sigmoid_mul(float* a, const float* g, int64_t n, void* stream);

/// The indexer's cache rows: dst[pos[t]] = [a[t] | b[t]] (wa + wb values).  pos [T] below `cells`.
void hy4flash_rows_store2(const float* a, const float* b, const int32_t* pos, float* dst, int64_t wa, int64_t wb,
                          int64_t cells, int64_t n_tokens, void* stream);

/// The pools the window completes (build_kpool_select): a token at position p with (p + 1) % kpool == 0 closes pool
/// g = p / kpool; per dim d, pooled[g][d] = sum_k softmax_k(gate[k][d] + ape[k][d]) value[k][d] over the pool's rows
/// (cache [cells][2 D]: value | gate), then RMSNorm with weight `norm_w` (eps `eps`), then RoPE (NORM, adjacent pairs,
/// base `freq_base`) on dims [D - n_rot, D) at the pool's first position g kpool.  ape [kpool][D] (GGUF [D, kpool]),
/// pooled [pools][D].
void hy4flash_idx_pool(const float* cache, const float* ape, const float* norm_w, float eps, const int32_t* pos,
                       int kpool, int n_rot, float freq_base, float* pooled, int64_t dim, int64_t n_tokens,
                       void* stream);

/// The cells a token attends besides itself: the cells of its selected pools (pool_ids[t][0 .. pool_cnt[t]), pool g
/// holding cells g kpool .. g kpool + kpool - 1) and the cells of its own group before it (p - p % kpool .. p - 1).
/// ids [T][cap] (cap >= pool_cap kpool + kpool), cnt [T].
void hy4flash_expand_sel(const int32_t* pool_ids, const int32_t* pool_cnt, const int32_t* pos, int kpool,
                         int64_t pool_cap, int32_t* ids, int32_t* cnt, int64_t cap, int64_t n_tokens, void* stream);

/// The routed experts' weighted sum (native_moe_combine_multi without its 15-expert limit: Hy4-flash routes 16):
/// out[t][d] = sum_j w[t][j] parts[t k + j][d] (+ shared[t][d] when given).  parts [T k][N], w [T][k], out [T][N].
void hy4flash_moe_combine(const float* parts, const float* w, const float* shared, float* out, int64_t n_embd, int k,
                          int64_t n_tokens, void* stream);

/// MQA with attention sinks over one shared K row a cell (Hy4-flash's MLA: every head reads the same rows), the
/// heads of a group sharing each row's reads and the keys split across work-groups (then merged): ds41_sink_attn's
/// arithmetic.  The keys of token t: the cells of positions [max(0, p - window + 1), p] (row pos % ring of `raw`), then
/// comp rows ids[t][0 .. count[t]) (count may be null); a row is `dim` floats, the value its first `dim_v`.
/// out[t][h][0 .. dim_v) (row stride `dim`) = sum_j softmax(q . k_j scale, sink)_j k_j[0 .. dim_v).  `scratch` holds
/// hy4flash_mla_attn_scratch floats.  H a multiple of 16, dim_v a multiple of 256 up to 1024.
int64_t hy4flash_mla_attn_scratch(int64_t n_tokens, int n_heads, int dim_v, int64_t max_keys);
void hy4flash_mla_attn(const float* q, const float* raw, int64_t ring, const int32_t* pos, int window, const float* comp,
                       int64_t comp_stride, const int32_t* ids, const int32_t* count, int64_t id_cap,
                       const float* sinks, float scale, int n_heads, int dim, int dim_v, int64_t n_tokens, float* out,
                       float* scratch, void* stream);

/// Every head's own matrix at once (the MLA's wk_b / wv_b): y[t][h][r] = sum_k W_h[r][k] x[t][h][k] for r < R, k < K,
/// W the H matrices one after another, each R rows of K in Q8_0 (`rows`: the engine's kNativeQ8Rows order, each row's
/// int8 values then its FP16 scales; else GGUF blocks).  x and y are F32 at the given strides (floats between tokens
/// and between heads), so the heads' slices are read and written where they lie.  T <= 8.
void hy4flash_heads_gemv_q8_0(const void* w, bool rows, int64_t K, int64_t R, int64_t H, const float* x, int64_t xs_t,
                              int64_t xs_h, float* y, int64_t ys_t, int64_t ys_h, int64_t n_tokens, void* stream);

/// The streams' read before a sub-layer in one kernel (hy4flash_hc_mix with the mixes it reads computed in place, then
/// ds41_hc_collapse): mix = fn . x[t] (fn [n_mix][4N], the hc_*_fn tensor), pre / post as hy4flash_hc_mix, then
/// y[t] = sum_s pre[s] x[t][s].  post may be null (the head's read, n_mix 4).
void hy4flash_hc_read(const float* x, const float* fn, int n_mix, const float* scale, const float* base, float rms_eps,
                      float hc_eps, float magnitude, float* pre, float* post, float* y, int64_t n_embd,
                      int64_t n_tokens, void* stream);

/// The K row into the cells in one kernel (hy4flash_kv_finish, ds41_rope on its tail at the token's position with base
/// `freq_base`, NORM order, then ds41_ring_store): raw [T][R + P] -> cells[pos % ring].
void hy4flash_kv_store(const float* raw, const float* w, float eps, const int32_t* pos, float freq_base,
                       float* cells, int64_t ring, int64_t rank, int64_t rope, int64_t n_tokens, void* stream);

/// The query's rotated tail into the full rows in one kernel (ds41_rope on q's tail, then hy4flash_q_split's tail
/// copy): qf[t][h][R + i] = rope(q[t][h][nope + i]).  q itself is left as it is (its nope part feeds wk_b).
void hy4flash_q_tail(const float* q, const int32_t* pos, float freq_base, float* qf, int64_t heads, int64_t nope,
                     int64_t rope, int64_t rank, int64_t n_tokens, void* stream);

/// glm5_router_sigmoid in one pass: a work-group a token, a work-item an expert; each expert's rank in the order
/// (larger sigmoid(logit) + bias, then lower index) from the scores in SLM, the top k written in that order.  The
/// same picks, order and weights (the norm's sum over the same sub-group of 32) as glm5_router_sigmoid.
/// n_expert <= 1024, k <= 32.
void hy4flash_router_topk(const float* logits, const float* bias, int n_tokens, int n_expert, int k, bool norm,
                          float scale, int32_t* ids, float* weights, void* stream);

/// ds41_idx_scores with 16 lanes a pool (two pools a sub-group of 32) and a lane a head (each head's dot in the same order, the heads'
/// sum in order by one lane: the same scores); work-groups past the visible pools only write -inf.
void hy4flash_idx_scores(const float* q, const float* w, const float* keys, int64_t key_stride,
                         const int32_t* n_visible, int n_heads, int dim, int64_t n_tokens, int64_t score_stride,
                         float* scores, void* stream);

/// The streams' mixes split over the row (f32 product fn [n_mix][4N] . x[t] on 8 work-groups was ~30 GB/s): kHcSplits
/// work-groups a token each sum their part of the products and of x's squares into `partial` (T * kHcSplits *
/// (n_mix + 1) floats), then one sub-group a token adds the parts in order and makes pre / post as hy4flash_hc_mix.
constexpr int kHcSplits = 48;

/// hy4flash_mla_attn on Xe's matrix engines for a prompt's chunk (any number of tokens): rows of dim (576) floats, K the
/// whole row and V its first dim_v (512), FP16 rows and products (q as FP16 hi + lo) with FP32 sums.  The same
/// arguments as hy4flash_mla_attn without its scratch; false (nothing done) where the device or the shapes do not
/// take it (no XMX, another width, heads not a multiple of 16): the caller then takes hy4flash_mla_attn.
bool hy4flash_attn_xmx(const float* q, const float* raw, int64_t ring, const int32_t* pos, int window,
                       const float* comp, int64_t comp_stride, const int32_t* ids, const int32_t* count, int64_t id_cap,
                       const float* sinks, float scale, int n_heads, int dim, int dim_v, int64_t n_tokens, float* out,
                       void* stream);
void hy4flash_hc_mix_split(const float* x, const float* fn, int n_mix, const float* scale, const float* base,
                           float rms_eps, float hc_eps, float magnitude, float* pre, float* post, float* partial,
                           int64_t n_embd, int64_t n_tokens, void* stream);

}  // namespace strata::kernels
