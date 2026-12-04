// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/plain_prompt_hy4flash.cpp - Hy4-flash's prompt in chunks of batched products (PlainModel::prompt).
//
// The block of src/core/plain_hy4flash.cpp (after llama.cpp's hy_v4_flash graph, PR #32517 at b7c3f5d; MIT License,
// Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE), T tokens at a time: every quantized
// projection a matrix product of the chunk's rows (the int8 products where the weight's type and shape are theirs,
// else from FP16), each head's wk_b / wv_b a product of that head's rows, the F32 ones (the indexer, the router) F32
// products, the routed experts grouped by expert (prompt_routed, on the latent rows).  The streams' mixes, the K rows,
// the indexer's rows and pools take the chunk's rows at once; the indexer's selection and the attention run on the
// window kernels a max_t of the chunk's tokens at a time (their scratch is the window's), every row they read already
// stored (a sliding-window layer's ring holds the window and a chunk).  The MTP block (the last stage, with drafts)
// reads the chunk's rows as its windows would (mtp_prompt): token q with the trunk's row q - 1.  The state is left as
// the windows leave it.
#include "strata/core/plain_model.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/ds41.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/hy4flash.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "plain_prompt.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <exception>
#include <map>
#include <thread>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {
constexpr int kHC = 4, kHMix = 2 * kHC;
constexpr float kNoClamp = INFINITY;            // the dense FFN's and the shared expert's SwiGLU (plain_hy4flash.cpp)
constexpr float kEngramEps = 1.1920929e-07f;    // llama.cpp's HY_V4_FLASH_ENGRAM_EPS
int file_type(int t) { return t == k::kNativeQ6KRows ? 14 : t == k::kNativeQ8Rows ? 8 : t; }
}  // namespace

bool PlainModel::prompt_chunks_hy4flash(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                                        std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, QL = s.q_lora_rank, R = s.kv_lora_rank, RP = s.rope_dims, QK = s.key_length_mla,
                  NOPE = QK - RP, VD = s.value_length_mla, ID = s.idx_key_length, IH = s.idx_n_head, E = s.n_expert,
                  K = s.n_expert_used, LAT = exp_embd(), KW = R + RP, WIN = s.sliding_window, MT = opt_.max_t,
                  KP = std::max<int64_t>(1, s.idx_kpool), U = P.T, RW = s.engram_n_heads * s.engram_head_dim;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps, mag = (float) s.hc_magnitude;
    const bool mtp = has_mtp_ && n_snap_ >= 1;
    // XEMAYA_HY4FLASH_PROMPT_ATTN=ref: the chunk's attention on the window kernel (hy4flash_mla_attn) only
    static const bool check_attn = [] {
        const char* v = std::getenv("XEMAYA_HY4FLASH_CHECK");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    static const bool xmx_attn = [] {
        const char* v = std::getenv("XEMAYA_HY4FLASH_PROMPT_ATTN");
        return v == nullptr || std::strcmp(v, "ref") != 0;
    }();
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    prefill::Gemm& gm = pg.gemm;
    static const bool dense_env = [] {   // STRATA_PLAIN_DENSE_MMQ=0: every dense product from FP16
        const char* v = std::getenv("STRATA_PLAIN_DENSE_MMQ");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool dense_on = dense_env && prefill::mmq::chosen();
    // x [T][n_in] (contiguous rows) through a quantized weight into y [T][n_out]: int8 where the weight's type and
    // shape are the int8 products', else from an FP16 copy of x
    auto prod = [&](int type, const void* w, int64_t n_in, int64_t n_out, const float* x, float* y, int64_t T) {
        if (dense_on && prefill::mmq::supported(type) && n_out % 128 == 0 && n_in % 32 == 0) {
            prefill::mmq::quantize(x, nullptr, P.xq, type, n_in, n_in, T, cs);
            prefill::mmq::Product p;
            p.w = w; p.type = type; p.w_rows = n_out; p.w_cols = n_in; p.n = 1; p.xq = P.xq;
            p.bounds = P.dense_bounds; p.ids = P.identity; p.total_rows = T; p.max_rows = T;
            p.dst = y; p.ld_dst = n_out;
            pg.mmq.run(p, cs);
            return;
        }
        k::f32_to_f16_bulk(x, P.x16, T * n_in, cs);
        gm.native(P.x16, type, w, y, T, n_out, n_in, n_out);
    };
    auto dense = [&](const W& w, const float* x, float* y, int64_t T) { prod(w.type, w.data, w.n_in, w.n_out, x, y, T); };
    // XeMaya: a 3D weight's H heads (each hb bytes, n_in -> n_out) over head-major rows x [H][T][n_in] into
    // y [H][T][n_out]: one quantize and one grouped launch, the heads as the groups (a head's weights hb bytes after
    // the last), instead of a launch a head (wk_b / wv_b: 64 launches a block, ~54 us each on the B70 for 512 rows).
    // XEMAYA_HY4FLASH_HEADS_LOOP=1: a product a head, as before
    static const bool heads_loop = [] {
        const char* v = std::getenv("XEMAYA_HY4FLASH_HEADS_LOOP");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    auto heads = [&](int type, const void* w, size_t hb, int64_t H, int64_t n_in, int64_t n_out, const float* x, float* y,
                     int64_t T) {
        const bool grouped = !heads_loop && dense_on && prefill::mmq::supported(type) && n_out % 128 == 0 && n_in % 32 == 0;
        int32_t* bounds = nullptr;
        if (grouped) {   // the groups' rows [h T, (h + 1) T): a device table a stage and length, made once
            static std::mutex bmu;
            static std::map<std::tuple<const PlainModel*, int64_t, int64_t>, int32_t*> btab;
            std::lock_guard<std::mutex> lock(bmu);
            int32_t*& d = btab[std::make_tuple(this, H, T)];
            if (d == nullptr) {
                std::vector<int32_t> hbnd((size_t) H + 1);
                for (int64_t h = 0; h <= H; ++h) hbnd[(size_t) h] = (int32_t) (h * T);
                if (!strata::gpu::alloc_device((void**) &d, hbnd.size() * 4) ||
                    !strata::gpu::copy(d, hbnd.data(), hbnd.size() * 4))
                    d = nullptr;
            }
            bounds = d;
        }
        if (bounds == nullptr) {
            for (int64_t h = 0; h < H; ++h)
                prod(type, (const uint8_t*) w + (size_t) h * hb, n_in, n_out, x + h * T * n_in, y + h * T * n_out, T);
            return;
        }
        prefill::mmq::quantize(x, nullptr, P.xq, type, n_in, n_in, H * T, cs);
        prefill::mmq::Product p;
        p.w = w; p.type = type; p.w_rows = n_out; p.w_cols = n_in; p.expert_bytes = hb; p.n = (int) H; p.xq = P.xq;
        p.bounds = bounds; p.ids = P.identity; p.total_rows = H * T; p.max_rows = T; p.rows = H * T;
        p.dst = y; p.ld_dst = n_out;
        pg.mmq.run(p, cs);
    };
    auto f32 = [&](const float* x, int64_t n_in, const float* w, float* y, int64_t n_out, int64_t T) {
        k::f32_gemm_rows(x, n_in, w, y, n_out, n_in, n_out, T, cs);
    };
    static const bool cpu_env = [] {
        const char* v = std::getenv("STRATA_PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    // IntelAIWay P4.1 (test, STRATA_P41_CPU_FIRST_ONLY=1): only the first stage gives the CPU workers a share, so a
    // layer split's prompt pipeline keeps the workers to one stage (plain_prompt.cpp's pipe condition)
    static const bool cpu_first_only = [] {
        const char* v = std::getenv("STRATA_P41_CPU_FIRST_ONLY");
        return v != nullptr && v[0] == '1';
    }();
    const bool cpu_share = cpu_env && strata::prefill::cpu_share_setting() != 0.0 && split_.c > 0.0 && split_.p > 0.0 &&
                           P.cpu_cap > 0 && (!cpu_first_only || first());
    static const bool profile = std::getenv("STRATA_PROMPT_PROFILE") != nullptr;
    // 0 the streams, 1 the attention's projections, 2 the indexer, 3 the attention, 4 its output, 5 the grouping, 6 the
    // experts, 7 the shared expert and the router, 8 Engram, 9 the chunk's copies, 10 the head and the MTP block, 11 the
    // host's staging (tokens, embeddings, Engram's rows), 12 the hand-off's copy in, 13 the end of a chunk (its sync);
    // a stage's, summed over a prompt's calls (a layer split calls once a step), said after its last
    static std::map<const PlainModel*, std::array<double, 15>> stage_all;
    static std::mutex stage_mu;   // (the stages run side by side: prompt_split's pipeline)
    std::array<double, 15>& stage_ms = [&]() -> std::array<double, 15>& {
        std::lock_guard<std::mutex> lock(stage_mu);
        return stage_all[this];
    }();
    if (c_begin == 0) stage_ms.fill(0.0);
    auto t_mark = std::chrono::steady_clock::now();
    auto mark = [&](int stage) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        if (pg.xs != nullptr) strata::gpu::stream_sync(pg.xs);
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
        t_mark = now;
    };
    // IntelAIWay P4.1 diagnostic: the routed experts' counts and timers summed over the prompt's chunks, as stage_ms
    static std::map<const PlainModel*, PromptRouted> rst_all;
    PromptRouted& rst = [&]() -> PromptRouted& {
        std::lock_guard<std::mutex> lock(stage_mu);
        return rst_all[this];
    }();
    if (c_begin == 0) rst = PromptRouted{};
    if (!pg.identity) {
        int64_t hmax = 1;   // (the per-head products' rows: every head's T)
        for (const HBlock& hb : hblocks_) hmax = std::max(hmax, hb.heads);
        prefill::mmq::iota(P.identity, std::max({P.T * K, P.T, hmax * P.T}), cs);
        pg.identity = true;
    }
    // iHC's write keeps each stream's own residual: glm5_hc_post with an identity comb, a token's 16 values
    for (int64_t t = 0; t < U; ++t)
        for (int a = 0; a < kHC * kHC; ++a) P.h_one[t * kHC * kHC + a] = (a % (kHC + 1)) == 0 ? 1.0f : 0.0f;

    // ---- a block's attention on T rows of hn (positions at mo of the chunk's records) into out (post-normed)
    auto attention = [&](const HBlock& b, int64_t l, int64_t T, int64_t mo, const float* hn, float* outm) {
        const int64_t H = b.heads;
        const int32_t* mpos = P.d_meta + mo;
        const int32_t* nvis = P.d_meta + U + mo;
        k::Ds41Rope rq;   // NORM RoPE on the head's last RP dims, the layer's base, no scaling
        rq.n_rot = (int) RP;
        rq.freq_base = (float) (b.swa ? s.rope_base_swa : s.rope_base);
        rq.n_ctx_orig = (int) s.context_length;
        const int64_t ring = b.swa ? h_ring_ : opt_.max_cells;
        dense(b.q_a, hn, P.g_qa, T);
        dense(b.kv_a, hn, P.h_kvr, T);   // (the gate after the attention: its rows share the attention's region)
        if (b.idx) {
            f32(hn, N, b.idx_k, P.h_ikr, ID, T);
            f32(hn, N, b.idx_proj, P.g_iw, IH, T);
            k::scale_inplace(P.g_iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
        }
        k::hy4flash_kv_store(P.h_kvr, b.kv_a_norm, eps, mpos, rq.freq_base, h_kv_[(size_t) l], ring, R, RP, T, cs);
        k::native_qsa_rms_norm_weighted(P.g_qa, b.q_a_norm, P.g_qr, (int) QL, (int) T, eps, cs);
        dense(b.q_b, P.g_qr, P.h_q, T);
        if (b.idx) f32(P.g_qr, QL, b.idx_q_b, P.g_iq, IH * ID, T);
        mark(1);
        // q's nope part head-major into qn (its tail as it is into qf, then rotated over it), each head's wk_b
        k::hy4flash_q_split(P.h_q, P.h_qn, P.h_qf, H, NOPE, RP, R, T, cs);
        k::hy4flash_q_tail(P.h_q, mpos, rq.freq_base, P.h_qf, H, NOPE, RP, R, T, cs);
        const size_t kb = k::native_mmvq_weight_bytes(file_type(b.k_b.type), (int) NOPE, (int) R);
        heads(b.k_b.type, b.k_b.data, kb, H, NOPE, R, P.h_qn, P.h_absT, T);
        k::hy4flash_q_join(P.h_absT, P.h_qf, H, R, RP, T, cs);
        const float scale = 1.0f / std::sqrt((float) QK);
        if (b.idx) {   // the chunk's indexer rows (value | gate of the normed key) and the pools they close
            k::native_qsa_rms_norm_weighted(P.h_ikr, b.idx_k_norm, P.g_ik, (int) ID, (int) T, eps, cs);
            f32(P.g_ik, ID, b.idx_value, P.h_ikr, ID, T);
            f32(P.g_ik, ID, b.idx_gate, P.g_ig, ID, T);
            k::hy4flash_rows_store2(P.h_ikr, P.g_ig, mpos, h_icache_[(size_t) l], ID, ID, opt_.max_cells, T, cs);
            k::hy4flash_idx_pool(h_icache_[(size_t) l], b.idx_ape, b.idx_comp_norm, eps, mpos, (int) KP, (int) RP,
                                 rq.freq_base, h_pooled_[(size_t) l], ID, T, cs);
            k::Ds41Rope ri = rq;
            ri.offset = (int) (ID - RP);
            k::ds41_rope(P.g_iq, mpos, ri, false, IH, ID, T, cs);
            mark(2);
        }
        // the selection a window's tokens at a time (the window's scores and pools), each token's cells into the
        // chunk's rows of h_sel
        if (b.idx)
            for (int64_t t0 = 0; t0 < T; t0 += MT) {
                const int64_t w = std::min<int64_t>(MT, T - t0);
                k::hy4flash_idx_scores(P.g_iq + t0 * IH * ID, P.g_iw + t0 * IH, h_pooled_[(size_t) l], ID, nvis + t0,
                                       (int) IH, (int) ID, w, h_pools_, d_scores_, cs);
                k::ds41_topk(d_scores_, nvis + t0, (int) h_pool_cap_, w, h_pools_, h_pids_, h_pcnt_, cs);
                k::hy4flash_expand_sel(h_pids_, h_pcnt_, mpos + t0, (int) KP, h_pool_cap_, P.h_sel + t0 * h_sel_cap_,
                                       P.h_selcnt + t0, h_sel_cap_, w, cs);
            }
        // the attention: the chunk at once on the matrix engines (hy4flash_attn_xmx), else a window's tokens at a
        // time (the window's scratch)
        const float* comp = b.idx ? h_kv_[(size_t) l] : nullptr;
        const int win = b.idx ? 1 : (int) WIN;
        auto window_attn = [&](float* att) {
            for (int64_t t0 = 0; t0 < T; t0 += MT) {
                const int64_t w = std::min<int64_t>(MT, T - t0);
                k::hy4flash_mla_attn(P.h_qf + t0 * H * KW, h_kv_[(size_t) l], ring, mpos + t0, win, comp, b.idx ? KW : 0,
                                     b.idx ? P.h_sel + t0 * h_sel_cap_ : nullptr, b.idx ? P.h_selcnt + t0 : nullptr,
                                     b.idx ? h_sel_cap_ : 0, b.sinks, scale, (int) H, (int) KW, (int) R, w,
                                     att + t0 * H * KW, h_mla_scratch_, cs);
            }
        };
        const bool fast = xmx_attn && k::hy4flash_attn_xmx(P.h_qf, h_kv_[(size_t) l], ring, mpos, win, comp, KW,
                                                           b.idx ? P.h_sel : nullptr, b.idx ? P.h_selcnt : nullptr,
                                                           b.idx ? h_sel_cap_ : 0, b.sinks, scale, (int) H, (int) KW,
                                                           (int) R, T, P.h_att, cs);
        if (!fast) window_attn(P.h_att);
        if (fast && check_attn) {   // XEMAYA_HY4FLASH_CHECK=1: the window kernel on the same rows, compared
            static std::map<const PlainModel*, std::pair<float*, size_t>> chks;   // a stage's own (its device's)
            static std::mutex chks_mu;
            std::pair<float*, size_t>& ch = [&]() -> std::pair<float*, size_t>& {
                std::lock_guard<std::mutex> lock(chks_mu);
                return chks[this];
            }();
            float*& chk = ch.first;
            size_t& chk_n = ch.second;
            const size_t want = (size_t) (T * H * KW);
            if (chk_n < want) {
                if (chk != nullptr) strata::gpu::free(chk);
                chk = nullptr;
                chk_n = strata::gpu::alloc_device((void**) &chk, want * 4) ? want : 0;
            }
            if (chk != nullptr) {
                window_attn(chk);
                std::vector<float> a(want), c(want);
                strata::gpu::stream_sync(cs);
                strata::gpu::copy(a.data(), P.h_att, want * 4);
                strata::gpu::copy(c.data(), chk, want * 4);
                double md = 0, mx = 0, sd = 0, sr = 0;
                for (int64_t i = 0; i < T * H; ++i)
                    for (int64_t d = 0; d < R; ++d) {
                        const double x = a[(size_t) (i * KW + d)], y = c[(size_t) (i * KW + d)];
                        md = std::max(md, std::fabs(x - y));
                        mx = std::max(mx, std::fabs(y));
                        sd += (x - y) * (x - y);
                        sr += y * y;
                    }
                std::fprintf(stderr, "strata plain: prompt attention check, block %lld (%s), %lld tokens: max |new - ref| "
                                     "%.3g of max |ref| %.3g, rms rel %.3g\n", (long long) l, b.swa ? "window" : "sparse",
                             (long long) T, md, mx, sr > 0 ? std::sqrt(sd / sr) : 0.0);
            }
        }
        mark(3);
        // each head's latent sums through its wv_b, the sigmoid gate, attn_output, the post-attention norm
        k::hy4flash_heads_out(P.h_att, P.h_latT, H, R, RP, T, cs);
        const size_t vb = k::native_mmvq_weight_bytes(file_type(b.v_b.type), (int) R, (int) VD);
        heads(b.v_b.type, b.v_b.data, vb, H, R, VD, P.h_latT, P.h_voT, T);
        k::glm5_transpose_abd(P.h_voT, P.h_vo, H, T, VD, cs);
        dense(b.gate, hn, P.h_gate, T);   // hn is the block row still
        k::hy4flash_sigmoid_mul(P.h_vo, P.h_gate, T * H * VD, cs);
        dense(b.o, P.h_vo, P.h_mo, T);
        k::native_qsa_rms_norm_weighted(P.h_mo, b.attn_post, outm, (int) N, (int) T, eps, cs);
        mark(4);
    };

    // ---- a block's FFN on T rows of hn into out (post-normed); routes: this MoE layer's routing record or null
    auto ffn = [&](const HBlock& b, int64_t l, int64_t ml, int64_t T, float* hn, float* outm, int32_t* routes) {
        const int64_t FW = b.ffn_gate.n_out;
        auto gate_up_down = [&](float* y) {   // the dense FFN's or the shared expert's, unclamped
            dense(b.ffn_gate, hn, P.g_ffg, T);
            dense(b.ffn_up, hn, P.g_ffu, T);
            k::glm5_swiglu_clamp(P.g_ffg, P.g_ffu, P.g_ffg, T * FW, kNoClamp, cs);
            dense(b.ffn_down, P.g_ffg, y, T);
        };
        if (l < s.n_dense_lead) {
            gate_up_down(P.h_mo);
        } else {
            f32(hn, N, b.router, P.rlog, E, T);
            const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
            k::hy4flash_router_topk(P.rlog, b.router_b, (int) T, (int) E, (int) K, s.expert_weights_norm, scale, P.ids,
                                    P.w, cs);
            gate_up_down(P.shared);   // first: its FP16 input copy (x16) is the routed rows' after it
            const bool latent = b.routed_down.data != nullptr;
            float* xin = hn;
            if (latent) {
                dense(b.routed_down, hn, P.h_lat, T);
                xin = P.h_lat;
            }
            if (!P.int8) k::f32_to_f16_bulk(xin, P.x16, T * LAT, cs);   // the FP16 path's routed rows
            mark(7);
            float* hn_keep = P.hn;
            P.hn = xin;   // prompt_routed reads its rows from P.hn (exp_embd() wide)
            const bool ok = prompt_routed(ml, T, cpu_share, false, INT64_MAX, routes, [&](int stage) { mark(stage == 1 ? 5 : 6); }, rst, err);
            P.hn = hn_keep;
            if (!ok) return false;
            if (latent) {
                k::hy4flash_moe_combine(P.parts, P.w, nullptr, P.h_lat_out, LAT, (int) K, T, cs);
                dense(b.routed_up, P.h_lat_out, P.h_mo, T);
                k::add_inplace(P.h_mo, P.shared, T * N, cs);
            } else {
                k::hy4flash_moe_combine(P.parts, P.w, P.shared, P.h_mo, N, (int) K, T, cs);
            }
        }
        k::native_qsa_rms_norm_weighted(P.h_mo, b.ffn_post, outm, (int) N, (int) T, eps, cs);
        mark(7);
        return true;
    };

    // the streams' read before a sub-layer: pre (the read) and post (the write) from the mixes, the collapse, the norm
    auto read = [&](const float* fn, const float* scale, const float* base, const float* norm, int64_t T) {
        k::hy4flash_hc_mix_split(P.g_hs, fn, kHMix, scale, base, eps, hc_eps, mag, P.d_pre[0], P.g_post, P.g_mixes, N, T,
                                 cs);
        k::ds41_hc_collapse(P.g_hs, P.d_pre[0], P.g_y, N, T, cs);
        k::native_qsa_rms_norm_weighted(P.g_y, norm, P.hn, (int) N, (int) T, eps, cs);
        mark(0);
    };

    try {
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(disp_.usage.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        const bool need_emb = first() || mtp;
        if (!first())   // the streams handed on, into this stage's own pinned rows
            std::memcpy(hand_host_, hand_in, (size_t) ((c_last - c_begin) * hand_w_) * 4);
        // Engram's table is read in place from the files and is larger than RAM: every row the call's tokens will
        // read is asked of the kernel at once, on a thread beside the chunks (the reads below then wait on fewer)
        for (int64_t c = c_begin; c < c_last; ++c) {
            const int32_t tok = tokens[c];
            if (tok >= 0 && tok < n_vocab_ && pos + c < opt_.max_cells) h_dtok_[pos + c] = tok;
        }
        // (XeMaya: the whole prompt's rows at the stage's first call, on a thread that outlives the call: a layer
        //  split calls once a chunk, and asking a chunk's rows only at its call left them to be read as it ran - stage
        //  0's staging 1.3 s at 3.9K tokens once the embeddings stopped hiding it.  Joined at the prompt's last call,
        //  or the next prompt's first)
        struct Ahead {
            std::thread t;
            ~Ahead() { if (t.joinable()) t.join(); }
        };
        static std::mutex ahead_mu;
        static std::map<const PlainModel*, Ahead> ahead_all;
        if (!h_eng_local_.empty() && c_begin == 0) {
            for (int64_t c = c_last; c < n && pos + c < opt_.max_cells; ++c)
                if (tokens[c] >= 0 && tokens[c] < n_vocab_) h_dtok_[pos + c] = tokens[c];
            std::lock_guard<std::mutex> lock(ahead_mu);
            Ahead& a = ahead_all[this];
            if (a.t.joinable()) a.t.join();
            a.t = std::thread([this, n, pos] {
                for (int64_t c = 0; c < n && pos + c < opt_.max_cells; ++c)
                    for (int64_t l : h_eng_local_) hy4flash_engram_prefetch(hblocks_[(size_t) l], pos + c);
            });
        }
        struct JoinAtEnd {
            bool on;
            const PlainModel* m;
            ~JoinAtEnd() {
                if (!on) return;
                std::lock_guard<std::mutex> lock(ahead_mu);
                auto it = ahead_all.find(m);
                if (it != ahead_all.end() && it->second.t.joinable()) it->second.t.join();
            }
        } join_at_end{c_end >= n, this};
        mark(12);
        for (int64_t c0 = c_begin; c0 < c_last; c0 += P.T) {
            const int64_t T = std::min<int64_t>(P.T, c_last - c0), p0 = pos + c0;
            float* hand = hand_host_ != nullptr ? hand_host_ + (c0 - c_begin) * hand_w_ : nullptr;
            // the chunk's staging on the host: the tokens, the embeddings, the records, Engram's rows
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = tokens[c0 + t];
                if (tok < 0 || tok >= n_vocab_ ||
                    (need_emb && !k::cpu::native_row_to_float(emb_type_, emb_ + (size_t) tok * emb_row_, P.emb + t * N, N))) {
                    err = "plain prompt: a token is out of the vocabulary";
                    return false;
                }
                if (p0 + t >= opt_.max_cells) { err = "plain prompt: the context is full"; return false; }
                h_dtok_[p0 + t] = tok;
                P.h_meta[t] = (int32_t) (p0 + t);
                P.h_meta[U + t] = (int32_t) ((p0 + t) / KP);   // the pools that end before the token's own group
            }
            mark(14);
            if (!h_eng_local_.empty()) {   // the table rows of every token and module, read on a few threads
                std::atomic<int64_t> next{0};
                std::atomic<bool> bad{false};
                const int64_t jobs = (int64_t) h_eng_local_.size() * T;
                auto work = [&] {
                    for (int64_t i = next.fetch_add(16); i < jobs && !bad; i = next.fetch_add(16))
                        for (int64_t q = i; q < std::min(jobs, i + 16); ++q) {
                            const int64_t j = q / T, t = q % T;
                            bool keep = true;
                            if (!hy4flash_engram_rows(hblocks_[(size_t) h_eng_local_[(size_t) j]], p0 + t,
                                                      P.h_eng + (j * U + t) * RW, keep))
                                bad = true;
                            P.h_hkeep[j * (U + 4) + t] = keep ? 1.0f : 0.0f;
                        }
                };
                const int nt = (int) std::max<int64_t>(1, std::min<int64_t>({16, (int64_t) std::thread::hardware_concurrency(), jobs / 64 + 1}));
                std::vector<std::thread> th;
                for (int i = 1; i < nt; ++i) th.emplace_back(work);
                work();
                for (auto& x : th) x.join();
                if (bad) { err = "plain prompt: an Engram table row could not be read"; return false; }
            }
            mark(11);
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!(first() ? strata::gpu::copy_async(P.x, P.emb, (size_t) (T * N) * 4, cs)
                          : strata::gpu::copy_async(P.g_hs, hand, (size_t) (T * kHC * N) * 4, cs)) ||
                !strata::gpu::copy_async(P.d_meta, P.h_meta, (size_t) (2 * U) * 4, cs) ||
                !strata::gpu::copy_async(P.g_comb, P.h_one, (size_t) (T * kHC * kHC) * 4, cs) ||
                !strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (first()) k::glm5_hc_init(P.x, P.g_hs, N, T, cs);
            mark(9);
            size_t eng_at = 0;
            for (int64_t l = lb_; l < le_; ++l) {
                const HBlock& b = hblocks_[(size_t) l];
                if (b.eng >= 0) {   // Engram: the staged, normed table rows through engram_kv, gated into the streams
                    if (!strata::gpu::copy_async(P.d_engr, P.h_eng + (int64_t) eng_at * U * RW, (size_t) (T * RW) * 4, cs) ||
                        !strata::gpu::copy_async(P.h_keep, P.h_hkeep + (int64_t) eng_at * (U + 4), (size_t) T * 4, cs)) {
                        err = std::string("plain prompt: Engram's rows: ") + strata::gpu::last_error();
                        return false;
                    }
                    dense(b.eng_kv, P.d_engr, P.d_engkv, T);
                    k::hy4flash_engram_gate(P.g_hs, P.d_engkv, b.eng_kv_b, b.eng_gate, b.eng_gamma, b.eng_hc_scale,
                                            P.h_keep, kEngramEps, N, T, cs);
                    ++eng_at;
                    mark(8);
                }
                read(b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, b.attn_norm, T);
                attention(b, l, T, 0, P.hn, P.mix);
                k::glm5_hc_post(P.mix, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs);
                read(b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, b.ffn_norm, T);
                const int64_t ml = s.moe_index(l);
                if (!ffn(b, l, ml, T, P.hn, P.moe_out,
                         routes.empty() || ml < 0 ? nullptr : routes.data() + ml * P.T * K))
                    return false;
                k::glm5_hc_post(P.moe_out, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs);
            }
            if (!last() && !strata::gpu::copy_async(hand, P.g_hs, (size_t) (T * kHC * N) * 4, cs)) {
                err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                return false;
            }
            const bool final_chunk = c0 + T >= n;
            if (last()) {
                // the head's read (its own pre over the streams) and the output norm: every row for the MTP block, else
                // the last one
                const int64_t r0 = mtp ? 0 : T - 1, nr = T - r0;
                k::hy4flash_hc_mix_split(P.g_hs + r0 * kHC * N, h_head_fn_, kHC, h_head_scale_, h_head_base_, eps, hc_eps,
                                         mag, P.d_pre[0], nullptr, P.g_mixes, N, nr, cs);
                k::ds41_hc_collapse(P.g_hs + r0 * kHC * N, P.d_pre[0], P.g_y, N, nr, cs);
                k::native_qsa_rms_norm_weighted(P.g_y, out_norm_, P.h_trunk + r0 * N, (int) N, (int) nr, eps, cs);
                if (final_chunk) {   // the last token's logits, by the decode's head
                    head_logits(P.h_trunk + (T - 1) * N, 1, cs);
                    k::SamplerParams sp = sampler_;
                    sp.counter = (uint64_t) (p0 + T - 1);
                    k::sample_tokens(logits_, 1, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
                }
                if (mtp) {
                    // the MTP row at position q reads token q and the trunk's row at q - 1: the chunk's rows 0 .. T - 2
                    // and, for its first position, the row before the chunk (mtp_hprev_, when it is that one)
                    const bool prev = p0 > 0 && mtp_hprev_pos_ == p0 - 1;
                    const int64_t skip = prev ? 0 : 1, m = T - skip;
                    bool ok = !prev || strata::gpu::copy_async(P.h_mtph, mtp_hprev_, (size_t) N * 4, cs);
                    if (ok && T > 1)
                        ok = strata::gpu::copy_async(P.h_mtph + N, P.h_trunk, (size_t) ((T - 1) * N) * 4, cs);
                    ok = ok && strata::gpu::copy_async(mtp_hprev_, P.h_trunk + (T - 1) * N, (size_t) N * 4, cs);
                    if (ok && m > 0) ok = strata::gpu::copy_async(P.x, P.emb + skip * N, (size_t) (m * N) * 4, cs);
                    if (!ok) {
                        err = std::string("plain prompt: the MTP block's rows: ") + strata::gpu::last_error();
                        return false;
                    }
                    mtp_hprev_pos_ = p0 + T - 1;
                    if (m > 0) {
                        // eh_proj([enorm(e) | hnorm(h)]), then an ordinary sparse layer with a plain residual
                        const int64_t Lm = s.n_layer;
                        const HBlock& bm = hblocks_[(size_t) Lm];
                        k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) m, eps, cs);
                        k::native_qsa_rms_norm_weighted(P.h_mtph + skip * N, mtp_hnorm_, P.mix, (int) N, (int) m, eps, cs);
                        k::concat_rows(P.qfull, P.hn, P.mix, N, m, cs);
                        dense(mtp_eh_, P.qfull, P.x, m);
                        k::native_qsa_rms_norm_weighted(P.x, bm.attn_norm, P.hn, (int) N, (int) m, eps, cs);
                        attention(bm, Lm, m, skip, P.hn, P.mix);
                        k::add_inplace(P.x, P.mix, m * N, cs);
                        k::native_qsa_rms_norm_weighted(P.x, bm.ffn_norm, P.hn, (int) N, (int) m, eps, cs);
                        if (!ffn(bm, Lm, n_moe_ - 1, m, P.hn, P.moe_out, nullptr)) return false;
                    }
                    if (final_chunk) {   // spec_start reads the trunk's last row from mtp_h_
                        if (!strata::gpu::copy_async(mtp_h_, mtp_hprev_, (size_t) N * 4, cs)) {
                            err = std::string("plain prompt: the MTP block's rows: ") + strata::gpu::last_error();
                            return false;
                        }
                        mtp_h_set_ = true;
                    }
                }
                mark(10);
            }
            // the host's staging is rewritten by the next chunk: everything that reads it is done first
            if (!strata::gpu::stream_sync(cs)) {
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
            mark(13);
            if (!routes.empty()) {   // the prompt's routings, as plain_prompt.cpp counts them (the trunk's layers)
                for (int64_t ml : moe_local_) {
                    if (mtp && ml == n_moe_ - 1) continue;
                    for (int64_t i = 0; i < T * K; ++i)
                        ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (c_end < n) return true;   // a layer split's chunk: the stage's part of the prompt goes on with the next
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    if (profile)
        std::fprintf(stderr, "strata plain: Hy4-flash prompt of %lld tokens (blocks %lld..%lld, chunks of %lld): streams "
                             "%.1f ms, attention projections %.1f, indexer %.1f, attention %.1f, its output %.1f, grouping "
                             "%.1f, experts %.1f, shared expert and router %.1f, Engram %.1f, copies %.1f, head and MTP "
                             "%.1f, host staging (Engram's rows) %.1f, hand-off in %.1f, chunk ends %.1f, tokens and embeddings %.1f; experts not in VRAM %lld, on the "
                             "CPU %lld (%lld rows)\n",
                     (long long) n, (long long) lb_, (long long) le_ - 1, (long long) P.T, stage_ms[0], stage_ms[1],
                     stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5], stage_ms[6], stage_ms[7], stage_ms[8],
                     stage_ms[9], stage_ms[10], stage_ms[11], stage_ms[12], stage_ms[13], stage_ms[14], (long long) rst.miss_n,
                     (long long) rst.cpu_n, (long long) rst.cpu_rows);
    if (profile)   // IntelAIWay P4.1 diagnostic: the experts' time split (prompt_routed's own timers)
        std::fprintf(stderr, "strata plain: Hy4-flash prompt experts (blocks %lld..%lld): read-ahead waits %.1f ms, "
                             "pinned-half copies %.1f, half waits %.1f\n", (long long) lb_, (long long) le_ - 1,
                     rst.fetch_ms, rst.bounce_ms, rst.half_ms);
    if (!last()) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
