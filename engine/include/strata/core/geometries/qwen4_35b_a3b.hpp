// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/geometries/qwen4_35b_a3b.hpp - Qwen4-35B-A3B (qwen4exp, 2026-12-03).
// From unsloth/Qwen4-35B-A3B-GGUF's header (and Qwen/Qwen4-35B-A3B's config.json): the Flash-Next layer design at a
// smaller size.  block_count is 41 there: 40 trunk layers and the MTP layer (nextn_predict_layers = 1).
// Build with -DSTRATA_GEOMETRY=qwen4_35b_a3b (plan/QWEN4.md in XPUWay).
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 8192;   // 2*128*16 + 128*32
    g.ssm_value_dim = 4096;       // 128 * 32
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    return g;
}();

}  // namespace strata::core
