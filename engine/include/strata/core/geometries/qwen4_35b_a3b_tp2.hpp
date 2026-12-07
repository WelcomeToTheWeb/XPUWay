// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/geometries/qwen4_35b_a3b_tp2.hpp - one GPU's half of Qwen4-35B-A3B in the tensor-parallel layout (2026-12-06).
// Half the heads and FFN widths of qwen4_35b_a3b.hpp: each GPU of the pair loads its half of the model file
// (tools/tp_shard.py) and the window adds the two GPUs' partial sums after each mixer and FFN (tp_exchange.hpp).
// Build with -DSTRATA_GEOMETRY=qwen4_35b_a3b_tp2.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b_tp2";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 8;
    g.ssm_v_heads = 16;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 4096;   // 2*128*8 + 128*16
    g.ssm_value_dim = 2048;       // 128 * 16
    g.n_head = 8;
    g.n_head_kv = 1;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 256;
    return g;
}();

}  // namespace strata::core
