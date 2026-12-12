// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/geometries/flash_next_tp2.hpp - one GPU's half of Qwen3.8-Flash-Next in the tensor-parallel layout (2026-12-12).
// Half the heads and FFN widths of flash_next.hpp: each GPU of the pair loads its half of the model file
// (tools/tp_shard.py) and the window adds the two GPUs' partial sums after each mixer and FFN (tp_exchange.hpp).
// Build with -DSTRATA_GEOMETRY=flash_next_tp2.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "flash_next_tp2";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};            // the rest is Flash-Next's, the defaults
    g.ssm_k_heads = 8;
    g.ssm_v_heads = 24;
    g.ssm_conv_channels = 5120;   // 2*128*8 + 128*24
    g.ssm_value_dim = 3072;       // 128 * 24
    g.n_head = 12;
    g.n_head_kv = 1;
    g.n_ff = 320;
    return g;
}();

}  // namespace strata::core
