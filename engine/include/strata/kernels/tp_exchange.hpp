// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/tp_exchange.hpp - the tensor-parallel layout's all-reduce between two GPUs, through host
// memory, with no host thread in the loop.
//
// Each GPU runs every layer on half of every projection's width, so a layer's attention / GDN output and its FFN
// output are partial sums on each GPU.  tp_allreduce adds the other GPU's partial in place: the kernels publish the
// partial into a pinned host buffer, raise a flag there, and spin on the other GPU's flag (a running kernel sees host
// memory change, as wait_flag_ge needs), then add the other's partial.  Nothing in it is a host call, so the window's
// graph records it and replays it.  Two GPUs without peer access (the B70 pair) exchange this way; the counter of
// exchanges lives in each GPU's memory, so a replayed graph numbers its exchanges on.
//
// a + b is exact-commutative in IEEE arithmetic, so both GPUs hold the same sum to the bit: the replicated rest of
// the window (the residual, the routing) stays the same on both.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

/// The host side of one GPU pair's exchanges: per GPU two buffers of `cap` floats (alternate exchanges, so a GPU never
/// overwrites a partial the other has not read: it waited for the other's flag of the exchange before, which the other
/// raised after reading), per GPU a flag, and one fail word.
struct TpRing {
    float* buf = nullptr;          ///< [gpu][parity][cap] floats, host memory both GPUs' kernels read and write
    uint32_t* flag = nullptr;      ///< flag[16 * gpu]: the last exchange the GPU published (own 64-byte lines)
    uint32_t* fail = nullptr;      ///< set when a wait ran out (the other GPU stopped); every later wait returns
    size_t cap = 0;
    uint32_t* counter[2] = {nullptr, nullptr};   ///< per GPU, its device memory: the exchanges it has done
    // tp_allreduce_bulk's: the exchanges each GPU has queued (counted on the host: that path is never captured in a
    // graph), and each GPU's device copy of the other's partial
    uint32_t host_k[2] = {0, 0};
    float* scratch[2] = {nullptr, nullptr};
};

/// Allocates the ring for exchanges of up to `cap` floats: the host memory on GPU `dev0`'s runtime, a counter on each
/// GPU, and checks that GPU `dev1`'s kernels read and write that memory while running (false with `err` otherwise:
/// the layout is not available on this pair).  Zeroes the flags and counters.
bool tp_ring_open(TpRing& ring, size_t cap, int dev0, int dev1, std::string& err);
void tp_ring_close(TpRing& ring, int dev0, int dev1);
/// Flags, fail word and both counters back to zero (no exchange may be in flight: both GPUs synchronized).
bool tp_ring_reset(TpRing& ring, int dev0, int dev1);
/// v[0, n) += the other GPU's v[0, n), on `stream` of GPU `gpu` (0 or 1; the current device).  n <= cap.
/// `exact`: always in fp32, whatever XESTRATA_TP_BF16 says (values that must cross unrounded: the split head's ids)
void tp_allreduce(float* v, size_t n, int gpu, const TpRing& ring, void* stream, bool exact = false);
/// tp_allreduce for wide windows (the prompt path's chunks), never inside a graph capture: the partials cross by
/// copies (one out, one in, then the sum on the GPU) instead of the sum kernel's reads of host memory.  A
/// ring takes one form or the other, not both.  `bf16`: the partials cross as BF16 (each GPU's own rounded in place
/// first, so both GPUs still hold the same sum to the bit), half the link's bytes; -1 takes tp_bulk_bf16().  Both
/// GPUs of a pair must pass the same.
void tp_allreduce_bulk(float* v, size_t n, int gpu, TpRing& ring, void* stream, int bf16 = -1);
/// Whether the bulk exchanges cross as BF16: XESTRATA_TP_BULK_BF16 (0 or 1), else what XESTRATA_TP_BF16 says for the
/// in-graph ones.
bool tp_bulk_bf16();
/// The device memory tp_allreduce_bulk copies into: `cap` floats on each GPU (false with `err` when one has no room).
bool tp_ring_bulk_prepare(TpRing& ring, int dev0, int dev1, std::string& err);
/// The ring's fail word: a wait ran out since the last reset.
bool tp_ring_failed(const TpRing& ring);

}  // namespace strata::kernels
