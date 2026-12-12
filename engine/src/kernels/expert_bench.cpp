// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// Qwen4-35B-A3B UD-Q4_K_XL's routed experts in a decode window, through native_expert_grouped (the decode path's
// grouped expert products): all 40 layers with their own gate/up and down formats, 8 experts a token picked at random
// from a pool of 64 a layer (each layer's own blobs, cold in the cache), each set of calls a replayed graph.
//   expert_bench [--flash-next] [ROWS...]   (default 1 2 4 6)
// --flash-next: Qwen3.8-Flash-Next UD-IQ3_XXS's instead (2560 wide; its four gate/up and down formats in turn).
// Before the timing, each format's output from the two forms of the kernels (mode 8 and the default) is compared byte
// for byte: the engine picks one by time (native_expert_form_tune), so they must give the same bits.
// The full FFN width (512) is what the two cards of the layer split run one after the other today; half the width
// (256) is one card's share of a tensor-parallel window, both cards at once.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/gpu.hpp"
#include "parity_device.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace P = strata::parity;

namespace {
constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14;
constexpr int kIQ3XXS = 18, kIQ4NL = 20, kIQ2S = 22, kIQ4XS = 23, kQ2_0 = 42;
constexpr int kTopK = 8, kPool = 64, kLayers = 40;
bool flash_next = false;
int kEmbd = 2048;
// the file's formats a layer: gate/up, down (layers 0-19 Q4_K with Q5_K down but four Q6_K; 20-39 Q5_K gate/up but
// four Q4_K, Q6_K down)
void formats(int layer, int& gu, int& d) {
    if (flash_next) {
        constexpr int f[4][2] = {{kIQ3XXS, kIQ4NL}, {kIQ2S, kIQ4NL}, {kIQ2S, kQ2_0}, {kIQ4XS, kIQ4NL}};
        gu = f[layer % 4][0]; d = f[layer % 4][1];
        return;
    }
    if (layer < 20) { gu = kQ4K; d = layer % 5 == 4 ? kQ6K : kQ5K; }
    else { gu = layer % 5 == 4 ? kQ4K : kQ5K; d = kQ6K; }
}

double replay_us(g::Graph* graph, void* st, int reps) {
    static g::Event *a = nullptr, *b = nullptr;
    if (!a) { g::event_create(&a, true); g::event_create(&b, true); }
    g::graph_launch(graph, st);
    g::stream_sync(st);
    g::event_record(a, st);
    for (int i = 0; i < reps; ++i) g::graph_launch(graph, st);
    g::event_record(b, st);
    g::event_sync(b);
    float ms = 0;
    g::event_elapsed_ms(&ms, a, b);
    return 1000.0 * ms / reps;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--flash-next") flash_next = true;
        else rows.push_back(std::atoi(argv[i]));
    }
    if (flash_next) kEmbd = 2560;
    const int full = flash_next ? 640 : 512;
    if (rows.empty()) rows = {1, 2, 4, 6};
    void* st = P::stream();
    bool bad = false;
    std::mt19937 rng(11);
    for (int n_ff : {full, full / 2}) {
        // the blobs: kPool a layer, random bytes whose fp16 scales stay finite (each byte below 0x40)
        std::vector<k::NativeExpertLayout> lay(kLayers);
        std::vector<std::vector<uint8_t*>> blob(kLayers);
        size_t total = 0;
        for (int l = 0; l < kLayers; ++l) {
            int gu, d;
            formats(l, gu, d);
            if (!k::native_expert_supported(gu, d, kEmbd, n_ff)) {
                std::printf("no kernels for gate/up %d, down %d at width %d\n", gu, d, n_ff);
                return 1;
            }
            lay[l] = k::native_expert_layout(gu, d, kEmbd, n_ff);
            k::native_expert_form_tune(lay[l], st);
            std::vector<uint8_t> h(lay[l].bytes);
            for (auto& x : h) x = (uint8_t) (rng() & 0x3f);
            for (int e = 0; e < kPool; ++e) {
                auto* p = static_cast<uint8_t*>(P::alloc_bytes(lay[l].bytes + 256));
                P::copy_bytes_in(p, h.data(), h.size());
                blob[l].push_back(p);
            }
            total += lay[l].bytes;
        }
        std::printf("\n== FFN width %d (%s): an expert %.2f MB on average\n", n_ff,
                    n_ff == full ? "the layer split: both cards' layers, one after the other"
                                : "tensor parallel: one card's half of every expert",
                    total / 1e6 / kLayers);
        for (int T : rows) {
            const int cap = T * kTopK;
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> x((size_t) T * kEmbd);
            for (auto& v : x) v = nd(rng);
            float* dx = static_cast<float*>(P::alloc_bytes(x.size() * 4));
            P::copy_bytes_in(dx, x.data(), x.size() * 4);
            void* xq = P::alloc_bytes(k::native_q8_1_bytes(kEmbd, T));
            k::native_quantize_q8_1(dx, xq, kEmbd, T, st);
            void* scratch = P::alloc_bytes(k::native_expert_scratch_bytes(cap, n_ff));
            float* out = static_cast<float*>(P::alloc_bytes((size_t) cap * kEmbd * 4));
            // a routing a layer: each token's 8 distinct experts; groups = the distinct experts, entries by group
            struct Route { unsigned long long* ptr; int32_t *start, *ng, *dst, *tok; };
            std::vector<Route> rt(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                std::vector<std::vector<int>> by(kPool);
                for (int t = 0; t < T; ++t) {
                    std::vector<int> ids(kPool);
                    for (int e = 0; e < kPool; ++e) ids[e] = e;
                    std::shuffle(ids.begin(), ids.end(), rng);
                    for (int j = 0; j < kTopK; ++j) by[ids[j]].push_back(t);
                }
                std::vector<unsigned long long> ptr;
                std::vector<int32_t> start{0}, dst, tok;
                for (int e = 0; e < kPool; ++e) {
                    if (by[e].empty()) continue;
                    ptr.push_back((unsigned long long) (uintptr_t) blob[l][e]);
                    for (int t : by[e]) { tok.push_back(t); dst.push_back((int32_t) dst.size()); }
                    start.push_back((int32_t) tok.size());
                }
                const int32_t ng = (int32_t) ptr.size();
                ptr.resize(cap, 0);
                start.resize(cap + 1, start.back());
                auto up = [](const void* h, size_t n) { void* p = P::alloc_bytes(n + 64); P::copy_bytes_in(p, h, n); return p; };
                rt[l].ptr = static_cast<unsigned long long*>(up(ptr.data(), ptr.size() * 8));
                rt[l].start = static_cast<int32_t*>(up(start.data(), start.size() * 4));
                rt[l].ng = static_cast<int32_t*>(up(&ng, 4));
                rt[l].dst = static_cast<int32_t*>(up(dst.data(), dst.size() * 4));
                rt[l].tok = static_cast<int32_t*>(up(tok.data(), tok.size() * 4));
            }
            for (int l = 0; l < kLayers; ++l)   // warm-up (and any tuning) outside the capture
                k::native_expert_grouped(lay[l], rt[l].ptr, rt[l].start, rt[l].ng, rt[l].dst, rt[l].tok, cap, cap, xq,
                                         scratch, out, st);
            g::stream_sync(st);
            int differ = 0;
            const size_t nout = (size_t) cap * kEmbd * 4;
            for (int l = 0; l < kLayers; ++l) {
                std::vector<uint8_t> got[2];
                for (int form = 0; form < 2; ++form) {
                    std::vector<uint8_t> zero(nout, 0);
                    P::copy_bytes_in(out, zero.data(), nout);
                    k::native_expert_grouped(lay[l], rt[l].ptr, rt[l].start, rt[l].ng, rt[l].dst, rt[l].tok, cap, cap, xq,
                                             scratch, out, st, 0, form);
                    g::stream_sync(st);
                    got[form].resize(nout);
                    P::copy_bytes_out(got[form].data(), out, nout);
                }
                size_t nonzero = 0;
                for (const uint8_t b : got[0]) nonzero += b != 0;
                if (got[0] != got[1] || nonzero == 0) ++differ;
            }
            std::printf("%d row%s: the two forms' output %s\n", T, T > 1 ? "s" : "",
                        differ == 0 ? "the same bytes in every layer" : "DIFFERS (or is empty)");
            if (differ) bad = true;
            g::Graph* gr = nullptr;
            g::begin_capture(st);
            for (int l = 0; l < kLayers; ++l)
                k::native_expert_grouped(lay[l], rt[l].ptr, rt[l].start, rt[l].ng, rt[l].dst, rt[l].tok, cap, cap, xq,
                                         scratch, out, st);
            g::end_capture(st, &gr);
            const double us = replay_us(gr, st, 30);
            g::graph_destroy(gr);
            std::printf("%d row%s: 40 layers %.0f us (%.1f a layer)\n", T, T > 1 ? "s" : "", us, us / kLayers);
        }
    }
    return bad ? 1 : 0;
}
