// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// Qwen4-35B-A3B's dense decode products on one layer-split card (layers 20-39: 15 GDN layers, 5 attention layers, a
// shared expert in each), all Q8_0 through native_mmvq: each shape's time a call and its share of the card's memory
// bandwidth, for windows of 1..6 rows, and the products of a whole window in layer order.  Every layer reads its own
// copy of the weights (cold in the cache, as in a window); each set of calls is recorded as a graph and replayed,
// timed between GPU events, as the engine runs them.
//   mmvq_bench [ROWS...]      (default 1 2 3 4 5 6; XESTRATA_MMVQB_REPS replays, default 30)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/gpu.hpp"
#include "strata/platform/env.hpp"
#include "parity_device.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace P = strata::parity;

namespace {
constexpr int kQ8_0 = 8;
// the engine converts every dense Q8_0 matrix whose rows hold an even block count into kNativeQ8Rows at load
// (native_dense.cpp); XESTRATA_MMVQB_GGUF=1 keeps GGUF order instead
int kType = k::kNativeQ8Rows;
struct Shape {
    const char* name;
    int n_in, n_out, layers;
};
// card 1 of the 20/20 split: GDN layers carry qkv_gate, beta_alpha, ssm_out; attention layers q, k, v, output
Shape kShapes[] = {
    {"gdn qkv_gate", 2048, 12288, 15}, {"gdn beta_alpha", 2048, 64, 15},  {"gdn ssm_out", 4096, 2048, 15},
    {"attn q", 2048, 8192, 5},         {"attn k", 2048, 512, 5},          {"attn v", 2048, 512, 5},
    {"attn output", 4096, 2048, 5},    {"shexp gate", 2048, 512, 20},     {"shexp up", 2048, 512, 20},
    {"shexp down", 512, 2048, 20},
};
constexpr int kShapeCount = sizeof(kShapes) / sizeof(kShapes[0]);

std::vector<uint8_t> q8_blocks(size_t bytes, std::mt19937& rng) {   // GGUF Q8_0 blocks: fp16 scale, 32 int8
    std::vector<uint8_t> out(bytes);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> s(0.0005f, 0.004f);
    for (size_t b = 0; b + 34 <= bytes; b += 34) {
        sycl::half d(s(rng));
        std::memcpy(&out[b], &d, 2);
        for (int i = 0; i < 32; ++i) out[b + 2 + i] = (uint8_t) (int8_t) q(rng);
    }
    return out;
}

struct Timer {
    g::Event *a = nullptr, *b = nullptr;
    Timer() { g::event_create(&a, true); g::event_create(&b, true); }
};

// replays `graph` reps times between two events: microseconds a replay
double replay_us(g::Graph* graph, void* st, int reps) {
    static Timer t;
    g::graph_launch(graph, st);   // warm
    g::stream_sync(st);
    g::event_record(t.a, st);
    for (int i = 0; i < reps; ++i) g::graph_launch(graph, st);
    g::event_record(t.b, st);
    g::event_sync(t.b);
    float ms = 0;
    g::event_elapsed_ms(&ms, t.a, t.b);
    return 1000.0 * ms / reps;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows;
    for (int i = 1; i < argc; ++i) rows.push_back(std::atoi(argv[i]));
    if (rows.empty()) rows = {1, 2, 3, 4, 5, 6};
    const char* rv = strata::env_get("MMVQB_REPS");
    const int reps = rv != nullptr ? std::atoi(rv) : 30;
    void* st = P::stream();
    if (strata::env_get("MMVQB_GGUF") != nullptr) kType = kQ8_0;
    // XESTRATA_MMVQB_TP=1: one card's share of a two-card tensor-parallel window instead: all 40 layers, each matrix
    // at half width (column splits halve the rows: qkv_gate, beta_alpha, q, k, v, shared gate/up; row splits halve the
    // input: ssm_out, attention output, shared down)
    const bool tp = strata::env_get("MMVQB_TP") != nullptr;
    int layer0 = 20;
    if (tp) {
        layer0 = 0;
        for (int s = 0; s < kShapeCount; ++s) {
            Shape& sh = kShapes[s];
            sh.layers *= 2;
            if (s == 2 || s == 6 || s == 9) sh.n_in /= 2;
            else sh.n_out /= 2;
        }
        std::printf("tensor parallel: one card's half of every layer, layers 0-39\n");
    }
    std::printf("layout: %s\n", kType == kQ8_0 ? "GGUF order" : "kNativeQ8Rows (as the engine holds them)");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);

    // weights: one copy a layer (one random matrix a shape, copied to each layer's place)
    std::vector<std::vector<uint8_t*>> w(kShapeCount);
    std::vector<size_t> wbytes(kShapeCount);
    size_t total = 0;
    for (int s = 0; s < kShapeCount; ++s) {
        const Shape& sh = kShapes[s];
        wbytes[s] = k::native_mmvq_weight_bytes(kQ8_0, sh.n_in, sh.n_out);
        const auto h = q8_blocks(wbytes[s], rng);
        for (int l = 0; l < sh.layers; ++l) {
            auto* p = static_cast<uint8_t*>(P::alloc_bytes(wbytes[s] + 256));
            P::copy_bytes_in(p, h.data(), h.size());
            if (kType != kQ8_0) k::native_q8_0_to_rows(p, sh.n_in, sh.n_out, st);   // as native_dense loads them
            w[s].push_back(p);
        }
        total += wbytes[s] * sh.layers;
    }
    std::printf("weights: %.1f MB in all (a window's dense Q8_0 reads on this card)\n", total / 1e6);
    {   // the card's read ceiling: each shape's weight bytes streamed once (16 bytes a lane, coalesced), one launch a
        // matrix as the products have, timed a shape
        auto& q = *static_cast<sycl::queue*>(st);
        uint32_t* sink = static_cast<uint32_t*>(P::alloc_bytes(4 * 1024 * 1024));
        double all = 0;
        std::printf("%-16s %9s %8s   (plain read, one launch a matrix)\n", "shape", "us/call", "GB/s");
        for (int s = 0; s < kShapeCount; ++s) {
            g::Graph* gr = nullptr;
            g::begin_capture(st);
            for (uint8_t* p : w[s]) {
                const size_t n16 = wbytes[s] / 16;
                const auto* src = reinterpret_cast<const sycl::uint4*>(p);
                const size_t lanes = std::min<size_t>(n16, 160 * 1024);
                q.parallel_for(sycl::nd_range<1>((lanes + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
                    const size_t i0 = it.get_global_id(0), step = it.get_global_range(0);
                    uint32_t acc = 0;
                    for (size_t i = i0; i < n16; i += step) { const sycl::uint4 v = src[i]; acc ^= v.x() ^ v.y() ^ v.z() ^ v.w(); }
                    if (acc == 0x9e3779b9u) sink[i0 % (1024 * 1024)] = acc;
                });
            }
            g::end_capture(st, &gr);
            const double us = replay_us(gr, st, 20) / kShapes[s].layers;
            g::graph_destroy(gr);
            all += us * kShapes[s].layers;
            std::printf("%-16s %9.2f %8.0f\n", kShapes[s].name, us, wbytes[s] / us / 1e3);
        }
        std::printf("plain read, every shape: %.0f us (%.0f GB/s)\n", all, total / all / 1e3);
        auto* big = static_cast<const sycl::uint4*>(static_cast<void*>(w[0][0]));
        (void) big;
    }

    for (int T : rows) {
        // activations and outputs a shape (inputs 2048, 4096 or 512 wide)
        std::vector<void*> xq(kShapeCount);
        std::vector<float*> y(kShapeCount), y2(kShapeCount);
        for (int s = 0; s < kShapeCount; ++s) {
            const Shape& sh = kShapes[s];
            std::vector<float> x((size_t) sh.n_in * T);
            for (auto& v : x) v = nd(rng);
            float* dx = static_cast<float*>(P::alloc_bytes(x.size() * 4));
            P::copy_bytes_in(dx, x.data(), x.size() * 4);
            xq[s] = P::alloc_bytes(k::native_q8_1_bytes(sh.n_in, T));
            k::native_quantize_q8_1(dx, xq[s], sh.n_in, T, st);
            y[s] = static_cast<float*>(P::alloc_bytes((size_t) sh.n_out * T * 4));
            y2[s] = static_cast<float*>(P::alloc_bytes((size_t) sh.n_out * T * 4));
            k::native_mmvq(kType, w[s][0], xq[s], y[s], sh.n_in, sh.n_out, T, st);   // the layout's tuning
        }
        g::stream_sync(st);
        if (const char* dump = strata::env_get("MMVQB_DUMP")) {   // every output, for a byte comparison of two runs
            FILE* f = std::fopen((std::string(dump) + "." + std::to_string(T)).c_str(), "wb");
            for (int s = 0; s < kShapeCount; ++s) {
                const Shape& sh = kShapes[s];
                for (int l = 0; l < sh.layers; ++l) {
                    k::native_mmvq(kType, w[s][l], xq[s], y[s], sh.n_in, sh.n_out, T, st);
                    std::vector<float> h((size_t) sh.n_out * T);
                    P::copy_bytes_out(h.data(), y[s], h.size() * 4);
                    std::fwrite(h.data(), 4, h.size(), f);
                }
            }
            for (auto pr : {std::pair<int, int>{7, 8}, std::pair<int, int>{4, 5}}) {
                const Shape& sh = kShapes[pr.first];
                if (!k::native_mmvq_pair(kType, w[pr.first][1], w[pr.second][2], xq[pr.first], y[pr.first], y2[pr.first],
                                         sh.n_in, sh.n_out, T, st)) continue;
                std::vector<float> h((size_t) sh.n_out * T);
                P::copy_bytes_out(h.data(), y[pr.first], h.size() * 4);
                std::fwrite(h.data(), 4, h.size(), f);
                P::copy_bytes_out(h.data(), y2[pr.first], h.size() * 4);
                std::fwrite(h.data(), 4, h.size(), f);
            }
            std::fclose(f);
        }
        std::printf("\n== %d row%s\n%-16s %8s %9s %8s %8s\n", T, T > 1 ? "s" : "", "shape", "MB", "us/call", "GB/s",
                    "card us");
        double sum_us = 0;
        for (int s = 0; s < kShapeCount; ++s) {
            const Shape& sh = kShapes[s];
            g::Graph* gr = nullptr;
            g::begin_capture(st);
            for (int l = 0; l < sh.layers; ++l) k::native_mmvq(kType, w[s][l], xq[s], y[s], sh.n_in, sh.n_out, T, st);
            g::end_capture(st, &gr);
            const double us = replay_us(gr, st, reps) / sh.layers;
            g::graph_destroy(gr);
            sum_us += us * sh.layers;
            std::printf("%-16s %8.2f %9.2f %8.0f %8.0f\n", sh.name, wbytes[s] / 1e6, us, wbytes[s] / us / 1e3,
                        us * sh.layers);
        }
        // pairs over one input: shared expert gate + up, attention k + v
        for (auto pr : {std::pair<int, int>{7, 8}, std::pair<int, int>{4, 5}}) {
            const Shape& sh = kShapes[pr.first];
            g::Graph* gr = nullptr;
            g::begin_capture(st);
            bool ok = true;
            for (int l = 0; l < sh.layers; ++l)
                ok &= k::native_mmvq_pair(kType, w[pr.first][l], w[pr.second][l], xq[pr.first], y[pr.first],
                                          y2[pr.first], sh.n_in, sh.n_out, T, st);
            g::end_capture(st, &gr);
            if (ok) {
                const double us = replay_us(gr, st, reps) / sh.layers;
                std::printf("%-16s %8.2f %9.2f %8.0f   (pair: %s + %s)\n", "  as a pair", 2 * wbytes[pr.first] / 1e6,
                            us, 2 * wbytes[pr.first] / us / 1e3, kShapes[pr.first].name, kShapes[pr.second].name);
            }
            if (gr) g::graph_destroy(gr);
        }
        // a window: every product in layer order (GDN layers 20-22 and 24-26 ..., attention every 4th from 23)
        g::Graph* gr = nullptr;
        g::begin_capture(st);
        int gi = 0, ai = 0;
        for (int L = layer0; L < 40; ++L) {
            const bool attn = (L % 4) == 3;
            // as the engine runs them: k and v as a pair (verify.cpp), the shared expert's gate and up as a pair
            // (shared_expert.cpp), each falling back to two products where the pair does not apply
            auto mm = [&](int s, int l) { k::native_mmvq(kType, w[s][l], xq[s], y[s], kShapes[s].n_in, kShapes[s].n_out, T, st); };
            auto pair = [&](int a, int b, int l) {
                if (!k::native_mmvq_pair(kType, w[a][l], w[b][l], xq[a], y[a], y2[a], kShapes[a].n_in, kShapes[a].n_out, T, st)) {
                    mm(a, l);
                    mm(b, l);
                }
            };
            if (attn) {
                mm(3, ai);
                pair(4, 5, ai);
                mm(6, ai);
                ++ai;
            } else {
                for (int s : {0, 1, 2}) mm(s, gi);
                ++gi;
            }
            pair(7, 8, L - layer0);
            mm(9, L - layer0);
        }
        g::end_capture(st, &gr);
        const double win = replay_us(gr, st, reps);
        g::graph_destroy(gr);
        std::printf("window, layer order: %.0f us (%.0f GB/s over %.1f MB; the shapes alone, unpaired, add to %.0f us)\n", win,
                    total / win / 1e3, total / 1e6, sum_us);
    }
    return 0;
}
