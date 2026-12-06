// Qwen4-35B-A3B's hyper-connection read on the Q8_0 path (fused_gr_read_multi: gr_read_q8 + gr_up_q8): every output
// dumped for a byte comparison between STRATA_GR_UP_Q8_FAST=0 and =1, and the read timed per T.
//   hc_bench OUT.bin
#include "strata/kernels/fused_gr.hpp"
#include "parity_device.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>
namespace k = strata::kernels;
namespace P = strata::parity;
template <typename T> T* up(const std::vector<T>& h) {
    T* p = static_cast<T*>(P::alloc_bytes(h.size() * sizeof(T) + 64)); P::copy_bytes_in(p, h.data(), h.size() * sizeof(T)); return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); P::copy_bytes_out(h.data(), d, n * sizeof(T)); return h; }
static std::vector<uint8_t> q8rows(int rows, int cols, std::mt19937& rng) {   // each row's int8 values, then fp16 scales
    std::uniform_int_distribution<int> q(-127, 127); std::uniform_real_distribution<float> s(0.0005f, 0.004f);
    const size_t rb = (size_t) cols / 32 * 34; std::vector<uint8_t> out((size_t) rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t* p = out.data() + (size_t) r * rb;
        for (int c = 0; c < cols; ++c) p[c] = (uint8_t) (int8_t) q(rng);
        auto* d = reinterpret_cast<sycl::half*>(p + cols);
        for (int b = 0; b < cols / 32; ++b) d[b] = sycl::half(s(rng));
    }
    return out;
}
int main(int argc, char** argv) {
    const int N = 2048, HC = 4, D = N * HC, LR = 256;
    std::mt19937 rng(42); std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> wn(D); for (auto& x : wn) x = 1.0f + 0.1f * g(rng);
    float* d_wn = up(wn);
    uint8_t* d_down = up(q8rows(LR, D, rng));
    const std::vector<uint8_t> h_up = q8rows(D, LR, rng);
    uint8_t* d_up = up(h_up);
    { FILE* wf = std::fopen("w_up.bin", "wb"); std::fwrite(h_up.data(), 1, h_up.size(), wf); std::fclose(wf); }
    std::vector<uint16_t> inj((size_t) HC * D); for (auto& x : inj) { float f = 0.01f * g(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    uint16_t* d_inj = up(inj);
    // HCB_BF16=1: the BF16 path instead (w_down / w_up, gr_read + gr_up or gr_up_fast with STRATA_GR_FAST)
    const bool bf = std::getenv("HCB_BF16") != nullptr;
    auto bf16v = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) { float f = sc * g(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); } return v; };
    uint16_t* d_wdown = bf ? up(bf16v((size_t) LR * D, 0.02f)) : nullptr;
    uint16_t* d_wup = bf ? up(bf16v((size_t) D * LR, 0.05f)) : nullptr;
    FILE* out = std::fopen(argv[1], "wb");
    void* st = P::stream();
    for (int apply = 0; apply < 2; ++apply)
    for (int T = 1; T <= 8; ++T) {
        std::vector<k::FusedGrArgs> a(T);
        std::vector<float*> R(T), Ro(T), lo(T), rs(T), io(T), mixed(T), bo(T), ip(T); std::vector<uint8_t*> qm(T);
        for (int t = 0; t < T; ++t) {
            std::vector<float> r(D); for (auto& x : r) x = g(rng);
            std::vector<float> b(N), i4(HC); for (auto& x : b) x = g(rng); for (auto& x : i4) x = 3 * g(rng);
            R[t] = up(r); Ro[t] = up(std::vector<float>(D, 0.f)); bo[t] = up(b); ip[t] = up(i4);
            lo[t] = up(std::vector<float>(LR, 0.f)); rs[t] = up(std::vector<float>(HC, 0.f)); io[t] = up(std::vector<float>(HC, 0.f));
            mixed[t] = up(std::vector<float>(N, 0.f)); qm[t] = up(std::vector<uint8_t>(N / 32 * 36, 0));
            auto& x = a[t]; x.R = R[t]; x.R_out = Ro[t]; x.apply = apply; x.bo_prev = bo[t]; x.inj_prev = ip[t]; x.w_norm = d_wn;
            x.w_inject = d_inj; x.lo = lo[t]; x.rs = rs[t]; x.inject_out = io[t]; x.mixed = mixed[t];
            x.q8_down = d_down; x.q8_up = d_up; x.q8_mixed = qm[t];
            if (bf) { x.q8_down = nullptr; x.q8_up = nullptr; x.q8_mixed = nullptr; x.w_down = d_wdown; x.w_up = d_wup; }
        }
        float* scratch = up(std::vector<float>((size_t) T * D * 2, 0.f));
        k::fused_gr_read_multi(a.data(), T, scratch, st); P::sync();
        for (int t = 0; t < T; ++t) {   // every output, in a fixed order
            auto w = [&](const auto& v) { std::fwrite(v.data(), sizeof(v[0]), v.size(), out); };
            w(down(lo[t], LR)); w(down(rs[t], HC)); w(down(io[t], HC)); w(down(mixed[t], N)); w(down(qm[t], N / 32 * 36));
            w(down(Ro[t], D));
        }
        if (apply == 0 && !bf) {   // timing as in a window: 40 layers' own weights in turn (no L2 reuse), apply off
            static std::vector<std::pair<uint8_t*, uint8_t*>> layers;
            if (layers.empty()) {
                std::mt19937 r2(7);
                for (int l = 0; l < 40; ++l) layers.emplace_back(up(q8rows(LR, D, r2)), up(q8rows(D, LR, r2)));
            }
            std::vector<std::vector<k::FusedGrArgs>> al(40, a);
            for (int l = 0; l < 40; ++l) for (auto& x : al[l]) { x.q8_down = layers[l].first; x.q8_up = layers[l].second; }
            for (int i = 0; i < 80; ++i) k::fused_gr_read_multi(al[i % 40].data(), T, scratch, st);
            P::sync();
            const int reps = 4000; auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) k::fused_gr_read_multi(al[i % 40].data(), T, scratch, st);
            P::sync();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("T=%d  read (down + up), 40 layers' weights in turn: %.2f us a call (launch included)\n", T, us);
        }
        if (apply == 0 && bf) {
            for (int i = 0; i < 50; ++i) k::fused_gr_read_multi(a.data(), T, scratch, st);
            P::sync();
            const int reps = 2000; auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) k::fused_gr_read_multi(a.data(), T, scratch, st);
            P::sync();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("T=%d  read (down + up) %.2f us a call (launch included)\n", T, us);
        }
    }
    std::fclose(out);
    return 0;
}
