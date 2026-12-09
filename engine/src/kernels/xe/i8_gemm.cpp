// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/i8_gemm.cpp - see i8_gemm.hpp.
//
// RTX 4070, 2026-11-06: the removed own int8 kernel took 0.595 ms for 4115 x 3072 x 3072;
// cuBLAS took 0.407 ms. Use the library or the fused library kernels below instead.
#include "strata/kernels/i8_gemm.hpp"

#include "strata/core/per_device.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/platform/downgrade.hpp"
#include "device_target.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>

#if STRATA_CUTLASS
#include "i8_gemm_cutlass.hpp"
#endif
#if STRATA_CUTLASS || STRATA_HIP_KITCHEN
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif
#if STRATA_ONEDNN_I8
#include "strata/kernels/onednn.hpp"
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#endif
#if STRATA_HIP_KITCHEN
#include "hip_kitchen.hpp"

#include <cstdio>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#endif

#include <chrono>

namespace strata::kernels {

namespace {

#if STRATA_CUTLASS
// CUTLASS's kernel (i8_gemm_cutlass.cu) through NVIDIA's driver, which the SYCL runtime's CUDA backend has loaded:
// the driver's C entry points by name (their ABI is fixed; cuda.h is not needed), the module loaded in the GPU's
// primary context, which is the SYCL runtime's.
using CUfunction = struct CUfunc_st*;
struct Driver {
    int (*retain)(CUcontext*, CUdevice) = nullptr;
    int (*push)(CUcontext) = nullptr;
    int (*pop)(CUcontext*) = nullptr;
    int (*attr)(int*, int, CUdevice) = nullptr;
    int (*load)(CUmodule*, const void*) = nullptr;
    int (*function)(CUfunction*, CUmodule, const char*) = nullptr;
    int (*fn_attr)(CUfunction, int, int) = nullptr;
    int (*to_host)(void*, CUdeviceptr, size_t) = nullptr;
    int (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**,
                  void**) = nullptr;
};

const Driver* driver() {
    static const Driver d = [] {
        Driver r;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvcuda.dll");
        const auto sym = [h](const char* n) { return h ? (void*) GetProcAddress(h, n) : nullptr; };
#else
        void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        const auto sym = [h](const char* n) { return h ? dlsym(h, n) : nullptr; };
#endif
        r.retain = (decltype(r.retain)) sym("cuDevicePrimaryCtxRetain");
        r.push = (decltype(r.push)) sym("cuCtxPushCurrent_v2");
        r.pop = (decltype(r.pop)) sym("cuCtxPopCurrent_v2");
        r.attr = (decltype(r.attr)) sym("cuDeviceGetAttribute");
        r.load = (decltype(r.load)) sym("cuModuleLoadData");
        r.function = (decltype(r.function)) sym("cuModuleGetFunction");
        r.fn_attr = (decltype(r.fn_attr)) sym("cuFuncSetAttribute");
        r.launch = (decltype(r.launch)) sym("cuLaunchKernel");
        r.to_host = (decltype(r.to_host)) sym("cuMemcpyDtoH_v2");
        return r;
    }();
    const bool ok = d.retain && d.push && d.pop && d.attr && d.load && d.function && d.fn_attr && d.launch && d.to_host;
    return ok ? &d : nullptr;
}

struct Cutlass {
    CUcontext ctx = nullptr;
    CUfunction fn[cutlass_i8::kKernels] = {};   // null: the GPU takes none of the code built, or not that kernel
    int smem[cutlass_i8::kKernels] = {};        // the dynamic local memory each function was allowed
    bool any() const {
        for (CUfunction f : fn)
            if (f != nullptr) return true;
        return false;
    }
};

// The kernels' code for `dev`: the cubin of the highest architecture of its major version it runs (an sm_80 cubin runs
// on an sm_86 or sm_89 GPU), else the PTX where the GPU is as new (its driver compiles it), loaded once a GPU.  A kernel
// is taken where the device compile's sizes of its local memory and parameters are the host compile's (the host's
// parameters are then its argument) and the GPU gives a work-group that local memory.
const Cutlass& cutlass_of(sycl::queue& q) {
    static core::PerDevice<Cutlass> of;
    return of.get(q.get_device(), [&q] {
        Cutlass c;
        const Driver* d = driver();
        if (d == nullptr || q.get_device().get_backend() != sycl::backend::ext_oneapi_cuda) return c;
        const CUdevice dev = sycl::get_native<sycl::backend::ext_oneapi_cuda>(q.get_device());
        int major = 0, minor = 0, optin = 0;
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, _MINOR, MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        if (d->attr(&major, 75, dev) || d->attr(&minor, 76, dev) || d->attr(&optin, 97, dev)) return c;
        const int cc = major * 10 + minor;
        int pick = -1;
        for (int i = 0; i < cutlass_i8::count; ++i) {
            const int sm = cutlass_i8::sm[i];
            const bool runs = cutlass_i8::ptx[i] ? sm <= cc : sm / 10 == major && sm <= cc;
            // a cubin before the PTX; a newer architecture's before an older one's
            if (runs && (pick < 0 || (cutlass_i8::ptx[pick] && !cutlass_i8::ptx[i]) ||
                         (cutlass_i8::ptx[pick] == cutlass_i8::ptx[i] && sm > cutlass_i8::sm[pick])))
                pick = i;
        }
        if (pick < 0 || d->retain(&c.ctx, dev) || d->push(c.ctx)) return Cutlass{};
        constexpr size_t K = cutlass_i8::kKernels;
        unsigned host[2 * K], sizes[2 * K] = {};
        cutlass_i8::sizes(host);
        CUmodule m = nullptr;
        CUfunction fs = nullptr;
        auto* out = sycl::malloc_device<unsigned>(2 * K, q);
        void* sargs[] = {static_cast<void*>(&out)};
        if (out != nullptr && !d->load(&m, cutlass_i8::image[pick]) &&
            !d->function(&fs, m, "strata_i8_gemm_sizes") &&
            !d->launch(fs, 1, 1, 1, 1, 1, 1, 0, nullptr, sargs, nullptr) &&
            !d->to_host(sizes, reinterpret_cast<CUdeviceptr>(out), sizeof sizes)) {
            for (size_t k = 0; k < K; ++k) {
                const std::string name = "strata_i8_gemm_bf16_" + std::to_string(k);
                const unsigned smem = sizes[2 * k], bytes = sizes[2 * k + 1];
                CUfunction f = nullptr;
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES for the local memory
                if (smem == host[2 * k] && bytes == host[2 * k + 1] && (int) smem <= optin &&
                    !d->function(&f, m, name.c_str()) && !d->fn_attr(f, 8, (int) smem)) {
                    c.fn[k] = f;
                    c.smem[k] = (int) smem;
                }
            }
        }
        CUcontext was = nullptr;
        d->pop(&was);
        if (out != nullptr) sycl::free(out, q);
        return c;
    });
}

// Y through CUTLASS's kernel on q's CUDA stream; false (nothing launched) where it takes no such product.
bool cutlass_gemm(sycl::queue& q, const cutlass_i8::Problem& p) {
    const Cutlass& c = cutlass_of(q);
    cutlass_i8::Launch l;
    if (!cutlass_i8::params(p, l) || c.fn[l.kernel] == nullptr) return false;
    const Driver* d = driver();
    if (d->push(c.ctx)) return false;
    void* args[] = {l.params};
    const CUstream s = sycl::get_native<sycl::backend::ext_oneapi_cuda>(q);
    const int rc = d->launch(c.fn[l.kernel], l.grid[0], l.grid[1], l.grid[2], l.threads, 1, 1,
                             (unsigned) c.smem[l.kernel], s, args, nullptr);
    CUcontext was = nullptr;
    d->pop(&was);
    return rc == 0;
}
#endif

#if STRATA_HIP_KITCHEN
// comfy-kitchen's int8 product on AMD GPUs with WMMA, in its module (src/kernels/hip/kitchen_module.cpp), opened at an
// AMD GPU's first product from the engine's folder or its lib/; null where it does not open (no HIP runtime here),
// said once.
using KitchenFn = int (*)(const int8_t*, const int8_t*, uint16_t*, const float*, const float*, const float*, int64_t,
                          int64_t, int64_t, int64_t, void*);

KitchenFn kitchen_tiled = nullptr;   // the entry taking X in its tiles (strata_kitchen_i8_gemm_tiled)
using KitchenAttnFn = int (*)(const uint16_t*, const uint16_t*, const uint16_t*, int64_t, int64_t, int64_t, int64_t,
                              int64_t, uint16_t*, void*);
KitchenAttnFn kitchen_attn = nullptr;   // its int8 attention (strata_kitchen_attn)

KitchenFn kitchen_module() {
    static KitchenFn fn = nullptr;
    KitchenFn& tiled = kitchen_tiled;
    static std::once_flag once;
    std::call_once(once, [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        const char* name = "libxestrata_hip_kitchen.so";
        std::string why = "not found";
        for (const fs::path& p : {dir / name, dir / "lib" / name}) {
            if (!fs::exists(p, ec)) continue;
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h == nullptr) {
                const char* e = dlerror();
                why = e != nullptr ? e : p.string();
                continue;
            }
            fn = reinterpret_cast<KitchenFn>(dlsym(h, "strata_kitchen_i8_gemm"));
            tiled = reinterpret_cast<KitchenFn>(dlsym(h, "strata_kitchen_i8_gemm_tiled"));
            kitchen_attn = reinterpret_cast<KitchenAttnFn>(dlsym(h, "strata_kitchen_attn"));
            if (fn != nullptr && tiled != nullptr) return;
            fn = nullptr;
            why = p.string() + ": no strata_kitchen_i8_gemm";
        }
        platform::downgrade("i8_gemm.kitchen", "comfy-kitchen's int8 product module did not open (" + why +
                                               "): the library's product");
    });
    return fn;
}

// Whether q's GPU takes comfy-kitchen's product: a small one (ones by ones, 128 a sum) made and read back once a GPU,
// which fails where the module has no code for the GPU's architecture.
bool kitchen_ok(sycl::queue& q) {
    static core::PerDevice<int> of;
    return of.get(q.get_device(), [&q] {
        const KitchenFn fn = q.get_device().get_backend() == sycl::backend::ext_oneapi_hip ? kitchen_module() : nullptr;
        if (fn == nullptr) return 0;
        constexpr int64_t n = 64, k = 128;
        auto* x = sycl::malloc_device<int8_t>(n * k, q);
        auto* sc = sycl::malloc_device<float>(n, q);
        auto* y = sycl::malloc_device<uint16_t>(n * n, q);
        int ok = 0;
        if (x != nullptr && sc != nullptr && y != nullptr) {
            q.fill<int8_t>(x, 1, n * k);
            q.fill(sc, 1.f, n).wait();
            void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
            if (fn(x, x, y, sc, sc, nullptr, n, n, k, n, s) == 0) {
                uint16_t v = 0;
                q.wait();
                q.memcpy(&v, y + n * n - 1, sizeof v).wait();
                ok = f32_from_bf16(v) == (float) k;
            }
        }
        q.wait();
        for (void* p : {(void*) x, (void*) sc, (void*) y})
            if (p != nullptr) sycl::free(p, q);
        return ok;
    }) == 1;
}

// X [T][K] into comfy-kitchen's tiles ([T / 128 rounded up][K / 128][128][128], the rows past T zero) in a buffer of
// the GPU's own, grown as needed: its tiled product's schedule, tuned for RDNA4, takes X so.  On the RX 9060 XT
// (2026-11-06) 4115 x 3072 x 16384 took 4.17 ms that way against 7.06 with X's rows as they are (hipBLASLt's int8
// product 7.89), 4115 x 16384 x 3072 3.75 against 4.29 (4.02), 4115 x 3072 x 3072 0.75 against 0.80 (0.66); the copy
// is a pass over X.
const int8_t* kitchen_tiles(sycl::queue& q, const int8_t* X, int64_t T, int64_t K) {
    struct Buf {
        std::mutex mu;
        int8_t* p = nullptr;
        size_t bytes = 0;
    };
    static std::mutex mu;
    static std::unordered_map<sycl::device, std::unique_ptr<Buf>> bufs;
    const int64_t Tp = (T + 127) / 128 * 128;
    const size_t need = (size_t) (Tp * K);
    int8_t* d = nullptr;
    Buf* bp = nullptr;
    // (the map's lock only finds the entry; the wait is under the entry's own lock: a tensor-parallel exchange queued
    // before it spins until the other GPU's thread queues its half, and that thread may need this map too)
    {
        std::lock_guard<std::mutex> lock(mu);
        auto& e = bufs[q.get_device()];
        if (!e) e = std::make_unique<Buf>();
        bp = e.get();
    }
    {
        std::lock_guard<std::mutex> lock(bp->mu);
        Buf& b = *bp;
        if (b.bytes < need) {
            q.wait();   // the products that read the old buffer
            if (b.p != nullptr) {
                core::graph_epoch_bump();
                sycl::free(b.p, q);
            }
            b.p = sycl::malloc_device<int8_t>(need, q);
            b.bytes = b.p != nullptr ? need : 0;
        }
        d = b.p;
    }
    if (d == nullptr) return nullptr;
    const int64_t kt = K / 128, chunks = Tp * K / 16;   // 16 bytes a work-item
    q.parallel_for(sycl::range<1>((size_t) chunks), [=](sycl::id<1> i) {
        const int64_t c = (int64_t) i[0], tile = c / 1024, in = c % 1024;   // 1024 chunks a tile
        const int64_t rt = tile / kt, ct = tile % kt, r = rt * 128 + in / 8, col = ct * 128 + in % 8 * 16;
        sycl::uint4 v{0, 0, 0, 0};
        if (r < T) v = *reinterpret_cast<const sycl::uint4*>(X + r * K + col);
        *reinterpret_cast<sycl::uint4*>(d + c * 16) = v;
    });
    return d;
}
#endif

#if STRATA_ONEDNN_I8
// oneDNN's int8 matmul (the image engine's oneDNN), where its GPU engine takes the queue's device (Intel's GPUs): X's
// row scales (one a row over the whole of K: oneDNN takes them as groups of K), W's column scales and the bias in its
// epilogue, BF16 out.  On the B70 (2026-11-06), against oneMKL's int8 product (int32 sums out): 4115 x 16384 x 3072
// 1.46 ms (1.59), 4115 x 3072 x 16384 1.22 (1.24), 8230 x 3072 x 16384 2.48 (2.51), 4115 x 3072 x 3072 0.33 (0.29),
// 1024 rows 0.081 (0.082).  A primitive a shape, kept; none on a device whose engine oneDNN refuses.
struct Dnnl {
    std::optional<dnnl::engine> eng;
    bool failed = false;
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool>, dnnl::matmul> prims;
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, dnnl::matmul> prims_s32;   // int32 out, no scales
};

// oneDNN's stream on a queue: the queue's own belonging (Runtime::queue_item), gone when its stream is destroyed -
// keyed by the bare queue address it would outlive the queue and meet the next one there
struct DnnlStream {
    explicit DnnlStream(sycl::queue&) {}
    std::optional<dnnl::stream> s;
};

std::mutex g_dnnl_mu;
std::unordered_map<sycl::device, Dnnl> g_dnnl;

// Whether oneDNN's GPU engine takes q's device (made once a device).
bool onednn_ok(sycl::queue& q) {
    onednn_quiet();
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    if (!d.failed && !d.eng) {
        try {
            d.eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        } catch (const std::exception&) {
            d.failed = true;
        }
    }
    return !d.failed;
}

bool onednn_gemm(sycl::queue& q, const int8_t* X, const float* sx, const int8_t* W, const float* sw,
                 const float* bias, uint16_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    using namespace dnnl;
    if (!onednn_ok(q)) return false;
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    try {
        const memory::desc a_md({T, K}, memory::data_type::s8, memory::format_tag::ab);
        const memory::desc w_md({K, N}, memory::data_type::s8, memory::format_tag::ba);   // W [N][K] row-major
        const memory::desc b_md({1, N}, memory::data_type::f32, memory::format_tag::ab);
        const memory::desc y_md({T, N}, memory::data_type::bf16, memory::dims{ldy, 1});
        const auto key = std::make_tuple(T, N, K, ldy, bias != nullptr);
        auto it = d.prims.find(key);
        if (it == d.prims.end()) {
            primitive_attr attr;
            attr.set_scales(DNNL_ARG_SRC, 3, {1, K}, memory::data_type::f32);
            attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
            const auto pd = bias != nullptr ? matmul::primitive_desc(*d.eng, a_md, w_md, b_md, y_md, attr)
                                            : matmul::primitive_desc(*d.eng, a_md, w_md, y_md, attr);
            it = d.prims.emplace(key, matmul(pd)).first;
        }
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, mem(a_md, X)}, {DNNL_ARG_WEIGHTS, mem(w_md, W)}, {DNNL_ARG_DST, mem(y_md, Y)},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
             mem(memory::desc({T, 1}, memory::data_type::f32, memory::format_tag::ab), sx)},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
             mem(memory::desc({N}, memory::data_type::f32, memory::format_tag::a), sw)}};
        if (bias != nullptr) args.emplace(DNNL_ARG_BIAS, mem(b_md, bias));
        it->second.execute(*ds.s, args);
        return true;
    } catch (const std::exception&) {
        d.failed = true;   // the product refused: the library's from here on
        return false;
    }
}

// The same with the int32 sums out, no scales nor bias (prefill::Gemm::i8's product where oneMath has none).
bool onednn_gemm_s32(sycl::queue& q, const int8_t* X, const int8_t* W, int32_t* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy) {
    using namespace dnnl;
    if (!onednn_ok(q)) return false;
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    try {
        const memory::desc a_md({T, K}, memory::data_type::s8, memory::format_tag::ab);
        const memory::desc w_md({K, N}, memory::data_type::s8, memory::format_tag::ba);
        const memory::desc y_md({T, N}, memory::data_type::s32, memory::dims{ldy, 1});
        const auto key = std::make_tuple(T, N, K, ldy);
        auto it = d.prims_s32.find(key);
        if (it == d.prims_s32.end())
            it = d.prims_s32.emplace(key, matmul(matmul::primitive_desc(*d.eng, a_md, w_md, y_md))).first;
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        it->second.execute(*ds.s, {{DNNL_ARG_SRC, mem(a_md, X)}, {DNNL_ARG_WEIGHTS, mem(w_md, W)},
                                   {DNNL_ARG_DST, mem(y_md, Y)}});
        return true;
    } catch (const std::exception&) {
        d.failed = true;
        return false;
    }
}
#endif

#if STRATA_ONEDNN_I8
// XeWay (opt-in, STRATA_PREFILL_WOQ=1; correct since the scale fix of 2026-12-05 but no faster end to end):
// Q8_0 dense prompt products on oneDNN's weight-decompression matmul -
// FP16 X by int8 W with an FP16 scale a 32 values of K, FP32 sums.  oneDNN reads the int8 values as a plain [N][K]
// matrix, so each weight is repacked once (int8 [N][K], scales [N][K/32]) into a copy kept for the process.
struct WoqCopy { int8_t* w = nullptr; sycl::half* sc = nullptr; };
std::mutex g_woq_mu;
std::map<std::pair<const void*, int64_t>, WoqCopy> g_woq;   // (the blocks, N * K)
std::map<std::tuple<sycl::device*, int64_t, int64_t, int64_t, int64_t>, dnnl::matmul> g_woq_prims;
size_t g_woq_bytes = 0;

// rows: the engine's kNativeQ8Rows layout (a row's K int8 values, then its K/32 FP16 scales): oneDNN reads the int8
// values in place (row stride K + K / 16 bytes); only the scales are copied (oneDNN reads them packed), 1/16 of it
bool woq_q8(sycl::queue& q, const uint16_t* X, const void* blocks, bool rows, float* Y, int64_t T, int64_t N, int64_t K,
            int64_t ldy) {
    using namespace dnnl;
    if (K % 32 != 0 || !onednn_ok(q)) return false;
    WoqCopy cp;
    {
        std::lock_guard<std::mutex> lk(g_woq_mu);
        auto it = g_woq.find({blocks, N * K});
        if (it == g_woq.end()) {
            if (!rows) cp.w = sycl::malloc_device<int8_t>((size_t) (N * K), q);
            cp.sc = sycl::malloc_device<sycl::half>((size_t) (N * (K / 32)), q);
            if ((!rows && cp.w == nullptr) || cp.sc == nullptr) {
                if (cp.w) sycl::free(cp.w, q);
                if (cp.sc) sycl::free(cp.sc, q);
                return false;
            }
            const auto* src = static_cast<const uint8_t*>(blocks);
            int8_t* w = cp.w;
            sycl::half* sc = cp.sc;
            const int64_t nb = N * (K / 32), kb = K / 32, rb = K + K / 16;
            if (rows)
                q.parallel_for(sycl::range<1>((size_t) nb), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0], n = i / kb, b = i % kb;
                    const uint8_t* p = src + n * rb + K + 2 * b;
                    sc[b * N + n] = sycl::bit_cast<sycl::half>((uint16_t) (p[0] | (uint16_t) p[1] << 8));   // group-major (oneDNN)
                });
            else
                q.parallel_for(sycl::range<1>((size_t) nb * 32), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0], b = i / 32, j = i % 32;   // block b (row-major: n, then K/32)
                    const uint8_t* blk = src + b * 34;
                    w[b * 32 + j] = (int8_t) blk[2 + j];
                    if (j == 0) sc[(b % kb) * N + b / kb] = sycl::bit_cast<sycl::half>((uint16_t) (blk[0] | (uint16_t) blk[1] << 8));
                });
            g_woq_bytes += (rows ? 0 : (size_t) (N * K)) + (size_t) (N * (K / 32)) * 2;
            it = g_woq.emplace(std::make_pair(blocks, N * K), cp).first;
            if (static int said = 0; said++ % 64 == 0)
                std::fprintf(stderr, "xestrata prefill: WOQ copies %zu, %.0f MiB\n", g_woq.size(), g_woq_bytes / 1048576.0);
        }
        cp = it->second;
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    // oneDNN takes no runtime row count here (its reference kernel, ~1000x slower), and a primitive a row count can
    // compile a kernel (up to ~1.5 s): the rows go up to a multiple of 64 (256 past 2048), through padded scratch for
    // a ragged piece, and the first product of a weight shape makes every multiple of 64 up to 2048 at once
    const int64_t Tp = T <= 2048 ? (T + 63) / 64 * 64 : (T + 255) / 256 * 256;
    const auto prim = [&](int64_t t, int64_t ld) -> dnnl::matmul& {
        const auto key = std::make_tuple(reinterpret_cast<sycl::device*>(&d), t, N, rows ? -K : K, ld);
        auto it = g_woq_prims.find(key);
        if (it == g_woq_prims.end()) {
            const memory::desc x_md({t, K}, memory::data_type::f16, memory::format_tag::ab);
            const memory::desc w_md = rows ? memory::desc({K, N}, memory::data_type::s8, memory::dims{1, K + K / 16})
                                           : memory::desc({K, N}, memory::data_type::s8, memory::format_tag::ba);
            const memory::desc y_md({t, N}, memory::data_type::f32, memory::dims{ld, 1});
            primitive_attr attr;
            attr.set_fpmath_mode(fpmath_mode::f16, true);
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {32, 1}, memory::data_type::f16);
            // a scratchpad of our own per queue: the library's is shared by every primitive, and the prompt path and
            // the decode windows run products on different queues at once (it corrupted prompts under load)
            attr.set_scratchpad_mode(scratchpad_mode::user);
            it = g_woq_prims.emplace(key, matmul(matmul::primitive_desc(*d.eng, x_md, w_md, y_md, attr))).first;
        }
        return it->second;
    };
    try {
        if (g_woq_prims.find(std::make_tuple(reinterpret_cast<sycl::device*>(&d), (int64_t) 64, N, rows ? -K : K, N)) ==
            g_woq_prims.end()) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int64_t t = 64; t <= 2048; t += 64) prim(t, N);
            std::fprintf(stderr, "xestrata prefill: WOQ primitives for %lld x %lld made in %.0f ms\n", (long long) N,
                         (long long) K, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const bool pad = Tp != T;
        const uint16_t* Xr = X;
        float* Yr = Y;
        if (pad) {
            static std::map<sycl::queue*, std::pair<void*, size_t>> scratch;   // (under g_dnnl_mu)
            auto& sc = scratch[&q];
            const size_t need = (size_t) (Tp * K) * 2 + (size_t) (Tp * N) * 4;
            if (sc.second < need) {
                if (sc.first) { q.wait(); sycl::free(sc.first, q); }
                sc.first = sycl::malloc_device(need, q);
                sc.second = sc.first ? need : 0;
                if (!sc.first) return false;
            }
            auto* xs = static_cast<uint16_t*>(sc.first);
            q.memcpy(xs, X, (size_t) (T * K) * 2);
            q.memset(xs + T * K, 0, (size_t) ((Tp - T) * K) * 2);
            Xr = xs;
            Yr = reinterpret_cast<float*>(static_cast<char*>(sc.first) + (size_t) (Tp * K) * 2);
        }
        const int64_t ld = pad ? N : ldy;
        const memory::desc x_md({Tp, K}, memory::data_type::f16, memory::format_tag::ab);
        const memory::desc w_md = rows ? memory::desc({K, N}, memory::data_type::s8, memory::dims{1, K + K / 16})
                                       : memory::desc({K, N}, memory::data_type::s8, memory::format_tag::ba);
        const memory::desc y_md({Tp, N}, memory::data_type::f32, memory::dims{ld, 1});
        // oneDNN reads grouped weight scales as [K/32][N] row-major whatever the descriptor says (2026-12-05: the
        // N-major copy of before gave wrong products everywhere; a random-data test against a CPU reference)
        const memory::desc sc_md({K / 32, N}, memory::data_type::f16, memory::format_tag::ab);
        dnnl::matmul& mm = prim(Tp, ld);
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        dnnl_memory_desc_t sp_c = nullptr;
        dnnl_memory_desc_clone(&sp_c, dnnl_primitive_desc_query_md(mm.get_primitive_desc(), dnnl_query_scratchpad_md, 0));
        const memory::desc sp_md(sp_c);   // (owns the clone)
        std::unordered_map<int, memory> margs{{DNNL_ARG_SRC, mem(x_md, Xr)},
                                              {DNNL_ARG_WEIGHTS, mem(w_md, rows ? blocks : (const void*) cp.w)},
                                              {DNNL_ARG_DST, mem(y_md, Yr)},
                                              {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(sc_md, cp.sc)}};
        if (const size_t spn = sp_md.get_size(); spn > 0) {
            static std::map<sycl::queue*, std::pair<void*, size_t>> spad;   // (under g_dnnl_mu)
            auto& sp = spad[&q];
            if (sp.second < spn) {
                if (sp.first) { q.wait(); sycl::free(sp.first, q); }
                sp.first = sycl::malloc_device(spn, q);
                sp.second = sp.first ? spn : 0;
                if (!sp.first) return false;
            }
            margs.emplace(DNNL_ARG_SCRATCHPAD, mem(sp_md, sp.first));
        }
        mm.execute(*ds.s, margs);
        if (pad) {   // the real rows out of the padded product
            const float* ys = Yr;
            q.parallel_for(sycl::range<2>((size_t) T, (size_t) N), [=](sycl::id<2> i) {
                Y[(int64_t) i[0] * ldy + (int64_t) i[1]] = ys[(int64_t) i[0] * N + (int64_t) i[1]];
            });
        }
        return true;
    } catch (const std::exception& e) {
        if (static int said = 0; said++ < 3) std::fprintf(stderr, "xestrata prefill: WOQ refused: %s\n", e.what());
        return false;
    }
}
#endif

}  // namespace

bool woq_q8_gemm(const uint16_t* X, const void* blocks, bool rows, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, void* stream) {
#if STRATA_ONEDNN_I8
    static const bool on = [] { const char* v = std::getenv("STRATA_PREFILL_WOQ"); return v && v[0] == '1'; }();
    if (!on || T <= 0) return false;
    return woq_q8(core::Runtime::get().stream(stream), X, blocks, rows, Y, T, N, K, ldy <= 0 ? N : ldy);
#else
    (void) X; (void) blocks; (void) rows; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) stream;
    return false;
#endif
}

#if STRATA_HIP_KITCHEN
bool hip_kitchen::attn(sycl::queue& q, const uint16_t* q16, const uint16_t* k16, const uint16_t* v16, int64_t T,
                       int64_t heads, int64_t hd, int64_t r0, int64_t first, uint16_t* out16) {
    if (!kitchen_ok(q) || kitchen_attn == nullptr) return false;
    void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
    return kitchen_attn(q16, k16, v16, T, heads, hd, r0, first, out16, s) == 0;
}
#endif

bool i8_gemm_ok(void* stream) {
    sycl::queue& q = core::Runtime::get().stream(stream);
#if STRATA_CUTLASS
    if (cutlass_of(q).any()) return true;
#endif
#if STRATA_ONEDNN_I8
    if (onednn_ok(q)) return true;
#endif
#if STRATA_HIP_KITCHEN
    if (kitchen_ok(q)) return true;
#endif
    return false;
}

bool i8_gemm_bf16(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, uint16_t* Y,
                 int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (T <= 0 || N <= 0) return true;
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (ldy <= 0) ldy = N;
#if STRATA_CUTLASS
    if (cutlass_gemm(q, cutlass_i8::Problem{X, W, sx, sw, bias, Y, T, N, K, ldy})) {
        if (!stream) q.wait();
        return true;
    }
#endif
#if STRATA_ONEDNN_I8
    if (onednn_gemm(q, X, sx, W, sw, bias, Y, T, N, K, ldy)) {
        if (!stream) q.wait();
        return true;
    }
#endif
#if STRATA_HIP_KITCHEN
    // its kernels read rows 16 bytes at a time; X in its tiles where K takes them
    if (K % 16 == 0 && kitchen_ok(q)) {
        void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
        const int8_t* xt = K % 128 == 0 ? kitchen_tiles(q, X, T, K) : nullptr;
        if (xt != nullptr ? kitchen_tiled(xt, W, Y, sx, sw, bias, T, N, K, ldy, s) == 0
                          : kitchen_module()(X, W, Y, sx, sw, bias, T, N, K, ldy, s) == 0) {
            if (!stream) q.wait();
            return true;
        }
    }
#endif
    return false;
}

bool i8_gemm_s32_ok([[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    return onednn_ok(core::Runtime::get().stream(stream));
#else
    return false;
#endif
}

bool i8_gemm_s32([[maybe_unused]] const int8_t* X, [[maybe_unused]] const int8_t* W, [[maybe_unused]] int32_t* Y,
                 int64_t T, int64_t N, [[maybe_unused]] int64_t K, int64_t ldy, void* stream) {
    if (T <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (!onednn_gemm_s32(q, X, W, Y, T, N, K, ldy > 0 ? ldy : N)) return false;
    if (!stream) q.wait();
    return true;
#else
    (void) ldy;
    (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
