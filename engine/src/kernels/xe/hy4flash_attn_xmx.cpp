// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/hy4flash_attn_xmx.cpp - Hy4-flash's absorbed MLA with attention sinks (ds41_sink_attn's semantics on
// its 576-wide rows, hy4flash_mla_attn's results) on Xe's matrix engines.  See include/strata/kernels/hy4flash.hpp.
//
// ds41_attn_xmx.cpp's kernel (glm5_mla_xmx.cpp's scheme, after qsa_prompt_attn.cpp's Intel kernel, Strata's "v2") with
// Hy4-flash's rows: K a 576-dim row (the 512 latent dims, then the 64 rotated ones), V its first 512 dims, the query
// heads sharing it; a token's rows are its window's ring rows, then its selected cells (a sparse layer: a window of
// one, its own cell, and the indexer's).
//   * a work-group of 16 sub-groups takes one (token, 16 heads) and walks the token's rows 16 at a time with an
//     online softmax; sub-groups 2g and 2g + 1 own dims [64g, 64g + 64) for q.k and p.v, heads 0-7 and 8-15, and
//     sub-groups 0 and 1 the rotated dims [512, 576) for q.k as well;
//   * a chunk's rows are gathered once into local memory, rounded to FP16 (the rows are FP32 in the ring and the
//     cache; llama.cpp keeps its K and V in FP16 as well), and serve as K (col-major B) and as V (row-major B);
//   * q and p are FP16 hi + lo (about 22 bits), as there;
//   * the sink: a head's softmax starts at its sink's logit with weight 1 and no value.
#include "strata/kernels/hy4flash.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/core/runtime.hpp"
#include "device_target.hpp"
#include "mma_gemm.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_hy4flash_attn_xmx
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using sycl::half;

constexpr int L = 512;            // V's dims (the latent)
constexpr int KD = 576;           // K's (and q's) dims: the latent, then the rotated ones
constexpr int R = 16;             // heads a work-group: two 8-row tiles
constexpr int NG = L / 64;        // V's 64-dim groups (one a sub-group pair)
constexpr int NGK = KD / 64;      // K's: the last one sub-groups 0 and 1 take besides their own
constexpr int SGS = 16;           // sub-group size
constexpr int NSG = 2 * NG;       // sub-groups: a group's dims x a tile of 8 rows
[[maybe_unused]] constexpr int WG = NSG * SGS;     // work-items
constexpr int CH = 16;            // rows a chunk: a lane each in the softmax
constexpr int QS = KD + 8;        // row strides in halves (16-byte aligned rows)
constexpr int KR = KD + 8;
[[maybe_unused]] constexpr int KV_HALVES = 2 * R * QS > CH * KR ? 2 * R * QS : CH * KR;   // the chunk's rows; q (hi + lo) at the start
[[maybe_unused]] constexpr int TM = 8, TN = 16, TK = 16;
[[maybe_unused]] constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
[[maybe_unused]] constexpr float TAU = 8.0f;                   // a row's reference moves past 2^TAU only
[[maybe_unused]] constexpr float PSCALE = 16384.0f / 256.0f;   // p' = p 2^(14 - TAU) <= 2^14 within FP16
[[maybe_unused]] constexpr float LOG2E = 1.4426950408889634f;

template<typename A>
inline auto at(const A& a, size_t off) {
    return a.template get_multi_ptr<sycl::access::decorated::no>() + off;
}

// XeMaya: RR heads a work-group (16, or 32 where the block's heads allow): 32 load and convert each chunk's rows once
// for the token instead of twice and give each barrier twice the products (the B70 stalled 67% of the time, 23% at
// the barriers); RR / 8 row tiles x the 8 dim groups as sub-groups (512 work-items at 32)
template<int RR>
struct HyXmx {
    static constexpr int NRT = RR / TM, NSGT = NRT * NG, WGT = NSGT * SGS;
    static constexpr int KVH = 2 * RR * QS > CH * KR ? 2 * RR * QS : CH * KR;
    const float* q;
    const float* raw;
    const float* comp;
    const int32_t* pos;
    const int32_t* ids;
    const int32_t* count;
    const float* sinks;
    int64_t ring, comp_stride, cap;
    int H, window;
    float scale_log2;
    float* out;
    sycl::local_accessor<half, 1> kvq;      // the chunk's rows [CH][KR]; at the start qh [RR][QS], ql [RR][QS]
    sycl::local_accessor<long long, 1> rows;
    sycl::local_accessor<float, 3> part;    // [NGK][RR][CH]: q.k per 64-dim group
    sycl::local_accessor<half, 3> pp;       // [2][RR][CH]: p' hi, lo
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    // x as FP16 hi + lo (qsa_prompt_attn.cpp's split: hi back to FP32 through its bits, so lo is not optimized away)
    static void split(float x, half& hi, half& lo) {
        hi = half(x);
        lo = half(x - f32_from_f16(sycl::bit_cast<uint16_t>(hi)));
    }

    void operator()(sycl::nd_item<2> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t_ = (int64_t) it.get_group(0), hg = (int64_t) it.get_group(1);
        const int t = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int g = s / NRT, mt = s % NRT;   // this sub-group's dim group and row tile
        const float* qp = q + (t_ * H + hg * RR) * KD;   // q and out: rows of KD floats (out's first L written)
        float* op = out + (t_ * H + hg * RR) * KD;
        // the token's rows: its window's raw rows, oldest first, then its selected compressed rows (ds41_sink_attn's)
        const int64_t p = pos[t_];
        const int64_t first = sycl::max<int64_t>(0, p - window + 1);
        const int64_t nw = p - first + 1;
        const int64_t nc = count != nullptr ? sycl::min<int64_t>(count[t_], cap) : 0;
        const int64_t width = nw + nc;
        const int32_t* sel = ids + t_ * cap;
        const size_t QH = 0, QL = (size_t) RR * QS;

        // q: 16 heads, times 2^(14 - e) for its largest |value| < 2^e, as FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < RR * KD; i += WGT) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;   // qm < 2^qe
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < RR * KD; i += WGT) {
            const int r = i / KD, d = i % KD;
            half hi, lo;
            split(qp[i] * qup, hi, lo);
            kvq[QH + (size_t) r * QS + d] = hi;
            kvq[QL + (size_t) r * QS + d] = lo;
        }
        if (t < RR) {   // the sink: weight 1 at its own logit, no value
            mrow[t] = sinks[hg * RR + t] * LOG2E;
            lsum[t] = 1.0f;
        }
        sycl::group_barrier(grp);
        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> qa[4], qb[4], ra[4], rb[4];
        const bool rot = g == 0;   // this sub-group takes the rotated dims [L, KD) too
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) mt * TM * QS + (size_t) g * 64 + (size_t) kk * TK;
            mx::joint_matrix_load(sg, qa[kk], at(kvq, QH + off), QS);
            mx::joint_matrix_load(sg, qb[kk], at(kvq, QL + off), QS);
            const size_t roff = (size_t) mt * TM * QS + (size_t) L + (size_t) kk * TK;
            if (rot) {
                mx::joint_matrix_load(sg, ra[kk], at(kvq, QH + roff), QS);
                mx::joint_matrix_load(sg, rb[kk], at(kvq, QL + roff), QS);
            }
        }
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc[4];
        for (int nt = 0; nt < 4; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);

        if constexpr (RR == 32) {
            // XeMaya: the chunks double-buffered in kvq (q's staging, twice a chunk, is free once q is in the registers):
            // chunk k + 1's rows read into registers before chunk k's q.k and stored after its p.v, so that their reads
            // run beside the products; each lane finds its rows' places itself (no rows[] and its barrier, no 64-bit
            // modulo).  Three barriers a chunk instead of five
            static_assert(2 * CH * KR <= KVH, "two chunks fit q's staging");
            constexpr int ITEMS = CH * (KD / 8), NIT = (ITEMS + WGT - 1) / WGT;
            const int64_t nch = (width + CH - 1) / CH;
            const int64_t base0 = first % ring;
            auto src_of = [&](int64_t j) -> const float* {   // cell j's row, or null past the token's
                if (j >= width) return nullptr;
                if (j < nw) {
                    int64_t ix = base0 + j;
                    if (ix >= ring) ix -= ring;
                    return raw + ix * KD;
                }
                return comp + (int64_t) sel[j - nw] * comp_stride;
            };
            sycl::float4 la[NIT], lb[NIT];
            auto issue = [&](int64_t k) {
                for (int it = 0; it < NIT; ++it) {
                    const int i = t + it * WGT;
                    la[it] = lb[it] = sycl::float4(0.0f);
                    if (i < ITEMS) {
                        const int c = i / (KD / 8), pc = i % (KD / 8);
                        const float* src = src_of(k * CH + c);
                        if (src != nullptr) {
                            la[it] = *reinterpret_cast<const sycl::float4*>(src + pc * 8);
                            lb[it] = *reinterpret_cast<const sycl::float4*>(src + pc * 8 + 4);
                        }
                    }
                }
            };
            auto put = [&](int64_t k) {
                const size_t bo = (size_t) (k & 1) * CH * KR;
                for (int it = 0; it < NIT; ++it) {
                    const int i = t + it * WGT;
                    if (i < ITEMS) {
                        const int c = i / (KD / 8), pc = i % (KD / 8);
                        sycl::vec<half, 8> h;
                        h[0] = half(la[it][0]); h[1] = half(la[it][1]); h[2] = half(la[it][2]); h[3] = half(la[it][3]);
                        h[4] = half(lb[it][0]); h[5] = half(lb[it][1]); h[6] = half(lb[it][2]); h[7] = half(lb[it][3]);
                        *reinterpret_cast<sycl::vec<half, 8>*>(at(kvq, bo + (size_t) c * KR + (size_t) pc * 8).get()) = h;
                    }
                }
            };
            if (nch > 0) issue(0);
            sycl::group_barrier(grp);   // every sub-group has its q: kvq is the chunks'
            if (nch > 0) put(0);
            for (int64_t k = 0; k < nch; ++k) {   // uniform over the work-group
                const int nh = (int) sycl::min<int64_t>(CH, width - k * CH);
                const size_t bo = (size_t) (k & 1) * CH * KR;
                sycl::group_barrier(grp);   // chunk k's rows stored; the last chunk's p.v is done with part, pp, alpha
                if (k + 1 < nch) issue(k + 1);
                {   // q.k of this sub-group's 8 rows and 64 dims over the 16 cells: hi and lo
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c;
                    mx::joint_matrix_fill(sg, c, 0.0f);
                    for (int kk = 0; kk < 4; ++kk) {
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                        mx::joint_matrix_load(sg, b, at(kvq, bo + (size_t) g * 64 + (size_t) kk * TK), KR);
                        mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                        mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                    }
                    mx::joint_matrix_store(sg, c, at(part, (size_t) (g * RR + mt * TM) * CH), CH, mx::layout::row_major);
                    if (rot) {   // the rotated dims into the last group's partials
                        mx::joint_matrix_fill(sg, c, 0.0f);
                        for (int kk = 0; kk < 4; ++kk) {
                            mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                            mx::joint_matrix_load(sg, b, at(kvq, bo + (size_t) L + (size_t) kk * TK), KR);
                            mx::joint_matrix_mad(sg, c, ra[kk], b, c);
                            mx::joint_matrix_mad(sg, c, rb[kk], b, c);
                        }
                        mx::joint_matrix_store(sg, c, at(part, (size_t) ((NGK - 1) * RR + mt * TM) * CH), CH,
                                               mx::layout::row_major);
                    }
                }
                sycl::group_barrier(grp);
                {   // online softmax: sub-group s takes row s, lane = cell; the groups' partials in order
                    const int r = s, cc = lane;
                    float sc = part[0][r][cc];
                    for (int gg = 1; gg < NGK; ++gg) sc += part[gg][r][cc];
                    const float x = cc < nh ? sc * qdown : NEG_INF;
                    const float mxv = sycl::reduce_over_group(sg, x, sycl::maximum<float>());
                    const float m_old = mrow[r];
                    const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                    const float e = x == NEG_INF ? 0.0f : sycl::exp2(x - m_new);
                    const float sum = sycl::reduce_over_group(sg, e, sycl::plus<float>());
                    half hi, lo;
                    split(e * PSCALE, hi, lo);
                    pp[0][r][cc] = hi;
                    pp[1][r][cc] = lo;
                    if (lane == 0) {
                        const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                        alpha[r] = a;
                        lsum[r] = sycl::fma(lsum[r], a, sum);
                        mrow[r] = m_new;
                    }
                }
                sycl::group_barrier(grp);
                {   // p.v: this sub-group's 8 rows x its 64 dims (Xe's DPAS layout: a lane a column, element i in row i)
                    float f[TM];
                    bool same = true;
                    for (int i = 0; i < TM; ++i) {
                        f[i] = alpha[mt * TM + i];
                        same = same && f[i] == 1.0f;
                    }
                    if (!same)
                        for (int nt = 0; nt < 4; ++nt) {
                            int i = 0;
                            mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                        }
                    mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> ph, pl;
                    mx::joint_matrix_load(sg, ph, at(pp, (size_t) (mt * TM) * CH), CH);
                    mx::joint_matrix_load(sg, pl, at(pp, (size_t) (RR + mt * TM) * CH), CH);
    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::row_major> b;
                        mx::joint_matrix_load(sg, b, at(kvq, bo + (size_t) g * 64 + (size_t) nt * TN), KR);
                        mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                        mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
                    }
                }
                if (k + 1 < nch) put(k + 1);   // (into the other buffer: its last reader, chunk k - 1's p.v, is done)
            }
        } else {   // (16 heads: the first loop; the prefetched rows spilled its registers, 2.5x slower)
            for (int64_t c0 = 0; c0 < width; c0 += CH) {   // uniform over the work-group
                const int nh = (int) sycl::min<int64_t>(CH, width - c0);
                if (t < CH) {   // a row's place: its float offset in raw, or -(its float offset in comp) - 2; -1 none
                    long long r = -1;
                    if (t < nh) {
                        const int64_t j = c0 + t;
                        r = j < nw ? ((first + j) % ring) * KD : -((long long) sel[j - nw] * comp_stride) - 2;
                    }
                    rows[t] = r;
                }
                sycl::group_barrier(grp);   // rows ready; the last chunk (and q's staging) is done with kvq, part, pp
                for (int i = t; i < CH * (KD / 8); i += WGT) {
                    const int c = i / (KD / 8), pc = i % (KD / 8);
                    const long long r = rows[c];
                    // (a row that is not there reads the ring's first row and stores zeros: no address outside the buffers)
                    const float* src = r >= 0 ? raw + r : r == -1 ? raw : comp + (-(r + 2));
                    // (XeMaya: two 16-byte reads and one 16-byte store, not eight of each: the B70 stalled half its time
                    //  on loads)
                    const sycl::float4 a = *reinterpret_cast<const sycl::float4*>(src + pc * 8);
                    const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(src + pc * 8 + 4);
                    sycl::vec<half, 8> h;
                    if (r == -1) {
                        h = sycl::vec<half, 8>(half(0.0f));
                    } else {
                        h[0] = half(a[0]); h[1] = half(a[1]); h[2] = half(a[2]); h[3] = half(a[3]);
                        h[4] = half(b[0]); h[5] = half(b[1]); h[6] = half(b[2]); h[7] = half(b[3]);
                    }
                    *reinterpret_cast<sycl::vec<half, 8>*>(at(kvq, (size_t) c * KR + (size_t) pc * 8).get()) = h;
                }
                sycl::group_barrier(grp);
                {   // q.k of this sub-group's 8 rows and 64 dims over the 16 cells: hi and lo
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c;
                    mx::joint_matrix_fill(sg, c, 0.0f);
                    for (int kk = 0; kk < 4; ++kk) {
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                        mx::joint_matrix_load(sg, b, at(kvq, (size_t) g * 64 + (size_t) kk * TK), KR);
                        mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                        mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                    }
                    mx::joint_matrix_store(sg, c, at(part, (size_t) (g * RR + mt * TM) * CH), CH, mx::layout::row_major);
                    if (rot) {   // the rotated dims into the last group's partials
                        mx::joint_matrix_fill(sg, c, 0.0f);
                        for (int kk = 0; kk < 4; ++kk) {
                            mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                            mx::joint_matrix_load(sg, b, at(kvq, (size_t) L + (size_t) kk * TK), KR);
                            mx::joint_matrix_mad(sg, c, ra[kk], b, c);
                            mx::joint_matrix_mad(sg, c, rb[kk], b, c);
                        }
                        mx::joint_matrix_store(sg, c, at(part, (size_t) ((NGK - 1) * RR + mt * TM) * CH), CH,
                                               mx::layout::row_major);
                    }
                }
                sycl::group_barrier(grp);
                {   // online softmax: sub-group s takes row s, lane = cell; the groups' partials in order
                    const int r = s, cc = lane;
                    float sc = part[0][r][cc];
                    for (int gg = 1; gg < NGK; ++gg) sc += part[gg][r][cc];
                    const float x = cc < nh && rows[cc] != -1 ? sc * qdown : NEG_INF;
                    const float mxv = sycl::reduce_over_group(sg, x, sycl::maximum<float>());
                    const float m_old = mrow[r];
                    const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                    const float e = x == NEG_INF ? 0.0f : sycl::exp2(x - m_new);
                    const float sum = sycl::reduce_over_group(sg, e, sycl::plus<float>());
                    half hi, lo;
                    split(e * PSCALE, hi, lo);
                    pp[0][r][cc] = hi;
                    pp[1][r][cc] = lo;
                    if (lane == 0) {
                        const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                        alpha[r] = a;
                        lsum[r] = sycl::fma(lsum[r], a, sum);
                        mrow[r] = m_new;
                    }
                }
                sycl::group_barrier(grp);
                {   // p.v: this sub-group's 8 rows x its 64 dims; an 8 x 16 accumulator's lane holds a column, element i in
                    // row i (Xe's DPAS layout, as qsa_prompt_attn.cpp relies on; glm5_parity's test_mla_xmx checks it)
                    float f[TM];
                    bool same = true;
                    for (int i = 0; i < TM; ++i) {
                        f[i] = alpha[mt * TM + i];
                        same = same && f[i] == 1.0f;
                    }
                    if (!same)
                        for (int nt = 0; nt < 4; ++nt) {
                            int i = 0;
                            mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                        }
                    mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> ph, pl;
                    mx::joint_matrix_load(sg, ph, at(pp, (size_t) (mt * TM) * CH), CH);
                    mx::joint_matrix_load(sg, pl, at(pp, (size_t) (RR + mt * TM) * CH), CH);
    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::row_major> b;
                        mx::joint_matrix_load(sg, b, at(kvq, (size_t) g * 64 + (size_t) nt * TN), KR);
                        mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                        mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
                    }
                }
            }
        }
        sycl::group_barrier(grp);
        for (int nt = 0; nt < 4; ++nt)
            ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                const int r = mt * TM + (int) row;
                const float l = lsum[r];
                op[(int64_t) r * KD + g * 64 + nt * TN + (int) col] = l > 0.0f ? x * (1.0f / PSCALE) / l : 0.0f;
            });
#endif
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<SGS>};
    }
};

template<int RR>
constexpr size_t local_bytes() {
    return (size_t) HyXmx<RR>::KVH * 2 + (size_t) CH * 8 + (size_t) NGK * RR * CH * 4 + (size_t) 2 * RR * CH * 2 + 3 * RR * 4;
}

// The portable form, for a GPU without Intel's XMX kernels whose joint_matrix runs FP16 16 x 16 x 16 on 32 lanes
// (NVIDIA's tensor cores, from sm_70 on; xe::mma_shape_is), after qsa_prompt_attn.cpp's PromptAttnMma: the
// accumulators' layout unknown, 8 sub-groups of 32, sub-group g owns V's dim group g for all 16 rows (one 16-row tile)
// and sub-group 0 K's rotated group as well; each chunk's p.v starts from zero and goes through local memory into FP32
// registers (32 values a lane of the sub-group's 16 x 64), added to the output scaled by the softmax's correction.
// q is staged in two passes (hi, then lo) through the chunk's rows, so the work-group's local memory stays within
// the 48 KiB a CUDA block takes without asking.
namespace pm {
constexpr int SG = 32, NSG = NG, WG = NSG * SG, T16 = 16, CH = 16;
constexpr int KVH = R * QS > CH * KR ? R * QS : CH * KR;
static_assert(R == T16, "the 16 rows are one tile");
static_assert(WG == R * CH, "the softmax: a work-item a (row, cell)");
}  // namespace pm
using f32x4 = float __attribute__((ext_vector_type(4)));   // one 16-byte load (sycl::vec is split on NVPTX)

struct HyMma {
    const float* q;
    const float* raw;
    const float* comp;
    const int32_t* pos;
    const int32_t* ids;
    const int32_t* count;
    const float* sinks;
    int64_t ring, comp_stride, cap;
    int H, window;
    float scale_log2;
    float* out;
    sycl::local_accessor<half, 1> kvq;      // the chunk's rows [CH][KR]; at the start q's hi, then its lo [R][QS]
    sycl::local_accessor<long long, 1> rows;
    sycl::local_accessor<float, 1> part;    // [NGK][R][CH]: q.k per 64-dim group
    sycl::local_accessor<half, 1> pp;       // [2][R][CH]: p' hi, lo
    sycl::local_accessor<float, 1> st;      // [NSG][R][T16]: a sub-group's tile of p.v on its way to the registers
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    void operator()(sycl::nd_item<2> it) const {
        // an empty body where there are no FP16 matrix engines of this shape (AMD, NVIDIA before sm_70): never launched
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__AMDGCN__) || (defined(__NVPTX__) && STRATA_NV_ARCH < 700))
        (void) it;
#else
        using pm::CH;
        using pm::T16;
        using MA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, T16, T16, mx::layout::row_major>;
        using MBc = mx::joint_matrix<sycl::sub_group, half, mx::use::b, T16, T16, mx::layout::col_major>;
        using MBr = mx::joint_matrix<sycl::sub_group, half, mx::use::b, T16, T16, mx::layout::row_major>;
        using MC = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, T16, T16>;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t_ = (int64_t) it.get_group(0), hg = (int64_t) it.get_group(1);
        const int t = (int) it.get_local_id(1), g = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const float* qp = q + (t_ * H + hg * R) * KD;
        float* op = out + (t_ * H + hg * R) * KD;
        const int64_t p = pos[t_];
        const int64_t first = sycl::max<int64_t>(0, p - window + 1);
        const int64_t nw = p - first + 1;
        const int64_t nc = count != nullptr ? sycl::min<int64_t>(count[t_], cap) : 0;
        const int64_t width = nw + nc;
        const int32_t* sel = ids + t_ * cap;
        const size_t SG0 = (size_t) g * R * T16;

        float qm = 0.0f;
        for (int i = t; i < R * KD; i += pm::WG) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        if (t < R) {   // the sink: weight 1 at its own logit, no value
            mrow[t] = sinks[hg * R + t] * LOG2E;
            lsum[t] = 1.0f;
        }
        MA qa[4], qb[4], ra[4], rb[4];
        const bool rot = g == 0;   // this sub-group takes the rotated dims [L, KD) too
        for (int pass = 0; pass < 2; ++pass) {   // q's hi, then its lo, through the rows' local memory
            for (int i = t; i < R * KD; i += pm::WG) {
                const int r = i / KD, d = i % KD;
                half hi, lo;
                HyXmx<16>::split(qp[i] * qup, hi, lo);
                kvq[(size_t) r * QS + d] = pass == 0 ? hi : lo;
            }
            sycl::group_barrier(grp);
            for (int kk = 0; kk < 4; ++kk) {
                mx::joint_matrix_load(sg, pass == 0 ? qa[kk] : qb[kk], at(kvq, (size_t) g * 64 + (size_t) kk * T16), QS);
                if (rot)
                    mx::joint_matrix_load(sg, pass == 0 ? ra[kk] : rb[kk], at(kvq, (size_t) L + (size_t) kk * T16), QS);
            }
            sycl::group_barrier(grp);
        }
        constexpr int TPL = R * T16 / pm::SG, OPL = 4 * TPL;
        float o[OPL];
        for (int i = 0; i < OPL; ++i) o[i] = 0.0f;

        for (int64_t c0 = 0; c0 < width; c0 += CH) {   // uniform over the work-group
            const int nh = (int) sycl::min<int64_t>(CH, width - c0);
            if (t < CH) {   // a row's place: its float offset in raw, or -(its float offset in comp) - 2; -1 none
                long long r = -1;
                if (t < nh) {
                    const int64_t j = c0 + t;
                    r = j < nw ? ((first + j) % ring) * KD : -((long long) sel[j - nw] * comp_stride) - 2;
                }
                rows[t] = r;
            }
            sycl::group_barrier(grp);   // rows ready; the last chunk (and q's staging) is done with kvq, part, pp
            for (int i = t; i < CH * (KD / 8); i += pm::WG) {
                const int c = i / (KD / 8), pc = i % (KD / 8);
                const long long r = rows[c];
                half* dst = &kvq[(size_t) c * KR + (size_t) pc * 8];
                if (r == -1) {
                    for (int u = 0; u < 8; ++u) dst[u] = half(0.0f);
                } else {
                    const float* src = (r >= 0 ? raw + r : comp + (-(r + 2))) + pc * 8;
                    const f32x4 a = *reinterpret_cast<const f32x4*>(src), b = *reinterpret_cast<const f32x4*>(src + 4);
                    for (int u = 0; u < 4; ++u) {
                        dst[u] = half(a[u]);
                        dst[4 + u] = half(b[u]);
                    }
                }
            }
            sycl::group_barrier(grp);
            {   // q.k of the 16 rows and this sub-group's 64 dims (and the rotated ones), hi and lo
                MC c;
                mx::joint_matrix_fill(sg, c, 0.0f);
                for (int kk = 0; kk < 4; ++kk) {
                    MBc b;
                    mx::joint_matrix_load(sg, b, at(kvq, (size_t) g * 64 + (size_t) kk * T16), KR);
                    mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                    mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                }
                mx::joint_matrix_store(sg, c, at(part, (size_t) g * R * CH), CH, mx::layout::row_major);
                if (rot) {
                    mx::joint_matrix_fill(sg, c, 0.0f);
                    for (int kk = 0; kk < 4; ++kk) {
                        MBc b;
                        mx::joint_matrix_load(sg, b, at(kvq, (size_t) L + (size_t) kk * T16), KR);
                        mx::joint_matrix_mad(sg, c, ra[kk], b, c);
                        mx::joint_matrix_mad(sg, c, rb[kk], b, c);
                    }
                    mx::joint_matrix_store(sg, c, at(part, (size_t) (NGK - 1) * R * CH), CH, mx::layout::row_major);
                }
            }
            sycl::group_barrier(grp);
            {   // online softmax: a work-item a (row, cell), 16 neighbouring lanes a row; the groups' partials in order
                const int r = t / CH, cc = t % CH;
                float sc = part[(size_t) r * CH + cc];
                for (int gg = 1; gg < NGK; ++gg) sc += part[((size_t) gg * R + r) * CH + cc];
                const float x = cc < nh && rows[cc] != -1 ? sc * qdown : NEG_INF;
                float mxv = x;
                for (int sh = 1; sh < CH; sh <<= 1) mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, sh));
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                const float e = x == NEG_INF ? 0.0f : sycl::exp2(x - m_new);
                float sum = e;
                for (int sh = 1; sh < CH; sh <<= 1) sum += sycl::permute_group_by_xor(sg, sum, sh);
                half hi, lo;
                HyXmx<16>::split(e * PSCALE, hi, lo);
                pp[(size_t) r * CH + cc] = hi;
                pp[(size_t) (R + r) * CH + cc] = lo;
                if (cc == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            {   // p.v of the 16 rows and this sub-group's 64 dims, a tile at a time through local memory
                MA ph, pl;
                mx::joint_matrix_load(sg, ph, at(pp, 0), CH);
                mx::joint_matrix_load(sg, pl, at(pp, (size_t) R * CH), CH);
                for (int nt = 0; nt < 4; ++nt) {
                    MC acc;
                    mx::joint_matrix_fill(sg, acc, 0.0f);
                    MBr b;
                    mx::joint_matrix_load(sg, b, at(kvq, (size_t) g * 64 + (size_t) nt * T16), KR);
                    mx::joint_matrix_mad(sg, acc, ph, b, acc);
                    mx::joint_matrix_mad(sg, acc, pl, b, acc);
                    sycl::group_barrier(sg);   // the previous tile's values are read
                    mx::joint_matrix_store(sg, acc, at(st, SG0), T16, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int i = 0; i < TPL; ++i) {
                        const int e = lane + pm::SG * i;
                        o[nt * TPL + i] = sycl::fma(o[nt * TPL + i], alpha[e / T16], st[SG0 + e] * (1.0f / PSCALE));
                    }
                }
            }
        }
        for (int i = 0; i < OPL; ++i) {
            const int e = lane + pm::SG * (i % TPL), r = e / T16, col = (i / TPL) * T16 + e % T16;
            const float l = lsum[r];
            op[(int64_t) r * KD + g * 64 + col] = l > 0.0f ? o[i] / l : 0.0f;
        }
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(pm::SG)>}; }
};

constexpr size_t mma_local_bytes() {
    return (size_t) pm::KVH * 2 + (size_t) pm::CH * 8 + (size_t) NGK * R * pm::CH * 4 + (size_t) 2 * R * pm::CH * 2 +
           (size_t) pm::NSG * R * pm::T16 * 4 + 3 * R * 4;
}

}  // namespace

bool hy4flash_attn_xmx(const float* q, const float* raw, int64_t ring, const int32_t* pos, int window,
                       const float* comp, int64_t comp_stride, const int32_t* ids, const int32_t* count, int64_t id_cap,
                       const float* sinks, float scale, int n_heads, int dim, int dim_v, int64_t n_tokens, float* out,
                       void* stream) {
    if (n_tokens <= 0) return true;
    if (dim != KD || dim_v != L || n_heads <= 0 || n_heads % R != 0 || window <= 0 || ring < window ||
        n_tokens > 0x7fffffff || (count != nullptr && (comp == nullptr || ids == nullptr || id_cap <= 0 || comp_stride < KD)))
        return false;
    auto& queue = core::Runtime::get().stream(stream);
    const float scale_log2 = scale * LOG2E;
    const size_t lm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    if (!xmx_available(XmxType::f16) || lm < local_bytes<16>()) {
        // the portable form: tensor cores through joint_matrix's 16 x 16 x 16 on 32 lanes (NVIDIA from sm_70 on)
        if (!xe::mma_shape_is(queue, 16, 16, 16, 32) || lm < mma_local_bytes()) return false;
        const auto e = queue.submit([&](sycl::handler& h) {
            HyMma k{q, raw, comp, pos, ids, count, sinks, ring, comp_stride, id_cap, n_heads, window, scale_log2, out,
                    sycl::local_accessor<half, 1>(sycl::range<1>(pm::KVH), h),
                    sycl::local_accessor<long long, 1>(sycl::range<1>(pm::CH), h),
                    sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NGK * R * pm::CH), h),
                    sycl::local_accessor<half, 1>(sycl::range<1>((size_t) 2 * R * pm::CH), h),
                    sycl::local_accessor<float, 1>(sycl::range<1>((size_t) pm::NSG * R * pm::T16), h),
                    sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                    sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                    sycl::local_accessor<float, 1>(sycl::range<1>(R), h)};
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) (n_heads / R) * pm::WG}, {1, (size_t) pm::WG}),
                           k);
        });
        if (!stream) core::Runtime::get().wait(e, "hy4flash_attn_xmx (portable)");
        return true;
    }
    // XeMaya: 32 heads a work-group where they divide the block's and the local memory holds it
    // (XEMAYA_HY4FLASH_ATTN_R16=1: 16 as before)
    static const bool r16 = [] {
        const char* v = std::getenv("XEMAYA_HY4FLASH_ATTN_R16");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    auto run = [&](auto rr) {
        constexpr int RR = decltype(rr)::value;
        return queue.submit([&](sycl::handler& h) {
            HyXmx<RR> k{q, raw, comp, pos, ids, count, sinks, ring, comp_stride, id_cap, n_heads, window, scale_log2, out,
                        sycl::local_accessor<half, 1>(sycl::range<1>(HyXmx<RR>::KVH), h),
                        sycl::local_accessor<long long, 1>(sycl::range<1>(CH), h),
                        sycl::local_accessor<float, 3>(sycl::range<3>(NGK, RR, CH), h),
                        sycl::local_accessor<half, 3>(sycl::range<3>(2, RR, CH), h),
                        sycl::local_accessor<float, 1>(sycl::range<1>(RR), h),
                        sycl::local_accessor<float, 1>(sycl::range<1>(RR), h),
                        sycl::local_accessor<float, 1>(sycl::range<1>(RR), h)};
            h.parallel_for(sycl::nd_range<2>({(size_t) n_tokens, (size_t) (n_heads / RR) * HyXmx<RR>::WGT},
                                             {1, (size_t) HyXmx<RR>::WGT}), k);
        });
    };
    const bool r32 = !r16 && n_heads % 32 == 0 && lm >= local_bytes<32>() &&
                     queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= (size_t) HyXmx<32>::WGT;
    const auto e = r32 ? run(std::integral_constant<int, 32>{}) : run(std::integral_constant<int, 16>{});
    if (!stream) core::Runtime::get().wait(e, "hy4flash_attn_xmx");
    return true;
}

}  // namespace strata::kernels
