// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// XPUWay R3b: XeMaya's matrix-engine attention for the MTP draft layer (qsa_split_attn_batch), taken out of XeMaya's
// qsa_prompt_attn.cpp, which upstream removed: its PromptAttn kernel in the split form and the launch that merges the
// slots, nothing else of that file.  Same arguments and output as qsa_decode_attn_batch (not bitwise equal; the
// parity test qsa_split_attn_parity bounds the difference).  XEMAYA_MTP_ATTN=ref: the scalar kernel.
// src/kernels/xe/qsa_prompt_attn.cpp - the prompt attention entry point (qsa_prompt_attn.hpp) on Xe's matrix engines.
//
#include "strata/kernels/qsa_split_attn.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "device_target.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qsa_prompt_attn
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using sycl::half;

constexpr int HD = 256;           // head_dim
constexpr int G = 12;             // query heads per KV head (+ 4 zero rows: two 8-row tiles)
constexpr int R = 16;             // rows of q, p and the output
constexpr int NG = 4;             // 64-dim groups
constexpr int SGS = 16;           // sub-group size
constexpr int NSG = 2 * NG;       // sub-groups: a group's dims x a tile of 8 rows
constexpr int WG = NSG * SGS;     // work-items
constexpr int QS = HD + 8;        // row strides in halves (16-byte aligned rows)
constexpr int KR = HD + 8;
// [[maybe_unused]]: the device compiles for other GPUs leave out the kernel that uses these (device_target.hpp)
[[maybe_unused]] constexpr int TM = 8, TN = 16, TK = 16;
[[maybe_unused]] constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
// Lazy rescaling (as FlashAttention-3): a row's softmax reference moves only when a score exceeds it by more than
// 2^TAU, so p <= 2^TAU, and p' = p * vscale / (largest V scale so far) * 2^(14 - TAU) stays within FP16.  Most chunks
// then change no reference and leave the output unscaled.
[[maybe_unused]] constexpr float TAU = 8.0f;
[[maybe_unused]] constexpr float PSCALE = 16384.0f / 256.0f;   // 2^(14 - TAU)
// XeMaya, split_slots: the work-groups of PromptAttn a launch gives every 64 compute units.  Measured on the Arc Pro
// B70 alone (256 units; qsa_split_attn_parity --bench, 2026-11-11: one query, two KV heads, 26,800 cells, us a call
// by slots a KV head: 16: 522, 32: 537, 64: 167, 128: 195, 256: 250; 1,000 cells: 33, 46, 36, 59, 69; the scalar kernel
// 425 and 111): half as many work-groups as units.  It depends on how many of these 128-item groups the device runs
// at once; a wrong count costs time only, and XEMAYA_MTP_ATTN_SLOTS overrides it.
constexpr int SPLIT_GROUPS_PER_64CU = 32;

// a local accessor's element `off` (row-major) as the multi_ptr joint_matrix loads from and stores to
template<typename A>
inline auto at(const A& a, size_t off) {
    return a.template get_multi_ptr<sycl::access::decorated::no>() + off;
}

// how a pool holds K or V: FP16 values (scales 1), INT8 codes with an FP16 scale per 64 values, or Q4_0 blocks (codes
// 0-15 minus 8, exact in FP16, with a signed FP16 scale per 32 values; kv_q4.hpp)
enum KvFmt { kF16 = 0, kI8 = 1, kQ4 = 2 };

// SPLIT (XeMaya, qsa_split_attn_batch): a (query, KV head)'s selection is spread over n_slots work-groups, each walking
// its own run of cells and leaving its rows' reference, sum and unnormalized output in `scratch` for the merge.
// Without it every expression is the one this kernel had before.
template<int KF, int VF, int CH, bool SPLIT = false>   // K's and V's KvFmt
struct PromptAttn {
    static constexpr int KG = KF == kQ4 ? 2 * NG : NG;   // K's scale groups (q.k partials), V's
    static constexpr int VG = VF == kQ4 ? 2 * NG : NG;
    static constexpr int Q4ROW = (HD / QK4_0) * (int) sizeof(block_q4_0);   // bytes of a Q4_0 row (one head, one cell)
    // Q4_0 block `b` of a row into FP16 row `dst` (its 32 values) and its scale: element j is the low nibble of byte j
    // (j < 16), else the high nibble of byte j - 16, minus 8.  The block's 18 bytes are 2-byte aligned
    static float q4_block(const uint8_t* row, int b, half* dst) {
        // five 4-byte loads from the 4-byte boundary at or below the block (a row starts 16-byte aligned, a block 2)
        const int start = b * (int) sizeof(block_q4_0), delta = start & 3;
        const auto* w4 = reinterpret_cast<const uint32_t*>(row + (start - delta));
        uint32_t u[5];
        for (int i = 0; i < 5; ++i) u[i] = w4[i];
        sycl::vec<uint32_t, 4> cw;
        uint16_t dbits;
        if (delta == 0) {   // d in bytes 0-1, the codes from byte 2
            dbits = (uint16_t) (u[0] & 0xFFFF);
            for (int i = 0; i < 4; ++i) cw[i] = (u[i] >> 16) | (u[i + 1] << 16);
        } else {            // d in bytes 2-3, the codes from byte 4
            dbits = (uint16_t) (u[0] >> 16);
            for (int i = 0; i < 4; ++i) cw[i] = u[i + 1];
        }
        const sycl::vec<uint16_t, 8> v = cw.template as<sycl::vec<uint16_t, 8>>();
        // bytes 2i and 2i + 1 of the codes are the low and high bytes of v[i]: their nibbles in element order
        const sycl::vec<uint16_t, 8> lo = v & (uint16_t) 0x0F0F, hi = (v >> 4) & (uint16_t) 0x0F0F;
        const auto l8 = lo.template as<sycl::vec<int8_t, 16>>() - (int8_t) 8;
        const auto h8 = hi.template as<sycl::vec<int8_t, 16>>() - (int8_t) 8;
        auto* d = reinterpret_cast<sycl::vec<half, 16>*>(dst);
        d[0] = l8.template convert<half>();
        d[1] = h8.template convert<half>();
        return f32_from_f16(dbits);
    }

    // x as FP16 hi + lo: hi rounded, lo the rest.  hi goes back to FP32 through integer operations: written as
    // x - (float) half(x), the compiler took the round trip for exact and lo came out zero (the products kept
    // FP16's 11 bits)
    static void split(float x, half& hi, half& lo) {
        hi = half(x);
        lo = half(x - f32_from_f16(sycl::bit_cast<uint16_t>(hi)));
    }

    static constexpr int KV_HALVES = 2 * CH * KR;   // FP16 K and V rows; q (hi + lo) shares them at the start
    static_assert(KV_HALVES >= 2 * R * QS, "q's staging must fit in the K/V rows");
    const float* qv;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    sycl::local_accessor<half, 1> kvq;      // kh [CH][KR], vh [CH][KR]; at the start qh [R][QS], ql [R][QS]
    sycl::local_accessor<float, 2> ks, vs;  // [CH][KG], [CH][VG]
    sycl::local_accessor<long long, 1> rows;
    sycl::local_accessor<float, 3> part;    // [NG][R][CH]: q.k per 64-dim group; part[0] then holds p
    sycl::local_accessor<half, 3> pp;       // [2 VG][R][CH]: p' hi (2v) / lo (2v + 1) per V group
    sycl::local_accessor<float, 1> mrow, lsum, alpha;
    int n_slots = 1;            // SPLIT: the work-groups a (query, KV head) has
    float* scratch = nullptr;   // SPLIT, per query (stride): acc [slot][G][HD], m [slot][G], l [slot][G]
    int64_t stride = 0;

    void operator()(sycl::nd_item<2> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t qi = (int64_t) it.get_group(0);
        const int64_t kvh = SPLIT ? (int64_t) it.get_group(1) / n_slots : (int64_t) it.get_group(1);
        const int t = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int g = s / 2, mt = s % 2;   // this sub-group's dim group and row tile
        const int64_t n_head = n_kv * G;
        const float* qp = qv + qi * n_head * HD + kvh * G * HD;
        float* out = attn + qi * n_head * HD + kvh * G * HD;
        const int32_t* sel = ids + qi * cap;
        const int n = steps[qi * kStepCount + kStepWidth];
        const size_t KH = 0, VH = (size_t) CH * KR, QH = 0, QL = (size_t) R * QS;
        // the cells this work-group walks: all n, or its slot's run of them (whole chunks; the count is the step's, so
        // a recorded launch follows the context)
        int c_begin = 0, c_end = n;
        const int64_t sl = SPLIT ? (int64_t) it.get_group(1) : 0;   // kvh * n_slots + slot
        float* part_acc = nullptr;
        float* part_ml = nullptr;
        if constexpr (SPLIT) {
            const int64_t slots_all = n_kv * n_slots;
            const int span = ((n + n_slots - 1) / n_slots + CH - 1) / CH * CH;
            c_begin = (int) sycl::min<int64_t>(n, (sl % n_slots) * span);
            c_end = sycl::min(n, c_begin + span);
            part_acc = scratch + qi * stride;
            part_ml = part_acc + slots_all * G * HD;
            if (c_begin >= c_end) {   // uniform over the work-group: a slot past the context
                if (t < G) { part_ml[sl * G + t] = NEG_INF; part_ml[(slots_all + sl) * G + t] = 0.0f; }
                return;
            }
        }

        // q: 12 heads + 4 zero rows, times 2^(14 - e) for its largest |value| < 2^e, as FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += WG) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;   // qm < 2^qe
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < R * HD; i += WG) {
            const int r = i / HD, d = i % HD;
            half hi, lo;
            split(r < G ? qp[r * HD + d] * qup : 0.0f, hi, lo);
            kvq[QH + (size_t) r * QS + d] = hi;
            kvq[QL + (size_t) r * QS + d] = lo;
        }
        if (t < R) { mrow[t] = NEG_INF; lsum[t] = 0.0f; }
        sycl::group_barrier(grp);
        // this sub-group's q: its 8 rows x 4 steps of 16 of its 64 dims, hi and lo, kept in registers
        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> qa[4], qb[4];
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) mt * TM * QS + (size_t) g * 64 + (size_t) kk * TK;
            mx::joint_matrix_load(sg, qa[kk], at(kvq, QH + off), QS);
            mx::joint_matrix_load(sg, qb[kk], at(kvq, QL + off), QS);
        }
        // this sub-group's 8 output rows x its 64 dims, in units of `unit` (the largest V scale so far / PSCALE)
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc[4];
        // by index: a range-for of references over a 2-D joint_matrix array left elements unfilled (iq_kernels.cpp)
        for (int nt = 0; nt < 4; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);
        float unit = 0.0f;

        for (int c0 = c_begin; c0 < c_end; c0 += CH) {
            const int nh = sycl::min(CH, c_end - c0);
            if (t < CH) {
                long long r = -1;
                if (t < nh) {
                    const int cell = sel[c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    // page -1: a block the KV streaming could not make resident, masked below (upstream f3925cf)
                    if (page >= 0) r = (page * n_kv + kvh) * page_size + cell % page_size;
                }
                rows[t] = r;
            }
            sycl::group_barrier(grp);   // rows ready; the previous chunk (and q's staging) is done with kvq, part, pp
            // gather K and V as FP16, 8 values a piece
            for (int i = t; i < CH * (HD / 8); i += WG) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = rows[c];
                sycl::vec<half, 8> kx(half(0.0f)), vx(half(0.0f));
                if (r >= 0) {
                    const int64_t off = r * HD + (int64_t) pc * 8;
                    // int8 codes are exact in FP16; Xe converts them in one instruction (CUDA's mantissa trick, two
                    // values at a time, was 10% slower here)
                    if constexpr (KF == kI8)
                        kx = reinterpret_cast<const sycl::vec<int8_t, 8>*>(p.k_q + off)->template convert<half>();
                    else if constexpr (KF == kF16)
                        kx = *reinterpret_cast<const sycl::vec<half, 8>*>(p.k_pool + off);
                    if constexpr (VF == kI8)
                        vx = reinterpret_cast<const sycl::vec<int8_t, 8>*>(p.v_q + off)->template convert<half>();
                    else if constexpr (VF == kF16)
                        vx = *reinterpret_cast<const sycl::vec<half, 8>*>(p.v_pool + off);
                }
                if constexpr (KF != kQ4)
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kvq[KH + (size_t) c * KR + (size_t) pc * 8]) = kx;
                if constexpr (VF != kQ4)
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kvq[VH + (size_t) c * KR + (size_t) pc * 8]) = vx;
            }
            // Q4_0: one work-item a block (32 values and the scale): CH x 8 = 128 blocks, one each
            if constexpr (KF == kQ4 || VF == kQ4)
                for (int i = t; i < CH * (HD / QK4_0); i += WG) {
                    const int c = i / (HD / QK4_0), b = i % (HD / QK4_0);
                    const long long r = rows[c];
                    half* kd = &kvq[KH + (size_t) c * KR + (size_t) b * QK4_0];
                    half* vd = &kvq[VH + (size_t) c * KR + (size_t) b * QK4_0];
                    if constexpr (KF == kQ4) {
                        float a = 0.0f;
                        if (r >= 0) a = q4_block(p.k_q4 + r * Q4ROW, b, kd);
                        else for (int j = 0; j < QK4_0; ++j) kd[j] = half(0.0f);
                        ks[c][b] = a;
                    }
                    if constexpr (VF == kQ4) {
                        float a = 0.0f;
                        if (r >= 0) a = q4_block(p.v_q4 + r * Q4ROW, b, vd);
                        else for (int j = 0; j < QK4_0; ++j) vd[j] = half(0.0f);
                        vs[c][b] = a;
                    }
                }
            for (int i = t; i < CH * 2 * NG; i += WG) {
                const int c = i / (2 * NG), gg = i % (2 * NG);
                const long long r = rows[c];
                if (KF != kQ4 && gg < KG) {   // Q4_0's scales come with its blocks below
                    float a = 0.0f;
                    if (r >= 0) a = KF == kI8 ? f32_from_f16(p.k_scale[r * (HD / KV_Q8_GROUP) + gg]) : 1.0f;
                    ks[c][gg] = a;
                }
                if (VF != kQ4 && gg < VG) {
                    float b = 0.0f;
                    if (r >= 0) b = VF == kI8 ? f32_from_f16(p.v_scale[r * (HD / KV_Q8_GROUP) + gg]) : 1.0f;
                    vs[c][gg] = b;
                }
            }
            sycl::group_barrier(grp);

            // q.k of this sub-group's 8 rows and 64 dims: CH/16 cell tiles, 4 steps of 16 dims, hi and lo.  Q4_0's two
            // 32-dim halves get their own products, scaled in registers (lane = cell, as for the output below) and
            // added: one partial per 64 dims, so the local memory stays within four work-groups a core on the B70
            for (int nt = 0; nt < CH / TN; ++nt) {
                constexpr int KPG = KG / NG, KK = 4 / KPG;   // this sub-group's K groups, the 16-dim steps of each
                auto product = [&](auto& c, int kp) {
                    mx::joint_matrix_fill(sg, c, 0.0f);
                    for (int k2 = 0; k2 < KK; ++k2) {
                        const int kk = kp * KK + k2;
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                        const size_t off = KH + (size_t) nt * TN * KR + (size_t) g * 64 + (size_t) kk * TK;
                        mx::joint_matrix_load(sg, b, at(kvq, off), KR);
                        mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                        mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                    }
                };
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c0;
                product(c0, 0);
                if constexpr (KPG == 2) {
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c1;
                    product(c1, 1);
                    const size_t cell = (size_t) nt * TN + lane, k0 = (size_t) 2 * g;
                    const float s0 = ks[cell][k0], s1 = ks[cell][k0 + 1];
                    float hi[TM];
                    int i = 0;
                    mx::joint_matrix_apply(sg, c1, [&](float& x) { hi[i++] = x; });
                    i = 0;
                    mx::joint_matrix_apply(sg, c0, [&](float& x) { x = x * s0 + hi[i] * s1; ++i; });
                }
                mx::joint_matrix_store(sg, c0, at(part, (g * R + mt * TM) * CH + nt * TN), CH, mx::layout::row_major);
            }
            sycl::group_barrier(grp);

            // online softmax: row t/8, CH/8 cells each, 8 neighbouring lanes a row; the groups' partials in order
            {
                constexpr int PER = CH / 8;
                const int r = t / 8, sub = t % 8;
                float x[PER], mxv = NEG_INF;
                for (int j = 0; j < PER; ++j) {
                    const int c = sub * PER + j;
                    float sc;   // the groups' partials in order (Q4_0's already scaled)
                    if constexpr (KF == kQ4)
                        sc = ((part[0][r][c] + part[1][r][c]) + part[2][r][c]) + part[3][r][c];
                    else
                        sc = (((part[0][r][c] * ks[c][0] + part[1][r][c] * ks[c][1]) + part[2][r][c] * ks[c][2]) +
                              part[3][r][c] * ks[c][3]);
                    x[j] = c < nh && rows[c] >= 0 ? sc * qdown : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, o));
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                float sum = 0.0f;
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    part[0][r][sub * PER + j] = e;   // this work-item's own cells: read above, no one else's
                    sum += e;
                }
                for (int o = 1; o < 8; o <<= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);

            // p.v of this sub-group's 8 rows and 64 dims: p' = p * vscale / (largest |V scale| so far) * PSCALE, hi +
            // lo, one p' per V scale group (two of 32 dims for Q4_0, whose scales are signed)
            {
                constexpr int VPG = VG / NG;   // this sub-group's V groups
                float vmax = 0.0f;
                for (int c = lane; c < CH; c += SGS)
                    for (int vp = 0; vp < VPG; ++vp) vmax = sycl::fmax(vmax, sycl::fabs(vs[c][g * VPG + vp]));
                vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<float>());
                // the output so far into the new units when the largest V scale grows
                const float vdown = sycl::fmax(vmax * (1.0f / PSCALE), unit);
                const float ratio = vdown > unit && unit > 0.0f ? unit / vdown : 1.0f;
                unit = vdown;
                const float vup = vdown > 0.0f ? 1.0f / vdown : 0.0f;
                for (int vp = 0; vp < VPG; ++vp) {
                    const int vg = g * VPG + vp;
                    const float w = vs[lane][vg] * vup;   // CH == SGS: lane `lane` owns cell `lane` of the 8 rows
                    for (int k = 0; k < TM; ++k) {
                        const int r = mt * TM + k;
                        half hi, lo;
                        split(part[0][r][lane] * w, hi, lo);
                        pp[(size_t) 2 * vg][r][lane] = hi;
                        pp[(size_t) 2 * vg + 1][r][lane] = lo;
                    }
                }
                // An 8 x 16 accumulator gives each lane one column, its element i in row i (Xe's DPAS layout; the
                // parity test checks it): scaled by element order, as asking each element its coordinates (the
                // coordinate form of joint_matrix_apply) cost more than all the chunk's products.  Skipped when no
                // reference moved (the same for every lane of the sub-group)
                float f[TM];
                bool same = true;
                for (int i = 0; i < TM; ++i) {
                    f[i] = alpha[mt * TM + i] * ratio;
                    same = same && f[i] == 1.0f;
                }
                if (!same)
                    for (int nt = 0; nt < 4; ++nt) {
                        int i = 0;
                        mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                    }
                sycl::group_barrier(sg);
#pragma unroll
                for (int kc = 0; kc < CH / TK; ++kc)
#pragma unroll
                    for (int vp = 0; vp < VPG; ++vp) {
                        const int vg = g * VPG + vp;
                        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> ph, pl;
                        mx::joint_matrix_load(sg, ph, at(pp, (2 * vg * R + mt * TM) * CH + kc * TK), CH);
                        mx::joint_matrix_load(sg, pl, at(pp, ((2 * vg + 1) * R + mt * TM) * CH + kc * TK), CH);
#pragma unroll
                        for (int n2 = 0; n2 < 4 / VPG; ++n2) {   // the 16-dim output tiles of this V group
                            const int nt = vp * (4 / VPG) + n2;
                            mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::row_major> b;
                            const size_t off = VH + (size_t) kc * TK * KR + (size_t) g * 64 + (size_t) nt * TN;
                            mx::joint_matrix_load(sg, b, at(kvq, off), KR);
                            mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                            mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
                        }
                    }
            }
        }
        sycl::group_barrier(grp);
        if constexpr (SPLIT) {
            if (t < G) {
                const int64_t slots_all = n_kv * n_slots;
                part_ml[sl * G + t] = mrow[t];
                part_ml[(slots_all + sl) * G + t] = lsum[t];
            }
            for (int nt = 0; nt < 4; ++nt)
                ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                    const int r = mt * TM + (int) row;
                    if (r < G) part_acc[(sl * G + r) * HD + g * 64 + nt * TN + (int) col] = x * unit;
                });
            return;
        }
        for (int nt = 0; nt < 4; ++nt)
            ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                const int r = mt * TM + (int) row;
                if (r < G) {
                    const float l = lsum[r];
                    out[r * HD + g * 64 + nt * TN + (int) col] = l > 0.0f ? x * unit / l : 0.0f;
                }
            });
#endif
    }
    // the large register file, which holds q, the output and the chunk's tiles: the default one ran 30 ms against 21
    // (B70, int8, 2,048 queries over 32K cells).  The caller runs this kernel only where xmx_available(), which
    // requires the mode
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<SGS>};
    }
};

// the work-group's local memory, as `launch` allocates it
template<int KF, int VF, int CH>
constexpr size_t local_bytes() {
    using K = PromptAttn<KF, VF, CH>;
    return (size_t) K::KV_HALVES * 2 + (size_t) CH * (K::KG + K::VG) * 4 + (size_t) CH * 8 + (size_t) NG * R * CH * 4 +
           (size_t) 2 * K::VG * R * CH * 2 + (size_t) 3 * R * 4;
}

// 16 cells a chunk: 32 kept twice the local memory and ran at half the speed (B70, also with the large register file)
constexpr int CHUNK = 16;
static_assert(CHUNK == 16, "the p split gives each lane of a 16-wide sub-group one cell");

// XeMaya: qsa_split_attn_batch's two launches.  The slots' partials are relative to each slot's own reference (base 2,
// PromptAttn's lazy one), so the merge is the scalar kernel's with exp2.
sycl::event launch_split(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                         int64_t cap, int64_t n_kv, int64_t page_size, float* scratch, int64_t stride, int n_slots,
                         float* attn, int64_t n_q) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    q.submit([&](sycl::handler& h) {
        using K = PromptAttn<kI8, kI8, CHUNK, true>;
        K k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn,
            sycl::local_accessor<half, 1>(sycl::range<1>(K::KV_HALVES), h),
            sycl::local_accessor<float, 2>(sycl::range<2>(CHUNK, K::KG), h),
            sycl::local_accessor<float, 2>(sycl::range<2>(CHUNK, K::VG), h),
            sycl::local_accessor<long long, 1>(sycl::range<1>(CHUNK), h),
            sycl::local_accessor<float, 3>(sycl::range<3>(NG, R, CHUNK), h),
            sycl::local_accessor<half, 3>(sycl::range<3>((size_t) 2 * K::VG, R, CHUNK), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
            n_slots, scratch, stride};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_q, (size_t) (n_kv * n_slots * WG)}, {1, WG}), k);
    });
    const int64_t n_head = n_kv * G, slots_all = n_kv * n_slots;
    return q.parallel_for(sycl::nd_range<2>({(size_t) n_q, (size_t) (n_head * HD)}, {1, HD}), [=](sycl::nd_item<2> it) {
        const int64_t qi = (int64_t) it.get_group(0), h = (int64_t) it.get_group(1);
        const int64_t kvh = h / G, hl = h % G, d = (int64_t) it.get_local_id(1);
        const float* part_acc = scratch + qi * stride;
        const float* part_m = part_acc + slots_all * G * HD;
        const float* part_l = part_m + slots_all * G;
        float M = NEG_INF;
        for (int c = 0; c < n_slots; ++c) M = sycl::fmax(M, part_m[(kvh * n_slots + c) * G + hl]);
        float L = 0.0f, acc = 0.0f;
        for (int c = 0; c < n_slots; ++c) {
            const int64_t slot = kvh * n_slots + c;
            const float m = part_m[slot * G + hl];
            if (m == NEG_INF) continue;
            const float w = sycl::exp2(m - M);
            L = sycl::fma(part_l[slot * G + hl], w, L);
            acc = sycl::fma(part_acc[(slot * G + hl) * HD + d], w, acc);
        }
        attn[(qi * n_head + h) * HD + d] = L > 0.0f ? acc / L : 0.0f;
    });
}

// The work-groups a (query, KV head) is spread over: SPLIT_GROUPS_PER_64CU for every 64 of the device's compute units,
// shared by the queries and KV heads; more only add each slot's fixed start (q's staging) and partials to merge.
// XEMAYA_MTP_ATTN_SLOTS sets the count (the parity test's --bench).
// At least 256 cells a slot at the capacity, and no more slots than the scratch of the scalar kernel holds.
int split_slots(sycl::queue& q, int64_t cap, int64_t n_kv, int64_t n_q) {
    const int64_t most = (cap + 63) / 64;   // qsa_decode_attn_scratch_floats' chunks
    if (const char* e = std::getenv("XEMAYA_MTP_ATTN_SLOTS")) {
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 1) return (int) std::min<int64_t>(v, most);
    }
    const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
    const int64_t fit = std::max<int64_t>(1, cu * SPLIT_GROUPS_PER_64CU / 64 / std::max<int64_t>(1, n_kv * n_q));
    return (int) std::max<int64_t>(1, std::min({fit, most, (cap + 255) / 256}));
}

}  // namespace


bool qsa_split_attn_on() {
    static const bool on = [] {
        const char* v = std::getenv("XEMAYA_MTP_ATTN");
        return v == nullptr || std::strcmp(v, "ref") != 0;
    }();
    return on;
}

bool qsa_split_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (!qsa_split_attn_on()) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        !scratch || s.page_size <= 0)
        return false;
    // INT8 K and V on Intel's matrix engines only: every other pool, shape and device keeps the scalar kernel
    if (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale || pools.k_q4 || pools.v_q4) return false;
    if (!xmx_available(XmxType::f16)) return false;
    auto& queue = core::Runtime::get().stream(stream);
    if (queue.get_device().get_info<sycl::info::device::local_mem_size>() < local_bytes<kI8, kI8, CHUNK>()) return false;
    const int n_slots = split_slots(queue, cap, s.n_head_kv, n_q);
    const auto e = launch_split(queue, q, pools, ids, steps, cap, s.n_head_kv, s.page_size, scratch,
                                (int64_t) qsa_decode_attn_scratch_floats(cap, s), n_slots, attn, n_q);
    if (!stream) core::Runtime::get().wait(e, "qsa_split_attn_batch");
    return true;
}

}  // namespace strata::kernels
