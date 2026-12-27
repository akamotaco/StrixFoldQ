/* FITQ EP=2 routed MoE kernels for DeepSeek-V4.1 on AMD gfx1151 (wave32).
 * Ported from akamotaco/gufo_win (fitq_common/rocm/{trellis_gfx11,rotate_quant,moe_decode,moe_prefill}.cuh),
 * specialized for FITQ v1.0 t3 (Code=2, W=24, c_shift=-421/256), K_gu=5120 (rot_in=1024 shared),
 * K_down=2304 (rot_in=128 per-expert), rot_out=128, ActSwiGluClamp10 (swiglu_limit=10.0), and EP=2 local
 * expert compaction so both decode (HIP-graph capturable, zero host sync) and prefill (WMMA_I8) execute
 * exclusively on the local rank's expert slice [expert_lo, expert_lo + e_local).
 */
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

namespace {

using int32x4_t = tf_ds_i32x4_t;
using int32x8_t = tf_ds_i32x8_t;

/* ---- FITQ t3 (Code=2, W=24) wave32 tile loaders & decoders ----
 * - Prefill WMMA uses addrspace(1) coalesced 1x global_load_b64 (r < 12, 96 B/half-wave) + 4x ds_bpermute
 *   + 32-bit v_lshl_add_u32 DevSyavFast (0 flat_load, 0 v_mad_u64).
 * - Decode GEMV uses addrspace(1) direct 1x global_load_b64 + 1x global_load_b32 (0 ds_bpermute),
 *   branchless v_alignbit_b32, 32-bit v_lshl_add_u32 DevSyavFast, and uniform s_load_b128. */

struct TileWordsT3 {
    uint32_t w0;
    uint32_t w1;
};

struct ABCWordsT3 {
    uint32_t a;
    uint32_t b;
    uint32_t c;
};

__device__ __forceinline__ uint32_t ShflTile(uint32_t v, int src_r, int half_base) {
    return __shfl(v, half_base | src_r, 32);
}

__device__ __forceinline__ uint32_t DevSyavFast(uint32_t x, uint32_t k) {
    const uint32_t r1 = x * k;
    const uint32_t y = r1 & 0x87878787u;
    uint32_t tmp, out;
    asm("v_add_nc_u32 %0, %1, %2" : "=v"(tmp) : "v"(y), "v"(r1));
    asm("v_lshl_add_u32 %0, %1, 4, %2" : "=v"(out) : "v"(y), "v"(tmp));
    return out ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t AlignBit(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "v"(sh));
    return res;
}

/* Prefill coalesced loader: 12 lanes x global_load_b64 = 96 B/half-wave in 1 load instruction. */
__device__ __forceinline__ TileWordsT3 LoadTileT3(tf_ds_cgptr_t<uint32_t> w, int r) {
    if (r < 12) {
        const tf_ds_u32x2_t v = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(w)[r];
        return {v.x, v.y};
    }
    return {0u, 0u};
}

/* Prefill 4-shuffle decoder using DevSyavFast (0 v_mad_u64; 16 waves/SIMD). */
__device__ __forceinline__ void DecodeTileT3(const TileWordsT3& t, int r, int half_base, uint32_t q_out[4]) {
    const int k = r >> 2;
    const int p = r & 3;
    const int ie0 = (p <= 1) ? (3 * k) : ((p == 2) ? (3 * k + 1) : (3 * k + 2));
    const int ie1 = (p == 1) ? (3 * k + 1) : ((p == 2) ? (3 * k + 2) : 0);
    const int io0 = (p == 0) ? ((k == 0) ? 11 : (3 * k - 1)) : ((p == 1) ? (3 * k) : (3 * k + 1));
    const int io1 = (p == 0) ? (3 * k) : ((p == 3) ? (3 * k + 2) : 0);
    const uint32_t e0 = ShflTile(t.w0, ie0, half_base);
    const uint32_t e1 = ShflTile(t.w0, ie1, half_base);
    const uint32_t o0 = ShflTile(t.w1, io0, half_base);
    const uint32_t o1 = ShflTile(t.w1, io1, half_base);
    const bool a_is_odd = (p == 0) || (p == 3);
    const uint32_t a = a_is_odd ? o0 : e0;
    const uint32_t b = a_is_odd ? e0 : o0;
    const uint32_t c = a_is_odd ? o1 : e1;
    const bool odd = (r & 1) != 0;
    uint32_t xs[4];
    if (!odd) {
        xs[0] = (a << 12) | (b >> 20);
        xs[1] = (a << 24) | (b >> 8);
        xs[2] = (b << 4) | (c >> 28);
        xs[3] = (b << 16) | (c >> 16);
    } else {
        xs[0] = (a << 28) | (b >> 4);
        xs[1] = (b << 8) | (c >> 24);
        xs[2] = (b << 20) | (c >> 12);
        xs[3] = c;
    }
    q_out[0] = DevSyavFast(xs[0], 0x229C08B7u);
    q_out[1] = DevSyavFast(xs[1], 0x1721C301u);
    q_out[2] = DevSyavFast(xs[2], 0x1CBE79B1u);
    q_out[3] = DevSyavFast(xs[3], 0xEF93FDEDu);
}

/* Decode direct L1 loader: 1x aligned global_load_b64 + 1x global_load_b32, zero ds_bpermute. */
__device__ __forceinline__ ABCWordsT3 LoadTileT3DirectB64(tf_ds_cgptr_t<uint32_t> w, int r) {
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const int p = r & 3;
    const bool pair_ab = (p == 1 || p == 2);
    const int ia = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
    const int ib = odd ? (3 * g + 1) : (3 * g);
    const int ic = odd ? (3 * g + 2) : (3 * g + 1);
    const int pair_idx = (pair_ab ? ia : ib) >> 1;
    const int single_idx = pair_ab ? ic : ia;
    const tf_ds_u32x2_t pr = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(w)[pair_idx];
    const uint32_t sg = w[single_idx];
    return {pair_ab ? pr.x : sg, pair_ab ? pr.y : pr.x, pair_ab ? sg : pr.y};
}

__device__ __forceinline__ void DecodeTileT3ABC(const ABCWordsT3& w, int r, uint32_t q_out[4]) {
    const bool odd = (r & 1) != 0;
    const uint32_t x0 = AlignBit(w.a, w.b, odd ? 4u : 20u);
    const uint32_t x1 = AlignBit(odd ? w.b : w.a, odd ? w.c : w.b, odd ? 24u : 8u);
    const uint32_t x2 = AlignBit(w.b, w.c, odd ? 12u : 28u);
    const uint32_t x3 = AlignBit(w.b, w.c, odd ? 0u : 16u);
    q_out[0] = DevSyavFast(x0, 0x229C08B7u);
    q_out[1] = DevSyavFast(x1, 0x1721C301u);
    q_out[2] = DevSyavFast(x2, 0x1CBE79B1u);
    q_out[3] = DevSyavFast(x3, 0xEF93FDEDu);
}

/* Decode 2x-pipelined grouped accumulator:
 * - true addrspace(1) global_load_b64 + global_load_b32 (2 tiles in flight, 0 ds_bpermute)
 * - wave-uniform s_load_b128 for act_i8 (zero LDS activation staging, zero pre-loop barrier)
 * - compile-time specialized MConst in 1..8 (MaxGroup=8; requires (nt_k / KSplit) % 2 == 0). */
template <int KSplit, int MConst, int MaxGroup, bool ContiguousRows>
__device__ __forceinline__ void AccumulateRowDirectT3(
    tf_ds_cgptr_t<uint32_t> e_streams, tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    const int32_t r_tok[MaxGroup], uint32_t start_pos, uint32_t ti,
    int r, uint32_t nt_k, uint32_t ks_uni, uint32_t s_start_uni, int32_t acc[MaxGroup]) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
    constexpr uint64_t kW = 24ULL;
    tf_ds_cgptr_t<uint32_t> row_base = e_streams + static_cast<uint64_t>(ti) * nt_k * kW;
    const uint32_t n_steps = nt_k / static_cast<uint32_t>(KSplit);

    auto dot_one = [&](const ABCWordsT3& wv, uint32_t tj_uni) {
        uint32_t q[4];
        DecodeTileT3ABC(wv, r, q);
        constexpr int kChunk = (MConst <= 4) ? MConst : ((MConst <= 6) ? 2 : 1);
#pragma unroll
        for (int b = 0; b < MConst; b += kChunk) {
            tf_ds_u32x4_t av[kChunk];
#pragma unroll
            for (int j = 0; j < kChunk; ++j) {
                if (b + j < MConst) {
                    const uint32_t row_off = ContiguousRows
                        ? ((start_pos + static_cast<uint32_t>(b + j)) * nt_k)
                        : static_cast<uint32_t>(r_tok[b + j]);
                    av[j] = act_v4[row_off + tj_uni];
                }
            }
#pragma unroll
            for (int j = 0; j < kChunk; ++j)
                if (b + j < MConst) acc[b + j] = tf_ds_sdot4(q[0], av[j].x, acc[b + j]);
#pragma unroll
            for (int j = 0; j < kChunk; ++j)
                if (b + j < MConst) acc[b + j] = tf_ds_sdot4(q[1], av[j].y, acc[b + j]);
#pragma unroll
            for (int j = 0; j < kChunk; ++j)
                if (b + j < MConst) acc[b + j] = tf_ds_sdot4(q[2], av[j].z, acc[b + j]);
#pragma unroll
            for (int j = 0; j < kChunk; ++j)
                if (b + j < MConst) acc[b + j] = tf_ds_sdot4(q[3], av[j].w, acc[b + j]);
            if constexpr (MConst > 4) __builtin_amdgcn_sched_barrier(0);
        }
    };

    uint32_t si = s_start_uni;
    uint32_t tj0 = ks_uni + si * static_cast<uint32_t>(KSplit);
    ABCWordsT3 c0 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tj0) * kW, r);
    ABCWordsT3 c1 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tj0 + static_cast<uint32_t>(KSplit)) * kW, r);
#pragma clang loop unroll(disable)
    for (uint32_t s = 0; s < n_steps; s += 2u) {
        const bool has_next = (s + 2u < n_steps);
        uint32_t si_next = si + 2u;
        if (si_next >= n_steps) si_next -= n_steps;
        const uint32_t tn0 = ks_uni + si_next * static_cast<uint32_t>(KSplit);
        ABCWordsT3 n0;
        if (has_next) n0 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tn0) * kW, r);
        dot_one(c0, tj0);
        ABCWordsT3 n1;
        if (has_next) n1 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tn0 + static_cast<uint32_t>(KSplit)) * kW, r);
        dot_one(c1, tj0 + static_cast<uint32_t>(KSplit));
        c0 = n0;
        c1 = n1;
        si = si_next;
        tj0 = tn0;
    }
}

constexpr uint32_t kPrefillTileRows = 64u;
constexpr uint32_t kPrefillBkTiles = 16u;

__device__ __forceinline__ void WmmaChunkT3(
    tf_ds_cgptr_t<uint32_t> expert_streams,
    const int32x4_t (&s_b)[kPrefillBkTiles][4][16], uint32_t ti,
    int sub_lane, int half_id, int half_base, uint32_t nt_k,
    uint32_t tj0, uint32_t n_tj, int live_tok_tiles, int32x8_t acc[4]) {
    constexpr uint64_t kW = 24ULL;
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k + tj0;
    const uint32_t my_off = static_cast<uint32_t>(half_id);
    const bool has_t3 = (live_tok_tiles >= 4);
    TileWordsT3 c0 = LoadTileT3(expert_streams + (row_base + my_off) * kW, sub_lane);
    TileWordsT3 c1 = (n_tj > 2u) ? LoadTileT3(expert_streams + (row_base + 2u + my_off) * kW, sub_lane) : c0;
    auto step_fb = [&](const TileWordsT3& tw, uint32_t d) {
        uint32_t qm[4], qo[4];
        DecodeTileT3(tw, sub_lane, half_base, qm);
#pragma unroll
        for (int k = 0; k < 4; ++k) qo[k] = tf_ds_xor_lane16_u32(qm[k]);
        int32x4_t a0, a1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
            a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
        }
        const uint32_t sl0 = static_cast<uint32_t>(sub_lane) ^ (d & 7u);
        const uint32_t sl1 = static_cast<uint32_t>(sub_lane) ^ ((d + 1u) & 7u);
        int32x4_t b0_cur = s_b[d][0][sl0];
        int32x4_t b1_cur = s_b[d + 1u][0][sl1];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int32x4_t b0_nxt, b1_nxt;
            if (j < 2 || has_t3) {
                b0_nxt = s_b[d][j + 1][sl0];
                b1_nxt = s_b[d + 1u][j + 1][sl1];
            }
            __builtin_amdgcn_sched_barrier(0);
            acc[j] = tf_ds_wmma_i8(a0, b0_cur, acc[j]);
            acc[j] = tf_ds_wmma_i8(a1, b1_cur, acc[j]);
            __builtin_amdgcn_sched_barrier(0);
            b0_cur = b0_nxt;
            b1_cur = b1_nxt;
        }
        if (has_t3) {
            __builtin_amdgcn_sched_barrier(0);
            acc[3] = tf_ds_wmma_i8(a0, b0_cur, acc[3]);
            acc[3] = tf_ds_wmma_i8(a1, b1_cur, acc[3]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };
#pragma clang loop unroll(disable)
    for (uint32_t dt = 0; dt < n_tj; dt += 4u) {
        const bool has_next0 = (dt + 4u < n_tj);
        const bool has_cur1  = (dt + 2u < n_tj);
        const bool has_next1 = (dt + 6u < n_tj);
        TileWordsT3 n0 = has_next0 ? LoadTileT3(expert_streams + (row_base + dt + 4u + my_off) * kW, sub_lane) : c0;
        step_fb(c0, dt);
        TileWordsT3 n1 = has_next1 ? LoadTileT3(expert_streams + (row_base + dt + 6u + my_off) * kW, sub_lane) : c1;
        if (has_cur1) step_fb(c1, dt + 2u);
        c0 = n0;
        c1 = n1;
        __builtin_amdgcn_sched_barrier(0);
    }
}

static __device__ __forceinline__ void UnrotateOut128Reg(
    const float* __restrict__ y, tf_ds_cgptr_t<uint32_t> out_signs,
    uint32_t row_base, int lane, float v[4], int swz = 0) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const float4 fv = reinterpret_cast<const float4*>(y)[lane ^ swz];
    v[0] = fv.x;
    v[1] = fv.y;
    v[2] = fv.z;
    v[3] = fv.w;
    tf_ds_wht128(v);
    const uint32_t idx0 = row_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw = out_signs[idx0 >> 5];
    const uint32_t sb = idx0 & 31u;
    v[0] *= ((sw >> (sb + 0u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[1] *= ((sw >> (sb + 1u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[2] *= ((sw >> (sb + 2u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[3] *= ((sw >> (sb + 3u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
}

/* 2x-pipelined WideBK WMMA helper for live_tok_tiles == 1 (BK=64/48/24) and == 2 (BK=32/24).
 * Requires n_tj % 4 == 0; zero spills at 16 waves/SIMD because only LT (1 or 2) accumulators are live. */
template <int LT>
__device__ __forceinline__ void WmmaWidePipe2T3(
    tf_ds_cgptr_t<uint32_t> expert_streams, const int32x4_t* __restrict__ s_b_flat, uint32_t ti,
    int sub_lane, int half_id, int half_base, uint32_t nt_k, uint32_t tj0, uint32_t n_tj,
    int32x8_t acc[LT]) {
    constexpr uint64_t kW = 24ULL;
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k + tj0;
    const uint32_t my_off = static_cast<uint32_t>(half_id);
    TileWordsT3 c0 = LoadTileT3(expert_streams + (row_base + my_off) * kW, sub_lane);
    TileWordsT3 c1 = LoadTileT3(expert_streams + (row_base + 2u + my_off) * kW, sub_lane);
    auto step_one = [&](const TileWordsT3& tw, uint32_t d) {
        uint32_t qm[4], qo[4];
        DecodeTileT3(tw, sub_lane, half_base, qm);
#pragma unroll
        for (int k = 0; k < 4; ++k) qo[k] = tf_ds_xor_lane16_u32(qm[k]);
        int32x4_t a0, a1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
            a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
        }
        const uint32_t sl0 = static_cast<uint32_t>(sub_lane) ^ (d & 7u);
        const uint32_t sl1 = static_cast<uint32_t>(sub_lane) ^ ((d + 1u) & 7u);
#pragma unroll
        for (int j = 0; j < LT; ++j) {
            acc[j] = tf_ds_wmma_i8(a0, s_b_flat[(d * static_cast<uint32_t>(LT) + static_cast<uint32_t>(j)) * 16u + sl0], acc[j]);
            acc[j] = tf_ds_wmma_i8(a1, s_b_flat[((d + 1u) * static_cast<uint32_t>(LT) + static_cast<uint32_t>(j)) * 16u + sl1], acc[j]);
        }
    };
#pragma clang loop unroll(disable)
    for (uint32_t dt = 0; dt < n_tj; dt += 4u) {
        const bool has_next = (dt + 4u < n_tj);
        TileWordsT3 n0 = has_next ? LoadTileT3(expert_streams + (row_base + dt + 4u + my_off) * kW, sub_lane) : c0;
        step_one(c0, dt);
        TileWordsT3 n1 = has_next ? LoadTileT3(expert_streams + (row_base + dt + 6u + my_off) * kW, sub_lane) : c1;
        step_one(c1, dt + 2u);
        c0 = n0;
        c1 = n1;
        __builtin_amdgcn_sched_barrier(0);
    }
}

static __device__ __forceinline__ tf_ds_u32x2_t PackBf16x4(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v0)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v1)) << 16);
    const uint32_t hi = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v2)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v3)) << 16);
    return tf_ds_u32x2_t{lo, hi};
}

/* Unified zero-spill Adaptive-WideBK + K-Stagger + 1-barrier wave-fused epilogue prefill body.
 * - LT==1 (m_rows <= 16): BK=64 (GU, 5 chunks) / BK=48 (DN EP2, 3 chunks) / BK=24 (DN TP2) + 2x weight pipeline
 * - LT==2 (m_rows <= 32): BK=32 (GU, 10 chunks) / BK=24 (DN, 6/3 chunks) + 2x weight pipeline
 * - LT==3..4 (m_rows <= 64): BK=16 fallback (0 spills, 16 waves/SIMD)
 * - Epilogue: 16 rows/stage in exact 16 KiB sh.epi union, each of 16 waves unrotates in registers + direct store.
 * - Bf16Out=true (IsDown): writes BF16 down_out (8 B/lane instead of 16 B/lane, -125.8 MiB VRAM & -35% combine BW). */
template <bool IsDown, bool Bf16Out = false>
static __device__ __forceinline__ void FitqPrefillT3Body(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int half_blk = wave >> 3;
    const int r_wave = wave & 7;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * kPrefillTileRows);
    const int m_rows = min(static_cast<int>(kPrefillTileRows), max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = IsDown ? (a.inter >> 4) : (a.d >> 4);
    const uint64_t expert_stride_words = static_cast<uint64_t>((IsDown ? a.d : full_n) >> 4) * nt_k * 24ULL;

    __shared__ union {
        int32x4_t b16[kPrefillBkTiles][4][16];
        int32x4_t flat[1152];
        float epi[2][16][128];
    } sh;
    __shared__ int32_t s_tok[64];
    __shared__ float s_sc[64];
    __shared__ float s_ct[64];
    __shared__ float s_sr[256];

    if (tid < 64) {
        if (tid < m_rows) {
            const int32_t idx_r = IsDown ? (row0 + tid) : tf_ds_gconst<int32_t>(a.rows_token)[row0 + tid];
            s_tok[tid] = idx_r;
            s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[idx_r] * (IsDown ? a.unit_down : a.unit_gu);
            s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[idx_r]);
        } else {
            s_tok[tid] = -1;
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
    }
    if constexpr (!IsDown) {
        if (tid < 128) {
            tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
            const uint32_t rg = blk * 128u + static_cast<uint32_t>(tid);
            s_sr[tid] = __half2float(__ushort_as_half(sr_e[rg]));
            s_sr[128 + tid] = __half2float(__ushort_as_half(sr_e[half_n + rg]));
        }
    } else {
        if (tid < 256) {
            tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
            s_sr[tid] = __half2float(__ushort_as_half(sr_e[blk * 256u + static_cast<uint32_t>(tid)]));
        }
    }
    __syncthreads();

    const int live_tok_tiles = (m_rows + 15) >> 4;
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(IsDown ? a.down_streams : a.gu_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    const uint32_t ti = IsDown
        ? (blk * 16u + static_cast<uint32_t>(wave))
        : ((half_blk ? (half_n >> 4) : 0u) + blk * 8u + static_cast<uint32_t>(r_wave));
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    const float* sr_half = s_sr + half_blk * 128;

    auto emit_tile = [&](int j, const int32x8_t& acc_j) {
        const int base_m = j * 16;
        const int n_grp = min(16, m_rows - base_m);
        if (sub_lane < n_grp) {
            const float sc = s_sc[base_m + sub_lane];
            const float ct = s_ct[base_m + sub_lane];
            const int sw_epi = (sub_lane & 7) << 2;
            float* dst = sh.epi[half_blk][sub_lane];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int rl = r_wave * 16 + 2 * l + half_id;
                dst[rl ^ sw_epi] = (static_cast<float>(acc_j[l]) - ct) * sc * sr_half[rl];
            }
        }
        __syncthreads();
        if (wave < n_grp) {
            const int sw_w = wave & 7;
            const bool use_nt = (a.rows > 256u);
            if constexpr (!IsDown) {
                tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                               static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
                tf_ds_gptr_t<float> mid = tf_ds_gmut<float>(a.mid);
                float vg[4], vu[4];
                UnrotateOut128Reg(sh.epi[0][wave], os_e, blk * 128u, lane, vg, sw_w);
                UnrotateOut128Reg(sh.epi[1][wave], os_e, half_n + blk * 128u, lane, vu, sw_w);
                const uint64_t out_base = static_cast<uint64_t>(row0 + base_m + wave) * half_n + blk * 128u;
                const tf_ds_f32x4_t out_v = tf_ds_f32x4_t{
                    tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
                tf_ds_gptr_t<tf_ds_f32x4_t> dst4 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(mid + out_base) + lane;
                if (use_nt) __builtin_nontemporal_store(out_v, dst4);
                else *dst4 = out_v;
            } else {
                tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                               static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
                const uint64_t out_base = static_cast<uint64_t>(row0 + base_m + wave) * a.d + blk * 256u;
                float v0[4], v1[4];
                UnrotateOut128Reg(sh.epi[0][wave], os_e, blk * 256u, lane, v0, sw_w);
                UnrotateOut128Reg(sh.epi[1][wave], os_e, blk * 256u + 128u, lane, v1, sw_w);
                if constexpr (Bf16Out) {
                    tf_ds_gptr_t<uint16_t> down_out = tf_ds_gmut<uint16_t>(a.down_out);
                    const tf_ds_u32x2_t p0 = PackBf16x4(v0[0], v0[1], v0[2], v0[3]);
                    const tf_ds_u32x2_t p1 = PackBf16x4(v1[0], v1[1], v1[2], v1[3]);
                    tf_ds_gptr_t<tf_ds_u32x2_t> d0 = reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(down_out + out_base) + lane;
                    tf_ds_gptr_t<tf_ds_u32x2_t> d1 = reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(down_out + out_base + 128u) + lane;
                    if (use_nt) {
                        __builtin_nontemporal_store(p0, d0);
                        __builtin_nontemporal_store(p1, d1);
                    } else {
                        *d0 = p0;
                        *d1 = p1;
                    }
                } else {
                    tf_ds_gptr_t<float> down_out = tf_ds_gmut<float>(a.down_out);
                    const tf_ds_f32x4_t f0 = tf_ds_f32x4_t{v0[0], v0[1], v0[2], v0[3]};
                    const tf_ds_f32x4_t f1 = tf_ds_f32x4_t{v1[0], v1[1], v1[2], v1[3]};
                    tf_ds_gptr_t<tf_ds_f32x4_t> d0 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(down_out + out_base) + lane;
                    tf_ds_gptr_t<tf_ds_f32x4_t> d1 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(down_out + out_base + 128u) + lane;
                    if (use_nt) {
                        __builtin_nontemporal_store(f0, d0);
                        __builtin_nontemporal_store(f1, d1);
                    } else {
                        *d0 = f0;
                        *d1 = f1;
                    }
                }
            }
        }
    };

    const uint32_t bk1 = ((nt_k & 63u) == 0u) ? 64u :
                         (((nt_k % 48u) == 0u) ? 48u :
                         (((nt_k % 36u) == 0u) ? 36u :
                         (((nt_k % 24u) == 0u) ? 24u : 0u)));
    if (live_tok_tiles == 1 && bk1 != 0u) {
        const uint32_t n_chunks = nt_k / bk1;
        const uint32_t c0 = (blk * 3u + blockIdx.y) % n_chunks;
        int32x8_t acc1[1] = {{0, 0, 0, 0, 0, 0, 0, 0}};
        const uint32_t total_ld = bk1 * 16u;
        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            uint32_t ci = c0 + cs;
            if (ci >= n_chunks) ci -= n_chunks;
            const uint32_t tj0 = ci * bk1;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_ld; idx += 512u) {
                const uint32_t m = (!IsDown) ? (idx >> 6) : ((bk1 == 36u) ? (idx / 36u) : (idx / bk1));
                const uint32_t dt = (!IsDown) ? (idx & 63u) : (idx - m * bk1);
                sh.flat[dt * 16u + (m ^ (dt & 7u))] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
            __syncthreads();
            WmmaWidePipe2T3<1>(e_streams, sh.flat, ti, sub_lane, half_id, half_base, nt_k, tj0, bk1, acc1);
            __syncthreads();
        }
        emit_tile(0, acc1[0]);
        return;
    }

    const uint32_t bk2 = ((nt_k % 36u) == 0u) ? 36u : (((nt_k & 31u) == 0u) ? 32u : (((nt_k % 24u) == 0u) ? 24u : 0u));
    if (live_tok_tiles == 2 && bk2 != 0u) {
        const uint32_t n_chunks = nt_k / bk2;
        const uint32_t c0 = (blk * 3u + blockIdx.y) % n_chunks;
        int32x8_t acc2[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
        const uint32_t total_ld = bk2 * 32u;
        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            uint32_t ci = c0 + cs;
            if (ci >= n_chunks) ci -= n_chunks;
            const uint32_t tj0 = ci * bk2;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_ld; idx += 512u) {
                const uint32_t m = (!IsDown) ? (idx >> 5) : ((bk2 == 36u) ? (idx / 36u) : ((bk2 == 24u) ? (idx / 24u) : (idx / bk2)));
                const uint32_t dt = (!IsDown) ? (idx & 31u) : (idx - m * bk2);
                sh.flat[(dt * 2u + (m >> 4)) * 16u + ((m & 15u) ^ (dt & 7u))] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
            __syncthreads();
            WmmaWidePipe2T3<2>(e_streams, sh.flat, ti, sub_lane, half_id, half_base, nt_k, tj0, bk2, acc2);
            __syncthreads();
        }
        emit_tile(0, acc2[0]);
        __syncthreads();
        emit_tile(1, acc2[1]);
        return;
    }

    const uint32_t bk3 = ((nt_k % 24u) == 0u) ? 24u : (((nt_k % 20u) == 0u) ? 20u : 0u);
    if (live_tok_tiles == 3 && bk3 != 0u) {
        const uint32_t n_chunks = nt_k / bk3;
        const uint32_t c0 = (blk * 3u + blockIdx.y) % n_chunks;
        int32x8_t acc3[3] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
        const uint32_t total_ld = bk3 * 48u;
        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            uint32_t ci = c0 + cs;
            if (ci >= n_chunks) ci -= n_chunks;
            const uint32_t tj0 = ci * bk3;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_ld; idx += 512u) {
                const uint32_t m = (bk3 == 24u) ? (idx / 24u) : (idx / 20u);
                const uint32_t dt = idx - m * bk3;
                sh.flat[(dt * 3u + (m >> 4)) * 16u + ((m & 15u) ^ (dt & 7u))] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
            __syncthreads();
            WmmaWidePipe2T3<3>(e_streams, sh.flat, ti, sub_lane, half_id, half_base, nt_k, tj0, bk3, acc3);
            __syncthreads();
        }
        emit_tile(0, acc3[0]);
        __syncthreads();
        emit_tile(1, acc3[1]);
        __syncthreads();
        emit_tile(2, acc3[2]);
        return;
    }

    int32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t live_m_padded = static_cast<uint32_t>(live_tok_tiles) * 16u;
    const uint32_t n_chunks_fb = (nt_k + kPrefillBkTiles - 1u) / kPrefillBkTiles;
    const uint32_t c0_fb = (n_chunks_fb > 1u) ? ((blk * 3u + blockIdx.y) % n_chunks_fb) : 0u;
    for (uint32_t cs = 0; cs < n_chunks_fb; ++cs) {
        uint32_t ci = c0_fb + cs;
        if (ci >= n_chunks_fb) ci -= n_chunks_fb;
        const uint32_t tj0 = ci * kPrefillBkTiles;
        const uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
        {
            const uint32_t m = static_cast<uint32_t>(tid) >> 4;
            const uint32_t dt = static_cast<uint32_t>(tid) & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b16[dt][m >> 4][(m & 15u) ^ (dt & 7u)] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        if (live_m_padded > 32u) {
            const uint32_t idx = 512u + static_cast<uint32_t>(tid);
            const uint32_t m = idx >> 4;
            const uint32_t dt = idx & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b16[dt][m >> 4][(m & 15u) ^ (dt & 7u)] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();
        WmmaChunkT3(e_streams, sh.b16, ti, sub_lane, half_id, half_base, nt_k, tj0, n_tj, live_tok_tiles, acc);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
        emit_tile(j, acc[j]);
        if (j + 1 < live_tok_tiles) __syncthreads();
    }
}

template <int SharedMode = 0>
static __device__ __forceinline__ void FitqRotQuantInBlock(
    tf_ds_fitq_moe_args a, uint32_t row, float s_x[5120], float s_max[20], int32_t s_sum[20],
    const uint32_t* __restrict__ sh_sign_in = nullptr,
    int8_t* __restrict__ sh_act_i8 = nullptr,
    float* __restrict__ sh_act_scale = nullptr,
    int32_t* __restrict__ sh_act_sum = nullptr) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk5 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(a.x) + static_cast<uint64_t>(row) * a.ldx;
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.gu_sign_in);

    const uint32_t b1024 = static_cast<uint32_t>(blk5) * 1024u;
    float sv_reg[2][4];
    float sh_lmax = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        const uint32_t sw = sig[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        if constexpr (SharedMode == 2) {
            // Single-read register-only per-row WHT128 A8 for FITQ 2.0 shared_experts (0 s_x roundtrip!).
            constexpr float kInvSqrt128 = 0.08838834764831844f;
            const uint32_t ssw = sh_sign_in[col0 >> 5];
            sv_reg[it][0] = ((ssw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
            sv_reg[it][1] = ((ssw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
            sv_reg[it][2] = ((ssw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
            sv_reg[it][3] = ((ssw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
            tf_ds_wht128(sv_reg[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sv_reg[it][i] *= kInvSqrt128;
                sh_lmax = fmaxf(sh_lmax, fabsf(sv_reg[it][i]));
            }
        } else if constexpr (SharedMode == 1) {
            constexpr float kInvSqrt128 = 0.08838834764831844f;
            const uint32_t b128 = static_cast<uint32_t>(blk5) * 8u + s;
            const uint32_t ssw = sh_sign_in[col0 >> 5];
            float sv[4] = {
                ((ssw >> (sb + 0u)) & 1u) ? -v[0] : v[0],
                ((ssw >> (sb + 1u)) & 1u) ? -v[1] : v[1],
                ((ssw >> (sb + 2u)) & 1u) ? -v[2] : v[2],
                ((ssw >> (sb + 3u)) & 1u) ? -v[3] : v[3]};
            tf_ds_wht128(sv);
            float lmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sv[i] *= kInvSqrt128;
                lmax = fmaxf(lmax, fabsf(sv[i]));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
            const float amax_s = fmaxf(lmax, 1e-8f);
            const float inv_ss = 127.0f / amax_s;
            uint32_t packed = 0u;
            int32_t lsum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = max(-127, min(127, __float2int_rn(sv[i] * inv_ss)));
                lsum += q;
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * i);
            }
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sh_act_i8 + static_cast<uint64_t>(row) * 5120ULL);
            dst_u32[b128 * 32u + static_cast<uint32_t>(lane)] = packed;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
            if (lane == 0) {
                sh_act_scale[static_cast<uint64_t>(row) * 40ULL + b128] = amax_s / 127.0f;
                sh_act_sum[static_cast<uint64_t>(row) * 40ULL + b128] = lsum;
            }
        }
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if constexpr (SharedMode == 2) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sh_lmax = fmaxf(sh_lmax, __shfl_xor(sh_lmax, off, 32));
        if (lane == 0) s_max[wave] = sh_lmax;
    }
    __syncthreads();
    if constexpr (SharedMode == 2) {
        if (wave == 0) {
            float wm = (lane < 20) ? s_max[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
            if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
        }
        __syncthreads();
        const float amax_s = s_max[0];
        const float inv_ss = 127.0f / amax_s;
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(sh_act_i8 + static_cast<uint64_t>(row) * 5120ULL);
        int32_t sh_lsum = 0;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
            const uint32_t b128 = static_cast<uint32_t>(blk5) * 8u + s;
            const int q0 = max(-127, min(127, __float2int_rn(sv_reg[it][0] * inv_ss)));
            const int q1 = max(-127, min(127, __float2int_rn(sv_reg[it][1] * inv_ss)));
            const int q2 = max(-127, min(127, __float2int_rn(sv_reg[it][2] * inv_ss)));
            const int q3 = max(-127, min(127, __float2int_rn(sv_reg[it][3] * inv_ss)));
            sh_lsum += q0 + q1 + q2 + q3;
            dst_u32[b128 * 32u + static_cast<uint32_t>(lane)] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sh_lsum += __shfl_xor(sh_lsum, off, 32);
        if (lane == 0) s_sum[wave] = sh_lsum;
        __syncthreads();
        if (wave == 0) {
            int32_t ws = (lane < 20) ? s_sum[lane] : 0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
            if (lane == 0) {
                sh_act_scale[row] = amax_s / 127.0f;
                sh_act_sum[row] = ws;
            }
        }
        __syncthreads();
    }

    const uint32_t base = b1024 + static_cast<uint32_t>(ltid);
    float o[8];
    tf_ds_wht1024_stage2(s_x, base, o);

    float local_max = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(o[k]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 20) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    tf_ds_gptr_t<int8_t> dst = tf_ds_gmut<int8_t>(a.act_i8) + static_cast<uint64_t>(row) * 5120ULL + base;
    int32_t local_sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = max(-127, min(127, __float2int_rn(o[k] * inv_s)));
        dst[static_cast<uint32_t>(k) * 128u] = static_cast<int8_t>(q);
        local_sum += q;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 20) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            tf_ds_gmut<float>(a.act_scale)[row] = amax / 127.0f;
            tf_ds_gmut<int32_t>(a.act_sum)[row] = ws;
        }
    }
}

template <bool Prefill, bool Guard512>
static __device__ __forceinline__ void FitqRouteBlock(
    tf_ds_fitq_moe_args a, uint32_t s_cnt[512], uint32_t s_off[512],
    uint32_t s_wave_c[16], uint32_t s_wave_g[16]) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool active = !Guard512 || (tid < 512);
    const uint32_t total_slots = a.rows * a.top_k;
    tf_ds_cgptr_t<int32_t> pick = tf_ds_gconst<int32_t>(a.pick);
    tf_ds_gptr_t<int32_t> rows_token = tf_ds_gmut<int32_t>(a.rows_token);
    tf_ds_gptr_t<int32_t> rows_expert = tf_ds_gmut<int32_t>(a.rows_expert);
    tf_ds_gptr_t<int32_t> slot_to_pos = tf_ds_gmut<int32_t>(a.slot_to_pos);
    tf_ds_gptr_t<uint32_t> counters = tf_ds_gmut<uint32_t>(a.counters);

    if (active) s_cnt[tid] = 0u;
    __syncthreads();

    if (active) {
        for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
            slot_to_pos[s] = -1;
            const uint32_t r = s / a.top_k;
            const uint32_t k = s - r * a.top_k;
            const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
            if (le >= 0 && static_cast<uint32_t>(le) < a.e_local)
                atomicAdd(&s_cnt[le], 1u);
        }
    }
    __syncthreads();

    uint32_t cnt = 0u, ng = 0u, scan_c = 0u, scan_g = 0u;
    if (active) {
        cnt = (static_cast<uint32_t>(tid) < a.e_local) ? s_cnt[tid] : 0u;
        const uint32_t chunk = a.max_group;
        ng = (cnt > 0u) ? ((cnt + chunk - 1u) / chunk) : 0u;
        scan_c = cnt;
        scan_g = ng;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up_c = __shfl_up(scan_c, off, 32);
            const uint32_t up_g = __shfl_up(scan_g, off, 32);
            if (lane >= off) {
                scan_c += up_c;
                scan_g += up_g;
            }
        }
        if (lane == 31) {
            s_wave_c[wave] = scan_c;
            s_wave_g[wave] = scan_g;
        }
    }
    __syncthreads();

    if (wave == 0) {
        uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0u;
        uint32_t wg = (lane < 16) ? s_wave_g[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t up_c = __shfl_up(wc, off, 32);
            const uint32_t up_g = __shfl_up(wg, off, 32);
            if (lane >= off) {
                wc += up_c;
                wg += up_g;
            }
        }
        if (lane < 16) {
            s_wave_c[lane] = wc;
            s_wave_g[lane] = wg;
        }
    }
    __syncthreads();

    if (active) {
        const uint32_t c_excl = ((wave > 0) ? s_wave_c[wave - 1] : 0u) + scan_c - cnt;
        const uint32_t g_excl = ((wave > 0) ? s_wave_g[wave - 1] : 0u) + scan_g - ng;
        s_off[tid] = c_excl;
        s_cnt[tid] = 0u;
        if constexpr (Prefill) {
            tf_ds_gptr_t<int32_t> bounds = tf_ds_gmut<int32_t>(a.bounds);
            tf_ds_gptr_t<int32_t> tiles = tf_ds_gmut<int32_t>(a.groups);
            if (static_cast<uint32_t>(tid) < a.e_local)
                bounds[tid] = static_cast<int32_t>(c_excl);
            if (tid == 511) {
                bounds[a.e_local] = static_cast<int32_t>(s_wave_c[15]);
                counters[0] = s_wave_g[15];
                counters[1] = s_wave_c[15];
            }
            for (uint32_t k = 0; k < ng; ++k)
                tiles[g_excl + k] = static_cast<int32_t>(static_cast<uint32_t>(tid) | (k << 16));
        } else {
            tf_ds_gptr_t<tf_ds_u32x2_t> groups = tf_ds_gmut<tf_ds_u32x2_t>(a.groups);
            if (tid == 511) {
                counters[0] = s_wave_g[15];
                counters[1] = s_wave_c[15];
            }
            for (uint32_t k = 0; k < ng; ++k) {
                const uint32_t off = k * a.max_group;
                const uint32_t m = min(a.max_group, cnt - off);
                groups[g_excl + k] = {static_cast<uint32_t>(tid) | (m << 16), c_excl + off};
            }
        }
    }
    __syncthreads();

    if (active) {
        for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
            const uint32_t r = s / a.top_k;
            const uint32_t k = s - r * a.top_k;
            const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
            if (le >= 0 && static_cast<uint32_t>(le) < a.e_local) {
                const uint32_t pos = s_off[le] + atomicAdd(&s_cnt[le], 1u);
                rows_token[pos] = static_cast<int32_t>(r);
                rows_expert[pos] = le;
                slot_to_pos[s] = static_cast<int32_t>(pos);
            }
        }
    }
}

} // namespace

/* 1. Input Hadamard rot_in=1024 + dynamic A8 quantize on BF16 x [rows, 5120] (shared sign_in).
 * Grid: (rows, 1, 1), Block: 640 (20 waves = 5 groups of 128 threads, 1 group per 1024-block). */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_bf16(tf_ds_fitq_moe_args a) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    __shared__ float s_x[5120];
    __shared__ float s_max[20];
    __shared__ int32_t s_sum[20];
    FitqRotQuantInBlock<0>(a, row, s_x, s_max, s_sum);
}

/* 1c. Dual-output prefill input rotation: reads BF16 x [rows, 5120] ONCE and emits BOTH
 * MoE rot_in=1024 A8 AND FITQ 2.0 shared_experts Block-128 A8 (eliminates separate fq2_rot_q_b128 pass!).
 * Grid: (rows, 1, 1), Block: 640. */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_dual_bf16(
    tf_ds_fitq_moe_args a, const uint32_t* sh_sign_in,
    int8_t* sh_act_i8, float* sh_act_scale, int32_t* sh_act_sum) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    __shared__ float s_x[5120];
    __shared__ float s_max[20];
    __shared__ int32_t s_sum[20];
    FitqRotQuantInBlock<1>(a, row, s_x, s_max, s_sum, sh_sign_in, sh_act_i8, sh_act_scale, sh_act_sum);
}

/* 1d. Dual-output prefill input rotation (Pack B V8): emits BOTH MoE rot_in=1024 A8 AND FITQ 2.0
 * shared_experts Per-Row WHT128 A8 in a single launch, reusing s_x[5120] with zero extra LDS.
 * Grid: (rows, 1, 1), Block: 640. */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_dual_row_bf16(
    tf_ds_fitq_moe_args a, const uint32_t* sh_sign_in,
    int8_t* sh_act_i8, float* sh_act_scale, int32_t* sh_act_sum) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    __shared__ float s_x[5120];
    __shared__ float s_max[20];
    __shared__ int32_t s_sum[20];
    FitqRotQuantInBlock<2>(a, row, s_x, s_max, s_sum, sh_sign_in, sh_act_i8, sh_act_scale, sh_act_sum);
}

/* 1b. Fused Input Hadamard rot_in=1024 A8 quant + Decode Routing & Compaction in a single launch.
 * Grid: (rows + 1, 1, 1), Block: 640. Blocks [0..rows-1] run rot_quant_in; block `rows` runs decode_route
 * concurrently on an otherwise idle CU (-40 launches/round, 0-bit identical). */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_route_bf16(tf_ds_fitq_moe_args a) {
    const uint32_t bid = blockIdx.x;
    if (bid > a.rows) return;
    __shared__ union {
        struct {
            float x[5120];
            float max_w[20];
            int32_t sum_w[20];
        } rot;
        struct {
            uint32_t cnt[512];
            uint32_t off[512];
            uint32_t wave_c[16];
            uint32_t wave_g[16];
        } rt;
    } sh;

    if (bid == a.rows) {
        FitqRouteBlock<false, true>(a, sh.rt.cnt, sh.rt.off, sh.rt.wave_c, sh.rt.wave_g);
        return;
    }
    FitqRotQuantInBlock(a, bid, sh.rot.x, sh.rot.max_w, sh.rot.sum_w);
}

/* 1e. Fused Decode Dual Input Rotation (MoE rot_in=1024 + FITQ 2.0 shared_experts Block-128) + Decode Routing.
 * Grid: (rows + 1, 1, 1), Block: 640. Eliminates 40 fq2_rot_q_b128 launches/round (0-bit identical). */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_route_dual_bf16(
    tf_ds_fitq_moe_args a, const uint32_t* sh_sign_in,
    int8_t* sh_act_i8, float* sh_act_scale, int32_t* sh_act_sum) {
    const uint32_t bid = blockIdx.x;
    if (bid > a.rows) return;
    __shared__ union {
        struct {
            float x[5120];
            float max_w[20];
            int32_t sum_w[20];
        } rot;
        struct {
            uint32_t cnt[512];
            uint32_t off[512];
            uint32_t wave_c[16];
            uint32_t wave_g[16];
        } rt;
    } sh;

    if (bid == a.rows) {
        FitqRouteBlock<false, true>(a, sh.rt.cnt, sh.rt.off, sh.rt.wave_c, sh.rt.wave_g);
        return;
    }
    FitqRotQuantInBlock<1>(a, bid, sh.rot.x, sh.rot.max_w, sh.rot.sum_w, sh_sign_in, sh_act_i8, sh_act_scale, sh_act_sum);
}

/* 2. Mid Hadamard rot_in=128 + dynamic A8 quantize on compacted FP32 mid [total_active, inter] (per-expert sign_in).
 * Grid: (max_slots, 1, 1), Block: 288 (9 waves; 1 iter for TP2 inter=1152, 2 iters for EP2 inter=2304, zero WHT LDS). */
extern "C" __global__ void __launch_bounds__(288) tf_ds_fitq_rot_quant_mid_f32(tf_ds_fitq_moe_args a) {
    const uint32_t total_active = tf_ds_gconst<uint32_t>(a.counters)[1];
    const uint32_t pos = blockIdx.x;
    if (pos >= total_active) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t inter = a.inter;
    const uint32_t n_blocks = inter >> 7;        // 9 for 1152, 18 for 2304
    const int n_it = static_cast<int>((n_blocks + 8u) / 9u);
    const uint32_t sig_stride = inter >> 5;      // 36 for 1152, 72 for 2304

    const int32_t le = tf_ds_gconst<int32_t>(a.rows_expert)[pos];
    tf_ds_cgptr_t<tf_ds_f32x4_t> x_row4 = tf_ds_gconst<tf_ds_f32x4_t>(a.mid) +
                                          static_cast<uint64_t>(pos) * (inter >> 2);
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.down_sign_in) + static_cast<uint64_t>(le) * sig_stride;

    __shared__ float s_max[9];
    __shared__ int32_t s_sum[9];

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float r_v[2][4];
    float local_max = 0.0f;
    for (int it = 0; it < n_it; ++it) {
        const uint32_t b = static_cast<uint32_t>(wave * n_it + it);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            const tf_ds_f32x4_t f = (a.rows > 256u)
                ? __builtin_nontemporal_load(x_row4 + (col0 >> 2))
                : x_row4[col0 >> 2];
            const uint32_t sw = sig[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            float v[4];
            v[0] = ((sw >> (sb + 0u)) & 1u) ? -f[0] : f[0];
            v[1] = ((sw >> (sb + 1u)) & 1u) ? -f[1] : f[1];
            v[2] = ((sw >> (sb + 2u)) & 1u) ? -f[2] : f[2];
            v[3] = ((sw >> (sb + 3u)) & 1u) ? -f[3] : f[3];
            tf_ds_wht128(v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float r = v[i] * kInvSqrt128;
                r_v[it][i] = r;
                local_max = fmaxf(local_max, fabsf(r));
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 9) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(pos) * (inter >> 2);
    int32_t local_sum = 0;
    for (int it = 0; it < n_it; ++it) {
        const uint32_t b = static_cast<uint32_t>(wave * n_it + it);
        if (b < n_blocks) {
            uint32_t packed = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = max(-127, min(127, __float2int_rn(r_v[it][i] * inv_s)));
                local_sum += q;
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * i);
            }
            dst_u32[b * 32u + static_cast<uint32_t>(lane)] = packed;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 9) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            tf_ds_gmut<float>(a.act_scale)[pos] = amax / 127.0f;
            tf_ds_gmut<int32_t>(a.act_sum)[pos] = ws;
        }
    }
}

/* 3. Decode Routing & Compaction (max e_local <= 512: supports EP2=192 and TP2=384).
 * Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_decode_route(tf_ds_fitq_moe_args a) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_g[16];
    FitqRouteBlock<false, false>(a, s_cnt, s_off, s_wave_c, s_wave_g);
}

/* 4. Prefill Routing, Bounds & 64-Row Tile Builder (max e_local <= 512: supports EP2=192 and TP2=384).
 * Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_prefill_route(tf_ds_fitq_moe_args a) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_t[16];
    FitqRouteBlock<true, false>(a, s_cnt, s_off, s_wave_c, s_wave_t);
}

/* 5. Grouped Decode Gate+Up 128-row KSplit4 2-Pass (t3, MaxGroup=8, K=5120, DirectB64 + s_load_b128).
 * Grid: (inter / 128, max_slots, 1), Block: 512. 48 VGPRs, 0 spills, 20.5 KiB LDS. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_gateup_dec_ks4_t3(tf_ds_fitq_moe_args a) {
    constexpr int kMaxGroup = 8;
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0]);
    if (gidx >= n_groups) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const tf_ds_u32x2_t grp = tf_ds_gconst<tf_ds_u32x2_t>(a.groups)[gidx];
    const uint32_t le = __builtin_amdgcn_readfirstlane(grp.x & 0xFFFFu);
    const int m = static_cast<int>(__builtin_amdgcn_readfirstlane(grp.x >> 16));
    const uint32_t start = __builtin_amdgcn_readfirstlane(grp.y);

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    __shared__ float s_y[2][kMaxGroup][128];
    __shared__ int32_t s_tmp[3][kMaxGroup][128];
    __shared__ int32_t s_tok[kMaxGroup];
    __shared__ float s_sc[kMaxGroup];
    __shared__ float s_ct[kMaxGroup];

    if (tid < m) {
        const int32_t tok = tf_ds_gconst<int32_t>(a.rows_token)[start + static_cast<uint32_t>(tid)];
        s_tok[tid] = static_cast<int32_t>(static_cast<uint32_t>(tok) * nt_k);
        s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[tok] * a.unit_gu;
        s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[tok]);
    }
    __syncthreads();

    int32_t r_tok[kMaxGroup];
#pragma unroll
    for (int i = 0; i < kMaxGroup; ++i)
        r_tok[i] = (i < m) ? __builtin_amdgcn_readfirstlane(s_tok[i]) : 0;

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti_base = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;

    const uint32_t s_start_gu = __builtin_amdgcn_readfirstlane(((blk * 3u + gidx) % (nt_k >> 3)) << 1);

#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        int32_t acc[kMaxGroup];
        if (m == 1)      AccumulateRowDirectT3<4, 1, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 2) AccumulateRowDirectT3<4, 2, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 3) AccumulateRowDirectT3<4, 3, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 4) AccumulateRowDirectT3<4, 4, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 5) AccumulateRowDirectT3<4, 5, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 6) AccumulateRowDirectT3<4, 6, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else if (m == 7) AccumulateRowDirectT3<4, 7, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);
        else             AccumulateRowDirectT3<4, 8, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, s_start_gu, acc);

        if (ks > 0u) {
#pragma unroll
            for (int i = 0; i < kMaxGroup; ++i) {
                if (i < m) s_tmp[ks - 1u][i][row_local] = acc[i];
            }
        }
        __syncthreads();
        if (ks == 0u) {
            tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.gu_s_row) +
                                           static_cast<uint64_t>(le) * full_n;
            const float sr = __half2float(__ushort_as_half(
                sr_e[(pass ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)]));
#pragma unroll
            for (int i = 0; i < kMaxGroup; ++i) {
                if (i < m) {
                    const float tot = static_cast<float>(
                        acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local]);
                    s_y[pass][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr;
                }
            }
        }
        __syncthreads();
    }

    if (wave < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                       static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
        float vg[4], vu[4];
        UnrotateOut128Reg(s_y[0][wave], os_e, blk * 128u, lane, vg);
        UnrotateOut128Reg(s_y[1][wave], os_e, half_n + blk * 128u, lane, vu);
        const uint64_t out_base = static_cast<uint64_t>(start + static_cast<uint32_t>(wave)) * half_n + blk * 128u;
        reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.mid) + out_base)[lane] = tf_ds_f32x4_t{
            tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
    }
}

/* 6. Grouped Decode Down 128-row KSplit4 (t3, MaxGroup=8, K=1152/2304, DirectB64 + s_load_b128).
 * Grid: (d / 128 = 40, max_slots, 1), Block: 512. 48 VGPRs, 0 spills, 16.5 KiB LDS. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_down_dec_t3(tf_ds_fitq_moe_args a) {
    constexpr int kMaxGroup = 8;
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0]);
    if (gidx >= n_groups) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const tf_ds_u32x2_t grp = tf_ds_gconst<tf_ds_u32x2_t>(a.groups)[gidx];
    const uint32_t le = __builtin_amdgcn_readfirstlane(grp.x & 0xFFFFu);
    const int m = static_cast<int>(__builtin_amdgcn_readfirstlane(grp.x >> 16));
    const uint32_t start = __builtin_amdgcn_readfirstlane(grp.y);

    const uint32_t nt_k = a.inter >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(a.d >> 4) * nt_k * 24ULL;

    __shared__ float s_y[kMaxGroup][128];
    __shared__ int32_t s_tmp[3][kMaxGroup][128];
    __shared__ float s_sc[kMaxGroup];
    __shared__ float s_ct[kMaxGroup];

    if (tid < m) {
        const uint32_t pos = start + static_cast<uint32_t>(tid);
        s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[pos] * a.unit_down;
        s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[pos]);
    }
    __syncthreads();

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.down_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;

    const uint32_t n_steps_dn = nt_k >> 2;
    const uint32_t s_start_dn = __builtin_amdgcn_readfirstlane(((blk * 3u + gidx) % (n_steps_dn >> 1)) << 1);

    int32_t dummy_tok[kMaxGroup];
    int32_t acc[kMaxGroup];
    if (m == 1)      AccumulateRowDirectT3<4, 1, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 2) AccumulateRowDirectT3<4, 2, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 3) AccumulateRowDirectT3<4, 3, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 4) AccumulateRowDirectT3<4, 4, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 5) AccumulateRowDirectT3<4, 5, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 6) AccumulateRowDirectT3<4, 6, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else if (m == 7) AccumulateRowDirectT3<4, 7, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);
    else             AccumulateRowDirectT3<4, 8, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, s_start_dn, acc);

    if (ks > 0u) {
#pragma unroll
        for (int i = 0; i < kMaxGroup; ++i) {
            if (i < m) s_tmp[ks - 1u][i][row_local] = acc[i];
        }
    }
    __syncthreads();

    if (ks == 0u) {
        tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.down_s_row) +
                                       static_cast<uint64_t>(le) * a.d;
        const float sr_v = __half2float(__ushort_as_half(
            sr_e[blk * 128u + static_cast<uint32_t>(row_local)]));
#pragma unroll
        for (int i = 0; i < kMaxGroup; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(
                    acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local]);
                s_y[i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
            }
        }
    }
    __syncthreads();

    if (wave < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                       static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
        float v[4];
        UnrotateOut128Reg(s_y[wave], os_e, blk * 128u, lane, v);
        const uint64_t out_base = static_cast<uint64_t>(start + static_cast<uint32_t>(wave)) * a.d + blk * 128u;
        reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.down_out) + out_base)[lane] =
            tf_ds_f32x4_t{v[0], v[1], v[2], v[3]};
    }
}

/* 7. Prefill Compacted Gate+Up 128-row WMMA (t3, adaptive WideBK=64/32/16 + 2x weight pipeline + 1-barrier wave-fused epilogue).
 * Grid: (inter / 128, max_tiles, 1), Block: 512 (2 WGs/CU = 16 waves/SIMD via waves_per_eu(16, 16)). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_gateup_pre_t3(tf_ds_fitq_moe_args a) {
    FitqPrefillT3Body<false, false>(a);
}

/* 8. Prefill Compacted Down 256-row WMMA (t3, adaptive WideBK=48/24/16 + 2x weight pipeline + 1-barrier wave-fused epilogue).
 * Grid: (d / 256 = 20, max_tiles, 1), Block: 512 (2 WGs/CU = 16 waves/SIMD via waves_per_eu(16, 16)). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_down_pre_t3(tf_ds_fitq_moe_args a) {
    FitqPrefillT3Body<true, false>(a);
}

/* 8b. Prefill Compacted Down 256-row WMMA writing BF16 down_out (0 spills, 16 waves/SIMD, -125.8 MiB VRAM). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_down_pre_bf16_t3(tf_ds_fitq_moe_args a) {
    FitqPrefillT3Body<true, true>(a);
}

/* 8c. Prefill Compacted Gate+Up 128-token Tile WMMA (2wm x 8wn, M=128, N=128G+128U, BK=4, 24 KiB sh.k, 1 barrier/BK).
 * Halves expert weight DRAM loads for experts with 65..128 tokens and halves weight decode ALU via shared sh.ag/sh.au.
 * Grid: (inter / 128, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512))) tf_ds_fitq_gateup_pre128_t3(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 3;  // 0..1 (each covers 64 tokens = 4 tiles of 16)
    const int wn = wave & 7;   // 0..7 (each covers 16 output cols)
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * 128u);
    const int m_rows = min(128, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    __shared__ union {
        struct {
            int32x4_t b[4][8][16];
            int32x4_t ag[4][8][16];
            int32x4_t au[4][8][16];
        } k;
        float epi[2][16][128];
    } sh;
    __shared__ int32_t s_tok[128];
    __shared__ float s_sc[128];
    __shared__ float s_ct[128];
    __shared__ float s_sr[256];

    if (tid < 128) {
        if (tid < m_rows) {
            const int32_t idx_r = tf_ds_gconst<int32_t>(a.rows_token)[row0 + tid];
            s_tok[tid] = idx_r;
            s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[idx_r] * a.unit_gu;
            s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[idx_r]);
        } else {
            s_tok[tid] = -1;
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
        tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
        const uint32_t rg = blk * 128u + static_cast<uint32_t>(tid);
        s_sr[tid] = __half2float(__ushort_as_half(sr_e[rg]));
        s_sr[128 + tid] = __half2float(__ushort_as_half(sr_e[half_n + rg]));
    }
    __syncthreads();

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31 -> exact 1:1 with (dt=0..3, ti_loc=0..7)
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 2;  // 0..127 -> exact 1:1 with (m=0..127, dt=0..3)
    const uint32_t dt_ld = static_cast<uint32_t>(tid) & 3u;
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);
    const int32_t tok_ld = v_mld ? s_tok[m_ld] : 0;

    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    tf_ds_cgptr_t<uint32_t> row_g = e_streams + static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * 24ULL;
    tf_ds_cgptr_t<uint32_t> row_u = e_streams + static_cast<uint64_t>((half_n >> 4) + blk * 8u + dec_ti) * nt_k * 24ULL;
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(4, max(0, live_tok_tiles - wm * 4));
    int32x8_t acc_g[4], acc_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_g[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc_u[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t n_chunks = nt_k >> 2;
    uint32_t ci = (blk * 3u + blockIdx.y) % n_chunks;

    auto fetch_all = [&](uint32_t c_idx, TileWordsT3& rg_out, TileWordsT3& ru_out, int32x4_t& rx_out) {
        const uint32_t tj0 = c_idx << 2;
        rg_out = LoadTileT3(row_g + static_cast<uint64_t>(tj0 + dec_dt) * 24ULL, sub_lane);
        ru_out = LoadTileT3(row_u + static_cast<uint64_t>(tj0 + dec_dt) * 24ULL, sub_lane);
        rx_out = v_mld ? act_v4[static_cast<uint64_t>(tok_ld) * nt_k + tj0 + dt_ld] : int32x4_t{0, 0, 0, 0};
    };

    TileWordsT3 rg, ru;
    int32x4_t rx;
    fetch_all(ci, rg, ru, rx);

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        sh.k.b[dt_ld][m_ld >> 4][(m_ld & 15u) ^ (dt_ld << 1)] = rx;
        uint32_t qg[4], qu[4];
        DecodeTileT3(rg, sub_lane, half_base, qg);
        sh.k.ag[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(qg[0]), static_cast<int>(qg[1]), static_cast<int>(qg[2]), static_cast<int>(qg[3])};
        DecodeTileT3(ru, sub_lane, half_base, qu);
        sh.k.au[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(qu[0]), static_cast<int>(qu[1]), static_cast<int>(qu[2]), static_cast<int>(qu[3])};
        __syncthreads();

        if (cs + 1u < n_chunks) {
            ci += 1u;
            if (ci >= n_chunks) ci -= n_chunks;
            fetch_all(ci, rg, ru, rx);
        }

        if (my_tiles > 0) {
            const int jb = wm * 4;
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const int32x4_t ag_v = sh.k.ag[d][wn][sub_lane];
                const int32x4_t au_v = sh.k.au[d][wn][sub_lane];
                int32x4_t b_cur = sh.k.b[d][jb + 0][sl];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32x4_t b_nxt;
                    if (j + 1 < 4) b_nxt = sh.k.b[d][jb + j + 1][sl];
                    __builtin_amdgcn_sched_barrier(0);
                    acc_g[j] = tf_ds_wmma_i8(ag_v, b_cur, acc_g[j]);
                    acc_u[j] = tf_ds_wmma_i8(au_v, b_cur, acc_u[j]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (j + 1 < 4) b_cur = b_nxt;
                }
            }
        }
        __syncthreads();
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                   static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    tf_ds_gptr_t<float> mid = tf_ds_gmut<float>(a.mid);
    const bool use_nt = (a.rows > 256u);

    for (int wm_p = 0; wm_p < 2; ++wm_p) {
        if (wm_p == 1 && m_rows <= 64) break;
        const int wm_base = wm_p * 64;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int base_m = wm_base + j * 16;
            if (base_m >= m_rows) break;
            const int n_grp = min(16, m_rows - base_m);
            if (wm == wm_p && sub_lane < n_grp) {
                const float sc = s_sc[base_m + sub_lane];
                const float ct = s_ct[base_m + sub_lane];
                const int sw_epi = (sub_lane & 7) << 2;
                float* dg = sh.epi[0][sub_lane];
                float* du = sh.epi[1][sub_lane];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int rl = wn * 16 + 2 * l + half_id;
                    dg[rl ^ sw_epi] = (static_cast<float>(acc_g[j][l]) - ct) * sc * s_sr[rl];
                    du[rl ^ sw_epi] = (static_cast<float>(acc_u[j][l]) - ct) * sc * s_sr[128 + rl];
                }
            }
            __syncthreads();
            if (wave < n_grp) {
                const int sw_w = wave & 7;
                float vg[4], vu[4];
                UnrotateOut128Reg(sh.epi[0][wave], os_e, blk * 128u, lane, vg, sw_w);
                UnrotateOut128Reg(sh.epi[1][wave], os_e, half_n + blk * 128u, lane, vu, sw_w);
                const uint64_t out_base = static_cast<uint64_t>(row0 + base_m + wave) * half_n + blk * 128u;
                const tf_ds_f32x4_t out_v = tf_ds_f32x4_t{
                    tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
                tf_ds_gptr_t<tf_ds_f32x4_t> dst4 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(mid + out_base) + lane;
                if (use_nt) __builtin_nontemporal_store(out_v, dst4);
                else *dst4 = out_v;
            }
            if (base_m + 16 < m_rows) __syncthreads();
        }
    }
}

/* 8d. Prefill Compacted Down 128-token Tile WMMA writing BF16 down_out (2wm x 8wn, M=128, N=128, BK=4, 18 KiB LDS -> 16 waves/SIMD!).
 * Halves weight DRAM loads for experts with 65..128 tokens AND halves weight decode ALU via shared sh.a[4][8][16].
 * Grid: (d / 128 = 40, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_down_pre128_bf16_t3(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 3;
    const int wn = wave & 7;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * 128u);
    const int m_rows = min(128, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t nt_k = a.inter >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(a.d >> 4) * nt_k * 24ULL;

    __shared__ union {
        struct {
            int32x4_t b[4][8][16];
            int32x4_t a[4][8][16];
        } k;
        float epi[32][128];
    } sh;
    __shared__ float s_sc[128];
    __shared__ float s_ct[128];
    __shared__ float s_sr[128];

    if (tid < 128) {
        if (tid < m_rows) {
            const int32_t idx_r = row0 + tid;
            s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[idx_r] * a.unit_down;
            s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[idx_r]);
        } else {
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
        tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        s_sr[tid] = __half2float(__ushort_as_half(sr_e[blk * 128u + static_cast<uint32_t>(tid)]));
    }
    __syncthreads();

    const uint32_t hw = static_cast<uint32_t>(tid >> 4);
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 2;
    const uint32_t dt_ld = static_cast<uint32_t>(tid) & 3u;
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);

    tf_ds_cgptr_t<uint32_t> row_w = tf_ds_gconst<uint32_t>(a.down_streams) +
                                    static_cast<uint64_t>(le) * expert_stride_words +
                                    static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * 24ULL;
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(4, max(0, live_tok_tiles - wm * 4));
    int32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t n_chunks = nt_k >> 2;
    uint32_t ci = (blk * 3u + blockIdx.y) % n_chunks;

    auto fetch_all = [&](uint32_t c_idx, TileWordsT3& rw_out, int32x4_t& rx_out) {
        const uint32_t tj0 = c_idx << 2;
        rw_out = LoadTileT3(row_w + static_cast<uint64_t>(tj0 + dec_dt) * 24ULL, sub_lane);
        rx_out = v_mld ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(m_ld)) * nt_k + tj0 + dt_ld]
                       : int32x4_t{0, 0, 0, 0};
    };

    TileWordsT3 rw;
    int32x4_t rx;
    fetch_all(ci, rw, rx);

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        sh.k.b[dt_ld][m_ld >> 4][(m_ld & 15u) ^ (dt_ld << 1)] = rx;
        uint32_t qw[4];
        DecodeTileT3(rw, sub_lane, half_base, qw);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
        __syncthreads();

        if (cs + 1u < n_chunks) {
            ci += 1u;
            if (ci >= n_chunks) ci -= n_chunks;
            fetch_all(ci, rw, rx);
        }

        if (my_tiles > 0) {
            const int jb = wm * 4;
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const int32x4_t a_v = sh.k.a[d][wn][sub_lane];
                int32x4_t b_cur = sh.k.b[d][jb + 0][sl];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32x4_t b_nxt;
                    if (j + 1 < 4) b_nxt = sh.k.b[d][jb + j + 1][sl];
                    __builtin_amdgcn_sched_barrier(0);
                    acc[j] = tf_ds_wmma_i8(a_v, b_cur, acc[j]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (j + 1 < 4) b_cur = b_nxt;
                }
            }
        }
        __syncthreads();
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                   static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
    tf_ds_gptr_t<uint16_t> down_out = tf_ds_gmut<uint16_t>(a.down_out);
    const bool use_nt = (a.rows > 256u);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ml = wm * 64 + j * 16 + sub_lane;
        if (ml < m_rows) {
            const float sc = s_sc[ml];
            const float ct = s_ct[ml];
            const int epi_r = wm * 16 + sub_lane;
            const int sw_epi = (epi_r & 7) << 2;
            float* dst = sh.epi[epi_r];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int rl = wn * 16 + 2 * l + half_id;
                dst[rl ^ sw_epi] = (static_cast<float>(acc[j][l]) - ct) * sc * s_sr[rl];
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int epi_r = wave * 2 + u;
            const int out_ml = (epi_r >> 4) * 64 + j * 16 + (epi_r & 15);
            if (out_ml < m_rows) {
                float v[4];
                UnrotateOut128Reg(sh.epi[epi_r], os_e, blk * 128u, lane, v, epi_r & 7);
                const uint64_t out_base = static_cast<uint64_t>(row0 + out_ml) * a.d + blk * 128u;
                const tf_ds_u32x2_t p = PackBf16x4(v[0], v[1], v[2], v[3]);
                tf_ds_gptr_t<tf_ds_u32x2_t> dst2 = reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(down_out + out_base) + lane;
                if (use_nt) __builtin_nontemporal_store(p, dst2);
                else *dst2 = p;
            }
        }
        if (j + 1 < 4) __syncthreads();
    }
}

/* 9. EP=2/TP=2 Vectorized Weighted Combine: out[r, col] = sum_{k=0..top_k-1, local} wts[r, k] * down_out[pos, col].
 * Writes 0.0f if no local experts were selected for token r. Requires d % 4 == 0 and ldo % 4 == 0.
 * Prefill (rows > 256) uses non-temporal streaming loads/stores + unrolled top_k==6 parallel-load MLP to avoid
 * polluting L2 and hide DRAM latency; decode (rows <= 256) stays cached. Exact k=0..top_k-1 FMA order (0-bit).
 * Grid: (((d / 4) + 255) / 256 = 5, rows, 1), Block: 256. */
template <bool NT, bool Bf16In = false, bool Accumulate = false>
static __device__ __forceinline__ void FitqCombineBody(tf_ds_fitq_moe_args a) {
    const uint32_t r = blockIdx.y;
    const uint32_t col4 = blockIdx.x * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t d4 = a.d >> 2;
    if (r >= a.rows || col4 >= d4) return;

    tf_ds_cgptr_t<int32_t> slot_to_pos = tf_ds_gconst<int32_t>(a.slot_to_pos);
    tf_ds_cgptr_t<float> wts = tf_ds_gconst<float>(a.wts);
    tf_ds_gptr_t<tf_ds_f32x4_t> out = tf_ds_gmut<tf_ds_f32x4_t>(a.out);

    auto ld_f32 = [](tf_ds_cgptr_t<tf_ds_f32x4_t> p) -> tf_ds_f32x4_t {
        if constexpr (NT) return __builtin_nontemporal_load(p);
        else return *p;
    };
    auto ld_bf16 = [](tf_ds_cgptr_t<tf_ds_u32x2_t> p) -> tf_ds_u32x2_t {
        if constexpr (NT) return __builtin_nontemporal_load(p);
        else return *p;
    };

    tf_ds_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tk = a.top_k;
    if (tk == 6u) {
        int32_t pos[6];
        float w[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            pos[k] = __builtin_amdgcn_readfirstlane(slot_to_pos[r * 6u + static_cast<uint32_t>(k)]);
            w[k] = (pos[k] >= 0) ? tf_ds_readfirstlane_f32(wts[r * a.pick_stride + static_cast<uint32_t>(k)]) : 0.0f;
        }
        if constexpr (Bf16In) {
            tf_ds_cgptr_t<tf_ds_u32x2_t> down_out = tf_ds_gconst<tf_ds_u32x2_t>(a.down_out);
            tf_ds_u32x2_t raw[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                raw[k] = (pos[k] >= 0) ? ld_bf16(down_out + static_cast<uint64_t>(pos[k]) * d4 + col4) : tf_ds_u32x2_t{0u, 0u};
            }
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (pos[k] >= 0) {
                    acc[0] = fmaf(w[k], __uint_as_float(raw[k].x << 16), acc[0]);
                    acc[1] = fmaf(w[k], __uint_as_float(raw[k].x & 0xFFFF0000u), acc[1]);
                    acc[2] = fmaf(w[k], __uint_as_float(raw[k].y << 16), acc[2]);
                    acc[3] = fmaf(w[k], __uint_as_float(raw[k].y & 0xFFFF0000u), acc[3]);
                }
            }
        } else {
            tf_ds_cgptr_t<tf_ds_f32x4_t> down_out = tf_ds_gconst<tf_ds_f32x4_t>(a.down_out);
            tf_ds_f32x4_t v[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                v[k] = (pos[k] >= 0) ? ld_f32(down_out + static_cast<uint64_t>(pos[k]) * d4 + col4) : tf_ds_f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
            }
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (pos[k] >= 0) {
                    acc[0] = fmaf(w[k], v[k][0], acc[0]);
                    acc[1] = fmaf(w[k], v[k][1], acc[1]);
                    acc[2] = fmaf(w[k], v[k][2], acc[2]);
                    acc[3] = fmaf(w[k], v[k][3], acc[3]);
                }
            }
        }
    } else {
        for (uint32_t k = 0; k < tk; ++k) {
            const int32_t pos = __builtin_amdgcn_readfirstlane(slot_to_pos[r * tk + k]);
            if (pos >= 0) {
                const float w = tf_ds_readfirstlane_f32(wts[r * a.pick_stride + k]);
                if constexpr (Bf16In) {
                    const tf_ds_u32x2_t raw = ld_bf16(tf_ds_gconst<tf_ds_u32x2_t>(a.down_out) + static_cast<uint64_t>(pos) * d4 + col4);
                    acc[0] = fmaf(w, __uint_as_float(raw.x << 16), acc[0]);
                    acc[1] = fmaf(w, __uint_as_float(raw.x & 0xFFFF0000u), acc[1]);
                    acc[2] = fmaf(w, __uint_as_float(raw.y << 16), acc[2]);
                    acc[3] = fmaf(w, __uint_as_float(raw.y & 0xFFFF0000u), acc[3]);
                } else {
                    const tf_ds_f32x4_t v = ld_f32(tf_ds_gconst<tf_ds_f32x4_t>(a.down_out) + static_cast<uint64_t>(pos) * d4 + col4);
                    acc[0] = fmaf(w, v[0], acc[0]);
                    acc[1] = fmaf(w, v[1], acc[1]);
                    acc[2] = fmaf(w, v[2], acc[2]);
                    acc[3] = fmaf(w, v[3], acc[3]);
                }
            }
        }
    }
    tf_ds_gptr_t<tf_ds_f32x4_t> dst = out + static_cast<uint64_t>(r) * (a.ldo >> 2) + col4;
    if constexpr (Accumulate) {
        const tf_ds_f32x4_t cur = *dst;
        acc[0] = cur[0] + acc[0];
        acc[1] = cur[1] + acc[1];
        acc[2] = cur[2] + acc[2];
        acc[3] = cur[3] + acc[3];
    }
    if constexpr (NT) __builtin_nontemporal_store(acc, dst);
    else *dst = acc;
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_combine(tf_ds_fitq_moe_args a) {
    if (a.rows > 256u) FitqCombineBody<true, false, false>(a);
    else FitqCombineBody<false, false, false>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_combine_add(tf_ds_fitq_moe_args a) {
    if (a.rows > 256u) FitqCombineBody<true, false, true>(a);
    else FitqCombineBody<false, false, true>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_combine_bf16(tf_ds_fitq_moe_args a) {
    if (a.rows > 256u) FitqCombineBody<true, true, false>(a);
    else FitqCombineBody<false, true, false>(a);
}
