/* Native gfx1151 FITQ 2.0 Mixed-Code Block-128 A8 + FP32 s_row routed MoE kernels for DeepSeek-V4.1.
 * Wave32, zero register spills, 100% row-invariant decode, HIP-graph capturable, zero host sync.
 *
 * Supports canonical FITQ 2.0 codes in [1..10] (all q <= 57, direct unsigned-as-signed int8, zero ^0x80):
 *   1: fq0p75 (W=6,  V=16, V16_TERN, centre=1.0)
 *   2: fq1    (W=8,  V=8,  U4_V8,    centre=7.5)
 *   3: fq1p25 (W=10, V=8,  Q2,       centre=15.0)
 *   4: fq1p5  (W=12, V=8,  Q2,       centre=15.0)
 *   5: fq1p75 (W=14, V=4,  Q2,       centre=15.0)
 *   6: fq2    (W=16, V=4,  Q3,       centre=22.5)
 *   7: fq2p5  (W=20, V=4,  Q3,       centre=22.5)
 *   8: fq3    (W=24, V=4,  Q2+1f,    centre=19.0)
 *   9: fq3p5  (W=28, V=4,  Q2+2f,    centre=21.0)
 *  10: fq4    (W=32, V=4,  Q3+2f,    centre=28.5)
 *
 * Works for both Pure TP=2 (e_local=384, inter=1152, 9 Block-128s) and EP=2 (e_local=192, inter=2304, 18 Block-128s).
 */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <math.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

namespace {

using int32x4_t = tf_ds_i32x4_t;
using int32x8_t = tf_ds_i32x8_t;

static constexpr uint32_t kFq2K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kFq2K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum Fq2MoeCode : uint32_t {
    kMoeFq0p75 = 1,
    kMoeFq1    = 2,
    kMoeFq1p25 = 3,
    kMoeFq1p5  = 4,
    kMoeFq1p75 = 5,
    kMoeFq2    = 6,
    kMoeFq2p5  = 7,
    kMoeFq3    = 8,
    kMoeFq3p5  = 9,
    kMoeFq4    = 10,
};

static __device__ __forceinline__ uint32_t Fq2MoeTileWords(uint32_t code) {
    switch (code) {
        case kMoeFq0p75: return 6u;
        case kMoeFq1:    return 8u;
        case kMoeFq1p25: return 10u;
        case kMoeFq1p5:  return 12u;
        case kMoeFq1p75: return 14u;
        case kMoeFq2:    return 16u;
        case kMoeFq2p5:  return 20u;
        case kMoeFq3:    return 24u;
        case kMoeFq3p5:  return 28u;
        case kMoeFq4:    return 32u;
        default:         return 32u;
    }
}

static __device__ __forceinline__ uint32_t Fq2Align(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "v"(sh));
    return res;
}

template <int Sh>
static __device__ __forceinline__ uint32_t Fq2AlignC(uint32_t hi, uint32_t lo) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "i"(Sh));
    return res;
}

static __device__ __forceinline__ uint32_t Fq2Q2Word(uint32_t x, uint32_t k) {
    const uint32_t a = x * k;
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t Fq2Q3Phase(uint32_t x, int ph) {
    const uint32_t a = x * kFq2K0[ph];
    const uint32_t b = x * kFq2K1[ph];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

struct Fq2Raw2 {
    uint32_t w0, w1;
};

struct Fq2CodePlan {
    uint32_t sh012_rsh; // wi | (wi1 << 8) | (wi2 << 16) | (rsh << 24)
    uint32_t load_cfg;  // bit0: has_w0, bit1: has_w1, bits 8..15: w1_off
};

/* Loop-invariant per-lane tile-fetch & shuffle plan computed ONCE before K-loop.
 * Eliminates all non-power-of-2 modulo ops (%192, %320, %384, %448, %640) and
 * code-switch loads from the inner K-loop across all 10 FITQ 2.0 MoE codes. */
static __device__ __forceinline__ Fq2CodePlan MakeFq2Plan(uint32_t code, int r) {
    const uint32_t ru = static_cast<uint32_t>(r);
    uint32_t w0_lim = 16u, w1_off = 16u, w1_lim = 0u;
    uint32_t wi = 0u, wi1 = 0u, wi2 = 0u, rsh = 0u;
    switch (code) {
        case kMoeFq0p75: {
            w0_lim = 6u;
            const uint32_t s0 = (ru * 12u + 172u) % 192u;
            wi = s0 >> 5;
            const uint32_t bo = s0 & 31u;
            rsh = (bo == 0u) ? 0u : (32u - bo);
            wi1 = (wi + 1u >= 6u) ? (wi - 5u) : (wi + 1u);
            break;
        }
        case kMoeFq1: {
            w0_lim = 8u;
            const uint32_t s0 = (ru * 16u + 232u) & 255u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u) & 7u;
            wi2 = (wi + 2u) & 7u;
            break;
        }
        case kMoeFq1p25: {
            w0_lim = 10u;
            const uint32_t s0 = (ru * 20u + 298u) % 320u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u >= 10u) ? (wi - 9u) : (wi + 1u);
            wi2 = (wi + 2u >= 10u) ? (wi - 8u) : (wi + 2u);
            break;
        }
        case kMoeFq1p5: {
            w0_lim = 12u;
            const uint32_t s0 = (ru * 24u + 364u) % 384u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u >= 12u) ? (wi - 11u) : (wi + 1u);
            wi2 = (wi + 2u >= 12u) ? (wi - 10u) : (wi + 2u);
            break;
        }
        case kMoeFq1p75: {
            w0_lim = 14u;
            const uint32_t s0 = (ru * 28u + 423u) % 448u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u >= 14u) ? (wi - 13u) : (wi + 1u);
            wi2 = (wi + 2u >= 14u) ? (wi - 12u) : (wi + 2u);
            break;
        }
        case kMoeFq2: {
            w0_lim = 16u;
            break;
        }
        case kMoeFq2p5: {
            w0_lim = 16u; w1_lim = 4u;
            const uint32_t s0 = (ru * 40u + 618u) % 640u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u >= 20u) ? (wi - 19u) : (wi + 1u);
            wi2 = (wi + 2u >= 20u) ? (wi - 18u) : (wi + 2u);
            break;
        }
        case kMoeFq3: {
            w0_lim = 16u; w1_lim = 8u;
            break;
        }
        case kMoeFq3p5: {
            w0_lim = 12u; w1_off = 12u; w1_lim = 16u;
            const uint32_t s0 = (ru * 24u + 366u) % 384u;
            wi = s0 >> 5;
            rsh = 32u - (s0 & 31u);
            wi1 = (wi + 1u >= 12u) ? (wi - 11u) : (wi + 1u);
            wi2 = (wi + 2u >= 12u) ? (wi - 10u) : (wi + 2u);
            break;
        }
        default: { // kMoeFq4
            w0_lim = 16u; w1_lim = 16u;
            break;
        }
    }
    const uint32_t cfg = (ru < w0_lim ? 1u : 0u) | (ru < w1_lim ? 2u : 0u) | (w1_off << 8);
    const uint32_t pack = wi | (wi1 << 8) | (wi2 << 16) | (rsh << 24);
    return {pack, cfg};
}

static __device__ __forceinline__ Fq2Raw2 Fq2FetchRaw(
    tf_ds_cgptr_t<uint32_t> tile, int r, Fq2CodePlan plan) {
    const uint32_t cfg = plan.load_cfg;
    const uint32_t w0 = (cfg & 1u) ? tile[r] : 0u;
    const uint32_t w1 = (cfg & 2u) ? tile[(cfg >> 8) + static_cast<uint32_t>(r)] : 0u;
    return {w0, w1};
}

/* Wave-uniform 16x16 FITQ 2.0 tile decoder from pre-fetched Fq2Raw2 (zero DRAM loads, zero modulo!).
 * Factored common shuffle/align path minimizes instruction footprint and VGPR pressure. */
static __device__ __forceinline__ void Fq2MoeDecodeFromRaw(
    uint32_t code, Fq2Raw2 raw, Fq2CodePlan plan, int r, int half_base, uint32_t q_out[4]) {
    if (code == kMoeFq3p5) {
        const uint32_t pk = plan.sh012_rsh;
        const uint32_t u0 = __shfl(raw.w0, half_base | static_cast<int>(pk & 15u), 32);
        const uint32_t u1 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 8) & 15u), 32);
        const uint32_t u2 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 16) & 15u), 32);
        const uint32_t rsh = pk >> 24;
        const uint32_t hi = Fq2Align(u0, u1, rsh);
        const uint32_t lo = Fq2Align(u1, u2, rsh);
        q_out[0] = Fq2Q2Word(hi >> 8, kFq2K0[0]) + ((raw.w1 << 2) & 0x0C0C0C0Cu);
        q_out[1] = Fq2Q2Word((hi >> 2) & 0xFFFFFFu, kFq2K0[1]) + (raw.w1 & 0x0C0C0C0Cu);
        q_out[2] = Fq2Q2Word(Fq2AlignC<28>(hi, lo) & 0xFFFFFFu, kFq2K0[2]) + ((raw.w1 >> 2) & 0x0C0C0C0Cu);
        q_out[3] = Fq2Q2Word(Fq2AlignC<22>(hi, lo) & 0xFFFFFFu, kFq2K0[3]) + ((raw.w1 >> 4) & 0x0C0C0C0Cu);
        return;
    }
    if (code == kMoeFq3) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t wf = __shfl(raw.w1, half_base | (r >> 1), 32);
        const uint32_t wf_r = (r & 1) ? (wf >> 4) : wf;
        q_out[0] = Fq2Q2Word(Fq2AlignC<24>(wm1, raw.w0), kFq2K0[0]) + ((wf_r & 0x01010101u) << 3);
        q_out[1] = Fq2Q2Word(Fq2AlignC<16>(wm1, raw.w0), kFq2K0[1]) + (((wf_r >> 1) & 0x01010101u) << 3);
        q_out[2] = Fq2Q2Word(Fq2AlignC<8>(wm1, raw.w0), kFq2K0[2])  + (((wf_r >> 2) & 0x01010101u) << 3);
        q_out[3] = Fq2Q2Word(raw.w0, kFq2K0[3])                      + (((wf_r >> 3) & 0x01010101u) << 3);
        return;
    }
    if (code == kMoeFq4) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        q_out[0] = Fq2Q3Phase(Fq2AlignC<24>(wm1, raw.w0), 0) + ((raw.w1 << 2) & 0x0C0C0C0Cu);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<16>(wm1, raw.w0), 1) + (raw.w1 & 0x0C0C0C0Cu);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<8>(wm1, raw.w0), 2)  + ((raw.w1 >> 2) & 0x0C0C0C0Cu);
        q_out[3] = Fq2Q3Phase(raw.w0, 3)                      + ((raw.w1 >> 4) & 0x0C0C0C0Cu);
        return;
    }
    if (code == kMoeFq2) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        q_out[0] = Fq2Q3Phase(Fq2AlignC<24>(wm1, raw.w0), 0);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<16>(wm1, raw.w0), 1);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<8>(wm1, raw.w0), 2);
        q_out[3] = Fq2Q3Phase(raw.w0, 3);
        return;
    }
    const uint32_t pk = plan.sh012_rsh;
    const uint32_t wi = pk & 31u;
    const uint32_t wi1 = (pk >> 8) & 31u;
    const uint32_t wi2 = (pk >> 16) & 31u;
    const uint32_t rsh = pk >> 24;
    if (code == kMoeFq2p5) {
        auto grab20 = [&](uint32_t idx) -> uint32_t {
            const uint32_t a = __shfl(raw.w0, half_base | static_cast<int>(idx & 15u), 32);
            const uint32_t b = __shfl(raw.w1, half_base | static_cast<int>(idx & 3u), 32);
            return (idx < 16u) ? a : b;
        };
        const uint32_t u0 = grab20(wi);
        const uint32_t u1 = grab20(wi1);
        const uint32_t u2 = grab20(wi2);
        const uint32_t hi = Fq2Align(u0, u1, rsh);
        const uint32_t lo = Fq2Align(u1, u2, rsh);
        q_out[0] = Fq2Q3Phase(hi, 0);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<22>(hi, lo), 1);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<12>(hi, lo), 2);
        q_out[3] = Fq2Q3Phase(Fq2AlignC<2>(hi, lo), 3);
        return;
    }
    // Common shuffle+align path for fq0p75, fq1, fq1p25, fq1p5, fq1p75
    const uint32_t u0 = __shfl(raw.w0, half_base | static_cast<int>(wi), 32);
    const uint32_t u1 = __shfl(raw.w0, half_base | static_cast<int>(wi1), 32);
    if (code == kMoeFq0p75) {
        const uint32_t s = (rsh == 0u) ? u0 : Fq2Align(u0, u1, rsh);
        const uint32_t a = s * kFq2K0[r & 3];
        const uint32_t sv = a - ((a >> 1) & 0x55555555u);
        q_out[0] = sv & 0x03030303u;
        q_out[1] = (sv >> 2) & 0x03030303u;
        q_out[2] = (sv >> 4) & 0x03030303u;
        q_out[3] = (sv >> 6) & 0x03030303u;
        return;
    }
    const uint32_t u2 = __shfl(raw.w0, half_base | static_cast<int>(wi2), 32);
    const uint32_t hi = Fq2Align(u0, u1, rsh);
    const uint32_t lo = Fq2Align(u1, u2, rsh);
    if (code == kMoeFq1p75) {
        q_out[0] = Fq2Q2Word(hi, kFq2K0[0]);
        q_out[1] = Fq2Q2Word(Fq2AlignC<25>(hi, lo), kFq2K0[1]);
        q_out[2] = Fq2Q2Word(Fq2AlignC<18>(hi, lo), kFq2K0[2]);
        q_out[3] = Fq2Q2Word(Fq2AlignC<11>(hi, lo), kFq2K0[3]);
        return;
    }
    const uint32_t k0_0 = (r & 1) ? kFq2K0[2] : kFq2K0[0];
    const uint32_t k0_1 = (r & 1) ? kFq2K0[3] : kFq2K0[1];
    if (code == kMoeFq1) {
        const uint32_t s1 = Fq2AlignC<24>(hi, lo);
        const uint32_t a0 = hi * k0_0;
        const uint32_t a1 = s1 * k0_1;
        q_out[0] = a0 & 0x0F0F0F0Fu;
        q_out[1] = (a0 >> 4) & 0x0F0F0F0Fu;
        q_out[2] = a1 & 0x0F0F0F0Fu;
        q_out[3] = (a1 >> 4) & 0x0F0F0F0Fu;
        return;
    }
    const uint32_t s1 = (code == kMoeFq1p25) ? Fq2AlignC<22>(hi, lo) : Fq2AlignC<20>(hi, lo);
    const uint32_t k1_0 = (r & 1) ? kFq2K1[2] : kFq2K1[0];
    const uint32_t k1_1 = (r & 1) ? kFq2K1[3] : kFq2K1[1];
    q_out[0] = Fq2Q2Word(hi, k0_0);
    q_out[1] = Fq2Q2Word(hi, k1_0);
    q_out[2] = Fq2Q2Word(s1, k0_1);
    q_out[3] = Fq2Q2Word(s1, k1_1);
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

static __device__ __forceinline__ tf_ds_u32x2_t PackBf16x4(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v0)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v1)) << 16);
    const uint32_t hi = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v2)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v3)) << 16);
    return {lo, hi};
}

static __device__ __forceinline__ void Fq2WaveQuantBlock128(
    float v[4], tf_ds_cgptr_t<uint32_t> sign_in, uint32_t col0,
    tf_ds_gptr_t<uint32_t> dst_u32_blk, tf_ds_gptr_t<float> dst_scale, tf_ds_gptr_t<int32_t> dst_sum,
    int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const uint32_t sw = sign_in[col0 >> 5];
    const uint32_t sb = col0 & 31u;
    v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
    v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
    v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
    v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
    tf_ds_wht128(v);
    float lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
        lmax = fmaxf(lmax, fabsf(v[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    const float amax = fmaxf(lmax, 1e-8f);
    const float inv_s = 127.0f / amax;
    uint32_t packed = 0u;
    int32_t lsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv_s)));
        lsum += q;
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * i);
    }
    dst_u32_blk[lane] = packed;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0) {
        *dst_scale = amax / 127.0f;
        *dst_sum = lsum;
    }
}

template <bool Prefill>
static __device__ __forceinline__ void Fq2RouteBlock(
    tf_ds_fitq2_moe_args a, uint32_t s_cnt[512], uint32_t s_off[512],
    uint32_t s_wave_c[16], uint32_t s_wave_g[16]) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t total_slots = a.rows * a.top_k;
    tf_ds_cgptr_t<int32_t> pick = tf_ds_gconst<int32_t>(a.pick);
    tf_ds_gptr_t<int32_t> rows_token = tf_ds_gmut<int32_t>(a.rows_token);
    tf_ds_gptr_t<int32_t> rows_expert = tf_ds_gmut<int32_t>(a.rows_expert);
    tf_ds_gptr_t<int32_t> slot_to_pos = tf_ds_gmut<int32_t>(a.slot_to_pos);
    tf_ds_gptr_t<uint32_t> counters = tf_ds_gmut<uint32_t>(a.counters);

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        slot_to_pos[s] = -1;
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local)
            atomicAdd(&s_cnt[le], 1u);
    }
    __syncthreads();

    const uint32_t cnt = (static_cast<uint32_t>(tid) < a.e_local) ? s_cnt[tid] : 0u;
    const uint32_t chunk = a.max_group;
    const uint32_t ng = (cnt > 0u) ? ((cnt + chunk - 1u) / chunk) : 0u;
    uint32_t scan_c = cnt;
    uint32_t scan_g = ng;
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
    __syncthreads();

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

/* Decode Block-128 grouped row accumulator (wave-uniform code, exact FORMAT.md §2.2 factored-centre).
 * Each K-split owns every KSplit-th Block-128 (8 tiles of 16 weights = 128 elements). */
template <int KSplit, int MaxGroup, bool ContiguousRows>
static __device__ __forceinline__ void Fq2MoeDecAccum(
    uint32_t code_uni, uint32_t w_uni,
    tf_ds_cgptr_t<uint32_t> e_streams,
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    tf_ds_cgptr_t<float> act_scale,
    tf_ds_cgptr_t<int32_t> act_sum,
    const int32_t r_tok[MaxGroup], uint32_t start_pos, int m,
    uint32_t ti, int r, int half_base, uint32_t nt_k, uint32_t n_blk,
    uint32_t ks_uni, float f_acc[MaxGroup], float sum_sc[MaxGroup]) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) {
        f_acc[i] = 0.0f;
        sum_sc[i] = 0.0f;
    }
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k * w_uni;
    const Fq2CodePlan plan = MakeFq2Plan(code_uni, r);
    if (m == 1) {
        const uint32_t row_idx = ContiguousRows ? start_pos : static_cast<uint32_t>(r_tok[0]);
        const uint64_t act_row = static_cast<uint64_t>(row_idx) * nt_k;
        const uint64_t blk_row = static_cast<uint64_t>(row_idx) * n_blk;
        float fa = 0.0f, scs = 0.0f;
#pragma clang loop unroll(disable)
        for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
            int32_t acc = 0;
            const uint32_t tj_base = b << 3;
            tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
            Fq2Raw2 rw_cur = Fq2FetchRaw(tptr, r, plan);
            tf_ds_u32x4_t av_cur = act_v4[act_row + tj_base];
#pragma unroll
            for (uint32_t dt = 0; dt < 8u; ++dt) {
                Fq2Raw2 rw_nxt;
                tf_ds_u32x4_t av_nxt;
                if (dt + 1u < 8u) {
                    rw_nxt = Fq2FetchRaw(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
                    av_nxt = act_v4[act_row + tj_base + dt + 1u];
                }
                uint32_t q[4];
                Fq2MoeDecodeFromRaw(code_uni, rw_cur, plan, r, half_base, q);
                acc = tf_ds_sdot4(q[0], av_cur.x, acc);
                acc = tf_ds_sdot4(q[1], av_cur.y, acc);
                acc = tf_ds_sdot4(q[2], av_cur.z, acc);
                acc = tf_ds_sdot4(q[3], av_cur.w, acc);
                if (dt + 1u < 8u) {
                    rw_cur = rw_nxt;
                    av_cur = av_nxt;
                }
            }
            const float sc = tf_ds_readfirstlane_f32(act_scale[blk_row + b]);
            const float sm = static_cast<float>(__builtin_amdgcn_readfirstlane(act_sum[blk_row + b]));
            fa = fmaf(sc, static_cast<float>(acc), fa);
            scs = fmaf(sc, sm, scs);
        }
        f_acc[0] = fa;
        sum_sc[0] = scs;
        return;
    }

#pragma clang loop unroll(disable)
    for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
        int32_t acc[MaxGroup];
#pragma unroll
        for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
        const uint32_t tj_base = b << 3;
        tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
#pragma clang loop unroll(disable)
        for (uint32_t dt = 0; dt < 8u; ++dt) {
            uint32_t q[4];
            const Fq2Raw2 rw = Fq2FetchRaw(tptr + static_cast<uint64_t>(dt) * w_uni, r, plan);
            Fq2MoeDecodeFromRaw(code_uni, rw, plan, r, half_base, q);
            for (int i = 0; i < m; ++i) {
                const uint32_t row_idx = ContiguousRows
                    ? (start_pos + static_cast<uint32_t>(i))
                    : static_cast<uint32_t>(r_tok[i]);
                const tf_ds_u32x4_t av = act_v4[static_cast<uint64_t>(row_idx) * nt_k + tj_base + dt];
                acc[i] = tf_ds_sdot4(q[0], av.x, acc[i]);
                acc[i] = tf_ds_sdot4(q[1], av.y, acc[i]);
                acc[i] = tf_ds_sdot4(q[2], av.z, acc[i]);
                acc[i] = tf_ds_sdot4(q[3], av.w, acc[i]);
            }
        }
        for (int i = 0; i < m; ++i) {
            const uint32_t row_idx = ContiguousRows
                ? (start_pos + static_cast<uint32_t>(i))
                : static_cast<uint32_t>(r_tok[i]);
            const uint64_t bidx = static_cast<uint64_t>(row_idx) * n_blk + b;
            const float sc = tf_ds_readfirstlane_f32(act_scale[bidx]);
            const float sm = static_cast<float>(__builtin_amdgcn_readfirstlane(act_sum[bidx]));
            f_acc[i] = fmaf(sc, static_cast<float>(acc[i]), f_acc[i]);
            sum_sc[i] = fmaf(sc, sm, sum_sc[i]);
        }
    }
}

template <bool NT, bool Bf16In = false, bool Accumulate = false>
static __device__ __forceinline__ void Fq2CombineBody(tf_ds_fitq2_moe_args a) {
    const uint32_t r = blockIdx.y;
    const uint32_t col4 = blockIdx.x * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t d4 = a.d >> 2;
    if (r >= a.rows || col4 >= d4) return;

    tf_ds_cgptr_t<int32_t> slot_to_pos = tf_ds_gconst<int32_t>(a.slot_to_pos);
    tf_ds_cgptr_t<float> wts = tf_ds_gconst<float>(a.wts);
    tf_ds_gptr_t<tf_ds_f32x4_t> out = tf_ds_gmut<tf_ds_f32x4_t>(a.out);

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
                raw[k] = (pos[k] >= 0) ? down_out[static_cast<uint64_t>(pos[k]) * d4 + col4] : tf_ds_u32x2_t{0u, 0u};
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
                v[k] = (pos[k] >= 0) ? down_out[static_cast<uint64_t>(pos[k]) * d4 + col4] : tf_ds_f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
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
                    const tf_ds_u32x2_t raw = tf_ds_gconst<tf_ds_u32x2_t>(a.down_out)[static_cast<uint64_t>(pos) * d4 + col4];
                    acc[0] = fmaf(w, __uint_as_float(raw.x << 16), acc[0]);
                    acc[1] = fmaf(w, __uint_as_float(raw.x & 0xFFFF0000u), acc[1]);
                    acc[2] = fmaf(w, __uint_as_float(raw.y << 16), acc[2]);
                    acc[3] = fmaf(w, __uint_as_float(raw.y & 0xFFFF0000u), acc[3]);
                } else {
                    const tf_ds_f32x4_t v = tf_ds_gconst<tf_ds_f32x4_t>(a.down_out)[static_cast<uint64_t>(pos) * d4 + col4];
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

template <bool Bf16Out>
static __device__ __forceinline__ void Fq2DownPreBody(tf_ds_fitq2_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 3;   // 0..1 (32 tokens = 2 tok-tiles per M-wave)
    const int wn = wave & 7;    // 0..7 (16 cols per N-wave -> 128 cols)
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * 64u);
    const int m_rows = min(64, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.dn_code);
    const uint32_t w_tile = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.dn_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.dn_centre);
    const uint64_t e_off = dsc.dn_word_off;

    const uint32_t nt_k = a.inter >> 4;
    const uint32_t n_blk = a.inter >> 7;

    __shared__ union {
        struct {
            int32x4_t b[4][4][16];
            int32x4_t a[4][8][16];
        } k;
        float epi[32][128];
    } sh;
    __shared__ float s_sr[128];

    if (tid < 128) {
        s_sr[tid] = tf_ds_gconst<float>(a.down_s_row)[static_cast<uint64_t>(le) * a.d + blk * 128u + static_cast<uint32_t>(tid)];
    }
    __syncthreads();

    const uint32_t hw = static_cast<uint32_t>(tid >> 4);
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 2;  // 0..127 (only < 64 active)
    const uint32_t dt_ld = static_cast<uint32_t>(tid) & 3u;
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);

    tf_ds_cgptr_t<uint32_t> row_w = tf_ds_gconst<uint32_t>(a.down_streams) + e_off +
                                    static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);

    float f_acc[2][8];
    float sum_sc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) f_acc[j][l] = 0.0f;

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(2, max(0, live_tok_tiles - wm * 2));
    const Fq2CodePlan plan = MakeFq2Plan(code, sub_lane);

    // Software-pipelined BK=64 loop (2 halves per Block-128): fetch next half BEFORE WMMA to overlap DRAM+WMMA!
    const uint32_t total_steps = n_blk << 1;
    Fq2Raw2 rw = Fq2FetchRaw(row_w + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan);
    int32x4_t rx = (m_ld < 64u && v_mld)
        ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(m_ld)) * nt_k + dt_ld]
        : int32x4_t{0, 0, 0, 0};

    int32x8_t blk_acc[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
    for (uint32_t step = 0; step < total_steps; ++step) {
        if (m_ld < 64u) {
            sh.k.b[dt_ld][m_ld >> 4][(m_ld & 15u) ^ (dt_ld << 1)] = rx;
        }
        uint32_t qw[4];
        Fq2MoeDecodeFromRaw(code, rw, plan, sub_lane, half_base, qw);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
        __syncthreads();

        if (step + 1u < total_steps) {
            const uint32_t tj_n = (step + 1u) << 2;
            rw = Fq2FetchRaw(row_w + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
            rx = (m_ld < 64u && v_mld)
                ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(m_ld)) * nt_k + tj_n + dt_ld]
                : int32x4_t{0, 0, 0, 0};
        }

        if (my_tiles > 0) {
            const int jb = wm * 2;
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const int32x4_t a_v = sh.k.a[d][wn][sub_lane];
                const int32x4_t b0 = sh.k.b[d][jb + 0][sl];
                const int32x4_t b1 = (my_tiles > 1) ? sh.k.b[d][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                __builtin_amdgcn_sched_barrier(0);
                blk_acc[0] = tf_ds_wmma_i8(a_v, b0, blk_acc[0]);
                if (my_tiles > 1)
                    blk_acc[1] = tf_ds_wmma_i8(a_v, b1, blk_acc[1]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if ((step & 1u) == 1u) {
            const uint32_t b = step >> 1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ml = wm * 32 + j * 16 + sub_lane;
                if (ml < m_rows) {
                    const uint64_t bidx = static_cast<uint64_t>(row0 + ml) * n_blk + b;
                    const float sc = act_sc[bidx];
                    sum_sc[j] = fmaf(sc, static_cast<float>(act_sm[bidx]), sum_sc[j]);
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        f_acc[j][l] = fmaf(sc, static_cast<float>(blk_acc[j][l]), f_acc[j][l]);
                    }
                }
                blk_acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        __syncthreads();
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                   static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ml = wm * 32 + j * 16 + sub_lane;
        if (ml < m_rows) {
            const int epi_r = wm * 16 + sub_lane;
            const int sw_epi = (epi_r & 7) << 2;
            float* dst = sh.epi[epi_r];
            const float ct = centre * sum_sc[j];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int rl = wn * 16 + 2 * l + half_id;
                dst[rl ^ sw_epi] = (f_acc[j][l] - ct) * unit * s_sr[rl];
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int epi_r = wave * 2 + u;
            const int out_ml = (epi_r >> 4) * 32 + j * 16 + (epi_r & 15);
            if (out_ml < m_rows) {
                float v[4];
                UnrotateOut128Reg(sh.epi[epi_r], os_e, blk * 128u, lane, v, epi_r & 7);
                const uint64_t out_base = static_cast<uint64_t>(row0 + out_ml) * a.d + blk * 128u;
                if constexpr (Bf16Out) {
                    const tf_ds_u32x2_t p = PackBf16x4(v[0], v[1], v[2], v[3]);
                    reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(tf_ds_gmut<uint16_t>(a.down_out) + out_base)[lane] = p;
                } else {
                    const tf_ds_f32x4_t p = {v[0], v[1], v[2], v[3]};
                    reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.down_out) + out_base)[lane] = p;
                }
            }
        }
        if (j + 1 < 2) __syncthreads();
    }
}

} // namespace

/* 1. Zero-LDS Wave32 Block-128 Input Rotation + A8 Quantization on BF16 x [rows, d] (shared gu_sign_in).
 * Grid: (rows, 1, 1), Block: 256 (8 waves, 0 B LDS, 0 barriers). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_rot_in_b128(tf_ds_fitq2_moe_args a) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blk = a.d >> 7;
    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(a.x) + static_cast<uint64_t>(row) * a.ldx;
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.gu_sign_in);
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(row) * (a.d >> 2);
    tf_ds_gptr_t<float> dst_sc = tf_ds_gmut<float>(a.act_scale) + static_cast<uint64_t>(row) * n_blk;
    tf_ds_gptr_t<int32_t> dst_sm = tf_ds_gmut<int32_t>(a.act_sum) + static_cast<uint64_t>(row) * n_blk;
    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blk; b += 8u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        Fq2WaveQuantBlock128(v, sig, col0, dst_u32 + b * 32u, dst_sc + b, dst_sm + b, lane);
    }
}

/* 1b. Fused Zero-LDS Block-128 Input Rotation + Decode Routing in 1 launch (rows + 1 blocks, Block: 512). */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_rot_in_route_b128(tf_ds_fitq2_moe_args a) {
    const uint32_t bid = blockIdx.x;
    if (bid > a.rows) return;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_g[16];
    if (bid == a.rows) {
        Fq2RouteBlock<false>(a, s_cnt, s_off, s_wave_c, s_wave_g);
        return;
    }
    const int tid = threadIdx.x;
    if (tid >= 256) return;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t n_blk = a.d >> 7;
    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(a.x) + static_cast<uint64_t>(bid) * a.ldx;
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.gu_sign_in);
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(bid) * (a.d >> 2);
    tf_ds_gptr_t<float> dst_sc = tf_ds_gmut<float>(a.act_scale) + static_cast<uint64_t>(bid) * n_blk;
    tf_ds_gptr_t<int32_t> dst_sm = tf_ds_gmut<int32_t>(a.act_sum) + static_cast<uint64_t>(bid) * n_blk;
    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blk; b += 8u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        Fq2WaveQuantBlock128(v, sig, col0, dst_u32 + b * 32u, dst_sc + b, dst_sm + b, lane);
    }
}

/* 2. Zero-LDS Wave32 Block-128 Mid Rotation + A8 Quantization on compacted FP32 mid [total_active, inter].
 * Grid: (max_slots, 1, 1), Block: 288 (9 waves; 1 iter for TP2 inter=1152, 2 iters for EP2 inter=2304). */
extern "C" __global__ void __launch_bounds__(288) tf_ds_fq2_moe_rot_mid_b128(tf_ds_fitq2_moe_args a) {
    const uint32_t total_active = tf_ds_gconst<uint32_t>(a.counters)[1];
    const uint32_t pos = blockIdx.x;
    if (pos >= total_active) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t inter = a.inter;
    const uint32_t n_blk = inter >> 7;
    const uint32_t sig_stride = inter >> 5;
    const int32_t le = tf_ds_gconst<int32_t>(a.rows_expert)[pos];
    tf_ds_cgptr_t<tf_ds_f32x4_t> x_row4 = tf_ds_gconst<tf_ds_f32x4_t>(a.mid) +
                                          static_cast<uint64_t>(pos) * (inter >> 2);
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.down_sign_in) + static_cast<uint64_t>(le) * sig_stride;
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(pos) * (inter >> 2);
    tf_ds_gptr_t<float> dst_sc = tf_ds_gmut<float>(a.act_scale) + static_cast<uint64_t>(pos) * n_blk;
    tf_ds_gptr_t<int32_t> dst_sm = tf_ds_gmut<int32_t>(a.act_sum) + static_cast<uint64_t>(pos) * n_blk;
    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blk; b += 9u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        const tf_ds_f32x4_t f = x_row4[col0 >> 2];
        float v[4] = {f[0], f[1], f[2], f[3]};
        Fq2WaveQuantBlock128(v, sig, col0, dst_u32 + b * 32u, dst_sc + b, dst_sm + b, lane);
    }
}

/* 3. Decode Routing & Compaction. Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_dec_route(tf_ds_fitq2_moe_args a) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_g[16];
    Fq2RouteBlock<false>(a, s_cnt, s_off, s_wave_c, s_wave_g);
}

/* 4. Prefill Routing & 64-Row Tile Builder. Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_pre_route(tf_ds_fitq2_moe_args a) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_t[16];
    Fq2RouteBlock<true>(a, s_cnt, s_off, s_wave_c, s_wave_t);
}

/* 5. Grouped Decode Gate+Up 128-row KSplit4 2-Pass (FITQ 2.0 mixed-code, Block-128 A8, FP32 s_row).
 * Grid: (inter / 128, max_slots, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_gateup_dec(tf_ds_fitq2_moe_args a) {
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

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.gu_code);
    const uint32_t w_tile = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.gu_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.gu_centre);
    const uint64_t e_off = dsc.gu_word_off;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t n_blk = a.d >> 7;

    __shared__ float s_y[2][kMaxGroup][128];
    __shared__ float s_tmp[3][kMaxGroup][128];
    __shared__ float s_ct[3][kMaxGroup];
    __shared__ int32_t s_tok[kMaxGroup];

    if (tid < m) {
        s_tok[tid] = tf_ds_gconst<int32_t>(a.rows_token)[start + static_cast<uint32_t>(tid)];
    }
    __syncthreads();

    int32_t r_tok[kMaxGroup];
#pragma unroll
    for (int i = 0; i < kMaxGroup; ++i)
        r_tok[i] = (i < m) ? __builtin_amdgcn_readfirstlane(s_tok[i]) : 0;

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti_base = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = lane & 16;

#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        float f_acc[kMaxGroup];
        float sum_sc[kMaxGroup];
        Fq2MoeDecAccum<4, kMaxGroup, false>(
            code, w_tile, e_streams, act_v4, act_sc, act_sm,
            r_tok, 0u, m, ti, r_in_tile, half_base, nt_k, n_blk, ks, f_acc, sum_sc);

        if (ks > 0u) {
            for (int i = 0; i < m; ++i) {
                s_tmp[ks - 1u][i][row_local] = f_acc[i];
                if (row_local == 0) s_ct[ks - 1u][i] = sum_sc[i];
            }
        }
        __syncthreads();
        if (ks == 0u) {
            tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
            const float sr = sr_e[(pass ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)] * unit;
            for (int i = 0; i < m; ++i) {
                const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local];
                const float tot_sc = sum_sc[i] + s_ct[0][i] + s_ct[1][i] + s_ct[2][i];
                s_y[pass][i][row_local] = (tot - centre * tot_sc) * sr;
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

/* 6. Grouped Decode Down 128-row KSplit3 (FITQ 2.0 mixed-code, Block-128 A8, FP32 s_row; exact for 9 & 18 blocks).
 * Grid: (d / 128 = 40, max_slots, 1), Block: 384 (3 K-splits x 128 rows). */
extern "C" __global__ void __launch_bounds__(384) tf_ds_fq2_moe_down_dec(tf_ds_fitq2_moe_args a) {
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

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.dn_code);
    const uint32_t w_tile = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.dn_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.dn_centre);
    const uint64_t e_off = dsc.dn_word_off;

    const uint32_t nt_k = a.inter >> 4;
    const uint32_t n_blk = a.inter >> 7;

    __shared__ float s_y[kMaxGroup][128];
    __shared__ float s_tmp[2][kMaxGroup][128];
    __shared__ float s_ct[2][kMaxGroup];

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.down_streams) + e_off;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = lane & 16;

    int32_t dummy_tok[kMaxGroup];
    float f_acc[kMaxGroup];
    float sum_sc[kMaxGroup];
    Fq2MoeDecAccum<3, kMaxGroup, true>(
        code, w_tile, e_streams, act_v4, act_sc, act_sm,
        dummy_tok, start, m, ti, r_in_tile, half_base, nt_k, n_blk, ks, f_acc, sum_sc);

    if (ks > 0u) {
        for (int i = 0; i < m; ++i) {
            s_tmp[ks - 1u][i][row_local] = f_acc[i];
            if (row_local == 0) s_ct[ks - 1u][i] = sum_sc[i];
        }
    }
    __syncthreads();

    if (ks == 0u) {
        tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        const float sr = sr_e[blk * 128u + static_cast<uint32_t>(row_local)] * unit;
        for (int i = 0; i < m; ++i) {
            const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local];
            const float tot_sc = sum_sc[i] + s_ct[0][i] + s_ct[1][i];
            s_y[i][row_local] = (tot - centre * tot_sc) * sr;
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

/* 7. Prefill Compacted Gate+Up 64-token Tile WMMA (2wm x 8wn, M=64, N=128, BK=64 = 2 halves/Block-128, 20 KiB LDS).
 * Exact Block-128 FP32 rescale + factored-centre epilogue + SwiGLU(clamp), software-pipelined, cacheable stores.
 * Grid: (inter / 128, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_gateup_pre(tf_ds_fitq2_moe_args a) {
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
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * 64u);
    const int m_rows = min(64, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.gu_code);
    const uint32_t w_tile = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.gu_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.gu_centre);
    const uint64_t e_off = dsc.gu_word_off;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t n_blk = a.d >> 7;

    __shared__ union {
        struct {
            int32x4_t b[8][4][16];  // 8,192 B: full Block-128 activations (shared by Gate & Up!)
            int32x4_t a[4][8][16];  // 8,192 B: half-block weights (reused Gate0/1, Up0/1 -> -16 VGPR & -5.4 KiB LDS!)
        } k;
        float epi[2][16][128];      // 16,384 B
    } sh;
    __shared__ int32_t s_tok[64];
    __shared__ float s_sr[256];

    if (tid < 64) {
        s_tok[tid] = (tid < m_rows) ? tf_ds_gconst<int32_t>(a.rows_token)[row0 + tid] : 0;
    }
    if (tid < 256) {
        tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
        const uint32_t row_off = (tid < 128)
            ? (blk * 128u + static_cast<uint32_t>(tid))
            : (half_n + blk * 128u + static_cast<uint32_t>(tid - 128));
        s_sr[tid] = sr_e[row_off];
    }
    __syncthreads();

    const uint32_t hw = static_cast<uint32_t>(tid >> 4);
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 3;  // 0..63 (all 512 threads load 64x8 = 512 tiles!)
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 7u;  // 0..7
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);
    const int32_t tok_mld = s_tok[m_ld];

    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
    tf_ds_cgptr_t<uint32_t> row_g = e_streams + static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
    tf_ds_cgptr_t<uint32_t> row_u = e_streams + static_cast<uint64_t>((half_n >> 4) + blk * 8u + dec_ti) * nt_k * w_tile;
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);

    float fg[2][8], fu[2][8];
    float sum_sc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            fg[j][l] = 0.0f;
            fu[j][l] = 0.0f;
        }

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(2, max(0, live_tok_tiles - wm * 2));
    const Fq2CodePlan plan = MakeFq2Plan(code, sub_lane);

    // 4-stage software-pipelined Block-128 loop (Gate0 -> Gate1 -> Up0 -> Up1):
    // single blk_acc[2] (-16 VGPR), single Fq2Raw2 rw (-2 VGPR), single sh.k.a (-8 KiB LDS)!
    Fq2Raw2 rw = Fq2FetchRaw(row_g + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan);
    int32x4_t rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + dt_b] : int32x4_t{0, 0, 0, 0};

    auto run_half_wmma = [&](uint32_t d_off, int32x8_t acc[2]) {
        if (my_tiles > 0) {
            const int jb = wm * 2;
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t db = d_off + d;
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ db;
                const int32x4_t a_v = sh.k.a[d][wn][sub_lane];
                const int32x4_t b0 = sh.k.b[db][jb + 0][sl];
                const int32x4_t b1 = (my_tiles > 1) ? sh.k.b[db][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                __builtin_amdgcn_sched_barrier(0);
                acc[0] = tf_ds_wmma_i8(a_v, b0, acc[0]);
                if (my_tiles > 1) acc[1] = tf_ds_wmma_i8(a_v, b1, acc[1]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    for (uint32_t b = 0; b < n_blk; ++b) {
        const uint32_t tj0 = b << 3;
        sh.k.b[dt_b][m_ld >> 4][(m_ld & 15u) ^ dt_b] = rx;

        // Stage 0: Gate half 0
        uint32_t q[4];
        Fq2MoeDecodeFromRaw(code, rw, plan, sub_lane, half_base, q);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
        __syncthreads();
        rw = Fq2FetchRaw(row_g + static_cast<uint64_t>(tj0 + 4u + dec_dt) * w_tile, sub_lane, plan);
        int32x8_t blk_acc[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
        run_half_wmma(0u, blk_acc);
        __syncthreads();

        // Stage 1: Gate half 1 + rescale into fg & sum_sc
        Fq2MoeDecodeFromRaw(code, rw, plan, sub_lane, half_base, q);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
        __syncthreads();
        rw = Fq2FetchRaw(row_u + static_cast<uint64_t>(tj0 + dec_dt) * w_tile, sub_lane, plan);
        run_half_wmma(4u, blk_acc);
        float sc_b[2] = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ml = wm * 32 + j * 16 + sub_lane;
            if (ml < m_rows) {
                const uint64_t bidx = static_cast<uint64_t>(s_tok[ml]) * n_blk + b;
                sc_b[j] = act_sc[bidx];
                sum_sc[j] = fmaf(sc_b[j], static_cast<float>(act_sm[bidx]), sum_sc[j]);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    fg[j][l] = fmaf(sc_b[j], static_cast<float>(blk_acc[j][l]), fg[j][l]);
                }
            }
            blk_acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        __syncthreads();

        // Stage 2: Up half 0
        Fq2MoeDecodeFromRaw(code, rw, plan, sub_lane, half_base, q);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
        __syncthreads();
        rw = Fq2FetchRaw(row_u + static_cast<uint64_t>(tj0 + 4u + dec_dt) * w_tile, sub_lane, plan);
        run_half_wmma(0u, blk_acc);
        __syncthreads();

        // Stage 3: Up half 1 + prefetch next Block-128 Gate0 & Act + rescale into fu
        Fq2MoeDecodeFromRaw(code, rw, plan, sub_lane, half_base, q);
        sh.k.a[dec_dt][dec_ti][sub_lane] = {
            static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
        __syncthreads();
        if (b + 1u < n_blk) {
            const uint32_t tj_n = (b + 1u) << 3;
            rw = Fq2FetchRaw(row_g + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
            rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + tj_n + dt_b] : int32x4_t{0, 0, 0, 0};
        }
        run_half_wmma(4u, blk_acc);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ml = wm * 32 + j * 16 + sub_lane;
            if (ml < m_rows) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    fu[j][l] = fmaf(sc_b[j], static_cast<float>(blk_acc[j][l]), fu[j][l]);
                }
            }
        }
        __syncthreads();
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                   static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    tf_ds_gptr_t<float> mid = tf_ds_gmut<float>(a.mid);

    for (int wm_p = 0; wm_p < 2; ++wm_p) {
        if (wm_p == 1 && m_rows <= 32) break;
        const int wm_base = wm_p * 32;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int base_m = wm_base + j * 16;
            if (base_m >= m_rows) break;
            const int n_grp = min(16, m_rows - base_m);
            if (wm == wm_p && sub_lane < n_grp) {
                const float ct = centre * sum_sc[j];
                const int sw_epi = (sub_lane & 7) << 2;
                float* dg = sh.epi[0][sub_lane];
                float* du = sh.epi[1][sub_lane];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int rl = wn * 16 + 2 * l + half_id;
                    dg[rl ^ sw_epi] = (fg[j][l] - ct) * unit * s_sr[rl];
                    du[rl ^ sw_epi] = (fu[j][l] - ct) * unit * s_sr[128 + rl];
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
                reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(mid + out_base)[lane] = out_v;
            }
            if (base_m + 16 < m_rows) __syncthreads();
        }
    }
}

/* 8. Prefill Compacted Down 64-token Tile WMMA (FP32 and BF16 down_out).
 * Grid: (d / 128 = 40, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_down_pre(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<false>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_down_pre_bf16(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<true>(a);
}

/* 9. Weighted Combine (FP32, FP32 accumulate, BF16). Grid: (((d/4)+255)/256, rows, 1), Block: 256. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_combine(tf_ds_fitq2_moe_args a) {
    if (a.rows > 256u) Fq2CombineBody<true, false, false>(a);
    else Fq2CombineBody<false, false, false>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_combine_add(tf_ds_fitq2_moe_args a) {
    if (a.rows > 256u) Fq2CombineBody<true, false, true>(a);
    else Fq2CombineBody<false, false, true>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_combine_bf16(tf_ds_fitq2_moe_args a) {
    if (a.rows > 256u) Fq2CombineBody<true, true, false>(a);
    else Fq2CombineBody<false, true, false>(a);
}
