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
    return tf_ds_alignbit(hi, lo, sh);
}

template <int Sh>
static __device__ __forceinline__ uint32_t Fq2AlignC(uint32_t hi, uint32_t lo) {
    return tf_ds_alignbit_c<Sh>(hi, lo);
}

static __device__ __forceinline__ uint32_t Fq2Q2Word(uint32_t x, uint32_t k) {
    return tf_ds_fq2_q2_word(x, k);
}

static __device__ __forceinline__ uint32_t Fq2Q3Phase(uint32_t x, int ph) {
    return tf_ds_fq2_coarse_q3(x, ph);
}

struct Fq2Raw2 {
    uint32_t w0, w1;
};

struct Fq2CodePlan {
    uint32_t sh012_rsh; // wi | (wi1 << 8) | (wi2 << 16) | (rsh << 24)
    uint32_t load_cfg;  // bit0: has_w0, bit1: has_w1, bits 8..15: w1_off
};

/* Compact loop-invariant per-lane tile-fetch & shuffle plan computed ONCE before K-loop.
 * Table-driven (zero 10-way switch, zero integer modulo since 0 <= r*stride + bias < 2*mod for all 10 codes!)
 * prevents LLVM from speculatively if-converting all 10 cases and spilling VGPRs across loops. */
static __device__ __forceinline__ Fq2CodePlan MakeFq2Plan(uint32_t code, int r) {
    struct PlanMeta {
        uint32_t p0; // w0_lim | (w1_off << 8) | (w1_lim << 16) | (nw << 24)
        uint32_t p1; // stride | (bias << 8) | (mod << 20)
    };
    constexpr auto P0 = [](uint32_t w0, uint32_t w1o, uint32_t w1, uint32_t nw) constexpr -> uint32_t {
        return w0 | (w1o << 8) | (w1 << 16) | (nw << 24);
    };
    constexpr auto P1 = [](uint32_t st, uint32_t bi, uint32_t md) constexpr -> uint32_t {
        return st | (bi << 8) | (md << 20);
    };
    static constexpr PlanMeta kTab[11] = {
        {P0(16u, 16u, 16u, 16u), P1(0u, 0u, 32u)},    // 0: unused
        {P0( 6u, 16u,  0u,  6u), P1(12u, 172u, 192u)}, // 1: fq0p75
        {P0( 8u, 16u,  0u,  8u), P1(16u, 232u, 256u)}, // 2: fq1
        {P0(10u, 16u,  0u, 10u), P1(20u, 298u, 320u)}, // 3: fq1p25
        {P0(12u, 16u,  0u, 12u), P1(24u, 364u, 384u)}, // 4: fq1p5
        {P0(14u, 16u,  0u, 14u), P1(28u, 423u, 448u)}, // 5: fq1p75
        {P0(16u, 16u,  0u, 16u), P1( 0u,   0u,  32u)}, // 6: fq2
        {P0(16u, 16u,  4u, 20u), P1(40u, 618u, 640u)}, // 7: fq2p5
        {P0(16u, 16u,  8u, 16u), P1( 0u,   0u,  32u)}, // 8: fq3
        {P0(12u, 12u, 16u, 12u), P1(24u, 366u, 384u)}, // 9: fq3p5
        {P0(16u, 16u, 16u, 16u), P1( 0u,   0u,  32u)}, // 10: fq4
    };
    const uint32_t idx = (code <= 10u) ? code : 10u;
    const uint32_t p0 = __builtin_amdgcn_readfirstlane(kTab[idx].p0);
    const uint32_t p1 = __builtin_amdgcn_readfirstlane(kTab[idx].p1);
    const uint32_t ru = static_cast<uint32_t>(r);
    const uint32_t w0_lim = p0 & 255u;
    const uint32_t w1_off = (p0 >> 8) & 255u;
    const uint32_t w1_lim = (p0 >> 16) & 255u;
    const uint32_t nw = p0 >> 24;
    const uint32_t stride = p1 & 255u;
    const uint32_t bias = (p1 >> 8) & 4095u;
    const uint32_t mod = p1 >> 20;
    uint32_t s0 = ru * stride + bias;
    if (s0 >= mod) s0 -= mod;
    const uint32_t wi = s0 >> 5;
    const uint32_t rsh = (32u - (s0 & 31u)) & 31u;
    const uint32_t wi1 = (wi + 1u >= nw) ? (wi + 1u - nw) : (wi + 1u);
    const uint32_t wi2 = (wi + 2u >= nw) ? (wi + 2u - nw) : (wi + 2u);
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

template <uint32_t Code>
static __device__ __forceinline__ uint32_t Fq2TileWordsC(uint32_t code) {
    if constexpr (Code == kMoeFq3p5) return 28u;
    else if constexpr (Code == kMoeFq3) return 24u;
    else if constexpr (Code == kMoeFq4) return 32u;
    else if constexpr (Code == kMoeFq2) return 16u;
    else return Fq2MoeTileWords(code);
}

template <uint32_t Code>
static __device__ __forceinline__ Fq2CodePlan MakeFq2PlanC(uint32_t code, int r) {
    if constexpr (Code == kMoeFq3p5) {
        const uint32_t ru = static_cast<uint32_t>(r);
        uint32_t s0 = ru * 24u + 366u;
        if (s0 >= 384u) s0 -= 384u;
        const uint32_t wi = s0 >> 5;
        const uint32_t rsh = (32u - (s0 & 31u)) & 31u;
        const uint32_t wi1 = (wi + 1u >= 12u) ? (wi - 11u) : (wi + 1u);
        const uint32_t wi2 = (wi + 2u >= 12u) ? (wi - 10u) : (wi + 2u);
        return {wi | (wi1 << 8) | (wi2 << 16) | (rsh << 24), 0u};
    } else if constexpr (Code == kMoeFq3 || Code == kMoeFq4 || Code == kMoeFq2) {
        return {0u, 0u};
    } else {
        return MakeFq2Plan(code, r);
    }
}

template <uint32_t Code>
static __device__ __forceinline__ Fq2Raw2 Fq2FetchRawC(
    tf_ds_cgptr_t<uint32_t> tile, int r, Fq2CodePlan plan) {
    if constexpr (Code == kMoeFq3p5) {
        return {(r < 12) ? tile[r] : 0u, tile[12 + r]};
    } else if constexpr (Code == kMoeFq3) {
        return {tile[r], (r < 8) ? tile[16 + r] : 0u};
    } else if constexpr (Code == kMoeFq4) {
        return {tile[r], tile[16 + r]};
    } else if constexpr (Code == kMoeFq2) {
        return {tile[r], 0u};
    } else {
        return Fq2FetchRaw(tile, r, plan);
    }
}

static __device__ __forceinline__ void Fq2MoeDecodeFromRaw(
    uint32_t code, Fq2Raw2 raw, Fq2CodePlan plan, int r, int half_base, uint32_t q_out[4]);

/* Compile-time specialized 16x16 FITQ 2.0 tile decoder (Code=0 falls back to generic mixed-code decoder). */
template <uint32_t Code>
static __device__ __forceinline__ void Fq2MoeDecodeFromRawC(
    uint32_t code, Fq2Raw2 raw, Fq2CodePlan plan, int r, int half_base, uint32_t q_out[4]) {
    if constexpr (Code == kMoeFq3p5) {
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
    } else if constexpr (Code == kMoeFq3) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t wf = __shfl(raw.w1, half_base | (r >> 1), 32);
        const uint32_t wf_r = (r & 1) ? (wf >> 4) : wf;
        q_out[0] = Fq2Q2Word(Fq2AlignC<24>(wm1, raw.w0), kFq2K0[0]) + ((wf_r & 0x01010101u) << 3);
        q_out[1] = Fq2Q2Word(Fq2AlignC<16>(wm1, raw.w0), kFq2K0[1]) + (((wf_r >> 1) & 0x01010101u) << 3);
        q_out[2] = Fq2Q2Word(Fq2AlignC<8>(wm1, raw.w0), kFq2K0[2])  + (((wf_r >> 2) & 0x01010101u) << 3);
        q_out[3] = Fq2Q2Word(raw.w0, kFq2K0[3])                      + (((wf_r >> 3) & 0x01010101u) << 3);
        return;
    } else if constexpr (Code == kMoeFq4) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        q_out[0] = Fq2Q3Phase(Fq2AlignC<24>(wm1, raw.w0), 0) + ((raw.w1 << 2) & 0x0C0C0C0Cu);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<16>(wm1, raw.w0), 1) + (raw.w1 & 0x0C0C0C0Cu);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<8>(wm1, raw.w0), 2)  + ((raw.w1 >> 2) & 0x0C0C0C0Cu);
        q_out[3] = Fq2Q3Phase(raw.w0, 3)                      + ((raw.w1 >> 4) & 0x0C0C0C0Cu);
        return;
    } else if constexpr (Code == kMoeFq2) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        q_out[0] = Fq2Q3Phase(Fq2AlignC<24>(wm1, raw.w0), 0);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<16>(wm1, raw.w0), 1);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<8>(wm1, raw.w0), 2);
        q_out[3] = Fq2Q3Phase(raw.w0, 3);
        return;
    } else {
        Fq2MoeDecodeFromRaw(code, raw, plan, r, half_base, q_out);
    }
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
    return tf_ds_pack_bf16x4(v0, v1, v2, v3);
}

static __device__ __forceinline__ void Fq2WaveQuantBlock128(
    float v[4], tf_ds_cgptr_t<uint32_t> sign_in, uint32_t col0,
    tf_ds_gptr_t<uint32_t> dst_u32_blk, tf_ds_gptr_t<float> dst_scale, tf_ds_gptr_t<int32_t> dst_sum,
    int lane) {
    tf_ds_wave_rot_quant_b128(v, sign_in, col0, dst_u32_blk, dst_scale, dst_sum, lane);
}

/* Packed Block-128 rotated A8 layout inside `a.mid` (eliminates FP32 mid DRAM roundtrip & rot_mid launch). */
struct Fq2MidA8 {
    uint64_t i8_addr;
    uint64_t sc_addr;
    uint64_t sm_addr;
};

static __device__ __forceinline__ Fq2MidA8 Fq2MidA8Layout(const tf_ds_fitq2_moe_args& a) {
    const uint64_t slots = static_cast<uint64_t>(a.rows) * a.top_k;
    const uint64_t i8_bytes = (slots * a.inter + 255ULL) & ~255ULL;
    const uint64_t sc_bytes = (slots * (a.inter >> 7) * 4ULL + 255ULL) & ~255ULL;
    return {a.mid, a.mid + i8_bytes, a.mid + i8_bytes + sc_bytes};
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

/* Wave-parallel Block-128 act_scale * act_sum reduction (0-bit row-invariant across m = 1..8). */
static __device__ __forceinline__ float Fq2WaveTotSc(
    tf_ds_cgptr_t<float> act_sc, tf_ds_cgptr_t<int32_t> act_sm,
    uint32_t row_idx, uint32_t n_blk, int lane) {
    const uint64_t base = static_cast<uint64_t>(row_idx) * n_blk;
    float acc = 0.0f;
    for (uint32_t b = static_cast<uint32_t>(lane); b < n_blk; b += 32u) {
        acc = fmaf(act_sc[base + b], static_cast<float>(act_sm[base + b]), acc);
    }
    return tf_ds_wave_sum(acc);
}

/* Decode Block-128 grouped row accumulator (wave-uniform code, 2x software-pipelined across all m = 1..8).
 * Each K-split owns every KSplit-th Block-128 (8 tiles of 16 weights = 128 elements).
 * Factored-centre sum_sc is computed once outside the K-loop via Fq2WaveTotSc (-8 VGPRs, zero in-loop act_sum).
 * Passing `rows_token` pointer instead of an 8-element SGPR array eliminates SGPR->VGPR spills on gateup_dec! */
template <int KSplit, int MaxGroup, bool ContiguousRows, uint32_t Code>
static __device__ __forceinline__ void Fq2MoeDecAccum(
    uint32_t code_uni, uint32_t w_uni_rt,
    tf_ds_cgptr_t<uint32_t> e_streams,
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    tf_ds_cgptr_t<float> act_scale,
    tf_ds_cgptr_t<int32_t> rows_token, uint32_t start_pos, int m,
    uint32_t ti, int r, int half_base, uint32_t nt_k, uint32_t n_blk,
    uint32_t ks_uni, float f_acc[MaxGroup]) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) f_acc[i] = 0.0f;
    const uint32_t w_uni = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_uni_rt;
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k * w_uni;
    const Fq2CodePlan plan = MakeFq2PlanC<Code>(code_uni, r);
    auto rowAt = [&](int i) -> uint32_t {
        if constexpr (ContiguousRows) return start_pos + static_cast<uint32_t>(i);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(rows_token[start_pos + static_cast<uint32_t>(i)]));
    };
    if (m == 1) {
        const uint32_t row_idx = rowAt(0);
        const uint64_t act_row = static_cast<uint64_t>(row_idx) * nt_k;
        const uint64_t blk_row = static_cast<uint64_t>(row_idx) * n_blk;
        float fa = 0.0f;
#pragma clang loop unroll(disable)
        for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
            int32_t acc = 0;
            const uint32_t tj_base = b << 3;
            tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
            Fq2Raw2 rw_cur = Fq2FetchRawC<Code>(tptr, r, plan);
            tf_ds_u32x4_t av_cur = act_v4[act_row + tj_base];
#pragma clang loop unroll(disable)
            for (uint32_t dt = 0; dt < 8u; ++dt) {
                Fq2Raw2 rw_nxt;
                tf_ds_u32x4_t av_nxt;
                if (dt + 1u < 8u) {
                    rw_nxt = Fq2FetchRawC<Code>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
                    av_nxt = act_v4[act_row + tj_base + dt + 1u];
                }
                uint32_t q[4];
                Fq2MoeDecodeFromRawC<Code>(code_uni, rw_cur, plan, r, half_base, q);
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
            fa = fmaf(sc, static_cast<float>(acc), fa);
        }
        f_acc[0] = fa;
        return;
    }

    if (m == 2) {
        const uint32_t tok0 = rowAt(0);
        const uint32_t tok1 = rowAt(1);
        const uint64_t act_row0 = static_cast<uint64_t>(tok0) * nt_k;
        const uint64_t act_row1 = static_cast<uint64_t>(tok1) * nt_k;
        const uint64_t blk_row0 = static_cast<uint64_t>(tok0) * n_blk;
        const uint64_t blk_row1 = static_cast<uint64_t>(tok1) * n_blk;
        float fa0 = 0.0f, fa1 = 0.0f;
#pragma clang loop unroll(disable)
        for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
            int32_t acc0 = 0, acc1 = 0;
            const uint32_t tj_base = b << 3;
            tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
            Fq2Raw2 rw_cur = Fq2FetchRawC<Code>(tptr, r, plan);
            tf_ds_u32x4_t av0_cur = act_v4[act_row0 + tj_base];
            tf_ds_u32x4_t av1_cur = act_v4[act_row1 + tj_base];
#pragma clang loop unroll(disable)
            for (uint32_t dt = 0; dt < 8u; ++dt) {
                Fq2Raw2 rw_nxt;
                tf_ds_u32x4_t av0_nxt, av1_nxt;
                if (dt + 1u < 8u) {
                    rw_nxt = Fq2FetchRawC<Code>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
                    av0_nxt = act_v4[act_row0 + tj_base + dt + 1u];
                    av1_nxt = act_v4[act_row1 + tj_base + dt + 1u];
                }
                uint32_t q[4];
                Fq2MoeDecodeFromRawC<Code>(code_uni, rw_cur, plan, r, half_base, q);
                acc0 = tf_ds_sdot4(q[0], av0_cur.x, acc0);
                acc1 = tf_ds_sdot4(q[0], av1_cur.x, acc1);
                acc0 = tf_ds_sdot4(q[1], av0_cur.y, acc0);
                acc1 = tf_ds_sdot4(q[1], av1_cur.y, acc1);
                acc0 = tf_ds_sdot4(q[2], av0_cur.z, acc0);
                acc1 = tf_ds_sdot4(q[2], av1_cur.z, acc1);
                acc0 = tf_ds_sdot4(q[3], av0_cur.w, acc0);
                acc1 = tf_ds_sdot4(q[3], av1_cur.w, acc1);
                if (dt + 1u < 8u) {
                    rw_cur = rw_nxt;
                    av0_cur = av0_nxt;
                    av1_cur = av1_nxt;
                }
            }
            fa0 = fmaf(tf_ds_readfirstlane_f32(act_scale[blk_row0 + b]), static_cast<float>(acc0), fa0);
            fa1 = fmaf(tf_ds_readfirstlane_f32(act_scale[blk_row1 + b]), static_cast<float>(acc1), fa1);
        }
        f_acc[0] = fa0;
        f_acc[1] = fa1;
        return;
    }

#pragma clang loop unroll(disable)
    for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
        int32_t acc[MaxGroup];
#pragma unroll
        for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
        const uint32_t tj_base = b << 3;
        tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
        Fq2Raw2 rw_cur = Fq2FetchRawC<Code>(tptr, r, plan);
#pragma clang loop unroll(disable)
        for (uint32_t dt = 0; dt < 8u; ++dt) {
            Fq2Raw2 rw_nxt;
            if (dt + 1u < 8u) rw_nxt = Fq2FetchRawC<Code>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
            uint32_t q[4];
            Fq2MoeDecodeFromRawC<Code>(code_uni, rw_cur, plan, r, half_base, q);
            const uint32_t tj = tj_base + dt;
            for (int i = 0; i < m; ++i) {
                const tf_ds_u32x4_t av = act_v4[static_cast<uint64_t>(rowAt(i)) * nt_k + tj];
                acc[i] = tf_ds_sdot4(q[0], av.x, acc[i]);
                acc[i] = tf_ds_sdot4(q[1], av.y, acc[i]);
                acc[i] = tf_ds_sdot4(q[2], av.z, acc[i]);
                acc[i] = tf_ds_sdot4(q[3], av.w, acc[i]);
            }
            if (dt + 1u < 8u) rw_cur = rw_nxt;
        }
        for (int i = 0; i < m; ++i) {
            const uint64_t bidx = static_cast<uint64_t>(rowAt(i)) * n_blk + b;
            const float sc = tf_ds_readfirstlane_f32(act_scale[bidx]);
            f_acc[i] = fmaf(sc, static_cast<float>(acc[i]), f_acc[i]);
        }
    }
}

template <int KSplit, int MaxGroup, bool ContiguousRows>
static __device__ __forceinline__ void Fq2MoeDecAccumDispatch(
    uint32_t code_uni, uint32_t w_uni,
    tf_ds_cgptr_t<uint32_t> e_streams,
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    tf_ds_cgptr_t<float> act_scale,
    tf_ds_cgptr_t<int32_t> rows_token, uint32_t start_pos, int m,
    uint32_t ti, int r, int half_base, uint32_t nt_k, uint32_t n_blk,
    uint32_t ks_uni, float f_acc[MaxGroup]) {
    switch (code_uni) {
        case kMoeFq3p5:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq3p5>(
                code_uni, 28u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq3:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq3>(
                code_uni, 24u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq4:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq4>(
                code_uni, 32u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq2:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq2>(
                code_uni, 16u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, nt_k, n_blk, ks_uni, f_acc);
            break;
        default:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, 0u>(
                code_uni, w_uni, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, nt_k, n_blk, ks_uni, f_acc);
            break;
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
                if (pos[k] >= 0) {
                    const uint64_t idx = static_cast<uint64_t>(pos[k]) * d4 + col4;
                    raw[k] = NT ? __builtin_nontemporal_load(&down_out[idx]) : down_out[idx];
                } else {
                    raw[k] = tf_ds_u32x2_t{0u, 0u};
                }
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
            // 2-step pipelined load keeps exact k=0..5 FMA order while halving live VGPRs (132 -> ~56).
            auto ld = [&](int k) -> tf_ds_f32x4_t {
                if (pos[k] < 0) return tf_ds_f32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
                const uint64_t idx = static_cast<uint64_t>(pos[k]) * d4 + col4;
                return NT ? __builtin_nontemporal_load(&down_out[idx]) : down_out[idx];
            };
            tf_ds_f32x4_t v_cur = ld(0);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                tf_ds_f32x4_t v_nxt;
                if (k + 1 < 6) v_nxt = ld(k + 1);
                if (pos[k] >= 0) {
                    acc[0] = fmaf(w[k], v_cur[0], acc[0]);
                    acc[1] = fmaf(w[k], v_cur[1], acc[1]);
                    acc[2] = fmaf(w[k], v_cur[2], acc[2]);
                    acc[3] = fmaf(w[k], v_cur[3], acc[3]);
                }
                if (k + 1 < 6) v_cur = v_nxt;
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

template <int BM, bool Bf16Out>
static __device__ __forceinline__ void Fq2DownPreBody(tf_ds_fitq2_moe_args a) {
    static_assert(BM == 64 || BM == 128);
    constexpr int kWM = BM / 32;
    constexpr int kMTiles = BM / 16;
    constexpr bool kSplitLdDec = (BM == 128);

    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;   // 0..1 (BM=64) or 0..3 (BM=128), 32 tokens = 2 tok-tiles/M-wave
    const int wn = wave & 3;    // 0..3 (32 cols = 2 N-tiles/N-wave -> BN=128, 1.0 WMMA/LDS!)
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * static_cast<uint32_t>(BM));
    const int m_rows = min(BM, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.dn_code);
    const uint32_t w_tile_rt = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.dn_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.dn_centre);
    const uint64_t e_off = dsc.dn_word_off;

    const uint32_t nt_k = a.inter >> 4;
    const uint32_t n_blk = a.inter >> 7;
    const int jb = wm * 2;
    const int nb = wn * 2;

    // BM=64: 12,288 B LDS (5 WGs/WGP, 256T); BM=128: 16,384 B LDS (3/4 WGs/WGP, 512T, split act/weight waves!)
    __shared__ union {
        struct {
            int32x4_t b[2][kMTiles][16];
            int32x4_t a[2][8][16];
        } p[2];
        float epi[16][128];
    } sh;

    const bool act_ld = kSplitLdDec ? (tid < 256) : (tid < 128);
    const bool dec_w = kSplitLdDec ? (tid >= 256) : true;
    const uint32_t hw = static_cast<uint32_t>(kSplitLdDec ? ((tid - 256) >> 4) : (tid >> 4));
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t rm = static_cast<uint32_t>(tid) >> 1;
    const uint32_t dt_ld = static_cast<uint32_t>(tid) & 1u;
    const bool v_rm = act_ld && (static_cast<int>(rm) < m_rows);

    const Fq2MidA8 ma = Fq2MidA8Layout(a);
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(ma.i8_addr);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(ma.sc_addr);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(ma.sm_addr);

    float f_acc[2][2][8];
    float sum_sc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in)
#pragma unroll
            for (int l = 0; l < 8; ++l) f_acc[im][in][l] = 0.0f;

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(2, max(0, live_tok_tiles - wm * 2));
    const uint32_t total_steps = n_blk << 2;

    auto run_loop = [&]<uint32_t Code>() {
        const uint32_t w_tile = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_tile_rt;
        const Fq2CodePlan plan = MakeFq2PlanC<Code>(code, sub_lane);
        tf_ds_cgptr_t<uint32_t> row_w = tf_ds_gconst<uint32_t>(a.down_streams) + e_off +
                                        static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
        Fq2Raw2 rw = dec_w ? Fq2FetchRawC<Code>(row_w + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan)
                           : Fq2Raw2{0u, 0u};
        int32x4_t rx = v_rm
            ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(rm)) * nt_k + dt_ld]
            : int32x4_t{0, 0, 0, 0};

        int32x8_t blk_acc[2][2];
#pragma clang loop unroll(disable)
        for (uint32_t step = 0; step < total_steps; ++step) {
            const int buf = static_cast<int>(step & 1u);
            if (act_ld) sh.p[buf].b[dt_ld][rm >> 4][(rm & 15u) ^ (dt_ld << 2)] = rx;
            if (dec_w) {
                uint32_t qw[4];
                Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, qw);
                sh.p[buf].a[dec_dt][dec_ti][sub_lane] = {
                    static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
            }
            tf_ds_lds_sync();

            if (step + 1u < total_steps) {
                const uint32_t tj_n = (step + 1u) << 1;
                if (dec_w) rw = Fq2FetchRawC<Code>(row_w + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
                if (act_ld) rx = v_rm
                    ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(rm)) * nt_k + tj_n + dt_ld]
                    : int32x4_t{0, 0, 0, 0};
            }

            if ((step & 3u) == 0u) {
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) blk_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            }

            if (my_tiles > 0) {
#pragma unroll
                for (uint32_t d = 0; d < 2u; ++d) {
                    const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 2);
                    const int32x4_t b0 = sh.p[buf].b[d][jb + 0][sl];
                    const int32x4_t b1 = (my_tiles > 1) ? sh.p[buf].b[d][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                    const int32x4_t a0 = sh.p[buf].a[d][nb + 0][sub_lane];
                    __builtin_amdgcn_sched_barrier(0);
                    blk_acc[0][0] = tf_ds_wmma_i8(a0, b0, blk_acc[0][0]);
                    if (my_tiles > 1) blk_acc[1][0] = tf_ds_wmma_i8(a0, b1, blk_acc[1][0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const int32x4_t a1 = sh.p[buf].a[d][nb + 1][sub_lane];
                    __builtin_amdgcn_sched_barrier(0);
                    blk_acc[0][1] = tf_ds_wmma_i8(a1, b0, blk_acc[0][1]);
                    if (my_tiles > 1) blk_acc[1][1] = tf_ds_wmma_i8(a1, b1, blk_acc[1][1]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            if ((step & 3u) == 3u) {
                const uint32_t b = step >> 2;
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
                        const uint64_t bidx = static_cast<uint64_t>(row0 + ml) * n_blk + b;
                        const float sc = act_sc[bidx];
                        sum_sc[im] = fmaf(sc, static_cast<float>(act_sm[bidx]), sum_sc[im]);
#pragma unroll
                        for (int in = 0; in < 2; ++in) {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                f_acc[im][in][l] = fmaf(sc, static_cast<float>(blk_acc[im][in][l]), f_acc[im][in][l]);
                            }
                        }
                    }
                }
            }
        }
    };

    switch (code) {
        case kMoeFq3p5: run_loop.template operator()<kMoeFq3p5>(); break;
        case kMoeFq3:   run_loop.template operator()<kMoeFq3>();   break;
        case kMoeFq4:   run_loop.template operator()<kMoeFq4>();   break;
        default:        run_loop.template operator()<0u>();        break;
    }
    tf_ds_lds_sync();

    tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.down_s_row) + static_cast<uint64_t>(le) * a.d + blk * 128u;
    float sr_reg[2][8];
#pragma unroll
    for (int in = 0; in < 2; ++in) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sr_reg[in][l] = sr_e[(nb + in) * 16 + 2 * l + half_id];
        }
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                   static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);

#pragma unroll
    for (int wm_p = 0; wm_p < kWM; ++wm_p) {
        if (wm_p * 32 >= m_rows) break;
#pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int base_m = wm_p * 32 + im * 16;
            if (base_m >= m_rows) break;
            if (wm == wm_p) {
                const int ml = base_m + sub_lane;
                if (ml < m_rows) {
                    const int sw_epi = (sub_lane & 7) << 2;
                    float* dst = sh.epi[sub_lane];
                    const float ct = centre * sum_sc[im];
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const int rl = (nb + in) * 16 + 2 * l + half_id;
                            dst[rl ^ sw_epi] = (f_acc[im][in][l] - ct) * unit * sr_reg[in][l];
                        }
                    }
                }
            }
            tf_ds_lds_sync();
            if constexpr (BM == 64) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int epi_r = wave * 2 + u;
                    const int out_ml = base_m + epi_r;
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
            } else {
                const int out_ml = base_m + wave;
                if (out_ml < m_rows) {
                    float v[4];
                    UnrotateOut128Reg(sh.epi[wave], os_e, blk * 128u, lane, v, wave & 7);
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
            if (base_m + 16 < m_rows) tf_ds_lds_sync();
        }
    }
}

/* Single-decoder BK=32 ping-pong Gate+Up prefill WMMA (BM=64 256T 16 KiB LDS, BM=128 512T 24 KiB LDS).
 * 1.0 WMMA/LDS (2M x 2N per wave), 1 tf_ds_lds_sync()/step, staggered dead-half sh.k.b writes (zero WAR race!),
 * compile-time code specialization for fq3p5/fq3/fq4 (+ generic fallback), 0-bit exact Block-128 accumulation. */
template <int BM>
static __device__ __forceinline__ void Fq2GateUpPreBody(tf_ds_fitq2_moe_args a) {
    static_assert(BM == 64 || BM == 128);
    constexpr int kWM = BM / 32;
    constexpr int kMTiles = BM / 16;

    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;   // 0..1 (BM=64) or 0..3 (BM=128)
    const int wn = wave & 3;    // 0..3 -> 2 N-tiles/wave -> BN=128, 1.0 WMMA/LDS!
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * static_cast<uint32_t>(BM));
    const int m_rows = min(BM, max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = __builtin_amdgcn_readfirstlane(dsc.gu_code);
    const uint32_t w_tile_rt = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.gu_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.gu_centre);
    const uint64_t e_off = dsc.gu_word_off;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t n_blk = a.d >> 7;
    const int jb = wm * 2;
    const int nb = wn * 2;

    // Exact 16,384 B (BM=64) or 24,576 B (BM=128) LDS; zero s_tok/s_sr LDS overhead!
    __shared__ union {
        struct {
            int32x4_t b[8][kMTiles][16]; // full BM x BK=128 activations (shared by Gate & Up)
            int32x4_t a[2][2][8][16];    // double-buffered ping-pong BN=128 x BK=32 weights
        } k;
        struct {
            float g[16][128];            // 8,192 B
            float u[16][128];            // 8,192 B
        } epi;
    } sh;

    tf_ds_cgptr_t<int32_t> rows_token = tf_ds_gconst<int32_t>(a.rows_token);
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 2; // 0..BM-1 (all threads active!)
    const uint32_t h_idx = static_cast<uint32_t>(tid) & 3u;
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);
    const int32_t tok_mld = v_mld ? rows_token[row0 + static_cast<int32_t>(m_ld)] : 0;

    const bool dec_w = (BM == 64) ? true : (tid < 256);
    const uint32_t hw = static_cast<uint32_t>(tid >> 4);
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;

    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);

    float fg[2][2][8], fu[2][2][8];
    float sum_sc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                fg[im][in][l] = 0.0f;
                fu[im][in][l] = 0.0f;
            }

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const int my_tiles = min(2, max(0, live_tok_tiles - wm * 2));
    const uint32_t total_steps = n_blk << 3;

    // Prologue: load Block-128 #0 activations directly into sh.k.b (step=0 syncs before first WMMA read).
    {
        const int32x4_t r0 = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + h_idx] : int32x4_t{0, 0, 0, 0};
        const int32x4_t r1 = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + 4u + h_idx] : int32x4_t{0, 0, 0, 0};
        sh.k.b[h_idx][m_ld >> 4][(m_ld & 15u) ^ h_idx] = r0;
        sh.k.b[4u + h_idx][m_ld >> 4][(m_ld & 15u) ^ (4u + h_idx)] = r1;
    }

    auto run_loop = [&]<uint32_t Code>() {
        const uint32_t w_tile = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_tile_rt;
        const Fq2CodePlan plan = MakeFq2PlanC<Code>(code, sub_lane);
        tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
        tf_ds_cgptr_t<uint32_t> row_g = e_streams + static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
        const uint64_t up_off = static_cast<uint64_t>(half_n >> 4) * nt_k * w_tile;

        Fq2Raw2 rw = dec_w ? Fq2FetchRawC<Code>(row_g + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan)
                           : Fq2Raw2{0u, 0u};
        // Single prefetched activation vector (rx0 live sub 6->7, rx1 live sub 7->1: never overlap, -4 VGPRs!).
        int32x4_t rx = {0, 0, 0, 0};
        int32x8_t blk_acc[2][2];
        float sc_b[2] = {0.0f, 0.0f};
#pragma clang loop unroll(disable)
        for (uint32_t step = 0; step < total_steps; ++step) {
            const int buf = static_cast<int>(step & 1u);
            const uint32_t sub = step & 7u;
            const uint32_t b = step >> 3;

            if (dec_w) {
                uint32_t qw[4];
                Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, qw);
                sh.k.a[buf][dec_dt][dec_ti][sub_lane] = {
                    static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
            }
            // Staggered dead-half activation writes (1 full barrier gap after last reader -> zero WAR race!)
            if (sub == 7u && b + 1u < n_blk) {
                sh.k.b[h_idx][m_ld >> 4][(m_ld & 15u) ^ h_idx] = rx;
            } else if (sub == 1u && b > 0u) {
                sh.k.b[4u + h_idx][m_ld >> 4][(m_ld & 15u) ^ (4u + h_idx)] = rx;
            }
            tf_ds_lds_sync();

            if (dec_w && step + 1u < total_steps) {
                const uint32_t nstep = step + 1u;
                const uint32_t nb_idx = nstep >> 3;
                const uint32_t nsub = nstep & 7u;
                const uint64_t half_off = (nsub >= 4u) ? up_off : 0ULL;
                const uint32_t tj_n = (nb_idx << 3) + ((nsub & 3u) << 1);
                rw = Fq2FetchRawC<Code>(row_g + half_off + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
            }
            if (sub == 6u && b + 1u < n_blk) {
                rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + ((b + 1u) << 3) + h_idx] : int32x4_t{0, 0, 0, 0};
            } else if (sub == 7u && b + 1u < n_blk) {
                rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + ((b + 1u) << 3) + 4u + h_idx] : int32x4_t{0, 0, 0, 0};
            }

            if ((sub & 3u) == 0u) {
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) blk_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            }

            if (my_tiles > 0) {
                const uint32_t b_base = (sub & 3u) << 1;
#pragma unroll
                for (uint32_t d = 0; d < 2u; ++d) {
                    const uint32_t db = b_base + d;
                    const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ db;
                    const int32x4_t b0 = sh.k.b[db][jb + 0][sl];
                    const int32x4_t b1 = (my_tiles > 1) ? sh.k.b[db][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                    const int32x4_t a0 = sh.k.a[buf][d][nb + 0][sub_lane];
                    __builtin_amdgcn_sched_barrier(0);
                    blk_acc[0][0] = tf_ds_wmma_i8(a0, b0, blk_acc[0][0]);
                    if (my_tiles > 1) blk_acc[1][0] = tf_ds_wmma_i8(a0, b1, blk_acc[1][0]);
                    __builtin_amdgcn_sched_barrier(0);
                    const int32x4_t a1 = sh.k.a[buf][d][nb + 1][sub_lane];
                    __builtin_amdgcn_sched_barrier(0);
                    blk_acc[0][1] = tf_ds_wmma_i8(a1, b0, blk_acc[0][1]);
                    if (my_tiles > 1) blk_acc[1][1] = tf_ds_wmma_i8(a1, b1, blk_acc[1][1]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }

            if (sub == 3u) {
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
                        const uint64_t bidx = static_cast<uint64_t>(rows_token[row0 + ml]) * n_blk + b;
                        sc_b[im] = act_sc[bidx];
                        sum_sc[im] = fmaf(sc_b[im], static_cast<float>(act_sm[bidx]), sum_sc[im]);
#pragma unroll
                        for (int in = 0; in < 2; ++in) {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                fg[im][in][l] = fmaf(sc_b[im], static_cast<float>(blk_acc[im][in][l]), fg[im][in][l]);
                            }
                        }
                    }
                }
            } else if (sub == 7u) {
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
#pragma unroll
                        for (int in = 0; in < 2; ++in) {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                fu[im][in][l] = fmaf(sc_b[im], static_cast<float>(blk_acc[im][in][l]), fu[im][in][l]);
                            }
                        }
                    }
                }
            }
        }
    };

    switch (code) {
        case kMoeFq3p5: run_loop.template operator()<kMoeFq3p5>(); break;
        case kMoeFq3:   run_loop.template operator()<kMoeFq3>();   break;
        case kMoeFq4:   run_loop.template operator()<kMoeFq4>();   break;
        default:        run_loop.template operator()<0u>();        break;
    }
    tf_ds_lds_sync();

    tf_ds_cgptr_t<float> sr_g_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n + blk * 128u;
    tf_ds_cgptr_t<float> sr_u_e = sr_g_e + half_n;

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                   static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    tf_ds_cgptr_t<uint32_t> sig_dn = tf_ds_gconst<uint32_t>(a.down_sign_in) +
                                     static_cast<uint64_t>(le) * (half_n >> 5);
    const Fq2MidA8 ma = Fq2MidA8Layout(a);
    const uint32_t n_mid_blk = half_n >> 7;
    const uint32_t col0 = blk * 128u + static_cast<uint32_t>(lane) * 4u;

#pragma unroll
    for (int wm_p = 0; wm_p < kWM; ++wm_p) {
        if (wm_p * 32 >= m_rows) break;
#pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int base_m = wm_p * 32 + im * 16;
            if (base_m >= m_rows) break;
            if (wm == wm_p) {
                const int ml = base_m + sub_lane;
                if (ml < m_rows) {
                    const int sw_epi = (sub_lane & 7) << 2;
                    const float ct = centre * sum_sc[im];
                    float* dg = sh.epi.g[sub_lane];
                    float* du = sh.epi.u[sub_lane];
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const int rl = (nb + in) * 16 + 2 * l + half_id;
                            dg[rl ^ sw_epi] = (fg[im][in][l] - ct) * unit * sr_g_e[rl];
                            du[rl ^ sw_epi] = (fu[im][in][l] - ct) * unit * sr_u_e[rl];
                        }
                    }
                }
            }
            tf_ds_lds_sync();
            if constexpr (BM == 64) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int epi_r = wave * 2 + u;
                    const int out_ml = base_m + epi_r;
                    if (out_ml < m_rows) {
                        const int sw_w = epi_r & 7;
                        float vg[4], vu[4];
                        UnrotateOut128Reg(sh.epi.g[epi_r], os_e, blk * 128u, lane, vg, sw_w);
                        UnrotateOut128Reg(sh.epi.u[epi_r], os_e, half_n + blk * 128u, lane, vu, sw_w);
                        float v[4] = {
                            tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
                            tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
                            tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
                            tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
                        const uint64_t pos = static_cast<uint64_t>(row0 + out_ml);
                        Fq2WaveQuantBlock128(
                            v, sig_dn, col0,
                            tf_ds_gmut<uint32_t>(ma.i8_addr) + pos * (half_n >> 2) + blk * 32u,
                            tf_ds_gmut<float>(ma.sc_addr) + pos * n_mid_blk + blk,
                            tf_ds_gmut<int32_t>(ma.sm_addr) + pos * n_mid_blk + blk, lane);
                    }
                }
            } else {
                const int out_ml = base_m + wave;
                if (out_ml < m_rows) {
                    const int sw_w = wave & 7;
                    float vg[4], vu[4];
                    UnrotateOut128Reg(sh.epi.g[wave], os_e, blk * 128u, lane, vg, sw_w);
                    UnrotateOut128Reg(sh.epi.u[wave], os_e, half_n + blk * 128u, lane, vu, sw_w);
                    float v[4] = {
                        tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
                        tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
                        tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
                        tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
                    const uint64_t pos = static_cast<uint64_t>(row0 + out_ml);
                    Fq2WaveQuantBlock128(
                        v, sig_dn, col0,
                        tf_ds_gmut<uint32_t>(ma.i8_addr) + pos * (half_n >> 2) + blk * 32u,
                        tf_ds_gmut<float>(ma.sc_addr) + pos * n_mid_blk + blk,
                        tf_ds_gmut<int32_t>(ma.sm_addr) + pos * n_mid_blk + blk, lane);
                }
            }
            if (base_m + 16 < m_rows) tf_ds_lds_sync();
        }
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
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t n_blk = a.d >> 7;
    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(a.x) + static_cast<uint64_t>(bid) * a.ldx;
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.gu_sign_in);
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(bid) * (a.d >> 2);
    tf_ds_gptr_t<float> dst_sc = tf_ds_gmut<float>(a.act_scale) + static_cast<uint64_t>(bid) * n_blk;
    tf_ds_gptr_t<int32_t> dst_sm = tf_ds_gmut<int32_t>(a.act_sum) + static_cast<uint64_t>(bid) * n_blk;
    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blk; b += 16u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        Fq2WaveQuantBlock128(v, sig, col0, dst_u32 + b * 32u, dst_sc + b, dst_sm + b, lane);
    }
}

/* 2. Decode Routing & Compaction. Grid: (1, 1, 1), Block: 512. */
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
 * Exact 16,384 B LDS + wave-reduced factored-centre inside ks==0 (zero ct_val/sum_sc live in K-loop) -> 4 WGs/CU (16w/SIMD)!
 * Grid: (inter / 128, max_slots, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fq2_moe_gateup_dec(tf_ds_fitq2_moe_args a) {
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

    // Exact 16,384 B LDS (4,096 B y0 + 12,288 B s_tmp; pass==1 writes up into s_tmp[0], zero prologue barrier!)
    __shared__ float s_y0[kMaxGroup][128];
    __shared__ float s_tmp[3][kMaxGroup][128];

    tf_ds_cgptr_t<int32_t> rows_token = tf_ds_gconst<int32_t>(a.rows_token);
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);

    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti_base = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = lane & 16;

    float ct_cache0 = 0.0f, ct_cache1 = 0.0f;
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        float f_acc[kMaxGroup];
        Fq2MoeDecAccumDispatch<4, kMaxGroup, false>(
            code, w_tile, e_streams, act_v4, act_sc,
            rows_token, start, m, ti, r_in_tile, half_base, nt_k, n_blk, ks, f_acc);

        if (ks > 0u) {
            for (int i = 0; i < m; ++i) s_tmp[ks - 1u][i][row_local] = f_acc[i];
        }
        __syncthreads();
        if (ks == 0u) {
            tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
            const float sr = sr_e[(pass ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)];
            for (int i = 0; i < m; ++i) {
                float ct;
                if (pass == 0) {
                    const uint32_t tok = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(rows_token[start + static_cast<uint32_t>(i)]));
                    ct = tf_ds_readfirstlane_f32(centre * Fq2WaveTotSc(act_sc, act_sm, tok, n_blk, lane));
                    if (i == 0) ct_cache0 = ct;
                    else if (i == 1) ct_cache1 = ct;
                } else if (i == 0) {
                    ct = ct_cache0;
                } else if (i == 1) {
                    ct = ct_cache1;
                } else {
                    const uint32_t tok = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(rows_token[start + static_cast<uint32_t>(i)]));
                    ct = centre * Fq2WaveTotSc(act_sc, act_sm, tok, n_blk, lane);
                }
                const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local];
                const float val = (tot - ct) * unit * sr;
                if (pass == 0) s_y0[i][row_local] = val;
                else s_tmp[0][i][row_local] = val;
            }
        }
        __syncthreads();
    }

    if (wave < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                       static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
        float vg[4], vu[4];
        UnrotateOut128Reg(s_y0[wave], os_e, blk * 128u, lane, vg);
        UnrotateOut128Reg(s_tmp[0][wave], os_e, half_n + blk * 128u, lane, vu);
        float v[4] = {
            tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
            tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
        const uint32_t pos = start + static_cast<uint32_t>(wave);
        const uint32_t n_mid_blk = half_n >> 7;
        const uint32_t col0 = blk * 128u + static_cast<uint32_t>(lane) * 4u;
        tf_ds_cgptr_t<uint32_t> sig_dn = tf_ds_gconst<uint32_t>(a.down_sign_in) +
                                         static_cast<uint64_t>(le) * (half_n >> 5);
        const Fq2MidA8 ma = Fq2MidA8Layout(a);
        Fq2WaveQuantBlock128(
            v, sig_dn, col0,
            tf_ds_gmut<uint32_t>(ma.i8_addr) + static_cast<uint64_t>(pos) * (half_n >> 2) + blk * 32u,
            tf_ds_gmut<float>(ma.sc_addr) + static_cast<uint64_t>(pos) * n_mid_blk + blk,
            tf_ds_gmut<int32_t>(ma.sm_addr) + static_cast<uint64_t>(pos) * n_mid_blk + blk, lane);
    }
}

/* 6. Grouped Decode Down 128-row KSplit3 (FITQ 2.0 mixed-code, Block-128 A8, FP32 s_row; exact for 9 & 18 blocks).
 * Exact 8,192 B LDS (zero prologue barriers!) + wave-reduced factored-centre inside ks==0.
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

    __shared__ float s_tmp[2][kMaxGroup][128]; // 8,192 B LDS (output written into s_tmp[0]!)

    const Fq2MidA8 ma = Fq2MidA8Layout(a);
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(ma.i8_addr);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(ma.sc_addr);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(ma.sm_addr);

    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.down_streams) + e_off;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = lane & 16;

    float f_acc[kMaxGroup];
    Fq2MoeDecAccumDispatch<3, kMaxGroup, true>(
        code, w_tile, e_streams, act_v4, act_sc,
        nullptr, start, m, ti, r_in_tile, half_base, nt_k, n_blk, ks, f_acc);

    if (ks > 0u) {
        for (int i = 0; i < m; ++i) s_tmp[ks - 1u][i][row_local] = f_acc[i];
    }
    __syncthreads();

    if (ks == 0u) {
        tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        const float sr = sr_e[blk * 128u + static_cast<uint32_t>(row_local)];
        for (int i = 0; i < m; ++i) {
            const float ct = centre * Fq2WaveTotSc(act_sc, act_sm, start + static_cast<uint32_t>(i), n_blk, lane);
            const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local];
            s_tmp[0][i][row_local] = (tot - ct) * unit * sr;
        }
    }
    __syncthreads();

    if (wave < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                       static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
        float v[4];
        UnrotateOut128Reg(s_tmp[0][wave], os_e, blk * 128u, lane, v);
        const uint64_t out_base = static_cast<uint64_t>(start + static_cast<uint32_t>(wave)) * a.d + blk * 128u;
        reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.down_out) + out_base)[lane] =
            tf_ds_f32x4_t{v[0], v[1], v[2], v[3]};
    }
}

/* 7. Prefill Compacted Gate+Up WMMA: BM=64 (256T, 16 KiB LDS) & BM=128 (512T, 24 KiB LDS).
 * Grid: (inter / 128, max_tiles, 1). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16))) tf_ds_fq2_moe_gateup_pre(tf_ds_fitq2_moe_args a) {
    Fq2GateUpPreBody<64>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 16))) tf_ds_fq2_moe_gateup_pre128(tf_ds_fitq2_moe_args a) {
    Fq2GateUpPreBody<128>(a);
}

/* 8. Prefill Compacted Down WMMA: BM=64 (256T, 12 KiB LDS) & BM=128 (512T, 16 KiB LDS), FP32 and BF16 down_out.
 * Grid: (d / 128 = 40, max_tiles, 1). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 16))) tf_ds_fq2_moe_down_pre(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<64, false>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 16))) tf_ds_fq2_moe_down_pre_bf16(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<64, true>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 16))) tf_ds_fq2_moe_down_pre128(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<128, false>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 16))) tf_ds_fq2_moe_down_pre128_bf16(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<128, true>(a);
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
