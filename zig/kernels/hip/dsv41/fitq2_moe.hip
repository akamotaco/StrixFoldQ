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
    else if constexpr (Code == kMoeFq2p5) return 20u;
    else if constexpr (Code == kMoeFq2) return 16u;
    else if constexpr (Code == kMoeFq1p75) return 14u;
    else if constexpr (Code == kMoeFq1p5) return 12u;
    else return Fq2MoeTileWords(code);
}

template <uint32_t Code>
static __device__ __forceinline__ Fq2CodePlan MakeFq2PlanC(uint32_t code, int r) {
    if constexpr (Code == kMoeFq3p5 || Code == kMoeFq2p5 || Code == kMoeFq1p75 || Code == kMoeFq1p5) {
        constexpr uint32_t kStride = (Code == kMoeFq3p5) ? 24u : ((Code == kMoeFq2p5) ? 40u : ((Code == kMoeFq1p75) ? 28u : 24u));
        constexpr uint32_t kBias   = (Code == kMoeFq3p5) ? 366u : ((Code == kMoeFq2p5) ? 618u : ((Code == kMoeFq1p75) ? 423u : 364u));
        constexpr uint32_t kMod    = (Code == kMoeFq3p5) ? 384u : ((Code == kMoeFq2p5) ? 640u : ((Code == kMoeFq1p75) ? 448u : 384u));
        constexpr uint32_t kNw     = (Code == kMoeFq3p5) ? 12u : ((Code == kMoeFq2p5) ? 20u : ((Code == kMoeFq1p75) ? 14u : 12u));
        const uint32_t ru = static_cast<uint32_t>(r);
        uint32_t s0 = ru * kStride + kBias;
        if (s0 >= kMod) s0 -= kMod;
        const uint32_t wi = s0 >> 5;
        const uint32_t rsh = (32u - (s0 & 31u)) & 31u;
        const uint32_t wi1 = (wi + 1u >= kNw) ? (wi + 1u - kNw) : (wi + 1u);
        const uint32_t wi2 = (wi + 2u >= kNw) ? (wi + 2u - kNw) : (wi + 2u);
        return {wi | (wi1 << 8) | (wi2 << 16) | (rsh << 24), 0u};
    } else if constexpr (Code == kMoeFq3 || Code == kMoeFq4 || Code == kMoeFq2) {
        return {0u, 0u};
    } else {
        return MakeFq2Plan(code, r);
    }
}

template <uint32_t Code, bool NT = false>
static __device__ __forceinline__ Fq2Raw2 Fq2FetchRawC(
    tf_ds_cgptr_t<uint32_t> tile, int r, Fq2CodePlan plan) {
    auto ld = [&](int idx) -> uint32_t {
        if constexpr (NT) return __builtin_nontemporal_load(&tile[idx]);
        else return tile[idx];
    };
    if constexpr (Code == kMoeFq3p5) {
        return {(r < 12) ? ld(r) : 0u, ld(12 + r)};
    } else if constexpr (Code == kMoeFq3) {
        return {ld(r), (r < 8) ? ld(16 + r) : 0u};
    } else if constexpr (Code == kMoeFq4) {
        return {ld(r), ld(16 + r)};
    } else if constexpr (Code == kMoeFq2p5) {
        return {ld(r), (r < 4) ? ld(16 + r) : 0u};
    } else if constexpr (Code == kMoeFq2) {
        return {ld(r), 0u};
    } else if constexpr (Code == kMoeFq1p75) {
        return {(r < 14) ? ld(r) : 0u, 0u};
    } else if constexpr (Code == kMoeFq1p5) {
        return {(r < 12) ? ld(r) : 0u, 0u};
    } else if constexpr (NT) {
        const uint32_t cfg = plan.load_cfg;
        const uint32_t w0 = (cfg & 1u) ? ld(r) : 0u;
        const uint32_t w1 = (cfg & 2u) ? ld(static_cast<int>((cfg >> 8) + static_cast<uint32_t>(r))) : 0u;
        return {w0, w1};
    } else {
        return Fq2FetchRaw(tile, r, plan);
    }
}

static __device__ __forceinline__ void Fq2MoeDecodeFromRawSlow(
    uint32_t code, Fq2Raw2 raw, Fq2CodePlan plan, int r, int half_base, uint32_t q_out[4]);

/* Compile-time specialized 16x16 FITQ 2.0 tile decoder (all callers switch on kMoeFq3p5/3/4/2 before
 * falling through to Code=0, which delegates directly to Fq2MoeDecodeFromRawSlow for fq0p75..fq2p5). */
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
    } else if constexpr (Code == kMoeFq2p5) {
        const uint32_t pk = plan.sh012_rsh;
        const uint32_t wi = pk & 31u;
        const uint32_t wi1 = (pk >> 8) & 31u;
        const uint32_t wi2 = (pk >> 16) & 31u;
        const uint32_t rsh = pk >> 24;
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
    } else if constexpr (Code == kMoeFq2) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        q_out[0] = Fq2Q3Phase(Fq2AlignC<24>(wm1, raw.w0), 0);
        q_out[1] = Fq2Q3Phase(Fq2AlignC<16>(wm1, raw.w0), 1);
        q_out[2] = Fq2Q3Phase(Fq2AlignC<8>(wm1, raw.w0), 2);
        q_out[3] = Fq2Q3Phase(raw.w0, 3);
        return;
    } else if constexpr (Code == kMoeFq1p75) {
        const uint32_t pk = plan.sh012_rsh;
        const uint32_t u0 = __shfl(raw.w0, half_base | static_cast<int>(pk & 15u), 32);
        const uint32_t u1 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 8) & 15u), 32);
        const uint32_t u2 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 16) & 15u), 32);
        const uint32_t rsh = pk >> 24;
        const uint32_t hi = Fq2Align(u0, u1, rsh);
        const uint32_t lo = Fq2Align(u1, u2, rsh);
        q_out[0] = Fq2Q2Word(hi, kFq2K0[0]);
        q_out[1] = Fq2Q2Word(Fq2AlignC<25>(hi, lo), kFq2K0[1]);
        q_out[2] = Fq2Q2Word(Fq2AlignC<18>(hi, lo), kFq2K0[2]);
        q_out[3] = Fq2Q2Word(Fq2AlignC<11>(hi, lo), kFq2K0[3]);
        return;
    } else if constexpr (Code == kMoeFq1p5) {
        const uint32_t pk = plan.sh012_rsh;
        const uint32_t u0 = __shfl(raw.w0, half_base | static_cast<int>(pk & 15u), 32);
        const uint32_t u1 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 8) & 15u), 32);
        const uint32_t u2 = __shfl(raw.w0, half_base | static_cast<int>((pk >> 16) & 15u), 32);
        const uint32_t rsh = pk >> 24;
        const uint32_t hi = Fq2Align(u0, u1, rsh);
        const uint32_t lo = Fq2Align(u1, u2, rsh);
        const uint32_t s1 = Fq2AlignC<20>(hi, lo);
        const uint32_t k0_0 = (r & 1) ? kFq2K0[2] : kFq2K0[0];
        const uint32_t k0_1 = (r & 1) ? kFq2K0[3] : kFq2K0[1];
        const uint32_t k1_0 = (r & 1) ? kFq2K1[2] : kFq2K1[0];
        const uint32_t k1_1 = (r & 1) ? kFq2K1[3] : kFq2K1[1];
        q_out[0] = Fq2Q2Word(hi, k0_0);
        q_out[1] = Fq2Q2Word(hi, k1_0);
        q_out[2] = Fq2Q2Word(s1, k0_1);
        q_out[3] = Fq2Q2Word(s1, k1_1);
        return;
    } else {
        Fq2MoeDecodeFromRawSlow(code, raw, plan, r, half_base, q_out);
    }
}

/* Wave-uniform 16x16 FITQ 2.0 tile decoder for non-specialized low-bit codes (fq0p75..fq2p5). */
static __device__ __forceinline__ void Fq2MoeDecodeFromRawSlow(
    uint32_t code, Fq2Raw2 raw, Fq2CodePlan plan, int r, int half_base, uint32_t q_out[4]) {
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
    tf_ds_unrotate_out128_reg(y, out_signs, row_base, lane, v, swz);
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
    uint32_t s_wave_c[16], uint32_t s_wave_g[16], uint32_t* s_wave_g128 = nullptr) {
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
    tf_ds_lds_sync();

    if (a.e_local > 512u) return;
    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        slot_to_pos[s] = -1;
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local)
            atomicAdd(&s_cnt[le], 1u);
    }
    tf_ds_lds_sync();

    const uint32_t cnt = (static_cast<uint32_t>(tid) < a.e_local) ? s_cnt[tid] : 0u;
    const bool hybrid = Prefill && (a.max_group == 192u);
    const uint32_t chunk = a.max_group;
    uint32_t ng = 0u;
    uint32_t ng128 = 0u;
    if (hybrid) {
        ng128 = cnt >> 7;
        const uint32_t rem = cnt & 127u;
        if (rem > 64u) ng128 += 1u;
        else if (rem > 0u) ng = 1u;
    } else {
        ng = (cnt > 0u) ? ((cnt + chunk - 1u) / chunk) : 0u;
    }
    uint32_t scan_c = cnt;
    uint32_t scan_g = ng;
    uint32_t scan_g128 = ng128;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up_c = __shfl_up(scan_c, off, 32);
        const uint32_t up_g = __shfl_up(scan_g, off, 32);
        const uint32_t up_g128 = __shfl_up(scan_g128, off, 32);
        if (lane >= off) {
            scan_c += up_c;
            scan_g += up_g;
            scan_g128 += up_g128;
        }
    }
    if (lane == 31) {
        s_wave_c[wave] = scan_c;
        s_wave_g[wave] = scan_g;
        if (hybrid) s_wave_g128[wave] = scan_g128;
    }
    tf_ds_lds_sync();

    if (wave == 0) {
        uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0u;
        uint32_t wg = (lane < 16) ? s_wave_g[lane] : 0u;
        uint32_t wg128 = (hybrid && lane < 16) ? s_wave_g128[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t up_c = __shfl_up(wc, off, 32);
            const uint32_t up_g = __shfl_up(wg, off, 32);
            const uint32_t up_g128 = __shfl_up(wg128, off, 32);
            if (lane >= off) {
                wc += up_c;
                wg += up_g;
                wg128 += up_g128;
            }
        }
        if (lane < 16) {
            s_wave_c[lane] = wc;
            s_wave_g[lane] = wg;
            if (hybrid) s_wave_g128[lane] = wg128;
        }
    }
    tf_ds_lds_sync();

    const uint32_t c_excl = ((wave > 0) ? s_wave_c[wave - 1] : 0u) + scan_c - cnt;
    const uint32_t g_excl = ((wave > 0) ? s_wave_g[wave - 1] : 0u) + scan_g - ng;
    const uint32_t g128_excl = hybrid ? (((wave > 0) ? s_wave_g128[wave - 1] : 0u) + scan_g128 - ng128) : 0u;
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
            if (hybrid) counters[3] = s_wave_g128[15];
        }
        if (hybrid) {
            if (ng > 0u)
                tiles[g_excl] = static_cast<int32_t>(static_cast<uint32_t>(tid) | ((ng128 * 2u) << 16));
            for (uint32_t k = 0; k < ng128; ++k)
                tiles[a.e_local + g128_excl + k] = static_cast<int32_t>(static_cast<uint32_t>(tid) | (k << 16));
        } else {
            for (uint32_t k = 0; k < ng; ++k)
                tiles[g_excl + k] = static_cast<int32_t>(static_cast<uint32_t>(tid) | (k << 16));
        }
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
    tf_ds_lds_sync();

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

/* Decode Block-128 grouped row accumulator (wave-uniform code, 0-bit row-invariant across m = 1..8).
 * Wave 5:
 *   - Non-temporal loads (`NT=true`) on cold routed expert streams (`856+428 MiB >> 32 MiB MALL`) bypass L0/L1/L2/MALL,
 *     keeping `act_v4` pinned in L1 and preserving `l2_prefetch` next-layer weights in the 32 MiB MALL.
 *   - 2-tile `rw`-only lookahead + 1-tile `av` + cross-block prefetch (`b -> b + KSplit`) + unrolled `dt=0..7` on
 *     `m == 1` (all specialized codes) and `m == 2` (`fq3p5/fq3/fq4/fq2`) eliminates `dt==7` pipeline drain stalls with 0 spills! */
template <int KSplit, int MaxGroup, bool ContiguousRows, uint32_t Code, bool SpecM34 = false, bool NT = true, bool M2Mlp = false>
static __device__ __forceinline__ void Fq2MoeDecAccum(
    uint32_t code_uni, uint32_t w_uni_rt,
    tf_ds_cgptr_t<uint32_t> e_streams,
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    tf_ds_cgptr_t<float> act_scale,
    tf_ds_cgptr_t<int32_t> rows_token, uint32_t start_pos, int m,
    uint32_t ti, int r, int half_base, int lane, uint32_t nt_k, uint32_t n_blk,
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
    auto tilePtr = [&](uint32_t b_idx, uint32_t dt) -> tf_ds_cgptr_t<uint32_t> {
        return e_streams + row_base + static_cast<uint64_t>((b_idx << 3) + dt) * w_uni;
    };
    constexpr bool kSpecCode = (Code != 0u);

    if (m == 1) {
        const uint32_t row_idx = rowAt(0);
        const uint64_t act_row = static_cast<uint64_t>(row_idx) * nt_k;
        const uint64_t blk_row = static_cast<uint64_t>(row_idx) * n_blk;
        float fa = 0.0f;
        const uint32_t total_steps = (n_blk > ks_uni)
            ? ((n_blk - ks_uni + static_cast<uint32_t>(KSplit) - 1u) / static_cast<uint32_t>(KSplit))
            : 0u;
        if (total_steps == 0u) return;
        const uint32_t b0 = ks_uni;
        Fq2Raw2 rw0 = Fq2FetchRawC<Code, NT>(tilePtr(b0, 0u), r, plan);
        Fq2Raw2 rw1 = Fq2FetchRawC<Code, NT>(tilePtr(b0, 1u), r, plan);
        tf_ds_u32x4_t av0 = act_v4[act_row + (b0 << 3)];
#pragma clang loop unroll(disable)
        for (uint32_t sb = 0; sb < total_steps; ++sb) {
            const uint32_t b = ks_uni + sb * static_cast<uint32_t>(KSplit);
            const uint32_t b_nxt = b + static_cast<uint32_t>(KSplit);
            const bool has_next_b = (sb + 1u < total_steps);
            int32_t acc = 0;
            const float sc = tf_ds_readfirstlane_f32(act_scale[blk_row + b]);
            auto step_dt = [&](uint32_t dt) {
                Fq2Raw2 rw_n;
                tf_ds_u32x4_t av_n;
                const bool rw_in = (dt < 6u);
                const bool av_in = (dt < 7u);
                if (rw_in || has_next_b) {
                    const uint32_t nb = rw_in ? b : b_nxt;
                    const uint32_t nd = rw_in ? (dt + 2u) : (dt - 6u);
                    rw_n = Fq2FetchRawC<Code, NT>(tilePtr(nb, nd), r, plan);
                }
                if (av_in || has_next_b) {
                    const uint32_t nb = av_in ? b : b_nxt;
                    const uint32_t nd = av_in ? (dt + 1u) : 0u;
                    av_n = act_v4[act_row + (nb << 3) + nd];
                }
                uint32_t q[4];
                Fq2MoeDecodeFromRawC<Code>(code_uni, rw0, plan, r, half_base, q);
                acc = tf_ds_sdot4(q[0], av0.x, acc);
                acc = tf_ds_sdot4(q[1], av0.y, acc);
                acc = tf_ds_sdot4(q[2], av0.z, acc);
                acc = tf_ds_sdot4(q[3], av0.w, acc);
                rw0 = rw1;
                if (rw_in || has_next_b) rw1 = rw_n;
                if (av_in || has_next_b) av0 = av_n;
            };
            if constexpr (kSpecCode) {
#pragma unroll
                for (uint32_t dt = 0; dt < 8u; ++dt) step_dt(dt);
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t dt = 0; dt < 8u; ++dt) step_dt(dt);
            }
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
        if constexpr (M2Mlp && (Code == kMoeFq3p5 || Code == kMoeFq3 || Code == kMoeFq4 || Code == kMoeFq2)) {
            const uint32_t total_steps = (n_blk > ks_uni)
                ? ((n_blk - ks_uni + static_cast<uint32_t>(KSplit) - 1u) / static_cast<uint32_t>(KSplit))
                : 0u;
            if (total_steps == 0u) return;
            const uint32_t b0 = ks_uni;
            Fq2Raw2 rw0 = Fq2FetchRawC<Code, NT>(tilePtr(b0, 0u), r, plan);
            Fq2Raw2 rw1 = Fq2FetchRawC<Code, NT>(tilePtr(b0, 1u), r, plan);
            tf_ds_u32x4_t av0 = act_v4[act_row0 + (b0 << 3)];
            tf_ds_u32x4_t av1 = act_v4[act_row1 + (b0 << 3)];
#pragma clang loop unroll(disable)
            for (uint32_t sb = 0; sb < total_steps; ++sb) {
                const uint32_t b = ks_uni + sb * static_cast<uint32_t>(KSplit);
                const uint32_t b_nxt = b + static_cast<uint32_t>(KSplit);
                const bool has_next_b = (sb + 1u < total_steps);
                int32_t acc0 = 0, acc1 = 0;
#pragma unroll
                for (uint32_t dt = 0; dt < 8u; ++dt) {
                    Fq2Raw2 rw_n;
                    tf_ds_u32x4_t av0_n, av1_n;
                    const bool rw_in = (dt < 6u);
                    const bool av_in = (dt < 7u);
                    if (rw_in || has_next_b) {
                        const uint32_t nb = rw_in ? b : b_nxt;
                        const uint32_t nd = rw_in ? (dt + 2u) : (dt - 6u);
                        rw_n = Fq2FetchRawC<Code, NT>(tilePtr(nb, nd), r, plan);
                    }
                    if (av_in || has_next_b) {
                        const uint32_t nb = av_in ? b : b_nxt;
                        const uint32_t nd = av_in ? (dt + 1u) : 0u;
                        av0_n = act_v4[act_row0 + (nb << 3) + nd];
                        av1_n = act_v4[act_row1 + (nb << 3) + nd];
                    }
                    uint32_t q[4];
                    Fq2MoeDecodeFromRawC<Code>(code_uni, rw0, plan, r, half_base, q);
                    acc0 = tf_ds_sdot4(q[0], av0.x, acc0);
                    acc1 = tf_ds_sdot4(q[0], av1.x, acc1);
                    acc0 = tf_ds_sdot4(q[1], av0.y, acc0);
                    acc1 = tf_ds_sdot4(q[1], av1.y, acc1);
                    acc0 = tf_ds_sdot4(q[2], av0.z, acc0);
                    acc1 = tf_ds_sdot4(q[2], av1.z, acc1);
                    acc0 = tf_ds_sdot4(q[3], av0.w, acc0);
                    acc1 = tf_ds_sdot4(q[3], av1.w, acc1);
                    rw0 = rw1;
                    if (rw_in || has_next_b) rw1 = rw_n;
                    if (av_in || has_next_b) {
                        av0 = av0_n;
                        av1 = av1_n;
                    }
                }
                fa0 = fmaf(tf_ds_readfirstlane_f32(act_scale[blk_row0 + b]), static_cast<float>(acc0), fa0);
                fa1 = fmaf(tf_ds_readfirstlane_f32(act_scale[blk_row1 + b]), static_cast<float>(acc1), fa1);
            }
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
                int32_t acc0 = 0, acc1 = 0;
                const uint32_t tj_base = b << 3;
                tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
                Fq2Raw2 rw_cur = Fq2FetchRawC<Code, NT>(tptr, r, plan);
                tf_ds_u32x4_t av0_cur = act_v4[act_row0 + tj_base];
                tf_ds_u32x4_t av1_cur = act_v4[act_row1 + tj_base];
#pragma clang loop unroll(disable)
                for (uint32_t dt = 0; dt < 8u; ++dt) {
                    Fq2Raw2 rw_nxt;
                    tf_ds_u32x4_t av0_nxt, av1_nxt;
                    if (dt + 1u < 8u) {
                        rw_nxt = Fq2FetchRawC<Code, NT>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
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
        }
        f_acc[0] = fa0;
        f_acc[1] = fa1;
        return;
    }

    // Cache up to 8 group token row indices across wave lanes 0..7 in 1 VGPR (0 extra SGPRs, 0 extra LDS,
    // eliminates global rows_token reloads inside the inner dt loop for m >= 3).
    uint32_t my_tok = 0u;
    if constexpr (!ContiguousRows) {
        if (lane < m) my_tok = static_cast<uint32_t>(rows_token[start_pos + static_cast<uint32_t>(lane)]);
    }
    auto tokOf = [&](int i) -> uint32_t {
        if constexpr (ContiguousRows) return start_pos + static_cast<uint32_t>(i);
        return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(my_tok), i));
    };

    if constexpr (SpecM34) {
        if (m == 3 || m == 4) {
            const uint32_t t0 = tokOf(0);
            const uint32_t t1 = tokOf(1);
            const uint32_t t2 = tokOf(2);
            const uint32_t t3 = (m == 4) ? tokOf(3) : t2;
            const uint64_t ar0 = static_cast<uint64_t>(t0) * nt_k;
            const uint64_t ar1 = static_cast<uint64_t>(t1) * nt_k;
            const uint64_t ar2 = static_cast<uint64_t>(t2) * nt_k;
            const uint64_t ar3 = static_cast<uint64_t>(t3) * nt_k;
            float fa0 = 0.0f, fa1 = 0.0f, fa2 = 0.0f, fa3 = 0.0f;
#pragma clang loop unroll(disable)
            for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const uint32_t tj_base = b << 3;
                tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
                Fq2Raw2 rw_cur = Fq2FetchRawC<Code, NT>(tptr, r, plan);
                tf_ds_u32x4_t av0 = act_v4[ar0 + tj_base];
                tf_ds_u32x4_t av1 = act_v4[ar1 + tj_base];
                tf_ds_u32x4_t av2 = act_v4[ar2 + tj_base];
                tf_ds_u32x4_t av3 = (m == 4) ? act_v4[ar3 + tj_base] : av2;
#pragma clang loop unroll(disable)
                for (uint32_t dt = 0; dt < 8u; ++dt) {
                    Fq2Raw2 rw_nxt;
                    tf_ds_u32x4_t n0, n1, n2, n3;
                    if (dt + 1u < 8u) {
                        const uint32_t tjn = tj_base + dt + 1u;
                        rw_nxt = Fq2FetchRawC<Code, NT>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
                        n0 = act_v4[ar0 + tjn];
                        n1 = act_v4[ar1 + tjn];
                        n2 = act_v4[ar2 + tjn];
                        n3 = (m == 4) ? act_v4[ar3 + tjn] : n2;
                    }
                    uint32_t q[4];
                    Fq2MoeDecodeFromRawC<Code>(code_uni, rw_cur, plan, r, half_base, q);
                    a0 = tf_ds_sdot4(q[0], av0.x, a0); a1 = tf_ds_sdot4(q[0], av1.x, a1);
                    a2 = tf_ds_sdot4(q[0], av2.x, a2); if (m == 4) a3 = tf_ds_sdot4(q[0], av3.x, a3);
                    a0 = tf_ds_sdot4(q[1], av0.y, a0); a1 = tf_ds_sdot4(q[1], av1.y, a1);
                    a2 = tf_ds_sdot4(q[1], av2.y, a2); if (m == 4) a3 = tf_ds_sdot4(q[1], av3.y, a3);
                    a0 = tf_ds_sdot4(q[2], av0.z, a0); a1 = tf_ds_sdot4(q[2], av1.z, a1);
                    a2 = tf_ds_sdot4(q[2], av2.z, a2); if (m == 4) a3 = tf_ds_sdot4(q[2], av3.z, a3);
                    a0 = tf_ds_sdot4(q[3], av0.w, a0); a1 = tf_ds_sdot4(q[3], av1.w, a1);
                    a2 = tf_ds_sdot4(q[3], av2.w, a2); if (m == 4) a3 = tf_ds_sdot4(q[3], av3.w, a3);
                    if (dt + 1u < 8u) {
                        rw_cur = rw_nxt;
                        av0 = n0; av1 = n1; av2 = n2; av3 = n3;
                    }
                }
                fa0 = fmaf(tf_ds_readfirstlane_f32(act_scale[static_cast<uint64_t>(t0) * n_blk + b]), static_cast<float>(a0), fa0);
                fa1 = fmaf(tf_ds_readfirstlane_f32(act_scale[static_cast<uint64_t>(t1) * n_blk + b]), static_cast<float>(a1), fa1);
                fa2 = fmaf(tf_ds_readfirstlane_f32(act_scale[static_cast<uint64_t>(t2) * n_blk + b]), static_cast<float>(a2), fa2);
                if (m == 4) fa3 = fmaf(tf_ds_readfirstlane_f32(act_scale[static_cast<uint64_t>(t3) * n_blk + b]), static_cast<float>(a3), fa3);
            }
            f_acc[0] = fa0;
            f_acc[1] = fa1;
            f_acc[2] = fa2;
            if (m == 4) f_acc[3] = fa3;
            return;
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t b = ks_uni; b < n_blk; b += static_cast<uint32_t>(KSplit)) {
        int32_t acc[MaxGroup];
#pragma unroll
        for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
        const uint32_t tj_base = b << 3;
        tf_ds_cgptr_t<uint32_t> tptr = e_streams + row_base + static_cast<uint64_t>(tj_base) * w_uni;
        Fq2Raw2 rw_cur = Fq2FetchRawC<Code, NT>(tptr, r, plan);
        tf_ds_u32x4_t av_cur = act_v4[static_cast<uint64_t>(tokOf(0)) * nt_k + tj_base];
#pragma clang loop unroll(disable)
        for (uint32_t dt = 0; dt < 8u; ++dt) {
            Fq2Raw2 rw_nxt;
            if (dt + 1u < 8u) rw_nxt = Fq2FetchRawC<Code, NT>(tptr + static_cast<uint64_t>(dt + 1u) * w_uni, r, plan);
            uint32_t q[4];
            Fq2MoeDecodeFromRawC<Code>(code_uni, rw_cur, plan, r, half_base, q);
            const uint32_t tj = tj_base + dt;
            for (int i = 0; i < m; ++i) {
                tf_ds_u32x4_t av_nxt;
                if (i + 1 < m) {
                    av_nxt = act_v4[static_cast<uint64_t>(tokOf(i + 1)) * nt_k + tj];
                } else if (dt + 1u < 8u) {
                    av_nxt = act_v4[static_cast<uint64_t>(tokOf(0)) * nt_k + tj + 1u];
                }
                acc[i] = tf_ds_sdot4(q[0], av_cur.x, acc[i]);
                acc[i] = tf_ds_sdot4(q[1], av_cur.y, acc[i]);
                acc[i] = tf_ds_sdot4(q[2], av_cur.z, acc[i]);
                acc[i] = tf_ds_sdot4(q[3], av_cur.w, acc[i]);
                if (i + 1 < m || dt + 1u < 8u) av_cur = av_nxt;
            }
            if (dt + 1u < 8u) rw_cur = rw_nxt;
        }
        for (int i = 0; i < m; ++i) {
            const uint64_t bidx = static_cast<uint64_t>(tokOf(i)) * n_blk + b;
            const float sc = tf_ds_readfirstlane_f32(act_scale[bidx]);
            f_acc[i] = fmaf(sc, static_cast<float>(acc[i]), f_acc[i]);
        }
    }
}

template <int KSplit, int MaxGroup, bool ContiguousRows, bool ExtraCodes = true, bool M2Mlp = true>
static __device__ __forceinline__ void Fq2MoeDecAccumDispatch(
    uint32_t code_uni, uint32_t w_uni,
    tf_ds_cgptr_t<uint32_t> e_streams,
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    tf_ds_cgptr_t<float> act_scale,
    tf_ds_cgptr_t<int32_t> rows_token, uint32_t start_pos, int m,
    uint32_t ti, int r, int half_base, int lane, uint32_t nt_k, uint32_t n_blk,
    uint32_t ks_uni, float f_acc[MaxGroup]) {
    switch (code_uni) {
        case kMoeFq3p5:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq3p5, true, true, M2Mlp>(
                code_uni, 28u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq3:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq3, true, true, M2Mlp>(
                code_uni, 24u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq4:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq4, true, true, M2Mlp>(
                code_uni, 32u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq2:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq2, false, true, M2Mlp>(
                code_uni, 16u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
            break;
        case kMoeFq2p5:
            if constexpr (ExtraCodes) {
                Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq2p5, false, true, false>(
                    code_uni, 20u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
                break;
            }
            [[fallthrough]];
        case kMoeFq1p75:
            if constexpr (ExtraCodes) {
                Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq1p75, false, true, false>(
                    code_uni, 14u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
                break;
            }
            [[fallthrough]];
        case kMoeFq1p5:
            if constexpr (ExtraCodes) {
                Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, kMoeFq1p5, false, true, false>(
                    code_uni, 12u, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
                break;
            }
            [[fallthrough]];
        default:
            Fq2MoeDecAccum<KSplit, MaxGroup, ContiguousRows, 0u, false, true, false>(
                code_uni, w_uni, e_streams, act_v4, act_scale, rows_token, start_pos, m, ti, r, half_base, lane, nt_k, n_blk, ks_uni, f_acc);
            break;
    }
}

template <bool NT, bool Bf16In = false, bool Accumulate = false, bool F16Out = false>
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
            auto ld = [&](int k) -> tf_ds_u32x2_t {
                if (pos[k] < 0) return tf_ds_u32x2_t{0u, 0u};
                const uint64_t idx = static_cast<uint64_t>(pos[k]) * d4 + col4;
                return NT ? __builtin_nontemporal_load(&down_out[idx]) : down_out[idx];
            };
            tf_ds_u32x2_t r_cur = ld(0);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                tf_ds_u32x2_t r_nxt;
                if (k + 1 < 6) r_nxt = ld(k + 1);
                if (pos[k] >= 0) {
                    acc[0] = fmaf(w[k], __uint_as_float(r_cur.x << 16), acc[0]);
                    acc[1] = fmaf(w[k], __uint_as_float(r_cur.x & 0xFFFF0000u), acc[1]);
                    acc[2] = fmaf(w[k], __uint_as_float(r_cur.y << 16), acc[2]);
                    acc[3] = fmaf(w[k], __uint_as_float(r_cur.y & 0xFFFF0000u), acc[3]);
                }
                if (k + 1 < 6) r_cur = r_nxt;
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
                    tf_ds_cgptr_t<tf_ds_u32x2_t> dptr = tf_ds_gconst<tf_ds_u32x2_t>(a.down_out);
                    const uint64_t idx = static_cast<uint64_t>(pos) * d4 + col4;
                    const tf_ds_u32x2_t raw = NT ? __builtin_nontemporal_load(&dptr[idx]) : dptr[idx];
                    acc[0] = fmaf(w, __uint_as_float(raw.x << 16), acc[0]);
                    acc[1] = fmaf(w, __uint_as_float(raw.x & 0xFFFF0000u), acc[1]);
                    acc[2] = fmaf(w, __uint_as_float(raw.y << 16), acc[2]);
                    acc[3] = fmaf(w, __uint_as_float(raw.y & 0xFFFF0000u), acc[3]);
                } else {
                    tf_ds_cgptr_t<tf_ds_f32x4_t> dptr = tf_ds_gconst<tf_ds_f32x4_t>(a.down_out);
                    const uint64_t idx = static_cast<uint64_t>(pos) * d4 + col4;
                    const tf_ds_f32x4_t v = NT ? __builtin_nontemporal_load(&dptr[idx]) : dptr[idx];
                    acc[0] = fmaf(w, v[0], acc[0]);
                    acc[1] = fmaf(w, v[1], acc[1]);
                    acc[2] = fmaf(w, v[2], acc[2]);
                    acc[3] = fmaf(w, v[3], acc[3]);
                }
            }
        }
    }
    if constexpr (F16Out) {
        if constexpr (Accumulate) {
            // Phase 3A: accumulate FP32 shared expert output (passed in `a.x`) in FP32, then round sum to FP16 in `a.out`.
            const tf_ds_f32x4_t cur = tf_ds_gconst<tf_ds_f32x4_t>(a.x)[static_cast<uint64_t>(r) * (a.ldo >> 2) + col4];
            acc[0] = cur[0] + acc[0];
            acc[1] = cur[1] + acc[1];
            acc[2] = cur[2] + acc[2];
            acc[3] = cur[3] + acc[3];
        }
        const tf_ds_u32x2_t packed = tf_ds_pack_f16x4(acc[0], acc[1], acc[2], acc[3]);
        tf_ds_gptr_t<tf_ds_u32x2_t> dst16 = tf_ds_gmut<tf_ds_u32x2_t>(a.out) + static_cast<uint64_t>(r) * (a.ldo >> 2) + col4;
        if constexpr (NT) tf_ds_nt_store(packed, dst16);
        else *dst16 = packed;
    } else {
        tf_ds_gptr_t<tf_ds_f32x4_t> dst = out + static_cast<uint64_t>(r) * (a.ldo >> 2) + col4;
        if constexpr (Accumulate) {
            const tf_ds_f32x4_t cur = *dst;
            acc[0] = cur[0] + acc[0];
            acc[1] = cur[1] + acc[1];
            acc[2] = cur[2] + acc[2];
            acc[3] = cur[3] + acc[3];
        }
        if constexpr (NT) tf_ds_nt_store(acc, dst);
        else *dst = acc;
    }
}

template <bool Bf16Out>
static __device__ __forceinline__ void Fq2DownPreBody(tf_ds_fitq2_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t tile_u = static_cast<uint32_t>(tile_code);
    const uint32_t le = tile_u & 0xFFFFu;
    const uint32_t t_idx = tile_u >> 16;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;   // 0..1 (32 tokens = 2 tok-tiles per M-wave -> BM=64)
    const int wn = wave & 3;    // 0..3 (32 cols = 2 N-tiles per N-wave -> BN=128, 1.0 WMMA/LDS!)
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
    const uint32_t w_tile_rt = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.dn_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.dn_centre);
    const uint64_t e_off = dsc.dn_word_off;

    const uint32_t nt_k = a.inter >> 4;
    const uint32_t n_blk = a.inter >> 7;
    const int jb = wm * 2;
    const int nb = wn * 2;

    // Exact 12,288 B LDS -> 5 WGs/WGP (40 waves/WGP = 10w/SIMD), 8-wave barrier, 1.0 WMMA/LDS!
    __shared__ union {
        struct {
            int32x4_t b[2][4][16];  // 2,048 B (BM=64 x BK=32)
            int32x4_t a[2][8][16];  // 4,096 B (BN=128 x BK=32)
        } p[2];                     // 12,288 B double-buffered ping-pong (1 barrier/step!)
        float epi[16][128];         // 8,192 B (16 rows/pass, 2 rows/wave)
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..15 (16 half-waves = 8 ti x 2 dt!)
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t rm = static_cast<uint32_t>(tid) >> 1; // 0..63 for tid < 128
    const uint32_t dt_ld = static_cast<uint32_t>(tid) & 1u;
    const bool act_ld = (tid < 128);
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
        Fq2Raw2 rw = Fq2FetchRawC<Code, true>(row_w + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan);
        int32x4_t rx = v_rm
            ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(rm)) * nt_k + dt_ld]
            : int32x4_t{0, 0, 0, 0};

        int32x8_t blk_acc[2][2];
#pragma clang loop unroll(disable)
        for (uint32_t step = 0; step < total_steps; ++step) {
            const int buf = static_cast<int>(step & 1u);
            if (act_ld) sh.p[buf].b[dt_ld][rm >> 4][(rm & 15u) ^ (dt_ld << 2)] = rx;
            uint32_t qw[4];
            Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, qw);
            sh.p[buf].a[dec_dt][dec_ti][sub_lane] = {
                static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
            tf_ds_lds_sync();

            if (step + 1u < total_steps) {
                const uint32_t tj_n = (step + 1u) << 1;
                rw = Fq2FetchRawC<Code, true>(row_w + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
                rx = v_rm
                    ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(rm)) * nt_k + tj_n + dt_ld]
                    : int32x4_t{0, 0, 0, 0};
            }

            if ((step & 3u) == 0u) {
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) blk_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            }

            // Wave 4C: hoist act_sc/act_sm loads BEFORE d=0..1 WMMAs on (step & 3) == 3 to hide DRAM latency!
            float sc_cur[2] = {0.0f, 0.0f};
            int32_t sm_cur[2] = {0, 0};
            if ((step & 3u) == 3u) {
                const uint32_t b = step >> 2;
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
                        const uint64_t bidx = static_cast<uint64_t>(row0 + ml) * n_blk + b;
                        sc_cur[im] = act_sc[bidx];
                        sm_cur[im] = act_sm[bidx];
                    }
                }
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
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const float sc = sc_cur[im];
                    sum_sc[im] = fmaf(sc, static_cast<float>(sm_cur[im]), sum_sc[im]);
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
    };

    switch (code) {
        case kMoeFq3p5:  run_loop.template operator()<kMoeFq3p5>();  break;
        case kMoeFq3:    run_loop.template operator()<kMoeFq3>();    break;
        case kMoeFq4:    run_loop.template operator()<kMoeFq4>();    break;
        case kMoeFq2p5:  run_loop.template operator()<kMoeFq2p5>();  break;
        case kMoeFq2:    run_loop.template operator()<kMoeFq2>();    break;
        default:         run_loop.template operator()<0u>();         break;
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

#pragma clang loop unroll(disable)
    for (int wm_p = 0; wm_p < 2; ++wm_p) {
        if (wm_p == 1 && m_rows <= 32) break;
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
                        tf_ds_gptr_t<tf_ds_u32x2_t> dst16 = reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(tf_ds_gmut<uint16_t>(a.down_out) + out_base) + lane;
                        if (a.rows > 256u) tf_ds_nt_store(p, dst16);
                        else *dst16 = p;
                    } else {
                        const tf_ds_f32x4_t p = {v[0], v[1], v[2], v[3]};
                        tf_ds_gptr_t<tf_ds_f32x4_t> dst32 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.down_out) + out_base) + lane;
                        if (a.rows > 256u) tf_ds_nt_store(p, dst32);
                        else *dst32 = p;
                    }
                }
            }
            if (base_m + 16 < m_rows) tf_ds_lds_sync();
        }
    }
}

template <bool Bf16Out>
static __device__ __forceinline__ void Fq2DownPre128Body(tf_ds_fitq2_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t tile_u = static_cast<uint32_t>(tile_code);
    const uint32_t le = tile_u & 0xFFFFu;
    const uint32_t t_idx = tile_u >> 16;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;   // 0..3 (32 tokens = 2 tok-tiles per M-wave -> BM=128)
    const int wn = wave & 3;    // 0..3 (32 cols = 2 N-tiles per N-wave -> BN=128)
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

    // Exact 32,768 B LDS -> 3 WGs/WGP (12w/SIMD), BK=64 double-buffered ping-pong (2 barriers/Block-128!)
    __shared__ union {
        struct {
            int32x4_t b[4][8][16];  // 8,192 B (BM=128 x BK=64)
            int32x4_t a[4][8][16];  // 8,192 B (BN=128 x BK=64)
        } p128[2];                  // 32,768 B
        float epi[64][128];         // 32,768 B (64 rows/pass -> 2 passes for 128 rows!)
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31 (8 ti x 4 dt)
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt0 = hw >> 3;
    const uint32_t rm = static_cast<uint32_t>(tid) >> 2; // 0..127 (all 512 threads active!)
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 3u;
    const bool v_rm = (static_cast<int>(rm) < m_rows);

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

    auto run_half_wmma = [&](int buf, int32x8_t blk_acc[2][2]) {
        if (my_tiles > 0) {
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const int32x4_t b0 = sh.p128[buf].b[d][jb + 0][sl];
                const int32x4_t b1 = (my_tiles > 1) ? sh.p128[buf].b[d][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                const int32x4_t a0 = sh.p128[buf].a[d][nb + 0][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                blk_acc[0][0] = tf_ds_wmma_i8(a0, b0, blk_acc[0][0]);
                if (my_tiles > 1) blk_acc[1][0] = tf_ds_wmma_i8(a0, b1, blk_acc[1][0]);
                __builtin_amdgcn_sched_barrier(0);
                const int32x4_t a1 = sh.p128[buf].a[d][nb + 1][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                blk_acc[0][1] = tf_ds_wmma_i8(a1, b0, blk_acc[0][1]);
                if (my_tiles > 1) blk_acc[1][1] = tf_ds_wmma_i8(a1, b1, blk_acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    auto run_loop = [&]<uint32_t Code>() {
        const uint32_t w_tile = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_tile_rt;
        const Fq2CodePlan plan = MakeFq2PlanC<Code>(code, sub_lane);
        tf_ds_cgptr_t<uint32_t> row_w = tf_ds_gconst<uint32_t>(a.down_streams) + e_off +
                                        static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
        Fq2Raw2 rw{};
        int32x4_t rx;
        auto prefetch_half = [&](uint32_t tj_base) {
            rw = Fq2FetchRawC<Code, true>(row_w + static_cast<uint64_t>(tj_base + dec_dt0) * w_tile, sub_lane, plan);
            rx = v_rm
                ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(rm)) * nt_k + tj_base + dt_b]
                : int32x4_t{0, 0, 0, 0};
        };
        auto stage_half = [&](int buf) {
            sh.p128[buf].b[dt_b][rm >> 4][(rm & 15u) ^ (dt_b << 1)] = rx;
            uint32_t qw[4];
            Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, qw);
            sh.p128[buf].a[dec_dt0][dec_ti][sub_lane] = {
                static_cast<int>(qw[0]), static_cast<int>(qw[1]), static_cast<int>(qw[2]), static_cast<int>(qw[3])};
        };

        prefetch_half(0u);
        stage_half(0);
        tf_ds_lds_sync();

#pragma clang loop unroll(disable)
        for (uint32_t b = 0; b < n_blk; ++b) {
            prefetch_half((b << 3) + 4u);

            int32x8_t blk_acc[2][2];
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in) blk_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            run_half_wmma(0, blk_acc);

            stage_half(1);
            tf_ds_lds_sync();

            float sc_cur[2] = {0.0f, 0.0f};
            int32_t sm_cur[2] = {0, 0};
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows) {
                    const uint64_t bidx = static_cast<uint64_t>(row0 + ml) * n_blk + b;
                    sc_cur[im] = act_sc[bidx];
                    sm_cur[im] = act_sm[bidx];
                }
            }
            if (b + 1u < n_blk) prefetch_half((b + 1u) << 3);

            run_half_wmma(1, blk_acc);

#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const float sc = sc_cur[im];
                sum_sc[im] = fmaf(sc, static_cast<float>(sm_cur[im]), sum_sc[im]);
#pragma unroll
                for (int in = 0; in < 2; ++in)
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        f_acc[im][in][l] = fmaf(sc, static_cast<float>(blk_acc[im][in][l]), f_acc[im][in][l]);
                    }
            }

            if (b + 1u < n_blk) {
                stage_half(0);
                tf_ds_lds_sync();
            }
        }
    };

    switch (code) {
        case kMoeFq3p5:  run_loop.template operator()<kMoeFq3p5>();  break;
        case kMoeFq3:    run_loop.template operator()<kMoeFq3>();    break;
        case kMoeFq4:    run_loop.template operator()<kMoeFq4>();    break;
        case kMoeFq2p5:  run_loop.template operator()<kMoeFq2p5>();  break;
        case kMoeFq2:    run_loop.template operator()<kMoeFq2>();    break;
        default:         run_loop.template operator()<0u>();         break;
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
    for (int im = 0; im < 2; ++im) {
        if (im == 1 && m_rows <= 16) break;
        const int ml = wm * 32 + im * 16 + sub_lane;
        if (ml < m_rows) {
            const int epi_r = wm * 16 + sub_lane;
            const int sw_epi = (sub_lane & 7) << 2;
            float* dst = sh.epi[epi_r];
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
        tf_ds_lds_sync();
#pragma clang loop unroll(disable)
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = (epi_r >> 4) * 32 + im * 16 + (epi_r & 15);
            if (out_ml < m_rows) {
                float v[4];
                UnrotateOut128Reg(sh.epi[epi_r], os_e, blk * 128u, lane, v, epi_r & 7);
                const uint64_t out_base = static_cast<uint64_t>(row0 + out_ml) * a.d + blk * 128u;
                if constexpr (Bf16Out) {
                    const tf_ds_u32x2_t p = PackBf16x4(v[0], v[1], v[2], v[3]);
                    tf_ds_gptr_t<tf_ds_u32x2_t> dst16 = reinterpret_cast<tf_ds_gptr_t<tf_ds_u32x2_t>>(tf_ds_gmut<uint16_t>(a.down_out) + out_base) + lane;
                    if (a.rows > 256u) tf_ds_nt_store(p, dst16);
                    else *dst16 = p;
                } else {
                    const tf_ds_f32x4_t p = {v[0], v[1], v[2], v[3]};
                    tf_ds_gptr_t<tf_ds_f32x4_t> dst32 = reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(tf_ds_gmut<float>(a.down_out) + out_base) + lane;
                    if (a.rows > 256u) tf_ds_nt_store(p, dst32);
                    else *dst32 = p;
                }
            }
        }
        if (im == 0 && m_rows > 16) tf_ds_lds_sync();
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

/* 2b. Wave 6B: Single-launch fused aux.route + dec_route (0-bit exact to aux.route + fitq2.moe.dec_route).
 * Uses 1-barrier wave-local top-6 (ne <= 512, topk <= 6, slots <= 32, e_local <= 512) + self-resetting atomic
 * arrival counter at moe.counters[2] (zero-initialized once at init, persistent arena).
 * Grid: (rows, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_route_dec_fused(
    tf_ds_aux_route_args rt, tf_ds_fitq2_moe_args moe) {
    const int r = blockIdx.x;
    const int rows = rt.rows;
    if (rows <= 0 || r >= rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ne = rt.ne;
    const int kc = rt.kc;
    const int topk = rt.topk;
    const int slots = rt.slots;
    if (ne > 512 || topk > 6 || slots > 32 || moe.e_local > 512u) return;

    tf_ds_cgptr_t<float> s_g = tf_ds_gconst<float>(rt.src);
    tf_ds_cgptr_t<float> b_g = tf_ds_gconst<float>(rt.bias);
    const bool ok = (tid < ne);
    const float b_val = ok ? b_g[tid] : 0.0f;
    float lg = 0.0f;
    if (kc > 0) {
        tf_ds_cgptr_t<float> base = s_g + static_cast<int64_t>(r) * kc * ne + tid;
        int t = 0;
        for (; t + 3 < kc; t += 4) {
            const float a0 = ok ? base[static_cast<int64_t>(t + 0) * ne] : 0.0f;
            const float a1 = ok ? base[static_cast<int64_t>(t + 1) * ne] : 0.0f;
            const float a2 = ok ? base[static_cast<int64_t>(t + 2) * ne] : 0.0f;
            const float a3 = ok ? base[static_cast<int64_t>(t + 3) * ne] : 0.0f;
            lg = (((lg + a0) + a1) + a2) + a3;
        }
        for (; t < kc; ++t) {
            if (ok) lg += base[static_cast<int64_t>(t) * ne];
        }
    } else {
        if (ok) lg = s_g[static_cast<int64_t>(r) * ne + tid];
    }
    float sc = 0.0f;
    if (ok) {
        if (lg < -16.0f) sc = expf(0.5f * lg);
        else {
            const float sp = (lg > 20.0f) ? lg : log1pf(expf(lg));
            sc = sqrtf(sp);
        }
    }
    float sel = ok ? (sc + b_val) : -__builtin_inff();
    int my_e = ok ? tid : (ne + tid);

    float lv[6], lsc[6];
    int32_t le_arr[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float bv = sel;
        int be = my_e;
        float bsc = sc;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oe = __shfl_xor(be, off, 32);
            const float osc = __shfl_xor(bsc, off, 32);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
                bsc = osc;
            }
        }
        lv[k] = bv;
        le_arr[k] = be;
        lsc[k] = bsc;
        if (be == my_e) {
            sel = -__builtin_inff();
            my_e = ne + 512 + tid;
        }
    }

    __shared__ union {
        struct {
            float cand_v[16 * 6];
            int32_t cand_e[16 * 6];
            float cand_s[16 * 6];
            int32_t pick[16];
            float wts[16];
        } rt;
        struct {
            uint32_t cnt[512];
            uint32_t off[512];
            uint32_t wc[16];
            uint32_t wg[16];
        } moe;
    } sh;
    __shared__ uint32_t s_last;

    if (lane < topk) {
        sh.rt.cand_v[wave * topk + lane] = lv[lane];
        sh.rt.cand_e[wave * topk + lane] = le_arr[lane];
        sh.rt.cand_s[wave * topk + lane] = lsc[lane];
    }
    tf_ds_lds_sync();

    if (wave == 0) {
        const int n_cand = 16 * topk;
        float cv[3], cs[3];
        int32_t ce[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = c * 32 + lane;
            if (idx < n_cand) {
                cv[c] = sh.rt.cand_v[idx];
                ce[c] = sh.rt.cand_e[idx];
                cs[c] = sh.rt.cand_s[idx];
            } else {
                cv[c] = -__builtin_inff();
                ce[c] = ne + 1024;
                cs[c] = 0.0f;
            }
        }
        float tot = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float bv = cv[0];
            int be = ce[0];
            float bsc = cs[0];
            int bc = 0;
            if (cv[1] > bv || (cv[1] == bv && ce[1] < be)) { bv = cv[1]; be = ce[1]; bsc = cs[1]; bc = 1; }
            if (cv[2] > bv || (cv[2] == bv && ce[2] < be)) { bv = cv[2]; be = ce[2]; bsc = cs[2]; bc = 2; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int oe = __shfl_xor(be, off, 32);
                const float osc = __shfl_xor(bsc, off, 32);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    be = oe;
                    bsc = osc;
                }
            }
            if (lane == 0) {
                sh.rt.pick[k] = be;
                sh.rt.wts[k] = bsc;
            }
            tot += bsc;
            if (ce[bc] == be) cv[bc] = -__builtin_inff();
        }
        if (lane < slots) {
            tf_ds_gptr_t<int32_t> pk_r = tf_ds_gmut<int32_t>(rt.pick) + static_cast<int64_t>(r) * slots;
            tf_ds_gptr_t<float> wt_r = tf_ds_gmut<float>(rt.wts) + static_cast<int64_t>(r) * slots;
            if (lane >= topk) {
                pk_r[lane] = rt.shared_id;
                wt_r[lane] = 1.0f;
            } else if (!(rt.topp > 0.0f && rt.topp < 1.0f)) {
                pk_r[lane] = sh.rt.pick[lane];
                wt_r[lane] = sh.rt.wts[lane] / (tot + 1e-20f) * rt.scale;
            } else {
                const float inv_tot = 1.0f / (tot + 1e-20f);
                float f[6];
                for (int j = 0; j < topk; ++j) f[j] = sh.rt.wts[j] * inv_tot;
                float ks = 0.0f;
                bool my_keep = false;
                for (int k = 0; k < topk; ++k) {
                    float excl = 0.0f;
                    int rk = 0;
                    for (int j = 0; j < topk; ++j) {
                        if (f[j] > f[k] || (f[j] == f[k] && j < k)) {
                            excl += f[j];
                            rk += 1;
                        }
                    }
                    const bool kp = (rk == 0) || (excl < rt.topp);
                    if (kp) ks += sh.rt.wts[k];
                    if (k == lane) my_keep = kp;
                }
                pk_r[lane] = my_keep ? sh.rt.pick[lane] : rt.shared_id;
                wt_r[lane] = my_keep ? (sh.rt.wts[lane] / (ks + 1e-20f) * rt.scale) : 0.0f;
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    tf_ds_lds_sync();
    if (tid == 0) {
        if (rows == 1) {
            s_last = 1u;
        } else {
            uint32_t* dc = &reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(moe.counters))[2];
            const uint32_t prev = __hip_atomic_fetch_add(dc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            const bool last = (prev + 1u == static_cast<uint32_t>(rows));
            if (last) __hip_atomic_store(dc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_last = last ? 1u : 0u;
        }
    }
    tf_ds_lds_sync();
    if (!s_last) return;
    if (rows > 1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

    Fq2RouteBlock<false>(moe, sh.moe.cnt, sh.moe.off, sh.moe.wc, sh.moe.wg);
}

/* 4. Prefill Routing & 64/128-Row Tile Builder. Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fq2_moe_pre_route(tf_ds_fitq2_moe_args a) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_t[16];
    __shared__ uint32_t s_wave_t128[16];
    Fq2RouteBlock<true>(a, s_cnt, s_off, s_wave_c, s_wave_t, s_wave_t128);
}

/* 5. Grouped Decode Gate+Up 128-row KSplit4 2-Pass (FITQ 2.0 mixed-code, Block-128 A8, FP32 s_row).
 * Exact 16,384 B LDS + wave-reduced factored-centre inside ks==0 (zero ct_val/sum_sc live in K-loop) -> 4 WGs/CU (16w/SIMD)!
 * Grid: (inter / 128, max_slots, 1), Block: 512. */
template <uint32_t FixedCode>
static __device__ __forceinline__ void Fq2MoeGateupDecBody(tf_ds_fitq2_moe_args a) {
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
    if (m <= 0 || m > kMaxGroup) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = (FixedCode != 0u) ? FixedCode : __builtin_amdgcn_readfirstlane(dsc.gu_code);
    const uint32_t w_tile = (FixedCode != 0u) ? Fq2TileWordsC<FixedCode>(FixedCode) : __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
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

    // Cache all m <= 8 factored-centre terms across lanes 0..7 in 1 VGPR (0 extra SGPRs, 0 extra LDS).
    float my_ct = 0.0f;
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        float f_acc[kMaxGroup];
        if constexpr (FixedCode != 0u) {
            Fq2MoeDecAccum<4, kMaxGroup, false, FixedCode, true, true, true>(
                code, w_tile, e_streams, act_v4, act_sc,
                rows_token, start, m, ti, r_in_tile, half_base, lane, nt_k, n_blk, ks, f_acc);
        } else {
            Fq2MoeDecAccumDispatch<4, kMaxGroup, false, false, true>(
                code, w_tile, e_streams, act_v4, act_sc,
                rows_token, start, m, ti, r_in_tile, half_base, lane, nt_k, n_blk, ks, f_acc);
        }

        if (ks > 0u) {
            for (int i = 0; i < m; ++i) s_tmp[ks - 1u][i][row_local] = f_acc[i];
        }
        tf_ds_lds_sync_wg();
        if (ks == 0u) {
            tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
            const float sr = sr_e[(pass ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)];
            for (int i = 0; i < m; ++i) {
                float ct;
                if (pass == 0) {
                    const uint32_t tok = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(rows_token[start + static_cast<uint32_t>(i)]));
                    ct = tf_ds_readfirstlane_f32(centre * Fq2WaveTotSc(act_sc, act_sm, tok, n_blk, lane));
                    if (lane == i) my_ct = ct;
                } else {
                    ct = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_ct), i));
                }
                const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local];
                const float val = (tot - ct) * unit * sr;
                if (pass == 0) s_y0[i][row_local] = val;
                else s_tmp[0][i][row_local] = val;
            }
        }
        tf_ds_lds_sync_wg();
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

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fq2_moe_gateup_dec(tf_ds_fitq2_moe_args a) {
    Fq2MoeGateupDecBody<0u>(a);
}

/* Dedicated lightweight fq2-only Gate+Up decode kernel for DSpark MTP (~3 KiB vs 31 KiB mixed kernel, pipelined m=1..8). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fq2_moe_gateup_dec_fq2(tf_ds_fitq2_moe_args a) {
    Fq2MoeGateupDecBody<kMoeFq2>(a);
}

/* 6. Grouped Decode Down 128-row KSplit3 (FITQ 2.0 mixed-code, Block-128 A8, FP32 s_row; exact for 9 & 18 blocks).
 * Exact 8,192 B LDS (zero prologue barriers!) + wave-reduced factored-centre inside ks==0.
 * Grid: (d / 128 = 40, max_slots, 1), Block: 384 (3 K-splits x 128 rows). */
template <uint32_t FixedCode>
static __device__ __forceinline__ void Fq2MoeDownDecBody(tf_ds_fitq2_moe_args a) {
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
    if (m <= 0 || m > kMaxGroup) return;

    const tf_ds_fq2_expert_desc dsc = tf_ds_gconst<tf_ds_fq2_expert_desc>(a.desc)[le];
    const uint32_t code = (FixedCode != 0u) ? FixedCode : __builtin_amdgcn_readfirstlane(dsc.dn_code);
    const uint32_t w_tile = (FixedCode != 0u) ? Fq2TileWordsC<FixedCode>(FixedCode) : __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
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
    if constexpr (FixedCode != 0u) {
        Fq2MoeDecAccum<3, kMaxGroup, true, FixedCode, true, true, true>(
            code, w_tile, e_streams, act_v4, act_sc,
            nullptr, start, m, ti, r_in_tile, half_base, lane, nt_k, n_blk, ks, f_acc);
    } else {
        Fq2MoeDecAccumDispatch<3, kMaxGroup, true, true, true>(
            code, w_tile, e_streams, act_v4, act_sc,
            nullptr, start, m, ti, r_in_tile, half_base, lane, nt_k, n_blk, ks, f_acc);
    }

    if (ks > 0u) {
        for (int i = 0; i < m; ++i) s_tmp[ks - 1u][i][row_local] = f_acc[i];
    }
    tf_ds_lds_sync();

    if (ks == 0u) {
        tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        const float sr = sr_e[blk * 128u + static_cast<uint32_t>(row_local)];
        for (int i = 0; i < m; ++i) {
            const float ct = tf_ds_readfirstlane_f32(centre * Fq2WaveTotSc(act_sc, act_sm, start + static_cast<uint32_t>(i), n_blk, lane));
            const float tot = f_acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local];
            s_tmp[0][i][row_local] = (tot - ct) * unit * sr;
        }
    }
    tf_ds_lds_sync();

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

extern "C" __global__ void __launch_bounds__(384) tf_ds_fq2_moe_down_dec(tf_ds_fitq2_moe_args a) {
    Fq2MoeDownDecBody<0u>(a);
}

/* Dedicated lightweight fq2-only Down decode kernel for DSpark MTP (~3 KiB vs 27 KiB mixed kernel, pipelined m=1..8). */
extern "C" __global__ void __launch_bounds__(384) tf_ds_fq2_moe_down_dec_fq2(tf_ds_fitq2_moe_args a) {
    Fq2MoeDownDecBody<kMoeFq2>(a);
}

/* 7. Prefill Compacted Gate+Up 64-token Tile WMMA (2wm x 8wn, BM=64, BN=128, BK=64, 32,768 B LDS -> 3 WGs/WGP = 12w/SIMD).
 * Single-decoder step loop + compile-time fq3p5/fq3/fq4/fq2p5/fq2 specialization + tf_ds_lds_sync() +
 * hoisted act_sc/act_sm latency hiding + zero s_tok/s_sr LDS & prologue barrier (0-bit exact).
 * Grid: (inter / 128, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_gateup_pre(tf_ds_fitq2_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t tile_u = static_cast<uint32_t>(tile_code);
    const uint32_t le = tile_u & 0xFFFFu;
    const uint32_t t_idx = tile_u >> 16;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 3;   // 0..1 (32 tokens = 2 tok-tiles per M-wave -> BM=64)
    const int wn = wave & 7;    // 0..7 (16 cols per N-wave -> BN=128)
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
    const uint32_t w_tile_rt = __builtin_amdgcn_readfirstlane(Fq2MoeTileWords(code));
    const float unit = tf_ds_readfirstlane_f32(dsc.gu_unit);
    const float centre = tf_ds_readfirstlane_f32(dsc.gu_centre);
    const uint64_t e_off = dsc.gu_word_off;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t n_blk = a.d >> 7;
    const int jb = wm * 2;

    __shared__ union {
        struct {
            int32x4_t b[2][8][4][16]; // 16,384 B: double-buffered BM=64 x BK=128 activations (cuts 5->4 barriers/B128!)
            int32x4_t a[2][4][8][16]; // 16,384 B: double-buffered BN=128 x BK=64 weights (total 34,048 B -> 3 WGs/WGP!)
        } k;
        struct {
            float g[16][128];         // 8,192 B
            float u[16][128];         // 8,192 B
        } epi;
    } sh;
    __shared__ int32_t s_tok[64];
    __shared__ float s_sr[256];

    if (tid < 64) {
        s_tok[tid] = (tid < m_rows) ? tf_ds_gconst<int32_t>(a.rows_token)[row0 + tid] : 0;
    }
    if (tid < 256) {
        const uint32_t base_col = (tid < 128) ? (blk * 128u + static_cast<uint32_t>(tid))
                                              : (half_n + blk * 128u + static_cast<uint32_t>(tid - 128));
        s_sr[tid] = tf_ds_gconst<float>(a.gu_s_row)[static_cast<uint64_t>(le) * full_n + base_col];
    }
    tf_ds_lds_sync();

    const uint32_t hw = static_cast<uint32_t>(tid >> 4);
    const uint32_t dec_ti = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint32_t m_ld = static_cast<uint32_t>(tid) >> 3; // 0..63 (all 512 threads active!)
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 7u;
    const bool v_mld = (static_cast<int>(m_ld) < m_rows);
    const int32_t tok_mld = s_tok[m_ld];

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

    auto run_half_wmma = [&](uint32_t d_off, uint32_t a_buf, uint32_t b_buf, int32x8_t acc[2]) {
        if (my_tiles > 0) {
#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t db = d_off + d;
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ db;
                const int32x4_t a_v = sh.k.a[a_buf][d][wn][sub_lane];
                const int32x4_t b0 = sh.k.b[b_buf][db][jb + 0][sl];
                const int32x4_t b1 = (my_tiles > 1) ? sh.k.b[b_buf][db][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                __builtin_amdgcn_sched_barrier(0);
                acc[0] = tf_ds_wmma_i8(a_v, b0, acc[0]);
                if (my_tiles > 1) acc[1] = tf_ds_wmma_i8(a_v, b1, acc[1]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    auto run_loop = [&]<uint32_t Code>() {
        const uint32_t w_tile = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_tile_rt;
        const Fq2CodePlan plan = MakeFq2PlanC<Code>(code, sub_lane);
        tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
        tf_ds_cgptr_t<uint32_t> row_g = e_streams + static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
        const uint64_t up_off = static_cast<uint64_t>(half_n >> 4) * nt_k * w_tile;

        Fq2Raw2 rw = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(dec_dt) * w_tile, sub_lane, plan);
        int32x4_t rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + dt_b] : int32x4_t{0, 0, 0, 0};
        float sc_b[2] = {0.0f, 0.0f};
        const uint32_t n_halves = n_blk << 1;

#pragma clang loop unroll(disable)
        for (uint32_t hs = 0; hs < n_halves; ++hs) {
            const uint32_t b = hs >> 1;
            const uint32_t b_buf = b & 1u;
            const uint32_t gu = hs & 1u;
            const uint32_t tj0 = b << 3;
            const uint64_t half_off = gu ? up_off : 0ULL;
            if (gu == 0u) {
                sh.k.b[b_buf][dt_b][m_ld >> 4][(m_ld & 15u) ^ dt_b] = rx;
            }

            // Half 0 -> sh.k.a[0]
            uint32_t q[4];
            Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, q);
            sh.k.a[0][dec_dt][dec_ti][sub_lane] = {
                static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
            tf_ds_lds_sync();
            rw = Fq2FetchRawC<Code, true>(row_g + half_off + static_cast<uint64_t>(tj0 + 4u + dec_dt) * w_tile, sub_lane, plan);
            int32x8_t blk_acc[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
            run_half_wmma(0u, 0u, b_buf, blk_acc);

            // Half 1 -> sh.k.a[1] (no barrier needed after run_half_wmma(0u): a[1] is untouched since prev barrier!)
            Fq2MoeDecodeFromRawC<Code>(code, rw, plan, sub_lane, half_base, q);
            sh.k.a[1][dec_dt][dec_ti][sub_lane] = {
                static_cast<int>(q[0]), static_cast<int>(q[1]), static_cast<int>(q[2]), static_cast<int>(q[3])};
            tf_ds_lds_sync();
            if (gu == 0u) {
                rw = Fq2FetchRawC<Code, true>(row_g + up_off + static_cast<uint64_t>(tj0 + dec_dt) * w_tile, sub_lane, plan);
            } else if (b + 1u < n_blk) {
                const uint32_t tj_n = (b + 1u) << 3;
                rw = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(tj_n + dec_dt) * w_tile, sub_lane, plan);
                rx = v_mld ? act_v4[static_cast<uint64_t>(tok_mld) * nt_k + tj_n + dt_b] : int32x4_t{0, 0, 0, 0};
            }
            run_half_wmma(4u, 1u, b_buf, blk_acc);
            if (gu == 0u) {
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
                }
            } else {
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
            }
        }
        // Single post-loop barrier before epilogue writes sh.epi (eliminates 1 barrier/Block-128 in the hot loop!).
        tf_ds_lds_sync();
    };

    switch (code) {
        case kMoeFq3p5:  run_loop.template operator()<kMoeFq3p5>();  break;
        case kMoeFq3:    run_loop.template operator()<kMoeFq3>();    break;
        case kMoeFq4:    run_loop.template operator()<kMoeFq4>();    break;
        case kMoeFq2p5:  run_loop.template operator()<kMoeFq2p5>();  break;
        case kMoeFq2:    run_loop.template operator()<kMoeFq2>();    break;
        default:         run_loop.template operator()<0u>();         break;
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                   static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    tf_ds_cgptr_t<uint32_t> sig_dn = tf_ds_gconst<uint32_t>(a.down_sign_in) +
                                     static_cast<uint64_t>(le) * (half_n >> 5);
    const Fq2MidA8 ma = Fq2MidA8Layout(a);
    const uint32_t n_mid_blk = half_n >> 7;
    const uint32_t col0 = blk * 128u + static_cast<uint32_t>(lane) * 4u;

#pragma clang loop unroll(disable)
    for (int wm_p = 0; wm_p < 2; ++wm_p) {
        if (wm_p == 1 && m_rows <= 32) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int base_m = wm_p * 32 + j * 16;
            if (base_m >= m_rows) break;
            if (wm == wm_p) {
                const int ml = base_m + sub_lane;
                if (ml < m_rows) {
                    const int sw_epi = (sub_lane & 7) << 2;
                    const float ct = centre * sum_sc[j];
                    float* dg = sh.epi.g[sub_lane];
                    float* du = sh.epi.u[sub_lane];
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const int rl = wn * 16 + 2 * l + half_id;
                        dg[rl ^ sw_epi] = (fg[j][l] - ct) * unit * s_sr[rl];
                        du[rl ^ sw_epi] = (fu[j][l] - ct) * unit * s_sr[128 + rl];
                    }
                }
            }
            tf_ds_lds_sync();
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
            if (base_m + 16 < m_rows) tf_ds_lds_sync();
        }
    }
}

/* 7b. Wide Prefill Compacted Gate+Up 128-token Tile WMMA (4wm x 4wn, BM=128, BN=128, BK=128, 32,768 B LDS, 2M x 2N/wave).
 * Doubles weight reuse vs BM=64 for hot experts (>64 tokens), cuts barriers/WMMA by 4x, boosts WMMA/LDS from 0.67 -> 1.0,
 * and hides act_sc/act_sm loads behind 32 WMMAs/half (0-bit exact to tf_ds_fq2_moe_gateup_pre!).
 * Grid: (inter / 128, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 16))) tf_ds_fq2_moe_gateup_pre128(tf_ds_fitq2_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
    const uint32_t tile_u = static_cast<uint32_t>(tile_code);
    const uint32_t le = tile_u & 0xFFFFu;
    const uint32_t t_idx = tile_u >> 16;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;   // 0..3 (32 tokens = 2 tok-tiles per M-wave -> BM=128)
    const int wn = wave & 3;    // 0..3 (32 cols = 2 N-tiles per N-wave -> BN=128)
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

    __shared__ union {
        struct {
            int32x4_t b[8][8][16]; // 16,384 B (BM=128 x BK=128 = 1 exact Block-128!)
            int32x4_t a[8][8][16]; // 16,384 B (BN=128 x BK=128: reused for Gate then Up!)
        } k;
        struct {
            float g[32][128];      // 16,384 B
            float u[32][128];      // 16,384 B
        } epi;
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31
    const uint32_t dec_ti = hw & 7u;                     // 0..7
    const uint32_t dec_dt0 = hw >> 3;                    // 0..3
    const uint32_t dec_dt1 = dec_dt0 + 4u;               // 4..7

    const uint32_t rm0 = static_cast<uint32_t>(tid) >> 3; // 0..63
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 7u;
    const uint32_t rm1 = rm0 + 64u;                       // 64..127
    const bool v_rm0 = (static_cast<int>(rm0) < m_rows);
    const bool v_rm1 = (static_cast<int>(rm1) < m_rows);

    tf_ds_cgptr_t<int32_t> rows_token = tf_ds_gconst<int32_t>(a.rows_token);
    const int32_t tok_rm0 = v_rm0 ? rows_token[row0 + static_cast<int32_t>(rm0)] : 0;
    const int32_t tok_rm1 = v_rm1 ? rows_token[row0 + static_cast<int32_t>(rm1)] : 0;
    int32_t tok_j[2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int ml = wm * 32 + im * 16 + sub_lane;
        tok_j[im] = (ml < m_rows) ? rows_token[row0 + ml] : 0;
    }

    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    tf_ds_cgptr_t<float> act_sc = tf_ds_gconst<float>(a.act_scale);
    tf_ds_cgptr_t<int32_t> act_sm = tf_ds_gconst<int32_t>(a.act_sum);

    float fg[2][2][8];
    float fu[2][2][8];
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

    auto run_wmma_blk = [&](int32x8_t i_acc[2][2]) {
        if (my_tiles > 0) {
#pragma unroll
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ d;
                const int32x4_t a0 = sh.k.a[d][nb + 0][sub_lane];
                const int32x4_t a1 = sh.k.a[d][nb + 1][sub_lane];
                const int32x4_t b0 = sh.k.b[d][jb + 0][sl];
                const int32x4_t b1 = (my_tiles > 1) ? sh.k.b[d][jb + 1][sl] : int32x4_t{0, 0, 0, 0};
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][0] = tf_ds_wmma_i8(a0, b0, i_acc[0][0]);
                i_acc[0][1] = tf_ds_wmma_i8(a1, b0, i_acc[0][1]);
                __builtin_amdgcn_sched_barrier(0);
                if (my_tiles > 1) {
                    i_acc[1][0] = tf_ds_wmma_i8(a0, b1, i_acc[1][0]);
                    i_acc[1][1] = tf_ds_wmma_i8(a1, b1, i_acc[1][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    };

    auto run_loop = [&]<uint32_t Code>() {
        const uint32_t w_tile = (Code != 0u) ? Fq2TileWordsC<Code>(Code) : w_tile_rt;
        const Fq2CodePlan plan = MakeFq2PlanC<Code>(code, sub_lane);
        tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) + e_off;
        tf_ds_cgptr_t<uint32_t> row_g = e_streams + static_cast<uint64_t>(blk * 8u + dec_ti) * nt_k * w_tile;
        const uint64_t up_off = static_cast<uint64_t>(half_n >> 4) * nt_k * w_tile;

        Fq2Raw2 r_a = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(dec_dt0) * w_tile, sub_lane, plan);
        Fq2Raw2 r_b = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(dec_dt1) * w_tile, sub_lane, plan);
        int32x4_t rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(tok_rm0) * nt_k + dt_b] : int32x4_t{0, 0, 0, 0};
        int32x4_t rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(tok_rm1) * nt_k + dt_b] : int32x4_t{0, 0, 0, 0};

#pragma clang loop unroll(disable)
        for (uint32_t b = 0; b < n_blk; ++b) {
            const uint32_t tj0 = b << 3;
            sh.k.b[dt_b][rm0 >> 4][(rm0 & 15u) ^ dt_b] = rx0;
            sh.k.b[dt_b][rm1 >> 4][(rm1 & 15u) ^ dt_b] = rx1;
            uint32_t q0[4], q1[4];
            Fq2MoeDecodeFromRawC<Code>(code, r_a, plan, sub_lane, half_base, q0);
            sh.k.a[dec_dt0][dec_ti][sub_lane] = {
                static_cast<int>(q0[0]), static_cast<int>(q0[1]), static_cast<int>(q0[2]), static_cast<int>(q0[3])};
            Fq2MoeDecodeFromRawC<Code>(code, r_b, plan, sub_lane, half_base, q1);
            sh.k.a[dec_dt1][dec_ti][sub_lane] = {
                static_cast<int>(q1[0]), static_cast<int>(q1[1]), static_cast<int>(q1[2]), static_cast<int>(q1[3])};
            tf_ds_lds_sync();

            float sc_im[2] = {0.0f, 0.0f};
            int32_t sm_im[2] = {0, 0};
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows) {
                    const uint64_t bidx = static_cast<uint64_t>(tok_j[im]) * n_blk + b;
                    sc_im[im] = act_sc[bidx];
                    sm_im[im] = act_sm[bidx];
                }
            }
            r_a = Fq2FetchRawC<Code, true>(row_g + up_off + static_cast<uint64_t>(tj0 + dec_dt0) * w_tile, sub_lane, plan);
            r_b = Fq2FetchRawC<Code, true>(row_g + up_off + static_cast<uint64_t>(tj0 + dec_dt1) * w_tile, sub_lane, plan);

            {
                int32x8_t i_acc[2][2];
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
                run_wmma_blk(i_acc);
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
                        const float sc = sc_im[im];
                        sum_sc[im] = fmaf(sc, static_cast<float>(sm_im[im]), sum_sc[im]);
#pragma unroll
                        for (int in = 0; in < 2; ++in)
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                fg[im][in][l] = fmaf(sc, static_cast<float>(i_acc[im][in][l]), fg[im][in][l]);
                            }
                    }
                }
            }
            tf_ds_lds_sync();

            Fq2MoeDecodeFromRawC<Code>(code, r_a, plan, sub_lane, half_base, q0);
            sh.k.a[dec_dt0][dec_ti][sub_lane] = {
                static_cast<int>(q0[0]), static_cast<int>(q0[1]), static_cast<int>(q0[2]), static_cast<int>(q0[3])};
            Fq2MoeDecodeFromRawC<Code>(code, r_b, plan, sub_lane, half_base, q1);
            sh.k.a[dec_dt1][dec_ti][sub_lane] = {
                static_cast<int>(q1[0]), static_cast<int>(q1[1]), static_cast<int>(q1[2]), static_cast<int>(q1[3])};
            tf_ds_lds_sync();

            if (b + 1u < n_blk) {
                const uint32_t tj_n = (b + 1u) << 3;
                r_a = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(tj_n + dec_dt0) * w_tile, sub_lane, plan);
                r_b = Fq2FetchRawC<Code, true>(row_g + static_cast<uint64_t>(tj_n + dec_dt1) * w_tile, sub_lane, plan);
                rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(tok_rm0) * nt_k + tj_n + dt_b] : int32x4_t{0, 0, 0, 0};
                rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(tok_rm1) * nt_k + tj_n + dt_b] : int32x4_t{0, 0, 0, 0};
            }

            {
                int32x8_t i_acc[2][2];
#pragma unroll
                for (int im = 0; im < 2; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
                run_wmma_blk(i_acc);
#pragma unroll
                for (int im = 0; im < 2; ++im) {
                    const int ml = wm * 32 + im * 16 + sub_lane;
                    if (ml < m_rows) {
                        const float sc = sc_im[im];
#pragma unroll
                        for (int in = 0; in < 2; ++in)
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                fu[im][in][l] = fmaf(sc, static_cast<float>(i_acc[im][in][l]), fu[im][in][l]);
                            }
                    }
                }
            }
            tf_ds_lds_sync();
        }
    };

    switch (code) {
        case kMoeFq3p5:  run_loop.template operator()<kMoeFq3p5>();  break;
        case kMoeFq3:    run_loop.template operator()<kMoeFq3>();    break;
        case kMoeFq4:    run_loop.template operator()<kMoeFq4>();    break;
        case kMoeFq2p5:  run_loop.template operator()<kMoeFq2p5>();  break;
        case kMoeFq2:    run_loop.template operator()<kMoeFq2>();    break;
        default:         run_loop.template operator()<0u>();         break;
    }

    tf_ds_cgptr_t<float> sr_e = tf_ds_gconst<float>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
    float sr_g[2][8], sr_u[2][8];
#pragma unroll
    for (int in = 0; in < 2; ++in) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t c = static_cast<uint32_t>((nb + in) * 16 + 2 * l + half_id);
            sr_g[in][l] = sr_e[blk * 128u + c];
            sr_u[in][l] = sr_e[half_n + blk * 128u + c];
        }
    }

    tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                   static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    tf_ds_cgptr_t<uint32_t> sig_dn = tf_ds_gconst<uint32_t>(a.down_sign_in) +
                                     static_cast<uint64_t>(le) * (half_n >> 5);
    const Fq2MidA8 ma = Fq2MidA8Layout(a);
    const uint32_t n_mid_blk = half_n >> 7;
    const uint32_t col0 = blk * 128u + static_cast<uint32_t>(lane) * 4u;

    int epi_pass = 0;
#pragma clang loop unroll(disable)
    for (int wm_hi = 0; wm_hi < 2; ++wm_hi) {
        if (wm_hi == 1 && m_rows <= 64) break;
#pragma unroll
        for (int im = 0; im < 2; ++im) {
            if (wm_hi * 64 + im * 16 >= m_rows) continue;
            if (epi_pass > 0) tf_ds_lds_sync();
            ++epi_pass;
            if ((wm >> 1) == wm_hi) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows) {
                    const int epi_r = (wm & 1) * 16 + sub_lane;
                    const uint32_t sw_epi = static_cast<uint32_t>((sub_lane & 7) << 2);
                    const float ct = centre * sum_sc[im];
                    float* dg = sh.epi.g[epi_r];
                    float* du = sh.epi.u[epi_r];
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const uint32_t c = static_cast<uint32_t>((nb + in) * 16 + 2 * l + half_id);
                            dg[c ^ sw_epi] = (fg[im][in][l] - ct) * unit * sr_g[in][l];
                            du[c ^ sw_epi] = (fu[im][in][l] - ct) * unit * sr_u[in][l];
                        }
                    }
                }
            }
            tf_ds_lds_sync();
#pragma clang loop unroll(disable)
            for (int u = 0; u < 2; ++u) {
                const int epi_r = wave * 2 + u;
                const int out_wm = wm_hi * 2 + (epi_r >> 4);
                const int out_ml = out_wm * 32 + im * 16 + (epi_r & 15);
                if (out_ml < m_rows) {
                    float vg[4], vu[4];
                    UnrotateOut128Reg(sh.epi.g[epi_r], os_e, blk * 128u, lane, vg, epi_r & 7);
                    UnrotateOut128Reg(sh.epi.u[epi_r], os_e, half_n + blk * 128u, lane, vu, epi_r & 7);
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
        }
    }
}

/* 8. Prefill Compacted Down 64-token Tile WMMA (FP32 and BF16 down_out, BK=32 ping-pong 12,288 B LDS -> 5 WGs/WGP).
 * Grid: (d / 128 = 40, max_tiles, 1), Block: 256. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 16))) tf_ds_fq2_moe_down_pre(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<false>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(10, 16))) tf_ds_fq2_moe_down_pre_bf16(tf_ds_fitq2_moe_args a) {
    Fq2DownPreBody<true>(a);
}

/* 8b. Wide Prefill Compacted Down 128-token Tile WMMA (4wm x 4wn, BM=128, BN=128, BK=64 ping-pong 32,768 B LDS -> 3 WGs/WGP = 12w/SIMD).
 * Halves weight reads/decodes for hot experts (>64 tokens), cuts barriers by 4x (18 vs 72 per 128 tokens),
 * uses all 512 threads for activation loads, and uses 2-pass 64-row epilogue (0-bit exact to Fq2DownPreBody!).
 * Grid: (d / 128 = 40, max_tiles, 1), Block: 512. */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_down_pre128(tf_ds_fitq2_moe_args a) {
    Fq2DownPre128Body<false>(a);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16))) tf_ds_fq2_moe_down_pre128_bf16(tf_ds_fitq2_moe_args a) {
    Fq2DownPre128Body<true>(a);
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
    if (a.rows > 256u) Fq2CombineBody<true, true, false, false>(a);
    else Fq2CombineBody<false, true, false, false>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_combine_out_f16(tf_ds_fitq2_moe_args a) {
    if (a.rows > 256u) Fq2CombineBody<true, false, false, true>(a);
    else Fq2CombineBody<false, false, false, true>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_moe_combine_add_out_f16(tf_ds_fitq2_moe_args a) {
    if (a.rows > 256u) Fq2CombineBody<true, false, true, true>(a);
    else Fq2CombineBody<false, false, true, true>(a);
}
