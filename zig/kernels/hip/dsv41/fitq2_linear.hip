/* Native gfx1151 FITQ 2.0.1 (Block-128 A8 + FP32 s_row + rot_in=128) linear kernels for dsv41 FITQ 1.5.
 * Wave32, zero register spills, 100% row-invariant decode, HIP-graph capturable.
 *
 * Supported V4 codes:
 *   Code 0: fq3p5 (Q2+2f, W=28 u32/tile, q in [0..42],  c_shift = 21.0)
 *   Code 1: fq4   (Q3+2f, W=32 u32/tile, q in [0..57],  c_shift = 28.5)
 *   Code 2: fq5   (Q3+3f, W=40 u32/tile, signed i8 ^80, c_shift = -13.5)
 *   Code 3: fq6   (Q4+4f, W=48 u32/tile, signed i8 ^80, c_shift = -8.0)
 *
 * All kernels require N % 128 == 0 and K % 128 == 0 (true for every DeepSeek-V4.1-Flash TP=2 projection).
 * Activation Block-128 layout:
 *   act_i8    [rows, K]        (int8)
 *   act_scale [rows, K / 128]  (fp32, amax / 127.0f, amax floored at 1e-8f)
 *   act_sum   [rows, K / 128]  (int32, sum of 128 int8 activations in each block)
 */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

static constexpr uint32_t kFq2K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kFq2K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum Fq2Code : int {
    kFq3p5 = 0,
    kFq4 = 1,
    kFq5 = 2,
    kFq6 = 3,
    kFq5p5 = 4,
    kFqPlain8 = 5,
};

template <int Code>
static constexpr uint32_t Fq2TileWords() {
    if constexpr (Code == kFq3p5) return 28u;
    else if constexpr (Code == kFq4) return 32u;
    else if constexpr (Code == kFq5) return 40u;
    else if constexpr (Code == kFq6) return 48u;
    else if constexpr (Code == kFq5p5) return 44u;
    else return 64u;
}

static __device__ __forceinline__ uint32_t Fq2CoarseQ2(uint32_t x, int phase) {
    const uint32_t a = x * kFq2K0[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t Fq2CoarseQ3(uint32_t x, int phase) {
    const uint32_t a = x * kFq2K0[phase];
    const uint32_t b = x * kFq2K1[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t Fq2CoarseQ4(uint32_t x, int phase) {
    const uint32_t a = x * kFq2K0[phase];
    const uint32_t b = x * kFq2K1[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) +
           (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
}

/* Raw per-lane tile payload for 2x software-pipelined loads across K blocks.
 * kFq5 uses cooperative coalesced half-wave loads (1.5 loads/lane instead of 3 stride-3 loads/lane)
 * + register __shfl; kFq6 uses a single 64-bit uint2 load for fine words. */
template <int Code> struct Fq2RawTile;
template <> struct Fq2RawTile<kFq3p5> { uint32_t cw, w1; };
template <> struct Fq2RawTile<kFq4>   { uint32_t w0, w1; };
template <> struct Fq2RawTile<kFq5>      { uint32_t w0, f0, f1; };
template <> struct Fq2RawTile<kFq6>      { uint32_t w0, wf0, wf1; };
template <> struct Fq2RawTile<kFq5p5>    { uint32_t cw, wf0, wf1; };
template <> struct Fq2RawTile<kFqPlain8> { uint32_t q0, q1, q2, q3; };

template <int Code>
static __device__ __forceinline__ Fq2RawTile<Code> Fq2FetchRaw(
    tf_ds_cgptr_t<uint32_t> tile, int r) {
    if constexpr (Code == kFq3p5) {
        return {(r < 12) ? tile[r] : 0u, tile[12 + r]};
    } else if constexpr (Code == kFq4) {
        return {tile[r], tile[16 + r]};
    } else if constexpr (Code == kFq5) {
        return {tile[r], tile[16 + r], (r < 8) ? tile[32 + r] : 0u};
    } else if constexpr (Code == kFq6) {
        const uint2 wf = reinterpret_cast<tf_ds_cgptr_t<uint2>>(tile + 16)[r];
        return {tile[r], wf.x, wf.y};
    } else if constexpr (Code == kFq5p5) {
        const uint2 wf = reinterpret_cast<tf_ds_cgptr_t<uint2>>(tile + 12)[r];
        return {(r < 12) ? tile[r] : 0u, wf.x, wf.y};
    } else {
        const uint4 v = reinterpret_cast<tf_ds_cgptr_t<uint4>>(tile)[r];
        return {v.x, v.y, v.z, v.w};
    }
}

static __device__ __forceinline__ uint32_t Fq2AlignBit(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "v"(sh));
    return res;
}

template <int Sh>
static __device__ __forceinline__ uint32_t Fq2AlignBitC(uint32_t hi, uint32_t lo) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "i"(Sh));
    return res;
}

/* Branchless 16x16 V4 tile unpack across a 16-lane half-wave (r = 0..15, half_base = lane & 16).
 * Produces 4 packed signed int8 words q_out[0..3] (16 weights for row r of the 16x16 tile). */
template <int Code>
static __device__ __forceinline__ void Fq2UnpackTile(
    const Fq2RawTile<Code>& raw, int r, int half_base, uint32_t q_out[4]) {
    if constexpr (Code == kFq3p5) {
        // 12 coarse words (384 bits = 64 steps * 6 bits, L=24), 16 fine words (f_bits=2)
        const uint32_t start0 = (static_cast<uint32_t>(r) * 24u + 366u) % 384u;
        const uint32_t wi = start0 >> 5;
        const uint32_t bo = start0 & 31u; // always in {2, 6, 10, 14, 18, 22, 26, 30}
        const uint32_t wi1 = (wi + 1u >= 12u) ? (wi - 11u) : (wi + 1u);
        const uint32_t wi2 = (wi + 2u >= 12u) ? (wi - 10u) : (wi + 2u);
        const uint32_t u0 = __shfl(raw.cw, half_base | static_cast<int>(wi), 32);
        const uint32_t u1 = __shfl(raw.cw, half_base | static_cast<int>(wi1), 32);
        const uint32_t u2 = __shfl(raw.cw, half_base | static_cast<int>(wi2), 32);
        const uint32_t rsh = 32u - bo;
        const uint32_t hi32 = Fq2AlignBit(u0, u1, rsh);
        const uint32_t lo32 = Fq2AlignBit(u1, u2, rsh);
        const uint32_t st[4] = {
            hi32 >> 8,
            (hi32 >> 2) & 0xFFFFFFu,
            Fq2AlignBitC<28>(hi32, lo32) & 0xFFFFFFu,
            Fq2AlignBitC<22>(hi32, lo32) & 0xFFFFFFu};
        const uint32_t fv4[4] = {
            (raw.w1 << 2) & 0x0C0C0C0Cu,
            raw.w1 & 0x0C0C0C0Cu,
            (raw.w1 >> 2) & 0x0C0C0C0Cu,
            (raw.w1 >> 4) & 0x0C0C0C0Cu};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            q_out[s] = Fq2CoarseQ2(st[s], s) + fv4[s];
        }
    } else if constexpr (Code == kFq4) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t xs[4] = {
            Fq2AlignBitC<24>(wm1, raw.w0),
            Fq2AlignBitC<16>(wm1, raw.w0),
            Fq2AlignBitC<8>(wm1, raw.w0),
            raw.w0};
        const uint32_t fv4[4] = {
            (raw.w1 << 2) & 0x0C0C0C0Cu,
            raw.w1 & 0x0C0C0C0Cu,
            (raw.w1 >> 2) & 0x0C0C0C0Cu,
            (raw.w1 >> 4) & 0x0C0C0C0Cu};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            q_out[s] = Fq2CoarseQ3(xs[s], s) + fv4[s];
        }
    } else if constexpr (Code == kFq5) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t xs[4] = {
            Fq2AlignBitC<24>(wm1, raw.w0),
            Fq2AlignBitC<16>(wm1, raw.w0),
            Fq2AlignBitC<8>(wm1, raw.w0),
            raw.w0};
        const uint32_t g3 = static_cast<uint32_t>(r >> 1) * 3u;
        auto grab = [&](uint32_t idx) -> uint32_t {
            const uint32_t a = __shfl(raw.f0, half_base | static_cast<int>(idx & 15u), 32);
            const uint32_t b = __shfl(raw.f1, half_base | static_cast<int>(idx & 7u), 32);
            return (idx < 16u) ? a : b;
        };
        const uint32_t u0 = grab(g3 + 0u);
        const uint32_t u1 = grab(g3 + 1u);
        const uint32_t u2 = grab(g3 + 2u);
        uint32_t fv[4];
        if ((r & 1) == 0) {
            fv[0] = u0 & 0x07070707u;
            fv[1] = (u0 >> 3) & 0x07070707u;
            fv[2] = u1 & 0x07070707u;
            fv[3] = (u1 >> 3) & 0x07070707u;
        } else {
            fv[0] = u2 & 0x07070707u;
            fv[1] = (u2 >> 3) & 0x07070707u;
            fv[2] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv[3] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t cw = Fq2CoarseQ3(xs[s], s);
            const uint32_t f7 = (fv[s] << 3) - fv[s];
            q_out[s] = ((cw << 2) + f7) ^ 0x80808080u;
        }
    } else if constexpr (Code == kFq6) {
        // kFq6: Q4 + 4f (3 * cw + 4 * f), signed i8 ^ 0x80
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t xs[4] = {
            (wm1 << 8) | (raw.w0 >> 24),
            (wm1 << 16) | (raw.w0 >> 16),
            (wm1 << 24) | (raw.w0 >> 8),
            raw.w0};
        const uint32_t fv[4] = {
            raw.wf0 & 0x0F0F0F0Fu,
            (raw.wf0 >> 4) & 0x0F0F0F0Fu,
            raw.wf1 & 0x0F0F0F0Fu,
            (raw.wf1 >> 4) & 0x0F0F0F0Fu};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t cw = Fq2CoarseQ4(xs[s], s);
            q_out[s] = (((cw << 1) + cw) + (fv[s] << 2)) ^ 0x80808080u;
        }
    } else if constexpr (Code == kFq5p5) {
        // kFq5p5: Q3 + 4f (L=24, 12 coarse words + 32 fine words; 3 * cw + 4 * f), signed i8 ^ 0x80
        const uint32_t start0 = (static_cast<uint32_t>(r) * 24u + 366u) % 384u;
        const uint32_t wi = start0 >> 5;
        const uint32_t bo = start0 & 31u;
        const uint32_t wi1 = (wi + 1u >= 12u) ? (wi - 11u) : (wi + 1u);
        const uint32_t wi2 = (wi + 2u >= 12u) ? (wi - 10u) : (wi + 2u);
        const uint32_t u0 = __shfl(raw.cw, half_base | static_cast<int>(wi), 32);
        const uint32_t u1 = __shfl(raw.cw, half_base | static_cast<int>(wi1), 32);
        const uint32_t u2 = __shfl(raw.cw, half_base | static_cast<int>(wi2), 32);
        const uint32_t rsh = 32u - bo;
        const uint32_t hi32 = Fq2AlignBit(u0, u1, rsh);
        const uint32_t lo32 = Fq2AlignBit(u1, u2, rsh);
        const uint32_t st[4] = {
            hi32 >> 8,
            (hi32 >> 2) & 0xFFFFFFu,
            Fq2AlignBitC<28>(hi32, lo32) & 0xFFFFFFu,
            Fq2AlignBitC<22>(hi32, lo32) & 0xFFFFFFu};
        const uint32_t fv[4] = {
            raw.wf0 & 0x0F0F0F0Fu,
            (raw.wf0 >> 4) & 0x0F0F0F0Fu,
            raw.wf1 & 0x0F0F0F0Fu,
            (raw.wf1 >> 4) & 0x0F0F0F0Fu};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t cw = Fq2CoarseQ3(st[s], s);
            q_out[s] = (((cw << 1) + cw) + (fv[s] << 2)) ^ 0x80808080u;
        }
    } else {
        // kFqPlain8: pre-XORed signed int8 tiles [N/16, K/16, 64] u32 (0 ALU unpack)
        q_out[0] = raw.q0;
        q_out[1] = raw.q1;
        q_out[2] = raw.q2;
        q_out[3] = raw.q3;
    }
}

template <int Code>
static __device__ __forceinline__ void Fq2DecodeTile(
    tf_ds_cgptr_t<uint32_t> tile, int r, int half_base, uint32_t q_out[4]) {
    Fq2UnpackTile<Code>(Fq2FetchRaw<Code>(tile, r), r, half_base, q_out);
}

/* Wave-local Block-128 WHT + dynamic A8 quantization (ZERO LDS, ZERO __syncthreads()!).
 * Wave32 = 32 lanes x 4 floats = 128 elements = 1 exact FITQ 2.0 A8 block. */
static __device__ __forceinline__ void Fq2WaveRotQuantBlock128(
    float v[4], const uint32_t* __restrict__ sign_in, uint32_t col0,
    uint32_t* __restrict__ dst_u32_blk, float* __restrict__ dst_scale, int32_t* __restrict__ dst_sum,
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

/* ============================================================================
 * 1. Zero-LDS Block-128 Input Rotation + A8 Quantization (any K % 128 == 0)
 * Grid: (rows, 1, 1), Block: 256 (8 waves, 0 B LDS, 0 barriers!).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_rot_q_b128(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 7;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * k);
    float* sc_row = act_scale + static_cast<uint64_t>(row) * n_blocks;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(row) * n_blocks;

    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blocks; b += 8u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        Fq2WaveRotQuantBlock128(v, sign_in, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
    }
}

/* ============================================================================
 * 2. Fused RMSNorm + Block-128 Input Rotation + A8 Quantization (q_norm -> wq_b, K=1280)
 * Writes exact BF16 out_norm AND Block-128 A8 in one launch.
 * Grid: (rows, 1, 1), Block: 256 (8 waves, 32 B LDS for RMS reduction only!).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_rmsnorm_rot_q_b128(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ out_norm, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx, int64_t ldo, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 7;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;
    uint16_t* o_row = out_norm + static_cast<uint64_t>(row) * ldo;

    __shared__ float s_red[8];
    float local_sq = 0.0f;
    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blocks; b += 8u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) local_sq = fmaf(v[i], v[i], local_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor(local_sq, off, 32);
    if (lane == 0) s_red[wave] = local_sq;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) s_red[0] = 1.0f / sqrtf(t / static_cast<float>(k) + eps);
    }
    __syncthreads();

    const float rinv = s_red[0];
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * k);
    float* sc_row = act_scale + static_cast<uint64_t>(row) * n_blocks;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(row) * n_blocks;

    for (uint32_t b = static_cast<uint32_t>(wave); b < n_blocks; b += 8u) {
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4], wv[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        tf_ds_load_bf16x4(w_norm + col0, wv);
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = tf_ds_bf16_rne(wv[i] * (v[i] * rinv));
            v[i] = __uint_as_float(q << 16);
            if (i == 0) p0 = q;
            else if (i == 1) p0 |= q << 16;
            else if (i == 2) p1 = q;
            else p1 |= q << 16;
        }
        reinterpret_cast<uint2*>(o_row + col0)[0] = make_uint2(p0, p1);
        Fq2WaveRotQuantBlock128(v, sign_in, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
    }
}

/* ============================================================================
 * 3. Multi-Group wo_a Zero-LDS Block-128 Rot+Quant (K=4096, 32 blocks/group)
 *    3a: plain (without RoPE)
 *    3b: fused inverse RoPE (prefill wo_a)
 *    3c: fused sparse-attn split merge + inverse RoPE (decode wo_a, 288 B LDS vs 16.5 KB!)
 * Grid: (rows, groups, 1), Block: 256 (8 waves, 4 blocks/wave).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_woa_rot_q_b128(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t groups, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(rows) || g >= static_cast<uint32_t>(groups)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t slot = g * static_cast<uint32_t>(rows) + row;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx + static_cast<uint64_t>(g) * 4096ULL;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(slot) * 4096ULL);
    float* sc_row = act_scale + static_cast<uint64_t>(slot) * 32ULL;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(slot) * 32ULL;

#pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        Fq2WaveRotQuantBlock128(v, sign_in, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_woa_rot_q_b128_rope(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    const float* __restrict__ cos_t, const float* __restrict__ sin_t, const int64_t* __restrict__ pos,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t groups, int32_t rd, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(rows) || g >= static_cast<uint32_t>(groups)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t slot = g * static_cast<uint32_t>(rows) + row;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx + static_cast<uint64_t>(g) * 4096ULL;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(slot) * 4096ULL);
    float* sc_row = act_scale + static_cast<uint64_t>(slot) * 32ULL;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(slot) * 32ULL;

    const int64_t p_row = pos[row];
    const uint32_t rope_start = 512u - static_cast<uint32_t>(rd);
    // Each head is 512 dims = 4 blocks of 128: wave & 3 selects the 128-dim quarter inside the head!
    const uint32_t d0 = (static_cast<uint32_t>(wave) & 3u) * 128u + static_cast<uint32_t>(lane) * 4u;
    const bool do_rope = (d0 >= rope_start);
    float c0 = 0.0f, c1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
    if (do_rope) {
        const uint32_t pair0 = (d0 - rope_start) >> 1;
        const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(rd >> 1) + pair0;
        c0 = cos_t[roff];      c1 = cos_t[roff + 1];
        s0 = -sin_t[roff];     s1 = -sin_t[roff + 1];
    }

#pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        if (do_rope) {
            const float re0 = fmaf(v[0], c0, -(v[1] * s0));
            const float im0 = fmaf(v[1], c0, v[0] * s0);
            const float re1 = fmaf(v[2], c1, -(v[3] * s1));
            const float im1 = fmaf(v[3], c1, v[2] * s1);
            v[0] = tf_ds_bf16_round_f32(re0);
            v[1] = tf_ds_bf16_round_f32(im0);
            v[2] = tf_ds_bf16_round_f32(re1);
            v[3] = tf_ds_bf16_round_f32(im1);
        }
        Fq2WaveRotQuantBlock128(v, sign_in, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_attn_merge_rope_rot_b128(
    const tf_ds_fitq_attn_rot1024_args a) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(a.rows) || g >= static_cast<uint32_t>(a.groups)) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[8][8];
    __shared__ float s_gl[8];

    const float* pm = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.pm));
    const float* pl = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.pl));
    const float* po = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.po));
    const float* sink = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.sink));
    const float* cos_t = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.cos_t));
    const float* sin_t = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.sin_t));
    const int64_t* pos = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(a.pos));
    const uint32_t* sign_in = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(a.sign_in));
    int8_t* act_i8 = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.act_i8));
    float* act_scale = reinterpret_cast<float*>(static_cast<uintptr_t>(a.act_scale));
    int32_t* act_sum = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(a.act_sum));

    const uint32_t splits = static_cast<uint32_t>(a.splits);
    if (tid < 8) {
        const uint32_t h = g * 8u + static_cast<uint32_t>(tid);
        const uint32_t hb = h >> 4, hh = h & 15u;
        const uint32_t base0 = (row * 2u + hb) * splits;
        float pm_v[8], pl_v[8];
        float gm = -1e30f;
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const uint32_t idx_s = (base0 + sp) * 16u + hh;
            pm_v[sp] = pm[idx_s];
            pl_v[sp] = pl[idx_s];
            gm = fmaxf(gm, pm_v[sp]);
        }
        float gl = 0.0f;
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const float w = expf(pm_v[sp] - gm);
            s_w[tid][sp] = w;
            gl = fmaf(pl_v[sp], w, gl);
        }
        s_gl[tid] = gl + expf(sink[h] - gm);
    }
    __syncthreads();

    const uint32_t slot = g * static_cast<uint32_t>(a.rows) + row;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(slot) * 4096ULL);
    float* sc_row = act_scale + static_cast<uint64_t>(slot) * 32ULL;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(slot) * 32ULL;

    const int64_t p_row = pos[row];
    const uint32_t rope_start = 512u - static_cast<uint32_t>(a.rd);
    const uint32_t d0 = (static_cast<uint32_t>(wave) & 3u) * 128u + static_cast<uint32_t>(lane) * 4u;
    const bool do_rope = (d0 >= rope_start);
    float c0 = 0.0f, c1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
    if (do_rope) {
        const uint32_t pair0 = (d0 - rope_start) >> 1;
        const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(a.rd >> 1) + pair0;
        c0 = cos_t[roff];      c1 = cos_t[roff + 1];
        s0 = -sin_t[roff];     s1 = -sin_t[roff + 1];
    }

#pragma unroll
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave); // 0..31
        const uint32_t h_loc = b >> 2;                             // 0..7
        const uint32_t h = g * 8u + h_loc;
        const uint32_t hb = h >> 4, hh = h & 15u;
        const uint32_t base0 = (row * 2u + hb) * splits;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const float w = s_w[h_loc][sp];
            const uint64_t po_off = (static_cast<uint64_t>((base0 + sp) * 16u + hh) << 9) + d0;
            const float4 pv = reinterpret_cast<const float4*>(po + po_off)[0];
            v[0] = fmaf(pv.x, w, v[0]);
            v[1] = fmaf(pv.y, w, v[1]);
            v[2] = fmaf(pv.z, w, v[2]);
            v[3] = fmaf(pv.w, w, v[3]);
        }
        const float gl = s_gl[h_loc];
        v[0] = tf_ds_bf16_round_f32(v[0] / gl);
        v[1] = tf_ds_bf16_round_f32(v[1] / gl);
        v[2] = tf_ds_bf16_round_f32(v[2] / gl);
        v[3] = tf_ds_bf16_round_f32(v[3] / gl);
        if (do_rope) {
            const float re0 = fmaf(v[0], c0, -(v[1] * s0));
            const float im0 = fmaf(v[1], c0, v[0] * s0);
            const float re1 = fmaf(v[2], c1, -(v[3] * s1));
            const float im1 = fmaf(v[3], c1, v[2] * s1);
            v[0] = tf_ds_bf16_round_f32(re0);
            v[1] = tf_ds_bf16_round_f32(im0);
            v[2] = tf_ds_bf16_round_f32(re1);
            v[3] = tf_ds_bf16_round_f32(im1);
        }
        const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
        Fq2WaveRotQuantBlock128(v, sign_in, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
    }
}

/* Shared WHT128 output unrotate + optional RoPE + optional FP32-add->BF16 + coalesced store (or direct FP32 store when !HasRotOut). */
template <bool OutBf16, bool WithRope = false, bool HasRotOut = true, bool AddBf16 = false>
static __device__ __forceinline__ void Fq2UnrotateStore(
    const float* __restrict__ epi_row, const uint32_t* __restrict__ out_signs,
    void* __restrict__ dst_row, uint32_t row_base, uint32_t out_col_base,
    int32_t accumulate, int lane,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, uint64_t row_idx = 0, int32_t rd = 0, int epi_swz = 0,
    const float* __restrict__ add_row = nullptr) {
    float v[4];
    const float4 fv = reinterpret_cast<const float4*>(epi_row)[lane ^ epi_swz];
    v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
    if constexpr (HasRotOut) {
        constexpr float kInvSqrt128 = 0.08838834764831844f;
        tf_ds_wht128(v);
        const uint32_t idx0 = row_base + static_cast<uint32_t>(lane) * 4u;
        const uint32_t sw = out_signs[idx0 >> 5];
        const uint32_t sb = idx0 & 31u;
        v[0] *= ((sw >> (sb + 0u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
        v[1] *= ((sw >> (sb + 1u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
        v[2] *= ((sw >> (sb + 2u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
        v[3] *= ((sw >> (sb + 3u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    }
    if constexpr (OutBf16) {
        if constexpr (AddBf16) {
            const float4 cur = reinterpret_cast<const float4*>(add_row + out_col_base + row_base)[lane];
            v[0] = cur.x + v[0];
            v[1] = cur.y + v[1];
            v[2] = cur.z + v[2];
            v[3] = cur.w + v[3];
        }
        if constexpr (WithRope) {
            const uint32_t col_in_head = (row_base & 511u) + static_cast<uint32_t>(lane) * 4u;
            const uint32_t rope_start = 512u - static_cast<uint32_t>(rd);
            if (col_in_head >= rope_start) {
                v[0] = tf_ds_bf16_round_f32(v[0]);
                v[1] = tf_ds_bf16_round_f32(v[1]);
                v[2] = tf_ds_bf16_round_f32(v[2]);
                v[3] = tf_ds_bf16_round_f32(v[3]);
                const uint32_t pair0 = (col_in_head - rope_start) >> 1;
                const int64_t p_row = tf_ds_gconst<int64_t>(reinterpret_cast<uintptr_t>(pos))[row_idx];
                const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(rd >> 1) + pair0;
                tf_ds_cgptr_t<float> cg = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(cos_t));
                tf_ds_cgptr_t<float> sg = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(sin_t));
                const float c0 = cg[roff], c1 = cg[roff + 1];
                const float s0 = sg[roff], s1 = sg[roff + 1];
                const float re0 = fmaf(v[0], c0, -(v[1] * s0));
                const float im0 = fmaf(v[0], s0, v[1] * c0);
                const float re1 = fmaf(v[2], c1, -(v[3] * s1));
                const float im1 = fmaf(v[2], s1, v[3] * c1);
                v[0] = re0; v[1] = im0; v[2] = re1; v[3] = im1;
            }
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v[0])) |
                   (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v[1])) << 16);
        packed.y = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v[2])) |
                   (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v[3])) << 16);
        reinterpret_cast<uint2*>(
            reinterpret_cast<__hip_bfloat16*>(dst_row) + out_col_base + row_base)[lane] = packed;
    } else {
        float4* dst4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(dst_row) + out_col_base + row_base) + lane;
        if (accumulate) {
            const float4 cur = *dst4;
            *dst4 = make_float4(cur.x + v[0], cur.y + v[1], cur.z + v[2], cur.w + v[3]);
        } else {
            *dst4 = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

/* ============================================================================
 * 4. Decode Block-128 GEMV (128 rows/block, Tile-Strided KSplit=4, 2x Pipelined, Block=512)
 *    - ks=0..3 owns tiles (ks, ks+4) inside EVERY 128-block -> 100% load-balanced for ALL K
 *      (including shared.w2 n_blk=9 & wq_b n_blk=10) + contiguous L1 sharing across ks!
 *    - 2x software-pipelined weight fetches overlap LPDDR5X latency with sdot4 compute.
 *    - 100% row-invariant across M=1..16 (and loops cleanly for arbitrary rows), FP32 s_row.
 * Grid: (N / 128, 1, 1), Block: 512.
 * ============================================================================ */
template <int Code, int MConst>
static __device__ __forceinline__ void Fq2DotRawTile(
    const Fq2RawTile<Code>& raw, tf_ds_cgptr_t<tf_ds_u32x4_t> act_r0,
    uint32_t nt_k, uint32_t tj, int r_in_tile, int half_base, int rr, int32_t i_acc[MConst]) {
    uint32_t q[4];
    Fq2UnpackTile<Code>(raw, r_in_tile, half_base, q);
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_0 = act_r0 + tj;
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_b = act_0;
    constexpr int kChunk = (MConst == 16 && (Code == kFq6 || Code == kFq5p5 || Code == kFqPlain8)) ? 2 : ((MConst <= 4) ? MConst : 4);
    constexpr int kKnown = (MConst == 16) ? 9 : ((MConst == 8) ? 5 : ((MConst == 4) ? 2 : 1));
#pragma unroll
    for (int mb = 0; mb < MConst; mb += kChunk) {
        tf_ds_u32x4_t av[kChunk];
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            const int i = mb + j;
            if (i < kKnown) {
                av[j] = act_b[static_cast<uint32_t>(j) * nt_k];
            } else {
                av[j] = (i < rr) ? act_b[static_cast<uint32_t>(j) * nt_k] : act_0[0];
            }
        }
#pragma unroll
        for (int j = 0; j < kChunk; ++j) i_acc[mb + j] = tf_ds_sdot4(q[0], av[j].x, i_acc[mb + j]);
#pragma unroll
        for (int j = 0; j < kChunk; ++j) i_acc[mb + j] = tf_ds_sdot4(q[1], av[j].y, i_acc[mb + j]);
#pragma unroll
        for (int j = 0; j < kChunk; ++j) i_acc[mb + j] = tf_ds_sdot4(q[2], av[j].z, i_acc[mb + j]);
#pragma unroll
        for (int j = 0; j < kChunk; ++j) i_acc[mb + j] = tf_ds_sdot4(q[3], av[j].w, i_acc[mb + j]);
        if constexpr (MConst > 4) {
            __builtin_amdgcn_sched_barrier(0);
            if (mb + kChunk < MConst) act_b += static_cast<uint32_t>(kChunk) * nt_k;
        }
    }
}

template <int Code, int MConst>
static __device__ __forceinline__ void Fq2DecBlock128Loop(
    tf_ds_cgptr_t<uint32_t> row_tiles, tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    uint32_t nt_k, uint32_t n_blk, uint32_t ks_uni, uint32_t blk_start,
    int r_in_tile, int half_base, int r0, int rr, float c_shift, float f_acc[16]) {
    constexpr uint32_t kW = Fq2TileWords<Code>();
#pragma unroll
    for (int i = 0; i < MConst; ++i) f_acc[i] = 0.0f;

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_r0 = act_v4 + static_cast<uint64_t>(r0) * nt_k;
    uint32_t b = blk_start;
    Fq2RawTile<Code> c0 = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((b << 3) + ks_uni) * kW, r_in_tile);
    Fq2RawTile<Code> c1 = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((b << 3) + ks_uni + 4u) * kW, r_in_tile);

#pragma clang loop unroll(disable)
    for (uint32_t s = 0; s < n_blk; ++s) {
        const bool has_next = (s + 1u < n_blk);
        const uint32_t bn = (b + 1u == n_blk) ? 0u : (b + 1u);
        Fq2RawTile<Code> n0{}, n1{};
        if (has_next) {
            n0 = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((bn << 3) + ks_uni) * kW, r_in_tile);
        }
        int32_t i_acc[MConst];
#pragma unroll
        for (int i = 0; i < MConst; ++i) i_acc[i] = 0;
        Fq2DotRawTile<Code, MConst>(c0, act_r0, nt_k, (b << 3) + ks_uni, r_in_tile, half_base, rr, i_acc);
        if (has_next) {
            n1 = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((bn << 3) + ks_uni + 4u) * kW, r_in_tile);
        }
        Fq2DotRawTile<Code, MConst>(c1, act_r0, nt_k, (b << 3) + ks_uni + 4u, r_in_tile, half_base, rr, i_acc);

#pragma unroll
        for (int i = 0; i < MConst; ++i) {
            if (i < rr) {
                const uint64_t idx = static_cast<uint64_t>(r0 + i) * n_blk + b;
                const float sc = act_scale[idx];
                const float v = (ks_uni == 0u)
                    ? (static_cast<float>(i_acc[i]) - c_shift * static_cast<float>(act_sum[idx]))
                    : static_cast<float>(i_acc[i]);
                f_acc[i] = fmaf(v, sc, f_acc[i]);
            }
        }
        c0 = n0;
        c1 = n1;
        b = bn;
    }
}

template <bool HasRotOut> struct Fq2DecEp;
template <> struct Fq2DecEp<false> {
    float tmp[3][8][128];
};
template <> struct Fq2DecEp<true> {
    float tmp[3][8][128];
    float y[8][128];
};

template <int Code, bool OutBf16, bool WithRope = false, bool HasRotOut = true, bool RotQOut = false>
static __device__ __forceinline__ void tf_ds_fq2_dec_body(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t blk_id, uint32_t out_col_base,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0,
    const uint32_t* __restrict__ sign_in_next = nullptr,
    float* __restrict__ out_act_scale = nullptr, int32_t* __restrict__ out_act_sum = nullptr) {
    (void)n;
    constexpr uint32_t kW = Fq2TileWords<Code>();
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7)); // 0..3
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    const uint32_t ti = blk_id * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    __shared__ Fq2DecEp<HasRotOut> ep;

    const float sr_v = s_row[blk_id * 128u + static_cast<uint32_t>(row_local)] * unit;
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(ti) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_u32x4_t>(reinterpret_cast<uintptr_t>(act_i8));
    const uint32_t blk_start = (blk_id * 3u) % n_blk;

    constexpr int kMaxPass = 16;
    for (int r0 = 0; r0 < rows; r0 += kMaxPass) {
        const int rr = min(kMaxPass, rows - r0);
        float f_acc[16];
        if (rr == 1) {
            Fq2DecBlock128Loop<Code, 1>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 4) {
            Fq2DecBlock128Loop<Code, 4>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 8 || kMaxPass == 8) {
            Fq2DecBlock128Loop<Code, 8>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else {
            Fq2DecBlock128Loop<Code, 16>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        }

#pragma unroll
        for (int pass = 0; pass < (kMaxPass / 8); ++pass) {
            const int sub = pass * 8;
            if (sub >= rr) break;
            const int sr_n = min(8, rr - sub);
            if (ks > 0u) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < sr_n) ep.tmp[ks - 1u][i][row_local] = f_acc[pass * 8 + i];
                }
            }
            __syncthreads();
            if constexpr (HasRotOut) {
                if (ks == 0u) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < sr_n) {
                            const float tot = f_acc[pass * 8 + i] + ep.tmp[0][i][row_local] + ep.tmp[1][i][row_local] + ep.tmp[2][i][row_local];
                            ep.y[i][row_local] = tot * sr_v;
                        }
                    }
                }
                __syncthreads();
                if (wave < sr_n) {
                    const uint64_t row_idx = static_cast<uint64_t>(r0 + sub + wave);
                    if constexpr (RotQOut) {
                        constexpr float kInvSqrt128 = 0.08838834764831844f;
                        const float4 fv = reinterpret_cast<const float4*>(ep.y[wave])[lane];
                        float v[4] = {fv.x, fv.y, fv.z, fv.w};
                        tf_ds_wht128(v);
                        const uint32_t idx0 = blk_id * 128u + static_cast<uint32_t>(lane) * 4u;
                        const uint32_t sw = out_signs[idx0 >> 5];
                        const uint32_t sb = idx0 & 31u;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float s = ((sw >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128;
                            v[i] = tf_ds_bf16_round_f32(v[i] * s);
                        }
                        const uint32_t b_out = (out_col_base >> 7) + blk_id;
                        const uint32_t col_out = b_out * 128u + static_cast<uint32_t>(lane) * 4u;
                        const uint32_t n_out_blk = static_cast<uint32_t>(ldy) >> 7;
                        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                            reinterpret_cast<int8_t*>(y) + row_idx * static_cast<uint64_t>(ldy));
                        float* dst_sc = out_act_scale + row_idx * n_out_blk;
                        int32_t* dst_sm = out_act_sum + row_idx * n_out_blk;
                        Fq2WaveRotQuantBlock128(
                            v, sign_in_next, col_out, dst_u32 + b_out * 32u, dst_sc + b_out, dst_sm + b_out, lane);
                    } else {
                        void* dst_row = OutBf16
                            ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                            : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                        Fq2UnrotateStore<OutBf16, WithRope, true>(
                            ep.y[wave], out_signs, dst_row, blk_id * 128u, out_col_base,
                            accumulate, lane, cos_t, sin_t, pos, row_idx, rd);
                    }
                }
            } else {
                // Unrotated-output LM head (rot_out=1, FP32): ks==0 stores directly (0 ep.y LDS, -1 barrier).
                if (ks == 0u) {
                    const uint32_t col = out_col_base + blk_id * 128u + static_cast<uint32_t>(row_local);
                    float* y_ptr = reinterpret_cast<float*>(y);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < sr_n) {
                            const float tot = f_acc[pass * 8 + i] + ep.tmp[0][i][row_local] + ep.tmp[1][i][row_local] + ep.tmp[2][i][row_local];
                            const float val = tot * sr_v;
                            const uint64_t idx = static_cast<uint64_t>(r0 + sub + i) * static_cast<uint64_t>(ldy) + col;
                            y_ptr[idx] = accumulate ? (y_ptr[idx] + val) : val;
                        }
                    }
                }
            }
            if ((pass == 0 && rr > 8) || (r0 + kMaxPass < rows && (pass + 1 == (kMaxPass / 8) || rr <= 8))) __syncthreads();
        }
    }
}

/* ============================================================================
 * 5. Prefill Block-128 INT8-WMMA GEMM: BM=64, BN=128, BK=128 (1:1 aligned to A8 block!)
 *    Block=256 (8 waves, 16 KiB LDS -> 4 WGs/CU = 16 waves/SIMD, 0 spills).
 * Grid: (((m + 63) / 64) * (n / 128), 1, 1), Block: 256.
 * ============================================================================ */
template <int Code, bool OutBf16, bool WithRope = false, bool HasRotOut = true>
static __device__ __forceinline__ void tf_ds_fq2_pre_body(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t out_col_base,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0) {
    constexpr uint32_t kW = Fq2TileWords<Code>();
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + 63) >> 6;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 8, tile_m, tile_n)) return;

    const int row0 = tile_m * 64;
    const int m_rows = min(64, m - row0);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[8][4][16];  // 8,192 B (8 tiles = 1 exact 128-block!)
            float sc[64];
            float sm[64];
        } k;
        float epi[32][128];             // 16,384 B
    } sh;

    const uint32_t ti = static_cast<uint32_t>(tile_n) * 8u + static_cast<uint32_t>(wave);
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(ti) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_i32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_i32x4_t>(reinterpret_cast<uintptr_t>(act_i8));

    float f_acc[4][8];
    float s_row_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int l = 0; l < 8; ++l) f_acc[j][l] = 0.0f;

    const uint32_t blk_start = (static_cast<uint32_t>(bid) * 5u) % n_blk;

    for (uint32_t bs = 0; bs < n_blk; ++bs) {
        uint32_t bi = blk_start + bs;
        if (bi >= n_blk) bi -= n_blk;
        const uint32_t tj0 = bi << 3;

        // Cooperatively load 64 x 8 = 512 int8x16 activation vectors (2 passes of 256 threads)
#pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t idx = pass * 256u + static_cast<uint32_t>(tid);
            const uint32_t rm = idx >> 3;  // 0..63
            const uint32_t dt = idx & 7u;  // 0..7
            sh.k.b[dt][rm >> 4][(rm & 15u) ^ dt] =
                (static_cast<int>(rm) < m_rows)
                    ? act_v4[static_cast<uint64_t>(row0 + static_cast<int>(rm)) * nt_k + tj0 + dt]
                    : tf_ds_i32x4_t{0, 0, 0, 0};
        }
        if (tid < 64) {
            if (tid < m_rows) {
                const uint64_t sidx = static_cast<uint64_t>(row0 + tid) * n_blk + bi;
                sh.k.sc[tid] = act_scale[sidx];
                sh.k.sm[tid] = static_cast<float>(act_sum[sidx]);
            } else {
                sh.k.sc[tid] = 0.0f;
                sh.k.sm[tid] = 0.0f;
            }
        }
        tf_ds_lds_sync();

        tf_ds_i32x8_t i_acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) i_acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

        // 8 tiles = 4 pairs of dual-half-wave cooperative decode!
#pragma unroll
        for (uint32_t dt = 0; dt < 8u; dt += 2u) {
            uint32_t qm[4];
            Fq2DecodeTile<Code>(
                row_tiles + static_cast<uint64_t>(tj0 + dt + static_cast<uint32_t>(half_id)) * kW,
                sub_lane, half_base, qm);
            uint32_t qo[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) qo[c] = tf_ds_xor_lane16_u32(qm[c]);
            tf_ds_i32x4_t a0 = {
                static_cast<int>(half_id == 0 ? qm[0] : qo[0]),
                static_cast<int>(half_id == 0 ? qm[1] : qo[1]),
                static_cast<int>(half_id == 0 ? qm[2] : qo[2]),
                static_cast<int>(half_id == 0 ? qm[3] : qo[3])};
            tf_ds_i32x4_t a1 = {
                static_cast<int>(half_id == 0 ? qo[0] : qm[0]),
                static_cast<int>(half_id == 0 ? qo[1] : qm[1]),
                static_cast<int>(half_id == 0 ? qo[2] : qm[2]),
                static_cast<int>(half_id == 0 ? qo[3] : qm[3])};
            const uint32_t sl0 = static_cast<uint32_t>(sub_lane) ^ dt;
            const uint32_t sl1 = static_cast<uint32_t>(sub_lane) ^ (dt + 1u);
            i_acc[0] = tf_ds_wmma_i8(a0, sh.k.b[dt][0][sl0], i_acc[0]);
            i_acc[1] = tf_ds_wmma_i8(a0, sh.k.b[dt][1][sl0], i_acc[1]);
            i_acc[2] = tf_ds_wmma_i8(a0, sh.k.b[dt][2][sl0], i_acc[2]);
            i_acc[3] = tf_ds_wmma_i8(a0, sh.k.b[dt][3][sl0], i_acc[3]);
            i_acc[0] = tf_ds_wmma_i8(a1, sh.k.b[dt + 1u][0][sl1], i_acc[0]);
            i_acc[1] = tf_ds_wmma_i8(a1, sh.k.b[dt + 1u][1][sl1], i_acc[1]);
            i_acc[2] = tf_ds_wmma_i8(a1, sh.k.b[dt + 1u][2][sl1], i_acc[2]);
            i_acc[3] = tf_ds_wmma_i8(a1, sh.k.b[dt + 1u][3][sl1], i_acc[3]);
        }

        // Exact Block-128 FP32 fold (FORMAT.md §2.2 factored-centre: zero in-loop subtraction!)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ml = j * 16 + sub_lane;
            const float sc = sh.k.sc[ml];
            s_row_sum[j] = fmaf(sh.k.sm[ml], sc, s_row_sum[j]);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                f_acc[j][l] = fmaf(static_cast<float>(i_acc[j][l]), sc, f_acc[j][l]);
            }
        }
        tf_ds_lds_sync();
    }

    const float* s_row_blk = s_row + static_cast<uint32_t>(tile_n) * 128u;
    float sr_reg[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) sr_reg[l] = s_row_blk[wave * 16 + 2 * l + half_id] * unit;

#pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int base_m = st * 32;
        if (base_m >= m_rows) break;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = st * 2 + jj;
            const int ml = base_m + jj * 16 + sub_lane;
            if (ml < m_rows) {
                const float sub_v = c_shift * s_row_sum[j];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sh.epi[jj * 16 + sub_lane][wave * 16 + 2 * l + half_id] =
                        (f_acc[j][l] - sub_v) * sr_reg[l];
                }
            }
        }
        tf_ds_lds_sync();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = base_m + epi_r;
            if (out_ml < m_rows) {
                const uint64_t row_idx = static_cast<uint64_t>(row0 + out_ml);
                void* dst_row = OutBf16
                    ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                    : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                Fq2UnrotateStore<OutBf16, WithRope, HasRotOut>(
                    sh.epi[epi_r], out_signs, dst_row, static_cast<uint32_t>(tile_n) * 128u,
                    out_col_base, accumulate, lane, cos_t, sin_t, pos, row_idx, rd);
            }
        }
        if (st == 0 && 32 < m_rows) tf_ds_lds_sync();
    }
}

struct Fq2WoaGroup {
    const uint32_t* st;
    const float* sr;
    const uint32_t* os;
    const int8_t* act_i8;
    const float* act_scale;
    const int32_t* act_sum;
    uint32_t out_col_base;
};

static __device__ __forceinline__ Fq2WoaGroup Fq2WoaSelectGroup(
    uint32_t g,
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    int32_t n_group, int32_t k, int32_t rows) {
    const uint32_t slot_off = g * static_cast<uint32_t>(rows);
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    return {
        (g == 0) ? st0 : (g == 1) ? st1 : (g == 2) ? st2 : st3,
        (g == 0) ? sr0 : (g == 1) ? sr1 : (g == 2) ? sr2 : sr3,
        (g == 0) ? os0 : (g == 1) ? os1 : (g == 2) ? os2 : os3,
        act_i8 + static_cast<uint64_t>(slot_off) * k,
        act_scale + static_cast<uint64_t>(slot_off) * n_blk,
        act_sum + static_cast<uint64_t>(slot_off) * n_blk,
        g * static_cast<uint32_t>(n_group),
    };
}

/* Instantiate Decode + Prefill entry points for fq3p5, fq4, fq5, fq6 */
#define DEFINE_FQ2_KERNELS(NAME, CODE)                                                              \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))                   \
tf_ds_fq2_dec_##NAME##_f32(                                                                         \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,                                      \
    float unit, float c_shift, int32_t accumulate) {                                                \
    tf_ds_fq2_dec_body<CODE, false, false, true>(                                                   \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);                             \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))                   \
tf_ds_fq2_dec_##NAME##_bf16(                                                                        \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,                             \
    float unit, float c_shift) {                                                                    \
    tf_ds_fq2_dec_body<CODE, true, false, true>(                                                    \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, n, k, rows, ldy, unit, c_shift, 0, blockIdx.x, 0u);                                      \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))                   \
tf_ds_fq2_pre_##NAME##_f32(                                                                         \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                         \
    float unit, float c_shift, int32_t accumulate) {                                                \
    tf_ds_fq2_pre_body<CODE, false, false, true>(                                                   \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, accumulate, 0u);                                            \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))                   \
tf_ds_fq2_pre_##NAME##_bf16(                                                                        \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                \
    float unit, float c_shift) {                                                                    \
    tf_ds_fq2_pre_body<CODE, true, false, true>(                                                    \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0, 0u);                                                     \
}

DEFINE_FQ2_KERNELS(fq3p5,  kFq3p5)
DEFINE_FQ2_KERNELS(fq4,    kFq4)
DEFINE_FQ2_KERNELS(fq5,    kFq5)
DEFINE_FQ2_KERNELS(fq5p5,  kFq5p5)
DEFINE_FQ2_KERNELS(fq6,    kFq6)
DEFINE_FQ2_KERNELS(plain8, kFqPlain8)

/* Fused wq_b forward RoPE (fq4 & fq3p5) */
#define DEFINE_FQ2_ROPE_KERNELS(NAME, CODE)                                                         \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))                   \
tf_ds_fq2_dec_##NAME##_bf16_rope(                                                                   \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, const float* cos_t, const float* sin_t, const int64_t* pos,                  \
    int32_t n, int32_t k, int32_t rows, int32_t rd, int64_t ldy, float unit, float c_shift) {       \
    tf_ds_fq2_dec_body<CODE, true, true, true>(                                                     \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, n, k, rows, ldy, unit, c_shift, 0, blockIdx.x, 0u, cos_t, sin_t, pos, rd);               \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))                   \
tf_ds_fq2_pre_##NAME##_bf16_rope(                                                                   \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, const float* cos_t, const float* sin_t, const int64_t* pos,                  \
    int32_t m, int32_t n, int32_t k, int32_t rd, int64_t ldy, float unit, float c_shift) {          \
    tf_ds_fq2_pre_body<CODE, true, true, true>(                                                     \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0, 0u, cos_t, sin_t, pos, rd);                              \
}

DEFINE_FQ2_ROPE_KERNELS(fq3p5,  kFq3p5)
DEFINE_FQ2_ROPE_KERNELS(fq4,    kFq4)
DEFINE_FQ2_ROPE_KERNELS(fq5p5,  kFq5p5)
DEFINE_FQ2_ROPE_KERNELS(fq6,    kFq6)
DEFINE_FQ2_ROPE_KERNELS(plain8, kFqPlain8)

/* Fused 4-group wo_a (fq3p5 & fq4) decode & prefill */
#define DEFINE_FQ2_WOA_KERNELS(NAME, CODE)                                                          \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))                   \
tf_ds_fq2_woa_dec_##NAME##_bf16(                                                                    \
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,             \
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,                         \
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,             \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,                    \
    int64_t ldy, float unit, float c_shift) {                                                       \
    const uint32_t g = blockIdx.y;                                                                  \
    if (g >= static_cast<uint32_t>(groups)) return;                                                 \
    const Fq2WoaGroup wg = Fq2WoaSelectGroup(                                                       \
        g, st0, st1, st2, st3, sr0, sr1, sr2, sr3, os0, os1, os2, os3,                              \
        act_i8, act_scale, act_sum, n_group, k, rows);                                              \
    tf_ds_fq2_dec_body<CODE, true, false, true>(                                                    \
        wg.st, wg.sr, wg.os, wg.act_i8, wg.act_scale, wg.act_sum,                                   \
        y, n_group, k, rows, ldy, unit, c_shift, 0, blockIdx.x, wg.out_col_base);                   \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))                   \
tf_ds_fq2_woa_pre_##NAME##_bf16(                                                                    \
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,             \
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,                         \
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,             \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,                    \
    int64_t ldy, float unit, float c_shift) {                                                       \
    const uint32_t g = blockIdx.y;                                                                  \
    if (g >= static_cast<uint32_t>(groups)) return;                                                 \
    const Fq2WoaGroup wg = Fq2WoaSelectGroup(                                                       \
        g, st0, st1, st2, st3, sr0, sr1, sr2, sr3, os0, os1, os2, os3,                              \
        act_i8, act_scale, act_sum, n_group, k, rows);                                              \
    tf_ds_fq2_pre_body<CODE, true, false, true>(                                                    \
        wg.st, wg.sr, wg.os, wg.act_i8, wg.act_scale, wg.act_sum,                                   \
        y, rows, n_group, k, ldy, unit, c_shift, 0, wg.out_col_base);                               \
}

DEFINE_FQ2_WOA_KERNELS(fq3p5,  kFq3p5)
DEFINE_FQ2_WOA_KERNELS(fq4,    kFq4)
DEFINE_FQ2_WOA_KERNELS(plain8, kFqPlain8)

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
tf_ds_fq2_woa_dec_plain8_rot_q_b128(
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,
    const uint32_t* sign_in_wob,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    int8_t* out_act_i8, float* out_act_scale, int32_t* out_act_sum,
    int32_t n_group, int32_t k, int32_t groups, int32_t rows,
    int64_t ldy, float unit, float c_shift) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(groups)) return;
    const Fq2WoaGroup wg = Fq2WoaSelectGroup(
        g, st0, st1, st2, st3, sr0, sr1, sr2, sr3, os0, os1, os2, os3,
        act_i8, act_scale, act_sum, n_group, k, rows);
    tf_ds_fq2_dec_body<kFqPlain8, true, false, true, true>(
        wg.st, wg.sr, wg.os, wg.act_i8, wg.act_scale, wg.act_sum,
        out_act_i8, n_group, k, rows, ldy, unit, c_shift, 0, blockIdx.x, wg.out_col_base,
        nullptr, nullptr, nullptr, 0, sign_in_wob, out_act_scale, out_act_sum);
}

/* Unrotated-output LM head (rot_out=1, out_signs unused) for fq4, fq5 & fq6 -> FP32 logits */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
tf_ds_fq2_head_fq4_f32(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fq2_dec_body<kFq4, false, false, false>(
        streams, s_row, out_signs, act_i8, act_scale, act_sum,
        y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
tf_ds_fq2_head_fq5_f32(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fq2_dec_body<kFq5, false, false, false>(
        streams, s_row, out_signs, act_i8, act_scale, act_sum,
        y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
tf_ds_fq2_head_fq6_f32(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fq2_dec_body<kFq6, false, false, false>(
        streams, s_row, out_signs, act_i8, act_scale, act_sum,
        y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512)))
tf_ds_fq2_head_plain8_f32(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fq2_dec_body<kFqPlain8, false, false, false>(
        streams, s_row, out_signs, act_i8, act_scale, act_sum,
        y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);
}

/* ============================================================================
 * 6. High-CU Small-N Fused Dual-Output Decode (BN=32, KSplit=8, Block=256, 7 KiB LDS)
 *    - Eliminates 40-CU underfill on wq_a+wkv (56 WGs vs 10+4) and shared.w1+w3 (72 WGs vs 9+9).
 *    - Wave-uniform ks = wave (0..7) enables scalar s_load_b128 for act_i8 (-940 us vs BN=16!):
 *      each wave owns 1 tile (b*8 + ks) per 128-block -> ZERO inner loop, 2x software-pipelined
 *      across K blocks, 100% row-invariant across M=1..16.
 *    - Writes rotated FP32 outputs to tiny L2-hot scratch (y1_rot, y2_rot) for Zero-LDS epilogues.
 * Grid: ((n1 + n2) / 32, 1, 1), Block: 256.
 * ============================================================================ */
template <int Code, int MConst>
static __device__ __forceinline__ void Fq2DecSmallLoop(
    tf_ds_cgptr_t<uint32_t> row_tiles, tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    uint32_t nt_k, uint32_t n_blk, uint32_t ks_uni, uint32_t blk_start,
    int r_in_tile, int half_base, int r0, int rr, float c_shift, float f_acc[16]) {
    constexpr uint32_t kW = Fq2TileWords<Code>();
#pragma unroll
    for (int i = 0; i < MConst; ++i) f_acc[i] = 0.0f;

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_r0 = act_v4 + static_cast<uint64_t>(r0) * nt_k;
    uint32_t b = blk_start;
    Fq2RawTile<Code> cur = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((b << 3) + ks_uni) * kW, r_in_tile);

#pragma clang loop unroll(disable)
    for (uint32_t s = 0; s < n_blk; ++s) {
        const bool has_next = (s + 1u < n_blk);
        const uint32_t bn = (b + 1u == n_blk) ? 0u : (b + 1u);
        Fq2RawTile<Code> nxt{};
        if (has_next) {
            nxt = Fq2FetchRaw<Code>(row_tiles + static_cast<uint64_t>((bn << 3) + ks_uni) * kW, r_in_tile);
        }
        int32_t i_acc[MConst];
#pragma unroll
        for (int i = 0; i < MConst; ++i) i_acc[i] = 0;
        Fq2DotRawTile<Code, MConst>(cur, act_r0, nt_k, (b << 3) + ks_uni, r_in_tile, half_base, rr, i_acc);
#pragma unroll
        for (int i = 0; i < MConst; ++i) {
            if (i < rr) {
                const uint64_t idx = static_cast<uint64_t>(r0 + i) * n_blk + b;
                const float sc = act_scale[idx];
                const float v = (ks_uni == 0u)
                    ? (static_cast<float>(i_acc[i]) - c_shift * static_cast<float>(act_sum[idx]))
                    : static_cast<float>(i_acc[i]);
                f_acc[i] = fmaf(v, sc, f_acc[i]);
            }
        }
        cur = nxt;
        b = bn;
    }
}

template <int Code>
static __device__ __forceinline__ void tf_ds_fq2_dec_small2_body(
    const uint32_t* __restrict__ streams1, const float* __restrict__ s_row1,
    const uint32_t* __restrict__ streams2, const float* __restrict__ s_row2,
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
    const int32_t* __restrict__ act_sum,
    float* __restrict__ y1_rot, float* __restrict__ y2_rot,
    int32_t n1, int32_t n2, int32_t k, int32_t rows,
    float unit1, float unit2, float c_shift) {
    constexpr uint32_t kW = Fq2TileWords<Code>();
    const uint32_t nb1 = static_cast<uint32_t>(n1) >> 5;
    const uint32_t g = blockIdx.x;
    const bool is2 = (g >= nb1);
    const uint32_t blk32 = is2 ? (g - nb1) : g;
    const uint32_t* streams = is2 ? streams2 : streams1;
    const float* s_row = is2 ? s_row2 : s_row1;
    float* y_rot = is2 ? y2_rot : y1_rot;
    const uint32_t n_cur = static_cast<uint32_t>(is2 ? n2 : n1);
    const float unit = is2 ? unit2 : unit1;

    const int tid = threadIdx.x;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 5)); // 0..7
    const int lane = tid & 31;
    const int r_in_tile = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    const uint32_t ti = blk32 * 2u + static_cast<uint32_t>(half_id);

    __shared__ float s_tmp[7][8][32]; // 7,168 B LDS -> up to 4 WGs/CU

    const float sr_v = s_row[blk32 * 32u + static_cast<uint32_t>(lane)] * unit;
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(ti) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_u32x4_t>(reinterpret_cast<uintptr_t>(act_i8));
    const uint32_t blk_start = (blk32 * 3u) % n_blk;

    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int rr = min(16, rows - r0);
        float f_acc[16];
        if (rr == 1) {
            Fq2DecSmallLoop<Code, 1>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 4) {
            Fq2DecSmallLoop<Code, 4>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 8) {
            Fq2DecSmallLoop<Code, 8>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else {
            Fq2DecSmallLoop<Code, 16>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        }
        for (int sub = 0; sub < rr; sub += 8) {
            const int sr_n = min(8, rr - sub);
            if (ks > 0u) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < sr_n) s_tmp[ks - 1u][i][lane] = f_acc[sub + i];
                }
            }
            __syncthreads();
            if (ks == 0u) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < sr_n) {
                        const float tot = f_acc[sub + i] +
                            s_tmp[0][i][lane] + s_tmp[1][i][lane] + s_tmp[2][i][lane] +
                            s_tmp[3][i][lane] + s_tmp[4][i][lane] + s_tmp[5][i][lane] +
                            s_tmp[6][i][lane];
                        y_rot[static_cast<uint64_t>(r0 + sub + i) * n_cur + blk32 * 32u + static_cast<uint32_t>(lane)] = tot * sr_v;
                    }
                }
            }
            if (sub + 8 < rr || r0 + 16 < rows) __syncthreads();
        }
    }
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
tf_ds_fq2_dec_small2_fq4(
    const uint32_t* streams1, const float* s_row1,
    const uint32_t* streams2, const float* s_row2,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y1_rot, float* y2_rot,
    int32_t n1, int32_t n2, int32_t k, int32_t rows,
    float unit1, float unit2, float c_shift) {
    tf_ds_fq2_dec_small2_body<kFq4>(
        streams1, s_row1, streams2, s_row2, act_i8, act_scale, act_sum,
        y1_rot, y2_rot, n1, n2, k, rows, unit1, unit2, c_shift);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256)))
tf_ds_fq2_dec_small2_fq5(
    const uint32_t* streams1, const float* s_row1,
    const uint32_t* streams2, const float* s_row2,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y1_rot, float* y2_rot,
    int32_t n1, int32_t n2, int32_t k, int32_t rows,
    float unit1, float unit2, float c_shift) {
    tf_ds_fq2_dec_small2_body<kFq5>(
        streams1, s_row1, streams2, s_row2, act_i8, act_scale, act_sum,
        y1_rot, y2_rot, n1, n2, k, rows, unit1, unit2, c_shift);
}

/* Zero-LDS Wave32 Dual-Output WHT128 Unrotate -> BF16 (epilogue for wq_a + wkv small2).
 * Grid: (rows, (n1 + n2) / 128, 1), Block: 32 (0 B LDS, 0 barriers). */
extern "C" __global__ void __launch_bounds__(32) tf_ds_fq2_unrot2_bf16(
    const float* __restrict__ y1_rot, const uint32_t* __restrict__ out_signs1, __hip_bfloat16* __restrict__ out1,
    const float* __restrict__ y2_rot, const uint32_t* __restrict__ out_signs2, __hip_bfloat16* __restrict__ out2,
    int32_t n1, int32_t n2, int32_t rows, int64_t ldo1, int64_t ldo2) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const uint32_t nb1 = static_cast<uint32_t>(n1) >> 7;
    const uint32_t blk = blockIdx.y;
    const bool is2 = (blk >= nb1);
    const uint32_t b = is2 ? (blk - nb1) : blk;
    const int lane = threadIdx.x & 31;
    const float* src = (is2 ? y2_rot : y1_rot) +
        static_cast<uint64_t>(row) * static_cast<uint64_t>(is2 ? n2 : n1) + b * 128u;
    void* dst_row = reinterpret_cast<__hip_bfloat16*>(is2 ? out2 : out1) +
        static_cast<uint64_t>(row) * static_cast<uint64_t>(is2 ? ldo2 : ldo1);
    Fq2UnrotateStore<true, false, true>(src, is2 ? out_signs2 : out_signs1, dst_row, b * 128u, 0u, 0, lane);
}

/* Zero-LDS Wave32 Fused WHT128 Unrotate(w1, w3) + BF16 SwiGLU + Block-128 Rot+A8 Quant for shared.w2!
 * Eliminates dense.swiglu + rot_q_b128 + b.g/b.u/b.h VRAM roundtrips (0-ULP bit-exact!).
 * Grid: (rows, n / 128, 1), Block: 32 (0 B LDS, 0 barriers). */
extern "C" __global__ void __launch_bounds__(32) tf_ds_fq2_unrot_swiglu_rot_q_b128(
    const float* __restrict__ y1_rot, const uint32_t* __restrict__ out_signs1,
    const float* __restrict__ y3_rot, const uint32_t* __restrict__ out_signs3,
    const uint32_t* __restrict__ sign_in_w2,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t n, int32_t rows, float limit) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const uint32_t b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
    const uint64_t roff = static_cast<uint64_t>(row) * static_cast<uint64_t>(n) + col0;

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const float4 g4 = reinterpret_cast<const float4*>(y1_rot + roff)[0];
    const float4 u4 = reinterpret_cast<const float4*>(y3_rot + roff)[0];
    float g[4] = {g4.x, g4.y, g4.z, g4.w};
    float u[4] = {u4.x, u4.y, u4.z, u4.w};
    tf_ds_wht128(g);
    tf_ds_wht128(u);

    const uint32_t sw1 = out_signs1[col0 >> 5];
    const uint32_t sw3 = out_signs3[col0 >> 5];
    const uint32_t sb = col0 & 31u;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gi = g[i] * (((sw1 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
        const float ui = u[i] * (((sw3 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
        v[i] = tf_ds_bf16_round_f32(tf_ds_act_swiglu_clamp(gi, ui, limit));
    }

    const uint32_t n_blocks = static_cast<uint32_t>(n) >> 7;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n));
    float* sc_row = act_scale + static_cast<uint64_t>(row) * n_blocks;
    int32_t* sm_row = act_sum + static_cast<uint64_t>(row) * n_blocks;
    Fq2WaveRotQuantBlock128(v, sign_in_w2, col0, dst_u32 + b * 32u, sc_row + b, sm_row + b, lane);
}

/* ============================================================================
 * 7. Long-Prefill Wide Block-128 INT8-WMMA GEMM: unified template for
 *    - BM=128 (BK=128, 2M x 2N/wave, 32 KiB LDS, 2x weight reuse, 1 block/iter)
 *    - BM=256 (BK=64,  4M x 2N/wave, 32 KiB LDS, 4x weight reuse, 2 half-iters/block)
 *    BN=128, Block=512 (16 waves = 4wm x 4wn), 2x SW prefetch, LDS weight sharing,
 *    and FORMAT.md §2.2 Factored-centre epilogue (zero in-loop act_sum subtraction!).
 * Grid: (((m + BM - 1) / BM) * (n / 128), 1, 1), Block: 512.
 * ============================================================================ */
/* Prefill-optimized raw tile fetch/unpack for pre_wide_body:
 * - kFq3p5: prefetches {cw, w1} (2 VGPRs, 100% overlapped with WMMA) and unpacks via Fq2UnpackTile.
 * - kFq5:   prefetches {w0, u0, u1, u2} directly (100% overlapped with WMMA + eliminates 12 ds_bpermute/iter!).
 * - kFq4/kFq6: identical to Fq2FetchRaw/Fq2UnpackTile. */
template <int Code> struct Fq2WideRaw;
template <> struct Fq2WideRaw<kFq3p5> { uint32_t cw, w1; };
template <> struct Fq2WideRaw<kFq4>   { uint32_t w0, w1; };
template <> struct Fq2WideRaw<kFq5>      { uint32_t w0, u0, u1, u2; };
template <> struct Fq2WideRaw<kFq6>      { uint32_t w0, wf0, wf1; };
template <> struct Fq2WideRaw<kFq5p5>    { uint32_t cw, wf0, wf1; };
template <> struct Fq2WideRaw<kFqPlain8> { uint32_t q0, q1, q2, q3; };

template <int Code>
static __device__ __forceinline__ Fq2WideRaw<Code> Fq2FetchWide(
    tf_ds_cgptr_t<uint32_t> tile, int r) {
    if constexpr (Code == kFq3p5) {
        return {(r < 12) ? tile[r] : 0u, tile[12 + r]};
    } else if constexpr (Code == kFq4) {
        return {tile[r], tile[16 + r]};
    } else if constexpr (Code == kFq5) {
        const uint32_t g3 = 16u + static_cast<uint32_t>(r >> 1) * 3u;
        return {tile[r], tile[g3 + 0u], tile[g3 + 1u], tile[g3 + 2u]};
    } else if constexpr (Code == kFq6) {
        const uint2 wf = reinterpret_cast<tf_ds_cgptr_t<uint2>>(tile + 16)[r];
        return {tile[r], wf.x, wf.y};
    } else if constexpr (Code == kFq5p5) {
        const uint2 wf = reinterpret_cast<tf_ds_cgptr_t<uint2>>(tile + 12)[r];
        return {(r < 12) ? tile[r] : 0u, wf.x, wf.y};
    } else {
        const uint4 v = reinterpret_cast<tf_ds_cgptr_t<uint4>>(tile)[r];
        return {v.x, v.y, v.z, v.w};
    }
}

template <int Code>
static __device__ __forceinline__ void Fq2UnpackWide(
    const Fq2WideRaw<Code>& raw, int r, int half_base, uint32_t q_out[4]) {
    if constexpr (Code == kFq3p5) {
        const Fq2RawTile<kFq3p5> r35{raw.cw, raw.w1};
        Fq2UnpackTile<kFq3p5>(r35, r, half_base, q_out);
    } else if constexpr (Code == kFq4) {
        const Fq2RawTile<kFq4> r4{raw.w0, raw.w1};
        Fq2UnpackTile<kFq4>(r4, r, half_base, q_out);
    } else if constexpr (Code == kFq5) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t xs[4] = {
            Fq2AlignBitC<24>(wm1, raw.w0),
            Fq2AlignBitC<16>(wm1, raw.w0),
            Fq2AlignBitC<8>(wm1, raw.w0),
            raw.w0};
        const uint32_t u0 = raw.u0, u1 = raw.u1, u2 = raw.u2;
        uint32_t fv[4];
        if ((r & 1) == 0) {
            fv[0] = u0 & 0x07070707u;
            fv[1] = (u0 >> 3) & 0x07070707u;
            fv[2] = u1 & 0x07070707u;
            fv[3] = (u1 >> 3) & 0x07070707u;
        } else {
            fv[0] = u2 & 0x07070707u;
            fv[1] = (u2 >> 3) & 0x07070707u;
            fv[2] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv[3] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t cw = Fq2CoarseQ3(xs[s], s);
            const uint32_t f7 = (fv[s] << 3) - fv[s];
            q_out[s] = ((cw << 2) + f7) ^ 0x80808080u;
        }
    } else if constexpr (Code == kFq6) {
        const Fq2RawTile<kFq6> r6{raw.w0, raw.wf0, raw.wf1};
        Fq2UnpackTile<kFq6>(r6, r, half_base, q_out);
    } else if constexpr (Code == kFq5p5) {
        const Fq2RawTile<kFq5p5> r55{raw.cw, raw.wf0, raw.wf1};
        Fq2UnpackTile<kFq5p5>(r55, r, half_base, q_out);
    } else {
        q_out[0] = raw.q0;
        q_out[1] = raw.q1;
        q_out[2] = raw.q2;
        q_out[3] = raw.q3;
    }
}

template <int Code, bool OutBf16, int BM, bool WithRope = false, bool RotOutA8 = false, bool AddBf16 = false>
static __device__ __forceinline__ void tf_ds_fq2_pre_wide_body(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t out_col_base,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0,
    const uint32_t* __restrict__ sign_in_next = nullptr,
    float* __restrict__ out_act_scale = nullptr, int32_t* __restrict__ out_act_sum = nullptr,
    const float* __restrict__ add_src = nullptr) {
    static_assert(BM == 128 || BM == 256, "BM must be 128 or 256");
    constexpr uint32_t kW = Fq2TileWords<Code>();
    constexpr int WaveM = BM / 4;          // 32 or 64
    constexpr int IM_TILES = WaveM / 16;   // 2 or 4
    constexpr int M_TILES = BM / 16;       // 8 or 16
    constexpr int BK_TILES = 1024 / BM;    // 8 or 4
    constexpr int BK_SHIFT = (BM == 128) ? 3 : 2;
    constexpr int B_XOR_SHIFT = (BM == 256) ? 1 : 0;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + BM - 1) / BM;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 4, tile_m, tile_n)) return;
    tile_m = __builtin_amdgcn_readfirstlane(tile_m);
    tile_n = __builtin_amdgcn_readfirstlane(tile_n);

    const int row0_blk = tile_m * BM;
    const int m_rows_blk = min(BM, m - row0_blk);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    const int jb = wm * IM_TILES;
    const int nb = wn * 2;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[4][8][16];
            tf_ds_i32x4_t a[4][8][16];
        } p128[2]; // 32,768 B double-buffered ping-pong (BM=128, BK=64)
        struct {
            tf_ds_i32x4_t b[4][16][16];
            tf_ds_i32x4_t a[4][8][16];
        } k256;    // 24,576 B (BM=256, BK=64)
        float epi[64][128];
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31
    const uint32_t dec_ti_loc = hw & 7u;                 // 0..7
    const uint32_t dec_dt0 = hw >> 3;                    // 0..3
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(static_cast<uint32_t>(tile_n) * 8u + dec_ti_loc) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_i32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_i32x4_t>(reinterpret_cast<uintptr_t>(act_i8));

    float f_acc[IM_TILES][2][8];
    float s_row_sum[IM_TILES];
#pragma unroll
    for (int im = 0; im < IM_TILES; ++im) {
        s_row_sum[im] = 0.0f;
#pragma unroll
        for (int in = 0; in < 2; ++in)
#pragma unroll
            for (int l = 0; l < 8; ++l) f_acc[im][in][l] = 0.0f;
    }

    const uint32_t blk_start = (static_cast<uint32_t>(bid) * 5u) % n_blk;

    if constexpr (BM == 128) {
        const uint32_t rm = static_cast<uint32_t>(tid) >> 2; // 0..127 (1 vec/thread!)
        const uint32_t dt_b = static_cast<uint32_t>(tid) & 3u;
        const bool v_rm = (static_cast<int>(rm) < m_rows_blk);

        Fq2WideRaw<Code> r0{};
        tf_ds_i32x4_t rx;
        auto prefetch_half = [&](uint32_t tj_base) {
            r0 = Fq2FetchWide<Code>(row_tiles + static_cast<uint64_t>(tj_base + dec_dt0) * kW, sub_lane);
            rx = v_rm ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm)) * nt_k + tj_base + dt_b]
                      : tf_ds_i32x4_t{0, 0, 0, 0};
        };
        auto stage_half = [&](int buf) {
            sh.p128[buf].b[dt_b][rm >> 4][(rm & 15u) ^ (dt_b << 1)] = rx;
            uint32_t qa[4];
            Fq2UnpackWide<Code>(r0, sub_lane, half_base, qa);
            sh.p128[buf].a[dec_dt0][dec_ti_loc][sub_lane] = {
                static_cast<int>(qa[0]), static_cast<int>(qa[1]), static_cast<int>(qa[2]), static_cast<int>(qa[3])};
        };

        uint32_t bi = blk_start;
        prefetch_half(bi << 3);
        stage_half(0);
        tf_ds_lds_sync();

        for (uint32_t bs = 0; bs < n_blk; ++bs) {
            const uint32_t tj1 = (bi << 3) + 4u;
            prefetch_half(tj1);

            tf_ds_i32x8_t i_acc[2][2];
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const tf_ds_i32x4_t b0 = sh.p128[0].b[d][jb + 0][sl];
                const tf_ds_i32x4_t b1 = sh.p128[0].b[d][jb + 1][sl];
                const tf_ds_i32x4_t a0 = sh.p128[0].a[d][nb + 0][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][0] = tf_ds_wmma_i8(a0, b0, i_acc[0][0]);
                i_acc[1][0] = tf_ds_wmma_i8(a0, b1, i_acc[1][0]);
                __builtin_amdgcn_sched_barrier(0);
                const tf_ds_i32x4_t a1 = sh.p128[0].a[d][nb + 1][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][1] = tf_ds_wmma_i8(a1, b0, i_acc[0][1]);
                i_acc[1][1] = tf_ds_wmma_i8(a1, b1, i_acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }
            stage_half(1);
            tf_ds_lds_sync();

            // Issue act_scale + act_sum BEFORE next-block prefetch & Half-1 WMMAs to hide latency!
            float sc_cur[2] = {0.0f, 0.0f};
            int32_t sm_cur[2] = {0, 0};
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows_blk) {
                    const uint64_t sidx = static_cast<uint64_t>(row0_blk + ml) * n_blk + bi;
                    sc_cur[im] = act_scale[sidx];
                    sm_cur[im] = act_sum[sidx];
                }
            }

            uint32_t bi_nxt = bi + 1u;
            if (bi_nxt >= n_blk) bi_nxt -= n_blk;
            if (bs + 1u < n_blk) prefetch_half(bi_nxt << 3);

#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const tf_ds_i32x4_t b0 = sh.p128[1].b[d][jb + 0][sl];
                const tf_ds_i32x4_t b1 = sh.p128[1].b[d][jb + 1][sl];
                const tf_ds_i32x4_t a0 = sh.p128[1].a[d][nb + 0][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][0] = tf_ds_wmma_i8(a0, b0, i_acc[0][0]);
                i_acc[1][0] = tf_ds_wmma_i8(a0, b1, i_acc[1][0]);
                __builtin_amdgcn_sched_barrier(0);
                const tf_ds_i32x4_t a1 = sh.p128[1].a[d][nb + 1][sub_lane];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][1] = tf_ds_wmma_i8(a1, b0, i_acc[0][1]);
                i_acc[1][1] = tf_ds_wmma_i8(a1, b1, i_acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }

#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const float sc = sc_cur[im];
                s_row_sum[im] = fmaf(static_cast<float>(sm_cur[im]), sc, s_row_sum[im]);
#pragma unroll
                for (int in = 0; in < 2; ++in) {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        f_acc[im][in][l] = fmaf(static_cast<float>(i_acc[im][in][l]), sc, f_acc[im][in][l]);
                    }
                }
            }

            if (bs + 1u < n_blk) {
                stage_half(0);
                bi = bi_nxt;
                tf_ds_lds_sync();
            }
        }
        tf_ds_lds_sync();
    } else {
        const uint32_t rm0 = static_cast<uint32_t>(tid) >> 2;
        const uint32_t dt_b = static_cast<uint32_t>(tid) & 3u;
        const uint32_t rm1 = rm0 + 128u;
        const bool v_rm0 = (static_cast<int>(rm0) < m_rows_blk);
        const bool v_rm1 = (static_cast<int>(rm1) < m_rows_blk);

        const uint32_t n_chunks = n_blk << 1;
        uint32_t ci = blk_start << 1;

        Fq2WideRaw<Code> r0{};
        tf_ds_i32x4_t rx0, rx1;
        auto prefetch = [&](uint32_t cidx) {
            const uint32_t tj0 = cidx << 2;
            r0 = Fq2FetchWide<Code>(row_tiles + static_cast<uint64_t>(tj0 + dec_dt0) * kW, sub_lane);
            rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm0)) * nt_k + tj0 + dt_b]
                        : tf_ds_i32x4_t{0, 0, 0, 0};
            rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm1)) * nt_k + tj0 + dt_b]
                        : tf_ds_i32x4_t{0, 0, 0, 0};
        };

        prefetch(ci);
        tf_ds_i32x8_t i_acc[IM_TILES][2];

        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            const uint32_t bxor = dt_b << 1;
            sh.k256.b[dt_b][rm0 >> 4][(rm0 & 15u) ^ bxor] = rx0;
            sh.k256.b[dt_b][rm1 >> 4][(rm1 & 15u) ^ bxor] = rx1;

            uint32_t qa[4];
            Fq2UnpackWide<Code>(r0, sub_lane, half_base, qa);
            sh.k256.a[dec_dt0][dec_ti_loc][sub_lane] = {
                static_cast<int>(qa[0]), static_cast<int>(qa[1]), static_cast<int>(qa[2]), static_cast<int>(qa[3])};
            tf_ds_lds_sync();

            const uint32_t bi_cur = ci >> 1;
            if (cs + 1u < n_chunks) {
                ci += 1u;
                if (ci >= n_chunks) ci -= n_chunks;
                prefetch(ci);
            }

            if ((cs & 1u) == 0u) {
#pragma unroll
                for (int im = 0; im < IM_TILES; ++im)
#pragma unroll
                    for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            }

#pragma unroll
            for (uint32_t d = 0; d < 4u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
                const tf_ds_i32x4_t a0 = sh.k256.a[d][nb + 0][sub_lane];
                const tf_ds_i32x4_t a1 = sh.k256.a[d][nb + 1][sub_lane];
                tf_ds_i32x4_t b_cur = sh.k256.b[d][jb + 0][sl];
#pragma unroll
                for (int im = 0; im < IM_TILES; ++im) {
                    tf_ds_i32x4_t b_nxt;
                    if (im + 1 < IM_TILES) b_nxt = sh.k256.b[d][jb + im + 1][sl];
                    __builtin_amdgcn_sched_barrier(0);
                    i_acc[im][0] = tf_ds_wmma_i8(a0, b_cur, i_acc[im][0]);
                    i_acc[im][1] = tf_ds_wmma_i8(a1, b_cur, i_acc[im][1]);
                    __builtin_amdgcn_sched_barrier(0);
                    if (im + 1 < IM_TILES) b_cur = b_nxt;
                }
            }

            if ((cs & 1u) == 1u) {
#pragma unroll
                for (int im = 0; im < IM_TILES; ++im) {
                    const int ml = wm * WaveM + im * 16 + sub_lane;
                    if (ml < m_rows_blk) {
                        const uint64_t sidx = static_cast<uint64_t>(row0_blk + ml) * n_blk + bi_cur;
                        const float sc = act_scale[sidx];
                        s_row_sum[im] = fmaf(static_cast<float>(act_sum[sidx]), sc, s_row_sum[im]);
#pragma unroll
                        for (int in = 0; in < 2; ++in) {
#pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                f_acc[im][in][l] = fmaf(static_cast<float>(i_acc[im][in][l]), sc, f_acc[im][in][l]);
                            }
                        }
                    }
                }
            }
            tf_ds_lds_sync();
        }
    }

    const float* s_row_blk = s_row + static_cast<uint32_t>(tile_n) * 128u;
    float sr_reg[2][8];
#pragma unroll
    for (int in = 0; in < 2; ++in) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sr_reg[in][l] = s_row_blk[(nb + in) * 16 + 2 * l + half_id] * unit;
        }
    }

#pragma unroll
    for (int im = 0; im < IM_TILES; ++im) {
        const int ml = wm * WaveM + im * 16 + sub_lane;
        if (ml < m_rows_blk) {
            const float sub_v = c_shift * s_row_sum[im];
            const int epi_r = wm * 16 + sub_lane;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sh.epi[epi_r][(nb + in) * 16 + 2 * l + half_id] =
                        (f_acc[im][in][l] - sub_v) * sr_reg[in][l];
                }
            }
        }
        tf_ds_lds_sync();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = (epi_r >> 4) * WaveM + im * 16 + (epi_r & 15);
            if (out_ml < m_rows_blk) {
                const uint64_t row_idx = static_cast<uint64_t>(row0_blk + out_ml);
                if constexpr (RotOutA8) {
                    constexpr float kInvSqrt128 = 0.08838834764831844f;
                    const float4 fv = reinterpret_cast<const float4*>(sh.epi[epi_r])[lane];
                    float v[4] = {fv.x, fv.y, fv.z, fv.w};
                    tf_ds_wht128(v);
                    const uint32_t idx0 = static_cast<uint32_t>(tile_n) * 128u + static_cast<uint32_t>(lane) * 4u;
                    const uint32_t sw = out_signs[idx0 >> 5];
                    const uint32_t sb = idx0 & 31u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float s = ((sw >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128;
                        v[i] = tf_ds_bf16_round_f32(v[i] * s);
                    }
                    const uint32_t b_out = (out_col_base >> 7) + static_cast<uint32_t>(tile_n);
                    const uint32_t col_out = b_out * 128u + static_cast<uint32_t>(lane) * 4u;
                    const uint32_t n_out_blk = static_cast<uint32_t>(ldy) >> 7;
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                        reinterpret_cast<int8_t*>(y) + row_idx * static_cast<uint64_t>(ldy));
                    float* dst_sc = out_act_scale + row_idx * n_out_blk;
                    int32_t* dst_sm = out_act_sum + row_idx * n_out_blk;
                    Fq2WaveRotQuantBlock128(
                        v, sign_in_next, col_out, dst_u32 + b_out * 32u, dst_sc + b_out, dst_sm + b_out, lane);
                } else {
                    void* dst_row = OutBf16
                        ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                        : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                    const float* add_row = AddBf16 ? (add_src + row_idx * ldy) : nullptr;
                    Fq2UnrotateStore<OutBf16, WithRope, true, AddBf16>(
                        sh.epi[epi_r], out_signs, dst_row, static_cast<uint32_t>(tile_n) * 128u,
                        out_col_base, accumulate, lane, cos_t, sin_t, pos, row_idx, rd, 0, add_row);
                }
            }
        }
        if (im + 1 < IM_TILES) tf_ds_lds_sync();
    }
}

#define DEFINE_FQ2_PRE_WIDE(NAME, CODE, BM_VAL, MIN_WV)                                             \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_##NAME##_f32(                                                               \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                         \
    float unit, float c_shift, int32_t accumulate) {                                                \
    tf_ds_fq2_pre_wide_body<CODE, false, BM_VAL, false>(                                            \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, accumulate, 0u);                                            \
}                                                                                                   \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_##NAME##_bf16(                                                              \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                \
    float unit, float c_shift) {                                                                    \
    tf_ds_fq2_pre_wide_body<CODE, true, BM_VAL, false>(                                             \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0, 0u);                                                     \
}

DEFINE_FQ2_PRE_WIDE(fq3p5,  kFq3p5,    128, 12)
DEFINE_FQ2_PRE_WIDE(fq4,    kFq4,      128, 12)
DEFINE_FQ2_PRE_WIDE(fq5,    kFq5,      128, 12)
DEFINE_FQ2_PRE_WIDE(fq5p5,  kFq5p5,    128, 12)
DEFINE_FQ2_PRE_WIDE(fq6,    kFq6,      128, 12)
DEFINE_FQ2_PRE_WIDE(plain8, kFqPlain8, 128, 12)
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16)))
tf_ds_fq2_pre128_plain8_add_bf16(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    const float* add_src, __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fq2_pre_wide_body<kFqPlain8, true, 128, false, false, true>(
        streams, s_row, out_signs, act_i8, act_scale, act_sum,
        y, m, n, k, ldy, unit, c_shift, 0, 0u,
        nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, add_src);
}
DEFINE_FQ2_PRE_WIDE(fq3p5,  kFq3p5,    256, 4)
DEFINE_FQ2_PRE_WIDE(fq4,    kFq4,      256, 8)
DEFINE_FQ2_PRE_WIDE(fq5,    kFq5,      256, 4)

#define DEFINE_FQ2_PRE_WIDE_ROPE(NAME, CODE, BM_VAL, MIN_WV)                                        \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_##NAME##_bf16_rope(                                                         \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, const float* cos_t, const float* sin_t, const int64_t* pos,                  \
    int32_t m, int32_t n, int32_t k, int32_t rd, int64_t ldy, float unit, float c_shift) {          \
    tf_ds_fq2_pre_wide_body<CODE, true, BM_VAL, true>(                                              \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0, 0u, cos_t, sin_t, pos, rd);                              \
}

DEFINE_FQ2_PRE_WIDE_ROPE(fq3p5,  kFq3p5,    128, 12)
DEFINE_FQ2_PRE_WIDE_ROPE(fq4,    kFq4,      128, 12)
DEFINE_FQ2_PRE_WIDE_ROPE(fq5p5,  kFq5p5,    128, 12)
DEFINE_FQ2_PRE_WIDE_ROPE(fq6,    kFq6,      128, 12)
DEFINE_FQ2_PRE_WIDE_ROPE(plain8, kFqPlain8, 128, 12)
DEFINE_FQ2_PRE_WIDE_ROPE(fq3p5,  kFq3p5,    256, 4)
DEFINE_FQ2_PRE_WIDE_ROPE(fq4,    kFq4,      256, 8)

/* Wide 4-group wo_a prefill (BM=128 / BM=256): standalone BF16 and fused wo_a -> wo_b Block-128 rot+A8 quant! */
#define DEFINE_FQ2_WOA_WIDE(NAME, CODE, BM_VAL, MIN_WV)                                             \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_woa_pre##BM_VAL##_##NAME##_bf16(                                                          \
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,             \
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,                         \
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,             \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,                    \
    int64_t ldy, float unit, float c_shift) {                                                       \
    const uint32_t g = blockIdx.y;                                                                  \
    if (g >= static_cast<uint32_t>(groups)) return;                                                 \
    const Fq2WoaGroup wg = Fq2WoaSelectGroup(                                                       \
        g, st0, st1, st2, st3, sr0, sr1, sr2, sr3, os0, os1, os2, os3,                              \
        act_i8, act_scale, act_sum, n_group, k, rows);                                              \
    tf_ds_fq2_pre_wide_body<CODE, true, BM_VAL, false, false>(                                      \
        wg.st, wg.sr, wg.os, wg.act_i8, wg.act_scale, wg.act_sum,                                   \
        y, rows, n_group, k, ldy, unit, c_shift, 0, wg.out_col_base);                               \
}

DEFINE_FQ2_WOA_WIDE(fq3p5,  kFq3p5,    128, 12)
DEFINE_FQ2_WOA_WIDE(fq3p5,  kFq3p5,    256, 4)
DEFINE_FQ2_WOA_WIDE(fq4,    kFq4,      128, 12)
DEFINE_FQ2_WOA_WIDE(fq4,    kFq4,      256, 8)
DEFINE_FQ2_WOA_WIDE(plain8, kFqPlain8, 128, 12)

#define DEFINE_FQ2_WOA_WIDE_ROT_Q(NAME, CODE, BM_VAL, MIN_WV)                                       \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_woa_pre##BM_VAL##_##NAME##_rot_q_b128(                                                    \
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,             \
    const float* sr0, const float* sr1, const float* sr2, const float* sr3,                         \
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,             \
    const uint32_t* sign_in_wob,                                                                    \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    int8_t* out_act_i8, float* out_act_scale, int32_t* out_act_sum,                                 \
    int32_t n_group, int32_t k, int32_t groups, int32_t rows,                                       \
    int64_t ldy, float unit, float c_shift) {                                                       \
    const uint32_t g = blockIdx.y;                                                                  \
    if (g >= static_cast<uint32_t>(groups)) return;                                                 \
    const Fq2WoaGroup wg = Fq2WoaSelectGroup(                                                       \
        g, st0, st1, st2, st3, sr0, sr1, sr2, sr3, os0, os1, os2, os3,                              \
        act_i8, act_scale, act_sum, n_group, k, rows);                                              \
    tf_ds_fq2_pre_wide_body<CODE, false, BM_VAL, false, true>(                                      \
        wg.st, wg.sr, wg.os, wg.act_i8, wg.act_scale, wg.act_sum,                                   \
        out_act_i8, rows, n_group, k, ldy, unit, c_shift, 0, wg.out_col_base,                       \
        nullptr, nullptr, nullptr, 0, sign_in_wob, out_act_scale, out_act_sum);                     \
}

DEFINE_FQ2_WOA_WIDE_ROT_Q(fq3p5,  kFq3p5,    128, 12)
DEFINE_FQ2_WOA_WIDE_ROT_Q(fq4,    kFq4,      128, 12)
DEFINE_FQ2_WOA_WIDE_ROT_Q(fq4,    kFq4,      256, 8)
DEFINE_FQ2_WOA_WIDE_ROT_Q(plain8, kFqPlain8, 128, 12)

/* ============================================================================
 * 8. Fused 3-in-1 Prefill Shared Experts: w1(fq4) + w3(fq4) + WHT128 + BF16 SwiGLU
 *    + Block-128 rot+A8 quant for shared.w2 directly in registers!
 *    BM=128, BN=128, BK=64, Block=512 (16 waves = 4wm x 4wn), 32 KiB LDS, 2x SW prefetch.
 *    Reuses shared x in LDS and shared i_acc[2][2] across w1/w3 (zero spills!),
 *    eliminates b.g/b.u/b.h global roundtrips + dense.swiglu + rot_q_b128(w2) launches,
 *    and executes native INT8 WMMA (2x theoretical throughput vs FP8->BF16 WMMA!).
 * Grid: (((m + 127) / 128) * (n / 128), 1, 1), Block: 512.
 * ============================================================================ */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 16)))
tf_ds_fq2_shared_swiglu_rot_q_pre128_fq4(
    const uint32_t* __restrict__ streams1, const float* __restrict__ s_row1, const uint32_t* __restrict__ out_signs1,
    const uint32_t* __restrict__ streams3, const float* __restrict__ s_row3, const uint32_t* __restrict__ out_signs3,
    const uint32_t* __restrict__ sign_in_w2,
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    int8_t* __restrict__ out_act_i8, float* __restrict__ out_act_scale, int32_t* __restrict__ out_act_sum,
    int32_t m, int32_t n, int32_t k,
    float unit1, float unit3, float c_shift, float limit) {
    constexpr uint32_t kW = Fq2TileWords<kFq4>();
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + 127) >> 7;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 4, tile_m, tile_n)) return;
    tile_m = __builtin_amdgcn_readfirstlane(tile_m);
    tile_n = __builtin_amdgcn_readfirstlane(tile_n);

    const int row0_blk = tile_m * 128;
    const int m_rows_blk = min(128, m - row0_blk);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    const int jb = wm * 2;
    const int nb = wn * 2;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[8][8][16];   // 16,384 B (BM=128 x BK=128 = 1 exact Block-128!)
            tf_ds_i32x4_t a[8][8][16];   // 16,384 B (reused for w1 first, then w3!)
        } k;
        struct {
            float g[32][128];            // 16,384 B
            float u[32][128];            // 16,384 B
        } epi;
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31
    const uint32_t dec_ti_loc = hw & 7u;                 // 0..7
    const uint32_t dec_dt0 = hw >> 3;                    // 0..3
    const uint32_t dec_dt1 = dec_dt0 + 4u;               // 4..7
    const uint64_t w_off = static_cast<uint64_t>(static_cast<uint32_t>(tile_n) * 8u + dec_ti_loc) * nt_k * kW;
    tf_ds_cgptr_t<uint32_t> row_tiles1 = tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams1)) + w_off;
    tf_ds_cgptr_t<uint32_t> row_tiles3 = tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams3)) + w_off;
    tf_ds_cgptr_t<tf_ds_i32x4_t> act_v4 = tf_ds_gconst<tf_ds_i32x4_t>(reinterpret_cast<uintptr_t>(act_i8));

    const uint32_t rm0 = static_cast<uint32_t>(tid) >> 3; // 0..63
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 7u;
    const uint32_t rm1 = rm0 + 64u;                       // 64..127
    const bool v_rm0 = (static_cast<int>(rm0) < m_rows_blk);
    const bool v_rm1 = (static_cast<int>(rm1) < m_rows_blk);

    float f_acc1[2][2][8];
    float f_acc3[2][2][8];
    float s_row_sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in)
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                f_acc1[im][in][l] = 0.0f;
                f_acc3[im][in][l] = 0.0f;
            }

    uint32_t bi = (static_cast<uint32_t>(bid) * 5u) % n_blk;

    const uint32_t tj_init = bi << 3;
    Fq2RawTile<kFq4> r_a = Fq2FetchRaw<kFq4>(row_tiles1 + static_cast<uint64_t>(tj_init + dec_dt0) * kW, sub_lane);
    Fq2RawTile<kFq4> r_b = Fq2FetchRaw<kFq4>(row_tiles1 + static_cast<uint64_t>(tj_init + dec_dt1) * kW, sub_lane);
    tf_ds_i32x4_t rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm0)) * nt_k + tj_init + dt_b]
                              : tf_ds_i32x4_t{0, 0, 0, 0};
    tf_ds_i32x4_t rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm1)) * nt_k + tj_init + dt_b]
                              : tf_ds_i32x4_t{0, 0, 0, 0};

    for (uint32_t bs = 0; bs < n_blk; ++bs) {
        const uint32_t tj0 = bi << 3;
        sh.k.b[dt_b][rm0 >> 4][(rm0 & 15u) ^ dt_b] = rx0;
        sh.k.b[dt_b][rm1 >> 4][(rm1 & 15u) ^ dt_b] = rx1;
        uint32_t q0[4], q1[4];
        Fq2UnpackTile<kFq4>(r_a, sub_lane, half_base, q0);
        sh.k.a[dec_dt0][dec_ti_loc][sub_lane] = {
            static_cast<int>(q0[0]), static_cast<int>(q0[1]), static_cast<int>(q0[2]), static_cast<int>(q0[3])};
        Fq2UnpackTile<kFq4>(r_b, sub_lane, half_base, q1);
        sh.k.a[dec_dt1][dec_ti_loc][sub_lane] = {
            static_cast<int>(q1[0]), static_cast<int>(q1[1]), static_cast<int>(q1[2]), static_cast<int>(q1[3])};
        tf_ds_lds_sync();

        float sc_im[2] = {0.0f, 0.0f};
        int32_t sm_im[2] = {0, 0};
#pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int ml = wm * 32 + im * 16 + sub_lane;
            if (ml < m_rows_blk) {
                const uint64_t sidx = static_cast<uint64_t>(row0_blk + ml) * n_blk + bi;
                sc_im[im] = act_scale[sidx];
                sm_im[im] = act_sum[sidx];
            }
        }
        r_a = Fq2FetchRaw<kFq4>(row_tiles3 + static_cast<uint64_t>(tj0 + dec_dt0) * kW, sub_lane);
        r_b = Fq2FetchRaw<kFq4>(row_tiles3 + static_cast<uint64_t>(tj0 + dec_dt1) * kW, sub_lane);

        {
            tf_ds_i32x8_t i_acc[2][2];
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ d;
                const tf_ds_i32x4_t a0 = sh.k.a[d][nb + 0][sub_lane];
                const tf_ds_i32x4_t a1 = sh.k.a[d][nb + 1][sub_lane];
                const tf_ds_i32x4_t b0 = sh.k.b[d][jb + 0][sl];
                const tf_ds_i32x4_t b1 = sh.k.b[d][jb + 1][sl];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][0] = tf_ds_wmma_i8(a0, b0, i_acc[0][0]);
                i_acc[0][1] = tf_ds_wmma_i8(a1, b0, i_acc[0][1]);
                __builtin_amdgcn_sched_barrier(0);
                i_acc[1][0] = tf_ds_wmma_i8(a0, b1, i_acc[1][0]);
                i_acc[1][1] = tf_ds_wmma_i8(a1, b1, i_acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const float sc = sc_im[im];
                s_row_sum[im] = fmaf(static_cast<float>(sm_im[im]), sc, s_row_sum[im]);
#pragma unroll
                for (int in = 0; in < 2; ++in)
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        f_acc1[im][in][l] = fmaf(static_cast<float>(i_acc[im][in][l]), sc, f_acc1[im][in][l]);
                    }
            }
        }
        tf_ds_lds_sync();

        Fq2UnpackTile<kFq4>(r_a, sub_lane, half_base, q0);
        sh.k.a[dec_dt0][dec_ti_loc][sub_lane] = {
            static_cast<int>(q0[0]), static_cast<int>(q0[1]), static_cast<int>(q0[2]), static_cast<int>(q0[3])};
        Fq2UnpackTile<kFq4>(r_b, sub_lane, half_base, q1);
        sh.k.a[dec_dt1][dec_ti_loc][sub_lane] = {
            static_cast<int>(q1[0]), static_cast<int>(q1[1]), static_cast<int>(q1[2]), static_cast<int>(q1[3])};
        tf_ds_lds_sync();

        if (bs + 1u < n_blk) {
            bi += 1u;
            if (bi >= n_blk) bi -= n_blk;
            const uint32_t tj_n = bi << 3;
            r_a = Fq2FetchRaw<kFq4>(row_tiles1 + static_cast<uint64_t>(tj_n + dec_dt0) * kW, sub_lane);
            r_b = Fq2FetchRaw<kFq4>(row_tiles1 + static_cast<uint64_t>(tj_n + dec_dt1) * kW, sub_lane);
            rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm0)) * nt_k + tj_n + dt_b]
                        : tf_ds_i32x4_t{0, 0, 0, 0};
            rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm1)) * nt_k + tj_n + dt_b]
                        : tf_ds_i32x4_t{0, 0, 0, 0};
        }

        {
            tf_ds_i32x8_t i_acc[2][2];
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in) i_acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ d;
                const tf_ds_i32x4_t a0 = sh.k.a[d][nb + 0][sub_lane];
                const tf_ds_i32x4_t a1 = sh.k.a[d][nb + 1][sub_lane];
                const tf_ds_i32x4_t b0 = sh.k.b[d][jb + 0][sl];
                const tf_ds_i32x4_t b1 = sh.k.b[d][jb + 1][sl];
                __builtin_amdgcn_sched_barrier(0);
                i_acc[0][0] = tf_ds_wmma_i8(a0, b0, i_acc[0][0]);
                i_acc[0][1] = tf_ds_wmma_i8(a1, b0, i_acc[0][1]);
                __builtin_amdgcn_sched_barrier(0);
                i_acc[1][0] = tf_ds_wmma_i8(a0, b1, i_acc[1][0]);
                i_acc[1][1] = tf_ds_wmma_i8(a1, b1, i_acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in)
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        f_acc3[im][in][l] = fmaf(static_cast<float>(i_acc[im][in][l]), sc_im[im], f_acc3[im][in][l]);
                    }
        }
        tf_ds_lds_sync();
    }

    const uint32_t col_base = static_cast<uint32_t>(tile_n) * 128u;
    const uint32_t col0 = col_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw1 = out_signs1[col0 >> 5];
    const uint32_t sw3 = out_signs3[col0 >> 5];
    const uint32_t sb = col0 & 31u;
    const uint32_t n_out_blk = static_cast<uint32_t>(n) >> 7;
    constexpr float kInvSqrt128 = 0.08838834764831844f;

#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int wm_hi = 0; wm_hi < 2; ++wm_hi) {
            if ((wm >> 1) == wm_hi) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows_blk) {
                    const int epi_r = (wm & 1) * 16 + sub_lane;
                    const float sub_v = c_shift * s_row_sum[im];
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const uint32_t c = static_cast<uint32_t>((nb + in) * 16 + 2 * l + half_id);
                            sh.epi.g[epi_r][c] = (f_acc1[im][in][l] - sub_v) * (s_row1[col_base + c] * unit1);
                            sh.epi.u[epi_r][c] = (f_acc3[im][in][l] - sub_v) * (s_row3[col_base + c] * unit3);
                        }
                    }
                }
            }
            tf_ds_lds_sync();

#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int epi_r = wave * 2 + u;
                const int out_wm = wm_hi * 2 + (epi_r >> 4);
                const int out_ml = out_wm * 32 + im * 16 + (epi_r & 15);
                if (out_ml < m_rows_blk) {
                    float g[4], uv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g[i] = sh.epi.g[epi_r][lane * 4 + i];
                        uv[i] = sh.epi.u[epi_r][lane * 4 + i];
                    }
                    tf_ds_wht128(g);
                    tf_ds_wht128(uv);
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gi = g[i] * (((sw1 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                        const float ui = uv[i] * (((sw3 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                        v[i] = tf_ds_bf16_round_f32(tf_ds_act_swiglu_clamp(gi, ui, limit));
                    }
                    const uint64_t row_idx = static_cast<uint64_t>(row0_blk + out_ml);
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_act_i8 + row_idx * static_cast<uint64_t>(n));
                    float* dst_sc = out_act_scale + row_idx * n_out_blk;
                    int32_t* dst_sm = out_act_sum + row_idx * n_out_blk;
                    Fq2WaveRotQuantBlock128(
                        v, sign_in_w2, col0, dst_u32 + static_cast<uint32_t>(tile_n) * 32u,
                        dst_sc + static_cast<uint32_t>(tile_n), dst_sm + static_cast<uint32_t>(tile_n), lane);
                }
            }
            if (!(im == 1 && wm_hi == 1)) tf_ds_lds_sync();
        }
    }
}

/* ============================================================================
 * 9. Pack B (Prefill V8): Pure-INT32 Per-Row A8 Prefill Kernels (M > 64)
 *    Keeps exact Block-128 WHT128 rotation + sign_in basis (zero weight edits),
 *    shares one row-wide amax/act_sum per token across all K/128 blocks during
 *    long prefill so GEMMs accumulate purely in INT32 (zero f_acc, zero per-block
 *    rescale FMAs, 0 B register spill, BM=256 @ 12 waves/SIMD, BM=128 @ 16 wv/SIMD).
 * ============================================================================ */

/* 9a. Register-only Per-row WHT128 input rotation + A8 quantization (any K % 128 == 0, K <= 5120).
 * Keeps up to 5 blocks/wave (rv[5][4]) in registers -> 64 B LDS (down from 20.5 KiB -> 16 waves/SIMD!).
 * Grid: (rows, 1, 1), Block: 256 (8 waves). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_rot_q_row(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 7;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;

    __shared__ float s_max[8];
    __shared__ int32_t s_sum[8];

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float rv[5][4];
    float lmax = 0.0f;
#pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            tf_ds_load_bf16x4(x_row + col0, rv[it]);
            const uint32_t sw = sign_in[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            rv[it][0] = ((sw >> (sb + 0u)) & 1u) ? -rv[it][0] : rv[it][0];
            rv[it][1] = ((sw >> (sb + 1u)) & 1u) ? -rv[it][1] : rv[it][1];
            rv[it][2] = ((sw >> (sb + 2u)) & 1u) ? -rv[it][2] : rv[it][2];
            rv[it][3] = ((sw >> (sb + 3u)) & 1u) ? -rv[it][3] : rv[it][3];
            tf_ds_wht128(rv[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rv[it][i] *= kInvSqrt128;
                lmax = fmaxf(lmax, fabsf(rv[it][i]));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if (lane == 0) s_max[wave] = lmax;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(k));
    int32_t lsum = 0;
#pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        if (b < n_blocks) {
            const int q0 = max(-127, min(127, __float2int_rn(rv[it][0] * inv_s)));
            const int q1 = max(-127, min(127, __float2int_rn(rv[it][1] * inv_s)));
            const int q2 = max(-127, min(127, __float2int_rn(rv[it][2] * inv_s)));
            const int q3 = max(-127, min(127, __float2int_rn(rv[it][3] * inv_s)));
            lsum += q0 + q1 + q2 + q3;
            dst_u32[b * 32u + static_cast<uint32_t>(lane)] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0) s_sum[wave] = lsum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            act_scale[row] = amax / 127.0f;
            act_sum[row] = ws;
        }
    }
}

/* 9b. Register-only Fused RMSNorm + Per-Row WHT128 Rotation + A8 Quantization (q_norm -> wq_b, K <= 5120).
 * Reads x_row ONCE into registers rv[5][4] (down from 2x reads + 20.5 KiB LDS -> 64 B LDS, 16 waves/SIMD!).
 * Grid: (rows, 1, 1), Block: 256 (8 waves). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fq2_rmsnorm_rot_q_row(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ out_norm, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx, int64_t ldo, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 7;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;
    uint16_t* o_row = out_norm + static_cast<uint64_t>(row) * ldo;

    __shared__ float s_red[8];
    __shared__ int32_t s_sum[8];

    float rv[5][4];
    float local_sq = 0.0f;
#pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            tf_ds_load_bf16x4(x_row + col0, rv[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) local_sq = fmaf(rv[it][i], rv[it][i], local_sq);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor(local_sq, off, 32);
    if (lane == 0) s_red[wave] = local_sq;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) s_red[0] = 1.0f / sqrtf(t / static_cast<float>(k) + eps);
    }
    __syncthreads();

    const float rinv = s_red[0];
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float lmax = 0.0f;
#pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            float wv[4];
            tf_ds_load_bf16x4(w_norm + col0, wv);
            uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t q = tf_ds_bf16_rne(wv[i] * (rv[it][i] * rinv));
                rv[it][i] = __uint_as_float(q << 16);
                if (i == 0) p0 = q;
                else if (i == 1) p0 |= q << 16;
                else if (i == 2) p1 = q;
                else p1 |= q << 16;
            }
            reinterpret_cast<uint2*>(o_row + col0)[0] = make_uint2(p0, p1);
            const uint32_t sw = sign_in[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            rv[it][0] = ((sw >> (sb + 0u)) & 1u) ? -rv[it][0] : rv[it][0];
            rv[it][1] = ((sw >> (sb + 1u)) & 1u) ? -rv[it][1] : rv[it][1];
            rv[it][2] = ((sw >> (sb + 2u)) & 1u) ? -rv[it][2] : rv[it][2];
            rv[it][3] = ((sw >> (sb + 3u)) & 1u) ? -rv[it][3] : rv[it][3];
            tf_ds_wht128(rv[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rv[it][i] *= kInvSqrt128;
                lmax = fmaxf(lmax, fabsf(rv[it][i]));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if (lane == 0) s_red[wave] = lmax;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_red[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_red[0];
    const float inv_s = 127.0f / amax;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(k));
    int32_t lsum = 0;
#pragma unroll
    for (uint32_t it = 0; it < 5u; ++it) {
        const uint32_t b = it * 8u + static_cast<uint32_t>(wave);
        if (b < n_blocks) {
            const int q0 = max(-127, min(127, __float2int_rn(rv[it][0] * inv_s)));
            const int q1 = max(-127, min(127, __float2int_rn(rv[it][1] * inv_s)));
            const int q2 = max(-127, min(127, __float2int_rn(rv[it][2] * inv_s)));
            const int q3 = max(-127, min(127, __float2int_rn(rv[it][3] * inv_s)));
            lsum += q0 + q1 + q2 + q3;
            dst_u32[b * 32u + static_cast<uint32_t>(lane)] =
                static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0) s_sum[wave] = lsum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            act_scale[row] = amax / 127.0f;
            act_sum[row] = ws;
        }
    }
}

/* 9c. Pure-INT32 Per-Row Wide Prefill GEMM: BM=128 (BK=128, 16 waves/SIMD) & BM=256 (BK=64, 12 waves/SIMD).
 * Zero f_acc, zero per-block rescale, zero register spills, identical throughput to FITQ 1.0 t4 BM=256! */
template <int Code, bool OutBf16, int BM, bool WithRope = false>
static __device__ __forceinline__ void tf_ds_fq2_pre_row_wide_body(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0) {
    static_assert(BM == 128 || BM == 256, "BM must be 128 or 256");
    constexpr uint32_t kW = Fq2TileWords<Code>();
    constexpr int WaveM = BM / 4;          // 32 or 64
    constexpr int IM_TILES = WaveM / 16;   // 2 or 4
    constexpr int M_TILES = BM / 16;       // 8 or 16
    constexpr int BK_TILES = 1024 / BM;    // 8 or 4
    constexpr int BK_SHIFT = (BM == 128) ? 3 : 2;
    constexpr int B_XOR_SHIFT = (BM == 256) ? 1 : 0;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + BM - 1) / BM;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 4, tile_m, tile_n)) return;
    tile_m = __builtin_amdgcn_readfirstlane(tile_m);
    tile_n = __builtin_amdgcn_readfirstlane(tile_n);

    const int row0_blk = tile_m * BM;
    const int m_rows_blk = min(BM, m - row0_blk);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const int jb = wm * IM_TILES;
    const int nb = wn * 2;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[BK_TILES][M_TILES][16];
            tf_ds_i32x4_t a[BK_TILES][8][16];
        } k;
        float epi[64][128];
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31
    const uint32_t dec_ti_loc = hw & 7u;                 // 0..7
    const uint32_t dec_dt0 = hw >> 3;                    // 0..3
    const uint32_t dec_dt1 = dec_dt0 + 4u;               // 4..7 (BM == 128)
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(static_cast<uint32_t>(tile_n) * 8u + dec_ti_loc) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_i32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_i32x4_t>(reinterpret_cast<uintptr_t>(act_i8));

    const uint32_t rm0 = static_cast<uint32_t>(tid) >> BK_SHIFT;
    const uint32_t dt_b = static_cast<uint32_t>(tid) & (static_cast<uint32_t>(BK_TILES) - 1u);
    const uint32_t rm1 = rm0 + static_cast<uint32_t>(BM / 2);
    const bool v_rm0 = (static_cast<int>(rm0) < m_rows_blk);
    const bool v_rm1 = (static_cast<int>(rm1) < m_rows_blk);

    tf_ds_i32x8_t acc[IM_TILES][2];
#pragma unroll
    for (int im = 0; im < IM_TILES; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in) acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t n_chunks = nt_k >> BK_SHIFT;
    const uint32_t chunk_start = (static_cast<uint32_t>(bid) * 5u) % n_chunks;

    Fq2WideRaw<Code> r0{}, r1{};
    tf_ds_i32x4_t rx0, rx1;
    auto prefetch = [&](uint32_t ci) {
        const uint32_t tj0 = ci << BK_SHIFT;
        r0 = Fq2FetchWide<Code>(row_tiles + static_cast<uint64_t>(tj0 + dec_dt0) * kW, sub_lane);
        if constexpr (BM == 128) {
            r1 = Fq2FetchWide<Code>(row_tiles + static_cast<uint64_t>(tj0 + dec_dt1) * kW, sub_lane);
        }
        rx0 = v_rm0 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm0)) * nt_k + tj0 + dt_b]
                    : tf_ds_i32x4_t{0, 0, 0, 0};
        rx1 = v_rm1 ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm1)) * nt_k + tj0 + dt_b]
                    : tf_ds_i32x4_t{0, 0, 0, 0};
    };

    uint32_t ci = chunk_start;
    prefetch(ci);

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        const uint32_t bxor = dt_b << B_XOR_SHIFT;
        sh.k.b[dt_b][rm0 >> 4][(rm0 & 15u) ^ bxor] = rx0;
        sh.k.b[dt_b][rm1 >> 4][(rm1 & 15u) ^ bxor] = rx1;

        uint32_t qa[4];
        Fq2UnpackWide<Code>(r0, sub_lane, half_base, qa);
        sh.k.a[dec_dt0][dec_ti_loc][sub_lane] = {
            static_cast<int>(qa[0]), static_cast<int>(qa[1]), static_cast<int>(qa[2]), static_cast<int>(qa[3])};
        if constexpr (BM == 128) {
            uint32_t qb[4];
            Fq2UnpackWide<Code>(r1, sub_lane, half_base, qb);
            sh.k.a[dec_dt1][dec_ti_loc][sub_lane] = {
                static_cast<int>(qb[0]), static_cast<int>(qb[1]), static_cast<int>(qb[2]), static_cast<int>(qb[3])};
        }
        tf_ds_lds_sync();

        if (cs + 1u < n_chunks) {
            ci += 1u;
            if (ci >= n_chunks) ci -= n_chunks;
            prefetch(ci);
        }

#pragma unroll
        for (uint32_t d = 0; d < static_cast<uint32_t>(BK_TILES); ++d) {
            const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << B_XOR_SHIFT);
            const tf_ds_i32x4_t a0 = sh.k.a[d][nb + 0][sub_lane];
            const tf_ds_i32x4_t a1 = sh.k.a[d][nb + 1][sub_lane];
            tf_ds_i32x4_t b_cur = sh.k.b[d][jb + 0][sl];
#pragma unroll
            for (int im = 0; im < IM_TILES; ++im) {
                tf_ds_i32x4_t b_nxt;
                if (im + 1 < IM_TILES) b_nxt = sh.k.b[d][jb + im + 1][sl];
                __builtin_amdgcn_sched_barrier(0);
                acc[im][0] = tf_ds_wmma_i8(a0, b_cur, acc[im][0]);
                acc[im][1] = tf_ds_wmma_i8(a1, b_cur, acc[im][1]);
                __builtin_amdgcn_sched_barrier(0);
                if (im + 1 < IM_TILES) b_cur = b_nxt;
            }
        }
        tf_ds_lds_sync();
    }

    const float* s_row_blk = s_row + static_cast<uint32_t>(tile_n) * 128u;
    float sr_reg[2][8];
#pragma unroll
    for (int in = 0; in < 2; ++in) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sr_reg[in][l] = s_row_blk[(nb + in) * 16 + 2 * l + half_id];
        }
    }

#pragma unroll
    for (int im = 0; im < IM_TILES; ++im) {
        const int ml = wm * WaveM + im * 16 + sub_lane;
        if (ml < m_rows_blk) {
            const float sc = act_scale[row0_blk + ml] * unit;
            const float ct = c_shift * static_cast<float>(act_sum[row0_blk + ml]);
            const int epi_r = wm * 16 + sub_lane;
            const int sw_epi = (epi_r & 7) << 2;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int c = (nb + in) * 16 + 2 * l + half_id;
                    sh.epi[epi_r][c ^ sw_epi] =
                        (static_cast<float>(acc[im][in][l]) - ct) * sc * sr_reg[in][l];
                }
            }
        }
        tf_ds_lds_sync();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = (epi_r >> 4) * WaveM + im * 16 + (epi_r & 15);
            if (out_ml < m_rows_blk) {
                const uint64_t row_idx = static_cast<uint64_t>(row0_blk + out_ml);
                void* dst_row = OutBf16
                    ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                    : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                Fq2UnrotateStore<OutBf16, WithRope, true>(
                    sh.epi[epi_r], out_signs, dst_row, static_cast<uint32_t>(tile_n) * 128u,
                    0u, accumulate, lane, cos_t, sin_t, pos, row_idx, rd, epi_r & 7);
            }
        }
        if (im + 1 < IM_TILES) tf_ds_lds_sync();
    }
}

#define DEFINE_FQ2_PRE_ROW_F32(NAME, CODE, BM_VAL, MIN_WV)                                          \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_row_##NAME##_f32(                                                           \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                         \
    float unit, float c_shift, int32_t accumulate) {                                                \
    tf_ds_fq2_pre_row_wide_body<CODE, false, BM_VAL, false>(                                        \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, accumulate);                                                \
}

#define DEFINE_FQ2_PRE_ROW_BF16(NAME, CODE, BM_VAL, MIN_WV)                                         \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_row_##NAME##_bf16(                                                          \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,                                \
    float unit, float c_shift) {                                                                    \
    tf_ds_fq2_pre_row_wide_body<CODE, true, BM_VAL, false>(                                         \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0);                                                         \
}

#define DEFINE_FQ2_PRE_ROW_ROPE(NAME, CODE, BM_VAL, MIN_WV)                                         \
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(MIN_WV, 16))) \
tf_ds_fq2_pre##BM_VAL##_row_##NAME##_bf16_rope(                                                     \
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,                         \
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,                           \
    __hip_bfloat16* y, const float* cos_t, const float* sin_t, const int64_t* pos,                  \
    int32_t m, int32_t n, int32_t k, int32_t rd, int64_t ldy, float unit, float c_shift) {          \
    tf_ds_fq2_pre_row_wide_body<CODE, true, BM_VAL, true>(                                          \
        streams, s_row, out_signs, act_i8, act_scale, act_sum,                                      \
        y, m, n, k, ldy, unit, c_shift, 0, cos_t, sin_t, pos, rd);                                  \
}

DEFINE_FQ2_PRE_ROW_F32(fq3p5, kFq3p5, 128, 16)
DEFINE_FQ2_PRE_ROW_F32(fq3p5, kFq3p5, 256, 12)
DEFINE_FQ2_PRE_ROW_F32(fq4,   kFq4,   128, 16)
DEFINE_FQ2_PRE_ROW_F32(fq4,   kFq4,   256, 12)
DEFINE_FQ2_PRE_ROW_BF16(fq4,  kFq4,   128, 16)
DEFINE_FQ2_PRE_ROW_BF16(fq4,  kFq4,   256, 12)
DEFINE_FQ2_PRE_ROW_ROPE(fq4,  kFq4,   128, 16)
DEFINE_FQ2_PRE_ROW_ROPE(fq4,  kFq4,   256, 12)
DEFINE_FQ2_PRE_ROW_F32(fq5,     kFq5,      128, 16)
DEFINE_FQ2_PRE_ROW_F32(fq5,     kFq5,      256, 12)
DEFINE_FQ2_PRE_ROW_ROPE(fq5p5,  kFq5p5,    128, 16)
DEFINE_FQ2_PRE_ROW_ROPE(fq5p5,  kFq5p5,    256, 12)
DEFINE_FQ2_PRE_ROW_F32(fq6,     kFq6,      128, 16)
DEFINE_FQ2_PRE_ROW_F32(fq6,     kFq6,      256, 12)
DEFINE_FQ2_PRE_ROW_ROPE(fq6,    kFq6,      128, 16)
DEFINE_FQ2_PRE_ROW_ROPE(fq6,    kFq6,      256, 12)
DEFINE_FQ2_PRE_ROW_F32(plain8,  kFqPlain8, 128, 16)
DEFINE_FQ2_PRE_ROW_F32(plain8,  kFqPlain8, 256, 12)
DEFINE_FQ2_PRE_ROW_BF16(plain8, kFqPlain8, 128, 16)
DEFINE_FQ2_PRE_ROW_BF16(plain8, kFqPlain8, 256, 12)
DEFINE_FQ2_PRE_ROW_ROPE(plain8, kFqPlain8, 128, 16)
DEFINE_FQ2_PRE_ROW_ROPE(plain8, kFqPlain8, 256, 12)

/* 9d. Pure-INT32 Per-Row Fused Shared Experts Prefill: w1(fq4) + w3(fq4) + WHT128 + BF16 SwiGLU.
 *     - OutBf16H == false: fuses exact Block-128 rot+A8 quant for shared.w2 (Mode 1: 3-kernel).
 *     - OutBf16H == true:  writes BF16 SwiGLU to out_act_i8 (= ch.sh_h) for per-row shared.w2 (Mode 2: 4-kernel).
 *     BM=128, BN=128, BK=128, Block=512 (12 waves/SIMD, 64 accum VGPRs, 0 f_acc, 0 spills!). */
template <bool OutBf16H>
static __device__ __forceinline__ void tf_ds_fq2_shared_swiglu_pre128_row_fq4_body(
    const uint32_t* __restrict__ streams1, const float* __restrict__ s_row1, const uint32_t* __restrict__ out_signs1,
    const uint32_t* __restrict__ streams3, const float* __restrict__ s_row3, const uint32_t* __restrict__ out_signs3,
    const uint32_t* __restrict__ sign_in_w2,
    const int8_t* __restrict__ act_i8, const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    int8_t* __restrict__ out_act_i8, float* __restrict__ out_act_scale, int32_t* __restrict__ out_act_sum,
    int32_t m, int32_t n, int32_t k,
    float unit1, float unit3, float c_shift, float limit) {
    constexpr uint32_t kW = Fq2TileWords<kFq4>();
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + 127) >> 7;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 4, tile_m, tile_n)) return;
    tile_m = __builtin_amdgcn_readfirstlane(tile_m);
    tile_n = __builtin_amdgcn_readfirstlane(tile_n);

    const int row0_blk = tile_m * 128;
    const int m_rows_blk = min(128, m - row0_blk);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t n_blk = static_cast<uint32_t>(k) >> 7;
    const int jb = wm * 2;
    const int nb = wn * 2;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[4][8][16];
            tf_ds_i32x4_t a1[4][8][16];
            tf_ds_i32x4_t a3[4][8][16];
        } k;
        struct {
            float g[32][128];
            float u[32][128];
        } epi;
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31 -> exact 1:1 with (dec_dt=0..3, dec_ti=0..7)
    const uint32_t dec_ti_loc = hw & 7u;
    const uint32_t dec_dt = hw >> 3;
    const uint64_t w_off = static_cast<uint64_t>(static_cast<uint32_t>(tile_n) * 8u + dec_ti_loc) * nt_k * kW;
    tf_ds_cgptr_t<uint32_t> row_tiles1 = tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams1)) + w_off;
    tf_ds_cgptr_t<uint32_t> row_tiles3 = tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams3)) + w_off;
    tf_ds_cgptr_t<tf_ds_i32x4_t> act_v4 = tf_ds_gconst<tf_ds_i32x4_t>(reinterpret_cast<uintptr_t>(act_i8));

    const uint32_t rm = static_cast<uint32_t>(tid) >> 2;  // 0..127 -> exact 1:1 with (rm=0..127, dt_b=0..3)
    const uint32_t dt_b = static_cast<uint32_t>(tid) & 3u;
    const bool v_rm = (static_cast<int>(rm) < m_rows_blk);

    tf_ds_i32x8_t acc1[2][2];
    tf_ds_i32x8_t acc3[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc1[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
            acc3[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

    const uint32_t n_chunks = nt_k >> 2;
    uint32_t ci = (((static_cast<uint32_t>(bid) * 5u) % n_blk) << 1);
    auto prefetch_64 = [&](uint32_t c_idx, Fq2RawTile<kFq4>& r1, Fq2RawTile<kFq4>& r3, tf_ds_i32x4_t& rx) {
        const uint32_t tj0 = c_idx << 2;
        r1 = Fq2FetchRaw<kFq4>(row_tiles1 + static_cast<uint64_t>(tj0 + dec_dt) * kW, sub_lane);
        r3 = Fq2FetchRaw<kFq4>(row_tiles3 + static_cast<uint64_t>(tj0 + dec_dt) * kW, sub_lane);
        rx = v_rm ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm)) * nt_k + tj0 + dt_b]
                  : tf_ds_i32x4_t{0, 0, 0, 0};
    };

    Fq2RawTile<kFq4> r1, r3;
    tf_ds_i32x4_t rx;
    prefetch_64(ci, r1, r3, rx);

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        sh.k.b[dt_b][rm >> 4][(rm & 15u) ^ (dt_b << 1)] = rx;
        uint32_t q1[4], q3[4];
        Fq2UnpackTile<kFq4>(r1, sub_lane, half_base, q1);
        sh.k.a1[dec_dt][dec_ti_loc][sub_lane] = {
            static_cast<int>(q1[0]), static_cast<int>(q1[1]), static_cast<int>(q1[2]), static_cast<int>(q1[3])};
        Fq2UnpackTile<kFq4>(r3, sub_lane, half_base, q3);
        sh.k.a3[dec_dt][dec_ti_loc][sub_lane] = {
            static_cast<int>(q3[0]), static_cast<int>(q3[1]), static_cast<int>(q3[2]), static_cast<int>(q3[3])};
        tf_ds_lds_sync();

        if (cs + 1u < n_chunks) {
            ci += 1u;
            if (ci >= n_chunks) ci -= n_chunks;
            prefetch_64(ci, r1, r3, rx);
        }

#pragma unroll
        for (uint32_t d = 0; d < 4u; ++d) {
            const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ (d << 1);
            const tf_ds_i32x4_t b0 = sh.k.b[d][jb + 0][sl];
            const tf_ds_i32x4_t b1 = sh.k.b[d][jb + 1][sl];
            const tf_ds_i32x4_t a1_0 = sh.k.a1[d][nb + 0][sub_lane];
            const tf_ds_i32x4_t a1_1 = sh.k.a1[d][nb + 1][sub_lane];
            __builtin_amdgcn_sched_barrier(0);
            acc1[0][0] = tf_ds_wmma_i8(a1_0, b0, acc1[0][0]);
            acc1[0][1] = tf_ds_wmma_i8(a1_1, b0, acc1[0][1]);
            acc1[1][0] = tf_ds_wmma_i8(a1_0, b1, acc1[1][0]);
            acc1[1][1] = tf_ds_wmma_i8(a1_1, b1, acc1[1][1]);
            const tf_ds_i32x4_t a3_0 = sh.k.a3[d][nb + 0][sub_lane];
            const tf_ds_i32x4_t a3_1 = sh.k.a3[d][nb + 1][sub_lane];
            __builtin_amdgcn_sched_barrier(0);
            acc3[0][0] = tf_ds_wmma_i8(a3_0, b0, acc3[0][0]);
            acc3[0][1] = tf_ds_wmma_i8(a3_1, b0, acc3[0][1]);
            acc3[1][0] = tf_ds_wmma_i8(a3_0, b1, acc3[1][0]);
            acc3[1][1] = tf_ds_wmma_i8(a3_1, b1, acc3[1][1]);
            __builtin_amdgcn_sched_barrier(0);
        }
        tf_ds_lds_sync();
    }

    const uint32_t col_base = static_cast<uint32_t>(tile_n) * 128u;
    const uint32_t col0 = col_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sb = col0 & 31u;
    const uint32_t sw1 = out_signs1[col0 >> 5];
    const uint32_t sw3 = out_signs3[col0 >> 5];
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    tf_ds_cgptr_t<float> sr1_blk = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(s_row1)) + col_base;
    tf_ds_cgptr_t<float> sr3_blk = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(s_row3)) + col_base;

#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int wm_hi = 0; wm_hi < 2; ++wm_hi) {
            if ((wm >> 1) == wm_hi) {
                const int ml = wm * 32 + im * 16 + sub_lane;
                if (ml < m_rows_blk) {
                    const int epi_r = (wm & 1) * 16 + sub_lane;
                    const int sw_epi = (epi_r & 7) << 2;
                    const float sc = act_scale[row0_blk + ml];
                    const float sc1 = sc * unit1;
                    const float sc3 = sc * unit3;
                    const float ct = c_shift * static_cast<float>(act_sum[row0_blk + ml]);
#pragma unroll
                    for (int in = 0; in < 2; ++in) {
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const int c = (nb + in) * 16 + 2 * l + half_id;
                            sh.epi.g[epi_r][c ^ sw_epi] = (static_cast<float>(acc1[im][in][l]) - ct) * (sr1_blk[c] * sc1);
                            sh.epi.u[epi_r][c ^ sw_epi] = (static_cast<float>(acc3[im][in][l]) - ct) * (sr3_blk[c] * sc3);
                        }
                    }
                }
            }
            tf_ds_lds_sync();

#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int epi_r = wave * 2 + u;
                const int out_wm = wm_hi * 2 + (epi_r >> 4);
                const int out_ml = out_wm * 32 + im * 16 + (epi_r & 15);
                if (out_ml < m_rows_blk) {
                    const int sw_w = epi_r & 7;
                    const float4 fg = reinterpret_cast<const float4*>(sh.epi.g[epi_r])[lane ^ sw_w];
                    const float4 fu = reinterpret_cast<const float4*>(sh.epi.u[epi_r])[lane ^ sw_w];
                    float g[4] = {fg.x, fg.y, fg.z, fg.w};
                    float uv[4] = {fu.x, fu.y, fu.z, fu.w};
                    tf_ds_wht128(g);
                    tf_ds_wht128(uv);
                    const uint64_t row_idx = static_cast<uint64_t>(row0_blk + out_ml);
                    if constexpr (OutBf16H) {
                        uint16_t h16[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gi = g[i] * (((sw1 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                            const float ui = uv[i] * (((sw3 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                            h16[i] = tf_ds_bf16_rne_finite_u16(tf_ds_act_swiglu_clamp(gi, ui, limit));
                        }
                        uint2 packed;
                        packed.x = static_cast<uint32_t>(h16[0]) | (static_cast<uint32_t>(h16[1]) << 16);
                        packed.y = static_cast<uint32_t>(h16[2]) | (static_cast<uint32_t>(h16[3]) << 16);
                        reinterpret_cast<uint2*>(
                            reinterpret_cast<__hip_bfloat16*>(out_act_i8) + row_idx * static_cast<uint64_t>(n) + col_base)[lane] = packed;
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gi = g[i] * (((sw1 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                            const float ui = uv[i] * (((sw3 >> (sb + static_cast<uint32_t>(i))) & 1u) ? -kInvSqrt128 : kInvSqrt128);
                            g[i] = tf_ds_bf16_round_f32(tf_ds_act_swiglu_clamp(gi, ui, limit));
                        }
                        const uint32_t n_out_blk = static_cast<uint32_t>(n) >> 7;
                        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_act_i8 + row_idx * static_cast<uint64_t>(n));
                        float* dst_sc = out_act_scale + row_idx * n_out_blk;
                        int32_t* dst_sm = out_act_sum + row_idx * n_out_blk;
                        Fq2WaveRotQuantBlock128(
                            g, sign_in_w2, col0, dst_u32 + static_cast<uint32_t>(tile_n) * 32u,
                            dst_sc + static_cast<uint32_t>(tile_n), dst_sm + static_cast<uint32_t>(tile_n), lane);
                    }
                }
            }
            if (!(im == 1 && wm_hi == 1)) tf_ds_lds_sync();
        }
    }
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16)))
tf_ds_fq2_shared_swiglu_rot_q_pre128_row_fq4(
    const uint32_t* streams1, const float* s_row1, const uint32_t* out_signs1,
    const uint32_t* streams3, const float* s_row3, const uint32_t* out_signs3,
    const uint32_t* sign_in_w2,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    int8_t* out_act_i8, float* out_act_scale, int32_t* out_act_sum,
    int32_t m, int32_t n, int32_t k,
    float unit1, float unit3, float c_shift, float limit) {
    tf_ds_fq2_shared_swiglu_pre128_row_fq4_body<false>(
        streams1, s_row1, out_signs1, streams3, s_row3, out_signs3, sign_in_w2,
        act_i8, act_scale, act_sum, out_act_i8, out_act_scale, out_act_sum,
        m, n, k, unit1, unit3, c_shift, limit);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(12, 16)))
tf_ds_fq2_shared_swiglu_bf16_pre128_row_fq4(
    const uint32_t* streams1, const float* s_row1, const uint32_t* out_signs1,
    const uint32_t* streams3, const float* s_row3, const uint32_t* out_signs3,
    const uint32_t* sign_in_w2,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    int8_t* out_bf16_h, float* out_act_scale, int32_t* out_act_sum,
    int32_t m, int32_t n, int32_t k,
    float unit1, float unit3, float c_shift, float limit) {
    tf_ds_fq2_shared_swiglu_pre128_row_fq4_body<true>(
        streams1, s_row1, out_signs1, streams3, s_row3, out_signs3, sign_in_w2,
        act_i8, act_scale, act_sum, out_bf16_h, out_act_scale, out_act_sum,
        m, n, k, unit1, unit3, c_shift, limit);
}
