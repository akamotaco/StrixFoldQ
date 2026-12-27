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
};

template <int Code>
static constexpr uint32_t Fq2TileWords() {
    if constexpr (Code == kFq3p5) return 28u;
    else if constexpr (Code == kFq4) return 32u;
    else if constexpr (Code == kFq5) return 40u;
    else return 48u;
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
template <> struct Fq2RawTile<kFq5>   { uint32_t w0, f0, f1; };
template <> struct Fq2RawTile<kFq6>   { uint32_t w0, wf0, wf1; };

template <int Code>
static __device__ __forceinline__ Fq2RawTile<Code> Fq2FetchRaw(
    tf_ds_cgptr_t<uint32_t> tile, int r) {
    if constexpr (Code == kFq3p5) {
        return {(r < 12) ? tile[r] : 0u, tile[12 + r]};
    } else if constexpr (Code == kFq4) {
        return {tile[r], tile[16 + r]};
    } else if constexpr (Code == kFq5) {
        return {tile[r], tile[16 + r], (r < 8) ? tile[32 + r] : 0u};
    } else {
        const uint2 wf = reinterpret_cast<tf_ds_cgptr_t<uint2>>(tile + 16)[r];
        return {tile[r], wf.x, wf.y};
    }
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
        const uint64_t hi = (static_cast<uint64_t>(u0) << 32) | static_cast<uint64_t>(u1);
        const uint64_t bits = (hi << bo) | (static_cast<uint64_t>(u2) >> (32u - bo));
        const uint32_t fv4[4] = {
            (raw.w1 << 2) & 0x0C0C0C0Cu,
            raw.w1 & 0x0C0C0C0Cu,
            (raw.w1 >> 2) & 0x0C0C0C0Cu,
            (raw.w1 >> 4) & 0x0C0C0C0Cu};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t st = static_cast<uint32_t>((bits >> (40 - 6 * s)) & 0xFFFFFFu);
            q_out[s] = Fq2CoarseQ2(st, s) + fv4[s];
        }
    } else if constexpr (Code == kFq4) {
        const uint32_t wm1 = __shfl(raw.w0, half_base | ((r + 15) & 15), 32);
        const uint32_t xs[4] = {
            (wm1 << 8) | (raw.w0 >> 24),
            (wm1 << 16) | (raw.w0 >> 16),
            (wm1 << 24) | (raw.w0 >> 8),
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
            (wm1 << 8) | (raw.w0 >> 24),
            (wm1 << 16) | (raw.w0 >> 16),
            (wm1 << 24) | (raw.w0 >> 8),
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
    } else {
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

/* Shared WHT128 output unrotate + optional RoPE + coalesced store (or direct FP32 store when !HasRotOut). */
template <bool OutBf16, bool WithRope = false, bool HasRotOut = true>
static __device__ __forceinline__ void Fq2UnrotateStore(
    const float* __restrict__ epi_row, const uint32_t* __restrict__ out_signs,
    void* __restrict__ dst_row, uint32_t row_base, uint32_t out_col_base,
    int32_t accumulate, int lane,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, uint64_t row_idx = 0, int32_t rd = 0) {
    float v[4];
    const float4 fv = reinterpret_cast<const float4*>(epi_row)[lane];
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
    constexpr int kChunk = (MConst <= 4) ? MConst : 4;
    constexpr int kKnown = (MConst == 8) ? 5 : ((MConst == 4) ? 2 : 1);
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
    int r_in_tile, int half_base, int r0, int rr, float c_shift, float f_acc[8]) {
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

template <int Code, bool OutBf16, bool WithRope = false, bool HasRotOut = true>
static __device__ __forceinline__ void tf_ds_fq2_dec_body(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t blk_id, uint32_t out_col_base,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0) {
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

    __shared__ struct {
        float tmp[3][8][128];
        float y[8][128];
    } ep;

    const float sr_v = s_row[blk_id * 128u + static_cast<uint32_t>(row_local)] * unit;
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) +
        static_cast<uint64_t>(ti) * nt_k * kW;
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_u32x4_t>(reinterpret_cast<uintptr_t>(act_i8));
    const uint32_t blk_start = (blk_id * 3u) % n_blk;

    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int rr = min(8, rows - r0);
        float f_acc[8];
        if (rr == 1) {
            Fq2DecBlock128Loop<Code, 1>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 4) {
            Fq2DecBlock128Loop<Code, 4>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else {
            Fq2DecBlock128Loop<Code, 8>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        }

        if (ks > 0u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < rr) ep.tmp[ks - 1u][i][row_local] = f_acc[i];
            }
        }
        __syncthreads();
        if (ks == 0u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < rr) {
                    const float tot = f_acc[i] + ep.tmp[0][i][row_local] + ep.tmp[1][i][row_local] + ep.tmp[2][i][row_local];
                    ep.y[i][row_local] = tot * sr_v;
                }
            }
        }
        __syncthreads();
        if (wave < rr) {
            const uint64_t row_idx = static_cast<uint64_t>(r0 + wave);
            void* dst_row = OutBf16
                ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
            Fq2UnrotateStore<OutBf16, WithRope, HasRotOut>(
                ep.y[wave], out_signs, dst_row, blk_id * 128u, out_col_base,
                accumulate, lane, cos_t, sin_t, pos, row_idx, rd);
        }
        if (r0 + 8 < rows) __syncthreads();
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
            float ct[64];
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
                sh.k.ct[tid] = c_shift * static_cast<float>(act_sum[sidx]);
            } else {
                sh.k.sc[tid] = 0.0f;
                sh.k.ct[tid] = 0.0f;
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

        // Exact Block-128 FP32 fold right before barrier!
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ml = j * 16 + sub_lane;
            const float sc = sh.k.sc[ml];
            const float ct = sh.k.ct[ml];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                f_acc[j][l] = fmaf(static_cast<float>(i_acc[j][l]) - ct, sc, f_acc[j][l]);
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
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sh.epi[jj * 16 + sub_lane][wave * 16 + 2 * l + half_id] = f_acc[j][l] * sr_reg[l];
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

DEFINE_FQ2_KERNELS(fq3p5, kFq3p5)
DEFINE_FQ2_KERNELS(fq4,   kFq4)
DEFINE_FQ2_KERNELS(fq5,   kFq5)
DEFINE_FQ2_KERNELS(fq6,   kFq6)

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

DEFINE_FQ2_ROPE_KERNELS(fq3p5, kFq3p5)
DEFINE_FQ2_ROPE_KERNELS(fq4,   kFq4)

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

DEFINE_FQ2_WOA_KERNELS(fq3p5, kFq3p5)
DEFINE_FQ2_WOA_KERNELS(fq4,   kFq4)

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
    int r_in_tile, int half_base, int r0, int rr, float c_shift, float f_acc[8]) {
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

    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int rr = min(8, rows - r0);
        float f_acc[8];
        if (rr == 1) {
            Fq2DecSmallLoop<Code, 1>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else if (rr <= 4) {
            Fq2DecSmallLoop<Code, 4>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        } else {
            Fq2DecSmallLoop<Code, 8>(row_tiles, act_v4, act_scale, act_sum, nt_k, n_blk, ks, blk_start, r_in_tile, half_base, r0, rr, c_shift, f_acc);
        }
        if (ks > 0u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < rr) s_tmp[ks - 1u][i][lane] = f_acc[i];
            }
        }
        __syncthreads();
        if (ks == 0u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < rr) {
                    const float tot = f_acc[i] +
                        s_tmp[0][i][lane] + s_tmp[1][i][lane] + s_tmp[2][i][lane] +
                        s_tmp[3][i][lane] + s_tmp[4][i][lane] + s_tmp[5][i][lane] +
                        s_tmp[6][i][lane];
                    y_rot[static_cast<uint64_t>(r0 + i) * n_cur + blk32 * 32u + static_cast<uint32_t>(lane)] = tot * sr_v;
                }
            }
        }
        if (r0 + 8 < rows) __syncthreads();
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
