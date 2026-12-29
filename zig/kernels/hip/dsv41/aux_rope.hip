/* w-tri: the attention heads' RoPE for gfx1151, replacing the Triton _rope_heads (kernels.py at 222a9c0b) bit for bit.
 * ADAPTER.md section 6: group "aux", one by-value struct (tf_ds_aux_rope_heads_args, abi.h), registered in
 * registry.json.
 *
 * What it computes, in place, for each row r and head h of x bf16 [rows, h, hd]: the last rd dims as pairs
 * (x_e, x_o) = (x[hd - rd + 2 j], x[hd - rd + 2 j + 1]), j < rd / 2, rotated by position pos[r] with the fp32 tables
 * cos / sin [positions, rd / 2] (flags bit 0: inverse, sin negated): re = fma(x_e, c, -(x_o s)) and im = fma(x_e, s,
 * x_o c), or im = fma(x_o, c, x_e s) when inverse, each rounded to bf16 (nearest even): _rope_heads' compiled
 * contractions (found from its bits: t_hiprope compares every recorded variant bit for bit), so the bits equal the
 * Triton kernel's.
 * Work: a thread four pairs (16 bytes of x, 16 of cos and of sin), consecutive threads along a row's heads; no
 * thread depends on another (row invariance). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef float tf_f32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// fp32 -> bf16 bits, round to nearest even; NaN stays NaN
__device__ inline uint32_t bf16_rne(float f) { return tf_ds_bf16_rne(f); }
}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_rope_heads(tf_ds_aux_rope_heads_args a) {
    const int quads = a.rd / 8;                                // four pairs a thread
    const int64_t t = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t per_row = (int64_t)a.h * quads;
    if (t >= (int64_t)a.rows * per_row) return;
    const int64_t r = t / per_row;
    const int rem = (int)(t - r * per_row), head = rem / quads, q = rem - head * quads;
    const int64_t p = gp<const int64_t>(a.pos)[r];
    const tf_f32x4 c = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.cos) + p * (a.rd / 2) + 4 * q);
    tf_f32x4 s = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.sin) + p * (a.rd / 2) + 4 * q);
    const bool inv = a.flags & 1;
    if (inv) s = -s;
    TF_GLOBAL tf_u32x4* xp = reinterpret_cast<TF_GLOBAL tf_u32x4*>(
        gp<uint16_t>(a.x) + (r * a.h + head) * a.hd + (a.hd - a.rd) + 8 * q);
    const tf_u32x4 v = *xp;
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    const float cs[4] = {c.x, c.y, c.z, c.w}, sn[4] = {s.x, s.y, s.z, s.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float xe = __uint_as_float(w[i] << 16), xo = __uint_as_float(w[i] & 0xFFFF0000u);
        const float re = fmaf(xe, cs[i], -(xo * sn[i]));
        const float im = inv ? fmaf(xo, cs[i], xe * sn[i]) : fmaf(xe, sn[i], xo * cs[i]);
        o[i] = bf16_rne(re) | (bf16_rne(im) << 16);
    }
    *xp = tf_u32x4{o[0], o[1], o[2], o[3]};
}

namespace {
__device__ __forceinline__ float bf16_round_f32(float f) {
    return tf_ds_bf16_round_f32(f);
}

// Exact match to tri_kernels.py _e4m3_code_pos (f >= 0, clamped <= 448).
__device__ __forceinline__ uint32_t e4m3_code_pos(float f) {
    const uint32_t fb = __float_as_uint(f);
    if (fb >= (1087u << 20)) return 0x7Eu;
    if (fb < (121u << 23)) {
        return __float_as_uint(f + 16384.0f) - (141u << 23);
    }
    const uint32_t nor = (fb - (120u << 23) + 0x7FFFFu + ((fb >> 20) & 1u)) >> 20;
    return nor >= 0x7Fu ? 0x7Eu : nor;
}

// Exact match to tri_kernels.py _e4m3_decode (shared via fitq_common.cuh).
__device__ __forceinline__ float e4m3_decode(uint32_t c) {
    return tf_ds_e4m3_decode(c);
}

// Exact match to tri_kernels.py _e4m3_rt (preserves -0.0 sign bit).
__device__ __forceinline__ float e4m3_rt(float x) {
    const uint32_t bits = __float_as_uint(x);
    const float a = __uint_as_float(bits & 0x7FFFFFFFu);
    const float v = e4m3_decode(e4m3_code_pos(a));
    return __uint_as_float(__float_as_uint(v) | (bits & 0x80000000u));
}

// Exact match to tri_kernels.py _pow2_ceil for normal positive v.
__device__ __forceinline__ float pow2_ceil(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ex = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
    return __uint_as_float(ex << 23);
}

// Exact IEEE-754 reciprocal of a normal power-of-two float s = 2^k (k in [-126, 126]): x * pow2_rcp(s) == __fdiv_rn(x, s) bit-for-bit.
__device__ __forceinline__ float pow2_rcp(float s) {
    return __uint_as_float((254u << 23) - __float_as_uint(s));
}

// Exact match to tri_kernels.py _e2m1_round (t clamped to [-6, 6], ties to even code).
__device__ __forceinline__ uint32_t e2m1_round(float t) {
    const float a = fabsf(t);
    uint32_t idx = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f)
                 + (a > 2.5f)  + (a > 3.5f)  + (a > 5.0f);
    if (a == 0.75f || a == 1.75f || a == 3.5f) idx += 1u;
    return idx;
}

__device__ __forceinline__ float e2m1_mag(uint32_t idx) {
    return idx < 4u ? static_cast<float>(idx) * 0.5f
         : (idx == 4u ? 2.0f : (idx == 5u ? 3.0f : (idx == 6u ? 4.0f : 6.0f)));
}

// Exact Triton RDNA3 wave32 reduction tree (row_shr:8,4,2,1 + permlanex16); final sum is in lane 31.
__device__ __forceinline__ float wave_red_dpp_triton(float v) {
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x118, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x114, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x112, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x111, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0xffffffffu, 0xffffffffu, false, false));
    return v;
}

// Raw hardware v_sqrt_f32, matching Triton tl.sqrt() (avoids OCML Newton-Raphson 1-ULP divergence).
__device__ __forceinline__ float hw_sqrt_f32(float x) {
    float r;
    asm("v_sqrt_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
}  // namespace

/* Fused window KV RMSNorm + RoPE + E4M3 quant-dequant + ring scatter for D = 512 (0-bit exact to Triton _kv_norm_rope).
 * 1 row per 128-thread (4-wave) WG (2 pairs/thread: i0 = tid, i1 = tid + 128), matching Triton's exact fmaf pairing,
 * RDNA3 DPP reduction tree (row_shr:8,4,2,1 + permlanex16 + 4-wave xmask:2,1), and fmaf(sum, 1/512, eps). */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_kv_norm_rope(tf_ds_aux_kv_norm_rope_args a) {
    constexpr int D = 512;
    constexpr int HALF = 256;
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int i0 = tid;
    const int i1 = tid + 128;

    const TF_GLOBAL uint32_t* yp = reinterpret_cast<const TF_GLOBAL uint32_t*>(gp<const uint16_t>(a.y) + (int64_t)r * D);
    const uint32_t yv0 = yp[i0];
    const uint32_t yv1 = yp[i1];
    const float xe0 = __uint_as_float(yv0 << 16);
    const float xo0 = __uint_as_float(yv0 & 0xFFFF0000u);
    const float xe1 = __uint_as_float(yv1 << 16);
    const float xo1 = __uint_as_float(yv1 & 0xFFFF0000u);

    __shared__ float s_se[4];
    __shared__ float s_so[4];
    const float wse = wave_red_dpp_triton(fmaf(xe0, xe0, xe1 * xe1));
    const float wso = wave_red_dpp_triton(fmaf(xo0, xo0, xo1 * xo1));
    if (lane == 31) {
        s_se[wave] = wse;
        s_so[wave] = wso;
    }
    tf_ds_lds_sync();

    const float sum_e = (s_se[0] + s_se[2]) + (s_se[1] + s_se[3]);
    const float sum_o = (s_so[0] + s_so[2]) + (s_so[1] + s_so[3]);
    const float rinv = __fdiv_rn(1.0f, hw_sqrt_f32(fmaf(sum_e + sum_o, 1.0f / static_cast<float>(D), a.eps)));

    const TF_GLOBAL uint32_t* wp = reinterpret_cast<const TF_GLOBAL uint32_t*>(gp<const uint16_t>(a.w));
    const uint32_t wv0 = wp[i0];
    const uint32_t wv1 = wp[i1];
    float re0 = bf16_round_f32(__uint_as_float(wv0 << 16) * (xe0 * rinv));
    float im0 = bf16_round_f32(__uint_as_float(wv0 & 0xFFFF0000u) * (xo0 * rinv));
    float re1 = bf16_round_f32(__uint_as_float(wv1 << 16) * (xe1 * rinv));
    float im1 = bf16_round_f32(__uint_as_float(wv1 & 0xFFFF0000u) * (xo1 * rinv));

    const int rd_half = a.rd >> 1;
    const int pairs0 = HALF - rd_half;
    if (i1 >= pairs0) {
        const int64_t p = gp<const int64_t>(a.pos)[r];
        const TF_GLOBAL float* cosp = gp<const float>(a.cos) + p * rd_half;
        const TF_GLOBAL float* sinp = gp<const float>(a.sin) + p * rd_half;
        if (i0 >= pairs0) {
            const int j0 = i0 - pairs0;
            const float cs0 = cosp[j0], sn0 = sinp[j0];
            const float r0 = fmaf(re0, cs0, -(im0 * sn0));
            const float m0 = fmaf(re0, sn0, im0 * cs0);
            re0 = bf16_round_f32(r0);
            im0 = bf16_round_f32(m0);
        }
        const int j1 = i1 - pairs0;
        const float cs1 = cosp[j1], sn1 = sinp[j1];
        const float r1 = fmaf(re1, cs1, -(im1 * sn1));
        const float m1 = fmaf(re1, sn1, im1 * cs1);
        re1 = bf16_round_f32(r1);
        im1 = bf16_round_f32(m1);
    }

    if (a.flags & 1) {
        // 32-element block = 16 consecutive pairs = half-wave (0 LDS, 0 barrier).
        float amax0 = fmaxf(fabsf(re0), fabsf(im0));
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 8, 32));
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 4, 32));
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 2, 32));
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 1, 32));
        const float sb0 = pow2_ceil(__fdiv_rn(fmaxf(amax0, 1e-4f), 448.0f));
        const float rsb0 = pow2_rcp(sb0);
        re0 = e4m3_rt(fminf(fmaxf(re0 * rsb0, -448.0f), 448.0f)) * sb0;
        im0 = e4m3_rt(fminf(fmaxf(im0 * rsb0, -448.0f), 448.0f)) * sb0;

        float amax1 = fmaxf(fabsf(re1), fabsf(im1));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 8, 32));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 4, 32));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 2, 32));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 1, 32));
        const float sb1 = pow2_ceil(__fdiv_rn(fmaxf(amax1, 1e-4f), 448.0f));
        const float rsb1 = pow2_rcp(sb1);
        re1 = e4m3_rt(fminf(fmaxf(re1 * rsb1, -448.0f), 448.0f)) * sb1;
        im1 = e4m3_rt(fminf(fmaxf(im1 * rsb1, -448.0f), 448.0f)) * sb1;
    }

    const uint32_t out0 = bf16_rne(re0) | (bf16_rne(im0) << 16);
    const uint32_t out1 = bf16_rne(re1) | (bf16_rne(im1) << 16);
    TF_GLOBAL uint32_t* outp = reinterpret_cast<TF_GLOBAL uint32_t*>(gp<uint16_t>(a.out) + (int64_t)r * D);
    outp[i0] = out0;
    outp[i1] = out1;
    const int64_t slot = gp<const int64_t>(a.slot_of)[r];
    if (slot >= 0) {
        TF_GLOBAL uint32_t* ringp = reinterpret_cast<TF_GLOBAL uint32_t*>(gp<uint16_t>(a.ring) + slot * D);
        ringp[i0] = out0;
        ringp[i1] = out1;
    }
}

/* Fused optional RMSNorm + RoPE + packed FP4 store for D in {128, 512}, block in {16, 32}.
 * Packs 4 rows/WG for D = 128 and 1 row/WG for D = 512 so all 8 waves are utilized.
 * Exact bit-level parity: flags bit 2 selects prompt.zig exact.rmsNorm + exact.rope order vs round.zig Triton order. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_rmsnorm_rope_fp4_store(
    tf_ds_aux_rmsnorm_rope_fp4_store_args a) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool is128 = (a.d == 128);
    const int half = is128 ? 64 : 256;
    const int rows_wg = is128 ? 4 : 1;
    const int local_r = is128 ? (tid >> 6) : 0;
    const int i = is128 ? (tid & 63) : tid;
    const int r = blockIdx.x * rows_wg + local_r;
    const bool live = r < a.rows;

    float xe = 0.0f, xo = 0.0f;
    if (live) {
        const uint32_t xv = reinterpret_cast<const TF_GLOBAL uint32_t*>(
            gp<const uint16_t>(a.x) + (int64_t)r * a.xs)[i];
        xe = __uint_as_float(xv << 16);
        xo = __uint_as_float(xv & 0xFFFF0000u);
    }

    __shared__ float s_red[4][32];
    __shared__ float s_rinv[4];
    __shared__ uint8_t scode[512];

    if (a.flags & 1) {
        float rinv = 0.0f;
        if (is128 && (a.flags & 4)) {
            // Exact match to aux.hip tf_ds_aux_rms_norm (L = 32, 4-elem acc0..acc3, shfl_down 16..1, rsqrtf).
            const float a2 = xe * xe;
            const float b2 = xo * xo;
            const float c2 = __shfl_xor(a2, 1, 32);
            const float d2 = __shfl_xor(b2, 1, 32);
            if ((i & 1) == 0) s_red[local_r][i >> 1] = ((a2 + b2) + c2) + d2;
            tf_ds_lds_sync();
            if (i < 32) {
                float v = s_red[local_r][i];
                v = v + __shfl_down(v, 16, 32);
                v = v + __shfl_down(v, 8, 32);
                v = v + __shfl_down(v, 4, 32);
                v = v + __shfl_down(v, 2, 32);
                v = v + __shfl_down(v, 1, 32);
                if (i == 0) s_rinv[local_r] = rsqrtf(v * (1.0f / 128.0f) + a.eps);
            }
            tf_ds_lds_sync();
            rinv = s_rinv[local_r];
        } else if (is128) {
            // Exact match to Triton _rmsnorm (D = 128, 4 waves x 32 elems: row_shr:8 fmaf, 4, 2, 1 + permlanex16 + xmask).
            const float sq_e = xe * xe;
            const float sq_o = xo * xo;
            const float up4_e = __shfl_up(sq_e, 4, 32);
            const float up4_o = __shfl_up(sq_o, 4, 32);
            const int g8 = i & 7;
            float ae = (g8 >= 4) ? fmaf(xe, xe, up4_e) : sq_e;
            float ao = (g8 >= 4) ? fmaf(xo, xo, up4_o) : sq_o;
            const float up2_e = __shfl_up(ae, 2, 32);
            const float up2_o = __shfl_up(ao, 2, 32);
            if (g8 >= 2) { ae += up2_e; ao += up2_o; }
            const float up1_e = __shfl_up(ae, 1, 32);
            const float up1_o = __shfl_up(ao, 1, 32);
            if (g8 >= 1) { ae += up1_e; ao += up1_o; }
            const float half16 = ao + ae;
            const float other16 = __shfl_xor(half16, 8, 32);
            if ((i & 15) == 15) s_red[local_r][i >> 4] = half16 + other16;
            tf_ds_lds_sync();
            const float tot = (s_red[local_r][0] + s_red[local_r][2]) + (s_red[local_r][1] + s_red[local_r][3]);
            rinv = __fdiv_rn(1.0f, hw_sqrt_f32(fmaf(tot, 1.0f / 128.0f, a.eps)));
        } else {
            const float wsum = tf_ds_wave_sum(xe * xe + xo * xo);
            if (lane == 0) s_red[0][wave] = wsum;
            tf_ds_lds_sync();
            const float tot = ((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3]))
                            + ((s_red[0][4] + s_red[0][5]) + (s_red[0][6] + s_red[0][7]));
            const float mean_eps = fmaf(tot, 1.0f / 512.0f, a.eps);
            rinv = (a.flags & 4) ? rsqrtf(tot * (1.0f / 512.0f) + a.eps) : __fdiv_rn(1.0f, hw_sqrt_f32(mean_eps));
        }
        if (live) {
            const uint32_t wv = reinterpret_cast<const TF_GLOBAL uint32_t*>(gp<const uint16_t>(a.w))[i];
            const float we = __uint_as_float(wv << 16);
            const float wo = __uint_as_float(wv & 0xFFFF0000u);
            xe = bf16_round_f32(we * (xe * rinv));
            xo = bf16_round_f32(wo * (xo * rinv));
        }
    }

    const int rd_half = a.rd >> 1;
    const int pairs0 = half - rd_half;
    if (live && i >= pairs0) {
        const int64_t p = gp<const int64_t>(a.pos)[r];
        const int j = i - pairs0;
        const float cs = gp<const float>(a.cos)[p * rd_half + j];
        const float sn = gp<const float>(a.sin)[p * rd_half + j];
        const float r0 = fmaf(xe, cs, -(xo * sn));
        const float i0 = (a.flags & 4) ? fmaf(xo, cs, xe * sn) : fmaf(xe, sn, xo * cs);
        xe = bf16_round_f32(r0);
        xo = bf16_round_f32(i0);
    }

    // Block amax via in-wave XOR shuffles (block 16 -> 8 threads; block 32 -> 16 threads).
    float amax = fmaxf(fabsf(xe), fabsf(xo));
    if (a.block == 32) amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    uint32_t sb;
    float sc;
    float te, to;
    if (a.flags & 2) {
        const float f = __fdiv_rn(fmaxf(amax, 6.0f * 0.001953125f), 6.0f);
        sb = e4m3_code_pos(f);
        sc = e4m3_decode(sb);
        te = fminf(fmaxf(__fdiv_rn(xe, sc), -6.0f), 6.0f);
        to = fminf(fmaxf(__fdiv_rn(xo, sc), -6.0f), 6.0f);
    } else {
        const float f = __fdiv_rn(fmaxf(amax, 6.0f * 0x1p-126f), 6.0f);
        const uint32_t bits = __float_as_uint(f);
        sb = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
        sc = __uint_as_float(sb << 23);
        const float rcp = pow2_rcp(sc);
        te = fminf(fmaxf(xe * rcp, -6.0f), 6.0f);
        to = fminf(fmaxf(xo * rcp, -6.0f), 6.0f);
    }
    const uint32_t ie = e2m1_round(te);
    const uint32_t io = e2m1_round(to);
    const uint8_t ce = static_cast<uint8_t>(ie | ((te < 0.0f && ie > 0u) ? 8u : 0u));
    const uint8_t co = static_cast<uint8_t>(io | ((to < 0.0f && io > 0u) ? 8u : 0u));

    uint8_t* row_code = &scode[local_r * a.d];
    row_code[2 * i] = ce;
    row_code[2 * i + 1] = co;
    tf_ds_lds_sync();

    if (live) {
        const int64_t dst_row = gp<const int64_t>(a.dst_rows)[r];
        gp<uint8_t>(a.codes)[dst_row * half + i] = static_cast<uint8_t>(row_code[i] | (row_code[i + half] << 4));
        const int pair_blk = a.block >> 1;  // 8 (block=16) or 16 (block=32)
        if ((i & (pair_blk - 1)) == 0) {
            const int nb = a.d / a.block;
            gp<uint8_t>(a.scales)[dst_row * nb + (i / pair_blk)] = static_cast<uint8_t>(sb);
        }
    }
}

/* Fused indexer query RoPE + FP4 pow2 quant-dequant for hd = 128, block = 32.
 * 4 heads per 256-thread WG (64 pairs/head, 16 pairs/block = half-wave; 0 LDS, 0 barriers). */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_rope_fp4qd_p2(tf_ds_aux_rope_fp4qd_p2_args a) {
    constexpr int HD = 128;
    constexpr int HALF = 64;
    const int tid = threadIdx.x;
    const int local_h = tid >> 6;
    const int i = tid & 63;
    const int64_t gh = (int64_t)blockIdx.x * 4 + local_h;
    if (gh >= (int64_t)a.rows * a.h) return;

    const uint32_t xv = reinterpret_cast<const TF_GLOBAL uint32_t*>(gp<const uint16_t>(a.x) + gh * HD)[i];
    float xe = __uint_as_float(xv << 16);
    float xo = __uint_as_float(xv & 0xFFFF0000u);

    const int rd_half = a.rd >> 1;
    const int pairs0 = HALF - rd_half;
    if (i >= pairs0) {
        const int64_t r = gh / a.h;
        const int64_t p = gp<const int64_t>(a.pos)[r];
        const int j = i - pairs0;
        const float cs = gp<const float>(a.cos)[p * rd_half + j];
        const float sn = gp<const float>(a.sin)[p * rd_half + j];
        const float r0 = fmaf(xe, cs, -(xo * sn));
        const float i0 = fmaf(xe, sn, xo * cs);
        xe = bf16_round_f32(r0);
        xo = bf16_round_f32(i0);
    }

    // 32-element block = 16 consecutive threads = half-wave.
    float amax = fmaxf(fabsf(xe), fabsf(xo));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float sc = pow2_ceil(__fdiv_rn(fmaxf(amax, 6.0f * 0x1p-126f), 6.0f));
    const float rsc = pow2_rcp(sc);
    const float te = fminf(fmaxf(xe * rsc, -6.0f), 6.0f);
    const float to = fminf(fmaxf(xo * rsc, -6.0f), 6.0f);
    const float ge = e2m1_mag(e2m1_round(te));
    const float go = e2m1_mag(e2m1_round(to));
    const float qe = __uint_as_float(__float_as_uint(ge) | (__float_as_uint(te) & 0x80000000u));
    const float qo = __uint_as_float(__float_as_uint(go) | (__float_as_uint(to) & 0x80000000u));

    const uint32_t out_pair = bf16_rne(qe * sc) | (bf16_rne(qo * sc) << 16);
    reinterpret_cast<TF_GLOBAL uint32_t*>(gp<uint16_t>(a.out) + gh * HD)[i] = out_pair;
}
