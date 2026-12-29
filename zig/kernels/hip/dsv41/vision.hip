#pragma clang fp contract(off)
// The DeepSeek-V4.1 vision tower and aligner on gfx1151 (vit_hip.zig launches them); third-party helpers marked below.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

// Every FP32 operation is one IEEE operation in a declared order: no contraction (the pragma above), no fast math.
#define TF_DS_VISION_THREADS 256

static __device__ __forceinline__ uint16_t tf_ds_v_bf16_round(float v) { return tf_ds_bf16_rne_u16(v); }
static __device__ __forceinline__ float tf_ds_v_bf16_float(uint16_t b) { return __uint_as_float((uint32_t)b << 16u); }

static __device__ __forceinline__ float tf_ds_v_pow2(int k) { return __uint_as_float((uint32_t)(k + 127) << 23u); }

// declared_exp of strix-halo-engine-lab (hyukudan, Apache-2.0; THIRD_PARTY_NOTICES.md): Cody-Waite, degree-7 Taylor.
static __device__ __forceinline__ float tf_ds_v_exp(float x) {
    if (!(x == x)) return x;
    if (x > 88.0f) return __builtin_huge_valf();
    if (x < -103.0f) return 0.0f;
    const float n = __builtin_rintf(x * 1.44269504f);
    const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
    float p = 1.98412698e-4f;
    p = p * r + 1.38888889e-3f;
    p = p * r + 8.33333333e-3f;
    p = p * r + 4.16666667e-2f;
    p = p * r + 1.66666667e-1f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int k = (int)n, k1 = k / 2, k2 = k - k1;
    return (p * tf_ds_v_pow2(k1)) * tf_ds_v_pow2(k2);
}

// declared_sqrt of strix-halo-engine-lab (hyukudan, Apache-2.0): the correctly rounded double root, rounded to float.
static __device__ __forceinline__ float tf_ds_v_sqrt(float x) { return (float)__dsqrt_rn((double)x); }

// erff of fdlibm as musl carries it (FreeBSD s_erff.c). Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this software is freely granted, provided that this notice is preserved.
static __device__ __forceinline__ float tf_ds_v_erf(float x) {
    const uint32_t bits = __float_as_uint(x);
    const bool negative = (bits >> 31u) != 0u;
    const uint32_t ix = bits & 0x7FFFFFFFu;
    if (ix > 0x7F800000u) return x;
    if (ix == 0x7F800000u) return negative ? -1.0f : 1.0f;
    if (ix < 0x3F580000u) {  // |x| < 0.84375
        if (ix < 0x31800000u) return 0.125f * (8.0f * x + 1.0270333290e+00f * x);
        const float z = x * x;
        const float r = 1.2837916613e-01f + z * (-3.2504209876e-01f + z * (-2.8481749818e-02f + z * (-5.7702702470e-03f + z * -2.3763017452e-05f)));
        const float s = 1.0f + z * (3.9791721106e-01f + z * (6.5022252500e-02f + z * (5.0813062117e-03f + z * (1.3249473704e-04f + z * -3.9602282413e-06f))));
        const float y = r / s;
        return x + x * y;
    }
    float y;
    const float ax = negative ? -x : x;
    if (ix < 0x3FA00000u) {  // |x| < 1.25
        const float s = ax - 1.0f;
        const float P = -2.3621185683e-03f + s * (4.1485610604e-01f + s * (-3.7220788002e-01f + s * (3.1834661961e-01f + s * (-1.1089469492e-01f + s * (3.5478305072e-02f + s * -2.1663755178e-03f)))));
        const float Q = 1.0f + s * (1.0642088205e-01f + s * (5.4039794207e-01f + s * (7.1828655899e-02f + s * (1.2617121637e-01f + s * (1.3637083583e-02f + s * 1.1984500103e-02f)))));
        y = 8.4506291151e-01f + P / Q;
    } else if (ix < 0x40C00000u) {  // |x| < 6
        const float s = 1.0f / (ax * ax);
        float R, S;
        if (ix < 0x4036DB6Du) {  // |x| < 1/0.35
            R = -9.8649440333e-03f + s * (-6.9385856390e-01f + s * (-1.0558626175e+01f + s * (-6.2375331879e+01f + s * (-1.6239666748e+02f + s * (-1.8460508728e+02f + s * (-8.1287437439e+01f + s * -9.8143291473e+00f))))));
            S = 1.0f + s * (1.9651271820e+01f + s * (1.3765776062e+02f + s * (4.3456588745e+02f + s * (6.4538726807e+02f + s * (4.2900814819e+02f + s * (1.0863500214e+02f + s * (6.5702495575e+00f + s * -6.0424413532e-02f)))))));
        } else {
            R = -9.8649431020e-03f + s * (-7.9928326607e-01f + s * (-1.7757955551e+01f + s * (-1.6063638306e+02f + s * (-6.3756646729e+02f + s * (-1.0250950928e+03f + s * -4.8351919556e+02f)))));
            S = 1.0f + s * (3.0338060379e+01f + s * (3.2579251099e+02f + s * (1.5367296143e+03f + s * (3.1998581543e+03f + s * (2.5530502930e+03f + s * (4.7452853394e+02f + s * -2.2440952301e+01f))))));
        }
        const float z = __uint_as_float(__float_as_uint(ax) & 0xFFFFE000u);
        const float erfc = tf_ds_v_exp(-z * z - 0.5625f) * tf_ds_v_exp((z - ax) * (z + ax) + R / S) / ax;
        y = 1.0f - erfc;
    } else {
        y = 1.0f;
    }
    return negative ? -y : y;
}

// GELU (exact form, torch's CUDA order): (x * 0.5) * (1 + erf(x * sqrt(1/2))).
static __device__ __forceinline__ float tf_ds_v_gelu(float x) { return (x * 0.5f) * (1.0f + tf_ds_v_erf(x * 0.70710678118654752f)); }
// bf16(bf16(silu(gate)) * up), silu(g) = g / (1 + exp(-g)).
static __device__ __forceinline__ uint16_t tf_ds_v_silu_mul(uint16_t gate, uint16_t up) {
    const float g = tf_ds_v_bf16_float(gate);
    return tf_ds_v_bf16_round(tf_ds_v_bf16_float(tf_ds_v_bf16_round(g / (1.0f + tf_ds_v_exp(-g)))) * tf_ds_v_bf16_float(up));
}

// linear: y [M, O] = bf16(acc + bf16 bias), acc the FP32 fma chain over k ascending from +0 (16-k tiles, zero tails)
#define TF_DS_VISION_BM 128
#define TF_DS_VISION_BO 128
#define TF_DS_VISION_BK 16
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_linear(const uint16_t* x, const uint16_t* w, const uint16_t* bias, uint16_t* y, int32_t M, int32_t O, int32_t K) {
    __shared__ float As[TF_DS_VISION_BK][TF_DS_VISION_BM + 4];
    __shared__ float Bs[TF_DS_VISION_BK][TF_DS_VISION_BO + 4];
    const int tx = (int)(threadIdx.x % 16u), ty = (int)(threadIdx.x / 16u);
    const int o0 = (int)blockIdx.x * TF_DS_VISION_BO, m0 = (int)blockIdx.y * TF_DS_VISION_BM;
    float acc[8][8];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TF_DS_VISION_BK) {
        for (int e = (int)threadIdx.x; e < TF_DS_VISION_BM * TF_DS_VISION_BK; e += TF_DS_VISION_THREADS) {
            const int mi = e / TF_DS_VISION_BK, kk = e % TF_DS_VISION_BK, m = m0 + mi, k = k0 + kk;
            As[kk][mi] = (m < M && k < K) ? tf_ds_v_bf16_float(x[(int64_t)m * K + k]) : 0.0f;
        }
        for (int e = (int)threadIdx.x; e < TF_DS_VISION_BO * TF_DS_VISION_BK; e += TF_DS_VISION_THREADS) {
            const int oi = e / TF_DS_VISION_BK, kk = e % TF_DS_VISION_BK, o = o0 + oi, k = k0 + kk;
            Bs[kk][oi] = (o < O && k < K) ? tf_ds_v_bf16_float(w[(int64_t)o * K + k]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < TF_DS_VISION_BK; ++kk) {
            float av[8], bv[8];
            for (int i = 0; i < 8; ++i) av[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < 8; ++j) bv[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) acc[i][j] = __builtin_fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + ty + 16 * i;
        if (m >= M) continue;
        for (int j = 0; j < 8; ++j) {
            const int o = o0 + tx + 16 * j;
            if (o >= O) continue;
            const float v = bias ? acc[i][j] + tf_ds_v_bf16_float(bias[o]) : acc[i][j];
            y[(int64_t)m * O + o] = tf_ds_v_bf16_round(v);
        }
    }
}

static __device__ __forceinline__ float tf_ds_v_wave_sum(float v) { return tf_ds_wave_sum(v); }

// RMSNorm: out = bf16(w * (x * (1 / sqrt(ss / D + eps)))), one wave a row, its lanes summed by the xor butterfly
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_rms_norm(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int32_t rows, int32_t D, float eps) {
    const int row = (int)(blockIdx.x * (TF_DS_VISION_THREADS / 32u) + threadIdx.x / 32u), lane = (int)(threadIdx.x % 32u);
    if (row >= rows) return;
    const uint16_t* xr = x + (int64_t)row * D;
    uint16_t* dst = out + (int64_t)row * D;
    if (D == 1024) {
        float xv[32];
        float part = 0.0f;
#pragma unroll
        for (int u = 0; u < 32; ++u) {
            const float v = tf_ds_v_bf16_float(xr[lane + u * 32]);
            xv[u] = v;
            part = __builtin_fmaf(v, v, part);
        }
        const float r = 1.0f / tf_ds_v_sqrt(tf_ds_v_wave_sum(part) / 1024.0f + eps);
#pragma unroll
        for (int u = 0; u < 32; ++u) {
            const int k = lane + u * 32;
            dst[k] = tf_ds_v_bf16_round(tf_ds_v_bf16_float(w[k]) * (xv[u] * r));
        }
        return;
    }
    float part = 0.0f;
    for (int k = lane; k < D; k += 32) {
        const float v = tf_ds_v_bf16_float(xr[k]);
        part = __builtin_fmaf(v, v, part);
    }
    const float r = 1.0f / tf_ds_v_sqrt(tf_ds_v_wave_sum(part) / (float)D + eps);
    for (int k = lane; k < D; k += 32)
        dst[k] = tf_ds_v_bf16_round(tf_ds_v_bf16_float(w[k]) * (tf_ds_v_bf16_float(xr[k]) * r));
}

// attention of qkv [N, 3D] (16 heads of 64): a block per (64 rows, head), thread 16 tr + tc on rows 4 tr .. 4 tr + 3
#define TF_DS_VISION_QT 64
#define TF_DS_VISION_KB 64
#define TF_DS_VISION_HD 64
static __device__ __forceinline__ float tf_ds_v_half_max(float v) {
    for (int d = 8; d != 0; d /= 2) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}
static __device__ __forceinline__ float tf_ds_v_half_sum(float v) {
    for (int d = 8; d != 0; d /= 2) v = v + __shfl_xor(v, d, 32);
    return v;
}
static __device__ __forceinline__ void tf_ds_v_unpack(uint2 w, float* f) {
    f[0] = __uint_as_float(w.x << 16u);
    f[1] = __uint_as_float(w.x & 0xFFFF0000u);
    f[2] = __uint_as_float(w.y << 16u);
    f[3] = __uint_as_float(w.y & 0xFFFF0000u);
}
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_attention(const uint16_t* qkv, uint16_t* attn, int32_t N, int32_t D) {
    constexpr int kS = 68, kQT = TF_DS_VISION_QT, kKB = TF_DS_VISION_KB, kHD = TF_DS_VISION_HD, kThreads = TF_DS_VISION_THREADS;
    __shared__ __attribute__((aligned(16))) float Qs[kHD][kS];  // [d][row]
    __shared__ __attribute__((aligned(16))) float KP[kHD][kS];  // [d][key] for the scores, then [key][row] for P
    __shared__ __attribute__((aligned(16))) float Vs[kKB][kS];  // [key][d]
    const int hh = (int)blockIdx.y, q0 = (int)blockIdx.x * kQT;
    const int t = (int)threadIdx.x, tr = t / 16, tc = t % 16;
    const int64_t row3 = 3LL * D;
    for (int e = t; e < kQT * kHD / 4; e += kThreads) {
        const int r = e / (kHD / 4), dq = (e % (kHD / 4)) * 4;
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (q0 + r < N) tf_ds_v_unpack(*reinterpret_cast<const uint2*>(qkv + (q0 + r) * row3 + hh * kHD + dq), f);
        for (int i = 0; i < 4; ++i) Qs[dq + i][r] = f[i];
    }
    // keys 4 tc .. 4 tc + 3 for the scores, dims 4 tc .. 4 tc + 3 for the output; a row's max and sum on its 16 lanes
    float o[4][4], m[4], lsum[4];
    for (int a = 0; a < 4; ++a) {
        m[a] = -__builtin_huge_valf();
        lsum[a] = 0.0f;
        for (int b = 0; b < 4; ++b) o[a][b] = 0.0f;
    }
    // the next key tile's K and V are fetched into registers while the current tile is computed
    constexpr int kLoads = kKB * kHD / 4 / kThreads;
    static_assert(kKB * kHD / 4 % kThreads == 0, "tile load split");
    uint2 nk[kLoads], nv[kLoads];
    auto fetch = [&](int jstart) {
        const int kc = min(kKB, N - jstart);
        for (int u = 0; u < kLoads; ++u) {
            const int e = t + u * kThreads, jj = e / (kHD / 4), dq = (e % (kHD / 4)) * 4;
            nk[u] = make_uint2(0u, 0u);
            nv[u] = make_uint2(0u, 0u);
            if (jj < kc) {
                const uint16_t* src = qkv + (jstart + jj) * row3 + hh * kHD + dq;
                nk[u] = *reinterpret_cast<const uint2*>(src + D);
                nv[u] = *reinterpret_cast<const uint2*>(src + 2LL * D);
            }
        }
    };
    fetch(0);
    for (int j0 = 0; j0 < N; j0 += kKB) {
        const int kn = min(kKB, N - j0);
        __syncthreads();  // the previous block's P and V reads are done
        for (int u = 0; u < kLoads; ++u) {
            const int e = t + u * kThreads, jj = e / (kHD / 4), dq = (e % (kHD / 4)) * 4;
            float fk[4], fv[4];
            tf_ds_v_unpack(nk[u], fk);
            tf_ds_v_unpack(nv[u], fv);
            for (int i = 0; i < 4; ++i) KP[dq + i][jj] = fk[i];
            *reinterpret_cast<float4*>(&Vs[jj][dq]) = make_float4(fv[0], fv[1], fv[2], fv[3]);
        }
        __syncthreads();
        if (j0 + kKB < N) fetch(j0 + kKB);
        // scores: s = (sum over d ascending of fma(q, k)) * 0.125
        float acc[4][4];
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) acc[a][b] = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kHD; ++d) {
            const float4 qv = *reinterpret_cast<const float4*>(&Qs[d][4 * tr]);
            const float4 kv = *reinterpret_cast<const float4*>(&KP[d][4 * tc]);
            const float qa[4] = {qv.x, qv.y, qv.z, qv.w}, kb[4] = {kv.x, kv.y, kv.z, kv.w};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) acc[a][b] = __builtin_fmaf(qa[a], kb[b], acc[a][b]);
        }
        __syncthreads();  // every thread is done with the K tile; KP becomes P
        // per row: block max over valid keys, m' = max(m, max), a = exp(m - m'), p = exp(s - m'), l = l * a + block sum
        float al[4];
        for (int a = 0; a < 4; ++a) {
            float s[4], mb = -__builtin_huge_valf();
            for (int b = 0; b < 4; ++b) {
                s[b] = acc[a][b] * 0.125f;
                if (4 * tc + b < kn) mb = fmaxf(mb, s[b]);
            }
            mb = tf_ds_v_half_max(mb);
            const float mn = fmaxf(m[a], mb);
            al[a] = tf_ds_v_exp(m[a] - mn);
            m[a] = mn;
            float p[4];
            for (int b = 0; b < 4; ++b) p[b] = 4 * tc + b < kn ? tf_ds_v_exp(s[b] - mn) : 0.0f;
            const float g = tf_ds_v_half_sum(((p[0] + p[1]) + p[2]) + p[3]);
            lsum[a] = lsum[a] * al[a];
            lsum[a] = lsum[a] + g;
            for (int b = 0; b < 4; ++b) KP[4 * tc + b][4 * tr + a] = p[b];
        }
        __syncthreads();
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) o[a][b] = o[a][b] * al[a];
#pragma unroll 8
        for (int jj = 0; jj < kn; ++jj) {
            const float4 pv = *reinterpret_cast<const float4*>(&KP[jj][4 * tr]);
            const float4 vv = *reinterpret_cast<const float4*>(&Vs[jj][4 * tc]);
            const float pa[4] = {pv.x, pv.y, pv.z, pv.w}, vb[4] = {vv.x, vv.y, vv.z, vv.w};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) o[a][b] = __builtin_fmaf(pa[a], vb[b], o[a][b]);
        }
    }
    for (int a = 0; a < 4; ++a) {
        const int i = q0 + 4 * tr + a;
        if (i >= N) continue;
        for (int b = 0; b < 4; ++b) attn[(int64_t)i * D + hh * kHD + 4 * tc + b] = tf_ds_v_bf16_round(o[a][b] / lsum[a]);
    }
}

static __device__ __forceinline__ uint32_t tf_ds_v_pack2_bf16(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16u);
}

// rotary on q and k in place (rotate-half within each head): grid-stride, vectorized 4 pairs/thread when aligned
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_rope(uint16_t* __restrict__ qkv, const float* __restrict__ cosv, const float* __restrict__ sinv,
                  int32_t N, int32_t D, int32_t heads, int32_t hd) {
    const int half = hd / 2;
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if ((half & 3) == 0 && (D & 3) == 0 && ((((uintptr_t)qkv | (uintptr_t)cosv | (uintptr_t)sinv) & 7u) == 0u)) {
        const int half4 = half >> 2;
        const int64_t total4 = (int64_t)N * 2 * heads * half4;
        for (int64_t idx = tid; idx < total4; idx += stride) {
            const int j4 = (int)(idx % half4);
            const int64_t t1 = idx / half4;
            const int hh = (int)(t1 % heads);
            const int64_t t2 = t1 / heads;
            const int part = (int)(t2 & 1);
            const int n = (int)(t2 >> 1);
            const int j = j4 << 2;
            uint16_t* v = qkv + (int64_t)n * 3 * D + (int64_t)part * D + (int64_t)hh * hd;
            float x1[4], x2[4];
            tf_ds_v_unpack(*reinterpret_cast<const uint2*>(v + j), x1);
            tf_ds_v_unpack(*reinterpret_cast<const uint2*>(v + j + half), x2);
            const float* cp = cosv + (int64_t)n * half + j;
            const float* sp = sinv + (int64_t)n * half + j;
            const float c[4] = {cp[0], cp[1], cp[2], cp[3]};
            const float s[4] = {sp[0], sp[1], sp[2], sp[3]};
            uint16_t o1[4], o2[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float a = x1[u] * c[u], b = x2[u] * s[u], d = x2[u] * c[u], e = x1[u] * s[u];
                o1[u] = tf_ds_v_bf16_round(a - b);
                o2[u] = tf_ds_v_bf16_round(d + e);
            }
            *reinterpret_cast<uint2*>(v + j) = make_uint2(tf_ds_v_pack2_bf16(o1[0], o1[1]), tf_ds_v_pack2_bf16(o1[2], o1[3]));
            *reinterpret_cast<uint2*>(v + j + half) = make_uint2(tf_ds_v_pack2_bf16(o2[0], o2[1]), tf_ds_v_pack2_bf16(o2[2], o2[3]));
        }
        return;
    }
    const int64_t total = (int64_t)N * 2 * heads * half;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int j = (int)(idx % half), hh = (int)((idx / half) % heads), part = (int)((idx / half / heads) % 2);
        const int n = (int)(idx / half / heads / 2);
        uint16_t* v = qkv + (int64_t)n * 3 * D + (int64_t)part * D + (int64_t)hh * hd;
        const float x1 = tf_ds_v_bf16_float(v[j]), x2 = tf_ds_v_bf16_float(v[j + half]);
        const float c = cosv[(int64_t)n * half + j], s = sinv[(int64_t)n * half + j];
        const float a = x1 * c, b = x2 * s, d = x2 * c, e = x1 * s;
        v[j] = tf_ds_v_bf16_round(a - b);
        v[j + half] = tf_ds_v_bf16_round(d + e);
    }
}

// x = bf16(x + y)
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_add(uint16_t* __restrict__ x, const uint16_t* __restrict__ y, int64_t n) {
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if ((((uintptr_t)x | (uintptr_t)y) & 15u) == 0u) {
        const int64_t n8 = n >> 3;
        uint4* x4 = reinterpret_cast<uint4*>(x);
        const uint4* y4 = reinterpret_cast<const uint4*>(y);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 vx = x4[i], vy = y4[i];
            const uint32_t ax[4] = {vx.x, vx.y, vx.z, vx.w};
            const uint32_t ay[4] = {vy.x, vy.y, vy.z, vy.w};
            uint32_t out[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t lo = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(ax[u] & 0xFFFFu)) + tf_ds_v_bf16_float((uint16_t)(ay[u] & 0xFFFFu)));
                const uint16_t hi = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(ax[u] >> 16u)) + tf_ds_v_bf16_float((uint16_t)(ay[u] >> 16u)));
                out[u] = tf_ds_v_pack2_bf16(lo, hi);
            }
            x4[i] = make_uint4(out[0], out[1], out[2], out[3]);
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride)
            x[i] = tf_ds_v_bf16_round(tf_ds_v_bf16_float(x[i]) + tf_ds_v_bf16_float(y[i]));
        return;
    }
    for (int64_t i = tid; i < n; i += stride)
        x[i] = tf_ds_v_bf16_round(tf_ds_v_bf16_float(x[i]) + tf_ds_v_bf16_float(y[i]));
}

// mid [N, I] = silu(gate) * up of gu [N, 2I] (gate first)
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_silu_mul(const uint16_t* __restrict__ gu, uint16_t* __restrict__ mid, int32_t N, int32_t I) {
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if ((I & 7) == 0 && ((((uintptr_t)gu | (uintptr_t)mid) & 15u) == 0u)) {
        const int64_t I8 = (int64_t)I >> 3;
        const int64_t total8 = (int64_t)N * I8;
        const uint4* gu4 = reinterpret_cast<const uint4*>(gu);
        uint4* mid4 = reinterpret_cast<uint4*>(mid);
        for (int64_t i = tid; i < total8; i += stride) {
            const int64_t n = i / I8, k8 = i % I8;
            const uint4 vg = gu4[n * 2 * I8 + k8];
            const uint4 vu = gu4[n * 2 * I8 + I8 + k8];
            const uint32_t ag[4] = {vg.x, vg.y, vg.z, vg.w};
            const uint32_t au[4] = {vu.x, vu.y, vu.z, vu.w};
            uint32_t out[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t lo = tf_ds_v_silu_mul((uint16_t)(ag[u] & 0xFFFFu), (uint16_t)(au[u] & 0xFFFFu));
                const uint16_t hi = tf_ds_v_silu_mul((uint16_t)(ag[u] >> 16u), (uint16_t)(au[u] >> 16u));
                out[u] = tf_ds_v_pack2_bf16(lo, hi);
            }
            mid4[i] = make_uint4(out[0], out[1], out[2], out[3]);
        }
        return;
    }
    const int64_t total = (int64_t)N * I;
    for (int64_t i = tid; i < total; i += stride) {
        const int64_t n = i / I, k = i % I;
        mid[i] = tf_ds_v_silu_mul(gu[n * 2 * I + k], gu[n * 2 * I + I + k]);
    }
}

// v = bf16(gelu(v))
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_gelu(uint16_t* __restrict__ v, int64_t n) {
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if (((uintptr_t)v & 15u) == 0u) {
        const int64_t n8 = n >> 3;
        uint4* v4 = reinterpret_cast<uint4*>(v);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 vx = v4[i];
            const uint32_t ax[4] = {vx.x, vx.y, vx.z, vx.w};
            uint32_t out[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t lo = tf_ds_v_bf16_round(tf_ds_v_gelu(tf_ds_v_bf16_float((uint16_t)(ax[u] & 0xFFFFu))));
                const uint16_t hi = tf_ds_v_bf16_round(tf_ds_v_gelu(tf_ds_v_bf16_float((uint16_t)(ax[u] >> 16u))));
                out[u] = tf_ds_v_pack2_bf16(lo, hi);
            }
            v4[i] = make_uint4(out[0], out[1], out[2], out[3]);
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride)
            v[i] = tf_ds_v_bf16_round(tf_ds_v_gelu(tf_ds_v_bf16_float(v[i])));
        return;
    }
    for (int64_t i = tid; i < n; i += stride)
        v[i] = tf_ds_v_bf16_round(tf_ds_v_gelu(tf_ds_v_bf16_float(v[i])));
}

// M x M unfold: feature ch M M + ki M + kj of cell (lh, lw) is patch (M lh + ki, M lw + kj), 0 past the grid
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_unfold(const uint16_t* __restrict__ h, uint16_t* __restrict__ unf, int32_t vit_w, int32_t vit_h,
                    int32_t llm_w, int32_t llm_h, int32_t D, int32_t M) {
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if (M == 3) {
        const int64_t total_cc = (int64_t)llm_w * llm_h * D;
        for (int64_t idx = tid; idx < total_cc; idx += stride) {
            const int64_t cell = idx / D;
            const int ch = (int)(idx % D);
            const int lh = (int)(cell / llm_w), lw = (int)(cell % llm_w);
            const int py0 = lh * 3, px0 = lw * 3;
            uint16_t* dst = unf + idx * 9;
#pragma unroll
            for (int ki = 0; ki < 3; ++ki) {
                const int py = py0 + ki;
                const bool y_ok = py < vit_h;
                const int64_t row_off = (int64_t)py * vit_w;
#pragma unroll
                for (int kj = 0; kj < 3; ++kj) {
                    const int px = px0 + kj;
                    dst[ki * 3 + kj] = (y_ok && px < vit_w) ? h[(row_off + px) * D + ch] : (uint16_t)0;
                }
            }
        }
        return;
    }
    const int64_t F = (int64_t)D * M * M;
    const int64_t total = (int64_t)llm_w * llm_h * F;
    for (int64_t i = tid; i < total; i += stride) {
        const int64_t cell = i / F, f = i % F;
        const int ch = (int)(f / (M * M)), ki = (int)((f / M) % M), kj = (int)(f % M);
        const int lh = (int)(cell / llm_w), lw = (int)(cell % llm_w);
        const int py = lh * M + ki, px = lw * M + kj;
        unf[i] = (py < vit_h && px < vit_w) ? h[((int64_t)py * vit_w + px) * D + ch] : (uint16_t)0;
    }
}

// the span [llm_h * (llm_w + 1) + 2, D]: START, (each row of cells, NEWLINE), END
extern "C" __global__ void __launch_bounds__(TF_DS_VISION_THREADS)
tf_ds_vision_span(const uint16_t* __restrict__ rows, const uint16_t* __restrict__ start,
                  const uint16_t* __restrict__ newline, const uint16_t* __restrict__ end,
                  uint16_t* __restrict__ out, int32_t llm_w, int32_t llm_h, int32_t D) {
    const int span = llm_h * (llm_w + 1) + 2;
    const int64_t tid = (int64_t)blockIdx.x * TF_DS_VISION_THREADS + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * TF_DS_VISION_THREADS;
    if ((D & 7) == 0 && ((((uintptr_t)rows | (uintptr_t)start | (uintptr_t)newline | (uintptr_t)end | (uintptr_t)out) & 15u) == 0u)) {
        const int64_t D8 = (int64_t)D >> 3;
        const int64_t total8 = (int64_t)span * D8;
        const uint4* r4 = reinterpret_cast<const uint4*>(rows);
        const uint4* s4 = reinterpret_cast<const uint4*>(start);
        const uint4* nl4 = reinterpret_cast<const uint4*>(newline);
        const uint4* e4 = reinterpret_cast<const uint4*>(end);
        uint4* o4 = reinterpret_cast<uint4*>(out);
        for (int64_t i = tid; i < total8; i += stride) {
            const int t = (int)(i / D8), c8 = (int)(i % D8);
            uint4 v;
            if (t == 0) v = s4[c8];
            else if (t == span - 1) v = e4[c8];
            else {
                const int k = t - 1, row = k / (llm_w + 1), col = k % (llm_w + 1);
                v = (col == llm_w) ? nl4[c8] : r4[((int64_t)row * llm_w + col) * D8 + c8];
            }
            o4[i] = v;
        }
        return;
    }
    const int64_t total = (int64_t)span * D;
    for (int64_t i = tid; i < total; i += stride) {
        const int t = (int)(i / D), c = (int)(i % D);
        uint16_t v;
        if (t == 0) v = start[c];
        else if (t == span - 1) v = end[c];
        else {
            const int k = t - 1, row = k / (llm_w + 1), col = k % (llm_w + 1);
            v = col == llm_w ? newline[c] : rows[((int64_t)row * llm_w + col) * D + c];
        }
        out[i] = v;
    }
}

// ============================================================================
// gfx1151 RDNA3.5 BF16 WMMA accelerated Vision kernels (linear_wmma, attention_wmma)
// ============================================================================
// Uses native wave32 v_wmma_f32_16x16x16_bf16 (same layout proven in dense.hip & aux_attn.hip):
//   A: lane l holds row (l & 15), 16 contiguous bf16 along K (lanes 16..31 duplicate 0..15)
//   B: lane l holds col (l & 15), 16 contiguous bf16 along K
//   D: lane l holds col (l & 15), rows 2*i + (l >> 4) for i = 0..7
using tf_ds_v_bf16x16_t = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using tf_ds_v_f32x8_t   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

static __device__ __forceinline__ void tf_ds_v_lds_sync() { tf_ds_lds_sync(); }

static __device__ __forceinline__ void tf_ds_v_lds_wait_wave() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

static __device__ __forceinline__ float tf_ds_v_exp2_hw(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Half-wave (16-lane row) XOR butterfly via RDNA3.5 DPP row_xmask (zero LDS / ds_bpermute / waitcnt).
template <int M> static __device__ __forceinline__ float tf_ds_v_dpp_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, false));
}
static __device__ __forceinline__ float tf_ds_v_dpp_half_max(float v) {
    v = fmaxf(v, tf_ds_v_dpp_xor16<1>(v));
    v = fmaxf(v, tf_ds_v_dpp_xor16<2>(v));
    v = fmaxf(v, tf_ds_v_dpp_xor16<4>(v));
    v = fmaxf(v, tf_ds_v_dpp_xor16<8>(v));
    return v;
}
static __device__ __forceinline__ float tf_ds_v_dpp_half_sum(float v) {
    v = v + tf_ds_v_dpp_xor16<1>(v);
    v = v + tf_ds_v_dpp_xor16<2>(v);
    v = v + tf_ds_v_dpp_xor16<4>(v);
    v = v + tf_ds_v_dpp_xor16<8>(v);
    return v;
}

static __device__ __forceinline__ uint32_t tf_ds_v_dpp_xor1_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x161, 0xF, 0xF, false);
}

static __device__ __forceinline__ uint32_t tf_ds_v_dpp_xor2_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x162, 0xF, 0xF, false);
}

static __device__ __forceinline__ tf_ds_v_bf16x16_t tf_ds_v_frag_swz(const uint16_t* row_base, int ks, int row_swz) {
    const uint4 lo = *reinterpret_cast<const uint4*>(row_base + (((ks * 2) ^ row_swz) << 3));
    const uint4 hi = *reinterpret_cast<const uint4*>(row_base + (((ks * 2 + 1) ^ row_swz) << 3));
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_ds_v_bf16x16_t v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// linear_wmma v2: y [M, O] bf16 = bf16((AddY ? y : 0) + x [M, K] bf16 . w [O, K]^T bf16 (+ bias)), K positive multiple of 32.
// BM=128, BN=128, BK=32, 8 waves (256 threads): 2-stage ping-pong XOR-swizzled LDS (32 KiB, 0 bank conflicts, 1 barrier/tile).
template <bool AddY>
static __device__ __forceinline__ void tf_ds_vision_linear_wmma_impl(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ y, int32_t M, int32_t O, int32_t K) {
    if (M <= 0 || O <= 0 || K <= 0 || (K & 31) != 0) return;

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    const int num_m = (M + 127) >> 7;
    const int num_n = (O + 127) >> 7;
    const int bid = (int)blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 8, tile_m, tile_n)) return;

    const int bm = tile_m * 128;
    const int bn = tile_n * 128;

    __shared__ __attribute__((aligned(16))) uint16_t sX[2][128][32];
    __shared__ __attribute__((aligned(16))) uint16_t sW[2][128][32];

    tf_ds_v_f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int l16_swz = (l16 >> 1) & 3;
    const int k_tiles = K >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int col_u4 = tid & 3;
    const int lc = col_u4 * 8;
    const int lr_swz = (lr >> 1) & 3;
    const int swz_col = (col_u4 ^ lr_swz) << 3;

    int kt0 = k_start;
    const int k0 = kt0 << 5;
    uint4 rx0 = (bm + lr      < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr)      * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 64 < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr + 64) * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw0 = (bn + lr      < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr)      * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw1 = (bn + lr + 64 < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr + 64) * K + k0 + lc) : make_uint4(0, 0, 0, 0);

    // Stage tile 0 into buffer 0.
    *reinterpret_cast<uint4*>(&sX[0][lr][swz_col])      = rx0;
    *reinterpret_cast<uint4*>(&sX[0][lr + 64][swz_col]) = rx1;
    *reinterpret_cast<uint4*>(&sW[0][lr][swz_col])      = rw0;
    *reinterpret_cast<uint4*>(&sW[0][lr + 64][swz_col]) = rw1;
    tf_ds_v_lds_sync();

    for (int step = 0; step < k_tiles; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1) < k_tiles;

        if (has_next) {
            int ktn = kt0 + 1;
            if (ktn >= k_tiles) ktn -= k_tiles;
            kt0 = ktn;
            const int kn = ktn << 5;
            rx0 = (bm + lr      < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr)      * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 64 < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr + 64) * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr)      * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rw1 = (bn + lr + 64 < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr + 64) * K + kn + lc) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            tf_ds_v_bf16x16_t a_frag[4];
            tf_ds_v_bf16x16_t b_frag[2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_frag[mi] = tf_ds_v_frag_swz(&sX[cur][wm * 64 + mi * 16 + l16][0], ks, l16_swz);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_frag[ni] = tf_ds_v_frag_swz(&sW[cur][wn * 32 + ni * 16 + l16][0], ks, l16_swz);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&sX[nxt][lr][swz_col])      = rx0;
            *reinterpret_cast<uint4*>(&sX[nxt][lr + 64][swz_col]) = rx1;
            *reinterpret_cast<uint4*>(&sW[nxt][lr][swz_col])      = rw0;
            *reinterpret_cast<uint4*>(&sW[nxt][lr + 64][swz_col]) = rw1;
            tf_ds_v_lds_sync();
        }
    }

    const int l_hi = lane >> 4;
    const bool pair_ok = ((O & 1) == 0) && ((((uintptr_t)y) & 3u) == 0u);
    const bool even_l16 = (l16 & 1) == 0;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = bn + wn * 32 + ni * 16 + l16;
        const bool col_ok = col < O;
        const float bv = (bias && col_ok) ? tf_ds_v_bf16_float(bias[col]) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * 64 + mi * 16 + i * 2 + l_hi;
                if (pair_ok) {
                    const uint32_t b_me = col_ok ? (uint32_t)tf_ds_v_bf16_round(acc[mi][ni][i] + bv) : 0u;
                    const uint32_t b_nb = tf_ds_v_dpp_xor1_u32(b_me);
                    if (even_l16 && col_ok && row < M) {
                        const int64_t idx = (int64_t)row * O + col;
                        if constexpr (AddY) {
                            const uint32_t y2 = *reinterpret_cast<const uint32_t*>(y + idx);
                            const uint16_t lo = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(y2 & 0xFFFFu)) + tf_ds_v_bf16_float((uint16_t)b_me));
                            const uint16_t hi = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(y2 >> 16u)) + tf_ds_v_bf16_float((uint16_t)b_nb));
                            *reinterpret_cast<uint32_t*>(y + idx) = tf_ds_v_pack2_bf16(lo, hi);
                        } else {
                            *reinterpret_cast<uint32_t*>(y + idx) = b_me | (b_nb << 16u);
                        }
                    }
                } else if (col_ok && row < M) {
                    const int64_t idx = (int64_t)row * O + col;
                    const float sum = acc[mi][ni][i] + bv;
                    if constexpr (AddY) {
                        y[idx] = tf_ds_v_bf16_round(tf_ds_v_bf16_float(y[idx]) + tf_ds_v_bf16_float(tf_ds_v_bf16_round(sum)));
                    } else {
                        y[idx] = tf_ds_v_bf16_round(sum);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_linear_wmma(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias,
                         uint16_t* __restrict__ y, int32_t M, int32_t O, int32_t K) {
    tf_ds_vision_linear_wmma_impl<false>(x, w, bias, y, M, O, K);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_linear_add_wmma(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias,
                             uint16_t* __restrict__ y, int32_t M, int32_t O, int32_t K) {
    tf_ds_vision_linear_wmma_impl<true>(x, w, bias, y, M, O, K);
}

// attention_wmma v3: bidirectional FlashAttention for ViT (HD=64, scale=0.125), 8 waves (256 threads), QT=128, KB=64.
// <=192 VGPRs (amdgpu_waves_per_eu(8, 8), 0 spills, 4 WGs/WGP), conflict-free sVt & sP XOR-swizzled LDS (32 KiB),
// single-buffered global K/V fetch (stays within 192-VGPR ceiling), DPP-packed ds_store_b32 for sP and coalesced 32-bit epilogue.
// Grid: x = (N + 127) / 128, y = heads (16); block = 256.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
tf_ds_vision_attention_wmma(const uint16_t* __restrict__ qkv, uint16_t* __restrict__ attn, int32_t N, int32_t D) {
    if (N <= 0) return;
    constexpr int kQT = 128;
    constexpr int kKB = 64;
    constexpr int kHD = 64;
    constexpr float kScaleLog2E = 0.125f * 1.4426950408889634f;  // (1 / sqrt(64)) * log2(e)

    __shared__ __attribute__((aligned(16))) uint16_t sK[kKB][kHD];
    __shared__ __attribute__((aligned(16))) uint16_t sVt[kHD][kKB];
    __shared__ __attribute__((aligned(16))) uint16_t sP[8][16][kKB];

    const int hh = (int)blockIdx.y;
    const int q0 = (int)blockIdx.x * kQT;
    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int l_hi = lane >> 4;
    const int64_t row3 = 3LL * D;
    const int head_off = hh * kHD;

    // 1. Load this wave's 16 query rows directly into WMMA A-fragments (permanently resident in registers).
    tf_ds_v_bf16x16_t qf[4];
    {
        const int qr = q0 + wave * 16 + l16;
        if (qr < N) {
            const uint16_t* qp = qkv + (int64_t)qr * row3 + head_off;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint4 lo = *reinterpret_cast<const uint4*>(qp + ks * 16);
                const uint4 hi = *reinterpret_cast<const uint4*>(qp + ks * 16 + 8);
                uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                __builtin_memcpy(&qf[ks], w, 32);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                __builtin_memcpy(&qf[ks], z, 32);
            }
        }
    }

    // Running output accumulator O[16][64] (4 WMMA f32x8 tiles) and online softmax state (8 query rows/lane).
    tf_ds_v_f32x8_t o[4];
#pragma unroll
    for (int dj = 0; dj < 4; ++dj) o[dj] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m[8], lsum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -__builtin_inff();
        lsum[i] = 0.0f;
    }

    // Cooperative K/V tile loader: 256 threads load 64x64 bf16 -> 1 thread loads 2 adjacent keys (r0, r0+1) x 8 dims (uint4).
    // 8 consecutive threads read 128B cache line (coalesced); conflict-free sVt swizzle: r_hi ^ ((d >> 3) & 7) ^ (d & 7).
    const int rp = tid >> 3;           // key-pair index: 0..31 -> rows r0 = 2*rp, r1 = 2*rp + 1
    const int r0 = rp << 1;
    const int r1 = r0 + 1;
    const int seg = tid & 7;           // dim segment: 0..7 -> dims seg*8 .. seg*8+7
    const int load_c0 = seg << 3;
    const int r0_swz = r0 & 7;
    const int r1_swz = r1 & 7;
    const int r_hi = wave;             // identical for r0 and r1 since r0 is even and 8 keys/wave
    const int sK_col0 = (seg ^ r0_swz) << 3;
    const int sK_col1 = (seg ^ r1_swz) << 3;

    uint4 nk0, nk1, nv0, nv1;
    auto fetch_kv = [&](int jstart) {
        const int g0 = jstart + r0;
        const int g1 = jstart + r1;
        if (g0 < N) {
            const uint16_t* kp0 = qkv + (int64_t)g0 * row3 + D + head_off + load_c0;
            const uint16_t* vp0 = qkv + (int64_t)g0 * row3 + 2LL * D + head_off + load_c0;
            nk0 = *reinterpret_cast<const uint4*>(kp0);
            nv0 = *reinterpret_cast<const uint4*>(vp0);
        } else {
            nk0 = make_uint4(0, 0, 0, 0);
            nv0 = make_uint4(0, 0, 0, 0);
        }
        if (g1 < N) {
            const uint16_t* kp1 = qkv + (int64_t)g1 * row3 + D + head_off + load_c0;
            const uint16_t* vp1 = qkv + (int64_t)g1 * row3 + 2LL * D + head_off + load_c0;
            nk1 = *reinterpret_cast<const uint4*>(kp1);
            nv1 = *reinterpret_cast<const uint4*>(vp1);
        } else {
            nk1 = make_uint4(0, 0, 0, 0);
            nv1 = make_uint4(0, 0, 0, 0);
        }
    };

    for (int j0 = 0; j0 < N; j0 += kKB) {
        if (j0 > 0) tf_ds_v_lds_sync();  // previous iteration's K/V reads done before overwrite
        fetch_kv(j0);

        // Stage K (swizzled row-major) and V (conflict-free swizzled transposed [d][key], 8x packed ds_store_b32).
        *reinterpret_cast<uint4*>(&sK[r0][sK_col0]) = nk0;
        *reinterpret_cast<uint4*>(&sK[r1][sK_col1]) = nk1;
        {
            const uint32_t w0[4] = {nv0.x, nv0.y, nv0.z, nv0.w};
            const uint32_t w1[4] = {nv1.x, nv1.y, nv1.z, nv1.w};
            const int r_hi_seg = r_hi ^ seg;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int d0 = load_c0 + p * 2;
                const int d1 = d0 + 1;
                const uint32_t pair0 = __builtin_amdgcn_perm(w1[p], w0[p], 0x05040100u);
                const uint32_t pair1 = __builtin_amdgcn_perm(w1[p], w0[p], 0x07060302u);
                *reinterpret_cast<uint32_t*>(&sVt[d0][((r_hi_seg ^ (d0 & 7)) << 3) | r0_swz]) = pair0;
                *reinterpret_cast<uint32_t*>(&sVt[d1][((r_hi_seg ^ (d1 & 7)) << 3) | r0_swz]) = pair1;
            }
        }
        tf_ds_v_lds_sync();

        // 2. Scores: S[16][64] = Q[16][64] . K[64][64]^T via 16 WMMA ops.
        tf_ds_v_f32x8_t s[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) s[kb] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int kr = kb * 16 + l16;
                s[kb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[ks], tf_ds_v_frag_swz(&sK[kr][0], ks, l16 & 7), s[kb]);
            }
        }

        // 3. Online softmax completely inside this wave (DPP row_xmask + v_exp_f32, zero workgroup barrier).
        const bool v0 = (j0 + 0  + l16) < N;
        const bool v1 = (j0 + 16 + l16) < N;
        const bool v2 = (j0 + 32 + l16) < N;
        const bool v3 = (j0 + 48 + l16) < N;
        const int col_lo = l16 & 7;
        const int l16_hi = l16 >> 3;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv0 = v0 ? (s[0][i] * kScaleLog2E) : -__builtin_inff();
            const float sv1 = v1 ? (s[1][i] * kScaleLog2E) : -__builtin_inff();
            const float sv2 = v2 ? (s[2][i] * kScaleLog2E) : -__builtin_inff();
            const float sv3 = v3 ? (s[3][i] * kScaleLog2E) : -__builtin_inff();

            float mb = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
            mb = tf_ds_v_dpp_half_max(mb);
            const float mn = fmaxf(m[i], mb);
            const float al = (j0 == 0 || m[i] == -__builtin_inff()) ? 0.0f : tf_ds_v_exp2_hw(m[i] - mn);
            m[i] = mn;

            const float p0 = v0 ? tf_ds_v_exp2_hw(sv0 - mn) : 0.0f;
            const float p1 = v1 ? tf_ds_v_exp2_hw(sv1 - mn) : 0.0f;
            const float p2 = v2 ? tf_ds_v_exp2_hw(sv2 - mn) : 0.0f;
            const float p3 = v3 ? tf_ds_v_exp2_hw(sv3 - mn) : 0.0f;

            const float g = tf_ds_v_dpp_half_sum((p0 + p1) + (p2 + p3));
            lsum[i] = lsum[i] * al + g;

            // Rescale running output rows in registers.
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) o[dj][i] = o[dj][i] * al;

            // Store bf16(P) into conflict-free swizzled LDS scratch (branchless; r_swz separates l_hi=0/1 bank halves).
            const int r_loc = 2 * i + l_hi;
            const int r_swz = (r_loc & 7) ^ ((r_loc & 1) << 2);
            sP[wave][r_loc][(((0 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_v_bf16_round(p0);
            sP[wave][r_loc][(((2 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_v_bf16_round(p1);
            sP[wave][r_loc][(((4 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_v_bf16_round(p2);
            sP[wave][r_loc][(((6 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_v_bf16_round(p3);
        }
        tf_ds_v_lds_wait_wave();  // intra-wave LDS completion (each wave reads only sP[wave])

        // 4. Output accumulate: O[16][64] += bf16(P[16][64]) . V[64][64] via 16 WMMA ops.
        // Algebraic identity: ((d>>3)&7)^(d&7) == (dj<<1)^((l16>>3)^(l16&7)) -> ks^dj folds dj*2048 into ds_load offset!
        const int l16_sp_swz = (l16 & 7) ^ ((l16 & 1) << 2);
        const int l16_vt_swz = (l16 >> 3) ^ (l16 & 7);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const tf_ds_v_bf16x16_t pf = tf_ds_v_frag_swz(&sP[wave][l16][0], ks, l16_sp_swz);
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                const int d = dj * 16 + l16;
                o[dj] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, tf_ds_v_frag_swz(&sVt[d][0], ks ^ dj, l16_vt_swz), o[dj]);
            }
        }
    }

    // 5. Final normalization and coalesced 32-bit bf16 write-back via DPP xor1 (attn 4B-aligned, D even).
    const bool even_l16 = (l16 & 1) == 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q0 + wave * 16 + 2 * i + l_hi;
        if (qr >= N) continue;
        const float inv_l = 1.0f / lsum[i];
        uint16_t* dst = attn + (int64_t)qr * D + head_off;
#pragma unroll
        for (int dj = 0; dj < 4; ++dj) {
            const uint32_t b_me = (uint32_t)tf_ds_v_bf16_round(o[dj][i] * inv_l);
            const uint32_t b_nb = tf_ds_v_dpp_xor1_u32(b_me);
            if (even_l16) *reinterpret_cast<uint32_t*>(dst + dj * 16 + l16) = b_me | (b_nb << 16u);
        }
    }
}

// ============================================================================
// gfx1151 RDNA3.5 W8A8 INT8 WMMA (RHT-128) + INT8-QK FlashAttention kernels
// ============================================================================
static __device__ __forceinline__ tf_ds_i32x4_t tf_ds_v_frag_i8_swz(const int8_t* row_base, int ks, int row_swz) {
    const uint4 v = *reinterpret_cast<const uint4*>(row_base + ((ks ^ row_swz) << 4));
    tf_ds_i32x4_t f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    f[2] = (int)v.z;
    f[3] = (int)v.w;
    return f;
}

static __device__ __forceinline__ float tf_ds_v_rht_sign(int idx) {
    uint32_t h = (uint32_t)idx * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

static __device__ __forceinline__ void tf_ds_v_rht128(float v[4], int k0, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int base = k0 + lane * 4;
    v[0] *= tf_ds_v_rht_sign(base + 0);
    v[1] *= tf_ds_v_rht_sign(base + 1);
    v[2] *= tf_ds_v_rht_sign(base + 2);
    v[3] *= tf_ds_v_rht_sign(base + 3);
    tf_ds_wht128(v);
    v[0] *= kInvSqrt128;
    v[1] *= kInvSqrt128;
    v[2] *= kInvSqrt128;
    v[3] *= kInvSqrt128;
}

static __device__ __forceinline__ uint32_t tf_ds_v_pack_q8x4(const float v[4], float inv_sc) {
    const int q0 = max(-127, min(127, (int)__builtin_rintf(v[0] * inv_sc)));
    const int q1 = max(-127, min(127, (int)__builtin_rintf(v[1] * inv_sc)));
    const int q2 = max(-127, min(127, (int)__builtin_rintf(v[2] * inv_sc)));
    const int q3 = max(-127, min(127, (int)__builtin_rintf(v[3] * inv_sc)));
    return ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8u) |
           (((uint32_t)(q2 & 0xFF)) << 16u) | (((uint32_t)(q3 & 0xFF)) << 24u);
}

// Quantize BF16 [rows, K] -> RHT-128 INT8 [rows, K] + F32 scale[rows], K positive multiple of 128 (1 block/row).
// 1-pass register-cached path for K <= 4096 (avoids 2nd global read + 2nd RHT-128); 2-pass fallback for K > 4096.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_quant_rht128_row(const uint16_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ scale,
                              int32_t rows, int32_t K) {
    const int row = (int)blockIdx.x;
    if (row >= rows || K <= 0 || (K & 127) != 0) return;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, n_blk = K >> 7;
    const uint16_t* xr = src + (int64_t)row * K;
    int8_t* dr = dst + (int64_t)row * K;
    __shared__ float s_max[8];
    if (n_blk <= 32) {
        float vc[4][4];
        float amax = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = wave + c * 8;
            if (b < n_blk) {
                tf_ds_load_bf16x4(xr + (b << 7) + lane * 4, vc[c]);
                tf_ds_v_rht128(vc[c], b << 7, lane);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vc[c][0]), fabsf(vc[c][1])), fmaxf(fabsf(vc[c][2]), fabsf(vc[c][3]))));
            }
        }
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
        if (lane == 0) s_max[wave] = amax;
        __syncthreads();
        if (tid < 8) {
            float m = s_max[tid];
            m = fmaxf(m, __shfl_xor(m, 4));
            m = fmaxf(m, __shfl_xor(m, 2));
            m = fmaxf(m, __shfl_xor(m, 1));
            s_max[tid] = m;
        }
        __syncthreads();
        const float gmax = fmaxf(s_max[0], 1e-12f);
        if (tid == 0) scale[row] = gmax * (1.0f / 127.0f);
        const float inv_sc = 127.0f / gmax;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = wave + c * 8;
            if (b < n_blk) {
                *reinterpret_cast<uint32_t*>(dr + (b << 7) + lane * 4) = tf_ds_v_pack_q8x4(vc[c], inv_sc);
            }
        }
        return;
    }
    float amax = 0.0f;
    for (int b = wave; b < n_blk; b += 8) {
        float v[4];
        tf_ds_load_bf16x4(xr + (b << 7) + lane * 4, v);
        tf_ds_v_rht128(v, b << 7, lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    if (lane == 0) s_max[wave] = amax;
    __syncthreads();
    if (tid < 8) {
        float m = s_max[tid];
        m = fmaxf(m, __shfl_xor(m, 4));
        m = fmaxf(m, __shfl_xor(m, 2));
        m = fmaxf(m, __shfl_xor(m, 1));
        s_max[tid] = m;
    }
    __syncthreads();
    const float gmax = fmaxf(s_max[0], 1e-12f);
    if (tid == 0) scale[row] = gmax * (1.0f / 127.0f);
    const float inv_sc = 127.0f / gmax;
    for (int b = wave; b < n_blk; b += 8) {
        float v[4];
        tf_ds_load_bf16x4(xr + (b << 7) + lane * 4, v);
        tf_ds_v_rht128(v, b << 7, lane);
        *reinterpret_cast<uint32_t*>(dr + (b << 7) + lane * 4) = tf_ds_v_pack_q8x4(v, inv_sc);
    }
}

// Fast 1-wave/row RHT-128 INT8 quantizer for K=1024 (0 B LDS, 8 rows/block).
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_quant_rht128_1024(const uint16_t* __restrict__ src, int8_t* __restrict__ dst, float* __restrict__ scale,
                               int32_t rows) {
    const int row = (int)(blockIdx.x * 8u + (threadIdx.x >> 5)), lane = (int)(threadIdx.x & 31u);
    if (row >= rows) return;
    const uint16_t* xr = src + (int64_t)row * 1024;
    int8_t* dr = dst + (int64_t)row * 1024;
    float xv[8][4], amax = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        tf_ds_load_bf16x4(xr + b * 128 + lane * 4, xv[b]);
        tf_ds_v_rht128(xv[b], b * 128, lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv[b][0]), fabsf(xv[b][1])), fmaxf(fabsf(xv[b][2]), fabsf(xv[b][3]))));
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    const float gmax = fmaxf(amax, 1e-12f);
    if (lane == 0) scale[row] = gmax * (1.0f / 127.0f);
    const float inv_sc = 127.0f / gmax;
#pragma unroll
    for (int b = 0; b < 8; ++b)
        *reinterpret_cast<uint32_t*>(dr + b * 128 + lane * 4) = tf_ds_v_pack_q8x4(xv[b], inv_sc);
}

// Fused RMSNorm (D=1024) + RHT-128 + per-row INT8 quantization (0 B LDS, 1 wave/row, 8 rows/block).
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_rms_norm_rht128_q8(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                int8_t* __restrict__ out_i8, float* __restrict__ out_sc, int32_t rows, float eps) {
    const int row = (int)(blockIdx.x * 8u + (threadIdx.x >> 5)), lane = (int)(threadIdx.x & 31u);
    if (row >= rows) return;
    const uint16_t* xr = x + (int64_t)row * 1024;
    int8_t* dst = out_i8 + (int64_t)row * 1024;
    float xv[8][4], ss = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        tf_ds_load_bf16x4(xr + b * 128 + lane * 4, xv[b]);
        ss = __builtin_fmaf(xv[b][0], xv[b][0], ss);
        ss = __builtin_fmaf(xv[b][1], xv[b][1], ss);
        ss = __builtin_fmaf(xv[b][2], xv[b][2], ss);
        ss = __builtin_fmaf(xv[b][3], xv[b][3], ss);
    }
    const float r = 1.0f / tf_ds_v_sqrt(tf_ds_v_wave_sum(ss) * (1.0f / 1024.0f) + eps);
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        float wv[4];
        tf_ds_load_bf16x4(w + b * 128 + lane * 4, wv);
        xv[b][0] = wv[0] * (xv[b][0] * r);
        xv[b][1] = wv[1] * (xv[b][1] * r);
        xv[b][2] = wv[2] * (xv[b][2] * r);
        xv[b][3] = wv[3] * (xv[b][3] * r);
        tf_ds_v_rht128(xv[b], b * 128, lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv[b][0]), fabsf(xv[b][1])), fmaxf(fabsf(xv[b][2]), fabsf(xv[b][3]))));
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    const float gmax = fmaxf(amax, 1e-12f);
    if (lane == 0) out_sc[row] = gmax * (1.0f / 127.0f);
    const float inv_sc = 127.0f / gmax;
#pragma unroll
    for (int b = 0; b < 8; ++b)
        *reinterpret_cast<uint32_t*>(dst + b * 128 + lane * 4) = tf_ds_v_pack_q8x4(xv[b], inv_sc);
}

// Fused SiLU(gate)*up + RHT-128 + per-row INT8 quantization for gu [N, 2*I], I positive multiple of 128 <= 3072.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_silu_mul_rht128_q8(const uint16_t* __restrict__ gu, int8_t* __restrict__ mid_i8,
                                float* __restrict__ mid_sc, int32_t N, int32_t I) {
    const int row = (int)blockIdx.x;
    if (row >= N || I <= 0 || (I & 127) != 0 || (I >> 7) > 24) return;
    constexpr float kLog2E = 1.4426950408889634f;
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, n_blk = I >> 7;
    const uint16_t* gp = gu + (int64_t)row * 2 * I;
    int8_t* dst = mid_i8 + (int64_t)row * I;
    float v[3][4], amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int b = wave + c * 8;
        if (b < n_blk) {
            const int k0 = b << 7;
            float gf[4], uf[4];
            tf_ds_load_bf16x4(gp + k0 + lane * 4, gf);
            tf_ds_load_bf16x4(gp + I + k0 + lane * 4, uf);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[c][k] = (gf[k] / (1.0f + tf_ds_v_exp2_hw(-gf[k] * kLog2E))) * uf[k];
            tf_ds_v_rht128(v[c], k0, lane);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[c][0]), fabsf(v[c][1])), fmaxf(fabsf(v[c][2]), fabsf(v[c][3]))));
        }
    }
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    __shared__ float s_max[8];
    if (lane == 0) s_max[wave] = amax;
    __syncthreads();
    if (tid < 8) {
        float m = s_max[tid];
        m = fmaxf(m, __shfl_xor(m, 4));
        m = fmaxf(m, __shfl_xor(m, 2));
        m = fmaxf(m, __shfl_xor(m, 1));
        s_max[tid] = m;
    }
    __syncthreads();
    const float gmax = fmaxf(s_max[0], 1e-12f);
    if (tid == 0) mid_sc[row] = gmax * (1.0f / 127.0f);
    const float inv_sc = 127.0f / gmax;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int b = wave + c * 8;
        if (b < n_blk) {
            const int k0 = b << 7;
            *reinterpret_cast<uint32_t*>(dst + k0 + lane * 4) = tf_ds_v_pack_q8x4(v[c], inv_sc);
        }
    }
}

// W8A8 INT8 WMMA GEMM: BM=128, BN=128, BK=64, 8 waves, 16 KiB swizzled LDS, <=120 VGPR (12 waves/SIMD, 0 spills).
template <bool AddY>
static __device__ __forceinline__ void tf_ds_vision_linear_w8a8_impl(
    const int8_t* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ sx, const float* __restrict__ sw,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ y, int32_t M, int32_t O, int32_t K) {
    if (M <= 0 || O <= 0 || K <= 0 || (K & 63) != 0 || (O & 1) != 0) return;

    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, wm = wave >> 2, wn = wave & 3;
    const int num_m = (M + 127) >> 7, num_n = (O + 127) >> 7, bid = (int)blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 8, tile_m, tile_n)) return;

    const int bm = tile_m * 128, bn = tile_n * 128;
    __shared__ __attribute__((aligned(16))) int8_t sX[128][64];
    __shared__ __attribute__((aligned(16))) int8_t sW[128][64];

    tf_ds_i32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int l16 = lane & 15, l16_swz = (l16 >> 1) & 3;
    const int lr = tid >> 2, col_u4 = tid & 3, lc = col_u4 << 4, swz_col = (col_u4 ^ ((lr >> 1) & 3)) << 4;
    const int k_tiles = K >> 6;
    int kt = (bid * 5) % k_tiles;
    const int k0 = kt << 6;
    uint4 rx0 = (bm + lr      < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr)      * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 64 < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr + 64) * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw0 = (bn + lr      < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr)      * K + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw1 = (bn + lr + 64 < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr + 64) * K + k0 + lc) : make_uint4(0, 0, 0, 0);

    for (int step = 0; step < k_tiles; ++step) {
        if (step > 0) tf_ds_v_lds_sync();
        *reinterpret_cast<uint4*>(&sX[lr     ][swz_col]) = rx0;
        *reinterpret_cast<uint4*>(&sX[lr + 64][swz_col]) = rx1;
        *reinterpret_cast<uint4*>(&sW[lr     ][swz_col]) = rw0;
        *reinterpret_cast<uint4*>(&sW[lr + 64][swz_col]) = rw1;
        tf_ds_v_lds_sync();

        if (step + 1 < k_tiles) {
            if (++kt >= k_tiles) kt -= k_tiles;
            const int kn = kt << 6;
            rx0 = (bm + lr      < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr)      * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 64 < M) ? *reinterpret_cast<const uint4*>(x + (int64_t)(bm + lr + 64) * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr)      * K + kn + lc) : make_uint4(0, 0, 0, 0);
            rw1 = (bn + lr + 64 < O) ? *reinterpret_cast<const uint4*>(w + (int64_t)(bn + lr + 64) * K + kn + lc) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            tf_ds_i32x4_t b0 = tf_ds_v_frag_i8_swz(&sW[wn * 32 + 0  + l16][0], ks, l16_swz);
            tf_ds_i32x4_t b1 = tf_ds_v_frag_i8_swz(&sW[wn * 32 + 16 + l16][0], ks, l16_swz);
            tf_ds_i32x4_t a0 = tf_ds_v_frag_i8_swz(&sX[wm * 64 + 0  + l16][0], ks, l16_swz);
            tf_ds_i32x4_t a1 = tf_ds_v_frag_i8_swz(&sX[wm * 64 + 16 + l16][0], ks, l16_swz);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = tf_ds_wmma_i8(a0, b0, acc[0][0]);
            acc[0][1] = tf_ds_wmma_i8(a0, b1, acc[0][1]);
            acc[1][0] = tf_ds_wmma_i8(a1, b0, acc[1][0]);
            acc[1][1] = tf_ds_wmma_i8(a1, b1, acc[1][1]);
            a0 = tf_ds_v_frag_i8_swz(&sX[wm * 64 + 32 + l16][0], ks, l16_swz);
            a1 = tf_ds_v_frag_i8_swz(&sX[wm * 64 + 48 + l16][0], ks, l16_swz);
            __builtin_amdgcn_sched_barrier(0);
            acc[2][0] = tf_ds_wmma_i8(a0, b0, acc[2][0]);
            acc[2][1] = tf_ds_wmma_i8(a0, b1, acc[2][1]);
            acc[3][0] = tf_ds_wmma_i8(a1, b0, acc[3][0]);
            acc[3][1] = tf_ds_wmma_i8(a1, b1, acc[3][1]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    const int l_hi = lane >> 4;
    const bool even_l16 = (l16 & 1) == 0;
    const int col0 = bn + wn * 32 + l16;
    const int col1 = col0 + 16;
    const bool col0_ok = col0 < O;
    const bool col1_ok = col1 < O;
    const float sw0 = col0_ok ? sw[col0] : 0.0f;
    const float sw1 = col1_ok ? sw[col1] : 0.0f;
    const float bv0 = (bias && col0_ok) ? tf_ds_v_bf16_float(bias[col0]) : 0.0f;
    const float bv1 = (bias && col1_ok) ? tf_ds_v_bf16_float(bias[col1]) : 0.0f;
    const int cols[2] = {col0, col1};
    const bool cols_ok[2] = {col0_ok, col1_ok};
    const float sw_v[2] = {sw0, sw1};
    const float bv[2] = {bv0, bv1};
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = bm + wm * 64 + mi * 16 + i * 2 + l_hi;
            const bool row_ok = row < M;
            const float sx_v = row_ok ? sx[row] : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t b_me = cols_ok[ni] ? (uint32_t)tf_ds_v_bf16_round((float)acc[mi][ni][i] * (sx_v * sw_v[ni]) + bv[ni]) : 0u;
                const uint32_t b_nb = tf_ds_v_dpp_xor1_u32(b_me);
                if (even_l16 && cols_ok[ni] && row_ok) {
                    const int64_t idx = (int64_t)row * O + cols[ni];
                    if constexpr (AddY) {
                        const uint32_t y2 = *reinterpret_cast<const uint32_t*>(y + idx);
                        const uint16_t lo = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(y2 & 0xFFFFu)) + tf_ds_v_bf16_float((uint16_t)b_me));
                        const uint16_t hi = tf_ds_v_bf16_round(tf_ds_v_bf16_float((uint16_t)(y2 >> 16u)) + tf_ds_v_bf16_float((uint16_t)b_nb));
                        *reinterpret_cast<uint32_t*>(y + idx) = tf_ds_v_pack2_bf16(lo, hi);
                    } else {
                        *reinterpret_cast<uint32_t*>(y + idx) = b_me | (b_nb << 16u);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
tf_ds_vision_linear_w8a8(const int8_t* __restrict__ x, const int8_t* __restrict__ w,
                         const float* __restrict__ sx, const float* __restrict__ sw,
                         const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
                         int32_t M, int32_t O, int32_t K) {
    tf_ds_vision_linear_w8a8_impl<false>(x, w, sx, sw, bias, y, M, O, K);
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 16)))
tf_ds_vision_linear_add_w8a8(const int8_t* __restrict__ x, const int8_t* __restrict__ w,
                             const float* __restrict__ sx, const float* __restrict__ sw,
                             const uint16_t* __restrict__ bias, uint16_t* __restrict__ y,
                             int32_t M, int32_t O, int32_t K) {
    tf_ds_vision_linear_w8a8_impl<true>(x, w, sx, sw, bias, y, M, O, K);
}

// Fused 2D RoPE + per-(token, head) INT8 quantization of Q and K (1 wave per head, 0 B LDS, V untouched in qkv).
extern "C" __global__ void __launch_bounds__(256)
tf_ds_vision_rope_q8(const uint16_t* __restrict__ qkv, const float* __restrict__ cosv, const float* __restrict__ sinv,
                     int8_t* __restrict__ q_i8, int8_t* __restrict__ k_i8, float* __restrict__ sq, float* __restrict__ sk,
                     int32_t N, int32_t D) {
    const int widx = (int)(blockIdx.x * 8u + (threadIdx.x >> 5)), j = (int)(threadIdx.x & 31u);
    if (widx >= N * 32) return;
    const int hh = widx & 15, part = (widx >> 4) & 1, n = widx >> 5;
    const uint16_t* src = qkv + (int64_t)n * 3 * D + (int64_t)part * D + hh * 64;
    const float x1 = tf_ds_v_bf16_float(src[j]), x2 = tf_ds_v_bf16_float(src[j + 32]);
    const float c = cosv[(int64_t)n * 32 + j], s = sinv[(int64_t)n * 32 + j];
    const float y1 = x1 * c - x2 * s, y2 = x2 * c + x1 * s;
    float amax = fmaxf(fabsf(y1), fabsf(y2));
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d));
    const float gmax = fmaxf(amax, 1e-12f), inv_sc = 127.0f / gmax;
    if (j == 0) (part == 0 ? sq : sk)[(int64_t)n * 16 + hh] = gmax * (1.0f / 127.0f);
    auto pack4 = [&](float val) -> uint32_t {
        const uint32_t q = (uint32_t)(max(-127, min(127, (int)__builtin_rintf(val * inv_sc))) & 0xFF);
        const uint32_t p16 = q | (tf_ds_v_dpp_xor1_u32(q) << 8u);
        return p16 | (tf_ds_v_dpp_xor2_u32(p16) << 16u);
    };
    const uint32_t w1 = pack4(y1), w2 = pack4(y2);
    if ((j & 3) == 0) {
        int8_t* dst = (part == 0 ? q_i8 : k_i8) + (int64_t)n * D + hh * 64;
        *reinterpret_cast<uint32_t*>(dst + j) = w1;
        *reinterpret_cast<uint32_t*>(dst + j + 32) = w2;
    }
}

// INT8-QK + BF16-PV FlashAttention (HD=64, scale=0.125): 8 waves, QT=128, KB=64, <=192 VGPR, 0 spills, overlapped K/V fetch.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
tf_ds_vision_attention_i8qk(const int8_t* __restrict__ q_i8, const int8_t* __restrict__ k_i8,
                            const uint16_t* __restrict__ qkv_bf16, const float* __restrict__ sq,
                            const float* __restrict__ sk, uint16_t* __restrict__ attn, int32_t N, int32_t D) {
    if (N <= 0) return;
    constexpr int kQT = 128, kKB = 64, kHD = 64;
    constexpr float kScaleLog2E = 0.125f * 1.4426950408889634f;
    __shared__ __attribute__((aligned(16))) int8_t   sK[kKB][kHD];
    __shared__ __attribute__((aligned(16))) uint16_t sVt[kHD][kKB];
    __shared__ __attribute__((aligned(16))) uint16_t sP[8][16][kKB];
    __shared__ float sSK[kKB];
    __shared__ float sSQ[kQT];

    const int hh = (int)blockIdx.y, q0 = (int)blockIdx.x * kQT, tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31, l16 = lane & 15, l_hi = lane >> 4;
    const int64_t row3 = 3LL * D;
    const int head_off = hh * kHD;

    if (tid < kQT) {
        const int qr = q0 + tid;
        sSQ[tid] = (qr < N) ? (sq[(int64_t)qr * 16 + hh] * kScaleLog2E) : 0.0f;
    }

    tf_ds_i32x4_t qf[4];
    {
        const int qr = q0 + wave * 16 + l16;
        if (qr < N) {
            const int8_t* qp = q_i8 + (int64_t)qr * D + head_off;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint4 v = *reinterpret_cast<const uint4*>(qp + ks * 16);
                qf[ks][0] = (int)v.x;
                qf[ks][1] = (int)v.y;
                qf[ks][2] = (int)v.z;
                qf[ks][3] = (int)v.w;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) qf[ks] = {0, 0, 0, 0};
        }
    }

    tf_ds_v_f32x8_t o[4];
#pragma unroll
    for (int dj = 0; dj < 4; ++dj) o[dj] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m[8], lsum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -__builtin_inff();
        lsum[i] = 0.0f;
    }

    const int kr = tid >> 2, kc4 = tid & 3, sK_swz = (kc4 ^ ((kr >> 1) & 3)) << 4;
    const int rp = tid >> 3, r0 = rp << 1, r1 = r0 + 1, seg = tid & 7, load_c0 = seg << 3;
    const int r0_swz = r0 & 7, r_hi_seg = wave ^ seg, l16_swz = (l16 >> 1) & 3;
    const int col_lo = l16 & 7, l16_hi = l16 >> 3;
    const bool even_l16 = (l16 & 1) == 0;
    const int l16_sp_swz = (l16 & 7) ^ ((l16 & 1) << 2), l16_vt_swz = (l16 >> 3) ^ (l16 & 7);

    uint4 nk, nv0, nv1;
    float nsk = 0.0f;
    auto fetch = [&](int jstart) {
        const int gk = jstart + kr;
        nk = (gk < N) ? *reinterpret_cast<const uint4*>(k_i8 + (int64_t)gk * D + head_off + (kc4 << 4)) : make_uint4(0, 0, 0, 0);
        if (tid < kKB) {
            const int gk_s = jstart + tid;
            nsk = (gk_s < N) ? sk[(int64_t)gk_s * 16 + hh] : 0.0f;
        }
        const int g0 = jstart + r0, g1 = jstart + r1;
        nv0 = (g0 < N) ? *reinterpret_cast<const uint4*>(qkv_bf16 + (int64_t)g0 * row3 + 2LL * D + head_off + load_c0) : make_uint4(0, 0, 0, 0);
        nv1 = (g1 < N) ? *reinterpret_cast<const uint4*>(qkv_bf16 + (int64_t)g1 * row3 + 2LL * D + head_off + load_c0) : make_uint4(0, 0, 0, 0);
    };
    fetch(0);

    for (int j0 = 0; j0 < N; j0 += kKB) {
        if (j0 > 0) tf_ds_v_lds_sync();
        *reinterpret_cast<uint4*>(&sK[kr][sK_swz]) = nk;
        if (tid < kKB) sSK[tid] = nsk;
        {
            const uint32_t w0[4] = {nv0.x, nv0.y, nv0.z, nv0.w};
            const uint32_t w1[4] = {nv1.x, nv1.y, nv1.z, nv1.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int d0 = load_c0 + p * 2, d1 = d0 + 1;
                *reinterpret_cast<uint32_t*>(&sVt[d0][((r_hi_seg ^ (d0 & 7)) << 3) | r0_swz]) = __builtin_amdgcn_perm(w1[p], w0[p], 0x05040100u);
                *reinterpret_cast<uint32_t*>(&sVt[d1][((r_hi_seg ^ (d1 & 7)) << 3) | r0_swz]) = __builtin_amdgcn_perm(w1[p], w0[p], 0x07060302u);
            }
        }
        tf_ds_v_lds_sync();

        tf_ds_i32x8_t s[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) s[kb] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int kb = 0; kb < 4; ++kb)
                s[kb] = tf_ds_wmma_i8(qf[ks], tf_ds_v_frag_i8_swz(&sK[kb * 16 + l16][0], ks, l16_swz), s[kb]);

        const float sk0 = sSK[0 + l16], sk1 = sSK[16 + l16], sk2 = sSK[32 + l16], sk3 = sSK[48 + l16];
        const bool v0 = (j0 + l16) < N, v1 = (j0 + 16 + l16) < N, v2 = (j0 + 32 + l16) < N, v3 = (j0 + 48 + l16) < N;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sqi = sSQ[wave * 16 + 2 * i + l_hi];
            const float sv0 = v0 ? ((float)s[0][i] * (sqi * sk0)) : -__builtin_inff();
            const float sv1 = v1 ? ((float)s[1][i] * (sqi * sk1)) : -__builtin_inff();
            const float sv2 = v2 ? ((float)s[2][i] * (sqi * sk2)) : -__builtin_inff();
            const float sv3 = v3 ? ((float)s[3][i] * (sqi * sk3)) : -__builtin_inff();
            const float mb = tf_ds_v_dpp_half_max(fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3)));
            const float mn = fmaxf(m[i], mb);
            const float al = (j0 == 0 || m[i] == -__builtin_inff()) ? 0.0f : tf_ds_v_exp2_hw(m[i] - mn);
            m[i] = mn;
            const float p0 = v0 ? tf_ds_v_exp2_hw(sv0 - mn) : 0.0f;
            const float p1 = v1 ? tf_ds_v_exp2_hw(sv1 - mn) : 0.0f;
            const float p2 = v2 ? tf_ds_v_exp2_hw(sv2 - mn) : 0.0f;
            const float p3 = v3 ? tf_ds_v_exp2_hw(sv3 - mn) : 0.0f;
            lsum[i] = lsum[i] * al + tf_ds_v_dpp_half_sum((p0 + p1) + (p2 + p3));
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) o[dj][i] = o[dj][i] * al;
            const int r_loc = 2 * i + l_hi, r_swz = (r_loc & 7) ^ ((r_loc & 1) << 2);
            sP[wave][r_loc][(((0 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_bf16_rne_finite_u16(p0);
            sP[wave][r_loc][(((2 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_bf16_rne_finite_u16(p1);
            sP[wave][r_loc][(((4 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_bf16_rne_finite_u16(p2);
            sP[wave][r_loc][(((6 + l16_hi) ^ r_swz) << 3) | col_lo] = tf_ds_bf16_rne_finite_u16(p3);
        }
        if (j0 + kKB < N) fetch(j0 + kKB);
        tf_ds_v_lds_wait_wave();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const tf_ds_v_bf16x16_t pf = tf_ds_v_frag_swz(&sP[wave][l16][0], ks, l16_sp_swz);
#pragma unroll
            for (int dj = 0; dj < 4; ++dj)
                o[dj] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, tf_ds_v_frag_swz(&sVt[dj * 16 + l16][0], ks ^ dj, l16_vt_swz), o[dj]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q0 + wave * 16 + 2 * i + l_hi;
        if (qr >= N) continue;
        const float inv_l = 1.0f / lsum[i];
        uint16_t* dst = attn + (int64_t)qr * D + head_off;
#pragma unroll
        for (int dj = 0; dj < 4; ++dj) {
            const uint32_t b_me = (uint32_t)tf_ds_v_bf16_round(o[dj][i] * inv_l);
            const uint32_t b_nb = tf_ds_v_dpp_xor1_u32(b_me);
            if (even_l16) *reinterpret_cast<uint32_t*>(dst + dj * 16 + l16) = b_me | (b_nb << 16u);
        }
    }
}
