/* Dense BF16 projections for the dsv41 family on HIP (registered in registry.json as group "dense";
 * dense.zig launches them, hip_load.zig binds them).
 *
 * Decode / verify GEMV (100% row-invariant: every row sums the exact same K tiles in the exact same order regardless of
 * batch size):
 *   - tf_ds_dense_gemv / tf_ds_dense_gemv_bf16: WCols=1 (8 cols/block, 256 threads, <=43 VGPRs, 0 spills), K-staggered
 *     packed-uint4 main loop + uint2 128-element tail.
 *
 * Prefill GEMM (BF16 in, FP32 compute & out, optional accumulate):
 *   - tf_ds_dense_gemm_wmma_128_f32 (BM=128, BN=128, BK=32, 256 threads, 0 spills)
 *   - tf_ds_dense_gemm_wmma_64_f32  (BM=64,  BN=64,  BK=32, 128 threads, 0 spills)
 *   Native gfx1151 WMMA_F32_16x16x16_BF16 with 8-row L2/MALL tile swizzle, K-staggered start, and register prefetch,
 *   replacing rocBLAS's scalar BSS fallback (4x-7x faster on gfx1151).
 *
 * tf_ds_dense_swiglu: kept exact for prefill shared experts. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

#define TF_DS_DENSE_WAVES 8
#define TF_DS_DENSE_PASS 20

static __device__ inline float tf_ds_dot_u4_bf16(uint4 wv, uint4 xv, float a) {
    a = fmaf(__uint_as_float(wv.x << 16),         __uint_as_float(xv.x << 16),         a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.y << 16),         __uint_as_float(xv.y << 16),         a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.z << 16),         __uint_as_float(xv.z << 16),         a);
    a = fmaf(__uint_as_float(wv.z & 0xffff0000u), __uint_as_float(xv.z & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.w << 16),         __uint_as_float(xv.w << 16),         a);
    a = fmaf(__uint_as_float(wv.w & 0xffff0000u), __uint_as_float(xv.w & 0xffff0000u), a);
    return a;
}

static __device__ inline float tf_ds_dot_u2_bf16(uint2 wv, uint2 xv, float a) {
    a = fmaf(__uint_as_float(wv.x << 16),         __uint_as_float(xv.x << 16),         a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.y << 16),         __uint_as_float(xv.y << 16),         a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), a);
    return a;
}

template <int Pass, bool OutBf16>
static __device__ __forceinline__ void tf_ds_dense_gemv_pass(
    const uint16_t* __restrict__ wc, const uint16_t* __restrict__ x, void* __restrict__ y,
    int k, int col, int64_t ldx, int64_t ldy, int accumulate,
    int ntiles, int t0, int k256, int r0, int rr, int lane) {
    float acc[Pass];
#pragma unroll
    for (int r = 0; r < Pass; ++r) acc[r] = 0.0f;

    for (int step = 0; step < ntiles; ++step) {
        int ti = t0 + step;
        if (ti >= ntiles) ti -= ntiles;
        const int t = ti << 8;
        const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 8);
#pragma unroll
        for (int r = 0; r < Pass; ++r) {
            if (r < rr) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + t + lane * 8);
                acc[r] = tf_ds_dot_u4_bf16(wv, xv, acc[r]);
            }
        }
    }
    if (k256 < k) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wc + k256 + lane * 4);
#pragma unroll
        for (int r = 0; r < Pass; ++r) {
            if (r < rr) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + r) * ldx + k256 + lane * 4);
                acc[r] = tf_ds_dot_u2_bf16(wv, xv, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (r < rr) {
            const float v = tf_ds_wave_sum(acc[r]);
            if (lane == 0) {
                if constexpr (OutBf16) {
                    reinterpret_cast<__hip_bfloat16*>(y)[int64_t(r0 + r) * ldy + col] = __float2bfloat16(v);
                } else {
                    float* out = reinterpret_cast<float*>(y) + int64_t(r0 + r) * ldy + col;
                    *out = accumulate ? (*out + v) : v;
                }
            }
        }
    }
}

template <bool OutBf16>
static __device__ void tf_ds_dense_gemv_body(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
                                             void* __restrict__ y, int32_t k, int32_t n, int32_t rows,
                                             int64_t ldx, int64_t ldy, int32_t accumulate) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col = blockIdx.x * TF_DS_DENSE_WAVES + wave;
    if (col >= n) return;
    const uint16_t* wc = w + int64_t(col) * k;

    const int ntiles = k >> 8;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int k256 = ntiles << 8;

    if (rows == 1) {
        tf_ds_dense_gemv_pass<1, OutBf16>(wc, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k256, 0, 1, lane);
    } else if (rows <= 4) {
        tf_ds_dense_gemv_pass<4, OutBf16>(wc, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k256, 0, rows, lane);
    } else if (rows <= 8) {
        tf_ds_dense_gemv_pass<8, OutBf16>(wc, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k256, 0, rows, lane);
    } else {
        for (int r0 = 0; r0 < rows; r0 += TF_DS_DENSE_PASS) {
            const int rr = min(TF_DS_DENSE_PASS, rows - r0);
            tf_ds_dense_gemv_pass<TF_DS_DENSE_PASS, OutBf16>(wc, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k256, r0, rr, lane);
        }
    }
}

// y [rows, n] fp32 (rows ldy apart) = (y +) x [rows, k] bf16 (rows ldx apart) . w^T, w bf16 [n, k].
// WCols=1 (8 output cols/block, grid (n + 7) / 8). k a multiple of 128; w and x's rows 16-byte aligned.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv(const uint16_t* w, const uint16_t* x, float* y, int32_t k,
                                                                   int32_t n, int32_t rows, int64_t ldx, int64_t ldy,
                                                                   int32_t accumulate) {
    tf_ds_dense_gemv_body<false>(w, x, y, k, n, rows, ldx, ldy, accumulate);
}

// y [rows, n] bf16 (rows ldy apart) = x [rows, k] bf16 (rows ldx apart) . w^T, w bf16 [n, k]. WCols=1 (8 cols/block).
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv_bf16(const uint16_t* w, const uint16_t* x,
                                                                        __hip_bfloat16* y, int32_t k, int32_t n,
                                                                        int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_dense_gemv_body<true>(w, x, y, k, n, rows, ldx, ldy, 0);
}

// Native gfx1151 WMMA BF16->FP32/BF16 prefill GEMM: y [m, n] (+)= x [m, k] bf16 . w [n, k]^T bf16.
// Double-buffered XOR-swizzled LDS (32 KiB for 128x128, 16 KiB for 64x64 -> 1 tf_ds_lds_sync()/K-tile, 0 bank conflicts).
// k must be a positive multiple of 32; w and x's rows 16-byte aligned (ldx multiple of 8).
using tf_ds_bf16x16_t = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using tf_ds_f32x8_t   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

template <int BM, int BN, int WavesM, int WavesN, bool OutBf16>
static __device__ __forceinline__ void tf_ds_dense_gemm_wmma_body(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, void* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    constexpr int HalfM = BM / 2;
    constexpr int HalfN = BN / 2;
    constexpr int WaveM = BM / WavesM;
    constexpr int WaveN = BN / WavesN;
    constexpr int WM = WaveM / 16;
    constexpr int WN = WaveN / 16;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave / WavesN;
    const int wn = wave % WavesN;

    const int num_m = (m + BM - 1) / BM;
    const int num_n = (n + BN - 1) / BN;
    const int bid = blockIdx.x;
    int tile_m, tile_n;
    if (!tf_ds_tile_swizzle(bid, num_m, num_n, 8, tile_m, tile_n)) return;

    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    __shared__ __attribute__((aligned(16))) uint16_t sX[2][BM][32];
    __shared__ __attribute__((aligned(16))) uint16_t sW[2][BN][32];

    tf_ds_f32x8_t acc[WM][WN];
#pragma unroll
    for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int c4 = tid & 3;
    const int lc = c4 * 8;
    const int sw_lr0 = c4 ^ ((lr >> 1) & 3);
    const int sw_lr1m = c4 ^ (((lr + HalfM) >> 1) & 3);
    const int sw_lr1n = c4 ^ (((lr + HalfN) >> 1) & 3);

    auto fetch_tile = [&](int kt, uint4& rx0, uint4& rx1, uint4& rw0, uint4& rw1) {
        const int kk = kt << 5;
        rx0 = (bm + lr         < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)         * ldx + kk + lc) : make_uint4(0, 0, 0, 0);
        rx1 = (bm + lr + HalfM < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + HalfM) * ldx + kk + lc) : make_uint4(0, 0, 0, 0);
        rw0 = (bn + lr         < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr)         * k   + kk + lc) : make_uint4(0, 0, 0, 0);
        rw1 = (bn + lr + HalfN < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr + HalfN) * k   + kk + lc) : make_uint4(0, 0, 0, 0);
    };
    auto store_tile = [&](int buf, uint4 rx0, uint4 rx1, uint4 rw0, uint4 rw1) {
        reinterpret_cast<uint4*>(&sX[buf][lr][0])[sw_lr0]         = rx0;
        reinterpret_cast<uint4*>(&sX[buf][lr + HalfM][0])[sw_lr1m] = rx1;
        reinterpret_cast<uint4*>(&sW[buf][lr][0])[sw_lr0]         = rw0;
        reinterpret_cast<uint4*>(&sW[buf][lr + HalfN][0])[sw_lr1n] = rw1;
    };

    int kt = k_start;
    uint4 rx0, rx1, rw0, rw1;
    fetch_tile(kt, rx0, rx1, rw0, rw1);
    store_tile(0, rx0, rx1, rw0, rw1);
    if (1 < k_tiles) {
        kt += 1;
        if (kt >= k_tiles) kt -= k_tiles;
        fetch_tile(kt, rx0, rx1, rw0, rw1);
    }
    tf_ds_lds_sync();

    for (int step = 0; step < k_tiles; ++step) {
        const int buf = step & 1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            tf_ds_bf16x16_t a_frag[WM];
            tf_ds_bf16x16_t b_frag[WN];
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                const int rr = wm * WaveM + mi * 16 + l16;
                const int sw = (rr >> 1) & 3;
                const uint4* sp = reinterpret_cast<const uint4*>(&sX[buf][rr][0]);
                const uint4 lo = sp[(2 * ks) ^ sw];
                const uint4 hi = sp[(2 * ks + 1) ^ sw];
                uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                __builtin_memcpy(&a_frag[mi], words, 32);
            }
#pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const int rr = wn * WaveN + ni * 16 + l16;
                const int sw = (rr >> 1) & 3;
                const uint4* sp = reinterpret_cast<const uint4*>(&sW[buf][rr][0]);
                const uint4 lo = sp[(2 * ks) ^ sw];
                const uint4 hi = sp[(2 * ks + 1) ^ sw];
                uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                __builtin_memcpy(&b_frag[ni], words, 32);
            }
#pragma unroll
            for (int mi = 0; mi < WM; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }

        if (step + 1 < k_tiles) {
            store_tile(buf ^ 1, rx0, rx1, rw0, rw1);
            if (step + 2 < k_tiles) {
                kt += 1;
                if (kt >= k_tiles) kt -= k_tiles;
                fetch_tile(kt, rx0, rx1, rw0, rw1);
            }
            tf_ds_lds_sync();
        }
    }

    const int l_hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            const int col = bn + wn * WaveN + ni * 16 + l16;
            if (col >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * WaveM + mi * 16 + i * 2 + l_hi;
                if (row < m) {
                    if constexpr (OutBf16) {
                        reinterpret_cast<uint16_t*>(y)[int64_t(row) * ldy + col] = tf_ds_bf16_rne_u16(acc[mi][ni][i]);
                    } else {
                        float* dst = reinterpret_cast<float*>(y) + int64_t(row) * ldy + col;
                        *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

// BM=128, BN=128, BK=32, 8 waves (256 threads): 2x4 wave grid, each wave 64x32 (4x2 WMMA).
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemm_wmma_128_f32(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_dense_gemm_wmma_body<128, 128, 2, 4, false>(w, x, y, m, n, k, ldx, ldy, accumulate);
}

// BM=64, BN=64, BK=32, 4 waves (128 threads): 2x2 wave grid, each wave 32x32 (2x2 WMMA).
extern "C" __global__ void __launch_bounds__(128) tf_ds_dense_gemm_wmma_64_f32(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_dense_gemm_wmma_body<64, 64, 2, 2, false>(w, x, y, m, n, k, ldx, ldy, accumulate);
}

// Wave 4C: BF16-output native WMMA prefill GEMMs (replaces all remaining hipBLAS GemmEx calls in comp_wkv / idx_wk).
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemm_wmma_128_bf16(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, __hip_bfloat16* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_dense_gemm_wmma_body<128, 128, 2, 4, true>(w, x, y, m, n, k, ldx, ldy, 0);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_dense_gemm_wmma_64_bf16(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, __hip_bfloat16* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_dense_gemm_wmma_body<64, 64, 2, 2, true>(w, x, y, m, n, k, ldx, ldy, 0);
}

// h [rows, width] bf16 (rows ldh apart) = silu(min(g, limit)) * clamp(u, -limit, limit) of g, u fp32 [rows, width]
// (rows ld apart); limit <= 0: no clamps.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_swiglu(const float* g, const float* u, int64_t ld, __hip_bfloat16* h,
                                                                     int64_t ldh, int32_t rows, int32_t width, float limit) {
    const int64_t total = int64_t(rows) * width;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t r = i / width, j = i % width;
        h[r * ldh + j] = __float2bfloat16(tf_ds_act_swiglu_clamp(g[r * ld + j], u[r * ld + j], limit));
    }
}
