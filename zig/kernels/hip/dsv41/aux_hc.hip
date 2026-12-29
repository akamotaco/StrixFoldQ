/* w-tri: the mHC posted streams and mixes of a prompt chunk for gfx1151, replacing the Triton _hc_mix_pf (kernels.py
 * at 222a9c0b) on the prompt path. ADAPTER.md section 6: group "aux", one by-value struct (tf_ds_aux_hc_mix_args,
 * abi.h), registered in registry.json.
 *
 * What it computes, for each row r < rows (4 streams of D = 5120 columns; 40 mix blocks of 512 columns, block
 * b = 10 s + c holding columns 512 c .. + 512 of stream s):
 *   flags bit 0 (posted): y = bf16(sum_q g[q, r] in q order, fp32); the new streams xo[r, s] = bf16(fma(post[r, s], y,
 *   fma(comb[r, 3, s], x3, fma(comb[r, 2, s], x2, fma(comb[r, 0, s], x0, comb[r, 1, s] x1))))) (_hc_post's
 *   contraction), and the mixes below of xo; without it the mixes of x itself (xo, g, post, comb unused).
 *   part[r, b, m] = sum over the block's columns k in order of fma(xs[r, k], fn[m, 5120 s + k], .) for m < 24;
 *   part[r, b, 24] = the same of fma(xs, xs, .) (slots 25..31 untouched).
 * Work: a workgroup 32 rows x one 512-column chunk c of all four streams (each row's x, g read once), in steps of 8
 * rows x the whole chunk, so a row's 1 KB of a stream is read in one piece (128-column steps of 32 rows read 256-byte
 * pieces and ran at ~60% of a streaming kernel's bandwidth): every thread computes part of the step's streams into LDS
 * (and xo); then thread (s, row, group g) accumulates stream s's mixes 3 g .. 3 g + 2 (and the sum of squares) of the
 * step's row over the chunk's columns in order, in eight 64-column halves whose weights are staged in LDS as
 * wl[s][col][m] (loaded into registers two halves ahead). The next step's inputs load one item at each even half, after
 * the weights of two halves on, so a half's weights never wait on them (loads complete in order). Workgroups run
 * chunk-major (the ten chunks of a row group side by side, for DRAM locality); x, g and xo are streamed
 * non-temporally. A row's results depend on its own inputs only (row invariance), and each sum adds its terms in the
 * same column order as the 128-column version (the same bits).
 * Measured (p-pre2, gfx1151 warmed to ~2.1 GHz, world 2): 1,024 rows 0.66 ms (0.91 for the 128-column version; a
 * streaming kernel moving the same 126 MB takes 0.55 ms), 640 rows 0.43 (0.63), 128 rows 0.10 (0.21). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));
typedef float tf_f32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = 5120, HC = 4, WIDE = HC * D, NC = 10, KB = 512, NB = HC * NC, RB = 32;
constexpr int RS = 8, NSTEP = RB / RS, PITCH = KB + 8; // HC_ROWSTEP: a step is 8 rows x the whole 512-column chunk
constexpr int NQ = KB / 4;                             // column quads of a row
constexpr int NI = RS * NQ / 256;                      // a thread's (row, quad) items of a step
constexpr int WP = 25;                                 // a column's 24 weights in wl, padded (bank spread of the stores)

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { tf_ds_lds_sync(); }

// fp32 -> bf16 bits, round to nearest even; NaN stays NaN
__device__ inline uint32_t bf16_rne(float f) { return tf_ds_bf16_rne(f); }

__device__ inline float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ inline float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// One (row, column quad) item of a step: the 4 streams' x and the ranks' partial sums of y
struct Item {
    tf_u32x2 x[HC];
    tf_f32x4 g0, g1;
};
}  // namespace

/* Pack D2: mHC prefill mix + fused pre-collapsed c_out (bf16 [rows, 5120]), 0-bit exact. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_mix_pf_c_d5120(tf_ds_aux_hc_mix_c_args a) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[HC][RS][PITCH];   // a step's streams, bf16 (33 KB)
    __shared__ float pc[RB][24];                                         // comb [j][s], post [s], pre_in [s]
    __shared__ float wl[HC][64][WP];                                     // a 64-column half's weights [s][col][m] (25 KB)

    const int tid = threadIdx.x;
    const int r0 = (blockIdx.x / NC) * RB, c = blockIdx.x % NC, rows = a.rows;
    const bool posted = a.flags & 1;
    const int nsteps = min(NSTEP, (rows - r0 + RS - 1) / RS);   // (uniform: the steps with rows)

    for (int i = tid; i < RB * 24; i += 256) {
        const int rl = i / 24, e = i % 24, row = r0 + rl;
        float v = 0.f;
        if (row < rows) {
            if (e < 16) v = posted ? gp<const float>(a.comb)[(int64_t)row * 16 + e] : 0.f;
            else if (e < 20) v = posted ? gp<const float>(a.post)[(int64_t)row * 4 + e - 16] : 0.f;
            else v = gp<const float>(a.pre_in)[(int64_t)row * 4 + e - 20];
        }
        pc[rl][e] = v;
    }
    // a step's input item k: k * 256 + tid is row r0 + step RS + item / NQ, quad item % NQ (a wave: 128 columns of one
    // row); a row past the end reads the last row (never stored), so every wave issues the same loads (exact waits)
    auto load1 = [&](int step, int k, Item& it) {
        const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, row = min(r0 + step * RS + rl, rows - 1);
        const int col = c * KB + 4 * q;
        const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)row * WIDE + col;
#pragma unroll
        for (int j = 0; j < HC; ++j) it.x[j] = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + j * D));
        if (posted) {
            const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)row * D + col;
            it.g0 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr));
            if (a.world > 1) it.g1 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs));
        }
    };
    auto load = [&](int step, Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) load1(step, k, it[k]);
    };
    // the step's streams into LDS (posted: computed, and stored to xo)
    auto compute = [&](int step, const Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, rw = step * RS + rl, row = r0 + rw;
            if (row >= rows) continue;
            if (!posted) {
#pragma unroll
                for (int s = 0; s < HC; ++s) *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = it[k].x[s];
                continue;
            }
            const int col = c * KB + 4 * q;
            float y[4] = {it[k].g0.x, it[k].g0.y, it[k].g0.z, it[k].g0.w};
            if (a.world > 1) {
                y[0] = y[0] + it[k].g1.x;
                y[1] = y[1] + it[k].g1.y;
                y[2] = y[2] + it[k].g1.z;
                y[3] = y[3] + it[k].g1.w;
            }
            float xv[HC][4];
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                xv[j][0] = lo_f(it[k].x[j].x);
                xv[j][1] = hi_f(it[k].x[j].x);
                xv[j][2] = lo_f(it[k].x[j].y);
                xv[j][3] = hi_f(it[k].x[j].y);
            }
            TF_GLOBAL uint16_t* xo = gp<uint16_t>(a.xo) + (int64_t)row * WIDE + col;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float c0 = pc[rw][0 * 4 + s], c1 = pc[rw][1 * 4 + s], c2 = pc[rw][2 * 4 + s], c3 = pc[rw][3 * 4 + s];
                const float ps = pc[rw][16 + s];
                uint32_t ob[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float yb = __uint_as_float(bf16_rne(y[e]) << 16);
                    const float v = fmaf(ps, yb, fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                    ob[e] = bf16_rne(v);
                }
                const tf_u32x2 packed = {ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)};
                __builtin_nontemporal_store(packed, reinterpret_cast<TF_GLOBAL tf_u32x2*>(xo + s * D));
                *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = packed;
            }
        }
    };

    // the mixes: thread (s, row rl, group mg) accumulates stream s's mixes 3 mg .. 3 mg + 2 (and its sum of squares) of
    // the step's row rl over the chunk's columns in order; a wave holds one stream's 4 rows x 8 groups
    const int s = tid >> 6, rl = (tid >> 3) & 7, mg = tid & 7;
    float acc[3], ss = 0.f;

    // the weights of one 64-column half (columns 64 hs .. + 64 of every stream), wl[s][col][m]: loaded into registers a
    // half ahead (6 x 16 bytes a thread), stored transposed when the previous half's mixes are done
    tf_f32x4 wr2[2][6];
    auto wload = [&](int hs, tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wr[k] = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.fn) + (int64_t)m * WIDE + s4 * D + c * KB +
                                                                hs * 64 + 4 * j4);
        }
    };
    auto wstore = [&](const tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wl[s4][4 * j4 + 0][m] = wr[k].x;
            wl[s4][4 * j4 + 1][m] = wr[k].y;
            wl[s4][4 * j4 + 2][m] = wr[k].z;
            wl[s4][4 * j4 + 3][m] = wr[k].w;
        }
    };
    // the mixes over the chunk's columns 64 h .. + 64 (columns in order)
    auto mix_half = [&](int h) {
        const uint16_t* xr = &xs[s][rl][h * 64];
#pragma unroll 2
        for (int d8 = 0; d8 < 8; ++d8) {
            const tf_u32x4 v = *reinterpret_cast<const tf_u32x4*>(xr + d8 * 8);
            const float xv[8] = {lo_f(v.x), hi_f(v.x), lo_f(v.y), hi_f(v.y), lo_f(v.z), hi_f(v.z), lo_f(v.w), hi_f(v.w)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float* w = &wl[s][d8 * 8 + j][3 * mg];
                acc[0] = fmaf(xv[j], w[0], acc[0]);
                acc[1] = fmaf(xv[j], w[1], acc[1]);
                acc[2] = fmaf(xv[j], w[2], acc[2]);
                ss = fmaf(xv[j], xv[j], ss);
            }
        }
    };

    // HC_PIPE: the next step's inputs one item at the even halves, the weights two halves ahead (two register sets),
    // so a half's weights never wait on the streaming loads issued after them
    Item cur[NI];
    load(0, cur);
    wload(0, wr2[0]);
    wload(1, wr2[1]);
    lds_sync();
    for (int step = 0; step < nsteps; ++step) {
        compute(step, cur);
        const bool more = step + 1 < nsteps;
        acc[0] = acc[1] = acc[2] = 0.f;
        ss = 0.f;
#pragma unroll
        for (int h = 0; h < KB / 64; ++h) {
            wstore(wr2[h & 1]);
            if (more || h < (KB / 64) - 2) wload((h + 2) & 7, wr2[h & 1]);
            if ((h & 1) == 0 && more) load1(step + 1, h >> 1, cur[h >> 1]);
            lds_sync();
            mix_half(h);
            lds_sync();
        }
        const int row = r0 + step * RS + rl;
        if (row < rows) {
            TF_GLOBAL float* pr = gp<float>(a.part) + ((int64_t)row * NB + s * NC + c) * 32;
            pr[3 * mg + 0] = acc[0];
            pr[3 * mg + 1] = acc[1];
            pr[3 * mg + 2] = acc[2];
            if (mg == 0) pr[24] = ss;
        }
        // Emit pre-collapsed c_out from LDS xs[0..3] after mix_half finishes: keep cached in 32 MiB MALL for
        // rows <= 2048 (<=20 MiB), NT store above (split loops prevent LLVM from tail-merging slc away).
        auto emit_c_out = [&]<bool NT>() {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int item8 = k * 256 + tid;        // 0..511 = 8 rows x 64 octets
                const int rl8 = item8 >> 6;             // 0..7
                const int o8 = item8 & 63;              // 0..63 (col offset o8*8)
                const int rw8 = step * RS + rl8;
                const int row8 = r0 + rw8;
                if (row8 < rows) {
                    const float p0 = pc[rw8][20], p1 = pc[rw8][21], p2 = pc[rw8][22], p3 = pc[rw8][23];
                    const tf_u32x4 v0 = *reinterpret_cast<const tf_u32x4*>(&xs[0][rl8][o8 * 8]);
                    const tf_u32x4 v1 = *reinterpret_cast<const tf_u32x4*>(&xs[1][rl8][o8 * 8]);
                    const tf_u32x4 v2 = *reinterpret_cast<const tf_u32x4*>(&xs[2][rl8][o8 * 8]);
                    const tf_u32x4 v3 = *reinterpret_cast<const tf_u32x4*>(&xs[3][rl8][o8 * 8]);
                    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
                    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
                    uint32_t ow[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t ol = bf16_rne(((p0 * lo_f(a0[u]) + p1 * lo_f(a1[u])) + p2 * lo_f(a2[u])) + p3 * lo_f(a3[u]));
                        const uint32_t oh = bf16_rne(((p0 * hi_f(a0[u]) + p1 * hi_f(a1[u])) + p2 * hi_f(a2[u])) + p3 * hi_f(a3[u]));
                        ow[u] = ol | (oh << 16);
                    }
                    const tf_u32x4 packed_c = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
                    TF_GLOBAL tf_u32x4* dst_c = reinterpret_cast<TF_GLOBAL tf_u32x4*>(
                        gp<uint16_t>(a.c_out) + (int64_t)row8 * D + c * KB + o8 * 8);
                    if constexpr (NT) tf_ds_nt_store(packed_c, dst_c);
                    else *dst_c = packed_c;
                }
            }
        };
        if (rows > 2048) emit_c_out.template operator()<true>();
        else emit_c_out.template operator()<false>();
        if (more) lds_sync();
    }
}

namespace {
__device__ inline float wave_sum32(float v) { return tf_ds_wave_sum(v); }
}  // namespace

/* Phase 2A: high-occupancy decode mHC mix (rows <= 32, d == 5120, nb == 40, world <= 2), 0-bit exact.
 * Grid (40, ceil(rows / 4), 1), block 256 (8 waves, 3 outputs m/wave, 4 KiB LDS -> up to 4 WGs/CU = 32 waves/CU on
 * gfx1151, 0 spills). Each 4-row tile streams x/g/xo once with wave-uniform comb/post and reads 1.96 MiB fn from MALL. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_mix_dec_d5120(tf_ds_aux_hc_mix_args a) {
    constexpr int DEC_RPW = 4;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x;
    const int r0 = blockIdx.y * DEC_RPW;
    const int rows = a.rows;
    const int rc = min(DEC_RPW, rows - r0);
    if (rc <= 0) return;

    const int s = b / NC;
    const int col0 = (b % NC) * KB;
    const bool posted = (a.flags & 1) != 0;
    const bool g_f16 = (a.flags & 2) != 0;

    __shared__ __attribute__((aligned(16))) uint16_t xs[DEC_RPW][KB]; // 4,096 B LDS (4 WGs/CU!)

    // 2 passes x 256 threads = 4 rows x 128 quads; each 32-thread wave touches one row rl -> comb/post are wave-uniform!
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int rl = pass * 2 + (tid >> 7);
        if (rl < rc) {
            const int r = r0 + rl;
            const int q = tid & 127;
            const int col = col0 + q * 4;
            tf_u32x2 packed;
            if (posted) {
                const TF_GLOBAL float* cr = gp<const float>(a.comb) + (int64_t)r * 16 + s;
                const float c0 = tf_ds_readfirstlane_f32(cr[0]);
                const float c1 = tf_ds_readfirstlane_f32(cr[4]);
                const float c2 = tf_ds_readfirstlane_f32(cr[8]);
                const float c3 = tf_ds_readfirstlane_f32(cr[12]);
                const float ps = tf_ds_readfirstlane_f32(gp<const float>(a.post)[(int64_t)r * 4 + s]);
                tf_f32x4 ya;
                if (g_f16) {
                    const TF_GLOBAL uint16_t* gr = gp<const uint16_t>(a.g) + (int64_t)r * D + col;
                    const tf_u32x2 ga = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(gr);
                    ya = {tf_ds_f16_lo(ga.x), tf_ds_f16_hi(ga.x), tf_ds_f16_lo(ga.y), tf_ds_f16_hi(ga.y)};
                    if (a.world > 1) {
                        const tf_u32x2 gb = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(gr + a.rs);
                        ya.x += tf_ds_f16_lo(gb.x);
                        ya.y += tf_ds_f16_hi(gb.x);
                        ya.z += tf_ds_f16_lo(gb.y);
                        ya.w += tf_ds_f16_hi(gb.y);
                    }
                } else {
                    const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)r * D + col;
                    ya = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr);
                    if (a.world > 1) {
                        const tf_f32x4 gb = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs);
                        ya.x += gb.x;
                        ya.y += gb.y;
                        ya.z += gb.z;
                        ya.w += gb.w;
                    }
                }
                const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * WIDE + col;
                const tf_u32x2 x0p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 0 * D);
                const tf_u32x2 x1p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 1 * D);
                const tf_u32x2 x2p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 2 * D);
                const tf_u32x2 x3p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 3 * D);
                auto mix1 = [&](float y_f, float v0, float v1, float v2, float v3) -> uint32_t {
                    return bf16_rne(fmaf(ps, tf_ds_bf16_round_f32(y_f), fmaf(c3, v3, fmaf(c2, v2, fmaf(c0, v0, c1 * v1)))));
                };
                const uint32_t o0 = mix1(ya.x, lo_f(x0p.x), lo_f(x1p.x), lo_f(x2p.x), lo_f(x3p.x));
                const uint32_t o1 = mix1(ya.y, hi_f(x0p.x), hi_f(x1p.x), hi_f(x2p.x), hi_f(x3p.x));
                const uint32_t o2 = mix1(ya.z, lo_f(x0p.y), lo_f(x1p.y), lo_f(x2p.y), lo_f(x3p.y));
                const uint32_t o3 = mix1(ya.w, hi_f(x0p.y), hi_f(x1p.y), hi_f(x2p.y), hi_f(x3p.y));
                packed = {o0 | (o1 << 16), o2 | (o3 << 16)};
                *reinterpret_cast<TF_GLOBAL tf_u32x2*>(gp<uint16_t>(a.xo) + (int64_t)r * WIDE + s * D + col) = packed;
            } else {
                packed = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(gp<const uint16_t>(a.x) + (int64_t)r * WIDE + s * D + col);
            }
            *reinterpret_cast<tf_u32x2*>(&xs[rl][q * 4]) = packed;
        }
    }
    lds_sync();

    // Exact 0-bit fmaf + wave_sum32 order across 3 outputs/wave; sequential mi keeps VGPRs low for 4 WGs/CU.
#pragma unroll 1
    for (int mi = 0; mi < 3; ++mi) {
        const int m = wave + mi * 8;
        const TF_GLOBAL tf_f32x4* fn = reinterpret_cast<const TF_GLOBAL tf_f32x4*>(
            gp<const float>(a.fn) + (int64_t)m * WIDE + b * KB);
        const tf_f32x4 w0 = fn[0 * 32 + lane];
        const tf_f32x4 w1 = fn[1 * 32 + lane];
        const tf_f32x4 w2 = fn[2 * 32 + lane];
        const tf_f32x4 w3 = fn[3 * 32 + lane];
        for (int rl = 0; rl < rc; ++rl) {
            const int r = r0 + rl;
            const tf_u32x2 x0 = *reinterpret_cast<const tf_u32x2*>(&xs[rl][0 * 128 + lane * 4]);
            const tf_u32x2 x1 = *reinterpret_cast<const tf_u32x2*>(&xs[rl][1 * 128 + lane * 4]);
            const tf_u32x2 x2 = *reinterpret_cast<const tf_u32x2*>(&xs[rl][2 * 128 + lane * 4]);
            const tf_u32x2 x3 = *reinterpret_cast<const tf_u32x2*>(&xs[rl][3 * 128 + lane * 4]);
            float acc = 0.0f;
            acc = fmaf(lo_f(x0.x), w0.x, acc);
            acc = fmaf(hi_f(x0.x), w0.y, acc);
            acc = fmaf(lo_f(x0.y), w0.z, acc);
            acc = fmaf(hi_f(x0.y), w0.w, acc);
            acc = fmaf(lo_f(x1.x), w1.x, acc);
            acc = fmaf(hi_f(x1.x), w1.y, acc);
            acc = fmaf(lo_f(x1.y), w1.z, acc);
            acc = fmaf(hi_f(x1.y), w1.w, acc);
            acc = fmaf(lo_f(x2.x), w2.x, acc);
            acc = fmaf(hi_f(x2.x), w2.y, acc);
            acc = fmaf(lo_f(x2.y), w2.z, acc);
            acc = fmaf(hi_f(x2.y), w2.w, acc);
            acc = fmaf(lo_f(x3.x), w3.x, acc);
            acc = fmaf(hi_f(x3.x), w3.y, acc);
            acc = fmaf(lo_f(x3.y), w3.z, acc);
            acc = fmaf(hi_f(x3.y), w3.w, acc);
            const float tot_m = wave_sum32(acc);
            if (lane == 0) gp<float>(a.part)[((int64_t)r * NB + b) * 32 + m] = tot_m;
            if (m == 0) {
                float ss = 0.0f;
                auto add_sq = [&](tf_u32x2 xp) {
                    const float a0 = lo_f(xp.x), a1 = hi_f(xp.x), a2 = lo_f(xp.y), a3 = hi_f(xp.y);
                    ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss))));
                };
                add_sq(x0);
                add_sq(x1);
                add_sq(x2);
                add_sq(x3);
                const float tot_s = wave_sum32(ss);
                if (lane == 0) gp<float>(a.part)[((int64_t)r * NB + b) * 32 + 24] = tot_s;
            }
        }
    }
}

namespace {
__device__ __forceinline__ float hc_triton_expf(float x) { return tf_ds_triton_expf(x); }
__device__ __forceinline__ float hc_triton_sqrtf(float x) { return tf_ds_triton_sqrtf(x); }

// Shared Stage 5/OPT-F7 Block-128 rotated A8 quantizer over one wave's 256-col bf16 staging row.
template <int RotMode>
__device__ __forceinline__ void hc_emit_rot_stage(
    uint16_t* wave_stage, tf_u32x4 packed, const tf_ds_aux_hc_finish_rot_args* rot,
    int r, uint32_t blk_base, int lane) {
    *reinterpret_cast<tf_u32x4*>(wave_stage + lane * 8) = packed;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const uint32_t n_blocks = static_cast<uint32_t>(D) >> 7;
    tf_ds_cgptr_t<uint32_t> sig1 = tf_ds_gconst<uint32_t>(rot->sign_in1);
    tf_ds_gptr_t<uint32_t> dst1 = tf_ds_gmut<uint32_t>(rot->act_i8_1) + static_cast<uint64_t>(r) * (D >> 2);
    tf_ds_gptr_t<float> sc1 = tf_ds_gmut<float>(rot->act_scale_1) + static_cast<uint64_t>(r) * n_blocks;
    tf_ds_gptr_t<int32_t> sm1 = (RotMode == 1) ? (tf_ds_gmut<int32_t>(rot->act_sum_1) + static_cast<uint64_t>(r) * n_blocks)
                                               : static_cast<tf_ds_gptr_t<int32_t>>(nullptr);
    tf_ds_cgptr_t<uint32_t> sig2 = (RotMode == 2) ? tf_ds_gconst<uint32_t>(rot->sign_in2) : static_cast<tf_ds_cgptr_t<uint32_t>>(nullptr);
    tf_ds_gptr_t<uint32_t> dst2 = (RotMode == 2) ? (tf_ds_gmut<uint32_t>(rot->act_i8_2) + static_cast<uint64_t>(r) * (D >> 2)) : static_cast<tf_ds_gptr_t<uint32_t>>(nullptr);
    tf_ds_gptr_t<float> sc2 = (RotMode == 2) ? (tf_ds_gmut<float>(rot->act_scale_2) + static_cast<uint64_t>(r) * n_blocks) : static_cast<tf_ds_gptr_t<float>>(nullptr);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const uint32_t b = blk_base + static_cast<uint32_t>(sub);
        const uint32_t col_b = b * 128u + static_cast<uint32_t>(lane) * 4u;
        const tf_u32x2 bp = *reinterpret_cast<const tf_u32x2*>(wave_stage + sub * 128 + lane * 4);
        float v1[4] = {lo_f(bp.x), hi_f(bp.x), lo_f(bp.y), hi_f(bp.y)};
        if constexpr (RotMode == 2) {
            float v2[4] = {v1[0], v1[1], v1[2], v1[3]};
            tf_ds_wave_rot_quant_b128<false>(v1, sig1, col_b, dst1 + b * 32u, sc1 + b, static_cast<tf_ds_gptr_t<int32_t>>(nullptr), lane);
            tf_ds_wave_rot_quant_b128<false>(v2, sig2, col_b, dst2 + b * 32u, sc2 + b, static_cast<tf_ds_gptr_t<int32_t>>(nullptr), lane);
        } else {
            tf_ds_wave_rot_quant_b128<true>(v1, sig1, col_b, dst1 + b * 32u, sc1 + b, sm1 + b, lane);
        }
    }
}

// Unified wave-0 Sinkhorn core (0-bit exact: TritonExact=false for prefill, true for decode/standalone).
template <bool TritonExact>
__device__ __forceinline__ void hc_sinkhorn_from_smix(
    const tf_ds_aux_hc_finish_args& a, const float (&s_mix)[25], int r, int lane) {
    const TF_GLOBAL float* base = gp<const float>(a.base);
    const TF_GLOBAL float* sc = gp<const float>(a.scale);
    const float inv_norm = 1.0f / (TritonExact ? hc_triton_sqrtf(s_mix[24] / static_cast<float>(WIDE) + a.eps)
                                               : sqrtf(s_mix[24] / static_cast<float>(WIDE) + a.eps));
    const float s0 = sc[0], s1 = sc[1], s2 = sc[2];
    const float hc_eps = a.hc_eps;
    auto exp_fn = [](float x) -> float {
        if constexpr (TritonExact) return hc_triton_expf(x);
        else return expf(x);
    };
    auto aff = [](float s, float x, float b) -> float {
        if constexpr (TritonExact) return fmaf(s, x, b);
        else return x * s + b;
    };
    constexpr int R0 = TritonExact ? 2 : 1;
    constexpr int R1 = TritonExact ? 1 : 2;
    constexpr int C0 = TritonExact ? 8 : 4;
    constexpr int C1 = TritonExact ? 4 : 8;
    if (lane < 4) {
        gp<float>(a.pre_out)[(int64_t)r * 4 + lane] =
            1.0f / (1.0f + exp_fn(-aff(s0, s_mix[lane] * inv_norm, base[lane]))) + hc_eps;
        gp<float>(a.post)[(int64_t)r * 4 + lane] =
            2.0f * (1.0f / (1.0f + exp_fn(-aff(s1, s_mix[4 + lane] * inv_norm, base[4 + lane]))));
    }
    float v = (lane < 16) ? aff(s2, s_mix[8 + lane] * inv_norm, base[8 + lane]) : 0.0f;
    float rmax = fmaxf(v, __shfl_xor(v, R0, 32));
    rmax = fmaxf(rmax, __shfl_xor(rmax, R1, 32));
    float ce = exp_fn(v - rmax);
    float rsum = ce + __shfl_xor(ce, R0, 32);
    rsum += __shfl_xor(rsum, R1, 32);
    float comb = ce / rsum + hc_eps;
    float csum = comb + __shfl_xor(comb, C0, 32);
    csum += __shfl_xor(csum, C1, 32);
    comb = comb / (csum + hc_eps);
    for (int it = 1; it < a.iters; ++it) {
        float rs = comb + __shfl_xor(comb, R0, 32);
        rs += __shfl_xor(rs, R1, 32);
        comb = comb / (rs + hc_eps);
        float cs = comb + __shfl_xor(comb, C0, 32);
        cs += __shfl_xor(cs, C1, 32);
        comb = comb / (cs + hc_eps);
    }
    if (lane < 16) gp<float>(a.comb)[(int64_t)r * 16 + lane] = comb;
}

__device__ __forceinline__ void hc_sinkhorn_wave0_from_part(const tf_ds_aux_hc_finish_args& a, int r, int lane) {
    __shared__ float s_mix[25];
    if (lane < 25) {
        const TF_GLOBAL float* part = gp<const float>(a.part) + (int64_t)r * NB * 32;
        float acc = 0.0f;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) acc += part[b * 32 + lane];
        s_mix[lane] = acc;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    hc_sinkhorn_from_smix<true>(a, s_mix, r, lane);
}

template <bool NeedStage, int Waves>
struct HcRotStage {
    __attribute__((aligned(16))) uint16_t bf16[Waves][256];
};
template <int Waves>
struct HcRotStage<false, Waves> {};

// RotMode: 0 = plain bf16 out (zero staging LDS), 1 = single rot+A8+sum (q1), 2 = dual plain8 rot+A8 (q2).
template <int RotMode, bool NT>
__device__ __forceinline__ void hc_finish_c_body(const tf_ds_aux_hc_finish_args& base,
                                                 const tf_ds_aux_hc_finish_rot_args* rot) {
    const int r = blockIdx.x;
    if (r >= base.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const TF_GLOBAL uint16_t* nw = gp<const uint16_t>(base.nw);
    TF_GLOBAL uint16_t* out = gp<uint16_t>(base.out) + (int64_t)r * D;

    __shared__ float s_wsum[10];
    __shared__ float s_mix[25];
    __shared__ HcRotStage<(RotMode > 0), 10> stage;

    float c[16];
    float ss_c = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int col = k * 2560 + tid * 8;
        const TF_GLOBAL tf_u32x4* cp_ptr = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(out + col);
        const tf_u32x4 cp = NT ? __builtin_nontemporal_load(cp_ptr) : *cp_ptr;
        const uint32_t ac[4] = {cp.x, cp.y, cp.z, cp.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float vl = lo_f(ac[u]);
            const float vh = hi_f(ac[u]);
            c[k * 8 + u * 2 + 0] = vl;
            c[k * 8 + u * 2 + 1] = vh;
            ss_c = fmaf(vl, vl, fmaf(vh, vh, ss_c));
        }
    }
    const float w_ss = wave_sum32(ss_c);
    if (lane == 0) s_wsum[wave] = w_ss;
    if (tid < 25) {
        const TF_GLOBAL float* part = gp<const float>(base.part) + (int64_t)r * NB * 32;
        float acc = 0.0f;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) acc += part[b * 32 + tid];
        s_mix[tid] = acc;
    }
    lds_sync();

    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) total_ss += s_wsum[w];
    const float rinv = 1.0f / sqrtf(total_ss / static_cast<float>(D) + base.eps);

    const bool write_out = (RotMode == 0) ? true : ((rot->rot_flags & 1u) == 0u);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int col = k * 2560 + tid * 8;
        const tf_u32x4 wp = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(nw + col);
        const uint32_t ww[4] = {wp.x, wp.y, wp.z, wp.w};
        uint32_t ow[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t ol = bf16_rne(lo_f(ww[u]) * (c[k * 8 + u * 2 + 0] * rinv));
            const uint32_t oh = bf16_rne(hi_f(ww[u]) * (c[k * 8 + u * 2 + 1] * rinv));
            ow[u] = ol | (oh << 16);
        }
        const tf_u32x4 packed = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
        if (write_out) {
            TF_GLOBAL tf_u32x4* dst_o = reinterpret_cast<TF_GLOBAL tf_u32x4*>(out + col);
            if constexpr (NT) tf_ds_nt_store(packed, dst_o);
            else *dst_o = packed;
        }
        if constexpr (RotMode > 0) {
            hc_emit_rot_stage<RotMode>(stage.bf16[wave], packed, rot, r, static_cast<uint32_t>(k * 20 + wave * 2), lane);
        }
    }

    if (wave == 0) hc_sinkhorn_from_smix<false>(base, s_mix, r, lane);
}
}  // namespace

/* Pack D2: slim mHC finish reading pre-collapsed c[r, 5120] from a.out (4x less reads, 0-bit exact). */
extern "C" __global__ __launch_bounds__(320) void tf_ds_aux_hc_finish_c_d5120(tf_ds_aux_hc_finish_args a) {
    if (a.rows > 2048) hc_finish_c_body<0, true>(a, nullptr);
    else hc_finish_c_body<0, false>(a, nullptr);
}

/* Stage 5: fused hc_finish_c + Block-128 rotated A8 quant (single-output MoE with act_sum, 0-bit exact). */
extern "C" __global__ __launch_bounds__(320) void tf_ds_aux_hc_finish_c_rot_q1_d5120(tf_ds_aux_hc_finish_rot_args a) {
    if (a.base.rows > 2048) hc_finish_c_body<1, true>(a.base, &a);
    else hc_finish_c_body<1, false>(a.base, &a);
}

/* Stage 5: fused hc_finish_c + dual plain8 Block-128 rotated A8 quant (wq_a + wkv, optional skip_out, 0-bit exact). */
extern "C" __global__ __launch_bounds__(320) void tf_ds_aux_hc_finish_c_rot_q2_d5120(tf_ds_aux_hc_finish_rot_args a) {
    if (a.base.rows > 2048) hc_finish_c_body<2, true>(a.base, &a);
    else hc_finish_c_body<2, false>(a.base, &a);
}

namespace {
template <bool NT>
__device__ __forceinline__ void engram_gate_body(tf_ds_aux_engram_gate_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_sh[10];
    __shared__ float s_sk[10];
    __shared__ float s_sd[10];

    const TF_GLOBAL uint16_t* h_row = gp<const uint16_t>(a.h) + (int64_t)r * WIDE;
    const TF_GLOBAL uint16_t* kv_row = gp<const uint16_t>(a.kv) + (int64_t)r * (5 * D);
    const TF_GLOBAL float* qk_base = gp<const float>(a.qk);
    TF_GLOBAL uint16_t* out_row = gp<uint16_t>(a.out) + (int64_t)r * WIDE;

    // Read V[r, 4*D..5*D] once into registers (16 bf16/thread = 8 packed VGPRs) instead of 4x across streams.
    tf_u32x4 vp[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const TF_GLOBAL tf_u32x4* pv = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kv_row + 4 * D + k * 2560 + tid * 8);
        vp[k] = NT ? __builtin_nontemporal_load(pv) : *pv;
    }

    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(D));
    for (int s = 0; s < HC; ++s) {
        tf_u32x4 hp[2];
        float sh = 0.0f, sk = 0.0f, sd = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int col = k * 2560 + tid * 8;
            const TF_GLOBAL tf_u32x4* ph = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(h_row + s * D + col);
            const TF_GLOBAL tf_u32x4* pk = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(kv_row + s * D + col);
            const tf_u32x4 hv = NT ? __builtin_nontemporal_load(ph) : *ph;
            const tf_u32x4 kv = NT ? __builtin_nontemporal_load(pk) : *pk;
            hp[k] = hv;
            const tf_f32x4 w0 = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(qk_base + s * D + col);
            const tf_f32x4 w1 = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(qk_base + s * D + col + 4);
            const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
            const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float h0 = lo_f(hu[u]), h1 = hi_f(hu[u]);
                const float k0 = lo_f(ku[u]), k1 = hi_f(ku[u]);
                sh = fmaf(h0, h0, sh);
                sh = fmaf(h1, h1, sh);
                sk = fmaf(k0, k0, sk);
                sk = fmaf(k1, k1, sk);
                sd = fmaf(h0 * wf[2 * u], k0, sd);
                sd = fmaf(h1 * wf[2 * u + 1], k1, sd);
            }
        }
        const float wsh = wave_sum32(sh);
        const float wsk = wave_sum32(sk);
        const float wsd = wave_sum32(sd);
        if (lane == 0) {
            s_sh[wave] = wsh;
            s_sk[wave] = wsk;
            s_sd[wave] = wsd;
        }
        lds_sync();

        float tsh = 0.0f, tsk = 0.0f, tsd = 0.0f;
#pragma unroll
        for (int w = 0; w < 10; ++w) {
            tsh += s_sh[w];
            tsk += s_sk[w];
            tsd += s_sd[w];
        }
        const float rstd = (1.0f / sqrtf(tsh / static_cast<float>(D) + a.eps)) *
                           (1.0f / sqrtf(tsk / static_cast<float>(D) + a.eps));
        const float dot = tsd * rstd * inv_sqrt_d;
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float sg = (dot < 0.0f) ? -mag : mag;
        const float gate = 1.0f / (1.0f + expf(-sg));

#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int col = k * 2560 + tid * 8;
            const uint32_t hu[4] = {hp[k].x, hp[k].y, hp[k].z, hp[k].w};
            const uint32_t vu[4] = {vp[k].x, vp[k].y, vp[k].z, vp[k].w};
            uint32_t ow[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t o0 = bf16_rne(fmaf(gate, lo_f(vu[u]), lo_f(hu[u])));
                const uint32_t o1 = bf16_rne(fmaf(gate, hi_f(vu[u]), hi_f(hu[u])));
                ow[u] = o0 | (o1 << 16);
            }
            TF_GLOBAL tf_u32x4* po = reinterpret_cast<TF_GLOBAL tf_u32x4*>(out_row + s * D + col);
            const tf_u32x4 res = {ow[0], ow[1], ow[2], ow[3]};
            if constexpr (NT) tf_ds_nt_store(res, po);
            else *po = res;
        }
        if (s < HC - 1) lds_sync();
    }
}
}  // namespace

/* OPT-5: single-pass mHC Engram gate (d == 5120), replacing Triton _engram_gate.
 * Reads V once per row (vs 4x) and H once per stream (vs 2x), streaming non-temporally when the working set exceeds
 * MALL (rows > 256, >33 MiB) and cached for smaller batches (rows <= 256) with identical reduction order for
 * chunk-size invariance. Grid (rows, 1, 1), block 320. */
extern "C" __global__ __launch_bounds__(320) void tf_ds_aux_engram_gate_d5120(tf_ds_aux_engram_gate_args a) {
    if (a.rows > 256) engram_gate_body<true>(a);
    else engram_gate_body<false>(a);
}

namespace {
// RotMode: 0 = plain bf16 out (80 B LDS), 1 = single rot+A8+sum (q1), 2 = dual plain8 rot+A8 (q2).
template <int RotMode>
__device__ __forceinline__ void hc_finish_dec_body(const tf_ds_aux_hc_finish_args& base,
                                                   const tf_ds_aux_hc_finish_rot_args* rot) {
    const int r = blockIdx.x;
    if (r >= base.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.y == 1) {
        if (wave != 0) return;
        hc_sinkhorn_wave0_from_part(base, r, lane);
        return;
    }

    const bool write_out = (RotMode == 0) ? true : ((rot->rot_flags & 1u) == 0u);

    __shared__ float s_wsum[20];
    __shared__ HcRotStage<(RotMode > 0), 20> stage;

    const TF_GLOBAL float* pin = gp<const float>(base.pre_in) + (int64_t)r * 4;
    const float p0 = tf_ds_readfirstlane_f32(pin[0]);
    const float p1 = tf_ds_readfirstlane_f32(pin[1]);
    const float p2 = tf_ds_readfirstlane_f32(pin[2]);
    const float p3 = tf_ds_readfirstlane_f32(pin[3]);

    const int col = tid * 8;
    const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(base.x) + (int64_t)r * WIDE + col;
    const tf_u32x4 v0 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 0 * D);
    const tf_u32x4 v1 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 1 * D);
    const tf_u32x4 v2 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 2 * D);
    const tf_u32x4 v3 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 3 * D);
    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
    float c[8];
    float ss_c = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float cl = tf_ds_bf16_round_f32(fmaf(p3, lo_f(a3[u]), fmaf(p2, lo_f(a2[u]), fmaf(p1, lo_f(a1[u]), p0 * lo_f(a0[u])))));
        const float ch = tf_ds_bf16_round_f32(fmaf(p3, hi_f(a3[u]), fmaf(p2, hi_f(a2[u]), fmaf(p1, hi_f(a1[u]), p0 * hi_f(a0[u])))));
        c[u * 2 + 0] = cl;
        c[u * 2 + 1] = ch;
        ss_c = fmaf(cl, cl, fmaf(ch, ch, ss_c));
    }
    const float w_ss = wave_sum32(ss_c);
    if (lane == 0) s_wsum[wave] = w_ss;
    lds_sync();

    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 20; ++w) total_ss += s_wsum[w];
    const float rinv = 1.0f / hc_triton_sqrtf(total_ss / static_cast<float>(D) + base.eps);

    const tf_u32x4 wp = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gp<const uint16_t>(base.nw) + col);
    const uint32_t ww[4] = {wp.x, wp.y, wp.z, wp.w};
    uint32_t ow[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t ol = bf16_rne(lo_f(ww[u]) * (c[u * 2 + 0] * rinv));
        const uint32_t oh = bf16_rne(hi_f(ww[u]) * (c[u * 2 + 1] * rinv));
        ow[u] = ol | (oh << 16);
    }
    const tf_u32x4 packed = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
    if (write_out) {
        *reinterpret_cast<TF_GLOBAL tf_u32x4*>(gp<uint16_t>(base.out) + (int64_t)r * D + col) = packed;
    }
    if constexpr (RotMode > 0) {
        hc_emit_rot_stage<RotMode>(stage.bf16[wave], packed, rot, r, static_cast<uint32_t>(wave * 2), lane);
    }
}
}  // namespace

/* OPT-F7: parallel-Sinkhorn single-pass native HIP decode mHC finish (d == 5120, nb == 40), replacing Triton
 * _hc_finish_s and _collapse_norm. Grid (rows, do_sink ? 2 : 1, 1), block 640 (20 waves, 8 cols/thread, 0 spills):
 *   - blockIdx.y == 0: 1-pass collapse x[0..3] (FMA matching _hc_finish_s 0-bit exact) + RMSNorm (80 B LDS)
 *   - blockIdx.y == 1: wave-0 Sinkhorn running in parallel on a separate CU (zero Sinkhorn serialization). */
extern "C" __global__ __launch_bounds__(640) void tf_ds_aux_hc_finish_dec_d5120(tf_ds_aux_hc_finish_args a) {
    hc_finish_dec_body<0>(a, nullptr);
}

/* OPT-F7: parallel-Sinkhorn fused decode mHC finish + single Block-128 rotated A8 quant. Grid (rows, 1|2, 1), block 640. */
extern "C" __global__ __launch_bounds__(640) void tf_ds_aux_hc_finish_dec_rot_q1_d5120(tf_ds_aux_hc_finish_rot_args a) {
    hc_finish_dec_body<1>(a.base, &a);
}

/* OPT-F7: parallel-Sinkhorn fused decode mHC finish + dual plain8 Block-128 rotated A8 quant. Grid (rows, 1|2, 1), block 640. */
extern "C" __global__ __launch_bounds__(640) void tf_ds_aux_hc_finish_dec_rot_q2_d5120(tf_ds_aux_hc_finish_rot_args a) {
    hc_finish_dec_body<2>(a.base, &a);
}

/* OPT-F7: standalone mHC Sinkhorn for HC_SIDE=1 deferred path (replaces Triton _hc_sinkhorn). Grid (rows, 1, 1), block 32. */
extern "C" __global__ __launch_bounds__(32) void tf_ds_aux_hc_sinkhorn_d5120(tf_ds_aux_hc_finish_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    hc_sinkhorn_wave0_from_part(a, r, threadIdx.x);
}

namespace {
template <bool NT>
__device__ __forceinline__ void hc_post_body(const tf_ds_aux_hc_post_args& a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int d = a.d;
    const int col = blockIdx.y * 1024 + tid * 8;
    if (col >= d) return;

    const bool g_f16 = (a.flags & 1) != 0;
    tf_f32x4 y0, y1;
    if (g_f16) {
        const TF_GLOBAL uint16_t* gr = gp<const uint16_t>(a.g) + (int64_t)r * d + col;
        const tf_u32x4 ga = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gr))
                               : *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gr);
        y0 = {tf_ds_f16_lo(ga.x), tf_ds_f16_hi(ga.x), tf_ds_f16_lo(ga.y), tf_ds_f16_hi(ga.y)};
        y1 = {tf_ds_f16_lo(ga.z), tf_ds_f16_hi(ga.z), tf_ds_f16_lo(ga.w), tf_ds_f16_hi(ga.w)};
        for (int q = 1; q < a.world; ++q) {
            const TF_GLOBAL uint16_t* gq = gr + (int64_t)q * a.rs;
            const tf_u32x4 gb = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gq))
                                   : *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gq);
            y0.x = y0.x + tf_ds_f16_lo(gb.x); y0.y = y0.y + tf_ds_f16_hi(gb.x);
            y0.z = y0.z + tf_ds_f16_lo(gb.y); y0.w = y0.w + tf_ds_f16_hi(gb.y);
            y1.x = y1.x + tf_ds_f16_lo(gb.z); y1.y = y1.y + tf_ds_f16_hi(gb.z);
            y1.z = y1.z + tf_ds_f16_lo(gb.w); y1.w = y1.w + tf_ds_f16_hi(gb.w);
        }
    } else {
        const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)r * d + col;
        y0 = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr))
                : *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr);
        y1 = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + 4))
                : *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + 4);
        for (int q = 1; q < a.world; ++q) {
            const TF_GLOBAL float* gq = gr + (int64_t)q * a.rs;
            const tf_f32x4 b0 = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gq))
                                   : *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gq);
            const tf_f32x4 b1 = NT ? __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gq + 4))
                                   : *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gq + 4);
            y0.x = y0.x + b0.x; y0.y = y0.y + b0.y; y0.z = y0.z + b0.z; y0.w = y0.w + b0.w;
            y1.x = y1.x + b1.x; y1.y = y1.y + b1.y; y1.z = y1.z + b1.z; y1.w = y1.w + b1.w;
        }
    }
    const float yb[8] = {
        tf_ds_bf16_round_f32(y0.x), tf_ds_bf16_round_f32(y0.y), tf_ds_bf16_round_f32(y0.z), tf_ds_bf16_round_f32(y0.w),
        tf_ds_bf16_round_f32(y1.x), tf_ds_bf16_round_f32(y1.y), tf_ds_bf16_round_f32(y1.z), tf_ds_bf16_round_f32(y1.w),
    };

    const int64_t wide = (int64_t)HC * d;
    const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * wide + col;
    tf_u32x4 xv_raw[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const TF_GLOBAL tf_u32x4* px = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + (int64_t)j * d);
        xv_raw[j] = NT ? __builtin_nontemporal_load(px) : *px;
    }
    float xv[HC][8];
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        xv[j][0] = lo_f(xv_raw[j].x); xv[j][1] = hi_f(xv_raw[j].x);
        xv[j][2] = lo_f(xv_raw[j].y); xv[j][3] = hi_f(xv_raw[j].y);
        xv[j][4] = lo_f(xv_raw[j].z); xv[j][5] = hi_f(xv_raw[j].z);
        xv[j][6] = lo_f(xv_raw[j].w); xv[j][7] = hi_f(xv_raw[j].w);
    }

    const TF_GLOBAL float* comb_r = gp<const float>(a.comb) + (int64_t)r * 16;
    const TF_GLOBAL float* post_r = gp<const float>(a.post) + (int64_t)r * 4;
    TF_GLOBAL uint16_t* xo = gp<uint16_t>(a.xo) + (int64_t)r * wide + col;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float c0 = tf_ds_readfirstlane_f32(comb_r[0 * 4 + s]);
        const float c1 = tf_ds_readfirstlane_f32(comb_r[1 * 4 + s]);
        const float c2 = tf_ds_readfirstlane_f32(comb_r[2 * 4 + s]);
        const float c3 = tf_ds_readfirstlane_f32(comb_r[3 * 4 + s]);
        const float ps = tf_ds_readfirstlane_f32(post_r[s]);
        uint32_t ow[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float vl = fmaf(ps, yb[2 * u + 0], fmaf(c3, xv[3][2 * u + 0], fmaf(c2, xv[2][2 * u + 0], fmaf(c0, xv[0][2 * u + 0], c1 * xv[1][2 * u + 0]))));
            const float vh = fmaf(ps, yb[2 * u + 1], fmaf(c3, xv[3][2 * u + 1], fmaf(c2, xv[2][2 * u + 1], fmaf(c0, xv[0][2 * u + 1], c1 * xv[1][2 * u + 1]))));
            ow[u] = bf16_rne(vl) | (bf16_rne(vh) << 16);
        }
        TF_GLOBAL tf_u32x4* po = reinterpret_cast<TF_GLOBAL tf_u32x4*>(xo + (int64_t)s * d);
        const tf_u32x4 res = {ow[0], ow[1], ow[2], ow[3]};
        if constexpr (NT) tf_ds_nt_store(res, po);
        else *po = res;
    }
}
}  // namespace

/* OPT-F7: native HIP mHC post (replaces Triton _hc_post & _hc_post_only, 0-bit exact). Grid (rows, d / 1024, 1), block 128. */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_hc_post(tf_ds_aux_hc_post_args a) {
    if (a.rows > 128) hc_post_body<true>(a);
    else hc_post_body<false>(a);
}

/* OPT-F7: native HIP mHC stream collapse without norm (replaces Triton _collapse). Grid (rows, d / 1024, 1), block 128. */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_hc_collapse(tf_ds_aux_hc_collapse_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int d = a.d;
    const int col = blockIdx.y * 1024 + threadIdx.x * 8;
    if (col >= d) return;
    const TF_GLOBAL float* pin = gp<const float>(a.pre) + (int64_t)r * 4;
    const float p0 = tf_ds_readfirstlane_f32(pin[0]);
    const float p1 = tf_ds_readfirstlane_f32(pin[1]);
    const float p2 = tf_ds_readfirstlane_f32(pin[2]);
    const float p3 = tf_ds_readfirstlane_f32(pin[3]);
    const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * (4 * (int64_t)d) + col;
    const tf_u32x4 v0 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 0 * (int64_t)d);
    const tf_u32x4 v1 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 1 * (int64_t)d);
    const tf_u32x4 v2 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 2 * (int64_t)d);
    const tf_u32x4 v3 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 3 * (int64_t)d);
    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
    uint32_t ow[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t ol = bf16_rne(((p0 * lo_f(a0[u]) + p1 * lo_f(a1[u])) + p2 * lo_f(a2[u])) + p3 * lo_f(a3[u]));
        const uint32_t oh = bf16_rne(((p0 * hi_f(a0[u]) + p1 * hi_f(a1[u])) + p2 * hi_f(a2[u])) + p3 * hi_f(a3[u]));
        ow[u] = ol | (oh << 16);
    }
    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(gp<uint16_t>(a.out) + (int64_t)r * a.os + col) =
        tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
}

/* OPT-F7: native HIP mHC tap mean4 (replaces Triton _tap, 0-bit exact). Grid (rows, d / 1024, 1), block 128. */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_hc_tap(tf_ds_aux_hc_collapse_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int d = a.d;
    const int col = blockIdx.y * 1024 + threadIdx.x * 8;
    if (col >= d) return;
    const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * (4 * (int64_t)d) + col;
    const tf_u32x4 v0 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 0 * (int64_t)d);
    const tf_u32x4 v1 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 1 * (int64_t)d);
    const tf_u32x4 v2 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 2 * (int64_t)d);
    const tf_u32x4 v3 = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + 3 * (int64_t)d);
    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
    uint32_t ow[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t ol = bf16_rne((((lo_f(a0[u]) + lo_f(a1[u])) + lo_f(a2[u])) + lo_f(a3[u])) * 0.25f);
        const uint32_t oh = bf16_rne((((hi_f(a0[u]) + hi_f(a1[u])) + hi_f(a2[u])) + hi_f(a3[u])) * 0.25f);
        ow[u] = ol | (oh << 16);
    }
    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(gp<uint16_t>(a.out) + (int64_t)r * a.os + col) =
        tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
}

/* OPT-F7: native HIP BF16 embed_init (replaces Triton _embed_init, 0-bit exact). Grid (rows, d / 1024, 1), block 128. */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_embed_init(tf_ds_aux_embed_init_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int d = a.d;
    const int col = blockIdx.y * 1024 + tid * 8;
    if (col < d) {
        const int64_t tok = gp<const int64_t>(a.ids)[r];
        const tf_u32x4 v = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gp<const uint16_t>(a.emb) + tok * d + col);
        TF_GLOBAL uint16_t* hr = gp<uint16_t>(a.h) + (int64_t)r * a.hc * d + col;
        for (int s = 0; s < a.hc; ++s) {
            *reinterpret_cast<TF_GLOBAL tf_u32x4*>(hr + (int64_t)s * d) = v;
        }
    }
    if (blockIdx.y == 0 && tid < a.hc) {
        gp<float>(a.pre)[(int64_t)r * a.hc + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
}

/* OPT-F7: native HIP row RMSNorm (replaces Triton _rmsnorm). Single-pass register-cached for d <= 2048 (128, 512, 1280),
 * L1-cached 2-pass for wider rows (5120). Grid (rows, 1, 1), block 256. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_tri_rmsnorm(tf_ds_aux_tri_rmsnorm_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d = a.d;

    __shared__ float s_wsum[8];

    const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * a.xs;
    const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w);
    TF_GLOBAL uint16_t* orow = gp<uint16_t>(a.out) + (int64_t)r * a.os;
    const bool aligned8 = ((d & 7) == 0) && (((a.x | a.w | a.out) & 15ull) == 0ull) &&
                          (((a.xs | a.os) & 7ll) == 0ll);

    if (aligned8 && d <= 2048) {
        const int col = tid * 8;
        float xv[8];
        float ss = 0.0f;
        if (col < d) {
            const tf_u32x4 vx = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + col);
            const uint32_t ux[4] = {vx.x, vx.y, vx.z, vx.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float fl = lo_f(ux[u]);
                const float fh = hi_f(ux[u]);
                xv[2 * u + 0] = fl;
                xv[2 * u + 1] = fh;
                ss = fmaf(fl, fl, fmaf(fh, fh, ss));
            }
        }
        const float ws = wave_sum32(ss);
        if (lane == 0) s_wsum[wave] = ws;
        lds_sync();
        float total_ss = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total_ss += s_wsum[w];
        const float rinv = 1.0f / hc_triton_sqrtf(total_ss / static_cast<float>(d) + a.eps);
        if (col < d) {
            const tf_u32x4 vw = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(wr + col);
            const uint32_t uw[4] = {vw.x, vw.y, vw.z, vw.w};
            uint32_t ow[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t ol = bf16_rne(lo_f(uw[u]) * (xv[2 * u + 0] * rinv));
                const uint32_t oh = bf16_rne(hi_f(uw[u]) * (xv[2 * u + 1] * rinv));
                ow[u] = ol | (oh << 16);
            }
            *reinterpret_cast<TF_GLOBAL tf_u32x4*>(orow + col) = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
        }
        return;
    }

    if (aligned8) {
        float ss = 0.0f;
        for (int col = tid * 8; col < d; col += 2048) {
            const tf_u32x4 vx = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + col);
            const uint32_t ux[4] = {vx.x, vx.y, vx.z, vx.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float fl = lo_f(ux[u]);
                const float fh = hi_f(ux[u]);
                ss = fmaf(fl, fl, fmaf(fh, fh, ss));
            }
        }
        const float ws = wave_sum32(ss);
        if (lane == 0) s_wsum[wave] = ws;
        lds_sync();
        float total_ss = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total_ss += s_wsum[w];
        const float rinv = 1.0f / hc_triton_sqrtf(total_ss / static_cast<float>(d) + a.eps);
        for (int col = tid * 8; col < d; col += 2048) {
            const tf_u32x4 vx = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xr + col);
            const tf_u32x4 vw = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(wr + col);
            const uint32_t ux[4] = {vx.x, vx.y, vx.z, vx.w};
            const uint32_t uw[4] = {vw.x, vw.y, vw.z, vw.w};
            uint32_t ow[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t ol = bf16_rne(lo_f(uw[u]) * (lo_f(ux[u]) * rinv));
                const uint32_t oh = bf16_rne(hi_f(uw[u]) * (hi_f(ux[u]) * rinv));
                ow[u] = ol | (oh << 16);
            }
            *reinterpret_cast<TF_GLOBAL tf_u32x4*>(orow + col) = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
        }
        return;
    }

    float ss = 0.0f;
    for (int col = tid; col < d; col += 256) {
        const float fl = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
        ss = fmaf(fl, fl, ss);
    }
    const float ws = wave_sum32(ss);
    if (lane == 0) s_wsum[wave] = ws;
    lds_sync();
    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_ss += s_wsum[w];
    const float rinv = 1.0f / hc_triton_sqrtf(total_ss / static_cast<float>(d) + a.eps);
    for (int col = tid; col < d; col += 256) {
        const float fl = __uint_as_float(static_cast<uint32_t>(xr[col]) << 16);
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[col]) << 16);
        orow[col] = static_cast<uint16_t>(bf16_rne(wf * (fl * rinv)));
    }
}

/* Wave 4B: fused Ratio-2 decode KV gather + compress2 softmax + tri_rmsnorm (0-bit exact to
 * gatherRows(kv) + gatherRows(score) + aux.compress2 + aux.tri_rmsnorm). Grid (rows, 1, 1), block 256. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_gather_compress2_rmsnorm(
    tf_ds_aux_gather_compress2_rmsnorm_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d = a.d;
    const TF_GLOBAL int64_t* gi = gp<const int64_t>(a.gi);
    const int64_t p0 = gi[(int64_t)r * 2 + 0];
    const int64_t p1 = gi[(int64_t)r * 2 + 1];
    if (p0 < 0 || static_cast<uint64_t>(p0) >= a.n_raw || p1 < 0 || static_cast<uint64_t>(p1) >= a.n_raw) {
        if (tid == 0) atomicExch(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(a.invalid)), 1u);
        return;
    }

    __shared__ float s_wsum[8];
    const TF_GLOBAL float* kv0 = gp<const float>(a.raw_kv) + static_cast<uint64_t>(p0) * d;
    const TF_GLOBAL float* kv1 = gp<const float>(a.raw_kv) + static_cast<uint64_t>(p1) * d;
    const TF_GLOBAL float* sc0 = gp<const float>(a.raw_score) + static_cast<uint64_t>(p0) * d;
    const TF_GLOBAL float* sc1 = gp<const float>(a.raw_score) + static_cast<uint64_t>(p1) * d;
    const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w);
    TF_GLOBAL uint16_t* orow = gp<uint16_t>(a.out) + (int64_t)r * d;

    auto comp1 = [](float s0, float s1, float k0, float k1) -> float {
        float m = -3.402823466e+38f;
        m = m < s0 ? s0 : m;
        m = m < s1 ? s1 : m;
        const float e0 = expf(__fsub_rn(s0, m));
        const float e1 = expf(__fsub_rn(s1, m));
        float sum = 0.f;
        sum = __fadd_rn(sum, e0);
        sum = __fadd_rn(sum, e1);
        const float w0 = __fdiv_rn(e0, sum);
        const float w1 = __fdiv_rn(e1, sum);
        const float y0 = __fmul_rn(k0, w0);
        const float y1 = __fmul_rn(k1, w1);
        float t = __fadd_rn(__fadd_rn(0.f, y0), __fadd_rn(0.f, y1));
        t = __fadd_rn(t, 0.f);
        t = __fadd_rn(t, 0.f);
        return __uint_as_float(bf16_rne(t) << 16);
    };

    const int col = tid * 8;
    float xv[8];
    float ss = 0.0f;
    if (col < d) {
        const tf_f32x4 k0a = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(kv0 + col);
        const tf_f32x4 k0b = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(kv0 + col + 4);
        const tf_f32x4 k1a = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(kv1 + col);
        const tf_f32x4 k1b = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(kv1 + col + 4);
        const tf_f32x4 s0a = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(sc0 + col);
        const tf_f32x4 s0b = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(sc0 + col + 4);
        const tf_f32x4 s1a = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(sc1 + col);
        const tf_f32x4 s1b = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(sc1 + col + 4);
        xv[0] = comp1(s0a.x, s1a.x, k0a.x, k1a.x);
        xv[1] = comp1(s0a.y, s1a.y, k0a.y, k1a.y);
        xv[2] = comp1(s0a.z, s1a.z, k0a.z, k1a.z);
        xv[3] = comp1(s0a.w, s1a.w, k0a.w, k1a.w);
        xv[4] = comp1(s0b.x, s1b.x, k0b.x, k1b.x);
        xv[5] = comp1(s0b.y, s1b.y, k0b.y, k1b.y);
        xv[6] = comp1(s0b.z, s1b.z, k0b.z, k1b.z);
        xv[7] = comp1(s0b.w, s1b.w, k0b.w, k1b.w);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float fl = xv[2 * u + 0];
            const float fh = xv[2 * u + 1];
            ss = fmaf(fl, fl, fmaf(fh, fh, ss));
        }
    }
    const float ws = wave_sum32(ss);
    if (lane == 0) s_wsum[wave] = ws;
    lds_sync();
    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_ss += s_wsum[w];
    const float rinv = 1.0f / hc_triton_sqrtf(total_ss / static_cast<float>(d) + a.eps);
    if (col < d) {
        const tf_u32x4 vw = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(wr + col);
        const uint32_t uw[4] = {vw.x, vw.y, vw.z, vw.w};
        uint32_t ow[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t ol = bf16_rne(lo_f(uw[u]) * (xv[2 * u + 0] * rinv));
            const uint32_t oh = bf16_rne(hi_f(uw[u]) * (xv[2 * u + 1] * rinv));
            ow[u] = ol | (oh << 16);
        }
        *reinterpret_cast<TF_GLOBAL tf_u32x4*>(orow + col) = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
    }
}
