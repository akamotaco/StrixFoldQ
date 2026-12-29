/* The drafter's Markov step for a sampled stream on gfx1151, in place of the Triton _score and _finish (kernels.py at
 * 222a9c0b: markov.py's _score, _finish). ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_markov_race_args, abi.h), registered in registry.json.
 *
 * Why: a sampled request's verify row draws its token as the best of logit / temperature + g(seed, position, token)
 * over the target's top_k (sampling.zig: g = -log(-log(u)), u a splitmix64 hash of the key), while the Triton step
 * drafts the drafter's single best token whatever the request's sampling is. A greedy draft lands with the target's
 * probability of that one token. Here the drafter draws with the same g the verify row will use, on its own scores
 * over a draft temperature, so where the drafter's distribution is near the target's both pick the same token.
 * The drafts stay proposals: the verify rows draw as before, so the reply's tokens do not depend on this kernel.
 *
 * What it computes, for each row r (a stream's step) of this rank's n_cols vocabulary columns: score[c] =
 * lg[r, c] + fp32(bias[c]) (one fp32 add, as _score; the bias the previous token's cached row, else its staging
 * row), v[c] = score[c] * inv_t + g(seed, position + step, id0 + c) when the row's key has inv_t > 0, else score[c]
 * (a greedy stream in a pass with sampled ones: _score's pick); the best v in _score's order (a NaN above
 * everything, then the larger, ties to the lower token id: so a greedy row's pick is _score's and _finish's bit for
 * bit) as (value, token id, 0, 0) fp32 into send[r], what _finish hands the ranks' gather and _pick reads.
 * g is fp32: the host's u (the double nearest ((bits >> 11) + 0.5) 2^-53), -log(u) from u below a half and from
 * 1 - u above it, within a few fp32 ulps of the host's double (a difference decides only near ties).
 * Work: a row a block (1024 threads, 32 waves), a thread every 1024th column. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

typedef _Float16 tf_f16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// sampling.zig's mix (splitmix64's finalizer)
__device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// -log(-log(u)) of the key bits' uniform (sampling.zig's uniform: the double nearest ((bits >> 11) + 0.5) 2^-53).
// Below a half that double is exact; from a half on it is (a + (a & 1)) 2^-53 (a tie, to even), and -log(u) comes
// from 1 - u. (tri_markov.raceGumbel is this function on the host.)
__device__ inline float gumbel(uint64_t bits) {
    const uint64_t a = bits >> 11;
    float e;                                                   // -log(u)
    if (a < (1ull << 52)) e = -logf(((float)a + 0.5f) * 0x1p-53f);
    else e = -log1pf(-((float)((1ull << 53) - a - (a & 1ull)) * 0x1p-53f));
    return -logf(e);
}

// _score's order (kernels.py _better, torch.argmax's): a NaN above everything, then the larger value, ties (and a NaN
// against a NaN) to the lower token
__device__ inline bool better(float v, int i, float bv, int bi) {
    const bool n1 = v != v, n2 = bv != bv;
    return (n1 && (!n2 || i < bi)) || (!n1 && !n2 && (v > bv || (v == bv && i < bi)));
}
}  // namespace

extern "C" __global__ __launch_bounds__(1024) void tf_ds_aux_markov_race(tf_ds_aux_markov_race_args a) {
    const int r = blockIdx.x;
    if (r >= a.n_rows) return;
    const float ninf = -__int_as_float(0x7f800000);
    const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
    const int32_t slot = gp<const int32_t>(a.slot)[tok];
    const TF_GLOBAL uint16_t* bias =
        slot >= 0 ? gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row : gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row;
    const TF_GLOBAL float* lg = gp<const float>(a.lg) + (int64_t)r * a.l_row;
    const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
    const float inv_t = kp->inv_t;
    const bool sampled = inv_t > 0.0f;
    const uint64_t h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
    float bv = ninf;
    int bi = 0x7fffffff;
    if ((a.n_cols & 3) == 0 && ((reinterpret_cast<uintptr_t>(lg) | reinterpret_cast<uintptr_t>(bias)) & 7u) == 0u) {
        const int n4 = a.n_cols >> 2;
        const TF_GLOBAL float4* lg4 = reinterpret_cast<const TF_GLOBAL float4*>(lg);
        const TF_GLOBAL uint2* bias2 = reinterpret_cast<const TF_GLOBAL uint2*>(bias);
        for (int c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
            const float4 l = lg4[c4];
            const uint2 b = bias2[c4];
            const float ls[4] = {l.x, l.y, l.z, l.w};
            const uint16_t bs[4] = {
                static_cast<uint16_t>(b.x & 0xFFFFu),
                static_cast<uint16_t>(b.x >> 16),
                static_cast<uint16_t>(b.y & 0xFFFFu),
                static_cast<uint16_t>(b.y >> 16),
            };
            const int base_id = a.id0 + (c4 << 2);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float score = ls[k] + __half2float(__ushort_as_half(bs[k]));
                const int id = base_id + k;
                const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
                if (better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
        }
    } else {
        for (int c = threadIdx.x; c < a.n_cols; c += blockDim.x) {
            const float score = lg[c] + __half2float(__ushort_as_half(bias[c]));
            const int id = a.id0 + c;
            const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
            if (better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        TF_GLOBAL float* send = gp<float>(a.send) + 4 * (int64_t)r;
        send[0] = bv;
        send[1] = (float)(bi == 0x7fffffff ? a.id0 : bi);     // (no columns: this rank's first token, at -inf)
        send[2] = 0.0f;
        send[3] = 0.0f;
    }
}

namespace {
__device__ __forceinline__ tf_f16x16 frag_f16_lds(const uint16_t* p) {
    const tf_ds_u32x4_t lo = *reinterpret_cast<const tf_ds_u32x4_t*>(p);
    const tf_ds_u32x4_t hi = *reinterpret_cast<const tf_ds_u32x4_t*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_f16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ __forceinline__ tf_ds_u32x4_t bf16x8_to_f16x8(tf_ds_u32x4_t raw) {
    const uint32_t in[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0 = __uint_as_float(in[i] << 16);
        const float f1 = __uint_as_float(in[i] & 0xFFFF0000u);
        const uint32_t h0 = __half_as_ushort(__float2half_rn(f0));
        const uint32_t h1 = __half_as_ushort(__float2half_rn(f1));
        out[i] = h0 | (h1 << 16);
    }
    return tf_ds_u32x4_t{out[0], out[1], out[2], out[3]};
}
}  // namespace

/* Native HIP replacement for Triton _bias (markov.py): 0 scratch spills, FP16 WMMA on gfx1151 wave32.
 * Each 256-thread WG (8 waves) covers 256 vocab columns (2 x 16 cols per wave) for up to 16 rows (rank = 256).
 * Computes D[16 rows, 16 cols] = E[16, 256] @ HEAD[16, 256]^T using v_wmma_f32_16x16x16_f16_w32 so lane (l & 15)
 * holds contiguous output column c and writes 16 contiguous fp16 elements (32 B coalesced) per missed row. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_markov_bias(tf_ds_aux_markov_bias_args a) {
    constexpr int RANK = 256;
    constexpr int E_PITCH = RANK + 8;   // 264 fp16 = 528 B (16B aligned, 4-bank stride: 0 conflicts)
    constexpr int BK = 64;
    constexpr int W_PITCH = BK + 8;     // 72 fp16 = 144 B (16B aligned, 4-bank stride: 0 conflicts)

    __shared__ __attribute__((aligned(16))) uint16_t sE[16][E_PITCH];
    __shared__ __attribute__((aligned(16))) uint16_t sW[8][16][W_PITCH];
    __shared__ int64_t sTok[16];
    __shared__ uint32_t sMissMask;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    if (tid < 32) {
        const bool active = tid < a.n_rows;
        const int64_t tk = active ? gp<const int64_t>(a.tok)[(int64_t)tid * a.t_stride] : 0;
        const int32_t sl = active ? gp<const int32_t>(a.slot)[tk] : 0;
        const bool miss = active && (sl < 0);
        if (tid < 16) sTok[tid] = tk;
        const uint32_t mask = static_cast<uint32_t>(__ballot(miss)) & 0xFFFFu;
        if (tid == 0) sMissMask = mask;
    }
    tf_ds_lds_sync();

    const uint32_t miss_mask = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(sMissMask)));
    if (miss_mask == 0u) return;

    // Cooperatively load E[16][256] bf16 -> fp16 into sE (16 threads/row x 16 bf16/thread = 256 threads).
    {
        const int er = tid >> 4;
        const int ek = (tid & 15) * 16;
        tf_ds_u32x4_t f0{0, 0, 0, 0}, f1{0, 0, 0, 0};
        if ((miss_mask >> er) & 1u) {
            const TF_GLOBAL uint16_t* ep = gp<const uint16_t>(a.emb) + sTok[er] * RANK + ek;
            const tf_ds_u32x4_t b0 = *reinterpret_cast<const TF_GLOBAL tf_ds_u32x4_t*>(ep);
            const tf_ds_u32x4_t b1 = *reinterpret_cast<const TF_GLOBAL tf_ds_u32x4_t*>(ep + 8);
            f0 = bf16x8_to_f16x8(b0);
            f1 = bf16x8_to_f16x8(b1);
        }
        *reinterpret_cast<tf_ds_u32x4_t*>(&sE[er][ek]) = f0;
        *reinterpret_cast<tf_ds_u32x4_t*>(&sE[er][ek + 8]) = f1;
    }
    tf_ds_lds_sync();

    const int s = blockIdx.y;
    const int col_wg = blockIdx.x * 256;
    const int v_seg = (a.seg0 + s) * a.n_cols;
    const int64_t o_seg = (int64_t)s * a.n_cols;
    const int load_r = lane >> 3;        // 0..3 (4 rows per global_load_b128)
    const int load_c = (lane & 7) * 8;   // 0, 8, ..., 56 (128 B contiguous per row)

    // Each wave processes 2 tiles of 16 columns sequentially: 102 VGPR / 0 scratch (full 2 WGs/CU = 16 waves/CU on gfx1151).
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int c_base = col_wg + wave * 32 + tile * 16;
        if (c_base >= a.n_cols) break;

        tf_f32x8 acc = tf_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
        for (int k0 = 0; k0 < RANK; k0 += BK) {
            // Coalesced 4-row-at-a-time loads of HEAD[c_base..+16, k0..+64] into wave-private sW[wave].
#pragma unroll
            for (int r4 = 0; r4 < 16; r4 += 4) {
                const int cr = c_base + r4 + load_r;
                tf_ds_u32x4_t wv{0, 0, 0, 0};
                if (cr < a.n_cols) {
                    const int64_t v = (int64_t)(v_seg + cr);
                    wv = *reinterpret_cast<const TF_GLOBAL tf_ds_u32x4_t*>(
                        gp<const uint16_t>(a.head) + v * RANK + k0 + load_c);
                }
                *reinterpret_cast<tf_ds_u32x4_t*>(&sW[wave][r4 + load_r][load_c]) = wv;
            }
            // Wave-private LDS sync: wave32 executes in lockstep, no workgroup barrier needed.
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll
            for (int ks = 0; ks < BK / 16; ++ks) {
                const tf_f16x16 ef = frag_f16_lds(&sE[l16][k0 + ks * 16]);
                const tf_f16x16 wf = frag_f16_lds(&sW[wave][l16][ks * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ef, wf, acc);
            }
            asm volatile("" ::: "memory");
        }

        const int c = c_base + l16;
        if (c < a.n_cols) {
            TF_GLOBAL uint16_t* out_base = gp<uint16_t>(a.out) + o_seg + c;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const uint32_t pair_mask = (miss_mask >> (2 * v)) & 3u;
                if (pair_mask == 0u) continue;
                const int r = 2 * v + hi;
                if ((miss_mask >> r) & 1u) {
                    out_base[(int64_t)r * a.o_row] = __half_as_ushort(__float2half_rn(acc[v]));
                }
            }
        }
    }
}

/* OPT-F7: native HIP Markov greedy scoring (replaces Triton _score, 0-bit exact).
 * Grid (ceil(n_cols / 1024), segs, 1), block 256 (4 contiguous cols/thread via 16B LG + 8B BIAS loads). */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_markov_score(tf_ds_aux_markov_score_args a) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int p = s * (int)gridDim.x + t;
    const int c0 = t * 1024 + tid * 4;
    const int id_base = (a.seg0 + s) * a.n_cols + c0;
    const float ninf = -__int_as_float(0x7f800000);
    constexpr int BIG = 1 << 30;

    const bool vec4 = (c0 + 3 < a.n_cols) && ((a.lg & 15ull) == 0ull) && (((a.cache | a.stage) & 7ull) == 0ull) &&
                      (((a.l_seg | a.l_row | a.c_row | a.s_row) & 3ll) == 0ll) && ((a.n_cols & 3) == 0);

    __shared__ float sv[8];
    __shared__ int32_t si[8];

    const int64_t seg_c_off = (int64_t)s * a.n_cols;
    const int64_t seg_l_off = (int64_t)s * a.l_seg;

    for (int r = 0; r < a.n_rows; ++r) {
        const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
        const int32_t slot = gp<const int32_t>(a.slot)[tok];
        const TF_GLOBAL uint16_t* bias = (slot >= 0)
            ? (gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row + seg_c_off)
            : (gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row + seg_c_off);
        const TF_GLOBAL float* lg = gp<const float>(a.lg) + seg_l_off + (int64_t)r * a.l_row;

        float bv = ninf;
        int bi = BIG;
        if (vec4) {
            const tf_ds_f32x4_t lv = *reinterpret_cast<const TF_GLOBAL tf_ds_f32x4_t*>(lg + c0);
            const tf_ds_u32x2_t bp = *reinterpret_cast<const TF_GLOBAL tf_ds_u32x2_t*>(bias + c0);
            const float vals[4] = {
                lv.x + __half2float(__ushort_as_half((uint16_t)(bp.x & 0xFFFFu))),
                lv.y + __half2float(__ushort_as_half((uint16_t)(bp.x >> 16))),
                lv.z + __half2float(__ushort_as_half((uint16_t)(bp.y & 0xFFFFu))),
                lv.w + __half2float(__ushort_as_half((uint16_t)(bp.y >> 16))),
            };
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int id = id_base + u;
                if (better(vals[u], id, bv, bi)) {
                    bv = vals[u];
                    bi = id;
                }
            }
        } else {
            for (int u = 0; u < 4; ++u) {
                const int c = c0 + u;
                if (c < a.n_cols) {
                    const float sc = lg[c] + __half2float(__ushort_as_half(bias[c]));
                    const int id = id_base + u;
                    if (better(sc, id, bv, bi)) {
                        bv = sc;
                        bi = id;
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const int oi = __shfl_down(bi, off, 32);
            if (better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[wave] = bv;
            si[wave] = bi;
        }
        tf_ds_lds_sync();
        if (wave == 0) {
            bv = (lane < 8) ? sv[lane] : ninf;
            bi = (lane < 8) ? si[lane] : BIG;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down(bv, off, 32);
                const int oi = __shfl_down(bi, off, 32);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                gp<float>(a.pv)[(int64_t)r * a.n_part + p] = bv;
                gp<int32_t>(a.pi)[(int64_t)r * a.n_part + p] = bi;
            }
        }
        if (r + 1 < a.n_rows) tf_ds_lds_sync();
    }
}

/* OPT-F7: native HIP Markov step finish (replaces Triton _finish, 0-bit exact). Grid (n_rows, 1, 1), block 128. */
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_markov_finish(tf_ds_aux_markov_finish_args a) {
    const int r = blockIdx.x;
    if (r >= a.n_rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float ninf = -__int_as_float(0x7f800000);
    constexpr int BIG = 1 << 30;

    const TF_GLOBAL float* pv = gp<const float>(a.pv) + (int64_t)r * a.n_part;
    const TF_GLOBAL int32_t* pi = gp<const int32_t>(a.pi) + (int64_t)r * a.n_part;
    float bv = ninf;
    int bi = BIG;
    for (int p = tid; p < a.n_part; p += 128) {
        const float v = pv[p];
        const int i = pi[p];
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    if (lane == 0) {
        sv[wave] = bv;
        si[wave] = bi;
    }
    tf_ds_lds_sync();
    if (wave != 0) return;
    bv = (lane < 4) ? sv[lane] : ninf;
    bi = (lane < 4) ? si[lane] : BIG;
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        if (a.do_send != 0) {
            *reinterpret_cast<TF_GLOBAL tf_ds_f32x4_t*>(gp<float>(a.send_buf) + (int64_t)r * 4) =
                tf_ds_f32x4_t{bv, (float)bi, 0.0f, 0.0f};
        } else {
            gp<int64_t>(a.out)[(int64_t)r * a.o_stride] = (int64_t)bi;
        }
    }
}

/* OPT-F7: native HIP Markov multi-rank pick (replaces Triton _pick, 0-bit exact). Grid (ceil(n_rows/32), 1, 1), block 32. */
extern "C" __global__ __launch_bounds__(32) void tf_ds_aux_markov_pick(tf_ds_aux_markov_pick_args a) {
    const int r = blockIdx.x * 32 + threadIdx.x;
    if (r >= a.n_rows) return;
    const TF_GLOBAL float* g = gp<const float>(a.g);
    float bv = g[(int64_t)r * 4];
    int bi = (int)g[(int64_t)r * 4 + 1];
    for (int w = 1; w < a.world; ++w) {
        const int64_t off = ((int64_t)w * a.n_rows + r) * 4;
        const float v = g[off];
        const int i = (int)g[off + 1];
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    gp<int64_t>(a.out)[(int64_t)r * a.o_stride] = (int64_t)bi;
}
