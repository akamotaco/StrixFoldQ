/* w-tri: the indexer's scores of a prompt chunk for gfx1151 (wave32 WMMA), replacing the Triton _index_score_rows
 * (kernels.py at 222a9c0b) on the prompt path. ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_index_args, abi.h), registered in registry.json.
 *
 * What it computes, for each row r and key t < n (32 index heads of dimension 128):
 *   score[r, t] = sum_h relu(q[r, h] . k[t]) * w[r, h] in fp32 (the head sum in a fixed order: the 8 heads
 *   16 g + 2 i + j of a lane in i order for g = 0 then g = 1, then the lane pair j = 0, 1), -inf at t >= vis[r];
 *   k[t] from the FP4 cache (byte j: element j | element j + 64 << 4; an E8M0 scale per 32 elements), decoded
 *   exactly to bf16; q, w bf16. flags bit 0: the int64 top-k keys (the score's bits in total order above, ~t below,
 *   -0 as +0) instead of fp32 scores; bit 1 (with keys): each 64-key tile's largest key into tmax [rows, nt].
 *   A key tile wholly at or past every row's visible count is written without its dots (all -inf).
 * Work: a workgroup a group of 8 rows and a range of the key tiles (grid y splits the tiles: few rows still fill the
 * GPU), each tile of 64 in turn (read and decoded once for the 8 rows, staged into one of two LDS buffers while the
 * other is in use: one barrier per tile); wave w: row w, all 32 heads, its Q fragments in registers (two 16-head
 * halves sharing each key fragment); Q K^T by WMMA.
 * A row's results depend on its own inputs only (row invariance), never on the row group or the split. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int IH = 32, ID = 128, RT = 8, NT = 64, KPAD = ID + 8;

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { tf_ds_lds_sync(); }

__device__ inline float e2m1(uint32_t c) { return tf_ds_e2m1_decode(c); }

// bf16 bits of a float whose low 16 bits are zero (an E2M1 value times a power of two), by truncation
__device__ inline uint32_t bf16_exact(float v) { return __float_as_uint(v) >> 16; }

// Pre-scaled 8-entry bf16 byte LUT for 2 <= e <= 252: for each E2M1 magnitude m in 0..7,
// bf16(e2m1(m) * 2^(e - 127)) has high byte hb[m] = (e + exp_off[m]) >> 1 (0 for m=0) and low byte
// lb[m] = (((e + exp_off[m]) & 1) << 7) | (is_1_5[m] ? 0x40 : 0) (0 for m=0). Computed once per 32-element quarter.
struct Fp4Lut {
    uint32_t hb_lo, hb_hi, lb_lo, lb_hi;
};

__device__ inline Fp4Lut make_fp4_lut(uint32_t e) {
    const uint32_t em = (e - 1u) >> 1;
    const uint32_t e0 = e >> 1;
    const uint32_t e1 = em + 1u;
    const uint32_t e2 = e0 + 1u;
    const bool odd = (e & 1u) != 0u;
    return {
        (e0 << 24) | (e0 << 16) | (em << 8),
        (e2 << 24) | (e2 << 16) | (e1 << 8) | e1,
        odd ? 0xC0800000u : 0x40008000u,
        odd ? 0xC0804000u : 0x4000C080u,
    };
}

// Four E2M1 codes (low nibbles of c's bytes) times 2^(e - 127) for 2 <= e <= 252 as two words of bf16 pairs
// (0-bit exact to bf16(e2m1 * 2^(e - 127)), verified exhaustively across all 251 scales x 16 nibbles = 4,016 pairs).
__device__ inline void fp4x4_lut(uint32_t c, const Fp4Lut& lut, uint32_t& lo, uint32_t& hi) {
    const uint32_t m = c & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(lut.hb_hi, lut.hb_lo, m) | ((c & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(lut.lb_hi, lut.lb_lo, m);
    lo = __builtin_amdgcn_perm(hb, lb, 0x05010400u);
    hi = __builtin_amdgcn_perm(hb, lb, 0x07030602u);
}

// Cross-half-wave (XOR 16) f32 exchange via 1-cycle zero-LDS permlanex16 (replaces ds_bpermute + lgkmcnt(0)).
__device__ inline float shfl_xor16_f32(float v) {
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, false, false));
}

// Single-instruction IEEE ReLU: 0-bit identical to fmaxf(x, 0.f) for WMMA f32 accumulators (avoids sNaN canonicalize v_max(x,x)).
__device__ inline float vmax0_f32(float x) {
    float r;
    asm("v_max_f32 %0, 0, %1" : "=v"(r) : "v"(x));
    return r;
}

template <class P> __device__ inline tf_bf16x16 frag(const P* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline tf_bf16x16 frag_g(const TF_GLOBAL __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// topk_indices' unsigned ordered score word (high 32 bits of score_key ^ SIGN_BIT) for 32-bit in-tile comparison
__device__ inline uint32_t score_ord_u(float s) {
    uint32_t bits = __float_as_uint(s);
    if (s == 0.f) bits = 0u;                                   // -0 as +0 (score + 0.0)
    const int32_t sb = (int32_t)bits;
    return (uint32_t)(sb < 0 ? (sb ^ 0x7FFFFFFF) : sb) ^ 0x80000000u;
}

// topk_indices' int64 key of score s at column t
__device__ inline int64_t score_key(float s, int64_t t) {
    return tf_ds_score_key_i64(s, static_cast<int32_t>(t));
}

template <int M>
__device__ inline int64_t dpp_xor_i64(int64_t v) {
    uint32_t lo = (uint32_t)(uint64_t)v;
    uint32_t hi = (uint32_t)((uint64_t)v >> 32);
    lo = __builtin_amdgcn_update_dpp(0u, lo, 0x160 | M, 0xF, 0xF, false);
    hi = __builtin_amdgcn_update_dpp(0u, hi, 0x160 | M, 0xF, 0xF, false);
    return (int64_t)(((uint64_t)hi << 32) | lo);
}

template <int M>
__device__ inline int64_t swz_xor_i64(int64_t v) {
    uint32_t lo = (uint32_t)(uint64_t)v;
    uint32_t hi = (uint32_t)((uint64_t)v >> 32);
    constexpr int pat = (M << 10) | 0x1F;
    lo = __builtin_amdgcn_ds_swizzle(lo, pat);
    hi = __builtin_amdgcn_ds_swizzle(hi, pat);
    return (int64_t)(((uint64_t)hi << 32) | lo);
}

// 16-lane tile-max int64 reduction via 1-cycle DPP (XOR 1,2) + ds_swizzle (XOR 4,8), replacing 4x ds_bpermute.
__device__ inline int64_t max16_i64(int64_t best) {
    const int64_t o1 = dpp_xor_i64<1>(best);
    best = o1 > best ? o1 : best;
    const int64_t o2 = dpp_xor_i64<2>(best);
    best = o2 > best ? o2 : best;
    const int64_t o4 = swz_xor_i64<4>(best);
    best = o4 > best ? o4 : best;
    const int64_t o8 = swz_xor_i64<8>(best);
    return o8 > best ? o8 : best;
}

// One staged key quarter of this thread: key t / 4, elements 32 (t % 4) .. + 32 (2 x 16 code bytes, one scale)
struct Quarter {
    tf_u32x4 c0, c1;
    uint32_t scale;
};

// Shared FP4 E2M1 + E8M0 quarter decoder into double-buffered LDS kc[b][sk][sq * 32] (used by index_rows & index_dec).
// Streams 4 VGPRs per ds_store_b128 (instead of buffering 16 VGPRs) and keeps the rare extreme-scale fallback un-unrolled
// so index_rows drops from 247 VGPRs (5 waves/SIMD) to 219 VGPRs (6 waves/SIMD = 3 WGs/WGP) with 0 scratch.
__device__ inline void stage_quarter(const Quarter& cur, __bf16 kc[2][NT][KPAD], int b, int sk, int sq) {
    const bool upper = sq >= 2;
    tf_u32x4* dst = reinterpret_cast<tf_u32x4*>(&kc[b][sk][sq * 32]);
    const int e = (int)cur.scale;
    if (__builtin_expect(e >= 2 && e <= 252, 1)) {
        const Fp4Lut lut = make_fp4_lut(cur.scale);
        uint32_t w0, w1, w2, w3;
        fp4x4_lut(upper ? cur.c0.x >> 4 : cur.c0.x, lut, w0, w1);
        fp4x4_lut(upper ? cur.c0.y >> 4 : cur.c0.y, lut, w2, w3);
        dst[0] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c0.z >> 4 : cur.c0.z, lut, w0, w1);
        fp4x4_lut(upper ? cur.c0.w >> 4 : cur.c0.w, lut, w2, w3);
        dst[1] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c1.x >> 4 : cur.c1.x, lut, w0, w1);
        fp4x4_lut(upper ? cur.c1.y >> 4 : cur.c1.y, lut, w2, w3);
        dst[2] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c1.z >> 4 : cur.c1.z, lut, w0, w1);
        fp4x4_lut(upper ? cur.c1.w >> 4 : cur.c1.w, lut, w2, w3);
        dst[3] = tf_u32x4{w0, w1, w2, w3};
    } else {
        const float sc = __uint_as_float(cur.scale << 23);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
#pragma nounroll
        for (int iw = 0; iw < 8; ++iw) {
            const uint32_t word = (iw < 4) ? ((iw < 2) ? (iw == 0 ? cur.c0.x : cur.c0.y) : (iw == 2 ? cur.c0.z : cur.c0.w))
                                           : ((iw < 6) ? (iw == 4 ? cur.c1.x : cur.c1.y) : (iw == 6 ? cur.c1.z : cur.c1.w));
            const uint32_t b0 = word & 0xFFu, b1 = (word >> 8) & 0xFFu;
            const uint32_t b2 = (word >> 16) & 0xFFu, b3 = (word >> 24) & 0xFFu;
            dst32[2 * iw]     = bf16_exact(e2m1(upper ? b0 >> 4 : b0 & 15u) * sc) |
                                (bf16_exact(e2m1(upper ? b1 >> 4 : b1 & 15u) * sc) << 16);
            dst32[2 * iw + 1] = bf16_exact(e2m1(upper ? b2 >> 4 : b2 & 15u) * sc) |
                                (bf16_exact(e2m1(upper ? b3 >> 4 : b3 & 15u) * sc) << 16);
        }
    }
}
// XOR-swizzled 16-bf16 fragment load from exact 256B LDS row (16 x 16B chunks, c_swz = c ^ (r & 7)): 0 bank conflicts!
__device__ inline tf_bf16x16 frag_swz(const __bf16* row_ptr, int r, int ks) {
    const int sw = r & 7;
    const tf_u32x4* chunks = reinterpret_cast<const tf_u32x4*>(row_ptr);
    const tf_u32x4 lo = chunks[(2 * ks) ^ sw];
    const tf_u32x4 hi = chunks[(2 * ks + 1) ^ sw];
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// XOR-swizzled FP4 quarter decoder into exact 32,768 B double-buffered LDS kc[2][NT][ID] (4 WGs/WGP!).
__device__ inline void stage_quarter_swz(const Quarter& cur, __bf16 kc[2][NT][ID], int b, int sk, int sq) {
    const bool upper = sq >= 2;
    tf_u32x4* row_chunks = reinterpret_cast<tf_u32x4*>(&kc[b][sk][0]);
    const int sw = sk & 7;
    const int c0 = sq * 4;
    const int e = (int)cur.scale;
    if (__builtin_expect(e >= 2 && e <= 252, 1)) {
        const Fp4Lut lut = make_fp4_lut(cur.scale);
        uint32_t w0, w1, w2, w3;
        fp4x4_lut(upper ? cur.c0.x >> 4 : cur.c0.x, lut, w0, w1);
        fp4x4_lut(upper ? cur.c0.y >> 4 : cur.c0.y, lut, w2, w3);
        row_chunks[(c0 + 0) ^ sw] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c0.z >> 4 : cur.c0.z, lut, w0, w1);
        fp4x4_lut(upper ? cur.c0.w >> 4 : cur.c0.w, lut, w2, w3);
        row_chunks[(c0 + 1) ^ sw] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c1.x >> 4 : cur.c1.x, lut, w0, w1);
        fp4x4_lut(upper ? cur.c1.y >> 4 : cur.c1.y, lut, w2, w3);
        row_chunks[(c0 + 2) ^ sw] = tf_u32x4{w0, w1, w2, w3};
        fp4x4_lut(upper ? cur.c1.z >> 4 : cur.c1.z, lut, w0, w1);
        fp4x4_lut(upper ? cur.c1.w >> 4 : cur.c1.w, lut, w2, w3);
        row_chunks[(c0 + 3) ^ sw] = tf_u32x4{w0, w1, w2, w3};
    } else {
        const float sc = __uint_as_float(cur.scale << 23);
#pragma nounroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t word0 = (u < 2) ? (u == 0 ? cur.c0.x : cur.c0.z) : (u == 2 ? cur.c1.x : cur.c1.z);
            const uint32_t word1 = (u < 2) ? (u == 0 ? cur.c0.y : cur.c0.w) : (u == 2 ? cur.c1.y : cur.c1.w);
            const uint32_t a0 = word0 & 0xFFu, a1 = (word0 >> 8) & 0xFFu, a2 = (word0 >> 16) & 0xFFu, a3 = (word0 >> 24) & 0xFFu;
            const uint32_t b0 = word1 & 0xFFu, b1 = (word1 >> 8) & 0xFFu, b2 = (word1 >> 16) & 0xFFu, b3 = (word1 >> 24) & 0xFFu;
            const uint32_t r0 = bf16_exact(e2m1(upper ? a0 >> 4 : a0 & 15u) * sc) | (bf16_exact(e2m1(upper ? a1 >> 4 : a1 & 15u) * sc) << 16);
            const uint32_t r1 = bf16_exact(e2m1(upper ? a2 >> 4 : a2 & 15u) * sc) | (bf16_exact(e2m1(upper ? a3 >> 4 : a3 & 15u) * sc) << 16);
            const uint32_t r2 = bf16_exact(e2m1(upper ? b0 >> 4 : b0 & 15u) * sc) | (bf16_exact(e2m1(upper ? b1 >> 4 : b1 & 15u) * sc) << 16);
            const uint32_t r3 = bf16_exact(e2m1(upper ? b2 >> 4 : b2 & 15u) * sc) | (bf16_exact(e2m1(upper ? b3 >> 4 : b3 & 15u) * sc) << 16);
            row_chunks[(c0 + u) ^ sw] = tf_u32x4{r0, r1, r2, r3};
        }
    }
}
}  // namespace

// 8 rows x 64 keys per step: 8 waves (row w = wave w), 32 lanes (l16: 16 keys, hi: heads 2 i + hi).
// KEYS_TMAX = true specializes the hot prefill flags==3 (int64 keys + tmax) path at compile time (219 VGPRs, 6 waves/SIMD).
// POOLED = true (Phase 9C P2) checks all 8 rows x 8 blocks in 2 coalesced u8 loads + 2 __ballots, skipping
// masked-out 64-key tiles (FP4 load + decode + barrier) and 16-key subtiles (16 WMMAs) with wave-uniform SGPR masks.
// Stores to a.out are nontemporal (ch.keys is up to ~133 MiB, >4x MALL), avoiding RFO and preserving K in MALL;
// a.tmax stays cached (~2 MiB, immediately read by aux_topk_i64).
template <bool POOLED, bool KEYS_TMAX, bool ALLOW_KEYS = true>
__device__ __forceinline__ void index_rows_body(tf_ds_aux_index_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[2][NT][KPAD];   // two key tiles, bf16, rows padded (2 x 17 KB)
    __shared__ float w_s[RT][IH];                                      // POOLED: head weights in LDS (-16 VGPRs, 1 KB)

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * RT, row = r0 + w;
    const bool live = row < a.rows;
    const bool keys = KEYS_TMAX ? true : (ALLOW_KEYS ? ((a.flags & 1) != 0) : false);
    const bool tmax_on = KEYS_TMAX ? true : (ALLOW_KEYS ? ((a.flags & 2) != 0) : false);
    const int n = a.n, nt = a.nt, pool_ms = a.pool_ms, cb = a.cb;

    // this wave's Q fragments (row, head 16 g + l16, 8 k-steps) and head weights (head 16 g + 2 i + hi).
    // POOLED stages w into w_s[RT][IH] in LDS (-16 VGPRs, 0-bit exact, guarantees 0 spills).
    tf_bf16x16 qf[2][8];
    float wv[2][8];
    int64_t vis = 0;
    if constexpr (POOLED) {
        w_s[w][lane] = live ? __uint_as_float((uint32_t)gp<const uint16_t>(a.w)[(int64_t)row * IH + lane] << 16) : 0.f;
    }
    if (live) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + ((int64_t)row * IH + g * 16 + l16) * ID;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) qf[g][ks] = frag_g(q + ks * 16);
            if constexpr (!POOLED) {
                const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH + g * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) wv[g][i] = __uint_as_float((uint32_t)wr[2 * i + hi] << 16);
            }
        }
        vis = gp<const int64_t>(a.vis)[row];
    }
    // the group's largest visible count: tiles at or past it hold -inf for every row of the group
    int64_t vmax = 0;
#pragma unroll
    for (int i = 0; i < RT; ++i)
        if (r0 + i < a.rows) {
            const int64_t v = gp<const int64_t>(a.vis)[r0 + i];
            vmax = v > vmax ? v : vmax;
        }
    const int live_tiles = (int)((vmax + NT - 1) / NT) < nt ? (int)((vmax + NT - 1) / NT) : nt;

    // Phase 9C (P2): Check all 8 rows x 8 blocks (64 keys) of tile kt in 2 coalesced u8 loads + 2 __ballots.
    // Every wave gets identical wave-uniform SGPRs (lo32 for rows 0..3, hi32 for rows 4..7). cb is a power of 2 >= 8.
    const int cb_sh = POOLED ? (__ffs(cb) - 1) : 3;
    auto load_tile_masks = [&](int kt, uint32_t& my_mask) -> bool {
        if constexpr (!POOLED) {
            my_mask = 0xFFu;
            return true;
        } else {
            const int r_sub = lane >> 3;
            const int blk = lane & 7;
            const int t_blk = kt * NT + blk * 8;
            const bool in_n = (t_blk < n);
            const int row0 = r0 + r_sub;
            const int row1 = r0 + r_sub + 4;
            const int b_idx = t_blk >> cb_sh;
            bool ok0 = false, ok1 = false;
            if (in_n && row0 < a.rows) ok0 = gp<const uint8_t>(a.pool)[(int64_t)row0 * pool_ms + b_idx] != 0;
            if (in_n && row1 < a.rows) ok1 = gp<const uint8_t>(a.pool)[(int64_t)row1 * pool_ms + b_idx] != 0;
            const uint32_t lo32 = (uint32_t)__ballot(ok0);
            const uint32_t hi32 = (uint32_t)__ballot(ok1);
            my_mask = ((w < 4 ? (lo32 >> (w * 8)) : (hi32 >> ((w - 4) * 8))) & 0xFFu);
            return (lo32 | hi32) != 0u;
        }
    };

    const int sk = tid >> 2, sq = tid & 3;                    // the staged key and quarter of this thread
    auto load = [&](int kt, Quarter& qd) {
        const int64_t t = (int64_t)kt * NT + sk;
        if (t >= n) {
            qd.c0 = qd.c1 = tf_u32x4{0, 0, 0, 0};
            qd.scale = 0;
            return;
        }
        const TF_GLOBAL tf_u32x4* cp = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const uint8_t>(a.k) + t * (ID / 2) + (sq & 1) * 32);
        qd.c0 = cp[0];
        qd.c1 = cp[1];
        qd.scale = gp<const uint8_t>(a.ks)[t * (ID / 32) + sq];
    };
    // decode a staged quarter exactly to bf16 into buffer b
    auto stage = [&](const Quarter& cur, int b) { stage_quarter(cur, kc, b, sk, sq); };

    Quarter nxt;
    // this workgroup's key tiles tb .. te - 1: split blockIdx.y of gridDim.y (a chunk of few rows spreads its keys over
    // more workgroups; a key's results do not depend on the split); tiles tb .. le - 1 hold visible keys
    const int per = (nt + (int)gridDim.y - 1) / (int)gridDim.y, tb = (int)blockIdx.y * per;
    const int te = tb + per < nt ? tb + per : nt, le = live_tiles < te ? live_tiles : te;

    TF_GLOBAL int64_t* out64 = gp<int64_t>(a.out) + (int64_t)row * n;
    TF_GLOBAL float* out32 = gp<float>(a.out) + (int64_t)row * n;

    if constexpr (!POOLED) {
        if (tb < le) {
            load(tb, nxt);
            stage(nxt, 0);
            if (tb + 1 < le) load(tb + 1, nxt);
        }
        lds_sync();

        for (int kt = tb; kt < te; ++kt) {
            const int64_t t0 = (int64_t)kt * NT;
            if (kt >= le) {
                if (live) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t t = t0 + j * 16 + l16;
                        if (hi == 0 && t < n) {
                            if (keys) __builtin_nontemporal_store(score_key(-__builtin_inff(), t), out64 + t);
                            else __builtin_nontemporal_store(-__builtin_inff(), out32 + t);
                        }
                    }
                    if (keys && tmax_on && lane == 0)
                        gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
                }
                continue;
            }
            const int b = (kt - tb) & 1;
            if (live) {
                int64_t best = INT64_MIN;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tf_f32x8 acc0 = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const tf_bf16x16 kf = frag(&kc[b][j * 16 + l16][ks * 16]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc1);
                    }
                    float s = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) s += vmax0_f32(acc0[i]) * wv[0][i];
#pragma unroll
                    for (int i = 0; i < 8; ++i) s += vmax0_f32(acc1[i]) * wv[1][i];
                    s += shfl_xor16_f32(s);
                    const int64_t t = t0 + j * 16 + l16;
                    if (t >= vis) s = -__builtin_inff();
                    if (t < n) {
                        if (keys) {
                            const int64_t key = score_key(s, t);
                            if (hi == 0) __builtin_nontemporal_store(key, out64 + t);
                            best = key > best ? key : best;
                        } else if (hi == 0) {
                            __builtin_nontemporal_store(s, out32 + t);
                        }
                    }
                }
                if (keys && tmax_on) {
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const int64_t other = __shfl_xor(best, o, 32);
                        best = other > best ? other : best;
                    }
                    if (lane == 0) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
                }
            }
            if (kt + 1 < le) {
                stage(nxt, b ^ 1);
                if (kt + 2 < le) load(kt + 2, nxt);
            }
            lds_sync();
        }
        return;
    }

    auto next_active = [&](int from_kt, uint32_t& out_mask) -> int {
        for (int k = from_kt; k < le; ++k) {
            uint32_t m = 0u;
            if (load_tile_masks(k, m)) {
                out_mask = m;
                return k;
            }
        }
        out_mask = 0u;
        return le;
    };
    uint32_t act0_mask = 0u, act1_mask = 0u;
    int act0 = next_active(tb, act0_mask);
    int act1 = (act0 < le) ? next_active(act0 + 1, act1_mask) : le;
    int act_buf = 0;
    if (act0 < le) {
        load(act0, nxt);
        stage(nxt, 0);
        if (act1 < le) load(act1, nxt);
    }
    lds_sync();

    for (int kt = tb; kt < te; ++kt) {
        const int64_t t0 = (int64_t)kt * NT;
        if (kt != act0) {
            if (live) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t t = t0 + j * 16 + l16;
                    if (hi == 0 && t < n) {
                        if (keys) __builtin_nontemporal_store(score_key(-__builtin_inff(), t), out64 + t);
                        else __builtin_nontemporal_store(-__builtin_inff(), out32 + t);
                    }
                }
                if (keys && tmax_on && lane == 0)
                    gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
            }
            continue;
        }
        const int b = act_buf;
        if (live) {
            const uint32_t rmask = act0_mask;
            int64_t best = INT64_MIN;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t t = t0 + j * 16 + l16;
                if ((rmask & (3u << (2 * j))) == 0u) {
                    if (t < n) {
                        if (keys) {
                            const int64_t key = score_key(-__builtin_inff(), t);
                            if (hi == 0) __builtin_nontemporal_store(key, out64 + t);
                            best = key > best ? key : best;
                        } else if (hi == 0) {
                            __builtin_nontemporal_store(-__builtin_inff(), out32 + t);
                        }
                    }
                    continue;
                }
                tf_f32x8 acc0 = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const tf_bf16x16 kf = frag(&kc[b][j * 16 + l16][ks * 16]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc1);
                }
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s += vmax0_f32(acc0[i]) * w_s[w][2 * i + hi];
#pragma unroll
                for (int i = 0; i < 8; ++i) s += vmax0_f32(acc1[i]) * w_s[w][16 + 2 * i + hi];
                s += shfl_xor16_f32(s);
                if (t >= vis || (((rmask >> (2 * j + (l16 >> 3))) & 1u) == 0u)) s = -__builtin_inff();
                if (t < n) {
                    if (keys) {
                        const int64_t key = score_key(s, t);
                        if (hi == 0) __builtin_nontemporal_store(key, out64 + t);
                        best = key > best ? key : best;
                    } else if (hi == 0) {
                        __builtin_nontemporal_store(s, out32 + t);
                    }
                }
            }
            if (keys && tmax_on) {
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const int64_t other = __shfl_xor(best, o, 32);
                    best = other > best ? other : best;
                }
                if (lane == 0) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
            }
        }
        if (act1 < le) {
            stage(nxt, act_buf ^ 1);
            uint32_t act2_mask = 0u;
            const int act2 = next_active(act1 + 1, act2_mask);
            if (act2 < le) load(act2, nxt);
            act0 = act1;
            act0_mask = act1_mask;
            act1 = act2;
            act1_mask = act2_mask;
            act_buf ^= 1;
        } else {
            act0 = le;
        }
        lds_sync();
    }
}

// Long-context fp32-scores + int64-tmax specialization (aux.index_rows_st): writes 4B fp32 scores (halving ch.keys DRAM
// writes and doubling row-block size rb with zero extra VRAM) while producing 0-bit identical int64 tmax[rows, nt]
// for aux.topk_pruned_f32. Wave 4C: exact 32,768 B XOR-swizzled LDS (4 WGs/WGP) + packed bf16 head weights wvp[2][4]
// (-8 VGPRs, 0-bit exact) + hoisted vmax + int32 lim -> <=192 VGPRs (8 waves/SIMD, +33% occupancy, 0 spills!).
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
void tf_ds_aux_index_rows_st_h32_d128(tf_ds_aux_index_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[2][NT][ID];
    const int tid = threadIdx.x;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * RT;
    const int row = __builtin_amdgcn_readfirstlane(r0 + w);
    const bool live = row < a.rows;
    const int n = a.n, nt = a.nt;

    int64_t vmax = 0;
#pragma unroll
    for (int i = 0; i < RT; ++i)
        if (r0 + i < a.rows) {
            const int64_t v = gp<const int64_t>(a.vis)[r0 + i];
            vmax = v > vmax ? v : vmax;
        }
    const int live_tiles = (int)((vmax + NT - 1) / NT) < nt ? (int)((vmax + NT - 1) / NT) : nt;

    tf_bf16x16 qf[2][8];
    uint32_t w_sgpr[2][8];
    int32_t vis32 = 0;
    if (live) {
        const TF_GLOBAL uint32_t* wr32 = reinterpret_cast<const TF_GLOBAL uint32_t*>(
            gp<const uint16_t>(a.w) + (int64_t)row * IH);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + ((int64_t)row * IH + g * 16 + l16) * ID;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) qf[g][ks] = frag_g(q + ks * 16);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                w_sgpr[g][i] = __builtin_amdgcn_readfirstlane(wr32[g * 8 + i]);
        }
        const int64_t vis64 = gp<const int64_t>(a.vis)[row];
        vis32 = __builtin_amdgcn_readfirstlane((vis64 > (int64_t)n) ? n : ((vis64 < 0) ? 0 : (int32_t)vis64));
    }

    const int sk = tid >> 2, sq = tid & 3;
    auto load = [&](int kt, Quarter& qd) {
        const int64_t t = (int64_t)kt * NT + sk;
        if (t >= n) {
            qd.c0 = qd.c1 = tf_u32x4{0, 0, 0, 0};
            qd.scale = 0;
            return;
        }
        const TF_GLOBAL tf_u32x4* cp = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const uint8_t>(a.k) + t * (ID / 2) + (sq & 1) * 32);
        qd.c0 = cp[0];
        qd.c1 = cp[1];
        qd.scale = gp<const uint8_t>(a.ks)[t * (ID / 32) + sq];
    };
    auto stage = [&](const Quarter& cur, int b) { stage_quarter_swz(cur, kc, b, sk, sq); };

    const int per = (nt + (int)gridDim.y - 1) / (int)gridDim.y, tb = (int)blockIdx.y * per;
    const int te = tb + per < nt ? tb + per : nt, le = live_tiles < te ? live_tiles : te;
    TF_GLOBAL float* out32 = gp<float>(a.out) + (int64_t)row * n;
    TF_GLOBAL int64_t* tmax_row = gp<int64_t>(a.tmax) + (int64_t)row * nt;
    const int32_t lim = vis32;

    if (tb < le) {
        Quarter cur;
        load(tb, cur);
        stage(cur, 0);
    }
    lds_sync();

    for (int kt = tb; kt < te; ++kt) {
        const int32_t t0 = kt * NT;
        if (kt >= le) {
            if (live) {
                TF_GLOBAL float* ob = out32 + (int64_t)t0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t t = t0 + j * 16 + l16;
                    if (hi == 0 && t < n) __builtin_nontemporal_store(-__builtin_inff(), ob + j * 16 + l16);
                }
                if (lane == 0) tmax_row[kt] = score_key(-__builtin_inff(), (int64_t)t0);
            }
            continue;
        }
        const int b = (kt - tb) & 1;
        if (live) {
            TF_GLOBAL float* ob = out32 + (int64_t)t0;
            const bool full = (t0 + NT <= lim);
            uint32_t best_ord = 0u, best_invt = 0u;
            bool has_any = false;
#pragma clang loop unroll(disable)
            for (int j = 0; j < 4; ++j) {
                const int kr = j * 16 + l16;
                const __bf16* kp = &kc[b][kr][0];
                // Sequential g=0 then g=1 + SGPR head weights + sched_barrier caps VGPRs <=192 (8w/SIMD, 0 spills, 0-bit exact!).
                float s = 0.f;
                {
                    tf_f32x8 acc = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const tf_bf16x16 kf = frag_swz(kp, kr, ks);
                        __builtin_amdgcn_sched_barrier(0);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc);
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t wp = w_sgpr[0][i];
                        asm volatile("" : "+s"(wp));
                        const float wv = __uint_as_float(hi ? (wp & 0xFFFF0000u) : (wp << 16));
                        s += vmax0_f32(acc[i]) * wv;
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    tf_f32x8 acc = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const tf_bf16x16 kf = frag_swz(kp, kr, ks);
                        __builtin_amdgcn_sched_barrier(0);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc);
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t wp = w_sgpr[1][i];
                        asm volatile("" : "+s"(wp));
                        const float wv = __uint_as_float(hi ? (wp & 0xFFFF0000u) : (wp << 16));
                        s += vmax0_f32(acc[i]) * wv;
                    }
                }
                s += shfl_xor16_f32(s);
                const int off = j * 16 + l16;
                if (__builtin_expect(full, 1)) {
                    if (hi == 0) __builtin_nontemporal_store(s, ob + off);
                    const uint32_t ord = score_ord_u(s);
                    if (!has_any || ord > best_ord) {
                        best_ord = ord;
                        best_invt = ~((uint32_t)t0 + (uint32_t)off);
                        has_any = true;
                    }
                } else {
                    const int32_t t = t0 + off;
                    if (t >= vis32) s = -__builtin_inff();
                    if (t < n) {
                        if (hi == 0) __builtin_nontemporal_store(s, ob + off);
                        const uint32_t ord = score_ord_u(s);
                        if (!has_any || ord > best_ord) {
                            best_ord = ord;
                            best_invt = ~(uint32_t)t;
                            has_any = true;
                        }
                    }
                }
            }
            const int64_t best = max16_i64(has_any ? (int64_t)(((uint64_t)(best_ord ^ 0x80000000u) << 32) | (uint64_t)best_invt) : INT64_MIN);
            if (lane == 0) tmax_row[kt] = best;
        }
        if (kt + 1 < le) {
            Quarter nxt;
            load(kt + 1, nxt);
            stage(nxt, b ^ 1);
            lds_sync();
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_rows_h32_d128(tf_ds_aux_index_args a) {
    index_rows_body<false, false>(a);
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_rows_kt_h32_d128(tf_ds_aux_index_args a) {
    index_rows_body<false, true>(a);
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_rows_pooled_h32_d128(tf_ds_aux_index_args a) {
    index_rows_body<true, false, false>(a);
}

/* Phase 8C: Native HIP decode indexer for gfx1151 (wave32 WMMA, 0 scratch), reusing fp4x4_e8/score_key above.
 * Replaces Triton _index_score (base, cand mask, tmax, dead_pad) and _index_score_cand (flags bit 5).
 * Single-buffered kc[NT][KPAD] + s_half[NT] keeps LDS at 17,696 B (<= 32 KiB -> 2 WGs/CU = 50% occ vs 25%) while
 * overlapping register load(kt + 2, nxt) with WMMA and requiring zero extra barriers when tmax_on is set.
 * 8 waves = 2 head-halves (g=0,1) x 4 key subtiles of 16 (64 keys/tile). Grid (rows, splits, 1), block 256. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_dec_h32_d128(tf_ds_aux_index_dec_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[1][NT][KPAD];
    __shared__ float s_half[NT];
    __shared__ int64_t s_tmax[4];

    const int row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int g = w >> 2;   // 0 or 1 (16 heads each)
    const int j = w & 3;    // 0..3 (16 keys each)
    const bool keys = (a.flags & 1) != 0, tmax_on = (a.flags & 2) != 0, has_base = (a.flags & 4) != 0;
    const bool has_cand = (a.flags & 8) != 0, dead_pad = (a.flags & 16) != 0, cand_blks = (a.flags & 32) != 0;

    const int n = a.n, nout = a.nout, nt = a.nt, cs = a.cs, cb = a.cb;
    const bool cb_pow2 = (cb > 0) && ((cb & (cb - 1)) == 0);
    const int cb_sh = cb_pow2 ? (__ffs(cb) - 1) : 0;
    const int64_t cb_mask = static_cast<int64_t>(cb - 1);
    const int64_t vis = gp<const int64_t>(a.vis)[row];
    const int64_t kb = has_base ? gp<const int64_t>(a.kb)[row] : 0;

    tf_bf16x16 qf[8];
    float wv[8];
    {
        const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + ((int64_t)row * IH + g * 16 + l16) * ID;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qf[ks] = frag_g(q + ks * 16);
        const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = __uint_as_float((uint32_t)wr[2 * i + hi] << 16);
    }

    const int total_nt = cand_blks ? ((nout + NT - 1) / NT) : nt;
    const int per = (total_nt + (int)gridDim.y - 1) / (int)gridDim.y;
    const int tb = (int)blockIdx.y * per;
    const int te = (tb + per < total_nt) ? (tb + per) : total_nt;
    const int live_tiles = cand_blks ? total_nt : (vis <= 0 ? 0 : (int)((vis + NT - 1) / NT));
    const int le = (live_tiles < te) ? live_tiles : te;

    const int sk = tid >> 2, sq = tid & 3;
    auto load = [&](int kt, Quarter& qd) {
        const int64_t pos_j = (int64_t)kt * NT + sk;
        int64_t t = pos_j;
        bool ok = false;
        if (cand_blks) {
            if (pos_j < nout) {
                const int64_t b_idx = cb_pow2 ? (pos_j >> cb_sh) : (pos_j / cb);
                const int64_t b_rem = cb_pow2 ? (pos_j & cb_mask) : (pos_j % cb);
                const int32_t blk = gp<const int32_t>(a.cand)[(int64_t)row * cs + b_idx];
                if (blk >= 0) {
                    t = (int64_t)blk * cb + b_rem;
                    ok = (t < n) && (t < vis);
                }
            }
        } else {
            ok = (t < n) && (t < vis);
        }
        if (!ok) {
            qd.c0 = qd.c1 = tf_u32x4{0, 0, 0, 0};
            qd.scale = 0;
            return;
        }
        const int64_t phys = kb + t;
        const TF_GLOBAL tf_u32x4* cp = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const uint8_t>(a.k) + phys * (ID / 2) + (sq & 1) * 32);
        qd.c0 = cp[0];
        qd.c1 = cp[1];
        qd.scale = gp<const uint8_t>(a.ks)[phys * (ID / 32) + sq];
    };
    auto stage = [&](const Quarter& cur, int b) { stage_quarter(cur, kc, b, sk, sq); };

    Quarter nxt;
    if (tb < le) {
        load(tb, nxt);
        stage(nxt, 0);
        if (tb + 1 < le) load(tb + 1, nxt);
    }
    lds_sync();

    for (int kt = tb; kt < te; ++kt) {
        const int64_t t0 = (int64_t)kt * NT;
        if (!cand_blks && kt >= live_tiles) {
            if (dead_pad) {
                if (tid == 0 && tmax_on) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = INT64_MIN;
            } else {
                if (g == 0 && hi == 0) {
                    const int64_t t = t0 + j * 16 + l16;
                    if (t < n) {
                        if (keys) gp<int64_t>(a.out)[(int64_t)row * n + t] = score_key(-__builtin_inff(), t);
                        else gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
                    }
                }
                if (tid == 0 && tmax_on) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
            }
            continue;
        }
        tf_f32x8 acc = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const tf_bf16x16 kf = frag(&kc[0][j * 16 + l16][ks * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[ks], kf, acc);
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += vmax0_f32(acc[i]) * wv[i];
        s += shfl_xor16_f32(s);
        if (g == 1 && hi == 0) s_half[j * 16 + l16] = s;
        lds_sync();

        if (g == 0 && hi == 0) {
            float sc = s + s_half[j * 16 + l16];
            const int64_t pos_j = t0 + j * 16 + l16;
            if (cand_blks) {
                if (pos_j < nout) {
                    const int64_t b_idx = cb_pow2 ? (pos_j >> cb_sh) : (pos_j / cb);
                    const int64_t b_rem = cb_pow2 ? (pos_j & cb_mask) : (pos_j % cb);
                    const int32_t blk = gp<const int32_t>(a.cand)[(int64_t)row * cs + b_idx];
                    const int64_t t = (int64_t)blk * cb + b_rem;
                    const bool ok = (blk >= 0) && (t < n);
                    if (!ok) {
                        gp<int64_t>(a.out)[(int64_t)row * nout + pos_j] = INT64_MIN;
                    } else {
                        if (t >= vis) sc = -__builtin_inff();
                        gp<int64_t>(a.out)[(int64_t)row * nout + pos_j] = score_key(sc, t);
                    }
                }
            } else {
                const int64_t t = pos_j;
                if (t >= vis) sc = -__builtin_inff();
                if (has_cand && t < n) {
                    const int64_t c_idx = cb_pow2 ? (t >> cb_sh) : (t / cb);
                    if (gp<const uint8_t>(a.cand)[(int64_t)row * cs + c_idx] == 0)
                        sc = -__builtin_inff();
                }
                if (keys) {
                    int64_t key = INT64_MIN;
                    if (t < n) {
                        key = score_key(sc, t);
                        gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                    }
                    if (tmax_on) {
                        const int64_t best = max16_i64(key);
                        if (l16 == 0) s_tmax[j] = best;
                    }
                } else {
                    if (t < n) gp<float>(a.out)[(int64_t)row * n + t] = sc;
                    if (tmax_on) {
                        const int64_t key = (t < n) ? score_key(sc, t) : INT64_MIN;
                        const int64_t best = max16_i64(key);
                        if (l16 == 0) s_tmax[j] = best;
                    }
                }
            }
        }
        if (kt + 1 < le) {
            stage(nxt, 0);
            if (kt + 2 < le) load(kt + 2, nxt);
        }
        if ((!cand_blks && tmax_on) || (kt + 1 < le)) {
            lds_sync();
            if (!cand_blks && tmax_on && tid == 0) {
                int64_t best = s_tmax[0];
#pragma unroll
                for (int q = 1; q < 4; ++q) best = s_tmax[q] > best ? s_tmax[q] : best;
                gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
            }
        }
    }
}

/* ============================================================================
 * Long-context 2-stage IU4 (105 TOPS) coarse-to-fine indexer kernels for gfx1151
 * ============================================================================ */
namespace {
typedef int32_t tf_i32x2 __attribute__((ext_vector_type(2)));
typedef int32_t tf_i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));
constexpr int KPAD_I4_U32 = 18;

__device__ inline int32_t vmax0_i32(int32_t x) { return x > 0 ? x : 0; }

template <int M> __device__ inline float dpp_max_f32(float v) {
    const float o = __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x160 | M, 0xF, 0xF, false));
    return o > v ? o : v;
}

template <int B>
__device__ __forceinline__ void pack_k_i4_impl(tf_ds_aux_index_approx_args a) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int ok = (int)blockIdx.x * 8 + w;
    if (ok >= a.n_p) return;
    const int d0 = lane * 4;
    const int q_idx = d0 >> 5;
    const bool upper = (q_idx >= 2);
    const int byte_off = d0 & 63;
    const TF_GLOBAL uint8_t* k_codes = gp<const uint8_t>(a.k);
    const TF_GLOBAL uint8_t* k_scales = gp<const uint8_t>(a.ks);
    float vals[4] = {0.f, 0.f, 0.f, 0.f};
    const int t_start = ok * B;
    int cnt = 0;
#pragma unroll
    for (int bi = 0; bi < B; ++bi) {
        const int t = t_start + bi;
        if (t < a.n_in) {
            const uint32_t word = *reinterpret_cast<const TF_GLOBAL uint32_t*>(k_codes + (int64_t)t * 64 + byte_off);
            const uint32_t e = k_scales[(int64_t)t * 4 + q_idx];
            const float sc = (e == 0u) ? 0.f : __uint_as_float(e << 23);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t b = (word >> (u * 8)) & 0xFFu;
                vals[u] += e2m1(upper ? (b >> 4) : (b & 15u)) * sc;
            }
            ++cnt;
        }
    }
    if constexpr (B > 1) {
        if (cnt > 1) {
            const float inv_c = 1.0f / (float)cnt;
#pragma unroll
            for (int u = 0; u < 4; ++u) vals[u] *= inv_c;
        }
    }
    float am = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    const float sc0 = fmaxf(am, 1e-12f) * (1.0f / 7.0f);
    const float inv = 1.0f / sc0;
    uint32_t nib4 = 0u;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = __float2int_rn(fminf(fmaxf(vals[u] * inv, -7.0f), 7.0f));
        nib4 |= ((uint32_t)(q & 0xF) << (u * 4));
    }
    const uint32_t hi16 = __shfl_xor(nib4, 1, 32);
    if ((lane & 1) == 0) gp<uint32_t>(a.out)[(int64_t)ok * 16 + (lane >> 1)] = nib4 | (hi16 << 16);
    if (lane == 0) gp<float>(a.aux0)[ok] = sc0;
}
}  // namespace

/* 1. Pack FP4 K [n_in, 64B] + ks [n_in, 4B] -> pooled int4 K_i4 [n_p, 16 u32] + k_sc0 [n_p] (pool_b in {1, 2, 4}).
 * Grid (ceil(n_p / 8), 1, 1), block 256 (0 spills, <= 24 VGPR). */
extern "C" __global__ __launch_bounds__(256)
void tf_ds_aux_index_pack_k_i4(tf_ds_aux_index_approx_args a) {
    if (a.pool_b == 1) pack_k_i4_impl<1>(a);
    else if (a.pool_b == 2) pack_k_i4_impl<2>(a);
    else pack_k_i4_impl<4>(a);
}

/* 2. Pack Q [rows, 32, 128] bf16 + W [rows, 32] bf16 -> Q_i4 [rows, 32, 16 u32] + W_eff [rows, 32],
 * and populate vis_p[r] = ceil(vis[r] / pool_b) and every[r] = n_blks.
 * Grid (ceil(rows * 32 / 8), 1, 1), block 256 (0 spills, ~16 VGPR). */
extern "C" __global__ __launch_bounds__(256)
void tf_ds_aux_index_pack_q_i4(tf_ds_aux_index_approx_args a) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int gh = (int)blockIdx.x * 8 + w;
    if (gh >= a.rows * IH) return;
    const tf_u32x2 raw = reinterpret_cast<const TF_GLOBAL tf_u32x2*>(gp<const uint16_t>(a.q) + (int64_t)gh * ID)[lane];
    float vals[4] = {
        __uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xFFFF0000u),
    };
    float am = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    const float sc0 = fmaxf(am, 1e-12f) * (1.0f / 7.0f);
    const float inv = 1.0f / sc0;
    uint32_t nib4 = 0u;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q = __float2int_rn(fminf(fmaxf(vals[u] * inv, -7.0f), 7.0f));
        nib4 |= ((uint32_t)(q & 0xF) << (u * 4));
    }
    const uint32_t hi16 = __shfl_xor(nib4, 1, 32);
    if ((lane & 1) == 0) gp<uint32_t>(a.out)[(int64_t)gh * 16 + (lane >> 1)] = nib4 | (hi16 << 16);
    if (lane == 0) {
        const float wi = __uint_as_float((uint32_t)gp<const uint16_t>(a.w)[gh] << 16);
        gp<float>(a.aux0)[gh] = wi * sc0;
        if ((gh & 31) == 0) {
            const int r = gh >> 5;
            const int64_t v = gp<const int64_t>(a.vis)[r];
            gp<int64_t>(a.aux1)[r] = (v + (int64_t)a.pool_b - 1) / (int64_t)a.pool_b;
            gp<int64_t>(a.k)[r] = (int64_t)a.n_blks;
        }
    }
}

/* 3. Stage-1 IU4 (105 TOPS) coarse block-max scorer: reduces every (8 / pool_b) pooled keys to 1 block-max via DPP
 * and writes bmax[rows, n_blks] (8x less DRAM than full scores). RT = 16 (512T = 16 waves/WG), 9.7 KiB LDS, 0 spills. */
extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
void tf_ds_aux_index_s1_iu4(tf_ds_aux_index_approx_args a) {
    __shared__ __attribute__((aligned(16))) uint32_t kc[2][NT][KPAD_I4_U32];
    __shared__ __attribute__((aligned(16))) float ksc0[2][NT];

    const int tid = threadIdx.x;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = (int)blockIdx.x * 16, row = r0 + w;
    const bool live = row < a.rows;
    const int n_p = a.n_p, nt_p = a.nt_p, n_blks = a.n_blks;
    const int pool_b = __builtin_amdgcn_readfirstlane(a.pool_b);

    tf_i32x2 qf[2][8];
    float we[2][8];
    int64_t vis = 0;
    if (live) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const TF_GLOBAL tf_u32x2* qp = reinterpret_cast<const TF_GLOBAL tf_u32x2*>(
                gp<const uint32_t>(a.q) + ((int64_t)row * IH + g * 16 + l16) * 16);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const tf_u32x2 v = qp[ks];
                qf[g][ks] = tf_i32x2{(int32_t)v.x, (int32_t)v.y};
            }
            const TF_GLOBAL float* wp = gp<const float>(a.w) + (int64_t)row * IH + g * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) we[g][i] = wp[2 * i + hi];
        }
        vis = gp<const int64_t>(a.vis)[row];
    }
    int64_t vmax = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        if (r0 + i < a.rows) {
            const int64_t v = gp<const int64_t>(a.vis)[r0 + i];
            vmax = v > vmax ? v : vmax;
        }
    const int live_tiles = (int)((vmax + NT - 1) / NT) < nt_p ? (int)((vmax + NT - 1) / NT) : nt_p;

    const bool loader = (tid < 256);
    const int sk = tid >> 2, sq = tid & 3;
    tf_u32x4 nxt_k = {0u, 0u, 0u, 0u};
    float nxt_s0 = 0.f;
    auto load = [&](int kt) {
        if (!loader) return;
        const int64_t t = (int64_t)kt * NT + sk;
        if (t >= n_p) { nxt_k = tf_u32x4{0u, 0u, 0u, 0u}; nxt_s0 = 0.f; return; }
        nxt_k = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(gp<const uint32_t>(a.k) + t * 16)[sq];
        if (sq == 0) nxt_s0 = gp<const float>(a.ks)[t];
    };
    auto stage = [&](int b) {
        if (!loader) return;
        *reinterpret_cast<tf_u32x4*>(&kc[b][sk][sq * 4]) = nxt_k;
        if (sq == 0) ksc0[b][sk] = nxt_s0;
    };

    const int per = (nt_p + (int)gridDim.y - 1) / (int)gridDim.y;
    const int tb = (int)blockIdx.y * per;
    const int te = tb + per < nt_p ? tb + per : nt_p;
    const int le = live_tiles < te ? live_tiles : te;
    TF_GLOBAL float* bmax_row = gp<float>(a.out) + (int64_t)row * n_blks;
    const int64_t lim = vis < (int64_t)n_p ? vis : (int64_t)n_p;

    if (tb < le) { load(tb); stage(0); if (tb + 1 < le) load(tb + 1); }
    lds_sync();

    const int bpt = 8 * pool_b; // blocks per 64-key pooled tile: 8 (B=1), 16 (B=2), 32 (B=4)
    for (int kt = tb; kt < te; ++kt) {
        const int64_t t0 = (int64_t)kt * NT;
        const int blk0 = kt * bpt;
        if (kt >= le) {
            if (live) {
                for (int bi = lane; bi < bpt; bi += 32) {
                    if (blk0 + bi < n_blks) __builtin_nontemporal_store(-__builtin_inff(), bmax_row + blk0 + bi);
                }
            }
            continue;
        }
        const int b = (kt - tb) & 1;
        if (live) {
            const bool full = (t0 + NT <= lim);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kr = j * 16 + l16;
                const uint32_t* kp = &kc[b][kr][0];
                tf_i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const tf_u32x2 raw = *reinterpret_cast<const tf_u32x2*>(kp + ks * 2);
                    const tf_i32x2 kf = {(int32_t)raw.x, (int32_t)raw.y};
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, qf[0][ks], true, kf, acc0, false);
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, qf[1][ks], true, kf, acc1, false);
                }
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s += (float)vmax0_i32(acc0[i]) * we[0][i];
#pragma unroll
                for (int i = 0; i < 8; ++i) s += (float)vmax0_i32(acc1[i]) * we[1][i];
                s += shfl_xor16_f32(s);
                s *= ksc0[b][kr];
                if (!full && (t0 + kr >= lim)) s = -__builtin_inff();

                s = dpp_max_f32<1>(s);
                if (pool_b <= 2) s = dpp_max_f32<2>(s);
                if (pool_b == 1) {
                    s = dpp_max_f32<4>(s);
                    if (hi == 0 && (l16 & 7) == 0) {
                        const int bi = blk0 + j * 2 + (l16 >> 3);
                        if (bi < n_blks) __builtin_nontemporal_store(s, bmax_row + bi);
                    }
                } else if (pool_b == 2) {
                    if (hi == 0 && (l16 & 3) == 0) {
                        const int bi = blk0 + j * 4 + (l16 >> 2);
                        if (bi < n_blks) __builtin_nontemporal_store(s, bmax_row + bi);
                    }
                } else {
                    if (hi == 0 && (l16 & 1) == 0) {
                        const int bi = blk0 + j * 8 + (l16 >> 1);
                        if (bi < n_blks) __builtin_nontemporal_store(s, bmax_row + bi);
                    }
                }
            }
        }
        if (kt + 1 < le) { stage(b ^ 1); if (kt + 2 < le) load(kt + 2); }
        lds_sync();
    }
}

/* 4. Stage-2 utility kernel (block 512):
 *   pool_b == 0: cast int64 block IDs q[rows * n_in] -> int32 out[rows * n_in]. Grid (ceil(rows*n_in/512), 1, 1).
 *   pool_b == 1: extract ~(uint32_t)key from top-512 int64 keys q[rows, 512], bitonic-sort ascending in LDS,
 *                mask col < vis[r] ? col : -1, write out[rows, 512]. Grid (rows, 1, 1). */
extern "C" __global__ __launch_bounds__(512)
void tf_ds_aux_index_s2_finish(tf_ds_aux_index_approx_args a) {
    if (a.pool_b == 0) {
        const int64_t total = (int64_t)a.rows * a.n_in;
        const int64_t idx = (int64_t)blockIdx.x * 512 + threadIdx.x;
        if (idx < total) gp<int32_t>(a.out)[idx] = (int32_t)gp<const int64_t>(a.q)[idx];
        return;
    }
    __shared__ uint32_t cols[512];
    const int r = (int)blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= a.rows) return;
    const int kk = a.n_in; // <= 512 (512 in long-context path)
    static constexpr int64_t PAD_KEY = (-9223372036854775807LL - 1LL);
    uint32_t col = 0xFFFFFFFFu;
    if (tid < kk) {
        const int64_t key = gp<const int64_t>(a.q)[(int64_t)r * kk + tid];
        if (key != PAD_KEY) col = ~(uint32_t)key;
    }
    cols[tid] = col;
    __syncthreads();
    tf_ds_bitonic_sort_u32(cols, kk);
    if (tid < kk) {
        const int64_t v = gp<const int64_t>(a.vis)[r];
        const uint32_t c = cols[tid];
        gp<int64_t>(a.out)[(int64_t)r * kk + tid] = (c != 0xFFFFFFFFu && (int64_t)c < v) ? (int64_t)c : -1LL;
    }
}
