/* w-tri: DeepSeek-V4.1 sparse attention with a sink for gfx1151 (wave32 WMMA), replacing the Triton _sparse_attn_part
 * (kernels.py at 222a9c0b) on the decode / verify path (split keys; the Triton merge kernels combine the partials)
 * and on the prompt path (one pass, the output directly). ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_attn_args, abi.h), registered in registry.json.
 *
 * What it computes, for each row r and head h (heads 32, head dim 512 a rank):
 *   keys: the window positions p-127 .. p that exist (a ring: slot = position % ring_size, plus the row's ring base;
 *   or linear rows from position wlo), then the row's picks idx[r, j] >= 0 (plus the row's compressed base), as bf16
 *   rows or packed FP4 (E2M1 codes: byte j = element j | element j + 256 << 4; E4M3 scale per 16 elements);
 *   s = (q . k) * scale (fp32), online softmax over the split's keys in chunks of 16 (m from -1e30, p = exp(s - m)),
 *   l += p (fp32), acc += bf16(p) . k (fp32: p rounded to bf16 before the PV product, as DeepSeek's and TensorFold's
 *   kernels do). Split mode writes m, l, acc in _sparse_attn_part's partial layout (base = (r * 2 + h / 16) * splits
 *   + split; m at base * 16 + h % 16); the one-pass mode writes bf16(acc / (l + exp(sink[h] - m))).
 * Key chunks: the window's 128 keys are chunks 0..7, the picks chunks 8..; split s takes chunks s, s + splits, ...
 * A row's results never depend on the other rows of the launch (row invariance), only on its own keys and splits.
 * Work: a workgroup a (row, split), all 32 heads (each key is read once a workgroup), 8 waves. Per chunk: S = Q K^T
 * by WMMA (wave w: heads 16 (w % 2), dims 128 (w / 2) of the 512 in two chains, its partial added in a fixed order)
 * and the keys transposed for PV | the softmax step (8 threads a head, DPP shuffles), then the next chunk's keys
 * staged in LDS as bf16 (FP4 decoded exactly through an fp16 byte table, the loads issued a chunk ahead, the picks two
 * chunks ahead) | acc += P K by WMMA (wave w: heads 16 (w / 4), dims 128 (w % 4): 8 accumulator tiles in registers):
 * three barriers a chunk. 42.7 KB of LDS and at most 6 waves a SIMD (220 VGPRs, 0 bytes of scratch, zero load-stall
 * between prefetch issue and PV WMMA): three workgroups a WGP.
 * Measured (2048 prompt rows, 512 FP4 picks, one pass): 4.9 ms vs 6.1 (two workgroups a WGP) and 8.2 (the scalar
 * FP4 decode, four barriers); the Triton kernel about 35 ms.
 * WMMA layouts (gfx11 wave32, v_wmma_f32_16x16x16_bf16; probed by t_hipattn.py): A: lane l holds row l % 16's 16 k;
 * B: lane l holds column l % 16's 16 k; D: lane l holds column l % 16, rows 2 i + l / 16 (element i). Lanes 16-31
 * repeat 0-15's A and B. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));

namespace {
constexpr int H = 32, HD = 512, CH = 16, WIN = 128, NWAVE = 8;

// E4M3 (fn) byte -> fp32, exactly (bias 7, subnormal step 2^-9, S.1111.111 NaN)
__device__ inline float e4m3(uint32_t c) {
    c &= 0xFFu;
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : float(m) * 0.001953125f;
    if ((c & 0x7Fu) == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return (c & 0x80u) ? -v : v;
}

// A workgroup barrier for LDS traffic only: shared via fitq_common.cuh.
__device__ inline void lds_sync() { tf_ds_lds_sync(); }

__device__ inline tf_f32x8 wmma(tf_bf16x16 a, tf_bf16x16 b, tf_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));

// A device address from the argument struct as a global (address space 1) pointer: without it every access is a flat
// one, which also counts in lgkmcnt, so each LDS wait would wait for the next chunk's key loads too.
#define TF_GLOBAL __attribute__((address_space(1)))
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// 16 consecutive bf16 of global memory (32-byte aligned) as a fragment
__device__ inline tf_bf16x16 frag_row_g(const TF_GLOBAL __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// 16 consecutive bf16 (32-byte aligned, LDS or global) as a fragment: two 16-byte loads, copied (memcpy idiom)
__device__ inline tf_bf16x16 frag_row(const __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// a 32-byte row of 16 bf16 stored with its halves swapped when sw (the swz16 layout) as a fragment
__device__ inline tf_bf16x16 frag_swz(const __bf16* p, int sw) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p + 8 * sw);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8 * (sw ^ 1));
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline uint32_t pack_bf16(float a, float b) {
    __bf16 h[2] = {(__bf16)a, (__bf16)b};
    uint32_t u;
    __builtin_memcpy(&u, h, 4);
    return u;
}
}  // namespace

// One staged key's 32 values of this thread (key t / 16, dims (t % 16) * 32 ..): the raw words, read a chunk ahead
// This thread's share of a staged key: 4 pieces of 8 values, piece u at element 8 (t % 16 + 16 u) (consecutive lanes
// hold consecutive 16-byte pieces: coalesced loads and conflict-free LDS stores)
struct KeyLoad {
    // bf16: piece u in v0..v3; FP4: codes in v0 (4 words), 4 E4M3 scale bytes in v1 (0 scratch, 0 load-stall)
    tf_u32x4 v0, v1, v2, v3;
    int32_t kind;        // -1 none, 0 bf16 (window or compressed), 3 FP4
};

// v from lane ^ M of the same 16-lane row, by DPP (row_xmask), not an LDS-crossbar shuffle
template <int M> __device__ inline float xor16(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, false));
}

typedef _Float16 tf_h2 __attribute__((ext_vector_type(2)));

// Four FP4 codes (the low nibbles of c's bytes, element k in byte k) times an fp16 scale, as two words of bf16 pairs
// (elements 0, 1 and 2, 3). The E2M1 magnitude's fp16 high byte by a byte-permute table, the sign or-ed in; the
// products are exact in fp16 (at most 6 significant bits, 2^-10 .. 2688) and widen exactly to fp32, whose high halves
// are the bf16 bits.
__device__ inline void fp4x4_bf16(uint32_t c, tf_h2 sc2, uint32_t& lo, uint32_t& hi) {
    const uint32_t hb = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, c & 0x07070707u) | ((c & 0x08080808u) << 4);
    const uint32_t p01 = __builtin_amdgcn_perm(0u, hb, 0x010C000Cu), p23 = __builtin_amdgcn_perm(0u, hb, 0x030C020Cu);
    tf_h2 a, b;
    __builtin_memcpy(&a, &p01, 4);
    __builtin_memcpy(&b, &p23, 4);
    a = a * sc2;
    b = b * sc2;
    lo = __builtin_amdgcn_perm(__float_as_uint((float)a.y), __float_as_uint((float)a.x), 0x07060302u);
    hi = __builtin_amdgcn_perm(__float_as_uint((float)b.y), __float_as_uint((float)b.x), 0x07060302u);
}

namespace {
template <int RotMode, class ArgsT>
__device__ __forceinline__ void sparse_attn_h32_d512_body(ArgsT a) {
    // Union reuses the 42.2 KB KV-loop LDS (kc + kt + pc + sp) for the fused rot_q_1024 epilogue:
    //   out_buf.s_o[32][512] bf16 sits at bytes [8192..40960);
    //   rot.s_x[4096] fp32 sits at bytes [0..16384) — g=0 reads s_o[0..7] into regs + syncs before writing s_x,
    //   leaving s_o[8..31] at [16384..40960) completely untouched for g=1,2,3. Total LDS stays 42.7 KB (3 WGs/WGP).
    __shared__ union {
        struct {
            __attribute__((aligned(32))) __bf16 kc[CH][HD + 8];
            __attribute__((aligned(32))) __bf16 kt[HD][CH];
            __attribute__((aligned(32))) __bf16 pc[H][CH];
            __attribute__((aligned(16))) float sp[4][2][16][16];
        } attn;
        struct {
            uint8_t pad[8192];
            uint16_t s_o[H][HD + 4];
        } out_buf;
        struct {
            float s_x[4096];
        } rot;
        struct {
            int8_t s_q[4096];
        } qbuf;
    } sh;
    __shared__ float m_s[H], l_s[H], al_s[H];
    __shared__ int32_t kval[2][CH];                                // the chunk's key validity (double-buffered)
    // (42.7 KB in all: three workgroups a WGP)

    auto& kc = sh.attn.kc;
    auto& kt = sh.attn.kt;
    auto& pc = sh.attn.pc;
    auto& sp = sh.attn.sp;

    const int r = blockIdx.x, split = (RotMode > 0) ? 0 : blockIdx.z, splits = (RotMode > 0) ? 1 : gridDim.z;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const bool ring = a.flags & 1, has_comp = a.flags & 2, packed = a.flags & 4,
               final_ = (RotMode > 0) ? true : ((a.flags & 8) != 0),
               has_base = a.flags & 16;
    const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + (int64_t)r * H * HD;
    const int64_t p = gp<const int64_t>(a.pos)[r];
    const int n_idx = has_comp ? (a.n_idx < 512 ? a.n_idx : 512) : 0;
    const int nchunks = WIN / CH + (n_idx + CH - 1) / CH;
    const int64_t rbase = (ring && has_base) ? gp<const int64_t>(a.rbase)[r] : 0;
    const int64_t cbase = has_base && has_comp ? gp<const int64_t>(a.cbase)[r] : 0;
    const int64_t wlo = ring ? 0 : gp<const int64_t>(a.wlo)[0];
    if (tid < H) {
        m_s[tid] = -1e30f;
        l_s[tid] = 0.f;
    }
    // this wave's S work: heads 16 s_mt, dims 128 s_kq; its 8 Q fragments stay in registers for every chunk
    const int s_mt = w & 1, s_kq = w >> 1;
    tf_bf16x16 qf[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) qf[ks] = frag_row_g(q + (s_mt * 16 + l16) * HD + s_kq * 128 + ks * 16);
    const int pv_mt = w >> 2, pv_n0 = (w & 3) * 8;    // PV tiles of this wave: heads 16 pv_mt, dim tiles pv_n0 ..
    tf_f32x8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    __syncthreads();

    const int sn = tid >> 4, sj = tid & 15;          // the staged key and the piece column of this thread
    // the source of key n of chunk c: window slot row or pool row (-1 none), and its kind
    int64_t pk = -1;                                    // the raw pick of the next chunk to load (idx_of)
    auto source = [&](int c, int n, int32_t& kind) -> int64_t {
        if (c < WIN / CH) {
            kind = 0;
            const int64_t wp = p - (WIN - 1) + c * CH + n;
            if (wp < 0) return -1;
            if (ring) return wp % a.ring_size + rbase;
            const int64_t s = wp - wlo;
            return s >= 0 ? s : -1;
        }
        kind = packed ? 3 : 2;
        return pk >= 0 ? pk + cbase : -1;                 // the pick, loaded a chunk earlier (idx_of)
    };
    // the raw pick of key sn of chunk c (-1 none), loaded a chunk before the keys are: the keys' addresses never
    // wait for it
    auto idx_of = [&](int c) -> int64_t {
        if (c < WIN / CH || c >= nchunks) return -1;
        const int t = (c - WIN / CH) * CH + sn;
        return t < n_idx ? gp<const int64_t>(a.idx)[(int64_t)r * a.n_idx + t] : -1;
    };
    auto load_row = [&](int64_t row, int32_t kind) -> KeyLoad {
        KeyLoad kl;
        if (row < 0) {
            kl.kind = -1;
            return kl;
        }
        if (kind == 3) {
            const TF_GLOBAL uint8_t* codes = gp<const uint8_t>(a.comp) + row * (HD / 2);
            const TF_GLOBAL uint8_t* scales = gp<const uint8_t>(a.csc) + row * (HD / 16);
            // code bytes 8 (sj + 16 u) ..: elements 8 (sj + 16 u) .. (low nibbles, piece u) and + 256 (high, u + 2)
            typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
            const u32x2 x0 = *reinterpret_cast<const TF_GLOBAL u32x2*>(codes + 8 * sj);
            const u32x2 x1 = *reinterpret_cast<const TF_GLOBAL u32x2*>(codes + 8 * (sj + 16));
            kl.v0 = tf_u32x4{x0.x, x0.y, x1.x, x1.y};
            kl.v1 = tf_u32x4{
                scales[(sj + 0) >> 1],
                scales[(sj + 16) >> 1],
                scales[(sj + 32) >> 1],
                scales[(sj + 48) >> 1],
            };
            kl.kind = 3;
            return kl;
        }
        const TF_GLOBAL tf_u32x4* src = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const __bf16>(kind ? a.comp : a.wsrc) + row * HD);
        kl.v0 = src[sj + 0];
        kl.v2 = src[sj + 32];
        kl.v3 = src[sj + 48];
        kl.v1 = src[sj + 16];
        kl.kind = 0;
        return kl;
    };
    auto load = [&](int c) -> KeyLoad {
        int32_t kind;
        const int64_t row = source(c, sn, kind);
        return load_row(row, kind);
    };
    KeyLoad nxt;
    // stage the keys in nxt (loaded a chunk earlier) directly into kc as bf16 (Phase 9C P3: no wd[16], 0 scratch)
    auto stage = [&](int i) {
        if ((tid & 15) == 0) kval[i & 1][sn] = nxt.kind >= 0;
        tf_u32x4* dst = reinterpret_cast<tf_u32x4*>(&kc[sn][0]);
        if (nxt.kind < 0) {
            const tf_u32x4 z = tf_u32x4{0u, 0u, 0u, 0u};
            dst[sj + 0] = z;
            dst[sj + 16] = z;
            dst[sj + 32] = z;
            dst[sj + 48] = z;
        } else if (nxt.kind == 3) {
            const uint32_t c_lo0 = nxt.v0.x, c_lo1 = nxt.v0.y, c_hi0 = nxt.v0.z, c_hi1 = nxt.v0.w;
            const uint32_t s_arr[4] = {nxt.v1.x, nxt.v1.y, nxt.v1.z, nxt.v1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int sh = u >= 2 ? 4 : 0;                     // elements 256..511: the high nibbles
                const uint32_t ca = (u & 1) ? c_hi0 : c_lo0;
                const uint32_t cb = (u & 1) ? c_hi1 : c_lo1;
                const _Float16 sc = (_Float16)e4m3(s_arr[u]);
                const tf_h2 sc2 = {sc, sc};
                uint32_t w0, w1, w2, w3;
                fp4x4_bf16(ca >> sh, sc2, w0, w1);
                fp4x4_bf16(cb >> sh, sc2, w2, w3);
                dst[sj + 16 * u] = tf_u32x4{w0, w1, w2, w3};
            }
        } else {
            dst[sj + 0] = nxt.v0;
            dst[sj + 16] = nxt.v1;
            dst[sj + 32] = nxt.v2;
            dst[sj + 48] = nxt.v3;
        }
    };
    if (split < nchunks) {
        pk = idx_of(split);
        nxt = load(split);
        pk = idx_of(split + splits);
        stage(0);
        if (split + splits < nchunks) nxt = load(split + splits);
        pk = idx_of(split + 2 * splits);
    }
    lds_sync();

    // Three barriers a chunk: (S, transpose) | (softmax, stage the next chunk: kc is free once read) | PV
    for (int c = split, it = 0; c < nchunks; c += splits, ++it) {
        // 1. S partials: wave w: heads 16 s_mt, dims 128 s_kq (two independent WMMA chains: even and odd k-steps);
        // and the keys transposed into kt (thread t: dims t and t + 256, 16 keys each: column reads, two row stores)
        {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int d = tid + half * 256;
                uint32_t col[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    __bf16 two[2] = {kc[2 * k][d], kc[2 * k + 1][d]};
                    __builtin_memcpy(&col[k], two, 4);
                }
                tf_u32x4* kr = reinterpret_cast<tf_u32x4*>(&kt[d][0]);
                const int sw = (d >> 2) & 1;
                kr[sw] = tf_u32x4{col[0], col[1], col[2], col[3]};
                kr[sw ^ 1] = tf_u32x4{col[4], col[5], col[6], col[7]};
            }
            tf_f32x8 s0 = {0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                s0 = wmma(qf[ks], frag_row(&kc[l16][s_kq * 128 + ks * 16]), s0);
                s1 = wmma(qf[ks + 1], frag_row(&kc[l16][s_kq * 128 + ks * 16 + 16]), s1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sp[s_kq][s_mt][2 * i + hi][l16] = s0[i] + s1[i];
        }
        lds_sync();
        // 2. the softmax step: 8 threads a head, 2 keys a thread; max and sum over the 8 by DPP xor shuffles; then
        // the next chunk's keys staged into kc and the one after it loaded
        {
            const int h = tid >> 3, g = tid & 7, mt = h >> 4, hr = h & 15;
            typedef float f2 __attribute__((ext_vector_type(2)));
            f2 sp2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) sp2[k] = *reinterpret_cast<const f2*>(&sp[k][mt][hr][2 * g]);
            float sv[2];
            const float m_old = m_s[h];
            float mx = m_old;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int n = 2 * g + u;
                const float d = ((sp2[0][u] + sp2[1][u]) + sp2[2][u]) + sp2[3][u];
                sv[u] = kval[it & 1][n] ? d * a.scale : -__builtin_inff();
                mx = fmaxf(mx, sv[u]);
            }
            mx = fmaxf(mx, xor16<1>(mx));
            mx = fmaxf(mx, xor16<2>(mx));
            mx = fmaxf(mx, xor16<4>(mx));
            const float p0 = expf(sv[0] - mx), p1 = expf(sv[1] - mx);
            float sum = p0 + p1;
            sum += xor16<1>(sum);
            sum += xor16<2>(sum);
            sum += xor16<4>(sum);
            reinterpret_cast<uint32_t*>(&pc[h][0])[(((g >> 2) ^ ((h >> 2) & 1)) << 2) | (g & 3)] = pack_bf16(p0, p1);
            if (g == 0) {
                const float alpha = expf(m_old - mx);
                l_s[h] = l_s[h] * alpha + sum;
                m_s[h] = mx;
                al_s[h] = alpha;
            }
        }
        if (c + splits < nchunks) {
            // gfx11 s_waitcnt vmcnt(0) (simm16=0x03F7): drain the prior chunk's prefetched loads unconditionally
            // before stage()'s conditional branches so SIInsertWaitcnts never emits a false vmcnt(0) stall between
            // pk = idx_of(c + 3 * splits) and nxt = load_row(c + 2 * splits).
            if constexpr (RotMode > 0) __builtin_amdgcn_s_waitcnt(0x03F7);
            stage(it + 1);
            int32_t kind = -1;
            const int64_t row = (c + 2 * splits < nchunks) ? source(c + 2 * splits, sn, kind) : -1;
            pk = idx_of(c + 3 * splits);
            if (c + 2 * splits < nchunks) nxt = load_row(row, kind);
        }
        lds_sync();
        // 3. acc = acc * alpha + P K: wave w: heads 16 pv_mt, dim tiles pv_n0 .. + 8
        {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a_i = al_s[pv_mt * 16 + 2 * i + hi];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j][i] *= a_i;
            }
            const tf_bf16x16 fa = frag_swz(&pc[pv_mt * 16 + l16][0], (l16 >> 2) & 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = wmma(fa, frag_swz(&kt[(pv_n0 + j) * 16 + l16][0], (l16 >> 2) & 1), acc[j]);
            }
        }
        lds_sync();
    }

    // the split's state, the one-pass output, or Pack D1 fused inv-RoPE + rot_q_{1024,b128} epilogue
    if constexpr (RotMode > 0) {
        __builtin_amdgcn_sched_barrier(0);
        const TF_GLOBAL float* sink = gp<const float>(a.sink);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = pv_mt * 16 + 2 * i + hi;
            const float den = l_s[h] + expf(sink[h] - m_s[h]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __bf16 bv = (__bf16)(acc[j][i] / den);
                uint16_t bits;
                __builtin_memcpy(&bits, &bv, 2);
                sh.out_buf.s_o[h][(pv_n0 + j) * 16 + l16] = bits;
            }
        }
        lds_sync();

        const int64_t p_epi = gp<const int64_t>(a.pos)[r];
        const TF_GLOBAL uint32_t* sig_g = gp<const uint32_t>(a.sign_in);
        const TF_GLOBAL float* cos_g = gp<const float>(a.cos_t);
        const TF_GLOBAL float* sin_g = gp<const float>(a.sin_t);
        TF_GLOBAL int8_t* act_i8 = gp<int8_t>(a.act_i8);
        TF_GLOBAL float* act_scale = gp<float>(a.act_scale);
        TF_GLOBAL int32_t* act_sum = gp<int32_t>(a.act_sum);

        const uint32_t rope_start = 512u - static_cast<uint32_t>(a.rd);
        const uint32_t sub_wave = static_cast<uint32_t>(w & 3);
        const uint32_t h_half = static_cast<uint32_t>(w >> 2);
        const uint32_t d0 = sub_wave * 128u + static_cast<uint32_t>(lane) * 4u;
        float c0 = 0.0f, c1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
        const bool do_rope = (d0 >= rope_start);
        if (do_rope) {
            const uint32_t pair0 = (d0 - rope_start) >> 1;
            const uint64_t roff = static_cast<uint64_t>(p_epi) * static_cast<uint64_t>(a.rd >> 1) + pair0;
            c0 = cos_g[roff];      c1 = cos_g[roff + 1];
            s0 = -sin_g[roff];     s1 = -sin_g[roff + 1];
        }

        if constexpr (RotMode == 2) {
            // Pure FITQ 2.0 Block-128 epilogue: Zero extra LDS, Zero extra barriers!
            constexpr float kInvSqrt128 = 0.08838834764831844f;
#pragma clang loop unroll(disable)
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint32_t slot = g * static_cast<uint32_t>(a.rows) + static_cast<uint32_t>(r);
                TF_GLOBAL uint32_t* dst_u32 = reinterpret_cast<TF_GLOBAL uint32_t*>(
                    act_i8 + static_cast<uint64_t>(slot) * 4096ULL);
                TF_GLOBAL float* sc_row = act_scale + static_cast<uint64_t>(slot) * 32ULL;
                TF_GLOBAL int32_t* sm_row = act_sum + static_cast<uint64_t>(slot) * 32ULL;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t hg = static_cast<uint32_t>(it * 2) + h_half;
                    const uint32_t col0 = hg * 512u + d0;
                    const uint32_t b = col0 >> 7;
                    const uint2 h2 = *reinterpret_cast<const uint2*>(&sh.out_buf.s_o[g * 8u + hg][d0]);
                    float v[4];
                    v[0] = __uint_as_float(h2.x << 16);
                    v[1] = __uint_as_float(h2.x & 0xFFFF0000u);
                    v[2] = __uint_as_float(h2.y << 16);
                    v[3] = __uint_as_float(h2.y & 0xFFFF0000u);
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
                    const uint32_t sw = sig_g[col0 >> 5];
                    const uint32_t sb = col0 & 31u;
                    v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
                    v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
                    v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
                    v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
                    tf_ds_wht128(v);
                    float lmax = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[k] *= kInvSqrt128;
                        lmax = fmaxf(lmax, fabsf(v[k]));
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
                    const float amax = fmaxf(lmax, 1e-8f);
                    const float inv_s = 127.0f / amax;
                    uint32_t packed = 0u;
                    int32_t lsum = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int qv = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
                        lsum += qv;
                        packed |= static_cast<uint32_t>(static_cast<uint8_t>(qv)) << (8 * k);
                    }
                    dst_u32[b * 32u + static_cast<uint32_t>(lane)] = packed;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
                    if (lane == 0) {
                        sc_row[b] = amax / 127.0f;
                        sm_row[b] = lsum;
                    }
                }
            }
            return;
        }

        const uint32_t ltid = static_cast<uint32_t>(tid & 127);
        const uint32_t b_half = static_cast<uint32_t>(tid >> 7);
        const uint32_t base0 = (b_half * 2u) * 1024u + ltid;
        const uint32_t base1 = (b_half * 2u + 1u) * 1024u + ltid;
        int32_t* s_sum = reinterpret_cast<int32_t*>(al_s);

#pragma clang loop unroll(disable)
        for (uint32_t g = 0u; g < 4u; ++g) {
            float vr[4][4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const uint32_t hg = static_cast<uint32_t>(it * 2) + h_half;
                const uint32_t col0 = hg * 512u + d0;
                const uint2 h2 = *reinterpret_cast<const uint2*>(&sh.out_buf.s_o[g * 8u + hg][d0]);
                vr[it][0] = __uint_as_float(h2.x << 16);
                vr[it][1] = __uint_as_float(h2.x & 0xFFFF0000u);
                vr[it][2] = __uint_as_float(h2.y << 16);
                vr[it][3] = __uint_as_float(h2.y & 0xFFFF0000u);
                if (do_rope) {
                    const float re0 = fmaf(vr[it][0], c0, -(vr[it][1] * s0));
                    const float im0 = fmaf(vr[it][1], c0, vr[it][0] * s0);
                    const float re1 = fmaf(vr[it][2], c1, -(vr[it][3] * s1));
                    const float im1 = fmaf(vr[it][3], c1, vr[it][2] * s1);
                    vr[it][0] = tf_ds_bf16_round_f32(re0);
                    vr[it][1] = tf_ds_bf16_round_f32(im0);
                    vr[it][2] = tf_ds_bf16_round_f32(re1);
                    vr[it][3] = tf_ds_bf16_round_f32(im1);
                }
                const uint32_t sw = sig_g[col0 >> 5];
                const uint32_t sb = col0 & 31u;
                vr[it][0] = ((sw >> (sb + 0u)) & 1u) ? -vr[it][0] : vr[it][0];
                vr[it][1] = ((sw >> (sb + 1u)) & 1u) ? -vr[it][1] : vr[it][1];
                vr[it][2] = ((sw >> (sb + 2u)) & 1u) ? -vr[it][2] : vr[it][2];
                vr[it][3] = ((sw >> (sb + 3u)) & 1u) ? -vr[it][3] : vr[it][3];
                tf_ds_wht128(vr[it]);
            }
            lds_sync();
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const uint32_t hg = static_cast<uint32_t>(it * 2) + h_half;
                const uint32_t col0 = hg * 512u + d0;
                reinterpret_cast<float4*>(sh.rot.s_x)[col0 >> 2] =
                    make_float4(vr[it][0], vr[it][1], vr[it][2], vr[it][3]);
            }
            lds_sync();

            float o0[8], o1[8];
            tf_ds_wht1024_stage2(sh.rot.s_x, base0, o0);
            tf_ds_wht1024_stage2(sh.rot.s_x, base1, o1);

            float local_max = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_max = fmaxf(local_max, fabsf(o0[k]));
                local_max = fmaxf(local_max, fabsf(o1[k]));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
            if (lane == 0) m_s[w] = local_max;
            lds_sync();
            if (w == 0) {
                float wm = (lane < 8) ? m_s[lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
                if (lane == 0) m_s[0] = fmaxf(wm, 1e-8f);
            }
            lds_sync();

            const uint32_t slot = g * static_cast<uint32_t>(a.rows) + static_cast<uint32_t>(r);
            const float amax = m_s[0];
            const float inv_s = 127.0f / amax;
            int8_t* qdst0 = &sh.qbuf.s_q[base0];
            int8_t* qdst1 = &sh.qbuf.s_q[base1];
            int32_t local_sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int q0 = max(-127, min(127, __float2int_rn(o0[k] * inv_s)));
                const int q1 = max(-127, min(127, __float2int_rn(o1[k] * inv_s)));
                qdst0[static_cast<uint32_t>(k) * 128u] = static_cast<int8_t>(q0);
                qdst1[static_cast<uint32_t>(k) * 128u] = static_cast<int8_t>(q1);
                local_sum += q0 + q1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
            if (lane == 0) s_sum[w] = local_sum;
            lds_sync();
            // Coalesced 16-byte NT store: 256 threads x 16 B = entire 4096 B group in ONE global_store_b128 (zero L2 RFO)!
            const tf_u32x4 qv = reinterpret_cast<const tf_u32x4*>(sh.qbuf.s_q)[tid];
            __builtin_nontemporal_store(qv, reinterpret_cast<TF_GLOBAL tf_u32x4*>(act_i8 + static_cast<uint64_t>(slot) * 4096ULL + static_cast<uint32_t>(tid) * 16u));
            if (w == 0) {
                int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
                if (lane == 0) {
                    act_scale[slot] = amax / 127.0f;
                    act_sum[slot] = ws;
                }
            }
            if (g < 3u) lds_sync();
        }
        return;
    } else {
        if (final_) {
            const TF_GLOBAL float* sink = gp<const float>(a.sink);
            TF_GLOBAL __bf16* out = gp<__bf16>(a.out) + (int64_t)r * H * HD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = pv_mt * 16 + 2 * i + hi;
                const float den = l_s[h] + expf(sink[h] - m_s[h]);
#pragma unroll
                for (int j = 0; j < 8; ++j) out[h * HD + (pv_n0 + j) * 16 + l16] = (__bf16)(acc[j][i] / den);
            }
            return;
        }
        TF_GLOBAL float* pm = gp<float>(a.pm);
        TF_GLOBAL float* pl = gp<float>(a.pl);
        TF_GLOBAL float* po = gp<float>(a.po);
        if (tid < H) {
            const int64_t base = ((int64_t)r * (H / 16) + tid / 16) * splits + split;
            pm[base * 16 + tid % 16] = m_s[tid];
            pl[base * 16 + tid % 16] = l_s[tid];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = pv_mt * 16 + 2 * i + hi;
            const int64_t base = ((int64_t)r * (H / 16) + h / 16) * splits + split;
#pragma unroll
            for (int j = 0; j < 8; ++j) po[(base * 16 + h % 16) * HD + (pv_n0 + j) * 16 + l16] = acc[j][i];
        }
    }
}
}  // namespace

// at most 6 waves a SIMD (VGPRs held to fit): three workgroups a WGP
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void tf_ds_aux_sparse_attn_h32_d512(tf_ds_aux_attn_args a) {
    sparse_attn_h32_d512_body<0>(a);
}

// Pack D1: Fused one-pass prefill sparse attention + inv-RoPE + FITQ t4 rot_in=1024 A8 quant (0-bit exact, 42.7 KB LDS)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void tf_ds_aux_sparse_attn_h32_d512_rot1024(tf_ds_aux_attn_rot1024_args a) {
    sparse_attn_h32_d512_body<1>(a);
}

// Pack D1 (FITQ 2.0): Fused one-pass prefill sparse attention + inv-RoPE + Block-128 A8 quant (0-bit exact, 42.7 KB LDS)
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void tf_ds_aux_sparse_attn_h32_d512_rot_b128(tf_ds_aux_attn_rot1024_args a) {
    sparse_attn_h32_d512_body<2>(a);
}
