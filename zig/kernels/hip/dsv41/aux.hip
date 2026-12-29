/* w-tri's auxiliary dsv41 kernels for HIP (ADAPTER.md section 6: group "aux", abi "params", fixed-width parameters,
 * registered in registry.json). Ported from TensorFold's CUDA sources at strix-port-base (Apache-2.0):
 *   zig/kernels/cuda/dsv41_ops.cu (sha256 728ef4b0784143736945d8ecb44397f6c25af5db3445ab523ee99c0b8946b0a6):
 *     topk_i64, topk_indices, iota_vis, cand_fast, block_max, pool_pick, apply_pool and their score-key helper
 *   zig/kernels/cuda/dsv41_torch.cu (sha256 f212ce75443e414fcc580be56fcc75346d456963fdc246bfd6a1188096ad39bc):
 *     rms_norm, compress2, rope, bf16_scale, hc_mean4
 * Kernel bodies are the CUDA ones; changes: names (tf_ds_<op>_kernel -> tf_ds_aux_<op>), parameter types spelled with
 * fixed widths (long long -> int64_t, int -> int32_t: the same sizes, so ops.zig / exact.zig pack them unchanged),
 * __launch_bounds__ on every kernel (the block its Zig launcher uses, or the bound of its variable block), bf16 as HIP's
 * __hip_bfloat16 (its float conversion rounds to nearest even; __float2bfloat16_rn maps to it), and rms_norm's
 * full-warp __shfl_down_sync as the wave32 __shfl_down. The CUDA build used --fmad=false --ftz=false: the kit's flags
 * are -ffp-contract=off -fdenormal-fp-math=ieee, and every arithmetic operation here is an explicit _rn intrinsic or
 * plain IEEE operation as there. Validated against float64 references by tools/dsv41-hip/tri/t_native.py. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

typedef __hip_bfloat16 tf_ds_bf16;
#define __float2bfloat16_rn(x) __float2bfloat16(x)
typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));
#ifndef TF_GLOBAL
#define TF_GLOBAL __attribute__((address_space(1)))
#endif

// topk_indices' key of score x at column j as an unsigned integer in the keys' signed order: x's bits (-0 as +0, as
// score + 0.0 makes it), ordered as signed integers, above the inverted column.
__device__ __forceinline__ uint64_t tf_ds_score_key(float x, int32_t j) {
    unsigned int bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;                        // + 0.0
    const int sb = (int)bits;
    const int ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    const uint64_t key = ((uint64_t)(int64_t)ordered << 32) | (uint64_t)(0xFFFFFFFFu - (unsigned int)j);
    return key ^ 0x8000000000000000ull;                       // signed order as unsigned
}

// torch's keys.topk(k, sorted=False).values for the indexer's int64 keys, a row a block (1024 threads): the k largest
// values as one multiset in no particular order (_topk_finish sorts their indices). A radix select over the keys in
// signed order, eight 8-bit digits from the top: each digit's 256-bin histogram of the keys still matching the prefix,
// the bin holding the k-th largest found by a wave's suffix sums. It stops at the first digit whose bin holds exactly
// the keys still wanted (the keys are unique: score bits above, inverted index below, so this is the usual case after
// 2-4 digits); then every key above the prefix and every key on it is written. Equal keys (the pruned path's pad tile
// maxima) run to the last digit, and copies of the k-th fill the rest. Rows of at most 32768 keys are held in registers
// across the digits (32 a thread); longer rows are read again each digit. keys [rows, n] (row stride ks).
// (w-tri, 2026-10-19: the CUDA port's thread-0 bin scan and fixed eight digits took 7.5 ms for 2048 rows of 1K keys.)
namespace {
constexpr int TOPK_REG = 32;                                   // keys a thread holds (n <= 32 x 1024)
constexpr uint64_t TOPK_SIGN_BIT = 0x8000000000000000ull;
constexpr int64_t TOPK_PAD_KEY = (-9223372036854775807LL - 1LL);

// the suffix bin of hist [256] holding the want-th largest: wave 0 only; returns (bin, keys above it)
__device__ inline void topk_bin(const unsigned int* hist, int want, int& bin, int& above) {
    const int lane = threadIdx.x & 31;
    unsigned int v[8], s = 0;                                  // lane l: bins 255 - 8 l - j, j = 0..7 (descending)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = hist[255 - 8 * lane - j];
        s += v[j];
    }
    unsigned int incl = s;                                     // inclusive prefix over lanes (lane 0 = the top bins)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up(incl, o, 32);
        if (lane >= o) incl += t;
    }
    const unsigned int excl = incl - s;
    const uint64_t hit = __ballot(incl >= (unsigned int)want && excl < (unsigned int)want);
    const int src = __ffsll((unsigned long long)hit) - 1;      // the lane whose bins reach want (exists: n >= k)
    unsigned int c = excl;
    int b = 0;
    if (lane == src) {
        b = 255 - 8 * lane - 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c + v[j] >= (unsigned int)want) {
                b = 255 - 8 * lane - j;
                break;
            }
            c += v[j];
        }
    }
    bin = __shfl(b, src, 32);
    above = (int)__shfl(c, src, 32);
}

// Wave-parallel descending suffix scan over a wide Pass-0 histogram (BINS = 2048 or 4096, NWAVES = 16 or 32).
// Returns (bin, keys strictly above bin, count in bin) identically across all threads after __syncthreads().
template <int BINS, int NWAVES = 32>
__device__ inline void topk_bin_wide(const unsigned int* hist, unsigned int wave_sums[NWAVES], int want,
                                     int& out_bin, int& out_above, int& out_cnt) {
    constexpr int PER_W = BINS / NWAVES;
    constexpr int PER_L = PER_W / 32;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int base = BINS - 1 - w * PER_W - lane * PER_L;
    unsigned int v[PER_L], s = 0;
#pragma unroll
    for (int j = 0; j < PER_L; ++j) {
        v[j] = hist[base - j];
        s += v[j];
    }
    unsigned int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up(incl, o, 32);
        if (lane >= o) incl += t;
    }
    if (lane == 31) wave_sums[w] = incl;
    __syncthreads();
    __shared__ int win_w_s, res_b_s, res_a_s, res_c_s;
    __shared__ unsigned int win_base_s;
    if (w == 0) {
        const unsigned int ws = (lane < NWAVES) ? wave_sums[lane] : 0u;
        unsigned int wi = ws;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int t = __shfl_up(wi, o, 32);
            if (lane >= o) wi += t;
        }
        const unsigned int wexcl = wi - ws;
        const uint64_t whit = __ballot(wi >= (unsigned int)want && wexcl < (unsigned int)want);
        const int ww = __ffsll((unsigned long long)whit) - 1;
        if (lane == ww) {
            win_w_s = ww;
            win_base_s = wexcl;
        }
    }
    __syncthreads();
    if (w == win_w_s) {
        const unsigned int tot_incl = win_base_s + incl;
        const unsigned int tot_excl = tot_incl - s;
        const uint64_t hit = __ballot(tot_incl >= (unsigned int)want && tot_excl < (unsigned int)want);
        const int src = __ffsll((unsigned long long)hit) - 1;
        if (lane == src) {
            unsigned int c = tot_excl;
            int b = base - (PER_L - 1);
            unsigned int cnt = v[PER_L - 1];
#pragma unroll
            for (int j = 0; j < PER_L; ++j) {
                if (c + v[j] >= (unsigned int)want) {
                    b = base - j;
                    cnt = v[j];
                    break;
                }
                c += v[j];
            }
            res_b_s = b;
            res_a_s = (int)c;
            res_c_s = (int)cnt;
        }
    }
    __syncthreads();
    out_bin = res_b_s;
    out_above = res_a_s;
    out_cnt = res_c_s;
}

// Warp-shuffle bitonic sort ascending for arr[0..k), 1 <= k <= 512 (arr must have 512 entries).
// Uses p = max(32, next_pow2(k)) so every participating wave32 is full (zero inactive-lane __shfl_xor hazards).
__device__ inline void bitonic_sort_u32_fast(uint32_t* arr, int k) {
    int p = 32;
    while (p < k) p <<= 1;
    const int tid = threadIdx.x;
    uint32_t val = (tid < k) ? arr[tid] : 0xFFFFFFFFu;
    if (tid < p) {
        const int lane = tid & 31;
        const bool wave_asc = (p == 32) ? true : ((tid & 32) == 0);
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool dir = (size < 32) ? ((lane & size) == 0) : wave_asc;
#pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const uint32_t other = __shfl_xor(val, stride, 32);
                const bool take_min = (((lane & stride) == 0) == dir);
                val = take_min ? (val < other ? val : other) : (val > other ? val : other);
            }
        }
        arr[tid] = val;
    }
    __syncthreads();
    for (int size = 64; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            if (tid < (p >> 1)) {
                const int blk = tid / stride;
                const int off = tid % stride;
                const int i = blk * (stride << 1) + off;
                const int j = i + stride;
                const bool up = (i & size) == 0;
                const uint32_t a = arr[i], b = arr[j];
                if ((a > b) == up) {
                    arr[i] = b;
                    arr[j] = a;
                }
            }
            __syncthreads();
        }
        if (tid < p) {
            uint32_t v = arr[tid];
            const bool dir = ((tid & size) == 0);
            const int lane = tid & 31;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const uint32_t other = __shfl_xor(v, stride, 32);
                const bool take_min = (((lane & stride) == 0) == dir);
                v = take_min ? (v < other ? v : other) : (v > other ? v : other);
            }
            arr[tid] = v;
        }
        __syncthreads();
    }
}

// Complete radix select over LDS-compacted Pass-0 boundary survivors surv[0..sn) and append the remaining rest0
// winners to out_ptr[count_s .. k). When WRITE_RAW64 is true writes original signed int64 keys; otherwise writes
// inverted low-32-bit positions ~(uint32_t)u.
template <int SHIFT0, bool WRITE_RAW64, int BLOCK = 1024, class OutPtr>
__device__ inline void finish_surv_lds(const uint64_t* surv, int sn, uint32_t ubin0, int rest0, int k,
                                       OutPtr out_ptr, int& count_s, unsigned int hist256[256]) {
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s;
    const int tid = threadIdx.x;
    if (tid == 0) {
        prefix_s = (uint64_t)ubin0 << SHIFT0;
        mask_s = (~0ull) << SHIFT0;
        want_s = rest0;
        done_s = 0;
    }
    __syncthreads();
    for (int sh = SHIFT0 - 8; sh >= 0; sh -= 8) {
        if (tid < 256) hist256[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        for (int i = tid; i < sn; i += BLOCK) {
            const uint64_t u = surv[i];
            if ((u & mask) == prefix) atomicAdd(&hist256[(u >> sh) & 0xff], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist256, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << sh);
                mask_s = mask | (0xffull << sh);
                done_s = (int)hist256[b] == rest;
            }
        }
        __syncthreads();
    }
    if constexpr ((SHIFT0 % 8) != 0) {
        if (!done_s) {
            constexpr int REM = SHIFT0 % 8;
            constexpr uint64_t RMASK = (1ull << REM) - 1ull;
            if (tid < 256) hist256[tid] = 0;
            __syncthreads();
            const uint64_t prefix = prefix_s, mask = mask_s;
            for (int i = tid; i < sn; i += BLOCK) {
                const uint64_t u = surv[i];
                if ((u & mask) == prefix) atomicAdd(&hist256[u & RMASK], 1u);
            }
            __syncthreads();
            if (tid < 32) {
                const int want = want_s;
                int b, above;
                topk_bin(hist256, want, b, above);
                if (tid == 0) {
                    want_s = want - above;
                    prefix_s = prefix | (uint64_t)b;
                    mask_s = ~0ull;
                }
            }
            __syncthreads();
        }
    }
    const uint64_t prefix = prefix_s, mask = mask_s;
    for (int i = tid; i < sn; i += BLOCK) {
        const uint64_t u = surv[i];
        if ((u & mask) > prefix) {
            const int at = atomicAdd(&count_s, 1);
            if constexpr (WRITE_RAW64) out_ptr[at] = (int64_t)(u ^ TOPK_SIGN_BIT);
            else out_ptr[at] = ~(uint32_t)u;
        }
    }
    __syncthreads();
    for (int i = tid; i < sn; i += BLOCK) {
        const uint64_t u = surv[i];
        if ((u & mask) == prefix) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) {
                if constexpr (WRITE_RAW64) out_ptr[at] = (int64_t)(u ^ TOPK_SIGN_BIT);
                else out_ptr[at] = ~(uint32_t)u;
            }
        }
    }
    __syncthreads();
}

// Stage 1 of fused pruned top-k: stream tmax[0..nt) (arbitrary nt >= k, zero kr[] VGPR overhead) and write the k
// largest tile maxima's inverted positions ~(uint32_t)key into tpos_s[0..k).
template <int WIDE_BITS>
__device__ inline void stage1_tmax_stream(const TF_GLOBAL int64_t* trow, int32_t nt, int32_t k,
                                          uint32_t* tpos_s, void* scratch_lds,
                                          unsigned int hist256[256], unsigned int wave_sums[32]) {
    constexpr int BINS = 1 << WIDE_BITS;
    constexpr int SHIFT0 = 64 - WIDE_BITS;
    constexpr int SURV_CAP = (WIDE_BITS == 12) ? 4096 : 2048;
    __shared__ int count_s, surv_n_s;
    const int tid = threadIdx.x;
    if (tid == 0) {
        count_s = 0;
        surv_n_s = 0;
    }
    unsigned int* histW = reinterpret_cast<unsigned int*>(scratch_lds);
    for (int i = tid; i < BINS; i += 1024) histW[i] = 0;
    __syncthreads();
    for (int i = tid; i < nt; i += 1024)
        atomicAdd(&histW[(uint32_t)(((uint64_t)trow[i] ^ TOPK_SIGN_BIT) >> SHIFT0)], 1u);
    __syncthreads();
    int bin0, above0, cnt0;
    topk_bin_wide<BINS>(histW, wave_sums, k, bin0, above0, cnt0);
    const int rest0 = k - above0;
    const uint32_t ubin0 = (uint32_t)bin0;
    if (cnt0 == rest0) {
        for (int i = tid; i < nt; i += 1024) {
            const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
            if ((uint32_t)(u >> SHIFT0) >= ubin0) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) tpos_s[at] = ~(uint32_t)u;
            }
        }
        __syncthreads();
        return;
    }
    if (cnt0 <= SURV_CAP) {
        uint64_t* surv = reinterpret_cast<uint64_t*>(scratch_lds);
        for (int i = tid; i < nt; i += 1024) {
            const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
            const uint32_t b = (uint32_t)(u >> SHIFT0);
            if (b > ubin0) tpos_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u;
            else if (b == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u;
        }
        __syncthreads();
        finish_surv_lds<SHIFT0, false>(surv, surv_n_s, ubin0, rest0, k, tpos_s, count_s, hist256);
        return;
    }
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s;
    if (tid == 0) {
        prefix_s = (uint64_t)ubin0 << SHIFT0;
        mask_s = (~0ull) << SHIFT0;
        want_s = rest0;
        done_s = 0;
    }
    __syncthreads();
    for (int sh = SHIFT0 - 8; sh >= 0; sh -= 8) {
        if (tid < 256) hist256[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        for (int i = tid; i < nt; i += 1024) {
            const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
            if ((u & mask) == prefix) atomicAdd(&hist256[(u >> sh) & 0xff], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist256, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << sh);
                mask_s = mask | (0xffull << sh);
                done_s = (int)hist256[b] == rest;
            }
        }
        __syncthreads();
    }
    if constexpr ((SHIFT0 % 8) != 0) {
        if (!done_s) {
            constexpr int REM = SHIFT0 % 8;
            constexpr uint64_t RMASK = (1ull << REM) - 1ull;
            if (tid < 256) hist256[tid] = 0;
            __syncthreads();
            const uint64_t prefix = prefix_s, mask = mask_s;
            for (int i = tid; i < nt; i += 1024) {
                const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
                if ((u & mask) == prefix) atomicAdd(&hist256[u & RMASK], 1u);
            }
            __syncthreads();
            if (tid < 32) {
                const int want = want_s;
                int b, above;
                topk_bin(hist256, want, b, above);
                if (tid == 0) {
                    want_s = want - above;
                    prefix_s = prefix | (uint64_t)b;
                    mask_s = ~0ull;
                }
            }
            __syncthreads();
        }
    }
    const uint64_t prefix = prefix_s, mask = mask_s;
    for (int i = tid; i < nt; i += 1024) {
        const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
        if ((u & mask) > prefix) tpos_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u;
    }
    __syncthreads();
    for (int i = tid; i < nt; i += 1024) {
        const uint64_t u = (uint64_t)trow[i] ^ TOPK_SIGN_BIT;
        if ((u & mask) == prefix) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) tpos_s[at] = ~(uint32_t)u;
        }
    }
    __syncthreads();
}
}  // namespace

// OPT-3: 12-bit Pass-0 wide radix select (4096 bins) + LDS survivor compaction (up to 4096 keys) + coalesced b128 loads
// for n <= 32768. Reduces Pass-0 LDS atomic collisions on clustered positive ReLU score exponents and finishes remaining
// digits purely in LDS; falls back to general 8-bit/4-bit passes on degenerate duplicate boundaries (e.g. INT64_MIN pad).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_i64(const int64_t* keys, int64_t ks, int32_t n, int32_t k,
                                                                           int64_t* top) {
    if (k <= 0 || n <= 0) return;
    constexpr int WIDE_BITS = 12;
    constexpr int BINS = 1 << WIDE_BITS;
    constexpr int SHIFT0 = 64 - WIDE_BITS;
    constexpr int SURV_CAP = 4096;
    __shared__ alignas(16) uint8_t scratch_lds[SURV_CAP * 8];
    __shared__ unsigned int hist256[256];
    __shared__ unsigned int wave_sums[32];
    __shared__ int count_s, surv_n_s;

    const TF_GLOBAL int64_t* row = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)keys) + (int64_t)blockIdx.x * ks;
    TF_GLOBAL int64_t* out = reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)top) + (int64_t)blockIdx.x * k;
    const int tid = threadIdx.x;
    const bool regs = n <= TOPK_REG * 1024;
    const bool aligned16 = ((((uint64_t)(uintptr_t)row) & 15ull) == 0ull);

    unsigned int* histW = reinterpret_cast<unsigned int*>(scratch_lds);
    for (int i = tid; i < BINS; i += 1024) histW[i] = 0;
    if (tid == 0) {
        count_s = 0;
        surv_n_s = 0;
    }
    __syncthreads();

    uint64_t kr[TOPK_REG];
    if (regs) {
        if (aligned16) {
#pragma unroll
            for (int p = 0; p < TOPK_REG / 2; ++p) {
                const int i = (tid + p * 1024) * 2;
                if (i + 1 < n) {
                    const tf_u32x4 v = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(row + i);
                    uint64_t pair[2];
                    __builtin_memcpy(pair, &v, 16);
                    const uint64_t u0 = pair[0] ^ TOPK_SIGN_BIT;
                    const uint64_t u1 = pair[1] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    kr[2 * p + 1] = u1;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                    atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
                } else if (i < n) {
                    const uint64_t u0 = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    kr[2 * p + 1] = 0ull;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p] = 0ull;
                    kr[2 * p + 1] = 0ull;
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < TOPK_REG / 2; ++p) {
                const int i = (tid + p * 1024) * 2;
                if (i < n) {
                    const uint64_t u0 = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p] = 0ull;
                }
                if (i + 1 < n) {
                    const uint64_t u1 = (uint64_t)row[i + 1] ^ TOPK_SIGN_BIT;
                    kr[2 * p + 1] = u1;
                    atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p + 1] = 0ull;
                }
            }
        }
    } else {
        for (int i = tid; i < n; i += 1024)
            atomicAdd(&histW[(uint32_t)(((uint64_t)row[i] ^ TOPK_SIGN_BIT) >> SHIFT0)], 1u);
    }
    __syncthreads();

    int bin0, above0, cnt0;
    topk_bin_wide<BINS>(histW, wave_sums, k, bin0, above0, cnt0);
    const int rest0 = k - above0;
    const uint32_t ubin0 = (uint32_t)bin0;

    if (cnt0 == rest0) {
        if (regs) {
#pragma unroll
            for (int p = 0; p < TOPK_REG / 2; ++p) {
                const int i = (tid + p * 1024) * 2;
                if (i < n && (uint32_t)(kr[2 * p] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) out[at] = (int64_t)(kr[2 * p] ^ TOPK_SIGN_BIT);
                }
                if (i + 1 < n && (uint32_t)(kr[2 * p + 1] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) out[at] = (int64_t)(kr[2 * p + 1] ^ TOPK_SIGN_BIT);
                }
            }
        } else {
            for (int i = tid; i < n; i += 1024) {
                if ((uint32_t)(((uint64_t)row[i] ^ TOPK_SIGN_BIT) >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) out[at] = row[i];
                }
            }
        }
        return;
    }

    if (cnt0 <= SURV_CAP) {
        uint64_t* surv = reinterpret_cast<uint64_t*>(scratch_lds);
        if (regs) {
#pragma unroll
            for (int p = 0; p < TOPK_REG / 2; ++p) {
                const int i = (tid + p * 1024) * 2;
                if (i < n) {
                    const uint64_t u0 = kr[2 * p];
                    const uint32_t b0 = (uint32_t)(u0 >> SHIFT0);
                    if (b0 > ubin0) out[atomicAdd(&count_s, 1)] = (int64_t)(u0 ^ TOPK_SIGN_BIT);
                    else if (b0 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u0;
                }
                if (i + 1 < n) {
                    const uint64_t u1 = kr[2 * p + 1];
                    const uint32_t b1 = (uint32_t)(u1 >> SHIFT0);
                    if (b1 > ubin0) out[atomicAdd(&count_s, 1)] = (int64_t)(u1 ^ TOPK_SIGN_BIT);
                    else if (b1 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u1;
                }
            }
        } else {
            for (int i = tid; i < n; i += 1024) {
                const uint64_t u = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                const uint32_t b = (uint32_t)(u >> SHIFT0);
                if (b > ubin0) out[atomicAdd(&count_s, 1)] = row[i];
                else if (b == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u;
            }
        }
        __syncthreads();
        finish_surv_lds<SHIFT0, true>(surv, surv_n_s, ubin0, rest0, k, out, count_s, hist256);
        return;
    }

    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s;
    if (tid == 0) {
        prefix_s = (uint64_t)ubin0 << SHIFT0;
        mask_s = (~0ull) << SHIFT0;
        want_s = rest0;
        done_s = 0;
    }
    __syncthreads();
    for (int sh = SHIFT0 - 8; sh >= 0; sh -= 8) {
        if (tid < 256) hist256[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        if (regs) {
#pragma unroll
            for (int p = 0; p < TOPK_REG / 2; ++p) {
                const int i = (tid + p * 1024) * 2;
                if (i < n && (kr[2 * p] & mask) == prefix) atomicAdd(&hist256[(kr[2 * p] >> sh) & 0xff], 1u);
                if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) atomicAdd(&hist256[(kr[2 * p + 1] >> sh) & 0xff], 1u);
            }
        } else {
            for (int i = tid; i < n; i += 1024) {
                const uint64_t u = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                if ((u & mask) == prefix) atomicAdd(&hist256[(u >> sh) & 0xff], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist256, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << sh);
                mask_s = mask | (0xffull << sh);
                done_s = (int)hist256[b] == rest;
            }
        }
        __syncthreads();
    }
    if constexpr ((SHIFT0 % 8) != 0) {
        if (!done_s) {
            constexpr int REM = SHIFT0 % 8;
            constexpr uint64_t RMASK = (1ull << REM) - 1ull;
            if (tid < 256) hist256[tid] = 0;
            __syncthreads();
            const uint64_t prefix = prefix_s, mask = mask_s;
            if (regs) {
#pragma unroll
                for (int p = 0; p < TOPK_REG / 2; ++p) {
                    const int i = (tid + p * 1024) * 2;
                    if (i < n && (kr[2 * p] & mask) == prefix) atomicAdd(&hist256[kr[2 * p] & RMASK], 1u);
                    if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) atomicAdd(&hist256[kr[2 * p + 1] & RMASK], 1u);
                }
            } else {
                for (int i = tid; i < n; i += 1024) {
                    const uint64_t u = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                    if ((u & mask) == prefix) atomicAdd(&hist256[u & RMASK], 1u);
                }
            }
            __syncthreads();
            if (tid < 32) {
                const int want = want_s;
                int b, above;
                topk_bin(hist256, want, b, above);
                if (tid == 0) {
                    want_s = want - above;
                    prefix_s = prefix | (uint64_t)b;
                    mask_s = ~0ull;
                }
            }
            __syncthreads();
        }
    }
    const uint64_t prefix = prefix_s, mask = mask_s;
    if (regs) {
#pragma unroll
        for (int p = 0; p < TOPK_REG / 2; ++p) {
            const int i = (tid + p * 1024) * 2;
            if (i < n && (kr[2 * p] & mask) > prefix)
                out[atomicAdd(&count_s, 1)] = (int64_t)(kr[2 * p] ^ TOPK_SIGN_BIT);
            if (i + 1 < n && (kr[2 * p + 1] & mask) > prefix)
                out[atomicAdd(&count_s, 1)] = (int64_t)(kr[2 * p + 1] ^ TOPK_SIGN_BIT);
        }
    } else {
        for (int i = tid; i < n; i += 1024) {
            const uint64_t u = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
            if ((u & mask) > prefix) out[atomicAdd(&count_s, 1)] = row[i];
        }
    }
    __syncthreads();
    if (regs) {
#pragma unroll
        for (int p = 0; p < TOPK_REG / 2; ++p) {
            const int i = (tid + p * 1024) * 2;
            if (i < n && (kr[2 * p] & mask) == prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) out[at] = (int64_t)(kr[2 * p] ^ TOPK_SIGN_BIT);
            }
            if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) out[at] = (int64_t)(kr[2 * p + 1] ^ TOPK_SIGN_BIT);
            }
        }
    } else {
        for (int i = tid; i < n; i += 1024) {
            const uint64_t u = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
            if ((u & mask) == prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) out[at] = row[i];
            }
        }
    }
}

// OPT-3 + Long-Context F32: Single-kernel fused pruned top-k selection (BN = 64, 1 <= k <= 512, arbitrary nt >= k),
// replacing the 5-kernel pipeline bit-for-bit (0-bit exact). Reads 4B fp32 scores from aux.index_rows_st / aux.index_dec
// (128 KiB/row, 2x less DRAM read traffic via b128 half-wave tile loads) and synthesizes exact int64 score keys in
// registers. Grid (rows, 1, 1), block 1024.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_pruned_f32(tf_ds_aux_topk_pruned_args a) {
    const int r = blockIdx.x;
    const int32_t n = a.n;
    const int32_t nt = a.nt;
    const int32_t k = a.k;
    if (r >= a.rows || k <= 0 || k > 512 || n <= 0 || nt < k) return;

    constexpr int WIDE_BITS = 11;
    constexpr int BINS = 1 << WIDE_BITS;
    constexpr int SHIFT0 = 64 - WIDE_BITS;
    constexpr int SURV_CAP = 2048;
    __shared__ alignas(16) uint8_t scratch_lds[SURV_CAP * 8];
    __shared__ unsigned int hist256[256];
    __shared__ unsigned int wave_sums[32];
    __shared__ uint32_t tpos_s[512];
    __shared__ uint32_t cols_s[512];
    __shared__ int count_s, surv_n_s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const TF_GLOBAL int64_t* tmax_row = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.tmax) + (int64_t)r * nt;
    stage1_tmax_stream<WIDE_BITS>(tmax_row, nt, k, tpos_s, scratch_lds, hist256, wave_sums);
    bitonic_sort_u32_fast(tpos_s, k);

    unsigned int* histW = reinterpret_cast<unsigned int*>(scratch_lds);
    for (int i = tid; i < BINS; i += 1024) histW[i] = 0;
    if (tid == 0) {
        count_s = 0;
        surv_n_s = 0;
    }
    __syncthreads();

    uint64_t kr[TOPK_REG];
    const TF_GLOBAL float* srow = reinterpret_cast<const TF_GLOBAL float*>((uintptr_t)a.keys) + (int64_t)r * a.ks;
    const bool aligned16 = ((((uint64_t)(uintptr_t)srow) & 15ull) == 0ull);
    const bool aligned8 = ((((uint64_t)(uintptr_t)srow) & 7ull) == 0ull);
    const bool fast_k512 = aligned16 && (k == 512) && (((int64_t)(tpos_s[511] & ~63u) + 64) <= (int64_t)n);
    if (fast_k512) {
        // 16 lanes x 4 floats (16B global_load_b128) = 64 floats (1 full tile); 2 tiles/wave x 8 iters.
        const int sub = lane >> 4;
        const int l16 = lane & 15;
        tf_u32x4 vbuf[8];
        uint32_t bt_arr[8];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const uint32_t bt0 = tpos_s[(wave * 2 + sub) + it * 64] & ~63u;
            bt_arr[it] = bt0 + (uint32_t)(l16 * 4);
            vbuf[it] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(srow + bt0 + l16 * 4);
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const uint32_t c = bt_arr[it];
            const uint64_t u0 = tf_ds_score_key(__uint_as_float(vbuf[it].x), (int32_t)c);
            const uint64_t u1 = tf_ds_score_key(__uint_as_float(vbuf[it].y), (int32_t)(c + 1u));
            const uint64_t u2 = tf_ds_score_key(__uint_as_float(vbuf[it].z), (int32_t)(c + 2u));
            const uint64_t u3 = tf_ds_score_key(__uint_as_float(vbuf[it].w), (int32_t)(c + 3u));
            kr[4 * it + 0] = u0;
            kr[4 * it + 1] = u1;
            kr[4 * it + 2] = u2;
            kr[4 * it + 3] = u3;
            atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
            atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
            atomicAdd(&histW[(uint32_t)(u2 >> SHIFT0)], 1u);
            atomicAdd(&histW[(uint32_t)(u3 >> SHIFT0)], 1u);
        }
    } else {
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (wave + it * 32 < k) {
                const uint32_t bt0 = tpos_s[wave + it * 32] & ~63u;
                const uint32_t c0 = bt0 + (uint32_t)(lane * 2);
                uint64_t u0, u1;
                if ((int64_t)bt0 + 64 <= (int64_t)n && aligned8) {
                    const tf_u32x2 v = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(srow + c0);
                    u0 = tf_ds_score_key(__uint_as_float(v.x), (int32_t)c0);
                    u1 = tf_ds_score_key(__uint_as_float(v.y), (int32_t)(c0 + 1u));
                } else {
                    u0 = ((int64_t)c0 < (int64_t)n) ? tf_ds_score_key(srow[c0], (int32_t)c0) : 0ull;
                    u1 = ((int64_t)(c0 + 1u) < (int64_t)n) ? tf_ds_score_key(srow[c0 + 1u], (int32_t)(c0 + 1u)) : 0ull;
                }
                kr[2 * it] = u0;
                kr[2 * it + 1] = u1;
                atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
            } else {
                kr[2 * it] = 0ull;
                kr[2 * it + 1] = 0ull;
            }
        }
    }
    __syncthreads();

    int bin0, above0, cnt0;
    topk_bin_wide<BINS>(histW, wave_sums, k, bin0, above0, cnt0);
    const int rest0 = k - above0;
    const uint32_t ubin0 = (uint32_t)bin0;

    if (cnt0 == rest0) {
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (wave + it * 32 < k) {
                if ((uint32_t)(kr[2 * it] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * it];
                }
                if ((uint32_t)(kr[2 * it + 1] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * it + 1];
                }
            }
        }
        __syncthreads();
    } else if (cnt0 <= SURV_CAP) {
        uint64_t* surv = reinterpret_cast<uint64_t*>(scratch_lds);
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (wave + it * 32 < k) {
                const uint64_t u0 = kr[2 * it];
                const uint64_t u1 = kr[2 * it + 1];
                const uint32_t b0 = (uint32_t)(u0 >> SHIFT0);
                const uint32_t b1 = (uint32_t)(u1 >> SHIFT0);
                if (b0 > ubin0) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u0;
                else if (b0 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u0;
                if (b1 > ubin0) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u1;
                else if (b1 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u1;
            }
        }
        __syncthreads();
        finish_surv_lds<SHIFT0, false>(surv, surv_n_s, ubin0, rest0, k, cols_s, count_s, hist256);
    } else {
        __shared__ uint64_t prefix_s, mask_s;
        __shared__ int want_s, done_s;
        if (tid == 0) {
            prefix_s = (uint64_t)ubin0 << SHIFT0;
            mask_s = (~0ull) << SHIFT0;
            want_s = rest0;
            done_s = 0;
        }
        __syncthreads();
        for (int sh = SHIFT0 - 8; sh >= 0; sh -= 8) {
            if (tid < 256) hist256[tid] = 0;
            __syncthreads();
            if (done_s) break;
            const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
            for (int it = 0; it < 16; ++it) {
                if (wave + it * 32 < k) {
                    if ((kr[2 * it] & mask) == prefix) atomicAdd(&hist256[(kr[2 * it] >> sh) & 0xff], 1u);
                    if ((kr[2 * it + 1] & mask) == prefix) atomicAdd(&hist256[(kr[2 * it + 1] >> sh) & 0xff], 1u);
                }
            }
            __syncthreads();
            if (tid < 32) {
                const int want = want_s;
                int b, above;
                topk_bin(hist256, want, b, above);
                if (tid == 0) {
                    const int rest = want - above;
                    want_s = rest;
                    prefix_s = prefix | ((uint64_t)b << sh);
                    mask_s = mask | (0xffull << sh);
                    done_s = (int)hist256[b] == rest;
                }
            }
            __syncthreads();
        }
        if constexpr ((SHIFT0 % 8) != 0) {
            if (!done_s) {
                constexpr int REM = SHIFT0 % 8;
                constexpr uint64_t RMASK = (1ull << REM) - 1ull;
                if (tid < 256) hist256[tid] = 0;
                __syncthreads();
                const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
                for (int it = 0; it < 16; ++it) {
                    if (wave + it * 32 < k) {
                        if ((kr[2 * it] & mask) == prefix) atomicAdd(&hist256[kr[2 * it] & RMASK], 1u);
                        if ((kr[2 * it + 1] & mask) == prefix) atomicAdd(&hist256[kr[2 * it + 1] & RMASK], 1u);
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    const int want = want_s;
                    int b, above;
                    topk_bin(hist256, want, b, above);
                    if (tid == 0) {
                        want_s = want - above;
                        prefix_s = prefix | (uint64_t)b;
                        mask_s = ~0ull;
                    }
                }
                __syncthreads();
            }
        }
        const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (wave + it * 32 < k) {
                if ((kr[2 * it] & mask) > prefix) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)kr[2 * it];
                if ((kr[2 * it + 1] & mask) > prefix) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)kr[2 * it + 1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            if (wave + it * 32 < k) {
                if ((kr[2 * it] & mask) == prefix) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * it];
                }
                if ((kr[2 * it + 1] & mask) == prefix) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * it + 1];
                }
            }
        }
        __syncthreads();
    }

    bitonic_sort_u32_fast(cols_s, k);
    const TF_GLOBAL int64_t* vis = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.vis);
    TF_GLOBAL int64_t* orow = reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.out) + (int64_t)r * k;
    const int64_t v = vis[r];
    if (tid < k) {
        const int64_t idx = (int64_t)cols_s[tid];
        orow[tid] = idx < v ? idx : -1LL;
    }
}

// kernels.topk_indices(score, k), then torch.where(top < vis, top, -1) (model.py attention_k, the candidate pool's
// layers), a row a block (1024 threads): each score's int64 key (its bits, -0 as +0 (score + 0.0), ordered as signed
// integers, above the inverted column: a total order, ties to the lower column), the k largest keys by a radix select
// (eight 8-bit digits from the top), their columns ascending (a bitonic sort), a column at or past vis[r] as -1.
// score [rows, n] fp32 (row stride ss), vis [rows] int64, out [rows, k] int64; k <= 2048 and k <= n (the candidate
// pool's top blocks: k = 2048).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_indices(const float* score, int64_t ss, int32_t n,
                                                                              int32_t k, const int64_t* vis,
                                                                              int64_t* out) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s, count_s;
    __shared__ int64_t cols[2048];
    const float* row = score + (int64_t)blockIdx.x * ss;
    const int tid = threadIdx.x;
    const bool regs = n <= TOPK_REG * 1024;
    float sr[TOPK_REG];
    if (regs) {
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j) {
            const int i = tid + j * 1024;
            sr[j] = i < n ? row[i] : 0.0f;
        }
    }
    if (tid == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        done_s = 0;
        count_s = 0;
    }
    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        if (regs) {
#pragma unroll
            for (int j = 0; j < TOPK_REG; ++j) {
                const int i = tid + j * 1024;
                if (i < n) {
                    const uint64_t u = tf_ds_score_key(sr[j], i);
                    if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
                }
            }
        } else {
            for (int i = tid; i < n; i += 1024) {
                const uint64_t u = tf_ds_score_key(row[i], i);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << (8 * d));
                mask_s = mask | (0xffull << (8 * d));
                done_s = (int)hist[b] == rest;   // keys are unique: bin b holds exactly rest keys
            }
        }
        __syncthreads();
    }
    // Keys are strictly unique (inverted column in low 32 bits), so whether we exited early (hist[b] == rest)
    // or finished digit 0 (hist[b] == 1 == rest), (u & mask) >= prefix matches exactly k columns.
    const uint64_t prefix = prefix_s, mask = mask_s;
    if (regs) {
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j) {
            const int i = tid + j * 1024;
            if (i < n && (tf_ds_score_key(sr[j], i) & mask) >= prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) cols[at] = i;
            }
        }
    } else {
        for (int i = tid; i < n; i += 1024) {
            if ((tf_ds_score_key(row[i], i) & mask) >= prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) cols[at] = i;
            }
        }
    }
    int p = 1;
    while (p < k) p <<= 1;
    for (int i = k + threadIdx.x; i < p; i += blockDim.x) cols[i] = 0x7FFFFFFFFFFFFFFFll;
    for (int size = 2; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < p; i += blockDim.x) {   // (p up to 2048: two elements a thread)
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const int64_t a = cols[i], b = cols[j];
                    if ((a > b) == up) {
                        cols[i] = b;
                        cols[j] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int64_t v = vis[blockIdx.x];
    int64_t* o = out + (int64_t)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = cols[i] < v ? cols[i] : -1;
}

// The indexer's selection when its top-k takes every key it scans (nb <= index_topk): kernels.topk_indices of all nb
// keys is 0 .. nb - 1 whatever the scores, then the visible mask: out[r, j] = j if j < vis[r] else -1. vis [rows] int64,
// out [rows, nb] int64; grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_iota_vis(const int64_t* vis, int64_t* out, int32_t nb) {
    const int r = blockIdx.y;
    const int64_t v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) {
        out[(int64_t)r * nb + j] = j < v ? (int64_t)j : -1;
    }
}

// rounds.py _candidates_fast where the pool takes every block (contexts up to nblocks * bsize keys): a row's block mask
// (torch's bool, as u8) = the block's maximum (amax: a NaN wins) above -inf, or the block is the row's newest,
// (vis - 1) // bsize (floor division). score [rows, nb * bsize] fp32 (row stride ss), vis [rows], out [rows, nb] (row
// stride os); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_cand_fast(const float* score, int64_t ss, int32_t nb, int32_t bsize,
                                                  const int64_t* vis, uint8_t* out, int64_t os) {
    const int r = blockIdx.y;
    const int64_t t = vis[r] - 1;
    const int64_t last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (int64_t)r * ss + (int64_t)b * bsize;
        bool nan = false, above = false;
        for (int j = 0; j < bsize; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > -__int_as_float(0x7f800000)) above = true;
        }
        out[(int64_t)r * os + b] = (uint8_t)((!nan && above) || b == last);
    }
}

// model.py _candidates / rounds.py _candidate_blocks, their first step: a row's block maxima of the scores (amax over
// blocks of bsize, the last block padded with -inf, a NaN wins), its newest block, (vis - 1) // bsize (floor
// division), pinned to +inf. score [rows, width] fp32 (row stride ss), vis [rows] int64, out [rows, nb] fp32 (row
// stride os), nb = ceil(width / bsize); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_block_max(const float* score, int64_t ss, int32_t width, int32_t bsize,
                                                  const int64_t* vis, float* out, int64_t os, int32_t nb) {
    const int r = blockIdx.y;
    const int64_t t = vis[r] - 1;
    const int64_t last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    const float ninf = -__int_as_float(0x7f800000);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (int64_t)r * ss + (int64_t)b * bsize;
        float m = ninf;
        bool nan = false;
        for (int j = 0; j < bsize && b * bsize + j < width; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > m) m = x;
        }
        float v = nan ? __int_as_float(0x7fc00000) : m;
        if (b == last) v = __int_as_float(0x7f800000);
        out[(int64_t)r * os + b] = v;
    }
}

// The pool from a row's top blocks idx [rows, k] (kernels.topk_indices of the block maxima bmax [rows, nb], row stride
// bs): model.py _candidates' mask (u8 [rows, nb], row stride ms: zeros, then each picked block whose maximum is above
// -inf) and/or rounds.py _candidate_blocks' list (int32 [rows, k]: the block, or -1 when its maximum is not above -inf).
// A row a block of threads.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_pool_pick(const float* bmax, int64_t bs, int32_t nb, const int64_t* idx, int32_t k,
                                                  uint8_t* mask, int64_t ms, int32_t* cblk) {
    const int r = blockIdx.x;
    const float ninf = -__int_as_float(0x7f800000);
    if (mask != nullptr) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) mask[(int64_t)r * ms + b] = 0;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const int64_t c = idx[(int64_t)r * k + j];
        const bool ok = (c >= 0 && c < nb) && (bmax[(int64_t)r * bs + c] > ninf);
        if (mask != nullptr && ok) mask[(int64_t)r * ms + c] = 1;
        if (cblk != nullptr) cblk[(int64_t)r * k + j] = ok ? (int)c : -1;
    }
}

// model.py apply_candidates: -inf at every position whose block the row's pool leaves out (mask u8 [rows, >= ceil(width
// / bsize)], row stride ms), in place. score [rows, width] fp32 (row stride ss); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_apply_pool(float* score, int64_t ss, int32_t width, int32_t bsize, const uint8_t* mask,
                                                   int64_t ms) {
    const int r = blockIdx.y;
    const float ninf = -__int_as_float(0x7f800000);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        if (!mask[(int64_t)r * ms + j / bsize]) score[(int64_t)r * ss + j] = ninf;
    }
}

// ops.rms_norm(x, w, eps) of rows of D bf16 values (D a multiple of 4, at least 128): out = bf16(w * (x * r)),
// r = rsqrt(mean(x * x) + eps). The mean is torch's reduce_kernel's for a contiguous last dim (Reduce.cuh,
// vectorize_input): lane l of the row's L lanes (blockDim.x) sums the 4-wide vectors l, l + L, ... into four
// accumulators, combined in order; lanes above a warp fold in through shared memory (offsets L/2 .. 32), then a warp
// shuffle with decreasing offsets; times `factor` (torch's float(rows) / (rows * D)). Block (L, H): a row a y.
extern "C" __global__ void __launch_bounds__(512) tf_ds_aux_rms_norm(const tf_ds_bf16* x, int64_t ldx, const tf_ds_bf16* w,
                                                 tf_ds_bf16* out, int64_t ldo, int32_t rows, int32_t D, float factor,
                                                 float eps) {
    extern __shared__ float shared[];   // L * H floats when L > 32
    __shared__ float rs[64];            // each row's r
    const int L = blockDim.x;
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool live = row < rows;
    const tf_ds_bf16* xr = x + (int64_t)(live ? row : 0) * ldx;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    if (live) {
        for (int idx = lane; idx * 4 + 3 < D; idx += L) {
            const float a = __bfloat162float(xr[idx * 4 + 0]);
            const float b = __bfloat162float(xr[idx * 4 + 1]);
            const float c = __bfloat162float(xr[idx * 4 + 2]);
            const float d = __bfloat162float(xr[idx * 4 + 3]);
            acc0 = __fadd_rn(acc0, __fmul_rn(a, a));
            acc1 = __fadd_rn(acc1, __fmul_rn(b, b));
            acc2 = __fadd_rn(acc2, __fmul_rn(c, c));
            acc3 = __fadd_rn(acc3, __fmul_rn(d, d));
        }
    }
    float v = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
    int dim_x = L;
    if (L > 32) {
        const int base = threadIdx.x + threadIdx.y * L;
        shared[base] = v;
        for (int offset = L / 2; offset >= 32; offset >>= 1) {
            __syncthreads();
            if (lane < offset && lane + offset < L) {
                v = __fadd_rn(v, shared[base + offset]);
                shared[base] = v;
            }
        }
        dim_x = 32;
    }
    __syncthreads();
    for (int offset = dim_x >> 1; offset > 0; offset >>= 1) v = __fadd_rn(v, __shfl_down(v, offset, 32));
    if (lane == 0) rs[threadIdx.y] = rsqrtf(__fadd_rn(__fmul_rn(v, factor), eps));
    __syncthreads();
    if (!live) return;
    const float r = rs[threadIdx.y];
    tf_ds_bf16* o = out + (int64_t)row * ldo;
    for (int j = lane; j < D; j += L) {
        const float y = __fmul_rn(__bfloat162float(xr[j]), r);
        o[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(w[j]), y));
    }
}

// _compress at ratio 2 after its two fp32 projections: kv, score [G, 2, C] -> out bf16 [G, C] =
// bf16((kv * score.softmax(dim=1)).sum(1)) at torch's rounding points: the spatial softmax over the pair (max, the
// sum of exp(s - max) from 0, then exp(s - max) / sum), the products, and the pair's sum as reduce_kernel's
// thread_reduce_impl adds it (four accumulators from 0, two of them used, combined in order).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_compress2(const float* kv, const float* score, tf_ds_bf16* out, int32_t G, int32_t C) {
    const int64_t n = (int64_t)G * C;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t g = i / C, c = i % C;
        const float s0 = score[(g * 2) * C + c];
        const float s1 = score[(g * 2 + 1) * C + c];
        float m = -3.402823466e+38f;   // numeric_limits<float>::lowest()
        m = m < s0 ? s0 : m;
        m = m < s1 ? s1 : m;
        const float e0 = expf(__fsub_rn(s0, m));
        const float e1 = expf(__fsub_rn(s1, m));
        float sum = 0.f;
        sum = __fadd_rn(sum, e0);
        sum = __fadd_rn(sum, e1);
        const float p0 = __fdiv_rn(e0, sum);
        const float p1 = __fdiv_rn(e1, sum);
        const float y0 = __fmul_rn(kv[(g * 2) * C + c], p0);
        const float y1 = __fmul_rn(kv[(g * 2 + 1) * C + c], p1);
        float t = __fadd_rn(__fadd_rn(0.f, y0), __fadd_rn(0.f, y1));
        t = __fadd_rn(t, 0.f);
        t = __fadd_rn(t, 0.f);
        out[i] = __float2bfloat16_rn(t);
    }
}

// ops.rope_(x[..., off : off + 2 * half], f) of n rows (bf16, row stride ldx), in place: (a + b i)(c + d i), d negated
// for the inverse (f.conj()), each part rounded to bf16. f = complex(cos, sin) at table row pos[r] (fp32 [*, half]).
// torch's complex<float> multiply is a*c - b*d, a*d + b*c, and its CUDA build contracts each into one fused
// multiply-add over the other product: fma(a, c, -(b*d)) and fma(b, c, a*d) (the bytes of torch.mul on GB10, the
// four other roundings of the pair differ: zrec_torchlab.py).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_rope(tf_ds_bf16* x, int64_t ldx, int32_t off, const float* cos,
                                             const float* sin, const int64_t* pos, int32_t n, int32_t half, int32_t inverse) {
    const int64_t total = (int64_t)n * half;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / half, k = i % half;
        tf_ds_bf16* p = x + r * ldx + off + 2 * k;
        const float a = __bfloat162float(p[0]);
        const float b = __bfloat162float(p[1]);
        const int64_t t = pos[r] * half + k;
        const float c = cos[t];
        const float d = inverse ? -sin[t] : sin[t];
        p[0] = __float2bfloat16_rn(__fmaf_rn(a, c, -__fmul_rn(b, d)));
        p[1] = __float2bfloat16_rn(__fmaf_rn(b, c, __fmul_rn(a, d)));
    }
}

// The indexer's head weights (model.py attention_k): wts = wl.to(bf16) * s, wl fp32: rounded to bf16, then times the
// Python scalar as torch's mul with a scalar computes it (fp32 opmath: float(bf16) * float(s)), rounded to bf16 again.
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_bf16_scale(const float* in, tf_ds_bf16* out, uint64_t count, float s) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(in[i])), s));
}

// A DSpark tap as the prompt forward takes it, h.to(fp32).mean(1).to(bf16) over the 4 streams: torch's reduce_kernel
// over the middle dim (a thread an output: four accumulators from 0, one value each, combined in order; too few
// values a thread to split them over the block), times MeanOps' factor 0.25, rounded to bf16. h [rows, 4, D] bf16,
// out [rows, D] (row stride os).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_hc_mean4(const tf_ds_bf16* h, tf_ds_bf16* out, int64_t os, int32_t rows,
                                                 int32_t D) {
    const int64_t total = (int64_t)rows * D;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / D, d = i % D;
        const tf_ds_bf16* x = h + r * 4 * D + d;
        const float a0 = __fadd_rn(0.f, __bfloat162float(x[0]));
        const float a1 = __fadd_rn(0.f, __bfloat162float(x[D]));
        const float a2 = __fadd_rn(0.f, __bfloat162float(x[2 * D]));
        const float a3 = __fadd_rn(0.f, __bfloat162float(x[3 * D]));
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
        out[r * os + d] = __float2bfloat16_rn(__fmul_rn(s, 0.25f));
    }
}

/* OPT-F7: native HIP fused top-k selection on int64 keys (1 <= k <= 512, k <= n <= 4096), replacing Triton _topk_sel
 * bit-for-bit (0-bit exact). 512 threads (16 waves, 3 WGs/WGP on gfx1151, 0 spills): 11-bit Pass-0 wide radix select
 * + LDS survivor compaction + warp-shuffle bitonic sort + vis mask. Grid (rows, 1, 1), block 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_aux_topk_sel(tf_ds_aux_topk_sel_args a) {
    const int r = blockIdx.x;
    const int32_t n = a.n;
    const int32_t k = a.k;
    if (r >= a.rows || k <= 0 || k > 512 || n < k || n > 4096) return;

    constexpr int WIDE_BITS = 11;
    constexpr int BINS = 1 << WIDE_BITS;
    constexpr int SHIFT0 = 64 - WIDE_BITS;
    constexpr int SURV_CAP = 2048;
    __shared__ alignas(16) uint8_t scratch_lds[SURV_CAP * 8];
    __shared__ unsigned int hist256[256];
    __shared__ unsigned int wave_sums[16];
    __shared__ uint32_t cols_s[512];
    __shared__ int count_s, surv_n_s;

    const int tid = threadIdx.x;
    const TF_GLOBAL int64_t* row = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.keys) + (int64_t)r * a.ks;

    if (k == n) {
        if (tid < k) cols_s[tid] = ~(uint32_t)(uint64_t)row[tid];
        __syncthreads();
    } else {
        unsigned int* histW = reinterpret_cast<unsigned int*>(scratch_lds);
        for (int i = tid; i < BINS; i += 512) histW[i] = 0;
        if (tid == 0) {
            count_s = 0;
            surv_n_s = 0;
        }
        __syncthreads();

        uint64_t kr[8];
        const bool aligned16 = ((((uint64_t)(uintptr_t)row) & 15ull) == 0ull);
        if (aligned16) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i + 1 < n) {
                    const tf_u32x4 v = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(row + i);
                    uint64_t pair[2];
                    __builtin_memcpy(pair, &v, 16);
                    const uint64_t u0 = pair[0] ^ TOPK_SIGN_BIT;
                    const uint64_t u1 = pair[1] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    kr[2 * p + 1] = u1;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                    atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
                } else if (i < n) {
                    const uint64_t u0 = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    kr[2 * p + 1] = 0ull;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p] = 0ull;
                    kr[2 * p + 1] = 0ull;
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i < n) {
                    const uint64_t u0 = (uint64_t)row[i] ^ TOPK_SIGN_BIT;
                    kr[2 * p] = u0;
                    atomicAdd(&histW[(uint32_t)(u0 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p] = 0ull;
                }
                if (i + 1 < n) {
                    const uint64_t u1 = (uint64_t)row[i + 1] ^ TOPK_SIGN_BIT;
                    kr[2 * p + 1] = u1;
                    atomicAdd(&histW[(uint32_t)(u1 >> SHIFT0)], 1u);
                } else {
                    kr[2 * p + 1] = 0ull;
                }
            }
        }
        __syncthreads();

        int bin0, above0, cnt0;
        topk_bin_wide<BINS, 16>(histW, wave_sums, k, bin0, above0, cnt0);
        const int rest0 = k - above0;
        const uint32_t ubin0 = (uint32_t)bin0;

        if (cnt0 == rest0) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i < n && (uint32_t)(kr[2 * p] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * p];
                }
                if (i + 1 < n && (uint32_t)(kr[2 * p + 1] >> SHIFT0) >= ubin0) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * p + 1];
                }
            }
            __syncthreads();
        } else if (cnt0 <= SURV_CAP) {
            uint64_t* surv = reinterpret_cast<uint64_t*>(scratch_lds);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i < n) {
                    const uint64_t u0 = kr[2 * p];
                    const uint32_t b0 = (uint32_t)(u0 >> SHIFT0);
                    if (b0 > ubin0) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u0;
                    else if (b0 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u0;
                }
                if (i + 1 < n) {
                    const uint64_t u1 = kr[2 * p + 1];
                    const uint32_t b1 = (uint32_t)(u1 >> SHIFT0);
                    if (b1 > ubin0) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)u1;
                    else if (b1 == ubin0) surv[atomicAdd(&surv_n_s, 1)] = u1;
                }
            }
            __syncthreads();
            finish_surv_lds<SHIFT0, false, 512>(surv, surv_n_s, ubin0, rest0, k, cols_s, count_s, hist256);
        } else {
            __shared__ uint64_t prefix_s, mask_s;
            __shared__ int want_s, done_s;
            if (tid == 0) {
                prefix_s = (uint64_t)ubin0 << SHIFT0;
                mask_s = (~0ull) << SHIFT0;
                want_s = rest0;
                done_s = 0;
            }
            __syncthreads();
            for (int sh = SHIFT0 - 8; sh >= 0; sh -= 8) {
                if (tid < 256) hist256[tid] = 0;
                __syncthreads();
                if (done_s) break;
                const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = (tid + p * 512) * 2;
                    if (i < n && (kr[2 * p] & mask) == prefix) atomicAdd(&hist256[(kr[2 * p] >> sh) & 0xff], 1u);
                    if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) atomicAdd(&hist256[(kr[2 * p + 1] >> sh) & 0xff], 1u);
                }
                __syncthreads();
                if (tid < 32) {
                    const int want = want_s;
                    int b, above;
                    topk_bin(hist256, want, b, above);
                    if (tid == 0) {
                        const int rest = want - above;
                        want_s = rest;
                        prefix_s = prefix | ((uint64_t)b << sh);
                        mask_s = mask | (0xffull << sh);
                        done_s = (int)hist256[b] == rest;
                    }
                }
                __syncthreads();
            }
            if (!done_s) {
                constexpr int REM = SHIFT0 % 8;
                constexpr uint64_t RMASK = (1ull << REM) - 1ull;
                if (tid < 256) hist256[tid] = 0;
                __syncthreads();
                const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = (tid + p * 512) * 2;
                    if (i < n && (kr[2 * p] & mask) == prefix) atomicAdd(&hist256[kr[2 * p] & RMASK], 1u);
                    if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) atomicAdd(&hist256[kr[2 * p + 1] & RMASK], 1u);
                }
                __syncthreads();
                if (tid < 32) {
                    const int want = want_s;
                    int b, above;
                    topk_bin(hist256, want, b, above);
                    if (tid == 0) {
                        want_s = want - above;
                        prefix_s = prefix | (uint64_t)b;
                        mask_s = ~0ull;
                    }
                }
                __syncthreads();
            }
            const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i < n && (kr[2 * p] & mask) > prefix) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)kr[2 * p];
                if (i + 1 < n && (kr[2 * p + 1] & mask) > prefix) cols_s[atomicAdd(&count_s, 1)] = ~(uint32_t)kr[2 * p + 1];
            }
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int i = (tid + p * 512) * 2;
                if (i < n && (kr[2 * p] & mask) == prefix) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * p];
                }
                if (i + 1 < n && (kr[2 * p + 1] & mask) == prefix) {
                    const int at = atomicAdd(&count_s, 1);
                    if (at < k) cols_s[at] = ~(uint32_t)kr[2 * p + 1];
                }
            }
            __syncthreads();
        }
    }

    bitonic_sort_u32_fast(cols_s, k);
    const TF_GLOBAL int64_t* vis = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.vis);
    TF_GLOBAL int64_t* orow = reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.out) + (int64_t)r * k;
    const int64_t v = vis[r];
    if (tid < k) {
        const uint32_t col = cols_s[tid];
        const int64_t idx = (int64_t)(uint64_t)col;
        orow[tid] = (col != 0xFFFFFFFFu && idx < v) ? idx : -1LL;
    }
}

/* OPT-F7: native HIP top-k finish (replaces Triton _topk_finish, 0-bit exact). Grid (rows, 1, 1), block 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_aux_topk_finish(tf_ds_aux_topk_sel_args a) {
    const int r = blockIdx.x;
    const int32_t k = a.k;
    if (r >= a.rows || k <= 0 || k > 512) return;
    __shared__ uint32_t cols_s[512];
    const int tid = threadIdx.x;
    const TF_GLOBAL int64_t* top = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.keys) + (int64_t)r * k;
    if (tid < k) cols_s[tid] = ~(uint32_t)(uint64_t)top[tid];
    __syncthreads();
    bitonic_sort_u32_fast(cols_s, k);
    const int64_t v = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.vis)[r];
    TF_GLOBAL int64_t* orow = reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.out) + (int64_t)r * k;
    if (tid < k) {
        const uint32_t col = cols_s[tid];
        const int64_t idx = (int64_t)(uint64_t)col;
        orow[tid] = (col != 0xFFFFFFFFu && idx < v) ? idx : -1LL;
    }
}

/* OPT-F7: native HIP gather_tiles (replaces Triton _gather_tiles, BN=64, 0-bit exact). Grid (rows, k, 1), block 64. */
extern "C" __global__ void __launch_bounds__(64) tf_ds_aux_gather_tiles(tf_ds_aux_topk_sel_args a) {
    const int r = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= a.rows || j >= a.k) return;
    const int64_t pos = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.vis)[(int64_t)r * a.k + j];
    const int64_t t = (pos >= 0) ? ((pos >> 6) << 6) + tid : -1LL;
    int64_t val = TOPK_PAD_KEY;
    if (pos >= 0 && t < (int64_t)a.n) {
        val = reinterpret_cast<const TF_GLOBAL int64_t*>((uintptr_t)a.keys)[(int64_t)r * a.ks + t];
    }
    reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.out)[((int64_t)r * a.k + j) * 64 + tid] = val;
}

/* OPT-F7: native HIP score_keys (replaces Triton _score_keys, TB=64, 0-bit exact). Grid (rows, ceil(n/256), 1), block 256. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_score_keys(tf_ds_aux_score_keys_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int t = blockIdx.y * 256 + tid;
    const bool ok = t < a.n;

    int64_t key = TOPK_PAD_KEY;
    if (ok) {
        const float sc = reinterpret_cast<const TF_GLOBAL float*>((uintptr_t)a.score)[(int64_t)r * a.n + t];
        key = (int64_t)(tf_ds_score_key(sc, t) ^ TOPK_SIGN_BIT);
        reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.out)[(int64_t)r * a.n + t] = key;
    }
    if ((a.flags & 1) == 0) return;

    // Reduce signed int64 max per 64-key tile (2 waves/tile, 4 tiles/WG).
    uint32_t lo = (uint32_t)(uint64_t)key;
    uint32_t hi = (uint32_t)((uint64_t)key >> 32);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t olo = __shfl_xor(lo, off, 32);
        const uint32_t ohi = __shfl_xor(hi, off, 32);
        const int64_t cur = (int64_t)(((uint64_t)hi << 32) | lo);
        const int64_t oth = (int64_t)(((uint64_t)ohi << 32) | olo);
        if (oth > cur) {
            lo = olo;
            hi = ohi;
        }
    }
    __shared__ int64_t s_wmax[8];
    if (lane == 0) s_wmax[wave] = (int64_t)(((uint64_t)hi << 32) | lo);
    __syncthreads();
    if (tid < 4) {
        const int tile_id = blockIdx.y * 4 + tid;
        if (tile_id < a.nt) {
            const int64_t m0 = s_wmax[2 * tid];
            const int64_t m1 = s_wmax[2 * tid + 1];
            reinterpret_cast<TF_GLOBAL int64_t*>((uintptr_t)a.tmax)[(int64_t)r * a.nt + tile_id] = m0 > m1 ? m0 : m1;
        }
    }
}
