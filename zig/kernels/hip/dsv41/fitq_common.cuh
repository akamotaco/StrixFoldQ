/* Shared gfx1151 (wave32) device primitives for FITQ 2.0 and dense HIP kernels.
 * Included by fitq2_linear.hip, fitq2_moe.hip, dense.hip, and aux*.hip.
 * Tracked as a build input in zig/build/hip_dsv41.zig. */
#ifndef TF_DS_HIP_FITQ_COMMON_CUH
#define TF_DS_HIP_FITQ_COMMON_CUH

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "dsv41 FITQ/dense HIP kernels require wave32 execution (AMD gfx11)."
#endif
#endif

using tf_ds_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using tf_ds_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using tf_ds_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using tf_ds_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using tf_ds_f32x4_t = float __attribute__((ext_vector_type(4)));

#if defined(__HIP_DEVICE_COMPILE__)
template <typename T>
using tf_ds_gptr_t = T __attribute__((address_space(1)))*;
template <typename T>
using tf_ds_cgptr_t = const T __attribute__((address_space(1)))*;
#else
template <typename T>
using tf_ds_gptr_t = T*;
template <typename T>
using tf_ds_cgptr_t = const T*;
#endif

template <typename T>
static __device__ __forceinline__ tf_ds_cgptr_t<T> tf_ds_gconst(uint64_t addr) {
    return reinterpret_cast<tf_ds_cgptr_t<T>>(static_cast<uintptr_t>(addr));
}

template <typename T>
static __device__ __forceinline__ tf_ds_gptr_t<T> tf_ds_gmut(uint64_t addr) {
    return reinterpret_cast<tf_ds_gptr_t<T>>(static_cast<uintptr_t>(addr));
}

static __device__ __forceinline__ float tf_ds_readfirstlane_f32(float v) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
}

static __device__ __forceinline__ tf_ds_i32x8_t tf_ds_wmma_i8(
    tf_ds_i32x4_t a, tf_ds_i32x4_t b, tf_ds_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ int32_t tf_ds_sdot4(uint32_t q_s8, uint32_t a_s8, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(q_s8), true,
                                   static_cast<int32_t>(a_s8), acc, false);
}

static __device__ __forceinline__ uint32_t tf_ds_xor_lane16_u32(uint32_t v) {
    const int x = static_cast<int>(v);
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
}

template <int M>
static __device__ __forceinline__ float tf_ds_xor_lane_f32(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) {
        return __int_as_float(
            __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(
            __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
    }
}

template <int M>
static __device__ __forceinline__ void tf_ds_wht_stage(float v[4], int lane) {
    const float sign = (lane & M) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = fmaf(v[i], sign, tf_ds_xor_lane_f32<M>(v[i]));
}

static __device__ __forceinline__ void tf_ds_wht64_lane(float v[4], int lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    tf_ds_wht_stage<1>(v, lane);
    tf_ds_wht_stage<2>(v, lane);
    tf_ds_wht_stage<4>(v, lane);
    tf_ds_wht_stage<8>(v, lane);
}

static __device__ __forceinline__ void tf_ds_wht64(float v[4]) {
    tf_ds_wht64_lane(v, threadIdx.x & 31);
}

static __device__ __forceinline__ void tf_ds_wht128_lane(float v[4], int lane) {
    tf_ds_wht64_lane(v, lane);
    tf_ds_wht_stage<16>(v, lane);
}

static __device__ __forceinline__ void tf_ds_wht128(float v[4]) {
    tf_ds_wht128_lane(v, threadIdx.x & 31);
}

static __device__ __forceinline__ void tf_ds_load_bf16x4(const uint16_t* p, float out[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
}

#if defined(__HIP_DEVICE_COMPILE__)
static __device__ __forceinline__ void tf_ds_load_bf16x4(tf_ds_cgptr_t<uint16_t> p, float out[4]) {
    const tf_ds_u32x2_t raw = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(p);
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
}
#endif

static __device__ __forceinline__ void tf_ds_lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

/* Native workgroup release fence + s_barrier: guarantees LDS visibility without emitting buffer_gl0_inv
 * and without clobbering invariant kernarg loads across barriers in tight-VGPR loops. */
static __device__ __forceinline__ void tf_ds_lds_sync_wg() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
}

static __device__ __forceinline__ uint32_t tf_ds_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

static __device__ __forceinline__ uint16_t tf_ds_bf16_rne_u16(float f) {
    return static_cast<uint16_t>(tf_ds_bf16_rne(f));
}

static __device__ __forceinline__ uint16_t tf_ds_bf16_rne_finite_u16(float f) {
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float tf_ds_bf16_round_f32(float f) {
    return __uint_as_float(tf_ds_bf16_rne(f) << 16);
}

static __device__ __forceinline__ bool tf_ds_tile_swizzle(
    int bid, int num_m, int num_n, int group_m, int& tile_m, int& tile_n) {
    if (bid < 0 || bid >= num_m * num_n) return false;
    const int tiles_per_grp = group_m * num_n;
    const int grp = bid / tiles_per_grp;
    const int first_m = grp * group_m;
    const int gm = min(num_m - first_m, group_m);
    const int rem = bid - grp * tiles_per_grp;
    tile_m = first_m + (rem % gm);
    tile_n = rem / gm;
    return tile_m < num_m && tile_n < num_n;
}

template <int M>
static __device__ __forceinline__ int32_t tf_ds_xor_lane_i32(int32_t v) {
    if constexpr (M == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, v, 0x160 + M, 0xF, 0xF, false);
    }
}

static __device__ __forceinline__ float tf_ds_wave_sum(float v) {
    v += tf_ds_xor_lane_f32<16>(v);
    v += tf_ds_xor_lane_f32<8>(v);
    v += tf_ds_xor_lane_f32<4>(v);
    v += tf_ds_xor_lane_f32<2>(v);
    v += tf_ds_xor_lane_f32<1>(v);
    return v;
}

static __device__ __forceinline__ float tf_ds_wave_max(float v) {
    v = fmaxf(v, tf_ds_xor_lane_f32<16>(v));
    v = fmaxf(v, tf_ds_xor_lane_f32<8>(v));
    v = fmaxf(v, tf_ds_xor_lane_f32<4>(v));
    v = fmaxf(v, tf_ds_xor_lane_f32<2>(v));
    v = fmaxf(v, tf_ds_xor_lane_f32<1>(v));
    return v;
}

static __device__ __forceinline__ int32_t tf_ds_wave_sum_i32(int32_t v) {
    v += tf_ds_xor_lane_i32<16>(v);
    v += tf_ds_xor_lane_i32<8>(v);
    v += tf_ds_xor_lane_i32<4>(v);
    v += tf_ds_xor_lane_i32<2>(v);
    v += tf_ds_xor_lane_i32<1>(v);
    return v;
}

static __device__ __forceinline__ float tf_ds_act_swiglu_clamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        u = u < -limit ? -limit : (u > limit ? limit : u);
        g = g > limit ? limit : g;
    }
    return (g / (1.0f + expf(-g))) * u;
}

/* Shared E4M3 (fn) byte -> fp32 decode (bias 7, subnormal step 2^-9, S.1111.111 NaN). */
static __device__ __forceinline__ float tf_ds_e4m3_decode(uint32_t c) {
    c &= 0xFFu;
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
    if ((c & 0x7Fu) == 0x7Fu) v = __uint_as_float(0x7FC00000u);
    return (c & 0x80u) ? -v : v;
}

static __device__ __forceinline__ tf_ds_u32x2_t tf_ds_pack_bf16x4(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v0)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v1)) << 16);
    const uint32_t hi = static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v2)) |
                        (static_cast<uint32_t>(tf_ds_bf16_rne_finite_u16(v3)) << 16);
    return {lo, hi};
}

static __device__ __forceinline__ uint16_t tf_ds_f16_rne_clamped_u16(float f) {
    const float c = fminf(fmaxf(f, -65504.0f), 65504.0f);
    const __half h = __float2half_rn(c);
    uint16_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ tf_ds_u32x2_t tf_ds_pack_f16x4(float v0, float v1, float v2, float v3) {
    const uint32_t lo = static_cast<uint32_t>(tf_ds_f16_rne_clamped_u16(v0)) |
                        (static_cast<uint32_t>(tf_ds_f16_rne_clamped_u16(v1)) << 16);
    const uint32_t hi = static_cast<uint32_t>(tf_ds_f16_rne_clamped_u16(v2)) |
                        (static_cast<uint32_t>(tf_ds_f16_rne_clamped_u16(v3)) << 16);
    return {lo, hi};
}

static __device__ __forceinline__ float tf_ds_f16_lo(uint32_t w) {
    const uint16_t u = static_cast<uint16_t>(w & 0xFFFFu);
    __half h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

static __device__ __forceinline__ float tf_ds_f16_hi(uint32_t w) {
    const uint16_t u = static_cast<uint16_t>(w >> 16);
    __half h;
    __builtin_memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

/* Anti-tail-merge non-temporal store: prevents LLVM from merging NT and cached store tails and dropping `slc`. */
template <typename T, typename Ptr>
static __device__ __forceinline__ void tf_ds_nt_store(T val, Ptr ptr) {
    __builtin_nontemporal_store(val, ptr);
    asm volatile("" ::: "memory");
}

/* Hardware 1-cycle exp matching Triton tl.exp (v_mul_f32(x, log2e) + v_exp_f32 + subnormal guard). */
static __device__ __forceinline__ float tf_ds_triton_expf(float x) {
    const float kLog2e = __uint_as_float(0x3fb8aa3bu);
    const float prod = x * kLog2e;
    const bool sub = prod < -126.0f;
    const float arg = sub ? fmaf(kLog2e, x, 64.0f) : prod;
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(arg));
    return sub ? ldexpf(r, -64) : r;
}

/* Hardware 1-cycle sqrt matching Triton tl.sqrt (raw v_sqrt_f32 without OCML Newton-Raphson refinement). */
static __device__ __forceinline__ float tf_ds_triton_sqrtf(float x) {
    float r;
    asm volatile("v_sqrt_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

/* Exact Triton RDNA3 wave32 reduction tree (row_shr:8,4,2,1 + permlanex16); final sum lands in lane 31. */
static __device__ __forceinline__ float tf_ds_wave_red_dpp_triton(float v) {
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x118, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x114, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x112, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x111, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0xffffffffu, 0xffffffffu, false, false));
    return v;
}

/* Shared E2M1 FP4 nibble decode (0-bit exact). */
static __device__ __forceinline__ float tf_ds_e2m1_decode(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t bits = m >= 2u ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : (m == 1u ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((c & 8u) << 28));
}

/* Indexer total-order score key: unsigned order (sign-flipped) or signed int64 order. */
static __device__ __forceinline__ uint64_t tf_ds_score_key_u64(float x, int32_t j) {
    uint32_t bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;
    const int32_t sb = static_cast<int32_t>(bits);
    const int32_t ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    const uint64_t key = (static_cast<uint64_t>(static_cast<int64_t>(ordered)) << 32) |
                         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(j));
    return key ^ 0x8000000000000000ull;
}

static __device__ __forceinline__ int64_t tf_ds_score_key_i64(float x, int32_t j) {
    return static_cast<int64_t>(tf_ds_score_key_u64(x, j) ^ 0x8000000000000000ull);
}

/* NaN-aware deterministic argmax comparator: NaN > finite, larger value wins, ties go to lower index. */
static __device__ __forceinline__ bool tf_ds_better_f32_i32(float v, int i, float bv, int bi) {
    const bool n1 = (v != v);
    const bool n2 = (bv != bv);
    return (n1 && (!n2 || i < bi)) || (!n1 && !n2 && (v > bv || (v == bv && i < bi)));
}

/* Shared Block-128 output WHT128 + out_signs unrotate from swizzled LDS row into 4 FP32 registers. */
template <typename SignPtr>
static __device__ __forceinline__ void tf_ds_unrotate_out128_reg(
    const float* __restrict__ y, SignPtr out_signs,
    uint32_t row_base, int lane, float v[4], int swz = 0) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const float4 fv = reinterpret_cast<const float4*>(y)[lane ^ swz];
    v[0] = fv.x;
    v[1] = fv.y;
    v[2] = fv.z;
    v[3] = fv.w;
    tf_ds_wht128_lane(v, lane);
    const uint32_t idx0 = row_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw = out_signs[idx0 >> 5];
    const uint32_t sb = idx0 & 31u;
    v[0] *= ((sw >> (sb + 0u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[1] *= ((sw >> (sb + 1u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[2] *= ((sw >> (sb + 2u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[3] *= ((sw >> (sb + 3u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
}

/* Warp-shuffle bitonic sort ascending for arr[0..k), 1 <= k <= 512 (arr must have 512 entries). */
static __device__ __forceinline__ void tf_ds_bitonic_sort_u32(uint32_t* arr, int k) {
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
                const int mask = stride - 1;
                const int i = ((tid & ~mask) << 1) | (tid & mask);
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

/* Shared FITQ 2.0 trellis LCG constants & gfx11 bit-extract/unpack primitives. */
static constexpr uint32_t kFq2K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kFq2K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static __device__ __forceinline__ uint32_t tf_ds_alignbit(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "v"(sh));
    return res;
}

template <int Sh>
static __device__ __forceinline__ uint32_t tf_ds_alignbit_c(uint32_t hi, uint32_t lo) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "i"(Sh));
    return res;
}

static __device__ __forceinline__ uint32_t tf_ds_fq2_q2_word(uint32_t x, uint32_t k) {
    const uint32_t a = x * k;
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t tf_ds_fq2_coarse_q2(uint32_t x, int phase) {
    return tf_ds_fq2_q2_word(x, kFq2K0[phase]);
}

static __device__ __forceinline__ uint32_t tf_ds_fq2_coarse_q3(uint32_t x, int phase) {
    const uint32_t a = x * kFq2K0[phase];
    const uint32_t b = x * kFq2K1[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t tf_ds_fq2_coarse_q4(uint32_t x, int phase) {
    const uint32_t a = x * kFq2K0[phase];
    const uint32_t b = x * kFq2K1[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) +
           (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
}

/* Wave-local Block-128 WHT + dynamic A8 quantization (ZERO LDS, ZERO barriers).
 * Templated on pointer types to support both flat pointers and address_space(1) global pointers.
 * Set NeedSum = false for plain8 (c_shift == 0) to skip the 5-stage wave sum reduction & store. */
template <bool NeedSum = true, bool NoHoist = false, typename SignPtr, typename DstU32Ptr, typename DstScPtr, typename DstSmPtr>
static __device__ __forceinline__ void tf_ds_wave_rot_quant_b128(
    float v[4], SignPtr sign_in, uint32_t col0,
    DstU32Ptr dst_u32_blk, DstScPtr dst_scale, DstSmPtr dst_sum,
    int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    const uint32_t sw = sign_in[col0 >> 5];
    const uint32_t sb = col0 & 31u;
    v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
    v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
    v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
    v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
    if constexpr (NoHoist) {
        int wl = lane;
        asm volatile("" : "+v"(wl));
        tf_ds_wht128_lane(v, wl);
    } else {
        tf_ds_wht128_lane(v, lane);
    }
    float lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
        lmax = fmaxf(lmax, fabsf(v[i]));
    }
    lmax = tf_ds_wave_max(lmax);
    const float amax = fmaxf(lmax, 1e-8f);
    const float inv_s = 127.0f / amax;
    uint32_t packed = 0u;
    int32_t lsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv_s)));
        if constexpr (NeedSum) lsum += q;
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * i);
    }
    dst_u32_blk[lane] = packed;
    constexpr float kInv127 = 1.0f / 127.0f;
    if constexpr (NeedSum) {
        lsum = tf_ds_wave_sum_i32(lsum);
        if (lane == 0) {
            const float q127 = amax * kInv127;
            *dst_scale = fmaf(fmaf(q127, -127.0f, amax), kInv127, q127);
            *dst_sum = lsum;
        }
    } else {
        (void)dst_sum;
        if (lane == 0) {
            const float q127 = amax * kInv127;
            *dst_scale = fmaf(fmaf(q127, -127.0f, amax), kInv127, q127);
        }
    }
}

#endif
