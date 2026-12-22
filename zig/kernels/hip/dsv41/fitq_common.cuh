/* Shared gfx1151 (wave32) device primitives for FITQ, FP8, and dense HIP kernels.
 * Included by fitq_linear.hip, fitq_moe.hip, dense.hip, and fp8.hip.
 * Tracked as a build input in zig/build/hip_dsv41.zig. */
#ifndef TF_DS_HIP_FITQ_COMMON_CUH
#define TF_DS_HIP_FITQ_COMMON_CUH

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "dsv41 FITQ/FP8/dense HIP kernels require wave32 execution (AMD gfx11)."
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

static __device__ __forceinline__ void tf_ds_wht64(float v[4]) {
    const int lane = threadIdx.x & 31;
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

static __device__ __forceinline__ void tf_ds_wht128(float v[4]) {
    tf_ds_wht64(v);
    tf_ds_wht_stage<16>(v, threadIdx.x & 31);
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
    const int tiles_per_grp = group_m * num_n;
    const int grp = bid / tiles_per_grp;
    const int first_m = grp * group_m;
    const int gm = min(num_m - first_m, group_m);
    const int rem = bid - grp * tiles_per_grp;
    tile_m = first_m + (rem % gm);
    tile_n = rem / gm;
    return tile_m < num_m && tile_n < num_n;
}

/* Stage 2 of 1024-point Hadamard (8-point radix-2 butterfly across 128-stride LDS + 1/sqrt(1024) scale). */
static __device__ __forceinline__ void tf_ds_wht1024_stage2(
    const float* s_x, uint32_t base, float o[8]) {
    const float p0 = s_x[base + 0u],   p1 = s_x[base + 128u];
    const float p2 = s_x[base + 256u], p3 = s_x[base + 384u];
    const float p4 = s_x[base + 512u], p5 = s_x[base + 640u];
    const float p6 = s_x[base + 768u], p7 = s_x[base + 896u];
    const float a0 = p0 + p1, a1 = p0 - p1, a2 = p2 + p3, a3 = p2 - p3;
    const float a4 = p4 + p5, a5 = p4 - p5, a6 = p6 + p7, a7 = p6 - p7;
    const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
    constexpr float kInvSqrt1024 = 0.03125f;
    o[0] = (b0 + b4) * kInvSqrt1024;
    o[1] = (b1 + b5) * kInvSqrt1024;
    o[2] = (b2 + b6) * kInvSqrt1024;
    o[3] = (b3 + b7) * kInvSqrt1024;
    o[4] = (b0 - b4) * kInvSqrt1024;
    o[5] = (b1 - b5) * kInvSqrt1024;
    o[6] = (b2 - b6) * kInvSqrt1024;
    o[7] = (b3 - b7) * kInvSqrt1024;
}

static __device__ __forceinline__ float tf_ds_wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

static __device__ __forceinline__ float tf_ds_act_swiglu_clamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        u = u < -limit ? -limit : (u > limit ? limit : u);
        g = g > limit ? limit : g;
    }
    return (g / (1.0f + expf(-g))) * u;
}

#endif
