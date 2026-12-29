/* w-arch's glue kernels for the dsv41 family on HIP (ADAPTER.md section 6: group "glue", abi "params", fixed-width
 * parameters, registered in registry.json; ops.zig launches them, hip_load.zig binds them). Ported from TensorFold's
 * CUDA sources at strix-port-base (Apache-2.0):
 *   zig/kernels/cuda/torch_ops/pointwise.cu (sha256 3d3118159265538679968e56a8c4b5d61b01c07487530e95e4f93ba8662f98c8):
 *     bf16_to_f32
 *   zig/kernels/cuda/torch_ops/movement.cu (sha256 aa47a7127e6853aa4e28068de38690fbec3afbd965c591625c5bf6ed386012f2):
 *     gather_rows, strided_copy
 *   zig/kernels/cuda/dsv41_ops.cu (sha256 728ef4b0784143736945d8ecb44397f6c25af5db3445ab523ee99c0b8946b0a6):
 *     f16_to_f32, add2_bf16, scatter_rows, copy_rows16, argmax_rows, clock
 * Kernel bodies are the CUDA ones; changes: names (tf_<op>_kernel / tf_ds_<op>_kernel -> tf_ds_glue_<op>), parameter
 * types spelled with fixed widths (the same sizes, so ops.zig packs them unchanged), __launch_bounds__ at the block
 * ops.zig launches, bf16 as HIP's __hip_bfloat16 (as aux.hip), argmax_rows' __shfl_down_sync as the wave32 __shfl_down,
 * and the clock (below). The kit's flags are -ffp-contract=off -fdenormal-fp-math=ieee (the CUDA build's --fmad=false
 * --ftz=false); add2_bf16's one fp32 add is a plain IEEE add.
 *
 * bf16 NaN: `.to(bf16)` here and in aux.hip is clang's float -> __bf16 conversion, which keeps a NaN's sign and high
 * payload bits and sets the quiet bit; CUDA's cvt.rn.bf16.f32 gives a canonical NaN instead. Every finite and infinite
 * value converts identically (round to nearest even); a NaN stays a NaN (glue_test checks both). */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

typedef __hip_bfloat16 tf_ds_bf16;

// A device address as a global (address space 1) pointer so loads stay global_load (vmcnt only, not flat_load).
template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

// `.float()` of bf16 values (exact): the high half of the float's bits, as __bfloat162float on CUDA (a NaN's payload
// is kept bit for bit). Vectorized 8 elements/thread when 16B-aligned.
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_bf16_to_f32(const uint16_t* __restrict__ input, float* __restrict__ output, uint64_t count) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if ((((uintptr_t)input | (uintptr_t)output) & 15u) == 0u) {
        const uint64_t n8 = count >> 3;
        const uint4* in4 = reinterpret_cast<const uint4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
        for (uint64_t i = tid; i < n8; i += stride) {
            const uint4 v = in4[i];
            out4[i * 2] = make_float4(
                __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u),
                __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u));
            out4[i * 2 + 1] = make_float4(
                __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xFFFF0000u),
                __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xFFFF0000u));
        }
        for (uint64_t i = (n8 << 3) + tid; i < count; i += stride)
            output[i] = __uint_as_float(uint32_t(input[i]) << 16);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride)
        output[i] = __uint_as_float(uint32_t(input[i]) << 16);
}

// `.float()` of fp16 values (exact): the MoE gate's weights before torch's fp32 GEMM (model.py moe, prompt rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_f16_to_f32(const __half* __restrict__ input, float* __restrict__ output, uint64_t count) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if ((((uintptr_t)input | (uintptr_t)output) & 15u) == 0u) {
        const uint64_t n8 = count >> 3;
        const uint4* in4 = reinterpret_cast<const uint4*>(input);
        float4* out4 = reinterpret_cast<float4*>(output);
        for (uint64_t i = tid; i < n8; i += stride) {
            const uint4 raw = in4[i];
            __half h[8];
            __builtin_memcpy(h, &raw, 16);
            out4[i * 2] = make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
            out4[i * 2 + 1] = make_float4(__half2float(h[4]), __half2float(h[5]), __half2float(h[6]), __half2float(h[7]));
        }
        for (uint64_t i = (n8 << 3) + tid; i < count; i += stride)
            output[i] = __half2float(input[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride)
        output[i] = __half2float(input[i]);
}

// Comm.sum of two ranks' fp32 partials, then `.to(bf16)`: acc = g0 + g1 (one fp32 add, rank order), rounded to nearest
// even into bf16 (model.py engram_apply: comm.sum(mm(engram_wkv, e, F32)).to(BF16)).
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_add2_bf16(const float* __restrict__ g0, const float* __restrict__ g1,
                                                                       tf_ds_bf16* __restrict__ output, uint64_t count) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if ((((uintptr_t)g0 | (uintptr_t)g1) & 15u) == 0u && (((uintptr_t)output) & 7u) == 0u) {
        const uint64_t n4 = count >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(g0);
        const float4* b4 = reinterpret_cast<const float4*>(g1);
        uint2* out2 = reinterpret_cast<uint2*>(output);
        for (uint64_t i = tid; i < n4; i += stride) {
            const float4 va = a4[i], vb = b4[i];
            const tf_ds_bf16 r[4] = {
                __float2bfloat16(va.x + vb.x), __float2bfloat16(va.y + vb.y),
                __float2bfloat16(va.z + vb.z), __float2bfloat16(va.w + vb.w),
            };
            uint2 packed;
            __builtin_memcpy(&packed, r, 8);
            out2[i] = packed;
        }
        for (uint64_t i = (n4 << 2) + tid; i < count; i += stride)
            output[i] = __float2bfloat16(g0[i] + g1[i]);
        return;
    }
    for (uint64_t i = tid; i < count; i += stride)
        output[i] = __float2bfloat16(g0[i] + g1[i]);
}

// t[idx] = rows of whole rows (index_put_ with distinct indices: the window ring's and the positional store's slots):
// dst row idx[r] = src row r, `bytes` bytes a row (16-byte words when the rows are aligned so), a row a block.
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_scatter_rows(const uint8_t* src, int64_t src_ld, const int64_t* idx,
                                                                          uint8_t* dst, int64_t dst_ld, int64_t bytes, int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* s = src + (int64_t)r * src_ld;
    uint8_t* d = dst + idx[r] * dst_ld;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
        const uint4* s4 = (const uint4*)s;
        uint4* d4 = (uint4*)d;
        for (int64_t j = threadIdx.x; j < bytes / 16; j += blockDim.x) d4[j] = s4[j];
    } else {
        for (int64_t j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
    }
}

// Wave 4B: fused dual-tensor row scatter (ckv -> raw_kv, cgate -> raw_score) in 1 launch, 16B-aligned uint4 copies.
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_scatter_pair_f32(
    const float* src1, const float* src2, const int64_t* idx,
    float* dst1, float* dst2, int32_t elems, int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int64_t dst_row = idx[r];
    const int n4 = elems >> 2;
    const uint4* s1 = reinterpret_cast<const uint4*>(src1 + (int64_t)r * elems);
    const uint4* s2 = reinterpret_cast<const uint4*>(src2 + (int64_t)r * elems);
    uint4* d1 = reinterpret_cast<uint4*>(dst1 + dst_row * elems);
    uint4* d2 = reinterpret_cast<uint4*>(dst2 + dst_row * elems);
    const int tid = threadIdx.x;
    if (n4 <= 128) {
        if (tid < n4) d1[tid] = s1[tid];
        else if (tid < 2 * n4) d2[tid - n4] = s2[tid - n4];
    } else {
        for (int j = tid; j < n4; j += 256) {
            d1[j] = s1[j];
            d2[j] = s2[j];
        }
    }
}

// dst row r = src row indices[r] (`t[idx]`), a row a block; an index outside [0, source_rows) sets *invalid and leaves
// that row as it was.
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_gather_rows(const uint8_t* source, uint8_t* destination,
                                                                         const int64_t* indices, uint64_t rows, uint64_t source_rows,
                                                                         uint64_t row_bytes, uint32_t* invalid) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const int64_t pick = indices[row];
    if (pick < 0 || uint64_t(pick) >= source_rows) {
        if (threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const uint8_t* s = source + uint64_t(pick) * row_bytes;
    uint8_t* d = destination + row * row_bytes;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)row_bytes) & 15) == 0) {
        const uint4* s4 = (const uint4*)s;
        uint4* d4 = (uint4*)d;
        for (uint64_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (uint64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
    }
}

// `.contiguous()` of an [outer, middle, inner_bytes] byte view with the given outer and middle strides, a block an
// outer group (16-byte uint4 fast-path when pointers, strides and inner_bytes are 16B-aligned).
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_strided_copy(const uint8_t* source, uint8_t* destination,
                                                                          uint64_t outer, uint64_t middle, uint64_t inner_bytes,
                                                                          uint64_t source_outer, uint64_t source_middle,
                                                                          uint64_t destination_outer, uint64_t destination_middle) {
    const uint64_t group = blockIdx.x;
    if (group >= outer) return;
    if ((((uintptr_t)source | (uintptr_t)destination | inner_bytes | source_outer | source_middle |
          destination_outer | destination_middle) & 15u) == 0u) {
        const uint64_t in16 = inner_bytes >> 4;
        const uint64_t total16 = middle * in16;
        const uint4* s4 = reinterpret_cast<const uint4*>(source + group * source_outer);
        uint4* d4 = reinterpret_cast<uint4*>(destination + group * destination_outer);
        const uint64_t sm16 = source_middle >> 4;
        const uint64_t dm16 = destination_middle >> 4;
        for (uint64_t i = threadIdx.x; i < total16; i += blockDim.x) {
            const uint64_t row = i / in16;
            const uint64_t w = i % in16;
            d4[row * dm16 + w] = s4[row * sm16 + w];
        }
        return;
    }
    const uint64_t total = middle * inner_bytes;
    for (uint64_t i = threadIdx.x; i < total; i += blockDim.x) {
        const uint64_t row = i / inner_bytes;
        const uint64_t byte = i % inner_bytes;
        destination[group * destination_outer + row * destination_middle + byte] =
            source[group * source_outer + row * source_middle + byte];
    }
}

// Rows of n16 16-byte words: dst row r = src row r (row strides in words), a word a thread over grid
// (ceil(n16 / blockDim), rows). Every pointer, stride and row length a multiple of 16 bytes (ops.copyRows checks).
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_copy_rows16(const uint4* src, uint64_t src_ld, uint4* dst,
                                                                         uint64_t dst_ld, uint64_t n16) {
    const uint64_t r = blockIdx.y;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) dst[r * dst_ld + i] = src[r * src_ld + i];
}

static __device__ __forceinline__ bool tf_ds_argmax_row_reduce(
    const __attribute__((address_space(1))) float* row, int32_t n, float& out_bv, int& out_bi) {
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    if ((n & 3) == 0 && (((uintptr_t)row) & 15u) == 0u) {
        const __attribute__((address_space(1))) float4* row4 =
            reinterpret_cast<const __attribute__((address_space(1))) float4*>(row);
        const int n4 = n >> 2;
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            const float vs[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = vs[k];
                const int idx = base + k;
                if (v == v && (v > bv || (v == bv && idx < bi))) {
                    bv = v;
                    bi = idx;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = row[i];
            if (v == v && (v > bv || (v == bv && i < bi))) {
                bv = v;
                bi = i;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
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
    if (warp != 0) return false;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    out_bv = bv;
    out_bi = bi;
    return lane == 0;
}

// A greedy row's token as sampling.argmax takes it on the host (best = 0; best = i where row[i] > row[best]): the
// first index of the largest value, a NaN never larger, and 0 when the row's first value is NaN. logits [rows, n] fp32
// (row stride ld), out [rows] u32; a row a block (1024 threads, 32 waves of 32).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_glue_argmax_rows(const float* logits, uint64_t ld, int32_t n,
                                                                          uint32_t* out) {
    const __attribute__((address_space(1))) float* row = gl(logits) + (uint64_t)blockIdx.x * ld;
    float bv;
    int bi;
    if (tf_ds_argmax_row_reduce(row, n, bv, bi))
        out[blockIdx.x] = row[0] != row[0] ? 0u : (uint32_t)bi;
}

// Phase 9B (D1.3/D3.2): Local-shard argmax per row -> out [rows, 4] u32 = {val_bits, global_id, 0, 0} (16 B/row for
// 16B-aligned RDMA gather). Exact tie-break (lowest id) and NaN semantics matching tf_ds_glue_argmax_rows / sampling.argmax.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_glue_head_argmax_local(
    const float* logits, uint64_t ld, int32_t n, uint32_t id_base, uint32_t* out) {
    const __attribute__((address_space(1))) float* row = gl(logits) + (uint64_t)blockIdx.x * ld;
    float bv;
    int bi;
    if (tf_ds_argmax_row_reduce(row, n, bv, bi)) {
        const float ninf = -__int_as_float(0x7f800000);
        __attribute__((address_space(1))) uint4* dst =
            reinterpret_cast<__attribute__((address_space(1))) uint4*>(
                (__attribute__((address_space(1))) uint32_t*)out + (uint64_t)blockIdx.x * 4u);
        const float r0 = row[0];
        if (id_base == 0u && r0 != r0) {
            *dst = make_uint4(__float_as_uint(r0), 0u, 0u, 0u);
        } else if (bi == 0x7fffffff) {
            *dst = make_uint4(__float_as_uint(ninf), 0xffffffffu, 0u, 0u);
        } else {
            *dst = make_uint4(__float_as_uint(bv), id_base + (uint32_t)bi, 0u, 0u);
        }
    }
}

static __device__ __forceinline__ uint32_t tf_ds_head_f32_key(float v) {
    if (v != v) return 0u; // NaN strictly below -inf (0x007fffff)
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u; // normalize -0.0f == +0.0f so ties break by lowest id
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// Phase 9B (D1.3/D3.2): Local-shard exact Top-64 per row -> out [rows, 64] of (val_bits: u32, global_id: u32)
// = 512 B/row, sorted strictly by (val DESC, id ASC) matching sampling.topCandidates bit-for-bit.
extern "C" __global__ void __launch_bounds__(512) tf_ds_glue_head_topk64_local(
    const float* logits, uint64_t ld, int32_t n, uint32_t id_base, uint32_t* out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t target_k = (n < 64) ? (uint32_t)(n > 0 ? n : 0) : 64u;
    const float ninf = -__int_as_float(0x7f800000);
    if (target_k == 0u) {
        if (tid < 64u) {
            __attribute__((address_space(1))) uint2* dst =
                reinterpret_cast<__attribute__((address_space(1))) uint2*>(
                    (__attribute__((address_space(1))) uint32_t*)out + (uint64_t)blockIdx.x * 128u);
            dst[tid] = make_uint2(__float_as_uint(ninf), 0xffffffffu);
        }
        return;
    }

    const __attribute__((address_space(1))) float* row =
        (const __attribute__((address_space(1))) float*)logits + (uint64_t)blockIdx.x * ld;
    const bool aligned4 = ((n & 3) == 0 && (ld & 3u) == 0 && (((uintptr_t)logits) & 15u) == 0);
    const __attribute__((address_space(1))) float4* row4 =
        reinterpret_cast<const __attribute__((address_space(1))) float4*>(row);
    const int n4 = n >> 2;

    union Shared {
        uint32_t hist[2048];
        struct {
            uint32_t key[512];
            float val[512];
            uint32_t id[512];
        } cand;
    };
    __shared__ Shared sh;
    __shared__ uint32_t warp_sum[16];
    __shared__ uint32_t sh_bin;
    __shared__ uint32_t sh_above;
    __shared__ uint32_t sh_cnt;
    __shared__ uint32_t sh_cand_cnt;

    auto find_thresh_bin = [&](uint32_t need) {
        const uint32_t b_lo = (511u - tid) * 4u;
        const uint32_t c3 = sh.hist[b_lo + 3u];
        const uint32_t c2 = sh.hist[b_lo + 2u];
        const uint32_t c1 = sh.hist[b_lo + 1u];
        const uint32_t c0 = sh.hist[b_lo + 0u];
        const uint32_t tsum = c3 + c2 + c1 + c0;
        uint32_t wscan = tsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t p = __shfl_up(wscan, off, 32);
            if (lane >= (uint32_t)off) wscan += p;
        }
        if (lane == 31u) warp_sum[warp] = wscan;
        __syncthreads();
        if (warp == 0u) {
            uint32_t wt = (lane < 16u) ? warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t p = __shfl_up(wt, off, 32);
                if (lane >= (uint32_t)off) wt += p;
            }
            if (lane < 16u) warp_sum[lane] = wt;
        }
        __syncthreads();
        const uint32_t wbase = (warp > 0u) ? warp_sum[warp - 1u] : 0u;
        const uint32_t excl = wbase + wscan - tsum;
        if (excl < need && excl + tsum >= need) {
            uint32_t acc = excl;
            const uint32_t cs[4] = { c3, c2, c1, c0 };
            for (int j = 0; j < 4; ++j) {
                if (acc + cs[j] >= need) {
                    sh_bin = b_lo + (3u - (uint32_t)j);
                    sh_above = acc;
                    sh_cnt = cs[j];
                    break;
                }
                acc += cs[j];
            }
        }
        __syncthreads();
    };

    // Pass 1: 11-bit top histogram (bits 21..31)
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) sh.hist[tid + j * 512u] = 0u;
    __syncthreads();
    if (aligned4) {
        for (int i4 = (int)tid; i4 < n4; i4 += 512) {
            const float4 v4 = row4[i4];
            atomicAdd(&sh.hist[tf_ds_head_f32_key(v4.x) >> 21], 1u);
            atomicAdd(&sh.hist[tf_ds_head_f32_key(v4.y) >> 21], 1u);
            atomicAdd(&sh.hist[tf_ds_head_f32_key(v4.z) >> 21], 1u);
            atomicAdd(&sh.hist[tf_ds_head_f32_key(v4.w) >> 21], 1u);
        }
    } else {
        for (int i = (int)tid; i < n; i += 512) {
            atomicAdd(&sh.hist[tf_ds_head_f32_key(row[i]) >> 21], 1u);
        }
    }
    __syncthreads();
    find_thresh_bin(target_k);

    const uint32_t b1 = sh_bin;
    const uint32_t above1 = sh_above;
    const uint32_t cnt1 = sh_cnt;
    uint32_t total_cand = 0u;

    if (above1 + cnt1 <= 512u) {
        // Fast path (99.9%+): all candidates with (key >> 21) >= b1 fit in LDS [512]
        if (tid == 0u) sh_cand_cnt = 0u;
        __syncthreads();
        if (aligned4) {
            for (int i4 = (int)tid; i4 < n4; i4 += 512) {
                const float4 v4 = row4[i4];
                const uint32_t base = (uint32_t)(i4 << 2);
                const float vs[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t key = tf_ds_head_f32_key(vs[k]);
                    if ((key >> 21) >= b1) {
                        const uint32_t pos = atomicAdd(&sh_cand_cnt, 1u);
                        sh.cand.key[pos] = key;
                        sh.cand.val[pos] = vs[k];
                        sh.cand.id[pos] = base + (uint32_t)k;
                    }
                }
            }
        } else {
            for (int i = (int)tid; i < n; i += 512) {
                const float v = row[i];
                const uint32_t key = tf_ds_head_f32_key(v);
                if ((key >> 21) >= b1) {
                    const uint32_t pos = atomicAdd(&sh_cand_cnt, 1u);
                    sh.cand.key[pos] = key;
                    sh.cand.val[pos] = v;
                    sh.cand.id[pos] = (uint32_t)i;
                }
            }
        }
        __syncthreads();
        total_cand = sh_cand_cnt;
    } else {
        // Pass 2: refine middle 11 bits (bits 10..20) inside b1
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) sh.hist[tid + j * 512u] = 0u;
        __syncthreads();
        for (int i = (int)tid; i < n; i += 512) {
            const uint32_t key = tf_ds_head_f32_key(row[i]);
            if ((key >> 21) == b1) atomicAdd(&sh.hist[(key >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        find_thresh_bin(target_k - above1);
        const uint32_t p2 = (b1 << 11) | sh_bin;
        const uint32_t above2 = above1 + sh_above;
        const uint32_t cnt2 = sh_cnt;

        if (above2 + cnt2 <= 512u) {
            if (tid == 0u) sh_cand_cnt = 0u;
            __syncthreads();
            for (int i = (int)tid; i < n; i += 512) {
                const float v = row[i];
                const uint32_t key = tf_ds_head_f32_key(v);
                if ((key >> 10) >= p2) {
                    const uint32_t pos = atomicAdd(&sh_cand_cnt, 1u);
                    sh.cand.key[pos] = key;
                    sh.cand.val[pos] = v;
                    sh.cand.id[pos] = (uint32_t)i;
                }
            }
            __syncthreads();
            total_cand = sh_cand_cnt;
        } else {
            // Pass 3: exact 10-bit low histogram (bits 0..9) inside p2
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) sh.hist[tid + j * 512u] = 0u;
            __syncthreads();
            for (int i = (int)tid; i < n; i += 512) {
                const uint32_t key = tf_ds_head_f32_key(row[i]);
                if ((key >> 10) == p2) atomicAdd(&sh.hist[key & 0x3ffu], 1u);
            }
            __syncthreads();
            find_thresh_bin(target_k - above2);
            const uint32_t thresh_key = (p2 << 10) | sh_bin;
            const uint32_t n_gt = above2 + sh_above;
            const uint32_t need_eq = target_k - n_gt;
            if (tid == 0u) sh_cand_cnt = 0u;
            __syncthreads();
            if (n_gt > 0u) {
                for (int i = (int)tid; i < n; i += 512) {
                    const float v = row[i];
                    const uint32_t key = tf_ds_head_f32_key(v);
                    if (key > thresh_key) {
                        const uint32_t pos = atomicAdd(&sh_cand_cnt, 1u);
                        sh.cand.key[pos] = key;
                        sh.cand.val[pos] = v;
                        sh.cand.id[pos] = (uint32_t)i;
                    }
                }
                __syncthreads();
            }
            // Collect exact lowest-ID `need_eq` ties via monotonic 512-wide window scan
            uint32_t eq_taken = 0u;
            for (int base = 0; base < n && eq_taken < need_eq; base += 512) {
                const int i = base + (int)tid;
                const bool in_b = (i < n);
                const float v = in_b ? row[i] : 0.0f;
                const bool match = in_b && (tf_ds_head_f32_key(v) == thresh_key);
                const uint32_t bm = (uint32_t)__ballot(match);
                const uint32_t lane_rank = __popc(bm & ((1u << lane) - 1u));
                if (lane == 0u) warp_sum[warp] = __popc(bm);
                __syncthreads();
                if (warp == 0u) {
                    uint32_t wt = (lane < 16u) ? warp_sum[lane] : 0u;
#pragma unroll
                    for (int off = 1; off < 16; off <<= 1) {
                        const uint32_t p = __shfl_up(wt, off, 32);
                        if (lane >= (uint32_t)off) wt += p;
                    }
                    if (lane < 16u) warp_sum[lane] = wt;
                }
                __syncthreads();
                const uint32_t wbase = (warp > 0u) ? warp_sum[warp - 1u] : 0u;
                const uint32_t pos = eq_taken + wbase + lane_rank;
                if (match && pos < need_eq) {
                    sh.cand.key[n_gt + pos] = thresh_key;
                    sh.cand.val[n_gt + pos] = v;
                    sh.cand.id[n_gt + pos] = (uint32_t)i;
                }
                eq_taken += warp_sum[15];
                __syncthreads();
            }
            total_cand = target_k;
        }
    }

    // Pad & bitonic-sort `sort_n` <= 512 candidates by (key DESC, id ASC)
    const uint32_t sort_n = (total_cand <= 64u) ? 64u
                          : (total_cand <= 128u) ? 128u
                          : (total_cand <= 256u) ? 256u : 512u;
    if (tid < sort_n && tid >= total_cand) {
        sh.cand.key[tid] = 0u;
        sh.cand.val[tid] = ninf;
        sh.cand.id[tid] = 0xffffffffu;
    }
    __syncthreads();
    for (uint32_t size = 2u; size <= sort_n; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < sort_n) {
                const uint32_t partner = tid ^ stride;
                if (tid < partner) {
                    const uint32_t ka = sh.cand.key[tid];
                    const uint32_t ia = sh.cand.id[tid];
                    const uint32_t kb = sh.cand.key[partner];
                    const uint32_t ib = sh.cand.id[partner];
                    const bool b_better = (kb > ka) || (kb == ka && ib < ia);
                    const bool a_better = (ka > kb) || (ka == kb && ia < ib);
                    const bool want_desc = ((tid & size) == 0u);
                    if ((want_desc && b_better) || (!want_desc && a_better)) {
                        sh.cand.key[tid] = kb;
                        sh.cand.key[partner] = ka;
                        const float va = sh.cand.val[tid];
                        sh.cand.val[tid] = sh.cand.val[partner];
                        sh.cand.val[partner] = va;
                        sh.cand.id[tid] = ib;
                        sh.cand.id[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < 64u) {
        __attribute__((address_space(1))) uint2* dst =
            reinterpret_cast<__attribute__((address_space(1))) uint2*>(
                (__attribute__((address_space(1))) uint32_t*)out + (uint64_t)blockIdx.x * 128u);
        if (tid < target_k) {
            dst[tid] = make_uint2(__float_as_uint(sh.cand.val[tid]), id_base + sh.cand.id[tid]);
        } else {
            dst[tid] = make_uint2(__float_as_uint(ninf), 0xffffffffu);
        }
    }
}

// A profile's GPU clock (ns) when the stream reaches it, appended with its tag: buf[0] the count (reset first when
// `reset`), then (clock, tag) pairs, at most `cap` (round phase timing; in a graph like any kernel). CUDA reads
// %globaltimer (ns); here the device's constant-rate wall clock (wall_clock64, hipDeviceAttributeWallClockRate:
// 99.81 MHz on gfx1151) times ns_q32, the nanoseconds a tick in 32.32 fixed point (ops.zig passes it from the caps).
extern "C" __global__ void __launch_bounds__(32) tf_ds_glue_clock(uint64_t* buf, uint32_t tag, uint32_t reset, uint32_t cap,
                                                                  uint64_t ns_q32) {
    if (threadIdx.x == 0) {
        const uint64_t ticks = wall_clock64();
        const uint64_t t = (__umul64hi(ticks, ns_q32) << 32) | ((ticks * ns_q32) >> 32);
        const uint64_t i = reset ? 0 : buf[0];
        if (i < cap) {
            buf[1 + 2 * i] = t;
            buf[2 + 2 * i] = tag;
            buf[0] = i + 1;
        }
    }
}

// ==== glue.l2_prefetch: the next kernels' weights into gfx1151's memory-side cache (ops.zig l2Prefetch) ===========
// Paced L2/MALL prefetch (round.zig prefetch: forked onto the round's prefetch stream after a launch, joined at the
// stretch's end): while the main stream runs gathers and small kernels, the ranges are read with plain global loads,
// which allocate in the 32 MB MALL. Writes nothing. After delay_ns, at most 1 MiB is started every wave_ns (0: unpaced;
// ops.zig's 4,559 ns is 230 GB/s); each range from its first byte, cut to whole 16-byte units, starting on a chunk of
// its own. gfx1151's constant clock (s_memrealtime, wall_clock64) runs at ~100 MHz (10 ns a tick).
namespace {
constexpr int64_t kPfChunk = 16 << 10;
constexpr int64_t kPfNsPerTick = 10;
}  // namespace

extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_l2_prefetch(tf_ds_prefetch a, int64_t delay_ns, int64_t wave_ns) {
    const int64_t t0 = (int64_t)wall_clock64();
    int64_t end[16];
    int64_t total = 0;
    const int nr = a.n < 16 ? a.n : 16;
    for (int r = 0; r < nr; ++r) {
        total += ((int64_t)(a.bytes[r] / 16 * 16) + kPfChunk - 1) / kPfChunk;
        end[r] = total;
    }
    int r = 0;
    for (int64_t c = blockIdx.x; c < total; c += gridDim.x) {
        const int64_t due_ns = delay_ns + (wave_ns > 0 ? (c * kPfChunk >> 20) * wave_ns : 0);
        if (due_ns > 0)
            while (((int64_t)wall_clock64() - t0) * kPfNsPerTick < due_ns) __builtin_amdgcn_s_sleep(2);
        while (c >= end[r]) ++r;
        const int64_t first = r ? end[r - 1] : 0;
        const uint64_t base = a.ptr[r] + (uint64_t)(c - first) * kPfChunk;
        const uint64_t lim = a.ptr[r] + a.bytes[r] / 16 * 16;
        uint32_t acc = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint64_t at = base + (uint64_t)i * 4096 + (uint64_t)threadIdx.x * 16;
            if (at < lim) {
                const uint4 v = *gl(reinterpret_cast<const uint4*>(at));
                acc ^= v.x ^ v.w;
            }
        }
        asm volatile("" ::"v"(acc));
    }
}

// Fused DSpark confidence head: conf[i * steps + j] = dot(bf16->f32(xc[i * xc_stride + j]), confw[0..d])
//   + dot(bf16->f32(markov_embed[out[i * (steps + 1) + j]]), confw[d..d+rank]).
// Replaces 9-13 launches + hipBLAS xv per draft pass with 1 kernel (Grid: (N * steps, 1, 1), Block: 256).
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_dspark_conf(
    const uint16_t* xc, const uint16_t* markov_embed, const int64_t* out_ids,
    const float* confw, float* conf_out,
    int32_t d, int32_t rank, int32_t steps, int32_t xc_stride, int32_t n_streams, int64_t vocab) {
    const int idx = (int)blockIdx.x;
    const int total = n_streams * steps;
    if (idx >= total) return;
    const int stream = idx / steps;
    const int step = idx - stream * steps;
    const int tid = (int)threadIdx.x;

    const __attribute__((address_space(1))) uint16_t* xrow =
        gl(xc) + (int64_t)(stream * xc_stride + step) * d;
    const __attribute__((address_space(1))) float* wd = gl(confw);
    const int64_t tok = gl(out_ids)[(int64_t)stream * (steps + 1) + step];
    const bool tok_ok = (tok >= 0 && tok < vocab);
    const __attribute__((address_space(1))) uint16_t* erow =
        tok_ok ? (gl(markov_embed) + tok * rank) : gl(markov_embed);
    const __attribute__((address_space(1))) float* wr = wd + d;

    float acc = 0.0f;
    const int d4 = d >> 2;
    const __attribute__((address_space(1))) uint2* x4 =
        reinterpret_cast<const __attribute__((address_space(1))) uint2*>(xrow);
    const __attribute__((address_space(1))) float4* wd4 =
        reinterpret_cast<const __attribute__((address_space(1))) float4*>(wd);
    for (int i = tid; i < d4; i += 256) {
        const uint2 x = x4[i];
        const float4 w = wd4[i];
        acc = fmaf(__uint_as_float(x.x << 16), w.x, acc);
        acc = fmaf(__uint_as_float(x.x & 0xFFFF0000u), w.y, acc);
        acc = fmaf(__uint_as_float(x.y << 16), w.z, acc);
        acc = fmaf(__uint_as_float(x.y & 0xFFFF0000u), w.w, acc);
    }
    if (tok_ok) {
        for (int i = tid; i < rank; i += 256) {
            acc = fmaf(__uint_as_float((uint32_t)erow[i] << 16), wr[i], acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    __shared__ float s_w[8];
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) ((__attribute__((address_space(1))) float*)conf_out)[idx] = v;
    }
}

// Native FITQ 2.0 int8row embed_init: dequantizes u8[tok, d] * fp16_scale[tok] -> bf16 into all hc streams + pre=(1,0,0,0).
// 0-bit identical to build_fitq2_cache.py's f32_to_bf16_bytes((u8 - 128) * f16_scale) + Triton _embed_init; saves 631 MiB/node!
extern "C" __global__ void __launch_bounds__(256) tf_ds_glue_embed_init_int8row(
    const uint8_t* __restrict__ emb_u8, const __half* __restrict__ emb_scale,
    const int64_t* __restrict__ ids, uint16_t* __restrict__ h, float* __restrict__ pre,
    int32_t d, int32_t hc) {
    const int64_t row = (int64_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int64_t tok = gl(ids)[row];
    const float sc = __half2float(gl(emb_scale)[tok]);
    const __attribute__((address_space(1))) uint32_t* src4 =
        reinterpret_cast<const __attribute__((address_space(1))) uint32_t*>(gl(emb_u8) + tok * (int64_t)d);
    __attribute__((address_space(1))) uint2* h_base =
        reinterpret_cast<__attribute__((address_space(1))) uint2*>((__attribute__((address_space(1))) uint16_t*)h);
    const int d4 = d >> 2;
    const int64_t h_row0 = row * (int64_t)hc * (int64_t)d4;
    for (int i = tid; i < d4; i += 256) {
        const uint32_t w = src4[i];
        const float f0 = (float)((int)(w & 0xFFu) - 128) * sc;
        const float f1 = (float)((int)((w >> 8) & 0xFFu) - 128) * sc;
        const float f2 = (float)((int)((w >> 16) & 0xFFu) - 128) * sc;
        const float f3 = (float)((int)(w >> 24) - 128) * sc;
        const uint32_t u0 = __float_as_uint(f0), u1 = __float_as_uint(f1);
        const uint32_t u2 = __float_as_uint(f2), u3 = __float_as_uint(f3);
        const uint32_t b0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
        const uint32_t b1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16;
        const uint32_t b2 = (u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16;
        const uint32_t b3 = (u3 + 0x7FFFu + ((u3 >> 16) & 1u)) >> 16;
        const uint2 packed = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        for (int s = 0; s < hc; ++s) h_base[h_row0 + (int64_t)s * (int64_t)d4 + i] = packed;
    }
    if (tid < hc) {
        ((__attribute__((address_space(1))) float*)pre)[row * (int64_t)hc + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
}
