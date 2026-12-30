/* w-link's collectives proxy kernels (tools/dsv41-hip/COLLECTIVES-DESIGN.md section 2.5): the GPU half of tcp_proxy,
 * the all-gather that can live inside a HIP graph. Per gather, on the model stream:
 *   stage   copies this rank's block into its transmit slot of a mapped coherent slab and into its own place in recv,
 *           then publishes the slot (`ready = seq`) for the host proxy thread, which sends it over TCP and receives
 *           the peer's block into the slot's receive half (`done = seq`);
 *   collect waits for `done == seq` (one guard load per block, never per thread), copies the peer's block into recv,
 *           and releases the slot (`consumed = seq`).
 * The sequence number lives in the slab and is advanced by the stage kernel itself, so a replayed graph runs fresh
 * gathers; the size and site of each gather are written into its slot for the proxy, which never sees the host call.
 * Every wait is bounded (wall_clock64 ticks): on timeout or a set abort word the kernel sets abort and returns without
 * touching the data, and the host proxy fails the collective. Ordering: the copies end with __threadfence_system and
 * the flags are system-scope release stores / acquire loads on fine-grained (coherent) host memory, as the gpuvis
 * Phase-0 test validated on gfx1151 (0 element errors over 161,930 exchanges per rank, slots reused >= 1,275 times). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

// the slab header: tf_ds_coll_shared / tf_ds_coll_slot, one definition in abi.h (checked against tcp_proxy.zig)

__device__ __forceinline__ bool tf_ds_coll_aborted(tf_ds_coll_shared* s) {
    return __hip_atomic_load(&s->abort, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
}

// 2 only over 0: the host's 1 (its poison, close) stays, so the proxy's log tells a device wait that gave up from the
// host's abort (tcp_proxy.zig deviceGaveUp)
__device__ __forceinline__ void tf_ds_coll_fail(tf_ds_coll_shared* s) {
    uint32_t idle = 0u;
    __hip_atomic_compare_exchange_strong(&s->abort, &idle, 2u, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Copies `bytes` (any size; 16-byte global words where both ends allow it) with the whole grid.
typedef uint32_t tf_ds_u32x4 __attribute__((ext_vector_type(4)));
#define TF_COLL_GLOBAL __attribute__((address_space(1)))

template <bool Dual>
__device__ __forceinline__ void tf_ds_coll_copy_impl(uint8_t* dst0, uint8_t* dst1, const uint8_t* src, uint64_t bytes) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const uintptr_t align_mask = (uintptr_t)dst0 | (uintptr_t)src | (Dual ? (uintptr_t)dst1 : (uintptr_t)0);
    if ((align_mask & 15) == 0) {
        const uint64_t n16 = bytes >> 4;
        const TF_COLL_GLOBAL tf_ds_u32x4* __restrict__ s4 = (const TF_COLL_GLOBAL tf_ds_u32x4*)(uintptr_t)src;
        TF_COLL_GLOBAL tf_ds_u32x4* __restrict__ d0 = (TF_COLL_GLOBAL tf_ds_u32x4*)(uintptr_t)dst0;
        TF_COLL_GLOBAL tf_ds_u32x4* __restrict__ d1 = (TF_COLL_GLOBAL tf_ds_u32x4*)(uintptr_t)dst1;
        uint64_t i = tid;
        const uint64_t step2 = step << 1;
        const uint64_t step3 = step2 + step;
        const uint64_t step4 = step << 2;
        for (; i + step3 < n16; i += step4) {
            const tf_ds_u32x4 v0 = s4[i];
            const tf_ds_u32x4 v1 = s4[i + step];
            const tf_ds_u32x4 v2 = s4[i + step2];
            const tf_ds_u32x4 v3 = s4[i + step3];
            d0[i] = v0;
            d0[i + step] = v1;
            d0[i + step2] = v2;
            d0[i + step3] = v3;
            if constexpr (Dual) {
                d1[i] = v0;
                d1[i + step] = v1;
                d1[i + step2] = v2;
                d1[i + step3] = v3;
            }
        }
        for (; i < n16; i += step) {
            const tf_ds_u32x4 v = s4[i];
            d0[i] = v;
            if constexpr (Dual) d1[i] = v;
        }
        for (uint64_t b = (n16 << 4) + tid; b < bytes; b += step) {
            const uint8_t v = src[b];
            dst0[b] = v;
            if constexpr (Dual) dst1[b] = v;
        }
    } else {
        for (uint64_t i = tid; i < bytes; i += step) {
            const uint8_t v = src[i];
            dst0[i] = v;
            if constexpr (Dual) dst1[i] = v;
        }
    }
}

__device__ __forceinline__ void tf_ds_coll_copy(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
    tf_ds_coll_copy_impl<false>(dst, nullptr, src, bytes);
}

// Phase 8A: fused single-read cached stage copy (reads `send` once, writes `tx` and `own` in one pass).
// Note: cached temporal store beats non-temporal store across 20 KiB - 4 MiB on gfx1151 UMA coherent slab.
__device__ __forceinline__ void tf_ds_coll_copy_stage_dual(uint8_t* tx, uint8_t* own, const uint8_t* send, uint64_t bytes) {
    tf_ds_coll_copy_impl<true>(tx, own, send, bytes);
}

__device__ __forceinline__ uint32_t tf_ds_coll_slot_of(uint64_t q, uint32_t nslot) {
    return ((nslot & (nslot - 1u)) == 0u) ? (uint32_t)(q & (uint64_t)(nslot - 1u)) : (uint32_t)(q % nslot);
}

__device__ __forceinline__ int tf_ds_coll_wait_slot_free(tf_ds_coll_shared* s, uint64_t q, uint32_t slot, uint32_t nslot, uint64_t deadline_ticks) {
    if (tf_ds_coll_aborted(s)) return 0;
    const uint64_t c0 = __hip_atomic_load(&s->slot[slot].consumed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (q <= nslot || c0 + nslot >= q) return 1;
    const uint64_t start = wall_clock64();
    uint32_t spins = 0u;
    while (true) {
        const uint64_t c = __hip_atomic_load(&s->slot[slot].consumed, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (c + nslot >= q) return 1;
        if ((spins & 63u) == 0u) {
            if (tf_ds_coll_aborted(s)) return 0;
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); return 0; }
        }
        spins++;
        __builtin_amdgcn_s_sleep(1);
    }
}

template <bool NeedAcquire = true>
__device__ __forceinline__ int tf_ds_coll_wait_done(tf_ds_coll_shared* s, uint64_t q, uint32_t slot, uint64_t deadline_ticks, bool check_abort_entry) {
    if (check_abort_entry && tf_ds_coll_aborted(s)) return 0;
    const uint64_t d0 = __hip_atomic_load(&s->slot[slot].done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (d0 == q) {
        if constexpr (NeedAcquire) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        return 1;
    }
    if (d0 > q) { tf_ds_coll_fail(s); return 0; }
    const uint64_t start = wall_clock64();
    uint32_t spins = 0u;
    while (true) {
        const uint64_t d = __hip_atomic_load(&s->slot[slot].done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (d == q) {
            if constexpr (NeedAcquire) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            return 1;
        }
        if (d > q) { tf_ds_coll_fail(s); return 0; }
        if ((spins & 63u) == 0u) {
            if (tf_ds_coll_aborted(s)) return 0;
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); return 0; }
        }
        spins++;
        __builtin_amdgcn_s_sleep(1);
    }
}

template <bool WaitDone>
__device__ __forceinline__ bool tf_ds_coll_stage_phase(
    tf_ds_coll_shared* s, const uint8_t* send, uint8_t* tx, uint8_t* own,
    uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site, uint64_t deadline_ticks,
    uint64_t& q_out, uint32_t& slot_out) {
    __shared__ uint64_t q_s;
    __shared__ uint32_t slot_s;
    __shared__ int go;
    if (threadIdx.x == 0) {
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1;
        const uint32_t slot = tf_ds_coll_slot_of(q, nslot);
        q_s = q;
        slot_s = slot;
        go = tf_ds_coll_wait_slot_free(s, q, slot, nslot, deadline_ticks);
    }
    tf_ds_lds_sync();
    if (!go) return false;
    const uint64_t q = q_s;
    const uint32_t slot = slot_s;
    const bool direct = (tx == nullptr);
    if (!direct) {
        const uint64_t off = (uint64_t)slot * slot_bytes;
        if (own != send) tf_ds_coll_copy_stage_dual(tx + off, own, send, bytes);
        else tf_ds_coll_copy(tx + off, send, bytes);
        // Drain every wave's global stores to GL2 before lds_sync() so wave 0's release sees all 8 waves' writes.
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    tf_ds_lds_sync();
    if (threadIdx.x == 0) {
        const bool last = (gridDim.x == 1u) ||
            (__hip_atomic_fetch_add(&s->staged, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x);
        if (last) {
            if (gridDim.x > 1u) __hip_atomic_store(&s->staged, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s->slot[slot].bytes = bytes;
            s->slot[slot].site = site;
            s->slot[slot].pad[0] = direct ? (uint64_t)(uintptr_t)send : 0ull;
            __hip_atomic_store(&s->seq, q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            // Single system-scope release publishes all prior copy/metadata writes before Host observes ready == q.
            __hip_atomic_store(&s->slot[slot].ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if constexpr (WaitDone) go = tf_ds_coll_wait_done<true>(s, q, slot, deadline_ticks, false);
    }
    if constexpr (WaitDone) {
        tf_ds_lds_sync();
        if (!go) return false;
        // All 8 waves across both CUs of the WGP must acquire host writes before reading `rx`.
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    q_out = q;
    slot_out = slot;
    return true;
}

__device__ __forceinline__ void tf_ds_coll_collect_copy_release(
    tf_ds_coll_shared* s, const uint8_t* rx, uint8_t* peer, uint64_t bytes, uint64_t slot_bytes,
    uint64_t q, uint32_t slot) {
    if (rx != nullptr) {
        tf_ds_coll_copy(peer, rx + (uint64_t)slot * slot_bytes, bytes);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        tf_ds_lds_sync();
    }
    if (threadIdx.x == 0) {
        const bool last = (gridDim.x == 1u) ||
            (__hip_atomic_fetch_add(&s->collected, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x);
        if (last) {
            if (gridDim.x > 1u) __hip_atomic_store(&s->collected, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&s->slot[slot].consumed, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* stage: tx = slab transmit slots (nslot x slot_bytes), own = recv + rank * bytes (skipped when equal to send). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_stage(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site,
        uint64_t deadline_ticks) {
    uint64_t q;
    uint32_t slot;
    (void)tf_ds_coll_stage_phase<false>(s, send, tx, own, bytes, slot_bytes, nslot, site, deadline_ticks, q, slot);
}

/* collect: rx = slab receive slots (nslot x slot_bytes), peer = recv + peer_rank * bytes. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect(tf_ds_coll_shared* s, const uint8_t* rx,
        uint8_t* peer, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint64_t deadline_ticks) {
    __shared__ int go;
    __shared__ uint64_t q_s;
    __shared__ uint32_t slot_s;
    if (threadIdx.x == 0) {
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t slot = tf_ds_coll_slot_of(q, nslot);
        q_s = q;
        slot_s = slot;
        go = tf_ds_coll_wait_done<true>(s, q, slot, deadline_ticks, true);
    }
    tf_ds_lds_sync();
    if (!go) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    tf_ds_coll_collect_copy_release(s, rx, peer, bytes, slot_bytes, q_s, slot_s);
}

/* Fused single-launch stage + wait + collect for non-overlapped all-gathers (eliminates 1 launch + HSA drain gap).
 * Caller MUST cap gridDim.x to guaranteed co-resident WGs (<= 16) so all WGs finish staging before polling done. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_allgather(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, const uint8_t* rx, uint8_t* peer, uint64_t bytes, uint64_t slot_bytes,
        uint32_t nslot, uint32_t site, uint64_t deadline_ticks) {
    uint64_t q;
    uint32_t slot;
    if (!tf_ds_coll_stage_phase<true>(s, send, tx, own, bytes, slot_bytes, nslot, site, deadline_ticks, q, slot))
        return;
    tf_ds_coll_collect_copy_release(s, rx, peer, bytes, slot_bytes, q, slot);
}

/* Shared 1-wave direct RDMA stage helper (only 1 system release on `ready`; seq/consumed stay GPU-private). */
__device__ __forceinline__ bool tf_ds_coll_direct_stage_impl(
    tf_ds_coll_shared* s, const uint8_t* send, uint64_t bytes, uint32_t nslot, uint32_t site,
    uint64_t deadline_ticks, uint64_t& q_out, uint32_t& slot_out) {
    const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1;
    const uint32_t slot = tf_ds_coll_slot_of(q, nslot);
    if (!tf_ds_coll_wait_slot_free(s, q, slot, nslot, deadline_ticks)) return false;
    s->slot[slot].bytes = bytes;
    s->slot[slot].site = site;
    s->slot[slot].pad[0] = (uint64_t)(uintptr_t)send;
    __hip_atomic_store(&s->seq, q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&s->slot[slot].ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    q_out = q;
    slot_out = slot;
    return true;
}

/* Zero-LDS, zero-barrier 1-wave direct RDMA synchronization kernels (direct == true: no copy, grid={1}, block={32}). */
extern "C" __global__ void __launch_bounds__(32) tf_ds_coll_direct_stage(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site,
        uint64_t deadline_ticks) {
    (void)tx;
    (void)own;
    (void)slot_bytes;
    if (threadIdx.x != 0) return;
    uint64_t q;
    uint32_t slot;
    (void)tf_ds_coll_direct_stage_impl(s, send, bytes, nslot, site, deadline_ticks, q, slot);
}

extern "C" __global__ void __launch_bounds__(32) tf_ds_coll_direct_collect(tf_ds_coll_shared* s, const uint8_t* rx,
        uint8_t* peer, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint64_t deadline_ticks) {
    (void)rx;
    (void)peer;
    (void)bytes;
    (void)slot_bytes;
    if (threadIdx.x != 0) return;
    const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t slot = tf_ds_coll_slot_of(q, nslot);
    if (!tf_ds_coll_wait_done<false>(s, q, slot, deadline_ticks, true)) return;
    __hip_atomic_store(&s->slot[slot].consumed, q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ void __launch_bounds__(32) tf_ds_coll_direct_allgather(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, const uint8_t* rx, uint8_t* peer, uint64_t bytes, uint64_t slot_bytes,
        uint32_t nslot, uint32_t site, uint64_t deadline_ticks) {
    (void)tx;
    (void)own;
    (void)rx;
    (void)peer;
    (void)slot_bytes;
    if (threadIdx.x != 0) return;
    uint64_t q;
    uint32_t slot;
    if (!tf_ds_coll_direct_stage_impl(s, send, bytes, nslot, site, deadline_ticks, q, slot)) return;
    if (!tf_ds_coll_wait_done<false>(s, q, slot, deadline_ticks, false)) return;
    __hip_atomic_store(&s->slot[slot].consumed, q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
