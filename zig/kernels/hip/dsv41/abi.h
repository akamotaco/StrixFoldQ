/* The dsv41 HIP kernel ABI (tools/dsv41-hip/ADAPTER.md section 6): the version the kit and the binary must share, and
 * every struct a kernel takes by value. Included by every .hip file of the kit and translated for Zig by the build, so
 * each struct has one definition. Rules: fixed-width types only (uint64_t for device addresses), no bool, enum, long,
 * pointer or bitfield members, natural alignment, explicit padding, and a size + every-offset assertion per struct.
 * Bump TF_DS_HIP_ABI_VERSION on any change to a struct, a kernel's parameter list or its documented semantics. */
#ifndef TF_DS_HIP_ABI_H
#define TF_DS_HIP_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TF_DS_HIP_ABI_VERSION 2

#ifdef __cplusplus
#define TF_DS_ASSERT(c, m) static_assert(c, m)
#else
#define TF_DS_ASSERT(c, m) _Static_assert(c, m)
#endif

/* ABI test (tf-dsv41-hip-abi-test): one of each member width, with padding the layout must reproduce. */
typedef struct {
    uint64_t addr;
    int32_t i32;
    float f32;
    uint64_t words[3];
    int64_t i64;
    uint16_t u16;
    uint8_t u8;
    uint8_t pad0;
    uint32_t u32;
    double f64;
} tf_ds_abi_mixed;
TF_DS_ASSERT(sizeof(tf_ds_abi_mixed) == 64, "tf_ds_abi_mixed size");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, addr) == 0, "addr");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i32) == 8, "i32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f32) == 12, "f32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, words) == 16, "words");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i64) == 40, "i64");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u16) == 48, "u16");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u8) == 50, "u8");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, pad0) == 51, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u32) == 52, "u32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f64) == 56, "f64");

/* ABI test: a large 1424-byte by-value kernarg struct. */
typedef struct {
    uint64_t w[176];
    int32_t n;
    int32_t m;
    int32_t discard;
    int32_t pad0;
} tf_ds_abi_big;
TF_DS_ASSERT(sizeof(tf_ds_abi_big) == 1424, "tf_ds_abi_big size");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, n) == 1408, "n");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, m) == 1412, "m");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, discard) == 1416, "discard");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, pad0) == 1420, "pad0");


/* w-tri: sparse attention with a sink (aux_attn.hip, tf_ds_aux_sparse_attn_h32_d512). Device addresses: q bf16
 * [rows, 32, 512]; wsrc bf16 window rows; wlo int64 [1] (a linear window's first position); comp bf16 [N, 512] or
 * FP4 codes u8 [N, 256] with csc E4M3 scales u8 [N, 32]; idx int64 [rows, n_idx] (-1 none); pos int64 [rows]; pm, pl,
 * po fp32: the split partials in the layout of the Triton _sparse_attn_part (merged by the Triton merge kernels), or
 * out bf16 [rows, 32, 512] (one pass); sink fp32 [32]; rbase / cbase int64 [rows] (per-row ring / compressed bases).
 * flags: 1 ring, 2 compressed keys, 4 packed FP4, 8 one pass, 16 per-row bases. Grid (rows, 1, splits), block 256. */
typedef struct {
    uint64_t q, wsrc, wlo, comp, csc, idx, pos, pm, pl, po, sink, out, rbase, cbase;
    int32_t ring_size, n_idx, rows, heads;
    int32_t win, splits, flags, pad0;
    float scale;
    int32_t pad1;
} tf_ds_aux_attn_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_attn_args) == 152, "tf_ds_aux_attn_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wsrc) == 8, "wsrc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wlo) == 16, "wlo");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, comp) == 24, "comp");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, csc) == 32, "csc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, idx) == 40, "idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pm) == 56, "pm");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pl) == 64, "pl");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, po) == 72, "po");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, sink) == 80, "sink");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, out) == 88, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rbase) == 96, "rbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, cbase) == 104, "cbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, ring_size) == 112, "ring_size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, n_idx) == 116, "n_idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rows) == 120, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, heads) == 124, "heads");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, win) == 128, "win");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, splits) == 132, "splits");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, flags) == 136, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad0) == 140, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, scale) == 144, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad1) == 148, "pad1");

/* Pack D1 (FITQ 2.0): Fused one-pass prefill sparse attention + inverse RoPE + Block-128 A8 quant
 * (aux_attn.hip, tf_ds_aux_sparse_attn_h32_d512_rot_b128). Eliminates ch.o BF16 DRAM write+read and
 * fq2_woa_rot_q_b128_rope launch (0-bit exact). Grid (rows, 1, 1), block 256. */
typedef struct {
    uint64_t q, wsrc, wlo, comp, csc, idx, pos, sink, rbase, cbase;
    uint64_t cos_t, sin_t, sign_in, act_i8, act_scale, act_sum;
    int32_t ring_size, n_idx, rows, heads;
    int32_t win, rd, flags, pad0;
    float scale;
    int32_t pad1;
} tf_ds_aux_attn_rot1024_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_attn_rot1024_args) == 168, "tf_ds_aux_attn_rot1024_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, wsrc) == 8, "wsrc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, wlo) == 16, "wlo");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, comp) == 24, "comp");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, csc) == 32, "csc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, idx) == 40, "idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, sink) == 56, "sink");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, rbase) == 64, "rbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, cbase) == 72, "cbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, cos_t) == 80, "cos_t");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, sin_t) == 88, "sin_t");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, sign_in) == 96, "sign_in");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, act_i8) == 104, "act_i8");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, act_scale) == 112, "act_scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, act_sum) == 120, "act_sum");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, ring_size) == 128, "ring_size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, n_idx) == 132, "n_idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, rows) == 136, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, heads) == 140, "heads");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, win) == 144, "win");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, rd) == 148, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, flags) == 152, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, pad0) == 156, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, scale) == 160, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_rot1024_args, pad1) == 164, "pad1");

/* OPT-F7: native HIP sparse attention split-merge (replaces Triton _sparse_attn_merge).
 * Grid (rows, heads, 1), block 128 (4 dims/thread, 0 LDS, 0 barriers). */
typedef struct {
    uint64_t pm, pl, po, sink, out;
    int32_t rows, heads, hd, splits;
} tf_ds_aux_attn_merge_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_attn_merge_args) == 56, "tf_ds_aux_attn_merge_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, pm) == 0, "pm");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, pl) == 8, "pl");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, po) == 16, "po");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, sink) == 24, "sink");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, out) == 32, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, rows) == 40, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, heads) == 44, "heads");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, hd) == 48, "hd");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_merge_args, splits) == 52, "splits");

/* w-tri: the indexer's scores of a prompt chunk (aux_index.hip, tf_ds_aux_index_rows_h32_d128). Device addresses: q
 * bf16 [rows, 32, 128]; k FP4 codes u8 [>= n, 64] with ks E8M0 scales u8 [>= n, 4]; w bf16 [rows, 32]; vis int64
 * [rows]; out fp32 [rows, n] scores or (flags bit 0) int64 keys; tmax int64 [rows, nt] (flags bit 1, with keys), nt =
 * ceil(n / 64); pool u8 [rows, pool_ms] candidate block mask (Phase 9C P2, flags bit 2, block size cb, skips
 * masked-out key tiles & subtiles). Grid (ceil(rows / 8), splits, 1), block 256. */
typedef struct {
    uint64_t q, k, ks, w, vis, out, tmax, pool;
    int32_t rows, n, nt, flags, pool_ms, cb;
} tf_ds_aux_index_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_args) == 88, "tf_ds_aux_index_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, tmax) == 48, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, pool) == 56, "pool");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, rows) == 64, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, n) == 68, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, nt) == 72, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, flags) == 76, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, pool_ms) == 80, "pool_ms");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, cb) == 84, "cb");

/* Phase 8C: Native HIP decode indexer (aux_index.hip, tf_ds_aux_index_dec_h32_d128), replacing Triton _index_score
 * (with per-row bases, candidate masks, dead_pad) and _index_score_cand. flags: 1 keys, 2 tmax, 4 has_base,
 * 8 has_cand, 16 dead_pad, 32 cand_blocks. Grid (rows, splits, 1), block 256. */
typedef struct {
    uint64_t q, k, ks, w, vis, kb, cand, out, tmax;
    int32_t rows, n, nout, nt, cs, cb, flags, pad0;
} tf_ds_aux_index_dec_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_dec_args) == 104, "tf_ds_aux_index_dec_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, kb) == 40, "kb");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cand) == 48, "cand");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, out) == 56, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, tmax) == 64, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, rows) == 72, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, n) == 76, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nout) == 80, "nout");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nt) == 84, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cs) == 88, "cs");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cb) == 92, "cb");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, flags) == 96, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, pad0) == 100, "pad0");

/* OPT-3: Single-kernel fused pruned top-k selection (aux.hip, tf_ds_aux_topk_pruned_f32), replacing the 5-kernel pipeline
 * with zero intermediate DRAM traffic (0-bit exact, BN = 64, 1 <= k <= 512, arbitrary nt >= k). Grid (rows, 1, 1), block 1024. */
typedef struct {
    uint64_t keys, tmax, vis, out;
    int64_t ks;
    int32_t rows, n, nt, k;
} tf_ds_aux_topk_pruned_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_topk_pruned_args) == 56, "tf_ds_aux_topk_pruned_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, keys) == 0, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, tmax) == 8, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, vis) == 16, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, out) == 24, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, ks) == 32, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, rows) == 40, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, n) == 44, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, nt) == 48, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_pruned_args, k) == 52, "k");

/* OPT-F7: native HIP topk_sel, topk_finish, and gather_tiles args (replaces Triton _topk_sel, _topk_finish, _gather_tiles). */
typedef struct {
    uint64_t keys, vis, out;
    int64_t ks;
    int32_t rows, n, k, pad0;
} tf_ds_aux_topk_sel_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_topk_sel_args) == 48, "tf_ds_aux_topk_sel_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, keys) == 0, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, vis) == 8, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, ks) == 24, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, n) == 36, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, k) == 40, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_topk_sel_args, pad0) == 44, "pad0");

/* OPT-F7: native HIP score_keys (replaces Triton _score_keys). flags bit 0: has_tmax. Grid (rows, ceil(n/256), 1), block 256. */
typedef struct {
    uint64_t score, out, tmax;
    int32_t rows, n, nt, flags;
} tf_ds_aux_score_keys_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_score_keys_args) == 40, "tf_ds_aux_score_keys_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, score) == 0, "score");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, out) == 8, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, tmax) == 16, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, rows) == 24, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, n) == 28, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, nt) == 32, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_score_keys_args, flags) == 36, "flags");

/* Fused FITQ 2.0 attention split-merge + inverse RoPE + Block-128 A8 quant (fitq2_linear.hip).
 * Eliminates _sparse_attn_merge + aux_rope_heads(inv) + fq2_woa_rot_q_b128 and two rd.o VRAM round-trips per layer.
 * Grid (rows, groups, 1), block 256. */
typedef struct {
    uint64_t pm, pl, po, sink, cos_t, sin_t, pos, sign_in, act_i8, act_scale, act_sum;
    int32_t rows, groups, splits, rd;
} tf_ds_fitq_attn_rot1024_args;
TF_DS_ASSERT(sizeof(tf_ds_fitq_attn_rot1024_args) == 104, "tf_ds_fitq_attn_rot1024_args size");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pm) == 0, "pm");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pl) == 8, "pl");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, po) == 16, "po");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sink) == 24, "sink");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, cos_t) == 32, "cos_t");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sin_t) == 40, "sin_t");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sign_in) == 56, "sign_in");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_i8) == 64, "act_i8");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_scale) == 72, "act_scale");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_sum) == 80, "act_sum");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, rows) == 88, "rows");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, groups) == 92, "groups");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, splits) == 96, "splits");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, rd) == 100, "rd");

/* w-tri: the mHC posted streams and mixes of a prompt chunk (aux_hc.hip, tf_ds_aux_hc_mix_pf_d5120). Device addresses:
 * x bf16 [rows, 4, 5120]; xo bf16 [rows, 4, 5120] (flags bit 0, posted); g fp32 [world, rows, 5120], rank q at
 * g + q rs elements; post fp32 [rows, 4]; comb fp32 [rows, 4, 4]; fn fp32 [24, 20480]; part fp32 [rows, 40, 32]
 * (slots 0..24 written). world 1 or 2. Grid (10 ceil(rows / 32), 1, 1), block 256. */
typedef struct {
    uint64_t x, xo, g, post, comb, fn, part;
    int64_t rs;
    int32_t rows, world, flags, pad0;
} tf_ds_aux_hc_mix_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_mix_args) == 80, "tf_ds_aux_hc_mix_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, xo) == 8, "xo");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, g) == 16, "g");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, post) == 24, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, comb) == 32, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, fn) == 40, "fn");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, part) == 48, "part");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, rs) == 56, "rs");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, rows) == 64, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, world) == 68, "world");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, flags) == 72, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, pad0) == 76, "pad0");

/* Pack D2: mHC prefill posted streams + mixes + pre-collapsed c_out (bf16 [rows, 5120] = sum_s pre_in[s]*xo[s]),
 * paired with tf_ds_aux_hc_finish_c_d5120 so finish reads 1 stream (c_out) instead of 4 streams (xo). 0-bit exact.
 * Grid (10 ceil(rows / 32), 1, 1), block 256. */
typedef struct {
    uint64_t x, xo, g, post, comb, fn, part, pre_in, c_out;
    int64_t rs;
    int32_t rows, world, flags, pad0;
} tf_ds_aux_hc_mix_c_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_mix_c_args) == 96, "tf_ds_aux_hc_mix_c_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, xo) == 8, "xo");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, g) == 16, "g");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, post) == 24, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, comb) == 32, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, fn) == 40, "fn");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, part) == 48, "part");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, pre_in) == 56, "pre_in");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, c_out) == 64, "c_out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, rs) == 72, "rs");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, rows) == 80, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, world) == 84, "world");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, flags) == 88, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_c_args, pad0) == 92, "pad0");

/* Phase 7B: single-pass non-temporal mHC finish (aux_hc.hip, tf_ds_aux_hc_finish_d5120), replacing _hc_finish on
 * prefill chunks (reads X once instead of twice). Grid (rows, 1, 1), block 320. flags: 0. */
typedef struct {
    uint64_t x, part, base, scale, pre_in, nw, out, pre_out, post, comb;
    float eps, hc_eps;
    int32_t rows, iters, flags, pad0;
} tf_ds_aux_hc_finish_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_finish_args) == 104, "tf_ds_aux_hc_finish_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, part) == 8, "part");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, base) == 16, "base");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, scale) == 24, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pre_in) == 32, "pre_in");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, nw) == 40, "nw");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, out) == 48, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pre_out) == 56, "pre_out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, post) == 64, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, comb) == 72, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, eps) == 80, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, hc_eps) == 84, "hc_eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, rows) == 88, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, iters) == 92, "iters");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, flags) == 96, "flags");

/* Stage 5: fused hc_finish_c + Block-128 rotated A8 quant (single-output MoE q1 or dual-output plain8 attn q2).
 * rot_flags bit 0: skip writing BF16 base.out when no downstream consumer reads ch.x. 0-bit exact. */
typedef struct {
    tf_ds_aux_hc_finish_args base;
    uint64_t sign_in1, act_i8_1, act_scale_1, act_sum_1;
    uint64_t sign_in2, act_i8_2, act_scale_2;
    uint32_t rot_flags, rot_pad0;
} tf_ds_aux_hc_finish_rot_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_finish_rot_args) == 168, "tf_ds_aux_hc_finish_rot_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, base) == 0, "base");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, sign_in1) == 104, "sign_in1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, act_i8_1) == 112, "act_i8_1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, act_scale_1) == 120, "act_scale_1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, act_sum_1) == 128, "act_sum_1");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, sign_in2) == 136, "sign_in2");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, act_i8_2) == 144, "act_i8_2");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, act_scale_2) == 152, "act_scale_2");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, rot_flags) == 160, "rot_flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_rot_args, rot_pad0) == 164, "rot_pad0");

/* OPT-5: single-pass mHC Engram gate (aux_hc.hip, tf_ds_aux_engram_gate_d5120), replacing Triton _engram_gate.
 * Reads V once per row and H/K once per stream (NT loads/stores for rows > 256, cached for rows <= 256; identical
 * reduction order across all row counts for chunk-size invariance). Grid (rows, 1, 1), block 320. */
typedef struct {
    uint64_t h, kv, qk, out;
    float eps;
    int32_t rows;
} tf_ds_aux_engram_gate_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_engram_gate_args) == 40, "tf_ds_aux_engram_gate_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, h) == 0, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, kv) == 8, "kv");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, qk) == 16, "qk");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, out) == 24, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, eps) == 32, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_engram_gate_args, rows) == 36, "rows");

/* OPT-F7: native HIP mHC post (replaces Triton _hc_post and _hc_post_only), xo may alias x.
 * Grid (rows, d / 1024, 1), block 128 (8 cols/thread, NT streaming when rows > 128). */
typedef struct {
    uint64_t g, x, xo, post, comb;
    int64_t rs;
    int32_t rows, d, world, flags;
} tf_ds_aux_hc_post_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_post_args) == 64, "tf_ds_aux_hc_post_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, g) == 0, "g");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, x) == 8, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, xo) == 16, "xo");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, post) == 24, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, comb) == 32, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, rs) == 40, "rs");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, rows) == 48, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, d) == 52, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, world) == 56, "world");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_post_args, flags) == 60, "flags");

/* OPT-F7: native HIP mHC collapse / tap (replaces Triton _collapse and _tap).
 * Grid (rows, d / 1024, 1), block 128 (8 cols/thread). */
typedef struct {
    uint64_t x, pre, out;
    int64_t os;
    int32_t rows, d;
} tf_ds_aux_hc_collapse_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_collapse_args) == 40, "tf_ds_aux_hc_collapse_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, pre) == 8, "pre");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, os) == 24, "os");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_collapse_args, d) == 36, "d");

/* OPT-F7: native HIP BF16 embed_init (replaces Triton _embed_init). Grid (rows, d / 1024, 1), block 128. */
typedef struct {
    uint64_t emb, ids, h, pre;
    int32_t rows, d, hc, pad0;
} tf_ds_aux_embed_init_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_embed_init_args) == 48, "tf_ds_aux_embed_init_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, emb) == 0, "emb");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, ids) == 8, "ids");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, h) == 16, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, pre) == 24, "pre");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, d) == 36, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, hc) == 40, "hc");
TF_DS_ASSERT(offsetof(tf_ds_aux_embed_init_args, pad0) == 44, "pad0");

/* OPT-F7: native HIP row RMSNorm (replaces Triton _rmsnorm). Grid (rows, 1, 1), block 256. */
typedef struct {
    uint64_t x, w, out;
    int64_t xs, os;
    float eps;
    int32_t rows, d, pad0;
} tf_ds_aux_tri_rmsnorm_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_tri_rmsnorm_args) == 56, "tf_ds_aux_tri_rmsnorm_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, xs) == 24, "xs");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, os) == 32, "os");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, eps) == 40, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, rows) == 44, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, d) == 48, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_tri_rmsnorm_args, pad0) == 52, "pad0");

/* Wave 4B: fused Ratio-2 decode KV gather + compress2 softmax + tri_rmsnorm (0-bit exact). Grid (rows, 1, 1), block 256. */
typedef struct {
    uint64_t raw_kv, raw_score, gi, w, out, invalid;
    uint64_t n_raw;
    float eps;
    int32_t rows, d, pad0;
} tf_ds_aux_gather_compress2_rmsnorm_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_gather_compress2_rmsnorm_args) == 72, "tf_ds_aux_gather_compress2_rmsnorm_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, raw_kv) == 0, "raw_kv");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, raw_score) == 8, "raw_score");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, gi) == 16, "gi");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, out) == 32, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, invalid) == 40, "invalid");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, n_raw) == 48, "n_raw");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, eps) == 56, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, rows) == 60, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, d) == 64, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_compress2_rmsnorm_args, pad0) == 68, "pad0");

/* Phase 7B: 8-wave MoE router (aux_gate.hip, tf_ds_aux_route_parts_512), replacing Triton _route_parts (kc > 0) and
 * _route (kc == 0) for ne <= 512, topk <= 16, slots <= 32. Grid (rows, 1, 1), block 256.
 * `topp`: 0.0f = exact full top-k (0-bit identical); (0, 1) = cumulative-weight top-p expert pruning. */
typedef struct {
    uint64_t src, bias, pick, wts;
    float scale;
    int32_t shared_id, ne, topk, slots, kc, rows;
    float topp;
} tf_ds_aux_route_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_route_args) == 64, "tf_ds_aux_route_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, src) == 0, "src");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, bias) == 8, "bias");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, pick) == 16, "pick");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, wts) == 24, "wts");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, scale) == 32, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, shared_id) == 36, "shared_id");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, ne) == 40, "ne");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, topk) == 44, "topk");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, slots) == 48, "slots");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, kc) == 52, "kc");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, rows) == 56, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, topp) == 60, "topp");

/* Phase 9D: Native HIP MoE decode router partial matmul (aux_gate.hip, tf_ds_aux_rowmm_parts_e32 / _e32_w4), replacing
 * Triton _rowmm_parts bit-for-bit (0 ULP via exact in-lane FMA + RDNA3 DPP row_shr:8,4,2,1 + permlanex16).
 * x bf16 [rows, k] (row stride xs); w fp16 [n, k]; s fp32 [rows, kc, n] where kc = k / 256.
 * Grid (kc, ceil(n / 32), 1), block 64 (epw=16, N>128) or block 128 (epw=8, N<=128). */
typedef struct {
    uint64_t x, w, s;
    int32_t xs, rows, k, n, kc, pad0;
} tf_ds_aux_rowmm_parts_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rowmm_parts_args) == 48, "tf_ds_aux_rowmm_parts_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, s) == 16, "s");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, xs) == 24, "xs");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, rows) == 28, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, k) == 32, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, n) == 36, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, kc) == 40, "kc");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, pad0) == 44, "pad0");

/* OPT-F7: native HIP rowmm2 / rowmm_wts (replaces Triton _rowmm2 & _rowmm2r, 0-ULP exact).
 * flags bit 0: WTS (bf16 scaled output), else fp32 output. Grid (n, 1, 1), block 640. */
typedef struct {
    uint64_t x, w, out;
    int32_t xs, rows, k, n;
    float scale;
    int32_t flags;
} tf_ds_aux_rowmm2_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rowmm2_args) == 48, "tf_ds_aux_rowmm2_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, xs) == 24, "xs");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, rows) == 28, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, k) == 32, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, n) == 36, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, scale) == 40, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm2_args, flags) == 44, "flags");

/* w-link: tcp_proxy's mapped coherent slab header (coll.hip; tcp_proxy.zig Shared/Slot). One slot per gather in flight:
 * ready/done/consumed are generations (the gather's sequence number), bytes and site describe the gather for the host
 * proxy thread. Cacheline-separated to eliminate CPU-GPU false sharing:
 *   - tf_ds_coll_slot CL0 (0..63):   GPU-written (ready, consumed, bytes, site, pad[4])
 *   - tf_ds_coll_slot CL1 (64..127): Host-written (done, pad_done[7])
 *   - tf_ds_coll_shared CL0 (0..63): cold fault word (abort)
 *   - tf_ds_coll_shared CL1 (64..127): GPU-private hot counters (seq, staged, collected)
 * Total size = 128 + 16 * 128 = 2176 B (fits inside the 4096 B slab header before tx_off). */
typedef struct {
    uint64_t ready, consumed, bytes, site, pad[4];
    uint64_t done, pad_done[7];
} tf_ds_coll_slot;
TF_DS_ASSERT(sizeof(tf_ds_coll_slot) == 128, "tf_ds_coll_slot size");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, ready) == 0, "ready");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, consumed) == 8, "consumed");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, bytes) == 16, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, site) == 24, "site");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, pad) == 32, "pad");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, done) == 64, "done");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, pad_done) == 72, "pad_done");

#define TF_DS_COLL_MAX_SLOTS 16
typedef struct {
    uint32_t abort, pad0;
    uint64_t pad_abort[7];
    uint64_t seq;
    uint32_t staged, collected;
    uint64_t pad1[6];
    tf_ds_coll_slot slot[TF_DS_COLL_MAX_SLOTS];
} tf_ds_coll_shared;
TF_DS_ASSERT(sizeof(tf_ds_coll_shared) == 128 + TF_DS_COLL_MAX_SLOTS * 128, "tf_ds_coll_shared size");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, abort) == 0, "abort");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad0) == 4, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad_abort) == 8, "pad_abort");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, seq) == 64, "seq");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, staged) == 72, "staged");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, collected) == 76, "collected");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad1) == 80, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, slot) == 128, "slot");

/* w-tri: the MoE router gate's logits of a prompt chunk (aux_gate.hip, tf_ds_aux_gate_logits_d5120). Device addresses:
 * x bf16 [rows, 5120]; w fp16 [ne, 5120] (the weight as stored); out fp32 [rows, ne] = x . w^T (or bf16 [rows, ne] =
 * bf16(bf16(x . w^T) * scale) when flags bit 0 is set, fusing aux.bf16_scale for ne = 32). Two builds:
 * tf_ds_aux_gate_logits_d5120 for ne a multiple of 64 (384 routed experts, the drafter's 128): grid (ceil(rows / 128),
 * ne / 64, 1), block 256; tf_ds_aux_gate_logits_n32_d5120 for ne = 32 (the indexer's weights_proj): grid
 * (ceil(rows / 32), 1, 1), block 128. */
typedef struct {
    uint64_t x, w, out;
    int32_t rows, ne, flags;
    float scale;
} tf_ds_aux_gate_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_gate_args) == 40, "tf_ds_aux_gate_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, rows) == 24, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, ne) == 28, "ne");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, flags) == 32, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, scale) == 36, "scale");

/* w-tri: the attention heads' RoPE (aux_rope.hip, tf_ds_aux_rope_heads), _rope_heads' bits. Device addresses: x bf16
 * [rows, h, hd] (rotated in place: the last rd dims of each head as pairs); cos, sin fp32 [positions, rd / 2]; pos
 * int64 [rows]. rd a multiple of 8 (64); flags bit 0: inverse. Grid (ceil(rows h rd / 8 / 256), 1, 1), block 256. */
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_aux_rope_heads_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rope_heads_args) == 56, "tf_ds_aux_rope_heads_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, cos) == 8, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, sin) == 16, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pos) == 24, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, h) == 36, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, hd) == 40, "hd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rd) == 44, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, flags) == 48, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pad0) == 52, "pad0");

/* Fused window KV RMSNorm + RoPE + E4M3 quant-dequant + ring scatter (aux_rope.hip, tf_ds_aux_kv_norm_rope),
 * replacing Triton _kv_norm_rope for D = 512 (0-bit exact). flags bit 0: QUANT. Grid (rows, 1, 1), block 128. */
typedef struct {
    uint64_t y, w, cos, sin, pos, out, ring, slot_of;
    float eps;
    int32_t rows, d, rd, flags, pad0;
} tf_ds_aux_kv_norm_rope_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_kv_norm_rope_args) == 88, "tf_ds_aux_kv_norm_rope_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, y) == 0, "y");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, cos) == 16, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, sin) == 24, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, pos) == 32, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, ring) == 48, "ring");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, slot_of) == 56, "slot_of");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, eps) == 64, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, rows) == 68, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, d) == 72, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, rd) == 76, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, flags) == 80, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_kv_norm_rope_args, pad0) == 84, "pad0");

/* Fused optional RMSNorm + RoPE + packed FP4 store (aux_rope.hip, tf_ds_aux_rmsnorm_rope_fp4_store) for D in {128, 512},
 * block in {16, 32}. flags: bit 0 do_norm, bit 1 e4m3 scales (else e8m0), bit 2 exact_mode (prompt.zig FMA/rsqrt).
 * Grid (ceil(rows / (256 / (d / 2))), 1, 1), block 256. */
typedef struct {
    uint64_t x, w, cos, sin, pos, codes, scales, dst_rows;
    float eps;
    int32_t xs, rows, d, rd, block, flags, pad0;
} tf_ds_aux_rmsnorm_rope_fp4_store_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rmsnorm_rope_fp4_store_args) == 96, "tf_ds_aux_rmsnorm_rope_fp4_store_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, cos) == 16, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, sin) == 24, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, pos) == 32, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, codes) == 40, "codes");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, scales) == 48, "scales");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, dst_rows) == 56, "dst_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, eps) == 64, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, xs) == 68, "xs");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, rows) == 72, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, d) == 76, "d");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, rd) == 80, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, block) == 84, "block");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, flags) == 88, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_rmsnorm_rope_fp4_store_args, pad0) == 92, "pad0");

/* Fused indexer query RoPE + FP4 pow2 quant-dequant (aux_rope.hip, tf_ds_aux_rope_fp4qd_p2) for hd = 128, block = 32.
 * Reads bf16 x [rows, h, 128] once, applies RoPE on last rd dims, quant-dequants per 32 elems to bf16 out.
 * Grid (ceil(rows * h / 4), 1, 1), block 256 (4 heads/WG, 0 LDS, 0 barriers). */
typedef struct {
    uint64_t x, cos, sin, pos, out;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_aux_rope_fp4qd_p2_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rope_fp4qd_p2_args) == 64, "tf_ds_aux_rope_fp4qd_p2_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, cos) == 8, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, sin) == 16, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, pos) == 24, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, out) == 32, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, rows) == 40, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, h) == 44, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, hd) == 48, "hd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, rd) == 52, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, flags) == 56, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_fp4qd_p2_args, pad0) == 60, "pad0");

/* glue.l2_prefetch's first parameter (ops.zig Prefetch): up to 16 device ranges, each
 * its first byte and length; the kernel's other two parameters are int64 delay_ns and wave_ns. */
typedef struct {
    uint64_t ptr[16];
    uint64_t bytes[16];
    int32_t n;
    int32_t pad0;
} tf_ds_prefetch;
TF_DS_ASSERT(sizeof(tf_ds_prefetch) == 264, "tf_ds_prefetch size");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, ptr) == 0, "ptr");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, bytes) == 128, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, n) == 256, "n");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, pad0) == 260, "pad0");

// tf_ds_markov_key (aux_markov.hip): a row's sampling seed, its first draft's position and 1 / its draft temperature
typedef struct {
    uint64_t seed, position;
    float inv_t;
    uint32_t pad0;
} tf_ds_markov_key;
TF_DS_ASSERT(sizeof(tf_ds_markov_key) == 24, "tf_ds_markov_key size");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, seed) == 0, "seed");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, position) == 8, "position");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, inv_t) == 16, "inv_t");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, pad0) == 20, "pad0");

// tf_ds_aux_markov_race_args: the buffers and strides of tri_aux.MarkovRaceArgs; grid (n_rows, 1, 1), block 1024
typedef struct {
    uint64_t lg, tok, slot, cache, stage, keys, send;
    int64_t l_row, t_stride, c_row, s_row;
    int32_t n_rows, n_cols, id0, step;
} tf_ds_aux_markov_race_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_race_args) == 104, "tf_ds_aux_markov_race_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, lg) == 0, "lg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, tok) == 8, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, slot) == 16, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, cache) == 24, "cache");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, stage) == 32, "stage");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, keys) == 40, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, send) == 48, "send");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, l_row) == 56, "l_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, t_stride) == 64, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, c_row) == 72, "c_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, s_row) == 80, "s_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_rows) == 88, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_cols) == 92, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, id0) == 96, "id0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, step) == 100, "step");

// tf_ds_aux_markov_bias_args (aux_markov.hip, tf_ds_aux_markov_bias): DSpark Markov bias rows for missed tokens,
// replacing Triton _bias (0 spills, FP16 WMMA). Grid (ceil(n_cols / 256), segs, 1), block 256.
typedef struct {
    uint64_t tok, slot, emb, head, out;
    int64_t t_stride, o_row;
    int32_t n_rows, n_cols, seg0, rank;
} tf_ds_aux_markov_bias_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_bias_args) == 72, "tf_ds_aux_markov_bias_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, tok) == 0, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, slot) == 8, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, emb) == 16, "emb");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, head) == 24, "head");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, out) == 32, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, t_stride) == 40, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, o_row) == 48, "o_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, n_rows) == 56, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, n_cols) == 60, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, seg0) == 64, "seg0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_args, rank) == 68, "rank");

// tf_ds_aux_markov_pack_i8_args (aux_markov.hip, tf_ds_aux_markov_pack_i8): on-the-fly startup quantizer
// converting this rank's [n_cols, 256] FP16 markov_head slice to symmetric per-row INT8 (16 MiB, MALL-resident).
// Grid (ceil(n_cols / 8), 1, 1), block 256.
typedef struct {
    uint64_t head_f16, head_i8, head_scale;
    int32_t n_cols, rank;
} tf_ds_aux_markov_pack_i8_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_pack_i8_args) == 32, "tf_ds_aux_markov_pack_i8_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pack_i8_args, head_f16) == 0, "head_f16");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pack_i8_args, head_i8) == 8, "head_i8");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pack_i8_args, head_scale) == 16, "head_scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pack_i8_args, n_cols) == 24, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pack_i8_args, rank) == 28, "rank");

// tf_ds_aux_markov_bias_i8_args (aux_markov.hip, tf_ds_aux_markov_bias_i8): MALL-resident INT8 Markov bias
// rows for missed tokens using native v_dot4_i32_i8 (0 spills, 4.3 KiB LDS). Grid (ceil(n_cols / 64), 1, 1), block 256.
typedef struct {
    uint64_t tok, slot, emb, head_i8, head_scale, out;
    int64_t t_stride, o_row;
    int32_t n_rows, n_cols, seg0, rank;
} tf_ds_aux_markov_bias_i8_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_bias_i8_args) == 80, "tf_ds_aux_markov_bias_i8_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, tok) == 0, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, slot) == 8, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, emb) == 16, "emb");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, head_i8) == 24, "head_i8");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, head_scale) == 32, "head_scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, t_stride) == 48, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, o_row) == 56, "o_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, n_rows) == 64, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, n_cols) == 68, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, seg0) == 72, "seg0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_bias_i8_args, rank) == 76, "rank");

// tf_ds_aux_markov_fused_i8_args (aux_markov.hip, tf_ds_aux_markov_fused_i8): 40-CU fused INT8 Markov bias +
// greedy/sampled (Gumbel race) tiled argmax (eliminates sc.stage VRAM roundtrip and 1-CU markov_race bottleneck;
// 0-bit identical to markov_bias_i8 + markov_{score,race}). Grid (n_part, 1, 1), block 256.
typedef struct {
    uint64_t lg, tok, slot, cache, emb, head_i8, head_scale, keys, pv, pi;
    int64_t l_row, t_stride, c_row;
    int32_t n_rows, n_cols, id0, step, n_part, pad0;
} tf_ds_aux_markov_fused_i8_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_fused_i8_args) == 128, "tf_ds_aux_markov_fused_i8_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, lg) == 0, "lg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, tok) == 8, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, slot) == 16, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, cache) == 24, "cache");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, emb) == 32, "emb");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, head_i8) == 40, "head_i8");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, head_scale) == 48, "head_scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, keys) == 56, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, pv) == 64, "pv");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, pi) == 72, "pi");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, l_row) == 80, "l_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, t_stride) == 88, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, c_row) == 96, "c_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, n_rows) == 104, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, n_cols) == 108, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, id0) == 112, "id0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, step) == 116, "step");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, n_part) == 120, "n_part");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_fused_i8_args, pad0) == 124, "pad0");

/* OPT-F7: native HIP Markov greedy scoring (replaces Triton _score). Grid (s_tiles, segs, 1), block 256. */
typedef struct {
    uint64_t lg, tok, slot, cache, stage, pv, pi;
    int64_t l_seg, l_row, t_stride, c_row, s_row;
    int32_t n_rows, n_cols, seg0, n_part;
} tf_ds_aux_markov_score_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_score_args) == 112, "tf_ds_aux_markov_score_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, lg) == 0, "lg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, tok) == 8, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, slot) == 16, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, cache) == 24, "cache");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, stage) == 32, "stage");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, pv) == 40, "pv");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, pi) == 48, "pi");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, l_seg) == 56, "l_seg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, l_row) == 64, "l_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, t_stride) == 72, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, c_row) == 80, "c_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, s_row) == 88, "s_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, n_rows) == 96, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, n_cols) == 100, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, seg0) == 104, "seg0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_score_args, n_part) == 108, "n_part");

/* OPT-F7: native HIP Markov step finish (replaces Triton _finish). Grid (n_rows, 1, 1), block 128. */
typedef struct {
    uint64_t pv, pi, out, send_buf;
    int64_t o_stride;
    int32_t n_rows, n_part, do_send, pad0;
} tf_ds_aux_markov_finish_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_finish_args) == 56, "tf_ds_aux_markov_finish_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, pv) == 0, "pv");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, pi) == 8, "pi");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, send_buf) == 24, "send_buf");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, o_stride) == 32, "o_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, n_rows) == 40, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, n_part) == 44, "n_part");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, do_send) == 48, "do_send");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_finish_args, pad0) == 52, "pad0");

/* OPT-F7: native HIP Markov multi-rank pick (replaces Triton _pick). Grid (ceil(n_rows/32), 1, 1), block 32. */
typedef struct {
    uint64_t g, out;
    int64_t o_stride;
    int32_t n_rows, world;
} tf_ds_aux_markov_pick_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_pick_args) == 32, "tf_ds_aux_markov_pick_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pick_args, g) == 0, "g");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pick_args, out) == 8, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pick_args, o_stride) == 16, "o_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pick_args, n_rows) == 24, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_pick_args, world) == 28, "world");

/* FITQ 2.0 Mixed-Code routed MoE per-expert descriptor (fitq2_moe.hip, 40 B).
 * Canonical code IDs: 1=fq0p75, 2=fq1, 3=fq1p25, 4=fq1p5, 5=fq1p75, 6=fq2, 7=fq2p5, 8=fq3, 9=fq3p5, 10=fq4. */
typedef struct {
    uint64_t gu_word_off;
    uint64_t dn_word_off;
    float gu_unit;
    float dn_unit;
    float gu_centre;
    float dn_centre;
    uint32_t gu_code;
    uint32_t dn_code;
} tf_ds_fq2_expert_desc;
TF_DS_ASSERT(sizeof(tf_ds_fq2_expert_desc) == 40, "tf_ds_fq2_expert_desc size");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, gu_word_off) == 0, "gu_word_off");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, dn_word_off) == 8, "dn_word_off");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, gu_unit) == 16, "gu_unit");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, dn_unit) == 20, "dn_unit");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, gu_centre) == 24, "gu_centre");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, dn_centre) == 28, "dn_centre");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, gu_code) == 32, "gu_code");
TF_DS_ASSERT(offsetof(tf_ds_fq2_expert_desc, dn_code) == 36, "dn_code");

/* FITQ 2.0 Mixed-Code Block-128 A8 + FP32 s_row routed MoE args (fitq2_moe.hip, 240 B). */
typedef struct {
    uint64_t gu_streams;
    uint64_t gu_s_row;
    uint64_t gu_out_signs;
    uint64_t gu_sign_in;
    uint64_t down_streams;
    uint64_t down_s_row;
    uint64_t down_out_signs;
    uint64_t down_sign_in;
    uint64_t desc;
    uint64_t x;
    uint64_t pick;
    uint64_t wts;
    uint64_t out;
    uint64_t act_i8;
    uint64_t act_scale;
    uint64_t act_sum;
    uint64_t mid;
    uint64_t down_out;
    uint64_t rows_token;
    uint64_t rows_expert;
    uint64_t slot_to_pos;
    uint64_t groups;
    uint64_t bounds;
    uint64_t counters;
    uint32_t rows;
    uint32_t top_k;
    uint32_t pick_stride;
    uint32_t expert_lo;
    uint32_t e_local;
    uint32_t d;
    uint32_t inter;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t max_group;
    float swiglu_limit;
    uint32_t pad0;
} tf_ds_fitq2_moe_args;
TF_DS_ASSERT(sizeof(tf_ds_fitq2_moe_args) == 240, "tf_ds_fitq2_moe_args size");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, desc) == 64, "desc");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, x) == 72, "x");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, counters) == 184, "counters");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, rows) == 192, "rows");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, swiglu_limit) == 232, "swiglu_limit");
TF_DS_ASSERT(offsetof(tf_ds_fitq2_moe_args, pad0) == 236, "pad0");

/* Long-context 2-stage IU4 coarse-to-fine indexer args (aux_index.hip).
 * Used by aux.index_pack_k_i4, aux.index_pack_q_i4, aux.index_s1_iu4, and aux.index_s2_finish. */
typedef struct {
    uint64_t q, k, ks, w, vis, out, aux0, aux1;
    int32_t rows, n_in, n_p, nt_p, n_blks, pool_b;
} tf_ds_aux_index_approx_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_approx_args) == 88, "tf_ds_aux_index_approx_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, aux0) == 48, "aux0");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, aux1) == 56, "aux1");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, rows) == 64, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, n_in) == 68, "n_in");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, n_p) == 72, "n_p");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, nt_p) == 76, "nt_p");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, n_blks) == 80, "n_blks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_approx_args, pool_b) == 84, "pool_b");

#endif
