//! FITQ 2.0 mixed-code Block-128 A8 + Q4_0 DSpark routed MoE launcher for AMD gfx1151 (`fitq2_moe.hip` / `fp8.hip`).
//! Zero host synchronization on both decode and prefill (WMMA_I8), fully HIP-graph capturable,
//! and handles tokens with 0 local experts on this rank cleanly.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const dense = @import("dense.zig");

/// Threshold above which prompt chunks switch from decode group kernels to WMMA prefill tiles.
pub const prefill_min_rows: usize = 64;

/// TF_DS_MOE_PREFILL_BF16=1: store prefill routed-expert `down_out` in BF16 (accumulated in FP32 by combine_bf16).
/// Saves 125.8 MiB scratch VRAM per rank at cap=2048 and cuts combine DRAM traffic by 50%.
/// Decode (< prefill_min_rows) and `mid` stay FP32 0-bit identical.
pub var prefill_down_bf16: bool = false;

/// Matches `tf_ds_fq2_expert_desc` in `zig/kernels/hip/dsv41/abi.h` byte for byte (40 B).
pub const ExpertDesc = extern struct {
    gu_word_off: u64,
    dn_word_off: u64,
    gu_unit: f32,
    dn_unit: f32,
    gu_centre: f32,
    dn_centre: f32,
    gu_code: u32,
    dn_code: u32,
};

/// Matches `tf_ds_fitq2_moe_args` in `zig/kernels/hip/dsv41/abi.h` byte for byte (240 B).
pub const Fq2Args = extern struct {
    gu_streams: u64,
    gu_s_row: u64,
    gu_out_signs: u64,
    gu_sign_in: u64,
    down_streams: u64,
    down_s_row: u64,
    down_out_signs: u64,
    down_sign_in: u64,
    desc: u64,
    x: u64,
    pick: u64,
    wts: u64,
    out: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    mid: u64,
    down_out: u64,
    rows_token: u64,
    rows_expert: u64,
    slot_to_pos: u64,
    groups: u64,
    bounds: u64,
    counters: u64,
    rows: u32,
    top_k: u32,
    pick_stride: u32,
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
    ldx: u32,
    ldo: u32,
    max_group: u32,
    swiglu_limit: f32,
    pad0: u32 = 0,
};

/// FITQ 2.0 mixed-code Block-128 A8 + FP32 s_row routed MoE kernels (`fitq2_moe.hip`).
/// `gateup_{dec,pre}` fuse Block-128 mid rotation + A8 quantization directly into `sc.mid`.
pub const Kernels = struct {
    rot_in: gpu.Function,
    rot_in_route: ?gpu.Function = null,
    dec_route: gpu.Function,
    pre_route: gpu.Function,
    gateup_dec: gpu.Function,
    down_dec: gpu.Function,
    gateup_pre: gpu.Function,
    gateup_pre128: ?gpu.Function = null,
    down_pre: gpu.Function,
    down_pre_bf16: ?gpu.Function = null,
    down_pre128: ?gpu.Function = null,
    down_pre128_bf16: ?gpu.Function = null,
    combine: gpu.Function,
    combine_add: ?gpu.Function = null,
    combine_bf16: ?gpu.Function = null,
};

/// Scratch buffers for up to `cap` rows (shared across decode rounds and prompt chunks).
pub const Scratch = struct {
    cap: usize,
    top_k: usize,
    e_local: usize,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    mid: u64,
    down_out: u64,
    rows_token: u64,
    rows_expert: u64,
    slot_to_pos: u64,
    groups: u64,
    bounds: u64,
    counters: u64,

    /// FITQ 2.0 Block-128 scratch sizes with fused A8 `mid` (packed i8 + scale + sum) and optional BF16 prefill `down_out`.
    pub fn sizesForMode(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize, down_bf16: bool) [11]usize {
        const max_slots = cap * top_k;
        const dec_slots = @min(cap, prefill_min_rows) * top_k;
        const down_bytes: usize = if (down_bf16) @max(max_slots * d * 2, dec_slots * d * 4) else max_slots * d * 4;
        const scale_elems: usize = cap * (d / 128);
        const mid_i8 = std.mem.alignForward(usize, max_slots * inter, 256);
        const mid_sc = std.mem.alignForward(usize, max_slots * (inter / 128) * 4, 256);
        return .{
            cap * d, // act_i8 (input only; mid A8 lives in `mid`)
            scale_elems * 4, // act_scale
            scale_elems * 4, // act_sum
            mid_i8 + 2 * mid_sc, // mid (packed mid_act_i8 + mid_act_scale + mid_act_sum)
            down_bytes, // down_out
            max_slots * 4, // rows_token
            max_slots * 4, // rows_expert
            max_slots * 4, // slot_to_pos
            @max(max_slots, e_local + (max_slots + 63) / 64) * 8, // groups (uint2 in decode, int32 tiles in prefill)
            (e_local + 1) * 4, // bounds
            16, // counters
        };
    }

    /// Compact scratch sizes for native Q4_0 grouped MoE (no A8 rotation buffers; BF16 mid).
    pub fn q4Sizes(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize) [11]usize {
        const max_slots = cap * top_k;
        return .{
            0, // act_i8 (unused)
            0, // act_scale (unused)
            0, // act_sum (unused)
            max_slots * inter * 2, // mid (bf16 [max_slots, inter])
            max_slots * d * 4, // down_out (fp32 [max_slots, d])
            max_slots * 4, // rows_token
            max_slots * 4, // rows_expert
            max_slots * 4, // slot_to_pos
            @max(max_slots, e_local + (max_slots + 63) / 64) * 8, // groups
            0, // bounds (unused)
            16, // counters
        };
    }
};

fn launchOne(f: gpu.Function, s: gpu.Stream, gx: u32, gy: u32, bx: u32, args: Fq2Args) !void {
    var a: gpu.Args = .{};
    a.add(args);
    try gpu.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = bx } }, s, &a);
}

fn makeFq2Args(ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, max_group: u32, limit: f32) Fq2Args {
    return .{
        .gu_streams = ex.gu_streams,
        .gu_s_row = ex.gu_s_row,
        .gu_out_signs = ex.gu_out_signs,
        .gu_sign_in = ex.gu_sign_in,
        .down_streams = ex.down_streams,
        .down_s_row = ex.down_s_row,
        .down_out_signs = ex.down_out_signs,
        .down_sign_in = ex.down_sign_in,
        .desc = ex.desc,
        .x = x,
        .pick = pick,
        .wts = wts,
        .out = out,
        .act_i8 = sc.act_i8,
        .act_scale = sc.act_scale,
        .act_sum = sc.act_sum,
        .mid = sc.mid,
        .down_out = sc.down_out,
        .rows_token = sc.rows_token,
        .rows_expert = sc.rows_expert,
        .slot_to_pos = sc.slot_to_pos,
        .groups = sc.groups,
        .bounds = sc.bounds,
        .counters = sc.counters,
        .rows = @intCast(rows),
        .top_k = @intCast(top_k),
        .pick_stride = @intCast(pick_stride),
        .expert_lo = ex.expert_lo,
        .e_local = ex.e_local,
        .d = ex.d,
        .inter = ex.inter,
        .ldx = @intCast(ldx),
        .ldo = @intCast(ldo),
        .max_group = max_group,
        .swiglu_limit = limit,
    };
}

/// FITQ 2.0 mixed-code Block-128 routed MoE decode prep (1 launch: WHT128 A8 into `sc.act_*` + decode routing).
pub fn decodeFq2Prep(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    if (k.rot_in_route) |f| {
        try launchOne(f, s, @intCast(rows + 1), 1, 512, args);
    } else {
        try launchOne(k.rot_in, s, @intCast(rows), 1, 256, args);
        try launchOne(k.dec_route, s, 1, 1, 512, args);
    }
}

/// Runs FITQ 2.0 routed MoE decode compute + combine after `decodeFq2Prep`; `accumulate=true` adds onto `out`.
pub fn decodeFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    const slots: u32 = @intCast(rows * top_k);
    const comb = if (accumulate) (k.combine_add orelse return error.MissingKernel) else k.combine;
    try launchOne(k.gateup_dec, s, ex.inter / 128, slots, 512, args);
    try launchOne(k.down_dec, s, ex.d / 128, slots, 384, args);
    try launchOne(comb, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE decode path (1..63 rows, zero host sync, HIP-graph capturable).
pub fn decode(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try decodeFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try decodeFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit, false);
}

/// FITQ 2.0 mixed-code Block-128 prefill input rotation into `sc.act_*` (shareable with shared_experts when gu_sign_in matches).
pub fn promptFq2Prep(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    try launchOne(k.rot_in, s, @intCast(rows), 1, 256, args);
}

/// FITQ 2.0 mixed-code Block-128 prefill route + fused WMMA(BM=64/128, 1.0 WMMA/LDS) gate_up+rot_mid + WMMA down + combine.
pub fn promptFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const use_dn_bf16 = prefill_down_bf16 and k.down_pre_bf16 != null and k.combine_bf16 != null;
    const dn128 = if (use_dn_bf16) k.down_pre128_bf16 else k.down_pre128;
    // Use BM=128 tiles when average tokens/expert >= 48 (rows >= 3072 at TP=2 e_local=384, top_k=6) to halve weight DRAM reads.
    const use_bm128 = rows * top_k >= ex.e_local * 48 and k.gateup_pre128 != null and dn128 != null;
    const tile_m: u32 = if (use_bm128) 128 else 64;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, tile_m, limit);
    const slots: u32 = @intCast(rows * top_k);
    const max_tiles: u32 = @min(slots, ex.e_local + (slots + tile_m - 1) / tile_m);
    try launchOne(k.pre_route, s, 1, 1, 512, args);
    if (use_bm128) {
        try launchOne(k.gateup_pre128.?, s, ex.inter / 128, max_tiles, 512, args);
        try launchOne(dn128.?, s, ex.d / 128, max_tiles, 512, args);
    } else {
        try launchOne(k.gateup_pre, s, ex.inter / 128, max_tiles, 256, args);
        try launchOne(if (use_dn_bf16) k.down_pre_bf16.? else k.down_pre, s, ex.d / 128, max_tiles, 256, args);
    }
    try launchOne(if (use_dn_bf16) k.combine_bf16.? else k.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE prefill path (WMMA_I8, 64..cap rows, zero host sync).
pub fn prompt(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try promptFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try promptFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
}

/// Native Q4_0 grouped MoE decode path (DSpark; graph-capturable, zero host sync, row-invariant).
pub fn decodeQ4(
    dk: *const dense.Kernels,
    fk: *const Kernels,
    s: gpu.Stream,
    ex: weights.Q4Experts,
    sc: Scratch,
    x: u64,
    ldx: usize,
    pick: u64,
    wts: u64,
    pick_stride: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    top_k: usize,
    limit: f32,
) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d % 128 != 0 or ex.inter % 128 != 0 or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const gu_fn = dk.fp8_moe_q4_gateup orelse return error.MissingKernel;
    const dn_fn = dk.fp8_moe_q4_down orelse return error.MissingKernel;
    const args: Fq2Args = .{
        .gu_streams = ex.gu_data,
        .gu_s_row = ex.gu_scales,
        .gu_out_signs = 0,
        .gu_sign_in = 0,
        .down_streams = ex.down_data,
        .down_s_row = ex.down_scales,
        .down_out_signs = 0,
        .down_sign_in = 0,
        .desc = 0,
        .x = x,
        .pick = pick,
        .wts = wts,
        .out = out,
        .act_i8 = 0,
        .act_scale = 0,
        .act_sum = 0,
        .mid = sc.mid,
        .down_out = sc.down_out,
        .rows_token = sc.rows_token,
        .rows_expert = sc.rows_expert,
        .slot_to_pos = sc.slot_to_pos,
        .groups = sc.groups,
        .bounds = 0,
        .counters = sc.counters,
        .rows = @intCast(rows),
        .top_k = @intCast(top_k),
        .pick_stride = @intCast(pick_stride),
        .expert_lo = ex.expert_lo,
        .e_local = ex.e_local,
        .d = ex.d,
        .inter = ex.inter,
        .ldx = @intCast(ldx),
        .ldo = @intCast(ldo),
        .max_group = 16,
        .swiglu_limit = limit,
    };
    const slots: u32 = @intCast(rows * top_k);
    try launchOne(fk.dec_route, s, 1, 1, 512, args);
    try launchOne(gu_fn, s, (ex.inter + 15) / 16, slots, 256, args);
    try launchOne(dn_fn, s, (ex.d + 15) / 16, slots, 128, args);
    try launchOne(fk.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

test "FITQ 2.0 Block-128 MoE scratch sizes pack mid A8 and separate input blocks" {
    const s2 = Scratch.sizesForMode(2048, 6, 5120, 1152, 384, false);
    try std.testing.expectEqual(@as(usize, 2048 * 5120), s2[0]);
    try std.testing.expectEqual(@as(usize, 2048 * 40 * 4), s2[1]);
    try std.testing.expectEqual(s2[1], s2[2]);
    const mid_i8 = std.mem.alignForward(usize, 2048 * 6 * 1152, 256);
    const mid_sc = std.mem.alignForward(usize, 2048 * 6 * 9 * 4, 256);
    try std.testing.expectEqual(mid_i8 + 2 * mid_sc, s2[3]);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(ExpertDesc));
    try std.testing.expectEqual(@as(usize, 240), @sizeOf(Fq2Args));
}
