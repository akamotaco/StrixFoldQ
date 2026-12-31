//! FITQ 2.0 mixed-code Block-128 A8 routed MoE launcher for AMD gfx1151 (`fitq2_moe.hip`).
//! Zero host synchronization on both decode and prefill (WMMA_I8), fully HIP-graph capturable,
//! and handles tokens with 0 local experts on this rank cleanly.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const tri_aux = @import("tri_aux.zig");

/// Threshold above which prompt chunks switch from decode group kernels to WMMA prefill tiles.
pub const prefill_min_rows: usize = 64;

/// Row threshold at or above which prefill routed MoE enables hybrid BM=64/BM=128 tile routing
/// (`cnt > 64` -> `gateup_pre128` + `down_pre128[_bf16]`, remainder `1..64` -> `gateup_pre` + `down_pre[_bf16]`, 0-bit exact).
/// Override via `TF_DS_MOE_PREFILL_BM128_MIN` (set > chunk cap to force pure BM=64).
pub var prefill_bm128_min_rows: usize = 1536;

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
    route_dec_fused: ?gpu.Function = null,
    pre_route: gpu.Function,
    gateup_dec: gpu.Function,
    gateup_dec_fq2: ?gpu.Function = null,
    down_dec: gpu.Function,
    down_dec_fq2: ?gpu.Function = null,
    gateup_pre: gpu.Function,
    gateup_pre128: ?gpu.Function = null,
    down_pre: gpu.Function,
    down_pre_bf16: ?gpu.Function = null,
    down_pre128: ?gpu.Function = null,
    down_pre128_bf16: ?gpu.Function = null,
    combine: gpu.Function,
    combine_add: ?gpu.Function = null,
    combine_bf16: ?gpu.Function = null,
    combine_out_f16: ?gpu.Function = null,
    combine_add_out_f16: ?gpu.Function = null,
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
};

fn launchOne(f: gpu.Function, s: gpu.Stream, gx: u32, gy: u32, bx: u32, args: Fq2Args) !void {
    const cfg: gpu.Config = .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = bx } };
    if (gpu.launch.before == null) {
        var buf = args;
        try gpu.launch.launchBuffer(f, cfg, s, @ptrCast(&buf), @sizeOf(Fq2Args));
        return;
    }
    var a: gpu.Args = .{};
    a.add(args);
    try gpu.launch.launch(f, cfg, s, &a);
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

fn validateFq2Shape(ex: weights.FitqExperts, sc: Scratch, rows: usize, top_k: usize, ldo: usize) !void {
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) {
        return error.UnsupportedShape;
    }
}

/// FITQ 2.0 mixed-code Block-128 routed MoE decode prep (1 launch: WHT128 A8 into `sc.act_*` + decode routing).
pub fn decodeFq2Prep(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    if (k.rot_in_route) |f| {
        try launchOne(f, s, @intCast(rows + 1), 1, 512, args);
    } else {
        try launchOne(k.rot_in, s, @intCast(rows), 1, 256, args);
        try launchOne(k.dec_route, s, 1, 1, 512, args);
    }
}

/// Phase 2B: decode routing only (1 WG) when `sc.act_*` was already populated by `aux.hc_finish_dec_rot_q1` (0-bit exact).
pub fn decodeFq2RouteOnly(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    try launchOne(k.dec_route, s, 1, 1, 512, args);
}

/// Wave 6B: whether `aux.route` + `fitq2.moe.dec_route` can fuse into a single launch (`fitq2.moe.route_dec_fused`).
pub fn canFuseRouteDec(k: *const Kernels, ne: usize, top_k: usize, slots: usize, e_local: usize, rows: usize) bool {
    return k.route_dec_fused != null and rows > 0 and rows < prefill_min_rows and
        ne <= 512 and top_k <= 6 and slots <= 32 and e_local <= 512;
}

/// Wave 6B: single-launch fused `aux.route` + `fitq2.moe.dec_route` (0-bit exact; uses persistent zero-init `sc.counters[2]`).
pub fn routeDecFused(k: *const Kernels, s: gpu.Stream, rt: tri_aux.RouteArgs, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, out: u64, ldo: usize, limit: f32) !void {
    if (rt.rows <= 0) return;
    const rows: usize = @intCast(rt.rows);
    const top_k: usize = @intCast(rt.topk);
    const slots: usize = @intCast(rt.slots);
    if (rt.ne > 512 or rt.topk > 6 or rt.slots > 32) return error.UnsupportedShape;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const f = k.route_dec_fused orelse return error.MissingKernel;
    const moe = makeFq2Args(ex, sc, x, ldx, rt.pick, rt.wts, slots, out, ldo, rows, top_k, 8, limit);
    const cfg: gpu.Config = .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } };
    if (gpu.launch.before == null) {
        const Packed = extern struct { rt: tri_aux.RouteArgs, moe: Fq2Args };
        var buf: Packed = .{ .rt = rt, .moe = moe };
        try gpu.launch.launchBuffer(f, cfg, s, @ptrCast(&buf), @sizeOf(Packed));
        return;
    }
    var a: gpu.Args = .{};
    a.add(rt);
    a.add(moe);
    try gpu.launch.launch(f, cfg, s, &a);
}

fn decodeFq2RunPreppedOut(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x_or_shared: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool, out_f16: bool) !void {
    if (rows == 0) return;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const args = makeFq2Args(ex, sc, x_or_shared, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    const slots: u32 = @intCast(rows * top_k);
    const comb = if (out_f16)
        (if (accumulate) (k.combine_add_out_f16 orelse return error.MissingKernel) else (k.combine_out_f16 orelse return error.MissingKernel))
    else
        (if (accumulate) (k.combine_add orelse return error.MissingKernel) else k.combine);
    const gu_fn = if (ex.all_fq2) (k.gateup_dec_fq2 orelse k.gateup_dec) else k.gateup_dec;
    const dn_fn = if (ex.all_fq2) (k.down_dec_fq2 orelse k.down_dec) else k.down_dec;
    try launchOne(gu_fn, s, ex.inter / 128, slots, 512, args);
    try launchOne(dn_fn, s, ex.d / 128, slots, 384, args);
    try launchOne(comb, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// Runs FITQ 2.0 routed MoE decode compute + combine after `decodeFq2Prep`; `accumulate=true` adds onto `out`.
pub fn decodeFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool) !void {
    return decodeFq2RunPreppedOut(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit, accumulate, false);
}

/// Phase 3A: same as `decodeFq2RunPrepped`, writing FP16 directly into `out_f16` (for 2-byte FP16 RDMA AllGather).
/// When `accumulate=true`, reads FP32 shared-expert output from `shared_f32` (via `args.x`), sums in FP32, and rounds to FP16.
pub fn decodeFq2RunPreppedF16(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, shared_f32: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out_f16: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool) !void {
    return decodeFq2RunPreppedOut(k, s, ex, sc, shared_f32, ldx, pick, wts, pick_stride, out_f16, ldo, rows, top_k, limit, accumulate, true);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE decode path (1..63 rows, zero host sync, HIP-graph capturable).
pub fn decode(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try decodeFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try decodeFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit, false);
}

/// FITQ 2.0 mixed-code Block-128 prefill input rotation into `sc.act_*` (shareable with shared_experts when gu_sign_in matches).
pub fn promptFq2Prep(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    try launchOne(k.rot_in, s, @intCast(rows), 1, 256, args);
}

/// FITQ 2.0 mixed-code Block-128 prefill route + fused WMMA(BM=64 or hybrid BM=64/128) gate_up+rot_mid + WMMA down + combine.
pub fn promptFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    try validateFq2Shape(ex, sc, rows, top_k, ldo);
    const use_dn_bf16 = prefill_down_bf16 and k.down_pre_bf16 != null and k.combine_bf16 != null;
    const dn128_opt = if (use_dn_bf16) k.down_pre128_bf16 else k.down_pre128;
    const dn64 = if (use_dn_bf16) k.down_pre_bf16.? else k.down_pre;
    const slots: u32 = @intCast(rows * top_k);
    const use_hybrid = rows >= prefill_bm128_min_rows and slots >= 65 and k.gateup_pre128 != null and dn128_opt != null;
    if (use_hybrid) {
        const args64 = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 192, limit);
        var args128 = args64;
        args128.groups = sc.groups + @as(u64, ex.e_local) * 4;
        args128.counters = sc.counters + 12; // counters[3] = n_tiles128
        const max_tiles64: u32 = @min(slots, ex.e_local);
        const max_tiles128: u32 = slots / 65;
        try launchOne(k.pre_route, s, 1, 1, 512, args64);
        try launchOne(k.gateup_pre128.?, s, ex.inter / 128, max_tiles128, 512, args128);
        try launchOne(k.gateup_pre, s, ex.inter / 128, max_tiles64, 512, args64);
        try launchOne(dn128_opt.?, s, ex.d / 128, max_tiles128, 512, args128);
        try launchOne(dn64, s, ex.d / 128, max_tiles64, 256, args64);
        try launchOne(if (use_dn_bf16) k.combine_bf16.? else k.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args64);
        return;
    }
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    const max_tiles: u32 = @min(slots, ex.e_local + (slots + 63) / 64);
    try launchOne(k.pre_route, s, 1, 1, 512, args);
    try launchOne(k.gateup_pre, s, ex.inter / 128, max_tiles, 512, args);
    try launchOne(dn64, s, ex.d / 128, max_tiles, 256, args);
    try launchOne(if (use_dn_bf16) k.combine_bf16.? else k.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE prefill path (WMMA_I8, 64..cap rows, zero host sync).
pub fn prompt(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try promptFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try promptFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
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
