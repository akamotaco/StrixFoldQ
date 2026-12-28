//! FITQ t3 (3.0 bpw) EP=2 routed MoE launcher for AMD gfx1151 (fitq_moe.hip).
//! Zero host synchronization on both decode (WaveSplit / KSplit4) and prefill (WMMA_I8),
//! fully HIP-graph capturable, and handles tokens with 0 local experts on this rank cleanly.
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
/// Enable 128-row MoE prefill tiling on large chunks (`rows * top_k >= e_local * 96`) when gateup_pre128 & down_pre128_bf16 are bound.
pub var prefill_tile_128: bool = true;

/// Matches `tf_ds_fitq_moe_args` in `zig/kernels/hip/dsv41/abi.h` byte for byte (240 B).
pub const Args = extern struct {
    gu_streams: u64,
    gu_s_row: u64,
    gu_out_signs: u64,
    gu_sign_in: u64,
    down_streams: u64,
    down_s_row: u64,
    down_out_signs: u64,
    down_sign_in: u64,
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
    unit_gu: f32,
    unit_down: f32,
    c_shift: f32,
    swiglu_limit: f32,
};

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

pub const Kernels = struct {
    rot_quant_in: gpu.Function,
    rot_quant_in_dual: ?gpu.Function = null,
    rot_quant_in_dual_row: ?gpu.Function = null,
    rot_quant_in_route: ?gpu.Function = null,
    rot_quant_in_route_dual: ?gpu.Function = null,
    rot_quant_mid: gpu.Function,
    decode_route: gpu.Function,
    prefill_route: gpu.Function,
    gateup_dec_ks4: gpu.Function,
    down_dec: gpu.Function,
    gateup_pre: gpu.Function,
    gateup_pre128: ?gpu.Function = null,
    down_pre: gpu.Function,
    down_pre_bf16: ?gpu.Function = null,
    down_pre128_bf16: ?gpu.Function = null,
    combine: gpu.Function,
    combine_add: ?gpu.Function = null,
    combine_bf16: ?gpu.Function = null,
    // FITQ 2.0 Mixed-Code Block-128 A8 + FP32 s_row routed MoE kernels (fitq2_moe.hip)
    fq2_rot_in: ?gpu.Function = null,
    fq2_rot_in_route: ?gpu.Function = null,
    fq2_rot_mid: ?gpu.Function = null,
    fq2_dec_route: ?gpu.Function = null,
    fq2_pre_route: ?gpu.Function = null,
    fq2_gateup_dec: ?gpu.Function = null,
    fq2_down_dec: ?gpu.Function = null,
    fq2_gateup_pre: ?gpu.Function = null,
    fq2_down_pre: ?gpu.Function = null,
    fq2_down_pre_bf16: ?gpu.Function = null,
    fq2_combine: ?gpu.Function = null,
    fq2_combine_add: ?gpu.Function = null,
    fq2_combine_bf16: ?gpu.Function = null,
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

    pub fn sizes(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize) [11]usize {
        return sizesFor(cap, top_k, d, inter, e_local, false);
    }

    /// Scratch sizes with optional BF16 prefill `down_out` (preserves >= prefill_min_rows FP32 headroom for decode).
    pub fn sizesFor(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize, down_bf16: bool) [11]usize {
        return sizesForMode(cap, top_k, d, inter, e_local, down_bf16, false);
    }

    /// Scratch sizes with optional BF16 prefill `down_out` and FITQ 2.0 Block-128 `act_scale`/`act_sum` headroom.
    pub fn sizesForMode(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize, down_bf16: bool, fq2_b128: bool) [11]usize {
        const max_slots = cap * top_k;
        const dec_slots = @min(cap, prefill_min_rows) * top_k;
        const down_bytes: usize = if (down_bf16) @max(max_slots * d * 2, dec_slots * d * 4) else max_slots * d * 4;
        const scale_elems: usize = if (fq2_b128) @max(cap * (d / 128), max_slots * (inter / 128)) else max_slots;
        return .{
            @max(cap * d, max_slots * inter), // act_i8
            scale_elems * 4, // act_scale
            scale_elems * 4, // act_sum
            max_slots * inter * 4, // mid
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

fn launchOne(f: gpu.Function, s: gpu.Stream, gx: u32, gy: u32, bx: u32, args: Args) !void {
    var a: gpu.Args = .{};
    a.add(args);
    try gpu.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = bx } }, s, &a);
}

fn makeArgs(ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, max_group: u32, limit: f32) Args {
    return .{
        .gu_streams = ex.gu_streams,
        .gu_s_row = ex.gu_s_row,
        .gu_out_signs = ex.gu_out_signs,
        .gu_sign_in = ex.gu_sign_in,
        .down_streams = ex.down_streams,
        .down_s_row = ex.down_s_row,
        .down_out_signs = ex.down_out_signs,
        .down_sign_in = ex.down_sign_in,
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
        .unit_gu = ex.unit_gu,
        .unit_down = ex.unit_down,
        .c_shift = ex.c_shift,
        .swiglu_limit = limit,
    };
}

fn launchFq2One(f: gpu.Function, s: gpu.Stream, gx: u32, gy: u32, bx: u32, args: Fq2Args) !void {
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
    if (k.fq2_rot_in_route) |f| {
        try launchFq2One(f, s, @intCast(rows + 1), 1, 512, args);
    } else {
        try launchFq2One(k.fq2_rot_in orelse return error.MissingKernel, s, @intCast(rows), 1, 256, args);
        try launchFq2One(k.fq2_dec_route orelse return error.MissingKernel, s, 1, 1, 512, args);
    }
}

/// Runs FITQ 2.0 routed MoE decode compute + combine after `decodeFq2Prep`; `accumulate=true` adds onto `out`.
pub fn decodeFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    const slots: u32 = @intCast(rows * top_k);
    const comb = if (accumulate) (k.fq2_combine_add orelse return error.MissingKernel) else (k.fq2_combine orelse return error.MissingKernel);
    try launchFq2One(k.fq2_gateup_dec orelse return error.MissingKernel, s, ex.inter / 128, slots, 512, args);
    try launchFq2One(k.fq2_rot_mid orelse return error.MissingKernel, s, slots, 1, 288, args);
    try launchFq2One(k.fq2_down_dec orelse return error.MissingKernel, s, ex.d / 128, slots, 384, args);
    try launchFq2One(comb, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE decode path (1..63 rows, zero host sync, HIP-graph capturable).
pub fn decodeFq2(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try decodeFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try decodeFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit, false);
}

/// FITQ 2.0 mixed-code Block-128 prefill input rotation into `sc.act_*` (shareable with shared_experts when gu_sign_in matches).
pub fn promptFq2Prep(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    try launchFq2One(k.fq2_rot_in orelse return error.MissingKernel, s, @intCast(rows), 1, 256, args);
}

/// FITQ 2.0 mixed-code Block-128 prefill route + WMMA gate_up + rot_mid + WMMA down + combine (after `promptFq2Prep`).
pub fn promptFq2RunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc == 0 or rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const use_dn_bf16 = prefill_down_bf16 and k.fq2_down_pre_bf16 != null and k.fq2_combine_bf16 != null;
    const args = makeFq2Args(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    const slots: u32 = @intCast(rows * top_k);
    const max_tiles: u32 = @min(slots, ex.e_local + (slots + 63) / 64);
    try launchFq2One(k.fq2_pre_route orelse return error.MissingKernel, s, 1, 1, 512, args);
    try launchFq2One(k.fq2_gateup_pre orelse return error.MissingKernel, s, ex.inter / 128, max_tiles, 512, args);
    try launchFq2One(k.fq2_rot_mid orelse return error.MissingKernel, s, slots, 1, 288, args);
    try launchFq2One(if (use_dn_bf16) k.fq2_down_pre_bf16.? else (k.fq2_down_pre orelse return error.MissingKernel), s, ex.d / 128, max_tiles, 512, args);
    try launchFq2One(if (use_dn_bf16) k.fq2_combine_bf16.? else (k.fq2_combine orelse return error.MissingKernel), s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ 2.0 mixed-code Block-128 routed MoE prefill path (WMMA_I8, 64..cap rows, zero host sync).
pub fn promptFq2(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    try promptFq2Prep(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    try promptFq2RunPrepped(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
}

/// FITQ routed MoE decode path (1..63 rows; supports FITQ 1.0 t3 and FITQ 2.0 mixed-code, graph-capturable, zero host sync).
pub fn decode(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (ex.desc != 0) return decodeFq2(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    const slots: u32 = @intCast(rows * top_k);
    if (k.rot_quant_in_route) |f| {
        try launchOne(f, s, @intCast(rows + 1), 1, 640, args);
    } else {
        try launchOne(k.rot_quant_in, s, @intCast(rows), 1, 640, args);
        try launchOne(k.decode_route, s, 1, 1, 512, args);
    }
    try launchOne(k.gateup_dec_ks4, s, ex.inter / 128, slots, 512, args);
    try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
    try launchOne(k.down_dec, s, ex.d / 128, slots, 512, args);
    try launchOne(k.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

/// Fused decode prep emitting BOTH MoE rot_in=1024 A8 + decode routing AND FITQ 2.0 shared_experts Block-128 A8.
pub fn decodePrepDual(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, sh_b128: SharedB128Out) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const f_dual = k.rot_quant_in_route_dual orelse return error.MissingKernel;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    var da: gpu.Args = .{};
    da.add(args);
    da.add(sh_b128.sign_in);
    da.add(sh_b128.act_i8);
    da.add(sh_b128.act_scale);
    da.add(sh_b128.act_sum);
    try gpu.launch.launch(f_dual, .{ .grid = .{ .x = @intCast(rows + 1) }, .block = .{ .x = 640 } }, s, &da);
}

/// Runs routed MoE decode compute + combine after `decodePrepDual`; `accumulate=true` adds into `out` (0-bit commutative).
pub fn decodeRunPrepped(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, accumulate: bool) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 8, limit);
    const slots: u32 = @intCast(rows * top_k);
    const comb = if (accumulate) (k.combine_add orelse return error.MissingKernel) else k.combine;
    try launchOne(k.gateup_dec_ks4, s, ex.inter / 128, slots, 512, args);
    try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
    try launchOne(k.down_dec, s, ex.d / 128, slots, 512, args);
    try launchOne(comb, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

pub const SharedB128Out = struct {
    sign_in: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    per_row: bool = false,
};

/// FITQ routed MoE prefill path (WMMA_I8, 64..cap rows; supports EP=2 and TP=2, zero host sync).
pub fn prompt(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    return promptWithSharedB128(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit, null);
}

/// Same as `prompt`, optionally emitting FITQ 2.0 shared_experts Block-128 A8 in the same `rot_quant_in` pass.
pub fn promptWithSharedB128(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32, sh_b128: ?SharedB128Out) !void {
    if (rows == 0) return;
    if (ex.desc != 0) {
        if (sh_b128 != null) return error.UnsupportedShape;
        return promptFq2(k, s, ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, limit);
    }
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512 or (ldo & 3) != 0) return error.UnsupportedShape;
    const use_dn_bf16 = prefill_down_bf16 and k.down_pre_bf16 != null and k.combine_bf16 != null;
    const use_tile128 = prefill_tile_128 and use_dn_bf16 and rows * top_k >= @as(usize, ex.e_local) * 96 and k.gateup_pre128 != null and k.down_pre128_bf16 != null;
    const tile_rows: u32 = if (use_tile128) 128 else 64;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, tile_rows, limit);
    const slots: u32 = @intCast(rows * top_k);
    const max_tiles: u32 = @min(slots, ex.e_local + (slots + tile_rows - 1) / tile_rows);
    if (sh_b128) |sh| {
        const f_dual = (if (sh.per_row) k.rot_quant_in_dual_row else k.rot_quant_in_dual) orelse return error.MissingKernel;
        var da: gpu.Args = .{};
        da.add(args);
        da.add(sh.sign_in);
        da.add(sh.act_i8);
        da.add(sh.act_scale);
        da.add(sh.act_sum);
        try gpu.launch.launch(f_dual, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 640 } }, s, &da);
    } else {
        try launchOne(k.rot_quant_in, s, @intCast(rows), 1, 640, args);
    }
    try launchOne(k.prefill_route, s, 1, 1, 512, args);
    if (use_tile128) {
        try launchOne(k.gateup_pre128.?, s, ex.inter / 128, max_tiles, 512, args);
        try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
        try launchOne(k.down_pre128_bf16.?, s, ex.d / 128, max_tiles, 512, args);
        try launchOne(k.combine_bf16.?, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
    } else {
        try launchOne(k.gateup_pre, s, ex.inter / 128, max_tiles, 512, args);
        try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
        try launchOne(if (use_dn_bf16) k.down_pre_bf16.? else k.down_pre, s, ex.d / 256, max_tiles, 512, args);
        try launchOne(if (use_dn_bf16) k.combine_bf16.? else k.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
    }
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
    const args: Args = .{
        .gu_streams = ex.gu_data,
        .gu_s_row = ex.gu_scales,
        .gu_out_signs = 0,
        .gu_sign_in = 0,
        .down_streams = ex.down_data,
        .down_s_row = ex.down_scales,
        .down_out_signs = 0,
        .down_sign_in = 0,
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
        .unit_gu = 0.0,
        .unit_down = 0.0,
        .c_shift = 0.0,
        .swiglu_limit = limit,
    };
    const slots: u32 = @intCast(rows * top_k);
    try launchOne(fk.decode_route, s, 1, 1, 512, args);
    try launchOne(gu_fn, s, (ex.inter + 15) / 16, slots, 256, args);
    try launchOne(dn_fn, s, (ex.d + 15) / 16, slots, 128, args);
    try launchOne(fk.combine, s, ((ex.d / 4) + 255) / 256, @intCast(rows), 256, args);
}

test "FITQ 2.0 Block-128 MoE scratch sizes cover both input and mid blocks" {
    const s1 = Scratch.sizesForMode(2048, 6, 5120, 1152, 384, false, false);
    const s2 = Scratch.sizesForMode(2048, 6, 5120, 1152, 384, false, true);
    try std.testing.expectEqual(@as(usize, 2048 * 6 * 4), s1[1]);
    try std.testing.expectEqual(@as(usize, @max(2048 * 40, 2048 * 6 * 9) * 4), s2[1]);
    try std.testing.expectEqual(s2[1], s2[2]);
    const s_dec = Scratch.sizesForMode(16, 6, 5120, 1152, 384, false, true);
    try std.testing.expectEqual(@as(usize, 16 * 6 * 9 * 4), s_dec[1]);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(ExpertDesc));
    try std.testing.expectEqual(@as(usize, 240), @sizeOf(Fq2Args));
}
