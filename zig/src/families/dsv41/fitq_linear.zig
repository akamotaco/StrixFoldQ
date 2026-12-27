//! Native FITQ 1.0 (`t4`, `plain8`) and FITQ 2.0.1 Block-128 (`fq3p5`, `fq4`, `fq5`, `fq6`) linear launchers
//! for AMD gfx1151 (`fitq_linear.hip` & `fitq2_linear.hip`).
//! All decode kernels are 100% row-invariant and HIP-graph capturable with zero host synchronization.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");

/// Matches `tf_ds_fitq_attn_rot1024_args` in `zig/kernels/hip/dsv41/abi.h` byte for byte (104 B).
pub const AttnRot1024Args = extern struct {
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    sign_in: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    rows: i32,
    groups: i32,
    splits: i32,
    rd: i32,
};

pub const Kernels = struct {
    rot_q_128: gpu.Function,
    rot_q_256: gpu.Function,
    rmsnorm_rot_q_256: ?gpu.Function = null,
    rot_q_1024: gpu.Function,
    rot_q_1024_rope: ?gpu.Function = null,
    attn_merge_rope_rot1024: ?gpu.Function = null,
    rot_f32_1024: gpu.Function,
    dec_t4_f32: gpu.Function,
    dec_t4_bf16: gpu.Function,
    dec_t4_bf16_rope: ?gpu.Function = null,
    woa_dec_t4_bf16: gpu.Function,
    pre_t4_f32: gpu.Function,
    pre_t4_bf16: gpu.Function,
    pre_t4_bf16_rope: ?gpu.Function = null,
    woa_pre_t4_bf16: gpu.Function,
    pre_t4_128_f32: ?gpu.Function = null,
    pre_t4_128_bf16: ?gpu.Function = null,
    pre_t4_128_bf16_rope: ?gpu.Function = null,
    woa_pre_t4_128_bf16: ?gpu.Function = null,
    pre_t4_256_f32: ?gpu.Function = null,
    pre_t4_256_bf16: ?gpu.Function = null,
    pre_t4_256_bf16_rope: ?gpu.Function = null,
    woa_pre_t4_256_bf16: ?gpu.Function = null,
    head_plain8: gpu.Function,

    // FITQ 2.0.1 Block-128 A8 + FP32 s_row kernels (fitq2_linear.hip; optional for older kits)
    fq2_rot_q_b128: ?gpu.Function = null,
    fq2_rmsnorm_rot_q_b128: ?gpu.Function = null,
    fq2_woa_rot_q_b128: ?gpu.Function = null,
    fq2_woa_rot_q_b128_rope: ?gpu.Function = null,
    fq2_attn_merge_rope_rot_b128: ?gpu.Function = null,
    fq2_dec_fq3p5_f32: ?gpu.Function = null,
    fq2_dec_fq3p5_bf16: ?gpu.Function = null,
    fq2_pre_fq3p5_f32: ?gpu.Function = null,
    fq2_pre_fq3p5_bf16: ?gpu.Function = null,
    fq2_dec_fq4_f32: ?gpu.Function = null,
    fq2_dec_fq4_bf16: ?gpu.Function = null,
    fq2_pre_fq4_f32: ?gpu.Function = null,
    fq2_pre_fq4_bf16: ?gpu.Function = null,
    fq2_dec_fq5_f32: ?gpu.Function = null,
    fq2_dec_fq5_bf16: ?gpu.Function = null,
    fq2_pre_fq5_f32: ?gpu.Function = null,
    fq2_pre_fq5_bf16: ?gpu.Function = null,
    fq2_dec_fq6_f32: ?gpu.Function = null,
    fq2_dec_fq6_bf16: ?gpu.Function = null,
    fq2_pre_fq6_f32: ?gpu.Function = null,
    fq2_pre_fq6_bf16: ?gpu.Function = null,
    fq2_dec_fq3p5_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq3p5_bf16_rope: ?gpu.Function = null,
    fq2_dec_fq4_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq4_bf16_rope: ?gpu.Function = null,
    fq2_woa_dec_fq3p5_bf16: ?gpu.Function = null,
    fq2_woa_pre_fq3p5_bf16: ?gpu.Function = null,
    fq2_woa_dec_fq4_bf16: ?gpu.Function = null,
    fq2_woa_pre_fq4_bf16: ?gpu.Function = null,
    fq2_head_fq4_f32: ?gpu.Function = null,
    fq2_head_fq5_f32: ?gpu.Function = null,
    fq2_head_fq6_f32: ?gpu.Function = null,
    fq2_dec_small2_fq4: ?gpu.Function = null,
    fq2_dec_small2_fq5: ?gpu.Function = null,
    fq2_unrot2_bf16: ?gpu.Function = null,
    fq2_unrot_swiglu_rot_q_b128: ?gpu.Function = null,
};

/// Scratch buffers for up to `cap` rows of activation rotation/quantization (up to 4 groups of K=4096
/// or 1 group of K=5120 with Block-128 per-block scales/sums) and up to `x_rot_cap` rows for plain8 head.
pub const Scratch = struct {
    cap: usize,
    x_rot_cap: usize,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    x_rot: u64,

    pub fn sizes(cap: usize, x_rot_cap: usize) [4]usize {
        const slots = 4 * cap;
        return .{
            slots * 4096, // act_i8: 16384*cap B (covers 4 groups x 4096 AND 1 group x 5120)
            slots * 32 * 4, // act_scale: 128*cap f32 (covers 4 groups x 32 b128 AND 1 group x 40 b128)
            slots * 32 * 4, // act_sum:   128*cap i32 (covers 4 groups x 32 b128 AND 1 group x 40 b128)
            x_rot_cap * 5120 * 4, // x_rot (fp32 [x_rot_cap, 5120] for legacy plain8 head)
        };
    }
};

fn fq2DecKernel(k: *const Kernels, kind: weights.FitqLinearKind, rot_out: u32, out_bf16: bool) ?gpu.Function {
    if (rot_out <= 1) {
        if (out_bf16) return null;
        return switch (kind) {
            .fq4_b128 => k.fq2_head_fq4_f32,
            .fq5_b128 => k.fq2_head_fq5_f32,
            .fq6_b128 => k.fq2_head_fq6_f32,
            else => null,
        };
    }
    return switch (kind) {
        .fq3p5_b128 => if (out_bf16) k.fq2_dec_fq3p5_bf16 else k.fq2_dec_fq3p5_f32,
        .fq4_b128 => if (out_bf16) k.fq2_dec_fq4_bf16 else k.fq2_dec_fq4_f32,
        .fq5_b128 => if (out_bf16) k.fq2_dec_fq5_bf16 else k.fq2_dec_fq5_f32,
        .fq6_b128 => if (out_bf16) k.fq2_dec_fq6_bf16 else k.fq2_dec_fq6_f32,
        else => null,
    };
}

fn fq2PreKernel(k: *const Kernels, kind: weights.FitqLinearKind, out_bf16: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (out_bf16) k.fq2_pre_fq3p5_bf16 else k.fq2_pre_fq3p5_f32,
        .fq4_b128 => if (out_bf16) k.fq2_pre_fq4_bf16 else k.fq2_pre_fq4_f32,
        .fq5_b128 => if (out_bf16) k.fq2_pre_fq5_bf16 else k.fq2_pre_fq5_f32,
        .fq6_b128 => if (out_bf16) k.fq2_pre_fq6_bf16 else k.fq2_pre_fq6_f32,
        else => null,
    };
}

fn fq2RopeKernel(k: *const Kernels, kind: weights.FitqLinearKind, is_decode: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (is_decode) k.fq2_dec_fq3p5_bf16_rope else k.fq2_pre_fq3p5_bf16_rope,
        .fq4_b128 => if (is_decode) k.fq2_dec_fq4_bf16_rope else k.fq2_pre_fq4_bf16_rope,
        else => null,
    };
}

fn fq2WoaKernel(k: *const Kernels, kind: weights.FitqLinearKind, is_decode: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (is_decode) k.fq2_woa_dec_fq3p5_bf16 else k.fq2_woa_pre_fq3p5_bf16,
        .fq4_b128 => if (is_decode) k.fq2_woa_dec_fq4_bf16 else k.fq2_woa_pre_fq4_bf16,
        else => null,
    };
}

fn launchFq2(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    fl: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows <= 16 or fl.rot_out <= 1) {
        const f = fq2DecKernel(k, fl.kind, fl.rot_out, out_bf16) orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const f = fq2PreKernel(k, fl.kind, out_bf16) orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
    }
}

fn launchT4(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    fl: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows <= 16) {
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (out_bf16) {
            try gpu.launch.launch(k.dec_t4_bf16, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        } else {
            a.add(@as(i32, @intFromBool(accumulate)));
            try gpu.launch.launch(k.dec_t4_f32, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        }
    } else {
        const blocks_256: u32 = ((@as(u32, @intCast(rows)) + 255) / 256) * (l.n / 128);
        const use_256 = rows >= 256 and (l.k % 64 == 0) and blocks_256 >= 80 and
            (if (out_bf16) k.pre_t4_256_bf16 != null else k.pre_t4_256_f32 != null);
        const use_128 = !use_256 and rows > 64 and (l.k % 128 == 0) and
            (if (out_bf16) k.pre_t4_128_bf16 != null else k.pre_t4_128_f32 != null);
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        if (use_256) {
            const f = if (out_bf16) k.pre_t4_256_bf16.? else k.pre_t4_256_f32.?;
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks_256 }, .block = .{ .x = 512 } }, s, &a);
        } else if (use_128) {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
            const f = if (out_bf16) k.pre_t4_128_bf16.? else k.pre_t4_128_f32.?;
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
            const f = if (out_bf16) k.pre_t4_bf16 else k.pre_t4_f32;
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
        }
    }
}

/// Zero-LDS Block-128 activation rotation + A8 quantization (populates `sc.act_*` for one or more shared-input linears).
pub fn rotQuantB128(
    k: *const Kernels,
    s: gpu.Stream,
    sign_in: u64,
    sc: Scratch,
    x: u64,
    ldx: usize,
    rows: usize,
    k_dim: usize,
) !void {
    if (rows == 0) return;
    const f = k.fq2_rot_q_b128 orelse return error.MissingKernel;
    if (rows > sc.cap or k_dim == 0 or k_dim > 5120 or k_dim % 128 != 0 or ldx < k_dim) {
        return error.UnsupportedShape;
    }
    var a: gpu.Args = .{};
    a.add(x);
    a.add(sign_in);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(k_dim)));
    a.add(@as(i64, @intCast(ldx)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// Whether `l1` and `l2` are both FITQ 2.0 Block-128 linears sharing identical input `sign_in` & `K`.
pub fn canShareRotB128(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear) bool {
    const fql = k orelse return false;
    if (fql.fq2_rot_q_b128 == null) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    return fl1.kind.isB128() and fl2.kind.isB128() and
        fl1.rot_in == 128 and fl2.rot_in == 128 and
        l1.k == l2.k and l1.k > 0 and l1.k <= 5120 and l1.k % 128 == 0 and
        fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash;
}

/// Whether `q_norm + wq_b` can use the fused RMSNorm + rot+A8 quant path (`rmsnormRot256` + `linearPreRotated`).
/// Supports both FITQ 1.0 `t4 (rot_in=256)` and FITQ 2.0 `fq*_b128 (rot_in=128)`.
pub fn canFuseRmsnormRot256(k: ?*const Kernels, l: weights.Linear, d: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    if (fl.kind.isB128()) {
        return fql.fq2_rmsnorm_rot_q_b128 != null and fl.rot_in == 128 and
            l.k == d and d > 0 and d <= 5120 and d % 128 == 0;
    }
    return fql.rmsnorm_rot_q_256 != null and fl.kind == .t4 and fl.rot_in == 256 and
        l.k == d and d > 0 and d <= 4096 and d % 256 == 0;
}

/// Whether `sparseAttn(splits) + ropeHeads(inv) + wo_a` can fuse merge + inv-RoPE + rot+quant (`woaFromAttnParts`).
pub fn canFuseWoaAttnParts(k: ?*const Kernels, ws: []const weights.Linear, rows: usize, h: usize, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (ws.len != 4 or rows == 0 or rows > 16 or h != 32 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = ws[0].fitq orelse return false;
    if (fl0.kind.isB128()) {
        return fql.fq2_attn_merge_rope_rot_b128 != null and fq2WoaKernel(fql, fl0.kind, true) != null and
            ws[0].k == 4096 and fl0.rot_in == 128 and fl0.rot_out == 128;
    }
    return fql.attn_merge_rope_rot1024 != null and fl0.kind == .t4 and ws[0].k == 4096 and fl0.rot_in == 1024 and fl0.rot_out == 128;
}

/// Whether `wq_b` decode (`rows <= 16`) can fuse forward RoPE into `dec_*_bf16_rope`.
pub fn canFuseDecRope(k: ?*const Kernels, l: weights.Linear, rows: usize, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    if (rows == 0 or rows > 16 or hd != 512 or rd == 0 or rd > 128 or (rd & 7) != 0 or
        l.n == 0 or l.n % 512 != 0 or fl.rot_out != 128)
    {
        return false;
    }
    if (fl.kind.isB128()) {
        return fq2RopeKernel(fql, fl.kind, true) != null and l.k > 0 and l.k <= 5120 and l.k % 128 == 0;
    }
    return fql.dec_t4_bf16_rope != null and fl.kind == .t4 and l.k > 0 and l.k <= 4096 and l.k % 16 == 0;
}

/// Whether `wq_b` (decode or prefill, any `rows > 0`) can fuse forward RoPE into the epilogue.
pub fn canFuseRope(k: ?*const Kernels, l: weights.Linear, rows: usize, hd: usize, rd: usize) bool {
    if (rows <= 16) return canFuseDecRope(k, l, rows, hd, rd);
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    if (fl.rot_out != 128 or hd != 512 or rd == 0 or rd > 128 or (rd & 7) != 0 or
        l.n == 0 or l.n % 512 != 0)
    {
        return false;
    }
    if (fl.kind.isB128()) {
        return fq2RopeKernel(fql, fl.kind, false) != null and l.k > 0 and l.k <= 5120 and l.k % 128 == 0;
    }
    if (fl.kind != .t4 or l.k == 0 or l.k > 4096 or l.k % 16 != 0) return false;
    const blocks_256: u32 = ((@as(u32, @intCast(rows)) + 255) / 256) * (l.n / 128);
    if (rows >= 256 and (l.k % 64 == 0) and blocks_256 >= 80 and fql.pre_t4_256_bf16 != null) {
        return fql.pre_t4_256_bf16_rope != null;
    }
    if (rows > 64 and (l.k % 128 == 0) and fql.pre_t4_128_bf16 != null) {
        return fql.pre_t4_128_bf16_rope != null;
    }
    return fql.pre_t4_bf16_rope != null;
}

/// Whether prefill `ropeHeads(inv) + wo_a` can fuse inverse RoPE into `rot_q_*_rope`.
pub fn canFuseWoaInvRope(k: ?*const Kernels, ws: []const weights.Linear, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (ws.len == 0 or ws.len > 4 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = ws[0].fitq orelse return false;
    if (fl0.kind.isB128()) {
        return fql.fq2_woa_rot_q_b128_rope != null and
            fq2WoaKernel(fql, fl0.kind, true) != null and fq2WoaKernel(fql, fl0.kind, false) != null and
            ws[0].k == 4096 and fl0.rot_in == 128 and fl0.rot_out == 128;
    }
    return fql.rot_q_1024_rope != null and fl0.kind == .t4 and ws[0].k == 4096 and fl0.rot_in == 1024 and fl0.rot_out == 128;
}

/// FITQ `t4` or `fq*_b128` decode or prefill -> BF16 with fused forward RoPE (assumes `sc.act_*` pre-rotated).
pub fn linearPreRotatedRope(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    rd: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    if (fl.kind.isB128()) {
        if (rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0 or l.n == 0 or l.n % 512 != 0 or ldy < l.n or ldy % 4 != 0 or fl.rot_out != 128 or rd == 0 or rd > 128 or (rd & 7) != 0) {
            return error.UnsupportedShape;
        }
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(cos_t);
        a.add(sin_t);
        a.add(pos);
        if (rows <= 16) {
            const f = fq2RopeKernel(k, fl.kind, true) orelse return error.MissingKernel;
            a.add(@as(i32, @intCast(l.n)));
            a.add(@as(i32, @intCast(l.k)));
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(rd)));
            a.add(@as(i64, @intCast(ldy)));
            a.add(fl.unit);
            a.add(fl.c_shift);
            try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const f = fq2RopeKernel(k, fl.kind, false) orelse return error.MissingKernel;
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(l.n)));
            a.add(@as(i32, @intCast(l.k)));
            a.add(@as(i32, @intCast(rd)));
            a.add(@as(i64, @intCast(ldy)));
            a.add(fl.unit);
            a.add(fl.c_shift);
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
        }
        return;
    }
    if (fl.kind != .t4 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or l.n == 0 or l.n % 512 != 0 or ldy < l.n or ldy % 4 != 0 or fl.rot_out != 128 or rd == 0 or rd > 128 or (rd & 7) != 0) {
        return error.UnsupportedShape;
    }
    var a: gpu.Args = .{};
    a.add(fl.streams);
    a.add(fl.s_row);
    a.add(fl.out_signs);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(y);
    a.add(cos_t);
    a.add(sin_t);
    a.add(pos);
    if (rows <= 16) {
        const f = k.dec_t4_bf16_rope orelse return error.MissingKernel;
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(rd)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        return;
    }
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(rd)));
    a.add(@as(i64, @intCast(ldy)));
    a.add(fl.unit);
    a.add(fl.c_shift);
    const blocks_256: u32 = ((@as(u32, @intCast(rows)) + 255) / 256) * (l.n / 128);
    if (rows >= 256 and (l.k % 64 == 0) and blocks_256 >= 80 and k.pre_t4_256_bf16_rope != null) {
        try gpu.launch.launch(k.pre_t4_256_bf16_rope.?, .{ .grid = .{ .x = blocks_256 }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows > 64 and (l.k % 128 == 0) and k.pre_t4_128_bf16_rope != null) {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
        try gpu.launch.launch(k.pre_t4_128_bf16_rope.?, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const f = k.pre_t4_bf16_rope orelse return error.MissingKernel;
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
    }
}

/// Fused RMSNorm + input rotation + A8 quantization (writes BF16 `out_norm` AND `sc.act_*`).
/// Dispatches `rmsnorm_rot_q_256` for FITQ 1.0 `t4 (rot_in=256)` or `fq2_rmsnorm_rot_q_b128` for FITQ 2.0 `b128`.
pub fn rmsnormRot256(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    w_norm: u64,
    out_norm: u64,
    ldo: usize,
    eps: f32,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    const f = if (fl.kind.isB128()) blk: {
        if (fl.rot_in != 128 or rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0) return error.UnsupportedShape;
        break :blk k.fq2_rmsnorm_rot_q_b128 orelse return error.MissingKernel;
    } else blk: {
        if (fl.kind != .t4 or fl.rot_in != 256 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 256 != 0) return error.UnsupportedShape;
        break :blk k.rmsnorm_rot_q_256 orelse return error.MissingKernel;
    };
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w_norm);
    a.add(out_norm);
    a.add(fl.sign_in);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldo)));
    a.add(eps);
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// Runs a FITQ linear assuming `sc.act_i8/scale/sum` was already populated (e.g. by `rmsnormRot256` or `rotQuantB128`).
pub fn linearPreRotated(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    if (fl.kind.isB128()) {
        if (rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0 or l.n == 0 or l.n % 128 != 0 or ldy < l.n or (out_bf16 and ldy % 4 != 0) or (fl.rot_out != 128 and fl.rot_out != 1) or (out_bf16 and accumulate)) {
            return error.UnsupportedShape;
        }
        return launchFq2(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
    }
    if (fl.kind != .t4 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or l.n == 0 or l.n % 128 != 0 or ldy < l.n or (out_bf16 and ldy % 4 != 0) or fl.rot_out != 128 or (out_bf16 and accumulate)) {
        return error.UnsupportedShape;
    }
    try launchT4(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
}

/// Runs a single FITQ linear (`t4`, `plain8`, or FITQ 2.0 `fq*_b128`) on `rows` BF16 input rows.
pub fn linear(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    switch (fl.kind) {
        .plain8 => {
            if (out_bf16 or accumulate or l.k != 5120 or fl.rot_in != 1024 or fl.rot_out != 1 or sc.x_rot_cap == 0) {
                return error.UnsupportedShape;
            }
            var r0: usize = 0;
            while (r0 < rows) {
                const rr = @min(sc.x_rot_cap, rows - r0);
                const xr = x + r0 * ldx * 2;
                const yr = y + r0 * ldy * 4;
                {
                    var a: gpu.Args = .{};
                    a.add(xr);
                    a.add(fl.sign_in);
                    a.add(sc.x_rot);
                    a.add(@as(i32, @intCast(rr)));
                    a.add(@as(i64, @intCast(ldx)));
                    try gpu.launch.launch(k.rot_f32_1024, .{ .grid = .{ .x = @intCast(rr) }, .block = .{ .x = 640 } }, s, &a);
                }
                {
                    var a: gpu.Args = .{};
                    a.add(fl.streams);
                    a.add(fl.s_row);
                    a.add(sc.x_rot);
                    a.add(yr);
                    a.add(@as(i32, @intCast(l.k)));
                    a.add(@as(i32, @intCast(l.n)));
                    a.add(@as(i32, @intCast(rr)));
                    a.add(@as(i64, @intCast(ldy)));
                    try gpu.launch.launch(k.head_plain8, .{ .grid = .{ .x = (l.n + 31) / 32 }, .block = .{ .x = 256 } }, s, &a);
                }
                r0 += rr;
            }
        },
        .t4 => {
            if (rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or fl.rot_in == 0 or l.k % fl.rot_in != 0 or l.n == 0 or l.n % 128 != 0 or ldx < l.k or ldy < l.n or (out_bf16 and ldy % 4 != 0) or fl.rot_out != 128 or (out_bf16 and accumulate)) {
                return error.UnsupportedShape;
            }
            if (fl.rot_in == 128) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, @intCast(l.k)));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_128, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
            } else if (fl.rot_in == 256) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, @intCast(l.k)));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_256, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
            } else if (fl.rot_in == 1024 and l.k == 4096) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, 1));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_1024, .{ .grid = .{ .x = @intCast(rows), .y = 1 }, .block = .{ .x = 512 } }, s, &a);
            } else {
                return error.UnsupportedShape;
            }
            try launchT4(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
        },
        .fq3p5_b128, .fq4_b128, .fq5_b128, .fq6_b128 => {
            if (rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0 or fl.rot_in != 128 or l.n == 0 or l.n % 128 != 0 or ldx < l.k or ldy < l.n or (out_bf16 and ldy % 4 != 0) or (fl.rot_out != 128 and fl.rot_out != 1) or (out_bf16 and accumulate)) {
                return error.UnsupportedShape;
            }
            try rotQuantB128(k, s, fl.sign_in, sc, x, ldx, rows, l.k);
            try launchFq2(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
        },
    }
}

fn launchWoa(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    fl0: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    const n_group = ws[0].n;
    var st: [4]u64 = @splat(fl0.streams);
    var sr: [4]u64 = @splat(fl0.s_row);
    var os: [4]u64 = @splat(fl0.out_signs);
    for (ws, 0..) |w, g| {
        const fl = w.fitq.?;
        st[g] = fl.streams;
        sr[g] = fl.s_row;
        os[g] = fl.out_signs;
    }
    var a: gpu.Args = .{};
    for (st) |p| a.add(p);
    for (sr) |p| a.add(p);
    for (os) |p| a.add(p);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(y);
    a.add(@as(i32, @intCast(n_group)));
    a.add(@as(i32, 4096));
    a.add(@as(i32, @intCast(ws.len)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldy)));
    a.add(fl0.unit);
    a.add(fl0.c_shift);
    if (fl0.kind.isB128()) {
        if (rows <= 16) {
            const f = fq2WoaKernel(k, fl0.kind, true) orelse return error.MissingKernel;
            try gpu.launch.launch(f, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const f = fq2WoaKernel(k, fl0.kind, false) orelse return error.MissingKernel;
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (n_group / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
        }
        return;
    }
    if (rows <= 16) {
        try gpu.launch.launch(k.woa_dec_t4_bf16, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows >= 256 and k.woa_pre_t4_256_bf16 != null and (((@as(u32, @intCast(rows)) + 255) / 256) * (n_group / 128) * @as(u32, @intCast(ws.len)) >= 64)) {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 255) / 256) * (n_group / 128);
        try gpu.launch.launch(k.woa_pre_t4_256_bf16.?, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows > 64 and k.woa_pre_t4_128_bf16 != null) {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (n_group / 128);
        try gpu.launch.launch(k.woa_pre_t4_128_bf16.?, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (n_group / 128);
        try gpu.launch.launch(k.woa_pre_t4_bf16, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
    }
}

fn validateWoa(ws: []const weights.Linear, sc: Scratch, rows: usize, ldy: usize) !weights.FitqLinear {
    if (ws.len > 4 or rows > sc.cap) return error.UnsupportedShape;
    const fl0 = ws[0].fitq orelse return error.NotFitqLinear;
    const n_group = ws[0].n;
    const want_rot_in: u32 = if (fl0.kind.isB128()) 128 else 1024;
    if ((!fl0.kind.isB128() and fl0.kind != .t4) or ws[0].k != 4096 or fl0.rot_in != want_rot_in or fl0.rot_out != 128 or n_group == 0 or n_group % 128 != 0 or ldy < ws.len * n_group or ldy % 4 != 0) {
        return error.UnsupportedShape;
    }
    for (ws[1..]) |w| {
        const fl = w.fitq orelse return error.NotFitqLinear;
        if (fl.kind != fl0.kind or w.k != 4096 or w.n != n_group or fl.rot_in != want_rot_in or fl.rot_out != 128 or fl.unit != fl0.unit or fl.c_shift != fl0.c_shift or fl.sign_in_hash != fl0.sign_in_hash) {
            return error.UnsupportedShape;
        }
    }
    return fl0;
}

/// Fused sparse-attn split merge + inverse RoPE + rot+A8 quant + FITQ wo_a decode projection.
pub fn woaFromAttnParts(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    splits: usize,
    rd: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    if (ws.len != 4 or splits == 0 or splits > 8 or rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
    const fl0 = try validateWoa(ws, sc, rows, ldy);
    const f = if (fl0.kind.isB128())
        (k.fq2_attn_merge_rope_rot_b128 orelse return error.MissingKernel)
    else
        (k.attn_merge_rope_rot1024 orelse return error.MissingKernel);
    const blk_x: u32 = if (fl0.kind.isB128()) 256 else 512;
    var a: gpu.Args = .{};
    a.add(AttnRot1024Args{
        .pm = pm, .pl = pl, .po = po, .sink = sink, .cos_t = cos_t, .sin_t = sin_t, .pos = pos,
        .sign_in = fl0.sign_in, .act_i8 = sc.act_i8, .act_scale = sc.act_scale, .act_sum = sc.act_sum,
        .rows = @intCast(rows), .groups = @intCast(ws.len), .splits = @intCast(splits), .rd = @intCast(rd),
    });
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = blk_x } }, s, &a);
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Fused inverse RoPE + multi-group rot+A8 quant + FITQ wo_a projection (prefill).
pub fn woaInvRope(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    rd: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    if (rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
    const fl0 = try validateWoa(ws, sc, rows, ldy);
    const f = if (fl0.kind.isB128())
        (k.fq2_woa_rot_q_b128_rope orelse return error.MissingKernel)
    else
        (k.rot_q_1024_rope orelse return error.MissingKernel);
    const blk_x: u32 = if (fl0.kind.isB128()) 256 else 512;
    {
        var a: gpu.Args = .{};
        a.add(x);
        a.add(fl0.sign_in);
        a.add(cos_t);
        a.add(sin_t);
        a.add(pos);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(ws.len)));
        a.add(@as(i32, @intCast(rd)));
        a.add(@as(i64, @intCast(ldx)));
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = blk_x } }, s, &a);
    }
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Fused multi-group FITQ wo_a projection (groups <= 4, K=4096) -> BF16.
pub fn woa(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const fl0 = try validateWoa(ws, sc, rows, ldy);
    const f = if (fl0.kind.isB128())
        (k.fq2_woa_rot_q_b128 orelse return error.MissingKernel)
    else
        k.rot_q_1024;
    const blk_x: u32 = if (fl0.kind.isB128()) 256 else 512;
    {
        var a: gpu.Args = .{};
        a.add(x);
        a.add(fl0.sign_in);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(ws.len)));
        a.add(@as(i64, @intCast(ldx)));
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = blk_x } }, s, &a);
    }
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

fn fq2Small2Kernel(k: *const Kernels, kind: weights.FitqLinearKind) ?gpu.Function {
    return switch (kind) {
        .fq4_b128 => k.fq2_dec_small2_fq4,
        .fq5_b128 => k.fq2_dec_small2_fq5,
        else => null,
    };
}

/// Whether two BF16-output FITQ 2.0 Block-128 linears (e.g. wq_a + wkv) can run fused high-CU BN=32 KSplit=8 decode.
pub fn canFusePairSmallBf16(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear, sc: Scratch, rows: usize) bool {
    const fql = k orelse return false;
    if (rows == 0 or rows > 16 or rows > sc.cap or rows > sc.x_rot_cap) return false;
    if (fql.fq2_rot_q_b128 == null or fql.fq2_unrot2_bf16 == null) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    if (fl1.kind != fl2.kind or fq2Small2Kernel(fql, fl1.kind) == null) return false;
    return fl1.rot_in == 128 and fl2.rot_in == 128 and fl1.rot_out == 128 and fl2.rot_out == 128 and
        l1.k == l2.k and l1.k > 0 and l1.k <= 5120 and l1.k % 128 == 0 and
        l1.n > 0 and l2.n > 0 and l1.n % 128 == 0 and l2.n % 128 == 0 and
        l1.n + l2.n <= 5120 and
        fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash and fl1.c_shift == fl2.c_shift;
}

/// High-CU fused dual-output FITQ 2.0 decode (wq_a + wkv -> BF16): 1 rot_q + 1 small2 (56 WGs) + 1 Zero-LDS unrot2.
pub fn pairSmallBf16(
    k: *const Kernels,
    s: gpu.Stream,
    l1: weights.Linear,
    l2: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    out1: u64,
    ldo1: usize,
    out2: u64,
    ldo2: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl1 = l1.fitq orelse return error.NotFitqLinear;
    const fl2 = l2.fitq orelse return error.NotFitqLinear;
    const f_dec = fq2Small2Kernel(k, fl1.kind) orelse return error.MissingKernel;
    const f_ep = k.fq2_unrot2_bf16 orelse return error.MissingKernel;
    try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, l1.k);
    const y1_rot = sc.x_rot;
    const y2_rot = sc.x_rot + @as(u64, @intCast(rows)) * @as(u64, l1.n) * 4;
    {
        var a: gpu.Args = .{};
        a.add(fl1.streams);
        a.add(fl1.s_row);
        a.add(fl2.streams);
        a.add(fl2.s_row);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y1_rot);
        a.add(y2_rot);
        a.add(@as(i32, @intCast(l1.n)));
        a.add(@as(i32, @intCast(l2.n)));
        a.add(@as(i32, @intCast(l1.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(fl1.unit);
        a.add(fl2.unit);
        a.add(fl1.c_shift);
        try gpu.launch.launch(f_dec, .{ .grid = .{ .x = (l1.n + l2.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
    }
    {
        var a: gpu.Args = .{};
        a.add(y1_rot);
        a.add(fl1.out_signs);
        a.add(out1);
        a.add(y2_rot);
        a.add(fl2.out_signs);
        a.add(out2);
        a.add(@as(i32, @intCast(l1.n)));
        a.add(@as(i32, @intCast(l2.n)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldo1)));
        a.add(@as(i64, @intCast(ldo2)));
        try gpu.launch.launch(f_ep, .{ .grid = .{ .x = @intCast(rows), .y = (l1.n + l2.n) / 128 }, .block = .{ .x = 32 } }, s, &a);
    }
}

/// Whether shared_experts (w1, w3, w2) can run fused high-CU FITQ 2.0 decode (72-WG w1+w3 + Zero-LDS SwiGLU+rot_q + w2).
pub fn canFuseSharedSwiglu(
    k: ?*const Kernels,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    rows: usize,
) bool {
    const fql = k orelse return false;
    if (rows == 0 or rows > 16 or rows > sc.cap or rows > sc.x_rot_cap) return false;
    if (fql.fq2_rot_q_b128 == null or fql.fq2_unrot_swiglu_rot_q_b128 == null) return false;
    const fl1 = w1.fitq orelse return false;
    const fl3 = w3.fitq orelse return false;
    const fl2 = w2.fitq orelse return false;
    if (fl1.kind != fl3.kind or fq2Small2Kernel(fql, fl1.kind) == null) return false;
    if (!fl2.kind.isB128() or fq2DecKernel(fql, fl2.kind, fl2.rot_out, false) == null) return false;
    return fl1.rot_in == 128 and fl3.rot_in == 128 and fl2.rot_in == 128 and
        fl1.rot_out == 128 and fl3.rot_out == 128 and fl2.rot_out == 128 and
        w1.k == w3.k and w1.k > 0 and w1.k <= 5120 and w1.k % 128 == 0 and
        w1.n == w3.n and w1.n == w2.k and w1.n > 0 and w1.n % 128 == 0 and 2 * w1.n <= 5120 and
        w2.n > 0 and w2.n % 128 == 0 and
        fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl3.sign_in_hash and fl1.c_shift == fl3.c_shift;
}

/// High-CU fused FITQ 2.0 shared_experts decode: rot_q -> small2(w1+w3) -> Zero-LDS unrot+SwiGLU+rot_q(w2) -> w2(accum).
pub fn sharedSwigluFused(
    k: *const Kernels,
    s: gpu.Stream,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    limit: f32,
) !void {
    if (rows == 0) return;
    const fl1 = w1.fitq orelse return error.NotFitqLinear;
    const fl3 = w3.fitq orelse return error.NotFitqLinear;
    const fl2 = w2.fitq orelse return error.NotFitqLinear;
    const f_dec = fq2Small2Kernel(k, fl1.kind) orelse return error.MissingKernel;
    const f_ep = k.fq2_unrot_swiglu_rot_q_b128 orelse return error.MissingKernel;
    try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, w1.k);
    const y1_rot = sc.x_rot;
    const y3_rot = sc.x_rot + @as(u64, @intCast(rows)) * @as(u64, w1.n) * 4;
    {
        var a: gpu.Args = .{};
        a.add(fl1.streams);
        a.add(fl1.s_row);
        a.add(fl3.streams);
        a.add(fl3.s_row);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y1_rot);
        a.add(y3_rot);
        a.add(@as(i32, @intCast(w1.n)));
        a.add(@as(i32, @intCast(w3.n)));
        a.add(@as(i32, @intCast(w1.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(fl1.unit);
        a.add(fl3.unit);
        a.add(fl1.c_shift);
        try gpu.launch.launch(f_dec, .{ .grid = .{ .x = (w1.n + w3.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
    }
    {
        var a: gpu.Args = .{};
        a.add(y1_rot);
        a.add(fl1.out_signs);
        a.add(y3_rot);
        a.add(fl3.out_signs);
        a.add(fl2.sign_in);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(@as(i32, @intCast(w1.n)));
        a.add(@as(i32, @intCast(rows)));
        a.add(limit);
        try gpu.launch.launch(f_ep, .{ .grid = .{ .x = @intCast(rows), .y = w1.n / 128 }, .block = .{ .x = 32 } }, s, &a);
    }
    try launchFq2(k, s, w2, fl2, sc, out, ldo, rows, false, true);
}
