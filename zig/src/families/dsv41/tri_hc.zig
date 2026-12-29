//! kernels.py's mHC steps of decode windows (hc_pre2, on the posted, deferred and split paths the served build takes)
//! and of prompt chunks (hc_mix_pf, hc_pre_pf), each launched as its Python wrapper launches it.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;
const hc_blocks = @import("tri_basic.zig").hc_blocks;

/// kernels.HC_PF_RB: hc_mix_pf's rows a program (TF_DS_HC_PF_RB is unset in the served build).
pub const hc_pf_rb = 8;

/// kernels.HC_RB: _hc_mix_part's rows a program for windows of 1 to 8 rows.
const hc_rb = [_]usize{ 1, 2, 3, 2, 3, 2, 4, 4 };

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

/// _hc_rb: _hc_mix_part's rows a program (switch "hc_rb" on and TF_DS_HC_RB unset in the served build).
fn hcRb(rows: usize) usize {
    if (rows >= 1 and rows <= hc_rb.len) return hc_rb[rows - 1];
    return if (rows <= 12) 4 else 8;
}

/// hc_defer_on: whether hc_pre2 takes `sink` (switches "hc_defer" and "hc_split" on in the served build).
pub fn hcDeferOn(d: usize) bool {
    return d % 1024 == 0;
}

/// hc_dots_on: whether a posted hc_pre2 with `sink` takes its mixes off the main stream (switch "hc_dots" on, served).
pub fn hcDotsOn(d: usize) bool {
    return hcDeferOn(d);
}

/// hc_pf2_ok: whether hc_mix_pf takes streams of width d (a K block within one stream, of whole 128-column tiles).
pub fn hcPf2Ok(d: usize) bool {
    const kb = 4 * d / hc_blocks;
    return (4 * d) % hc_blocks == 0 and hc_blocks % 4 == 0 and kb > 0 and d % kb == 0 and kb % 128 == 0;
}

/// The previous sublayer's post to fuse in (Python's gathered, h_out): partials [world, R, D] fp32 (or bf16 when
/// `g_bf16 = true`, Phase 3A decode BF16 gather), into h_out (not h).
pub const Posted = struct { gathered: u64, world: usize, h_out: u64, g_bf16: bool = false };

/// hc_pre2's `sink` (only if hcDeferOn(d)): a side stream and the event forking it; the caller joins it (rounds.py).
pub const Sink = struct { s: gpu.Stream, fork: gpu.Event };

/// TF_DS_HC_INLINE=1 (set by Model.open before its plan text): round mixes take hcPre2 without sink, 2 launches a site.
pub var inline_mix = false;

/// The engine's variable for inline_mix.
pub const inline_env = "TF_DS_HC_INLINE";

/// inline_mix's value from TF_DS_HC_INLINE: unset or "0" off, "1" on, anything else refused.
pub fn inlineSetting(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadSetting;
}

/// sink.wait_stream(current stream): a Tri on the side stream after the work queued so far; no PDL (no _pdl() there).
fn sinkTri(t: Tri, sk: Sink) !Tri {
    if (t.log == null) {
        try sk.fork.record(t.stream);
        try sk.s.wait(sk.fork);
    }
    var st = t;
    st.stream = sk.s;
    st.pdl = false;
    return st;
}

/// t.run with `rows` appended as an i32 argument.
fn runRows(t: Tri, name: []const u8, grid: [3]u32, args: []const aot.Arg, consts: []const aot.Const, rows: usize) !void {
    var a: [16]aot.Arg = undefined;
    @memcpy(a[0..args.len], args);
    a[args.len] = aot.int("rows", @intCast(rows));
    return t.run(name, grid, a[0 .. args.len + 1], consts);
}

/// The arguments _hc_finish, _hc_finish_u and _hc_finish_s share: the streams x [R, 4, D] bf16 to collapse and norm.
fn finishArgs(x: u64, part: u64, base: u64, scale: u64, pre_in: u64, norm_w: u64, out: u64, pre_out: u64, post: u64, comb: u64, eps: f32, hc_eps: f32) [12]aot.Arg {
    return .{
        p("X", "*bf16", x),           p("PART", "*fp32", part), p("BASE", "*fp32", base), p("SCALE", "*fp32", scale),
        p("PRE_IN", "*fp32", pre_in), p("NW", "*bf16", norm_w), p("OUT", "*bf16", out),   p("PRE_OUT", "*fp32", pre_out),
        p("POST", "*fp32", post),     p("COMB", "*fp32", comb), aot.float("eps", eps),    aot.float("hc_eps", hc_eps),
    };
}

/// _hc_mix_part: the mixes' partial dots of the streams x, or with `posted` of the post of x written to its h_out.
fn mixPart(t: Tri, x: u64, posted: ?Posted, post: u64, comb: u64, fn_w: u64, part: u64, rows: usize, d: usize) !void {
    if (t.aux) |ax| if (ax.hc_mix_dec) |f| if (d == tri_aux.hc_d and hc_blocks == tri_aux.hc_nb and rows >= 1 and rows <= tri_aux.hc_dec_max_rows and (x | fn_w) % 16 == 0 and (if (posted) |ps| ps.world <= 2 and (ps.h_out | ps.gathered) % 16 == 0 else true)) {
        var a: tri_aux.HcMixArgs = .{ .x = x, .xo = x, .g = x, .post = part, .comb = part, .@"fn" = fn_w, .part = part, .rs = 0, .rows = @intCast(rows), .world = 1, .flags = 0 };
        if (posted) |ps| {
            std.debug.assert(ps.h_out != x);
            const fl: i32 = 1 | (if (ps.g_bf16) @as(i32, 2) else 0);
            a = .{ .x = x, .xo = ps.h_out, .g = ps.gathered, .post = post, .comb = comb, .@"fn" = fn_w, .part = part, .rs = @intCast(rows * d), .rows = @intCast(rows), .world = @intCast(ps.world), .flags = fl };
        }
        return t.runHipBlock("aux.hc_mix_dec", f, tri_aux.hcDecGrid(rows), tri_aux.hc_dec_block, a);
    };
    if (posted) |ps| if (ps.g_bf16) return error.MissingKernel;
    const rb = hcRb(rows);
    const grid: [3]u32 = .{ tri.cdiv(rows, rb), hc_blocks, 3 };
    const consts = [_]aot.Const{ ci("WIDE", 4 * d), ci("D", d), ci("NB", hc_blocks), ci("SUB", 128), ci("MB", 8), ci("RB", rb), t.pdlConst() };
    // with the post, XPF: switch "hc_xpf" on in the served build
    if (posted) |ps| return runRows(t, "_hc_mix_part", grid, &.{
        p("X", "*bf16", x),       p("XO", "*bf16", ps.h_out), p("G", "*fp32", ps.gathered), aot.int("RS", @intCast(rows * d)),
        p("POST", "*fp32", post), p("COMB", "*fp32", comb),   p("FN", "*fp32", fn_w),       p("PART", "*fp32", part),
    }, &(consts ++ [_]aot.Const{ ci("WORLD", ps.world), ci("POSTED", 1), ci("XPF", 1) }), rows);
    try runRows(t, "_hc_mix_part", grid, &.{
        p("X", "*bf16", x),       p("XO", "*bf16", x),      p("G", "*bf16", x),     aot.int("RS", 0),
        p("POST", "*fp32", post), p("COMB", "*fp32", comb), p("FN", "*fp32", fn_w), p("PART", "*fp32", part),
    }, &(consts ++ [_]aot.Const{ ci("WORLD", 1), ci("POSTED", 0), ci("XPF", 0) }), rows);
}

/// _hc_finish_s (switch "hc_split" on, served): (r, 0) the Sinkhorn unless `deferred`, (r, 1) the collapse + RMSNorm.
/// Dispatches native HIP `aux.hc_finish_dec` (or fused `aux.hc_finish_dec_rot_q{1,2}` when `rot` is supplied) if bound.
fn finishSplitRot(t: Tri, x: u64, part: u64, base: u64, scale: u64, pre_in: u64, norm_w: u64, out: u64, pre_out: u64, post: u64, comb: u64, eps: f32, hc_eps: f32, iters: usize, deferred: bool, rot: ?FinishRot, rows: usize, d: usize) !bool {
    if (t.aux) |ax| if (d == tri_aux.hc_d and hc_blocks == tri_aux.hc_nb and iters >= 1 and (x | norm_w | out) % 16 == 0) {
        const fin: tri_aux.HcFinishArgs = .{
            .x = x, .part = part, .base = base, .scale = scale, .pre_in = pre_in, .nw = norm_w,
            .out = out, .pre_out = pre_out, .post = post, .comb = comb,
            .eps = eps, .hc_eps = hc_eps, .rows = @intCast(rows), .iters = @intCast(iters), .flags = @intFromBool(deferred),
        };
        const gy: u32 = if (deferred) 1 else 2;
        if (rot) |r| switch (r) {
            .q1 => |q| if (ax.hc_finish_dec_rot_q1) |kf| {
                try t.runHipBlock("aux.hc_finish_dec_rot_q1", kf, .{ u(rows), gy, 1 }, tri_aux.hc_finish_dec_block, tri_aux.HcFinishRotArgs{
                    .base = fin,
                    .sign_in1 = q.sign_in,
                    .act_i8_1 = q.act_i8,
                    .act_scale_1 = q.act_scale,
                    .act_sum_1 = q.act_sum,
                    .rot_flags = if (q.skip_out) 1 else 0,
                });
                return true;
            },
            .q2 => |q| if (ax.hc_finish_dec_rot_q2) |kf| {
                try t.runHipBlock("aux.hc_finish_dec_rot_q2", kf, .{ u(rows), gy, 1 }, tri_aux.hc_finish_dec_block, tri_aux.HcFinishRotArgs{
                    .base = fin,
                    .sign_in1 = q.sign_in1,
                    .act_i8_1 = q.act_i8_1,
                    .act_scale_1 = q.act_scale_1,
                    .sign_in2 = q.sign_in2,
                    .act_i8_2 = q.act_i8_2,
                    .act_scale_2 = q.act_scale_2,
                    .rot_flags = if (q.skip_out) 1 else 0,
                });
                return true;
            },
        };
        if (ax.hc_finish_dec) |kf| {
            try t.runHipBlock("aux.hc_finish_dec", kf, .{ u(rows), gy, 1 }, tri_aux.hc_finish_dec_block, fin);
            return false;
        }
    };
    // no rotated rows (switch "hc_rot" off in the served build): S0..H3 all `out`, NROT 0, RSPLIT 1
    const o = out;
    try t.run("_hc_finish_s", .{ u(rows), if (deferred) 1 else 2, 1 }, &(finishArgs(x, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps) ++ [_]aot.Arg{
        p("S0", "*bf16", o), p("H0", "*bf16", o), p("S1", "*bf16", o), p("H1", "*bf16", o),
        p("S2", "*bf16", o), p("H2", "*bf16", o), p("S3", "*bf16", o), p("H3", "*bf16", o),
    }), &.{ ci("D", d), ci("NB", hc_blocks), ci("ITERS", iters), ci("BLOCK", 1024), ci("NROT", 0), ci("RSPLIT", 1), ci("SINK", @intFromBool(!deferred)), t.pdlConst() });
    return false;
}

/// _hc_sinkhorn: the finish's Sinkhorn half (pre_out, post, comb from the mixes' partial sums), a program a row.
fn sinkhorn(t: Tri, part: u64, base: u64, scale: u64, pre_out: u64, post: u64, comb: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize) !void {
    if (t.aux) |ax| if (ax.hc_sinkhorn) |f| if (d == tri_aux.hc_d and hc_blocks == tri_aux.hc_nb and iters >= 1) {
        return t.runHipBlock("aux.hc_sinkhorn", f, .{ u(rows), 1, 1 }, tri_aux.hc_sinkhorn_block, tri_aux.HcFinishArgs{
            .x = 0, .part = part, .base = base, .scale = scale, .pre_in = 0, .nw = 0,
            .out = 0, .pre_out = pre_out, .post = post, .comb = comb,
            .eps = eps, .hc_eps = hc_eps, .rows = @intCast(rows), .iters = @intCast(iters), .flags = 0,
        });
    };
    try t.run("_hc_sinkhorn", .{ u(rows), 1, 1 }, &.{
        p("PART", "*fp32", part), p("BASE", "*fp32", base), p("SCALE", "*fp32", scale), p("PRE_OUT", "*fp32", pre_out),
        p("POST", "*fp32", post), p("COMB", "*fp32", comb), aot.float("eps", eps),      aot.float("hc_eps", hc_eps),
    }, &.{ ci("D", d), ci("NB", hc_blocks), ci("ITERS", iters) });
}

/// hc_pre2 with optional fused Block-128 rotated A8 output in `aux.hc_finish_dec_rot_q{1,2}`.
pub fn hcPre2Rot(t: Tri, h: u64, fn_w: u64, scale: u64, base: u64, pre_in: u64, norm_w: u64, eps: f32, hc_eps: f32, iters: usize, out: u64, pre_out: u64, post: u64, comb: u64, part: u64, posted: ?Posted, sink: ?Sink, rot: ?FinishRot, rows: usize, d: usize) !HcPrePfResult {
    if (posted) |ps| std.debug.assert(ps.h_out != h);
    if (sink != null and posted != null and hcDotsOn(d)) {
        // hc_dots: the post alone and the finish here, the mixes of the stored streams and the Sinkhorn on the side one
        const ps = posted.?;
        if (t.aux != null and t.aux.?.hc_post != null and d % 1024 == 0 and (h | ps.h_out | ps.gathered) % 16 == 0) {
            try t.runHipBlock("aux.hc_post", t.aux.?.hc_post.?, .{ u(rows), u(d / 1024), 1 }, tri_aux.hc_vec_block, tri_aux.HcPostArgs{
                .g = ps.gathered, .x = h, .xo = ps.h_out, .post = post, .comb = comb,
                .rs = @intCast(rows * d), .rows = @intCast(rows), .d = @intCast(d), .world = @intCast(ps.world),
                .flags = @intFromBool(ps.g_bf16),
            });
        } else {
            if (ps.g_bf16) return error.MissingKernel;
            try t.run("_hc_post_only", .{ u(rows), hc_blocks, 1 }, &.{
                p("X", "*bf16", h),       p("XO", "*bf16", ps.h_out), p("G", "*fp32", ps.gathered), aot.int("RS", @intCast(rows * d)),
                p("POST", "*fp32", post), p("COMB", "*fp32", comb),
            }, &.{ ci("WIDE", 4 * d), ci("D", d), ci("KB", 4 * d / hc_blocks), ci("WORLD", ps.world), t.pdlConst() });
        }
        const rotated = try finishSplitRot(t, ps.h_out, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps, iters, true, rot, rows, d);
        const st = try sinkTri(t, sink.?);
        try mixPart(st, ps.h_out, null, post, comb, fn_w, part, rows, d);
        try sinkhorn(st, part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d);
        return .{ .src = ps.h_out, .rotated = rotated };
    }
    if (d % 1024 != 0) return error.UnsupportedShape;
    try mixPart(t, h, posted, post, comb, fn_w, part, rows, d);
    const src = if (posted) |ps| ps.h_out else h;
    // the split finish (switch "hc_split" on in the served build); with `sink` its Sinkhorn half on the side stream
    if (sink) |sk| try sinkhorn(try sinkTri(t, sk), part, base, scale, pre_out, post, comb, eps, hc_eps, iters, rows, d);
    const rotated = try finishSplitRot(t, src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps, iters, sink != null, rot, rows, d);
    return .{ .src = src, .rotated = rotated };
}

/// hc_pre2: hc_pre's outputs for a decode window (the same bits), the last post fused in if `posted`; returns the src.
pub fn hcPre2(t: Tri, h: u64, fn_w: u64, scale: u64, base: u64, pre_in: u64, norm_w: u64, eps: f32, hc_eps: f32, iters: usize, out: u64, pre_out: u64, post: u64, comb: u64, part: u64, posted: ?Posted, sink: ?Sink, rows: usize, d: usize) !u64 {
    return (try hcPre2Rot(t, h, fn_w, scale, base, pre_in, norm_w, eps, hc_eps, iters, out, pre_out, post, comb, part, posted, sink, null, rows, d)).src;
}

/// hc_mix_pf: a prompt chunk's mixes' partial dots of h, or of the post written to h_out if `posted`; returns the src.
pub fn hcMixPf(t: Tri, h: u64, fn_w: u64, part: u64, posted: ?Posted, post: u64, comb: u64, rows: usize, d: usize) !u64 {
    const rb = @max(1, @min(hc_pf_rb, rows));
    const grid: [3]u32 = .{ tri.cdiv(rows, rb) * hc_blocks, 1, 1 };
    const consts = [_]aot.Const{ ci("WIDE", 4 * d), ci("D", d), ci("NB", hc_blocks), ci("SUB", 128), ci("MB", 8), ci("RB", rb) };
    if (posted) |ps| {
        std.debug.assert(ps.h_out != h);
        try runRows(t, "_hc_mix_pf", grid, &.{
            p("X", "*bf16", h),       p("XO", "*bf16", ps.h_out), p("G", "*fp32", ps.gathered), aot.int("RS", @intCast(rows * d)),
            p("POST", "*fp32", post), p("COMB", "*fp32", comb),   p("FN", "*fp32", fn_w),       p("PART", "*fp32", part),
        }, &(consts ++ [_]aot.Const{ ci("WORLD", ps.world), ci("POSTED", 1) }), rows);
        return ps.h_out;
    }
    // no post: h stands in for XO and G, part for POST and COMB (none of them read)
    try runRows(t, "_hc_mix_pf", grid, &.{
        p("X", "*bf16", h),       p("XO", "*bf16", h),      p("G", "*bf16", h),     aot.int("RS", 0),
        p("POST", "*fp32", part), p("COMB", "*fp32", part), p("FN", "*fp32", fn_w), p("PART", "*fp32", part),
    }, &(consts ++ [_]aot.Const{ ci("WORLD", 1), ci("POSTED", 0) }), rows);
    return h;
}

/// Optional Stage 5 Block-128 rotated A8 quantization fused directly into aux.hc_finish_c (0-bit exact).
pub const FinishRot = union(enum) {
    q1: struct { sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, skip_out: bool = false },
    q2: struct { sign_in1: u64, act_i8_1: u64, act_scale_1: u64, sign_in2: u64, act_i8_2: u64, act_scale_2: u64, skip_out: bool = false },
};

pub const HcPrePfResult = struct {
    src: u64,
    rotated: bool,
};

/// hc_pre_pf with optional fused Block-128 rotated A8 output in aux.hc_finish_c_rot_q{1,2}.
pub fn hcPrePfRot(t: Tri, h: u64, fn_w: u64, scale: u64, base: u64, pre_in: u64, norm_w: u64, eps: f32, hc_eps: f32, iters: usize, out: u64, pre_out: u64, post: u64, comb: u64, part: u64, posted: ?Posted, rot: ?FinishRot, rows: usize, d: usize) !HcPrePfResult {
    if (t.aux) |ax| if (ax.hc_mix_c != null and ax.hc_finish_c != null and d == tri_aux.hc_d and hc_blocks == tri_aux.hc_nb and iters >= 1 and (h | norm_w | out) % 16 == 0 and out != h and (if (posted) |ps| ps.world <= 2 and ps.h_out % 16 == 0 and out != ps.h_out else true)) {
        // Pack D2: compute exact pre-collapsed c = bf16(sum_s pre_in[s]*xo[s]) into `out` while xo[0..3] are in registers,
        // then run slim hc_finish_c (or Stage 5 fused hc_finish_c_rot_q{1,2}) reading 1 stream (out) instead of 4 streams (xo) (0-bit exact).
        var a: tri_aux.HcMixCArgs = .{ .x = h, .xo = h, .g = h, .post = part, .comb = part, .@"fn" = fn_w, .part = part, .pre_in = pre_in, .c_out = out, .rs = 0, .rows = @intCast(rows), .world = 1, .flags = 0 };
        const src = if (posted) |ps| blk: {
            std.debug.assert(ps.h_out != h);
            a = .{ .x = h, .xo = ps.h_out, .g = ps.gathered, .post = post, .comb = comb, .@"fn" = fn_w, .part = part, .pre_in = pre_in, .c_out = out, .rs = @intCast(rows * d), .rows = @intCast(rows), .world = @intCast(ps.world), .flags = 1 };
            break :blk ps.h_out;
        } else h;
        try t.runHip("aux.hc_mix_pf_c", ax.hc_mix_c.?, tri_aux.hcGrid(rows), a);
        const fin: tri_aux.HcFinishArgs = .{
            .x = src, .part = part, .base = base, .scale = scale, .pre_in = pre_in, .nw = norm_w,
            .out = out, .pre_out = pre_out, .post = post, .comb = comb,
            .eps = eps, .hc_eps = hc_eps, .rows = @intCast(rows), .iters = @intCast(iters), .flags = 0,
        };
        if (rot) |r| switch (r) {
            .q1 => |q| if (ax.hc_finish_c_rot_q1) |kf| {
                try t.runHipBlock("aux.hc_finish_c_rot_q1", kf, .{ u(rows), 1, 1 }, tri_aux.hc_finish_block, tri_aux.HcFinishRotArgs{
                    .base = fin,
                    .sign_in1 = q.sign_in,
                    .act_i8_1 = q.act_i8,
                    .act_scale_1 = q.act_scale,
                    .act_sum_1 = q.act_sum,
                    .rot_flags = if (q.skip_out) 1 else 0,
                });
                return .{ .src = src, .rotated = true };
            },
            .q2 => |q| if (ax.hc_finish_c_rot_q2) |kf| {
                try t.runHipBlock("aux.hc_finish_c_rot_q2", kf, .{ u(rows), 1, 1 }, tri_aux.hc_finish_block, tri_aux.HcFinishRotArgs{
                    .base = fin,
                    .sign_in1 = q.sign_in1,
                    .act_i8_1 = q.act_i8_1,
                    .act_scale_1 = q.act_scale_1,
                    .sign_in2 = q.sign_in2,
                    .act_i8_2 = q.act_i8_2,
                    .act_scale_2 = q.act_scale_2,
                    .rot_flags = if (q.skip_out) 1 else 0,
                });
                return .{ .src = src, .rotated = true };
            },
        };
        try t.runHipBlock("aux.hc_finish_c", ax.hc_finish_c.?, .{ u(rows), 1, 1 }, tri_aux.hc_finish_block, fin);
        return .{ .src = src, .rotated = false };
    };
    const src = try hcMixPf(t, h, fn_w, part, posted, post, comb, rows, d);
    try t.run("_hc_finish", .{ u(rows), 1, 1 }, &finishArgs(src, part, base, scale, pre_in, norm_w, out, pre_out, post, comb, eps, hc_eps), &.{ ci("D", d), ci("NB", hc_blocks), ci("ITERS", iters), ci("BLOCK", 1024) });
    return .{ .src = src, .rotated = false };
}

/// hc_pre_pf: hc_pre's outputs for a prompt chunk (the same bits): hcMixPf, then hc_pre's finish of what it returns.
pub fn hcPrePf(t: Tri, h: u64, fn_w: u64, scale: u64, base: u64, pre_in: u64, norm_w: u64, eps: f32, hc_eps: f32, iters: usize, out: u64, pre_out: u64, post: u64, comb: u64, part: u64, posted: ?Posted, rows: usize, d: usize) !u64 {
    return (try hcPrePfRot(t, h, fn_w, scale, base, pre_in, norm_w, eps, hc_eps, iters, out, pre_out, post, comb, part, posted, null, rows, d)).src;
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// A side stream for tests: never touched, as a logging Tri launches nothing.
const side: Sink = .{ .s = undefined, .fork = undefined };

/// Stand-ins for the inputs a checked launch does not show (16-aligned, apart from Case.ptr's addresses).
fn stand(i: u64) u64 {
    return 0x7e00_0000_0000 + 0x100 * i;
}

/// A recorded tensor's address, or stand-in `i` when the launch has no such tensor.
fn arg(c: Case, tensor: []const u8, i: u64) u64 {
    return if (c.has(tensor)) c.ptr(tensor) else stand(i);
}

/// The post a recorded mixes launch fuses in: G the gathered partials (fp32 [world, R, D]), XO h_out; null if G is h.
fn postedOf(c: Case) ?Posted {
    const g = c.v.get("tensors").?.object.get("G").?.array.items;
    if (!std.mem.eql(u8, g[0].string, "float32")) return null;
    return .{ .gathered = c.ptr("G"), .world = c.dim("G", 0), .h_out = c.ptr("XO") };
}

/// hcPre2 behind a recorded _hc_finish_s or _hc_sinkhorn launch, with a post or not (X is then h_out, or h).
fn finishCase(comptime posted: bool) *const fn (Tri, Case) anyerror!void {
    return struct {
        fn call(t: Tri, c: Case) !void {
            // the side stream shows only as SINK false (or the Sinkhorn kernel), the width only as D (no X)
            const sink: ?Sink = if (!c.hasConst("SINK") or c.constInt("SINK") == 0) side else null;
            const d: usize = if (c.has("X")) c.dim("X", 2) else @intCast(c.constInt("D"));
            const x = arg(c, "X", 0);
            const ps: ?Posted = if (posted) .{ .gathered = stand(1), .world = 2, .h_out = x } else null;
            const h = if (posted) stand(2) else x;
            _ = try hcPre2(t, h, stand(3), c.ptr("SCALE"), c.ptr("BASE"), arg(c, "PRE_IN", 4), arg(c, "NW", 5), c.float("eps"), c.float("hc_eps"), @intCast(c.constInt("ITERS")), arg(c, "OUT", 6), c.ptr("PRE_OUT"), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), ps, sink, c.dim("PRE_OUT", 0), d);
        }
    }.call;
}

test "hc_pre2's mixes launch as recorded: plain, posted, and hc_dots' on the side stream" {
    try tri.conform("_hc_mix_part", struct {
        fn call(t: Tri, c: Case) !void {
            const rows = c.dim("X", 0);
            const d = c.dim("X", 2);
            if (postedOf(c)) |ps| {
                // posted mixes on this stream: hc_pre2 had no side stream (dspark), else hc_dots takes them onto it
                _ = try hcPre2(t, c.ptr("X"), c.ptr("FN"), stand(0), stand(1), stand(2), stand(3), 1e-20, 1e-6, 20, stand(4), stand(5), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), ps, null, rows, d);
            } else if (t.pdl) {
                // the mixes of h (the same launch with a side stream or without)
                _ = try hcPre2(t, c.ptr("X"), c.ptr("FN"), stand(0), stand(1), stand(2), stand(3), 1e-20, 1e-6, 20, stand(4), stand(5), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), null, side, rows, d);
            } else {
                // no PDL, though served with it on: hc_dots' mixes of the stored streams (X is h_out), on the side one
                var tm = t;
                tm.pdl = true;
                _ = try hcPre2(tm, stand(6), c.ptr("FN"), stand(0), stand(1), stand(2), stand(3), 1e-20, 1e-6, 20, stand(4), stand(5), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), .{ .gathered = stand(7), .world = 2, .h_out = c.ptr("X") }, side, rows, d);
            }
        }
    }.call);
}

test "hc_pre2's split finish launches as recorded, with the post or without" {
    try tri.conform("_hc_finish_s", finishCase(false));
    try tri.conform("_hc_finish_s", finishCase(true));
}

test "hc_pre2's deferred Sinkhorn launches as recorded, with the post or without" {
    try tri.conform("_hc_sinkhorn", finishCase(false));
    try tri.conform("_hc_sinkhorn", finishCase(true));
}

test "hc_pre2's post alone (hc_dots) launches as recorded" {
    try tri.conform("_hc_post_only", struct {
        fn call(t: Tri, c: Case) !void {
            _ = try hcPre2(t, c.ptr("X"), stand(0), stand(1), stand(2), stand(3), stand(4), 1e-20, 1e-6, 20, stand(5), stand(6), c.ptr("POST"), c.ptr("COMB"), stand(7), postedOf(c).?, side, c.dim("X", 0), c.dim("X", 2));
        }
    }.call);
}

test "hc_mix_pf and hc_pre_pf launch as recorded" {
    try tri.conform("_hc_mix_pf", struct {
        fn call(t: Tri, c: Case) !void {
            try std.testing.expect(hcPf2Ok(c.dim("X", 2)));
            _ = try hcMixPf(t, c.ptr("X"), c.ptr("FN"), c.ptr("PART"), postedOf(c), c.ptr("POST"), c.ptr("COMB"), c.dim("X", 0), c.dim("X", 2));
        }
    }.call);
    try tri.conform("_hc_mix_pf", struct {
        fn call(t: Tri, c: Case) !void {
            _ = try hcPrePf(t, c.ptr("X"), c.ptr("FN"), stand(0), stand(1), stand(2), stand(3), 1e-20, 1e-6, 20, stand(4), stand(5), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), postedOf(c), c.dim("X", 0), c.dim("X", 2));
        }
    }.call);
    try tri.conform("_hc_finish", struct {
        fn call(t: Tri, c: Case) !void {
            // served, hc_pre_pf always has a post (model._hc_pf2 runs hc_pre without one): its finish's X is h_out
            const ps: Posted = .{ .gathered = stand(2), .world = 2, .h_out = c.ptr("X") };
            _ = try hcPrePf(t, stand(0), stand(1), c.ptr("SCALE"), c.ptr("BASE"), c.ptr("PRE_IN"), c.ptr("NW"), c.float("eps"), c.float("hc_eps"), @intCast(c.constInt("ITERS")), c.ptr("OUT"), c.ptr("PRE_OUT"), c.ptr("POST"), c.ptr("COMB"), c.ptr("PART"), ps, c.dim("X", 0), c.dim("X", 2));
        }
    }.call);
}

/// One argument a logged launch must have: the launch's index, the argument's name, its address.
const Wire = struct { usize, []const u8, u64 };

/// Checks the logged launches are `names` in order, each wired as `wires` says, then empties the log.
fn expectLog(log: *tri.Log, names: []const []const u8, wires: []const Wire) !void {
    defer {
        log.deinit();
        log.items = .empty;
    }
    try std.testing.expectEqual(names.len, log.items.items.len);
    for (names, log.items.items) |n, k| try std.testing.expectEqualStrings(n, k.name);
    for (wires) |w| {
        const got = for (log.items.items[w[0]].args) |a| {
            if (std.mem.eql(u8, a.name, w[1])) break a.value.ptr.addr;
        } else return error.TestUnexpectedResult;
        try std.testing.expectEqual(w[2], got);
    }
}

test "hc_pre2 and hc_pre_pf launch in kernels.py's order, each kernel on the streams kernels.py gives it" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const t: Tri = .{ .log = &log };
    const h = stand(1);
    const part = stand(2);
    const ps: Posted = .{ .gathered = stand(3), .world = 2, .h_out = stand(4) };
    const posted = [_]Wire{ .{ 0, "X", h }, .{ 0, "XO", ps.h_out }, .{ 0, "G", ps.gathered } };
    // hc_dots: the post and the finish of h_out here, then the mixes of h_out and the Sinkhorn on the side stream
    try std.testing.expectEqual(ps.h_out, try hcPre2(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, ps, side, 16, 5120));
    try expectLog(&log, &.{ "_hc_post_only", "_hc_finish_s", "_hc_mix_part", "_hc_sinkhorn" }, &(posted ++ [_]Wire{
        .{ 1, "X", ps.h_out }, .{ 2, "X", ps.h_out }, .{ 2, "XO", ps.h_out }, .{ 2, "G", ps.h_out }, .{ 3, "PART", part },
    }));
    // posted without a side stream (dspark): the posted mixes, then the finish of h_out with its Sinkhorn programs
    try std.testing.expectEqual(ps.h_out, try hcPre2(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, ps, null, 5, 5120));
    try expectLog(&log, &.{ "_hc_mix_part", "_hc_finish_s" }, &(posted ++ [_]Wire{.{ 1, "X", ps.h_out }}));
    // no post, a side stream: the mixes of h, the Sinkhorn on the side stream, then the finish of h
    try std.testing.expectEqual(h, try hcPre2(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, null, side, 16, 5120));
    try expectLog(&log, &.{ "_hc_mix_part", "_hc_sinkhorn", "_hc_finish_s" }, &.{ .{ 0, "X", h }, .{ 0, "XO", h }, .{ 0, "G", h }, .{ 1, "PART", part }, .{ 2, "X", h } });
    // a width off the 1024 grain is unsupported (D is always 5120 in dsv41)
    try std.testing.expectError(error.UnsupportedShape, hcPre2(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, null, side, 16, 2560));
    try std.testing.expectEqual(@as(usize, 0), log.items.items.len);
    // hc_pre_pf with the post: hc_mix_pf's posted dots, then hc_pre's finish of h_out
    try std.testing.expectEqual(ps.h_out, try hcPrePf(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, ps, 2048, 5120));
    try expectLog(&log, &.{ "_hc_mix_pf", "_hc_finish" }, &(posted ++ [_]Wire{.{ 1, "X", ps.h_out }}));
}

test "aux.hc_mix_dec and aux.hc_mix_pf_c/hc_finish_c dispatch cleanly and fall back on out-of-range shapes" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined;
    const aux: tri_aux.Aux = .{ .hc_mix_c = f, .hc_mix_dec = f, .hc_finish_c = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const h = stand(1);
    const part = stand(2);
    const ps: Posted = .{ .gathered = stand(3), .world = 2, .h_out = stand(4) };
    // mixPart decode R=16 and Par4 R=20 -> aux.hc_mix_dec; R=33 (> hc_dec_max_rows) -> _hc_mix_part
    try mixPart(t, h, ps, stand(6), stand(7), stand(5), part, 16, 5120);
    try mixPart(t, h, ps, stand(6), stand(7), stand(5), part, 20, 5120);
    try mixPart(t, h, null, stand(6), stand(7), stand(5), part, 33, 5120);
    // hcPrePf -> aux.hc_mix_pf_c + aux.hc_finish_c; wrong width -> Triton fallback
    try std.testing.expectEqual(ps.h_out, try hcPrePf(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, ps, 1024, 5120));
    try std.testing.expectEqual(h, try hcPrePf(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, null, 8, 2560));
    const it = log.items.items;
    try std.testing.expectEqualStrings("aux.hc_mix_dec", it[0].name);
    try std.testing.expectEqual(tri_aux.hcDecGrid(16), it[0].grid);
    try std.testing.expectEqual(@as(u32, tri_aux.hc_dec_block), it[0].block);
    try std.testing.expectEqualStrings("aux.hc_mix_dec", it[1].name);
    try std.testing.expectEqual(tri_aux.hcDecGrid(20), it[1].grid);
    try std.testing.expectEqualStrings("_hc_mix_part", it[2].name);
    try std.testing.expectEqualStrings("aux.hc_mix_pf_c", it[3].name);
    try std.testing.expectEqual(tri_aux.hcGrid(1024), it[3].grid);
    try std.testing.expectEqualStrings("aux.hc_finish_c", it[4].name);
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, it[4].grid);
    try std.testing.expectEqual(@as(u32, tri_aux.hc_finish_block), it[4].block);
    try std.testing.expectEqualStrings("_hc_mix_pf", it[5].name);
    try std.testing.expectEqualStrings("_hc_finish", it[6].name);
}

test "TF_DS_HC_INLINE: values 0 and 1 only, unset off" {
    try std.testing.expect(!try inlineSetting(null));
    try std.testing.expect(!try inlineSetting("0"));
    try std.testing.expect(try inlineSetting("1"));
    for ([_][]const u8{ "", "2", "true", "on", " 1", "01" }) |v| try std.testing.expectError(error.BadSetting, inlineSetting(v));
}

test "inline mixes (no sink): 2 launches a site at rows 1-16, posted or not, each its own kit variant" {
    const a = std.testing.allocator;
    var log: tri.Log = .{ .gpa = a };
    defer log.deinit();
    const t: Tri = .{ .log = &log, .pdl = true }; // served: PDL on
    const d = 5120;
    const h = stand(1);
    const part = stand(2);
    const ps: Posted = .{ .gathered = stand(3), .world = 2, .h_out = stand(4) };
    for (1..17) |rows| {
        for ([_]?Posted{ ps, null }) |posted| {
            // as round.zig mix hands it with tri_hc.inline_mix: the same arguments, no sink
            const src = try hcPre2(t, h, stand(5), stand(6), stand(7), stand(8), stand(9), 1e-20, 1e-6, 20, stand(10), stand(11), stand(12), stand(13), part, posted, null, rows, d);
            try std.testing.expectEqual(if (posted) |q| q.h_out else h, src);
            const it = log.items.items;
            try std.testing.expectEqual(@as(usize, 2), it.len);
            // strict: each launch resolves to a variant the kit holds (the fixtures t_cover checks the kit against)
            for (it) |k| if (!try tri.covered(a, k)) {
                std.debug.print("rows {d} posted {}: {s} has no variant\n", .{ rows, posted != null, k.name });
                return error.TestUnexpectedResult;
            };
            const rb = hcRb(rows);
            try std.testing.expectEqual([3]u32{ tri.cdiv(rows, rb), hc_blocks, 3 }, it[0].grid);
            try std.testing.expectEqual([3]u32{ u(rows), 2, 1 }, it[1].grid);
            const mix_consts = [_]struct { []const u8, i64 }{ .{ "POSTED", @intFromBool(posted != null) }, .{ "XPF", @intFromBool(posted != null) }, .{ "WORLD", if (posted != null) 2 else 1 }, .{ "RB", @intCast(rb) }, .{ "PDL", 1 } };
            for (mix_consts) |mc| try expectConst(it[0], mc[0], mc[1]);
            try expectConst(it[1], "SINK", 1);
            try expectConst(it[1], "PDL", 1);
            const x = src;
            try expectLog(&log, &.{ "_hc_mix_part", "_hc_finish_s" }, &.{
                .{ 0, "X", h },            .{ 0, "XO", x },           .{ 0, "G", if (posted) |q| q.gathered else h }, .{ 0, "FN", stand(5) },
                .{ 0, "PART", part },      .{ 0, "POST", stand(12) }, .{ 0, "COMB", stand(13) },                      .{ 1, "X", x },
                .{ 1, "PART", part },      .{ 1, "SCALE", stand(6) }, .{ 1, "BASE", stand(7) },                       .{ 1, "PRE_IN", stand(8) },
                .{ 1, "NW", stand(9) },    .{ 1, "OUT", stand(10) },  .{ 1, "PRE_OUT", stand(11) },                   .{ 1, "POST", stand(12) },
                .{ 1, "COMB", stand(13) },
            });
        }
    }
}

/// Checks launch `k` passes constexpr `name` as `v`.
fn expectConst(k: tri.Log.Kept, name: []const u8, v: i64) !void {
    for (k.consts) |c| if (std.mem.eql(u8, c.name, name)) return std.testing.expectEqual(@as(?i64, v), c.int);
    std.debug.print("{s}: constexpr {s} not passed\n", .{ k.name, name });
    return error.TestUnexpectedResult;
}
