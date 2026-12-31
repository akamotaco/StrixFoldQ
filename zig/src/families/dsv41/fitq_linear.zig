//! Native FITQ 2.0 Block-128 (`fq3p5`, `fq4`, `fq5`, `fq5p5`, `fq6`, `plain8`) linear launchers
//! for AMD gfx1151 (`fitq2_linear.hip`).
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
    // FITQ 2.0 Block-128 A8 + FP32 s_row kernels (fitq2_linear.hip)
    fq2_rot_q_b128: gpu.Function,
    fq2_rot_q2_b128: ?gpu.Function = null,
    fq2_rmsnorm_rot_q_b128: ?gpu.Function = null,
    fq2_woa_rot_q_b128: ?gpu.Function = null,
    fq2_woa_rot_q_b128_rope: ?gpu.Function = null,
    fq2_attn_merge_rope_rot_b128: ?gpu.Function = null,
    fq2_dec_fq3p5_f32: ?gpu.Function = null,
    fq2_dec_fq3p5_bf16: ?gpu.Function = null,
    fq2_dec_fq3p5_f16: ?gpu.Function = null,
    fq2_pre_fq3p5_f32: ?gpu.Function = null,
    fq2_pre_fq3p5_bf16: ?gpu.Function = null,
    fq2_dec_fq4_f32: ?gpu.Function = null,
    fq2_dec_m32_fq4_f32: ?gpu.Function = null,
    fq2_dec_m32_fq4_f16: ?gpu.Function = null,
    fq2_dec_fq4_bf16: ?gpu.Function = null,
    fq2_dec_fq4_f16: ?gpu.Function = null,
    fq2_pre_fq4_f32: ?gpu.Function = null,
    fq2_pre_fq4_bf16: ?gpu.Function = null,
    fq2_dec_fq5_f32: ?gpu.Function = null,
    fq2_dec_fq5_bf16: ?gpu.Function = null,
    fq2_dec_fq5_f16: ?gpu.Function = null,
    fq2_pre_fq5_f32: ?gpu.Function = null,
    fq2_pre_fq5_bf16: ?gpu.Function = null,
    fq2_dec_fq5p5_f32: ?gpu.Function = null,
    fq2_dec_fq5p5_bf16: ?gpu.Function = null,
    fq2_dec_fq5p5_f16: ?gpu.Function = null,
    fq2_pre_fq5p5_f32: ?gpu.Function = null,
    fq2_pre_fq5p5_bf16: ?gpu.Function = null,
    fq2_dec_fq6_f32: ?gpu.Function = null,
    fq2_dec_fq6_bf16: ?gpu.Function = null,
    fq2_dec_fq6_f16: ?gpu.Function = null,
    fq2_pre_fq6_f32: ?gpu.Function = null,
    fq2_pre_fq6_bf16: ?gpu.Function = null,
    fq2_dec_plain8_f32: ?gpu.Function = null,
    fq2_dec_plain8_bf16: ?gpu.Function = null,
    fq2_dec_plain8_f16: ?gpu.Function = null,
    fq2_pre_plain8_f32: ?gpu.Function = null,
    fq2_pre_plain8_bf16: ?gpu.Function = null,
    fq2_pre_plain8_pair2_bf16: ?gpu.Function = null,
    fq2_dec_fq3p5_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq3p5_bf16_rope: ?gpu.Function = null,
    fq2_dec_fq4_bf16_rope: ?gpu.Function = null,
    fq2_dec_m32_fq4_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq4_bf16_rope: ?gpu.Function = null,
    fq2_dec_fq5p5_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq5p5_bf16_rope: ?gpu.Function = null,
    fq2_dec_fq6_bf16_rope: ?gpu.Function = null,
    fq2_pre_fq6_bf16_rope: ?gpu.Function = null,
    fq2_dec_plain8_bf16_rope: ?gpu.Function = null,
    fq2_pre_plain8_bf16_rope: ?gpu.Function = null,
    fq2_woa_dec_fq3p5_bf16: ?gpu.Function = null,
    fq2_woa_pre_fq3p5_bf16: ?gpu.Function = null,
    fq2_woa_dec_fq4_bf16: ?gpu.Function = null,
    fq2_woa_dec_fq4_rot_q_b128: ?gpu.Function = null,
    fq2_woa_dec_m32_fq4_rot_q_b128: ?gpu.Function = null,
    fq2_woa_pre_fq4_bf16: ?gpu.Function = null,
    fq2_woa_dec_plain8_bf16: ?gpu.Function = null,
    fq2_woa_dec_plain8_rot_q_b128: ?gpu.Function = null,
    fq2_woa_pre_plain8_bf16: ?gpu.Function = null,
    fq2_head_fq4_f32: ?gpu.Function = null,
    fq2_head_fq5_f32: ?gpu.Function = null,
    fq2_head_fq6_f32: ?gpu.Function = null,
    fq2_head_plain8_f32: ?gpu.Function = null,
    fq2_head_plain8_m32_f32: ?gpu.Function = null,
    fq2_head_plain4_f32: ?gpu.Function = null,
    fq2_head_plain4_m32_f32: ?gpu.Function = null,
    fq2_pack_plain8_to_plain4: ?gpu.Function = null,
    fq2_dec_small2_fq4: ?gpu.Function = null,
    fq2_dec_small2_m32_fq4: ?gpu.Function = null,
    fq2_dec_small2_fq5: ?gpu.Function = null,
    fq2_dec_small2_plain8: ?gpu.Function = null,
    fq2_dec_small2_unrot2_fq4: ?gpu.Function = null,
    fq2_dec_small2_unrot2_fq5: ?gpu.Function = null,
    fq2_dec_small2_unrot2_plain8: ?gpu.Function = null,
    fq2_dec_small2_swiglu_rot_q_fq4: ?gpu.Function = null,
    fq2_unrot2_bf16: ?gpu.Function = null,
    fq2_unrot_swiglu_rot_q_b128: ?gpu.Function = null,
    fq2_pre128_fq3p5_f32: ?gpu.Function = null,
    fq2_pre128_fq3p5_bf16: ?gpu.Function = null,
    fq2_pre128_fq4_f32: ?gpu.Function = null,
    fq2_pre128_fq4_bf16: ?gpu.Function = null,
    fq2_pre128_fq5_f32: ?gpu.Function = null,
    fq2_pre128_fq5_bf16: ?gpu.Function = null,
    fq2_pre128_fq5p5_f32: ?gpu.Function = null,
    fq2_pre128_fq5p5_bf16: ?gpu.Function = null,
    fq2_pre128_fq6_f32: ?gpu.Function = null,
    fq2_pre128_fq6_bf16: ?gpu.Function = null,
    fq2_pre128_plain8_f32: ?gpu.Function = null,
    fq2_pre128_plain8_bf16: ?gpu.Function = null,
    fq2_pre128_plain8_pair2_bf16: ?gpu.Function = null,
    fq2_pre128_plain8_add_bf16: ?gpu.Function = null,
    fq2_pre128_fq3p5_bf16_rope: ?gpu.Function = null,
    fq2_pre128_fq4_bf16_rope: ?gpu.Function = null,
    fq2_pre128_fq5p5_bf16_rope: ?gpu.Function = null,
    fq2_pre128_fq6_bf16_rope: ?gpu.Function = null,
    fq2_pre128_plain8_bf16_rope: ?gpu.Function = null,
    fq2_woa_pre128_fq3p5_bf16: ?gpu.Function = null,
    fq2_woa_pre128_fq4_bf16: ?gpu.Function = null,
    fq2_woa_pre128_plain8_bf16: ?gpu.Function = null,
    fq2_woa_pre128_fq3p5_rot_q_b128: ?gpu.Function = null,
    fq2_woa_pre128_fq4_rot_q_b128: ?gpu.Function = null,
    fq2_woa_pre128_plain8_rot_q_b128: ?gpu.Function = null,
    fq2_shared_swiglu_rot_q_pre128_fq4: ?gpu.Function = null,
};

/// Maximum input width K supported by single-input Block-128 scratch (`4 * 4096 = 16384`, covers `mtp.0.main_proj` K=15360).
pub const max_k_dim: usize = 16384;

/// Scratch buffers for up to `cap` rows of activation rotation/quantization (up to 4 groups of K=4096
/// or 1 linear of K <= 16384 with Block-128 per-block scales/sums) and up to `x_rot_cap` rows for fused dual-output decode.
pub const Scratch = struct {
    cap: usize,
    x_rot_cap: usize,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    x_rot: u64,
    /// Persistent zero-initialized 256 B atomic arrival counter array for single-launch fused `dec_small2_*` epilogues
    /// (self-resetting on last arriving WG; 0 falls back cleanly to the 2-launch path).
    done_cnt: u64 = 0,

    pub fn sizes(cap: usize, x_rot_cap: usize) [4]usize {
        const slots = 4 * cap;
        return .{
            slots * 4096, // act_i8: 16384*cap B (covers 4 groups x 4096 AND 1 linear up to K=16384)
            slots * 32 * 4, // act_scale: 128*cap f32 (covers 4 groups x 32 b128 AND 1 linear up to 128 b128)
            slots * 32 * 4, // act_sum:   128*cap i32 (covers 4 groups x 32 b128 AND 1 linear up to 128 b128)
            x_rot_cap * 5120 * 4, // x_rot (fp32 [x_rot_cap, 5120] for pairSmallBf16 / sharedSwigluFusedWithIn)
        };
    }
};

/// Output element dtype for FITQ 2.0 decode linear launches.
pub const OutDType = enum { f32, bf16, f16 };

fn fq2DecF16Kernel(k: *const Kernels, kind: weights.FitqLinearKind, rows: usize) ?gpu.Function {
    if (rows > 16) {
        return if (rows <= 32 and kind == .fq4_b128) k.fq2_dec_m32_fq4_f16 else null;
    }
    return switch (kind) {
        .fq3p5_b128 => k.fq2_dec_fq3p5_f16,
        .fq4_b128 => k.fq2_dec_fq4_f16,
        .fq5_b128 => k.fq2_dec_fq5_f16,
        .fq5p5_b128 => k.fq2_dec_fq5p5_f16,
        .fq6_b128 => k.fq2_dec_fq6_f16,
        .plain8_b128 => k.fq2_dec_plain8_f16,
        .plain4_b128 => null,
    };
}

/// Whether `l` supports native FP16-output decode (`rows <= 16`, or `rows <= 32` for `fq4_b128`).
pub fn canDecF16(k: ?*const Kernels, l: weights.Linear, rows: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    return rows > 0 and fl.rot_out == 128 and fq2DecF16Kernel(fql, fl.kind, rows) != null;
}

fn fq2DecKernel(k: *const Kernels, kind: weights.FitqLinearKind, rot_out: u32, out_bf16: bool) ?gpu.Function {
    if (rot_out <= 1) {
        if (out_bf16) return null;
        return switch (kind) {
            .fq4_b128 => k.fq2_head_fq4_f32,
            .fq5_b128 => k.fq2_head_fq5_f32,
            .fq6_b128 => k.fq2_head_fq6_f32,
            .plain8_b128 => k.fq2_head_plain8_f32,
            .plain4_b128 => k.fq2_head_plain4_f32,
            else => null,
        };
    }
    return switch (kind) {
        .fq3p5_b128 => if (out_bf16) k.fq2_dec_fq3p5_bf16 else k.fq2_dec_fq3p5_f32,
        .fq4_b128 => if (out_bf16) k.fq2_dec_fq4_bf16 else k.fq2_dec_fq4_f32,
        .fq5_b128 => if (out_bf16) k.fq2_dec_fq5_bf16 else k.fq2_dec_fq5_f32,
        .fq5p5_b128 => if (out_bf16) k.fq2_dec_fq5p5_bf16 else k.fq2_dec_fq5p5_f32,
        .fq6_b128 => if (out_bf16) k.fq2_dec_fq6_bf16 else k.fq2_dec_fq6_f32,
        .plain8_b128 => if (out_bf16) k.fq2_dec_plain8_bf16 else k.fq2_dec_plain8_f32,
        .plain4_b128 => null,
    };
}

fn fq2PreKernel(k: *const Kernels, kind: weights.FitqLinearKind, out_bf16: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (out_bf16) k.fq2_pre_fq3p5_bf16 else k.fq2_pre_fq3p5_f32,
        .fq4_b128 => if (out_bf16) k.fq2_pre_fq4_bf16 else k.fq2_pre_fq4_f32,
        .fq5_b128 => if (out_bf16) k.fq2_pre_fq5_bf16 else k.fq2_pre_fq5_f32,
        .fq5p5_b128 => if (out_bf16) k.fq2_pre_fq5p5_bf16 else k.fq2_pre_fq5p5_f32,
        .fq6_b128 => if (out_bf16) k.fq2_pre_fq6_bf16 else k.fq2_pre_fq6_f32,
        .plain8_b128 => if (out_bf16) k.fq2_pre_plain8_bf16 else k.fq2_pre_plain8_f32,
        .plain4_b128 => null,
    };
}

fn fq2Pre128Kernel(k: *const Kernels, kind: weights.FitqLinearKind, out_bf16: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (out_bf16) k.fq2_pre128_fq3p5_bf16 else k.fq2_pre128_fq3p5_f32,
        .fq4_b128 => if (out_bf16) k.fq2_pre128_fq4_bf16 else k.fq2_pre128_fq4_f32,
        .fq5_b128 => if (out_bf16) k.fq2_pre128_fq5_bf16 else k.fq2_pre128_fq5_f32,
        .fq5p5_b128 => if (out_bf16) k.fq2_pre128_fq5p5_bf16 else k.fq2_pre128_fq5p5_f32,
        .fq6_b128 => if (out_bf16) k.fq2_pre128_fq6_bf16 else k.fq2_pre128_fq6_f32,
        .plain8_b128 => if (out_bf16) k.fq2_pre128_plain8_bf16 else k.fq2_pre128_plain8_f32,
        .plain4_b128 => null,
    };
}

fn fq2RopeKernel(k: *const Kernels, kind: weights.FitqLinearKind, is_decode: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (is_decode) k.fq2_dec_fq3p5_bf16_rope else k.fq2_pre_fq3p5_bf16_rope,
        .fq4_b128 => if (is_decode) k.fq2_dec_fq4_bf16_rope else k.fq2_pre_fq4_bf16_rope,
        .fq5p5_b128 => if (is_decode) k.fq2_dec_fq5p5_bf16_rope else k.fq2_pre_fq5p5_bf16_rope,
        .fq6_b128 => if (is_decode) k.fq2_dec_fq6_bf16_rope else k.fq2_pre_fq6_bf16_rope,
        .plain8_b128 => if (is_decode) k.fq2_dec_plain8_bf16_rope else k.fq2_pre_plain8_bf16_rope,
        else => null,
    };
}

fn fq2RopePre128Kernel(k: *const Kernels, kind: weights.FitqLinearKind) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => k.fq2_pre128_fq3p5_bf16_rope,
        .fq4_b128 => k.fq2_pre128_fq4_bf16_rope,
        .fq5p5_b128 => k.fq2_pre128_fq5p5_bf16_rope,
        .fq6_b128 => k.fq2_pre128_fq6_bf16_rope,
        .plain8_b128 => k.fq2_pre128_plain8_bf16_rope,
        else => null,
    };
}

fn fq2WoaKernel(k: *const Kernels, kind: weights.FitqLinearKind, is_decode: bool) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => if (is_decode) k.fq2_woa_dec_fq3p5_bf16 else k.fq2_woa_pre_fq3p5_bf16,
        .fq4_b128 => if (is_decode) k.fq2_woa_dec_fq4_bf16 else k.fq2_woa_pre_fq4_bf16,
        .plain8_b128 => if (is_decode) k.fq2_woa_dec_plain8_bf16 else k.fq2_woa_pre_plain8_bf16,
        else => null,
    };
}

fn fq2WoaWideKernel(k: *const Kernels, kind: weights.FitqLinearKind) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => k.fq2_woa_pre128_fq3p5_bf16,
        .fq4_b128 => k.fq2_woa_pre128_fq4_bf16,
        .plain8_b128 => k.fq2_woa_pre128_plain8_bf16,
        else => null,
    };
}

fn fq2WoaDecRotQKernel(k: *const Kernels, kind: weights.FitqLinearKind) ?gpu.Function {
    return switch (kind) {
        .fq4_b128 => k.fq2_woa_dec_fq4_rot_q_b128,
        .plain8_b128 => k.fq2_woa_dec_plain8_rot_q_b128,
        else => null,
    };
}

fn fq2WoaRotQKernel(k: *const Kernels, kind: weights.FitqLinearKind) ?gpu.Function {
    return switch (kind) {
        .fq3p5_b128 => k.fq2_woa_pre128_fq3p5_rot_q_b128,
        .fq4_b128 => k.fq2_woa_pre128_fq4_rot_q_b128,
        .plain8_b128 => k.fq2_woa_pre128_plain8_rot_q_b128,
        else => null,
    };
}

/// Whether `l` (`plain8_b128`) satisfies shape & kernel prerequisites for fused `gemmAddBf16`.
pub fn canGemmAddBf16Shape(k: ?*const Kernels, l: weights.Linear) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    return fl.kind == .plain8_b128 and fl.rot_in == 128 and fl.rot_out == 128 and
        l.k > 0 and l.k <= 5120 and l.k % 128 == 0 and
        l.n > 0 and l.n % 128 == 0 and
        fql.fq2_pre128_plain8_add_bf16 != null;
}

/// Whether `engram_wkv` peer half (`plain8_b128`) can run fused `gemmAddBf16` (skips `ekg_other` 100-200 MiB/rank + `add2_bf16`, 0-bit exact for M>64).
pub fn canGemmAddBf16(k: ?*const Kernels, l: weights.Linear, sc: Scratch, rows: usize) bool {
    return rows > 0 and rows <= sc.cap and canGemmAddBf16Shape(k, l);
}

/// Fused FITQ 2.0 `plain8_b128` GEMM + FP32 elementwise add -> BF16 (`bf16(add_src + x @ W^T)`).
pub fn gemmAddBf16(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    add_src: u64,
    out: u64,
    ldo: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    if (fl.kind != .plain8_b128 or fl.rot_in != 128 or fl.rot_out != 128 or
        rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0 or
        l.n == 0 or l.n % 128 != 0 or ldx < l.k or ldo < l.n or ldo % 4 != 0)
    {
        return error.UnsupportedShape;
    }
    const f = k.fq2_pre128_plain8_add_bf16 orelse return error.MissingKernel;
    try rotQuantB128(k, s, fl.sign_in, sc, x, ldx, rows, l.k);
    const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
    var a: gpu.Args = .{};
    a.add(fl.streams);
    a.add(fl.s_row);
    a.add(fl.out_signs);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(add_src);
    a.add(out);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i64, @intCast(ldo)));
    a.add(fl.unit);
    a.add(fl.c_shift);
    try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
}

/// On-the-fly startup quantizer: converts a `plain8_b128` LM head to a draft-only `plain4_b128` head (2x less bandwidth).
pub fn packPlain8ToPlain4(
    k: *const Kernels,
    s: gpu.Stream,
    src_streams: u64,
    src_s_row: u64,
    dst_streams: u64,
    dst_s_row: u64,
    n: usize,
    k_dim: usize,
) !void {
    if (n == 0 or k_dim == 0 or n % 16 != 0 or k_dim % 128 != 0) return error.UnsupportedShape;
    const f = k.fq2_pack_plain8_to_plain4 orelse return error.MissingKernel;
    var a: gpu.Args = .{};
    a.add(src_streams);
    a.add(src_s_row);
    a.add(dst_streams);
    a.add(dst_s_row);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(k_dim)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(n / 16) }, .block = .{ .x = 512 } }, s, &a);
}

fn packFq2Common(a: *gpu.Args, fl: weights.FitqLinear, sc: Scratch, y: u64) void {
    a.add(fl.streams);
    a.add(fl.s_row);
    a.add(fl.out_signs);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(y);
}

fn packWoaGroupPtrs(a: *gpu.Args, ws: []const weights.Linear, fl0: weights.FitqLinear) !void {
    var st: [4]u64 = @splat(fl0.streams);
    var sr: [4]u64 = @splat(fl0.s_row);
    var os: [4]u64 = @splat(fl0.out_signs);
    for (ws, 0..) |w, g| {
        const fl = w.fitq orelse return error.NotFitqLinear;
        st[g] = fl.streams;
        sr[g] = fl.s_row;
        os[g] = fl.out_signs;
    }
    for (st) |p| a.add(p);
    for (sr) |p| a.add(p);
    for (os) |p| a.add(p);
}

fn subScratchWob(sc: Scratch, buf_u: u64, rows: usize, uw: usize) Scratch {
    const i8_bytes = std.mem.alignForward(usize, rows * uw, 256);
    const sc_bytes = std.mem.alignForward(usize, rows * (uw / 128) * 4, 256);
    return .{
        .cap = sc.cap,
        .x_rot_cap = sc.x_rot_cap,
        .act_i8 = buf_u,
        .act_scale = buf_u + i8_bytes,
        .act_sum = buf_u + i8_bytes + sc_bytes,
        .x_rot = sc.x_rot,
        .done_cnt = sc.done_cnt,
    };
}

fn packWoaRotQArgs(a: *gpu.Args, ws: []const weights.Linear, fl0: weights.FitqLinear, flb: weights.FitqLinear, sc: Scratch, sc_wob: Scratch, rows: usize, uw: usize) !void {
    try packWoaGroupPtrs(a, ws, fl0);
    a.add(flb.sign_in);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(sc_wob.act_i8);
    a.add(sc_wob.act_scale);
    a.add(sc_wob.act_sum);
    a.add(@as(i32, @intCast(ws[0].n)));
    a.add(@as(i32, 4096));
    a.add(@as(i32, @intCast(ws.len)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(uw)));
    a.add(fl0.unit);
    a.add(fl0.c_shift);
}

fn launchFq2Out(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    fl: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_dt: OutDType,
    accumulate: bool,
) !void {
    if (out_dt == .f16) {
        if (accumulate or fl.rot_out != 128) return error.UnsupportedShape;
        const f = fq2DecF16Kernel(k, fl.kind, rows) orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        packFq2Common(&a, fl, sc, y);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        return;
    }
    const out_bf16 = out_dt == .bf16;
    // 1-pass up-to-32-row decode path for fq4 FP32 (Par4 draft R=17..32 wo_b/shared.w2 -> 8 KiB LDS, full CU occupancy).
    const dec_m32_fn: ?gpu.Function = if (rows > 16 and rows <= 32 and fl.rot_out == 128 and fl.kind == .fq4_b128 and !out_bf16)
        k.fq2_dec_m32_fq4_f32
    else
        null;
    if (rows <= 16 or fl.rot_out <= 1 or dec_m32_fn != null) {
        // 1-pass up-to-32-row LM head (reads weights ONCE for rows=9..32) for both plain8 (BN=64) and plain4 (BN=128).
        const head_m32_fn: ?gpu.Function = if (rows > 8 and fl.rot_out <= 1 and !out_bf16) switch (fl.kind) {
            .plain8_b128 => k.fq2_head_plain8_m32_f32,
            .plain4_b128 => k.fq2_head_plain4_m32_f32,
            else => null,
        } else null;
        const use_head_p8_m32 = head_m32_fn != null and fl.kind == .plain8_b128;
        const f = dec_m32_fn orelse head_m32_fn orelse (fq2DecKernel(k, fl.kind, fl.rot_out, out_bf16) orelse return error.MissingKernel);
        var a: gpu.Args = .{};
        packFq2Common(&a, fl, sc, y);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        const gx: u32 = if (use_head_p8_m32) (l.n / 64) else (l.n / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = gx }, .block = .{ .x = 512 } }, s, &a);
    } else {
        // Always prefer BM=128 (<=120 VGPR, 12w/SIMD, 32 KiB LDS) over BM=256 (192 VGPR, 8w/SIMD): 4.5-44% faster on gfx1151.
        const fn128 = if (rows > 64) fq2Pre128Kernel(k, fl.kind, out_bf16) else null;
        var a: gpu.Args = .{};
        packFq2Common(&a, fl, sc, y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        if (fn128) |f| {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const f = fq2PreKernel(k, fl.kind, out_bf16) orelse return error.MissingKernel;
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
        }
    }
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
    return launchFq2Out(k, s, l, fl, sc, y, ldy, rows, if (out_bf16) .bf16 else .f32, accumulate);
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
    if (rows > sc.cap or k_dim == 0 or k_dim > max_k_dim or k_dim % 128 != 0 or ldx < k_dim) {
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
    try gpu.launch.launch(k.fq2_rot_q_b128, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// Dual-sign_in Zero-LDS Block-128 input rotation + A8 quantization for `plain8` pairs (e.g. wq_a + wkv).
/// Reads BF16 `x` ONCE and packs two independent rotated A8+scale buffers inside `sc` (zero extra VRAM).
/// Returns the second `Scratch` view pointing at `(act_i8_2, act_scale_2)`.
pub fn rotQuant2B128(
    k: *const Kernels,
    s: gpu.Stream,
    sign_in1: u64,
    sign_in2: u64,
    sc: Scratch,
    x: u64,
    ldx: usize,
    rows: usize,
    k_dim: usize,
) !Scratch {
    if (rows == 0) return sc;
    if (rows > sc.cap or k_dim == 0 or k_dim > 5120 or k_dim % 128 != 0 or ldx < k_dim) {
        return error.UnsupportedShape;
    }
    const f = k.fq2_rot_q2_b128 orelse return error.MissingKernel;
    const i8_off = std.mem.alignForward(usize, rows * k_dim, 256);
    const sc_off = std.mem.alignForward(usize, rows * (k_dim / 128) * 4, 256);
    const act_i8_2 = sc.act_i8 + i8_off;
    const act_scale_2 = sc.act_scale + sc_off;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(sign_in1);
    a.add(sign_in2);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(act_i8_2);
    a.add(act_scale_2);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(k_dim)));
    a.add(@as(i64, @intCast(ldx)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    return .{
        .cap = sc.cap,
        .x_rot_cap = sc.x_rot_cap,
        .act_i8 = act_i8_2,
        .act_scale = act_scale_2,
        .act_sum = sc.act_sum,
        .x_rot = sc.x_rot,
        .done_cnt = sc.done_cnt,
    };
}

/// Whether two prefill `plain8_b128` BF16 linears (e.g. `wq_a + wkv` for `rows > 16`) can fuse into 1 launch (0-bit exact).
pub fn canPairPrePlain8Bf16(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear, sc: Scratch, rows: usize) bool {
    const fql = k orelse return false;
    if (rows <= 16 or rows > sc.cap) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    if (fl1.kind != .plain8_b128 or fl2.kind != .plain8_b128) return false;
    if (fl1.rot_in != 128 or fl2.rot_in != 128 or fl1.rot_out != 128 or fl2.rot_out != 128) return false;
    if (l1.k != l2.k or l1.k == 0 or l1.k > max_k_dim or l1.k % 128 != 0) return false;
    if (l1.n == 0 or l2.n == 0 or l1.n % 128 != 0 or l2.n % 128 != 0) return false;
    return if (rows > 64) fql.fq2_pre128_plain8_pair2_bf16 != null else fql.fq2_pre_plain8_pair2_bf16 != null;
}

/// Fused single-launch prefill `plain8_b128` BF16 pair (`wq_a + wkv`) assuming `sc` / `sc2` are pre-rotated (0-bit exact).
pub fn pairPrePlain8Bf16PreRotated(
    k: *const Kernels,
    s: gpu.Stream,
    l1: weights.Linear,
    l2: weights.Linear,
    sc: Scratch,
    sc2: Scratch,
    out1: u64,
    ldo1: usize,
    out2: u64,
    ldo2: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl1 = l1.fitq orelse return error.NotFitqLinear;
    const fl2 = l2.fitq orelse return error.NotFitqLinear;
    if (rows <= 16 or rows > sc.cap or fl1.kind != .plain8_b128 or fl2.kind != .plain8_b128 or
        fl1.rot_out != 128 or fl2.rot_out != 128 or l1.k != l2.k or l1.k == 0 or l1.k > max_k_dim or l1.k % 128 != 0 or
        l1.n == 0 or l2.n == 0 or l1.n % 128 != 0 or l2.n % 128 != 0 or
        ldo1 < l1.n or ldo2 < l2.n or ldo1 % 4 != 0 or ldo2 % 4 != 0)
    {
        return error.UnsupportedShape;
    }
    var a: gpu.Args = .{};
    a.add(fl1.streams);
    a.add(fl1.s_row);
    a.add(fl1.out_signs);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(out1);
    a.add(fl2.streams);
    a.add(fl2.s_row);
    a.add(fl2.out_signs);
    a.add(sc2.act_i8);
    a.add(sc2.act_scale);
    a.add(out2);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l1.n)));
    a.add(@as(i32, @intCast(l2.n)));
    a.add(@as(i32, @intCast(l1.k)));
    a.add(@as(i64, @intCast(ldo1)));
    a.add(@as(i64, @intCast(ldo2)));
    a.add(fl1.unit);
    a.add(fl2.unit);
    if (rows > 64) {
        const f = k.fq2_pre128_plain8_pair2_bf16 orelse return error.MissingKernel;
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * ((l1.n + l2.n) / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const f = k.fq2_pre_plain8_pair2_bf16 orelse return error.MissingKernel;
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * ((l1.n + l2.n) / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
    }
}

/// Whether `l1` and `l2` are both `plain8_b128` linears sharing `K` that can fuse input reads via `rotQuant2B128`.
pub fn canPairRotPlain8(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear, sc: Scratch, rows: usize) bool {
    const fql = k orelse return false;
    if (fql.fq2_rot_q2_b128 == null or rows == 0 or rows > sc.cap) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    return fl1.kind == .plain8_b128 and fl2.kind == .plain8_b128 and
        fl1.rot_in == 128 and fl2.rot_in == 128 and
        l1.k == l2.k and l1.k > 0 and l1.k <= 5120 and l1.k % 128 == 0;
}

/// Whether `l1` and `l2` are both FITQ 2.0 Block-128 linears sharing identical input `sign_in` & `K`.
pub fn canShareRotB128(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear) bool {
    if (k == null) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    return fl1.rot_in == 128 and fl2.rot_in == 128 and
        l1.k == l2.k and l1.k > 0 and l1.k <= max_k_dim and l1.k % 128 == 0 and
        fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash;
}

/// Whether `q_norm + wq_b` can use the fused RMSNorm + Block-128 rot+A8 quant path (`rmsnormRot256` + `linearPreRotated`).
pub fn canFuseRmsnormRot256(k: ?*const Kernels, l: weights.Linear, d: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    return fql.fq2_rmsnorm_rot_q_b128 != null and fl.rot_in == 128 and
        l.k == d and d > 0 and d <= 5120 and d % 128 == 0;
}

fn woaGroupMatch(ws: []const weights.Linear) ?weights.FitqLinear {
    if (ws.len == 0 or ws.len > 4) return null;
    const fl0 = ws[0].fitq orelse return null;
    const n_group = ws[0].n;
    if (ws[0].k != 4096 or fl0.rot_in != 128 or fl0.rot_out != 128 or n_group == 0 or n_group % 128 != 0) {
        return null;
    }
    for (ws[1..]) |w| {
        const fl = w.fitq orelse return null;
        if (fl.kind != fl0.kind or w.k != 4096 or w.n != n_group or fl.rot_in != 128 or fl.rot_out != 128 or
            fl.unit != fl0.unit or fl.c_shift != fl0.c_shift or fl.sign_in_hash != fl0.sign_in_hash)
        {
            return null;
        }
    }
    return fl0;
}

/// Whether `sparseAttn(splits) + ropeHeads(inv) + wo_a` can fuse merge + inv-RoPE + Block-128 rot+quant (`woaFromAttnParts`).
pub fn canFuseWoaAttnParts(k: ?*const Kernels, ws: []const weights.Linear, rows: usize, h: usize, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (ws.len != 4 or rows == 0 or rows > 24 or h != 32 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = woaGroupMatch(ws) orelse return false;
    const woa_ok = if (rows <= 16) fq2WoaKernel(fql, fl0.kind, true) != null else fq2WoaKernel(fql, fl0.kind, false) != null;
    return fql.fq2_attn_merge_rope_rot_b128 != null and woa_ok;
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
    return fq2RopeKernel(fql, fl.kind, true) != null and l.k > 0 and l.k <= 5120 and l.k % 128 == 0;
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
    return fq2RopeKernel(fql, fl.kind, false) != null and l.k > 0 and l.k <= 5120 and l.k % 128 == 0;
}

/// Whether prefill `ropeHeads(inv) + wo_a` can fuse inverse RoPE into `fq2_woa_rot_q_b128_rope`.
pub fn canFuseWoaInvRope(k: ?*const Kernels, ws: []const weights.Linear, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (ws.len == 0 or ws.len > 4 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = woaGroupMatch(ws) orelse return false;
    return fql.fq2_woa_rot_q_b128_rope != null and
        fq2WoaKernel(fql, fl0.kind, true) != null and fq2WoaKernel(fql, fl0.kind, false) != null;
}

/// FITQ 2.0 Block-128 decode or prefill -> BF16 with fused forward RoPE (assumes `sc.act_*` pre-rotated).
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
    const rope_m32_fn: ?gpu.Function = if (rows > 16 and rows <= 32 and fl.kind == .fq4_b128)
        k.fq2_dec_m32_fq4_bf16_rope
    else
        null;
    if (rows <= 16 or rope_m32_fn != null) {
        const f = rope_m32_fn orelse (fq2RopeKernel(k, fl.kind, true) orelse return error.MissingKernel);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(rd)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const fn128 = if (rows > 64) fq2RopePre128Kernel(k, fl.kind) else null;
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rd)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (fn128) |f| {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const f = fq2RopeKernel(k, fl.kind, false) orelse return error.MissingKernel;
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
        }
    }
}

/// Fused RMSNorm + Block-128 input rotation + A8 quantization (writes BF16 `out_norm` when non-zero AND `sc.act_*`).
/// Passing `out_norm == 0` skips the dead BF16 write while preserving 0-bit identical BF16-rounded input to Block-128 rotation.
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
    if (fl.rot_in != 128 or rows > sc.cap or l.k == 0 or l.k > 5120 or l.k % 128 != 0) return error.UnsupportedShape;
    const f = k.fq2_rmsnorm_rot_q_b128 orelse return error.MissingKernel;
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

/// Runs a FITQ 2.0 linear with explicit `OutDType` (`.f32`, `.bf16`, or Phase 3A decode `.f16`) assuming `sc.act_*` pre-rotated.
pub fn linearPreRotatedOut(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_dt: OutDType,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    const is_16 = out_dt != .f32;
    if (rows > sc.cap or l.k == 0 or l.k > max_k_dim or l.k % 128 != 0 or l.n == 0 or l.n % 128 != 0 or ldy < l.n or (is_16 and ldy % 4 != 0) or (fl.rot_out != 128 and fl.rot_out != 1) or (is_16 and accumulate)) {
        return error.UnsupportedShape;
    }
    return launchFq2Out(k, s, l, fl, sc, y, ldy, rows, out_dt, accumulate);
}

/// Runs a FITQ 2.0 linear assuming `sc.act_i8/scale/sum` was already populated (e.g. by `rmsnormRot256` or `rotQuantB128`).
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
    return linearPreRotatedOut(k, s, l, sc, y, ldy, rows, if (out_bf16) .bf16 else .f32, accumulate);
}

/// Runs a single FITQ 2.0 Block-128 linear with explicit `OutDType` on `rows` BF16 input rows.
pub fn linearOut(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    y: u64,
    ldy: usize,
    rows: usize,
    out_dt: OutDType,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    const is_16 = out_dt != .f32;
    if (rows > sc.cap or l.k == 0 or l.k > max_k_dim or l.k % 128 != 0 or fl.rot_in != 128 or l.n == 0 or l.n % 128 != 0 or ldx < l.k or ldy < l.n or (is_16 and ldy % 4 != 0) or (fl.rot_out != 128 and fl.rot_out != 1) or (is_16 and accumulate)) {
        return error.UnsupportedShape;
    }
    try rotQuantB128(k, s, fl.sign_in, sc, x, ldx, rows, l.k);
    try launchFq2Out(k, s, l, fl, sc, y, ldy, rows, out_dt, accumulate);
}

/// Runs a single FITQ 2.0 Block-128 linear on `rows` BF16 input rows.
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
    return linearOut(k, s, l, sc, x, ldx, y, ldy, rows, if (out_bf16) .bf16 else .f32, accumulate);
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
    var a: gpu.Args = .{};
    try packWoaGroupPtrs(&a, ws, fl0);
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
    if (rows <= 16) {
        const f = fq2WoaKernel(k, fl0.kind, true) orelse return error.MissingKernel;
        try gpu.launch.launch(f, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows > 64 and fq2WoaWideKernel(k, fl0.kind) != null) {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (n_group / 128);
        try gpu.launch.launch(fq2WoaWideKernel(k, fl0.kind).?, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const f = fq2WoaKernel(k, fl0.kind, false) orelse return error.MissingKernel;
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (n_group / 128);
        try gpu.launch.launch(f, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
    }
}

fn validateWoa(ws: []const weights.Linear, sc: Scratch, rows: usize, ldy: usize) !weights.FitqLinear {
    if (ws.len == 0 or ws.len > 4 or rows > sc.cap) return error.UnsupportedShape;
    _ = ws[0].fitq orelse return error.NotFitqLinear;
    const n_group = ws[0].n;
    if (ldy < ws.len * n_group or ldy % 4 != 0) return error.UnsupportedShape;
    for (ws[1..]) |w| {
        if (w.fitq == null) return error.NotFitqLinear;
    }
    return woaGroupMatch(ws) orelse return error.UnsupportedShape;
}

/// Whether decode (`rows <= 24`) can fuse `attn_merge_rope_rot_b128 -> woa_dec_*_rot_q_b128 (into buf_u) -> wo_b`,
/// eliminating `rd.u`/`dr.u` BF16 roundtrip + `fq2_rot_q_b128(wo_b)` (-40 launches/round, -9/draft pass).
pub fn canFuseWoaWobDecOut(
    k: ?*const Kernels,
    ws: []const weights.Linear,
    wob: weights.Linear,
    sc: Scratch,
    rows: usize,
    h: usize,
    hd: usize,
    rd: usize,
    out_dt: OutDType,
) bool {
    const fql = k orelse return false;
    if (rows == 0 or rows > 24 or rows > sc.cap or ws.len != 4 or h != 32 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = woaGroupMatch(ws) orelse return false;
    const flb = wob.fitq orelse return false;
    if (fql.fq2_attn_merge_rope_rot_b128 == null) return false;
    const woa_ok = if (rows <= 16) fq2WoaDecRotQKernel(fql, fl0.kind) != null else (fq2WoaRotQKernel(fql, fl0.kind) != null or fq2WoaDecRotQKernel(fql, fl0.kind) != null);
    if (!woa_ok) return false;
    const wob_ok = switch (out_dt) {
        .f16 => flb.rot_out == 128 and fq2DecF16Kernel(fql, flb.kind, rows) != null,
        .bf16 => if (rows <= 16) fq2DecKernel(fql, flb.kind, flb.rot_out, true) != null else fq2PreKernel(fql, flb.kind, true) != null,
        .f32 => if (rows <= 16)
            fq2DecKernel(fql, flb.kind, flb.rot_out, false) != null
        else
            ((rows <= 32 and flb.rot_out == 128 and flb.kind == .fq4_b128 and fql.fq2_dec_m32_fq4_f32 != null) or fq2PreKernel(fql, flb.kind, false) != null),
    };
    if (!wob_ok) return false;
    const uw = ws.len * ws[0].n;
    if (wob.k != uw or wob.n == 0 or wob.n % 128 != 0 or flb.rot_in != 128 or flb.rot_out != 128) return false;
    _ = validateWoa(ws, sc, rows, uw) catch return false;
    const i8_bytes = std.mem.alignForward(usize, rows * uw, 256);
    const sc_bytes = std.mem.alignForward(usize, rows * (uw / 128) * 4, 256);
    return i8_bytes + 2 * sc_bytes <= rows * uw * 2;
}

pub fn canFuseWoaWobDec(
    k: ?*const Kernels,
    ws: []const weights.Linear,
    wob: weights.Linear,
    sc: Scratch,
    rows: usize,
    h: usize,
    hd: usize,
    rd: usize,
) bool {
    return canFuseWoaWobDecOut(k, ws, wob, sc, rows, h, hd, rd, .f32);
}

/// Fused decode attention output projection (FP32, BF16, or Phase 3A FP16 `out`):
/// attn_merge_rope_rot_b128 -> woa_dec_*_rot_q_b128 (writing wo_b's Block-128 A8 into `buf_u`) -> wo_b (fq2_dec/pre).
pub fn woaWobDecFromAttnPartsOut(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    wob: weights.Linear,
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
    buf_u: u64,
    out: u64,
    ldo: usize,
    rows: usize,
    out_dt: OutDType,
) !void {
    if (rows == 0 or ws.len == 0) return;
    if (ws.len != 4 or splits == 0 or splits > 8 or rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
    const n_group: u32 = @intCast(ws[0].n);
    const uw: usize = ws.len * ws[0].n;
    const fl0 = try validateWoa(ws, sc, rows, uw);
    const flb = wob.fitq orelse return error.NotFitqLinear;
    if (wob.k != uw) return error.UnsupportedShape;

    const f_merge = k.fq2_attn_merge_rope_rot_b128 orelse return error.MissingKernel;
    // For rows > 16 (Par4 draft R=20), prefer 1-pass M<=32 decode kernel (8 KiB LDS, full CU occupancy) over BM=128 prefill.
    const woa_m32_fn: ?gpu.Function = if (rows > 16 and rows <= 32 and fl0.kind == .fq4_b128)
        k.fq2_woa_dec_m32_fq4_rot_q_b128
    else
        null;
    const f_woa = woa_m32_fn orelse
        (if (rows > 16) fq2WoaRotQKernel(k, fl0.kind) else null) orelse
        (fq2WoaDecRotQKernel(k, fl0.kind) orelse return error.MissingKernel);
    {
        var a: gpu.Args = .{};
        a.add(AttnRot1024Args{
            .pm = pm, .pl = pl, .po = po, .sink = sink, .cos_t = cos_t, .sin_t = sin_t, .pos = pos,
            .sign_in = fl0.sign_in, .act_i8 = sc.act_i8, .act_scale = sc.act_scale, .act_sum = sc.act_sum,
            .rows = @intCast(rows), .groups = @intCast(ws.len), .splits = @intCast(splits), .rd = @intCast(rd),
        });
        try gpu.launch.launch(f_merge, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len * 4) }, .block = .{ .x = 256 } }, s, &a);
    }

    const sc_wob = subScratchWob(sc, buf_u, rows, uw);
    {
        var a: gpu.Args = .{};
        try packWoaRotQArgs(&a, ws, fl0, flb, sc, sc_wob, rows, uw);
        try gpu.launch.launch(f_woa, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    }

    try launchFq2Out(k, s, wob, flb, sc_wob, out, ldo, rows, out_dt, false);
}

pub fn woaWobDecFromAttnParts(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    wob: weights.Linear,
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
    buf_u: u64,
    out: u64,
    ldo: usize,
    rows: usize,
) !void {
    return woaWobDecFromAttnPartsOut(k, s, ws, wob, sc, pm, pl, po, sink, cos_t, sin_t, pos, splits, rd, buf_u, out, ldo, rows, .f32);
}

/// Fused sparse-attn split merge + inverse RoPE + Block-128 rot+A8 quant + FITQ 2.0 wo_a decode projection.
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
    const f = k.fq2_attn_merge_rope_rot_b128 orelse return error.MissingKernel;
    var a: gpu.Args = .{};
    a.add(AttnRot1024Args{
        .pm = pm, .pl = pl, .po = po, .sink = sink, .cos_t = cos_t, .sin_t = sin_t, .pos = pos,
        .sign_in = fl0.sign_in, .act_i8 = sc.act_i8, .act_scale = sc.act_scale, .act_sum = sc.act_sum,
        .rows = @intCast(rows), .groups = @intCast(ws.len), .splits = @intCast(splits), .rd = @intCast(rd),
    });
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len * 4) }, .block = .{ .x = 256 } }, s, &a);
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Fused inverse RoPE + multi-group Block-128 rot+A8 quant + FITQ 2.0 wo_a projection (prefill).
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
    const f = k.fq2_woa_rot_q_b128_rope orelse return error.MissingKernel;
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
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
    }
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Runs FITQ 2.0 wo_a assuming `sc.act_i8/scale/sum` was already populated (e.g. by `aux.sparse_attn_rot_b128`).
pub fn woaPreRotated(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const fl0 = try validateWoa(ws, sc, rows, ldy);
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Fused multi-group FITQ 2.0 wo_a projection (groups <= 4, K=4096) -> BF16.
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
    const f = k.fq2_woa_rot_q_b128 orelse return error.MissingKernel;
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
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
    }
    try launchWoa(k, s, ws, fl0, sc, y, ldy, rows);
}

fn fq2Small2Kernel(k: *const Kernels, kind: weights.FitqLinearKind, rows: usize) ?gpu.Function {
    return switch (kind) {
        .fq4_b128 => if (rows > 16 and rows <= 32) (k.fq2_dec_small2_m32_fq4 orelse k.fq2_dec_small2_fq4) else k.fq2_dec_small2_fq4,
        .fq5_b128 => k.fq2_dec_small2_fq5,
        else => null,
    };
}

/// Whether two BF16-output FITQ 2.0 Block-128 linears (e.g. wq_a + wkv) can run fused high-CU BN=32 KSplit=8 decode.
/// Supports both shared-sign_in (`fq4`/`fq5`/`plain8`) and distinct-sign_in `plain8_b128` pairs via `rot_q2_b128`.
pub fn canFusePairSmallBf16(k: ?*const Kernels, l1: weights.Linear, l2: weights.Linear, sc: Scratch, rows: usize) bool {
    const fql = k orelse return false;
    if (rows == 0 or rows > 24 or rows > sc.cap or rows > sc.x_rot_cap) return false;
    if (fql.fq2_unrot2_bf16 == null) return false;
    const fl1 = l1.fitq orelse return false;
    const fl2 = l2.fitq orelse return false;
    if (fl1.kind != fl2.kind) return false;
    const base_ok = fl1.rot_in == 128 and fl2.rot_in == 128 and fl1.rot_out == 128 and fl2.rot_out == 128 and
        l1.k == l2.k and l1.k > 0 and l1.k <= 5120 and l1.k % 128 == 0 and
        l1.n > 0 and l2.n > 0 and l1.n % 128 == 0 and l2.n % 128 == 0 and
        l1.n + l2.n <= 5120;
    if (!base_ok) return false;
    if (fl1.kind == .plain8_b128) {
        if (fql.fq2_dec_small2_plain8 == null) return false;
        const same_sig = fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash;
        return same_sig or fql.fq2_rot_q2_b128 != null;
    }
    if (fq2Small2Kernel(fql, fl1.kind, rows) == null) return false;
    return fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash and fl1.c_shift == fl2.c_shift;
}

/// High-CU fused dual-output FITQ 2.0 decode (wq_a + wkv -> BF16): 1 rot_q[2] + 1 small2 (56 WGs) + 1 Zero-LDS unrot2.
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
    const sc2 = if (fl1.kind == .plain8_b128) blk: {
        const same_sig = fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash;
        if (same_sig) {
            try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, l1.k);
            break :blk sc;
        }
        break :blk try rotQuant2B128(k, s, fl1.sign_in, fl2.sign_in, sc, x, ldx, rows, l1.k);
    } else blk: {
        try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, l1.k);
        break :blk sc;
    };
    try pairSmallBf16PreRotated(k, s, l1, l2, sc, sc2, out1, ldo1, out2, ldo2, rows);
}

fn launchSmall2Fq(
    k: *const Kernels,
    s: gpu.Stream,
    l1: weights.Linear,
    l2: weights.Linear,
    fl1: weights.FitqLinear,
    fl2: weights.FitqLinear,
    in_act: ActB128In,
    y1_rot: u64,
    y2_rot: u64,
    rows: usize,
) !void {
    const f_dec = fq2Small2Kernel(k, fl1.kind, rows) orelse return error.MissingKernel;
    var a: gpu.Args = .{};
    a.add(fl1.streams);
    a.add(fl1.s_row);
    a.add(fl2.streams);
    a.add(fl2.s_row);
    a.add(in_act.act_i8);
    a.add(in_act.act_scale);
    a.add(in_act.act_sum);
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

/// Same as `pairSmallBf16`, assuming `sc` (and `sc2` for distinct-sign_in `plain8`) were already populated by
/// `aux.hc_finish_dec_rot_q2` (eliminates `rot_q2_b128` launch and BF16 `rd.x` round-trip).
/// Wave 6B: when `sc.done_cnt != 0` and `rows <= 16`, fuses `dec_small2 + unrot2_bf16` into a single launch (0-bit exact).
pub fn pairSmallBf16PreRotated(
    k: *const Kernels,
    s: gpu.Stream,
    l1: weights.Linear,
    l2: weights.Linear,
    sc: Scratch,
    sc2: Scratch,
    out1: u64,
    ldo1: usize,
    out2: u64,
    ldo2: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl1 = l1.fitq orelse return error.NotFitqLinear;
    const fl2 = l2.fitq orelse return error.NotFitqLinear;
    const y1_rot = sc.x_rot;
    const y2_rot = sc.x_rot + @as(u64, @intCast(rows)) * @as(u64, l1.n) * 4;
    if (sc.done_cnt != 0 and rows <= 16) {
        if (fl1.kind == .plain8_b128) {
            if (k.fq2_dec_small2_unrot2_plain8) |f_fused| {
                var a: gpu.Args = .{};
                a.add(fl1.streams);
                a.add(fl1.s_row);
                a.add(fl1.out_signs);
                a.add(out1);
                a.add(fl2.streams);
                a.add(fl2.s_row);
                a.add(fl2.out_signs);
                a.add(out2);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc2.act_i8);
                a.add(sc2.act_scale);
                a.add(y1_rot);
                a.add(y2_rot);
                a.add(sc.done_cnt);
                a.add(@as(i32, @intCast(l1.n)));
                a.add(@as(i32, @intCast(l2.n)));
                a.add(@as(i32, @intCast(l1.k)));
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i64, @intCast(ldo1)));
                a.add(@as(i64, @intCast(ldo2)));
                a.add(fl1.unit);
                a.add(fl2.unit);
                try gpu.launch.launch(f_fused, .{ .grid = .{ .x = (l1.n + l2.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
                return;
            }
        } else {
            const f_fused_opt: ?gpu.Function = switch (fl1.kind) {
                .fq4_b128 => k.fq2_dec_small2_unrot2_fq4,
                .fq5_b128 => k.fq2_dec_small2_unrot2_fq5,
                else => null,
            };
            if (f_fused_opt) |f_fused| {
                var a: gpu.Args = .{};
                a.add(fl1.streams);
                a.add(fl1.s_row);
                a.add(fl1.out_signs);
                a.add(out1);
                a.add(fl2.streams);
                a.add(fl2.s_row);
                a.add(fl2.out_signs);
                a.add(out2);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(y1_rot);
                a.add(y2_rot);
                a.add(sc.done_cnt);
                a.add(@as(i32, @intCast(l1.n)));
                a.add(@as(i32, @intCast(l2.n)));
                a.add(@as(i32, @intCast(l1.k)));
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i64, @intCast(ldo1)));
                a.add(@as(i64, @intCast(ldo2)));
                a.add(fl1.unit);
                a.add(fl2.unit);
                a.add(fl1.c_shift);
                try gpu.launch.launch(f_fused, .{ .grid = .{ .x = (l1.n + l2.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
                return;
            }
        }
    }
    const f_ep = k.fq2_unrot2_bf16 orelse return error.MissingKernel;
    if (fl1.kind == .plain8_b128) {
        const f_dec = k.fq2_dec_small2_plain8 orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(fl1.streams);
        a.add(fl1.s_row);
        a.add(fl2.streams);
        a.add(fl2.s_row);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc2.act_i8);
        a.add(sc2.act_scale);
        a.add(y1_rot);
        a.add(y2_rot);
        a.add(@as(i32, @intCast(l1.n)));
        a.add(@as(i32, @intCast(l2.n)));
        a.add(@as(i32, @intCast(l1.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(fl1.unit);
        a.add(fl2.unit);
        try gpu.launch.launch(f_dec, .{ .grid = .{ .x = (l1.n + l2.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
    } else {
        try launchSmall2Fq(k, s, l1, l2, fl1, fl2, .{ .act_i8 = sc.act_i8, .act_scale = sc.act_scale, .act_sum = sc.act_sum }, y1_rot, y2_rot, rows);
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
    if (rows == 0 or rows > 32 or rows > sc.cap or rows > sc.x_rot_cap) return false;
    if (fql.fq2_unrot_swiglu_rot_q_b128 == null) return false;
    const fl1 = w1.fitq orelse return false;
    const fl3 = w3.fitq orelse return false;
    const fl2 = w2.fitq orelse return false;
    if (fl1.kind != fl3.kind or fq2Small2Kernel(fql, fl1.kind, rows) == null) return false;
    const w2_ok = if (rows <= 16) fq2DecKernel(fql, fl2.kind, fl2.rot_out, false) != null else fq2PreKernel(fql, fl2.kind, false) != null;
    if (!w2_ok) return false;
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
    try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, w1.k);
    try sharedSwigluFusedWithIn(k, s, w1, w3, w2, sc, .{
        .act_i8 = sc.act_i8,
        .act_scale = sc.act_scale,
        .act_sum = sc.act_sum,
    }, out, ldo, rows, limit, true);
}

/// Pre-rotated Block-128 A8 activation buffer triple (e.g. shared from `fitq_experts.Scratch`).
pub const ActB128In = struct {
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
};

/// Same as `sharedSwigluFused`, reading `w1+w3` inputs from `in_act` (leaving `in_act` untouched while `sc` holds `w2` A8).
pub fn sharedSwigluFusedWithIn(
    k: *const Kernels,
    s: gpu.Stream,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    in_act: ActB128In,
    out: u64,
    ldo: usize,
    rows: usize,
    limit: f32,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl1 = w1.fitq orelse return error.NotFitqLinear;
    const fl3 = w3.fitq orelse return error.NotFitqLinear;
    const fl2 = w2.fitq orelse return error.NotFitqLinear;
    const y1_rot = sc.x_rot;
    const y3_rot = sc.x_rot + @as(u64, @intCast(rows)) * @as(u64, w1.n) * 4;
    // Wave 6B: fuse small2(w1+w3) + unrot_swiglu_rot_q_b128 into 1 launch for R <= 8 (+18..38.6%, 0-bit exact);
    // keep 2-launch / m32 for R > 8 where epilogue serialization over 9 WGs is slower.
    if (sc.done_cnt != 0 and rows <= 8 and fl1.kind == .fq4_b128) {
        if (k.fq2_dec_small2_swiglu_rot_q_fq4) |f_fused| {
            var a: gpu.Args = .{};
            a.add(fl1.streams);
            a.add(fl1.s_row);
            a.add(fl1.out_signs);
            a.add(fl3.streams);
            a.add(fl3.s_row);
            a.add(fl3.out_signs);
            a.add(fl2.sign_in);
            a.add(in_act.act_i8);
            a.add(in_act.act_scale);
            a.add(in_act.act_sum);
            a.add(y1_rot);
            a.add(y3_rot);
            a.add(sc.done_cnt);
            a.add(sc.act_i8);
            a.add(sc.act_scale);
            a.add(sc.act_sum);
            a.add(@as(i32, @intCast(w1.n)));
            a.add(@as(i32, @intCast(w1.k)));
            a.add(@as(i32, @intCast(rows)));
            a.add(fl1.unit);
            a.add(fl3.unit);
            a.add(fl1.c_shift);
            a.add(limit);
            try gpu.launch.launch(f_fused, .{ .grid = .{ .x = (2 * w1.n) / 32 }, .block = .{ .x = 256 } }, s, &a);
            try launchFq2(k, s, w2, fl2, sc, out, ldo, rows, false, accumulate);
            return;
        }
    }
    const f_ep = k.fq2_unrot_swiglu_rot_q_b128 orelse return error.MissingKernel;
    try launchSmall2Fq(k, s, w1, w3, fl1, fl3, in_act, y1_rot, y3_rot, rows);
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
    try launchFq2(k, s, w2, fl2, sc, out, ldo, rows, false, accumulate);
}

/// Phase 1 of split shared-expert Block-128 prefill: runs fused `w1+w3 + SwiGLU + w2 rot_q_b128` reading
/// `in_act` (without modifying `in_act`) and writing `w2`'s A8 into `buf_g`/`buf_u`.
pub fn sharedSwigluPreW13WithIn(
    k: *const Kernels,
    s: gpu.Stream,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    in_act: ActB128In,
    buf_g: u64,
    buf_u: u64,
    rows: usize,
    limit: f32,
) !void {
    if (rows == 0) return;
    const fl1 = w1.fitq orelse return error.NotFitqLinear;
    const fl3 = w3.fitq orelse return error.NotFitqLinear;
    const fl2 = w2.fitq orelse return error.NotFitqLinear;
    const f_pre = k.fq2_shared_swiglu_rot_q_pre128_fq4 orelse return error.MissingKernel;
    const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (w1.n / 128);
    const n_out_blk: usize = w1.n / 128;
    const scale_bytes: usize = std.mem.alignForward(usize, rows * n_out_blk * 4, 256);
    var a: gpu.Args = .{};
    a.add(fl1.streams);
    a.add(fl1.s_row);
    a.add(fl1.out_signs);
    a.add(fl3.streams);
    a.add(fl3.s_row);
    a.add(fl3.out_signs);
    a.add(fl2.sign_in);
    a.add(in_act.act_i8);
    a.add(in_act.act_scale);
    a.add(in_act.act_sum);
    a.add(buf_g);
    a.add(buf_u);
    a.add(buf_u + scale_bytes);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(w1.n)));
    a.add(@as(i32, @intCast(w1.k)));
    a.add(fl1.unit);
    a.add(fl3.unit);
    a.add(fl1.c_shift);
    a.add(limit);
    try gpu.launch.launch(f_pre, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
}

/// Phase 2 of split shared-expert Block-128 prefill: runs `w2` reading `buf_g`/`buf_u` populated by `sharedSwigluPreW13WithIn`.
pub fn sharedSwigluPreW2Finish(
    k: *const Kernels,
    s: gpu.Stream,
    w1: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    buf_g: u64,
    buf_u: u64,
    out: u64,
    ldo: usize,
    rows: usize,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl2 = w2.fitq orelse return error.NotFitqLinear;
    const n_out_blk: usize = w1.n / 128;
    const scale_bytes: usize = std.mem.alignForward(usize, rows * n_out_blk * 4, 256);
    const sc_w2: Scratch = .{
        .cap = sc.cap,
        .x_rot_cap = sc.x_rot_cap,
        .act_i8 = buf_g,
        .act_scale = buf_u,
        .act_sum = buf_u + scale_bytes,
        .x_rot = sc.x_rot,
    };
    try launchFq2(k, s, w2, fl2, sc_w2, out, ldo, rows, false, accumulate);
}

/// Whether shared_experts (w1, w3, w2) satisfy all kernel & shape invariants for fused Block-128 prefill.
pub fn canFuseSharedSwigluPreShape(
    k: ?*const Kernels,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
) bool {
    const fql = k orelse return false;
    if (fql.fq2_shared_swiglu_rot_q_pre128_fq4 == null) return false;
    const fl1 = w1.fitq orelse return false;
    const fl3 = w3.fitq orelse return false;
    const fl2 = w2.fitq orelse return false;
    if (fl1.kind != .fq4_b128 or fl3.kind != .fq4_b128) return false;
    if (fq2PreKernel(fql, fl2.kind, false) == null) return false;
    return fl1.rot_in == 128 and fl3.rot_in == 128 and fl2.rot_in == 128 and
        fl1.rot_out == 128 and fl3.rot_out == 128 and fl2.rot_out == 128 and
        w1.k == w3.k and w1.k > 0 and w1.k <= 5120 and w1.k % 128 == 0 and
        w1.n == w3.n and w1.n == w2.k and w1.n > 0 and w1.n % 128 == 0 and
        w2.n > 0 and w2.n % 128 == 0 and
        fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl3.sign_in_hash and fl1.c_shift == fl3.c_shift;
}

/// Whether shared_experts prefill (`rows > 32`) can run the fused 3-in-1 INT8-WMMA kernel
/// (w1+w3 + WHT128 + BF16 SwiGLU + w2 rot_q_b128 into existing scratch buffers `buf_g`/`buf_u` -> w2).
pub fn canFuseSharedSwigluPre(
    k: ?*const Kernels,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    rows: usize,
) bool {
    if (rows <= 32 or rows > sc.cap) return false;
    return canFuseSharedSwigluPreShape(k, w1, w3, w2);
}

/// Fused 3-in-1 FITQ 2.0 shared_experts prefill:
/// rot_q(x) -> shared_swiglu_rot_q_pre128_fq4(w1, w3, w2.sign_in -> buf_g/buf_u) -> w2(wide INT8-WMMA accum).
/// Uses existing ephemeral `buf_g` (`rows * w1.n * 4 B`) and `buf_u` (`rows * w1.n * 4 B`) with zero extra VRAM.
pub fn sharedSwigluPreFused(
    k: *const Kernels,
    s: gpu.Stream,
    w1: weights.Linear,
    w3: weights.Linear,
    w2: weights.Linear,
    sc: Scratch,
    buf_g: u64,
    buf_u: u64,
    x: u64,
    ldx: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    limit: f32,
) !void {
    if (rows == 0) return;
    const fl1 = w1.fitq orelse return error.NotFitqLinear;
    try rotQuantB128(k, s, fl1.sign_in, sc, x, ldx, rows, w1.k);
    try sharedSwigluPreW13WithIn(k, s, w1, w3, w2, .{
        .act_i8 = sc.act_i8,
        .act_scale = sc.act_scale,
        .act_sum = sc.act_sum,
    }, buf_g, buf_u, rows, limit);
    try sharedSwigluPreW2Finish(k, s, w1, w2, sc, buf_g, buf_u, out, ldo, rows, true);
}

/// Whether prefill (`rows >= 1`) can fuse FITQ 2.0 `wo_a` INT8-WMMA
/// + `wo_b` Block-128 rot+A8 quant directly into existing ephemeral `ch.u` (BF16 `[cap, uw]`),
/// eliminating `ch.u` BF16 roundtrip + `rot_q_b128(wo_b)` across all chunk sizes (0-bit exact).
pub fn canFuseWoaWobPre(
    k: ?*const Kernels,
    ws: []const weights.Linear,
    wob: weights.Linear,
    sc: Scratch,
    rows: usize,
) bool {
    const fql = k orelse return false;
    if (rows == 0 or rows > sc.cap or ws.len == 0 or ws.len > 4) return false;
    const fl0 = ws[0].fitq orelse return false;
    const flb = wob.fitq orelse return false;
    const woa_ok = if (rows <= 16)
        fq2WoaDecRotQKernel(fql, fl0.kind) != null
    else
        (rows <= 32 and fl0.kind == .fq4_b128 and fql.fq2_woa_dec_m32_fq4_rot_q_b128 != null) or
            fq2WoaRotQKernel(fql, fl0.kind) != null;
    if (!woa_ok) return false;
    const wob_ok = if (rows <= 16)
        fq2DecKernel(fql, flb.kind, flb.rot_out, false) != null
    else
        ((rows <= 32 and flb.rot_out == 128 and flb.kind == .fq4_b128 and fql.fq2_dec_m32_fq4_f32 != null) or
            fq2PreKernel(fql, flb.kind, false) != null);
    if (!wob_ok) return false;
    if (fql.fq2_woa_rot_q_b128 == null or fql.fq2_woa_rot_q_b128_rope == null) return false;
    const uw = ws.len * ws[0].n;
    if (wob.k != uw or wob.n == 0 or wob.n % 128 != 0 or flb.rot_in != 128 or flb.rot_out != 128) return false;
    _ = validateWoa(ws, sc, rows, uw) catch return false;
    const i8_bytes = std.mem.alignForward(usize, rows * uw, 256);
    const sc_bytes = std.mem.alignForward(usize, rows * (uw / 128) * 4, 256);
    return i8_bytes + 2 * sc_bytes <= rows * uw * 2;
}

/// Fused prefill attention output projection (FITQ 2.0 `b128` wo_a -> FITQ 2.0 wo_b):
/// [inv-RoPE +] wo_a rot_q (skipped when `pre_rotated` is true) -> wide wo_a (BM=128/256) + wo_b rot_q_b128 (in existing `buf_u`) -> wo_b (wide INT8-WMMA).
/// Zero extra VRAM, 0-ULP bit-exact parity with unfused `wo_a -> BF16 ch.u -> rot_q_b128 -> wo_b`.
pub fn woaWobPreFused(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    wob: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    rd: usize,
    fuse_inv_rope: bool,
    pre_rotated: bool,
    buf_u: u64,
    out: u64,
    ldo: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const n_group: u32 = @intCast(ws[0].n);
    const uw: usize = ws.len * ws[0].n;
    const fl0 = try validateWoa(ws, sc, rows, uw);
    const flb = wob.fitq orelse return error.NotFitqLinear;
    if (wob.k != uw) return error.UnsupportedShape;

    // 1. Rotate + A8 quantize `ch.o` into `sc` (optionally fusing inverse RoPE), unless Pack D1 already populated `sc`.
    if (!pre_rotated) {
        if (fuse_inv_rope) {
            if (rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
            const f = k.fq2_woa_rot_q_b128_rope orelse return error.MissingKernel;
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
            try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
        } else {
            const f = k.fq2_woa_rot_q_b128 orelse return error.MissingKernel;
            var a: gpu.Args = .{};
            a.add(x);
            a.add(fl0.sign_in);
            a.add(sc.act_i8);
            a.add(sc.act_scale);
            a.add(sc.act_sum);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(ws.len)));
            a.add(@as(i64, @intCast(ldx)));
            try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
        }
    }

    // 2. Fused wo_a writing wo_b's rotated Block-128 A8 inputs directly into `buf_u` (dec / m32 / wide BM=128).
    const sc_wob = subScratchWob(sc, buf_u, rows, uw);
    var a: gpu.Args = .{};
    try packWoaRotQArgs(&a, ws, fl0, flb, sc, sc_wob, rows, uw);

    if (rows <= 16) {
        const f_dec = fq2WoaDecRotQKernel(k, fl0.kind) orelse return error.MissingKernel;
        try gpu.launch.launch(f_dec, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows <= 32 and fl0.kind == .fq4_b128 and k.fq2_woa_dec_m32_fq4_rot_q_b128 != null) {
        try gpu.launch.launch(k.fq2_woa_dec_m32_fq4_rot_q_b128.?, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const fn128 = fq2WoaRotQKernel(k, fl0.kind) orelse return error.MissingKernel;
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (n_group / 128);
        try gpu.launch.launch(fn128, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    }

    // 3. Wide wo_b INT8-WMMA reading directly from `sc_wob` (`buf_u`).
    try launchFq2(k, s, wob, flb, sc_wob, out, ldo, rows, false, false);
}

test "Scratch.sizes covers K=15360 (mtp.0.main_proj) with zero extra VRAM" {
    const cap: usize = 128;
    const k_dim: usize = 15360;
    const sz = Scratch.sizes(cap, 16);
    try std.testing.expect(k_dim <= max_k_dim);
    try std.testing.expect(sz[0] >= cap * k_dim);
    try std.testing.expect(sz[1] >= cap * (k_dim / 128) * 4);
    try std.testing.expect(sz[2] >= cap * (k_dim / 128) * 4);
    const k_dummy: Kernels = undefined;
    const fl: weights.FitqLinear = .{
        .kind = .fq4_b128,
        .streams = 0x1000,
        .s_row = 0x2000,
        .sign_in = 0x3000,
        .out_signs = 0x4000,
        .rot_in = 128,
        .rot_out = 128,
        .unit = 1.0,
        .c_shift = 28.5,
        .sign_in_hash = 0xdeadbeef,
        .stream_bytes = 39_321_600,
    };
    const l: weights.Linear = .{ .n = 5120, .k = k_dim, .fitq = fl };
    try std.testing.expect(canShareRotB128(&k_dummy, l, l));
}
