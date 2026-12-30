//! Dense BF16 projections (weights.Linear.dense): decode / verify windows through row-invariant K-staggered GEMVs
//! (WCols=1), prompt chunks through native gfx1151 WMMA GEMMs (replacing rocBLAS's scalar BSS fallback) or hipBLAS GemmEx.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const blas = @import("blas.zig");

/// dense.hip's kernels (hip_load.zig binds them; absent from a kit without the dense group).
pub const Kernels = struct {
    gemv: gpu.Function,
    swiglu: gpu.Function,
    gemv_bf16: ?gpu.Function = null,
    gemm_wmma_128_f32: ?gpu.Function = null,
    gemm_wmma_64_f32: ?gpu.Function = null,
    gemm_wmma_128_bf16: ?gpu.Function = null,
    gemm_wmma_64_bf16: ?gpu.Function = null,
};

/// Output columns a WCols=1 GEMV block owns (8 waves of 1).
pub const block_cols_w1 = 8;

fn gemvImpl(comptime out_bf16: bool, k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k == 0 or l.n == 0 or l.k % 128 != 0 or l.dense % 16 != 0 or x % 16 != 0 or ldx < l.k or ldx % 8 != 0 or ldy < l.n) return error.UnsupportedShape;
    var a: gpu.Args = .{};
    a.add(l.dense);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
    const f = if (out_bf16) (k.gemv_bf16 orelse return error.MissingKernel) else k.gemv;
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// y [rows, l.n] fp32 (rows ldy floats apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T, or y + that when
/// `accumulate` (one fp32 add a value).
pub fn gemv(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    return gemvImpl(false, k, s, l, x, ldx, y, ldy, rows, accumulate);
}

/// y [rows, l.n] bf16 (rows ldy elements apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T.
pub fn gemvBf16(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize) !void {
    return gemvImpl(true, k, s, l, x, ldx, y, ldy, rows, false);
}

fn packWmmaArgs(l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool, out_bf16: bool) gpu.Args {
    var a: gpu.Args = .{};
    a.add(l.dense);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
    return a;
}

/// Enable native gfx1151 WMMA for BF16-output dense prefill (`comp_wkv` r=1, `idx_wk`).
/// Defaults to `true` (override with `TF_DS_DENSE_BF16_WMMA=0` for 0-bit SHA parity against legacy hipBLAS baseline)
/// so serving runs 100% native kernels without opening hipBLAS/rocBLAS/hipBLASLt (~380-410 MiB/node RAM saved and
/// eliminates the ~3 s cold-load RDMA `slow exchange` stall on the first >16-token prompt).
pub var use_bf16_wmma: bool = true;

/// Prompt-chunk dense GEMM: native gfx1151 WMMA for FP32 and BF16 output (hipBLAS GemmEx fallback only when disabled or unaligned).
pub fn gemmOut(dk: ?*const Kernels, s: gpu.Stream, b: *blas.Blas, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool, out_bf16: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k == 0 or l.n == 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    if (comptime gpu.backend == .hip) {
        const aligned = l.k % 32 == 0 and ldx % 8 == 0 and l.dense % 16 == 0 and x % 16 == 0;
        if (aligned and (!out_bf16 or (use_bf16_wmma and !accumulate))) {
            if (dk) |k| {
                const g128 = ((rows + 127) / 128) * ((l.n + 127) / 128);
                const want_64 = g128 < 32 or (rows <= 64 and l.n < 8192);
                const g64 = ((rows + 63) / 64) * ((l.n + 63) / 64);
                const fn64 = if (out_bf16) k.gemm_wmma_64_bf16 else k.gemm_wmma_64_f32;
                const fn128 = if (out_bf16) k.gemm_wmma_128_bf16 else k.gemm_wmma_128_f32;
                const picked: ?struct { f: gpu.Function, gx: usize, bx: u32 } = if (want_64 and fn64 != null)
                    .{ .f = fn64.?, .gx = g64, .bx = 128 }
                else if (fn128) |fn_128|
                    .{ .f = fn_128, .gx = g128, .bx = 256 }
                else if (fn64) |fn_64|
                    .{ .f = fn_64, .gx = g64, .bx = 128 }
                else
                    null;
                if (picked) |p| {
                    var a = packWmmaArgs(l, x, ldx, y, ldy, rows, accumulate, out_bf16);
                    return gpu.launch.launch(p.f, .{ .grid = .{ .x = @intCast(p.gx) }, .block = .{ .x = p.bx } }, s, &a);
                }
            }
        }
        try b.gemmBf16Out(l.dense, x, ldx, y, ldy, rows, l.k, l.n, accumulate, out_bf16);
    } else return error.NotPortedYet;
}

/// Prompt-chunk dense GEMM with FP32 output.
pub fn gemm(dk: ?*const Kernels, s: gpu.Stream, b: *blas.Blas, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    return gemmOut(dk, s, b, l, x, ldx, y, ldy, rows, accumulate, false);
}

/// h [rows, width] bf16 (rows ldh apart) = silu(min(g, limit)) * clamp(u, -limit, limit) of g, u fp32 (rows ld apart).
pub fn swiglu(k: *const Kernels, s: gpu.Stream, g: u64, u: u64, ld: usize, h: u64, ldh: usize, rows: usize, width: usize, limit: f32) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(g);
    a.add(u);
    a.add(@as(i64, @intCast(ld)));
    a.add(h);
    a.add(@as(i64, @intCast(ldh)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(width)));
    a.add(limit);
    const total = rows * width;
    try gpu.launch.launch(k.swiglu, .{ .grid = .{ .x = @intCast(@min((total + 255) / 256, 4096)) }, .block = .{ .x = 256 } }, s, &a);
}
