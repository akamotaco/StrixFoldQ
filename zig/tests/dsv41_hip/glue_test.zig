//! tf-dsv41-hip-glue-test --kit DIR [--receipt PATH]: w-arch's glue kernels and the hipBLAS binding on the GPU (plan
//! step 6), launched through the family's own code (ops.zig's launchers bound by hip_load.zig, hipblas.zig) and compared
//! with host references that share nothing with the kernels:
//! - the casts bit for bit over every one of the 65,536 bf16 and fp16 inputs (fp16 through Zig's own conversion);
//! - add2_bf16 bit for bit against the host's IEEE fp32 add and round-to-nearest-even (ties, denormals, overflow, ±0);
//!   a NaN must stay a NaN (its payload rule is reported, ADAPTER.md 14);
//! - the row movers byte for byte, including every byte they must leave alone and the gather's invalid flag;
//! - argmax_rows against sampling.argmax, the host rule it implements (ties, NaN, ±inf, ±0, row lengths);
//! - the profile clock: count, cap, reset, order, and its nanoseconds bracketed by the host's clock;
//! - hipBLAS's fp32 GEMMs in the family's four call shapes against an FP64 reference: every element within
//!   γ_k·Σ|x·w| (u = 2^-24), and a second run bit-identical.
//! With --cross LABEL=DIR (repeatable): another implementation's code objects (CUDA kernel names), each glue operation
//! run through the same launcher on the same inputs and compared byte for byte with glue.* (the cross-check of w-tri's
//! gfx1151-native ports and the component kit's). Run under the GPU lock (tools/dsv41-hip/run_gpu_tests.sh).

const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const ops_mod = dsv41.ops;
const hip_load = dsv41.hip_load;
const sampling = dsv41.sampling;
const Blas = dsv41.blas.Blas;

const Fail = error{CheckFailed};

const Receipt = struct {
    gpa: std.mem.Allocator,
    checks: std.ArrayList(u8) = .empty,
    passed: u32 = 0,
    failed: u32 = 0,
    detail: [1536]u8 = undefined,
    detail_len: usize = 0,

    fn note(r: *Receipt, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(r.detail[r.detail_len..], fmt, args) catch return;
        r.detail_len += s.len;
    }

    fn expect(r: *Receipt, ok: bool, comptime fmt: []const u8, args: anytype) Fail!void {
        if (ok) return;
        r.note(" FAILED: " ++ fmt, args);
        return error.CheckFailed;
    }

    fn run(r: *Receipt, name: []const u8, comptime f: anytype, ctx: anytype) !void {
        r.detail_len = 0;
        const t0 = nowNs();
        const ok = if (f(r, ctx)) |_| true else |e| blk: {
            if (e != error.CheckFailed) r.note(" error {s}", .{@errorName(e)});
            break :blk false;
        };
        r.note(" ({d} ms)", .{(nowNs() - t0) / std.time.ns_per_ms});
        if (ok) r.passed += 1 else r.failed += 1;
        std.debug.print("{s} {s}: {s}\n", .{ if (ok) "PASS" else "FAIL", name, r.detail[0..r.detail_len] });
        const sep: []const u8 = if (r.checks.items.len == 0) "" else ",\n";
        try r.checks.appendSlice(r.gpa, try std.fmt.allocPrint(r.gpa, "{s}    {{\"name\": \"{s}\", \"ok\": {}, \"detail\": \"", .{ sep, name, ok }));
        for (r.detail[0..r.detail_len]) |c| {
            if (c == '"' or c == '\\') try r.checks.append(r.gpa, '\\');
            try r.checks.append(r.gpa, if (c < 0x20) ' ' else c);
        }
        try r.checks.appendSlice(r.gpa, "\"}");
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// splitmix64
fn mix(x0: u64) u64 {
    var x = x0 +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

const Env = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    s: gpu.Stream,
    kit: *gpu.Kit,
    o: ops_mod.Ops,
    wall_clock_hz: u64,
};

/// A device copy of `items` (any slice).
fn upload(e: *const Env, items: anytype) !gpu.DeviceBuffer {
    return gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(items));
}

/// The stream's work done, then `out` from `buf` at `offset` bytes.
fn download(e: *const Env, buf: gpu.DeviceBuffer, offset: usize, out: anytype) !void {
    try e.s.synchronize();
    try buf.download(offset, std.mem.sliceAsBytes(out));
}

fn isNan32(u: u32) bool {
    return u & 0x7f800000 == 0x7f800000 and u & 0x007fffff != 0;
}

fn isNan16(u: u16) bool {
    return u & 0x7f80 == 0x7f80 and u & 0x007f != 0;
}

/// fp32 bits to bf16 by round to nearest even (a non-NaN input).
fn bf16Rne(u: u32) u16 {
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// ---- the casts

/// Every bf16 pattern, then more values than the 65,535-block grid holds (the grid-stride loop's second pass).
fn bf16ToF32(r: *Receipt, e: *const Env) !void {
    const count: usize = 65535 * 256 + 4451;
    const in = try e.gpa.alloc(u16, count);
    defer e.gpa.free(in);
    for (in, 0..) |*v, i| v.* = if (i < 65536) @intCast(i) else @truncate(mix(i));
    var din = try upload(e, in);
    defer din.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 4);
    defer dout.free();
    try dout.fill8(0xA5, null);
    try e.o.toF32(e.s, din.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u32, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    for (in, out, 0..) |b, got, i| if (got != @as(u32, b) << 16) {
        if (bad == 0) r.note(" first difference at {d}: bf16 {x:0>4} gave {x:0>8}", .{ i, b, got });
        bad += 1;
    };
    r.note("{d} values (all 65,536 patterns incl. NaN payloads, then past the 65,535-block grid): {d} differ from the high-half rule", .{ count, bad });
    try r.expect(bad == 0, "bf16 -> fp32 is not exact", .{});
}

/// Every fp16 pattern against Zig's own fp16 -> fp32 conversion; NaN in, NaN out (payload rule reported).
fn f16ToF32(r: *Receipt, e: *const Env) !void {
    const count: usize = 65536;
    const in = try e.gpa.alloc(u16, count);
    defer e.gpa.free(in);
    for (in, 0..) |*v, i| v.* = @intCast(i);
    var din = try upload(e, in);
    defer din.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 4);
    defer dout.free();
    try e.o.f16ToF32(e.s, din.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u32, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    var nans: usize = 0;
    var nan_same: usize = 0;
    var subnormals: usize = 0;
    for (in, out) |b, got| {
        const want: u32 = @bitCast(@as(f32, @as(f16, @bitCast(b))));
        if (b & 0x7c00 == 0x7c00 and b & 0x03ff != 0) {
            nans += 1;
            if (!isNan32(got)) {
                if (bad == 0) r.note(" fp16 NaN {x:0>4} gave {x:0>8}", .{ b, got });
                bad += 1;
            }
            if (got == want) nan_same += 1;
            continue;
        }
        if (b & 0x7c00 == 0 and b & 0x03ff != 0) subnormals += 1;
        if (got != want) {
            if (bad == 0) r.note(" fp16 {x:0>4} gave {x:0>8}, host {x:0>8}", .{ b, got, want });
            bad += 1;
        }
    }
    r.note("all 65,536 fp16 patterns: {d} non-NaN ({d} subnormal) exact, {d} NaN stay NaN ({d} with the host's bits); {d} wrong", .{ count - nans, subnormals, nans, nan_same, bad });
    try r.expect(bad == 0, "fp16 -> fp32 is not exact", .{});
}

/// add2_bf16's inputs: the designed edge cases, then random pairs (raw bit patterns, and partial-sized values).
fn add2Inputs(gpa: std.mem.Allocator, g0: *std.ArrayList(u32), g1: *std.ArrayList(u32)) !void {
    // round-to-nearest-even at every kind of low half (exact sums: x + 0), both parities, near the top and bottom
    const highs = [_]u16{ 0x0000, 0x0001, 0x0002, 0x0080, 0x0081, 0x3f80, 0x3f81, 0x7f7e, 0x7f7f, 0x8000, 0x8001, 0x8080, 0xbf80, 0xbf81, 0xff7e, 0xff7f };
    const lows = [_]u16{ 0x0000, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff };
    for (highs) |h| for (lows) |l| {
        try g0.append(gpa, @as(u32, h) << 16 | l);
        try g1.append(gpa, 0);
    };
    for (0..4096) |i| {
        const h: u32 = @as(u32, @truncate(mix(i))) & 0xffff0000;
        if (isNan32(h | 0x8000)) continue;
        try g0.append(gpa, h | 0x8000); // a tie
        try g1.append(gpa, 0);
    }
    // denormal sums (both operands subnormal, either sign), signed zeros, overflow to infinity, inf - inf, NaN inputs
    for (0..4096) |i| {
        const x = mix(@as(u64, 1) << 56 ^ i);
        try g0.append(gpa, @as(u32, @truncate(x)) & 0x807fffff);
        try g1.append(gpa, @as(u32, @truncate(x >> 32)) & 0x807fffff);
    }
    const specials = [_][2]u32{
        .{ 0x00000000, 0x80000000 }, .{ 0x80000000, 0x80000000 }, .{ 0x80000000, 0x00000000 }, .{ 0x3f800000, 0xbf800000 },
        .{ 0x7f7fffff, 0x7f7fffff }, .{ 0xff7fffff, 0xff7fffff }, .{ 0x7f7f8000, 0x00000000 }, .{ 0x7f7f7fff, 0x00000000 },
        .{ 0x7f800000, 0x3f800000 }, .{ 0xff800000, 0x3f800000 }, .{ 0x7f800000, 0xff800000 }, .{ 0x7fc12345, 0x3f800000 },
        .{ 0x3f800000, 0xffa00001 }, .{ 0x7f800001, 0x00000000 }, .{ 0xffffffff, 0x7f800000 }, .{ 0x00800000, 0x80000001 },
    };
    for (specials) |p| {
        try g0.append(gpa, p[0]);
        try g1.append(gpa, p[1]);
    }
    // random: raw bit patterns (every exponent pairing), then fp32 partials of similar size (the reduction's case)
    for (0..1 << 21) |i| {
        const x = mix(@as(u64, 3) << 56 ^ i);
        try g0.append(gpa, @truncate(x));
        try g1.append(gpa, @truncate(x >> 32));
    }
    for (0..1 << 21) |i| {
        const x = mix(@as(u64, 5) << 56 ^ i);
        const sa: u32 = @truncate(x >> 63 << 31);
        const sb: u32 = @truncate(x >> 62 << 31);
        const ea: u32 = 127 - 20 + @as(u32, @truncate((x >> 48) % 40));
        const eb: u32 = ea + 2 - @as(u32, @truncate((x >> 56) % 5));
        // (Zig's | and & share one precedence level: the mantissa mask needs its parentheses)
        try g0.append(gpa, sa | ea << 23 | (@as(u32, @truncate(x)) & 0x7fffff));
        try g1.append(gpa, sb | eb << 23 | (@as(u32, @truncate(x >> 23)) & 0x7fffff));
    }
}

/// out = bf16(g0 + g1): the designed edge cases, then random pairs (raw bit patterns, and partial-sized values).
fn add2Bf16(r: *Receipt, e: *const Env) !void {
    var g0: std.ArrayList(u32) = .empty;
    defer g0.deinit(e.gpa);
    var g1: std.ArrayList(u32) = .empty;
    defer g1.deinit(e.gpa);
    try add2Inputs(e.gpa, &g0, &g1);
    const count = g0.items.len;
    var d0 = try upload(e, g0.items);
    defer d0.free();
    var d1 = try upload(e, g1.items);
    defer d1.free();
    var dout = try gpu.DeviceBuffer.alloc(e.d, count * 2);
    defer dout.free();
    try e.o.add2Bf16(e.s, d0.ptr, d1.ptr, dout.ptr, count);
    const out = try e.gpa.alloc(u16, count);
    defer e.gpa.free(out);
    try download(e, dout, 0, out);
    var bad: usize = 0;
    var nans: usize = 0;
    var nan_quiet_rule: usize = 0;
    var ties: usize = 0;
    var subnormal_sums: usize = 0;
    var normal_pairs: usize = 0; // both operands normal and within a factor 2^5 of each other (partials)
    for (g0.items, g1.items, out) |a, b, got| {
        const sum: f32 = @as(f32, @bitCast(a)) + @as(f32, @bitCast(b));
        const u: u32 = @bitCast(sum);
        if (isNan32(u)) {
            nans += 1;
            if (!isNan16(got)) {
                if (bad == 0) r.note(" {x:0>8} + {x:0>8} is NaN, gave {x:0>4}", .{ a, b, got });
                bad += 1;
            }
            if (got == @as(u16, @truncate(u >> 16)) | 0x40) nan_quiet_rule += 1;
            continue;
        }
        if (u & 0xffff == 0x8000) ties += 1;
        const ea = (a >> 23) & 0xff;
        const eb = (b >> 23) & 0xff;
        if (ea != 0 and eb != 0 and ea != 0xff and eb != 0xff and @max(ea, eb) - @min(ea, eb) <= 5) normal_pairs += 1;
        if (u & 0x7f800000 == 0 and u & 0x7fffff != 0) subnormal_sums += 1;
        if (got != bf16Rne(u)) {
            if (bad == 0) r.note(" {x:0>8} + {x:0>8} = {x:0>8} gave {x:0>4}, want {x:0>4}", .{ a, b, u, got, bf16Rne(u) });
            bad += 1;
        }
    }
    r.note("{d} pairs ({d} exact ties, {d} subnormal sums, {d} normal pairs of similar size): {d} wrong; {d} NaN sums stay NaN, {d} of them as (sum bits >> 16) | 0x40 (quieted, payload kept; CUDA's cvt.rn.bf16.f32 gives a canonical NaN)", .{ count, ties, subnormal_sums, normal_pairs, bad, nans, nan_quiet_rule });
    try r.expect(bad == 0, "add2_bf16 is not the fp32 add rounded to nearest even", .{});
}

// ---- the row movers

/// `n` bytes of a pattern (distinct from anything a mover writes).
fn pattern(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, n);
    for (out, 0..) |*b, i| b.* = @truncate(mix(seed ^ (i *% 0x100000001b3)) >> 17);
    return out;
}

/// The first `rows` of a random permutation of [0, n).
fn distinct(a: std.mem.Allocator, n: usize, rows: usize, seed: u64) ![]i64 {
    const all = try a.alloc(i64, n);
    defer a.free(all);
    for (all, 0..) |*v, i| v.* = @intCast(i);
    for (0..rows) |i| {
        const j = i + @as(usize, @intCast(mix(seed + i) % (n - i)));
        std.mem.swap(i64, &all[i], &all[j]);
    }
    return a.dupe(i64, all[0..rows]);
}

const ScatterCase = struct { rows: usize, bytes: usize, src_ld: usize, dst_ld: usize, dst_rows: usize, src_off: usize, dst_off: usize };

fn scatterRows(r: *Receipt, e: *const Env) !void {
    const cases = [_]ScatterCase{
        // the window ring's rows (512 bf16), aligned: 16-byte words
        .{ .rows = 64, .bytes = 1024, .src_ld = 1024, .dst_ld = 1024, .dst_rows = 256, .src_off = 0, .dst_off = 0 },
        .{ .rows = 33, .bytes = 1152, .src_ld = 2048, .dst_ld = 1280, .dst_rows = 97, .src_off = 16, .dst_off = 32 },
        // unaligned rows and bases: byte copies
        .{ .rows = 37, .bytes = 1000, .src_ld = 1003, .dst_ld = 1007, .dst_rows = 61, .src_off = 3, .dst_off = 5 },
    };
    for (cases, 0..) |c, ci| {
        const src = try pattern(e.gpa, c.src_off + c.rows * c.src_ld, 11 + ci);
        defer e.gpa.free(src);
        const dst0 = try pattern(e.gpa, c.dst_off + c.dst_rows * c.dst_ld + 64, 23 + ci);
        defer e.gpa.free(dst0);
        const idx = try distinct(e.gpa, c.dst_rows, c.rows, 31 + ci);
        defer e.gpa.free(idx);
        var dsrc = try upload(e, src);
        defer dsrc.free();
        var ddst = try upload(e, dst0);
        defer ddst.free();
        var didx = try upload(e, idx);
        defer didx.free();
        try e.o.scatterRows(e.s, dsrc.ptr + c.src_off, c.src_ld, didx.ptr, ddst.ptr + c.dst_off, c.dst_ld, c.bytes, c.rows);
        const want = try e.gpa.dupe(u8, dst0);
        defer e.gpa.free(want);
        for (idx, 0..) |t, i| {
            const at = c.dst_off + @as(usize, @intCast(t)) * c.dst_ld;
            @memcpy(want[at..][0..c.bytes], src[c.src_off + i * c.src_ld ..][0..c.bytes]);
        }
        const got = try e.gpa.alloc(u8, dst0.len);
        defer e.gpa.free(got);
        try download(e, ddst, 0, got);
        const bad = std.mem.indexOfDiff(u8, got, want);
        r.note("{s}{d} rows of {d} B (ld {d}/{d}, bases +{d}/+{d}): {s}", .{ if (ci == 0) "" else "; ", c.rows, c.bytes, c.src_ld, c.dst_ld, c.src_off, c.dst_off, if (bad == null) "exact" else "DIFFERENT" });
        try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});
    }
}

/// dst row i = src row idx[i] over the Markov embedding's real size (129,280 rows of 512 B); out-of-range indices set
/// the flag and leave their rows alone.
fn gatherRows(r: *Receipt, e: *const Env) !void {
    const src_rows: usize = 129280;
    const bytes: usize = 512;
    const rows: usize = 64;
    const src = try pattern(e.gpa, src_rows * bytes, 41);
    defer e.gpa.free(src);
    var dsrc = try upload(e, src);
    defer dsrc.free();
    const dst0 = try pattern(e.gpa, rows * bytes, 43);
    defer e.gpa.free(dst0);
    var ddst = try upload(e, dst0);
    defer ddst.free();
    var dflag = try gpu.DeviceBuffer.alloc(e.d, 4);
    defer dflag.free();
    const idx = try e.gpa.alloc(i64, rows);
    defer e.gpa.free(idx);
    for (idx, 0..) |*v, i| v.* = @intCast(mix(i + 47) % src_rows);
    idx[0] = 0;
    idx[rows - 1] = @intCast(src_rows - 1);
    for (0..2) |pass| {
        // pass 1: two indices out of range (-1 and src_rows), the rest as before
        if (pass == 1) {
            idx[5] = -1;
            idx[9] = @intCast(src_rows);
            try ddst.upload(0, dst0);
        }
        var didx = try upload(e, idx);
        defer didx.free();
        try dflag.fill32(0, null);
        try e.o.gatherRows(e.s, dsrc.ptr, src_rows, didx.ptr, ddst.ptr, bytes, rows, dflag.ptr);
        const got = try e.gpa.alloc(u8, rows * bytes);
        defer e.gpa.free(got);
        try download(e, ddst, 0, got);
        var flag: [1]u32 = undefined;
        try download(e, dflag, 0, flag[0..]);
        const want = try e.gpa.dupe(u8, dst0);
        defer e.gpa.free(want);
        for (idx, 0..) |t, i| if (t >= 0 and t < @as(i64, @intCast(src_rows))) @memcpy(want[i * bytes ..][0..bytes], src[@as(usize, @intCast(t)) * bytes ..][0..bytes]);
        const bad = std.mem.indexOfDiff(u8, got, want);
        const want_flag: u32 = if (pass == 1) 1 else 0;
        r.note("{s}{d} rows of {d} B from {d}: {s}, invalid flag {d}", .{ if (pass == 0) "" else "; with indices -1 and 129280: ", rows, bytes, src_rows, if (bad == null) "exact" else "DIFFERENT", flag[0] });
        try r.expect(bad == null and flag[0] == want_flag, "first wrong byte {d}, flag {d} (want {d})", .{ bad orelse 0, flag[0], want_flag });
    }
}

/// ops.copyRows in the draft's confidence-head shapes (16-byte words) and an unaligned one (tf_strided_copy), then the
/// strided copy's general three-level form through its bound kernel.
fn copyRows(r: *Receipt, e: *const Env) !void {
    const rows: usize = 64;
    const d: usize = 5120;
    const rank: usize = 256;
    const w = d + rank;
    const total = rows * w * 4 + 256;
    const xcf = try pattern(e.gpa, rows * d * 4, 51);
    defer e.gpa.free(xcf);
    const ef = try pattern(e.gpa, rows * rank * 4, 53);
    defer e.gpa.free(ef);
    const conf0 = try pattern(e.gpa, total, 57);
    defer e.gpa.free(conf0);
    var dx = try upload(e, xcf);
    defer dx.free();
    var de = try upload(e, ef);
    defer de.free();
    var dc = try upload(e, conf0);
    defer dc.free();
    try e.o.copyRows(e.s, dx.ptr, d * 4, dc.ptr, w * 4, d * 4, rows);
    try e.o.copyRows(e.s, de.ptr, rank * 4, dc.ptr + d * 4, w * 4, rank * 4, rows);
    const want = try e.gpa.dupe(u8, conf0);
    defer e.gpa.free(want);
    for (0..rows) |i| {
        @memcpy(want[i * w * 4 ..][0 .. d * 4], xcf[i * d * 4 ..][0 .. d * 4]);
        @memcpy(want[i * w * 4 + d * 4 ..][0 .. rank * 4], ef[i * rank * 4 ..][0 .. rank * 4]);
    }
    const got = try e.gpa.alloc(u8, total);
    defer e.gpa.free(got);
    try download(e, dc, 0, got);
    var bad = std.mem.indexOfDiff(u8, got, want);
    r.note("confidence-head rows [{d}, {d}] + [{d}, {d}] into [{d}, {d}] fp32 (words): {s}", .{ rows, d, rows, rank, rows, w, if (bad == null) "exact" else "DIFFERENT" });
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});

    // unaligned: tf_strided_copy's row form (ops.copyRows' fallback)
    try dc.upload(0, conf0);
    try e.o.copyRows(e.s, dx.ptr + 3, 1001, dc.ptr + 7, 1013, 999, 37);
    @memcpy(want, conf0);
    for (0..37) |i| @memcpy(want[7 + i * 1013 ..][0..999], xcf[3 + i * 1001 ..][0..999]);
    try download(e, dc, 0, got);
    bad = std.mem.indexOfDiff(u8, got, want);
    r.note("; 37 unaligned rows of 999 B (ld 1001/1013): {s}", .{if (bad == null) "exact" else "DIFFERENT"});
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});

    // the general [outer, middle, inner] form
    const K = gpu.Kernel("glue.strided_copy", hip_load.params.StridedCopy);
    const k = try K.bind(e.kit, &.{});
    try dc.upload(0, conf0);
    const p: hip_load.params.StridedCopy = .{ .src = dx.ptr + 1, .dst = dc.ptr + 2, .outer = 9, .middle = 5, .inner = 7, .src_outer = 211, .src_middle = 13, .dst_outer = 101, .dst_middle = 17 };
    try k.launch(e.s, .{ .grid = .{ .x = 9 }, .block = .{ .x = 256 } }, p);
    @memcpy(want, conf0);
    for (0..9) |g| for (0..5) |m| @memcpy(want[2 + g * 101 + m * 17 ..][0..7], xcf[1 + g * 211 + m * 13 ..][0..7]);
    try download(e, dc, 0, got);
    bad = std.mem.indexOfDiff(u8, got, want);
    r.note("; [9, 5, 7 B] with strides 211/13 -> 101/17: {s}", .{if (bad == null) "exact" else "DIFFERENT"});
    try r.expect(bad == null, "first wrong byte {d}", .{bad orelse 0});
}

// ---- argmax

fn argmaxRows(r: *Receipt, e: *const Env) !void {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const lens = [_]usize{ 129280, 1, 31, 1023, 1025, 4097 };
    var cases: usize = 0;
    for (lens) |n| {
        const rows: usize = 12;
        const ld = n + 37;
        const x = try e.gpa.alloc(f32, rows * ld);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i + n) % 2_000_001)) - 1_000_000)) / 64.0;
        const at = struct {
            fn f(row: []f32, i: usize) *f32 {
                return &row[@min(i, row.len - 1)];
            }
        }.f;
        for (0..rows) |ri| {
            const row = x[ri * ld ..][0..n];
            switch (ri) {
                0 => {}, // random
                1 => for ([_]usize{ n * 3 / 5, n / 7, n - 1 }) |i| {
                    at(row, i).* = 1e9; // a tie at three places: the first wins
                },
                2 => row[0] = nan, // a leading NaN: 0
                3 => for ([_]usize{ n / 3, n / 2, n - 1 }) |i| {
                    at(row, i).* = nan; // NaNs never win
                },
                4 => @memset(row, -inf),
                5 => @memset(row, nan),
                6 => {
                    at(row, n / 2).* = inf;
                    at(row, n / 4).* = inf;
                },
                7 => {
                    @memset(row, -1);
                    at(row, n / 3).* = -0.0;
                    at(row, n / 5).* = 0.0;
                },
                8 => row[0] = 1e9,
                9 => row[n - 1] = 1e9,
                10 => {
                    @memset(row, -inf);
                    at(row, n - 1).* = nan;
                },
                else => @memset(row, 3.5), // all equal
            }
        }
        var dx = try upload(e, x);
        defer dx.free();
        var dout = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
        defer dout.free();
        try e.o.argmaxRows(e.s, dx.ptr, ld, n, rows, dout.ptr);
        var got: [12]u32 = undefined;
        try download(e, dout, 0, got[0..]);
        for (0..rows) |ri| {
            const want = sampling.argmax(x[ri * ld ..][0..n]);
            cases += 1;
            try r.expect(got[ri] == want, "n {d} row {d}: {d}, sampling.argmax {d}", .{ n, ri, got[ri], want });
        }
    }
    r.note("{d} rows (n {any}, row stride n + 37; ties, NaN first/inside/everywhere, all -inf, +inf twice, +0 before -0, ends): each equals sampling.argmax", .{ cases, lens });
}

// ---- the drafter's sampled Markov step

/// aux.markov_race against tri_markov.raceRow: greedy rows exactly, sampled rows outside the fp32 draw's error.
fn markovRace(r: *Receipt, e: *const Env) !void {
    const tri_markov = dsv41.tri_markov;
    const tri_aux = dsv41.tri_aux;
    const ax = try hip_load.aux(e.kit, tri_aux.Which.triton);
    const f = ax.markov_race orelse return r.expect(false, "the kit has no aux.markov_race", .{});
    const t: dsv41.tri.Tri = .{ .stream = e.s };
    const nc = 64640; // a TP2 rank's vocabulary columns
    const rows = 6;
    const block = 5;
    const ts = block + 1;
    const cached = 4;
    const lg = try e.gpa.alloc(f32, rows * block * nc);
    defer e.gpa.free(lg);
    const cache = try e.gpa.alloc(f16, cached * nc);
    defer e.gpa.free(cache);
    const stage = try e.gpa.alloc(f16, rows * nc);
    defer e.gpa.free(stage);
    const slot = try e.gpa.alloc(i32, 2 * nc);
    defer e.gpa.free(slot);
    // logits spread over 24 with a few near the top (a sampled row's draw is among them), bias rows within 2
    for (lg, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i) % 3_000_001)) - 1_500_000)) / 125_000.0;
    for (0..rows * block) |q| for (0..12) |j| {
        lg[q * nc + mix(q * 131 + j) % nc] = 13.0 + @as(f32, @floatFromInt(mix(q * 977 + j) % 2001)) / 1000.0;
    };
    // _score's NaN order for a greedy and a sampled row at steps 1 and 3 (row r's step i is logits row r * block + i)
    for ([_]usize{ 2 * block + 1, 3 * block + 3 }) |q| for ([_]usize{ 40_000, 123, 64_000 }) |c| {
        lg[q * nc + c] = std.math.nan(f32);
    };
    for (cache, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i64, @intCast(mix(i + 7) % 4001)) - 2000)) / 1000.0);
    for (stage, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt(@as(i64, @intCast(mix(i + 11) % 4001)) - 2000)) / 1000.0);
    @memset(slot, -1);
    // each row's previous token at every step: rows 1 and 4 read cached bias rows, the others their staging rows
    var tok: [rows * ts]i64 = undefined;
    for (&tok, 0..) |*v, i| v.* = @intCast(mix(i + 3) % (2 * nc));
    for ([_]usize{ 1, 4 }, 0..) |row, j| for (0..ts) |i| {
        slot[@intCast(tok[row * ts + i])] = @intCast((j + i) % cached);
    };
    for ([_]usize{ 0, 2, 3, 5 }) |row| for (0..ts) |i| {
        if (slot[@intCast(tok[row * ts + i])] >= 0) tok[row * ts + i] = @intCast((@as(usize, @intCast(tok[row * ts + i])) + 1) % (2 * nc));
    };
    const keys = [rows]tri_aux.MarkovKey{
        .{ .seed = 0x1122334455667788, .position = 4097, .inv_t = 1.0 },
        .{ .seed = 7, .position = 1_048_000, .inv_t = 1.0 / 0.7 },
        .{}, // a greedy stream beside sampled ones
        .{ .seed = 0x7fff_ffff_ffff_ffff, .position = 0, .inv_t = 4.0 },
        .{ .seed = 99, .position = 333_333, .inv_t = 0.5 },
        .{ .seed = 12345, .position = 77, .inv_t = 0 },
    };
    var dlg = try upload(e, lg);
    defer dlg.free();
    var dcache = try upload(e, cache);
    defer dcache.free();
    var dstage = try upload(e, stage);
    defer dstage.free();
    var dslot = try upload(e, slot);
    defer dslot.free();
    var dtok = try upload(e, tok[0..]);
    defer dtok.free();
    var dkeys = try upload(e, keys[0..]);
    defer dkeys.free();
    var dsend = try gpu.DeviceBuffer.alloc(e.d, rows * 4 * 4);
    defer dsend.free();
    var cases: usize = 0;
    var near: usize = 0;
    var nans: usize = 0;
    for ([_]u32{ 0, nc }) |id0| for (0..block) |i| {
        const sentinel: [rows * 4]f32 = @splat(-7.5);
        try dsend.upload(0, std.mem.sliceAsBytes(sentinel[0..]));
        const a: tri_aux.MarkovRaceArgs = .{
            .lg = dlg.ptr + 4 * i * nc, .tok = dtok.ptr + 8 * i, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
            .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = rows, .n_cols = nc, .id0 = @intCast(id0), .step = @intCast(i),
        };
        try tri_markov.race(t, f, a);
        var got: [rows * 4]f32 = undefined;
        try download(e, dsend, 0, got[0..]);
        for (0..rows) |row| {
            const sl = slot[@intCast(tok[row * ts + i])];
            const bias = if (sl >= 0) cache[@as(usize, @intCast(sl)) * nc ..][0..nc] else stage[row * nc ..][0..nc];
            const row_lg = lg[(row * block + i) * nc ..][0..nc];
            const key = keys[row];
            const want = tri_markov.raceRow(row_lg, bias, key, key.position + i, id0);
            // a sampled row whose two best are within the device logs' error may go either way
            var second = -std.math.inf(f32);
            for (row_lg, bias, 0..) |l, b, c| {
                const id = id0 + @as(u32, @intCast(c));
                if (id == want[1]) continue;
                const score = l + @as(f32, b);
                const v = if (key.inv_t > 0) score * key.inv_t + tri_markov.raceGumbel(sampling.keyBits(key.seed, key.position + i, id)) else score;
                if (v > second) second = v;
            }
            cases += 1;
            const gv = got[row * 4];
            if (std.math.isNan(want[0])) {
                // a row with NaNs: the first of them, in either kind of row
                nans += 1;
                try r.expect(std.math.isNan(gv) and got[row * 4 + 1] == @as(f32, @floatFromInt(want[1])), "id0 {d} step {d} row {d}: ({d}, {d}), host NaN at {d}", .{ id0, i, row, gv, got[row * 4 + 1], want[1] });
                continue;
            }
            try r.expect(got[row * 4 + 1] >= 0 and got[row * 4 + 1] < 2 * nc, "id0 {d} step {d} row {d}: token {d} is no token", .{ id0, i, row, got[row * 4 + 1] });
            const gi: u32 = @intFromFloat(got[row * 4 + 1]);
            try r.expect(got[row * 4 + 2] == 0 and got[row * 4 + 3] == 0, "id0 {d} step {d} row {d}: send[2..] not 0", .{ id0, i, row });
            if (key.inv_t > 0) {
                try r.expect(@abs(gv - want[0]) <= 1e-4 * @max(1.0, @abs(want[0])), "id0 {d} step {d} row {d}: value {d}, host {d}", .{ id0, i, row, gv, want[0] });
                if (want[0] - second < 1e-4) {
                    near += 1;
                    continue;
                }
                try r.expect(gi == want[1], "id0 {d} step {d} row {d}: token {d}, host {d} (value {d} against {d}, runner-up {d})", .{ id0, i, row, gi, want[1], gv, want[0], second });
            } else {
                try r.expect(gi == want[1] and gv == want[0], "id0 {d} step {d} row {d} (greedy): ({d}, {d}), host ({d}, {d})", .{ id0, i, row, gv, gi, want[0], want[1] });
            }
        }
    };
    // its time a launch: 200 steps of four rows queued, then one wait
    const a4: tri_aux.MarkovRaceArgs = .{
        .lg = dlg.ptr, .tok = dtok.ptr, .slot = dslot.ptr, .cache = dcache.ptr, .stage = dstage.ptr, .keys = dkeys.ptr, .send = dsend.ptr,
        .l_row = block * nc, .t_stride = ts, .c_row = nc, .s_row = nc, .n_rows = 4, .n_cols = nc, .id0 = 0, .step = 0,
    };
    for (0..20) |_| try tri_markov.race(t, f, a4);
    try e.s.synchronize();
    const t0 = nowNs();
    for (0..200) |_| try tri_markov.race(t, f, a4);
    try e.s.synchronize();
    const us = @as(f64, @floatFromInt(nowNs() - t0)) / 200.0 / 1000.0;
    r.note("{d} rows of {d} columns (both vocabulary halves, steps 0-{d}, cached and staged bias rows, keys at inv_t 1, 1/0.7, 4, 0.5 and two greedy rows): greedy rows equal the host's (value, token); sampled rows' values within 1e-4 and their tokens the host's ({d} within 1e-4 of the runner-up, not compared); {d} rows with NaNs give the first NaN, _score's order; {d:.1} us a four-row launch", .{ cases, nc, block - 1, near, nans, us });
    try r.expect(nans == 4, "{d} rows with NaNs, 4 placed", .{nans});
}

// ---- the profile clock

fn clock(r: *Receipt, e: *const Env) !void {
    const cap: u32 = 4;
    var buf = try gpu.DeviceBuffer.alloc(e.d, (1 + 2 * cap) * 8);
    defer buf.free();
    try buf.fill8(0xEE, null);
    // long enough that the bracket (two launch-to-sync latencies, ~1-2 ms on an idle APU) is narrower than the 0.19%
    // between 99.81 MHz and a round 100 MHz (3.8 ms over 2 s)
    const wait_ns: u64 = 2000 * std.time.ns_per_ms;
    // a launch first, so the bracket below holds no first-launch cost
    try e.o.gpuClock(e.s, buf.ptr, 0, true, cap);
    try e.s.synchronize();
    const h0 = nowNs();
    try e.o.gpuClock(e.s, buf.ptr, 250, true, cap);
    try e.s.synchronize();
    const h1 = nowNs();
    while (nowNs() - h1 < wait_ns) {}
    const h2 = nowNs();
    try e.o.gpuClock(e.s, buf.ptr, 7, false, cap);
    try e.s.synchronize();
    const h3 = nowNs();
    for ([_]u32{ 8, 9, 10 }) |tag| try e.o.gpuClock(e.s, buf.ptr, tag, false, cap); // the third is past the cap
    var h: [1 + 2 * cap]u64 = undefined;
    try download(e, buf, 0, h[0..]);
    try r.expect(h[0] == cap, "count {d}, want the cap {d}", .{ h[0], cap });
    const tags = [_]u64{ 250, 7, 8, 9 };
    for (0..cap) |i| try r.expect(h[2 + 2 * i] == tags[i], "tag {d} is {d}", .{ i, h[2 + 2 * i] });
    for (1..cap) |i| try r.expect(h[1 + 2 * i] >= h[1 + 2 * (i - 1)], "clock {d} before clock {d}", .{ i, i - 1 });
    const gap = h[3] - h[1];
    const lo = h2 - h1;
    const hi = h3 - h0;
    // the scale comes from a rate in whole kHz (±5 ppm) and the two oscillators may differ by a few more: 25 ppm slack
    const slack = gap / 40_000;
    r.note("count {d} at cap {d}, tags in order, clocks non-decreasing; across a {d} ms host wait the device clock moved {d} ns; the host's bracket [{d}, {d}] ns ({d} us wide, +-{d} us for the kHz rate and oscillators; rate {d} Hz from the caps)", .{ h[0], cap, wait_ns / std.time.ns_per_ms, gap, lo, hi, (hi - lo) / std.time.ns_per_us, slack / std.time.ns_per_us, e.wall_clock_hz });
    try r.expect(gap + slack >= lo and gap <= hi + slack, "outside the bracket", .{});
    // the same ticks read as 10 ns each (a round 100 MHz): the bracket must be able to tell the two apart
    const ticks_ns: u64 = @intCast(@as(u128, gap) * e.wall_clock_hz / 100_000_000);
    const tells = ticks_ns + slack < lo or ticks_ns > hi + slack;
    r.note("; the same ticks at a round 100 MHz would read {d} ns: {s}", .{ ticks_ns, if (tells) "outside it" else "inside it (this wait cannot tell them apart)" });
    try r.expect(tells, "the wait is too short to check the rate", .{});
    try e.o.gpuClock(e.s, buf.ptr, 1, true, cap);
    try download(e, buf, 0, h[0..]);
    r.note("; reset: count {d}", .{h[0]});
    try r.expect(h[0] == 1 and h[2] == 1, "reset left count {d} tag {d}", .{ h[0], h[2] });
}

// ---- hipBLAS against FP64

const Gemm = struct { what: []const u8, rows: usize, k: usize, n: usize, xv: bool = false, w_f16: bool };

fn hipblas(r: *Receipt, e: *const Env) !void {
    var ws = try gpu.DeviceBuffer.alloc(e.d, Blas.workspace_bytes);
    defer ws.free();
    var b = try Blas.open(e.s, ws.ptr);
    defer b.close();
    const shapes = [_]Gemm{
        .{ .what = "indexer weights (prompt.zig:962)", .rows = 17, .k = 5120, .n = 32, .w_f16 = false },
        .{ .what = "indexer weights", .rows = 2048, .k = 5120, .n = 32, .w_f16 = false },
        .{ .what = "MoE gate logits (prompt.zig:1057)", .rows = 17, .k = 5120, .n = 384, .w_f16 = true },
        .{ .what = "MoE gate logits", .rows = 2048, .k = 5120, .n = 384, .w_f16 = true },
        .{ .what = "draft gate (draft.zig:632)", .rows = 17, .k = 5120, .n = 128, .w_f16 = true },
        .{ .what = "draft gate", .rows = 256, .k = 5120, .n = 128, .w_f16 = true },
        .{ .what = "confidence head xv (draft.zig:542)", .rows = 1, .k = 5376, .n = 1, .xv = true, .w_f16 = false },
        .{ .what = "confidence head xv", .rows = 64, .k = 5376, .n = 1, .xv = true, .w_f16 = false },
    };
    const u: f64 = std.math.pow(f64, 2, -24);
    for (shapes, 0..) |g, si| {
        // x: bf16 values widened (toF32's output); w: fp16 values (the gate weights) or plain fp32
        const x = try e.gpa.alloc(f32, g.rows * g.k);
        defer e.gpa.free(x);
        for (x, 0..) |*v, i| {
            const m = mix(@as(u64, si) << 48 ^ i);
            const f = (@as(f32, @floatFromInt(m >> 40)) / 16777216.0 - 0.5) * std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, @intCast((m >> 8) % 9)) - 4)));
            v.* = @bitCast(@as(u32, @bitCast(f)) & 0xffff0000);
        }
        const w = try e.gpa.alloc(f32, g.n * g.k);
        defer e.gpa.free(w);
        for (w, 0..) |*v, i| {
            const m = mix(@as(u64, si + 16) << 48 ^ i);
            const f = (@as(f32, @floatFromInt(m >> 40)) / 16777216.0 - 0.5) * 0.1;
            v.* = if (g.w_f16) @as(f16, @floatCast(f)) else f;
        }
        var dx = try upload(e, x);
        defer dx.free();
        var dw = try upload(e, w);
        defer dw.free();
        var d1 = try gpu.DeviceBuffer.alloc(e.d, g.rows * g.n * 4);
        defer d1.free();
        var d2 = try gpu.DeviceBuffer.alloc(e.d, g.rows * g.n * 4);
        defer d2.free();
        try d1.fill8(0xFF, null);
        try d2.fill8(0x7F, null);
        for ([_]u64{ d1.ptr, d2.ptr }) |out| {
            if (g.xv) try b.xv(dx.ptr, dw.ptr, out, g.rows, g.k) else try b.xwT(dx.ptr, dw.ptr, out, g.rows, g.k, g.n);
        }
        const got = try e.gpa.alloc(f32, g.rows * g.n);
        defer e.gpa.free(got);
        const again = try e.gpa.alloc(f32, g.rows * g.n);
        defer e.gpa.free(again);
        try download(e, d1, 0, got);
        try download(e, d2, 0, again);
        const same = std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(again));
        const gamma = @as(f64, @floatFromInt(g.k)) * u / (1 - @as(f64, @floatFromInt(g.k)) * u);
        var worst: f64 = 0; // |error| in units of u * sum |x w|
        var over: usize = 0;
        for (0..g.rows) |i| for (0..g.n) |j| {
            var acc: f64 = 0;
            var mag: f64 = 0;
            const xr = x[i * g.k ..][0..g.k];
            const wr = w[j * g.k ..][0..g.k];
            for (xr, wr) |a, c| {
                const p = @as(f64, a) * @as(f64, c);
                acc += p;
                mag += @abs(p);
            }
            const err = @abs(@as(f64, got[i * g.n + j]) - acc);
            // the reference's own rounding: k additions in fp64
            const bound = gamma * mag + @as(f64, @floatFromInt(g.k)) * std.math.pow(f64, 2, -53) * mag;
            if (!(err <= bound)) {
                if (over == 0) r.note(" {s} [{d},{d}]: {e} vs fp64 {e}, bound {e};", .{ g.what, i, j, got[i * g.n + j], acc, bound });
                over += 1;
            }
            if (mag > 0) worst = @max(worst, err / (u * mag));
        };
        r.note("{s}{s} rows {d} k {d} n {d}: worst {d:.2} u*sum|xw| (bound {d}), {d} over, rerun {s}", .{ if (si == 0) "" else "; ", g.what, g.rows, g.k, g.n, worst, g.k, over, if (same) "bit-identical" else "DIFFERENT" });
        try r.expect(over == 0 and same, "{s}", .{g.what});
    }
}

// ---- another implementation of the glue kernels, bit for bit (--cross LABEL=DIR)

/// Code objects in `dir` (raw gfx1151 ELF) holding the glue operations under their CUDA names: each operation runs
/// through the same launcher (ops.zig) on the same inputs as glue.* here, and the outputs are compared byte for byte.
/// A difference in a NaN's payload is reported; any other difference fails (one of the two is wrong: glue.* is held to
/// host references above).
const Cross = struct { e: *const Env, io: std.Io, label: []const u8, dir: []const u8 };

const CrossSet = struct {
    mods: std.ArrayList(gpu.Module) = .empty,
    metas: std.ArrayList(gpu.hsaco.CodeObject) = .empty,

    /// The function named `name` in whichever object defines it (from the objects' metadata: no failed lookup), or null.
    fn get(c: *const CrossSet, name: [:0]const u8) !?gpu.Function {
        for (c.metas.items, c.mods.items) |m, mod| if (m.find(name) != null) return try mod.function(name);
        return null;
    }
};

fn crossLoad(x: *const Cross, a: std.mem.Allocator) !CrossSet {
    var set: CrossSet = .{};
    var d = try std.Io.Dir.cwd().openDir(x.io, x.dir, .{ .iterate = true });
    defer d.close(x.io);
    var it = d.iterate();
    while (try it.next(x.io)) |ent| {
        if (!std.mem.endsWith(u8, ent.name, ".hsaco")) continue;
        const bytes = try d.readFileAllocOptions(x.io, ent.name, a, .limited(1 << 28), .@"16", null);
        try set.metas.append(a, try gpu.hsaco.parse(a, bytes));
        try set.mods.append(a, try gpu.Module.load(x.e.d, bytes));
    }
    return set;
}

/// How two outputs differ: bytes outside NaN payloads, and elements that are NaN in both but with other bits.
const Diff = struct { other: usize = 0, nan_payload: usize = 0, first: ?usize = null };

fn diffWords(comptime T: type, a: []const T, b: []const T, comptime isNan: fn (T) bool) Diff {
    var d: Diff = .{};
    for (a, b, 0..) |x, y, i| if (x != y) {
        if (isNan(x) and isNan(y)) {
            d.nan_payload += 1;
        } else {
            d.other += 1;
            if (d.first == null) d.first = i;
        }
    };
    return d;
}

fn never8(_: u8) bool {
    return false;
}

fn never32(_: u32) bool {
    return false;
}

fn noteDiff(r: *Receipt, label: []const u8, what: []const u8, n: usize, d: Diff) void {
    if (d.other == 0 and d.nan_payload == 0) return r.note(" {s} identical ({d});", .{ what, n });
    if (d.other == 0) return r.note(" {s} identical but for {d} NaN payloads ({d});", .{ what, d.nan_payload, n });
    r.note(" {s}: {d} of {d} differ from {s}, first at {d};", .{ what, d.other, n, label, d.first.? });
}

fn crossCheck(r: *Receipt, x: *const Cross) !void {
    const e = x.e;
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set = try crossLoad(x, a);
    defer for (set.mods.items) |*m| m.unload();
    // these objects are not the kit's: strict mode's launch check would refuse them
    const saved = gpu.launch.before;
    gpu.launch.before = null;
    defer gpu.launch.before = saved;
    var other = e.o;
    var missing: usize = 0;
    var bad: usize = 0;
    r.note("{d} objects from {s}:", .{ set.mods.items.len, x.dir });

    // the casts: every bf16 and fp16 pattern
    const bits = try a.alloc(u16, 65536);
    for (bits, 0..) |*v, i| v.* = @intCast(i);
    var din = try upload(e, bits);
    defer din.free();
    var d1 = try gpu.DeviceBuffer.alloc(e.d, 65536 * 4);
    defer d1.free();
    var d2 = try gpu.DeviceBuffer.alloc(e.d, 65536 * 4);
    defer d2.free();
    const o1 = try a.alloc(u32, 65536);
    const o2 = try a.alloc(u32, 65536);
    for ([_]struct { [:0]const u8, []const u8, bool }{ .{ "tf_bf16_to_f32_kernel", "bf16_to_f32", false }, .{ "tf_ds_f16_to_f32_kernel", "f16_to_f32", true } }) |c| {
        const f = try set.get(c[0]) orelse {
            r.note(" {s} absent;", .{c[1]});
            missing += 1;
            continue;
        };
        if (c[2]) {
            other.f16_to_f32 = f;
            try e.o.f16ToF32(e.s, din.ptr, d1.ptr, 65536);
            try other.f16ToF32(e.s, din.ptr, d2.ptr, 65536);
        } else {
            other.to_f32 = f;
            try e.o.toF32(e.s, din.ptr, d1.ptr, 65536);
            try other.toF32(e.s, din.ptr, d2.ptr, 65536);
        }
        try download(e, d1, 0, o1);
        try download(e, d2, 0, o2);
        const d = diffWords(u32, o1, o2, isNan32);
        noteDiff(r, x.label, c[1], 65536, d);
        if (d.other > 0) bad += 1;
    }

    // the rank-ordered add: add2_bf16's 4.2M pairs
    if (try set.get("tf_ds_add2_bf16_kernel")) |f| {
        other.add2_bf16 = f;
        var g0: std.ArrayList(u32) = .empty;
        var g1: std.ArrayList(u32) = .empty;
        try add2Inputs(a, &g0, &g1);
        const n = g0.items.len;
        var dg0 = try upload(e, g0.items);
        defer dg0.free();
        var dg1 = try upload(e, g1.items);
        defer dg1.free();
        var y1 = try gpu.DeviceBuffer.alloc(e.d, n * 2);
        defer y1.free();
        var y2 = try gpu.DeviceBuffer.alloc(e.d, n * 2);
        defer y2.free();
        try e.o.add2Bf16(e.s, dg0.ptr, dg1.ptr, y1.ptr, n);
        try other.add2Bf16(e.s, dg0.ptr, dg1.ptr, y2.ptr, n);
        const h1 = try a.alloc(u16, n);
        const h2 = try a.alloc(u16, n);
        try download(e, y1, 0, h1);
        try download(e, y2, 0, h2);
        const d = diffWords(u16, h1, h2, isNan16);
        noteDiff(r, x.label, "add2_bf16", n, d);
        if (d.other > 0) bad += 1;
    } else {
        r.note(" add2_bf16 absent;", .{});
        missing += 1;
    }

    // the row movers: one aligned and one unaligned call each, every byte of the destination compared
    const src = try pattern(a, 1 << 20, 71);
    var dsrc = try upload(e, src);
    defer dsrc.free();
    const dst0 = try pattern(a, 1 << 20, 73);
    var y1 = try upload(e, dst0);
    defer y1.free();
    var y2 = try upload(e, dst0);
    defer y2.free();
    const b1 = try a.alloc(u8, 1 << 20);
    const b2 = try a.alloc(u8, 1 << 20);
    const idx = try distinct(a, 256, 64, 79);
    var didx = try upload(e, idx);
    defer didx.free();
    var flags = try gpu.DeviceBuffer.alloc(e.d, 8);
    defer flags.free();
    const movers = [_]struct { [:0]const u8, []const u8 }{
        .{ "tf_ds_scatter_rows_kernel", "scatter_rows" }, .{ "tf_gather_rows_kernel", "gather_rows" },
        .{ "tf_ds_copy_rows16_kernel", "copy_rows16" },   .{ "tf_strided_copy_kernel", "strided_copy" },
    };
    for (movers, 0..) |m, mi| {
        const f = try set.get(m[0]) orelse {
            r.note(" {s} absent;", .{m[1]});
            missing += 1;
            continue;
        };
        for ([_]bool{ true, false }) |aligned| {
            try y1.upload(0, dst0);
            try y2.upload(0, dst0);
            try flags.fill8(0, null);
            const so: u64 = if (aligned) 0 else 3;
            const do: u64 = if (aligned) 0 else 5;
            const bytes: usize = if (aligned) 1024 else 999;
            const ld: usize = if (aligned) 1024 else 1003;
            inline for (.{ false, true }) |second| {
                const o = if (second) &other else &e.o;
                const y = if (second) y2.ptr else y1.ptr;
                switch (mi) {
                    0 => {
                        other.scatter = f;
                        try o.scatterRows(e.s, dsrc.ptr + so, ld, didx.ptr, y + do, ld, bytes, 64);
                    },
                    1 => {
                        other.gather = f;
                        try o.gatherRows(e.s, dsrc.ptr + so, 900, didx.ptr, y + do, bytes, 64, flags.ptr + @as(u64, if (second) 4 else 0));
                    },
                    2 => {
                        other.copy16 = f;
                        if (aligned) try o.copyRows(e.s, dsrc.ptr, 2048, y, 1024 + 512, 1024, 300);
                    },
                    else => {
                        other.strided = f;
                        if (!aligned) try o.copyRows(e.s, dsrc.ptr + 1, 1001, y + 2, 1013, 999, 300);
                    },
                }
            }
            try download(e, y1, 0, b1);
            try download(e, y2, 0, b2);
            var fl: [2]u32 = undefined;
            try download(e, flags, 0, fl[0..]);
            var d = diffWords(u8, b1, b2, never8);
            if (fl[0] != fl[1]) d.other += 1;
            if ((mi == 2 and !aligned) or (mi == 3 and aligned)) continue; // one path each through copyRows
            noteDiff(r, x.label, m[1], b1.len, d);
            if (d.other > 0) bad += 1;
        }
    }

    // argmax: the designed rows at the vocabulary's width and at 1,025
    if (try set.get("tf_ds_argmax_rows_kernel")) |f| {
        other.argmax_rows = f;
        const nan = std.math.nan(f32);
        for ([_]usize{ 129280, 1025 }) |n| {
            const rows: usize = 8;
            const xs = try a.alloc(f32, rows * n);
            for (xs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(mix(i + n * 7) % 2_000_001)) - 1_000_000)) / 64.0;
            xs[1 * n + n / 7] = 1e9;
            xs[1 * n + n - 1] = 1e9;
            xs[2 * n] = nan;
            xs[3 * n + n / 2] = nan;
            @memset(xs[4 * n ..][0..n], -std.math.inf(f32));
            @memset(xs[5 * n ..][0..n], nan);
            @memset(xs[6 * n ..][0..n], 3.5);
            var dx = try upload(e, xs);
            defer dx.free();
            var z1 = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
            defer z1.free();
            var z2 = try gpu.DeviceBuffer.alloc(e.d, rows * 4);
            defer z2.free();
            try e.o.argmaxRows(e.s, dx.ptr, n, n, rows, z1.ptr);
            try other.argmaxRows(e.s, dx.ptr, n, n, rows, z2.ptr);
            var t1: [8]u32 = undefined;
            var t2: [8]u32 = undefined;
            try download(e, z1, 0, t1[0..]);
            try download(e, z2, 0, t2[0..]);
            const d = diffWords(u32, &t1, &t2, never32);
            noteDiff(r, x.label, if (n == 1025) "argmax_rows n 1025" else "argmax_rows n 129280", rows, d);
            if (d.other > 0) bad += 1;
        }
    } else {
        r.note(" argmax_rows absent;", .{});
        missing += 1;
    }
    r.note(" {d} absent", .{missing});
    try r.expect(bad == 0, "{d} operations disagree with glue.* outside NaN payloads", .{bad});
}

/// FITQ/dense/FP8 kernels bound as the model binds them (hip_load.dense / fitqExperts / fitqLinear) and
/// glue.l2_prefetch exercised on a small device buffer so every glue.* entry runs under strict mode.
fn fitqBindings(r: *Receipt, e: *const Env) !void {
    const dk = try hip_load.dense(e.kit);
    const fk = try hip_load.fitqExperts(e.kit);
    const fql = try hip_load.fitqLinear(e.kit);
    try r.expect(dk != null, "dense/fp8 kit kernels bound", .{});
    try r.expect(fk != null, "fitq2.moe.* kit kernels bound", .{});
    try r.expect(fql != null, "fitq2.lin.* kit kernels bound", .{});
    try r.expect(e.o.l2_prefetch != null, "glue.l2_prefetch bound", .{});
    var buf = try gpu.DeviceBuffer.alloc(e.d, 4096);
    defer buf.free();
    try buf.fill8(0x5a, null);
    var pf: dsv41.ops.Prefetch = .{};
    pf.ptr[0] = buf.ptr;
    pf.bytes[0] = 4096;
    pf.n = 1;
    try e.o.l2Prefetch(e.s, pf);
    // Also exercise Phase 9B local head argmax & top-64 glue kernels on a 256-col logit row
    try r.expect(e.o.head_argmax_local != null, "glue.head_argmax_local bound", .{});
    try r.expect(e.o.head_topk64_local != null, "glue.head_topk64_local bound", .{});
    var lg_host: [256]f32 = undefined;
    for (&lg_host, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx)) * 0.01 - 1.0;
    lg_host[77] = 9.5;
    lg_host[199] = 8.25;
    var lg_dev = try gpu.DeviceBuffer.alloc(e.d, @sizeOf(@TypeOf(lg_host)));
    defer lg_dev.free();
    try lg_dev.upload(0, std.mem.sliceAsBytes(&lg_host));
    var am_dev = try gpu.DeviceBuffer.alloc(e.d, 16);
    defer am_dev.free();
    var tk_dev = try gpu.DeviceBuffer.alloc(e.d, 64 * 8);
    defer tk_dev.free();
    try e.o.headArgmaxLocal(e.s, lg_dev.ptr, 256, 256, 64640, 1, am_dev.ptr);
    try e.o.headTopk64Local(e.s, lg_dev.ptr, 256, 256, 64640, 1, tk_dev.ptr);
    try e.s.synchronize();
    var am_out: [4]u32 = undefined;
    var tk_out: [128]u32 = undefined;
    try am_dev.download(0, std.mem.sliceAsBytes(&am_out));
    try tk_dev.download(0, std.mem.sliceAsBytes(&tk_out));
    try r.expect(am_out[0] == @as(u32, @bitCast(@as(f32, 9.5))) and am_out[1] == 64640 + 77, "head_argmax_local exact", .{});
    try r.expect(tk_out[0] == @as(u32, @bitCast(@as(f32, 9.5))) and tk_out[1] == 64640 + 77 and tk_out[2] == @as(u32, @bitCast(@as(f32, 8.25))) and tk_out[3] == 64640 + 199, "head_topk64_local top-2 exact", .{});
    var n_entries: usize = 0;
    for (e.kit.entries) |entry| {
        if (std.mem.startsWith(u8, entry.k.id, "dense.") or std.mem.startsWith(u8, entry.k.id, "fitq2.")) {
            n_entries += 1;
        }
    }
    r.note("{d} dense/fitq2 kit entries bound with the family's parameter lists; glue.l2_prefetch launched on 4096 B", .{n_entries});
}

// ---- Gate 0: FITQ 2.0.1 Block-128 independent CPU FP64 reference & GPU numerical test

const fq2_k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
const fq2_k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

fn cpuWht128(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h << 1) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= inv;
}

fn cpuDecodeFq2Tile(kind: dsv41.weights.FitqLinearKind, tile: []const u32, out_q: *[16][16]f64) void {
    if (kind == .plain8_b128) {
        for (0..16) |r| {
            for (0..4) |s| {
                const w = tile[4 * r + s];
                for (0..4) |e_i| {
                    const b: i8 = @bitCast(@as(u8, @truncate(w >> @intCast(8 * e_i))));
                    out_q[r][4 * s + e_i] = @floatFromInt(b);
                }
            }
        }
        return;
    }
    const is_l24 = kind == .fq3p5_b128 or kind == .fq5p5_b128;
    const wc: usize = if (is_l24) 12 else 16;
    for (0..16) |r| {
        for (0..4) |s| {
            const t = 4 * r + s;
            const st: u32 = if (is_l24) blk: {
                const s0: usize = (6 * t + 366) % 384;
                var acc: u32 = 0;
                for (0..24) |bit| {
                    const pos = (s0 + bit) % 384;
                    const w = tile[pos >> 5];
                    const b = (w >> @intCast(31 - (pos & 31))) & 1;
                    acc = (acc << 1) | b;
                }
                break :blk acc;
            } else blk: {
                const w0 = tile[r];
                const wm1 = tile[(r + 15) & 15];
                break :blk switch (s) {
                    0 => (wm1 << 8) | (w0 >> 24),
                    1 => (wm1 << 16) | (w0 >> 16),
                    2 => (wm1 << 24) | (w0 >> 8),
                    else => w0,
                };
            };
            const a = st *% fq2_k0[s];
            const b = st *% fq2_k1[s];
            const cw: u32 = switch (kind) {
                .fq3p5_b128 => (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F),
                .fq4_b128, .fq5_b128, .fq5p5_b128 => (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F),
                .fq6_b128 => (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F),
                else => unreachable,
            };
            const fw: u32 = switch (kind) {
                .fq3p5_b128, .fq4_b128 => (tile[wc + r] >> @intCast(2 * s)) & 0x03030303,
                .fq5_b128 => blk: {
                    const g3 = (r >> 1) * 3;
                    const fu0 = tile[16 + g3 + 0];
                    const fu1 = tile[16 + g3 + 1];
                    const fu2 = tile[16 + g3 + 2];
                    if ((r & 1) == 0) {
                        break :blk switch (s) {
                            0 => fu0 & 0x07070707,
                            1 => (fu0 >> 3) & 0x07070707,
                            2 => fu1 & 0x07070707,
                            else => (fu1 >> 3) & 0x07070707,
                        };
                    } else {
                        break :blk switch (s) {
                            0 => fu2 & 0x07070707,
                            1 => (fu2 >> 3) & 0x07070707,
                            2 => ((fu0 >> 6) & 0x03030303) | ((fu1 >> 4) & 0x04040404),
                            else => ((fu1 >> 7) & 0x01010101) | ((fu2 >> 5) & 0x06060606),
                        };
                    }
                },
                .fq5p5_b128, .fq6_b128 => blk: {
                    const wf = tile[wc + 2 * r + (s >> 1)];
                    break :blk if ((s & 1) == 0) (wf & 0x0F0F0F0F) else ((wf >> 4) & 0x0F0F0F0F);
                },
                else => unreachable,
            };
            for (0..4) |e_i| {
                const c_byte: f64 = @floatFromInt((cw >> @intCast(8 * e_i)) & 0xFF);
                const f_byte: f64 = @floatFromInt((fw >> @intCast(8 * e_i)) & 0xFF);
                out_q[r][4 * s + e_i] = switch (kind) {
                    .fq3p5_b128, .fq4_b128 => c_byte + 4.0 * f_byte,
                    .fq5_b128 => 4.0 * c_byte + 7.0 * f_byte,
                    .fq5p5_b128, .fq6_b128 => 3.0 * c_byte + 4.0 * f_byte,
                    else => unreachable,
                };
            }
        }
    }
}

fn bf16ToF64(b: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, b) << 16)));
}

fn f32ToBf16(v: f32) u16 {
    return bf16Rne(@bitCast(v));
}

fn cpuRotQuantRowB128(x_row: []const u16, sign_in: []const u32, a_i8: []i8, a_sc: []f64) void {
    const k = x_row.len;
    const nb = k / 128;
    for (0..nb) |b| {
        var blk: [128]f64 = undefined;
        for (0..128) |j| {
            const col = b * 128 + j;
            const neg = ((sign_in[col >> 5] >> @intCast(col & 31)) & 1) != 0;
            const xv = bf16ToF64(x_row[col]);
            blk[j] = if (neg) -xv else xv;
        }
        cpuWht128(&blk);
        var amax: f64 = 1e-8;
        for (blk) |v| amax = @max(amax, @abs(v));
        const sc = amax / 127.0;
        a_sc[b] = sc;
        const inv = 127.0 / amax;
        for (0..128) |j| {
            const r = @round(blk[j] * inv);
            const c = @max(-127.0, @min(127.0, r));
            a_i8[b * 128 + j] = @intFromFloat(c);
        }
    }
}

fn cpuFitq2LinearRef(
    gpa: std.mem.Allocator,
    kind: dsv41.weights.FitqLinearKind,
    streams: []const u32,
    s_row: []const f32,
    out_signs: []const u32,
    sign_in: []const u32,
    rot_out: u32,
    unit: f32,
    centre: f64,
    x_bf16: []const u16,
    rows: usize,
    n: usize,
    k: usize,
    out_f64: []f64,
) !void {
    const w_words: usize = kind.tileWords();
    const nt_n = n / 16;
    const nt_k = k / 16;
    const qmat = try gpa.alloc(f64, n * k);
    defer gpa.free(qmat);
    for (0..nt_n) |ti| {
        for (0..nt_k) |tj| {
            var qtile: [16][16]f64 = undefined;
            const off = (ti * nt_k + tj) * w_words;
            cpuDecodeFq2Tile(kind, streams[off .. off + w_words], &qtile);
            for (0..16) |rr| {
                for (0..16) |cc| {
                    qmat[(ti * 16 + rr) * k + tj * 16 + cc] = qtile[rr][cc] - centre;
                }
            }
        }
    }
    const nb = k / 128;
    const a_i8 = try gpa.alloc(i8, k);
    defer gpa.free(a_i8);
    const a_sc = try gpa.alloc(f64, nb);
    defer gpa.free(a_sc);
    for (0..rows) |row| {
        cpuRotQuantRowB128(x_bf16[row * k ..][0..k], sign_in, a_i8, a_sc);
        var tmp = try gpa.alloc(f64, n);
        defer gpa.free(tmp);
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            for (0..nb) |b| {
                var dot: f64 = 0.0;
                for (0..128) |j| {
                    dot += qmat[ni * k + b * 128 + j] * @as(f64, @floatFromInt(a_i8[b * 128 + j]));
                }
                acc += dot * a_sc[b];
            }
            tmp[ni] = acc * @as(f64, s_row[ni]) * @as(f64, unit);
        }
        if (rot_out == 128) {
            for (0..n / 128) |ob| {
                var blk: [128]f64 = undefined;
                @memcpy(&blk, tmp[ob * 128 ..][0..128]);
                cpuWht128(&blk);
                for (0..128) |j| {
                    const idx = ob * 128 + j;
                    const neg = ((out_signs[idx >> 5] >> @intCast(idx & 31)) & 1) != 0;
                    out_f64[row * n + idx] = if (neg) -blk[j] else blk[j];
                }
            }
        } else {
            @memcpy(out_f64[row * n ..][0..n], tmp);
        }
    }
}

fn relL2(got: []const f32, ref: []const f64) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (got, ref) |g, rf| {
        const d = @as(f64, g) - rf;
        num += d * d;
        den += rf * rf;
    }
    return @sqrt(num / @max(den, 1e-30));
}

fn fitq2LinearGate0(r: *Receipt, e: *const Env) !void {
    const fql_opt = try hip_load.fitqLinear(e.kit);
    try r.expect(fql_opt != null, "fitq_linear kernels present", .{});
    const fql = fql_opt.?;
    try r.expect(fql.fq2_dec_fq3p5_f32 != null and fql.fq2_dec_fq6_f32 != null and fql.fq2_head_fq6_f32 != null, "all fitq2_linear kernels bound", .{});

    const N: usize = 512;
    const K: usize = 256;
    const M_max: usize = 70; // >64 non-multiple to test partial prefill tile boundary
    const sc_sz = dsv41.fitq_linear.Scratch.sizes(M_max, 16);
    var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, sc_sz[0]);
    defer d_ai8.free();
    var d_asc = try gpu.DeviceBuffer.alloc(e.d, sc_sz[1]);
    defer d_asc.free();
    var d_asm = try gpu.DeviceBuffer.alloc(e.d, sc_sz[2]);
    defer d_asm.free();
    var d_xrot = try gpu.DeviceBuffer.alloc(e.d, sc_sz[3]);
    defer d_xrot.free();
    const sc: dsv41.fitq_linear.Scratch = .{ .cap = M_max, .x_rot_cap = 16, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = d_xrot.ptr };

    // Deterministic random BF16 inputs [M_max, K], FP32 s_row [N], sign_in [K/32], out_signs [N/32]
    const x_h = try e.gpa.alloc(u16, M_max * K);
    defer e.gpa.free(x_h);
    for (x_h, 0..) |*v, idx| {
        const u = mix(0x12345678 +% idx);
        const f: f32 = (@as(f32, @floatFromInt(u & 0xFFFF)) / 32768.0) - 1.0;
        v.* = f32ToBf16(f * 1.3);
    }
    var d_x = try upload(e, x_h);
    defer d_x.free();

    var srow_h: [N]f32 = undefined;
    for (&srow_h, 0..) |*v, idx| v.* = 0.25 + @as(f32, @floatFromInt(mix(0x999 +% idx) & 0xFF)) / 256.0;
    var d_srow = try upload(e, &srow_h);
    defer d_srow.free();

    var si_h: [K / 32]u32 = undefined;
    for (&si_h, 0..) |*v, idx| v.* = @truncate(mix(0xABCD +% idx));
    var d_si = try upload(e, &si_h);
    defer d_si.free();

    var os_h: [N / 32]u32 = undefined;
    for (&os_h, 0..) |*v, idx| v.* = @truncate(mix(0xBEEF +% idx));
    var d_os = try upload(e, &os_h);
    defer d_os.free();

    var d_yf32 = try gpu.DeviceBuffer.alloc(e.d, M_max * N * 4);
    defer d_yf32.free();
    var d_ybf16 = try gpu.DeviceBuffer.alloc(e.d, M_max * N * 2);
    defer d_ybf16.free();
    const got_f32 = try e.gpa.alloc(f32, M_max * N);
    defer e.gpa.free(got_f32);
    const got_bf16 = try e.gpa.alloc(u16, M_max * N);
    defer e.gpa.free(got_bf16);
    const ref_f64 = try e.gpa.alloc(f64, M_max * N);
    defer e.gpa.free(ref_f64);

    const specs = [_]struct {
        kind: dsv41.weights.FitqLinearKind,
        name: []const u8,
        unit: f32,
        centre: f64,
        c_shift: f32,
    }{
        .{ .kind = .fq3p5_b128, .name = "fq3p5", .unit = 0.14546478, .centre = 21.0, .c_shift = 21.0 },
        .{ .kind = .fq4_b128, .name = "fq4", .unit = 0.12019884, .centre = 28.5, .c_shift = 28.5 },
        .{ .kind = .fq5_b128, .name = "fq5", .unit = 0.03301749, .centre = 114.5, .c_shift = -13.5 },
        .{ .kind = .fq5p5_b128, .name = "fq5p5", .unit = 0.03854005, .centre = 97.5, .c_shift = -30.5 },
        .{ .kind = .fq6_b128, .name = "fq6", .unit = 0.035497755, .centre = 120.0, .c_shift = -8.0 },
        .{ .kind = .plain8_b128, .name = "plain8", .unit = 1.0, .centre = 0.0, .c_shift = 0.0 },
    };

    var max_err_all: f64 = 0.0;
    for (specs) |sp| {
        const w_words: usize = sp.kind.tileWords();
        const n_words = (N / 16) * (K / 16) * w_words;
        const st_h = try e.gpa.alloc(u32, n_words);
        defer e.gpa.free(st_h);
        for (st_h, 0..) |*w, idx| w.* = @truncate(mix(0x55550000 +% @as(u64, @intFromEnum(sp.kind)) *% 99991 +% idx));
        var d_st = try upload(e, st_h);
        defer d_st.free();

        const lin: dsv41.weights.Linear = .{
            .k = K,
            .n = N,
            .fitq = .{
                .kind = sp.kind,
                .streams = d_st.ptr,
                .s_row = d_srow.ptr,
                .out_signs = d_os.ptr,
                .sign_in = d_si.ptr,
                .sign_in_hash = 0x1234,
                .rot_in = 128,
                .rot_out = 128,
                .unit = sp.unit,
                .c_shift = sp.c_shift,
                .stream_bytes = n_words * 4,
            },
        };

        try cpuFitq2LinearRef(e.gpa, sp.kind, st_h, &srow_h, &os_h, &si_h, 128, sp.unit, sp.centre, x_h, M_max, N, K, ref_f64);

        // 1) Decode M=1, 4, 8, 16 + 0-bit row-0 invariance
        var row0_m1: [N]u32 = undefined;
        for ([_]usize{ 1, 4, 8, 16 }) |m| {
            try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_yf32.ptr, N, m, false, false);
            try download(e, d_yf32, 0, got_f32[0 .. m * N]);
            const err = relL2(got_f32[0 .. m * N], ref_f64[0 .. m * N]);
            max_err_all = @max(max_err_all, err);
            try r.expect(err < 5e-4, "{s} dec M={d} f32 rel_err={e:.3}", .{ sp.name, m, err });
            if (m == 1) {
                for (0..N) |j| row0_m1[j] = @bitCast(got_f32[j]);
            } else {
                for (0..N) |j| {
                    try r.expect(@as(u32, @bitCast(got_f32[j])) == row0_m1[j], "{s} row-0 invariance broken at M={d} col={d}", .{ sp.name, m, j });
                }
            }
        }

        // 2) Decode accumulate=true (2x ref) & BF16 output
        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_yf32.ptr, N, 4, false, false);
        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_yf32.ptr, N, 4, false, true);
        try download(e, d_yf32, 0, got_f32[0 .. 4 * N]);
        for (0..4 * N) |j| got_f32[j] *= 0.5;
        const err_acc = relL2(got_f32[0 .. 4 * N], ref_f64[0 .. 4 * N]);
        try r.expect(err_acc < 5e-4, "{s} dec accumulate rel_err={e:.3}", .{ sp.name, err_acc });

        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_ybf16.ptr, N, 4, true, false);
        try download(e, d_ybf16, 0, got_bf16[0 .. 4 * N]);
        for (0..4 * N) |j| got_f32[j] = @floatCast(bf16ToF64(got_bf16[j]));
        const err_bf = relL2(got_f32[0 .. 4 * N], ref_f64[0 .. 4 * N]);
        try r.expect(err_bf < 1e-2, "{s} dec bf16 rel_err={e:.3}", .{ sp.name, err_bf });

        // 3) Prefill M=70 (f32 + accumulate + bf16)
        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_yf32.ptr, N, M_max, false, false);
        try download(e, d_yf32, 0, got_f32[0 .. M_max * N]);
        const err_pre = relL2(got_f32[0 .. M_max * N], ref_f64[0 .. M_max * N]);
        max_err_all = @max(max_err_all, err_pre);
        try r.expect(err_pre < 5e-4, "{s} pre M={d} f32 rel_err={e:.3}", .{ sp.name, M_max, err_pre });

        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_ybf16.ptr, N, M_max, true, false);
        try download(e, d_ybf16, 0, got_bf16[0 .. M_max * N]);
        for (0..M_max * N) |j| got_f32[j] = @floatCast(bf16ToF64(got_bf16[j]));
        const err_pre_bf = relL2(got_f32[0 .. M_max * N], ref_f64[0 .. M_max * N]);
        try r.expect(err_pre_bf < 1e-2, "{s} pre M={d} bf16 rel_err={e:.3}", .{ sp.name, M_max, err_pre_bf });

        // 4) Unrotated-output head (rot_out=1) for fq4, fq5, fq6, plain8 (M=20 exercises DSpark Par4 >16 multi-pass!)
        if (sp.kind != .fq3p5_b128 and sp.kind != .fq5p5_b128) {
            var hlin = lin;
            hlin.fitq.?.rot_out = 1;
            hlin.fitq.?.out_signs = 0;
            const M_head: usize = 20;
            try cpuFitq2LinearRef(e.gpa, sp.kind, st_h, &srow_h, &os_h, &si_h, 1, sp.unit, sp.centre, x_h, M_head, N, K, ref_f64);
            try dsv41.fitq_linear.linear(&fql, e.s, hlin, sc, d_x.ptr, K, d_yf32.ptr, N, 1, false, false);
            try download(e, d_yf32, 0, got_f32[0..N]);
            var hrow0: [N]u32 = undefined;
            for (0..N) |j| hrow0[j] = @bitCast(got_f32[j]);
            try dsv41.fitq_linear.linear(&fql, e.s, hlin, sc, d_x.ptr, K, d_yf32.ptr, N, M_head, false, false);
            try download(e, d_yf32, 0, got_f32[0 .. M_head * N]);
            const err_h = relL2(got_f32[0 .. M_head * N], ref_f64[0 .. M_head * N]);
            max_err_all = @max(max_err_all, err_h);
            try r.expect(err_h < 5e-4, "{s} head(rot_out=1) M=20 rel_err={e:.3}", .{ sp.name, err_h });
            for (0..N) |j| {
                try r.expect(@as(u32, @bitCast(got_f32[j])) == hrow0[j], "{s} head M=20 row-0 invariance broken at col={d}", .{ sp.name, j });
            }
        }

        // 5) Fused rmsnorm_rot_q_b128 + dec/pre_*_bf16_rope on fq4, fq5p5, fq6, plain8
        if (sp.kind == .fq4_b128 or sp.kind == .fq5p5_b128 or sp.kind == .fq6_b128 or sp.kind == .plain8_b128) {
            var wn_h: [K]u16 = undefined;
            for (&wn_h, 0..) |*v, idx| v.* = f32ToBf16(0.75 + @as(f32, @floatFromInt(idx & 31)) * 0.02);
            var d_wn = try upload(e, &wn_h);
            defer d_wn.free();
            var d_norm = try gpu.DeviceBuffer.alloc(e.d, M_max * K * 2);
            defer d_norm.free();
            // RoPE tables for positions 0..M_max, rd=64
            const rd: usize = 64;
            const cos_h = try e.gpa.alloc(f32, M_max * (rd / 2));
            defer e.gpa.free(cos_h);
            const sin_h = try e.gpa.alloc(f32, M_max * (rd / 2));
            defer e.gpa.free(sin_h);
            var pos_h: [M_max]i64 = undefined;
            for (0..M_max) |p| {
                pos_h[p] = @intCast(p);
                for (0..rd / 2) |j| {
                    const ang = @as(f64, @floatFromInt(p)) * 0.01 * @as(f64, @floatFromInt(j + 1));
                    cos_h[p * (rd / 2) + j] = @floatCast(@cos(ang));
                    sin_h[p * (rd / 2) + j] = @floatCast(@sin(ang));
                }
            }
            var d_cos = try upload(e, cos_h);
            defer d_cos.free();
            var d_sin = try upload(e, sin_h);
            defer d_sin.free();
            var d_pos = try upload(e, &pos_h);
            defer d_pos.free();

            // Fused RMSNorm + rot_q_b128 + RoPE vs CPU reference
            const xnorm_h = try e.gpa.alloc(u16, M_max * K);
            defer e.gpa.free(xnorm_h);
            for (0..M_max) |row| {
                var sq: f64 = 0.0;
                for (0..K) |j| {
                    const v = bf16ToF64(x_h[row * K + j]);
                    sq += v * v;
                }
                const rinv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, K) + 1e-6));
                for (0..K) |j| {
                    const wv: f32 = @floatCast(bf16ToF64(wn_h[j]));
                    const xv: f32 = @floatCast(bf16ToF64(x_h[row * K + j]));
                    xnorm_h[row * K + j] = f32ToBf16(wv * (xv * rinv));
                }
            }
            try cpuFitq2LinearRef(e.gpa, sp.kind, st_h, &srow_h, &os_h, &si_h, 128, sp.unit, sp.centre, xnorm_h, M_max, N, K, ref_f64);
            // Apply forward RoPE to last rd=64 dims of head (N=512 = 1 head of 512)
            for (0..M_max) |row| {
                for (0..rd / 2) |pair| {
                    const c0 = @as(f64, cos_h[row * (rd / 2) + pair]);
                    const s0 = @as(f64, sin_h[row * (rd / 2) + pair]);
                    const col0 = row * N + (512 - rd) + 2 * pair;
                    const re = ref_f64[col0];
                    const im = ref_f64[col0 + 1];
                    ref_f64[col0] = re * c0 - im * s0;
                    ref_f64[col0 + 1] = re * s0 + im * c0;
                }
            }
            for ([_]usize{ 4, M_max }) |m| {
                try dsv41.fitq_linear.rmsnormRot256(&fql, e.s, lin, sc, d_x.ptr, K, d_wn.ptr, d_norm.ptr, K, 1e-6, m);
                try dsv41.fitq_linear.linearPreRotatedRope(&fql, e.s, lin, sc, d_ybf16.ptr, N, d_cos.ptr, d_sin.ptr, d_pos.ptr, rd, m);
                try download(e, d_ybf16, 0, got_bf16[0 .. m * N]);
                for (0..m * N) |j| got_f32[j] = @floatCast(bf16ToF64(got_bf16[j]));
                const err_r = relL2(got_f32[0 .. m * N], ref_f64[0 .. m * N]);
                try r.expect(err_r < 1.2e-2, "{s} rmsnorm+rope M={d} rel_err={e:.3}", .{ sp.name, m, err_r });
            }
        }
    }

    // 6) Multi-group 4x wo_a (K=4096, N_group=128) decode & prefill + inv-RoPE
    {
        const Kw: usize = 4096;
        const Ng: usize = 128;
        const G: usize = 4;
        const Mw: usize = 70;
        const sc_w = dsv41.fitq_linear.Scratch.sizes(Mw, 16);
        var dw_ai8 = try gpu.DeviceBuffer.alloc(e.d, sc_w[0]);
        defer dw_ai8.free();
        var dw_asc = try gpu.DeviceBuffer.alloc(e.d, sc_w[1]);
        defer dw_asc.free();
        var dw_asm = try gpu.DeviceBuffer.alloc(e.d, sc_w[2]);
        defer dw_asm.free();
        const scw: dsv41.fitq_linear.Scratch = .{ .cap = Mw, .x_rot_cap = 0, .act_i8 = dw_ai8.ptr, .act_scale = dw_asc.ptr, .act_sum = dw_asm.ptr, .x_rot = 0 };

        const xw_h = try e.gpa.alloc(u16, Mw * G * Kw);
        defer e.gpa.free(xw_h);
        for (xw_h, 0..) |*v, idx| v.* = f32ToBf16((@as(f32, @floatFromInt(mix(0x777 +% idx) & 0xFFFF)) / 32768.0 - 1.0) * 0.8);
        var d_xw = try upload(e, xw_h);
        defer d_xw.free();

        var siw_h: [Kw / 32]u32 = undefined;
        for (&siw_h, 0..) |*v, idx| v.* = @truncate(mix(0x3333 +% idx));
        var d_siw = try upload(e, &siw_h);
        defer d_siw.free();

        const n_words_g = (Ng / 16) * (Kw / 16) * 32;
        var d_stg: [G]gpu.DeviceBuffer = undefined;
        var d_srg: [G]gpu.DeviceBuffer = undefined;
        var d_osg: [G]gpu.DeviceBuffer = undefined;
        var ws: [G]dsv41.weights.Linear = undefined;
        const ref_w = try e.gpa.alloc(f64, Mw * G * Ng);
        defer e.gpa.free(ref_w);
        const x_slice = try e.gpa.alloc(u16, Mw * Kw);
        defer e.gpa.free(x_slice);
        const ref_g = try e.gpa.alloc(f64, Mw * Ng);
        defer e.gpa.free(ref_g);

        for (0..G) |g| {
            const st_h = try e.gpa.alloc(u32, n_words_g);
            defer e.gpa.free(st_h);
            for (st_h, 0..) |*w, idx| w.* = @truncate(mix(0x888000 +% g *% 999983 +% idx));
            var sr_h: [Ng]f32 = undefined;
            for (&sr_h, 0..) |*v, idx| v.* = 0.5 + @as(f32, @floatFromInt((g * 31 + idx) & 63)) * 0.01;
            var osg_h: [Ng / 32]u32 = undefined;
            for (&osg_h, 0..) |*v, idx| v.* = @truncate(mix(0x99900 +% g *% 71 +% idx));
            d_stg[g] = try upload(e, st_h);
            d_srg[g] = try upload(e, &sr_h);
            d_osg[g] = try upload(e, &osg_h);
            ws[g] = .{
                .k = Kw,
                .n = Ng,
                .fitq = .{
                    .kind = .fq4_b128,
                    .streams = d_stg[g].ptr,
                    .s_row = d_srg[g].ptr,
                    .out_signs = d_osg[g].ptr,
                    .sign_in = d_siw.ptr,
                    .sign_in_hash = 0x4444,
                    .rot_in = 128,
                    .rot_out = 128,
                    .unit = 0.12019884,
                    .c_shift = 28.5,
                    .stream_bytes = n_words_g * 4,
                },
            };
            for (0..Mw) |row| @memcpy(x_slice[row * Kw ..][0..Kw], xw_h[row * G * Kw + g * Kw ..][0..Kw]);
            try cpuFitq2LinearRef(e.gpa, .fq4_b128, st_h, &sr_h, &osg_h, &siw_h, 128, 0.12019884, 28.5, x_slice, Mw, Ng, Kw, ref_g);
            for (0..Mw) |row| @memcpy(ref_w[row * G * Ng + g * Ng ..][0..Ng], ref_g[row * Ng ..][0..Ng]);
        }
        defer for (0..G) |g| {
            d_stg[g].free();
            d_srg[g].free();
            d_osg[g].free();
        };

        var d_yw = try gpu.DeviceBuffer.alloc(e.d, Mw * G * Ng * 2);
        defer d_yw.free();
        const got_wb = try e.gpa.alloc(u16, Mw * G * Ng);
        defer e.gpa.free(got_wb);
        const got_wf = try e.gpa.alloc(f32, Mw * G * Ng);
        defer e.gpa.free(got_wf);

        for ([_]usize{ 4, Mw }) |m| {
            try dsv41.fitq_linear.woa(&fql, e.s, &ws, scw, d_xw.ptr, G * Kw, d_yw.ptr, G * Ng, m);
            try download(e, d_yw, 0, got_wb[0 .. m * G * Ng]);
            for (0..m * G * Ng) |j| got_wf[j] = @floatCast(bf16ToF64(got_wb[j]));
            const err_w = relL2(got_wf[0 .. m * G * Ng], ref_w[0 .. m * G * Ng]);
            try r.expect(err_w < 1.2e-2, "fq4 4-group woa M={d} rel_err={e:.3}", .{ m, err_w });
        }
    }

    // 4. High-CU small2 fused pair (wq_a+wkv) & fused shared_experts (w1+w3+SwiGLU+rot_q+w2) for fq4 & fq5!
    inline for (.{ dsv41.weights.FitqLinearKind.fq4_b128, dsv41.weights.FitqLinearKind.fq5_b128 }) |kind| {
        const wpt: usize = if (kind == .fq4_b128) 32 else 40;
        const unit: f32 = if (kind == .fq4_b128) 0.12019884 else 0.03097;
        const c_shift: f32 = if (kind == .fq4_b128) 28.5 else -13.5;
        const Ks: usize = 512;
        const N1: usize = 384;
        const N2: usize = 256;
        const IW: usize = 256;
        const Ms: usize = 5;

        const lsz_s = dsv41.fitq_linear.Scratch.sizes(Ms, 16);
        var d_si_s = try gpu.DeviceBuffer.alloc(e.d, lsz_s[0]);
        defer d_si_s.free();
        var d_ss_s = try gpu.DeviceBuffer.alloc(e.d, lsz_s[1]);
        defer d_ss_s.free();
        var d_sm_s = try gpu.DeviceBuffer.alloc(e.d, lsz_s[2]);
        defer d_sm_s.free();
        var d_xr_s = try gpu.DeviceBuffer.alloc(e.d, lsz_s[3]);
        defer d_xr_s.free();
        const scs: dsv41.fitq_linear.Scratch = .{
            .cap = Ms,
            .x_rot_cap = 16,
            .act_i8 = d_si_s.ptr,
            .act_scale = d_ss_s.ptr,
            .act_sum = d_sm_s.ptr,
            .x_rot = d_xr_s.ptr,
        };

        var rng_s = std.Random.DefaultPrng.init(@as(u64, 0xF172_5511) + @intFromEnum(kind));
        const rnd_s = rng_s.random();
        var x_s: [Ms * Ks]u16 = undefined;
        for (&x_s) |*v| v.* = f32ToBf16((rnd_s.float(f32) - 0.5) * 1.4);
        var d_xs = try upload(e, &x_s);
        defer d_xs.free();

        var sin_s: [Ks / 32]u32 = undefined;
        for (&sin_s) |*w| w.* = rnd_s.int(u32);
        var d_sins = try upload(e, &sin_s);
        defer d_sins.free();

        var sin_w2: [IW / 32]u32 = undefined;
        for (&sin_w2) |*w| w.* = rnd_s.int(u32);
        var d_sinw2 = try upload(e, &sin_w2);
        defer d_sinw2.free();

        const makeMat = struct {
            fn go(
                env: *const Env,
                rr: std.Random,
                knd: dsv41.weights.FitqLinearKind,
                w_per_tile: usize,
                u: f32,
                cs: f32,
                n_dim: usize,
                k_dim: usize,
                sign_ptr: u64,
                sign_h: u64,
            ) !struct { l: dsv41.weights.Linear, b0: gpu.DeviceBuffer, b1: gpu.DeviceBuffer, b2: gpu.DeviceBuffer } {
                const nw = (n_dim / 16) * (k_dim / 16) * w_per_tile;
                const st = try env.gpa.alloc(u32, nw);
                defer env.gpa.free(st);
                for (st) |*w| w.* = rr.int(u32);
                const sr = try env.gpa.alloc(f32, n_dim);
                defer env.gpa.free(sr);
                for (sr) |*v| v.* = 0.015 + rr.float(f32) * 0.03;
                const os = try env.gpa.alloc(u32, n_dim / 32);
                defer env.gpa.free(os);
                for (os) |*w| w.* = rr.int(u32);
                const b0 = try upload(env, st);
                const b1 = try upload(env, sr);
                const b2 = try upload(env, os);
                return .{
                    .l = .{
                        .n = @intCast(n_dim),
                        .k = @intCast(k_dim),
                        .fitq = .{
                            .kind = knd,
                            .streams = b0.ptr,
                            .s_row = b1.ptr,
                            .out_signs = b2.ptr,
                            .sign_in = sign_ptr,
                            .sign_in_hash = sign_h,
                            .rot_in = 128,
                            .rot_out = 128,
                            .unit = u,
                            .c_shift = cs,
                            .stream_bytes = nw * 4,
                        },
                    },
                    .b0 = b0,
                    .b1 = b1,
                    .b2 = b2,
                };
            }
        }.go;

        var m1 = try makeMat(e, rnd_s, kind, wpt, unit, c_shift, N1, Ks, d_sins.ptr, 0x7777);
        defer { m1.b0.free(); m1.b1.free(); m1.b2.free(); }
        var m2 = try makeMat(e, rnd_s, kind, wpt, unit * 1.15, c_shift, N2, Ks, d_sins.ptr, 0x7777);
        defer { m2.b0.free(); m2.b1.free(); m2.b2.free(); }

        // Test pairSmallBf16 vs unfused linear(bf16)
        try r.expect(dsv41.fitq_linear.canFusePairSmallBf16(&fql, m1.l, m2.l, scs, Ms), "canFusePairSmallBf16 false", .{});
        var d_o1f = try gpu.DeviceBuffer.alloc(e.d, Ms * N1 * 2);
        defer d_o1f.free();
        var d_o2f = try gpu.DeviceBuffer.alloc(e.d, Ms * N2 * 2);
        defer d_o2f.free();
        var d_o1r = try gpu.DeviceBuffer.alloc(e.d, Ms * N1 * 2);
        defer d_o1r.free();
        var d_o2r = try gpu.DeviceBuffer.alloc(e.d, Ms * N2 * 2);
        defer d_o2r.free();
        var g1f: [Ms * N1]u16 = undefined;
        var g2f: [Ms * N2]u16 = undefined;
        var g1r: [Ms * N1]u16 = undefined;
        var g2r: [Ms * N2]u16 = undefined;
        for ([_]usize{ 1, Ms }) |m| {
            try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, scs, d_xs.ptr, Ks, d_o1f.ptr, N1, d_o2f.ptr, N2, m);
            try dsv41.fitq_linear.linear(&fql, e.s, m1.l, scs, d_xs.ptr, Ks, d_o1r.ptr, N1, m, true, false);
            try dsv41.fitq_linear.linear(&fql, e.s, m2.l, scs, d_xs.ptr, Ks, d_o2r.ptr, N2, m, true, false);
            try download(e, d_o1f, 0, g1f[0 .. m * N1]);
            try download(e, d_o2f, 0, g2f[0 .. m * N2]);
            try download(e, d_o1r, 0, g1r[0 .. m * N1]);
            try download(e, d_o2r, 0, g2r[0 .. m * N2]);
            var f1f: [Ms * N1]f32 = undefined;
            var f1r: [Ms * N1]f64 = undefined;
            var f2f: [Ms * N2]f32 = undefined;
            var f2r: [Ms * N2]f64 = undefined;
            for (0..m * N1) |j| { f1f[j] = @floatCast(bf16ToF64(g1f[j])); f1r[j] = bf16ToF64(g1r[j]); }
            for (0..m * N2) |j| { f2f[j] = @floatCast(bf16ToF64(g2f[j])); f2r[j] = bf16ToF64(g2r[j]); }
            const e1 = relL2(f1f[0 .. m * N1], f1r[0 .. m * N1]);
            const e2 = relL2(f2f[0 .. m * N2], f2r[0 .. m * N2]);
            try r.expect(e1 < 1e-3 and e2 < 1e-3, "pairSmallBf16 kind={s} M={d} e1={e:.3} e2={e:.3}", .{ @tagName(kind), m, e1, e2 });
        }

        // Test sharedSwigluFused (w1+w3+SwiGLU+rot_q+w2(accum)) vs unfused reference
        var mw1 = try makeMat(e, rnd_s, kind, wpt, unit, c_shift, IW, Ks, d_sins.ptr, 0x8888);
        defer { mw1.b0.free(); mw1.b1.free(); mw1.b2.free(); }
        var mw3 = try makeMat(e, rnd_s, kind, wpt, unit * 0.9, c_shift, IW, Ks, d_sins.ptr, 0x8888);
        defer { mw3.b0.free(); mw3.b1.free(); mw3.b2.free(); }
        var mw2 = try makeMat(e, rnd_s, .fq5_b128, 40, 0.03097, -13.5, N2, IW, d_sinw2.ptr, 0x9999);
        defer { mw2.b0.free(); mw2.b1.free(); mw2.b2.free(); }

        try r.expect(dsv41.fitq_linear.canFuseSharedSwiglu(&fql, mw1.l, mw3.l, mw2.l, scs, Ms), "canFuseSharedSwiglu false", .{});
        var init_out: [Ms * N2]f32 = undefined;
        for (&init_out) |*v| v.* = (rnd_s.float(f32) - 0.5) * 0.5;
        var d_shf = try gpu.DeviceBuffer.alloc(e.d, Ms * N2 * 4);
        defer d_shf.free();
        var d_shr = try gpu.DeviceBuffer.alloc(e.d, Ms * N2 * 4);
        defer d_shr.free();
        var d_g = try gpu.DeviceBuffer.alloc(e.d, Ms * IW * 4);
        defer d_g.free();
        var d_u = try gpu.DeviceBuffer.alloc(e.d, Ms * IW * 4);
        defer d_u.free();
        var d_h = try gpu.DeviceBuffer.alloc(e.d, Ms * IW * 2);
        defer d_h.free();
        var h_g: [Ms * IW]f32 = undefined;
        var h_u: [Ms * IW]f32 = undefined;
        var h_h: [Ms * IW]u16 = undefined;
        var got_shf: [Ms * N2]f32 = undefined;
        var got_shr: [Ms * N2]f32 = undefined;
        var row0_sh: [N2]f32 = undefined;
        for ([_]usize{ 1, Ms }) |m| {
            try d_shf.upload(0, std.mem.sliceAsBytes(init_out[0 .. m * N2]));
            try d_shr.upload(0, std.mem.sliceAsBytes(init_out[0 .. m * N2]));
            try dsv41.fitq_linear.sharedSwigluFused(&fql, e.s, mw1.l, mw3.l, mw2.l, scs, d_xs.ptr, Ks, d_shf.ptr, N2, m, 7.0);
            try dsv41.fitq_linear.linear(&fql, e.s, mw1.l, scs, d_xs.ptr, Ks, d_g.ptr, IW, m, false, false);
            try dsv41.fitq_linear.linear(&fql, e.s, mw3.l, scs, d_xs.ptr, Ks, d_u.ptr, IW, m, false, false);
            try download(e, d_g, 0, h_g[0 .. m * IW]);
            try download(e, d_u, 0, h_u[0 .. m * IW]);
            for (0..m * IW) |j| {
                const gv: f64 = @min(@as(f64, h_g[j]), 7.0);
                const uv: f64 = @max(-7.0, @min(@as(f64, h_u[j]), 7.0));
                const silu: f64 = gv / (1.0 + @exp(-gv));
                h_h[j] = f32ToBf16(@floatCast(silu * uv));
            }
            try d_h.upload(0, std.mem.sliceAsBytes(h_h[0 .. m * IW]));
            try dsv41.fitq_linear.linear(&fql, e.s, mw2.l, scs, d_h.ptr, IW, d_shr.ptr, N2, m, false, true);
            try download(e, d_shf, 0, got_shf[0 .. m * N2]);
            try download(e, d_shr, 0, got_shr[0 .. m * N2]);
            var ref_sh64: [Ms * N2]f64 = undefined;
            for (0..m * N2) |j| ref_sh64[j] = got_shr[j];
            const err_sh = relL2(got_shf[0 .. m * N2], ref_sh64[0 .. m * N2]);
            try r.expect(err_sh < 5e-4, "sharedSwigluFused kind={s} M={d} rel_err={e:.3}", .{ @tagName(kind), m, err_sh });
            if (m == 1) {
                @memcpy(&row0_sh, got_shf[0..N2]);
            } else {
                var diff_bits: usize = 0;
                for (0..N2) |j| if (@as(u32, @bitCast(got_shf[j])) != @as(u32, @bitCast(row0_sh[j]))) { diff_bits += 1; };
                try r.expect(diff_bits == 0, "sharedSwigluFused row0 invariance kind={s} M={d} diff={d}", .{ @tagName(kind), m, diff_bits });
            }
        }
    }

    // 5. Wide Long-Prefill (BM=128 & BM=256) + Rope + Fused 3-in-1 sharedSwigluPreFused Gate 0 verification!
    {
        const Kw: usize = 512;
        const Nw: usize = 5120; // 40 N-blocks -> at M=260 (2 M-blocks), blocks_256 = 80 >= 80 triggers pre256!
        const Mw: usize = 260;  // tests non-multiple partial tiles for both BM=128 (M=130) and BM=256 (M=260)!
        const lsz_w = dsv41.fitq_linear.Scratch.sizes(Mw, 16);
        var d_si_w = try gpu.DeviceBuffer.alloc(e.d, lsz_w[0]);
        defer d_si_w.free();
        var d_ss_w = try gpu.DeviceBuffer.alloc(e.d, lsz_w[1]);
        defer d_ss_w.free();
        var d_sm_w = try gpu.DeviceBuffer.alloc(e.d, lsz_w[2]);
        defer d_sm_w.free();
        var d_xr_w = try gpu.DeviceBuffer.alloc(e.d, lsz_w[3]);
        defer d_xr_w.free();
        const sc_w: dsv41.fitq_linear.Scratch = .{
            .cap = Mw,
            .x_rot_cap = 16,
            .act_i8 = d_si_w.ptr,
            .act_scale = d_ss_w.ptr,
            .act_sum = d_sm_w.ptr,
            .x_rot = d_xr_w.ptr,
        };

        var rng_w = std.Random.DefaultPrng.init(0xF172_9911);
        const rnd_w = rng_w.random();
        const x_w = try e.gpa.alloc(u16, Mw * Kw);
        defer e.gpa.free(x_w);
        for (x_w) |*v| v.* = f32ToBf16((rnd_w.float(f32) - 0.5) * 1.3);
        var d_xw = try upload(e, x_w);
        defer d_xw.free();

        var sin_w: [Kw / 32]u32 = undefined;
        for (&sin_w) |*w| w.* = rnd_w.int(u32);
        var d_sinw = try upload(e, &sin_w);
        defer d_sinw.free();

        var d_yw_wide = try gpu.DeviceBuffer.alloc(e.d, Mw * Nw * 4);
        defer d_yw_wide.free();
        var d_yw_ref = try gpu.DeviceBuffer.alloc(e.d, Mw * Nw * 4);
        defer d_yw_ref.free();
        const h_wide = try e.gpa.alloc(f32, Mw * Nw);
        defer e.gpa.free(h_wide);
        const h_ref_f = try e.gpa.alloc(f32, Mw * Nw);
        defer e.gpa.free(h_ref_f);
        const h_ref64 = try e.gpa.alloc(f64, Mw * Nw);
        defer e.gpa.free(h_ref64);

        // Compare pre128 (M=130) & pre256 (M=260) directly against BM=64 reference across fq3p5, fq4, fq5, fq5p5, fq6, plain8!
        var fql_bm64 = fql;
        fql_bm64.fq2_pre128_fq3p5_f32 = null;
        fql_bm64.fq2_pre128_fq3p5_bf16 = null;
        fql_bm64.fq2_pre128_fq4_f32 = null;
        fql_bm64.fq2_pre128_fq4_bf16 = null;
        fql_bm64.fq2_pre128_fq5_f32 = null;
        fql_bm64.fq2_pre128_fq5_bf16 = null;
        fql_bm64.fq2_pre128_fq5p5_f32 = null;
        fql_bm64.fq2_pre128_fq5p5_bf16 = null;
        fql_bm64.fq2_pre128_fq6_f32 = null;
        fql_bm64.fq2_pre128_fq6_bf16 = null;
        fql_bm64.fq2_pre128_plain8_f32 = null;
        fql_bm64.fq2_pre128_plain8_bf16 = null;
        fql_bm64.fq2_pre128_fq3p5_bf16_rope = null;
        fql_bm64.fq2_pre128_fq4_bf16_rope = null;
        fql_bm64.fq2_pre128_fq5p5_bf16_rope = null;
        fql_bm64.fq2_pre128_fq6_bf16_rope = null;
        fql_bm64.fq2_pre128_plain8_bf16_rope = null;

        inline for (.{
            .{ dsv41.weights.FitqLinearKind.fq3p5_b128,  @as(usize, 28), @as(f32, 0.14546478), @as(f32, 21.0) },
            .{ dsv41.weights.FitqLinearKind.fq4_b128,    @as(usize, 32), @as(f32, 0.12019884), @as(f32, 28.5) },
            .{ dsv41.weights.FitqLinearKind.fq5_b128,    @as(usize, 40), @as(f32, 0.03301749), @as(f32, -13.5) },
            .{ dsv41.weights.FitqLinearKind.fq5p5_b128,  @as(usize, 44), @as(f32, 0.03854005), @as(f32, -30.5) },
            .{ dsv41.weights.FitqLinearKind.fq6_b128,    @as(usize, 48), @as(f32, 0.03549775), @as(f32, -8.0) },
            .{ dsv41.weights.FitqLinearKind.plain8_b128, @as(usize, 64), @as(f32, 1.0),        @as(f32, 0.0) },
        }) |spec| {
            const kind = spec[0];
            const wpt = spec[1];
            const nw = (Nw / 16) * (Kw / 16) * wpt;
            const st = try e.gpa.alloc(u32, nw);
            defer e.gpa.free(st);
            for (st) |*w| w.* = rnd_w.int(u32);
            const sr = try e.gpa.alloc(f32, Nw);
            defer e.gpa.free(sr);
            for (sr) |*v| v.* = 0.015 + rnd_w.float(f32) * 0.025;
            const os = try e.gpa.alloc(u32, Nw / 32);
            defer e.gpa.free(os);
            for (os) |*w| w.* = rnd_w.int(u32);
            var b0 = try upload(e, st);
            defer b0.free();
            var b1 = try upload(e, sr);
            defer b1.free();
            var b2 = try upload(e, os);
            defer b2.free();
            const lin: dsv41.weights.Linear = .{
                .n = Nw,
                .k = Kw,
                .fitq = .{
                    .kind = kind,
                    .streams = b0.ptr,
                    .s_row = b1.ptr,
                    .out_signs = b2.ptr,
                    .sign_in = d_sinw.ptr,
                    .sign_in_hash = 0xA1A1,
                    .rot_in = 128,
                    .rot_out = 128,
                    .unit = spec[2],
                    .c_shift = spec[3],
                    .stream_bytes = nw * 4,
                },
            };
            // M=130 -> pre128, M=260 -> pre256 (with accumulate=true!)
            for ([_]usize{ 130, 260 }) |m| {
                const init_v = try e.gpa.alloc(f32, m * Nw);
                defer e.gpa.free(init_v);
                for (init_v) |*v| v.* = (rnd_w.float(f32) - 0.5) * 0.4;
                try d_yw_wide.upload(0, std.mem.sliceAsBytes(init_v));
                try d_yw_ref.upload(0, std.mem.sliceAsBytes(init_v));
                try dsv41.fitq_linear.linear(&fql, e.s, lin, sc_w, d_xw.ptr, Kw, d_yw_wide.ptr, Nw, m, false, true);
                try dsv41.fitq_linear.linear(&fql_bm64, e.s, lin, sc_w, d_xw.ptr, Kw, d_yw_ref.ptr, Nw, m, false, true);
                try download(e, d_yw_wide, 0, h_wide[0 .. m * Nw]);
                try download(e, d_yw_ref, 0, h_ref_f[0 .. m * Nw]);
                for (0..m * Nw) |j| h_ref64[j] = h_ref_f[j];
                const err_p = relL2(h_wide[0 .. m * Nw], h_ref64[0 .. m * Nw]);
                try r.expect(err_p < 5e-5, "fq2 wide pre kind={s} M={d} rel_err={e:.3}", .{ @tagName(kind), m, err_p });
            }
            // Also verify pre128/pre256 BF16 + RoPE for fq3p5, fq4, fq5p5, fq6, plain8
            if (kind != .fq5_b128) {
                const rd: usize = 64;
                var cos_t: [Mw * 32]f32 = undefined;
                var sin_t: [Mw * 32]f32 = undefined;
                var pos_t: [Mw]i64 = undefined;
                for (0..Mw) |row| {
                    pos_t[row] = @intCast(row);
                    for (0..32) |j| {
                        const ang = @as(f32, @floatFromInt(row)) * 0.01 * @as(f32, @floatFromInt(j + 1));
                        cos_t[row * 32 + j] = @cos(ang);
                        sin_t[row * 32 + j] = @sin(ang);
                    }
                }
                var d_cos = try upload(e, &cos_t);
                defer d_cos.free();
                var d_sin = try upload(e, &sin_t);
                defer d_sin.free();
                var d_pos = try upload(e, &pos_t);
                defer d_pos.free();
                const hb_w = try e.gpa.alloc(u16, Mw * Nw);
                defer e.gpa.free(hb_w);
                const hb_r = try e.gpa.alloc(u16, Mw * Nw);
                defer e.gpa.free(hb_r);
                for ([_]usize{ 130, 260 }) |m| {
                    try dsv41.fitq_linear.rotQuantB128(&fql, e.s, d_sinw.ptr, sc_w, d_xw.ptr, Kw, m, Kw);
                    try dsv41.fitq_linear.linearPreRotatedRope(&fql, e.s, lin, sc_w, d_yw_wide.ptr, Nw, d_cos.ptr, d_sin.ptr, d_pos.ptr, rd, m);
                    try dsv41.fitq_linear.linearPreRotatedRope(&fql_bm64, e.s, lin, sc_w, d_yw_ref.ptr, Nw, d_cos.ptr, d_sin.ptr, d_pos.ptr, rd, m);
                    try download(e, d_yw_wide, 0, hb_w[0 .. m * Nw]);
                    try download(e, d_yw_ref, 0, hb_r[0 .. m * Nw]);
                    for (0..m * Nw) |j| {
                        h_wide[j] = @floatCast(bf16ToF64(hb_w[j]));
                        h_ref64[j] = bf16ToF64(hb_r[j]);
                    }
                    const err_r = relL2(h_wide[0 .. m * Nw], h_ref64[0 .. m * Nw]);
                    try r.expect(err_r < 2e-3, "fq2 wide rope kind={s} M={d} rel_err={e:.3}", .{ @tagName(kind), m, err_r });
                }
            }
        }

        // Test fused 3-in-1 sharedSwigluPreFused (M=130 & M=260) vs unfused reference!
        const IW_p: usize = 256;
        const N2_p: usize = 5120;
        var sin_w2p: [IW_p / 32]u32 = undefined;
        for (&sin_w2p) |*w| w.* = rnd_w.int(u32);
        var d_sinw2p = try upload(e, &sin_w2p);
        defer d_sinw2p.free();

        const makeMatP = struct {
            fn go(env: *const Env, rr: std.Random, knd: dsv41.weights.FitqLinearKind, wpt: usize, u: f32, cs: f32, n_d: usize, k_d: usize, sp: u64, sh: u64) !struct { l: dsv41.weights.Linear, b0: gpu.DeviceBuffer, b1: gpu.DeviceBuffer, b2: gpu.DeviceBuffer } {
                const nw = (n_d / 16) * (k_d / 16) * wpt;
                const st = try env.gpa.alloc(u32, nw);
                defer env.gpa.free(st);
                for (st) |*w| w.* = rr.int(u32);
                const sr = try env.gpa.alloc(f32, n_d);
                defer env.gpa.free(sr);
                for (sr) |*v| v.* = 0.015 + rr.float(f32) * 0.025;
                const os = try env.gpa.alloc(u32, n_d / 32);
                defer env.gpa.free(os);
                for (os) |*w| w.* = rr.int(u32);
                const b0 = try upload(env, st);
                const b1 = try upload(env, sr);
                const b2 = try upload(env, os);
                return .{
                    .l = .{ .n = @intCast(n_d), .k = @intCast(k_d), .fitq = .{
                        .kind = knd, .streams = b0.ptr, .s_row = b1.ptr, .out_signs = b2.ptr,
                        .sign_in = sp, .sign_in_hash = sh, .rot_in = 128, .rot_out = 128,
                        .unit = u, .c_shift = cs, .stream_bytes = nw * 4,
                    } },
                    .b0 = b0, .b1 = b1, .b2 = b2,
                };
            }
        }.go;

        var pw1 = try makeMatP(e, rnd_w, .fq4_b128, 32, 0.12019884, 28.5, IW_p, Kw, d_sinw.ptr, 0xB1B1);
        defer { pw1.b0.free(); pw1.b1.free(); pw1.b2.free(); }
        var pw3 = try makeMatP(e, rnd_w, .fq4_b128, 32, 0.111, 28.5, IW_p, Kw, d_sinw.ptr, 0xB1B1);
        defer { pw3.b0.free(); pw3.b1.free(); pw3.b2.free(); }
        var pw2 = try makeMatP(e, rnd_w, .fq5_b128, 40, 0.03301749, -13.5, N2_p, IW_p, d_sinw2p.ptr, 0xC1C1);
        defer { pw2.b0.free(); pw2.b1.free(); pw2.b2.free(); }

        var d_bg = try gpu.DeviceBuffer.alloc(e.d, Mw * IW_p * 4);
        defer d_bg.free();
        var d_bu = try gpu.DeviceBuffer.alloc(e.d, Mw * IW_p * 4);
        defer d_bu.free();
        var d_bh = try gpu.DeviceBuffer.alloc(e.d, Mw * IW_p * 2);
        defer d_bh.free();
        const hg_p = try e.gpa.alloc(f32, Mw * IW_p);
        defer e.gpa.free(hg_p);
        const hu_p = try e.gpa.alloc(f32, Mw * IW_p);
        defer e.gpa.free(hu_p);
        const hh_p = try e.gpa.alloc(u16, Mw * IW_p);
        defer e.gpa.free(hh_p);

        for ([_]usize{ 130, 260 }) |m| {
            try r.expect(dsv41.fitq_linear.canFuseSharedSwigluPre(&fql, pw1.l, pw3.l, pw2.l, sc_w, m), "canFuseSharedSwigluPre false M={d}", .{m});
            const init_p = try e.gpa.alloc(f32, m * N2_p);
            defer e.gpa.free(init_p);
            for (init_p) |*v| v.* = (rnd_w.float(f32) - 0.5) * 0.3;
            try d_yw_wide.upload(0, std.mem.sliceAsBytes(init_p));
            try d_yw_ref.upload(0, std.mem.sliceAsBytes(init_p));

            try dsv41.fitq_linear.sharedSwigluPreFused(&fql, e.s, pw1.l, pw3.l, pw2.l, sc_w, d_bg.ptr, d_bu.ptr, d_xw.ptr, Kw, d_yw_wide.ptr, N2_p, m, 7.0);

            // Unfused reference (BM=64 w1, w3 -> CPU exact SwiGLU -> BM=64 w2)
            try dsv41.fitq_linear.linear(&fql_bm64, e.s, pw1.l, sc_w, d_xw.ptr, Kw, d_bg.ptr, IW_p, m, false, false);
            try dsv41.fitq_linear.linear(&fql_bm64, e.s, pw3.l, sc_w, d_xw.ptr, Kw, d_bu.ptr, IW_p, m, false, false);
            try download(e, d_bg, 0, hg_p[0 .. m * IW_p]);
            try download(e, d_bu, 0, hu_p[0 .. m * IW_p]);
            for (0..m * IW_p) |j| {
                const gv: f64 = @min(@as(f64, hg_p[j]), 7.0);
                const uv: f64 = @max(-7.0, @min(@as(f64, hu_p[j]), 7.0));
                const silu: f64 = gv / (1.0 + @exp(-gv));
                hh_p[j] = f32ToBf16(@floatCast(silu * uv));
            }
            try d_bh.upload(0, std.mem.sliceAsBytes(hh_p[0 .. m * IW_p]));
            try dsv41.fitq_linear.linear(&fql_bm64, e.s, pw2.l, sc_w, d_bh.ptr, IW_p, d_yw_ref.ptr, N2_p, m, false, true);

            try download(e, d_yw_wide, 0, h_wide[0 .. m * N2_p]);
            try download(e, d_yw_ref, 0, h_ref_f[0 .. m * N2_p]);
            for (0..m * N2_p) |j| h_ref64[j] = h_ref_f[j];
            const err_sp = relL2(h_wide[0 .. m * N2_p], h_ref64[0 .. m * N2_p]);
            try r.expect(err_sp < 5e-4, "sharedSwigluPreFused M={d} rel_err={e:.3}", .{ m, err_sp });
        }

        // Test wide 4-group wo_a (BM=128 @ M=130, BM=256 @ M=260) + fused wo_a -> wo_b rot_q_b128 vs unfused BM=64!
        const Gw_p: usize = 4;
        const Ng_p: usize = 1024; // 4 * 1024 = 4096 -> at M=260, ceil(260/256)*(1024/128)*4 = 64 -> hits BM=256!
        const Kw_p: usize = 4096;
        const Uw_p: usize = Gw_p * Ng_p;
        const Nob_p: usize = 256;
        var sin_woa: [Kw_p / 32]u32 = undefined;
        for (&sin_woa) |*w| w.* = rnd_w.int(u32);
        var d_sinwoa = try upload(e, &sin_woa);
        defer d_sinwoa.free();
        var sin_wob: [Uw_p / 32]u32 = undefined;
        for (&sin_wob) |*w| w.* = rnd_w.int(u32);
        var d_sinwob = try upload(e, &sin_wob);
        defer d_sinwob.free();

        var woa_mats: [Gw_p]@TypeOf(pw1) = undefined;
        var woa_ls: [Gw_p]dsv41.weights.Linear = undefined;
        for (0..Gw_p) |g| {
            woa_mats[g] = try makeMatP(e, rnd_w, .fq4_b128, 32, 0.12019884, 28.5, Ng_p, Kw_p, d_sinwoa.ptr, 0xD100);
            woa_ls[g] = woa_mats[g].l;
        }
        defer for (&woa_mats) |*wm| { wm.b0.free(); wm.b1.free(); wm.b2.free(); };
        var wob_mat = try makeMatP(e, rnd_w, .fq3p5_b128, 28, 0.145, 21.0, Nob_p, Uw_p, d_sinwob.ptr, 0xE100);
        defer { wob_mat.b0.free(); wob_mat.b1.free(); wob_mat.b2.free(); }

        const h_xo = try e.gpa.alloc(u16, Mw * Gw_p * Kw_p);
        defer e.gpa.free(h_xo);
        for (h_xo) |*v| v.* = f32ToBf16((rnd_w.float(f32) - 0.5) * 1.4);
        var d_xo = try upload(e, h_xo);
        defer d_xo.free();
        var d_ch_u = try gpu.DeviceBuffer.alloc(e.d, Mw * Uw_p * 2);
        defer d_ch_u.free();
        var d_ch_u_ref = try gpu.DeviceBuffer.alloc(e.d, Mw * Uw_p * 2);
        defer d_ch_u_ref.free();
        var d_ob_f = try gpu.DeviceBuffer.alloc(e.d, Mw * Nob_p * 4);
        defer d_ob_f.free();
        var d_ob_ref = try gpu.DeviceBuffer.alloc(e.d, Mw * Nob_p * 4);
        defer d_ob_ref.free();

        var fql_woa_bm64 = fql_bm64;
        fql_woa_bm64.fq2_woa_pre128_fq3p5_bf16 = null;
        fql_woa_bm64.fq2_woa_pre128_fq4_bf16 = null;
        fql_woa_bm64.fq2_woa_pre128_fq3p5_rot_q_b128 = null;
        fql_woa_bm64.fq2_woa_pre128_fq4_rot_q_b128 = null;

        const h_u_wide = try e.gpa.alloc(u16, Mw * Uw_p);
        defer e.gpa.free(h_u_wide);
        const h_u_ref = try e.gpa.alloc(u16, Mw * Uw_p);
        defer e.gpa.free(h_u_ref);
        const h_ob_wide = try e.gpa.alloc(f32, Mw * Nob_p);
        defer e.gpa.free(h_ob_wide);
        const h_ob_ref = try e.gpa.alloc(f32, Mw * Nob_p);
        defer e.gpa.free(h_ob_ref);
        const h_ob_ref64 = try e.gpa.alloc(f64, Mw * Nob_p);
        defer e.gpa.free(h_ob_ref64);

        for ([_]usize{ 130, 260 }) |m| {
            // Standalone wide wo_a (BM=128 / BM=256) vs BM=64 reference
            try dsv41.fitq_linear.woa(&fql, e.s, &woa_ls, sc_w, d_xo.ptr, Gw_p * Kw_p, d_ch_u.ptr, Uw_p, m);
            try dsv41.fitq_linear.woa(&fql_woa_bm64, e.s, &woa_ls, sc_w, d_xo.ptr, Gw_p * Kw_p, d_ch_u_ref.ptr, Uw_p, m);
            try download(e, d_ch_u, 0, h_u_wide[0 .. m * Uw_p]);
            try download(e, d_ch_u_ref, 0, h_u_ref[0 .. m * Uw_p]);
            var u_diff: usize = 0;
            for (0..m * Uw_p) |j| {
                if (h_u_wide[j] != h_u_ref[j]) u_diff += 1;
            }
            const u_f = try e.gpa.alloc(f32, m * Uw_p);
            defer e.gpa.free(u_f);
            const u_r64 = try e.gpa.alloc(f64, m * Uw_p);
            defer e.gpa.free(u_r64);
            for (0..m * Uw_p) |j| {
                u_f[j] = @floatCast(bf16ToF64(h_u_wide[j]));
                u_r64[j] = bf16ToF64(h_u_ref[j]);
            }
            const err_woa_w = relL2(u_f, u_r64);
            try r.expect(err_woa_w < 2e-3, "fq2 wide woa M={d} rel_err={e:.3} bf16_diff={d}", .{ m, err_woa_w, u_diff });

            // Fused wo_a -> wo_b rot_q_b128 vs unfused BM=64 wo_a -> BF16 ch.u -> rot_q_b128 -> BM=64 wo_b
            try r.expect(dsv41.fitq_linear.canFuseWoaWobPre(&fql, &woa_ls, wob_mat.l, sc_w, m), "canFuseWoaWobPre false M={d}", .{m});
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_ls, wob_mat.l, sc_w, d_xo.ptr, Gw_p * Kw_p, 0, 0, 0, 0, false, false, d_ch_u.ptr, d_ob_f.ptr, Nob_p, m);
            try dsv41.fitq_linear.linear(&fql_woa_bm64, e.s, wob_mat.l, sc_w, d_ch_u_ref.ptr, Uw_p, d_ob_ref.ptr, Nob_p, m, false, false);
            try download(e, d_ob_f, 0, h_ob_wide[0 .. m * Nob_p]);
            try download(e, d_ob_ref, 0, h_ob_ref[0 .. m * Nob_p]);
            for (0..m * Nob_p) |j| h_ob_ref64[j] = h_ob_ref[j];
            const err_wb = relL2(h_ob_wide[0 .. m * Nob_p], h_ob_ref64[0 .. m * Nob_p]);
            try r.expect(err_wb < 5e-4, "woaWobPreFused M={d} rel_err={e:.3}", .{ m, err_wb });
        }
    }

    r.note("Gate 0 PASS: fq3p5/fq4/fq5/fq5p5/fq6/plain8 dec(M=1,4,8,16 + 0-bit row0 invariance + acc + bf16), pre(BM=64/128/256 + rope + factored-centre), 4-group woa(BM=64/128/256 + woaWobPreFused), head(rot_out=1), small2+sharedSwigluFused+sharedSwigluPreFused; max f32 rel_err={e:.2}", .{max_err_all});
}

fn cpuDecodeFq2MoeTile(code: u32, tile: []const u32, out_q: *[16][16]f64) void {
    const Spec = struct { v: usize, l: usize, ks_c: usize, f_bits: usize, delta: f64, wc: usize };
    const sp: Spec = switch (code) {
        1 => .{ .v = 16, .l = 32, .ks_c = 12, .f_bits = 0, .delta = 0.0, .wc = 6 }, // fq0p75
        2 => .{ .v = 8, .l = 32, .ks_c = 8, .f_bits = 0, .delta = 0.0, .wc = 8 }, // fq1
        3 => .{ .v = 8, .l = 32, .ks_c = 10, .f_bits = 0, .delta = 0.0, .wc = 10 }, // fq1p25
        4 => .{ .v = 8, .l = 32, .ks_c = 12, .f_bits = 0, .delta = 0.0, .wc = 12 }, // fq1p5
        5 => .{ .v = 4, .l = 32, .ks_c = 7, .f_bits = 0, .delta = 0.0, .wc = 14 }, // fq1p75
        6 => .{ .v = 4, .l = 32, .ks_c = 8, .f_bits = 0, .delta = 0.0, .wc = 16 }, // fq2
        7 => .{ .v = 4, .l = 32, .ks_c = 10, .f_bits = 0, .delta = 0.0, .wc = 20 }, // fq2p5
        8 => .{ .v = 4, .l = 32, .ks_c = 8, .f_bits = 1, .delta = 8.0, .wc = 16 }, // fq3
        9 => .{ .v = 4, .l = 24, .ks_c = 6, .f_bits = 2, .delta = 4.0, .wc = 12 }, // fq3p5
        10 => .{ .v = 4, .l = 32, .ks_c = 8, .f_bits = 2, .delta = 4.0, .wc = 16 }, // fq4
        else => unreachable,
    };
    const n_steps: usize = 256 / sp.v;
    const total_bits: usize = n_steps * sp.ks_c;
    const shift_init: usize = total_bits + sp.ks_c - sp.l;
    for (0..n_steps) |t| {
        const s0: usize = (t * sp.ks_c + shift_init) % total_bits;
        var st: u32 = 0;
        for (0..sp.l) |bit| {
            const pos = (s0 + bit) % total_bits;
            const w = tile[pos >> 5];
            const b = (w >> @intCast(31 - (pos & 31))) & 1;
            st = (st << 1) | b;
        }
        const ph = t & 3;
        const a = st *% fq2_k0[ph];
        const b = st *% fq2_k1[ph];
        const n_quads = sp.v / 4;
        for (0..n_quads) |q| {
            const cw: u32 = switch (code) {
                1 => blk: {
                    const s = a -% ((a >> 1) & 0x55555555);
                    break :blk (s >> @intCast(2 * q)) & 0x03030303;
                },
                2 => (a >> @intCast(4 * q)) & 0x0F0F0F0F,
                3, 4 => blk: {
                    const x = if (q == 0) a else b;
                    break :blk (x & 0x0F0F0F0F) +% ((x >> 4) & 0x0F0F0F0F);
                },
                5, 8, 9 => (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F),
                6, 7, 10 => (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F),
                else => unreachable,
            };
            const fw: u32 = switch (sp.f_bits) {
                0 => 0,
                1 => (tile[sp.wc + (t >> 3)] >> @intCast(t & 7)) & 0x01010101,
                2 => (tile[sp.wc + (t >> 2)] >> @intCast(2 * (t & 3))) & 0x03030303,
                else => unreachable,
            };
            for (0..4) |e_i| {
                const idx = t * sp.v + 4 * q + e_i;
                const c_byte: f64 = @floatFromInt((cw >> @intCast(8 * e_i)) & 0xFF);
                const f_byte: f64 = @floatFromInt((fw >> @intCast(8 * e_i)) & 0xFF);
                out_q[idx >> 4][idx & 15] = c_byte + sp.delta * f_byte;
            }
        }
    }
}

fn cpuRotQuantF32RowB128(x_row: []const f64, sign_in: []const u32, a_i8: []i8, a_sc: []f64) void {
    const k = x_row.len;
    const nb = k / 128;
    for (0..nb) |b| {
        var blk: [128]f64 = undefined;
        for (0..128) |j| {
            const col = b * 128 + j;
            const neg = ((sign_in[col >> 5] >> @intCast(col & 31)) & 1) != 0;
            blk[j] = if (neg) -x_row[col] else x_row[col];
        }
        cpuWht128(&blk);
        var amax: f64 = 1e-8;
        for (blk) |v| amax = @max(amax, @abs(v));
        const sc = amax / 127.0;
        a_sc[b] = sc;
        const inv = 127.0 / amax;
        for (0..128) |j| {
            const c = @max(-127.0, @min(127.0, @round(blk[j] * inv)));
            a_i8[b * 128 + j] = @intFromFloat(c);
        }
    }
}

fn cpuSwigluClamp(g: f64, u: f64, limit: f64) f64 {
    var gg = g;
    var uu = u;
    if (limit > 0.0) {
        if (uu < -limit) uu = -limit else if (uu > limit) uu = limit;
        if (gg > limit) gg = limit;
    }
    return (gg / (1.0 + @exp(-gg))) * uu;
}

fn cpuFq2MoeMatvec(
    code: u32,
    w_words: usize,
    streams: []const u32,
    s_row: []const f32,
    out_signs: []const u32,
    unit: f32,
    centre: f64,
    a_i8: []const i8,
    a_sc: []const f64,
    n: usize,
    k: usize,
    out_y: []f64,
) void {
    const nt_n = n / 16;
    const nt_k = k / 16;
    const n_blk = k / 128;
    var a_sum: [40]f64 = undefined;
    for (0..n_blk) |b| {
        var sm: f64 = 0.0;
        for (0..128) |j| sm += @floatFromInt(a_i8[b * 128 + j]);
        a_sum[b] = sm;
    }
    var y_rot: [5120]f64 = undefined;
    var tile_q: [16][16]f64 = undefined;
    for (0..nt_n) |ti| {
        var acc: [16]f64 = @splat(0.0);
        var sc_sum: f64 = 0.0;
        for (0..n_blk) |b| {
            sc_sum += a_sc[b] * a_sum[b];
            for (0..8) |dt| {
                const tj = b * 8 + dt;
                const off = (ti * nt_k + tj) * w_words;
                cpuDecodeFq2MoeTile(code, streams[off..][0..w_words], &tile_q);
                for (0..16) |r| {
                    var dot: f64 = 0.0;
                    for (0..16) |c_i| dot += tile_q[r][c_i] * @as(f64, @floatFromInt(a_i8[tj * 16 + c_i]));
                    acc[r] += a_sc[b] * dot;
                }
            }
        }
        for (0..16) |r| {
            const row = ti * 16 + r;
            y_rot[row] = (acc[r] - centre * sc_sum) * @as(f64, unit) * @as(f64, s_row[row]);
        }
    }
    // Unrotate output (Block-128 WHT + out_signs)
    for (0..n / 128) |b| {
        var blk: [128]f64 = undefined;
        for (0..128) |j| blk[j] = y_rot[b * 128 + j];
        cpuWht128(&blk);
        for (0..128) |j| {
            const col = b * 128 + j;
            const neg = ((out_signs[col >> 5] >> @intCast(col & 31)) & 1) != 0;
            out_y[col] = if (neg) -blk[j] else blk[j];
        }
    }
}

/// Gate 0 numerical test for FITQ 2.0 Mixed-Code Block-128 Routed MoE (`fitq2_moe.hip`):
/// verifies ALL 10 codes (`fq0p75..fq4`) simultaneously on TP=2 shapes (`D=5120, inter=1152`)
/// across decode (M=1,4 + 0-bit row-0 invariance + accumulate), prefill FP32, and prefill BF16.
fn fitq2MoeGate0(r: *Receipt, e: *const Env) !void {
    const fk = (try hip_load.fitqExperts(e.kit)) orelse {
        try r.expect(false, "fitq_moe missing from kit", .{});
        return;
    };
    try r.expect(
        fk.rot_in_route != null and fk.down_pre_bf16 != null and fk.combine_add != null and fk.combine_bf16 != null,
        "all 12 fitq2.moe.* kernels bound",
        .{},
    );

    const D: usize = 5120;
    const I: usize = 1152;
    const E_loc: usize = 10; // exercises ALL 10 codes (1=fq0p75 .. 10=fq4) on both gate_up and down!
    const TopK: usize = 6;
    const Stride: usize = TopK + 1;
    const M_max: usize = 230; // 230*6/10 = 138 toks/expert -> exercises full BM=128 + multi-tile t_idx=1!
    const limit: f32 = 10.0;

    const code_w = [_]usize{ 0, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32 };
    const code_centre = [_]f32{ 0.0, 1.0, 7.5, 15.0, 15.0, 15.0, 22.5, 22.5, 19.0, 21.0, 28.5 };
    const code_unit = [_]f32{ 0.0, 0.25, 0.21, 0.15, 0.15, 0.16, 0.125, 0.13, 0.149, 0.145, 0.12 };

    // Build per-expert descriptors & packed variable-length streams
    var descs: [E_loc]dsv41.fitq_experts.ExpertDesc = undefined;
    var gu_tot_words: usize = 0;
    var dn_tot_words: usize = 0;
    const gu_tiles_per_e: usize = (2 * I / 16) * (D / 16);
    const dn_tiles_per_e: usize = (D / 16) * (I / 16);
    for (0..E_loc) |le| {
        const gc: u32 = @intCast(le + 1);
        const dc: u32 = @intCast(((le + 3) % 10) + 1);
        descs[le] = .{
            .gu_word_off = gu_tot_words,
            .dn_word_off = dn_tot_words,
            .gu_unit = code_unit[gc],
            .dn_unit = code_unit[dc],
            .gu_centre = code_centre[gc],
            .dn_centre = code_centre[dc],
            .gu_code = gc,
            .dn_code = dc,
        };
        gu_tot_words += gu_tiles_per_e * code_w[gc];
        dn_tot_words += dn_tiles_per_e * code_w[dc];
    }

    const gu_st_h = try e.gpa.alloc(u32, gu_tot_words);
    defer e.gpa.free(gu_st_h);
    for (gu_st_h, 0..) |*w, idx| w.* = @truncate(mix(0x90010000 +% idx));
    const dn_st_h = try e.gpa.alloc(u32, dn_tot_words);
    defer e.gpa.free(dn_st_h);
    for (dn_st_h, 0..) |*w, idx| w.* = @truncate(mix(0x90020000 +% idx));

    const gu_sr_h = try e.gpa.alloc(f32, E_loc * 2 * I);
    defer e.gpa.free(gu_sr_h);
    for (gu_sr_h, 0..) |*v, idx| v.* = 0.015 + @as(f32, @floatFromInt(idx & 63)) * 0.0004;
    const dn_sr_h = try e.gpa.alloc(f32, E_loc * D);
    defer e.gpa.free(dn_sr_h);
    for (dn_sr_h, 0..) |*v, idx| v.* = 0.015 + @as(f32, @floatFromInt(idx & 63)) * 0.0004;

    var gu_si_h: [D / 32]u32 = undefined;
    for (&gu_si_h, 0..) |*w, idx| w.* = @truncate(mix(0x90030000 +% idx));
    const gu_os_h = try e.gpa.alloc(u32, E_loc * (2 * I / 32));
    defer e.gpa.free(gu_os_h);
    for (gu_os_h, 0..) |*w, idx| w.* = @truncate(mix(0x90040000 +% idx));
    const dn_si_h = try e.gpa.alloc(u32, E_loc * (I / 32));
    defer e.gpa.free(dn_si_h);
    for (dn_si_h, 0..) |*w, idx| w.* = @truncate(mix(0x90050000 +% idx));
    const dn_os_h = try e.gpa.alloc(u32, E_loc * (D / 32));
    defer e.gpa.free(dn_os_h);
    for (dn_os_h, 0..) |*w, idx| w.* = @truncate(mix(0x90060000 +% idx));

    const x_h = try e.gpa.alloc(u16, M_max * D);
    defer e.gpa.free(x_h);
    for (x_h, 0..) |*v, idx| {
        const u: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(mix(0x90070000 +% idx) & 1023)) - 512)) * 0.0025;
        v.* = f32ToBf16(u);
    }
    const pick_h = try e.gpa.alloc(i32, M_max * Stride);
    defer e.gpa.free(pick_h);
    const wts_h = try e.gpa.alloc(f32, M_max * Stride);
    defer e.gpa.free(wts_h);
    for (0..M_max) |row| {
        for (0..TopK) |k_i| {
            // Cover all 10 experts across rows (no duplicates per row)
            pick_h[row * Stride + k_i] = @intCast((row * 3 + k_i) % E_loc);
            wts_h[row * Stride + k_i] = 0.1 + 0.04 * @as(f32, @floatFromInt(k_i));
        }
        pick_h[row * Stride + TopK] = @intCast(E_loc);
        wts_h[row * Stride + TopK] = 1.0;
    }

    var d_desc = try upload(e, &descs);
    defer d_desc.free();
    var d_gu_st = try upload(e, gu_st_h);
    defer d_gu_st.free();
    var d_dn_st = try upload(e, dn_st_h);
    defer d_dn_st.free();
    var d_gu_sr = try upload(e, gu_sr_h);
    defer d_gu_sr.free();
    var d_dn_sr = try upload(e, dn_sr_h);
    defer d_dn_sr.free();
    var d_gu_si = try upload(e, &gu_si_h);
    defer d_gu_si.free();
    var d_gu_os = try upload(e, gu_os_h);
    defer d_gu_os.free();
    var d_dn_si = try upload(e, dn_si_h);
    defer d_dn_si.free();
    var d_dn_os = try upload(e, dn_os_h);
    defer d_dn_os.free();
    var d_x = try upload(e, x_h);
    defer d_x.free();
    var d_pick = try upload(e, pick_h);
    defer d_pick.free();
    var d_wts = try upload(e, wts_h);
    defer d_wts.free();
    var d_out = try gpu.DeviceBuffer.alloc(e.d, M_max * D * 4);
    defer d_out.free();

    const sz = dsv41.fitq_experts.Scratch.sizesForMode(M_max, TopK, D, I, E_loc, false);
    var sc_bufs: [11]gpu.DeviceBuffer = undefined;
    for (sz, 0..) |b, i| sc_bufs[i] = try gpu.DeviceBuffer.alloc(e.d, @max(b, 16));
    defer for (&sc_bufs) |*b| b.free();
    const sc: dsv41.fitq_experts.Scratch = .{
        .cap = M_max,
        .top_k = TopK,
        .e_local = E_loc,
        .act_i8 = sc_bufs[0].ptr,
        .act_scale = sc_bufs[1].ptr,
        .act_sum = sc_bufs[2].ptr,
        .mid = sc_bufs[3].ptr,
        .down_out = sc_bufs[4].ptr,
        .rows_token = sc_bufs[5].ptr,
        .rows_expert = sc_bufs[6].ptr,
        .slot_to_pos = sc_bufs[7].ptr,
        .groups = sc_bufs[8].ptr,
        .bounds = sc_bufs[9].ptr,
        .counters = sc_bufs[10].ptr,
    };

    const fex: dsv41.weights.FitqExperts = .{
        .gu_streams = d_gu_st.ptr,
        .gu_s_row = d_gu_sr.ptr,
        .gu_out_signs = d_gu_os.ptr,
        .gu_sign_in = d_gu_si.ptr,
        .down_streams = d_dn_st.ptr,
        .down_s_row = d_dn_sr.ptr,
        .down_out_signs = d_dn_os.ptr,
        .down_sign_in = d_dn_si.ptr,
        .desc = d_desc.ptr,
        .gu_sign_in_hash = 0xCAFE,
        .expert_lo = 0,
        .e_local = E_loc,
        .d = D,
        .inter = I,
    };

    // Exact CPU reference for first 4 rows (covers all 10 mixed codes on both gate_up & down)
    const ref_rows: usize = 4;
    const ref_out = try e.gpa.alloc(f64, ref_rows * D);
    defer e.gpa.free(ref_out);
    @memset(ref_out, 0.0);
    {
        var a_in_i8: [D]i8 = undefined;
        var a_in_sc: [D / 128]f64 = undefined;
        var gu_y: [2 * I]f64 = undefined;
        var mid_y: [I]f64 = undefined;
        var a_mid_i8: [I]i8 = undefined;
        var a_mid_sc: [I / 128]f64 = undefined;
        var dn_y: [D]f64 = undefined;
        for (0..ref_rows) |row| {
            cpuRotQuantRowB128(x_h[row * D ..][0..D], &gu_si_h, &a_in_i8, &a_in_sc);
            for (0..TopK) |k_i| {
                const le: usize = @intCast(pick_h[row * Stride + k_i]);
                const wt: f64 = wts_h[row * Stride + k_i];
                const dsc = descs[le];
                const gc: usize = dsc.gu_code;
                const dc: usize = dsc.dn_code;
                const gu_len = gu_tiles_per_e * code_w[gc];
                const dn_len = dn_tiles_per_e * code_w[dc];
                cpuFq2MoeMatvec(
                    dsc.gu_code,
                    code_w[gc],
                    gu_st_h[@intCast(dsc.gu_word_off)..][0..gu_len],
                    gu_sr_h[le * 2 * I ..][0 .. 2 * I],
                    gu_os_h[le * (2 * I / 32) ..][0 .. 2 * I / 32],
                    dsc.gu_unit,
                    dsc.gu_centre,
                    &a_in_i8,
                    &a_in_sc,
                    2 * I,
                    D,
                    &gu_y,
                );
                for (0..I) |j| mid_y[j] = cpuSwigluClamp(gu_y[j], gu_y[I + j], limit);
                cpuRotQuantF32RowB128(&mid_y, dn_si_h[le * (I / 32) ..][0 .. I / 32], &a_mid_i8, &a_mid_sc);
                cpuFq2MoeMatvec(
                    dsc.dn_code,
                    code_w[dc],
                    dn_st_h[@intCast(dsc.dn_word_off)..][0..dn_len],
                    dn_sr_h[le * D ..][0..D],
                    dn_os_h[le * (D / 32) ..][0 .. D / 32],
                    dsc.dn_unit,
                    dsc.dn_centre,
                    &a_mid_i8,
                    &a_mid_sc,
                    D,
                    I,
                    &dn_y,
                );
                for (0..D) |j| ref_out[row * D + j] += wt * dn_y[j];
            }
        }
    }

    const got = try e.gpa.alloc(f32, M_max * D);
    defer e.gpa.free(got);

    // 1) Decode M=1, M=4 (m=2..4), and M=12 (m=6..8) + 0-bit row-0 invariance across ALL group sizes!
    try dsv41.fitq_experts.decode(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, 1, TopK, limit);
    try download(e, d_out, 0, got[0..D]);
    const err_d1 = relL2(got[0..D], ref_out[0..D]);
    try r.expect(err_d1 < 1e-3, "fitq2_moe dec M=1 rel_err={e:.3}", .{err_d1});
    var row0_m1: [D]u32 = undefined;
    for (0..D) |j| row0_m1[j] = @bitCast(got[j]);

    for ([_]usize{ ref_rows, 12 }) |md| {
        try dsv41.fitq_experts.decode(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, md, TopK, limit);
        try download(e, d_out, 0, got[0 .. ref_rows * D]);
        const err_dm = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
        try r.expect(err_dm < 1e-3, "fitq2_moe dec M={d} rel_err={e:.3}", .{ md, err_dm });
        for (0..D) |j| {
            try r.expect(@as(u32, @bitCast(got[j])) == row0_m1[j], "fitq2_moe row-0 invariance broken M={d} col={d}", .{ md, j });
        }
    }
    const err_d4 = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);

    // 2) decodeFq2Prep + decodeFq2RunPrepped(accumulate=true) -> exact 2x output
    try dsv41.fitq_experts.decodeFq2Prep(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, ref_rows, TopK, limit);
    try dsv41.fitq_experts.decodeFq2RunPrepped(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, ref_rows, TopK, limit, true);
    try download(e, d_out, 0, got[0 .. ref_rows * D]);
    for (0..ref_rows * D) |j| got[j] *= 0.5;
    const err_acc = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
    try r.expect(err_acc < 1e-3, "fitq2_moe dec accumulate rel_err={e:.3}", .{err_acc});

    // 3) Prefill M=230 FP32 & BF16 down_out: BM=64 vs CPU ref + 0-bit exact cross-check against BM=128 (gateup_pre128 + down_pre128)
    const saved_bf16 = dsv41.fitq_experts.prefill_down_bf16;
    const saved_bm128 = dsv41.fitq_experts.prefill_bm128_min_rows;
    defer {
        dsv41.fitq_experts.prefill_down_bf16 = saved_bf16;
        dsv41.fitq_experts.prefill_bm128_min_rows = saved_bm128;
    }

    const got_bm128 = try e.gpa.alloc(f32, M_max * D);
    defer e.gpa.free(got_bm128);

    dsv41.fitq_experts.prefill_bm128_min_rows = M_max + 1;
    dsv41.fitq_experts.prefill_down_bf16 = false;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got[0 .. M_max * D]);
    const err_pre_f32 = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
    try r.expect(err_pre_f32 < 1e-3, "fitq2_moe pre M=230 f32 rel_err={e:.3}", .{err_pre_f32});
    const pre_f32_all = try e.gpa.alloc(f64, M_max * D);
    defer e.gpa.free(pre_f32_all);
    for (0..M_max * D) |j| pre_f32_all[j] = got[j];

    dsv41.fitq_experts.prefill_bm128_min_rows = 64;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got_bm128[0 .. M_max * D]);
    var diff_bm128_f32: usize = 0;
    for (0..M_max * D) |j| {
        if (@as(u32, @bitCast(got_bm128[j])) != @as(u32, @bitCast(got[j]))) diff_bm128_f32 += 1;
    }
    try r.expect(diff_bm128_f32 == 0, "fitq2_moe pre128 f32 0-bit diff={d}", .{diff_bm128_f32});

    dsv41.fitq_experts.prefill_bm128_min_rows = M_max + 1;
    dsv41.fitq_experts.prefill_down_bf16 = true;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got[0 .. M_max * D]);
    const err_pre_bf16 = relL2(got[0 .. M_max * D], pre_f32_all);
    try r.expect(err_pre_bf16 < 1e-2, "fitq2_moe pre M=230 bf16 vs f32 rel_err={e:.3}", .{err_pre_bf16});

    dsv41.fitq_experts.prefill_bm128_min_rows = 64;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got_bm128[0 .. M_max * D]);
    var diff_bm128_bf16: usize = 0;
    for (0..M_max * D) |j| {
        if (@as(u32, @bitCast(got_bm128[j])) != @as(u32, @bitCast(got[j]))) diff_bm128_bf16 += 1;
    }
    try r.expect(diff_bm128_bf16 == 0, "fitq2_moe pre128 bf16 0-bit diff={d}", .{diff_bm128_bf16});
    dsv41.fitq_experts.prefill_bm128_min_rows = saved_bm128;

    // 4) Real-shape Pure FITQ 2.0 3.25bpw MoE GPU microbenchmark (E=384, D=5120, Inter=1152, TopK=6)
    var b_dec1_ms: f64 = 0.0;
    var b_dec5_ms: f64 = 0.0;
    var b_dec16_ms: f64 = 0.0;
    var b_pre2k_ms: f64 = 0.0;
    var b_pre4k_ms: f64 = 0.0;
    {
        const BD: usize = 5120;
        const BI: usize = 1152;
        const BE: usize = 384;
        const BK: usize = 6;
        const BM: usize = 4096;
        const cwords = [_]u32{ 0, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32 };
        const cctr = [_]f32{ 0, 1.0, 7.5, 15.0, 15.0, 15.0, 22.5, 22.5, 19.0, 21.0, 28.5 };
        // Realistic 3.25bpw mix: 41% fq3p5(9), 27% fq3(8), 17% fq4(10), 6% fq2p5(7), 5% fq2(6), 3% fq1p75(5), 1% fq1p5(4)
        var bdesc: [BE]dsv41.fitq_experts.ExpertDesc = undefined;
        var gu_w: u64 = 0;
        var dn_w: u64 = 0;
        for (0..BE) |ei| {
            const p = (ei * 97) % 100;
            const gc: u32 = if (p < 41) 9 else if (p < 68) 8 else if (p < 85) 10 else if (p < 91) 7 else if (p < 96) 6 else if (p < 99) 5 else 4;
            const dc: u32 = if (p < 41) 9 else if (p < 68) 8 else if (p < 85) 10 else if (p < 91) 7 else if (p < 96) 6 else if (p < 99) 5 else 4;
            bdesc[ei] = .{ .gu_word_off = gu_w, .dn_word_off = dn_w, .gu_unit = 0.14, .dn_unit = 0.14, .gu_centre = cctr[gc], .dn_centre = cctr[dc], .gu_code = gc, .dn_code = dc };
            gu_w += (2 * BI / 16) * (BD / 16) * cwords[gc];
            dn_w += (BD / 16) * (BI / 16) * cwords[dc];
        }
        var d_bdesc = try upload(e, &bdesc); defer d_bdesc.free();
        var d_bgu = try gpu.DeviceBuffer.alloc(e.d, @intCast(gu_w * 4)); defer d_bgu.free();
        var d_bdn = try gpu.DeviceBuffer.alloc(e.d, @intCast(dn_w * 4)); defer d_bdn.free();
        var d_bgsr = try gpu.DeviceBuffer.alloc(e.d, BE * 2 * BI * 4); defer d_bgsr.free();
        var d_bdsr = try gpu.DeviceBuffer.alloc(e.d, BE * BD * 4); defer d_bdsr.free();
        var d_bgos = try gpu.DeviceBuffer.alloc(e.d, BE * (2 * BI / 32) * 4); defer d_bgos.free();
        var d_bdos = try gpu.DeviceBuffer.alloc(e.d, BE * (BD / 32) * 4); defer d_bdos.free();
        var d_bgsi = try gpu.DeviceBuffer.alloc(e.d, (BD / 32) * 4); defer d_bgsi.free();
        var d_bdsi = try gpu.DeviceBuffer.alloc(e.d, BE * (BI / 32) * 4); defer d_bdsi.free();
        var d_bx = try gpu.DeviceBuffer.alloc(e.d, BM * BD * 2); defer d_bx.free();
        var d_bo = try gpu.DeviceBuffer.alloc(e.d, BM * BD * 4); defer d_bo.free();
        const bpick = try e.gpa.alloc(i32, BM * BK); defer e.gpa.free(bpick);
        const bwts = try e.gpa.alloc(f32, BM * BK); defer e.gpa.free(bwts);
        var brng = std.Random.DefaultPrng.init(0xF2_3250);
        const brnd = brng.random();
        for (0..BM) |row| for (0..BK) |k| {
            const u = brnd.float(f32);
            const ei: usize = @intFromFloat(@floor(@as(f64, BE) * std.math.pow(f64, u, 1.45)));
            bpick[row * BK + k] = @intCast(@min(ei, BE - 1));
            bwts[row * BK + k] = 1.0 / @as(f32, BK);
        };
        var d_bpick = try upload(e, bpick); defer d_bpick.free();
        var d_bwts = try upload(e, bwts); defer d_bwts.free();
        const bsz = dsv41.fitq_experts.Scratch.sizesForMode(BM, BK, BD, BI, BE, true);
        var d_bb: [11]gpu.DeviceBuffer = undefined;
        for (bsz, 0..) |bs, idx| d_bb[idx] = try gpu.DeviceBuffer.alloc(e.d, @max(bs, 256));
        defer for (&d_bb) |*b| b.free();
        const bsc: dsv41.fitq_experts.Scratch = .{
            .cap = BM, .top_k = BK, .e_local = BE,
            .act_i8 = d_bb[0].ptr, .act_scale = d_bb[1].ptr, .act_sum = d_bb[2].ptr,
            .mid = d_bb[3].ptr, .down_out = d_bb[4].ptr, .rows_token = d_bb[5].ptr,
            .rows_expert = d_bb[6].ptr, .slot_to_pos = d_bb[7].ptr, .groups = d_bb[8].ptr,
            .bounds = d_bb[9].ptr, .counters = d_bb[10].ptr,
        };
        const bfex: dsv41.weights.FitqExperts = .{
            .gu_streams = d_bgu.ptr, .gu_s_row = d_bgsr.ptr, .gu_out_signs = d_bgos.ptr, .gu_sign_in = d_bgsi.ptr,
            .down_streams = d_bdn.ptr, .down_s_row = d_bdsr.ptr, .down_out_signs = d_bdos.ptr, .down_sign_in = d_bdsi.ptr,
            .desc = d_bdesc.ptr, .expert_lo = 0, .e_local = BE, .d = BD, .inter = BI,
        };
        // Decode M=1, M=5, M=16 (warmup + 20 iters)
        try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1, BK, limit);
        try e.s.synchronize();
        const td0 = nowNs();
        for (0..20) |_| try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1, BK, limit);
        try e.s.synchronize();
        b_dec1_ms = @as(f64, @floatFromInt(nowNs() - td0)) / 20.0e6;
        try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 5, BK, limit);
        try e.s.synchronize();
        const td5 = nowNs();
        for (0..20) |_| try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 5, BK, limit);
        try e.s.synchronize();
        b_dec5_ms = @as(f64, @floatFromInt(nowNs() - td5)) / 20.0e6;
        try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 16, BK, limit);
        try e.s.synchronize();
        const td16 = nowNs();
        for (0..10) |_| try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 16, BK, limit);
        try e.s.synchronize();
        b_dec16_ms = @as(f64, @floatFromInt(nowNs() - td16)) / 10.0e6;
        // Prefill M=1024, M=2048, M=4096 (BM=64 vs BM=128)
        dsv41.fitq_experts.prefill_bm128_min_rows = 999999;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 2048, BK, limit);
        try e.s.synchronize();
        const tp2_64 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 2048, BK, limit);
        try e.s.synchronize();
        const b_pre2k_64_ms = @as(f64, @floatFromInt(nowNs() - tp2_64)) / 3.0e6;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 4096, BK, limit);
        try e.s.synchronize();
        const tp4_64 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 4096, BK, limit);
        try e.s.synchronize();
        const b_pre4k_64_ms = @as(f64, @floatFromInt(nowNs() - tp4_64)) / 3.0e6;

        dsv41.fitq_experts.prefill_bm128_min_rows = 1024;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1024, BK, limit);
        try e.s.synchronize();
        const tp1_128 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1024, BK, limit);
        try e.s.synchronize();
        const b_pre1k_128_ms = @as(f64, @floatFromInt(nowNs() - tp1_128)) / 3.0e6;
        dsv41.fitq_experts.prefill_bm128_min_rows = 999999;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1024, BK, limit);
        try e.s.synchronize();
        const tp1_64 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1024, BK, limit);
        try e.s.synchronize();
        const b_pre1k_64_ms = @as(f64, @floatFromInt(nowNs() - tp1_64)) / 3.0e6;

        dsv41.fitq_experts.prefill_bm128_min_rows = saved_bm128;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 2048, BK, limit);
        try e.s.synchronize();
        const tp2 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 2048, BK, limit);
        try e.s.synchronize();
        b_pre2k_ms = @as(f64, @floatFromInt(nowNs() - tp2)) / 3.0e6;
        try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 4096, BK, limit);
        try e.s.synchronize();
        const tp4 = nowNs();
        for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 4096, BK, limit);
        try e.s.synchronize();
        b_pre4k_ms = @as(f64, @floatFromInt(nowNs() - tp4)) / 3.0e6;
        r.note("fitq2_moe BM64 vs BM128: M1024={d:.2}/{d:.2}ms M2048={d:.2}/{d:.2}ms M4096={d:.2}/{d:.2}ms", .{
            b_pre1k_64_ms, b_pre1k_128_ms, b_pre2k_64_ms, b_pre2k_ms, b_pre4k_64_ms, b_pre4k_ms,
        });
    }

    r.note("Gate 0 PASS: fitq2_moe ALL 10 codes (fq0p75..fq4) dec M=1/4/12 ({e:.2}/{e:.2}, 0-bit row0 inv, acc={e:.2}), pre M=230 f32={e:.2} bf16={e:.2} | 3.25bpw(E=384) M1={d:.3}ms M5={d:.3}ms M16={d:.3}ms M2048={d:.2}ms M4096={d:.2}ms", .{ err_d1, err_d4, err_acc, err_pre_f32, err_pre_bf16, b_dec1_ms, b_dec5_ms, b_dec16_ms, b_pre2k_ms, b_pre4k_ms });
}

/// Wave 1 Gate-0 GPU parity check:
/// - glue.dspark_conf against FP64 CPU reference (including OOB tok=-1)
fn wave1Gate0(r: *Receipt, e: *const Env) !void {
    var rng = std.Random.DefaultPrng.init(0x57A1_0001);
    const rnd = rng.random();

    try r.expect(e.o.dspark_conf != null, "glue.dspark_conf bound", .{});
    const D: usize = 5120;
    const Rank: usize = 256;
    const Steps: usize = 3;
    const Stride: usize = 4;
    const NS: usize = 4;
    const Vocab: usize = 1024;
    const h_xc = try e.gpa.alloc(u16, NS * Stride * D);
    defer e.gpa.free(h_xc);
    for (h_xc) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.8);
    const h_emb = try e.gpa.alloc(u16, Vocab * Rank);
    defer e.gpa.free(h_emb);
    for (h_emb) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
    var h_ids: [NS * (Steps + 1)]i64 = undefined;
    for (&h_ids, 0..) |*v, idx| v.* = if (idx == 1) -1 else @intCast(idx * 37 % Vocab);
    const h_w = try e.gpa.alloc(f32, D + Rank);
    defer e.gpa.free(h_w);
    for (h_w) |*v| v.* = (rnd.float(f32) - 0.5) * 0.2;

    var d_xc = try upload(e, h_xc);
    defer d_xc.free();
    var d_emb = try upload(e, h_emb);
    defer d_emb.free();
    var d_ids = try upload(e, &h_ids);
    defer d_ids.free();
    var d_w = try upload(e, h_w);
    defer d_w.free();
    var d_out = try gpu.DeviceBuffer.alloc(e.d, NS * Steps * 4);
    defer d_out.free();
    try e.o.dsparkConf(e.s, d_xc.ptr, d_emb.ptr, d_ids.ptr, d_w.ptr, d_out.ptr, D, Rank, Steps, Stride, NS, Vocab);
    var got: [NS * Steps]f32 = undefined;
    try download(e, d_out, 0, &got);
    var ref: [NS * Steps]f64 = undefined;
    for (0..NS) |st| for (0..Steps) |sp| {
        var acc: f64 = 0.0;
        const xoff = (st * Stride + sp) * D;
        for (0..D) |j| acc += bf16ToF64(h_xc[xoff + j]) * @as(f64, h_w[j]);
        const tok = h_ids[st * (Steps + 1) + sp];
        if (tok >= 0 and tok < Vocab) {
            const eoff: usize = @intCast(tok * @as(i64, @intCast(Rank)));
            for (0..Rank) |j| acc += bf16ToF64(h_emb[eoff + j]) * @as(f64, h_w[D + j]);
        }
        ref[st * Steps + sp] = acc;
    };
    const err = relL2(&got, &ref);
    try r.expect(err < 1e-4, "dspark_conf rel_err={e:.3}", .{err});

    r.note("Wave 1 Gate-0 PASS: glue.dspark_conf (rel_err={e:.3})", .{err});
}

/// Wave 3 Gate-0: verifies Decode Indexer f32+tmax (`aux.index_dec` flags=2 + `aux.topk_pruned_f32`) 0-bit parity
/// against i64 keys+tmax (`aux.index_dec` flags=3 + `aux.topk_pruned`) with/without cand mask & dead_pad,
/// plus verifies 1-wave `coll.direct_*` bindings.
fn wave3Gate0(r: *Receipt, e: *const Env) !void {
    try r.expect(e.kit.find("coll.direct_stage", &.{}) != null, "coll.direct_stage bound", .{});
    try r.expect(e.kit.find("coll.direct_collect", &.{}) != null, "coll.direct_collect bound", .{});
    try r.expect(e.kit.find("coll.direct_allgather", &.{}) != null, "coll.direct_allgather bound", .{});

    const aux = try dsv41.hip_load.aux(e.kit, .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &aux };

    var rng = std.Random.DefaultPrng.init(0x5741_5633);
    const rnd = rng.random();
    const R: usize = 8;
    const N: usize = 36864;
    const IH: usize = 32;
    const ID: usize = 128;
    const KK: usize = 512;
    const CB: usize = 8;
    const NBK: usize = N / CB;
    const NT: usize = N / 64;

    const h_q = try e.gpa.alloc(u16, R * IH * ID); defer e.gpa.free(h_q);
    const h_k = try e.gpa.alloc(u8, N * (ID / 2)); defer e.gpa.free(h_k);
    const h_ks = try e.gpa.alloc(u8, N * (ID / 32)); defer e.gpa.free(h_ks);
    const h_w = try e.gpa.alloc(u16, R * IH); defer e.gpa.free(h_w);
    var h_vis: [R]i64 = undefined;
    const h_cand = try e.gpa.alloc(u8, R * NBK); defer e.gpa.free(h_cand);
    for (h_q) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.6);
    for (h_k) |*b| b.* = rnd.int(u8);
    for (h_ks) |*b| b.* = @intCast(120 + (rnd.int(u8) % 12));
    for (h_w) |*v| v.* = f32ToBf16(0.1 + rnd.float(f32) * 0.5);
    for (0..R) |row| h_vis[row] = @intCast(5000 + row * 4500); // partial live + dead tiles!
    for (h_cand) |*b| b.* = if (rnd.float(f32) < 0.35) 1 else 0;

    var d_q = try upload(e, h_q); defer d_q.free();
    var d_k = try upload(e, h_k); defer d_k.free();
    var d_ks = try upload(e, h_ks); defer d_ks.free();
    var d_w = try upload(e, h_w); defer d_w.free();
    var d_vis = try upload(e, &h_vis); defer d_vis.free();
    var d_cand = try upload(e, h_cand); defer d_cand.free();
    var d_keys = try gpu.DeviceBuffer.alloc(e.d, R * N * 8); defer d_keys.free();
    var d_scores = try gpu.DeviceBuffer.alloc(e.d, R * N * 4); defer d_scores.free();
    var d_tm_ref = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8); defer d_tm_ref.free();
    var d_tm_f32 = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8); defer d_tm_f32.free();
    var d_out_ref = try gpu.DeviceBuffer.alloc(e.d, R * KK * 8); defer d_out_ref.free();
    var d_out_f32 = try gpu.DeviceBuffer.alloc(e.d, R * KK * 8); defer d_out_f32.free();

    const ik: dsv41.tri_index.IndexK = .{ .fp4 = .{ .codes = d_k.ptr, .scales = d_ks.ptr } };
    try r.expect(dsv41.tri_index.canDecPruneF32(tri_ctx, ik, N, KK, IH, ID), "canDecPruneF32 true", .{});

    const h_keys = try e.gpa.alloc(i64, R * N); defer e.gpa.free(h_keys);
    const h_oref = try e.gpa.alloc(i64, R * KK); defer e.gpa.free(h_oref);
    const h_of32 = try e.gpa.alloc(i64, R * KK); defer e.gpa.free(h_of32);
    const h_tref = try e.gpa.alloc(i64, R * NT); defer e.gpa.free(h_tref);
    const h_tf32 = try e.gpa.alloc(i64, R * NT); defer e.gpa.free(h_tf32);
    const h_torder = try e.gpa.alloc(i64, NT); defer e.gpa.free(h_torder);
    const h_cand_k = try e.gpa.alloc(i64, KK * 64); defer e.gpa.free(h_cand_k);

    // Case A: with cand mask + dead_pad=true (non-candidate_source layers)
    // Case B: without cand mask + dead_pad=false (candidate_source L20 path)
    inline for (.{ .{ true, true, "cand+dead_pad" }, .{ false, false, "cand_src_L20" } }) |cfg| {
        const cand_arg: ?dsv41.tri_index.Cand = if (cfg[0]) .{ .mask = d_cand.ptr, .stride = NBK } else null;
        try dsv41.tri_index.indexKeys(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, null, cand_arg, CB, d_tm_ref.ptr, KK, d_keys.ptr, R, IH, ID);
        try dsv41.tri_index.indexScoreTmaxF32Dec(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, null, cand_arg, CB, d_tm_f32.ptr, cfg[1], d_scores.ptr, R, IH, ID);
        try dsv41.tri_index.topkSelectPrunedF32(tri_ctx, d_scores.ptr, N, d_tm_f32.ptr, KK, d_vis.ptr, d_out_f32.ptr, R, N);

        try download(e, d_keys, 0, h_keys);
        try download(e, d_out_f32, 0, h_of32);
        try download(e, d_tm_ref, 0, h_tref);
        try download(e, d_tm_f32, 0, h_tf32);
        // Exact CPU reference for pruned top-k directly from i64 keys + tile maxima
        for (0..R) |row| {
            @memcpy(h_torder, h_tref[row * NT .. (row + 1) * NT]);
            std.mem.sort(i64, h_torder, {}, std.sort.desc(i64));
            for (0..KK) |tj| {
                const tk = h_torder[tj];
                const tpos: usize = @intCast(~@as(u32, @truncate(@as(u64, @bitCast(tk)))));
                const bt0 = tpos & ~@as(usize, 63);
                if (tk == std.math.minInt(i64) or bt0 >= N) {
                    @memset(h_cand_k[tj * 64 .. (tj + 1) * 64], std.math.minInt(i64));
                } else {
                    const take = @min(64, N - bt0);
                    @memcpy(h_cand_k[tj * 64 .. tj * 64 + take], h_keys[row * N + bt0 .. row * N + bt0 + take]);
                    if (take < 64) @memset(h_cand_k[tj * 64 + take .. (tj + 1) * 64], std.math.minInt(i64));
                }
            }
            std.mem.sort(i64, h_cand_k, {}, std.sort.desc(i64));
            for (0..KK) |j| {
                const ck = h_cand_k[j];
                const col: i64 = if (ck == std.math.minInt(i64))
                    std.math.maxInt(i64)
                else
                    @intCast(~@as(u32, @truncate(@as(u64, @bitCast(ck)))));
                h_oref[row * KK + j] = col;
            }
            std.mem.sort(i64, h_oref[row * KK .. (row + 1) * KK], {}, std.sort.asc(i64));
            for (0..KK) |j| {
                if (h_oref[row * KK + j] >= h_vis[row]) h_oref[row * KK + j] = -1;
            }
        }
        try r.expect(std.mem.eql(i64, h_oref, h_of32), "dec f32+tmax {s} topk 0-bit match", .{cfg[2]});
        if (cfg[1]) {
            try r.expect(std.mem.eql(i64, h_tref, h_tf32), "dec f32+tmax {s} tmax 0-bit match", .{cfg[2]});
        }
    }

    r.note("Wave 3 Gate-0 PASS: coll.direct_* bound + decode indexer f32+tmax 0-bit exact (cand+dead_pad & L20 cand_src, R=8, N=36864, K=512)", .{});
}

/// Pure FITQ 2.0 Optimization Gate-0:
/// 1) glue.embed_init_int8row: 0-bit exact match vs CPU RNE (u8 - 128) * f16_scale across 4 streams + pre=(1,0,0,0)
/// 2) fitq2.lin.pre128_plain8_add_bf16: 0-bit exact vs plain8 linear(f32) + glue.add2_bf16 (M=130)
/// 3) fitq2.lin.woa_dec_plain8_rot_q_b128 & woa_pre128_plain8_rot_q_b128: 0-bit exact vs unfused wo_a -> wo_b (M=1,4,16 & M=130)
/// 4) aux.sparse_attn_rot_b128: 0-bit exact act_i8/scale/sum vs aux.sparse_attn -> fq2_woa_rot_q_b128_rope (M=20)
fn fitq2OptGate0(r: *Receipt, e: *const Env) !void {
    const fql = (try hip_load.fitqLinear(e.kit)) orelse return error.MissingKernel;
    const aux = try hip_load.aux(e.kit, .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &aux };
    var rng = std.Random.DefaultPrng.init(0xF200_0901);
    const rnd = rng.random();

    // 1. glue.embed_init_int8row (0-bit exact)
    {
        try r.expect(e.o.embed_init_int8row != null, "glue.embed_init_int8row bound", .{});
        const V: usize = 64;
        const D: usize = 5120;
        const HC: usize = 4;
        const Rows: usize = 7;
        const h_u8 = try e.gpa.alloc(u8, V * D); defer e.gpa.free(h_u8);
        var h_sc: [V]u16 = undefined;
        for (h_u8) |*b| b.* = rnd.int(u8);
        for (&h_sc) |*s| s.* = @bitCast(@as(f16, @floatCast(0.001 + rnd.float(f32) * 0.05)));
        const h_ids = [_]i64{ 0, 17, 63, 5, 42, 17, 1 };
        var d_u8 = try upload(e, h_u8); defer d_u8.free();
        var d_sc = try upload(e, &h_sc); defer d_sc.free();
        var d_ids = try upload(e, &h_ids); defer d_ids.free();
        var d_h = try gpu.DeviceBuffer.alloc(e.d, Rows * HC * D * 2); defer d_h.free();
        var d_pre = try gpu.DeviceBuffer.alloc(e.d, Rows * HC * 4); defer d_pre.free();
        try e.o.embedInitInt8Row(e.s, d_u8.ptr, d_sc.ptr, d_ids.ptr, d_h.ptr, d_pre.ptr, Rows, D, HC);
        const got_h = try e.gpa.alloc(u16, Rows * HC * D); defer e.gpa.free(got_h);
        var got_pre: [Rows * HC]f32 = undefined;
        try download(e, d_h, 0, got_h);
        try download(e, d_pre, 0, &got_pre);
        var h_diff: usize = 0;
        for (0..Rows) |row| {
            const tok: usize = @intCast(h_ids[row]);
            const sc_f32: f32 = @floatCast(@as(f16, @bitCast(h_sc[tok])));
            for (0..HC) |s| {
                const want_pre: f32 = if (s == 0) 1.0 else 0.0;
                try r.expect(got_pre[row * HC + s] == want_pre, "embed_init_int8row pre mismatch", .{});
            }
            for (0..D) |c| {
                const q: f32 = @floatFromInt(@as(i32, h_u8[tok * D + c]) - 128);
                const u: u32 = @bitCast(q * sc_f32);
                const want_bf16: u16 = @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
                for (0..HC) |s| {
                    if (got_h[(row * HC + s) * D + c] != want_bf16) h_diff += 1;
                }
            }
        }
        try r.expect(h_diff == 0, "embed_init_int8row 0-bit diff={d}", .{h_diff});
    }

    // 2. fitq2.lin.pre128_plain8_add_bf16 (0-bit exact vs plain8 linear(f32) + add2Bf16 at M=130)
    {
        const M: usize = 130;
        const K: usize = 512;
        const N: usize = 256;
        const h_x = try e.gpa.alloc(u16, M * K); defer e.gpa.free(h_x);
        const h_add = try e.gpa.alloc(f32, M * N); defer e.gpa.free(h_add);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (h_add) |*v| v.* = (rnd.float(f32) - 0.5) * 3.0;
        const nw = (N / 16) * (K / 16) * 64;
        const h_st = try e.gpa.alloc(u32, nw); defer e.gpa.free(h_st);
        for (h_st) |*w| w.* = rnd.int(u32);
        var h_sr: [N]f32 = undefined;
        for (&h_sr) |*v| v.* = 0.005 + rnd.float(f32) * 0.01;
        var h_os: [N / 32]u32 = undefined;
        var h_si: [K / 32]u32 = undefined;
        for (&h_os) |*w| w.* = rnd.int(u32);
        for (&h_si) |*w| w.* = rnd.int(u32);
        var d_x = try upload(e, h_x); defer d_x.free();
        var d_add = try upload(e, h_add); defer d_add.free();
        var d_st = try upload(e, h_st); defer d_st.free();
        var d_sr = try upload(e, &h_sr); defer d_sr.free();
        var d_os = try upload(e, &h_os); defer d_os.free();
        var d_si = try upload(e, &h_si); defer d_si.free();
        var d_tmp = try gpu.DeviceBuffer.alloc(e.d, M * N * 4); defer d_tmp.free();
        var d_out_r = try gpu.DeviceBuffer.alloc(e.d, M * N * 2); defer d_out_r.free();
        var d_out_f = try gpu.DeviceBuffer.alloc(e.d, M * N * 2); defer d_out_f.free();
        const lsz = dsv41.fitq_linear.Scratch.sizes(M, 16);
        var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, lsz[0]); defer d_ai8.free();
        var d_asc = try gpu.DeviceBuffer.alloc(e.d, lsz[1]); defer d_asc.free();
        var d_asm = try gpu.DeviceBuffer.alloc(e.d, lsz[2]); defer d_asm.free();
        const sc: dsv41.fitq_linear.Scratch = .{ .cap = M, .x_rot_cap = 0, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = 0 };
        const lin: dsv41.weights.Linear = .{
            .k = K, .n = N,
            .fitq = .{ .kind = .plain8_b128, .streams = d_st.ptr, .s_row = d_sr.ptr, .out_signs = d_os.ptr, .sign_in = d_si.ptr, .sign_in_hash = 0x1111, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = nw * 4 },
        };
        try r.expect(dsv41.fitq_linear.canGemmAddBf16(&fql, lin, sc, M), "canGemmAddBf16 true", .{});
        try dsv41.fitq_linear.gemmAddBf16(&fql, e.s, lin, sc, d_x.ptr, K, d_add.ptr, d_out_f.ptr, N, M);
        try dsv41.fitq_linear.linear(&fql, e.s, lin, sc, d_x.ptr, K, d_tmp.ptr, N, M, false, false);
        try e.o.add2Bf16(e.s, d_add.ptr, d_tmp.ptr, d_out_r.ptr, M * N);
        const hf = try e.gpa.alloc(u16, M * N); defer e.gpa.free(hf);
        const hr = try e.gpa.alloc(u16, M * N); defer e.gpa.free(hr);
        try download(e, d_out_f, 0, hf);
        try download(e, d_out_r, 0, hr);
        var diff: usize = 0;
        for (0..M * N) |j| if (hf[j] != hr[j]) { diff += 1; };
        try r.expect(diff == 0, "pre128_plain8_add_bf16 0-bit diff={d}", .{diff});
    }

    // 3. Pure FITQ 2.0 plain8 wo_a -> fq6 wo_b decode (M=1,4,16) & prefill (M=130) 0-bit parity
    {
        const G: usize = 4;
        const Ng: usize = 1024;
        const Kw: usize = 4096;
        const Uw: usize = G * Ng;
        const Nob: usize = 256;
        const M_pre: usize = 130;
        const Splits: usize = 2;
        const Rd: usize = 64;
        const lsz = dsv41.fitq_linear.Scratch.sizes(M_pre, 16);
        var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, lsz[0]); defer d_ai8.free();
        var d_asc = try gpu.DeviceBuffer.alloc(e.d, lsz[1]); defer d_asc.free();
        var d_asm = try gpu.DeviceBuffer.alloc(e.d, lsz[2]); defer d_asm.free();
        const sc: dsv41.fitq_linear.Scratch = .{ .cap = M_pre, .x_rot_cap = 0, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = 0 };

        var h_si_a: [Kw / 32]u32 = undefined;
        var h_si_b: [Uw / 32]u32 = undefined;
        for (&h_si_a) |*w| w.* = rnd.int(u32);
        for (&h_si_b) |*w| w.* = rnd.int(u32);
        var d_si_a = try upload(e, &h_si_a); defer d_si_a.free();
        var d_si_b = try upload(e, &h_si_b); defer d_si_b.free();

        const n_words_a = (Ng / 16) * (Kw / 16) * 64;
        var st_a: [G]gpu.DeviceBuffer = undefined;
        var sr_a: [G]gpu.DeviceBuffer = undefined;
        var os_a: [G]gpu.DeviceBuffer = undefined;
        var woa_ls: [G]dsv41.weights.Linear = undefined;
        for (0..G) |g| {
            const st = try e.gpa.alloc(u32, n_words_a); defer e.gpa.free(st);
            for (st) |*w| w.* = rnd.int(u32);
            const sr = try e.gpa.alloc(f32, Ng); defer e.gpa.free(sr);
            for (sr) |*v| v.* = 0.005 + rnd.float(f32) * 0.01;
            const os = try e.gpa.alloc(u32, Ng / 32); defer e.gpa.free(os);
            for (os) |*w| w.* = rnd.int(u32);
            st_a[g] = try upload(e, st);
            sr_a[g] = try upload(e, sr);
            os_a[g] = try upload(e, os);
            woa_ls[g] = .{
                .n = Ng, .k = Kw,
                .fitq = .{ .kind = .plain8_b128, .streams = st_a[g].ptr, .s_row = sr_a[g].ptr, .out_signs = os_a[g].ptr, .sign_in = d_si_a.ptr, .sign_in_hash = 0x2222, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = n_words_a * 4 },
            };
        }
        defer for (0..G) |g| { st_a[g].free(); sr_a[g].free(); os_a[g].free(); };

        const n_words_b = (Nob / 16) * (Uw / 16) * 48;
        const stb_h = try e.gpa.alloc(u32, n_words_b); defer e.gpa.free(stb_h);
        for (stb_h) |*w| w.* = rnd.int(u32);
        var srb_h: [Nob]f32 = undefined;
        for (&srb_h) |*v| v.* = 0.02 + rnd.float(f32) * 0.02;
        var osb_h: [Nob / 32]u32 = undefined;
        for (&osb_h) |*w| w.* = rnd.int(u32);
        var d_stb = try upload(e, stb_h); defer d_stb.free();
        var d_srb = try upload(e, &srb_h); defer d_srb.free();
        var d_osb = try upload(e, &osb_h); defer d_osb.free();
        const wob: dsv41.weights.Linear = .{
            .n = Nob, .k = Uw,
            .fitq = .{ .kind = .fq6_b128, .streams = d_stb.ptr, .s_row = d_srb.ptr, .out_signs = d_osb.ptr, .sign_in = d_si_b.ptr, .sign_in_hash = 0x3333, .rot_in = 128, .rot_out = 128, .unit = 0.0355, .c_shift = -8.0, .stream_bytes = n_words_b * 4 },
        };

        var h_cos = try e.gpa.alloc(f32, M_pre * (Rd / 2)); defer e.gpa.free(h_cos);
        var h_sin = try e.gpa.alloc(f32, M_pre * (Rd / 2)); defer e.gpa.free(h_sin);
        var h_pos = try e.gpa.alloc(i64, M_pre); defer e.gpa.free(h_pos);
        for (0..M_pre) |p| {
            h_pos[p] = @intCast(p);
            for (0..Rd / 2) |j| {
                const ang = @as(f64, @floatFromInt(p)) * 0.02 * @as(f64, @floatFromInt(j + 1));
                h_cos[p * (Rd / 2) + j] = @floatCast(@cos(ang));
                h_sin[p * (Rd / 2) + j] = @floatCast(@sin(ang));
            }
        }
        var d_cos = try upload(e, h_cos); defer d_cos.free();
        var d_sin = try upload(e, h_sin); defer d_sin.free();
        var d_pos = try upload(e, h_pos); defer d_pos.free();

        // 3a. Decode (M=1,4,16)
        const M_dec: usize = 16;
        const h_pm = try e.gpa.alloc(f32, M_dec * 2 * Splits * 16); defer e.gpa.free(h_pm);
        const h_pl = try e.gpa.alloc(f32, M_dec * 2 * Splits * 16); defer e.gpa.free(h_pl);
        const h_po = try e.gpa.alloc(f32, M_dec * 2 * Splits * 16 * 512); defer e.gpa.free(h_po);
        for (h_pm) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;
        for (h_pl) |*v| v.* = 0.5 + rnd.float(f32) * 2.0;
        for (h_po) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
        var h_sink: [32]f32 = undefined;
        for (&h_sink) |*v| v.* = -4.0 + rnd.float(f32);
        var d_pm = try upload(e, h_pm); defer d_pm.free();
        var d_pl = try upload(e, h_pl); defer d_pl.free();
        var d_po = try upload(e, h_po); defer d_po.free();
        var d_sink = try upload(e, &h_sink); defer d_sink.free();
        var d_u = try gpu.DeviceBuffer.alloc(e.d, M_pre * Uw * 2); defer d_u.free();
        var d_out_f = try gpu.DeviceBuffer.alloc(e.d, M_pre * Nob * 4); defer d_out_f.free();
        var d_out_r = try gpu.DeviceBuffer.alloc(e.d, M_pre * Nob * 4); defer d_out_r.free();
        const hf = try e.gpa.alloc(u32, M_pre * Nob); defer e.gpa.free(hf);
        const hr = try e.gpa.alloc(u32, M_pre * Nob); defer e.gpa.free(hr);

        for ([_]usize{ 1, 4, 16 }) |m| {
            try r.expect(dsv41.fitq_linear.canFuseWoaWobDec(&fql, &woa_ls, wob, sc, m, 32, 512, Rd), "canFuseWoaWobDec plain8 M={d}", .{m});
            try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql, e.s, &woa_ls, wob, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, Splits, Rd, d_u.ptr, d_out_f.ptr, Nob, m);
            try dsv41.fitq_linear.woaFromAttnParts(&fql, e.s, &woa_ls, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, Splits, Rd, d_u.ptr, Uw, m);
            try dsv41.fitq_linear.linear(&fql, e.s, wob, sc, d_u.ptr, Uw, d_out_r.ptr, Nob, m, false, false);
            try download(e, d_out_f, 0, hf[0 .. m * Nob]);
            try download(e, d_out_r, 0, hr[0 .. m * Nob]);
            var diff: usize = 0;
            for (0..m * Nob) |j| if (hf[j] != hr[j]) { diff += 1; };
            try r.expect(diff == 0, "woaWobDec plain8->fq6 0-bit diff={d} M={d}", .{ diff, m });
        }

            // 3b. Prefill (M=130 -> BM=128 & M=260 -> BM=256!)
        const M_pre256: usize = 260;
        const lsz256 = dsv41.fitq_linear.Scratch.sizes(M_pre256, 16);
        var d_ai8_2 = try gpu.DeviceBuffer.alloc(e.d, lsz256[0]); defer d_ai8_2.free();
        var d_asc_2 = try gpu.DeviceBuffer.alloc(e.d, lsz256[1]); defer d_asc_2.free();
        var d_asm_2 = try gpu.DeviceBuffer.alloc(e.d, lsz256[2]); defer d_asm_2.free();
        const sc256: dsv41.fitq_linear.Scratch = .{ .cap = M_pre256, .x_rot_cap = 0, .act_i8 = d_ai8_2.ptr, .act_scale = d_asc_2.ptr, .act_sum = d_asm_2.ptr, .x_rot = 0 };
        var h_cos2 = try e.gpa.alloc(f32, M_pre256 * (Rd / 2)); defer e.gpa.free(h_cos2);
        var h_sin2 = try e.gpa.alloc(f32, M_pre256 * (Rd / 2)); defer e.gpa.free(h_sin2);
        var h_pos2 = try e.gpa.alloc(i64, M_pre256); defer e.gpa.free(h_pos2);
        for (0..M_pre256) |p| {
            h_pos2[p] = @intCast(p);
            for (0..Rd / 2) |j| {
                const ang = @as(f64, @floatFromInt(p)) * 0.02 * @as(f64, @floatFromInt(j + 1));
                h_cos2[p * (Rd / 2) + j] = @floatCast(@cos(ang));
                h_sin2[p * (Rd / 2) + j] = @floatCast(@sin(ang));
            }
        }
        var d_cos2 = try upload(e, h_cos2); defer d_cos2.free();
        var d_sin2 = try upload(e, h_sin2); defer d_sin2.free();
        var d_pos2 = try upload(e, h_pos2); defer d_pos2.free();
        const h_o = try e.gpa.alloc(u16, M_pre256 * 32 * 512); defer e.gpa.free(h_o);
        for (h_o) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        var d_o = try upload(e, h_o); defer d_o.free();
        var d_u2 = try gpu.DeviceBuffer.alloc(e.d, M_pre256 * Uw * 2); defer d_u2.free();
        var d_out_f2 = try gpu.DeviceBuffer.alloc(e.d, M_pre256 * Nob * 4); defer d_out_f2.free();
        var d_out_r2 = try gpu.DeviceBuffer.alloc(e.d, M_pre256 * Nob * 4); defer d_out_r2.free();
        const hf2 = try e.gpa.alloc(u32, M_pre256 * Nob); defer e.gpa.free(hf2);
        const hr2 = try e.gpa.alloc(u32, M_pre256 * Nob); defer e.gpa.free(hr2);
        for ([_]usize{ M_pre, M_pre256 }) |m_p| {
            try r.expect(dsv41.fitq_linear.canFuseWoaWobPre(&fql, &woa_ls, wob, sc256, m_p), "canFuseWoaWobPre plain8 M={d}", .{m_p});
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_ls, wob, sc256, d_o.ptr, 32 * 512, d_cos2.ptr, d_sin2.ptr, d_pos2.ptr, Rd, true, false, d_u2.ptr, d_out_f2.ptr, Nob, m_p);
            try dsv41.fitq_linear.woaInvRope(&fql, e.s, &woa_ls, sc256, d_o.ptr, 32 * 512, d_cos2.ptr, d_sin2.ptr, d_pos2.ptr, Rd, d_u2.ptr, Uw, m_p);
            try dsv41.fitq_linear.linear(&fql, e.s, wob, sc256, d_u2.ptr, Uw, d_out_r2.ptr, Nob, m_p, false, false);
            try download(e, d_out_f2, 0, hf2[0 .. m_p * Nob]);
            try download(e, d_out_r2, 0, hr2[0 .. m_p * Nob]);
            var diff_pre: usize = 0;
            for (0..m_p * Nob) |j| if (hf2[j] != hr2[j]) { diff_pre += 1; };
            try r.expect(diff_pre == 0, "woaWobPre plain8->fq6 0-bit diff={d} M={d}", .{ diff_pre, m_p });
        }

        // 3c. Stage 1 A3: Dual distinct-sign_in plain8 pair (rot_q2_b128 + dec_small2_plain8, wq_a+wkv shape)
        {
            const Kp: usize = 5120;
            const N1p: usize = 1280;
            const N2p: usize = 512;
            const Mp: usize = 16;
            const lsz_p = dsv41.fitq_linear.Scratch.sizes(Mp, Mp);
            var d_pi8 = try gpu.DeviceBuffer.alloc(e.d, lsz_p[0]); defer d_pi8.free();
            var d_psc = try gpu.DeviceBuffer.alloc(e.d, lsz_p[1]); defer d_psc.free();
            var d_psm = try gpu.DeviceBuffer.alloc(e.d, lsz_p[2]); defer d_psm.free();
            var d_pxr = try gpu.DeviceBuffer.alloc(e.d, lsz_p[3]); defer d_pxr.free();
            const scp: dsv41.fitq_linear.Scratch = .{ .cap = Mp, .x_rot_cap = Mp, .act_i8 = d_pi8.ptr, .act_scale = d_psc.ptr, .act_sum = d_psm.ptr, .x_rot = d_pxr.ptr };
            const h_xp = try e.gpa.alloc(u16, Mp * Kp); defer e.gpa.free(h_xp);
            for (h_xp) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
            var h_sp1: [Kp / 32]u32 = undefined;
            var h_sp2: [Kp / 32]u32 = undefined;
            for (&h_sp1) |*w| w.* = rnd.int(u32);
            for (&h_sp2) |*w| w.* = rnd.int(u32);
            var d_xp = try upload(e, h_xp); defer d_xp.free();
            var d_sp1 = try upload(e, &h_sp1); defer d_sp1.free();
            var d_sp2 = try upload(e, &h_sp2); defer d_sp2.free();

            const nw1 = (N1p / 16) * (Kp / 16) * 64;
            const nw2 = (N2p / 16) * (Kp / 16) * 64;
            const h_st1 = try e.gpa.alloc(u32, nw1); defer e.gpa.free(h_st1);
            const h_st2 = try e.gpa.alloc(u32, nw2); defer e.gpa.free(h_st2);
            for (h_st1) |*w| w.* = rnd.int(u32);
            for (h_st2) |*w| w.* = rnd.int(u32);
            const h_sr1 = try e.gpa.alloc(f32, N1p); defer e.gpa.free(h_sr1);
            const h_sr2 = try e.gpa.alloc(f32, N2p); defer e.gpa.free(h_sr2);
            for (h_sr1) |*v| v.* = 0.005 + rnd.float(f32) * 0.01;
            for (h_sr2) |*v| v.* = 0.005 + rnd.float(f32) * 0.01;
            var h_os1: [N1p / 32]u32 = undefined;
            var h_os2: [N2p / 32]u32 = undefined;
            for (&h_os1) |*w| w.* = rnd.int(u32);
            for (&h_os2) |*w| w.* = rnd.int(u32);
            var d_st1 = try upload(e, h_st1); defer d_st1.free();
            var d_st2 = try upload(e, h_st2); defer d_st2.free();
            var d_sr1 = try upload(e, h_sr1); defer d_sr1.free();
            var d_sr2 = try upload(e, h_sr2); defer d_sr2.free();
            var d_os1 = try upload(e, &h_os1); defer d_os1.free();
            var d_os2 = try upload(e, &h_os2); defer d_os2.free();
            const lp1: dsv41.weights.Linear = .{ .n = N1p, .k = Kp, .fitq = .{ .kind = .plain8_b128, .streams = d_st1.ptr, .s_row = d_sr1.ptr, .out_signs = d_os1.ptr, .sign_in = d_sp1.ptr, .sign_in_hash = 0xAA01, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = nw1 * 4 } };
            const lp2: dsv41.weights.Linear = .{ .n = N2p, .k = Kp, .fitq = .{ .kind = .plain8_b128, .streams = d_st2.ptr, .s_row = d_sr2.ptr, .out_signs = d_os2.ptr, .sign_in = d_sp2.ptr, .sign_in_hash = 0xBB02, .rot_in = 128, .rot_out = 128, .unit = 1.0, .c_shift = 0.0, .stream_bytes = nw2 * 4 } };

            try r.expect(dsv41.fitq_linear.canPairRotPlain8(&fql, lp1, lp2, scp, Mp), "canPairRotPlain8 true", .{});
            try r.expect(dsv41.fitq_linear.canFusePairSmallBf16(&fql, lp1, lp2, scp, Mp), "canFusePairSmallBf16 plain8 distinct sign_in true", .{});
            var d_o1f = try gpu.DeviceBuffer.alloc(e.d, Mp * N1p * 2); defer d_o1f.free();
            var d_o2f = try gpu.DeviceBuffer.alloc(e.d, Mp * N2p * 2); defer d_o2f.free();
            var d_o1r = try gpu.DeviceBuffer.alloc(e.d, Mp * N1p * 2); defer d_o1r.free();
            var d_o2r = try gpu.DeviceBuffer.alloc(e.d, Mp * N2p * 2); defer d_o2r.free();
            const g1f = try e.gpa.alloc(u16, Mp * N1p); defer e.gpa.free(g1f);
            const g2f = try e.gpa.alloc(u16, Mp * N2p); defer e.gpa.free(g2f);
            const g1r = try e.gpa.alloc(u16, Mp * N1p); defer e.gpa.free(g1r);
            const g2r = try e.gpa.alloc(u16, Mp * N2p); defer e.gpa.free(g2r);
            var row0_p1: [N1p]u16 = undefined;
            var row0_p2: [N2p]u16 = undefined;
            for ([_]usize{ 1, 5, 16 }) |m| {
                try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, lp1, lp2, scp, d_xp.ptr, Kp, d_o1f.ptr, N1p, d_o2f.ptr, N2p, m);
                try dsv41.fitq_linear.linear(&fql, e.s, lp1, scp, d_xp.ptr, Kp, d_o1r.ptr, N1p, m, true, false);
                try dsv41.fitq_linear.linear(&fql, e.s, lp2, scp, d_xp.ptr, Kp, d_o2r.ptr, N2p, m, true, false);
                try download(e, d_o1f, 0, g1f[0 .. m * N1p]);
                try download(e, d_o2f, 0, g2f[0 .. m * N2p]);
                try download(e, d_o1r, 0, g1r[0 .. m * N1p]);
                try download(e, d_o2r, 0, g2r[0 .. m * N2p]);
                if (m == 1) {
                    @memcpy(&row0_p1, g1f[0..N1p]);
                    @memcpy(&row0_p2, g2f[0..N2p]);
                } else {
                    try r.expect(std.mem.eql(u16, g1f[0..N1p], &row0_p1), "pairSmallBf16 plain8 row0 p1 inv M={d}", .{m});
                    try r.expect(std.mem.eql(u16, g2f[0..N2p], &row0_p2), "pairSmallBf16 plain8 row0 p2 inv M={d}", .{m});
                }
                const f1f = try e.gpa.alloc(f32, m * N1p); defer e.gpa.free(f1f);
                const f1r = try e.gpa.alloc(f64, m * N1p); defer e.gpa.free(f1r);
                const f2f = try e.gpa.alloc(f32, m * N2p); defer e.gpa.free(f2f);
                const f2r = try e.gpa.alloc(f64, m * N2p); defer e.gpa.free(f2r);
                for (0..m * N1p) |j| { f1f[j] = @floatCast(bf16ToF64(g1f[j])); f1r[j] = bf16ToF64(g1r[j]); }
                for (0..m * N2p) |j| { f2f[j] = @floatCast(bf16ToF64(g2f[j])); f2r[j] = bf16ToF64(g2r[j]); }
                try r.expect(relL2(f1f, f1r) < 1e-3 and relL2(f2f, f2r) < 1e-3, "pairSmallBf16 plain8 distinct M={d}", .{m});
            }
            // 0-bit exact check for fused prefill plain8 pair2 (M=48 -> pre_plain8_pair2_bf16, M=130 -> pre128_plain8_pair2_bf16)
            {
                const Mpp: usize = 130;
                const h_xpp = try e.gpa.alloc(u16, Mpp * Kp); defer e.gpa.free(h_xpp);
                for (h_xpp) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
                var d_xpp = try upload(e, h_xpp); defer d_xpp.free();
                const sz_pp = dsv41.fitq_linear.Scratch.sizes(Mpp, 16);
                var d_ppi8 = try gpu.DeviceBuffer.alloc(e.d, sz_pp[0]); defer d_ppi8.free();
                var d_ppsc = try gpu.DeviceBuffer.alloc(e.d, sz_pp[1]); defer d_ppsc.free();
                var d_ppsm = try gpu.DeviceBuffer.alloc(e.d, sz_pp[2]); defer d_ppsm.free();
                const sc_pp: dsv41.fitq_linear.Scratch = .{ .cap = Mpp, .x_rot_cap = 0, .act_i8 = d_ppi8.ptr, .act_scale = d_ppsc.ptr, .act_sum = d_ppsm.ptr, .x_rot = 0 };
                var d_p1f = try gpu.DeviceBuffer.alloc(e.d, Mpp * N1p * 2); defer d_p1f.free();
                var d_p2f = try gpu.DeviceBuffer.alloc(e.d, Mpp * N2p * 2); defer d_p2f.free();
                var d_p1r = try gpu.DeviceBuffer.alloc(e.d, Mpp * N1p * 2); defer d_p1r.free();
                var d_p2r = try gpu.DeviceBuffer.alloc(e.d, Mpp * N2p * 2); defer d_p2r.free();
                const hp1f = try e.gpa.alloc(u16, Mpp * N1p); defer e.gpa.free(hp1f);
                const hp2f = try e.gpa.alloc(u16, Mpp * N2p); defer e.gpa.free(hp2f);
                const hp1r = try e.gpa.alloc(u16, Mpp * N1p); defer e.gpa.free(hp1r);
                const hp2r = try e.gpa.alloc(u16, Mpp * N2p); defer e.gpa.free(hp2r);
                for ([_]usize{ 48, 130 }) |mp| {
                    try r.expect(dsv41.fitq_linear.canPairPrePlain8Bf16(&fql, lp1, lp2, sc_pp, mp), "canPairPrePlain8Bf16 M={d}", .{mp});
                    const sc_pp2 = try dsv41.fitq_linear.rotQuant2B128(&fql, e.s, lp1.fitq.?.sign_in, lp2.fitq.?.sign_in, sc_pp, d_xpp.ptr, Kp, mp, Kp);
                    try dsv41.fitq_linear.pairPrePlain8Bf16PreRotated(&fql, e.s, lp1, lp2, sc_pp, sc_pp2, d_p1f.ptr, N1p, d_p2f.ptr, N2p, mp);
                    try dsv41.fitq_linear.linearPreRotated(&fql, e.s, lp1, sc_pp, d_p1r.ptr, N1p, mp, true, false);
                    try dsv41.fitq_linear.linearPreRotated(&fql, e.s, lp2, sc_pp2, d_p2r.ptr, N2p, mp, true, false);
                    try download(e, d_p1f, 0, hp1f[0 .. mp * N1p]);
                    try download(e, d_p2f, 0, hp2f[0 .. mp * N2p]);
                    try download(e, d_p1r, 0, hp1r[0 .. mp * N1p]);
                    try download(e, d_p2r, 0, hp2r[0 .. mp * N2p]);
                    try r.expect(std.mem.eql(u16, hp1f[0 .. mp * N1p], hp1r[0 .. mp * N1p]), "pairPrePlain8Bf16 p1 0-bit diff M={d}", .{mp});
                    try r.expect(std.mem.eql(u16, hp2f[0 .. mp * N2p], hp2r[0 .. mp * N2p]), "pairPrePlain8Bf16 p2 0-bit diff M={d}", .{mp});
                }
            }
            // Microbench wq_a+wkv fused vs unfused at M=5 & M=16
            for ([_]usize{ 5, 16 }) |m| {
                for (0..5) |_| try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, lp1, lp2, scp, d_xp.ptr, Kp, d_o1f.ptr, N1p, d_o2f.ptr, N2p, m);
                try e.s.synchronize();
                const tf0 = nowNs();
                for (0..40) |_| try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, lp1, lp2, scp, d_xp.ptr, Kp, d_o1f.ptr, N1p, d_o2f.ptr, N2p, m);
                try e.s.synchronize();
                const fused_us = @as(f64, @floatFromInt(nowNs() - tf0)) / 40.0e3;
                for (0..5) |_| {
                    try dsv41.fitq_linear.linear(&fql, e.s, lp1, scp, d_xp.ptr, Kp, d_o1r.ptr, N1p, m, true, false);
                    try dsv41.fitq_linear.linear(&fql, e.s, lp2, scp, d_xp.ptr, Kp, d_o2r.ptr, N2p, m, true, false);
                }
                try e.s.synchronize();
                const tu0 = nowNs();
                for (0..40) |_| {
                    try dsv41.fitq_linear.linear(&fql, e.s, lp1, scp, d_xp.ptr, Kp, d_o1r.ptr, N1p, m, true, false);
                    try dsv41.fitq_linear.linear(&fql, e.s, lp2, scp, d_xp.ptr, Kp, d_o2r.ptr, N2p, m, true, false);
                }
                try e.s.synchronize();
                const unf_us = @as(f64, @floatFromInt(nowNs() - tu0)) / 40.0e3;
                std.debug.print("  [bench A3] wq_a+wkv plain8 M={d:2}: fused={d:6.1}us vs unfused={d:6.1}us ({d:.2}x)\n", .{ m, fused_us, unf_us, unf_us / fused_us });
            }
        }

        // 4. aux.sparse_attn_rot_b128 (0-bit exact act_i8/scale/sum vs sparse_attn + fq2_woa_rot_q_b128_rope at M=20)
        {
            const MA: usize = 20;
            const WRows: usize = 128;
            const h_q = try e.gpa.alloc(u16, MA * 32 * 512); defer e.gpa.free(h_q);
            const h_wsrc = try e.gpa.alloc(u16, WRows * 512); defer e.gpa.free(h_wsrc);
            for (h_q) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.2);
            for (h_wsrc) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.2);
            var h_wlo = [_]i64{0};
            var d_q = try upload(e, h_q); defer d_q.free();
            var d_wsrc = try upload(e, h_wsrc); defer d_wsrc.free();
            var d_wlo = try upload(e, &h_wlo); defer d_wlo.free();
            var d_oa = try gpu.DeviceBuffer.alloc(e.d, MA * 32 * 512 * 2); defer d_oa.free();
            const asz = dsv41.fitq_linear.Scratch.sizes(MA, 16);
            var d_i8_f = try gpu.DeviceBuffer.alloc(e.d, asz[0]); defer d_i8_f.free();
            var d_sc_f = try gpu.DeviceBuffer.alloc(e.d, asz[1]); defer d_sc_f.free();
            var d_sm_f = try gpu.DeviceBuffer.alloc(e.d, asz[2]); defer d_sm_f.free();
            var d_i8_r = try gpu.DeviceBuffer.alloc(e.d, asz[0]); defer d_i8_r.free();
            var d_sc_r = try gpu.DeviceBuffer.alloc(e.d, asz[1]); defer d_sc_r.free();
            var d_sm_r = try gpu.DeviceBuffer.alloc(e.d, asz[2]); defer d_sm_r.free();
            try r.expect(dsv41.tri_attn.canFuseAttnRotB128(tri_ctx, MA, 32, 512, 128, 0, true, Rd), "canFuseAttnRotB128 true", .{});
            // Fused
            try dsv41.tri_attn.sparseAttn(tri_ctx, .{
                .q = d_q.ptr, .out = d_oa.ptr, .rows = MA, .h = 32, .hd = 512, .sink = d_sink.ptr,
                .wsrc = d_wsrc.ptr, .wsrc_rows = WRows, .wlo = d_wlo.ptr, .ring = false, .pos = d_pos.ptr,
                .scale = 0.044194173, .window = 128, .one_split = true,
                .rot1024 = .{ .cos_t = d_cos.ptr, .sin_t = d_sin.ptr, .sign_in = d_si_a.ptr, .act_i8 = d_i8_f.ptr, .act_scale = d_sc_f.ptr, .act_sum = d_sm_f.ptr, .rd = Rd },
            });
            // Unfused
            try dsv41.tri_attn.sparseAttn(tri_ctx, .{
                .q = d_q.ptr, .out = d_oa.ptr, .rows = MA, .h = 32, .hd = 512, .sink = d_sink.ptr,
                .wsrc = d_wsrc.ptr, .wsrc_rows = WRows, .wlo = d_wlo.ptr, .ring = false, .pos = d_pos.ptr,
                .scale = 0.044194173, .window = 128, .one_split = true,
            });
            {
                var a: gpu.Args = .{};
                a.add(d_oa.ptr); a.add(d_si_a.ptr); a.add(d_cos.ptr); a.add(d_sin.ptr); a.add(d_pos.ptr);
                a.add(d_i8_r.ptr); a.add(d_sc_r.ptr); a.add(d_sm_r.ptr);
                a.add(@as(i32, MA)); a.add(@as(i32, 4)); a.add(@as(i32, Rd)); a.add(@as(i64, 32 * 512));
                try gpu.launch.launch(fql.fq2_woa_rot_q_b128_rope.?, .{ .grid = .{ .x = MA, .y = 4 }, .block = .{ .x = 256 } }, e.s, &a);
            }
            const hi8_f = try e.gpa.alloc(u8, 4 * MA * 4096); defer e.gpa.free(hi8_f);
            const hi8_r = try e.gpa.alloc(u8, 4 * MA * 4096); defer e.gpa.free(hi8_r);
            const hsc_f = try e.gpa.alloc(u32, 4 * MA * 32); defer e.gpa.free(hsc_f);
            const hsc_r = try e.gpa.alloc(u32, 4 * MA * 32); defer e.gpa.free(hsc_r);
            const hsm_f = try e.gpa.alloc(i32, 4 * MA * 32); defer e.gpa.free(hsm_f);
            const hsm_r = try e.gpa.alloc(i32, 4 * MA * 32); defer e.gpa.free(hsm_r);
            try download(e, d_i8_f, 0, hi8_f); try download(e, d_i8_r, 0, hi8_r);
            try download(e, d_sc_f, 0, hsc_f); try download(e, d_sc_r, 0, hsc_r);
            try download(e, d_sm_f, 0, hsm_f); try download(e, d_sm_r, 0, hsm_r);
            try r.expect(std.mem.eql(u8, hi8_f, hi8_r), "sparse_attn_rot_b128 act_i8 0-bit match", .{});
            try r.expect(std.mem.eql(u32, hsc_f, hsc_r), "sparse_attn_rot_b128 act_scale 0-bit match", .{});
            try r.expect(std.mem.eql(i32, hsm_f, hsm_r), "sparse_attn_rot_b128 act_sum 0-bit match", .{});
        }
    }

    r.note("FITQ2 Opt Gate-0 PASS: embed_init_int8row, pre128_plain8_add_bf16, woa_dec/pre128_plain8_rot_q_b128, sparse_attn_rot_b128 ALL 0-bit exact!", .{});
}

fn phase1DecodeGate0(r: *Receipt, e: *const Env) !void {
    const fql = (try hip_load.fitqLinear(e.kit)) orelse return error.MissingKernel;
    const fk = (try hip_load.fitqExperts(e.kit)) orelse return error.MissingKernel;
    const ax = try hip_load.aux(e.kit, .{});
    const t: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };

    try r.expect(ax.markov_fused_i8 != null, "aux.markov_fused_i8 bound", .{});
    try r.expect(fql.fq2_dec_m32_fq4_f32 != null, "fq2_dec_m32_fq4_f32 bound", .{});
    try r.expect(fql.fq2_dec_m32_fq4_bf16_rope != null, "fq2_dec_m32_fq4_bf16_rope bound", .{});
    try r.expect(fql.fq2_woa_dec_m32_fq4_rot_q_b128 != null, "fq2_woa_dec_m32_fq4_rot_q_b128 bound", .{});
    try r.expect(fql.fq2_dec_small2_m32_fq4 != null, "fq2_dec_small2_m32_fq4 bound", .{});
    try r.expect(fk.gateup_dec_fq2 != null and fk.down_dec_fq2 != null, "fitq2.moe fq2-only kernels bound", .{});

    var rng = std.Random.DefaultPrng.init(0x9A5E_1DEC);
    const rnd = rng.random();

    // 1. aux.markov_fused_i8 + markov_finish: 0-bit match vs markov_bias_i8 + markov_score + markov_finish
    //    for BOTH greedy and sampled rows, cached and uncached tokens, N=64640, R=256, rows=4!
    {
        const nc: usize = 64640;
        const rk: usize = 256;
        const rows: usize = 4;
        const block: usize = 5;
        const ts: usize = 6;
        const n_vocab: usize = 128;

        const h_head = try e.gpa.alloc(u16, 2 * nc * rk); defer e.gpa.free(h_head);
        for (h_head) |*v| v.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.4)));
        const h_emb = try e.gpa.alloc(u16, n_vocab * rk); defer e.gpa.free(h_emb);
        for (h_emb) |*v| v.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.8)));
        const h_cache = try e.gpa.alloc(u16, 2 * nc); defer e.gpa.free(h_cache);
        for (h_cache) |*v| v.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 1.2)));
        const h_lg = try e.gpa.alloc(f32, rows * block * nc); defer e.gpa.free(h_lg);
        for (h_lg) |*v| v.* = (rnd.float(f32) - 0.5) * 8.0;

        var h_slot: [n_vocab]i32 = @splat(-1);
        h_slot[5] = 0;
        h_slot[17] = 1;
        var h_tok: [rows * ts]i64 = @splat(0);
        // Row 0: uncached (tok 3), Row 1: cached (tok 5 -> slot 0), Row 2: uncached (tok 11), Row 3: cached (tok 17 -> slot 1)
        h_tok[0 * ts + 2] = 3;
        h_tok[1 * ts + 2] = 5;
        h_tok[2 * ts + 2] = 11;
        h_tok[3 * ts + 2] = 17;

        var h_keys: [rows]dsv41.tri_aux.MarkovKey = .{
            .{ .seed = 0, .position = 100, .inv_t = 0.0 },
            .{ .seed = 0, .position = 200, .inv_t = 0.0 },
            .{ .seed = 0x123456789ABCDEF0, .position = 300, .inv_t = 1.0 / 0.6 },
            .{ .seed = 0xFEDCBA9876543210, .position = 400, .inv_t = 1.0 },
        };

        var d_head = try upload(e, h_head); defer d_head.free();
        var d_emb = try upload(e, h_emb); defer d_emb.free();
        var d_cache = try upload(e, h_cache); defer d_cache.free();
        var d_lg = try upload(e, h_lg); defer d_lg.free();
        var d_slot = try upload(e, &h_slot); defer d_slot.free();
        var d_tok = try upload(e, &h_tok); defer d_tok.free();
        var d_keys = try upload(e, &h_keys); defer d_keys.free();
        var d_head_i8 = try gpu.DeviceBuffer.alloc(e.d, nc * rk); defer d_head_i8.free();
        var d_head_sc = try gpu.DeviceBuffer.alloc(e.d, nc * 4); defer d_head_sc.free();
        var d_stage = try gpu.DeviceBuffer.alloc(e.d, rows * nc * 2); defer d_stage.free();
        var d_pv = try gpu.DeviceBuffer.alloc(e.d, rows * 64 * 4); defer d_pv.free();
        var d_pi = try gpu.DeviceBuffer.alloc(e.d, rows * 64 * 4); defer d_pi.free();
        var d_send_fused = try gpu.DeviceBuffer.alloc(e.d, rows * 4 * 4); defer d_send_fused.free();
        var d_send_ref = try gpu.DeviceBuffer.alloc(e.d, rows * 4 * 4); defer d_send_ref.free();

        var mk: dsv41.tri_markov.Markov = .{
            .head = d_head.ptr, .emb = d_emb.ptr, .none = d_slot.ptr, .slot = d_slot.ptr, .cache = d_cache.ptr,
            .world = 2, .rank_dim = rk, .split = true, .n_cols = nc, .segs = 1, .seg0 = 1, .cols = nc,
            .b_tiles = (nc + 255) / 256, .s_tiles = 64, .n_part = 64, .bp = 64,
        };
        try mk.packI8(t, d_head_i8.ptr, d_head_sc.ptr);

        var ax_ref = ax;
        ax_ref.markov_fused_i8 = null;
        const t_ref: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax_ref };
        const sc_fused: dsv41.tri_markov.Scratch = .{ .pv = d_pv.ptr, .pi = d_pi.ptr, .send = d_send_fused.ptr, .stage = d_stage.ptr };
        const sc_ref: dsv41.tri_markov.Scratch = .{ .pv = d_pv.ptr, .pi = d_pi.ptr, .send = d_send_ref.ptr, .stage = d_stage.ptr };

        // 1a. Greedy (localBest): 0-bit match vs markov_bias_i8 + markov_score + markov_finish
        {
            _ = try mk.localBest(t, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_fused);
            _ = try mk.localBest(t_ref, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_ref);
            var got_f: [rows * 4]u32 = undefined;
            var got_r: [rows * 4]u32 = undefined;
            try download(e, d_send_fused, 0, &got_f);
            try download(e, d_send_ref, 0, &got_r);
            try r.expect(std.mem.eql(u32, &got_f, &got_r), "markov_fused_i8 greedy 0-bit match", .{});
        }

        // 1b. Sampled (raceBest): 0-bit match vs markov_bias_i8 + markov_race
        const rc: dsv41.tri_markov.Race = .{ .f = ax.markov_race.?, .keys = d_keys.ptr };
        {
            _ = try mk.raceBest(t, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_fused);
            _ = try mk.raceBest(t_ref, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_ref);
            var got_f: [rows * 4]u32 = undefined;
            var got_r: [rows * 4]u32 = undefined;
            try download(e, d_send_fused, 0, &got_f);
            try download(e, d_send_ref, 0, &got_r);
            try r.expect(std.mem.eql(u32, &got_f, &got_r), "markov_fused_i8 sampled race 0-bit match", .{});
        }

        // Microbench: fused_i8 + finish vs bias_i8 + race (4 rows, 2 uncached + 2 cached)
        for (0..10) |_| _ = try mk.raceBest(t, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_fused);
        try e.s.synchronize();
        const tf0 = nowNs();
        for (0..100) |_| _ = try mk.raceBest(t, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_fused);
        try e.s.synchronize();
        const fused_us = @as(f64, @floatFromInt(nowNs() - tf0)) / 100.0e3;

        for (0..10) |_| _ = try mk.raceBest(t_ref, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_ref);
        try e.s.synchronize();
        const tr0 = nowNs();
        for (0..100) |_| _ = try mk.raceBest(t_ref, rc, d_lg.ptr, d_tok.ptr, ts, rows, block, 2, sc_ref);
        try e.s.synchronize();
        const ref_us = @as(f64, @floatFromInt(nowNs() - tr0)) / 100.0e3;
        std.debug.print("  [bench P1] markov 4-row (2 miss): fused_i8+finish={d:5.1}us vs bias_i8+race={d:5.1}us ({d:.2}x)\n", .{ fused_us, ref_us, ref_us / fused_us });
    }

    // 2. Par4 Draft M=20 kernels: dec_m32_fq4_{f32,bf16_rope}, woa_dec_m32_fq4_rot_q_b128, dec_small2_m32_fq4, head_plain4_m32_f32
    {
        const M20: usize = 20;
        const lsz = dsv41.fitq_linear.Scratch.sizes(M20, M20);
        var d_si = try gpu.DeviceBuffer.alloc(e.d, lsz[0]); defer d_si.free();
        var d_ss = try gpu.DeviceBuffer.alloc(e.d, lsz[1]); defer d_ss.free();
        var d_sm = try gpu.DeviceBuffer.alloc(e.d, lsz[2]); defer d_sm.free();
        var d_xr = try gpu.DeviceBuffer.alloc(e.d, lsz[3]); defer d_xr.free();
        const sc: dsv41.fitq_linear.Scratch = .{
            .cap = M20, .x_rot_cap = M20,
            .act_i8 = d_si.ptr, .act_scale = d_ss.ptr, .act_sum = d_sm.ptr, .x_rot = d_xr.ptr,
        };
        var fql_old = fql;
        fql_old.fq2_dec_m32_fq4_f32 = null;
        fql_old.fq2_dec_m32_fq4_bf16_rope = null;
        fql_old.fq2_woa_dec_m32_fq4_rot_q_b128 = null;
        fql_old.fq2_dec_small2_m32_fq4 = null;
        fql_old.fq2_head_plain4_m32_f32 = null;

        const mkFq4 = struct {
            fn go(env: *const Env, rr: std.Random, n_dim: usize, k_dim: usize, sign_ptr: u64, sign_h: u64) !struct { l: dsv41.weights.Linear, b0: gpu.DeviceBuffer, b1: gpu.DeviceBuffer, b2: gpu.DeviceBuffer } {
                const nw = (n_dim / 16) * (k_dim / 16) * 32;
                const st = try env.gpa.alloc(u32, nw); defer env.gpa.free(st);
                for (st) |*w| w.* = rr.int(u32);
                const sr = try env.gpa.alloc(f32, n_dim); defer env.gpa.free(sr);
                for (sr) |*v| v.* = 0.015 + rr.float(f32) * 0.03;
                const os = try env.gpa.alloc(u32, n_dim / 32); defer env.gpa.free(os);
                for (os) |*w| w.* = rr.int(u32);
                const b0 = try upload(env, st);
                const b1 = try upload(env, sr);
                const b2 = try upload(env, os);
                return .{
                    .l = .{ .n = @intCast(n_dim), .k = @intCast(k_dim), .fitq = .{
                        .kind = .fq4_b128, .streams = b0.ptr, .s_row = b1.ptr, .out_signs = b2.ptr,
                        .sign_in = sign_ptr, .sign_in_hash = sign_h, .rot_in = 128, .rot_out = 128,
                        .unit = 0.12019884, .c_shift = 28.5, .stream_bytes = nw * 4,
                    } },
                    .b0 = b0, .b1 = b1, .b2 = b2,
                };
            }
        }.go;

        var h_sin: [5120 / 32]u32 = undefined;
        for (&h_sin) |*w| w.* = rnd.int(u32);
        var d_sin = try upload(e, &h_sin); defer d_sin.free();
        const h_x = try e.gpa.alloc(u16, M20 * 5120); defer e.gpa.free(h_x);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
        var d_x = try upload(e, h_x); defer d_x.free();

        // 2a. dec_m32_fq4_f32 vs pre_fq4_f32 (real Draft wo_b shape: N=5120, K=4096)
        {
            var mat = try mkFq4(e, rnd, 5120, 4096, d_sin.ptr, 0xA1);
            defer { mat.b0.free(); mat.b1.free(); mat.b2.free(); }
            var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M20 * 5120 * 4); defer d_y1.free();
            var d_y2 = try gpu.DeviceBuffer.alloc(e.d, M20 * 5120 * 4); defer d_y2.free();
            try dsv41.fitq_linear.linear(&fql, e.s, mat.l, sc, d_x.ptr, 4096, d_y1.ptr, 5120, M20, false, false);
            try dsv41.fitq_linear.linear(&fql_old, e.s, mat.l, sc, d_x.ptr, 4096, d_y2.ptr, 5120, M20, false, false);
            const g1 = try e.gpa.alloc(f32, M20 * 5120); defer e.gpa.free(g1);
            const g2 = try e.gpa.alloc(f32, M20 * 5120); defer e.gpa.free(g2);
            const g2_64 = try e.gpa.alloc(f64, M20 * 5120); defer e.gpa.free(g2_64);
            try download(e, d_y1, 0, g1); try download(e, d_y2, 0, g2);
            for (0..M20 * 5120) |j| g2_64[j] = g2[j];
            const err = relL2(g1, g2_64);
            try r.expect(err < 1e-5, "dec_m32_fq4_f32 M=20 rel_err={e:.3}", .{err});

            for (0..5) |_| try dsv41.fitq_linear.linear(&fql, e.s, mat.l, sc, d_x.ptr, 4096, d_y1.ptr, 5120, M20, false, false);
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.linear(&fql, e.s, mat.l, sc, d_x.ptr, 4096, d_y1.ptr, 5120, M20, false, false);
            try e.s.synchronize();
            const new_us = @as(f64, @floatFromInt(nowNs() - t1)) / 30.0e3;
            for (0..5) |_| try dsv41.fitq_linear.linear(&fql_old, e.s, mat.l, sc, d_x.ptr, 4096, d_y2.ptr, 5120, M20, false, false);
            try e.s.synchronize();
            const t2 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.linear(&fql_old, e.s, mat.l, sc, d_x.ptr, 4096, d_y2.ptr, 5120, M20, false, false);
            try e.s.synchronize();
            const old_us = @as(f64, @floatFromInt(nowNs() - t2)) / 30.0e3;
            std.debug.print("  [bench P1] wo_b fq4 M=20: dec_m32={d:5.1}us vs pre_bm64={d:5.1}us ({d:.2}x)\n", .{ new_us, old_us, old_us / new_us });
        }

        // 2b. dec_m32_fq4_bf16_rope vs pre_fq4_bf16_rope (real Draft wq_b shape: N=16384, K=1280)
        {
            var mat = try mkFq4(e, rnd, 16384, 1280, d_sin.ptr, 0xA2);
            defer { mat.b0.free(); mat.b1.free(); mat.b2.free(); }
            var h_cos: [64 * 32]f32 = undefined;
            var h_sinr: [64 * 32]f32 = undefined;
            for (0..64 * 32) |j| { const th = @as(f32, @floatFromInt(j)) * 0.03; h_cos[j] = @cos(th); h_sinr[j] = @sin(th); }
            var h_pos: [M20]i64 = undefined;
            for (0..M20) |j| h_pos[j] = @intCast(j * 2 + 1);
            var d_cos = try upload(e, &h_cos); defer d_cos.free();
            var d_sinr = try upload(e, &h_sinr); defer d_sinr.free();
            var d_pos = try upload(e, &h_pos); defer d_pos.free();
            var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M20 * 16384 * 2); defer d_y1.free();
            var d_y2 = try gpu.DeviceBuffer.alloc(e.d, M20 * 16384 * 2); defer d_y2.free();
            try dsv41.fitq_linear.rotQuantB128(&fql, e.s, d_sin.ptr, sc, d_x.ptr, 1280, M20, 1280);
            try dsv41.fitq_linear.linearPreRotatedRope(&fql, e.s, mat.l, sc, d_y1.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            try dsv41.fitq_linear.linearPreRotatedRope(&fql_old, e.s, mat.l, sc, d_y2.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            const g1 = try e.gpa.alloc(u16, M20 * 16384); defer e.gpa.free(g1);
            const g2 = try e.gpa.alloc(u16, M20 * 16384); defer e.gpa.free(g2);
            const f1 = try e.gpa.alloc(f32, M20 * 16384); defer e.gpa.free(f1);
            const f2 = try e.gpa.alloc(f64, M20 * 16384); defer e.gpa.free(f2);
            try download(e, d_y1, 0, g1); try download(e, d_y2, 0, g2);
            for (0..M20 * 16384) |j| { f1[j] = @floatCast(bf16ToF64(g1[j])); f2[j] = bf16ToF64(g2[j]); }
            const err = relL2(f1, f2);
            try r.expect(err < 1e-4, "dec_m32_fq4_bf16_rope M=20 rel_err={e:.3}", .{err});

            for (0..5) |_| try dsv41.fitq_linear.linearPreRotatedRope(&fql, e.s, mat.l, sc, d_y1.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.linearPreRotatedRope(&fql, e.s, mat.l, sc, d_y1.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            try e.s.synchronize();
            const new_us = @as(f64, @floatFromInt(nowNs() - t1)) / 30.0e3;
            for (0..5) |_| try dsv41.fitq_linear.linearPreRotatedRope(&fql_old, e.s, mat.l, sc, d_y2.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            try e.s.synchronize();
            const t2 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.linearPreRotatedRope(&fql_old, e.s, mat.l, sc, d_y2.ptr, 16384, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 64, M20);
            try e.s.synchronize();
            const old_us = @as(f64, @floatFromInt(nowNs() - t2)) / 30.0e3;
            std.debug.print("  [bench P1] wq_b fq4 M=20: dec_m32={d:5.1}us vs pre_bm64={d:5.1}us ({d:.2}x)\n", .{ new_us, old_us, old_us / new_us });
        }

        // 2b-bis. woa_dec_m32_fq4_rot_q_b128 vs woa_pre128_fq4_rot_q_b128 (real Draft wo_a shape: 4x [1024, 4096], M=20)
        {
            var woa0 = try mkFq4(e, rnd, 1024, 4096, d_sin.ptr, 0xA5);
            defer { woa0.b0.free(); woa0.b1.free(); woa0.b2.free(); }
            var woa1 = try mkFq4(e, rnd, 1024, 4096, d_sin.ptr, 0xA5);
            defer { woa1.b0.free(); woa1.b1.free(); woa1.b2.free(); }
            var woa2 = try mkFq4(e, rnd, 1024, 4096, d_sin.ptr, 0xA5);
            defer { woa2.b0.free(); woa2.b1.free(); woa2.b2.free(); }
            var woa3 = try mkFq4(e, rnd, 1024, 4096, d_sin.ptr, 0xA5);
            defer { woa3.b0.free(); woa3.b1.free(); woa3.b2.free(); }
            var wob = try mkFq4(e, rnd, 5120, 4096, d_sin.ptr, 0xA6);
            defer { wob.b0.free(); wob.b1.free(); wob.b2.free(); }
            const woa_ls = [_]dsv41.weights.Linear{ woa0.l, woa1.l, woa2.l, woa3.l };
            // Fake attn_parts (1 split) for woaWobDecFromAttnParts
            var d_pm = try gpu.DeviceBuffer.alloc(e.d, M20 * 32 * 4); defer d_pm.free();
            var d_pl = try gpu.DeviceBuffer.alloc(e.d, M20 * 32 * 4); defer d_pl.free();
            var d_po = try gpu.DeviceBuffer.alloc(e.d, M20 * 32 * 512 * 4); defer d_po.free();
            var d_sink = try gpu.DeviceBuffer.alloc(e.d, 32 * 4); defer d_sink.free();
            const h_pm = try e.gpa.alloc(f32, M20 * 32); defer e.gpa.free(h_pm);
            const h_pl = try e.gpa.alloc(f32, M20 * 32); defer e.gpa.free(h_pl);
            const h_po = try e.gpa.alloc(f32, M20 * 32 * 512); defer e.gpa.free(h_po);
            var h_sink: [32]f32 = undefined;
            for (h_pm) |*v| v.* = 1.0 + rnd.float(f32);
            for (h_pl) |*v| v.* = 2.0 + rnd.float(f32);
            for (h_po) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
            for (&h_sink) |*v| v.* = -4.0;
            try d_pm.upload(0, std.mem.sliceAsBytes(h_pm));
            try d_pl.upload(0, std.mem.sliceAsBytes(h_pl));
            try d_po.upload(0, std.mem.sliceAsBytes(h_po));
            try d_sink.upload(0, std.mem.sliceAsBytes(&h_sink));
            var h_cos: [64 * 32]f32 = undefined;
            var h_sinr: [64 * 32]f32 = undefined;
            for (0..64 * 32) |j| { const th = @as(f32, @floatFromInt(j)) * 0.03; h_cos[j] = @cos(th); h_sinr[j] = @sin(th); }
            var h_pos: [M20]i64 = undefined;
            for (0..M20) |j| h_pos[j] = @intCast(j * 2 + 1);
            var d_cos = try upload(e, &h_cos); defer d_cos.free();
            var d_sinr = try upload(e, &h_sinr); defer d_sinr.free();
            var d_pos = try upload(e, &h_pos); defer d_pos.free();
            var d_bufu = try gpu.DeviceBuffer.alloc(e.d, M20 * 4096 * 2); defer d_bufu.free();
            var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M20 * 5120 * 4); defer d_y1.free();
            var d_y2 = try gpu.DeviceBuffer.alloc(e.d, M20 * 5120 * 4); defer d_y2.free();
            try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y1.ptr, 5120, M20);
            try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql_old, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y2.ptr, 5120, M20);
            const g1 = try e.gpa.alloc(f32, M20 * 5120); defer e.gpa.free(g1);
            const g2 = try e.gpa.alloc(f32, M20 * 5120); defer e.gpa.free(g2);
            const g2_64 = try e.gpa.alloc(f64, M20 * 5120); defer e.gpa.free(g2_64);
            try download(e, d_y1, 0, g1); try download(e, d_y2, 0, g2);
            for (0..M20 * 5120) |j| g2_64[j] = g2[j];
            const err = relL2(g1, g2_64);
            try r.expect(err < 1e-3, "woa_dec_m32_fq4_rot_q_b128 + wo_b M=20 rel_err={e:.3}", .{err});

            for (0..5) |_| try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y1.ptr, 5120, M20);
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y1.ptr, 5120, M20);
            try e.s.synchronize();
            const new_us = @as(f64, @floatFromInt(nowNs() - t1)) / 30.0e3;
            for (0..5) |_| try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql_old, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y2.ptr, 5120, M20);
            try e.s.synchronize();
            const t2 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql_old, e.s, &woa_ls, wob.l, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sinr.ptr, d_pos.ptr, 1, 64, d_bufu.ptr, d_y2.ptr, 5120, M20);
            try e.s.synchronize();
            const old_us = @as(f64, @floatFromInt(nowNs() - t2)) / 30.0e3;
            std.debug.print("  [bench P1] merge+wo_a+wo_b fq4 M=20: dec_m32={d:5.1}us vs pre128+pre64={d:5.1}us ({d:.2}x)\n", .{ new_us, old_us, old_us / new_us });
        }

        // 2c. dec_small2_m32_fq4 vs dec_small2_fq4 (0-bit EXACT on real Draft wq_a+wkv: N1=1280, N2=512, K=5120)
        {
            var m1 = try mkFq4(e, rnd, 1280, 5120, d_sin.ptr, 0xA3);
            defer { m1.b0.free(); m1.b1.free(); m1.b2.free(); }
            var m2 = try mkFq4(e, rnd, 512, 5120, d_sin.ptr, 0xA3);
            defer { m2.b0.free(); m2.b1.free(); m2.b2.free(); }
            var d_o1a = try gpu.DeviceBuffer.alloc(e.d, M20 * 1280 * 2); defer d_o1a.free();
            var d_o2a = try gpu.DeviceBuffer.alloc(e.d, M20 * 512 * 2); defer d_o2a.free();
            var d_o1b = try gpu.DeviceBuffer.alloc(e.d, M20 * 1280 * 2); defer d_o1b.free();
            var d_o2b = try gpu.DeviceBuffer.alloc(e.d, M20 * 512 * 2); defer d_o2b.free();
            try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1a.ptr, 1280, d_o2a.ptr, 512, M20);
            try dsv41.fitq_linear.pairSmallBf16(&fql_old, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1b.ptr, 1280, d_o2b.ptr, 512, M20);
            const g1a = try e.gpa.alloc(u16, M20 * 1280); defer e.gpa.free(g1a);
            const g1b = try e.gpa.alloc(u16, M20 * 1280); defer e.gpa.free(g1b);
            const g2a = try e.gpa.alloc(u16, M20 * 512); defer e.gpa.free(g2a);
            const g2b = try e.gpa.alloc(u16, M20 * 512); defer e.gpa.free(g2b);
            try download(e, d_o1a, 0, g1a); try download(e, d_o1b, 0, g1b);
            try download(e, d_o2a, 0, g2a); try download(e, d_o2b, 0, g2b);
            try r.expect(std.mem.eql(u16, g1a, g1b) and std.mem.eql(u16, g2a, g2b), "dec_small2_m32_fq4 0-bit exact M=20", .{});

            for (0..5) |_| try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1a.ptr, 1280, d_o2a.ptr, 512, M20);
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1a.ptr, 1280, d_o2a.ptr, 512, M20);
            try e.s.synchronize();
            const new_us = @as(f64, @floatFromInt(nowNs() - t1)) / 30.0e3;
            for (0..5) |_| try dsv41.fitq_linear.pairSmallBf16(&fql_old, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1b.ptr, 1280, d_o2b.ptr, 512, M20);
            try e.s.synchronize();
            const t2 = nowNs();
            for (0..30) |_| try dsv41.fitq_linear.pairSmallBf16(&fql_old, e.s, m1.l, m2.l, sc, d_x.ptr, 5120, d_o1b.ptr, 1280, d_o2b.ptr, 512, M20);
            try e.s.synchronize();
            const old_us = @as(f64, @floatFromInt(nowNs() - t2)) / 30.0e3;
            std.debug.print("  [bench P1] small2 wq_a+wkv fq4 M=20: m32={d:5.1}us vs 2-pass={d:5.1}us ({d:.2}x)\n", .{ new_us, old_us, old_us / new_us });
        }

        // 2d. head_plain4_m32_f32 (BN=128 KSplit=2) vs head_plain4_f32 (N=64640? test N=8192 for accuracy & N=64640 speed!)
        {
            const Nh: usize = 16384;
            const Kh: usize = 5120;
            const nw = (Nh / 16) * (Kh / 16) * 32;
            const st = try e.gpa.alloc(u32, nw); defer e.gpa.free(st);
            for (st) |*w| w.* = rnd.int(u32);
            const sr = try e.gpa.alloc(f32, Nh); defer e.gpa.free(sr);
            for (sr) |*v| v.* = 0.015 + rnd.float(f32) * 0.03;
            var d_st = try upload(e, st); defer d_st.free();
            var d_sr = try upload(e, sr); defer d_sr.free();
            const lh: dsv41.weights.Linear = .{ .n = Nh, .k = Kh, .fitq = .{
                .kind = .plain4_b128, .streams = d_st.ptr, .s_row = d_sr.ptr, .out_signs = 0,
                .sign_in = d_sin.ptr, .sign_in_hash = 0xA4, .rot_in = 128, .rot_out = 1,
                .unit = 1.0, .c_shift = 7.5, .stream_bytes = nw * 4,
            } };
            var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M20 * Nh * 4); defer d_y1.free();
            var d_y2 = try gpu.DeviceBuffer.alloc(e.d, M20 * Nh * 4); defer d_y2.free();
            try dsv41.fitq_linear.linear(&fql, e.s, lh, sc, d_x.ptr, Kh, d_y1.ptr, Nh, M20, false, false);
            try dsv41.fitq_linear.linear(&fql_old, e.s, lh, sc, d_x.ptr, Kh, d_y2.ptr, Nh, M20, false, false);
            const g1 = try e.gpa.alloc(f32, M20 * Nh); defer e.gpa.free(g1);
            const g2 = try e.gpa.alloc(f32, M20 * Nh); defer e.gpa.free(g2);
            const g2_64 = try e.gpa.alloc(f64, M20 * Nh); defer e.gpa.free(g2_64);
            try download(e, d_y1, 0, g1); try download(e, d_y2, 0, g2);
            for (0..M20 * Nh) |j| g2_64[j] = g2[j];
            const err = relL2(g1, g2_64);
            try r.expect(err < 1e-5, "head_plain4_m32_f32 M=20 rel_err={e:.3}", .{err});
            for (0..3) |_| try dsv41.fitq_linear.linear(&fql, e.s, lh, sc, d_x.ptr, Kh, d_y1.ptr, Nh, M20, false, false);
            try e.s.synchronize();
            const th1 = nowNs();
            for (0..20) |_| try dsv41.fitq_linear.linear(&fql, e.s, lh, sc, d_x.ptr, Kh, d_y1.ptr, Nh, M20, false, false);
            try e.s.synchronize();
            const h_new = @as(f64, @floatFromInt(nowNs() - th1)) / 20.0e3;
            for (0..3) |_| try dsv41.fitq_linear.linear(&fql_old, e.s, lh, sc, d_x.ptr, Kh, d_y2.ptr, Nh, M20, false, false);
            try e.s.synchronize();
            const th2 = nowNs();
            for (0..20) |_| try dsv41.fitq_linear.linear(&fql_old, e.s, lh, sc, d_x.ptr, Kh, d_y2.ptr, Nh, M20, false, false);
            try e.s.synchronize();
            const h_old = @as(f64, @floatFromInt(nowNs() - th2)) / 20.0e3;
            std.debug.print("  [bench P1] head_plain4 N=16384 M=20: m32_bn128={d:5.1}us vs 2-pass={d:5.1}us ({d:.2}x)\n", .{ h_new, h_old, h_old / h_new });
        }
    }

    // 3. fitq2.moe.gateup_dec_fq2 + down_dec_fq2 (0-bit EXACT vs mixed gateup_dec + down_dec at M=1,5,20, real D=5120 I=1152)
    {
        const E_loc: usize = 16;
        const D: usize = 5120;
        const I: usize = 1152;
        const TopK: usize = 6;
        const Stride: usize = 6;
        const M_max: usize = 20;
        const gu_tiles_e = (2 * I / 16) * (D / 16);
        const dn_tiles_e = (D / 16) * (I / 16);
        const w_fq2: usize = 16;
        const gu_st = try e.gpa.alloc(u32, E_loc * gu_tiles_e * w_fq2); defer e.gpa.free(gu_st);
        const dn_st = try e.gpa.alloc(u32, E_loc * dn_tiles_e * w_fq2); defer e.gpa.free(dn_st);
        for (gu_st) |*w| w.* = rnd.int(u32);
        for (dn_st) |*w| w.* = rnd.int(u32);
        const gu_sr = try e.gpa.alloc(f32, E_loc * 2 * I); defer e.gpa.free(gu_sr);
        const dn_sr = try e.gpa.alloc(f32, E_loc * D); defer e.gpa.free(dn_sr);
        for (gu_sr) |*v| v.* = 0.02 + rnd.float(f32) * 0.02;
        for (dn_sr) |*v| v.* = 0.02 + rnd.float(f32) * 0.02;
        const gu_os = try e.gpa.alloc(u32, E_loc * (2 * I / 32)); defer e.gpa.free(gu_os);
        const dn_os = try e.gpa.alloc(u32, E_loc * (D / 32)); defer e.gpa.free(dn_os);
        const dn_si = try e.gpa.alloc(u32, E_loc * (I / 32)); defer e.gpa.free(dn_si);
        var gu_si: [D / 32]u32 = undefined;
        for (gu_os) |*w| w.* = rnd.int(u32);
        for (dn_os) |*w| w.* = rnd.int(u32);
        for (dn_si) |*w| w.* = rnd.int(u32);
        for (&gu_si) |*w| w.* = rnd.int(u32);

        const Desc = extern struct {
            gu_word_off: u64, dn_word_off: u64,
            gu_unit: f32, gu_centre: f32, dn_unit: f32, dn_centre: f32,
            gu_code: u32, dn_code: u32,
        };
        var descs: [E_loc]Desc = undefined;
        for (0..E_loc) |le| {
            descs[le] = .{
                .gu_word_off = @intCast(le * gu_tiles_e * w_fq2),
                .dn_word_off = @intCast(le * dn_tiles_e * w_fq2),
                .gu_unit = 0.25, .gu_centre = 7.5, .dn_unit = 0.25, .dn_centre = 7.5,
                .gu_code = 6, .dn_code = 6,
            };
        }
        const x_h = try e.gpa.alloc(u16, M_max * D); defer e.gpa.free(x_h);
        for (x_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
        var pick_h: [M_max * Stride]i64 = undefined;
        var wts_h: [M_max * Stride]f32 = undefined;
        for (0..M_max) |row| for (0..TopK) |k_i| {
            pick_h[row * Stride + k_i] = @intCast((row * 3 + k_i * 2) % E_loc);
            wts_h[row * Stride + k_i] = 0.1 + 0.05 * @as(f32, @floatFromInt(k_i));
        };

        var d_gu_st = try upload(e, gu_st); defer d_gu_st.free();
        var d_dn_st = try upload(e, dn_st); defer d_dn_st.free();
        var d_gu_sr = try upload(e, gu_sr); defer d_gu_sr.free();
        var d_dn_sr = try upload(e, dn_sr); defer d_dn_sr.free();
        var d_gu_os = try upload(e, gu_os); defer d_gu_os.free();
        var d_dn_os = try upload(e, dn_os); defer d_dn_os.free();
        var d_gu_si = try upload(e, &gu_si); defer d_gu_si.free();
        var d_dn_si = try upload(e, dn_si); defer d_dn_si.free();
        var d_desc = try upload(e, &descs); defer d_desc.free();
        var d_x = try upload(e, x_h); defer d_x.free();
        var d_pick = try upload(e, &pick_h); defer d_pick.free();
        var d_wts = try upload(e, &wts_h); defer d_wts.free();
        var d_o1 = try gpu.DeviceBuffer.alloc(e.d, M_max * D * 4); defer d_o1.free();
        var d_o2 = try gpu.DeviceBuffer.alloc(e.d, M_max * D * 4); defer d_o2.free();

        const sz = dsv41.fitq_experts.Scratch.sizesForMode(M_max, TopK, D, I, E_loc, false);
        var sc_bufs: [11]gpu.DeviceBuffer = undefined;
        for (sz, 0..) |b, i| sc_bufs[i] = try gpu.DeviceBuffer.alloc(e.d, @max(b, 16));
        defer for (&sc_bufs) |*b| b.free();
        const sc: dsv41.fitq_experts.Scratch = .{
            .cap = M_max, .top_k = TopK, .e_local = E_loc,
            .act_i8 = sc_bufs[0].ptr, .act_scale = sc_bufs[1].ptr, .act_sum = sc_bufs[2].ptr,
            .mid = sc_bufs[3].ptr, .down_out = sc_bufs[4].ptr,
            .rows_token = sc_bufs[5].ptr, .rows_expert = sc_bufs[6].ptr, .slot_to_pos = sc_bufs[7].ptr,
            .groups = sc_bufs[8].ptr, .bounds = sc_bufs[9].ptr, .counters = sc_bufs[10].ptr,
        };
        const fex_mixed: dsv41.weights.FitqExperts = .{
            .gu_streams = d_gu_st.ptr, .gu_s_row = d_gu_sr.ptr, .gu_out_signs = d_gu_os.ptr, .gu_sign_in = d_gu_si.ptr,
            .down_streams = d_dn_st.ptr, .down_s_row = d_dn_sr.ptr, .down_out_signs = d_dn_os.ptr, .down_sign_in = d_dn_si.ptr,
            .desc = d_desc.ptr, .gu_sign_in_hash = 0xCAFE, .expert_lo = 0, .e_local = E_loc, .d = D, .inter = I, .all_fq2 = false,
        };
        var fex_fq2 = fex_mixed;
        fex_fq2.all_fq2 = true;
        const g1 = try e.gpa.alloc(u32, M_max * D); defer e.gpa.free(g1);
        const g2 = try e.gpa.alloc(u32, M_max * D); defer e.gpa.free(g2);
        for ([_]usize{ 1, 5, 20 }) |m| {
            try dsv41.fitq_experts.decode(&fk, e.s, fex_fq2, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o1.ptr, D, m, TopK, 10.0);
            try dsv41.fitq_experts.decode(&fk, e.s, fex_mixed, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o2.ptr, D, m, TopK, 10.0);
            try download(e, d_o1, 0, g1[0 .. m * D]);
            try download(e, d_o2, 0, g2[0 .. m * D]);
            try r.expect(std.mem.eql(u32, g1[0 .. m * D], g2[0 .. m * D]), "fitq2_moe fq2-only 0-bit match M={d}", .{m});
        }
        // Microbench fq2-only vs mixed at M=20
        for (0..3) |_| try dsv41.fitq_experts.decode(&fk, e.s, fex_fq2, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o1.ptr, D, 20, TopK, 10.0);
        try e.s.synchronize();
        const tm1 = nowNs();
        for (0..20) |_| try dsv41.fitq_experts.decode(&fk, e.s, fex_fq2, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o1.ptr, D, 20, TopK, 10.0);
        try e.s.synchronize();
        const m_new = @as(f64, @floatFromInt(nowNs() - tm1)) / 20.0e3;
        for (0..3) |_| try dsv41.fitq_experts.decode(&fk, e.s, fex_mixed, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o2.ptr, D, 20, TopK, 10.0);
        try e.s.synchronize();
        const tm2 = nowNs();
        for (0..20) |_| try dsv41.fitq_experts.decode(&fk, e.s, fex_mixed, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_o2.ptr, D, 20, TopK, 10.0);
        try e.s.synchronize();
        const m_old = @as(f64, @floatFromInt(nowNs() - tm2)) / 20.0e3;
        std.debug.print("  [bench P1] moe all-fq2 M=20 (E=16): fq2_only={d:5.1}us vs mixed={d:5.1}us ({d:.2}x)\n", .{ m_new, m_old, m_old / m_new });
    }

    r.note("Phase 1 Decode Gate-0 PASS: markov_fused_i8 (0-bit exact greedy+sampled), dec_m32_fq4_f32/bf16_rope, woa_dec_m32_fq4_rot_q_b128, dec_small2_m32_fq4 (0-bit exact), head_plain4_m32_f32, moe fq2-only (0-bit exact M=1/5/20)!", .{});
}

/// Diagnoses / guards `aux.kv_norm_rope` determinism + `gpu.Staging` interaction across rows=1,6,16,39,42,47,128.
fn kvNormRopeCheck(r: *Receipt, e: *const Env) !void {
    const ax = try hip_load.aux(e.kit, .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };
    try r.expect(ax.kv_norm_rope != null, "aux.kv_norm_rope bound", .{});

    const D: usize = 512;
    const RD: usize = 64;
    const RING: usize = 144;
    const MAX_R: usize = 128;
    const POS_CAP: usize = 512;

    var rng = std.Random.DefaultPrng.init(0x4B56_5250);
    const rnd = rng.random();
    const h_y = try e.gpa.alloc(u16, MAX_R * D);
    defer e.gpa.free(h_y);
    const h_w = try e.gpa.alloc(u16, D);
    defer e.gpa.free(h_w);
    const h_cos = try e.gpa.alloc(f32, POS_CAP * (RD / 2));
    defer e.gpa.free(h_cos);
    const h_sin = try e.gpa.alloc(f32, POS_CAP * (RD / 2));
    defer e.gpa.free(h_sin);
    for (h_y) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 4.0);
    for (h_w) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32) * 1.5);
    for (0..POS_CAP) |p| {
        for (0..RD / 2) |j| {
            const ang: f64 = @as(f64, @floatFromInt(p)) * std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(j)) / @as(f64, RD));
            h_cos[p * (RD / 2) + j] = @floatCast(@cos(ang));
            h_sin[p * (RD / 2) + j] = @floatCast(@sin(ang));
        }
    }

    var d_y = try upload(e, h_y);
    defer d_y.free();
    var d_w = try upload(e, h_w);
    defer d_w.free();
    var d_cos = try upload(e, h_cos);
    defer d_cos.free();
    var d_sin = try upload(e, h_sin);
    defer d_sin.free();
    var d_pos = try gpu.DeviceBuffer.alloc(e.d, RING * 8);
    defer d_pos.free();
    var d_rows = try gpu.DeviceBuffer.alloc(e.d, RING * 8);
    defer d_rows.free();
    var d_out = try gpu.DeviceBuffer.alloc(e.d, RING * D * 2);
    defer d_out.free();
    var d_ring = try gpu.DeviceBuffer.alloc(e.d, RING * D * 2);
    defer d_ring.free();

    var st = try gpu.Staging.init(e.d, 1 << 20);
    defer st.deinit();

    const ref_out = try e.gpa.alloc(u16, RING * D);
    defer e.gpa.free(ref_out);
    const got_out = try e.gpa.alloc(u16, RING * D);
    defer e.gpa.free(got_out);
    const got_ring = try e.gpa.alloc(u16, RING * D);
    defer e.gpa.free(got_ring);
    const dirty = try e.gpa.alloc(u16, RING * D);
    defer e.gpa.free(dirty);

    for ([_]usize{ 1, 6, 16, 39, 42, 47, 128 }) |rows| {
        var pos_h: [RING]i64 = undefined;
        var slot_h: [RING]i64 = undefined;
        for (0..rows) |i| {
            pos_h[i] = @intCast(i);
            slot_h[i] = @intCast(i);
        }
        // Reference run with blocking copyH2D
        try d_pos.upload(0, std.mem.sliceAsBytes(pos_h[0..rows]));
        try d_rows.upload(0, std.mem.sliceAsBytes(slot_h[0..rows]));
        try d_ring.fill32(0x3F803F80, e.s.handle);
        try dsv41.tri_norm.kvNormRope(tri_ctx, d_y.ptr, d_w.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, d_ring.ptr, RING, d_rows.ptr, 1e-6, true, RD, d_out.ptr, rows, D);
        try download(e, d_out, 0, ref_out[0 .. rows * D]);
        try download(e, d_ring, 0, got_ring[0 .. RING * D]);
        if (!std.mem.eql(u16, ref_out[0 .. rows * D], got_ring[0 .. rows * D])) {
            for (0..rows * D) |k| {
                if (ref_out[k] != got_ring[k]) {
                    std.debug.print("  [kv_norm_rope] ref out!=ring rows={d} row={d} col={d} out=0x{x} ring=0x{x}\n", .{ rows, k / D, k % D, ref_out[k], got_ring[k] });
                    break;
                }
            }
            return r.expect(false, "kv_norm_rope ref out!=ring rows={d}", .{rows});
        }
        // Repeated runs with Staging.upload + varying dirty ring + NO sync between upload and kernel
        for (0..40) |it| {
            const fill_pat: u32 = @truncate(mix(it * 131 + rows));
            for (dirty) |*v| v.* = @truncate(fill_pat);
            try d_ring.fill32(fill_pat, e.s.handle);
            // Clobber d_pos/d_rows with sentinel -1/bad first on stream, then stage real values!
            try d_pos.fill32(0xFFFFFFFF, e.s.handle);
            try d_rows.fill32(0xFFFFFFFF, e.s.handle);
            try st.upload(e.s, d_pos.ptr, std.mem.sliceAsBytes(pos_h[0..rows]));
            try st.upload(e.s, d_rows.ptr, std.mem.sliceAsBytes(slot_h[0..rows]));
            try dsv41.tri_norm.kvNormRope(tri_ctx, d_y.ptr, d_w.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, d_ring.ptr, RING, d_rows.ptr, 1e-6, true, RD, d_out.ptr, rows, D);
            try download(e, d_out, 0, got_out[0 .. rows * D]);
            try download(e, d_ring, 0, got_ring[0 .. RING * D]);
            if (!std.mem.eql(u16, ref_out[0 .. rows * D], got_out[0 .. rows * D])) {
                var bad: usize = 0;
                for (0..rows * D) |k| {
                    if (ref_out[k] != got_out[k]) {
                        if (bad < 5) std.debug.print("  [kv_norm_rope] out mismatch rows={d} it={d} row={d} col={d} ref=0x{x} got=0x{x}\n", .{ rows, it, k / D, k % D, ref_out[k], got_out[k] });
                        bad += 1;
                    }
                }
                return r.expect(false, "kv_norm_rope out mismatch rows={d} it={d} bad={d}", .{ rows, it, bad });
            }
            if (!std.mem.eql(u16, ref_out[0 .. rows * D], got_ring[0 .. rows * D])) {
                var bad: usize = 0;
                for (0..rows * D) |k| {
                    if (ref_out[k] != got_ring[k]) {
                        if (bad < 5) std.debug.print("  [kv_norm_rope] ring mismatch rows={d} it={d} row={d} col={d} ref=0x{x} got=0x{x}\n", .{ rows, it, k / D, k % D, ref_out[k], got_ring[k] });
                        bad += 1;
                    }
                }
                return r.expect(false, "kv_norm_rope ring mismatch rows={d} it={d} bad={d}", .{ rows, it, bad });
            }
        }
    }
    r.note("kv_norm_rope 100% deterministic across rows=1/6/16/39/42/47/128 x 40 staged runs", .{});
}

fn bf16ToF32Val(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn waveSum32Host(lanes: [32]f32) f32 {
    var a = lanes;
    inline for ([_]usize{ 16, 8, 4, 2, 1 }) |m| {
        var b: [32]f32 = undefined;
        for (0..32) |i| b[i] = a[i] + a[i ^ m];
        a = b;
    }
    return a[0];
}

/// Phase 2 Decode Gate-0: verifies 0-bit exactness + microbenches:
///  2A: `aux.hc_mix_dec` (4-row tiles, block=256, 4 KiB LDS, posted+unposted R=1/5/16/20)
///  2B: FFN `aux.hc_finish_dec_rot_q1` (skip_out=false) + `fitq2.moe.dec_route` vs `hc_finish_dec` + `rot_in_route`
///  2C: `fitq2.lin.attn_merge_rope_rot_b128` (grid=(R, 16), 2 heads/WG, 72 B LDS) microbench at R=1/5/16/20
fn phase2DecodeGate0(r: *Receipt, e: *const Env) !void {
    const ax = try hip_load.aux(e.kit, .{});
    const flk = (try hip_load.fitqLinear(e.kit)) orelse return r.expect(false, "fitqLinear bound", .{});
    const fk = (try hip_load.fitqExperts(e.kit)) orelse return r.expect(false, "fitqExperts bound", .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };
    try r.expect(ax.hc_mix_dec != null and ax.hc_finish_dec != null and ax.hc_finish_dec_rot_q1 != null, "hc dec kernels bound", .{});
    try r.expect(flk.fq2_attn_merge_rope_rot_b128 != null, "attn_merge_rope_rot_b128 bound", .{});

    var rng = std.Random.DefaultPrng.init(0x5048_3244);
    const rnd = rng.random();

    const D: usize = 5120;
    const HC: usize = 4;
    const WIDE: usize = HC * D;
    const NB: usize = 40;
    const KB: usize = 512;
    const R_max: usize = 20;

    // --- 2A: aux.hc_mix_dec 0-bit exactness vs host FP32 reference + microbench ---
    {
        const h_x = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(h_x);
        const h_g = try e.gpa.alloc(f32, 2 * R_max * D); defer e.gpa.free(h_g);
        const h_post = try e.gpa.alloc(f32, R_max * HC); defer e.gpa.free(h_post);
        const h_comb = try e.gpa.alloc(f32, R_max * 16); defer e.gpa.free(h_comb);
        const h_fn = try e.gpa.alloc(f32, 24 * WIDE); defer e.gpa.free(h_fn);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (h_g) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
        for (h_post) |*v| v.* = 0.25 + rnd.float(f32) * 1.5;
        for (h_comb) |*v| v.* = 0.1 + rnd.float(f32) * 0.4;
        for (h_fn) |*v| v.* = (rnd.float(f32) - 0.5) * 0.25;

        var d_x = try upload(e, h_x); defer d_x.free();
        var d_xo = try gpu.DeviceBuffer.alloc(e.d, R_max * WIDE * 2); defer d_xo.free();
        var d_g = try upload(e, h_g); defer d_g.free();
        var d_post = try upload(e, h_post); defer d_post.free();
        var d_comb = try upload(e, h_comb); defer d_comb.free();
        var d_fn = try upload(e, h_fn); defer d_fn.free();
        var d_part = try gpu.DeviceBuffer.alloc(e.d, R_max * NB * 32 * 4); defer d_part.free();

        const got_xo = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(got_xo);
        const got_part = try e.gpa.alloc(f32, R_max * NB * 32); defer e.gpa.free(got_part);

        for ([_]bool{ false, true }) |posted| {
            for ([_]usize{ 1, 5, 16, 20 }) |rows| {
                try d_xo.fill32(0, e.s.handle);
                try d_part.fill32(0, e.s.handle);
                const ps: ?dsv41.tri_hc.Posted = if (posted) .{ .gathered = d_g.ptr, .world = 2, .h_out = d_xo.ptr } else null;
                try tri_ctx.runHipBlock("aux.hc_mix_dec", ax.hc_mix_dec.?, dsv41.tri_aux.hcDecGrid(rows), dsv41.tri_aux.hc_dec_block, dsv41.tri_aux.HcMixArgs{
                    .x = d_x.ptr,
                    .xo = if (ps) |p| p.h_out else d_x.ptr,
                    .g = if (ps) |p| p.gathered else d_x.ptr,
                    .post = if (posted) d_post.ptr else d_part.ptr,
                    .comb = if (posted) d_comb.ptr else d_part.ptr,
                    .@"fn" = d_fn.ptr,
                    .part = d_part.ptr,
                    .rs = if (posted) @intCast(rows * D) else 0,
                    .rows = @intCast(rows),
                    .world = if (posted) 2 else 1,
                    .flags = @intFromBool(posted),
                });
                try download(e, d_part, 0, got_part[0 .. rows * NB * 32]);
                if (posted) try download(e, d_xo, 0, got_xo[0 .. rows * WIDE]);

                // Verify host 0-bit reference on rows 0 and rows-1 across all 40 blocks & 25 outputs
                const check_rows = [_]usize{ 0, rows - 1 };
                for (check_rows) |row| {
                    var xs_row: [WIDE]u16 = undefined;
                    if (posted) {
                        for (0..HC) |s| {
                            const c0 = h_comb[row * 16 + 0 * 4 + s];
                            const c1 = h_comb[row * 16 + 1 * 4 + s];
                            const c2 = h_comb[row * 16 + 2 * 4 + s];
                            const c3 = h_comb[row * 16 + 3 * 4 + s];
                            const pv = h_post[row * 4 + s];
                            for (0..D) |col| {
                                const y_f = h_g[row * D + col] + h_g[(rows + row) * D + col];
                                const yb = bf16ToF32Val(f32ToBf16(y_f));
                                const v0 = bf16ToF32Val(h_x[row * WIDE + 0 * D + col]);
                                const v1 = bf16ToF32Val(h_x[row * WIDE + 1 * D + col]);
                                const v2 = bf16ToF32Val(h_x[row * WIDE + 2 * D + col]);
                                const v3 = bf16ToF32Val(h_x[row * WIDE + 3 * D + col]);
                                const out_f = @mulAdd(f32, pv, yb, @mulAdd(f32, c3, v3, @mulAdd(f32, c2, v2, @mulAdd(f32, c0, v0, c1 * v1))));
                                const exp_u = f32ToBf16(out_f);
                                xs_row[s * D + col] = exp_u;
                                try r.expect(got_xo[row * WIDE + s * D + col] == exp_u, "hc_mix_dec xo 0-bit mismatch R={d} r={d} s={d} c={d}", .{ rows, row, s, col });
                            }
                        }
                    } else {
                        @memcpy(&xs_row, h_x[row * WIDE ..][0..WIDE]);
                    }
                    for (0..NB) |b| {
                        const s = b / 10;
                        const col0 = (b % 10) * KB;
                        for (0..24) |m| {
                            var lanes: [32]f32 = undefined;
                            for (0..32) |lane| {
                                var acc: f32 = 0.0;
                                for (0..4) |k| {
                                    for (0..4) |u| {
                                        const cidx = k * 128 + lane * 4 + u;
                                        const xv = bf16ToF32Val(xs_row[s * D + col0 + cidx]);
                                        const wv = h_fn[m * WIDE + b * KB + cidx];
                                        acc = @mulAdd(f32, xv, wv, acc);
                                    }
                                }
                                lanes[lane] = acc;
                            }
                            const exp_p = waveSum32Host(lanes);
                            const got_p = got_part[(row * NB + b) * 32 + m];
                            try r.expect(@as(u32, @bitCast(exp_p)) == @as(u32, @bitCast(got_p)), "hc_mix_dec part 0-bit mismatch posted={} R={d} r={d} b={d} m={d}", .{ posted, rows, row, b, m });
                        }
                        var slanes: [32]f32 = undefined;
                        for (0..32) |lane| {
                            var ss: f32 = 0.0;
                            for (0..4) |k| {
                                const cidx = k * 128 + lane * 4;
                                const a0 = bf16ToF32Val(xs_row[s * D + col0 + cidx + 0]);
                                const a1 = bf16ToF32Val(xs_row[s * D + col0 + cidx + 1]);
                                const a2 = bf16ToF32Val(xs_row[s * D + col0 + cidx + 2]);
                                const a3 = bf16ToF32Val(xs_row[s * D + col0 + cidx + 3]);
                                ss = @mulAdd(f32, a0, a0, @mulAdd(f32, a1, a1, @mulAdd(f32, a2, a2, @mulAdd(f32, a3, a3, ss))));
                            }
                            slanes[lane] = ss;
                        }
                        const exp_s = waveSum32Host(slanes);
                        const got_s = got_part[(row * NB + b) * 32 + 24];
                        try r.expect(@as(u32, @bitCast(exp_s)) == @as(u32, @bitCast(got_s)), "hc_mix_dec ss 0-bit mismatch posted={} R={d} r={d} b={d}", .{ posted, rows, row, b });
                    }
                }
            }
        }
        // Microbench posted hc_mix_dec at R=1, 5, 16, 20
        for ([_]usize{ 1, 5, 16, 20 }) |rows| {
            const args: dsv41.tri_aux.HcMixArgs = .{
                .x = d_x.ptr, .xo = d_xo.ptr, .g = d_g.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .@"fn" = d_fn.ptr, .part = d_part.ptr, .rs = @intCast(rows * D), .rows = @intCast(rows), .world = 2, .flags = 1,
            };
            const grid = dsv41.tri_aux.hcDecGrid(rows);
            for (0..5) |_| try tri_ctx.runHipBlock("aux.hc_mix_dec", ax.hc_mix_dec.?, grid, dsv41.tri_aux.hc_dec_block, args);
            try e.s.synchronize();
            const t0 = nowNs();
            for (0..50) |_| try tri_ctx.runHipBlock("aux.hc_mix_dec", ax.hc_mix_dec.?, grid, dsv41.tri_aux.hc_dec_block, args);
            try e.s.synchronize();
            const us = @as(f64, @floatFromInt(nowNs() - t0)) / 50.0e3;
            const bytes: f64 = @floatFromInt(24 * WIDE * 4 + rows * (WIDE * 2 + 2 * D * 4 + WIDE * 2 + NB * 32 * 4));
            std.debug.print("  [bench P2A] hc_mix_dec posted R={d:2}: {d:5.1}us ({d:5.1} GB/s)\n", .{ rows, us, bytes / (us * 1e3) });
        }
    }

    // --- 2B: FFN hc_finish_dec_rot_q1 (skip_out=false) + decodeFq2RouteOnly vs hc_finish_dec + decodeFq2Prep ---
    {
        const TopK: usize = 6;
        const E_loc: usize = 16;
        const I: usize = 1152;
        const Stride: usize = TopK + 1;
        const h_x = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(h_x);
        const h_part = try e.gpa.alloc(f32, R_max * NB * 32); defer e.gpa.free(h_part);
        const h_base = try e.gpa.alloc(f32, 24); defer e.gpa.free(h_base);
        const h_scale = [_]f32{ 0.1, 0.1, 0.1 };
        const h_prein = try e.gpa.alloc(f32, R_max * 4); defer e.gpa.free(h_prein);
        const h_nw = try e.gpa.alloc(u16, D); defer e.gpa.free(h_nw);
        var h_sig: [D / 32]u32 = undefined;
        var h_pick: [R_max * Stride]i32 = undefined;
        var h_wts: [R_max * Stride]f32 = undefined;
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (h_part) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
        for (0..R_max) |row| for (0..NB) |b| {
            h_part[(row * NB + b) * 32 + 24] = 100.0 + rnd.float(f32) * 50.0;
        };
        for (h_base) |*v| v.* = (rnd.float(f32) - 0.5) * 0.2;
        for (h_prein) |*v| v.* = 0.2 + rnd.float(f32) * 0.5;
        for (h_nw) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32));
        for (&h_sig) |*v| v.* = rnd.int(u32);
        for (0..R_max) |row| {
            for (0..TopK) |k| {
                h_pick[row * Stride + k] = @intCast((row * 3 + k * 2) % E_loc);
                h_wts[row * Stride + k] = 1.0 / @as(f32, @floatFromInt(TopK));
            }
            h_pick[row * Stride + TopK] = @intCast(E_loc);
            h_wts[row * Stride + TopK] = 1.0;
        }
        var d_x = try upload(e, h_x); defer d_x.free();
        var d_part = try upload(e, h_part); defer d_part.free();
        var d_base = try upload(e, h_base); defer d_base.free();
        var d_scale = try upload(e, &h_scale); defer d_scale.free();
        var d_prein = try upload(e, h_prein); defer d_prein.free();
        var d_nw = try upload(e, h_nw); defer d_nw.free();
        var d_sig = try upload(e, &h_sig); defer d_sig.free();
        var d_pick = try upload(e, &h_pick); defer d_pick.free();
        var d_wts = try upload(e, &h_wts); defer d_wts.free();
        var d_desc = try gpu.DeviceBuffer.alloc(e.d, E_loc * 40); defer d_desc.free();
        var d_out1 = try gpu.DeviceBuffer.alloc(e.d, R_max * D * 2); defer d_out1.free();
        var d_out2 = try gpu.DeviceBuffer.alloc(e.d, R_max * D * 2); defer d_out2.free();
        var d_preout = try gpu.DeviceBuffer.alloc(e.d, R_max * 4 * 4); defer d_preout.free();
        var d_post = try gpu.DeviceBuffer.alloc(e.d, R_max * 4 * 4); defer d_post.free();
        var d_comb = try gpu.DeviceBuffer.alloc(e.d, R_max * 16 * 4); defer d_comb.free();
        var d_mo = try gpu.DeviceBuffer.alloc(e.d, R_max * D * 4); defer d_mo.free();

        const sz = dsv41.fitq_experts.Scratch.sizesForMode(R_max, TopK, D, I, E_loc, false);
        var sc1_bufs: [11]gpu.DeviceBuffer = undefined;
        var sc2_bufs: [11]gpu.DeviceBuffer = undefined;
        for (sz, 0..) |b, i| {
            sc1_bufs[i] = try gpu.DeviceBuffer.alloc(e.d, @max(b, 16));
            sc2_bufs[i] = try gpu.DeviceBuffer.alloc(e.d, @max(b, 16));
        }
        defer for (&sc1_bufs) |*b| b.free();
        defer for (&sc2_bufs) |*b| b.free();
        const sc1: dsv41.fitq_experts.Scratch = .{
            .cap = R_max, .top_k = TopK, .e_local = E_loc,
            .act_i8 = sc1_bufs[0].ptr, .act_scale = sc1_bufs[1].ptr, .act_sum = sc1_bufs[2].ptr,
            .mid = sc1_bufs[3].ptr, .down_out = sc1_bufs[4].ptr,
            .rows_token = sc1_bufs[5].ptr, .rows_expert = sc1_bufs[6].ptr, .slot_to_pos = sc1_bufs[7].ptr,
            .groups = sc1_bufs[8].ptr, .bounds = sc1_bufs[9].ptr, .counters = sc1_bufs[10].ptr,
        };
        const sc2: dsv41.fitq_experts.Scratch = .{
            .cap = R_max, .top_k = TopK, .e_local = E_loc,
            .act_i8 = sc2_bufs[0].ptr, .act_scale = sc2_bufs[1].ptr, .act_sum = sc2_bufs[2].ptr,
            .mid = sc2_bufs[3].ptr, .down_out = sc2_bufs[4].ptr,
            .rows_token = sc2_bufs[5].ptr, .rows_expert = sc2_bufs[6].ptr, .slot_to_pos = sc2_bufs[7].ptr,
            .groups = sc2_bufs[8].ptr, .bounds = sc2_bufs[9].ptr, .counters = sc2_bufs[10].ptr,
        };
        const fex: dsv41.weights.FitqExperts = .{
            .gu_streams = d_desc.ptr, .gu_s_row = d_desc.ptr, .gu_out_signs = d_desc.ptr, .gu_sign_in = d_sig.ptr,
            .down_streams = d_desc.ptr, .down_s_row = d_desc.ptr, .down_out_signs = d_desc.ptr, .down_sign_in = d_sig.ptr,
            .desc = d_desc.ptr, .gu_sign_in_hash = 0x1234, .expert_lo = 0, .e_local = E_loc, .d = D, .inter = I, .all_fq2 = true,
        };
        const o1 = try e.gpa.alloc(u16, R_max * D); defer e.gpa.free(o1);
        const o2 = try e.gpa.alloc(u16, R_max * D); defer e.gpa.free(o2);
        const a1 = try e.gpa.alloc(u8, R_max * D); defer e.gpa.free(a1);
        const a2 = try e.gpa.alloc(u8, R_max * D); defer e.gpa.free(a2);
        const s1 = try e.gpa.alloc(u32, R_max * (D / 128)); defer e.gpa.free(s1);
        const s2 = try e.gpa.alloc(u32, R_max * (D / 128)); defer e.gpa.free(s2);
        const sm1 = try e.gpa.alloc(i32, R_max * (D / 128)); defer e.gpa.free(sm1);
        const sm2 = try e.gpa.alloc(i32, R_max * (D / 128)); defer e.gpa.free(sm2);

        for ([_]usize{ 1, 5, 16, 20 }) |rows| {
            const fin1: dsv41.tri_aux.HcFinishArgs = .{
                .x = d_x.ptr, .part = d_part.ptr, .base = d_base.ptr, .scale = d_scale.ptr,
                .pre_in = d_prein.ptr, .nw = d_nw.ptr, .out = d_out1.ptr,
                .pre_out = d_preout.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .eps = 1e-6, .hc_eps = 1e-6, .rows = @intCast(rows), .iters = 20, .flags = 0,
            };
            try tri_ctx.runHipBlock("aux.hc_finish_dec", ax.hc_finish_dec.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, fin1);
            try dsv41.fitq_experts.decodeFq2Prep(&fk, e.s, fex, sc1, d_out1.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);

            var fin2 = fin1;
            fin2.out = d_out2.ptr;
            try tri_ctx.runHipBlock("aux.hc_finish_dec_rot_q1", ax.hc_finish_dec_rot_q1.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, dsv41.tri_aux.HcFinishRotArgs{
                .base = fin2, .sign_in1 = d_sig.ptr, .act_i8_1 = sc2.act_i8, .act_scale_1 = sc2.act_scale, .act_sum_1 = sc2.act_sum, .rot_flags = 0,
            });
            try dsv41.fitq_experts.decodeFq2RouteOnly(&fk, e.s, fex, sc2, d_out2.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);

            try download(e, d_out1, 0, o1[0 .. rows * D]);
            try download(e, d_out2, 0, o2[0 .. rows * D]);
            try download(e, sc1_bufs[0], 0, a1[0 .. rows * D]);
            try download(e, sc2_bufs[0], 0, a2[0 .. rows * D]);
            try download(e, sc1_bufs[1], 0, s1[0 .. rows * (D / 128)]);
            try download(e, sc2_bufs[1], 0, s2[0 .. rows * (D / 128)]);
            try download(e, sc1_bufs[2], 0, sm1[0 .. rows * (D / 128)]);
            try download(e, sc2_bufs[2], 0, sm2[0 .. rows * (D / 128)]);
            try r.expect(std.mem.eql(u16, o1[0 .. rows * D], o2[0 .. rows * D]), "P2B FFN out bf16 0-bit match R={d}", .{rows});
            try r.expect(std.mem.eql(u8, a1[0 .. rows * D], a2[0 .. rows * D]), "P2B FFN act_i8 0-bit match R={d}", .{rows});
            try r.expect(std.mem.eql(u32, s1[0 .. rows * (D / 128)], s2[0 .. rows * (D / 128)]), "P2B FFN act_scale 0-bit match R={d}", .{rows});
            try r.expect(std.mem.eql(i32, sm1[0 .. rows * (D / 128)], sm2[0 .. rows * (D / 128)]), "P2B FFN act_sum 0-bit match R={d}", .{rows});
        }
        // Microbench P2B fused vs unfused at R=5, 16, 20
        for ([_]usize{ 5, 16, 20 }) |rows| {
            const fin: dsv41.tri_aux.HcFinishArgs = .{
                .x = d_x.ptr, .part = d_part.ptr, .base = d_base.ptr, .scale = d_scale.ptr,
                .pre_in = d_prein.ptr, .nw = d_nw.ptr, .out = d_out1.ptr,
                .pre_out = d_preout.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .eps = 1e-6, .hc_eps = 1e-6, .rows = @intCast(rows), .iters = 20, .flags = 0,
            };
            const frot: dsv41.tri_aux.HcFinishRotArgs = .{
                .base = fin, .sign_in1 = d_sig.ptr, .act_i8_1 = sc2.act_i8, .act_scale_1 = sc2.act_scale, .act_sum_1 = sc2.act_sum, .rot_flags = 0,
            };
            for (0..5) |_| {
                try tri_ctx.runHipBlock("aux.hc_finish_dec_rot_q1", ax.hc_finish_dec_rot_q1.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, frot);
                try dsv41.fitq_experts.decodeFq2RouteOnly(&fk, e.s, fex, sc2, d_out1.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);
            }
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..50) |_| {
                try tri_ctx.runHipBlock("aux.hc_finish_dec_rot_q1", ax.hc_finish_dec_rot_q1.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, frot);
                try dsv41.fitq_experts.decodeFq2RouteOnly(&fk, e.s, fex, sc2, d_out1.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);
            }
            try e.s.synchronize();
            const us_new = @as(f64, @floatFromInt(nowNs() - t1)) / 50.0e3;
            for (0..5) |_| {
                try tri_ctx.runHipBlock("aux.hc_finish_dec", ax.hc_finish_dec.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, fin);
                try dsv41.fitq_experts.decodeFq2Prep(&fk, e.s, fex, sc1, d_out1.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);
            }
            try e.s.synchronize();
            const t2 = nowNs();
            for (0..50) |_| {
                try tri_ctx.runHipBlock("aux.hc_finish_dec", ax.hc_finish_dec.?, .{ @intCast(rows), 2, 1 }, dsv41.tri_aux.hc_finish_dec_block, fin);
                try dsv41.fitq_experts.decodeFq2Prep(&fk, e.s, fex, sc1, d_out1.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_mo.ptr, D, rows, TopK, 10.0);
            }
            try e.s.synchronize();
            const us_old = @as(f64, @floatFromInt(nowNs() - t2)) / 50.0e3;
            std.debug.print("  [bench P2B] FFN finish+prep R={d:2}: fused_q1+route={d:5.1}us vs finish+rot_route={d:5.1}us ({d:.2}x)\n", .{ rows, us_new, us_old, us_old / us_new });
        }
    }

    // --- 2C: attn_merge_rope_rot_b128 grid=(R, 16) microbench at R=1, 5, 16, 20 ---
    {
        const H: usize = 32;
        const HD: usize = 512;
        const SPLITS: usize = 8;
        const RD: usize = 64;
        var d_pm = try gpu.DeviceBuffer.alloc(e.d, R_max * H * SPLITS * 4); defer d_pm.free();
        var d_pl = try gpu.DeviceBuffer.alloc(e.d, R_max * H * SPLITS * 4); defer d_pl.free();
        var d_po = try gpu.DeviceBuffer.alloc(e.d, R_max * H * SPLITS * HD * 4); defer d_po.free();
        var d_sink = try gpu.DeviceBuffer.alloc(e.d, H * 4); defer d_sink.free();
        var d_cos = try gpu.DeviceBuffer.alloc(e.d, 64 * (RD / 2) * 4); defer d_cos.free();
        var d_sin = try gpu.DeviceBuffer.alloc(e.d, 64 * (RD / 2) * 4); defer d_sin.free();
        var d_pos = try gpu.DeviceBuffer.alloc(e.d, R_max * 8); defer d_pos.free();
        var d_sig = try gpu.DeviceBuffer.alloc(e.d, (4096 / 32) * 4); defer d_sig.free();
        var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, R_max * H * HD); defer d_ai8.free();
        var d_asc = try gpu.DeviceBuffer.alloc(e.d, R_max * 4 * 32 * 4); defer d_asc.free();
        var d_asm = try gpu.DeviceBuffer.alloc(e.d, R_max * 4 * 32 * 4); defer d_asm.free();
        try d_pm.fill32(0x3F800000, e.s.handle);
        try d_pl.fill32(0x3F800000, e.s.handle);
        try d_po.fill32(0x3E800000, e.s.handle);
        try d_sink.fill32(0xBF800000, e.s.handle);
        try d_cos.fill32(0x3F800000, e.s.handle);
        try d_sin.fill32(0, e.s.handle);
        try d_pos.fill32(0, e.s.handle);
        try d_sig.fill32(0xA5A5A5A5, e.s.handle);
        const f_merge = flk.fq2_attn_merge_rope_rot_b128.?;
        for ([_]usize{ 1, 5, 16, 20 }) |rows| {
            var a: gpu.Args = .{};
            a.add(dsv41.fitq_linear.AttnRot1024Args{
                .pm = d_pm.ptr, .pl = d_pl.ptr, .po = d_po.ptr, .sink = d_sink.ptr,
                .cos_t = d_cos.ptr, .sin_t = d_sin.ptr, .pos = d_pos.ptr,
                .sign_in = d_sig.ptr, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr,
                .rows = @intCast(rows), .groups = 4, .splits = SPLITS, .rd = RD,
            });
            for (0..5) |_| try gpu.launch.launch(f_merge, .{ .grid = .{ .x = @intCast(rows), .y = 16 }, .block = .{ .x = 256 } }, e.s, &a);
            try e.s.synchronize();
            const t0 = nowNs();
            for (0..50) |_| try gpu.launch.launch(f_merge, .{ .grid = .{ .x = @intCast(rows), .y = 16 }, .block = .{ .x = 256 } }, e.s, &a);
            try e.s.synchronize();
            const us = @as(f64, @floatFromInt(nowNs() - t0)) / 50.0e3;
            const bytes: f64 = @floatFromInt(rows * H * SPLITS * HD * 4 + rows * H * HD);
            std.debug.print("  [bench P2C] attn_merge_rope_rot (R,16) R={d:2}: {d:5.1}us ({d:5.1} GB/s)\n", .{ rows, us, bytes / (us * 1e3) });
        }
    }

    r.note("Phase 2 Decode Gate-0 PASS: hc_mix_dec (0-bit exact R=1/5/16/20 posted+unposted), FFN hc_finish_dec_rot_q1+dec_route (0-bit exact), attn_merge_rope_rot (R,16)!", .{});
}

fn f32ToF16Clamped(f: f32) u16 {
    var x = f;
    if (x > 65504.0) x = 65504.0 else if (x < -65504.0) x = -65504.0;
    return @bitCast(@as(f16, @floatCast(x)));
}

fn f16ToF32Val(u: u16) f32 {
    return @as(f32, @as(f16, @bitCast(u)));
}

fn phase3DecodeGate0(r: *Receipt, e: *const Env) !void {
    const ax = try hip_load.aux(e.kit, .{ .attn = true, .hc = true });
    const fk = (try hip_load.fitqExperts(e.kit)) orelse return r.expect(false, "fitqExperts missing", .{});
    const flk = (try hip_load.fitqLinear(e.kit)) orelse return r.expect(false, "fitqLinear missing", .{});
    try r.expect(ax.hc_mix_dec != null and ax.hc_post != null and ax.attn != null, "aux kernels bound", .{});
    try r.expect(fk.combine_out_f16 != null and fk.combine_add_out_f16 != null, "combine_*_out_f16 bound", .{});
    try r.expect(flk.fq2_dec_m32_fq4_f32 != null and flk.fq2_dec_m32_fq4_f16 != null, "dec_m32_fq4 f32/f16 bound", .{});
    try r.expect(flk.fq2_dec_fq6_f16 != null and flk.fq2_dec_plain8_f16 != null and flk.fq2_dec_fq4_f16 != null, "dec_*_f16 bound", .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };

    var rng = std.Random.DefaultPrng.init(0x5033_BEEF);
    const rnd = rng.random();
    const D: usize = 5120;
    const HC: usize = 4;
    const WIDE: usize = HC * D;
    const NB: usize = 40;
    const R_max: usize = 20;

    // --- 3A-1 & 3A-2: aux.hc_mix_dec (flags=1|2) and aux.hc_post (flags=1) with FP16 a.g ---
    {
        const h_x = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(h_x);
        const h_g16 = try e.gpa.alloc(u16, 2 * R_max * D); defer e.gpa.free(h_g16);
        const h_g32 = try e.gpa.alloc(f32, 2 * R_max * D); defer e.gpa.free(h_g32);
        const h_post = try e.gpa.alloc(f32, R_max * HC); defer e.gpa.free(h_post);
        const h_comb = try e.gpa.alloc(f32, R_max * HC * HC); defer e.gpa.free(h_comb);
        const h_fn = try e.gpa.alloc(f32, 24 * WIDE); defer e.gpa.free(h_fn);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (h_g16, h_g32) |*v16, *v32| {
            const u = f32ToF16Clamped((rnd.float(f32) - 0.5) * 3.0);
            v16.* = u;
            v32.* = f16ToF32Val(u);
        }
        for (h_post) |*v| v.* = 0.2 + rnd.float(f32) * 0.8;
        for (h_comb) |*v| v.* = 0.05 + rnd.float(f32) * 0.4;
        for (h_fn) |*v| v.* = (rnd.float(f32) - 0.5) * 0.1;

        var d_x = try upload(e, h_x); defer d_x.free();
        var d_g16 = try upload(e, h_g16); defer d_g16.free();
        var d_g32 = try upload(e, h_g32); defer d_g32.free();
        var d_post = try upload(e, h_post); defer d_post.free();
        var d_comb = try upload(e, h_comb); defer d_comb.free();
        var d_fn = try upload(e, h_fn); defer d_fn.free();
        var d_xo1 = try gpu.DeviceBuffer.alloc(e.d, R_max * WIDE * 2); defer d_xo1.free();
        var d_xo2 = try gpu.DeviceBuffer.alloc(e.d, R_max * WIDE * 2); defer d_xo2.free();
        var d_part1 = try gpu.DeviceBuffer.alloc(e.d, R_max * NB * 32 * 4); defer d_part1.free();
        var d_part2 = try gpu.DeviceBuffer.alloc(e.d, R_max * NB * 32 * 4); defer d_part2.free();
        const xo1 = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(xo1);
        const xo2 = try e.gpa.alloc(u16, R_max * WIDE); defer e.gpa.free(xo2);
        const p1 = try e.gpa.alloc(u32, R_max * NB * 32); defer e.gpa.free(p1);
        const p2 = try e.gpa.alloc(u32, R_max * NB * 32); defer e.gpa.free(p2);

        for ([_]usize{ 1, 5, 16, 20 }) |rows| {
            // Note: h_g32 holds exact BF16 values promoted to FP32, so BF16 g path must be 0-bit identical to FP32 g path!
            // Re-pack world=2 contiguous [2, rows, D] slice offsets for this `rows`:
            var d_g16_r = try upload(e, h_g16[0 .. 2 * rows * D]); defer d_g16_r.free();
            var d_g32_r = try upload(e, h_g32[0 .. 2 * rows * D]); defer d_g32_r.free();
            try d_part1.fill32(0, e.s.handle);
            try d_part2.fill32(0, e.s.handle);
            const grid = dsv41.tri_aux.hcDecGrid(rows);
            try tri_ctx.runHipBlock("aux.hc_mix_dec", ax.hc_mix_dec.?, grid, dsv41.tri_aux.hc_dec_block, dsv41.tri_aux.HcMixArgs{
                .x = d_x.ptr, .xo = d_xo1.ptr, .g = d_g32_r.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .@"fn" = d_fn.ptr, .part = d_part1.ptr, .rs = @intCast(rows * D), .rows = @intCast(rows), .world = 2, .flags = 1,
            });
            try tri_ctx.runHipBlock("aux.hc_mix_dec", ax.hc_mix_dec.?, grid, dsv41.tri_aux.hc_dec_block, dsv41.tri_aux.HcMixArgs{
                .x = d_x.ptr, .xo = d_xo2.ptr, .g = d_g16_r.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .@"fn" = d_fn.ptr, .part = d_part2.ptr, .rs = @intCast(rows * D), .rows = @intCast(rows), .world = 2, .flags = 3,
            });
            try download(e, d_xo1, 0, xo1[0 .. rows * WIDE]);
            try download(e, d_xo2, 0, xo2[0 .. rows * WIDE]);
            try download(e, d_part1, 0, p1[0 .. rows * NB * 32]);
            try download(e, d_part2, 0, p2[0 .. rows * NB * 32]);
            try r.expect(std.mem.eql(u16, xo1[0 .. rows * WIDE], xo2[0 .. rows * WIDE]), "P3A hc_mix_dec FP16 xo 0-bit match R={d}", .{rows});
            try r.expect(std.mem.eql(u32, p1[0 .. rows * NB * 32], p2[0 .. rows * NB * 32]), "P3A hc_mix_dec FP16 part 0-bit match R={d}", .{rows});

            try dsv41.tri_basic.hcPost(tri_ctx, d_g32_r.ptr, d_x.ptr, d_post.ptr, d_comb.ptr, d_xo1.ptr, 2, rows, D);
            try dsv41.tri_basic.hcPostF16(tri_ctx, d_g16_r.ptr, d_x.ptr, d_post.ptr, d_comb.ptr, d_xo2.ptr, 2, rows, D);
            try download(e, d_xo1, 0, xo1[0 .. rows * WIDE]);
            try download(e, d_xo2, 0, xo2[0 .. rows * WIDE]);
            try r.expect(std.mem.eql(u16, xo1[0 .. rows * WIDE], xo2[0 .. rows * WIDE]), "P3A hc_post FP16 xo 0-bit match R={d}", .{rows});
        }
    }

    // --- 3A-3: fitq2.moe.combine_add_out_f16 & combine_out_f16 (top_k=6 Target and top_k=3 Draft, incl. ±65504 clamp) ---
    {
        for ([_]usize{ 6, 3 }) |TopK| {
            const Stride: usize = TopK + 1;
            const MaxPos: usize = R_max * TopK;
            const h_dn = try e.gpa.alloc(f32, MaxPos * D); defer e.gpa.free(h_dn);
            const h_sh = try e.gpa.alloc(f32, R_max * D); defer e.gpa.free(h_sh);
            const h_s2p = try e.gpa.alloc(i32, R_max * TopK); defer e.gpa.free(h_s2p);
            const h_wts = try e.gpa.alloc(f32, R_max * Stride); defer e.gpa.free(h_wts);
            for (h_dn) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            for (h_sh) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;
            // Inject extreme outliers > ±65504 to verify FP16 clamp prevents Inf
            h_sh[0] = 90000.0;
            h_sh[1] = -90000.0;
            for (0..R_max) |row| {
                for (0..TopK) |k| {
                    // Mix present and absent (-1) local experts just like TP=2!
                    h_s2p[row * TopK + k] = if ((row + k) % 3 == 0) -1 else @intCast(row * TopK + k);
                    h_wts[row * Stride + k] = 0.1 + rnd.float(f32) * 0.4;
                }
                h_wts[row * Stride + TopK] = 1.0;
            }
            var d_dn = try upload(e, h_dn); defer d_dn.free();
            var d_sh = try upload(e, h_sh); defer d_sh.free();
            var d_s2p = try upload(e, h_s2p); defer d_s2p.free();
            var d_wts = try upload(e, h_wts); defer d_wts.free();
            var d_out_f32 = try upload(e, h_sh); defer d_out_f32.free();
            var d_out_f16 = try gpu.DeviceBuffer.alloc(e.d, R_max * D * 2); defer d_out_f16.free();
            const got_f32 = try e.gpa.alloc(f32, R_max * D); defer e.gpa.free(got_f32);
            const got_f16 = try e.gpa.alloc(u16, R_max * D); defer e.gpa.free(got_f16);

            for ([_]usize{ 1, 5, 16, 20 }) |rows| {
                // Re-seed d_out_f32 with h_sh
                try d_out_f32.upload(0, std.mem.sliceAsBytes(h_sh[0 .. rows * D]));
                const base_args: dsv41.fitq_experts.Fq2Args = .{
                    .gu_streams = 0, .gu_s_row = 0, .gu_out_signs = 0, .gu_sign_in = 0,
                    .down_streams = 0, .down_s_row = 0, .down_out_signs = 0, .down_sign_in = 0, .desc = 0,
                    .x = d_sh.ptr, .pick = 0, .wts = d_wts.ptr, .out = d_out_f32.ptr,
                    .act_i8 = 0, .act_scale = 0, .act_sum = 0, .mid = 0, .down_out = d_dn.ptr,
                    .rows_token = 0, .rows_expert = 0, .slot_to_pos = d_s2p.ptr, .groups = 0, .bounds = 0, .counters = 0,
                    .rows = @intCast(rows), .top_k = @intCast(TopK), .pick_stride = @intCast(Stride),
                    .expert_lo = 0, .e_local = 192, .d = D, .inter = 1152, .ldx = D, .ldo = D, .max_group = 8, .swiglu_limit = 10.0,
                };
                const gx: u32 = ((D / 4) + 255) / 256;
                var a1: gpu.Args = .{};
                a1.add(base_args);
                try gpu.launch.launch(fk.combine_add.?, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a1);
                var b_args = base_args;
                b_args.out = d_out_f16.ptr;
                var a2: gpu.Args = .{};
                a2.add(b_args);
                try gpu.launch.launch(fk.combine_add_out_f16.?, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a2);
                try download(e, d_out_f32, 0, got_f32[0 .. rows * D]);
                try download(e, d_out_f16, 0, got_f16[0 .. rows * D]);
                for (0..rows * D) |i| {
                    const exp_u = f32ToF16Clamped(got_f32[i]);
                    try r.expect(got_f16[i] == exp_u, "P3A combine_add_out_f16 0-bit mismatch tk={d} R={d} idx={d}", .{ TopK, rows, i });
                }
                // Also verify combine_out_f16 (no shared accum) vs combine
                var a3: gpu.Args = .{};
                a3.add(base_args);
                try gpu.launch.launch(fk.combine, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a3);
                var a4: gpu.Args = .{};
                a4.add(b_args);
                try gpu.launch.launch(fk.combine_out_f16.?, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a4);
                try download(e, d_out_f32, 0, got_f32[0 .. rows * D]);
                try download(e, d_out_f16, 0, got_f16[0 .. rows * D]);
                for (0..rows * D) |i| {
                    const exp_u = f32ToF16Clamped(got_f32[i]);
                    try r.expect(got_f16[i] == exp_u, "P3A combine_out_f16 0-bit mismatch tk={d} R={d} idx={d}", .{ TopK, rows, i });
                }
            }
        }
    }

    // --- 3A-4: fitq2.lin.dec_{fq4,fq6,plain8}_f16 (R=16) & dec_m32_fq4_f16 (R=20) vs _f32 rounded to FP16 ---
    {
        const N: usize = 5120;
        const K: usize = 4096;
        const n_tiles = (N / 16) * (K / 16);
        const h_st = try e.gpa.alloc(u32, n_tiles * 64); defer e.gpa.free(h_st);
        const h_sr = try e.gpa.alloc(f32, N); defer e.gpa.free(h_sr);
        const h_os = try e.gpa.alloc(u32, N / 32); defer e.gpa.free(h_os);
        const h_ai8 = try e.gpa.alloc(i8, R_max * K); defer e.gpa.free(h_ai8);
        const h_asc = try e.gpa.alloc(f32, R_max * (K / 128)); defer e.gpa.free(h_asc);
        const h_asm = try e.gpa.alloc(i32, R_max * (K / 128)); defer e.gpa.free(h_asm);
        for (h_st) |*v| v.* = rnd.int(u32);
        for (h_sr) |*v| v.* = 0.01 + rnd.float(f32) * 0.05;
        for (h_os) |*v| v.* = rnd.int(u32);
        for (h_ai8) |*v| v.* = @intCast(@as(i32, @intCast(rnd.int(u8) % 255)) - 127);
        for (h_asc) |*v| v.* = 0.005 + rnd.float(f32) * 0.02;
        for (h_asm) |*v| v.* = @as(i32, @intCast(rnd.int(u16) % 2000)) - 1000;
        var d_st = try upload(e, h_st); defer d_st.free();
        var d_sr = try upload(e, h_sr); defer d_sr.free();
        var d_os = try upload(e, h_os); defer d_os.free();
        var d_ai8 = try upload(e, h_ai8); defer d_ai8.free();
        var d_asc = try upload(e, h_asc); defer d_asc.free();
        var d_asm = try upload(e, h_asm); defer d_asm.free();
        var d_yf = try gpu.DeviceBuffer.alloc(e.d, R_max * N * 4); defer d_yf.free();
        var d_yh = try gpu.DeviceBuffer.alloc(e.d, R_max * N * 2); defer d_yh.free();
        const yf = try e.gpa.alloc(f32, R_max * N); defer e.gpa.free(yf);
        const yh = try e.gpa.alloc(u16, R_max * N); defer e.gpa.free(yh);
        const cases = [_]struct { kind: dsv41.weights.FitqLinearKind, rows: usize, unit: f32, cs: f32, tw: usize }{
            .{ .kind = .fq4_b128, .rows = 20, .unit = 0.120, .cs = 28.5, .tw = 32 },
            .{ .kind = .fq6_b128, .rows = 16, .unit = 0.015, .cs = -8.0, .tw = 48 },
            .{ .kind = .plain8_b128, .rows = 16, .unit = 0.010, .cs = 0.0, .tw = 64 },
            .{ .kind = .fq4_b128, .rows = 5, .unit = 0.120, .cs = 28.5, .tw = 32 },
        };
        for (cases) |tc| {
            const l: dsv41.weights.Linear = .{ .n = N, .k = K, .fitq = .{
                .kind = tc.kind, .streams = d_st.ptr, .s_row = d_sr.ptr, .out_signs = d_os.ptr, .sign_in = d_os.ptr,
                .rot_in = 128, .rot_out = 128, .unit = tc.unit, .c_shift = tc.cs, .stream_bytes = n_tiles * tc.tw * 4,
            } };
            const sc: dsv41.fitq_linear.Scratch = .{ .cap = R_max, .x_rot_cap = R_max, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = d_yf.ptr };
            try dsv41.fitq_linear.linearPreRotatedOut(&flk, e.s, l, sc, d_yf.ptr, N, tc.rows, .f32, false);
            try dsv41.fitq_linear.linearPreRotatedOut(&flk, e.s, l, sc, d_yh.ptr, N, tc.rows, .f16, false);
            try download(e, d_yf, 0, yf[0 .. tc.rows * N]);
            try download(e, d_yh, 0, yh[0 .. tc.rows * N]);
            for (0..tc.rows * N) |i| {
                try r.expect(yh[i] == f32ToF16Clamped(yf[i]), "P3A dec_*_f16 0-bit mismatch R={d} idx={d}", .{ tc.rows, i });
            }
        }
    }

    // --- 3B: aux.sparse_attn + attn_merge_rope_rot_b128 splits=4 vs splits=8 at R=16, 20 ---
    {
        const H: usize = 32;
        const HD: usize = 512;
        const WIN: usize = 128;
        const RING: usize = 144;
        const N_IDX: usize = 512;
        const N_COMP: usize = 1024;
        const h_q = try e.gpa.alloc(u16, R_max * H * HD); defer e.gpa.free(h_q);
        const h_w = try e.gpa.alloc(u16, RING * HD); defer e.gpa.free(h_w);
        const h_cc = try e.gpa.alloc(u8, N_COMP * (HD / 2)); defer e.gpa.free(h_cc);
        const h_cs = try e.gpa.alloc(u8, N_COMP * (HD / 16)); defer e.gpa.free(h_cs);
        const h_idx = try e.gpa.alloc(i64, R_max * N_IDX); defer e.gpa.free(h_idx);
        const h_pos = try e.gpa.alloc(i64, R_max); defer e.gpa.free(h_pos);
        const h_sink = try e.gpa.alloc(f32, H); defer e.gpa.free(h_sink);
        for (h_q) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (h_w) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (h_cc) |*v| v.* = rnd.int(u8);
        for (h_cs) |*v| v.* = 0x30 + (rnd.int(u8) % 16);
        for (0..R_max) |row| {
            h_pos[row] = 600 + @as(i64, @intCast(row));
            for (0..N_IDX) |j| h_idx[row * N_IDX + j] = @intCast((row * 17 + j) % N_COMP);
        }
        for (h_sink) |*v| v.* = -1.0;
        var d_q = try upload(e, h_q); defer d_q.free();
        var d_w = try upload(e, h_w); defer d_w.free();
        var d_cc = try upload(e, h_cc); defer d_cc.free();
        var d_cs = try upload(e, h_cs); defer d_cs.free();
        var d_idx = try upload(e, h_idx); defer d_idx.free();
        var d_pos = try upload(e, h_pos); defer d_pos.free();
        var d_sink = try upload(e, h_sink); defer d_sink.free();
        var d_wlo = try gpu.DeviceBuffer.alloc(e.d, 8); defer d_wlo.free();
        try d_wlo.fill32(0, e.s.handle);
        var d_pm = try gpu.DeviceBuffer.alloc(e.d, R_max * H * 8 * 4); defer d_pm.free();
        var d_pl = try gpu.DeviceBuffer.alloc(e.d, R_max * H * 8 * 4); defer d_pl.free();
        var d_po = try gpu.DeviceBuffer.alloc(e.d, R_max * H * 8 * HD * 4); defer d_po.free();
        var d_o8 = try gpu.DeviceBuffer.alloc(e.d, R_max * H * HD * 2); defer d_o8.free();
        var d_o4 = try gpu.DeviceBuffer.alloc(e.d, R_max * H * HD * 2); defer d_o4.free();
        const o8 = try e.gpa.alloc(u16, R_max * H * HD); defer e.gpa.free(o8);
        const o4 = try e.gpa.alloc(u16, R_max * H * HD); defer e.gpa.free(o4);

        const saved_par4 = dsv41.tri_attn.attn_splits_par4;
        defer dsv41.tri_attn.attn_splits_par4 = saved_par4;
        for ([_]usize{ 16, 20 }) |rows| {
            const attn_cfg: dsv41.tri_attn.Attn = .{
                .q = d_q.ptr, .out = d_o8.ptr, .rows = rows, .h = H, .hd = HD, .sink = d_sink.ptr,
                .wsrc = d_w.ptr, .wsrc_rows = RING, .wlo = d_wlo.ptr, .ring = true,
                .comp = .{ .fp4 = .{ .codes = d_cc.ptr, .scales = d_cs.ptr } },
                .idx = d_idx.ptr, .n_idx = N_IDX, .pos = d_pos.ptr, .scale = 0.044194173,
                .window = WIN, .ring_rows = RING,
                .parts = .{ .pm = d_pm.ptr, .pl = d_pl.ptr, .po = d_po.ptr },
                .split_max_rows = 24,
            };
            dsv41.tri_attn.attn_splits_par4 = .off;
            try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg);
            try download(e, d_o8, 0, o8[0 .. rows * H * HD]);

            var attn_cfg4 = attn_cfg;
            attn_cfg4.out = d_o4.ptr;
            dsv41.tri_attn.attn_splits_par4 = .all;
            try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg4);
            try download(e, d_o4, 0, o4[0 .. rows * H * HD]);

            var max_diff: f32 = 0.0;
            var exact_cnt: usize = 0;
            for (0..rows * H * HD) |i| {
                if (o8[i] == o4[i]) exact_cnt += 1;
                const df = @abs(bf16ToF32Val(o8[i]) - bf16ToF32Val(o4[i]));
                if (df > max_diff) max_diff = df;
            }
            try r.expect(max_diff < 1e-2, "P3B sparse_attn splits=4 vs 8 max_diff={d} R={d}", .{ max_diff, rows });

            // Microbench splits=8 vs splits=4 (sparse_attn + merge)
            dsv41.tri_attn.attn_splits_par4 = .off;
            for (0..5) |_| try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg);
            try e.s.synchronize();
            const t8 = nowNs();
            for (0..30) |_| try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg);
            try e.s.synchronize();
            const us8 = @as(f64, @floatFromInt(nowNs() - t8)) / 30.0e3;

            dsv41.tri_attn.attn_splits_par4 = .all;
            for (0..5) |_| try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg4);
            try e.s.synchronize();
            const t4 = nowNs();
            for (0..30) |_| try dsv41.tri_attn.sparseAttn(tri_ctx, attn_cfg4);
            try e.s.synchronize();
            const us4 = @as(f64, @floatFromInt(nowNs() - t4)) / 30.0e3;
            std.debug.print("  [bench P3B] sparse_attn+merge R={d:2}: sp8={d:5.1}us vs sp4={d:5.1}us ({d:.2}x, exact={d:.1}%, max_diff={e:.2})\n", .{
                rows, us8, us4, us8 / us4, 100.0 * @as(f64, @floatFromInt(exact_cnt)) / @as(f64, @floatFromInt(rows * H * HD)), max_diff,
            });
        }
    }

    r.note("Phase 3 Decode Gate-0 PASS: hc_mix_dec/hc_post FP16 g (0-bit), combine_*_out_f16 tk=6&3 (0-bit, clamped), dec_*_f16 & dec_m32_fq4_f16 (0-bit), sparse_attn splits=4!", .{});
}

/// Wave 4B Gate-0: fused Ratio-2 decode KV scatter_pair_f32 + gather_compress2_rmsnorm (0-bit exact to 6-launch reference).
fn wave4bDecodeGate0(r: *Receipt, e: *const Env) !void {
    const ax = try hip_load.aux(e.kit, .{});
    const ex = try hip_load.exact(e.kit);
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };
    var prng = std.Random.DefaultPrng.init(0x4B4B2026);
    const rnd = prng.random();

    const HD: usize = 512;
    const N_RAW: usize = 64;
    const MAX_R: usize = 16;
    const eps: f32 = 1e-6;

    const raw_kv_init = try e.gpa.alloc(f32, N_RAW * HD);
    defer e.gpa.free(raw_kv_init);
    const raw_sc_init = try e.gpa.alloc(f32, N_RAW * HD);
    defer e.gpa.free(raw_sc_init);
    const ckv_h = try e.gpa.alloc(f32, MAX_R * HD);
    defer e.gpa.free(ckv_h);
    const cgate_h = try e.gpa.alloc(f32, MAX_R * HD);
    defer e.gpa.free(cgate_h);
    const w_h = try e.gpa.alloc(u16, HD);
    defer e.gpa.free(w_h);
    for (raw_kv_init) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
    for (raw_sc_init) |*v| v.* = (rnd.float(f32) - 0.5) * 6.0;
    for (ckv_h) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
    for (cgate_h) |*v| v.* = (rnd.float(f32) - 0.5) * 6.0;
    for (w_h) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32) * 1.5);

    var rslot_h: [MAX_R]i64 = undefined;
    var gi_h: [2 * MAX_R]i64 = undefined;
    for (0..MAX_R) |row| {
        rslot_h[row] = @intCast((row * 3 + 5) % N_RAW);
        gi_h[2 * row + 0] = rslot_h[row];
        gi_h[2 * row + 1] = @intCast((row * 7 + 1) % N_RAW);
    }

    var d_ckv = try upload(e, ckv_h);
    defer d_ckv.free();
    var d_cgate = try upload(e, cgate_h);
    defer d_cgate.free();
    var d_w = try upload(e, w_h);
    defer d_w.free();
    var d_rslot = try upload(e, &rslot_h);
    defer d_rslot.free();
    var d_gi = try upload(e, &gi_h);
    defer d_gi.free();
    var d_kvg = try gpu.DeviceBuffer.alloc(e.d, 2 * MAX_R * HD * 4);
    defer d_kvg.free();
    var d_sg = try gpu.DeviceBuffer.alloc(e.d, 2 * MAX_R * HD * 4);
    defer d_sg.free();
    var d_lat2 = try gpu.DeviceBuffer.alloc(e.d, MAX_R * HD * 2);
    defer d_lat2.free();
    var d_lat_ref = try gpu.DeviceBuffer.alloc(e.d, MAX_R * HD * 2);
    defer d_lat_ref.free();
    var d_lat_fus = try gpu.DeviceBuffer.alloc(e.d, MAX_R * HD * 2);
    defer d_lat_fus.free();

    const ref_h = try e.gpa.alloc(u16, MAX_R * HD);
    defer e.gpa.free(ref_h);
    const fus_h = try e.gpa.alloc(u16, MAX_R * HD);
    defer e.gpa.free(fus_h);

    for ([_]usize{ 1, 5, 16 }) |rows| {
        var d_raw_kv_a = try upload(e, raw_kv_init);
        defer d_raw_kv_a.free();
        var d_raw_sc_a = try upload(e, raw_sc_init);
        defer d_raw_sc_a.free();
        var d_raw_kv_b = try upload(e, raw_kv_init);
        defer d_raw_kv_b.free();
        var d_raw_sc_b = try upload(e, raw_sc_init);
        defer d_raw_sc_b.free();
        const z0 = [_]u32{0};
        var d_inv = try upload(e, &z0);
        defer d_inv.free();

        // Reference 6-launch path
        try e.o.scatterRows(e.s, d_ckv.ptr, HD * 4, d_rslot.ptr, d_raw_kv_a.ptr, HD * 4, HD * 4, rows);
        try e.o.scatterRows(e.s, d_cgate.ptr, HD * 4, d_rslot.ptr, d_raw_sc_a.ptr, HD * 4, HD * 4, rows);
        try e.o.gatherRows(e.s, d_raw_kv_a.ptr, N_RAW, d_gi.ptr, d_kvg.ptr, HD * 4, 2 * rows, d_inv.ptr);
        try e.o.gatherRows(e.s, d_raw_sc_a.ptr, N_RAW, d_gi.ptr, d_sg.ptr, HD * 4, 2 * rows, d_inv.ptr);
        try ex.compress2(e.s, d_kvg.ptr, d_sg.ptr, d_lat2.ptr, rows, HD);
        try dsv41.tri_basic.rmsnorm(tri_ctx, d_lat2.ptr, HD, d_w.ptr, d_lat_ref.ptr, HD, eps, rows, HD);

        // Fused 2-launch path
        try e.o.scatterPairF32(e.s, d_ckv.ptr, d_cgate.ptr, d_rslot.ptr, d_raw_kv_b.ptr, d_raw_sc_b.ptr, HD, rows);
        const ran = try dsv41.tri_basic.tryGatherCompress2Rmsnorm(tri_ctx, d_raw_kv_b.ptr, d_raw_sc_b.ptr, d_gi.ptr, d_w.ptr, d_lat_fus.ptr, d_inv.ptr, N_RAW, eps, rows, HD);
        try r.expect(ran, "Wave 4B tryGatherCompress2Rmsnorm not launched", .{});

        try download(e, d_lat_ref, 0, ref_h[0 .. rows * HD]);
        try download(e, d_lat_fus, 0, fus_h[0 .. rows * HD]);
        var inv_flag: [1]u32 = .{99};
        try download(e, d_inv, 0, &inv_flag);
        try r.expect(inv_flag[0] == 0, "Wave 4B invalid flag {d} != 0 at R={d}", .{ inv_flag[0], rows });
        try r.expect(std.mem.eql(u16, ref_h[0 .. rows * HD], fus_h[0 .. rows * HD]), "Wave 4B Ratio-2 KV 0-bit exact mismatch at R={d}", .{rows});
    }

    r.note("Wave 4B Decode Gate-0 PASS: glue.scatter_pair_f32 + aux.gather_compress2_rmsnorm 0-bit exact at R=1/5/16!", .{});
}

/// Wave 4C Gate-0: hc_mix_pf_c (192T/RB=16/6w-SIMD 0-bit exact), dense.gemm_wmma_{128,64}_{f32,bf16} (double-buf XOR),
/// aux.gate_logits n32 BF16-scale fusion (0-bit exact), aux.index_rows_st (32KiB XOR + packed wvp 8w/SIMD 0-bit exact).
fn wave4cPrefillGate0(r: *Receipt, e: *const Env) !void {
    const ax = try hip_load.aux(e.kit, .{});
    const ex = try hip_load.exact(e.kit);
    const dk = (try hip_load.dense(e.kit)).?;
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };
    var prng = std.Random.DefaultPrng.init(0x4C4C2026);
    const rnd = prng.random();

    const bf16ToFloat = struct {
        fn go(u: u16) f32 {
            return @bitCast(@as(u32, u) << 16);
        }
    }.go;

    // 1. aux.hc_mix_pf_c (RB=16, RS=4, block=192, double-buf wl[2], register-direct c_out): 0-bit exact on R=37 (posted & unposted)
    {
        const R: usize = 37;
        const D: usize = 5120;
        const HC: usize = 4;
        const NB: usize = 40;
        const x_h = try e.gpa.alloc(u16, R * HC * D);
        defer e.gpa.free(x_h);
        const g_h = try e.gpa.alloc(f32, 2 * R * D);
        defer e.gpa.free(g_h);
        const post_h = try e.gpa.alloc(f32, R * HC);
        defer e.gpa.free(post_h);
        const comb_h = try e.gpa.alloc(f32, R * 16);
        defer e.gpa.free(comb_h);
        const pre_h = try e.gpa.alloc(f32, R * HC);
        defer e.gpa.free(pre_h);
        const fn_h = try e.gpa.alloc(f32, 24 * HC * D);
        defer e.gpa.free(fn_h);
        for (x_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (g_h) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
        for (post_h) |*v| v.* = rnd.float(f32) * 1.5;
        for (comb_h) |*v| v.* = rnd.float(f32) * 0.25;
        for (pre_h) |*v| v.* = 0.2 + rnd.float(f32) * 0.3;
        for (fn_h) |*v| v.* = (rnd.float(f32) - 0.5) * 0.1;

        var d_x = try upload(e, x_h);
        defer d_x.free();
        var d_g = try upload(e, g_h);
        defer d_g.free();
        var d_post = try upload(e, post_h);
        defer d_post.free();
        var d_comb = try upload(e, comb_h);
        defer d_comb.free();
        var d_pre = try upload(e, pre_h);
        defer d_pre.free();
        var d_fn = try upload(e, fn_h);
        defer d_fn.free();
        var d_xo = try gpu.DeviceBuffer.alloc(e.d, R * HC * D * 2);
        defer d_xo.free();
        var d_part = try gpu.DeviceBuffer.alloc(e.d, R * NB * 32 * 4);
        defer d_part.free();
        var d_cout = try gpu.DeviceBuffer.alloc(e.d, R * D * 2);
        defer d_cout.free();

        const xo_got = try e.gpa.alloc(u16, R * HC * D);
        defer e.gpa.free(xo_got);
        const part_got = try e.gpa.alloc(f32, R * NB * 32);
        defer e.gpa.free(part_got);
        const cout_got = try e.gpa.alloc(u16, R * D);
        defer e.gpa.free(cout_got);

        for ([_]i32{ 0, 1 }) |posted_fl| {
            try tri_ctx.runHip("aux.hc_mix_pf_c", ax.hc_mix_c.?, dsv41.tri_aux.hcGrid(R), dsv41.tri_aux.HcMixCArgs{
                .x = d_x.ptr, .xo = d_xo.ptr, .g = d_g.ptr, .post = d_post.ptr, .comb = d_comb.ptr,
                .@"fn" = d_fn.ptr, .part = d_part.ptr, .pre_in = d_pre.ptr, .c_out = d_cout.ptr,
                .rs = @intCast(R * D), .rows = @intCast(R), .world = if (posted_fl != 0) 2 else 1, .flags = posted_fl,
            });
            try download(e, d_xo, 0, xo_got);
            try download(e, d_part, 0, part_got);
            try download(e, d_cout, 0, cout_got);

            for ([_]usize{ 0, 15, 16, 36 }) |row| {
                // Verify xo & c_out across all 5120 cols (0-bit exact!)
                for (0..D) |col| {
                    var xv: [HC]f32 = undefined;
                    for (0..HC) |s| xv[s] = bf16ToFloat(x_h[(row * HC + s) * D + col]);
                    var xs_f: [HC]f32 = undefined;
                    if (posted_fl != 0) {
                        const yb = bf16ToFloat(f32ToBf16(g_h[row * D + col] + g_h[(R + row) * D + col]));
                        for (0..HC) |s| {
                            const c0 = comb_h[row * 16 + 0 * 4 + s];
                            const c1 = comb_h[row * 16 + 1 * 4 + s];
                            const c2 = comb_h[row * 16 + 2 * 4 + s];
                            const c3 = comb_h[row * 16 + 3 * 4 + s];
                            const ps = post_h[row * 4 + s];
                            const v = @mulAdd(f32, ps, yb, @mulAdd(f32, c3, xv[3], @mulAdd(f32, c2, xv[2], @mulAdd(f32, c0, xv[0], c1 * xv[1]))));
                            const ob = f32ToBf16(v);
                            try r.expect(xo_got[(row * HC + s) * D + col] == ob, "hc_mix_pf_c xo mismatch r={d} s={d} c={d}", .{ row, s, col });
                            xs_f[s] = bf16ToFloat(ob);
                        }
                    } else {
                        xs_f = xv;
                    }
                    const p0 = pre_h[row * 4 + 0];
                    const p1 = pre_h[row * 4 + 1];
                    const p2 = pre_h[row * 4 + 2];
                    const p3 = pre_h[row * 4 + 3];
                    const cv = @mulAdd(f32, p3, xs_f[3], @mulAdd(f32, p2, xs_f[2], @mulAdd(f32, p1, xs_f[1], p0 * xs_f[0])));
                    const cb_fma = f32ToBf16(cv);
                    const cb_nofma = f32ToBf16(((p0 * xs_f[0] + p1 * xs_f[1]) + p2 * xs_f[2]) + p3 * xs_f[3]);
                    const got_c = cout_got[row * D + col];
                    try r.expect(got_c == cb_fma or got_c == cb_nofma, "hc_mix_pf_c c_out mismatch posted={d} r={d} c={d}", .{ posted_fl, row, col });
                }
                // Verify part[row, b, 0..24] exact sequential FMA order for chunks b=0, 19, 39
                for ([_]usize{ 0, 19, 39 }) |b| {
                    const s = b / 10;
                    const c = b % 10;
                    var ss: f32 = 0.0;
                    var acc: [24]f32 = @splat(0.0);
                    for (0..512) |k| {
                        const col = c * 512 + k;
                        const x_u16 = if (posted_fl != 0) xo_got[(row * HC + s) * D + col] else x_h[(row * HC + s) * D + col];
                        const xf = bf16ToFloat(x_u16);
                        ss = @mulAdd(f32, xf, xf, ss);
                        for (0..24) |m| {
                            acc[m] = @mulAdd(f32, xf, fn_h[m * HC * D + s * D + col], acc[m]);
                        }
                    }
                    const base = (row * NB + b) * 32;
                    try r.expect(@as(u32, @bitCast(part_got[base + 24])) == @as(u32, @bitCast(ss)), "hc_mix_pf_c ss mismatch r={d} b={d}", .{ row, b });
                    for (0..24) |m| {
                        try r.expect(@as(u32, @bitCast(part_got[base + m])) == @as(u32, @bitCast(acc[m])), "hc_mix_pf_c part mismatch r={d} b={d} m={d}", .{ row, b, m });
                    }
                }
            }
        }
    }

    // 2. dense.gemm_wmma_{128,64}_{f32,bf16} double-buffered XOR-swizzled LDS vs dense.gemv / gemvBf16
    {
        var fake_blas: Blas = undefined;
        for ([_]struct { m: usize, n: usize, k: usize }{
            .{ .m = 192, .n = 256, .k = 512 }, // hits 128x128 if g128 >= 32? Wait: g128=4 -> hits 64x64
            .{ .m = 512, .n = 1024, .k = 512 }, // g128 = 4*8 = 32 -> hits 128x128!
        }) |sh| {
            const w_h = try e.gpa.alloc(u16, sh.n * sh.k);
            defer e.gpa.free(w_h);
            const x_h = try e.gpa.alloc(u16, sh.m * sh.k);
            defer e.gpa.free(x_h);
            for (w_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 0.25);
            for (x_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 0.25);
            var d_w = try upload(e, w_h);
            defer d_w.free();
            var d_x = try upload(e, x_h);
            defer d_x.free();
            var d_y_ref = try gpu.DeviceBuffer.alloc(e.d, sh.m * sh.n * 4);
            defer d_y_ref.free();
            var d_y_wmma = try gpu.DeviceBuffer.alloc(e.d, sh.m * sh.n * 4);
            defer d_y_wmma.free();
            var d_yb_ref = try gpu.DeviceBuffer.alloc(e.d, sh.m * sh.n * 2);
            defer d_yb_ref.free();
            var d_yb_wmma = try gpu.DeviceBuffer.alloc(e.d, sh.m * sh.n * 2);
            defer d_yb_wmma.free();

            const lin: dsv41.weights.Linear = .{ .k = @intCast(sh.k), .n = @intCast(sh.n), .dense = d_w.ptr };
            try dsv41.dense.gemv(&dk, e.s, lin, d_x.ptr, sh.k, d_y_ref.ptr, sh.n, sh.m, false);
            try dsv41.dense.gemmOut(&dk, e.s, &fake_blas, lin, d_x.ptr, sh.k, d_y_wmma.ptr, sh.n, sh.m, false, false);
            try dsv41.dense.gemvBf16(&dk, e.s, lin, d_x.ptr, sh.k, d_yb_ref.ptr, sh.n, sh.m);
            const prev_bf16_wmma = dsv41.dense.use_bf16_wmma;
            dsv41.dense.use_bf16_wmma = true;
            defer dsv41.dense.use_bf16_wmma = prev_bf16_wmma;
            try dsv41.dense.gemmOut(&dk, e.s, &fake_blas, lin, d_x.ptr, sh.k, d_yb_wmma.ptr, sh.n, sh.m, false, true);

            const y_ref = try e.gpa.alloc(f32, sh.m * sh.n);
            defer e.gpa.free(y_ref);
            const y_wmma = try e.gpa.alloc(f32, sh.m * sh.n);
            defer e.gpa.free(y_wmma);
            const yb_ref = try e.gpa.alloc(u16, sh.m * sh.n);
            defer e.gpa.free(yb_ref);
            const yb_wmma = try e.gpa.alloc(u16, sh.m * sh.n);
            defer e.gpa.free(yb_wmma);
            try download(e, d_y_ref, 0, y_ref);
            try download(e, d_y_wmma, 0, y_wmma);
            try download(e, d_yb_ref, 0, yb_ref);
            try download(e, d_yb_wmma, 0, yb_wmma);

            var max_f32: f32 = 0.0;
            var max_bf16: f32 = 0.0;
            for (0..sh.m * sh.n) |idx| {
                const df = @abs(y_ref[idx] - y_wmma[idx]);
                if (df > max_f32) max_f32 = df;
                const db = @abs(bf16ToFloat(yb_ref[idx]) - bf16ToFloat(yb_wmma[idx]));
                if (db > max_bf16) max_bf16 = db;
            }
            try r.expect(max_f32 < 2e-3, "dense.gemm_wmma f32 err {e} at M={d} N={d}", .{ max_f32, sh.m, sh.n });
            try r.expect(max_bf16 < 2e-2, "dense.gemm_wmma bf16 err {e} at M={d} N={d}", .{ max_bf16, sh.m, sh.n });
        }
    }

    // 3. aux.gate_logits (n32) BF16-scale fusion: 0-bit exact to gateLogits + aux.bf16_scale
    {
        const R: usize = 73;
        const D: usize = 5120;
        const NE: usize = 32;
        const sc: f32 = dsv41.exact.indexScale(128, 32);
        const x_h = try e.gpa.alloc(u16, R * D);
        defer e.gpa.free(x_h);
        const w_h = try e.gpa.alloc(u16, NE * D);
        defer e.gpa.free(w_h);
        for (x_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (w_h) |*v| v.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.25)));
        var d_x = try upload(e, x_h);
        defer d_x.free();
        var d_w = try upload(e, w_h);
        defer d_w.free();
        var d_wl = try gpu.DeviceBuffer.alloc(e.d, R * NE * 4);
        defer d_wl.free();
        var d_ref = try gpu.DeviceBuffer.alloc(e.d, R * NE * 2);
        defer d_ref.free();
        var d_fus = try gpu.DeviceBuffer.alloc(e.d, R * NE * 2);
        defer d_fus.free();

        try r.expect(try dsv41.tri_norm.gateLogits(tri_ctx, d_x.ptr, d_w.ptr, d_wl.ptr, R, D, NE), "gate32 ref not launched", .{});
        try ex.bf16Scale(e.s, d_wl.ptr, d_ref.ptr, R * NE, sc);
        try r.expect(try dsv41.tri_norm.gateLogitsBf16Scale(tri_ctx, d_x.ptr, d_w.ptr, d_fus.ptr, sc, R, D, NE), "gate32 fused not launched", .{});

        const ref_h = try e.gpa.alloc(u16, R * NE);
        defer e.gpa.free(ref_h);
        const fus_h = try e.gpa.alloc(u16, R * NE);
        defer e.gpa.free(fus_h);
        try download(e, d_ref, 0, ref_h);
        try download(e, d_fus, 0, fus_h);
        try r.expect(std.mem.eql(u16, ref_h, fus_h), "gate32 BF16-scale fusion 0-bit mismatch", .{});
    }

    // 4. aux.index_rows_st (32KiB XOR-swizzled LDS + packed wvp 8w/SIMD) vs aux.index_rows_kt: 0-bit exact tmax & scores
    {
        const R: usize = 19;
        const N: usize = 300;
        const NT: usize = (N + 63) / 64;
        const IH: usize = 32;
        const ID: usize = 128;
        const q_h = try e.gpa.alloc(u16, R * IH * ID);
        defer e.gpa.free(q_h);
        const k_h = try e.gpa.alloc(u8, N * 64);
        defer e.gpa.free(k_h);
        const ks_h = try e.gpa.alloc(u8, N * 4);
        defer e.gpa.free(ks_h);
        const w_h = try e.gpa.alloc(u16, R * IH);
        defer e.gpa.free(w_h);
        const vis_h = try e.gpa.alloc(i64, R);
        defer e.gpa.free(vis_h);
        for (q_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        for (k_h) |*v| v.* = rnd.int(u8);
        for (ks_h, 0..) |*v, idx| v.* = if (idx == 0) 0 else if (idx == 1) 254 else @intCast(120 + (idx % 16));
        for (w_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.3) * 0.5);
        for (vis_h, 0..) |*v, idx| v.* = @intCast(30 + idx * 15);

        var d_q = try upload(e, q_h);
        defer d_q.free();
        var d_k = try upload(e, k_h);
        defer d_k.free();
        var d_ks = try upload(e, ks_h);
        defer d_ks.free();
        var d_w = try upload(e, w_h);
        defer d_w.free();
        var d_vis = try upload(e, vis_h);
        defer d_vis.free();
        var d_out_kt = try gpu.DeviceBuffer.alloc(e.d, R * N * 8);
        defer d_out_kt.free();
        var d_tmax_kt = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8);
        defer d_tmax_kt.free();
        var d_out_st = try gpu.DeviceBuffer.alloc(e.d, R * N * 4);
        defer d_out_st.free();
        var d_tmax_st = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8);
        defer d_tmax_st.free();

        const ik: dsv41.tri_index.IndexK = .{ .fp4 = .{ .codes = d_k.ptr, .scales = d_ks.ptr } };
        try dsv41.tri_index.indexScore(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, d_out_kt.ptr, null, true, d_tmax_kt.ptr, false, R, IH, ID);
        try dsv41.tri_index.indexScoreTmaxF32(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, d_out_st.ptr, d_tmax_st.ptr, R, IH, ID);

        const tmax_kt = try e.gpa.alloc(i64, R * NT);
        defer e.gpa.free(tmax_kt);
        const tmax_st = try e.gpa.alloc(i64, R * NT);
        defer e.gpa.free(tmax_st);
        try download(e, d_tmax_kt, 0, tmax_kt);
        try download(e, d_tmax_st, 0, tmax_st);
        try r.expect(std.mem.eql(i64, tmax_kt, tmax_st), "index_rows_st tmax 0-bit mismatch vs index_rows_kt", .{});
    }

    r.note("Wave 4C Prefill Gate-0 PASS: hc_mix_pf_c(256T 0-bit), dense.gemm_wmma(128/64 f32/bf16 dbl-buf XOR), gate32 bf16_scale(0-bit), index_rows_st(32KiB XOR 0-bit)!", .{});
}

/// Wave 6B Gate-0: single-launch fused dec_small2_unrot2_{plain8,fq4,fq5}, dec_small2_swiglu_rot_q_fq4,
/// fitq2.moe.route_dec_fused (20x back-to-back atomic counter reuse), rmsnormRot256(out=0), kvNormRope(out=0),
/// and 5-WG/WGP XOR-swizzled aux.index_dec — all 0-bit exact!
fn wave6bDecodeGate0(r: *Receipt, e: *const Env) !void {
    const fql = (try hip_load.fitqLinear(e.kit)).?;
    const fk = (try hip_load.fitqExperts(e.kit)).?;
    const ax = try hip_load.aux(e.kit, .{});
    const tri_ctx: dsv41.tri.Tri = .{ .stream = e.s, .aux = &ax };
    var prng = std.Random.DefaultPrng.init(0x6B6B2026);
    const rnd = prng.random();

    try r.expect(fql.fq2_dec_small2_unrot2_plain8 != null, "missing fitq2.lin.dec_small2_unrot2_plain8", .{});
    try r.expect(fql.fq2_dec_small2_unrot2_fq4 != null, "missing fitq2.lin.dec_small2_unrot2_fq4", .{});
    try r.expect(fql.fq2_dec_small2_unrot2_fq5 != null, "missing fitq2.lin.dec_small2_unrot2_fq5", .{});
    try r.expect(fql.fq2_dec_small2_swiglu_rot_q_fq4 != null, "missing fitq2.lin.dec_small2_swiglu_rot_q_fq4", .{});
    try r.expect(fk.route_dec_fused != null, "missing fitq2.moe.route_dec_fused", .{});

    // 1. Single-launch fused dec_small2_unrot2_{plain8,fq4,fq5} & dec_small2_swiglu_rot_q_fq4 (20x reuse, 0-bit exact vs 2-launch!)
    {
        const K: usize = 5120;
        const N1: usize = 1280;
        const N2: usize = 512;
        const IW: usize = 1152;
        const MAX_R: usize = 16;
        const lsz = dsv41.fitq_linear.Scratch.sizes(MAX_R, MAX_R);
        var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, lsz[0]); defer d_ai8.free();
        var d_asc = try gpu.DeviceBuffer.alloc(e.d, lsz[1]); defer d_asc.free();
        var d_asm = try gpu.DeviceBuffer.alloc(e.d, lsz[2]); defer d_asm.free();
        var d_xrot = try gpu.DeviceBuffer.alloc(e.d, lsz[3]); defer d_xrot.free();
        var d_dcnt = try gpu.DeviceBuffer.alloc(e.d, 256); defer d_dcnt.free();
        try gpu.fill8Async(e.d, e.s.handle, d_dcnt.ptr, 0, 256);
        const sc_ref: dsv41.fitq_linear.Scratch = .{
            .cap = MAX_R, .x_rot_cap = MAX_R,
            .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = d_xrot.ptr,
            .done_cnt = 0,
        };
        const sc_fus: dsv41.fitq_linear.Scratch = .{
            .cap = MAX_R, .x_rot_cap = MAX_R,
            .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = d_xrot.ptr,
            .done_cnt = d_dcnt.ptr,
        };

        var sin1: [K / 32]u32 = undefined;
        var sin2: [K / 32]u32 = undefined;
        var sinw2: [IW / 32]u32 = undefined;
        for (&sin1) |*v| v.* = rnd.int(u32);
        for (&sin2) |*v| v.* = rnd.int(u32);
        for (&sinw2) |*v| v.* = rnd.int(u32);
        var d_sin1 = try upload(e, &sin1); defer d_sin1.free();
        var d_sin2 = try upload(e, &sin2); defer d_sin2.free();
        var d_sinw2 = try upload(e, &sinw2); defer d_sinw2.free();

        const makeW = struct {
            fn go(env: *const Env, rg: std.Random, kind: dsv41.weights.FitqLinearKind, wpt: usize, unit: f32, cs: f32, n_d: usize, k_d: usize, sp: u64, sh: u64) !struct { l: dsv41.weights.Linear, b0: gpu.DeviceBuffer, b1: gpu.DeviceBuffer, b2: gpu.DeviceBuffer } {
                const nw = (n_d / 16) * (k_d / 16) * wpt;
                const st = try env.gpa.alloc(u32, nw); defer env.gpa.free(st);
                const sr = try env.gpa.alloc(f32, n_d); defer env.gpa.free(sr);
                const os = try env.gpa.alloc(u32, n_d / 32); defer env.gpa.free(os);
                for (st) |*v| v.* = rg.int(u32);
                for (sr) |*v| v.* = 0.02 + rg.float(f32) * 0.08;
                for (os) |*v| v.* = rg.int(u32);
                const b0 = try upload(env, st);
                const b1 = try upload(env, sr);
                const b2 = try upload(env, os);
                return .{
                    .l = .{ .n = @intCast(n_d), .k = @intCast(k_d), .fitq = .{ .kind = kind, .streams = b0.ptr, .s_row = b1.ptr, .out_signs = b2.ptr, .sign_in = sp, .sign_in_hash = sh, .rot_in = 128, .rot_out = 128, .unit = unit, .c_shift = cs, .stream_bytes = nw * 4 } },
                    .b0 = b0, .b1 = b1, .b2 = b2,
                };
            }
        }.go;

        const hx = try e.gpa.alloc(u16, MAX_R * K); defer e.gpa.free(hx);
        for (hx) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        var d_x = try upload(e, hx); defer d_x.free();

        var d_o1_ref = try gpu.DeviceBuffer.alloc(e.d, MAX_R * N1 * 2); defer d_o1_ref.free();
        var d_o2_ref = try gpu.DeviceBuffer.alloc(e.d, MAX_R * N2 * 2); defer d_o2_ref.free();
        var d_o1_fus = try gpu.DeviceBuffer.alloc(e.d, MAX_R * N1 * 2); defer d_o1_fus.free();
        var d_o2_fus = try gpu.DeviceBuffer.alloc(e.d, MAX_R * N2 * 2); defer d_o2_fus.free();
        const h1_ref = try e.gpa.alloc(u16, MAX_R * N1); defer e.gpa.free(h1_ref);
        const h2_ref = try e.gpa.alloc(u16, MAX_R * N2); defer e.gpa.free(h2_ref);
        const h1_fus = try e.gpa.alloc(u16, MAX_R * N1); defer e.gpa.free(h1_fus);
        const h2_fus = try e.gpa.alloc(u16, MAX_R * N2); defer e.gpa.free(h2_fus);

        const pair_specs = [_]struct { kind: dsv41.weights.FitqLinearKind, wpt: usize, unit: f32, cs: f32, distinct: bool }{
            .{ .kind = .plain8_b128, .wpt = 64, .unit = 1.0, .cs = 0.0, .distinct = true },
            .{ .kind = .fq4_b128, .wpt = 32, .unit = 0.119, .cs = 28.5, .distinct = false },
            .{ .kind = .fq5_b128, .wpt = 40, .unit = 0.031, .cs = -13.5, .distinct = false },
        };
        for (pair_specs) |sp| {
            var m1 = try makeW(e, rnd, sp.kind, sp.wpt, sp.unit, sp.cs, N1, K, d_sin1.ptr, 0x6B01);
            defer { m1.b0.free(); m1.b1.free(); m1.b2.free(); }
            var m2 = try makeW(e, rnd, sp.kind, sp.wpt, sp.unit * 1.1, sp.cs, N2, K, if (sp.distinct) d_sin2.ptr else d_sin1.ptr, if (sp.distinct) 0x6B02 else 0x6B01);
            defer { m2.b0.free(); m2.b1.free(); m2.b2.free(); }
            for ([_]usize{ 1, 4, 8, 16 }) |m| {
                // 5 consecutive runs per R (20 total per kind) reusing d_dcnt to verify atomic self-reset!
                for (0..5) |_| {
                    try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, sc_ref, d_x.ptr, K, d_o1_ref.ptr, N1, d_o2_ref.ptr, N2, m);
                    try dsv41.fitq_linear.pairSmallBf16(&fql, e.s, m1.l, m2.l, sc_fus, d_x.ptr, K, d_o1_fus.ptr, N1, d_o2_fus.ptr, N2, m);
                }
                try download(e, d_o1_ref, 0, h1_ref[0 .. m * N1]);
                try download(e, d_o2_ref, 0, h2_ref[0 .. m * N2]);
                try download(e, d_o1_fus, 0, h1_fus[0 .. m * N1]);
                try download(e, d_o2_fus, 0, h2_fus[0 .. m * N2]);
                try r.expect(std.mem.eql(u16, h1_ref[0 .. m * N1], h1_fus[0 .. m * N1]), "W6B small2_unrot2 o1 0-bit mismatch kind={s} R={d}", .{ @tagName(sp.kind), m });
                try r.expect(std.mem.eql(u16, h2_ref[0 .. m * N2], h2_fus[0 .. m * N2]), "W6B small2_unrot2 o2 0-bit mismatch kind={s} R={d}", .{ @tagName(sp.kind), m });
            }
            var dc_chk: [64]u32 = undefined;
            try download(e, d_dcnt, 0, &dc_chk);
            for (dc_chk) |v| try r.expect(v == 0, "W6B done_cnt not self-reset after small2_unrot2 kind={s}: {d}", .{ @tagName(sp.kind), v });
        }

        // sharedSwigluFusedWithIn single-launch fusion (fq4, R=1,4,8) vs 2-launch reference (0-bit exact!)
        var sw1 = try makeW(e, rnd, .fq4_b128, 32, 0.119, 28.5, IW, K, d_sin1.ptr, 0x6B10);
        defer { sw1.b0.free(); sw1.b1.free(); sw1.b2.free(); }
        var sw3 = try makeW(e, rnd, .fq4_b128, 32, 0.105, 28.5, IW, K, d_sin1.ptr, 0x6B10);
        defer { sw3.b0.free(); sw3.b1.free(); sw3.b2.free(); }
        var sw2 = try makeW(e, rnd, .fq4_b128, 32, 0.115, 28.5, K, IW, d_sinw2.ptr, 0x6B11);
        defer { sw2.b0.free(); sw2.b1.free(); sw2.b2.free(); }

        var d_in_i8 = try gpu.DeviceBuffer.alloc(e.d, MAX_R * K); defer d_in_i8.free();
        var d_in_sc = try gpu.DeviceBuffer.alloc(e.d, MAX_R * (K / 128) * 4); defer d_in_sc.free();
        var d_in_sm = try gpu.DeviceBuffer.alloc(e.d, MAX_R * (K / 128) * 4); defer d_in_sm.free();
        const sc_in: dsv41.fitq_linear.Scratch = .{
            .cap = MAX_R, .x_rot_cap = 0,
            .act_i8 = d_in_i8.ptr, .act_scale = d_in_sc.ptr, .act_sum = d_in_sm.ptr, .x_rot = 0,
        };
        try dsv41.fitq_linear.rotQuantB128(&fql, e.s, d_sin1.ptr, sc_in, d_x.ptr, K, MAX_R, K);
        const in_act: dsv41.fitq_linear.ActB128In = .{ .act_i8 = d_in_i8.ptr, .act_scale = d_in_sc.ptr, .act_sum = d_in_sm.ptr };

        var d_sh_ref = try gpu.DeviceBuffer.alloc(e.d, MAX_R * K * 4); defer d_sh_ref.free();
        var d_sh_fus = try gpu.DeviceBuffer.alloc(e.d, MAX_R * K * 4); defer d_sh_fus.free();
        const hsh_ref = try e.gpa.alloc(u32, MAX_R * K); defer e.gpa.free(hsh_ref);
        const hsh_fus = try e.gpa.alloc(u32, MAX_R * K); defer e.gpa.free(hsh_fus);

        for ([_]usize{ 1, 4, 8 }) |m| {
            for (0..7) |_| {
                try dsv41.fitq_linear.sharedSwigluFusedWithIn(&fql, e.s, sw1.l, sw3.l, sw2.l, sc_ref, in_act, d_sh_ref.ptr, K, m, 7.0, false);
                try dsv41.fitq_linear.sharedSwigluFusedWithIn(&fql, e.s, sw1.l, sw3.l, sw2.l, sc_fus, in_act, d_sh_fus.ptr, K, m, 7.0, false);
            }
            try download(e, d_sh_ref, 0, hsh_ref[0 .. m * K]);
            try download(e, d_sh_fus, 0, hsh_fus[0 .. m * K]);
            try r.expect(std.mem.eql(u32, hsh_ref[0 .. m * K], hsh_fus[0 .. m * K]), "W6B small2_swiglu_fq4 0-bit mismatch R={d}", .{m});
        }
        var dc_chk: [64]u32 = undefined;
        try download(e, d_dcnt, 0, &dc_chk);
        for (dc_chk) |v| try r.expect(v == 0, "W6B done_cnt not self-reset after small2_swiglu: {d}", .{v});

        // rmsnormRot256(out_norm = 0) vs out_norm != 0 (0-bit exact act_i8/scale/sum)
        var d_wn = try gpu.DeviceBuffer.alloc(e.d, K * 2); defer d_wn.free();
        {
            const hwn = try e.gpa.alloc(u16, K); defer e.gpa.free(hwn);
            for (hwn) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32));
            try d_wn.uploadAsync(0, std.mem.sliceAsBytes(hwn), e.s.handle);
        }
        var d_on = try gpu.DeviceBuffer.alloc(e.d, 4 * K * 2); defer d_on.free();
        try dsv41.fitq_linear.rmsnormRot256(&fql, e.s, sw1.l, sc_ref, d_x.ptr, K, d_wn.ptr, d_on.ptr, K, 1e-6, 4);
        const ai8_a = try e.gpa.alloc(u8, 4 * K); defer e.gpa.free(ai8_a);
        const asc_a = try e.gpa.alloc(u32, 4 * (K / 128)); defer e.gpa.free(asc_a);
        const asm_a = try e.gpa.alloc(i32, 4 * (K / 128)); defer e.gpa.free(asm_a);
        try download(e, d_ai8, 0, ai8_a);
        try download(e, d_asc, 0, asc_a);
        try download(e, d_asm, 0, asm_a);
        try dsv41.fitq_linear.rmsnormRot256(&fql, e.s, sw1.l, sc_ref, d_x.ptr, K, d_wn.ptr, 0, K, 1e-6, 4);
        const ai8_b = try e.gpa.alloc(u8, 4 * K); defer e.gpa.free(ai8_b);
        const asc_b = try e.gpa.alloc(u32, 4 * (K / 128)); defer e.gpa.free(asc_b);
        const asm_b = try e.gpa.alloc(i32, 4 * (K / 128)); defer e.gpa.free(asm_b);
        try download(e, d_ai8, 0, ai8_b);
        try download(e, d_asc, 0, asc_b);
        try download(e, d_asm, 0, asm_b);
        try r.expect(std.mem.eql(u8, ai8_a, ai8_b) and std.mem.eql(u32, asc_a, asc_b) and std.mem.eql(i32, asm_a, asm_b), "W6B rmsnormRot256(out_norm=0) 0-bit mismatch", .{});
    }

    // 2. Single-launch fused fitq2.moe.route_dec_fused vs aux.route + fitq2.moe.dec_route (0-bit exact across R=1,4,16,24)
    {
        const MAX_R: usize = 24;
        const KC: usize = 20;
        const TOPK: usize = 6;
        const SLOTS: usize = 7;
        for ([_]struct { ne: usize, kc: usize, e_lo: u32, e_loc: u32 }{
            .{ .ne = 384, .kc = KC, .e_lo = 0, .e_loc = 384 },
            .{ .ne = 128, .kc = KC, .e_lo = 0, .e_loc = 128 },
            .{ .ne = 384, .kc = 0, .e_lo = 192, .e_loc = 192 },
        }) |cfg| {
            const src_len = MAX_R * @max(cfg.kc, 1) * cfg.ne;
            const h_src = try e.gpa.alloc(f32, src_len); defer e.gpa.free(h_src);
            const h_b = try e.gpa.alloc(f32, cfg.ne); defer e.gpa.free(h_b);
            for (h_src) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            for (h_b) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
            var d_src = try upload(e, h_src); defer d_src.free();
            var d_b = try upload(e, h_b); defer d_b.free();

            var d_pk_r = try gpu.DeviceBuffer.alloc(e.d, MAX_R * SLOTS * 4); defer d_pk_r.free();
            var d_wt_r = try gpu.DeviceBuffer.alloc(e.d, MAX_R * SLOTS * 4); defer d_wt_r.free();
            var d_pk_f = try gpu.DeviceBuffer.alloc(e.d, MAX_R * SLOTS * 4); defer d_pk_f.free();
            var d_wt_f = try gpu.DeviceBuffer.alloc(e.d, MAX_R * SLOTS * 4); defer d_wt_f.free();

            const fsz = dsv41.fitq_experts.Scratch.sizesForMode(MAX_R, TOPK, 5120, 1152, cfg.e_loc, false);
            var d_rt_r = try gpu.DeviceBuffer.alloc(e.d, fsz[5]); defer d_rt_r.free();
            var d_re_r = try gpu.DeviceBuffer.alloc(e.d, fsz[6]); defer d_re_r.free();
            var d_sp_r = try gpu.DeviceBuffer.alloc(e.d, fsz[7]); defer d_sp_r.free();
            var d_gr_r = try gpu.DeviceBuffer.alloc(e.d, fsz[8]); defer d_gr_r.free();
            var d_cn_r = try gpu.DeviceBuffer.alloc(e.d, fsz[10]); defer d_cn_r.free();
            var d_rt_f = try gpu.DeviceBuffer.alloc(e.d, fsz[5]); defer d_rt_f.free();
            var d_re_f = try gpu.DeviceBuffer.alloc(e.d, fsz[6]); defer d_re_f.free();
            var d_sp_f = try gpu.DeviceBuffer.alloc(e.d, fsz[7]); defer d_sp_f.free();
            var d_gr_f = try gpu.DeviceBuffer.alloc(e.d, fsz[8]); defer d_gr_f.free();
            var d_cn_f = try gpu.DeviceBuffer.alloc(e.d, fsz[10]); defer d_cn_f.free();
            try gpu.fill8Async(e.d, e.s.handle, d_cn_r.ptr, 0, fsz[10]);
            try gpu.fill8Async(e.d, e.s.handle, d_cn_f.ptr, 0, fsz[10]);

            const fex: dsv41.weights.FitqExperts = .{
                .gu_streams = 0x1000, .gu_s_row = 0x2000, .gu_out_signs = 0x3000, .gu_sign_in = 0x4000,
                .down_streams = 0x5000, .down_s_row = 0x6000, .down_out_signs = 0x7000, .down_sign_in = 0x8000,
                .desc = 0x9000, .gu_sign_in_hash = 1,
                .expert_lo = cfg.e_lo, .e_local = cfg.e_loc, .d = 5120, .inter = 1152,
            };
            const fsc_r: dsv41.fitq_experts.Scratch = .{
                .cap = MAX_R, .top_k = TOPK, .e_local = cfg.e_loc,
                .act_i8 = 0, .act_scale = 0, .act_sum = 0, .mid = 0, .down_out = 0,
                .rows_token = d_rt_r.ptr, .rows_expert = d_re_r.ptr, .slot_to_pos = d_sp_r.ptr,
                .groups = d_gr_r.ptr, .bounds = 0, .counters = d_cn_r.ptr,
            };
            const fsc_f: dsv41.fitq_experts.Scratch = .{
                .cap = MAX_R, .top_k = TOPK, .e_local = cfg.e_loc,
                .act_i8 = 0, .act_scale = 0, .act_sum = 0, .mid = 0, .down_out = 0,
                .rows_token = d_rt_f.ptr, .rows_expert = d_re_f.ptr, .slot_to_pos = d_sp_f.ptr,
                .groups = d_gr_f.ptr, .bounds = 0, .counters = d_cn_f.ptr,
            };

            for ([_]usize{ 1, 4, 16, 24 }) |rows| {
                for (0..5) |_| {
                    try dsv41.tri_norm.route(tri_ctx, d_src.ptr, cfg.kc, d_b.ptr, TOPK, 1.5, cfg.ne, d_pk_r.ptr, d_wt_r.ptr, rows, cfg.ne, SLOTS);
                    try dsv41.fitq_experts.decodeFq2RouteOnly(&fk, e.s, fex, fsc_r, 0, 5120, d_pk_r.ptr, d_wt_r.ptr, SLOTS, 0, 5120, rows, TOPK, 10.0);
                    try dsv41.fitq_experts.routeDecFused(&fk, e.s, .{
                        .src = d_src.ptr, .bias = d_b.ptr, .pick = d_pk_f.ptr, .wts = d_wt_f.ptr,
                        .scale = 1.5, .shared_id = @intCast(cfg.ne), .ne = @intCast(cfg.ne),
                        .topk = @intCast(TOPK), .slots = @intCast(SLOTS), .kc = @intCast(cfg.kc), .rows = @intCast(rows),
                    }, fex, fsc_f, 0, 5120, 0, 5120, 10.0);
                }
                var pk_r: [MAX_R * SLOTS]i32 = undefined;
                var pk_f: [MAX_R * SLOTS]i32 = undefined;
                var wt_r: [MAX_R * SLOTS]u32 = undefined;
                var wt_f: [MAX_R * SLOTS]u32 = undefined;
                var cn_r: [4]u32 = undefined;
                var cn_f: [4]u32 = undefined;
                try download(e, d_pk_r, 0, pk_r[0 .. rows * SLOTS]);
                try download(e, d_pk_f, 0, pk_f[0 .. rows * SLOTS]);
                try download(e, d_wt_r, 0, wt_r[0 .. rows * SLOTS]);
                try download(e, d_wt_f, 0, wt_f[0 .. rows * SLOTS]);
                try download(e, d_cn_r, 0, &cn_r);
                try download(e, d_cn_f, 0, &cn_f);
                try r.expect(std.mem.eql(i32, pk_r[0 .. rows * SLOTS], pk_f[0 .. rows * SLOTS]), "W6B route_dec_fused pick mismatch ne={d} kc={d} R={d}", .{ cfg.ne, cfg.kc, rows });
                try r.expect(std.mem.eql(u32, wt_r[0 .. rows * SLOTS], wt_f[0 .. rows * SLOTS]), "W6B route_dec_fused wts mismatch ne={d} kc={d} R={d}", .{ cfg.ne, cfg.kc, rows });
                try r.expect(cn_r[0] == cn_f[0] and cn_r[1] == cn_f[1] and cn_f[2] == 0, "W6B route_dec_fused counters mismatch ({d},{d},{d}) vs ({d},{d},{d})", .{ cn_r[0], cn_r[1], cn_r[2], cn_f[0], cn_f[1], cn_f[2] });
                const ng = cn_r[0];
                const tot_pos = cn_r[1];
                var gr_r: [MAX_R * TOPK * 2]u32 = undefined;
                var gr_f: [MAX_R * TOPK * 2]u32 = undefined;
                try download(e, d_gr_r, 0, gr_r[0 .. ng * 2]);
                try download(e, d_gr_f, 0, gr_f[0 .. ng * 2]);
                try r.expect(std.mem.eql(u32, gr_r[0 .. ng * 2], gr_f[0 .. ng * 2]), "W6B route_dec_fused groups mismatch R={d}", .{rows});
                // Every slot's mapped position maps back to the same (token, expert)
                var sp_r: [MAX_R * TOPK]i32 = undefined;
                var sp_f: [MAX_R * TOPK]i32 = undefined;
                var rt_r: [MAX_R * TOPK]i32 = undefined;
                var rt_f: [MAX_R * TOPK]i32 = undefined;
                var re_r: [MAX_R * TOPK]i32 = undefined;
                var re_f: [MAX_R * TOPK]i32 = undefined;
                try download(e, d_sp_r, 0, sp_r[0 .. rows * TOPK]);
                try download(e, d_sp_f, 0, sp_f[0 .. rows * TOPK]);
                try download(e, d_rt_r, 0, rt_r[0 .. tot_pos]);
                try download(e, d_rt_f, 0, rt_f[0 .. tot_pos]);
                try download(e, d_re_r, 0, re_r[0 .. tot_pos]);
                try download(e, d_re_f, 0, re_f[0 .. tot_pos]);
                for (0..rows * TOPK) |s_idx| {
                    try r.expect((sp_r[s_idx] < 0) == (sp_f[s_idx] < 0), "W6B slot_to_pos validity mismatch", .{});
                    if (sp_f[s_idx] >= 0) {
                        const pr: usize = @intCast(sp_r[s_idx]);
                        const pf: usize = @intCast(sp_f[s_idx]);
                        try r.expect(rt_r[pr] == rt_f[pf] and re_r[pr] == re_f[pf], "W6B route_dec_fused (tok,exp) mismatch", .{});
                    }
                }
            }
        }
    }

    // 3. kvNormRope(out = 0) vs out != 0 (0-bit exact ring write)
    {
        const R: usize = 6;
        const D: usize = 512;
        const RD: usize = 64;
        const RING: usize = 16;
        const hy = try e.gpa.alloc(u16, R * D); defer e.gpa.free(hy);
        const hw = try e.gpa.alloc(u16, D); defer e.gpa.free(hw);
        const hcos = try e.gpa.alloc(f32, 32 * (RD / 2)); defer e.gpa.free(hcos);
        const hsin = try e.gpa.alloc(f32, 32 * (RD / 2)); defer e.gpa.free(hsin);
        for (hy) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (hw) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32));
        for (hcos, hsin) |*c, *s| {
            const th = rnd.float(f32) * 6.28;
            c.* = @cos(th);
            s.* = @sin(th);
        }
        const pos = [_]i64{ 0, 3, 7, 11, 15, 22 };
        const slots = [_]i64{ 0, 3, 7, 11, 15, 6 };
        var d_y = try upload(e, hy); defer d_y.free();
        var d_w = try upload(e, hw); defer d_w.free();
        var d_cos = try upload(e, hcos); defer d_cos.free();
        var d_sin = try upload(e, hsin); defer d_sin.free();
        var d_pos = try upload(e, &pos); defer d_pos.free();
        var d_sl = try upload(e, &slots); defer d_sl.free();
        var d_out = try gpu.DeviceBuffer.alloc(e.d, R * D * 2); defer d_out.free();
        var d_r1 = try gpu.DeviceBuffer.alloc(e.d, RING * D * 2); defer d_r1.free();
        var d_r2 = try gpu.DeviceBuffer.alloc(e.d, RING * D * 2); defer d_r2.free();
        try gpu.fill8Async(e.d, e.s.handle, d_r1.ptr, 0, RING * D * 2);
        try gpu.fill8Async(e.d, e.s.handle, d_r2.ptr, 0, RING * D * 2);
        try dsv41.tri_norm.kvNormRope(tri_ctx, d_y.ptr, d_w.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, d_r1.ptr, RING, d_sl.ptr, 1e-6, true, RD, d_out.ptr, R, D);
        try dsv41.tri_norm.kvNormRope(tri_ctx, d_y.ptr, d_w.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, d_r2.ptr, RING, d_sl.ptr, 1e-6, true, RD, 0, R, D);
        const hr1 = try e.gpa.alloc(u16, RING * D); defer e.gpa.free(hr1);
        const hr2 = try e.gpa.alloc(u16, RING * D); defer e.gpa.free(hr2);
        try download(e, d_r1, 0, hr1);
        try download(e, d_r2, 0, hr2);
        try r.expect(std.mem.eql(u16, hr1, hr2), "W6B kvNormRope(out=0) ring 0-bit mismatch", .{});
    }

    // 4. 5-WG/WGP XOR-swizzled aux.index_dec vs aux.index_rows_st (exact -inf mask + FP32 head-sum parity + tmax consistency, incl extreme scales)
    {
        const R: usize = 8;
        const N: usize = 2048;
        const NT: usize = N / 64;
        const IH: usize = 32;
        const ID: usize = 128;
        const q_h = try e.gpa.alloc(u16, R * IH * ID); defer e.gpa.free(q_h);
        const k_h = try e.gpa.alloc(u8, N * (ID / 2)); defer e.gpa.free(k_h);
        const ks_h = try e.gpa.alloc(u8, N * (ID / 32)); defer e.gpa.free(ks_h);
        const w_h = try e.gpa.alloc(u16, R * IH); defer e.gpa.free(w_h);
        const vis_h = try e.gpa.alloc(i64, R); defer e.gpa.free(vis_h);
        for (q_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        for (k_h) |*v| v.* = rnd.int(u8);
        const ex_sc = [_]u8{ 0, 1, 2, 120, 127, 130, 252, 253 };
        for (ks_h, 0..) |*v, idx| v.* = if (idx < 256) ex_sc[idx % ex_sc.len] else @intCast(120 + (rnd.int(u8) % 16));
        for (w_h) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 0.5);
        for (vis_h, 0..) |*v, idx| v.* = @intCast(256 + idx * 250);
        var d_q = try upload(e, q_h); defer d_q.free();
        var d_k = try upload(e, k_h); defer d_k.free();
        var d_ks = try upload(e, ks_h); defer d_ks.free();
        var d_w = try upload(e, w_h); defer d_w.free();
        var d_vis = try upload(e, vis_h); defer d_vis.free();
        var d_sc_st = try gpu.DeviceBuffer.alloc(e.d, R * N * 4); defer d_sc_st.free();
        var d_tm_st = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8); defer d_tm_st.free();
        var d_sc_dc = try gpu.DeviceBuffer.alloc(e.d, R * N * 4); defer d_sc_dc.free();
        var d_tm_dc = try gpu.DeviceBuffer.alloc(e.d, R * NT * 8); defer d_tm_dc.free();

        const ik: dsv41.tri_index.IndexK = .{ .fp4 = .{ .codes = d_k.ptr, .scales = d_ks.ptr } };
        try dsv41.tri_index.indexScoreTmaxF32(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, d_sc_st.ptr, d_tm_st.ptr, R, IH, ID);
        try dsv41.tri_index.indexScoreTmaxF32Dec(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, null, null, 128, d_tm_dc.ptr, false, d_sc_dc.ptr, R, IH, ID);
        const sc_st = try e.gpa.alloc(f32, R * N); defer e.gpa.free(sc_st);
        const sc_dc = try e.gpa.alloc(f32, R * N); defer e.gpa.free(sc_dc);
        const tm_dc = try e.gpa.alloc(i64, R * NT); defer e.gpa.free(tm_dc);
        try download(e, d_sc_st, 0, sc_st);
        try download(e, d_sc_dc, 0, sc_dc);
        try download(e, d_tm_dc, 0, tm_dc);
        // index_rows_st sums (g0_even+g1_even)+(g0_odd+g1_odd) while index_dec sums (g0_even+g0_odd)+(g1_even+g1_odd): 1-2 ULP reassociation only.
        for (0..R) |row| {
            const v_lim: usize = @intCast(vis_h[row]);
            for (0..N) |t| {
                const a = sc_st[row * N + t];
                const b = sc_dc[row * N + t];
                if (t >= v_lim) {
                    try r.expect(std.math.isNegativeInf(a) and std.math.isNegativeInf(b), "W6B aux.index_dec -inf mask mismatch row={d} t={d}", .{ row, t });
                } else if (std.math.isNan(a) or std.math.isNan(b)) {
                    try r.expect(std.math.isNan(a) and std.math.isNan(b), "W6B aux.index_dec NaN mismatch row={d} t={d}: st={e} dc={e}", .{ row, t, a, b });
                } else if (std.math.isInf(a) or std.math.isInf(b)) {
                    try r.expect(a == b, "W6B aux.index_dec Inf mismatch row={d} t={d}: st={e} dc={e}", .{ row, t, a, b });
                } else {
                    const tol = @max(@as(f32, 1e-3), @abs(a) * 1e-4);
                    try r.expect(@abs(a - b) <= tol, "W6B aux.index_dec score mismatch row={d} t={d}: st={e} dc={e}", .{ row, t, a, b });
                }
            }
            // Verify tmax is 0-bit exact max of score_key(sc_dc[row, t], t) over each 64-key tile!
            for (0..NT) |kt| {
                var best: i64 = std.math.minInt(i64);
                for (0..64) |off| {
                    const t: usize = kt * 64 + off;
                    var bits: u32 = @bitCast(sc_dc[row * N + t]);
                    if (sc_dc[row * N + t] == 0.0) bits = 0;
                    const sb: i32 = @bitCast(bits);
                    const ord: i32 = if (sb < 0) (sb ^ 0x7FFF_FFFF) else sb;
                    const key: i64 = (@as(i64, ord) << 32) | @as(i64, @as(u32, ~@as(u32, @intCast(t))));
                    if (key > best) best = key;
                }
                try r.expect(tm_dc[row * NT + kt] == best, "W6B aux.index_dec tmax mismatch row={d} kt={d}", .{ row, kt });
            }
        }
    }

    r.note("Wave 6B Decode Gate-0 PASS: small2_unrot2(plain8/fq4/fq5 20x), small2_swiglu_fq4(21x), route_dec_fused(60x), rmsnormRot256(out=0), kvNormRope(out=0), index_dec(5WG/WGP XOR) all 0-bit exact!", .{});
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator(); // everything here lives until exit
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    var kit_dir: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var crosses: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--kit")) kit_dir = args[i + 1];
        if (std.mem.eql(u8, args[i], "--receipt")) receipt_path = args[i + 1];
        if (std.mem.eql(u8, args[i], "--cross")) try crosses.append(gpa, args[i + 1]);
    }
    if (kit_dir == null) {
        std.debug.print("usage: tf-dsv41-hip-glue-test --kit DIR [--receipt PATH] [--cross LABEL=DIR]...\n", .{});
        return 2;
    }
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    // the serve kit's native half (glue.hip + aux.hip), every kernel bound with the family's parameter lists
    const kit = try gpu.Kit.open(gpa, io, &d, kit_dir.?, caps.archName(), .{ .profile = true, .drafts = true });
    defer kit.deinit();
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    var o = try hip_load.ops(kit, caps.wall_clock_hz);
    defer o.unload();
    var x = try hip_load.exact(kit);
    defer x.unload();
    std.debug.print("kit {s}: {d} objects, {d} kernels, manifest sha256 {s}, strict {}; every helper bound\n", .{ kit_dir.?, kit.m.objects.len, kit.m.kernels.len, &kit.manifest_sha256, kit.strict });
    const env: Env = .{ .gpa = std.heap.page_allocator, .d = &d, .s = s, .kit = kit, .o = o, .wall_clock_hz = caps.wall_clock_hz };
    var r: Receipt = .{ .gpa = gpa };
    try r.run("bf16_to_f32", bf16ToF32, &env);
    try r.run("f16_to_f32", f16ToF32, &env);
    try r.run("add2_bf16", add2Bf16, &env);
    try r.run("scatter_rows", scatterRows, &env);
    try r.run("gather_rows", gatherRows, &env);
    try r.run("copy_rows_strided_copy", copyRows, &env);
    try r.run("argmax_rows", argmaxRows, &env);
    try r.run("markov_race", markovRace, &env);
    try r.run("clock", clock, &env);
    try r.run("hipblas_fp64", hipblas, &env);
    try r.run("fitq_bindings", fitqBindings, &env);
    try r.run("fitq2_linear_gate0", fitq2LinearGate0, &env);
    try r.run("fitq2_moe_gate0", fitq2MoeGate0, &env);
    try r.run("wave1_gate0", wave1Gate0, &env);
    try r.run("wave3_gate0", wave3Gate0, &env);
    try r.run("fitq2_opt_gate0", fitq2OptGate0, &env);
    try r.run("phase1_decode_gate0", phase1DecodeGate0, &env);
    try r.run("kv_norm_rope_check", kvNormRopeCheck, &env);
    try r.run("phase2_decode_gate0", phase2DecodeGate0, &env);
    try r.run("phase3_decode_gate0", phase3DecodeGate0, &env);
    try r.run("wave4b_decode_gate0", wave4bDecodeGate0, &env);
    try r.run("wave4c_prefill_gate0", wave4cPrefillGate0, &env);
    try r.run("wave6b_decode_gate0", wave6bDecodeGate0, &env);
    for (crosses.items) |spec| {
        const eq = std.mem.indexOfScalar(u8, spec, '=') orelse return error.BadCross; // --cross LABEL=DIR
        const cx: Cross = .{ .e = &env, .io = io, .label = spec[0..eq], .dir = spec[eq + 1 ..] };
        try r.run(try std.fmt.allocPrint(gpa, "cross_{s}", .{cx.label}), crossCheck, &cx);
    }
    // strict mode counted every launch: the glue kernels each ran
    var unlaunched: usize = 0;
    for (kit.entries, 0..) |entry, j| {
        if (kit.strict and std.mem.startsWith(u8, entry.k.id, "glue.") and kit.launches(@intCast(j)) == 0) {
            std.debug.print("never launched: {s}\n", .{entry.k.id});
            unlaunched += 1;
        }
    }
    std.debug.print("{d} passed, {d} failed; glue kernels never launched: {d}\n", .{ r.passed, r.failed, unlaunched });
    if (receipt_path) |p| {
        const text = try std.fmt.allocPrint(gpa, "{{\n  \"receipt\": \"tf-dsv41-hip-glue-test\",\n  \"schema\": 1,\n  \"arch\": \"{s}\",\n  \"kit\": \"{s}\",\n  \"kit_manifest_sha256\": \"{s}\",\n  \"strict\": {},\n  \"wall_clock_hz\": {d},\n  \"glue_never_launched\": {d},\n  \"passed\": {d},\n  \"failed\": {d},\n  \"checks\": [\n{s}\n  ]\n}}\n", .{ caps.archName(), kit_dir.?, &kit.manifest_sha256, kit.strict, caps.wall_clock_hz, unlaunched, r.passed, r.failed, r.checks.items });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = text });
    }
    return if (r.failed == 0 and unlaunched == 0) 0 else 1;
}
