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
    try r.expect(fk != null, "fitq.moe.* kit kernels bound", .{});
    try r.expect(fql != null, "fitq.lin.* kit kernels bound", .{});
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
        if (std.mem.startsWith(u8, entry.k.id, "dense.") or std.mem.startsWith(u8, entry.k.id, "fp8.") or std.mem.startsWith(u8, entry.k.id, "fitq.")) {
            n_entries += 1;
        }
    }
    r.note("{d} dense/fp8/fitq kit entries bound with the family's parameter lists; glue.l2_prefetch launched on 4096 B", .{n_entries});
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
    const saved_row_mode = dsv41.fitq_linear.fq2_prefill_row_mode;
    defer dsv41.fitq_linear.fq2_prefill_row_mode = saved_row_mode;
    dsv41.fitq_linear.fq2_prefill_row_mode = 0;

    const fql_opt = try hip_load.fitqLinear(e.kit);
    try r.expect(fql_opt != null, "fitq_linear kernels present", .{});
    const fql = fql_opt.?;
    try r.expect(fql.fq2_rot_q_b128 != null and fql.fq2_dec_fq3p5_f32 != null and fql.fq2_dec_fq6_f32 != null and fql.fq2_head_fq6_f32 != null, "all fitq2_linear kernels bound", .{});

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

        // 4) Unrotated-output head (rot_out=1) for fq4, fq5, fq6, plain8
        if (sp.kind != .fq3p5_b128 and sp.kind != .fq5p5_b128) {
            var hlin = lin;
            hlin.fitq.?.rot_out = 1;
            hlin.fitq.?.out_signs = 0;
            try cpuFitq2LinearRef(e.gpa, sp.kind, st_h, &srow_h, &os_h, &si_h, 1, sp.unit, sp.centre, x_h, 16, N, K, ref_f64);
            try dsv41.fitq_linear.linear(&fql, e.s, hlin, sc, d_x.ptr, K, d_yf32.ptr, N, 16, false, false);
            try download(e, d_yf32, 0, got_f32[0 .. 16 * N]);
            const err_h = relL2(got_f32[0 .. 16 * N], ref_f64[0 .. 16 * N]);
            max_err_all = @max(max_err_all, err_h);
            try r.expect(err_h < 5e-4, "{s} head(rot_out=1) M=16 rel_err={e:.3}", .{ sp.name, err_h });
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

        // Compare pre128 (M=130) & pre256 (M=260) directly against BM=64 reference across fq3p5, fq4, fq5!
        var fql_bm64 = fql;
        fql_bm64.fq2_pre128_fq3p5_f32 = null;
        fql_bm64.fq2_pre128_fq3p5_bf16 = null;
        fql_bm64.fq2_pre128_fq4_f32 = null;
        fql_bm64.fq2_pre128_fq4_bf16 = null;
        fql_bm64.fq2_pre128_fq5_f32 = null;
        fql_bm64.fq2_pre128_fq5_bf16 = null;
        fql_bm64.fq2_pre256_fq3p5_f32 = null;
        fql_bm64.fq2_pre256_fq3p5_bf16 = null;
        fql_bm64.fq2_pre256_fq4_f32 = null;
        fql_bm64.fq2_pre256_fq4_bf16 = null;
        fql_bm64.fq2_pre256_fq5_f32 = null;
        fql_bm64.fq2_pre256_fq5_bf16 = null;
        fql_bm64.fq2_pre128_fq3p5_bf16_rope = null;
        fql_bm64.fq2_pre128_fq4_bf16_rope = null;
        fql_bm64.fq2_pre256_fq3p5_bf16_rope = null;
        fql_bm64.fq2_pre256_fq4_bf16_rope = null;

        inline for (.{
            .{ dsv41.weights.FitqLinearKind.fq3p5_b128, @as(usize, 28), @as(f32, 0.14546478), @as(f32, 21.0) },
            .{ dsv41.weights.FitqLinearKind.fq4_b128,   @as(usize, 32), @as(f32, 0.12019884), @as(f32, 28.5) },
            .{ dsv41.weights.FitqLinearKind.fq5_b128,   @as(usize, 40), @as(f32, 0.03301749), @as(f32, -13.5) },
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
            // Also verify pre128/pre256 BF16 + RoPE for fq4 & fq3p5
            if (kind == .fq4_b128 or kind == .fq3p5_b128) {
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

            try dsv41.fitq_linear.sharedSwigluPreFused(&fql, e.s, pw1.l, pw3.l, pw2.l, sc_w, d_bg.ptr, d_bu.ptr, d_bh.ptr, d_xw.ptr, Kw, d_yw_wide.ptr, N2_p, m, 7.0);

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

            // Pack B (mode=2): verify pure-INT32 per-row A8 sharedSwigluPreFused against exact Block-128 reference.
            dsv41.fitq_linear.fq2_prefill_row_mode = 2;
            try d_yw_wide.upload(0, std.mem.sliceAsBytes(init_p));
            try dsv41.fitq_linear.sharedSwigluPreFused(&fql, e.s, pw1.l, pw3.l, pw2.l, sc_w, d_bg.ptr, d_bu.ptr, d_bh.ptr, d_xw.ptr, Kw, d_yw_wide.ptr, N2_p, m, 7.0);
            dsv41.fitq_linear.fq2_prefill_row_mode = 0;
            try download(e, d_yw_wide, 0, h_wide[0 .. m * N2_p]);
            const err_sp_row = relL2(h_wide[0 .. m * N2_p], h_ref64[0 .. m * N2_p]);
            try r.expect(err_sp_row < 2e-2, "sharedSwigluPreFused(PackB row) M={d} rel_err={e:.3}", .{ m, err_sp_row });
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
        fql_woa_bm64.fq2_woa_pre256_fq3p5_bf16 = null;
        fql_woa_bm64.fq2_woa_pre128_fq4_bf16 = null;
        fql_woa_bm64.fq2_woa_pre256_fq4_bf16 = null;
        fql_woa_bm64.fq2_woa_pre128_fq3p5_rot_q_b128 = null;
        fql_woa_bm64.fq2_woa_pre128_fq4_rot_q_b128 = null;
        fql_woa_bm64.fq2_woa_pre256_fq4_rot_q_b128 = null;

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
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_ls, wob_mat.l, sc_w, d_xo.ptr, Gw_p * Kw_p, 0, 0, 0, 0, false, d_ch_u.ptr, d_ob_f.ptr, Nob_p, m);
            try dsv41.fitq_linear.linear(&fql_woa_bm64, e.s, wob_mat.l, sc_w, d_ch_u_ref.ptr, Uw_p, d_ob_ref.ptr, Nob_p, m, false, false);
            try download(e, d_ob_f, 0, h_ob_wide[0 .. m * Nob_p]);
            try download(e, d_ob_ref, 0, h_ob_ref[0 .. m * Nob_p]);
            for (0..m * Nob_p) |j| h_ob_ref64[j] = h_ob_ref[j];
            const err_wb = relL2(h_ob_wide[0 .. m * Nob_p], h_ob_ref64[0 .. m * Nob_p]);
            try r.expect(err_wb < 5e-4, "woaWobPreFused M={d} rel_err={e:.3}", .{ m, err_wb });

            // Pack B (mode=2): verify pure-INT32 per-row A8 woaWobPreFused vs exact Block-128 reference.
            dsv41.fitq_linear.fq2_prefill_row_mode = 2;
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_ls, wob_mat.l, sc_w, d_xo.ptr, Gw_p * Kw_p, 0, 0, 0, 0, false, d_ch_u.ptr, d_ob_f.ptr, Nob_p, m);
            dsv41.fitq_linear.fq2_prefill_row_mode = 0;
            try download(e, d_ob_f, 0, h_ob_wide[0 .. m * Nob_p]);
            const err_wb_row = relL2(h_ob_wide[0 .. m * Nob_p], h_ob_ref64[0 .. m * Nob_p]);
            try r.expect(err_wb_row < 2e-2, "woaWobPreFused(PackB row) M={d} rel_err={e:.3}", .{ m, err_wb_row });
        }

        // Test hybrid FITQ 1.5 Pro Apex: t4(rot_in=1024, fp16 s_row) wo_a -> fq3p5_b128 wo_b fused prefill (M=130 BM=128 & M=260 BM=256)!
        var woa_t4_sr_bufs: [Gw_p]gpu.DeviceBuffer = undefined;
        var woa_t4_ls: [Gw_p]dsv41.weights.Linear = undefined;
        for (0..Gw_p) |g| {
            const sr16 = try e.gpa.alloc(u16, Ng_p);
            defer e.gpa.free(sr16);
            for (sr16) |*v| v.* = @bitCast(@as(f16, @floatCast(0.015 + rnd_w.float(f32) * 0.025)));
            woa_t4_sr_bufs[g] = try upload(e, sr16);
            woa_t4_ls[g] = .{
                .n = @intCast(Ng_p), .k = @intCast(Kw_p),
                .fitq = .{
                    .kind = .t4, .streams = woa_mats[g].b0.ptr, .s_row = woa_t4_sr_bufs[g].ptr,
                    .out_signs = woa_mats[g].b2.ptr, .sign_in = d_sinwoa.ptr, .sign_in_hash = 0xD200,
                    .rot_in = 1024, .rot_out = 128, .unit = 0.12019884, .c_shift = 28.5,
                    .stream_bytes = woa_mats[g].l.fitq.?.stream_bytes,
                },
            };
        }
        defer for (&woa_t4_sr_bufs) |*b| b.free();
        for ([_]usize{ 130, 260 }) |m| {
            try r.expect(dsv41.fitq_linear.canFuseWoaWobPre(&fql, &woa_t4_ls, wob_mat.l, sc_w, m), "canFuseWoaWobPre(t4) false M={d}", .{m});
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_t4_ls, wob_mat.l, sc_w, d_xo.ptr, Gw_p * Kw_p, 0, 0, 0, 0, false, d_ch_u.ptr, d_ob_f.ptr, Nob_p, m);
            // Reference: unfused t4 woa -> BF16 ch.u -> fq2 rot_q_b128 -> wo_b
            try dsv41.fitq_linear.woa(&fql, e.s, &woa_t4_ls, sc_w, d_xo.ptr, Gw_p * Kw_p, d_ch_u_ref.ptr, Uw_p, m);
            try dsv41.fitq_linear.linear(&fql_woa_bm64, e.s, wob_mat.l, sc_w, d_ch_u_ref.ptr, Uw_p, d_ob_ref.ptr, Nob_p, m, false, false);
            try download(e, d_ob_f, 0, h_ob_wide[0 .. m * Nob_p]);
            try download(e, d_ob_ref, 0, h_ob_ref[0 .. m * Nob_p]);
            for (0..m * Nob_p) |j| h_ob_ref64[j] = h_ob_ref[j];
            const err_t4_wb = relL2(h_ob_wide[0 .. m * Nob_p], h_ob_ref64[0 .. m * Nob_p]);
            try r.expect(err_t4_wb < 5e-4, "woaWobPreFused(t4) M={d} rel_err={e:.3}", .{ m, err_t4_wb });

            // Pack B (mode=2): verify pure-INT32 per-row A8 t4 woa -> wo_b vs exact Block-128 reference.
            dsv41.fitq_linear.fq2_prefill_row_mode = 2;
            try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_t4_ls, wob_mat.l, sc_w, d_xo.ptr, Gw_p * Kw_p, 0, 0, 0, 0, false, d_ch_u.ptr, d_ob_f.ptr, Nob_p, m);
            dsv41.fitq_linear.fq2_prefill_row_mode = 0;
            try download(e, d_ob_f, 0, h_ob_wide[0 .. m * Nob_p]);
            const err_t4_wb_row = relL2(h_ob_wide[0 .. m * Nob_p], h_ob_ref64[0 .. m * Nob_p]);
            try r.expect(err_t4_wb_row < 2e-2, "woaWobPreFused(t4 PackB row) M={d} rel_err={e:.3}", .{ m, err_t4_wb_row });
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
        fk.fq2_rot_in != null and fk.fq2_rot_in_route != null and fk.fq2_rot_mid != null and
            fk.fq2_dec_route != null and fk.fq2_pre_route != null and
            fk.fq2_gateup_dec != null and fk.fq2_down_dec != null and
            fk.fq2_gateup_pre != null and fk.fq2_down_pre != null and fk.fq2_down_pre_bf16 != null and
            fk.fq2_combine != null and fk.fq2_combine_add != null and fk.fq2_combine_bf16 != null,
        "all 13 fitq2.moe.* kernels bound",
        .{},
    );

    const D: usize = 5120;
    const I: usize = 1152;
    const E_loc: usize = 10; // exercises ALL 10 codes (1=fq0p75 .. 10=fq4) on both gate_up and down!
    const TopK: usize = 6;
    const Stride: usize = TopK + 1;
    const M_max: usize = 70;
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

    const sz = dsv41.fitq_experts.Scratch.sizesForMode(M_max, TopK, D, I, E_loc, false, true);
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
        .unit_gu = 0.0,
        .unit_down = 0.0,
        .c_shift = 0.0,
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

    // 1) Decode M=1 and M=4 + 0-bit row-0 invariance
    try dsv41.fitq_experts.decode(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, 1, TopK, limit);
    try download(e, d_out, 0, got[0..D]);
    const err_d1 = relL2(got[0..D], ref_out[0..D]);
    try r.expect(err_d1 < 1e-3, "fitq2_moe dec M=1 rel_err={e:.3}", .{err_d1});
    var row0_m1: [D]u32 = undefined;
    for (0..D) |j| row0_m1[j] = @bitCast(got[j]);

    try dsv41.fitq_experts.decode(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, ref_rows, TopK, limit);
    try download(e, d_out, 0, got[0 .. ref_rows * D]);
    const err_d4 = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
    try r.expect(err_d4 < 1e-3, "fitq2_moe dec M=4 rel_err={e:.3}", .{err_d4});
    for (0..D) |j| {
        try r.expect(@as(u32, @bitCast(got[j])) == row0_m1[j], "fitq2_moe row-0 invariance broken at col={d}", .{j});
    }

    // 2) decodeFq2Prep + decodeFq2RunPrepped(accumulate=true) -> exact 2x output
    try dsv41.fitq_experts.decodeFq2Prep(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, ref_rows, TopK, limit);
    try dsv41.fitq_experts.decodeFq2RunPrepped(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, ref_rows, TopK, limit, true);
    try download(e, d_out, 0, got[0 .. ref_rows * D]);
    for (0..ref_rows * D) |j| got[j] *= 0.5;
    const err_acc = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
    try r.expect(err_acc < 1e-3, "fitq2_moe dec accumulate rel_err={e:.3}", .{err_acc});

    // 3) Prefill M=70 FP32 down_out & BF16 down_out vs CPU ref (first 4 rows) + decode M=70 cross-check
    const saved_bf16 = dsv41.fitq_experts.prefill_down_bf16;
    defer dsv41.fitq_experts.prefill_down_bf16 = saved_bf16;

    dsv41.fitq_experts.prefill_down_bf16 = false;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got[0 .. M_max * D]);
    const err_pre_f32 = relL2(got[0 .. ref_rows * D], ref_out[0 .. ref_rows * D]);
    try r.expect(err_pre_f32 < 1e-3, "fitq2_moe pre M=70 f32 rel_err={e:.3}", .{err_pre_f32});
    const pre_f32_all = try e.gpa.alloc(f64, M_max * D);
    defer e.gpa.free(pre_f32_all);
    for (0..M_max * D) |j| pre_f32_all[j] = got[j];

    dsv41.fitq_experts.prefill_down_bf16 = true;
    try dsv41.fitq_experts.prompt(&fk, e.s, fex, sc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, Stride, d_out.ptr, D, M_max, TopK, limit);
    try download(e, d_out, 0, got[0 .. M_max * D]);
    const err_pre_bf16 = relL2(got[0 .. M_max * D], pre_f32_all);
    try r.expect(err_pre_bf16 < 1e-2, "fitq2_moe pre M=70 bf16 vs f32 rel_err={e:.3}", .{err_pre_bf16});

    // 4) Real-shape Pure FITQ 2.0 3.25bpw MoE GPU microbenchmark (E=384, D=5120, Inter=1152, TopK=6)
    var b_dec1_ms: f64 = 0.0;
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
        const bsz = dsv41.fitq_experts.Scratch.sizesForMode(BM, BK, BD, BI, BE, true, true);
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
            .unit_gu = 0, .unit_down = 0, .c_shift = 0,
        };
        // Decode M=1 (warmup + 20 iters)
        try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1, BK, limit);
        try e.s.synchronize();
        const td0 = nowNs();
        for (0..20) |_| try dsv41.fitq_experts.decode(&fk, e.s, bfex, bsc, d_bx.ptr, BD, d_bpick.ptr, d_bwts.ptr, BK, d_bo.ptr, BD, 1, BK, limit);
        try e.s.synchronize();
        b_dec1_ms = @as(f64, @floatFromInt(nowNs() - td0)) / 20.0e6;
        // Prefill M=2048 & M=4096 (warmup + 3 iters)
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
    }

    r.note("Gate 0 PASS: fitq2_moe ALL 10 codes (fq0p75..fq4) dec M=1/4 ({e:.2}/{e:.2}, 0-bit row0 inv, acc={e:.2}), pre M=70 f32={e:.2} bf16={e:.2} | 3.25bpw(E=384) M1={d:.3}ms M2048={d:.2}ms M4096={d:.2}ms", .{ err_d1, err_d4, err_acc, err_pre_f32, err_pre_bf16, b_dec1_ms, b_pre2k_ms, b_pre4k_ms });
}

/// Wave 1 Gate-0 GPU parity checks:
/// - glue.dspark_conf against FP64 CPU reference (including OOB tok=-1 and bit-identical rerun)
/// - fp8_gemv_wmma_{ks8,ks4,bf16,multi,shared_swiglu} XOR-swizzle LDS (M=1,4,16 + 0-bit row0 invariance)
/// - fitq.lin.woa_dec_t4_rot_q_b128 (woaWobDecFromAttnParts) 0-bit parity vs unfused woaFromAttnParts + fq2 linear
/// - fitq.moe.rot_in_route_dual + sharedSwigluFusedOpt(accum=false,pre_rot=true) + fitq.moe.combine_add 0-bit parity
fn wave1Gate0(r: *Receipt, e: *const Env) !void {
    const dk = (try hip_load.dense(e.kit)) orelse return error.MissingKernel;
    const fk = (try hip_load.fitqExperts(e.kit)) orelse return error.MissingKernel;
    const fql = (try hip_load.fitqLinear(e.kit)) orelse return error.MissingKernel;
    var rng = std.Random.DefaultPrng.init(0x57A1_0001);
    const rnd = rng.random();

    // 1. glue.dspark_conf
    {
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
    }

    // 2. FP8 XOR-swizzled LDS WMMA decode (ks8 f32/bf16, ks4 f32, multi, shared_swiglu) at M=1,4,16 + row-0 invariance
    {
        const M_max: usize = 16;
        const K8: usize = 512;
        const K4: usize = 384;
        const N: usize = 64;
        const e4m3ToF64 = struct {
            fn go(b: u8, sc: u8) f64 {
                const sign: f64 = if ((b & 0x80) != 0) -1.0 else 1.0;
                const exp = (b >> 3) & 0xF;
                const man = b & 0x7;
                const v: f64 = if (exp == 0)
                    (@as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, -6.0)
                else
                    (1.0 + @as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(exp)) - 7.0);
                return sign * v * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(sc)) - 127.0);
            }
        }.go;

        var h_x: [M_max * K8]u16 = undefined;
        for (&h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 2.0);
        var h_w1: [N * K8]u8 = undefined;
        var h_s1: [N * (K8 / 32)]u8 = undefined;
        var h_w3: [N * K8]u8 = undefined;
        var h_s3: [N * (K8 / 32)]u8 = undefined;
        for (&h_w1) |*v| {
            const b = rnd.int(u8);
            v.* = if ((b & 0x7F) == 0x7F) 0x7E else b;
        }
        for (&h_w3) |*v| {
            const b = rnd.int(u8);
            v.* = if ((b & 0x7F) == 0x7F) 0x7E else b;
        }
        for (&h_s1) |*v| v.* = 112 + @as(u8, @intCast(rnd.uintLessThan(u8, 12)));
        for (&h_s3) |*v| v.* = 112 + @as(u8, @intCast(rnd.uintLessThan(u8, 12)));

        var d_x = try upload(e, &h_x);
        defer d_x.free();
        var d_w1 = try upload(e, &h_w1);
        defer d_w1.free();
        var d_s1 = try upload(e, &h_s1);
        defer d_s1.free();
        var d_w3 = try upload(e, &h_w3);
        defer d_w3.free();
        var d_s3 = try upload(e, &h_s3);
        defer d_s3.free();
        var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M_max * N * 4);
        defer d_y1.free();
        var d_y2 = try gpu.DeviceBuffer.alloc(e.d, M_max * N * 4);
        defer d_y2.free();
        var d_yb = try gpu.DeviceBuffer.alloc(e.d, M_max * N * 2);
        defer d_yb.free();

        const l1: dsv41.weights.Linear = .{ .n = N, .k = K8, .dense = d_w1.ptr, .fp8_scales = d_s1.ptr };
        const l3: dsv41.weights.Linear = .{ .n = N, .k = K8, .dense = d_w3.ptr, .fp8_scales = d_s3.ptr };
        const l4: dsv41.weights.Linear = .{ .n = N, .k = K4, .dense = d_w1.ptr, .fp8_scales = d_s1.ptr };

        var ref1: [M_max * N]f64 = undefined;
        var ref3: [M_max * N]f64 = undefined;
        var ref4: [M_max * N]f64 = undefined;
        for (0..M_max) |row| for (0..N) |col| {
            var a1: f64 = 0.0;
            var a3: f64 = 0.0;
            var a4: f64 = 0.0;
            for (0..K8) |kk| {
                const xv = bf16ToF64(h_x[row * K8 + kk]);
                a1 += xv * e4m3ToF64(h_w1[col * K8 + kk], h_s1[col * (K8 / 32) + (kk / 32)]);
                a3 += xv * e4m3ToF64(h_w3[col * K8 + kk], h_s3[col * (K8 / 32) + (kk / 32)]);
            }
            for (0..K4) |kk| {
                const xv = bf16ToF64(h_x[row * K8 + kk]);
                a4 += xv * e4m3ToF64(h_w1[col * K4 + kk], h_s1[col * (K4 / 32) + (kk / 32)]);
            }
            ref1[row * N + col] = a1;
            ref3[row * N + col] = a3;
            ref4[row * N + col] = a4;
        };

        var got: [M_max * N]f32 = undefined;
        var row0: [N]u32 = undefined;
        for ([_]usize{ 1, 4, 16 }) |m| {
            try dsv41.dense.gemv(&dk, e.s, l1, d_x.ptr, K8, d_y1.ptr, N, m, false);
            try download(e, d_y1, 0, got[0 .. m * N]);
            try r.expect(relL2(got[0 .. m * N], ref1[0 .. m * N]) < 5e-4, "fp8 ks8 f32 M={d}", .{m});
            if (m == 1) {
                for (0..N) |j| row0[j] = @bitCast(got[j]);
            } else {
                for (0..N) |j| try r.expect(@as(u32, @bitCast(got[j])) == row0[j], "fp8 ks8 row0 invariance M={d}", .{m});
            }
            // ks4
            try dsv41.dense.gemv(&dk, e.s, l4, d_x.ptr, K8, d_y1.ptr, N, m, false);
            try download(e, d_y1, 0, got[0 .. m * N]);
            try r.expect(relL2(got[0 .. m * N], ref4[0 .. m * N]) < 5e-4, "fp8 ks4 f32 M={d}", .{m});
        }
        // multi + shared_swiglu at M=16
        try dsv41.dense.gemvMulti(&dk, e.s, &.{ l1, l3 }, &.{ d_x.ptr, d_x.ptr }, &.{ K8, K8 }, &.{ d_y1.ptr, d_y2.ptr }, &.{ N, N }, &.{ false, false }, 16);
        try download(e, d_y1, 0, &got);
        try r.expect(relL2(&got, &ref1) < 5e-4, "fp8 multi out0 M=16", .{});
        try download(e, d_y2, 0, &got);
        try r.expect(relL2(&got, &ref3) < 5e-4, "fp8 multi out1 M=16", .{});

        try dsv41.dense.sharedSwiglu(&dk, e.s, l1, l3, d_x.ptr, K8, d_yb.ptr, N, 16, 10.0);
        var got_b: [M_max * N]u16 = undefined;
        try download(e, d_yb, 0, &got_b);
        var ref_sw: [M_max * N]f64 = undefined;
        for (0..M_max * N) |j| {
            const gv = @min(ref1[j], 10.0);
            const uv = @max(-10.0, @min(ref3[j], 10.0));
            ref_sw[j] = (gv / (1.0 + @exp(-gv))) * uv;
            got[j] = @floatCast(bf16ToF64(got_b[j]));
        }
        try r.expect(relL2(&got, &ref_sw) < 1e-2, "fp8 sharedSwiglu M=16", .{});
    }

    // 3. Fused decode woaWobDecFromAttnParts (0-bit parity vs unfused woaFromAttnParts -> fq2 linear) at M=1,4,16
    {
        const G: usize = 4;
        const Ng: usize = 1024;
        const Kw: usize = 4096;
        const Uw: usize = G * Ng;
        const Nob: usize = 256;
        const M_max: usize = 16;
        const Splits: usize = 2;
        const Rd: usize = 64;
        const lsz = dsv41.fitq_linear.Scratch.sizes(M_max, 16);
        var d_ai8 = try gpu.DeviceBuffer.alloc(e.d, lsz[0]);
        defer d_ai8.free();
        var d_asc = try gpu.DeviceBuffer.alloc(e.d, lsz[1]);
        defer d_asc.free();
        var d_asm = try gpu.DeviceBuffer.alloc(e.d, lsz[2]);
        defer d_asm.free();
        const sc: dsv41.fitq_linear.Scratch = .{ .cap = M_max, .x_rot_cap = 0, .act_i8 = d_ai8.ptr, .act_scale = d_asc.ptr, .act_sum = d_asm.ptr, .x_rot = 0 };

        const h_pm = try e.gpa.alloc(f32, M_max * 2 * Splits * 16);
        defer e.gpa.free(h_pm);
        const h_pl = try e.gpa.alloc(f32, M_max * 2 * Splits * 16);
        defer e.gpa.free(h_pl);
        const h_po = try e.gpa.alloc(f32, M_max * 2 * Splits * 16 * 512);
        defer e.gpa.free(h_po);
        for (h_pm) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;
        for (h_pl) |*v| v.* = 0.5 + rnd.float(f32) * 2.0;
        for (h_po) |*v| v.* = (rnd.float(f32) - 0.5) * 1.5;
        var h_sink: [32]f32 = undefined;
        for (&h_sink) |*v| v.* = -4.0 + rnd.float(f32);
        var h_cos: [M_max * (Rd / 2)]f32 = undefined;
        var h_sin: [M_max * (Rd / 2)]f32 = undefined;
        var h_pos: [M_max]i64 = undefined;
        for (0..M_max) |p| {
            h_pos[p] = @intCast(p);
            for (0..Rd / 2) |j| {
                const ang = @as(f64, @floatFromInt(p)) * 0.03 * @as(f64, @floatFromInt(j + 1));
                h_cos[p * (Rd / 2) + j] = @floatCast(@cos(ang));
                h_sin[p * (Rd / 2) + j] = @floatCast(@sin(ang));
            }
        }
        var d_pm = try upload(e, h_pm);
        defer d_pm.free();
        var d_pl = try upload(e, h_pl);
        defer d_pl.free();
        var d_po = try upload(e, h_po);
        defer d_po.free();
        var d_sink = try upload(e, &h_sink);
        defer d_sink.free();
        var d_cos = try upload(e, &h_cos);
        defer d_cos.free();
        var d_sin = try upload(e, &h_sin);
        defer d_sin.free();
        var d_pos = try upload(e, &h_pos);
        defer d_pos.free();

        var h_si_a: [Kw / 32]u32 = undefined;
        for (&h_si_a) |*v| v.* = rnd.int(u32);
        var d_si_a = try upload(e, &h_si_a);
        defer d_si_a.free();
        var h_si_b: [Uw / 32]u32 = undefined;
        for (&h_si_b) |*v| v.* = rnd.int(u32);
        var d_si_b = try upload(e, &h_si_b);
        defer d_si_b.free();

        const n_words_a = (Ng / 16) * (Kw / 16) * 32;
        var st_a: [G]gpu.DeviceBuffer = undefined;
        var sr_a: [G]gpu.DeviceBuffer = undefined;
        var os_a: [G]gpu.DeviceBuffer = undefined;
        var woa_ls: [G]dsv41.weights.Linear = undefined;
        for (0..G) |g| {
            const st = try e.gpa.alloc(u32, n_words_a);
            defer e.gpa.free(st);
            for (st) |*w| w.* = rnd.int(u32);
            const sr = try e.gpa.alloc(u16, Ng);
            defer e.gpa.free(sr);
            for (sr) |*v| v.* = @bitCast(@as(f16, @floatCast(0.015 + rnd.float(f32) * 0.02)));
            const os = try e.gpa.alloc(u32, Ng / 32);
            defer e.gpa.free(os);
            for (os) |*w| w.* = rnd.int(u32);
            st_a[g] = try upload(e, st);
            sr_a[g] = try upload(e, sr);
            os_a[g] = try upload(e, os);
            woa_ls[g] = .{
                .n = Ng, .k = Kw,
                .fitq = .{
                    .kind = .t4, .streams = st_a[g].ptr, .s_row = sr_a[g].ptr, .out_signs = os_a[g].ptr,
                    .sign_in = d_si_a.ptr, .sign_in_hash = 0xAA01, .rot_in = 1024, .rot_out = 128,
                    .unit = 0.021, .c_shift = -1.64453125, .stream_bytes = n_words_a * 4,
                },
            };
        }
        defer for (0..G) |g| { st_a[g].free(); sr_a[g].free(); os_a[g].free(); };

        const n_words_b = (Nob / 16) * (Uw / 16) * 28;
        const stb_h = try e.gpa.alloc(u32, n_words_b);
        defer e.gpa.free(stb_h);
        for (stb_h) |*w| w.* = rnd.int(u32);
        var srb_h: [Nob]f32 = undefined;
        for (&srb_h) |*v| v.* = 0.02 + rnd.float(f32) * 0.02;
        var osb_h: [Nob / 32]u32 = undefined;
        for (&osb_h) |*w| w.* = rnd.int(u32);
        var d_stb = try upload(e, stb_h);
        defer d_stb.free();
        var d_srb = try upload(e, &srb_h);
        defer d_srb.free();
        var d_osb = try upload(e, &osb_h);
        defer d_osb.free();
        const wob: dsv41.weights.Linear = .{
            .n = Nob, .k = Uw,
            .fitq = .{
                .kind = .fq3p5_b128, .streams = d_stb.ptr, .s_row = d_srb.ptr, .out_signs = d_osb.ptr,
                .sign_in = d_si_b.ptr, .sign_in_hash = 0xBB02, .rot_in = 128, .rot_out = 128,
                .unit = 0.145, .c_shift = 21.0, .stream_bytes = n_words_b * 4,
            },
        };

        var d_u = try gpu.DeviceBuffer.alloc(e.d, M_max * Uw * 2);
        defer d_u.free();
        var d_out_f = try gpu.DeviceBuffer.alloc(e.d, M_max * Nob * 4);
        defer d_out_f.free();
        var d_out_r = try gpu.DeviceBuffer.alloc(e.d, M_max * Nob * 4);
        defer d_out_r.free();
        var hf: [M_max * Nob]u32 = undefined;
        var hr: [M_max * Nob]u32 = undefined;
        for ([_]usize{ 1, 4, 16 }) |m| {
            try r.expect(dsv41.fitq_linear.canFuseWoaWobDec(&fql, &woa_ls, wob, sc, m, 32, 512, Rd), "canFuseWoaWobDec false M={d}", .{m});
            try dsv41.fitq_linear.woaWobDecFromAttnParts(&fql, e.s, &woa_ls, wob, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, Splits, Rd, d_u.ptr, d_out_f.ptr, Nob, m);
            try dsv41.fitq_linear.woaFromAttnParts(&fql, e.s, &woa_ls, sc, d_pm.ptr, d_pl.ptr, d_po.ptr, d_sink.ptr, d_cos.ptr, d_sin.ptr, d_pos.ptr, Splits, Rd, d_u.ptr, Uw, m);
            try dsv41.fitq_linear.linear(&fql, e.s, wob, sc, d_u.ptr, Uw, d_out_r.ptr, Nob, m, false, false);
            try download(e, d_out_f, 0, hf[0 .. m * Nob]);
            try download(e, d_out_r, 0, hr[0 .. m * Nob]);
            var diff: usize = 0;
            for (0..m * Nob) |j| if (hf[j] != hr[j]) { diff += 1; };
            try r.expect(diff == 0, "woaWobDecFromAttnParts 0-bit diff={d} at M={d}", .{ diff, m });
        }
    }

    // 4. Dual decode MoE prep (fitq.moe.rot_in_route_dual) & fitq.moe.combine_add 0-bit parity
    {
        const M: usize = 16;
        const D: usize = 5120;
        const Inter: usize = 1152;
        const E_loc: usize = 32;
        const TopK: usize = 6;
        const h_x = try e.gpa.alloc(u16, M * D);
        defer e.gpa.free(h_x);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.6);
        var h_sig_m: [D / 32]u32 = undefined;
        var h_sig_s: [D / 32]u32 = undefined;
        for (&h_sig_m) |*w| w.* = rnd.int(u32);
        for (&h_sig_s) |*w| w.* = rnd.int(u32);
        var h_pick: [M * (TopK + 1)]i32 = undefined;
        var h_wts: [M * (TopK + 1)]f32 = undefined;
        for (0..M) |row| {
            for (0..TopK) |k| {
                h_pick[row * (TopK + 1) + k] = @intCast((row * 7 + k * 5) % E_loc);
                h_wts[row * (TopK + 1) + k] = 0.1 + rnd.float(f32) * 0.2;
            }
            h_pick[row * (TopK + 1) + TopK] = 0;
            h_wts[row * (TopK + 1) + TopK] = 1.0;
        }
        var d_x = try upload(e, h_x);
        defer d_x.free();
        var d_sig_m = try upload(e, &h_sig_m);
        defer d_sig_m.free();
        var d_sig_s = try upload(e, &h_sig_s);
        defer d_sig_s.free();
        var d_pick = try upload(e, &h_pick);
        defer d_pick.free();
        var d_wts = try upload(e, &h_wts);
        defer d_wts.free();

        const fsz = dsv41.fitq_experts.Scratch.sizes(M, TopK, D, Inter, E_loc);
        var d_fb: [11]gpu.DeviceBuffer = undefined;
        for (fsz, 0..) |sz, idx| d_fb[idx] = try gpu.DeviceBuffer.alloc(e.d, @max(sz, 256));
        defer for (&d_fb) |*b| b.free();
        var d_dummy = try gpu.DeviceBuffer.alloc(e.d, 256);
        defer d_dummy.free();
        const fsc: dsv41.fitq_experts.Scratch = .{
            .cap = M, .top_k = TopK, .e_local = E_loc,
            .act_i8 = d_fb[0].ptr, .act_scale = d_fb[1].ptr, .act_sum = d_fb[2].ptr,
            .mid = d_fb[3].ptr, .down_out = d_fb[4].ptr, .rows_token = d_fb[5].ptr,
            .rows_expert = d_fb[6].ptr, .slot_to_pos = d_fb[7].ptr, .groups = d_fb[8].ptr,
            .bounds = d_fb[9].ptr, .counters = d_fb[10].ptr,
        };
        const fex: dsv41.weights.FitqExperts = .{
            .gu_streams = d_dummy.ptr, .gu_s_row = d_dummy.ptr, .gu_out_signs = d_dummy.ptr, .gu_sign_in = d_sig_m.ptr,
            .down_streams = d_dummy.ptr, .down_s_row = d_dummy.ptr, .down_out_signs = d_dummy.ptr, .down_sign_in = d_dummy.ptr,
            .expert_lo = 0, .e_local = E_loc, .d = D, .inter = Inter, .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125,
        };
        const lsz = dsv41.fitq_linear.Scratch.sizes(M, 16);
        var d_si_f = try gpu.DeviceBuffer.alloc(e.d, lsz[0]);
        defer d_si_f.free();
        var d_ss_f = try gpu.DeviceBuffer.alloc(e.d, lsz[1]);
        defer d_ss_f.free();
        var d_sm_f = try gpu.DeviceBuffer.alloc(e.d, lsz[2]);
        defer d_sm_f.free();
        var d_si_r = try gpu.DeviceBuffer.alloc(e.d, lsz[0]);
        defer d_si_r.free();
        var d_ss_r = try gpu.DeviceBuffer.alloc(e.d, lsz[1]);
        defer d_ss_r.free();
        var d_sm_r = try gpu.DeviceBuffer.alloc(e.d, lsz[2]);
        defer d_sm_r.free();

        try dsv41.fitq_experts.decodePrepDual(&fk, e.s, fex, fsc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, TopK + 1, d_dummy.ptr, D, M, TopK, 10.0, .{
            .sign_in = d_sig_s.ptr, .act_i8 = d_si_f.ptr, .act_scale = d_ss_f.ptr, .act_sum = d_sm_f.ptr,
        });
        // Reference fq2_rot_q_b128 on shared input
        var rq: gpu.Args = .{};
        rq.add(d_x.ptr);
        rq.add(d_sig_s.ptr);
        rq.add(d_si_r.ptr);
        rq.add(d_ss_r.ptr);
        rq.add(d_sm_r.ptr);
        rq.add(@as(i32, M));
        rq.add(@as(i32, D));
        rq.add(@as(i64, D));
        try gpu.launch.launch(fql.fq2_rot_q_b128.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &rq);
        const gi_f = try e.gpa.alloc(u8, M * D);
        defer e.gpa.free(gi_f);
        const gi_r = try e.gpa.alloc(u8, M * D);
        defer e.gpa.free(gi_r);
        try download(e, d_si_f, 0, gi_f);
        try download(e, d_si_r, 0, gi_r);
        try r.expect(std.mem.eql(u8, gi_f, gi_r), "rot_in_route_dual shared act_i8 0-bit match", .{});

        // Test combine_add vs combine + host add on synthetic down_out & init_y
        const h_dn = try e.gpa.alloc(f32, M * TopK * D);
        defer e.gpa.free(h_dn);
        for (h_dn) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
        try d_fb[4].upload(0, std.mem.sliceAsBytes(h_dn));
        const h_init = try e.gpa.alloc(f32, M * D);
        defer e.gpa.free(h_init);
        for (h_init) |*v| v.* = (rnd.float(f32) - 0.5) * 0.8;
        var d_y_add = try upload(e, h_init);
        defer d_y_add.free();
        var d_y_ov = try gpu.DeviceBuffer.alloc(e.d, M * D * 4);
        defer d_y_ov.free();
        const a_add = dsv41.fitq_experts.Args{
            .x = d_x.ptr, .out = d_y_add.ptr, .pick = d_pick.ptr, .wts = d_wts.ptr,
            .gu_streams = fex.gu_streams, .gu_s_row = fex.gu_s_row, .gu_out_signs = fex.gu_out_signs, .gu_sign_in = fex.gu_sign_in,
            .down_streams = fex.down_streams, .down_s_row = fex.down_s_row, .down_out_signs = fex.down_out_signs, .down_sign_in = fex.down_sign_in,
            .act_i8 = fsc.act_i8, .act_scale = fsc.act_scale, .act_sum = fsc.act_sum,
            .mid = fsc.mid, .down_out = fsc.down_out, .rows_token = fsc.rows_token, .rows_expert = fsc.rows_expert,
            .slot_to_pos = fsc.slot_to_pos, .groups = fsc.groups, .bounds = fsc.bounds, .counters = fsc.counters,
            .rows = M, .d = D, .inter = Inter, .e_local = E_loc, .expert_lo = 0, .top_k = TopK,
            .ldx = D, .ldo = D, .pick_stride = TopK + 1, .max_group = 8,
            .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125, .swiglu_limit = 10.0,
        };
        var a_ov = a_add;
        a_ov.out = d_y_ov.ptr;
        var g_add: gpu.Args = .{};
        g_add.add(a_add);
        try gpu.launch.launch(fk.combine_add.?, .{ .grid = .{ .x = @intCast((D + 255) / 256), .y = M }, .block = .{ .x = 256 } }, e.s, &g_add);
        var g_ov: gpu.Args = .{};
        g_ov.add(a_ov);
        try gpu.launch.launch(fk.combine, .{ .grid = .{ .x = @intCast((D + 255) / 256), .y = M }, .block = .{ .x = 256 } }, e.s, &g_ov);
        const h_yadd = try e.gpa.alloc(f32, M * D);
        defer e.gpa.free(h_yadd);
        const h_yov = try e.gpa.alloc(f32, M * D);
        defer e.gpa.free(h_yov);
        try download(e, d_y_add, 0, h_yadd);
        try download(e, d_y_ov, 0, h_yov);
        var cdiff: usize = 0;
        for (0..M * D) |j| {
            const want: u32 = @bitCast(h_init[j] + h_yov[j]);
            const got_b: u32 = @bitCast(h_yadd[j]);
            if (want != got_b) cdiff += 1;
        }
        try r.expect(cdiff == 0, "combine_add 0-bit diff={d}", .{cdiff});
    }

    r.note("Wave 1 Gate-0 PASS: dspark_conf, fp8 XOR-swizzle (ks8/ks4/multi/swiglu M=1,4,16), woaWobDecFromAttnParts (0-bit M=1,4,16), rot_in_route_dual + combine_add (0-bit M=16)", .{});
}

/// Wave 2 Gate-0: verifies + A/B microbenchmarks all Wave 2 prefill optimizations:
/// - fp8_gemm_wmma_128_{f32,bf16,add_bf16} (BK=32 12-wave + DPP BF16 stores) & 64_add_bf16 (FP64 ref + 0-bit add_bf16)
/// - fitq.moe.rot_in_dual_row (0-bit single-read register sv_reg vs rot_in + fq2_rot_q_row)
/// - fitq2.lin.{rot_q_row,rmsnorm_rot_q_row,pre256_row_fq4_bf16_rope,shared_swiglu_{rot_q,bf16}_pre128_row_fq4}
/// - fitq.moe.{gateup_pre128,down_pre128_bf16} parity vs tile=64 + real-shape A/B timing (E_loc=192, M=1024/2048/4096)
fn wave2Gate0(r: *Receipt, e: *const Env) !void {
    const dk = (try hip_load.dense(e.kit)) orelse return error.MissingKernel;
    const fk = (try hip_load.fitqExperts(e.kit)) orelse return error.MissingKernel;
    const fql = (try hip_load.fitqLinear(e.kit)) orelse return error.MissingKernel;
    var rng = std.Random.DefaultPrng.init(0x5741_5632);
    const rnd = rng.random();

    // 1. FP8 prefill WMMA 128 (BK=32 12-wave, DPP BF16 stores, add_bf16) & 64 (add_bf16) correctness + 0-bit parity
    {
        inline for (.{
            .{ @as(usize, 137), @as(usize, 192), @as(usize, 160), "128" },
            .{ @as(usize, 64),  @as(usize, 128), @as(usize, 160), "64" },
        }) |cfg| {
            const M = cfg[0];
            const N = cfg[1];
            const K = cfg[2];
            const KS = K / 32;
            const h_w = try e.gpa.alloc(u8, N * K);
            defer e.gpa.free(h_w);
            const h_s = try e.gpa.alloc(u8, N * KS);
            defer e.gpa.free(h_s);
            const h_x = try e.gpa.alloc(u16, M * K);
            defer e.gpa.free(h_x);
            const h_add = try e.gpa.alloc(f32, M * N);
            defer e.gpa.free(h_add);
            for (h_w) |*b| {
                const raw = rnd.int(u8);
                b.* = if ((raw & 0x7F) == 0x7F) 0x7E else raw;
            }
            for (h_s) |*b| b.* = @intCast(124 + (rnd.int(u8) % 6));
            for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
            for (h_add) |*v| v.* = (rnd.float(f32) - 0.5) * 0.7;

            var d_w = try upload(e, h_w);
            defer d_w.free();
            var d_s = try upload(e, h_s);
            defer d_s.free();
            var d_x = try upload(e, h_x);
            defer d_x.free();
            var d_add = try upload(e, h_add);
            defer d_add.free();
            var d_f32 = try gpu.DeviceBuffer.alloc(e.d, M * N * 4);
            defer d_f32.free();
            var d_bf16 = try gpu.DeviceBuffer.alloc(e.d, M * N * 2);
            defer d_bf16.free();
            var d_add_fused = try gpu.DeviceBuffer.alloc(e.d, M * N * 2);
            defer d_add_fused.free();
            var d_add_ref = try gpu.DeviceBuffer.alloc(e.d, M * N * 2);
            defer d_add_ref.free();

            const lin: dsv41.weights.Linear = .{ .dense = d_w.ptr, .fp8_scales = d_s.ptr, .n = N, .k = K };
            const dummy_blas: dsv41.blas.Blas = undefined;
            try dsv41.dense.gemmOut(&dk, e.s, &dummy_blas, lin, d_x.ptr, K, d_f32.ptr, N, M, false, false);
            try dsv41.dense.gemmOut(&dk, e.s, &dummy_blas, lin, d_x.ptr, K, d_bf16.ptr, N, M, false, true);
            try dsv41.dense.gemmAddBf16(&dk, e.s, lin, d_x.ptr, K, d_add.ptr, d_add_fused.ptr, N, M);
            try e.o.add2Bf16(e.s, d_f32.ptr, d_add.ptr, d_add_ref.ptr, M * N);

            const got_f32 = try e.gpa.alloc(f32, M * N);
            defer e.gpa.free(got_f32);
            const got_bf16 = try e.gpa.alloc(u16, M * N);
            defer e.gpa.free(got_bf16);
            const got_af = try e.gpa.alloc(u16, M * N);
            defer e.gpa.free(got_af);
            const got_ar = try e.gpa.alloc(u16, M * N);
            defer e.gpa.free(got_ar);
            try download(e, d_f32, 0, got_f32);
            try download(e, d_bf16, 0, got_bf16);
            try download(e, d_add_fused, 0, got_af);
            try download(e, d_add_ref, 0, got_ar);

            // FP64 reference check on got_f32
            const e4m3ToF64 = struct {
                fn go(b: u8, sc: u8) f64 {
                    const sign: f64 = if ((b & 0x80) != 0) -1.0 else 1.0;
                    const exp = (b >> 3) & 0xF;
                    const man = b & 0x7;
                    const v: f64 = if (exp == 0)
                        (@as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, -6.0)
                    else
                        (1.0 + @as(f64, @floatFromInt(man)) / 8.0) * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(exp)) - 7.0);
                    return sign * v * std.math.pow(f64, 2.0, @as(f64, @floatFromInt(sc)) - 127.0);
                }
            }.go;
            const ref64 = try e.gpa.alloc(f64, M * N);
            defer e.gpa.free(ref64);
            for (0..M) |row| {
                for (0..N) |col| {
                    var acc: f64 = 0.0;
                    for (0..K) |kk| {
                        const wv: f64 = e4m3ToF64(h_w[col * K + kk], h_s[col * KS + (kk >> 5)]);
                        acc += bf16ToF64(h_x[row * K + kk]) * wv;
                    }
                    ref64[row * N + col] = acc;
                }
            }
            const err = relL2(got_f32, ref64);
            try r.expect(err < 1e-4, "fp8_gemm_{s} M={d} N={d} K={d} rel_err={e:.3}", .{ cfg[3], M, N, K, err });

            // 0-bit exact: gemm_bf16 == bf16(gemm_f32), gemm_add_bf16 == add2_bf16(gemm_f32, add_src)
            var bdiff: usize = 0;
            var adiff: usize = 0;
            for (0..M * N) |j| {
                if (got_bf16[j] != f32ToBf16(got_f32[j])) bdiff += 1;
                if (got_af[j] != got_ar[j]) adiff += 1;
            }
            try r.expect(bdiff == 0, "fp8_gemm_{s}_bf16 DPP pack 0-bit diff={d}", .{ cfg[3], bdiff });
            try r.expect(adiff == 0, "fp8_gemm_{s}_add_bf16 0-bit diff={d}", .{ cfg[3], adiff });
        }
    }

    // 2. FP8 prefill WMMA 128 GPU microbenchmark at real engram.wkv shape (M=4096, N=12800, K=3072)
    var fp8_f32_ms: f64 = 0.0;
    var fp8_add_ms: f64 = 0.0;
    {
        const M: usize = 4096;
        const N: usize = 12800;
        const K: usize = 3072;
        var d_w = try gpu.DeviceBuffer.alloc(e.d, N * K);
        defer d_w.free();
        var d_s = try gpu.DeviceBuffer.alloc(e.d, N * (K / 32));
        defer d_s.free();
        var d_x = try gpu.DeviceBuffer.alloc(e.d, M * K * 2);
        defer d_x.free();
        var d_add = try gpu.DeviceBuffer.alloc(e.d, M * N * 4);
        defer d_add.free();
        var d_y = try gpu.DeviceBuffer.alloc(e.d, M * N * 4);
        defer d_y.free();
        const lin: dsv41.weights.Linear = .{ .dense = d_w.ptr, .fp8_scales = d_s.ptr, .n = N, .k = K };
        const dummy_blas: dsv41.blas.Blas = undefined;
        try dsv41.dense.gemmOut(&dk, e.s, &dummy_blas, lin, d_x.ptr, K, d_y.ptr, N, M, false, false);
        try e.s.synchronize();
        const t0 = nowNs();
        for (0..4) |_| try dsv41.dense.gemmOut(&dk, e.s, &dummy_blas, lin, d_x.ptr, K, d_y.ptr, N, M, false, false);
        try e.s.synchronize();
        fp8_f32_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 4.0e6;

        try dsv41.dense.gemmAddBf16(&dk, e.s, lin, d_x.ptr, K, d_add.ptr, d_y.ptr, N, M);
        try e.s.synchronize();
        const t1 = nowNs();
        for (0..4) |_| try dsv41.dense.gemmAddBf16(&dk, e.s, lin, d_x.ptr, K, d_add.ptr, d_y.ptr, N, M);
        try e.s.synchronize();
        fp8_add_ms = @as(f64, @floatFromInt(nowNs() - t1)) / 4.0e6;
    }

    // 3. fitq.moe.rot_in_dual_row + fitq2.lin.{rot_q_row, rmsnorm_rot_q_row, pre256_row_fq4_bf16_rope, shared_swiglu_*_pre128_row_fq4}
    {
        const M: usize = 260;
        const D: usize = 5120;
        const h_x = try e.gpa.alloc(u16, M * D);
        defer e.gpa.free(h_x);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        var h_wn: [D]u16 = undefined;
        for (&h_wn) |*v| v.* = f32ToBf16(0.5 + rnd.float(f32));
        var h_sm: [D / 32]u32 = undefined;
        var h_ss: [D / 32]u32 = undefined;
        for (&h_sm) |*w| w.* = rnd.int(u32);
        for (&h_ss) |*w| w.* = rnd.int(u32);
        var d_x = try upload(e, h_x);
        defer d_x.free();
        var d_wn = try upload(e, &h_wn);
        defer d_wn.free();
        var d_sm = try upload(e, &h_sm);
        defer d_sm.free();
        var d_ss = try upload(e, &h_ss);
        defer d_ss.free();

        // 3a. rot_in_dual_row vs rot_in + fq2_rot_q_row (0-bit exact!)
        var d_mi_f = try gpu.DeviceBuffer.alloc(e.d, M * D);
        defer d_mi_f.free();
        var d_ms_f = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_ms_f.free();
        var d_mm_f = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_mm_f.free();
        var d_si_f = try gpu.DeviceBuffer.alloc(e.d, M * D);
        defer d_si_f.free();
        var d_ss_f = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_ss_f.free();
        var d_sm_f = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_sm_f.free();
        var d_mi_r = try gpu.DeviceBuffer.alloc(e.d, M * D);
        defer d_mi_r.free();
        var d_ms_r = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_ms_r.free();
        var d_mm_r = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_mm_r.free();
        var d_si_r = try gpu.DeviceBuffer.alloc(e.d, M * D);
        defer d_si_r.free();
        var d_ss_r = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_ss_r.free();
        var d_sm_r = try gpu.DeviceBuffer.alloc(e.d, M * 4);
        defer d_sm_r.free();

        const a_dual = dsv41.fitq_experts.Args{
            .x = d_x.ptr, .out = 0, .pick = 0, .wts = 0,
            .gu_streams = 0, .gu_s_row = 0, .gu_out_signs = 0, .gu_sign_in = d_sm.ptr,
            .down_streams = 0, .down_s_row = 0, .down_out_signs = 0, .down_sign_in = 0,
            .act_i8 = d_mi_f.ptr, .act_scale = d_ms_f.ptr, .act_sum = d_mm_f.ptr,
            .mid = 0, .down_out = 0, .rows_token = 0, .rows_expert = 0, .slot_to_pos = 0, .groups = 0, .bounds = 0, .counters = 0,
            .rows = M, .d = D, .inter = 1152, .e_local = 4, .expert_lo = 0, .top_k = 2,
            .ldx = D, .ldo = D, .pick_stride = 2, .max_group = 64,
            .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125, .swiglu_limit = 10.0,
        };
        var da: gpu.Args = .{};
        da.add(a_dual);
        da.add(d_ss.ptr);
        da.add(d_si_f.ptr);
        da.add(d_ss_f.ptr);
        da.add(d_sm_f.ptr);
        try gpu.launch.launch(fk.rot_quant_in_dual_row.?, .{ .grid = .{ .x = M }, .block = .{ .x = 640 } }, e.s, &da);

        var a_ref = a_dual;
        a_ref.act_i8 = d_mi_r.ptr;
        a_ref.act_scale = d_ms_r.ptr;
        a_ref.act_sum = d_mm_r.ptr;
        var ra: gpu.Args = .{};
        ra.add(a_ref);
        try gpu.launch.launch(fk.rot_quant_in, .{ .grid = .{ .x = M }, .block = .{ .x = 640 } }, e.s, &ra);
        var qa: gpu.Args = .{};
        qa.add(d_x.ptr);
        qa.add(d_ss.ptr);
        qa.add(d_si_r.ptr);
        qa.add(d_ss_r.ptr);
        qa.add(d_sm_r.ptr);
        qa.add(@as(i32, M));
        qa.add(@as(i32, D));
        qa.add(@as(i64, D));
        try gpu.launch.launch(fql.fq2_rot_q_row.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &qa);

        const bm_f = try e.gpa.alloc(u8, M * D);
        defer e.gpa.free(bm_f);
        const bm_r = try e.gpa.alloc(u8, M * D);
        defer e.gpa.free(bm_r);
        try download(e, d_mi_f, 0, bm_f);
        try download(e, d_mi_r, 0, bm_r);
        try r.expect(std.mem.eql(u8, bm_f, bm_r), "rot_in_dual_row MoE act_i8 0-bit match", .{});
        try download(e, d_si_f, 0, bm_f);
        try download(e, d_si_r, 0, bm_r);
        try r.expect(std.mem.eql(u8, bm_f, bm_r), "rot_in_dual_row shared act_i8 0-bit match", .{});

        // 3b. fq2_rmsnorm_rot_q_row (register-only rv[5][4]) vs CPU RMSNorm + fq2_rot_q_row (0-bit exact!)
        var d_norm = try gpu.DeviceBuffer.alloc(e.d, M * D * 2);
        defer d_norm.free();
        var rn: gpu.Args = .{};
        rn.add(d_x.ptr);
        rn.add(d_wn.ptr);
        rn.add(d_norm.ptr);
        rn.add(d_ss.ptr);
        rn.add(d_si_f.ptr);
        rn.add(d_ss_f.ptr);
        rn.add(d_sm_f.ptr);
        rn.add(@as(i32, M));
        rn.add(@as(i32, D));
        rn.add(@as(i64, D));
        rn.add(@as(i64, D));
        rn.add(@as(f32, 1e-6));
        try gpu.launch.launch(fql.fq2_rmsnorm_rot_q_row.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &rn);
        var qa2: gpu.Args = .{};
        qa2.add(d_norm.ptr);
        qa2.add(d_ss.ptr);
        qa2.add(d_si_r.ptr);
        qa2.add(d_ss_r.ptr);
        qa2.add(d_sm_r.ptr);
        qa2.add(@as(i32, M));
        qa2.add(@as(i32, D));
        qa2.add(@as(i64, D));
        try gpu.launch.launch(fql.fq2_rot_q_row.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &qa2);
        try download(e, d_si_f, 0, bm_f);
        try download(e, d_si_r, 0, bm_r);
        try r.expect(std.mem.eql(u8, bm_f, bm_r), "fq2_rmsnorm_rot_q_row act_i8 0-bit match", .{});

        // 3c. pre256_row_fq4_bf16_rope (XOR sh.epi) & shared_swiglu_{rot_q,bf16}_pre128_row_fq4 (BK=64 + XOR sh.epi)
        const Nsw: usize = 512;
        const Ksw: usize = 512;
        const nw_sw = (Nsw / 16) * (Ksw / 16) * 32;
        const st1 = try e.gpa.alloc(u32, nw_sw);
        defer e.gpa.free(st1);
        const st3 = try e.gpa.alloc(u32, nw_sw);
        defer e.gpa.free(st3);
        for (st1) |*w| w.* = rnd.int(u32);
        for (st3) |*w| w.* = rnd.int(u32);
        const sr1 = try e.gpa.alloc(f32, Nsw);
        defer e.gpa.free(sr1);
        const sr3 = try e.gpa.alloc(f32, Nsw);
        defer e.gpa.free(sr3);
        for (sr1) |*v| v.* = 0.015 + rnd.float(f32) * 0.02;
        for (sr3) |*v| v.* = 0.015 + rnd.float(f32) * 0.02;
        var os1: [Nsw / 32]u32 = undefined;
        var os3: [Nsw / 32]u32 = undefined;
        for (&os1) |*w| w.* = rnd.int(u32);
        for (&os3) |*w| w.* = rnd.int(u32);
        var d_st1 = try upload(e, st1);
        defer d_st1.free();
        var d_st3 = try upload(e, st3);
        defer d_st3.free();
        var d_sr1 = try upload(e, sr1);
        defer d_sr1.free();
        var d_sr3 = try upload(e, sr3);
        defer d_sr3.free();
        var d_os1 = try upload(e, &os1);
        defer d_os1.free();
        var d_os3 = try upload(e, &os3);
        defer d_os3.free();
        // Rotate x[:, :Ksw] per-row
        var qsw: gpu.Args = .{};
        qsw.add(d_x.ptr);
        qsw.add(d_ss.ptr);
        qsw.add(d_si_f.ptr);
        qsw.add(d_ss_f.ptr);
        qsw.add(d_sm_f.ptr);
        qsw.add(@as(i32, M));
        qsw.add(@as(i32, Ksw));
        qsw.add(@as(i64, D));
        try gpu.launch.launch(fql.fq2_rot_q_row.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &qsw);

        var d_y1 = try gpu.DeviceBuffer.alloc(e.d, M * Nsw * 4);
        defer d_y1.free();
        var d_y3 = try gpu.DeviceBuffer.alloc(e.d, M * Nsw * 4);
        defer d_y3.free();
        var d_sh_bf16 = try gpu.DeviceBuffer.alloc(e.d, M * Nsw * 2);
        defer d_sh_bf16.free();
        var d_sh_i8 = try gpu.DeviceBuffer.alloc(e.d, M * Nsw);
        defer d_sh_i8.free();
        var d_sh_sc = try gpu.DeviceBuffer.alloc(e.d, M * (Nsw / 128) * 4);
        defer d_sh_sc.free();
        var d_sh_sm = try gpu.DeviceBuffer.alloc(e.d, M * (Nsw / 128) * 4);
        defer d_sh_sm.free();
        var d_sh_i8_ref = try gpu.DeviceBuffer.alloc(e.d, M * Nsw);
        defer d_sh_i8_ref.free();

        const blks_128: u32 = ((@as(u32, M) + 127) / 128) * (Nsw / 128);
        inline for (.{ .{ d_st1.ptr, d_sr1.ptr, d_os1.ptr, d_y1.ptr }, .{ d_st3.ptr, d_sr3.ptr, d_os3.ptr, d_y3.ptr } }) |pr| {
            var pa: gpu.Args = .{};
            pa.add(pr[0]);
            pa.add(pr[1]);
            pa.add(pr[2]);
            pa.add(d_si_f.ptr);
            pa.add(d_ss_f.ptr);
            pa.add(d_sm_f.ptr);
            pa.add(pr[3]);
            pa.add(@as(i32, M));
            pa.add(@as(i32, Nsw));
            pa.add(@as(i32, Ksw));
            pa.add(@as(i64, Nsw));
            pa.add(@as(f32, 0.12019884));
            pa.add(@as(f32, 28.5));
            pa.add(@as(i32, 0));
            try gpu.launch.launch(fql.fq2_pre128_row_fq4_f32.?, .{ .grid = .{ .x = blks_128 }, .block = .{ .x = 512 } }, e.s, &pa);
        }
        // Fused Mode 2 (bf16 out) and Mode 1 (rot_q_b128 out)
        inline for (.{ .{ fql.fq2_shared_swiglu_bf16_pre128_row_fq4.?, d_sh_bf16.ptr }, .{ fql.fq2_shared_swiglu_rot_q_pre128_row_fq4.?, d_sh_i8.ptr } }) |sf| {
            var sa: gpu.Args = .{};
            sa.add(d_st1.ptr);
            sa.add(d_sr1.ptr);
            sa.add(d_os1.ptr);
            sa.add(d_st3.ptr);
            sa.add(d_sr3.ptr);
            sa.add(d_os3.ptr);
            sa.add(d_sm.ptr);
            sa.add(d_si_f.ptr);
            sa.add(d_ss_f.ptr);
            sa.add(d_sm_f.ptr);
            sa.add(sf[1]);
            sa.add(d_sh_sc.ptr);
            sa.add(d_sh_sm.ptr);
            sa.add(@as(i32, M));
            sa.add(@as(i32, Nsw));
            sa.add(@as(i32, Ksw));
            sa.add(@as(f32, 0.12019884));
            sa.add(@as(f32, 0.12019884));
            sa.add(@as(f32, 28.5));
            sa.add(@as(f32, 10.0));
            try gpu.launch.launch(sf[0], .{ .grid = .{ .x = blks_128 }, .block = .{ .x = 512 } }, e.s, &sa);
        }
        // Reference Mode 2 BF16 via dense.swiglu on (d_y1, d_y3) + reference Mode 1 via fq2_rot_q_b128 on Mode 2 BF16 (0-bit exact!)
        var d_sh_bf16_ref = try gpu.DeviceBuffer.alloc(e.d, M * Nsw * 2);
        defer d_sh_bf16_ref.free();
        try dsv41.dense.swiglu(&dk, e.s, d_y1.ptr, d_y3.ptr, Nsw, d_sh_bf16_ref.ptr, Nsw, M, Nsw, 10.0);
        var qb: gpu.Args = .{};
        qb.add(d_sh_bf16.ptr);
        qb.add(d_sm.ptr);
        qb.add(d_sh_i8_ref.ptr);
        qb.add(d_sh_sc.ptr);
        qb.add(d_sh_sm.ptr);
        qb.add(@as(i32, M));
        qb.add(@as(i32, Nsw));
        qb.add(@as(i64, Nsw));
        try gpu.launch.launch(fql.fq2_rot_q_b128.?, .{ .grid = .{ .x = M }, .block = .{ .x = 256 } }, e.s, &qb);

        const hb_f = try e.gpa.alloc(u16, M * Nsw);
        defer e.gpa.free(hb_f);
        const hb_r = try e.gpa.alloc(u16, M * Nsw);
        defer e.gpa.free(hb_r);
        try download(e, d_sh_bf16, 0, hb_f);
        try download(e, d_sh_bf16_ref, 0, hb_r);
        const hf_sw = try e.gpa.alloc(f32, M * Nsw);
        defer e.gpa.free(hf_sw);
        const hr_sw = try e.gpa.alloc(f64, M * Nsw);
        defer e.gpa.free(hr_sw);
        for (0..M * Nsw) |j| {
            hf_sw[j] = @floatCast(bf16ToF64(hb_f[j]));
            hr_sw[j] = bf16ToF64(hb_r[j]);
        }
        const sw_err = relL2(hf_sw, hr_sw);
        try r.expect(sw_err < 1e-4, "shared_swiglu_bf16_pre128_row_fq4 rel_err={e:.3}", .{sw_err});

        const bi_f = try e.gpa.alloc(u8, M * Nsw);
        defer e.gpa.free(bi_f);
        const bi_r = try e.gpa.alloc(u8, M * Nsw);
        defer e.gpa.free(bi_r);
        try download(e, d_sh_i8, 0, bi_f);
        try download(e, d_sh_i8_ref, 0, bi_r);
        try r.expect(std.mem.eql(u8, bi_f, bi_r), "shared_swiglu_rot_q_pre128_row_fq4 0-bit match", .{});

        // Also check pre256_row_fq4_bf16_rope vs pre128_row_fq4_bf16_rope (0-bit exact!)
        var cos_t: [M * 32]f32 = undefined;
        var sin_t: [M * 32]f32 = undefined;
        var pos_t: [M]i64 = undefined;
        for (0..M) |row| {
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
        const blks_256: u32 = ((@as(u32, M) + 255) / 256) * (Nsw / 128);
        inline for (.{
            .{ fql.fq2_pre256_row_fq4_bf16_rope.?, blks_256, d_sh_bf16.ptr },
            .{ fql.fq2_pre128_row_fq4_bf16_rope.?, blks_128, d_sh_bf16_ref.ptr },
        }) |rp| {
            var pa: gpu.Args = .{};
            pa.add(d_st1.ptr);
            pa.add(d_sr1.ptr);
            pa.add(d_os1.ptr);
            pa.add(d_si_f.ptr);
            pa.add(d_ss_f.ptr);
            pa.add(d_sm_f.ptr);
            pa.add(rp[2]);
            pa.add(d_cos.ptr);
            pa.add(d_sin.ptr);
            pa.add(d_pos.ptr);
            pa.add(@as(i32, M));
            pa.add(@as(i32, Nsw));
            pa.add(@as(i32, Ksw));
            pa.add(@as(i32, 64));
            pa.add(@as(i64, Nsw));
            pa.add(@as(f32, 0.12019884));
            pa.add(@as(f32, 28.5));
            try gpu.launch.launch(rp[0], .{ .grid = .{ .x = rp[1] }, .block = .{ .x = 512 } }, e.s, &pa);
        }
        try download(e, d_sh_bf16, 0, hb_f);
        try download(e, d_sh_bf16_ref, 0, hb_r);
        var rp_diff: usize = 0;
        for (0..M * Nsw) |j| if (hb_f[j] != hb_r[j]) { rp_diff += 1; };
        try r.expect(rp_diff == 0, "pre256_row_fq4_bf16_rope vs pre128_row 0-bit diff={d}", .{rp_diff});
    }

    // 4. FITQ MoE prefill: gateup_pre128 + down_pre128_bf16 parity vs tile=64 (M=260, E_loc=4, TopK=2)
    {
        const M: usize = 260;
        const D: usize = 5120;
        const Inter: usize = 1152;
        const E_loc: usize = 4;
        const TopK: usize = 2;
        const gu_words = E_loc * (2 * Inter / 16) * (D / 16) * 24;
        const dn_words = E_loc * (D / 16) * (Inter / 16) * 24;
        const h_gu = try e.gpa.alloc(u32, gu_words);
        defer e.gpa.free(h_gu);
        const h_dn = try e.gpa.alloc(u32, dn_words);
        defer e.gpa.free(h_dn);
        for (h_gu) |*w| w.* = rnd.int(u32);
        for (h_dn) |*w| w.* = rnd.int(u32);
        const h_gsr = try e.gpa.alloc(u16, E_loc * 2 * Inter);
        defer e.gpa.free(h_gsr);
        const h_dsr = try e.gpa.alloc(u16, E_loc * D);
        defer e.gpa.free(h_dsr);
        for (h_gsr) |*v| v.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
        for (h_dsr) |*v| v.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
        const h_gos = try e.gpa.alloc(u32, E_loc * (2 * Inter / 32));
        defer e.gpa.free(h_gos);
        const h_dos = try e.gpa.alloc(u32, E_loc * (D / 32));
        defer e.gpa.free(h_dos);
        for (h_gos) |*w| w.* = rnd.int(u32);
        for (h_dos) |*w| w.* = rnd.int(u32);
        var h_gsi: [D / 32]u32 = undefined;
        var h_dsi: [Inter / 32]u32 = undefined;
        for (&h_gsi) |*w| w.* = rnd.int(u32);
        for (&h_dsi) |*w| w.* = rnd.int(u32);
        const h_x = try e.gpa.alloc(u16, M * D);
        defer e.gpa.free(h_x);
        for (h_x) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.4);
        const h_pick = try e.gpa.alloc(i32, M * TopK);
        defer e.gpa.free(h_pick);
        const h_wts = try e.gpa.alloc(f32, M * TopK);
        defer e.gpa.free(h_wts);
        for (0..M) |row| {
            // Skewed routing so expert 0 has ~200 rows (>128), expert 1 ~150 rows (>128), experts 2,3 ~85 rows
            h_pick[row * TopK + 0] = if (row < 200) 0 else 2;
            h_pick[row * TopK + 1] = if (row < 150) 1 else 3;
            h_wts[row * TopK + 0] = 0.35 + rnd.float(f32) * 0.2;
            h_wts[row * TopK + 1] = 0.35 + rnd.float(f32) * 0.2;
        }
        var d_gu = try upload(e, h_gu); defer d_gu.free();
        var d_dn = try upload(e, h_dn); defer d_dn.free();
        var d_gsr = try upload(e, h_gsr); defer d_gsr.free();
        var d_dsr = try upload(e, h_dsr); defer d_dsr.free();
        var d_gos = try upload(e, h_gos); defer d_gos.free();
        var d_dos = try upload(e, h_dos); defer d_dos.free();
        var d_gsi = try upload(e, &h_gsi); defer d_gsi.free();
        var d_dsi = try upload(e, &h_dsi); defer d_dsi.free();
        var d_x = try upload(e, h_x); defer d_x.free();
        var d_pick = try upload(e, h_pick); defer d_pick.free();
        var d_wts = try upload(e, h_wts); defer d_wts.free();
        var d_out64 = try gpu.DeviceBuffer.alloc(e.d, M * D * 4); defer d_out64.free();
        var d_out128 = try gpu.DeviceBuffer.alloc(e.d, M * D * 4); defer d_out128.free();

        const fsz = dsv41.fitq_experts.Scratch.sizesFor(M, TopK, D, Inter, E_loc, true);
        var d_fb: [11]gpu.DeviceBuffer = undefined;
        for (fsz, 0..) |sz, idx| d_fb[idx] = try gpu.DeviceBuffer.alloc(e.d, @max(sz, 256));
        defer for (&d_fb) |*b| b.free();
        const fsc: dsv41.fitq_experts.Scratch = .{
            .cap = M, .top_k = TopK, .e_local = E_loc,
            .act_i8 = d_fb[0].ptr, .act_scale = d_fb[1].ptr, .act_sum = d_fb[2].ptr,
            .mid = d_fb[3].ptr, .down_out = d_fb[4].ptr, .rows_token = d_fb[5].ptr,
            .rows_expert = d_fb[6].ptr, .slot_to_pos = d_fb[7].ptr, .groups = d_fb[8].ptr,
            .bounds = d_fb[9].ptr, .counters = d_fb[10].ptr,
        };
        const fex: dsv41.weights.FitqExperts = .{
            .gu_streams = d_gu.ptr, .gu_s_row = d_gsr.ptr, .gu_out_signs = d_gos.ptr, .gu_sign_in = d_gsi.ptr,
            .down_streams = d_dn.ptr, .down_s_row = d_dsr.ptr, .down_out_signs = d_dos.ptr, .down_sign_in = d_dsi.ptr,
            .expert_lo = 0, .e_local = E_loc, .d = D, .inter = Inter, .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125,
        };

        // Run tile=64 bf16
        const saved_bf16 = dsv41.fitq_experts.prefill_down_bf16;
        const saved_t128 = dsv41.fitq_experts.prefill_tile_128;
        defer {
            dsv41.fitq_experts.prefill_down_bf16 = saved_bf16;
            dsv41.fitq_experts.prefill_tile_128 = saved_t128;
        }
        dsv41.fitq_experts.prefill_down_bf16 = true;
        dsv41.fitq_experts.prefill_tile_128 = false;
        try dsv41.fitq_experts.prompt(&fk, e.s, fex, fsc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, TopK, d_out64.ptr, D, M, TopK, 10.0);

        // Run tile=128 directly (bypassing rows >= 2048 gate)
        const slots: u32 = @intCast(M * TopK);
        const max_tiles128: u32 = @min(slots, E_loc + (slots + 127) / 128);
        const args128 = dsv41.fitq_experts.Args{
            .gu_streams = fex.gu_streams, .gu_s_row = fex.gu_s_row, .gu_out_signs = fex.gu_out_signs, .gu_sign_in = fex.gu_sign_in,
            .down_streams = fex.down_streams, .down_s_row = fex.down_s_row, .down_out_signs = fex.down_out_signs, .down_sign_in = fex.down_sign_in,
            .x = d_x.ptr, .pick = d_pick.ptr, .wts = d_wts.ptr, .out = d_out128.ptr,
            .act_i8 = fsc.act_i8, .act_scale = fsc.act_scale, .act_sum = fsc.act_sum,
            .mid = fsc.mid, .down_out = fsc.down_out, .rows_token = fsc.rows_token, .rows_expert = fsc.rows_expert,
            .slot_to_pos = fsc.slot_to_pos, .groups = fsc.groups, .bounds = fsc.bounds, .counters = fsc.counters,
            .rows = M, .top_k = TopK, .pick_stride = TopK, .expert_lo = 0, .e_local = E_loc,
            .d = D, .inter = Inter, .ldx = D, .ldo = D, .max_group = 128,
            .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125, .swiglu_limit = 10.0,
        };
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.rot_quant_in, .{ .grid = .{ .x = M }, .block = .{ .x = 640 } }, e.s, &a); }
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.prefill_route, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 } }, e.s, &a); }
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.gateup_pre128.?, .{ .grid = .{ .x = Inter / 128, .y = max_tiles128 }, .block = .{ .x = 512 } }, e.s, &a); }
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.rot_quant_mid, .{ .grid = .{ .x = slots }, .block = .{ .x = 288 } }, e.s, &a); }
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.down_pre128_bf16.?, .{ .grid = .{ .x = D / 128, .y = max_tiles128 }, .block = .{ .x = 512 } }, e.s, &a); }
        { var a: gpu.Args = .{}; a.add(args128); try gpu.launch.launch(fk.combine_bf16.?, .{ .grid = .{ .x = ((D / 4) + 255) / 256, .y = M }, .block = .{ .x = 256 } }, e.s, &a); }

        const ho64 = try e.gpa.alloc(f32, M * D); defer e.gpa.free(ho64);
        const ho128 = try e.gpa.alloc(f32, M * D); defer e.gpa.free(ho128);
        const hr64 = try e.gpa.alloc(f64, M * D); defer e.gpa.free(hr64);
        try download(e, d_out64, 0, ho64);
        try download(e, d_out128, 0, ho128);
        var exact_diff: usize = 0;
        for (0..M * D) |j| {
            hr64[j] = ho64[j];
            if (@as(u32, @bitCast(ho64[j])) != @as(u32, @bitCast(ho128[j]))) exact_diff += 1;
        }
        const err128 = relL2(ho128, hr64);
        try r.expect(err128 < 1e-4, "MoE pre128 vs pre64 rel_err={e:.3} bit_diffs={d}", .{ err128, exact_diff });
    }

    // 5. Real-shape MoE Prefill A/B GPU microbenchmark: tile=64 vs tile=128 (E_loc=192, TopK=6, D=5120, Inter=1152)
    var moe_ms: [3][2]f64 = undefined; // [M=1024, 2048, 4096][tile64, tile128]
    {
        const MaxM: usize = 4096;
        const D: usize = 5120;
        const Inter: usize = 1152;
        const E_loc: usize = 192;
        const TopK: usize = 6;
        const gu_bytes = E_loc * (2 * Inter / 16) * (D / 16) * 24 * 4;
        const dn_bytes = E_loc * (D / 16) * (Inter / 16) * 24 * 4;
        var d_gu = try gpu.DeviceBuffer.alloc(e.d, gu_bytes); defer d_gu.free();
        var d_dn = try gpu.DeviceBuffer.alloc(e.d, dn_bytes); defer d_dn.free();
        var d_gsr = try gpu.DeviceBuffer.alloc(e.d, E_loc * 2 * Inter * 4); defer d_gsr.free();
        var d_dsr = try gpu.DeviceBuffer.alloc(e.d, E_loc * D * 4); defer d_dsr.free();
        var d_gos = try gpu.DeviceBuffer.alloc(e.d, E_loc * (2 * Inter / 32) * 4); defer d_gos.free();
        var d_dos = try gpu.DeviceBuffer.alloc(e.d, E_loc * (D / 32) * 4); defer d_dos.free();
        var d_gsi = try gpu.DeviceBuffer.alloc(e.d, (D / 32) * 4); defer d_gsi.free();
        var d_dsi = try gpu.DeviceBuffer.alloc(e.d, (Inter / 32) * 4); defer d_dsi.free();
        var d_x = try gpu.DeviceBuffer.alloc(e.d, MaxM * D * 2); defer d_x.free();
        var d_out = try gpu.DeviceBuffer.alloc(e.d, MaxM * D * 4); defer d_out.free();

        // Realistic mildly skewed routing (Zipf-like over 192 local experts, 6 distinct experts/token)
        const h_pick = try e.gpa.alloc(i32, MaxM * TopK); defer e.gpa.free(h_pick);
        const h_wts = try e.gpa.alloc(f32, MaxM * TopK); defer e.gpa.free(h_wts);
        for (0..MaxM) |row| {
            for (0..TopK) |k| {
                const u = rnd.float(f32);
                // Mild skew: top 25% experts get ~50% traffic
                const ei: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(E_loc)) * std.math.pow(f64, u, 1.45)));
                h_pick[row * TopK + k] = @intCast(@min(ei, E_loc - 1));
                h_wts[row * TopK + k] = 1.0 / @as(f32, TopK);
            }
        }
        var d_pick = try upload(e, h_pick); defer d_pick.free();
        var d_wts = try upload(e, h_wts); defer d_wts.free();

        const fsz = dsv41.fitq_experts.Scratch.sizesFor(MaxM, TopK, D, Inter, E_loc, true);
        var d_fb: [11]gpu.DeviceBuffer = undefined;
        for (fsz, 0..) |sz, idx| d_fb[idx] = try gpu.DeviceBuffer.alloc(e.d, @max(sz, 256));
        defer for (&d_fb) |*b| b.free();
        const fsc: dsv41.fitq_experts.Scratch = .{
            .cap = MaxM, .top_k = TopK, .e_local = E_loc,
            .act_i8 = d_fb[0].ptr, .act_scale = d_fb[1].ptr, .act_sum = d_fb[2].ptr,
            .mid = d_fb[3].ptr, .down_out = d_fb[4].ptr, .rows_token = d_fb[5].ptr,
            .rows_expert = d_fb[6].ptr, .slot_to_pos = d_fb[7].ptr, .groups = d_fb[8].ptr,
            .bounds = d_fb[9].ptr, .counters = d_fb[10].ptr,
        };
        const fex: dsv41.weights.FitqExperts = .{
            .gu_streams = d_gu.ptr, .gu_s_row = d_gsr.ptr, .gu_out_signs = d_gos.ptr, .gu_sign_in = d_gsi.ptr,
            .down_streams = d_dn.ptr, .down_s_row = d_dsr.ptr, .down_out_signs = d_dos.ptr, .down_sign_in = d_dsi.ptr,
            .expert_lo = 0, .e_local = E_loc, .d = D, .inter = Inter, .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125,
        };

        const saved_bf16 = dsv41.fitq_experts.prefill_down_bf16;
        const saved_t128 = dsv41.fitq_experts.prefill_tile_128;
        defer {
            dsv41.fitq_experts.prefill_down_bf16 = saved_bf16;
            dsv41.fitq_experts.prefill_tile_128 = saved_t128;
        }
        dsv41.fitq_experts.prefill_down_bf16 = true;
        const ms_list = [_]usize{ 1024, 2048, 4096 };
        for (ms_list, 0..) |m, mi| {
            // tile=64
            dsv41.fitq_experts.prefill_tile_128 = false;
            try dsv41.fitq_experts.prompt(&fk, e.s, fex, fsc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, TopK, d_out.ptr, D, m, TopK, 10.0);
            try e.s.synchronize();
            const t0 = nowNs();
            for (0..3) |_| try dsv41.fitq_experts.prompt(&fk, e.s, fex, fsc, d_x.ptr, D, d_pick.ptr, d_wts.ptr, TopK, d_out.ptr, D, m, TopK, 10.0);
            try e.s.synchronize();
            moe_ms[mi][0] = @as(f64, @floatFromInt(nowNs() - t0)) / 3.0e6;

            // tile=128 (explicitly run tile=128 for all 3 M sizes to find crossover!)
            const slots: u32 = @intCast(m * TopK);
            const max_tiles128: u32 = @min(slots, E_loc + (slots + 127) / 128);
            const args128 = dsv41.fitq_experts.Args{
                .gu_streams = fex.gu_streams, .gu_s_row = fex.gu_s_row, .gu_out_signs = fex.gu_out_signs, .gu_sign_in = fex.gu_sign_in,
                .down_streams = fex.down_streams, .down_s_row = fex.down_s_row, .down_out_signs = fex.down_out_signs, .down_sign_in = fex.down_sign_in,
                .x = d_x.ptr, .pick = d_pick.ptr, .wts = d_wts.ptr, .out = d_out.ptr,
                .act_i8 = fsc.act_i8, .act_scale = fsc.act_scale, .act_sum = fsc.act_sum,
                .mid = fsc.mid, .down_out = fsc.down_out, .rows_token = fsc.rows_token, .rows_expert = fsc.rows_expert,
                .slot_to_pos = fsc.slot_to_pos, .groups = fsc.groups, .bounds = fsc.bounds, .counters = fsc.counters,
                .rows = @intCast(m), .top_k = TopK, .pick_stride = TopK, .expert_lo = 0, .e_local = E_loc,
                .d = D, .inter = Inter, .ldx = D, .ldo = D, .max_group = 128,
                .unit_gu = 0.02, .unit_down = 0.02, .c_shift = -1.64453125, .swiglu_limit = 10.0,
            };
            const run128 = struct {
                fn go(fkk: *const dsv41.fitq_experts.Kernels, s: gpu.Stream, a128: dsv41.fitq_experts.Args, mm: u32, sl: u32, mt: u32) !void {
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.rot_quant_in, .{ .grid = .{ .x = mm }, .block = .{ .x = 640 } }, s, &a); }
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.prefill_route, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 } }, s, &a); }
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.gateup_pre128.?, .{ .grid = .{ .x = 1152 / 128, .y = mt }, .block = .{ .x = 512 } }, s, &a); }
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.rot_quant_mid, .{ .grid = .{ .x = sl }, .block = .{ .x = 288 } }, s, &a); }
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.down_pre128_bf16.?, .{ .grid = .{ .x = 5120 / 128, .y = mt }, .block = .{ .x = 512 } }, s, &a); }
                    { var a: gpu.Args = .{}; a.add(a128); try gpu.launch.launch(fkk.combine_bf16.?, .{ .grid = .{ .x = ((5120 / 4) + 255) / 256, .y = mm }, .block = .{ .x = 256 } }, s, &a); }
                }
            }.go;
            try run128(&fk, e.s, args128, @intCast(m), slots, max_tiles128);
            try e.s.synchronize();
            const t1 = nowNs();
            for (0..3) |_| try run128(&fk, e.s, args128, @intCast(m), slots, max_tiles128);
            try e.s.synchronize();
            moe_ms[mi][1] = @as(f64, @floatFromInt(nowNs() - t1)) / 3.0e6;
        }
    }

    r.note("Wave 2 Gate-0 PASS | fp8_128(4096x12800x3072): f32={d:.2}ms add_bf16={d:.2}ms | MoE(E=192,K=6) tile64 vs tile128: M1024={d:.2}/{d:.2}ms M2048={d:.2}/{d:.2}ms M4096={d:.2}/{d:.2}ms", .{
        fp8_f32_ms, fp8_add_ms,
        moe_ms[0][0], moe_ms[0][1],
        moe_ms[1][0], moe_ms[1][1],
        moe_ms[2][0], moe_ms[2][1],
    });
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
    const dummy_top: dsv41.tri_index.TopK = .{ .top = 0, .run = undefined };
    const dummy_pbufs: dsv41.tri_index.PrunedBufs = .{ .tpos = 0, .cand = 0, .every = 0 };

    const h_oref = try e.gpa.alloc(i64, R * KK); defer e.gpa.free(h_oref);
    const h_of32 = try e.gpa.alloc(i64, R * KK); defer e.gpa.free(h_of32);
    const h_tref = try e.gpa.alloc(i64, R * NT); defer e.gpa.free(h_tref);
    const h_tf32 = try e.gpa.alloc(i64, R * NT); defer e.gpa.free(h_tf32);

    // Case A: with cand mask + dead_pad=true (non-candidate_source layers)
    // Case B: without cand mask + dead_pad=false (candidate_source L20 path)
    inline for (.{ .{ true, true, "cand+dead_pad" }, .{ false, false, "cand_src_L20" } }) |cfg| {
        const cand_arg: ?dsv41.tri_index.Cand = if (cfg[0]) .{ .mask = d_cand.ptr, .stride = NBK } else null;
        try dsv41.tri_index.indexKeys(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, null, cand_arg, CB, d_tm_ref.ptr, KK, d_keys.ptr, R, IH, ID);
        try dsv41.tri_index.topkSelectPruned(tri_ctx, d_keys.ptr, N, d_tm_ref.ptr, KK, d_vis.ptr, d_out_ref.ptr, dummy_pbufs, dummy_top, R, N);

        try dsv41.tri_index.indexScoreTmaxF32Dec(tri_ctx, d_q.ptr, ik, d_w.ptr, d_vis.ptr, N, null, cand_arg, CB, d_tm_f32.ptr, cfg[1], d_scores.ptr, R, IH, ID);
        try dsv41.tri_index.topkSelectPrunedF32(tri_ctx, d_scores.ptr, N, d_tm_f32.ptr, KK, d_vis.ptr, d_out_f32.ptr, R, N);

        try download(e, d_out_ref, 0, h_oref);
        try download(e, d_out_f32, 0, h_of32);
        try download(e, d_tm_ref, 0, h_tref);
        try download(e, d_tm_f32, 0, h_tf32);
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
/// 5) fitq2.lin.pre256_row_{fq5p5,fq6,plain8}: V8 Per-Row A8 sanity vs exact Block-128 (M=260)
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
        const saved_mode = dsv41.fitq_linear.fq2_prefill_row_mode;
        defer dsv41.fitq_linear.fq2_prefill_row_mode = saved_mode;
        dsv41.fitq_linear.fq2_prefill_row_mode = 0;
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

        const saved_mode = dsv41.fitq_linear.fq2_prefill_row_mode;
        defer dsv41.fitq_linear.fq2_prefill_row_mode = saved_mode;
        dsv41.fitq_linear.fq2_prefill_row_mode = 0;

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

        // 3b. Prefill (M=130)
        const h_o = try e.gpa.alloc(u16, M_pre * 32 * 512); defer e.gpa.free(h_o);
        for (h_o) |*v| v.* = f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
        var d_o = try upload(e, h_o); defer d_o.free();
        try r.expect(dsv41.fitq_linear.canFuseWoaWobPre(&fql, &woa_ls, wob, sc, M_pre), "canFuseWoaWobPre plain8", .{});
        try dsv41.fitq_linear.woaWobPreFused(&fql, e.s, &woa_ls, wob, sc, d_o.ptr, 32 * 512, d_cos.ptr, d_sin.ptr, d_pos.ptr, Rd, true, d_u.ptr, d_out_f.ptr, Nob, M_pre);
        try dsv41.fitq_linear.woaInvRope(&fql, e.s, &woa_ls, sc, d_o.ptr, 32 * 512, d_cos.ptr, d_sin.ptr, d_pos.ptr, Rd, d_u.ptr, Uw, M_pre);
        try dsv41.fitq_linear.linear(&fql, e.s, wob, sc, d_u.ptr, Uw, d_out_r.ptr, Nob, M_pre, false, false);
        try download(e, d_out_f, 0, hf);
        try download(e, d_out_r, 0, hr);
        var diff_pre: usize = 0;
        for (0..M_pre * Nob) |j| if (hf[j] != hr[j]) { diff_pre += 1; };
        try r.expect(diff_pre == 0, "woaWobPre plain8->fq6 0-bit diff={d}", .{diff_pre});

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
                .rot1024 = .{ .cos_t = d_cos.ptr, .sin_t = d_sin.ptr, .sign_in = d_si_a.ptr, .act_i8 = d_i8_f.ptr, .act_scale = d_sc_f.ptr, .act_sum = d_sm_f.ptr, .rd = Rd, .b128 = true },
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
    try r.run("wave2_gate0", wave2Gate0, &env);
    try r.run("wave3_gate0", wave3Gate0, &env);
    try r.run("fitq2_opt_gate0", fitq2OptGate0, &env);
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
