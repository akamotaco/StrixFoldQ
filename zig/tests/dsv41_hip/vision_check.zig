//! tf-dsv41-vision-check: the HIP vision tower against the host reference's dumps (tools/dsv41-hip/vision-reference).
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const vit = dsv41.vit_hip;
const picture = dsv41.picture;
const hip_load = dsv41.hip_load;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

const Case = struct {
    name: []const u8,
    dir: []const u8,
    width: usize,
    height: usize,
    grid: picture.Grid,
};

fn readCase(a: std.mem.Allocator, io: std.Io, root: []const u8, name: []const u8) !Case {
    const dir = try std.fs.path.join(a, &.{ root, name });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "grid.json" }), a, .limited(1 << 16));
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    const o = v.object;
    const f = struct {
        fn get(obj: std.json.ObjectMap, key: []const u8) !usize {
            const x = obj.get(key) orelse return error.BadGrid;
            return @intCast(x.integer);
        }
    };
    return .{ .name = name, .dir = dir, .width = try f.get(o, "width"), .height = try f.get(o, "height"), .grid = .{
        .best_h = try f.get(o, "best_h"),
        .best_w = try f.get(o, "best_w"),
        .n_vit_h = try f.get(o, "n_vit_h"),
        .n_vit_w = try f.get(o, "n_vit_w"),
        .n_llm_h = try f.get(o, "n_llm_h"),
        .n_llm_w = try f.get(o, "n_llm_w"),
    } };
}

fn readFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name }), a, .limited(1 << 31));
}

/// The first difference of two arrays of `elem`-byte values laid out `cols` a row ("" when equal).
fn firstDiff(a: std.mem.Allocator, got: []const u8, want: []const u8, elem: usize, cols: usize) ![]const u8 {
    if (got.len != want.len) return std.fmt.allocPrint(a, "{d} bytes, wanted {d}", .{ got.len, want.len });
    const i = std.mem.indexOfDiff(u8, got, want) orelse return "";
    const e = i / elem;
    var differ: usize = 0;
    var k: usize = 0;
    while (k < got.len) : (k += elem) {
        if (!std.mem.eql(u8, got[k..][0..elem], want[k..][0..elem])) differ += 1;
    }
    const gv: u32 = if (elem == 2) std.mem.readInt(u16, got[e * 2 ..][0..2], .little) else std.mem.readInt(u32, got[e * 4 ..][0..4], .little);
    const wv: u32 = if (elem == 2) std.mem.readInt(u16, want[e * 2 ..][0..2], .little) else std.mem.readInt(u32, want[e * 4 ..][0..4], .little);
    return std.fmt.allocPrint(a, "first difference at row {d} column {d}: 0x{x} vs 0x{x}; {d} of {d} values differ", .{ e / cols, e % cols, gv, wv, differ, got.len / elem });
}

const Probed = struct {
    a: std.mem.Allocator,
    io: std.Io,
    d: *const gpu.Driver,
    s: gpu.Stream,
    case: *const Case,
    host: std.ArrayList(u8) = .empty,
    checked: usize = 0,
    failed: usize = 0,

    fn probe(ctx: *anyopaque, what: []const u8, index: usize, ptr: u64, bytes: usize) anyerror!void {
        const p: *Probed = @ptrCast(@alignCast(ctx));
        var name_buf: [32]u8 = undefined;
        const name = if (std.mem.eql(u8, what, "block"))
            try std.fmt.bufPrint(&name_buf, "block{d:0>2}.bf16", .{index})
        else if (std.mem.eql(u8, what, "cos") or std.mem.eql(u8, what, "sin"))
            try std.fmt.bufPrint(&name_buf, "{s}.f32", .{what})
        else
            try std.fmt.bufPrint(&name_buf, "{s}.bf16", .{what});
        try p.s.synchronize();
        try p.host.resize(p.a, bytes);
        try gpu.copyD2H(p.d, p.host.items, ptr);
        const want = try readFile(p.a, p.io, p.case.dir, name);
        defer p.a.free(want);
        const f32s = std.mem.endsWith(u8, name, ".f32");
        const cols: usize = if (f32s) 32 else if (std.mem.eql(u8, what, "rows")) vit.model_dim else vit.dim;
        const diff = try firstDiff(p.a, p.host.items, want, if (f32s) 4 else 2, cols);
        p.checked += 1;
        if (diff.len != 0) {
            p.failed += 1;
            std.debug.print("  FAIL {s} {s}: {s}\n", .{ p.case.name, name, diff });
        }
    }
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var golden: ?[]const u8 = null;
    var kit_dir: ?[]const u8 = null;
    var weights: ?[]const u8 = null;
    var out: ?[]const u8 = null;
    var prep_only = false;
    var bench = false;
    var cases: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--prep-only")) {
            prep_only = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--bench")) {
            bench = true;
            continue;
        }
        if (i + 1 >= args.len) break;
        const val = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, arg, "--golden")) golden = val else if (std.mem.eql(u8, arg, "--kit")) kit_dir = val else if (std.mem.eql(u8, arg, "--weights")) weights = val else if (std.mem.eql(u8, arg, "--out")) out = val else if (std.mem.eql(u8, arg, "--case")) try cases.append(a, val);
    }
    if (bench) {
        if (kit_dir == null or weights == null) {
            std.debug.print("usage: tf-dsv41-vision-check --bench --kit DIR --weights DIR\n", .{});
            return 2;
        }
        return runBench(a, io, kit_dir.?, weights.?);
    }
    if (golden == null or (!prep_only and (kit_dir == null or weights == null))) {
        std.debug.print("usage: tf-dsv41-vision-check --golden DIR [--kit DIR --weights DIR] [--case NAME]... [--out DIR] [--prep-only]\n", .{});
        return 2;
    }
    // every case folder of --golden (vision-reference: grid.json, rgb.u8, patches.bf16, each step's .bf16 / .f32)
    if (cases.items.len == 0) {
        var dir = try std.Io.Dir.cwd().openDir(io, golden.?, .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |e| {
            if (e.kind != .directory) continue;
            const has = std.Io.Dir.cwd().access(io, try std.fs.path.join(a, &.{ golden.?, e.name, "grid.json" }), .{});
            if (has) |_| try cases.append(a, try a.dupe(u8, e.name)) else |_| {}
        }
        std.mem.sort([]const u8, cases.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
    }

    var failed: usize = 0;
    // prep (no GPU): picture.zig's grid and patches of rgb.u8 against grid.json's and patches.bf16
    for (cases.items) |name| {
        const c = try readCase(a, io, golden.?, name);
        const rgb_bytes = try readFile(a, io, c.dir, "rgb.u8");
        const want = try readFile(a, io, c.dir, "patches.bf16");
        var pic = try picture.fromRgb(a, .{ .w = c.width, .h = c.height, .px = rgb_bytes }, .{});
        const grid_ok = std.meta.eql(pic.grid, c.grid);
        const diff = try firstDiff(a, std.mem.sliceAsBytes(pic.patches), want, 2, vit.patch_in);
        const ok = grid_ok and diff.len == 0;
        if (!ok) failed += 1;
        std.debug.print("{s} prep {s}: {d}x{d} -> vit {d}x{d}, llm {d}x{d}{s}{s}\n", .{ if (ok) "PASS" else "FAIL", name, c.width, c.height, pic.grid.n_vit_h, pic.grid.n_vit_w, pic.grid.n_llm_h, pic.grid.n_llm_w, if (grid_ok) "" else " (grid differs)", diff });
        pic.deinit(a);
    }
    if (prep_only) return if (failed == 0) 0 else 1;

    // the GPU to itself (the pair stopped): the timed encodes below are its alone
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(a, io, &d, kit_dir.?, caps.archName(), .{});
    defer kit.deinit();
    var kernels = (try hip_load.vision(kit)) orelse {
        std.debug.print("the kit at {s} has no vision.* kernels\n", .{kit_dir.?});
        return 1;
    };
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    const t_open = nowNs();
    var tower = try vit.Tower.open(a, io, &d, s, weights.?, &kernels);
    defer tower.close();
    const cells = vit.maxCells(1024);
    try tower.reserve(cells * 9, cells);
    std.debug.print("kit {s} (manifest {s}); tower {d} MiB on the device (weights {d} MiB), opened in {d} ms\n", .{ kit_dir.?, &kit.manifest_sha256, tower.bytes() >> 20, tower.weight_bytes >> 20, (nowNs() - t_open) / std.time.ns_per_ms });
    var span = try gpu.DeviceBuffer.alloc(&d, 1024 * vit.model_dim * 2);
    defer span.free();

    // the tower: a probe on each of 37 steps, then the span, each against its file (the first difference named)
    for (cases.items) |name| {
        const c = try readCase(a, io, golden.?, name);
        const read = try readFile(a, io, c.dir, "patches.bf16");
        const patches_bytes = try a.alignedAlloc(u8, .@"2", read.len); // (a file read is byte aligned)
        @memcpy(patches_bytes, read);
        const patches = std.mem.bytesAsSlice(u16, patches_bytes);
        var p: Probed = .{ .a = a, .io = io, .d = &d, .s = s, .case = &c };
        const rows_at = try tower.encode(c.grid, patches, .{ .ctx = &p, .f = Probed.probe });
        try tower.spanRows(c.grid, rows_at, span.ptr, 0);
        try s.synchronize();
        const t = c.grid.spanTokens();
        const got_span = try a.alloc(u8, t * vit.model_dim * 2);
        try gpu.copyD2H(&d, got_span, span.ptr);
        const want_span = try readFile(a, io, c.dir, "span.bf16");
        const span_diff = try firstDiff(a, got_span, want_span, 2, vit.model_dim);
        if (span_diff.len != 0) std.debug.print("  FAIL {s} span.bf16: {s}\n", .{ name, span_diff });
        // twice more without the probe: the time of an encode, and the same bytes
        var ms: [2]u64 = undefined;
        var same = true;
        const again = try a.alloc(u8, got_span.len);
        for (&ms) |*m| {
            const t0 = nowNs();
            const at = try tower.encode(c.grid, patches, null);
            try tower.spanRows(c.grid, at, span.ptr, 0);
            try s.synchronize();
            m.* = (nowNs() - t0) / std.time.ns_per_ms;
            try gpu.copyD2H(&d, again, span.ptr);
            same = same and std.mem.eql(u8, again, got_span);
        }
        if (!same) std.debug.print("  FAIL {s}: a later encode's span differs from the first\n", .{name});
        const ok = p.failed == 0 and span_diff.len == 0 and same and p.checked == 37;
        if (!ok) failed += 1;
        std.debug.print("{s} tower {s}: {d} patches, {d} cells, {d} span tokens; {d} of {d} steps equal, span {s}, repeat {s}; encode {d} / {d} ms\n", .{ if (ok) "PASS" else "FAIL", name, c.grid.patches(), c.grid.n_llm_h * c.grid.n_llm_w, t, p.checked - p.failed, p.checked, if (span_diff.len == 0) "equal" else "DIFFERS", if (same) "equal" else "DIFFERS", ms[0], ms[1] });
        // --out: this case's aligner rows and span rows (rows.bf16, span.bf16)
        if (out) |o| {
            const dir = try std.fs.path.join(a, &.{ o, name });
            try std.Io.Dir.cwd().createDirPath(io, dir);
            const rows_bytes = c.grid.n_llm_h * c.grid.n_llm_w * vit.model_dim * 2;
            const rows_host = try a.alloc(u8, rows_bytes);
            const at = try tower.encode(c.grid, patches, null);
            try s.synchronize();
            try gpu.copyD2H(&d, rows_host, at);
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "rows.bf16" }), .data = rows_host });
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "span.bf16" }), .data = got_span });
        }
    }
    std.debug.print("{s}: {d} cases, {d} failed\n", .{ if (failed == 0) "PASS" else "FAIL", cases.items.len, failed });
    return if (failed == 0) 0 else 1;
}

fn bf16ToF64(b: u16) f64 {
    const u: u32 = @as(u32, b) << 16;
    return @floatCast(@as(f32, @bitCast(u)));
}

fn compareBf16(ref_out: []const u8, got_out: []const u8, n_elem: usize) struct { cos: f64, rmse: f64, max_abs: f64, bad: usize } {
    var max_abs: f64 = 0;
    var sq: f64 = 0;
    var dot: f64 = 0;
    var nr: f64 = 0;
    var ng: f64 = 0;
    var bad: usize = 0;
    for (0..n_elem) |e| {
        const rv = bf16ToF64(std.mem.readInt(u16, ref_out[e * 2 ..][0..2], .little));
        const gv = bf16ToF64(std.mem.readInt(u16, got_out[e * 2 ..][0..2], .little));
        if (!std.math.isFinite(gv)) {
            bad += 1;
            continue;
        }
        const diff = @abs(rv - gv);
        if (diff > max_abs) max_abs = diff;
        sq += diff * diff;
        dot += rv * gv;
        nr += rv * rv;
        ng += gv * gv;
    }
    const rmse = @sqrt(sq / @as(f64, @floatFromInt(n_elem)));
    const cos = if (nr > 0 and ng > 0) dot / (@sqrt(nr) * @sqrt(ng)) else 1.0;
    return .{ .cos = cos, .rmse = rmse, .max_abs = max_abs, .bad = bad };
}

/// Real-weights end-to-end 32-layer ViT + aligner benchmark: compares scalar vs BF16 WMMA vs W8A8+I8QK on identical images.
fn runBench(a: std.mem.Allocator, io: std.Io, kit_dir: []const u8, weights: []const u8) !u8 {
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(a, io, &d, kit_dir, caps.archName(), .{});
    defer kit.deinit();
    var k_w8a8 = (try hip_load.vision(kit)) orelse {
        std.debug.print("the kit at {s} has no vision.* kernels\n", .{kit_dir});
        return 1;
    };
    var k_bf16 = k_w8a8;
    k_bf16.quant_rht128_row = null;
    k_bf16.quant_rht128_1024 = null;
    k_bf16.rms_norm_rht128_q8 = null;
    k_bf16.silu_mul_rht128_q8 = null;
    k_bf16.linear_w8a8 = null;
    k_bf16.linear_add_w8a8 = null;
    k_bf16.rope_q8 = null;
    k_bf16.attention_i8qk = null;

    var k_scalar = k_bf16;
    k_scalar.linear_wmma = null;
    k_scalar.linear_add_wmma = null;
    k_scalar.attention_wmma = null;

    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    const cells = vit.maxCells(1024);
    var span = try gpu.DeviceBuffer.alloc(&d, 1024 * vit.model_dim * 2);
    defer span.free();

    const BenchCase = struct { name: []const u8, w: usize, h: usize };
    const bcases = [_]BenchCase{
        .{ .name = "small-644x462",   .w = 644,  .h = 462 },
        .{ .name = "hd-1280x720",     .w = 1280, .h = 720 },
        .{ .name = "fhd-1680x1050",   .w = 1680, .h = 1050 },
        .{ .name = "square-1302x1302",.w = 1302, .h = 1302 },
    };

    var pics: [bcases.len]picture.Picture = undefined;
    var prep_ms: [bcases.len]f64 = undefined;
    var ref_outs: [bcases.len][]u8 = undefined;
    var sc_avgs: [bcases.len]f64 = undefined;
    var bf16_avgs: [bcases.len]f64 = undefined;
    for (bcases, 0..) |bc, ci| {
        const px = try a.alloc(u8, bc.w * bc.h * 3);
        defer a.free(px);
        // Deterministic rich pattern (gradients + high-frequency edges, simulating real screenshots/text)
        for (0..bc.h) |y| {
            for (0..bc.w) |x| {
                const idx = (y * bc.w + x) * 3;
                const edge: u8 = if (((x / 7) ^ (y / 11)) & 1 == 0) 210 else 35;
                px[idx + 0] = @truncate((x * 255 / bc.w + edge) / 2);
                px[idx + 1] = @truncate((y * 255 / bc.h + ((x * 13 + y * 7) & 0x7f)) & 0xff);
                px[idx + 2] = @truncate(((x ^ y) * 3 + 40) & 0xff);
            }
        }
        const t_prep0 = nowNs();
        pics[ci] = try picture.fromRgb(a, .{ .w = bc.w, .h = bc.h, .px = px }, .{});
        prep_ms[ci] = @as(f64, @floatFromInt(nowNs() - t_prep0)) / 1e6;
        ref_outs[ci] = try a.alloc(u8, pics[ci].grid.spanTokens() * vit.model_dim * 2);
    }
    defer for (&pics) |*p| p.deinit(a);

    std.debug.print("=== Real-Weights 32-Layer ViT + Aligner End-to-End Benchmark ({s}) ===\n", .{weights});
    std.debug.print("kit manifest: {s} | bf16_wmma={} | w8a8_i8qk={}\n", .{ &kit.manifest_sha256, k_bf16.linear_wmma != null and k_bf16.attention_wmma != null, k_w8a8.hasW8a8() });
    var failed: usize = 0;

    // Phase 1: Scalar + BF16 WMMA tower
    var bf16_total_mib: usize = 0;
    var bf16_weight_mib: usize = 0;
    {
        const t_open = nowNs();
        var tower = try vit.Tower.open(a, io, &d, s, weights, &k_bf16);
        defer tower.close();
        try tower.reserve(cells * 9, cells);
        bf16_total_mib = tower.bytes() >> 20;
        bf16_weight_mib = tower.weight_bytes >> 20;
        std.debug.print("[BF16 Tower] {d} MiB on device (weights {d} MiB, work {d} MiB), opened in {d} ms\n", .{
            bf16_total_mib,
            bf16_weight_mib,
            (tower.bytes() - tower.weight_bytes) >> 20,
            (nowNs() - t_open) / std.time.ns_per_ms,
        });

        for (bcases, 0..) |bc, ci| {
            const pic = pics[ci];
            const tok = pic.grid.spanTokens();
            const span_bytes = tok * vit.model_dim * 2;
            const wmma_out = try a.alloc(u8, span_bytes);
            defer a.free(wmma_out);
            const wmma_out2 = try a.alloc(u8, span_bytes);
            defer a.free(wmma_out2);

            // 1) Scalar reference (warmup + 2 timed runs)
            tower.k = &k_scalar;
            _ = try tower.encode(pic.grid, pic.patches, null);
            try s.synchronize();
            var sc_ms: [2]f64 = undefined;
            for (&sc_ms) |*m| {
                const t0 = nowNs();
                const at = try tower.encode(pic.grid, pic.patches, null);
                try tower.spanRows(pic.grid, at, span.ptr, 0);
                try s.synchronize();
                m.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            try gpu.copyD2H(&d, ref_outs[ci], span.ptr);

            // 2) BF16 WMMA (warmup + 2 timed runs + determinism check)
            tower.k = &k_bf16;
            _ = try tower.encode(pic.grid, pic.patches, null);
            try s.synchronize();
            var wm_ms: [2]f64 = undefined;
            for (&wm_ms, 0..) |*m, r| {
                const t0 = nowNs();
                const at = try tower.encode(pic.grid, pic.patches, null);
                try tower.spanRows(pic.grid, at, span.ptr, 0);
                try s.synchronize();
                m.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
                try gpu.copyD2H(&d, if (r == 0) wmma_out else wmma_out2, span.ptr);
            }

            const det = std.mem.eql(u8, wmma_out, wmma_out2);
            const st = compareBf16(ref_outs[ci], wmma_out, tok * vit.model_dim);
            sc_avgs[ci] = (sc_ms[0] + sc_ms[1]) * 0.5;
            bf16_avgs[ci] = (wm_ms[0] + wm_ms[1]) * 0.5;
            const ok = det and st.bad == 0 and st.cos >= 0.999;
            if (!ok) failed += 1;
            std.debug.print(
                "  [BF16] {s:<16} ({d:4} patches, {d:4} tok, prep={d:5.1}ms): scalar={d:7.1}ms -> bf16={d:6.1}ms [{d:4.2}x] cos={d:.6} rmse={d:.4} max={d:.4} det={} bad={d}\n",
                .{ bc.name, pic.grid.patches(), tok, prep_ms[ci], sc_avgs[ci], bf16_avgs[ci], sc_avgs[ci] / bf16_avgs[ci], st.cos, st.rmse, st.max_abs, det, st.bad },
            );
        }
    }

    // Phase 2: W8A8 INT8 WMMA (RHT-128) + INT8-QK FlashAttention tower
    if (k_w8a8.hasW8a8()) {
        const t_open = nowNs();
        var tower = try vit.Tower.open(a, io, &d, s, weights, &k_w8a8);
        defer tower.close();
        try tower.reserve(cells * 9, cells);
        const w8_total_mib = tower.bytes() >> 20;
        const w8_weight_mib = tower.weight_bytes >> 20;
        std.debug.print("[W8A8 Tower] {d} MiB on device (weights {d} MiB, work {d} MiB; saved {d} MiB vs BF16), opened in {d} ms\n", .{
            w8_total_mib,
            w8_weight_mib,
            (tower.bytes() - tower.weight_bytes) >> 20,
            if (bf16_total_mib > w8_total_mib) bf16_total_mib - w8_total_mib else 0,
            (nowNs() - t_open) / std.time.ns_per_ms,
        });

        for (bcases, 0..) |bc, ci| {
            const pic = pics[ci];
            const tok = pic.grid.spanTokens();
            const span_bytes = tok * vit.model_dim * 2;
            const w8_out = try a.alloc(u8, span_bytes);
            defer a.free(w8_out);
            const w8_out2 = try a.alloc(u8, span_bytes);
            defer a.free(w8_out2);

            _ = try tower.encode(pic.grid, pic.patches, null);
            try s.synchronize();
            var w8_ms: [2]f64 = undefined;
            for (&w8_ms, 0..) |*m, r| {
                const t0 = nowNs();
                const at = try tower.encode(pic.grid, pic.patches, null);
                try tower.spanRows(pic.grid, at, span.ptr, 0);
                try s.synchronize();
                m.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
                try gpu.copyD2H(&d, if (r == 0) w8_out else w8_out2, span.ptr);
            }

            const det = std.mem.eql(u8, w8_out, w8_out2);
            const st = compareBf16(ref_outs[ci], w8_out, tok * vit.model_dim);
            const w8_avg = (w8_ms[0] + w8_ms[1]) * 0.5;
            const ok = det and st.bad == 0 and st.cos >= 0.997 and st.rmse <= 0.004;
            if (!ok) failed += 1;
            std.debug.print(
                "  [W8A8] {s:<16} ({d:4} patches, {d:4} tok): bf16={d:6.1}ms -> w8a8={d:6.1}ms [{d:4.2}x vs bf16, {d:4.2}x vs scalar] cos={d:.6} rmse={d:.4} max={d:.4} det={} bad={d}\n",
                .{ bc.name, pic.grid.patches(), tok, bf16_avgs[ci], w8_avg, bf16_avgs[ci] / w8_avg, sc_avgs[ci] / w8_avg, st.cos, st.rmse, st.max_abs, det, st.bad },
            );
        }
    }

    std.debug.print("{s}: real-weights 32-layer ViT benchmark ({d} failed)\n", .{ if (failed == 0) "PASS" else "FAIL", failed });
    return if (failed == 0) 0 else 1;
}
