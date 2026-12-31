//! Exact GPU-resident in-distribution H_in = (1/T) sum(X^T X) Gram capture for FITQ 1.5 offline calibration.
//! Activated ONLY when TF_DS_CAPTURE_HIN_DIR is set (zero allocation & zero overhead when unset).
//!
//! Accumulates directly on GPU via hipblasGemmEx(beta=1.0) in FP32 with ZERO per-doc D2H copies and ZERO
//! per-layer stream synchronizations (~1.0s/doc -> ~80s for 80 docs x 1024 tokens!).
//! Only copies back to host ONCE at flush() (writing normalized FP32 upper-triangle HIN1GRAM file).
//!
//! Environment variables (must match on both TP=2 ranks):
//!   TF_DS_CAPTURE_HIN_DIR=<dir>          Output directory for HIN1GRAM binary files
//!   TF_DS_CAPTURE_HIN_LAYERS=<lo>..<hi>  Layer half-open range to capture (default: 0..40)
//!   TF_DS_CAPTURE_HIN_HEAD=0|1           Capture head.in [5120,5120] on rank 0 (default: hi >= 40)
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const prompt = @import("prompt.zig");

const max_xchg_elems: usize = 2048 * 4096; // wo_b: [2048, 4096] bf16 = 16 MiB per rank

pub const Entry = struct {
    name: []u8,
    k: usize,
    sharded: bool, // false: 1 block [k, k]; true: 3 blocks [k/2, k/2] = (00, 01, 11)
    n_tokens: u64 = 0,
    buf: gpu.DeviceBuffer, // fp32: [k*k] if !sharded, else [3 * (k/2)*(k/2)]
};

pub const Tap = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const gpu.Driver,
    dir: []u8,
    rank: u32,
    world: u32,
    layer_lo: usize,
    layer_hi: usize,
    capture_head: bool,
    g_xchg: gpu.DeviceBuffer, // bf16 [2 * max_xchg_elems] = 32 MiB
    entries: std.ArrayList(Entry) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,
    docs_seen: usize = 0,
    flushed: bool = false,

    pub fn fromEnv(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, c: *const Config, rank: u32, world: u32) !?*Tap {
        const raw_dir = std.c.getenv("TF_DS_CAPTURE_HIN_DIR") orelse return null;
        const dir_s = std.mem.trim(u8, std.mem.span(raw_dir), " \t\r\n");
        if (dir_s.len == 0) return null;
        if (world != 2) return error.BadWorld;

        var lo: usize = 0;
        var hi: usize = c.layers;
        if (std.c.getenv("TF_DS_CAPTURE_HIN_LAYERS")) |raw_lr| {
            const s = std.mem.trim(u8, std.mem.span(raw_lr), " \t\r\n");
            if (s.len > 0) {
                const sep = std.mem.indexOf(u8, s, "..") orelse return error.BadSetting;
                lo = std.fmt.parseInt(usize, s[0..sep], 10) catch return error.BadSetting;
                hi = std.fmt.parseInt(usize, s[sep + 2 ..], 10) catch return error.BadSetting;
                if (lo > hi or hi > c.layers) return error.BadSetting;
            }
        }
        var cap_head = hi >= c.layers;
        if (std.c.getenv("TF_DS_CAPTURE_HIN_HEAD")) |raw_h| {
            const s = std.mem.trim(u8, std.mem.span(raw_h), " \t\r\n");
            if (std.mem.eql(u8, s, "1")) cap_head = true else if (std.mem.eql(u8, s, "0")) cap_head = false else if (s.len > 0) return error.BadSetting;
        }

        const t = try gpa.create(Tap);
        var init_done = false;
        errdefer if (!init_done) gpa.destroy(t);
        const dir_owned = try gpa.dupe(u8, dir_s);
        errdefer if (!init_done) gpa.free(dir_owned);
        var g_xchg = try gpu.DeviceBuffer.alloc(d, 2 * max_xchg_elems * 2);
        errdefer if (!init_done) g_xchg.free();
        t.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .dir = dir_owned,
            .rank = rank,
            .world = world,
            .layer_lo = lo,
            .layer_hi = hi,
            .capture_head = cap_head,
            .g_xchg = g_xchg,
        };
        init_done = true;
        errdefer t.deinitNoFlush();

        var total_bytes: usize = 0;
        var nb: [64]u8 = undefined;
        for (lo..hi) |li| {
            const owner: u32 = @intCast(li % 2);
            if (rank == owner) {
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.attn.in", .{li}), c.hidden, false);
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b.in", .{li}), 1280, false);
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b.in", .{li}), 8192, true);
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.in", .{li}), c.hidden, false);
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_w2.in", .{li}), 2304, true);
            }
            const g0: usize = @as(usize, rank) * 4;
            for (0..4) |g| {
                total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a.g{d}.in", .{ li, g0 + g }), 4096, false);
            }
            for (c.engram_layers.slice()) |el| {
                if (@as(usize, el) == li) {
                    const e_owner: u32 = @intCast(li % 2);
                    if (rank == e_owner) {
                        total_bytes += try t.addEntry(try std.fmt.bufPrint(&nb, "layers.{d}.engram.in", .{li}), 6144, true);
                    }
                }
            }
        }
        if (cap_head and rank == 0) {
            total_bytes += try t.addEntry("head.in", c.hidden, false);
        }

        std.log.info("hin_tap: rank {d} GPU-resident active -> dir={s} layers={d}..{d} head={} entries={d} gpu_f32={d:.2} GiB", .{
            rank,
            t.dir,
            lo,
            hi,
            cap_head,
            t.entries.items.len,
            @as(f64, @floatFromInt(total_bytes)) / @as(f64, 1 << 30),
        });
        return t;
    }

    pub fn needsFullDecoder(t: *const Tap, layers: usize) bool {
        return t.layer_hi > layers / 2 or t.capture_head;
    }

    fn addEntry(t: *Tap, name: []const u8, k: usize, sharded: bool) !usize {
        const elems: usize = if (sharded) 3 * (k / 2) * (k / 2) else k * k;
        const bytes = elems * @sizeOf(f32);
        const owned = try t.gpa.dupe(u8, name);
        errdefer t.gpa.free(owned);
        var buf = try gpu.DeviceBuffer.alloc(t.d, bytes);
        errdefer buf.free();
        try t.entries.ensureUnusedCapacity(t.gpa, 1);
        try t.by_name.ensureUnusedCapacity(t.gpa, 1);
        const idx = t.entries.items.len;
        t.entries.appendAssumeCapacity(.{ .name = owned, .k = k, .sharded = sharded, .buf = buf });
        t.by_name.putAssumeCapacity(owned, idx);
        return bytes;
    }

    fn findEntry(t: *Tap, name: []const u8) ?*Entry {
        const idx = t.by_name.get(name) orelse return null;
        return &t.entries.items[idx];
    }

    /// Accumulate A^T @ A directly into GPU FP32 buffer (ZERO D2H, ZERO sync!).
    pub fn recordLocal(t: *Tap, e: *const prompt.Engine, name: []const u8, x: u64, ldx: usize, rows: usize, k: usize) !void {
        if (rows == 0) return;
        const entry = t.findEntry(name) orelse return;
        std.debug.assert(!entry.sharded and entry.k == k);
        try e.blas.gramBf16(x, ldx, x, ldx, entry.buf.ptr, rows, k, k, entry.n_tokens > 0);
        entry.n_tokens += rows;
    }

    /// Gather TP-sharded BF16 activation [rows, k_half] across ranks, then accumulate 3 blocks directly on GPU.
    pub fn recordSharded(t: *Tap, e: *const prompt.Engine, name: []const u8, tag: usize, owner: u32, x_local: u64, rows: usize, k_half: usize) !void {
        if (rows == 0) return;
        if (rows * k_half > max_xchg_elems) return error.ChunkTooLong;
        const half_bytes = rows * k_half * 2;
        const own_dst = t.g_xchg.ptr + @as(u64, t.rank) * half_bytes;
        try gpu.copyD2DAsync(e.d, e.s.handle, own_dst, x_local, half_bytes);
        try e.comm.allGather(.at(.prompt_attn, 100 + tag), own_dst, t.g_xchg.ptr, rows * k_half, .bf16, e.s);
        if (t.rank != owner) return;

        const entry = t.findEntry(name) orelse return;
        std.debug.assert(entry.sharded and entry.k == 2 * k_half);
        const x0 = t.g_xchg.ptr;
        const x1 = t.g_xchg.ptr + half_bytes;
        const blk_bytes: u64 = @as(u64, k_half) * @as(u64, k_half) * @sizeOf(f32);
        const acc = entry.n_tokens > 0;
        try e.blas.gramBf16(x0, k_half, x0, k_half, entry.buf.ptr, rows, k_half, k_half, acc);
        try e.blas.gramBf16(x0, k_half, x1, k_half, entry.buf.ptr + blk_bytes, rows, k_half, k_half, acc);
        try e.blas.gramBf16(x1, k_half, x1, k_half, entry.buf.ptr + 2 * blk_bytes, rows, k_half, k_half, acc);
        entry.n_tokens += rows;
    }

    pub fn inRange(t: *const Tap, li: usize) bool {
        return li >= t.layer_lo and li < t.layer_hi;
    }

    pub fn recordAttnIn(t: *Tap, e: *const prompt.Engine, li: usize, x: u64, rows: usize, d: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordLocal(e, try std.fmt.bufPrint(&nb, "layers.{d}.attn.in", .{li}), x, d, rows, d);
    }

    pub fn recordWqbIn(t: *Tap, e: *const prompt.Engine, li: usize, qr: u64, rows: usize, k: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordLocal(e, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b.in", .{li}), qr, k, rows, k);
    }

    pub fn recordWoaIn(t: *Tap, e: *const prompt.Engine, li: usize, o: u64, ldo: usize, groups: usize, gk: usize, rows: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        const g0: usize = @as(usize, t.rank) * groups;
        for (0..groups) |g| {
            try t.recordLocal(e, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a.g{d}.in", .{ li, g0 + g }), o + g * gk * 2, ldo, rows, gk);
        }
    }

    pub fn recordWobIn(t: *Tap, e: *const prompt.Engine, li: usize, u: u64, rows: usize, uw: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordSharded(e, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b.in", .{li}), li * 4 + 1, @intCast(li % 2), u, rows, uw);
    }

    pub fn recordFfnIn(t: *Tap, e: *const prompt.Engine, li: usize, x: u64, rows: usize, d: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordLocal(e, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.in", .{li}), x, d, rows, d);
    }

    pub fn recordSharedW2In(t: *Tap, e: *const prompt.Engine, li: usize, sh_h: u64, rows: usize, iw: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordSharded(e, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_w2.in", .{li}), li * 4 + 2, @intCast(li % 2), sh_h, rows, iw);
    }

    pub fn recordEngram(t: *Tap, e: *const prompt.Engine, li: usize, eb: u64, rows: usize, k_half: usize) !void {
        if (!t.inRange(li)) return;
        var nb: [64]u8 = undefined;
        try t.recordSharded(e, try std.fmt.bufPrint(&nb, "layers.{d}.engram.in", .{li}), li * 4 + 3, @intCast(li % 2), eb, rows, k_half);
    }

    pub fn recordHeadIn(t: *Tap, e: *const prompt.Engine, x: u64, rows: usize, d: usize) !void {
        if (!t.capture_head) return;
        try t.recordLocal(e, "head.in", x, d, rows, d);
    }

    pub fn noteDocDone(t: *Tap) void {
        t.docs_seen += 1;
        if (t.docs_seen == 1 or t.docs_seen % 10 == 0) {
            std.log.info("hin_tap: rank {d} captured {d} docs (layers {d}..{d})", .{ t.rank, t.docs_seen, t.layer_lo, t.layer_hi });
        }
    }

    pub fn flush(t: *Tap) !void {
        if (t.flushed or t.entries.items.len == 0) return;
        var any_toks: u64 = 0;
        for (t.entries.items) |ent| any_toks += ent.n_tokens;
        if (any_toks == 0) return;

        var pbuf: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&pbuf, "{s}/hin_r{d}_L{d:0>2}_{d:0>2}.bin", .{ t.dir, t.rank, t.layer_lo, t.layer_hi });
        var f = try std.Io.Dir.cwd().createFile(t.io, path, .{});
        defer f.close(t.io);

        var off: u64 = 0;
        var hdr: [24]u8 = undefined;
        @memcpy(hdr[0..8], "HIN1GRAM");
        std.mem.writeInt(u32, hdr[8..12], 1, .little);
        std.mem.writeInt(u32, hdr[12..16], t.rank, .little);
        std.mem.writeInt(u32, hdr[16..20], @intCast(t.entries.items.len), .little);
        std.mem.writeInt(u32, hdr[20..24], 0, .little);
        try f.writePositionalAll(t.io, &hdr, off);
        off += hdr.len;

        // Reusable host staging buffer: up to 3 * 4096 * 4096 f32 = 192 MiB (or 5120 * 5120 = 100 MiB)
        const max_elems: usize = 3 * 4096 * 4096;
        const host = try t.gpa.alloc(f32, max_elems);
        defer t.gpa.free(host);
        const row_buf = try t.gpa.alloc(f32, 8192);
        defer t.gpa.free(row_buf);

        var n_nonfinite: usize = 0;
        for (t.entries.items, 0..) |ent, ei| {
            const K = ent.k;
            const tri_len: u64 = @as(u64, K) * @as(u64, K + 1) / 2;

            var ehdr: [4]u8 = undefined;
            std.mem.writeInt(u32, &ehdr, @intCast(ent.name.len), .little);
            try f.writePositionalAll(t.io, &ehdr, off);
            off += 4;
            try f.writePositionalAll(t.io, ent.name, off);
            off += ent.name.len;

            var meta: [20]u8 = undefined;
            std.mem.writeInt(u32, meta[0..4], @intCast(K), .little);
            std.mem.writeInt(u64, meta[4..12], ent.n_tokens, .little);
            std.mem.writeInt(u64, meta[12..20], tri_len, .little);
            try f.writePositionalAll(t.io, &meta, off);
            off += meta.len;

            const n_elems: usize = if (ent.sharded) 3 * (K / 2) * (K / 2) else K * K;
            const h_slice = host[0..n_elems];
            try gpu.copyD2H(t.d, std.mem.sliceAsBytes(h_slice), ent.buf.ptr);

            const inv: f32 = if (ent.n_tokens > 0) @floatCast(1.0 / @as(f64, @floatFromInt(ent.n_tokens))) else 0.0;
            var diag_sum: f64 = 0.0;

            if (!ent.sharded) {
                for (0..K) |r| {
                    const cnt = K - r;
                    const src = h_slice[r * K + r ..][0..cnt];
                    for (0..cnt) |j| {
                        const v = src[j] * inv;
                        if (!std.math.isFinite(v)) n_nonfinite += 1;
                        row_buf[j] = v;
                    }
                    diag_sum += @as(f64, row_buf[0]);
                    const bytes = std.mem.sliceAsBytes(row_buf[0..cnt]);
                    try f.writePositionalAll(t.io, bytes, off);
                    off += bytes.len;
                }
            } else {
                const kh = K / 2;
                const b00 = h_slice[0 .. kh * kh];
                const b01 = h_slice[kh * kh .. 2 * kh * kh];
                const b11 = h_slice[2 * kh * kh .. 3 * kh * kh];
                // Rows 0 .. kh-1: upper tri of b00 [r..kh] followed by full row r of b01 [0..kh]
                for (0..kh) |r| {
                    const c0 = kh - r;
                    const s0 = b00[r * kh + r ..][0..c0];
                    const s1 = b01[r * kh ..][0..kh];
                    for (0..c0) |j| {
                        const v = s0[j] * inv;
                        if (!std.math.isFinite(v)) n_nonfinite += 1;
                        row_buf[j] = v;
                    }
                    for (0..kh) |j| {
                        const v = s1[j] * inv;
                        if (!std.math.isFinite(v)) n_nonfinite += 1;
                        row_buf[c0 + j] = v;
                    }
                    diag_sum += @as(f64, row_buf[0]);
                    const bytes = std.mem.sliceAsBytes(row_buf[0 .. c0 + kh]);
                    try f.writePositionalAll(t.io, bytes, off);
                    off += bytes.len;
                }
                // Rows kh .. K-1: upper tri of b11 [r..kh]
                for (0..kh) |r| {
                    const c1 = kh - r;
                    const s1 = b11[r * kh + r ..][0..c1];
                    for (0..c1) |j| {
                        const v = s1[j] * inv;
                        if (!std.math.isFinite(v)) n_nonfinite += 1;
                        row_buf[j] = v;
                    }
                    diag_sum += @as(f64, row_buf[0]);
                    const bytes = std.mem.sliceAsBytes(row_buf[0..c1]);
                    try f.writePositionalAll(t.io, bytes, off);
                    off += bytes.len;
                }
            }
            if (ei == 0 or ei + 1 == t.entries.items.len) {
                std.log.info("hin_tap: rank {d} wrote {s} (K={d}, T={d}, diag_mean={e:.4})", .{
                    t.rank, ent.name, K, ent.n_tokens, diag_sum / @as(f64, @floatFromInt(K)),
                });
            }
        }
        t.flushed = true;
        std.log.info("hin_tap: rank {d} flushed {s} ({d} entries, {d:.2} GiB, nonfinite={d})", .{
            t.rank, path, t.entries.items.len, @as(f64, @floatFromInt(off)) / @as(f64, 1 << 30), n_nonfinite,
        });
    }

    fn deinitNoFlush(t: *Tap) void {
        for (t.entries.items) |*ent| {
            ent.buf.free();
            t.gpa.free(ent.name);
        }
        t.entries.deinit(t.gpa);
        t.by_name.deinit(t.gpa);
        t.g_xchg.free();
        t.gpa.free(t.dir);
        t.gpa.destroy(t);
    }

    pub fn close(t: *Tap) void {
        t.flush() catch |err| std.log.err("hin_tap: rank {d} flush failed: {s}", .{ t.rank, @errorName(err) });
        t.deinitNoFlush();
    }
};
