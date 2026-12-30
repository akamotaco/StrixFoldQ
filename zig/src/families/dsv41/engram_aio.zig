//! Decode rounds' Engram reads without a thread hand-off (the served lane's engram_io.cpp aio_init / aio_start /
//! aio_wait / aio_touch): Linux AIO on the tables' O_DIRECT descriptors. Each read takes its row's 4 KiB-aligned span
//! (one or two blocks) into a bounce slot of a ring; a batch's rows are copied out to their places as its reads
//! complete, reaped by the thread that waits (polling, no sleep): on GB10 a woken reader thread costs ~0.6 ms after an
//! idle round, an AIO submit and reap by the round's own thread ~0.4-0.8 ms for a 6-row window. A touch (a round's
//! first rows read only to wake the drive) goes through a thread of its own and copies nothing. The bytes are the
//! preads' (engram_io.Pool.gather's).
const std = @import("std");
const linux = std.os.linux;
const engram_io = @import("engram_io.zig");
const engram_cache = @import("engram_cache.zig");

pub const block = 4096;
/// A read's slot: a row's span is at most two blocks (rows are far smaller than a block).
pub const slot = 2 * block;

const aio_context_t = usize;
const cmd_pread: u16 = 0; // IOCB_CMD_PREAD

/// struct iocb (linux/aio_abi.h, little-endian).
const Iocb = extern struct {
    data: u64 = 0,
    key: u32 = 0,
    rw_flags: u32 = 0,
    lio_opcode: u16 = 0,
    reqprio: i16 = 0,
    fildes: u32 = 0,
    buf: u64 = 0,
    nbytes: u64 = 0,
    offset: i64 = 0,
    reserved2: u64 = 0,
    flags: u32 = 0,
    resfd: u32 = 0,
};

/// struct io_event.
const IoEvent = extern struct { data: u64, obj: u64, res: i64, res2: i64 };

/// Linux kernel userspace struct aio_ring mapped at `ctx` (fs/aio.c): allows zero-syscall empty-ring checks.
const aio_ring_magic: u32 = 0xa10a10a1;
const AioRing = extern struct {
    id: u32,
    nr: u32,
    head: u32,
    tail: u32,
    magic: u32,
    compat_features: u32,
    incompat_features: u32,
    header_length: u32,
};

fn ioSetup(n: u32, ctx: *aio_context_t) usize {
    return linux.syscall2(.io_setup, n, @intFromPtr(ctx));
}

fn ioDestroy(ctx: aio_context_t) usize {
    return linux.syscall1(.io_destroy, ctx);
}

fn ioSubmit(ctx: aio_context_t, n: usize, cbs: [*]*Iocb) isize {
    return @bitCast(linux.syscall3(.io_submit, ctx, n, @intFromPtr(cbs)));
}

fn ioGetevents(ctx: aio_context_t, min: usize, n: usize, ev: [*]IoEvent, ts: ?*linux.timespec) isize {
    return @bitCast(linux.syscall5(.io_getevents, ctx, min, n, @intFromPtr(ev), @intFromPtr(ts)));
}

const max_batches = 256;
const batch_mask = max_batches - 1;
const mask_words = max_batches / 64;

const Batch = struct {
    id: u64 = 0,
    first: u64 = 0, // reads [first, first + n) of the ring
    n: usize = 0,
    left: usize = 0, // still in flight
    failed: bool = false,
    touch: bool = false,
    active: bool = false,
};

pub const Aio = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: aio_context_t = 0,
    ring: []align(block) u8,
    slots: usize,
    slot_stride: usize,
    // Ring-indexed per-slot metadata (eliminates per-batch heap allocs; safe because submitLocked reaps
    // any overlapping previous-lap batch before reusing slots [head, head + reads)).
    slot_dst: []?[*]u8,
    slot_skew: []usize,
    slot_bytes: []usize,
    // Pre-allocated io_submit scratch buffers (used exclusively while `mutex` is held in submitLocked).
    cbs: []Iocb,
    ptrs: []*Iocb,
    head: u64 = 0, // reads issued so far (slot = index % slots)
    next_id: u64 = 1,
    // Fixed ring-indexed active batch table (O(1) lookup, zero hash/ArrayList/orderedRemove overhead).
    batches: [max_batches]Batch = @splat(.{}),
    active_mask: [mask_words]u64 = @splat(0),
    locked: bool = false,
    mutex: std.Io.Mutex = .init,

    /// The AIO context and a ring of `slots` bounce slots (8 KiB each); error.AioUnavailable when the kernel refuses.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, slots: usize) !*Aio {
        return initWithSlot(gpa, io, slots, slot);
    }

    /// Like `init` with a configurable 4 KiB-aligned bounce slot size (`block` when tables never straddle a 4 KiB block).
    pub fn initWithSlot(gpa: std.mem.Allocator, io: std.Io, slots: usize, stride: usize) !*Aio {
        const sb = std.mem.alignForward(usize, @max(stride, block), block);
        const a = try gpa.create(Aio);
        errdefer gpa.destroy(a);
        const ring = try gpa.alignedAlloc(u8, .fromByteUnits(block), slots * sb);
        errdefer gpa.free(ring);
        const slot_dst = try gpa.alloc(?[*]u8, slots);
        errdefer gpa.free(slot_dst);
        const slot_skew = try gpa.alloc(usize, slots);
        errdefer gpa.free(slot_skew);
        const slot_bytes = try gpa.alloc(usize, slots);
        errdefer gpa.free(slot_bytes);
        const cbs = try gpa.alloc(Iocb, slots);
        errdefer gpa.free(cbs);
        const ptrs = try gpa.alloc(*Iocb, slots);
        errdefer gpa.free(ptrs);
        a.* = .{
            .gpa = gpa,
            .io = io,
            .ring = ring,
            .slots = slots,
            .slot_stride = sb,
            .slot_dst = slot_dst,
            .slot_skew = slot_skew,
            .slot_bytes = slot_bytes,
            .cbs = cbs,
            .ptrs = ptrs,
        };
        // pre-faulted: an O_DIRECT read into never-touched pages went through the page cache (the M0 preflight's probe)
        @memset(a.ring, 0);
        if (linux.errno(ioSetup(@intCast(@min(slots, 65536)), &a.ctx)) != .SUCCESS) return error.AioUnavailable;
        return a;
    }

    pub fn lockMemory(a: *Aio) usize {
        if (a.locked) return a.ring.len;
        if (engram_cache.lockSlice(a.ring.ptr, a.ring.len)) {
            a.locked = true;
            return a.ring.len;
        }
        return 0;
    }

    pub fn deinit(a: *Aio) void {
        // every read in flight lands before the ring goes
        a.mutex.lockUncancelable(a.io);
        while (a.inFlight()) _ = a.reap();
        a.mutex.unlock(a.io);
        _ = ioDestroy(a.ctx);
        if (a.locked) engram_cache.unlockSlice(a.ring.ptr, a.ring.len);
        a.gpa.free(a.ptrs);
        a.gpa.free(a.cbs);
        a.gpa.free(a.slot_bytes);
        a.gpa.free(a.slot_skew);
        a.gpa.free(a.slot_dst);
        a.gpa.free(a.ring);
        a.gpa.destroy(a);
    }

    inline fn batchIdx(id: u64) usize {
        return @intCast(id & batch_mask);
    }

    inline fn batchPtr(a: *Aio, id: u64) ?*Batch {
        const b = &a.batches[batchIdx(id)];
        return if (b.active and b.id == id) b else null;
    }

    inline fn setActive(a: *Aio, idx: usize) void {
        a.batches[idx].active = true;
        a.active_mask[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
    }

    inline fn clearActive(a: *Aio, idx: usize) void {
        a.batches[idx].active = false;
        a.active_mask[idx >> 6] &= ~(@as(u64, 1) << @intCast(idx & 63));
    }

    fn inFlight(a: *Aio) bool {
        for (a.active_mask, 0..) |word_init, wi| {
            var w = word_init;
            while (w != 0) {
                const bit: usize = @ctz(w);
                w &= w - 1;
                if (a.batches[wi * 64 + bit].left > 0) return true;
            }
        }
        return false;
    }

    /// Whatever has completed (no wait): rows copied out, batches counted down. Holds `mutex`.
    /// Returns the number of events reaped.
    fn reap(a: *Aio) usize {
        // Fast zero-syscall check against the kernel-mapped userspace aio_ring head/tail.
        if (a.ctx >= 4096 and (a.ctx & 4095) == 0) {
            const ring: *const AioRing = @ptrFromInt(a.ctx);
            if (ring.magic == aio_ring_magic and ring.incompat_features == 0) {
                if (@atomicLoad(u32, &ring.head, .monotonic) == @atomicLoad(u32, &ring.tail, .acquire)) return 0;
            }
        }
        var ev: [256]IoEvent = undefined;
        var zero: linux.timespec = .{ .sec = 0, .nsec = 0 };
        var total: usize = 0;
        while (true) {
            const r = ioGetevents(a.ctx, 0, ev.len, &ev, &zero);
            if (r <= 0) return total;
            const n_ev: usize = @intCast(r);
            total += n_ev;
            for (ev[0..n_ev]) |e| {
                const id = e.data >> 20;
                const j: usize = @intCast(e.data & 0xFFFFF);
                const b = a.batchPtr(id) orelse continue;
                const s: usize = @intCast((b.first + j) % a.slots);
                if (e.res < @as(i64, @intCast(a.slot_skew[s] + a.slot_bytes[s]))) {
                    b.failed = true;
                } else if (a.slot_dst[s]) |d| {
                    const at = s * a.slot_stride + a.slot_skew[s];
                    @memcpy(d[0..a.slot_bytes[s]], a.ring[at..][0..a.slot_bytes[s]]);
                }
                b.left -= 1;
            }
        }
    }

    fn pruneDoneTouches(a: *Aio) void {
        for (a.active_mask, 0..) |word_init, wi| {
            var w = word_init;
            while (w != 0) {
                const bit: usize = @ctz(w);
                w &= w - 1;
                const idx = wi * 64 + bit;
                const b = &a.batches[idx];
                if (b.touch and b.left == 0) a.clearActive(idx);
            }
        }
    }

    /// The submission (`mutex` held): rows `ids` of table `t`, either weight + scale (`read_scales == true`) or
    /// weight-only (`read_scales == false`), copied into out_w / out_s as they complete when given (null: a touch).
    /// Returns the batch id (0 when `ids.len == 0`).
    fn submitLocked(a: *Aio, t: engram_io.Table, ids: []const i64, out_w: ?[]u8, out_s: ?[]u8, read_scales: bool) !u64 {
        if (ids.len == 0) return 0;
        const reads = if (read_scales) 2 * ids.len else ids.len;
        if (reads > a.slots or reads >= 1 << 20) return error.TooManyRows;
        if (t.row_w > a.slot_stride or (read_scales and t.row_s > a.slot_stride)) return error.RowTooWide;
        for (ids) |x| if (x < 0 or !t.hasRow(@intCast(x))) return error.RowOutOfRange; // before the batch allocates
        const fd_w = if (t.fd_wd >= 0) t.fd_wd else t.fd_w;
        const fd_s = if (t.fd_sd >= 0) t.fd_sd else t.fd_s;
        const id = a.next_id;
        const bidx = batchIdx(id);
        // the ring's slots [head, head + reads) and our batch table slot must be free
        while (true) {
            var busy = false;
            const lap_lo = a.head -| a.slots;
            const lap_hi = (a.head + reads) -| a.slots;
            for (a.active_mask, 0..) |word_init, wi| {
                var w = word_init;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    w &= w - 1;
                    const idx = wi * 64 + bit;
                    const b = &a.batches[idx];
                    if (b.touch and b.left == 0) {
                        a.clearActive(idx);
                        continue;
                    }
                    if (b.left > 0 and b.first < lap_hi and b.first + b.n > lap_lo) {
                        busy = true;
                        break;
                    }
                }
                if (busy) break;
            }
            if (!busy and a.batches[bidx].active) {
                if (a.batches[bidx].touch and a.batches[bidx].left == 0) {
                    a.clearActive(bidx);
                } else if (a.batches[bidx].touch) {
                    busy = true;
                } else {
                    return error.TooManyBatches;
                }
            }
            if (!busy) break;
            if (a.reap() == 0) std.atomic.spinLoopHint();
        }
        a.next_id += 1;
        a.batches[bidx] = .{
            .id = id,
            .first = a.head,
            .n = reads,
            .left = reads,
            .touch = out_w == null,
            .active = true,
        };
        a.setActive(bidx);
        const cbs = a.cbs[0..reads];
        const ptrs = a.ptrs[0..reads];
        for (0..reads) |j| {
            const i = if (read_scales) j >> 1 else j;
            const sc = read_scales and (j & 1 == 1);
            const rb = if (sc) t.row_s else t.row_w;
            const row: u64 = @intCast(ids[i]); // checked above
            const off = if (sc) t.scaleOffset(row) else t.weightOffset(row);
            const lo = std.mem.alignBackward(u64, off, block);
            const nbytes = std.mem.alignForward(u64, off + rb - lo, block);
            if (nbytes > a.slot_stride) {
                a.clearActive(bidx);
                return error.RowTooWide;
            }
            const s: usize = @intCast((a.head + j) % a.slots);
            a.slot_skew[s] = @intCast(off - lo);
            a.slot_bytes[s] = rb;
            a.slot_dst[s] = if (out_w) |w| (if (sc) out_s.?[i * t.row_s ..].ptr else w[i * t.row_w ..].ptr) else null;
            cbs[j] = .{
                .data = (id << 20) | j,
                .lio_opcode = cmd_pread,
                .fildes = @intCast(if (sc) fd_s else fd_w),
                .buf = @intFromPtr(a.ring[s * a.slot_stride ..].ptr),
                .nbytes = nbytes,
                .offset = @intCast(lo),
            };
            ptrs[j] = &cbs[j];
        }
        a.head += reads;
        var sent: usize = 0;
        var retries: usize = 0;
        while (sent < reads) {
            const r = ioSubmit(a.ctx, reads - sent, ptrs[sent..].ptr);
            if (r <= 0) {
                const err_code = -r;
                if ((err_code == @intFromEnum(std.posix.E.INTR) or err_code == @intFromEnum(std.posix.E.AGAIN)) and retries < 64) {
                    retries += 1;
                    _ = a.reap();
                    continue;
                }
                const bp = &a.batches[bidx];
                bp.left -= reads - sent; // never submitted
                bp.failed = true;
                break;
            }
            retries = 0;
            sent += @intCast(r);
        }
        // finished touches leave the bookkeeping (a waited-for batch leaves in wait)
        _ = a.reap();
        a.pruneDoneTouches();
        return id;
    }

    /// Submit rows `ids` of table `t` (weight and optional scale rows), landing in out_w ([ids.len, row_w]) and
    /// out_s (when non-null) as they complete. When `out_s == null`, scale reads are skipped (50% fewer NVMe IOPS).
    /// Returns batch id (0 when `ids.len == 0`).
    pub fn startOpt(a: *Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: ?[]u8) !u64 {
        if (ids.len == 0) return 0;
        if (out_w.len < ids.len * t.row_w) return error.BadSize;
        if (out_s) |s| if (s.len < ids.len * t.row_s) return error.BadSize;
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        return a.submitLocked(t, ids, out_w, out_s, out_s != null);
    }

    /// Submit rows `ids` of table `t` (weight and scale rows), landing in out_w ([ids.len, row_w]) and out_s as they
    /// complete (keep both alive until `wait` returns). Returns the batch id.
    pub fn start(a: *Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8) !u64 {
        return a.startOpt(t, ids, out_w, out_s);
    }

    /// A touch of rows `ids`: their reads submitted, nothing copied, nobody waits (the lane hands these to a thread of
    /// their own so a slow submit never holds the round's thread; callers that want that run it on one).
    pub fn touch(a: *Aio, t: engram_io.Table, ids: []const i64) !void {
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        _ = try a.submitLocked(t, ids, null, null, true);
    }

    /// Single-block asynchronous NVMe keep-awake touch (1 weight read, nothing copied, nobody waits) to reset
    /// Linux NVMe APST idle timers across long (>100 ms) GPU stretches without stalling the host thread.
    pub fn touchOne(a: *Aio, t: engram_io.Table, row_id: i64) !void {
        const one = [_]i64{row_id};
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        _ = try a.submitLocked(t, &one, null, null, false);
    }

    /// Non-blocking APST keep-awake touch: if another thread (e.g. background `engramReadAheadAll`) holds `a.mutex`,
    /// the NVMe drive is already active so returning immediately avoids stalling the caller thread.
    pub fn tryTouchOne(a: *Aio, t: engram_io.Table, row_id: i64) !void {
        if (!a.mutex.tryLock()) return;
        defer a.mutex.unlock(a.io);
        const one = [_]i64{row_id};
        _ = try a.submitLocked(t, &one, null, null, false);
    }

    /// Reap (polling) until batch `id`'s rows are all in; error.ReadFailed when one failed. A batch is waited for once.
    pub fn wait(a: *Aio, id: u64) !void {
        if (id == 0) return;
        a.mutex.lockUncancelable(a.io);
        defer a.mutex.unlock(a.io);
        const idx = batchIdx(id);
        const b = &a.batches[idx];
        if (!b.active or b.id != id) return;
        while (b.left > 0) {
            if (a.reap() == 0) std.atomic.spinLoopHint();
        }
        const failed = b.failed;
        a.clearActive(idx);
        if (failed) return error.ReadFailed;
    }
};

test "AIO rows equal the pool's, across a ring that wraps" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // a [rows, 100] weight table and its [rows, 3] scales, rows straddling block boundaries
    const rows = 300;
    var json_buf: [256]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},100],\"data_offsets\":[0,{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},3],\"data_offsets\":[{d},{d}]}}}}", .{ rows, rows * 100, rows, rows * 100, rows * 103 });
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    for (0..rows * 103) |i| try file.append(a, @intCast((i * 7 + 3) % 251));
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var t = try engram_io.Tables.open(a, io, dir);
    defer t.close();
    const tab = t.layers.get(1).?;
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const aio = Aio.init(a, io, 16) catch |e| switch (e) {
        error.AioUnavailable => return error.SkipZigTest,
        else => return e,
    };
    defer aio.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    for (0..12) |round| {
        var ids: [6]i64 = undefined;
        for (&ids) |*x| x.* = prng.random().intRangeLessThan(i64, 0, rows);
        var want_w: [6 * 100]u8 = undefined;
        var want_s: [6 * 3]u8 = undefined;
        try pool.gather(tab, &ids, &want_w, &want_s);
        var got_w: [6 * 100]u8 = @splat(0);
        var got_s: [6 * 3]u8 = @splat(0);
        if (round % 3 == 0) try aio.touch(tab, ids[0..2]);
        const id = try aio.start(tab, &ids, &got_w, &got_s);
        try aio.wait(id);
        try std.testing.expectEqualSlices(u8, &want_w, &got_w);
        try std.testing.expectEqualSlices(u8, &want_s, &got_s);
        // Weight-only startOpt(null) matches weights byte-for-byte, and empty/touchOne work cleanly.
        @memset(&got_w, 0);
        const wid = try aio.startOpt(tab, &ids, &got_w, null);
        try aio.wait(wid);
        try std.testing.expectEqualSlices(u8, &want_w, &got_w);
        try std.testing.expectEqual(@as(u64, 0), try aio.startOpt(tab, &.{}, &got_w, null));
        try aio.wait(0);
        if (round % 4 == 0) try aio.touchOne(tab, ids[0]);
    }
    var big_w: [9 * 100]u8 = undefined;
    var big_s: [9 * 3]u8 = undefined;
    const nine: [9]i64 = @splat(0);
    try std.testing.expectError(error.TooManyRows, aio.start(tab, &nine, &big_w, &big_s));
}

test "a refused row id leaves the ring and its allocations as they were" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const rows = 40;
    var json_buf: [256]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},100],\"data_offsets\":[0,{d}]}},\"layers.1.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},3],\"data_offsets\":[{d},{d}]}}}}", .{ rows, rows * 100, rows, rows * 100, rows * 103 });
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    for (0..rows * 103) |i| try file.append(a, @intCast((i * 7 + 3) % 251));
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var t = try engram_io.Tables.open(a, io, dir);
    defer t.close();
    const tab = t.layers.get(1).?;
    const aio = Aio.init(a, io, 16) catch |e| switch (e) {
        error.AioUnavailable => return error.SkipZigTest,
        else => return e,
    };
    defer aio.deinit();
    var w: [2 * 100]u8 = undefined;
    var sc: [2 * 3]u8 = undefined;
    // an id past the table after a good one, and a negative id: refused before anything is allocated
    try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{ 3, rows }, &w, &sc));
    try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{-1}, w[0..100], sc[0..3]));
    // the ring still reads: the same bytes as the pool
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    var want_w: [2 * 100]u8 = undefined;
    var want_s: [2 * 3]u8 = undefined;
    try pool.gather(tab, &.{ 3, rows - 1 }, &want_w, &want_s);
    const id = try aio.start(tab, &.{ 3, rows - 1 }, &w, &sc);
    try aio.wait(id);
    try std.testing.expectEqualSlices(u8, &want_w, &w);
    try std.testing.expectEqualSlices(u8, &want_s, &sc);
}
