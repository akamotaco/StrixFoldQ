//! Bounded host-RAM acceleration for Engram NVMe reads:
//! 1. Rank-local pinned scale slice (`ScalePin`): for FITQ `int8row` (`row_s == 2`), pins only this rank's
//!    contiguous `[row_lo, row_hi)` scale rows via O_DIRECT sequential reads (0 page-cache bloat), eliminating
//!    50% of all NVMe IOPS even on 100% cold misses.
//! 2. 2-way exact-LRU host-RAM row cache (`LayerCache`): stores exact raw weight (and scale when unpinned) bytes
//!    in a fixed memory budget split evenly across Engram layers; zero heap allocations on the hot path.
//! 3. Generational in-batch deduplication (`BatchPlan`): coalesces repeated row IDs within a single decode round
//!    or 2,048-token prefill chunk before submitting NVMe I/O.
//! All bytes served are bit-for-bit identical to uncached reads from the immutable Engram table files.
const std = @import("std");
const builtin = @import("builtin");
const dio = @import("core").direct_io;
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");

const empty_tag: u64 = std.math.maxInt(u64);

/// Best-effort Linux `mlock` for hot Engram RAM buffers so `kswapd` never swaps an in-RAM cache/pin to disk.
/// Locking also faults anonymous pages into physical RAM immediately so `MemAvailable` reflects true RSS.
pub fn lockSlice(ptr: [*]const u8, len: usize) bool {
    if (builtin.os.tag != .linux or len == 0) return false;
    const linux = std.os.linux;
    const rc = linux.syscall2(.mlock, @intFromPtr(ptr), len);
    return linux.errno(rc) == .SUCCESS;
}

/// Unlocks strictly interior whole pages of `[ptr, ptr + len)` so adjacent allocations sharing boundary pages
/// are never unlocked accidentally.
pub fn unlockSlice(ptr: [*]const u8, len: usize) void {
    if (builtin.os.tag != .linux or len < 4096) return;
    const linux = std.os.linux;
    const lo = std.mem.alignForward(usize, @intFromPtr(ptr), 4096);
    const hi = std.mem.alignBackward(usize, @intFromPtr(ptr) + len, 4096);
    if (hi > lo) _ = linux.syscall2(.munlock, lo, hi - lo);
}

fn mix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Sequential O_DIRECT read of `[file_off, file_off + dst.len)` through a 4 MiB aligned bounce buffer so the Linux
/// page cache is not polluted with a duplicate copy. Falls back to `fd_buf` if `fd_direct < 0` or direct read fails.
fn readSpanDirect(gpa: std.mem.Allocator, fd_direct: std.c.fd_t, fd_buf: std.c.fd_t, dst: []u8, file_off: u64) !void {
    if (dst.len == 0) return;
    if (fd_direct < 0) return engram_io.preadAll(fd_buf, dst, file_off);
    const blk: usize = dio.alignment;
    const chunk_bytes: usize = 4 << 20;
    const bounce = try gpa.alignedAlloc(u8, .fromByteUnits(blk), chunk_bytes);
    defer gpa.free(bounce);

    var cur_out: usize = 0;
    while (cur_out < dst.len) {
        const pos = file_off + cur_out;
        const aligned_pos = std.mem.alignBackward(u64, pos, blk);
        const lead: usize = @intCast(pos - aligned_pos);
        const rem = dst.len - cur_out;
        const want = @min(rem, chunk_bytes - lead);
        const req = std.mem.alignForward(usize, lead + want, blk);
        var got: usize = 0;
        var fell_back = false;
        while (got < lead + want) {
            const n = std.c.pread(fd_direct, bounce.ptr + got, req - got, @intCast(aligned_pos + got));
            if (n < 0) {
                if (std.c.errno(n) == .INTR) continue;
                fell_back = true;
                break;
            }
            if (n == 0) break;
            got += @intCast(n);
        }
        if (fell_back or got < lead + want) {
            // Fall back cleanly to buffered pread for the remainder (e.g. FS rejecting O_DIRECT on partial tail).
            return engram_io.preadAll(fd_buf, dst[cur_out..], file_off + cur_out);
        }
        @memcpy(dst[cur_out..][0..want], bounce[lead..][0..want]);
        cur_out += want;
    }
}

/// Immutable rank-local scale slice(s) (1 contiguous range or up to `max_spans` interleaved spans) of one Engram layer.
pub const ScalePin = struct {
    pub const PinSpan = struct {
        row_lo: u64,
        row_hi: u64,
        data_off: usize,
    };

    spans: [engram_io.max_spans]PinSpan = undefined,
    n_spans: u8 = 0,
    row_s: usize = 0,
    data: []u8 = &.{},
    locked: bool = false,

    pub fn load(gpa: std.mem.Allocator, t: engram_io.Table, row_lo: u64, row_hi: u64) !ScalePin {
        return loadSpans(gpa, t, &.{.{ .lo = row_lo, .hi = row_hi }});
    }

    pub fn loadSpans(gpa: std.mem.Allocator, t: engram_io.Table, req_spans: []const engram.RowSpan) !ScalePin {
        if (req_spans.len == 0 or req_spans.len > engram_io.max_spans or t.row_s == 0) return .{};
        var total_rows: usize = 0;
        var out_spans: [engram_io.max_spans]PinSpan = undefined;
        var n_out: u8 = 0;
        for (req_spans) |sp| {
            if (sp.hi <= sp.lo) continue;
            if (!t.hasRow(sp.lo) or !t.hasRow(sp.hi - 1)) return .{};
            // Verify every row in [sp.lo, sp.hi) belongs to one contiguous span in the underlying scale file.
            if (t.n_spans > 0) {
                var covered = false;
                for (t.spans[0..t.n_spans]) |ts| {
                    if (sp.lo >= ts.row_lo and sp.hi <= ts.row_hi) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) return error.BadEngramTable;
            }
            const count: usize = @intCast(sp.hi - sp.lo);
            const off_lo = t.scaleOffset(sp.lo);
            const off_hi = t.scaleOffset(sp.hi - 1);
            if (off_hi < off_lo or off_hi - off_lo != @as(u64, count - 1) * t.row_s) return error.BadEngramTable;
            out_spans[n_out] = .{ .row_lo = sp.lo, .row_hi = sp.hi, .data_off = total_rows * t.row_s };
            n_out += 1;
            total_rows += count;
        }
        if (n_out == 0 or total_rows == 0) return .{};
        const data = try gpa.alloc(u8, total_rows * t.row_s);
        errdefer gpa.free(data);
        for (out_spans[0..n_out]) |ps| {
            const bytes: usize = @intCast((ps.row_hi - ps.row_lo) * t.row_s);
            try readSpanDirect(gpa, t.fd_sd, t.fd_s, data[ps.data_off..][0..bytes], t.scaleOffset(ps.row_lo));
        }
        return .{ .spans = out_spans, .n_spans = n_out, .row_s = t.row_s, .data = data };
    }

    pub fn lockMemory(p: *ScalePin) usize {
        if (p.data.len == 0 or p.locked) return if (p.locked) p.data.len else 0;
        if (lockSlice(p.data.ptr, p.data.len)) {
            p.locked = true;
            return p.data.len;
        }
        return 0;
    }

    pub fn deinit(p: *ScalePin, gpa: std.mem.Allocator) void {
        if (p.data.len > 0) {
            if (p.locked) unlockSlice(p.data.ptr, p.data.len);
            gpa.free(p.data);
        }
        p.* = .{};
    }

    pub inline fn active(p: *const ScalePin) bool {
        return p.data.len > 0;
    }

    pub inline fn get(p: *const ScalePin, row: u64) ?[]const u8 {
        for (p.spans[0..p.n_spans]) |ps| {
            if (row >= ps.row_lo and row < ps.row_hi) {
                const idx: usize = @intCast(row - ps.row_lo);
                return p.data[ps.data_off + idx * p.row_s ..][0..p.row_s];
            }
        }
        return null;
    }
};

/// 2-way exact-LRU host-RAM cache for one Engram layer.
pub const LayerCache = struct {
    sets: usize = 0,
    row_w: usize = 0,
    row_s: usize = 0,
    store_s: bool = false,
    tags: []u64 = &.{},
    w_buf: []u8 = &.{},
    s_buf: []u8 = &.{},
    victim: []u8 = &.{},
    locked: bool = false,
    locked_mask: u8 = 0,
    mutex: std.Io.Mutex = .init,

    pub fn init(gpa: std.mem.Allocator, budget_bytes: usize, row_w: usize, row_s: usize, store_s: bool) !LayerCache {
        if (budget_bytes == 0 or row_w == 0) return .{};
        // Per set (2 ways): 2 * (8 + row_w + (store_s ? row_s : 0)) + 1 victim byte.
        const per_way = @sizeOf(u64) + row_w + (if (store_s) row_s else 0);
        const per_set = 2 * per_way + 1;
        const sets = budget_bytes / per_set;
        if (sets == 0) return .{};
        const slots = 2 * sets;
        const tags = try gpa.alloc(u64, slots);
        errdefer gpa.free(tags);
        @memset(tags, empty_tag);
        const w_buf = try gpa.alloc(u8, slots * row_w);
        errdefer gpa.free(w_buf);
        const s_buf: []u8 = if (store_s) try gpa.alloc(u8, slots * row_s) else &.{};
        errdefer if (store_s) gpa.free(s_buf);
        const victim = try gpa.alloc(u8, sets);
        errdefer gpa.free(victim);
        @memset(victim, 0);
        return .{
            .sets = sets,
            .row_w = row_w,
            .row_s = row_s,
            .store_s = store_s,
            .tags = tags,
            .w_buf = w_buf,
            .s_buf = s_buf,
            .victim = victim,
        };
    }

    pub fn lockMemory(c: *LayerCache) usize {
        if (c.sets == 0) return 0;
        if (c.locked_mask != 0) return c.lockedBytes();
        var got: usize = 0;
        var mask: u8 = 0;
        var all_ok = true;
        const tb = std.mem.sliceAsBytes(c.tags);
        if (lockSlice(tb.ptr, tb.len)) {
            got += tb.len;
            mask |= 1;
        } else all_ok = false;
        if (lockSlice(c.w_buf.ptr, c.w_buf.len)) {
            got += c.w_buf.len;
            mask |= 2;
        } else {
            all_ok = false;
            std.log.warn("engram_cache: mlock failed for w_buf ({d} MiB); falling back to pre-faulted pages", .{c.w_buf.len >> 20});
            // Even without mlock permission, pre-fault w_buf so NonCmaAvail reflects actual physical RAM.
            @memset(c.w_buf, 0);
        }
        if (c.store_s and c.s_buf.len > 0) {
            if (lockSlice(c.s_buf.ptr, c.s_buf.len)) {
                got += c.s_buf.len;
                mask |= 4;
            } else {
                all_ok = false;
                @memset(c.s_buf, 0);
            }
        }
        if (lockSlice(c.victim.ptr, c.victim.len)) {
            got += c.victim.len;
            mask |= 8;
        } else all_ok = false;
        c.locked_mask = mask;
        c.locked = all_ok and got > 0;
        return got;
    }

    fn lockedBytes(c: *const LayerCache) usize {
        var total: usize = 0;
        if (c.locked_mask & 1 != 0) total += c.tags.len * @sizeOf(u64);
        if (c.locked_mask & 2 != 0) total += c.w_buf.len;
        if (c.locked_mask & 4 != 0) total += c.s_buf.len;
        if (c.locked_mask & 8 != 0) total += c.victim.len;
        return total;
    }

    pub fn deinit(c: *LayerCache, gpa: std.mem.Allocator) void {
        if (c.sets > 0) {
            if (c.locked_mask & 1 != 0) {
                const tb = std.mem.sliceAsBytes(c.tags);
                unlockSlice(tb.ptr, tb.len);
            }
            if (c.locked_mask & 2 != 0) unlockSlice(c.w_buf.ptr, c.w_buf.len);
            if (c.locked_mask & 4 != 0) unlockSlice(c.s_buf.ptr, c.s_buf.len);
            if (c.locked_mask & 8 != 0) unlockSlice(c.victim.ptr, c.victim.len);
            gpa.free(c.tags);
            gpa.free(c.w_buf);
            if (c.store_s) gpa.free(c.s_buf);
            gpa.free(c.victim);
        }
        c.* = .{};
    }

    pub fn bytesUsed(c: *const LayerCache) usize {
        if (c.sets == 0) return 0;
        return c.tags.len * @sizeOf(u64) + c.w_buf.len + c.s_buf.len + c.victim.len;
    }

    inline fn setOf(c: *const LayerCache, row: u64) usize {
        return @intCast((@as(u128, mix64(row)) * c.sets) >> 64);
    }

    /// Look up `row` (caller holds `c.mutex`). Copies weight (and scale if `c.store_s`) on hit.
    inline fn lookupLocked(c: *LayerCache, row: u64, dst_w: []u8, dst_s: ?[]u8) bool {
        const s = c.setOf(row);
        const base = s * 2;
        if (c.tags[base] == row) {
            c.victim[s] = 1;
            @memcpy(dst_w, c.w_buf[base * c.row_w ..][0..c.row_w]);
            if (c.store_s) if (dst_s) |ds| @memcpy(ds, c.s_buf[base * c.row_s ..][0..c.row_s]);
            return true;
        }
        if (c.tags[base + 1] == row) {
            c.victim[s] = 0;
            @memcpy(dst_w, c.w_buf[(base + 1) * c.row_w ..][0..c.row_w]);
            if (c.store_s) if (dst_s) |ds| @memcpy(ds, c.s_buf[(base + 1) * c.row_s ..][0..c.row_s]);
            return true;
        }
        return false;
    }

    /// Insert `row` (caller holds `c.mutex`). Exact 2-way LRU replacement.
    inline fn insertLocked(c: *LayerCache, row: u64, src_w: []const u8, src_s: ?[]const u8) void {
        const s = c.setOf(row);
        const base = s * 2;
        const way: usize = if (c.tags[base] == row)
            0
        else if (c.tags[base + 1] == row)
            1
        else if (c.tags[base] == empty_tag)
            0
        else if (c.tags[base + 1] == empty_tag)
            1
        else
            c.victim[s];
        const slot = base + way;
        c.tags[slot] = row;
        @memcpy(c.w_buf[slot * c.row_w ..][0..c.row_w], src_w);
        if (c.store_s) if (src_s) |ss| @memcpy(c.s_buf[slot * c.row_s ..][0..c.row_s], ss);
        c.victim[s] = @intCast(1 - way);
    }
};

pub const Dup = struct {
    dst_i: u32,
    miss_idx: u32,
};

/// Pre-allocated per-caller scratch for cache lookup, generational in-batch deduplication, and miss gather/scatter.
pub const BatchPlan = struct {
    cap: usize = 0,
    row_w: usize = 0,
    row_s: usize = 0,
    // Generational open-addressed hash table (size = power of 2 >= 2 * cap).
    ht_mask: usize = 0,
    ht_gen: u32 = 0,
    ht_stamps: []u32 = &.{},
    ht_keys: []u64 = &.{},
    ht_vals: []u32 = &.{},
    // Unique misses to read from NVMe.
    miss_ids: []i64 = &.{},
    miss_dst: []u32 = &.{},
    miss_w: []u8 = &.{},
    miss_s: []u8 = &.{},
    n_miss: usize = 0,
    // Duplicate misses resolved by copying from `miss_w[miss_idx]`.
    dups: []Dup = &.{},
    n_dups: usize = 0,
    need_scales: bool = true,
    locked: bool = false,

    pub fn init(gpa: std.mem.Allocator, cap: usize, row_w: usize, row_s: usize) !BatchPlan {
        if (cap == 0) return .{};
        var ht_sz: usize = 64;
        while (ht_sz < cap * 2) ht_sz <<= 1;
        const stamps = try gpa.alloc(u32, ht_sz);
        errdefer gpa.free(stamps);
        @memset(stamps, 0);
        const keys = try gpa.alloc(u64, ht_sz);
        errdefer gpa.free(keys);
        const vals = try gpa.alloc(u32, ht_sz);
        errdefer gpa.free(vals);
        const miss_ids = try gpa.alloc(i64, cap);
        errdefer gpa.free(miss_ids);
        const miss_dst = try gpa.alloc(u32, cap);
        errdefer gpa.free(miss_dst);
        const miss_w = try gpa.alloc(u8, cap * row_w);
        errdefer gpa.free(miss_w);
        const miss_s = try gpa.alloc(u8, cap * row_s);
        errdefer gpa.free(miss_s);
        const dups = try gpa.alloc(Dup, cap);
        errdefer gpa.free(dups);
        return .{
            .cap = cap,
            .row_w = row_w,
            .row_s = row_s,
            .ht_mask = ht_sz - 1,
            .ht_stamps = stamps,
            .ht_keys = keys,
            .ht_vals = vals,
            .miss_ids = miss_ids,
            .miss_dst = miss_dst,
            .miss_w = miss_w,
            .miss_s = miss_s,
            .dups = dups,
        };
    }

    pub fn lockMemory(p: *BatchPlan) usize {
        if (p.cap == 0 or p.locked) return 0;
        var got: usize = 0;
        const slices = [_][]const u8{
            std.mem.sliceAsBytes(p.ht_stamps),
            std.mem.sliceAsBytes(p.ht_keys),
            std.mem.sliceAsBytes(p.ht_vals),
            std.mem.sliceAsBytes(p.miss_ids),
            std.mem.sliceAsBytes(p.miss_dst),
            p.miss_w,
            p.miss_s,
            std.mem.sliceAsBytes(p.dups),
        };
        for (slices) |sl| {
            if (sl.len > 0 and lockSlice(sl.ptr, sl.len)) got += sl.len;
        }
        p.locked = got > 0;
        return got;
    }

    pub fn deinit(p: *BatchPlan, gpa: std.mem.Allocator) void {
        if (p.cap > 0) {
            if (p.locked) {
                const slices = [_][]const u8{
                    std.mem.sliceAsBytes(p.ht_stamps),
                    std.mem.sliceAsBytes(p.ht_keys),
                    std.mem.sliceAsBytes(p.ht_vals),
                    std.mem.sliceAsBytes(p.miss_ids),
                    std.mem.sliceAsBytes(p.miss_dst),
                    p.miss_w,
                    p.miss_s,
                    std.mem.sliceAsBytes(p.dups),
                };
                for (slices) |sl| unlockSlice(sl.ptr, sl.len);
            }
            gpa.free(p.ht_stamps);
            gpa.free(p.ht_keys);
            gpa.free(p.ht_vals);
            gpa.free(p.miss_ids);
            gpa.free(p.miss_dst);
            gpa.free(p.miss_w);
            gpa.free(p.miss_s);
            gpa.free(p.dups);
        }
        p.* = .{};
    }

    fn reset(p: *BatchPlan) void {
        p.n_miss = 0;
        p.n_dups = 0;
        p.ht_gen +%= 1;
        if (p.ht_gen == 0) {
            @memset(p.ht_stamps, 0);
            p.ht_gen = 1;
        }
    }

    /// Look up or insert `row` -> `new_val` in the generational dedup table. Returns existing index on duplicate.
    inline fn dedupPut(p: *BatchPlan, row: u64, new_val: u32) ?u32 {
        var idx: usize = @intCast(mix64(row) & p.ht_mask);
        const gen = p.ht_gen;
        while (true) {
            if (p.ht_stamps[idx] != gen) {
                p.ht_stamps[idx] = gen;
                p.ht_keys[idx] = row;
                p.ht_vals[idx] = new_val;
                return null;
            }
            if (p.ht_keys[idx] == row) return p.ht_vals[idx];
            idx = (idx + 1) & p.ht_mask;
        }
    }

    pub fn missIds(p: *const BatchPlan) []const i64 {
        return p.miss_ids[0..p.n_miss];
    }

    pub fn missW(p: *BatchPlan) []u8 {
        return p.miss_w[0 .. p.n_miss * p.row_w];
    }

    pub fn missS(p: *BatchPlan) ?[]u8 {
        return if (p.need_scales) p.miss_s[0 .. p.n_miss * p.row_s] else null;
    }

    pub fn missSAlways(p: *BatchPlan) []u8 {
        return p.miss_s[0 .. p.n_miss * p.row_s];
    }
};

pub const Options = struct {
    row_cache_bytes: usize = 0,
    pin_scales: bool = false,
    mlock: bool = false,
    /// Percentage [0..100] of `row_cache_bytes` allocated to Engram layer 0 (L1, ~0.7 ms L0 runway) when
    /// `n_layers == 2`. Layer 1 (L14) overlaps 13 layers (~12 ms Stretch 1 runway) and gets the remainder.
    l1_cache_pct: u8 = 50,
};

pub const Stats = struct {
    lookups: u64 = 0,
    cache_hits: u64 = 0,
    dedup_hits: u64 = 0,
    disk_rows: u64 = 0,
    pin_scale_hits: u64 = 0,
};

/// Multi-layer Engram acceleration state (pins, caches, reusable plans, and counters).
pub const EngramCache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    n_layers: usize = 0,
    pins: [engram.max_layers]ScalePin = .{ .{}, .{} },
    caches: [engram.max_layers]LayerCache = .{ .{}, .{} },
    decode_plans: [engram.max_layers]BatchPlan = .{ .{}, .{} },
    prefill_plan: BatchPlan = .{},
    locked_bytes: usize = 0,
    // Atomic counters (prefill ahead thread and decode thread may update concurrently).
    lookups: std.atomic.Value(u64) = .init(0),
    cache_hits: std.atomic.Value(u64) = .init(0),
    dedup_hits: std.atomic.Value(u64) = .init(0),
    disk_rows: std.atomic.Value(u64) = .init(0),
    pin_scale_hits: std.atomic.Value(u64) = .init(0),

    pub fn initCols(
        gpa: std.mem.Allocator,
        io: std.Io,
        engram_layers: []const u16,
        tables: *const engram_io.Tables,
        hasher: *const engram.Hasher,
        cols_map: []const u8,
        decode_cap: usize,
        prefill_cap: usize,
        opt: Options,
    ) !*EngramCache {
        const ec = try gpa.create(EngramCache);
        ec.* = .{ .gpa = gpa, .io = io, .n_layers = @min(engram.max_layers, engram_layers.len) };
        errdefer ec.deinit();

        var max_rw: usize = 0;
        var max_rs: usize = 0;
        const pct: usize = @min(opt.l1_cache_pct, 100);
        const l0_budget = if (ec.n_layers == 2) (opt.row_cache_bytes * pct) / 100 else if (ec.n_layers > 0) opt.row_cache_bytes / ec.n_layers else 0;

        for (0..ec.n_layers) |j| {
            const li = engram_layers[j];
            const t = tables.layers.get(li) orelse return error.MissingEngramTable;
            max_rw = @max(max_rw, t.row_w);
            max_rs = @max(max_rs, t.row_s);

            if (opt.pin_scales and t.format == .int8row and t.row_s <= 4 and cols_map.len > 0) {
                var sp_buf: [4]engram.RowSpan = undefined;
                const spans = hasher.rankRowSpans(j, cols_map, t.rows, &sp_buf);
                ec.pins[j] = try ScalePin.loadSpans(gpa, t, spans);
                if (opt.mlock) ec.locked_bytes += ec.pins[j].lockMemory();
            }
            const store_s = !ec.pins[j].active();
            const layer_budget = if (ec.n_layers == 2)
                (if (j == 0) l0_budget else opt.row_cache_bytes - l0_budget)
            else
                l0_budget;
            if (layer_budget > 0) {
                ec.caches[j] = try LayerCache.init(gpa, layer_budget, t.row_w, t.row_s, store_s);
                if (opt.mlock) ec.locked_bytes += ec.caches[j].lockMemory();
            }
        }
        if (max_rw > 0 and max_rs > 0) {
            for (0..ec.n_layers) |j| {
                ec.decode_plans[j] = try BatchPlan.init(gpa, decode_cap, max_rw, max_rs);
                if (opt.mlock) ec.locked_bytes += ec.decode_plans[j].lockMemory();
            }
            ec.prefill_plan = try BatchPlan.init(gpa, prefill_cap, max_rw, max_rs);
            if (opt.mlock) ec.locked_bytes += ec.prefill_plan.lockMemory();
        }
        return ec;
    }

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        engram_layers: []const u16,
        tables: *const engram_io.Tables,
        hasher: *const engram.Hasher,
        lo: usize,
        hi: usize,
        decode_cap: usize,
        prefill_cap: usize,
        opt: Options,
    ) !*EngramCache {
        var cmap: [engram.max_cols]u8 = undefined;
        const k = if (hi > lo) @min(hi - lo, engram.max_cols) else 0;
        for (0..k) |i| cmap[i] = @intCast(lo + i);
        return initCols(gpa, io, engram_layers, tables, hasher, cmap[0..k], decode_cap, prefill_cap, opt);
    }

    pub fn deinit(ec: *EngramCache) void {
        for (0..engram.max_layers) |j| {
            ec.pins[j].deinit(ec.gpa);
            ec.caches[j].deinit(ec.gpa);
            ec.decode_plans[j].deinit(ec.gpa);
        }
        ec.prefill_plan.deinit(ec.gpa);
        ec.gpa.destroy(ec);
    }

    pub fn totalPinBytes(ec: *const EngramCache) usize {
        var b: usize = 0;
        for (0..ec.n_layers) |j| b += ec.pins[j].data.len;
        return b;
    }

    pub fn totalCacheBytes(ec: *const EngramCache) usize {
        var b: usize = 0;
        for (0..ec.n_layers) |j| b += ec.caches[j].bytesUsed();
        return b;
    }

    pub fn layerCacheBytes(ec: *const EngramCache, j: usize) usize {
        return if (j < ec.n_layers) ec.caches[j].bytesUsed() else 0;
    }

    pub fn totalLockedBytes(ec: *const EngramCache) usize {
        return ec.locked_bytes;
    }

    pub fn totalCacheSlots(ec: *const EngramCache) usize {
        var n: usize = 0;
        for (0..ec.n_layers) |j| n += ec.caches[j].sets * 2;
        return n;
    }

    pub fn stats(ec: *const EngramCache) Stats {
        return .{
            .lookups = ec.lookups.load(.monotonic),
            .cache_hits = ec.cache_hits.load(.monotonic),
            .dedup_hits = ec.dedup_hits.load(.monotonic),
            .disk_rows = ec.disk_rows.load(.monotonic),
            .pin_scale_hits = ec.pin_scale_hits.load(.monotonic),
        };
    }

    /// Resolve cache hits, pinned scales, and in-batch duplicates for `ids` into `out_w`/`out_s`.
    /// Populates `plan` with only the unique misses requiring NVMe I/O.
    pub fn prepare(ec: *EngramCache, j: usize, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8, plan: *BatchPlan) !void {
        if (j >= ec.n_layers) return error.NotAnEngramLayer;
        if (ids.len > plan.cap) return error.TooManyRows;
        if (out_w.len < ids.len * t.row_w or out_s.len < ids.len * t.row_s) return error.BadSize;
        for (ids) |x| if (x < 0 or !t.hasRow(@intCast(x))) return error.RowOutOfRange;

        plan.reset();
        plan.row_w = t.row_w;
        plan.row_s = t.row_s;
        const pin = &ec.pins[j];
        const has_pin = pin.active();
        const lc = &ec.caches[j];
        const has_cache = lc.sets > 0;
        var all_scales_pinned = has_pin;

        var c_hits: u64 = 0;
        var d_hits: u64 = 0;
        var p_hits: u64 = 0;

        if (has_cache) lc.mutex.lockUncancelable(ec.io);
        defer if (has_cache) lc.mutex.unlock(ec.io);

        for (ids, 0..) |raw_id, i| {
            if (has_cache and i + 4 < ids.len) {
                const pf_s = lc.setOf(@intCast(ids[i + 4]));
                @prefetch(&lc.tags[pf_s * 2], .{ .rw = .read, .locality = 1, .cache = .data });
                @prefetch(&lc.w_buf[pf_s * 2 * lc.row_w], .{ .rw = .read, .locality = 1, .cache = .data });
            }
            const row: u64 = @intCast(raw_id);
            const dw = out_w[i * t.row_w ..][0..t.row_w];
            const ds = out_s[i * t.row_s ..][0..t.row_s];

            var got_pin_scale = false;
            if (has_pin) {
                if (pin.get(row)) |ps| {
                    @memcpy(ds, ps);
                    got_pin_scale = true;
                    p_hits += 1;
                } else {
                    all_scales_pinned = false;
                }
            }

            if (has_cache and (got_pin_scale or lc.store_s)) {
                if (lc.lookupLocked(row, dw, if (got_pin_scale) null else ds)) {
                    c_hits += 1;
                    continue;
                }
            }

            const next_u: u32 = @intCast(plan.n_miss);
            if (plan.dedupPut(row, next_u)) |first_u| {
                plan.dups[plan.n_dups] = .{ .dst_i = @intCast(i), .miss_idx = first_u };
                plan.n_dups += 1;
                d_hits += 1;
            } else {
                plan.miss_ids[plan.n_miss] = raw_id;
                plan.miss_dst[plan.n_miss] = @intCast(i);
                plan.n_miss += 1;
            }
        }
        plan.need_scales = !all_scales_pinned;

        _ = ec.lookups.fetchAdd(ids.len, .monotonic);
        if (c_hits > 0) _ = ec.cache_hits.fetchAdd(c_hits, .monotonic);
        if (d_hits > 0) _ = ec.dedup_hits.fetchAdd(d_hits, .monotonic);
        if (plan.n_miss > 0) _ = ec.disk_rows.fetchAdd(plan.n_miss, .monotonic);
        if (p_hits > 0) _ = ec.pin_scale_hits.fetchAdd(p_hits, .monotonic);
    }

    /// Scatter completed miss reads from `plan` into `out_w`/`out_s` (including duplicates) and populate cache.
    /// Fuses scatter + cache insert per miss while each 128 B row is hot in L1 cache.
    pub fn finish(ec: *EngramCache, j: usize, t: engram_io.Table, out_w: []u8, out_s: []u8, plan: *const BatchPlan) void {
        ec.finishWithPopulate(j, t, out_w, out_s, plan, true);
    }

    /// Scatter completed miss reads from `plan` into `out_w`/`out_s`, optionally skipping cache insertion
    /// (`populate_cache == false`) so large streaming prefill scans do not evict hot decode Engram rows.
    pub fn finishWithPopulate(ec: *EngramCache, j: usize, t: engram_io.Table, out_w: []u8, out_s: []u8, plan: *const BatchPlan, populate_cache: bool) void {
        if (plan.n_miss == 0) return;
        const rw = t.row_w;
        const rs = t.row_s;
        const copy_s = plan.need_scales;
        const lc = &ec.caches[j];
        if (populate_cache and lc.sets > 0) {
            lc.mutex.lockUncancelable(ec.io);
            defer lc.mutex.unlock(ec.io);
            for (0..plan.n_miss) |u| {
                if (u + 4 < plan.n_miss) {
                    const pf_s = lc.setOf(@intCast(plan.miss_ids[u + 4]));
                    @prefetch(&lc.tags[pf_s * 2], .{ .rw = .write, .locality = 1, .cache = .data });
                    @prefetch(&lc.w_buf[pf_s * 2 * lc.row_w], .{ .rw = .write, .locality = 1, .cache = .data });
                }
                const dst_i: usize = plan.miss_dst[u];
                const sw = plan.miss_w[u * rw ..][0..rw];
                @memcpy(out_w[dst_i * rw ..][0..rw], sw);
                if (copy_s) @memcpy(out_s[dst_i * rs ..][0..rs], plan.miss_s[u * rs ..][0..rs]);
                const row: u64 = @intCast(plan.miss_ids[u]);
                const ss: ?[]const u8 = if (lc.store_s) plan.miss_s[u * rs ..][0..rs] else null;
                lc.insertLocked(row, sw, ss);
            }
        } else {
            for (0..plan.n_miss) |u| {
                const dst_i: usize = plan.miss_dst[u];
                @memcpy(out_w[dst_i * rw ..][0..rw], plan.miss_w[u * rw ..][0..rw]);
                if (copy_s) @memcpy(out_s[dst_i * rs ..][0..rs], plan.miss_s[u * rs ..][0..rs]);
            }
        }
        for (plan.dups[0..plan.n_dups]) |d| {
            const dst_i: usize = d.dst_i;
            const u: usize = d.miss_idx;
            @memcpy(out_w[dst_i * rw ..][0..rw], plan.miss_w[u * rw ..][0..rw]);
            if (copy_s) @memcpy(out_s[dst_i * rs ..][0..rs], plan.miss_s[u * rs ..][0..rs]);
        }
    }
};

test "ScalePin O_DIRECT + RowCache + dedup are bit-identical to pool.gather (unaligned offsets & EOF)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Build an int8row toy table with unaligned base_s (1280) and unaligned EOF (not multiple of 4096).
    const n_rows: usize = 3000;
    const row_w: usize = 256;
    const row_s: usize = 2;
    const base_s: usize = 1280;
    const base_w: usize = base_s + n_rows * row_s + 333; // also unaligned
    const total_len = base_w + n_rows * row_w + 17; // unaligned EOF
    const blob = try a.alloc(u8, total_len);
    defer a.free(blob);
    for (blob, 0..) |*b, i| b.* = @intCast((i * 131 + 17) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = blob });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    const fitq_path = try std.fs.path.join(a, &.{ dir, "model.fitq" });
    defer a.free(fitq_path);

    var json_buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{{\"format\":\"int8row\",\"layers\":{{\"1\":{{\"path_w\":\"{s}\",\"base_w\":{d},\"row_w\":{d},\"path_s\":\"{s}\",\"base_s\":{d},\"row_s\":{d},\"rows\":{d}}}}}}}", .{ fitq_path, base_w, row_w, fitq_path, base_s, row_s, n_rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    const tab = tables.layers.get(1).?;
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);

    // Construct a minimal Hasher covering [0, n_rows) split across 2 ranks.
    var hasher: engram.Hasher = .{
        .layers = 1,
        .ngram = 2,
        .heads = 2,
        .mult = @splat(@splat(1)),
        .map = &.{0},
        .pad = 0,
    };
    hasher.primes[0][0] = 1500;
    hasher.primes[0][1] = 1500;
    hasher.offsets[0][0] = 0;
    hasher.offsets[0][1] = 1500;

    // Rank 1 covers [1500, 3000): test both pinned-scales + small cache (forces evictions) and unpinned + cache.
    const layers = [_]u16{1};
    for ([_]bool{ true, false }) |pin_scales| {
        const ec = try EngramCache.init(a, io, &layers, &tables, &hasher, 1, 2, 128, 128, .{
            .row_cache_bytes = 64 * 1024, // ~240 slots -> forces evictions across 1500 rows
            .pin_scales = pin_scales,
        });
        defer ec.deinit();
        if (pin_scales) try std.testing.expectEqual(@as(usize, 1500 * row_s), ec.totalPinBytes());

        var prng = std.Random.DefaultPrng.init(42);
        for (0..8) |iter| {
            var ids: [64]i64 = undefined;
            for (&ids, 0..) |*id, k| {
                // Skewed mix: half hot [1500..1520), half random across [1500..3000) -> tests hits, dedups, misses, evictions.
                id.* = if (k % 2 == 0)
                    @intCast(1500 + (k + iter * 3) % 20)
                else
                    prng.random().intRangeLessThan(i64, 1500, n_rows);
            }
            var want_w: [64 * row_w]u8 = undefined;
            var want_s: [64 * row_s]u8 = undefined;
            try pool.gather(tab, &ids, &want_w, &want_s);

            var got_w: [64 * row_w]u8 = @splat(0);
            var got_s: [64 * row_s]u8 = @splat(0);
            const plan = &ec.decode_plans[0];
            try ec.prepare(0, tab, &ids, &got_w, &got_s, plan);
            if (plan.n_miss > 0) {
                try pool.gather(tab, plan.missIds(), plan.missW(), plan.missSAlways());
            }
            ec.finish(0, tab, &got_w, &got_s, plan);
            try std.testing.expectEqualSlices(u8, &want_w, &got_w);
            try std.testing.expectEqualSlices(u8, &want_s, &got_s);
        }
        const st = ec.stats();
        try std.testing.expect(st.cache_hits > 0);
        try std.testing.expect(st.dedup_hits > 0);
        try std.testing.expect(st.disk_rows < st.lookups);
    }
}

test "rank-sliced 4K-aligned engram table (row_base > 0) is bit-identical to full table across ScalePin, Pool, and AIO" {
    const engram_aio = @import("engram_aio.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const n_rows: usize = 3000;
    const row_base: usize = 1500;
    const r1_rows: usize = n_rows - row_base;
    const row_w: usize = 256;
    const row_s: usize = 2;

    const full_w = try a.alloc(u8, n_rows * row_w);
    defer a.free(full_w);
    const full_s = try a.alloc(u8, n_rows * row_s);
    defer a.free(full_s);
    for (full_w, 0..) |*b, i| b.* = @intCast((i * 73 + 19) & 0xff);
    for (full_s, 0..) |*b, i| b.* = @intCast((i * 41 + 7) & 0xff);

    // Write only rank 1's [1500, 3000) slice starting at file offset 0 (4K-aligned).
    try tmp.dir.writeFile(io, .{ .sub_path = "layer1_r1_u8.bin", .data = full_w[row_base * row_w ..] });
    try tmp.dir.writeFile(io, .{ .sub_path = "layer1_r1_scale.bin", .data = full_s[row_base * row_s ..] });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    const pw = try std.fs.path.join(a, &.{ dir, "layer1_r1_u8.bin" });
    defer a.free(pw);
    const ps = try std.fs.path.join(a, &.{ dir, "layer1_r1_scale.bin" });
    defer a.free(ps);

    var json_buf: [768]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{{\"format\":\"int8row\",\"layers\":{{\"1\":{{\"path_w\":\"{s}\",\"base_w\":0,\"row_w\":{d},\"path_s\":\"{s}\",\"base_s\":0,\"row_s\":{d},\"rows\":{d},\"row_base\":{d}}}}}}}", .{ pw, row_w, ps, row_s, n_rows, row_base });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    const tab = tables.layers.get(1).?;
    try std.testing.expectEqual(@as(u64, row_base), tab.row_base);
    try std.testing.expect(!tab.hasRow(row_base - 1));
    try std.testing.expect(tab.hasRow(row_base));
    try std.testing.expect(tab.hasRow(n_rows - 1));
    try std.testing.expect(!tab.hasRow(n_rows));

    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const ids = [_]i64{ 1500, 1515, 1516, 2048, 2999 };
    var got_w: [ids.len * row_w]u8 = @splat(0);
    var got_s: [ids.len * row_s]u8 = @splat(0);
    try pool.gatherDirect(tab, &ids, &got_w, &got_s);
    for (ids, 0..) |id, k| {
        const u: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, full_w[u * row_w ..][0..row_w], got_w[k * row_w ..][0..row_w]);
        try std.testing.expectEqualSlices(u8, full_s[u * row_s ..][0..row_s], got_s[k * row_s ..][0..row_s]);
    }
    // Out-of-range (< row_base) must be refused cleanly by Pool and EngramCache.prepare.
    try std.testing.expectError(error.ReadFailed, pool.gatherDirect(tab, &.{1499}, got_w[0..row_w], got_s[0..row_s]));
    var h_slice: engram.Hasher = .{
        .layers = 1,
        .ngram = 2,
        .heads = 2,
        .mult = @splat(@splat(1)),
        .map = &.{0},
        .pad = 0,
    };
    h_slice.primes[0][0] = 1500;
    h_slice.primes[0][1] = 1500;
    h_slice.offsets[0][0] = 0;
    h_slice.offsets[0][1] = 1500;
    const ec = try EngramCache.init(a, io, &.{1}, &tables, &h_slice, 1, 2, 16, 16, .{ .row_cache_bytes = 0, .pin_scales = true });
    defer ec.deinit();
    try std.testing.expectError(error.RowOutOfRange, ec.prepare(0, tab, &.{1499}, got_w[0..row_w], got_s[0..row_s], &ec.decode_plans[0]));
    try std.testing.expectError(error.RowOutOfRange, ec.prepare(0, tab, &.{n_rows}, got_w[0..row_w], got_s[0..row_s], &ec.decode_plans[0]));

    // ScalePin on [1500, 3000) matches exact slice bytes.
    var pin = try ScalePin.load(a, tab, row_base, n_rows);
    defer pin.deinit(a);
    try std.testing.expectEqual(r1_rows * row_s, pin.data.len);
    try std.testing.expectEqualSlices(u8, full_s[row_base * row_s ..], pin.data);

    // AIO path (skip cleanly if kernel AIO unavailable in container/test env).
    if (engram_aio.Aio.init(a, io, 64)) |aio| {
        defer aio.deinit();
        @memset(&got_w, 0);
        @memset(&got_s, 0);
        const bid = try aio.start(tab, &ids, &got_w, &got_s);
        try aio.wait(bid);
        for (ids, 0..) |id, k| {
            const u: usize = @intCast(id);
            try std.testing.expectEqualSlices(u8, full_w[u * row_w ..][0..row_w], got_w[k * row_w ..][0..row_w]);
            try std.testing.expectEqualSlices(u8, full_s[u * row_s ..][0..row_s], got_s[k * row_s ..][0..row_s]);
        }
        try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{1499}, got_w[0..row_w], got_s[0..row_s]));
    } else |_| {}
}

test "OPT-6 multi-span 4K-aligned interleaved engram table matches full table across ScalePin, Pool, Cache, and AIO" {
    const engram_aio = @import("engram_aio.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // 24 columns of 100 rows each = 2400 total rows; rank 1 interleaved spans: [400..800), [1200..1600), [2000..2400)
    const n_rows: usize = 2400;
    const row_w: usize = 256;
    const row_s: usize = 2;
    const full_w = try a.alloc(u8, n_rows * row_w);
    defer a.free(full_w);
    const full_s = try a.alloc(u8, n_rows * row_s);
    defer a.free(full_s);
    for (full_w, 0..) |*b, i| b.* = @intCast((i * 59 + 11) & 0xff);
    for (full_s, 0..) |*b, i| b.* = @intCast((i * 31 + 3) & 0xff);

    const spans_def = [_][2]usize{ .{ 400, 800 }, .{ 1200, 1600 }, .{ 2000, 2400 } };
    var packed_w: std.ArrayList(u8) = .empty;
    defer packed_w.deinit(a);
    var packed_s: std.ArrayList(u8) = .empty;
    defer packed_s.deinit(a);
    var base_w: [3]usize = undefined;
    var base_s: [3]usize = undefined;
    for (spans_def, 0..) |sp, idx| {
        while (packed_w.items.len % 4096 != 0) try packed_w.append(a, 0);
        while (packed_s.items.len % 4096 != 0) try packed_s.append(a, 0);
        base_w[idx] = packed_w.items.len;
        base_s[idx] = packed_s.items.len;
        try packed_w.appendSlice(a, full_w[sp[0] * row_w .. sp[1] * row_w]);
        try packed_s.appendSlice(a, full_s[sp[0] * row_s .. sp[1] * row_s]);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_r1_il_u8.bin", .data = packed_w.items });
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_r1_il_scale.bin", .data = packed_s.items });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    const pw = try std.fs.path.join(a, &.{ dir, "l1_r1_il_u8.bin" });
    defer a.free(pw);
    const ps = try std.fs.path.join(a, &.{ dir, "l1_r1_il_scale.bin" });
    defer a.free(ps);

    var json_buf: [1536]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf,
        \\{{"format":"int8row","layers":{{"1":{{"path_w":"{s}","base_w":0,"row_w":{d},"path_s":"{s}","base_s":0,"row_s":{d},"rows":{d},"spans":[{{"row_lo":400,"row_hi":800,"base_w":{d},"base_s":{d}}},{{"row_lo":1200,"row_hi":1600,"base_w":{d},"base_s":{d}}},{{"row_lo":2000,"row_hi":2400,"base_w":{d},"base_s":{d}}}]}}}}}}
    , .{ pw, row_w, ps, row_s, n_rows, base_w[0], base_s[0], base_w[1], base_s[1], base_w[2], base_s[2] });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    const tab = tables.layers.get(1).?;
    try std.testing.expectEqual(@as(u8, 3), tab.n_spans);
    try std.testing.expect(!tab.hasRow(399));
    try std.testing.expect(tab.hasRow(400));
    try std.testing.expect(!tab.hasRow(800));
    try std.testing.expect(tab.hasRow(1200));
    try std.testing.expect(!tab.hasRow(1600));
    try std.testing.expect(tab.hasRow(2399));
    try std.testing.expect(!tab.hasRow(2400));

    var h: engram.Hasher = .{ .layers = 1, .ngram = 4, .heads = 8, .mult = @splat(@splat(1)), .map = &.{0}, .pad = 0 };
    for (0..24) |c_i| {
        h.primes[0][c_i] = 100;
        h.offsets[0][c_i] = @intCast(c_i * 100);
    }
    const r1_cols = [_]u8{ 12, 13, 14, 15, 4, 5, 6, 7, 20, 21, 22, 23 };
    const ec = try EngramCache.initCols(a, io, &.{1}, &tables, &h, &r1_cols, 32, 32, .{ .row_cache_bytes = 32 * 1024, .pin_scales = true });
    defer ec.deinit();
    try std.testing.expectEqual(@as(usize, 1200 * row_s), ec.totalPinBytes());

    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const ids = [_]i64{ 400, 799, 1200, 1599, 2000, 2399, 400, 2000 };
    var got_w: [ids.len * row_w]u8 = @splat(0);
    var got_s: [ids.len * row_s]u8 = @splat(0);
    const plan = &ec.decode_plans[0];
    try ec.prepare(0, tab, &ids, &got_w, &got_s, plan);
    try std.testing.expect(!plan.need_scales);
    if (plan.n_miss > 0) try pool.gatherDirect(tab, plan.missIds(), plan.missW(), plan.missSAlways());
    ec.finish(0, tab, &got_w, &got_s, plan);
    for (ids, 0..) |id, k| {
        const u: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, full_w[u * row_w ..][0..row_w], got_w[k * row_w ..][0..row_w]);
        try std.testing.expectEqualSlices(u8, full_s[u * row_s ..][0..row_s], got_s[k * row_s ..][0..row_s]);
    }
    // Gap rows between spans are rejected cleanly.
    try std.testing.expectError(error.RowOutOfRange, ec.prepare(0, tab, &.{850}, got_w[0..row_w], got_s[0..row_s], plan));

    if (engram_aio.Aio.init(a, io, 64)) |aio| {
        defer aio.deinit();
        @memset(&got_w, 0);
        @memset(&got_s, 0);
        const bid = try aio.start(tab, &ids, &got_w, &got_s);
        try aio.wait(bid);
        for (ids, 0..) |id, k| {
            const u: usize = @intCast(id);
            try std.testing.expectEqualSlices(u8, full_w[u * row_w ..][0..row_w], got_w[k * row_w ..][0..row_w]);
            try std.testing.expectEqualSlices(u8, full_s[u * row_s ..][0..row_s], got_s[k * row_s ..][0..row_s]);
        }
        try std.testing.expectError(error.RowOutOfRange, aio.start(tab, &.{850}, got_w[0..row_w], got_s[0..row_s]));
    } else |_| {}
}

test "EngramCache asymmetric l1_cache_pct split and mlock stay bit-identical" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const n_rows: usize = 600;
    const row_w: usize = 256;
    const row_s: usize = 2;
    const w0 = try a.alloc(u8, n_rows * row_w);
    defer a.free(w0);
    const s0 = try a.alloc(u8, n_rows * row_s);
    defer a.free(s0);
    const w1 = try a.alloc(u8, n_rows * row_w);
    defer a.free(w1);
    const s1 = try a.alloc(u8, n_rows * row_s);
    defer a.free(s1);
    for (w0, 0..) |*b, i| b.* = @intCast((i * 17 + 3) & 0xff);
    for (s0, 0..) |*b, i| b.* = @intCast((i * 11 + 5) & 0xff);
    for (w1, 0..) |*b, i| b.* = @intCast((i * 23 + 7) & 0xff);
    for (s1, 0..) |*b, i| b.* = @intCast((i * 13 + 9) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_w.bin", .data = w0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_s.bin", .data = s0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "l14_w.bin", .data = w1 });
    try tmp.dir.writeFile(io, .{ .sub_path = "l14_s.bin", .data = s1 });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var json_buf: [1024]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf,
        \\{{"format":"int8row","layers":{{"1":{{"path_w":"l1_w.bin","base_w":0,"row_w":{d},"path_s":"l1_s.bin","base_s":0,"row_s":{d},"rows":{d}}},"14":{{"path_w":"l14_w.bin","base_w":0,"row_w":{d},"path_s":"l14_s.bin","base_s":0,"row_s":{d},"rows":{d}}}}}}}
    , .{ row_w, row_s, n_rows, row_w, row_s, n_rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    var h: engram.Hasher = .{ .layers = 2, .ngram = 2, .heads = 2, .mult = @splat(@splat(1)), .map = &.{0}, .pad = 0 };
    for (0..2) |el| {
        h.primes[el][0] = 300;
        h.offsets[el][0] = 0;
        h.primes[el][1] = 300;
        h.offsets[el][1] = 300;
    }
    const ec = try EngramCache.init(a, io, &.{ 1, 14 }, &tables, &h, 0, 2, 32, 32, .{
        .row_cache_bytes = 200 * 1024,
        .pin_scales = true,
        .mlock = true,
        .l1_cache_pct = 80,
    });
    defer ec.deinit();
    const b0 = ec.layerCacheBytes(0);
    const b1 = ec.layerCacheBytes(1);
    try std.testing.expect(b0 > b1 * 3); // ~80% vs ~20%
    try std.testing.expect(b1 > 0);
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const ids = [_]i64{ 0, 15, 299, 300, 599, 15 };
    var gw: [ids.len * row_w]u8 = @splat(0);
    var gs: [ids.len * row_s]u8 = @splat(0);
    for ([_]u32{ 1, 14 }, 0..) |li, j| {
        const tab = tables.layers.get(li).?;
        const exp_w = if (j == 0) w0 else w1;
        const exp_s = if (j == 0) s0 else s1;
        for (0..2) |_| {
            @memset(&gw, 0);
            @memset(&gs, 0);
            const plan = &ec.decode_plans[j];
            try ec.prepare(j, tab, &ids, &gw, &gs, plan);
            if (plan.n_miss > 0) try pool.gatherOpt(tab, plan.missIds(), plan.missW(), plan.missS());
            ec.finish(j, tab, &gw, &gs, plan);
            for (ids, 0..) |id, k| {
                const u: usize = @intCast(id);
                try std.testing.expectEqualSlices(u8, exp_w[u * row_w ..][0..row_w], gw[k * row_w ..][0..row_w]);
                try std.testing.expectEqualSlices(u8, exp_s[u * row_s ..][0..row_s], gs[k * row_s ..][0..row_s]);
            }
        }
    }
}

test "EngramCache finish with row_cache_bytes == 0 and n_miss > 4 does not OOB prefetch" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const n_rows: usize = 64;
    const row_w: usize = 128;
    const row_s: usize = 2;
    const w0 = try a.alloc(u8, n_rows * row_w);
    defer a.free(w0);
    const s0 = try a.alloc(u8, n_rows * row_s);
    defer a.free(s0);
    for (w0, 0..) |*b, i| b.* = @intCast((i * 19 + 1) & 0xff);
    for (s0, 0..) |*b, i| b.* = @intCast((i * 7 + 3) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_w.bin", .data = w0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_s.bin", .data = s0 });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var json_buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf,
        \\{{"format":"int8row","layers":{{"1":{{"path_w":"l1_w.bin","base_w":0,"row_w":{d},"path_s":"l1_s.bin","base_s":0,"row_s":{d},"rows":{d}}}}}}}
    , .{ row_w, row_s, n_rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    var h: engram.Hasher = .{ .layers = 1, .ngram = 2, .heads = 1, .mult = @splat(@splat(1)), .map = &.{0}, .pad = 0 };
    h.primes[0][0] = 64;
    h.offsets[0][0] = 0;

    const ec = try EngramCache.init(a, io, &.{1}, &tables, &h, 0, 2, 16, 16, .{
        .row_cache_bytes = 0,
        .pin_scales = false,
        .mlock = false,
    });
    defer ec.deinit();
    try std.testing.expectEqual(@as(usize, 0), ec.caches[0].sets);

    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const ids = [_]i64{ 0, 5, 11, 22, 33, 44, 55, 5 }; // 7 distinct misses (> 4) + 1 dup
    var gw: [ids.len * row_w]u8 = @splat(0);
    var gs: [ids.len * row_s]u8 = @splat(0);
    const tab = tables.layers.get(1).?;
    const plan = &ec.decode_plans[0];
    try ec.prepare(0, tab, &ids, &gw, &gs, plan);
    try std.testing.expectEqual(@as(usize, 7), plan.n_miss);
    try pool.gatherOpt(tab, plan.missIds(), plan.missW(), plan.missS());
    ec.finish(0, tab, &gw, &gs, plan);
    for (ids, 0..) |id, k| {
        const u: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, w0[u * row_w ..][0..row_w], gw[k * row_w ..][0..row_w]);
        try std.testing.expectEqualSlices(u8, s0[u * row_s ..][0..row_s], gs[k * row_s ..][0..row_s]);
    }
}

test "EngramCache finishWithPopulate(false) serves exact bytes without evicting hot decode rows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const n_rows: usize = 64;
    const row_w: usize = 128;
    const row_s: usize = 2;
    const w0 = try a.alloc(u8, n_rows * row_w);
    defer a.free(w0);
    const s0 = try a.alloc(u8, n_rows * row_s);
    defer a.free(s0);
    for (w0, 0..) |*b, i| b.* = @intCast((i * 29 + 5) & 0xff);
    for (s0, 0..) |*b, i| b.* = @intCast((i * 11 + 3) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_w.bin", .data = w0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "l1_s.bin", .data = s0 });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var json_buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf,
        \\{{"format":"int8row","layers":{{"1":{{"path_w":"l1_w.bin","base_w":0,"row_w":{d},"path_s":"l1_s.bin","base_s":0,"row_s":{d},"rows":{d}}}}}}}
    , .{ row_w, row_s, n_rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    var h: engram.Hasher = .{ .layers = 1, .ngram = 2, .heads = 1, .mult = @splat(@splat(1)), .map = &.{0}, .pad = 0 };
    h.primes[0][0] = 64;
    h.offsets[0][0] = 0;

    // Tiny 2-set (4-slot) cache: scanning 16 rows with populate=true would evict hot rows 0..3.
    const ec = try EngramCache.init(a, io, &.{1}, &tables, &h, 0, 2, 16, 32, .{
        .row_cache_bytes = 2 * (2 * (@sizeOf(u64) + row_w + row_s) + 1),
        .pin_scales = false,
        .mlock = false,
    });
    defer ec.deinit();
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);
    const tab = tables.layers.get(1).?;

    // Warm hot decode rows [0, 1].
    const hot = [_]i64{ 0, 1 };
    var hw: [hot.len * row_w]u8 = @splat(0);
    var hs: [hot.len * row_s]u8 = @splat(0);
    try ec.prepare(0, tab, &hot, &hw, &hs, &ec.decode_plans[0]);
    try pool.gatherOpt(tab, ec.decode_plans[0].missIds(), ec.decode_plans[0].missW(), ec.decode_plans[0].missS());
    ec.finish(0, tab, &hw, &hs, &ec.decode_plans[0]);

    // Streaming prefill scan of 18 rows (including hot row 0 + dup 12) with populate_cache=false.
    var scan: [18]i64 = undefined;
    scan[0] = 0;
    for (1..17) |i| scan[i] = @intCast(10 + i);
    scan[17] = 12; // duplicate miss
    var sw: [scan.len * row_w]u8 = @splat(0);
    var ss: [scan.len * row_s]u8 = @splat(0);
    const pp = &ec.prefill_plan;
    try ec.prepare(0, tab, &scan, &sw, &ss, pp);
    try std.testing.expectEqual(@as(usize, 16), pp.n_miss);
    try pool.gatherOpt(tab, pp.missIds(), pp.missW(), pp.missS());
    ec.finishWithPopulate(0, tab, &sw, &ss, pp, false);
    for (scan, 0..) |id, k| {
        const u: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, w0[u * row_w ..][0..row_w], sw[k * row_w ..][0..row_w]);
        try std.testing.expectEqualSlices(u8, s0[u * row_s ..][0..row_s], ss[k * row_s ..][0..row_s]);
    }

    // Both hot decode rows [0, 1] must still be 100% cache hits (0 misses).
    @memset(&hw, 0);
    @memset(&hs, 0);
    try ec.prepare(0, tab, &hot, &hw, &hs, &ec.decode_plans[0]);
    try std.testing.expectEqual(@as(usize, 0), ec.decode_plans[0].n_miss);
    for (hot, 0..) |id, k| {
        const u: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, w0[u * row_w ..][0..row_w], hw[k * row_w ..][0..row_w]);
        try std.testing.expectEqualSlices(u8, s0[u * row_s ..][0..row_s], hs[k * row_s ..][0..row_s]);
    }
}
