//! Rank 0's picture encodes on a thread of their own (HIP); rows cache, gate and budget each off unless set (Options).
const std = @import("std");
const lanes = @import("lanes");
const RowsCache = @import("rows_cache.zig").RowsCache;
const Gate = @import("encoder_gate.zig").Gate;
const Pass = @import("encoder_gate.zig").Pass;
const Allocator = std.mem.Allocator;
const Image = lanes.stream.Image;
const Wake = lanes.stream.Wake;
const Digest = lanes.image_key.Digest;

/// The tower the thread drives: `bind` once on that thread, `rows` appends a picture's span rows, returns its tokens.
pub const Tower = struct {
    ctx: *anyopaque,
    bind: *const fn (ctx: *anyopaque) anyerror!void,
    // `pace` after each block: the tower's stream synchronized then the gate's yield while the gate pauses it
    rows: *const fn (ctx: *anyopaque, payload: []const u8, gpa: Allocator, out: *std.ArrayList(u8), pace: Pace) anyerror!usize,
    row_bytes: usize, // a span row's bytes: a job reserves its pictures' rows exactly before their encode
    // a picture's payload from its source (Image.source), in `gpa`; null: payloads only
    prepare: ?*const fn (ctx: *anyopaque, gpa: Allocator, source: []const u8) anyerror![]align(16) u8 = null,
};

/// The gate as the tower sees it between two blocks.
pub const Pace = struct {
    gate: *Gate,

    /// Whether the block just launched must end (stream synchronized) and `yield` be asked: the gate is not free.
    pub fn pausing(p: Pace) bool {
        return p.gate.pausing();
    }

    pub fn yield(p: Pace) void {
        p.gate.yield();
    }
};

const Pic = struct {
    data: []align(16) u8 = &.{}, // the payload to encode, or with `lazy` its source (empty: rows there, skipped, ready)
    rows: []u8 = &.{}, // this picture's encoded rows (exact tokens * row_bytes), freed on releaseBefore or job free
    lazy: bool = false,
    digest: ?Digest = null,
    at: u32 = 0, // its prompt position (Image.at)
    want: u32 = 0, // its span as the request says (Image.tokens): a cached copy's key with the digest
    tokens: usize = 0, // its span as its encode returned it
    skipped: bool = false, // a resume covers its span: encoded only when a prompt pass asks for it (take)
    ready: bool = false, // its rows are in `p.rows` (or pre-provided/skipped) and safe to read under `e.mutex`
    released: bool = false, // its rows were freed once the prompt pass advanced past its span
};

const Job = struct {
    key: usize, // the request's images.ptr
    pics: []Pic,
    live_rows: usize = 0, // span rows currently held in `pics[*].rows`
    live_bytes: usize = 0, // exact heap bytes currently held in `pics[*].rows`
    reserved: usize = 0, // planned window bytes reserved for this job while active/queued
    need: usize = 0, // total span rows of non-skipped pictures (logged / diagnostic)
    charge: usize = 0, // bytes counted in Encoder.charged (max(reserved, live_bytes))
    state: enum { queued, running, paused_window, done } = .queued,
    urgent: bool = false, // a prompt pass waits for it: the thread takes it first
    urgent_pic: ?usize = null, // specific picture index forced past window cap (takeStreaming / encodeNow)
    first_woken: bool = false, // early streaming wake already delivered when the first picture finished
    err: ?anyerror = null,
    gone: bool = false, // forgotten while it ran: the thread frees it
    wake: Wake,
    since: i96 = 0, // submitted (its log line's ms)
    counts: struct { encoded: u32 = 0, cached: u32 = 0, skipped: u32 = 0 } = .{},
    waited: bool = false, // its wait for the budget logged
};

/// Settings the engine reads at start (native.zig); the defaults are the encoder without them.
pub const Options = struct {
    rows_cache_bytes: usize = 0, // TF_DS_IMAGE_ROWS_CACHE_MIB: encoded rows kept by picture digest (0: none)
    rows_budget_bytes: usize = 0, // TF_DS_IMAGE_ROWS_BUDGET_MIB: rows the jobs hold together, allocation to free (0: none)
    stream_images: bool = false, // wake an idle host on pic 0 completion to overlap transfer with pics 1..N-1
};

pub const Encoder = struct {
    gpa: Allocator,
    io: std.Io,
    tower: Tower,
    cap: usize, // a request's image rows at most (Model.image_rows): more fail at once, nothing encoded
    options: Options = .{},
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: std.Io.Condition = .init, // a job finished (a prompt pass waits in take)
    pic_done: std.Io.Condition = .init, // any individual picture finished (streaming prompt pass waits in takeStreaming)
    jobs: std.ArrayList(*Job) = .empty,
    closing: bool = false,
    thread: ?std.Thread = null,
    gate: Gate,
    cache: RowsCache = .{ .cap = 0 }, // its cap from options at start
    charged: usize = 0, // the jobs' charges together
    woken_hook: ?Wake = null, // tests: an urgent waiter, woken, runs it before it returns (no lock held)

    pub fn init(gpa: Allocator, io: std.Io, tower: Tower, cap: usize) Encoder {
        return .{ .gpa = gpa, .io = io, .tower = tower, .cap = cap, .gate = .{ .io = io } };
    }

    pub fn start(e: *Encoder) !void {
        e.cache.cap = e.options.rows_cache_bytes;
        e.thread = try std.Thread.spawn(.{}, run, .{e});
    }

    /// Ends the thread once its current picture is done (the gate free for good), then frees every job.
    pub fn stop(e: *Encoder) void {
        e.lock();
        e.closing = true;
        e.gate.close();
        e.cond.broadcast(e.io);
        e.done.broadcast(e.io);
        e.pic_done.broadcast(e.io);
        e.unlock();
        if (e.thread) |t| t.join();
        e.thread = null;
        for (e.jobs.items) |j| e.free(j);
        e.jobs.deinit(e.gpa);
        e.cache.deinit(e.gpa);
    }

    /// The lane host's view (lanes.stream.Encode).
    pub fn hook(e: *Encoder) lanes.stream.Encode {
        return .{ .ctx = e, .start = startFn, .ready = readyFn, .ready_first = readyFirstFn, .forget = forgetFn, .hold = holdFn, .slice = sliceFn, .release = releaseFn };
    }

    fn of(ctx: *anyopaque) *Encoder {
        return @ptrCast(@alignCast(ctx));
    }

    fn startFn(ctx: *anyopaque, images: []const Image, from: u32, wake: Wake) void {
        of(ctx).submit(images, from, wake) catch |err| std.log.err("encoder: a request's pictures not queued ({s})", .{@errorName(err)});
    }

    fn readyFn(ctx: *anyopaque, images: []const Image) bool {
        return of(ctx).ready(images);
    }

    fn readyFirstFn(ctx: *anyopaque, images: []const Image) bool {
        return of(ctx).readyFirst(images);
    }

    fn forgetFn(ctx: *anyopaque, images: []const Image) void {
        of(ctx).forget(images);
    }

    fn holdFn(ctx: *anyopaque) void {
        of(ctx).gate.hold();
    }

    fn sliceFn(ctx: *anyopaque, budget_ns: u64) void {
        of(ctx).gate.slice(budget_ns);
    }

    fn releaseFn(ctx: *anyopaque) void {
        of(ctx).gate.release();
    }

    pub fn lock(e: *Encoder) void {
        e.mutex.lockUncancelable(e.io);
    }

    pub fn unlock(e: *Encoder) void {
        e.mutex.unlock(e.io);
    }

    fn now(e: *const Encoder) i96 {
        return std.Io.Clock.awake.now(e.io).toNanoseconds();
    }

    /// Queues a request's pictures past `from` (a resume covers the rest), payloads or sources copied; cached rows now.
    /// Fails with `TooManyImageRows` only if a single picture exceeds `e.cap` (multi-picture prompts stream in windows).
    pub fn submit(e: *Encoder, images: []const Image, from: u32, wake: Wake) !void {
        const j = try e.gpa.create(Job);
        j.* = .{ .key = @intFromPtr(images.ptr), .pics = &.{}, .wake = wake, .since = e.now() };
        errdefer e.free(j);
        j.pics = try e.gpa.alloc(Pic, images.len);
        @memset(j.pics, .{});
        var single_over = false;
        for (images) |img| if (e.cap > 0 and img.tokens > e.cap) {
            single_over = true;
            break;
        };
        if (single_over) {
            j.state = .done;
            j.err = error.TooManyImageRows;
        } else for (images, j.pics) |img, *p| {
            const skipped = !img.rows and @as(usize, img.at) + img.tokens <= from;
            p.* = .{ .digest = img.digest, .at = img.at, .want = img.tokens, .skipped = skipped, .ready = img.rows or skipped };
            if (img.rows) continue;
            if (p.skipped) {
                j.counts.skipped += 1;
                continue;
            }
            try e.copyIn(p, img);
            j.need += img.tokens;
        }
        e.lock();
        defer e.unlock();
        try e.jobs.append(e.gpa, j);
        if (j.err != null) return;
        if (j.need > 0 and e.mayCopyNow(j)) e.copyCached(j) catch {}; // (else the thread copies them at its start)
        if (j.need == 0 or (j.reserved > 0 and !e.left(j))) { // nothing to encode now
            j.state = .done;
            j.reserved = j.live_bytes;
            e.recharge(j);
            e.logJob(j);
            return;
        }
        if (e.windowFullLocked(j)) {
            j.state = .paused_window;
            j.reserved = j.live_bytes;
            e.recharge(j);
            return;
        }
        e.cond.signal(e.io);
    }

    fn copyIn(e: *Encoder, p: *Pic, img: Image) !void {
        const lazy = img.bytes.len == 0 and img.source.len > 0;
        const src = if (lazy) img.source else img.bytes;
        p.data = try e.gpa.alignedAlloc(u8, .@"16", src.len);
        @memcpy(p.data, src);
        p.lazy = lazy;
    }

    /// Whether a job has a picture still to encode (the lock held).
    fn left(_: *const Encoder, j: *const Job) bool {
        for (j.pics) |p| if (p.data.len > 0) return true;
        return false;
    }

    /// True if `j` holds live rows and its next unencoded picture would exceed the `e.cap` window cap
    /// (unless that specific picture is the urgent target `j.urgent_pic`).
    fn windowFullLocked(e: *const Encoder, j: *const Job) bool {
        if (e.cap == 0 or j.live_rows == 0) return false;
        for (j.pics, 0..) |p, idx| if (p.data.len > 0) {
            if (j.urgent_pic != null and j.urgent_pic.? == idx) return false;
            return j.live_rows + p.want > e.cap;
        };
        return false;
    }

    /// Bytes `j` needs for its current window (live rows + unencoded pictures fitting `e.cap`, the lock held).
    fn windowReserveBytes(e: *const Encoder, j: *const Job) usize {
        var rows = j.live_rows;
        var bytes = j.live_bytes;
        for (j.pics, 0..) |p, idx| if (p.data.len > 0) {
            const force = j.urgent_pic != null and j.urgent_pic.? == idx;
            if (!force and e.cap > 0 and rows > 0 and rows + p.want > e.cap) break;
            rows += p.want;
            bytes += @as(usize, p.want) * e.tower.row_bytes;
        };
        return bytes;
    }

    /// At submit: a picture of `j` is cached and the budget lets `j` reserve before the jobs waiting for it (the lock).
    fn mayCopyNow(e: *Encoder, j: *Job) bool {
        if (e.cache.cap == 0) return false;
        const hit = for (j.pics) |p| {
            if (p.data.len > 0 and p.digest != null and e.cache.has(&p.digest.?, p.want)) break true;
        } else false;
        if (!hit or e.options.rows_budget_bytes == 0) return hit;
        for (e.jobs.items) |x| if (x != j and x.state == .queued and !x.urgent and !e.fits(x)) return false;
        return e.fits(j);
    }

    /// The job's window reserve, counted in the budget's charges (the lock held).
    fn reserve(e: *Encoder, j: *Job) void {
        j.reserved = @max(j.reserved, e.windowReserveBytes(j));
        e.recharge(j);
    }

    fn recharge(e: *Encoder, j: *Job) void {
        const want = @max(j.reserved, j.live_bytes);
        e.charged = e.charged - j.charge + want;
        j.charge = want;
    }

    /// Reserves the job's window and copies those of its current-window pictures the rows cache holds (the lock held).
    fn copyCached(e: *Encoder, j: *Job) !void {
        e.reserve(j);
        if (e.cache.cap == 0) return;
        var win_rows = j.live_rows;
        for (j.pics, 0..) |*p, idx| if (p.data.len > 0) {
            const force = j.urgent_pic != null and j.urgent_pic.? == idx;
            if (!force and e.cap > 0 and win_rows > 0 and win_rows + p.want > e.cap) break;
            win_rows += p.want;
            if (p.digest) |*d| {
                const owned = (try e.cache.copyAlloc(e.gpa, d, p.want)) orelse continue;
                p.rows = owned;
                p.tokens = p.want;
                p.ready = true;
                e.gpa.free(p.data);
                p.data = &.{};
                j.live_rows += p.want;
                j.live_bytes += owned.len;
                j.counts.cached += 1;
            }
        };
        e.recharge(j);
    }

    /// Whether job `j` may reserve now: no budget, reserved already, no other job holds rows, or room (the lock).
    fn fits(e: *const Encoder, j: *const Job) bool {
        const budget = e.options.rows_budget_bytes;
        const more = e.windowReserveBytes(j) -| j.charge;
        return budget == 0 or more == 0 or e.charged == j.charge or e.charged + more <= budget;
    }

    /// Whether a request's rows (or first full window) are ready, or its encode failed, or it never queued.
    pub fn ready(e: *Encoder, images: []const Image) bool {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return true;
        return j.state == .done or j.state == .paused_window;
    }

    /// True if the job's first non-skipped picture is ready (the lock held).
    fn firstNonSkippedReadyLocked(_: *const Encoder, j: *const Job) bool {
        for (j.pics) |p| {
            if (p.skipped) continue;
            return p.ready;
        }
        return false;
    }

    /// Whether a job is done/paused_window/failed/absent, or (with `stream_images`) at least its first non-skipped
    /// picture is ready so an idle host can start streaming/uploading completed pictures while remaining ones encode.
    pub fn readyFirst(e: *Encoder, images: []const Image) bool {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return true;
        if (j.state == .done or j.state == .paused_window or j.err != null) return true;
        if (!e.options.stream_images) return false;
        return e.firstNonSkippedReadyLocked(j);
    }

    /// Releases encoded host rows for pictures whose prompt spans end at or before `pos`, freeing budget/window room
    /// and waking the encoder thread to encode subsequent windows of a multi-window prompt.
    pub fn releaseBefore(e: *Encoder, images: []const Image, pos: usize) void {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return;
        var freed = false;
        for (j.pics) |*p| {
            if (@as(usize, p.at) + p.want > pos) continue;
            if (p.rows.len == 0) continue;
            j.live_bytes -= p.rows.len;
            j.live_rows -= p.tokens;
            j.reserved -|= p.rows.len;
            e.gpa.free(p.rows);
            p.rows = &.{};
            p.released = true;
            freed = true;
        }
        if (!freed) return;
        e.recharge(j);
        if (j.state == .paused_window and !e.windowFullLocked(j)) j.state = .queued;
        e.cond.signal(e.io);
    }

    /// Appends image `k`'s rows to `out` and returns its span (a skipped one encoded now, the caller waiting).
    pub fn take(e: *Encoder, images: []const Image, k: usize, gpa: Allocator, out: *std.ArrayList(u8)) !usize {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return error.NotEncoded;
        if (j.state != .done and j.state != .paused_window) return error.NotEncoded;
        if (j.err) |err| return err;
        if (j.pics[k].skipped) try e.encodeNow(j, k, images[k]);
        const p = j.pics[k];
        if (!p.ready or p.released) return error.NotEncoded;
        try out.appendSlice(gpa, p.rows);
        return p.tokens;
    }

    /// Streaming version of `take`: waits only until picture `k` finishes encoding (or the job completes/fails),
    /// allowing rank 0 to transfer/upload picture `k` while pictures `k+1..N-1` are still encoding.
    pub fn takeStreaming(e: *Encoder, images: []const Image, k: usize, gpa: Allocator, out: *std.ArrayList(u8), cancel: ?lanes.stream.CancelCheck) !usize {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return error.NotEncoded;
        var rushed = false;
        defer if (rushed) {
            j.urgent = false;
            e.gate.clearRush(j);
        };
        while (j.state != .done and !j.pics[k].ready and !j.pics[k].skipped and j.err == null) {
            if (e.closing) return error.Closed;
            if (j.state == .paused_window) {
                if (e.windowFullLocked(j)) j.urgent_pic = k;
                j.state = .queued;
                e.cond.signal(e.io);
            }
            if (!j.urgent and (j.state == .queued or e.gate.isHeld())) {
                j.urgent = true;
                rushed = true;
                e.gate.rushFor(j);
                e.cond.signal(e.io);
            }
            if (cancel) |c| {
                e.unlock();
                const is_cancelled = c.check(c.ptr);
                e.lock();
                if (e.find(images) != j) {
                    rushed = false;
                    e.gate.clearRush(j);
                    return error.NotEncoded;
                }
                if (is_cancelled) return error.Cancelled;
                if (j.state == .done or j.pics[k].ready or j.pics[k].skipped or j.err != null) break;
            }
            e.pic_done.waitTimeout(e.io, &e.mutex, .{ .duration = .{ .raw = .fromMilliseconds(20), .clock = .awake } }) catch {};
            if (e.find(images) != j) {
                rushed = false;
                e.gate.clearRush(j);
                return error.NotEncoded;
            }
        }
        if (j.err) |err| return err;
        if (j.pics[k].skipped) try e.encodeNow(j, k, images[k]);
        const p = j.pics[k];
        if (!p.ready or p.released) return error.NotEncoded;
        try out.appendSlice(gpa, p.rows);
        return p.tokens;
    }

    /// Picture `k` of a job from the cache, else queued first and waited for, past gate and budget (lock held).
    fn encodeNow(e: *Encoder, j: *Job, k: usize, img: Image) !void {
        var rushed_running = false;
        defer if (rushed_running) {
            j.urgent = false;
            e.gate.clearRush(j);
        };
        while (j.state == .running) {
            if (e.closing) return error.Closed;
            // Wake the encoder thread if it is parked in `e.gate` (e.g. gate == .held during decode), avoiding deadlock.
            if (!j.urgent and e.gate.isHeld()) {
                j.urgent = true;
                rushed_running = true;
                e.gate.rushFor(j);
                e.cond.signal(e.io);
            }
            e.done.waitUncancelable(e.io, &e.mutex);
        }
        if (rushed_running) {
            j.urgent = false;
            e.gate.clearRush(j);
            rushed_running = false;
        }
        if (j.err) |err| return err;
        const p = &j.pics[k];
        if (!p.skipped) return;
        j.need += img.tokens;
        errdefer j.need -= img.tokens;
        if (e.cache.cap > 0) if (img.digest) |*d| if (try e.cache.copyAlloc(e.gpa, d, img.tokens)) |owned| {
            p.* = .{ .digest = d.*, .at = img.at, .want = img.tokens, .tokens = img.tokens, .rows = owned, .ready = true };
            j.live_rows += img.tokens;
            j.live_bytes += owned.len;
            j.reserved += owned.len;
            e.recharge(j);
            j.counts.skipped -= 1;
            j.counts.cached += 1;
            return;
        };
        try e.copyIn(p, img);
        p.skipped = false;
        p.ready = false;
        j.counts.skipped -= 1;
        j.state = .queued;
        j.urgent = true;
        j.urgent_pic = k;
        e.gate.rushFor(j);
        e.cond.signal(e.io);
        while (j.state != .done and j.state != .paused_window) {
            if (e.closing) return error.Closed;
            e.done.waitUncancelable(e.io, &e.mutex);
        }
        if (e.woken_hook) |h| {
            e.unlock(); // (only this thread changes a done/paused job)
            h.call(h.ctx);
            e.lock();
        }
        if (j.err) |err| return err;
    }

    /// Drops a request's job; one being encoded is freed by the thread when its picture is done.
    pub fn forget(e: *Encoder, images: []const Image) void {
        e.lock();
        defer e.unlock();
        const j = e.find(images) orelse return;
        if (j.urgent) {
            e.gate.clearRush(j);
            j.urgent = false;
            j.urgent_pic = null;
        }
        if (j.state == .running) {
            j.gone = true;
            return;
        }
        e.remove(j);
        e.free(j);
        e.cond.signal(e.io); // its charge is back: a job waiting for the budget may start
    }

    pub fn find(e: *Encoder, images: []const Image) ?*Job {
        if (images.len == 0) return null;
        for (e.jobs.items) |j| if (j.key == @intFromPtr(images.ptr) and !j.gone) return j;
        return null;
    }

    fn remove(e: *Encoder, j: *Job) void {
        const i = std.mem.indexOfScalar(*Job, e.jobs.items, j) orelse return;
        _ = e.jobs.orderedRemove(i);
    }

    fn freePayloads(e: *Encoder, j: *Job) void {
        for (j.pics) |*p| {
            e.gpa.free(p.data);
            p.data = &.{};
        }
    }

    /// Frees a job and its charge (a charged job: the lock held, or the thread joined).
    fn free(e: *Encoder, j: *Job) void {
        if (j.charge > 0) e.charged -= j.charge; // (submit's error path frees an unpublished job, unlocked)
        e.freePayloads(j);
        for (j.pics) |*p| {
            if (p.rows.len > 0) e.gpa.free(p.rows);
            p.rows = &.{};
        }
        e.gpa.free(j.pics);
        e.gpa.destroy(j);
    }

    fn logJob(e: *const Encoder, j: *const Job) void {
        if (e.cache.cap == 0) return;
        const c = j.counts;
        std.log.info("encoder: pictures={d} encoded={d} cached={d} skipped={d} ms={d}", .{ j.pics.len, c.encoded, c.cached, c.skipped, @divTrunc(e.now() - j.since, std.time.ns_per_ms) });
    }

    const EncodeOutcome = enum { done, give_way, window_full };

    fn run(e: *Encoder) void {
        const bound = e.tower.bind(e.tower.ctx);
        e.lock();
        defer e.unlock();
        while (!e.closing) {
            const j = e.next() orelse {
                e.cond.waitUncancelable(e.io, &e.mutex);
                continue;
            };
            j.state = .running;
            const copied = e.copyCached(j);
            var early_wake: ?Wake = null;
            var already_full = false;
            if (copied) |_| {
                already_full = e.windowFullLocked(j);
                if (!already_full and e.options.stream_images and !j.first_woken and !j.gone and j.pics.len > 1 and e.left(j) and e.firstNonSkippedReadyLocked(j)) {
                    j.first_woken = true;
                    early_wake = j.wake;
                }
            } else |_| {}
            if (copied) |_| {
                if (already_full and !j.gone and !e.closing) {
                    j.state = .paused_window;
                    j.reserved = j.live_bytes;
                    e.recharge(j);
                    if (j.urgent) e.gate.rushDone(j);
                    j.urgent = false;
                    j.urgent_pic = null;
                    e.done.broadcast(e.io);
                    e.pic_done.broadcast(e.io);
                    const wake = j.wake;
                    e.unlock();
                    wake.call(wake.ctx);
                    e.lock();
                    continue;
                }
            } else |_| {}
            e.unlock();
            if (early_wake) |w| w.call(w.ctx);
            var err: ?anyerror = null;
            var outcome: EncodeOutcome = .done;
            if (bound) |_| {
                if (copied) |_| {
                    outcome = e.encode(j) catch |x| blk: {
                        err = x;
                        break :blk .done;
                    };
                } else |x| err = x;
            } else |x| err = x;
            e.lock();
            if (outcome == .give_way) {
                if (!j.gone and !e.closing) { // back to the queue with its rows and charge, unwoken; the urgent job next
                    j.state = .queued;
                    continue;
                }
                err = error.EncodeCancelled;
            } else if (outcome == .window_full) {
                if (!j.gone and !e.closing) {
                    j.state = .paused_window;
                    j.reserved = j.live_bytes;
                    e.recharge(j);
                    if (j.urgent) e.gate.rushDone(j);
                    j.urgent = false;
                    j.urgent_pic = null;
                    e.done.broadcast(e.io);
                    e.pic_done.broadcast(e.io);
                    const wake = j.wake;
                    e.unlock();
                    wake.call(wake.ctx);
                    e.lock();
                    continue;
                }
                err = error.EncodeCancelled;
            }
            j.state = .done;
            j.err = err;
            j.reserved = j.live_bytes;
            e.recharge(j);
            if (j.urgent) e.gate.rushDone(j); // its picture ended (rows synchronized): held again before the waiter wakes
            j.urgent = false;
            j.urgent_pic = null;
            e.freePayloads(j);
            e.logJob(j);
            e.done.broadcast(e.io);
            e.pic_done.broadcast(e.io);
            if (j.gone) {
                e.remove(j);
                e.free(j);
                e.cond.signal(e.io);
                continue;
            }
            const wake = j.wake;
            e.unlock();
            wake.call(wake.ctx);
            e.lock();
        }
    }

    /// The queued job a prompt pass waits for, else the first queued if the budget lets it start (the lock held).
    fn next(e: *Encoder) ?*Job {
        var first: ?*Job = null;
        for (e.jobs.items) |x| if (x.state == .queued) {
            if (x.urgent) return x;
            if (first == null) first = x;
        };
        const j = first orelse return null;
        if (e.fits(j)) return j;
        if (!j.waited) std.log.info("encoder: a job of {d} MiB of rows waits for the budget ({d} of {d} MiB held)", .{ e.windowReserveBytes(j) >> 20, e.charged >> 20, e.options.rows_budget_bytes >> 20 });
        j.waited = true;
        return null;
    }

    /// 1-picture CPU lookahead slot: prepares the next lazy picture on a helper thread while GPU runs the current one.
    /// Snapshots `data` and `digest` by value before spawning so the main encoder thread may clear `p.data` on a
    /// duplicate-image cache hit without racing on the slice header (backing bytes are freed only after `take()`).
    const Prefetch = struct {
        thread: ?std.Thread = null,
        pic_idx: usize = 0,
        e: *Encoder = undefined,
        data: []const u8 = &.{},
        digest: ?[32]u8 = null,
        res: anyerror![]align(16) u8 = error.EncodeCancelled,
        has_res: bool = false,

        fn start(pf: *Prefetch, e: *Encoder, idx: usize, p: *const Pic) void {
            pf.e = e;
            pf.data = p.data;
            pf.digest = p.digest;
            pf.pic_idx = idx;
            pf.has_res = false;
            pf.thread = std.Thread.spawn(.{}, worker, .{pf}) catch null;
        }

        fn worker(pf: *Prefetch) void {
            pf.res = pf.e.preparedData(pf.data, pf.digest);
            pf.has_res = true;
        }

        fn take(pf: *Prefetch, idx: usize) ?(anyerror![]align(16) u8) {
            const t = pf.thread orelse return null;
            t.join();
            pf.thread = null;
            if (!pf.has_res) return null;
            pf.has_res = false;
            if (pf.pic_idx == idx) return pf.res;
            if (pf.res) |buf| pf.e.gpa.free(buf) else |_| {}
            return null;
        }

        fn deinit(pf: *Prefetch) void {
            if (pf.thread) |t| {
                t.join();
                pf.thread = null;
            }
            if (pf.has_res) {
                pf.has_res = false;
                if (pf.res) |buf| pf.e.gpa.free(buf) else |_| {}
            }
        }
    };

    /// Encodes the job's pictures left up to the `e.cap` window cap; `.give_way` when paced for an urgent job.
    fn encode(e: *Encoder, j: *Job) !EncodeOutcome {
        var pf: Prefetch = .{};
        defer pf.deinit();
        for (j.pics, 0..) |*p, idx| if (p.data.len > 0) {
            switch (e.ask(j, idx, p.want)) {
                .cancel => return error.EncodeCancelled,
                .give_way => return .give_way,
                .window_full => return .window_full,
                .go => {},
            }
            const next_lazy: ?usize = blk: {
                e.lock();
                const cur_rows = j.live_rows;
                e.unlock();
                for (j.pics[idx + 1 ..], idx + 1..) |*np, nidx| {
                    if (np.data.len > 0) {
                        if (e.cap > 0 and cur_rows + p.want + np.want > e.cap) break :blk null;
                        if (np.lazy) break :blk nidx;
                    }
                }
                break :blk null;
            };
            if (try e.picture(j, idx, p, &pf, next_lazy) == .give_way) return .give_way;
        };
        return .done;
    }

    /// Before job `j`'s next picture: it was forgotten or stopping, paced for an urgent job, or window-full.
    fn ask(e: *Encoder, j: *const Job, idx: usize, want: u32) enum { go, cancel, give_way, window_full } {
        e.lock();
        defer e.unlock();
        if (j.gone or e.closing) return .cancel;
        if (e.gate.paced.load(.acquire)) for (e.jobs.items) |x| if (x != j and x.urgent and x.state == .queued) return .give_way;
        const force = j.urgent_pic != null and j.urgent_pic.? == idx;
        if (!force and e.cap > 0 and j.live_rows > 0 and j.live_rows + want > e.cap) return .window_full;
        return .go;
    }

    /// One picture through the gate (prepared from its source first if sent so), its rows kept, its payload freed.
    /// Overlaps CPU prepare of `next_lazy` (when present) concurrently with GPU `tower.rows` of `p`.
    fn picture(e: *Encoder, j: *Job, idx: usize, p: *Pic, pf: *Prefetch, next_lazy: ?usize) !Pass {
        // Re-check rows cache right before encoding: catches duplicate images within the same request.
        if (p.digest) |*d| {
            var do_wake: ?Wake = null;
            var old_data: []align(16) u8 = &.{};
            e.lock();
            const hit = if (e.cache.cap > 0) blk: {
                const owned = (e.cache.copyAlloc(e.gpa, d, p.want) catch null) orelse break :blk false;
                p.rows = owned;
                p.tokens = p.want;
                p.ready = true;
                old_data = p.data;
                p.data = &.{};
                j.live_rows += p.want;
                j.live_bytes += owned.len;
                j.counts.cached += 1;
                e.recharge(j);
                e.pic_done.broadcast(e.io);
                if (e.options.stream_images and !j.first_woken and !j.gone and j.pics.len > 1 and e.left(j) and e.firstNonSkippedReadyLocked(j)) {
                    j.first_woken = true;
                    do_wake = j.wake;
                }
                break :blk true;
            } else false;
            e.unlock();
            if (hit) {
                // Join any in-flight prefetch thread reading `old_data` BEFORE freeing it.
                if (pf.take(idx)) |res| {
                    if (res) |buf| e.gpa.free(buf) else |_| {}
                }
                if (old_data.len > 0) e.gpa.free(old_data);
                if (do_wake) |w| w.call(w.ctx);
                return .go;
            }
            if (do_wake) |w| w.call(w.ctx);
        }
        const payload = if (p.lazy) blk: {
            if (pf.take(idx)) |res| break :blk try res;
            break :blk try e.prepared(p);
        } else p.data;
        defer if (p.lazy) e.gpa.free(payload);
        var pic_buf: std.ArrayList(u8) = .empty;
        defer pic_buf.deinit(e.gpa);
        try pic_buf.ensureTotalCapacityPrecise(e.gpa, p.want * e.tower.row_bytes);
        var tokens: usize = 0;
        {
            if (e.gate.begin(j) == .give_way) return .give_way;
            defer e.gate.end();
            {
                e.lock();
                const gone = j.gone or e.closing;
                e.unlock();
                if (gone) return error.EncodeCancelled; // forgotten while it waited to begin
            }
            if (next_lazy) |nidx| if (pf.thread == null and e.tower.prepare != null) pf.start(e, nidx, &j.pics[nidx]);
            tokens = try e.tower.rows(e.tower.ctx, payload, e.gpa, &pic_buf, .{ .gate = &e.gate });
        }
        const owned = try pic_buf.toOwnedSlice(e.gpa);
        var do_wake: ?Wake = null;
        {
            e.lock();
            defer e.unlock();
            p.rows = owned;
            p.tokens = tokens;
            p.ready = true;
            e.gpa.free(p.data);
            p.data = &.{};
            j.live_rows += tokens;
            j.live_bytes += owned.len;
            j.counts.encoded += 1;
            e.recharge(j); // (exact: no change unless a span differed from its request's)
            if (p.digest) |*d| if (p.tokens == p.want) e.cache.put(e.gpa, d, p.want, p.rows);
            e.pic_done.broadcast(e.io);
            if (e.options.stream_images and !j.first_woken and !j.gone and j.pics.len > 1 and e.left(j) and e.firstNonSkippedReadyLocked(j)) {
                j.first_woken = true;
                do_wake = j.wake;
            }
        }
        if (do_wake) |w| w.call(w.ctx);
        return .go;
    }

    /// A picture's payload prepared from its source on this thread, its digest the one the server took for it.
    fn prepared(e: *Encoder, p: *const Pic) ![]align(16) u8 {
        return e.preparedData(p.data, p.digest);
    }

    fn preparedData(e: *Encoder, data: []const u8, digest: ?[32]u8) ![]align(16) u8 {
        const prep = e.tower.prepare orelse return error.NoImagePrepare;
        const payload = try prep(e.tower.ctx, e.gpa, data);
        errdefer e.gpa.free(payload);
        const d = digest orelse return error.ImageChanged;
        if (!std.mem.eql(u8, &lanes.image_key.imageDigest(payload), &d)) return error.ImageChanged;
        return payload;
    }
};

test {
    _ = @import("encoder_test.zig");
    _ = @import("encoder_gate.zig");
    _ = @import("rows_cache.zig");
}
