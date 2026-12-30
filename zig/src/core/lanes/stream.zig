//! One stream (Python LaneStream) and the round loop's state for it (Python's dicts keyed by stream id).
const std = @import("std");
const shape = @import("shape.zig");
const plan_lanes = @import("plan_lanes.zig");
const image_key = @import("image_key.zig");
const Allocator = std.mem.Allocator;
const Proposer = @import("proposer.zig").Proposer;
const Sampling = @import("sampling.zig").Sampling;
const State = @import("depth.zig").State;
const Structure = @import("grammar/grammar.zig").Structure;

pub const Reason = enum {
    none,
    stop,
    length,
    @"error",
    cancelled,

    pub fn name(r: Reason) []const u8 {
        return if (r == .none) "" else @tagName(r);
    }
};

pub const Mode = enum { pipe, drain, verify, exit };

// the longest exact cycle the loop guard looks for:
// - inside <think>: 128 repeated tokens closes </think> once so the model can write its answer
// - outside <think> (answer/content, or non-thinking replies): 192 repeated tokens stops runaway loops cleanly
pub const loop_max_period: usize = 64;
pub const loop_min_run: usize = 128;
pub const loop_answer_min_run: usize = 192;
pub const loop_warm_in: usize = 64;

/// Return the shortest exact cycle of length 1..loop_max_period repeated for `min_run` tokens at the end of `head ++ tail`.
fn cycleAt(head: []const u32, tail: []const u32, n: usize, min_run: usize) ?u32 {
    if (n < min_run + 1) return null;
    for (1..loop_max_period + 1) |period| {
        if (n < min_run + period) break;
        if (n - min_run - period < loop_warm_in) break;
        var matches = true;
        for (1..min_run + 1) |k| {
            const right = n - k;
            const left = right - period;
            const right_token = if (right < head.len) head[right] else tail[right - head.len];
            const left_token = if (left < head.len) head[left] else tail[left - head.len];
            if (right_token != left_token) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

/// Return the first token index in a candidate batch that would fire either the thinking or answer loop guard.
pub fn loopCut(s: *const Stream, tokens: []const u32) ?usize {
    if (!s.loop_guard) return null;
    const emitted = s.emitted();
    var open = s.think_open;
    var ans_start = s.answer_start;
    const think_fired = s.loop_period != null;
    var forcing = s.force.items.len > 0;
    for (tokens, 0..) |token, i| {
        const total = emitted.len + i + 1;
        if (@as(i64, token) == s.think_end) {
            open = false;
            ans_start = @max(ans_start, total);
            forcing = false;
            continue;
        }
        if (open) {
            if (s.think_end >= 0 and !think_fired) {
                if (cycleAt(emitted, tokens, total, loop_min_run) != null) return i;
            }
        } else if (!forcing and total > ans_start) {
            const head = if (ans_start < emitted.len) emitted[ans_start..] else &[_]u32{};
            const tail_skip = if (ans_start > emitted.len) ans_start - emitted.len else 0;
            const tail = tokens[tail_skip..];
            if (cycleAt(head, tail, total - ans_start, loop_answer_min_run) != null) return i;
        }
    }
    return null;
}

/// Return the detected period at the end of committed tokens, or null.
pub fn detectLoop(emitted: []const u32) ?u32 {
    return cycleAt(emitted, &.{}, emitted.len, loop_min_run);
}

/// Return the detected period in the visible answer phase, or null.
pub fn detectAnswerLoop(answer: []const u32) ?u32 {
    return cycleAt(answer, &.{}, answer.len, loop_answer_min_run);
}

/// A stop-string check over the emitted tokens (the server's StopPolicy decodes their tail).
pub const StopCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque, emitted: []const u32) bool,
};

/// The host's answer to whether the stream's request was cancelled, asked between prompt chunks.
pub const CancelCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque) bool,
};

/// The host's answer to whether a lone prompt pass should pause after its current chunk for a waiting cut-in.
pub const PauseCheck = struct {
    ptr: *anyopaque,
    check: *const fn (ptr: *anyopaque) bool,
};

/// A kept prompt state the backend restores before its prompt pass (core/prompt_cache.zig), and where it keeps new ones.
pub const Reuse = struct {
    saved: ?*anyopaque = null, // the backend's copy of the state after `at` prompt tokens (null: start at 0)
    at: u32 = 0,
    marks: []const u32 = &.{}, // ascending: the pass cuts a chunk at each and calls `hook` there
    hook: ?MarkHook = null,
};

/// Called between prompt chunks, the pass standing at `at` (the GPU done with the chunk that ends there).
pub const MarkHook = struct {
    ptr: *anyopaque,
    at: *const fn (ptr: *anyopaque, s: *Stream, at: u32) void,
};

/// Drafts the backend holds for the stream's next round; a tree keeps its tokens and parents on the host.
pub const Held = struct {
    count: u32,
    tokens: ?[]u32 = null,
    parents: ?[]i32 = null,
};

/// An image in the prompt (a vision family's): the span of `tokens` positions from `at` it fills (each position carries
/// the image token id), and the payload its family's Vision.prepare made, or with `rows` its span's embedding rows
/// ready (a gate's input).
pub const Image = struct {
    at: u32,
    tokens: u32,
    bytes: []const u8,
    rows: bool = false,
    digest: ?image_key.Digest = null, // the picture's identity for the prompt caches (null: not taken yet)
    source: []const u8 = &.{}, // with `bytes` empty: the source the encoder prepares (Vision.source_prepare)
};

/// A vision family's image input as a server renders it (engine_api.Info.vision): each image part becomes
/// `placeholder` (one token: `token`) in the template's text, and `prepare` turns the image's bytes into its span's
/// length and the payload the backend reads (Image.bytes), on the request's thread; on BadImage `problem` says why.
pub const Vision = struct {
    ctx: *anyopaque,
    placeholder: []const u8,
    token: u32,
    prepare: *const fn (ctx: *anyopaque, a: Allocator, bytes: []const u8, problem: *[]const u8) PrepareError!Prepared,

    /// A tower that encodes off the engine thread (HIP's); null: the prompt pass runs it.
    encode: ?Encode = null,
    /// The most image tokens one request may hold (the engine's reserved rows); 0: no limit.
    max_tokens: u32 = 0,
    /// The most decoded pixels one request's images may hold together (Prepared.pixels summed); 0: no limit.
    max_pixels: u64 = 0,
    /// The encoder prepares a picture from Image.source (HIP), so the server may send that; false: always the payload.
    source_prepare: bool = false,

    /// A picture's span length, its payload, and the pixels its decode held (0: not counted).
    pub const Prepared = struct { tokens: u32, payload: []const u8, pixels: u64 = 0 };
    pub const PrepareError = error{ BadImage, OutOfMemory };
};

/// Off-thread encodes: `start` at submit, `ready` before admission (false: it waits), `forget` once the rows are taken.
pub const Encode = struct {
    ctx: *anyopaque,
    // spans that end by `from` (where the prompt cache would resume) are encoded only if the prompt pass asks for them
    start: *const fn (ctx: *anyopaque, images: []const Image, from: u32, wake: Wake) void,
    ready: *const fn (ctx: *anyopaque, images: []const Image) bool,
    /// Optional streaming check (HIP multi-image overlap): true once at least the first picture is ready
    /// (or the job is done/failed/absent). Used only when no streams are actively decoding.
    ready_first: ?*const fn (ctx: *anyopaque, images: []const Image) bool = null,
    forget: *const fn (ctx: *anyopaque, images: []const Image) void,
    /// Tower pacing (Info.tower_slice_ns; null: free): from now it runs only in `slice`; returns with its stream idle.
    hold: ?*const fn (ctx: *anyopaque) void = null,
    /// Runs the held tower one block at least, then until `budget_ns` passed; returns with its stream idle.
    slice: ?*const fn (ctx: *anyopaque, budget_ns: u64) void = null,
    /// The tower runs free again. Each of the three returns at once when no picture is being encoded.
    release: ?*const fn (ctx: *anyopaque) void = null,
    // Contract: `hold` and `slice` return with the tower idle, also right after an urgent encode handed it back
};

/// Called on the encoder's thread once a request's rows are ready, with none of its own locks held.
pub const Wake = struct { ctx: *anyopaque, call: *const fn (ctx: *anyopaque) void };

pub const ThinkAction = enum { soft, close };
pub const ThinkCut = struct { index: usize, action: ThinkAction };
pub const SoftWindow = struct { at: u32 = 0, deadline: u32 = 0 };

/// Minimum `max_tokens` for automatic thinking-budget reservation when no explicit budget is given.
/// Keeps tiny test/probe caps (`< 256`, e.g. golden tests at 64) untouched.
pub const auto_min_max_tokens: u32 = 256;
/// Maximum answer tokens reserved at the tail of `max_tokens` by the automatic thinking-budget guard.
pub const auto_max_reserve: u32 = 2048;

/// Resolve the effective thinking budget from an explicit `budget` (0: unset), the reply's `max_tokens`,
/// `close_len`, and whether `auto` (answer-room reservation & clamping) is enabled.
pub fn resolveThinkBudget(budget: u32, max_tokens: u32, close_len: usize, auto: bool) u32 {
    if (!auto) return budget;
    const close: u32 = @intCast(@min(close_len, std.math.maxInt(u32)));
    if (max_tokens >= auto_min_max_tokens) {
        const reserve = @min(max_tokens / 4, auto_max_reserve);
        const cap = max_tokens -| reserve;
        if (cap == 0) return budget;
        return if (budget == 0) cap else @min(budget, cap);
    }
    if (budget > 0 and max_tokens > close +| 1 and budget > max_tokens - (close + 1)) {
        return max_tokens - (close + 1);
    }
    return budget;
}

/// Compute the 1-based reply token window `[at, deadline]` where soft-cut looks for a line break to inject its
/// wrap-up cue inside `<think>`. Returns `{0, 0}` when `budget` is too small for two-stage wrap-up before hard-cut.
pub fn softWindow(budget: u32, cue_len: usize) SoftWindow {
    if (budget == 0 or cue_len == 0) return .{};
    const cue: u32 = @intCast(@min(cue_len, std.math.maxInt(u32)));
    if (budget <= cue +| 16) return .{};
    const eighth = budget / 8;
    const half = budget / 2;
    const grace = @min(half, @min(@as(u32, 128), @max(eighth, cue +| 24)));
    const at = budget -| grace;
    const latest = budget -| (cue +| 8);
    if (at < 1 or at +| cue >= budget) return .{};
    const deadline = @max(at, @min(at +| 32, latest));
    return .{ .at = at, .deadline = deadline };
}

/// 1-based reply token position where soft-cut starts looking for a clean line break (0: disabled).
pub fn softAt(budget: u32, cue_len: usize) u32 {
    return softWindow(budget, cue_len).at;
}

fn isSoftBreak(breaks: []const u64, tok: u32) bool {
    const word = tok >> 6;
    if (word >= breaks.len) return false;
    return (breaks[word] & (@as(u64, 1) << @intCast(tok & 63))) != 0;
}

pub const Spec = struct {
    id: []const u8,
    prompt: []const u32,
    max_new: u32,
    eos: []const u32 = &.{},
    sampling: ?Sampling = null,
    drafts: bool = true,
    proposer: ?Proposer = null,
    stop_check: ?StopCheck = null,
    cancel_check: ?CancelCheck = null,
    pause_check: ?PauseCheck = null,
    think_budget: u32 = 0,
    think_close: []const u32 = &.{},
    think_soft_at: u32 = 0,
    think_soft_deadline: u32 = 0,
    think_soft_cue: []const u32 = &.{},
    think_soft_breaks: []const u64 = &.{},
    think_end: i64 = -1,
    think_open: ?bool = null, // null: open when a budget is set (the server's rule)
    loop_guard: bool = false,
    chunks: []const u32 = &.{}, // where prefill chunks start after 0 (Python's PrefillPlan); empty: the backend's step
    reuse: Reuse = .{},
    images: []const Image = &.{}, // in prompt order; the caller's until the stream is released
    cache_key: []const u32 = &.{}, // with images: the ids the prompt caches key it by (empty: none kept or resumed)
    cache_spans: []const image_key.KeySpan = &.{}, // with images: each picture's span and whole digest
    structure: ?Structure = null, // the grammar every reply token keeps to (a backend's draws enforce it)
};

pub const Stream = struct {
    id: []const u8,
    prompt_len: usize,
    max_new: u32,
    eos: []const u32,
    sampling: ?Sampling,
    drafts: bool,
    proposer: ?Proposer,
    stop_check: ?StopCheck,
    cancel_check: ?CancelCheck,
    pause_check: ?PauseCheck,
    think_budget: u32,
    think_close: []const u32,
    think_soft_at: u32,
    think_soft_deadline: u32,
    think_soft_cue: []const u32,
    think_soft_breaks: []const u64,
    think_end: i64,
    think_open: bool,
    think_soft_done: bool = false,
    think_soft_fired: bool = false,
    think_hard_fired: bool = false,
    loop_guard: bool,
    loop_period: ?u32 = null,
    answer_start: usize = 0, // emitted() index where visible answer began (after </think>, or 0 if thinking off)
    answer_loop: bool = false, // true when answer-phase loop guard terminated the reply cleanly
    chunks: []const u32,
    reuse: Reuse = .{},
    images: []const Image = &.{},
    images_streaming: bool = false, // backend still has unloaded image windows to take from the encoder
    cache_key: []const u32 = &.{},
    cache_spans: []const image_key.KeySpan = &.{},
    structure: ?Structure = null,
    cached: u32 = 0, // prompt tokens the backend restored from `reuse` (its prompt pass started there)
    reuse_failed: bool = false, // the backend's restore of `reuse` failed: it prefilled from 0
    context: std.ArrayList(u32) = .empty,
    pending: ?u32 = null,
    force: std.ArrayList(u32) = .empty,
    cache_len: u64 = 0,
    finished: bool = false,
    reason: Reason = .none,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    branch_rows: u64 = 0, // suffix-match branch rows verified (lanes/fill.zig)
    // the backend's own counters for this request as one JSON object (written at release; the reply's telemetry)
    telemetry_buf: [3072]u8 = undefined,
    telemetry_len: usize = 0,
    branch_accepted: u64 = 0, // of those, rows on the accepted path
    graft_hit: f64 = 1, // recent share of grafted rows kept; a read of the chain that grafted none counts as a miss
    odds: ?shape.Odds = null, // how often the target took the head's rank-r lane at each depth (head trees)
    lanes: ?shape.Shape = null, // the shape of the held tree drafts
    landed: [shape.max_depth][shape.ranks][2]u32 = @splat(@splat(.{ 0, 0 })), // tree lanes verified and taken
    picks: [plan_lanes.sizes.len + 1]u32 = @splat(0), // the planner's picks: each tree size, then chain + grafts
    graft_room: ?u32 = null, // grafted rows the planner left this round's window (null: no planner)
    held_levels: u32 = 0, // head levels drafted for the held window
    round_over: ?f64 = null, // the stream's round time beyond its window and head levels (ms, recent): chains
    tree_over: ?f64 = null, // and trees
    measured: [plan_lanes.sizes.len + 1]plan_lanes.Measured = @splat(.{}), // each pick's round times past its table price
    priced: ?struct { choice: usize, ms: f64 } = null, // the pick that shaped the held window, at its table price
    min_rows: u32 = 0,
    paused: bool = false,
    depth: ?State = null,
    mode: ?Mode = null,
    next: ?Held = null,
    inflight: ?u64 = null,
    served: ?u64 = null,
    granted: ?u32 = null,
    copy_width: ?u32 = null,

    pub fn init(gpa: Allocator, spec: Spec) !Stream {
        var s: Stream = .{
            .id = spec.id,
            .prompt_len = spec.prompt.len,
            .max_new = spec.max_new,
            .eos = spec.eos,
            .sampling = spec.sampling,
            .drafts = spec.drafts,
            .proposer = if (spec.drafts) spec.proposer else null,
            .stop_check = spec.stop_check,
            .cancel_check = spec.cancel_check,
            .pause_check = spec.pause_check,
            .think_budget = spec.think_budget,
            .think_close = spec.think_close,
            .think_soft_at = spec.think_soft_at,
            .think_soft_deadline = spec.think_soft_deadline,
            .think_soft_cue = spec.think_soft_cue,
            .think_soft_breaks = spec.think_soft_breaks,
            .think_end = spec.think_end,
            .think_open = spec.think_open orelse (spec.think_budget > 0 or spec.think_soft_at > 0 or (spec.loop_guard and spec.think_end >= 0)),
            .loop_guard = spec.loop_guard,
            .chunks = spec.chunks,
            .reuse = spec.reuse,
            .images = spec.images,
            .cache_key = spec.cache_key,
            .cache_spans = spec.cache_spans,
            .structure = spec.structure,
        };
        try s.context.appendSlice(gpa, spec.prompt);
        return s;
    }

    pub fn deinit(s: *Stream, gpa: Allocator) void {
        s.context.deinit(gpa);
        s.force.deinit(gpa);
        s.dropRoundState(gpa);
    }

    /// Forget the round loop's state (Python `_release_stream_state`).
    pub fn dropRoundState(s: *Stream, gpa: Allocator) void {
        if (s.depth) |*d| d.deinit(gpa);
        s.dropHeld(gpa);
        s.depth = null;
        s.mode = null;
        s.inflight = null;
        s.served = null;
        s.granted = null;
        s.copy_width = null;
    }

    pub fn dropHeld(s: *Stream, gpa: Allocator) void {
        if (s.next) |h| {
            if (h.tokens) |t| gpa.free(t);
            if (h.parents) |p| gpa.free(p);
        }
        s.next = null;
        if (s.lanes) |l| l.deinit(gpa);
        s.lanes = null;
    }

    pub fn prompt(s: *const Stream) []const u32 {
        return s.context.items[0..s.prompt_len];
    }

    pub fn emitted(s: *const Stream) []const u32 {
        return s.context.items[s.prompt_len..];
    }

    pub fn budgetLeft(s: *const Stream) i64 {
        return @as(i64, s.max_new) - @as(i64, @intCast(s.emitted().len));
    }

    /// Whether the request was cancelled (false with no hook); a prompt pass asks before each chunk.
    pub fn isCancelled(s: *const Stream) bool {
        const c = s.cancel_check orelse return false;
        return c.check(c.ptr);
    }

    /// Whether a lone prompt pass should yield after the current chunk for a queued cut-in (false with no hook).
    pub fn shouldPause(s: *const Stream) bool {
        const p = s.pause_check orelse return false;
        return p.check(p.ptr);
    }

    fn budgetActive(s: *const Stream) bool {
        return s.think_open and s.think_budget > 0 and s.think_close.len > 0;
    }

    fn softActive(s: *const Stream) bool {
        return s.think_open and !s.think_soft_done and s.think_soft_at > 0 and s.think_soft_cue.len > 0;
    }

    /// The index the thinking budget replaces with `think_close[0]`, or null if the block closed first.
    pub fn thinkCut(s: *const Stream, tokens: anytype) ?usize {
        if (!s.budgetActive()) return null;
        const done = s.emitted().len;
        for (tokens, 0..) |t, i| {
            if (done + i + 1 >= s.think_budget) return i;
            if (@as(i64, t) == s.think_end) return null;
        }
        return null;
    }

    /// The first thinking-budget action in `tokens`: soft wrap-up cue or hard close (null if closed first).
    pub fn thinkAction(s: *const Stream, tokens: anytype) ?ThinkCut {
        const soft = s.softActive();
        const hard = s.budgetActive();
        if (!soft and !hard) return null;
        const done = s.emitted().len;
        const deadline = @max(s.think_soft_at, s.think_soft_deadline);
        for (tokens, 0..) |t, i| {
            if (@as(i64, t) == s.think_end) return null;
            if (s.isEos(t)) return null;
            const pos = done + i + 1;
            if (pos > s.max_new) return null;
            if (hard and pos >= s.think_budget) return .{ .index = i, .action = .close };
            if (soft and pos >= s.think_soft_at) {
                if (pos >= deadline or s.think_soft_breaks.len == 0) return .{ .index = i, .action = .soft };
                const prev: ?u32 = if (i > 0) tokens[i - 1] else if (done > 0) s.emitted()[done - 1] else null;
                if (prev) |p| if (isSoftBreak(s.think_soft_breaks, p)) return .{ .index = i, .action = .soft };
            }
        }
        return null;
    }

    /// Python `think_cut([-1]) == 0`: the next position is the budget's cut.
    pub fn cutsNext(s: *const Stream) bool {
        return s.budgetActive() and s.emitted().len + 1 >= s.think_budget;
    }

    /// The next position is the soft-cut wrap-up cue's trigger (matching `thinkAction` on the pipelined path).
    pub fn softsNext(s: *const Stream) bool {
        if (!s.softActive()) return false;
        const done = s.emitted().len;
        const pos = done + 1;
        if (pos < s.think_soft_at) return false;
        const deadline = @max(s.think_soft_at, s.think_soft_deadline);
        if (pos >= deadline or s.think_soft_breaks.len == 0) return true;
        return done > 0 and isSoftBreak(s.think_soft_breaks, s.emitted()[done - 1]);
    }

    /// Begin the thinking budget's close: its first token now, the rest forced after it.
    pub fn startClose(s: *Stream, gpa: Allocator) !u32 {
        s.think_open = false;
        s.think_hard_fired = true;
        s.force.clearRetainingCapacity();
        try s.force.appendSlice(gpa, s.think_close[1..]);
        return s.think_close[0];
    }

    /// Begin the thinking budget's soft wrap-up cue: its first token now, the rest forced after it while keeping `<think>` open.
    pub fn startSoft(s: *Stream, gpa: Allocator) !u32 {
        s.think_soft_done = true;
        s.think_soft_fired = true;
        s.force.clearRetainingCapacity();
        try s.force.appendSlice(gpa, s.think_soft_cue[1..]);
        return s.think_soft_cue[0];
    }

    /// Tokens a round may commit before the length limit or the thinking budget's next cut.
    pub fn draftRoom(s: *const Stream) i64 {
        var room = s.budgetLeft();
        if (s.softActive()) {
            const target = @max(s.think_soft_at, s.think_soft_deadline);
            room = @min(room, @as(i64, target) - @as(i64, @intCast(s.emitted().len)));
        }
        if (s.budgetActive()) room = @min(room, @as(i64, s.think_budget) - @as(i64, @intCast(s.emitted().len)));
        return room;
    }

    pub fn isEos(s: *const Stream, token: u32) bool {
        return std.mem.indexOfScalar(u32, s.eos, token) != null;
    }

    /// Append tokens until the stream finishes; how many landed (a prefix of `tokens`).
    pub fn commit(s: *Stream, gpa: Allocator, tokens: []const u32) !usize {
        var landed: usize = 0;
        for (tokens) |t| {
            if (s.finished) break;
            try s.context.append(gpa, t);
            landed += 1;
            if (@as(i64, t) == s.think_end) {
                s.think_open = false;
                s.answer_start = @max(s.answer_start, s.emitted().len);
            }
            const think_fire = if (s.loop_guard and s.think_open and s.think_end >= 0 and s.loop_period == null)
                detectLoop(s.emitted())
            else
                null;
            const answer_fire = if (think_fire == null and s.loop_guard and !s.think_open and s.force.items.len == 0 and s.emitted().len > s.answer_start)
                detectAnswerLoop(s.emitted()[s.answer_start..])
            else
                null;
            if (s.isEos(t) or s.stopped()) {
                s.finished = true;
                s.reason = .stop;
            } else if (think_fire) |period| {
                s.loop_period = period;
                if (s.emitted().len >= s.max_new) {
                    s.finished = true;
                    s.reason = .length;
                } else if (s.think_close.len == 0) {
                    s.finished = true;
                    s.reason = .stop;
                } else {
                    s.think_open = false;
                    s.force.clearRetainingCapacity();
                    try s.force.appendSlice(gpa, s.think_close);
                    s.answer_start = s.emitted().len + s.think_close.len;
                }
                break;
            } else if (answer_fire) |period| {
                if (s.loop_period == null) s.loop_period = period;
                s.answer_loop = true;
                s.finished = true;
                s.reason = .stop;
                break;
            } else if (s.emitted().len >= s.max_new) {
                s.finished = true;
                s.reason = .length;
            }
        }
        return landed;
    }

    fn stopped(s: *const Stream) bool {
        const c = s.stop_check orelse return false;
        return c.check(c.ptr, s.emitted());
    }

    pub fn popForce(s: *Stream) ?u32 {
        if (s.force.items.len == 0) return null;
        return s.force.orderedRemove(0);
    }
};

test "commit stops at eos and length" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9} });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }));
    try std.testing.expectEqualSlices(u32, &.{ 5, 9 }, s.emitted());
    try std.testing.expect(s.finished and s.reason == .stop);
}

test "loop guard stops at the cap even when no cycle fires" {
    const gpa = std.testing.allocator;
    var tokens: [20]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(100 + i);
    var guarded = try Stream.init(gpa, .{ .id = "guarded", .prompt = &.{1}, .max_new = 10, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer guarded.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 10), try guarded.commit(gpa, &tokens));
    try std.testing.expect(guarded.finished and guarded.reason == .length);
}

test "loop guard sees a long sentence cycle (29 tokens) and not one past the longest period" {
    const gpa = std.testing.allocator;
    const Case = struct { period: usize, fires: bool };
    for ([_]Case{ .{ .period = 29, .fires = true }, .{ .period = loop_max_period, .fires = true }, .{ .period = loop_max_period + 1, .fires = false } }) |c| {
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(gpa);
        for (0..loop_warm_in) |i| try tokens.append(gpa, @intCast(1000 + i)); // the reasoning before the loop
        const n = loop_warm_in + loop_min_run + c.period + 3 * c.period; // the cycle a few times past the guard's run
        while (tokens.items.len < n) try tokens.append(gpa, @intCast(2000 + (tokens.items.len - loop_warm_in) % c.period));
        var s = try Stream.init(gpa, .{ .id = "loop", .prompt = &.{1}, .max_new = 4096, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
        defer s.deinit(gpa);
        const landed = try s.commit(gpa, tokens.items);
        if (c.fires) {
            // it fires at the first token that completes loop_min_run tokens of the cycle after its first round
            try std.testing.expectEqual(loop_warm_in + c.period + loop_min_run, landed);
            try std.testing.expectEqual(@as(u32, @intCast(c.period)), s.loop_period.?);
            try std.testing.expect(!s.finished and !s.think_open and s.force.items.len == 3);
        } else {
            try std.testing.expectEqual(n, landed);
            try std.testing.expect(s.loop_period == null and s.think_open);
        }
    }
}

test "loop guard fires, closes thinking once, and stops a subsequent answer cycle cleanly" {
    const gpa = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..loop_warm_in) |i| try tokens.append(gpa, @intCast(1000 + i));
    for (0..loop_min_run + 1) |_| try tokens.append(gpa, 7);
    var s = try Stream.init(gpa, .{ .id = "loop", .prompt = &.{1}, .max_new = 1000, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer s.deinit(gpa);
    try std.testing.expectEqual(loop_warm_in + 1 + loop_min_run, try s.commit(gpa, tokens.items));
    try std.testing.expectEqual(@as(u32, 1), s.loop_period.?);
    try std.testing.expect(!s.finished and !s.think_open and s.force.items.len == 3);
    while (s.popForce()) |token| _ = try s.commit(gpa, &.{token});
    try std.testing.expect(!s.finished and s.force.items.len == 0);
    _ = try s.commit(gpa, &.{8});
    try std.testing.expect(!s.finished and s.loop_period.? == 1 and !s.answer_loop);

    // If the answer itself enters a period-3 loop, stop cleanly without reclosing thinking.
    var ans: std.ArrayList(u32) = .empty;
    defer ans.deinit(gpa);
    for (0..loop_warm_in + loop_answer_min_run + 10) |i| try ans.append(gpa, @intCast(20 + (i % 3)));
    _ = try s.commit(gpa, ans.items);
    try std.testing.expect(s.finished and s.reason == .stop and s.answer_loop);
    try std.testing.expectEqual(@as(usize, 0), s.force.items.len);
}

test "loop guard protects non-thinking replies from runaway cycles" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "plain-loop", .prompt = &.{1}, .max_new = 1000, .loop_guard = true });
    defer s.deinit(gpa);
    try std.testing.expect(!s.think_open);
    var ans: std.ArrayList(u32) = .empty;
    defer ans.deinit(gpa);
    for (0..loop_warm_in) |i| try ans.append(gpa, @intCast(500 + i));
    for (0..loop_answer_min_run + 20) |i| try ans.append(gpa, @intCast(30 + (i % 4)));
    const landed = try s.commit(gpa, ans.items);
    try std.testing.expectEqual(loop_warm_in + 4 + loop_answer_min_run, landed);
    try std.testing.expect(s.finished and s.reason == .stop and s.answer_loop);
    try std.testing.expectEqual(@as(?u32, 4), s.loop_period);
}

test "softWindow scales grace window and disables two-stage on tiny budgets" {
    try std.testing.expectEqual(@as(u32, 0), softAt(0, 16));
    try std.testing.expectEqual(@as(u32, 0), softAt(100, 0));
    try std.testing.expectEqual(@as(u32, 0), softAt(32, 16));
    try std.testing.expectEqual(@as(u32, 32), softAt(64, 16));
    try std.testing.expectEqual(@as(u32, 88), softAt(128, 16));
    try std.testing.expectEqual(@as(u32, 216), softAt(256, 16));
    try std.testing.expectEqual(@as(u32, 448), softAt(512, 16));
    try std.testing.expectEqual(@as(u32, 896), softAt(1024, 16));
    try std.testing.expectEqual(@as(u32, 1920), softAt(2048, 16));
    try std.testing.expectEqual(@as(u32, 3968), softAt(4096, 16));
    const w1024 = softWindow(1024, 16);
    try std.testing.expectEqual(@as(u32, 896), w1024.at);
    try std.testing.expectEqual(@as(u32, 928), w1024.deadline);
}

test "thinkAction snaps to a line break within [soft_at, soft_deadline]" {
    const gpa = std.testing.allocator;
    // Mark token id 10 as a newline break token.
    const breaks = [_]u64{@as(u64, 1) << 10};
    var s = try Stream.init(gpa, .{
        .id = "snap",
        .prompt = &.{1},
        .max_new = 40,
        .think_budget = 20,
        .think_close = &.{ 90, 91, 92 },
        .think_soft_at = 4,
        .think_soft_deadline = 10,
        .think_soft_cue = &.{ 80, 81 },
        .think_soft_breaks = &breaks,
        .think_end = 91,
    });
    defer s.deinit(gpa);
    // Token 10 appears at index 4 (pos 5), so soft cue fires RIGHT AFTER it at index 5 (pos 6).
    const hit = s.thinkAction(&[_]u32{ 1, 2, 3, 4, 10, 6, 7 }).?;
    try std.testing.expectEqual(@as(usize, 5), hit.index);
    try std.testing.expectEqual(ThinkAction.soft, hit.action);
    // Without any break token, it fires at deadline (pos 10 -> index 9).
    const fall = s.thinkAction(&[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12 }).?;
    try std.testing.expectEqual(@as(usize, 9), fall.index);
    try std.testing.expectEqual(ThinkAction.soft, fall.action);
}

test "resolveThinkBudget reserves answer room for 32K/64K and clamps oversized budgets" {
    // Auto disabled returns explicit budget unchanged (including 0).
    try std.testing.expectEqual(@as(u32, 0), resolveThinkBudget(0, 65536, 3, false));
    try std.testing.expectEqual(@as(u32, 8192), resolveThinkBudget(8192, 4096, 3, false));
    // Tiny max_tokens (< 256) with unset budget stays 0 (golden-test safe).
    try std.testing.expectEqual(@as(u32, 0), resolveThinkBudget(0, 64, 3, true));
    try std.testing.expectEqual(@as(u32, 32), resolveThinkBudget(32, 64, 3, true));
    try std.testing.expectEqual(@as(u32, 60), resolveThinkBudget(100, 64, 3, true));
    // Unset budget on realistic max_tokens auto-reserves min(max_tokens/4, 2048).
    try std.testing.expectEqual(@as(u32, 192), resolveThinkBudget(0, 256, 3, true));
    try std.testing.expectEqual(@as(u32, 384), resolveThinkBudget(0, 512, 3, true));
    try std.testing.expectEqual(@as(u32, 768), resolveThinkBudget(0, 1024, 3, true));
    try std.testing.expectEqual(@as(u32, 3072), resolveThinkBudget(0, 4096, 3, true));
    try std.testing.expectEqual(@as(u32, 30720), resolveThinkBudget(0, 32768, 3, true));
    try std.testing.expectEqual(@as(u32, 63488), resolveThinkBudget(0, 65536, 3, true));
    // Explicit budget below cap is respected; above cap is clamped to leave answer room.
    try std.testing.expectEqual(@as(u32, 16384), resolveThinkBudget(16384, 65536, 3, true));
    try std.testing.expectEqual(@as(u32, 3072), resolveThinkBudget(8192, 4096, 3, true));
    try std.testing.expectEqual(@as(u32, 30720), resolveThinkBudget(32768, 32768, 3, true));
}

test "thinkAction triggers soft cue once, then hard fallback if still open" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{
        .id = "soft",
        .prompt = &.{1},
        .max_new = 40,
        .think_budget = 10,
        .think_close = &.{ 90, 91, 92 },
        .think_soft_at = 5,
        .think_soft_cue = &.{ 80, 81 },
        .think_end = 91,
    });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(i64, 5), s.draftRoom());
    const a1 = s.thinkAction(&[_]u32{ 10, 11, 12, 13, 14, 15 }).?;
    try std.testing.expectEqual(@as(usize, 4), a1.index);
    try std.testing.expectEqual(ThinkAction.soft, a1.action);
    // Closing before soft_at suppresses both soft and hard cuts.
    try std.testing.expect(s.thinkAction(&[_]u32{ 10, 91, 12, 13, 14, 15 }) == null);
    // Start soft cue at position 5: think_open stays true, force gets cue[1..], draftRoom shifts to hard budget.
    _ = try s.commit(gpa, &.{ 10, 11, 12, 13 });
    const first = try s.startSoft(gpa);
    try std.testing.expectEqual(@as(u32, 80), first);
    _ = try s.commit(gpa, &.{first});
    try std.testing.expect(s.think_open and s.think_soft_done and s.think_soft_fired and !s.think_hard_fired);
    try std.testing.expectEqual(@as(?u32, 81), s.popForce());
    _ = try s.commit(gpa, &.{81});
    try std.testing.expectEqual(@as(i64, 4), s.draftRoom()); // 10 - 6 = 4
    const a2 = s.thinkAction(&[_]u32{ 20, 21, 22, 23, 24 }).?;
    try std.testing.expectEqual(@as(usize, 3), a2.index);
    try std.testing.expectEqual(ThinkAction.close, a2.action);
}
