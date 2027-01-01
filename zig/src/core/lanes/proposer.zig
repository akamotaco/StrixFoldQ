//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        last_match: *const fn (ptr: *anyopaque) i64,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
    };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }
};

pub const max_ngram = 8;
pub const max_seed_tokens: usize = 65_536;
const Key = [max_ngram]u32;
const CursorSrc = enum { none, seed, ctx };

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
};

/// Continuations backed by enough matching context (or an explicit OpenAI `prediction` seed);
/// uses O(1) cursor lock-on across consecutive copy rounds and falls silent after rejected runs.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    indexed: usize = 0,
    last_key: Key = undefined,
    seed: std.ArrayList(u32) = .empty,
    seed_index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    seed_indexed: bool = false,
    cursor_src: CursorSrc = .none,
    cursor_end: usize = 0,
    cursor_ctx_len: usize = 0,
    cursor_proposed: usize = 0,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0,
    last_match: i64 = 0,
    last_confident: bool = false,
    last_from_seed: bool = false,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        return .{ .gpa = gpa, .params = p };
    }

    pub fn deinit(s: *SuffixLookup) void {
        s.clearIndex();
        s.index.deinit(s.gpa);
        s.clearSeedIndex();
        s.seed_index.deinit(s.gpa);
        s.seed.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    /// Seed an explicit expected-output buffer (e.g. OpenAI `prediction`) for zero-cost copy drafting.
    /// Does not modify the model's prompt or KV cache; verified 0-bit exact against target logits.
    pub fn seedPrediction(s: *SuffixLookup, tokens: []const u32) !void {
        s.clearSeedIndex();
        s.seed.clearRetainingCapacity();
        s.seed_indexed = false;
        s.cursor_src = .none;
        const take = @min(tokens.len, max_seed_tokens);
        if (take > 0) try s.seed.appendSlice(s.gpa, tokens[0..take]);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn clearIndex(s: *SuffixLookup) void {
        var it = s.index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.index.clearRetainingCapacity();
    }

    fn clearSeedIndex(s: *SuffixLookup) void {
        var it = s.seed_index.valueIterator();
        while (it.next()) |list| list.deinit(s.gpa);
        s.seed_index.clearRetainingCapacity();
    }

    fn keyAt(s: *const SuffixLookup, buf: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], buf[end - n .. end]);
        return key;
    }

    const max_positions_per_key: usize = 64;

    fn indexSlice(s: *SuffixLookup, map: *std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)), buf: []const u32, from_pos: usize) !void {
        const n = s.params.ngram;
        if (buf.len < n) return;
        const max_run: usize = @intCast(@max(s.params.max_extension, 0) + @as(i64, @intCast(n)));
        var position = @max(from_pos, n - 1);
        var run_tok: u32 = if (position > 0) buf[position - 1] else 0;
        var run_len: usize = 0;
        while (position < buf.len) : (position += 1) {
            const tok = buf[position];
            if (tok == run_tok) {
                run_len += 1;
                // Skip interior positions of long identical-token runs (e.g. hundreds of image placeholders),
                // avoiding multi-hundred-thousand redundant map lookups and position list bloat.
                if (run_len > max_run) continue;
            } else {
                run_tok = tok;
                run_len = 1;
            }
            const got = try map.getOrPut(s.gpa, s.keyAt(buf, position + 1));
            if (!got.found_existing) got.value_ptr.* = .empty;
            const list = got.value_ptr;
            if (list.items.len >= max_positions_per_key) {
                const keep = max_positions_per_key / 2;
                std.mem.copyForwards(u32, list.items[0..keep], list.items[list.items.len - keep ..]);
                list.shrinkRetainingCapacity(keep);
            }
            try list.append(s.gpa, @intCast(position));
        }
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        try s.indexSlice(&s.index, context, s.indexed);
        s.indexed = context.len;
    }

    fn ensureSeedIndex(s: *SuffixLookup) !void {
        if (s.seed_indexed) return;
        try s.indexSlice(&s.seed_index, s.seed.items, 0);
        s.seed_indexed = true;
    }

    fn matchLengthBuf(s: *const SuffixLookup, buf: []const u32, end: usize, context: []const u32) i64 {
        const len: i64 = @intCast(context.len);
        const e: i64 = @intCast(end);
        var length: i64 = 0;
        const limit = @min(s.params.max_extension, @min(e, len));
        while (length < limit and buf[@intCast(e - 1 - length)] == context[@intCast(len - 1 - length)]) {
            length += 1;
        }
        return length;
    }

    /// O(1) continuation check at the locked cursor from the prior copy round.
    fn tryCursorLock(s: *const SuffixLookup, src: CursorSrc, buf: []const u32, context: []const u32, min_req: i64) ?struct { end: usize, length: i64 } {
        if (s.cursor_src != src or context.len < s.cursor_ctx_len) return null;
        const delta = context.len - s.cursor_ctx_len;
        if (delta > s.cursor_proposed + 1) return null;
        const new_end = s.cursor_end + delta;
        const upper = if (src == .ctx) context.len else buf.len;
        if (new_end < s.params.ngram or new_end >= upper) return null;
        const length = s.matchLengthBuf(buf, new_end, context);
        if (length < min_req) return null;
        return .{ .end = new_end, .length = length };
    }

    fn emitContinuation(s: *SuffixLookup, src: CursorSrc, buf: []const u32, from: usize, context_len: usize, match_len: i64, max_draft: i64) ![]const u32 {
        const from_seed = (src == .seed);
        const reported_match = if (from_seed) @max(match_len, s.params.confident_match) else match_len;
        s.last_from_seed = from_seed;
        s.last_match = reported_match;
        s.last_confident = reported_match >= s.params.confident_match;
        const to = @min(buf.len, from + @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, buf[from..to]);
        if (s.out.items.len > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(s.out.items.len);
            s.cursor_src = src;
            s.cursor_end = from;
            s.cursor_ctx_len = context_len;
            s.cursor_proposed = s.out.items.len;
        }
        return s.out.items;
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(s: *SuffixLookup, context: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        s.last_from_seed = false;
        if (max_draft <= 0 or context.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            s.cursor_src = .none;
            return s.out.items;
        }
        // the context changed underneath the index (a new request): rebuild it
        const changed = s.indexed > context.len or (s.indexed != 0 and !std.mem.eql(u32, &s.keyAt(context, s.indexed), &s.last_key));
        if (changed) {
            s.clearIndex();
            s.indexed = 0;
            s.cursor_src = .none;
        }

        // 1. Explicit OpenAI `prediction` seed (checked first; lower threshold n since user supplied it).
        const seed_min_rem: usize = if (max_draft >= 2) 2 else 1;
        if (s.seed.items.len >= n + seed_min_rem) {
            const seed_min: i64 = @intCast(n);
            if (s.tryCursorLock(.seed, s.seed.items, context, seed_min)) |hit| {
                if (hit.end + seed_min_rem <= s.seed.items.len) {
                    return s.emitContinuation(.seed, s.seed.items, hit.end, context.len, hit.length, max_draft);
                }
            }
            try s.ensureSeedIndex();
            if (s.seed_index.get(s.keyAt(context, context.len))) |list| {
                var best_end: i64 = -1;
                var best_len: i64 = 0;
                var i = list.items.len;
                while (i > 0) {
                    i -= 1;
                    const end = list.items[i] + 1;
                    if (end + seed_min_rem > s.seed.items.len) continue;
                    const length = s.matchLengthBuf(s.seed.items, end, context);
                    if (length > best_len) {
                        best_len = length;
                        best_end = end;
                        if (length >= s.params.max_extension) break;
                    }
                }
                if (best_end >= 0 and best_len >= seed_min) {
                    return s.emitContinuation(.seed, s.seed.items, @intCast(best_end), context.len, best_len, max_draft);
                }
            }
        }

        // 2. Prompt + emitted context index (O(1) cursor lock-on fast path, then n-gram suffix scan).
        try s.extend(context);
        s.last_key = s.keyAt(context, s.indexed);
        if (s.tryCursorLock(.ctx, context, context, s.params.min_match)) |hit| {
            return s.emitContinuation(.ctx, context, hit.end, context.len, hit.length, max_draft);
        }
        const positions = (s.index.get(s.keyAt(context, context.len)) orelse {
            s.cursor_src = .none;
            s.last_confident = false;
            s.last_match = 0;
            return s.out.items;
        }).items;
        if (positions.len == 0) {
            s.cursor_src = .none;
            return s.out.items;
        }
        var best_end: i64 = -1;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end = positions[i] + 1;
            if (end >= context.len) continue;
            const length = s.matchLengthBuf(context, end, context);
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        s.last_confident = false;
        s.last_match = best_len;
        if (best_end < 0 or best_len < s.params.min_match) {
            s.cursor_src = .none;
            return s.out.items;
        }
        return s.emitContinuation(.ctx, context, @intCast(best_end), context.len, best_len, max_draft);
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        if (accepted <= 0) s.cursor_src = .none;
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
            s.cursor_src = .none;
        }
    }
};

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "suffix lookup bounds identical-token placeholder runs without losing boundary matches" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 3 });
    defer s.deinit();
    var ctx: std.ArrayList(u32) = .empty;
    defer ctx.deinit(gpa);
    try ctx.appendNTimes(gpa, 99999, 2000);
    try ctx.appendSlice(gpa, &.{ 10, 20, 30, 40, 50, 99, 10, 20, 30 });
    const got = try s.propose(ctx.items, 3);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 99 }, got);
    const img_key = s.keyAt(ctx.items, 3);
    try std.testing.expect(s.index.get(img_key).?.items.len <= SuffixLookup.max_positions_per_key);
}

test "suffix lookup seeds OpenAI prediction and locks cursor across rounds" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer s.deinit();
    const pred = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
    try s.seedPrediction(&pred);
    // Round 1: context ends with 3 matching tokens from prediction (below min_match=6, accepted via seed).
    var ctx: std.ArrayList(u32) = .empty;
    defer ctx.deinit(gpa);
    try ctx.appendSlice(gpa, &.{ 1, 2, 3, 100, 101, 102 });
    const got1 = try s.propose(ctx.items, 3);
    try std.testing.expectEqualSlices(u32, &.{ 103, 104, 105 }, got1);
    try std.testing.expect(s.last_from_seed);
    try std.testing.expect(s.last_match >= s.params.confident_match);
    // Probe re-query at identical context.len must return the same continuation cleanly.
    const got1_again = try s.propose(ctx.items, 3);
    try std.testing.expectEqualSlices(u32, &.{ 103, 104, 105 }, got1_again);
    // Round 2: all 3 drafts accepted + 1 bonus token (106) -> cursor advances O(1) to 107..109.
    try s.observe(3, 3);
    try ctx.appendSlice(gpa, &.{ 103, 104, 105, 106 });
    const got2 = try s.propose(ctx.items, 4);
    try std.testing.expectEqualSlices(u32, &.{ 107, 108, 109 }, got2);
    try std.testing.expect(s.last_from_seed);
    // Divergence resets cursor on zero acceptance without crashing.
    try s.observe(3, 0);
    try std.testing.expectEqual(CursorSrc.none, s.cursor_src);
}

test "suffix lookup cursor lock-on continues context copy even past per-key cap" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4 });
    defer s.deinit();
    var ctx: std.ArrayList(u32) = .empty;
    defer ctx.deinit(gpa);
    // Seed an early unique block followed by >64 unrelated occurrences of the same 3-gram.
    try ctx.appendSlice(gpa, &.{ 70, 71, 72, 73, 74, 75, 76, 77, 78, 79 });
    for (0..80) |k| {
        try ctx.appendSlice(gpa, &.{ 72, 73, 74, @intCast(500 + k) });
    }
    try ctx.appendSlice(gpa, &.{ 70, 71, 72, 73 });
    const r1 = try s.propose(ctx.items, 3);
    try std.testing.expectEqualSlices(u32, &.{ 74, 75, 76 }, r1);
    try s.observe(3, 3);
    try ctx.appendSlice(gpa, &.{ 74, 75, 76 });
    // Now ending with (74, 75, 76) locks onto cursor even if earlier keys were crowded.
    const r2 = try s.propose(ctx.items, 3);
    try std.testing.expectEqualSlices(u32, &.{ 77, 78, 79 }, r2);
}
