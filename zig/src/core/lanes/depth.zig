//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");

pub const Constants = struct {
    depth_rate: f64 = 0.15, // weight of the newest round in a depth's acceptance
    depth_probe_every: u64 = 8, // rounds between probes one depth deeper
    cost_rate: f64 = 0.2, // weight of the newest round in a depth's measured time
    plain_margin: f64 = 1.05, // a drafted depth must beat plain rounds' tokens a ms by this much
    plain_wait_most: u64 = 128, // plain rounds between probes at most
    draft_slack: i64 = 2, // drafts a stream offers past what its last shared round granted it
    q_decay: bool = true, // relax stale unobserved tail EMAs toward live geometric extrapolation (0-bit exact)
};

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    age: []u32,
    rounds: u64 = 0,
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        gpa.free(st.age);
        if (st.ms) |*t| t.deinit(gpa);
    }
};

/// What the rule reads of a stream when it decides.
pub const Who = struct {
    state: *?State,
    draft_room: i64,
    finished: bool,
    forced: bool,
    granted: ?u32 = null,
    stream: ?*anyopaque = null,
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

pub const Overhead = struct { streams: u32, ms: f64 };

pub const Rule = struct {
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    family_costs: *const Table,
    shared_costs: *const Table,
    mtp_step_ms: f64,
    plain_guard: bool,
    node_probabilities: bool,
    skip_draft_on_copy: bool = false,
    batch_rows: u32,
    round_ms: Table = .{}, // a round's wall time by drafts, shared by every stream
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams (insertion order)

    pub fn deinit(r: *Rule) void {
        r.round_ms.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            const p = try r.gpa.dupe(f64, r.prior[0..n]);
            errdefer r.gpa.free(p);
            const age = try r.gpa.alloc(u32, n);
            @memset(age, 0);
            who.state.* = .{ .p = p, .age = age };
        }
        return who.state.*.?.p;
    }

    /// Effective conditional acceptance at position `at` given live `prev_eff` (relaxes stale unobserved tail EMAs).
    pub fn effectiveRate(r: *const Rule, st: *const State, at: usize, prev_eff: f64) f64 {
        const idx = @min(at, st.p.len - 1);
        const raw = st.p[idx];
        if (!r.k.q_decay or at == 0 or idx >= st.age.len or st.age[idx] == 0) return raw;
        const extrap = std.math.clamp(prev_eff * 0.90, 0.05, 0.98);
        const w_fresh = std.math.pow(f64, 0.70, @as(f64, @floatFromInt(st.age[idx])));
        return w_fresh * raw + (1.0 - w_fresh) * extrap;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    /// Unobserved deeper positions age so stale prose EMAs relax smoothly when transitioning into high-hit bursts.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const st = &who.state.*.?;
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var tried: usize = 0;
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            p[at] += r.k.depth_rate * (hit - p[at]);
            st.age[at] = 0;
            tried = at + 1;
        }
        for (tried..st.age.len) |u| {
            if (st.age[u] < 32) st.age[u] += 1;
        }
    }

    /// Round times by depth: the stream's own under `plain_guard` (its sampling sets a row's host work), else shared.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard) return &r.round_ms;
        _ = try r.rates(w);
        const st = &w.state.*.?;
        if (st.ms == null) st.ms = .{};
        return &st.ms.?;
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        const forward = r.family_costs.get(drafts + 1) orelse return null;
        var modeled = forward + r.mtp_step_ms * @as(f64, @floatFromInt(drafts));
        if (r.plain_guard) {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            var least: ?f64 = null;
            for (table.slots, 0..) |slot, d| {
                const ms = slot orelse continue;
                const fc = r.family_costs.get(@intCast(d + 1)) orelse continue;
                const beyond = (ms - fc - r.mtp_step_ms * @as(f64, @floatFromInt(d))) / @as(f64, @floatFromInt(d + 1));
                least = if (least) |l| (if (beyond < l) beyond else l) else beyond;
            }
            const floor = least orelse 0.0;
            modeled += @as(f64, @floatFromInt(drafts + 1)) * (if (floor > 0.0) floor else 0.0);
        }
        return modeled;
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), @max(0, who.draft_room - 1));
        if (most <= 0) return 0;
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else 3;
            return @max(1, @min(most, want));
        }
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        if (r.plain_guard) {
            if (try r.roundCost(0, who)) |plain| {
                if (plain != 0.0) { // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = r.k.plain_margin / plain;
                }
            }
        }
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var prev_eff: f64 = p[0];
        const st_ptr = &who.state.*.?;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.roundCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            const eff = r.effectiveRate(st_ptr, at, prev_eff);
            prev_eff = eff;
            run *= eff;
            expected += run;
            if (expected / cost > best_rate) {
                best = d;
                best_rate = expected / cost;
            }
        }
        const st = st_ptr;
        st.rounds += 1;
        if (best == 0) return @intFromBool(r.probePlain(st));
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        if (best < most and st.rounds % r.k.depth_probe_every == 0) best += 1;
        return best;
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    fn probePlain(r: *Rule, st: *State) bool {
        st.plain = (st.plain orelse 0) + 1;
        const wait = st.wait orelse r.k.depth_probe_every;
        if (st.plain.? < wait) return false;
        st.plain = 0;
        st.wait = @min(2 * wait, r.k.plain_wait_most);
        return true;
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 with a copy ahead).
    /// With `node_probabilities` enabled, shrink lone streams only when `granted <= 1` (low-acceptance prose)
    /// so high-hit code bursts (`granted >= 2`) never cap a 5-hit run while prose still activates compaction.
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        const d: i64 = if (who.finished) 0 else if (budget) |b| b else if (r.node_probabilities) blk: {
            const cap: i64 = @min(@as(i64, r.most_drafts), @max(0, who.draft_room - 1));
            const granted: i64 = if (who.granted) |g| g else r.most_drafts;
            break :blk if (granted <= 1) @min(cap, granted + r.k.draft_slack) else cap;
        } else try r.depth(who.*);
        if (who.forced) return 0;
        if (d != 0 and probe.copy(probe.ptr, who)) return if (r.skip_draft_on_copy) 0 else 1;
        return d;
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, out: []i64) !void {
        if (r.node_probabilities) {
            for (whos, out) |*w, *o| {
                const base_d: i64 = if (w.finished) 0 else @min(@as(i64, r.most_drafts), @max(0, w.draft_room - 1));
                const granted: i64 = if (w.granted) |g| g else r.most_drafts;
                const d = @min(base_d, granted + r.k.draft_slack);
                const copy_d: i64 = if (r.skip_draft_on_copy) 0 else 1;
                o.* = if (w.forced) 0 else if (d != 0 and probe.copy(probe.ptr, w)) copy_d else d;
            }
            return;
        }
        const most = try r.gpa.alloc(i64, whos.len);
        defer r.gpa.free(most);
        const probs = try r.gpa.alloc([]f64, whos.len);
        defer r.gpa.free(probs);
        var made: usize = 0;
        defer for (probs[0..made]) |p| r.gpa.free(p);
        for (whos, most, probs) |w, *m, *p| {
            m.* = @min(@as(i64, r.most_drafts), @max(1, w.draft_room - 1));
            p.* = try alloc.chainProbabilities(r.gpa, try r.rates(w), @intCast(m.*));
            made += 1;
        }
        const ones = try r.gpa.alloc(u32, whos.len);
        defer r.gpa.free(ones);
        @memset(ones, 1);
        const counts = try alloc.allocate(r.gpa, ones, probs, r.shared_costs, r.overheadMs(whos.len), @max(whos.len, r.batch_rows));
        defer r.gpa.free(counts);
        if (r.plain_guard) {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (whos, counts) |w, *c| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c.* != 0) {
                    st.plain = 0;
                    st.wait = r.k.depth_probe_every;
                } else c.* = @intFromBool(r.probePlain(st));
            }
            for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @as(i64, c)), probe);
            return;
        }
        for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @max(1, @as(i64, c))), probe);
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overheadMs(r: *const Rule, streams: usize) f64 {
        if (r.overhead.items.len == 0) return 8.0;
        var best = r.overhead.items[0];
        for (r.overhead.items[1..]) |o| {
            if (distance(o.streams, streams) < distance(best.streams, streams)) best = o;
        }
        return best.ms;
    }

    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64) !void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        const extra = if (ms - forward > 0.0) ms - forward else 0.0;
        for (r.overhead.items) |*o| {
            if (o.streams == streams) {
                o.ms = o.ms + 0.2 * (extra - o.ms);
                return;
            }
        }
        try r.overhead.append(r.gpa, .{ .streams = streams, .ms = extra });
    }
};

fn distance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

test "depth picks the most tokens a ms and probes deeper" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..5) |w| try fc.put(gpa, @intCast(w), 5.0 + @as(f64, @floatFromInt(w)));
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.9, 0.9 }, .most_drafts = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = false, .node_probabilities = false, .batch_rows = 8 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
}

test "q_decay relaxes stale unobserved tail EMAs toward live acceptance" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.8, 0.2, 0.2 }, .most_drafts = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = false, .node_probabilities = false, .batch_rows = 8 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    // Stream observes 10 consecutive rounds of depth-1 acceptance (p[0] rises while p[1..2] go unobserved and age).
    for (0..10) |_| try rule.observeDepth(who, 1, 1);
    const s = &st.?;
    try std.testing.expectEqual(@as(u32, 0), s.age[0]);
    try std.testing.expectEqual(@as(u32, 10), s.age[1]);
    try std.testing.expect(s.p[1] == 0.2); // raw EMA untouched
    const eff1 = rule.effectiveRate(s, 1, s.p[0]);
    try std.testing.expect(eff1 > 0.70); // relaxed smoothly toward live extrapolation (~0.87 * 0.90)
}

test "skip_draft_on_copy suppresses neural draft pass when a copy round is queued next" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    const shared: Table = .{};
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    var who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    var dummy: u8 = 0;
    const yes_copy: Probe = .{ .ptr = &dummy, .copy = struct {
        fn f(_: *anyopaque, _: *const Who) bool {
            return true;
        }
    }.f };
    var r_keep: Rule = .{ .gpa = gpa, .prior = &.{ 0.8, 0.7 }, .most_drafts = 5, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 3.0, .plain_guard = false, .node_probabilities = true, .skip_draft_on_copy = false, .batch_rows = 16 };
    defer r_keep.deinit();
    var r_skip: Rule = .{ .gpa = gpa, .prior = &.{ 0.8, 0.7 }, .most_drafts = 5, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 3.0, .plain_guard = false, .node_probabilities = true, .skip_draft_on_copy = true, .batch_rows = 16 };
    defer r_skip.deinit();
    try std.testing.expectEqual(@as(i64, 1), try r_keep.headDepth(&who, null, yes_copy));
    try std.testing.expectEqual(@as(i64, 0), try r_skip.headDepth(&who, null, yes_copy));
    var whos = [_]Who{who};
    var out = [_]i64{-1};
    try r_keep.budgets(&whos, yes_copy, &out);
    try std.testing.expectEqual(@as(i64, 1), out[0]);
    try r_skip.budgets(&whos, yes_copy, &out);
    try std.testing.expectEqual(@as(i64, 0), out[0]);
}
