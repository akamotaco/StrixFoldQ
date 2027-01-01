//! Shared helpers for decode rounds (`round.zig`), DSpark draft passes (`draft.zig`), and serving setup (`model.zig`):
//! 3-way feature scopes (`Scope3`), async L2 `Prefetcher` (caching `TF_DS_L2_PREFETCH_MIB` once at init),
//! pending-gather posting, FFN rotation specs, and fused routed+shared MoE decode dispatch.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const tri_aux = @import("tri_aux.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const ops_mod = @import("ops.zig");

const Engine = prompt.Engine;

/// Three-way rollout scope (`0` / `draft` / `1|all`) shared by `TF_DS_DECODE_FP16_GATHER` and `TF_DS_ATTN_SPLITS_PAR4`.
/// `.draft` keeps Target outputs 0-bit identical (`KLD = 0`).
pub const Scope3 = enum { off, draft, all };

/// Router cumulative-weight top-p expert pruning (`TF_DS_EXPERT_TOPP=0|draft|draft:P|P|all:P`).
/// `.draft` prunes only inside the 3-layer DSpark drafter (Target stays 100% 0-bit exact);
/// `.all` also prunes Target decode routing (for opt-in Mia-style turbo mode).
pub const ExpertTopP = struct {
    scope: Scope3 = .off,
    p: f32 = 0.0,

    pub const default_p: f32 = 0.85;

    pub fn activeFor(self: ExpertTopP, is_draft: bool) f32 {
        return switch (self.scope) {
            .off => 0.0,
            .draft => if (is_draft) self.p else 0.0,
            .all => self.p,
        };
    }
};

/// Parse `TF_DS_EXPERT_TOPP`: unset/`0`/`off` -> off; `draft` -> draft:0.85; `draft:P` -> draft:P;
/// `P` or `all:P` -> all:P (requires `0 < P < 1`).
pub fn parseExpertTopP(v: ?[]const u8) error{BadSetting}!ExpertTopP {
    const s = v orelse return .{};
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "0.0") or std.mem.eql(u8, s, "off")) return .{};
    if (std.mem.eql(u8, s, "draft")) return .{ .scope = .draft, .p = ExpertTopP.default_p };
    if (std.mem.startsWith(u8, s, "draft:")) {
        const p = parseTopPValue(s["draft:".len..]) orelse return error.BadSetting;
        return .{ .scope = .draft, .p = p };
    }
    const raw = if (std.mem.startsWith(u8, s, "all:")) s["all:".len..] else s;
    const p = parseTopPValue(raw) orelse return error.BadSetting;
    return .{ .scope = .all, .p = p };
}

fn parseTopPValue(s: []const u8) ?f32 {
    const f = std.fmt.parseFloat(f32, s) catch return null;
    if (!std.math.isFinite(f) or !(f > 0.0 and f < 1.0)) return null;
    return f;
}

/// Parse a `0` / `draft` / `1|all` environment variable (unset or empty -> `.off`).
pub fn parseScope3(v: ?[]const u8) error{BadSetting}!Scope3 {
    const s = v orelse return .off;
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "draft")) return .draft;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "all")) return .all;
    return error.BadSetting;
}

/// Parse a strict `0`/`1` environment variable (unset or empty -> `default`).
pub fn parseBoolEnv(v: ?[]const u8, default: bool) error{BadSetting}!bool {
    const s = v orelse return default;
    if (s.len == 0) return default;
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return error.BadSetting;
}

/// Look up an environment variable as a Zig slice (null when unset).
pub fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// Pending gathered partial from the previous sublayer (attention or MoE) waiting to be posted into `h`.
pub const PendingGather = struct { ptr: u64, f16: bool };

/// R rounded up to even so consecutive i64 rows start 16-byte aligned.
pub fn evenRows(r: usize) usize {
    return (r + 1) & ~@as(usize, 1);
}

/// A FITQ 2.0 native stream buffer or a dense BF16 weight (first byte and length) for L2 prefetch.
pub fn linearBytes(l: weights.Linear) [2]u64 {
    if (l.fitq) |fl| return .{ fl.streams, fl.stream_bytes };
    if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
    return .{ 0, 0 };
}

/// An mHC mix's weights `hc_*_fn`: fp32 `[24, hc * d]`.
pub fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// Whether Phase 3A FP16 decode/draft RDMA AllGather is enabled and supported for `R` rows.
pub fn canDecodeF16Gather(e: *const Engine, R: usize, is_draft: bool, has_probe: bool) bool {
    const on = switch (e.decode_fp16_gather) {
        .off => false,
        .draft => is_draft,
        .all => true,
    };
    if (!on or has_probe or e.world > 2) return false;
    const ax = e.t.aux orelse return false;
    return ax.hc_mix_dec != null and ax.hc_post != null and
        e.c.hidden == tri_aux.hc_d and R <= tri_aux.hc_dec_max_rows;
}

/// Post a pending FP32 or FP16 gathered partial directly into `h` at the end of a stretch/pass.
pub fn postPending(e: *const Engine, pending: ?PendingGather, h: u64, post: u64, comb: u64, R: usize) !void {
    const gp = pending orelse return;
    if (gp.f16) {
        try tri_basic.hcPostF16(e.t, gp.ptr, h, post, comb, h, e.world, R, e.c.hidden);
    } else {
        try tri_basic.hcPost(e.t, gp.ptr, h, post, comb, h, e.world, R, e.c.hidden);
    }
}

/// Build the Phase 2B fused `aux.hc_finish_dec_rot_q1` descriptor for MoE+shared input rotation.
pub fn buildFfnRot(fex_opt: ?weights.FitqExperts, fsc: fitq_experts.Scratch, d: usize, R: usize) ?tri_hc.FinishRot {
    const fex = fex_opt orelse return null;
    if (R >= fitq_experts.prefill_min_rows or fex.d != d or fex.gu_sign_in == 0 or R > fsc.cap) return null;
    return .{ .q1 = .{
        .sign_in = fex.gu_sign_in,
        .act_i8 = fsc.act_i8,
        .act_scale = fsc.act_scale,
        .act_sum = fsc.act_sum,
        .skip_out = false, // rowmmGate still reads BF16 x
    } };
}

/// Shared paced async L2 weight prefetcher (HIP-graph capturable) used by both `Round` and `Drafter`.
/// Caches global `TF_DS_L2_PREFETCH_MIB` and optional per-site budgets (`O`, `X`, `HEAD`, `DRAFT`) once at `enable()`.
pub const Prefetcher = struct {
    pub const default_budget: u64 = 16 << 20;

    s: ?gpu.Stream = null,
    fork: ?gpu.Event = null,
    join: ?gpu.Event = null,
    out: bool = false,
    budget_bytes: u64 = default_budget,
    o_bytes: u64 = default_budget,
    x_bytes: u64 = default_budget,
    head_bytes: u64 = default_budget,
    draft_bytes: u64 = default_budget,
    draft_ffn_bytes: u64 = 12 << 20,

    pub fn readBudgetEnv() u64 {
        return readMibEnv("TF_DS_L2_PREFETCH_MIB", default_budget);
    }

    pub fn readMibEnv(name: [*:0]const u8, fallback: u64) u64 {
        const raw = envSlice(name) orelse return fallback;
        if (raw.len == 0) return fallback;
        const mib = std.fmt.parseInt(u64, raw, 10) catch return fallback;
        const capped: u64 = @min(mib, @as(u64, 1024));
        return capped << 20;
    }

    pub fn enable(pf: *Prefetcher, e: *const Engine) !void {
        if (pf.s != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        var fork = try gpu.Event.init(e.d, false);
        errdefer fork.deinit();
        const join = try gpu.Event.init(e.d, false);
        pf.fork = fork;
        pf.join = join;
        pf.s = s;
        pf.out = false;
        const base = readBudgetEnv();
        pf.budget_bytes = base;
        pf.o_bytes = readMibEnv("TF_DS_L2_PREFETCH_O_MIB", base);
        pf.x_bytes = readMibEnv("TF_DS_L2_PREFETCH_X_MIB", base);
        pf.head_bytes = readMibEnv("TF_DS_L2_PREFETCH_HEAD_MIB", base);
        pf.draft_bytes = readMibEnv("TF_DS_L2_PREFETCH_DRAFT_MIB", base);
        pf.draft_ffn_bytes = readMibEnv("TF_DS_L2_PREFETCH_DRAFT_MIB", @min(@as(u64, 12 << 20), base));
    }

    pub fn deinit(pf: *Prefetcher) void {
        if (pf.fork) |*x| x.deinit();
        if (pf.join) |*x| x.deinit();
        if (pf.s) |*s| s.deinit();
        pf.fork = null;
        pf.join = null;
        pf.s = null;
        pf.out = false;
    }

    /// Issue one paced L2 prefetch launch capped at `cap_bytes` (0 disables; callers pass per-site or base budget).
    pub fn issue(pf: *Prefetcher, e: *const Engine, ranges: []const [2]u64, cap_bytes: u64) !void {
        const s = pf.s orelse return;
        const budget = cap_bytes;
        if (budget == 0) return;
        var a: ops_mod.Prefetch = .{};
        var left = budget;
        for (ranges) |r| {
            if (r[1] == 0 or a.n == 16 or left == 0) continue;
            const take = @min(r[1], left);
            a.ptr[@intCast(a.n)] = r[0];
            a.bytes[@intCast(a.n)] = take;
            a.n += 1;
            left -= take;
        }
        if (a.n == 0) return;
        try pf.fork.?.record(e.s);
        try s.wait(pf.fork.?);
        try e.ops.l2Prefetch(s, a);
        try pf.join.?.record(s);
        pf.out = true;
    }

    pub fn wait(pf: *Prefetcher, e: *const Engine) !void {
        if (!pf.out) return;
        try e.s.wait(pf.join.?);
        pf.out = false;
    }
};

/// Shared fused FITQ 2.0 routed + shared-expert decode path (with optional Phase 3A FP16 combine output).
/// Returns `.{ .ran = true, .used_f16 = ... }` when the fused shared+routed path ran, or `.{ .ran = false }` if
/// the caller should run the standalone routed + shared fallback.
pub fn tryDecodeMoeFused(
    e: *const Engine,
    fk: *const fitq_experts.Kernels,
    fex: weights.FitqExperts,
    fsc: fitq_experts.Scratch,
    fql_sc_opt: ?fitq_linear.Scratch,
    shared_opt: ?weights.SharedFfn,
    x: u64,
    pick: u64,
    mw: u64,
    slots_moe: usize,
    top_k: usize,
    shared_tmp_f32: u64,
    shared_tmp_ok: bool,
    out_f32: u64,
    out_f16: u64,
    R: usize,
    ffn_pre_rot: bool,
    route_done: bool,
    want_f16: bool,
) !struct { ran: bool, used_f16: bool } {
    const c = e.c;
    const sh = shared_opt orelse return .{ .ran = false, .used_f16 = false };
    const fql_sc = fql_sc_opt orelse return .{ .ran = false, .used_f16 = false };
    if (R >= fitq_experts.prefill_min_rows or (!ffn_pre_rot and fk.rot_in_route == null) or fk.combine_add == null or
        fex.gu_sign_in_hash == 0 or sh.w1.fitq == null or sh.w1.fitq.?.sign_in_hash != fex.gu_sign_in_hash or
        !fitq_linear.canFuseSharedSwiglu(e.fql, sh.w1, sh.w3, sh.w2, fql_sc, R))
    {
        return .{ .ran = false, .used_f16 = false };
    }
    const use_f16 = want_f16 and fk.combine_add_out_f16 != null and shared_tmp_ok;
    const moe_out = if (use_f16) out_f16 else out_f32;
    if (ffn_pre_rot) {
        if (!route_done) {
            try fitq_experts.decodeFq2RouteOnly(fk, e.s, fex, fsc, x, c.hidden, pick, mw, slots_moe, moe_out, c.hidden, R, top_k, c.swiglu_limit);
        }
    } else {
        try fitq_experts.decodeFq2Prep(fk, e.s, fex, fsc, x, c.hidden, pick, mw, slots_moe, moe_out, c.hidden, R, top_k, c.swiglu_limit);
    }
    const sh_out = if (use_f16) shared_tmp_f32 else moe_out;
    try fitq_linear.sharedSwigluFusedWithIn(e.fql.?, e.s, sh.w1, sh.w3, sh.w2, fql_sc, .{
        .act_i8 = fsc.act_i8,
        .act_scale = fsc.act_scale,
        .act_sum = fsc.act_sum,
    }, sh_out, c.hidden, R, c.swiglu_limit, false);
    if (use_f16) {
        try fitq_experts.decodeFq2RunPreppedF16(fk, e.s, fex, fsc, shared_tmp_f32, c.hidden, pick, mw, slots_moe, moe_out, c.hidden, R, top_k, c.swiglu_limit, true);
    } else {
        try fitq_experts.decodeFq2RunPrepped(fk, e.s, fex, fsc, x, c.hidden, pick, mw, slots_moe, moe_out, c.hidden, R, top_k, c.swiglu_limit, true);
    }
    return .{ .ran = true, .used_f16 = use_f16 };
}

/// Bounded LRU map for captured HIP/CUDA graph executables (`round.Graphs` and `draft.PassGraphs`).
/// In ROCm 10.1, multi-stream captured `hipGraphExec` instances (e.g., `L2_PREFETCH=1` + segment scheduling)
/// pin ~8 MiB of `mem_info_preempt_used` slabs per cached graph; evicting cold graphs after stream sync
/// bounds memory permanently while keeping hot decode widths/buckets resident. `max_entries == 0` is unbounded.
pub fn LruExecMap(comptime KeyType: type, comptime MetaType: type, comptime ExecType: type) type {
    return struct {
        pub const Slot = struct {
            exec: ExecType,
            meta: MetaType,
            last_used: u64,
        };

        map: std.AutoHashMapUnmanaged(KeyType, Slot) = .empty,
        use_tick: u64 = 0,
        evicted: u64 = 0,

        pub fn count(self: *const @This()) usize {
            return self.map.count();
        }

        pub fn deinit(self: *@This(), gpa: std.mem.Allocator) void {
            var it = self.map.valueIterator();
            while (it.next()) |slot| slot.exec.deinit();
            self.map.deinit(gpa);
            self.* = .{};
        }

        pub fn getHit(self: *@This(), key: KeyType) ?*Slot {
            const slot = self.map.getPtr(key) orelse return null;
            self.use_tick += 1;
            slot.last_used = self.use_tick;
            return slot;
        }

        pub fn put(
            self: *@This(),
            gpa: std.mem.Allocator,
            max_entries: usize,
            key: KeyType,
            exec: ExecType,
            meta: MetaType,
            sync_ctx: anytype,
            comptime sync_fn: fn (@TypeOf(sync_ctx)) anyerror!void,
        ) !void {
            if (self.map.getPtr(key)) |existing| {
                try sync_fn(sync_ctx);
                existing.exec.deinit();
                self.use_tick += 1;
                existing.* = .{ .exec = exec, .meta = meta, .last_used = self.use_tick };
                return;
            }
            if (max_entries > 0 and self.map.count() >= max_entries) {
                // Synchronize the GPU stream once before destroying any evicted graph exec so no in-flight launch is freed.
                try sync_fn(sync_ctx);
                while (self.map.count() >= max_entries) {
                    var victim_key: KeyType = undefined;
                    var victim_tick: u64 = std.math.maxInt(u64);
                    var found = false;
                    var it = self.map.iterator();
                    while (it.next()) |kv| {
                        if (!found or kv.value_ptr.last_used < victim_tick) {
                            found = true;
                            victim_key = kv.key_ptr.*;
                            victim_tick = kv.value_ptr.last_used;
                        }
                    }
                    if (!found) break;
                    var removed = self.map.fetchRemove(victim_key).?.value;
                    removed.exec.deinit();
                    self.evicted += 1;
                }
                self.use_tick += 1;
                self.map.putAssumeCapacity(key, .{ .exec = exec, .meta = meta, .last_used = self.use_tick });
                return;
            }
            try self.map.ensureUnusedCapacity(gpa, 1);
            self.use_tick += 1;
            self.map.putAssumeCapacity(key, .{ .exec = exec, .meta = meta, .last_used = self.use_tick });
        }
    };
}

test "Scope3 and parseBoolEnv parse valid and reject invalid settings" {
    try std.testing.expectEqual(Scope3.off, try parseScope3(null));
    try std.testing.expectEqual(Scope3.off, try parseScope3(""));
    try std.testing.expectEqual(Scope3.off, try parseScope3("0"));
    try std.testing.expectEqual(Scope3.draft, try parseScope3("draft"));
    try std.testing.expectEqual(Scope3.all, try parseScope3("1"));
    try std.testing.expectEqual(Scope3.all, try parseScope3("all"));
    try std.testing.expectError(error.BadSetting, parseScope3("2"));
    try std.testing.expectEqual(true, try parseBoolEnv(null, true));
    try std.testing.expectEqual(false, try parseBoolEnv("", false));
    try std.testing.expectEqual(true, try parseBoolEnv("1", false));
    try std.testing.expectEqual(false, try parseBoolEnv("0", true));
    try std.testing.expectError(error.BadSetting, parseBoolEnv("yes", false));
    try std.testing.expectEqual(@as(usize, 6), evenRows(5));
    try std.testing.expectEqual(@as(usize, 6), evenRows(6));
}

test "LruExecMap evicts least-recently-used exec strictly after stream sync and supports unbounded cap=0" {
    const Log = struct {
        events: [16]i32 = @splat(0),
        len: usize = 0,
        fail_sync: bool = false,
        fn push(self: *@This(), code: i32) void {
            self.events[self.len] = code;
            self.len += 1;
        }
    };
    const MockExec = struct {
        id: i32,
        log: *Log,
        pub fn deinit(self: *@This()) void {
            self.log.push(self.id);
        }
    };
    const syncFn = struct {
        fn sync(l: *Log) anyerror!void {
            if (l.fail_sync) return error.GpuFailed;
            l.push(-1); // marker for stream sync
        }
    }.sync;

    const gpa = std.testing.allocator;
    // 1) Bounded LRU (cap=3): hit refreshes recency; sync precedes deinit on eviction.
    {
        var log: Log = .{};
        var m: LruExecMap(u32, u32, MockExec) = .{};
        try m.put(gpa, 3, 10, .{ .id = 10, .log = &log }, 100, &log, syncFn);
        try m.put(gpa, 3, 20, .{ .id = 20, .log = &log }, 200, &log, syncFn);
        try m.put(gpa, 3, 30, .{ .id = 30, .log = &log }, 300, &log, syncFn);
        try std.testing.expectEqual(@as(usize, 0), log.len); // no sync or eviction below cap

        // Touch key 10 so key 20 becomes LRU.
        try std.testing.expectEqual(@as(u32, 100), m.getHit(10).?.meta);
        try m.put(gpa, 3, 40, .{ .id = 40, .log = &log }, 400, &log, syncFn);
        try std.testing.expectEqual(@as(usize, 3), m.count());
        try std.testing.expectEqual(@as(u64, 1), m.evicted);
        try std.testing.expect(m.getHit(20) == null);
        try std.testing.expect(m.getHit(10) != null);
        try std.testing.expect(m.getHit(30) != null);
        try std.testing.expect(m.getHit(40) != null);
        // Exact order: sync (-1) strictly before deinit(20).
        try std.testing.expectEqual(@as(usize, 2), log.len);
        try std.testing.expectEqual(@as(i32, -1), log.events[0]);
        try std.testing.expectEqual(@as(i32, 20), log.events[1]);

        // Sync failure leaves map intact and evicts nothing.
        log.fail_sync = true;
        try std.testing.expectError(error.GpuFailed, m.put(gpa, 3, 50, .{ .id = 50, .log = &log }, 500, &log, syncFn));
        try std.testing.expectEqual(@as(usize, 3), m.count());
        try std.testing.expectEqual(@as(u64, 1), m.evicted);

        // deinit destroys the 3 remaining execs once each.
        m.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 5), log.len);
        try std.testing.expectEqual(@as(usize, 0), m.count());
    }
    // 2) Unbounded (cap=0): never syncs or evicts.
    {
        var log: Log = .{};
        var m: LruExecMap(u32, void, MockExec) = .{};
        for (1..7) |i| {
            try m.put(gpa, 0, @intCast(i), .{ .id = @intCast(i), .log = &log }, {}, &log, syncFn);
        }
        try std.testing.expectEqual(@as(usize, 6), m.count());
        try std.testing.expectEqual(@as(u64, 0), m.evicted);
        try std.testing.expectEqual(@as(usize, 0), log.len);
        m.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 6), log.len);
    }
}

test "parseExpertTopP enforces scopes, 0-bit exact Target on draft, and valid bounds" {
    const off = try parseExpertTopP(null);
    try std.testing.expectEqual(Scope3.off, off.scope);
    try std.testing.expectEqual(@as(f32, 0.0), off.activeFor(false));
    try std.testing.expectEqual(@as(f32, 0.0), off.activeFor(true));

    try std.testing.expectEqual(Scope3.off, (try parseExpertTopP("0")).scope);
    try std.testing.expectEqual(Scope3.off, (try parseExpertTopP("off")).scope);

    const dr = try parseExpertTopP("draft");
    try std.testing.expectEqual(Scope3.draft, dr.scope);
    try std.testing.expectEqual(@as(f32, 0.0), dr.activeFor(false)); // Target strictly 0-bit exact
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), dr.activeFor(true), 1e-6);

    const dr80 = try parseExpertTopP("draft:0.80");
    try std.testing.expectEqual(Scope3.draft, dr80.scope);
    try std.testing.expectEqual(@as(f32, 0.0), dr80.activeFor(false));
    try std.testing.expectApproxEqAbs(@as(f32, 0.80), dr80.activeFor(true), 1e-6);

    const all85 = try parseExpertTopP("0.85");
    try std.testing.expectEqual(Scope3.all, all85.scope);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), all85.activeFor(false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.85), all85.activeFor(true), 1e-6);

    const all82 = try parseExpertTopP("all:0.82");
    try std.testing.expectEqual(Scope3.all, all82.scope);
    try std.testing.expectApproxEqAbs(@as(f32, 0.82), all82.activeFor(false), 1e-6);

    try std.testing.expectError(error.BadSetting, parseExpertTopP("1.0"));
    try std.testing.expectError(error.BadSetting, parseExpertTopP("-0.5"));
    try std.testing.expectError(error.BadSetting, parseExpertTopP("draft:1.2"));
    try std.testing.expectError(error.BadSetting, parseExpertTopP("bogus"));
}
