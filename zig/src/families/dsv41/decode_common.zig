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
/// Caches `TF_DS_L2_PREFETCH_MIB` once at `init` instead of calling `getenv`+`parseInt` in the hot loop.
pub const Prefetcher = struct {
    pub const default_budget: u64 = 16 << 20;

    s: ?gpu.Stream = null,
    fork: ?gpu.Event = null,
    join: ?gpu.Event = null,
    out: bool = false,
    budget_bytes: u64 = default_budget,

    pub fn readBudgetEnv() u64 {
        const raw = envSlice("TF_DS_L2_PREFETCH_MIB") orelse return default_budget;
        const mib = std.fmt.parseInt(u64, raw, 10) catch return default_budget;
        return mib << 20;
    }

    pub fn enable(pf: *Prefetcher, e: *const Engine) !void {
        if (pf.s != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        pf.fork = try gpu.Event.init(e.d, false);
        pf.join = try gpu.Event.init(e.d, false);
        pf.s = s;
        pf.out = false;
        pf.budget_bytes = readBudgetEnv();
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

    /// Issue one paced L2 prefetch launch capped at `min(cap_bytes, pf.budget_bytes)` (0 disables).
    pub fn issue(pf: *Prefetcher, e: *const Engine, ranges: []const [2]u64, cap_bytes: u64) !void {
        const s = pf.s orelse return;
        const budget = @min(cap_bytes, pf.budget_bytes);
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
