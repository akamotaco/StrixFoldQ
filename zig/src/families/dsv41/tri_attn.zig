//! kernels.py's sparse attention and packed FP4 rows: sparse_attn (the split keys and their merge, the merge with the
//! inverse RoPE and wo_a's input rotation, or one pass for prompt chunks), fp4_store and fp4_qd_p2, as Python launches them.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;

/// kernels.ATTN_SPLITS: the key splits of a decode / verify window's rows.
pub const attn_splits = 8;

/// Phase 3B (TF_DS_ATTN_SPLITS_PAR4=0|draft|1): halve decode/draft attention splits (8 -> 4) when `rows >= par4_min_rows`
/// (40..96 WGs saturate all 40 CUs while cutting `po` FP32 partial DRAM traffic 2x: -336 MB/round @ R=16).
/// `.draft` applies only to the DSpark drafter (0-bit exact Target, KLD = 0); `.all` applies to Target + Draft.
pub const Par4Splits = enum { off, draft, all };
pub var attn_splits_par4: Par4Splits = .off;
pub const par4_min_rows: usize = 10;

pub fn decodeSplits(rows: usize, is_draft: bool) usize {
    const on = switch (attn_splits_par4) {
        .off => false,
        .draft => is_draft,
        .all => true,
    };
    return if (on and rows >= par4_min_rows) 4 else attn_splits;
}

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn cb(name: []const u8, v: bool) aot.Const {
    return aot.ci(name, @intFromBool(v));
}

/// sparse_attn's compressed keys: none, bf16 rows [N, HD], or a packed FP4 pair (codes u8 [N, HD/2], scales u8 [N, HD/16]).
pub const Comp = union(enum) { none, bf16: u64, fp4: struct { codes: u64, scales: u64 } };

/// A split call's partials (rows <= decode_rows; Python allocates them): pm, pl fp32 [R * H * 8], po fp32 [R * H * 8 * HD].
pub const Parts = struct { pm: u64, pl: u64, po: u64 };

/// Pack D1: fused prefill sparse attention -> inv-RoPE + FITQ 2.0 Block-128 A8 quant output descriptor.
pub const Rot1024Out = struct {
    cos_t: u64,
    sin_t: u64,
    sign_in: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    rd: usize,
};

/// Whether `sparseAttn` will dispatch `aux.sparse_attn_rot_b128` for the given prefill attention shape (FITQ 2.0).
pub fn canFuseAttnRotB128(t: Tri, rows: usize, h: usize, hd: usize, window: usize, n_idx: usize, one_split: bool, rd: usize) bool {
    const ax = t.aux orelse return false;
    if (ax.attn_rot_b128 == null) return false;
    const final = rows > tri.decode_rows or one_split;
    if (!final) return false;
    const padded_idx = if (n_idx > 0) (n_idx + 15) / 16 * 16 else 0;
    return h == tri_aux.attn_heads and hd == tri_aux.attn_hd and window == tri_aux.attn_window and
        padded_idx <= tri_aux.attn_max_idx and rd > 0 and rd <= 512 and (rd & 7) == 0;
}

/// sparse_attn's arguments, Python's keyword defaults as field defaults.
pub const Attn = struct {
    /// q [rows, h, hd] bf16; out the same shape (Python: empty_like(q) when not given)
    q: u64,
    out: u64,
    rows: usize,
    h: usize,
    hd: usize,
    /// sink fp32 [h]
    sink: u64,
    /// the window keys bf16 [wsrc_rows, hd]: a ring (slot = position % ring size) or rows from position wlo[0] (int64 [1])
    wsrc: u64,
    wsrc_rows: usize,
    wlo: u64,
    ring: bool,
    comp: Comp = .none,
    /// int64 [rows, n_idx] (-1 = none; n_idx 0: no idx); prompt chunks read rows of n_idx rounded up to 16, -1 past n_idx
    idx: u64 = 0,
    n_idx: usize = 0,
    /// pos int64 [rows]
    pos: u64,
    /// Python's float as Triton passes it: rounded to fp32 (hd ** -0.5: 0x3d3504f3)
    scale: f32,
    window: usize,
    /// per-row ring / compressed row bases, int64 [rows] (concurrent rounds and batched drafts: rings only)
    wbase: ?u64 = null,
    cbase: ?u64 = null,
    /// a pool's ring size (0: none, wsrc's rows)
    ring_rows: usize = 0,
    /// unused by prompt chunks (rows > decode_rows): one split writes out directly
    parts: Parts = .{ .pm = 0, .pl = 0, .po = 0 },
    /// a small prompt chunk run as a large one (one split, out directly: the prompt chunks' variant)
    one_split: bool = false,
    /// skip the post-split merge launch (used when FITQ fuses merge + inverse RoPE + rot_q_1024)
    skip_merge: bool = false,
    /// Maximum rows eligible for multi-split attention when `parts` is supplied (0 defaults to `tri.decode_rows` = 16;
    /// DSpark drafter passes `tri_aux.rowmm_max_rows` = 24 so Par4 R=20 stays 4-split = 80 WGs across 40 CUs).
    split_max_rows: usize = 0,
    /// True when invoked from DSpark drafter (allows `attn_splits_par4 = .draft` with 0-bit exact Target).
    is_draft: bool = false,
    /// Pack D1: fuse inv-RoPE + FITQ t4 rot_in=1024 A8 quant into one-pass prefill sparse attention epilogue.
    rot1024: ?Rot1024Out = null,
};

/// sparse_attn: q -> out (o [R, H, HD]); window keys from wsrc, compressed keys comp[idx[r, j]].
pub fn sparseAttn(t: Tri, a: Attn) !void {
    const hb = 16;
    const bn = 32;
    const has = a.comp != .none and a.n_idx > 0;
    const pack = has and a.comp == .fp4;
    const codes: u64 = if (!has) a.wsrc else switch (a.comp) {
        .none => unreachable,
        .bf16 => |k| k,
        .fp4 => |k| k.codes,
    };
    const csc: u64 = if (pack) a.comp.fp4.scales else a.wsrc;
    const ct: []const u8 = if (pack) "*u8" else "*bf16";
    var n_idx: usize = if (has) a.n_idx else 0;
    const split_max: usize = if (a.split_max_rows != 0) a.split_max_rows else tri.decode_rows;
    const sp: usize = if (a.rows <= split_max and !a.one_split) decodeSplits(a.rows, a.is_draft) else 1;
    const groups = a.h / hb;
    const final = sp == 1;
    var picks: usize = if (has) tri.cdiv(n_idx, bn) else 0;
    if (final and picks > 0) {
        // prompt chunks: the pick list padded with -1 to a multiple of 16 entries, the pick blocks to a power of two
        n_idx = (n_idx + 15) / 16 * 16;
        picks = tri.pow2(picks);
    }
    const nblk = a.window / bn + picks;
    const ring_size: usize = if (a.ring) (if (a.ring_rows != 0) a.ring_rows else a.wsrc_rows) else 16;
    const pp: Parts = if (final) .{ .pm = a.out, .pl = a.out, .po = a.out } else a.parts;
    const pt: []const u8 = if (final) "*bf16" else "*fp32";
    const based = a.wbase != null;
    if (based and !a.ring) return error.BasesNeedRing;
    const rbase = a.wbase orelse a.pos;
    const cbase = if (based) a.cbase orelse a.wbase.? else a.pos;
    // switch "attn_pf" (on in the served build): a split's window keys into L2 before its PDL wait
    const wpf = a.ring and !final;
    const hip = if (t.aux) |x| x.attn else null;
    if (final) if (a.rot1024) |rot| if (t.aux) |x| if (x.attn_rot_b128) |f| if (a.h == tri_aux.attn_heads and a.hd == tri_aux.attn_hd and a.window == tri_aux.attn_window and n_idx <= tri_aux.attn_max_idx and rot.rd > 0 and rot.rd <= 512 and (rot.rd & 7) == 0) {
        const flags = @as(i32, @intFromBool(a.ring)) | @as(i32, @intFromBool(has)) << 1 | @as(i32, @intFromBool(pack)) << 2 |
            @as(i32, 1) << 3 | @as(i32, @intFromBool(based)) << 4;
        return t.runHip("aux.sparse_attn_rot_b128", f, .{ u(a.rows), 1, 1 }, tri_aux.AttnRot1024Args{
            .q = a.q, .wsrc = a.wsrc, .wlo = a.wlo, .comp = codes, .csc = csc, .idx = if (has) a.idx else a.pos, .pos = a.pos,
            .sink = a.sink, .rbase = rbase, .cbase = cbase,
            .cos_t = rot.cos_t, .sin_t = rot.sin_t, .sign_in = rot.sign_in,
            .act_i8 = rot.act_i8, .act_scale = rot.act_scale, .act_sum = rot.act_sum,
            .ring_size = @intCast(ring_size), .n_idx = @intCast(n_idx), .rows = @intCast(a.rows), .heads = @intCast(a.h),
            .win = @intCast(a.window), .rd = @intCast(rot.rd), .flags = flags, .scale = a.scale,
        });
    };
    if (hip != null and a.h == tri_aux.attn_heads and a.hd == tri_aux.attn_hd and a.window == tri_aux.attn_window and n_idx <= tri_aux.attn_max_idx) {
        // aux.sparse_attn: the same keys (and picks list) in one pass, or the same split partials for the merge below
        const flags = @as(i32, @intFromBool(a.ring)) | @as(i32, @intFromBool(has)) << 1 | @as(i32, @intFromBool(pack)) << 2 |
            @as(i32, @intFromBool(final)) << 3 | @as(i32, @intFromBool(based)) << 4;
        try t.runHip("aux.sparse_attn", hip.?, .{ u(a.rows), 1, u(sp) }, tri_aux.AttnArgs{
            .q = a.q, .wsrc = a.wsrc, .wlo = a.wlo, .comp = codes, .csc = csc, .idx = if (has) a.idx else a.pos, .pos = a.pos,
            .pm = pp.pm, .pl = pp.pl, .po = pp.po, .sink = a.sink, .out = a.out, .rbase = rbase, .cbase = cbase,
            .ring_size = @intCast(ring_size), .n_idx = @intCast(n_idx), .rows = @intCast(a.rows), .heads = @intCast(a.h),
            .win = @intCast(a.window), .splits = @intCast(sp), .flags = flags, .scale = a.scale,
        });
    } else try t.run("_sparse_attn_part", .{ u(a.rows), u(groups), u(sp) }, &.{
        p("Q", "*bf16", a.q),              p("WSRC", "*bf16", a.wsrc),                  p("WLO", "*i64", a.wlo),    p("COMP", ct, codes),
        p("CSC", ct, csc),                 p("IDX", "*i64", if (has) a.idx else a.pos), p("POS", "*i64", a.pos),    p("PM", pt, pp.pm),
        p("PL", pt, pp.pl),                p("PO", pt, pp.po),                          p("SINK", "*fp32", a.sink), p("OUT", "*bf16", a.out),
        aot.float("scale", a.scale),       p("RBASE", "*i64", rbase),                   p("CBASE", "*i64", cbase),  aot.int("ring_size", @intCast(ring_size)),
        aot.int("n_idx", @intCast(n_idx)),
    }, &.{
        ci("H", a.h),       ci("HD", a.hd),        ci("HB", hb),       ci("WIN", a.window), ci("BN", bn),
        cb("RING", a.ring), cb("HAS_COMP", has),   cb("PACKED", pack), ci("SPLITS", sp),    ci("NBLK", nblk),
        cb("FINAL", final), cb("HAS_BASE", based), t.pdlConst(),       cb("WPF", wpf),
    });
    if (final or a.skip_merge) return;
    if (t.aux) |ax| if (ax.attn_merge) |f| if (a.hd == tri_aux.attn_hd and a.h % 16 == 0 and sp >= 1 and sp <= 16 and (pp.po | a.out) % 16 == 0) {
        return t.runHipBlock("aux.sparse_attn_merge", f, .{ u(a.rows), u(a.h), 1 }, tri_aux.attn_merge_block, tri_aux.AttnMergeArgs{
            .pm = pp.pm, .pl = pp.pl, .po = pp.po, .sink = a.sink, .out = a.out,
            .rows = @intCast(a.rows), .heads = @intCast(a.h), .hd = @intCast(a.hd), .splits = @intCast(sp),
        });
    };
    const merged = [_]aot.Arg{ p("PM", "*fp32", pp.pm), p("PL", "*fp32", pp.pl), p("PO", "*fp32", pp.po), p("SINK", "*fp32", a.sink), p("OUT", "*bf16", a.out) };
    try t.run("_sparse_attn_merge", .{ u(a.rows), u(groups), 1 }, &merged, &.{ ci("H", a.h), ci("HD", a.hd), ci("HB", hb), ci("SPLITS", sp), t.pdlConst() });
}

/// fp4_store: model.store_rows(cache, rows, x, block, e4m3) of a packed cache (codes, scales); x [n, d] bf16, row stride xs.
pub fn fp4Store(t: Tri, x: u64, xs: usize, codes: u64, scales: u64, rows: u64, n: usize, d: usize, block: usize, e4m3: bool) !void {
    try t.run("_fp4_store", .{ u(n), 1, 1 }, &.{ p("X", "*bf16", x), aot.int("xs", @intCast(xs)), p("CODES", "*u8", codes), p("SCALES", "*u8", scales), p("ROWS", "*i64", rows) }, &.{ ci("D", d), ci("BLOCK", block), cb("E4M3", e4m3), t.pdlConst() });
}

/// Fused optional RMSNorm + RoPE + packed FP4 store (aux.rmsnorm_rope_fp4_store). Returns true if dispatched to native HIP.
pub fn tryRmsnormRopeFp4Store(t: Tri, x: u64, xs: usize, w: ?u64, cos: u64, sin: u64, pos: u64, codes: u64, scales: u64, dst_rows: u64, eps: f32, rows: usize, d: usize, rd: usize, block: usize, e4m3: bool, exact_mode: bool) !bool {
    const ax = t.aux orelse return false;
    const f = ax.rmsnorm_rope_fp4_store orelse return false;
    if ((d != 128 and d != 512) or (block != 16 and block != 32) or rd % 2 != 0 or rd > d or xs % 2 != 0) return false;
    const w_addr = w orelse 0;
    if ((x | w_addr) % 4 != 0) return false;
    const flags: i32 = @as(i32, @intFromBool(w != null)) | (@as(i32, @intFromBool(e4m3)) << 1) | (@as(i32, @intFromBool(exact_mode)) << 2);
    try t.runHip("aux.rmsnorm_rope_fp4_store", f, tri_aux.rmsnormRopeFp4StoreGrid(rows, d), tri_aux.RmsnormRopeFp4StoreArgs{
        .x = x,
        .w = w_addr,
        .cos = cos,
        .sin = sin,
        .pos = pos,
        .codes = codes,
        .scales = scales,
        .dst_rows = dst_rows,
        .eps = eps,
        .xs = @intCast(xs),
        .rows = @intCast(rows),
        .d = @intCast(d),
        .rd = @intCast(rd),
        .block = @intCast(block),
        .flags = flags,
    });
    return true;
}

/// Fused indexer query RoPE + FP4 pow2 quant-dequant (aux.rope_fp4qd_p2) for hd = 128, block = 32.
/// Returns true if dispatched to native HIP (reads x once, writes out once).
pub fn tryRopeFp4QdP2(t: Tri, x: u64, cos: u64, sin: u64, pos: u64, out: u64, rows: usize, h: usize, hd: usize, rd: usize) !bool {
    const ax = t.aux orelse return false;
    const f = ax.rope_fp4qd_p2 orelse return false;
    if (hd != tri_aux.rope_fp4qd_hd or rd % 2 != 0 or rd > hd or (x | out) % 4 != 0) return false;
    try t.runHip("aux.rope_fp4qd_p2", f, tri_aux.ropeFp4QdP2Grid(rows, h), tri_aux.RopeFp4QdP2Args{
        .x = x,
        .cos = cos,
        .sin = sin,
        .pos = pos,
        .out = out,
        .rows = @intCast(rows),
        .h = @intCast(h),
        .hd = @intCast(hd),
        .rd = @intCast(rd),
    });
    return true;
}

/// fp4_qd_p2: ops.fp4_qd(x, 32, e4m3_scale=False) of bf16 x (numel elements, a multiple of 32) into out, x's shape.
pub fn fp4QdP2(t: Tri, x: u64, out: u64, numel: usize) !void {
    const nblk = numel / 32;
    const blks = 32;
    try t.run("_fp4qd_p2", .{ tri.cdiv(nblk, blks), 1, 1 }, &.{ p("X", "*bf16", x), p("OUT", "*bf16", out), aot.int("nblk", @intCast(nblk)) }, &.{ ci("BLKS", blks), t.pdlConst() });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

fn dtype(c: Case, tensor: []const u8) []const u8 {
    return c.v.get("tensors").?.object.get(tensor).?.array.items[0].string;
}

test "sparse_attn's split keys and prompt chunks launch as recorded" {
    try tri.conform("_sparse_attn_part", struct {
        fn call(t: Tri, c: Case) !void {
            // a pick list with keys was given when IDX is [R, n]; else the kernel reads pos there
            const has = c.rank("IDX") == 2;
            const fp4 = std.mem.eql(u8, dtype(c, "COMP"), "uint8");
            const comp: Comp = if (!has) .none else if (fp4) .{ .fp4 = .{ .codes = c.ptr("COMP"), .scales = c.ptr("CSC") } } else .{ .bf16 = c.ptr("COMP") };
            const ring = c.constInt("RING") != 0;
            // wbase given or not: no tensor tells (RBASE and CBASE are pos otherwise), so HAS_BASE from the case
            const based = c.constInt("HAS_BASE") != 0;
            // the caller's ring_rows (a pool's ring size, not wsrc's rows): the recorded ring_size where it differs from them
            const rs: usize = @intCast(c.int("ring_size"));
            try sparseAttn(t, .{
                .q = c.ptr("Q"),
                .out = c.ptr("OUT"),
                .rows = c.dim("Q", 0),
                .h = c.dim("Q", 1),
                .hd = c.dim("Q", 2),
                .sink = c.ptr("SINK"),
                .wsrc = c.ptr("WSRC"),
                .wsrc_rows = c.dim("WSRC", 0),
                .wlo = c.ptr("WLO"),
                .ring = ring,
                .comp = comp,
                .idx = if (has) c.ptr("IDX") else 0,
                .n_idx = if (has) c.dim("IDX", 1) else 0,
                .pos = c.ptr("POS"),
                .scale = c.float("scale"),
                .window = @intCast(c.constInt("WIN")),
                .wbase = if (based) c.ptr("RBASE") else null,
                .cbase = if (based) c.ptr("CBASE") else null,
                .ring_rows = if (ring and rs != c.dim("WSRC", 0)) rs else 0,
                .parts = .{ .pm = c.ptr("PM"), .pl = c.ptr("PL"), .po = c.ptr("PO") },
            });
        }
    }.call);
}

/// sparse_attn's arguments for a recorded merge: the merge's from the case, the split pass's own (not recorded) fixed.
fn mergeArgs(c: Case) Attn {
    return .{
        .q = 0x7e00_0000_0000,
        .out = c.ptr("OUT"),
        .rows = c.dim("OUT", 0),
        .h = c.dim("OUT", 1),
        .hd = c.dim("OUT", 2),
        .sink = c.ptr("SINK"),
        .wsrc = 0x7e00_0000_0100,
        .wsrc_rows = 576,
        .wlo = 0x7e00_0000_0200,
        .ring = true,
        .pos = if (c.has("POS")) c.ptr("POS") else 0x7e00_0000_0300,
        .scale = 0.044194173,
        .window = 128,
        .ring_rows = 144,
        .parts = .{ .pm = c.ptr("PM"), .pl = c.ptr("PL"), .po = c.ptr("PO") },
    };
}

test "sparse_attn's merges launch as recorded" {
    try tri.conform("_sparse_attn_merge", struct {
        fn call(t: Tri, c: Case) !void {
            try sparseAttn(t, mergeArgs(c));
        }
    }.call);
}

test "a prompt chunk's pick list is padded to 16 entries and its pick blocks to a power of two" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const comp: Comp = .{ .fp4 = .{ .codes = 0x600, .scales = 0x700 } };
    try sparseAttn(.{ .log = &log }, .{ .q = 0x100, .out = 0x200, .rows = 17, .h = 32, .hd = 512, .sink = 0x300, .wsrc = 0x400, .wsrc_rows = 17, .wlo = 0x500, .ring = false, .comp = comp, .idx = 0x800, .n_idx = 70, .pos = 0x900, .scale = 0.044194173, .window = 128 });
    try std.testing.expectEqual(@as(usize, 1), log.items.items.len);
    const k = log.items.items[0];
    const n_idx = for (k.args) |x| {
        if (std.mem.eql(u8, x.name, "n_idx")) break x.value.i32;
    } else return error.TestUnexpectedResult;
    const nblk = for (k.consts) |x| {
        if (std.mem.eql(u8, x.name, "NBLK")) break x.int;
    } else return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(i32, 80), n_idx);
    try std.testing.expectEqual(@as(?i64, 128 / 32 + 4), nblk);
}

test "fp4_store launches as recorded" {
    try tri.conform("_fp4_store", struct {
        fn call(t: Tri, c: Case) !void {
            try fp4Store(t, c.ptr("X"), c.stride("X", 0), c.ptr("CODES"), c.ptr("SCALES"), c.ptr("ROWS"), c.dim("X", 0), c.dim("X", 1), @intCast(c.constInt("BLOCK")), c.constInt("E4M3") != 0);
        }
    }.call);
}

test "fp4_qd_p2 launches as recorded" {
    try tri.conform("_fp4qd_p2", struct {
        fn call(t: Tri, c: Case) !void {
            var numel: usize = 1;
            for (0..c.rank("X")) |i| numel *= c.dim("X", i);
            try fp4QdP2(t, c.ptr("X"), c.ptr("OUT"), numel);
        }
    }.call);
}

test "aux.sparse_attn takes the part launch it fits (the merge stays Triton), and leaves the rest to Triton" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .attn = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const fp4: Comp = .{ .fp4 = .{ .codes = 0x600, .scales = 0x700 } };
    const prompt: Attn = .{ .q = 0x100, .out = 0x200, .rows = 2048, .h = 32, .hd = 512, .sink = 0x300, .wsrc = 0x400, .wsrc_rows = 2048, .wlo = 0x500, .ring = false, .comp = fp4, .idx = 0x800, .n_idx = 500, .pos = 0x900, .scale = 0.044194173, .window = 128 };
    // a prompt chunk: one pass, the picks list as Triton reads it (500 padded to 512), straight into out
    try sparseAttn(t, prompt);
    try std.testing.expectEqual(@as(usize, 1), log.items.items.len);
    try std.testing.expectEqualStrings("aux.sparse_attn", log.items.items[0].name);
    try std.testing.expectEqual([3]u32{ 2048, 1, 1 }, log.items.items[0].grid);
    var a = log.hipArgs(tri_aux.AttnArgs, 0);
    try std.testing.expectEqual(@as(i32, 512), a.n_idx);
    try std.testing.expectEqual(@as(i32, 2 | 4 | 8), a.flags);
    try std.testing.expectEqual(@as(u64, 0x200), a.out);
    try std.testing.expect(a.idx == 0x800 and a.comp == 0x600 and a.csc == 0x700 and a.splits == 1 and a.heads == 32 and a.win == 128);
    log.deinit();
    log.items = .empty;
    // a decode window on a pool's rings with per-row bases: 8 splits into the partials, then Triton's merge
    var dec = prompt;
    dec.rows = 4;
    dec.ring = true;
    dec.ring_rows = 256;
    dec.wbase = 0xa00;
    dec.cbase = 0xb00;
    dec.n_idx = 64;
    dec.parts = .{ .pm = 0xc00, .pl = 0xd00, .po = 0xe00 };
    try sparseAttn(t, dec);
    try std.testing.expectEqual(@as(usize, 2), log.items.items.len);
    try std.testing.expectEqualStrings("aux.sparse_attn", log.items.items[0].name);
    try std.testing.expectEqual([3]u32{ 4, 1, attn_splits }, log.items.items[0].grid);
    a = log.hipArgs(tri_aux.AttnArgs, 0);
    try std.testing.expectEqual(@as(i32, 1 | 2 | 4 | 16), a.flags);
    try std.testing.expect(a.pm == 0xc00 and a.pl == 0xd00 and a.po == 0xe00 and a.rbase == 0xa00 and a.cbase == 0xb00);
    try std.testing.expect(a.ring_size == 256 and a.n_idx == 64 and a.splits == attn_splits);
    try std.testing.expectEqualStrings("_sparse_attn_merge", log.items.items[1].name);
    log.deinit();
    log.items = .empty;
    // more picks than the kernel reads, another head count, no compressed keys at all
    var long = prompt;
    long.n_idx = 1024;
    var heads = prompt;
    heads.h = 16;
    var plain = prompt;
    plain.comp = .none;
    try sparseAttn(t, long);
    try sparseAttn(t, heads);
    try sparseAttn(t, plain);
    try std.testing.expectEqualStrings("_sparse_attn_part", log.items.items[0].name);
    try std.testing.expectEqualStrings("_sparse_attn_part", log.items.items[1].name);
    try std.testing.expectEqualStrings("aux.sparse_attn", log.items.items[2].name);
    try std.testing.expectEqual(@as(i32, 8), log.hipArgs(tri_aux.AttnArgs, 2).flags);
    try std.testing.expectEqual(@as(i32, 0), log.hipArgs(tri_aux.AttnArgs, 2).n_idx);
}

test "fused aux.rmsnorm_rope_fp4_store and aux.rope_fp4qd_p2 dispatch on supported shapes" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined;
    const aux: tri_aux.Aux = .{ .rmsnorm_rope_fp4_store = f, .rope_fp4qd_p2 = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    try std.testing.expect(try tryRmsnormRopeFp4Store(t, 0x1000, 128, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 1e-6, 5, 128, 64, 32, false, true));
    try std.testing.expect(try tryRmsnormRopeFp4Store(t, 0x1000, 512, null, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 1e-6, 5, 512, 64, 16, true, false));
    try std.testing.expect(!try tryRmsnormRopeFp4Store(t, 0x1000, 256, null, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 1e-6, 5, 256, 64, 16, true, false));
    try std.testing.expect(try tryRopeFp4QdP2(t, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 4, 32, 128, 64));
    try std.testing.expect(!try tryRopeFp4QdP2(t, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 4, 32, 64, 64));
    try std.testing.expectEqual(@as(usize, 3), log.items.items.len);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, log.items.items[0].grid);
    try std.testing.expectEqual(@as(i32, 1 | 4), log.hipArgs(tri_aux.RmsnormRopeFp4StoreArgs, 0).flags);
    try std.testing.expectEqual([3]u32{ 5, 1, 1 }, log.items.items[1].grid);
    try std.testing.expectEqual(@as(i32, 2), log.hipArgs(tri_aux.RmsnormRopeFp4StoreArgs, 1).flags);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, log.items.items[2].grid);
}

test "Phase 3B decodeSplits: 8 for R < 10 or flag off, 4 for R >= 10 by scope (off/draft/all)" {
    const saved = attn_splits_par4;
    defer attn_splits_par4 = saved;
    attn_splits_par4 = .off;
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(1, false));
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(16, false));
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(20, true));
    attn_splits_par4 = .draft;
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(16, false));
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(9, true));
    try std.testing.expectEqual(@as(usize, 4), decodeSplits(20, true));
    attn_splits_par4 = .all;
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(1, false));
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(6, false));
    try std.testing.expectEqual(@as(usize, 8), decodeSplits(9, false));
    try std.testing.expectEqual(@as(usize, 4), decodeSplits(10, false));
    try std.testing.expectEqual(@as(usize, 4), decodeSplits(16, false));
    try std.testing.expectEqual(@as(usize, 4), decodeSplits(20, true));
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined;
    const aux: tri_aux.Aux = .{ .attn = f, .attn_merge = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const fp4: Comp = .{ .fp4 = .{ .codes = 0x600, .scales = 0x700 } };
    try sparseAttn(t, .{
        .q = 0x100, .out = 0x200, .rows = 16, .h = 32, .hd = 512, .sink = 0x300,
        .wsrc = 0x400, .wsrc_rows = 576, .wlo = 0x500, .ring = true, .comp = fp4,
        .idx = 0x800, .n_idx = 512, .pos = 0x900, .scale = 0.044194173, .window = 128,
        .wbase = 0xa00, .cbase = 0xb00, .ring_rows = 144,
        .parts = .{ .pm = 0xc00, .pl = 0xd00, .po = 0xe00 },
    });
    try std.testing.expectEqual(@as(usize, 2), log.items.items.len);
    try std.testing.expectEqual([3]u32{ 16, 1, 4 }, log.items.items[0].grid);
    try std.testing.expectEqual(@as(i32, 4), log.hipArgs(tri_aux.AttnArgs, 0).splits);
    try std.testing.expectEqual(@as(i32, 4), log.hipArgs(tri_aux.AttnMergeArgs, 1).splits);
}
