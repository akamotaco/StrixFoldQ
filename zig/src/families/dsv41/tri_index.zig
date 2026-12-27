//! kernels.py's indexer launches: the compressed keys' scores (a row a program in decode windows, row tiles in prompt
//! chunks), their top-k keys and tile maxima, the pool-only keys and the selection, each as its Python wrapper does.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;

/// The score kernels' key tile: index_score's bn and TOPK_PRUNE_BN (the tile maxima's).
pub const tile = 64;
/// kernels.TOPK_FUSED_MAX (TF_DS_TOPK_FUSED_MAX unset): keys a row the fused selection takes at most.
pub const topk_fused_max = 4096;
/// kernels.IDX_RB with IDX_TREE on (TF_DS_IDX_TREE / TF_DS_IDX_RB unset): prompt chunks' scores one row a program.
const idx_rb = 1;
/// What topk_select_pruned's `every` holds in each row: a visible count past every tile position.
pub const every_vis: i64 = 1 << 40;

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn cb(name: []const u8, v: bool) aot.Const {
    return aot.ci(name, @intFromBool(v));
}

fn int(name: []const u8, v: usize) aot.Arg {
    return aot.int(name, @intCast(v));
}

/// kernels._pow2.
fn pow2(n: usize) bool {
    return n > 0 and n & (n - 1) == 0;
}

/// index_score's k: the indexer's keys, a packed FP4 pair (codes u8 [N, ID/2], E8M0 scales u8 [N, ID/32]) or bf16 [N, ID].
pub const IndexK = union(enum) {
    fp4: struct { codes: u64, scales: u64 },
    bf16: u64,

    fn ty(k: IndexK) []const u8 {
        return if (k == .fp4) "*u8" else "*bf16";
    }

    fn codes(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.codes,
            .bf16 => |a| a,
        };
    }

    fn scales(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.scales,
            .bf16 => |a| a,
        };
    }
};

/// index_keys' cand: the candidate pool's block mask (bool [R, >= cdiv(n, cand_block)], read as u8) and its row stride.
pub const Cand = struct { mask: u64, stride: usize };

/// True when the long-context fp32-scores + int64-tmax pruned pipeline (`aux.index_rows_st` + `aux.topk_pruned_f32`)
/// can run (halving ch.keys DRAM traffic and doubling row-block size rb with 0-bit exact output).
pub fn canPruneF32(t: Tri, k: IndexK, n: usize, kk: usize, ih: usize, id: usize) bool {
    const x = t.aux orelse return false;
    return x.index_st != null and x.topk_pruned_f32 != null and prunes(n, kk) and k == .fp4 and
        ih == tri_aux.index_heads and id == tri_aux.index_dim and
        tile == tri_aux.topk_pruned_bn and kk <= tri_aux.topk_pruned_max_k;
}

/// True when the decode indexer can emit 4B fp32 scores + 8B int64 tmax (`aux.index_dec` flags bit 1 without bit 0)
/// into `aux.topk_pruned_f32` (halves decode score DRAM traffic, eliminates Triton `_score_keys` on candidate_source).
pub fn canDecPruneF32(t: Tri, k: IndexK, n: usize, kk: usize, ih: usize, id: usize) bool {
    const x = t.aux orelse return false;
    return x.index_dec != null and x.topk_pruned_f32 != null and prunes(n, kk) and k == .fp4 and
        ih == tri_aux.index_heads and id == tri_aux.index_dim and
        tile == tri_aux.topk_pruned_bn and kk <= tri_aux.topk_pruned_max_k;
}

/// Decode indexer emitting 4B fp32 scores to `out` [rows, n] and 8B int64 tile maxima to `tmax` [rows, ceil(n/64)].
pub fn indexScoreTmaxF32Dec(
    t: Tri,
    q: u64,
    k: IndexK,
    w: u64,
    vis: u64,
    n: usize,
    base: ?u64,
    cand: ?Cand,
    cand_block: usize,
    tmax: u64,
    dead_pad: bool,
    out: u64,
    rows: usize,
    ih: usize,
    id: usize,
) !void {
    const x = t.aux orelse return error.MissingKernel;
    const f = x.index_dec orelse return error.MissingKernel;
    std.debug.assert(rows <= tri.decode_rows and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim);
    const nt = tri.cdiv(n, tile);
    const flags: i32 = 2 |
        (@as(i32, @intFromBool(base != null)) << 2) |
        (@as(i32, @intFromBool(cand != null)) << 3) |
        (@as(i32, @intFromBool(dead_pad)) << 4);
    try t.runHip("aux.index_dec", f, tri_aux.indexDecGrid(rows, nt), tri_aux.IndexDecArgs{
        .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .kb = base orelse vis,
        .cand = if (cand) |m| m.mask else vis, .out = out, .tmax = tmax,
        .rows = @intCast(rows), .n = @intCast(n), .nout = @intCast(n), .nt = @intCast(nt),
        .cs = @intCast(if (cand) |m| m.stride else 0), .cb = @intCast(cand_block), .flags = flags,
    });
}

/// Long-context prompt indexer: writes 4B fp32 scores to `out` [rows, n] and 8B int64 tile maxima to `tmax` [rows, nt].
pub fn indexScoreTmaxF32(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, tmax: u64, rows: usize, ih: usize, id: usize) !void {
    const x = t.aux orelse return error.MissingKernel;
    const f = x.index_st orelse return error.MissingKernel;
    std.debug.assert(k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim);
    const nt = tri.cdiv(n, tile);
    try t.runHip("aux.index_rows_st", f, tri_aux.indexGrid(rows, nt), tri_aux.IndexArgs{
        .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .out = out, .tmax = tmax,
        .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .flags = 0,
    });
}

/// Fused pruned top-k reading 4B fp32 scores from `scores` [rows, ks] + int64 `tmax` [rows, ceil(n/64)].
pub fn topkSelectPrunedF32(t: Tri, scores: u64, ks: usize, tmax: u64, k: usize, vis: u64, out: u64, rows: usize, n: usize) !void {
    const x = t.aux orelse return error.MissingKernel;
    const f = x.topk_pruned_f32 orelse return error.MissingKernel;
    std.debug.assert(tile == tri_aux.topk_pruned_bn and k <= tri_aux.topk_pruned_max_k and scores % 4 == 0 and tmax % 8 == 0 and vis % 8 == 0 and out % 8 == 0);
    const nt = tri.cdiv(n, tile);
    try t.runHipBlock("aux.topk_pruned_f32", f, tri_aux.topkPrunedGrid(rows), tri_aux.topk_pruned_block, tri_aux.TopkPrunedArgs{
        .keys = scores, .tmax = tmax, .vis = vis, .out = out, .ks = @intCast(ks),
        .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .k = @intCast(k),
    });
}

/// True when the 2-stage IU4 coarse-to-fine indexer kernels are loaded and shape matches.
pub fn canApprox2Stage(t: Tri, k: IndexK, n: usize, kk: usize, ih: usize, id: usize) bool {
    const x = t.aux orelse return false;
    return x.index_pack_k_i4 != null and x.index_pack_q_i4 != null and x.index_s1_iu4 != null and
        x.index_s2_finish != null and x.index_dec != null and
        k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim and
        kk == tri_aux.topk_pruned_max_k and n >= 32768;
}

pub fn indexPackKI4(t: Tri, k: IndexK, k_i4: u64, k_sc0: u64, n_in: usize, n_p: usize, pool_b: usize) !void {
    const f = t.aux.?.index_pack_k_i4.?;
    try t.runHip("aux.index_pack_k_i4", f, .{ u(tri.cdiv(n_p, 8)), 1, 1 }, tri_aux.IndexApproxArgs{
        .q = 0, .k = k.codes(), .ks = k.scales(), .w = 0, .vis = 0, .out = k_i4, .aux0 = k_sc0, .aux1 = 0,
        .rows = 0, .n_in = @intCast(n_in), .n_p = @intCast(n_p), .nt_p = 0, .n_blks = 0, .pool_b = @intCast(pool_b),
    });
}

pub fn indexPackQI4(t: Tri, q: u64, w: u64, vis: u64, q_i4: u64, w_eff: u64, vis_p: u64, every: u64, rows: usize, n_blks: usize, pool_b: usize) !void {
    const f = t.aux.?.index_pack_q_i4.?;
    try t.runHip("aux.index_pack_q_i4", f, .{ u(tri.cdiv(rows * tri_aux.index_heads, 8)), 1, 1 }, tri_aux.IndexApproxArgs{
        .q = q, .k = every, .ks = 0, .w = w, .vis = vis, .out = q_i4, .aux0 = w_eff, .aux1 = vis_p,
        .rows = @intCast(rows), .n_in = 0, .n_p = 0, .nt_p = 0, .n_blks = @intCast(n_blks), .pool_b = @intCast(pool_b),
    });
}

pub fn indexStage1IU4(t: Tri, q_i4: u64, w_eff: u64, k_i4: u64, k_sc0: u64, vis_p: u64, bmax: u64, rows: usize, n_p: usize, n_blks: usize, pool_b: usize) !void {
    const f = t.aux.?.index_s1_iu4.?;
    const nt_p = tri.cdiv(n_p, tile);
    try t.runHipBlock("aux.index_s1_iu4", f, tri_aux.indexApproxS1Grid(rows, nt_p), 512, tri_aux.IndexApproxArgs{
        .q = q_i4, .k = k_i4, .ks = k_sc0, .w = w_eff, .vis = vis_p, .out = bmax, .aux0 = 0, .aux1 = 0,
        .rows = @intCast(rows), .n_in = 0, .n_p = @intCast(n_p), .nt_p = @intCast(nt_p), .n_blks = @intCast(n_blks), .pool_b = @intCast(pool_b),
    });
}

pub fn indexStage2CastCand(t: Tri, pidx64: u64, cand32: u64, rows: usize, m_blks: usize) !void {
    const f = t.aux.?.index_s2_finish.?;
    const total = rows * m_blks;
    try t.runHipBlock("aux.index_s2_finish", f, .{ u(tri.cdiv(total, 512)), 1, 1 }, 512, tri_aux.IndexApproxArgs{
        .q = pidx64, .k = 0, .ks = 0, .w = 0, .vis = 0, .out = cand32, .aux0 = 0, .aux1 = 0,
        .rows = @intCast(rows), .n_in = @intCast(m_blks), .n_p = 0, .nt_p = 0, .n_blks = 0, .pool_b = 0,
    });
}

pub fn indexStage2Refine(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, cand32: u64, out_keys: u64, rows: usize, n_comp: usize, m_blks: usize) !void {
    const f = t.aux.?.index_dec.?;
    const nout = m_blks * 8;
    const nt = tri.cdiv(nout, tile);
    // flags: 1 (int64 keys) | 32 (cand_blocks) = 33
    try t.runHip("aux.index_dec", f, .{ u(rows), 1, 1 }, tri_aux.IndexDecArgs{
        .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .kb = 0, .cand = cand32,
        .out = out_keys, .tmax = 0, .rows = @intCast(rows), .n = @intCast(n_comp), .nout = @intCast(nout),
        .nt = @intCast(nt), .cs = @intCast(m_blks), .cb = 8, .flags = 33,
    });
}

pub fn indexStage2KeysToCidx(t: Tri, ktop: u64, vis: u64, cidx: u64, rows: usize, kk: usize) !void {
    const f = t.aux.?.index_s2_finish.?;
    try t.runHipBlock("aux.index_s2_finish", f, .{ u(rows), 1, 1 }, 512, tri_aux.IndexApproxArgs{
        .q = ktop, .k = 0, .ks = 0, .w = 0, .vis = vis, .out = cidx, .aux0 = 0, .aux1 = 0,
        .rows = @intCast(rows), .n_in = @intCast(kk), .n_p = 0, .nt_p = 0, .n_blks = 0, .pool_b = 1,
    });
}

/// Phase 9C (P2): Prompt-chunk indexer scores with fused candidate pool mask skip (flags bit 2).
/// Skips FP4 loads, decodes, and WMMAs for tiles/subtiles masked out by `pool` (`u8 [rows, pool_ms]`, block size `cb`),
/// writing `-inf` directly and eliminating the separate `applyPool` launch. Returns false if unsupported (caller falls back).
pub fn indexScorePooled(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, pool: u64, pool_ms: usize, cand_block: usize, rows: usize, ih: usize, id: usize) !bool {
    const x = t.aux orelse return false;
    const f = x.index_pooled orelse return false;
    if (k != .fp4 or ih != tri_aux.index_heads or id != tri_aux.index_dim or cand_block < 8 or !pow2(cand_block)) return false;
    const nt = tri.cdiv(n, tile);
    try t.runHip("aux.index_rows_pooled", f, tri_aux.indexGrid(rows, nt), tri_aux.IndexArgs{
        .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .out = out, .tmax = out, .pool = pool,
        .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .flags = 4,
        .pool_ms = @intCast(pool_ms), .cb = @intCast(cand_block),
    });
    return true;
}

/// index_score: q [R, IH, ID], k, w [R, IH], vis [R] -> out [R, n] fp32 scores; `keys`: int64 keys; `tmax`: tile maxima.
pub fn indexScore(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rowwise: bool, rows: usize, ih: usize, id: usize) !void {
    const nt = tri.cdiv(n, tile);
    if (t.aux) |x| {
        if (x.index) |f| if (base == null and !rowwise and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
            // aux.index_rows: the same scores (or keys and tile maxima) a row, whatever the row count.
            // Specialized aux.index_rows_kt (flags == 3: keys + tmax) removes runtime branches from the hot prefill path.
            const flags = @as(i32, @intFromBool(keys)) | @as(i32, @intFromBool(keys and tmax != null)) << 1;
            const use_kt = flags == 3 and x.index_kt != null;
            return t.runHip(if (use_kt) "aux.index_rows_kt" else "aux.index_rows", if (use_kt) x.index_kt.? else f, tri_aux.indexGrid(rows, nt), tri_aux.IndexArgs{
                .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .out = out, .tmax = tmax orelse out,
                .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .flags = flags,
            });
        };
        if (x.index_dec) |f| if ((rows <= tri.decode_rows or rowwise) and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
            const flags = @as(i32, @intFromBool(keys)) |
                (@as(i32, @intFromBool(keys and tmax != null)) << 1) |
                (@as(i32, @intFromBool(base != null)) << 2);
            return t.runHip("aux.index_dec", f, tri_aux.indexDecGrid(rows, nt), tri_aux.IndexDecArgs{
                .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .kb = base orelse vis, .cand = vis,
                .out = out, .tmax = tmax orelse out, .rows = @intCast(rows), .n = @intCast(n), .nout = @intCast(n),
                .nt = @intCast(nt), .cs = 0, .cb = 8, .flags = flags,
            });
        };
    }
    const ot: []const u8 = if (keys) "*i64" else "*fp32";
    // tmax [R, cdiv(n, 64)] int64 (its maxima only with keys); without it the kernel gets out there
    const tm = p("TMAX", if (tmax != null) "*i64" else ot, tmax orelse out);
    if (rows <= tri.decode_rows or rowwise) {
        // base [R]: each row's first pool row (concurrent rounds); vis stands in for it and for the candidate mask
        // HAS_CAND, CB and DEAD_PAD at the kernel's defaults (index_score passes none of them)
        // SKIP_DEAD: switch "tile_skip" (served on), a tile wholly at or past vis skips its dots
        return t.run("_index_score", .{ u(rows), nt, 1 }, &.{
            p("Q", "*bf16", q),     p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),  p("OUT", ot, out),         int("n", n),                 p("KB", "*i64", base orelse vis),
            p("CAND", "*i64", vis), int("cs", 0),              tm,                          int("nt", nt),
        }, &.{
            ci("IH", ih),          ci("ID", id), ci("BN", tile),   cb("PACKED", k == .fp4),               cb("HAS_BASE", base != null), t.pdlConst(),
            cb("HAS_CAND", false), ci("CB", 8),  cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("SKIP_DEAD", true),        cb("DEAD_PAD", false),
        });
    }
    std.debug.assert(base == null);
    try t.run("_index_score_rows", .{ tri.cdiv(rows, idx_rb), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", ot, out),         int("n", n),                 int("rows", rows),
        tm,                    int("nt", nt),
    }, &.{
        ci("IH", ih),     ci("ID", id),                          ci("BN", tile),   ci("RB", idx_rb), cb("PACKED", k == .fp4),
        cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("TREE", true),
    });
}

/// index_keys: index_score's int64 keys (decode windows), apply_candidates' mask folded in; pruned_k: topk_select_pruned's k.
pub fn indexKeys(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, base: ?u64, cand: ?Cand, cand_block: usize, tmax: ?u64, pruned_k: usize, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nt = tri.cdiv(n, tile);
    // switch "tile_skip" (served on): dead tiles skip their dots, and write no keys when only the pruned selection reads
    const skip = true;
    const dead_pad = skip and tmax != null and prunes(n, pruned_k);
    if (t.aux) |x| if (x.index_dec) |f| if (k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
        const flags: i32 = 1 |
            (@as(i32, @intFromBool(tmax != null)) << 1) |
            (@as(i32, @intFromBool(base != null)) << 2) |
            (@as(i32, @intFromBool(cand != null)) << 3) |
            (@as(i32, @intFromBool(dead_pad)) << 4);
        return t.runHip("aux.index_dec", f, tri_aux.indexDecGrid(rows, nt), tri_aux.IndexDecArgs{
            .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .kb = base orelse vis,
            .cand = if (cand) |m| m.mask else vis, .out = out, .tmax = tmax orelse out,
            .rows = @intCast(rows), .n = @intCast(n), .nout = @intCast(n), .nt = @intCast(nt),
            .cs = @intCast(if (cand) |m| m.stride else 0), .cb = @intCast(cand_block), .flags = flags,
        });
    };
    // the mask as u8 (cand.view(torch.uint8)), its row stride; without one vis stands in, stride 0
    const cv = if (cand) |m| p("CAND", "*u8", m.mask) else p("CAND", "*i64", vis);
    const cs: usize = if (cand) |m| m.stride else 0;
    try t.run("_index_score", .{ u(rows), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()),        p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", "*i64", out),     int("n", n),                        p("KB", "*i64", base orelse vis),
        cv,                    int("cs", cs),             p("TMAX", "*i64", tmax orelse out), int("nt", nt),
    }, &.{
        ci("IH", ih),                 ci("ID", id),         ci("BN", tile),   cb("PACKED", k == .fp4),      cb("HAS_BASE", base != null), t.pdlConst(),
        cb("HAS_CAND", cand != null), ci("CB", cand_block), cb("KEYS", true), cb("HAS_TMAX", tmax != null), cb("SKIP_DEAD", skip),        cb("DEAD_PAD", dead_pad),
    });
}

/// index_keys_cand: the keys of the pool's blocks only, cblk [R, nblk] i32 (-1: none; row stride cbs) -> out [R, nblk * CB].
pub fn indexKeysCand(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, cblk: u64, cbs: usize, nblk: usize, cand_block: usize, base: ?u64, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nout = nblk * cand_block;
    const nt_out = tri.cdiv(nout, tile);
    if (t.aux) |x| if (x.index_dec) |f| if (k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
        const flags: i32 = 1 | (@as(i32, @intFromBool(base != null)) << 2) | 32;
        return t.runHip("aux.index_dec", f, tri_aux.indexDecGrid(rows, nt_out), tri_aux.IndexDecArgs{
            .q = q, .k = k.codes(), .ks = k.scales(), .w = w, .vis = vis, .kb = base orelse vis,
            .cand = cblk, .out = out, .tmax = out,
            .rows = @intCast(rows), .n = @intCast(n), .nout = @intCast(nout), .nt = @intCast(nt_out),
            .cs = @intCast(cbs), .cb = @intCast(cand_block), .flags = flags,
        });
    };
    try t.run("_index_score_cand", .{ u(rows), nt_out, 1 }, &.{
        p("Q", "*bf16", q),               p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis),            p("OUT", "*i64", out),     int("n", n),                 int("nout", nout),
        p("KB", "*i64", base orelse vis), p("CBLK", "*i32", cblk),   int("cbs", cbs),
    }, &.{ ci("IH", ih), ci("ID", id), ci("BN", tile), cb("PACKED", k == .fp4), cb("HAS_BASE", base != null), ci("CB", cand_block), t.pdlConst() });
}

/// torch's top-k, topk_select's one step that is no Triton launch: keys.topk(k, sorted=False).values into top [R, k] int64.
pub const TopK = struct {
    top: u64,
    ctx: ?*anyopaque = null,
    run: *const fn (ctx: ?*anyopaque, t: Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void,
};

/// topk_select: keys int64 [R, n] (row stride ks) -> out [R, k] int64, the k largest keys' indices sorted, -1 past vis[r].
pub fn topkSelect(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if (pow2(n) and pow2(k) and k <= n and n <= topk_fused_max and (ks == n or rows <= 1)) {
        return t.run("_topk_sel", .{ u(rows), 1, 1 }, &.{ p("KEYS", "*i64", keys), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("N", n), ci("KK", k), t.pdlConst() });
    }
    try top.run(top.ctx, t, keys, ks, rows, n, k, top.top);
    try t.run("_topk_finish", .{ u(rows), 1, 1 }, &.{ p("TOP", "*i64", top.top), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("KK", k), t.pdlConst() });
}

/// prunes: topk_select_pruned searches tiles for rows of n keys (more than TOPK_FUSED_MAX keys and more than k tiles).
pub fn prunes(n: usize, k: usize) bool {
    // switch "topk_prune" (served on)
    return k > 0 and n > topk_fused_max and tri.cdiv(n, tile) > k;
}

/// topk_select_pruned's buffers: tpos [R, k], cand [R, k * 64], every [>= R] all every_vis (constant: filled once).
pub const PrunedBufs = struct { tpos: u64, cand: u64, every: u64 };

/// gatherTiles: copy each selected tile (BN = 64 int64s) holding position tpos[r, j] from keys[r, 0..n) into
/// out[r, j*64..(j+1)*64) (INT64_MIN past n or for tpos < 0). Uses native HIP aux.gather_tiles when available.
pub fn gatherTiles(t: Tri, keys: u64, ks: usize, tpos: u64, out: u64, rows: usize, n: usize, k: usize) !void {
    if (t.aux) |ax| if (ax.gather_tiles) |f| if (rows > tri.decode_rows and tile == tri_aux.gather_tiles_bn and out % 16 == 0 and keys % 8 == 0 and tpos % 8 == 0) {
        return t.runHipBlock("aux.gather_tiles", f, tri_aux.gatherTilesGrid(rows, k), tri_aux.gather_tiles_block, tri_aux.GatherTilesArgs{
            .keys = keys, .tpos = tpos, .out = out, .ks = @intCast(ks),
            .rows = @intCast(rows), .n = @intCast(n), .kk = @intCast(k),
        });
    };
    try t.run("_gather_tiles", .{ u(rows), u(k), 1 }, &.{
        p("KEYS", "*i64", keys), p("TPOS", "*i64", tpos), p("OUT", "*i64", out), int("n", n), int("ks", ks),
    }, &.{ ci("BN", tile), ci("KK", k), t.pdlConst() });
}

/// topk_select_pruned: topk_select(keys, k, vis) from the k 64-key tiles whose maxima tmax [R, cdiv(n, 64)] are largest.
pub fn topkSelectPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, vis: u64, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    // kernels.py also falls back to topk_select when keys.stride(1) != 1: every caller's keys have unit column stride
    if (!prunes(n, k)) return topkSelect(t, keys, ks, k, vis, out, top, rows, n);
    const nt = tri.cdiv(n, tile);
    if (t.aux) |ax| if (ax.topk_pruned) |f| if (tile == tri_aux.topk_pruned_bn and k <= tri_aux.topk_pruned_max_k and keys % 8 == 0 and tmax % 8 == 0 and vis % 8 == 0 and out % 8 == 0) {
        return t.runHipBlock("aux.topk_pruned", f, tri_aux.topkPrunedGrid(rows), tri_aux.topk_pruned_block, tri_aux.TopkPrunedArgs{
            .keys = keys, .tmax = tmax, .vis = vis, .out = out, .ks = @intCast(ks),
            .rows = @intCast(rows), .n = @intCast(n), .nt = @intCast(nt), .k = @intCast(k),
        });
    };
    try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    try gatherTiles(t, keys, ks, bufs.tpos, bufs.cand, rows, n, k);
    try topkSelect(t, bufs.cand, k * tile, k, vis, out, top, rows, k * tile);
}

/// score_keys: fp32 scores [R, n] (contiguous) -> out [R, n] int64 keys; tmax: each 64-key tile's largest [R, cdiv(n, 64)].
pub fn scoreKeys(t: Tri, score: u64, tmax: ?u64, out: u64, rows: usize, n: usize) !void {
    try t.run("_score_keys", .{ u(rows), tri.cdiv(n, 1024), 1 }, &.{
        p("S", "*fp32", score), p("OUT", "*i64", out), int("n", n), p("TMAX", "*i64", tmax orelse out), int("nt", tri.cdiv(n, tile)),
    }, &.{ ci("BN", 1024), cb("HAS_TMAX", tmax != null), ci("TB", tile), t.pdlConst() });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// config.json's index_topk: rounds.py's k (and index_keys' pruned_k) is min(index_topk, n).
const index_topk = 512;

/// The recorded key cache: FP4 codes [N, ID/2] with their scales, or bf16 rows [N, ID].
fn caseK(c: Case) IndexK {
    if (2 * c.dim("K", 1) == c.dim("Q", 2)) return .{ .fp4 = .{ .codes = c.ptr("K"), .scales = c.ptr("KS") } };
    return .{ .bf16 = c.ptr("K") };
}

/// A launch of a decode round (rounds.py passes the pool's per-row bases), not of the prompt forward (attention_k: none).
fn inRound(c: Case) bool {
    return std.mem.startsWith(u8, c.v.get("phase").?.string, "round:");
}

/// A recorded int argument, passed or folded by Triton (the value 1) into a constexpr.
fn num(c: Case, name: []const u8) usize {
    return @intCast(if (c.hasConst(name)) c.constInt(name) else c.int(name));
}

/// The tests' torch top-k: nothing (no Triton launch to check).
fn noTopK(_: ?*anyopaque, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}

test "index_score and index_keys launch _index_score as recorded" {
    try tri.conform("_index_score", struct {
        fn call(t: Tri, c: Case) !void {
            const rows = c.dim("Q", 0);
            const n = c.dim("OUT", 1);
            const keys = c.constInt("KEYS") != 0;
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            if (keys and inRound(c)) {
                // rounds.py's index_keys: a pool mask is [R, blocks] (vis [R] stands in without one)
                const cand: ?Cand = if (c.rank("CAND") == 2) .{ .mask = c.ptr("CAND"), .stride = c.stride("CAND", 0) } else null;
                return indexKeys(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, base, cand, @intCast(c.constInt("CB")), tmax, @min(index_topk, n), c.ptr("OUT"), rows, c.dim("Q", 1), c.dim("Q", 2));
            }
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, c.ptr("OUT"), base, keys, tmax, false, rows, c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_score (prompt chunks) launches _index_score_rows as recorded" {
    try tri.conform("_index_score_rows", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), c.dim("OUT", 1), c.ptr("OUT"), null, c.constInt("KEYS") != 0, tmax, false, c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_keys_cand launches _index_score_cand as recorded" {
    try tri.conform("_index_score_cand", struct {
        fn call(t: Tri, c: Case) !void {
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            try indexKeysCand(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), num(c, "n"), c.ptr("CBLK"), c.stride("CBLK", 0), c.dim("CBLK", 1), @intCast(c.constInt("CB")), base, c.ptr("OUT"), c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "topk_select (fused) launches _topk_sel as recorded" {
    try tri.conform("_topk_sel", struct {
        fn call(t: Tri, c: Case) !void {
            const top: TopK = .{ .top = 0x7e00_0000_0000, .run = noTopK };
            try topkSelect(t, c.ptr("KEYS"), c.stride("KEYS", 0), c.dim("OUT", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "topk_select (torch's top-k) launches _topk_finish as recorded" {
    try tri.conform("_topk_finish", struct {
        fn call(t: Tri, c: Case) !void {
            // the keys are not in the launch (torch's top-k read them): a width past the fused selection's stands in
            const n = 2 * topk_fused_max;
            const top: TopK = .{ .top = c.ptr("TOP"), .run = noTopK };
            try topkSelect(t, 0x7e00_0000_0000, n, c.dim("TOP", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("TOP", 0), n);
        }
    }.call);
}

test "topk_select_pruned launches _gather_tiles as recorded" {
    try tri.conform("_gather_tiles", struct {
        fn call(t: Tri, c: Case) !void {
            const bufs: PrunedBufs = .{ .tpos = c.ptr("TPOS"), .cand = c.ptr("OUT"), .every = 0x7e00_0000_0000 };
            const top: TopK = .{ .top = 0x7e00_0000_0100, .run = noTopK };
            try topkSelectPruned(t, c.ptr("KEYS"), c.stride("KEYS", 0), 0x7e00_0000_0200, c.dim("TPOS", 1), 0x7e00_0000_0300, 0x7e00_0000_0400, bufs, top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "score_keys launches _score_keys as recorded" {
    try tri.conform("_score_keys", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try scoreKeys(t, c.ptr("S"), tmax, c.ptr("OUT"), c.dim("S", 0), c.dim("S", 1));
        }
    }.call);
}

test "aux.index_rows takes the scores without a base at any row count, and leaves the rest to Triton" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .index = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    // a prompt chunk's keys and tile maxima; a small chunk's scores
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, null, false, null, false, 4, 32, 128);
    // a round's (a base), bf16 keys, other head shapes: Triton
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, 0x800, false, null, false, 4, 32, 128);
    try indexScore(t, 0x100, .{ .bf16 = 0x200 }, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 64, 128);
    const it = log.items.items;
    try std.testing.expectEqual(@as(usize, 5), it.len);
    try std.testing.expectEqualStrings("aux.index_rows", it[0].name);
    try std.testing.expectEqual(tri_aux.indexGrid(2048, 128), it[0].grid);
    const a = log.hipArgs(tri_aux.IndexArgs, 0);
    try std.testing.expect(a.flags == 3 and a.tmax == 0x700 and a.n == 8192 and a.nt == 128 and a.rows == 2048 and a.k == 0x200 and a.ks == 0x300);
    try std.testing.expectEqualStrings("aux.index_rows", it[1].name);
    const b = log.hipArgs(tri_aux.IndexArgs, 1);
    try std.testing.expect(b.flags == 0 and b.tmax == 0x600 and b.nt == 5);
    try std.testing.expectEqualStrings("_index_score", it[2].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[3].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[4].name);
    // When index_kt is bound, flags==3 (keys + tmax) routes to aux.index_rows_kt while non-kt stays on aux.index_rows.
    const aux_kt: tri_aux.Aux = .{ .index = f, .index_kt = f };
    const t_kt: Tri = .{ .log = &log, .aux = &aux_kt };
    try indexScore(t_kt, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t_kt, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, null, false, 2048, 32, 128);
    try std.testing.expectEqualStrings("aux.index_rows_kt", log.items.items[5].name);
    try std.testing.expectEqualStrings("aux.index_rows", log.items.items[6].name);
}

test "aux.topk_pruned fuses pruned selection when bound and k <= 512, falling back otherwise" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined;
    const bufs: PrunedBufs = .{ .tpos = 0x500, .cand = 0x600, .every = 0x700 };
    const top: TopK = .{ .top = 0x800, .run = noTopK };
    const aux_p: tri_aux.Aux = .{ .topk_pruned = f, .gather_tiles = f };
    const t_p: Tri = .{ .log = &log, .aux = &aux_p };
    // Pruned shape (n=65536, k=512, nt=1024 > k): single fused launch!
    try topkSelectPruned(t_p, 0x100, 65536, 0x200, 512, 0x300, 0x400, bufs, top, 140, 65536);
    // Decode pruned shape (rows=4, n=120000, k=512): also takes single fused launch!
    try topkSelectPruned(t_p, 0x100, 120000, 0x200, 512, 0x300, 0x400, bufs, top, 4, 120000);
    // k > 512 falls back to multi-kernel pipeline (topkSelect + gatherTiles + topkSelect).
    try topkSelectPruned(t_p, 0x100, 131072, 0x200, 1024, 0x300, 0x400, bufs, top, 64, 131072);
    // Non-pruned shape (n=16384, k=512, nt=256 <= k): direct topkSelect (_topk_finish).
    try topkSelectPruned(t_p, 0x100, 16384, 0x200, 512, 0x300, 0x400, bufs, top, 64, 16384);
    const it = log.items.items;
    try std.testing.expectEqual(@as(usize, 6), it.len);
    try std.testing.expectEqualStrings("aux.topk_pruned", it[0].name);
    try std.testing.expectEqual(tri_aux.topkPrunedGrid(140), it[0].grid);
    const a0 = log.hipArgs(tri_aux.TopkPrunedArgs, 0);
    try std.testing.expect(a0.keys == 0x100 and a0.tmax == 0x200 and a0.vis == 0x300 and a0.out == 0x400 and a0.ks == 65536 and a0.rows == 140 and a0.n == 65536 and a0.nt == 1024 and a0.k == 512);
    try std.testing.expectEqualStrings("aux.topk_pruned", it[1].name);
    try std.testing.expectEqual(tri_aux.topkPrunedGrid(4), it[1].grid);
    try std.testing.expectEqualStrings("_topk_sel", it[2].name);
    try std.testing.expectEqualStrings("aux.gather_tiles", it[3].name);
    try std.testing.expectEqualStrings("_topk_finish", it[4].name);
    try std.testing.expectEqualStrings("_topk_finish", it[5].name);
}

test "canPruneF32 and fp32 pruned pipeline launch aux.index_rows_st and aux.topk_pruned_f32" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined;
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    const aux_f32: tri_aux.Aux = .{ .index_st = f, .topk_pruned_f32 = f };
    const t_f32: Tri = .{ .log = &log, .aux = &aux_f32 };
    try std.testing.expect(canPruneF32(t_f32, k, 65536, 512, 32, 128));
    try std.testing.expect(!canPruneF32(t_f32, k, 16384, 512, 32, 128)); // nt <= k (not pruned)
    try std.testing.expect(!canPruneF32(t_f32, k, 65536, 1024, 32, 128)); // k > 512
    try indexScoreTmaxF32(t_f32, 0x100, k, 0x400, 0x500, 216164, 0x600, 0x700, 152, 32, 128);
    try topkSelectPrunedF32(t_f32, 0x600, 216164, 0x700, 512, 0x500, 0x800, 152, 216164);
    try std.testing.expectEqual(@as(usize, 2), log.items.items.len);
    try std.testing.expectEqualStrings("aux.index_rows_st", log.items.items[0].name);
    try std.testing.expectEqualStrings("aux.topk_pruned_f32", log.items.items[1].name);
    const a0 = log.hipArgs(tri_aux.IndexArgs, 0);
    try std.testing.expect(a0.flags == 0 and a0.out == 0x600 and a0.tmax == 0x700 and a0.rows == 152 and a0.n == 216164);
    const a1 = log.hipArgs(tri_aux.TopkPrunedArgs, 1);
    try std.testing.expect(a1.keys == 0x600 and a1.tmax == 0x700 and a1.out == 0x800 and a1.rows == 152 and a1.k == 512);
}
