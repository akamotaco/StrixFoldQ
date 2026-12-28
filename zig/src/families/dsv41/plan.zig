//! The TP split (DESIGN.md section 2) as the tensors a rank loads, in the Python loader's order and with its keys
//! (weights.py _load / load_block), so the Zig loader reads the lane's rank cache entry by entry.
//!
//! Heads 32 a rank (wq_b columns, wo_a groups, wo_b input rows, sinks), experts' intermediate 1152 a rank (gate and up
//! by output column, down by input row), the head's vocabulary halves, Engram wkv by hash column; the rest replicated.
//! On four nodes the exact 2D split (DESIGN-TP4.md 4.2, weights.py load_block_2d): a node is TP2 rank r inside pair p
//! and keeps pair p's whole 128-column blocks of each of its rank's split outputs; DSpark stays TP2 inside the pair.
const std = @import("std");
const Config = @import("config.zig").Config;
const DType = @import("rank_cache.zig").DType;

/// What a split means for one rank (TP over 1 or 2 nodes).
pub const Split = struct {
    rank: u32,
    world: u32,

    pub fn heads(s: Split, c: Config) usize {
        return c.heads / s.world;
    }
    pub fn groups(s: Split, c: Config) usize {
        return c.o_groups / s.world;
    }
    pub fn inter(s: Split, c: Config) usize {
        return c.expert_width / s.world;
    }
    pub fn vocab(s: Split, c: Config) usize {
        return c.vocab / s.world;
    }
    /// Engram wkv input rows a rank: its hash columns ((n-gram orders - 1) x heads over world) times the head width.
    pub fn engramRows(s: Split, c: Config) usize {
        return (c.engram_ngram - 1) * c.engram_heads / s.world * c.engram_head_dim;
    }
    pub fn range(s: Split, per: usize) [2]usize {
        return .{ s.rank * per, (s.rank + 1) * per };
    }

    // -- each split tensor's ranges here (the loader's and the key list's) ------------------------------------------

    /// wq_b's output columns: the rank's heads.
    pub fn wqB(s: Split, c: Config) [2]usize {
        return s.range(s.heads(c) * c.head_dim);
    }
    /// The heads here, (first, count): wq_b's columns in heads (the sinks' slice, the attention's heads).
    pub fn headSpan(s: Split, c: Config) [2]usize {
        const q = s.wqB(c);
        return .{ q[0] / c.head_dim, (q[1] - q[0]) / c.head_dim };
    }
    /// wo_a's groups here, (first, count).
    pub fn woAGroups(s: Split, c: Config) [2]usize {
        const gl = s.groups(c);
        return .{ s.rank * gl, gl };
    }
    /// wo_b's output columns (null: all of them).
    pub fn woBCols(_: Split, _: Config) ?[2]usize {
        return null;
    }
    /// The experts' parts: the rank's intermediate half (gate/up columns, all hidden down columns).
    pub fn expertParts(s: Split, c: Config) ExpertParts {
        const half = s.range(s.inter(c));
        return .{ .half = half, .gu = half, .dcols = null };
    }
    /// Engram wkv's output columns (null: all of them).
    pub fn engramCols(_: Split, _: Config) ?[2]usize {
        return null;
    }
    /// The head's vocabulary columns here.
    pub fn headCols(s: Split, c: Config) [2]usize {
        return s.range(s.vocab(c));
    }
};

pub const ExpertParts = struct { half: [2]usize, gu: [2]usize, dcols: ?[2]usize };

/// plain(name, dtype)'s key: f"{name}|{dtype}", the dtype as torch prints it.
pub fn plainKey(buf: []u8, tensor: []const u8, dtype: ?DType) ![]const u8 {
    const t = if (dtype) |d| switch (d) {
        .f32 => "torch.float32",
        .f16 => "torch.float16",
        else => return error.UnsupportedDType,
    } else "None";
    return std.fmt.bufPrint(buf, "{s}|{s}", .{ tensor, t });
}

/// Partitioned tensor key for one part (e.g. "dense", "fitq_q", "fitq_s", "fitq_sign"); a range prints as Python's tuple.
pub fn partKey(buf: []u8, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize, part: []const u8) ![]const u8 {
    var cb: [48]u8 = undefined;
    var rb: [48]u8 = undefined;
    const cs = if (cols) |c| try std.fmt.bufPrint(&cb, "({d}, {d})", .{ c[0], c[1] }) else "None";
    const rs = if (rows) |r| try std.fmt.bufPrint(&rb, "({d}, {d})", .{ r[0], r[1] }) else "None";
    return std.fmt.bufPrint(buf, "{s}|{s}|{s}|{s}", .{ prefix, cs, rs, part });
}

test "each split tensor's ranges for TP2" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(arena.allocator(), @import("config.zig").test_config, &why);
    const eq = std.testing.expectEqual;
    const t: Split = .{ .rank = 1, .world = 2 };
    try eq([2]usize{ 16384, 32768 }, t.wqB(c));
    try eq([2]usize{ 32, 32 }, t.headSpan(c));
    try eq([2]usize{ 4, 4 }, t.woAGroups(c));
    try eq(@as(?[2]usize, null), t.woBCols(c));
    try eq(ExpertParts{ .half = .{ 1152, 2304 }, .gu = .{ 1152, 2304 }, .dcols = null }, t.expertParts(c));
    try eq(@as(?[2]usize, null), t.engramCols(c));
    try eq([2]usize{ 64640, 129280 }, t.headCols(c));
}
