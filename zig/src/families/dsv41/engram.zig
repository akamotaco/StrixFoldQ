//! Engram's host side: the n-gram row ids of each position (DeepSeek's engram.py rule, as the served Engram.hashes
//! computes it with numpy) and the FP8 row decode. Rows themselves are read by the I/O module.
const std = @import("std");
const Config = @import("config.zig").Config;
const engram_io = @import("engram_io.zig");

pub const max_layers = 2;
pub const max_ngram = 4;
pub const max_heads = 8;
pub const max_cols = (max_ngram - 1) * max_heads;

/// How Engram n-gram hash columns are split across TP=2 ranks (OPT-6).
/// - `contiguous`: rank 0 owns columns [0..12) (2-gram + half 3-gram), rank 1 owns [12..24) (half 3-gram + 4-gram).
/// - `interleaved`: middle 4-head block (K=[1024..2048)) is swapped across ranks at startup so both ranks own
///   4× 2-gram + 4× 3-gram + 4× 4-gram heads (balanced NVMe cold-miss rate and cache hit rate across nodes).
pub const Shard = enum { contiguous, interleaved };

pub const shard_env = "TF_DS_ENGRAM_SHARD";

/// Parse `TF_DS_ENGRAM_SHARD`: unset/empty/`contiguous` -> `.contiguous`, `interleaved` -> `.interleaved`.
pub fn shardSetting(val: ?[]const u8) error{BadSetting}!Shard {
    const s = val orelse return .contiguous;
    if (s.len == 0 or std.mem.eql(u8, s, "contiguous")) return .contiguous;
    if (std.mem.eql(u8, s, "interleaved")) return .interleaved;
    return error.BadSetting;
}

/// One contiguous global row-ID span `[lo, hi)` owned by a rank in one Engram layer.
pub const RowSpan = struct { lo: u64, hi: u64 };

/// Local hash-column indices (in `engram_wkv` K-block order) owned by `rank` of `world`.
/// For `interleaved` (TP=2, 4-gram, even heads): swaps ONLY the middle K-third (`heads/2` columns)
/// between rank 0 and rank 1 so rank 0 gets `[0..h, 4h..5h, 2h..3h]` and rank 1 gets `[3h..4h, h..2h, 5h..6h]`.
pub fn rankCols(c: Config, rank: usize, world: usize, shard: Shard, out: *[max_cols]u8) error{BadSetting}![]const u8 {
    const cols = (c.engram_ngram - 1) * c.engram_heads;
    if (world == 0 or rank >= world or cols % world != 0 or cols > max_cols) return error.BadSetting;
    const k = cols / world;
    switch (shard) {
        .contiguous => {
            for (0..k) |i| out[i] = @intCast(rank * k + i);
            return out[0..k];
        },
        .interleaved => {
            if (world != 2 or c.engram_ngram != 4 or c.engram_heads % 2 != 0) return error.BadSetting;
            const h = c.engram_heads / 2;
            const blk0: usize = if (rank == 0) 0 else 3 * h;
            const blk1: usize = if (rank == 0) 4 * h else h; // swapped middle third
            const blk2: usize = if (rank == 0) 2 * h else 5 * h;
            for (0..h) |i| {
                out[i] = @intCast(blk0 + i);
                out[h + i] = @intCast(blk1 + i);
                out[2 * h + i] = @intCast(blk2 + i);
            }
            return out[0..k];
        },
    }
}

/// Miller-Rabin with the bases ops._is_prime uses (deterministic far past the bucket sizes).
pub fn isPrime(n: u64) bool {
    if (n < 2) return false;
    const bases = [_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (bases) |p| if (n % p == 0) return n == p;
    var d = n - 1;
    var r: u32 = 0;
    while (d % 2 == 0) : (r += 1) d /= 2;
    outer: for (bases) |a| {
        var x = powMod(a, d, n);
        if (x == 1 or x == n - 1) continue;
        for (0..r - 1) |_| {
            x = mulMod(x, x, n);
            if (x == n - 1) continue :outer;
        }
        return false;
    }
    return true;
}

fn mulMod(a: u64, b: u64, m: u64) u64 {
    return @intCast(@as(u128, a) * b % m);
}

fn powMod(base: u64, e: u64, m: u64) u64 {
    var r: u64 = 1;
    var b = base % m;
    var k = e;
    while (k > 0) : (k >>= 1) {
        if (k & 1 == 1) r = mulMod(r, b, m);
        b = mulMod(b, b, m);
    }
    return r;
}

/// The bucket primes [layer][(ngram - 1) * heads] (ops.engram_primes): for every layer and order, `heads` primes drawn
/// upward from engram_vocab, none reused across the whole table.
pub fn primes(c: Config, out: *[max_layers][max_cols]i64) void {
    var used: [max_layers * max_cols]u64 = undefined;
    var n_used: usize = 0;
    for (0..c.engram_layers.len) |l| {
        for (0..c.engram_ngram - 1) |o| {
            var cur: u64 = c.engram_vocab - 1;
            for (0..c.engram_heads) |h| {
                cur += 1;
                while (!isPrime(cur) or std.mem.indexOfScalar(u64, used[0..n_used], cur) != null) cur += 1;
                used[n_used] = cur;
                n_used += 1;
                out[l][o * c.engram_heads + h] = @intCast(cur);
            }
        }
    }
}

/// Row ids of positions [start, start + n) of a sequence, as the served engine reads Engram tables.
pub const Hasher = struct {
    layers: usize,
    ngram: usize,
    heads: usize,
    primes: [max_layers][max_cols]i64 = undefined,
    prime_inv: [max_layers][max_cols]u64 = undefined,
    prime_neg_adj: [max_layers][max_cols]u64 = undefined,
    offsets: [max_layers][max_cols]i64 = undefined,
    mult: [max_layers][max_ngram]i64,
    /// Token id -> compressed id (the tokenizer-normalized classes engram.py builds; the lane caches them as JSON).
    map: []const i32,
    pad: i64,

    /// `mult`: engram_multipliers (numpy's seeded generator: given, not recomputed); `map`: the compressed token map.
    pub fn init(c: Config, map: []const i32, mult: [max_layers][max_ngram]i64) Hasher {
        var h: Hasher = .{ .layers = c.engram_layers.len, .ngram = c.engram_ngram, .heads = c.engram_heads, .mult = mult, .map = map, .pad = map[c.engram_pad] };
        primes(c, &h.primes);
        for (0..h.layers) |l| {
            var acc: i64 = 0;
            for (0..h.cols()) |k| {
                const p: u64 = @intCast(h.primes[l][k]);
                h.prime_inv[l][k] = @intCast((@as(u128, 1) << 64) / p);
                const rem: u64 = @intCast((@as(u128, 1) << 64) % p);
                h.prime_neg_adj[l][k] = if (rem == 0) 0 else p - rem;
                h.offsets[l][k] = acc;
                acc += h.primes[l][k];
            }
        }
        return h;
    }

    /// Exact Euclidean `@mod(x, p)` for any `x: i64` and `p in [2, 2^63 - 1]` using precomputed Barrett reciprocal.
    /// Replaces 35-90 cycle signed `idiv` with 1 widening multiply + 1 multiply + branchless correction.
    inline fn fastModSigned(x: i64, p_i64: i64, inv: u64, neg_adj: u64) i64 {
        const p: u64 = @intCast(p_i64);
        const u: u64 = @bitCast(x);
        const q: u64 = @intCast((@as(u128, u) * @as(u128, inv)) >> 64);
        var r = u -% q *% p;
        if (r >= p) r -= p;
        if (x < 0) {
            r += neg_adj;
            if (r >= p) r -= p;
        }
        return @intCast(r);
    }

    pub fn cols(h: Hasher) usize {
        return (h.ngram - 1) * h.heads;
    }

    /// Merged ascending global row-ID spans `[lo, hi)` owned by `cols_map` in Engram layer `layer_idx`.
    pub fn rankRowSpans(h: *const Hasher, layer_idx: usize, cols_map: []const u8, table_rows: u64, out: *[4]RowSpan) []const RowSpan {
        if (cols_map.len == 0 or layer_idx >= h.layers) return out[0..0];
        var sorted: [max_cols]u8 = undefined;
        @memcpy(sorted[0..cols_map.len], cols_map);
        std.mem.sort(u8, sorted[0..cols_map.len], {}, std.sort.asc(u8));
        var n_out: usize = 0;
        var run_start: usize = sorted[0];
        var run_end: usize = sorted[0];
        const total_cols = h.cols();
        for (sorted[1..cols_map.len]) |c_u8| {
            const c_idx: usize = c_u8;
            if (c_idx == run_end + 1) {
                run_end = c_idx;
            } else {
                if (n_out < out.len) {
                    const hi: u64 = if (run_end + 1 < total_cols) @intCast(h.offsets[layer_idx][run_end + 1]) else table_rows;
                    out[n_out] = .{ .lo = @intCast(h.offsets[layer_idx][run_start]), .hi = hi };
                    n_out += 1;
                }
                run_start = c_idx;
                run_end = c_idx;
            }
        }
        if (n_out < out.len) {
            const hi: u64 = if (run_end + 1 < total_cols) @intCast(h.offsets[layer_idx][run_end + 1]) else table_rows;
            out[n_out] = .{ .lo = @intCast(h.offsets[layer_idx][run_start]), .hi = hi };
            n_out += 1;
        }
        return out[0..n_out];
    }

    /// `ids`: the whole sequence so far (negative at image positions, which no n-gram reaches across); `out`:
    /// [n][layers][cols_map.len] row ids in `cols_map` slot order, skipping modulo for other ranks' columns.
    pub fn hashesCols(h: Hasher, ids: []const i32, start: usize, n: usize, cols_map: []const u8, out: []i64) void {
        const k = cols_map.len;
        const Entry = struct { slot: u8, col: u8 };
        var by_ord: [max_ngram - 1][max_heads]Entry = undefined;
        var ord_len: [max_ngram - 1]usize = @splat(0);
        for (cols_map, 0..) |c_u8, slot| {
            const ord = c_u8 / h.heads;
            by_ord[ord][ord_len[ord]] = .{ .slot = @intCast(slot), .col = c_u8 };
            ord_len[ord] += 1;
        }
        // Maintain sliding compressed token history so `comp()` is evaluated once per position instead of `ngram` times.
        var hist: [max_ngram]i64 = undefined;
        const ng = h.ngram;
        if (n > 0) {
            for (1..ng) |s| {
                hist[s] = if (start >= s) comp(h, ids[start - s]) else -1;
            }
        }
        for (0..n) |r| {
            const pos = start + r;
            hist[0] = comp(h, ids[pos]);
            var toks: [max_ngram]i64 = undefined;
            var blocked = false;
            for (0..ng) |shift| {
                const src = hist[shift];
                blocked = blocked or pos < shift or src < 0;
                toks[shift] = if (blocked) h.pad else src;
            }
            for (0..h.layers) |l| {
                var rolling: i64 = toks[0] *% h.mult[l][0];
                const base = (r * h.layers + l) * k;
                for (1..ng) |i| {
                    rolling ^= toks[i] *% h.mult[l][i];
                    const ord = i - 1;
                    for (by_ord[ord][0..ord_len[ord]]) |ent| {
                        out[base + ent.slot] = fastModSigned(rolling, h.primes[l][ent.col], h.prime_inv[l][ent.col], h.prime_neg_adj[l][ent.col]) + h.offsets[l][ent.col];
                    }
                }
            }
            var s = ng - 1;
            while (s > 0) : (s -= 1) hist[s] = hist[s - 1];
        }
    }

    /// Directly writes per-layer flat buffers (`layer_outs[l][r * k + slot]`) for layers `0..layer_outs.len`,
    /// avoiding the intermediate `[n][layers][k]` -> `[layers][n][k]` transpose copy.
    pub fn hashesColsSplit(h: Hasher, ids: []const i32, start: usize, n: usize, cols_map: []const u8, layer_outs: []const []i64) void {
        const k = cols_map.len;
        const n_layers = @min(h.layers, layer_outs.len);
        const Entry = struct { slot: u8, col: u8 };
        var by_ord: [max_ngram - 1][max_heads]Entry = undefined;
        var ord_len: [max_ngram - 1]usize = @splat(0);
        for (cols_map, 0..) |c_u8, slot| {
            const ord = c_u8 / h.heads;
            by_ord[ord][ord_len[ord]] = .{ .slot = @intCast(slot), .col = c_u8 };
            ord_len[ord] += 1;
        }
        var hist: [max_ngram]i64 = undefined;
        const ng = h.ngram;
        if (n > 0) {
            for (1..ng) |s| {
                hist[s] = if (start >= s) comp(h, ids[start - s]) else -1;
            }
        }
        for (0..n) |r| {
            const pos = start + r;
            hist[0] = comp(h, ids[pos]);
            var toks: [max_ngram]i64 = undefined;
            var blocked = false;
            for (0..ng) |shift| {
                const src = hist[shift];
                blocked = blocked or pos < shift or src < 0;
                toks[shift] = if (blocked) h.pad else src;
            }
            const base = r * k;
            for (0..n_layers) |l| {
                var rolling: i64 = toks[0] *% h.mult[l][0];
                const dst = layer_outs[l];
                for (1..ng) |i| {
                    rolling ^= toks[i] *% h.mult[l][i];
                    const ord = i - 1;
                    for (by_ord[ord][0..ord_len[ord]]) |ent| {
                        dst[base + ent.slot] = fastModSigned(rolling, h.primes[l][ent.col], h.prime_inv[l][ent.col], h.prime_neg_adj[l][ent.col]) + h.offsets[l][ent.col];
                    }
                }
            }
            var s = ng - 1;
            while (s > 0) : (s -= 1) hist[s] = hist[s - 1];
        }
    }

    /// Directly computes row ids for a single Engram layer `l` into flat `out[r * k + slot]`.
    pub fn hashesColsLayer(h: Hasher, ids: []const i32, start: usize, n: usize, l: usize, cols_map: []const u8, out: []i64) void {
        const k = cols_map.len;
        const Entry = struct { slot: u8, col: u8 };
        var by_ord: [max_ngram - 1][max_heads]Entry = undefined;
        var ord_len: [max_ngram - 1]usize = @splat(0);
        for (cols_map, 0..) |c_u8, slot| {
            const ord = c_u8 / h.heads;
            by_ord[ord][ord_len[ord]] = .{ .slot = @intCast(slot), .col = c_u8 };
            ord_len[ord] += 1;
        }
        var hist: [max_ngram]i64 = undefined;
        const ng = h.ngram;
        if (n > 0) {
            for (1..ng) |s| {
                hist[s] = if (start >= s) comp(h, ids[start - s]) else -1;
            }
        }
        for (0..n) |r| {
            const pos = start + r;
            hist[0] = comp(h, ids[pos]);
            var toks: [max_ngram]i64 = undefined;
            var blocked = false;
            for (0..ng) |shift| {
                const src = hist[shift];
                blocked = blocked or pos < shift or src < 0;
                toks[shift] = if (blocked) h.pad else src;
            }
            var rolling: i64 = toks[0] *% h.mult[l][0];
            const base = r * k;
            for (1..ng) |i| {
                rolling ^= toks[i] *% h.mult[l][i];
                const ord = i - 1;
                for (by_ord[ord][0..ord_len[ord]]) |ent| {
                    out[base + ent.slot] = fastModSigned(rolling, h.primes[l][ent.col], h.prime_inv[l][ent.col], h.prime_neg_adj[l][ent.col]) + h.offsets[l][ent.col];
                }
            }
            var s = ng - 1;
            while (s > 0) : (s -= 1) hist[s] = hist[s - 1];
        }
    }

    /// `ids`: the whole sequence so far (negative at image positions, which no n-gram reaches across); `out`:
    /// [n][layers][hi - lo] row ids for columns [lo, hi) only, skipping @mod for other ranks' columns.
    pub fn hashesRange(h: Hasher, ids: []const i32, start: usize, n: usize, lo: usize, hi: usize, out: []i64) void {
        var cmap: [max_cols]u8 = undefined;
        const k = hi - lo;
        for (0..k) |i| cmap[i] = @intCast(lo + i);
        h.hashesCols(ids, start, n, cmap[0..k], out);
    }

    /// `ids`: the whole sequence so far (negative at image positions, which no n-gram reaches across); `out`:
    /// [n][layers][cols] row ids, each offset into its layer's table.
    pub fn hashes(h: Hasher, ids: []const i32, start: usize, n: usize, out: []i64) void {
        h.hashesRange(ids, start, n, 0, h.cols(), out);
    }

    fn comp(h: Hasher, id: i32) i64 {
        return if (id < 0) -1 else h.map[@intCast(id)];
    }
};

/// One row's FP8 E4M3 values times their E8M0 scale (one a 32) rounded to bf16, as Engram._decode does on the GPU:
/// the value exactly in fp32, times 2^(scale - 127), then round to nearest even.
pub fn decodeRow(w: []const u8, s: []const u8, out: []u16) void {
    // the same products: each byte's value from a table of e4m3, each 32's scale once
    var i: usize = 0;
    while (i < w.len) : (i += 32) {
        const p = pow2(@as(i32, s[i / 32]) - 127);
        const end = @min(w.len, i + 32);
        for (w[i..end], out[i..end]) |b, *o| o.* = bf16(e4m3_table[b] * p);
    }
}

/// One row's FITQ int8row values: uint8 u (centered at 128) times one fp16 row scale (2 bytes little-endian),
/// rounded to bf16. Uses 16-wide SIMD for finite scales (0-bit identical to scalar `bf16(sc * v)`).
pub fn decodeRowInt8Row(w: []const u8, s: []const u8, out: []u16) void {
    const h: f16 = @bitCast(std.mem.readInt(u16, s[0..2], .little));
    const sc: f32 = @floatCast(h);
    var i: usize = 0;
    if (std.math.isFinite(sc)) {
        const V = 16;
        const sc_v: @Vector(V, f32) = @splat(sc);
        const bias_v: @Vector(V, i32) = @splat(128);
        const r0_v: @Vector(V, u32) = @splat(0x7fff);
        const one_v: @Vector(V, u32) = @splat(1);
        const sh16: @Vector(V, u5) = @splat(16);
        while (i + V <= w.len) : (i += V) {
            const bv: @Vector(V, u8) = w[i..][0..V].*;
            const iv: @Vector(V, i32) = @as(@Vector(V, i32), bv) - bias_v;
            const prod: @Vector(V, f32) = sc_v * @as(@Vector(V, f32), @floatFromInt(iv));
            const u: @Vector(V, u32) = @bitCast(prod);
            const res: @Vector(V, u16) = @intCast((u +% r0_v +% ((u >> sh16) & one_v)) >> sh16);
            out[i..][0..V].* = res;
        }
    }
    for (w[i..], out[i..]) |b, *o| {
        const v: f32 = @floatFromInt(@as(i32, b) - 128);
        o.* = bf16(sc * v);
    }
}

pub fn decodeRowFmt(fmt: engram_io.Format, w: []const u8, s: []const u8, out: []u16) void {
    switch (fmt) {
        .fp8_e4m3 => decodeRow(w, s, out),
        .int8row => decodeRowInt8Row(w, s, out),
    }
}

/// e4m3 of every byte.
const e4m3_table: [256]f32 = blk: {
    @setEvalBranchQuota(20000);
    var t: [256]f32 = undefined;
    for (&t, 0..) |*x, b| x.* = e4m3(@intCast(b));
    break :blk t;
};

/// decodeRowFmt over m rows (row_w values and row_s scales each, rows back to back), on `threads` threads when the rows
/// are many (a prompt chunk's: 2,048 rows x 12 columns), else on this one.
pub fn decodeRowsFmt(fmt: engram_io.Format, w: []const u8, s: []const u8, out: []u16, m: usize, row_w: usize, row_s: usize, threads: usize) void {
    const Part = struct {
        fn run(pf: engram_io.Format, pw: []const u8, ps: []const u8, po: []u16, lo: usize, hi: usize, rw: usize, rs: usize) void {
            for (lo..hi) |i| decodeRowFmt(pf, pw[i * rw ..][0..rw], ps[i * rs ..][0..rs], po[i * rw ..][0..rw]);
        }
    };
    const n = if (m * row_w < 1 << 20) 1 else @min(threads, max_decode_threads);
    if (n <= 1) return Part.run(fmt, w, s, out, 0, m, row_w, row_s);
    var th: [max_decode_threads]?std.Thread = @splat(null);
    const per = (m + n - 1) / n;
    for (1..n) |k| {
        const lo = @min(m, k * per);
        const hi = @min(m, lo + per);
        th[k] = std.Thread.spawn(.{}, Part.run, .{ fmt, w, s, out, lo, hi, row_w, row_s }) catch null;
        if (th[k] == null) Part.run(fmt, w, s, out, lo, hi, row_w, row_s);
    }
    Part.run(fmt, w, s, out, 0, @min(m, per), row_w, row_s);
    for (th[1..n]) |t| if (t) |x| x.join();
}

pub fn decodeRows(w: []const u8, s: []const u8, out: []u16, m: usize, row_w: usize, row_s: usize, threads: usize) void {
    decodeRowsFmt(.fp8_e4m3, w, s, out, m, row_w, row_s, threads);
}
const max_decode_threads = 16;

/// 2^e as fp32 (subnormal below 2^-126, infinity from 2^128).
fn pow2(e: i32) f32 {
    if (e >= 128) return std.math.inf(f32);
    if (e >= -126) return @bitCast(@as(u32, @intCast(e + 127)) << 23);
    if (e >= -149) return @bitCast(@as(u32, 1) << @intCast(e + 149));
    return 0;
}

/// An FP8 E4M3 (fn: no infinities, 0x7f / 0xff are NaN) byte as fp32.
pub fn e4m3(b: u8) f32 {
    const sign: f32 = if (b & 0x80 != 0) -1 else 1;
    const exp: u32 = (b >> 3) & 0xf;
    const man: u32 = b & 7;
    if (exp == 15 and man == 7) return std.math.nan(f32);
    const mag: f32 = if (exp == 0)
        @as(f32, @floatFromInt(man)) * 0x1p-9
    else
        (1.0 + @as(f32, @floatFromInt(man)) / 8.0) * pow2(@as(i32, @intCast(exp)) - 7);
    return sign * mag;
}

/// fp32 -> bf16, round to nearest even; NaN becomes c10's canonical 0x7fc0.
pub fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return 0x7fc0;
    const round = 0x7fff + ((u >> 16) & 1);
    return @intCast((u +% round) >> 16);
}

test "the table decode is the per-value decode for every byte and scale" {
    var w: [64]u8 = undefined;
    var out: [64]u16 = undefined;
    for (0..4) |q| {
        for (&w, 0..) |*b, i| b.* = @intCast((q * 64 + i) & 0xff);
        for ([_]u8{ 0, 1, 100, 127, 130, 200, 254, 255 }) |sc| {
            const s = [_]u8{ sc, sc +% 3 };
            decodeRow(&w, &s, &out);
            for (w, out, 0..) |b, o, i| {
                const e: i32 = @as(i32, s[i / 32]) - 127;
                try std.testing.expectEqual(bf16(e4m3(b) * pow2(e)), o);
            }
        }
    }
    var big_w: [40 * 512]u8 = undefined;
    var big_s: [40 * 16]u8 = undefined;
    var a: [40 * 512]u16 = undefined;
    var b2: [40 * 512]u16 = undefined;
    for (&big_w, 0..) |*x, i| x.* = @intCast((i * 37) & 0xff);
    for (&big_s, 0..) |*x, i| x.* = @intCast(100 + (i % 50));
    for (0..40) |r| decodeRow(big_w[r * 512 ..][0..512], big_s[r * 16 ..][0..16], a[r * 512 ..][0..512]);
    decodeRows(&big_w, &big_s, &b2, 40, 512, 16, 4);
    try std.testing.expectEqualSlices(u16, &a, &b2);
}

test "primes are drawn upward from the vocabulary size and never repeat" {
    try std.testing.expect(isPrime(2) and isPrime(16000057) and !isPrime(16000000) and !isPrime(1));
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    var p: [max_layers][max_cols]i64 = undefined;
    primes(c, &p);
    try std.testing.expect(p[0][0] >= 16000000 and isPrime(@intCast(p[0][0])));
    try std.testing.expect(p[0][1] > p[0][0] and p[0][8] > p[0][7]); // the next order skips every prime taken
    try std.testing.expect(p[1][0] > p[0][7]);
}

test "a hash row by hand: bigram to 4-gram over a two-layer toy table" {
    var why: @import("config.zig").Why = .{};
    var c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    c.engram_vocab = 10;
    c.engram_heads = 1;
    c.engram_pad = 0;
    const map = [_]i32{ 7, 1, 2, 3, 4, 5 };
    const h = Hasher.init(c, &map, .{ .{ 3, 5, 7, 9 }, .{ 11, 13, 15, 17 } });
    // primes from 10 up, unique across the table: 11, 13, 17 (layer 0), 19, 23, 29 (layer 1)
    try std.testing.expectEqual(@as(i64, 11), h.primes[0][0]);
    try std.testing.expectEqual(@as(i64, 29), h.primes[1][2]);
    var out: [2 * 2 * 3]i64 = undefined;
    h.hashes(&.{ 1, 2, 3 }, 1, 2, &out);
    // position 1: toks [2, 1, pad 7, pad 7] (shift 2 runs past the start), layer 0: 2*3 ^ 1*5 = 3 -> % 11 = 3
    try std.testing.expectEqual(@as(i64, 3), out[0]);
    // layer 0, 3-gram: 3 ^ 7*7 = 50 -> % 13 = 11, + offset 11
    try std.testing.expectEqual(@as(i64, 11 + 11), out[1]);
    // position 2 with an image id in front: [3, -1 -> pad...] then every later shift is padded
    var dead: [2 * 3]i64 = undefined;
    h.hashes(&.{ 1, -1, 3 }, 2, 1, &dead);
    try std.testing.expectEqual(@as(i64, @mod(3 * 3 ^ 7 * 5, 11)), dead[0]);
}

test "hashesRange matches hashes bit-for-bit across TP=2 rank slices (including blocked image tokens)" {
    var why: @import("config.zig").Why = .{};
    var c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    c.engram_vocab = 100;
    c.engram_heads = 8;
    c.engram_pad = 0;
    const map = [_]i32{ 7, 11, 22, 33, 44, 55, 66 };
    const h = Hasher.init(c, &map, .{ .{ 3, 5, 7, 9 }, .{ 11, 13, 15, 17 } });
    const seq = [_]i32{ 1, 2, 3, -1, 4, 5, 6, 2 };
    const cols = h.cols();
    const k = cols / 2;
    var full: [6 * 2 * 24]i64 = undefined;
    var r0: [6 * 2 * 12]i64 = undefined;
    var r1: [6 * 2 * 12]i64 = undefined;
    h.hashes(&seq, 2, 6, &full);
    h.hashesRange(&seq, 2, 6, 0, k, &r0);
    h.hashesRange(&seq, 2, 6, k, cols, &r1);
    for (0..6) |row| {
        for (0..2) |l| {
            const fbase = (row * 2 + l) * cols;
            const sbase = (row * 2 + l) * k;
            try std.testing.expectEqualSlices(i64, full[fbase .. fbase + k], r0[sbase .. sbase + k]);
            try std.testing.expectEqualSlices(i64, full[fbase + k .. fbase + cols], r1[sbase .. sbase + k]);
        }
    }
}

test "FP8 rows decode as the GPU does: exact values, power-of-two scales, bf16 rounding" {
    try std.testing.expectEqual(@as(f32, 448), e4m3(0x7e));
    try std.testing.expectEqual(@as(f32, -0x1p-9), e4m3(0x81));
    try std.testing.expect(std.math.isNan(e4m3(0x7f)));
    var out: [32]u16 = undefined;
    const w: [32]u8 = @splat(0x38); // 1.0
    decodeRow(&w, &.{127 + 3}, &out);
    try std.testing.expectEqual(@as(u16, 0x4100), out[0]); // 8.0
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(@bitCast(@as(u32, 0x3f808000)))); // a tie rounds to even
    try std.testing.expectEqual(@as(u16, 0x3f82), bf16(@bitCast(@as(u32, 0x3f818000))));
}

test "FITQ int8row rows decode as HalfToFloat(scale) * (u8 - 128) rounded to bf16" {
    const sc_f16: f16 = 0.25;
    var s: [2]u8 = undefined;
    std.mem.writeInt(u16, &s, @bitCast(sc_f16), .little);
    const w = [_]u8{ 128, 132, 124, 255, 0 };
    var out: [5]u16 = undefined;
    decodeRowInt8Row(&w, &s, &out);
    try std.testing.expectEqual(bf16(0.0), out[0]);
    try std.testing.expectEqual(bf16(1.0), out[1]);
    try std.testing.expectEqual(bf16(-1.0), out[2]);
    try std.testing.expectEqual(bf16(0.25 * 127.0), out[3]);
    try std.testing.expectEqual(bf16(0.25 * -128.0), out[4]);
    var out2: [5]u16 = undefined;
    decodeRowsFmt(.int8row, &w, &s, &out2, 1, 5, 2, 1);
    try std.testing.expectEqualSlices(u16, &out, &out2);
}

test "OPT-6 interleaved sharding: rankCols, rankRowSpans, and hashesCols cover all 24 heads symmetrically" {
    try std.testing.expectEqual(Shard.contiguous, try shardSetting(null));
    try std.testing.expectEqual(Shard.contiguous, try shardSetting("contiguous"));
    try std.testing.expectEqual(Shard.interleaved, try shardSetting("interleaved"));
    try std.testing.expectError(error.BadSetting, shardSetting("bogus"));

    var why: @import("config.zig").Why = .{};
    var c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    c.engram_vocab = 100;
    c.engram_heads = 8;
    c.engram_ngram = 4;
    c.engram_pad = 0;

    var m0_buf: [max_cols]u8 = undefined;
    var m1_buf: [max_cols]u8 = undefined;
    const m0 = try rankCols(c, 0, 2, .interleaved, &m0_buf);
    const m1 = try rankCols(c, 1, 2, .interleaved, &m1_buf);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3, 16, 17, 18, 19, 8, 9, 10, 11 }, m0);
    try std.testing.expectEqualSlices(u8, &.{ 12, 13, 14, 15, 4, 5, 6, 7, 20, 21, 22, 23 }, m1);

    const map = [_]i32{ 7, 11, 22, 33, 44, 55, 66 };
    const h = Hasher.init(c, &map, .{ .{ 3, 5, 7, 9 }, .{ 11, 13, 15, 17 } });
    const seq = [_]i32{ 1, 2, 3, -1, 4, 5, 6, 2 };
    var full: [6 * 2 * 24]i64 = undefined;
    var r0: [6 * 2 * 12]i64 = undefined;
    var r1: [6 * 2 * 12]i64 = undefined;
    h.hashes(&seq, 2, 6, &full);
    h.hashesCols(&seq, 2, 6, m0, &r0);
    h.hashesCols(&seq, 2, 6, m1, &r1);
    for (0..6) |row| {
        for (0..2) |l| {
            const fbase = (row * 2 + l) * 24;
            const sbase = (row * 2 + l) * 12;
            for (m0, 0..) |col, slot| try std.testing.expectEqual(full[fbase + col], r0[sbase + slot]);
            for (m1, 0..) |col, slot| try std.testing.expectEqual(full[fbase + col], r1[sbase + slot]);
        }
    }

    // 3 disjoint spans per rank, partitioning [0, total_rows) cleanly with zero overlap.
    const total_rows: u64 = @intCast(h.offsets[0][23] + h.primes[0][23]);
    var sp0_buf: [4]RowSpan = undefined;
    var sp1_buf: [4]RowSpan = undefined;
    const sp0 = h.rankRowSpans(0, m0, total_rows, &sp0_buf);
    const sp1 = h.rankRowSpans(0, m1, total_rows, &sp1_buf);
    try std.testing.expectEqual(@as(usize, 3), sp0.len);
    try std.testing.expectEqual(@as(usize, 3), sp1.len);
    try std.testing.expectEqual(@as(u64, 0), sp0[0].lo);
    try std.testing.expectEqual(sp0[0].hi, sp1[0].lo);
    try std.testing.expectEqual(sp1[0].hi, sp0[1].lo);
    try std.testing.expectEqual(sp0[1].hi, sp1[1].lo);
    try std.testing.expectEqual(sp1[1].hi, sp0[2].lo);
    try std.testing.expectEqual(sp0[2].hi, sp1[2].lo);
    try std.testing.expectEqual(total_rows, sp1[2].hi);
}

test "fastModSigned matches @mod across edge cases and hashesColsSplit/Layer match hashesCols" {
    // Exhaustive edge-case check on Barrett signed Euclidean modulo
    const ps = [_]i64{ 2, 3, 7, 17, 1009, 15999997, 16000057, 1_000_000_007, (1 << 62) - 57 };
    const xs = [_]i64{
        0, 1, -1, 2, -2, 7, -7, 15999997, -15999997, 15999996, -15999996, 15999998, -15999998,
        std.math.maxInt(i64), std.math.maxInt(i64) - 1, std.math.minInt(i64), std.math.minInt(i64) + 1,
        0x1234_5678_9abc_def0, -0x1234_5678_9abc_def0,
    };
    for (ps) |p_i64| {
        const p: u64 = @intCast(p_i64);
        const inv: u64 = @intCast((@as(u128, 1) << 64) / p);
        const rem: u64 = @intCast((@as(u128, 1) << 64) % p);
        const neg_adj: u64 = if (rem == 0) 0 else p - rem;
        for (xs) |x| {
            try std.testing.expectEqual(@mod(x, p_i64), Hasher.fastModSigned(x, p_i64, inv, neg_adj));
        }
        var prng = std.Random.DefaultPrng.init(0xdeadbeef ^ p);
        const rng = prng.random();
        for (0..500) |_| {
            const x: i64 = rng.int(i64);
            try std.testing.expectEqual(@mod(x, p_i64), Hasher.fastModSigned(x, p_i64, inv, neg_adj));
        }
    }

    // hashesColsSplit and hashesColsLayer 0-bit parity against hashesCols
    var why: @import("config.zig").Why = .{};
    var c = try @import("config.zig").parse(std.testing.allocator, @import("config.zig").test_config, &why);
    c.engram_ngram = 4;
    c.engram_heads = 8;
    c.engram_vocab = 1009;
    c.engram_pad = 0;
    const map = [_]i32{ 7, 11, 22, 33, 44, 55, 66 };
    const h = Hasher.init(c, &map, .{ .{ -3, 5, -7, 9 }, .{ 11, -13, 15, -17 } });
    const seq = [_]i32{ 1, 2, 3, -1, 4, 5, 6, 2, 0, 3 };
    var m0_buf: [max_cols]u8 = undefined;
    const m0 = try rankCols(c, 0, 2, .interleaved, &m0_buf);
    for ([_]usize{ 0, 1, 2, 3, 5 }) |st| {
        const n = seq.len - st;
        var ref: [10 * 2 * 12]i64 = undefined;
        var out0: [10 * 12]i64 = undefined;
        var out1: [10 * 12]i64 = undefined;
        var l1_only: [10 * 12]i64 = undefined;
        h.hashesCols(&seq, st, n, m0, ref[0 .. n * 2 * 12]);
        h.hashesColsSplit(&seq, st, n, m0, &.{ out0[0 .. n * 12], out1[0 .. n * 12] });
        h.hashesColsLayer(&seq, st, n, 1, m0, l1_only[0 .. n * 12]);
        for (0..n) |r| {
            try std.testing.expectEqualSlices(i64, ref[(r * 2 + 0) * 12 ..][0..12], out0[r * 12 ..][0..12]);
            try std.testing.expectEqualSlices(i64, ref[(r * 2 + 1) * 12 ..][0..12], out1[r * 12 ..][0..12]);
            try std.testing.expectEqualSlices(i64, out1[r * 12 ..][0..12], l1_only[r * 12 ..][0..12]);
        }
    }
}

test "SIMD decodeRowInt8Row matches scalar bf16(sc * v) for all 256 bytes and edge f16 scales" {
    var w: [261]u8 = undefined; // includes non-multiple-of-16 tail
    for (&w, 0..) |*b, i| b.* = @intCast(i & 0xff);
    var out: [261]u16 = undefined;
    const scale_bits = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // min subnormal
        0x03ff, // max subnormal
        0x3c00, // +1.0
        0xbc00, // -1.0
        0x2e66, // ~0.1
        0x7bff, // max finite f16 (65504)
        0xfbff, // -65504
        0x7c00, // +inf
        0xfc00, // -inf
        0x7e00, // NaN
    };
    for (scale_bits) |sb| {
        var s: [2]u8 = undefined;
        std.mem.writeInt(u16, &s, sb, .little);
        decodeRowInt8Row(&w, &s, &out);
        const h_sc: f16 = @bitCast(sb);
        const sc: f32 = @floatCast(h_sc);
        for (w, out) |b, got| {
            const want = bf16(sc * @as(f32, @floatFromInt(@as(i32, b) - 128)));
            try std.testing.expectEqual(want, got);
        }
    }
}
