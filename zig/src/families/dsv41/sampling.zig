//! The served target sampler of a decode or verify row (tensorfold.cuda.sampling.sample_rows with
//! exact_sampling.choose_rows): temperature 0 takes the row's argmax (the first of equal values). Otherwise, with top_k
//! > 0, the row's top_k + MARGIN largest logits (torch.topk's set; of equal values the lower ids) ordered by value, then
//! id (np.lexsort), the first top_k of them; each candidate's score is its logit over the temperature plus a Gumbel draw
//! keyed by (seed, position, token id) through a splitmix64 chain, so a verify row draws as the serial run at its
//! position. top_p sets the scores past the smallest prefix whose probability mass reaches top_p to -inf (the scaled
//! logits' exp over their sum: numpy's pairwise sum, then cumulative sums in order); min_p those under ln(min_p) of the
//! top. The token is the first best score. float64 as numpy computes it on the served image (numpy 2.1: its exp and log
//! are libm's, a row's sum of 20 its 8-accumulator pairwise sum; zrec np_libm.py).
const std = @import("std");

/// exact_sampling.Sampling (the served lane's defaults: temperature 1.0, top_k 20, top_p 0.95, min_p 0).
pub const Sampling = struct {
    seed: u64,
    temperature: f64 = 1.0,
    top_k: usize = 20,
    top_p: f64 = 0.95,
    min_p: f64 = 0.0,
    repetition_penalty: f64 = 1.0,
    frequency_penalty: f64 = 0.0,
    presence_penalty: f64 = 0.0,
    penalty_window: u32 = 128,

    pub fn hasPenalty(s: Sampling) bool {
        return s.repetition_penalty != 1.0 or s.frequency_penalty != 0.0 or s.presence_penalty != 0.0;
    }
};

/// Recent generated tokens across committed `emitted` + speculative `drafts` preceding the row being drawn.
pub const Recent = struct {
    emitted: []const u32 = &.{},
    drafts: []const i32 = &.{},

    pub fn len(rc: Recent) usize {
        return rc.emitted.len + rc.drafts.len;
    }
};

/// Apply standard repetition/frequency/presence penalties to one candidate logit given its window count.
pub fn penalize(logit: f32, count: u32, s: Sampling) f32 {
    if (count == 0 or std.math.isNan(logit)) return logit;
    var v: f64 = @floatCast(logit);
    if (s.repetition_penalty != 1.0) {
        v = if (v > 0.0) v / s.repetition_penalty else v * s.repetition_penalty;
    }
    if (s.frequency_penalty != 0.0) v -= s.frequency_penalty * @as(f64, @floatFromInt(count));
    if (s.presence_penalty != 0.0) v -= s.presence_penalty;
    return @floatCast(v);
}

/// Apply sliding-window repetition penalties to `values[0..n]` / `ids[0..n]` (n <= 64) in O(n + window) with zero allocs,
/// then re-sort into descending penalized logit / ascending id order. Operating over the global Top-64 guarantees
/// 0-bit parity between full-vocab (`sampleRowWithRecent`) and per-rank Top-64 (`sampleFromTopk64MetaWithRecent`)
/// for every possible logit distribution across any TP world size (every global Top-64 token is guaranteed to be
/// present in its owning rank's local Top-64).
pub fn applyRecentPenalties(values: []f32, ids: []i64, recent: Recent, s: Sampling) void {
    const n = values.len;
    if (n == 0 or !s.hasPenalty()) return;
    const total = recent.len();
    if (total == 0) return;
    const win: usize = if (s.penalty_window == 0) 128 else @as(usize, s.penalty_window);
    const start = total -| win;

    // 128-slot open-addressed table for <= 64 candidate IDs (load factor <= 0.5, O(1) probe).
    std.debug.assert(n <= max_candidates);
    var slot_id: [128]u32 = @splat(std.math.maxInt(u32));
    var slot_idx: [128]u8 = @splat(0);
    var counts: [max_candidates]u32 = @splat(0);
    for (ids[0..n], 0..) |raw_id, idx| {
        if (raw_id < 0 or raw_id >= std.math.maxInt(u32)) continue;
        const id: u32 = @intCast(raw_id);
        var h: usize = @intCast((id *% 2654435761) >> 25);
        while (slot_id[h] != std.math.maxInt(u32) and slot_id[h] != id) h = (h + 1) & 127;
        if (slot_id[h] == std.math.maxInt(u32)) {
            slot_id[h] = id;
            slot_idx[h] = @intCast(idx);
        }
    }

    const bump = struct {
        inline fn add(table_id: *const [128]u32, table_idx: *const [128]u8, cnt: *[max_candidates]u32, tok: u32) void {
            if (tok == std.math.maxInt(u32)) return;
            var h: usize = @intCast((tok *% 2654435761) >> 25);
            while (true) {
                const cur = table_id[h];
                if (cur == tok) {
                    cnt[table_idx[h]] += 1;
                    return;
                }
                if (cur == std.math.maxInt(u32)) return;
                h = (h + 1) & 127;
            }
        }
    }.add;

    if (start < recent.emitted.len) {
        for (recent.emitted[start..]) |t| bump(&slot_id, &slot_idx, &counts, t);
    }
    const d_start = if (start > recent.emitted.len) start - recent.emitted.len else 0;
    for (recent.drafts[d_start..]) |t| {
        if (t >= 0) bump(&slot_id, &slot_idx, &counts, @intCast(t));
    }

    var changed = false;
    for (0..n) |j| {
        if (counts[j] > 0) {
            values[j] = penalize(values[j], counts[j], s);
            changed = true;
        }
    }
    if (!changed) return;

    // Insertion sort back into lexsort order: descending penalized logit, then ascending id.
    for (1..n) |i| {
        const v = values[i];
        const id = ids[i];
        var j: usize = i;
        while (j > 0 and before(v, id, values[j - 1], ids[j - 1])) : (j -= 1) {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
        }
        values[j] = v;
        ids[j] = id;
    }
}

/// exact_sampling.MARGIN: candidates beyond top_k read from the GPU.
pub const margin = 8;
/// The candidates a row takes at most here (top_k + MARGIN).
pub const max_candidates = 64;

extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

fn mix(x0: u64) u64 {
    var x = x0;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// The key's bits: a splitmix64 chain over (seed, position, token id).
pub fn keyBits(seed: u64, position: u64, id: u64) u64 {
    var x = mix(seed +% 0x9E3779B97F4A7C15);
    x = mix(x ^ (position *% 0xD1B54A32D192ED03));
    return mix(x ^ id);
}

/// exact_sampling.uniform: a (0, 1) double from a splitmix64 hash of (seed, position, token id).
pub fn uniform(seed: u64, position: u64, id: u64) f64 {
    return @as(f64, @floatFromInt(keyBits(seed, position, id) >> 11)) * 0x1p-53 + 0x1p-54;
}

/// numpy's pairwise sum of a contiguous float64 row (umath pairwise_sum, under its 128-element block).
pub fn pairwiseSum(a: []const f64) f64 {
    const n = a.len;
    if (n < 8) {
        var res: f64 = 0.0;
        for (a) |v| res += v;
        return res;
    }
    std.debug.assert(n <= 128);
    var r: [8]f64 = a[0..8].*;
    var i: usize = 8;
    while (i < n - n % 8) : (i += 8) {
        for (0..8) |j| r[j] += a[i + j];
    }
    var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while (i < n) : (i += 1) res += a[i];
    return res;
}

/// a before b in np.lexsort((ids, -values))'s order: the larger value, then the lower id.
fn before(va: f32, ia: i64, vb: f32, ib: i64) bool {
    return va > vb or (va == vb and ia < ib);
}

/// The row's first `count` (value, id) in that order: torch.topk's set (of equal values the lower ids) as np.lexsort
/// orders it.
pub fn topCandidates(row: []const f32, count: usize, values: []f32, ids: []i64) usize {
    const k = @min(count, row.len);
    var n: usize = 0;
    for (row, 0..) |v, i| {
        const id: i64 = @intCast(i);
        if (n == k and !before(v, id, values[k - 1], ids[k - 1])) continue;
        // insert in order, dropping the last when full
        var j: usize = if (n < k) n else k - 1;
        while (j > 0 and before(v, id, values[j - 1], ids[j - 1])) : (j -= 1) {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
        }
        values[j] = v;
        ids[j] = id;
        if (n < k) n += 1;
    }
    return n;
}

/// The first index of the largest value (np.argmax / torch.argmax on a row without NaN).
pub fn argmax(row: []const f32) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (v > row[best]) best = i;
    }
    return best;
}

/// sample_rows for one row of fp32 logits at absolute position `position`: the token.
pub fn sampleRow(row: []const f32, position: u64, s: Sampling) !i64 {
    return sampleRowWithRecent(row, position, s, .{});
}

/// `sampleRow` with optional sliding-window repetition penalties over `recent`.
pub fn sampleRowWithRecent(row: []const f32, position: u64, s: Sampling, recent: Recent) !i64 {
    const penal = s.hasPenalty() and recent.len() > 0;
    if (s.temperature <= 0 and !penal) return @intCast(argmax(row));
    if (s.temperature > 0) {
        if (s.top_k == 0) return error.NeedsTopK; // the nucleus path (top_k off: a model setting only top_p), not ported
        if (s.top_k + margin > max_candidates) return error.TooManyCandidates;
    }
    if (penal) {
        var values: [max_candidates]f32 = undefined;
        var ids: [max_candidates]i64 = undefined;
        const count = @min(row.len, max_candidates);
        const width = topCandidates(row, count, &values, &ids);
        if (width == 0) return 0;
        applyRecentPenalties(values[0..width], ids[0..width], recent, s);
        if (s.temperature <= 0) return ids[0];
        const k = @max(1, @min(s.top_k, width));
        return chooseAmong(values[0..k], ids[0..k], position, s);
    }
    const count = @min(row.len, s.top_k + margin);
    var values: [max_candidates]f32 = undefined;
    var ids: [max_candidates]i64 = undefined;
    const width = topCandidates(row, count, &values, &ids);
    const k = @max(1, @min(s.top_k, width));
    return chooseAmong(values[0..k], ids[0..k], position, s);
}

/// choose_rows on a row's first top_k candidates, already in lexsort's order (a constrained draw passes the best
/// tokens its grammar allows): the token.
pub fn chooseAmong(values: []const f32, ids: []const i64, position: u64, s: Sampling) i64 {
    const k = values.len;
    std.debug.assert(k >= 1 and k <= max_candidates and ids.len == k);
    const t = @max(s.temperature, 1e-6);
    var scaled: [max_candidates]f64 = undefined;
    var score: [max_candidates]f64 = undefined;
    for (0..k) |j| {
        scaled[j] = @as(f64, values[j]) / t;
        const u = uniform(s.seed, position, @bitCast(ids[j]));
        score[j] = scaled[j] - log(-log(u));
    }
    if (0.0 < s.top_p and s.top_p < 1.0) {
        var mx = scaled[0];
        for (scaled[1..k]) |v| mx = @max(mx, v);
        var probs: [max_candidates]f64 = undefined;
        for (0..k) |j| probs[j] = exp(scaled[j] - mx);
        const sum = pairwiseSum(probs[0..k]);
        for (0..k) |j| probs[j] /= sum;
        var acc: f64 = 0.0;
        var below: usize = 0;
        for (0..k) |j| {
            acc += probs[j];
            if (acc < s.top_p) below += 1;
        }
        const keep = @min(k, below + 1);
        for (keep..k) |j| score[j] = -std.math.inf(f64);
    }
    if (s.min_p > 0.0) {
        const floor = scaled[0] + log(s.min_p);
        for (0..k) |j| {
            if (scaled[j] < floor) score[j] = -std.math.inf(f64);
        }
    }
    var best: usize = 0;
    for (0..k) |j| {
        if (score[j] > score[best]) best = j;
    }
    return ids[best];
}

/// Phase 9B (D1.3/D3.2): Merge per-rank local argmax entries (`[world, R, 4]` u32: `{val_bits, global_id, 0, 0}`)
/// into global argmax token id for row `row`. Matches `argmax` / `tf_ds_glue_argmax_rows` bit-for-bit.
pub fn mergeArgmaxMeta(meta: []const u32, world: usize, R: usize, row: usize) u32 {
    const v0: f32 = @bitCast(meta[row * 4]);
    if (std.math.isNan(v0)) return 0;
    var best_v: f32 = -std.math.inf(f32);
    var best_id: u32 = std.math.maxInt(u32);
    for (0..world) |k| {
        const off = (k * R + row) * 4;
        const id = meta[off + 1];
        if (id == std.math.maxInt(u32)) continue;
        const v: f32 = @bitCast(meta[off]);
        if (std.math.isNan(v)) continue;
        if (best_id == std.math.maxInt(u32) or v > best_v or (v == best_v and id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    return if (best_id == std.math.maxInt(u32)) 0 else best_id;
}

/// Phase 9B (D1.3/D3.2): Draw (greedy or sampled) one row from per-rank pre-sorted Top-64 metadata
/// (`[world, R, 128]` u32: 64 pairs of `(val_bits: u32, global_id: u32)` per rank/row).
/// Bit-for-bit identical to `sampleRow` / `argmax` over the full vocabulary for all `0 < top_k <= max_candidates - margin`.
pub fn sampleFromTopk64Meta(meta: []const u32, world: usize, R: usize, row: usize, position: u64, s: ?Sampling) !u32 {
    return sampleFromTopk64MetaWithRecent(meta, world, R, row, position, s, .{});
}

/// `sampleFromTopk64Meta` with optional sliding-window repetition penalties over `recent`.
pub fn sampleFromTopk64MetaWithRecent(meta: []const u32, world: usize, R: usize, row: usize, position: u64, s: ?Sampling, recent: Recent) !u32 {
    const penal = if (s) |sm| (sm.hasPenalty() and recent.len() > 0) else false;
    if ((s == null or s.?.temperature <= 0) and !penal) {
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = std.math.maxInt(u32);
        for (0..world) |k| {
            const off = (k * R + row) * 128;
            const id = meta[off + 1];
            if (id == std.math.maxInt(u32)) continue;
            const v: f32 = @bitCast(meta[off]);
            if (std.math.isNan(v)) continue;
            if (best_id == std.math.maxInt(u32) or v > best_v or (v == best_v and id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        return if (best_id == std.math.maxInt(u32)) 0 else best_id;
    }
    const sm = s.?;
    if (sm.temperature > 0) {
        if (sm.top_k == 0) return error.NeedsTopK;
        if (sm.top_k + margin > max_candidates) return error.TooManyCandidates;
    }
    var curs: [8]usize = @splat(0);
    std.debug.assert(world >= 1 and world <= curs.len);
    const want_merge: usize = if (penal) max_candidates else sm.top_k;
    var values: [max_candidates]f32 = undefined;
    var ids: [max_candidates]i64 = undefined;
    var width: usize = 0;
    while (width < want_merge) {
        var pick_rank: ?usize = null;
        var pick_v: f32 = undefined;
        var pick_id: i64 = undefined;
        for (0..world) |k| {
            if (curs[k] >= max_candidates) continue;
            const off = (k * R + row) * 128 + curs[k] * 2;
            const raw_id = meta[off + 1];
            if (raw_id == std.math.maxInt(u32)) continue;
            const v: f32 = @bitCast(meta[off]);
            const id: i64 = @intCast(raw_id);
            const is_better = if (pick_rank == null)
                true
            else if (std.math.isNan(pick_v))
                !std.math.isNan(v) or (std.math.isNan(v) and id < pick_id)
            else
                before(v, id, pick_v, pick_id);
            if (is_better) {
                pick_rank = k;
                pick_v = v;
                pick_id = id;
            }
        }
        const pr = pick_rank orelse break;
        values[width] = pick_v;
        ids[width] = pick_id;
        width += 1;
        curs[pr] += 1;
    }
    if (width == 0) return 0;
    if (penal) {
        applyRecentPenalties(values[0..width], ids[0..width], recent, sm);
        if (sm.temperature <= 0) return @intCast(ids[0]);
    }
    const k = @max(1, @min(sm.top_k, width));
    return @intCast(chooseAmong(values[0..k], ids[0..k], position, sm));
}

test "mergeArgmaxMeta and sampleFromTopk64Meta match full-vocab argmax and sampleRow bit-for-bit" {
    // Two ranks of 100 logits each (vocab = 200) with ties, negative values, -0.0f/+0.0f
    var full: [200]f32 = undefined;
    for (0..200) |i| {
        const x: f32 = @floatFromInt(@as(i32, @intCast(i % 29)) - 14);
        full[i] = x * 0.25;
    }
    full[42] = 7.5;
    full[142] = 7.5; // cross-rank exact tie -> lower global id 42 wins
    full[17] = 7.25;
    full[188] = 7.25;

    // Build rank 0 (0..99) and rank 1 (100..199) argmax metadata
    var am_meta: [2 * 4]u32 = @splat(0);
    for (0..2) |r| {
        const slice = full[r * 100 ..][0..100];
        const loc = argmax(slice);
        am_meta[r * 4 + 0] = @bitCast(slice[loc]);
        am_meta[r * 4 + 1] = @intCast(r * 100 + loc);
    }
    try std.testing.expectEqual(@as(u32, @intCast(argmax(&full))), mergeArgmaxMeta(&am_meta, 2, 1, 0));

    // Build rank 0 and rank 1 Top-64 metadata
    var tk_meta: [2 * 128]u32 = @splat(std.math.maxInt(u32));
    for (0..2) |r| {
        var vs: [max_candidates]f32 = undefined;
        var is: [max_candidates]i64 = undefined;
        const w = topCandidates(full[r * 100 ..][0..100], max_candidates, &vs, &is);
        for (0..w) |j| {
            tk_meta[r * 128 + j * 2 + 0] = @bitCast(vs[j]);
            tk_meta[r * 128 + j * 2 + 1] = @intCast(r * 100 + @as(usize, @intCast(is[j])));
        }
    }
    try std.testing.expectEqual(@as(u32, @intCast(argmax(&full))), try sampleFromTopk64Meta(&tk_meta, 2, 1, 0, 123, null));
    for ([_]Sampling{
        .{ .seed = 101, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.0 },
        .{ .seed = 404, .temperature = 1.0, .top_k = 56, .top_p = 0.9, .min_p = 0.05 },
        .{ .seed = 777, .temperature = 0.8, .top_k = 1, .top_p = 1.0, .min_p = 0.0 },
    }) |sm| {
        for ([_]u64{ 0, 17, 2229 }) |pos| {
            const want: u32 = @intCast(try sampleRow(&full, pos, sm));
            const got = try sampleFromTopk64Meta(&tk_meta, 2, 1, 0, pos, sm);
            try std.testing.expectEqual(want, got);
        }
    }
}

test "splitmix64 draws as exact_sampling.uniform makes them" {
    // (seed, position, id) -> the bits of exact_sampling.uniform's double
    try std.testing.expectEqual(@as(u64, 0x3fe8cd8867d6a69c), @as(u64, @bitCast(uniform(101, 2229, 2581))));
    try std.testing.expectEqual(@as(u64, 0x3fd08f785f86da1b), @as(u64, @bitCast(uniform(404, 59, 129279))));
    try std.testing.expectEqual(@as(u64, 0x3fc9ff45ea7ce2be), @as(u64, @bitCast(uniform(0, 0, 0))));
}

test "numpy's pairwise sum" {
    const a = [_]f64{ 1e16, 1.0, -1e16, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 0.5, 0.25 };
    // r = a[0..8] (no whole second block of 8); ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then the rest in order
    var want = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (a[8..]) |v| want += v;
    try std.testing.expectEqual(want, pairwiseSum(&a));
}

test "top candidates by value, then id" {
    const row = [_]f32{ 1, 5, 3, 5, 2, 5, 0 };
    var v: [4]f32 = undefined;
    var ids: [4]i64 = undefined;
    try std.testing.expectEqual(@as(usize, 4), topCandidates(&row, 4, &v, &ids));
    try std.testing.expectEqualSlices(i64, &.{ 1, 3, 5, 2 }, &ids);
    try std.testing.expectEqualSlices(f32, &.{ 5, 5, 5, 3 }, &v);
}

test "sliding-window frequency, presence, and repetition penalties match full-vocab and Top-64 bit-for-bit" {
    var full: [160]f32 = @splat(-5.0);
    full[10] = 8.0; // "hmm"
    full[11] = 7.4; // alternative token
    full[120] = 7.1; // rank-1 alternative
    full[130] = -1.0; // negative logit test

    // Build 2-rank Top-64 metadata (rank 0: 0..79, rank 1: 80..159)
    var tk_meta: [2 * 128]u32 = @splat(std.math.maxInt(u32));
    for (0..2) |r| {
        var vs: [max_candidates]f32 = undefined;
        var is: [max_candidates]i64 = undefined;
        const w = topCandidates(full[r * 80 ..][0..80], max_candidates, &vs, &is);
        for (0..w) |j| {
            tk_meta[r * 128 + j * 2 + 0] = @bitCast(vs[j]);
            tk_meta[r * 128 + j * 2 + 1] = @intCast(r * 80 + @as(usize, @intCast(is[j])));
        }
    }

    // Without penalty: token 10 wins greedy.
    const emitted = [_]u32{ 10, 2, 3, 10, 2, 3 };
    const drafts = [_]i32{ 10, 10 }; // 4 occurrences of 10 across emitted ++ drafts
    const rc: Recent = .{ .emitted = &emitted, .drafts = &drafts };
    const sm_freq: Sampling = .{ .seed = 7, .temperature = 0.0, .frequency_penalty = 0.25, .penalty_window = 16 };
    // token 10 penalized: 8.0 - 4*0.25 = 7.0 < token 11 (7.4) -> token 11 wins!
    try std.testing.expectEqual(@as(i64, 11), try sampleRowWithRecent(&full, 99, sm_freq, rc));
    try std.testing.expectEqual(@as(u32, 11), try sampleFromTopk64MetaWithRecent(&tk_meta, 2, 1, 0, 99, sm_freq, rc));

    // AR == MTP parity: split across emitted+drafts gives exact same result as all in emitted.
    const flat = [_]u32{ 10, 2, 3, 10, 2, 3, 10, 10 };
    const sm_samp: Sampling = .{ .seed = 42, .temperature = 0.6, .top_k = 20, .top_p = 0.95, .frequency_penalty = 0.2, .presence_penalty = 0.1, .repetition_penalty = 1.05, .penalty_window = 8 };
    const got_split = try sampleFromTopk64MetaWithRecent(&tk_meta, 2, 1, 0, 123, sm_samp, rc);
    const got_flat = try sampleFromTopk64MetaWithRecent(&tk_meta, 2, 1, 0, 123, sm_samp, .{ .emitted = &flat });
    const got_full: u32 = @intCast(try sampleRowWithRecent(&full, 123, sm_samp, rc));
    try std.testing.expectEqual(got_flat, got_split);
    try std.testing.expectEqual(got_full, got_split);

    // Window boundary: token 10 outside penalty_window=2 is NOT penalized, so token 10 wins again.
    const old_emitted = [_]u32{ 10, 10, 10, 10, 5, 6 };
    const sm_short_win: Sampling = .{ .seed = 7, .temperature = 0.0, .frequency_penalty = 0.5, .penalty_window = 2 };
    try std.testing.expectEqual(@as(u32, 10), try sampleFromTopk64MetaWithRecent(&tk_meta, 2, 1, 0, 99, sm_short_win, .{ .emitted = &old_emitted }));

    // Negative logit with repetition_penalty > 1.0 becomes MORE negative (-1.0 * 1.2 = -1.2).
    const sm_rep: Sampling = .{ .seed = 1, .repetition_penalty = 1.2 };
    try std.testing.expectApproxEqAbs(@as(f32, -1.2), penalize(-1.0, 1, sm_rep), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0 / 1.2), penalize(8.0, 1, sm_rep), 1e-5);

    // Skewed-rank parity: even when ALL top 75 tokens live on rank 0, global Top-64 matches bit-for-bit.
    var skewed: [160]f32 = @splat(-10.0);
    for (0..75) |i| skewed[i] = 10.0 - @as(f32, @floatFromInt(i)) * 0.1;
    var sk_meta: [2 * 128]u32 = @splat(std.math.maxInt(u32));
    for (0..2) |r| {
        var vs: [max_candidates]f32 = undefined;
        var is: [max_candidates]i64 = undefined;
        const w = topCandidates(skewed[r * 80 ..][0..80], max_candidates, &vs, &is);
        for (0..w) |j| {
            sk_meta[r * 128 + j * 2 + 0] = @bitCast(vs[j]);
            sk_meta[r * 128 + j * 2 + 1] = @intCast(r * 80 + @as(usize, @intCast(is[j])));
        }
    }
    const sk_emitted = [_]u32{ 0, 0, 0, 1, 1, 2 };
    const sk_sm: Sampling = .{ .seed = 99, .temperature = 0.7, .top_k = 56, .top_p = 0.95, .frequency_penalty = 0.4, .presence_penalty = 0.2, .penalty_window = 32 };
    try std.testing.expectEqual(
        @as(u32, @intCast(try sampleRowWithRecent(&skewed, 555, sk_sm, .{ .emitted = &sk_emitted }))),
        try sampleFromTopk64MetaWithRecent(&sk_meta, 2, 1, 0, 555, sk_sm, .{ .emitted = &sk_emitted }),
    );
}
