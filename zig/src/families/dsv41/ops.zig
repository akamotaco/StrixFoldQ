//! The torch operations of the served forward that only move or widen bytes, on TensorFold's own torch-op kernels
//! (zig/kernels/cuda/torch_ops: pointwise.cu, movement.cu; ours in dsv41_ops.cu) with their development launchers'
//! geometry: `.float()` of bf16 and fp16 (exact), `.to(bf16)` of fp32 (round to nearest even), `.contiguous()` and row
//! copies, row gathers and scatters by index (`t[idx]`, `t[idx] = rows`), and the integer selections of the indexer
//! (torch's top-k of int64 keys, kernels.topk_indices). Their bytes are the same as torch's by construction; the layer
//! gate checks them.
const std = @import("std");
const gpu = @import("gpu");

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
pub fn blocks(count: usize, threads: usize) u32 {
    return @intCast(@min((count + threads - 1) / threads, 65535));
}

/// tf_ds_l2_prefetch_kernel's argument: up to 16 device ranges (their first byte and length).
pub const Prefetch = extern struct { ptr: [16]u64 = @splat(0), bytes: [16]u64 = @splat(0), n: c_int = 0 };

pub const Ops = struct {
    to_f32: gpu.Function,
    f16_to_f32: gpu.Function,
    add2_bf16: gpu.Function,
    topk_i64: gpu.Function,
    topk_indices: gpu.Function,
    scatter: gpu.Function,
    scatter_pair_f32: ?gpu.Function = null,
    cand_fast: gpu.Function,
    iota_vis: gpu.Function,
    l2_prefetch: ?gpu.Function,
    block_max: gpu.Function,
    pool_pick: gpu.Function,
    apply_pool: gpu.Function,
    strided: gpu.Function,
    gather: gpu.Function,
    copy16: gpu.Function,
    argmax_rows: gpu.Function,
    head_argmax_local: ?gpu.Function = null,
    head_topk64_local: ?gpu.Function = null,
    dspark_conf: ?gpu.Function = null,
    embed_init_int8row: ?gpu.Function = null,
    gpu_clock: ?gpu.Function, // profiles only
    /// Nanoseconds a tick of the device's constant wall clock in 32.32 fixed point (glue.clock's last parameter).
    clock_ns_q32: u64 = 0,

    pub fn unload(o: *Ops) void {
        o.* = undefined;
    }

    fn go(f: gpu.Function, s: gpu.Stream, grid: usize, block: u32, args: *gpu.Args) !void {
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = block } }, s, args);
    }

    /// `.float()` of `count` bf16 values (exact).
    pub fn toF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_f32, s, blocks((count + 7) >> 3, 256), 256, &a);
    }

    /// `.float()` of `count` fp16 values (exact).
    pub fn f16ToF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.f16_to_f32, s, blocks((count + 7) >> 3, 256), 256, &a);
    }

    /// Comm.sum of two ranks' fp32 partials then `.to(bf16)`: out = bf16(g0 + g1), one fp32 add in rank order.
    pub fn add2Bf16(o: *const Ops, s: gpu.Stream, g0: u64, g1: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(g0);
        a.add(g1);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.add2_bf16, s, blocks((count + 3) >> 2, 256), 256, &a);
    }

    /// keys.topk(k, sorted=False).values of unique int64 keys [rows, n] (row stride ks) into top [rows, k], the set in no
    /// particular order (_topk_finish sorts the indices).
    pub fn topkI64(o: *const Ops, s: gpu.Stream, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) !void {
        if (rows == 0) return;
        if (k > n) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(keys);
        a.add(@as(c_longlong, @intCast(ks)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(top);
        try gpu.launch.launch(o.topk_i64, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// kernels.topk_indices(score, k) with torch.where(top < vis, top, -1): each row's k highest fp32 scores' columns
    /// ascending (ties to the lower column), a column at or past vis[r] as -1. score [rows, n] (row stride ss), vis
    /// [rows] int64, out [rows, k] int64.
    pub fn topkIndices(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, rows: usize, n: usize, k: usize, vis: u64, out: u64) !void {
        if (rows == 0) return;
        if (k > n or k > 2048) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(vis);
        a.add(out);
        try gpu.launch.launch(o.topk_indices, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// dst row idx[i] = src row i (`t[idx] = rows`, distinct int64 indices): `rows` rows of `bytes` bytes, src rows
    /// `src_ld` bytes apart, dst rows `dst_ld`.
    pub fn scatterRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, idx: u64, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(idx);
        a.add(dst);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(@as(c_longlong, @intCast(bytes)));
        a.add(@as(c_int, @intCast(rows)));
        try go(o.scatter, s, rows, 256, &a);
    }

    /// Wave 4B: fused dual-tensor f32 row scatter (`ckv -> raw_kv`, `cgate -> raw_score`) in 1 launch.
    pub fn scatterPairF32(o: *const Ops, s: gpu.Stream, src1: u64, src2: u64, idx: u64, dst1: u64, dst2: u64, elems: usize, rows: usize) !void {
        if (rows == 0) return;
        const f = o.scatter_pair_f32 orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(src1);
        a.add(src2);
        a.add(idx);
        a.add(dst1);
        a.add(dst2);
        a.add(@as(c_int, @intCast(elems)));
        a.add(@as(c_int, @intCast(rows)));
        try go(f, s, rows, 256, &a);
    }

    /// rounds.py _candidates_fast's mask when the pool takes every block: out [rows, nb] u8 (row stride os) = the block
    /// of bsize scores (row stride ss) has a maximum above -inf, or is the row's newest, (vis - 1) // bsize.
    pub fn candFast(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, nb: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0 or nb == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        try gpu.launch.launch(o.cand_fast, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Every 128-byte line of `pf`'s ranges touched into L2 (HIP: the kit's
    /// glue.l2_prefetch, 40 blocks of 256, 16-byte loads that allocate in the memory-side cache); writes nothing.
    pub fn l2Prefetch(o: *const Ops, s: gpu.Stream, pf: Prefetch) !void {
        if (pf.n == 0) return;
        // 3 us before the first wave, waves of 128 chunks of 8 KiB at 230 GB/s
        const delay_ns: c_longlong = 3000;
        const wave_ns: c_longlong = @intFromFloat(128.0 * 8192.0 / 230.0);
        var a: gpu.Args = .{};
        a.add(pf);
        a.add(delay_ns);
        a.add(wave_ns);
        try gpu.launch.launch(o.l2_prefetch orelse return error.NoL2Prefetch, .{ .grid = .{ .x = 40 }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The indexer's selection of every scanned key (its top-k takes all nb): out [rows, nb] int64 = j where j <
    /// vis[r], else -1 (vis [rows] int64), on the device.
    pub fn iotaVis(o: *const Ops, s: gpu.Stream, vis: u64, out: u64, nb: usize, rows: usize) !void {
        if (rows == 0 or nb == 0) return;
        var a: gpu.Args = .{};
        a.add(vis);
        a.add(out);
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.iota_vis, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The candidate pool's block maxima (model.py _candidates, rounds.py _candidate_blocks): out [rows, nb] fp32 (row
    /// stride os, nb = ceil(width / bsize)) = each block's maximum of the scores [rows, width] (row stride ss; the last
    /// block padded with -inf, a NaN wins), the row's newest block (vis - 1) // bsize pinned to +inf.
    pub fn blockMax(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0 or width == 0 or bsize == 0) return;
        const nb = (width + bsize - 1) / bsize;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.block_max, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The pool from each row's top blocks idx [rows, k] int64 of the block maxima bmax [rows, nb] (row stride bs):
    /// _candidates' mask u8 [rows, nb] (row stride ms; zeros but the picked blocks above -inf) and/or
    /// _candidate_blocks' list int32 [rows, k] (the block, or -1 when its maximum is not above -inf); 0 leaves one out.
    pub fn poolPick(o: *const Ops, s: gpu.Stream, bmax: u64, bs: usize, nb: usize, idx: u64, k: usize, mask: u64, ms: usize, cblk: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(bmax);
        a.add(@as(c_longlong, @intCast(bs)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(idx);
        a.add(@as(c_int, @intCast(k)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        a.add(cblk);
        try gpu.launch.launch(o.pool_pick, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// model.py apply_candidates, in place: -inf at every column of score [rows, width] (row stride ss) whose block of
    /// bsize the row's pool mask (u8, row stride ms) leaves out.
    pub fn applyPool(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, mask: u64, ms: usize, rows: usize) !void {
        if (rows == 0 or width == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        try gpu.launch.launch(o.apply_pool, .{ .grid = .{ .x = blocks(width, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// `rows` rows of `bytes` bytes from src (rows `src_ld` bytes apart) to dst (rows `dst_ld` bytes apart).
    pub fn copyRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0 or bytes == 0) return;
        if (src_ld < bytes or dst_ld < bytes) return error.Overlap;
        if ((src | dst | src_ld | dst_ld | bytes) % 16 == 0 and rows <= 65535) {
            // 16-byte words, a word a thread (the same bytes)
            var w: gpu.Args = .{};
            w.add(src);
            w.add(@as(u64, src_ld / 16));
            w.add(dst);
            w.add(@as(u64, dst_ld / 16));
            w.add(@as(u64, bytes / 16));
            return gpu.launch.launch(o.copy16, .{ .grid = .{ .x = blocks(bytes / 16, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &w);
        }
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        // tf_strided_copy (outer, middle, inner, source_outer, source_middle, destination_outer, destination_middle):
        // a row a block
        for ([_]u64{ rows, 1, bytes, src_ld, bytes, dst_ld, bytes }) |v| a.add(v);
        try go(o.strided, s, rows, 256, &a);
    }

    /// Each row's greedy token (sampling.argmax's: the first largest, a NaN never larger, 0 when the first value is
    /// NaN): out [rows] u32 of logits [rows, n] fp32 (row stride ld floats).
    pub fn argmaxRows(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(out);
        try go(o.argmax_rows, s, rows, 1024, &a);
    }

    /// Phase 9B (D1.3/D3.2): Local-shard argmax per row -> out [rows, 4] u32 = {val_bits, global_id, 0, 0} (16 B/row).
    pub fn headArgmaxLocal(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, id_base: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        const f = o.head_argmax_local orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(u32, @intCast(id_base)));
        a.add(out);
        try go(f, s, rows, 1024, &a);
    }

    /// Phase 9B (D1.3/D3.2): Local-shard exact Top-64 per row -> out [rows, 64] (val_bits, global_id) (512 B/row).
    pub fn headTopk64Local(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, id_base: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        const f = o.head_topk64_local orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(u32, @intCast(id_base)));
        a.add(out);
        try go(f, s, rows, 512, &a);
    }

    /// Fused DSpark confidence head: conf[i * steps + j] = dot(bf16->f32(xc[i * xc_stride + j]), confw[0..d])
    ///   + dot(bf16->f32(markov_embed[out_ids[i * (steps + 1) + j]]), confw[d..d+rank]).
    pub fn dsparkConf(
        o: *const Ops,
        s: gpu.Stream,
        xc: u64,
        markov_embed: u64,
        out_ids: u64,
        confw: u64,
        conf_out: u64,
        d: usize,
        rank: usize,
        steps: usize,
        xc_stride: usize,
        n_streams: usize,
        vocab: usize,
    ) !void {
        const total = n_streams * steps;
        if (total == 0) return;
        const f = o.dspark_conf orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(xc);
        a.add(markov_embed);
        a.add(out_ids);
        a.add(confw);
        a.add(conf_out);
        a.add(@as(i32, @intCast(d)));
        a.add(@as(i32, @intCast(rank)));
        a.add(@as(i32, @intCast(steps)));
        a.add(@as(i32, @intCast(xc_stride)));
        a.add(@as(i32, @intCast(n_streams)));
        a.add(@as(i64, @intCast(vocab)));
        try go(f, s, total, 256, &a);
    }

    /// Native FITQ 2.0 int8row embed_init: expands u8[tok, d] * fp16_scale[tok] -> bf16 h[rows, hc, d] + pre=(1,0,0,0).
    pub fn embedInitInt8Row(
        o: *const Ops,
        s: gpu.Stream,
        emb_u8: u64,
        emb_scale: u64,
        ids: u64,
        h: u64,
        pre: u64,
        rows: usize,
        d: usize,
        hc: usize,
    ) !void {
        if (rows == 0) return;
        if (d % 4 != 0) return error.UnsupportedShape;
        const f = o.embed_init_int8row orelse return error.MissingKernel;
        var a: gpu.Args = .{};
        a.add(emb_u8);
        a.add(emb_scale);
        a.add(ids);
        a.add(h);
        a.add(pre);
        a.add(@as(i32, @intCast(d)));
        a.add(@as(i32, @intCast(hc)));
        try go(f, s, rows, 256, &a);
    }

    /// The GPU clock (ns) into buf[i] when the stream reaches it (a profile; on HIP the wall clock scaled to ns).
    pub fn gpuClock(o: *const Ops, s: gpu.Stream, buf: u64, tag: u32, reset: bool, cap: u32) !void {
        var a: gpu.Args = .{};
        a.add(buf);
        a.add(tag);
        a.add(@as(u32, @intFromBool(reset)));
        a.add(cap);
        a.add(o.clock_ns_q32);
        try go(o.gpu_clock orelse return error.NoClockKernel, s, 1, 32, &a);
    }

    /// dst row i = src row idx[i] (int64 indices, rows of `bytes` bytes); an index outside [0, src_rows) sets the
    /// caller's zeroed uint32 flag `invalid` and leaves that row as it was.
    pub fn gatherRows(o: *const Ops, s: gpu.Stream, src: u64, src_rows: usize, idx: u64, dst: u64, bytes: usize, rows: usize, invalid: u64) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(idx);
        a.add(@as(u64, rows));
        a.add(@as(u64, src_rows));
        a.add(@as(u64, bytes));
        a.add(invalid);
        try go(o.gather, s, rows, 256, &a);
    }
};

test "launch geometry of the development launchers" {
    try std.testing.expectEqual(@as(u32, 1), blocks(1, 256));
    try std.testing.expectEqual(@as(u32, 2), blocks(257, 256));
    try std.testing.expectEqual(@as(u32, 65535), blocks(1 << 40, 256));
}
