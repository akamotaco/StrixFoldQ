//! The vision tower and aligner on HIP: vit.zig's Tower over vision.hip's kernels, numerics in ADAPTER.md 8.1.
const std = @import("std");
const gpu = @import("gpu");
const core = @import("core");
const st = core.safetensors;
const picture = @import("picture.zig");

pub const dim = 1024;
pub const heads = 16;
pub const head_dim = dim / heads;
pub const layers = 32;
pub const inter = 2816;
pub const patch_in = 3 * 14 * 14;
pub const model_dim = 5120;
pub const merge = 3;
pub const unfold_dim = dim * merge * merge;
const eps: f32 = 1e-6;
const theta: f64 = 10000.0;

/// vision.hip's kernels (hip_load.vision binds them from the kit).
pub const Kernels = struct {
    linear: gpu.Function,
    linear_wmma: ?gpu.Function = null,
    linear_add_wmma: ?gpu.Function = null,
    rms_norm: gpu.Function,
    attention: gpu.Function,
    attention_wmma: ?gpu.Function = null,
    rope: gpu.Function,
    add: gpu.Function,
    silu_mul: gpu.Function,
    gelu: gpu.Function,
    unfold: gpu.Function,
    span: gpu.Function,
    quant_rht128_row: ?gpu.Function = null,
    quant_rht128_1024: ?gpu.Function = null,
    rms_norm_rht128_q8: ?gpu.Function = null,
    silu_mul_rht128_q8: ?gpu.Function = null,
    linear_w8a8: ?gpu.Function = null,
    linear_add_w8a8: ?gpu.Function = null,
    rope_q8: ?gpu.Function = null,
    attention_i8qk: ?gpu.Function = null,

    pub fn hasW8a8(k: *const Kernels) bool {
        return k.quant_rht128_row != null and
            k.quant_rht128_1024 != null and
            k.rms_norm_rht128_q8 != null and
            k.silu_mul_rht128_q8 != null and
            k.linear_w8a8 != null and
            k.linear_add_w8a8 != null and
            k.rope_q8 != null and
            k.attention_i8qk != null;
    }
};

/// The parameter lists vision.hip's kernels take, field for field in the order the launchers below add them.
pub const params = struct {
    pub const Linear = extern struct { x: u64, w: u64, bias: u64, y: u64, m: i32, o: i32, k: i32 };
    pub const RmsNorm = extern struct { x: u64, w: u64, out: u64, rows: i32, d: i32, eps: f32 };
    pub const Attention = extern struct { qkv: u64, attn: u64, n: i32, d: i32 };
    pub const Rope = extern struct { qkv: u64, cos: u64, sin: u64, n: i32, d: i32, heads: i32, hd: i32 };
    pub const Add = extern struct { x: u64, y: u64, n: i64 };
    pub const SiluMul = extern struct { gu: u64, mid: u64, n: i32, i: i32 };
    pub const Gelu = extern struct { v: u64, n: i64 };
    pub const Unfold = extern struct { h: u64, unf: u64, vit_w: i32, vit_h: i32, llm_w: i32, llm_h: i32, d: i32, m: i32 };
    pub const Span = extern struct { rows: u64, start: u64, newline: u64, end: u64, out: u64, llm_w: i32, llm_h: i32, d: i32 };
    pub const QuantRht128Row = extern struct { src: u64, dst: u64, scale: u64, rows: i32, k: i32 };
    pub const QuantRht128_1024 = extern struct { src: u64, dst: u64, scale: u64, rows: i32 };
    pub const RmsNormRht128Q8 = extern struct { x: u64, w: u64, out_i8: u64, out_sc: u64, rows: i32, eps: f32 };
    pub const SiluMulRht128Q8 = extern struct { gu: u64, mid_i8: u64, mid_sc: u64, n: i32, i: i32 };
    pub const LinearW8a8 = extern struct { x: u64, w: u64, sx: u64, sw: u64, bias: u64, y: u64, m: i32, o: i32, k: i32 };
    pub const RopeQ8 = extern struct { qkv: u64, cos: u64, sin: u64, q_i8: u64, k_i8: u64, sq: u64, sk: u64, n: i32, d: i32 };
    pub const AttentionI8qk = extern struct { q_i8: u64, k_i8: u64, qkv: u64, sq: u64, sk: u64, attn: u64, n: i32, d: i32 };
};

const Block = struct {
    norm1: u64,
    wqkv: u64,
    wqkv_sc: u64 = 0,
    bqkv: u64,
    wo: u64,
    wo_sc: u64 = 0,
    bo: u64,
    norm2: u64,
    w1: u64,
    w1_sc: u64 = 0,
    w2: u64,
    w2_sc: u64 = 0,
};

/// One step's output a gate checks (null: no probe), by vit.zig's names: patch embed, RoPE, blocks, norm, aligner.
pub const Probe = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, what: []const u8, index: usize, ptr: u64, bytes: usize) anyerror!void,

    fn call(p: ?Probe, what: []const u8, index: usize, ptr: u64, bytes: usize) !void {
        if (p) |x| try x.f(x.ctx, what, index, ptr, bytes);
    }
};

/// The most aligner cells a span of `max_tokens` holds (h * w with h * (w + 1) + 2 <= it): engineLab's max_cells.
pub fn maxCells(max_tokens: usize) usize {
    var best: usize = 0;
    var h: usize = 1;
    while (h + 2 <= max_tokens) : (h += 1) {
        const w1 = (max_tokens - 2) / h;
        if (w1 < 2) break;
        best = @max(best, h * (w1 - 1));
    }
    return best;
}

/// The checkpoint's (or the sidecar's) shards that hold the vision tensors, by its index's weight_map.
const Sources = struct {
    gpa: std.mem.Allocator,
    files: std.ArrayList(st.File) = .empty,
    paths: std.ArrayList([]const u8) = .empty,
    arena: std.heap.ArenaAllocator,

    fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Sources {
        var sources: Sources = .{ .gpa = gpa, .arena = .init(std.heap.page_allocator) };
        errdefer sources.close(io);
        const a = sources.arena.allocator();
        const index_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        const text = std.Io.Dir.cwd().readFileAlloc(io, index_path, a, .limited(1 << 26)) catch |err| return if (err == error.FileNotFound) error.NoVisionWeights else err;
        const map = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
        const wm = map.object.get("weight_map") orelse return error.NoWeightMap;
        var it = wm.object.iterator();
        while (it.next()) |kv| {
            const k = kv.key_ptr.*;
            if (!(std.mem.startsWith(u8, k, "vision.") or std.mem.startsWith(u8, k, "aligner.") or std.mem.startsWith(u8, k, "image_"))) continue;
            const f = kv.value_ptr.*.string;
            for (sources.paths.items) |p| {
                if (std.mem.endsWith(u8, p, f)) break;
            } else {
                const path = try std.fs.path.join(gpa, &.{ dir, f });
                try sources.paths.append(gpa, path);
                try sources.files.append(gpa, try st.File.open(gpa, io, path));
            }
        }
        return sources;
    }

    fn get(s: *const Sources, name: []const u8) ?st.Tensor {
        for (s.files.items) |*f| if (f.get(name)) |t| return t;
        return null;
    }

    fn close(s: *Sources, io: std.Io) void {
        for (s.files.items) |*f| f.close(io);
        s.files.deinit(s.gpa);
        for (s.paths.items) |p| s.gpa.free(p);
        s.paths.deinit(s.gpa);
        s.arena.deinit();
    }
};

/// Every tensor the tower reads, with its shape ([out, in] for matrices) and its place in the weights buffer.
const names = [_][]const u8{ "attn.wqkv.weight", "attn.wqkv.bias", "attn.wo.weight", "attn.wo.bias", "norm1.weight", "norm2.weight", "mlp.w1.weight", "mlp.w2.weight" };
const block_shapes = [_][2]usize{ .{ 3 * dim, dim }, .{ 3 * dim, 1 }, .{ dim, dim }, .{ dim, 1 }, .{ dim, 1 }, .{ dim, 1 }, .{ 2 * inter, dim }, .{ dim, inter } };
const other_names = [_][]const u8{ "vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias", "vision.norm.weight", "aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias", "image_start", "image_newline", "image_end" };
const other_shapes = [_][2]usize{ .{ dim, patch_in }, .{ dim, 1 }, .{ dim, 1 }, .{ model_dim, unfold_dim }, .{ model_dim, 1 }, .{ model_dim, model_dim }, .{ model_dim, 1 }, .{ model_dim, 1 }, .{ model_dim, 1 }, .{ model_dim, 1 } };

pub const Tower = struct {
    d: *const gpu.Driver,
    stream: gpu.Stream,
    k: *const Kernels,
    w8a8: bool = false,
    weights: gpu.DeviceBuffer,
    weight_bytes: usize,
    blocks: [layers]Block,
    patch_w: u64,
    patch_b: u64,
    norm: u64,
    al_w1: u64,
    al_w1_sc: u64 = 0,
    al_b1: u64,
    al_w2: u64,
    al_w2_sc: u64 = 0,
    al_b2: u64,
    image_start: u64,
    image_newline: u64,
    image_end: u64,
    // the workspace for the largest picture reserved (reserve)
    work: ?gpu.DeviceBuffer = null,
    work_n: usize = 0,
    work_l: usize = 0,
    // the host's RoPE tables of the last picture, [n, 32] each (cached on device when grid dims repeat)
    cos: std.ArrayList(f32) = .empty,
    sin: std.ArrayList(f32) = .empty,
    cos_h: usize = 0,
    cos_w: usize = 0,
    gpa: std.mem.Allocator,

    fn isQuantizedWeight(use_w8a8: bool, s: [2]usize) bool {
        return use_w8a8 and s[1] >= 128 and (s[1] & 127) == 0;
    }

    /// The tower's weights on the device (RHT-128 INT8 when W8A8 kernels are bound, else exact BF16).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, stream: gpu.Stream, weights_dir: []const u8, k: *const Kernels) !Tower {
        var sh = try Sources.open(gpa, io, weights_dir);
        defer sh.close(io);
        var keys: std.ArrayList([]const u8) = .empty;
        var shapes: std.ArrayList([2]usize) = .empty;
        defer {
            for (keys.items) |key| gpa.free(key);
            keys.deinit(gpa);
            shapes.deinit(gpa);
        }
        for (0..layers) |i| for (names, block_shapes) |nm, s| {
            try keys.append(gpa, try std.fmt.allocPrint(gpa, "vision.blocks.{d}.{s}", .{ i, nm }));
            try shapes.append(gpa, s);
        };
        for (other_names, other_shapes) |key, s| {
            try keys.append(gpa, try gpa.dupe(u8, key));
            try shapes.append(gpa, s);
        }
        const use_w8a8 = k.hasW8a8();
        var total: usize = 0;
        var max_stage: usize = 0;
        for (keys.items, shapes.items) |key, s| {
            const t = sh.get(key) orelse return error.MissingVisionTensor;
            if (t.dtype != .bf16 or t.bytes.len != s[0] * s[1] * 2) return error.BadVisionTensor;
            if (isQuantizedWeight(use_w8a8, s)) {
                total += std.mem.alignForward(usize, s[0] * s[1], 256);
                total += std.mem.alignForward(usize, s[0] * 4, 256);
                max_stage = @max(max_stage, t.bytes.len);
            } else {
                total += std.mem.alignForward(usize, t.bytes.len, 256);
            }
        }
        var buf = try gpu.DeviceBuffer.alloc(d, total);
        errdefer buf.free();
        var stage: ?gpu.DeviceBuffer = if (max_stage > 0) try gpu.DeviceBuffer.alloc(d, max_stage) else null;
        defer if (stage) |*sb| sb.free();
        const ptrs = try gpa.alloc(u64, keys.items.len);
        defer gpa.free(ptrs);
        const sc_ptrs = try gpa.alloc(u64, keys.items.len);
        defer gpa.free(sc_ptrs);
        @memset(sc_ptrs, 0);
        // each tensor through anonymous memory, one at a time (a copy straight from the file mapping crawls)
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(std.heap.page_allocator);
        var at: usize = 0;
        for (keys.items, shapes.items, ptrs, sc_ptrs) |key, s, *p, *sp| {
            const t = sh.get(key).?;
            try tmp.resize(std.heap.page_allocator, t.bytes.len);
            @memcpy(tmp.items, t.bytes);
            if (isQuantizedWeight(use_w8a8, s)) {
                try stage.?.upload(0, tmp.items);
                const w_ptr = buf.ptr + at;
                at += std.mem.alignForward(usize, s[0] * s[1], 256);
                const s_ptr = buf.ptr + at;
                at += std.mem.alignForward(usize, s[0] * 4, 256);
                try quantRht128Row(k, stream, stage.?.ptr, w_ptr, s_ptr, s[0], s[1]);
                try stream.synchronize();
                p.* = w_ptr;
                sp.* = s_ptr;
            } else {
                try buf.upload(at, tmp.items);
                p.* = buf.ptr + at;
                at += std.mem.alignForward(usize, t.bytes.len, 256);
            }
        }
        var tw: Tower = .{
            .d = d,
            .stream = stream,
            .k = k,
            .w8a8 = use_w8a8,
            .weights = buf,
            .weight_bytes = total,
            .blocks = undefined,
            .patch_w = 0,
            .patch_b = 0,
            .norm = 0,
            .al_w1 = 0,
            .al_b1 = 0,
            .al_w2 = 0,
            .al_b2 = 0,
            .image_start = 0,
            .image_newline = 0,
            .image_end = 0,
            .gpa = gpa,
        };
        for (0..layers) |i| {
            const b = ptrs[i * names.len ..];
            const bs = sc_ptrs[i * names.len ..];
            tw.blocks[i] = .{
                .wqkv = b[0],
                .wqkv_sc = bs[0],
                .bqkv = b[1],
                .wo = b[2],
                .wo_sc = bs[2],
                .bo = b[3],
                .norm1 = b[4],
                .norm2 = b[5],
                .w1 = b[6],
                .w1_sc = bs[6],
                .w2 = b[7],
                .w2_sc = bs[7],
            };
        }
        const r = ptrs[layers * names.len ..];
        const rs = sc_ptrs[layers * names.len ..];
        tw.patch_w = r[0];
        tw.patch_b = r[1];
        tw.norm = r[2];
        tw.al_w1 = r[3];
        tw.al_w1_sc = rs[3];
        tw.al_b1 = r[4];
        tw.al_w2 = r[5];
        tw.al_w2_sc = rs[5];
        tw.al_b2 = r[6];
        tw.image_start = r[7];
        tw.image_newline = r[8];
        tw.image_end = r[9];
        return tw;
    }

    pub fn close(tw: *Tower) void {
        if (tw.work) |*w| w.free();
        tw.weights.free();
        tw.cos.deinit(tw.gpa);
        tw.sin.deinit(tw.gpa);
    }

    /// The workspace's parts for n patches and l cells (each 256-byte aligned; disjoint phases aliased in W8A8 mode).
    const Work = struct {
        patches: u64, // bf16 [n, 588]
        x: u64, // bf16 [n, 1024]: the residual stream
        h: u64, // bf16 [n, 1024]: a norm's output
        qkv: u64, // bf16 [n, 3072]
        attn: u64, // bf16 [n, 1024]
        tmp: u64, // bf16 [n, 1024]: wo's and w2's output (scalar fallback only)
        gu: u64, // bf16 [n, 5632]
        mid: u64, // bf16 [n, 2816] (bf16/scalar mode only)
        cos: u64,
        sin: u64, // fp32 [n, 32] (persistent across same-size images)
        unf: u64, // bf16 [l, 9216]
        a1: u64, // bf16 [l, 5120]
        rows: u64, // bf16 [l, 5120]: the aligner's output
        span: u64, // bf16 [span_tokens, 5120]: the span rows output (disjoint from rows)
        xi8: u64 = 0, // int8 [max(n * 2816, l * 9216)]
        xsc: u64 = 0, // fp32 [max(n, l)]
        qi8: u64 = 0, // int8 [n, 1024]
        ki8: u64 = 0, // int8 [n, 1024]
        sq: u64 = 0, // fp32 [n, 16]
        sk: u64 = 0, // fp32 [n, 16]
        bytes: usize,

        fn align256(s: usize) usize {
            return std.mem.alignForward(usize, s, 256);
        }

        fn plan(base: u64, n: usize, l: usize, is_w8a8: bool) Work {
            var at: usize = 0;
            const span_sz = align256((2 * l + 2) * model_dim * 2);
            if (is_w8a8) {
                const cos_p = base + at;
                at += align256(n * 32 * 4);
                const sin_p = base + at;
                at += align256(n * 32 * 4);
                // w.x (blocks) and w.rows (final aligner w2 output) never overlap: share one buffer (-10 MiB GTT).
                const x_p = base + at;
                at += align256(@max(n * dim * 2, l * model_dim * 2));
                const xi8_p = base + at;
                at += align256(@max(n * inter, l * unfold_dim));
                const xsc_p = base + at;
                at += align256(@max(n, l) * 4);

                // Disjoint scratch arena shared across patch_embed, attention, MLP, aligner, and spanRows phases:
                // - w.attn (= w.h) sits past max(attn_blk_sz, unf_sz) inside the gu_sz (99 MiB) footprint (-18 MiB GTT).
                // - w.span sits at scratch (disjoint from w.rows at x_p) eliminating Vision.span (-10.5 MiB GTT).
                const scratch = base + at;
                const patches_sz = align256(n * patch_in * 2);
                const qkv_sz = align256(n * 3 * dim * 2);
                const qk_i8_sz = align256(n * dim);
                const qk_sc_sz = align256(n * heads * 4);
                const attn_blk_sz = qkv_sz + qk_i8_sz * 2 + qk_sc_sz * 2;
                const attn_sz = align256(n * dim * 2);
                const gu_sz = align256(n * 2 * inter * 2);
                const unf_sz = align256(l * unfold_dim * 2);
                const a1_sz = align256(l * model_dim * 2);
                const aligner_blk_sz = unf_sz + a1_sz;
                const attn_off = @max(attn_blk_sz, unf_sz);
                const attn_p = scratch + attn_off;
                at += @max(patches_sz, @max(gu_sz, @max(attn_off + attn_sz, @max(aligner_blk_sz, span_sz))));

                const qi8_p = scratch + qkv_sz;
                const ki8_p = qi8_p + qk_i8_sz;
                const sq_p = ki8_p + qk_i8_sz;
                const sk_p = sq_p + qk_sc_sz;
                return .{
                    .patches = scratch,
                    .x = x_p,
                    .h = attn_p,
                    .qkv = scratch,
                    .attn = attn_p,
                    .tmp = 0,
                    .gu = scratch,
                    .mid = 0,
                    .cos = cos_p,
                    .sin = sin_p,
                    .unf = scratch,
                    .a1 = scratch + unf_sz,
                    .rows = x_p,
                    .span = scratch,
                    .xi8 = xi8_p,
                    .xsc = xsc_p,
                    .qi8 = qi8_p,
                    .ki8 = ki8_p,
                    .sq = sq_p,
                    .sk = sk_p,
                    .bytes = at,
                };
            }
            const sizes = [_]usize{ n * patch_in * 2, n * dim * 2, n * dim * 2, n * 3 * dim * 2, n * dim * 2, n * dim * 2, n * 2 * inter * 2, n * inter * 2, n * 32 * 4, n * 32 * 4, l * unfold_dim * 2, l * model_dim * 2, l * model_dim * 2, span_sz };
            var p: [sizes.len]u64 = undefined;
            for (sizes, 0..) |s, i| {
                p[i] = base + at;
                at += align256(s);
            }
            return .{ .patches = p[0], .x = p[1], .h = p[2], .qkv = p[3], .attn = p[4], .tmp = p[5], .gu = p[6], .mid = p[7], .cos = p[8], .sin = p[9], .unf = p[10], .a1 = p[11], .rows = p[12], .span = p[13], .bytes = at };
        }
    };

    /// The workspace for the largest picture up front (n patches, l aligner rows), so serving allocates nothing.
    pub fn reserve(tw: *Tower, n: usize, l: usize) !void {
        if (tw.work != null and n <= tw.work_n and l <= tw.work_l) return;
        const nn = @max(tw.work_n, n);
        const nl = @max(tw.work_l, l);
        const need = Work.plan(0, nn, nl, tw.w8a8).bytes;
        if (tw.work) |*w| w.free();
        tw.work = null;
        tw.work = try gpu.DeviceBuffer.alloc(tw.d, need);
        tw.work_n = nn;
        tw.work_l = nl;
        tw.cos_h = 0;
        tw.cos_w = 0;
        try tw.cos.ensureTotalCapacity(tw.gpa, nn * 32);
        try tw.sin.ensureTotalCapacity(tw.gpa, nn * 32);
    }

    /// The device bytes the tower holds: its weights and its workspace.
    pub fn bytes(tw: *const Tower) usize {
        return tw.weight_bytes + if (tw.work) |w| w.len else 0;
    }

    /// One picture's aligner rows bf16 [cells, 5120] from its host patches, at the returned address until the next.
    pub fn encode(tw: *Tower, g: picture.Grid, patches: []const u16, probe: ?Probe) !u64 {
        const n = g.patches();
        const l = g.n_llm_h * g.n_llm_w;
        if (tw.work == null or n > tw.work_n or l > tw.work_l) return error.PictureTooLarge;
        if (n == 0 or patches.len != n * patch_in or g.n_vit_h > merge * g.n_llm_h or g.n_vit_w > merge * g.n_llm_w) return error.BadImagePayload;
        const w = Work.plan(tw.work.?.ptr, n, l, tw.w8a8);
        const s = tw.stream;
        // the previous picture's work is done before its inputs are overwritten (blocking copies on the null stream)
        try s.synchronize();
        const same_rope = tw.cos_h == g.n_vit_h and tw.cos_w == g.n_vit_w and tw.cos.items.len == n * (head_dim / 2);
        if (!same_rope) {
            tw.cos_h = 0;
            tw.cos_w = 0;
            try ropeTables(g, &tw.cos, &tw.sin);
        }
        try gpu.copyH2D(tw.d, w.patches, std.mem.sliceAsBytes(patches));
        if (!same_rope) {
            try gpu.copyH2D(tw.d, w.cos, std.mem.sliceAsBytes(tw.cos.items));
            try gpu.copyH2D(tw.d, w.sin, std.mem.sliceAsBytes(tw.sin.items));
            tw.cos_h = g.n_vit_h;
            tw.cos_w = g.n_vit_w;
        }
        try Probe.call(probe, "cos", 0, w.cos, n * 32 * 4);
        try Probe.call(probe, "sin", 0, w.sin, n * 32 * 4);
        try linear(tw.k, s, w.patches, tw.patch_w, tw.patch_b, w.x, n, dim, patch_in);
        try Probe.call(probe, "embed", 0, w.x, n * dim * 2);
        for (tw.blocks, 0..) |b, i| {
            try tw.block(b, w, n);
            try Probe.call(probe, "block", i, w.x, n * dim * 2);
        }
        try rmsNorm(tw.k, s, w.x, tw.norm, w.h, n);
        try Probe.call(probe, "norm", 0, w.h, n * dim * 2);
        // the aligner: 3x3 cells unfolded (zeros past the grid), w1, gelu, w2
        try unfold(tw.k, s, w.h, w.unf, g);
        if (tw.w8a8) {
            try quantRht128Row(tw.k, s, w.unf, w.xi8, w.xsc, l, unfold_dim);
            try linearW8a8(tw.k, s, w.xi8, tw.al_w1, w.xsc, tw.al_w1_sc, tw.al_b1, w.a1, l, model_dim, unfold_dim);
            try gelu(tw.k, s, w.a1, l * model_dim);
            try quantRht128Row(tw.k, s, w.a1, w.xi8, w.xsc, l, model_dim);
            try linearW8a8(tw.k, s, w.xi8, tw.al_w2, w.xsc, tw.al_w2_sc, tw.al_b2, w.rows, l, model_dim, model_dim);
        } else {
            try linear(tw.k, s, w.unf, tw.al_w1, tw.al_b1, w.a1, l, model_dim, unfold_dim);
            try gelu(tw.k, s, w.a1, l * model_dim);
            try linear(tw.k, s, w.a1, tw.al_w2, tw.al_b2, w.rows, l, model_dim, model_dim);
        }
        try Probe.call(probe, "rows", 0, w.rows, l * model_dim * 2);
        return w.rows;
    }

    fn block(tw: *Tower, b: Block, w: Work, n: usize) !void {
        const s = tw.stream;
        const k = tw.k;
        if (tw.w8a8) {
            try rmsNormRht128Q8(k, s, w.x, b.norm1, w.xi8, w.xsc, n);
            try linearW8a8(k, s, w.xi8, b.wqkv, w.xsc, b.wqkv_sc, b.bqkv, w.qkv, n, 3 * dim, dim);
            try ropeQ8(k, s, w.qkv, w.cos, w.sin, w.qi8, w.ki8, w.sq, w.sk, n);
            try attentionI8qk(k, s, w.qi8, w.ki8, w.qkv, w.sq, w.sk, w.attn, n);
            try quantRht128_1024(k, s, w.attn, w.xi8, w.xsc, n);
            try linearAddW8a8(k, s, w.xi8, b.wo, w.xsc, b.wo_sc, b.bo, w.x, n, dim, dim);
            try rmsNormRht128Q8(k, s, w.x, b.norm2, w.xi8, w.xsc, n);
            try linearW8a8(k, s, w.xi8, b.w1, w.xsc, b.w1_sc, 0, w.gu, n, 2 * inter, dim);
            try siluMulRht128Q8(k, s, w.gu, w.xi8, w.xsc, n);
            try linearAddW8a8(k, s, w.xi8, b.w2, w.xsc, b.w2_sc, 0, w.x, n, dim, inter);
            return;
        }
        try rmsNorm(k, s, w.x, b.norm1, w.h, n);
        try linear(k, s, w.h, b.wqkv, b.bqkv, w.qkv, n, 3 * dim, dim);
        try rope(k, s, w.qkv, w.cos, w.sin, n);
        try attention(k, s, w.qkv, w.attn, n);
        try linearAdd(k, s, w.attn, b.wo, b.bo, w.x, w.tmp, n, dim, dim);
        try rmsNorm(k, s, w.x, b.norm2, w.h, n);
        try linear(k, s, w.h, b.w1, 0, w.gu, n, 2 * inter, dim);
        try siluMul(k, s, w.gu, w.mid, n);
        try linearAdd(k, s, w.mid, b.w2, 0, w.x, w.tmp, n, dim, inter);
    }

    /// The span's rows bf16 [span tokens, 5120] into `out`: the delimiters around encode's `rows`.
    pub fn spanRows(tw: *Tower, g: picture.Grid, rows: u64, out: u64) !void {
        try span(tw.k, tw.stream, rows, tw.image_start, tw.image_newline, tw.image_end, out, g.n_llm_w, g.n_llm_h);
    }

    /// Writes span rows into the tower's own disjoint scratch buffer (eliminating a separate 10.5 MiB Vision.span BO).
    pub fn spanRowsInWork(tw: *Tower, g: picture.Grid, rows: u64) !u64 {
        const w = Work.plan(tw.work.?.ptr, g.patches(), g.n_llm_h * g.n_llm_w, tw.w8a8);
        try tw.spanRows(g, rows, w.span);
        return w.span;
    }
};

/// y [m, o] bf16 = bf16(x [m, kk] . w [o, kk]^T (+ bias)), bias 0: none (a 128 x 128 output tile a block).
pub fn linear(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, bias: u64, y: u64, m: usize, o: usize, kk: usize) !void {
    if (m == 0 or o == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w);
    a.add(bias);
    a.add(y);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(o)));
    a.add(@as(i32, @intCast(kk)));
    if (k.linear_wmma) |wmma| if (kk > 0 and (kk & 31) == 0 and (x & 15) == 0 and (w & 15) == 0) {
        const tiles: u32 = @intCast(((m + 127) / 128) * ((o + 127) / 128));
        if (tiles > 0) try gpu.launch.launch(wmma, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, s, &a);
        return;
    };
    try gpu.launch.launch(k.linear, .{ .grid = .{ .x = @intCast((o + 127) / 128), .y = @intCast((m + 127) / 128) }, .block = .{ .x = 256 } }, s, &a);
}

/// y [m, o] bf16 += bf16(x [m, kk] . w [o, kk]^T (+ bias)), fused when linear_add_wmma is bound.
pub fn linearAdd(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, bias: u64, y: u64, tmp: u64, m: usize, o: usize, kk: usize) !void {
    if (m == 0 or o == 0) return;
    if (k.linear_add_wmma) |wmma| if (kk > 0 and (kk & 31) == 0 and (x & 15) == 0 and (w & 15) == 0) {
        var a: gpu.Args = .{};
        a.add(x);
        a.add(w);
        a.add(bias);
        a.add(y);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(o)));
        a.add(@as(i32, @intCast(kk)));
        const tiles: u32 = @intCast(((m + 127) / 128) * ((o + 127) / 128));
        if (tiles > 0) try gpu.launch.launch(wmma, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, s, &a);
        return;
    };
    try linear(k, s, x, w, bias, tmp, m, o, kk);
    try add(k, s, y, tmp, m * o);
}

/// out [rows, 1024] = RMSNorm(x) * w (eps 1e-6), one wave a row.
pub fn rmsNorm(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, out: u64, rows: usize) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w);
    a.add(out);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, dim));
    a.add(eps);
    try gpu.launch.launch(k.rms_norm, .{ .grid = .{ .x = @intCast((rows + 7) / 8) }, .block = .{ .x = 256 } }, s, &a);
}

fn blocksFor(count: usize, per: usize) u32 {
    return @intCast(@max(1, (count + per - 1) / per));
}

/// q and k of qkv [n, 3072] rotated in place by the picture's tables (cos, sin fp32 [n, 32]).
pub fn rope(k: *const Kernels, s: gpu.Stream, qkv: u64, cos_t: u64, sin_t: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(qkv);
    a.add(cos_t);
    a.add(sin_t);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, dim));
    a.add(@as(i32, heads));
    a.add(@as(i32, head_dim));
    const vec4 = ((qkv | cos_t | sin_t) & 7) == 0;
    try gpu.launch.launch(k.rope, .{ .grid = .{ .x = blocksFor(n * 2 * heads * (head_dim / 2), if (vec4) 256 * 4 else 256) }, .block = .{ .x = 256 } }, s, &a);
}

/// attn [n, 1024] = softmax(q k^T / 8) v per head, bidirectional (a block per 64 rows and head).
pub fn attention(k: *const Kernels, s: gpu.Stream, qkv: u64, attn: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(qkv);
    a.add(attn);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, dim));
    if (k.attention_wmma) |wmma| if (((qkv | attn) & 15) == 0) {
        try gpu.launch.launch(wmma, .{ .grid = .{ .x = blocksFor(n, 128), .y = heads }, .block = .{ .x = 256 } }, s, &a);
        return;
    };
    try gpu.launch.launch(k.attention, .{ .grid = .{ .x = blocksFor(n, 64), .y = heads }, .block = .{ .x = 256 } }, s, &a);
}

/// mid [n, 2816] = silu(gate) * up of gu [n, 5632].
pub fn siluMul(k: *const Kernels, s: gpu.Stream, gu: u64, mid: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(gu);
    a.add(mid);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, inter));
    const vec8 = ((gu | mid) & 15) == 0;
    try gpu.launch.launch(k.silu_mul, .{ .grid = .{ .x = blocksFor(n * inter, if (vec8) 256 * 8 else 256) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn gelu(k: *const Kernels, s: gpu.Stream, v: u64, count: usize) !void {
    if (count == 0) return;
    var a: gpu.Args = .{};
    a.add(v);
    a.add(@as(i64, @intCast(count)));
    const vec8 = (v & 15) == 0;
    try gpu.launch.launch(k.gelu, .{ .grid = .{ .x = blocksFor(count, if (vec8) 256 * 8 else 256) }, .block = .{ .x = 256 } }, s, &a);
}

/// unf [cells, 9216] = the 3x3 unfold of h [patches, 1024] over g's grids.
pub fn unfold(k: *const Kernels, s: gpu.Stream, h: u64, unf: u64, g: picture.Grid) !void {
    if (g.n_llm_h == 0 or g.n_llm_w == 0) return;
    var a: gpu.Args = .{};
    a.add(h);
    a.add(unf);
    a.add(@as(i32, @intCast(g.n_vit_w)));
    a.add(@as(i32, @intCast(g.n_vit_h)));
    a.add(@as(i32, @intCast(g.n_llm_w)));
    a.add(@as(i32, @intCast(g.n_llm_h)));
    a.add(@as(i32, dim));
    a.add(@as(i32, merge));
    try gpu.launch.launch(k.unfold, .{ .grid = .{ .x = blocksFor(g.n_llm_h * g.n_llm_w * dim, 256) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn add(k: *const Kernels, s: gpu.Stream, x: u64, y: u64, count: usize) !void {
    if (count == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    const vec8 = ((x | y) & 15) == 0;
    try gpu.launch.launch(k.add, .{ .grid = .{ .x = blocksFor(count, if (vec8) 256 * 8 else 256) }, .block = .{ .x = 256 } }, s, &a);
}

pub fn span(k: *const Kernels, s: gpu.Stream, rows: u64, start: u64, newline: u64, end: u64, out: u64, llm_w: usize, llm_h: usize) !void {
    const t = llm_h * (llm_w + 1) + 2;
    var a: gpu.Args = .{};
    a.add(rows);
    a.add(start);
    a.add(newline);
    a.add(end);
    a.add(out);
    a.add(@as(i32, @intCast(llm_w)));
    a.add(@as(i32, @intCast(llm_h)));
    a.add(@as(i32, model_dim));
    const vec8 = ((rows | start | newline | end | out) & 15) == 0;
    try gpu.launch.launch(k.span, .{ .grid = .{ .x = blocksFor(t * model_dim, if (vec8) 256 * 8 else 256) }, .block = .{ .x = 256 } }, s, &a);
}

/// Quantize BF16 [rows, kk] -> RHT-128 INT8 [rows, kk] + F32 scale[rows], kk positive multiple of 128.
pub fn quantRht128Row(k: *const Kernels, s: gpu.Stream, src: u64, dst: u64, scale: u64, rows: usize, kk: usize) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(scale);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(kk)));
    try gpu.launch.launch(k.quant_rht128_row.?, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fast 1-wave/row RHT-128 INT8 quantizer for K=1024 (8 rows/block).
pub fn quantRht128_1024(k: *const Kernels, s: gpu.Stream, src: u64, dst: u64, scale: u64, rows: usize) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(scale);
    a.add(@as(i32, @intCast(rows)));
    try gpu.launch.launch(k.quant_rht128_1024.?, .{ .grid = .{ .x = blocksFor(rows, 8) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused RMSNorm (D=1024) + RHT-128 + per-row INT8 quantization.
pub fn rmsNormRht128Q8(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, out_i8: u64, out_sc: u64, rows: usize) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w);
    a.add(out_i8);
    a.add(out_sc);
    a.add(@as(i32, @intCast(rows)));
    a.add(eps);
    try gpu.launch.launch(k.rms_norm_rht128_q8.?, .{ .grid = .{ .x = blocksFor(rows, 8) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused SiLU(gate)*up + RHT-128 + per-row INT8 quantization of gu [n, 5632] -> mid_i8 [n, 2816].
pub fn siluMulRht128Q8(k: *const Kernels, s: gpu.Stream, gu: u64, mid_i8: u64, mid_sc: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(gu);
    a.add(mid_i8);
    a.add(mid_sc);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, inter));
    try gpu.launch.launch(k.silu_mul_rht128_q8.?, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, s, &a);
}

/// y [m, o] bf16 = bf16((x_i8 . w_i8^T) * (sx * sw) (+ bias)), W8A8 INT8 WMMA.
pub fn linearW8a8(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, sx: u64, sw: u64, bias: u64, y: u64, m: usize, o: usize, kk: usize) !void {
    if (m == 0 or o == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w);
    a.add(sx);
    a.add(sw);
    a.add(bias);
    a.add(y);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(o)));
    a.add(@as(i32, @intCast(kk)));
    const tiles: u32 = @intCast(((m + 127) / 128) * ((o + 127) / 128));
    if (tiles > 0) try gpu.launch.launch(k.linear_w8a8.?, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, s, &a);
}

/// y [m, o] bf16 += bf16((x_i8 . w_i8^T) * (sx * sw) (+ bias)), fused W8A8 INT8 WMMA.
pub fn linearAddW8a8(k: *const Kernels, s: gpu.Stream, x: u64, w: u64, sx: u64, sw: u64, bias: u64, y: u64, m: usize, o: usize, kk: usize) !void {
    if (m == 0 or o == 0) return;
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w);
    a.add(sx);
    a.add(sw);
    a.add(bias);
    a.add(y);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(o)));
    a.add(@as(i32, @intCast(kk)));
    const tiles: u32 = @intCast(((m + 127) / 128) * ((o + 127) / 128));
    if (tiles > 0) try gpu.launch.launch(k.linear_add_w8a8.?, .{ .grid = .{ .x = tiles }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused 2D RoPE + per-(token, head) INT8 quantization of Q and K (V untouched in qkv).
pub fn ropeQ8(k: *const Kernels, s: gpu.Stream, qkv: u64, cos_t: u64, sin_t: u64, q_i8: u64, k_i8: u64, sq: u64, sk: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(qkv);
    a.add(cos_t);
    a.add(sin_t);
    a.add(q_i8);
    a.add(k_i8);
    a.add(sq);
    a.add(sk);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, dim));
    try gpu.launch.launch(k.rope_q8.?, .{ .grid = .{ .x = blocksFor(n * 2 * heads, 8) }, .block = .{ .x = 256 } }, s, &a);
}

/// INT8-QK + BF16-PV FlashAttention (16 heads of 64, bidirectional).
pub fn attentionI8qk(k: *const Kernels, s: gpu.Stream, q_i8: u64, k_i8: u64, qkv: u64, sq: u64, sk: u64, attn: u64, n: usize) !void {
    if (n == 0) return;
    var a: gpu.Args = .{};
    a.add(q_i8);
    a.add(k_i8);
    a.add(qkv);
    a.add(sq);
    a.add(sk);
    a.add(attn);
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, dim));
    try gpu.launch.launch(k.attention_i8qk.?, .{ .grid = .{ .x = blocksFor(n, 128), .y = heads }, .block = .{ .x = 256 } }, s, &a);
}

extern "c" fn pow(x: f64, y: f64) f64;
extern "c" fn cos(x: f64) f64;
extern "c" fn sin(x: f64) f64;

/// engineLab's rope_tables: angle = f32(row if j < 16 else column) * f32(1 / pow(theta, (j % 16) / 16)), libc cos, sin.
pub fn ropeTables(g: picture.Grid, cos_out: *std.ArrayList(f32), sin_out: *std.ArrayList(f32)) !void {
    const half = head_dim / 2;
    const quarter = half / 2;
    const n = g.patches();
    var inv: [quarter]f32 = undefined;
    for (&inv, 0..) |*v, j| v.* = @floatCast(1.0 / pow(theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half))));
    cos_out.clearRetainingCapacity();
    sin_out.clearRetainingCapacity();
    if (cos_out.capacity < n * half or sin_out.capacity < n * half) return error.PictureTooLarge;
    for (0..n) |r| {
        const row: f32 = @floatFromInt(r / g.n_vit_w);
        const col: f32 = @floatFromInt(r % g.n_vit_w);
        for (0..half) |j| {
            const angle: f32 = (if (j < quarter) row else col) * inv[j % quarter];
            cos_out.appendAssumeCapacity(@floatCast(cos(@floatCast(angle))));
            sin_out.appendAssumeCapacity(@floatCast(sin(@floatCast(angle))));
        }
    }
}

test "the largest picture a 1024-token span holds is engineLab's 1021 cells" {
    try std.testing.expectEqual(@as(usize, 1021), maxCells(1024));
}

test "rope tables: rows for the first 16 pairs, columns after, angle 0 at the origin" {
    const a = std.testing.allocator;
    var c: std.ArrayList(f32) = .empty;
    defer c.deinit(a);
    var s: std.ArrayList(f32) = .empty;
    defer s.deinit(a);
    try c.ensureTotalCapacity(a, 6 * 32);
    try s.ensureTotalCapacity(a, 6 * 32);
    const g: picture.Grid = .{ .best_h = 28, .best_w = 42, .n_vit_h = 2, .n_vit_w = 3, .n_llm_h = 1, .n_llm_w = 1 };
    try ropeTables(g, &c, &s);
    try std.testing.expectEqual(@as(usize, 6 * 32), c.items.len);
    for (0..32) |j| try std.testing.expectEqual(@as(f32, 1), c.items[j]); // patch 0: row 0, column 0
    // patch 4: row 1, column 1; pair 0 has inv 1 -> cos(1)
    try std.testing.expectEqual(@as(f32, @floatCast(@cos(@as(f64, 1)))), c.items[4 * 32]);
    try std.testing.expectEqual(c.items[4 * 32], c.items[4 * 32 + 16]);
    // patch 2: row 0, column 2: rows' pairs are 1, columns' are cos(2 inv)
    try std.testing.expectEqual(@as(f32, 1), c.items[2 * 32 + 3]);
    try std.testing.expect(c.items[2 * 32 + 16] != 1);
}
