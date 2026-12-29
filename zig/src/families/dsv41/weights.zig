//! One rank's weights on the GPU in the served FITQ 2.0 / FP8 / BF16 layouts: native FITQ 2.0 Block-128 linears,
//! FITQ 2.0 mixed-code routed experts, Q4_0 DSpark routed experts, and FP8/BF16 dense projections. Every device tensor is listed by name.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const dio = @import("core").direct_io;

/// The size of one direct read for streaming large rank-cache entries directly to GPU.
const span_piece = 64 << 20;

pub const FitqLinearKind = enum(u8) {
    fq3p5_b128 = 2,
    fq4_b128 = 3,
    fq5_b128 = 4,
    fq6_b128 = 5,
    fq5p5_b128 = 6,
    plain8_b128 = 7,

    pub fn tileWords(self: FitqLinearKind) u32 {
        return switch (self) {
            .fq3p5_b128 => 28,
            .fq4_b128 => 32,
            .fq5_b128 => 40,
            .fq5p5_b128 => 44,
            .fq6_b128 => 48,
            .plain8_b128 => 64,
        };
    }
};

/// A native FITQ 2.0 Block-128 linear projection (`fq{3p5,4,5,5p5,6}_b128`, `plain8_b128`).
pub const FitqLinear = struct {
    kind: FitqLinearKind,
    streams: u64, // packed u32 tiles or plain8_b128 pre-XORed signed int8 tiles
    s_row: u64, // fp32 [N]
    out_signs: u64, // u32[(N+31)/32] when rot_out > 1; 0 when rot_out <= 1
    sign_in: u64, // u32[(K+31)/32]
    sign_in_hash: u64 = 0, // 64-bit Wyhash over sign_in bytes (enables safe shared rot_q_b128!)
    rot_in: u32,
    rot_out: u32,
    unit: f32,
    c_shift: f32,
    stream_bytes: u64, // bytes in `streams` (for paced L2 prefetch)
};

/// A linear projection:
/// - `fitq`: native FITQ 2.0 Block-128 projection (checkpoint part "fitq_meta_i32"); fitq_linear.zig runs it.
/// - `dense != 0` with `fp8_scales != 0`: FP8 E4M3fn [N, K] + UE8M0 block-32 scales [N, K/32]; dense.zig (fp8.hip) runs it.
/// - `dense != 0` with `fp8_scales == 0`: BF16 dense weight [N, K]; dense.zig (dense.hip) runs it.
pub const Linear = struct { k: u32, n: u32, dense: u64 = 0, fp8_scales: u64 = 0, fitq: ?FitqLinear = null };

/// A block's shared expert (run standalone beside the routed experts).
pub const SharedFfn = struct { w1: Linear, w3: Linear, w2: Linear };

/// A layer's FITQ 2.0 mixed-code Block-128 A8 routed experts (`fitq2_moe.hip`).
pub const FitqExperts = struct {
    gu_streams: u64,
    gu_s_row: u64,
    gu_out_signs: u64,
    gu_sign_in: u64,
    down_streams: u64,
    down_s_row: u64,
    down_out_signs: u64,
    down_sign_in: u64,
    desc: u64, // FITQ 2.0 tf_ds_fq2_expert_desc[e_local]
    gu_sign_in_hash: u64 = 0, // 64-bit Wyhash over gu_sign_in bytes (shared WHT128 detection)
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
};

/// A layer's TP=2 block-32 INT4 (Q4_0) routed experts (DSpark; fp8.hip / fitq_experts.zig).
pub const Q4Experts = struct {
    gu_data: u64,
    gu_scales: u64,
    down_data: u64,
    down_scales: u64,
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
};

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [4]Linear = undefined, // this rank's groups
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    n_experts: u32 = 0, // total routed expert count (e.g. 384 main, 128 DSpark)
    fitq_experts: ?FitqExperts = null, // EP=2 FITQ t3 routed experts
    q4_experts: ?Q4Experts = null, // TP=2 Q4_0 routed experts (DSpark)
    shared: ?SharedFfn = null, // the shared expert run standalone
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32
};

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16, or [V, d] u8 when embed_scale != 0 (native FITQ 2.0 int8row)
    embed_scale: u64 = 0, // [V] f16 per-row scale when embed is native int8row (0 for bf16)
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    buffers: std.ArrayList(gpu.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,

    pub fn releaseNames(w: *Weights) void {
        for (w.named.items) |n| w.gpa.free(n.name);
        w.named.clearAndFree(w.gpa);
    }

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Optional sidecar rank-cache file (TF_DS_WEIGHT_OVERRIDE) that replaces individual tensors
/// or sparse slices (`<key>|patch_ids` + `<key>|patch_data`) in-place on GPU with zero extra VRAM.
pub const OverrideCache = struct {
    file: std.Io.File,
    index: *const rank_cache.Index,
    io: std.Io,
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io, override: ?OverrideCache = null },
    shards: *const checkpoint.Shards,

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    src: Source,
    w: *Weights,
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes streamed via direct I/O and the time they took, for the load's log line
    span_ns: u64 = 0,
    override_entries: usize = 0,
    override_patches: usize = 0,
    override_keys_used: usize = 0,
    override_bytes: u64 = 0,

    fn overrideCache(L: *const Loader) ?OverrideCache {
        return switch (L.src) {
            .cache => |c| c.override,
            .shards => null,
        };
    }

    fn deinit(L: *Loader) void {
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try gpu.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    fn applySparsePatch(L: *Loader, ov: OverrideCache, key: []const u8, total_bytes: u64, dst_host: ?[]u8, dst_dev: ?*gpu.DeviceBuffer) !void {
        var ikb: [320]u8 = undefined;
        var lkb: [320]u8 = undefined;
        var dkb: [320]u8 = undefined;
        const dk = std.fmt.bufPrint(&dkb, "{s}|patch_data", .{key}) catch return error.NameTooLong;
        const ik = std.fmt.bufPrint(&ikb, "{s}|patch_ids", .{key}) catch return error.NameTooLong;
        if (ov.index.get(ik)) |ie| {
            const de = ov.index.get(dk) orelse return error.BadRankCache;
            if (ie.dtype != .i32 or de.dtype != .u8 or de.rank != 2) return error.UnexpectedTensor;
            const count = ie.numel();
            if (de.shape[0] != count) return error.BadSize;
            const stride: u64 = de.shape[1];
            try L.aux.resize(L.gpa, @intCast(ie.bytes));
            if (try ov.file.readPositionalAll(ov.io, L.aux.items, ie.offset) != ie.bytes) return error.ShortRead;
            if (dst_dev != null) try L.host.resize(L.gpa, @intCast(stride));
            for (0..count) |m| {
                const id_i32 = std.mem.readInt(i32, L.aux.items[4 * m ..][0..4], .little);
                if (id_i32 < 0) return error.BadRankCache;
                const dst_off: u64 = @as(u64, @intCast(id_i32)) * stride;
                if (dst_off + stride > total_bytes) return error.BadSize;
                const src_off = de.offset + @as(u64, m) * stride;
                if (dst_host) |out| {
                    if (try ov.file.readPositionalAll(ov.io, out[@intCast(dst_off)..][0..@intCast(stride)], src_off) != stride) return error.ShortRead;
                } else if (dst_dev) |b| {
                    if (try ov.file.readPositionalAll(ov.io, L.host.items, src_off) != stride) return error.ShortRead;
                    try b.upload(@intCast(dst_off), L.host.items);
                }
            }
            L.override_patches += count;
            L.override_keys_used += 2;
            L.override_bytes += de.bytes;
            return;
        }
        // Variable-length byte-range sparse patch (e.g. FITQ 2.0 mixed-code down_streams):
        // `<key>|patch_offs` (i64 [M]) + `<key>|patch_lens` (i64 [M]) + `<key>|patch_data` (u8 [sum(lens)]).
        const ok = std.fmt.bufPrint(&ikb, "{s}|patch_offs", .{key}) catch return error.NameTooLong;
        const oe = ov.index.get(ok) orelse return;
        const lk = std.fmt.bufPrint(&lkb, "{s}|patch_lens", .{key}) catch return error.NameTooLong;
        const le = ov.index.get(lk) orelse return error.BadRankCache;
        const de = ov.index.get(dk) orelse return error.BadRankCache;
        if (oe.dtype != .i64 or le.dtype != .i64 or de.dtype != .u8 or de.rank != 1) return error.UnexpectedTensor;
        const count = oe.numel();
        if (le.numel() != count) return error.BadSize;
        try L.aux.resize(L.gpa, @intCast(oe.bytes + le.bytes));
        const offs_buf = L.aux.items[0..@intCast(oe.bytes)];
        const lens_buf = L.aux.items[@intCast(oe.bytes)..][0..@intCast(le.bytes)];
        if (try ov.file.readPositionalAll(ov.io, offs_buf, oe.offset) != oe.bytes) return error.ShortRead;
        if (try ov.file.readPositionalAll(ov.io, lens_buf, le.offset) != le.bytes) return error.ShortRead;
        var src_rel: u64 = 0;
        for (0..count) |m| {
            const off_i64 = std.mem.readInt(i64, offs_buf[8 * m ..][0..8], .little);
            const len_i64 = std.mem.readInt(i64, lens_buf[8 * m ..][0..8], .little);
            if (off_i64 < 0 or len_i64 < 0) return error.BadRankCache;
            const dst_off: u64 = @intCast(off_i64);
            const seg_len: u64 = @intCast(len_i64);
            if (dst_off + seg_len > total_bytes or src_rel + seg_len > de.bytes) return error.BadSize;
            const src_off = de.offset + src_rel;
            if (seg_len > 0) {
                if (dst_host) |out| {
                    if (try ov.file.readPositionalAll(ov.io, out[@intCast(dst_off)..][0..@intCast(seg_len)], src_off) != seg_len) return error.ShortRead;
                } else if (dst_dev) |b| {
                    try L.host.resize(L.gpa, @intCast(seg_len));
                    if (try ov.file.readPositionalAll(ov.io, L.host.items, src_off) != seg_len) return error.ShortRead;
                    try b.upload(@intCast(dst_off), L.host.items);
                }
            }
            src_rel += seg_len;
        }
        if (src_rel != de.bytes) return error.BadSize;
        L.override_patches += count;
        L.override_keys_used += 3;
        L.override_bytes += de.bytes;
    }

    /// The entry's bytes, valid until the next entry().
    /// When a sidecar override holds `key` (whole tensor) or `<key>|patch_ids` + `<key>|patch_data` (sparse slices),
    /// its bytes replace/patch the base cache entry transparently.
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.overrideCache()) |ov| {
            if (ov.index.get(key)) |oe| {
                const want = try L.src.size(key);
                if (oe.bytes != want) return error.BadSize;
                try L.host.resize(L.gpa, @intCast(oe.bytes));
                if (try ov.file.readPositionalAll(ov.io, L.host.items, oe.offset) != oe.bytes) return error.ShortRead;
                L.override_entries += 1;
                L.override_keys_used += 1;
                L.override_bytes += oe.bytes;
                return L.host.items;
            }
        }
        try L.host.resize(L.gpa, try L.src.size(key));
        try L.src.read(key, L.host.items);
        const out = L.host.items;
        if (L.overrideCache()) |ov| try L.applySparsePatch(ov, key, out.len, out, null);
        return out;
    }

    /// plain(name, dtype).cuda(): the entry as it is; streams >= 32 MiB entries (e.g. embed.weight 1.23 GiB) via O_DIRECT.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        const key = try plan.plainKey(&kb, tensor, dtype);
        if (L.src == .cache) {
            if (L.src.cache.index.get(key)) |e| {
                if (e.bytes >= (32 << 20)) return L.uploadLargeCache(tensor, key);
            }
        }
        return L.upload(tensor, try L.entry(key));
    }

    /// Uploads a large cache entry directly to GPU in 64 MiB O_DIRECT chunks (avoids page-cache pressure on unified memory).
    fn uploadLargeCache(L: *Loader, name: []const u8, key: []const u8) !u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return L.upload(name, try L.entry(key)),
        };
        const e = c.index.get(key) orelse return error.MissingEntry;
        var b = try gpu.DeviceBuffer.alloc(L.d, @intCast(e.bytes));
        errdefer b.free();
        const whole_ov: ?rank_cache.Entry = if (c.override) |ov| ov.index.get(key) else null;
        if (whole_ov) |oe| {
            if (oe.bytes != e.bytes) return error.BadSize;
            try L.uploadEntryFromOverride(c.override.?, oe, &b);
        } else {
            if (L.direct == null) {
                var path: [64]u8 = undefined;
                L.direct = dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0)) catch null;
            }
            const chunk_max: usize = span_piece; // 64 MiB
            const buf_need = chunk_max + 2 * dio.alignment;
            if (L.span_buf == null or L.span_buf.?.len < buf_need) {
                if (L.span_buf) |old| std.heap.page_allocator.free(old);
                L.span_buf = null;
                L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), buf_need);
            }
            const buf = L.span_buf.?;
            const t0 = std.Io.Timestamp.now(c.io, .awake);
            var done: u64 = 0;
            while (done < e.bytes) {
                const want: usize = @intCast(@min(@as(u64, chunk_max), e.bytes - done));
                const file_off = e.offset + done;
                if (L.direct) |df| {
                    const base = std.mem.alignBackward(u64, file_off, dio.alignment);
                    const need = dio.span(file_off, want);
                    _ = try df.read(@alignCast(buf[0..need]), base, need);
                    const slice = buf[@intCast(file_off - base)..][0..want];
                    try b.upload(@intCast(done), slice);
                } else {
                    const slice = buf[0..want];
                    if (try c.file.readPositionalAll(c.io, slice, file_off) != want) return error.ShortRead;
                    try b.upload(@intCast(done), slice);
                }
                done += want;
            }
            L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
            L.span_bytes += e.bytes;

            // Optional sparse slice patch: `<key>|patch_ids` (i32 [M]) + `<key>|patch_data` (u8 [M, stride])
            if (c.override) |ov| try L.applySparsePatch(ov, key, e.bytes, null, &b);
        }
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = @intCast(e.bytes) });
        L.w.bytes += e.bytes;
        return b.ptr;
    }

    /// Loads a layer's FITQ 2.0 mixed-code Block-128 routed experts from the base cache or sidecar override `ov`.
    fn fitq2Experts(L: *Loader, ov: ?OverrideCache, p: []const u8) !FitqExperts {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.meta_i32|None", .{p});
        const mi_bytes = if (ov) |o| try L.readOverride(o, mi_key) else try L.entry(mi_key);
        if (mi_bytes.len != 16) return error.UnexpectedTensor;
        const expert_lo: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[0..4], .little));
        const e_local: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const d: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const inter: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const desc_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.desc|None", .{p});
        const desc_bytes = if (ov) |o| try L.readOverride(o, desc_key) else try L.entry(desc_key);
        if (desc_bytes.len != @as(usize, e_local) * 40) return error.BadSize;
        const desc = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.desc", .{p}), desc_bytes);
        const gu_si_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.gu_sign_in|None", .{p});
        const gu_si_bytes = if (ov) |o| try L.readOverride(o, gu_si_key) else try L.entry(gu_si_key);
        if (gu_si_bytes.len != (@as(usize, d) + 31) / 32 * 4) return error.BadSize;
        const gu_sign_in_hash = std.hash.Wyhash.hash(0, gu_si_bytes);
        const gu_sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.gu_sign_in", .{p}), gu_si_bytes);
        const gu_sr_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.gu_s_row|None", .{p});
        const gu_sr_bytes = if (ov) |o| try L.readOverride(o, gu_sr_key) else try L.entry(gu_sr_key);
        if (gu_sr_bytes.len != @as(usize, e_local) * 2 * inter * 4) return error.BadSize;
        const gu_s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.gu_s_row", .{p}), gu_sr_bytes);
        const gu_os_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.gu_out_signs|None", .{p});
        const gu_os_bytes = if (ov) |o| try L.readOverride(o, gu_os_key) else try L.entry(gu_os_key);
        if (gu_os_bytes.len != @as(usize, e_local) * ((2 * @as(usize, inter) + 31) / 32) * 4) return error.BadSize;
        const gu_out_signs = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.gu_out_signs", .{p}), gu_os_bytes);
        const gu_st_name = try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.gu_streams", .{p});
        const gu_st_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.gu_streams|None", .{p});
        const gu_streams = if (ov) |o| try L.uploadLargeOverride(o, gu_st_name, gu_st_key) else try L.uploadLargeCache(gu_st_name, gu_st_key);
        const dn_si_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.down_sign_in|None", .{p});
        const dn_si_bytes = if (ov) |o| try L.readOverride(o, dn_si_key) else try L.entry(dn_si_key);
        if (dn_si_bytes.len != @as(usize, e_local) * ((@as(usize, inter) + 31) / 32) * 4) return error.BadSize;
        const down_sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.down_sign_in", .{p}), dn_si_bytes);
        const dn_sr_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.down_s_row|None", .{p});
        const dn_sr_bytes = if (ov) |o| try L.readOverride(o, dn_sr_key) else try L.entry(dn_sr_key);
        if (dn_sr_bytes.len != @as(usize, e_local) * d * 4) return error.BadSize;
        const down_s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.down_s_row", .{p}), dn_sr_bytes);
        const dn_os_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.down_out_signs|None", .{p});
        const dn_os_bytes = if (ov) |o| try L.readOverride(o, dn_os_key) else try L.entry(dn_os_key);
        if (dn_os_bytes.len != @as(usize, e_local) * ((@as(usize, d) + 31) / 32) * 4) return error.BadSize;
        const down_out_signs = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.down_out_signs", .{p}), dn_os_bytes);
        const dn_st_name = try std.fmt.bufPrint(&nb, "{s}.ffn.fitq2.down_streams", .{p});
        const dn_st_key = try std.fmt.bufPrint(&kb, "{s}.ffn.fitq2.down_streams|None", .{p});
        const down_streams = if (ov) |o| try L.uploadLargeOverride(o, dn_st_name, dn_st_key) else try L.uploadLargeCache(dn_st_name, dn_st_key);
        return .{
            .gu_streams = gu_streams,
            .gu_s_row = gu_s_row,
            .gu_out_signs = gu_out_signs,
            .gu_sign_in = gu_sign_in,
            .down_streams = down_streams,
            .down_s_row = down_s_row,
            .down_out_signs = down_out_signs,
            .down_sign_in = down_sign_in,
            .desc = desc,
            .gu_sign_in_hash = gu_sign_in_hash,
            .expert_lo = expert_lo,
            .e_local = e_local,
            .d = d,
            .inter = inter,
        };
    }

    /// Loads a layer's TP=2 block-32 INT4 (Q4_0) routed experts from the rank cache.
    fn q4Experts(L: *Loader, p: []const u8) !Q4Experts {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_bytes = try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.q4.meta_i32|None", .{p}));
        if (mi_bytes.len != 16) return error.UnexpectedTensor;
        const expert_lo: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[0..4], .little));
        const e_local: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const d: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const inter: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const gu_data = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.q4.gu_data", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.q4.gu_data|None", .{p}));
        const gu_scales = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.q4.gu_scales", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.q4.gu_scales|None", .{p}));
        const down_data = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.q4.down_data", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.q4.down_data|None", .{p}));
        const down_scales = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.q4.down_scales", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.q4.down_scales|None", .{p}));
        return .{
            .gu_data = gu_data,
            .gu_scales = gu_scales,
            .down_data = down_data,
            .down_scales = down_scales,
            .expert_lo = expert_lo,
            .e_local = e_local,
            .d = d,
            .inter = inter,
        };
    }

    /// linear(prefix, cols, rows): sidecar FITQ override first (allows replacing FP8/BF16/t4/plain8 with FITQ 2.0
    /// in-place without duplicating base caches), then base FP8 / dense / FITQ.
    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        if (L.overrideCache()) |ov| {
            if (ov.index.get(try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_i32")) != null) {
                return L.fitqLinear(ov, prefix, cols, rows);
            }
        }
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "fp8_data"))) return L.fp8(prefix, cols, rows);
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "dense"))) return L.dense(prefix, cols, rows);
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_i32"))) return L.fitqLinear(null, prefix, cols, rows);
        return error.MissingEntry;
    }

    fn readOverride(L: *Loader, ov: OverrideCache, key: []const u8) ![]u8 {
        const oe = ov.index.get(key) orelse return error.MissingEntry;
        try L.host.resize(L.gpa, @intCast(oe.bytes));
        if (try ov.file.readPositionalAll(ov.io, L.host.items, oe.offset) != oe.bytes) return error.ShortRead;
        L.override_entries += 1;
        L.override_keys_used += 1;
        L.override_bytes += oe.bytes;
        return L.host.items;
    }

    fn uploadEntryFromOverride(L: *Loader, ov: OverrideCache, oe: rank_cache.Entry, b: *gpu.DeviceBuffer) !void {
        const chunk_max: usize = span_piece;
        try L.host.resize(L.gpa, @intCast(@min(@as(u64, chunk_max), oe.bytes)));
        var done_ov: u64 = 0;
        while (done_ov < oe.bytes) {
            const want: usize = @intCast(@min(@as(u64, chunk_max), oe.bytes - done_ov));
            if (try ov.file.readPositionalAll(ov.io, L.host.items[0..want], oe.offset + done_ov) != want) return error.ShortRead;
            try b.upload(@intCast(done_ov), L.host.items[0..want]);
            done_ov += want;
        }
        L.override_entries += 1;
        L.override_keys_used += 1;
        L.override_bytes += oe.bytes;
    }

    fn uploadLargeOverride(L: *Loader, ov: OverrideCache, name: []const u8, key: []const u8) !u64 {
        const oe = ov.index.get(key) orelse return error.MissingEntry;
        var b = try gpu.DeviceBuffer.alloc(L.d, @intCast(oe.bytes));
        errdefer b.free();
        try L.uploadEntryFromOverride(ov, oe, &b);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = @intCast(oe.bytes) });
        L.w.bytes += oe.bytes;
        return b.ptr;
    }

    fn parseFitqKind(raw: i32) !FitqLinearKind {
        return switch (raw) {
            2 => .fq3p5_b128,
            3 => .fq4_b128,
            4 => .fq5_b128,
            5 => .fq6_b128,
            6 => .fq5p5_b128,
            7 => .plain8_b128,
            else => error.UnexpectedTensor,
        };
    }

    /// Whether the source holds `key`.
    fn has(L: *const Loader, key: []const u8) bool {
        return switch (L.src) {
            .cache => |c| c.index.get(key) != null,
            .shards => |sh| if (checkpoint.describe(sh, key)) |_| true else |_| false,
        };
    }

    /// A dense projection's slice (plan.zig Builder.dense: `prefix|cols|rows|dense`, bf16 [N, K]) as it is.
    fn dense(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const key = try plan.partKey(&kb, prefix, cols, rows, "dense");
        const nk: [2]usize = switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 2 or e.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1] };
            },
            .shards => |sh| blk: {
                const d = try checkpoint.describe(sh, key);
                if (d.rank != 2 or d.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ d.shape[0], d.shape[1] };
            },
        };
        const ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.dense", .{prefix}), try L.entry(key));
        return .{ .k = @intCast(nk[1]), .n = @intCast(nk[0]), .dense = ptr };
    }

    /// A native FP8 E4M3fn + UE8M0 (block-32) projection: `prefix|cols|rows|fp8_data` (f8e4m3/u8 [N, K]) and `fp8_scales` (u8 [N, K/32]).
    fn fp8(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb_d: [256]u8 = undefined;
        var kb_s: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const dk = try plan.partKey(&kb_d, prefix, cols, rows, "fp8_data");
        const sk = try plan.partKey(&kb_s, prefix, cols, rows, "fp8_scales");
        const nk: [2]usize = switch (L.src) {
            .cache => |c| blk: {
                const ed = c.index.get(dk) orelse return error.MissingEntry;
                const es = c.index.get(sk) orelse return error.MissingEntry;
                if (ed.rank != 2 or (ed.dtype != .f8e4m3 and ed.dtype != .u8)) return error.UnexpectedTensor;
                if (es.rank != 2 or es.dtype != .u8) return error.UnexpectedTensor;
                if (ed.shape[1] % 32 != 0 or es.shape[0] != ed.shape[0] or es.shape[1] != ed.shape[1] / 32) return error.UnexpectedTensor;
                break :blk .{ ed.shape[0], ed.shape[1] };
            },
            .shards => |sh| blk: {
                const dd = try checkpoint.describe(sh, dk);
                const ds = try checkpoint.describe(sh, sk);
                if (dd.rank != 2 or (dd.dtype != .f8e4m3 and dd.dtype != .u8)) return error.UnexpectedTensor;
                if (ds.rank != 2 or ds.dtype != .u8) return error.UnexpectedTensor;
                if (dd.shape[1] % 32 != 0 or ds.shape[0] != dd.shape[0] or ds.shape[1] != dd.shape[1] / 32) return error.UnexpectedTensor;
                break :blk .{ dd.shape[0], dd.shape[1] };
            },
        };
        const d_bytes = try L.src.size(dk);
        const data_ptr = if (d_bytes >= (64 << 20))
            try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.fp8_data", .{prefix}), dk)
        else
            try L.upload(try std.fmt.bufPrint(&nb, "{s}.fp8_data", .{prefix}), try L.entry(dk));
        const sc_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fp8_scales", .{prefix}), try L.entry(sk));
        return .{ .k = @intCast(nk[1]), .n = @intCast(nk[0]), .dense = data_ptr, .fp8_scales = sc_ptr };
    }

    /// A native FITQ projection (`t4`, `plain8`, or FITQ 2.0 `fq*_b128`), from the base cache or sidecar override `ov`.
    fn fitqLinear(L: *Loader, ov: ?OverrideCache, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_i32");
        const mi_bytes = if (ov) |o| try L.readOverride(o, mi_key) else try L.entry(mi_key);
        if (mi_bytes.len != 20) return error.UnexpectedTensor;
        const kind = try parseFitqKind(std.mem.readInt(i32, mi_bytes[0..4], .little));
        const n: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const k: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const rot_in: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const rot_out: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[16..20], .little));
        const mf_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_f32");
        const mf_bytes = if (ov) |o| try L.readOverride(o, mf_key) else try L.entry(mf_key);
        if (mf_bytes.len != 8) return error.UnexpectedTensor;
        const unit: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[0..4], .little));
        const c_shift: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[4..8], .little));
        const st_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_streams");
        const stream_bytes: u64 = if (ov) |o| (o.index.get(st_key) orelse return error.MissingEntry).bytes else @intCast(try L.src.size(st_key));
        const st_name = try std.fmt.bufPrint(&nb, "{s}.fitq_streams", .{prefix});
        const streams = if (stream_bytes >= (64 << 20))
            (if (ov) |o| try L.uploadLargeOverride(o, st_name, st_key) else try L.uploadLargeCache(st_name, st_key))
        else
            try L.upload(st_name, if (ov) |o| try L.readOverride(o, st_key) else try L.entry(st_key));
        const sr_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_s_row");
        const sr_bytes = if (ov) |o| try L.readOverride(o, sr_key) else try L.entry(sr_key);
        if (sr_bytes.len != @as(usize, n) * 4) return error.BadSize;
        const s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_s_row", .{prefix}), sr_bytes);
        const si_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_sign_in");
        const si_bytes = if (ov) |o| try L.readOverride(o, si_key) else try L.entry(si_key);
        const sign_in_hash = std.hash.Wyhash.hash(0, si_bytes);
        const sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_sign_in", .{prefix}), si_bytes);
        const out_signs: u64 = if (rot_out > 1) blk: {
            const os_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_out_signs");
            break :blk try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_out_signs", .{prefix}), if (ov) |o| try L.readOverride(o, os_key) else try L.entry(os_key));
        } else 0;
        return .{
            .k = k,
            .n = n,
            .dense = 0,
            .fitq = .{
                .kind = kind,
                .streams = streams,
                .s_row = s_row,
                .out_signs = out_signs,
                .sign_in = sign_in,
                .sign_in_hash = sign_in_hash,
                .rot_in = rot_in,
                .rot_out = rot_out,
                .unit = unit,
                .c_shift = c_shift,
                .stream_bytes = stream_bytes,
            },
        };
    }

    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: usize) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            if ((hs[0] + hs[1]) * 4 > all.len) return error.BadSize;
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| lay.wo_a[g] = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        lay.groups = @intCast(ga[1]);
        lay.wo_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p}), s.woBCols(c), s.range(gl * c.o_lora));
        if (c.kv_sources.has(i)) {
            lay.comp_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) lay.comp_wgate = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null);
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                lay.idx_wk = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        lay.gate_b = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p}), .f32);
        const xp = s.expertParts(c);
        var kb2: [256]u8 = undefined;
        const f2_key = try std.fmt.bufPrint(&kb2, "{s}.ffn.fitq2.meta_i32|None", .{p});
        const ov_fitq2: ?OverrideCache = if (L.overrideCache()) |ov|
            (if (ov.index.get(f2_key) != null) ov else null)
        else
            null;
        const has_fitq2 = ov_fitq2 != null or L.has(f2_key);
        const has_q4_exp = L.has(try std.fmt.bufPrint(&kb2, "{s}.ffn.q4.meta_i32|None", .{p}));
        lay.n_experts = @intCast(n_experts);
        if (has_fitq2) {
            lay.fitq_experts = try L.fitq2Experts(ov_fitq2, p);
        } else if (has_q4_exp) {
            lay.q4_experts = try L.q4Experts(p);
        } else {
            return error.MissingEntry;
        }
        {
            var pb: [256]u8 = undefined;
            lay.shared = .{
                .w1 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w1", .{p}), xp.gu, null),
                .w3 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w3", .{p}), xp.gu, null),
                .w2 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half),
            };
        }
        if (c.engram_layers.has(i)) {
            lay.engram_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)));
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order).
pub fn load(gpa: std.mem.Allocator, d: *const gpu.Driver, src: Source, c: Config, s: plan.Split, dspark: bool) !Weights {
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w };
    defer L.deinit();
    const has_int8_embed = switch (src) {
        .cache => |ca| ca.index.get("embed.weight.q|None") != null and ca.index.get("embed.weight.scales|None") != null,
        .shards => false,
    };
    if (has_int8_embed) {
        w.embed = try L.plain("embed.weight.q", null);
        w.embed_scale = try L.plain("embed.weight.scales", null);
        std.log.info("weights: loaded native int8row embed.weight (saves 631 MiB/node)", .{});
    } else {
        w.embed = try L.plain("embed.weight", null);
    }
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    w.head = try L.linear("head", vr, null);
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    for (0..c.layers) |i| w.layers[i] = try L.block(c, s, try std.fmt.bufPrint(&nb, "layers.{d}", .{i}), i, c.experts);
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last}), null),
            .conf = try L.plain(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last}), null),
        };
    }
    if (L.span_bytes > 0) std.log.info("rank cache: {d:.1} GiB of large entries streamed via O_DIRECT in {d:.1} s", .{ @as(f64, @floatFromInt(L.span_bytes)) / (1 << 30), @as(f64, @floatFromInt(L.span_ns)) / 1e9 });
    if (L.overrideCache()) |ov| {
        const total_keys = ov.index.entries.count();
        if (L.override_keys_used != total_keys) {
            std.log.err("weight override: key mismatch (used {d} of {d} entries — wrong rank or incompatible bundle?)", .{ L.override_keys_used, total_keys });
            return error.BadRankCache;
        }
        std.log.info("weight override: applied {d} whole tensors + {d} sparse slices ({d:.2} GiB, {d}/{d} entries)", .{
            L.override_entries,
            L.override_patches,
            @as(f64, @floatFromInt(L.override_bytes)) / (1 << 30),
            L.override_keys_used,
            total_keys,
        });
    }
    return w;
}

test "FitqLinearKind metadata covers Block-128 kinds and rejects legacy 1.0 kinds" {
    try std.testing.expectError(error.UnexpectedTensor, Loader.parseFitqKind(0));
    try std.testing.expectError(error.UnexpectedTensor, Loader.parseFitqKind(1));
    try std.testing.expectEqual(@as(u32, 44), FitqLinearKind.fq5p5_b128.tileWords());
    try std.testing.expectEqual(@as(u32, 64), FitqLinearKind.plain8_b128.tileWords());
    try std.testing.expectEqual(FitqLinearKind.fq5p5_b128, try Loader.parseFitqKind(6));
    try std.testing.expectEqual(FitqLinearKind.plain8_b128, try Loader.parseFitqKind(7));
    try std.testing.expectError(error.UnexpectedTensor, Loader.parseFitqKind(8));
}

test "applySparsePatch supports variable-offset byte ranges (patch_offs + patch_lens + patch_data)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Write a minimal TFDSRK01 override file with patch_offs=[2, 10], patch_lens=[3, 4], patch_data="ABCwxyz".
    var offs: [16]u8 = undefined;
    std.mem.writeInt(i64, offs[0..8], 2, .little);
    std.mem.writeInt(i64, offs[8..16], 10, .little);
    var lens: [16]u8 = undefined;
    std.mem.writeInt(i64, lens[0..8], 3, .little);
    std.mem.writeInt(i64, lens[8..16], 4, .little);
    const pdata = "ABCwxyz";
    const json_idx =
        "[[\"k|None|patch_offs\",\"int64\",[2],0,16]," ++
        "[\"k|None|patch_lens\",\"int64\",[2],16,16]," ++
        "[\"k|None|patch_data\",\"uint8\",[7],32,7]]";
    var tail: [16]u8 = undefined;
    std.mem.writeInt(u64, tail[0..8], 39, .little);
    @memcpy(tail[8..16], rank_cache.magic);

    {
        var f = try tmp.dir.createFile(io, "ov.bin", .{});
        defer f.close(io);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        try buf.appendSlice(gpa, &offs);
        try buf.appendSlice(gpa, &lens);
        try buf.appendSlice(gpa, pdata);
        try buf.appendSlice(gpa, json_idx);
        try buf.appendSlice(gpa, &tail);
        try f.writeStreamingAll(io, buf.items);
    }

    var ov_file = try tmp.dir.openFile(io, "ov.bin", .{});
    defer ov_file.close(io);
    var ov_idx = try rank_cache.openFile(gpa, io, ov_file);
    defer ov_idx.deinit();

    var w: Weights = .{ .gpa = gpa };
    defer w.deinit();
    var L: Loader = .{
        .gpa = gpa,
        .d = undefined,
        .src = .{ .shards = undefined },
        .w = &w,
    };
    defer L.deinit();

    var dst: [16]u8 = @splat('.');
    try L.applySparsePatch(.{ .io = io, .file = ov_file, .index = &ov_idx }, "k|None", dst.len, &dst, null);
    try std.testing.expectEqualStrings("..ABC.....wxyz..", &dst);
    try std.testing.expectEqual(@as(usize, 2), L.override_patches);
    try std.testing.expectEqual(@as(usize, 3), L.override_keys_used);
    try std.testing.expectEqual(@as(u64, 7), L.override_bytes);
}
