//! The DSpark drafter of the served lane's concurrent decoder (dspark.py's Drafter, DraftPool and BatchDraftGraph as
//! multi.py runs them) on one TP rank: the streams' window rings in one pool, the target's taps absorbed into them
//! (absorb after a prompt chunk; absorb_many of every drafting stream's window rows after a round's forward, the served
//! TF_DS_EAGER_ABSORB), and N streams' drafts and confidences from one pass: BatchDraftGraph._body with
//! TF_DS_DRAFT_FUSED and the hc switch (the three stages, each sublayer's post fused into the next mixes; q's RMSNorm
//! writing wq_b's rotated rows and q's RoPE in wq_b's epilogue; the block rows' keys normed and roped, stored nowhere;
//! the sparse attention over the stream's 128 newest absorbed positions and its own block rows; wo_a's epilogue
//! rotating wo_b's rows; the MoE at top 3 of the routed experts and the shared one), the Markov loop (markov.py: the
//! vocabulary split over the ranks, the bias rows of 256 frequent tokens cached, each step's bests gathered) and the
//! confidence head (one fp32 GEMV as torch issues it). The served L2 prefetch forks move no bytes and are left out; the
//! RDMA gathers are NCCL all-gathers (the same bytes).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const plan = @import("plan.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri = @import("tri.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const tri_aux = @import("tri_aux.zig");
const dense = @import("dense.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const ops_mod = @import("ops.zig");
const markov_tokens = @import("markov_tokens.zig");
pub const scheduler_costs = @import("scheduler_costs.zig");

const Engine = prompt.Engine;
const Chunk = prompt.Chunk;
const notPorted = prompt.notPorted;

/// MultiDecoder's stream slots in the served lane (--parallel 4): the pool's streams.
pub const max_streams = 16; // the most streams any stream setting (Model.streams) gives the pool
/// The served pool's streams when unset (--parallel 4); the four-node lane serves 16.
pub const default_streams = 4;
/// A pass's rows at most: every stream's block (four streams: 20). Past kernels.decode_rows() (16 rows: four streams) the MoE gate is a
/// cuBLAS matmul with the plain routing and the attention one split (its pick list padded to 16 columns of -1).
pub const max_rows = max_streams * 5; // every stream of the pool, a five-row block each
/// kernels.decode_rows(): the row-invariant decode kernels' rows at most.
/// sparse_attn's pick list of a single-split call: padded with -1 to a multiple of 16 entries.
const pick_pad = 16;
/// dspark.py: ring_size = window + 16.
pub const ring_extra = 16;
/// The stages (DSpark blocks) and a stream's block rows at most.
pub const max_stages = 4;
pub const max_block = 8;
/// absorb_many's rows at most: every drafting stream's verify window (16 rows a round).
pub const max_absorb = 48; // a round's drafting rows at most (round.max_rows)

/// DraftPool: one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows [s * ring, (s + 1) * ring). Positions
/// below `absorbed[s]` are in slot s's rings.
pub const Pool = struct {
    rings: [max_stages]u64 = @splat(0),
    stages: usize,
    slots: usize,
    ring: usize,
    hd: usize,
    absorbed: [max_streams]usize = @splat(0),

    /// Zeros (torch.zeros), as the served pool starts.
    pub fn init(e: *const Engine, a: *prompt.Arena, slots: usize) !Pool {
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or slots > max_streams) return error.DrafterTooLarge;
        var p: Pool = .{ .stages = ds.blocks.len, .slots = slots, .ring = e.c.window + ring_extra, .hd = e.c.head_dim };
        for (0..p.stages) |j| {
            p.rings[j] = try a.take(p.planeBytes());
            try prompt.fill(e, p.rings[j], 0, p.planeBytes());
        }
        return p;
    }

    pub fn planeBytes(p: *const Pool) usize {
        return p.slots * p.ring * p.hd * 2;
    }

    /// Slot s's rows of stage j's plane (DraftPool.views[s].rings[j]).
    pub fn view(p: *const Pool, j: usize, s: usize) u64 {
        return p.rings[j] + s * p.ring * p.hd * 2;
    }
};

/// The points of a pass a checker sees, in the order the served build's recorder takes them (stage j: layer
/// layers + j): each stage's attention input rows and its stage's ring plane, its partial and gather, the MoE's input
/// rows, partial and gather; the streams and pre after the stages; the head's logits (this rank's columns); the drafts.
pub const Point = enum { attn_in, attn_ring, attn_out, attn_gather, moe_in, moe_out, moe_gather, stages_h, stages_pre, local, markov };

/// A checker of a pass's buffers between its steps (synchronized first by the checker): false stops the pass.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, stage: usize, dev: u64) anyerror!bool,
    /// A layer harness's re-anchoring (tf-dsv41-layer --anchor), as round.Probe's: before stage `stage` it may write
    /// reference streams over h (bf16 [R, hc, D]) and the carried pre-mix over pre (fp32 [R, hc]); true drops the
    /// pending post.
    anchor: ?*const fn (ctx: *anyopaque, stage: usize, h: u64, pre: u64) anyerror!bool = null,

    fn check(pb: ?Probe, what: Point, stage: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, stage, dev)) return error.DraftMismatch;
    }

    fn reanchor(pb: ?Probe, stage: usize, h: u64, pre: u64) !bool {
        const p = pb orelse return false;
        const f = p.anchor orelse return false;
        return f(p.ctx, stage, h, pre);
    }
};

/// An absorb_many item: a drafting stream's slot, its window rows' taps (bf16 [n, taps * D], contiguous rows) and the
/// window's first position.
pub const Item = struct { slot: usize, taps: u64, n: usize, start: usize };

/// The per-step gather of the Markov loop's bests: [world, rows, 4] fp32 into dst.
const MarkovGather = struct {
    e: *const Engine,
    dst: u64,
    dst_alt: u64 = 0,

    fn run(ctx: *anyopaque, send: u64, rows: usize, step: usize) anyerror!u64 {
        const g: *MarkovGather = @ptrCast(@alignCast(ctx));
        const dst = if ((step & 1) == 1 and g.dst_alt != 0) g.dst_alt else g.dst;
        try g.e.gatherF32(send, dst, rows * 4, .at(.draft_markov, step));
        return dst;
    }
};

/// A drafting stream's sampling key (tri_aux.MarkovKey); a pass given keys draws with aux.markov_race.
pub const SampleKey = tri_aux.MarkovKey;

/// The drafter pass's CUDA graphs (BatchDraftGraph), one a (streams, steps, race): every pointer it reads is fixed
/// and every per-pass value (ids, positions, slots, the pick lists, the keys) is uploaded ahead of the replay.
pub const PassGraphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, gpu.graph.Exec) = .empty,

    pub const Key = struct { streams: u32, steps: u32, race: bool = false };

    pub fn init(gpa: std.mem.Allocator) PassGraphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *PassGraphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |x| x.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    pub fn count(g: *const PassGraphs) usize {
        return g.map.count();
    }

    fn run(g: *PassGraphs, dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize, race: bool) !void {
        const key: Key = .{ .streams = @intCast(N), .steps = @intCast(steps), .race = race };
        if (g.map.getPtr(key)) |x| return x.launchOn(e.s);
        try gpu.graph.beginCapture(e.s, .thread_local);
        dr.body(e, ch, pool, N, steps, race, null) catch |err| {
            if (gpu.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try gpu.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try g.map.put(g.gpa, key, exec);
        try exec.launchOn(e.s);
    }
};

pub const Drafter = struct {
    ds: weights.DSpark,
    max_r: usize, // allocated row capacity (stream_cap * dspark_block, <= max_rows)
    n: usize, // a stream's block rows: [token, noise x (n - 1)]
    noise: i64,
    topk: usize,
    slots_moe: usize, // the MoE's slots a row: top-k routed and the shared expert
    taps_w: usize, // the taps' row width: taps * D
    // the pass's index rows (int64, max_rows a row: ids, positions, window positions, ring bases, zeros, -1), bidx
    // [max_rows, n] (each row's stream's block rows; a single-split pass's padded to 16 columns of -1), wlo int64 [1] =
    // 0 (Model._zero)
    rows: u64,
    bidx: u64,
    wlo: u64,
    // the streams and the mHC state
    h: u64,
    h_alt: u64,
    x: u64,
    part: u64,
    pre: u64,
    pre_a: u64,
    pre_f: u64,
    post: u64,
    comb: u64,
    // attention
    qa: u64,
    ykv: u64,
    qr: u64,
    q: u64,
    kvb: u64, // bf16 [R, head_dim]: the block rows' keys
    o: u64,
    pm_: u64,
    pl_: u64,
    po_: u64,
    u: u64,
    pa: u64,
    ga: u64,
    // MoE
    gl: u64,
    xf: u64, // fp32 [R, D]: a wide pass's rows for the gate's cuBLAS matmul
    gate_f: [max_stages]u64, // fp32 [experts, D]: each stage's gate widened (gate_w.float())
    pick: u64,
    mw: u64,
    pm: u64,
    gm: u64,
    q4_sc: fitq_experts.Scratch, // FITQ 2.0 routed MoE scratch
    sh_g: u64 = 0, // shared expert scratch for fallback
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    // the head
    xc: u64, // bf16 [R, D]: the collapsed streams (pre-norm: the confidence head reads them)
    xn: u64,
    local: u64, // fp32 [R, this rank's vocabulary columns]
    // the Markov loop
    mk: tri_markov.Markov,
    msc: tri_markov.Scratch,
    mg: u64, // fp32 [world, max_streams, 4]: a step's gathered bests
    mg_direct: bool = false, // true when mg points to a Direct RDMA buffer (>= 8 KiB, supports +4096 ping-pong)
    keys: u64, // tri_aux.MarkovKey [max_streams]: a sampled pass's keys (aux.markov_race reads them)
    out: u64, // int64 [max_streams, n + 1]: each stream's last token, then its drafts
    // the confidence head
    confw: u64, // fp32 [D + rank]: the head's weight widened (conf.float())
    conf: u64, // fp32 [max_rows]
    // absorbs: the taps rows (one item's or the items' cat), main_proj's rows, main_x, each stage's wkv rows, the
    // keys' normed rows (kv_norm_rope's out, not read), positions and ring rows
    at: u64,
    ay: u64,
    ax: u64,
    ak: [max_stages]u64,
    ao: u64,
    apos: u64,
    arows: u64,
    // OPT-F6: pre-rotated shared-sign_in wq_a+wkv state fused into aux.hc_finish_dec_rot_q1 (intra-stage only).
    attn_rot_ready: bool = false,
    // Phase 2B: pre-rotated MoE+shared A8 state fused into FFN aux.hc_finish_dec_rot_q1 (intra-stage only).
    ffn_rot_ready: bool = false,
    // Paced L2 prefetch stream for hiding next-stage MTP weights + draft_head behind RDMA AllGather waits.
    pf: ?gpu.Stream = null,
    pf_fork: ?gpu.Event = null,
    pf_join: ?gpu.Event = null,
    pf_out: bool = false,
    // the pass's graphs (BatchDraftGraph: one a streams and steps; null: eager)
    graphs: ?*PassGraphs = null,
    // the last pass on the host: each stream's drafts and confidences (`steps` of them)
    streams: usize = 0,
    steps: usize = 0,
    drafts: [max_streams][max_block]i64 = undefined,
    confs: [max_streams][max_block]f32 = undefined,

    /// Every buffer for passes of up to max_rows rows and absorbs of up to a ring of rows; the Markov loop's cached
    /// bias rows (Markov.fill, at load as served) for rank s.rank of s.world.
    pub fn init(e: *const Engine, a: *prompt.Arena, sp: plan.Split) !Drafter {
        return initMax(e, a, sp, max_streams);
    }

    /// Row capacity for `stream_cap` concurrent streams and `block` rows/stream (explicit `usize` to avoid `@min` narrowing).
    pub fn rowCapacity(stream_cap: usize, block: usize) usize {
        const s_cap: usize = @max(@as(usize, 1), @min(@as(usize, max_streams), stream_cap));
        return @min(@as(usize, max_rows), s_cap * block);
    }

    /// Even row stride for `dr.rows` (each i64 row starts 16-byte aligned even when `stream_cap * block` is odd).
    fn rowStride(r: usize) usize {
        return (r + 1) & ~@as(usize, 1);
    }

    pub const DirectBufs = struct { ga: u64 = 0, gm: u64 = 0, mg: u64 = 0, eph_base: u64 = 0, eph_bytes: usize = 0 };

    /// Same as init, sizing pass buffers to at most `stream_cap` concurrent streams (saves ~195 MiB GTT at streams=4).
    pub fn initMax(e: *const Engine, a: *prompt.Arena, sp: plan.Split, stream_cap: usize) !Drafter {
        return initMaxWithDirect(e, a, sp, stream_cap, .{});
    }

    pub fn initMaxWithDirect(e: *const Engine, a: *prompt.Arena, sp: plan.Split, stream_cap: usize, direct: DirectBufs) !Drafter {
        const c = e.c;
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or c.dspark_block > max_block or c.dspark_block == 0) return error.DrafterTooLarge;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const R: usize = rowCapacity(stream_cap, c.dspark_block);
        const b0 = ds.blocks[0];
        const hl = b0.wq_b.n / hd; // the blocks' heads (TP2's on a 2D node too: TP2 inside the pair)
        var dr: Drafter = undefined;
        dr.ds = ds;
        dr.max_r = R;
        dr.n = c.dspark_block;
        dr.noise = c.dspark_noise;
        dr.topk = c.draft_top_k;
        dr.slots_moe = c.draft_top_k + 1;
        dr.taps_w = c.dspark_taps.slice().len * d;
        dr.streams = 0;
        dr.steps = 0;
        dr.attn_rot_ready = false;
        dr.ffn_rot_ready = false;
        dr.pf = null;
        dr.pf_fork = null;
        dr.pf_join = null;
        dr.pf_out = false;
        dr.graphs = null;
        var eph: prompt.Arena.EphAlloc = .{ .base = direct.eph_base, .cap = direct.eph_bytes, .fallback = a };
        const s_cap: usize = @max(@as(usize, 1), @min(@as(usize, max_streams), stream_cap));
        dr.rows = try eph.take(6 * rowStride(R) * 8);
        dr.bidx = try eph.take(R * pick_pad * 8);
        dr.wlo = try a.take(8);
        try prompt.fill(e, dr.wlo, 0, 8);
        dr.h = try eph.take(R * hc * d * 2);
        dr.h_alt = try eph.take(R * hc * d * 2);
        dr.x = try eph.take(R * d * 2);
        dr.part = try eph.take(R * tri_basic.hc_blocks * 32 * 4);
        dr.pre = try eph.take(R * hc * 4);
        dr.pre_a = try eph.take(R * hc * 4);
        dr.pre_f = try eph.take(R * hc * 4);
        dr.post = try eph.take(R * hc * 4);
        dr.comb = try eph.take(R * hc * hc * 4);
        dr.qa = try eph.take(R * b0.wq_a.n * 2);
        dr.ykv = try eph.take(R * hd * 2);
        dr.qr = try eph.take(R * b0.wq_a.n * 2);
        dr.q = try eph.take(R * hl * hd * 2);
        dr.kvb = try eph.take(R * hd * 2);
        dr.o = try eph.take(R * hl * hd * 2);
        dr.pm_ = try eph.take(R * hl * tri_attn.attn_splits * 4);
        dr.pl_ = try eph.take(R * hl * tri_attn.attn_splits * 4);
        dr.po_ = try eph.take(R * hl * tri_attn.attn_splits * hd * 4);
        dr.u = try eph.take(R * b0.groups * b0.wo_a[0].n * 2);
        dr.pa = 0;
        dr.ga = if (direct.ga != 0) direct.ga else try eph.take(e.world * R * d * 4);
        const ne: usize = c.draft_experts;
        const use_aux_gate = if (e.t.aux) |ax| ax.gate != null and d == 5120 and ne % 64 == 0 else false;
        dr.gl = try eph.take(@max(@as(usize, 16), R) * (d / 256) * ne * 4);
        dr.xf = if (use_aux_gate) 0 else try eph.take(R * d * 4);
        dr.gate_f = @splat(0);
        if (!use_aux_gate) {
            for (ds.blocks, 0..) |lay, j| {
                dr.gate_f[j] = try a.take(ne * d * 4);
                try e.ops.f16ToF32(e.s, lay.gate_w, dr.gate_f[j], ne * d);
            }
        }
        dr.pick = try eph.take(R * dr.slots_moe * 4);
        dr.mw = try eph.take(R * dr.slots_moe * 4);
        dr.pm = 0;
        dr.gm = if (direct.gm != 0) direct.gm else try eph.take(e.world * R * d * 4);
        var exp_inter: usize = 0;
        if (b0.fitq_experts) |fex| {
            exp_inter = fex.inter;
            const sz = fitq_experts.Scratch.sizesForMode(R, dr.topk, d, fex.inter, fex.e_local, false);
            dr.q4_sc = .{
                .cap = R,
                .top_k = dr.topk,
                .e_local = fex.e_local,
                .act_i8 = try eph.take(sz[0]),
                .act_scale = try eph.take(sz[1]),
                .act_sum = try eph.take(sz[2]),
                .mid = try eph.take(sz[3]),
                .down_out = try eph.take(sz[4]),
                .rows_token = try eph.take(sz[5]),
                .rows_expert = try eph.take(sz[6]),
                .slot_to_pos = try eph.take(sz[7]),
                .groups = try eph.take(sz[8]),
                .bounds = try eph.take(sz[9]),
                .counters = try eph.take(sz[10]),
            };
        } else return notPorted(@src());
        const iw: usize = if (b0.shared) |sh| sh.w1.n else exp_inter;
        dr.sh_g = try eph.take(R * iw * 4);
        dr.sh_u = try eph.take(R * iw * 4);
        dr.sh_h = try eph.take(R * iw * 2);
        dr.xc = try eph.take(R * d * 2);
        dr.xn = try eph.take(R * d * 2);
        dr.local = try eph.take(R * e.w.head.n * 4);
        // the Markov loop: every token's slot -1 (none), then the cached rows of the first 256 frequent tokens
        const none = try a.take(c.vocab * 4);
        try gpu.fill32Async(e.d, e.s.handle, none, 0xffffffff, c.vocab);
        dr.mk = try tri_markov.Markov.init(c.*, sp, ds.markov_head, ds.markov_embed, none);
        const k = markov_tokens.cached.len;
        const tok = try eph.take(k * 8);
        try prompt.upload(e, tok, &markov_tokens.cached, k * 8);
        const cache = try a.take(k * dr.mk.cols * 2);
        const slot = try a.take(c.vocab * 4);
        {
            const host = try std.heap.page_allocator.alloc(i32, c.vocab);
            defer std.heap.page_allocator.free(host);
            @memset(host, -1);
            for (markov_tokens.cached, 0..) |t, j| host[@intCast(t)] = @intCast(j);
            try prompt.upload(e, slot, host.ptr, c.vocab * 4);
            try e.s.synchronize(); // (the host table is freed next)
        }
        try dr.mk.fill(e.t, tok, k, cache, slot);
        // Stage 5b: build MALL-resident INT8 markov_head slice (16.03 MiB vs 31.56 MiB FP16) for runtime cache misses
        // after filling the 256-row hot cache in exact FP16 (TF_DS_MARKOV_HEAD_INT8=0 to disable; target 0-bit exact).
        const want_mk_i8 = if (std.c.getenv("TF_DS_MARKOV_HEAD_INT8")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        if (want_mk_i8 and dr.mk.segs == 1 and dr.mk.rank_dim == tri_aux.markov_bias_rank) {
            if (e.t.aux) |ax| if (ax.markov_pack_i8 != null and ax.markov_bias_i8 != null) {
                const head_i8 = try a.take(dr.mk.n_cols * dr.mk.rank_dim);
                const head_scale = try a.take(dr.mk.n_cols * 4);
                try dr.mk.packI8(e.t, head_i8, head_scale);
                std.log.info("dsv41: rank {d} built MALL-resident INT8 markov_head ({d}x{d}, {d:.1} MiB vs {d:.1} MiB FP16)", .{
                    sp.rank,
                    dr.mk.n_cols,
                    dr.mk.rank_dim,
                    @as(f64, @floatFromInt(dr.mk.n_cols * dr.mk.rank_dim + dr.mk.n_cols * 4)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(dr.mk.n_cols * dr.mk.rank_dim * 2)) / (1024.0 * 1024.0),
                });
            };
        }
        dr.msc = .{
            .pv = try eph.take(s_cap * dr.mk.n_part * 4),
            .pi = try eph.take(s_cap * dr.mk.n_part * 4),
            .send = try a.take(s_cap * 4 * 4),
            .stage = try eph.take(s_cap * dr.mk.cols * 2),
        };
        try prompt.fill(e, dr.msc.send, 0, s_cap * 4 * 4);
        dr.mg = if (direct.mg != 0) direct.mg else try eph.take(dr.mk.world * s_cap * 4 * 4);
        dr.mg_direct = direct.mg != 0;
        dr.keys = try eph.take(s_cap * @sizeOf(SampleKey));
        dr.out = try eph.take(s_cap * (max_block + 1) * 8);
        // the confidence head
        const rank = c.markov_rank;
        dr.confw = try a.take((d + rank) * 4);
        try e.ops.f16ToF32(e.s, ds.conf, dr.confw, d + rank);
        dr.conf = try eph.take(R * 4);
        // absorbs
        const ring = c.window + ring_extra;
        dr.at = try a.take(ring * dr.taps_w * 2);
        dr.ay = try a.take(ring * d * 2);
        dr.ax = try a.take(ring * d * 2);
        dr.ak = @splat(0);
        for (0..ds.blocks.len) |j| dr.ak[j] = try a.take(ring * hd * 2);
        dr.ao = try a.take(ring * hd * 2);
        dr.apos = try a.take(ring * 8);
        dr.arows = try a.take(ring * 8);
        return dr;
    }

    fn row(dr: *const Drafter, i: usize) u64 {
        return dr.rows + i * rowStride(dr.max_r) * 8;
    }

    /// Keep count for `absorb`: explicitly typed `usize` so Zig 0.17 `@min` narrowing to `u8` cannot wrap `keep * 8` mod 256.
    pub fn absorbKeep(n: usize, ring: usize) usize {
        return @min(n, @min(ring, @as(usize, 128)));
    }

    /// Drafter.absorb into slot `slot`'s view: the target's taps rows of positions start .. start + n - 1 (bf16
    /// [n, taps * D], contiguous) into every stage's ring, the last ring rows of them: main_x = RMSNorm(main_proj @
    /// taps), each stage's wkv of it normed and roped into its ring row (position % ring).
    pub fn absorb(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *Pool, slot: usize, taps: u64, n: usize, start: usize) !void {
        if (n == 0 or slot >= pool.slots) return error.BadAbsorb;
        const keep: usize = absorbKeep(n, pool.ring);
        const first = start + n - keep;
        var pos: [max_absorb * 9]i64 = undefined;
        var rows: [max_absorb * 9]i64 = undefined;
        for (0..keep) |r| {
            pos[r] = @intCast(first + r);
            rows[r] = @intCast((first + r) % pool.ring);
        }
        try prompt.upload(e, dr.apos, &pos, keep * 8);
        try prompt.upload(e, dr.arows, &rows, keep * 8);
        try dr.mainKeys(e, ch, taps + (n - keep) * dr.taps_w * 2, keep);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.view(j, slot), pool.ring, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, keep, e.c.head_dim);
        }
        pool.absorbed[slot] = start + n;
    }

    /// Drafter.absorb_many: every item's rows in one pass over the pool's planes (ring row slot * ring + position %
    /// ring); the caller sets each slot's `absorbed` (eager: the kept length, known after sampling).
    pub fn absorbMany(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, items: []const Item) !void {
        var n: usize = 0;
        var pos: [max_absorb]i64 = undefined;
        var rows: [max_absorb]i64 = undefined;
        const direct_single = items.len == 1;
        for (items) |it| {
            if (it.slot >= pool.slots or n + it.n > max_absorb) return error.BadAbsorb;
            if (!direct_single) {
                try e.ops.copyRows(e.s, it.taps, dr.taps_w * 2, dr.at + n * dr.taps_w * 2, dr.taps_w * 2, dr.taps_w * 2, it.n);
            }
            for (0..it.n) |r| {
                const p = it.start + r;
                pos[n + r] = @intCast(p);
                rows[n + r] = @intCast(it.slot * pool.ring + p % pool.ring);
            }
            n += it.n;
        }
        if (n == 0) return;
        try prompt.upload(e, dr.apos, &pos, n * 8);
        try prompt.upload(e, dr.arows, &rows, n * 8);
        const taps_src = if (direct_single) items[0].taps else dr.at;
        try dr.mainKeys(e, ch, taps_src, n);
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, pool.rings[j], pool.slots * pool.ring, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, n, e.c.head_dim);
        }
    }

    /// main_x = RMSNorm(main_proj @ taps) of n rows, then every stage's wkv of it (stage_kv: one group).
    fn mainKeys(dr: *Drafter, e: *const Engine, ch: *const Chunk, taps: u64, n: usize) !void {
        const c = e.c;
        const d = c.hidden;
        const hd = c.head_dim;
        try prompt.grouped(e, ch, n, &.{dr.ds.main_proj}, &.{taps}, &.{dr.taps_w}, &.{dr.ay}, &.{d}, &.{.bf16});
        const S = dr.ds.blocks.len;
        const shared_fq2_wkv = blk: {
            if (S == 0 or ch.fql == null or n > ch.fql.?.cap) break :blk false;
            if (!fitq_linear.canFuseRmsnormRot256(e.fql, dr.ds.blocks[0].wkv, d)) break :blk false;
            for (dr.ds.blocks[1..S]) |lay| {
                if (!fitq_linear.canShareRotB128(e.fql, dr.ds.blocks[0].wkv, lay.wkv)) break :blk false;
            }
            break :blk true;
        };
        if (shared_fq2_wkv) {
            const fql = e.fql.?;
            const fsc = ch.fql.?;
            // Single fused RMSNorm + Block-128 rot+A8 quant shared across all S stages' wkv (-2 launches/absorb).
            try fitq_linear.rmsnormRot256(fql, e.s, dr.ds.blocks[0].wkv, fsc, dr.ay, d, dr.ds.main_norm, dr.ax, d, c.eps, n);
            var j0: usize = 0;
            if (S >= 2 and fitq_linear.canFusePairSmallBf16(e.fql, dr.ds.blocks[0].wkv, dr.ds.blocks[1].wkv, fsc, n)) {
                try fitq_linear.pairSmallBf16PreRotated(fql, e.s, dr.ds.blocks[0].wkv, dr.ds.blocks[1].wkv, fsc, fsc, dr.ak[0], hd, dr.ak[1], hd, n);
                j0 = 2;
            }
            for (j0..S) |j| {
                try fitq_linear.linearPreRotated(fql, e.s, dr.ds.blocks[j].wkv, fsc, dr.ak[j], hd, n, true, false);
            }
            return;
        }
        try tri_basic.rmsnorm(e.t, dr.ay, d, dr.ds.main_norm, dr.ax, d, c.eps, n, d);
        var ls: [max_stages]weights.Linear = undefined;
        var xs: [max_stages]u64 = undefined;
        var ldxs: [max_stages]usize = undefined;
        var ldos: [max_stages]usize = undefined;
        var types: [max_stages]prompt.DType = undefined;
        for (dr.ds.blocks, 0..) |lay, j| {
            ls[j] = lay.wkv;
            xs[j] = dr.ax;
            ldxs[j] = d;
            ldos[j] = hd;
            types[j] = .bf16;
        }
        try prompt.grouped(e, ch, n, ls[0..S], xs[0..S], ldxs[0..S], dr.ak[0..S], ldos[0..S], types[0..S]);
    }

    /// Whether a pass can draw with the streams' keys: the kit's aux.markov_race over a gathered Markov loop.
    pub fn races(dr: *const Drafter, e: *const Engine) bool {
        const ax = e.t.aux orelse return false;
        return ax.markov_race != null and dr.mk.races();
    }

    /// BatchDraftGraph.run for N streams (tokens at positions q0 in slots): each stream's `steps` drafts and their
    /// confidences into drafts / confs; rings hold positions before q0; `keys` (races()) draw each stream's drafts.
    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const SampleKey, probe: ?Probe) !void {
        const N = tokens.len;
        const n = dr.n;
        const R = N * n;
        const MR = dr.max_r;
        if (N == 0 or N > max_streams or R > MR or q0.len != N or slots.len != N) return notPorted(@src());
        if (steps == 0 or steps > n) return error.BadDraftPass;
        const race = if (keys) |k| blk: {
            if (k.len != N) return error.BadDraftPass;
            break :blk dr.races(e);
        } else false;
        if (race) try prompt.upload(e, dr.keys, keys.?.ptr, N * @sizeOf(SampleKey));
        // _body's index rows: ids [token, noise ...], positions q0 + j, window positions q0 - 1, ring bases
        const RS = rowStride(MR);
        var hv: [6 * max_rows]i64 = @splat(0);
        var hb: [max_rows * pick_pad]i64 = @splat(-1);
        const bw: usize = if (R > tri_aux.rowmm_max_rows) pick_pad else n; // matches sparseAttn split_max_rows
        for (0..N) |i| {
            if (slots[i] < 0 or slots[i] >= pool.slots) return error.BadSlot;
            for (0..n) |j| {
                const r = i * n + j;
                hv[0 * RS + r] = if (j == 0) tokens[i] else dr.noise;
                hv[1 * RS + r] = q0[i] + @as(i64, @intCast(j));
                hv[2 * RS + r] = q0[i] - 1;
                hv[3 * RS + r] = slots[i] * @as(i64, @intCast(pool.ring));
                hv[4 * RS + r] = 0;
                hv[5 * RS + r] = -1;
                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);
            }
        }
        try prompt.upload(e, dr.rows, &hv, 6 * RS * 8);
        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
        // the Markov loop's out [N, steps + 1]: each stream's last token first
        const ts = steps + 1;
        var ho: [max_streams * (max_block + 1)]i64 = @splat(0);
        for (0..N) |i| ho[i * ts] = tokens[i];
        try prompt.upload(e, dr.out, &ho, N * ts * 8);
        if (dr.graphs != null and probe == null) try dr.graphs.?.run(dr, e, ch, pool, N, steps, race) else try dr.body(e, ch, pool, N, steps, race, probe);
        // one host read: the drafts and the confidences
        try e.s.synchronize();
        var hc: [max_streams * max_block]f32 = undefined;
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(ho[0 .. N * ts]), dr.out);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(hc[0 .. N * steps]), dr.conf);
        for (0..N) |i| for (0..steps) |j| {
            dr.drafts[i][j] = ho[i * ts + 1 + j];
            dr.confs[i][j] = hc[i * steps + j];
        };
        dr.streams = N;
        dr.steps = steps;
    }

    /// Enables async L2 weight prefetch on a dedicated stream (mirrors `round.Round.usePrefetch`, HIP-graph capturable).
    pub fn usePrefetch(dr: *Drafter, e: *const Engine) !void {
        if (dr.pf != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        dr.pf_fork = try gpu.Event.init(e.d, false);
        dr.pf_join = try gpu.Event.init(e.d, false);
        dr.pf = s;
    }

    pub fn dropPrefetch(dr: *Drafter) void {
        if (dr.pf_fork) |*x| x.deinit();
        if (dr.pf_join) |*x| x.deinit();
        if (dr.pf) |*s| s.deinit();
        dr.pf_fork = null;
        dr.pf_join = null;
        dr.pf = null;
        dr.pf_out = false;
    }

    fn prefetch(dr: *Drafter, e: *const Engine, ranges: []const [2]u64, budget: u64) !void {
        const s = dr.pf orelse return;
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
        try dr.pf_fork.?.record(e.s);
        try s.wait(dr.pf_fork.?);
        try e.ops.l2Prefetch(s, a);
        try dr.pf_join.?.record(s);
        dr.pf_out = true;
    }

    fn joinPrefetch(dr: *Drafter, e: *const Engine) !void {
        if (!dr.pf_out) return;
        try e.s.wait(dr.pf_join.?);
        dr.pf_out = false;
    }

    fn linearBytes(l: weights.Linear) [2]u64 {
        if (l.fitq) |fl| return .{ fl.streams, fl.stream_bytes };
        if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
        return .{ 0, 0 };
    }

    const PendingGather = struct { ptr: u64, f16: bool };

    fn canDecodeF16Gather(e: *const Engine, R: usize, probe: ?Probe) bool {
        if (e.decode_fp16_gather == .off or probe != null or e.world > 2) return false;
        const ax = e.t.aux orelse return false;
        return ax.hc_mix_dec != null and ax.hc_post != null and
            e.c.hidden == tri_aux.hc_d and R <= tri_aux.hc_dec_max_rows;
    }

    /// The pass's device work for N streams of `steps` drafts, from the rows' embeddings to the confidence head (its
    /// inputs uploaded, a sampled pass's keys too): what a pass graph captures; `race` draws the steps with the keys.
    fn body(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize, race: bool, probe: ?Probe) !void {
        const c = e.c;
        const t = e.t;
        const n = dr.n;
        const R = N * n;
        const d = c.hidden;
        const hc_fn_bytes: u64 = @as(u64, 24) * 4 * d * 4;
        const gate_bytes: u64 = @as(u64, c.draft_experts) * d * 2;
        const head_w = dr.ds.draft_head orelse e.w.head;
        const f16_ok = canDecodeF16Gather(e, R, probe);
        // the streams: every row's token embedding in each stream, pre (1, 0, 0, 0)
        try prompt.embedInit(e, dr.row(0), dr.h, dr.pre, R);
        // _stages_fused
        var h = dr.h;
        var spare = dr.h_alt;
        var pre = dr.pre;
        var pre_f = dr.pre_f;
        var pending: ?PendingGather = null;
        for (dr.ds.blocks, 0..) |lay, j| {
            if (try Probe.reanchor(probe, j, h, pre)) pending = null;
            const attn_rot: ?tri_hc.FinishRot = if (ch.fql) |fsc| blk: {
                if (lay.wq_a.k == d and fitq_linear.canFusePairSmallBf16(e.fql, lay.wq_a, lay.wkv, fsc, R) and
                    fitq_linear.canShareRotB128(e.fql, lay.wq_a, lay.wkv))
                {
                    const fl1 = lay.wq_a.fitq.?;
                    break :blk .{ .q1 = .{
                        .sign_in = fl1.sign_in,
                        .act_i8 = fsc.act_i8,
                        .act_scale = fsc.act_scale,
                        .act_sum = fsc.act_sum,
                        .skip_out = (probe == null),
                    } };
                }
                break :blk null;
            } else null;
            const attn_mix = try dr.mixRot(e, h, &spare, &pending, lay.hc_attn, pre, lay.attn_norm, dr.pre_a, attn_rot, R);
            h = attn_mix.src;
            dr.attn_rot_ready = attn_mix.rotated;
            try Probe.check(probe, .attn_in, j, dr.x);
            try Probe.check(probe, .attn_ring, j, pool.rings[j]);
            const attn_f16 = try dr.attention(e, ch, pool, j, R, f16_ok);
            try Probe.check(probe, .attn_out, j, e.sendOf(dr.pa, dr.ga, R * d * 4));
            // Prefetch this stage's FFN weights into MALL while RDMA attn AllGather (~65-115 us) is in flight.
            const sh_g = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w1) else [2]u64{ 0, 0 };
            const sh_u = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w3) else [2]u64{ 0, 0 };
            const sh_d = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w2) else [2]u64{ 0, 0 };
            try dr.prefetch(e, &.{ .{ lay.hc_ffn[0], hc_fn_bytes }, .{ lay.gate_w, gate_bytes }, sh_g, sh_u, sh_d }, 12 << 20);
            if (attn_f16) {
                try e.gatherF16(e.sendOf(dr.pa, dr.ga, R * d * 2), dr.ga, R * d, .at(.draft_attn, j));
            } else {
                try e.gatherF32(e.sendOf(dr.pa, dr.ga, R * d * 4), dr.ga, R * d, .at(.draft_attn, j));
            }
            try Probe.check(probe, .attn_gather, j, dr.ga);
            pending = .{ .ptr = dr.ga, .f16 = attn_f16 };
            dr.ffn_rot_ready = false;
            const ffn_rot: ?tri_hc.FinishRot = if (lay.fitq_experts) |fex| blk: {
                if (R < fitq_experts.prefill_min_rows and fex.d == d and fex.gu_sign_in != 0 and R <= dr.q4_sc.cap) {
                    break :blk .{ .q1 = .{
                        .sign_in = fex.gu_sign_in,
                        .act_i8 = dr.q4_sc.act_i8,
                        .act_scale = dr.q4_sc.act_scale,
                        .act_sum = dr.q4_sc.act_sum,
                        .skip_out = false, // rowmmGate still reads BF16 dr.x
                    } };
                }
                break :blk null;
            } else null;
            const ffn_mix = try dr.mixRot(e, h, &spare, &pending, lay.hc_ffn, dr.pre_a, lay.ffn_norm, pre_f, ffn_rot, R);
            h = ffn_mix.src;
            dr.ffn_rot_ready = ffn_mix.rotated;
            try Probe.check(probe, .moe_in, j, dr.x);
            const moe_f16 = try dr.moe(e, ch, j, R, f16_ok);
            try Probe.check(probe, .moe_out, j, e.sendOf(dr.pm, dr.gm, R * d * 4));
            // Prefetch next stage's attention linears (or draft LM head on final stage) during RDMA MoE AllGather.
            if (j + 1 < dr.ds.blocks.len) {
                const nx = dr.ds.blocks[j + 1];
                try dr.prefetch(e, &.{ .{ nx.hc_attn[0], hc_fn_bytes }, linearBytes(nx.wq_a), linearBytes(nx.wkv), linearBytes(nx.wq_b) }, 16 << 20);
            } else {
                try dr.prefetch(e, &.{linearBytes(head_w)}, 16 << 20);
            }
            if (moe_f16) {
                try e.gatherF16(e.sendOf(dr.pm, dr.gm, R * d * 2), dr.gm, R * d, .at(.draft_moe, j));
            } else {
                try e.gatherF32(e.sendOf(dr.pm, dr.gm, R * d * 4), dr.gm, R * d, .at(.draft_moe, j));
            }
            try Probe.check(probe, .moe_gather, j, dr.gm);
            pending = .{ .ptr = dr.gm, .f16 = moe_f16 };
            std.mem.swap(u64, &pre, &pre_f);
        }
        if (pending) |gp| {
            if (gp.f16) {
                try tri_basic.hcPostF16(t, gp.ptr, h, dr.post, dr.comb, h, e.world, R, d);
            } else {
                try tri_basic.hcPost(t, gp.ptr, h, dr.post, dr.comb, h, e.world, R, d);
            }
        }
        const S = dr.ds.blocks.len;
        try Probe.check(probe, .stages_h, S, h);
        try Probe.check(probe, .stages_pre, S, pre);
        // the head on every row (this rank's columns: the Markov loop scores them without a gather).
        // When steps < n (N=3,4: steps=3 vs n=5) and no probe is attached, compact to only the N*steps rows
        // actually consumed by Markov + confidence head (cuts 40% wasted head_plain8 compute, 0-bit identical).
        try tri_basic.collapse(t, h, pre, dr.xc, R, d);
        const compact = steps < n and probe == null;
        const head_r: usize = if (compact) N * steps else R;
        const head_src: u64 = if (compact) dr.x else dr.xc;
        const mk_block: usize = if (compact) steps else n;
        if (compact) {
            try e.ops.copyRows(e.s, dr.xc, n * d * 2, dr.x, steps * d * 2, steps * d * 2, N);
        }
        if (ch.fql != null and head_r <= ch.fql.?.cap and fitq_linear.canFuseRmsnormRot256(e.fql, head_w, d)) {
            try fitq_linear.rmsnormRot256(e.fql.?, e.s, head_w, ch.fql.?, head_src, d, dr.ds.norm, dr.xn, d, c.eps, head_r);
            try fitq_linear.linearPreRotated(e.fql.?, e.s, head_w, ch.fql.?, dr.local, head_w.n, head_r, false, false);
        } else {
            try tri_basic.rmsnorm(t, head_src, d, dr.ds.norm, dr.xn, d, c.eps, head_r, d);
            try prompt.grouped(e, ch, head_r, &.{head_w}, &.{dr.xn}, &.{d}, &.{dr.local}, &.{head_w.n}, &.{.f32});
        }
        try dr.joinPrefetch(e);
        try Probe.check(probe, .local, S, dr.local);
        // the Markov loop: out [N, steps + 1], each stream's last token first.
        // Place send in-place inside dr.mg (direct_bufs[3]) and ping-pong +0/+4096 across odd/even steps so
        // a fast peer's one-sided RDMA WRITE for step i+1 can never overwrite step i before local markov_pick reads it.
        const ts = steps + 1;
        const mg_alt: u64 = if (dr.mg_direct) dr.mg + 4096 else 0;
        var g: MarkovGather = .{ .e = e, .dst = dr.mg, .dst_alt = mg_alt };
        var msc = dr.msc;
        if (dr.mk.split and e.world > 1) {
            msc.send = e.sendOf(dr.msc.send, dr.mg, N * 4 * 4);
            if (mg_alt != 0) msc.send_alt = e.sendOf(dr.msc.send, mg_alt, N * 4 * 4);
        }
        const rc: ?tri_markov.Race = if (race) .{ .f = t.aux.?.markov_race.?, .keys = dr.keys } else null;
        try dr.mk.steps(t, dr.local, dr.out, ts, N, mk_block, steps, msc, .{ .ctx = &g, .run = MarkovGather.run }, rc);
        try Probe.check(probe, .markov, S, dr.out);
        // the confidence head: [xc (fp32), the embedding rows the steps read (fp32)] @ conf^T, a stream's first steps rows
        try e.ops.dsparkConf(e.s, head_src, dr.ds.markov_embed, dr.out, dr.confw, dr.conf, d, c.markov_rank, steps, mk_block, N, c.vocab);
    }

    /// pre_mix of _stages_fused: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare
    /// buffer, which becomes the streams; no side stream in the drafter); returns the streams (and whether `rot` fused).
    fn mixRot(dr: *Drafter, e: *const Engine, h: u64, spare: *u64, pending: *?PendingGather, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, rot: ?tri_hc.FinishRot, R: usize) !tri_hc.HcPrePfResult {
        const c = e.c;
        if (pending.*) |gp| {
            const res = try tri_hc.hcPre2Rot(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, .{ .gathered = gp.ptr, .world = e.world, .h_out = spare.*, .g_f16 = gp.f16 }, null, rot, R, c.hidden);
            pending.* = null;
            spare.* = h;
            return res;
        }
        return tri_hc.hcPre2Rot(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, null, rot, R, c.hidden);
    }

    fn mix(dr: *Drafter, e: *const Engine, h: u64, spare: *u64, pending: *?PendingGather, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
        return (try dr.mixRot(e, h, spare, pending, params, pre_in, norm, pre_out, null, R)).src;
    }

    /// BatchDraftGraph._attention (fused): stage j's attention partial pa [R, D] (fp32 or Phase 3A fp16) from its mixed rows x.
    fn attention(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, j: usize, R: usize, want_f16: bool) !bool {
        const c = e.c;
        const t = e.t;
        const lay = dr.ds.blocks[j];
        const hd = c.head_dim;
        const rd = c.rope_dim;
        const hl = lay.wq_b.n / hd; // the block's heads (TP2's on a 2D node too)
        const rope = e.plain; // a window-only stage (Model._cs: ratio 0)
        const pos = dr.row(1);
        // attn_in(comp=False): wq_a and wkv (pre-rotated when fused into aux.hc_finish_dec_rot_q1, else grouped).
        const pre_rot = dr.attn_rot_ready;
        dr.attn_rot_ready = false;
        dr.ffn_rot_ready = false;
        if (pre_rot) {
            const fsc = ch.fql.?;
            try fitq_linear.pairSmallBf16PreRotated(e.fql.?, e.s, lay.wq_a, lay.wkv, fsc, fsc, dr.qa, lay.wq_a.n, dr.ykv, hd, R);
        } else {
            try prompt.grouped(e, ch, R, &.{ lay.wq_a, lay.wkv }, &.{ dr.x, dr.x }, &.{ c.hidden, c.hidden }, &.{ dr.qa, dr.ykv }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
        }
        // q_proj with rope: FITQ 2.0 fuses rmsnorm+rot_q256 and forward RoPE; dense/FP8 runs rmsnorm -> gemv/gemm -> ropeHeads.
        const fused_qnorm = ch.fql != null and R <= ch.fql.?.cap and fitq_linear.canFuseRmsnormRot256(e.fql, lay.wq_b, lay.wq_a.n);
        const fused_q_rope = fused_qnorm and fitq_linear.canFuseRope(e.fql, lay.wq_b, R, hd, rd);
        if (fused_qnorm) {
            try fitq_linear.rmsnormRot256(e.fql.?, e.s, lay.wq_b, ch.fql.?, dr.qa, lay.wq_a.n, lay.q_norm, dr.qr, lay.wq_a.n, c.eps, R);
        } else {
            try tri_basic.rmsnorm(t, dr.qa, lay.wq_a.n, lay.q_norm, dr.qr, lay.wq_a.n, c.eps, R, lay.wq_a.n);
        }
        if (fused_q_rope) {
            try fitq_linear.linearPreRotatedRope(e.fql.?, e.s, lay.wq_b, ch.fql.?, dr.q, lay.wq_b.n, rope.cos, rope.sin, pos, rd, R);
        } else if (fused_qnorm) {
            try fitq_linear.linearPreRotated(e.fql.?, e.s, lay.wq_b, ch.fql.?, dr.q, lay.wq_b.n, R, true, false);
        } else if (lay.wq_b.fitq != null) {
            const fql = e.fql orelse return error.NoFitqLinearKernels;
            const fsc = ch.fql orelse return error.NoFitqLinearScratch;
            try fitq_linear.linear(fql, e.s, lay.wq_b, fsc, dr.qr, lay.wq_a.n, dr.q, lay.wq_b.n, R, true, false);
        } else if (lay.wq_b.dense != 0) {
            if (R <= 20) {
                try dense.gemvBf16(e.dk orelse return error.NoDenseKernels, e.s, lay.wq_b, dr.qr, lay.wq_a.n, dr.q, lay.wq_b.n, R);
            } else {
                try dense.gemmOut(e.dk, e.s, e.blas, lay.wq_b, dr.qr, lay.wq_a.n, dr.q, lay.wq_b.n, R, false, true);
            }
        } else return notPorted(@src());
        if (!fused_q_rope) {
            try tri_norm.ropeHeads(t, dr.q, rope.cos, rope.sin, pos, rd, false, R, hl, hd);
        }
        // the block rows' keys: normed and roped, stored nowhere (ring row -1)
        const plane_rows = pool.slots * pool.ring;
        try tri_norm.kvNormRope(t, dr.ykv, lay.kv_norm, rope.cos, rope.sin, pos, pool.rings[j], plane_rows, dr.row(5), c.eps, true, rd, dr.kvb, R, hd);
        // each row sees its stream's 128 newest absorbed positions (to q0 - 1) and every block row of its stream.
        const uw = lay.groups * lay.wo_a[0].n;
        const gw = hl * hd / lay.groups;
        const fused_woa_parts = ch.fql != null and R <= ch.fql.?.cap and R <= tri_aux.rowmm_max_rows and
            fitq_linear.canFuseWoaAttnParts(e.fql, lay.wo_a[0..lay.groups], R, hl, hd, rd);
        const fused_woa_inv_rope = !fused_woa_parts and ch.fql != null and R <= ch.fql.?.cap and
            fitq_linear.canFuseWoaInvRope(e.fql, lay.wo_a[0..lay.groups], hd, rd);
        try tri_attn.sparseAttn(t, .{
            .q = dr.q,
            .out = dr.o,
            .rows = R,
            .h = hl,
            .hd = hd,
            .sink = lay.sink,
            .wsrc = pool.rings[j],
            .wsrc_rows = plane_rows,
            .wlo = dr.wlo,
            .ring = true,
            .comp = .{ .bf16 = dr.kvb },
            .idx = dr.bidx,
            .n_idx = dr.n,
            .pos = dr.row(2),
            .scale = prompt.scale(hd),
            .window = c.window,
            .wbase = dr.row(3),
            .cbase = dr.row(4),
            .ring_rows = pool.ring,
            .parts = .{ .pm = dr.pm_, .pl = dr.pl_, .po = dr.po_ },
            .skip_merge = fused_woa_parts,
            .split_max_rows = tri_aux.rowmm_max_rows,
            .is_draft = true,
        });
        if (!fused_woa_parts and !fused_woa_inv_rope) {
            try tri_norm.ropeHeads(t, dr.o, rope.cos, rope.sin, pos, rd, true, R, hl, hd);
        }
        // (on HIP the attention gather's own block: an in-place gather, Engine.sendOf)
        const sp = tri_attn.decodeSplits(R, true);
        const out_f16 = want_f16 and ch.fql != null and R <= ch.fql.?.cap and fitq_linear.canDecF16(e.fql, lay.wo_b, R);
        const out_dt: fitq_linear.OutDType = if (out_f16) .f16 else .f32;
        const pa_out = e.sendOf(dr.pa, dr.ga, R * c.hidden * (if (out_f16) @as(usize, 2) else 4));
        const fused_woa_wob = fused_woa_parts and
            fitq_linear.canFuseWoaWobDecOut(e.fql, lay.wo_a[0..lay.groups], lay.wo_b, ch.fql.?, R, hl, hd, rd, out_dt);
        if (fused_woa_wob) {
            try fitq_linear.woaWobDecFromAttnPartsOut(e.fql.?, e.s, lay.wo_a[0..lay.groups], lay.wo_b, ch.fql.?, dr.pm_, dr.pl_, dr.po_, lay.sink, rope.cos, rope.sin, pos, sp, rd, dr.u, pa_out, c.hidden, R, out_dt);
        } else {
            if (fused_woa_parts) {
                try fitq_linear.woaFromAttnParts(e.fql.?, e.s, lay.wo_a[0..lay.groups], ch.fql.?, dr.pm_, dr.pl_, dr.po_, lay.sink, rope.cos, rope.sin, pos, sp, rd, dr.u, uw, R);
            } else if (fused_woa_inv_rope) {
                try fitq_linear.woaInvRope(e.fql.?, e.s, lay.wo_a[0..lay.groups], ch.fql.?, dr.o, hl * hd, rope.cos, rope.sin, pos, rd, dr.u, uw, R);
            } else if (lay.wo_a[0].fitq != null) {
                const fql = e.fql orelse return error.NoFitqLinearKernels;
                const fsc = ch.fql orelse return error.NoFitqLinearScratch;
                try fitq_linear.woa(fql, e.s, lay.wo_a[0..lay.groups], fsc, dr.o, hl * hd, dr.u, uw, R);
            } else if (lay.wo_a[0].dense != 0) {
                var col: usize = 0;
                for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
                    if (R <= 20) {
                        try dense.gemvBf16(e.dk orelse return error.NoDenseKernels, e.s, wo, dr.o + gi * gw * 2, hl * hd, dr.u + col * 2, uw, R);
                    } else {
                        try dense.gemmOut(e.dk, e.s, e.blas, wo, dr.o + gi * gw * 2, hl * hd, dr.u + col * 2, uw, R, false, true);
                    }
                    col += wo.n;
                }
            } else return notPorted(@src());
            if (lay.wo_b.fitq != null) {
                const fql = e.fql orelse return error.NoFitqLinearKernels;
                const fsc = ch.fql orelse return error.NoFitqLinearScratch;
                try fitq_linear.linearOut(fql, e.s, lay.wo_b, fsc, dr.u, uw, pa_out, c.hidden, R, out_dt, false);
            } else if (lay.wo_b.dense != 0) {
                if (R <= 20) {
                    try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, lay.wo_b, dr.u, uw, pa_out, c.hidden, R, false);
                } else {
                    try dense.gemm(e.dk, e.s, e.blas, lay.wo_b, dr.u, uw, pa_out, c.hidden, R, false);
                }
            } else return notPorted(@src());
        }
        return out_f16;
    }

    /// Model.moe(lay, x, topk) of a pass's rows: the gate's chunk sums (rowmm_gate; past decode_rows rows aux.gate or
    /// fp32 matmul), the routing at the stages' top-k with the shared expert in every row's last slot, and Q4 MoE.
    /// Returns true if the output was written as FP16 into `dr.gm` send slice (Phase 3A).
    fn moe(dr: *Drafter, e: *const Engine, ch: *const Chunk, j: usize, R: usize, want_f16: bool) !bool {
        const c = e.c;
        const lay = dr.ds.blocks[j];
        const ne: usize = c.draft_experts;
        var kc: usize = 0;
        if (R <= tri.decode_rows) {
            kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);
        } else {
            kc = try tri_norm.rowmmGateHip(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);
            if (kc == 0 and !try tri_norm.gateLogits(e.t, dr.x, lay.gate_w, dr.gl, R, c.hidden, ne)) {
                // x.float() @ gate_w.float().t() through cuBLAS, then the plain routing
                try e.ops.toF32(e.s, dr.x, dr.xf, R * c.hidden);
                try e.blas.xwT(dr.xf, dr.gate_f[j], dr.gl, R, c.hidden, ne);
            }
        }
        const shared_id: usize = lay.n_experts;
        try tri_norm.route(e.t, dr.gl, kc, lay.gate_b, dr.topk, c.routed_scaling, shared_id, dr.pick, dr.mw, R, ne, dr.slots_moe);
        // (on HIP the MoE gather's own block: an in-place gather, Engine.sendOf)
        const pm_f32 = e.sendOf(dr.pm, dr.gm, R * c.hidden * 4);
        const fk = e.fk orelse return error.NoFitqKernels;
        const ffn_pre_rot = dr.ffn_rot_ready;
        dr.ffn_rot_ready = false;
        if (lay.fitq_experts) |fex| {
            const fuse_fq2_shared = R < fitq_experts.prefill_min_rows and lay.shared != null and ch.fql != null and
                (fk.rot_in_route != null or ffn_pre_rot) and fk.combine_add != null and
                fex.gu_sign_in_hash != 0 and
                lay.shared.?.w1.fitq != null and lay.shared.?.w1.fitq.?.sign_in_hash == fex.gu_sign_in_hash and
                fitq_linear.canFuseSharedSwiglu(e.fql, lay.shared.?.w1, lay.shared.?.w3, lay.shared.?.w2, ch.fql.?, R);
            const use_f16 = want_f16 and fuse_fq2_shared and fk.combine_add_out_f16 != null and
                (lay.wq_b.n * 2 >= c.hidden * 4);
            if (fuse_fq2_shared) {
                const sh = lay.shared.?;
                const pm = if (use_f16) e.sendOf(dr.pm, dr.gm, R * c.hidden * 2) else pm_f32;
                if (ffn_pre_rot) {
                    try fitq_experts.decodeFq2RouteOnly(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm, c.hidden, R, dr.topk, c.swiglu_limit);
                } else {
                    try fitq_experts.decodeFq2Prep(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm, c.hidden, R, dr.topk, c.swiglu_limit);
                }
                const sh_out = if (use_f16) dr.o else pm;
                try fitq_linear.sharedSwigluFusedWithIn(e.fql.?, e.s, sh.w1, sh.w3, sh.w2, ch.fql.?, .{
                    .act_i8 = dr.q4_sc.act_i8,
                    .act_scale = dr.q4_sc.act_scale,
                    .act_sum = dr.q4_sc.act_sum,
                }, sh_out, c.hidden, R, c.swiglu_limit, false);
                if (use_f16) {
                    try fitq_experts.decodeFq2RunPreppedF16(fk, e.s, fex, dr.q4_sc, dr.o, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm, c.hidden, R, dr.topk, c.swiglu_limit, true);
                } else {
                    try fitq_experts.decodeFq2RunPrepped(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm, c.hidden, R, dr.topk, c.swiglu_limit, true);
                }
                return use_f16;
            }
            if (R >= fitq_experts.prefill_min_rows) {
                try fitq_experts.prompt(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm_f32, c.hidden, R, dr.topk, c.swiglu_limit);
            } else if (ffn_pre_rot) {
                try fitq_experts.decodeFq2RouteOnly(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm_f32, c.hidden, R, dr.topk, c.swiglu_limit);
                try fitq_experts.decodeFq2RunPrepped(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm_f32, c.hidden, R, dr.topk, c.swiglu_limit, false);
            } else {
                try fitq_experts.decode(fk, e.s, fex, dr.q4_sc, dr.x, c.hidden, dr.pick, dr.mw, dr.slots_moe, pm_f32, c.hidden, R, dr.topk, c.swiglu_limit);
            }
        } else return notPorted(@src());
        if (lay.shared) |sh| try prompt.sharedExpert(e, ch, sh, dr.x, R, .{ .g = dr.sh_g, .u = dr.sh_u, .h = dr.sh_h }, pm_f32, R <= 20);
        return false;
    }
};

/// MultiDecoder._depth: the most drafts a stream verifies in a round of `live` streams (TF_DS_PARALLEL_DEPTH unset:
/// 5, 5, 3, 3), at most the engine's drafts and the rows a stream may take of a round (max_rows / live - 1).
pub fn depth(live: usize, drafts: usize, round_rows: usize) usize {
    const by = [_]usize{ 5, 5, 3, 3 };
    const k = by[@min(live, by.len) - 1];
    return @min(@min(k, drafts), (round_rows / @max(live, 1)) -| 1);
}

/// The batched pass's Markov steps for N drafting streams (BatchDraftGraph's `steps` under the served "conf" policy):
/// as deep as any round with N or more live streams may verify.
pub fn passSteps(n_streams: usize, slots: usize, drafts: usize, round_rows: usize, block: usize) usize {
    var s: usize = 0;
    var live = n_streams;
    while (live <= slots) : (live += 1) s = @max(s, depth(live, drafts, round_rows));
    return @max(1, @min(block, s));
}

/// The served ROUND_MS table (TF_DS_ROUND_MS unset): a round's forward ms by its rows, and DRAFT_MS: GB10's (Spark),
/// a reference, never an AMD measurement (scheduler_costs.zig).
pub const round_ms = scheduler_costs.spark_round_ms;
pub const draft_ms = scheduler_costs.spark_draft_ms;

/// MultiDecoder._choose_k: the k in 0 .. kmax with the most expected tokens a millisecond (1 + the prefix survivals'
/// sum, survival the sigmoid of each confidence, over the round's cost in `profile` with the other streams at their
/// table depth), in Python's float64 arithmetic (libm's exp, as Python's math.exp calls it); the first best wins.
/// Every caller names its profile: the measured one (Model.costs) or, replaying a recorded GB10 run, scheduler_costs.spark.
pub fn chooseK(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize, profile: scheduler_costs.Profile) !usize {
    if (live == 0 or live > max_streams or round_rows == 0 or round_rows > max_absorb) return error.BadDraftSelection;
    const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
    return profile.choose(conf, kmax, live, others);
}

test "chooseK on the GB10 profile is the served _choose_k it replaced" {
    // the served loop and table as they stood before scheduler_costs.zig, kept here as the reference
    const served = struct {
        const table_ms = [_]f64{ 30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2, 81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2 };
        const pass_ms: f64 = 3.5;
        extern "c" fn exp(x: f64) f64;
        fn k(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize) usize {
            const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
            var best: usize = 0;
            var best_v: f64 = -1.0;
            var surv: f64 = 1.0;
            var exp_tokens: f64 = 1.0;
            for (0..kmax + 1) |kk| {
                if (kk > 0) {
                    surv *= 1.0 / (1.0 + exp(-@as(f64, conf[kk - 1])));
                    exp_tokens += surv;
                }
                const rows = @min(table_ms.len, others + kk + 1);
                const v = exp_tokens * @as(f64, @floatFromInt(live)) / (table_ms[rows - 1] + pass_ms);
                if (v > best_v) {
                    best = kk;
                    best_v = v;
                }
            }
            return best;
        }
    };
    var x: u64 = 0x9E3779B97F4A7C15;
    var conf: [5]f32 = undefined;
    for (0..2000) |t| {
        for (&conf) |*c| {
            x = x *% 6364136223846793005 +% 1442695040888963407;
            c.* = @as(f32, @floatFromInt(@as(i32, @intCast(x >> 52)) - 2048)) / 256.0; // -8 .. 8
        }
        const live = 1 + t % 4;
        const rows: usize = if (t % 3 == 0) 48 else 16;
        const kmax = @min(depth(live, 5, rows), 5);
        try std.testing.expectEqual(served.k(&conf, kmax, live, 5, rows), try chooseK(&conf, kmax, live, 5, rows, scheduler_costs.spark));
    }
}

test "draft depths and pass steps as multi.py takes them" {
    // 16-row rounds, 5 drafts: 5 alone or beside one other stream, 3 at three or four
    try std.testing.expectEqual(@as(usize, 5), depth(1, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), depth(2, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(3, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(4, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), passSteps(1, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 5), passSteps(2, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(3, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(4, 4, 5, 16, 5));
}

test "Drafter.rowCapacity returns usize without integer narrowing" {
    const R = Drafter.rowCapacity(4, 5);
    try std.testing.expectEqual(usize, @TypeOf(R));
    try std.testing.expectEqual(@as(usize, 20), R);
    try std.testing.expectEqual(@as(usize, 960), 6 * R * 8);
    try std.testing.expectEqual(@as(usize, 2560), R * pick_pad * 8);
    try std.testing.expectEqual(@as(usize, 102400), R * tri_basic.hc_blocks * 32 * 4);
    try std.testing.expectEqual(@as(usize, 80), Drafter.rowCapacity(16, 5));
    try std.testing.expectEqual(@as(usize, 5), Drafter.rowCapacity(0, 5));
}

test "Drafter.absorbKeep returns usize without u8 narrowing on keep * 8" {
    for ([_]usize{ 1, 16, 27, 31, 32, 38, 39, 42, 64, 96, 128, 256 }) |n| {
        const keep = Drafter.absorbKeep(n, 144);
        try std.testing.expectEqual(usize, @TypeOf(keep));
        const expected: usize = if (n < 128) n else 128;
        try std.testing.expectEqual(expected, keep);
        try std.testing.expectEqual(expected * 8, keep * 8);
    }
}
