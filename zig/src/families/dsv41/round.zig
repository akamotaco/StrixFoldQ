//! A decode round on one TP rank: the served build's RoundDecoder (rounds.py) for the rows of one or more streams' windows,
//! with the served switches (hc fused with the Sinkhorn half deferred and the posted mixes' dots on it; glue, rot_q,
//! rot_attn, rot_wob, idx, comp, rowmm on; hc_rot and SHARED_OVERLAP off): the rows' streams from their token ids
//! (embed_init), then a stretch at a time (cut before each Engram layer) every layer's attention mixes with the last
//! sublayer's post fused in, its DSpark tap, attention (_attention2 and _kv_idx: the q norm with the window KV into the
//! ring and the rotations folded in, q's RoPE in wq_b's epilogue, the compressor and the indexer, the sparse attention
//! whose merge applies the inverse RoPE and rotates wo_a's inputs, wo_a's epilogue rotating wo_b's), its gather, the
//! FFN mixes, the MoE and its gather; a stretch's last post alone; the head on every row. The served side streams (the
//! Sinkhorn half, the L2 prefetches) run in this stream's order here, the RDMA gathers are NCCL all-gathers (the same
//! bytes), and the round's index arithmetic (rounds.py _ix: integer ops on the positions and the stream's extent) is
//! made on the host. A node of the four-node 2D split takes its column parts and their exchanges through round2d.zig's
//! hooks (Engine.two).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_aux = @import("tri_aux.zig");
const tri_index = @import("tri_index.zig");
const dense = @import("dense.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const engram = @import("engram.zig");
const exact = @import("exact.zig");
const ops_mod = @import("ops.zig");

const Engine = prompt.Engine;
const Chunk = prompt.Chunk;
const Caches = prompt.Caches;
const notPorted = prompt.notPorted;

/// kernels.ROUND_ROWS (TF_DS_ROUND_ROWS unset: TF_DS_DECODE_ROWS, 16): a round's rows at most.
pub const max_rows = 48; // the most rows any round-row setting (Engine.round_rows) gives a round
/// The served round-row bound when TF_DS_ROUND_ROWS is unset (kernels.DECODE_ROWS); the four-node lane serves 48.
pub const default_rows = 16;
/// graph.py BUCKET_MIN (TF_DS_BUCKET_MIN unset).
pub const bucket_min = 1024;
/// The window ring's rows a slot (model.py: window + RING_EXTRA).
const ring_extra = prompt.ring_extra;
/// The compressor's positional store's rows a slot (model.py RAW).
const raw_rows = prompt.raw_rows;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucketFor(n: usize, cap: usize) usize {
    var b: usize = bucket_min;
    while (b < n) b *= 2;
    return @min(b, @max(cap, bucket_min));
}

/// The points a round exchanges or ends with, in the order the served build's recorder sees them (a checker's hook).
/// (route_in: the gate's chunk sums the routing read, fp32 [R, kc, E] (kc = tri_norm.gateParts; 0: logits [R, E]);
/// route_pick / route_wts: its picks (int32) and weights (fp32), [R, slots] with the shared expert last)
pub const Point = enum { engram_proj, engram_gather, attn_in, attn_out, attn_gather, moe_in, moe_out, route_in, route_pick, route_wts, moe_gather, head_cols, head_gather, logits, taps };

/// A checker of a round's buffers between its steps (synchronized first by the checker): false stops the round.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, layer: usize, dev: u64) anyerror!bool,
    /// A layer harness's re-anchoring (tf-dsv41-layer --anchor): before layer `layer` it may write reference streams
    /// over h (bf16 [R, hc, D]) and the carried pre-mix over pre (fp32 [R, hc]); true drops the pending post, so the
    /// layer starts from the reference.
    anchor: ?*const fn (ctx: *anyopaque, layer: usize, h: u64, pre: u64) anyerror!bool = null,
    /// A layer harness's dump of a buffer no checked point holds (tf-dsv41-layer --dump): `name`, the engine's shape and
    /// dtype (an index layer's selection).
    put: ?*const fn (ctx: *anyopaque, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) anyerror!void = null,

    fn check(pb: ?Probe, what: Point, layer: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, layer, dev)) return error.RoundMismatch;
    }

    fn dump(pb: ?Probe, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) !void {
        const p = pb orelse return;
        const f = p.put orelse return;
        try f(p.ctx, name, layer, dev, shape, dtype);
    }

    fn reanchor(pb: ?Probe, layer: usize, h: u64, pre: u64) !bool {
        const p = pb orelse return false;
        const f = p.anchor orelse return false;
        return f(p.ctx, layer, h, pre);
    }
};

/// A round's rows: token ids at positions pos. One stream's (consecutive positions) in pool slot 0 with its extent [base,
/// end) of positions; or a concurrent round's (MultiDecoder: several streams' windows, each window's rows contiguous):
/// each row's pool slot and its stream's extent, and each window's first row with its stream's ids through the window.
pub const Rows = struct {
    ids: []const i64,
    pos: []const i64,
    base: i64 = 0,
    end: i64 = 0,
    slots: ?[]const i64 = null,
    bases: ?[]const i64 = null,
    ends: ?[]const i64 = null,
    windows: ?[]const Window = null,

    fn slotOf(r: Rows, i: usize) i64 {
        return if (r.slots) |v| v[i] else 0;
    }
    fn baseOf(r: Rows, i: usize) i64 {
        return if (r.bases) |v| v[i] else r.base;
    }
    fn endOf(r: Rows, i: usize) i64 {
        return if (r.ends) |v| v[i] else r.end;
    }
};

/// A window of a concurrent round: its first row, its rows, its stream's ids through the window (Engram's n-grams).
pub const Window = struct { row: usize, n: usize, seq: []const i32 };

/// The index tensors rounds.py's _ix makes from a round's inputs, by row (int64 [R] each, gi [R, 2]).
const Glue = enum(u8) { wslot, wbase, cbase1, ctarget1, gpos1, vis1, cbase2, ctarget2, gpos2, vis2, rslot, gi };
const glue_n = @as(usize, @backingInt(Glue.gi)) + 2; // gi (the last) takes two

/// R rounded up to even: a row of R int64 at that stride starts 16-byte aligned.
fn evenRows(r: usize) usize {
    return (r + 1) & ~@as(usize, 1);
}

/// How the round's final head gathers logits across TP ranks (Phase 9B D1.3/D3.2):
/// - full: full vocab gather -> rd.logits [R, world * hn] (grammar, round_sha, trace_rounds>=2, Probe, layer_main)
/// - argmax: local per-rank argmax (16 B/row) gathered into rd.head_meta (zero copyRows, zero 2nd sync)
/// - topk64: local per-rank exact Top-64 (512 B/row) gathered into rd.head_meta (bit-exact for top_k<=56)
pub const HeadMode = enum(u8) {
    full = 0,
    argmax = 1,
    topk64 = 2,
};

/// A round's buffers for up to max_rows rows (Python allocates them a round; their contents never carry over).
pub const Round = struct {
    r: usize = 0,
    bucket: usize = 0,
    head_mode: HeadMode = .full,
    glue: u64, // int64 [glue_n, max_rows]
    // RoundDecoder.inputs: one int64 buffer of five rows (ids, positions, slots, the extent's base and end). The
    // served [5, R] puts the positions R * 8 bytes in, 16-byte aligned at even R only. Here each row is R rounded up
    // to even, so they always are: the HIP Triton kit holds the aligned variants of the kernels that read them (a
    // pointer's alignment is a specialization, not the math)
    inputs: u64,
    ids: u64 = 0,
    pos: u64 = 0,
    zero: u64, // int64 [1] = 0: m._zero, sparse_attn's WLO in ring mode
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
    qa: u64, // bf16 [R, q_lora]
    ykv: u64, // bf16 [R, head_dim]
    ckv: u64, // the compressor's kv projection: bf16 (ratio 1) or fp32 [R, head_dim]
    cgate: u64, // fp32 [R, head_dim]
    qr: u64, // bf16 [R, q_lora]
    kout: u64, // bf16 [R, head_dim]: kv_norm_rope's KV rows
    q: u64, // bf16 [R, heads, head_dim]
    iq: u64, // bf16 [R, index_heads, index_head_dim]
    iq4: u64, // its fp4_qd bytes
    iw: u64, // bf16 [R, index_heads]
    keys: u64, // int64 [R, nb]
    score: u64, // fp32 [R, nb] (aliases keys when nb_max > topk_fused_max & aux.topk_pruned_f32 is bound)
    score_small: u64, // fp32 [R, <= topk_fused_max] disjoint from keys[0..R*topk_fused_max*8) for small buckets
    cand: u64, // u8 [R, nb / candidate_block]
    has_cand: bool = false,
    // past candidate_blocks blocks (TF_DS_CAND_ONLY, served on): the candidate source's block maxima, their top blocks
    // and the pool as block ids (int32 [R, candidate_blocks], -1 none) the later layers score alone
    bmax: u64, // fp32 [R, nb / candidate_block]
    pidx: u64, // int64 [R, candidate_blocks]
    cblk: u64, // int32 [R, candidate_blocks]
    has_cblk: bool = false,
    cidx: u64, // int64 [R, index_topk]
    kk: usize = 0,
    ktop: u64, // int64 [R, index_topk]: torch's top-k values
    tmax: u64, // int64 [R, nb / 64]: each 64-key tile's largest key (past TOPK_FUSED_MAX keys)
    pbufs: tri_index.PrunedBufs, // topk_select_pruned's tpos [R, k], cand [R, k * 64] and every [R]
    kvg: u64, // fp32 [R, 2, head_dim]: the group's positional-store rows
    sg: u64,
    lat2: u64, // bf16 [R, head_dim]: the pair's weighted sum
    lat: u64, // bf16 [R, head_dim]: the compressed latent
    ikp: u64, // bf16 [R, index_head_dim]: idx_wk's projection
    ik: u64, // bf16 [R, index_head_dim]: the index key
    o: u64, // bf16 [R, heads, head_dim]
    pm_: u64, // fp32 [R, heads, 8]: the split keys' partials
    pl_: u64,
    po_: u64, // fp32 [R, heads, 8, head_dim]
    u: u64, // bf16 [R, groups * o_lora]
    pa: u64, // fp32 [R, D]
    ga: u64, // fp32 [world, R, D]
    // MoE
    gl: u64, // fp32 [R, D / 256, experts]: the gate's chunk sums
    pick: u64, // int32 [R, slots]
    mw: u64, // fp32 [R, slots]
    // shared expert scratch: gate / up (fp32 [R, I]) and their activation (bf16 [R, I])
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    pm: u64, // fp32 [R, D]
    gm: u64, // fp32 [world, R, D]
    // Engram
    e_in: u64, // bf16 [R, cols * engram_head_dim]: the rows read for this rank's hash columns
    ek: u64, // fp32 [R, engram_wkv.n]
    ekg: u64, // fp32 [world, R, engram_wkv.n]
    ekv: u64, // bf16 [R, engram_wkv.n]
    // the head and the taps
    xc: u64, // bf16 [R, D]
    hl: u64, // fp32 [R, columns]
    hg: u64, // fp32 [world, R, columns]
    logits: u64, // fp32 [R, world * columns]: the rows' logits, the ranks' columns in rank order
    head_meta_send: u64 = 0, // [R, 128] u32 (512 B/row) on non-HIP; 0 on HIP (in-place in head_meta)
    head_meta: u64 = 0, // [world, R, 128] u32 (16 KiB at R=16, world=2): gathered local argmax or Top-64
    taps: u64, // bf16 [R, taps * D]
    // OPT-F7: pre-rotated dual plain8 wq_a+wkv state fused into decode aux.hc_finish_dec_rot_q2 (intra-layer only).
    attn_rot_ready: bool = false,
    attn_rot_sc2: fitq_linear.Scratch = undefined,
    // Phase 2B: pre-rotated MoE+shared A8 state fused into FFN aux.hc_finish_dec_rot_q1 (intra-layer only).
    ffn_rot_ready: bool = false,
    sink: tri_hc.Sink,
    // the mixes' side work (their dots and the Sinkhorn: useSide) on a stream of its own, joined at the next mix
    side: ?gpu.Stream = null,
    join: ?gpu.Event = null,
    side_out: bool = false,
    // the paced L2 prefetch (usePrefetch): the next kernels' weights touched into L2 on a stream of its own
    pf: ?gpu.Stream = null,
    pf_fork: ?gpu.Event = null,
    pf_join: ?gpu.Event = null,
    pf_out: bool = false,
    timer: ?*PhaseTimer = null, // eager rounds' GPU time by phase (a profile)
    // a profile's GPU clocks a round (Model.useClock): at the forward's start, then before and after each stretch
    // a profile's kernel launches by the phase they end in (eager rounds: in a graph only its capture launches)
    launches: [32]u64 = @splat(0),
    launch_mark: u64 = 0,
    clk_layers: bool = false, // a clock at each layer's end alone (tag 64 + the layer), TF_DS_CLOCK_MARKS=2
    clk_marks: bool = false,
    clk_ratio: ?u8 = null, // phase clocks only in the layers of this compress ratio (TF_DS_CLOCK_MARKS=3: ratio 2)
    cur_ratio: u8 = 0, // the layer a stretch is on (its compress ratio) // clocks at every phase mark too (Model.useClock(true)), not only around the stretches
    clk: u64 = 0, // [1 + 2 * max_clocks] u64: the count, then each clock and its phase (PhaseTimer.Phase or clock_*)

    /// Where the round writes its attention partial and the MoE's [r, D] (fp32 or Phase 3A fp16): pa / pm, or on HIP
    /// their gathers' own blocks (Engine.sendOf: in-place gathers); the gathers send from the same place.
    fn attnOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pa, rd.ga, rd.r * e.c.hidden * 4);
    }
    fn attnOutF16(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pa, rd.ga, rd.r * e.c.hidden * 2);
    }
    fn moeOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pm, rd.gm, rd.r * e.c.hidden * 4);
    }
    fn moeOutF16(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pm, rd.gm, rd.r * e.c.hidden * 2);
    }

    pub const DirectBufs = struct { ga: u64 = 0, gm: u64 = 0, ekg: u64 = 0, head_meta: u64 = 0, eph_base: u64 = 0, eph_bytes: usize = 0 };

    pub fn init(e: *const Engine, a: *prompt.Arena, context_cap: usize) !Round {
        return initWithDirect(e, a, context_cap, .{});
    }

    pub fn initWithDirect(e: *const Engine, a: *prompt.Arena, context_cap: usize, direct: DirectBufs) !Round {
        const c = e.c;
        const w = e.w;
        const R = e.round_rows;
        if (R < default_rows or R > max_rows) return error.BadRoundRows;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const hl = e.heads();
        const l0 = w.layers[0];
        const nb_max = bucketFor(context_cap, context_cap); // (a stream reaches context_cap positions at most)
        var rd: Round = undefined;
        rd.r = 0;
        rd.head_mode = .full;
        // the profile's clocks off until Model.useClock (rd starts undefined: a field default does not apply)
        rd.launches = @splat(0);
        rd.launch_mark = 0;
        rd.clk_layers = false;
        rd.clk_marks = false;
        rd.clk_ratio = null;
        rd.cur_ratio = 0;
        rd.clk = 0;
        rd.bucket = 0;
        rd.has_cand = false;
        rd.kk = 0;
        rd.attn_rot_ready = false;
        var eph: prompt.Arena.EphAlloc = .{ .base = direct.eph_base, .cap = direct.eph_bytes, .fallback = a };
        rd.glue = try eph.take(glue_n * max_rows * 8); // glue rows at max_rows apart
        rd.inputs = try eph.take(5 * evenRows(R) * 8);
        rd.ids = rd.inputs;
        rd.pos = rd.inputs;
        rd.zero = try a.take(8);
        try prompt.fill(e, rd.zero, 0, 8);
        rd.h = try eph.take(R * hc * d * 2);
        rd.h_alt = try eph.take(R * hc * d * 2);
        rd.x = try eph.take(R * d * 2);
        rd.part = try eph.take(R * tri_basic.hc_blocks * 32 * 4);
        rd.pre = try eph.take(R * hc * 4);
        rd.pre_a = try eph.take(R * hc * 4);
        rd.pre_f = try eph.take(R * hc * 4);
        rd.post = try eph.take(R * hc * 4);
        rd.comb = try eph.take(R * hc * hc * 4);
        rd.qa = try eph.take(R * c.q_lora * 2);
        rd.ykv = try eph.take(R * hd * 2);
        rd.ckv = try eph.take(R * hd * 4);
        rd.cgate = try eph.take(R * hd * 4);
        rd.qr = try eph.take(R * c.q_lora * 2);
        rd.kout = try eph.take(R * hd * 2);
        rd.q = try eph.take(R * hl * hd * 2);
        rd.iq = try eph.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iq4 = try eph.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iw = try eph.take(R * c.index_heads * 2);
        rd.keys = try eph.take(R * nb_max * 8);
        const max_unpruned = @max(tri_index.topk_fused_max, c.index_topk * tri_index.tile);
        const can_alias_score = nb_max >= max_unpruned + (max_unpruned + 1) / 2 and
            tri_index.canDecPruneF32(e.t, .{ .fp4 = .{ .codes = 0, .scales = 0 } }, nb_max, @min(c.index_topk, nb_max), c.index_heads, c.index_head_dim);
        if (can_alias_score) {
            rd.score = rd.keys;
            rd.score_small = rd.keys + R * max_unpruned * 8;
        } else {
            rd.score = try eph.take(R * nb_max * 4);
            rd.score_small = rd.score;
        }
        rd.cand = try eph.take(R * (nb_max / c.candidate_block + 1));
        rd.bmax = try eph.take(R * (nb_max / c.candidate_block + 1) * 4);
        rd.pidx = try eph.take(R * c.candidate_blocks * 8);
        rd.cblk = try eph.take(R * c.candidate_blocks * 4);
        rd.has_cblk = false;
        rd.cidx = try eph.take(R * c.index_topk * 8);
        rd.ktop = try eph.take(R * c.index_topk * 8);
        rd.tmax = try eph.take(R * (nb_max / tri_index.tile + 1) * 8);
        const fused_pruned = e.t.aux != null and e.t.aux.?.topk_pruned_f32 != null and c.index_topk <= tri_aux.topk_pruned_max_k;
        rd.pbufs = .{
            .tpos = if (fused_pruned) 0 else try eph.take(R * c.index_topk * 8),
            .cand = if (fused_pruned) 0 else try eph.take(R * c.index_topk * tri_index.tile * 8),
            .every = try a.take(R * 8),
        };
        {
            // topk_select_pruned's `every`: a visible count past every tile position (torch.full, each call)
            var ev: [max_rows]i64 = @splat(tri_index.every_vis);
            try prompt.upload(e, rd.pbufs.every, &ev, R * 8);
        }
        rd.kvg = try eph.take(R * 2 * hd * 4);
        rd.sg = try eph.take(R * 2 * hd * 4);
        rd.lat2 = try eph.take(R * hd * 2);
        rd.lat = try eph.take(R * hd * 2);
        rd.ikp = try eph.take(R * c.index_head_dim * 2);
        rd.ik = try eph.take(R * c.index_head_dim * 2);
        rd.o = try eph.take(R * hl * hd * 2);
        rd.pm_ = try eph.take(R * hl * tri_attn.attn_splits * 4);
        rd.pl_ = try eph.take(R * hl * tri_attn.attn_splits * 4);
        rd.po_ = try eph.take(R * hl * tri_attn.attn_splits * hd * 4);
        rd.u = try eph.take(R * l0.groups * l0.wo_a[0].n * 2);
        rd.pa = 0;
        rd.ga = if (direct.ga != 0) direct.ga else try eph.take(e.world * R * d * 4);
        rd.gl = try eph.take(R * (d / 256) * c.experts * 4);
        rd.pick = try eph.take(R * e.slots() * 4);
        rd.mw = try eph.take(R * e.slots() * 4);
        rd.pm = 0;
        rd.gm = if (direct.gm != 0) direct.gm else try eph.take(e.world * R * d * 4);
        rd.sh_g = 0;
        rd.sh_u = 0;
        rd.sh_h = 0;
        for (w.layers) |lay| {
            const sh = lay.shared orelse continue;
            rd.sh_g = try eph.take(R * sh.w1.n * 4);
            rd.sh_u = try eph.take(R * sh.w3.n * 4);
            rd.sh_h = try eph.take(R * sh.w1.n * 2);
            break;
        }
        rd.e_in = 0;
        rd.ek = 0;
        rd.ekg = 0;
        rd.ekv = 0;
        for (w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            rd.e_in = try eph.take(R * ew.k * 2);
            const en = ew.n;
            rd.ek = 0;
            rd.ekg = if (direct.ekg != 0) direct.ekg else try eph.take(e.world * R * en * 4);
            rd.ekv = try eph.take(R * en * 2);
            break;
        }
        rd.xc = try eph.take(R * d * 2);
        const hh = w.head.n;
        rd.hl = 0;
        rd.hg = try eph.take(e.world * R * hh * 4);
        rd.logits = try eph.take(R * e.world * hh * 4);
        rd.head_meta_send = 0;
        rd.head_meta = if (direct.head_meta != 0) direct.head_meta else try eph.take(e.world * R * 512);
        rd.taps = try a.take(R * @max(c.dspark_taps.slice().len, 1) * d * 2);
        var ev = try gpu.Event.init(e.d, false);
        errdefer ev.deinit();
        // the Sinkhorn half's side stream is this stream (useSide gives it one of its own): its launches keep their
        // order and plain (no-PDL) launches
        rd.sink = .{ .s = e.s, .fork = ev };
        rd.side = null;
        rd.join = null;
        rd.side_out = false;
        rd.pf = null;
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf_out = false;
        rd.timer = null;
        return rd;
    }

    /// The mixes' side work (the dots of the stored streams and the Sinkhorn) on a stream of its own, as the served
    /// build runs it: forked behind each mix's finish, joined before the next mix reads what it wrote. Its kernels and
    /// their inputs are the same, so the bytes are.
    pub fn useSide(rd: *Round, e: *const Engine) !void {
        if (tri_hc.inline_mix) return error.HcInlineHasNoSide; // (TF_DS_HC_INLINE: no side work is left)
        if (rd.side != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.join = try gpu.Event.init(e.d, false);
        rd.side = s;
        rd.sink.s = s;
    }

    pub fn dropSide(rd: *Round, e: *const Engine) void {
        if (rd.join) |*j| j.deinit();
        if (rd.side) |*s| s.deinit();
        rd.join = null;
        rd.side = null;
        rd.sink.s = e.s;
    }

    /// The paced L2 prefetch, as the served build's trace shows it: three launches a layer on a stream of its own, each
    /// touching the next kernels' weights into L2 while the current ones run (after the q/kv linears: wo_a and wo_b;
    /// after wo_b: the router; after the experts: the next layer's input linears). It writes nothing.
    pub fn usePrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.pf_fork = try gpu.Event.init(e.d, false);
        rd.pf_join = try gpu.Event.init(e.d, false);
        rd.pf = s;
    }

    pub fn dropPrefetch(rd: *Round) void {
        if (rd.pf_fork) |*x| x.deinit();
        if (rd.pf_join) |*x| x.deinit();
        if (rd.pf) |*s| s.deinit();
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf = null;
    }

    pub fn deinit(rd: *Round, e: *const Engine) void {
        rd.dropSide(e);
        rd.dropPrefetch();
        rd.sink.fork.deinit();
    }

    /// These ranges touched into L2 behind the work queued so far, on the prefetch stream.
    /// One paced L2 prefetch launch on its stream: `ranges` in order, the last one cut where the launch reaches `budget`
    /// bytes (the served launches move at most 16 MiB, 8 MiB behind wo_b).
    fn prefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64) !void {
        const s = rd.pf orelse return;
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
        try rd.pf_fork.?.record(e.s);
        try s.wait(rd.pf_fork.?);
        try e.ops.l2Prefetch(s, a);
        try rd.pf_join.?.record(s);
        rd.pf_out = true;
    }

    /// The main stream waits for the prefetches forked so far (a stretch ends joined: its graph's every stream).
    fn joinPrefetch(rd: *Round, e: *const Engine) !void {
        if (!rd.pf_out) return;
        try e.s.wait(rd.pf_join.?);
        rd.pf_out = false;
    }

    pub const max_clocks = 1024;
    pub const clock_start = 250; // the forward's start
    pub const clock_wait = 251; // before a stretch: the GPU waiting on the host since the last clock
    pub const clock_tail = 252; // after a stretch: its work past its last phase

    /// A clock kernel on the main stream (captured into a graph like any kernel, its slot fixed by the round's order).
    fn clock(rd: *Round, e: *const Engine, ph: u8) !void {
        if (rd.clk == 0) return;
        try e.ops.gpuClock(e.s, rd.clk, ph, ph == clock_start, max_clocks);
    }

    fn mark(rd: *Round, e: *const Engine, p: PhaseTimer.Phase) !void {
        if (rd.clk != 0 and rd.clk_marks and (rd.clk_ratio == null or rd.clk_ratio.? == rd.cur_ratio)) {
            const now = gpu.launch.count;
            rd.launches[@intFromEnum(p)] += now -% rd.launch_mark;
            rd.launch_mark = now;
            try rd.clock(e, @intFromEnum(p));
        }
        if (rd.timer) |t| try t.mark(e.s, p);
    }

    /// The main stream waits for the side work forked so far.
    fn joinSide(rd: *Round, e: *const Engine) !void {
        if (!rd.side_out) return;
        try e.s.wait(rd.join.?);
        rd.side_out = false;
    }

    fn g(rd: *const Round, k: Glue) u64 {
        return rd.glue + @as(u64, @backingInt(k)) * max_rows * 8;
    }
};

/// rounds.py _ix's tensors for these rows (each row's slot and extent), made on the host and uploaded in one copy.
fn setGlue(e: *const Engine, rd: *Round, rows: Rows) !void {
    const R = rows.ids.len;
    var hg: [glue_n * max_rows]i64 = @splat(0);
    const rs: i64 = @intCast(e.c.window + ring_extra);
    const raw: i64 = raw_rows;
    for (0..R) |i| {
        const p = rows.pos[i];
        const at = struct {
            fn f(buf: []i64, k: Glue, r: usize) *i64 {
                return &buf[@as(usize, @backingInt(k)) * max_rows + r];
            }
        }.f;
        const slot = rows.slotOf(i);
        const base = rows.baseOf(i);
        // wbase = slot * RS, wslot = wbase + pos % RS
        at(&hg, .wbase, i).* = slot * rs;
        at(&hg, .wslot, i).* = slot * rs + @mod(p, rs);
        // ratio 1: cbase = base, ctarget = cbase + pos, gpos = pos, vis = pos + 1
        at(&hg, .cbase1, i).* = base;
        at(&hg, .ctarget1, i).* = base + p;
        at(&hg, .gpos1, i).* = p;
        at(&hg, .vis1, i).* = p + 1;
        // ratio 2: groups = pos // 2, target = groups if the group is complete else the extent's last row (scratch)
        const cb2 = @divFloor(base, 2);
        const groups = @divFloor(p, 2);
        const scratch = @divFloor(rows.endOf(i), 2) - 1 - cb2;
        at(&hg, .cbase2, i).* = cb2;
        at(&hg, .ctarget2, i).* = cb2 + (if (@mod(p + 1, 2) == 0) groups else scratch);
        at(&hg, .gpos2, i).* = groups * 2;
        at(&hg, .vis2, i).* = @divFloor(p + 1, 2);
        // rslot = slot * RAW + pos % RAW; gi = rbase + (groups * 2 + [0, 1]) % RAW, rbase = slot * RAW
        at(&hg, .rslot, i).* = slot * raw + @mod(p, raw);
        const gi0 = @as(usize, @backingInt(Glue.gi)) * max_rows;
        hg[gi0 + 2 * i] = slot * raw + @mod(groups * 2, raw);
        hg[gi0 + 2 * i + 1] = slot * raw + @mod(groups * 2 + 1, raw);
    }
    try prompt.upload(e, rd.glue, &hg, hg.len * 8);
    // RoundDecoder.set: [ids, pos, slots, base, end] in one copy, each row evenRows(R) long (16-byte aligned)
    const rp = evenRows(R);
    var in: [5 * evenRows(max_rows)]i64 = @splat(0);
    for (0..R) |i| {
        in[i] = rows.ids[i];
        in[rp + i] = rows.pos[i];
        in[2 * rp + i] = rows.slotOf(i);
        in[3 * rp + i] = rows.baseOf(i);
        in[4 * rp + i] = rows.endOf(i);
    }
    try prompt.upload(e, rd.inputs, &in, 5 * rp * 8);
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + rp * 8;
}

/// The layer's RoPE table rows (model.py _cs: the compressed table for a compressed layer).
fn ropeOf(e: *const Engine, lay: weights.Layer) prompt.Rope {
    return if (lay.ratio != 0) e.compressed else e.plain;
}

const PendingGather = struct { ptr: u64, f16: bool };

fn canDecodeF16Gather(e: *const Engine, R: usize, probe: ?Probe) bool {
    if (e.decode_fp16_gather != .all or probe != null or e.world > 2) return false;
    const ax = e.t.aux orelse return false;
    return ax.hc_mix_dec != null and ax.hc_post != null and
        e.c.hidden == tri_aux.hc_d and R <= tri_aux.hc_dec_max_rows;
}

/// _attention2 with _kv_idx (kv_done: q_kv_norm wrote the window KV), the served switches, xh none (hc_rot off): the
/// layer's attention partial pa [R, D] (fp32, or fp16 when `want_f16` succeeds) from its mixed rows x.
fn attention(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, sh: *prompt.Shared, li: usize, want_f16: bool) !bool {
    const lay = e.w.layers[li];
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const hl = e.heads();
    const ratio: usize = lay.ratio;
    const rope = ropeOf(e, lay);
    const ring = rings[li];
    const ring_rows = c.window + ring_extra;
    const pos = rd.pos;
    // attn_in: wq_a, wkv and (a kv source of a compressed layer) the compressor's, one group
    const has_comp = ratio != 0 and lay.comp_wkv != null;
    const ck_dt: prompt.DType = if (ratio == 1) .bf16 else .f32;
    if (rd.attn_rot_ready) {
        rd.attn_rot_ready = false;
        try fitq_linear.pairSmallBf16PreRotated(e.fql.?, e.s, lay.wq_a, lay.wkv, ch.fql.?, rd.attn_rot_sc2, rd.qa, lay.wq_a.n, rd.ykv, hd, R);
        if (has_comp) {
            var ls: [2]weights.Linear = undefined;
            var outs: [2]u64 = undefined;
            var lds: [2]usize = undefined;
            var dts: [2]prompt.DType = undefined;
            var n: usize = 0;
            ls[n] = lay.comp_wkv.?;
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if (lay.comp_wgate) |cg| {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = .f32;
                n += 1;
            }
            const xs = [_]u64{ rd.x, rd.x };
            const ldxs = [_]usize{ c.hidden, c.hidden };
            try prompt.grouped(e, ch, R, ls[0..n], xs[0..n], ldxs[0..n], outs[0..n], lds[0..n], dts[0..n]);
        }
    } else {
        var ls: [4]weights.Linear = undefined;
        var outs: [4]u64 = undefined;
        var lds: [4]usize = undefined;
        var dts: [4]prompt.DType = undefined;
        var n: usize = 0;
        ls[n] = lay.wq_a;
        outs[n] = rd.qa;
        lds[n] = lay.wq_a.n;
        dts[n] = .bf16;
        n += 1;
        ls[n] = lay.wkv;
        outs[n] = rd.ykv;
        lds[n] = hd;
        dts[n] = .bf16;
        n += 1;
        if (has_comp) {
            ls[n] = lay.comp_wkv.?;
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if (lay.comp_wgate) |cg| {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = .f32;
                n += 1;
            }
        }
        const xs = [_]u64{ rd.x, rd.x, rd.x, rd.x };
        const ldxs = [_]usize{ c.hidden, c.hidden, c.hidden, c.hidden };
        try prompt.grouped(e, ch, R, ls[0..n], xs[0..n], ldxs[0..n], outs[0..n], lds[0..n], dts[0..n]);
    }
    try rd.mark(e, .a_in);
    // the indexer's top-k takes every entry it scans (short contexts): its selection needs no scores
    const has_idx = ratio != 0 and lay.idx_wq_b != null;
    const nb: usize = if (ratio != 0) rd.bucket / ratio else 0;
    const idx_all = has_idx and li != c.candidate_source and nb <= c.index_topk;
    const need_iq = has_idx and !idx_all;
    // q_proj with kv: rmsnorm + kv_norm_rope + FITQ/dense linear + ropeHeads.
    const fused_qnorm = fitq_linear.canFuseRmsnormRot256(e.fql, lay.wq_b, lay.wq_a.n);
    if (fused_qnorm) {
        const fql = e.fql.?;
        const fsc = ch.fql orelse return error.NoFitqLinearScratch;
        try fitq_linear.rmsnormRot256(fql, e.s, lay.wq_b, fsc, rd.qa, lay.wq_a.n, lay.q_norm, rd.qr, lay.wq_a.n, c.eps, R);
    } else {
        try tri_basic.rmsnorm(t, rd.qa, lay.wq_a.n, lay.q_norm, rd.qr, lay.wq_a.n, c.eps, R, lay.wq_a.n);
    }
    try tri_norm.kvNormRope(t, rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring, ring_rows, rd.g(.wslot), c.eps, true, rd_dim, rd.kout, R, hd);
    const fused_q_rope = fused_qnorm and fitq_linear.canFuseDecRope(e.fql, lay.wq_b, R, hd, rd_dim);
    if (fused_q_rope) {
        try fitq_linear.linearPreRotatedRope(e.fql.?, e.s, lay.wq_b, ch.fql.?, rd.q, lay.wq_b.n, rope.cos, rope.sin, pos, rd_dim, R);
    } else if (fused_qnorm) {
        try fitq_linear.linearPreRotated(e.fql.?, e.s, lay.wq_b, ch.fql.?, rd.q, lay.wq_b.n, R, true, false);
    } else if (lay.wq_b.fitq != null) {
        const fql = e.fql orelse return error.NoFitqLinearKernels;
        const fsc = ch.fql orelse return error.NoFitqLinearScratch;
        try fitq_linear.linear(fql, e.s, lay.wq_b, fsc, rd.qr, lay.wq_a.n, rd.q, lay.wq_b.n, R, true, false);
    } else if (lay.wq_b.dense != 0) {
        const dk = e.dk orelse return error.NoDenseKernels;
        try dense.gemvBf16(dk, e.s, lay.wq_b, rd.qr, lay.wq_a.n, rd.q, lay.wq_b.n, R);
    } else return error.UnsupportedProjection;
    if (!fused_q_rope) {
        try tri_norm.ropeHeads(t, rd.q, rope.cos, rope.sin, pos, rd_dim, false, R, hl, hd);
    }
    if (need_iq) {
        const iqb = lay.idx_wq_b.?;
        if (iqb.fitq != null) {
            const fql = e.fql orelse return error.NoFitqLinearKernels;
            const fsc = ch.fql orelse return error.NoFitqLinearScratch;
            try fitq_linear.linear(fql, e.s, iqb, fsc, rd.qr, lay.wq_a.n, rd.iq, iqb.n, R, true, false);
        } else if (iqb.dense != 0) {
            const dk = e.dk orelse return error.NoDenseKernels;
            try dense.gemvBf16(dk, e.s, iqb, rd.qr, lay.wq_a.n, rd.iq, iqb.n, R);
        } else return error.UnsupportedProjection;
    }
    // the prefetch: this layer's wo_a and wo_b behind q's linears
    {
        var r: [5][2]u64 = @splat(.{ 0, 0 });
        for (lay.wo_a[0..lay.groups], 0..) |wo, j| r[j] = linearBytes(wo);
        r[4] = linearBytes(lay.wo_b);
        try rd.prefetch(e, &r, prefetchBudget());
    }
    try rd.mark(e, .a_q);
    // _kv_idx: the compressor's caches (a kv source) and the indexer's selection
    var comp: tri_attn.Comp = .none;
    var cbase: ?u64 = null;
    if (ratio != 0) {
        const cb_k: Glue = if (ratio == 1) .cbase1 else .cbase2;
        cbase = rd.g(cb_k);
        if (lay.comp_wkv != null) {
            if (ratio == 1) {
                try tri_basic.rmsnorm(t, rd.ckv, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
            } else if (ratio == 2) {
                // rk[rslot] = kv, rs[rslot] = score; the group's two rows back (rk[gi], rs[gi]); the pair's softmax-
                // weighted sum to bf16 (torch's ops: exact.compress2's bytes), then the RMSNorm (Triton's)
                try e.ops.scatterRows(e.s, rd.ckv, hd * 4, rd.g(.rslot), cs.raw_kv[li], hd * 4, hd * 4, R);
                try e.ops.scatterRows(e.s, rd.cgate, hd * 4, rd.g(.rslot), cs.raw_score[li], hd * 4, hd * 4, R);
                try e.ops.gatherRows(e.s, cs.raw_kv[li], cs.slots * raw_rows, rd.g(.gi), rd.kvg, hd * 4, 2 * R, ch.invalid);
                try e.ops.gatherRows(e.s, cs.raw_score[li], cs.slots * raw_rows, rd.g(.gi), rd.sg, hd * 4, 2 * R, ch.invalid);
                try e.exact.compress2(e.s, rd.kvg, rd.sg, rd.lat2, R, hd);
                try tri_basic.rmsnorm(t, rd.lat2, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
            } else return notPorted(@src());
            sh.kv_layer = li;
            const ctarget = rd.g(if (ratio == 1) .ctarget1 else .ctarget2);
            const gpos = rd.g(if (ratio == 1) .gpos1 else .gpos2);
            if (lay.idx_wk) |iwk| {
                const id = c.index_head_dim;
                try prompt.grouped(e, ch, R, &.{iwk}, &.{rd.lat}, &.{hd}, &.{rd.ikp}, &.{id}, &.{.bf16});
                if (!try tri_attn.tryRmsnormRopeFp4Store(t, rd.ikp, id, lay.idx_k_norm, rope.cos, rope.sin, gpos, cs.idx_codes[li], cs.idx_scales[li], ctarget, c.eps, R, id, rd_dim, 32, false, false)) {
                    try tri_basic.rmsnorm(t, rd.ikp, id, lay.idx_k_norm, rd.ik, id, c.eps, R, id);
                    try tri_norm.ropeHeads(t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, id);
                    try tri_attn.fp4Store(t, rd.ik, id, cs.idx_codes[li], cs.idx_scales[li], ctarget, R, id, 32, false);
                }
            }
            // the latent rotated and stored (fused kernel reads rd.lat non-destructively)
            if (!try tri_attn.tryRmsnormRopeFp4Store(t, rd.lat, hd, null, rope.cos, rope.sin, gpos, cs.comp_codes[li], cs.comp_scales[li], ctarget, c.eps, R, hd, rd_dim, 16, true, false)) {
                try tri_norm.ropeHeads(t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, hd);
                try tri_attn.fp4Store(t, rd.lat, hd, cs.comp_codes[li], cs.comp_scales[li], ctarget, R, hd, 16, true);
            }
        }
        const src = sh.kv_layer orelse return error.NoKvSource;
        const vis = rd.g(if (ratio == 1) .vis1 else .vis2);
        if (idx_all) {
            // topk_indices of every scanned key is 0 .. nb - 1 whatever the scores, then the visible mask (on the
            // device: no host round trip in the round)
            if (nb > 512) return notPorted(@src());
            try e.ops.iotaVis(e.s, vis, rd.cidx, nb, R);
            rd.kk = nb;
        } else if (lay.idx_wq_b != null) {
            const ih = c.index_heads;
            const id = c.index_head_dim;
            const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
            if (!try tri_attn.tryRopeFp4QdP2(t, rd.iq, rope.cos, rope.sin, pos, rd.iq4, R, ih, id, rd_dim)) {
                try tri_norm.ropeHeads(t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id);
                try tri_attn.fp4QdP2(t, rd.iq, rd.iq4, R * ih * id);
            }
            try tri_norm.rowmmWts(t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, ih);
            const kk = @min(c.index_topk, nb);
            const pow2 = kk & (kk - 1) == 0;
            const after_src = c.candidate_source < li;
            const top: tri_index.TopK = .{ .top = rd.ktop, .ctx = @ptrCast(@constCast(e)), .run = prompt.torchTopk };
            if (pow2 and after_src and rd.has_cblk) {
                // past the pool's width: the pool's blocks scored alone (the same keys there; the -inf keys elsewhere
                // left out: the same top-k), then the selection
                const nblk = c.candidate_blocks;
                try tri_index.indexKeysCand(t, rd.iq4, k, rd.iw, vis, nb, rd.cblk, nblk, nblk, c.candidate_block, cbase, rd.keys, R, ih, id);
                try tri_index.topkSelect(t, rd.keys, nblk * c.candidate_block, kk, vis, rd.cidx, top, R, nblk * c.candidate_block);
            } else if (pow2 and li != c.candidate_source) {
                // scores -> (the pool's mask) -> top-k keys in one launch, then the selection
                if (after_src and nb > c.candidate_blocks * c.candidate_block) return error.NoCandidatePool;
                const cand: ?tri_index.Cand = if (after_src) (if (rd.has_cand) .{ .mask = rd.cand, .stride = nb / c.candidate_block } else return error.NoCandidatePool) else null;
                if (nb > tri_index.topk_fused_max) {
                    if (tri_index.canDecPruneF32(t, k, nb, kk, ih, id)) {
                        try tri_index.indexScoreTmaxF32Dec(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, rd.tmax, true, rd.score, R, ih, id);
                        try tri_index.topkSelectPrunedF32(t, rd.score, nb, rd.tmax, kk, vis, rd.cidx, R, nb);
                    } else {
                        // long buckets: each 64-key tile's maximum too; topk_select_pruned (the k best tiles, or torch's
                        // top-k of every key when there are no more tiles than k)
                        try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, rd.tmax, kk, rd.keys, R, ih, id);
                        try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                    }
                } else {
                    try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, null, kk, rd.keys, R, ih, id);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else if (pow2 and li == c.candidate_source) {
                // the candidate source: the scores, the pool from them, then their keys' top-k
                const dec_f32_tmax = nb > tri_index.topk_fused_max and tri_index.canDecPruneF32(t, k, nb, kk, ih, id);
                const sbuf = if (dec_f32_tmax) rd.score else rd.score_small;
                if (dec_f32_tmax) {
                    try tri_index.indexScoreTmaxF32Dec(t, rd.iq4, k, rd.iw, vis, nb, cbase, null, c.candidate_block, rd.tmax, false, sbuf, R, ih, id);
                } else {
                    try tri_index.indexScore(t, rd.iq4, k, rd.iw, vis, nb, sbuf, cbase, false, null, false, R, ih, id);
                }
                const cb = c.candidate_block;
                if (nb > c.candidate_blocks * cb) {
                    // _candidate_blocks: the block maxima (the newest pinned), their candidate_blocks best (ties to the
                    // lower block, ascending), those with a finite maximum as block ids, the rest -1
                    const nbk = (nb + cb - 1) / cb;
                    try e.ops.blockMax(e.s, sbuf, nb, nb, cb, vis, rd.bmax, nbk, R);
                    try e.ops.topkIndices(e.s, rd.bmax, nbk, R, nbk, c.candidate_blocks, rd.pbufs.every, rd.pidx);
                    try e.ops.poolPick(e.s, rd.bmax, nbk, nbk, rd.pidx, c.candidate_blocks, 0, 0, rd.cblk, R);
                    rd.has_cblk = true;
                } else {
                    if (nb % cb != 0) return notPorted(@src()); // _candidates' padded path (buckets are whole blocks)
                    try e.ops.candFast(e.s, sbuf, nb, nb / cb, cb, vis, rd.cand, nb / cb, R);
                    rd.has_cand = true;
                }
                if (dec_f32_tmax) {
                    try tri_index.topkSelectPrunedF32(t, sbuf, nb, rd.tmax, kk, vis, rd.cidx, R, nb);
                } else if (nb > tri_index.topk_fused_max) {
                    try tri_index.scoreKeys(t, sbuf, rd.tmax, rd.keys, R, nb);
                    try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                } else {
                    try tri_index.scoreKeys(t, sbuf, null, rd.keys, R, nb);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else return notPorted(@src()); // the scores' topk_indices path (a top-k of no power of two)
            rd.kk = kk;
        }
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
    }
    try rd.mark(e, .a_idx);
    const gk = lay.wo_a[0].k;
    const fused_woa = ch.fql != null and R <= ch.fql.?.cap and R <= tri.decode_rows and
        fitq_linear.canFuseWoaAttnParts(e.fql, lay.wo_a[0..lay.groups], R, hl, hd, rd_dim);
    try tri_attn.sparseAttn(t, .{
        .q = rd.q,
        .out = rd.o,
        .rows = R,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = ring,
        .wsrc_rows = ring_rows,
        .wlo = rd.zero,
        .ring = true,
        .comp = comp,
        .idx = if (ratio != 0) rd.cidx else 0,
        .n_idx = if (ratio != 0) rd.kk else 0,
        .pos = pos,
        .scale = prompt.scale(hd),
        .window = c.window,
        .wbase = rd.g(.wbase),
        .cbase = cbase,
        .ring_rows = ring_rows,
        .parts = .{ .pm = rd.pm_, .pl = rd.pl_, .po = rd.po_ },
        .skip_merge = fused_woa,
    });
    if (!fused_woa) try tri_norm.ropeHeads(t, rd.o, rope.cos, rope.sin, pos, rd_dim, true, R, hl, hd);
    try rd.mark(e, .a_core);
    const uw = lay.groups * lay.wo_a[0].n;
    const sp = tri_attn.decodeSplits(R, false);
    const out_f16 = want_f16 and ch.fql != null and R <= ch.fql.?.cap and fitq_linear.canDecF16(e.fql, lay.wo_b, R);
    const out_dt: fitq_linear.OutDType = if (out_f16) .f16 else .f32;
    const attn_out = if (out_f16) rd.attnOutF16(e) else rd.attnOut(e);
    const fused_woa_wob = fused_woa and ch.fql != null and
        fitq_linear.canFuseWoaWobDecOut(e.fql, lay.wo_a[0..lay.groups], lay.wo_b, ch.fql.?, R, hl, hd, rd_dim, out_dt);
    if (fused_woa_wob) {
        const fql = e.fql.?;
        const fsc = ch.fql.?;
        try fitq_linear.woaWobDecFromAttnPartsOut(fql, e.s, lay.wo_a[0..lay.groups], lay.wo_b, fsc, rd.pm_, rd.pl_, rd.po_, lay.sink, rope.cos, rope.sin, pos, sp, rd_dim, rd.u, attn_out, c.hidden, R, out_dt);
        try rd.mark(e, .a_woa);
        try rd.mark(e, .a_x);
    } else {
        if (fused_woa) {
            const fql = e.fql.?;
            const fsc = ch.fql orelse return error.NoFitqLinearScratch;
            try fitq_linear.woaFromAttnParts(fql, e.s, lay.wo_a[0..lay.groups], fsc, rd.pm_, rd.pl_, rd.po_, lay.sink, rope.cos, rope.sin, pos, sp, rd_dim, rd.u, uw, R);
        } else if (lay.wo_a[0].fitq != null) {
            const fql = e.fql orelse return error.NoFitqLinearKernels;
            const fsc = ch.fql orelse return error.NoFitqLinearScratch;
            try fitq_linear.woa(fql, e.s, lay.wo_a[0..lay.groups], fsc, rd.o, hl * hd, rd.u, uw, R);
        } else if (lay.wo_a[0].dense != 0) {
            const dk = e.dk orelse return error.NoDenseKernels;
            var col: usize = 0;
            for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
                try dense.gemvBf16(dk, e.s, wo, rd.o + gi * gk * 2, hl * hd, rd.u + col * 2, uw, R);
                col += wo.n;
            }
        } else return error.UnsupportedProjection;
        try rd.mark(e, .a_woa);
        try rd.mark(e, .a_x);
        if (lay.wo_b.fitq != null) {
            const fql = e.fql orelse return error.NoFitqLinearKernels;
            const fsc = ch.fql orelse return error.NoFitqLinearScratch;
            try fitq_linear.linearOut(fql, e.s, lay.wo_b, fsc, rd.u, uw, attn_out, c.hidden, R, out_dt, false);
        } else if (lay.wo_b.dense != 0) {
            try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, lay.wo_b, rd.u, uw, attn_out, c.hidden, R, false);
        } else return error.UnsupportedProjection;
    }
    // the prefetch behind wo_b: the ffn mix's weights, the router, and the shared expert's weights
    // (full 16 MiB budget so shared.{w1,w3,w2} warm in MALL before running ahead of routed MoE)
    const sh_g = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w1) else [2]u64{ 0, 0 };
    const sh_u = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w3) else [2]u64{ 0, 0 };
    const sh_d = if (lay.shared) |sh_ffn| linearBytes(sh_ffn.w2) else [2]u64{ 0, 0 };
    try rd.prefetch(e, &.{ .{ lay.hc_ffn[0], hcFnBytes(c) }, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, sh_g, sh_u, sh_d }, prefetchBudget());
    return out_f16;
}

/// Model.moe of a decode window: gate chunk sums (rowmm_gate), routing, FITQ routed experts, standalone shared expert.
/// Returns true if the output was written as FP16 into `rd.moeOutF16(e)` (Phase 3A).
fn moe(e: *const Engine, rd: *Round, ch: *const Chunk, li: usize, want_f16: bool) !bool {
    const lay = e.w.layers[li];
    const c = e.c;
    const R = rd.r;
    const sl = e.slots();
    const kc = try tri_norm.rowmmGate(e.t, rd.x, c.hidden, lay.gate_w, rd.gl, R, c.hidden, c.experts);
    try tri_norm.route(e.t, rd.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, lay.n_experts, rd.pick, rd.mw, R, c.experts, sl);
    try rd.mark(e, .m_rt);
    const fex = lay.fitq_experts orelse return error.MissingExperts;
    const fk = e.fk orelse return error.NoFitqKernels;
    const fsc = ch.fitq orelse return error.NoFitqScratch;
    const ffn_pre_rot = rd.ffn_rot_ready;
    rd.ffn_rot_ready = false;
    const fuse_fq2_shared = lay.shared != null and ch.fql != null and
        (fk.rot_in_route != null or ffn_pre_rot) and fk.combine_add != null and
        fex.gu_sign_in_hash != 0 and
        lay.shared.?.w1.fitq != null and lay.shared.?.w1.fitq.?.sign_in_hash == fex.gu_sign_in_hash and
        fitq_linear.canFuseSharedSwiglu(e.fql, lay.shared.?.w1, lay.shared.?.w3, lay.shared.?.w2, ch.fql.?, R);
    const use_f16 = want_f16 and fuse_fq2_shared and fk.combine_add_out_f16 != null and
        (e.heads() * c.head_dim * 2 >= c.hidden * 4);
    if (fuse_fq2_shared) {
        const sh = lay.shared.?;
        const fql_sc = ch.fql.?;
        const moe_out = if (use_f16) rd.moeOutF16(e) else rd.moeOut(e);
        // 1. Decode route only when FFN hc_finish_dec_rot_q1 already rotated fsc.act_*; else fused rot_in+route.
        if (ffn_pre_rot) {
            try fitq_experts.decodeFq2RouteOnly(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, moe_out, c.hidden, R, c.top_k, c.swiglu_limit);
        } else {
            try fitq_experts.decodeFq2Prep(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, moe_out, c.hidden, R, c.top_k, c.swiglu_limit);
        }
        // 2. Shared expert FIRST (accumulate=false) reading fsc.act_* directly while shared.{w1,w3,w2} are warm in MALL.
        //    In Phase 3A FP16 mode, write FP32 shared output to dead `rd.o` so combine_add_out_f16 sums in FP32 -> FP16.
        const sh_out = if (use_f16) rd.o else moe_out;
        try fitq_linear.sharedSwigluFusedWithIn(e.fql.?, e.s, sh.w1, sh.w3, sh.w2, fql_sc, .{
            .act_i8 = fsc.act_i8,
            .act_scale = fsc.act_scale,
            .act_sum = fsc.act_sum,
        }, sh_out, c.hidden, R, c.swiglu_limit, false);
        // 3. FITQ 2.0 mixed-code routed MoE accumulating onto shared output (fsc.act_* untouched by step 2).
        if (use_f16) {
            try fitq_experts.decodeFq2RunPreppedF16(fk, e.s, fex, fsc, rd.o, c.hidden, rd.pick, rd.mw, sl, moe_out, c.hidden, R, c.top_k, c.swiglu_limit, true);
        } else {
            try fitq_experts.decodeFq2RunPrepped(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, moe_out, c.hidden, R, c.top_k, c.swiglu_limit, true);
        }
    } else {
        if (ffn_pre_rot) {
            try fitq_experts.decodeFq2RouteOnly(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, rd.moeOut(e), c.hidden, R, c.top_k, c.swiglu_limit);
            try fitq_experts.decodeFq2RunPrepped(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, rd.moeOut(e), c.hidden, R, c.top_k, c.swiglu_limit, false);
        } else {
            try fitq_experts.decode(fk, e.s, fex, fsc, rd.x, c.hidden, rd.pick, rd.mw, sl, rd.moeOut(e), c.hidden, R, c.top_k, c.swiglu_limit);
        }
        if (lay.shared) |sh| try prompt.sharedExpert(e, ch, sh, rd.x, R, .{ .g = rd.sh_g, .u = rd.sh_u, .h = rd.sh_h }, rd.moeOut(e), true);
    }
    // the prefetch behind the experts: the next layer's attention mix and input linears (an Engram layer: the first
    // 4 MiB of its wkv), after the last layer the head
    if (li + 1 < e.w.layers.len) {
        const nx = e.w.layers[li + 1];
        const pb = prefetchBudget();
        if (nx.engram_wkv) |ew| {
            try rd.prefetch(e, &.{linearBytes(ew)}, pb / 4);
        } else {
            try rd.prefetch(e, &.{ .{ nx.hc_attn[0], hcFnBytes(c) }, linearBytes(nx.wq_a), linearBytes(nx.wkv), if (nx.comp_wkv) |x| linearBytes(x) else .{ 0, 0 }, if (nx.comp_wgate) |x| linearBytes(x) else .{ 0, 0 }, linearBytes(nx.wq_b) }, pb);
        }
    } else try rd.prefetch(e, &.{linearBytes(e.w.head)}, prefetchBudget());
    return use_f16;
}

/// A FITQ 2.0 native stream buffer or a dense BF16 weight (first byte and length).
fn linearBytes(l: weights.Linear) [2]u64 {
    if (l.fitq) |fl| return .{ fl.streams, fl.stream_bytes };
    if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
    return .{ 0, 0 };
}

/// A paced prefetch launch's most bytes (the served launch trace: 16 MiB; 8 MiB behind wo_b, 4 MiB before an Engram
/// layer).
const prefetch_budget: u64 = 16 << 20;

/// Optional runtime override `TF_DS_L2_PREFETCH_MIB` (0 disables; default 16 MiB).
fn prefetchBudget() u64 {
    const raw = std.c.getenv("TF_DS_L2_PREFETCH_MIB") orelse return prefetch_budget;
    const mib = std.fmt.parseInt(u64, std.mem.span(raw), 10) catch return prefetch_budget;
    return mib << 20;
}

/// An mHC mix's weights hc_*_fn: fp32 [24, hc * d].
fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// A round's GPU time by phase (tf-dsv41-lanes --profile 2): a timing event on the main stream at each phase's end,
/// the elapsed times read after the round. Eager rounds only (in a graph the events would be captured).
pub const PhaseTimer = struct {
    pub const Phase = enum(u8) { start, embed, engram, mix_attn, attn, gather_a, mix_ffn, moe, gather_m, post, head, a_in, a_q, a_idx, a_core, a_woa, a_x, m_rt };
    pub const phases = @typeInfo(Phase).@"enum".field_names;
    const max_marks = 1024;
    events: []gpu.Event,
    phase: [max_marks]Phase = undefined,
    n: usize = 0,
    ms: [phases.len]f64 = @splat(0),
    rounds: u64 = 0,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, d: *const gpu.Driver) !PhaseTimer {
        const ev = try gpa.alloc(gpu.Event, max_marks);
        var made: usize = 0;
        errdefer {
            for (ev[0..made]) |*x| x.deinit();
            gpa.free(ev);
        }
        for (ev) |*x| {
            x.* = try gpu.Event.init(d, true);
            made += 1;
        }
        return .{ .events = ev, .gpa = gpa };
    }

    pub fn deinit(t: *PhaseTimer) void {
        for (t.events) |*x| x.deinit();
        t.gpa.free(t.events);
    }

    pub fn mark(t: *PhaseTimer, s: gpu.Stream, p: Phase) !void {
        if (t.n == max_marks) return;
        try t.events[t.n].record(s);
        t.phase[t.n] = p;
        t.n += 1;
    }

    /// The round's marks read: each phase's time is from the mark before it to its own.
    pub fn finish(t: *PhaseTimer) !void {
        if (t.n == 0) return;
        try t.events[t.n - 1].synchronize();
        for (1..t.n) |i| t.ms[@backingInt(t.phase[i])] += try gpu.Event.elapsedMs(t.events[i - 1], t.events[i]);
        t.n = 0;
        t.rounds += 1;
    }
};

/// What a stretch of a round leaves the next on the host: the stream buffers' roles, the taps written, the latest kv
/// source and selection, the indexer's pool flags and k. Every round starts from the same roles (the buffers' contents
/// never carry over), so a stretch's launches and what it leaves depend on its rows and bucket alone.
const Carry = struct {
    h: u64,
    spare: u64,
    pre: u64,
    pre_f: u64,
    ntap: usize = 0,
    sh: prompt.Shared = .{},
    kk: usize = 0,
    has_cand: bool = false,
    has_cblk: bool = false,
};

/// The rounds' stretches as CUDA graphs (the served graph.py: one capture a rows and context bucket, the round cut
/// before each Engram layer, whose rows the host reads between the stretches): a stretch is captured the first time
/// its (rows, bucket, stretch) comes up and replayed after, with what it leaves. The same launches with the same
/// arguments as the eager round, so the same bytes.
pub const Graphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, Entry) = .empty,
    /// Since open: stretches captured, stretches run from a capture, stretches run eagerly in a forced-eager round.
    captured: u64 = 0,
    replayed: u64 = 0,
    eager: u64 = 0,
    rounds: u64 = 0,
    /// TF_DS_GRAPHS_EAGER=N (every rank alike): every Nth round runs its stretches eagerly instead of from their graphs
    /// (0: never), the check that the eager path leaves the state the graphs do.
    eager_every: u64 = 0,

    pub const Key = struct { rows: u32, bucket: u64, stretch: u32, head_mode: HeadMode = .full };
    const Entry = struct { exec: gpu.graph.Exec, start: Carry, end: Carry };

    pub fn init(gpa: std.mem.Allocator) Graphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *Graphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |en| en.exec.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    /// The captured stretches.
    pub fn count(g: *const Graphs) usize {
        return g.map.count();
    }

    fn run(g: *Graphs, key: Key, e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize) !void {
        if (g.map.getPtr(key)) |en| {
            if (!std.meta.eql(en.start, cy.*)) return error.GraphStateMismatch;
            try en.exec.launchOn(e.s);
            g.replayed += 1;
            cy.* = en.end;
            rd.kk = cy.kk;
            rd.has_cand = cy.has_cand;
            rd.has_cblk = cy.has_cblk;
            return;
        }
        const start = cy.*;
        const saved_hm = rd.head_mode;
        rd.head_mode = key.head_mode;
        defer rd.head_mode = saved_hm;
        try gpu.graph.beginCapture(e.s, .thread_local);
        stretch(e, rd, ch, cs, rings, cy, li, end, null) catch |err| {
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
        try g.map.put(g.gpa, key, .{ .exec = exec, .start = start, .end = cy.* });
        g.captured += 1;
        try exec.launchOn(e.s);
    }
};

/// A round of these rows through every layer and the head: rd.logits [R, vocab] and rd.taps. The caches (ring, the
/// compressed rows, the positional store) are the prompt's, extended by the rows; eh: the Engram host (the rows' n-grams
/// hashed from `seq`, the whole sequence's ids through the rows'). With `graphs` each stretch runs as its graph and a
/// probe sees only the round's end (its logits and taps).
pub fn forward(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, eh: ?*prompt.EngramHost, seq: []const i32, rows: Rows, context_cap: usize, probe: ?Probe, graphs: ?*Graphs) !void {
    const w = e.w;
    const R = rows.ids.len;
    if (R == 0 or R > e.round_rows or rows.pos.len != R) return error.BadRound;
    rd.r = R;
    // kernels.round_rows(): up to the round's bound its rows take the row-invariant decode kernels
    const bound = tri.decode_rows;
    tri.decode_rows = e.round_rows;
    defer tri.decode_rows = bound;
    var deepest: usize = 0;
    for (rows.pos) |p| deepest = @max(deepest, @as(usize, @intCast(p)) + 1);
    rd.bucket = bucketFor(deepest, context_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    // Submit Layer 1 Engram AIO right before setGlue + Stretch 0 so L1 NVMe reads overlap host glue uploads,
    // graph launch, and Layer 0 GPU compute (~0.7 ms runway). Layer 14 is submitted once L1 lands (13-layer runway).
    var ah: Ahead = .{};
    errdefer if (ah.aio) if (eh) |h| if (h.aio) |aio| {
        for (0..2) |j| if (ah.submitted[j] and !ah.waited[j] and ah.ids[j] != 0) {
            aio.wait(ah.ids[j]) catch {};
        };
    };
    var ahead = e.c.engram_layers.slice().len == 0;
    if (!ahead) if (eh) |h| {
        try engramAhead(e, h, seq, rows, &ah);
        ahead = true;
    };
    try setGlue(e, rd, rows);
    var cy: Carry = .{ .h = rd.h, .spare = rd.h_alt, .pre = rd.pre, .pre_f = rd.pre_f };
    // the stretches: cut before each Engram layer (TF_DS_ENGRAM_SPLIT on), its rows read on the host before it
    var li: usize = 0;
    var sn: u32 = 0;
    try rd.clock(e, Round.clock_start);
    rd.launch_mark = gpu.launch.count;
    // a forced-eager round (TF_DS_GRAPHS_EAGER): its stretches run as they would without graphs
    const eager = if (graphs) |g| g.eager_every > 0 and g.rounds % g.eager_every == g.eager_every - 1 else false;
    if (graphs) |g| g.rounds += 1;
    while (li < w.layers.len) : (sn += 1) {
        var end = li + 1;
        while (end < w.layers.len and w.layers[end].engram_wkv == null) end += 1;
        if (w.layers[li].engram_wkv != null) {
            if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
            ahead = true;
            try engramLand(e, rd, eh orelse return error.NoEngramTables, &ah, li);
        }
        try rd.clock(e, Round.clock_wait);
        if (graphs != null and !eager) {
            const key_hm: HeadMode = if (end == w.layers.len and probe == null) rd.head_mode else .full;
            try graphs.?.run(.{ .rows = @intCast(R), .bucket = rd.bucket, .stretch = sn, .head_mode = key_hm }, e, rd, ch, cs, rings, &cy, li, end);
        } else {
            try stretch(e, rd, ch, cs, rings, &cy, li, end, probe);
            if (graphs) |g| g.eager += 1;
        }
        try rd.clock(e, Round.clock_tail);
        if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
        ahead = true;
        li = end;
    }
    if (graphs != null and !eager) {
        try Probe.check(probe, .logits, w.layers.len, rd.logits);
        if (cy.ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
    }
}

/// Layers li .. end of a round (the first stretch starts with the rows' streams, the last ends with the head), from
/// what the stretch before left (cy), which it updates. No host step: the Engram rows are in rd.e_in already.
fn stretch(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize, probe: ?Probe) !void {
    const c = e.c;
    const w = e.w;
    const t = e.t;
    const R = rd.r;
    const d = c.hidden;
    if (li == 0) {
        try rd.mark(e, .start);
        try prompt.embedInit(e, rd.ids, cy.h, cy.pre, R);
        try rd.mark(e, .embed);
    }
    var sh = cy.sh;
    var h = cy.h;
    var spare = cy.spare;
    var pre = cy.pre;
    var pre_f = cy.pre_f;
    var ntap = cy.ntap;
    var pending: ?PendingGather = null;
    const f16_ok = canDecodeF16Gather(e, R, probe);
    for (li..end) |l| {
        const lay = w.layers[l];
        rd.cur_ratio = lay.ratio;
        if (try Probe.reanchor(probe, l, h, pre)) pending = null;
        if (lay.engram_wkv) |ew| {
            std.debug.assert(pending == null);
            const ek = e.sendOf(rd.ek, rd.ekg, R * ew.n * 4);
            try prompt.grouped(e, ch, R, &.{ew}, &.{rd.e_in}, &.{ew.k}, &.{ek}, &.{ew.n}, &.{.f32});
            try Probe.check(probe, .engram_proj, l, ek);
            const en = ew.n;
            try e.gatherF32(ek, rd.ekg, R * ew.n, .at(.round_engram, l));
            try Probe.check(probe, .engram_gather, l, rd.ekg);
            if (e.world != 2) return notPorted(@src());
            try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, rd.ekv, R * en);
            try tri_basic.engramGate(t, h, rd.ekv, lay.engram_qk, spare, c.eps, R, d);
            std.mem.swap(u64, &h, &spare);
            try rd.mark(e, .engram);
        }
        // the attention mixes, the pending post fused in (pre_mix), with fused Block-128 rot_q2 for wq_a+wkv
        rd.attn_rot_ready = false;
        var attn_rot: ?tri_hc.FinishRot = null;
        var attn_sc2: fitq_linear.Scratch = undefined;
        if (ch.fql) |fsc| {
            if (fitq_linear.canFusePairSmallBf16(e.fql, lay.wq_a, lay.wkv, fsc, R) and lay.wq_a.k == d) {
                const fl1 = lay.wq_a.fitq.?;
                const fl2 = lay.wkv.fitq.?;
                const has_comp_l = lay.ratio != 0 and lay.comp_wkv != null;
                const has_idx_l = lay.ratio != 0 and lay.idx_wq_b != null;
                const skip_x = probe == null and !has_comp_l and !has_idx_l;
                if (fl1.kind == .plain8_b128 and !(fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash)) {
                    const i8_off = std.mem.alignForward(usize, R * d, 256);
                    const sc_off = std.mem.alignForward(usize, R * (d / 128) * 4, 256);
                    attn_sc2 = .{
                        .cap = fsc.cap,
                        .x_rot_cap = fsc.x_rot_cap,
                        .act_i8 = fsc.act_i8 + i8_off,
                        .act_scale = fsc.act_scale + sc_off,
                        .act_sum = fsc.act_sum,
                        .x_rot = fsc.x_rot,
                    };
                    attn_rot = .{ .q2 = .{
                        .sign_in1 = fl1.sign_in,
                        .act_i8_1 = fsc.act_i8,
                        .act_scale_1 = fsc.act_scale,
                        .sign_in2 = fl2.sign_in,
                        .act_i8_2 = attn_sc2.act_i8,
                        .act_scale_2 = attn_sc2.act_scale,
                        .skip_out = skip_x,
                    } };
                } else if (fl1.sign_in_hash != 0 and fl1.sign_in_hash == fl2.sign_in_hash) {
                    attn_sc2 = fsc;
                    attn_rot = .{ .q1 = .{
                        .sign_in = fl1.sign_in,
                        .act_i8 = fsc.act_i8,
                        .act_scale = fsc.act_scale,
                        .act_sum = fsc.act_sum,
                        .skip_out = skip_x,
                    } };
                }
            }
        }
        const mres = try mixRot(e, rd, h, &spare, &pending, lay.hc_attn, pre, lay.attn_norm, rd.pre_a, attn_rot, R);
        h = mres.src;
        if (mres.rotated) {
            rd.attn_rot_ready = true;
            rd.attn_rot_sc2 = attn_sc2;
        }
        try rd.mark(e, .mix_attn);
        if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(l)) != null) {
            // one launch a tap, straight into its block of the taps buffer
            try tri_basic.tap(t, h, rd.taps + ntap * d * 2, c.dspark_taps.slice().len * d, R, d);
            ntap += 1;
        }
        try Probe.check(probe, .attn_in, l, rd.x);
        const attn_f16 = try attention(e, rd, ch, cs, rings, &sh, l, f16_ok);
        try rd.mark(e, .attn);
        try Probe.check(probe, .attn_out, l, rd.attnOut(e));
        // an index layer's selection: int64 [R, kk], -1 past each row's visible entries
        if (lay.ratio != 0 and lay.idx_wq_b != null and rd.kk > 0) try Probe.dump(probe, "Ref.indexer.cidx", l, rd.cidx, &.{ @intCast(R), @intCast(rd.kk) }, "int64");
        if (attn_f16) {
            try e.gatherF16(rd.attnOutF16(e), rd.ga, R * d, .at(.round_attn, l));
        } else {
            try e.gatherF32(rd.attnOut(e), rd.ga, R * d, .at(.round_attn, l));
        }
        try rd.mark(e, .gather_a);
        try Probe.check(probe, .attn_gather, l, rd.ga);
        pending = .{ .ptr = rd.ga, .f16 = attn_f16 };
        rd.ffn_rot_ready = false;
        const ffn_rot: ?tri_hc.FinishRot = if (ch.fitq) |fsc| blk: {
            if (lay.fitq_experts) |fex| {
                if (fex.d == d and fex.gu_sign_in != 0 and R <= fsc.cap) {
                    break :blk .{ .q1 = .{
                        .sign_in = fex.gu_sign_in,
                        .act_i8 = fsc.act_i8,
                        .act_scale = fsc.act_scale,
                        .act_sum = fsc.act_sum,
                        .skip_out = false, // rowmmGate still reads BF16 rd.x
                    } };
                }
            }
            break :blk null;
        } else null;
        const fmres = try mixRot(e, rd, h, &spare, &pending, lay.hc_ffn, rd.pre_a, lay.ffn_norm, pre_f, ffn_rot, R);
        h = fmres.src;
        rd.ffn_rot_ready = fmres.rotated;
        try rd.mark(e, .mix_ffn);
        try Probe.check(probe, .moe_in, l, rd.x);
        const moe_f16 = try moe(e, rd, ch, l, f16_ok);
        try rd.mark(e, .moe);
        try Probe.check(probe, .moe_out, l, rd.moeOut(e));
        try Probe.check(probe, .route_in, l, rd.gl);
        try Probe.check(probe, .route_pick, l, rd.pick);
        try Probe.check(probe, .route_wts, l, rd.mw);
        if (moe_f16) {
            try e.gatherF16(rd.moeOutF16(e), rd.gm, R * d, .at(.round_moe, l));
        } else {
            try e.gatherF32(rd.moeOut(e), rd.gm, R * d, .at(.round_moe, l));
        }
        try rd.mark(e, .gather_m);
        if (rd.clk_layers) try rd.clock(e, @intCast(64 + l));
        try Probe.check(probe, .moe_gather, l, rd.gm);
        pending = .{ .ptr = rd.gm, .f16 = moe_f16 };
        std.mem.swap(u64, &pre, &pre_f);
    }
    try rd.joinSide(e); // (a stretch ends joined: the post reads the side work's post and comb)
    try rd.joinPrefetch(e);
    if (pending) |gp| {
        if (gp.f16) {
            try tri_basic.hcPostF16(t, gp.ptr, h, rd.post, rd.comb, h, e.world, R, d);
        } else {
            try tri_basic.hcPost(t, gp.ptr, h, rd.post, rd.comb, h, e.world, R, d);
        }
    }
    try rd.mark(e, .post);
    cy.* = .{ .h = h, .spare = spare, .pre = pre, .pre_f = pre_f, .ntap = ntap, .sh = sh, .kk = rd.kk, .has_cand = rd.has_cand, .has_cblk = rd.has_cblk };
    if (end < w.layers.len) return;
    // the head on every row: full vocab gather (.full) or local argmax / Top-64 metadata gather (.argmax / .topk64)
    const hm: HeadMode = if (probe != null) .full else rd.head_mode;
    const head_pre_rot = blk: {
        if (probe == null and e.fql != null and ch.fql != null) {
            const fsc = ch.fql.?;
            if (w.head.fitq) |fl| if (fl.rot_in == 128 and R <= fsc.cap and w.head.k == d) {
                if (try tri_basic.collapseNormRotQ1(t, h, pre, w.norm, rd.xc, c.eps, fl.sign_in, fsc.act_i8, fsc.act_scale, fsc.act_sum, true, R, d)) {
                    break :blk true;
                }
            };
        }
        try tri_basic.collapseNorm(t, h, pre, w.norm, rd.xc, c.eps, R, d);
        break :blk false;
    };
    const hn: usize = w.head.n;
    switch (hm) {
        .full => {
            const hl = e.sendOf(rd.hl, rd.hg, R * hn * 4);
            if (head_pre_rot) {
                try fitq_linear.linearPreRotated(e.fql.?, e.s, w.head, ch.fql.?, hl, hn, R, false, false);
            } else {
                try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{hl}, &.{hn}, &.{.f32});
            }
            try Probe.check(probe, .head_cols, w.layers.len, hl);
            const hh = hn;
            try e.gatherF32(hl, rd.hg, R * hn, .at(.round_head, w.layers.len));
            try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
            for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
            try rd.mark(e, .head);
            try Probe.check(probe, .logits, w.layers.len, rd.logits);
        },
        .argmax => {
            // Write local [R, hn] logits into rd.logits (scratch), reduce to 16 B/row (val, global_id, 0, 0), gather R*4 f32s
            if (head_pre_rot) {
                try fitq_linear.linearPreRotated(e.fql.?, e.s, w.head, ch.fql.?, rd.logits, hn, R, false, false);
            } else {
                try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{rd.logits}, &.{hn}, &.{.f32});
            }
            const meta_bytes = R * 16;
            const ms = e.sendOf(rd.head_meta_send, rd.head_meta, meta_bytes);
            try e.ops.headArgmaxLocal(e.s, rd.logits, hn, hn, @as(usize, e.comm.rank) * hn, R, ms);
            try e.gatherF32(ms, rd.head_meta, R * 4, .at(.round_head, w.layers.len));
            try rd.mark(e, .head);
        },
        .topk64 => {
            // Write local [R, hn] logits into rd.logits (scratch), select local Top-64 (512 B/row), gather R*128 f32s
            if (head_pre_rot) {
                try fitq_linear.linearPreRotated(e.fql.?, e.s, w.head, ch.fql.?, rd.logits, hn, R, false, false);
            } else {
                try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{rd.logits}, &.{hn}, &.{.f32});
            }
            const meta_bytes = R * 512;
            const ms = e.sendOf(rd.head_meta_send, rd.head_meta, meta_bytes);
            try e.ops.headTopk64Local(e.s, rd.logits, hn, hn, @as(usize, e.comm.rank) * hn, R, ms);
            try e.gatherF32(ms, rd.head_meta, R * 128, .at(.round_head, w.layers.len));
            try rd.mark(e, .head);
        },
    }
    if (ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
}

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
fn mix(e: *const Engine, rd: *Round, h: u64, spare: *u64, pending: *?PendingGather, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
    return (try mixRot(e, rd, h, spare, pending, params, pre_in, norm, pre_out, null, R)).src;
}

fn mixRot(e: *const Engine, rd: *Round, h: u64, spare: *u64, pending: *?PendingGather, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, rot: ?tri_hc.FinishRot, R: usize) !tri_hc.HcPrePfResult {
    const c = e.c;
    try rd.joinSide(e);
    defer if (rd.side) |s| if (rd.join.?.record(s)) {
        rd.side_out = true;
    } else |_| {};
    const sink = mixSink(rd.sink); // TF_DS_HC_INLINE: none, so the mixes then aux.hc_finish_dec with its Sinkhorn half
    if (pending.*) |gp| {
        const res = try tri_hc.hcPre2Rot(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, .{ .gathered = gp.ptr, .world = e.world, .h_out = spare.*, .g_f16 = gp.f16 }, sink, rot, R, c.hidden);
        pending.* = null;
        spare.* = h;
        return res;
    }
    return tri_hc.hcPre2Rot(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, sink, rot, R, c.hidden);
}

/// The `sink` a round's mixes hand hcPre2: the round's, or none with tri_hc.inline_mix (TF_DS_HC_INLINE).
fn mixSink(sink: tri_hc.Sink) ?tri_hc.Sink {
    return if (tri_hc.inline_mix) null else sink;
}

/// A round's Engram reads, ahead of the stretches that use them: every window's n-grams hashed once (all the Engram
/// layers), each layer's ids in its own part of the host buffers; with AIO + apst_keep, layer 0 (L1) is submitted
/// during L0 alone (avoiding L14 queue contention) and layer 1 (L14) is submitted as soon as L1 lands, with a 1-block
/// keep-awake touch at L14 so NVMe APST never sleeps across >100 ms decode rounds.
const Ahead = struct {
    ids: [2]u64 = .{ 0, 0 },
    submitted: [2]bool = .{ false, false },
    waited: [2]bool = .{ false, false },
    using_cache: [2]bool = .{ false, false },
    aio: bool = false,
    R: usize = 0,
};

/// Layer slot j's first row in the Engram host's buffers (a round's rows of each Engram layer apart).
fn aheadRow(j: usize) usize {
    return j * max_rows;
}

fn submitEngramLayer(e: *const Engine, eh: *prompt.EngramHost, ah: *Ahead, j: usize) !void {
    if (ah.submitted[j]) return;
    ah.submitted[j] = true;
    const aio = eh.aio orelse return;
    const li = e.c.engram_layers.slice()[j];
    const tbl = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const m = ah.R * k;
    const ids = eh.flat[f0..][0..m];
    const out_w = eh.w[f0 * tbl.row_w ..][0 .. m * tbl.row_w];
    const out_s = eh.s[f0 * tbl.row_s ..][0 .. m * tbl.row_s];
    if (eh.cache) |ec| {
        const plan = &ec.decode_plans[j];
        try ec.prepare(j, tbl, ids, out_w, out_s, plan);
        ah.using_cache[j] = true;
        ah.ids[j] = if (plan.n_miss > 0) try aio.startOpt(tbl, plan.missIds(), plan.missW(), plan.missS()) else 0;
    } else {
        ah.using_cache[j] = false;
        ah.ids[j] = try aio.start(tbl, ids, out_w, out_s);
    }
}

fn engramAhead(e: *const Engine, eh: *prompt.EngramHost, seq: []const i32, rows: Rows, ah: *Ahead) !void {
    const c = e.c;
    const R = rows.ids.len;
    const cmap = eh.colsMap();
    const k = cmap.len;
    const one = [_]Window{.{ .row = 0, .n = R, .seq = seq }};
    const windows = rows.windows orelse &one;
    if (c.engram_layers.slice().len > 2 or eh.flat.len < 2 * max_rows * k) return error.EngramShape;
    const t0 = stamp(eh);
    const n_el = c.engram_layers.slice().len;
    var layer_outs: [2][]i64 = undefined;
    for (windows) |w| {
        const start: usize = @intCast(rows.pos[w.row]);
        if (w.row + w.n > R or w.seq.len < start + w.n) return error.ShortSequence;
        for (0..n_el) |j| {
            const f0 = aheadRow(j) * k;
            layer_outs[j] = eh.flat[f0 + w.row * k .. f0 + (w.row + w.n) * k];
        }
        eh.hasher.hashesColsSplit(w.seq, start, w.n, cmap, layer_outs[0..n_el]);
    }
    ah.* = .{ .aio = eh.aio != null, .R = R };
    if (eh.aio != null and n_el > 0) {
        if (eh.apst_keep) {
            try submitEngramLayer(e, eh, ah, 0);
        } else {
            for (0..n_el) |j| try submitEngramLayer(e, eh, ah, j);
        }
    }
    if (eh.io != null) eh.t_hash += stamp(eh) - t0;
}

/// Layer li's Engram rows of the round's rows (Engram.hashes of each row's stream's ids through the row, this rank's
/// columns, the tables' FP8 rows decoded to bf16 as Engram._decode does) into rd.e_in: their reads landed (or made
/// now), decoded, uploaded.
fn engramLand(e: *const Engine, rd: *Round, eh: *prompt.EngramHost, ah: *Ahead, li: usize) !void {
    const c = e.c;
    const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
    const tbl = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const m = ah.R * k;
    const w0 = f0 * tbl.row_w;
    const s0 = f0 * tbl.row_s;
    const out_w = eh.w[w0..][0 .. m * tbl.row_w];
    const out_s = eh.s[s0..][0 .. m * tbl.row_s];
    const t1 = stamp(eh);
    if (ah.aio) {
        if (!ah.submitted[j]) try submitEngramLayer(e, eh, ah, j);
        ah.waited[j] = true;
        try eh.aio.?.wait(ah.ids[j]);
        if (ah.using_cache[j]) eh.cache.?.finish(j, tbl, out_w, out_s, &eh.cache.?.decode_plans[j]);
        // Start next Engram layer's AIO right now (overlaps 13 layers of Stretch 1); on the last Engram layer
        // (L14), fire a single-block keep-awake touch when apst_keep is enabled so NVMe never enters APST sleep
        // across long decode rounds (L14 -> L39 + head + draft).
        if (j + 1 < c.engram_layers.slice().len) {
            if (!ah.submitted[j + 1]) try submitEngramLayer(e, eh, ah, j + 1);
        } else if (eh.apst_keep) {
            const cmap = eh.colsMap();
            if (cmap.len > 0) eh.aio.?.touchOne(tbl, eh.hasher.offsets[j][cmap[0]]) catch {};
        }
    } else if (eh.cache) |ec| {
        const plan = &ec.decode_plans[j];
        try ec.prepare(j, tbl, eh.flat[f0..][0..m], out_w, out_s, plan);
        if (plan.n_miss > 0) {
            if (eh.pool) |p| try p.gatherOpt(tbl, plan.missIds(), plan.missW(), plan.missS()) else return error.AioUnavailable;
        }
        ec.finish(j, tbl, out_w, out_s, plan);
    } else if (eh.pool) |p| try p.gather(tbl, eh.flat[f0..][0..m], out_w, out_s) else return error.AioUnavailable;
    const t2 = stamp(eh);
    for (0..m) |i| engram.decodeRowFmt(tbl.format, out_w[i * tbl.row_w ..][0..tbl.row_w], out_s[i * tbl.row_s ..][0..tbl.row_s], eh.rows[w0 + i * tbl.row_w ..][0..tbl.row_w]);
    const t3 = stamp(eh);
    try prompt.upload(e, rd.e_in, eh.rows[w0..].ptr, m * tbl.row_w * 2);
    if (eh.io != null) {
        eh.t_read += t2 - t1;
        eh.t_decode += t3 - t2;
        eh.t_upload += stamp(eh) - t3;
        eh.calls += 1;
    }
}

/// The host clock (ns) when the Engram host keeps time (0 when it does not).
fn stamp(eh: *const prompt.EngramHost) u64 {
    const io = eh.io orelse return 0;
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

test "context buckets as graph.py makes them" {
    try std.testing.expectEqual(@as(usize, 1024), bucketFor(1, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(2230, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(4096, 1 << 20));
    try std.testing.expectEqual(@as(usize, 8192), bucketFor(4097, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(5000, 4096));
}

test "TF_DS_HC_INLINE: a round's mixes hand hcPre2 no sink, and the side stream is refused" {
    const sk: tri_hc.Sink = .{ .s = undefined, .fork = undefined };
    try std.testing.expect(mixSink(sk) != null); // off: the round's sink, as before
    tri_hc.inline_mix = true;
    defer tri_hc.inline_mix = false;
    try std.testing.expect(mixSink(sk) == null);
    // refused before it reads the round or the engine
    var rd: Round = undefined;
    try std.testing.expectError(error.HcInlineHasNoSide, rd.useSide(undefined));
}
